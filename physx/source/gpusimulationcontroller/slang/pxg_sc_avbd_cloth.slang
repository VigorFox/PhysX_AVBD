// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Unified GPU AVBD Particle3 + OGC (Offset Geometric Contact) Cloth Solver.
// Dual-target Slang implementation compiled to SPIR-V 1.2 (Vulkan) and WGSL
// (Dawn WebGPU + Emscripten Browser WebGPU) sharing identical physics kernels.

#ifndef PXG_SC_AVBD_CLOTH_SLANG_H
#define PXG_SC_AVBD_CLOTH_SLANG_H

#include "pxg_sc_descs_femcloth.slang"

static const uint AVBD_MAX_UINT = 0xffffffffu;
static const float AVBD_FLT_MAX = 3.402823466e+38f;
static const float AVBD_COEFF_EPS = 1.0e-12f;

// ---------------------------------------------------------------------------
// ABI Struct Mirrors (match PxgFEMClothCore.cpp byte-for-byte)

struct PxgAvbdClothMeta
{
#if PXG_WGSL
    uint mPositionInvMassPtr;
    uint mPositionInvMassPad;
    uint mVelocityInvMassPtr;
    uint mVelocityInvMassPad;
    uint mAccumulatedDeltaPosPtr;
    uint mAccumulatedDeltaPosPad;
    uint mDeltaPosPtr;
    uint mDeltaPosPad;
    uint mRestPositionPtr;
    uint mRestPositionPad;
    uint mTriangleVertexIndicesPtr;
    uint mTriangleVertexIndicesPad;
#else
    float4* mPositionInvMassPtr;
    float4* mVelocityInvMassPtr;
    float4* mAccumulatedDeltaPosPtr;
    float4* mDeltaPosPtr;
    float4* mRestPositionPtr;
    uint4* mTriangleVertexIndicesPtr;
#endif
    uint mVertBase;
    uint mNbVerts;
    uint mTriBase;
    uint mNbTris;
    uint mHingeBase;
    uint mNbHinges;
    uint mElementIndex;
    uint mGpuRemapIndex;
    float mRestOffset;
    float mContactOffset;
    float mSelfFilterDist;
    float mLinearDamping;
    float mMaxLinearVelocity;
    float mDynamicFriction;
    float mOgcRadius;
    float mCharEdgeLen;
    float mSelfQueryDist;
    float mInterHalfRadius;
    float mArealStiff;
    float mMaxSubDisp;
};

struct PxgAvbdAnalyticObstacle
{
    float4 mPosType;      // xyz = worldPose.p, w = asfloat(type: 0=Plane,1=Sphere,2=Capsule,3=Box)
    float4 mQuat;         // xyzw = worldPose.q
    float4 mGeomFriction; // xyz = dims, w = friction
    float4 mLinVelRest;   // xyz = linVel, w = restOffset
    float4 mAngVelFlags;  // xyz = angVel, w = asfloat(flags)
    float4 mComPad;       // xyz = worldCOM, w = pad
};

struct PxgAvbdGlobalDesc
{
#if PXG_WGSL
    uint mClothMetas; uint pad00;
    uint mClothIdToSlot; uint pad01;
    uint mXStart; uint pad02;
    uint mXHat; uint pad03;
    uint mXDcd; uint pad04;
    uint mXColorSnap; uint pad05;
    uint mMinBoundBits; uint pad06;
    uint mVertColors; uint pad07;
    uint mColorVertOrder; uint pad08;
    uint mTriVerts; uint pad09;
    uint mTriDmInv; uint pad10;
    uint mTriMat; uint pad11;
    uint mVertTriOffsets; uint pad12;
    uint mVertTriRefs; uint pad13;
    uint mHingeVerts; uint pad14;
    uint mHingeRest; uint pad15;
    uint mVertHingeOffsets; uint pad16;
    uint mVertHingeRefs; uint pad17;
    uint mVertContactCounts; uint pad18;
    uint mVertContactRefs; uint pad19;
    uint mOgcCounts; uint pad20;
    uint mOgcVerts; uint pad21;
    uint mOgcWeights; uint pad22;
    uint mOgcNormalC0; uint pad23;
    uint mOgcTan0Mu; uint pad24;
    uint mOgcTan1Radius; uint pad25;
    uint mOgcRigidSlipStiff; uint pad26;
    uint mOgcDualState; uint pad27;
    uint mOgcRigidMeta; uint pad28;
    uint mObstacles; uint pad29;
    uint mObstacleDualState; uint pad30;
#else
    PxgAvbdClothMeta* mClothMetas;
    uint* mClothIdToSlot;
    float4* mXStart;
    float4* mXHat;
    float4* mXDcd;
    float4* mXColorSnap;
    uint* mMinBoundBits;
    uint* mVertColors;
    uint* mColorVertOrder;
    uint4* mTriVerts;
    float4* mTriDmInv;
    float4* mTriMat;
    uint* mVertTriOffsets;
    uint* mVertTriRefs;
    uint4* mHingeVerts;
    float4* mHingeRest;
    uint* mVertHingeOffsets;
    uint* mVertHingeRefs;
    uint* mVertContactCounts;
    uint* mVertContactRefs;
    uint* mOgcCounts;
    uint4* mOgcVerts;
    float4* mOgcWeights;
    float4* mOgcNormalC0;
    float4* mOgcTan0Mu;
    float4* mOgcTan1Radius;
    float4* mOgcRigidSlipStiff;
    float4* mOgcDualState;
    uint4* mOgcRigidMeta;
    PxgAvbdAnalyticObstacle* mObstacles;
    float4* mObstacleDualState;
#endif
    uint mNbActiveCloths;
    uint mTotalVerts;
    uint mTotalTris;
    uint mTotalHinges;
    uint mMaxOgcContacts;
    uint mNbObstacles;
    uint mMaxContactsPerVert;
    uint mMaxObsPerVert;
    float mGravityX;
    float mGravityY;
    float mGravityZ;
    float mDt;
    float mGamma;
    float mSheetRadius;
    float mPenBeta;
    float mPenMax;
#if PXG_WGSL
    uint mHandledObsNodes; uint pad31;
#else
    uint64_t* mHandledObsNodes;
#endif
    uint mNbHandledObsNodes;
    uint mAvbdFlags;
    float mMaxSubEpochDisp;
    uint mRigidMaterialCount;
#if PXG_WGSL
    uint mVertTetherOffsets; uint pad32;
    uint mTetherData;        uint pad33;
    uint mBasisData;         uint pad34;
    uint mBasisScratch;      uint pad35;
#else
    uint* mVertTetherOffsets;
    float4* mTetherData;
    uint4* mBasisData;
    float4* mBasisScratch;
#endif
};

#if PXG_WGSL
struct AvbdDescW
{
    uint clothMetas;
    uint clothIdToSlot;
    uint xStart;
    uint xHat;
    uint xDcd;
    uint xColorSnap;
    uint minBoundBits;
    uint vertColors;
    uint colorVertOrder;
    uint triVerts;
    uint triDmInv;
    uint triMat;
    uint vertTriOffsets;
    uint vertTriRefs;
    uint hingeVerts;
    uint hingeRest;
    uint vertHingeOffsets;
    uint vertHingeRefs;
    uint vertContactCounts;
    uint vertContactRefs;
    uint ogcCounts;
    uint ogcVerts;
    uint ogcWeights;
    uint ogcNormalC0;
    uint ogcTan0Mu;
    uint ogcTan1Radius;
    uint ogcRigidSlipStiff;
    uint ogcDualState;
    uint ogcRigidMeta;
    uint obstacles;
    uint obstacleDualState;
    uint handledObsNodes;
    uint nbActiveCloths;
    uint totalVerts;
    uint totalTris;
    uint totalHinges;
    uint maxOgcContacts;
    uint nbObstacles;
    uint maxContactsPerVert;
    uint maxObsPerVert;
    float3 gravity;
    float dt;
    float gamma;
    float sheetRadius;
    float penBeta;
    float penMax;
    uint nbHandledObsNodes;
    uint avbdFlags;
    float maxSubEpochDisp;
    uint rigidMaterialCount;
    uint vertTetherOffsets;
    uint tetherData;
    uint basisData;
    uint basisScratch;
};

AvbdDescW avbdLdDescW(uint d)
{
    AvbdDescW r;
    r.clothMetas = pxgArenaU(d + 0u);
    r.clothIdToSlot = pxgArenaU(d + 8u);
    r.xStart = pxgArenaU(d + 16u);
    r.xHat = pxgArenaU(d + 24u);
    r.xDcd = pxgArenaU(d + 32u);
    r.xColorSnap = pxgArenaU(d + 40u);
    r.minBoundBits = pxgArenaU(d + 48u);
    r.vertColors = pxgArenaU(d + 56u);
    r.colorVertOrder = pxgArenaU(d + 64u);
    r.triVerts = pxgArenaU(d + 72u);
    r.triDmInv = pxgArenaU(d + 80u);
    r.triMat = pxgArenaU(d + 88u);
    r.vertTriOffsets = pxgArenaU(d + 96u);
    r.vertTriRefs = pxgArenaU(d + 104u);
    r.hingeVerts = pxgArenaU(d + 112u);
    r.hingeRest = pxgArenaU(d + 120u);
    r.vertHingeOffsets = pxgArenaU(d + 128u);
    r.vertHingeRefs = pxgArenaU(d + 136u);
    r.vertContactCounts = pxgArenaU(d + 144u);
    r.vertContactRefs = pxgArenaU(d + 152u);
    r.ogcCounts = pxgArenaU(d + 160u);
    r.ogcVerts = pxgArenaU(d + 168u);
    r.ogcWeights = pxgArenaU(d + 176u);
    r.ogcNormalC0 = pxgArenaU(d + 184u);
    r.ogcTan0Mu = pxgArenaU(d + 192u);
    r.ogcTan1Radius = pxgArenaU(d + 200u);
    r.ogcRigidSlipStiff = pxgArenaU(d + 208u);
    r.ogcDualState = pxgArenaU(d + 216u);
    r.ogcRigidMeta = pxgArenaU(d + 224u);
    r.obstacles = pxgArenaU(d + 232u);
    r.obstacleDualState = pxgArenaU(d + 240u);
    r.nbActiveCloths = pxgArenaU(d + 248u);
    r.totalVerts = pxgArenaU(d + 252u);
    r.totalTris = pxgArenaU(d + 256u);
    r.totalHinges = pxgArenaU(d + 260u);
    r.maxOgcContacts = pxgArenaU(d + 264u);
    r.nbObstacles = pxgArenaU(d + 268u);
    r.maxContactsPerVert = pxgArenaU(d + 272u);
    r.maxObsPerVert = pxgArenaU(d + 276u);
    r.gravity = float3(pxgArenaF(d + 280u), pxgArenaF(d + 284u), pxgArenaF(d + 288u));
    r.dt = pxgArenaF(d + 292u);
    r.gamma = pxgArenaF(d + 296u);
    r.sheetRadius = pxgArenaF(d + 300u);
    r.penBeta = pxgArenaF(d + 304u);
    r.penMax = pxgArenaF(d + 308u);
    r.handledObsNodes = pxgArenaU(d + 312u);
    r.nbHandledObsNodes = pxgArenaU(d + 320u);
    r.avbdFlags = pxgArenaU(d + 324u);
    r.maxSubEpochDisp = pxgArenaF(d + 328u);
    r.rigidMaterialCount = pxgArenaU(d + 332u);
    r.vertTetherOffsets = pxgArenaU(d + 336u);
    r.tetherData = pxgArenaU(d + 344u);
    r.basisData = pxgArenaU(d + 352u);
    r.basisScratch = pxgArenaU(d + 360u);
    return r;
}

struct AvbdClothMetaW
{
    uint posPtr;
    uint velPtr;
    uint accumPtr;
    uint deltaPtr;
    uint restPosPtr;
    uint triIndicesPtr;
    uint vertBase;
    uint nbVerts;
    uint triBase;
    uint nbTris;
    uint hingeBase;
    uint nbHinges;
    uint elemIndex;
    uint remapIndex;
    float restOffset;
    float contactOffset;
    float selfFilterDist;
    float linearDamping;
    float maxVel;
    float dynamicFriction;
    float ogcRadius;
    float charEdgeLen;
    float selfQueryDist;
    float interHalfRadius;
    float arealStiff;
    float maxSubDisp;
};

AvbdClothMetaW avbdLdMetaW(uint metasPtr, uint slot)
{
    const uint m = metasPtr + slot * 128u;
    AvbdClothMetaW r;
    r.posPtr = pxgArenaU(m + 0u);
    r.velPtr = pxgArenaU(m + 8u);
    r.accumPtr = pxgArenaU(m + 16u);
    r.deltaPtr = pxgArenaU(m + 24u);
    r.restPosPtr = pxgArenaU(m + 32u);
    r.triIndicesPtr = pxgArenaU(m + 40u);
    r.vertBase = pxgArenaU(m + 48u);
    r.nbVerts = pxgArenaU(m + 52u);
    r.triBase = pxgArenaU(m + 56u);
    r.nbTris = pxgArenaU(m + 60u);
    r.hingeBase = pxgArenaU(m + 64u);
    r.nbHinges = pxgArenaU(m + 68u);
    r.elemIndex = pxgArenaU(m + 72u);
    r.remapIndex = pxgArenaU(m + 76u);
    r.restOffset = pxgArenaF(m + 80u);
    r.contactOffset = pxgArenaF(m + 84u);
    r.selfFilterDist = pxgArenaF(m + 88u);
    r.linearDamping = pxgArenaF(m + 92u);
    r.maxVel = pxgArenaF(m + 96u);
    r.dynamicFriction = pxgArenaF(m + 100u);
    r.ogcRadius = pxgArenaF(m + 104u);
    r.charEdgeLen = pxgArenaF(m + 108u);
    r.selfQueryDist = pxgArenaF(m + 112u);
    r.interHalfRadius = pxgArenaF(m + 116u);
    r.arealStiff = pxgArenaF(m + 120u);
    r.maxSubDisp = pxgArenaF(m + 124u);
    return r;
}

PxgAvbdAnalyticObstacle avbdLdObsW(uint obsPtr, uint idx)
{
    const uint a = obsPtr + idx * 96u;
    PxgAvbdAnalyticObstacle o;
    o.mPosType = pxgArenaLdFloat4(a + 0u);
    o.mQuat = pxgArenaLdFloat4(a + 16u);
    o.mGeomFriction = pxgArenaLdFloat4(a + 32u);
    o.mLinVelRest = pxgArenaLdFloat4(a + 48u);
    o.mAngVelFlags = pxgArenaLdFloat4(a + 64u);
    o.mComPad = pxgArenaLdFloat4(a + 80u);
    return o;
}
#endif

// ---------------------------------------------------------------------------
// Portable Math, Geometry & OGC Activation Helpers

struct AvbdMat3
{
    float3 c0;
    float3 c1;
    float3 c2;
};

AvbdMat3 avbdMat3Zero()
{
    AvbdMat3 m;
    m.c0 = float3(0.0f, 0.0f, 0.0f);
    m.c1 = float3(0.0f, 0.0f, 0.0f);
    m.c2 = float3(0.0f, 0.0f, 0.0f);
    return m;
}

AvbdMat3 avbdMat3Diag(float d)
{
    AvbdMat3 m;
    m.c0 = float3(d, 0.0f, 0.0f);
    m.c1 = float3(0.0f, d, 0.0f);
    m.c2 = float3(0.0f, 0.0f, d);
    return m;
}

AvbdMat3 avbdMat3Add(AvbdMat3 a, AvbdMat3 b)
{
    AvbdMat3 m;
    m.c0 = a.c0 + b.c0;
    m.c1 = a.c1 + b.c1;
    m.c2 = a.c2 + b.c2;
    return m;
}

AvbdMat3 avbdMat3OuterScale(float3 a, float3 b, float s)
{
    AvbdMat3 m;
    m.c0 = a * (b.x * s);
    m.c1 = a * (b.y * s);
    m.c2 = a * (b.z * s);
    return m;
}

bool avbdSolveSym3(AvbdMat3 A, float3 rhs, bool sheet, out float3 x)
{
    // The chart uses one unregularized Cholesky factorization, as in avbdFactorNodal3.
    // Preserve the normalized regularization policy of the multi-cloth program.
    x = float3(0.0f, 0.0f, 0.0f);
    const float tr = (abs(A.c0.x) + abs(A.c1.y) + abs(A.c2.z)) * (1.0f / 3.0f);
    if (!(tr > 1.0e-20f) || !isfinite(tr))
        return false;

    const float invScale = sheet ? 1.0f : 1.0f / tr;
    const AvbdMat3 An = AvbdMat3(A.c0 * invScale, A.c1 * invScale, A.c2 * invScale);
    const float3 b = rhs * invScale;

    float l00 = 0.0f, l10 = 0.0f, l20 = 0.0f, l11 = 0.0f, l21 = 0.0f, l22 = 0.0f;
    float reg = 0.0f;
    bool ok = false;

    for (uint attempt = 0u; attempt < (sheet ? 1u : 4u); ++attempt)
    {
        const float d0 = An.c0.x + reg;
        if (d0 > 1.0e-11f)
        {
            l00 = sqrt(d0);
            const float inv0 = 1.0f / l00;
            l10 = An.c0.y * inv0;
            l20 = An.c0.z * inv0;
            const float d1 = (An.c1.y + reg) - l10 * l10;
            if (d1 > 1.0e-11f)
            {
                l11 = sqrt(d1);
                const float inv1 = 1.0f / l11;
                l21 = (An.c1.z - l20 * l10) * inv1;
                const float d2 = (An.c2.z + reg) - l20 * l20 - l21 * l21;
                if (d2 > 1.0e-11f)
                {
                    l22 = sqrt(d2);
                    ok = true;
                    break;
                }
            }
        }
        reg = (attempt == 0u) ? 2.0e-7f : ((attempt == 1u) ? 4.0e-6f : 1.0e-4f);
    }

    if (!ok)
        return false;

    const float y0 = b.x / l00;
    const float y1 = (b.y - l10 * y0) / l11;
    const float y2 = (b.z - l20 * y0 - l21 * y1) / l22;

    const float z2 = y2 / l22;
    const float z1 = (y1 - l21 * z2) / l11;
    const float z0 = (y0 - l10 * z1 - l20 * z2) / l00;
    x = float3(z0, z1, z2);
    return isfinite(z0) && isfinite(z1) && isfinite(z2);
}

void avbdEvalCorotatedMembrane(
    float3 x0, float3 x1, float3 x2,
    float4 dm,
    float area, float mu, float lam,
    uint corner, bool sheet, float maxTravel,
    out float3 outGrad,
    out AvbdMat3 outH,
    out float outEnergy)
{
    const float3 e = x1 - x0;
    const float3 f = x2 - x0;
    const float3 F0 = e * dm.x + f * dm.z;
    const float3 F1 = e * dm.y + f * dm.w;

    const float I1 = dot(F0, F0) + dot(F1, F1);
    const float3 fnVec = cross(F0, F1);
    const float J = length(fnVec);

    float3 nTri;
    if (J > 1.0e-8f)
    {
        nTri = fnVec / J;
    }
    else
    {
        const float l0 = dot(F0, F0);
        const float l1 = dot(F1, F1);
        const float3 dom = (l0 >= l1) ? F0 : F1;
        const float domLen = length(dom);
        const float3 domDir = (domLen > 1.0e-8f) ? (dom / domLen) : float3(1.0f, 0.0f, 0.0f);
        nTri = avbdOrthoPerp(domDir);
    }

    const float S1 = sqrt(max(I1 + 2.0f * J, 1.0e-12f));
    float3 r0;
    float3 r1;
    if (S1 > 1.0e-5f)
    {
        const float invS1 = 1.0f / S1;
        r0 = (F0 + cross(F1, nTri)) * invS1;
        r1 = (F1 + cross(nTri, F0)) * invS1;
        if (!sheet)
        {
            const float r0L = length(r0);
            r0 = r0L>1.0e-6f ? r0/r0L : avbdOrthoPerp(nTri);
            r1 = cross(nTri,r0);
        }
    }
    else
    {
        r0 = avbdOrthoPerp(nTri);
        r1 = cross(nTri, r0);
    }

    float s = 0.0f, t = 0.0f;
    if (corner == 0u) { s = -(dm.x + dm.z); t = -(dm.y + dm.w); }
    else if (corner == 1u) { s = dm.x; t = dm.y; }
    else { s = dm.z; t = dm.w; }

    const float u = mu * area;
    const float l = lam * area;
    const float trEps = (sheet ? J : S1) - (sheet ? 1.0f : 2.0f);
    outEnergy = u * max(0.0f, I1 - 2.0f * S1 + 2.0f) + 0.5f * l * trEps * trEps;

    if (sheet)
    {
        // SurfacePrimal.cuh. Only the curvature transverse to the fixed
        // opposite edge can be released inside the admissible travel ball.
        const float3 arm = F1*s - F0*t;
        const float arm2 = dot(arm, arm);
        const float shape2 = s*s + t*t;
        const float frozen = 2.0f*u*shape2 + l*arm2;
        outGrad = (2.0f*u)*((F0-r0)*s + (F1-r1)*t) + cross(arm, nTri)*(l*trEps);
        outH = avbdMat3Diag(frozen);
        if (arm2 > 0.0f && J > 0.0f)
        {
            const float ratio = arm2/J;
            const float released = (2.0f*u*(shape2+ratio)/S1 + l*ratio)/(1.0f + sqrt(arm2)*maxTravel/J);
            const float3 along = arm * rsqrt(arm2);
            const float3 across = cross(nTri, along);
            outH = avbdMat3OuterScale(along, along, 2.0f*u*shape2);
            outH = avbdMat3Add(outH, avbdMat3OuterScale(across, across, frozen));
            outH = avbdMat3Add(outH, avbdMat3OuterScale(nTri, nTri, max(0.0f, frozen-released)));
        }
        return;
    }

    const float3 wR = r0 * s + r1 * t;
    outGrad = (2.0f * u) * ((F0 - r0) * s + (F1 - r1) * t) + (l * trEps) * wR;

    const float ss = s * s + t * t;
    const float kTan = 2.0f * u * ss;
    AvbdMat3 H = avbdMat3OuterScale(r0, r0, kTan);
    H = avbdMat3Add(H, avbdMat3OuterScale(r1, r1, kTan));
    H = avbdMat3Add(H, avbdMat3OuterScale(wR, wR, l));

    const float kGeom = max(0.0f, ((2.0f * u + l) * trEps / max(S1, 1.0e-4f)) * ss);
    if (kGeom > 0.0f)
        H = avbdMat3Add(H, avbdMat3OuterScale(nTri, nTri, kGeom));
    outH = H;
}

float avbdEvalCorotatedMembraneEnergy(float3 x0, float3 x1, float3 x2, float4 dm, float area, float mu, float lam, bool sheet)
{
    const float3 e = x1 - x0;
    const float3 f = x2 - x0;
    const float3 F0 = e * dm.x + f * dm.z;
    const float3 F1 = e * dm.y + f * dm.w;
    const float I1 = dot(F0, F0) + dot(F1, F1);
    const float J = length(cross(F0, F1));
    const float S1 = sqrt(max(I1 + 2.0f * J, 1.0e-12f));
    const float u = mu * area;
    const float l = lam * area;
    const float trEps = (sheet ? J : S1) - (sheet ? 1.0f : 2.0f);
    return u * max(0.0f, I1 - 2.0f * S1 + 2.0f) + 0.5f * l * trEps * trEps;
}

float3 avbdQuatRotate(float4 q, float3 v)
{
    const float3 qv = q.xyz;
    const float3 t = 2.0f * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

float3 avbdQuatRotateInv(float4 q, float3 v)
{
    return avbdQuatRotate(float4(-q.xyz, q.w), v);
}

float3 avbdOrthoPerp(float3 n)
{
    const float3 axis = (abs(n.x) < 0.8f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    const float3 t = cross(axis, n);
    const float len = length(t);
    return (len > 1.0e-8f) ? (t / len) : float3(0.0f, 1.0f, 0.0f);
}

float3 avbdClosestPtTriangle(float3 p, float3 a, float3 b, float3 c, out float w0, out float w1, out float w2)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { w0 = 1.0f; w1 = 0.0f; w2 = 0.0f; return a; }

    const float3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { w0 = 0.0f; w1 = 1.0f; w2 = 0.0f; return b; }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        const float v = d1 / max(1.0e-20f, d1 - d3);
        w0 = 1.0f - v; w1 = v; w2 = 0.0f;
        return a + ab * v;
    }

    const float3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { w0 = 0.0f; w1 = 0.0f; w2 = 1.0f; return c; }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        const float w = d2 / max(1.0e-20f, d2 - d6);
        w0 = 1.0f - w; w1 = 0.0f; w2 = w;
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    {
        const float w = (d4 - d3) / max(1.0e-20f, (d4 - d3) + (d5 - d6));
        w0 = 0.0f; w1 = 1.0f - w; w2 = w;
        return b + (c - b) * w;
    }

    const float denom = 1.0f / max(1.0e-20f, va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    w0 = 1.0f - v - w; w1 = v; w2 = w;
    return a + ab * v + ac * w;
}

void avbdClosestPtEdgeEdge(float3 e0v0, float3 e0v1, float3 e1v0, float3 e1v1, out float s, out float t)
{
    const float3 r0 = e0v1 - e0v0;
    const float3 r1 = e1v1 - e1v0;
    const float r0Len2 = dot(r0, r0);
    const float r1Len2 = dot(r1, r1);
    if (r0Len2 < 1.0e-18f || r1Len2 < 1.0e-18f)
    {
        s = 0.0f;
        t = 0.0f;
        return;
    }

    float bestS = 0.0f;
    float bestT = clamp(dot(e0v0 - e1v0, r1) / r1Len2, 0.0f, 1.0f);
    float3 diff0 = e0v0 - (e1v0 + r1 * bestT);
    float bestD2 = dot(diff0, diff0);
    bool bestInterior = false;

    const float cS0 = 1.0f;
    const float cT0 = clamp(dot(e0v1 - e1v0, r1) / r1Len2, 0.0f, 1.0f);
    const float3 df0 = (e0v0 + r0 * cS0) - (e1v0 + r1 * cT0);
    const float d2_0 = dot(df0, df0);
    if (d2_0 < bestD2)
    {
        bestD2 = d2_0;
        bestS = cS0;
        bestT = cT0;
    }

    const float cS1 = clamp(dot(e1v0 - e0v0, r0) / r0Len2, 0.0f, 1.0f);
    const float cT1 = 0.0f;
    const float3 df1 = (e0v0 + r0 * cS1) - (e1v0 + r1 * cT1);
    const float d2_1 = dot(df1, df1);
    if (d2_1 < bestD2)
    {
        bestD2 = d2_1;
        bestS = cS1;
        bestT = cT1;
    }

    const float cS2 = clamp(dot(e1v1 - e0v0, r0) / r0Len2, 0.0f, 1.0f);
    const float cT2 = 1.0f;
    const float3 df2 = (e0v0 + r0 * cS2) - (e1v0 + r1 * cT2);
    const float d2_2 = dot(df2, df2);
    if (d2_2 < bestD2)
    {
        bestD2 = d2_2;
        bestS = cS2;
        bestT = cT2;
    }

    const float r0Len = sqrt(r0Len2);
    const float r1Len = sqrt(r1Len2);
    const float3 u0 = r0 / r0Len;
    const float3 u1 = r1 / r1Len;
    const float3 d = e1v0 - e0v0;
    const float3 crossU = cross(u0, u1);
    const float det = dot(crossU, crossU);

    if (det > 1.0e-6f)
    {
        const float invDet = 1.0f / det;
        const float sC = dot(cross(d, u1), crossU) * (invDet / r0Len);
        const float tC = dot(cross(d, u0), crossU) * (invDet / r1Len);
        if (sC >= 0.0f && sC <= 1.0f && tC >= 0.0f && tC <= 1.0f)
        {
            const float3 df = (e0v0 + r0 * sC) - (e1v0 + r1 * tC);
            const float d2C = dot(df, df);
            const bool isInt = (sC > 1.0e-6f && sC < 1.0f - 1.0e-6f && tC > 1.0e-6f && tC < 1.0f - 1.0e-6f);
            if (d2C < bestD2 || (isInt && !bestInterior && d2C <= bestD2 + 1.0e-10f))
            {
                bestD2 = d2C;
                bestS = sC;
                bestT = tC;
                bestInterior = isInt;
            }
        }
    }

    if (det <= 1.0e-4f)
    {
        const float t0 = dot(e0v0 - e1v0, r1) / r1Len2;
        const float t1 = dot(e0v1 - e1v0, r1) / r1Len2;
        const float tLo = max(0.0f, min(t0, t1));
        const float tHi = min(1.0f, max(t0, t1));
        if (tHi > tLo + 1.0e-4f)
        {
            const float span = tHi - tLo;
            const float samples[5] = { tLo + 0.02f * span, tLo + 0.25f * span, 0.5f * (tLo + tHi), tLo + 0.75f * span, tHi - 0.02f * span };
            for (uint k = 0u; k < 5u; ++k)
            {
                const float tS = samples[k];
                const float3 pt1 = e1v0 + r1 * tS;
                const float sS = clamp(dot(pt1 - e0v0, r0) / r0Len2, 0.0f, 1.0f);
                const float3 pt0 = e0v0 + r0 * sS;
                const float3 df = pt1 - pt0;
                const float d2S = dot(df, df);
                const bool isInt = (sS > 1.0e-6f && sS < 1.0f - 1.0e-6f && tS > 1.0e-6f && tS < 1.0f - 1.0e-6f);
                if (d2S < bestD2 || (isInt && !bestInterior && d2S <= bestD2 + 1.0e-10f))
                {
                    bestD2 = d2S;
                    bestS = sS;
                    bestT = tS;
                    bestInterior = isInt;
                }
            }
        }
    }

    s = bestS;
    t = bestT;
}

// Signed separation & outward unit normal for analytic obstacle
float avbdEvalAnalyticSdf(PxgAvbdAnalyticObstacle obs, float3 p, out float3 nWorld)
{
    const uint obsType = asuint(obs.mPosType.w);
    const float3 rel = p - obs.mPosType.xyz;
    if (obsType == 0u) // Plane (normal is local +X)
    {
        nWorld = normalize(avbdQuatRotate(obs.mQuat, float3(1.0f, 0.0f, 0.0f)));
        return dot(rel, nWorld);
    }
    if (obsType == 1u) // Sphere
    {
        const float R = obs.mGeomFriction.x;
        const float dist = length(rel);
        nWorld = (dist > 1.0e-7f) ? (rel / dist) : float3(0.0f, 1.0f, 0.0f);
        return dist - R;
    }
    if (obsType == 2u) // Capsule (local X axis)
    {
        const float R = obs.mGeomFriction.x;
        const float hh = obs.mGeomFriction.y;
        const float3 loc = avbdQuatRotateInv(obs.mQuat, rel);
        const float3 segPt = float3(clamp(loc.x, -hh, hh), 0.0f, 0.0f);
        const float3 d = loc - segPt;
        const float dist = length(d);
        const float3 nLoc = (dist > 1.0e-7f) ? (d / dist) : float3(0.0f, 1.0f, 0.0f);
        nWorld = normalize(avbdQuatRotate(obs.mQuat, nLoc));
        return dist - R;
    }
    // Box (halfExtents in mGeomFriction.xyz)
    const float3 he = obs.mGeomFriction.xyz;
    const float3 loc = avbdQuatRotateInv(obs.mQuat, rel);
    const float3 q = abs(loc) - he;
    const float outDist = length(max(q, float3(0.0f, 0.0f, 0.0f)));
    const float inDist = min(max(q.x, max(q.y, q.z)), 0.0f);
    const float sdf = outDist + inDist;
    float3 nLoc = float3(0.0f, 1.0f, 0.0f);
    if (outDist > 1.0e-6f)
    {
        nLoc = normalize(max(q, float3(0.0f, 0.0f, 0.0f)) * sign(loc));
    }
    else
    {
        if (q.x >= q.y && q.x >= q.z) nLoc = float3(loc.x >= 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f);
        else if (q.y >= q.z) nLoc = float3(0.0f, loc.y >= 0.0f ? 1.0f : -1.0f, 0.0f);
        else nLoc = float3(0.0f, 0.0f, loc.z >= 0.0f ? 1.0f : -1.0f);
    }
    nWorld = normalize(avbdQuatRotate(obs.mQuat, nLoc));
    return sdf;
}

float3 avbdEvalObsSurfaceVel(PxgAvbdAnalyticObstacle obs, float3 worldPt)
{
    const float3 arm = worldPt - obs.mComPad.xyz;
    return obs.mLinVelRest.xyz + cross(obs.mAngVelFlags.xyz, arm);
}

// ---------------------------------------------------------------------------
// OGC C2 Quadratic-to-Log Normal Envelope & Resolvent (DyAvbdOgcActivation.h)

float avbdOgcNormalResolvent(float trial, float rho, float r, float kc)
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
    const float root = sqrt(trial * trial + 4.0f * product);
    return (trial >= 0.0f) ? 0.5f * (trial + root) : (2.0f * product) / max(1.0e-20f, root - trial);
}

void avbdOgcNormalEnvelope(float d, float lambdaN, float rho, float r, float kc, out float outForce, out float outHessian)
{
    outForce = 0.0f;
    outHessian = 0.0f;
    if (!(rho > 0.0f))
        return;
    const float f = avbdOgcNormalResolvent(-lambdaN - rho * d, rho, r, kc);
    if (!(f > 0.0f))
        return;
    outForce = f;
    if (!(r > 0.0f))
    {
        outHessian = rho;
        return;
    }
    const float tau = 0.5f * r;
    const float transition = kc * tau;
    if (f <= transition)
    {
        outHessian = rho / (1.0f + rho / kc);
    }
    else
    {
        const float A = transition * tau;
        outHessian = rho / (1.0f + (rho / f) * (A / f));
    }
}

float2 avbdProjectCoulomb(float2 lamT, float limit)
{
    const float mag = length(lamT);
    if (limit <= 0.0f)
        return float2(0.0f, 0.0f);
    return (mag > limit) ? (lamT * (limit / mag)) : lamT;
}

bool avbdNodalTrianglePathCheck(float3 startNormal, float3 endNormal)
{
    const float3 delta = endNormal - startNormal;
    const float d = dot(delta, delta);
    const float t = (d > 1.0e-20f) ? clamp(-dot(startNormal, delta) / d, 0.0f, 1.0f) : 0.0f;
    const float scale = max(dot(startNormal, startNormal), dot(endNormal, endNormal));
    const float3 mid = startNormal + delta * t;
    return (scale > 0.0f) && (dot(mid, mid) > 1.0e-5f * scale);
}

float avbdMinGap(float r)
{
    return max(1.0e-6f, min(1.0e-4f, 0.002f * r));
}

void avbdEvalObsClearances(
    PxgAvbdAnalyticObstacle obs,
    float restOff,
    float ogcR,
    float hChar,
    out float rHard,
    out float rTriHard,
    out float rObs,
    out float sag)
{
    const uint obsType = asuint(obs.mPosType.w);
    const float obsRest = max(0.0f, obs.mLinVelRest.w);
    sag = 0.0f;
    if (obsType == 1u || obsType == 2u)
    {
        const float R = max(obs.mGeomFriction.x, 1.0e-3f);
        const float halfH2 = 0.5f * hChar * hChar;
        sag = halfH2 / (sqrt(R * R + halfH2) + R);
    }
    else if (obsType == 3u)
    {
        sag = 0.08f * hChar;
    }
    rTriHard = 0.76f * restOff + obsRest;
    rHard = max(1.12f * restOff + obsRest, rTriHard + 1.05f * sag);
    rObs = max(1.45f * ogcR + obsRest, rHard + 0.33f * ogcR);
}

float3 avbdClampLipschitzObsShift(
    float3 startPos,
    float3 uShift,
    PxgAvbdAnalyticObstacle obs,
    float restOff,
    float ogcR,
    float hChar,
    float dt,
    float lipSlope)
{
    float rHardObs = 0.0f, rTriHardObs = 0.0f, rObsVal = 0.0f, sagObs = 0.0f;
    avbdEvalObsClearances(obs, restOff, ogcR, hChar, rHardObs, rTriHardObs, rObsVal, sagObs);
    float3 n0 = float3(0.0f, 1.0f, 0.0f);
    const float sdf0 = avbdEvalAnalyticSdf(obs, startPos, n0);
    const float s = max(0.0f, sdf0 - rHardObs);
    const float3 uSurf = avbdEvalObsSurfaceVel(obs, startPos) * dt;
    float3 uRel = uShift - uSurf;
    const float uN = dot(uRel, n0);
    const float3 uTan = uRel - n0 * uN;
    const float uNClamped = max(uN, -lipSlope * s);
    float3 pEnd = startPos + uSurf + uTan + n0 * uNClamped;
    float3 nEnd = float3(0.0f, 1.0f, 0.0f);
    const float sdfEnd = avbdEvalAnalyticSdf(obs, pEnd, nEnd);
    const float minEndSdf = rHardObs + 0.5f * s;
    if (sdfEnd < minEndSdf)
        pEnd += nEnd * (minEndSdf - sdfEnd);
    return pEnd - startPos;
}

void avbdObsTangentBasis(float3 nStart, float3 nCur, out float3 outT0, out float3 outT1)
{
    const float3 tStart = avbdOrthoPerp(nStart);
    float3 t0 = tStart - nCur * dot(tStart, nCur);
    const float t0L = length(t0);
    outT0 = (t0L > 1.0e-5f) ? (t0 / t0L) : avbdOrthoPerp(nCur);
    outT1 = cross(nCur, outT0);
}

float3 avbdApplyObsWarmContactAndFriction(
    float3 startPos,
    float3 hatPos,
    float3 curShift,
    PxgAvbdAnalyticObstacle obs,
    float warmLamN,
    float massTerm,
    float vPenInit,
    float vKc,
    float clothFric,
    float restOff,
    float ogcR,
    float hChar,
    float dt,
    float lipSlope,
    bool snapCurvedManifold,
    out float2 outWarmLamT)
{
    outWarmLamT = float2(0.0f, 0.0f);
    float rHardObs = 0.0f, rTriHardObs = 0.0f, rObsVal = 0.0f, sagObs = 0.0f;
    avbdEvalObsClearances(obs, restOff, ogcR, hChar, rHardObs, rTriHardObs, rObsVal, sagObs);
    float3 n0 = float3(0.0f, 1.0f, 0.0f);
    const float sdf0 = avbdEvalAnalyticSdf(obs, startPos, n0);
    const float3 uSurf = avbdEvalObsSurfaceVel(obs, startPos) * dt;

    float fNWarm = 0.0f, hNWarm = 0.0f;
    if (warmLamN < 0.0f && sdf0 < rObsVal * 1.15f)
        avbdOgcNormalEnvelope(max(sdf0, avbdMinGap(rObsVal)), warmLamN, vPenInit, rObsVal, vKc, fNWarm, hNWarm);

    float3 uRel = curShift - uSurf;
    const float mu = max(clothFric, obs.mGeomFriction.w);
    if (fNWarm > 0.0f && mu > 0.0f)
    {
        const float3 uTan = uRel - n0 * dot(uRel, n0);
        const float tanLen = length(uTan);
        if (tanLen > 1.0e-7f)
        {
            const float maxFricDisp = min((mu * fNWarm) / max(massTerm, 1.0e-6f), 0.15f * hChar);
            const float3 deltaFric = -uTan * min(1.0f, maxFricDisp / tanLen);
            uRel += deltaFric;
            float3 t0 = float3(0.0f, 0.0f, 0.0f), t1 = float3(0.0f, 0.0f, 0.0f);
            avbdObsTangentBasis(n0, n0, t0, t1);
            const float3 fTInit = -deltaFric * massTerm;
            outWarmLamT = avbdProjectCoulomb(float2(dot(fTInit, t0), dot(fTInit, t1)), mu * fNWarm);
        }
    }

    const float s = max(0.0f, sdf0 - rHardObs);
    const float uIn = -dot(uRel, n0);
    if (uIn > lipSlope * s)
        uRel += n0 * (uIn - lipSlope * s);

    float3 pEnd = startPos + uSurf + uRel;
    float3 nEnd = float3(0.0f, 1.0f, 0.0f);
    const float sdfEnd = avbdEvalAnalyticSdf(obs, pEnd, nEnd);
    const float minEndSdf = snapCurvedManifold ? rHardObs : (rHardObs + 0.5f * s);
    if (sdfEnd < minEndSdf)
    {
        pEnd += nEnd * (minEndSdf - sdfEnd);
    }
    else if (snapCurvedManifold && warmLamN < 0.0f && asuint(obs.mPosType.w) != 0u &&
             sdf0 <= rObsVal * 1.05f)
    {
        const float targetR = max(sdf0, rObsVal);
        if (sdfEnd > targetR && sdfEnd < targetR + 0.25f * hChar)
            pEnd -= nEnd * (sdfEnd - targetR);
    }
    return pEnd - startPos;
}

float3 avbdClampDualOgcBalls(
    float3 cand,
    float3 anchorPos,
    float bRad,
    float3 startPos,
    float maxStepDisp,
    out bool outClamped)
{
    outClamped = false;
    float3 delta = cand - anchorPos;
    const float dLen = length(delta);
    if (dLen > bRad)
    {
        delta = (dLen > 1.0e-20f) ? (delta * (bRad / dLen)) : float3(0.0f, 0.0f, 0.0f);
        outClamped = true;
    }
    float3 y = anchorPos + delta;
    const float3 stepVec = y - startPos;
    const float stepSq = dot(stepVec, stepVec);
    const float maxSq = maxStepDisp * maxStepDisp;
    if (stepSq > maxSq)
    {
        outClamped = true;
        const float3 p = anchorPos - startPos;
        const float pp = dot(p, p);
        const float dd = dot(delta, delta);
        if (dd > 1.0e-20f && pp < maxSq)
        {
            const float pd = dot(p, delta);
            const float disc = max(0.0f, pd * pd + dd * (maxSq - pp));
            const float s = clamp((-pd + sqrt(disc)) / dd, 0.0f, 1.0f);
            y = anchorPos + delta * s;
        }
        else
        {
            const float sLen = sqrt(stepSq);
            y = startPos + ((sLen > 1.0e-20f) ? (stepVec * (maxStepDisp / sLen)) : float3(0.0f, 0.0f, 0.0f));
        }
    }
    return y;
}

void avbdEvalPenaltyFromInert(
    float kInert,
    float arealStiff,
    out float outPenInit,
    out float outKc,
    out float outPenMax)
{
    const float kSafe = max(kInert, 1.0e-3f);
    const float kBase = max(kSafe, 0.002f * max(arealStiff, 0.0f));
    outPenInit = 4.8f * kBase;
    outKc = 40.0f * kBase;
    outPenMax = 150.0f * outKc;
}

void avbdEvalObsPenaltyFromInert(
    float kInert,
    float arealStiff,
    out float outPenInit,
    out float outKc,
    out float outPenMax)
{
    const float kSafe = max(kInert, 1.0e-3f);
    const float kBase = clamp(max(kSafe, 0.0002f * max(arealStiff, 0.0f)), kSafe, 16.0f * kSafe);
    outPenInit = 4.8f * kBase;
    outKc = 40.0f * kBase;
    outPenMax = 150.0f * outKc;
}

// ---------------------------------------------------------------------------
// Kernel 1: avbd_clothPreIntegrateLaunch
// Keeps posInvMass at x^t, computes xHat, and expands speculativeCCDContactOffset.

#if PXG_WGSL
uint avbdFindClothSlotW(AvbdDescW d, uint gVert)
{
    for (uint c = 0u; c < d.nbActiveCloths; ++c)
    {
        const AvbdClothMetaW m = avbdLdMetaW(d.clothMetas, c);
        if (gVert >= m.vertBase && gVert < m.vertBase + m.nbVerts)
            return c;
    }
    return 0u;
}
#else
uint avbdFindClothSlot(PxgAvbdGlobalDesc* d, uint gVert)
{
    for (uint c = 0u; c < d->mNbActiveCloths; ++c)
    {
        const PxgAvbdClothMeta m = d->mClothMetas[c];
        if (gVert >= m.mVertBase && gVert < m.mVertBase + m.mNbVerts)
            return c;
    }
    return 0u;
}
#endif

#if PXG_WGSL
// The arena stores descriptors in atomic words. Read the dispatch constants
// once per workgroup. A multi-sheet pair still resolves both of its slots.
groupshared AvbdDescW avbdContactDesc;
groupshared AvbdClothMetaW avbdContactChart;
groupshared uint avbdContactCount;

void avbdCacheContactInput(uint thread, uint descPtr, uint countPtr)
{
    if ((thread & 255u) == 0u)
    {
        const AvbdDescW desc = avbdLdDescW(descPtr);
        avbdContactDesc = desc;
        avbdContactChart = avbdLdMetaW(desc.clothMetas,0u);
        avbdContactCount = countPtr!=0u ? pxgArenaU(countPtr) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
}
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothPreIntegrateLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint speculativeCCDContactOffsetPtr,
    uint updateContactPairsPtr,
    uint VTContactCountsPtr,
    uint EEContactCountsPtr
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    float* speculativeCCDContactOffsetPtr,
    uint8_t* updateContactPairsPtr,
    uint* VTContactCountsPtr,
    uint* EEContactCountsPtr
#endif
)
{
#if PXG_WGSL
    avbdCacheContactInput(dispatchThreadId.x,avbdDescPtr,0u);
#endif
    const uint gVert = dispatchThreadId.x;
#if PXG_WGSL
    const AvbdDescW d = avbdContactDesc;
    if (gVert == 0u)
    {
        pxgArenaStU8(updateContactPairsPtr, 1u);
        pxgArenaSetU(VTContactCountsPtr, 0u);
        pxgArenaSetU(EEContactCountsPtr, 0u);
    }
    if (gVert >= d.totalVerts)
        return;

    AvbdClothMetaW m = avbdContactChart;
    if (d.nbActiveCloths>1u) m = avbdLdMetaW(d.clothMetas,avbdFindClothSlotW(d,gVert));
    const uint lv = gVert - m.vertBase;
    const float4 posInv = pxgArenaLdFloat4(m.posPtr + lv * 16u);
    const float4 velInv = pxgArenaLdFloat4(m.velPtr + lv * 16u);
#else
    if (gVert == 0u)
    {
        *updateContactPairsPtr = 1u;
        *VTContactCountsPtr = 0u;
        *EEContactCountsPtr = 0u;
    }
    if (gVert >= avbdDescPtr->mTotalVerts)
        return;

    const uint slot = avbdFindClothSlot(avbdDescPtr, gVert);
    const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
    const uint lv = gVert - m.mVertBase;
    const float4 posInv = m.mPositionInvMassPtr[lv];
    const float4 velInv = m.mVelocityInvMassPtr[lv];
    const float dt = avbdDescPtr->mDt;
    const float3 grav = float3(avbdDescPtr->mGravityX, avbdDescPtr->mGravityY, avbdDescPtr->mGravityZ);
#endif

#if PXG_WGSL
    const float dt = d.dt;
    const float3 grav = d.gravity;
    const float maxVel = m.maxVel;
    const uint accumPtr = m.accumPtr;
    const uint deltaPtr = m.deltaPtr;
    const uint remapIdx = m.remapIndex;
#else
    const float maxVel = m.mMaxLinearVelocity;
    const uint remapIdx = m.mGpuRemapIndex;
#endif

    const float invM = posInv.w;
    float3 vel = velInv.xyz;
    if (invM > 0.0f)
        vel += grav * dt;

    const float vMag = length(vel);
    if (maxVel < 1.0e20f && vMag > maxVel && vMag > 1.0e-8f)
        vel *= (maxVel / vMag);

    const float3 disp = vel * dt;
    const float3 xHatPos = posInv.xyz + disp;
    const float dispLen = length(disp);

#if PXG_WGSL
    const float4 prevSolved4 = pxgArenaLdFloat4(d.xStart + gVert * 16u);
    const float3 prevDiff = posInv.xyz - prevSolved4.xyz;
    const float suppFrac = ((d.avbdFlags & 1u) != 0u && invM > 0.0f && dot(prevDiff, prevDiff) <= 1.0e-8f)
        ? clamp(prevSolved4.w, 0.0f, 1.0f)
        : 0.0f;
    pxgArenaStFloat4(d.xStart + gVert * 16u, posInv);
    pxgArenaStFloat4(d.xHat + gVert * 16u, float4(xHatPos, invM));
    pxgArenaStFloat4(d.xColorSnap + gVert * 16u, float4(posInv.xyz, suppFrac));
    pxgArenaStFloat4(accumPtr + lv * 16u, float4(0.0f, 0.0f, 0.0f, invM));
    pxgArenaStFloat4(deltaPtr + lv * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    pxgArenaAtomicMaxU(speculativeCCDContactOffsetPtr + remapIdx * 4u, asuint(dispLen));
#else
    const float4 prevSolved4 = avbdDescPtr->mXStart[gVert];
    const float3 prevDiff = posInv.xyz - prevSolved4.xyz;
    const float suppFrac = ((avbdDescPtr->mAvbdFlags & 1u) != 0u && invM > 0.0f && dot(prevDiff, prevDiff) <= 1.0e-8f)
        ? clamp(prevSolved4.w, 0.0f, 1.0f)
        : 0.0f;
    avbdDescPtr->mXStart[gVert] = posInv;
    avbdDescPtr->mXHat[gVert] = float4(xHatPos, invM);
    avbdDescPtr->mXColorSnap[gVert] = float4(posInv.xyz, suppFrac);
    m.mAccumulatedDeltaPosPtr[lv] = float4(0.0f, 0.0f, 0.0f, invM);
    m.mDeltaPosPtr[lv] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint* uOff = (uint*)(&speculativeCCDContactOffsetPtr[remapIdx]);
    InterlockedMax(*uOff, asuint(dispLen));
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: avbd_clothInflateContactDistLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothInflateContactDistLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint bpOutPtr,
    uint bpElems,
    uint npOutPtr,
    uint npElems,
    uint specOffPtr
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    float* bpOutPtr,
    uint bpElems,
    float* npOutPtr,
    uint npElems,
    float* specOffPtr
#endif
)
{
    const uint c = dispatchThreadId.x;
#if PXG_WGSL
    const AvbdDescW d = avbdLdDescW(avbdDescPtr);
    if (c >= d.nbActiveCloths)
        return;
    const uint mAddr = d.clothMetas + c * 128u;
    const AvbdClothMetaW m = avbdLdMetaW(d.clothMetas, c);
    const float maxEpoch = max(d.maxSubEpochDisp, 1.0e-3f);
    const float relCap = clamp(max(1.60f * m.ogcRadius, 0.72f * m.charEdgeLen), 1.0e-3f, maxEpoch);
    const float liveStepDisp = (specOffPtr != 0u) ? max(0.0f, pxgArenaF(specOffPtr + m.remapIndex * 4u)) : maxEpoch;
    if (bpElems == 0u)
    {
        // writeSurfaceQueryDistance: the search radius includes the free
        // travel, but neither the rest offset nor the row gap is inflated.
        if (m.elemIndex < npElems)
            pxgArenaSetF(npOutPtr + m.elemIndex * 4u, m.contactOffset + liveStepDisp);
        return;
    }
    const float liveSubDisp = clamp(max(1.08f * liveStepDisp, max(1.45f * m.ogcRadius, 0.35f * m.charEdgeLen)), 1.0e-3f, relCap);
    const float liveSelfQuery = max(2.4f * m.ogcRadius, max(2.0f * m.contactOffset, 2.85f * liveSubDisp));
    const float liveInterHalf = max(m.contactOffset, 1.35f * m.ogcRadius + max(0.45f * m.charEdgeLen, 1.15f * liveSubDisp));
    pxgArenaSetF(mAddr + 112u, liveSelfQuery);
    pxgArenaSetF(mAddr + 116u, liveInterHalf);
    pxgArenaSetF(mAddr + 124u, liveSubDisp);
    const uint elemIdx = m.elemIndex;
    if (elemIdx < bpElems)
        pxgArenaSetF(bpOutPtr + elemIdx * 4u, max(pxgArenaF(bpOutPtr + elemIdx * 4u), 0.5f * liveSelfQuery));
    if (elemIdx < npElems)
        pxgArenaSetF(npOutPtr + elemIdx * 4u, max(pxgArenaF(npOutPtr + elemIdx * 4u), liveInterHalf));
#else
    if (c >= avbdDescPtr->mNbActiveCloths)
        return;
    PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[c];
    const float maxEpoch = max(avbdDescPtr->mMaxSubEpochDisp, 1.0e-3f);
    const float relCap = clamp(max(1.60f * m.mOgcRadius, 0.72f * m.mCharEdgeLen), 1.0e-3f, maxEpoch);
    const float liveStepDisp = (specOffPtr != (float*)0) ? max(0.0f, specOffPtr[m.mGpuRemapIndex]) : maxEpoch;
    if (bpElems == 0u)
    {
        // writeSurfaceQueryDistance: the search radius includes the free
        // travel, but neither the rest offset nor the row gap is inflated.
        if (m.mElementIndex < npElems)
            npOutPtr[m.mElementIndex] = m.mContactOffset + liveStepDisp;
        return;
    }
    const float liveSubDisp = clamp(max(1.08f * liveStepDisp, max(1.45f * m.mOgcRadius, 0.35f * m.mCharEdgeLen)), 1.0e-3f, relCap);
    const float liveSelfQuery = max(2.4f * m.mOgcRadius, max(2.0f * m.mContactOffset, 2.85f * liveSubDisp));
    const float liveInterHalf = max(m.mContactOffset, 1.35f * m.mOgcRadius + max(0.45f * m.mCharEdgeLen, 1.15f * liveSubDisp));
    avbdDescPtr->mClothMetas[c].mSelfQueryDist = liveSelfQuery;
    avbdDescPtr->mClothMetas[c].mInterHalfRadius = liveInterHalf;
    avbdDescPtr->mClothMetas[c].mMaxSubDisp = liveSubDisp;
    const uint elemIdx = m.mElementIndex;
    if (elemIdx < bpElems)
        bpOutPtr[elemIdx] = max(bpOutPtr[elemIdx], 0.5f * liveSelfQuery);
    if (elemIdx < npElems)
        npOutPtr[elemIdx] = max(npOutPtr[elemIdx], liveInterHalf);
#endif
}

// ---------------------------------------------------------------------------
// SurfaceRowSeed.h / SurfacePrimal.cuh (9b674f3). A prescribed NP
// support occupies the same row and per-node incidence as other contacts.
// NormalC0 = (end normal, plane offset including rest), Tan0Mu = (advected
// anchor, friction), Tan1Radius = (seed impulse times dt, slip gain / mobility),
// DualState = (world force, rho). Only the dual pass updates the force.
static const float AVBD_SURFACE_CONDITIONING = 2.0f;
static const float AVBD_PRESCRIBED_ROW = 2.0f;

#if PXG_WGSL
#define AVBD_TABLE AvbdDescW
#define AVBD_F4(a,field,nativeField,i) pxgArenaLdFloat4(a.field + 16u*(i))
#define AVBD_U4(a,field,nativeField,i) pxgArenaLdUint4(a.field + 16u*(i))
#define AVBD_U(a,field,nativeField,i) pxgArenaU(a.field + 4u*(i))
#define AVBD_DESC d
#else
#define AVBD_TABLE PxgAvbdGlobalDesc*
#define AVBD_F4(a,field,nativeField,i) a->nativeField[i]
#define AVBD_U4(a,field,nativeField,i) a->nativeField[i]
#define AVBD_U(a,field,nativeField,i) a->nativeField[i]
#define AVBD_DESC avbdDescPtr
#endif

void avbdRowError(AVBD_TABLE a, uint code)
{
#if PXG_WGSL
    pxgArenaAtomicOr(a.ogcCounts + 4u,code);
#else
    InterlockedOr(a->mOgcCounts[1],code);
#endif
}

void avbdAppendIncidence(AVBD_TABLE a, uint v, uint ref)
{
#if PXG_WGSL
    const uint capacity = a.maxContactsPerVert;
    const uint slot = pxgArenaAtomicAddU(a.vertContactCounts + 4u*v,1u);
    if (slot < capacity)
        pxgArenaSetU(a.vertContactRefs + (v*capacity+slot)*4u,ref);
#else
    const uint capacity = a->mMaxContactsPerVert;
    uint slot = 0u;
    InterlockedAdd(a->mVertContactCounts[v],1u,slot);
    if (slot < capacity)
        a->mVertContactRefs[v*capacity+slot] = ref;
#endif
    if (slot >= capacity) avbdRowError(a,4u);
}

float3 avbdSupportForce(float4 plane, float4 anchorMu, float4 state, float3 p,
    out float sn, out float st)
{
    const float3 n = plane.xyz;
    const float3 d = p - anchorMu.xyz;
    const float fn = min(0.0f, dot(state.xyz, n) + state.w*(dot(n,p) - plane.w));
    sn = fn < 0.0f ? state.w : 0.0f;
    const float metric = state.w / AVBD_SURFACE_CONDITIONING;
    const float3 trial = state.xyz + metric*d;
    const float3 tangent = trial - n*dot(n,trial);
    const float len = length(tangent);
    const float cap = -fn*anchorMu.w;
    const float scale = len > cap ? cap/len : 1.0f;
    st = cap > 0.0f ? metric*scale : 0.0f;
    return n*fn + tangent*scale;
}

float3 avbdSurfaceElasticSeed(AVBD_TABLE a, uint v, float invMass, float dt)
{
    float3 g = float3(0.0f);
    const uint last = AVBD_U(a,vertTriOffsets,mVertTriOffsets,v+1u);
    for (uint j = AVBD_U(a,vertTriOffsets,mVertTriOffsets,v); j < last; ++j)
    {
        const uint ref = AVBD_U(a,vertTriRefs,mVertTriRefs,j);
        const uint f = ref >> 2u;
        const uint4 tri = AVBD_U4(a,triVerts,mTriVerts,f);
        const float4 dm = AVBD_F4(a,triDmInv,mTriDmInv,f);
        const float4 mat = AVBD_F4(a,triMat,mTriMat,f);
        float3 dg;
        AvbdMat3 unused;
        float energy;
        avbdEvalCorotatedMembrane(AVBD_F4(a,xStart,mXStart,tri.x).xyz, AVBD_F4(a,xStart,mXStart,tri.y).xyz,
            AVBD_F4(a,xStart,mXStart,tri.z).xyz, dm, mat.x, mat.y, mat.z, ref & 3u, true, 0.0f, dg, unused, energy);
        g += dg;
    }
    return g*(dt*dt*invMass);
}

// The single-chart prefix ends before the first three-bit self reference.
uint avbdSupportRange(AVBD_TABLE a, uint v, out uint first)
{
#if PXG_WGSL
    const uint capacity = a.maxContactsPerVert;
    const bool enabled = a.nbObstacles == 0u && a.nbHandledObsNodes != 0u;
#else
    const uint capacity = a->mMaxContactsPerVert;
    const bool enabled = a->mNbObstacles == 0u && a->mNbHandledObsNodes != 0u;
#endif
    first = v*capacity;
    return first + (enabled ? min(AVBD_U(a,vertContactCounts,mVertContactCounts,v),capacity) : 0u);
}

float3 avbdProjectSupports(AVBD_TABLE a, uint v, float3 p, float invMass, bool seed)
{
    uint first;
    const uint last = avbdSupportRange(a,v,first);
    if (seed)
    {
        float3 slide = float3(0.0f);
        float leverage = 0.0f;
        for (uint j=first; j<last; ++j)
        {
            const uint ref = AVBD_U(a,vertContactRefs,mVertContactRefs,j);
            const uint i = ref >> 2u;
            const float kind = AVBD_F4(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,i).w;
            if (kind == 0.0f) break;
            if (kind != AVBD_PRESCRIBED_ROW) continue;
            const float4 impulse = AVBD_F4(a,ogcTan1Radius,mOgcTan1Radius,i);
            const float w = AVBD_F4(a,ogcWeights,mOgcWeights,i)[ref & 3u];
            slide += impulse.xyz*(invMass*w);
            leverage += w*w*invMass*impulse.w;
        }
        p += slide/max(1.0f,leverage);
    }
    for (uint j=first; j<last; ++j)
    {
        const uint i = AVBD_U(a,vertContactRefs,mVertContactRefs,j) >> 2u;
        const float kind = AVBD_F4(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,i).w;
        if (kind == 0.0f) break;
        if (kind != AVBD_PRESCRIBED_ROW) continue;
        const float4 plane = AVBD_F4(a,ogcNormalC0,mOgcNormalC0,i);
        p += plane.xyz*max(0.0f,plane.w-dot(plane.xyz,p));
    }
    return p;
}

// Kernel 3: avbd_clothOgcInitBoundsLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothOgcInitBoundsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint subEpoch
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    uint subEpoch
#endif
)
{
#if PXG_WGSL
    avbdCacheContactInput(dispatchThreadId.x,avbdDescPtr,0u);
#endif
    const uint gVert = dispatchThreadId.x;
#if PXG_WGSL
    const AvbdDescW d = avbdContactDesc;
    if (subEpoch == 0u && gVert == 0u)
    {
        pxgArenaSetU(d.ogcCounts + 0u, 0u);
        pxgArenaSetU(d.ogcCounts + 4u, 0u);
        pxgArenaSetU(d.ogcCounts + 8u, asuint(1.0f));
        pxgArenaSetU(d.ogcCounts + 12u, 0u);
    }
    if (gVert >= d.totalVerts)
        return;
    AvbdClothMetaW m = avbdContactChart;
    if (d.nbActiveCloths>1u) m = avbdLdMetaW(d.clothMetas,avbdFindClothSlotW(d,gVert));
    const float initB = max(m.maxSubDisp, 1.0e-3f);
    const float hChar = max(m.charEdgeLen, 1.0e-4f);
    const float ogcR = max(m.ogcRadius, 1.0e-4f);
    const float4 start4 = pxgArenaLdFloat4(d.xStart + gVert * 16u);
    const float suppFrac = clamp(pxgArenaLdFloat4(d.xColorSnap + gVert * 16u).w, 0.0f, 1.0f);
    if (subEpoch == 0u)
    {
        const float4 hat4 = pxgArenaLdFloat4(d.xHat + gVert * 16u);
        if (d.nbObstacles == 0u && d.nbHandledObsNodes != 0u)
        {
            const float3 elastic = avbdSurfaceElasticSeed(AVBD_DESC, gVert, start4.w, d.dt);
            pxgArenaStFloat4(d.basisScratch + 32u*gVert, float4(elastic, 0.0f));
        }
        if (d.sheetRadius>0.0f)
        {
            pxgArenaSetU(d.vertContactCounts + gVert*4u,0u);
            return;
        }
        float3 u0 = (start4.w > 0.0f) ? ((hat4.xyz - d.gravity * (d.dt * d.dt * suppFrac)) - start4.xyz) : float3(0.0f, 0.0f, 0.0f);
        if (start4.w > 0.0f)
        {
            const uint obsLim = min(d.nbObstacles, d.maxObsPerVert);
            const float massTerm = 1.0f / (d.dt * d.dt * start4.w);
            float vPenInit = 0.0f, vKc = 0.0f, vPenMax = 0.0f;
            avbdEvalObsPenaltyFromInert(massTerm, m.arealStiff, vPenInit, vKc, vPenMax);
            float3 uFree = u0;
            for (uint o = 0u; o < obsLim; ++o)
            {
                const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
                const uint dualAddr = d.obstacleDualState + (gVert * d.maxObsPerVert + o) * 16u;
                const float4 prevD = pxgArenaLdFloat4(dualAddr);
                float rHardObs = 0.0f, rTriHardObs = 0.0f, rObsVal = 0.0f, sagObs = 0.0f;
                avbdEvalObsClearances(obs, m.restOffset, ogcR, hChar, rHardObs, rTriHardObs, rObsVal, sagObs);
                float3 n0 = float3(0.0f, 1.0f, 0.0f);
                const float sdf0 = avbdEvalAnalyticSdf(obs, start4.xyz, n0);
                const float warmLamN = (sdf0 <= rObsVal * 1.15f) ? clamp(prevD.x * 0.85f, -vKc * rObsVal, 0.0f) : 0.0f;
                float2 warmLamT = float2(0.0f, 0.0f);
                uFree = avbdApplyObsWarmContactAndFriction(start4.xyz, hat4.xyz, uFree, obs, warmLamN, massTerm, vPenInit, vKc, m.dynamicFriction, m.restOffset, ogcR, hChar, d.dt, 0.30f, false, warmLamT);
                u0 = avbdClampLipschitzObsShift(start4.xyz, u0, obs, m.restOffset, ogcR, hChar, d.dt, 0.30f);
                pxgArenaStFloat4(dualAddr, float4(warmLamN, (warmLamN < 0.0f || sdf0 <= rObsVal) ? vPenInit : 0.0f, warmLamT.x, warmLamT.y));
            }
            const float uLen = length(u0);
            const float uCap = 0.90f * max(d.maxSubEpochDisp, initB);
            if (uLen > uCap)
                u0 *= (uCap / max(uLen, 1.0e-20f));
        }
        pxgArenaStFloat4(d.xDcd + gVert * 16u, float4(start4.xyz, initB));
        pxgArenaStFloat4(m.deltaPtr + (gVert - m.vertBase) * 16u, float4(u0, 0.0f));
        pxgArenaSetU(d.minBoundBits + gVert * 4u, asuint(initB));
        pxgArenaSetU(d.vertContactCounts + gVert * 4u, 0u);
    }
    else
    {
        if (gVert == 0u)
            pxgArenaSetU(d.ogcCounts + 12u, pxgArenaU(d.ogcCounts));
        const float3 u0 = pxgArenaLdFloat4(m.deltaPtr + (gVert - m.vertBase) * 16u).xyz;
        float3 uSum = float3(0.0f, 0.0f, 0.0f);
        float cnt = 0.0f;
        if (start4.w > 0.0f)
        {
            const uint triBeg = pxgArenaU(d.vertTriOffsets + gVert * 4u);
            const uint triEnd = pxgArenaU(d.vertTriOffsets + (gVert + 1u) * 4u);
            for (uint it = triBeg; it < triEnd; ++it)
            {
                const uint gTri = pxgArenaU(d.vertTriRefs + it * 4u) >> 2u;
                const uint4 tv = pxgArenaLdUint4(d.triVerts + gTri * 16u);
                if (tv.x != gVert) { uSum += pxgArenaLdFloat4(m.deltaPtr + (tv.x - m.vertBase) * 16u).xyz; cnt += 1.0f; }
                if (tv.y != gVert) { uSum += pxgArenaLdFloat4(m.deltaPtr + (tv.y - m.vertBase) * 16u).xyz; cnt += 1.0f; }
                if (tv.z != gVert) { uSum += pxgArenaLdFloat4(m.deltaPtr + (tv.z - m.vertBase) * 16u).xyz; cnt += 1.0f; }
            }
        }
        float3 dCo0 = (start4.w > 0.0f) ? ((cnt > 0.0f) ? (0.5f * u0 + 0.5f * (uSum / cnt)) : u0) : float3(0.0f, 0.0f, 0.0f);
        if (start4.w > 0.0f)
        {
            const uint obsLim = min(d.nbObstacles, d.maxObsPerVert);
            for (uint o = 0u; o < obsLim; ++o)
            {
                const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
                dCo0 = avbdClampLipschitzObsShift(start4.xyz, dCo0, obs, m.restOffset, ogcR, hChar, d.dt, 0.32f);
            }
            const float dLen = length(dCo0);
            const float dCap = 0.90f * max(d.maxSubEpochDisp, initB);
            if (dLen > dCap)
                dCo0 *= (dCap / max(dLen, 1.0e-20f));
        }
        pxgArenaStFloat4(d.xColorSnap + gVert * 16u, float4(dCo0, suppFrac));
    }
#else
    if (subEpoch == 0u && gVert == 0u)
    {
        avbdDescPtr->mOgcCounts[0] = 0u;
        avbdDescPtr->mOgcCounts[1] = 0u;
        avbdDescPtr->mOgcCounts[2] = asuint(1.0f);
        avbdDescPtr->mOgcCounts[3] = 0u;
    }
    if (gVert >= avbdDescPtr->mTotalVerts)
        return;
    const uint slot = avbdFindClothSlot(avbdDescPtr, gVert);
    const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
    const float initB = max(m.mMaxSubDisp, 1.0e-3f);
    const float hChar = max(m.mCharEdgeLen, 1.0e-4f);
    const float ogcR = max(m.mOgcRadius, 1.0e-4f);
    const float4 start4 = avbdDescPtr->mXStart[gVert];
    const float suppFrac = clamp(avbdDescPtr->mXColorSnap[gVert].w, 0.0f, 1.0f);
    if (subEpoch == 0u)
    {
        const float4 hat4 = avbdDescPtr->mXHat[gVert];
        if (avbdDescPtr->mNbObstacles == 0u && avbdDescPtr->mNbHandledObsNodes != 0u)
        {
            const float3 elastic = avbdSurfaceElasticSeed(AVBD_DESC, gVert, start4.w, avbdDescPtr->mDt);
            avbdDescPtr->mBasisScratch[2u*gVert] = float4(elastic, 0.0f);
        }
        const float3 grav = float3(avbdDescPtr->mGravityX, avbdDescPtr->mGravityY, avbdDescPtr->mGravityZ);
        if (avbdDescPtr->mSheetRadius>0.0f)
        {
            avbdDescPtr->mVertContactCounts[gVert] = 0u;
            return;
        }
        float3 u0 = (start4.w > 0.0f) ? ((hat4.xyz - grav * (avbdDescPtr->mDt * avbdDescPtr->mDt * suppFrac)) - start4.xyz) : float3(0.0f, 0.0f, 0.0f);
        if (start4.w > 0.0f)
        {
            const uint obsLim = min(avbdDescPtr->mNbObstacles, avbdDescPtr->mMaxObsPerVert);
            const float massTerm = 1.0f / (avbdDescPtr->mDt * avbdDescPtr->mDt * start4.w);
            float vPenInit = 0.0f, vKc = 0.0f, vPenMax = 0.0f;
            avbdEvalObsPenaltyFromInert(massTerm, m.mArealStiff, vPenInit, vKc, vPenMax);
            float3 uFree = u0;
            for (uint o = 0u; o < obsLim; ++o)
            {
                const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
                const float4 prevD = avbdDescPtr->mObstacleDualState[gVert * avbdDescPtr->mMaxObsPerVert + o];
                float rHardObs = 0.0f, rTriHardObs = 0.0f, rObsVal = 0.0f, sagObs = 0.0f;
                avbdEvalObsClearances(obs, m.mRestOffset, ogcR, hChar, rHardObs, rTriHardObs, rObsVal, sagObs);
                float3 n0 = float3(0.0f, 1.0f, 0.0f);
                const float sdf0 = avbdEvalAnalyticSdf(obs, start4.xyz, n0);
                const float warmLamN = (sdf0 <= rObsVal * 1.15f) ? clamp(prevD.x * 0.85f, -vKc * rObsVal, 0.0f) : 0.0f;
                float2 warmLamT = float2(0.0f, 0.0f);
                uFree = avbdApplyObsWarmContactAndFriction(start4.xyz, hat4.xyz, uFree, obs, warmLamN, massTerm, vPenInit, vKc, m.mDynamicFriction, m.mRestOffset, ogcR, hChar, avbdDescPtr->mDt, 0.30f, false, warmLamT);
                u0 = avbdClampLipschitzObsShift(start4.xyz, u0, obs, m.mRestOffset, ogcR, hChar, avbdDescPtr->mDt, 0.30f);
                avbdDescPtr->mObstacleDualState[gVert * avbdDescPtr->mMaxObsPerVert + o] = float4(warmLamN, (warmLamN < 0.0f || sdf0 <= rObsVal) ? vPenInit : 0.0f, warmLamT.x, warmLamT.y);
            }
            const float uLen = length(u0);
            const float uCap = 0.90f * max(avbdDescPtr->mMaxSubEpochDisp, initB);
            if (uLen > uCap)
                u0 *= (uCap / max(uLen, 1.0e-20f));
        }
        avbdDescPtr->mXDcd[gVert] = float4(start4.xyz, initB);
        m.mDeltaPosPtr[gVert - m.mVertBase] = float4(u0, 0.0f);
        avbdDescPtr->mMinBoundBits[gVert] = asuint(initB);
        avbdDescPtr->mVertContactCounts[gVert] = 0u;
    }
    else
    {
        if (gVert == 0u)
            avbdDescPtr->mOgcCounts[3] = avbdDescPtr->mOgcCounts[0];
        const float3 u0 = m.mDeltaPosPtr[gVert - m.mVertBase].xyz;
        float3 uSum = float3(0.0f, 0.0f, 0.0f);
        float cnt = 0.0f;
        if (start4.w > 0.0f)
        {
            const uint triBeg = avbdDescPtr->mVertTriOffsets[gVert];
            const uint triEnd = avbdDescPtr->mVertTriOffsets[gVert + 1u];
            for (uint it = triBeg; it < triEnd; ++it)
            {
                const uint gTri = avbdDescPtr->mVertTriRefs[it] >> 2u;
                const uint4 tv = avbdDescPtr->mTriVerts[gTri];
                if (tv.x != gVert) { uSum += m.mDeltaPosPtr[tv.x - m.mVertBase].xyz; cnt += 1.0f; }
                if (tv.y != gVert) { uSum += m.mDeltaPosPtr[tv.y - m.mVertBase].xyz; cnt += 1.0f; }
                if (tv.z != gVert) { uSum += m.mDeltaPosPtr[tv.z - m.mVertBase].xyz; cnt += 1.0f; }
            }
        }
        float3 dCo0 = (start4.w > 0.0f) ? ((cnt > 0.0f) ? (0.5f * u0 + 0.5f * (uSum / cnt)) : u0) : float3(0.0f, 0.0f, 0.0f);
        if (start4.w > 0.0f)
        {
            const uint obsLim = min(avbdDescPtr->mNbObstacles, avbdDescPtr->mMaxObsPerVert);
            for (uint o = 0u; o < obsLim; ++o)
            {
                const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
                dCo0 = avbdClampLipschitzObsShift(start4.xyz, dCo0, obs, m.mRestOffset, ogcR, hChar, avbdDescPtr->mDt, 0.32f);
            }
            const float dLen = length(dCo0);
            const float dCap = 0.90f * max(avbdDescPtr->mMaxSubEpochDisp, initB);
            if (dLen > dCap)
                dCo0 *= (dCap / max(dLen, 1.0e-20f));
        }
        avbdDescPtr->mXColorSnap[gVert] = float4(dCo0, suppFrac);
    }
#endif
}

// ---------------------------------------------------------------------------
// SurfacePairDomain.cuh / SurfaceOgc.cuh (9b674f3). Both endpoints of
// each triangle share a separating axis. Only tighten the incident corners
// whose capsules may violate that certificate. No island-wide displacement
// scale is involved in the single-chart material.
#if PXG_WGSL
#define AVBD_STORE(a,field,nativeField,i,value) pxgArenaStFloat4(a.field + 16u*(i),value)
#define AVBD_STORE_U4(a,field,nativeField,i,value) pxgArenaStUint4(a.field + 16u*(i),value)
#define AVBD_SCALAR(a,field,nativeField) a.field
#define AVBD_SWEEP uint
#define AVBD_SWEEP_LOAD(b,i) pxgArenaLdUint2(b + 8u*(i))
#define AVBD_SWEEP_STORE(b,i,v) pxgArenaStUint2(b + 8u*(i),v)
#define AVBD_ARG uint
#else
#define AVBD_STORE(a,field,nativeField,i,value) a->nativeField[i] = value
#define AVBD_STORE_U4(a,field,nativeField,i,value) a->nativeField[i] = value
#define AVBD_SCALAR(a,field,nativeField) a->nativeField
#define AVBD_SWEEP uint2*
#define AVBD_SWEEP_LOAD(b,i) b[i]
#define AVBD_SWEEP_STORE(b,i,v) b[i] = v
#define AVBD_ARG PxgAvbdGlobalDesc*
#endif

float avbdLargest(float3 a) { return max(a.x,max(a.y,a.z)); }
float avbdSmallest(float3 a) { return min(a.x,min(a.y,a.z)); }
float avbdRoundoff(float3 x) { return 9.5367431640625e-7f*(1.0f+avbdLargest(abs(x))); }

struct AvbdSweepBox { float3 lo; float3 hi; };

AvbdSweepBox avbdLoadBox(AVBD_SWEEP b, uint idx)
{
    const uint i = 4u*idx;
    const float2 x = asfloat(AVBD_SWEEP_LOAD(b,i));
    const float2 y = asfloat(AVBD_SWEEP_LOAD(b,i+1u));
    const float2 z = asfloat(AVBD_SWEEP_LOAD(b,i+2u));
    return AvbdSweepBox(float3(x.x,y.x,z.x),float3(x.y,y.y,z.y));
}

bool avbdBoxesIntersect(AvbdSweepBox a, AvbdSweepBox b)
{
    return all(a.lo <= b.hi) && all(b.lo <= a.hi);
}

// Boxes are indexed by baked face, then by one-based binary heap node.
// Eight consecutive faces form a leaf. The pair stream follows the heap.
[shader("compute")]
[numthreads(256,1,1)]
void avbd_clothSheetBoundsLaunch(uint3 tid : SV_DispatchThreadID,
    AVBD_ARG desc, AVBD_SWEEP buf, uint leaves, uint base)
{
#if PXG_WGSL
    const AvbdDescW a = avbdLdDescW(desc);
#else
    PxgAvbdGlobalDesc* a = desc;
#endif
    const uint f = tid.x, faces = AVBD_SCALAR(a,totalTris,mTotalTris);
    if (f >= (base == 0u ? faces : base)) return;
    const uint idx = base == 0u ? f : faces+base+f;
    float3 lo = float3(3.4e38f), hi = -lo;
    if (base == 0u)
    {
        const uint3 tri = AVBD_U4(a,triVerts,mTriVerts,f).xyz;
        [unroll]
        for (uint k=0u;k<3u;++k)
        {
            const float3 p = AVBD_F4(a,xStart,mXStart,tri[k]).xyz;
            const float3 q = AVBD_F4(a,xDcd,mXDcd,tri[k]).xyz;
            lo = min(lo,min(p,q));
            hi = max(hi,max(p,q));
        }
        const float margin = 1.5f*AVBD_SCALAR(a,sheetRadius,mSheetRadius)+avbdRoundoff(max(abs(lo),abs(hi)));
        lo -= margin;
        hi += margin;
    }
    else
    {
        const uint first = base == leaves ? 8u*f : faces+2u*(base+f);
        const uint end = base == leaves ? min(first+8u,faces) : first+2u;
        for (uint j=first;j<end;++j)
        {
            const AvbdSweepBox child = avbdLoadBox(buf,j);
            lo = min(lo,child.lo);
            hi = max(hi,child.hi);
        }
    }
    AVBD_SWEEP_STORE(buf,4u*idx,asuint(float2(lo.x,hi.x)));
    AVBD_SWEEP_STORE(buf,4u*idx+1u,asuint(float2(lo.y,hi.y)));
    AVBD_SWEEP_STORE(buf,4u*idx+2u,asuint(float2(lo.z,hi.z)));
}

[shader("compute")]
[numthreads(256,1,1)]
void avbd_clothSheetPairsLaunch(uint3 tid : SV_DispatchThreadID,
    AVBD_ARG desc, AVBD_SWEEP buf, uint leaves, uint pairCapacity)
{
#if PXG_WGSL
    const AvbdDescW a = avbdLdDescW(desc);
#else
    PxgAvbdGlobalDesc* a = desc;
#endif
    const uint f = tid.x, faces = AVBD_SCALAR(a,totalTris,mTotalTris);
    if (f >= faces) return;
    const uint dst = 4u*(faces+2u*leaves);
    const AvbdSweepBox box = avbdLoadBox(buf,f);
    // Start at our own leaf. All lower-numbered pairs have another writer.
    uint node = leaves + f/8u;
    while (node > 0u)
    {
        if (avbdBoxesIntersect(box,avbdLoadBox(buf,faces+node)))
        {
            if (node < leaves) { node *= 2u; continue; }
            const uint begin = 8u*(node-leaves);
            uint mask = 0u;
            for (uint j=max(begin,f+1u);j<min(begin+8u,faces);++j)
                if (avbdBoxesIntersect(box,avbdLoadBox(buf,j))) mask |= 1u<<(j-begin);
            if (mask != 0u)
            {
                const uint n = countbits(mask);
#if PXG_WGSL
                uint at = pxgArenaAtomicAddU(a.ogcCounts+8u,n);
#else
                uint at = 0u;
                InterlockedAdd(a->mOgcCounts[2],n,at);
#endif
                if (at+n > pairCapacity) { avbdRowError(a,8u); return; }
                while (mask != 0u)
                {
                    AVBD_SWEEP_STORE(buf,dst+at,uint2(f,begin+uint(firstbitlow(mask))));
                    ++at;
                    mask &= mask-1u;
                }
            }
        }
        while ((node&1u) != 0u) node >>= 1u;
        if (node != 0u) ++node;
    }
}

// Missing corners repeat corner zero for min/max, with zero weight. Keeping
// the intervals in registers avoids dynamic indexing in the axis loop.
struct AvbdTriplet { float3 a; float3 b; float3 c; };
struct AvbdSweepSide { AvbdTriplet x; AvbdTriplet y; };
struct AvbdSeparation { float3 n; float gap; float room; float4 ends; };

float3 avbdProject3(AvbdTriplet x, float3 n)
{
    return float3(dot(n,x.a),dot(n,x.b),dot(n,x.c));
}

AvbdSweepSide avbdSide(AVBD_TABLE a, uint3 ids, float3 origin)
{
    AvbdSweepSide s;
    s.x = AvbdTriplet(AVBD_F4(a,xStart,mXStart,ids.x).xyz-origin,
        AVBD_F4(a,xStart,mXStart,ids.y).xyz-origin,AVBD_F4(a,xStart,mXStart,ids.z).xyz-origin);
    s.y = AvbdTriplet(AVBD_F4(a,xDcd,mXDcd,ids.x).xyz-origin,
        AVBD_F4(a,xDcd,mXDcd,ids.y).xyz-origin,AVBD_F4(a,xDcd,mXDcd,ids.z).xyz-origin);
    return s;
}

float3 avbdCenter(AvbdTriplet x, uint size)
{
    return size==3u ? (x.a+x.b+x.c)/3.0f : (size==2u ? (x.a+x.b)*0.5f : x.a);
}

float3 avbdEdge(AvbdTriplet x, uint j)
{
    return j==0u ? x.b-x.a : (j==1u ? x.c-x.b : x.a-x.c);
}

bool avbdAxis(float3 n, AvbdSweepSide p, AvbdSweepSide q, float budget, inout AvbdSeparation best)
{
    const float len = length(n);
    if (!(len>0.0f)) return false;
    n /= len;
    const float3 x = avbdProject3(p.x,n), y = avbdProject3(q.x,n);
    const float3 u = avbdProject3(p.y,n), v = avbdProject3(q.y,n);
    // At most one orientation can have positive start separation.
    // The swept room cannot exceed that start gap.
    const bool forward = avbdSmallest(x)>avbdLargest(y);
    const float a = forward ? avbdSmallest(x) : -avbdLargest(x);
    const float b = forward ? avbdLargest(y) : -avbdSmallest(y);
    const float c = forward ? avbdSmallest(u) : -avbdLargest(u);
    const float d = forward ? avbdLargest(v) : -avbdSmallest(v);
    const float room = min(a,c)-max(b,d);
    if (room>budget) return true;
    if (a>b && (a-b>best.gap || (a-b==best.gap && room>best.room)))
        best = AvbdSeparation(forward ? n : -n,a-b,room,float4(a,b,c,d));
    return false;
}

struct AvbdSideBounds
{
    float3 floorD;
    float3 slack;
    float3 weight;
    float limit;
    float gapLower;
};

AvbdSideBounds avbdSideBounds(AvbdSweepSide s, uint count, float3 n, float plane,
    float margin, float start, float radius, float eps)
{
    const float3 x = avbdProject3(s.x,n);
    const float3 travel = avbdProject3(AvbdTriplet(s.y.a-s.x.a,s.y.b-s.x.b,s.y.c-s.x.c),n);
    const float3 floorD = min(0.0f,plane-x+margin);
    const float3 lower = min(0.0f,travel)-radius-eps;
    const float3 upper = max(0.0f,travel)+radius+eps-floorD;
    float3 w = float3(x.x-start<=eps ? 1.0f : 0.0f,
        count>1u && x.y-start<=eps ? 1.0f : 0.0f,count>2u && x.z-start<=eps ? 1.0f : 0.0f);
    w /= w.x+w.y+w.z;
    return AvbdSideBounds(floorD,lower-floorD,w,avbdSmallest(upper),dot(w,lower));
}

// The three range words hold a count and two temporary list heads until
// packing. Partition at insertion while the weight and penalty are in registers.
uint avbdSheetLink(AVBD_TABLE a, uint ref)
{
    return 3u*AVBD_SCALAR(a,totalVerts,mTotalVerts)+6u*(ref>>3u)+((ref&4u)!=0u ? 3u : 0u)+(ref&3u);
}

void avbdLinkPlane(AVBD_TABLE a, uint v, uint ref, bool active)
{
    const uint next = avbdSheetLink(a,ref);
    const uint head = 3u*v+(active ? 1u : 2u);
#if PXG_WGSL
    pxgArenaAtomicAddU(a.minBoundBits+12u*v,1u);
    const uint prev = pxgArenaAtomicExchangeU(a.minBoundBits+4u*head,ref);
    pxgArenaSetU(a.minBoundBits+4u*next,prev);
#else
    uint prev = 0u;
    InterlockedAdd(a->mMinBoundBits[3u*v],1u,prev);
    InterlockedExchange(a->mMinBoundBits[head],ref,prev);
    a->mMinBoundBits[next] = prev;
#endif
}

// Compact incident corners. Active force references occupy the front of
// each range. Purely kinematic planes occupy its back. Every corner appears
// at most once, so six references per allocated row is a strict upper bound.
[shader("compute")]
[numthreads(256,1,1)]
void avbd_clothSheetPackLaunch(uint3 tid : SV_DispatchThreadID, AVBD_ARG desc)
{
#if PXG_WGSL
    const AvbdDescW a = avbdLdDescW(desc);
#else
    PxgAvbdGlobalDesc* a = desc;
#endif
    const uint v = tid.x, count = AVBD_SCALAR(a,totalVerts,mTotalVerts);
    if (v>=count) return;
    const uint size = AVBD_U(a,minBoundBits,mMinBoundBits,3u*v);
    const uint forces = AVBD_U(a,minBoundBits,mMinBoundBits,3u*v+1u);
    const uint planes = AVBD_U(a,minBoundBits,mMinBoundBits,3u*v+2u);
    uint begin = count*AVBD_SCALAR(a,maxContactsPerVert,mMaxContactsPerVert);
#if PXG_WGSL
    if (size>0u) begin += pxgArenaAtomicAddU(a.ogcCounts+16u,size);
#else
    uint offset = 0u;
    if (size>0u) InterlockedAdd(a->mOgcCounts[4],size,offset);
    begin += offset;
#endif
    uint front = begin, back = begin+size;
    for (uint ref=forces;ref!=AVBD_MAX_UINT;ref=AVBD_U(a,minBoundBits,mMinBoundBits,avbdSheetLink(a,ref)))
    {
#if PXG_WGSL
        pxgArenaSetU(a.vertContactRefs+4u*front,ref);
#else
        a->mVertContactRefs[front] = ref;
#endif
        ++front;
    }
    for (uint ref=planes;ref!=AVBD_MAX_UINT;ref=AVBD_U(a,minBoundBits,mMinBoundBits,avbdSheetLink(a,ref)))
    {
        --back;
#if PXG_WGSL
        pxgArenaSetU(a.vertContactRefs+4u*back,ref);
#else
        a->mVertContactRefs[back] = ref;
#endif
    }
#if PXG_WGSL
    pxgArenaSetU(a.minBoundBits+12u*v,begin);
    pxgArenaSetU(a.minBoundBits+12u*v+4u,begin+size);
    pxgArenaSetU(a.minBoundBits+12u*v+8u,front);
#else
    a->mMinBoundBits[3u*v] = begin;
    a->mMinBoundBits[3u*v+1u] = begin+size;
    a->mMinBoundBits[3u*v+2u] = front;
#endif
}

void avbdCertify(AVBD_TABLE a, uint4 ia, uint4 ib)
{
    const float3 origin = AVBD_F4(a,xStart,mXStart,ia.x).xyz;
    const bool material = ia.w==3u;
    const float radius = AVBD_SCALAR(a,sheetRadius,mSheetRadius);
    const float eps = avbdRoundoff(origin);
    const float budget = (material ? 3.0f : 2.0f)*radius+2.0f*eps;
    const AvbdSweepSide p = avbdSide(a,ia.xyz,origin);
    const AvbdSweepSide q = avbdSide(a,ib.xyz,origin);
    const float3 an = cross(p.x.b-p.x.a,p.x.c-p.x.b);
    const float3 bn = cross(q.x.b-q.x.a,q.x.c-q.x.b);
    AvbdSeparation best = AvbdSeparation(float3(0),0.0f,-3.4e38f,float4(0));
    if (avbdAxis(avbdCenter(p.x,ia.w)-avbdCenter(q.x,ib.w),p,q,budget,best)) return;
    if (material && avbdAxis(an,p,q,budget,best)) return;
    if (ib.w==3u && avbdAxis(bn,p,q,budget,best)) return;
    // A point has no edge, and the reverse direction of a segment
    // repeats the same separating axes. A triangle needs all three.
    const uint edgesA = material ? 3u : (ia.w==2u ? 1u : 0u);
    if (ib.w==3u)
    {
        for (uint j=0u;j<3u;++j)
        {
            const float3 e = avbdEdge(q.x,j);
            if (avbdAxis(cross(bn,e),p,q,budget,best)) return;
            if (material && avbdAxis(cross(an,e),p,q,budget,best)) return;
            for (uint i=0u;i<edgesA;++i)
                if (avbdAxis(cross(avbdEdge(p.x,i),e),p,q,budget,best)) return;
        }
        for (uint i=0u;i<edgesA;++i)
        {
            const float3 e = avbdEdge(p.x,i);
            if (material && avbdAxis(cross(an,e),p,q,budget,best)) return;
            if (avbdAxis(cross(bn,e),p,q,budget,best)) return;
        }
    }
    if (ib.w==2u)
    {
        const float3 e = q.x.b-q.x.a;
        if (avbdAxis(cross(cross(e,p.x.a-q.x.a),e),p,q,budget,best)) return;
        if (avbdAxis(e,p,q,budget,best)) return;
    }
    if (!(best.gap>0.0f)) { avbdRowError(a,16u); return; }

    const float margin = 0.5f*min(best.gap,material ? radius : eps);
    const float plane = clamp(0.5f*(best.ends.z+best.ends.w),best.ends.y+margin,best.ends.x-margin);
    const AvbdSideBounds ba = avbdSideBounds(p,ia.w,best.n,plane,margin,best.ends.x,radius,eps);
    const AvbdSideBounds bb = avbdSideBounds(q,ib.w,-best.n,-plane,margin,-best.ends.y,radius,eps);
    const bool force = material && best.gap+ba.gapLower+bb.gapLower < 0.5f*radius+eps;
    if (!force && avbdSmallest(ba.slack)+avbdSmallest(bb.slack)>=0.0f) return;
#if PXG_WGSL
    const uint row = pxgArenaAtomicAddU(a.ogcCounts,1u);
#else
    uint row = 0u;
    InterlockedAdd(a->mOgcCounts[0],1u,row);
#endif
    if (row>=AVBD_SCALAR(a,maxOgcContacts,mMaxOgcContacts)) { avbdRowError(a,1u); return; }

    // Rigid incidences precede self incidences. For self, the low 3 bits
    // identify side and corner. Both sides share exactly one dual and shift.
    float mobility = 0.0f;
    if (force)
    {
        [unroll]
        for (uint k=0u;k<3u;++k)
            mobility += ba.weight[k]*ba.weight[k]*AVBD_F4(a,xStart,mXStart,ia[k]).w
                + bb.weight[k]*bb.weight[k]*AVBD_F4(a,xStart,mXStart,ib[k]).w;
    }
    const float dt = AVBD_SCALAR(a,dt,mDt);
    const float rho = mobility>0.0f ? AVBD_SURFACE_CONDITIONING/(mobility*dt*dt) : 0.0f;
    [unroll]
    for (uint k=0u;k<3u;++k)
    {
        if (k<ia.w && (ba.slack[k]<=ba.limit || (force && ba.weight[k]!=0.0f)))
            avbdLinkPlane(a,ia[k],(row<<3u)|k,rho>0.0f && ba.weight[k]!=0.0f);
        if (k<ib.w && (bb.slack[k]<=bb.limit || (force && bb.weight[k]!=0.0f)))
            avbdLinkPlane(a,ib[k],(row<<3u)|4u|k,rho>0.0f && bb.weight[k]!=0.0f);
    }
    AVBD_STORE_U4(a,ogcVerts,mOgcVerts,row,ia);
    AVBD_STORE_U4(a,ogcRigidMeta,mOgcRigidMeta,row,ib);
    AVBD_STORE(a,ogcNormalC0,mOgcNormalC0,row,float4(best.n,best.gap));
    AVBD_STORE(a,ogcWeights,mOgcWeights,row,float4(ba.weight,0.0f));
    AVBD_STORE(a,ogcTan0Mu,mOgcTan0Mu,row,float4(-bb.weight,0.0f));
    AVBD_STORE(a,ogcTan1Radius,mOgcTan1Radius,row,float4(ba.floorD,0.0f));
    AVBD_STORE(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,row,float4(bb.floorD,0.0f));
    AVBD_STORE(a,ogcDualState,mOgcDualState,row,float4(0.0f,rho,0.0f,0.0f));
}

uint4 avbdOpposite(uint3 x, uint3 y)
{
    // Keep input order and repeat the first vertex in unused slots.
    const bool a = all(x.x!=y), b = all(x.y!=y), c = all(x.z!=y);
    const uint count = uint(a)+uint(b)+uint(c);
    const uint first = a ? x.x : (b ? x.y : x.z);
    const uint second = a && b ? x.y : x.z;
    return uint4(first,count>=2u ? second : first,count==3u ? x.z : first,count);
}

[shader("compute")]
[numthreads(256,1,1)]
void avbd_clothSheetCompileLaunch(uint3 tid : SV_DispatchThreadID,
    AVBD_ARG desc, AVBD_SWEEP buf, uint leaves, uint pairCapacity)
{
#if PXG_WGSL
    avbdCacheContactInput(tid.x,desc,pxgArenaU(desc+160u)+8u);
    const AvbdDescW a = avbdContactDesc;
    const uint count = avbdContactCount;
#else
    PxgAvbdGlobalDesc* a = desc;
    const uint count = a->mOgcCounts[2];
#endif
    if (count>pairCapacity) return;
    const uint faces = AVBD_SCALAR(a,totalTris,mTotalTris);
    const uint src = 4u*(faces+2u*leaves);
    const uint stride = max(256u,pxgGridDimX()*256u);
    for (uint i=tid.x;i<3u*faces+count;i+=stride)
    {
        // Include all three vertex/opposite-edge domains of each face.
        if (i<3u*faces)
        {
            const uint3 t = AVBD_U4(a,triVerts,mTriVerts,i/3u).xyz;
            const uint k = i%3u, v = t[k], u = t[(k+1u)%3u];
            avbdCertify(a,uint4(v,v,v,1u),uint4(u,t[(k+2u)%3u],u,2u));
        }
        else
        {
            const uint2 pair = AVBD_SWEEP_LOAD(buf,src+i-3u*faces);
            const uint3 t = AVBD_U4(a,triVerts,mTriVerts,pair.x).xyz;
            const uint3 u = AVBD_U4(a,triVerts,mTriVerts,pair.y).xyz;
            const uint4 p = avbdOpposite(t,u);
            if (p.w==0u) continue;
            avbdCertify(a,p,uint4(u,3u));
            if (p.w<3u) avbdCertify(a,avbdOpposite(u,t),uint4(t,3u));
        }
    }
}


// Snapshot is refreshed after each color and after prolongation. Same-color
// readers therefore see the sweep-start value, earlier colors the GS value.
float3 avbdCornerMotion(AVBD_TABLE a, uint v, uint dest, float3 current)
{
    const float3 p = v==dest ? current : AVBD_F4(a,xColorSnap,mXColorSnap,v).xyz;
    return p-AVBD_F4(a,xStart,mXStart,v).xyz;
}

float avbdSheetMotion(AVBD_TABLE a, uint row, float3 n, uint dest, float3 current)
{
    // Spell out the fixed six-corner stencil. WGSL otherwise retains both
    // nested loops and dynamically indexes the vectors for each evaluation.
    const uint3 p = AVBD_U4(a,ogcVerts,mOgcVerts,row).xyz;
    const uint3 q = AVBD_U4(a,ogcRigidMeta,mOgcRigidMeta,row).xyz;
    const float3 w = AVBD_F4(a,ogcWeights,mOgcWeights,row).xyz;
    const float3 u = AVBD_F4(a,ogcTan0Mu,mOgcTan0Mu,row).xyz;
    float3 motion = avbdCornerMotion(a,p.x,dest,current)*w.x;
    motion += avbdCornerMotion(a,p.y,dest,current)*w.y;
    motion += avbdCornerMotion(a,p.z,dest,current)*w.z;
    motion += avbdCornerMotion(a,q.x,dest,current)*u.x;
    motion += avbdCornerMotion(a,q.y,dest,current)*u.y;
    motion += avbdCornerMotion(a,q.z,dest,current)*u.z;
    return dot(n,motion);
}

void avbdSheetUpdate(AVBD_TABLE a, uint row, bool dual, bool recenter)
{
    float4 state = AVBD_F4(a,ogcDualState,mOgcDualState,row);
    const float4 axis = AVBD_F4(a,ogcNormalC0,mOgcNormalC0,row);
    if (dual && state.y>0.0f)
    {
        const float gap = axis.w+avbdSheetMotion(a,row,axis.xyz,AVBD_MAX_UINT,float3(0));
        const float radius = 0.5f*AVBD_SCALAR(a,sheetRadius,mSheetRadius);
        state.x = -avbdOgcNormalResolvent(-state.x-state.y*gap,state.y,radius,state.y);
    }
    if (recenter)
    {
        float2 slack = float2(3.4e38f);
        [unroll]
        for (uint side=0u;side<2u;++side)
        {
            const uint4 ids = side==0u ? AVBD_U4(a,ogcVerts,mOgcVerts,row) : AVBD_U4(a,ogcRigidMeta,mOgcRigidMeta,row);
            const float4 lower = side==0u ? AVBD_F4(a,ogcTan1Radius,mOgcTan1Radius,row) :
                AVBD_F4(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,row);
            const float3 n = side==0u ? axis.xyz : -axis.xyz;
            for (uint k=0u;k<ids.w;++k)
            {
                const float3 x = AVBD_F4(a,xStart,mXStart,ids[k]).xyz;
                const float3 y = AVBD_F4(a,xColorSnap,mXColorSnap,ids[k]).xyz;
                slack[side] = min(slack[side],dot(n,y-x)-lower[k]-avbdRoundoff(x));
            }
        }
        state.z += 0.5f*(max(0.0f,slack.x-state.z)-max(0.0f,slack.y+state.z));
    }
    AVBD_STORE(a,ogcDualState,mOgcDualState,row,state);
}

[shader("compute")]
[numthreads(256,1,1)]
void avbd_clothSheetRecenterLaunch(uint3 tid : SV_DispatchThreadID, AVBD_ARG desc)
{
#if PXG_WGSL
    const AvbdDescW a = avbdLdDescW(desc);
#else
    PxgAvbdGlobalDesc* a = desc;
#endif
    const uint rows = min(AVBD_U(a,ogcCounts,mOgcCounts,0u),AVBD_SCALAR(a,maxOgcContacts,mMaxOgcContacts));
    for (uint i=tid.x+AVBD_U(a,ogcCounts,mOgcCounts,3u);i<rows;i+=pxgGridDimX()*256u)
        avbdSheetUpdate(a,i,false,true);
}

// Plane gathers are independent. Issue them in pairs before applying
// either correction. Preserve both the incidence order and the clipping pass.
float4 avbdCornerPlane(AVBD_TABLE a, uint j)
{
    const uint ref = AVBD_U(a,vertContactRefs,mVertContactRefs,j);
    const uint i = ref>>3u;
    const bool second = (ref&4u)!=0u;
    const float signN = second ? -1.0f : 1.0f;
    const float3 n = signN*AVBD_F4(a,ogcNormalC0,mOgcNormalC0,i).xyz;
#if PXG_WGSL
    const uint floors = second ? a.ogcRigidSlipStiff : a.ogcTan1Radius;
    const float lower = pxgArenaF(floors+16u*i+4u*(ref&3u)) + signN*pxgArenaF(a.ogcDualState+16u*i+8u);
#else
    const float4 floors = second ? a->mOgcRigidSlipStiff[i] : a->mOgcTan1Radius[i];
    const float lower = floors[ref&3u]+signN*a->mOgcDualState[i].z;
#endif
    return float4(n,lower);
}

void avbdApplyCornerPlane(float4 plane, uint pass, float3 start, float3 accepted, float guard,
    inout float3 p, inout bool corrected, inout float fraction)
{
    const float3 n = plane.xyz;
    const float lower = plane.w;
    if (pass==0u)
    {
        const float violation = lower-dot(n,p-start);
        if (violation>0.0f)
        {
            p += n*(violation+guard);
            corrected = true;
        }
    }
    else
    {
        const float move = dot(n,p-accepted);
        const float bound = lower-dot(n,accepted-start);
        if (move<bound && move<0.0f) fraction = min(fraction,min(0.0f,bound+guard)/move);
    }
}

float3 avbdProjectFeaturePlanes(AVBD_TABLE a, uint v, float3 start, float3 p, float3 accepted)
{
    const uint first = AVBD_U(a,minBoundBits,mMinBoundBits,3u*v);
    const uint end = AVBD_U(a,minBoundBits,mMinBoundBits,3u*v+1u);
    const float guard = 0.5f*avbdRoundoff(start);
    bool corrected = false;
    float fraction = 1.0f;
    for (uint pass=0u;pass<2u;++pass)
    {
        for (uint j=first;j+1u<end;j+=2u)
        {
            const float4 a0 = avbdCornerPlane(a,j);
            const float4 a1 = avbdCornerPlane(a,j+1u);
            avbdApplyCornerPlane(a0,pass,start,accepted,guard,p,corrected,fraction);
            avbdApplyCornerPlane(a1,pass,start,accepted,guard,p,corrected,fraction);
        }
        if (((end-first)&1u)!=0u)
            avbdApplyCornerPlane(avbdCornerPlane(a,end-1u),pass,start,accepted,guard,p,corrected,fraction);
        if (pass==0u)
        {
            if (corrected) p = avbdProjectSupports(a,v,p,0.0f,false);
            const float4 seed = AVBD_F4(a,xDcd,mXDcd,v);
            const float3 travel = seed.xyz-start;
            const float d = dot(travel,travel);
            const float3 foot = start+travel*(d>0.0f ? saturate(dot(p-start,travel)/d) : 0.0f);
            const float3 corr = p-foot;
            const float len = length(corr);
            if (!corrected && len<=seed.w) return p;
            if (len>seed.w) p = foot+corr*(seed.w/len);
        }
    }
    return accepted+(p-accepted)*fraction;
}

void avbdSheetSeed(AVBD_TABLE a, uint v, uint phase)
{
    const float4 start = AVBD_F4(a,xStart,mXStart,v);
    const float4 hat = AVBD_F4(a,xHat,mXHat,v);
    if (phase==0u)
    {
#if PXG_WGSL
        pxgArenaSetU(a.minBoundBits+12u*v,0u);
        pxgArenaSetU(a.minBoundBits+12u*v+4u,AVBD_MAX_UINT);
        pxgArenaSetU(a.minBoundBits+12u*v+8u,AVBD_MAX_UINT);
        if (v==0u)
        {
            pxgArenaSetU(a.ogcCounts+8u,0u);
            pxgArenaSetU(a.ogcCounts+16u,0u);
            pxgArenaSetU(a.ogcCounts+12u,pxgArenaU(a.ogcCounts));
        }
#else
        a->mMinBoundBits[3u*v] = 0u;
        a->mMinBoundBits[3u*v+1u] = AVBD_MAX_UINT;
        a->mMinBoundBits[3u*v+2u] = AVBD_MAX_UINT;
        if (v==0u)
        {
            a->mOgcCounts[2] = 0u;
            a->mOgcCounts[4] = 0u;
            a->mOgcCounts[3] = a->mOgcCounts[0];
        }
#endif
        const float3 seed = start.w>0.0f ? avbdProjectSupports(a,v,hat.xyz,start.w,true) : start.xyz;
        AVBD_STORE(a,xDcd,mXDcd,v,float4(seed,AVBD_SCALAR(a,sheetRadius,mSheetRadius)));
        return;
    }
    const float3 accepted = phase==1u ? start.xyz : AVBD_F4(a,xColorSnap,mXColorSnap,v).xyz;
    const float3 seed = AVBD_F4(a,xDcd,mXDcd,v).xyz;
    const float3 p = start.w>0.0f ? avbdProjectFeaturePlanes(a,v,start.xyz,seed,accepted) : start.xyz;
    AVBD_STORE(a,xColorSnap,mXColorSnap,v,float4(p,start.w));
#if PXG_WGSL
    pxgArenaStFloat4(avbdContactChart.posPtr+16u*v,float4(p,start.w));
#else
    a->mClothMetas[0].mPositionInvMassPtr[v] = float4(p,start.w);
#endif
}

#undef AVBD_SWEEP
#undef AVBD_SWEEP_LOAD
#undef AVBD_SWEEP_STORE
#undef AVBD_ARG


[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothOgcCompileClothContactsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint femClothsd,
    uint contactInfosPtr,
    uint numContactsPtr,
    uint isEE,
    uint refreshOnly
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    PxgFEMCloth* femClothsd,
    PxgFemFemContactInfo* contactInfosPtr,
    uint* numContactsPtr,
    uint isEE,
    uint refreshOnly
#endif
)
{
    const uint stride = max(256u, pxgGridDimX() * 256u);
#if PXG_WGSL
    avbdCacheContactInput(dispatchThreadId.x, avbdDescPtr, numContactsPtr);
    const AvbdDescW d = avbdContactDesc;
    const uint tNumContacts = avbdContactCount;
#else
    const uint tNumContacts = numContactsPtr[0];
#endif

    for (uint workIdx = dispatchThreadId.x; workIdx < tNumContacts; workIdx += stride)
    {
#if PXG_WGSL
        const uint ciBase = contactInfosPtr + workIdx * 16u;
        const uint pairInd0 = pxgArenaU(ciBase + 0u);
        const uint pairInd1 = pxgArenaU(ciBase + 8u);
        const uint auxInd = pxgArenaU(ciBase + 12u);
        if ((auxInd & PXG_SC_VALIDITY_FLAG_MASK) == 0u)
            continue;
#else
        PxgFemFemContactInfo ci = contactInfosPtr[workIdx];
        if (!ci.pxgIsValidPair())
            continue;
        const uint pairInd0 = uint(ci.pairInd0);
        const uint pairInd1 = ci.pairInd1;
        const uint auxInd = ci.auxInd;
#endif

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);
        const uint elem0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elem1 = pxgFcGetClothElementIndex(pairInd1);

#if PXG_WGSL
        const uint slot0 = pxgArenaU(d.clothIdToSlot + clothId0 * 4u);
        const uint slot1 = pxgArenaU(d.clothIdToSlot + clothId1 * 4u);
        if (slot0 >= d.nbActiveCloths || slot1 >= d.nbActiveCloths)
            continue;
        AvbdClothMetaW m0 = avbdContactChart;
        AvbdClothMetaW m1 = avbdContactChart;
        if (slot0 != 0u) m0 = avbdLdMetaW(d.clothMetas,slot0);
        if (slot1 != 0u) m1 = avbdLdMetaW(d.clothMetas,slot1);
        const uint triPtr0 = m0.triIndicesPtr;
        const uint triPtr1 = m1.triIndicesPtr;
#else
        const uint slot0 = avbdDescPtr->mClothIdToSlot[clothId0];
        const uint slot1 = avbdDescPtr->mClothIdToSlot[clothId1];
        if (slot0 >= avbdDescPtr->mNbActiveCloths || slot1 >= avbdDescPtr->mNbActiveCloths)
            continue;
        const PxgAvbdClothMeta m0 = avbdDescPtr->mClothMetas[slot0];
        const PxgAvbdClothMeta m1 = avbdDescPtr->mClothMetas[slot1];
        uint4* triPtr0 = m0.mTriangleVertexIndicesPtr;
        uint4* triPtr1 = m1.mTriangleVertexIndicesPtr;
#endif

        uint4 gVerts = uint4(0u, 0u, 0u, 0u);
        float4 weights = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 p0 = float3(0.0f, 0.0f, 0.0f);
        float3 p1 = float3(0.0f, 0.0f, 0.0f);
        float3 p2 = float3(0.0f, 0.0f, 0.0f);
        float3 p3 = float3(0.0f, 0.0f, 0.0f);
        uint tri1Auth = 0u;
        float eeS = 0.5f;
        float eeT = 0.5f;

        if (isEE == 0u)
        {
#if PXG_WGSL
            const uint4 tri1 = pxgArenaLdUint4(triPtr1 + elem1 * 16u);
            gVerts = uint4(m0.vertBase + elem0, m1.vertBase + tri1.x, m1.vertBase + tri1.y, m1.vertBase + tri1.z);
            p0 = pxgArenaLdFloat4(d.xDcd + gVerts.x * 16u).xyz;
            p1 = pxgArenaLdFloat4(d.xDcd + gVerts.y * 16u).xyz;
            p2 = pxgArenaLdFloat4(d.xDcd + gVerts.z * 16u).xyz;
            p3 = pxgArenaLdFloat4(d.xDcd + gVerts.w * 16u).xyz;
#else
            const uint4 tri1 = triPtr1[elem1];
            gVerts = uint4(m0.mVertBase + elem0, m1.mVertBase + tri1.x, m1.mVertBase + tri1.y, m1.mVertBase + tri1.z);
            p0 = avbdDescPtr->mXDcd[gVerts.x].xyz;
            p1 = avbdDescPtr->mXDcd[gVerts.y].xyz;
            p2 = avbdDescPtr->mXDcd[gVerts.z].xyz;
            p3 = avbdDescPtr->mXDcd[gVerts.w].xyz;
#endif
            tri1Auth = tri1.w;
            if (gVerts.x == gVerts.y || gVerts.x == gVerts.z || gVerts.x == gVerts.w)
                continue;
            float wA = 0.0f, wB = 0.0f, wC = 0.0f;
            avbdClosestPtTriangle(p0, p1, p2, p3, wA, wB, wC);
            weights = float4(1.0f, -wA, -wB, -wC);
        }
        else
        {
            const uint e0loc0 = auxInd & PXG_SC_AUX_IND0_MASK;
            const uint e0loc1 = (e0loc0 + 1u) % 3u;
            const uint e1loc0 = (auxInd >> PXG_SC_AUX_IND1_SHIFT) & ((1u << PXG_SC_AUX_IND1_BITS) - 1u);
            const uint e1loc1 = (e1loc0 + 1u) % 3u;
#if PXG_WGSL
            const uint4 t0 = pxgArenaLdUint4(triPtr0 + elem0 * 16u);
            const uint4 t1 = pxgArenaLdUint4(triPtr1 + elem1 * 16u);
            uint tv0[3]; tv0[0] = t0.x; tv0[1] = t0.y; tv0[2] = t0.z;
            uint tv1[3]; tv1[0] = t1.x; tv1[1] = t1.y; tv1[2] = t1.z;
            gVerts = uint4(m0.vertBase + tv0[e0loc0], m0.vertBase + tv0[e0loc1],
                           m1.vertBase + tv1[e1loc0], m1.vertBase + tv1[e1loc1]);
            p0 = pxgArenaLdFloat4(d.xDcd + gVerts.x * 16u).xyz;
            p1 = pxgArenaLdFloat4(d.xDcd + gVerts.y * 16u).xyz;
            p2 = pxgArenaLdFloat4(d.xDcd + gVerts.z * 16u).xyz;
            p3 = pxgArenaLdFloat4(d.xDcd + gVerts.w * 16u).xyz;
#else
            const uint4 t0 = triPtr0[elem0];
            const uint4 t1 = triPtr1[elem1];
            uint tv0[3]; tv0[0] = t0.x; tv0[1] = t0.y; tv0[2] = t0.z;
            uint tv1[3]; tv1[0] = t1.x; tv1[1] = t1.y; tv1[2] = t1.z;
            gVerts = uint4(m0.mVertBase + tv0[e0loc0], m0.mVertBase + tv0[e0loc1],
                           m1.mVertBase + tv1[e1loc0], m1.mVertBase + tv1[e1loc1]);
            p0 = avbdDescPtr->mXDcd[gVerts.x].xyz;
            p1 = avbdDescPtr->mXDcd[gVerts.y].xyz;
            p2 = avbdDescPtr->mXDcd[gVerts.z].xyz;
            p3 = avbdDescPtr->mXDcd[gVerts.w].xyz;
#endif
            if (gVerts.x == gVerts.z || gVerts.x == gVerts.w || gVerts.y == gVerts.z || gVerts.y == gVerts.w)
                continue;
            float s = 0.0f, t = 0.0f;
            avbdClosestPtEdgeEdge(p0, p1, p2, p3, s, t);
            eeS = s;
            eeT = t;
            weights = float4(1.0f - s, s, -(1.0f - t), -t);
        }

        const float3 gapVec = p0*weights.x + p1*weights.y + p2*weights.z + p3*weights.w;
        const float dist = length(gapVec);

#if PXG_WGSL
        const float gamma = d.gamma;
        const float maxDisp = (clothId0 == clothId1) ? m0.maxSubDisp : min(m0.maxSubDisp, m1.maxSubDisp);
        const float dtSafe = d.dt;
        const float penBeta = d.penBeta;
        const float rContact = max(m0.ogcRadius + m1.ogcRadius, 2.0e-4f);
        const float activateDist = rContact * 1.10f;
        const float boundQueryDist = (clothId0 == clothId1) ? m0.selfQueryDist : (m0.interHalfRadius + m1.interHalfRadius);
        const float mu = 0.5f * (m0.dynamicFriction + m1.dynamicFriction);
        const float arealStiff = max(m0.arealStiff, m1.arealStiff);
        const float localGuard = 2.5f * m0.charEdgeLen + m0.selfFilterDist;
#else
        const float gamma = avbdDescPtr->mGamma;
        const float maxDisp = (clothId0 == clothId1) ? m0.mMaxSubDisp : min(m0.mMaxSubDisp, m1.mMaxSubDisp);
        const float dtSafe = avbdDescPtr->mDt;
        const float penBeta = avbdDescPtr->mPenBeta;
        const float rContact = max(m0.mOgcRadius + m1.mOgcRadius, 2.0e-4f);
        const float activateDist = rContact * 1.10f;
        const float boundQueryDist = (clothId0 == clothId1) ? m0.mSelfQueryDist : (m0.mInterHalfRadius + m1.mInterHalfRadius);
        const float mu = 0.5f * (m0.mDynamicFriction + m1.mDynamicFriction);
        const float arealStiff = max(m0.mArealStiff, m1.mArealStiff);
        const float localGuard = 2.5f * m0.mCharEdgeLen + m0.mSelfFilterDist;
#endif

        const uint subEpoch = refreshOnly >> 2u;

        float effGap = dist;
        float3 shift0 = float3(0.0f), shift1 = shift0, shift2 = shift0, shift3 = shift0;
        if (dist < boundQueryDist)
        {
#if PXG_WGSL
            const float3 d0 = pxgArenaLdFloat4(d.xColorSnap + gVerts.x * 16u).xyz;
            const float3 d1 = pxgArenaLdFloat4(d.xColorSnap + gVerts.y * 16u).xyz;
            const float3 d2 = pxgArenaLdFloat4(d.xColorSnap + gVerts.z * 16u).xyz;
            const float3 d3 = pxgArenaLdFloat4(d.xColorSnap + gVerts.w * 16u).xyz;
#else
            const float3 d0 = avbdDescPtr->mXColorSnap[gVerts.x].xyz;
            const float3 d1 = avbdDescPtr->mXColorSnap[gVerts.y].xyz;
            const float3 d2 = avbdDescPtr->mXColorSnap[gVerts.z].xyz;
            const float3 d3 = avbdDescPtr->mXColorSnap[gVerts.w].xyz;
#endif
            shift0 = d0;
            shift1 = d1;
            shift2 = d2;
            shift3 = d3;
            const float drift = (isEE == 0u)
                ? max(length(d0 - d1), max(length(d0 - d2), length(d0 - d3)))
                : max(max(length(d0 - d2), length(d0 - d3)), max(length(d1 - d2), length(d1 - d3)));
            if (drift > 0.50f * dist && drift > 1.0e-7f)
            {
                const float reqSigma = clamp((0.50f * dist) / drift, 0.0f, 1.0f);
#if PXG_WGSL
                pxgArenaAtomicMinU(d.ogcCounts + 8u, asuint(reqSigma));
#else
                InterlockedMin(avbdDescPtr->mOgcCounts[2], asuint(reqSigma));
#endif
            }
            effGap = max(0.0f, dist - min(drift, 0.50f * dist));
            const uint bBits = asuint(clamp(gamma * effGap, 0.0f, maxDisp));
            const uint gArr[4] = { gVerts.x, gVerts.y, gVerts.z, gVerts.w };
            for (uint k = 0u; k < 4u; ++k)
            {
#if PXG_WGSL
                pxgArenaAtomicMinU(d.minBoundBits + gArr[k] * 4u, bBits);
#else
                InterlockedMin(avbdDescPtr->mMinBoundBits[gArr[k]], bBits);
#endif
            }
        }

        if (effGap >= activateDist)
            continue;
        if (isEE != 0u)
        {
            if (eeS < 1.0e-6f || eeS > 1.0f - 1.0e-6f || eeT < 1.0e-6f || eeT > 1.0f - 1.0e-6f)
                continue;
        }
        else
        {
            const float wA = -weights.y;
            const float wB = -weights.z;
            const float wC = -weights.w;
            bool authored = true;
            if (wA >= 1.0f - 1.0e-7f) authored = (tri1Auth & (1u << 11u)) != 0u;
            else if (wB >= 1.0f - 1.0e-7f) authored = (tri1Auth & (1u << 12u)) != 0u;
            else if (wC >= 1.0f - 1.0e-7f) authored = (tri1Auth & (1u << 13u)) != 0u;
            else if (wC <= 1.0e-7f) authored = (tri1Auth & (1u << 0u)) != 0u;
            else if (wA <= 1.0e-7f) authored = (tri1Auth & (1u << 1u)) != 0u;
            else if (wB <= 1.0e-7f) authored = (tri1Auth & (1u << 2u)) != 0u;
            // Only the local exception to feature ownership needs a rest
            // distance. Every candidate above still contributes its bound.
            if (!authored)
            {
                if (clothId0 != clothId1) continue;
#if PXG_WGSL
                const uint vb = m0.vertBase;
                const float3 r0 = pxgArenaLdFloat4(m0.restPosPtr + (gVerts.x - vb) * 16u).xyz;
                const float3 r1 = pxgArenaLdFloat4(m0.restPosPtr + (gVerts.y - vb) * 16u).xyz;
                const float3 r2 = pxgArenaLdFloat4(m0.restPosPtr + (gVerts.z - vb) * 16u).xyz;
                const float3 r3 = pxgArenaLdFloat4(m0.restPosPtr + (gVerts.w - vb) * 16u).xyz;
#else
                const uint vb = m0.mVertBase;
                const float3 r0 = m0.mRestPositionPtr[gVerts.x - vb].xyz;
                const float3 r1 = m0.mRestPositionPtr[gVerts.y - vb].xyz;
                const float3 r2 = m0.mRestPositionPtr[gVerts.z - vb].xyz;
                const float3 r3 = m0.mRestPositionPtr[gVerts.w - vb].xyz;
#endif
                const float minRestDistSq = min(dot(r0 - r1, r0 - r1), min(dot(r0 - r2, r0 - r2), dot(r0 - r3, r0 - r3)));
                if (minRestDistSq > localGuard * localGuard) continue;
            }
        }

        const float normEps = max(1.0e-6f, 1.0e-3f * rContact);
        float3 normal = (dist > normEps) ? (gapVec / dist) : float3(0.0f, 1.0f, 0.0f);
        if (dist <= normEps)
        {
            float3 fn = (isEE == 0u) ? cross(p2 - p1, p3 - p1) : cross(p1 - p0, p3 - p2);
            const float fnL = length(fn);
            if (fnL > 1.0e-8f)
            {
                fn /= fnL;
                if (dist > 1.0e-6f && dot(gapVec, fn) < 0.0f)
                    fn = -fn;
                normal = fn;
            }
        }
        const float3 t0 = avbdOrthoPerp(normal);
        const float3 t1 = cross(normal, t0);

        const uint gV[4] = { gVerts.x, gVerts.y, gVerts.z, gVerts.w };
        const float wV[4] = { weights.x, weights.y, weights.z, weights.w };
#if PXG_WGSL
        const float wEff =
            wV[0] * wV[0] * pxgArenaLdFloat4(d.xHat + gV[0] * 16u).w +
            wV[1] * wV[1] * pxgArenaLdFloat4(d.xHat + gV[1] * 16u).w +
            wV[2] * wV[2] * pxgArenaLdFloat4(d.xHat + gV[2] * 16u).w +
            wV[3] * wV[3] * pxgArenaLdFloat4(d.xHat + gV[3] * 16u).w;
#else
        const float wEff =
            wV[0] * wV[0] * avbdDescPtr->mXHat[gV[0]].w +
            wV[1] * wV[1] * avbdDescPtr->mXHat[gV[1]].w +
            wV[2] * wV[2] * avbdDescPtr->mXHat[gV[2]].w +
            wV[3] * wV[3] * avbdDescPtr->mXHat[gV[3]].w;
#endif
        const float kInert = (wEff > 1.0e-10f) ? (1.0f / (wEff * dtSafe * dtSafe)) : 1.0e5f;
        float cPenInit = 0.0f, kc = 0.0f, cPenMax = 0.0f;
        avbdEvalPenaltyFromInert(kInert, arealStiff, cPenInit, kc, cPenMax);
        float initRho = (subEpoch > 0u) ? min(cPenMax, cPenInit * penBeta) : cPenInit;
        uint4 metadata = uint4(AVBD_MAX_UINT,slot0,AVBD_MAX_UINT,0u);
        float4 info = float4(0.0f,0.0f,kc,0.0f);
        float rowRadius = rContact, friction = mu, shift = 0.0f;

#if PXG_WGSL
        const uint ogcIdx = pxgArenaAtomicAddU(d.ogcCounts + 0u, 1u);
        if (ogcIdx >= d.maxOgcContacts)
        {
            avbdRowError(AVBD_DESC,1u);
            continue;
        }
        pxgArenaStUint4(d.ogcVerts + ogcIdx * 16u, gVerts);
        pxgArenaStFloat4(d.ogcWeights + ogcIdx * 16u, weights);
        pxgArenaStFloat4(d.ogcNormalC0 + ogcIdx * 16u, float4(normal, shift));
        pxgArenaStFloat4(d.ogcTan0Mu + ogcIdx * 16u, float4(t0, friction));
        pxgArenaStFloat4(d.ogcTan1Radius + ogcIdx * 16u, float4(t1, rowRadius));
        pxgArenaStFloat4(d.ogcRigidSlipStiff + ogcIdx * 16u, info);
        pxgArenaStFloat4(d.ogcDualState + ogcIdx * 16u, float4(0.0f, initRho, 0.0f, 0.0f));
        pxgArenaStUint4(d.ogcRigidMeta + ogcIdx * 16u, metadata);

        for (uint k = 0u; k < 4u; ++k)
        {
            if (info.y == 0.0f && abs(wV[k]) < 1.0e-6f) continue;
            avbdAppendIncidence(AVBD_DESC, gV[k], (ogcIdx << 2u) | k);
        }
#else
        uint ogcIdx = 0u;
        InterlockedAdd(avbdDescPtr->mOgcCounts[0], 1u, ogcIdx);
        if (ogcIdx >= avbdDescPtr->mMaxOgcContacts)
        {
            avbdRowError(AVBD_DESC,1u);
            continue;
        }
        avbdDescPtr->mOgcVerts[ogcIdx] = gVerts;
        avbdDescPtr->mOgcWeights[ogcIdx] = weights;
        avbdDescPtr->mOgcNormalC0[ogcIdx] = float4(normal, shift);
        avbdDescPtr->mOgcTan0Mu[ogcIdx] = float4(t0, friction);
        avbdDescPtr->mOgcTan1Radius[ogcIdx] = float4(t1, rowRadius);
        avbdDescPtr->mOgcRigidSlipStiff[ogcIdx] = info;
        avbdDescPtr->mOgcDualState[ogcIdx] = float4(0.0f, initRho, 0.0f, 0.0f);
        avbdDescPtr->mOgcRigidMeta[ogcIdx] = metadata;

        for (uint k = 0u; k < 4u; ++k)
        {
            if (info.y == 0.0f && abs(wV[k]) < 1.0e-6f) continue;
            avbdAppendIncidence(AVBD_DESC, gV[k], (ogcIdx << 2u) | k);
        }
#endif
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: avbd_clothOgcCompileRigidContactsLaunch
// Compile vertex and barycentric witnesses directly from the PhysX NP stream.
// A prescribed node contributes either NP rows or analytic terms, never both.

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothOgcCompileRigidContactsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint femClothsd,
    uint rigidPtsPtr,
    uint rigidNPsPtr,
    uint rigidBarysPtr,
    uint rigidInfosPtr,
    uint rigidCntPtr,
    uint prePrepDescd,
    uint solverCoreDescd,
    uint artiCoreDescd,
    uint sharedDescd,
    uint rigidMatsPtr
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    PxgFEMCloth* femClothsd,
    float4* rigidPtsPtr,
    float4* rigidNPsPtr,
    float4* rigidBarysPtr,
    PxgFemOtherContactInfo* rigidInfosPtr,
    uint* rigidCntPtr,
    PxgPrePrepDesc* prePrepDescd,
    PxgSolverCoreDesc* solverCoreDescd,
    PxgArticulationCoreDesc* artiCoreDescd,
    PxgSolverSharedDescBase* sharedDescd,
    PxsMaterialData* rigidMatsPtr
#endif
)
{
    const uint stride = max(256u, pxgGridDimX() * 256u);
#if PXG_WGSL
    avbdCacheContactInput(dispatchThreadId.x, avbdDescPtr, rigidCntPtr);
    const AvbdDescW d = avbdContactDesc;
    const uint tCount = avbdContactCount;
#else
    const uint tCount = rigidCntPtr[0];
#endif

    for (uint workIdx = dispatchThreadId.x; workIdx < tCount; workIdx += stride)
    {
#if PXG_WGSL
        const uint ciBase = rigidInfosPtr + workIdx * 16u;
        const uint2 rigidInd = pxgArenaLdUint2(ciBase + 0u);
        const uint pairInd1 = pxgArenaU(ciBase + 8u);
        uint support = AVBD_MAX_UINT;
        for (uint h = 0u; h < d.nbHandledObsNodes; ++h)
        {
            const uint2 hn = pxgArenaLdUint2(d.handledObsNodes + h * 8u);
            if (hn.x == rigidInd.x && hn.y == rigidInd.y) { support = h; break; }
        }
        if (support != AVBD_MAX_UINT && d.nbObstacles != 0u) continue;
        const uint clothId = pxgScGetClothId(pairInd1);
        const uint elemId = pxgFcGetClothElementIndex(pairInd1);
        if (elemId >= PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI) continue;
        const uint slot = pxgArenaU(d.clothIdToSlot + clothId * 4u);
        if (slot >= d.nbActiveCloths) continue;
        AvbdClothMetaW m = avbdContactChart;
        if (slot != 0u) m = avbdLdMetaW(d.clothMetas,slot);
        const float4 contactRest = pxgArenaLdFloat4(rigidPtsPtr + workIdx * 16u);
        const float4 normalPen = pxgArenaLdFloat4(rigidNPsPtr + workIdx * 16u);
        const float4 bary = pxgArenaLdFloat4(rigidBarysPtr + workIdx * 16u);
#else
        const PxgFemOtherContactInfo ci = rigidInfosPtr[workIdx];
        const uint64_t rigidInd = ci.pairInd0;
        const uint pairInd1 = ci.pairInd1;
        uint support = AVBD_MAX_UINT;
        for (uint h = 0u; h < avbdDescPtr->mNbHandledObsNodes; ++h)
        {
            if (avbdDescPtr->mHandledObsNodes[h] == rigidInd) { support = h; break; }
        }
        if (support != AVBD_MAX_UINT && avbdDescPtr->mNbObstacles != 0u) continue;
        const uint clothId = pxgScGetClothId(pairInd1);
        const uint elemId = pxgFcGetClothElementIndex(pairInd1);
        if (elemId >= PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI) continue;
        const uint slot = avbdDescPtr->mClothIdToSlot[clothId];
        if (slot >= avbdDescPtr->mNbActiveCloths) continue;
        const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
        const float4 contactRest = rigidPtsPtr[workIdx];
        const float4 normalPen = rigidNPsPtr[workIdx];
        const float4 bary = rigidBarysPtr[workIdx];
#endif

#if PXG_WGSL
        const uint vBase = m.vertBase, nV = m.nbVerts, nT = m.nbTris;
        const float dt = d.dt, radius = max(m.ogcRadius,1.0e-4f);
        const float maxTravel = d.maxSubEpochDisp, areal = m.arealStiff;
        const uint matId = pxgArenaU(ciBase + 12u) & ~PXG_SC_OTHER_COLLISION_FLAG_MASK;
        const uint matCount = d.rigidMaterialCount;
        float mu = m.dynamicFriction;
#else
        const uint vBase = m.mVertBase, nV = m.mNbVerts, nT = m.mNbTris;
        const float dt = avbdDescPtr->mDt, radius = max(m.mOgcRadius,1.0e-4f);
        const float maxTravel = avbdDescPtr->mMaxSubEpochDisp, areal = m.mArealStiff;
        const uint matId = ci.pxgGetRigidMaterialIndex();
        const uint matCount = avbdDescPtr->mRigidMaterialCount;
        float mu = m.mDynamicFriction;
#endif
        const float gap = normalPen.w - contactRest.w;
        const bool prescribed = support != AVBD_MAX_UINT;
        if (!prescribed && gap > radius + maxTravel) continue;
        const uint arity = bary.w != 0.0f ? 1u : 3u;
        if (elemId >= (arity == 1u ? nV : nT) || (prescribed && matId >= matCount))
        {
            avbdRowError(AVBD_DESC, 2u);
            continue;
        }
        uint4 verts = uint4(vBase + elemId, AVBD_MAX_UINT, AVBD_MAX_UINT, AVBD_MAX_UINT);
        float4 weights = float4(1.0f,0.0f,0.0f,0.0f);
        if (arity == 3u)
        {
#if PXG_WGSL
            const uint3 tri = pxgArenaLdUint4(m.triIndicesPtr + elemId*16u).xyz;
#else
            const uint3 tri = m.mTriangleVertexIndicesPtr[elemId].xyz;
#endif
            if (max(max(tri.x,tri.y),tri.z) >= nV || !(abs(bary.x+bary.y+bary.z-1.0f) <= 1.e-4f))
            {
                avbdRowError(AVBD_DESC, 2u);
                continue;
            }
            verts.xyz = tri + vBase;
            weights.xyz = bary.xyz;
        }

        float mobility = 0.0f;
        float3 anchor = float3(0.0f), predicted = float3(0.0f), elastic = float3(0.0f);
        for (uint k=0u; k<arity; ++k)
        {
            const uint v = verts[k];
            const float4 hat = AVBD_F4(AVBD_DESC,xHat,mXHat,v);
            mobility += weights[k]*weights[k]*hat.w;
            if (prescribed)
            {
                anchor += weights[k]*AVBD_F4(AVBD_DESC,xStart,mXStart,v).xyz;
                predicted += weights[k]*hat.xyz;
                elastic += weights[k]*AVBD_F4(AVBD_DESC,basisScratch,mBasisScratch,2u*v).xyz;
            }
        }

        float4 plane, anchorMu, seed, slip, dual;
        if (prescribed)
        {
            if (!(mobility > 0.0f)) continue;
            if (!(abs(dot(normalPen.xyz,normalPen.xyz)-1.0f) < 1.e-3f) || !isfinite(gap))
            {
                avbdRowError(AVBD_DESC, 2u);
                continue;
            }
#if PXG_WGSL
            const PxgAvbdAnalyticObstacle body = avbdLdObsW(d.obstacles,support);
            const uint material = rigidMatsPtr + 24u*matId;
            mu = pxgFcCombineScalars(pxgArenaF(material),mu,int(pxgArenaLdU8(material + 18u)));
#else
            const PxgAvbdAnalyticObstacle body = avbdDescPtr->mObstacles[support];
            mu = pxgFcCombineScalars(rigidMatsPtr[matId].dynamicFriction,mu,int(rigidMatsPtr[matId].fricCombineMode));
#endif
            // The sphere vertex writer stores a cloth point, the plane writer
            // stores a rigid point. Reconstruct the same signed end plane from
            // the advected cloth witness and NP separation in both cases.
            const float3 n = avbdQuatRotate(body.mQuat,normalPen.xyz);
            const float3 end = body.mComPad.xyz + avbdQuatRotate(body.mQuat,
                (anchor-body.mComPad.xyz) + body.mLinVelRest.xyz*dt);
            const float3 trial = predicted-end;
            const float motion = dot(n,trial);
            const float endGap = gap+motion;
            const float metric = 1.0f/(mobility*dt*dt);
            plane = float4(n,dot(n,end)-gap);
            anchorMu = float4(end,mu);
            dual = float4(n*(min(0.0f,endGap)*metric), AVBD_SURFACE_CONDITIONING*metric);
            slip = float4(0.0f,0.0f,0.0f,AVBD_PRESCRIBED_ROW);
            seed = float4(0.0f);
            // Transport the membrane gradient from the step-start witness to
            // the same frame as the end plane. In displacement units the
            // free relative trial is trial - elasticEnd. Its normal component
            // sets the Coulomb budget, its tangent sets the sticking demand.
            const float3 elasticEnd = avbdQuatRotate(body.mQuat,elastic);
            const float normalLoad = dot(elasticEnd,n);
            const float load = max(0.0f,normalLoad-endGap);
            const float3 tangent = trial-n*motion;
            const float3 demand = tangent-(elasticEnd-n*normalLoad);
            // Scale only inertial slip in the predictor. The primal already
            // applies the elastic gradient. Bound both the estimated sticking
            // response and the actual seed by the same friction budget.
            const float len = max(length(tangent),length(demand));
#if PXG_WGSL
            const float skin = m.contactOffset-m.restOffset;
#else
            const float skin = m.mContactOffset-m.mRestOffset;
#endif
            // Under membrane pressure a persistent contact can have a small
            // positive inertial gap. Require both witnesses inside the cloth
            // contact skin in that case. Swept NP candidates alone provide
            // no friction. A crossing still uses the signed end gap.
            if ((endGap <= 0.0f || max(gap,endGap) <= skin) && load > 0.0f && len > 0.0f)
            {
                const float gain = min(1.0f,mu*load/len)/mobility;
                // The nodal leverage must use the same fractional response.
                seed = float4(-tangent*gain,gain);
            }
        }
        else
        {
            const float3 n = -normalPen.xyz;
            const float3 t = avbdOrthoPerp(n);
            const float inert = mobility > 1.0e-10f ? 1.0f/(mobility*dt*dt) : 1.0e5f;
            float rho, kc, limit;
            avbdEvalPenaltyFromInert(inert, areal, rho, kc, limit);
            plane = float4(n,dot(contactRest.xyz,n));
            anchorMu = float4(t,mu);
            seed = float4(cross(n,t),radius);
            slip = float4(0.0f,0.0f,kc,1.0f);
            dual = float4(0.0f,rho,0.0f,0.0f);
        }

#if PXG_WGSL
        const uint i = pxgArenaAtomicAddU(d.ogcCounts,1u);
        const uint capacity = d.maxOgcContacts;
#else
        uint i = 0u;
        InterlockedAdd(avbdDescPtr->mOgcCounts[0],1u,i);
        const uint capacity = avbdDescPtr->mMaxOgcContacts;
#endif
        if (i >= capacity)
        {
            avbdRowError(AVBD_DESC,1u);
            continue;
        }
#if PXG_WGSL
        pxgArenaStUint4(d.ogcVerts + 16u*i, verts);
        pxgArenaStFloat4(d.ogcWeights + 16u*i, weights);
        pxgArenaStFloat4(d.ogcNormalC0 + 16u*i, plane);
        pxgArenaStFloat4(d.ogcTan0Mu + 16u*i, anchorMu);
        pxgArenaStFloat4(d.ogcTan1Radius + 16u*i, seed);
        pxgArenaStFloat4(d.ogcRigidSlipStiff + 16u*i, slip);
        pxgArenaStFloat4(d.ogcDualState + 16u*i, dual);
        pxgArenaStUint4(d.ogcRigidMeta + 16u*i, uint4(rigidInd.x,slot,workIdx,arity));
#else
        avbdDescPtr->mOgcVerts[i] = verts;
        avbdDescPtr->mOgcWeights[i] = weights;
        avbdDescPtr->mOgcNormalC0[i] = plane;
        avbdDescPtr->mOgcTan0Mu[i] = anchorMu;
        avbdDescPtr->mOgcTan1Radius[i] = seed;
        avbdDescPtr->mOgcRigidSlipStiff[i] = slip;
        avbdDescPtr->mOgcDualState[i] = dual;
        avbdDescPtr->mOgcRigidMeta[i] = uint4(uint(rigidInd & 0xffffffffull),slot,workIdx,arity);
#endif
        // Even a zero-weight corner is constrained by the support plane.
        for (uint k=0u; k<arity; ++k)
            avbdAppendIncidence(AVBD_DESC, verts[k], (i<<2u)|k);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: avbd_clothWarmPredictLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothWarmPredictLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint refreshOnly
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    uint refreshOnly
#endif
)
{
#if PXG_WGSL
    avbdCacheContactInput(dispatchThreadId.x,avbdDescPtr,0u);
#endif
    const uint gVert = dispatchThreadId.x;
#if PXG_WGSL
    const AvbdDescW d = avbdContactDesc;
    if (gVert >= d.totalVerts) return;
    if (d.sheetRadius>0.0f)
    {
        avbdSheetSeed(d,gVert,refreshOnly);
        return;
    }
    AvbdClothMetaW m = avbdContactChart;
    if (d.nbActiveCloths>1u) m = avbdLdMetaW(d.clothMetas,avbdFindClothSlotW(d,gVert));
    const float hChar = max(m.charEdgeLen, 1.0e-4f);
    const float clothMaxSub = max(m.maxSubDisp, 1.0e-3f);

    uint minBits = pxgArenaU(d.minBoundBits + gVert * 4u);
    const uint triBeg = pxgArenaU(d.vertTriOffsets + gVert * 4u);
    const uint triEnd = pxgArenaU(d.vertTriOffsets + (gVert + 1u) * 4u);
    for (uint it = triBeg; it < triEnd; ++it)
    {
        const uint gTri = pxgArenaU(d.vertTriRefs + it * 4u) >> 2u;
        const uint4 tv = pxgArenaLdUint4(d.triVerts + gTri * 16u);
        minBits = min(minBits, pxgArenaU(d.minBoundBits + tv.x * 4u));
        minBits = min(minBits, pxgArenaU(d.minBoundBits + tv.y * 4u));
        minBits = min(minBits, pxgArenaU(d.minBoundBits + tv.z * 4u));
    }
    const float bVal = clamp(asfloat(minBits), 0.0f, clothMaxSub);
    const float sigma = clamp(asfloat(pxgArenaU(d.ogcCounts + 8u)), 0.0f, 1.0f);
    const float4 snap4 = pxgArenaLdFloat4(d.xColorSnap + gVert * 16u);
    const float3 startPos = pxgArenaLdFloat4(d.xStart + gVert * 16u).xyz;
    const float4 hat = pxgArenaLdFloat4(d.xHat + gVert * 16u);
    const float suppFrac = clamp(snap4.w, 0.0f, 1.0f);
    const float invM = hat.w;
    const float3 anchorPos = (invM > 0.0f) ? (startPos + snap4.xyz * sigma) : startPos;
    pxgArenaStFloat4(d.xDcd + gVert * 16u, float4(anchorPos, bVal));
    if (refreshOnly != 0u) return;

    uint minHingeBits = minBits;
    const uint hBeg = pxgArenaU(d.vertHingeOffsets + gVert * 4u);
    const uint hEnd = pxgArenaU(d.vertHingeOffsets + (gVert + 1u) * 4u);
    for (uint ih = hBeg; ih < hEnd; ++ih)
    {
        const uint gHinge = pxgArenaU(d.vertHingeRefs + ih * 4u) >> 2u;
        const uint4 hv = pxgArenaLdUint4(d.hingeVerts + gHinge * 16u);
        minHingeBits = min(minHingeBits, pxgArenaU(d.minBoundBits + hv.x * 4u));
        minHingeBits = min(minHingeBits, pxgArenaU(d.minBoundBits + hv.y * 4u));
        minHingeBits = min(minHingeBits, pxgArenaU(d.minBoundBits + hv.z * 4u));
        minHingeBits = min(minHingeBits, pxgArenaU(d.minBoundBits + hv.w * 4u));
    }
    const float bVal2Ring = clamp(asfloat(minHingeBits), 0.0f, clothMaxSub);

    float3 x0 = hat.xyz - d.gravity * (d.dt * d.dt * suppFrac);
    if (invM > 0.0f)
    {
        const float ogcR = max(m.ogcRadius, 1.0e-4f);
        const float massTerm = 1.0f / (d.dt * d.dt * invM);
        float vPenInit = 0.0f, vKc = 0.0f, vPenMax = 0.0f;
        avbdEvalObsPenaltyFromInert(massTerm, m.arealStiff, vPenInit, vKc, vPenMax);
        const uint obsLim = min(d.nbObstacles, d.maxObsPerVert);
        float3 shift0 = x0 - startPos;
        for (uint o = 0u; o < obsLim; ++o)
        {
            const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
            const float4 warmDual = pxgArenaLdFloat4(d.obstacleDualState + (gVert * d.maxObsPerVert + o) * 16u);
            float2 dummyLamT = float2(0.0f, 0.0f);
            shift0 = avbdApplyObsWarmContactAndFriction(startPos, hat.xyz, shift0, obs, warmDual.x, massTerm, vPenInit, vKc, m.dynamicFriction, m.restOffset, ogcR, hChar, d.dt, 1.0f, true, dummyLamT);
        }
        x0 = avbdProjectSupports(AVBD_DESC, gVert, startPos + shift0, invM, true);
        const float warmCap = min(bVal, bVal2Ring + 0.50f * hChar);
        bool warmClamped = false;
        x0 = avbdClampDualOgcBalls(x0, anchorPos, warmCap, startPos, max(d.maxSubEpochDisp, clothMaxSub), warmClamped);

    }
    pxgArenaStFloat4(m.posPtr + (gVert - m.vertBase) * 16u, float4(x0, invM));
#else
    if (gVert >= avbdDescPtr->mTotalVerts) return;
    if (avbdDescPtr->mSheetRadius>0.0f)
    {
        avbdSheetSeed(avbdDescPtr,gVert,refreshOnly);
        return;
    }
    const uint slot = avbdFindClothSlot(avbdDescPtr, gVert);
    const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
    const float hChar = max(m.mCharEdgeLen, 1.0e-4f);
    const float clothMaxSub = max(m.mMaxSubDisp, 1.0e-3f);

    uint minBits = avbdDescPtr->mMinBoundBits[gVert];
    const uint triBeg = avbdDescPtr->mVertTriOffsets[gVert];
    const uint triEnd = avbdDescPtr->mVertTriOffsets[gVert + 1u];
    for (uint it = triBeg; it < triEnd; ++it)
    {
        const uint gTri = avbdDescPtr->mVertTriRefs[it] >> 2u;
        const uint4 tv = avbdDescPtr->mTriVerts[gTri];
        minBits = min(minBits, avbdDescPtr->mMinBoundBits[tv.x]);
        minBits = min(minBits, avbdDescPtr->mMinBoundBits[tv.y]);
        minBits = min(minBits, avbdDescPtr->mMinBoundBits[tv.z]);
    }
    const float bVal = clamp(asfloat(minBits), 0.0f, clothMaxSub);
    const float sigma = clamp(asfloat(avbdDescPtr->mOgcCounts[2]), 0.0f, 1.0f);
    const float4 snap4 = avbdDescPtr->mXColorSnap[gVert];
    const float3 startPos = avbdDescPtr->mXStart[gVert].xyz;
    const float4 hat = avbdDescPtr->mXHat[gVert];
    const float suppFrac = clamp(snap4.w, 0.0f, 1.0f);
    const float invM = hat.w;
    const float3 anchorPos = (invM > 0.0f) ? (startPos + snap4.xyz * sigma) : startPos;
    avbdDescPtr->mXDcd[gVert] = float4(anchorPos, bVal);
    if (refreshOnly != 0u) return;

    uint minHingeBits = minBits;
    const uint hBeg = avbdDescPtr->mVertHingeOffsets[gVert];
    const uint hEnd = avbdDescPtr->mVertHingeOffsets[gVert + 1u];
    for (uint ih = hBeg; ih < hEnd; ++ih)
    {
        const uint gHinge = avbdDescPtr->mVertHingeRefs[ih] >> 2u;
        const uint4 hv = avbdDescPtr->mHingeVerts[gHinge];
        minHingeBits = min(minHingeBits, avbdDescPtr->mMinBoundBits[hv.x]);
        minHingeBits = min(minHingeBits, avbdDescPtr->mMinBoundBits[hv.y]);
        minHingeBits = min(minHingeBits, avbdDescPtr->mMinBoundBits[hv.z]);
        minHingeBits = min(minHingeBits, avbdDescPtr->mMinBoundBits[hv.w]);
    }
    const float bVal2Ring = clamp(asfloat(minHingeBits), 0.0f, clothMaxSub);

    const float3 grav = float3(avbdDescPtr->mGravityX, avbdDescPtr->mGravityY, avbdDescPtr->mGravityZ);
    float3 x0 = hat.xyz - grav * (avbdDescPtr->mDt * avbdDescPtr->mDt * suppFrac);
    if (invM > 0.0f)
    {
        const float ogcR = max(m.mOgcRadius, 1.0e-4f);
        const float massTerm = 1.0f / (avbdDescPtr->mDt * avbdDescPtr->mDt * invM);
        float vPenInit = 0.0f, vKc = 0.0f, vPenMax = 0.0f;
        avbdEvalObsPenaltyFromInert(massTerm, m.mArealStiff, vPenInit, vKc, vPenMax);
        const uint obsLim = min(avbdDescPtr->mNbObstacles, avbdDescPtr->mMaxObsPerVert);
        float3 shift0 = x0 - startPos;
        for (uint o = 0u; o < obsLim; ++o)
        {
            const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
            const float4 warmDual = avbdDescPtr->mObstacleDualState[gVert * avbdDescPtr->mMaxObsPerVert + o];
            float2 dummyLamT = float2(0.0f, 0.0f);
            shift0 = avbdApplyObsWarmContactAndFriction(startPos, hat.xyz, shift0, obs, warmDual.x, massTerm, vPenInit, vKc, m.mDynamicFriction, m.mRestOffset, ogcR, hChar, avbdDescPtr->mDt, 1.0f, true, dummyLamT);
        }
        x0 = avbdProjectSupports(AVBD_DESC, gVert, startPos + shift0, invM, true);
        const float warmCap = min(bVal, bVal2Ring + 0.50f * hChar);
        bool warmClamped = false;
        x0 = avbdClampDualOgcBalls(x0, anchorPos, warmCap, startPos, max(avbdDescPtr->mMaxSubEpochDisp, clothMaxSub), warmClamped);

    }
    m.mPositionInvMassPtr[gVert - m.mVertBase] = float4(x0, invM);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 7: avbd_clothColorSnapshotLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothColorSnapshotLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint colorBeg,
    uint colorCount,
    uint useColorOrder
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    uint colorBeg,
    uint colorCount,
    uint useColorOrder
#endif
)
{
#if PXG_WGSL
    avbdCacheContactInput(dispatchThreadId.x,avbdDescPtr,0u);
#endif
    const uint tid = dispatchThreadId.x;
    if (tid >= colorCount) return;
#if PXG_WGSL
    const AvbdDescW d = avbdContactDesc;
    const uint gVert = (useColorOrder != 0u) ? pxgArenaU(d.colorVertOrder + (colorBeg + tid) * 4u) : tid;
    if (gVert >= d.totalVerts) return;
    AvbdClothMetaW m = avbdContactChart;
    if (d.nbActiveCloths>1u) m = avbdLdMetaW(d.clothMetas,avbdFindClothSlotW(d,gVert));
    const float4 cur = pxgArenaLdFloat4(m.posPtr + (gVert - m.vertBase) * 16u);
    pxgArenaStFloat4(d.xColorSnap + gVert * 16u, cur);
#else
    const uint gVert = (useColorOrder != 0u) ? avbdDescPtr->mColorVertOrder[colorBeg + tid] : tid;
    if (gVert >= avbdDescPtr->mTotalVerts) return;
    const uint slot = avbdFindClothSlot(avbdDescPtr, gVert);
    const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
    avbdDescPtr->mXColorSnap[gVert] = m.mPositionInvMassPtr[gVert - m.mVertBase];
#endif
}

// ---------------------------------------------------------------------------
// Kernel 8: avbd_clothColorPrimalLaunch (Colored In-Place 3x3 GS Primal)

#if PXG_WGSL
#define AVBD_GLOBAL_ARG uint
#else
#define AVBD_GLOBAL_ARG PxgAvbdGlobalDesc*
#endif

void avbdClothNode(uint3 dispatchThreadId, AVBD_GLOBAL_ARG avbdDescPtr, uint colorBeg,
    uint colorCount, bool residualOnly)
{
    const uint tid = dispatchThreadId.x;
#if PXG_WGSL
    // Every lane must participate before the partial last group returns.
    avbdCacheContactInput(tid,avbdDescPtr,0u);
    if (residualOnly) colorCount = avbdContactDesc.totalVerts;
#else
    if (residualOnly) colorCount = avbdDescPtr->mTotalVerts;
#endif
    if (tid >= colorCount)
        return;

#if PXG_WGSL
    const AvbdDescW d = avbdContactDesc;
    const uint gVert = pxgArenaU(d.colorVertOrder + (colorBeg + tid) * 4u);
    if (gVert >= d.totalVerts) return;
    AvbdClothMetaW m = avbdContactChart;
    if (d.nbActiveCloths>1u) m = avbdLdMetaW(d.clothMetas,avbdFindClothSlotW(d,gVert));
    const float4 cur4 = pxgArenaLdFloat4(m.posPtr + (gVert - m.vertBase) * 16u);
    const float invM = cur4.w;
    if (invM <= 0.0f) return;
    const float3 curPos = cur4.xyz;
    const float3 hatPos = pxgArenaLdFloat4(d.xHat + gVert * 16u).xyz;
    const float3 startPos = pxgArenaLdFloat4(d.xStart + gVert * 16u).xyz;
    const float4 dcd4 = pxgArenaLdFloat4(d.xDcd + gVert * 16u);
    const float dt = d.dt;
    const float restOff = m.restOffset;
    const float ogcR = max(m.ogcRadius, 1.0e-4f);
    const float hChar = max(m.charEdgeLen, 1.0e-4f);
    const float arealStiff = m.arealStiff;
    const float clothFric = m.dynamicFriction;
    const float clothMaxSub = max(m.maxSubDisp, 1.0e-3f);
    const float maxEpochDisp = max(d.maxSubEpochDisp, clothMaxSub);
#else
    const uint gVert = avbdDescPtr->mColorVertOrder[colorBeg + tid];
    if (gVert >= avbdDescPtr->mTotalVerts) return;
    const uint slot = avbdFindClothSlot(avbdDescPtr, gVert);
    const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
    const float4 cur4 = m.mPositionInvMassPtr[gVert - m.mVertBase];
    const float invM = cur4.w;
    if (invM <= 0.0f) return;
    const float3 curPos = cur4.xyz;
    const float3 hatPos = avbdDescPtr->mXHat[gVert].xyz;
    const float3 startPos = avbdDescPtr->mXStart[gVert].xyz;
    const float4 dcd4 = avbdDescPtr->mXDcd[gVert];
    const float dt = avbdDescPtr->mDt;
    const float restOff = m.mRestOffset;
    const float ogcR = max(m.mOgcRadius, 1.0e-4f);
    const float hChar = max(m.mCharEdgeLen, 1.0e-4f);
    const float arealStiff = m.mArealStiff;
    const float clothFric = m.mDynamicFriction;
    const float clothMaxSub = max(m.mMaxSubDisp, 1.0e-3f);
    const float maxEpochDisp = max(avbdDescPtr->mMaxSubEpochDisp, clothMaxSub);
#endif

    const float invDt2 = 1.0f / (dt * dt);
    const float massTerm = invDt2 / invM;
    float vPenInit = 0.0f, vKc = 0.0f, vPenMax = 0.0f;
    avbdEvalObsPenaltyFromInert(massTerm, arealStiff, vPenInit, vKc, vPenMax);
    const float3 gradInert = (curPos - hatPos) * massTerm;
    float3 grad = gradInert;
    AvbdMat3 H = avbdMat3Diag(massTerm);

#if PXG_WGSL
    const bool sheet = d.basisData != 0u;
#else
    const bool sheet = avbdDescPtr->mBasisData != (uint4*)0;
#endif
    const float maxTravel = max(dcd4.w, 0.0f) + max(length(curPos-startPos), length(curPos-dcd4.xyz));

    // 1. Corotated membrane triangles
    float eMemCur = 0.0f;
#if PXG_WGSL
    const uint triBeg = pxgArenaU(d.vertTriOffsets + gVert * 4u);
    const uint triEnd = pxgArenaU(d.vertTriOffsets + (gVert + 1u) * 4u);
#else
    const uint triBeg = avbdDescPtr->mVertTriOffsets[gVert];
    const uint triEnd = avbdDescPtr->mVertTriOffsets[gVert + 1u];
#endif
    for (uint it = triBeg; it < triEnd; ++it)
    {
#if PXG_WGSL
        const uint ref = pxgArenaU(d.vertTriRefs + it * 4u);
        const uint gTri = ref >> 2u;
        const uint corner = ref & 3u;
        const uint4 tv = pxgArenaLdUint4(d.triVerts + gTri * 16u);
        const float4 dm = pxgArenaLdFloat4(d.triDmInv + gTri * 16u);
        const float4 tm = pxgArenaLdFloat4(d.triMat + gTri * 16u);
        const float3 x0 = (corner == 0u) ? curPos : pxgArenaLdFloat4(m.posPtr + (tv.x - m.vertBase) * 16u).xyz;
        const float3 x1 = (corner == 1u) ? curPos : pxgArenaLdFloat4(m.posPtr + (tv.y - m.vertBase) * 16u).xyz;
        const float3 x2 = (corner == 2u) ? curPos : pxgArenaLdFloat4(m.posPtr + (tv.z - m.vertBase) * 16u).xyz;
#else
        const uint ref = avbdDescPtr->mVertTriRefs[it];
        const uint gTri = ref >> 2u;
        const uint corner = ref & 3u;
        const uint4 tv = avbdDescPtr->mTriVerts[gTri];
        const float4 dm = avbdDescPtr->mTriDmInv[gTri];
        const float4 tm = avbdDescPtr->mTriMat[gTri];
        const float3 x0 = (corner == 0u) ? curPos : m.mPositionInvMassPtr[tv.x - m.mVertBase].xyz;
        const float3 x1 = (corner == 1u) ? curPos : m.mPositionInvMassPtr[tv.y - m.mVertBase].xyz;
        const float3 x2 = (corner == 2u) ? curPos : m.mPositionInvMassPtr[tv.z - m.mVertBase].xyz;
#endif
        const float area = tm.x;
        const float mu = tm.y;
        const float lam = tm.z;
        if (area > 0.0f && mu > 0.0f)
        {
            float3 gTriVec = float3(0.0f, 0.0f, 0.0f);
            AvbdMat3 HTri = avbdMat3Zero();
            float eTri = 0.0f;
            avbdEvalCorotatedMembrane(x0, x1, x2, dm, area, mu, lam, corner, sheet, maxTravel, gTriVec, HTri, eTri);
            eMemCur += eTri;
            grad += gTriVec;
            H = avbdMat3Add(H, HTri);
        }
    }

    // 1b. Cooked multi-hop unilateral tension tethers (against xColorSnap for color parallelism)
#if PXG_WGSL
    const uint tetBeg = pxgArenaU(d.vertTetherOffsets + gVert * 4u);
    const uint tetEnd = pxgArenaU(d.vertTetherOffsets + (gVert + 1u) * 4u);
#else
    const uint tetBeg = avbdDescPtr->mVertTetherOffsets[gVert];
    const uint tetEnd = avbdDescPtr->mVertTetherOffsets[gVert + 1u];
#endif
    for (uint itet = tetBeg; itet < tetEnd; ++itet)
    {
#if PXG_WGSL
        const float4 td = pxgArenaLdFloat4(d.tetherData + itet * 16u);
        const uint targetV = asuint(td.x);
        const float3 pT = pxgArenaLdFloat4(d.xColorSnap + targetV * 16u).xyz;
#else
        const float4 td = avbdDescPtr->mTetherData[itet];
        const uint targetV = asuint(td.x);
        const float3 pT = avbdDescPtr->mXColorSnap[targetV].xyz;
#endif
        const float3 diff = curPos - pT;
        const float len = length(diff);
        if (len > td.y && len > 1.0e-7f)
        {
            const float excess = len - td.y;
            const float kTet = td.z;
            const float3 dir = diff / len;
            const float ratio = excess / len;
            eMemCur += 0.5f * kTet * excess * excess;
            grad += dir * (kTet * excess);
            H = avbdMat3Add(H, avbdMat3Add(avbdMat3Diag(kTet * ratio), avbdMat3OuterScale(dir, dir, kTet * (1.0f - ratio))));
        }
    }

    float3 gradOther = float3(0.0f, 0.0f, 0.0f);
    AvbdMat3 HOther = avbdMat3Zero();

    // 2. Dihedral bending hinges
#if PXG_WGSL
    const uint hBeg = pxgArenaU(d.vertHingeOffsets + gVert * 4u);
    const uint hEnd = pxgArenaU(d.vertHingeOffsets + (gVert + 1u) * 4u);
#else
    const uint hBeg = avbdDescPtr->mVertHingeOffsets[gVert];
    const uint hEnd = avbdDescPtr->mVertHingeOffsets[gVert + 1u];
#endif
    for (uint ih = hBeg; ih < hEnd; ++ih)
    {
#if PXG_WGSL
        const uint ref = pxgArenaU(d.vertHingeRefs + ih * 4u);
        const uint gH = ref >> 2u;
        const uint corner = ref & 3u;
        const uint4 hv = pxgArenaLdUint4(d.hingeVerts + gH * 16u);
        const float4 hr = pxgArenaLdFloat4(d.hingeRest + gH * 16u);
#else
        const uint ref = avbdDescPtr->mVertHingeRefs[ih];
        const uint gH = ref >> 2u;
        const uint corner = ref & 3u;
        const uint4 hv = avbdDescPtr->mHingeVerts[gH];
        const float4 hr = avbdDescPtr->mHingeRest[gH];
#endif
        const float k = hr.w;
        if (k > 0.0f)
        {
#if PXG_WGSL
            const float3 x0 = (corner == 0u) ? curPos : pxgArenaLdFloat4(d.xColorSnap + hv.x * 16u).xyz;
            const float3 x1 = (corner == 1u) ? curPos : pxgArenaLdFloat4(d.xColorSnap + hv.y * 16u).xyz;
            const float3 x2 = (corner == 2u) ? curPos : pxgArenaLdFloat4(m.posPtr + (hv.z - m.vertBase) * 16u).xyz;
            const float3 x3 = (corner == 3u) ? curPos : pxgArenaLdFloat4(m.posPtr + (hv.w - m.vertBase) * 16u).xyz;
#else
            const float3 x0 = (corner == 0u) ? curPos : avbdDescPtr->mXColorSnap[hv.x].xyz;
            const float3 x1 = (corner == 1u) ? curPos : avbdDescPtr->mXColorSnap[hv.y].xyz;
            const float3 x2 = (corner == 2u) ? curPos : m.mPositionInvMassPtr[hv.z - m.mVertBase].xyz;
            const float3 x3 = (corner == 3u) ? curPos : m.mPositionInvMassPtr[hv.w - m.mVertBase].xyz;
#endif
            const float3 e = x0 - x2;
            const float3 f = x1 - x2;
            const float3 h = x3 - x2;
            float3 n0 = cross(h, e);
            float3 n1 = cross(f, h);
            const float r0 = length(n0);
            const float r1 = length(n1);
            const float lenH = length(h);
            if (r0 > 1.0e-7f && r1 > 1.0e-7f && lenH > 1.0e-7f)
            {
                n0 /= r0;
                n1 /= r1;
                const float3 axis = h / lenH;
                const float cosine = dot(n0, n1);
                const float sine = dot(axis, cross(n0, n1));
                const float w0 = (corner == 0u) ? 1.0f : 0.0f;
                const float w1 = (corner == 1u) ? 1.0f : 0.0f;
                const float w2 = (corner == 2u) ? 1.0f : 0.0f;
                const float w3 = (corner == 3u) ? 1.0f : 0.0f;
                const float edge = w3 - w2;
                const float3 dTheta = n0 * ((edge * dot(axis, e) - (w0 - w2) * lenH) / r0)
                                    + n1 * ((edge * dot(axis, f) - (w1 - w2) * lenH) / r1);
                gradOther += dTheta * (k * (sine * hr.y - cosine * hr.z));
                HOther = avbdMat3Add(HOther, avbdMat3OuterScale(dTheta, dTheta, k));
            }
        }
    }

    // 3. Analytic primitive obstacles (OGC C2 normal envelope + Coulomb surface friction)
#if PXG_WGSL
    const uint obsLim = min(d.nbObstacles, d.maxObsPerVert);
#else
    const uint obsLim = min(avbdDescPtr->mNbObstacles, avbdDescPtr->mMaxObsPerVert);
#endif
    bool anyContactActive = false;
    for (uint o = 0u; o < obsLim; ++o)
    {
#if PXG_WGSL
        const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
        const float4 dual = pxgArenaLdFloat4(d.obstacleDualState + (gVert * d.maxObsPerVert + o) * 16u);
#else
        const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
        const float4 dual = avbdDescPtr->mObstacleDualState[gVert * avbdDescPtr->mMaxObsPerVert + o];
#endif
        float3 n = float3(0.0f, 1.0f, 0.0f);
        const float sdf = avbdEvalAnalyticSdf(obs, curPos, n);
        float rHardObs = 0.0f, rTriHardObs = 0.0f, rObs = 0.0f, sagObs = 0.0f;
        avbdEvalObsClearances(obs, restOff, ogcR, hChar, rHardObs, rTriHardObs, rObs, sagObs);
        const float rho = max(dual.y, vPenInit);
        if (sdf < rObs * 1.75f || dual.x < 0.0f)
        {
            const float dSafe = max(sdf, avbdMinGap(rObs));
            float fN = 0.0f, hN = 0.0f;
            avbdOgcNormalEnvelope(dSafe, dual.x, rho, rObs, vKc, fN, hN);
            if (fN > 0.0f)
            {
                anyContactActive = true;
                gradOther -= n * fN;
                HOther = avbdMat3Add(HOther, avbdMat3OuterScale(n, n, hN));

                const float mu = max(clothFric, obs.mGeomFriction.w);
                if (mu > 0.0f)
                {
                    float3 nStart = float3(0.0f, 1.0f, 0.0f);
                    avbdEvalAnalyticSdf(obs, startPos, nStart);
                    float3 t0 = float3(0.0f, 0.0f, 0.0f), t1 = float3(0.0f, 0.0f, 0.0f);
                    avbdObsTangentBasis(nStart, n, t0, t1);
                    const float3 surfVel = avbdEvalObsSurfaceVel(obs, curPos);
                    const float3 relDisp = (curPos - startPos) - surfVel * dt;
                    const float2 slip = float2(dot(relDisp, t0), dot(relDisp, t1));
                    const float rhoT = 24.0f * massTerm;
                    const float2 trialT = float2(dual.z, dual.w) + slip * rhoT;
                    const float trialMag = length(trialT);
                    const float fMax = mu * fN;
                    const float2 fT = (trialMag > fMax && trialMag > 1.0e-12f) ? (trialT * (fMax / trialMag)) : trialT;
                    gradOther += t0 * fT.x + t1 * fT.y;
                    const float kTan = (trialMag > fMax && trialMag > 1.0e-12f) ? (rhoT * (fMax / trialMag)) : rhoT;
                    const AvbdMat3 P = avbdMat3Add(avbdMat3Diag(kTan), avbdMat3OuterScale(n, n, -kTan));
                    HOther = avbdMat3Add(HOther, P);
                }
            }
        }
    }

    // 4. Compiled OGC cloth-cloth (VT/EE) and NP rigid contacts (reading xColorSnap for zero race)
#if PXG_WGSL
    const uint vc = min(pxgArenaU(d.vertContactCounts + gVert * 4u), d.maxContactsPerVert);
#else
    const uint vc = min(avbdDescPtr->mVertContactCounts[gVert], avbdDescPtr->mMaxContactsPerVert);
#endif
    const uint firstForce = sheet ? AVBD_U(AVBD_DESC,minBoundBits,mMinBoundBits,3u*gVert) : 0u;
    const uint endForce = sheet ? AVBD_U(AVBD_DESC,minBoundBits,mMinBoundBits,3u*gVert+2u) : 0u;
    for (uint ic=firstForce;ic<endForce;++ic)
    {
        const uint ref = AVBD_U(AVBD_DESC,vertContactRefs,mVertContactRefs,ic);
        const uint row = ref>>3u;
        const float4 state = AVBD_F4(AVBD_DESC,ogcDualState,mOgcDualState,row);
        const float4 weights = (ref&4u)!=0u ? AVBD_F4(AVBD_DESC,ogcTan0Mu,mOgcTan0Mu,row) :
            AVBD_F4(AVBD_DESC,ogcWeights,mOgcWeights,row);
        const float weight = weights[ref&3u];
        const float4 axis = AVBD_F4(AVBD_DESC,ogcNormalC0,mOgcNormalC0,row);
        const float gap = axis.w+avbdSheetMotion(AVBD_DESC,row,axis.xyz,gVert,curPos);
        float force, hessian;
        avbdOgcNormalEnvelope(gap,state.x,state.y,0.5f*dcd4.w,state.y,force,hessian);
        gradOther -= axis.xyz*(weight*force);
        HOther = avbdMat3Add(HOther,avbdMat3OuterScale(axis.xyz,axis.xyz,weight*weight*hessian));
    }
    for (uint ic = 0u; ic < vc; ++ic)
    {
#if PXG_WGSL
        const uint cref = pxgArenaU(d.vertContactRefs + (gVert * d.maxContactsPerVert + ic) * 4u);
        const uint cIdx = cref >> 2u;
        const uint cSlot = cref & 3u;
        const uint4 cv = pxgArenaLdUint4(d.ogcVerts + cIdx * 16u);
        const float4 cw = pxgArenaLdFloat4(d.ogcWeights + cIdx * 16u);
        const float4 cn0 = pxgArenaLdFloat4(d.ogcNormalC0 + cIdx * 16u);
        const float4 ct0mu = pxgArenaLdFloat4(d.ogcTan0Mu + cIdx * 16u);
        const float4 ct1r = pxgArenaLdFloat4(d.ogcTan1Radius + cIdx * 16u);
        const float4 cSlipK = pxgArenaLdFloat4(d.ogcRigidSlipStiff + cIdx * 16u);
        const float4 cDual = pxgArenaLdFloat4(d.ogcDualState + cIdx * 16u);
        const float3 pA = (cSlot == 0u) ? curPos : ((cv.x != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.x * 16u).xyz : float3(0,0,0));
        const float3 pB = (cSlot == 1u) ? curPos : ((cv.y != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.y * 16u).xyz : float3(0,0,0));
        const float3 pC = (cSlot == 2u) ? curPos : ((cv.z != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.z * 16u).xyz : float3(0,0,0));
        const float3 pD = (cSlot == 3u) ? curPos : ((cv.w != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.w * 16u).xyz : float3(0,0,0));
#else
        const uint cref = avbdDescPtr->mVertContactRefs[gVert * avbdDescPtr->mMaxContactsPerVert + ic];
        const uint cIdx = cref >> 2u;
        const uint cSlot = cref & 3u;
        const uint4 cv = avbdDescPtr->mOgcVerts[cIdx];
        const float4 cw = avbdDescPtr->mOgcWeights[cIdx];
        const float4 cn0 = avbdDescPtr->mOgcNormalC0[cIdx];
        const float4 ct0mu = avbdDescPtr->mOgcTan0Mu[cIdx];
        const float4 ct1r = avbdDescPtr->mOgcTan1Radius[cIdx];
        const float4 cSlipK = avbdDescPtr->mOgcRigidSlipStiff[cIdx];
        const float4 cDual = avbdDescPtr->mOgcDualState[cIdx];
        const float3 pA = (cSlot == 0u) ? curPos : ((cv.x != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.x].xyz : float3(0,0,0));
        const float3 pB = (cSlot == 1u) ? curPos : ((cv.y != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.y].xyz : float3(0,0,0));
        const float3 pC = (cSlot == 2u) ? curPos : ((cv.z != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.z].xyz : float3(0,0,0));
        const float3 pD = (cSlot == 3u) ? curPos : ((cv.w != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.w].xyz : float3(0,0,0));
#endif
        const float wSelf = (cSlot == 0u) ? cw.x : ((cSlot == 1u) ? cw.y : ((cSlot == 2u) ? cw.z : cw.w));
        if (abs(wSelf) < 1.0e-6f) continue;

        const float3 pMix = pA * cw.x + pB * cw.y + pC * cw.z + pD * cw.w;
        const float3 n = cn0.xyz;
        const float dist = (cSlipK.w > 0.5f) ? (dot(pMix, n) - cn0.w) : dot(pMix, n);

        if (cSlipK.w == AVBD_PRESCRIBED_ROW)
        {
            float sn, st;
            const float3 f = avbdSupportForce(cn0,ct0mu,cDual,pMix,sn,st);
            anyContactActive = anyContactActive || sn > 0.0f;
            gradOther += f*wSelf;
            const float w2 = wSelf*wSelf;
            HOther = avbdMat3Add(HOther, avbdMat3Diag(st*w2));
            HOther = avbdMat3Add(HOther, avbdMat3OuterScale(n,n,(sn-st)*w2));
            continue;
        }
        const float rC = ct1r.w;
        const float kcC = cSlipK.z;
        const float rhoC = max(cDual.y, 0.12f * kcC);
        float fN = 0.0f, hN = 0.0f;
        avbdOgcNormalEnvelope(max(dist, avbdMinGap(rC)), cDual.x, rhoC, rC, kcC, fN, hN);
        if (fN > 0.0f)
        {
            anyContactActive = true;
            gradOther -= n * (fN * wSelf);
            HOther = avbdMat3Add(HOther, avbdMat3OuterScale(n, n, hN * wSelf * wSelf));
            const float muC = ct0mu.w;
            if (muC > 0.0f)
            {
                const float3 t0 = ct0mu.xyz;
                const float3 t1 = ct1r.xyz;
                const float fMax = muC * fN;
                const float kTan = min(hN * 0.35f, fMax / max(1.0e-4f, 0.07f * rC));
                const float2 lT = avbdProjectCoulomb(float2(cDual.z, cDual.w), fMax);
                gradOther += (t0 * lT.x + t1 * lT.y) * wSelf;
                HOther = avbdMat3Add(HOther, avbdMat3OuterScale(t0, t0, kTan * wSelf * wSelf));
                HOther = avbdMat3Add(HOther, avbdMat3OuterScale(t1, t1, kTan * wSelf * wSelf));
            }
        }
    }

    grad += gradOther;
    H = avbdMat3Add(H, HOther);

    if (residualOnly)
    {
        // Project only the unavailable inward component at a binding contact.
        float3 normal = float3(0.0f);
        float inward = 0.0f;
        const float3 p = abs(curPos);
        const float guard = 8.0f * 1.1920929e-7f * (1.0f + max(p.x, max(p.y, p.z)));
        uint first;
        const uint last = avbdSupportRange(AVBD_DESC,gVert,first);
        for (uint j=first; j<last; ++j)
        {
            const uint i = AVBD_U(AVBD_DESC,vertContactRefs,mVertContactRefs,j) >> 2u;
            const float kind = AVBD_F4(AVBD_DESC,ogcRigidSlipStiff,mOgcRigidSlipStiff,i).w;
            if (kind == 0.0f) break;
            if (kind != AVBD_PRESCRIBED_ROW) continue;
            const float4 plane = AVBD_F4(AVBD_DESC,ogcNormalC0,mOgcNormalC0,i);
            const float load = dot(plane.xyz,grad);
            if (dot(plane.xyz,curPos) - plane.w <= guard && load > inward)
            {
                normal = plane.xyz;
                inward = load;
            }
        }
        for (uint o = 0u; o < obsLim; ++o)
        {
#if PXG_WGSL
            const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
#else
            const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
#endif
            float hard, triHard, radius, sag;
            avbdEvalObsClearances(obs, restOff, ogcR, hChar, hard, triHard, radius, sag);
            float3 n;
            const float gap = avbdEvalAnalyticSdf(obs, curPos, n) - hard;
            const float load = dot(n, grad);
            if (gap <= guard && load > inward) { normal = n; inward = load; }
        }
#if PXG_WGSL
        pxgArenaStFloat4(d.basisScratch + 32u*gVert, float4(grad-normal*inward, 0.0f));
        pxgArenaStFloat4(d.basisScratch + 32u*gVert + 16u, float4(normal, 0.0f));
#else
        avbdDescPtr->mBasisScratch[2u*gVert] = float4(grad-normal*inward, 0.0f);
        avbdDescPtr->mBasisScratch[2u*gVert+1u] = float4(normal, 0.0f);
#endif
        return;
    }

    // Solve 3x3 linear system for Newton step
    float3 step = float3(0.0f, 0.0f, 0.0f);
    const bool solved = avbdSolveSym3(H,-grad,sheet,step);
    if (sheet && !solved)
    {
#if PXG_WGSL
        // Compilation has finished. Every failing lane in this dispatch sets the same bit.
        const uint errors = d.ogcCounts + 4u;
        pxgArenaSetU(errors,pxgArenaU(errors) | 32u);
#else
        InterlockedOr(avbdDescPtr->mOgcCounts[1],32u);
#endif
        return;
    }
    if (!sheet && (!solved || dot(grad,step)>=0.0f))
    {
        const float diagAvg = max(1.0f, (H.c0.x + H.c1.y + H.c2.z) * (1.0f / 3.0f));
        step = -grad / diagAvg;
    }

    if (sheet)
    {
        // One nodal Newton update in the same certified domain as the
        // predictor and prolongation. The VT/EE line search is multi-cloth.
        const float3 p = avbdProjectSupports(AVBD_DESC,gVert,curPos+step,invM,false);
        const float3 accepted = avbdProjectFeaturePlanes(AVBD_DESC,gVert,startPos,p,curPos);
#if PXG_WGSL
        pxgArenaStFloat4(m.posPtr+(gVert-m.vertBase)*16u,float4(accepted,invM));
#else
        m.mPositionInvMassPtr[gVert-m.mVertBase] = float4(accepted,invM);
#endif
        return;
    }
    const float g1q = dot(grad, step);

    // Backtracking line search (with Guarded Colored SOR for interior membrane wave speed) + dual-ball OGC truncation + obstacle/triangle clearance + exact Corotated energy descent + non-inversion
    float3 bestCand = curPos;
    const float bRad = max(dcd4.w, 0.0f);
    const bool allowSor = !anyContactActive;
    const uint maxTrials = allowSor ? 6u : 5u;

    for (uint trial = 0u; trial < maxTrials; ++trial)
    {
        const float alpha = allowSor
            ? ((trial == 0u) ? 1.75f : ((trial == 1u) ? 1.0f : ((trial == 2u) ? 0.5f : ((trial == 3u) ? 0.25f : ((trial == 4u) ? 0.125f : 0.03125f)))))
            : ((trial == 0u) ? 1.0f : ((trial == 1u) ? 0.5f : ((trial == 2u) ? 0.25f : ((trial == 3u) ? 0.125f : 0.03125f))));
        bool ballClamped = false;
        const float3 trialPos = avbdProjectSupports(AVBD_DESC,gVert,curPos + step*alpha,invM,false);
        float3 cand = avbdClampDualOgcBalls(trialPos, dcd4.xyz, bRad, startPos, maxEpochDisp, ballClamped);
        bool hardPushed = false;

        // Sphere incident-triangle closest-point push first, then re-clamp to OGC conservative dual balls
        for (uint o = 0u; o < obsLim; ++o)
        {
#if PXG_WGSL
            const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
#else
            const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
#endif
            if (asuint(obs.mPosType.w) == 1u)
            {
                float rHardObs = 0.0f, rTriHardObs = 0.0f, rObsVal = 0.0f, sagObs = 0.0f;
                avbdEvalObsClearances(obs, restOff, ogcR, hChar, rHardObs, rTriHardObs, rObsVal, sagObs);
                const float3 sc = obs.mPosType.xyz;
                const float minSurfR = obs.mGeomFriction.x + rTriHardObs;
                if (length(cand - sc) < minSurfR + 2.0f * hChar)
                {
                    const float maxPushCap = min(0.55f * ogcR + 0.5f * sagObs, 0.25f * bRad);
                    float maxTriPush = 0.0f;
                    float3 bestPushDir = float3(0.0f, 1.0f, 0.0f);
                    for (uint it = triBeg; it < triEnd; ++it)
                    {
#if PXG_WGSL
                        const uint ref = pxgArenaU(d.vertTriRefs + it * 4u);
                        const uint gTri = ref >> 2u;
                        const uint corner = ref & 3u;
                        const uint4 tv = pxgArenaLdUint4(d.triVerts + gTri * 16u);
                        const float3 xa = (corner == 0u) ? cand : pxgArenaLdFloat4(m.posPtr + (tv.x - m.vertBase) * 16u).xyz;
                        const float3 xb = (corner == 1u) ? cand : pxgArenaLdFloat4(m.posPtr + (tv.y - m.vertBase) * 16u).xyz;
                        const float3 xc = (corner == 2u) ? cand : pxgArenaLdFloat4(m.posPtr + (tv.z - m.vertBase) * 16u).xyz;
#else
                        const uint ref = avbdDescPtr->mVertTriRefs[it];
                        const uint gTri = ref >> 2u;
                        const uint corner = ref & 3u;
                        const uint4 tv = avbdDescPtr->mTriVerts[gTri];
                        const float3 xa = (corner == 0u) ? cand : m.mPositionInvMassPtr[tv.x - m.mVertBase].xyz;
                        const float3 xb = (corner == 1u) ? cand : m.mPositionInvMassPtr[tv.y - m.mVertBase].xyz;
                        const float3 xc = (corner == 2u) ? cand : m.mPositionInvMassPtr[tv.z - m.mVertBase].xyz;
#endif
                        float cw0 = 0.0f, cw1 = 0.0f, cw2 = 0.0f;
                        const float3 cp = avbdClosestPtTriangle(sc, xa, xb, xc, cw0, cw1, cw2);
                        const float wMine = (corner == 0u) ? cw0 : ((corner == 1u) ? cw1 : cw2);
                        const float3 diff = cp - sc;
                        const float cDist = length(diff);
                        if (cDist < minSurfR && wMine > 0.05f && cDist > 1.0e-6f)
                        {
                            const float push = min(maxPushCap, (minSurfR - cDist) / max(wMine, 0.35f));
                            if (push > maxTriPush)
                            {
                                maxTriPush = push;
                                bestPushDir = diff / cDist;
                            }
                        }
                    }
                    if (maxTriPush > 0.0f)
                    {
                        cand += bestPushDir * maxTriPush;
                        hardPushed = true;
                        bool tmpClamped = false;
                        cand = avbdClampDualOgcBalls(cand, dcd4.xyz, bRad, startPos, maxEpochDisp, tmpClamped);
                        ballClamped = ballClamped || tmpClamped;
                    }
                }
            }
        }

        // Hard vertex clearance from analytic obstacles
        for (uint o = 0u; o < obsLim; ++o)
        {
#if PXG_WGSL
            const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
#else
            const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
#endif
            float rHardObs = 0.0f, rTriHardObs = 0.0f, rObsVal = 0.0f, sagObs = 0.0f;
            avbdEvalObsClearances(obs, restOff, ogcR, hChar, rHardObs, rTriHardObs, rObsVal, sagObs);
            float3 n = float3(0.0f, 1.0f, 0.0f);
            const float sdf = avbdEvalAnalyticSdf(obs, cand, n);
            if (sdf < rHardObs)
            {
                cand += n * (rHardObs - sdf);
                hardPushed = true;
            }
        }
        if (hardPushed)
        {
            bool tmpClamped = false;
            cand = avbdClampDualOgcBalls(cand, dcd4.xyz, bRad, startPos, maxEpochDisp, tmpClamped);
            ballClamped = ballClamped || tmpClamped;
        }

        if (alpha > 1.0f && (hardPushed || ballClamped))
            continue;

        const float3 dVec = cand - curPos;
        const bool needCandEnergy = (alpha > 1.0f) || !(anyContactActive || hardPushed || (ballClamped && dot(grad, dVec) < 0.0f));

        // Verify incident triangle non-inversion, exact Corotated energy descent, and close cloth-cloth non-crossing
        bool triOk = true;
        float eMemCand = 0.0f;
        for (uint it = triBeg; it < triEnd; ++it)
        {
#if PXG_WGSL
            const uint ref = pxgArenaU(d.vertTriRefs + it * 4u);
            const uint gTri = ref >> 2u;
            const uint corner = ref & 3u;
            const uint4 tv = pxgArenaLdUint4(d.triVerts + gTri * 16u);
            const float4 tm = pxgArenaLdFloat4(d.triMat + gTri * 16u);
            const float restA = tm.x;
            const float3 p0o = (corner == 0u) ? curPos : pxgArenaLdFloat4(m.posPtr + (tv.x - m.vertBase) * 16u).xyz;
            const float3 p1o = (corner == 1u) ? curPos : pxgArenaLdFloat4(m.posPtr + (tv.y - m.vertBase) * 16u).xyz;
            const float3 p2o = (corner == 2u) ? curPos : pxgArenaLdFloat4(m.posPtr + (tv.z - m.vertBase) * 16u).xyz;
#else
            const uint ref = avbdDescPtr->mVertTriRefs[it];
            const uint gTri = ref >> 2u;
            const uint corner = ref & 3u;
            const uint4 tv = avbdDescPtr->mTriVerts[gTri];
            const float4 tm = avbdDescPtr->mTriMat[gTri];
            const float restA = tm.x;
            const float3 p0o = (corner == 0u) ? curPos : m.mPositionInvMassPtr[tv.x - m.mVertBase].xyz;
            const float3 p1o = (corner == 1u) ? curPos : m.mPositionInvMassPtr[tv.y - m.mVertBase].xyz;
            const float3 p2o = (corner == 2u) ? curPos : m.mPositionInvMassPtr[tv.z - m.mVertBase].xyz;
#endif
            const float3 nStart = cross(p1o - p0o, p2o - p0o);
            const float3 p0c = (corner == 0u) ? cand : p0o;
            const float3 p1c = (corner == 1u) ? cand : p1o;
            const float3 p2c = (corner == 2u) ? cand : p2o;
            const float3 nEnd = cross(p1c - p0c, p2c - p0c);
            if (!avbdNodalTrianglePathCheck(nStart, nEnd) || length(nEnd) < 0.04f * restA)
            {
                triOk = false;
                break;
            }
            if (needCandEnergy && restA > 0.0f && tm.y > 0.0f)
            {
#if PXG_WGSL
                const float4 dm = pxgArenaLdFloat4(d.triDmInv + gTri * 16u);
#else
                const float4 dm = avbdDescPtr->mTriDmInv[gTri];
#endif
                eMemCand += avbdEvalCorotatedMembraneEnergy(p0c, p1c, p2c, dm, restA, tm.y, tm.z, sheet);
            }
        }

        if (triOk && needCandEnergy)
        {
            for (uint itet = tetBeg; itet < tetEnd; ++itet)
            {
#if PXG_WGSL
                const float4 td = pxgArenaLdFloat4(d.tetherData + itet * 16u);
                const uint targetV = asuint(td.x);
                const float3 pT = pxgArenaLdFloat4(d.xColorSnap + targetV * 16u).xyz;
#else
                const float4 td = avbdDescPtr->mTetherData[itet];
                const uint targetV = asuint(td.x);
                const float3 pT = avbdDescPtr->mXColorSnap[targetV].xyz;
#endif
                const float len = length(cand - pT);
                if (len > td.y)
                {
                    const float excess = len - td.y;
                    eMemCand += 0.5f * td.z * excess * excess;
                }
            }
        }

        if (triOk && needCandEnergy)
        {
            const float r2 = dot(dVec, dVec);
            const float dEInert = dot(gradInert, dVec) + 0.5f * massTerm * r2;
            const float3 HOtherD = HOther.c0 * dVec.x + HOther.c1 * dVec.y + HOther.c2 * dVec.z;
            const float dEOther = dot(gradOther, dVec) + 0.5f * dot(dVec, HOtherD);
            const float dEMem = eMemCand - eMemCur;
            const float dETotal = dEInert + dEMem + dEOther;
            const float eTol = (alpha > 1.0f) ? 0.0f : max(1.0e-6f, 1.0e-5f * abs(g1q) * alpha + 1.0e-6f * eMemCur);
            if (dETotal > eTol)
                triOk = false;
        }

        if (triOk && !sheet)
        {
            for (uint ic = 0u; ic < vc; ++ic)
            {
#if PXG_WGSL
                const uint cref = pxgArenaU(d.vertContactRefs + (gVert * d.maxContactsPerVert + ic) * 4u);
                const uint cIdx = cref >> 2u;
                const uint cSlot = cref & 3u;
                const float4 cSlipK = pxgArenaLdFloat4(d.ogcRigidSlipStiff + cIdx * 16u);
                if (cSlipK.w > 0.5f) continue;
                const float4 cw = pxgArenaLdFloat4(d.ogcWeights + cIdx * 16u);
                const float wSelf = (cSlot == 0u) ? cw.x : ((cSlot == 1u) ? cw.y : ((cSlot == 2u) ? cw.z : cw.w));
                if (abs(wSelf) < 1.0e-5f) continue;
                const uint4 cv = pxgArenaLdUint4(d.ogcVerts + cIdx * 16u);
                const float3 cn = pxgArenaLdFloat4(d.ogcNormalC0 + cIdx * 16u).xyz;
                const float rC = pxgArenaLdFloat4(d.ogcTan1Radius + cIdx * 16u).w;
                const float3 sA = (cv.x != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.x * 16u).xyz : float3(0,0,0);
                const float3 sB = (cv.y != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.y * 16u).xyz : float3(0,0,0);
                const float3 sC = (cv.z != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.z * 16u).xyz : float3(0,0,0);
                const float3 sD = (cv.w != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.w * 16u).xyz : float3(0,0,0);
#else
                const uint cref = avbdDescPtr->mVertContactRefs[gVert * avbdDescPtr->mMaxContactsPerVert + ic];
                const uint cIdx = cref >> 2u;
                const uint cSlot = cref & 3u;
                const float4 cSlipK = avbdDescPtr->mOgcRigidSlipStiff[cIdx];
                if (cSlipK.w > 0.5f) continue;
                const float4 cw = avbdDescPtr->mOgcWeights[cIdx];
                const float wSelf = (cSlot == 0u) ? cw.x : ((cSlot == 1u) ? cw.y : ((cSlot == 2u) ? cw.z : cw.w));
                if (abs(wSelf) < 1.0e-5f) continue;
                const uint4 cv = avbdDescPtr->mOgcVerts[cIdx];
                const float3 cn = avbdDescPtr->mOgcNormalC0[cIdx].xyz;
                const float rC = avbdDescPtr->mOgcTan1Radius[cIdx].w;
                const float3 sA = (cv.x != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.x].xyz : float3(0,0,0);
                const float3 sB = (cv.y != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.y].xyz : float3(0,0,0);
                const float3 sC = (cv.z != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.z].xyz : float3(0,0,0);
                const float3 sD = (cv.w != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.w].xyz : float3(0,0,0);
#endif
                const float3 baseMix = sA * cw.x + sB * cw.y + sC * cw.z + sD * cw.w;
                const float3 sSelf = (cSlot == 0u) ? sA : ((cSlot == 1u) ? sB : ((cSlot == 2u) ? sC : sD));
                const float dSnap = dot(baseMix, cn);
                const float dCand = dot(baseMix + (cand - sSelf) * wSelf, cn);
                if (dSnap > 1.0e-7f && dSnap < 1.25f * rC)
                {
                    const float3 nSelf = (wSelf > 0.0f) ? cn : -cn;
                    const float maxVerifyInward = (0.38f + 0.04f / abs(wSelf)) * dSnap;
                    if (dCand < min(0.04f * rC, 0.25f * dSnap) || dot(cand - sSelf, nSelf) < -maxVerifyInward)
                    {
                        triOk = false;
                        break;
                    }
                }
            }
        }

        if (triOk)
        {
            bestCand = cand;
            break;
        }
    }

#if PXG_WGSL
    pxgArenaStFloat4(m.posPtr + (gVert - m.vertBase) * 16u, float4(bestCand, invM));
#else
    m.mPositionInvMassPtr[gVert - m.mVertBase] = float4(bestCand, invM);
#endif
}

// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothColorPrimalLaunch(uint3 tid : SV_DispatchThreadID,
    AVBD_GLOBAL_ARG avbdDescPtr, uint colorBeg, uint colorCount, uint iter)
{
    avbdClothNode(tid, avbdDescPtr, colorBeg, colorCount, false);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothResidualLaunch(uint3 tid : SV_DispatchThreadID, AVBD_GLOBAL_ARG desc, uint level)
{
    // The residual covers all colors. avbdClothNode reads the full range.
    avbdClothNode(tid, desc, 0u, 0u, true);
}

#if PXG_WGSL
#define BASIS_REC(i) pxgArenaLdUint4(d.basisData + (i)*16u)
#define BASIS_GET(i) pxgArenaLdFloat4(d.basisScratch + (i)*16u)
#define BASIS_SET(i,v) pxgArenaStFloat4(d.basisScratch + (i)*16u, v)
#define BASIS_POS(i) pxgArenaLdFloat4(d.xColorSnap + (i)*16u)
#else
#define BASIS_REC(i) desc->mBasisData[i]
#define BASIS_GET(i) desc->mBasisScratch[i]
#define BASIS_SET(i,v) desc->mBasisScratch[i] = v
#define BASIS_POS(i) desc->mXColorSnap[i]
#endif

// One support per group. Portable across subgroup widths including devices
// without shader-subgroups. The three sums share the same synchronization.
groupshared float4 avbdMassCenter[32];
groupshared float4 avbdForceSecond[32];
groupshared float3 avbdMoment[32];

[shader("compute")]
[numthreads(32, 1, 1)]
void avbd_clothRestrictLaunch(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID,
    AVBD_GLOBAL_ARG desc, uint level)
{
#if PXG_WGSL
    const AvbdDescW d = avbdLdDescW(desc);
    const uint count = d.totalVerts;
    const float dt = d.dt;
#else
    const uint count = desc->mTotalVerts;
    const float dt = desc->mDt;
#endif
    const uint i = group.x, lane = local.x;
    const uint4 header = BASIS_REC(level);
    const uint4 range = BASIS_REC(header.x+i);
    float3 pivot = float3(0.0f);
    if (range.x < range.y)
        pivot = BASIS_POS(BASIS_REC(header.y+range.x).x).xyz;
    float4 center = float4(0.0f), force = float4(0.0f);
    float3 moment = float3(0.0f);
    for (uint j = range.x + lane; j < range.y; j += 32u)
    {
        const uint4 term = BASIS_REC(header.y+j);
        const float4 x = BASIS_POS(term.x);
        if (x.w > 0.0f)
        {
            const float weight = asfloat(term.y);
            const float mass = weight/x.w;
            const float3 f = BASIS_GET(2u*term.x).xyz * weight;
            const float3 arm = x.xyz - pivot;
            center += float4(arm*mass, mass);
            force += float4(f, dot(arm,arm)*mass);
            moment += cross(arm,f);
        }
    }
    avbdMassCenter[lane] = center;
    avbdForceSecond[lane] = force;
    avbdMoment[lane] = moment;
    [unroll]
    for (uint stride = 16u; stride > 0u; stride >>= 1u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride)
        {
            avbdMassCenter[lane] += avbdMassCenter[lane+stride];
            avbdForceSecond[lane] += avbdForceSecond[lane+stride];
            avbdMoment[lane] += avbdMoment[lane+stride];
        }
    }
    if (lane == 0u)
    {
        center = avbdMassCenter[0];
        force = avbdForceSecond[0];
        const float diagonal = asfloat(range.z) + center.w/(dt*dt);
        const float3 delta = diagonal > 0.0f ? -force.xyz/diagonal : float3(0.0f);
        const float3 c = center.w > 0.0f ? center.xyz/center.w : float3(0.0f);
        const float radius2 = center.w > 0.0f ? force.w/center.w - dot(c,c) : 0.0f;
        const float3 rotation = radius2 > 0.0f && diagonal > 0.0f ?
            -(avbdMoment[0]-cross(c,force.xyz))/(diagonal*radius2) : float3(0.0f);
        const uint outBase = 2u*count + 3u*i;
        BASIS_SET(outBase, float4(delta, 0.0f));
        BASIS_SET(outBase+1u, float4(pivot+c, 0.0f));
        BASIS_SET(outBase+2u, float4(rotation, 0.0f));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothProlongLaunch(uint3 tid : SV_DispatchThreadID, AVBD_GLOBAL_ARG desc, uint level)
{
    const uint v = tid.x;
#if PXG_WGSL
    const AvbdDescW d = avbdLdDescW(desc);
    const uint count = d.totalVerts;
    if (v >= count) return;
    const AvbdClothMetaW m = avbdLdMetaW(d.clothMetas, 0u);
    const float3 start = pxgArenaLdFloat4(d.xStart + 16u*v).xyz;
    const float rest = m.restOffset, radius = m.ogcRadius, edge = m.charEdgeLen;
    const uint obsLim = min(d.nbObstacles, d.maxObsPerVert);
#else
    const uint count = desc->mTotalVerts;
    if (v >= count) return;
    const PxgAvbdClothMeta m = desc->mClothMetas[0];
    const float3 start = desc->mXStart[v].xyz;
    const float rest = m.mRestOffset, radius = m.mOgcRadius, edge = m.mCharEdgeLen;
    const uint obsLim = min(desc->mNbObstacles, desc->mMaxObsPerVert);
#endif
    const float4 x = BASIS_POS(v);
    if (x.w <= 0.0f) return;
    const uint base = BASIS_REC(level).z + 2u*v;
    const uint4 ids = BASIS_REC(base);
    const float4 weights = asfloat(BASIS_REC(base+1u));
    float3 delta = float3(0.0f);
    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        const uint src = 2u*count + 3u*ids[k];
        delta += weights[k]*(BASIS_GET(src).xyz + cross(BASIS_GET(src+2u).xyz, x.xyz-BASIS_GET(src+1u).xyz));
    }
    const float3 normal = BASIS_GET(2u*v+1u).xyz;
    delta -= normal*dot(normal,delta);
#if PXG_WGSL
    float3 cand = avbdProjectSupports(d,v,x.xyz + delta,x.w,false);
#else
    float3 cand = avbdProjectSupports(desc,v,x.xyz + delta,x.w,false);
#endif
    for (uint o = 0u; o < obsLim; ++o)
    {
#if PXG_WGSL
        const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
#else
        const PxgAvbdAnalyticObstacle obs = desc->mObstacles[o];
#endif
        float hard, triHard, r, sag;
        avbdEvalObsClearances(obs, rest, max(radius, 1.0e-4f), max(edge, 1.0e-4f), hard, triHard, r, sag);
        float3 n;
        const float sdf = avbdEvalAnalyticSdf(obs, cand, n);
        if (sdf < hard) cand += n*(hard-sdf);
    }
#if PXG_WGSL
    cand = avbdProjectFeaturePlanes(d,v,start,cand,x.xyz);
#else
    cand = avbdProjectFeaturePlanes(desc,v,start,cand,x.xyz);
#endif
#if PXG_WGSL
    pxgArenaStFloat4(m.posPtr + 16u*v, float4(cand, x.w));
    pxgArenaStFloat4(d.xColorSnap + 16u*v, float4(cand, x.w));
#else
    m.mPositionInvMassPtr[v] = float4(cand, x.w);
    desc->mXColorSnap[v] = float4(cand, x.w);
#endif
}

#undef BASIS_POS
#undef BASIS_REC
#undef BASIS_GET
#undef BASIS_SET
#undef AVBD_GLOBAL_ARG

// Kernel 9: avbd_clothOgcDualUpdateLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothOgcDualUpdateLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint prePrepDescd,
    uint solverCoreDescd,
    uint sharedDescd,
    uint artiCoreDescd,
    uint rigidDeltaVd,
    uint iter
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    PxgPrePrepDesc* prePrepDescd,
    PxgSolverCoreDesc* solverCoreDescd,
    PxgSolverSharedDescBase* sharedDescd,
    PxgArticulationCoreDesc* artiCoreDescd,
    float4* rigidDeltaVd,
    uint iter
#endif
)
{
    const uint stride = max(256u, pxgGridDimX() * 256u);
#if PXG_WGSL
    const AvbdDescW d = avbdLdDescW(avbdDescPtr);
    const uint totalV = d.totalVerts;
    const uint nbObs = min(d.nbObstacles, d.maxObsPerVert);
    const float dtSafe = d.dt;
    const float penBeta = d.penBeta;
    const uint ogcCnt = min(pxgArenaU(d.ogcCounts + 0u), d.maxOgcContacts);
#else
    const uint totalV = avbdDescPtr->mTotalVerts;
    const uint nbObs = min(avbdDescPtr->mNbObstacles, avbdDescPtr->mMaxObsPerVert);
    const float dtSafe = avbdDescPtr->mDt;
    const float penBeta = avbdDescPtr->mPenBeta;
    const uint ogcCnt = min(avbdDescPtr->mOgcCounts[0], avbdDescPtr->mMaxOgcContacts);
#endif
    const float invDt2 = 1.0f / (dtSafe * dtSafe);

    // A. Update per-vertex analytic obstacle dual state
    for (uint gVert = dispatchThreadId.x; gVert < totalV; gVert += stride)
    {
#if PXG_WGSL
        const uint slot = avbdFindClothSlotW(d, gVert);
        const AvbdClothMetaW m = avbdLdMetaW(d.clothMetas, slot);
        const float4 cur4 = pxgArenaLdFloat4(m.posPtr + (gVert - m.vertBase) * 16u);
        const float3 startPos = pxgArenaLdFloat4(d.xStart + gVert * 16u).xyz;
        const float clothFric = m.dynamicFriction;
        const float restOff = m.restOffset;
        const float ogcR = max(m.ogcRadius, 1.0e-4f);
        const float hChar = max(m.charEdgeLen, 1.0e-4f);
        const float arealStiff = m.arealStiff;
#else
        const uint slot = avbdFindClothSlot(avbdDescPtr, gVert);
        const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
        const float4 cur4 = m.mPositionInvMassPtr[gVert - m.mVertBase];
        const float3 startPos = avbdDescPtr->mXStart[gVert].xyz;
        const float clothFric = m.mDynamicFriction;
        const float restOff = m.mRestOffset;
        const float ogcR = max(m.mOgcRadius, 1.0e-4f);
        const float hChar = max(m.mCharEdgeLen, 1.0e-4f);
        const float arealStiff = m.mArealStiff;
#endif
        if (cur4.w <= 0.0f) continue;

        const float massTerm = invDt2 / cur4.w;
        float vPenInit = 0.0f, vKc = 0.0f, vPenMax = 0.0f;
        avbdEvalObsPenaltyFromInert(massTerm, arealStiff, vPenInit, vKc, vPenMax);

        for (uint o = 0u; o < nbObs; ++o)
        {
#if PXG_WGSL
            const PxgAvbdAnalyticObstacle obs = avbdLdObsW(d.obstacles, o);
            const uint dualAddr = d.obstacleDualState + (gVert * d.maxObsPerVert + o) * 16u;
            const float4 prevD = pxgArenaLdFloat4(dualAddr);
#else
            const PxgAvbdAnalyticObstacle obs = avbdDescPtr->mObstacles[o];
            const float4 prevD = avbdDescPtr->mObstacleDualState[gVert * avbdDescPtr->mMaxObsPerVert + o];
#endif
            float3 n = float3(0.0f, 1.0f, 0.0f);
            const float sdf = avbdEvalAnalyticSdf(obs, cur4.xyz, n);
            float rHardObs = 0.0f, rTriHardObs = 0.0f, rObs = 0.0f, sagObs = 0.0f;
            avbdEvalObsClearances(obs, restOff, ogcR, hChar, rHardObs, rTriHardObs, rObs, sagObs);
            const float rho = max(prevD.y, vPenInit);
            float fN = 0.0f, hN = 0.0f;
            avbdOgcNormalEnvelope(max(sdf, avbdMinGap(rObs)), prevD.x, rho, rObs, vKc, fN, hN);
            const float nextLamN = -fN;
            const float nextRho = (fN > 0.0f || sdf < rObs) ? min(vPenMax, rho * penBeta) : 0.0f;
            float2 nextTan = float2(0.0f, 0.0f);
            if (fN > 0.0f)
            {
                const float mu = max(clothFric, obs.mGeomFriction.w);
                if (mu > 0.0f)
                {
                    float3 nStart = float3(0.0f, 1.0f, 0.0f);
                    avbdEvalAnalyticSdf(obs, startPos, nStart);
                    float3 t0 = float3(0.0f, 0.0f, 0.0f), t1 = float3(0.0f, 0.0f, 0.0f);
                    avbdObsTangentBasis(nStart, n, t0, t1);
                    const float3 relDisp = (cur4.xyz - startPos) - avbdEvalObsSurfaceVel(obs, cur4.xyz) * dtSafe;
                    const float2 slip = float2(dot(relDisp, t0), dot(relDisp, t1));
                    const float rhoT = 24.0f * massTerm;
                    nextTan = avbdProjectCoulomb(float2(prevD.z, prevD.w) + slip * rhoT, mu * fN);
                }
            }
#if PXG_WGSL
            pxgArenaStFloat4(dualAddr, float4(nextLamN, nextRho, nextTan.x, nextTan.y));
#else
            avbdDescPtr->mObstacleDualState[gVert * avbdDescPtr->mMaxObsPerVert + o] = float4(nextLamN, nextRho, nextTan.x, nextTan.y);
#endif
        }
    }

    // B. Update shared cloth-cloth / NP rigid OGC dual state
    const uint sharedStart = AVBD_SCALAR(AVBD_DESC,sheetRadius,mSheetRadius)>0.0f ?
        AVBD_U(AVBD_DESC,ogcCounts,mOgcCounts,3u) : ogcCnt;
    for (uint cIdx = dispatchThreadId.x; cIdx < ogcCnt; cIdx += stride)
    {
        if (cIdx>=sharedStart)
        {
            avbdSheetUpdate(AVBD_DESC,cIdx,true,iter!=3u);
            continue;
        }
#if PXG_WGSL
        const uint4 cv = pxgArenaLdUint4(d.ogcVerts + cIdx * 16u);
        const float4 cw = pxgArenaLdFloat4(d.ogcWeights + cIdx * 16u);
        const float4 cn0 = pxgArenaLdFloat4(d.ogcNormalC0 + cIdx * 16u);
        const float4 ct0mu = pxgArenaLdFloat4(d.ogcTan0Mu + cIdx * 16u);
        const float4 ct1r = pxgArenaLdFloat4(d.ogcTan1Radius + cIdx * 16u);
        const float4 cSlipK = pxgArenaLdFloat4(d.ogcRigidSlipStiff + cIdx * 16u);
        const float4 prevD = pxgArenaLdFloat4(d.ogcDualState + cIdx * 16u);

        float3 pA = float3(0,0,0), pB = float3(0,0,0), pC = float3(0,0,0), pD = float3(0,0,0);
        if (cv.x != AVBD_MAX_UINT) { const uint sA = avbdFindClothSlotW(d, cv.x); const AvbdClothMetaW mA = avbdLdMetaW(d.clothMetas, sA); pA = pxgArenaLdFloat4(mA.posPtr + (cv.x - mA.vertBase) * 16u).xyz; }
        if (cv.y != AVBD_MAX_UINT) { const uint sB = avbdFindClothSlotW(d, cv.y); const AvbdClothMetaW mB = avbdLdMetaW(d.clothMetas, sB); pB = pxgArenaLdFloat4(mB.posPtr + (cv.y - mB.vertBase) * 16u).xyz; }
        if (cv.z != AVBD_MAX_UINT) { const uint sC = avbdFindClothSlotW(d, cv.z); const AvbdClothMetaW mC = avbdLdMetaW(d.clothMetas, sC); pC = pxgArenaLdFloat4(mC.posPtr + (cv.z - mC.vertBase) * 16u).xyz; }
        if (cv.w != AVBD_MAX_UINT) { const uint sD = avbdFindClothSlotW(d, cv.w); const AvbdClothMetaW mD = avbdLdMetaW(d.clothMetas, sD); pD = pxgArenaLdFloat4(mD.posPtr + (cv.w - mD.vertBase) * 16u).xyz; }
#else
        const uint4 cv = avbdDescPtr->mOgcVerts[cIdx];
        const float4 cw = avbdDescPtr->mOgcWeights[cIdx];
        const float4 cn0 = avbdDescPtr->mOgcNormalC0[cIdx];
        const float4 ct0mu = avbdDescPtr->mOgcTan0Mu[cIdx];
        const float4 ct1r = avbdDescPtr->mOgcTan1Radius[cIdx];
        const float4 cSlipK = avbdDescPtr->mOgcRigidSlipStiff[cIdx];
        const float4 prevD = avbdDescPtr->mOgcDualState[cIdx];

        float3 pA = float3(0,0,0), pB = float3(0,0,0), pC = float3(0,0,0), pD = float3(0,0,0);
        if (cv.x != AVBD_MAX_UINT) { const uint sA = avbdFindClothSlot(avbdDescPtr, cv.x); const PxgAvbdClothMeta mA = avbdDescPtr->mClothMetas[sA]; pA = mA.mPositionInvMassPtr[cv.x - mA.mVertBase].xyz; }
        if (cv.y != AVBD_MAX_UINT) { const uint sB = avbdFindClothSlot(avbdDescPtr, cv.y); const PxgAvbdClothMeta mB = avbdDescPtr->mClothMetas[sB]; pB = mB.mPositionInvMassPtr[cv.y - mB.mVertBase].xyz; }
        if (cv.z != AVBD_MAX_UINT) { const uint sC = avbdFindClothSlot(avbdDescPtr, cv.z); const PxgAvbdClothMeta mC = avbdDescPtr->mClothMetas[sC]; pC = mC.mPositionInvMassPtr[cv.z - mC.mVertBase].xyz; }
        if (cv.w != AVBD_MAX_UINT) { const uint sD = avbdFindClothSlot(avbdDescPtr, cv.w); const PxgAvbdClothMeta mD = avbdDescPtr->mClothMetas[sD]; pD = mD.mPositionInvMassPtr[cv.w - mD.mVertBase].xyz; }
#endif
        const float3 pMix = pA * cw.x + pB * cw.y + pC * cw.z + pD * cw.w;
        const float3 n = cn0.xyz;
        const float dist = (cSlipK.w > 0.5f) ? (dot(pMix, n) - cn0.w) : dot(pMix, n);
        if (cSlipK.w == AVBD_PRESCRIBED_ROW)
        {
            float sn, st;
            const float3 f = avbdSupportForce(cn0,ct0mu,prevD,pMix,sn,st);
#if PXG_WGSL
            pxgArenaStFloat4(d.ogcDualState + cIdx * 16u, float4(f,prevD.w));
#else
            avbdDescPtr->mOgcDualState[cIdx] = float4(f,prevD.w);
#endif
            continue;
        }
        const float cKc = cSlipK.z;
        const float cPenInit = 0.12f * cKc;
        const float cPenMax = 150.0f * cKc;
        const float rho = max(prevD.y, cPenInit);
        float fN = 0.0f, hN = 0.0f;
        avbdOgcNormalEnvelope(max(dist, avbdMinGap(ct1r.w)), prevD.x, rho, ct1r.w, cKc, fN, hN);
        const float nextLamN = -fN;
        float nextRho = (fN > 0.0f || dist < ct1r.w) ? min(cPenMax, rho * penBeta) : rho;
        const float2 nextTan = avbdProjectCoulomb(float2(prevD.z, prevD.w), ct0mu.w * fN);
#if PXG_WGSL
        pxgArenaStFloat4(d.ogcDualState + cIdx * 16u, float4(nextLamN, nextRho, nextTan.x, nextTan.y));
#else
        avbdDescPtr->mOgcDualState[cIdx] = float4(nextLamN, nextRho, nextTan.x, nextTan.y);
#endif
    }
}

#undef AVBD_SCALAR
#undef AVBD_STORE
#undef AVBD_STORE_U4
#undef AVBD_TABLE
#undef AVBD_DESC
#undef AVBD_F4
#undef AVBD_U4
#undef AVBD_U

// ---------------------------------------------------------------------------
// Kernel 10: avbd_clothBdfFinalizeLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothBdfFinalizeLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint avbdDescPtr,
    uint femClothsd,
    float dtSafe
#else
    PxgAvbdGlobalDesc* avbdDescPtr,
    PxgFEMCloth* femClothsd,
    float dtSafe
#endif
)
{
#if PXG_WGSL
    avbdCacheContactInput(dispatchThreadId.x,avbdDescPtr,0u);
#endif
    const uint gVert = dispatchThreadId.x;
#if PXG_WGSL
    const AvbdDescW d = avbdContactDesc;
    if (gVert >= d.totalVerts) return;
    AvbdClothMetaW m = avbdContactChart;
    if (d.nbActiveCloths>1u) m = avbdLdMetaW(d.clothMetas,avbdFindClothSlotW(d,gVert));
    const uint lv = gVert - m.vertBase;
    const float4 cur4 = pxgArenaLdFloat4(m.posPtr + lv * 16u);
    const float4 start4 = pxgArenaLdFloat4(d.xStart + gVert * 16u);
    const float4 hat4 = pxgArenaLdFloat4(d.xHat + gVert * 16u);
    if (pxgArenaU(d.ogcCounts+4u)!=0u)
    {
        pxgArenaStFloat4(m.posPtr+16u*lv,start4);
        return;
    }
    const float dampScale = 1.0f / (1.0f + max(0.0f, m.linearDamping) * dtSafe);
    float3 vel = ((cur4.xyz - start4.xyz) / dtSafe) * dampScale;
    const float vMag = length(vel);
    if (m.maxVel < 1.0e20f && vMag > m.maxVel && vMag > 1.0e-8f)
        vel *= (m.maxVel / vMag);
    pxgArenaStFloat4(m.velPtr + lv * 16u, float4(vel, cur4.w));
    pxgArenaStFloat4(m.accumPtr + lv * 16u, float4(cur4.xyz - start4.xyz, cur4.w));
    const float3 gravTravel = d.gravity * (dtSafe * dtSafe);
    const float gSq = dot(gravTravel, gravTravel);
    const float suppFrac = (cur4.w > 0.0f && gSq > 1.0e-20f) ? clamp(dot(hat4.xyz - cur4.xyz, gravTravel) / gSq, 0.0f, 1.0f) : 0.0f;
    pxgArenaStFloat4(d.xStart + gVert * 16u, float4(cur4.xyz, suppFrac));
    const float wakeDispEps = max(1.0e-6f, 2.0e-4f * max(m.charEdgeLen, 1.0e-4f) * (dtSafe * 60.0f));
    if (cur4.w > 0.0f && length(cur4.xyz - start4.xyz) > wakeDispEps)
        pxgArenaAtomicOr(femClothsd + m.remapIndex * 400u + 380u, 1u);
#else
    if (gVert >= avbdDescPtr->mTotalVerts) return;
    const uint slot = avbdFindClothSlot(avbdDescPtr, gVert);
    const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[slot];
    const uint lv = gVert - m.mVertBase;
    const float4 cur4 = m.mPositionInvMassPtr[lv];
    const float4 start4 = avbdDescPtr->mXStart[gVert];
    const float4 hat4 = avbdDescPtr->mXHat[gVert];
    if (avbdDescPtr->mOgcCounts[1]!=0u)
    {
        m.mPositionInvMassPtr[lv] = start4;
        return;
    }
    const float dampScale = 1.0f / (1.0f + max(0.0f, m.mLinearDamping) * dtSafe);
    float3 vel = ((cur4.xyz - start4.xyz) / dtSafe) * dampScale;
    const float vMag = length(vel);
    if (m.mMaxLinearVelocity < 1.0e20f && vMag > m.mMaxLinearVelocity && vMag > 1.0e-8f)
        vel *= (m.mMaxLinearVelocity / vMag);
    m.mVelocityInvMassPtr[lv] = float4(vel, cur4.w);
    m.mAccumulatedDeltaPosPtr[lv] = float4(cur4.xyz - start4.xyz, cur4.w);
    const float3 gravTravel = float3(avbdDescPtr->mGravityX, avbdDescPtr->mGravityY, avbdDescPtr->mGravityZ) * (dtSafe * dtSafe);
    const float gSq = dot(gravTravel, gravTravel);
    const float suppFrac = (cur4.w > 0.0f && gSq > 1.0e-20f) ? clamp(dot(hat4.xyz - cur4.xyz, gravTravel) / gSq, 0.0f, 1.0f) : 0.0f;
    avbdDescPtr->mXStart[gVert] = float4(cur4.xyz, suppFrac);
    const float wakeDispEps = max(1.0e-6f, 2.0e-4f * max(m.mCharEdgeLen, 1.0e-4f) * (dtSafe * 60.0f));
    if (cur4.w > 0.0f && length(cur4.xyz - start4.xyz) > wakeDispEps)
        InterlockedOr(femClothsd[m.mGpuRemapIndex].mIsActive, 1u);
#endif
}

// ---------------------------------------------------------------------------
// Native XPBD (TGS/PGS) Lightweight GPU OGC Self/Inter-Cloth Collision Kernels
//
// Design:
//   * Uses PhysX native PxgFEMCloth buffers directly (mPosition_InvMass,
//     mVelocity_InvMass, mAccumulatedDeltaPos, mDeltaPos, mRestPosition,
//     mPrevPositionInContactOffset, mPrevPositionInRestOffset, mDynamicFrictions,
//     mTriangleVertexIndices) without building AVBD CSR/tether/coloring state.
//   * Compile-time dual-target parity across SPIR-V (#if !PXG_WGSL) and WGSL
//     arena (#if PXG_WGSL). No divergent barriers, no raw float atomics.
// ---------------------------------------------------------------------------

#if PXG_WGSL
struct OgcFemClothW
{
    uint mVelocity_InvMass;
    uint mPosition_InvMass;
    uint mRestPosition;
    uint mPrevPositionInContactOffset;
    uint mPrevPositionInRestOffset;
    uint mDynamicFrictions;
    uint mTriangleVertexIndices;
    uint mDeltaPos;
    uint mAccumulatedDeltaPos;
    float mSelfCollisionFilterDistance;
    uint mNbVerts;
    uint mElementIndex;
    float mRestDistance;
    float mOriginalContactOffset;
};

OgcFemClothW ogcLdFemClothW(uint baseAddr)
{
    OgcFemClothW r;
    r.mVelocity_InvMass = pxgArenaU(baseAddr + 8u);
    r.mPosition_InvMass = pxgArenaU(baseAddr + 16u);
    r.mRestPosition = pxgArenaU(baseAddr + 24u);
    r.mPrevPositionInContactOffset = pxgArenaU(baseAddr + 32u);
    r.mPrevPositionInRestOffset = pxgArenaU(baseAddr + 40u);
    r.mDynamicFrictions = pxgArenaU(baseAddr + 48u);
    r.mTriangleVertexIndices = pxgArenaU(baseAddr + 72u);
    r.mDeltaPos = pxgArenaU(baseAddr + 248u);
    r.mAccumulatedDeltaPos = pxgArenaU(baseAddr + 256u);
    r.mSelfCollisionFilterDistance = pxgArenaF(baseAddr + 312u);
    r.mNbVerts = pxgArenaU(baseAddr + 316u);
    r.mElementIndex = pxgArenaU(baseAddr + 368u);
    r.mRestDistance = pxgArenaF(baseAddr + 384u);
    r.mOriginalContactOffset = pxgArenaF(baseAddr + 388u);
    return r;
}

struct OgcFemClothCompileW
{
    uint mVelocity_InvMass;
    uint mPosition_InvMass;
    uint mRestPosition;
    uint mPrevPositionInContactOffset;
    uint mTriangleVertexIndices;
    float mSelfCollisionFilterDistance;
};

OgcFemClothCompileW ogcLdFemClothCompileW(uint baseAddr)
{
    OgcFemClothCompileW r;
    r.mVelocity_InvMass = pxgArenaU(baseAddr + 8u);
    r.mPosition_InvMass = pxgArenaU(baseAddr + 16u);
    r.mPrevPositionInContactOffset = pxgArenaU(baseAddr + 32u);
    r.mRestPosition = pxgArenaU(baseAddr + 24u);
    r.mTriangleVertexIndices = pxgArenaU(baseAddr + 72u);
    r.mSelfCollisionFilterDistance = pxgArenaF(baseAddr + 312u);
    return r;
}

struct OgcFemClothCheckW
{
    uint mVelocity_InvMass;
    uint mPosition_InvMass;
    uint mPrevPositionInContactOffset;
    uint mNbVerts;
};

OgcFemClothCheckW ogcLdFemClothCheckW(uint baseAddr)
{
    OgcFemClothCheckW r;
    r.mVelocity_InvMass = pxgArenaU(baseAddr + 8u);
    r.mPosition_InvMass = pxgArenaU(baseAddr + 16u);
    r.mPrevPositionInContactOffset = pxgArenaU(baseAddr + 32u);
    r.mNbVerts = pxgArenaU(baseAddr + 316u);
    return r;
}

struct OgcFemClothTriW
{
    uint mTriangleVertexIndices;
    uint mNbTriangles;
};

OgcFemClothTriW ogcLdFemClothTriW(uint baseAddr)
{
    OgcFemClothTriW r;
    r.mTriangleVertexIndices = pxgArenaU(baseAddr + 72u);
    r.mNbTriangles = pxgArenaU(baseAddr + 320u);
    return r;
}

struct OgcFemClothSolveW
{
    uint mPosition_InvMass;
    uint mPrevPositionInContactOffset;
    uint mDynamicFrictions;
    uint mDeltaPos;
};

OgcFemClothSolveW pxgOgcLdFEMClothWgsl(uint baseAddr)
{
    OgcFemClothSolveW r;
    r.mPosition_InvMass = pxgArenaU(baseAddr + 16u);
    r.mPrevPositionInContactOffset = pxgArenaU(baseAddr + 32u);
    r.mDynamicFrictions = pxgArenaU(baseAddr + 48u);
    r.mDeltaPos = pxgArenaU(baseAddr + 248u);
    return r;
}

uint pxgOgcLdFEMClothDeltaWgsl(uint baseAddr)
{
    return pxgArenaU(baseAddr + 248u);
}

void ogcAtomicMinFloatBitsW(uint byteAddr, float val)
{
    pxgArenaAtomicMinU(byteAddr, asuint(max(0.0f, val)));
}
#else
void ogcAtomicMinFloatBits(uint* addr, float val)
{
    const float clamped = max(0.0f, val);
    const uint newBits = asuint(clamped);
    uint dummy = 0u;
    InterlockedMin(*addr, newBits, dummy);
}
#endif

static const uint PXG_OGC_DISABLE_SELF_COLLISION = 1u << 0;

// Kernel OGC-1: cloth_ogcPrepareDistancesLaunch
// mode == 0u: sets rigid-cloth narrowphase contact distance on bpStream/npStream
// mode >= 1u: computes adaptive query distances for OGC epoch and BV32 midphase
groupshared uint ogcHighSpeedByLane[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_ogcPrepareDistancesLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint femClothes,
    uint activeClothes,
    uint nbActiveCloths,
    uint ogcClothInfo,
    uint specOff,
    uint bpOut,
    uint bpElems,
    uint npOut,
    uint npElems,
    uint mode,
    uint refreshModes
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    uint nbActiveCloths,
    float4* ogcClothInfo,
    float* specOff,
    float* bpOut,
    uint bpElems,
    float* npOut,
    uint npElems,
    uint mode,
    uint* refreshModes
#endif
)
{
    // Distance-only calls dispatch one thread per cloth. Epoch setup uses one
    // striding workgroup so any fast cloth can request a full substep refresh.
    const uint stride = mode == 0u ? max(1u, nbActiveCloths) : 64u;
    bool highSpeed = false;
    for (uint c = dispatchThreadId.x; c < nbActiveCloths; c += stride)
    {
#if PXG_WGSL
        const uint clothId = pxgArenaU(activeClothes + c * 4u);
        const OgcFemClothW fc = ogcLdFemClothW(femClothes + clothId * 400u);
        const uint elemIdx = fc.mElementIndex;
        const float origOff = fc.mOriginalContactOffset;
        const float spec = (specOff != 0u) ? max(0.0f, pxgArenaF(specOff + clothId * 4u)) : 0.0f;
#else
        const uint clothId = activeClothes[c];
        const PxgFEMCloth fc = femClothes[clothId];
        const uint elemIdx = fc.mElementIndex;
        const float origOff = fc.mOriginalContactOffset;
        const float spec = (specOff != (float*)0) ? max(0.0f, specOff[clothId]) : 0.0f;
#endif

        if (mode == 0u)
        {
            const float rigidSpec = origOff + clamp(spec * 1.02f, 0.0f, 0.25f);
#if PXG_WGSL
            if (elemIdx < npElems)
                pxgArenaSetF(npOut + elemIdx * 4u, rigidSpec);
#else
            if (elemIdx < npElems)
                npOut[elemIdx] = rigidSpec;
#endif
            continue;
        }

#if PXG_WGSL
        const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
#else
        const float4 info = ogcClothInfo[clothId];
#endif
        const float rOgc = max(info.x, 1.0e-4f);
        const float hChar = max(info.y, 1.0e-4f);

        const float rContact = 2.0f * rOgc;
        const float highSpeedThresh = 8.0f * rContact;
        const bool highSpeedFrame = (mode == 1u) && (spec > highSpeedThresh);
        highSpeed = highSpeed || spec > highSpeedThresh;
        float selfQuery;
        if (mode == 1u && !highSpeedFrame)
        {
            const float baseSelf = max(2.0f * origOff, 2.35f * rContact);
            const float subEdgeCap = max(baseSelf, min(0.85f * hChar, 3.20f * rContact));
            const float rampT = clamp((spec - 1.5f * rContact) / max(3.0f * rContact, 1.0e-4f), 0.0f, 1.0f);
            selfQuery = baseSelf + (subEdgeCap - baseSelf) * rampT;
        }
        else
        {
            const float epochFrac = highSpeedFrame ? 0.50f : ((mode == 1u) ? 0.85f : (1.0f / float(max(mode, 1u))));
            const float maxDispMult = highSpeedFrame ? 3.25f : ((mode <= 1u) ? 4.50f : ((mode == 2u) ? 3.25f : 2.20f));
            const float epochDisp = clamp(spec * epochFrac, 0.0f, maxDispMult * rContact);
            selfQuery = max(max(2.0f * origOff, 2.75f * rContact), rContact + 1.25f * epochDisp);
        }
        const float selfHalf = max(origOff, 0.5f * selfQuery);

#if PXG_WGSL
        pxgArenaStFloat4(ogcClothInfo + clothId * 16u, float4(rOgc, hChar, selfQuery, spec));
        if (bpOut != 0u && elemIdx < bpElems)
            pxgArenaSetF(bpOut + elemIdx * 4u, selfHalf);
        if (npOut != 0u && elemIdx < npElems)
            pxgArenaSetF(npOut + elemIdx * 4u, selfHalf);
#else
        ogcClothInfo[clothId] = float4(rOgc, hChar, selfQuery, spec);
        if (bpOut != (float*)0 && elemIdx < bpElems)
            bpOut[elemIdx] = selfHalf;
        if (npOut != (float*)0 && elemIdx < npElems)
            npOut[elemIdx] = selfHalf;
#endif
    }

    if (mode != 0u)
    {
        ogcHighSpeedByLane[dispatchThreadId.x] = uint(highSpeed);
        GroupMemoryBarrierWithGroupSync();
        if (dispatchThreadId.x == 0u)
        {
            uint ordinary = 0u;
            for (uint lane = 0u; lane < min(64u, nbActiveCloths); ++lane)
                ordinary |= ogcHighSpeedByLane[lane];
            const uint midpoint = ordinary != 0u ? 1u : 2u;
#if PXG_WGSL
            pxgArenaSetU(refreshModes, ordinary);
            pxgArenaSetU(refreshModes + 4u, midpoint);
            pxgArenaSetU(refreshModes + 8u, 0u);
#else
            refreshModes[0] = ordinary;
            refreshModes[1] = midpoint;
            refreshModes[2] = 0u;
#endif
        }
    }
}

// Kernel OGC-1B: cloth_ogcCheckEpochLaunch
// Legacy epoch checker retained in kernel table.
groupshared uint sOgcNeedRefresh;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcCheckEpochLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
#if PXG_WGSL
    uint femClothes,
    uint activeClothes,
    uint ogcClothInfo,
    uint updateContactPairs,
    float dt
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    float4* ogcClothInfo,
    uint8_t* updateContactPairs,
    float dt
#endif
)
{
    if (groupThreadId.x == 0u)
        sOgcNeedRefresh = 0u;
    GroupMemoryBarrierWithGroupSync();

    const uint localVert = groupThreadId.x + groupId.x * blockDimX;
    bool need = false;
#if PXG_WGSL
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const OgcFemClothCheckW fc = ogcLdFemClothCheckW(femClothes + clothId * 400u);
    if (localVert < fc.mNbVerts)
    {
        const float4 prevPos = pxgArenaLdFloat4(fc.mPrevPositionInContactOffset + localVert * 16u);
        if (prevPos.w < 1.0e-4f)
        {
            need = true;
        }
        else
        {
            const float4 pos = pxgArenaLdFloat4(fc.mPosition_InvMass + localVert * 16u);
            const float3 vel = pxgArenaLdFloat4(fc.mVelocity_InvMass + localVert * 16u).xyz;
            const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
            const float rContact = 2.0f * max(info.x, 1.0e-4f);
            const float capMin = min(info.z, 5.0f * rContact);
            const float tauDisp = max(0.40f * max(capMin - rContact, 0.5f * rContact), 1.0e-4f);
            const float3 dispCur = pos.xyz - prevPos.xyz;
            const float3 dispPred = (pos.xyz + vel * dt) - prevPos.xyz;
            if (dot(dispCur, dispCur) > tauDisp * tauDisp || dot(dispPred, dispPred) > tauDisp * tauDisp)
                need = true;
        }
    }
#else
    const uint clothId = activeClothes[groupId.y];
    PxgFEMCloth* fc = &femClothes[clothId];
    if (localVert < fc->mNbVerts)
    {
        const float4 prevPos = fc->mPrevPositionInContactOffset[localVert];
        if (prevPos.w < 1.0e-4f)
        {
            need = true;
        }
        else
        {
            const float4 pos = fc->mPosition_InvMass[localVert];
            const float3 vel = fc->mVelocity_InvMass[localVert].xyz;
            const float4 info = ogcClothInfo[clothId];
            const float rContact = 2.0f * max(info.x, 1.0e-4f);
            const float capMin = min(info.z, 5.0f * rContact);
            const float tauDisp = max(0.40f * max(capMin - rContact, 0.5f * rContact), 1.0e-4f);
            const float3 dispCur = pos.xyz - prevPos.xyz;
            const float3 dispPred = (pos.xyz + vel * dt) - prevPos.xyz;
            if (dot(dispCur, dispCur) > tauDisp * tauDisp || dot(dispPred, dispPred) > tauDisp * tauDisp)
                need = true;
        }
    }
#endif
    if (need)
        sOgcNeedRefresh = 1u;
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && sOgcNeedRefresh != 0u)
    {
#if PXG_WGSL
        pxgArenaSetU(updateContactPairs, 1u);
#else
        *updateContactPairs = 1u;
#endif
    }
}

// Kernel OGC-2: cloth_ogcInitEpochLaunch
// Snapshots DCD positions before full midphase build (updateContactPairs == 1u),
// optionally writes midpoint-predicted positions (predMode == 1u) for BV32 midphase,
// and restores exact DCD positions before pair compilation (predMode == 2u).
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcInitEpochLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
#if PXG_WGSL
    uint femClothes,
    uint activeClothes,
    uint ogcVertBase,
    uint ogcClothInfo,
    uint epochBounds,
    uint ogcPairCounts,
    uint updateContactPairs,
    uint vtContactCounts,
    uint eeContactCounts,
    float predDt,
    uint predMode
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    uint* ogcVertBase,
    float4* ogcClothInfo,
    float4* epochBounds,
    uint* ogcPairCounts,
    uint8_t* updateContactPairs,
    uint* vtContactCounts,
    uint* eeContactCounts,
    float predDt,
    uint predMode
#endif
)
{
#if PXG_WGSL
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;
#else
    if (updateContactPairs[0] != 1u)
        return;
#endif
    const uint localVert = groupThreadId.x + groupId.x * blockDimX;
    if (predMode == 2u)
    {
#if PXG_WGSL
        const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
        const OgcFemClothW fc = ogcLdFemClothW(femClothes + clothId * 400u);
        if (localVert >= fc.mNbVerts)
            return;
        const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
        const float rContact = 2.0f * max(info.x, 1.0e-4f);
        if (info.w > 8.0f * rContact)
            return;
        const float4 cur = pxgArenaLdFloat4(fc.mPosition_InvMass + localVert * 16u);
        const float4 snap = pxgArenaLdFloat4(fc.mPrevPositionInContactOffset + localVert * 16u);
        // Each primitive contributed this vertex's swept ball to the epoch BV32.
        const float minPad = 0.5f * clamp(min(0.85f * info.y, 2.35f * rContact), 2.0f * rContact, info.z);
        const float slack = max(minPad - 0.5f * rContact, 1.15f * length(cur.xyz - snap.xyz));
        const uint base = pxgArenaU(ogcVertBase + clothId * 4u);
        pxgArenaStFloat4(epochBounds + (base + localVert) * 16u, float4(cur.xyz, slack));
        pxgArenaStFloat4(fc.mPosition_InvMass + localVert * 16u, float4(snap.xyz, cur.w));
#else
        const uint clothId = activeClothes[groupId.y];
        PxgFEMCloth* fc = &femClothes[clothId];
        if (localVert >= fc->mNbVerts)
            return;
        const float4 info = ogcClothInfo[clothId];
        const float rContact = 2.0f * max(info.x, 1.0e-4f);
        if (info.w > 8.0f * rContact)
            return;
        const float4 cur = fc->mPosition_InvMass[localVert];
        const float4 snap = fc->mPrevPositionInContactOffset[localVert];
        // Each primitive contributed this vertex's swept ball to the epoch BV32.
        const float minPad = 0.5f * clamp(min(0.85f * info.y, 2.35f * rContact), 2.0f * rContact, info.z);
        const float slack = max(minPad - 0.5f * rContact, 1.15f * length(cur.xyz - snap.xyz));
        epochBounds[ogcVertBase[clothId] + localVert] = float4(cur.xyz, slack);
        fc->mPosition_InvMass[localVert] = float4(snap.xyz, cur.w);
#endif
        return;
    }

    if (localVert == 0u && groupId.y == 0u)
    {
#if PXG_WGSL
        pxgArenaSetU(ogcPairCounts + 0u, 0u);
        pxgArenaSetU(ogcPairCounts + 4u, 0u);
        pxgArenaSetU(ogcPairCounts + 16u, 0u);
        pxgArenaSetU(ogcPairCounts + 20u, 0u);
        pxgArenaSetU(ogcPairCounts + 24u, 0u);
        pxgArenaSetU(ogcPairCounts + 28u, 0u);
        if (vtContactCounts != 0u) pxgArenaSetU(vtContactCounts, 0u);
        if (eeContactCounts != 0u) pxgArenaSetU(eeContactCounts, 0u);
#else
        ogcPairCounts[0] = 0u;
        ogcPairCounts[1] = 0u;
        ogcPairCounts[4] = 0u;
        ogcPairCounts[5] = 0u;
        ogcPairCounts[6] = 0u;
        ogcPairCounts[7] = 0u;
        if (vtContactCounts != (uint*)0) *vtContactCounts = 0u;
        if (eeContactCounts != (uint*)0) *eeContactCounts = 0u;
#endif
    }

#if PXG_WGSL
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const OgcFemClothW fc = ogcLdFemClothW(femClothes + clothId * 400u);
    const uint nbVerts = fc.mNbVerts;
    if (localVert >= nbVerts)
        return;

    const float4 pos = pxgArenaLdFloat4(fc.mPosition_InvMass + localVert * 16u);
    const float4 snapPos = float4(pos.x, pos.y, pos.z, 1.0f);
    pxgArenaStFloat4(fc.mPrevPositionInContactOffset + localVert * 16u, snapPos);
    pxgArenaStFloat4(fc.mPrevPositionInRestOffset + localVert * 16u, snapPos);
    if (predMode == 1u && predDt > 0.0f && pos.w > 0.0f)
    {
        const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
        const float rContact = 2.0f * max(info.x, 1.0e-4f);
        if (info.w <= 8.0f * rContact)
        {
            const float3 vel = pxgArenaLdFloat4(fc.mVelocity_InvMass + localVert * 16u).xyz;
            const float3 d = vel * predDt;
            pxgArenaStFloat4(fc.mPosition_InvMass + localVert * 16u, float4(pos.xyz + d, pos.w));
        }
    }
#else
    const uint clothId = activeClothes[groupId.y];
    PxgFEMCloth* fc = &femClothes[clothId];
    const uint nbVerts = fc->mNbVerts;
    if (localVert >= nbVerts)
        return;

    const float4 pos = fc->mPosition_InvMass[localVert];
    const float4 snapPos = float4(pos.x, pos.y, pos.z, 1.0f);
    fc->mPrevPositionInContactOffset[localVert] = snapPos;
    fc->mPrevPositionInRestOffset[localVert] = snapPos;
    if (predMode == 1u && predDt > 0.0f && pos.w > 0.0f)
    {
        const float4 info = ogcClothInfo[clothId];
        const float rContact = 2.0f * max(info.x, 1.0e-4f);
        if (info.w <= 8.0f * rContact)
        {
            const float3 vel = fc->mVelocity_InvMass[localVert].xyz;
            const float3 d = vel * predDt;
            fc->mPosition_InvMass[localVert] = float4(pos.xyz + d, pos.w);
        }
    }
#endif
}

// Kernel OGC-2R1: cloth_ogcRefitLeavesLaunch
// Parallel BV32 leaf AABB refit across all SMs over pre-collected ogcLeafList.
[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcRefitLeavesLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
#if PXG_WGSL
    uint gridDimX,
    uint femClothes,
    uint ogcLeafList,
    uint nbLeaves,
    uint ogcClothInfo,
    uint updateContactPairs,
    uint refitMode
#else
    PxgFEMCloth* femClothes,
    uint2* ogcLeafList,
    uint nbLeaves,
    float4* ogcClothInfo,
    uint8_t* updateContactPairs,
    uint refitMode
#endif
)
{
#if PXG_WGSL
    if (pxgWgUniformB(refitMode == 1u && pxgArenaLdU8(updateContactPairs) != 1u))
        return;
#else
    if (refitMode == 1u && updateContactPairs[0] != 1u)
        return;
#endif
    const uint tid = groupThreadId.x;
#if PXG_WGSL
    const uint stride = max(1u, gridDimX);
#else
    const uint stride = max(1u, pxgGridDimX());
#endif
    for (uint leafIdx = groupId.x; leafIdx < nbLeaves; leafIdx += stride)
    {
#if PXG_WGSL
        const uint2 leafDesc = pxgArenaLdUint2(ogcLeafList + leafIdx * 8u);
        const uint clothId = leafDesc.x;
        const uint leafKey = leafDesc.y;
        const uint checkFast = (refitMode == 0u) ? 1u : 0u;
        const float4 info = (checkFast != 0u) ? pxgArenaLdFloat4(ogcClothInfo + clothId * 16u) : float4(0.0f);
        const float rContact = 2.0f * max(info.x, 1.0e-4f);
        const bool doRefit = pxgWgUniformB((checkFast == 0u) || (info.w <= 8.0f * rContact));
#else
        const uint2 leafDesc = ogcLeafList[leafIdx];
        const uint clothId = leafDesc.x;
        const uint leafKey = leafDesc.y;
        const float4 info = (refitMode == 0u) ? ogcClothInfo[clothId] : float4(0.0f);
        const float rContact = 2.0f * max(info.x, 1.0e-4f);
        const bool doRefit = (refitMode != 0u) || (info.w <= 8.0f * rContact);
#endif
        if (doRefit)
        {
            const uint nodeIdx = leafKey >> 5u;
            const uint slot = leafKey & 31u;
            float3 tMin = float3(AVBD_FLT_MAX, AVBD_FLT_MAX, AVBD_FLT_MAX);
            float3 tMax = float3(-AVBD_FLT_MAX, -AVBD_FLT_MAX, -AVBD_FLT_MAX);
            float triHalfDispSq = 0.0f;
#if PXG_WGSL
            const uint clothBase = femClothes + clothId * 400u;
            const uint bv32Nodes = pxgArenaU(clothBase + 0u) + 16u;
            const uint posPtr = pxgArenaU(clothBase + 16u);
            const uint snapPtr = pxgArenaU(clothBase + 32u);
            const uint triPtr = pxgArenaU(clothBase + 72u);
            const uint nbTris = pxgArenaU(clothBase + 320u);
            const uint nodeOff = bv32Nodes + nodeIdx * 1168u;
            const uint leafData = pxgArenaU(nodeOff + 1024u + slot * 4u);
            const uint nbPrims = (leafData >> 1u) & 63u;
            const uint primStart = leafData >> 7u;
            const uint prim = primStart + tid;
            if (tid < nbPrims && prim < nbTris)
            {
                const uint4 tv = pxgArenaLdUint4(triPtr + prim * 16u);
                const float3 p0 = pxgArenaLdFloat4(posPtr + tv.x * 16u).xyz;
                const float3 p1 = pxgArenaLdFloat4(posPtr + tv.y * 16u).xyz;
                const float3 p2 = pxgArenaLdFloat4(posPtr + tv.z * 16u).xyz;
                tMin = min(p0, min(p1, p2));
                tMax = max(p0, max(p1, p2));
                if (refitMode == 0u)
                {
                    const float3 s0 = pxgArenaLdFloat4(snapPtr + tv.x * 16u).xyz;
                    const float3 s1 = pxgArenaLdFloat4(snapPtr + tv.y * 16u).xyz;
                    const float3 s2 = pxgArenaLdFloat4(snapPtr + tv.z * 16u).xyz;
                    const float3 d0 = p0 - s0;
                    const float3 d1 = p1 - s1;
                    const float3 d2 = p2 - s2;
                    triHalfDispSq = max(dot(d0, d0), max(dot(d1, d1), dot(d2, d2)));
                }
            }
#else
            const PxgFEMCloth fc = femClothes[clothId];
            PxgBV32DataPacked* bv32Nodes = (PxgBV32DataPacked*)((uint8_t*)fc.mTriMeshData + 16u);
            PxgBV32DataPacked* node = &bv32Nodes[nodeIdx];
            const uint leafData = node->mData[slot];
            const uint nbPrims = (leafData >> 1u) & 63u;
            const uint primStart = leafData >> 7u;
            const uint prim = primStart + tid;
            if (tid < nbPrims && prim < fc.mNbTriangles)
            {
                const uint4 tv = fc.mTriangleVertexIndices[prim];
                const float3 p0 = fc.mPosition_InvMass[tv.x].xyz;
                const float3 p1 = fc.mPosition_InvMass[tv.y].xyz;
                const float3 p2 = fc.mPosition_InvMass[tv.z].xyz;
                tMin = min(p0, min(p1, p2));
                tMax = max(p0, max(p1, p2));
                if (refitMode == 0u)
                {
                    const float3 s0 = fc.mPrevPositionInContactOffset[tv.x].xyz;
                    const float3 s1 = fc.mPrevPositionInContactOffset[tv.y].xyz;
                    const float3 s2 = fc.mPrevPositionInContactOffset[tv.z].xyz;
                    const float3 d0 = p0 - s0;
                    const float3 d1 = p1 - s1;
                    const float3 d2 = p2 - s2;
                    triHalfDispSq = max(dot(d0, d0), max(dot(d1, d1), dot(d2, d2)));
                }
            }
#endif
            const float lMinX = pxgWarpReductionMin(tMin.x);
            const float lMinY = pxgWarpReductionMin(tMin.y);
            const float lMinZ = pxgWarpReductionMin(tMin.z);
            const float lMaxX = pxgWarpReductionMax(tMax.x);
            const float lMaxY = pxgWarpReductionMax(tMax.y);
            const float lMaxZ = pxgWarpReductionMax(tMax.z);
            const float lDispSqMax = pxgWarpReductionMax(triHalfDispSq);
            if (tid == 0u)
            {
                float leafPad = 0.0f;
                if (refitMode == 0u)
                {
                    const float hChar = max(info.y, 1.0e-4f);
                    const float minPad = 0.5f * clamp(min(0.85f * hChar, 2.35f * rContact), 2.0f * rContact, info.z);
                    leafPad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(lDispSqMax, 0.0f)));
                }
#if PXG_WGSL
                pxgArenaStFloat4(nodeOff + slot * 16u, float4(lMinX - leafPad, lMinY - leafPad, lMinZ - leafPad, leafPad));
                pxgArenaStFloat4(nodeOff + 512u + slot * 16u, float4(lMaxX + leafPad, lMaxY + leafPad, lMaxZ + leafPad, 0.0f));
#else
                node->mMin[slot] = pxgVec4(lMinX - leafPad, lMinY - leafPad, lMinZ - leafPad, leafPad);
                node->mMax[slot] = pxgVec4(lMaxX + leafPad, lMaxY + leafPad, lMaxZ + leafPad, 0.0f);
#endif
            }
        }
    }
}

// Kernel OGC-2R2: cloth_ogcRefitInternalLaunch
// Bottom-up BV32 internal-node AABB refit (leaves already refitted by cloth_ogcRefitLeavesLaunch).
[shader("compute")]
[numthreads(512, 1, 1)]
void cloth_ogcRefitInternalLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
#if PXG_WGSL
    uint femClothes,
    uint activeClothes,
    uint ogcClothInfo,
    uint updateContactPairs,
    uint speculativeCCDContactOffset,
    uint boundArray,
    uint elemIndex,
    float nbCollisionPairUpdatesPerTimestep,
    uint refitMode
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    float4* ogcClothInfo,
    uint8_t* updateContactPairs,
    float* speculativeCCDContactOffset,
    PxBounds3Mirror* boundArray,
    uint* elemIndex,
    float nbCollisionPairUpdatesPerTimestep,
    uint refitMode
#endif
)
{
    const uint idx = groupThreadId.x & 31u;
    const uint warpIdx = groupThreadId.x >> 5u;
#if PXG_WGSL
    if (pxgWgUniformB(refitMode == 1u && pxgArenaLdU8(updateContactPairs) != 1u))
        return;

    const uint clothId = pxgArenaU(activeClothes + groupId.x * 4u);
    const float4 info = (refitMode == 0u) ? pxgArenaLdFloat4(ogcClothInfo + clothId * 16u) : float4(0.0f);
    const float rContact = 2.0f * max(info.x, 1.0e-4f);
    if (pxgWgUniformB(refitMode == 0u && info.w > 8.0f * rContact))
        return;

    const uint clothBase = femClothes + clothId * 400u;
    uint triMeshGeomPtr = pxgArenaU(clothBase + 0u);
    const uint sPackedNodeBounds = pxgArenaU(clothBase + 272u);
    const uint4 hdr = pxgArenaLdUint4(triMeshGeomPtr);
    triMeshGeomPtr += 16u;
    const uint maxDepth = pxgWgUniform(hdr.z);
    const uint nbNodes = hdr.w;
    const uint bv32PackedNodes = triMeshGeomPtr;
    const uint bv32DepthInfo = bv32PackedNodes + 1168u * nbNodes;
    const uint remapPackedNodeIndex = bv32DepthInfo + 8u * maxDepth;
#else
    if (refitMode == 1u && updateContactPairs[0] != 1u)
        return;

    const uint clothId = activeClothes[groupId.x];
    const float4 info = (refitMode == 0u) ? ogcClothInfo[clothId] : float4(0.0f);
    const float rContact = 2.0f * max(info.x, 1.0e-4f);
    if (refitMode == 0u && info.w > 8.0f * rContact)
        return;

    PxgFEMCloth* fc = &femClothes[clothId];
    uint8_t* triMeshGeomPtr = (uint8_t*)fc->mTriMeshData;
    PxBounds3Mirror* sPackedNodeBounds = fc->mPackedNodeBounds;
    const uint4 hdr = *(uint4*)triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + 16u;
    const uint maxDepth = hdr.z;
    const uint nbNodes = hdr.w;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + sizeof(PxgBV32DataPacked) * nbNodes;
    PxgBV32DataDepthInfo* bv32DepthInfo = (PxgBV32DataDepthInfo*)triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + sizeof(PxgBV32DataDepthInfo) * maxDepth;
    uint* remapPackedNodeIndex = (uint*)triMeshGeomPtr;
#endif

    for (uint i = maxDepth; i > 0u; --i)
    {
#if PXG_WGSL
        const uint dOff = bv32DepthInfo + (i - 1u) * 8u;
        const uint depthOffset = pxgArenaU(dOff + 0u);
        const uint count = pxgWgUniform(pxgArenaU(dOff + 4u));
        const uint numIter = pxgWgUniform((count + 15u) / 16u);
#else
        const PxgBV32DataDepthInfo dInfo = bv32DepthInfo[i - 1u];
        const uint depthOffset = dInfo.offset;
        const uint count = dInfo.count;
        const uint numIter = (count + 15u) / 16u;
#endif
        for (uint it = 0u; it < numIter; ++it)
        {
            const uint j = it * 16u + warpIdx;
            const bool warpHasNode = (j < count);
            float3 minV = float3(AVBD_FLT_MAX, AVBD_FLT_MAX, AVBD_FLT_MAX);
            float3 maxV = float3(-AVBD_FLT_MAX, -AVBD_FLT_MAX, -AVBD_FLT_MAX);
            uint nodeIndex = 0u;
            if (warpHasNode)
            {
#if PXG_WGSL
                nodeIndex = pxgArenaU(remapPackedNodeIndex + (j + depthOffset) * 4u);
                const uint nodeOff = bv32PackedNodes + nodeIndex * 1168u;
                const uint nbChildren = pxgArenaU(nodeOff + 1152u);
                if (idx < nbChildren)
                {
                    const uint laneData = pxgArenaU(nodeOff + 1024u + idx * 4u);
                    if ((laneData & 1u) != 0u)
                    {
                        minV = pxgArenaLdFloat4(nodeOff + idx * 16u).xyz;
                        maxV = pxgArenaLdFloat4(nodeOff + 512u + idx * 16u).xyz;
                    }
                    else
                    {
                        const uint childOffset = laneData >> 11u;
                        const uint cOff = sPackedNodeBounds + childOffset * 24u;
                        minV = float3(pxgArenaF(cOff + 0u), pxgArenaF(cOff + 4u), pxgArenaF(cOff + 8u));
                        maxV = float3(pxgArenaF(cOff + 12u), pxgArenaF(cOff + 16u), pxgArenaF(cOff + 20u));
                        pxgArenaStFloat4(nodeOff + idx * 16u, float4(minV, 0.0f));
                        pxgArenaStFloat4(nodeOff + 512u + idx * 16u, float4(maxV, 0.0f));
                    }
                }
#else
                nodeIndex = remapPackedNodeIndex[j + depthOffset];
                PxgBV32DataPacked* node = &bv32PackedNodes[nodeIndex];
                const uint nbChildren = node->mNbNodes;
                if (idx < nbChildren)
                {
                    const uint laneData = node->mData[idx];
                    if ((laneData & 1u) != 0u)
                    {
                        minV = float3(node->mMin[idx].x, node->mMin[idx].y, node->mMin[idx].z);
                        maxV = float3(node->mMax[idx].x, node->mMax[idx].y, node->mMax[idx].z);
                    }
                    else
                    {
                        const uint childOffset = laneData >> 11u;
                        const PxBounds3Mirror cb = sPackedNodeBounds[childOffset];
                        minV = float3(cb.minimum.x, cb.minimum.y, cb.minimum.z);
                        maxV = float3(cb.maximum.x, cb.maximum.y, cb.maximum.z);
                        node->mMin[idx] = pxgVec4(minV.x, minV.y, minV.z, 0.0f);
                        node->mMax[idx] = pxgVec4(maxV.x, maxV.y, maxV.z, 0.0f);
                    }
                }
#endif
            }

            const float nMinX = pxgWarpReductionMin(minV.x);
            const float nMinY = pxgWarpReductionMin(minV.y);
            const float nMinZ = pxgWarpReductionMin(minV.z);
            const float nMaxX = pxgWarpReductionMax(maxV.x);
            const float nMaxY = pxgWarpReductionMax(maxV.y);
            const float nMaxZ = pxgWarpReductionMax(maxV.z);
            if (warpHasNode && idx == 0u)
            {
#if PXG_WGSL
                const uint bOff = sPackedNodeBounds + nodeIndex * 24u;
                pxgArenaSetF(bOff + 0u, nMinX);
                pxgArenaSetF(bOff + 4u, nMinY);
                pxgArenaSetF(bOff + 8u, nMinZ);
                pxgArenaSetF(bOff + 12u, nMaxX);
                pxgArenaSetF(bOff + 16u, nMaxY);
                pxgArenaSetF(bOff + 20u, nMaxZ);
#else
                sPackedNodeBounds[nodeIndex].minimum = pxgVec3(nMinX, nMinY, nMinZ);
                sPackedNodeBounds[nodeIndex].maximum = pxgVec3(nMaxX, nMaxY, nMaxZ);
#endif
            }
        }
        pxgStorageGroupBarrier();
    }

    if (refitMode == 1u && warpIdx == 0u && idx == 0u)
    {
#if PXG_WGSL
        const uint index = pxgArenaU(elemIndex + clothId * 4u);
        const float origOff = pxgArenaF(clothBase + 388u);
        const float contactDist = origOff + pxgArenaF(speculativeCCDContactOffset + clothId * 4u);
        const float broadPhaseExpansion = max(nbCollisionPairUpdatesPerTimestep, 1.0f) * contactDist;
        const uint bOut = boundArray + index * 24u;
        const float3 srcMin = float3(pxgArenaF(sPackedNodeBounds + 0u), pxgArenaF(sPackedNodeBounds + 4u), pxgArenaF(sPackedNodeBounds + 8u));
        const float3 srcMax = float3(pxgArenaF(sPackedNodeBounds + 12u), pxgArenaF(sPackedNodeBounds + 16u), pxgArenaF(sPackedNodeBounds + 20u));
        pxgArenaSetF(bOut + 0u, srcMin.x - broadPhaseExpansion);
        pxgArenaSetF(bOut + 4u, srcMin.y - broadPhaseExpansion);
        pxgArenaSetF(bOut + 8u, srcMin.z - broadPhaseExpansion);
        pxgArenaSetF(bOut + 12u, srcMax.x + broadPhaseExpansion);
        pxgArenaSetF(bOut + 16u, srcMax.y + broadPhaseExpansion);
        pxgArenaSetF(bOut + 20u, srcMax.z + broadPhaseExpansion);
#else
        const uint index = elemIndex[clothId];
        const float contactDist = fc->mOriginalContactOffset + speculativeCCDContactOffset[clothId];
        const float broadPhaseExpansion = max(nbCollisionPairUpdatesPerTimestep, 1.0f) * contactDist;
        const PxBounds3Mirror srcB = sPackedNodeBounds[0];
        boundArray[index].minimum = pxgVec3(
            srcB.minimum.x - broadPhaseExpansion,
            srcB.minimum.y - broadPhaseExpansion,
            srcB.minimum.z - broadPhaseExpansion);
        boundArray[index].maximum = pxgVec3(
            srcB.maximum.x + broadPhaseExpansion,
            srcB.maximum.y + broadPhaseExpansion,
            srcB.maximum.z + broadPhaseExpansion);
#endif
    }
}

// Kernel OGC-D1: cloth_ogcCheckDirtyLaunch
// Checks per-vertex displacement since last check and BV32 refit displacement.
// Must keep uniform control flow across GroupMemoryBarrierWithGroupSync (no early return!).
groupshared uint sOgcDirtyFull;
groupshared float sOgcMaxRefitDisp[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcCheckDirtyLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
#if PXG_WGSL
    uint femClothes,
    uint activeClothes,
    uint ogcVertBase,
    uint ogcClothInfo,
    uint ogcRefitPos,
    uint ogcVertDirtyStamp,
    uint ogcDirtyMeta,
    uint ogcDirtyVerts,
    uint dirtyStamp,
    uint maxDirtyVerts,
    float dt,
    uint updateRefitPos,
    uint ogcCheckedPos
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    uint* ogcVertBase,
    float4* ogcClothInfo,
    float4* ogcRefitPos,
    uint* ogcVertDirtyStamp,
    uint* ogcDirtyMeta,
    uint* ogcDirtyVerts,
    uint dirtyStamp,
    uint maxDirtyVerts,
    float dt,
    uint updateRefitPos,
    float4* ogcCheckedPos
#endif
)
{
    const uint tid = groupThreadId.x;
    if (tid == 0u)
        sOgcDirtyFull = 0u;
    sOgcMaxRefitDisp[tid] = 0.0f;
    GroupMemoryBarrierWithGroupSync();

    const uint localVert = tid + groupId.x * blockDimX;
    bool localNeedFull = false;
    float myRefitDisp = 0.0f;

#if PXG_WGSL
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const OgcFemClothCheckW fc = ogcLdFemClothCheckW(femClothes + clothId * 400u);
    if (localVert < fc.mNbVerts)
    {
        const uint vb = pxgArenaU(ogcVertBase + clothId * 4u);
        const uint gVert = vb + localVert;
        const float4 pos = pxgArenaLdFloat4(fc.mPosition_InvMass + localVert * 16u);
        const float3 vel = pxgArenaLdFloat4(fc.mVelocity_InvMass + localVert * 16u).xyz;
        const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
        const float4 snapPos = float4(pos.x, pos.y, pos.z, 1.0f);

        const bool doUpdateRefit = (updateRefitPos & 1u) != 0u;
        const bool allowFullCheck = (updateRefitPos & 2u) != 0u;

        // Fresh substep friction anchor for cloth_ogcFilterActivePairsLaunch
        pxgArenaStFloat4(fc.mPrevPositionInContactOffset + localVert * 16u, snapPos);

        if (doUpdateRefit)
        {
            pxgArenaStFloat4(ogcRefitPos + gVert * 16u, snapPos);
        }
        else
        {
            const float4 refitP = pxgArenaLdFloat4(ogcRefitPos + gVert * 16u);
            if (refitP.w < 0.5f)
            {
                localNeedFull = true;
            }
            else
            {
                myRefitDisp = length(pos.xyz - refitP.xyz);
            }
        }

        const float4 prevChecked = pxgArenaLdFloat4(ogcCheckedPos + gVert * 16u);
        if (prevChecked.w < 0.5f)
        {
            localNeedFull = true;
        }
        else
        {
            const float rContact = 2.0f * max(info.x, 1.0e-4f);
            const float capMin = min(info.z, 3.5f * rContact);
            const float baseMargin = max(capMin - rContact, 0.5f * rContact);
            const float3 dispCur = pos.xyz - prevChecked.xyz;
            const float3 stepVelDisp = vel * dt;
            bool isVertDirty = false;
            if (allowFullCheck)
            {
                const float tauDisp = max(0.42f * baseMargin, 1.0e-4f);
                const float3 dispPred = (pos.xyz + stepVelDisp) - prevChecked.xyz;
                isVertDirty = (dot(dispCur, dispCur) > tauDisp * tauDisp || dot(dispPred, dispPred) > tauDisp * tauDisp);
            }
            else
            {
                const float tauVel = max(0.032f, 0.65f * baseMargin);
                const float tauCum = max(0.085f, 1.75f * baseMargin);
                isVertDirty = (dot(stepVelDisp, stepVelDisp) > tauVel * tauVel || dot(dispCur, dispCur) > tauCum * tauCum);
            }
            if (isVertDirty)
            {
                pxgArenaSetU(ogcVertDirtyStamp + gVert * 4u, dirtyStamp);
                pxgArenaStFloat4(ogcCheckedPos + gVert * 16u, snapPos);
                const uint slot = pxgScratchAtomicAddU(0u, 1u);
                if (slot < maxDirtyVerts)
                    pxgArenaSetU(ogcDirtyVerts + slot * 4u, (clothId << 20u) | localVert);
                else
                    localNeedFull = true;
            }
        }
    }
#else
    const uint clothId = activeClothes[groupId.y];
    PxgFEMCloth* fc = &femClothes[clothId];
    if (localVert < fc->mNbVerts)
    {
        const uint vb = ogcVertBase[clothId];
        const uint gVert = vb + localVert;
        const float4 pos = fc->mPosition_InvMass[localVert];
        const float3 vel = fc->mVelocity_InvMass[localVert].xyz;
        const float4 info = ogcClothInfo[clothId];
        const float4 snapPos = float4(pos.x, pos.y, pos.z, 1.0f);

        const bool doUpdateRefit = (updateRefitPos & 1u) != 0u;
        const bool allowFullCheck = (updateRefitPos & 2u) != 0u;

        fc->mPrevPositionInContactOffset[localVert] = snapPos;

        if (doUpdateRefit)
        {
            ogcRefitPos[gVert] = snapPos;
        }
        else
        {
            const float4 refitP = ogcRefitPos[gVert];
            if (refitP.w < 0.5f)
            {
                localNeedFull = true;
            }
            else
            {
                myRefitDisp = length(pos.xyz - refitP.xyz);
            }
        }

        const float4 prevChecked = ogcCheckedPos[gVert];
        if (prevChecked.w < 0.5f)
        {
            localNeedFull = true;
        }
        else
        {
            const float rContact = 2.0f * max(info.x, 1.0e-4f);
            const float capMin = min(info.z, 3.5f * rContact);
            const float baseMargin = max(capMin - rContact, 0.5f * rContact);
            const float3 dispCur = pos.xyz - prevChecked.xyz;
            const float3 stepVelDisp = vel * dt;
            bool isVertDirty = false;
            if (allowFullCheck)
            {
                const float tauDisp = max(0.42f * baseMargin, 1.0e-4f);
                const float3 dispPred = (pos.xyz + stepVelDisp) - prevChecked.xyz;
                isVertDirty = (dot(dispCur, dispCur) > tauDisp * tauDisp || dot(dispPred, dispPred) > tauDisp * tauDisp);
            }
            else
            {
                const float tauVel = max(0.032f, 0.65f * baseMargin);
                const float tauCum = max(0.085f, 1.75f * baseMargin);
                isVertDirty = (dot(stepVelDisp, stepVelDisp) > tauVel * tauVel || dot(dispCur, dispCur) > tauCum * tauCum);
            }
            if (isVertDirty)
            {
                ogcVertDirtyStamp[gVert] = dirtyStamp;
                ogcCheckedPos[gVert] = snapPos;
                uint slot = 0u;
                InterlockedAdd(ogcDirtyMeta[0], 1u, slot);
                if (slot < maxDirtyVerts)
                    ogcDirtyVerts[slot] = (clothId << 20u) | localVert;
                else
                    localNeedFull = true;
            }
        }
    }
#endif

    if (localNeedFull)
        sOgcDirtyFull = 1u;
    sOgcMaxRefitDisp[tid] = myRefitDisp;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            sOgcMaxRefitDisp[tid] = max(sOgcMaxRefitDisp[tid], sOgcMaxRefitDisp[tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
    {
#if PXG_WGSL
        if (groupId.x == 0u && groupId.y == 0u)
            pxgArenaSetU(ogcDirtyMeta + 12u, asuint(dt));
        if (sOgcDirtyFull != 0u)
            pxgArenaSetU(ogcDirtyMeta + 8u, 1u);
        if (sOgcMaxRefitDisp[0] > 0.0f)
            pxgScratchAtomicMaxU(1u, asuint(sOgcMaxRefitDisp[0]));
#else
        if (groupId.x == 0u && groupId.y == 0u)
            ogcDirtyMeta[3] = asuint(dt);
        if (sOgcDirtyFull != 0u)
            ogcDirtyMeta[2] = 1u;
        if (sOgcMaxRefitDisp[0] > 0.0f)
        {
            uint dummy = 0u;
            InterlockedMax(ogcDirtyMeta[1], asuint(sOgcMaxRefitDisp[0]), dummy);
        }
#endif
    }
}

// Kernel OGC-D2: cloth_ogcDecideDirtyLaunch
// Decides updateContactPairs mode: 0 = skip, 1 = full BV32 rebuild, 2 = dirty-incremental BV32.
[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcDecideDirtyLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint ogcDirtyMeta,
    uint ogcPairCounts,
    uint updateContactPairs,
    uint vtContactCounts,
    uint eeContactCounts,
    uint maxDirtyVerts,
    uint maxOgcPairs,
    uint forceFull
#else
    uint* ogcDirtyMeta,
    uint* ogcPairCounts,
    uint8_t* updateContactPairs,
    uint* vtContactCounts,
    uint* eeContactCounts,
    uint maxDirtyVerts,
    uint maxOgcPairs,
    uint forceFull
#endif
)
{
    if (dispatchThreadId.x != 0u)
        return;

#if PXG_WGSL
    const uint nDirty = pxgArenaU(ogcDirtyMeta + 0u);
    const uint needFull = pxgArenaU(ogcDirtyMeta + 8u);
    const uint mode = (forceFull != 0u || needFull != 0u)
        ? 1u
        : ((nDirty > 0u) ? 2u : 0u);
    pxgArenaSetU(updateContactPairs, mode);
    if (mode == 2u)
    {
        pxgArenaSetU(ogcDirtyMeta + 16u, 0u);
        pxgArenaSetU(ogcPairCounts + 24u, 0u);
        if (vtContactCounts != 0u) pxgArenaSetU(vtContactCounts, 0u);
        if (eeContactCounts != 0u) pxgArenaSetU(eeContactCounts, 0u);
    }
#else
    const uint nDirty = ogcDirtyMeta[0];
    const uint needFull = ogcDirtyMeta[2];
    const uint mode = (forceFull != 0u || needFull != 0u)
        ? 1u
        : ((nDirty > 0u) ? 2u : 0u);
    updateContactPairs[0] = uint8_t(mode);
    if (mode == 2u)
    {
        ogcDirtyMeta[4] = 0u;
        ogcPairCounts[6] = 0u;
        if (vtContactCounts != (uint*)0) *vtContactCounts = 0u;
        if (eeContactCounts != (uint*)0) *eeContactCounts = 0u;
    }
#endif
}

// Kernel OGC-D3: cloth_ogcInvalidateDirtyPairsLaunch
// Compacts non-dirty live pairs from srcBank into dstBank, eliminating dead tombstones.
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcInvalidateDirtyPairsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint gridDimX,
    uint ogcPairCounts,
    uint ogcPairVerts,
    uint ogcPairNormalRadius,
    uint ogcVertBase,
    uint ogcVertDirtyStamp,
    uint dirtyStamp,
    uint maxOgcPairs,
    uint updateContactPairs
#else
    uint* ogcPairCounts,
    uint4* ogcPairVerts,
    float4* ogcPairNormalRadius,
    uint* ogcVertBase,
    uint* ogcVertDirtyStamp,
    uint dirtyStamp,
    uint maxOgcPairs,
    uint8_t* updateContactPairs
#endif
)
{
#if PXG_WGSL
    if (pxgArenaLdU8(updateContactPairs) != 2u)
        return;
    const uint stride = max(256u, gridDimX * 256u);
    const uint tCount = min(pxgArenaU(ogcPairCounts + 0u), maxOgcPairs);
    const uint srcBank = pxgArenaU(ogcPairCounts + 20u) & 1u;
#else
    if (updateContactPairs[0] != 2u)
        return;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    const uint tCount = min(ogcPairCounts[0], maxOgcPairs);
    const uint srcBank = ogcPairCounts[5] & 1u;
#endif
    const uint dstBank = srcBank ^ 1u;
    const uint srcBase = srcBank * maxOgcPairs;
    const uint dstBase = dstBank * maxOgcPairs;

    for (uint idx = dispatchThreadId.x; idx < tCount; idx += stride)
    {
#if PXG_WGSL
        const float4 nr = pxgArenaLdFloat4(ogcPairNormalRadius + (srcBase + idx) * 16u);
        if (nr.w <= 0.0f)
            continue;
        const uint4 pv = pxgArenaLdUint4(ogcPairVerts + (srcBase + idx) * 16u);
#else
        const float4 nr = ogcPairNormalRadius[srcBase + idx];
        if (nr.w <= 0.0f)
            continue;
        const uint4 pv = ogcPairVerts[srcBase + idx];
#endif
        const uint c0 = (pv.x >> 20u) & 0x7ffu;
        const uint c1 = (pv.y >> 20u) & 0x7ffu;
        const uint c2 = (pv.z >> 20u) & 0x7ffu;
        const uint c3 = (pv.w >> 20u) & 0x7ffu;
        const uint v0 = pv.x & 0xfffffu;
        const uint v1 = pv.y & 0xfffffu;
        const uint v2 = pv.z & 0xfffffu;
        const uint v3 = pv.w & 0xfffffu;

#if PXG_WGSL
        const uint vb0 = pxgArenaU(ogcVertBase + c0 * 4u);
        const uint vb1 = (c1 == c0) ? vb0 : pxgArenaU(ogcVertBase + c1 * 4u);
        const uint vb2 = (c2 == c1) ? vb1 : ((c2 == c0) ? vb0 : pxgArenaU(ogcVertBase + c2 * 4u));
        const uint vb3 = (c3 == c2) ? vb2 : ((c3 == c1) ? vb1 : pxgArenaU(ogcVertBase + c3 * 4u));
        const bool isDirty =
            (pxgArenaU(ogcVertDirtyStamp + (vb0 + v0) * 4u) == dirtyStamp) ||
            (pxgArenaU(ogcVertDirtyStamp + (vb1 + v1) * 4u) == dirtyStamp) ||
            (pxgArenaU(ogcVertDirtyStamp + (vb2 + v2) * 4u) == dirtyStamp) ||
            (pxgArenaU(ogcVertDirtyStamp + (vb3 + v3) * 4u) == dirtyStamp);
        if (!isDirty)
        {
            const uint outIdx = pxgScratchAtomicAddU(0u, 1u);
            if (outIdx < maxOgcPairs)
            {
                pxgArenaStUint4(ogcPairVerts + (dstBase + outIdx) * 16u, pv);
                pxgArenaStFloat4(ogcPairNormalRadius + (dstBase + outIdx) * 16u, nr);
            }
        }
#else
        const uint vb0 = ogcVertBase[c0];
        const uint vb1 = (c1 == c0) ? vb0 : ogcVertBase[c1];
        const uint vb2 = (c2 == c1) ? vb1 : ((c2 == c0) ? vb0 : ogcVertBase[c2]);
        const uint vb3 = (c3 == c2) ? vb2 : ((c3 == c1) ? vb1 : ogcVertBase[c3]);
        const bool isDirty =
            (ogcVertDirtyStamp[vb0 + v0] == dirtyStamp) ||
            (ogcVertDirtyStamp[vb1 + v1] == dirtyStamp) ||
            (ogcVertDirtyStamp[vb2 + v2] == dirtyStamp) ||
            (ogcVertDirtyStamp[vb3 + v3] == dirtyStamp);
        if (!isDirty)
        {
            uint outIdx = 0u;
            InterlockedAdd(ogcPairCounts[6], 1u, outIdx);
            if (outIdx < maxOgcPairs)
            {
                ogcPairVerts[dstBase + outIdx] = pv;
                ogcPairNormalRadius[dstBase + outIdx] = nr;
            }
        }
#endif
    }
}

// Kernel OGC-D4: cloth_ogcCollectDirtyTrisLaunch
// Collects all triangles with at least one vertex marked with dirtyStamp and commits compacted bank.
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcCollectDirtyTrisLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
#if PXG_WGSL
    uint femClothes,
    uint activeClothes,
    uint ogcVertBase,
    uint ogcVertDirtyStamp,
    uint ogcDirtyMeta,
    uint ogcDirtyTris,
    uint dirtyStamp,
    uint maxDirtyTris,
    uint updateContactPairs,
    uint ogcPairCounts
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    uint* ogcVertBase,
    uint* ogcVertDirtyStamp,
    uint* ogcDirtyMeta,
    uint* ogcDirtyTris,
    uint dirtyStamp,
    uint maxDirtyTris,
    uint8_t* updateContactPairs,
    uint* ogcPairCounts
#endif
)
{
#if PXG_WGSL
    if (pxgArenaLdU8(updateContactPairs) != 2u)
        return;
    const uint localTri = groupThreadId.x + groupId.x * blockDimX;
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const OgcFemClothTriW fc = ogcLdFemClothTriW(femClothes + clothId * 400u);
    if (localTri >= fc.mNbTriangles)
        return;
    const uint vb = pxgArenaU(ogcVertBase + clothId * 4u);
    const uint4 tri = pxgArenaLdUint4(fc.mTriangleVertexIndices + localTri * 16u);
    const bool triDirty =
        (pxgArenaU(ogcVertDirtyStamp + (vb + tri.x) * 4u) == dirtyStamp) ||
        (pxgArenaU(ogcVertDirtyStamp + (vb + tri.y) * 4u) == dirtyStamp) ||
        (pxgArenaU(ogcVertDirtyStamp + (vb + tri.z) * 4u) == dirtyStamp);
    if (triDirty)
    {
        const uint slot = pxgScratchAtomicAddU(0u, 1u);
        if (slot < maxDirtyTris)
            pxgArenaSetU(ogcDirtyTris + slot * 4u, (clothId << 20u) | localTri);
    }
#else
    if (updateContactPairs[0] != 2u)
        return;
    const uint localTri = groupThreadId.x + groupId.x * blockDimX;
    const uint clothId = activeClothes[groupId.y];
    const PxgFEMCloth fc = femClothes[clothId];
    if (localTri >= fc.mNbTriangles)
        return;
    const uint vb = ogcVertBase[clothId];
    const uint4 tri = fc.mTriangleVertexIndices[localTri];
    const bool triDirty =
        (ogcVertDirtyStamp[vb + tri.x] == dirtyStamp) ||
        (ogcVertDirtyStamp[vb + tri.y] == dirtyStamp) ||
        (ogcVertDirtyStamp[vb + tri.z] == dirtyStamp);
    if (triDirty)
    {
        uint slot = 0u;
        InterlockedAdd(ogcDirtyMeta[4], 1u, slot);
        if (slot < maxDirtyTris)
            ogcDirtyTris[slot] = (clothId << 20u) | localTri;
    }
#endif
}
float ogcExactRestDistSqEdge(float3 p1, float3 q1, float3 p2, float3 q2)
{
    const float3 d1 = q1 - p1;
    const float3 d2 = q2 - p2;
    const float3 r = p1 - p2;
    const float a = dot(d1, d1);
    const float e = dot(d2, d2);
    const float f = dot(d2, r);
    float s = 0.0f;
    float t = 0.0f;
    if (a <= 1.0e-18f && e <= 1.0e-18f)
        return dot(r, r);
    if (a <= 1.0e-18f)
    {
        t = clamp(f / e, 0.0f, 1.0f);
    }
    else
    {
        const float c = dot(d1, r);
        if (e <= 1.0e-18f)
        {
            s = clamp(-c / a, 0.0f, 1.0f);
        }
        else
        {
            const float b = dot(d1, d2);
            const float denom = a * e - b * b;
            s = (denom > 1.0e-12f * a * e) ? clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            const float tnom = b * s + f;
            if (tnom < 0.0f)
            {
                t = 0.0f;
                s = clamp(-c / a, 0.0f, 1.0f);
            }
            else if (tnom > e)
            {
                t = 1.0f;
                s = clamp((b - c) / a, 0.0f, 1.0f);
            }
            else
            {
                t = tnom / e;
            }
        }
    }
    const float3 diff = r + d1 * s - d2 * t;
    return dot(diff, diff);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcCompilePairsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
#if PXG_WGSL
    uint gridDimX,
    uint femClothes,
    uint contactInfos,
    uint numContactsPtr,
    uint ogcVertBase,
    uint ogcClothInfo,
    uint ogcVertBoundBits,
    uint ogcPairCounts,
    uint ogcPairVerts,
    uint ogcPairNormalRadius,
    uint maxOgcPairs,
    uint isEE,
    uint predictedMidphase,
    uint contactCapacity,
    float epochDt,
    uint updateContactPairs
#else
    PxgFEMCloth* femClothes,
    PxgFemFemContactInfo* contactInfos,
    uint* numContactsPtr,
    uint* ogcVertBase,
    float4* ogcClothInfo,
    uint* ogcVertBoundBits,
    uint* ogcPairCounts,
    uint4* ogcPairVerts,
    float4* ogcPairNormalRadius,
    uint maxOgcPairs,
    uint isEE,
    uint predictedMidphase,
    uint contactCapacity,
    float epochDt,
    uint8_t* updateContactPairs
#endif
)
{
#if PXG_WGSL
    if (pxgArenaLdU8(updateContactPairs) == 0u)
        return;
    const uint stride = max(256u, gridDimX * 256u);
    const uint tNumContacts = pxgArenaU(numContactsPtr);
    const uint pairBankBase = (pxgArenaU(ogcPairCounts + 20u) & 1u) * maxOgcPairs;
#else
    if (updateContactPairs[0] == 0u)
        return;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    const uint tNumContacts = numContactsPtr[0];
    const uint pairBankBase = (ogcPairCounts[5] & 1u) * maxOgcPairs;
#endif

    if (dispatchThreadId.x == 0u && tNumContacts > contactCapacity)
    {
#if PXG_WGSL
        pxgScratchAtomicMaxU(1u, 1u);
#else
        uint ignored;
        InterlockedMax(ogcPairCounts[1], 1u, ignored);
#endif
    }

    for (uint workIdx = dispatchThreadId.x; workIdx < min(tNumContacts, contactCapacity); workIdx += stride)
    {
#if PXG_WGSL
        const uint ciBase = contactInfos + workIdx * 16u;
        const uint pairInd0 = pxgArenaU(ciBase + 0u);
        const uint pairInd1 = pxgArenaU(ciBase + 8u);
        const uint auxInd = pxgArenaU(ciBase + 12u);
        const float pairQuery = asfloat(pxgArenaU(ciBase + 4u));
        const bool preValid = (auxInd & PXG_SC_VALIDITY_FLAG_MASK) != 0u;
#else
        PxgFemFemContactInfo ci = contactInfos[workIdx];
        const bool preValid = ci.pxgIsValidPair();
        const uint pairInd0 = uint(ci.pairInd0);
        const uint pairInd1 = ci.pairInd1;
        const uint auxInd = ci.auxInd;
        const float pairQuery = asfloat(uint(ci.pairInd0 >> 32u));
#endif

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);
        const uint elem0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elem1 = pxgFcGetClothElementIndex(pairInd1);

#if PXG_WGSL
        const OgcFemClothCompileW fc0 = ogcLdFemClothCompileW(femClothes + clothId0 * 400u);
        const OgcFemClothCompileW fc1 = (clothId1 == clothId0) ? fc0 : ogcLdFemClothCompileW(femClothes + clothId1 * 400u);
        const uint vb0 = pxgArenaU(ogcVertBase + clothId0 * 4u);
        const uint vb1 = (clothId1 == clothId0) ? vb0 : pxgArenaU(ogcVertBase + clothId1 * 4u);
        const float4 info0 = pxgArenaLdFloat4(ogcClothInfo + clothId0 * 16u);
        const float4 info1 = (clothId1 == clothId0) ? info0 : pxgArenaLdFloat4(ogcClothInfo + clothId1 * 16u);
#else
        const PxgFEMCloth fc0 = femClothes[clothId0];
        const PxgFEMCloth fc1 = (clothId1 == clothId0) ? fc0 : femClothes[clothId1];
        const uint vb0 = ogcVertBase[clothId0];
        const uint vb1 = (clothId1 == clothId0) ? vb0 : ogcVertBase[clothId1];
        const float4 info0 = ogcClothInfo[clothId0];
        const float4 info1 = (clothId1 == clothId0) ? info0 : ogcClothInfo[clothId1];
#endif

        uint4 localV = uint4(0u, 0u, 0u, 0u);
        uint4 globalV = uint4(0u, 0u, 0u, 0u);
        uint4 packV = uint4(0u, 0u, 0u, 0u);
        float4 weights = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 p0 = float3(0.0f, 0.0f, 0.0f);
        float3 p1 = float3(0.0f, 0.0f, 0.0f);
        float3 p2 = float3(0.0f, 0.0f, 0.0f);
        float3 p3 = float3(0.0f, 0.0f, 0.0f);
        float3 vel0 = float3(0.0f, 0.0f, 0.0f);
        float3 vel1 = float3(0.0f, 0.0f, 0.0f);
        float3 vel2 = float3(0.0f, 0.0f, 0.0f);
        float3 vel3 = float3(0.0f, 0.0f, 0.0f);
        uint tri1Auth = 0u;
        float eeS = 0.5f;
        float eeT = 0.5f;

        if (isEE == 0u)
        {
#if PXG_WGSL
            const uint4 tri1 = pxgArenaLdUint4(fc1.mTriangleVertexIndices + elem1 * 16u);
            localV = uint4(elem0, tri1.x, tri1.y, tri1.z);
            globalV = uint4(vb0 + localV.x, vb1 + localV.y, vb1 + localV.z, vb1 + localV.w);
            packV = uint4((clothId0 << 20u) | localV.x, (clothId1 << 20u) | localV.y,
                          (clothId1 << 20u) | localV.z, (clothId1 << 20u) | localV.w);
            p0 = pxgArenaLdFloat4(fc0.mPosition_InvMass + localV.x * 16u).xyz;
            p1 = pxgArenaLdFloat4(fc1.mPosition_InvMass + localV.y * 16u).xyz;
            p2 = pxgArenaLdFloat4(fc1.mPosition_InvMass + localV.z * 16u).xyz;
            p3 = pxgArenaLdFloat4(fc1.mPosition_InvMass + localV.w * 16u).xyz;
            vel0 = pxgArenaLdFloat4(fc0.mVelocity_InvMass + localV.x * 16u).xyz;
            vel1 = pxgArenaLdFloat4(fc1.mVelocity_InvMass + localV.y * 16u).xyz;
            vel2 = pxgArenaLdFloat4(fc1.mVelocity_InvMass + localV.z * 16u).xyz;
            vel3 = pxgArenaLdFloat4(fc1.mVelocity_InvMass + localV.w * 16u).xyz;
#else
            const uint4 tri1 = fc1.mTriangleVertexIndices[elem1];
            localV = uint4(elem0, tri1.x, tri1.y, tri1.z);
            globalV = uint4(vb0 + localV.x, vb1 + localV.y, vb1 + localV.z, vb1 + localV.w);
            packV = uint4((clothId0 << 20u) | localV.x, (clothId1 << 20u) | localV.y,
                          (clothId1 << 20u) | localV.z, (clothId1 << 20u) | localV.w);
            p0 = fc0.mPosition_InvMass[localV.x].xyz;
            p1 = fc1.mPosition_InvMass[localV.y].xyz;
            p2 = fc1.mPosition_InvMass[localV.z].xyz;
            p3 = fc1.mPosition_InvMass[localV.w].xyz;
            vel0 = fc0.mVelocity_InvMass[localV.x].xyz;
            vel1 = fc1.mVelocity_InvMass[localV.y].xyz;
            vel2 = fc1.mVelocity_InvMass[localV.z].xyz;
            vel3 = fc1.mVelocity_InvMass[localV.w].xyz;
#endif
            tri1Auth = tri1.w;
            if (globalV.x == globalV.y || globalV.x == globalV.z || globalV.x == globalV.w)
                continue;

            float wA = 0.0f, wB = 0.0f, wC = 0.0f;
            avbdClosestPtTriangle(p0, p1, p2, p3, wA, wB, wC);
            weights = float4(1.0f, -wA, -wB, -wC);
        }
        else
        {
            const uint e0loc0 = auxInd & PXG_SC_AUX_IND0_MASK;
            const uint e0loc1 = (e0loc0 + 1u) % 3u;
            const uint e1loc0 = (auxInd >> PXG_SC_AUX_IND1_SHIFT) & ((1u << PXG_SC_AUX_IND1_BITS) - 1u);
            const uint e1loc1 = (e1loc0 + 1u) % 3u;
#if PXG_WGSL
            const uint4 t0 = pxgArenaLdUint4(fc0.mTriangleVertexIndices + elem0 * 16u);
            const uint4 t1 = pxgArenaLdUint4(fc1.mTriangleVertexIndices + elem1 * 16u);
            uint tv0[3]; tv0[0] = t0.x; tv0[1] = t0.y; tv0[2] = t0.z;
            uint tv1[3]; tv1[0] = t1.x; tv1[1] = t1.y; tv1[2] = t1.z;
            localV = uint4(tv0[e0loc0], tv0[e0loc1], tv1[e1loc0], tv1[e1loc1]);
            globalV = uint4(vb0 + localV.x, vb0 + localV.y, vb1 + localV.z, vb1 + localV.w);
            packV = uint4((clothId0 << 20u) | localV.x, (clothId0 << 20u) | localV.y,
                          (clothId1 << 20u) | localV.z, (1u << 31u) | (clothId1 << 20u) | localV.w);
            p0 = pxgArenaLdFloat4(fc0.mPosition_InvMass + localV.x * 16u).xyz;
            p1 = pxgArenaLdFloat4(fc0.mPosition_InvMass + localV.y * 16u).xyz;
            p2 = pxgArenaLdFloat4(fc1.mPosition_InvMass + localV.z * 16u).xyz;
            p3 = pxgArenaLdFloat4(fc1.mPosition_InvMass + localV.w * 16u).xyz;
            vel0 = pxgArenaLdFloat4(fc0.mVelocity_InvMass + localV.x * 16u).xyz;
            vel1 = pxgArenaLdFloat4(fc0.mVelocity_InvMass + localV.y * 16u).xyz;
            vel2 = pxgArenaLdFloat4(fc1.mVelocity_InvMass + localV.z * 16u).xyz;
            vel3 = pxgArenaLdFloat4(fc1.mVelocity_InvMass + localV.w * 16u).xyz;
#else
            const uint4 t0 = fc0.mTriangleVertexIndices[elem0];
            const uint4 t1 = fc1.mTriangleVertexIndices[elem1];
            uint tv0[3]; tv0[0] = t0.x; tv0[1] = t0.y; tv0[2] = t0.z;
            uint tv1[3]; tv1[0] = t1.x; tv1[1] = t1.y; tv1[2] = t1.z;
            localV = uint4(tv0[e0loc0], tv0[e0loc1], tv1[e1loc0], tv1[e1loc1]);
            globalV = uint4(vb0 + localV.x, vb0 + localV.y, vb1 + localV.z, vb1 + localV.w);
            packV = uint4((clothId0 << 20u) | localV.x, (clothId0 << 20u) | localV.y,
                          (clothId1 << 20u) | localV.z, (1u << 31u) | (clothId1 << 20u) | localV.w);
            p0 = fc0.mPosition_InvMass[localV.x].xyz;
            p1 = fc0.mPosition_InvMass[localV.y].xyz;
            p2 = fc1.mPosition_InvMass[localV.z].xyz;
            p3 = fc1.mPosition_InvMass[localV.w].xyz;
            vel0 = fc0.mVelocity_InvMass[localV.x].xyz;
            vel1 = fc0.mVelocity_InvMass[localV.y].xyz;
            vel2 = fc1.mVelocity_InvMass[localV.z].xyz;
            vel3 = fc1.mVelocity_InvMass[localV.w].xyz;
#endif
            if (globalV.x == globalV.z || globalV.x == globalV.w || globalV.y == globalV.z || globalV.y == globalV.w)
                continue;

            float s = 0.0f, t = 0.0f;
            avbdClosestPtEdgeEdge(p0, p1, p2, p3, s, t);
            eeS = s;
            eeT = t;
            weights = float4(1.0f - s, s, -(1.0f - t), -t);
        }

        const float3 gapVec = p0 * weights.x + p1 * weights.y + p2 * weights.z + p3 * weights.w;
        const float dist = length(gapVec);

        const float rContact = max(info0.x + info1.x, 2.0e-4f);
        const float boundQueryDist = (clothId0 == clothId1) ? info0.z : (0.5f * (info0.z + info1.z));

        if (!preValid && clothId0 == clothId1)
        {
            const float filterDist = fc0.mSelfCollisionFilterDistance;
            const float filterDistSq = filterDist * filterDist;
#if PXG_WGSL
            const uint restPtr = fc0.mRestPosition;
            if (restPtr != 0u && filterDist > 0.0f)
            {
                const float3 r0 = pxgArenaLdFloat4(restPtr + localV.x * 16u).xyz;
                const float3 r1 = pxgArenaLdFloat4(restPtr + localV.y * 16u).xyz;
                const float3 r2 = pxgArenaLdFloat4(restPtr + localV.z * 16u).xyz;
                const float3 r3 = pxgArenaLdFloat4(restPtr + localV.w * 16u).xyz;
#else
            float4* restPtr = fc0.mRestPosition;
            if (restPtr != (float4*)0 && filterDist > 0.0f)
            {
                const float3 r0 = restPtr[localV.x].xyz;
                const float3 r1 = restPtr[localV.y].xyz;
                const float3 r2 = restPtr[localV.z].xyz;
                const float3 r3 = restPtr[localV.w].xyz;
#endif
                if (isEE == 0u)
                {
                    const float3 rMin = min(r1, min(r2, r3));
                    const float3 rMax = max(r1, max(r2, r3));
                    const float3 rBoxGap = max(float3(0.0f, 0.0f, 0.0f), max(rMin - r0, r0 - rMax));
                    if (dot(rBoxGap, rBoxGap) <= filterDistSq)
                    {
                        float rwA = 0.0f, rwB = 0.0f, rwC = 0.0f;
                        const float3 rCp = avbdClosestPtTriangle(r0, r1, r2, r3, rwA, rwB, rwC);
                        const float3 rGap = r0 - rCp;
                        if (!(dot(rGap, rGap) > filterDistSq))
                            continue;
                    }
                }
                else
                {
                    const float3 re0Min = min(r0, r1);
                    const float3 re0Max = max(r0, r1);
                    const float3 re1Min = min(r2, r3);
                    const float3 re1Max = max(r2, r3);
                    const float3 reBoxGap = max(float3(0.0f, 0.0f, 0.0f), max(re1Min - re0Max, re0Min - re1Max));
                    if (dot(reBoxGap, reBoxGap) <= filterDistSq)
                    {
                        if (!(ogcExactRestDistSqEdge(r0, r1, r2, r3) > filterDistSq))
                            continue;
                    }
                }
            }
        }

        if (predictedMidphase != 0u)
        {
            const bool useSnapNormal = info0.w <= 8.0f * rContact;
            ogcEmitSelfPair(packV, weights, gapVec, dot(gapVec, gapVec),
                p0, p1, p2, p3, isEE != 0u, false, useSnapNormal, rContact, pairQuery, epochDt,
                fc0.mVelocity_InvMass, fc0.mPrevPositionInContactOffset, ogcPairVerts, ogcPairNormalRadius,
#if !PXG_WGSL
                ogcPairCounts,
#endif
                maxOgcPairs);
            continue;
        }

        const float normEps = max(1.0e-5f, 1.0e-3f * rContact);
        float3 nDcd = (dist > normEps) ? (gapVec / dist) : float3(0.0f, 1.0f, 0.0f);
        if (dist <= normEps)
        {
            float3 fn = (isEE == 0u) ? cross(p2 - p1, p3 - p1) : cross(p1 - p0, p3 - p2);
            const float fnL = length(fn);
            if (fnL > 1.0e-8f)
            {
                fn /= fnL;
                if (dist > 1.0e-6f && dot(gapVec, fn) < 0.0f)
                    fn = -fn;
                nDcd = fn;
            }
        }

        const float3 vRel = vel0 * weights.x + vel1 * weights.y + vel2 * weights.z + vel3 * weights.w;
        const float vClosing = max(0.0f, -dot(vRel, nDcd));
        const float vTang = length(vRel - nDcd * dot(vRel, nDcd));
        const float activateDist = min(boundQueryDist + 0.06f,
            max(min(boundQueryDist, 5.0f * rContact), 1.5f * rContact + 1.5f * vClosing * epochDt + 0.35f * vTang * epochDt));
        if (dist >= activateDist)
            continue;

        if (isEE == 0u && clothId0 != clothId1)
        {
            const float wA = -weights.y;
            const float wB = -weights.z;
            const float wC = -weights.w;
            bool authored = true;
            if (wA >= 1.0f - 1.0e-7f) authored = (tri1Auth & (1u << 11u)) != 0u;
            else if (wB >= 1.0f - 1.0e-7f) authored = (tri1Auth & (1u << 12u)) != 0u;
            else if (wC >= 1.0f - 1.0e-7f) authored = (tri1Auth & (1u << 13u)) != 0u;
            else if (wC <= 1.0e-7f) authored = (tri1Auth & (1u << 0u)) != 0u;
            else if (wA <= 1.0e-7f) authored = (tri1Auth & (1u << 1u)) != 0u;
            else if (wB <= 1.0e-7f) authored = (tri1Auth & (1u << 2u)) != 0u;
            if (!authored)
                continue;
        }


#if PXG_WGSL
        const uint ogcIdx = pxgScratchAtomicAddU(0u, 1u);
        if (ogcIdx >= maxOgcPairs)
        {
            pxgScratchAtomicMaxU(1u, 1u);
            continue;
        }
        const uint dstIdx = pairBankBase + ogcIdx;
        pxgArenaStUint4(ogcPairVerts + dstIdx * 16u, packV);
        pxgArenaStFloat4(ogcPairNormalRadius + dstIdx * 16u, float4(nDcd, rContact));
#else
        uint ogcIdx = 0u;
        InterlockedAdd(ogcPairCounts[0], 1u, ogcIdx);
        if (ogcIdx >= maxOgcPairs)
        {
            uint dummy = 0u;
            InterlockedMax(ogcPairCounts[1], 1u, dummy);
            continue;
        }
        const uint dstIdx = pairBankBase + ogcIdx;
        ogcPairVerts[dstIdx] = packV;
        ogcPairNormalRadius[dstIdx] = float4(nDcd, rContact);
#endif
    }
}

// ---------------------------------------------------------------------------
// Kernel OGC-3L: Fused Leaf-vs-Leaf BV32 Self-Collision Midphase + Compiler

#if PXG_WGSL
struct OgcFemClothLeafW
{
    uint mTriMeshData;
    uint mVelocity_InvMass;
    uint mPosition_InvMass;
    uint mRestPosition;
    uint mPrevPositionInContactOffset;
    uint mTriangleVertexIndices;
    float mSelfCollisionFilterDistance;
    uint mNbTriangles;
    uint mBodyFlags;
};

OgcFemClothLeafW ogcLdFemClothLeafW(uint baseAddr)
{
    OgcFemClothLeafW r;
    r.mTriMeshData = pxgArenaU(baseAddr + 0u);
    r.mVelocity_InvMass = pxgArenaU(baseAddr + 8u);
    r.mPosition_InvMass = pxgArenaU(baseAddr + 16u);
    r.mRestPosition = pxgArenaU(baseAddr + 24u);
    r.mPrevPositionInContactOffset = pxgArenaU(baseAddr + 32u);
    r.mTriangleVertexIndices = pxgArenaU(baseAddr + 72u);
    r.mSelfCollisionFilterDistance = pxgArenaF(baseAddr + 312u);
    r.mNbTriangles = pxgArenaU(baseAddr + 320u);
    r.mBodyFlags = pxgArenaLdU8(baseAddr + 377u);
    return r;
}
#endif

bool ogcClosestPtLineLine(float3 e0v0, float3 e0v1, float3 e1v0, float3 e1v1, float maxDistSq,
    out float s, out float t, out float distSq)
{
    const float3 r0 = e0v1 - e0v0;
    const float3 r1 = e1v1 - e1v0;
    const float3 r = e0v0 - e1v0;
    const float a = dot(r0, r0);
    const float e = dot(r1, r1);
    if (a < 1.0e-18f || e < 1.0e-18f)
    {
        s = 0.0f;
        t = 0.0f;
        distSq = maxDistSq;
        return false;
    }

    const float b = dot(r0, r1);
    const float c = dot(r0, r);
    const float f = dot(r1, r);
    const float denom = a * e - b * b;

    if (denom > 2.0e-4f * a * e)
    {
        const float invDenom = 1.0f / denom;
        s = (b * f - c * e) * invDenom;
        t = (a * f - b * c) * invDenom;
        if (s < 1.0e-6f || s > 1.0f - 1.0e-6f || t < 1.0e-6f || t > 1.0f - 1.0e-6f)
        {
            distSq = maxDistSq;
            return false;
        }
        const float3 diff = (e0v0 + r0 * s) - (e1v0 + r1 * t);
        distSq = dot(diff, diff);
        return true;
    }

    const float perpLowerSq = max(0.0f, dot(r, r) - (f * f) / e);
    if (perpLowerSq > 1.25f * maxDistSq + 0.0005f * a)
    {
        s = 0.0f;
        t = 0.0f;
        distSq = maxDistSq;
        return false;
    }

    bool foundInterior = false;
    float bestS = 0.0f;
    float bestT = 0.0f;
    float bestD2 = AVBD_FLT_MAX;

    if (denom > 1.0e-6f * a * e)
    {
        const float invDenom = 1.0f / denom;
        const float sC = (b * f - c * e) * invDenom;
        const float tC = (a * f - b * c) * invDenom;
        if (sC > 1.0e-6f && sC < 1.0f - 1.0e-6f && tC > 1.0e-6f && tC < 1.0f - 1.0e-6f)
        {
            const float3 diffC = (e0v0 + r0 * sC) - (e1v0 + r1 * tC);
            bestS = sC;
            bestT = tC;
            bestD2 = dot(diffC, diffC);
            foundInterior = true;
        }
    }

    const float t0 = f / e;
    const float t1 = dot(e0v1 - e1v0, r1) / e;
    const float tLo = max(0.0f, min(t0, t1));
    const float tHi = min(1.0f, max(t0, t1));
    if (tHi > tLo + 1.0e-4f)
    {
        const float span = tHi - tLo;
        const float samples[5] = { tLo + 0.02f * span, tLo + 0.25f * span, 0.5f * (tLo + tHi), tLo + 0.75f * span, tHi - 0.02f * span };
        for (uint k = 0u; k < 5u; ++k)
        {
            const float tS = samples[k];
            const float3 pt1 = e1v0 + r1 * tS;
            const float sS = clamp(dot(pt1 - e0v0, r0) / a, 0.0f, 1.0f);
            if (sS > 1.0e-6f && sS < 1.0f - 1.0e-6f && tS > 1.0e-6f && tS < 1.0f - 1.0e-6f)
            {
                const float3 pt0 = e0v0 + r0 * sS;
                const float3 diffS = pt1 - pt0;
                const float d2S = dot(diffS, diffS);
                if (d2S < bestD2)
                {
                    bestD2 = d2S;
                    bestS = sS;
                    bestT = tS;
                    foundInterior = true;
                }
            }
        }
    }

    if (foundInterior)
    {
        s = bestS;
        t = bestT;
        distSq = bestD2;
        return true;
    }

    s = 0.0f;
    t = clamp(t0, 0.0f, 1.0f);
    distSq = maxDistSq;
    return false;
}

void ogcEmitSelfPair(
    uint4 packV, float4 weights, float3 gapVec, float distSq,
    float3 p0, float3 p1, float3 p2, float3 p3,
    bool isEE, bool fastLeafOnly, bool useSnapNormal, float rContact, float selfQuery, float epochDt,
#if PXG_WGSL
    uint velPtr, uint snapPtr, uint ogcPairVerts, uint ogcPairNormalRadius,
#else
    float4* velPtr, float4* snapPtr, uint4* ogcPairVerts, float4* ogcPairNormalRadius, uint* ogcPairCounts,
#endif
    uint maxOgcPairs)
{
    const uint lv0 = packV.x & 0xfffffu;
    const uint lv1 = packV.y & 0xfffffu;
    const uint lv2 = packV.z & 0xfffffu;
    const uint lv3 = packV.w & 0xfffffu;

    float3 ep0 = p0;
    float3 ep1 = p1;
    float3 ep2 = p2;
    float3 ep3 = p3;
    float4 ew = weights;
    float3 eGap = gapVec;
    float eDistSq = distSq;
    if (useSnapNormal)
    {
#if PXG_WGSL
        ep0 = pxgArenaLdFloat4(snapPtr + lv0 * 16u).xyz;
        ep1 = pxgArenaLdFloat4(snapPtr + lv1 * 16u).xyz;
        ep2 = pxgArenaLdFloat4(snapPtr + lv2 * 16u).xyz;
        ep3 = pxgArenaLdFloat4(snapPtr + lv3 * 16u).xyz;
#else
        ep0 = snapPtr[lv0].xyz;
        ep1 = snapPtr[lv1].xyz;
        ep2 = snapPtr[lv2].xyz;
        ep3 = snapPtr[lv3].xyz;
#endif
        if (!isEE)
        {
            float swA = 0.0f, swB = 0.0f, swC = 0.0f;
            avbdClosestPtTriangle(ep0, ep1, ep2, ep3, swA, swB, swC);
            ew = float4(1.0f, -swA, -swB, -swC);
        }
        else
        {
            float ss = 0.0f, st = 0.0f;
            avbdClosestPtEdgeEdge(ep0, ep1, ep2, ep3, ss, st);
            ew = float4(1.0f - ss, ss, -(1.0f - st), -st);
        }
        eGap = ep0 * ew.x + ep1 * ew.y + ep2 * ew.z + ep3 * ew.w;
        eDistSq = dot(eGap, eGap);
    }

    const float dist = sqrt(max(eDistSq, 0.0f));
    const float normEps = max(1.0e-5f, 1.0e-3f * rContact);
    float3 nDcd = (dist > normEps) ? (eGap / dist) : float3(0.0f, 1.0f, 0.0f);
    if (dist <= normEps)
    {
        float3 fn = isEE ? cross(ep1 - ep0, ep3 - ep2) : cross(ep2 - ep1, ep3 - ep1);
        const float fnL = length(fn);
        if (fnL > 1.0e-8f)
        {
            fn /= fnL;
            if (dist > 1.0e-6f && dot(eGap, fn) < 0.0f)
                fn = -fn;
            nDcd = fn;
        }
    }
    else if (!isEE && useSnapNormal)
    {
        const bool dcdInterior = (-ew.y > 1.0e-4f && -ew.z > 1.0e-4f && -ew.w > 1.0e-4f);
        const bool predInterior = (-weights.y > 1.0e-4f && -weights.z > 1.0e-4f && -weights.w > 1.0e-4f);
        if (!dcdInterior && predInterior)
        {
            float3 fn = cross(ep2 - ep1, ep3 - ep1);
            const float fnL = length(fn);
            if (fnL > 1.0e-8f)
            {
                fn /= fnL;
                const float eDot = dot(eGap, fn);
                const float orientDot = (abs(eDot) > 1.0e-3f * dist) ? eDot : dot(gapVec, fn);
                if (orientDot < 0.0f)
                    fn = -fn;
                if (dot(nDcd, fn) < 0.70f)
                    nDcd = fn;
            }
        }
    }
    else if (isEE && useSnapNormal)
    {
        const bool dcdInterior = (ew.x > 1.0e-4f && ew.y > 1.0e-4f && -ew.z > 1.0e-4f && -ew.w > 1.0e-4f);
        if (!dcdInterior)
        {
            const float3 eA = ep1 - ep0;
            const float3 eB = ep3 - ep2;
            float3 fn = cross(eA, eB);
            const float fnL = length(fn);
            const float lenProdSq = dot(eA, eA) * dot(eB, eB);
            if (fnL * fnL > 2.5e-3f * lenProdSq && fnL > 1.0e-8f)
            {
                fn /= fnL;
                const float eDot = dot(eGap, fn);
                const float orientDot = (abs(eDot) > 1.0e-3f * dist) ? eDot : dot(gapVec, fn);
                if (orientDot < 0.0f)
                    fn = -fn;
                if (dot(nDcd, fn) < 0.70f)
                    nDcd = fn;
            }
        }
    }

    const float uncondDist = fastLeafOnly ? (1.60f * rContact) : min(selfQuery, 5.0f * rContact);
    const float checkDist = useSnapNormal ? min(dist, sqrt(max(distSq, 0.0f))) : dist;
    if (checkDist >= uncondDist)
    {
#if PXG_WGSL
        const float3 vel0 = pxgArenaLdFloat4(velPtr + lv0 * 16u).xyz;
        const float3 vel1 = pxgArenaLdFloat4(velPtr + lv1 * 16u).xyz;
        const float3 vel2 = pxgArenaLdFloat4(velPtr + lv2 * 16u).xyz;
        const float3 vel3 = pxgArenaLdFloat4(velPtr + lv3 * 16u).xyz;
#else
        const float3 vel0 = velPtr[lv0].xyz;
        const float3 vel1 = velPtr[lv1].xyz;
        const float3 vel2 = velPtr[lv2].xyz;
        const float3 vel3 = velPtr[lv3].xyz;
#endif
        const float3 vRel = vel0 * ew.x + vel1 * ew.y + vel2 * ew.z + vel3 * ew.w;
        const float vClosing = max(0.0f, -dot(vRel, nDcd));
        const float vTang = length(vRel - nDcd * dot(vRel, nDcd));
        const float activateDist = min(selfQuery + 0.06f,
            max(uncondDist, 1.5f * rContact + 1.5f * vClosing * epochDt + 0.35f * vTang * epochDt));
        if (dist >= activateDist)
            return;
    }

#if PXG_WGSL
    const uint ogcIdx = pxgScratchAtomicAddU(0u, 1u);
    if (ogcIdx >= maxOgcPairs)
    {
        pxgScratchAtomicMaxU(1u, 1u);
        return;
    }
    pxgArenaStUint4(ogcPairVerts + ogcIdx * 16u, packV);
    pxgArenaStFloat4(ogcPairNormalRadius + ogcIdx * 16u, float4(nDcd, rContact));
#else
    uint ogcIdx = 0u;
    InterlockedAdd(ogcPairCounts[0], 1u, ogcIdx);
    if (ogcIdx >= maxOgcPairs)
    {
        uint dummy = 0u;
        InterlockedMax(ogcPairCounts[1], 1u, dummy);
        return;
    }
    ogcPairVerts[ogcIdx] = packV;
    ogcPairNormalRadius[ogcIdx] = float4(nDcd, rContact);
#endif
}

static const uint OGC_DFS_STACK_CAP = 16u;
groupshared uint2 sDfsStack[OGC_DFS_STACK_CAP];
groupshared uint sDfsTop;
groupshared uint sLeafCurNode;
struct OgcLeafTriangle
{
    uint4 vertices;
    float3 p0, p1, p2;
    float3 minimum, maximum;
};
groupshared OgcLeafTriangle sSourceTriangles[32];
groupshared uint sEscapedLane[32];
groupshared uint4 sT1_v[32];
groupshared float3 sT1_p0[32];
groupshared float3 sT1_p1[32];
groupshared float3 sT1_p2[32];
groupshared float3 sT1_bMin[32];
groupshared float3 sT1_bMax[32];

// One warp checks one BV32 leaf against the balls used to build the current
// epoch. A leaf can contribute at most one list entry. The nonselective
// high-speed refresh continues to enumerate the original complete leaf list.
[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcFindEscapedLeavesLaunch(uint3 lid : SV_GroupThreadID, uint3 group : SV_GroupID,
#if PXG_WGSL
    uint gridDimX, uint cloths, uint leaves, uint leafCount, uint bases, uint balls,
    float horizon, uint mode, uint escapedLeaves)
#else
    PxgFEMCloth* cloths, uint2* leaves, uint leafCount, uint* bases, float4* balls,
    float horizon, uint8_t* mode, uint* escapedLeaves)
#endif
{
#if PXG_WGSL
    if (pxgWgUniform(pxgArenaLdU8(mode)) != 2u) return;
    const uint stride = gridDimX;
#else
    if (mode[0] != 2u) return;
    const uint stride = pxgGridDimX();
#endif
    for (uint leaf = group.x; leaf < leafCount; leaf += stride)
    {
#if PXG_WGSL
        const uint2 desc = pxgArenaLdUint2(leaves + leaf * 8u);
        const uint fc = cloths + desc.x * 400u;
        const uint node = pxgArenaU(fc) + 16u + (desc.y >> 5u) * 1168u;
        const uint data = pxgArenaU(node + 1024u + 4u * (desc.y & 31u));
        const uint base = pxgArenaU(bases + desc.x * 4u);
#else
        const uint2 desc = leaves[leaf];
        PxgFEMCloth* fc = &cloths[desc.x];
        PxgBV32DataPacked* nodes = (PxgBV32DataPacked*)((uint8_t*)fc->mTriMeshData + 16u);
        const uint data = nodes[desc.y >> 5u].mData[desc.y & 31u];
        const uint base = bases[desc.x];
#endif
        bool escaped = false;
        const uint triangle = (data >> 7u) + lid.x;
        if (lid.x < ((data >> 1u) & 63u))
        {
#if PXG_WGSL
            const uint4 v = pxgArenaLdUint4(pxgArenaU(fc + 72u) + triangle * 16u);
            const uint pos = pxgArenaU(fc + 16u), vel = pxgArenaU(fc + 8u);
#else
            const uint4 v = fc->mTriangleVertexIndices[triangle];
#endif
            for (uint k = 0u; k < 3u; ++k)
            {
#if PXG_WGSL
                const float4 ball = pxgArenaLdFloat4(balls + (base + v[k]) * 16u);
                const float3 delta = pxgArenaLdFloat4(pos + v[k] * 16u).xyz - ball.xyz;
                const float3 end = delta + pxgArenaLdFloat4(vel + v[k] * 16u).xyz * horizon;
#else
                const float4 ball = balls[base + v[k]];
                const float3 delta = fc->mPosition_InvMass[v[k]].xyz - ball.xyz;
                const float3 end = delta + fc->mVelocity_InvMass[v[k]].xyz * horizon;
#endif
                escaped = escaped || max(dot(delta, delta), dot(end, end)) > ball.w * ball.w;
            }
        }
        const uint mask = pxgBallot(escaped);
        if (lid.x == 0u && mask != 0u)
        {
#if PXG_WGSL
            const uint slot = pxgScratchAtomicAddU(0u, 1u);
            pxgArenaSetU(escapedLeaves + 4u * (2u * slot + 1u), leaf);
            pxgArenaSetU(escapedLeaves + 4u * (2u * slot + 2u), mask);
#else
            uint slot;
            InterlockedAdd(escapedLeaves[0], 1u, slot);
            escapedLeaves[2u * slot + 1u] = leaf;
            escapedLeaves[2u * slot + 2u] = mask;
#endif
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcSelfMidphaseLeafLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
#if PXG_WGSL
    uint gridDimX,
    uint femClothes,
    uint ogcLeafList,
    uint nbLeaves,
    uint ogcClothInfo,
    uint ogcPairCounts,
    uint ogcPairVerts,
    uint ogcPairNormalRadius,
    uint maxOgcPairs,
    float epochDt,
    uint updateContactPairs,
    float bv32PadScale,
    uint escapedLeaves
#else
    PxgFEMCloth* femClothes,
    uint2* ogcLeafList,
    uint nbLeaves,
    float4* ogcClothInfo,
    uint* ogcPairCounts,
    uint4* ogcPairVerts,
    float4* ogcPairNormalRadius,
    uint maxOgcPairs,
    float epochDt,
    uint8_t* updateContactPairs,
    float bv32PadScale,
    uint* escapedLeaves
#endif
)
{
#if PXG_WGSL
    const uint updMode = pxgWgUniform(pxgArenaLdU8(updateContactPairs));
    if (updMode != 1u && updMode != 2u)
        return;
    const bool fastLeafOnly = (updMode == 2u);
    const uint stride = max(1u, gridDimX);
#else
    const uint updMode = uint(updateContactPairs[0]);
    if (updMode != 1u && updMode != 2u)
        return;
    const bool fastLeafOnly = (updMode == 2u);
    const uint stride = max(1u, pxgGridDimX());
#endif
    const uint tid = groupThreadId.x;

#if PXG_WGSL
    const uint count = pxgWgUniform(fastLeafOnly ? pxgArenaU(escapedLeaves) : nbLeaves);
#else
    const uint count = fastLeafOnly ? escapedLeaves[0] : nbLeaves;
#endif
    for (uint work = groupId.x; work < count; work += stride)
    {
#if PXG_WGSL
        const uint leafIdx = fastLeafOnly ? pxgArenaU(escapedLeaves + 4u * (2u * work + 1u)) : work;
        const uint sourceMask = fastLeafOnly ? pxgArenaU(escapedLeaves + 4u * (2u * work + 2u)) : 0xffffffffu;
        const uint2 leafDesc = pxgArenaLdUint2(ogcLeafList + leafIdx * 8u);
        const uint clothId = leafDesc.x;
        const uint leafKey0 = pxgWgUniform(leafDesc.y);
        const OgcFemClothLeafW fc = ogcLdFemClothLeafW(femClothes + clothId * 400u);
        const bool selfDisabled = pxgWgUniformB((fc.mBodyFlags & PXG_OGC_DISABLE_SELF_COLLISION) != 0u);
#else
        const uint leafIdx = fastLeafOnly ? escapedLeaves[2u * work + 1u] : work;
        const uint sourceMask = fastLeafOnly ? escapedLeaves[2u * work + 2u] : 0xffffffffu;
        const uint2 leafDesc = ogcLeafList[leafIdx];
        const uint clothId = leafDesc.x;
        const uint leafKey0 = leafDesc.y;
        const PxgFEMCloth fc = femClothes[clothId];
        const bool selfDisabled = (uint(fc.mBodyFlags) & PXG_OGC_DISABLE_SELF_COLLISION) != 0u;
#endif
        if (!selfDisabled)
        {
#if PXG_WGSL
            const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
            const uint bv32Nodes = fc.mTriMeshData + 16u;
            const uint posPtr = fc.mPosition_InvMass;
            const uint velPtr = fc.mVelocity_InvMass;
            const uint restPtr = fc.mRestPosition;
            const uint snapPtr = fc.mPrevPositionInContactOffset;
            const uint triPtr = fc.mTriangleVertexIndices;
#else
            const float4 info = ogcClothInfo[clothId];
            PxgBV32DataPacked* bv32Nodes = (PxgBV32DataPacked*)((uint8_t*)fc.mTriMeshData + 16u);
            float4* posPtr = fc.mPosition_InvMass;
            float4* velPtr = fc.mVelocity_InvMass;
            float4* restPtr = fc.mRestPosition;
            float4* snapPtr = fc.mPrevPositionInContactOffset;
            uint4* triPtr = fc.mTriangleVertexIndices;
#endif
            const uint nbTris = fc.mNbTriangles;
            const float filterDist = fc.mSelfCollisionFilterDistance;
            const float filterDistSq = filterDist * filterDist;
            const float rContact = 2.0f * max(info.x, 1.0e-4f);
            const float baseQuery = info.z;
            const float selfQuery = fastLeafOnly ? max(baseQuery, rContact + 0.45f * info.w) : baseQuery;
            const float selfQuerySq = selfQuery * selfQuery;
            const bool speculativeSelf = (selfQuerySq > max(1.96f * filterDistSq, 1.0e-8f));
            const bool useSnapNormal = (bv32PadScale < 0.0f) && (info.w <= 8.0f * rContact);
#if PXG_WGSL
            const bool hasRest = (restPtr != 0u);
#else
            const bool hasRest = (restPtr != (float4*)0);
#endif
            const uint clothMask = clothId << 20u;

            const uint nodeIdx0 = leafKey0 >> 5u;
            const uint slot0 = leafKey0 & 31u;
#if PXG_WGSL
            const uint node0Off = bv32Nodes + nodeIdx0 * 1168u;
            const uint leafData0 = pxgArenaU(node0Off + 1024u + slot0 * 4u);
            const uint nbPrims0 = (leafData0 >> 1u) & 63u;
            const uint primStart0 = leafData0 >> 7u;
#else
            PxgBV32DataPacked* node0 = &bv32Nodes[nodeIdx0];
            const uint leafData0 = node0->mData[slot0];
            const uint nbPrims0 = (leafData0 >> 1u) & 63u;
            const uint primStart0 = leafData0 >> 7u;
#endif

            const uint t0 = primStart0 + tid;
            const bool hasT0 = (tid < nbPrims0) && (t0 < nbTris);
            const bool refreshT0 = (sourceMask & (1u << tid)) != 0u;
            uint4 tv0 = uint4(0u, 0u, 0u, 0u);
            float3 p0_0 = float3(0.0f, 0.0f, 0.0f);
            float3 p0_1 = float3(0.0f, 0.0f, 0.0f);
            float3 p0_2 = float3(0.0f, 0.0f, 0.0f);
            float3 rawBMin0 = float3(0.0f, 0.0f, 0.0f);
            float3 rawBMax0 = float3(0.0f, 0.0f, 0.0f);
            if (hasT0)
            {
#if PXG_WGSL
                tv0 = pxgArenaLdUint4(triPtr + t0 * 16u);
                p0_0 = pxgArenaLdFloat4(posPtr + tv0.x * 16u).xyz;
                p0_1 = pxgArenaLdFloat4(posPtr + tv0.y * 16u).xyz;
                p0_2 = pxgArenaLdFloat4(posPtr + tv0.z * 16u).xyz;
#else
                tv0 = triPtr[t0];
                p0_0 = posPtr[tv0.x].xyz;
                p0_1 = posPtr[tv0.y].xyz;
                p0_2 = posPtr[tv0.z].xyz;
#endif
                rawBMin0 = min(p0_0, min(p0_1, p0_2));
                rawBMax0 = max(p0_0, max(p0_1, p0_2));
            }

            // Reuse otherwise idle source lanes across target triangles in sparse leaf pairs.
            const uint escapedCount = countbits(sourceMask);
            const uint lanesPerSource = 1u << uint(firstbithigh(32u / max(escapedCount, 1u)));
            sSourceTriangles[tid].vertices = tv0;
            sSourceTriangles[tid].p0 = p0_0;
            sSourceTriangles[tid].p1 = p0_1;
            sSourceTriangles[tid].p2 = p0_2;
            sSourceTriangles[tid].minimum = rawBMin0;
            sSourceTriangles[tid].maximum = rawBMax0;
            if (refreshT0 && lanesPerSource > 1u)
                sEscapedLane[countbits(sourceMask & ((1u << tid) - 1u))] = tid;
            GroupMemoryBarrierWithGroupSync();

            float3 leafMin0 = float3(0.0f, 0.0f, 0.0f);
            float3 leafMax0 = float3(0.0f, 0.0f, 0.0f);
            float3 qMin0 = float3(0.0f, 0.0f, 0.0f);
            float3 qMax0 = float3(0.0f, 0.0f, 0.0f);
            float leafPad0 = 0.0f;
            float bv32Pad = 0.0f;
#if PXG_WGSL
            const bool useLiveLeafBox = pxgWgUniformB(bv32PadScale > 0.0f);
#else
            const bool useLiveLeafBox = (bv32PadScale > 0.0f);
#endif
            if (useLiveLeafBox)
            {
                sT1_bMin[tid] = hasT0 && refreshT0 ? rawBMin0 : float3(1.0e30f, 1.0e30f, 1.0e30f);
                sT1_bMax[tid] = hasT0 && refreshT0 ? rawBMax0 : float3(-1.0e30f, -1.0e30f, -1.0e30f);
                GroupMemoryBarrierWithGroupSync();
                if (tid < 8u)
                {
                    sT1_bMin[tid] = min(min(sT1_bMin[tid], sT1_bMin[tid + 8u]), min(sT1_bMin[tid + 16u], sT1_bMin[tid + 24u]));
                    sT1_bMax[tid] = max(max(sT1_bMax[tid], sT1_bMax[tid + 8u]), max(sT1_bMax[tid + 16u], sT1_bMax[tid + 24u]));
                }
                GroupMemoryBarrierWithGroupSync();
                if (tid == 0u)
                {
                    float3 mn0 = sT1_bMin[0];
                    float3 mx0 = sT1_bMax[0];
                    for (uint k = 1u; k < 8u; ++k)
                    {
                        mn0 = min(mn0, sT1_bMin[k]);
                        mx0 = max(mx0, sT1_bMax[k]);
                    }
                    sT1_bMin[0] = mn0;
                    sT1_bMax[0] = mx0;
                }
                GroupMemoryBarrierWithGroupSync();
                leafMin0 = sT1_bMin[0];
                leafMax0 = sT1_bMax[0];
                bv32Pad = fastLeafOnly
                    ? max(0.5f * rContact, 0.50f * info.w - 0.70f * max(baseQuery - rContact, 0.0f) + 0.5f * rContact)
                    : (info.w * bv32PadScale + rContact);
                const float qPad = selfQuery + bv32Pad;
                qMin0 = leafMin0 - float3(qPad, qPad, qPad);
                qMax0 = leafMax0 + float3(qPad, qPad, qPad);
            }
            else
            {
#if PXG_WGSL
                const float4 lm0 = pxgArenaLdFloat4(node0Off + slot0 * 16u);
                const float3 lx0 = pxgArenaLdFloat4(node0Off + 512u + slot0 * 16u).xyz;
#else
                const float4 lm0 = float4(node0->mMin[slot0].x, node0->mMin[slot0].y, node0->mMin[slot0].z, node0->mMin[slot0].w);
                const float3 lx0 = float3(node0->mMax[slot0].x, node0->mMax[slot0].y, node0->mMax[slot0].z);
#endif
                if (useSnapNormal)
                {
                    leafPad0 = max(lm0.w, 0.0f);
                    qMin0 = lm0.xyz;
                    qMax0 = lx0;
                    leafMin0 = qMin0 + float3(leafPad0, leafPad0, leafPad0);
                    leafMax0 = qMax0 - float3(leafPad0, leafPad0, leafPad0);
                }
                else
                {
                    leafMin0 = lm0.xyz;
                    leafMax0 = lx0;
                    qMin0 = leafMin0 - float3(selfQuery, selfQuery, selfQuery);
                    qMax0 = leafMax0 + float3(selfQuery, selfQuery, selfQuery);
                }
            }

            if (tid == 0u)
                sDfsTop = 0u;
            uint curEnc = 0u;
            GroupMemoryBarrierWithGroupSync();

            bool keepGoing = true;
            while (keepGoing)
            {
                uint nextVal = 0xffffffffu;
                if ((curEnc & 1u) == 0u)
                {
                    const uint nodeIdx = curEnc >> 6u;
                    bool isHit = false;
                    uint hitEnc = 0xffffffffu;
#if PXG_WGSL
                    const uint nodeOff = bv32Nodes + nodeIdx * 1168u;
                    const uint nbChildren = pxgArenaU(nodeOff + 1152u);
                    if (tid < nbChildren)
                    {
                        const float3 mn = pxgArenaLdFloat4(nodeOff + tid * 16u).xyz;
                        const float3 mx = pxgArenaLdFloat4(nodeOff + 512u + tid * 16u).xyz;
                        if (!(mn.x > qMax0.x || qMin0.x > mx.x || mn.y > qMax0.y || qMin0.y > mx.y || mn.z > qMax0.z || qMin0.z > mx.z))
                        {
                            const uint childData = pxgArenaU(nodeOff + 1024u + tid * 4u);
                            if ((childData & 1u) != 0u)
                            {
                                const uint leafKey1 = (nodeIdx << 5u) | tid;
                                const bool keepLeafPair = fastLeafOnly || (leafKey1 == leafKey0) ||
                                    ((leafKey1 < leafKey0) ? (((leafKey0 ^ leafKey1) & 1u) == 0u) : (((leafKey0 ^ leafKey1) & 1u) != 0u));
                                if (keepLeafPair)
                                {
                                    hitEnc = (leafKey1 << 1u) | 1u;
                                    isHit = true;
                                }
                            }
                            else
                            {
                                hitEnc = (childData >> 11u) << 6u;
                                isHit = true;
                            }
                        }
                    }
#else
                    PxgBV32DataPacked* node = &bv32Nodes[nodeIdx];
                    const uint nbChildren = node->mNbNodes;
                    if (tid < nbChildren)
                    {
                        const float3 mn = float3(node->mMin[tid].x, node->mMin[tid].y, node->mMin[tid].z);
                        const float3 mx = float3(node->mMax[tid].x, node->mMax[tid].y, node->mMax[tid].z);
                        if (!(mn.x > qMax0.x || qMin0.x > mx.x || mn.y > qMax0.y || qMin0.y > mx.y || mn.z > qMax0.z || qMin0.z > mx.z))
                        {
                            const uint childData = node->mData[tid];
                            if ((childData & 1u) != 0u)
                            {
                                const uint leafKey1 = (nodeIdx << 5u) | tid;
                                const bool keepLeafPair = fastLeafOnly || (leafKey1 == leafKey0) ||
                                    ((leafKey1 < leafKey0) ? (((leafKey0 ^ leafKey1) & 1u) == 0u) : (((leafKey0 ^ leafKey1) & 1u) != 0u));
                                if (keepLeafPair)
                                {
                                    hitEnc = (leafKey1 << 1u) | 1u;
                                    isHit = true;
                                }
                            }
                            else
                            {
                                hitEnc = (childData >> 11u) << 6u;
                                isHit = true;
                            }
                        }
                    }
#endif
                    const uint hitMask = pxgBallot(isHit);
                    const uint firstLane = (hitMask != 0u) ? uint(firstbitlow(hitMask)) : 0u;
                    const uint firstEnc = pxgShfl(hitEnc, firstLane);

                    if (tid == 0u)
                    {
                        if (hitMask != 0u)
                        {
                            const uint remMask = hitMask & (hitMask - 1u);
                            if (remMask != 0u && sDfsTop < OGC_DFS_STACK_CAP)
                            {
                                sDfsStack[sDfsTop] = uint2(nodeIdx, remMask);
                                sDfsTop += 1u;
                            }
                            nextVal = firstEnc;
                        }
                        else if (sDfsTop > 0u)
                        {
                            sDfsTop -= 1u;
                            const uint2 top = sDfsStack[sDfsTop];
                            const uint popChild = uint(firstbitlow(top.y));
                            const uint nextRem = top.y & (top.y - 1u);
                            if (nextRem != 0u)
                            {
                                sDfsStack[sDfsTop] = uint2(top.x, nextRem);
                                sDfsTop += 1u;
                            }
#if PXG_WGSL
                            const uint popData = pxgArenaU(bv32Nodes + top.x * 1168u + 1024u + popChild * 4u);
#else
                            const uint popData = bv32Nodes[top.x].mData[popChild];
#endif
                            nextVal = ((popData & 1u) != 0u)
                                ? ((((top.x << 5u) | popChild) << 1u) | 1u)
                                : ((popData >> 11u) << 6u);
                        }
                    }
                }
                else
                {
                    const uint leafKey1 = curEnc >> 1u;
                    const bool sameLeaf = (leafKey1 == leafKey0);
                    const uint nodeIdx1 = leafKey1 >> 5u;
                    const uint slot1 = leafKey1 & 31u;
#if PXG_WGSL
                    const uint leafData1 = pxgArenaU(bv32Nodes + nodeIdx1 * 1168u + 1024u + slot1 * 4u);
#else
                    const uint leafData1 = bv32Nodes[nodeIdx1].mData[slot1];
#endif
                    const uint nbPrims1 = (leafData1 >> 1u) & 63u;
                    const uint primStart1 = leafData1 >> 7u;

                    float pairQuery = selfQuery;
                    if (useSnapNormal)
                    {
                        float leafPad1 = leafPad0;
                        if (!sameLeaf)
                        {
#if PXG_WGSL
                            leafPad1 = max(pxgArenaF(bv32Nodes + nodeIdx1 * 1168u + slot1 * 16u + 12u), 0.0f);
#else
                            leafPad1 = max(bv32Nodes[nodeIdx1].mMin[slot1].w, 0.0f);
#endif
                        }
                        pairQuery = max(leafPad0 + leafPad1, rContact);
                    }
                    const float pairQuerySq = pairQuery * pairQuery;
                    const bool speculativePair = (pairQuerySq > max(1.96f * filterDistSq, 1.0e-8f));

                    uint nbHit1 = 0u;

                    if (sameLeaf)
                    {
                        sT1_v[tid] = tv0;
                        sT1_p0[tid] = p0_0;
                        sT1_p1[tid] = p0_1;
                        sT1_p2[tid] = p0_2;
                        sT1_bMin[tid] = rawBMin0;
                        sT1_bMax[tid] = rawBMax0;
                        nbHit1 = min(nbPrims0, nbTris - primStart0);
                    }
                    else
                    {
                        const uint t1 = primStart1 + tid;
                        const bool validT1 = (tid < nbPrims1 && t1 < nbTris);
                        uint4 tv1L = uint4(0u, 0u, 0u, 0u);
                        float3 q0 = float3(0.0f, 0.0f, 0.0f);
                        float3 q1 = float3(0.0f, 0.0f, 0.0f);
                        float3 q2 = float3(0.0f, 0.0f, 0.0f);
                        float3 qbMin = float3(0.0f, 0.0f, 0.0f);
                        float3 qbMax = float3(0.0f, 0.0f, 0.0f);
                        bool t1Hit = false;
                        if (validT1)
                        {
#if PXG_WGSL
                            tv1L = pxgArenaLdUint4(triPtr + t1 * 16u);
                            q0 = pxgArenaLdFloat4(posPtr + tv1L.x * 16u).xyz;
                            q1 = pxgArenaLdFloat4(posPtr + tv1L.y * 16u).xyz;
                            q2 = pxgArenaLdFloat4(posPtr + tv1L.z * 16u).xyz;
#else
                            tv1L = triPtr[t1];
                            q0 = posPtr[tv1L.x].xyz;
                            q1 = posPtr[tv1L.y].xyz;
                            q2 = posPtr[tv1L.z].xyz;
#endif
                            qbMin = min(q0, min(q1, q2));
                            qbMax = max(q0, max(q1, q2));
                            const float3 lGap = max(float3(0.0f, 0.0f, 0.0f), max(leafMin0 - qbMax, qbMin - leafMax0));
                            t1Hit = (dot(lGap, lGap) < pairQuerySq);
                        }
                        const uint hitMask1 = pxgBallot(t1Hit);
                        nbHit1 = countbits(hitMask1);
                        if (t1Hit)
                        {
                            const uint dst = countbits(hitMask1 & ((1u << tid) - 1u));
                            sT1_v[dst] = tv1L;
                            sT1_p0[dst] = q0;
                            sT1_p1[dst] = q1;
                            sT1_p2[dst] = q2;
                            sT1_bMin[dst] = qbMin;
                            sT1_bMax[dst] = qbMax;
                        }
                    }
                    GroupMemoryBarrierWithGroupSync();

                    const bool split = !sameLeaf && lanesPerSource > 1u;
                    const uint sourceIndex = split ? tid / lanesPerSource : tid;
                    const bool hasSource = split ? sourceIndex < escapedCount : hasT0 && (sameLeaf || refreshT0);
                    if (hasSource && nbHit1 > 0u)
                    {
                        const uint lane = split ? sEscapedLane[sourceIndex] : tid;
                        const OgcLeafTriangle src = sSourceTriangles[lane];
                        const uint auth0 = src.vertices.w;
                        const bool hasVert0Auth = (auth0 & (0x7u << 11u)) != 0u;
                        const bool hasEdge0Auth = (auth0 & 7u) != 0u;
                        const uint jEnd = sameLeaf ? tid : nbHit1;
                        const uint strideJ = split ? lanesPerSource : 1u;
                        for (uint j = tid % strideJ; j < jEnd; j += strideJ)
                        {
                            if (sameLeaf && !refreshT0 && (sourceMask & (1u << j)) == 0u)
                                continue;
                            const float3 b1Min = sT1_bMin[j];
                            const float3 b1Max = sT1_bMax[j];
                            const float3 bGap = max(float3(0.0f, 0.0f, 0.0f), max(src.minimum - b1Max, b1Min - src.maximum));
                            if (dot(bGap, bGap) >= pairQuerySq)
                                continue;

                            const uint4 tv1 = sT1_v[j];
                            const uint auth1 = tv1.w;
                            const float3 p1_0 = sT1_p0[j];
                            const float3 p1_1 = sT1_p1[j];
                            const float3 p1_2 = sT1_p2[j];

                            // 1. Forward VT: active vertices of t0 vs triangle t1
                            if (hasVert0Auth)
                            {
                                for (uint k = 0u; k < 3u; ++k)
                                {
                                    if ((auth0 & (1u << (11u + k))) == 0u)
                                        continue;
                                    const uint v = (k == 0u) ? src.vertices.x : ((k == 1u) ? src.vertices.y : src.vertices.z);
                                    if (v == tv1.x || v == tv1.y || v == tv1.z)
                                        continue;
                                    const float3 pv = (k == 0u) ? src.p0 : ((k == 1u) ? src.p1 : src.p2);
                                    const float3 pGap = max(float3(0.0f, 0.0f, 0.0f), max(b1Min - pv, pv - b1Max));
                                    if (dot(pGap, pGap) >= pairQuerySq)
                                        continue;

                                    float wA = 0.0f, wB = 0.0f, wC = 0.0f;
                                    const float3 cp = avbdClosestPtTriangle(pv, p1_0, p1_1, p1_2, wA, wB, wC);
                                    const float3 gapVec = pv - cp;
                                    const float distSq = dot(gapVec, gapVec);
                                    if (distSq >= pairQuerySq)
                                        continue;

                                    if (hasRest)
                                    {
#if PXG_WGSL
                                        const float3 rv = pxgArenaLdFloat4(restPtr + v * 16u).xyz;
                                        const float3 rA = pxgArenaLdFloat4(restPtr + tv1.x * 16u).xyz;
                                        const float3 rB = pxgArenaLdFloat4(restPtr + tv1.y * 16u).xyz;
                                        const float3 rC = pxgArenaLdFloat4(restPtr + tv1.z * 16u).xyz;
#else
                                        const float3 rv = restPtr[v].xyz;
                                        const float3 rA = restPtr[tv1.x].xyz;
                                        const float3 rB = restPtr[tv1.y].xyz;
                                        const float3 rC = restPtr[tv1.z].xyz;
#endif
                                        const float3 rd0 = rA - rv;
                                        const float3 rd1 = rB - rv;
                                        const float3 rd2 = rC - rv;
                                        if (!(min(min(dot(rd0, rd0), dot(rd1, rd1)), dot(rd2, rd2)) > filterDistSq))
                                            continue;
                                        if (speculativePair && distSq > 2.25f * filterDistSq)
                                        {
                                            const float3 rClosest = rA * wA + rB * wB + rC * wC;
                                            const float3 rDiff = rv - rClosest;
                                            const float matRestSq = dot(rDiff, rDiff);
                                            const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.90f : 0.65f;
                                            if (!(distSq < ratioCap * matRestSq))
                                                continue;
                                        }
                                        const float3 r1Min = min(rA, min(rB, rC));
                                        const float3 r1Max = max(rA, max(rB, rC));
                                        const float3 rBoxGap = max(float3(0.0f, 0.0f, 0.0f), max(r1Min - rv, rv - r1Max));
                                        if (dot(rBoxGap, rBoxGap) <= filterDistSq)
                                        {
                                            float rwA = 0.0f, rwB = 0.0f, rwC = 0.0f;
                                            const float3 rCp = avbdClosestPtTriangle(rv, rA, rB, rC, rwA, rwB, rwC);
                                            const float3 rGap = rv - rCp;
                                            if (!(dot(rGap, rGap) > filterDistSq))
                                                continue;
                                        }
                                    }

                                    const uint4 packV = uint4(clothMask | v, clothMask | tv1.x, clothMask | tv1.y, clothMask | tv1.z);
                                    const float4 w = float4(1.0f, -wA, -wB, -wC);
                                    ogcEmitSelfPair(packV, w, gapVec, distSq, pv, p1_0, p1_1, p1_2, false, fastLeafOnly, useSnapNormal,
                                        rContact, pairQuery, epochDt, velPtr, snapPtr, ogcPairVerts, ogcPairNormalRadius,
#if !PXG_WGSL
                                        ogcPairCounts,
#endif
                                        maxOgcPairs);
                                }
                            }

                            // 2. Reverse VT: active vertices of t1 vs triangle t0
                            if ((auth1 & (0x7u << 11u)) != 0u)
                            {
                                for (uint k = 0u; k < 3u; ++k)
                                {
                                    if ((auth1 & (1u << (11u + k))) == 0u)
                                        continue;
                                    const uint v = (k == 0u) ? tv1.x : ((k == 1u) ? tv1.y : tv1.z);
                                    if (v == src.vertices.x || v == src.vertices.y || v == src.vertices.z)
                                        continue;
                                    const float3 pv = (k == 0u) ? p1_0 : ((k == 1u) ? p1_1 : p1_2);
                                    const float3 pGap = max(float3(0.0f, 0.0f, 0.0f), max(src.minimum - pv, pv - src.maximum));
                                    if (dot(pGap, pGap) >= pairQuerySq)
                                        continue;

                                    float wA = 0.0f, wB = 0.0f, wC = 0.0f;
                                    const float3 cp = avbdClosestPtTriangle(pv, src.p0, src.p1, src.p2, wA, wB, wC);
                                    const float3 gapVec = pv - cp;
                                    const float distSq = dot(gapVec, gapVec);
                                    if (distSq >= pairQuerySq)
                                        continue;

                                    if (hasRest)
                                    {
#if PXG_WGSL
                                        const float3 rv = pxgArenaLdFloat4(restPtr + v * 16u).xyz;
                                        const float3 rA = pxgArenaLdFloat4(restPtr + src.vertices.x * 16u).xyz;
                                        const float3 rB = pxgArenaLdFloat4(restPtr + src.vertices.y * 16u).xyz;
                                        const float3 rC = pxgArenaLdFloat4(restPtr + src.vertices.z * 16u).xyz;
#else
                                        const float3 rv = restPtr[v].xyz;
                                        const float3 rA = restPtr[src.vertices.x].xyz;
                                        const float3 rB = restPtr[src.vertices.y].xyz;
                                        const float3 rC = restPtr[src.vertices.z].xyz;
#endif
                                        const float3 rd0 = rA - rv;
                                        const float3 rd1 = rB - rv;
                                        const float3 rd2 = rC - rv;
                                        if (!(min(min(dot(rd0, rd0), dot(rd1, rd1)), dot(rd2, rd2)) > filterDistSq))
                                            continue;
                                        if (speculativePair && distSq > 2.25f * filterDistSq)
                                        {
                                            const float3 rClosest = rA * wA + rB * wB + rC * wC;
                                            const float3 rDiff = rv - rClosest;
                                            const float matRestSq = dot(rDiff, rDiff);
                                            const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.90f : 0.65f;
                                            if (!(distSq < ratioCap * matRestSq))
                                                continue;
                                        }
                                        const float3 r0Min = min(rA, min(rB, rC));
                                        const float3 r0Max = max(rA, max(rB, rC));
                                        const float3 rBoxGap = max(float3(0.0f, 0.0f, 0.0f), max(r0Min - rv, rv - r0Max));
                                        if (dot(rBoxGap, rBoxGap) <= filterDistSq)
                                        {
                                            float rwA = 0.0f, rwB = 0.0f, rwC = 0.0f;
                                            const float3 rCp = avbdClosestPtTriangle(rv, rA, rB, rC, rwA, rwB, rwC);
                                            const float3 rGap = rv - rCp;
                                            if (!(dot(rGap, rGap) > filterDistSq))
                                                continue;
                                        }
                                    }

                                    const uint4 packV = uint4(clothMask | v, clothMask | src.vertices.x, clothMask | src.vertices.y, clothMask | src.vertices.z);
                                    const float4 w = float4(1.0f, -wA, -wB, -wC);
                                    ogcEmitSelfPair(packV, w, gapVec, distSq, pv, src.p0, src.p1, src.p2, false, fastLeafOnly, useSnapNormal,
                                        rContact, pairQuery, epochDt, velPtr, snapPtr, ogcPairVerts, ogcPairNormalRadius,
#if !PXG_WGSL
                                        ogcPairCounts,
#endif
                                        maxOgcPairs);
                                }
                            }

                            // 3. Edge-Edge: active edges of t0 vs active edges of t1
                            if (hasEdge0Auth && ((auth1 & 7u) != 0u))
                            {
                                for (uint e0 = 0u; e0 < 3u; ++e0)
                                {
                                    if ((auth0 & (1u << e0)) == 0u)
                                        continue;
                                    const uint e0_v0 = (e0 == 0u) ? src.vertices.x : ((e0 == 1u) ? src.vertices.y : src.vertices.z);
                                    const uint e0_v1 = (e0 == 0u) ? src.vertices.y : ((e0 == 1u) ? src.vertices.z : src.vertices.x);
                                    const float3 e0_p0 = (e0 == 0u) ? src.p0 : ((e0 == 1u) ? src.p1 : src.p2);
                                    const float3 e0_p1 = (e0 == 0u) ? src.p1 : ((e0 == 1u) ? src.p2 : src.p0);
                                    const float3 e0Min = min(e0_p0, e0_p1);
                                    const float3 e0Max = max(e0_p0, e0_p1);
                                    const float3 e0B1Gap = max(float3(0.0f, 0.0f, 0.0f), max(b1Min - e0Max, e0Min - b1Max));
                                    if (dot(e0B1Gap, e0B1Gap) >= pairQuerySq)
                                        continue;

                                    for (uint e1 = 0u; e1 < 3u; ++e1)
                                    {
                                        if ((auth1 & (1u << e1)) == 0u)
                                            continue;
                                        const uint e1_v0 = (e1 == 0u) ? tv1.x : ((e1 == 1u) ? tv1.y : tv1.z);
                                        const uint e1_v1 = (e1 == 0u) ? tv1.y : ((e1 == 1u) ? tv1.z : tv1.x);
                                        if (e0_v0 == e1_v0 || e0_v0 == e1_v1 || e0_v1 == e1_v0 || e0_v1 == e1_v1)
                                            continue;
                                        const float3 e1_p0 = (e1 == 0u) ? p1_0 : ((e1 == 1u) ? p1_1 : p1_2);
                                        const float3 e1_p1 = (e1 == 0u) ? p1_1 : ((e1 == 1u) ? p1_2 : p1_0);
                                        const float3 e1Min = min(e1_p0, e1_p1);
                                        const float3 e1Max = max(e1_p0, e1_p1);
                                        const float3 eGap = max(float3(0.0f, 0.0f, 0.0f), max(e1Min - e0Max, e0Min - e1Max));
                                        if (dot(eGap, eGap) >= pairQuerySq)
                                            continue;

                                        float s = 0.0f, t = 0.0f, distSq = 0.0f;
                                        if (!ogcClosestPtLineLine(e0_p0, e0_p1, e1_p0, e1_p1, pairQuerySq, s, t, distSq))
                                            continue;
                                        if (distSq >= pairQuerySq)
                                            continue;

                                        if (hasRest)
                                        {
#if PXG_WGSL
                                            const float3 er0_0 = pxgArenaLdFloat4(restPtr + e0_v0 * 16u).xyz;
                                            const float3 er0_1 = pxgArenaLdFloat4(restPtr + e0_v1 * 16u).xyz;
                                            const float3 er1_0 = pxgArenaLdFloat4(restPtr + e1_v0 * 16u).xyz;
                                            const float3 er1_1 = pxgArenaLdFloat4(restPtr + e1_v1 * 16u).xyz;
#else
                                            const float3 er0_0 = restPtr[e0_v0].xyz;
                                            const float3 er0_1 = restPtr[e0_v1].xyz;
                                            const float3 er1_0 = restPtr[e1_v0].xyz;
                                            const float3 er1_1 = restPtr[e1_v1].xyz;
#endif
                                            const float3 rd0 = er0_0 - er1_0;
                                            const float3 rd1 = er0_0 - er1_1;
                                            const float3 rd2 = er0_1 - er1_0;
                                            const float3 rd3 = er0_1 - er1_1;
                                            const float tempRestSq = min(min(dot(rd0, rd0), dot(rd1, rd1)), min(dot(rd2, rd2), dot(rd3, rd3)));
                                            if (!(tempRestSq > filterDistSq))
                                                continue;
                                            if (speculativePair && distSq > 2.25f * filterDistSq)
                                            {
                                                const float3 rp0 = er0_0 + (er0_1 - er0_0) * s;
                                                const float3 rp1 = er1_0 + (er1_1 - er1_0) * t;
                                                const float3 rDiff = rp0 - rp1;
                                                const float matRestSq = dot(rDiff, rDiff);
                                                const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.90f : 0.65f;
                                                if (!(distSq < ratioCap * matRestSq))
                                                    continue;
                                            }
                                            const float3 re0Min = min(er0_0, er0_1);
                                            const float3 re0Max = max(er0_0, er0_1);
                                            const float3 re1Min = min(er1_0, er1_1);
                                            const float3 re1Max = max(er1_0, er1_1);
                                            const float3 reBoxGap = max(float3(0.0f, 0.0f, 0.0f), max(re1Min - re0Max, re0Min - re1Max));
                                            if (dot(reBoxGap, reBoxGap) <= filterDistSq)
                                            {
                                                if (!(ogcExactRestDistSqEdge(er0_0, er0_1, er1_0, er1_1) > filterDistSq))
                                                    continue;
                                            }
                                        }

                                        const float4 w = float4(1.0f - s, s, -(1.0f - t), -t);
                                        const float3 gapVec = e0_p0 * w.x + e0_p1 * w.y + e1_p0 * w.z + e1_p1 * w.w;
                                        const uint4 packV = uint4(clothMask | e0_v0, clothMask | e0_v1, clothMask | e1_v0, (1u << 31u) | (clothMask | e1_v1));
                                        ogcEmitSelfPair(packV, w, gapVec, distSq, e0_p0, e0_p1, e1_p0, e1_p1, true, fastLeafOnly, useSnapNormal,
                                            rContact, pairQuery, epochDt, velPtr, snapPtr, ogcPairVerts, ogcPairNormalRadius,
#if !PXG_WGSL
                                            ogcPairCounts,
#endif
                                            maxOgcPairs);
                                    }
                                }
                            }
                        }
                    }
                    if (tid == 0u && sDfsTop > 0u)
                    {
                        sDfsTop -= 1u;
                        const uint2 top = sDfsStack[sDfsTop];
                        const uint popChild = uint(firstbitlow(top.y));
                        const uint nextRem = top.y & (top.y - 1u);
                        if (nextRem != 0u)
                        {
                            sDfsStack[sDfsTop] = uint2(top.x, nextRem);
                            sDfsTop += 1u;
                        }
#if PXG_WGSL
                        const uint popData = pxgArenaU(bv32Nodes + top.x * 1168u + 1024u + popChild * 4u);
#else
                        const uint popData = bv32Nodes[top.x].mData[popChild];
#endif
                        nextVal = ((popData & 1u) != 0u)
                            ? ((((top.x << 5u) | popChild) << 1u) | 1u)
                            : ((popData >> 11u) << 6u);
                    }
                }
#if PXG_WGSL
                curEnc = pxgWgUniform(nextVal);
#else
                if (tid == 0u)
                    sLeafCurNode = nextVal;
                GroupMemoryBarrierWithGroupSync();
                curEnc = sLeafCurNode;
#endif
                keepGoing = (curEnc != 0xffffffffu);
            }
        }
    }
}

// The predictor and shell commit share the separation measured at substep start.
// Evaluate each hinge with ordinary reads. Only folded hinges scatter a
// finite bound into the per-vertex minimum in the following dispatch.
float ogcHingeSeparationSq(uint4 v, float filter,
#if PXG_WGSL
    uint pos, uint rest)
#else
    float4* pos, float4* rest)
#endif
{
#if PXG_WGSL
    const float3 a = pxgArenaLdFloat4(pos + v.x * 16u).xyz, b = pxgArenaLdFloat4(pos + v.y * 16u).xyz;
    const float3 c = pxgArenaLdFloat4(pos + v.z * 16u).xyz, d = pxgArenaLdFloat4(pos + v.w * 16u).xyz;
#else
    const float3 a = pos[v.x].xyz, b = pos[v.y].xyz;
    const float3 c = pos[v.z].xyz, d = pos[v.w].xyz;
#endif
    const float3 axis = d - c;
    if (dot(cross(a-c, axis), cross(b-c, axis)) <= 0.0f) return AVBD_FLT_MAX;

    float sep0 = ogcExactRestDistSqEdge(a,c,b,d);
    float sep1 = ogcExactRestDistSqEdge(a,d,b,c);
#if PXG_WGSL
    if (rest != 0u && filter > 0.0f)
    {
        const float3 ra = pxgArenaLdFloat4(rest + v.x * 16u).xyz, rb = pxgArenaLdFloat4(rest + v.y * 16u).xyz;
        const float3 rc = pxgArenaLdFloat4(rest + v.z * 16u).xyz, rd = pxgArenaLdFloat4(rest + v.w * 16u).xyz;
#else
    if (rest != (float4*)0 && filter > 0.0f)
    {
        const float3 ra = rest[v.x].xyz, rb = rest[v.y].xyz;
        const float3 rc = rest[v.z].xyz, rd = rest[v.w].xyz;
#endif
        const float filterSq = filter * filter;
        if (ogcExactRestDistSqEdge(ra,rc,rb,rd) <= filterSq) sep0 = 3.4028234e38f;
        if (ogcExactRestDistSqEdge(ra,rd,rb,rc) <= filterSq) sep1 = 3.4028234e38f;
    }
    return min(sep0, sep1);
}

#if PXG_WGSL
uint4 ogcHingeVertices(uint fc, uint h)
{
    const uint shared = pxgArenaU(fc + 336u);
    return h < shared ? pxgArenaLdUint4(pxgArenaU(fc + 112u) + h * 16u) :
        pxgArenaLdUint4(pxgArenaU(fc + 120u) + (h - shared) * 16u);
}
#else
uint4 ogcHingeVertices(PxgFEMCloth* fc, uint h)
{
    return h < fc->mNbSharedTrianglePairs ? fc->mOrderedSharedTrianglePairVertexIndices[h] :
        fc->mOrderedNonSharedTrianglePairVertexIndices[h - fc->mNbSharedTrianglePairs];
}
#endif

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcShellBoundsLaunch(uint3 tid : SV_DispatchThreadID, uint3 group : SV_GroupID,
#if PXG_WGSL
    uint cloths, uint active, uint hingeBounds)
#else
    PxgFEMCloth* cloths, uint* active, uint* hingeBounds)
#endif
{
#if PXG_WGSL
    const uint id = pxgArenaU(active + group.y * 4u);
    const uint fc = cloths + id * 400u;
    const uint count = pxgArenaU(fc + 332u);
    const uint offset = pxgArenaU(hingeBounds + id * 4u);
    const bool enabled = (pxgArenaLdU8(fc + 377u) & PXG_OGC_DISABLE_SELF_COLLISION) == 0u &&
        (pxgArenaLdU16(fc + 378u) & 4u) != 0u;
    const float separationSq = (tid.x < count && enabled) ? ogcHingeSeparationSq(ogcHingeVertices(fc, tid.x),
        pxgArenaF(fc + 312u), pxgArenaU(fc + 16u), pxgArenaU(fc + 24u)) : AVBD_FLT_MAX;
#else
    const uint id = active[group.y];
    PxgFEMCloth* fc = &cloths[id];
    const uint count = fc->mNbTrianglePairs;
    const uint offset = hingeBounds[id];
    const bool enabled = (uint(fc->mBodyFlags) & PXG_OGC_DISABLE_SELF_COLLISION) == 0u &&
        (uint(fc->mSurfaceFlags) & 4u) != 0u;
    const float separationSq = (tid.x < count && enabled) ? ogcHingeSeparationSq(ogcHingeVertices(fc, tid.x),
        fc->mSelfCollisionFilterDistance, fc->mPosition_InvMass, fc->mRestPosition) : AVBD_FLT_MAX;
#endif
    // Each warp owns a mask word. Unset bits need no distance write or atomic reduction.
    const bool folded = separationSq < AVBD_FLT_MAX;
    const uint mask = pxgBallot(folded);
    const uint maskWords = (count + 31u) / 32u;
#if PXG_WGSL
    if ((tid.x & 31u) == 0u && group.x < maskWords)
        pxgArenaSetU(hingeBounds + (offset + group.x) * 4u, mask);
    if (folded)
        pxgArenaSetF(hingeBounds + (offset + maskWords + tid.x) * 4u, separationSq);
#else
    if ((tid.x & 31u) == 0u && group.x < maskWords)
        hingeBounds[offset + group.x] = mask;
    if (folded)
        hingeBounds[offset + maskWords + tid.x] = asuint(separationSq);
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_ogcReduceShellBoundsLaunch(uint3 tid : SV_DispatchThreadID, uint3 group : SV_GroupID,
#if PXG_WGSL
    uint cloths, uint active, uint bases, uint hingeBounds, uint bounds, float dt, uint motionStride)
#else
    PxgFEMCloth* cloths, uint* active, uint* bases, uint* hingeBounds, uint* bounds, float dt, uint motionStride)
#endif
{
#if PXG_WGSL
    const uint id = pxgArenaU(active + 4u * group.y);
    const uint fc = cloths + 400u * id;
    const uint count = pxgArenaU(fc + 332u);
    const uint offset = pxgArenaU(hingeBounds + id * 4u);
    const uint base = pxgArenaU(bases + 4u * id);
#else
    const uint id = active[group.y];
    PxgFEMCloth* fc = &cloths[id];
    const uint count = fc->mNbTrianglePairs;
    const uint offset = hingeBounds[id];
    const uint base = bases[id];
#endif
    const uint maskWords = (count + 31u) / 32u;
    if (tid.x >= maskWords) return;
#if PXG_WGSL
    uint mask = pxgArenaU(hingeBounds + (offset + tid.x) * 4u);
#else
    uint mask = hingeBounds[offset + tid.x];
#endif
    while (mask != 0u)
    {
        const uint h = tid.x * 32u + uint(firstbitlow(mask));
        mask &= mask - 1u;
#if PXG_WGSL
        const float separationSq = pxgArenaF(hingeBounds + (offset + maskWords + h) * 4u);
#else
        const float separationSq = asfloat(hingeBounds[offset + maskWords + h]);
#endif
        const uint4 v = ogcHingeVertices(fc, h);
        if (motionStride == 1u)
        {
            const uint bound = asuint((0.45f * 0.45f) * separationSq);
            for (uint i = 0u; i < 4u; ++i)
            {
#if PXG_WGSL
                pxgArenaAtomicMinU(bounds + 4u * (base + v[i]), bound);
#else
                uint unused;
                InterlockedMin(bounds[base + v[i]], bound, unused);
#endif
            }
            continue;
        }
        // Only transport motion shared by all four corners. On each axis
        // this is the signed displacement interval's point closest to zero:
        // opposite directions (or a fixed corner) leave that axis anchored.
#if PXG_WGSL
        const uint velocity = pxgArenaU(fc + 8u);
#endif
        float3 lo = float3(AVBD_FLT_MAX), hi = -lo;
        for (uint j = 0u; j < 4u; ++j)
        {
#if PXG_WGSL
            const float4 vel = pxgArenaLdFloat4(velocity + 16u * v[j]);
#else
            const float4 vel = fc->mVelocity_InvMass[v[j]];
#endif
            const float3 motion = vel.w > 0.0f ? vel.xyz * dt : float3(0.0f);
            lo = min(lo, motion);
            hi = max(hi, motion);
        }
        const float3 drift = max(lo, 0.0f) + min(hi, 0.0f);
        // Reserve one surface rest offset for the folded sheet. The
        // contact solver owns the two-sided separation target. Bounding
        // relative motion by the full contact gap would lock resting folds.
#if PXG_WGSL
        const float restOffset = pxgArenaF(fc + 384u);
#else
        const float restOffset = fc->mRestDistance;
#endif
        const float freeGap = max(0.0f, sqrt(separationSq) - max(restOffset, 0.0f));
        // Inscribe a box in the relative displacement ball, then intersect
        // incident boxes using ordered integer minima.
        const float extent = (0.45f / sqrt(3.0f)) * freeGap;
        for (uint k = 0u; k < 6u; ++k)
        {
            const float limit = extent + (k < 3u ? 1.0f : -1.0f) * drift[k % 3u];
            const uint bits = asuint(limit);
            const uint ordered = (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
            for (uint i = 0u; i < 4u; ++i)
            {
                const uint word = 6u * (base + v[i]) + k;
#if PXG_WGSL
                pxgArenaAtomicMinU(bounds + 4u * word, ordered);
#else
                uint unused;
                InterlockedMin(bounds[word], ordered, unused);
#endif
            }
        }
    }
}

// Kernel OGC-4A: cloth_ogcFilterActivePairsLaunch
// Non-atomic pair evaluator & compactor: filters compiled pairs at current positions,
// skips inactive pairs, and packs weights, rigid-support invMass, and net impulse RHS.
#if PXG_WGSL
groupshared uint sOgcFilterCache[6];
// Slots 8 and 9 are private to one filter dispatch. A single atomic word orders
// both reservations and group arrivals, without a cross-workgroup spin wait.
// At most 64 groups run here. Each candidate uses over 64 arena bytes, so a
// 32-bit byte-addressed arena always fits its candidate count in 26 bits.
static const uint OGC_GROUP_ARRIVAL = 1u << 26u;
static const uint OGC_ACTIVE_TICKETS = 8u;
static const uint OGC_WARM_TICKETS = 9u;

uint ogcReserveFilterIndex(uint tickets)
{
    return pxgScratchAtomicAddU(tickets, 1u) & (OGC_GROUP_ARRIVAL - 1u);
}

void ogcPublishFilterCount(uint tickets, uint groups, uint countAddress)
{
    const uint prior = pxgScratchAtomicAddU(tickets, OGC_GROUP_ARRIVAL);
    if ((prior >> 26u) == groups - 1u)
    {
        pxgArenaSetU(countAddress, prior & (OGC_GROUP_ARRIVAL - 1u));
        pxgScratchSetU(tickets, 0u);
    }
}
#endif
// One normal and its activity flag are published per vertex by the rigid sweep.
float ogcSupportedInvMass(
#if PXG_WGSL
    uint supports,
#else
    float4* supports,
#endif
    uint vertex, float invMass, float weight, float3 normal)
{
    if (invMass <= 0.0f || abs(weight) <= 1.0e-3f)
        return 0.0f;
#if PXG_WGSL
    const float4 support = pxgArenaLdFloat4(supports + vertex * 16u);
#else
    const float4 support = supports[vertex];
#endif
    if (support.w > 0.5f)
    {
        const float alignment = dot(weight > 0.0f ? normal : -normal, support.xyz);
        if (alignment < -0.15f)
            return invMass * (1.0f - 0.95f * clamp((-alignment - 0.15f) / 0.55f, 0.0f, 1.0f));
    }
    return invMass;
}
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcFilterActivePairsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
#if PXG_WGSL
    uint gridDimX,
    uint femClothes,
    uint ogcPairCounts,
    uint ogcPairVerts,
    uint ogcPairNormalRadius,
    uint ogcVertBase,
    uint ogcVertBoundBits,
    uint ogcActiveVerts,
    uint ogcPairWeights,
    uint ogcActiveRhsActW,
    uint ogcActiveInvMass,
    uint maxOgcPairs,
    uint ogcWarmIndices,
    uint activeSlot,
    uint warmMode
#else
    PxgFEMCloth* femClothes,
    uint* ogcPairCounts,
    uint4* ogcPairVerts,
    float4* ogcPairNormalRadius,
    uint* ogcVertBase,
    float4* ogcVertBoundBits,
    uint4* ogcActiveVerts,
    float4* ogcPairWeights,
    float4* ogcActiveRhsActW,
    float4* ogcActiveInvMass,
    uint maxOgcPairs,
    uint* ogcWarmIndices,
    uint activeSlot,
    uint warmMode
#endif
)
{
#if PXG_WGSL
    if (groupThreadId.x == 0u)
    {
        sOgcFilterCache[0] = (warmMode == 0u) ? pxgArenaU(ogcPairCounts + 0u) : ((warmMode <= 2u) ? pxgArenaU(ogcPairCounts + 16u) : pxgArenaU(ogcPairCounts + 28u));
        sOgcFilterCache[1] = (pxgArenaU(ogcPairCounts + 20u) & 1u) * maxOgcPairs;
        sOgcFilterCache[2] = pxgArenaU(femClothes + 16u);
        sOgcFilterCache[3] = pxgArenaU(femClothes + 32u);
        sOgcFilterCache[4] = pxgArenaU(femClothes + 48u);
        sOgcFilterCache[5] = pxgArenaU(ogcVertBase + 0u);
    }
    GroupMemoryBarrierWithGroupSync();
    const uint stride = max(256u, gridDimX * 256u);
    const uint rawCount = sOgcFilterCache[0];
    const uint pairBankBase = sOgcFilterCache[1];
    const uint posPtrZero = sOgcFilterCache[2];
    const uint prevPtrZero = sOgcFilterCache[3];
    const uint fricPtrZero = sOgcFilterCache[4];
    const uint vbZero = sOgcFilterCache[5];
#else
    const uint stride = max(256u, pxgGridDimX() * 256u);
    const uint rawCount = (warmMode == 0u) ? ogcPairCounts[0] : ((warmMode <= 2u) ? ogcPairCounts[4] : ogcPairCounts[7]);
    const uint pairBankBase = (ogcPairCounts[5] & 1u) * maxOgcPairs;
#endif
    const uint tCount = min(rawCount, maxOgcPairs);

    for (uint workIdx = dispatchThreadId.x; workIdx < tCount; workIdx += stride)
    {
#if PXG_WGSL
        const uint idx = (warmMode == 0u) ? workIdx : pxgArenaU(ogcWarmIndices + (((warmMode == 3u) ? maxOgcPairs : 0u) + workIdx) * 4u);
        const uint srcIdx = pairBankBase + idx;
        const uint4 pv = pxgArenaLdUint4(ogcPairVerts + srcIdx * 16u);
        const float4 nr = pxgArenaLdFloat4(ogcPairNormalRadius + srcIdx * 16u);
#else
        const uint idx = (warmMode == 0u) ? workIdx : ogcWarmIndices[((warmMode == 3u) ? maxOgcPairs : 0u) + workIdx];
        const uint srcIdx = pairBankBase + idx;
        const uint4 pv = ogcPairVerts[srcIdx];
        const float4 nr = ogcPairNormalRadius[srcIdx];
#endif
        const uint isEE = (pv.w >> 31u) & 1u;
        const uint c0 = (pv.x >> 20u) & 0x7ffu;
        const uint c1 = (pv.y >> 20u) & 0x7ffu;
        const uint c2 = (pv.z >> 20u) & 0x7ffu;
        const uint c3 = (pv.w >> 20u) & 0x7ffu;
        const uint v0 = pv.x & 0xfffffu;
        const uint v1 = pv.y & 0xfffffu;
        const uint v2 = pv.z & 0xfffffu;
        const uint v3 = pv.w & 0xfffffu;

        const float3 nDcd = nr.xyz;
        const float rContact = nr.w;
        if (rContact <= 0.0f)
            continue;

#if PXG_WGSL
        const uint posPtr0 = (c0 == 0u) ? posPtrZero : pxgArenaU(femClothes + c0 * 400u + 16u);
        const uint posPtr1 = (c1 == c0) ? posPtr0 : ((c1 == 0u) ? posPtrZero : pxgArenaU(femClothes + c1 * 400u + 16u));
        const uint posPtr2 = (c2 == c1) ? posPtr1 : ((c2 == 0u) ? posPtrZero : pxgArenaU(femClothes + c2 * 400u + 16u));
        const uint posPtr3 = (c3 == c2) ? posPtr2 : ((c3 == 0u) ? posPtrZero : pxgArenaU(femClothes + c3 * 400u + 16u));
        const float4 x0 = pxgArenaLdFloat4(posPtr0 + v0 * 16u);
        const float4 x1 = pxgArenaLdFloat4(posPtr1 + v1 * 16u);
        const float4 x2 = pxgArenaLdFloat4(posPtr2 + v2 * 16u);
        const float4 x3 = pxgArenaLdFloat4(posPtr3 + v3 * 16u);
#else
        PxgFEMCloth* fc0 = &femClothes[c0];
        PxgFEMCloth* fc1 = (c1 == c0) ? fc0 : &femClothes[c1];
        PxgFEMCloth* fc2 = (c2 == c1) ? fc1 : ((c2 == c0) ? fc0 : &femClothes[c2]);
        PxgFEMCloth* fc3 = (c3 == c2) ? fc2 : ((c3 == c1) ? fc1 : &femClothes[c3]);
        const float4 x0 = fc0->mPosition_InvMass[v0];
        const float4 x1 = fc1->mPosition_InvMass[v1];
        const float4 x2 = fc2->mPosition_InvMass[v2];
        const float4 x3 = fc3->mPosition_InvMass[v3];
#endif

        const float d0n = dot(x0.xyz, nDcd);
        const float d1n = dot(x1.xyz, nDcd);
        const float d2n = dot(x2.xyz, nDcd);
        const float d3n = dot(x3.xyz, nDcd);
        const float dProjLb = (isEE == 0u)
            ? (d0n - max(d1n, max(d2n, d3n)))
            : (min(d0n, d1n) - max(d2n, d3n));
        const float earlySkipThresh = (warmMode == 0u) ? (3.50f * rContact) : ((warmMode == 2u) ? (2.05f * rContact) : (1.01f * rContact));
        if (dProjLb > earlySkipThresh)
            continue;
        if (dProjLb > 0.0f)
        {
            const float3 bMin1 = (isEE == 0u) ? min(x1.xyz, min(x2.xyz, x3.xyz)) : min(x2.xyz, x3.xyz);
            const float3 bMax1 = (isEE == 0u) ? max(x1.xyz, max(x2.xyz, x3.xyz)) : max(x2.xyz, x3.xyz);
            const float3 bMin0 = (isEE == 0u) ? x0.xyz : min(x0.xyz, x1.xyz);
            const float3 bMax0 = (isEE == 0u) ? x0.xyz : max(x0.xyz, x1.xyz);
            const float3 aabbGap = max(float3(0.0f, 0.0f, 0.0f), max(bMin0 - bMax1, bMin1 - bMax0));
            const float aabbSkip = max(earlySkipThresh, 2.0f * rContact);
            if (dot(aabbGap, aabbGap) > aabbSkip * aabbSkip)
                continue;
        }

        float4 w = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (isEE == 0u)
        {
            float wA = 0.0f, wB = 0.0f, wC = 0.0f;
            avbdClosestPtTriangle(x0.xyz, x1.xyz, x2.xyz, x3.xyz, wA, wB, wC);
            w = float4(1.0f, -wA, -wB, -wC);
        }
        else
        {
            float s = 0.0f, t = 0.0f;
            avbdClosestPtEdgeEdge(x0.xyz, x1.xyz, x2.xyz, x3.xyz, s, t);
            w = float4(1.0f - s, s, -(1.0f - t), -t);
        }

        const float3 disp = x0.xyz * w.x + x1.xyz * w.y + x2.xyz * w.z + x3.xyz * w.w;
        const float dLen = length(disp);
        const float dProj = dot(disp, nDcd);
        const bool isInterior = (isEE == 0u)
            ? (-w.y > 1.0e-4f && -w.z > 1.0e-4f && -w.w > 1.0e-4f)
            : (w.x > 1.0e-4f && w.y > 1.0e-4f && -w.z > 1.0e-4f && -w.w > 1.0e-4f);
        const float tanSq = max(0.0f, dLen * dLen - dProj * dProj);
        const bool latAligned = isInterior || (tanSq <= rContact * rContact) || (-dProj >= 0.35f * dLen);
        const bool crossed = (dProj <= 0.0f) && latAligned;
        const bool useLiveDir = !crossed && (dLen > 1.0e-5f) && (dProj > 0.25f * dLen);
        const float gap = crossed ? dProj : (useLiveDir ? dLen : (latAligned ? dProj : dLen));

        if (warmMode == 0u && gap < 3.50f * rContact)
        {
#if PXG_WGSL
            const uint wIdx = ogcReserveFilterIndex(OGC_WARM_TICKETS);
            if (wIdx < maxOgcPairs)
                pxgArenaSetU(ogcWarmIndices + wIdx * 4u, idx);
#else
            uint wIdx = 0u;
            InterlockedAdd(ogcPairCounts[4], 1u, wIdx);
            if (wIdx < maxOgcPairs)
                ogcWarmIndices[wIdx] = idx;
#endif
        }
        else if (warmMode == 2u && gap < 2.00f * rContact)
        {
#if PXG_WGSL
            const uint wIdx = ogcReserveFilterIndex(OGC_WARM_TICKETS);
            if (wIdx < maxOgcPairs)
                pxgArenaSetU(ogcWarmIndices + (maxOgcPairs + wIdx) * 4u, idx);
#else
            uint wIdx = 0u;
            InterlockedAdd(ogcPairCounts[7], 1u, wIdx);
            if (wIdx < maxOgcPairs)
                ogcWarmIndices[maxOgcPairs + wIdx] = idx;
#endif
        }

        if (gap >= rContact)
            continue;
        if ((isEE != 0u) && !isInterior && !crossed && gap >= 0.5f * rContact)
            continue;

        const float3 n = useLiveDir ? (disp / dLen) : nDcd;
        const float pen = rContact - gap;
        const float actW = crossed ? 4.0f : clamp(pen / max(0.25f * rContact, 1.0e-5f), 0.15f, 1.0f);
        const float ramp = crossed ? 1.0f : clamp(pen / max(0.10f * rContact, 1.0e-5f), 0.0f, 1.0f);
        const float pN = pen * ramp;

#if PXG_WGSL
        const uint vb0 = (c0 == 0u) ? vbZero : pxgArenaU(ogcVertBase + c0 * 4u);
        const uint vb1 = (c1 == c0) ? vb0 : ((c1 == 0u) ? vbZero : pxgArenaU(ogcVertBase + c1 * 4u));
        const uint vb2 = (c2 == c1) ? vb1 : ((c2 == 0u) ? vbZero : pxgArenaU(ogcVertBase + c2 * 4u));
        const uint vb3 = (c3 == c2) ? vb2 : ((c3 == 0u) ? vbZero : pxgArenaU(ogcVertBase + c3 * 4u));
#else
        const uint vb0 = ogcVertBase[c0];
        const uint vb1 = (c1 == c0) ? vb0 : ogcVertBase[c1];
        const uint vb2 = (c2 == c1) ? vb1 : ((c2 == c0) ? vb0 : ogcVertBase[c2]);
        const uint vb3 = (c3 == c2) ? vb2 : ((c3 == c1) ? vb1 : ogcVertBase[c3]);
#endif
        const float imS0 = ogcSupportedInvMass(ogcVertBoundBits, vb0 + v0, x0.w, w.x, n);
        const float imS1 = ogcSupportedInvMass(ogcVertBoundBits, vb1 + v1, x1.w, w.y, n);
        const float imS2 = ogcSupportedInvMass(ogcVertBoundBits, vb2 + v2, x2.w, w.z, n);
        const float imS3 = ogcSupportedInvMass(ogcVertBoundBits, vb3 + v3, x3.w, w.w, n);
        if (imS0 * w.x * w.x + imS1 * w.y * w.y + imS2 * w.z * w.z + imS3 * w.w * w.w <= 1.0e-12f)
            continue;

#if PXG_WGSL
        const uint prevPtr0 = (c0 == 0u) ? prevPtrZero : pxgArenaU(femClothes + c0 * 400u + 32u);
        const uint prevPtr1 = (c1 == c0) ? prevPtr0 : ((c1 == 0u) ? prevPtrZero : pxgArenaU(femClothes + c1 * 400u + 32u));
        const uint prevPtr2 = (c2 == c1) ? prevPtr1 : ((c2 == 0u) ? prevPtrZero : pxgArenaU(femClothes + c2 * 400u + 32u));
        const uint prevPtr3 = (c3 == c2) ? prevPtr2 : ((c3 == 0u) ? prevPtrZero : pxgArenaU(femClothes + c3 * 400u + 32u));
        const uint fricPtr0 = (c0 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c0 * 400u + 48u);
        const uint fricPtr1 = (c1 == c0) ? fricPtr0 : ((c1 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c1 * 400u + 48u));
        const uint fricPtr2 = (c2 == c1) ? fricPtr1 : ((c2 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c2 * 400u + 48u));
        const uint fricPtr3 = (c3 == c2) ? fricPtr2 : ((c3 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c3 * 400u + 48u));
        const uint px0A = prevPtr0 + v0 * 16u;
        const uint px1A = prevPtr1 + v1 * 16u;
        const uint px2A = prevPtr2 + v2 * 16u;
        const uint px3A = prevPtr3 + v3 * 16u;
        const float3 px0 = (w.x != 0.0f) ? float3(pxgArenaF(px0A + 0u), pxgArenaF(px0A + 4u), pxgArenaF(px0A + 8u)) : float3(0.0f, 0.0f, 0.0f);
        const float3 px1 = (w.y != 0.0f) ? float3(pxgArenaF(px1A + 0u), pxgArenaF(px1A + 4u), pxgArenaF(px1A + 8u)) : float3(0.0f, 0.0f, 0.0f);
        const float3 px2 = (w.z != 0.0f) ? float3(pxgArenaF(px2A + 0u), pxgArenaF(px2A + 4u), pxgArenaF(px2A + 8u)) : float3(0.0f, 0.0f, 0.0f);
        const float3 px3 = (w.w != 0.0f) ? float3(pxgArenaF(px3A + 0u), pxgArenaF(px3A + 4u), pxgArenaF(px3A + 8u)) : float3(0.0f, 0.0f, 0.0f);
        const float mu = 0.25f * (pxgArenaF(fricPtr0 + v0 * 4u) + pxgArenaF(fricPtr1 + v1 * 4u) +
                                  pxgArenaF(fricPtr2 + v2 * 4u) + pxgArenaF(fricPtr3 + v3 * 4u));
#else
        const float3 px0 = (w.x != 0.0f) ? fc0->mPrevPositionInContactOffset[v0].xyz : float3(0.0f, 0.0f, 0.0f);
        const float3 px1 = (w.y != 0.0f) ? fc1->mPrevPositionInContactOffset[v1].xyz : float3(0.0f, 0.0f, 0.0f);
        const float3 px2 = (w.z != 0.0f) ? fc2->mPrevPositionInContactOffset[v2].xyz : float3(0.0f, 0.0f, 0.0f);
        const float3 px3 = (w.w != 0.0f) ? fc3->mPrevPositionInContactOffset[v3].xyz : float3(0.0f, 0.0f, 0.0f);
        const float mu = 0.25f * (fc0->mDynamicFrictions[v0] + fc1->mDynamicFrictions[v1] +
                                  fc2->mDynamicFrictions[v2] + fc3->mDynamicFrictions[v3]);
#endif
        const float3 relDelta = (x0.xyz - px0) * w.x + (x1.xyz - px1) * w.y +
                                (x2.xyz - px2) * w.z + (x3.xyz - px3) * w.w;
        float3 tanDir = relDelta - n * dot(relDelta, n);
        const float tanMag = length(tanDir);
        float3 rhsVec = n * pN;
        if (mu > 0.0f && tanMag > 1.0e-6f)
        {
            tanDir /= tanMag;
            const float ct = max(0.0f, dot(relDelta, tanDir));
            rhsVec -= tanDir * min(ct, mu * pN);
        }

#if PXG_WGSL
        const uint outIdx = ogcReserveFilterIndex(OGC_ACTIVE_TICKETS);
        if (outIdx < maxOgcPairs)
        {
            pxgArenaStUint4(ogcActiveVerts + outIdx * 16u, pv);
            pxgArenaStFloat4(ogcPairWeights + outIdx * 16u, w);
            pxgArenaStFloat4(ogcActiveRhsActW + outIdx * 16u, float4(rhsVec, actW));
            pxgArenaStFloat4(ogcActiveInvMass + outIdx * 16u, float4(imS0, imS1, imS2, imS3));
        }
#else
        uint outIdx = 0u;
        InterlockedAdd(ogcPairCounts[2u + (activeSlot & 1u)], 1u, outIdx);
        if (outIdx < maxOgcPairs)
        {
            ogcActiveVerts[outIdx] = pv;
            ogcPairWeights[outIdx] = w;
            ogcActiveRhsActW[outIdx] = float4(rhsVec, actW);
            ogcActiveInvMass[outIdx] = float4(imS0, imS1, imS2, imS3);
        }
#endif
    }
#if PXG_WGSL
    pxgStorageGroupBarrier();
    if (groupThreadId.x == 0u)
    {
        ogcPublishFilterCount(OGC_ACTIVE_TICKETS, gridDimX, ogcPairCounts + 8u + (activeSlot & 1u) * 4u);
        if (warmMode == 0u || warmMode == 2u)
            ogcPublishFilterCount(OGC_WARM_TICKETS, gridDimX, ogcPairCounts + (warmMode == 0u ? 16u : 28u));
    }
#endif
}

// Kernel OGC-4B: cloth_ogcSolveContactsLaunch
// Compact Jacobi OGC solver over active pairs only (passMode 0 = refcount + ping-pong reset,
// passMode 1 = polarity-locked XPBD repulsion + Coulomb friction into mDeltaPos).
#if PXG_WGSL
groupshared uint sOgcSolveCache[2];
#endif
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcSolveContactsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
#if PXG_WGSL
    uint gridDimX,
    uint femClothes,
    uint ogcPairCounts,
    uint ogcActiveVerts,
    uint ogcPairWeights,
    uint ogcActiveRhsActW,
    uint ogcActiveInvMass,
    uint maxOgcPairs,
    uint passMode,
    uint activeSlot,
    uint clearWarm
#else
    PxgFEMCloth* femClothes,
    uint* ogcPairCounts,
    uint4* ogcActiveVerts,
    float4* ogcPairWeights,
    float4* ogcActiveRhsActW,
    float4* ogcActiveInvMass,
    uint maxOgcPairs,
    uint passMode,
    uint activeSlot,
    uint clearWarm
#endif
)
{
    const uint slot = activeSlot & 1u;
#if PXG_WGSL
    if (groupThreadId.x == 0u)
    {
        sOgcSolveCache[0] = pxgArenaU(ogcPairCounts + 8u + slot * 4u);
        sOgcSolveCache[1] = pxgArenaU(femClothes + 248u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (passMode == 0u && dispatchThreadId.x == 0u)
    {
        pxgArenaSetU(ogcPairCounts + 8u + (1u - slot) * 4u, 0u);
        if (clearWarm == 1u)
        {
            pxgArenaSetU(ogcPairCounts + 16u, 0u);
            pxgArenaSetU(ogcPairCounts + 28u, 0u);
        }
        else if (clearWarm == 2u)
        {
            pxgArenaSetU(ogcPairCounts + 28u, 0u);
        }
    }
    const uint stride = max(256u, gridDimX * 256u);
    const uint rawCount = sOgcSolveCache[0];
    const uint dZero = sOgcSolveCache[1];
#else
    if (passMode == 0u && dispatchThreadId.x == 0u)
    {
        ogcPairCounts[2u + (1u - slot)] = 0u;
        if (clearWarm == 1u)
        {
            ogcPairCounts[4u] = 0u;
            ogcPairCounts[7u] = 0u;
        }
        else if (clearWarm == 2u)
        {
            ogcPairCounts[7u] = 0u;
        }
    }
    const uint stride = max(256u, pxgGridDimX() * 256u);
    const uint rawCount = ogcPairCounts[2u + slot];
#endif
    const uint tCount = min(rawCount, maxOgcPairs);

    for (uint idx = dispatchThreadId.x; idx < tCount; idx += stride)
    {
#if PXG_WGSL
        const uint4 pv = pxgArenaLdUint4(ogcActiveVerts + idx * 16u);
        const float4 w = pxgArenaLdFloat4(ogcPairWeights + idx * 16u);
        const float4 imS = pxgArenaLdFloat4(ogcActiveInvMass + idx * 16u);
#else
        const uint4 pv = ogcActiveVerts[idx];
        const float4 w = ogcPairWeights[idx];
        const float4 imS = ogcActiveInvMass[idx];
#endif
        const uint c0 = (pv.x >> 20u) & 0x7ffu;
        const uint c1 = (pv.y >> 20u) & 0x7ffu;
        const uint c2 = (pv.z >> 20u) & 0x7ffu;
        const uint c3 = (pv.w >> 20u) & 0x7ffu;
        const uint v0 = pv.x & 0xfffffu;
        const uint v1 = pv.y & 0xfffffu;
        const uint v2 = pv.z & 0xfffffu;
        const uint v3 = pv.w & 0xfffffu;

#if PXG_WGSL
        const uint d0 = (c0 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c0 * 400u);
        const uint d1 = (c1 == c0) ? d0 : ((c1 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c1 * 400u));
        const uint d2 = (c2 == c1) ? d1 : ((c2 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c2 * 400u));
        const uint d3 = (c3 == c2) ? d2 : ((c3 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c3 * 400u));
#else
        PxgFEMCloth* fc0 = &femClothes[c0];
        PxgFEMCloth* fc1 = (c1 == c0) ? fc0 : &femClothes[c1];
        PxgFEMCloth* fc2 = (c2 == c1) ? fc1 : &femClothes[c2];
        PxgFEMCloth* fc3 = (c3 == c2) ? fc2 : &femClothes[c3];
#endif

        if (passMode == 0u)
        {
#if PXG_WGSL
            const float actW = pxgArenaF(ogcActiveRhsActW + idx * 16u + 12u);
            if (imS.x > 0.0f && abs(w.x) > 1.0e-3f) pxgArenaAtomicAddF(d0 + v0 * 16u + 12u, actW * abs(w.x));
            if (imS.y > 0.0f && abs(w.y) > 1.0e-3f) pxgArenaAtomicAddF(d1 + v1 * 16u + 12u, actW * abs(w.y));
            if (imS.z > 0.0f && abs(w.z) > 1.0e-3f) pxgArenaAtomicAddF(d2 + v2 * 16u + 12u, actW * abs(w.z));
            if (imS.w > 0.0f && abs(w.w) > 1.0e-3f) pxgArenaAtomicAddF(d3 + v3 * 16u + 12u, actW * abs(w.w));
#else
            const float actW = ogcActiveRhsActW[idx].w;
            if (imS.x > 0.0f && abs(w.x) > 1.0e-3f) pxgAtomicAdd(&fc0->mDeltaPos[v0].w, actW * abs(w.x));
            if (imS.y > 0.0f && abs(w.y) > 1.0e-3f) pxgAtomicAdd(&fc1->mDeltaPos[v1].w, actW * abs(w.y));
            if (imS.z > 0.0f && abs(w.z) > 1.0e-3f) pxgAtomicAdd(&fc2->mDeltaPos[v2].w, actW * abs(w.z));
            if (imS.w > 0.0f && abs(w.w) > 1.0e-3f) pxgAtomicAdd(&fc3->mDeltaPos[v3].w, actW * abs(w.w));
#endif
            continue;
        }

#if PXG_WGSL
        const float4 rhsAct = pxgArenaLdFloat4(ogcActiveRhsActW + idx * 16u);
#else
        const float4 rhsAct = ogcActiveRhsActW[idx];
#endif
        const float actW = rhsAct.w;
        const bool use0 = (imS.x > 0.0f && abs(w.x) > 1.0e-3f);
        const bool use1 = (imS.y > 0.0f && abs(w.y) > 1.0e-3f);
        const bool use2 = (imS.z > 0.0f && abs(w.z) > 1.0e-3f);
        const bool use3 = (imS.w > 0.0f && abs(w.w) > 1.0e-3f);

#if PXG_WGSL
        const float cnt0 = use0 ? pxgArenaF(d0 + v0 * 16u + 12u) : 0.0f;
        const float cnt1 = use1 ? pxgArenaF(d1 + v1 * 16u + 12u) : 0.0f;
        const float cnt2 = use2 ? pxgArenaF(d2 + v2 * 16u + 12u) : 0.0f;
        const float cnt3 = use3 ? pxgArenaF(d3 + v3 * 16u + 12u) : 0.0f;
#else
        const float cnt0 = use0 ? fc0->mDeltaPos[v0].w : 0.0f;
        const float cnt1 = use1 ? fc1->mDeltaPos[v1].w : 0.0f;
        const float cnt2 = use2 ? fc2->mDeltaPos[v2].w : 0.0f;
        const float cnt3 = use3 ? fc3->mDeltaPos[v3].w : 0.0f;
#endif
        const float im0 = use0 ? (max(abs(w.x), cnt0 / actW) * imS.x) : 0.0f;
        const float im1 = use1 ? (max(abs(w.y), cnt1 / actW) * imS.y) : 0.0f;
        const float im2 = use2 ? (max(abs(w.z), cnt2 / actW) * imS.z) : 0.0f;
        const float im3 = use3 ? (max(abs(w.w), cnt3 / actW) * imS.w) : 0.0f;
        const float denom = im0 * w.x * w.x + im1 * w.y * w.y + im2 * w.z * w.z + im3 * w.w * w.w;
        if (denom <= 1.0e-12f)
            continue;

        const float3 commonVec = rhsAct.xyz / denom;
        const float3 dx0 = commonVec * (actW * im0 * w.x);
        const float3 dx1 = commonVec * (actW * im1 * w.y);
        const float3 dx2 = commonVec * (actW * im2 * w.z);
        const float3 dx3 = commonVec * (actW * im3 * w.w);

#if PXG_WGSL
        if (cnt0 > 0.0f && im0 > 0.0f) { pxgArenaAtomicAddF(d0 + v0 * 16u + 0u, dx0.x); pxgArenaAtomicAddF(d0 + v0 * 16u + 4u, dx0.y); pxgArenaAtomicAddF(d0 + v0 * 16u + 8u, dx0.z); }
        if (cnt1 > 0.0f && im1 > 0.0f) { pxgArenaAtomicAddF(d1 + v1 * 16u + 0u, dx1.x); pxgArenaAtomicAddF(d1 + v1 * 16u + 4u, dx1.y); pxgArenaAtomicAddF(d1 + v1 * 16u + 8u, dx1.z); }
        if (cnt2 > 0.0f && im2 > 0.0f) { pxgArenaAtomicAddF(d2 + v2 * 16u + 0u, dx2.x); pxgArenaAtomicAddF(d2 + v2 * 16u + 4u, dx2.y); pxgArenaAtomicAddF(d2 + v2 * 16u + 8u, dx2.z); }
        if (cnt3 > 0.0f && im3 > 0.0f) { pxgArenaAtomicAddF(d3 + v3 * 16u + 0u, dx3.x); pxgArenaAtomicAddF(d3 + v3 * 16u + 4u, dx3.y); pxgArenaAtomicAddF(d3 + v3 * 16u + 8u, dx3.z); }
#else
        if (cnt0 > 0.0f && im0 > 0.0f) { pxgAtomicAdd(&fc0->mDeltaPos[v0].x, dx0.x); pxgAtomicAdd(&fc0->mDeltaPos[v0].y, dx0.y); pxgAtomicAdd(&fc0->mDeltaPos[v0].z, dx0.z); }
        if (cnt1 > 0.0f && im1 > 0.0f) { pxgAtomicAdd(&fc1->mDeltaPos[v1].x, dx1.x); pxgAtomicAdd(&fc1->mDeltaPos[v1].y, dx1.y); pxgAtomicAdd(&fc1->mDeltaPos[v1].z, dx1.z); }
        if (cnt2 > 0.0f && im2 > 0.0f) { pxgAtomicAdd(&fc2->mDeltaPos[v2].x, dx2.x); pxgAtomicAdd(&fc2->mDeltaPos[v2].y, dx2.y); pxgAtomicAdd(&fc2->mDeltaPos[v2].z, dx2.z); }
        if (cnt3 > 0.0f && im3 > 0.0f) { pxgAtomicAdd(&fc3->mDeltaPos[v3].x, dx3.x); pxgAtomicAdd(&fc3->mDeltaPos[v3].y, dx3.y); pxgAtomicAdd(&fc3->mDeltaPos[v3].z, dx3.z); }
#endif
    }
}

// Kernel OGC-5: cloth_ogcClampBoundsLaunch
// Records per-vertex rigid support normals from pending mDeltaPos (invDt > 0: overwrite, <= 0: accumulate).
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcClampBoundsLaunch(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
#if PXG_WGSL
    uint femClothes,
    uint activeClothes,
    uint ogcVertBase,
    uint ogcVertBoundBits,
    float invDt
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    uint* ogcVertBase,
    float4* ogcVertBoundBits,
    float invDt
#endif
)
{
    const uint localVert = groupThreadId.x + groupId.x * blockDimX;
#if PXG_WGSL
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const OgcFemClothW fc = ogcLdFemClothW(femClothes + clothId * 400u);
    if (localVert >= fc.mNbVerts)
        return;

    const uint vertBase = pxgArenaU(ogcVertBase + clothId * 4u);
    const uint support = ogcVertBoundBits + (vertBase + localVert) * 16u;
    const float4 delta4 = pxgArenaLdFloat4(fc.mDeltaPos + localVert * 16u);
    if (delta4.w > 0.0f)
    {
        const float3 dVec = delta4.xyz / delta4.w;
        const float dLen = length(dVec);
        if (dLen > 1.0e-7f)
        {
            float3 nOut = dVec / dLen;
            if (invDt <= 0.0f)
            {
                const float4 old = pxgArenaLdFloat4(support);
                if (old.w > 0.5f)
                {
                    const float3 oldN = old.xyz;
                    const float3 nComb = oldN + nOut;
                    const float cLen = length(nComb);
                    if (cLen > 1.0e-5f)
                        nOut = nComb / cLen;
                }
            }
            pxgArenaStFloat4(support, float4(nOut, 1.0f));
        }
    }
    else if (invDt > 0.0f)
    {
        pxgArenaSetF(support + 12u, 0.0f);
    }
#else
    const uint clothId = activeClothes[groupId.y];
    PxgFEMCloth* fc = &femClothes[clothId];
    if (localVert >= fc->mNbVerts)
        return;

    const uint vertBase = ogcVertBase[clothId];
    const uint support = vertBase + localVert;
    const float4 delta4 = fc->mDeltaPos[localVert];
    if (delta4.w > 0.0f)
    {
        const float3 dVec = delta4.xyz / delta4.w;
        const float dLen = length(dVec);
        if (dLen > 1.0e-7f)
        {
            float3 nOut = dVec / dLen;
            if (invDt <= 0.0f)
            {
                const float4 old = ogcVertBoundBits[support];
                if (old.w > 0.5f)
                {
                    const float3 oldN = old.xyz;
                    const float3 nComb = oldN + nOut;
                    const float cLen = length(nComb);
                    if (cLen > 1.0e-5f)
                        nOut = nComb / cLen;
                }
            }
            ogcVertBoundBits[support] = float4(nOut, 1.0f);
        }
    }
    else if (invDt > 0.0f)
    {
        ogcVertBoundBits[support].w = 0.0f;
    }
#endif
}

#endif
