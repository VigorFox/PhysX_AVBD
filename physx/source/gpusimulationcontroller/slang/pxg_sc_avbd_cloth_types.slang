// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// GPU AVBD cloth ABI types, WGSL arena loaders, math, geometry, and OGC envelope helpers.

#ifndef PXG_SC_AVBD_CLOTH_TYPES_SLANG_H
#define PXG_SC_AVBD_CLOTH_TYPES_SLANG_H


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

struct PxgAvbdClothDynRow
{
    float4 f0; // xyz = localAnchor, w = gap
    float4 f1; // xyz = localNormal, w = mu
    float4 f2; // xyz = weights[0..2], w = asfloat(ogcRowIdx)
    uint4  u3; // xyz = verts[0..2], w = rb
    uint4  u4; // x = arity, y = clothSlot, z = asuint(rigidMobility), w = 0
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
    uint mDynRigidRows;      uint pad36;
#else
    uint* mVertTetherOffsets;
    float4* mTetherData;
    uint4* mBasisData;
    float4* mBasisScratch;
    PxgAvbdClothDynRow* mDynRigidRows;
#endif
    uint mMaxDynRigidRows;
    uint mPadDyn;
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
    uint dynRigidRows;
    uint maxDynRigidRows;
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
    r.dynRigidRows = pxgArenaU(d + 368u);
    r.maxDynRigidRows = pxgArenaU(d + 376u);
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
    rTriHard = restOff + obsRest;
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


#endif
