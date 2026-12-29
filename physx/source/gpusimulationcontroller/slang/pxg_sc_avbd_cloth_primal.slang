// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// GPU AVBD cloth primal/residual/multigrid-basis, dual update, and BDF finalize kernels.

#ifndef PXG_SC_AVBD_CLOTH_PRIMAL_SLANG_H
#define PXG_SC_AVBD_CLOTH_PRIMAL_SLANG_H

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
    const uint gVert = residualOnly ? tid : pxgArenaU(d.colorVertOrder + (colorBeg + tid) * 4u);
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
    const uint gVert = residualOnly ? tid : avbdDescPtr->mColorVertOrder[colorBeg + tid];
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
    float extraStiff = 0.0f;
    bool hasStaticPlane = false;
    const uint firstForce = sheet ? AVBD_U(AVBD_DESC,minBoundBits,mMinBoundBits,3u*gVert) : 0u;
    const uint endForce = sheet ? AVBD_U(AVBD_DESC,minBoundBits,mMinBoundBits,3u*gVert+2u) : 0u;
    const uint myColorForce = (!residualOnly && firstForce < endForce) ? AVBD_U(AVBD_DESC,vertColors,mVertColors,gVert) : 0u;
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
        if (residualOnly)
        {
            extraStiff += abs(weight) * hessian;
            HOther = avbdMat3Add(HOther, avbdMat3OuterScale(axis.xyz, axis.xyz, abs(weight) * hessian));
        }
        else
        {
            const float sameW = avbdSheetSameColorWeight(AVBD_DESC, row, myColorForce);
            HOther = avbdMat3Add(HOther, avbdMat3OuterScale(axis.xyz, axis.xyz, abs(weight) * sameW * hessian));
        }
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
        const uint4 cMeta = pxgArenaLdUint4(d.ogcRigidMeta + cIdx * 16u);
        const uint cArity = cMeta.w;
        const bool cIsDyn = (cMeta.y & 0x80000000u) != 0u;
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
        const uint4 cMeta = avbdDescPtr->mOgcRigidMeta[cIdx];
        const uint cArity = cMeta.w;
        const bool cIsDyn = (cMeta.y & 0x80000000u) != 0u;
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
            if (sheet && cArity == 1u && !cIsDyn)
            {
                hasStaticPlane = true;
                continue;
            }
            float sn, st;
            const float3 f = avbdSupportForce(cn0,ct0mu,cDual,pMix,sn,st);
            anyContactActive = anyContactActive || sn > 0.0f;
            gradOther += f*wSelf;
            const float w2 = wSelf*wSelf;
            if (residualOnly)
            {
                extraStiff += (cIsDyn ? st : max(sn, st)) * w2;
            }
            else
            {
                HOther = avbdMat3Add(HOther, avbdMat3Diag(st*w2));
                HOther = avbdMat3Add(HOther, avbdMat3OuterScale(n,n,(sn-st)*w2));
            }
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

    // Solve 3x3 linear system for Newton step (also needed in residualOnly when hasStaticPlane)
    float3 step = float3(0.0f, 0.0f, 0.0f);
    bool solved = true;
    float3 staticNormal = float3(0.0f);
    float3 staticResidual = float3(0.0f);
    bool hasStaticResidual = false;
    if (!residualOnly || hasStaticPlane)
    {
        solved = avbdSolveSym3(H, -grad, sheet, step);
        if (sheet && !solved)
        {
#if PXG_WGSL
            const uint errors = d.ogcCounts + 4u;
            pxgArenaSetU(errors, pxgArenaU(errors) | 32u);
#else
            InterlockedOr(avbdDescPtr->mOgcCounts[1], 32u);
#endif
            return;
        }
        if (hasStaticPlane)
        {
            // Exact Schur-complement Signorini-Coulomb contact solve on deepest
            // binding arity==1 prescribed plane (SurfacePrimal.cuh).
            uint bestRow = AVBD_MAX_UINT;
            float bestPen = 0.0f, bestGap = 0.0f;
            for (uint ic = 0u; ic < vc; ++ic)
            {
#if PXG_WGSL
                const uint cIdx = pxgArenaU(d.vertContactRefs + (gVert * d.maxContactsPerVert + ic) * 4u) >> 2u;
                const float cKind = pxgArenaLdFloat4(d.ogcRigidSlipStiff + cIdx * 16u).w;
                if (cKind != AVBD_PRESCRIBED_ROW) continue;
                const uint4 cMeta = pxgArenaLdUint4(d.ogcRigidMeta + cIdx * 16u);
                if (cMeta.w != 1u || (cMeta.y & 0x80000000u) != 0u) continue;
                const float4 cn0 = pxgArenaLdFloat4(d.ogcNormalC0 + cIdx * 16u);
#else
                const uint cIdx = avbdDescPtr->mVertContactRefs[gVert * avbdDescPtr->mMaxContactsPerVert + ic] >> 2u;
                const float cKind = avbdDescPtr->mOgcRigidSlipStiff[cIdx].w;
                if (cKind != AVBD_PRESCRIBED_ROW) continue;
                const uint4 cMeta = avbdDescPtr->mOgcRigidMeta[cIdx];
                if (cMeta.w != 1u || (cMeta.y & 0x80000000u) != 0u) continue;
                const float4 cn0 = avbdDescPtr->mOgcNormalC0[cIdx];
#endif
                const float gap = dot(cn0.xyz, curPos) - cn0.w;
                const float pen = gap + dot(cn0.xyz, step);
                if (pen < bestPen) { bestPen = pen; bestGap = gap; bestRow = cIdx; }
            }
            if (bestRow != AVBD_MAX_UINT)
            {
#if PXG_WGSL
                const float4 bPlane = pxgArenaLdFloat4(d.ogcNormalC0 + bestRow * 16u);
                const float4 bAnchorMu = pxgArenaLdFloat4(d.ogcTan0Mu + bestRow * 16u);
                const float bRho = pxgArenaLdFloat4(d.ogcDualState + bestRow * 16u).w;
#else
                const float4 bPlane = avbdDescPtr->mOgcNormalC0[bestRow];
                const float4 bAnchorMu = avbdDescPtr->mOgcTan0Mu[bestRow];
                const float bRho = avbdDescPtr->mOgcDualState[bestRow].w;
#endif
                staticNormal = bPlane.xyz;
                float3 u = float3(0.0f);
                if (avbdSolveSym3(H, staticNormal, true, u))
                {
                    const float wn = dot(staticNormal, u);
                    if (wn > 0.0f)
                    {
                        const float fn = bestPen / wn;
                        const float3 dpNoFric = step - u * fn;
                        const float3 toTarget = bAnchorMu.xyz - curPos;
                        const float3 dpStick = toTarget - staticNormal * (dot(staticNormal, toTarget) + bestGap);
                        const float3 dsFree = dpNoFric - dpStick;
                        const float dsLen = length(dsFree);
                        const float cap = bAnchorMu.w * (-fn);
                        float alpha = 1.0f;
                        if (cap > 0.0f)
                        {
                            if (dsLen > 0.0f)
                            {
                                const float3 Hds = H.c0 * dsFree.x + H.c1 * dsFree.y + H.c2 * dsFree.z;
                                const float q = dot(dsFree, Hds);
                                alpha = q > 0.0f ? max(0.0f, 1.0f - (cap * dsLen) / q) : 0.0f;
                            }
                            else
                            {
                                alpha = 0.0f;
                            }
                        }
                        step = dpStick + dsFree * alpha;
                        if (residualOnly)
                        {
                            const float hTrace = H.c0.x + H.c1.y + H.c2.z;
                            const float3 Hn = H.c0 * staticNormal.x + H.c1 * staticNormal.y + H.c2 * staticNormal.z;
                            const float hn = dot(staticNormal, Hn);
                            const float ht = max(massTerm, 0.5f * (hTrace - hn));
                            const float3 gT = grad - staticNormal * dot(staticNormal, grad);
                            const float3 slipVec = -toTarget + staticNormal * dot(staticNormal, toTarget);
                            const float slipLen = length(slipVec);
                            const float stCap = max(bRho / AVBD_SURFACE_CONDITIONING, 2.0f * ht);
                            const float activeSlip = (alpha > 0.0f && dsLen > 0.0f) ? max(slipLen, dsLen) : slipLen;
                            const float st = (cap > 0.0f) ? ((activeSlip * stCap > cap) ? (cap / activeSlip) : stCap) : 0.0f;
                            float3 fric = float3(0.0f);
                            if (cap > 0.0f)
                            {
                                if (alpha > 0.0f && dsLen > 0.0f)
                                {
                                    fric = dsFree * (cap / dsLen);
                                }
                                else
                                {
                                    fric = slipVec * st - gT;
                                    const float fLen = length(fric);
                                    if (fLen > cap && fLen > 0.0f) fric *= (cap / fLen);
                                }
                            }
                            staticResidual = gT + fric;
                            extraStiff += max(max(bRho, hn), st);
                            hasStaticResidual = true;
                        }
                    }
                }
            }
        }
    }

    if (residualOnly)
    {
        if (hasStaticResidual)
        {
#if PXG_WGSL
            pxgArenaStFloat4(d.basisScratch + 32u*gVert, float4(staticResidual, extraStiff));
            pxgArenaStFloat4(d.basisScratch + 32u*gVert + 16u, float4(staticNormal, 0.0f));
#else
            avbdDescPtr->mBasisScratch[2u*gVert] = float4(staticResidual, extraStiff);
            avbdDescPtr->mBasisScratch[2u*gVert+1u] = float4(staticNormal, 0.0f);
#endif
            return;
        }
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
        pxgArenaStFloat4(d.basisScratch + 32u*gVert, float4(grad-normal*inward, extraStiff));
        pxgArenaStFloat4(d.basisScratch + 32u*gVert + 16u, float4(normal, 0.0f));
#else
        avbdDescPtr->mBasisScratch[2u*gVert] = float4(grad-normal*inward, extraStiff);
        avbdDescPtr->mBasisScratch[2u*gVert+1u] = float4(normal, 0.0f);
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
            ? ((trial == 0u) ? 1.40f : ((trial == 1u) ? 1.0f : ((trial == 2u) ? 0.5f : ((trial == 3u) ? 0.25f : ((trial == 4u) ? 0.125f : 0.03125f)))))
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

// Compact 6-float symmetric 3x3 matrix for lean single-sheet nodal solver (saves live registers & 33% Hessian ALU).
struct AvbdSym3
{
    float d0, d1, d2;
    float s01, s02, s12;
};

AvbdSym3 avbdSym3Zero()
{
    AvbdSym3 m = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    return m;
}

AvbdSym3 avbdSym3Diag(float d)
{
    AvbdSym3 m = { d, d, d, 0.0f, 0.0f, 0.0f };
    return m;
}

void avbdSym3AddDiag(inout AvbdSym3 H, float d)
{
    H.d0 += d; H.d1 += d; H.d2 += d;
}

void avbdSym3AddOuter(inout AvbdSym3 H, float3 v, float s)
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

float3 avbdSym3Mul(AvbdSym3 H, float3 v)
{
    return float3(
        H.d0 * v.x + H.s01 * v.y + H.s02 * v.z,
        H.s01 * v.x + H.d1 * v.y + H.s12 * v.z,
        H.s02 * v.x + H.s12 * v.y + H.d2 * v.z);
}

bool avbdSolveSym3Packed(AvbdSym3 A, float3 rhs, out float3 x)
{
    x = float3(0.0f, 0.0f, 0.0f);
    const float tr = (abs(A.d0) + abs(A.d1) + abs(A.d2)) * (1.0f / 3.0f);
    if (!(tr > 1.0e-20f) || !isfinite(tr))
        return false;
    if (!(A.d0 > 1.0e-11f))
        return false;
    const float l00 = sqrt(A.d0);
    const float inv0 = 1.0f / l00;
    const float l10 = A.s01 * inv0;
    const float l20 = A.s02 * inv0;
    const float d1 = A.d1 - l10 * l10;
    if (!(d1 > 1.0e-11f))
        return false;
    const float l11 = sqrt(d1);
    const float inv1 = 1.0f / l11;
    const float l21 = (A.s12 - l20 * l10) * inv1;
    const float d2 = A.d2 - l20 * l20 - l21 * l21;
    if (!(d2 > 1.0e-11f))
        return false;
    const float l22 = sqrt(d2);
    const float inv2 = 1.0f / l22;
    const float y0 = rhs.x * inv0;
    const float y1 = (rhs.y - l10 * y0) * inv1;
    const float y2 = (rhs.z - l20 * y0 - l21 * y1) * inv2;
    const float z2 = y2 * inv2;
    const float z1 = (y1 - l21 * z2) * inv1;
    const float z0 = (y0 - l10 * z1 - l20 * z2) * inv0;
    x = float3(z0, z1, z2);
    return isfinite(z0) && isfinite(z1) && isfinite(z2);
}

// Dedicated lean single-sheet nodal solver (zero multi-cloth line search, obstacle, or tether registers).
void avbdEvalCorotatedMembraneSheet(
    float3 x0, float3 x1, float3 x2,
    float4 dm, float area, float mu, float lam,
    uint corner, float maxTravel, bool needH,
    inout float3 accGrad, inout AvbdSym3 accH)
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
    float3 r0, r1;
    if (S1 > 1.0e-5f)
    {
        const float invS1 = 1.0f / S1;
        r0 = (F0 + cross(F1, nTri)) * invS1;
        r1 = (F1 + cross(nTri, F0)) * invS1;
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
    const float trEps = J - 1.0f;
    const float3 arm = F1 * s - F0 * t;
    accGrad += (2.0f * u) * ((F0 - r0) * s + (F1 - r1) * t) + cross(arm, nTri) * (l * trEps);
    if (!needH) return;

    const float arm2 = dot(arm, arm);
    const float shape2 = s * s + t * t;
    const float frozen = 2.0f * u * shape2 + l * arm2;
    if (arm2 > 0.0f && J > 0.0f)
    {
        const float ratio = arm2 / J;
        const float released = (2.0f * u * (shape2 + ratio) / S1 + l * ratio) / (1.0f + sqrt(arm2) * maxTravel / J);
        const float3 along = arm * rsqrt(arm2);
        const float3 across = cross(nTri, along);
        avbdSym3AddOuter(accH, along, 2.0f * u * shape2);
        avbdSym3AddOuter(accH, across, frozen);
        avbdSym3AddOuter(accH, nTri, max(0.0f, frozen - released));
    }
    else
    {
        avbdSym3AddDiag(accH, frozen);
    }
}

void avbdClothNodeSheet<let residualOnly : bool>(
    uint3 dispatchThreadId, uint3 groupThreadId,
    AVBD_GLOBAL_ARG avbdDescPtr, uint colorBeg, uint colorCount)
{
    const uint tid = dispatchThreadId.x;
#if PXG_WGSL
    if (groupThreadId.x == 0u)
    {
        const AvbdDescW desc = avbdLdDescW(avbdDescPtr);
        avbdContactDesc = desc;
        avbdContactChart = avbdLdMetaW(desc.clothMetas, 0u);
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdDescW d = avbdContactDesc;
    const AvbdClothMetaW m = avbdContactChart;
    const uint limitCount = residualOnly ? d.totalVerts : colorCount;
    if (tid >= limitCount) return;
    const uint gVert = residualOnly ? tid : pxgArenaU(d.colorVertOrder + (colorBeg + tid) * 4u);
    if (gVert >= d.totalVerts) return;
    const float4 cur4 = pxgArenaLdFloat4(m.posPtr + gVert * 16u);
    const float invM = cur4.w;
    if (invM <= 0.0f) return;
    const float3 curPos = cur4.xyz;
    const float3 hatPos = pxgArenaLdFloat4(d.xHat + gVert * 16u).xyz;
    const float3 startPos = pxgArenaLdFloat4(d.xStart + gVert * 16u).xyz;
    const float4 dcd4 = pxgArenaLdFloat4(d.xDcd + gVert * 16u);
    const float dt = d.dt;
    const uint vc = min(pxgArenaU(d.vertContactCounts + gVert * 4u), d.maxContactsPerVert);
    const uint triBeg = pxgArenaU(d.vertTriOffsets + gVert * 4u);
    const uint triEnd = pxgArenaU(d.vertTriOffsets + (gVert + 1u) * 4u);
    const uint hBeg = pxgArenaU(d.vertHingeOffsets + gVert * 4u);
    const uint hEnd = pxgArenaU(d.vertHingeOffsets + (gVert + 1u) * 4u);
#else
    const uint limitCount = residualOnly ? avbdDescPtr->mTotalVerts : colorCount;
    if (tid >= limitCount) return;
    const uint gVert = residualOnly ? tid : avbdDescPtr->mColorVertOrder[colorBeg + tid];
    if (gVert >= avbdDescPtr->mTotalVerts) return;
    const PxgAvbdClothMeta m = avbdDescPtr->mClothMetas[0];
    const float4 cur4 = m.mPositionInvMassPtr[gVert];
    const float invM = cur4.w;
    if (invM <= 0.0f) return;
    const float3 curPos = cur4.xyz;
    const float3 hatPos = avbdDescPtr->mXHat[gVert].xyz;
    const float3 startPos = avbdDescPtr->mXStart[gVert].xyz;
    const float4 dcd4 = avbdDescPtr->mXDcd[gVert];
    const float dt = avbdDescPtr->mDt;
    const uint vc = min(avbdDescPtr->mVertContactCounts[gVert], avbdDescPtr->mMaxContactsPerVert);
    const uint triBeg = avbdDescPtr->mVertTriOffsets[gVert];
    const uint triEnd = avbdDescPtr->mVertTriOffsets[gVert + 1u];
    const uint hBeg = avbdDescPtr->mVertHingeOffsets[gVert];
    const uint hEnd = avbdDescPtr->mVertHingeOffsets[gVert + 1u];
#endif

    // In residualOnly mode, H is only needed when vc > 0 (potential static support plane Schur solve).
    const bool needH = !residualOnly || (vc > 0u);
    const float massTerm = 1.0f / (dt * dt * invM);
    float3 grad = (curPos - hatPos) * massTerm;
    AvbdSym3 H = needH ? avbdSym3Diag(massTerm) : avbdSym3Zero();
    const float maxTravel = needH ? (max(dcd4.w, 0.0f) + max(length(curPos - startPos), length(curPos - dcd4.xyz))) : 0.0f;

    // 1. Corotated membrane triangles
    for (uint it = triBeg; it < triEnd; ++it)
    {
#if PXG_WGSL
        const uint ref = pxgArenaU(d.vertTriRefs + it * 4u);
        const uint gTri = ref >> 2u;
        const uint corner = ref & 3u;
        const uint4 tv = pxgArenaLdUint4(d.triVerts + gTri * 16u);
        const float4 dm = pxgArenaLdFloat4(d.triDmInv + gTri * 16u);
        const float4 tm = pxgArenaLdFloat4(d.triMat + gTri * 16u);
        const float3 x0 = (corner == 0u) ? curPos : pxgArenaLdFloat4(m.posPtr + tv.x * 16u).xyz;
        const float3 x1 = (corner == 1u) ? curPos : pxgArenaLdFloat4(m.posPtr + tv.y * 16u).xyz;
        const float3 x2 = (corner == 2u) ? curPos : pxgArenaLdFloat4(m.posPtr + tv.z * 16u).xyz;
#else
        const uint ref = avbdDescPtr->mVertTriRefs[it];
        const uint gTri = ref >> 2u;
        const uint corner = ref & 3u;
        const uint4 tv = avbdDescPtr->mTriVerts[gTri];
        const float4 dm = avbdDescPtr->mTriDmInv[gTri];
        const float4 tm = avbdDescPtr->mTriMat[gTri];
        const float3 x0 = (corner == 0u) ? curPos : m.mPositionInvMassPtr[tv.x].xyz;
        const float3 x1 = (corner == 1u) ? curPos : m.mPositionInvMassPtr[tv.y].xyz;
        const float3 x2 = (corner == 2u) ? curPos : m.mPositionInvMassPtr[tv.z].xyz;
#endif
        if (tm.x > 0.0f && tm.y > 0.0f)
            avbdEvalCorotatedMembraneSheet(x0, x1, x2, dm, tm.x, tm.y, tm.z, corner, maxTravel, needH, grad, H);
    }

    // 2. Dihedral bending hinges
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
            const float3 x2 = (corner == 2u) ? curPos : pxgArenaLdFloat4(m.posPtr + hv.z * 16u).xyz;
            const float3 x3 = (corner == 3u) ? curPos : pxgArenaLdFloat4(m.posPtr + hv.w * 16u).xyz;
#else
            const float3 x0 = (corner == 0u) ? curPos : avbdDescPtr->mXColorSnap[hv.x].xyz;
            const float3 x1 = (corner == 1u) ? curPos : avbdDescPtr->mXColorSnap[hv.y].xyz;
            const float3 x2 = (corner == 2u) ? curPos : m.mPositionInvMassPtr[hv.z].xyz;
            const float3 x3 = (corner == 3u) ? curPos : m.mPositionInvMassPtr[hv.w].xyz;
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
                grad += dTheta * (k * (sine * hr.y - cosine * hr.z));
                if (needH) avbdSym3AddOuter(H, dTheta, k);
            }
        }
    }

    // 3. Sheet self-contact active forces
    float extraStiff = 0.0f;
    const uint firstForce = AVBD_U(AVBD_DESC,minBoundBits,mMinBoundBits,3u*gVert);
    const uint endForce = AVBD_U(AVBD_DESC,minBoundBits,mMinBoundBits,3u*gVert+2u);
    const float halfSheetR = 0.5f * dcd4.w;
    const uint myColorForce = (!residualOnly && firstForce < endForce) ? AVBD_U(AVBD_DESC,vertColors,mVertColors,gVert) : 0u;
    for (uint ic = firstForce; ic < endForce; ++ic)
    {
        const uint ref = AVBD_U(AVBD_DESC,vertContactRefs,mVertContactRefs,ic);
        const uint row = ref >> 3u;
        const float4 state = AVBD_F4(AVBD_DESC,ogcDualState,mOgcDualState,row);
        const float4 weights = (ref & 4u) != 0u ? AVBD_F4(AVBD_DESC,ogcTan0Mu,mOgcTan0Mu,row) :
            AVBD_F4(AVBD_DESC,ogcWeights,mOgcWeights,row);
        const float weight = weights[ref & 3u];
        const float4 axis = AVBD_F4(AVBD_DESC,ogcNormalC0,mOgcNormalC0,row);
        const float gap = axis.w + avbdSheetMotion(AVBD_DESC, row, axis.xyz, gVert, curPos);
        float force, hessian;
        avbdOgcNormalEnvelope(gap, state.x, state.y, halfSheetR, state.y, force, hessian);
        grad -= axis.xyz * (weight * force);
        if (residualOnly)
        {
            extraStiff += abs(weight) * hessian;
            if (needH) avbdSym3AddOuter(H, axis.xyz, abs(weight) * hessian);
        }
        else if (needH)
        {
            const float sameW = avbdSheetSameColorWeight(AVBD_DESC, row, myColorForce);
            avbdSym3AddOuter(H, axis.xyz, abs(weight) * sameW * hessian);
        }
    }

    // 4. NP rigid support contacts
    bool hasStaticPlane = false;
    for (uint ic = 0u; ic < vc; ++ic)
    {
#if PXG_WGSL
        const uint cref = pxgArenaU(d.vertContactRefs + (gVert * d.maxContactsPerVert + ic) * 4u);
        const uint cIdx = cref >> 2u;
        const uint cSlot = cref & 3u;
        const float4 cSlipK = pxgArenaLdFloat4(d.ogcRigidSlipStiff + cIdx * 16u);
        if (cSlipK.w != AVBD_PRESCRIBED_ROW) continue;
        const uint4 cMeta = pxgArenaLdUint4(d.ogcRigidMeta + cIdx * 16u);
        const uint cArity = cMeta.w;
        const bool cIsDyn = (cMeta.y & 0x80000000u) != 0u;
        const float4 cw = pxgArenaLdFloat4(d.ogcWeights + cIdx * 16u);
        const float wSelf = (cSlot == 0u) ? cw.x : ((cSlot == 1u) ? cw.y : ((cSlot == 2u) ? cw.z : cw.w));
        if (abs(wSelf) < 1.0e-6f) continue;
        if (cArity == 1u && !cIsDyn) { hasStaticPlane = true; continue; }
        const uint4 cv = pxgArenaLdUint4(d.ogcVerts + cIdx * 16u);
        const float4 cn0 = pxgArenaLdFloat4(d.ogcNormalC0 + cIdx * 16u);
        const float4 ct0mu = pxgArenaLdFloat4(d.ogcTan0Mu + cIdx * 16u);
        const float4 cDual = pxgArenaLdFloat4(d.ogcDualState + cIdx * 16u);
        const float3 pA = (cSlot == 0u) ? curPos : ((cv.x != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.x * 16u).xyz : float3(0,0,0));
        const float3 pB = (cSlot == 1u) ? curPos : ((cv.y != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.y * 16u).xyz : float3(0,0,0));
        const float3 pC = (cSlot == 2u) ? curPos : ((cv.z != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.z * 16u).xyz : float3(0,0,0));
        const float3 pD = (cSlot == 3u) ? curPos : ((cv.w != AVBD_MAX_UINT) ? pxgArenaLdFloat4(d.xColorSnap + cv.w * 16u).xyz : float3(0,0,0));
#else
        const uint cref = avbdDescPtr->mVertContactRefs[gVert * avbdDescPtr->mMaxContactsPerVert + ic];
        const uint cIdx = cref >> 2u;
        const uint cSlot = cref & 3u;
        const float4 cSlipK = avbdDescPtr->mOgcRigidSlipStiff[cIdx];
        if (cSlipK.w != AVBD_PRESCRIBED_ROW) continue;
        const uint4 cMeta = avbdDescPtr->mOgcRigidMeta[cIdx];
        const uint cArity = cMeta.w;
        const bool cIsDyn = (cMeta.y & 0x80000000u) != 0u;
        const float4 cw = avbdDescPtr->mOgcWeights[cIdx];
        const float wSelf = (cSlot == 0u) ? cw.x : ((cSlot == 1u) ? cw.y : ((cSlot == 2u) ? cw.z : cw.w));
        if (abs(wSelf) < 1.0e-6f) continue;
        if (cArity == 1u && !cIsDyn) { hasStaticPlane = true; continue; }
        const uint4 cv = avbdDescPtr->mOgcVerts[cIdx];
        const float4 cn0 = avbdDescPtr->mOgcNormalC0[cIdx];
        const float4 ct0mu = avbdDescPtr->mOgcTan0Mu[cIdx];
        const float4 cDual = avbdDescPtr->mOgcDualState[cIdx];
        const float3 pA = (cSlot == 0u) ? curPos : ((cv.x != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.x].xyz : float3(0,0,0));
        const float3 pB = (cSlot == 1u) ? curPos : ((cv.y != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.y].xyz : float3(0,0,0));
        const float3 pC = (cSlot == 2u) ? curPos : ((cv.z != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.z].xyz : float3(0,0,0));
        const float3 pD = (cSlot == 3u) ? curPos : ((cv.w != AVBD_MAX_UINT) ? avbdDescPtr->mXColorSnap[cv.w].xyz : float3(0,0,0));
#endif
        const float3 pMix = pA * cw.x + pB * cw.y + pC * cw.z + pD * cw.w;
        float sn, st;
        const float3 f = avbdSupportForce(cn0, ct0mu, cDual, pMix, sn, st);
        grad += f * wSelf;
        const float w2 = wSelf * wSelf;
        if (residualOnly)
        {
            extraStiff += (cIsDyn ? st : max(sn, st)) * w2;
        }
        else
        {
            avbdSym3AddDiag(H, st * w2);
            avbdSym3AddOuter(H, cn0.xyz, (sn - st) * w2);
        }
    }

    float3 step = float3(0.0f);
    float3 staticNormal = float3(0.0f);
    float3 staticResidual = float3(0.0f);
    bool hasStaticResidual = false;
    if (!residualOnly || hasStaticPlane)
    {
        if (!avbdSolveSym3Packed(H, -grad, step))
        {
#if PXG_WGSL
            pxgArenaSetU(d.ogcCounts + 4u, pxgArenaU(d.ogcCounts + 4u) | 32u);
#else
            InterlockedOr(avbdDescPtr->mOgcCounts[1], 32u);
#endif
            return;
        }
        if (hasStaticPlane)
        {
            uint bestRow = AVBD_MAX_UINT;
            float bestPen = 0.0f, bestGap = 0.0f;
            for (uint ic = 0u; ic < vc; ++ic)
            {
#if PXG_WGSL
                const uint cIdx = pxgArenaU(d.vertContactRefs + (gVert * d.maxContactsPerVert + ic) * 4u) >> 2u;
                const float cKind = pxgArenaLdFloat4(d.ogcRigidSlipStiff + cIdx * 16u).w;
                if (cKind != AVBD_PRESCRIBED_ROW) continue;
                const uint4 cMeta = pxgArenaLdUint4(d.ogcRigidMeta + cIdx * 16u);
                if (cMeta.w != 1u || (cMeta.y & 0x80000000u) != 0u) continue;
                const float4 cn0 = pxgArenaLdFloat4(d.ogcNormalC0 + cIdx * 16u);
#else
                const uint cIdx = avbdDescPtr->mVertContactRefs[gVert * avbdDescPtr->mMaxContactsPerVert + ic] >> 2u;
                const float cKind = avbdDescPtr->mOgcRigidSlipStiff[cIdx].w;
                if (cKind != AVBD_PRESCRIBED_ROW) continue;
                const uint4 cMeta = avbdDescPtr->mOgcRigidMeta[cIdx];
                if (cMeta.w != 1u || (cMeta.y & 0x80000000u) != 0u) continue;
                const float4 cn0 = avbdDescPtr->mOgcNormalC0[cIdx];
#endif
                const float gap = dot(cn0.xyz, curPos) - cn0.w;
                const float pen = gap + dot(cn0.xyz, step);
                if (pen < bestPen) { bestPen = pen; bestGap = gap; bestRow = cIdx; }
            }
            if (bestRow != AVBD_MAX_UINT)
            {
#if PXG_WGSL
                const float4 bPlane = pxgArenaLdFloat4(d.ogcNormalC0 + bestRow * 16u);
                const float4 bAnchorMu = pxgArenaLdFloat4(d.ogcTan0Mu + bestRow * 16u);
                const float bRho = pxgArenaLdFloat4(d.ogcDualState + bestRow * 16u).w;
#else
                const float4 bPlane = avbdDescPtr->mOgcNormalC0[bestRow];
                const float4 bAnchorMu = avbdDescPtr->mOgcTan0Mu[bestRow];
                const float bRho = avbdDescPtr->mOgcDualState[bestRow].w;
#endif
                staticNormal = bPlane.xyz;
                float3 u = float3(0.0f);
                if (avbdSolveSym3Packed(H, staticNormal, u))
                {
                    const float wn = dot(staticNormal, u);
                    if (wn > 0.0f)
                    {
                        const float fn = bestPen / wn;
                        const float3 dpNoFric = step - u * fn;
                        const float3 toTarget = bAnchorMu.xyz - curPos;
                        const float3 dpStick = toTarget - staticNormal * (dot(staticNormal, toTarget) + bestGap);
                        const float3 dsFree = dpNoFric - dpStick;
                        const float dsLen = length(dsFree);
                        const float cap = bAnchorMu.w * (-fn);
                        float alpha = 1.0f;
                        if (cap > 0.0f)
                        {
                            if (dsLen > 0.0f)
                            {
                                const float3 Hds = avbdSym3Mul(H, dsFree);
                                const float q = dot(dsFree, Hds);
                                alpha = q > 0.0f ? max(0.0f, 1.0f - (cap * dsLen) / q) : 0.0f;
                            }
                            else
                            {
                                alpha = 0.0f;
                            }
                        }
                        step = dpStick + dsFree * alpha;
                        if (residualOnly)
                        {
                            const float hTrace = H.d0 + H.d1 + H.d2;
                            const float3 Hn = avbdSym3Mul(H, staticNormal);
                            const float hn = dot(staticNormal, Hn);
                            const float ht = max(massTerm, 0.5f * (hTrace - hn));
                            const float3 gT = grad - staticNormal * dot(staticNormal, grad);
                            const float3 slipVec = -toTarget + staticNormal * dot(staticNormal, toTarget);
                            const float slipLen = length(slipVec);
                            const float stCap = max(bRho / AVBD_SURFACE_CONDITIONING, 2.0f * ht);
                            const float activeSlip = (alpha > 0.0f && dsLen > 0.0f) ? max(slipLen, dsLen) : slipLen;
                            const float st = (cap > 0.0f) ? ((activeSlip * stCap > cap) ? (cap / activeSlip) : stCap) : 0.0f;
                            float3 fric = float3(0.0f);
                            if (cap > 0.0f)
                            {
                                if (alpha > 0.0f && dsLen > 0.0f)
                                {
                                    fric = dsFree * (cap / dsLen);
                                }
                                else
                                {
                                    fric = slipVec * st - gT;
                                    const float fLen = length(fric);
                                    if (fLen > cap && fLen > 0.0f) fric *= (cap / fLen);
                                }
                            }
                            staticResidual = gT + fric;
                            extraStiff += max(max(bRho, hn), st);
                            hasStaticResidual = true;
                        }
                    }
                }
            }
        }
    }

    if (residualOnly)
    {
        if (hasStaticResidual)
        {
#if PXG_WGSL
            pxgArenaStFloat4(d.basisScratch + 32u * gVert, float4(staticResidual, extraStiff));
            pxgArenaStFloat4(d.basisScratch + 32u * gVert + 16u, float4(staticNormal, 0.0f));
#else
            avbdDescPtr->mBasisScratch[2u * gVert] = float4(staticResidual, extraStiff);
            avbdDescPtr->mBasisScratch[2u * gVert + 1u] = float4(staticNormal, 0.0f);
#endif
            return;
        }
        float3 normal = float3(0.0f);
        float inward = 0.0f;
        if (vc > 0u)
        {
            const float3 p = abs(curPos);
            const float guard = 8.0f * 1.1920929e-7f * (1.0f + max(p.x, max(p.y, p.z)));
            uint first;
            const uint last = avbdSupportRange(AVBD_DESC, gVert, first);
            for (uint j = first; j < last; ++j)
            {
                const uint i = AVBD_U(AVBD_DESC,vertContactRefs,mVertContactRefs,j) >> 2u;
                const float kind = AVBD_F4(AVBD_DESC,ogcRigidSlipStiff,mOgcRigidSlipStiff,i).w;
                if (kind == 0.0f) break;
                if (kind != AVBD_PRESCRIBED_ROW) continue;
                const float4 plane = AVBD_F4(AVBD_DESC,ogcNormalC0,mOgcNormalC0,i);
                const float load = dot(plane.xyz, grad);
                if (dot(plane.xyz, curPos) - plane.w <= guard && load > inward)
                {
                    normal = plane.xyz;
                    inward = load;
                }
            }
        }
#if PXG_WGSL
        pxgArenaStFloat4(d.basisScratch + 32u * gVert, float4(grad - normal * inward, extraStiff));
        pxgArenaStFloat4(d.basisScratch + 32u * gVert + 16u, float4(normal, 0.0f));
#else
        avbdDescPtr->mBasisScratch[2u * gVert] = float4(grad - normal * inward, extraStiff);
        avbdDescPtr->mBasisScratch[2u * gVert + 1u] = float4(normal, 0.0f);
#endif
        return;
    }

    const float3 p = avbdProjectSupports(AVBD_DESC, gVert, curPos + step, invM, false);
    const float3 accepted = avbdProjectFeaturePlanes(AVBD_DESC, gVert, startPos, p, curPos);
#if PXG_WGSL
    pxgArenaStFloat4(m.posPtr + gVert * 16u, float4(accepted, invM));
#else
    m.mPositionInvMassPtr[gVert] = float4(accepted, invM);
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
[numthreads(128, 1, 1)]
void avbd_clothSheetPrimalLaunch(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID,
    AVBD_GLOBAL_ARG avbdDescPtr, uint colorBeg, uint colorCount, uint iter)
{
    avbdClothNodeSheet<false>(tid, gtid, avbdDescPtr, colorBeg, colorCount);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbd_clothResidualLaunch(uint3 tid : SV_DispatchThreadID, AVBD_GLOBAL_ARG desc, uint level)
{
    // The residual covers all colors. avbdClothNode reads the full range.
    avbdClothNode(tid, desc, 0u, 0u, true);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbd_clothSheetResidualLaunch(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID,
    AVBD_GLOBAL_ARG desc, uint level)
{
    avbdClothNodeSheet<true>(tid, gtid, desc, 0u, 0u);
}

#if PXG_WGSL
#define BASIS_REC(i) pxgArenaLdUint4(d.basisData + (i)*16u)
#define BASIS_GET(i) pxgArenaLdFloat4(d.basisScratch + (i)*16u)
#define BASIS_SET(i,v) pxgArenaStFloat4(d.basisScratch + (i)*16u, v)
#define BASIS_POS(i) pxgArenaLdFloat4(d.xColorSnap + (i)*16u)
#define BASIS_START(i) pxgArenaLdFloat4(d.xStart + (i)*16u)
#else
#define BASIS_REC(i) desc->mBasisData[i]
#define BASIS_GET(i) desc->mBasisScratch[i]
#define BASIS_SET(i,v) desc->mBasisScratch[i] = v
#define BASIS_POS(i) desc->mXColorSnap[i]
#define BASIS_START(i) desc->mXStart[i]
#endif

// One support per group. Portable across subgroup widths including devices
// without shader-subgroups. The three sums share the same synchronization.
groupshared float4 avbdMassCenter[32];
groupshared float4 avbdForceSecond[32];
groupshared float4 avbdMomentExtra[32];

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
    const uint mode = level >> 8u;
    const uint lvl = level & 0xFFu;
    const uint i = group.x, lane = local.x;
    const uint4 header = BASIS_REC(lvl);
    const uint4 range = BASIS_REC(header.x+i);
    float3 pivot = float3(0.0f);
    if (mode == 0u && range.x < range.y)
        pivot = BASIS_POS(BASIS_REC(header.y+range.x).x).xyz;
    float4 center = float4(0.0f), force = float4(0.0f), momentExtra = float4(0.0f);
    for (uint j = range.x + lane; j < range.y; j += 32u)
    {
        const uint4 term = BASIS_REC(header.y+j);
        const float invM = BASIS_START(term.x).w;
        if (invM > 0.0f)
        {
            const float weight = asfloat(term.y);
            const float mass = weight / invM;
            const float4 f4 = BASIS_GET(2u*term.x);
            if (mode == 0u)
            {
                const float3 x = BASIS_POS(term.x).xyz;
                const float3 f = f4.xyz * weight;
                const float3 arm = x - pivot;
                center += float4(arm*mass, mass);
                force += float4(f, dot(arm,arm)*mass);
                momentExtra += float4(cross(arm,f), f4.w * weight);
            }
            else if (mode == 1u)
            {
                // restrictSurfaceElastic: exact cooked FE diagonal (range.w)
                center += float4(0.0f, 0.0f, 0.0f, mass);
                force += float4(f4.xyz * weight, 0.0f);
            }
            else
            {
                // restrictSurfaceSlip: mass-weighted finest-basis slip smoothing
                center += float4(0.0f, 0.0f, 0.0f, mass);
                force += float4(f4.xyz * mass, 0.0f);
            }
        }
    }
    avbdMassCenter[lane] = center;
    avbdForceSecond[lane] = force;
    avbdMomentExtra[lane] = momentExtra;
    [unroll]
    for (uint stride = 16u; stride > 0u; stride >>= 1u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride)
        {
            avbdMassCenter[lane] += avbdMassCenter[lane+stride];
            avbdForceSecond[lane] += avbdForceSecond[lane+stride];
            avbdMomentExtra[lane] += avbdMomentExtra[lane+stride];
        }
    }
    if (lane == 0u)
    {
        center = avbdMassCenter[0];
        force = avbdForceSecond[0];
        momentExtra = avbdMomentExtra[0];
        const uint outBase = 2u*count + 3u*i;
        if (mode == 0u)
        {
            const float diagonal = asfloat(range.z) + momentExtra.w + center.w/(dt*dt);
            const float3 delta = diagonal > 0.0f ? -force.xyz/diagonal : float3(0.0f);
            const float3 c = center.w > 0.0f ? center.xyz/center.w : float3(0.0f);
            const float radius2 = center.w > 0.0f ? force.w/center.w - dot(c,c) : 0.0f;
            const float3 rotation = radius2 > 0.0f && diagonal > 0.0f ?
                -(momentExtra.xyz-cross(c,force.xyz))/(diagonal*radius2) : float3(0.0f);
            BASIS_SET(outBase, float4(delta, 0.0f));
            BASIS_SET(outBase+1u, float4(pivot+c, 0.0f));
            BASIS_SET(outBase+2u, float4(rotation, 0.0f));
        }
        else if (mode == 1u)
        {
            const float diagonal = asfloat(range.w) + center.w/(dt*dt);
            const float3 el = diagonal > 0.0f ? force.xyz / diagonal : float3(0.0f);
            BASIS_SET(outBase, float4(el, 0.0f));
        }
        else
        {
            const float3 sl = center.w > 0.0f ? force.xyz / center.w : float3(0.0f);
            BASIS_SET(outBase, float4(sl, 0.0f));
        }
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

#undef BASIS_START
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
    if (nbObs > 0u)
    {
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
    }

    // B. Update shared cloth-cloth / NP rigid OGC dual state
    const uint sharedStart = AVBD_SCALAR(AVBD_DESC,sheetRadius,mSheetRadius)>0.0f ?
        AVBD_U(AVBD_DESC,ogcCounts,mOgcCounts,3u) : ogcCnt;
#if PXG_WGSL
    const bool singleCloth = (d.nbActiveCloths == 1u);
    const AvbdClothMetaW mZero = avbdLdMetaW(d.clothMetas, 0u);
#else
    const bool singleCloth = (avbdDescPtr->mNbActiveCloths == 1u);
    const PxgAvbdClothMeta mZero = avbdDescPtr->mClothMetas[0];
#endif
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
        if (singleCloth)
        {
            if (cv.x != AVBD_MAX_UINT) pA = pxgArenaLdFloat4(mZero.posPtr + cv.x * 16u).xyz;
            if (cv.y != AVBD_MAX_UINT) pB = pxgArenaLdFloat4(mZero.posPtr + cv.y * 16u).xyz;
            if (cv.z != AVBD_MAX_UINT) pC = pxgArenaLdFloat4(mZero.posPtr + cv.z * 16u).xyz;
            if (cv.w != AVBD_MAX_UINT) pD = pxgArenaLdFloat4(mZero.posPtr + cv.w * 16u).xyz;
        }
        else
        {
            if (cv.x != AVBD_MAX_UINT) { const uint sA = avbdFindClothSlotW(d, cv.x); const AvbdClothMetaW mA = avbdLdMetaW(d.clothMetas, sA); pA = pxgArenaLdFloat4(mA.posPtr + (cv.x - mA.vertBase) * 16u).xyz; }
            if (cv.y != AVBD_MAX_UINT) { const uint sB = avbdFindClothSlotW(d, cv.y); const AvbdClothMetaW mB = avbdLdMetaW(d.clothMetas, sB); pB = pxgArenaLdFloat4(mB.posPtr + (cv.y - mB.vertBase) * 16u).xyz; }
            if (cv.z != AVBD_MAX_UINT) { const uint sC = avbdFindClothSlotW(d, cv.z); const AvbdClothMetaW mC = avbdLdMetaW(d.clothMetas, sC); pC = pxgArenaLdFloat4(mC.posPtr + (cv.z - mC.vertBase) * 16u).xyz; }
            if (cv.w != AVBD_MAX_UINT) { const uint sD = avbdFindClothSlotW(d, cv.w); const AvbdClothMetaW mD = avbdLdMetaW(d.clothMetas, sD); pD = pxgArenaLdFloat4(mD.posPtr + (cv.w - mD.vertBase) * 16u).xyz; }
        }
#else
        const uint4 cv = avbdDescPtr->mOgcVerts[cIdx];
        const float4 cw = avbdDescPtr->mOgcWeights[cIdx];
        const float4 cn0 = avbdDescPtr->mOgcNormalC0[cIdx];
        const float4 ct0mu = avbdDescPtr->mOgcTan0Mu[cIdx];
        const float4 ct1r = avbdDescPtr->mOgcTan1Radius[cIdx];
        const float4 cSlipK = avbdDescPtr->mOgcRigidSlipStiff[cIdx];
        const float4 prevD = avbdDescPtr->mOgcDualState[cIdx];

        float3 pA = float3(0,0,0), pB = float3(0,0,0), pC = float3(0,0,0), pD = float3(0,0,0);
        if (singleCloth)
        {
            if (cv.x != AVBD_MAX_UINT) pA = mZero.mPositionInvMassPtr[cv.x].xyz;
            if (cv.y != AVBD_MAX_UINT) pB = mZero.mPositionInvMassPtr[cv.y].xyz;
            if (cv.z != AVBD_MAX_UINT) pC = mZero.mPositionInvMassPtr[cv.z].xyz;
            if (cv.w != AVBD_MAX_UINT) pD = mZero.mPositionInvMassPtr[cv.w].xyz;
        }
        else
        {
            if (cv.x != AVBD_MAX_UINT) { const uint sA = avbdFindClothSlot(avbdDescPtr, cv.x); const PxgAvbdClothMeta mA = avbdDescPtr->mClothMetas[sA]; pA = mA.mPositionInvMassPtr[cv.x - mA.mVertBase].xyz; }
            if (cv.y != AVBD_MAX_UINT) { const uint sB = avbdFindClothSlot(avbdDescPtr, cv.y); const PxgAvbdClothMeta mB = avbdDescPtr->mClothMetas[sB]; pB = mB.mPositionInvMassPtr[cv.y - mB.mVertBase].xyz; }
            if (cv.z != AVBD_MAX_UINT) { const uint sC = avbdFindClothSlot(avbdDescPtr, cv.z); const PxgAvbdClothMeta mC = avbdDescPtr->mClothMetas[sC]; pC = mC.mPositionInvMassPtr[cv.z - mC.mVertBase].xyz; }
            if (cv.w != AVBD_MAX_UINT) { const uint sD = avbdFindClothSlot(avbdDescPtr, cv.w); const PxgAvbdClothMeta mD = avbdDescPtr->mClothMetas[sD]; pD = mD.mPositionInvMassPtr[cv.w - mD.mVertBase].xyz; }
        }
#endif
        const float3 pMix = pA * cw.x + pB * cw.y + pC * cw.z + pD * cw.w;
        const float3 n = cn0.xyz;
        const float dist = (cSlipK.w > 0.5f) ? (dot(pMix, n) - cn0.w) : dot(pMix, n);
        if (cSlipK.w == AVBD_PRESCRIBED_ROW)
        {
            float sn, st;
            const float3 f = avbdSupportForce(cn0,ct0mu,prevD,pMix,sn,st);
            const bool cIsDyn = (AVBD_U4(AVBD_DESC,ogcRigidMeta,mOgcRigidMeta,cIdx).y & 0x80000000u) != 0u;
            const float nextRho = (cIsDyn && sn > 0.0f) ? min(prevD.w * 4.0f, 1.0e9f) : prevD.w;
#if PXG_WGSL
            pxgArenaStFloat4(d.ogcDualState + cIdx * 16u, float4(f,nextRho));
#else
            avbdDescPtr->mOgcDualState[cIdx] = float4(f,nextRho);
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
        pxgArenaSetU(femClothsd + m.remapIndex * 400u + 380u, 1u);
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


#endif
