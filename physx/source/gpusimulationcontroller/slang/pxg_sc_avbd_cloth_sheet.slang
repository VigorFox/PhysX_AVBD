// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// GPU AVBD cloth pre-integration, sheet pair/plane compilation, rigid/cloth contact compile, warm predict, and snapshot kernels.

#ifndef PXG_SC_AVBD_CLOTH_SHEET_SLANG_H
#define PXG_SC_AVBD_CLOTH_SHEET_SLANG_H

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
    pxgArenaSetU(a.ogcCounts + 4u, pxgArenaU(a.ogcCounts + 4u) | code);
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
#if PXG_WGSL
    return a.sheetRadius > 0.0f ? g : (g * (dt*dt*invMass));
#else
    return a->mSheetRadius > 0.0f ? g : (g * (dt*dt*invMass));
#endif
}

// Seed only tangential slip using lumped row-sum leverage (SurfaceSupport.cuh).
float3 avbdSurfaceSlipSeed(AVBD_TABLE a, uint v, float invMass)
{
    uint first;
    const uint last = avbdSupportRange(a,v,first);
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
        leverage += w*invMass*impulse.w;
    }
    return slide/max(1.0f,leverage);
}

// The single-chart prefix ends before the first three-bit self reference.
uint avbdSupportRange(AVBD_TABLE a, uint v, out uint first)
{
#if PXG_WGSL
    const uint capacity = a.maxContactsPerVert;
    const bool enabled = a.nbObstacles == 0u && (a.nbHandledObsNodes != 0u || a.sheetRadius > 0.0f);
#else
    const uint capacity = a->mMaxContactsPerVert;
    const bool enabled = a->mNbObstacles == 0u && (a->mNbHandledObsNodes != 0u || a->mSheetRadius > 0.0f);
#endif
    first = v*capacity;
    return first + (enabled ? min(AVBD_U(a,vertContactCounts,mVertContactCounts,v),capacity) : 0u);
}

float3 avbdProjectSupports(AVBD_TABLE a, uint v, float3 p, float invMass, bool seed, bool useHat = false)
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
        const uint ref = AVBD_U(a,vertContactRefs,mVertContactRefs,j);
        const uint i = ref >> 2u;
        const float kind = AVBD_F4(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,i).w;
        if (kind == 0.0f) break;
        if (kind != AVBD_PRESCRIBED_ROW) continue;
        const uint4 meta = AVBD_U4(a,ogcRigidMeta,mOgcRigidMeta,i);
        if ((meta.y & 0x80000000u) != 0u) continue;
        const float4 plane = AVBD_F4(a,ogcNormalC0,mOgcNormalC0,i);
        if (meta.w == 1u || (meta.y & 0x40000000u) != 0u)
        {
            p += plane.xyz*max(0.0f,plane.w-dot(plane.xyz,p));
        }
        else if (meta.w == 3u)
        {
            // Overhanging triangle on a sharp rigid corner/edge (SurfaceSupport.cuh):
            // project only the barycentric contact point with minimum-norm weights.
            const uint slot = ref & 3u;
            const float4 w4 = AVBD_F4(a,ogcWeights,mOgcWeights,i);
            const float wk = w4[slot];
            if (wk > 0.0f)
            {
                const uint4 vs = AVBD_U4(a,ogcVerts,mOgcVerts,i);
                float3 cp = float3(0.0f);
                float w2 = 0.0f;
                [unroll]
                for (uint k=0u; k<3u; ++k)
                {
                    const float wj = w4[k];
                    w2 += wj * wj;
                    const float3 xj = (k == slot) ? p
                        : (useHat ? AVBD_F4(a,xHat,mXHat,vs[k]).xyz
                                  : AVBD_F4(a,xColorSnap,mXColorSnap,vs[k]).xyz);
                    cp += xj * wj;
                }
                const float pen = dot(plane.xyz, cp) - plane.w;
                if (pen < 0.0f && w2 > 0.0f)
                    p -= plane.xyz * (pen * (wk / w2));
            }
        }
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
        pxgArenaSetU(d.ogcCounts + 20u, 0u);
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
        if (d.nbObstacles == 0u && (d.nbHandledObsNodes != 0u || d.sheetRadius > 0.0f) && d.basisScratch != 0u)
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
        avbdDescPtr->mOgcCounts[5] = 0u;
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
        if (avbdDescPtr->mNbObstacles == 0u && (avbdDescPtr->mNbHandledObsNodes != 0u || avbdDescPtr->mSheetRadius > 0.0f) &&
            uint64_t(avbdDescPtr->mBasisScratch) != 0ull)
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
    if (base > 0u && base <= 128u && base < leaves)
    {
        for (uint curBase = base; curBase > 0u; curBase >>= 1u)
        {
            if (f < curBase)
            {
                const uint curIdx = faces + curBase + f;
                const uint first = faces + 2u * (curBase + f);
                const AvbdSweepBox c0 = avbdLoadBox(buf, first);
                const AvbdSweepBox c1 = avbdLoadBox(buf, first + 1u);
                const float3 lo = min(c0.lo, c1.lo);
                const float3 hi = max(c0.hi, c1.hi);
                AVBD_SWEEP_STORE(buf, 4u * curIdx, asuint(float2(lo.x, hi.x)));
                AVBD_SWEEP_STORE(buf, 4u * curIdx + 1u, asuint(float2(lo.y, hi.y)));
                AVBD_SWEEP_STORE(buf, 4u * curIdx + 2u, asuint(float2(lo.z, hi.z)));
            }
            pxgStorageGroupBarrier();
        }
        return;
    }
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

    // Keep the hard geometric plane margin well inside the smooth OGC barrier
    // radius (0.5 * radius) so resting layers settle smoothly under the OGC
    // potential instead of locking against floor == 0 walls (SurfacePairDomain.cuh).
    const float margin = 0.5f*min(best.gap,material ? max(eps, 0.05f*radius) : eps);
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
    // Spell out the fixed six-corner stencil and skip zero-weight corners.
    const uint3 p = AVBD_U4(a,ogcVerts,mOgcVerts,row).xyz;
    const uint3 q = AVBD_U4(a,ogcRigidMeta,mOgcRigidMeta,row).xyz;
    const float3 w = AVBD_F4(a,ogcWeights,mOgcWeights,row).xyz;
    const float3 u = AVBD_F4(a,ogcTan0Mu,mOgcTan0Mu,row).xyz;
    float3 motion = float3(0.0f);
    if (w.x != 0.0f) motion += avbdCornerMotion(a,p.x,dest,current)*w.x;
    if (w.y != 0.0f) motion += avbdCornerMotion(a,p.y,dest,current)*w.y;
    if (w.z != 0.0f) motion += avbdCornerMotion(a,p.z,dest,current)*w.z;
    if (u.x != 0.0f) motion += avbdCornerMotion(a,q.x,dest,current)*u.x;
    if (u.y != 0.0f) motion += avbdCornerMotion(a,q.y,dest,current)*u.y;
    if (u.z != 0.0f) motion += avbdCornerMotion(a,q.z,dest,current)*u.z;
    return dot(n,motion);
}

// Sum |w_a| over corners sharing myColor so parallel same-color OGC updates
// majorize (sum_{same} w_a dx_a)^2 and cannot ping-pong on folded piles (SurfacePrimal.cuh).
float avbdSheetSameColorWeight(AVBD_TABLE a, uint row, uint myColor)
{
    const uint4 ia = AVBD_U4(a,ogcVerts,mOgcVerts,row);
    const uint4 ib = AVBD_U4(a,ogcRigidMeta,mOgcRigidMeta,row);
    const float3 wa = AVBD_F4(a,ogcWeights,mOgcWeights,row).xyz;
    const float3 wb = AVBD_F4(a,ogcTan0Mu,mOgcTan0Mu,row).xyz;
    float sameW = 0.0f;
    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        if (k < ia.w && wa[k] != 0.0f && AVBD_U(a,vertColors,mVertColors,ia[k]) == myColor)
            sameW += abs(wa[k]);
        if (k < ib.w && wb[k] != 0.0f && AVBD_U(a,vertColors,mVertColors,ib[k]) == myColor)
            sameW += abs(wb[k]);
    }
    return sameW;
}

void avbdSheetUpdate(AVBD_TABLE a, uint row, bool dual, bool recenter)
{
    const float4 axis = AVBD_F4(a,ogcNormalC0,mOgcNormalC0,row);
    if (dual)
    {
        float4 state = AVBD_F4(a,ogcDualState,mOgcDualState,row);
        if (state.y>0.0f)
        {
            const float gap = axis.w+avbdSheetMotion(a,row,axis.xyz,AVBD_MAX_UINT,float3(0));
            const float radius = 0.5f*AVBD_SCALAR(a,sheetRadius,mSheetRadius);
            state.x = -avbdOgcNormalResolvent(-state.x-state.y*gap,state.y,radius,state.y);
            AVBD_STORE(a,ogcDualState,mOgcDualState,row,state);
        }
    }
    if (recenter)
    {
        const float4 lower0 = AVBD_F4(a,ogcTan1Radius,mOgcTan1Radius,row);
        const float4 lower1 = AVBD_F4(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,row);
        float2 slack = float2(3.4e38f);
        [unroll]
        for (uint side=0u;side<2u;++side)
        {
            const uint4 ids = side==0u ? AVBD_U4(a,ogcVerts,mOgcVerts,row) : AVBD_U4(a,ogcRigidMeta,mOgcRigidMeta,row);
            const float4 lower = side==0u ? lower0 : lower1;
            const float3 n = side==0u ? axis.xyz : -axis.xyz;
            for (uint k=0u;k<ids.w;++k)
            {
                const float3 x = AVBD_F4(a,xStart,mXStart,ids[k]).xyz;
                const float3 y = AVBD_F4(a,xColorSnap,mXColorSnap,ids[k]).xyz;
                slack[side] = min(slack[side],dot(n,y-x)-lower[k]-avbdRoundoff(x));
            }
        }
        const float dz = 0.5f*(max(0.0f,slack.x)-max(0.0f,slack.y));
        if (dz != 0.0f)
        {
            AVBD_STORE(a,ogcTan1Radius,mOgcTan1Radius,row,float4(lower0.xyz + dz, 0.0f));
            AVBD_STORE(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,row,float4(lower1.xyz - dz, 0.0f));
        }
    }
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
    const float lower = pxgArenaF(floors+16u*i+4u*(ref&3u));
#else
    const float4 floors = second ? a->mOgcRigidSlipStiff[i] : a->mOgcTan1Radius[i];
    const float lower = floors[ref&3u];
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

float3 avbdClipSurfaceCapsule(float3 start, float3 travel, float travelSq, float radius, float3 p)
{
    const float3 foot = start + travel * (travelSq > 0.0f ? saturate(dot(p - start, travel) / travelSq) : 0.0f);
    const float3 corr = p - foot;
    const float len = length(corr);
    return len > radius ? (foot + corr * (radius / len)) : p;
}

float avbdSheetFeatureLower(AVBD_TABLE a, uint i, uint corner, bool second, bool seedOnly, float curProj)
{
#if PXG_WGSL
    const uint floors = second ? a.ogcRigidSlipStiff : a.ogcTan1Radius;
    float lower = pxgArenaF(floors + 16u*i + 4u*corner);
#else
    const float4 floors = second ? a->mOgcRigidSlipStiff[i] : a->mOgcTan1Radius[i];
    float lower = floors[corner];
#endif
    if (seedOnly)
    {
        // Keep kinematic initial seeding from crushing resting layers inside
        // the smooth OGC barrier; primal solves smoothly below (SurfaceOgc.cuh).
        const uint iaW = AVBD_U4(a,ogcVerts,mOgcVerts,i).w;
        const float rho = AVBD_F4(a,ogcDualState,mOgcDualState,i).y;
        if (iaW == 3u && rho > 0.0f)
        {
            const float fGap = AVBD_F4(a,ogcNormalC0,mOgcNormalC0,i).w;
            const float r = AVBD_SCALAR(a,sheetRadius,mSheetRadius);
            const float pad = 0.5f * (min(fGap, 0.5f * r) - min(fGap, 0.05f * r));
            lower = min(max(lower, curProj), lower + max(0.0f, pad));
        }
    }
    return lower;
}

float3 avbdProjectFeaturePlanes(AVBD_TABLE a, uint v, float3 start, float3 p, float3 accepted, bool seedOnly = false)
{
    const float4 seed = AVBD_F4(a,xDcd,mXDcd,v);
    const float3 travel = seed.xyz - start;
    const float travelSq = dot(travel, travel);
    p = avbdClipSurfaceCapsule(start, travel, travelSq, seed.w, p);

    const uint first = AVBD_U(a,minBoundBits,mMinBoundBits,3u*v);
    const uint end = AVBD_U(a,minBoundBits,mMinBoundBits,3u*v+1u);
    if (first >= end) return p;

    const float guard = 0.5f * avbdRoundoff(start);
    const float3 disp = p - accepted;
    const float3 accRel = accepted - start;
    float fraction = 1.0f;
    float3 hitNormal = float3(0.0f);
    bool hitPlane = false;
    for (uint j = first; j < end; ++j)
    {
        const uint ref = AVBD_U(a,vertContactRefs,mVertContactRefs,j);
        const uint i = ref >> 3u;
        const bool second = (ref & 4u) != 0u;
        const float signN = second ? -1.0f : 1.0f;
        const float3 n = signN * AVBD_F4(a,ogcNormalC0,mOgcNormalC0,i).xyz;
        const float value = dot(n, disp);
        if (value < 0.0f)
        {
            const float accProj = dot(n, accRel);
            const float lower = avbdSheetFeatureLower(a, i, ref & 3u, second, seedOnly, accProj);
            const float slack = accProj - lower;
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
    const float3 hitP = accepted + disp * fraction;
    if (!hitPlane) return hitP;

    // Stage 2: Slide remaining displacement tangentially along the blocking plane
    // without multi-plane wedge extrusion, keeping rigid/capsule/OGC feasibility.
    const float3 rem = p - hitP;
    const float3 remT = rem - hitNormal * dot(hitNormal, rem);
    if (dot(remT, remT) <= guard * guard) return hitP;

    float3 slideCand = avbdProjectSupports(a, v, hitP + remT, 0.0f, false, seedOnly);
    slideCand = avbdClipSurfaceCapsule(start, travel, travelSq, seed.w, slideCand);
    const float3 slideDisp = slideCand - hitP;
    if (dot(slideDisp, disp) <= 0.0f) return hitP;

    const float3 hitRel = hitP - start;
    float slideFrac = 1.0f;
    for (uint j = first; j < end; ++j)
    {
        const uint ref = AVBD_U(a,vertContactRefs,mVertContactRefs,j);
        const uint i = ref >> 3u;
        const bool second = (ref & 4u) != 0u;
        const float signN = second ? -1.0f : 1.0f;
        const float3 n = signN * AVBD_F4(a,ogcNormalC0,mOgcNormalC0,i).xyz;
        const float value = dot(n, slideDisp);
        if (value < 0.0f)
        {
            const float hitProj = dot(n, hitRel);
            const float lower = avbdSheetFeatureLower(a, i, ref & 3u, second, seedOnly, hitProj);
            const float slack = hitProj - lower;
            if (slack + value < 0.0f)
            {
                const float frac = max(0.0f, slack) / (-value);
                slideFrac = min(slideFrac, frac);
                if (slideFrac <= 0.0f) return hitP;
            }
        }
    }
    return hitP + slideDisp * slideFrac;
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
        const float3 slip = start.w>0.0f ? avbdSurfaceSlipSeed(a,v,start.w) : float3(0.0f);
        pxgArenaStFloat4(a.basisScratch+32u*v,float4(slip,0.0f));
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
        const float3 slip = start.w>0.0f ? avbdSurfaceSlipSeed(a,v,start.w) : float3(0.0f);
        a->mBasisScratch[2u*v] = float4(slip,0.0f);
#endif
        return;
    }
    if (phase==3u)
    {
        float3 slip = float3(0.0f);
        if (start.w > 0.0f)
        {
#if PXG_WGSL
            const uint count = a.totalVerts;
            const uint base = pxgArenaLdUint4(a.basisData + 0u).z + 2u*v;
            const uint4 ids = pxgArenaLdUint4(a.basisData + base*16u);
            const float4 weights = asfloat(pxgArenaLdUint4(a.basisData + (base+1u)*16u));
            [unroll]
            for (uint k=0u; k<4u; ++k)
                slip += pxgArenaLdFloat4(a.basisScratch + (2u*count + 3u*ids[k])*16u).xyz * weights[k];
#else
            const uint count = a->mTotalVerts;
            const uint base = a->mBasisData[0].z + 2u*v;
            const uint4 ids = a->mBasisData[base];
            const float4 weights = asfloat(a->mBasisData[base+1u]);
            [unroll]
            for (uint k=0u; k<4u; ++k)
                slip += a->mBasisScratch[2u*count + 3u*ids[k]].xyz * weights[k];
#endif
        }
        float3 seed = start.w>0.0f ? avbdProjectSupports(a,v,hat.xyz+slip,start.w,false,true) : start.xyz;
        if (start.w > 0.0f)
        {
            // Expand OGC swept capsule to cover predicted dynamic-rigid impact travel.
            uint first;
            const uint last = avbdSupportRange(a,v,first);
            for (uint j=first; j<last; ++j)
            {
                const uint i = AVBD_U(a,vertContactRefs,mVertContactRefs,j) >> 2u;
                const float4 slipK = AVBD_F4(a,ogcRigidSlipStiff,mOgcRigidSlipStiff,i);
                if (slipK.w == 0.0f) break;
                if (slipK.w != AVBD_PRESCRIBED_ROW) continue;
                if ((AVBD_U4(a,ogcRigidMeta,mOgcRigidMeta,i).y & 0x80000000u) == 0u) continue;
                const float4 plane = AVBD_F4(a,ogcNormalC0,mOgcNormalC0,i);
                const float pen = dot(plane.xyz, seed) - plane.w;
                if (pen < 0.0f)
                {
                    const float share = start.w / max(1.0e-12f, start.w + slipK.x);
                    seed -= plane.xyz * (pen * share);
                }
            }
        }
        AVBD_STORE(a,xDcd,mXDcd,v,float4(seed,AVBD_SCALAR(a,sheetRadius,mSheetRadius)));
        return;
    }
    const float3 accepted = phase==1u ? start.xyz : AVBD_F4(a,xColorSnap,mXColorSnap,v).xyz;
    const float3 seed = AVBD_F4(a,xDcd,mXDcd,v).xyz;
    const float3 p = start.w>0.0f ? avbdProjectFeaturePlanes(a,v,start.xyz,seed,accepted,true) : start.xyz;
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
#if PXG_WGSL
        const bool useCoarseElastic = d.basisData != 0u && d.sheetRadius > 0.0f;
        const uint basisVertCount = d.totalVerts;
        const uint coarseInterpBase = useCoarseElastic ? pxgArenaLdUint4(d.basisData + 32u).z : 0u;
#else
        const bool useCoarseElastic = avbdDescPtr->mBasisData != (uint4*)0 && avbdDescPtr->mSheetRadius > 0.0f;
        const uint basisVertCount = avbdDescPtr->mTotalVerts;
        const uint coarseInterpBase = useCoarseElastic ? avbdDescPtr->mBasisData[2].z : 0u;
#endif
        for (uint k=0u; k<arity; ++k)
        {
            const uint v = verts[k];
            const float4 hat = AVBD_F4(AVBD_DESC,xHat,mXHat,v);
            mobility += weights[k]*weights[k]*hat.w;
            anchor += weights[k]*AVBD_F4(AVBD_DESC,xStart,mXStart,v).xyz;
            predicted += weights[k]*hat.xyz;
            if (useCoarseElastic)
            {
#if PXG_WGSL
                const uint recBase = coarseInterpBase + 2u*v;
                const uint4 ids = pxgArenaLdUint4(d.basisData + recBase*16u);
                const float4 bw = asfloat(pxgArenaLdUint4(d.basisData + (recBase+1u)*16u));
                float3 el = float3(0.0f);
                [unroll]
                for (uint c=0u; c<4u; ++c)
                    el += pxgArenaLdFloat4(d.basisScratch + (2u*basisVertCount + 3u*ids[c])*16u).xyz * bw[c];
                elastic += weights[k]*el;
#else
                const uint recBase = coarseInterpBase + 2u*v;
                const uint4 ids = avbdDescPtr->mBasisData[recBase];
                const float4 bw = asfloat(avbdDescPtr->mBasisData[recBase+1u]);
                float3 el = float3(0.0f);
                [unroll]
                for (uint c=0u; c<4u; ++c)
                    el += avbdDescPtr->mBasisScratch[2u*basisVertCount + 3u*ids[c]].xyz * bw[c];
                elastic += weights[k]*el;
#endif
            }
            else
            {
#if PXG_WGSL
                if (d.basisScratch != 0u)
                    elastic += weights[k]*pxgArenaLdFloat4(d.basisScratch + (2u*v)*16u).xyz;
#else
                if (uint64_t(avbdDescPtr->mBasisScratch) != 0ull)
                    elastic += weights[k]*avbdDescPtr->mBasisScratch[2u*v].xyz;
#endif
            }
        }

        if (!(mobility > 0.0f)) continue;
        if (!(abs(dot(normalPen.xyz,normalPen.xyz)-1.0f) < 1.e-3f) || !isfinite(gap))
        {
            if (prescribed) avbdRowError(AVBD_DESC, 2u);
            continue;
        }

        float4 plane, anchorMu, seed, slip, dual;
        float3 n = normalPen.xyz;
        float3 end = anchor;
        float3 elasticEnd = elastic;
        uint dynRb = 0u;
        bool isDynRigid = false;
        float rigidMobility = 0.0f;
        float3 localAnchor = float3(0.0f);
        float3 localNormal = normalPen.xyz;
        if (prescribed)
        {
#if PXG_WGSL
            const PxgAvbdAnalyticObstacle body = avbdLdObsW(d.obstacles,support);
            const uint material = rigidMatsPtr + 24u*matId;
            mu = pxgFcCombineScalars(pxgArenaF(material),mu,int(pxgArenaLdU8(material + 18u)));
#else
            const PxgAvbdAnalyticObstacle body = avbdDescPtr->mObstacles[support];
            mu = pxgFcCombineScalars(rigidMatsPtr[matId].dynamicFriction,mu,int(rigidMatsPtr[matId].fricCombineMode));
#endif
            n = avbdQuatRotate(body.mQuat,normalPen.xyz);
            end = body.mComPad.xyz + avbdQuatRotate(body.mQuat,
                (anchor-body.mComPad.xyz) + body.mLinVelRest.xyz*dt);
            elasticEnd = avbdQuatRotate(body.mQuat, elastic);
        }
        else
        {
            if (matId < matCount)
            {
#if PXG_WGSL
                const uint material = rigidMatsPtr + 24u*matId;
                mu = pxgFcCombineScalars(pxgArenaF(material),mu,int(pxgArenaLdU8(material + 18u)));
#else
                mu = pxgFcCombineScalars(rigidMatsPtr[matId].dynamicFriction,mu,int(rigidMatsPtr[matId].fricCombineMode));
#endif
            }
            // Resolve moving rigid / articulation link end-of-step pose from IterativeSolveDataAvbd
            // (already populated by avbdGpuPreIntegrationAllLaunch / avbdGpuFeatherstonePrepareLaunch).
#if PXG_WGSL
            const uint nodeId = rigidInd.x;
            const bool isStatic = (nodeId == 0xFFFFFFFFu);
            const bool isArti = !isStatic && ((rigidInd.y & 1u) != 0u);
            uint rb = 0u;
            if (!isStatic && sharedDescd != 0u)
            {
                const uint itBase = sharedDescd + 96u;
                const uint totalBodies = pxgArenaU(itBase + 488u);
                if (isArti)
                {
                    const uint artiDesc = (artiCoreDescd != 0u) ? artiCoreDescd : pxgArenaU(itBase + 432u);
                    const uint artiLinkBase = pxgArenaU(itBase + 440u);
                    const uint totalArtiCap = pxgArenaU(itBase + 500u);
                    if (artiDesc != 0u && artiLinkBase != 0u)
                    {
                        const uint bodySims = pxgArenaU(artiDesc + 0u);
                        const uint artiRemapId = pxgArenaU(bodySims + nodeId * 224u + 176u);
                        if (artiRemapId < totalArtiCap)
                        {
                            const uint base = pxgArenaU(artiLinkBase + artiRemapId * 4u);
                            if (base != 0xFFFFFFFFu)
                                rb = base + (rigidInd.y >> 1u);
                        }
                    }
                }
                else if (prePrepDescd != 0u)
                {
                    const uint sbIdx = pxgArenaU(prePrepDescd + 272u);
                    if (sbIdx != 0u)
                        rb = pxgArenaU(sbIdx + nodeId * 4u);
                }
                if (rb > 0u && rb < totalBodies)
                {
                    const uint lpPtr = pxgArenaU(itBase + 8u);
                    const uint bcPtr = pxgArenaU(itBase + 24u);
                    if (lpPtr != 0u && bcPtr != 0u)
                    {
                        const uint lpAddr = lpPtr + rb * 32u;
                        const uint bcAddr = bcPtr + rb * 112u;
                        const float4 startQ = pxgArenaLdFloat4(bcAddr + 0u);
                        const float3 startP = pxgArenaLdFloat4(bcAddr + 16u).xyz;
                        const float invMass = pxgArenaF(bcAddr + 40u);
                        const float3 invInertia = float3(pxgArenaF(bcAddr + 60u), pxgArenaF(bcAddr + 64u), pxgArenaF(bcAddr + 68u));
                        const uint bodyDyn = pxgArenaU(bcAddr + 96u);
                        const float3 endP = pxgArenaLdFloat4(lpAddr + 0u).xyz;
                        const float4 endQ = pxgArenaLdFloat4(lpAddr + 16u);
                        localAnchor = avbdQuatRotateInv(startQ, anchor - startP);
                        localNormal = avbdQuatRotateInv(startQ, normalPen.xyz);
                        n = avbdQuatRotate(endQ, localNormal);
                        end = endP + avbdQuatRotate(endQ, localAnchor);
                        elasticEnd = avbdQuatRotate(endQ, avbdQuatRotateInv(startQ, elastic));
                        if (bodyDyn != 0u)
                        {
                            dynRb = rb;
                            isDynRigid = true;
                            const float3 rW = anchor - startP;
                            const float3 rn = avbdQuatRotateInv(startQ, cross(rW, normalPen.xyz));
                            rigidMobility = invMass + rn.x * rn.x * invInertia.x + rn.y * rn.y * invInertia.y + rn.z * rn.z * invInertia.z;
                        }
                    }
                }
            }
#else
            const uint nodeId = uint(rigidInd & 0xFFFFFFFFull);
            const uint nodeHi = uint(rigidInd >> 32u);
            const bool isStatic = (nodeId == 0xFFFFFFFFu);
            const bool isArti = !isStatic && ((nodeHi & 1u) != 0u);
            uint rb = 0u;
            if (!isStatic && uint64_t(sharedDescd) != 0ull)
            {
                uint8_t* itBase = ((uint8_t*)sharedDescd) + 96u;
                const uint totalBodies = *(uint*)(itBase + 488u);
                if (isArti)
                {
                    uint8_t* artiDesc = (uint64_t(artiCoreDescd) != 0ull) ? (uint8_t*)artiCoreDescd : (uint8_t*)(*(uint64_t*)(itBase + 432u));
                    uint* artiLinkBase = (uint*)(*(uint64_t*)(itBase + 440u));
                    const uint totalArtiCap = *(uint*)(itBase + 500u);
                    if (uint64_t(artiDesc) != 0ull && uint64_t(artiLinkBase) != 0ull)
                    {
                        uint8_t* bodySims = (uint8_t*)(*(uint64_t*)(artiDesc + 0u));
                        const uint artiRemapId = *(uint*)(bodySims + uint64_t(nodeId) * 224ull + 176u);
                        if (artiRemapId < totalArtiCap)
                        {
                            const uint base = artiLinkBase[artiRemapId];
                            if (base != 0xFFFFFFFFu)
                                rb = base + (nodeHi >> 1u);
                        }
                    }
                }
                else if (uint64_t(prePrepDescd) != 0ull)
                {
                    uint* sbIdx = (uint*)(*(uint64_t*)(((uint8_t*)prePrepDescd) + 272u));
                    if (uint64_t(sbIdx) != 0ull)
                        rb = sbIdx[nodeId];
                }
                if (rb > 0u && rb < totalBodies)
                {
                    uint8_t* lpPtr = (uint8_t*)(*(uint64_t*)(itBase + 8u));
                    uint8_t* bcPtr = (uint8_t*)(*(uint64_t*)(itBase + 24u));
                    if (uint64_t(lpPtr) != 0ull && uint64_t(bcPtr) != 0ull)
                    {
                        uint8_t* lpAddr = lpPtr + uint64_t(rb) * 32ull;
                        uint8_t* bcAddr = bcPtr + uint64_t(rb) * 112ull;
                        const float4 startQ = *(float4*)(bcAddr + 0u);
                        const float3 startP = float3(*(float*)(bcAddr + 16u), *(float*)(bcAddr + 20u), *(float*)(bcAddr + 24u));
                        const float invMass = *(float*)(bcAddr + 40u);
                        const float3 invInertia = float3(*(float*)(bcAddr + 60u), *(float*)(bcAddr + 64u), *(float*)(bcAddr + 68u));
                        const uint bodyDyn = *(uint*)(bcAddr + 96u);
                        const float3 endP = float3(*(float*)(lpAddr + 0u), *(float*)(lpAddr + 4u), *(float*)(lpAddr + 8u));
                        const float4 endQ = *(float4*)(lpAddr + 16u);
                        localAnchor = avbdQuatRotateInv(startQ, anchor - startP);
                        localNormal = avbdQuatRotateInv(startQ, normalPen.xyz);
                        n = avbdQuatRotate(endQ, localNormal);
                        end = endP + avbdQuatRotate(endQ, localAnchor);
                        elasticEnd = avbdQuatRotate(endQ, avbdQuatRotateInv(startQ, elastic));
                        if (bodyDyn != 0u)
                        {
                            dynRb = rb;
                            isDynRigid = true;
                            const float3 rW = anchor - startP;
                            const float3 rn = avbdQuatRotateInv(startQ, cross(rW, normalPen.xyz));
                            rigidMobility = invMass + rn.x * rn.x * invInertia.x + rn.y * rn.y * invInertia.y + rn.z * rn.z * invInertia.z;
                        }
                    }
                }
            }
#endif
        }

        // Unified signed end-plane representation for all rigid/articulation supports.
        const float totMobility = mobility + rigidMobility;
        const float3 trial = predicted - end;
        const float motion = dot(n, trial);
        const float endGap = gap + motion;
        const float metric = 1.0f / (totMobility * dt * dt);
        plane = float4(n, dot(n, end) - gap);
        anchorMu = float4(end, mu);
        dual = float4(n * (min(0.0f, endGap) * metric), AVBD_SURFACE_CONDITIONING * metric);
        slip = float4(rigidMobility, 0.0f, 0.0f, AVBD_PRESCRIBED_ROW);
        seed = float4(0.0f);
        if (useCoarseElastic)
        {
            const float load = dot(elasticEnd, n) - endGap;
            if (load > 0.0f)
            {
                const float3 slipVec = trial - n * motion;
                const float len = length(slipVec);
                if (len > 0.0f)
                    seed = float4(-slipVec * (min(1.0f, mu * load / len) / totMobility), 1.0f / totMobility);
            }
        }
        else
        {
            const float normalLoad = dot(elasticEnd, n);
            const float load = max(0.0f, normalLoad - endGap);
            const float3 tangent = trial - n * motion;
            const float3 demand = tangent - (elasticEnd - n * normalLoad);
            const float len = max(length(tangent), length(demand));
#if PXG_WGSL
            const float skin = m.contactOffset - m.restOffset;
#else
            const float skin = m.mContactOffset - m.mRestOffset;
#endif
            if ((endGap <= 0.0f || max(gap, endGap) <= skin) && load > 0.0f && len > 0.0f)
            {
                const float gain = min(1.0f, mu * load / len) / totMobility;
                seed = float4(-tangent * gain, gain);
            }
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
        bool isHalfSpace = true;
        if (arity == 3u)
        {
            const float3 aAbs = abs(anchor);
            const float tol = 1.0e-3f * (1.0f + max(aAbs.x, max(aAbs.y, aAbs.z)));
            for (uint k=0u; k<3u; ++k)
            {
                const float3 xk = AVBD_F4(AVBD_DESC,xStart,mXStart,verts[k]).xyz;
                if (dot(normalPen.xyz, xk - anchor) < -tol)
                    isHalfSpace = false;
            }
        }
        const uint metaSlotFlags = slot | (isDynRigid ? 0x80000000u : 0u) | (isHalfSpace ? 0x40000000u : 0u);
#if PXG_WGSL
        pxgArenaStUint4(d.ogcVerts + 16u*i, verts);
        pxgArenaStFloat4(d.ogcWeights + 16u*i, weights);
        pxgArenaStFloat4(d.ogcNormalC0 + 16u*i, plane);
        pxgArenaStFloat4(d.ogcTan0Mu + 16u*i, anchorMu);
        pxgArenaStFloat4(d.ogcTan1Radius + 16u*i, seed);
        pxgArenaStFloat4(d.ogcRigidSlipStiff + 16u*i, slip);
        pxgArenaStFloat4(d.ogcDualState + 16u*i, dual);
        pxgArenaStUint4(d.ogcRigidMeta + 16u*i, uint4(rigidInd.x,metaSlotFlags,workIdx,arity));
        if (isDynRigid && d.dynRigidRows != 0u && d.maxDynRigidRows != 0u)
        {
            const uint dynIdx = pxgArenaAtomicAddU(d.ogcCounts + 20u, 1u);
            if (dynIdx < d.maxDynRigidRows)
            {
                const uint rBase = d.dynRigidRows + dynIdx * 80u;
                pxgArenaStFloat4(rBase + 0u,  float4(localAnchor, gap));
                pxgArenaStFloat4(rBase + 16u, float4(localNormal, mu));
                pxgArenaStFloat4(rBase + 32u, float4(weights.xyz, asfloat(i)));
                pxgArenaStUint4(rBase + 48u,  uint4(verts.xyz, dynRb));
                pxgArenaStUint4(rBase + 64u,  uint4(arity, slot, asuint(rigidMobility), 0u));
            }
        }
#else
        avbdDescPtr->mOgcVerts[i] = verts;
        avbdDescPtr->mOgcWeights[i] = weights;
        avbdDescPtr->mOgcNormalC0[i] = plane;
        avbdDescPtr->mOgcTan0Mu[i] = anchorMu;
        avbdDescPtr->mOgcTan1Radius[i] = seed;
        avbdDescPtr->mOgcRigidSlipStiff[i] = slip;
        avbdDescPtr->mOgcDualState[i] = dual;
        avbdDescPtr->mOgcRigidMeta[i] = uint4(uint(rigidInd & 0xffffffffull),metaSlotFlags,workIdx,arity);
        if (isDynRigid && uint64_t(avbdDescPtr->mDynRigidRows) != 0ull && avbdDescPtr->mMaxDynRigidRows != 0u)
        {
            uint dynIdx = 0u;
            InterlockedAdd(avbdDescPtr->mOgcCounts[5], 1u, dynIdx);
            if (dynIdx < avbdDescPtr->mMaxDynRigidRows)
            {
                PxgAvbdClothDynRow dRow;
                dRow.f0 = float4(localAnchor, gap);
                dRow.f1 = float4(localNormal, mu);
                dRow.f2 = float4(weights.xyz, asfloat(i));
                dRow.u3 = uint4(verts.xyz, dynRb);
                dRow.u4 = uint4(arity, slot, asuint(rigidMobility), 0u);
                avbdDescPtr->mDynRigidRows[dynIdx] = dRow;
            }
        }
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


#endif
