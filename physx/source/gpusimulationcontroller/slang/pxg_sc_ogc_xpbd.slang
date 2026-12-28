// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Native XPBD (TGS/PGS) lightweight GPU OGC cloth self/inter-cloth collision kernels.

#ifndef PXG_SC_OGC_XPBD_SLANG_H
#define PXG_SC_OGC_XPBD_SLANG_H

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
        const float highSpeedThresh = (mode >= 2u) ? (3.0f * rContact) : (8.0f * rContact);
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
    const bool forceSet = (predMode & 4u) != 0u;
    const uint pMode = predMode & 3u;
#if PXG_WGSL
    if (!forceSet && pxgArenaLdU8(updateContactPairs) != 1u)
        return;
#else
    if (!forceSet && updateContactPairs[0] != 1u)
        return;
#endif
    const uint localVert = groupThreadId.x + groupId.x * blockDimX;
    if (pMode == 2u)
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
        if (forceSet) pxgArenaSetU(updateContactPairs, 1u);
        pxgArenaSetU(ogcPairCounts + 0u, 0u);
        pxgArenaSetU(ogcPairCounts + 4u, 0u);
        pxgArenaSetU(ogcPairCounts + 16u, 0u);
        pxgArenaSetU(ogcPairCounts + 20u, 0u);
        pxgArenaSetU(ogcPairCounts + 24u, 0u);
        pxgArenaSetU(ogcPairCounts + 28u, 0u);
        if (vtContactCounts != 0u) pxgArenaSetU(vtContactCounts, 0u);
        if (eeContactCounts != 0u) pxgArenaSetU(eeContactCounts, 0u);
#else
        if (forceSet) updateContactPairs[0] = 1u;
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
    if (pMode == 1u && predDt > 0.0f && pos.w > 0.0f)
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
    if (pMode == 1u && predDt > 0.0f && pos.w > 0.0f)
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
        pxgArenaAtomicMaxU(ogcPairCounts + 4u, 1u);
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
                ogcPairCounts, maxOgcPairs);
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
        const uint ogcIdx = pxgArenaAtomicAddU(ogcPairCounts, 1u);
        if (ogcIdx >= maxOgcPairs)
        {
            pxgArenaAtomicMaxU(ogcPairCounts + 4u, 1u);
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
    uint velPtr, uint snapPtr, uint ogcPairVerts, uint ogcPairNormalRadius, uint ogcPairCounts,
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
    const uint ogcIdx = pxgArenaAtomicAddU(ogcPairCounts, 1u);
    if (ogcIdx >= maxOgcPairs)
    {
        pxgArenaAtomicMaxU(ogcPairCounts + 4u, 1u);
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
            const uint slot = pxgArenaAtomicAddU(escapedLeaves, 1u);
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
        PxgFEMCloth* fc = &femClothes[clothId];
        const bool selfDisabled = (uint(fc->mBodyFlags) & PXG_OGC_DISABLE_SELF_COLLISION) != 0u;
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
            const uint nbTris = fc.mNbTriangles;
            const float filterDist = fc.mSelfCollisionFilterDistance;
#else
            const float4 info = ogcClothInfo[clothId];
            PxgBV32DataPacked* bv32Nodes = (PxgBV32DataPacked*)((uint8_t*)fc->mTriMeshData + 16u);
            float4* posPtr = fc->mPosition_InvMass;
            float4* velPtr = fc->mVelocity_InvMass;
            float4* restPtr = fc->mRestPosition;
            float4* snapPtr = fc->mPrevPositionInContactOffset;
            uint4* triPtr = fc->mTriangleVertexIndices;
            const uint nbTris = fc->mNbTriangles;
            const float filterDist = fc->mSelfCollisionFilterDistance;
#endif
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
                    ? max(rContact, 0.50f * info.w)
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
                        const PxgVec4 m4 = node->mMin[tid];
                        const PxgVec4 x4 = node->mMax[tid];
                        if (!(m4.x > qMax0.x || qMin0.x > x4.x || m4.y > qMax0.y || qMin0.y > x4.y || m4.z > qMax0.z || qMin0.z > x4.z))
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
                                        ogcPairCounts, maxOgcPairs);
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
                                        ogcPairCounts, maxOgcPairs);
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
                                            ogcPairCounts, maxOgcPairs);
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
[numthreads(128, 1, 1)]
void cloth_ogcShellBoundsLaunch(uint3 tid : SV_DispatchThreadID, uint3 group : SV_GroupID,
#if PXG_WGSL
    uint cloths, uint active, uint bases, uint bounds, float dt, uint motionStride)
#else
    PxgFEMCloth* cloths, uint* active, uint* bases, uint* bounds, float dt, uint motionStride)
#endif
{
#if PXG_WGSL
    const uint id = pxgArenaU(active + group.y * 4u);
    const uint fc = cloths + id * 400u;
    const uint count = pxgArenaU(fc + 332u);
    if (tid.x >= count) return;
    const bool enabled = (pxgArenaLdU8(fc + 377u) & PXG_OGC_DISABLE_SELF_COLLISION) == 0u &&
        (pxgArenaLdU16(fc + 378u) & 4u) != 0u;
    if (!enabled) return;
    const uint4 v = ogcHingeVertices(fc, tid.x);
    const float separationSq = ogcHingeSeparationSq(v, pxgArenaF(fc + 312u), pxgArenaU(fc + 16u), pxgArenaU(fc + 24u));
    if (separationSq >= AVBD_FLT_MAX) return;
    const uint base = pxgArenaU(bases + 4u * id);
#else
    const uint id = active[group.y];
    PxgFEMCloth* fc = &cloths[id];
    const uint count = fc->mNbTrianglePairs;
    if (tid.x >= count) return;
    const bool enabled = (uint(fc->mBodyFlags) & PXG_OGC_DISABLE_SELF_COLLISION) == 0u &&
        (uint(fc->mSurfaceFlags) & 4u) != 0u;
    if (!enabled) return;
    const uint4 v = ogcHingeVertices(fc, tid.x);
    const float separationSq = ogcHingeSeparationSq(v, fc->mSelfCollisionFilterDistance, fc->mPosition_InvMass, fc->mRestPosition);
    if (separationSq >= AVBD_FLT_MAX) return;
    const uint base = bases[id];
#endif
    if (motionStride == 1u)
    {
        const uint bound = asuint((0.45f * 0.45f) * separationSq);
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
#if PXG_WGSL
            pxgArenaAtomicMinU(bounds + 4u * (base + v[i]), bound);
#else
            uint unused;
            InterlockedMin(bounds[base + v[i]], bound, unused);
#endif
        }
        return;
    }
#if PXG_WGSL
    const uint velocity = pxgArenaU(fc + 8u);
#endif
    float3 lo = float3(AVBD_FLT_MAX), hi = -lo;
    [unroll]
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
#if PXG_WGSL
    const float restOffset = pxgArenaF(fc + 384u);
#else
    const float restOffset = fc->mRestDistance;
#endif
    const float freeGap = max(0.0f, sqrt(separationSq) - max(restOffset, 0.0f));
    const float extent = (0.45f / sqrt(3.0f)) * freeGap;
    [unroll]
    for (uint k = 0u; k < 6u; ++k)
    {
        const float limit = extent + (k < 3u ? 1.0f : -1.0f) * drift[k % 3u];
        const uint bits = asuint(limit);
        const uint ordered = (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
        [unroll]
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
groupshared uint sOgcFilterCache[7];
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
        if (alignment < -0.25f)
            return invMass * (1.0f - clamp((-alignment - 0.25f) / 0.45f, 0.0f, 1.0f));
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
    uint warmMode,
    float dt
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
    uint warmMode,
    float dt
#endif
)
{
#if PXG_WGSL
    if (groupThreadId.x == 0u)
    {
        sOgcFilterCache[0] = (warmMode == 0u) ? pxgArenaU(ogcPairCounts + 0u) : ((warmMode <= 2u) ? pxgArenaU(ogcPairCounts + 16u) : pxgArenaU(ogcPairCounts + 28u));
        sOgcFilterCache[1] = (pxgArenaU(ogcPairCounts + 20u) & 1u) * maxOgcPairs;
        sOgcFilterCache[2] = pxgArenaU(femClothes + 16u);
        sOgcFilterCache[3] = pxgArenaU(femClothes + 8u);
        sOgcFilterCache[4] = pxgArenaU(femClothes + 48u);
        sOgcFilterCache[5] = pxgArenaU(ogcVertBase + 0u);
        sOgcFilterCache[6] = pxgArenaU(femClothes + 248u);
    }
    GroupMemoryBarrierWithGroupSync();
    const uint stride = max(256u, gridDimX * 256u);
    const uint rawCount = sOgcFilterCache[0];
    const uint pairBankBase = sOgcFilterCache[1];
    const uint posPtrZero = sOgcFilterCache[2];
    const uint velPtrZero = sOgcFilterCache[3];
    const uint fricPtrZero = sOgcFilterCache[4];
    const uint vbZero = sOgcFilterCache[5];
    const uint dZero = sOgcFilterCache[6];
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
        const bool latAligned = isInterior || (tanSq <= 1.25f * rContact * rContact) || (-dProj >= 0.30f * dLen);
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
        const float actW = crossed ? 4.0f
            : ((gap < 0.5f * rContact)
                ? (1.0f + 2.5f * (1.0f - max(gap, 0.0f) / max(0.5f * rContact, 1.0e-5f)))
                : clamp(pen / max(0.25f * rContact, 1.0e-5f), 0.15f, 1.0f));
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

        float3 rhsVec = n * pN;
        if (!crossed && dt > 0.0f)
        {
#if PXG_WGSL
            const uint fricPtr0 = (c0 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c0 * 400u + 48u);
            const uint fricPtr1 = (c1 == c0) ? fricPtr0 : ((c1 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c1 * 400u + 48u));
            const uint fricPtr2 = (c2 == c1) ? fricPtr1 : ((c2 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c2 * 400u + 48u));
            const uint fricPtr3 = (c3 == c2) ? fricPtr2 : ((c3 == 0u) ? fricPtrZero : pxgArenaU(femClothes + c3 * 400u + 48u));
            const float mu = 0.25f * (pxgArenaF(fricPtr0 + v0 * 4u) + pxgArenaF(fricPtr1 + v1 * 4u) +
                                      pxgArenaF(fricPtr2 + v2 * 4u) + pxgArenaF(fricPtr3 + v3 * 4u));
            if (mu > 0.0f)
            {
                const uint velPtr0 = (c0 == 0u) ? velPtrZero : pxgArenaU(femClothes + c0 * 400u + 8u);
                const uint velPtr1 = (c1 == c0) ? velPtr0 : ((c1 == 0u) ? velPtrZero : pxgArenaU(femClothes + c1 * 400u + 8u));
                const uint velPtr2 = (c2 == c1) ? velPtr1 : ((c2 == 0u) ? velPtrZero : pxgArenaU(femClothes + c2 * 400u + 8u));
                const uint velPtr3 = (c3 == c2) ? velPtr2 : ((c3 == 0u) ? velPtrZero : pxgArenaU(femClothes + c3 * 400u + 8u));
                const uint vx0A = velPtr0 + v0 * 16u;
                const uint vx1A = velPtr1 + v1 * 16u;
                const uint vx2A = velPtr2 + v2 * 16u;
                const uint vx3A = velPtr3 + v3 * 16u;
                const float3 vel0 = (w.x != 0.0f) ? float3(pxgArenaF(vx0A + 0u), pxgArenaF(vx0A + 4u), pxgArenaF(vx0A + 8u)) : float3(0.0f, 0.0f, 0.0f);
                const float3 vel1 = (w.y != 0.0f) ? float3(pxgArenaF(vx1A + 0u), pxgArenaF(vx1A + 4u), pxgArenaF(vx1A + 8u)) : float3(0.0f, 0.0f, 0.0f);
                const float3 vel2 = (w.z != 0.0f) ? float3(pxgArenaF(vx2A + 0u), pxgArenaF(vx2A + 4u), pxgArenaF(vx2A + 8u)) : float3(0.0f, 0.0f, 0.0f);
                const float3 vel3 = (w.w != 0.0f) ? float3(pxgArenaF(vx3A + 0u), pxgArenaF(vx3A + 4u), pxgArenaF(vx3A + 8u)) : float3(0.0f, 0.0f, 0.0f);
                const float3 relDelta = (vel0 * w.x + vel1 * w.y + vel2 * w.z + vel3 * w.w) * dt;
                float3 tanDir = relDelta - n * dot(relDelta, n);
                const float tanMag = length(tanDir);
                if (tanMag > 1.0e-6f)
                {
                    tanDir /= tanMag;
                    const float ct = max(0.0f, dot(relDelta, tanDir));
                    rhsVec -= tanDir * min(ct, mu * pN);
                }
            }
#else
            const float mu = 0.25f * (fc0->mDynamicFrictions[v0] + fc1->mDynamicFrictions[v1] +
                                      fc2->mDynamicFrictions[v2] + fc3->mDynamicFrictions[v3]);
            if (mu > 0.0f)
            {
                const float3 vel0 = (w.x != 0.0f) ? fc0->mVelocity_InvMass[v0].xyz : float3(0.0f, 0.0f, 0.0f);
                const float3 vel1 = (w.y != 0.0f) ? fc1->mVelocity_InvMass[v1].xyz : float3(0.0f, 0.0f, 0.0f);
                const float3 vel2 = (w.z != 0.0f) ? fc2->mVelocity_InvMass[v2].xyz : float3(0.0f, 0.0f, 0.0f);
                const float3 vel3 = (w.w != 0.0f) ? fc3->mVelocity_InvMass[v3].xyz : float3(0.0f, 0.0f, 0.0f);
                const float3 relDelta = (vel0 * w.x + vel1 * w.y + vel2 * w.z + vel3 * w.w) * dt;
                float3 tanDir = relDelta - n * dot(relDelta, n);
                const float tanMag = length(tanDir);
                if (tanMag > 1.0e-6f)
                {
                    tanDir /= tanMag;
                    const float ct = max(0.0f, dot(relDelta, tanDir));
                    rhsVec -= tanDir * min(ct, mu * pN);
                }
            }
#endif
        }

#if PXG_WGSL
        const uint outIdx = ogcReserveFilterIndex(OGC_ACTIVE_TICKETS);
        if (outIdx < maxOgcPairs)
        {
            pxgArenaStUint4(ogcActiveVerts + outIdx * 16u, pv);
            pxgArenaStFloat4(ogcPairWeights + outIdx * 16u, w);
            pxgArenaStFloat4(ogcActiveRhsActW + outIdx * 16u, float4(rhsVec, actW));
            pxgArenaStFloat4(ogcActiveInvMass + outIdx * 16u, float4(imS0, imS1, imS2, imS3));
            // Fuse passMode=0 refcount accumulation directly while pv, w, imS, actW are in registers.
            const uint d0 = (c0 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c0 * 400u);
            const uint d1 = (c1 == c0) ? d0 : ((c1 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c1 * 400u));
            const uint d2 = (c2 == c1) ? d1 : ((c2 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c2 * 400u));
            const uint d3 = (c3 == c2) ? d2 : ((c3 == 0u) ? dZero : pxgOgcLdFEMClothDeltaWgsl(femClothes + c3 * 400u));
            if (imS0 > 0.0f && abs(w.x) > 1.0e-3f) pxgArenaAtomicAddF(d0 + v0 * 16u + 12u, actW * abs(w.x));
            if (imS1 > 0.0f && abs(w.y) > 1.0e-3f) pxgArenaAtomicAddF(d1 + v1 * 16u + 12u, actW * abs(w.y));
            if (imS2 > 0.0f && abs(w.z) > 1.0e-3f) pxgArenaAtomicAddF(d2 + v2 * 16u + 12u, actW * abs(w.z));
            if (imS3 > 0.0f && abs(w.w) > 1.0e-3f) pxgArenaAtomicAddF(d3 + v3 * 16u + 12u, actW * abs(w.w));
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
            if (imS0 > 0.0f && abs(w.x) > 1.0e-3f) pxgAtomicAdd(&fc0->mDeltaPos[v0].w, actW * abs(w.x));
            if (imS1 > 0.0f && abs(w.y) > 1.0e-3f) pxgAtomicAdd(&fc1->mDeltaPos[v1].w, actW * abs(w.y));
            if (imS2 > 0.0f && abs(w.z) > 1.0e-3f) pxgAtomicAdd(&fc2->mDeltaPos[v2].w, actW * abs(w.z));
            if (imS3 > 0.0f && abs(w.w) > 1.0e-3f) pxgAtomicAdd(&fc3->mDeltaPos[v3].w, actW * abs(w.w));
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
    if (dispatchThreadId.x == 0u)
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
    if (dispatchThreadId.x == 0u)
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

        const float denomRaw =
            (use0 ? (imS.x * w.x * w.x) : 0.0f) +
            (use1 ? (imS.y * w.y * w.y) : 0.0f) +
            (use2 ? (imS.z * w.z * w.z) : 0.0f) +
            (use3 ? (imS.w * w.w * w.w) : 0.0f);
        const float denomFloor = 0.67f * max(
            max(use0 ? (imS.x * abs(w.x)) : 0.0f, use1 ? (imS.y * abs(w.y)) : 0.0f),
            max(use2 ? (imS.z * abs(w.z)) : 0.0f, use3 ? (imS.w * abs(w.w)) : 0.0f));
        const float denom = max(denomRaw, denomFloor);
        if (denom <= 1.0e-12f)
            continue;

        const float3 commonVec = rhsAct.xyz / denom;
        const float3 dx0 = commonVec * (actW * abs(w.x) * imS.x * w.x);
        const float3 dx1 = commonVec * (actW * abs(w.y) * imS.y * w.y);
        const float3 dx2 = commonVec * (actW * abs(w.z) * imS.z * w.z);
        const float3 dx3 = commonVec * (actW * abs(w.w) * imS.w * w.w);

#if PXG_WGSL
        if (use0) { pxgArenaAtomicAddF(d0 + v0 * 16u + 0u, dx0.x); pxgArenaAtomicAddF(d0 + v0 * 16u + 4u, dx0.y); pxgArenaAtomicAddF(d0 + v0 * 16u + 8u, dx0.z); }
        if (use1) { pxgArenaAtomicAddF(d1 + v1 * 16u + 0u, dx1.x); pxgArenaAtomicAddF(d1 + v1 * 16u + 4u, dx1.y); pxgArenaAtomicAddF(d1 + v1 * 16u + 8u, dx1.z); }
        if (use2) { pxgArenaAtomicAddF(d2 + v2 * 16u + 0u, dx2.x); pxgArenaAtomicAddF(d2 + v2 * 16u + 4u, dx2.y); pxgArenaAtomicAddF(d2 + v2 * 16u + 8u, dx2.z); }
        if (use3) { pxgArenaAtomicAddF(d3 + v3 * 16u + 0u, dx3.x); pxgArenaAtomicAddF(d3 + v3 * 16u + 4u, dx3.y); pxgArenaAtomicAddF(d3 + v3 * 16u + 8u, dx3.z); }
#else
        if (use0) { pxgAtomicAdd(&fc0->mDeltaPos[v0].x, dx0.x); pxgAtomicAdd(&fc0->mDeltaPos[v0].y, dx0.y); pxgAtomicAdd(&fc0->mDeltaPos[v0].z, dx0.z); }
        if (use1) { pxgAtomicAdd(&fc1->mDeltaPos[v1].x, dx1.x); pxgAtomicAdd(&fc1->mDeltaPos[v1].y, dx1.y); pxgAtomicAdd(&fc1->mDeltaPos[v1].z, dx1.z); }
        if (use2) { pxgAtomicAdd(&fc2->mDeltaPos[v2].x, dx2.x); pxgAtomicAdd(&fc2->mDeltaPos[v2].y, dx2.y); pxgAtomicAdd(&fc2->mDeltaPos[v2].z, dx2.z); }
        if (use3) { pxgAtomicAdd(&fc3->mDeltaPos[v3].x, dx3.x); pxgAtomicAdd(&fc3->mDeltaPos[v3].y, dx3.y); pxgAtomicAdd(&fc3->mDeltaPos[v3].z, dx3.z); }
#endif
    }
}

// Kernel OGC-5: cloth_ogcClampBoundsLaunch
// Records per-vertex rigid support normals from pending mDeltaPos (invDt > 0: overwrite, <= 0: accumulate)
// and fuses cloth_applyExternalDeltasLaunch (apply pos/vel/accumDelta and zero mDeltaPos) in one pass.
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
    float invDt,
    float dt
#else
    PxgFEMCloth* femClothes,
    uint* activeClothes,
    uint* ogcVertBase,
    float4* ogcVertBoundBits,
    float invDt,
    float dt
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
    if (delta4.w != 0.0f)
    {
        const float scale = 1.0f / delta4.w;
        const float3 dVec = delta4.xyz * scale;
        if (delta4.w > 0.0f)
        {
            const float dLen = length(dVec);
            if (dLen > 1.0e-7f)
            {
                float3 nOut = dVec / dLen;
                if (invDt <= 0.0f)
                {
                    const float4 old = pxgArenaLdFloat4(support);
                    if (old.w > 0.5f)
                    {
                        const float3 nComb = old.xyz + nOut;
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

        const float4 delta = float4(dVec, 0.0f);
        const float invStepDt = 1.0f / dt;
        const uint vOff = localVert * 16u;
        const float4 pos = pxgArenaLdFloat4(fc.mPosition_InvMass + vOff) + delta;
        const float4 vel = pxgArenaLdFloat4(fc.mVelocity_InvMass + vOff) + delta * invStepDt;
        const float4 accumDelta = pxgArenaLdFloat4(fc.mAccumulatedDeltaPos + vOff) + delta;
        pxgArenaStFloat4(fc.mPosition_InvMass + vOff, pos);
        pxgArenaStFloat4(fc.mVelocity_InvMass + vOff, vel);
        pxgArenaStFloat4(fc.mAccumulatedDeltaPos + vOff, accumDelta);
        pxgArenaStFloat4(fc.mDeltaPos + vOff, float4(0.0f, 0.0f, 0.0f, 0.0f));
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
    if (delta4.w != 0.0f)
    {
        const float scale = 1.0f / delta4.w;
        const float3 dVec = delta4.xyz * scale;
        if (delta4.w > 0.0f)
        {
            const float dLen = length(dVec);
            if (dLen > 1.0e-7f)
            {
                float3 nOut = dVec / dLen;
                if (invDt <= 0.0f)
                {
                    const float4 old = ogcVertBoundBits[support];
                    if (old.w > 0.5f)
                    {
                        const float3 nComb = old.xyz + nOut;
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

        const float4 delta = float4(dVec, 0.0f);
        const float invStepDt = 1.0f / dt;
        fc->mPosition_InvMass[localVert] = fc->mPosition_InvMass[localVert] + delta;
        fc->mVelocity_InvMass[localVert] = fc->mVelocity_InvMass[localVert] + delta * invStepDt;
        fc->mAccumulatedDeltaPos[localVert] = fc->mAccumulatedDeltaPos[localVert] + delta;
        fc->mDeltaPos[localVert] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    else if (invDt > 0.0f)
    {
        ogcVertBoundBits[support].w = 0.0f;
    }
#endif
}


#endif
