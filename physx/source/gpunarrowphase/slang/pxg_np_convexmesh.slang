// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/convexMeshOutput.cu (1 kernel) and
// its device dependencies (dataReadWriteHelper.cuh warp readers).

#ifndef PXG_NP_CONVEXMESH_SLANG_H
#define PXG_NP_CONVEXMESH_SLANG_H

#include "pxg_np_types.slang"

// ---------------------------------------------------------------------------
// dataReadWriteHelper.cuh: warp readers. Every lane holds one 32-bit word.

void pxgContactManagerInputReadWarp(out PxgContactManagerInput res, PxgContactManagerInput* ptr, uint offset)
{
    const uint laneIdx = WaveGetLaneIndex();

    uint input = 0u;
    if (laneIdx < 4u)
        input = ((uint*)ptr)[offset * 4u + laneIdx];

    res.shapeRef0 = pxgShfl(input, 0u);
    res.shapeRef1 = pxgShfl(input, 1u);
    res.transformCacheRef0 = pxgShfl(input, 2u);
    res.transformCacheRef1 = pxgShfl(input, 3u);
}

void pxgShapeReadWarp(out PxgShape res, PxgShape* ptr)
{
    const uint laneIdx = WaveGetLaneIndex();

    float input = 0.0f;
    if (laneIdx < 12u)
        input = ((float*)ptr)[laneIdx];

    res.scale.scale.x = pxgShfl(input, 0u);
    res.scale.scale.y = pxgShfl(input, 1u);
    res.scale.scale.z = pxgShfl(input, 2u);
    res.scale.rotation.x = pxgShfl(input, 3u);
    res.scale.rotation.y = pxgShfl(input, 4u);
    res.scale.rotation.z = pxgShfl(input, 5u);
    res.scale.rotation.w = pxgShfl(input, 6u);
    res.materialIndex = pxgShfl(asuint(input), 7u);

    uint64_t hullOrMeshPtr = uint64_t(pxgShfl(asuint(input), 8u));
    const uint hullPtr_hi = pxgShfl(asuint(input), 9u);
    hullOrMeshPtr |= uint64_t(hullPtr_hi) << 32ull;
    res.hullOrMeshPtr = hullOrMeshPtr;

    res.type = pxgShfl(asuint(input), 10u);
    res.particleOrSoftbodyId = pxgShfl(asuint(input), 11u);
}

void pxgCachedTransformReadWarp(out PxsCachedTransform res, PxsCachedTransform* ptr)
{
    const uint laneIdx = WaveGetLaneIndex();

    float input = 0.0f;
    if (laneIdx < 8u)
        input = ((float*)ptr)[laneIdx];

    res.transform.q.x = pxgShfl(input, 0u);
    res.transform.q.y = pxgShfl(input, 1u);
    res.transform.q.z = pxgShfl(input, 2u);
    res.transform.q.w = pxgShfl(input, 3u);
    res.transform.p.x = pxgShfl(input, 4u);
    res.transform.p.y = pxgShfl(input, 5u);
    res.transform.p.z = pxgShfl(input, 6u);
    res.flags = pxgShfl(asuint(input), 7u);
}

void pxgBoundsReadWarp(out PxgBounds3 res, PxgBounds3* ptr)
{
    const uint laneIdx = WaveGetLaneIndex();

    float input = 0.0f;
    if (laneIdx < 6u)
        input = ((float*)ptr)[laneIdx];

    res.minimum.x = pxgShfl(input, 0u);
    res.minimum.y = pxgShfl(input, 1u);
    res.minimum.z = pxgShfl(input, 2u);
    res.maximum.x = pxgShfl(input, 3u);
    res.maximum.y = pxgShfl(input, 4u);
    res.maximum.z = pxgShfl(input, 5u);
}

void pxgAlignedTransformReadWarp(out PxgAlignedTransform res, PxgAlignedTransform* ptr)
{
    const uint laneIdx = WaveGetLaneIndex();

    float input = 0.0f;
    if (laneIdx < 8u)
        input = ((float*)ptr)[laneIdx];

    res.q.q.x = pxgShfl(input, 0u);
    res.q.q.y = pxgShfl(input, 1u);
    res.q.q.z = pxgShfl(input, 2u);
    res.q.q.w = pxgShfl(input, 3u);
    res.p.x = pxgShfl(input, 4u);
    res.p.y = pxgShfl(input, 5u);
    res.p.z = pxgShfl(input, 6u);
    res.p.w = pxgShfl(input, 7u);
}

uint pxgAlignedTransformGetWord(PxgAlignedTransform inp, uint wordIdx)
{
    switch (wordIdx)
    {
    case 0u: return asuint(inp.q.q.x);
    case 1u: return asuint(inp.q.q.y);
    case 2u: return asuint(inp.q.q.z);
    case 3u: return asuint(inp.q.q.w);
    case 4u: return asuint(inp.p.x);
    case 5u: return asuint(inp.p.y);
    case 6u: return asuint(inp.p.z);
    default: return asuint(inp.p.w);
    }
}

void pxgAlignedTransformWriteWarp(PxgAlignedTransform* ptr, PxgAlignedTransform inp)
{
    const uint laneIdx = WaveGetLaneIndex();

    if (laneIdx < 8u)
    {
        ((uint*)ptr)[laneIdx] = pxgAlignedTransformGetWord(inp, laneIdx);
    }
}

void pxgConvexTriNormalAndIndexWriteWarp(PxgConvexTriNormalAndIndex* outp, PxgConvexTriNormalAndIndex inp)
{
    const uint laneIdx = WaveGetLaneIndex();

    if (laneIdx < 4u)
    {
        uint input = uint(inp.index);
        if (laneIdx == 0u) input = asuint(inp.normal.x);
        else if (laneIdx == 1u) input = asuint(inp.normal.y);
        else if (laneIdx == 2u) input = asuint(inp.normal.z);
        ((uint*)outp)[laneIdx] = input;
    }
}

uint pxgConvexMeshPairGetWord(PxgConvexMeshPair inp, uint wordIdx)
{
    switch (wordIdx)
    {
    case 0u: return asuint(inp.aToB.q.x);
    case 1u: return asuint(inp.aToB.q.y);
    case 2u: return asuint(inp.aToB.q.z);
    case 3u: return asuint(inp.aToB.q.w);
    case 4u: return asuint(inp.aToB.p.x);
    case 5u: return asuint(inp.aToB.p.y);
    case 6u: return asuint(inp.aToB.p.z);
    case 7u: return asuint(inp.startIndex);
    case 8u: return asuint(inp.count);
    case 9u: return asuint(inp.cmIndex);
    case 10u: return asuint(inp.roundedStartIndex);
    case 11u: return asuint(inp.pad);
    case 12u: return inp.materialIndices.x;
    default: return inp.materialIndices.y;
    }
}

void pxgConvexMeshPairWriteWarp(PxgConvexMeshPair* outp, PxgConvexMeshPair inp)
{
    const uint laneIdx = WaveGetLaneIndex();

    if (laneIdx < 14u)
    {
        ((uint*)outp)[laneIdx] = pxgConvexMeshPairGetWord(inp, laneIdx);
    }
}

void pxgLoadShapePair(uint expectedType0, uint expectedType1,
    PxgContactManagerInput* cmInputs, uint cmIdx, PxgShape* gpuShapes,
    out PxgShape shape0, out uint transformCacheRef0,
    out PxgShape shape1, out uint transformCacheRef1)
{
    const PxgContactManagerInput cmInput = cmInputs[cmIdx];
    PxgShape* srcShape0 = gpuShapes + cmInput.shapeRef0;
    PxgShape* srcShape1 = gpuShapes + cmInput.shapeRef1;
    uint srcCacheRef0 = cmInput.transformCacheRef0;
    uint srcCacheRef1 = cmInput.transformCacheRef1;

    if (expectedType0 != expectedType1)
    {
        const uint type0 = srcShape0->type;
        if (type0 != expectedType0)
        {
            PxgShape* tmpShape = srcShape0;
            srcShape0 = srcShape1;
            srcShape1 = tmpShape;
            const uint tmpRef = srcCacheRef0;
            srcCacheRef0 = srcCacheRef1;
            srcCacheRef1 = tmpRef;
        }
    }

    shape0 = *srcShape0;
    shape1 = *srcShape1;
    transformCacheRef0 = srcCacheRef0;
    transformCacheRef1 = srcCacheRef1;
}

#if PXG_WGSL
void pxgLoadShapePairWgsl(uint expectedType0, uint expectedType1,
    uint cmInputs, uint cmIdx, uint gpuShapes,
    out PxgShapeWgsl shape0, out uint transformCacheRef0,
    out PxgShapeWgsl shape1, out uint transformCacheRef1)
{
    const uint cmInput = cmInputs + cmIdx * 16u;
    uint srcShape0 = pxgArenaU(cmInput + 0u);
    uint srcShape1 = pxgArenaU(cmInput + 4u);
    uint srcCacheRef0 = pxgArenaU(cmInput + 8u);
    uint srcCacheRef1 = pxgArenaU(cmInput + 12u);

    if (expectedType0 != expectedType1)
    {
        const uint type0 = pxgArenaU(gpuShapes + srcShape0 * 48u + 40u);
        if (type0 != expectedType0)
        {
            const uint tmpShape = srcShape0;
            srcShape0 = srcShape1;
            srcShape1 = tmpShape;
            const uint tmpRef = srcCacheRef0;
            srcCacheRef0 = srcCacheRef1;
            srcCacheRef1 = tmpRef;
        }
    }

    shape0 = pxgArenaLdShapeWgsl(gpuShapes + srcShape0 * 48u);
    shape1 = pxgArenaLdShapeWgsl(gpuShapes + srcShape1 * 48u);
    transformCacheRef0 = srcCacheRef0;
    transformCacheRef1 = srcCacheRef1;
}

void pxgLoadShapePairWarpWgsl(uint expectedType0, uint expectedType1,
    uint cmInputs, uint cmIdx, uint gpuShapes,
    out PxgShapeWgsl shape0, out uint transformCacheRef0,
    out PxgShapeWgsl shape1, out uint transformCacheRef1)
{
    const uint cmInput = cmInputs + cmIdx * 16u;
    uint srcShape0 = pxgArenaU(cmInput + 0u);
    uint srcShape1 = pxgArenaU(cmInput + 4u);
    uint srcCacheRef0 = pxgArenaU(cmInput + 8u);
    uint srcCacheRef1 = pxgArenaU(cmInput + 12u);

    if (expectedType0 != expectedType1)
    {
        const uint type0 = pxgArenaU(gpuShapes + srcShape0 * 48u + 40u);
        if (type0 != expectedType0)
        {
            const uint tmpShape = srcShape0;
            srcShape0 = srcShape1;
            srcShape1 = tmpShape;
            const uint tmpRef = srcCacheRef0;
            srcCacheRef0 = srcCacheRef1;
            srcCacheRef1 = tmpRef;
        }
    }

    shape0 = pxgArenaLdShapeWgsl(gpuShapes + srcShape0 * 48u);
    shape1 = pxgArenaLdShapeWgsl(gpuShapes + srcShape1 * 48u);
    transformCacheRef0 = srcCacheRef0;
    transformCacheRef1 = srcCacheRef1;
}
#endif

void pxgLoadShapePairWarp(uint expectedType0, uint expectedType1,
    PxgContactManagerInput* cmInputs, uint cmIdx, PxgShape* gpuShapes,
    out PxgShape shape0, out uint transformCacheRef0,
    out PxgShape shape1, out uint transformCacheRef1)
{
    PxgContactManagerInput cmInput;
    pxgContactManagerInputReadWarp(cmInput, cmInputs, cmIdx);
    PxgShape* srcShape0 = gpuShapes + cmInput.shapeRef0;
    PxgShape* srcShape1 = gpuShapes + cmInput.shapeRef1;
    uint srcCacheRef0 = cmInput.transformCacheRef0;
    uint srcCacheRef1 = cmInput.transformCacheRef1;

    if (expectedType0 != expectedType1)
    {
        const uint type0 = srcShape0->type;
        if (type0 != expectedType0)
        {
            PxgShape* tmpShape = srcShape0;
            srcShape0 = srcShape1;
            srcShape1 = tmpShape;
            const uint tmpRef = srcCacheRef0;
            srcCacheRef0 = srcCacheRef1;
            srcCacheRef1 = tmpRef;
        }
    }

    pxgShapeReadWarp(shape0, srcShape0);
    pxgShapeReadWarp(shape1, srcShape1);
    transformCacheRef0 = srcCacheRef0;
    transformCacheRef1 = srcCacheRef1;
}

#if PXG_WGSL
void pxgArenaStConvexMeshPair(uint w, PxgConvexMeshPair d)
{
    pxgArenaSetF(w + 0u, d.aToB.q.x);
    pxgArenaSetF(w + 4u, d.aToB.q.y);
    pxgArenaSetF(w + 8u, d.aToB.q.z);
    pxgArenaSetF(w + 12u, d.aToB.q.w);
    pxgArenaSetF(w + 16u, d.aToB.p.x);
    pxgArenaSetF(w + 20u, d.aToB.p.y);
    pxgArenaSetF(w + 24u, d.aToB.p.z);
    pxgArenaSetI(w + 28u, d.startIndex);
    pxgArenaSetI(w + 32u, d.count);
    pxgArenaSetI(w + 36u, d.cmIndex);
    pxgArenaSetI(w + 40u, d.roundedStartIndex);
    pxgArenaSetI(w + 44u, d.pad);
    pxgArenaSetU(w + 48u, d.materialIndices.x);
    pxgArenaSetU(w + 52u, d.materialIndices.y);
}

PxsCachedTransform pxgArenaLdCachedTransform(uint w)
{
    PxsCachedTransform d;
    d.transform = pxgArenaLdTransform(w);
    d.flags = pxgArenaU(w + 28u);
    return d;
}
#endif

// ---------------------------------------------------------------------------
// convexMeshOutput.cu

void pxgWriteCompressedContact(PxContactPatch* patches, uint patchWriteIndex, uint contactWriteIndex,
    uint nbContacts, PxgVec3 normal, uint materialIndex0, uint materialIndex1,
    PxsMaterialData* materials)
{
    float staticFriction;
    float dynamicFriction;
    float combinedRestitution;
    float combinedDamping;
    uint materialFlags;

    pxgCombineMaterialsIndexed(materials, uint16_t(materialIndex0), uint16_t(materialIndex1),
        staticFriction, dynamicFriction, combinedRestitution, materialFlags, combinedDamping);

    PxContactPatch* patch = &patches[patchWriteIndex];
    patch->normal = normal;
    patch->nbContacts = uint8_t(nbContacts);
    patch->startContactIndex = uint16_t(contactWriteIndex);
    patch->staticFriction = staticFriction;
    patch->dynamicFriction = dynamicFriction;
    patch->restitution = combinedRestitution;
    patch->damping = combinedDamping;
    patch->materialIndex0 = uint16_t(materialIndex0);
    patch->materialIndex1 = uint16_t(materialIndex1);
    patch->materialFlags = uint8_t(materialFlags);
    patch->mMassModification[0] = 1.f;
    patch->mMassModification[1] = 1.f;
    patch->mMassModification[2] = 1.f;
    patch->mMassModification[3] = 1.f;
    patch->internalFlags = uint16_t(PXG_CONTACT_PATCH_eHAS_FACE_INDICES);
}

// calculate patch normal by averaging each normal and transform into world space
PxgVec3 pxgGetWorldNormal(PxgManifoldContact contact0, PxgTransform meshTransform,
    uint numContacts, uint manifoldIndex, uint threadIndexInWarp, uint threadIndexInManifold)
{
    const PxgVec3 normal = (threadIndexInManifold >= numContacts) ? pxgVec3(0.f, 0.f, 0.f) : contact0.normal;

    const PxgVec3 unNormalizedNormal = pxgQuatRotate(meshTransform.q, normal);

    return pxgNormalized(unNormalizedNormal);
}

// Each block has 8 warps and each warp deals with a pair.
#if PXG_WGSL
void pxgWriteCompressedContactWgsl(uint patches, uint patchWriteIndex, uint contactWriteIndex,
    uint nbContacts, PxgVec3 normal, uint materialIndex0, uint materialIndex1, uint materials)
{
    float staticFriction;
    float dynamicFriction;
    float combinedRestitution;
    float combinedDamping;
    uint materialFlags;

    pxgCombineMaterialsIndexedWgsl(materials, materialIndex0 & 0xFFFFu, materialIndex1 & 0xFFFFu,
        staticFriction, dynamicFriction, combinedRestitution, materialFlags, combinedDamping);

    pxgStoreContactPatchWgsl(patches + patchWriteIndex * 64u, normal, nbContacts,
        contactWriteIndex, staticFriction, dynamicFriction, combinedDamping,
        combinedRestitution, materialIndex0, materialIndex1, materialFlags,
        PXG_CONTACT_PATCH_eHAS_FACE_INDICES);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void convexTrimeshFinishContacts(
    uint pairs,
    uint transformCache,
    uint gpuShapes,
    uint cmInputs,
    uint cmOutputs,
    uint cmMultiManifold,
    uint numPairs,
    uint materials,
    uint contactStream,
    uint patchStream,
    uint forceAndIndiceStream,
    uint insertAveragePoint,
    uint patchAndContactCounters,
    uint touchChangeFlags,
    uint patchChangeFlags,
    uint2 startContactPatches,
    uint2 startContactPoints,
    uint2 startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    for (uint warpInBlock = 0u; warpInBlock < 8u; ++warpInBlock)
    {
        const uint globalWarpIndex = groupId.x * 8u + warpInBlock;
        if (globalWarpIndex >= numPairs)
            continue;

        const uint manifoldAddr = cmMultiManifold + globalWarpIndex * 1216u;
        uint nbManifolds = pxgArenaU(manifoldAddr + 1200u);

        const uint singleManifoldIndex = threadIndexInWarp / PXG_SUBMANIFOLD_MAX_CONTACTS;
        const uint threadIndexInManifold = threadIndexInWarp % PXG_SUBMANIFOLD_MAX_CONTACTS;

        const uint numContacts = (singleManifoldIndex >= nbManifolds)
            ? 0u : pxgArenaU(manifoldAddr + 1152u + singleManifoldIndex * 4u);

        const bool hasContacts = threadIndexInManifold < numContacts;

        const uint contactMask = pxgBallot(hasContacts);
        uint totalNumContacts = countbits(contactMask);

        const uint writeIndex = countbits(contactMask & ((1u << threadIndexInWarp) - 1u));

        uint patchByteOffset = 0xFFFFFFFFu;
        uint contactByteOffset = 0xFFFFFFFFu;
        uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

        const uint outAddr = cmOutputs + globalWarpIndex * 48u;
        const uint allflags = pxgArenaU(outAddr + 32u);
        const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
        uint statusFlags = oldStatusFlags;

        statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

        if (totalNumContacts != 0u)
            statusFlags |= PXG_CM_eHAS_TOUCH;
        else
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

        const uint prevPatches = pxgU16High(pxgU32Low(allflags));

        bool overflow = false;

        if (threadIndexInWarp == 0u)
        {
            const uint nbInsertAveragePoint = (insertAveragePoint != 0u) ? nbManifolds : 0u;
            totalNumContacts = totalNumContacts + nbInsertAveragePoint;

            if (totalNumContacts != 0u)
            {
                patchByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 0u, 64u * nbManifolds);
                contactByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 4u, 16u * totalNumContacts);
                forceAndIndiceByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 8u, 4u * totalNumContacts * 2u);

                if ((patchByteOffset + 64u * nbManifolds) > patchBytesLimit)
                {
                    pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_PATCH_BUFFER);
                    patchByteOffset = 0xFFFFFFFFu;
                    overflow = true;
                }
                else if ((contactByteOffset + 16u * totalNumContacts) > contactBytesLimit)
                {
                    pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_CONTACT_BUFFER);
                    contactByteOffset = 0xFFFFFFFFu;
                    overflow = true;
                }
                else if ((forceAndIndiceByteOffset + 4u * totalNumContacts * 2u) > forceBytesLimit)
                {
                    pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_FORCE_BUFFER);
                    forceAndIndiceByteOffset = 0xFFFFFFFFu;
                    overflow = true;
                }

                if (overflow)
                {
                    nbManifolds = 0u;
                    totalNumContacts = 0u;

                    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
                    statusFlags |= PXG_CM_eHAS_NO_TOUCH;
                }
            }

            const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
            const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;
            const bool currentlyHasTouch = nbManifolds != 0u;

            const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
            pxgArenaSetU(touchChangeFlags + globalWarpIndex * 4u, change ? 1u : 0u);
            pxgArenaSetU(patchChangeFlags + globalWarpIndex * 4u, (prevPatches != nbManifolds) ? 1u : 0u);

            pxgArenaSetU(outAddr + 32u,
                pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(nbManifolds, 0u)));
            pxgArenaStU16(outAddr + 36u, totalNumContacts);

            if (!overflow && totalNumContacts != 0u)
            {
                pxgArenaStUint2(outAddr + 0u, pxgAddU64(startContactPatches, patchByteOffset));
                pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
                pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
            }
            else
            {
                pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));
                pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
                pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
            }
        }

        if (pxgBallot(overflow) != 0u || nbManifolds == 0u)
            continue;

        const uint cmInAddr = cmInputs + globalWarpIndex * 16u;
        uint shapeRef0 = pxgArenaU(cmInAddr + 0u);
        uint shapeRef1 = pxgArenaU(cmInAddr + 4u);
        uint transformCacheRef0 = pxgArenaU(cmInAddr + 8u);
        uint transformCacheRef1 = pxgArenaU(cmInAddr + 12u);

        const bool flip = pxgArenaU(gpuShapes + shapeRef0 * 48u + 40u) == PXG_GEOMETRY_TRIANGLEMESH;

        if (flip)
        {
            pxgSwapU32(shapeRef0, shapeRef1);
            pxgSwapU32(transformCacheRef0, transformCacheRef1);
        }

        const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + shapeRef0 * 48u);
        const uint2 materialIndices = pxgArenaLdUint2(pairs + globalWarpIndex * 56u + 48u);

        patchByteOffset = pxgShfl(patchByteOffset, 0u);
        contactByteOffset = pxgShfl(contactByteOffset, 0u);
        forceAndIndiceByteOffset = pxgShfl(forceAndIndiceByteOffset, 0u);

        const uint patches = patchStream + patchByteOffset;
        const uint contacts = contactStream + contactByteOffset;
        const uint faceIndex = forceAndIndiceStream + forceAndIndiceByteOffset + totalNumContacts * 4u;

        const PxsCachedTransform trimeshTransformCached =
            pxgArenaLdCachedTransform(transformCache + transformCacheRef1 * 32u);
        const PxsCachedTransform sphereTransformCached =
            pxgArenaLdCachedTransform(transformCache + transformCacheRef0 * 32u);

        const PxgManifoldContact contact0 =
            pxgArenaLdManifoldContact(manifoldAddr + (singleManifoldIndex * 6u) * 48u);
        const PxgVec3 worldNormal = pxgGetWorldNormal(contact0,
            trimeshTransformCached.transform, numContacts, singleManifoldIndex, threadIndexInWarp,
            threadIndexInManifold);

        if (hasContacts)
        {
            const PxgManifoldContact point =
                pxgArenaLdManifoldContact(manifoldAddr + (singleManifoldIndex * 6u + threadIndexInManifold) * 48u);

            if (threadIndexInManifold == 0u)
            {
                pxgWriteCompressedContactWgsl(patches, singleManifoldIndex, writeIndex, numContacts,
                    flip ? -worldNormal : worldNormal, materialIndices.x, materialIndices.y, materials);
            }

            float pen = point.penetration;
            PxgVec3 worldPt;
            if (shape0.type == PXG_GEOMETRY_SPHERE)
            {
                const float radius = shape0.scale.scale.y;
                pen = pen - radius;
                worldPt = sphereTransformCached.transform.p - worldNormal * radius;
            }
            else if (shape0.type == PXG_GEOMETRY_CAPSULE)
            {
                const float radius = shape0.scale.scale.y;
                pen = pen - radius;
                worldPt = pxgTransformPoint(sphereTransformCached.transform, point.pointA) - worldNormal * radius;
            }
            else
            {
                worldPt = pxgTransformPoint(trimeshTransformCached.transform, point.pointB);
            }

            if (contactByteOffset != 0xFFFFFFFFu)
                pxgArenaStFloat4(contacts + writeIndex * 16u, float4(worldPt.x, worldPt.y, worldPt.z, pen));

            if (forceAndIndiceByteOffset != 0xFFFFFFFFu)
                pxgArenaSetU(faceIndex + writeIndex * 4u, point.triIndex);
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 8, 1)]
void convexTrimeshFinishContacts(
    PxgConvexMeshPair* pairs,
    PxsCachedTransform* transformCache,
    PxgShape* gpuShapes,
    PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs,
    PxgPersistentContactMultiManifold* cmMultiManifold,
    uint numPairs,
    PxsMaterialData* materials,
    uint8_t* contactStream,
    uint8_t* patchStream,
    uint8_t* forceAndIndiceStream,
    bool insertAveragePoint,
    PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags,
    uint* patchChangeFlags,
    uint8_t* startContactPatches,
    uint8_t* startContactPoints,
    uint8_t* startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIndex = groupThreadId.x + groupId.x * groupDim.x;

    const uint globalWarpIndex = globalThreadIndex / PXG_WARP_SIZE;
    if (globalWarpIndex >= numPairs)
        return;

    PxgPersistentContactMultiManifold multiManifold = cmMultiManifold[globalWarpIndex];
    uint nbManifolds = multiManifold.mNbManifolds;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint singleManifoldIndex = threadIndexInWarp / PXG_SUBMANIFOLD_MAX_CONTACTS;
    const uint threadIndexInManifold = threadIndexInWarp % PXG_SUBMANIFOLD_MAX_CONTACTS;

    const uint numContacts = (singleManifoldIndex >= nbManifolds) ? 0u : multiManifold.mNbContacts[singleManifoldIndex];

    const bool hasContacts = threadIndexInManifold < numContacts;

    const uint contactMask = pxgBallot(hasContacts);
    uint totalNumContacts = countbits(contactMask);

    const uint writeIndex = countbits(contactMask & ((1u << threadIndexInWarp) - 1u));

    uint patchByteOffset = 0xFFFFFFFFu;
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    PxsContactManagerOutput* output = cmOutputs + globalWarpIndex;

    uint* allflagsPtr = (uint*)(&output->allflagsStart);
    const uint allflags = allflagsPtr[0];
    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags;

    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

    if (totalNumContacts != 0u)
        statusFlags |= PXG_CM_eHAS_TOUCH;
    else
        statusFlags |= PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));

    bool overflow = false;

    if (threadIndexInWarp == 0u)
    {
        const uint nbInsertAveragePoint = insertAveragePoint ? nbManifolds : 0u;
        totalNumContacts = totalNumContacts + nbInsertAveragePoint;

        if (totalNumContacts != 0u)
        {
            patchByteOffset = pxgAtomicAddU32(&patchAndContactCounters->patchesBytes, 64u * nbManifolds);
            contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes, 16u * totalNumContacts);
            forceAndIndiceByteOffset = pxgAtomicAddU32(&patchAndContactCounters->forceAndIndiceBytes, 4u * totalNumContacts * 2u);

            if ((patchByteOffset + 64u * nbManifolds) > patchBytesLimit)
            {
                InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_PATCH_BUFFER);
                patchByteOffset = 0xFFFFFFFFu;
                overflow = true;
            }
            else if ((contactByteOffset + 16u * totalNumContacts) > contactBytesLimit)
            {
                InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
                contactByteOffset = 0xFFFFFFFFu;
                overflow = true;
            }
            else if ((forceAndIndiceByteOffset + 4u * totalNumContacts * 2u) > forceBytesLimit)
            {
                InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
                forceAndIndiceByteOffset = 0xFFFFFFFFu;
                overflow = true;
            }

            if (overflow)
            {
                nbManifolds = 0u;
                totalNumContacts = 0u;

                statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
                statusFlags |= PXG_CM_eHAS_NO_TOUCH;
            }
        }

        const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
        const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;
        const bool currentlyHasTouch = nbManifolds != 0u;

        const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
        touchChangeFlags[globalWarpIndex] = change ? 1u : 0u;
        patchChangeFlags[globalWarpIndex] = (prevPatches != nbManifolds) ? 1u : 0u;

        allflagsPtr[0] = pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(nbManifolds, 0u));
        output->nbContacts = uint16_t(totalNumContacts);

        if (!overflow)
        {
            output->contactForces = (float*)(startContactForces + forceAndIndiceByteOffset);
            output->contactPatches = startContactPatches + patchByteOffset;
            output->contactPoints = startContactPoints + contactByteOffset;
        }
        else
        {
            output->contactForces = (float*)0;
            output->contactPatches = (uint8_t*)0;
            output->contactPoints = (uint8_t*)0;
        }
    }

    if (pxgAny(overflow) || nbManifolds == 0u)
        return;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, globalWarpIndex);

    uint shapeRef0 = npWorkItem.shapeRef0;
    uint shapeRef1 = npWorkItem.shapeRef1;
    uint transformCacheRef0 = npWorkItem.transformCacheRef0;
    uint transformCacheRef1 = npWorkItem.transformCacheRef1;

    const bool flip = gpuShapes[shapeRef0].type == PXG_GEOMETRY_TRIANGLEMESH;

    if (flip)
    {
        pxgSwapU32(shapeRef0, shapeRef1);
        pxgSwapU32(transformCacheRef0, transformCacheRef1);
    }

    PxgShape shape0;
    pxgShapeReadWarp(shape0, gpuShapes + shapeRef0);

    const uint2 materialIndices = pairs[globalWarpIndex].materialIndices;

    patchByteOffset = pxgShfl(patchByteOffset, 0u);
    contactByteOffset = pxgShfl(contactByteOffset, 0u);
    forceAndIndiceByteOffset = pxgShfl(forceAndIndiceByteOffset, 0u);

    PxContactPatch* patches = (PxContactPatch*)(patchStream + patchByteOffset);
    float4* contacts = (float4*)(contactStream + contactByteOffset);
    uint* faceIndex = (uint*)(forceAndIndiceStream + forceAndIndiceByteOffset + totalNumContacts * 4u);

    PxsCachedTransform trimeshTransformCached;
    pxgCachedTransformReadWarp(trimeshTransformCached, transformCache + transformCacheRef1);

    PxsCachedTransform sphereTransformCached;
    pxgCachedTransformReadWarp(sphereTransformCached, transformCache + transformCacheRef0);

    const PxgVec3 worldNormal = pxgGetWorldNormal(multiManifold.mContacts[singleManifoldIndex][0],
        trimeshTransformCached.transform, numContacts, singleManifoldIndex, threadIndexInWarp,
        threadIndexInManifold);

    if (hasContacts)
    {
        const PxgManifoldContact point = multiManifold.mContacts[singleManifoldIndex][threadIndexInManifold];

        if (threadIndexInManifold == 0u)
            pxgWriteCompressedContact(patches, singleManifoldIndex, writeIndex, numContacts,
                flip ? -worldNormal : worldNormal, materialIndices.x, materialIndices.y, materials);

        float pen = point.penetration;
        PxgVec3 worldPt;
        if (shape0.type == PXG_GEOMETRY_SPHERE)
        {
            const float radius = shape0.scale.scale.y;
            pen = pen - radius;
            worldPt = sphereTransformCached.transform.p - worldNormal * radius;
        }
        else if (shape0.type == PXG_GEOMETRY_CAPSULE)
        {
            const float radius = shape0.scale.scale.y;
            pen = pen - radius;
            worldPt = pxgTransformPoint(sphereTransformCached.transform, point.pointA) - worldNormal * radius;
        }
        else
        {
            worldPt = pxgTransformPoint(trimeshTransformCached.transform, point.pointB);
        }

        if (contactByteOffset != 0xFFFFFFFFu)
            contacts[writeIndex] = float4(worldPt.x, worldPt.y, worldPt.z, pen);

        if (forceAndIndiceByteOffset != 0xFFFFFFFFu)
            faceIndex[writeIndex] = point.triIndex;
    }
}
#endif


// ---------------------------------------------------------------------------
// Shared arena mirrors for the narrowphase contact-generation TUs.
//
// These live here (the common include of `pxg_np_femclothprim.slang` and
// `pxg_np_sbprim_a.slang`) so a sibling TU can reuse them without including
// another TU's entry points, which would duplicate kernel symbols when the
// SPIR-V orchestrator links the modules.
// ---------------------------------------------------------------------------
#if PXG_WGSL
float pxgMirrorGetVec3Comp(PxgVec3 v, uint i)
{
    return i == 0u ? v.x : (i == 1u ? v.y : v.z);
}

struct PxgNodeIndexWgsl
{
    uint lo;
    uint hi;
};

// PxgContactManagerInput (16 B).
struct PxgContactManagerInputWgsl
{
    uint shapeRef0;
    uint shapeRef1;
    uint transformCacheRef0;
    uint transformCacheRef1;
};

// PxsCachedTransform (32 B: PxgTransform 28 + flags 4).
struct PxsCachedTransformWgsl
{
    PxgTransform transform;
    uint flags;
};

// PxgRigidFilterPair (32 B: 2x uint64 + uint + 12 B padding).
struct PxgRigidFilterPairWgsl
{
    uint index0Lo;
    uint index0Hi;
    uint index1Lo;
    uint index1Hi;
    uint index2;
    uint pad0;
    uint pad1;
    uint pad2;
};

// PxgFEMContactWriter (80 B: nine pointers + uint + pad).
struct PxgFEMContactWriterWgsl
{
    uint outPoint;
    uint outPointHi;
    uint outNormalPen;
    uint outNormalPenHi;
    uint outBarycentric;
    uint outBarycentricHi;
    uint outContactInfo;
    uint outContactInfoHi;
    uint totalContactCount;
    uint totalContactCountHi;
    uint contactByX;
    uint contactByXHi;
    uint tempContactByX;
    uint tempContactByXHi;
    uint contactIndexSortedByX;
    uint contactIndexSortedByXHi;
    uint contactSortedByX;
    uint contactSortedByXHi;
    uint maxNumContacts;
    uint pad0;
};

PxgContactManagerInputWgsl pxgArenaLdContactManagerInputWgsl(uint w)
{
    PxgContactManagerInputWgsl d;
    d.shapeRef0 = pxgArenaU(w + 0u);
    d.shapeRef1 = pxgArenaU(w + 4u);
    d.transformCacheRef0 = pxgArenaU(w + 8u);
    d.transformCacheRef1 = pxgArenaU(w + 12u);
    return d;
}

PxsCachedTransformWgsl pxgArenaLdCachedTransformWgsl(uint w)
{
    PxsCachedTransformWgsl d;
    d.transform.q = pxgQuat(pxgArenaF(w + 0u), pxgArenaF(w + 4u), pxgArenaF(w + 8u), pxgArenaF(w + 12u));
    d.transform.p = pxgVec3(pxgArenaF(w + 16u), pxgArenaF(w + 20u), pxgArenaF(w + 24u));
    d.flags = pxgArenaU(w + 28u);
    return d;
}

PxgRigidFilterPairWgsl pxgArenaLdRigidFilterPairWgsl(uint w)
{
    PxgRigidFilterPairWgsl d;
    d.index0Lo = pxgArenaU(w + 0u);
    d.index0Hi = pxgArenaU(w + 4u);
    d.index1Lo = pxgArenaU(w + 8u);
    d.index1Hi = pxgArenaU(w + 12u);
    d.index2 = pxgArenaU(w + 16u);
    return d;
}

uint pxgAtomicAddU32Wgsl(uint target, uint v) { return pxgArenaAtomicAddU(target, v); }

void pxgDefLoadShapePairWgsl(uint expectedType0, uint expectedType1, uint cmInputs, uint cmIdx,
    uint gpuShapes, out PxgShapeWgsl shape0, out uint transformCacheRef0, out PxgShapeWgsl shape1,
    out uint transformCacheRef1)
{
    const PxgContactManagerInputWgsl cmInput = pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);
    uint srcShape0 = gpuShapes + cmInput.shapeRef0 * 48u;
    uint srcShape1 = gpuShapes + cmInput.shapeRef1 * 48u;
    uint srcCacheRef0 = cmInput.transformCacheRef0;
    uint srcCacheRef1 = cmInput.transformCacheRef1;

    if (expectedType0 != expectedType1)
    {
        const uint type0 = pxgArenaU(srcShape0 + 40u);
        if (type0 != expectedType0)
        {
            const uint tmpShape = srcShape0;
            srcShape0 = srcShape1;
            srcShape1 = tmpShape;
            const uint tmpRef = srcCacheRef0;
            srcCacheRef0 = srcCacheRef1;
            srcCacheRef1 = tmpRef;
        }
    }

    shape0 = pxgArenaLdShapeWgsl(srcShape0);
    shape1 = pxgArenaLdShapeWgsl(srcShape1);
    transformCacheRef0 = srcCacheRef0;
    transformCacheRef1 = srcCacheRef1;
}

uint pxgCvxEncodeClothIndexWgsl(uint clothId, uint elementId) { return (clothId << 20u) | (elementId & 0x000fffffu); }

bool pxgCvxFilterFindWgsl(uint pairs, uint nbPairs, PxgRigidFilterPairWgsl pair, uint ignoreIndex2)
{
    uint l = 0u;
    uint r = nbPairs;

    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const PxgRigidFilterPairWgsl p = pxgArenaLdRigidFilterPairWgsl(pairs + mid * 32u);

        int cmp = 0;
        if (pair.index0Lo < p.index0Lo || (pair.index0Lo == p.index0Lo && pair.index0Hi < p.index0Hi))
            cmp = -1;
        else if (pair.index0Lo > p.index0Lo || (pair.index0Lo == p.index0Lo && pair.index0Hi > p.index0Hi))
            cmp = 1;
        else if (pair.index1Lo < p.index1Lo || (pair.index1Lo == p.index1Lo && pair.index1Hi < p.index1Hi))
            cmp = -1;
        else if (pair.index1Lo > p.index1Lo || (pair.index1Lo == p.index1Lo && pair.index1Hi > p.index1Hi))
            cmp = 1;
        else if (pair.index2 < p.index2)
            cmp = -1;
        else if (pair.index2 > p.index2)
            cmp = 1;

        if (cmp == 0 || (ignoreIndex2 != 0u && pair.index0Lo == p.index0Lo && pair.index0Hi == p.index0Hi &&
                pair.index1Lo == p.index1Lo && pair.index1Hi == p.index1Hi))
            return true;
        if (cmp < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

bool pxgCvxFilterFindRigidWgsl(uint pairs, uint nbPairs, uint rigidIdLo, uint rigidIdHi,
    uint compressedParticleId)
{
    PxgRigidFilterPairWgsl pair;
    pair.index0Lo = rigidIdLo;
    pair.index0Hi = rigidIdHi;
    pair.index1Lo = compressedParticleId;
    pair.index1Hi = 0u;
    pair.index2 = 0u;
    return pxgCvxFilterFindWgsl(pairs, nbPairs, pair, 1u);
}

uint pxgDefGlobalScanExclusiveSingleWarpWgsl(uint threadContributesElement, uint atomicCounter)
{
    const uint idxInWarp = pxgLaneIndex();

    const uint resultWarp = pxgBallot(threadContributesElement != 0u);
    const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
    const uint validCount = countbits(resultWarp);

    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 0u && validCount > 0u)
        startIndex = pxgAtomicAddU32Wgsl(atomicCounter, validCount);

    return pxgShfl(startIndex, 0u) + offset;
}

uint pxgDefGlobalScanExclusiveSingleWarpCountWgsl(uint numElements, uint atomicCounter)
{
    const uint idxInWarp = pxgLaneIndex();
    const uint incl = pxgWarpScanAddWgsl(numElements);
    const uint offset = incl - numElements;
    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 31u && incl > 0u)
        startIndex = pxgAtomicAddU32Wgsl(atomicCounter, incl);
    return pxgShfl(startIndex, 31u) + offset;
}

uint pxgDefGlobalScanExclusiveSingleWarpScratchWgsl(uint threadContributesElement, uint scratchSlot)
{
    const uint idxInWarp = pxgLaneIndex();

    const uint resultWarp = pxgBallot(threadContributesElement != 0u);
    const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
    const uint validCount = countbits(resultWarp);

    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 0u && validCount > 0u)
        startIndex = pxgScratchAtomicAddU(scratchSlot, validCount);

    return pxgShfl(startIndex, 0u) + offset;
}

uint pxgDefGlobalScanExclusiveSingleWarpCountScratchWgsl(uint numElements, uint scratchSlot)
{
    const uint idxInWarp = pxgLaneIndex();
    const uint incl = pxgWarpScanAddWgsl(numElements);
    const uint offset = incl - numElements;
    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 31u && incl > 0u)
        startIndex = pxgScratchAtomicAddU(scratchSlot, incl);
    return pxgShfl(startIndex, 31u) + offset;
}

bool pxgFemWriteContactWgsl(PxgFEMContactWriterWgsl w, uint index, float4 contact, float4 normalPen,
    float4 barycentric, uint pairInd0Lo, uint pairInd0Hi, uint pairInd1)
{
    if (index >= w.maxNumContacts)
        return false;

    pxgArenaSetU(w.contactByX + index * 8u, pairInd0Lo);
    pxgArenaSetU(w.contactByX + index * 8u + 4u, pairInd0Hi);
    pxgArenaSetU(w.tempContactByX + index * 4u, pairInd0Lo);
    pxgArenaSetU(w.contactIndexSortedByX + index * 4u, index);

    pxgArenaStFloat4(w.outPoint + index * 16u, contact);
    pxgArenaStFloat4(w.outNormalPen + index * 16u, normalPen);
    pxgArenaStFloat4(w.outBarycentric + index * 16u, barycentric);

    pxgArenaSetU(w.outContactInfo + index * 16u, pairInd0Lo);
    pxgArenaSetU(w.outContactInfo + index * 16u + 4u, pairInd0Hi);
    pxgArenaSetU(w.outContactInfo + index * 16u + 8u, pairInd1);

    return true;
}

struct PxgSoftBodyContactWriterWgsl
{
    uint outPoint;
    uint outPointHi;
    uint outNormalPen;
    uint outNormalPenHi;
    uint outBarycentric0;
    uint outBarycentric0Hi;
    uint outBarycentric1;
    uint outBarycentric1Hi;
    uint outContactInfo;
    uint outContactInfoHi;
    uint totalContactCount;
    uint totalContactCountHi;
    uint maxContacts;
    uint pad0;
};

bool pxgSbPrimSoftBodyWriteContactWgsl(PxgSoftBodyContactWriterWgsl w, uint index, float4 contact,
    float4 normalPen, float4 barycentric0, float4 barycentric1, uint pairId0, uint pairId1)
{
    if (index >= w.maxContacts)
        return false;

    pxgArenaStFloat4(w.outPoint + index * 16u, contact);
    pxgArenaStFloat4(w.outNormalPen + index * 16u, normalPen);
    pxgArenaStFloat4(w.outBarycentric0 + index * 16u, barycentric0);
    pxgArenaStFloat4(w.outBarycentric1 + index * 16u, barycentric1);

    pxgArenaSetU(w.outContactInfo + index * 16u, pairId0);
    pxgArenaSetU(w.outContactInfo + index * 16u + 4u, 0u);
    pxgArenaSetU(w.outContactInfo + index * 16u + 8u, pairId1);

    return true;
}

struct PxgSbPrimNonRigidPairWgsl
{
    uint index0Lo;
    uint index0Hi;
    uint index1;
    uint index2;
};

PxgSbPrimNonRigidPairWgsl pxgSbPrimLdNonRigidPairWgsl(uint w)
{
    PxgSbPrimNonRigidPairWgsl d;
    d.index0Lo = pxgArenaU(w + 0u);
    d.index0Hi = pxgArenaU(w + 4u);
    d.index1 = pxgArenaU(w + 8u);
    d.index2 = pxgArenaU(w + 12u);
    return d;
}

bool pxgSbPrimFindNonRigidWgsl(uint pairs, uint nbPairs, uint compressedId0, uint compressedId1)
{
    uint l = 0u;
    uint r = nbPairs;
    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const PxgSbPrimNonRigidPairWgsl p = pxgSbPrimLdNonRigidPairWgsl(pairs + mid * 16u);

        int cmp = 0;
        if (p.index0Hi != 0u)
            cmp = 1;
        else if (p.index0Lo < compressedId0)
            cmp = -1;
        else if (p.index0Lo > compressedId0)
            cmp = 1;
        else if (p.index1 < compressedId1)
            cmp = -1;
        else if (p.index1 > compressedId1)
            cmp = 1;
        else if (p.index2 > 0u)
            cmp = 1;

        if (cmp == 0 || (p.index0Hi == 0u && p.index0Lo == compressedId0 && p.index1 == compressedId1))
            return true;
        if (cmp < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

void pxgSbPrimWriteContactNoBarycentricFullWarpWgsl(PxgFEMContactWriterWgsl writer, bool intersect,
    PxgVec3 closestPointA, PxgVec3 closestPointB, float penOffset, PxgVec3 normal,
    bool flipOutputNormal, float restDist, uint pairInd0Lo, uint pairInd0Hi, uint pairInd1,
    uint rigidBodyMaterialId, uint idxInWarp)
{
    int32_t index = int32_t(0xffffffffu);
    if (idxInWarp == 0u && intersect)
    {
        index = int32_t(pxgAtomicAddU32Wgsl(writer.totalContactCount, 1u));

        if (index >= int32_t(writer.maxNumContacts))
            index = int32_t(0xffffffffu);
    }

    index = int32_t(pxgShfl(uint(index), 0u));

    float witnessA = 0.f;
    float witnessB = 0.f;
    float normalC = 0.f;
    if (idxInWarp < 3u)
    {
        witnessA = pxgMirrorGetVec3Comp(closestPointA, idxInWarp);
        witnessB = pxgMirrorGetVec3Comp(closestPointB, idxInWarp);
        normalC = pxgMirrorGetVec3Comp(normal, idxInWarp);
    }

    float pen = (witnessB - witnessA) * normalC;
    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u) + penOffset;

    const float outNormal = flipOutputNormal ? -normalC : normalC;

    const float4 outPoint = float4(pxgShfl(witnessB, 0u), pxgShfl(witnessB, 1u),
        pxgShfl(witnessB, 2u), restDist);
    const float4 outNormalPen = float4(pxgShfl(outNormal, 0u), pxgShfl(outNormal, 1u),
        pxgShfl(outNormal, 2u), pen);

    if (index != int32_t(0xffffffffu))
    {
        const uint i = uint(index);
        pxgArenaSetU(writer.contactByX + i * 8u, pairInd0Lo);
        pxgArenaSetU(writer.contactByX + i * 8u + 4u, pairInd0Hi);
        pxgArenaSetU(writer.tempContactByX + i * 4u, pairInd0Lo);
        pxgArenaSetU(writer.contactIndexSortedByX + i * 4u, i);

        pxgArenaStFloat4(writer.outPoint + i * 16u, outPoint);
        pxgArenaStFloat4(writer.outNormalPen + i * 16u, outNormalPen);

        if (idxInWarp == 0u)
        {
            pxgArenaSetU(writer.outContactInfo + i * 16u, pairInd0Lo);
            pxgArenaSetU(writer.outContactInfo + i * 16u + 4u, pairInd0Hi);
            pxgArenaSetU(writer.outContactInfo + i * 16u + 8u, pairInd1);
            pxgArenaSetU(writer.outContactInfo + i * 16u + 12u, rigidBodyMaterialId & 0x7fffffffu);
        }
    }
}
#endif
#include "pxg_np_sdf_shared.slang"

#endif
