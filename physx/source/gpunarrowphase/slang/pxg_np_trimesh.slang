// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/trimeshCollision.cu (2 kernels).

#ifndef PXG_NP_TRIMESH_SLANG_H
#define PXG_NP_TRIMESH_SLANG_H

#include "pxg_np_device.slang"
#include "pxg_np_convexmesh.slang"

static const uint PXG_PLANE_TRI_MAX_CONTACTS = 6u;
static const uint PXG_TRIMESH_SCRATCH_ENTRIES = (PXG_WARP_SIZE + 1u) * PXG_PLANE_TRI_MAX_CONTACTS;

groupshared PxgVec3 pxgTrimeshContacts[PXG_TRIMESH_SCRATCH_ENTRIES];
groupshared float pxgTrimeshSeparations[PXG_TRIMESH_SCRATCH_ENTRIES];
groupshared uint pxgTrimeshCounters[PXG_WARP_SIZE];
groupshared uint pxgTrimeshRetainedCount;
groupshared uint pxgTrimeshDoFullContactGen;

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void trimeshPlaneNarrowphase(
    float toleranceLength,
    uint cmInputs,
    uint cmOutputs,
    uint shapes,
    uint transformCache,
    uint contactDistance,
    uint materials,
    uint multiManifold,
    uint contactStream,
    uint patchStream,
    uint patchAndContactCounters,
    uint touchChangeFlags,
    uint patchChangeFlags,
    uint2 startContactPatches,
    uint2 startContactPoints,
    uint2 startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    float clusterTolerance,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint threadIndexInWarp = groupThreadId.x & 31u;
    if (threadIndexInWarp == 0u)
        pxgTrimeshRetainedCount = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint workIndex = groupId.x;

    PxgShapeWgsl trimeshShape, planeShape;
    uint trimeshCacheRef, planeCacheRef;
    pxgLoadShapePairWarpWgsl(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_PLANE, cmInputs, workIndex, shapes,
        trimeshShape, trimeshCacheRef, planeShape, planeCacheRef);

    const PxsCachedTransform trimeshTransformCache =
        pxgArenaLdCachedTransform(transformCache + trimeshCacheRef * 32u);
    const PxsCachedTransform planeTransformCache =
        pxgArenaLdCachedTransform(transformCache + planeCacheRef * 32u);
    const float cDistance =
        pxgArenaF(contactDistance + trimeshCacheRef * 4u) +
        pxgArenaF(contactDistance + planeCacheRef * 4u);

    const PxgTransform planeTransform = planeTransformCache.transform;
    const PxgTransform trimeshTransform = trimeshTransformCache.transform;

    uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

    uint nodes;
    uint trimeshVerts;
    const uint4 counts = pxgReadTriangleMesh1Wgsl(trimeshGeomPtr, nodes, trimeshVerts);
    const uint numVerts = counts.x;

    const uint numIterationsRequired = pxgWgUniform((numVerts + 31u) / 32u);

    PxgVec3 mn = pxgVec3(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    PxgVec3 mx = pxgVec3(-PXG_MAX_REAL, -PXG_MAX_REAL, -PXG_MAX_REAL);

    const uint nbNodes = pxgArenaU(nodes + 1152u);
    if (threadIndexInWarp < nbNodes)
    {
        const float4 min4 = pxgArenaLdFloat4(nodes + threadIndexInWarp * 16u);
        const float4 max4 = pxgArenaLdFloat4(nodes + 512u + threadIndexInWarp * 16u);
        mn = pxgVec3(min4.x, min4.y, min4.z);
        mx = pxgVec3(max4.x, max4.y, max4.z);
    }

    float tmp;
    pxgMinIndex(mn.x, PXG_FULL_MASK, tmp); mn.x = tmp;
    pxgMinIndex(mn.y, PXG_FULL_MASK, tmp); mn.y = tmp;
    pxgMinIndex(mn.z, PXG_FULL_MASK, tmp); mn.z = tmp;
    pxgMaxIndex(mx.x, PXG_FULL_MASK, tmp); mx.x = tmp;
    pxgMaxIndex(mx.y, PXG_FULL_MASK, tmp); mx.y = tmp;
    pxgMaxIndex(mx.z, PXG_FULL_MASK, tmp); mx.z = tmp;

    const float4 extents4_f = float4(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z, 0.f) * 0.5f;
    const float minMargin = pxgCalculatePCMConvexMargin(extents4_f, trimeshShape.scale.scale, toleranceLength) * 0.5f;
    const float ratio = 0.1f;
    const float breakingThresholdRatio = 0.5f;

    PxgTransform trimeshToPlane;
    trimeshToPlane.q = pxgQuatConjugate(planeTransform.q) * trimeshTransform.q;
    trimeshToPlane.p = pxgQuatRotateInv(planeTransform.q, trimeshTransform.p - planeTransform.p);

    const uint manifoldAddr = multiManifold + workIndex * 1216u;
    const bool invalidate = pxgInvalidateManifoldWgsl(trimeshToPlane, manifoldAddr, minMargin, ratio);
    bool lostContacts = false;
    if (!invalidate)
    {
        const float projectBreakingThreshold = minMargin * breakingThresholdRatio;
        lostContacts = pxgRefreshManifoldsWgsl(trimeshToPlane, projectBreakingThreshold, manifoldAddr);
    }

    const bool fullContactGen = invalidate || lostContacts;
    const PxgVec3 worldNormal = pxgQuatRotate(planeTransform.q, pxgVec3(1.f, 0.f, 0.f));

    if (pxgWgUniformB(fullContactGen))
    {
        for (uint vertInd = 0u; vertInd < numIterationsRequired; ++vertInd)
        {
            const uint i = vertInd * 32u + threadIndexInWarp;
            bool hasContact = false;
            PxgVec3 worldPoint = pxgVec3(0.f, 0.f, 0.f);
            float separation = PXG_MAX_REAL;

            if (i < numVerts)
            {
                const float4 point = pxgArenaLdFloat4(trimeshVerts + i * 16u);
                const PxgVec3 tp = pxgFloat4ToVec3(point);
                const PxgVec3 p = pxgVertex2Shape(tp, trimeshShape.scale.scale, trimeshShape.scale.rotation);
                const PxgVec3 pInPlaneSpace = pxgTransformPoint(trimeshToPlane, p);

                if (cDistance >= pInPlaneSpace.x)
                {
                    separation = pInPlaneSpace.x;
                    worldPoint = pxgTransformPoint(trimeshTransform, p);
                    hasContact = true;
                }
            }

            int mask = int(pxgBallot(hasContact));
            mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, false, worldPoint, separation,
                worldNormal, mask, clusterTolerance);

            const uint newCount = countbits(uint(mask));
            hasContact = (mask & (1 << int(threadIndexInWarp))) != 0;

            const uint prevRetained = pxgTrimeshRetainedCount;
            if (hasContact)
            {
                const uint offset = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));
                const uint index = prevRetained + offset;
                pxgTrimeshContacts[index] = worldPoint;
                pxgTrimeshSeparations[index] = separation;
            }

            GroupMemoryBarrierWithGroupSync();

            const uint totalContacts = prevRetained + newCount;
            if (pxgWgUniformB(totalContacts <= PXG_PLANE_TRI_MAX_CONTACTS))
            {
                if (threadIndexInWarp == 0u)
                    pxgTrimeshRetainedCount = totalContacts;
            }
            else
            {
                bool keep = threadIndexInWarp < totalContacts;
                if (keep)
                {
                    worldPoint = pxgTrimeshContacts[threadIndexInWarp];
                    separation = pxgTrimeshSeparations[threadIndexInWarp];
                }
                else
                {
                    worldPoint = pxgVec3(0.f, 0.f, 0.f);
                    separation = PXG_MAX_REAL;
                }

                mask = int(pxgBallot(keep));
                mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, false, worldPoint,
                    separation, worldNormal, mask, clusterTolerance);
                keep = (mask & (1 << int(threadIndexInWarp))) != 0;

                GroupMemoryBarrierWithGroupSync();

                if (threadIndexInWarp == 0u)
                    pxgTrimeshRetainedCount = countbits(uint(mask));

                if (keep)
                {
                    const uint offset2 = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));
                    pxgTrimeshContacts[offset2] = worldPoint;
                    pxgTrimeshSeparations[offset2] = separation;
                }
            }

            GroupMemoryBarrierWithGroupSync();
        }

        const uint retained = pxgTrimeshRetainedCount;
        if (retained != 0u)
        {
            if (threadIndexInWarp == 0u)
            {
                pxgArenaSetU(manifoldAddr + 1200u, 1u);
                pxgArenaSetU(manifoldAddr + 1152u, retained);
                pxgArenaStFloat4(manifoldAddr + 1168u,
                    float4(trimeshToPlane.q.x, trimeshToPlane.q.y, trimeshToPlane.q.z, trimeshToPlane.q.w));
                pxgArenaStFloat4(manifoldAddr + 1184u,
                    float4(trimeshToPlane.p.x, trimeshToPlane.p.y, trimeshToPlane.p.z, 0.f));
            }

            if (threadIndexInWarp < retained)
            {
                PxgManifoldContact mc;
                mc.pointA = pxgTransformInvPoint(trimeshTransform, pxgTrimeshContacts[threadIndexInWarp]);
                PxgVec3 planePoint = pxgTransformInvPoint(planeTransform, pxgTrimeshContacts[threadIndexInWarp]);
                planePoint.x = 0.f;
                mc.pointB = planePoint;
                mc.normal = pxgVec3(1.f, 0.f, 0.f);
                mc.penetration = pxgTrimeshSeparations[threadIndexInWarp];
                mc.triIndex = 0xFFFFFFFFu;
                mc.pad = 0u;
                pxgArenaStManifoldContact(manifoldAddr + threadIndexInWarp * 48u, mc);
            }
        }
        else if (threadIndexInWarp == 0u)
        {
            pxgArenaSetU(manifoldAddr + 1200u, 0u);
        }
    }
    else
    {
        const uint nbMan = pxgArenaU(manifoldAddr + 1200u);
        if (nbMan != 0u)
        {
            const uint nbC = pxgArenaU(manifoldAddr + 1152u);
            if (threadIndexInWarp < nbC)
            {
                const PxgManifoldContact mc = pxgArenaLdManifoldContact(manifoldAddr + threadIndexInWarp * 48u);
                pxgTrimeshContacts[threadIndexInWarp] = pxgTransformPoint(trimeshTransform, mc.pointA);
                pxgTrimeshSeparations[threadIndexInWarp] = mc.penetration;
            }
            if (threadIndexInWarp == 0u)
                pxgTrimeshRetainedCount = nbC;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint nbContacts = pxgTrimeshRetainedCount;
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    if (threadIndexInWarp == 0u && nbContacts != 0u)
    {
        contactByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 4u, 16u * nbContacts);
        forceAndIndiceByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 8u, 4u * nbContacts);

        if ((contactByteOffset + 16u * nbContacts) > contactBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu;
        }
        if ((forceAndIndiceByteOffset + 4u * nbContacts) > forceBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu;
            contactByteOffset = 0xFFFFFFFFu;
        }
    }

    contactByteOffset = pxgShfl(contactByteOffset, 0u);

    const uint outAddr = cmOutputs + workIndex * 48u;
    if (contactByteOffset != 0xFFFFFFFFu)
    {
        if (threadIndexInWarp < nbContacts)
        {
            const PxgVec3 pt = pxgTrimeshContacts[threadIndexInWarp];
            pxgArenaStFloat4(contactStream + contactByteOffset + threadIndexInWarp * 16u,
                float4(pt.x, pt.y, pt.z, pxgTrimeshSeparations[threadIndexInWarp]));
        }
        if (threadIndexInWarp == 0u)
        {
            pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
            pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
        }
    }
    else
    {
        if (threadIndexInWarp == 0u)
        {
            pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
            pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
        }
        nbContacts = 0u;
    }

    if (threadIndexInWarp == 0u)
    {
        const uint patchIndex = pxgRegisterContactPatchWgsl(cmOutputs, patchAndContactCounters,
            touchChangeFlags, patchChangeFlags, startContactPatches, patchBytesLimit, workIndex, nbContacts);
        pxgInsertIntoPatchStreamWgsl(materials, patchStream, planeShape, trimeshShape, patchIndex,
            worldNormal, nbContacts);
    }
}
#else
[shader("compute")]
[numthreads(1024, 1, 1)]
void trimeshPlaneNarrowphase(
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxsMaterialData* materials,
    PxgPersistentContactMultiManifold* multiManifold,
    uint8_t* contactStream,
    uint8_t* patchStream,
    PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags,
    uint* patchChangeFlags,
    uint8_t* startContactPatches,
    uint8_t* startContactPoints,
    uint8_t* startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    float clusterTolerance,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (groupThreadId.x == 0u)
        pxgTrimeshRetainedCount = 0u;

    // The reference launches 1024 threads, so every one of the 32 `counters`
    // slots is written each iteration. The A/B launchers use 512 threads (see
    // README), so slots 16..31 would otherwise be stale shared memory and the
    // warp-inclusive scan at lane 31 would pick them up.
    if (groupThreadId.x < PXG_WARP_SIZE)
        pxgTrimeshCounters[groupThreadId.x] = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint workIndex = groupId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    PxgShape trimeshShape, planeShape;
    uint trimeshCacheRef, planeCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_PLANE, cmInputs, workIndex, shapes,
        trimeshShape, trimeshCacheRef, planeShape, planeCacheRef);

    const PxsCachedTransform trimeshTransformCache = transformCache[trimeshCacheRef];
    const PxsCachedTransform planeTransformCache = transformCache[planeCacheRef];
    const float cDistance = contactDistance[trimeshCacheRef] + contactDistance[planeCacheRef];

    const PxgTransform planeTransform = planeTransformCache.transform;
    const PxgTransform trimeshTransform = trimeshTransformCache.transform;

    uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

    PxgBV32DataPacked* nodes;
    float4* trimeshVerts;
    const uint4 counts = pxgReadTriangleMesh1(trimeshGeomPtr, nodes, trimeshVerts);
    const uint numVerts = counts.x;

    const uint numIterationsRequired = (numVerts + groupDim.x - 1u) / groupDim.x;

    PxgVec3 mn = pxgVec3(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    PxgVec3 mx = pxgVec3(-PXG_MAX_REAL, -PXG_MAX_REAL, -PXG_MAX_REAL);

    if (threadIndexInWarp < nodes->mNbNodes)
    {
        const PxgVec4 min4 = nodes->mMin[threadIndexInWarp];
        const PxgVec4 max4 = nodes->mMax[threadIndexInWarp];

        mn = pxgVec3(min4.x, min4.y, min4.z);
        mx = pxgVec3(max4.x, max4.y, max4.z);
    }

    float tmp;
    pxgMinIndex(mn.x, PXG_FULL_MASK, tmp); mn.x = tmp;
    pxgMinIndex(mn.y, PXG_FULL_MASK, tmp); mn.y = tmp;
    pxgMinIndex(mn.z, PXG_FULL_MASK, tmp); mn.z = tmp;
    pxgMaxIndex(mx.x, PXG_FULL_MASK, tmp); mx.x = tmp;
    pxgMaxIndex(mx.y, PXG_FULL_MASK, tmp); mx.y = tmp;
    pxgMaxIndex(mx.z, PXG_FULL_MASK, tmp); mx.z = tmp;

    const float4 extents4_f = float4(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z, 0.f) * 0.5f;

    const float minMargin = pxgCalculatePCMConvexMargin(extents4_f, trimeshShape.scale.scale, toleranceLength) * 0.5f;
    const float ratio = 0.1f;
    const float breakingThresholdRatio = 0.5f;

    bool lostContacts = false;

    PxgTransform trimeshToPlane;
    trimeshToPlane.q = pxgQuatConjugate(planeTransform.q) * trimeshTransform.q;
    trimeshToPlane.p = pxgQuatRotateInv(planeTransform.q, trimeshTransform.p - planeTransform.p);

    const uint warpIndex = groupThreadId.x / 32u;

    if (warpIndex == 0u)
    {
        const bool invalidate = pxgInvalidateManifold(trimeshToPlane, &multiManifold[workIndex], minMargin, ratio);

        if (!invalidate)
        {
            const float projectBreakingThreshold = minMargin * breakingThresholdRatio;

            lostContacts = pxgRefreshManifolds(trimeshToPlane, projectBreakingThreshold,
                multiManifold + workIndex);
        }

        const bool fullContactGen = invalidate || lostContacts;

        if (groupThreadId.x == 0u)
            pxgTrimeshDoFullContactGen = fullContactGen ? 1u : 0u;
    }

    const PxgVec3 worldNormal = pxgQuatRotate(planeTransform.q, pxgVec3(1.f, 0.f, 0.f));

    GroupMemoryBarrierWithGroupSync();

    if (pxgTrimeshDoFullContactGen != 0u)
    {
        for (uint vertInd = 0; vertInd < numIterationsRequired; vertInd++)
        {
            const uint i = vertInd * groupDim.x + groupThreadId.x;
            bool hasContact = false;
            PxgVec3 worldPoint = pxgVec3(0.f, 0.f, 0.f);
            float separation = PXG_MAX_REAL;

            if (i < numVerts)
            {
                const float4 point = trimeshVerts[i];

                const PxgVec3 tp = pxgFloat4ToVec3(point);
                const PxgVec3 p = pxgVertex2Shape(tp, trimeshShape.scale.scale, trimeshShape.scale.rotation);

                const PxgVec3 pInPlaneSpace = pxgTransformPoint(trimeshToPlane, p);

                if (cDistance >= pInPlaneSpace.x)
                {
                    separation = pInPlaneSpace.x;
                    worldPoint = pxgTransformPoint(trimeshTransform, p);
                    hasContact = true;
                }
            }

            int mask = int(pxgBallot(hasContact));

            mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, false, worldPoint, separation,
                worldNormal, mask, clusterTolerance);

            pxgTrimeshCounters[warpIndex] = countbits(uint(mask));

            hasContact = (mask & (1 << int(threadIndexInWarp))) != 0;

            GroupMemoryBarrierWithGroupSync();

            const uint counter = pxgTrimeshCounters[threadIndexInWarp];

            const uint contactCount = pxgWarpScanAdd(counter);

            uint contactWarpOffset = contactCount - counter;

            contactWarpOffset = pxgShfl(contactWarpOffset, warpIndex);

            const uint offset = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));

            if (hasContact)
            {
                const uint index = offset + contactWarpOffset + pxgTrimeshRetainedCount;
                pxgTrimeshContacts[index] = worldPoint;
                pxgTrimeshSeparations[index] = separation;
            }

            const uint totalContacts = pxgShfl(contactCount, 31u) + pxgTrimeshRetainedCount;
            GroupMemoryBarrierWithGroupSync();

            if (warpIndex == 0u)
            {
                hasContact = false;
                for (uint ind = 0; ind < totalContacts;)
                {
                    const uint readMask = ~pxgBallot(hasContact);

                    if (!hasContact)
                    {
                        const uint readIndex = countbits(readMask & ((1u << threadIndexInWarp) - 1u)) + ind;

                        if (readIndex < totalContacts)
                        {
                            worldPoint = pxgTrimeshContacts[readIndex];
                            separation = pxgTrimeshSeparations[readIndex];
                            hasContact = true;
                        }
                    }

                    mask = int(pxgBallot(hasContact));
                    ind += countbits(readMask);

                    mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, false, worldPoint,
                        separation, worldNormal, mask, clusterTolerance);

                    hasContact = (mask & (1 << int(threadIndexInWarp))) != 0;
                }

                AllMemoryBarrierWithWaveSync();

                pxgTrimeshRetainedCount = countbits(pxgBallot(hasContact));

                if (hasContact)
                {
                    const uint offset2 = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));
                    pxgTrimeshContacts[offset2] = worldPoint;
                    pxgTrimeshSeparations[offset2] = separation;
                }
            }

            GroupMemoryBarrierWithGroupSync();
        }

        if (warpIndex == 0u)
        {
            PxgPersistentContactMultiManifold* manifold = &multiManifold[workIndex];
            if (pxgTrimeshRetainedCount != 0u)
            {
                if (groupThreadId.x == 0u)
                {
                    manifold->mNbManifolds = 1u;
                    manifold->mNbContacts[0] = pxgTrimeshRetainedCount;
                    manifold->mRelativeTransform.q.q = float4(trimeshToPlane.q.x, trimeshToPlane.q.y,
                        trimeshToPlane.q.z, trimeshToPlane.q.w);
                    manifold->mRelativeTransform.p = float4(trimeshToPlane.p.x, trimeshToPlane.p.y,
                        trimeshToPlane.p.z, 0.f);
                }

                if (groupThreadId.x < pxgTrimeshRetainedCount)
                {
                    PxgManifoldContact* contact = &manifold->mContacts[0][groupThreadId.x];
                    contact->pointA = pxgTransformInvPoint(trimeshTransform, pxgTrimeshContacts[groupThreadId.x]);
                    PxgVec3 planePoint = pxgTransformInvPoint(planeTransform, pxgTrimeshContacts[groupThreadId.x]);
                    planePoint.x = 0.f;
                    contact->pointB = planePoint;
                    contact->normal = pxgVec3(1.f, 0.f, 0.f);
                    contact->penetration = pxgTrimeshSeparations[groupThreadId.x];
                    contact->triIndex = 0xFFFFFFFFu;
                }
            }
            else
                manifold->mNbManifolds = 0u;
        }
    }
    else
    {
        if (warpIndex == 0u)
        {
            PxgPersistentContactMultiManifold* manifold = &multiManifold[workIndex];

            if (manifold->mNbManifolds != 0u)
            {
                if (groupThreadId.x < manifold->mNbContacts[0])
                {
                    PxgManifoldContact* contact = &manifold->mContacts[0][groupThreadId.x];
                    pxgTrimeshContacts[groupThreadId.x] = pxgTransformPoint(trimeshTransform, contact->pointA);
                    pxgTrimeshSeparations[groupThreadId.x] = contact->penetration;
                }

                if (groupThreadId.x == 0u)
                    pxgTrimeshRetainedCount = manifold->mNbContacts[0];
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (warpIndex == 0u)
    {
        uint nbContacts = pxgTrimeshRetainedCount;

        uint contactByteOffset = 0xFFFFFFFFu;
        uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

        if (threadIndexInWarp == 0u)
        {
            if (nbContacts != 0u)
            {
                contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes, 16u * nbContacts);
                forceAndIndiceByteOffset = pxgAtomicAddU32(&patchAndContactCounters->forceAndIndiceBytes, 4u * nbContacts);

                if ((contactByteOffset + 16u * nbContacts) > contactBytesLimit)
                {
                    InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
                    contactByteOffset = 0xFFFFFFFFu;
                }

                if ((forceAndIndiceByteOffset + 4u * nbContacts) > forceBytesLimit)
                {
                    InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
                    forceAndIndiceByteOffset = 0xFFFFFFFFu;
                }
            }
        }

        contactByteOffset = pxgShfl(contactByteOffset, 0u);

        PxsContactManagerOutput* output = cmOutputs + workIndex;
        if (contactByteOffset != 0xFFFFFFFFu)
        {
            float4* baseContactStream = (float4*)(contactStream + contactByteOffset);
            if (threadIndexInWarp < nbContacts)
            {
                baseContactStream[threadIndexInWarp] = float4(pxgTrimeshContacts[threadIndexInWarp].x,
                    pxgTrimeshContacts[threadIndexInWarp].y, pxgTrimeshContacts[threadIndexInWarp].z,
                    pxgTrimeshSeparations[threadIndexInWarp]);
            }

            if (threadIndexInWarp == 0u)
            {
                output->contactForces = (float*)(startContactForces + forceAndIndiceByteOffset);
                output->contactPoints = startContactPoints + contactByteOffset;
            }
        }
        else
        {
            if (threadIndexInWarp == 0u)
            {
                output->contactForces = (float*)0;
                output->contactPoints = (uint8_t*)0;
            }
            nbContacts = 0u;
        }

        if (threadIndexInWarp == 0u)
        {
            const uint patchIndex = pxgRegisterContactPatch(cmOutputs, patchAndContactCounters,
                touchChangeFlags, patchChangeFlags, startContactPatches, patchBytesLimit, workIndex, nbContacts);

            if (nbContacts == 0u)
                (cmOutputs + workIndex)->contactPatches = (uint8_t*)0;

            pxgInsertIntoPatchStream(materials, patchStream, planeShape, trimeshShape, patchIndex,
                worldNormal, nbContacts);
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void trimeshHeightfieldNarrowphase(
    float toleranceLength,
    uint cmInputs,
    uint cmOutputs,
    uint shapes,
    uint transformCache,
    uint contactDistance,
    uint materials,
    uint contactStream,
    uint patchStream,
    uint patchAndContactCounters,
    uint touchChangeFlags,
    uint patchChangeFlags,
    uint2 startContactPatches,
    uint2 startContactPoints,
    uint2 startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    float clusterBias,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint threadIndexInWarp = groupThreadId.x & 31u;
    if (threadIndexInWarp == 0u)
        pxgTrimeshRetainedCount = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint workIndex = groupId.x;

    PxgShapeWgsl trimeshShape, heightfieldShape;
    uint trimeshCacheRef, heightfieldCacheRef;
    pxgLoadShapePairWarpWgsl(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, workIndex, shapes,
        trimeshShape, trimeshCacheRef, heightfieldShape, heightfieldCacheRef);

    const PxsCachedTransform trimeshTransformCache =
        pxgArenaLdCachedTransform(transformCache + trimeshCacheRef * 32u);
    const PxsCachedTransform heightfieldTransformCache =
        pxgArenaLdCachedTransform(transformCache + heightfieldCacheRef * 32u);
    const float cDistance =
        pxgArenaF(contactDistance + trimeshCacheRef * 4u) +
        pxgArenaF(contactDistance + heightfieldCacheRef * 4u);

    const PxgTransform trimeshTransform = trimeshTransformCache.transform;
    const PxgTransform heightfieldTransform = heightfieldTransformCache.transform;

    uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

    uint nodes;
    uint trimeshVerts;
    const uint4 counts = pxgReadTriangleMesh1Wgsl(trimeshGeomPtr, nodes, trimeshVerts);
    const uint numVerts = counts.x;

    const uint numIterationsRequired = pxgWgUniform((numVerts + 31u) / 32u);

    PxgTransform trimeshToHeightfield;
    trimeshToHeightfield.q = pxgQuatConjugate(heightfieldTransform.q) * trimeshTransform.q;
    trimeshToHeightfield.p = pxgQuatRotateInv(heightfieldTransform.q, trimeshTransform.p - heightfieldTransform.p);

    const PxgVec3 worldNormal = pxgQuatRotate(heightfieldTransform.q, pxgVec3(1.f, 0.f, 0.f));

    for (uint ind = 0u; ind < numIterationsRequired; ++ind)
    {
        const uint i = ind * 32u + threadIndexInWarp;
        bool hasContact = false;
        PxgVec3 worldPoint = pxgVec3(0.f, 0.f, 0.f);
        float separation = 0.f;

        if (i < numVerts)
        {
            const float4 point = pxgArenaLdFloat4(trimeshVerts + i * 16u);
            const PxgVec3 tp = pxgFloat4ToVec3(point);
            const PxgVec3 p = pxgVertex2Shape(tp, trimeshShape.scale.scale, trimeshShape.scale.rotation);
            const PxgVec3 pInHeightfieldSpace = pxgTransformPoint(trimeshToHeightfield, p);

            separation = pInHeightfieldSpace.x;
            if (cDistance >= pInHeightfieldSpace.x)
            {
                worldPoint = pxgTransformPoint(trimeshTransform, p);
                hasContact = true;
            }
        }

        int mask = int(pxgBallot(hasContact));
        mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, true, worldPoint, separation,
            worldNormal, mask, clusterBias);

        const uint newCount = countbits(uint(mask));
        hasContact = (mask & (1 << int(threadIndexInWarp))) != 0;

        const uint prevRetained = pxgTrimeshRetainedCount;
        if (hasContact)
        {
            const uint offset = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));
            const uint index = prevRetained + offset;
            pxgTrimeshContacts[index] = worldPoint;
            pxgTrimeshSeparations[index] = separation;
        }

        GroupMemoryBarrierWithGroupSync();

        const uint totalContacts = prevRetained + newCount;
        if (pxgWgUniformB(totalContacts <= PXG_PLANE_TRI_MAX_CONTACTS))
        {
            if (threadIndexInWarp == 0u)
                pxgTrimeshRetainedCount = totalContacts;
        }
        else
        {
            bool keep = threadIndexInWarp < totalContacts;
            if (keep)
            {
                worldPoint = pxgTrimeshContacts[threadIndexInWarp];
                separation = pxgTrimeshSeparations[threadIndexInWarp];
            }
            else
            {
                worldPoint = pxgVec3(0.f, 0.f, 0.f);
                separation = PXG_MAX_REAL;
            }

            mask = int(pxgBallot(keep));
            mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, true, worldPoint,
                separation, worldNormal, mask, clusterBias);
            keep = (mask & (1 << int(threadIndexInWarp))) != 0;

            GroupMemoryBarrierWithGroupSync();

            if (threadIndexInWarp == 0u)
                pxgTrimeshRetainedCount = countbits(uint(mask));

            if (keep)
            {
                const uint offset2 = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));
                pxgTrimeshContacts[offset2] = worldPoint;
                pxgTrimeshSeparations[offset2] = separation;
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    uint nbContacts = pxgTrimeshRetainedCount;
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    if (threadIndexInWarp == 0u && nbContacts != 0u)
    {
        contactByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 4u, 16u * nbContacts);
        forceAndIndiceByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 8u, 4u * nbContacts);

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu;
        }
        else if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu;
            contactByteOffset = 0xFFFFFFFFu;
        }
    }

    contactByteOffset = pxgShfl(contactByteOffset, 0u);

    const uint outAddr = cmOutputs + workIndex * 48u;
    if (contactByteOffset != 0xFFFFFFFFu)
    {
        if (threadIndexInWarp < nbContacts)
        {
            const PxgVec3 pt = pxgTrimeshContacts[threadIndexInWarp];
            pxgArenaStFloat4(contactStream + contactByteOffset + threadIndexInWarp * 16u,
                float4(pt.x, pt.y, pt.z, pxgTrimeshSeparations[threadIndexInWarp]));
        }
        if (threadIndexInWarp == 0u)
        {
            pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
            pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
        }
    }
    else
    {
        if (threadIndexInWarp == 0u)
        {
            pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
            pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
        }
        nbContacts = 0u;
    }

    if (threadIndexInWarp == 0u)
    {
        const uint patchIndex = pxgRegisterContactPatchWgsl(cmOutputs, patchAndContactCounters,
            touchChangeFlags, patchChangeFlags, startContactPatches, patchBytesLimit, workIndex, nbContacts);
        pxgInsertIntoPatchStreamWgsl(materials, patchStream, heightfieldShape, trimeshShape, patchIndex,
            worldNormal, nbContacts);
    }
}
#else
[shader("compute")]
[numthreads(1024, 1, 1)]
void trimeshHeightfieldNarrowphase(
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxsMaterialData* materials,
    uint8_t* contactStream,
    uint8_t* patchStream,
    PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags,
    uint* patchChangeFlags,
    uint8_t* startContactPatches,
    uint8_t* startContactPoints,
    uint8_t* startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    float clusterBias,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (groupThreadId.x == 0u)
        pxgTrimeshRetainedCount = 0u;

    // See trimeshPlaneNarrowphase: the 512-thread A/B launch leaves counters
    // 16..31 unwritten, so clear them explicitly.
    if (groupThreadId.x < PXG_WARP_SIZE)
        pxgTrimeshCounters[groupThreadId.x] = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint workIndex = groupId.x;

    PxgShape trimeshShape, heightfieldShape;
    uint trimeshCacheRef, heightfieldCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, workIndex, shapes,
        trimeshShape, trimeshCacheRef, heightfieldShape, heightfieldCacheRef);

    const PxsCachedTransform trimeshTransformCache = transformCache[trimeshCacheRef];
    const PxsCachedTransform heightfieldTransformCache = transformCache[heightfieldCacheRef];
    const float cDistance = contactDistance[trimeshCacheRef] + contactDistance[heightfieldCacheRef];

    const PxgTransform trimeshTransform = trimeshTransformCache.transform;
    const PxgTransform heightfieldTransform = heightfieldTransformCache.transform;

    uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

    PxgBV32DataPacked* nodes;
    float4* trimeshVerts;
    const uint4 counts = pxgReadTriangleMesh1(trimeshGeomPtr, nodes, trimeshVerts);
    const uint numVerts = counts.x;

    const uint numIterationsRequired = (numVerts + groupDim.x - 1u) / groupDim.x;

    const uint threadIndexInWarp = groupThreadId.x & 31u;
    const uint warpIndex = groupThreadId.x / 32u;

    PxgTransform trimeshToHeightfield;
    trimeshToHeightfield.q = pxgQuatConjugate(heightfieldTransform.q) * trimeshTransform.q;
    trimeshToHeightfield.p = pxgQuatRotateInv(heightfieldTransform.q, trimeshTransform.p - heightfieldTransform.p);

    const PxgVec3 worldNormal = pxgQuatRotate(heightfieldTransform.q, pxgVec3(1.f, 0.f, 0.f));

    for (uint ind = 0; ind < numIterationsRequired; ind++)
    {
        const uint i = ind * groupDim.x + groupThreadId.x;
        bool hasContact = false;
        PxgVec3 worldPoint = pxgVec3(0.f, 0.f, 0.f);
        float separation = 0.f;

        if (i < numVerts)
        {
            const float4 point = trimeshVerts[i];

            const PxgVec3 tp = pxgFloat4ToVec3(point);
            const PxgVec3 p = pxgVertex2Shape(tp, trimeshShape.scale.scale, trimeshShape.scale.rotation);

            const PxgVec3 pInHeightfieldSpace = pxgTransformPoint(trimeshToHeightfield, p);

            separation = pInHeightfieldSpace.x;

            if (cDistance >= pInHeightfieldSpace.x)
            {
                worldPoint = pxgTransformPoint(trimeshTransform, p);
                hasContact = true;
            }
        }

        int mask = int(pxgBallot(hasContact));

        mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, true, worldPoint, separation,
            worldNormal, mask, clusterBias);

        pxgTrimeshCounters[warpIndex] = countbits(uint(mask));

        GroupMemoryBarrierWithGroupSync();

        const uint contactCount = pxgWarpScanAdd(pxgTrimeshCounters[threadIndexInWarp]);

        uint contactWarpOffset = contactCount - pxgTrimeshCounters[threadIndexInWarp];

        contactWarpOffset = pxgShfl(contactWarpOffset, warpIndex);

        const uint offset = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));

        if (hasContact)
        {
            const uint index = offset + contactWarpOffset + pxgTrimeshRetainedCount;
            pxgTrimeshContacts[index] = worldPoint;
            pxgTrimeshSeparations[index] = separation;
        }

        GroupMemoryBarrierWithGroupSync();

        const uint totalContacts = pxgShfl(contactCount, 31u) + pxgTrimeshRetainedCount;

        if (warpIndex == 0u)
        {
            hasContact = false;
            for (uint ind2 = 0; ind2 < totalContacts;)
            {
                const uint readMask = ~pxgBallot(hasContact);

                if (!hasContact)
                {
                    const uint readIndex = countbits(readMask & ((1u << threadIndexInWarp) - 1u));

                    if ((ind2 + readIndex) < totalContacts)
                    {
                        worldPoint = pxgTrimeshContacts[readIndex];
                        separation = pxgTrimeshSeparations[readIndex];
                        hasContact = true;
                    }
                }

                mask = int(pxgBallot(hasContact));
                ind2 += countbits(readMask);
                mask = pxgContactReduce(true, true, PXG_PLANE_TRI_MAX_CONTACTS, true, worldPoint,
                    separation, worldNormal, mask, clusterBias);

                hasContact = (mask & (1 << int(threadIndexInWarp))) != 0;
            }

            pxgTrimeshRetainedCount = countbits(pxgBallot(hasContact));

            if (hasContact)
            {
                const uint offset2 = countbits(uint(mask) & ((1u << threadIndexInWarp) - 1u));
                pxgTrimeshContacts[offset2] = worldPoint;
                pxgTrimeshSeparations[offset2] = separation;
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (warpIndex == 0u)
    {
        const uint nbContacts = pxgTrimeshRetainedCount;

        uint contactByteOffset = 0xFFFFFFFFu;
        uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

        if (threadIndexInWarp == 0u)
        {
            if (nbContacts != 0u)
            {
                contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes, 16u * nbContacts);
                forceAndIndiceByteOffset = pxgAtomicAddU32(&patchAndContactCounters->forceAndIndiceBytes, 4u * nbContacts);

                if ((contactByteOffset + 16u) > contactBytesLimit)
                {
                    InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
                    contactByteOffset = 0xFFFFFFFFu;
                }
                else if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
                {
                    InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
                    forceAndIndiceByteOffset = 0xFFFFFFFFu;
                }
            }
        }

        contactByteOffset = pxgShfl(contactByteOffset, 0u);

        PxsContactManagerOutput* output = cmOutputs + workIndex;
        if (contactByteOffset != 0xFFFFFFFFu)
        {
            float4* baseContactStream = (float4*)(contactStream + contactByteOffset);
            if (threadIndexInWarp < nbContacts)
            {
                baseContactStream[threadIndexInWarp] = float4(pxgTrimeshContacts[threadIndexInWarp].x,
                    pxgTrimeshContacts[threadIndexInWarp].y, pxgTrimeshContacts[threadIndexInWarp].z,
                    pxgTrimeshSeparations[threadIndexInWarp]);
            }

            if (threadIndexInWarp == 0u)
            {
                output->contactForces = (float*)(startContactForces + forceAndIndiceByteOffset);
                output->contactPoints = startContactPoints + contactByteOffset;
            }
        }
        else if (threadIndexInWarp == 0u)
        {
            output->contactForces = (float*)0;
            output->contactPoints = (uint8_t*)0;
        }

        if (threadIndexInWarp == 0u)
        {
            const uint patchIndex = pxgRegisterContactPatch(cmOutputs, patchAndContactCounters,
                touchChangeFlags, patchChangeFlags, startContactPatches, patchBytesLimit, workIndex, nbContacts);

            pxgInsertIntoPatchStream(materials, patchStream, heightfieldShape, trimeshShape, patchIndex,
                worldNormal, nbContacts);
        }
    }
}
#endif

#endif
