// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/convexMeshCorrelate.cu (1 kernel).
//
// The reference keeps its per-warp scratch in `__shared__`; Slang
// `groupshared` arrays are file scope, so every buffer is declared once.

#ifndef PXG_NP_CORRELATE_SLANG_H
#define PXG_NP_CORRELATE_SLANG_H

#include "pxg_np_device.slang"
#include "pxg_np_convexmesh.slang"

static const uint PXG_CORRELATE_WARPS_PER_BLOCK = 2u;

groupshared uint pxgCorrelateTriRunSums[PXG_CORRELATE_WARPS_PER_BLOCK][PXG_WARP_SIZE];
groupshared uint pxgCorrelateStartIndices[PXG_CORRELATE_WARPS_PER_BLOCK][PXG_WARP_SIZE];
groupshared uint pxgCorrelateTriIndices[PXG_CORRELATE_WARPS_PER_BLOCK][PXG_WARP_SIZE];
groupshared PxgConvexMeshPair pxgCorrelatePair[PXG_CORRELATE_WARPS_PER_BLOCK];


// Compacts the depthBuffer + nicBuffer to only the triangles that actually have
// contacts.
int pxgPurgeEmptyTriangles(uint syncMask, float* depthBuffer, PxgConvexTriNormalAndIndex* nicBuffer,
    int count, uint* tempCounts)
{
    const int tI = int(WaveGetLaneIndex());

    uint nbTriangles = 0u;

    int loaded = 0;
    for (; loaded < count; loaded += 32)
    {
        const int nbToLoad = min(count - loaded, 32);

        const float d = tI < nbToLoad ? depthBuffer[loaded + tI] : PXG_MAX_REAL;
        const uint nbContacts = nbToLoad != 0 ? pxgCtniGetNbContacts(uint(nicBuffer[loaded + tI].index)) : 0u;
        const int valid = (d != PXG_MAX_REAL && nbContacts > 0u) ? 1 : 0;
        const uint validBits = pxgBallot(valid != 0);
        const int dest = int(countbits(validBits & ((1u << uint(tI)) - 1u))) + int(nbTriangles);

        if (valid != 0)
        {
            depthBuffer[dest] = d;
            tempCounts[dest] = (uint(loaded + tI) << 4) | nbContacts;
            nicBuffer[dest] = nicBuffer[loaded + tI];
        }

        nbTriangles += countbits(validBits);
    }

    return int(nbTriangles);
}

void pxgCorrelate(
    PxgConvexMeshPair* meshPairBuffer,
    PxgConvexTriNormalAndIndex** nicBufferPtr,
    PxgConvexTriContacts** contactBufferPtr,
    float** depthBufferPtr,
    uint* tempCounts,
    uint warpIndex,
    PxgPersistentContactMultiManifold* outBuffer,
    PxsContactManagerOutput* cmOutputs,
    uint numPairs,
    float clusterBias,
    PxgConvexTriContact* tempConvexTriContacts,
    uint* pTempContactIndex,
    int pairIndex)
{
    const int tI = int(WaveGetLaneIndex());
    if (tI == 0)
        pxgCorrelatePair[warpIndex] = meshPairBuffer[pairIndex];

    AllMemoryBarrierWithWaveSync();

    const PxgConvexMeshPair pair = pxgCorrelatePair[warpIndex];
    const int start = pair.startIndex;
    const int count = pair.count;

    if (count == int(PXG_CONVEX_TRIMESH_CACHED))
        return;

    PxgConvexTriNormalAndIndex* nicBuffer = *nicBufferPtr;
    PxgConvexTriContacts* contactBuffer = *contactBufferPtr;
    float* depthBuffer = *depthBufferPtr;

    const uint nbTriangles = uint(pxgPurgeEmptyTriangles(PXG_FULL_MASK, depthBuffer + start,
        nicBuffer + start, count, tempCounts + start));

    AllMemoryBarrierWithWaveSync();

    if (nbTriangles == 0u)
    {
        outBuffer[pair.cmIndex].mNbManifolds = 0u;
        return;
    }

    uint nbPatches = 0u;
    uint numContactsTotal = 0u;
    uint remainingTriangles = nbTriangles;

    for (; nbPatches < PXG_MULTIMANIFOLD_MAX_SUBMANIFOLDS && remainingTriangles != 0u; nbPatches++)
    {
        int bestIndex = 0;
        float bestDepth = PXG_MAX_REAL;
        for (uint i = uint(tI); i < nbTriangles; i += 32u)
        {
            if (tempCounts[start + i] != 0u)
            {
                const float d = depthBuffer[start + i];
                if (d < bestDepth)
                {
                    bestDepth = d;
                    bestIndex = int(start + i);
                }
            }
        }

        float bestDepthOut;
        const int i0 = pxgMaxIndex(bestDepth, PXG_FULL_MASK, bestDepthOut);

        bestIndex = int(pxgShfl(uint(bestIndex), uint(i0)));

        const PxgVec3 bestNormal = nicBuffer[bestIndex].normal;

        uint currentContactMask = 0u;

        PxgVec3 pA = pxgVec3(0.f, 0.f, 0.f);
        float separation = 0.f;
        uint contactTriangleIndex = 0u;
        bool hasContact = false;

        for (uint i = 0; i < nbTriangles; i += 32u)
        {
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
            uint triIndex = 0u;
            uint nbContacts = 0u;
            uint startIndex = 0u;

            if ((i + uint(tI)) < nbTriangles)
            {
                const uint index = tempCounts[start + i + uint(tI)];
                nbContacts = index & 7u;
                startIndex = index >> 4;
                if (nbContacts != 0u)
                {
                    const PxgConvexTriNormalAndIndex nic = nicBuffer[start + i + uint(tI)];
                    normal = nic.normal;
                    triIndex = pxgCtniGetTriangleIndex(uint(nic.index));
                }
            }

            const bool accept = pxgDot(normal, bestNormal) > PXG_PATCH_ACCEPTANCE_EPS;

            if (!accept)
                nbContacts = 0u;

            const uint acceptMask = pxgBallot(accept);

            remainingTriangles -= countbits(acceptMask);

            const uint summedContacts = pxgWarpScanAdd(nbContacts);

            pxgCorrelateTriRunSums[warpIndex][tI] = summedContacts - nbContacts;
            pxgCorrelateStartIndices[warpIndex][tI] = startIndex;
            pxgCorrelateTriIndices[warpIndex][tI] = triIndex;

            const uint totalContacts = pxgWgUniform(pxgShfl(summedContacts, 31u));
            AllMemoryBarrierWithWaveSync();

            for (uint c = 0; c < totalContacts;)
            {
                const uint readMask = ~currentContactMask;
                const bool needsContact = (readMask & (1u << uint(tI))) != 0u;
                const uint readIndex = c + countbits(readMask & ((1u << uint(tI)) - 1u));

                if (needsContact && readIndex < totalContacts)
                {
                    uint lo = 0u;
                    uint hi = 32u;
                    while (hi > lo)
                    {
                        const uint mid = lo + (hi - lo) / 2u;
                        if (readIndex >= pxgCorrelateTriRunSums[warpIndex][mid])
                            lo = mid + 1u;
                        else
                            hi = mid;
                    }
                    const uint idx = lo - 1u;

                    const uint offset = readIndex - pxgCorrelateTriRunSums[warpIndex][idx];

                    const uint startIdx = pxgCorrelateStartIndices[warpIndex][idx] + uint(start);

                    const uint contactStartIdx = contactBuffer[startIdx].index;

                    const float4 v = tempConvexTriContacts[contactStartIdx + offset].contact_sepW;

                    pA = pxgVec3(v.x, v.y, v.z);
                    separation = v.w;
                    contactTriangleIndex = pxgCorrelateTriIndices[warpIndex][idx];
                    hasContact = true;
                }

                currentContactMask = pxgBallot(hasContact);

                c += countbits(readMask);
                const uint nbContacts2 = countbits(currentContactMask);

                if (nbContacts2 > PXG_SUBMANIFOLD_MAX_CONTACTS)
                {
                    currentContactMask = uint(pxgContactReduce(true, false,
                        PXG_SUBMANIFOLD_MAX_CONTACTS, false, pA, separation, bestNormal,
                        int(currentContactMask), clusterBias));
                }
                hasContact = (currentContactMask & (1u << uint(tI))) != 0u;
            }

            AllMemoryBarrierWithWaveSync();

            if (accept)
                tempCounts[start + i + uint(tI)] = 0u;
        }

        AllMemoryBarrierWithWaveSync();
        const uint nbContacts = countbits(currentContactMask);

        PxgManifoldContact* cp = &outBuffer[pair.cmIndex].mContacts[nbPatches][
            countbits(currentContactMask & ((1u << uint(tI)) - 1u))];

        if (tI == 0)
            outBuffer[pair.cmIndex].mNbContacts[nbPatches] = nbContacts;

        numContactsTotal += nbContacts;
        if ((currentContactMask & (1u << uint(tI))) != 0u)
        {
            const PxgVec3 nor = pxgQuatRotate(pair.aToB.q, bestNormal);

            cp->normal = -nor;
            cp->pointA = pA;

            const PxgVec3 pointB = pxgTransformPoint(pair.aToB, pA) + nor * separation;

            cp->pointB = pointB;
            cp->penetration = separation;
            cp->triIndex = contactTriangleIndex;
        }
    }

    if (nbPatches > 0u)
    {
        PxgAlignedTransform aToB_aligned;
        aToB_aligned.q.q = float4(pair.aToB.q.x, pair.aToB.q.y, pair.aToB.q.z, pair.aToB.q.w);
        aToB_aligned.p = float4(pair.aToB.p.x, pair.aToB.p.y, pair.aToB.p.z, 0.f);

        pxgAlignedTransformWriteWarp(&outBuffer[pair.cmIndex].mRelativeTransform, aToB_aligned);
    }

    outBuffer[pair.cmIndex].mNbManifolds = nbPatches;
}

#if PXG_WGSL
int pxgPurgeEmptyTrianglesWgsl(uint depthBuffer, uint nicBuffer, int count, uint tempCounts, uint tI)
{
    uint nbTriangles = 0u;

    for (int loaded = 0; loaded < count; loaded += 32)
    {
        const int nbToLoad = min(count - loaded, 32);

        const float d = int(tI) < nbToLoad ? pxgArenaF(depthBuffer + uint(loaded + int(tI)) * 4u) : PXG_MAX_REAL;
        PxgConvexTriNormalAndIndex nic;
        nic.normal = pxgVec3(0.f, 0.f, 0.f);
        nic.index = 0;
        uint nbContacts = 0u;
        if (int(tI) < nbToLoad)
        {
            nic = pxgArenaLdConvexTriNormalAndIndex(nicBuffer + uint(loaded + int(tI)) * 16u);
            nbContacts = pxgCtniGetNbContacts(uint(nic.index));
        }

        const bool isValid = (d != PXG_MAX_REAL && nbContacts > 0u);
        const uint validBits = pxgBallot(isValid);
        const uint dest = countbits(validBits & ((1u << tI) - 1u)) + nbTriangles;

        if (isValid)
        {
            pxgArenaSetF(depthBuffer + dest * 4u, d);
            pxgArenaSetU(tempCounts + dest * 4u, (uint(loaded + int(tI)) << 4) | nbContacts);
            pxgArenaStConvexTriNormalAndIndex(nicBuffer + dest * 16u, nic);
        }

        nbTriangles += countbits(validBits);
    }

    return int(nbTriangles);
}

void pxgCorrelateWgsl(
    uint meshPairBuffer,
    uint nicBufferPtr,
    uint contactBufferPtr,
    uint depthBufferPtr,
    uint tempCounts,
    uint outBuffer,
    float clusterBias,
    uint tempConvexTriContacts,
    int pairIndex,
    uint tI)
{
    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(meshPairBuffer + uint(pairIndex) * 56u);
    const int start = pair.startIndex;
    const int count = pair.count;

    if (pxgWgUniformB(count == int(PXG_CONVEX_TRIMESH_CACHED)))
        return;

    const uint nicBuffer = pxgArenaU(nicBufferPtr);
    const uint contactBuffer = pxgArenaU(contactBufferPtr);
    const uint depthBuffer = pxgArenaU(depthBufferPtr);
    const uint manifoldAddr = outBuffer + uint(pair.cmIndex) * 1216u;

    const uint nbTriangles = pxgWgUniform(uint(pxgPurgeEmptyTrianglesWgsl(
        depthBuffer + uint(start) * 4u,
        nicBuffer + uint(start) * 16u,
        count,
        tempCounts + uint(start) * 4u,
        tI)));

    GroupMemoryBarrierWithGroupSync();

    if (nbTriangles == 0u)
    {
        if (tI == 0u)
            pxgArenaSetU(manifoldAddr + 1200u, 0u);
        return;
    }

    uint nbPatches = 0u;
    uint remainingTriangles = nbTriangles;
    uint remUniform = remainingTriangles;

    for (; nbPatches < PXG_MULTIMANIFOLD_MAX_SUBMANIFOLDS && remUniform != 0u; nbPatches++)
    {
        int bestIndex = 0;
        float bestDepth = PXG_MAX_REAL;
        for (uint i = tI; i < nbTriangles; i += 32u)
        {
            if (pxgArenaU(tempCounts + (uint(start) + i) * 4u) != 0u)
            {
                const float d = pxgArenaF(depthBuffer + (uint(start) + i) * 4u);
                if (d < bestDepth)
                {
                    bestDepth = d;
                    bestIndex = start + int(i);
                }
            }
        }

        float bestDepthOut;
        const int i0 = pxgMaxIndex(bestDepth, PXG_FULL_MASK, bestDepthOut);
        bestIndex = int(pxgShfl(uint(bestIndex), uint(i0)));

        const PxgConvexTriNormalAndIndex bestNic =
            pxgArenaLdConvexTriNormalAndIndex(nicBuffer + uint(bestIndex) * 16u);
        const PxgVec3 bestNormal = bestNic.normal;

        uint currentContactMask = 0u;
        PxgVec3 pA = pxgVec3(0.f, 0.f, 0.f);
        float separation = 0.f;
        uint contactTriangleIndex = 0u;
        bool hasContact = false;

        for (uint i = 0u; i < nbTriangles; i += 32u)
        {
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
            uint triIndex = 0u;
            uint nbContacts = 0u;
            uint startIndex = 0u;

            if ((i + tI) < nbTriangles)
            {
                const uint index = pxgArenaU(tempCounts + (uint(start) + i + tI) * 4u);
                nbContacts = index & 7u;
                startIndex = index >> 4;
                if (nbContacts != 0u)
                {
                    const PxgConvexTriNormalAndIndex nic =
                        pxgArenaLdConvexTriNormalAndIndex(nicBuffer + (uint(start) + i + tI) * 16u);
                    normal = nic.normal;
                    triIndex = pxgCtniGetTriangleIndex(uint(nic.index));
                }
            }

            const bool accept = pxgDot(normal, bestNormal) > PXG_PATCH_ACCEPTANCE_EPS;
            if (!accept)
                nbContacts = 0u;

            const uint acceptMask = pxgBallot(accept);
            remainingTriangles -= countbits(acceptMask);

            const uint summedContacts = pxgWarpScanAddWgsl(nbContacts);
            pxgCorrelateTriRunSums[0][tI] = summedContacts - nbContacts;
            pxgCorrelateStartIndices[0][tI] = startIndex;
            pxgCorrelateTriIndices[0][tI] = triIndex;

            const uint totalContacts = pxgWgUniform(pxgShfl(summedContacts, 31u));
            GroupMemoryBarrierWithGroupSync();

            for (uint c = 0u; c < totalContacts;)
            {
                const uint readMask = ~currentContactMask;
                const bool needsContact = (readMask & (1u << tI)) != 0u;
                const uint readIndex = c + countbits(readMask & ((1u << tI) - 1u));

                if (needsContact && readIndex < totalContacts)
                {
                    uint lo = 0u;
                    uint hi = 32u;
                    while (hi > lo)
                    {
                        const uint mid = lo + (hi - lo) / 2u;
                        if (readIndex >= pxgCorrelateTriRunSums[0][mid])
                            lo = mid + 1u;
                        else
                            hi = mid;
                    }
                    const uint idx = lo - 1u;
                    const uint offset = readIndex - pxgCorrelateTriRunSums[0][idx];
                    const uint startIdx = pxgCorrelateStartIndices[0][idx] + uint(start);
                    const uint contactStartIdx = pxgArenaU(contactBuffer + startIdx * 4u);
                    const float4 v = pxgArenaLdFloat4(tempConvexTriContacts + (contactStartIdx + offset) * 16u);

                    pA = pxgVec3(v.x, v.y, v.z);
                    separation = v.w;
                    contactTriangleIndex = pxgCorrelateTriIndices[0][idx];
                    hasContact = true;
                }

                currentContactMask = pxgBallot(hasContact);
                c += countbits(readMask);
                const uint nbContacts2 = countbits(currentContactMask);

                if (nbContacts2 > PXG_SUBMANIFOLD_MAX_CONTACTS)
                {
                    currentContactMask = uint(pxgContactReduce(true, false,
                        PXG_SUBMANIFOLD_MAX_CONTACTS, false, pA, separation, bestNormal,
                        int(currentContactMask), clusterBias));
                }
                hasContact = (currentContactMask & (1u << tI)) != 0u;
            }

            GroupMemoryBarrierWithGroupSync();

            if (accept && (i + tI) < nbTriangles)
                pxgArenaSetU(tempCounts + (uint(start) + i + tI) * 4u, 0u);
        }

        GroupMemoryBarrierWithGroupSync();
        remUniform = pxgWgUniform(remainingTriangles);
        const uint nbContacts = countbits(currentContactMask);

        if (tI == 0u)
            pxgArenaSetU(manifoldAddr + 1152u + nbPatches * 4u, nbContacts);

        if ((currentContactMask & (1u << tI)) != 0u)
        {
            const uint contactSlot = countbits(currentContactMask & ((1u << tI) - 1u));
            const uint cpAddr = manifoldAddr + (nbPatches * 6u + contactSlot) * 48u;
            const PxgVec3 nor = pxgQuatRotate(pair.aToB.q, bestNormal);

            pxgArenaStVec3(cpAddr + 24u, -nor);
            pxgArenaStVec3(cpAddr + 0u, pA);
            const PxgVec3 pointB = pxgTransformPoint(pair.aToB, pA) + nor * separation;
            pxgArenaStVec3(cpAddr + 12u, pointB);
            pxgArenaSetF(cpAddr + 36u, separation);
            pxgArenaSetU(cpAddr + 40u, contactTriangleIndex);
        }
    }

    if (tI == 0u)
    {
        if (nbPatches > 0u)
        {
            pxgArenaStFloat4(manifoldAddr + 1168u,
                float4(pair.aToB.q.x, pair.aToB.q.y, pair.aToB.q.z, pair.aToB.q.w));
            pxgArenaStFloat4(manifoldAddr + 1184u,
                float4(pair.aToB.p.x, pair.aToB.p.y, pair.aToB.p.z, 0.f));
        }
        pxgArenaSetU(manifoldAddr + 1200u, nbPatches);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void convexTrimeshCorrelate(
    uint pairs,
    uint depthsPtr,
    uint normalAndIndexPtr,
    uint contactsPtr,
    uint output,
    uint cmOutputs,
    uint tempCountAndOffsetBuffer,
    uint numPairs,
    float clusterBias,
    uint tempConvexTriContacts,
    uint pTempContactIndex,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint tI = groupThreadId.x & 31u;
    for (uint warpIndex = 0u; warpIndex < PXG_CORRELATE_WARPS_PER_BLOCK; ++warpIndex)
    {
        const int pairIndex = int(warpIndex + PXG_CORRELATE_WARPS_PER_BLOCK * groupId.x);
        if (pairIndex >= int(numPairs))
            continue;

        pxgCorrelateWgsl(
            pairs,
            normalAndIndexPtr,
            contactsPtr,
            depthsPtr,
            tempCountAndOffsetBuffer,
            output,
            clusterBias,
            tempConvexTriContacts,
            pairIndex,
            tI);
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void convexTrimeshCorrelate(
    PxgConvexMeshPair* pairs,
    float** depthsPtr,
    PxgConvexTriNormalAndIndex** normalAndIndexPtr,
    PxgConvexTriContacts** contactsPtr,
    PxgPersistentContactMultiManifold* output,
    PxsContactManagerOutput* cmOutputs,
    uint* tempCountAndOffsetBuffer,
    uint numPairs,
    float clusterBias,
    PxgConvexTriContact* tempConvexTriContacts,
    uint* pTempContactIndex,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIndex = groupThreadId.y;
    const int pairIndex = int(groupThreadId.y + PXG_CORRELATE_WARPS_PER_BLOCK * groupId.x);

    if (pairIndex >= int(numPairs))
        return;

    pxgCorrelate(
        pairs,
        normalAndIndexPtr,
        contactsPtr,
        depthsPtr,
        tempCountAndOffsetBuffer,
        warpIndex,
        output,
        cmOutputs,
        numPairs,
        clusterBias,
        tempConvexTriContacts,
        pTempContactIndex,
        pairIndex);
}
#endif

#endif
