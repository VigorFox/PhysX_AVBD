// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/sparseGridStandalone.cu
// (10 entry points). The `sparseGridStandalone.cuh` helpers live in
// pxg_sc_runtime.slang with a `pxg` prefix.

#include "pxg_sc_runtime.slang"

#if !PXG_WGSL
void pxgScApplyMask(uint* mask, uint* uniqueSortedHashkey, uint hashkey, uint maxNumSubgrids)
{
    if (hashkey == PXG_EMPTY_SUBGRID)
        return;

    uint sortedIdx = 0u;
    const bool hashFound = pxgTryFindHashkey(uniqueSortedHashkey, 27u * maxNumSubgrids, hashkey, sortedIdx);
    if (hashFound)
    {
        if (mask[sortedIdx] == 1u)
            return;

        mask[sortedIdx] = 1u;

        int i = int(sortedIdx) - 1;
        while (i >= 0 && uniqueSortedHashkey[i] == hashkey)
            mask[i--] = 1u;

        i = int(sortedIdx) + 1;
        while (i < int(27u * maxNumSubgrids) && uniqueSortedHashkey[i] == hashkey)
            mask[i++] = 1u;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridCalcSubgridHashes(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseGridParams sparseGridParams, uint* indices, uint* hashkeyPerParticle, float4* positions,
    uint numParticles, uint* phases, uint validPhaseMask, uint* activeIndices)
{
    uint p = groupThreadId.x + groupId.x * blockDimX;
    if (p >= numParticles)
        return;

    if (activeIndices != 0)
        p = activeIndices[p];

    const PxVec3 subgridDomainSize = pxgGetSubgridDomainSize(sparseGridParams, 0u);

    const PxVec3 pos = pxgLoad3(positions[p]);
    const int3 subgridId = pxgCalcSubgridId(pos, subgridDomainSize);

    const bool isValidPhase = phases == 0 || ((phases[p] & validPhaseMask) != 0u);

    indices[p] = p;
    hashkeyPerParticle[p] = isValidPhase ? pxgCalcSubgridHash(subgridId) : PXG_EMPTY_SUBGRID;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridMarkRequiredNeighbors(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* requiredNeighborMask, uint* uniqueSortedHashkey, PxSparseGridParams sparseGridParams,
    uint neighborhoodSize, float4* particlePositions, uint numParticles, uint* phases, uint validPhaseMask,
    uint* activeIndices)
{
    uint i = groupThreadId.x + groupId.x * blockDimX;
    if (i >= numParticles)
        return;

    if (activeIndices != 0)
        i = activeIndices[i];

    if (phases != 0 && !((phases[i] & validPhaseMask) != 0u))
        return;

    const PxVec3 xp = pxgLoad3(particlePositions[i]);

    const uint haloSize = 0u;
    const PxVec3 subgridDomainSize = pxgGetSubgridDomainSize(sparseGridParams, haloSize);
    const int3 subgridId = pxgCalcSubgridId(xp, subgridDomainSize);
    const float dx = sparseGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const PxVec3 subgridOrigin = pxgVec3(
        float(subgridId.x) * dx * float(int(sparseGridParams.subgridSizeX) - 2 * int(haloSize)),
        float(subgridId.y) * dx * float(int(sparseGridParams.subgridSizeY) - 2 * int(haloSize)),
        float(subgridId.z) * dx * float(int(sparseGridParams.subgridSizeZ) - 2 * int(haloSize)));
    const PxVec3 localXp = xp - subgridOrigin;

    int3 gridBaseCoord;
    gridBaseCoord.x = clamp(int(floor(localXp.x * invDx)), 0,
        int(int(sparseGridParams.subgridSizeX) - 2 * int(haloSize) - 1));
    gridBaseCoord.y = clamp(int(floor(localXp.y * invDx)), 0,
        int(int(sparseGridParams.subgridSizeY) - 2 * int(haloSize) - 1));
    gridBaseCoord.z = clamp(int(floor(localXp.z * invDx)), 0,
        int(int(sparseGridParams.subgridSizeZ) - 2 * int(haloSize) - 1));

    int3 step;
    step.x = gridBaseCoord.x < int(neighborhoodSize)
        ? -1
        : (gridBaseCoord.x >= int(sparseGridParams.subgridSizeX) - 2 * int(haloSize) - int(neighborhoodSize) ? 1 : 0);
    step.y = gridBaseCoord.y < int(neighborhoodSize)
        ? -1
        : (gridBaseCoord.y >= int(sparseGridParams.subgridSizeY) - 2 * int(haloSize) - int(neighborhoodSize) ? 1 : 0);
    step.z = gridBaseCoord.z < int(neighborhoodSize)
        ? -1
        : (gridBaseCoord.z >= int(sparseGridParams.subgridSizeZ) - 2 * int(haloSize) - int(neighborhoodSize) ? 1 : 0);

    uint buffer[8];
    int indexer = 0;

    buffer[indexer++] = pxgCalcSubgridHash(subgridId);

    if (step.x != 0 && step.y != 0 && step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, step.y, step.z);

    if (step.x != 0 && step.y != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, step.y, 0);
    if (step.x != 0 && step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, 0, step.z);
    if (step.y != 0 && step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, 0, step.y, step.z);

    if (step.x != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, 0, 0);
    if (step.y != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, 0, step.y, 0);
    if (step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, 0, 0, step.z);

    for (int j = 0; j < indexer; ++j)
        pxgScApplyMask(requiredNeighborMask, uniqueSortedHashkey, buffer[j], sparseGridParams.maxNumSubgrids);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridSortedArrayToDelta(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* in, uint* mask, uint* out, uint n)
{
    const uint i = groupThreadId.x + groupId.x * blockDimX;
    if (i < n)
    {
        if (i < n - 1u && in[i] != in[i + 1u])
            out[i] = mask != 0 ? mask[i] : 1u;
        else
            out[i] = 0u;
        if (i == n - 1u)
            out[i] = mask != 0 ? mask[i] : 1u;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridGetUniqueValues(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* sortedData, uint* indices, uint* uniqueValues, uint n, uint* subgridNeighborCollector,
    uint uniqueValuesSize)
{
    const uint i = groupThreadId.x + groupId.x * blockDimX;
    if (i < n)
    {
        if (i == n - 1u || indices[i] != indices[i + 1u])
        {
            if (indices[i] < uniqueValuesSize)
            {
                uniqueValues[indices[i]] = sortedData[i];

                if (subgridNeighborCollector != 0)
                {
                    const int4 id = pxgSubgridHashToId(sortedData[i]);
                    int indexer = 27 * int(indices[i]);
                    for (int ii = -1; ii <= 1; ++ii)
                        for (int j = -1; j <= 1; ++j)
                            for (int k = -1; k <= 1; ++k)
                                subgridNeighborCollector[indexer++] =
                                    pxgCalcSubgridHash(int3(id.x + ii, id.y + j, id.z + k));
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridClearDensity(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float* density, float clearValue, uint* numActiveSubgrids, uint subgridSize)
{
    const uint idx = groupId.x * blockDimX + groupThreadId.x;
    if (idx >= (numActiveSubgrids[0]) * subgridSize)
        return;

    density[idx] = clearValue;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridBuildSubgridNeighbors(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* uniqueSortedHashkey, uint* numActiveSubgrids, uint maxNumSubgrids, uint* subgridNeighbors)
{
    const uint si = groupId.x * blockDimX + groupThreadId.x;

    if (si >= maxNumSubgrids)
        return;

    const uint hash = uniqueSortedHashkey[si];

    const int4 sID = pxgSubgridHashToId(hash);

    subgridNeighbors[27 * int(si) + PXG_SUBGRID_CENTER_IDX] = si;

    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x)
            {
                const int3 nID = int3(sID.x + x, sID.y + y, sID.z + z);
                const uint nHash = pxgCalcSubgridHash(nID);

                uint n = PXG_EMPTY_SUBGRID;
                if (pxgIsSubgridInsideRange(nID))
                {
                    uint nSortedIdx = 0u;
                    if (pxgTryFindHashkey(uniqueSortedHashkey, numActiveSubgrids[0], nHash, nSortedIdx))
                        n = nSortedIdx;
                }
                subgridNeighbors[27 * int(si) + pxgSubgridNeighborIndex(x, y, z)] = n;
            }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_MarkSubgridEndIndices(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* sortedParticleToSubgrid, uint numParticles, uint* subgridEndIndices)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(numParticles))
        return;

    if (threadIndex < int(numParticles) - 1)
    {
        if (sortedParticleToSubgrid[threadIndex] != sortedParticleToSubgrid[threadIndex + 1])
            subgridEndIndices[sortedParticleToSubgrid[threadIndex]] = uint(threadIndex + 1);
    }
    else
        subgridEndIndices[sortedParticleToSubgrid[threadIndex]] = numParticles;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_ReuseSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseGridParams sparseGridParams, uint* uniqueHashkeysPerSubgridPreviousUpdate,
    uint* numActiveSubgridsPreviousUpdate, uint* subgridOrderMapPreviousUpdate, uint* uniqueHashkeysPerSubgrid,
    uint* numActiveSubgrids, uint* subgridOrderMap)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(sparseGridParams.maxNumSubgrids))
        return;

    if (threadIndex >= int(numActiveSubgrids[0]))
    {
        subgridOrderMap[threadIndex] = PXG_EMPTY_SUBGRID;
        return;
    }

    const uint hashkey = uniqueHashkeysPerSubgrid[threadIndex];
    uint sortedIdx = 0u;
    const bool hashFound = pxgTryFindHashkey(uniqueHashkeysPerSubgridPreviousUpdate,
        numActiveSubgridsPreviousUpdate[0], hashkey, sortedIdx);
    if (!hashFound)
    {
        subgridOrderMap[threadIndex] = PXG_NEW_SUBGRID;
        return;
    }

    subgridOrderMap[threadIndex] = subgridOrderMapPreviousUpdate[sortedIdx];
    subgridOrderMapPreviousUpdate[sortedIdx] = PXG_REUSED_SUBGRID;
}

void pxgScAddIdToUnusedSubgridStack(uint idToAddToStack, uint* unusedSubgridStackSize, uint* unusedSubgridStack)
{
    uint id;
    InterlockedAdd(*unusedSubgridStackSize, 1u, id);
    unusedSubgridStack[id] = idToAddToStack;
}

uint pxgScGetSubgridIdFromUnusedStack(uint* unusedSubgridStackSize, uint* unusedSubgridStack)
{
    uint id;
    InterlockedAdd(*unusedSubgridStackSize, 0xffffffffu, id);
    return unusedSubgridStack[id - 1u];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_AddReleasedSubgridsToUnusedStack(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* numActiveSubgridsPreviousUpdate, uint* subgridOrderMapPreviousUpdate, uint* unusedSubgridStackSize,
    uint* unusedSubgridStack)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(numActiveSubgridsPreviousUpdate[0]))
        return;

    if (subgridOrderMapPreviousUpdate[threadIndex] != PXG_REUSED_SUBGRID)
        pxgScAddIdToUnusedSubgridStack(subgridOrderMapPreviousUpdate[threadIndex], unusedSubgridStackSize,
            unusedSubgridStack);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_AllocateNewSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* numActiveSubgrids, uint* subgridOrderMap, uint* unusedSubgridStackSize, uint* unusedSubgridStack,
    uint* numActiveSubgridsPreviousUpdate, uint maxNumSubgrids)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(numActiveSubgrids[0]))
        return;

    if (numActiveSubgridsPreviousUpdate[0] == 0u)
    {
        const uint numActiveSubgridsClamped = min(maxNumSubgrids, numActiveSubgrids[0]);

        subgridOrderMap[threadIndex] = unusedSubgridStack[int(maxNumSubgrids) - int(numActiveSubgridsClamped) +
            threadIndex];
        if (threadIndex == 0)
            unusedSubgridStackSize[0] -= numActiveSubgridsClamped;
    }
    else
    {
        if (subgridOrderMap[threadIndex] == PXG_NEW_SUBGRID)
            subgridOrderMap[threadIndex] = pxgScGetSubgridIdFromUnusedStack(unusedSubgridStackSize, unusedSubgridStack);
    }
}
#endif

#if PXG_WGSL
// ===========================================================================
// Arena-address variants. `PxSparseGridParams` is passed by value, so the
// host struct (16 B: uint, float, 4x uint16) is received as one uint4 and
// unpacked; every pointer becomes a 32-bit arena byte offset.
// ===========================================================================

// Local arena variants: pxg_sc_update_transform.slang also defines a
// pxgSearchSortedWgsl, so keep these TU-local names distinct.
uint pxgSgSearchSortedWgsl(uint data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;
    while ((right - left) > 1u)
    {
        const uint pos = (left + right) >> 1;
        const uint element = pxgArenaU(data + pos * 4u);
        if (element <= value)
            left = pos;
        else
            right = pos;
    }
    return left;
}

bool pxgSgTryFindHashkeyWgsl(uint sortedHashkey, uint numSubgrids, uint hashToFind, inout uint result)
{
    result = pxgSgSearchSortedWgsl(sortedHashkey, numSubgrids, hashToFind);
    return pxgArenaU(sortedHashkey + result * 4u) == hashToFind;
}

PxSparseGridParams pxgUnpackSparseGridParamsWgsl(uint4 p)
{
    PxSparseGridParams r;
    r.maxNumSubgrids = p.x;
    r.gridSpacing = asfloat(p.y);
    r.subgridSizeX = uint16_t(p.z & 0xFFFFu);
    r.subgridSizeY = uint16_t(p.z >> 16);
    r.subgridSizeZ = uint16_t(p.w & 0xFFFFu);
    r.haloSize = uint16_t(p.w >> 16);
    return r;
}

void pxgScApplyMaskWgsl(uint mask, uint uniqueSortedHashkey, uint hashkey, uint maxNumSubgrids)
{
    if (hashkey == PXG_EMPTY_SUBGRID)
        return;

    uint sortedIdx = 0u;
    const bool hashFound = pxgSgTryFindHashkeyWgsl(uniqueSortedHashkey, 27u * maxNumSubgrids, hashkey, sortedIdx);
    if (hashFound)
    {
        if (pxgArenaU(mask + sortedIdx * 4u) == 1u)
            return;

        pxgArenaSetU(mask + sortedIdx * 4u, 1u);

        int i = int(sortedIdx) - 1;
        while (i >= 0 && pxgArenaU(uniqueSortedHashkey + uint(i) * 4u) == hashkey)
        {
            pxgArenaSetU(mask + uint(i) * 4u, 1u);
            i--;
        }

        i = int(sortedIdx) + 1;
        while (i < int(27u * maxNumSubgrids) && pxgArenaU(uniqueSortedHashkey + uint(i) * 4u) == hashkey)
        {
            pxgArenaSetU(mask + uint(i) * 4u, 1u);
            i++;
        }
    }
}

void pxgScAddIdToUnusedSubgridStackWgsl(uint idToAddToStack, uint unusedSubgridStackSize, uint unusedSubgridStack)
{
    const uint id = pxgArenaAtomicAddU(unusedSubgridStackSize, 1u);
    pxgArenaSetU(unusedSubgridStack + id * 4u, idToAddToStack);
}

uint pxgScGetSubgridIdFromUnusedStackWgsl(uint unusedSubgridStackSize, uint unusedSubgridStack)
{
    const uint id = pxgArenaAtomicAddU(unusedSubgridStackSize, 0xFFFFFFFFu);
    return pxgArenaU(unusedSubgridStack + (id - 1u) * 4u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridCalcSubgridHashes(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint4 sparseGridParamsPacked, uint indices, uint hashkeyPerParticle, uint positions,
    uint numParticles, uint phases, uint validPhaseMask, uint activeIndices)
{
    const PxSparseGridParams sparseGridParams = pxgUnpackSparseGridParamsWgsl(sparseGridParamsPacked);

    uint p = groupThreadId.x + groupId.x * blockDimX;
    if (p >= numParticles)
        return;

    if (activeIndices != 0u)
        p = pxgArenaU(activeIndices + p * 4u);

    const PxVec3 subgridDomainSize = pxgGetSubgridDomainSize(sparseGridParams, 0u);

    const PxVec3 pos = pxgLoad3(pxgArenaLdFloat4(positions + p * 16u));
    const int3 subgridId = pxgCalcSubgridId(pos, subgridDomainSize);

    const bool isValidPhase = phases == 0u || ((pxgArenaU(phases + p * 4u) & validPhaseMask) != 0u);

    pxgArenaSetU(indices + p * 4u, p);
    pxgArenaSetU(hashkeyPerParticle + p * 4u,
        isValidPhase ? pxgCalcSubgridHash(subgridId) : PXG_EMPTY_SUBGRID);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridMarkRequiredNeighbors(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint4 sparseGridParamsPacked, uint requiredNeighborMask, uint uniqueSortedHashkey, uint neighborhoodSize,
    uint particlePositions, uint numParticles, uint phases, uint validPhaseMask, uint activeIndices)
{
    const PxSparseGridParams sparseGridParams = pxgUnpackSparseGridParamsWgsl(sparseGridParamsPacked);

    uint i = groupThreadId.x + groupId.x * blockDimX;
    if (i >= numParticles)
        return;

    if (activeIndices != 0u)
        i = pxgArenaU(activeIndices + i * 4u);

    if (phases != 0u && !((pxgArenaU(phases + i * 4u) & validPhaseMask) != 0u))
        return;

    const PxVec3 xp = pxgLoad3(pxgArenaLdFloat4(particlePositions + i * 16u));

    const uint haloSize = 0u;
    const PxVec3 subgridDomainSize = pxgGetSubgridDomainSize(sparseGridParams, haloSize);
    const int3 subgridId = pxgCalcSubgridId(xp, subgridDomainSize);
    const float dx = sparseGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const PxVec3 subgridOrigin = pxgVec3(
        float(subgridId.x) * dx * float(int(sparseGridParams.subgridSizeX) - 2 * int(haloSize)),
        float(subgridId.y) * dx * float(int(sparseGridParams.subgridSizeY) - 2 * int(haloSize)),
        float(subgridId.z) * dx * float(int(sparseGridParams.subgridSizeZ) - 2 * int(haloSize)));
    const PxVec3 localXp = xp - subgridOrigin;

    int3 gridBaseCoord;
    gridBaseCoord.x = clamp(int(floor(localXp.x * invDx)), 0,
        int(int(sparseGridParams.subgridSizeX) - 2 * int(haloSize) - 1));
    gridBaseCoord.y = clamp(int(floor(localXp.y * invDx)), 0,
        int(int(sparseGridParams.subgridSizeY) - 2 * int(haloSize) - 1));
    gridBaseCoord.z = clamp(int(floor(localXp.z * invDx)), 0,
        int(int(sparseGridParams.subgridSizeZ) - 2 * int(haloSize) - 1));

    int3 step;
    step.x = gridBaseCoord.x < int(neighborhoodSize)
        ? -1
        : (gridBaseCoord.x >= int(sparseGridParams.subgridSizeX) - 2 * int(haloSize) - int(neighborhoodSize) ? 1 : 0);
    step.y = gridBaseCoord.y < int(neighborhoodSize)
        ? -1
        : (gridBaseCoord.y >= int(sparseGridParams.subgridSizeY) - 2 * int(haloSize) - int(neighborhoodSize) ? 1 : 0);
    step.z = gridBaseCoord.z < int(neighborhoodSize)
        ? -1
        : (gridBaseCoord.z >= int(sparseGridParams.subgridSizeZ) - 2 * int(haloSize) - int(neighborhoodSize) ? 1 : 0);

    uint buffer[8];
    int indexer = 0;

    buffer[indexer++] = pxgCalcSubgridHash(subgridId);

    if (step.x != 0 && step.y != 0 && step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, step.y, step.z);

    if (step.x != 0 && step.y != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, step.y, 0);
    if (step.x != 0 && step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, 0, step.z);
    if (step.y != 0 && step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, 0, step.y, step.z);

    if (step.x != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, step.x, 0, 0);
    if (step.y != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, 0, step.y, 0);
    if (step.z != 0) buffer[indexer++] = pxgSubgridHashOffset(subgridId, 0, 0, step.z);

    for (int j = 0; j < indexer; ++j)
        pxgScApplyMaskWgsl(requiredNeighborMask, uniqueSortedHashkey, buffer[j], sparseGridParams.maxNumSubgrids);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridSortedArrayToDelta(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint inData, uint mask, uint outData, uint n)
{
    const uint i = groupThreadId.x + groupId.x * blockDimX;
    if (i < n)
    {
        if (i < n - 1u && pxgArenaU(inData + i * 4u) != pxgArenaU(inData + (i + 1u) * 4u))
            pxgArenaSetU(outData + i * 4u, mask != 0u ? pxgArenaU(mask + i * 4u) : 1u);
        else
            pxgArenaSetU(outData + i * 4u, 0u);
        if (i == n - 1u)
            pxgArenaSetU(outData + i * 4u, mask != 0u ? pxgArenaU(mask + i * 4u) : 1u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridGetUniqueValues(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint sortedData, uint indices, uint uniqueValues, uint n, uint subgridNeighborCollector,
    uint uniqueValuesSize)
{
    const uint i = groupThreadId.x + groupId.x * blockDimX;
    if (i < n)
    {
        if (i == n - 1u || pxgArenaU(indices + i * 4u) != pxgArenaU(indices + (i + 1u) * 4u))
        {
            const uint uniqueIdx = pxgArenaU(indices + i * 4u);
            if (uniqueIdx < uniqueValuesSize)
            {
                const uint sortedValue = pxgArenaU(sortedData + i * 4u);
                pxgArenaSetU(uniqueValues + uniqueIdx * 4u, sortedValue);

                if (subgridNeighborCollector != 0u)
                {
                    const int4 id = pxgSubgridHashToId(sortedValue);
                    int indexer = 27 * int(uniqueIdx);
                    for (int ii = -1; ii <= 1; ++ii)
                        for (int j = -1; j <= 1; ++j)
                            for (int k = -1; k <= 1; ++k)
                            {
                                pxgArenaSetU(subgridNeighborCollector + uint(indexer) * 4u,
                                    pxgCalcSubgridHash(int3(id.x + ii, id.y + j, id.z + k)));
                                indexer++;
                            }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridClearDensity(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint density, float clearValue, uint numActiveSubgrids, uint subgridSize)
{
    const uint idx = groupId.x * blockDimX + groupThreadId.x;
    if (idx >= (pxgArenaU(numActiveSubgrids)) * subgridSize)
        return;

    pxgArenaSetF(density + idx * 4u, clearValue);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_SparseGridBuildSubgridNeighbors(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint uniqueSortedHashkey, uint numActiveSubgrids, uint maxNumSubgrids, uint subgridNeighbors)
{
    const uint si = groupId.x * blockDimX + groupThreadId.x;

    if (si >= maxNumSubgrids)
        return;

    const uint hash = pxgArenaU(uniqueSortedHashkey + si * 4u);

    const int4 sID = pxgSubgridHashToId(hash);

    pxgArenaSetU(subgridNeighbors + uint(27 * int(si) + PXG_SUBGRID_CENTER_IDX) * 4u, si);

    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x)
            {
                const int3 nID = int3(sID.x + x, sID.y + y, sID.z + z);
                const uint nHash = pxgCalcSubgridHash(nID);

                uint n = PXG_EMPTY_SUBGRID;
                if (pxgIsSubgridInsideRange(nID))
                {
                    uint nSortedIdx = 0u;
                    if (pxgSgTryFindHashkeyWgsl(uniqueSortedHashkey, pxgArenaU(numActiveSubgrids), nHash, nSortedIdx))
                        n = nSortedIdx;
                }
                pxgArenaSetU(subgridNeighbors + uint(27 * int(si) + pxgSubgridNeighborIndex(x, y, z)) * 4u, n);
            }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_MarkSubgridEndIndices(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint sortedParticleToSubgrid, uint numParticles, uint subgridEndIndices)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(numParticles))
        return;

    if (threadIndex < int(numParticles) - 1)
    {
        const uint cur = pxgArenaU(sortedParticleToSubgrid + uint(threadIndex) * 4u);
        if (cur != pxgArenaU(sortedParticleToSubgrid + uint(threadIndex + 1) * 4u))
            pxgArenaSetU(subgridEndIndices + cur * 4u, uint(threadIndex + 1));
    }
    else
        pxgArenaSetU(subgridEndIndices +
            pxgArenaU(sortedParticleToSubgrid + uint(threadIndex) * 4u) * 4u, numParticles);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_ReuseSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint4 sparseGridParamsPacked, uint uniqueHashkeysPerSubgridPreviousUpdate,
    uint numActiveSubgridsPreviousUpdate, uint subgridOrderMapPreviousUpdate, uint uniqueHashkeysPerSubgrid,
    uint numActiveSubgrids, uint subgridOrderMap)
{
    const PxSparseGridParams sparseGridParams = pxgUnpackSparseGridParamsWgsl(sparseGridParamsPacked);

    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(sparseGridParams.maxNumSubgrids))
        return;

    if (threadIndex >= int(pxgArenaU(numActiveSubgrids)))
    {
        pxgArenaSetU(subgridOrderMap + uint(threadIndex) * 4u, PXG_EMPTY_SUBGRID);
        return;
    }

    const uint hashkey = pxgArenaU(uniqueHashkeysPerSubgrid + uint(threadIndex) * 4u);
    uint sortedIdx = 0u;
    const bool hashFound = pxgSgTryFindHashkeyWgsl(uniqueHashkeysPerSubgridPreviousUpdate,
        pxgArenaU(numActiveSubgridsPreviousUpdate), hashkey, sortedIdx);
    if (!hashFound)
    {
        pxgArenaSetU(subgridOrderMap + uint(threadIndex) * 4u, PXG_NEW_SUBGRID);
        return;
    }

    pxgArenaSetU(subgridOrderMap + uint(threadIndex) * 4u,
        pxgArenaU(subgridOrderMapPreviousUpdate + sortedIdx * 4u));
    pxgArenaSetU(subgridOrderMapPreviousUpdate + sortedIdx * 4u, PXG_REUSED_SUBGRID);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_AddReleasedSubgridsToUnusedStack(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint numActiveSubgridsPreviousUpdate, uint subgridOrderMapPreviousUpdate, uint unusedSubgridStackSize,
    uint unusedSubgridStack)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(pxgArenaU(numActiveSubgridsPreviousUpdate)))
        return;

    const uint v = pxgArenaU(subgridOrderMapPreviousUpdate + uint(threadIndex) * 4u);
    if (v != PXG_REUSED_SUBGRID)
        pxgScAddIdToUnusedSubgridStackWgsl(v, unusedSubgridStackSize, unusedSubgridStack);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sg_AllocateNewSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint numActiveSubgrids, uint subgridOrderMap, uint unusedSubgridStackSize, uint unusedSubgridStack,
    uint numActiveSubgridsPreviousUpdate, uint maxNumSubgrids)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= int(pxgArenaU(numActiveSubgrids)))
        return;

    if (pxgArenaU(numActiveSubgridsPreviousUpdate) == 0u)
    {
        const uint numActiveSubgridsClamped = min(maxNumSubgrids, pxgArenaU(numActiveSubgrids));

        const uint mapIdx = uint(int(maxNumSubgrids) - int(numActiveSubgridsClamped) + threadIndex);
        pxgArenaSetU(subgridOrderMap + uint(threadIndex) * 4u, pxgArenaU(unusedSubgridStack + mapIdx * 4u));
        if (threadIndex == 0)
            pxgArenaSetU(unusedSubgridStackSize,
                pxgArenaU(unusedSubgridStackSize) - numActiveSubgridsClamped);
    }
    else
    {
        if (pxgArenaU(subgridOrderMap + uint(threadIndex) * 4u) == PXG_NEW_SUBGRID)
            pxgArenaSetU(subgridOrderMap + uint(threadIndex) * 4u,
                pxgScGetSubgridIdFromUnusedStackWgsl(unusedSubgridStackSize, unusedSubgridStack));
    }
}
#endif
