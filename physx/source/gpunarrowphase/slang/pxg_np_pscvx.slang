// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/cudaParticleSystem.cu's two remaining
// kernels:
//   ps_convexCollisionLaunch
//   ps_convexDiffuseCollisionLaunch
//
// They drive `squawk::gjk` / `squawk::epa` through
// `ParticleConvexCollideScratch`, so the device layers they sit on are
// included read-only: `gjk.cuh` / `epa.cuh` (`pxg_np_gjk.slang`) and the
// grid helpers (`pxg_np_particle.slang`).
//
// Portability notes:
//   * `__syncwarp()` is an execution barrier, not a fence. The per-warp
//     scratch handoff (contact-volume vertex, then the cached simplex) uses
//     `pxgWaveBarrier()`, which emits `__syncwarp()` for CUDA
//     and `OpControlBarrier` with Subgroup scope for SPIR-V.
//   * `PxgParticleSystem` is re-declared locally as
//     `PxgPsCvxParticleSystem` so this translation unit can be merged by
//     inclusion or linked side by side with `pxg_np_particle.slang`.
//   * The reference copies the particle system into `__shared__` with
//     `warpCopy` and reads it back after `__syncwarp()`. Every lane reads the
//     same bytes, so the port keeps the copy in registers (a plain struct
//     assignment), the same way `pxgPartCellDataUpdate` does.
//   * `contacts[index]` is written through a pointer, not a local copy: four
//     lanes store one `normal_pen` component each, so a by-value copy would
//     race on `particleId` / `rigidId`.

#ifndef PXG_NP_PSCVX_SLANG_H
#define PXG_NP_PSCVX_SLANG_H

#include "pxg_np_convextri.slang"
#include "pxg_np_particle.slang"

// PxgParticleSystemKernelBlockDim::PS_COLLISION / WARP_SIZE.
static const uint PXG_PS_CVX_WARPS_PER_BLOCK = 8u;
static const uint PXG_PS_CVX_BLOCK = 256u;
static const uint PXG_PS_CVX_EMPTY_CELL = 0xffffffffu;
static const uint PXG_PS_CVX_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD = 1u << 3;

groupshared PxgEpaScratch pxgPsCvxEpaScratch[PXG_PS_CVX_WARPS_PER_BLOCK];

// ---------------------------------------------------------------------------
// PxgParticleSystem mirror (PxgParticleSystem.h + PxParticleGpu.h).

struct PxgPsCvxGpuParticleData
{
    float mGridCellWidth;
    uint mGridSizeX;
    uint mGridSizeY;
    uint mGridSizeZ;

    float mParticleContactDistance;
    float mParticleContactDistanceInv;
    float mParticleContactDistanceSq;

    uint mNumParticles;
    uint mMaxParticles;
    uint mMaxNeighborhood;
    uint mMaxDiffuseParticles;
    uint mNumParticleBuffers;
};

struct PxgPsCvxParticleSystem
{
    // PxGpuParticleSystem base.
    float4* mUnsortedPositions_InvMass;
    float4* mUnsortedVelocities;
    uint* mUnsortedPhaseArray;
    float4* mSortedPositions_InvMass;
    float4* mSortedVelocities;
    uint* mSortedPhaseArray;
    uint* mUnsortedToSortedMapping;
    uint* mSortedToUnsortedMapping;
    uint* mParticleSelfCollisionCount;
    uint* mCollisionIndex;
    uint64_t mParticleMaterials;
    PxgPsCvxGpuParticleData mCommonData;

    // PxgParticleSystem.
    float4* mOriginPos_InvMass;
    uint* mGridParticleHash;

    float4* mAccumDeltaP;
    float4* mSortedDeltaP;
    uint* mCellStart;
    uint* mCellEnd;
    PxgParticleCollisionHeader* mCollisionHeaders;

    float2* mDensityCollisionImpulses;
    PxgParticleContactInfo* mOneWayContactInfos;
    float2* mOneWayForces;
    PxgNodeIndex* mOneWayNodeIndex;
    float4* mOneWaySurfaceVelocity;
    uint* mOneWayContactCount;

    float4* mRestArray;

    PxgParticleSystemData mData;

    float* mDensity;
    float* mStaticDensity;
    float4* mSurfaceNormal;
    float4* mDelta;
    float4* mCurl;

    float4* mNormalArray;

    float4* mSortedOriginPos_InvMass;

    PxgParticleSimBuffer* mParticleSimBuffers;
    uint* mParticleBufferRunsum;
    uint* mParticleBufferSortedUniqueIds;
    uint* mParticleBufferSortedUniqueIdsOriginalIndex;

    PxgParticleDiffuseSimBuffer* mDiffuseSimBuffers;

    uint mNumDiffuseBuffers;

    int* mNumDiffuseParticles;
    float4* mDiffusePosition_LifeTime;
    float4* mDiffuseVelocity;
    float2* mDiffusePotentials;
    uint* mDiffuseCellStart;
    uint* mDiffuseCellEnd;
    uint* mDiffuseGridParticleHash;
    float4* mDiffuseOriginPos_LifeTime;
    float4* mDiffuseSortedPos_LifeTime;
    float4* mDiffuseSortedOriginPos_LifeTime;
    float4* mDiffuseSortedVel;
    uint* mDiffuseSortedToUnsortedMapping;
    uint* mDiffuseUnsortedToSortedMapping;
    PxgParticleContactInfo* mDiffuseOneWayContactInfos;
    float* mDiffuseOneWayForces;
    PxgNodeIndex* mDiffuseOneWayNodeIndex;
    uint* mDiffuseOneWayContactCount;

    PxgPBDParticleMaterialDerived* mDerivedPBDMaterialData;
    uint mParticleMaterialStride;

    uint16_t* mPhaseGroupToMaterialHandle;
};

// Per-warp scratch (ParticleConvexCollideScratch).
struct PxgPsCvxParticleConvexCollideScratch
{
    PxgVec3 vA[1]; // sphere center
    PxgVec3 vB[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    PxgSchlockGjkCachedData cachedData;
    PxgSchlockGjkOutput gjkOutput;

    PxgQuat rot1;
    PxgVec3 scale1;

    PxgTransform tB;

    float contactDistance;
    float inSphereRadius0;
    float inSphereRadius1;

    uint8_t nbVertices0;
    uint8_t nbVertices1;
};

groupshared PxgPsCvxParticleConvexCollideScratch pxgPsCvxScratch[PXG_PS_CVX_WARPS_PER_BLOCK];

struct PxgPsCvxGjkBuffers : IPxgEpaBuffers
{
    uint warpIndex;

    PxgVec3 getVA(uint i) { return pxgPsCvxScratch[warpIndex].vA[i]; }
    PxgVec3 getVB(uint i) { return pxgPsCvxScratch[warpIndex].vB[i]; }

    uint getCacheSize() { return pxgPsCvxScratch[warpIndex].cachedData.size; }
    void setCacheSize(uint s) { pxgPsCvxScratch[warpIndex].cachedData.size = s; }
    PxgSchlockCachedVertex getCacheVertex(uint i)
    {
        return pxgPsCvxScratch[warpIndex].cachedData.vertices[i];
    }
    void setCacheVertex(uint i, PxgSchlockCachedVertex v)
    {
        pxgPsCvxScratch[warpIndex].cachedData.vertices[i] = v;
    }
    void setCacheNormal(uint i, PxgVec3 n)
    {
        pxgPsCvxScratch[warpIndex].cachedData.normals[i] = n;
    }
    void setCacheNormalD(uint i, float d)
    {
        pxgPsCvxScratch[warpIndex].cachedData.normalsD[i] = d;
    }
    float loadCacheFloat(uint idx)
    {
        return pxgSchlockCachedDataGetFloat(pxgPsCvxScratch[warpIndex].cachedData, idx);
    }

    void setOutputDirection(PxgVec3 dir)
    {
        pxgPsCvxScratch[warpIndex].gjkOutput.direction = dir;
    }
    void setOutputBounds(float lowerBound, float upperBound)
    {
        pxgPsCvxScratch[warpIndex].gjkOutput.lowerBound = lowerBound;
        pxgPsCvxScratch[warpIndex].gjkOutput.upperBound = upperBound;
    }
    void setOutputDegenerate(uint8_t degenerate)
    {
        pxgPsCvxScratch[warpIndex].gjkOutput.degenerate = degenerate;
    }
    void setOutputClosestPointDir(PxgVec3 dir)
    {
        pxgPsCvxScratch[warpIndex].gjkOutput.closestPointDir = dir;
    }
    void setOutputClosestPoints(PxgVec3 a, PxgVec3 b)
    {
        pxgPsCvxScratch[warpIndex].gjkOutput.closestPointA = a;
        pxgPsCvxScratch[warpIndex].gjkOutput.closestPointB = b;
    }
    PxgVec3 getOutputDirection() { return pxgPsCvxScratch[warpIndex].gjkOutput.direction; }
    PxgVec3 getOutputClosestPointDir()
    {
        return pxgPsCvxScratch[warpIndex].gjkOutput.closestPointDir;
    }
    bool isOutputDegenerate() { return pxgPsCvxScratch[warpIndex].gjkOutput.degenerate != 0u; }

    PxgVec3 getEpaVertex(uint i) { return pxgPsCvxEpaScratch[warpIndex].vertices[i]; }
    void setEpaVertex(uint i, PxgVec3 v) { pxgPsCvxEpaScratch[warpIndex].vertices[i] = v; }
    uint16_t getEpaIndex(uint i) { return pxgPsCvxEpaScratch[warpIndex].indices[i]; }
    void setEpaIndex(uint i, uint16_t idx) { pxgPsCvxEpaScratch[warpIndex].indices[i] = idx; }
    PxgVec3 getEpaBestDir() { return pxgPsCvxEpaScratch[warpIndex].bestDir; }
    void setEpaBestDir(PxgVec3 d) { pxgPsCvxEpaScratch[warpIndex].bestDir = d; }
    uint8_t getEpaLoop(uint i) { return pxgPsCvxEpaScratch[warpIndex].loop[i]; }
    void setEpaLoop(uint i, uint8_t v) { pxgPsCvxEpaScratch[warpIndex].loop[i] = v; }
    uint8_t getEpaEdge(uint i) { return pxgPsCvxEpaScratch[warpIndex].edges[i]; }
    void setEpaEdge(uint i, uint8_t v) { pxgPsCvxEpaScratch[warpIndex].edges[i] = v; }
    uint8_t getEpaNext(uint i) { return pxgPsCvxEpaScratch[warpIndex].next[i]; }
    void setEpaNext(uint i, uint8_t v) { pxgPsCvxEpaScratch[warpIndex].next[i] = v; }
};

// ---------------------------------------------------------------------------
// cudaNpCommon.h: prepareVertices

#if !PXG_WGSL
void pxgPsCvxPrepareVertices(PxgTransform transf, PxgVec3 scale, PxgQuat rot, uint nbHullVertices,
    float4* pVertices, uint warpIndex, uint idxInWarp)
{
    for (uint i = idxInWarp; i < nbHullVertices; i += PXG_WARP_SIZE)
    {
        const float4 f = pVertices[i];
        pxgPsCvxScratch[warpIndex].vB[i] = pxgTransformPoint(transf,
            pxgVertex2Shape(pxgVec3(f.x, f.y, f.z), scale, rot));
    }
}
#endif

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: particleConvexCollision

#if !PXG_WGSL
bool pxgPsCvxParticleConvexCollision(PxgVec3 particlePos, PxgVec3 cVolumePos, float cVolumeRadius,
    bool enableCCD, float4* pVertices1, uint warpIndex)
{
    const float convergenceRatio = 1.0f - 0.000225f;

    // Rotate all the convex verts into world space.
    pxgPsCvxPrepareVertices(pxgPsCvxScratch[warpIndex].tB, pxgPsCvxScratch[warpIndex].scale1,
        pxgPsCvxScratch[warpIndex].rot1, uint(pxgPsCvxScratch[warpIndex].nbVertices1), pVertices1,
        warpIndex, pxgLaneIndex());

    pxgWaveBarrier(); // this is to avoid having volatile vertex array

    // Contact volume test, cVolumePos is world space.
    if (pxgLaneIndex() == 0u)
    {
        pxgPsCvxScratch[warpIndex].vA[0] = cVolumePos;
        pxgPsCvxScratch[warpIndex].cachedData.size = 0u;
    }
    pxgWaveBarrier();

    PxgVec3 initialDir = pxgVec3(1.f, 0.f, 0.f);

    const PxgVec3 aToB_p = cVolumePos - pxgPsCvxScratch[warpIndex].tB.p;
    if (pxgMagnitudeSquared(aToB_p) > 0.f)
        initialDir = aToB_p; // GJK's initial start dir is usually from the warm cache

    PxgPsCvxGjkBuffers ctx;
    ctx.warpIndex = warpIndex;

    float minSep = cVolumeRadius;
    uint gjkResult = pxgGjk(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
        uint(pxgPsCvxScratch[warpIndex].nbVertices1), initialDir, minSep, convergenceRatio);

    pxgWaveBarrier();

    if (gjkResult == PXG_GJK_RESULT_DISTANT)
        return false;

    if (enableCCD)
    {
        // In case of CCD we replace gjkResult, ss_scratch.gjkOutput for the contact
        // volume with the corresponding from the current particle position.
        if (pxgLaneIndex() == 0u)
        {
            pxgPsCvxScratch[warpIndex].vA[0] = particlePos;
            pxgPsCvxScratch[warpIndex].cachedData.size = 0u;
        }
        pxgWaveBarrier();

        PxgVec3 ccdInitialDir = pxgVec3(1.f, 0.f, 0.f);
        const PxgVec3 ccdAToB_p = particlePos - pxgPsCvxScratch[warpIndex].tB.p;

        if (pxgMagnitudeSquared(ccdAToB_p) > 0.f)
            ccdInitialDir = ccdAToB_p;

        // Make sure to cover the larger volume that includes both the current and the
        // whole cVolume.
        minSep = pxgPsCvxScratch[warpIndex].contactDistance + cVolumeRadius * 2.0f;
        gjkResult = pxgGjk(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
            uint(pxgPsCvxScratch[warpIndex].nbVertices1), ccdInitialDir, minSep, convergenceRatio);

        pxgWaveBarrier();

        if (gjkResult == PXG_GJK_RESULT_DISTANT)
            return false;
    }

    const bool anomaly = gjkResult == PXG_GJK_RESULT_CLOSE &&
        pxgDot(pxgPsCvxScratch[warpIndex].gjkOutput.closestPointDir,
            pxgPsCvxScratch[warpIndex].gjkOutput.direction) < 0.999f;
    bool separated = gjkResult == PXG_GJK_RESULT_CLOSE;

    if (!separated || anomaly)
    {
        uint epaResult = pxgEpa(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
            uint(pxgPsCvxScratch[warpIndex].nbVertices1), convergenceRatio,
            0.5f * (pxgPsCvxScratch[warpIndex].inSphereRadius0 +
                pxgPsCvxScratch[warpIndex].inSphereRadius1));

        separated = epaResult == PXG_GJK_RESULT_CLOSE;

        pxgWaveBarrier();

        if (pxgPsCvxScratch[warpIndex].gjkOutput.degenerate != 0u)
        {
            // We need to re-run gjk epa with other configurations.
            if (pxgLaneIndex() == 0u)
                pxgPsCvxScratch[warpIndex].cachedData.size = 0u;
            pxgWaveBarrier();

            const PxgVec3 restartDir = pxgVec3(0.f, 1.f, 0.f);

            gjkResult = pxgGjk(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
                uint(pxgPsCvxScratch[warpIndex].nbVertices1), restartDir, minSep, convergenceRatio);

            pxgWaveBarrier();

            epaResult = pxgEpa(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
                uint(pxgPsCvxScratch[warpIndex].nbVertices1), convergenceRatio,
                0.5f * (pxgPsCvxScratch[warpIndex].inSphereRadius0 +
                    pxgPsCvxScratch[warpIndex].inSphereRadius1));

            separated = epaResult == PXG_GJK_RESULT_CLOSE;

            pxgWaveBarrier();
        }
    }
    return true;
}
#endif

float pxgPsCvxVec3Comp(PxgVec3 v, uint comp)
{
    return comp == 0u ? v.x : (comp == 1u ? v.y : v.z);
}

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: psConvexCollision

#if !PXG_WGSL
void pxgPsCvxConvexCollision(bool isTGS, uint gridHash, PxgShape shape0, PxgShape shape1,
    uint transformCacheRef0, uint transformCacheRef1, PxsCachedTransform* transformCache,
    uint particleSystemId, float cDistance, float restDistance, PxsMaterialData* materials,
    uint workIndex, PxgNodeIndex* shapeToRigidRemapTable, PxgParticlePrimitiveContact* contacts,
    int* numTotalContacts, uint64_t* contactSortedByParticle, uint* tempContactByParticle,
    uint* contactRemapSortedByParticle, uint64_t* contactByRigid, uint* tempContactByRigid,
    uint* contactRemapSortedByRigid, uint warpIndex, PxgPsCvxParticleSystem ss_particleSystem,
    uint maxContacts)
{
    // Convex hull.
    PxsCachedTransform transfCache0;
    pxgCachedTransformReadWarp(transfCache0, transformCache + transformCacheRef0);

    const PxgTransform transf0 = transfCache0.transform;

    const uint64_t hullPtr = shape0.hullOrMeshPtr;
    uint8_t* convexPtr = (uint8_t*)hullPtr + 16u;
    const float4 extents = *(float4*)(convexPtr + 16u);
    float4* pVertices1 = (float4*)(convexPtr + 32u);

    if (pxgLaneIndex() == 0u)
    {
        pxgPsCvxScratch[warpIndex].nbVertices0 = 1u;

        pxgPsCvxScratch[warpIndex].inSphereRadius0 = 0.f;

        pxgPsCvxScratch[warpIndex].scale1 = shape0.scale.scale;
        pxgPsCvxScratch[warpIndex].rot1 = shape0.scale.rotation;

        const uint4 tmp = *(uint4*)convexPtr;
        const uint polyData0_NbEdgesNbHullVerticesNbPolygons = tmp.x;

        pxgPsCvxScratch[warpIndex].nbVertices1 = uint8_t(pxgGetNbVerts(polyData0_NbEdgesNbHullVerticesNbPolygons));

        float minScale1 = 1.f;
        if (shape0.type == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 scale1 = shape0.scale.scale;
            minScale1 = min(scale1.x, scale1.y);
            minScale1 = min(scale1.z, minScale1);
        }

        pxgPsCvxScratch[warpIndex].inSphereRadius1 = extents.w * minScale1;

        pxgPsCvxScratch[warpIndex].contactDistance = cDistance;

        pxgPsCvxScratch[warpIndex].tB = transf0;
    }

    pxgWaveBarrier();

    uint* cellStart = ss_particleSystem.mCellStart;
    uint* cellEnd = ss_particleSystem.mCellEnd;
    float4* currentPositions = ss_particleSystem.mSortedOriginPos_InvMass;
    float4* predictedPositions = ss_particleSystem.mSortedPositions_InvMass;
    const bool enableCCD =
        (ss_particleSystem.mData.mFlags & PXG_PS_CVX_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    // Get the start of bucket for this cell.
    const uint startIndex = cellStart[gridHash]; // startIndex might be EMPTY_CELL

    if (startIndex != PXG_PS_CVX_EMPTY_CELL)
    {
        // Get the end of bucket for this cell.
        const uint endIndex = cellEnd[gridHash];

        const uint range = endIndex - startIndex;
        for (uint ind = 0u; ind < range; ind++)
        {
            const uint particleIndex = startIndex + ind;
            const PxgNodeIndex rigidId = shapeToRigidRemapTable[transformCacheRef0];

            const PxgVec3 currentPos = pxgFloat4ToVec3(currentPositions[particleIndex]);

            PxgVec3 cVolumePos = pxgVec3Zero();
            float cVolumeRadius;
            if (enableCCD)
            {
                const PxgVec3 predictedPos = pxgFloat4ToVec3(predictedPositions[particleIndex]);
                cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                    predictedPos, pxgPsCvxScratch[warpIndex].contactDistance, true, isTGS);
            }
            else
            {
                cVolumePos = currentPos;
                cVolumeRadius = pxgPsCvxScratch[warpIndex].contactDistance;
            }

            const bool intersect = pxgPsCvxParticleConvexCollision(currentPos, cVolumePos,
                cVolumeRadius, enableCCD, pVertices1, warpIndex);

            if (intersect)
            {
                int32_t index = 0;
                if (pxgLaneIndex() == 0u)
                    index = pxgAtomicAddI32(numTotalContacts, 1);

                index = int32_t(pxgShfl(uint(index), 0u));

                if (index < int32_t(maxContacts))
                {
                    // Write to the particle primitives contact buffer.
                    PxgParticlePrimitiveContact* contact = contacts + index;

                    const uint64_t compressedParticleIndex =
                        pxgPartEncodeParticleIndex(particleSystemId, particleIndex);
                    if (pxgLaneIndex() == 0u)
                    {
                        const uint64_t value = rigidId.mInd;
                        contactByRigid[index] = value;
                        tempContactByRigid[index] = uint(value & 0xffffffffull);
                        contactRemapSortedByRigid[index] = uint(index);
                        contactSortedByParticle[index] = compressedParticleIndex;
                        tempContactByParticle[index] = pxgPartGetParticleIndex(compressedParticleIndex);
                        contactRemapSortedByParticle[index] = uint(index);
                    }

                    const PxgVec3 cpA = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointA;
                    const PxgVec3 cpB = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointB;
                    const PxgVec3 gDir = pxgPsCvxScratch[warpIndex].gjkOutput.direction;

                    float witnessA = 0.f;
                    float witnessB = 0.f;
                    float normal = 0.f;

                    if (pxgLaneIndex() < 3u)
                    {
                        witnessA = pxgPsCvxVec3Comp(cpA, pxgLaneIndex());
                        witnessB = pxgPsCvxVec3Comp(cpB, pxgLaneIndex());
                        normal = pxgPsCvxVec3Comp(gDir, pxgLaneIndex());
                    }
                    float pen = (witnessB - witnessA) * normal;
                    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u) - restDistance;

                    if (pxgLaneIndex() < 4u)
                    {
                        const float outCP = pxgLaneIndex() < 3u ? (-normal) : pen;
                        if (pxgLaneIndex() == 0u)
                            contact->normal_pen.x = outCP;
                        else if (pxgLaneIndex() == 1u)
                            contact->normal_pen.y = outCP;
                        else if (pxgLaneIndex() == 2u)
                            contact->normal_pen.z = outCP;
                        else
                            contact->normal_pen.w = outCP;

                        if (pxgLaneIndex() == 0u)
                        {
                            contact->particleId = compressedParticleIndex;
                            contact->rigidId = rigidId.mInd;
                        }
                    }
                }
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: psConvexDiffuseCollision

#if !PXG_WGSL
void pxgPsCvxConvexDiffuseCollision(bool isTGS, uint gridHash, PxgShape shape0, PxgShape shape1,
    uint transformCacheRef0, uint transformCacheRef1, PxsCachedTransform* transformCache,
    uint particleSystemId, float cDistance, float restDistance, PxsMaterialData* materials,
    uint workIndex, PxgNodeIndex* shapeToRigidRemapTable,
    uint warpIndex, PxgPsCvxParticleSystem ss_particleSystem)
{
    // Convex hull.
    PxsCachedTransform transfCache0;
    pxgCachedTransformReadWarp(transfCache0, transformCache + transformCacheRef0);

    const PxgTransform transf0 = transfCache0.transform;

    const uint64_t hullPtr = shape0.hullOrMeshPtr;
    uint8_t* convexPtr = (uint8_t*)hullPtr + 16u;
    const float4 extents = *(float4*)(convexPtr + 16u);
    float4* pVertices1 = (float4*)(convexPtr + 32u);

    if (pxgLaneIndex() == 0u)
    {
        pxgPsCvxScratch[warpIndex].nbVertices0 = 1u;
        pxgPsCvxScratch[warpIndex].inSphereRadius0 = 0.f;

        pxgPsCvxScratch[warpIndex].scale1 = shape0.scale.scale;
        pxgPsCvxScratch[warpIndex].rot1 = shape0.scale.rotation;

        const uint4 tmp = *(uint4*)convexPtr;
        const uint polyData0_NbEdgesNbHullVerticesNbPolygons = tmp.x;

        pxgPsCvxScratch[warpIndex].nbVertices1 = uint8_t(pxgGetNbVerts(polyData0_NbEdgesNbHullVerticesNbPolygons));

        float minScale1 = 1.f;
        if (shape0.type == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 scale1 = shape0.scale.scale;
            minScale1 = min(scale1.x, scale1.y);
            minScale1 = min(scale1.z, minScale1);
        }

        pxgPsCvxScratch[warpIndex].inSphereRadius1 = extents.w * minScale1;
        pxgPsCvxScratch[warpIndex].contactDistance = cDistance;
        pxgPsCvxScratch[warpIndex].tB = transf0;
    }

    pxgWaveBarrier();

    uint* cellStart = ss_particleSystem.mDiffuseCellStart;
    uint* cellEnd = ss_particleSystem.mDiffuseCellEnd;
    float4* currentPositions = ss_particleSystem.mDiffuseSortedOriginPos_LifeTime;
    float4* predictedPositions = ss_particleSystem.mDiffuseSortedPos_LifeTime;
    const bool enableCCD =
        (ss_particleSystem.mData.mFlags & PXG_PS_CVX_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    // Get the start of bucket for this cell.
    const uint startIndex = cellStart[gridHash]; // startIndex might be EMPTY_CELL

    if (startIndex != PXG_PS_CVX_EMPTY_CELL)
    {
        PxgParticleContactInfo* infos = ss_particleSystem.mDiffuseOneWayContactInfos;
        float* impulses = ss_particleSystem.mDiffuseOneWayForces;
        PxgNodeIndex* nodeIndices = ss_particleSystem.mDiffuseOneWayNodeIndex;
        uint* counts = ss_particleSystem.mDiffuseOneWayContactCount;
        const uint numParticles = uint(*ss_particleSystem.mNumDiffuseParticles);

        // Get the end of bucket for this cell.
        const uint endIndex = cellEnd[gridHash];

        const uint range = endIndex - startIndex;
        for (uint ind = 0u; ind < range; ind++)
        {
            const uint particleIndex = startIndex + ind;

            const PxgNodeIndex rigidId = shapeToRigidRemapTable[transformCacheRef0];

            const PxgVec3 currentPos = pxgFloat4ToVec3(currentPositions[particleIndex]);

            PxgVec3 cVolumePos = pxgVec3Zero();
            float cVolumeRadius;
            if (enableCCD)
            {
                const PxgVec3 predictedPos = pxgFloat4ToVec3(predictedPositions[particleIndex]);
                cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                    predictedPos, pxgPsCvxScratch[warpIndex].contactDistance, true, isTGS);
            }
            else
            {
                cVolumePos = currentPos;
                cVolumeRadius = pxgPsCvxScratch[warpIndex].contactDistance;
            }

            const bool intersect = pxgPsCvxParticleConvexCollision(currentPos, cVolumePos,
                cVolumeRadius, enableCCD, pVertices1, warpIndex);

            if (intersect)
            {
                int32_t index = 0;
                if (pxgLaneIndex() == 0u)
                    index = pxgAtomicAddI32((int*)&counts[particleIndex], 1);

                index = int32_t(pxgShfl(uint(index), 0u));

                if (index < int32_t(PXG_MAX_STATIC_CONTACTS_PER_PARTICLE))
                {
                    const uint outputIndex = particleIndex + uint(index) * numParticles;

                    const PxgVec3 cpA = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointA;
                    const PxgVec3 cpB = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointB;
                    const PxgVec3 gDir = pxgPsCvxScratch[warpIndex].gjkOutput.direction;

                    float witnessA = 0.f;
                    float witnessB = 0.f;
                    float normal = 0.f;

                    if (pxgLaneIndex() < 3u)
                    {
                        witnessA = pxgPsCvxVec3Comp(cpA, pxgLaneIndex());
                        witnessB = pxgPsCvxVec3Comp(cpB, pxgLaneIndex());
                        normal = pxgPsCvxVec3Comp(gDir, pxgLaneIndex());
                    }
                    float pen = (witnessB - witnessA) * normal;
                    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u) - restDistance;

                    const float outCP = pxgLaneIndex() < 3u ? (-normal) : pen;
                    const float4 outNormalPen = float4(
                        pxgShfl(outCP, 0u),
                        pxgShfl(outCP, 1u),
                        pxgShfl(outCP, 2u),
                        pxgShfl(outCP, 3u));
                    if (pxgLaneIndex() == 0u)
                    {
                        infos[outputIndex].mNormal_PenW = outNormalPen;
                        impulses[outputIndex] = 0.f;
                        nodeIndices[outputIndex] = rigidId;
                    }
                }
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: the two launches. Each warp deals with one cell.

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void ps_convexCollisionLaunch(
    bool isTGS,
    uint numTests,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    float* restDistances,
    PxsMaterialData* materials,
    uint* startIndices,
    uint* totalNumPairs,
    PxgPsCvxParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgParticlePrimitiveContact* particleContacts,
    int* numParticleContacts,
    uint64_t* contactSortedByParticle,
    uint* tempContactByParticle,
    uint* contactRemapSortedByParticle,
    uint64_t* contactByRigid,
    uint* tempContactByRigid,
    uint* contactRemapSortedByRigid,
    uint maxContacts,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint numWarpPerBlock = groupDim.y;
    const uint warpIndex = groupThreadId.y;

    const uint nbWarpsRequired = *totalNumPairs;

    const uint totalNumWarps = gridBlocks * numWarpPerBlock;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint pos = pxgNpBinarySearchU32(startIndices, numTests, workIndex);

            // Start index for the thread groups.
            const uint startIndex = startIndices[pos];

            PxgShape particleShape;
            PxgShape rigidShape;
            uint particleCacheRef;
            uint rigidCacheRef;
            pxgLoadShapePairWarp(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, pos, shapes,
                particleShape, particleCacheRef, rigidShape, rigidCacheRef);

            const uint particleSystemId = particleShape.particleOrSoftbodyId;

            const PxgPsCvxParticleSystem ss_particleSystem = particleSystems[particleSystemId];

            const float cDistance = contactDistance[particleCacheRef] + contactDistance[rigidCacheRef];
            const float restDistance = restDistances[pos];

            PxgBounds3 bound0;
            pxgBoundsReadWarp(bound0, bounds + particleCacheRef);

            PxgBounds3 bound1;
            pxgBoundsReadWarp(bound1, bounds + rigidCacheRef);

            PxgBounds3 overlapBound = pxgPartCombine(bound0, bound1);
            overlapBound = pxgPartBoundsFattenFast(overlapBound, cDistance);

            const float cellWidth = ss_particleSystem.mCommonData.mGridCellWidth;
            const uint3 wrappedGridSize = uint3(ss_particleSystem.mCommonData.mGridSizeX,
                ss_particleSystem.mCommonData.mGridSizeY,
                ss_particleSystem.mCommonData.mGridSizeZ);

            const uint offset = workIndex - startIndex;
            const uint gridHash =
                pxgPartCalcGridHashInBounds(overlapBound, cellWidth, offset, wrappedGridSize);

            pxgPsCvxConvexCollision(isTGS, gridHash, rigidShape, particleShape, rigidCacheRef,
                particleCacheRef, transformCache, particleSystemId, cDistance, restDistance,
                materials, workIndex, shapeToRigidRemapTable, particleContacts,
                numParticleContacts, contactSortedByParticle, tempContactByParticle,
                contactRemapSortedByParticle, contactByRigid, tempContactByRigid,
                contactRemapSortedByRigid, warpIndex, ss_particleSystem,
                maxContacts);
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void ps_convexDiffuseCollisionLaunch(
    bool isTGS,
    uint numTests,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    float* restDistances,
    PxsMaterialData* materials,
    uint* startIndices,
    uint* totalNumPairs,
    PxgPsCvxParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint numWarpPerBlock = groupDim.y;
    const uint warpIndex = groupThreadId.y;

    const uint nbWarpsRequired = *totalNumPairs;

    const uint totalNumWarps = gridBlocks * numWarpPerBlock;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint pos = pxgNpBinarySearchU32(startIndices, numTests, workIndex);

            // Start index for the thread groups.
            const uint startIndex = startIndices[pos];

            PxgShape particleShape;
            PxgShape rigidShape;
            uint particleCacheRef;
            uint rigidCacheRef;
            pxgLoadShapePairWarp(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, pos, shapes,
                particleShape, particleCacheRef, rigidShape, rigidCacheRef);

            const uint particleSystemId = particleShape.particleOrSoftbodyId;

            const PxgPsCvxParticleSystem ss_particleSystem = particleSystems[particleSystemId];

            // If there is no diffuse particles or is not using PBD, skip this function.
            if (ss_particleSystem.mCommonData.mMaxDiffuseParticles == 0u)
                return;

            const float cDistance = contactDistance[particleCacheRef] + contactDistance[rigidCacheRef];
            const float restDistance = restDistances[pos];

            PxgBounds3 bound0;
            pxgBoundsReadWarp(bound0, bounds + particleCacheRef);

            PxgBounds3 bound1;
            pxgBoundsReadWarp(bound1, bounds + rigidCacheRef);

            PxgBounds3 overlapBound = pxgPartCombine(bound0, bound1);
            overlapBound = pxgPartBoundsFattenFast(overlapBound, cDistance);

            const float cellWidth = ss_particleSystem.mCommonData.mGridCellWidth;
            const uint3 wrappedGridSize = uint3(ss_particleSystem.mCommonData.mGridSizeX,
                ss_particleSystem.mCommonData.mGridSizeY,
                ss_particleSystem.mCommonData.mGridSizeZ);

            const uint offset = workIndex - startIndex;
            const uint gridHash =
                pxgPartCalcGridHashInBounds(overlapBound, cellWidth, offset, wrappedGridSize);

            pxgPsCvxConvexDiffuseCollision(isTGS, gridHash, rigidShape, particleShape,
                rigidCacheRef, particleCacheRef, transformCache, particleSystemId, cDistance,
                restDistance, materials, workIndex, shapeToRigidRemapTable, warpIndex,
                ss_particleSystem);
        }
    }
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// Arena-ABI variants of the particle/convex contact cores.

// PxgParticleSystem (608 B) prefix used by the two launches.
struct PxgPsCvxParticleSystemWgsl
{
    uint mSortedPositions_InvMass; // 24
    float mGridCellWidth; // 88
    uint mGridSizeX; // 92
    uint mGridSizeY; // 96
    uint mGridSizeZ; // 100
    uint mMaxDiffuseParticles; // 128
    uint mCellStart; // 168
    uint mCellEnd; // 176
    uint mSortedOriginPos_InvMass; // 392
    uint mNumDiffuseParticles; // 448
    uint mDiffuseCellStart; // 480
    uint mDiffuseCellEnd; // 488
    uint mDiffuseSortedPos_LifeTime; // 512
    uint mDiffuseSortedOriginPos_LifeTime; // 520
    uint mDiffuseOneWayContactInfos; // 552
    uint mDiffuseOneWayForces; // 560
    uint mDiffuseOneWayNodeIndex; // 568
    uint mDiffuseOneWayContactCount; // 576
    uint mFlags; // 312
};

PxgPsCvxParticleSystemWgsl pxgArenaLdPxgPsCvxParticleSystemWgsl(uint w)
{
    PxgPsCvxParticleSystemWgsl d;
    d.mSortedPositions_InvMass = pxgArenaU(w + 24u);
    d.mGridCellWidth = pxgArenaF(w + 88u);
    d.mGridSizeX = pxgArenaU(w + 92u);
    d.mGridSizeY = pxgArenaU(w + 96u);
    d.mGridSizeZ = pxgArenaU(w + 100u);
    d.mMaxDiffuseParticles = pxgArenaU(w + 128u);
    d.mCellStart = pxgArenaU(w + 168u);
    d.mCellEnd = pxgArenaU(w + 176u);
    d.mSortedOriginPos_InvMass = pxgArenaU(w + 392u);
    d.mNumDiffuseParticles = pxgArenaU(w + 448u);
    d.mDiffuseCellStart = pxgArenaU(w + 480u);
    d.mDiffuseCellEnd = pxgArenaU(w + 488u);
    d.mDiffuseSortedPos_LifeTime = pxgArenaU(w + 512u);
    d.mDiffuseSortedOriginPos_LifeTime = pxgArenaU(w + 520u);
    d.mDiffuseOneWayContactInfos = pxgArenaU(w + 552u);
    d.mDiffuseOneWayForces = pxgArenaU(w + 560u);
    d.mDiffuseOneWayNodeIndex = pxgArenaU(w + 568u);
    d.mDiffuseOneWayContactCount = pxgArenaU(w + 576u);
    d.mFlags = pxgArenaU(w + 312u);
    return d;
}

void pxgPsCvxEncodeParticleIndexWgsl(uint particleSystemId, uint particleId, out uint lo, out uint hi)
{
    lo = particleId;
    hi = particleSystemId;
}

// ---------------------------------------------------------------------------
// cudaNpCommon.h: prepareVertices

void pxgPsCvxPrepareVerticesWgsl(PxgTransform transf, PxgVec3 scale, PxgQuat rot,
    uint nbHullVertices, uint pVertices, uint warpIndex, uint idxInWarp)
{
    for (uint i = idxInWarp; i < nbHullVertices; i += PXG_WARP_SIZE)
    {
        const float4 f = pxgArenaLdFloat4(pVertices + i * 16u);
        pxgPsCvxScratch[warpIndex].vB[i] = pxgTransformPoint(transf,
            pxgVertex2Shape(pxgVec3(f.x, f.y, f.z), scale, rot));
    }
}

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: particleConvexCollision

bool pxgPsCvxParticleConvexCollisionWgsl(PxgVec3 particlePos, PxgVec3 cVolumePos,
    float cVolumeRadius, bool enableCCD, uint pVertices1, uint warpIndex)
{
    const float convergenceRatio = 1.0f - 0.000225f;
    const bool enableCCDUniform = pxgWgUniformB(enableCCD);

    pxgPsCvxPrepareVerticesWgsl(pxgPsCvxScratch[warpIndex].tB,
        pxgPsCvxScratch[warpIndex].scale1, pxgPsCvxScratch[warpIndex].rot1,
        uint(pxgPsCvxScratch[warpIndex].nbVertices1), pVertices1, warpIndex, pxgLaneIndex());

    pxgWaveBarrier();

    if (pxgLaneIndex() == 0u)
    {
        pxgPsCvxScratch[warpIndex].vA[0] = cVolumePos;
        pxgPsCvxScratch[warpIndex].cachedData.size = 0u;
    }
    pxgWaveBarrier();

    PxgVec3 initialDir = pxgVec3(1.f, 0.f, 0.f);

    const PxgVec3 aToB_p = cVolumePos - pxgPsCvxScratch[warpIndex].tB.p;
    if (pxgMagnitudeSquared(aToB_p) > 0.f)
        initialDir = aToB_p;

    PxgPsCvxGjkBuffers ctx;
    ctx.warpIndex = warpIndex;

    float minSep = cVolumeRadius;
    uint gjkResult = pxgWgUniform(pxgGjk(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
        uint(pxgPsCvxScratch[warpIndex].nbVertices1), initialDir, minSep, convergenceRatio));

    pxgWaveBarrier();

    if (gjkResult == PXG_GJK_RESULT_DISTANT)
        return false;

    if (enableCCDUniform)
    {
        if (pxgLaneIndex() == 0u)
        {
            pxgPsCvxScratch[warpIndex].vA[0] = particlePos;
            pxgPsCvxScratch[warpIndex].cachedData.size = 0u;
        }
        pxgWaveBarrier();

        PxgVec3 ccdInitialDir = pxgVec3(1.f, 0.f, 0.f);
        const PxgVec3 ccdAToB_p = particlePos - pxgPsCvxScratch[warpIndex].tB.p;

        if (pxgMagnitudeSquared(ccdAToB_p) > 0.f)
            ccdInitialDir = ccdAToB_p;

        minSep = pxgPsCvxScratch[warpIndex].contactDistance + cVolumeRadius * 2.0f;
        gjkResult = pxgWgUniform(pxgGjk(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
            uint(pxgPsCvxScratch[warpIndex].nbVertices1), ccdInitialDir, minSep, convergenceRatio));

        pxgWaveBarrier();

        if (gjkResult == PXG_GJK_RESULT_DISTANT)
            return false;
    }

    const bool anomaly = gjkResult == PXG_GJK_RESULT_CLOSE &&
        pxgDot(pxgPsCvxScratch[warpIndex].gjkOutput.closestPointDir,
            pxgPsCvxScratch[warpIndex].gjkOutput.direction) < 0.999f;
    bool separated = gjkResult == PXG_GJK_RESULT_CLOSE;

    if (pxgWgUniformB(!separated || anomaly))
    {
        uint epaResult = pxgEpa(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
            uint(pxgPsCvxScratch[warpIndex].nbVertices1), convergenceRatio,
            0.5f * (pxgPsCvxScratch[warpIndex].inSphereRadius0 +
                pxgPsCvxScratch[warpIndex].inSphereRadius1));

        separated = epaResult == PXG_GJK_RESULT_CLOSE;

        pxgWaveBarrier();

        if (pxgWgUniformB(pxgPsCvxScratch[warpIndex].gjkOutput.degenerate != 0u))
        {
            if (pxgLaneIndex() == 0u)
                pxgPsCvxScratch[warpIndex].cachedData.size = 0u;
            pxgWaveBarrier();

            const PxgVec3 restartDir = pxgVec3(0.f, 1.f, 0.f);

            gjkResult = pxgGjk(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
                uint(pxgPsCvxScratch[warpIndex].nbVertices1), restartDir, minSep, convergenceRatio);

            pxgWaveBarrier();

            epaResult = pxgEpa(ctx, uint(pxgPsCvxScratch[warpIndex].nbVertices0),
                uint(pxgPsCvxScratch[warpIndex].nbVertices1), convergenceRatio,
                0.5f * (pxgPsCvxScratch[warpIndex].inSphereRadius0 +
                    pxgPsCvxScratch[warpIndex].inSphereRadius1));

            separated = epaResult == PXG_GJK_RESULT_CLOSE;

            pxgWaveBarrier();
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: psConvexCollision

void pxgPsCvxConvexCollisionWgsl(bool isTGS, uint gridHash, PxgShapeWgsl shape0,
    PxgShapeWgsl shape1, uint transformCacheRef0, uint transformCacheRef1, uint transformCache,
    uint particleSystemId, float cDistance, float restDistance, uint materials, uint workIndex,
    uint shapeToRigidRemapTable, uint contacts, uint numTotalContacts, uint contactSortedByParticle,
    uint tempContactByParticle, uint contactRemapSortedByParticle, uint contactByRigid,
    uint tempContactByRigid, uint contactRemapSortedByRigid, uint warpIndex,
    PxgPsCvxParticleSystemWgsl ss_particleSystem, uint maxContacts)
{
    const PxsCachedTransformWgsl transfCache0 =
        pxgArenaLdCachedTransformWgsl(transformCache + transformCacheRef0 * 32u);

    const PxgTransform transf0 = transfCache0.transform;

    const uint convexPtr = shape0.hullOrMeshPtrLo + 16u;
    const float4 extents = pxgArenaLdFloat4(convexPtr + 16u);
    const uint pVertices1 = convexPtr + 32u;

    if (pxgLaneIndex() == 0u)
    {
        pxgPsCvxScratch[warpIndex].nbVertices0 = 1u;
        pxgPsCvxScratch[warpIndex].inSphereRadius0 = 0.f;

        pxgPsCvxScratch[warpIndex].scale1 = shape0.scale.scale;
        pxgPsCvxScratch[warpIndex].rot1 = shape0.scale.rotation;

        const uint4 tmp = pxgArenaLdUint4(convexPtr);
        const uint polyData0 = tmp.x;

        pxgPsCvxScratch[warpIndex].nbVertices1 = uint8_t(pxgGetNbVerts(polyData0));

        float minScale1 = 1.f;
        if (shape0.type == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 scale1 = shape0.scale.scale;
            minScale1 = min(scale1.x, scale1.y);
            minScale1 = min(scale1.z, minScale1);
        }

        pxgPsCvxScratch[warpIndex].inSphereRadius1 = extents.w * minScale1;
        pxgPsCvxScratch[warpIndex].contactDistance = cDistance;
        pxgPsCvxScratch[warpIndex].tB = transf0;
    }

    pxgWaveBarrier();

    const uint cellStart = ss_particleSystem.mCellStart;
    const uint cellEnd = ss_particleSystem.mCellEnd;
    const uint currentPositions = ss_particleSystem.mSortedOriginPos_InvMass;
    const uint predictedPositions = ss_particleSystem.mSortedPositions_InvMass;
    const bool enableCCD =
        (ss_particleSystem.mFlags & PXG_PS_CVX_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    const uint startIndex = pxgArenaU(cellStart + gridHash * 4u);

    if (pxgWgUniformB(startIndex != PXG_PS_CVX_EMPTY_CELL))
    {
        const uint endIndex = pxgArenaU(cellEnd + gridHash * 4u);

        const uint range = pxgWgUniform(endIndex - startIndex);
        for (uint ind = 0u; ind < range; ind++)
        {
            const uint particleIndex = startIndex + ind;
            const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u);
            const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u + 4u);

            const PxgVec3 currentPos =
                pxgFloat4ToVec3(pxgArenaLdFloat4(currentPositions + particleIndex * 16u));

            PxgVec3 cVolumePos = pxgVec3Zero();
            float cVolumeRadius;
            if (enableCCD)
            {
                const PxgVec3 predictedPos =
                    pxgFloat4ToVec3(pxgArenaLdFloat4(predictedPositions + particleIndex * 16u));
                cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                    predictedPos, pxgPsCvxScratch[warpIndex].contactDistance, true, isTGS);
            }
            else
            {
                cVolumePos = currentPos;
                cVolumeRadius = pxgPsCvxScratch[warpIndex].contactDistance;
            }

            const bool intersect = pxgPsCvxParticleConvexCollisionWgsl(currentPos, cVolumePos,
                cVolumeRadius, enableCCD, pVertices1, warpIndex);

            if (intersect)
            {
                int32_t index = 0;
                if (pxgLaneIndex() == 0u)
                    index = int32_t(pxgArenaAtomicAddU(numTotalContacts, 1u));

                index = int32_t(pxgShfl(uint(index), 0u));

                if (index < int32_t(maxContacts))
                {
                    const uint contactOff = contacts + uint(index) * 32u;

                    uint particleLo;
                    uint particleHi;
                    pxgPsCvxEncodeParticleIndexWgsl(particleSystemId, particleIndex, particleLo,
                        particleHi);
                    if (pxgLaneIndex() == 0u)
                    {
                        pxgArenaSetU(contactByRigid + uint(index) * 8u, rigidIdLo);
                        pxgArenaSetU(contactByRigid + uint(index) * 8u + 4u, rigidIdHi);
                        pxgArenaSetU(tempContactByRigid + uint(index) * 4u, rigidIdLo);
                        pxgArenaSetU(contactRemapSortedByRigid + uint(index) * 4u, uint(index));
                        pxgArenaSetU(contactSortedByParticle + uint(index) * 8u, particleLo);
                        pxgArenaSetU(contactSortedByParticle + uint(index) * 8u + 4u, particleHi);
                        pxgArenaSetU(tempContactByParticle + uint(index) * 4u, particleLo);
                        pxgArenaSetU(contactRemapSortedByParticle + uint(index) * 4u, uint(index));
                    }

                    const PxgVec3 cpA = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointA;
                    const PxgVec3 cpB = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointB;
                    const PxgVec3 gDir = pxgPsCvxScratch[warpIndex].gjkOutput.direction;

                    float witnessA = 0.f;
                    float witnessB = 0.f;
                    float normal = 0.f;

                    if (pxgLaneIndex() < 3u)
                    {
                        witnessA = pxgPsCvxVec3Comp(cpA, pxgLaneIndex());
                        witnessB = pxgPsCvxVec3Comp(cpB, pxgLaneIndex());
                        normal = pxgPsCvxVec3Comp(gDir, pxgLaneIndex());
                    }
                    float pen = (witnessB - witnessA) * normal;
                    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u) - restDistance;

                    if (pxgLaneIndex() < 4u)
                    {
                        const float outCP = pxgLaneIndex() < 3u ? (-normal) : pen;
                        pxgArenaSetF(contactOff + pxgLaneIndex() * 4u, outCP);

                        if (pxgLaneIndex() == 0u)
                        {
                            pxgArenaSetU(contactOff + 24u, particleLo);
                            pxgArenaSetU(contactOff + 28u, particleHi);
                            pxgArenaSetU(contactOff + 16u, rigidIdLo);
                            pxgArenaSetU(contactOff + 20u, rigidIdHi);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: psConvexDiffuseCollision

void pxgPsCvxConvexDiffuseCollisionWgsl(bool isTGS, uint gridHash, PxgShapeWgsl shape0,
    PxgShapeWgsl shape1, uint transformCacheRef0, uint transformCacheRef1, uint transformCache,
    uint particleSystems, uint particleSystemId, float cDistance, float restDistance, uint materials, uint workIndex,
    uint shapeToRigidRemapTable, uint warpIndex,
    PxgPsCvxParticleSystemWgsl ss_particleSystem)
{
    const PxsCachedTransformWgsl transfCache0 =
        pxgArenaLdCachedTransformWgsl(transformCache + transformCacheRef0 * 32u);

    const PxgTransform transf0 = transfCache0.transform;

    const uint convexPtr = shape0.hullOrMeshPtrLo + 16u;
    const float4 extents = pxgArenaLdFloat4(convexPtr + 16u);
    const uint pVertices1 = convexPtr + 32u;

    if (pxgLaneIndex() == 0u)
    {
        pxgPsCvxScratch[warpIndex].nbVertices0 = 1u;
        pxgPsCvxScratch[warpIndex].inSphereRadius0 = 0.f;

        pxgPsCvxScratch[warpIndex].scale1 = shape0.scale.scale;
        pxgPsCvxScratch[warpIndex].rot1 = shape0.scale.rotation;

        const uint4 tmp = pxgArenaLdUint4(convexPtr);
        const uint polyData0 = tmp.x;

        pxgPsCvxScratch[warpIndex].nbVertices1 = uint8_t(pxgGetNbVerts(polyData0));

        float minScale1 = 1.f;
        if (shape0.type == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 scale1 = shape0.scale.scale;
            minScale1 = min(scale1.x, scale1.y);
            minScale1 = min(scale1.z, minScale1);
        }

        pxgPsCvxScratch[warpIndex].inSphereRadius1 = extents.w * minScale1;
        pxgPsCvxScratch[warpIndex].contactDistance = cDistance;
        pxgPsCvxScratch[warpIndex].tB = transf0;
    }

    pxgWaveBarrier();

    const uint cellStart = ss_particleSystem.mDiffuseCellStart;
    const uint cellEnd = ss_particleSystem.mDiffuseCellEnd;
    const uint currentPositions = ss_particleSystem.mDiffuseSortedOriginPos_LifeTime;
    const uint predictedPositions = ss_particleSystem.mDiffuseSortedPos_LifeTime;
    const bool enableCCD =
        (ss_particleSystem.mFlags & PXG_PS_CVX_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    const uint startIndex = pxgArenaU(cellStart + gridHash * 4u);

    if (pxgWgUniformB(startIndex != PXG_PS_CVX_EMPTY_CELL))
    {
        const uint infos = ss_particleSystem.mDiffuseOneWayContactInfos;
        const uint impulses = ss_particleSystem.mDiffuseOneWayForces;
        const uint nodeIndices = ss_particleSystem.mDiffuseOneWayNodeIndex;
        const uint counts = ss_particleSystem.mDiffuseOneWayContactCount;
        const uint numParticles = pxgArenaU(ss_particleSystem.mNumDiffuseParticles);

        const uint endIndex = pxgArenaU(cellEnd + gridHash * 4u);

        const uint range = pxgWgUniform(endIndex - startIndex);
        for (uint ind = 0u; ind < range; ind++)
        {
            const uint particleIndex = startIndex + ind;

            const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u);
            const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u + 4u);

            const PxgVec3 currentPos =
                pxgFloat4ToVec3(pxgArenaLdFloat4(currentPositions + particleIndex * 16u));

            PxgVec3 cVolumePos = pxgVec3Zero();
            float cVolumeRadius;
            if (enableCCD)
            {
                const PxgVec3 predictedPos =
                    pxgFloat4ToVec3(pxgArenaLdFloat4(predictedPositions + particleIndex * 16u));
                cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                    predictedPos, pxgPsCvxScratch[warpIndex].contactDistance, true, isTGS);
            }
            else
            {
                cVolumePos = currentPos;
                cVolumeRadius = pxgPsCvxScratch[warpIndex].contactDistance;
            }

            const bool intersect = pxgPsCvxParticleConvexCollisionWgsl(currentPos, cVolumePos,
                cVolumeRadius, enableCCD, pVertices1, warpIndex);

            if (intersect)
            {
                int32_t index = 0;
                if (pxgLaneIndex() == 0u)
                {
                    const uint scratchSlot = pxgDiffuseContactCountSlot(particleSystems, particleSystemId, particleIndex);
                    index = int32_t(pxgScratchAtomicAddU(scratchSlot, 1u));
                }

                index = int32_t(pxgShfl(uint(index), 0u));

                if (index < int32_t(PXG_MAX_STATIC_CONTACTS_PER_PARTICLE))
                {
                    const uint outputIndex = particleIndex + uint(index) * numParticles;

                    const PxgVec3 cpA = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointA;
                    const PxgVec3 cpB = pxgPsCvxScratch[warpIndex].gjkOutput.closestPointB;
                    const PxgVec3 gDir = pxgPsCvxScratch[warpIndex].gjkOutput.direction;

                    float witnessA = 0.f;
                    float witnessB = 0.f;
                    float normal = 0.f;

                    if (pxgLaneIndex() < 3u)
                    {
                        witnessA = pxgPsCvxVec3Comp(cpA, pxgLaneIndex());
                        witnessB = pxgPsCvxVec3Comp(cpB, pxgLaneIndex());
                        normal = pxgPsCvxVec3Comp(gDir, pxgLaneIndex());
                    }
                    float pen = (witnessB - witnessA) * normal;
                    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u) - restDistance;

                    if (pxgLaneIndex() < 4u)
                    {
                        const float outCP = pxgLaneIndex() < 3u ? (-normal) : pen;
                        pxgArenaSetF(infos + outputIndex * 16u + pxgLaneIndex() * 4u, outCP);

                        if (pxgLaneIndex() == 0u)
                        {
                            pxgArenaSetF(impulses + outputIndex * 4u, 0.f);
                            pxgArenaSetU(nodeIndices + outputIndex * 8u, rigidIdLo);
                            pxgArenaSetU(nodeIndices + outputIndex * 8u + 4u, rigidIdHi);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: the two launches. Each warp deals with one cell.

void ps_convexCollisionLaunch_WarpBodyWgsl(uint isTGS, uint numTests, float toleranceLength, uint cmInputs, uint shapes, uint transformCache, uint bounds, uint contactDistance, uint restDistances, uint materials, uint startIndices, uint totalNumPairs, uint particleSystems, uint shapeToRigidRemapTable, uint particleContacts, uint numParticleContacts, uint contactSortedByParticle, uint tempContactByParticle, uint contactRemapSortedByParticle, uint contactByRigid, uint tempContactByRigid, uint contactRemapSortedByRigid, uint maxContacts, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint numWarpPerBlock = groupDim.y;
    const uint warpIndex = pxgWgUniform(groupThreadId.y);

    const uint nbWarpsRequired = pxgWgUniform(pxgArenaU(totalNumPairs));

    const uint totalNumWarps = gridBlocks * numWarpPerBlock;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint pos = pxgNpBinarySearchU32Wgsl(startIndices, numTests, workIndex);

            const uint startIndex = pxgArenaU(startIndices + pos * 4u);

            PxgShapeWgsl particleShape;
            PxgShapeWgsl rigidShape;
            uint particleCacheRef;
            uint rigidCacheRef;
            pxgDefLoadShapePairWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, pos,
                shapes, particleShape, particleCacheRef, rigidShape, rigidCacheRef);

            const uint particleSystemId = particleShape.particleOrSoftbodyId;

            const PxgPsCvxParticleSystemWgsl ss_particleSystem =
                pxgArenaLdPxgPsCvxParticleSystemWgsl(particleSystems + particleSystemId * 608u);

            const float cDistance = pxgArenaF(contactDistance + particleCacheRef * 4u) +
                pxgArenaF(contactDistance + rigidCacheRef * 4u);
            const float restDistance = pxgArenaF(restDistances + pos * 4u);

            const PxgBounds3 bound0 = pxgArenaLdBounds3(bounds + particleCacheRef * 24u);
            const PxgBounds3 bound1 = pxgArenaLdBounds3(bounds + rigidCacheRef * 24u);

            PxgBounds3 overlapBound = pxgPartCombine(bound0, bound1);
            overlapBound = pxgPartBoundsFattenFast(overlapBound, cDistance);

            const float cellWidth = ss_particleSystem.mGridCellWidth;
            const uint3 wrappedGridSize = uint3(ss_particleSystem.mGridSizeX,
                ss_particleSystem.mGridSizeY, ss_particleSystem.mGridSizeZ);

            const uint offset = workIndex - startIndex;
            const uint gridHash =
                pxgPartCalcGridHashInBounds(overlapBound, cellWidth, offset, wrappedGridSize);

            pxgPsCvxConvexCollisionWgsl(isTGS != 0u, gridHash, rigidShape, particleShape, rigidCacheRef,
                particleCacheRef, transformCache, particleSystemId, cDistance, restDistance,
                materials, workIndex, shapeToRigidRemapTable, particleContacts,
                numParticleContacts, contactSortedByParticle, tempContactByParticle,
                contactRemapSortedByParticle, contactByRigid, tempContactByRigid,
                contactRemapSortedByRigid, warpIndex, ss_particleSystem, maxContacts);
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void ps_convexCollisionLaunch(
    uint isTGS,
    uint numTests,
    float toleranceLength,
    uint cmInputs,
    uint shapes,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint restDistances,
    uint materials,
    uint startIndices,
    uint totalNumPairs,
    uint particleSystems,
    uint shapeToRigidRemapTable,
    uint particleContacts,
    uint numParticleContacts,
    uint contactSortedByParticle,
    uint tempContactByParticle,
    uint contactRemapSortedByParticle,
    uint contactByRigid,
    uint tempContactByRigid,
    uint contactRemapSortedByRigid,
    uint maxContacts,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 8u) ? groupDim.y : 8u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        ps_convexCollisionLaunch_WarpBodyWgsl(isTGS, numTests, toleranceLength, cmInputs, shapes, transformCache, bounds, contactDistance, restDistances, materials, startIndices, totalNumPairs, particleSystems, shapeToRigidRemapTable, particleContacts, numParticleContacts, contactSortedByParticle, tempContactByParticle, contactRemapSortedByParticle, contactByRigid, tempContactByRigid, contactRemapSortedByRigid, maxContacts, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

void ps_convexDiffuseCollisionLaunch_WarpBodyWgsl(uint isTGS, uint numTests, float toleranceLength, uint cmInputs, uint shapes, uint transformCache, uint bounds, uint contactDistance, uint restDistances, uint materials, uint startIndices, uint totalNumPairs, uint particleSystems, uint shapeToRigidRemapTable, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint numWarpPerBlock = groupDim.y;
    const uint warpIndex = pxgWgUniform(groupThreadId.y);

    const uint nbWarpsRequired = pxgWgUniform(pxgArenaU(totalNumPairs));

    const uint totalNumWarps = gridBlocks * numWarpPerBlock;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint pos = pxgNpBinarySearchU32Wgsl(startIndices, numTests, workIndex);

            const uint startIndex = pxgArenaU(startIndices + pos * 4u);

            PxgShapeWgsl particleShape;
            PxgShapeWgsl rigidShape;
            uint particleCacheRef;
            uint rigidCacheRef;
            pxgDefLoadShapePairWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, pos,
                shapes, particleShape, particleCacheRef, rigidShape, rigidCacheRef);

            const uint particleSystemId = particleShape.particleOrSoftbodyId;

            const PxgPsCvxParticleSystemWgsl ss_particleSystem =
                pxgArenaLdPxgPsCvxParticleSystemWgsl(particleSystems + particleSystemId * 608u);

            if (pxgWgUniformB(ss_particleSystem.mMaxDiffuseParticles == 0u))
                return;

            const float cDistance = pxgArenaF(contactDistance + particleCacheRef * 4u) +
                pxgArenaF(contactDistance + rigidCacheRef * 4u);
            const float restDistance = pxgArenaF(restDistances + pos * 4u);

            const PxgBounds3 bound0 = pxgArenaLdBounds3(bounds + particleCacheRef * 24u);
            const PxgBounds3 bound1 = pxgArenaLdBounds3(bounds + rigidCacheRef * 24u);

            PxgBounds3 overlapBound = pxgPartCombine(bound0, bound1);
            overlapBound = pxgPartBoundsFattenFast(overlapBound, cDistance);

            const float cellWidth = ss_particleSystem.mGridCellWidth;
            const uint3 wrappedGridSize = uint3(ss_particleSystem.mGridSizeX,
                ss_particleSystem.mGridSizeY, ss_particleSystem.mGridSizeZ);

            const uint offset = workIndex - startIndex;
            const uint gridHash =
                pxgPartCalcGridHashInBounds(overlapBound, cellWidth, offset, wrappedGridSize);

            pxgPsCvxConvexDiffuseCollisionWgsl(isTGS != 0u, gridHash, rigidShape, particleShape,
                rigidCacheRef, particleCacheRef, transformCache, particleSystems, particleSystemId, cDistance,
                restDistance, materials, workIndex, shapeToRigidRemapTable, warpIndex,
                ss_particleSystem);
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void ps_convexDiffuseCollisionLaunch(
    uint isTGS,
    uint numTests,
    float toleranceLength,
    uint cmInputs,
    uint shapes,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint restDistances,
    uint materials,
    uint startIndices,
    uint totalNumPairs,
    uint particleSystems,
    uint shapeToRigidRemapTable,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 8u) ? groupDim.y : 8u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        ps_convexDiffuseCollisionLaunch_WarpBodyWgsl(isTGS, numTests, toleranceLength, cmInputs, shapes, transformCache, bounds, contactDistance, restDistances, materials, startIndices, totalNumPairs, particleSystems, shapeToRigidRemapTable, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
#endif


#endif
