// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/softbodyPrimitives.cu: the
// tetrahedron/primitive, particle/tetrahedron and cloth-vertex/tetrahedron
// contact-generation cores plus their three launch kernels.
//
// The device layers these kernels sit on are already ported and are included
// read-only: `tetPrimitivesCollide2` + `PxgFEMContactWriter` +
// `deformableElementFilter.cuh` (`pxg_np_convextri.slang`), `gjk.cuh` /
// `epa.cuh` (`pxg_np_gjk.slang`) and `GuDistancePointTetrahedron.h`
// (`pxg_np_deformable.slang`).
//
// Portability notes:
//   * `__syncwarp()` is an execution barrier, not a fence. The per-warp
//     scratch handoff (tetrahedron indices, then the four vertices) uses
//     `AllMemoryBarrierWithWaveSync()`, which emits `__syncwarp()` for CUDA
//     and `OpControlBarrier` with Subgroup scope for SPIR-V.
//   * `sbTetDataScratch` holds device pointers, which SPIR-V rejects inside
//     `groupshared` (`error[E58003]`); the port stores the two addresses as
//     `uint64_t` and casts at the use site.
//   * `PxgParticleSystem` is re-declared locally as
//     `PxgSbPrimParticleSystem` (only the `mSortedPositions_InvMass` prefix is
//     read) so this translation unit can be merged by inclusion or linked
//     side by side with `pxg_np_particle.slang`.
//   * `prepareVertices` (`cudaNpCommon.h`) is ported here as
//     `pxgSbPrimPrepareVertices`; it is the only helper of the three cores
//     that no other translation unit provides.

#ifndef PXG_NP_SBPRIM_A_SLANG_H
#define PXG_NP_SBPRIM_A_SLANG_H

#include "pxg_np_convextri.slang"

static const uint PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK = 2u;

// PxGpuParticleSystem prefix (PxParticleGpu.h). `sbParticleCollision` only
// reads the sorted position buffer, so the mirror stops there.
struct PxgSbPrimParticleSystem
{
    float4* mUnsortedPositions_InvMass;
    float4* mUnsortedVelocities;
    uint* mUnsortedPhaseArray;
    float4* mSortedPositions_InvMass;
};

// Per-warp scratch. `groupshared` arrays are file scope in Slang, so the two
// pointers the reference keeps in `sbTetDataScratch` are stored as addresses
// (SPIR-V rejects device pointers inside `groupshared`).
struct PxgSbPrimTetDataScratch
{
    uint64_t tetmeshVerts;
    uint64_t tetmeshTetIndices;
};

groupshared PxgSbPrimTetDataScratch pxgSbPrimTetData[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];
groupshared PxgEpaScratch pxgSbPrimEpaScratch[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];
groupshared PxgTetCollideScratch pxgSbPrimTetScratch[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];

struct PxgSbPrimGjkBuffersA : IPxgEpaBuffers
{
    uint warpIndex;

    PxgVec3 getVA(uint i) { return pxgSbPrimTetScratch[warpIndex].vA[i]; }
    PxgVec3 getVB(uint i) { return pxgSbPrimTetScratch[warpIndex].vB[i]; }

    uint getCacheSize() { return pxgSbPrimTetScratch[warpIndex].cachedData.size; }
    void setCacheSize(uint s) { pxgSbPrimTetScratch[warpIndex].cachedData.size = s; }
    PxgSchlockCachedVertex getCacheVertex(uint i)
    {
        return pxgSbPrimTetScratch[warpIndex].cachedData.vertices[i];
    }
    void setCacheVertex(uint i, PxgSchlockCachedVertex v)
    {
        pxgSbPrimTetScratch[warpIndex].cachedData.vertices[i] = v;
    }
    void setCacheNormal(uint i, PxgVec3 n)
    {
        pxgSbPrimTetScratch[warpIndex].cachedData.normals[i] = n;
    }
    void setCacheNormalD(uint i, float d)
    {
        pxgSbPrimTetScratch[warpIndex].cachedData.normalsD[i] = d;
    }
    float loadCacheFloat(uint idx)
    {
        return pxgSchlockCachedDataGetFloat(pxgSbPrimTetScratch[warpIndex].cachedData, idx);
    }

    void setOutputDirection(PxgVec3 dir)
    {
        pxgSbPrimTetScratch[warpIndex].gjkOutput.direction = dir;
    }
    void setOutputBounds(float lowerBound, float upperBound)
    {
        pxgSbPrimTetScratch[warpIndex].gjkOutput.lowerBound = lowerBound;
        pxgSbPrimTetScratch[warpIndex].gjkOutput.upperBound = upperBound;
    }
    void setOutputDegenerate(uint8_t degenerate)
    {
        pxgSbPrimTetScratch[warpIndex].gjkOutput.degenerate = degenerate;
    }
    void setOutputClosestPointDir(PxgVec3 dir)
    {
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointDir = dir;
    }
    void setOutputClosestPoints(PxgVec3 a, PxgVec3 b)
    {
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA = a;
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB = b;
    }
    PxgVec3 getOutputDirection() { return pxgSbPrimTetScratch[warpIndex].gjkOutput.direction; }
    PxgVec3 getOutputClosestPointDir()
    {
        return pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointDir;
    }
    bool isOutputDegenerate() { return pxgSbPrimTetScratch[warpIndex].gjkOutput.degenerate != 0u; }

    PxgVec3 getEpaVertex(uint i) { return pxgSbPrimEpaScratch[warpIndex].vertices[i]; }
    void setEpaVertex(uint i, PxgVec3 v) { pxgSbPrimEpaScratch[warpIndex].vertices[i] = v; }
    uint16_t getEpaIndex(uint i) { return pxgSbPrimEpaScratch[warpIndex].indices[i]; }
    void setEpaIndex(uint i, uint16_t idx) { pxgSbPrimEpaScratch[warpIndex].indices[i] = idx; }
    PxgVec3 getEpaBestDir() { return pxgSbPrimEpaScratch[warpIndex].bestDir; }
    void setEpaBestDir(PxgVec3 d) { pxgSbPrimEpaScratch[warpIndex].bestDir = d; }
    uint8_t getEpaLoop(uint i) { return pxgSbPrimEpaScratch[warpIndex].loop[i]; }
    void setEpaLoop(uint i, uint8_t v) { pxgSbPrimEpaScratch[warpIndex].loop[i] = v; }
    uint8_t getEpaEdge(uint i) { return pxgSbPrimEpaScratch[warpIndex].edges[i]; }
    void setEpaEdge(uint i, uint8_t v) { pxgSbPrimEpaScratch[warpIndex].edges[i] = v; }
    uint8_t getEpaNext(uint i) { return pxgSbPrimEpaScratch[warpIndex].next[i]; }
    void setEpaNext(uint i, uint8_t v) { pxgSbPrimEpaScratch[warpIndex].next[i] = v; }
};

// ---------------------------------------------------------------------------
// cudaNpCommon.h: prepareVertices

#if !PXG_WGSL
void pxgSbPrimPrepareVertices(PxgTransform transf, PxgVec3 scale, PxgQuat rot,
    uint nbHullVertices, float4* pVertices, uint warpIndex, uint idxInWarp)
{
    for (uint i = idxInWarp; i < nbHullVertices; i += PXG_WARP_SIZE)
    {
        const float4 f = pVertices[i];
        pxgSbPrimTetScratch[warpIndex].vA[i] = pxgTransformPoint(transf,
            pxgVertex2Shape(pxgVec3(f.x, f.y, f.z), scale, rot));
    }
}
#endif

// ---------------------------------------------------------------------------
// computeInnerSphere

float pxgSbPrimComputeInnerSphere(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2, PxgVec3 v3,
    out PxgVec3 tetCenter)
{
    const PxgVec3 center = (v0 + v1 + v2 + v3) * 0.25f;
    tetCenter = center;

    // 0 2 1
    PxgVec3 n = pxgNormalized(pxgCross(v2 - v0, v1 - v0));
    float innerSphere = abs(pxgDot(center - v0, n));

    // 1 2 3
    n = pxgNormalized(pxgCross(v2 - v1, v3 - v1));
    float d = pxgDot(center - v1, n);
    innerSphere = min(abs(d), innerSphere);

    // 0 1 3
    n = pxgNormalized(pxgCross(v1 - v0, v3 - v0));
    d = pxgDot(center - v0, n);
    innerSphere = min(abs(d), innerSphere);

    // 0 3 2
    n = pxgNormalized(pxgCross(v3 - v0, v2 - v0));
    d = pxgDot(center - v0, n);
    innerSphere = min(abs(d), innerSphere);

    return innerSphere;
}

float pxgSbPrimComputeInnerSphereWarp(float v, out PxgVec3 tetCenter)
{
    // 12 threads hold the value but the full mask is used.
    const PxgVec3 v0 = pxgVec3(pxgShfl(v, 0u), pxgShfl(v, 1u), pxgShfl(v, 2u));
    const PxgVec3 v1 = pxgVec3(pxgShfl(v, 3u), pxgShfl(v, 4u), pxgShfl(v, 5u));
    const PxgVec3 v2 = pxgVec3(pxgShfl(v, 6u), pxgShfl(v, 7u), pxgShfl(v, 8u));
    const PxgVec3 v3 = pxgVec3(pxgShfl(v, 9u), pxgShfl(v, 10u), pxgShfl(v, 11u));

    return pxgSbPrimComputeInnerSphere(v0, v1, v2, v3, tetCenter);
}

// ---------------------------------------------------------------------------
// tetPlaneCollide

#if !PXG_WGSL
void pxgSbPrimTetPlaneCollide(uint warpIndex, uint64_t rigidId,
    uint softbodyId, uint tetrahedronIdx, PxgTransform planeTransform, float contactDist,
    float restDist, PxgFEMContactWriter* writer, uint rigidBodyMaterialId, uint idxInWarp)
{
    bool intersect = false;
    PxgVec3 worldPoint = pxgVec3Zero();
    PxgVec3 worldNormal = pxgVec3Zero();
    float pen = 0.f;

    // A tetrahedron has 4 points.
    if (idxInWarp < 4u)
    {
        const PxgVec3 pWorld = pxgSbPrimTetScratch[warpIndex].vB[idxInWarp];
        const PxgVec3 pInPlaneSpace = pxgTransformInvPoint(planeTransform, pWorld);

        if (contactDist >= pInPlaneSpace.x)
        {
            intersect = true;

            worldPoint = pWorld;
            // Get the plane normal.
            worldNormal = pxgQuatGetBasisVector0(planeTransform.q);

            pen = pInPlaneSpace.x;
        }
    }

    const uint index = pxgDefGlobalScanExclusiveSingleWarp(intersect, writer->totalContactCount);

    if (intersect && index < writer->maxNumContacts)
    {
        const uint64_t pairInd0 = rigidId;
        const uint32_t pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

        pxgFemWriteRigidVsDeformableContactNoBarycentric(writer, index,
            float4(worldPoint.x, worldPoint.y, worldPoint.z, restDist),
            float4(worldNormal.x, worldNormal.y, worldNormal.z, pen), pairInd0, pairInd1, rigidId,
            rigidBodyMaterialId);
    }
}
#endif

// ---------------------------------------------------------------------------
// writeContactNoBarycentricFullWarp

#if !PXG_WGSL
void pxgSbPrimWriteContactNoBarycentricFullWarp(PxgFEMContactWriter* writer, bool intersect,
    PxgVec3 closestPointA, PxgVec3 closestPointB, float penOffset, PxgVec3 normal,
    bool flipOutputNormal, float restDist, uint64_t pairInd0, uint32_t pairInd1,
    uint rigidBodyMaterialId, uint idxInWarp)
{
    int32_t index = int32_t(0xffffffffu);
    if (idxInWarp == 0u && intersect)
    {
        index = int32_t(pxgAtomicAddU32(writer->totalContactCount, 1u));

        if (index >= int32_t(writer->maxNumContacts))
            index = int32_t(0xffffffffu);
    }

    index = int32_t(pxgShfl(uint(index), 0u));

    float witnessA = 0.f;
    float witnessB = 0.f;
    float normalC = 0.f;
    if (idxInWarp < 3u)
    {
        witnessA = pxgGetVec3Comp(closestPointA, idxInWarp);
        witnessB = pxgGetVec3Comp(closestPointB, idxInWarp);
        normalC = pxgGetVec3Comp(normal, idxInWarp);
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
        writer->contactByX[index] = pairInd0; // rigidId
        writer->tempContactByX[index] = uint(pairInd0 & 0xffffffffull);

        writer->contactIndexSortedByX[index] = uint(index);

        writer->outPoint[index] = outPoint;
        writer->outNormalPen[index] = outNormalPen;

        if (idxInWarp == 0u)
        {
            PxgFemOtherContactInfo* ptr = &writer->outContactInfo[index];
            ptr->pairInd0 = pairInd0;
            ptr->pairInd1 = pairInd1;
            ptr->rigidMatInd_isInCollision =
                (ptr->rigidMatInd_isInCollision & 0x80000000u) |
                (rigidBodyMaterialId & 0x7fffffffu);
            ptr->rigidMatInd_isInCollision &= ~0x80000000u;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sbPrimitiveCollision

#if !PXG_WGSL
bool pxgSbPrimTetBoxFaceContacts(uint warpIndex, PxgTransform pose, PxgVec3 halfExt,
    uint64_t rigidId, uint softbodyId, uint tetrahedronIdx, float distance, float rest,
    PxgFEMContactWriter* writer, uint material, uint idxInWarp)
{
    const PxgVec3 p = idxInWarp < 4u ? pxgSbPrimTetScratch[warpIndex].vB[idxInWarp] : pxgVec3Zero();
    const PxgVec3 q = pxgTransformInvPoint(pose, p);
    const float maxHalf = max(halfExt.x, max(halfExt.y, halfExt.z));
    const float eps = 16.f * 1.192092896e-07f * (1.f + maxHalf);
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        const uint u = (axis + 1u) % 3u;
        const uint v = (axis + 2u) % 3u;
        const float qu = pxgGetVec3Comp(q, u);
        const float qv = pxgGetVec3Comp(q, v);
        const float qa = pxgGetVec3Comp(q, axis);
        const float hu = pxgGetVec3Comp(halfExt, u);
        const float hv = pxgGetVec3Comp(halfExt, v);
        const float ha = pxgGetVec3Comp(halfExt, axis);
        const bool inside = (abs(qu) <= hu) && (abs(qv) <= hv);
        const float qLane = (idxInWarp < 4u) ? qa : 0.f;
        const float qSum = pxgShfl(qLane, 0u) + pxgShfl(qLane, 1u) + pxgShfl(qLane, 2u) + pxgShfl(qLane, 3u);
        const float side = (qSum >= 0.f) ? 1.f : -1.f;
        const float gap = side * qa - ha;
        const float gLane = (idxInWarp < 4u) ? gap : -3.402823466e+38f;
        const float maxGap = max(max(pxgShfl(gLane, 0u), pxgShfl(gLane, 1u)), max(pxgShfl(gLane, 2u), pxgShfl(gLane, 3u)));
        const float latMargin = min(hu - abs(qu), hv - abs(qv));
        const bool validGap = (gap >= -eps) || (maxGap > 0.f && (-gap) < min(0.5f * ha, latMargin));
        if (!pxgAll(idxInWarp >= 4u || (inside && validGap)))
            continue;
        const bool active = (idxInWarp < 4u) && (gap <= distance);
        const uint index = pxgDefGlobalScanExclusiveSingleWarp(active, writer->totalContactCount);
        if (active && index < writer->maxNumContacts)
        {
            PxgVec3 localN = pxgVec3Zero();
            if (axis == 0u) localN.x = side;
            else if (axis == 1u) localN.y = side;
            else localN.z = side;
            const PxgVec3 n = pxgQuatRotate(pose.q, localN);
            const uint32_t pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);
            pxgFemWriteRigidVsDeformableContactNoBarycentric(writer, index,
                float4(p.x, p.y, p.z, rest), float4(n.x, n.y, n.z, gap),
                rigidId, pairInd1, rigidId, material);
        }
        return true;
    }
    return false;
}

void pxgSbPrimitiveCollision(uint globalWarpIndex, float toleranceLength,
    PxgContactManagerInput* cmInputs, uint4 curPair, PxsCachedTransform* transformCache,
    float* contactDistance, float* restDistance, PxgShape* gpuShapes, PxgSoftBody* softbodies,
    PxgNodeIndex* shapeToRigidRemapTable, uint warpIndex, PxgRigidFilterPair* pairs,
    uint nbPairs, bool vertexManifold, PxgFEMContactWriter* writer, uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronIdx = curPair.y;

    PxgShape softbodyShape;
    PxgShape rigidShape;
    uint softbodyCacheRef;
    uint rigidCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        softbodyShape, softbodyCacheRef, rigidShape, rigidCacheRef);

    const uint rigidType = rigidShape.type;

    PxsCachedTransform rigidTransformCache;
    pxgCachedTransformReadWarp(rigidTransformCache, transformCache + rigidCacheRef);

    const float cDistance = contactDistance[softbodyCacheRef] + contactDistance[rigidCacheRef];
    const float restDist = restDistance[cmIdx];

    const uint64_t rigidId = shapeToRigidRemapTable[rigidCacheRef].mInd;
    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    PxgSoftBody* softbody = &softbodies[softbodyId];

    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

    // If the tetrahedron is in the attachment list, no contact is generated
    // between the rigid body and the tetrahedron.
    if (pxgCvxFilterFindRigid(pairs, nbPairs, rigidId, softBodyMask))
        return;

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetData[warpIndex].tetmeshVerts = uint64_t(softbody->mPosition_InvMass);
        pxgSbPrimTetData[warpIndex].tetmeshTetIndices = uint64_t(softbody->mTetIndices);
    }

    AllMemoryBarrierWithWaveSync();

    uint4 tetIdx = ((uint4*)pxgSbPrimTetData[warpIndex].tetmeshTetIndices)[tetrahedronIdx];

    float v = 0.f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = elemId == 0u ? tetIdx.x
            : (elemId == 1u ? tetIdx.y : (elemId == 2u ? tetIdx.z : tetIdx.w));

        const float4 v4 = ((float4*)pxgSbPrimTetData[warpIndex].tetmeshVerts)[index];

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vB[idxInWarp] = tetVert;

    AllMemoryBarrierWithWaveSync();

    if (vertexManifold && rigidType == PXG_GEOMETRY_BOX &&
        pxgSbPrimTetBoxFaceContacts(warpIndex, rigidTransformCache.transform, rigidShape.scale.scale, rigidId,
            softbodyId, tetrahedronIdx, cDistance, restDist, writer, rigidShape.materialIndex, idxInWarp))
        return;

    if (pxgWgUniformB(rigidType == PXG_GEOMETRY_PLANE))
    {
        pxgSbPrimTetPlaneCollide(warpIndex, rigidId, softbodyId, tetrahedronIdx,
            rigidTransformCache.transform, cDistance, restDist, writer,
            rigidShape.materialIndex, idxInWarp);
    }
    else
    {
        PxgVec3 tetCenter;
        const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

        const uint64_t hullPtr = rigidShape.hullOrMeshPtr;
        uint8_t* convexPtr = (uint8_t*)hullPtr + sizeof(float4);

        const PxgMeshScale rigidScale = rigidShape.scale;

        float radius = 0.f;
        if (rigidType == PXG_GEOMETRY_SPHERE || rigidType == PXG_GEOMETRY_CAPSULE)
            radius = rigidScale.scale.y;

        if (idxInWarp == 0u)
        {
            if (rigidType == PXG_GEOMETRY_SPHERE)
            {
                pxgSbPrimTetScratch[warpIndex].nbVertices0 = 1u;
                pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = 0.f;
                pxgSbPrimTetScratch[warpIndex].vA[0] = rigidTransformCache.transform.p;

                pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance + rigidScale.scale.x;
            }
            else if (rigidType == PXG_GEOMETRY_CAPSULE)
            {
                pxgSbPrimTetScratch[warpIndex].nbVertices0 = 2u;
                pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = 0.f;
                const PxgVec3 xHalfHeight = pxgVec3(rigidScale.scale.x, 0.f, 0.f);
                const PxgVec3 wHalfHeight = pxgQuatRotate(rigidTransformCache.transform.q, xHalfHeight);
                pxgSbPrimTetScratch[warpIndex].vA[0] = rigidTransformCache.transform.p + wHalfHeight;
                pxgSbPrimTetScratch[warpIndex].vA[1] = rigidTransformCache.transform.p - wHalfHeight;

                pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance + rigidScale.scale.y;
            }
            else
            {
                const float4 extents = *((float4*)(convexPtr + sizeof(uint4)));
                const uint4 tmp = *((uint4*)convexPtr);
                const uint polyData0_NbEdgesNbHullVerticesNbPolygons = tmp.x;

                pxgSbPrimTetScratch[warpIndex].nbVertices0 =
                    uint8_t(pxgCvxGetNbVerts(polyData0_NbEdgesNbHullVerticesNbPolygons));

                float minimumScale = 1.f;
                if (rigidType == PXG_GEOMETRY_BOX)
                {
                    minimumScale = min(rigidScale.scale.x, rigidScale.scale.y);
                    minimumScale = min(rigidScale.scale.z, minimumScale);
                }
                pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = extents.w * minimumScale;

                pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;
            }

            pxgSbPrimTetScratch[warpIndex].scale0 = rigidScale.scale;
            pxgSbPrimTetScratch[warpIndex].rot0 = rigidScale.rotation;

            // Tetrahedron data.
            pxgSbPrimTetScratch[warpIndex].nbVertices1 = 4u;
            pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = innerSphere;
            pxgSbPrimTetScratch[warpIndex].searchDir = rigidTransformCache.transform.p - tetCenter;

            pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
        }

        // pxgSbPrimTetScratch[warpIndex].nbVertices0 is written above and read below.
        AllMemoryBarrierWithWaveSync();

        if (rigidType == PXG_GEOMETRY_CONVEXMESH || rigidType == PXG_GEOMETRY_BOX)
        {
            float4* pVertices0 =
                (float4*)(convexPtr + sizeof(uint4) + sizeof(float4));

            pxgSbPrimPrepareVertices(rigidTransformCache.transform, rigidScale.scale,
                rigidScale.rotation, uint(pxgSbPrimTetScratch[warpIndex].nbVertices0), pVertices0,
                warpIndex, idxInWarp);
        }

        AllMemoryBarrierWithWaveSync();

        PxgSbPrimGjkBuffersA sbCtx;
        sbCtx.warpIndex = warpIndex;
        const uint result = pxgTetPrimitivesCollide2(sbCtx,
            pxgSbPrimTetScratch[warpIndex].searchDir, pxgSbPrimTetScratch[warpIndex].contactDistance,
            pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
            pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
            uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
            uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

        const bool intersect = (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);

        const uint64_t pairInd0 = rigidId;
        const uint32_t pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

        pxgSbPrimWriteContactNoBarycentricFullWarp(writer, intersect,
            pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA,
            pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, -radius,
            pxgSbPrimTetScratch[warpIndex].gjkOutput.direction, false, restDist, pairInd0, pairInd1,
            rigidShape.materialIndex, idxInWarp);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_primitiveContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint stackSizeBytes,
    PxgRigidFilterPair* softBodyRigidPairs,
    uint numSoftBodyRigidPairs,
    uint* stackSizeNeededOnDevice,
    bool vertexManifold,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIndex = groupThreadId.y;

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    const uint stackSize = stackSizeBytes / uint(sizeof(uint4));
    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    uint4* pairs = (uint4*)stackPtr;
    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pairs[i];
        pxgSbPrimitiveCollision(i, tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, restDistance, gpuShapes, softbodies, shapeToRigidRemapTable,
            warpIndex, softBodyRigidPairs, numSoftBodyRigidPairs, vertexManifold, &writer, groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
    {
        InterlockedMax(stackSizeNeededOnDevice[0], numMidphasePairsFound * uint(sizeof(uint4)));
    }
}
#endif

// ---------------------------------------------------------------------------
// PointOutsideOfPlane4 + closestPtTetrahedron

float4 pxgSbPrimPointOutsideOfPlane4(PxgVec3 p, PxgVec3 _a, PxgVec3 _b, PxgVec3 _c, PxgVec3 _d)
{
    const PxgVec3 ap = p - _a;
    const PxgVec3 ab = _b - _a;
    const PxgVec3 ac = _c - _a;
    const PxgVec3 ad = _d - _a;

    const PxgVec3 v0 = pxgCross(ab, ac);
    const float signa0 = pxgDot(v0, ap);
    const float signd0 = pxgDot(v0, ad);

    const PxgVec3 v1 = pxgCross(ac, ad);
    const float signa1 = pxgDot(v1, ap);
    const float signd1 = pxgDot(v1, ab);

    const PxgVec3 v2 = pxgCross(ad, ab);
    const float signa2 = pxgDot(v2, ap);
    const float signd2 = pxgDot(v2, ac);

    const PxgVec3 bd = _d - _b;
    const PxgVec3 bc = _c - _b;

    const PxgVec3 v3 = pxgCross(bd, bc);
    const float signd3 = pxgDot(v3, p - _b);
    const float signa3 = pxgDot(v3, _a - _b);

    // If the combined sign distance is negative, p is outside of that face.
    return float4(signa0 * signd0, signa1 * signd1, signa2 * signd2, signa3 * signd3);
}

// Closest point between a query point p and a tetrahedron.
void pxgSbPrimClosestPtTetrahedron(PxgVec3 point, uint8_t hint, PxgVec3 a, PxgVec3 b, PxgVec3 c,
    PxgVec3 d, inout PxgVec3 normal, inout PxgVec3 closestP, inout float sqDist)
{
    const PxgVec3 ac = c - a;
    const PxgVec3 ab = b - a;
    const PxgVec3 ad = d - a;

    if ((hint & 1u) != 0u) // 0111
    {
        const PxgVec3 tPoint = pxgDefClosestPtPointTriangle2(point, a, b, c, ab, ac);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(ac, ab));
            if (pxgDot(ad, normal) < 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }

    if ((hint & 2u) != 0u) // 1011
    {
        const PxgVec3 tPoint = pxgDefClosestPtPointTriangle2(point, a, b, d, ab, ad);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(ab, ad));
            if (pxgDot(ac, normal) < 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }

    if ((hint & 4u) != 0u) // 1101
    {
        const PxgVec3 tPoint = pxgDefClosestPtPointTriangle2(point, a, c, d, ac, ad);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(ac, ad));
            if (pxgDot(ab, normal) < 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }

    if ((hint & 8u) != 0u) // 1110
    {
        const PxgVec3 bd = d - b;
        const PxgVec3 bc = c - b;
        const PxgVec3 tPoint = pxgDefClosestPtPointTriangle2(point, b, c, d, bc, bd);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(bc, bd));
            if (pxgDot(ab, normal) > 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }
}

// ---------------------------------------------------------------------------
// sbParticleCollision

#if !PXG_WGSL
void pxgSbParticleCollision(float toleranceLength, PxgContactManagerInput* cmInputs, uint4 curPair,
    PxsCachedTransform* transformCache, float* contactDistance, float* restDistances,
    PxgShape* gpuShapes, PxgSbPrimParticleSystem* particleSystems, PxgSoftBody* softbodies,
    PxgFEMContactWriter* writer)
{
    const uint cmIdx = curPair.x;
    const uint particleIndex = curPair.y;
    const uint tetrahedronIdx = curPair.z;

    PxgShape particleShape;
    PxgShape softbodyShape;
    uint particleCacheRef;
    uint softbodyCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TETRAHEDRONMESH, cmInputs, cmIdx,
        gpuShapes, particleShape, particleCacheRef, softbodyShape, softbodyCacheRef);

    const float cDistance = contactDistance[particleCacheRef] + contactDistance[softbodyCacheRef];
    const float restDistance = restDistances[cmIdx];

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    PxgSoftBody* softbody = &softbodies[softbodyId];

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    PxgSbPrimParticleSystem* particleSystem = &particleSystems[particleSystemId];

    float4* sortedPose = particleSystem->mSortedPositions_InvMass;

    float4* tetmeshVerts = softbody->mPosition_InvMass;

    const uint4 tetIdx = softbody->mTetIndices[tetrahedronIdx];

    const uint8_t surfaceMask = softbody->mTetMeshSurfaceHint[tetrahedronIdx];

    if (surfaceMask == 0u)
        return;

    const float4 a_ = tetmeshVerts[tetIdx.x];
    const float4 b_ = tetmeshVerts[tetIdx.y];
    const float4 c_ = tetmeshVerts[tetIdx.z];
    const float4 d_ = tetmeshVerts[tetIdx.w];

    const PxgVec3 a = pxgVec3(a_.x, a_.y, a_.z);
    const PxgVec3 b = pxgVec3(b_.x, b_.y, b_.z);
    const PxgVec3 c = pxgVec3(c_.x, c_.y, c_.z);
    const PxgVec3 d = pxgVec3(d_.x, d_.y, d_.z);

    const float4 p_ = sortedPose[particleIndex];

    const PxgVec3 p = pxgVec3(p_.x, p_.y, p_.z);

    const float4 result = pxgSbPrimPointOutsideOfPlane4(p, a, b, c, d);

    float4 tBarycentric;
    PxgVec3 closestP = pxgVec3Zero();
    PxgVec3 n2 = pxgVec3Zero();
    float sqDist = PXG_MAX_REAL;
    pxgSbPrimClosestPtTetrahedron(p, surfaceMask, a, b, c, d, n2, closestP, sqDist);

    pxgDefComputeTetBarycentric(a, b, c, d, closestP, tBarycentric, 1e-5f);

    PxgVec3 n = -(p - closestP);

    float pen;

    // p is inside the tetrahedron.
    if (result.x >= 0.f && result.y >= 0.f && result.z >= 0.f && result.w >= 0.f)
    {
        pen = pxgDot(n, n2) - restDistance;
        n = n2;
    }
    else
    {
        const float sqContactDistance = cDistance * cDistance;

        if (sqDist > sqContactDistance)
            return;

        pen = pxgNormalizeDivide(n);
        if (sqDist < 1e-8f || pxgDot(n, n2) < 0.8f)
            n = n2;

        pen -= restDistance;
    }

    const int32_t index = int32_t(pxgAtomicAddU32(writer->totalContactCount, 1u));
    if (index >= int32_t(writer->maxNumContacts))
        return;

    {
        // First 32 bits for the particle system, second 32 bits for the particle index.
        const uint64_t compressedParticleIndex =
            (uint64_t(particleSystemId) << 32ull) | uint64_t(particleIndex);

        const uint64_t pairInd0 = compressedParticleIndex;
        const uint32_t pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

        pxgFemWriteContact(writer, uint(index), float4(p.x, p.y, p.z, 0.f),
            float4(n.x, n.y, n.z, pen), tBarycentric, pairInd0, pairInd1, compressedParticleIndex);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_psContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistances,
    PxgShape* gpuShapes,
    PxgSbPrimParticleSystem* particleSystems,
    PxgSoftBody* softbodies,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    uint4* pairs = (uint4*)stackPtr;

    const uint stackSize = stackSizeBytes / uint(sizeof(uint4));
    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    // Each thread does collision detection between a tetrahedron and a particle.
    for (uint i = globalThreadIdx; i < numPairs; i += gridBlocks * groupDim.x)
    {
        const uint4 curPair = pairs[i];

        pxgSbParticleCollision(tolerenceLength, cmInputs, curPair, transformCache, contactDistance,
            restDistances, gpuShapes, particleSystems, softbodies, &writer);
    }

    if (globalThreadIdx == 0u)
    {
        InterlockedMax(stackSizeNeededOnDevice[0], numMidphasePairsFound * uint(sizeof(uint4)));
    }
}
#endif

// ---------------------------------------------------------------------------
// sbClothVertCollision

#if !PXG_WGSL
void pxgSbClothVertCollision(float toleranceLength, PxgContactManagerInput* cmInputs, uint4 curPair,
    PxsCachedTransform* transformCache, float* contactDistance, PxgShape* gpuShapes,
    PxgFEMCloth* clothes, PxgSoftBody* softbodies, PxgNonRigidFilterPair* filterPairs,
    uint nbFilterPairs, PxgSoftBodyContactWriter* writer)
{
    const uint cmIdx = curPair.x;
    const uint particleIndex = curPair.y;
    const uint tetrahedronIdx = curPair.z;

    PxgShape softbodyShape;
    PxgShape clothShape;
    uint softbodyCacheRef;
    uint clothCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

    const float cDistance = contactDistance[softbodyCacheRef] + contactDistance[clothCacheRef];

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    PxgSoftBody* softbody = &softbodies[softbodyId];

    const uint clothId = clothShape.particleOrSoftbodyId;
    PxgFEMCloth* cloth = &clothes[clothId];

    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);
    const uint softBodyFullMask =
        pxgCvxEncodeSoftBodyIndex(softbodyId, PXG_MAX_NB_DEFORMABLE_VOLUME_TET);
    const uint clothMask = pxgCvxEncodeClothIndex(clothId, particleIndex);
    const uint clothFullMask = pxgCvxEncodeClothIndex(clothId, PXG_MAX_NB_DEFORMABLE_SURFACE_TRI);

    // If the cloth and soft body masks are in the filter pairs, no contact is
    // generated between the vertex and the tetrahedron.
    if (pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyFullMask, clothMask) ||
        pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyMask, clothFullMask) ||
        pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyMask, clothMask))
    {
        return;
    }

    float4* positions = cloth->mPosition_InvMass;

    const uint4 tetIdx = softbody->mTetIndices[tetrahedronIdx];
    float4* tetmeshVerts = softbody->mPosition_InvMass;

    const uint8_t surfaceMask = softbody->mTetMeshSurfaceHint[tetrahedronIdx];

    if (surfaceMask != 0u)
    {
        const float4 a_ = tetmeshVerts[tetIdx.x];
        const float4 b_ = tetmeshVerts[tetIdx.y];
        const float4 c_ = tetmeshVerts[tetIdx.z];
        const float4 d_ = tetmeshVerts[tetIdx.w];

        const PxgVec3 a = pxgVec3(a_.x, a_.y, a_.z);
        const PxgVec3 b = pxgVec3(b_.x, b_.y, b_.z);
        const PxgVec3 c = pxgVec3(c_.x, c_.y, c_.z);
        const PxgVec3 d = pxgVec3(d_.x, d_.y, d_.z);

        const float4 p_ = positions[particleIndex];

        const PxgVec3 p = pxgVec3(p_.x, p_.y, p_.z);

        const float4 result = pxgSbPrimPointOutsideOfPlane4(p, a, b, c, d);

        float4 tBarycentric;

        PxgVec3 closestP = pxgVec3Zero();
        PxgVec3 n2 = pxgVec3Zero();
        float sqDist = PXG_MAX_REAL;
        pxgSbPrimClosestPtTetrahedron(p, surfaceMask, a, b, c, d, n2, closestP, sqDist);

        pxgDefComputeTetBarycentric(a, b, c, d, closestP, tBarycentric, 1e-5f);

        PxgVec3 v = closestP - p;
        const float m = pxgNormalizeDivide(v);

        PxgVec3 n = pxgVec3Zero();
        float pen;
        const PxgVec3 contact = closestP;

        // p is inside the tetrahedron.
        if (result.x >= 0.f && result.y >= 0.f && result.z >= 0.f && result.w >= 0.f)
        {
            n = n2;
            pen = -m;
        }
        else
        {
            const float sqContactDistance = cDistance * cDistance;

            if (sqDist > sqContactDistance)
                return;

            pen = m;
            n = m > 1e-10f && pxgDot(v, n2) > 0.707f ? v : n2;
        }

        int32_t index = int32_t(0xffffffffu);
        // Write the contact if there is space left.
        {
            index = int32_t(pxgAtomicAddU32(writer->totalContactCount, 1u));
            if (index >= int32_t(writer->maxContacts))
                index = int32_t(0xffffffffu);
        }

        if (index != int32_t(0xffffffffu))
        {
            // First 8 bits for the soft body, second 24 bits for the tetrahedron index.
            const uint32_t pairInd0 = pxgCvxEncodeClothIndex(clothId, particleIndex);
            const uint32_t pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

            pxgSoftBodyWriteContact(writer, uint(index),
                float4(contact.x, contact.y, contact.z, 0.f), float4(n.x, n.y, n.z, pen),
                float4(0.f, 0.f, 0.f, 1.f), tBarycentric, pairInd0, pairInd1);
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_clothVertContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    PxgFEMCloth* clothes,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    PxgNonRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    uint* stackSizeNeededOnDevice,
    PxgSoftBodyContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    uint4* pairs = (uint4*)stackPtr;
    const uint stackSize = stackSizeBytes / uint(sizeof(uint4));

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    // Each thread does collision detection between a tetrahedron and a primitive.
    for (uint i = globalThreadIdx; i < numPairs; i += gridBlocks * groupDim.x)
    {
        const uint4 curPair = pairs[i];

        pxgSbClothVertCollision(tolerenceLength, cmInputs, curPair, transformCache, contactDistance,
            gpuShapes, clothes, softbodies, filterPairs, nbFilterPairs, &writer);
    }

    if (globalThreadIdx == 0u)
    {
        InterlockedMax(stackSizeNeededOnDevice[0], numMidphasePairsFound * uint(sizeof(uint4)));
    }
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// Arena-ABI variants of the softbody primitive contact-generation core.
//
// The launch kernels take a by-value `PxgFEMContactWriter` / `PxgSoftBodyContactWriter`,
// which carry `uint64_t` device pointers. WGSL has no 64-bit integers and the compute
// stage has no address-of operator, so the WGSL entry points take 32-bit arena byte
// offsets and the cores below read and write through the shared arena mirrors.

// Per-warp tetrahedron pointers, stored as arena byte offsets.
struct PxgSbPrimTetDataWgsl
{
    uint tetmeshVerts;
    uint tetmeshTetIndices;
};
groupshared PxgSbPrimTetDataWgsl pxgSbPrimTetDataWgsl[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];

// PxgSoftBodyContactWriter (7 fields, 56 B on a 64-bit host).
// PxgNonRigidFilterPair (16 B: uint64 index0 + uint index1 + uint index2).
// Rigid-vs-deformable, no barycentrics. Mirrors
// `pxgFemWriteRigidVsDeformableContactNoBarycentric` on `PxgFEMContactWriterWgsl`.
bool pxgSbPrimFemWriteRigidVsDeformableWgsl(PxgFEMContactWriterWgsl w, uint index, float4 contact,
    float4 normalPen, uint pairInd0Lo, uint pairInd0Hi, uint pairInd1, uint rigidBodyMaterialId)
{
    if (index >= w.maxNumContacts)
        return false;

    pxgArenaSetU(w.contactByX + index * 8u, pairInd0Lo);
    pxgArenaSetU(w.contactByX + index * 8u + 4u, pairInd0Hi);
    pxgArenaSetU(w.tempContactByX + index * 4u, pairInd0Lo);
    pxgArenaSetU(w.contactIndexSortedByX + index * 4u, index);

    pxgArenaStFloat4(w.outPoint + index * 16u, contact);
    pxgArenaStFloat4(w.outNormalPen + index * 16u, normalPen);

    pxgArenaSetU(w.outContactInfo + index * 16u, pairInd0Lo);
    pxgArenaSetU(w.outContactInfo + index * 16u + 4u, pairInd0Hi);
    pxgArenaSetU(w.outContactInfo + index * 16u + 8u, pairInd1);
    pxgArenaSetU(w.outContactInfo + index * 16u + 12u, rigidBodyMaterialId & 0x7fffffffu);

    return true;
}

// ---------------------------------------------------------------------------
// cudaNpCommon.h: prepareVertices, arena form.

void pxgSbPrimPrepareVerticesWgsl(PxgTransform transf, PxgVec3 scale, PxgQuat rot,
    uint nbHullVertices, uint pVertices, uint warpIndex, uint idxInWarp)
{
    for (uint i = idxInWarp; i < nbHullVertices; i += PXG_WARP_SIZE)
    {
        const float4 f = pxgArenaLdFloat4(pVertices + i * 16u);
        pxgSbPrimTetScratch[warpIndex].vA[i] = pxgTransformPoint(transf,
            pxgVertex2Shape(pxgVec3(f.x, f.y, f.z), scale, rot));
    }
}

// ---------------------------------------------------------------------------
// tetPlaneCollide, arena form.

void pxgSbPrimTetPlaneCollideWgsl(uint warpIndex, uint rigidIdLo, uint rigidIdHi, uint softbodyId,
    uint tetrahedronIdx, PxgTransform planeTransform, float contactDist, float restDist,
    PxgFEMContactWriterWgsl writer, uint rigidBodyMaterialId, uint idxInWarp)
{
    bool intersect = false;
    PxgVec3 worldPoint = pxgVec3Zero();
    PxgVec3 worldNormal = pxgVec3Zero();
    float pen = 0.f;

    if (idxInWarp < 4u)
    {
        const PxgVec3 pWorld = pxgSbPrimTetScratch[warpIndex].vB[idxInWarp];
        const PxgVec3 pInPlaneSpace = pxgTransformInvPoint(planeTransform, pWorld);

        if (contactDist >= pInPlaneSpace.x)
        {
            intersect = true;
            worldPoint = pWorld;
            worldNormal = pxgQuatGetBasisVector0(planeTransform.q);
            pen = pInPlaneSpace.x;
        }
    }

    const uint index = pxgDefGlobalScanExclusiveSingleWarpWgsl(intersect ? 1u : 0u,
        writer.totalContactCount);

    if (intersect && index < writer.maxNumContacts)
    {
        const uint pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);
        pxgSbPrimFemWriteRigidVsDeformableWgsl(writer, index,
            float4(worldPoint.x, worldPoint.y, worldPoint.z, restDist),
            float4(worldNormal.x, worldNormal.y, worldNormal.z, pen), rigidIdLo, rigidIdHi, pairInd1,
            rigidBodyMaterialId);
    }
}

// ---------------------------------------------------------------------------
// writeContactNoBarycentricFullWarp, arena form.

// ---------------------------------------------------------------------------
// sbPrimitiveCollision, arena form.

bool pxgSbPrimTetBoxFaceContactsWgsl(uint warpIndex, PxgTransform pose, PxgVec3 halfExt,
    uint rigidIdLo, uint rigidIdHi, uint softbodyId, uint tetrahedronIdx, float distance, float rest,
    PxgFEMContactWriterWgsl writer, uint material, uint idxInWarp)
{
    const PxgVec3 p = idxInWarp < 4u ? pxgSbPrimTetScratch[warpIndex].vB[idxInWarp] : pxgVec3Zero();
    const PxgVec3 q = pxgTransformInvPoint(pose, p);
    const float maxHalf = max(halfExt.x, max(halfExt.y, halfExt.z));
    const float eps = 16.f * 1.192092896e-07f * (1.f + maxHalf);
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        const uint u = (axis + 1u) % 3u;
        const uint v = (axis + 2u) % 3u;
        const float qu = pxgGetVec3Comp(q, u);
        const float qv = pxgGetVec3Comp(q, v);
        const float qa = pxgGetVec3Comp(q, axis);
        const float hu = pxgGetVec3Comp(halfExt, u);
        const float hv = pxgGetVec3Comp(halfExt, v);
        const float ha = pxgGetVec3Comp(halfExt, axis);
        const bool inside = (abs(qu) <= hu) && (abs(qv) <= hv);
        const float qLane = (idxInWarp < 4u) ? qa : 0.f;
        const float qSum = pxgShfl(qLane, 0u) + pxgShfl(qLane, 1u) + pxgShfl(qLane, 2u) + pxgShfl(qLane, 3u);
        const float side = (qSum >= 0.f) ? 1.f : -1.f;
        const float gap = side * qa - ha;
        const float gLane = (idxInWarp < 4u) ? gap : -3.402823466e+38f;
        const float maxGap = max(max(pxgShfl(gLane, 0u), pxgShfl(gLane, 1u)), max(pxgShfl(gLane, 2u), pxgShfl(gLane, 3u)));
        const float latMargin = min(hu - abs(qu), hv - abs(qv));
        const bool validGap = (gap >= -eps) || (maxGap > 0.f && (-gap) < min(0.5f * ha, latMargin));
        if (!pxgWgUniformB(pxgAll(idxInWarp >= 4u || (inside && validGap))))
            continue;
        const bool active = (idxInWarp < 4u) && (gap <= distance);
        const uint index = pxgDefGlobalScanExclusiveSingleWarpWgsl(active ? 1u : 0u, writer.totalContactCount);
        if (active && index < writer.maxNumContacts)
        {
            PxgVec3 localN = pxgVec3Zero();
            if (axis == 0u) localN.x = side;
            else if (axis == 1u) localN.y = side;
            else localN.z = side;
            const PxgVec3 n = pxgQuatRotate(pose.q, localN);
            const uint pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);
            pxgSbPrimFemWriteRigidVsDeformableWgsl(writer, index,
                float4(p.x, p.y, p.z, rest), float4(n.x, n.y, n.z, gap),
                rigidIdLo, rigidIdHi, pairInd1, material);
        }
        return true;
    }
    return false;
}

void pxgSbPrimitiveCollisionWgsl(uint globalWarpIndex, float toleranceLength, uint cmInputs,
    uint4 curPair, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes,
    uint softbodies, uint shapeToRigidRemapTable, uint warpIndex, uint pairs, uint nbPairs,
    bool vertexManifold, PxgFEMContactWriterWgsl writer, uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronIdx = curPair.y;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl rigidShape;
    uint softbodyCacheRef;
    uint rigidCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        softbodyShape, softbodyCacheRef, rigidShape, rigidCacheRef);

    const uint rigidType = rigidShape.type;

    const PxsCachedTransformWgsl rigidTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + rigidCacheRef * 32u);

    const float cDistance = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + rigidCacheRef * 4u);
    const float restDist = pxgArenaF(restDistance + cmIdx * 4u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u + 4u);
    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

    // If the tetrahedron is in the attachment list, no contact is generated.
    if (pxgWgUniformB(pxgCvxFilterFindRigidWgsl(pairs, nbPairs, rigidIdLo, rigidIdHi, softBodyMask)))
        return;

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetDataWgsl[warpIndex].tetmeshVerts = softbody.mPosition_InvMass;
        pxgSbPrimTetDataWgsl[warpIndex].tetmeshTetIndices = softbody.mTetIndices;
    }

    pxgWaveBarrier();

    const uint tetmeshTetIndices = pxgSbPrimTetDataWgsl[warpIndex].tetmeshTetIndices;
    const uint tetmeshVerts = pxgSbPrimTetDataWgsl[warpIndex].tetmeshVerts;
    const uint4 tetIdx = pxgArenaLdUint4(tetmeshTetIndices + tetrahedronIdx * 16u);

    float v = 0.f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = elemId == 0u ? tetIdx.x
            : (elemId == 1u ? tetIdx.y : (elemId == 2u ? tetIdx.z : tetIdx.w));

        const float4 v4 = pxgArenaLdFloat4(tetmeshVerts + index * 16u);

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vB[idxInWarp] = tetVert;

    pxgWaveBarrier();

    if (pxgWgUniformB(vertexManifold && rigidType == PXG_GEOMETRY_BOX) &&
        pxgSbPrimTetBoxFaceContactsWgsl(warpIndex, rigidTransformCache.transform, rigidShape.scale.scale,
            rigidIdLo, rigidIdHi, softbodyId, tetrahedronIdx, cDistance, restDist, writer,
            rigidShape.materialIndex, idxInWarp))
        return;

    if (pxgWgUniformB(rigidType == PXG_GEOMETRY_PLANE))
    {
        pxgSbPrimTetPlaneCollideWgsl(warpIndex, rigidIdLo, rigidIdHi, softbodyId, tetrahedronIdx,
            rigidTransformCache.transform, cDistance, restDist, writer, rigidShape.materialIndex,
            idxInWarp);
    }
    else
    {
        PxgVec3 tetCenter;
        const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

        const uint convexPtr = rigidShape.hullOrMeshPtrLo + 16u;

        const PxgMeshScale rigidScale = rigidShape.scale;

        float radius = 0.f;
        if (rigidType == PXG_GEOMETRY_SPHERE || rigidType == PXG_GEOMETRY_CAPSULE)
            radius = rigidScale.scale.y;

        if (idxInWarp == 0u)
        {
            if (rigidType == PXG_GEOMETRY_SPHERE)
            {
                pxgSbPrimTetScratch[warpIndex].nbVertices0 = 1u;
                pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = 0.f;
                pxgSbPrimTetScratch[warpIndex].vA[0] = rigidTransformCache.transform.p;

                pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance + rigidScale.scale.x;
            }
            else if (rigidType == PXG_GEOMETRY_CAPSULE)
            {
                pxgSbPrimTetScratch[warpIndex].nbVertices0 = 2u;
                pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = 0.f;
                const PxgVec3 xHalfHeight = pxgVec3(rigidScale.scale.x, 0.f, 0.f);
                const PxgVec3 wHalfHeight =
                    pxgQuatRotate(rigidTransformCache.transform.q, xHalfHeight);
                pxgSbPrimTetScratch[warpIndex].vA[0] =
                    rigidTransformCache.transform.p + wHalfHeight;
                pxgSbPrimTetScratch[warpIndex].vA[1] =
                    rigidTransformCache.transform.p - wHalfHeight;

                pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance + rigidScale.scale.y;
            }
            else
            {
                const float4 extents = pxgArenaLdFloat4(convexPtr + 16u);
                const uint4 tmp = pxgArenaLdUint4(convexPtr);
                const uint polyData0 = tmp.x;

                pxgSbPrimTetScratch[warpIndex].nbVertices0 = pxgCvxGetNbVerts(polyData0);

                float minimumScale = 1.f;
                if (rigidType == PXG_GEOMETRY_BOX)
                {
                    minimumScale = min(rigidScale.scale.x, rigidScale.scale.y);
                    minimumScale = min(rigidScale.scale.z, minimumScale);
                }
                pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = extents.w * minimumScale;

                pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;
            }

            pxgSbPrimTetScratch[warpIndex].scale0 = rigidScale.scale;
            pxgSbPrimTetScratch[warpIndex].rot0 = rigidScale.rotation;

            pxgSbPrimTetScratch[warpIndex].nbVertices1 = 4u;
            pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = innerSphere;
            pxgSbPrimTetScratch[warpIndex].searchDir =
                rigidTransformCache.transform.p - tetCenter;

            pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
        }

        pxgWaveBarrier();

        if (rigidType == PXG_GEOMETRY_CONVEXMESH || rigidType == PXG_GEOMETRY_BOX)
        {
            const uint pVertices0 = convexPtr + 32u;
            pxgSbPrimPrepareVerticesWgsl(rigidTransformCache.transform, rigidScale.scale,
                rigidScale.rotation, uint(pxgSbPrimTetScratch[warpIndex].nbVertices0), pVertices0,
                warpIndex, idxInWarp);
        }

        pxgWaveBarrier();

        PxgSbPrimGjkBuffersA sbCtx;
        sbCtx.warpIndex = warpIndex;
        const uint result = pxgTetPrimitivesCollide2(sbCtx,
            pxgSbPrimTetScratch[warpIndex].searchDir,
            pxgSbPrimTetScratch[warpIndex].contactDistance,
            pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
            pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
            uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
            uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

        const bool intersect =
            (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);

        const uint pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

        pxgSbPrimWriteContactNoBarycentricFullWarpWgsl(writer, intersect,
            pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA,
            pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, -radius,
            pxgSbPrimTetScratch[warpIndex].gjkOutput.direction, false, restDist, rigidIdLo, rigidIdHi,
            pairInd1, rigidShape.materialIndex, idxInWarp);
    }
}

void sb_primitiveContactGenLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint softbodies, uint shapeToRigidRemapTable, uint stackPtr, uint midphasePairsNum, uint stackSizeBytes, uint softBodyRigidPairs, uint numSoftBodyRigidPairs, uint stackSizeNeededOnDevice, uint vertexManifold, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint warpIndex = pxgWgUniform(groupThreadId.y);

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    const uint stackSize = stackSizeBytes / 16u;
    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);
        pxgSbPrimitiveCollisionWgsl(i, tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, restDistance, gpuShapes, softbodies, shapeToRigidRemapTable, warpIndex,
            softBodyRigidPairs, numSoftBodyRigidPairs, vertexManifold != 0u, writer, groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_primitiveContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint softbodies,
    uint shapeToRigidRemapTable,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeBytes,
    uint softBodyRigidPairs,
    uint numSoftBodyRigidPairs,
    uint stackSizeNeededOnDevice,
    uint vertexManifold,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        sb_primitiveContactGenLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, softbodies, shapeToRigidRemapTable, stackPtr, midphasePairsNum, stackSizeBytes, softBodyRigidPairs, numSoftBodyRigidPairs, stackSizeNeededOnDevice, vertexManifold, writer, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// sbParticleCollision, arena form.

void pxgSbParticleCollisionWgsl(float toleranceLength, uint cmInputs, uint4 curPair,
    uint transformCache, uint contactDistance, uint restDistances, uint gpuShapes,
    uint particleSystems, uint softbodies, PxgFEMContactWriterWgsl writer)
{
    const uint cmIdx = curPair.x;
    const uint particleIndex = curPair.y;
    const uint tetrahedronIdx = curPair.z;

    PxgShapeWgsl particleShape;
    PxgShapeWgsl softbodyShape;
    uint particleCacheRef;
    uint softbodyCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TETRAHEDRONMESH, cmInputs,
        cmIdx, gpuShapes, particleShape, particleCacheRef, softbodyShape, softbodyCacheRef);

    const float cDistance = pxgArenaF(contactDistance + particleCacheRef * 4u) +
        pxgArenaF(contactDistance + softbodyCacheRef * 4u);
    const float restDistance = pxgArenaF(restDistances + cmIdx * 4u);

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgDefParticleSystemWgsl particleSystem =
        pxgArenaLdDefParticleSystemWgsl(particleSystems + particleSystemId * 608u);

    const uint sortedPose = particleSystem.mSortedPositions_InvMass;

    const uint tetmeshVerts = softbody.mPosition_InvMass;

    const uint4 tetIdx = pxgArenaLdUint4(softbody.mTetIndices + tetrahedronIdx * 16u);

    const uint surfaceMask = pxgArenaLdU8(softbody.mTetMeshSurfaceHint + tetrahedronIdx);

    if (surfaceMask == 0u)
        return;

    const float4 a_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.x * 16u);
    const float4 b_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.y * 16u);
    const float4 c_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.z * 16u);
    const float4 d_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.w * 16u);

    const PxgVec3 a = pxgVec3(a_.x, a_.y, a_.z);
    const PxgVec3 b = pxgVec3(b_.x, b_.y, b_.z);
    const PxgVec3 c = pxgVec3(c_.x, c_.y, c_.z);
    const PxgVec3 d = pxgVec3(d_.x, d_.y, d_.z);

    const float4 p_ = pxgArenaLdFloat4(sortedPose + particleIndex * 16u);

    const PxgVec3 p = pxgVec3(p_.x, p_.y, p_.z);

    const float4 result = pxgSbPrimPointOutsideOfPlane4(p, a, b, c, d);

    float4 tBarycentric;
    PxgVec3 closestP = pxgVec3Zero();
    PxgVec3 n2 = pxgVec3Zero();
    float sqDist = PXG_MAX_REAL;
    pxgSbPrimClosestPtTetrahedron(p, surfaceMask, a, b, c, d, n2, closestP, sqDist);

    pxgDefComputeTetBarycentric(a, b, c, d, closestP, tBarycentric, 1e-5f);

    PxgVec3 n = -(p - closestP);

    float pen;

    // p is inside the tetrahedron.
    if (result.x >= 0.f && result.y >= 0.f && result.z >= 0.f && result.w >= 0.f)
    {
        pen = pxgDot(n, n2) - restDistance;
        n = n2;
    }
    else
    {
        const float sqContactDistance = cDistance * cDistance;

        if (sqDist > sqContactDistance)
            return;

        pen = pxgNormalizeDivide(n);
        if (sqDist < 1e-8f || pxgDot(n, n2) < 0.8f)
            n = n2;

        pen -= restDistance;
    }

    const int32_t index = int32_t(pxgAtomicAddU32Wgsl(writer.totalContactCount, 1u));
    if (index >= int32_t(writer.maxNumContacts))
        return;

    {
        const uint pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

        pxgFemWriteContactWgsl(writer, uint(index), float4(p.x, p.y, p.z, 0.f),
            float4(n.x, n.y, n.z, pen), tBarycentric, particleIndex, particleSystemId, pairInd1);
    }
}

[shader("compute")]
[numthreads(32, 2, 1)]
void sb_psContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistances,
    uint gpuShapes,
    uint particleSystems,
    uint softbodies,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    for (uint i = globalThreadIdx; i < numPairs; i += gridBlocks * groupDim.x)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        pxgSbParticleCollisionWgsl(tolerenceLength, cmInputs, curPair, transformCache, contactDistance,
            restDistances, gpuShapes, particleSystems, softbodies, writer);
    }

    if (globalThreadIdx == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

// ---------------------------------------------------------------------------
// sbClothVertCollision, arena form.

void pxgSbClothVertCollisionWgsl(float toleranceLength, uint cmInputs, uint4 curPair,
    uint transformCache, uint contactDistance, uint gpuShapes, uint clothes, uint softbodies,
    uint filterPairs, uint nbFilterPairs, PxgSoftBodyContactWriterWgsl writer)
{
    const uint cmIdx = curPair.x;
    const uint particleIndex = curPair.y;
    const uint tetrahedronIdx = curPair.z;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl clothShape;
    uint softbodyCacheRef;
    uint clothCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

    const float cDistance = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + clothCacheRef * 4u);

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);

    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);
    const uint softBodyFullMask =
        pxgCvxEncodeSoftBodyIndex(softbodyId, PXG_MAX_NB_DEFORMABLE_VOLUME_TET);
    const uint clothMask = pxgCvxEncodeClothIndex(clothId, particleIndex);
    const uint clothFullMask = pxgCvxEncodeClothIndex(clothId, PXG_MAX_NB_DEFORMABLE_SURFACE_TRI);

    // If the cloth and soft body masks are in the filter pairs, no contact is
    // generated between the vertex and the tetrahedron.
    if (pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyFullMask, clothMask) ||
        pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyMask, clothFullMask) ||
        pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyMask, clothMask))
    {
        return;
    }

    const uint positions = cloth.mPosition_InvMass;

    const uint4 tetIdx = pxgArenaLdUint4(softbody.mTetIndices + tetrahedronIdx * 16u);
    const uint tetmeshVerts = softbody.mPosition_InvMass;

    const uint surfaceMask = pxgArenaLdU8(softbody.mTetMeshSurfaceHint + tetrahedronIdx);

    if (surfaceMask != 0u)
    {
        const float4 a_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.x * 16u);
        const float4 b_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.y * 16u);
        const float4 c_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.z * 16u);
        const float4 d_ = pxgArenaLdFloat4(tetmeshVerts + tetIdx.w * 16u);

        const PxgVec3 a = pxgVec3(a_.x, a_.y, a_.z);
        const PxgVec3 b = pxgVec3(b_.x, b_.y, b_.z);
        const PxgVec3 c = pxgVec3(c_.x, c_.y, c_.z);
        const PxgVec3 d = pxgVec3(d_.x, d_.y, d_.z);

        const float4 p_ = pxgArenaLdFloat4(positions + particleIndex * 16u);

        const PxgVec3 p = pxgVec3(p_.x, p_.y, p_.z);

        const float4 result = pxgSbPrimPointOutsideOfPlane4(p, a, b, c, d);

        float4 tBarycentric;

        PxgVec3 closestP = pxgVec3Zero();
        PxgVec3 n2 = pxgVec3Zero();
        float sqDist = PXG_MAX_REAL;
        pxgSbPrimClosestPtTetrahedron(p, surfaceMask, a, b, c, d, n2, closestP, sqDist);

        pxgDefComputeTetBarycentric(a, b, c, d, closestP, tBarycentric, 1e-5f);

        PxgVec3 v = closestP - p;
        const float m = pxgNormalizeDivide(v);

        PxgVec3 n = pxgVec3Zero();
        float pen;
        const PxgVec3 contact = closestP;

        // p is inside the tetrahedron.
        if (result.x >= 0.f && result.y >= 0.f && result.z >= 0.f && result.w >= 0.f)
        {
            n = n2;
            pen = -m;
        }
        else
        {
            const float sqContactDistance = cDistance * cDistance;

            if (sqDist > sqContactDistance)
                return;

            pen = m;
            n = m > 1e-10f && pxgDot(v, n2) > 0.707f ? v : n2;
        }

        int32_t index = int32_t(pxgAtomicAddU32Wgsl(writer.totalContactCount, 1u));
        if (index >= int32_t(writer.maxContacts))
            index = int32_t(0xffffffffu);

        if (index != int32_t(0xffffffffu))
        {
            const uint pairInd0 = pxgCvxEncodeClothIndex(clothId, particleIndex);
            const uint pairInd1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronIdx);

            pxgSbPrimSoftBodyWriteContactWgsl(writer, uint(index),
                float4(contact.x, contact.y, contact.z, 0.f), float4(n.x, n.y, n.z, pen),
                float4(0.f, 0.f, 0.f, 1.f), tBarycentric, pairInd0, pairInd1);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_clothVertContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint softbodies,
    uint clothes,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint filterPairs,
    uint nbFilterPairs,
    uint stackSizeNeededOnDevice,
    PxgSoftBodyContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    for (uint i = globalThreadIdx; i < numPairs; i += gridBlocks * groupDim.x)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        pxgSbClothVertCollisionWgsl(tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, gpuShapes, clothes, softbodies, filterPairs, nbFilterPairs, writer);
    }

    if (globalThreadIdx == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}
#endif

#endif // PXG_NP_SBPRIM_A_SLANG_H

