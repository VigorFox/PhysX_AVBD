// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/softbodyPrimitives.cu: the tet-mesh
// primitive-contact cores that drive `tetPrimitivesCollide2` (GJK/EPA) and
// write through `PxgFEMContactWriter` / `PxgSoftBodyContactWriter`.
//
// `sphereCollision.cuh`, `deformableElementFilter.cuh`, `tetPrimitivesCollide2`
// and both contact writers are already ported in `pxg_np_convextri.slang`, so
// this translation unit only includes it.
//
// Two portability constraints apply:
//   * `__syncwarp()` has no Slang equivalent and `pxgWaveBarrier()` is a
//     fence, not an execution barrier. The reference separates the per-warp
//     scratch writes from the cross-lane reads with `__syncwarp()`, so every
//     phase boundary uses `pxgWaveBarrier()`;
//   * SPIR-V rejects `groupshared` structs with device-pointer members
//     (`error[E58003]`), so the per-warp scratch mirrors the reference's
//     `PxU32[WARPS][WARP_SIZE]` bytes with `uint64_t` handle members.
//
// `rotateR` / `rotateInvR` (gpucommon/src/CUDA/vector.cuh) are
// warp-cooperative - one component per lane - and are re-declared here with a
// `pxgSbPrim` prefix because no other translation unit needs them.

#ifndef PXG_NP_SBPRIM_B_SLANG_H
#define PXG_NP_SBPRIM_B_SLANG_H

#include "pxg_np_convextri.slang"

// PxgNpKernelIndices.h: MIDPHASE_WARPS_PER_BLOCK.
static const uint PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK = 2u;

// ---------------------------------------------------------------------------
// Per-warp scratch (softbodyPrimitives.cu `sbsbScratch` / `sbHeightfieldScratch`).

struct PxgSbPrimSbsbScratch
{
    uint64_t tetmeshVerts[2];
    uint64_t tetmeshTetIndices[2];
    uint64_t tetmeshSurfaceHints[2];
};

struct PxgSbPrimHeightfieldScratch
{
    uint64_t tetmeshVerts;
    uint64_t tetmeshTetIndices;

    PxgTransform heightfieldTransform;

    uint nbRows;
    uint nbCols;
    uint64_t samples;
};

groupshared PxgSbPrimSbsbScratch pxgSbPrimSbsbScratch[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];
groupshared PxgSbPrimHeightfieldScratch pxgSbPrimHeightfieldScratch[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];

groupshared PxgEpaScratch pxgSbPrimEpaScratch[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];
groupshared PxgTetCollideScratch pxgSbPrimTetScratch[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];

struct PxgSbPrimGjkBuffersB : IPxgEpaBuffers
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
// vector.cuh: rotateR / rotateInvR. Each lane holds one component; the
// reference masks the 0x3F group explicitly, which `WaveShuffle` cannot
// express - the readers stay inside lanes 0..5, so the implicit active mask
// is the same set.

float pxgSbPrimQuatComponent(PxgQuat q, uint i)
{
    return i == 0u ? q.x : (i == 1u ? q.y : (i == 2u ? q.z : q.w));
}

// `reinterpret_cast<const uint*>(&tetIdx)[elemId]` with `elemId` a runtime
// index: `uint4` is a vector type, so the components are selected explicitly.
uint pxgSbPrimGetUint4(uint4 v, uint i)
{
    return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w));
}

float pxgSbPrimRotateR(float vec, PxgQuat quat, uint threadIndexInWarp)
{
    const float w2 = quat.w * quat.w - 0.5f;

    float v = 0.0f;
    float temp = 0.0f;
    if (threadIndexInWarp < 3u)
    {
        v = 2.0f * vec;
        temp = pxgSbPrimQuatComponent(quat, threadIndexInWarp) * v;
    }

    const float dot2 = pxgShfl(temp, 0u) + pxgShfl(temp, 1u) + pxgShfl(temp, 2u);

    if (threadIndexInWarp < 6u)
    {
        const uint ind0 = (threadIndexInWarp + 1u) % 3u;
        const uint ind1 = (threadIndexInWarp + 2u) % 3u;

        // Threads 0, 1, 2 use ind0 for qInd and ind1 for vInd; threads 3, 4, 5
        // use ind1 for qInd and ind0 for vInd.
        const uint qInd = (threadIndexInWarp < 3u) ? ind0 : ind1;
        const uint vInd = (threadIndexInWarp < 3u) ? ind1 : ind0;

        const float tV = pxgShfl(v, vInd);
        temp = pxgSbPrimQuatComponent(quat, qInd) * tV;
    }

    const float tTemp = pxgShfl(temp, threadIndexInWarp + 3u);
    float result = 0.0f;
    if (threadIndexInWarp < 3u)
    {
        temp = (temp - tTemp) * quat.w;
        result = temp + v * w2 + (pxgSbPrimQuatComponent(quat, threadIndexInWarp) * dot2);
    }

    return result;
}

float pxgSbPrimRotateInvR(float inValue, PxgQuat quat, uint threadIndexInWarp)
{
    const float w2 = quat.w * quat.w - 0.5f;

    float v = 0.0f;
    float temp = 0.0f;
    if (threadIndexInWarp < 3u)
    {
        v = 2.0f * inValue;
        temp = pxgSbPrimQuatComponent(quat, threadIndexInWarp) * v;
    }

    const float dot2 = pxgShfl(temp, 0u) + pxgShfl(temp, 1u) + pxgShfl(temp, 2u);

    if (threadIndexInWarp < 6u)
    {
        const uint ind0 = (threadIndexInWarp + 1u) % 3u;
        const uint ind1 = (threadIndexInWarp + 2u) % 3u;

        const uint qInd = (threadIndexInWarp < 3u) ? ind0 : ind1;
        const uint vInd = (threadIndexInWarp < 3u) ? ind1 : ind0;

        const float tV = pxgShfl(v, vInd);
        temp = pxgSbPrimQuatComponent(quat, qInd) * tV;
    }

    const float tTemp = pxgShfl(temp, threadIndexInWarp + 3u);
    float result = 0.0f;
    if (threadIndexInWarp < 3u)
    {
        temp = -(temp - tTemp) * quat.w;
        result = temp + v * w2 + (pxgSbPrimQuatComponent(quat, threadIndexInWarp) * dot2);
    }

    return result;
}

// ---------------------------------------------------------------------------
// softbodyPrimitives.cu local helpers.

bool pxgSbPrimComputeTriangleBarycentric(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 p,
    out float4 barycentric)
{
    const float minEps = -1e-5f;
    const float maxEps = 1.0f + 1e-5f;
    const PxgVec3 v0 = b - a;
    const PxgVec3 v1 = c - a;
    const PxgVec3 v2 = p - a;

    const float d00 = pxgDot(v0, v0);
    const float d01 = pxgDot(v0, v1);
    const float d11 = pxgDot(v1, v1);
    const float d20 = pxgDot(v2, v0);
    const float d21 = pxgDot(v2, v1);
    const float denom = 1.0f / (d00 * d11 - d01 * d01);
    const float v = (d11 * d20 - d01 * d21) * denom;
    const float w = (d00 * d21 - d01 * d20) * denom;

    const float u = 1.0f - v - w;

    barycentric.x = u;
    barycentric.y = v;
    barycentric.z = w;
    barycentric.w = 0.0f;

    return (u >= minEps && u <= maxEps) && (v >= minEps && v <= maxEps) &&
        (w >= minEps && w <= maxEps);
}

float pxgSbPrimComputeInnerSphere(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2, PxgVec3 v3,
    out PxgVec3 tetCenter)
{
    const PxgVec3 center = (v0 + v1 + v2 + v3) * 0.25f;
    tetCenter = center;

    // 0 2 1
    PxgVec3 n = pxgNormalized(pxgCross(v2 - v0, v1 - v0));
    float innerSphere = abs(pxgDot(center - v0, n));

    {
        // 1 2 3
        n = pxgNormalized(pxgCross(v2 - v1, v3 - v1));
        const float d = pxgDot(center - v1, n);
        innerSphere = min(abs(d), innerSphere);
    }

    {
        // 0 1 3
        n = pxgNormalized(pxgCross(v1 - v0, v3 - v0));
        const float d = pxgDot(center - v0, n);
        innerSphere = min(abs(d), innerSphere);
    }

    {
        // 0 3 2
        n = pxgNormalized(pxgCross(v3 - v0, v2 - v0));
        const float d = pxgDot(center - v0, n);
        innerSphere = min(abs(d), innerSphere);
    }

    return innerSphere;
}

// 12 threads carry a value but the reference uses the full mask.
float pxgSbPrimComputeInnerSphereWarp(float v, out PxgVec3 tetCenter)
{
    const PxgVec3 v0 = pxgVec3(pxgShfl(v, 0u), pxgShfl(v, 1u), pxgShfl(v, 2u));
    const PxgVec3 v1 = pxgVec3(pxgShfl(v, 3u), pxgShfl(v, 4u), pxgShfl(v, 5u));
    const PxgVec3 v2 = pxgVec3(pxgShfl(v, 6u), pxgShfl(v, 7u), pxgShfl(v, 8u));
    const PxgVec3 v3 = pxgVec3(pxgShfl(v, 9u), pxgShfl(v, 10u), pxgShfl(v, 11u));

    return pxgSbPrimComputeInnerSphere(v0, v1, v2, v3, tetCenter);
}

// The reference writes `point[threadIdx.x]` / `normalPen[threadIdx.x]` from
// four lanes; the port keeps every shuffle converged and lets lane 0 store the
// whole `float4` (a partially-active warp reads undefined lanes).
#if !PXG_WGSL
void pxgSbPrimWriteContactNoBarycentricFullWarp(PxgFEMContactWriter* writer, bool intersect,
    PxgVec3 closestPointA, PxgVec3 closestPointB, float penOffset, PxgVec3 normal,
    bool flipOutputNormal, float restDist, uint64_t pairInd0, uint pairInd1,
    uint rigidBodyMaterialId, uint idxInWarp)
{
    uint index = 0xffffffffu;
    if (idxInWarp == 0u && intersect)
    {
        index = pxgAtomicAddU32(writer->totalContactCount, 1u);

        if (index >= writer->maxNumContacts)
            index = 0xffffffffu;
    }

    index = pxgShfl(index, 0u);

    float witnessA = 0.0f;
    float witnessB = 0.0f;
    float normalC = 0.0f;
    if (idxInWarp < 3u)
    {
        witnessA = pxgGet(closestPointA, idxInWarp);
        witnessB = pxgGet(closestPointB, idxInWarp);
        normalC = pxgGet(normal, idxInWarp);
    }

    float pen = (witnessB - witnessA) * normalC;
    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u) + penOffset;

    const float outNormal = flipOutputNormal ? -normalC : normalC;

    const float4 outPoint = float4(pxgShfl(witnessB, 0u), pxgShfl(witnessB, 1u),
        pxgShfl(witnessB, 2u), restDist);
    const float4 outNormalPen = float4(pxgShfl(outNormal, 0u), pxgShfl(outNormal, 1u),
        pxgShfl(outNormal, 2u), pen);

    if (index != 0xffffffffu)
    {
        writer->contactByX[index] = pairInd0;
        writer->tempContactByX[index] = uint(pairInd0 & 0xffffffffull);
        writer->contactIndexSortedByX[index] = index;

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
// softbodyPrimitives.cu: sbMeshCollision.

#if !PXG_WGSL
void pxgSbMeshCollision(uint globalWarpIndex, PxgContactManagerInput* cmInputs, uint4 curPair,
    PxsCachedTransform* transformCache, float* contactDistance, float* restDistance,
    PxgShape* gpuShapes, PxgSoftBody* softbodies, PxgNodeIndex* shapeToRigidRemapTable,
    uint warpIndex, PxgRigidFilterPair* pairs, uint nbPairs, PxgFEMContactWriter* writer,
    uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronInd = curPair.y; // tetrahedron index
    const uint triangleInd = curPair.z; // triangle index

    PxgShape softbodyShape;
    PxgShape trimeshShape;
    uint softbodyCacheRef;
    uint trimeshCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, trimeshShape, trimeshCacheRef);

    PxsCachedTransform trimeshTransformCache;
    pxgCachedTransformReadWarp(trimeshTransformCache, transformCache + trimeshCacheRef);

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;

    const float cDistance = contactDistance[softbodyCacheRef] + contactDistance[trimeshCacheRef];

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBody softbody = softbodies[softbodyId];

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[trimeshCacheRef];
    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    // If we found the tetrahedron index in the attachment list, we don't need
    // to generate contacts between the rigid body and the tetrahedron.
    if (pxgCvxFilterFindRigid(pairs, nbPairs, rigidId.mInd, softBodyMask))
        return;

    if (idxInWarp == 0u)
    {
        pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[0] = uint64_t(softbody.mPosition_InvMass);
        pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[0] = uint64_t(softbody.mTetIndices);
        pxgSbPrimSbsbScratch[warpIndex].tetmeshSurfaceHints[0] = uint64_t(softbody.mTetMeshSurfaceHint);

        uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

        const uint4 nbVerts_nbTri_maxDepth_nbBv32TreeNodes = *(uint4*)trimeshGeomPtr;
        trimeshGeomPtr = trimeshGeomPtr + 16u +
            1168u * nbVerts_nbTri_maxDepth_nbBv32TreeNodes.w;

        pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[1] = uint64_t(trimeshGeomPtr);

        trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTri_maxDepth_nbBv32TreeNodes.x;

        pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[1] = uint64_t(trimeshGeomPtr);
    }

    pxgWaveBarrier();

    const uint4 tetIdx = ((uint4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[0])[tetrahedronInd];

    float v = 0.0f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(tetIdx, elemId); // tetIdx.x, tetIdx.y, tetIdx.z, tetIdx.w

        const float4 v4 = ((float4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[0])[index];

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vA[idxInWarp] = tetVert;

    PxgVec3 tetCenter;
    const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

    const uint4 triIdx = ((uint4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[1])[triangleInd];
    if (idxInWarp < 9u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(triIdx, elemId); // triIdx.x, triIdx.y, triIdx.z

        const float4 v4 = ((float4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[1])[index];

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    float s = 0.0f;
    float p = 0.0f;
    if (idxInWarp < 3u)
    {
        s = pxgGet(trimeshScale.scale, idxInWarp);
        p = pxgGet(trimeshToWorld.p, idxInWarp);
    }

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    {
        // vertex2Shape
        float m = v;
        v0 = pxgSbPrimRotateR(m, trimeshScale.rotation, idxInWarp);
        v0 = v0 * s;
        v0 = pxgSbPrimRotateInvR(v0, trimeshScale.rotation, idxInWarp);

        // shfl 3, 4, 5 value to 0, 1, 2
        m = pxgShfl(v, idxInWarp + 3u);
        v1 = pxgSbPrimRotateR(m, trimeshScale.rotation, idxInWarp);
        v1 = v1 * s;
        v1 = pxgSbPrimRotateInvR(v1, trimeshScale.rotation, idxInWarp);

        // shfl 6, 7, 8 value to 0, 1, 2
        m = pxgShfl(v, idxInWarp + 6u);
        v2 = pxgSbPrimRotateR(m, trimeshScale.rotation, idxInWarp);
        v2 = v2 * s;
        v2 = pxgSbPrimRotateInvR(v2, trimeshScale.rotation, idxInWarp);
    }

    {
        // shapeToWorld
        v0 = pxgSbPrimRotateR(v0, trimeshToWorld.q, idxInWarp) + p;
        v1 = pxgSbPrimRotateR(v1, trimeshToWorld.q, idxInWarp) + p;
        v2 = pxgSbPrimRotateR(v2, trimeshToWorld.q, idxInWarp) + p;
    }

    const PxgVec3 triVert0 = pxgVec3(pxgShfl(v0, 0u), pxgShfl(v0, 1u), pxgShfl(v0, 2u));
    const PxgVec3 triVert1 = pxgVec3(pxgShfl(v1, 0u), pxgShfl(v1, 1u), pxgShfl(v1, 2u));
    const PxgVec3 triVert2 = pxgVec3(pxgShfl(v2, 0u), pxgShfl(v2, 1u), pxgShfl(v2, 2u));
    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].vB[0] = triVert0;
        pxgSbPrimTetScratch[warpIndex].vB[1] = triVert1;
        pxgSbPrimTetScratch[warpIndex].vB[2] = triVert2;
    }

    // Compute triangle world center.
    const float avg = 1.0f / 3.0f;
    const float triWorldCenter = (v0 + v1 + v2) * avg;
    const PxgVec3 triCenter = pxgVec3(pxgShfl(triWorldCenter, 0u),
        pxgShfl(triWorldCenter, 1u), pxgShfl(triWorldCenter, 2u));

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].tetIndex0 = tetrahedronInd;
        pxgSbPrimTetScratch[warpIndex].tetIndex1 = triangleInd;

        pxgSbPrimTetScratch[warpIndex].nbVertices0 = uint8_t(4);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = innerSphere;

        pxgSbPrimTetScratch[warpIndex].nbVertices1 = uint8_t(3);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = 0.000001f;

        pxgSbPrimTetScratch[warpIndex].searchDir = tetCenter - triCenter;

        pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;

        pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
    }

    pxgWaveBarrier();

    const PxgVec3 v20 = pxgSbPrimTetScratch[warpIndex].vB[2] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 v21 = pxgSbPrimTetScratch[warpIndex].vB[1] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 n = pxgNormalized(pxgCross(v20, v21));

    PxgSbPrimGjkBuffersB sbCtx;
    sbCtx.warpIndex = warpIndex;
    const uint result = pxgTetPrimitivesCollide2(sbCtx,
        pxgSbPrimTetScratch[warpIndex].searchDir, pxgSbPrimTetScratch[warpIndex].contactDistance,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

    bool intersect = (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);

    if (intersect)
        intersect = intersect && pxgDot(pxgSbPrimTetScratch[warpIndex].gjkOutput.direction, n) >= 0.0f;

    const uint64_t pairId0 = rigidId.mInd;
    const uint pairId1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    const PxgVec3 normal = pxgNormalized(pxgSbPrimTetScratch[warpIndex].gjkOutput.direction);
    pxgSbPrimWriteContactNoBarycentricFullWarp(writer, intersect,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, 0.0f, normal, true,
        restDistance[cmIdx], pairId0, pairId1, trimeshShape.materialIndex, idxInWarp);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_meshContactGenLaunch(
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
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint stackSize = stackSizeBytes / 16u; // sizeof(uint4)
    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    const uint warpIndex = groupThreadId.y;

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    uint4* pairs = (uint4*)stackPtr;
    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pairs[i];

        pxgSbMeshCollision(i, cmInputs, curPair, transformCache, contactDistance, restDistance,
            gpuShapes, softbodies, shapeToRigidRemapTable, warpIndex, filterPairs, nbFilterPairs,
            &writer, groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
    {
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
    }
}
#endif

// ---------------------------------------------------------------------------
// softbodyPrimitives.cu: sbHeightfieldCollision.

#if !PXG_WGSL
void pxgSbHeightfieldCollision(uint globalWarpIndex, PxgContactManagerInput* cmInputs,
    uint4 curPair, PxsCachedTransform* transformCache, float* contactDistance, float* restDistance,
    PxgShape* gpuShapes, PxgSoftBody* softbodies, PxgNodeIndex* shapeToRigidRemapTable,
    uint warpIndex, PxgFEMContactWriter* writer, uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronInd = curPair.y; // tetrahedron index
    const uint triangleIdx = curPair.z; // triangle index

    PxgShape softbodyShape;
    PxgShape heightfieldShape;
    uint softbodyCacheRef;
    uint heightfieldCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, heightfieldShape, heightfieldCacheRef);

    PxsCachedTransform heightfieldCache;
    pxgCachedTransformReadWarp(heightfieldCache, transformCache + heightfieldCacheRef);

    const PxgTransform heightfieldToWorld = heightfieldCache.transform;

    const float cDistance = contactDistance[softbodyCacheRef] + contactDistance[heightfieldCacheRef];

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBody softbody = softbodies[softbodyId];

    if (idxInWarp == 0u)
    {
        pxgSbPrimHeightfieldScratch[warpIndex].tetmeshVerts = uint64_t(softbody.mPosition_InvMass);
        pxgSbPrimHeightfieldScratch[warpIndex].tetmeshTetIndices = uint64_t(softbody.mTetIndices);

        pxgSbPrimHeightfieldScratch[warpIndex].heightfieldTransform = heightfieldToWorld;

        uint* heightfieldData = (uint*)heightfieldShape.hullOrMeshPtr;
        pxgSbPrimHeightfieldScratch[warpIndex].nbRows = heightfieldData[0];
        pxgSbPrimHeightfieldScratch[warpIndex].nbCols = heightfieldData[1];
        pxgSbPrimHeightfieldScratch[warpIndex].samples = uint64_t(heightfieldData + 2);
    }

    pxgWaveBarrier();

    const uint4 tetIdx =
        ((uint4*)pxgSbPrimHeightfieldScratch[warpIndex].tetmeshTetIndices)[tetrahedronInd];

    float v = 0.0f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(tetIdx, elemId); // tetIdx.x, tetIdx.y, tetIdx.z, tetIdx.w

        const float4 v4 = ((float4*)pxgSbPrimHeightfieldScratch[warpIndex].tetmeshVerts)[index];

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vA[idxInWarp] = tetVert;

    PxgVec3 tetCenter;
    const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

    const uint nbRows = pxgSbPrimHeightfieldScratch[warpIndex].nbRows;
    const uint nbCols = pxgSbPrimHeightfieldScratch[warpIndex].nbCols;
    PxHeightFieldSample* samples = (PxHeightFieldSample*)pxgSbPrimHeightfieldScratch[warpIndex].samples;

    PxgVec3 triLocV0;
    PxgVec3 triLocV1;
    PxgVec3 triLocV2;
    uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
    pxgCvxGetTriangleVerts(triLocV0, triLocV1, triLocV2, false, unusedAdj, triangleIdx,
        heightfieldShape.scale, nbRows, nbCols, samples);

    float p = 0.0f;
    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    if (idxInWarp < 3u)
    {
        p = pxgGet(heightfieldToWorld.p, idxInWarp);

        v0 = pxgGet(triLocV0, idxInWarp);
        v1 = pxgGet(triLocV1, idxInWarp);
        v2 = pxgGet(triLocV2, idxInWarp);
    }

    // World space.
    v0 = pxgSbPrimRotateR(v0, heightfieldToWorld.q, idxInWarp) + p;
    v1 = pxgSbPrimRotateR(v1, heightfieldToWorld.q, idxInWarp) + p;
    v2 = pxgSbPrimRotateR(v2, heightfieldToWorld.q, idxInWarp) + p;

    const PxgVec3 triVert0 = pxgVec3(pxgShfl(v0, 0u), pxgShfl(v0, 1u), pxgShfl(v0, 2u));
    const PxgVec3 triVert1 = pxgVec3(pxgShfl(v1, 0u), pxgShfl(v1, 1u), pxgShfl(v1, 2u));
    const PxgVec3 triVert2 = pxgVec3(pxgShfl(v2, 0u), pxgShfl(v2, 1u), pxgShfl(v2, 2u));
    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].vB[0] = triVert0;
        pxgSbPrimTetScratch[warpIndex].vB[1] = triVert1;
        pxgSbPrimTetScratch[warpIndex].vB[2] = triVert2;
    }

    // Compute triangle world center.
    const float avg = 1.0f / 3.0f;
    const float triWorldCenter = (v0 + v1 + v2) * avg;
    const PxgVec3 triCenter = pxgVec3(pxgShfl(triWorldCenter, 0u),
        pxgShfl(triWorldCenter, 1u), pxgShfl(triWorldCenter, 2u));

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].tetIndex0 = tetrahedronInd;
        pxgSbPrimTetScratch[warpIndex].tetIndex1 = triangleIdx;

        pxgSbPrimTetScratch[warpIndex].nbVertices0 = uint8_t(4);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = innerSphere;

        pxgSbPrimTetScratch[warpIndex].nbVertices1 = uint8_t(3);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = 0.000001f;

        pxgSbPrimTetScratch[warpIndex].searchDir = tetCenter - triCenter;

        pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;

        pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
    }

    pxgWaveBarrier();

    PxgSbPrimGjkBuffersB sbCtx;
    sbCtx.warpIndex = warpIndex;
    const uint result = pxgTetPrimitivesCollide2(sbCtx,
        pxgSbPrimTetScratch[warpIndex].searchDir, pxgSbPrimTetScratch[warpIndex].contactDistance,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

    const bool intersect = (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[heightfieldCacheRef];
    const uint64_t pairId0 = rigidId.mInd;
    const uint pairId1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    const PxgVec3 v20 = pxgSbPrimTetScratch[warpIndex].vB[2] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 v21 = pxgSbPrimTetScratch[warpIndex].vB[1] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 n = pxgNormalized(pxgCross(v20, v21));

    pxgSbPrimWriteContactNoBarycentricFullWarp(writer, intersect,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, 0.0f, n, true,
        restDistance[cmIdx], pairId0, pairId1, heightfieldShape.materialIndex, idxInWarp);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_heightfieldContactGenLaunch(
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
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint stackSize = stackSizeBytes / 16u; // sizeof(uint4)
    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    const uint warpIndex = groupThreadId.y;

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    uint4* pairs = (uint4*)stackPtr;
    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pairs[i];

        pxgSbHeightfieldCollision(i, cmInputs, curPair, transformCache, contactDistance,
            restDistance, gpuShapes, softbodies, shapeToRigidRemapTable, warpIndex, &writer,
            groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
    {
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
    }
}
#endif

// ---------------------------------------------------------------------------
// softbodyPrimitives.cu: sbClothCollision.

#if !PXG_WGSL
void pxgSbClothCollision(uint globalWarpIndex, PxgContactManagerInput* cmInputs, uint4 curPair,
    PxsCachedTransform* transformCache, float* contactDistance, PxgShape* gpuShapes,
    PxgSoftBody* softbodies, PxgFEMCloth* clothes, uint warpIndex,
    PxgNonRigidFilterPair* filterPairs, uint nbFilterPairs, PxgSoftBodyContactWriter* writer,
    uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronInd = curPair.y; // tetrahedron index
    const uint triangleInd = curPair.z; // triangle index

    PxgShape softbodyShape;
    PxgShape clothShape;
    uint softbodyCacheRef;
    uint clothCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

    PxsCachedTransform clothTransformCache;
    pxgCachedTransformReadWarp(clothTransformCache, transformCache + clothCacheRef);

    const PxgTransform clothToWorld = clothTransformCache.transform;

    const float cDistance = contactDistance[softbodyCacheRef] + contactDistance[clothCacheRef];

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBody softbody = softbodies[softbodyId];
    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth cloth = clothes[clothId];

    if (idxInWarp == 0u)
    {
        pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[0] = uint64_t(softbody.mPosition_InvMass);
        pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[0] = uint64_t(softbody.mTetIndices);
        pxgSbPrimSbsbScratch[warpIndex].tetmeshSurfaceHints[0] =
            uint64_t(softbody.mTetMeshSurfaceHint);

        pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[1] = uint64_t(cloth.mPosition_InvMass);
        pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[1] = uint64_t(cloth.mTriangleVertexIndices);
    }

    pxgWaveBarrier();

    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);
    const uint softBodyFullMask =
        pxgCvxEncodeSoftBodyIndex(softbodyId, PXG_MAX_NB_DEFORMABLE_VOLUME_TET);
    const uint4 triVertInds =
        ((uint4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[1])[triangleInd];

    const uint clothMask0 = pxgCvxEncodeClothIndex(clothId, triVertInds.x);
    const uint clothMask1 = pxgCvxEncodeClothIndex(clothId, triVertInds.y);
    const uint clothMask2 = pxgCvxEncodeClothIndex(clothId, triVertInds.z);
    const uint clothFullMask = pxgCvxEncodeClothIndex(clothId, PXG_MAX_NB_DEFORMABLE_SURFACE_TRI);

    if (pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyMask, clothFullMask))
        return;

    // If we find the cloth mask and soft body mask in the filter pairs, we
    // don't need to generate contacts between the triangle and the tetrahedron.
    const bool skipTriangle =
        (pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyFullMask, clothMask0) ||
            pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyMask, clothMask0)) &&
        (pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyFullMask, clothMask1) ||
            pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyMask, clothMask1)) &&
        (pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyFullMask, clothMask2) ||
            pxgDefFindNonRigid(filterPairs, nbFilterPairs, softBodyMask, clothMask2));

    if (skipTriangle)
        return;

    const uint4 tetIdx =
        ((uint4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[0])[tetrahedronInd];

    float v = 0.0f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(tetIdx, elemId); // tetIdx.x, tetIdx.y, tetIdx.z, tetIdx.w

        const float4 v4 = ((float4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[0])[index];

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vA[idxInWarp] = tetVert;

    PxgVec3 tetCenter;
    const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

    const uint4 triIdx =
        ((uint4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshTetIndices[1])[triangleInd];
    if (idxInWarp < 9u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(triIdx, elemId); // triIdx.x, triIdx.y, triIdx.z

        const float4 v4 = ((float4*)pxgSbPrimSbsbScratch[warpIndex].tetmeshVerts[1])[index];

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    float p = 0.0f;
    if (idxInWarp < 3u)
        p = pxgGet(clothToWorld.p, idxInWarp);

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    {
        // shapeToWorld
        float m = v;
        v0 = pxgSbPrimRotateR(m, clothToWorld.q, idxInWarp) + p;

        // shfl 3, 4, 5 value to 0, 1, 2
        m = pxgShfl(v, idxInWarp + 3u);
        v1 = pxgSbPrimRotateR(m, clothToWorld.q, idxInWarp) + p;

        // shfl 6, 7, 8 value to 0, 1, 2
        m = pxgShfl(v, idxInWarp + 6u);
        v2 = pxgSbPrimRotateR(m, clothToWorld.q, idxInWarp) + p;
    }

    const PxgVec3 triVert0 = pxgVec3(pxgShfl(v0, 0u), pxgShfl(v0, 1u), pxgShfl(v0, 2u));
    const PxgVec3 triVert1 = pxgVec3(pxgShfl(v1, 0u), pxgShfl(v1, 1u), pxgShfl(v1, 2u));
    const PxgVec3 triVert2 = pxgVec3(pxgShfl(v2, 0u), pxgShfl(v2, 1u), pxgShfl(v2, 2u));
    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].vB[0] = triVert0;
        pxgSbPrimTetScratch[warpIndex].vB[1] = triVert1;
        pxgSbPrimTetScratch[warpIndex].vB[2] = triVert2;
    }

    // Compute triangle world center.
    const float avg = 1.0f / 3.0f;
    const float triWorldCenter = (v0 + v1 + v2) * avg;
    const PxgVec3 triCenter = pxgVec3(pxgShfl(triWorldCenter, 0u),
        pxgShfl(triWorldCenter, 1u), pxgShfl(triWorldCenter, 2u));

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].tetIndex0 = tetrahedronInd;
        pxgSbPrimTetScratch[warpIndex].tetIndex1 = triangleInd;

        pxgSbPrimTetScratch[warpIndex].nbVertices0 = uint8_t(4);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = innerSphere;

        pxgSbPrimTetScratch[warpIndex].nbVertices1 = uint8_t(3);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = 0.000001f;

        pxgSbPrimTetScratch[warpIndex].searchDir = tetCenter - triCenter;

        pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;

        pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
    }

    pxgWaveBarrier();

    PxgSbPrimGjkBuffersB sbCtx;
    sbCtx.warpIndex = warpIndex;
    const uint result = pxgTetPrimitivesCollide2(sbCtx,
        pxgSbPrimTetScratch[warpIndex].searchDir, pxgSbPrimTetScratch[warpIndex].contactDistance,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

    bool intersect = (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);
    float4 barycentric0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 barycentric1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (intersect)
    {
        intersect = pxgDefComputeTetBarycentric(pxgSbPrimTetScratch[warpIndex].vA[0],
            pxgSbPrimTetScratch[warpIndex].vA[1], pxgSbPrimTetScratch[warpIndex].vA[2],
            pxgSbPrimTetScratch[warpIndex].vA[3],
            pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA, barycentric1, 1e-5f);
        if (intersect)
        {
            intersect = pxgSbPrimComputeTriangleBarycentric(pxgSbPrimTetScratch[warpIndex].vB[0],
                pxgSbPrimTetScratch[warpIndex].vB[1], pxgSbPrimTetScratch[warpIndex].vB[2],
                pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, barycentric0);
        }
    }

    // Triangle rejection.
    bool keep = false;
    if (intersect)
    {
        const uint8_t tetMask =
            ((uint8_t*)pxgSbPrimSbsbScratch[warpIndex].tetmeshSurfaceHints[0])[tetrahedronInd];

        if (idxInWarp < 4u)
        {
            if ((tetMask & (1u << idxInWarp)) != 0u)
            {
                const uint startIndex = uint(0u - idxInWarp) & 3u; // 0, 3, 2, 1
                const PxgVec3 tv0 = pxgSbPrimTetScratch[warpIndex].vA[startIndex];
                const PxgVec3 tv1 = pxgSbPrimTetScratch[warpIndex].vA[(startIndex + 1u) & 3u];
                const PxgVec3 tv2 = pxgSbPrimTetScratch[warpIndex].vA[(startIndex + 2u) & 3u];
                const PxgVec3 otherV = pxgSbPrimTetScratch[warpIndex].vA[(startIndex + 3u) & 3u];

                // T0: 0,1,2, T1: 3,0,1, T2: 2,3,0 T3: 1,2,3
                PxgVec3 normal = pxgCross(tv1 - tv0, tv2 - tv0);
                if (pxgDot(otherV - tv0, normal) < 0.0f)
                    normal = -normal;

                // Now compare with
                const PxgVec3 n = pxgSbPrimTetScratch[warpIndex].gjkOutput.direction;

                if (pxgDot(normal, n) < 0.0f)
                    keep = true;
            }
        }
    }

    intersect = pxgBallot(keep) != 0u;

    uint index = 0xffffffffu;
    if (idxInWarp == 0u && intersect)
    {
        index = pxgAtomicAddU32(writer->totalContactCount, 1u);
        if (index >= writer->maxContacts)
            index = 0xffffffffu;
    }

    index = pxgShfl(index, 0u);

    const uint pairId0 = pxgCvxEncodeClothIndex(clothId, triangleInd);
    const uint pairId1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    float witnessA = 0.0f;
    float witnessB = 0.0f;
    float normalC = 0.0f;
    if (idxInWarp < 3u)
    {
        witnessA = pxgGet(pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA, idxInWarp); // soft body
        witnessB = pxgGet(pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, idxInWarp); // cloth
        normalC = pxgGet(pxgSbPrimTetScratch[warpIndex].gjkOutput.direction, idxInWarp);
    }
    float pen = (witnessB - witnessA) * normalC;
    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u);

    const float4 outPoint = float4(pxgShfl(witnessB, 0u), pxgShfl(witnessB, 1u),
        pxgShfl(witnessB, 2u), 0.0f);
    const float4 outNormalPen = float4(pxgShfl(-normalC, 0u), pxgShfl(-normalC, 1u),
        pxgShfl(-normalC, 2u), pen);

    if (index != 0xffffffffu)
    {
        writer->outPoint[index] = outPoint;
        writer->outNormalPen[index] = outNormalPen;

        writer->outBarycentric0[index] = barycentric0;
        writer->outBarycentric1[index] = barycentric1;

        if (idxInWarp == 0u)
        {
            writer->outContactInfo[index].pairInd0 = uint64_t(pairId0); // cloth
            writer->outContactInfo[index].pairInd1 = pairId1; // soft body
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_clothContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    PxgFEMCloth* clothes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint stackSizeBytes,
    PxgNonRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    uint* stackSizeNeededOnDevice,
    PxgSoftBodyContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint stackSize = stackSizeBytes / 16u; // sizeof(uint4)
    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    const uint warpIndex = groupThreadId.y;

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    uint4* pairs = (uint4*)stackPtr;
    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pairs[i];

        pxgSbClothCollision(i, cmInputs, curPair, transformCache, contactDistance, gpuShapes,
            softbodies, clothes, warpIndex, filterPairs, nbFilterPairs, &writer, groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
    {
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
    }
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// Arena-ABI variants of the tet-mesh / heightfield / cloth contact cores.

struct PxgSbPrimSbsbScratchWgsl
{
    uint tetmeshVerts[2];
    uint tetmeshTetIndices[2];
    uint tetmeshSurfaceHints[2];
};

struct PxgSbPrimHeightfieldScratchWgsl
{
    uint tetmeshVerts;
    uint tetmeshTetIndices;

    PxgTransform heightfieldTransform;

    uint nbRows;
    uint nbCols;
    uint samples;
};

groupshared PxgSbPrimSbsbScratchWgsl pxgSbPrimSbsbScratchWgsl[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];
groupshared PxgSbPrimHeightfieldScratchWgsl
    pxgSbPrimHeightfieldScratchWgsl[PXG_SBPRIM_MIDPHASE_WARPS_PER_BLOCK];

// ---------------------------------------------------------------------------
// sbMeshCollision, arena form.

void pxgSbMeshCollisionWgsl(uint globalWarpIndex, uint cmInputs, uint4 curPair,
    uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint softbodies,
    uint shapeToRigidRemapTable, uint warpIndex, uint pairs, uint nbPairs,
    PxgFEMContactWriterWgsl writer, uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronInd = curPair.y;
    const uint triangleInd = curPair.z;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl trimeshShape;
    uint softbodyCacheRef;
    uint trimeshCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, trimeshShape, trimeshCacheRef);

    const PxsCachedTransformWgsl trimeshTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + trimeshCacheRef * 32u);

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;

    const float cDistance = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + trimeshCacheRef * 4u);

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u + 4u);
    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    if (pxgWgUniformB(pxgCvxFilterFindRigidWgsl(pairs, nbPairs, rigidIdLo, rigidIdHi, softBodyMask)))
        return;

    if (idxInWarp == 0u)
    {
        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[0] = softbody.mPosition_InvMass;
        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[0] = softbody.mTetIndices;
        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshSurfaceHints[0] = softbody.mTetMeshSurfaceHint;

        uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

        const uint4 nbVerts_nbTri_maxDepth_nbBv32TreeNodes = pxgArenaLdUint4(trimeshGeomPtr);
        trimeshGeomPtr =
            trimeshGeomPtr + 16u + 1168u * nbVerts_nbTri_maxDepth_nbBv32TreeNodes.w;

        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[1] = trimeshGeomPtr;

        trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTri_maxDepth_nbBv32TreeNodes.x;

        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[1] = trimeshGeomPtr;
    }

    pxgWaveBarrier();

    const uint tetmeshTetIndices0 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[0];
    const uint tetmeshTetIndices1 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[1];
    const uint tetmeshVerts0 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[0];
    const uint tetmeshVerts1 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[1];

    const uint4 tetIdx = pxgArenaLdUint4(tetmeshTetIndices0 + tetrahedronInd * 16u);

    float v = 0.0f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(tetIdx, elemId);

        const float4 v4 = pxgArenaLdFloat4(tetmeshVerts0 + index * 16u);

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vA[idxInWarp] = tetVert;

    PxgVec3 tetCenter;
    const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

    const uint4 triIdx = pxgArenaLdUint4(tetmeshTetIndices1 + triangleInd * 16u);
    if (idxInWarp < 9u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(triIdx, elemId);

        const float4 v4 = pxgArenaLdFloat4(tetmeshVerts1 + index * 16u);

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    float s = 0.0f;
    float p = 0.0f;
    if (idxInWarp < 3u)
    {
        s = pxgGet(trimeshScale.scale, idxInWarp);
        p = pxgGet(trimeshToWorld.p, idxInWarp);
    }

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    {
        float m = v;
        v0 = pxgSbPrimRotateR(m, trimeshScale.rotation, idxInWarp);
        v0 = v0 * s;
        v0 = pxgSbPrimRotateInvR(v0, trimeshScale.rotation, idxInWarp);

        m = pxgShfl(v, idxInWarp + 3u);
        v1 = pxgSbPrimRotateR(m, trimeshScale.rotation, idxInWarp);
        v1 = v1 * s;
        v1 = pxgSbPrimRotateInvR(v1, trimeshScale.rotation, idxInWarp);

        m = pxgShfl(v, idxInWarp + 6u);
        v2 = pxgSbPrimRotateR(m, trimeshScale.rotation, idxInWarp);
        v2 = v2 * s;
        v2 = pxgSbPrimRotateInvR(v2, trimeshScale.rotation, idxInWarp);
    }

    {
        v0 = pxgSbPrimRotateR(v0, trimeshToWorld.q, idxInWarp) + p;
        v1 = pxgSbPrimRotateR(v1, trimeshToWorld.q, idxInWarp) + p;
        v2 = pxgSbPrimRotateR(v2, trimeshToWorld.q, idxInWarp) + p;
    }

    const PxgVec3 triVert0 = pxgVec3(pxgShfl(v0, 0u), pxgShfl(v0, 1u), pxgShfl(v0, 2u));
    const PxgVec3 triVert1 = pxgVec3(pxgShfl(v1, 0u), pxgShfl(v1, 1u), pxgShfl(v1, 2u));
    const PxgVec3 triVert2 = pxgVec3(pxgShfl(v2, 0u), pxgShfl(v2, 1u), pxgShfl(v2, 2u));
    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].vB[0] = triVert0;
        pxgSbPrimTetScratch[warpIndex].vB[1] = triVert1;
        pxgSbPrimTetScratch[warpIndex].vB[2] = triVert2;
    }

    const float avg = 1.0f / 3.0f;
    const float triWorldCenter = (v0 + v1 + v2) * avg;
    const PxgVec3 triCenter = pxgVec3(pxgShfl(triWorldCenter, 0u),
        pxgShfl(triWorldCenter, 1u), pxgShfl(triWorldCenter, 2u));

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].tetIndex0 = tetrahedronInd;
        pxgSbPrimTetScratch[warpIndex].tetIndex1 = triangleInd;

        pxgSbPrimTetScratch[warpIndex].nbVertices0 = uint8_t(4);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = innerSphere;

        pxgSbPrimTetScratch[warpIndex].nbVertices1 = uint8_t(3);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = 0.000001f;

        pxgSbPrimTetScratch[warpIndex].searchDir = tetCenter - triCenter;

        pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;

        pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
    }

    pxgWaveBarrier();

    const PxgVec3 v20 = pxgSbPrimTetScratch[warpIndex].vB[2] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 v21 = pxgSbPrimTetScratch[warpIndex].vB[1] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 n = pxgNormalized(pxgCross(v20, v21));

    PxgSbPrimGjkBuffersB sbCtx;
    sbCtx.warpIndex = warpIndex;
    const uint result = pxgTetPrimitivesCollide2(sbCtx,
        pxgSbPrimTetScratch[warpIndex].searchDir, pxgSbPrimTetScratch[warpIndex].contactDistance,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

    bool intersect = (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);

    if (intersect)
        intersect = intersect && pxgDot(pxgSbPrimTetScratch[warpIndex].gjkOutput.direction, n) >= 0.0f;

    const uint pairId1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    const PxgVec3 normal = pxgNormalized(pxgSbPrimTetScratch[warpIndex].gjkOutput.direction);
    pxgSbPrimWriteContactNoBarycentricFullWarpWgsl(writer, intersect,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, 0.0f, normal, true,
        pxgArenaF(restDistance + cmIdx * 4u), rigidIdLo, rigidIdHi, pairId1,
        trimeshShape.materialIndex, idxInWarp);
}

void sb_meshContactGenLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint softbodies, uint shapeToRigidRemapTable, uint stackPtr, uint midphasePairsNum, uint stackSizeBytes, uint filterPairs, uint nbFilterPairs, uint stackSizeNeededOnDevice, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint stackSize = stackSizeBytes / 16u;
    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    const uint warpIndex = pxgWgUniform(groupThreadId.y);
    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        pxgSbMeshCollisionWgsl(i, cmInputs, curPair, transformCache, contactDistance, restDistance,
            gpuShapes, softbodies, shapeToRigidRemapTable, warpIndex, filterPairs, nbFilterPairs,
            writer, groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_meshContactGenLaunch(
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
    uint filterPairs,
    uint nbFilterPairs,
    uint stackSizeNeededOnDevice,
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
        sb_meshContactGenLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, softbodies, shapeToRigidRemapTable, stackPtr, midphasePairsNum, stackSizeBytes, filterPairs, nbFilterPairs, stackSizeNeededOnDevice, writer, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// sbHeightfieldCollision, arena form.

void pxgSbHeightfieldCollisionWgsl(uint globalWarpIndex, uint cmInputs, uint4 curPair,
    uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint softbodies,
    uint shapeToRigidRemapTable, uint warpIndex, PxgFEMContactWriterWgsl writer, uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronInd = curPair.y;
    const uint triangleIdx = curPair.z;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl heightfieldShape;
    uint softbodyCacheRef;
    uint heightfieldCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, heightfieldShape, heightfieldCacheRef);

    const PxsCachedTransformWgsl heightfieldCache =
        pxgArenaLdCachedTransformWgsl(transformCache + heightfieldCacheRef * 32u);

    const PxgTransform heightfieldToWorld = heightfieldCache.transform;

    const float cDistance = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + heightfieldCacheRef * 4u);

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

    if (idxInWarp == 0u)
    {
        pxgSbPrimHeightfieldScratchWgsl[warpIndex].tetmeshVerts = softbody.mPosition_InvMass;
        pxgSbPrimHeightfieldScratchWgsl[warpIndex].tetmeshTetIndices = softbody.mTetIndices;

        pxgSbPrimHeightfieldScratchWgsl[warpIndex].heightfieldTransform = heightfieldToWorld;

        const uint heightfieldData = heightfieldShape.hullOrMeshPtrLo;
        pxgSbPrimHeightfieldScratchWgsl[warpIndex].nbRows = pxgArenaU(heightfieldData + 0u);
        pxgSbPrimHeightfieldScratchWgsl[warpIndex].nbCols = pxgArenaU(heightfieldData + 4u);
        pxgSbPrimHeightfieldScratchWgsl[warpIndex].samples = heightfieldData + 8u;
    }

    pxgWaveBarrier();

    const uint tetmeshTetIndices = pxgSbPrimHeightfieldScratchWgsl[warpIndex].tetmeshTetIndices;
    const uint tetmeshVerts = pxgSbPrimHeightfieldScratchWgsl[warpIndex].tetmeshVerts;

    const uint4 tetIdx = pxgArenaLdUint4(tetmeshTetIndices + tetrahedronInd * 16u);

    float v = 0.0f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(tetIdx, elemId);

        const float4 v4 = pxgArenaLdFloat4(tetmeshVerts + index * 16u);

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vA[idxInWarp] = tetVert;

    PxgVec3 tetCenter;
    const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

    const uint nbRows = pxgSbPrimHeightfieldScratchWgsl[warpIndex].nbRows;
    const uint nbCols = pxgSbPrimHeightfieldScratchWgsl[warpIndex].nbCols;
    const uint samples = pxgSbPrimHeightfieldScratchWgsl[warpIndex].samples;

    PxgVec3 triLocV0;
    PxgVec3 triLocV1;
    PxgVec3 triLocV2;
    uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
    pxgCvxGetTriangleVertsWgsl(triLocV0, triLocV1, triLocV2, false, unusedAdj, triangleIdx,
        heightfieldShape.scale, nbRows, nbCols, samples);

    float p = 0.0f;
    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    if (idxInWarp < 3u)
    {
        p = pxgGet(heightfieldToWorld.p, idxInWarp);

        v0 = pxgGet(triLocV0, idxInWarp);
        v1 = pxgGet(triLocV1, idxInWarp);
        v2 = pxgGet(triLocV2, idxInWarp);
    }

    v0 = pxgSbPrimRotateR(v0, heightfieldToWorld.q, idxInWarp) + p;
    v1 = pxgSbPrimRotateR(v1, heightfieldToWorld.q, idxInWarp) + p;
    v2 = pxgSbPrimRotateR(v2, heightfieldToWorld.q, idxInWarp) + p;

    const PxgVec3 triVert0 = pxgVec3(pxgShfl(v0, 0u), pxgShfl(v0, 1u), pxgShfl(v0, 2u));
    const PxgVec3 triVert1 = pxgVec3(pxgShfl(v1, 0u), pxgShfl(v1, 1u), pxgShfl(v1, 2u));
    const PxgVec3 triVert2 = pxgVec3(pxgShfl(v2, 0u), pxgShfl(v2, 1u), pxgShfl(v2, 2u));
    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].vB[0] = triVert0;
        pxgSbPrimTetScratch[warpIndex].vB[1] = triVert1;
        pxgSbPrimTetScratch[warpIndex].vB[2] = triVert2;
    }

    const float avg = 1.0f / 3.0f;
    const float triWorldCenter = (v0 + v1 + v2) * avg;
    const PxgVec3 triCenter = pxgVec3(pxgShfl(triWorldCenter, 0u),
        pxgShfl(triWorldCenter, 1u), pxgShfl(triWorldCenter, 2u));

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].tetIndex0 = tetrahedronInd;
        pxgSbPrimTetScratch[warpIndex].tetIndex1 = triangleIdx;

        pxgSbPrimTetScratch[warpIndex].nbVertices0 = uint8_t(4);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = innerSphere;

        pxgSbPrimTetScratch[warpIndex].nbVertices1 = uint8_t(3);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = 0.000001f;

        pxgSbPrimTetScratch[warpIndex].searchDir = tetCenter - triCenter;

        pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;

        pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
    }

    pxgWaveBarrier();

    PxgSbPrimGjkBuffersB sbCtx;
    sbCtx.warpIndex = warpIndex;
    const uint result = pxgTetPrimitivesCollide2(sbCtx,
        pxgSbPrimTetScratch[warpIndex].searchDir, pxgSbPrimTetScratch[warpIndex].contactDistance,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

    const bool intersect = (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + heightfieldCacheRef * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + heightfieldCacheRef * 8u + 4u);
    const uint pairId1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    const PxgVec3 v20 = pxgSbPrimTetScratch[warpIndex].vB[2] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 v21 = pxgSbPrimTetScratch[warpIndex].vB[1] - pxgSbPrimTetScratch[warpIndex].vB[0];
    const PxgVec3 n = pxgNormalized(pxgCross(v20, v21));

    pxgSbPrimWriteContactNoBarycentricFullWarpWgsl(writer, intersect,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA,
        pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, 0.0f, n, true,
        pxgArenaF(restDistance + cmIdx * 4u), rigidIdLo, rigidIdHi, pairId1,
        heightfieldShape.materialIndex, idxInWarp);
}

void sb_heightfieldContactGenLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint softbodies, uint shapeToRigidRemapTable, uint stackPtr, uint midphasePairsNum, uint stackSizeBytes, uint stackSizeNeededOnDevice, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint stackSize = stackSizeBytes / 16u;
    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    const uint warpIndex = pxgWgUniform(groupThreadId.y);
    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        pxgSbHeightfieldCollisionWgsl(i, cmInputs, curPair, transformCache, contactDistance,
            restDistance, gpuShapes, softbodies, shapeToRigidRemapTable, warpIndex, writer,
            groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_heightfieldContactGenLaunch(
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
    uint stackSizeNeededOnDevice,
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
        sb_heightfieldContactGenLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, softbodies, shapeToRigidRemapTable, stackPtr, midphasePairsNum, stackSizeBytes, stackSizeNeededOnDevice, writer, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// sbClothCollision, arena form.

void pxgSbClothCollisionWgsl(uint globalWarpIndex, uint cmInputs, uint4 curPair,
    uint transformCache, uint contactDistance, uint gpuShapes, uint softbodies, uint clothes,
    uint warpIndex, uint filterPairs, uint nbFilterPairs, PxgSoftBodyContactWriterWgsl writer,
    uint idxInWarp)
{
    const uint cmIdx = curPair.x;
    const uint tetrahedronInd = curPair.y;
    const uint triangleInd = curPair.z;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl clothShape;
    uint softbodyCacheRef;
    uint clothCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

    const PxsCachedTransformWgsl clothTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);

    const PxgTransform clothToWorld = clothTransformCache.transform;

    const float cDistance = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + clothCacheRef * 4u);

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);

    if (idxInWarp == 0u)
    {
        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[0] = softbody.mPosition_InvMass;
        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[0] = softbody.mTetIndices;
        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshSurfaceHints[0] = softbody.mTetMeshSurfaceHint;

        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[1] = cloth.mPosition_InvMass;
        pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[1] = cloth.mTriangleVertexIndices;
    }

    pxgWaveBarrier();

    const uint tetmeshTetIndices0 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[0];
    const uint tetmeshTetIndices1 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshTetIndices[1];
    const uint tetmeshVerts0 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[0];
    const uint tetmeshVerts1 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshVerts[1];
    const uint tetmeshSurfaceHints0 = pxgSbPrimSbsbScratchWgsl[warpIndex].tetmeshSurfaceHints[0];

    const uint softBodyMask = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);
    const uint softBodyFullMask =
        pxgCvxEncodeSoftBodyIndex(softbodyId, PXG_MAX_NB_DEFORMABLE_VOLUME_TET);
    const uint4 triVertInds = pxgArenaLdUint4(tetmeshTetIndices1 + triangleInd * 16u);

    const uint clothMask0 = pxgCvxEncodeClothIndex(clothId, triVertInds.x);
    const uint clothMask1 = pxgCvxEncodeClothIndex(clothId, triVertInds.y);
    const uint clothMask2 = pxgCvxEncodeClothIndex(clothId, triVertInds.z);
    const uint clothFullMask = pxgCvxEncodeClothIndex(clothId, PXG_MAX_NB_DEFORMABLE_SURFACE_TRI);

    if (pxgWgUniformB(pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyMask, clothFullMask)))
        return;

    const bool skipTriangle =
        (pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyFullMask, clothMask0) ||
            pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyMask, clothMask0)) &&
        (pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyFullMask, clothMask1) ||
            pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyMask, clothMask1)) &&
        (pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyFullMask, clothMask2) ||
            pxgSbPrimFindNonRigidWgsl(filterPairs, nbFilterPairs, softBodyMask, clothMask2));

    if (pxgWgUniformB(skipTriangle))
        return;

    const uint4 tetIdx = pxgArenaLdUint4(tetmeshTetIndices0 + tetrahedronInd * 16u);

    float v = 0.0f;
    if (idxInWarp < 12u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(tetIdx, elemId);

        const float4 v4 = pxgArenaLdFloat4(tetmeshVerts0 + index * 16u);

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    const uint elemBase = idxInWarp < 4u ? (idxInWarp * 3u) : 0u;
    const PxgVec3 tetVert = pxgVec3(pxgShfl(v, elemBase), pxgShfl(v, elemBase + 1u),
        pxgShfl(v, elemBase + 2u));
    if (idxInWarp < 4u)
        pxgSbPrimTetScratch[warpIndex].vA[idxInWarp] = tetVert;

    PxgVec3 tetCenter;
    const float innerSphere = pxgSbPrimComputeInnerSphereWarp(v, tetCenter);

    const uint4 triIdx = pxgArenaLdUint4(tetmeshTetIndices1 + triangleInd * 16u);
    if (idxInWarp < 9u)
    {
        const uint elemId = idxInWarp / 3u;
        const uint index = pxgSbPrimGetUint4(triIdx, elemId);

        const float4 v4 = pxgArenaLdFloat4(tetmeshVerts1 + index * 16u);

        const uint ind = idxInWarp % 3u;
        v = ind == 0u ? v4.x : (ind == 1u ? v4.y : v4.z);
    }

    float p = 0.0f;
    if (idxInWarp < 3u)
        p = pxgGet(clothToWorld.p, idxInWarp);

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    {
        float m = v;
        v0 = pxgSbPrimRotateR(m, clothToWorld.q, idxInWarp) + p;

        m = pxgShfl(v, idxInWarp + 3u);
        v1 = pxgSbPrimRotateR(m, clothToWorld.q, idxInWarp) + p;

        m = pxgShfl(v, idxInWarp + 6u);
        v2 = pxgSbPrimRotateR(m, clothToWorld.q, idxInWarp) + p;
    }

    const PxgVec3 triVert0 = pxgVec3(pxgShfl(v0, 0u), pxgShfl(v0, 1u), pxgShfl(v0, 2u));
    const PxgVec3 triVert1 = pxgVec3(pxgShfl(v1, 0u), pxgShfl(v1, 1u), pxgShfl(v1, 2u));
    const PxgVec3 triVert2 = pxgVec3(pxgShfl(v2, 0u), pxgShfl(v2, 1u), pxgShfl(v2, 2u));
    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].vB[0] = triVert0;
        pxgSbPrimTetScratch[warpIndex].vB[1] = triVert1;
        pxgSbPrimTetScratch[warpIndex].vB[2] = triVert2;
    }

    const float avg = 1.0f / 3.0f;
    const float triWorldCenter = (v0 + v1 + v2) * avg;
    const PxgVec3 triCenter = pxgVec3(pxgShfl(triWorldCenter, 0u),
        pxgShfl(triWorldCenter, 1u), pxgShfl(triWorldCenter, 2u));

    if (idxInWarp == 0u)
    {
        pxgSbPrimTetScratch[warpIndex].tetIndex0 = tetrahedronInd;
        pxgSbPrimTetScratch[warpIndex].tetIndex1 = triangleInd;

        pxgSbPrimTetScratch[warpIndex].nbVertices0 = uint8_t(4);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0 = innerSphere;

        pxgSbPrimTetScratch[warpIndex].nbVertices1 = uint8_t(3);
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1 = 0.000001f;

        pxgSbPrimTetScratch[warpIndex].searchDir = tetCenter - triCenter;

        pxgSbPrimTetScratch[warpIndex].contactDistance = cDistance;

        pxgSbPrimTetScratch[warpIndex].cachedData.size = 0u;
    }

    pxgWaveBarrier();

    PxgSbPrimGjkBuffersB sbCtx;
    sbCtx.warpIndex = warpIndex;
    const uint result = pxgTetPrimitivesCollide2(sbCtx,
        pxgSbPrimTetScratch[warpIndex].searchDir, pxgSbPrimTetScratch[warpIndex].contactDistance,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius0,
        pxgSbPrimTetScratch[warpIndex].inSphereRadius1,
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices0),
        uint(pxgSbPrimTetScratch[warpIndex].nbVertices1));

    bool intersect = (result == PXG_GJK_RESULT_OVERLAP || result == PXG_GJK_RESULT_CLOSE);
    float4 barycentric0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 barycentric1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (intersect)
    {
        intersect = pxgDefComputeTetBarycentric(pxgSbPrimTetScratch[warpIndex].vA[0],
            pxgSbPrimTetScratch[warpIndex].vA[1], pxgSbPrimTetScratch[warpIndex].vA[2],
            pxgSbPrimTetScratch[warpIndex].vA[3],
            pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA, barycentric1, 1e-5f);
        if (intersect)
        {
            intersect = pxgSbPrimComputeTriangleBarycentric(pxgSbPrimTetScratch[warpIndex].vB[0],
                pxgSbPrimTetScratch[warpIndex].vB[1], pxgSbPrimTetScratch[warpIndex].vB[2],
                pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, barycentric0);
        }
    }

    bool keep = false;
    if (intersect)
    {
        const uint tetMask = pxgArenaLdU8(tetmeshSurfaceHints0 + tetrahedronInd);

        if (idxInWarp < 4u)
        {
            if ((tetMask & (1u << idxInWarp)) != 0u)
            {
                const uint startIndex = uint(0u - idxInWarp) & 3u;
                const PxgVec3 tv0 = pxgSbPrimTetScratch[warpIndex].vA[startIndex];
                const PxgVec3 tv1 = pxgSbPrimTetScratch[warpIndex].vA[(startIndex + 1u) & 3u];
                const PxgVec3 tv2 = pxgSbPrimTetScratch[warpIndex].vA[(startIndex + 2u) & 3u];
                const PxgVec3 otherV = pxgSbPrimTetScratch[warpIndex].vA[(startIndex + 3u) & 3u];

                PxgVec3 normal = pxgCross(tv1 - tv0, tv2 - tv0);
                if (pxgDot(otherV - tv0, normal) < 0.0f)
                    normal = -normal;

                const PxgVec3 n = pxgSbPrimTetScratch[warpIndex].gjkOutput.direction;

                if (pxgDot(normal, n) < 0.0f)
                    keep = true;
            }
        }
    }

    intersect = pxgBallot(keep) != 0u;

    uint index = 0xffffffffu;
    if (idxInWarp == 0u && intersect)
    {
        index = pxgAtomicAddU32Wgsl(writer.totalContactCount, 1u);
        if (index >= writer.maxContacts)
            index = 0xffffffffu;
    }

    index = pxgShfl(index, 0u);

    const uint pairId0 = pxgCvxEncodeClothIndex(clothId, triangleInd);
    const uint pairId1 = pxgCvxEncodeSoftBodyIndex(softbodyId, tetrahedronInd);

    float witnessA = 0.0f;
    float witnessB = 0.0f;
    float normalC = 0.0f;
    if (idxInWarp < 3u)
    {
        witnessA = pxgGet(pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointA, idxInWarp);
        witnessB = pxgGet(pxgSbPrimTetScratch[warpIndex].gjkOutput.closestPointB, idxInWarp);
        normalC = pxgGet(pxgSbPrimTetScratch[warpIndex].gjkOutput.direction, idxInWarp);
    }
    float pen = (witnessB - witnessA) * normalC;
    pen = pxgShfl(pen, 0u) + pxgShfl(pen, 1u) + pxgShfl(pen, 2u);

    const float4 outPoint = float4(pxgShfl(witnessB, 0u), pxgShfl(witnessB, 1u),
        pxgShfl(witnessB, 2u), 0.0f);
    const float4 outNormalPen = float4(pxgShfl(-normalC, 0u), pxgShfl(-normalC, 1u),
        pxgShfl(-normalC, 2u), pen);

    if (index != 0xffffffffu)
    {
        pxgSbPrimSoftBodyWriteContactWgsl(writer, index, outPoint, outNormalPen, barycentric0,
            barycentric1, pairId0, pairId1);
    }
}

void sb_clothContactGenLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint gpuShapes, uint softbodies, uint clothes, uint stackPtr, uint midphasePairsNum, uint stackSizeBytes, uint filterPairs, uint nbFilterPairs, uint stackSizeNeededOnDevice, PxgSoftBodyContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint stackSize = stackSizeBytes / 16u;
    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    const uint warpIndex = pxgWgUniform(groupThreadId.y);
    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        pxgSbClothCollisionWgsl(i, cmInputs, curPair, transformCache, contactDistance, gpuShapes,
            softbodies, clothes, warpIndex, filterPairs, nbFilterPairs, writer, groupThreadId.x);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_clothContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint softbodies,
    uint clothes,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeBytes,
    uint filterPairs,
    uint nbFilterPairs,
    uint stackSizeNeededOnDevice,
    PxgSoftBodyContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        sb_clothContactGenLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, contactDistance, gpuShapes, softbodies, clothes, stackPtr, midphasePairsNum, stackSizeBytes, filterPairs, nbFilterPairs, stackSizeNeededOnDevice, writer, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
#endif

#endif
