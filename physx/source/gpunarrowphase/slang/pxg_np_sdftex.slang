// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of the two remaining `SparseSDFTexture` kernels:
//   gpunarrowphase/src/CUDA/convexMeshMidphase.cu  `evaluatePointDistancesSDFBatch`
//   gpunarrowphase/src/CUDA/femClothPrimitives.cu   `cloth_sdfMeshContactGenLaunch`
//
// Both sample the SDF through `CUtexObject` (`tex3D<float>`). Slang has no
// filtered 3D-texture builtin, so the sample is `pxgPartTex3D` from
// `pxg_np_particle.slang`: a `__target_intrinsic(cuda, ...)` declaration with a
// `return 0.0f` fallback body. The CUDA target substitutes the CUDA runtime
// API; every other target keeps the fallback, so these two kernels are
// CUDA-only and the SPIR-V gate is a compile gate for them.
//
// Everything else comes from the read-only device layers: the
// `SparseSDFTexture` mirror and the SDF helpers (`pxgPartSdfDistance`,
// `pxgPartVolumeGrad`, `pxgPartDoTriangleSDFCollision`) from
// `pxg_np_particle.slang`, the narrow-band traversal
// (`pxgTtFindInterestingTrianglesA`, `pxgTtGetTriangleVertices`) from
// `pxg_np_tritri.slang`, and `PxgFEMContactWriter` / `pxgFcpComputeBarycentric`
// / `pxgFcpNormalizeSafe` from `pxg_np_femclothprim.slang`.

#ifndef PXG_NP_SDFTEX_SLANG_H
#define PXG_NP_SDFTEX_SLANG_H

#include "pxg_np_tritri.slang"
#include "pxg_np_femclothprim.slang"

static const uint PXG_SDFTEX_BLOCK_SIZE = 1024u;
static const uint PXG_SDFTEX_NUM_WARPS = PXG_SDFTEX_BLOCK_SIZE / PXG_WARP_SIZE;

// `groupshared` variables are file scope in Slang, so every `__shared__`
// buffer of the reference is a single file-scope array here. `PxgTriangleMesh`
// and `PxgPartSparseSDFTexture` hold device pointers, and SPIR-V rejects
// `groupshared` structs with device-pointer members (`error[E58003]`), so both
// live in byte buffers that are reinterpreted at the use site.
groupshared PxgShape pxgSdfTexShapeS;

// ---------------------------------------------------------------------------
// convexMeshMidphase.cu: evaluatePointDistancesSDFBatch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void evaluatePointDistancesSDFBatch(
    PxgShape* gpuShapes,
    uint* shapeRefsSDF,
    PxgVec4* localPositionsConcatenated,
    uint* pointCountPerShape,
    uint maxPointCount,
    PxgVec4* localGradientAndSDFValueConcatenated,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint batchId = groupId.y;

    const uint shapeRef0 = shapeRefsSDF[batchId];
    PxgVec4* localPositions = &localPositionsConcatenated[batchId * maxPointCount];
    const uint numSamplePositions = pointCountPerShape[batchId];
    PxgVec4* localGradientAndSDFValue = &localGradientAndSDFValueConcatenated[batchId * maxPointCount];

    if (groupThreadId.x < 32u)
        pxgShapeReadWarp(pxgSdfTexShapeS, gpuShapes + shapeRef0);

    GroupMemoryBarrierWithGroupSync();

    PxgTriangleMesh mesh0;
    pxgPartReadTriangleMesh(pxgSdfTexShapeS, mesh0);
    const PxgPartSparseSDFTexture sdfTexture = pxgPartSdfTextureInitialize(mesh0);

    const uint i = groupThreadId.x + groupId.x * groupDim.x;

    if (i >= numSamplePositions)
        return;

    const PxgVec3 localPos = pxgTtVec4XYZ(localPositions[i]);
    PxgVec3 gradient = pxgPartVolumeGrad(sdfTexture, localPos);
    pxgFcpNormalizeSafe(gradient);
    const float signedDistance = pxgPartSdfDistance(sdfTexture, localPos);
    localGradientAndSDFValue[i] = pxgVec4(gradient.x, gradient.y, gradient.z, signedDistance);
}
#endif

// ---------------------------------------------------------------------------
// femClothPrimitives.cu: cloth_sdfMeshContactGenLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_sdfMeshContactGenLaunch(
    uint numWorkItems,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistances,
    float* restDistances,
    PxgShape* gpuShapes,
    PxgFEMCloth* clothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint pairIdx = groupId.x;

    if (pairIdx >= numWorkItems)
        return;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, pairIdx);

    PxgShape shape0;
    pxgShapeReadWarp(shape0, gpuShapes + npWorkItem.shapeRef0);

    PxgShape shape1;
    pxgShapeReadWarp(shape1, gpuShapes + npWorkItem.shapeRef1);

    PxgShape trimeshShape;
    PxgShape clothShape;
    uint trimeshCacheRef;
    uint clothCacheRef;

    if (shape0.particleOrSoftbodyId != 0xffffffffu)
    {
        clothShape = shape0;
        trimeshShape = shape1;

        clothCacheRef = npWorkItem.transformCacheRef0;
        trimeshCacheRef = npWorkItem.transformCacheRef1;
    }
    else
    {
        clothShape = shape1;
        trimeshShape = shape0;

        clothCacheRef = npWorkItem.transformCacheRef1;
        trimeshCacheRef = npWorkItem.transformCacheRef0;
    }

    PxsCachedTransform trimeshTransformCache;
    pxgCachedTransformReadWarp(trimeshTransformCache, transformCache + trimeshCacheRef);

    PxsCachedTransform clothTransformCache;
    pxgCachedTransformReadWarp(clothTransformCache, transformCache + clothCacheRef);

    PxgTriangleMesh triangleMesh;
    pxgPartReadTriangleMesh(trimeshShape, triangleMesh);
    const PxgPartSparseSDFTexture sdfTexture = pxgPartSdfTextureInitialize(triangleMesh);

    const float contactDistance = contactDistances[npWorkItem.transformCacheRef0] +
        contactDistances[npWorkItem.transformCacheRef1];
    const float rest = restDistances[pairIdx];

    float cullScale = contactDistance;
    cullScale /= min(trimeshShape.scale.scale.x,
        min(trimeshShape.scale.scale.y, trimeshShape.scale.scale.z));

    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth cloth = clothes[clothId];

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgTransform clothToTrimeshTransform = pxgFcpTransformMultiply(
        pxgDefTransformGetInverse(trimeshToWorld), clothTransformCache.transform);

    PxgMeshScale unitScale;
    unitScale.scale = pxgVec3One();
    unitScale.rotation = pxgQuat(0.f, 0.f, 0.f, 1.f);

    const uint nbClothTriangles = cloth.mNbTriangles;
    for (uint i = 0u; i < nbClothTriangles;)
    {
        const uint nbFoundTriangles = pxgTtFindInterestingTrianglesA(nbClothTriangles,
            cloth.mTriangleVertexIndices, cloth.mPosition_InvMass, unitScale, trimeshShape.scale,
            cullScale, sdfTexture, clothToTrimeshTransform, i, 0u,
            PXG_SDFTEX_NUM_WARPS, groupThreadId, groupDim);

        bool candidateContact = false;
        PxgVec3 pos = pxgVec3Zero();
        PxgVec3 normal = pxgVec3Zero();
        float sep = 0.f;
        float4 tBarycentric = float4(0.f, 0.f, 0.f, 0.f);

        const uint ind = groupThreadId.x < nbFoundTriangles
            ? pxgTtTriangleIndicesS[groupThreadId.x].x : nbClothTriangles;
        const uint subInd = groupThreadId.x < nbFoundTriangles
            ? pxgTtTriangleIndicesS[groupThreadId.x].y : 0u;

        PxgNodeIndex rigidId;
        rigidId.mInd = 0ull;

        if (ind < nbClothTriangles)
        {
            rigidId = shapeToRigidRemapTable[trimeshCacheRef];

            const uint4 triangle = cloth.mTriangleVertexIndices[ind];
            const uint clothMask0 = pxgCvxEncodeClothIndex(clothId, triangle.x);
            const uint clothMask1 = pxgCvxEncodeClothIndex(clothId, triangle.y);
            const uint clothMask2 = pxgCvxEncodeClothIndex(clothId, triangle.z);

            // If all verts are in the filter pair list, the rigid shape /
            // triangle pair does not need contacts.
            const bool skipTriangle =
                pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask0) &&
                pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask1) &&
                pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask2);

            if (!skipTriangle)
            {
                PxgVec3 v0;
                PxgVec3 v1;
                PxgVec3 v2;
                pxgTtGetTriangleVertices(cloth.mTriangleVertexIndices, cloth.mPosition_InvMass,
                    unitScale, clothToTrimeshTransform, ind, subInd, v0, v1, v2);
                v0 = pxgVertex2Shape(v0, trimeshShape.scale.scale, trimeshShape.scale.rotation);
                v1 = pxgVertex2Shape(v1, trimeshShape.scale.scale, trimeshShape.scale.rotation);
                v2 = pxgVertex2Shape(v2, trimeshShape.scale.scale, trimeshShape.scale.rotation);

                PxgVec3 dir;
                sep = pxgPartDoTriangleSDFCollision(sdfTexture, v0, v1, v2, pos, dir, cullScale);

                pxgFcpComputeBarycentric(v0, v1, v2, pos, tBarycentric);

                pos = pxgVertex2Shape(pos, trimeshShape.scale.scale, trimeshShape.scale.rotation);

                if (sep < cullScale)
                {
                    // `dir` is already normalized.
                    dir = pxgVertex2ShapeNormalVector(dir, trimeshShape.scale.scale,
                        trimeshShape.scale.rotation);

                    float m = pxgMagnitudeSquared(dir);
                    if (m > 0.0f)
                    {
                        m = 1.0f / sqrt(m);
                        sep = sep * m;
                        dir = dir * m;
                    }

                    candidateContact = sep < contactDistance;

                    if (candidateContact)
                        normal = dir;
                }
            }
        }

        const uint contactIndex = pxgPartGlobalScanExclusive(candidateContact,
            writer.totalContactCount, PXG_SDFTEX_NUM_WARPS, groupThreadId.x);

        if (candidateContact)
        {
            normal = pxgQuatRotate(trimeshToWorld.q, normal);
            pos = pxgTransformPoint(trimeshToWorld, pos);

            const uint64_t pairInd0 = rigidId.mInd;
            const uint pairInd1 = pxgCvxEncodeClothIndex(clothId, ind);

            const float4 normalPen = float4(normal.x, normal.y, normal.z, sep);
            const float4 contact = float4(pos.x, pos.y, pos.z, rest);

            pxgFemWriteRigidVsDeformableContact(&writer, contactIndex, contact, normalPen,
                tBarycentric, pairInd0, pairInd1, trimeshShape.materialIndex, rigidId.mInd);
        }
    }
}
#endif

#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void evaluatePointDistancesSDFBatch(
    uint gpuShapes,
    uint shapeRefsSDF,
    uint localPositionsConcatenated,
    uint pointCountPerShape,
    uint maxPointCount,
    uint localGradientAndSDFValueConcatenated,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint batchId = groupId.y;

    const uint shapeRef0 = pxgArenaU(shapeRefsSDF + batchId * 4u);
    const uint localPositions = localPositionsConcatenated + batchId * maxPointCount * 16u;

    const uint numSamplePositions = pxgArenaU(pointCountPerShape + batchId * 4u);
    const uint localGradientAndSDFValue =
        localGradientAndSDFValueConcatenated + batchId * maxPointCount * 16u;

    if (groupThreadId.x < 32u)
        pxgShapeReadWarpWgsl(pxgSdfTexShapeSWgsl, gpuShapes + shapeRef0 * 48u);

    GroupMemoryBarrierWithGroupSync();

    PxgTriangleMeshWgsl mesh0;
    pxgPartReadTriangleMeshWgsl(pxgSdfTexShapeSWgsl, mesh0);
    const PxgPartSparseSDFTextureWgsl sdfTexture = pxgPartSdfTextureInitializeWgsl(mesh0);

    const uint i = groupThreadId.x + groupId.x * blockDimX;

    if (i >= numSamplePositions)
        return;

    const float4 lp4 = pxgArenaLdFloat4(localPositions + i * 16u);
    const PxgVec3 localPos = pxgVec3(lp4.x, lp4.y, lp4.z);
    PxgVec3 gradient = pxgPartVolumeGradWgsl(sdfTexture, localPos);
    pxgFcpNormalizeSafeWgsl(gradient);
    const float signedDistance = pxgPartSdfDistanceWgsl(sdfTexture, localPos);
    pxgArenaStFloat4(localGradientAndSDFValue + i * 16u,
        float4(gradient.x, gradient.y, gradient.z, signedDistance));
}
#endif

#if PXG_WGSL
groupshared uint pxgSdftexCurTriSWgsl;
groupshared uint pxgSdftexNbTrisSWgsl;

[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_sdfMeshContactGenLaunch(
    uint numWorkItems,
    uint cmInputs,
    uint transformCache,
    uint contactDistances,
    uint restDistances,
    uint gpuShapes,
    uint clothes,
    uint shapeToRigidRemapTable,
    uint filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint pairIdx = groupId.x;

    if (pairIdx >= numWorkItems)
        return;

    PxgContactManagerInputWgsl npWorkItem;
    pxgContactManagerInputReadWarpWgsl(npWorkItem, cmInputs + pairIdx * 16u);

    PxgShapeWgsl shape0;
    pxgShapeReadWarpWgsl(shape0, gpuShapes + npWorkItem.shapeRef0 * 48u);

    PxgShapeWgsl shape1;
    pxgShapeReadWarpWgsl(shape1, gpuShapes + npWorkItem.shapeRef1 * 48u);

    PxgShapeWgsl trimeshShape;
    PxgShapeWgsl clothShape;
    uint trimeshCacheRef;
    uint clothCacheRef;

    if (shape0.particleOrSoftbodyId != 0xffffffffu)
    {
        clothShape = shape0;
        trimeshShape = shape1;
        clothCacheRef = npWorkItem.transformCacheRef0;
        trimeshCacheRef = npWorkItem.transformCacheRef1;
    }
    else
    {
        clothShape = shape1;
        trimeshShape = shape0;
        clothCacheRef = npWorkItem.transformCacheRef1;
        trimeshCacheRef = npWorkItem.transformCacheRef0;
    }

    PxsCachedTransformWgsl trimeshTransformCache;
    pxgCachedTransformReadWarpWgsl(trimeshTransformCache, transformCache + trimeshCacheRef * 32u);

    PxsCachedTransformWgsl clothTransformCache;
    pxgCachedTransformReadWarpWgsl(clothTransformCache, transformCache + clothCacheRef * 32u);

    PxgTriangleMeshWgsl triangleMesh;
    pxgPartReadTriangleMeshWgsl(trimeshShape, triangleMesh);
    const PxgPartSparseSDFTextureWgsl sdfTexture = pxgPartSdfTextureInitializeWgsl(triangleMesh);

    const float contactDistance = pxgArenaF(contactDistances + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistances + npWorkItem.transformCacheRef1 * 4u);
    const float rest = pxgArenaF(restDistances + pairIdx * 4u);

    float cullScale = contactDistance;
    cullScale /= min(trimeshShape.scale.scale.x,
        min(trimeshShape.scale.scale.y, trimeshShape.scale.scale.z));

    const uint clothId = clothShape.particleOrSoftbodyId;
    const uint cloth = clothes + clothId * 400u;
    const uint clothVerts = pxgArenaLdFEMClothWgsl(cloth).mPosition_InvMass;
    const uint clothTris = pxgArenaLdFEMClothWgsl(cloth).mTriangleVertexIndices;
    const uint nbClothTriangles = pxgArenaLdFEMClothWgsl(cloth).mNbTriangles;

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgTransform clothToTrimeshTransform = pxgFcpTransformMultiply(
        pxgDefTransformGetInverse(trimeshToWorld), clothTransformCache.transform);

    PxgMeshScale unitScale;
    unitScale.scale = pxgVec3One();
    unitScale.rotation = pxgQuat(0.f, 0.f, 0.f, 1.f);

    if (groupThreadId.x == 0u)
    {
        pxgSdftexCurTriSWgsl = 0u;
        pxgSdftexNbTrisSWgsl = nbClothTriangles;
    }
    GroupMemoryBarrierWithGroupSync();

    while (pxgWgUniformB(pxgSdftexCurTriSWgsl < pxgSdftexNbTrisSWgsl))
    {
        uint i = pxgWgUniform(pxgSdftexCurTriSWgsl);
        const uint nbFoundTriangles = pxgTtFindInterestingTrianglesAWgsl(nbClothTriangles,
            clothTris, clothVerts, unitScale, trimeshShape.scale, cullScale, sdfTexture,
            clothToTrimeshTransform, i, 0u, PXG_SDFTEX_NUM_WARPS, groupThreadId, uint3(blockDimX, 1u, 1u));
        if (groupThreadId.x == 0u)
            pxgSdftexCurTriSWgsl = i;
        GroupMemoryBarrierWithGroupSync();

        bool candidateContact = false;
        PxgVec3 pos = pxgVec3Zero();
        PxgVec3 normal = pxgVec3Zero();
        float sep = 0.f;
        float4 tBarycentric = float4(0.f, 0.f, 0.f, 0.f);

        const uint ind = groupThreadId.x < nbFoundTriangles
            ? pxgTtTriangleIndicesSWgsl[groupThreadId.x][0] : nbClothTriangles;
        const uint subInd = groupThreadId.x < nbFoundTriangles
            ? pxgTtTriangleIndicesSWgsl[groupThreadId.x][1] : 0u;

        uint rigidIdLo = 0u;
        uint rigidIdHi = 0u;

        if (ind < nbClothTriangles)
        {
            rigidIdLo = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u);
            rigidIdHi = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u + 4u);

            const uint4 triangle = pxgArenaLdUint4(clothTris + ind * 16u);
            const uint clothMask0 = pxgCvxEncodeClothIndexWgsl(clothId, triangle.x);
            const uint clothMask1 = pxgCvxEncodeClothIndexWgsl(clothId, triangle.y);
            const uint clothMask2 = pxgCvxEncodeClothIndexWgsl(clothId, triangle.z);

            const bool skipTriangle =
                pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask0) &&
                pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask1) &&
                pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask2);

            if (!skipTriangle)
            {
                PxgVec3 v0;
                PxgVec3 v1;
                PxgVec3 v2;
                pxgTtGetTriangleVerticesWgsl(clothTris, clothVerts, unitScale, clothToTrimeshTransform,
                    ind, subInd, v0, v1, v2);
                v0 = pxgVertex2Shape(v0, trimeshShape.scale.scale, trimeshShape.scale.rotation);
                v1 = pxgVertex2Shape(v1, trimeshShape.scale.scale, trimeshShape.scale.rotation);
                v2 = pxgVertex2Shape(v2, trimeshShape.scale.scale, trimeshShape.scale.rotation);

                PxgVec3 dir;
                sep = pxgPartDoTriangleSDFCollisionWgsl(sdfTexture, v0, v1, v2, pos, dir, cullScale);

                pxgFcpComputeBarycentric(v0, v1, v2, pos, tBarycentric);

                pos = pxgVertex2Shape(pos, trimeshShape.scale.scale, trimeshShape.scale.rotation);

                if (sep < cullScale)
                {
                    dir = pxgVertex2ShapeNormalVector(dir, trimeshShape.scale.scale,
                        trimeshShape.scale.rotation);

                    float m = pxgMagnitudeSquared(dir);
                    if (m > 0.0f)
                    {
                        m = 1.0f / sqrt(m);
                        sep = sep * m;
                        dir = dir * m;
                    }

                    candidateContact = sep < contactDistance;
                    if (candidateContact)
                        normal = dir;
                }
            }
        }

        const uint contactIndex = pxgPartGlobalScanExclusiveWgsl(candidateContact ? 1u : 0u,
            writer.totalContactCount, PXG_SDFTEX_NUM_WARPS, groupThreadId.x);

        if (candidateContact)
        {
            normal = pxgQuatRotate(trimeshToWorld.q, normal);
            pos = pxgTransformPoint(trimeshToWorld, pos);

            const uint pairInd1 = pxgCvxEncodeClothIndexWgsl(clothId, ind);

            const float4 normalPen = float4(normal.x, normal.y, normal.z, sep);
            const float4 contact = float4(pos.x, pos.y, pos.z, rest);

            pxgFemWriteRigidVsDeformableContactWgsl(writer, contactIndex, contact, normalPen,
                tBarycentric, rigidIdLo, rigidIdHi, pairInd1, trimeshShape.materialIndex, rigidIdLo,
                rigidIdHi);
        }
    }
}
#endif
