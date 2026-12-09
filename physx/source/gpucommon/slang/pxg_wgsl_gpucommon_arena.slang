// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// gpucommon payload structs + WGSL arena accessors.
//
// The structs are target-independent (they mirror the host layouts); the
// accessors only exist for the WGSL arena ABI, where a device pointer is a
// 32-bit byte offset into `gPxgArena`. `pxg_runtime.slang` owns the arena
// buffer, the scalar/vector accessors and the PXG_LD/PXG_ST macros.

#ifndef PXG_WGSL_GPUCOMMON_ARENA_SLANG_H
#define PXG_WGSL_GPUCOMMON_ARENA_SLANG_H

#include "pxg_runtime.slang"

// PxgCopyDesc in PxgCopyDesc.h: four 8-byte words, 16-byte aligned.
// WGSL has no 64-bit integers (wgpu-native exposes no shader-int64), and every
// device pointer is a 32-bit arena offset, so the WGSL mirror keeps the same
// 32-byte layout with the high halves as padding.
#if PXG_WGSL
struct PxgCopyDesc
{
    uint dest;
    uint destHi;
    uint source;
    uint sourceHi;
    uint bytes;
    uint bytesHi;
    uint pad;
    uint padHi;
};
#else
struct PxgCopyDesc
{
    uint64_t dest;
    uint64_t source;
    uint64_t bytes;
    uint64_t pad;
};
#endif

// PxTriangleMeshEmbeddingInfo / PxTetrahedronMeshEmbeddingInfo in
// PxDeformableSkinning.h. Both are 16 bytes.
struct PxTriangleMeshEmbeddingInfo
{
    float2 uv;
    float offsetAlongInterpolatedNormal;
    uint guideTriangleId;
};

struct PxTetrahedronMeshEmbeddingInfo
{
    PxgVec3 uvw;
    uint guideTetrahedronId;
};

// PxTypedBoundedData<PxVec3> mirrors used by the skinning kernels.
struct PxTrimeshSkinningGpuData
{
    PxgVec3BoundedData guideVerticesD;
    PxgVec3BoundedData guideNormalsD;
#if PXG_WGSL
    uint guideTrianglesD;
    uint skinningInfoPerVertexD;
#else
    uint* guideTrianglesD;
    PxTriangleMeshEmbeddingInfo* skinningInfoPerVertexD;
#endif
    PxgVec3BoundedData skinnedVerticesD;
    float halfSurfaceThickness;
    uint nbGuideTriangles;
};

struct PxTetmeshSkinningGpuData
{
    PxgVec3BoundedData guideVerticesD;
#if PXG_WGSL
    uint guideTetrahedraD;
    uint skinningInfoPerVertexD;
#else
    uint* guideTetrahedraD;
    PxTetrahedronMeshEmbeddingInfo* skinningInfoPerVertexD;
#endif
    PxgVec3BoundedData skinnedVerticesD;
};

#if PXG_WGSL

PxgCopyDesc pxgArenaLdCopyDesc(uint w)
{
    PxgCopyDesc d;
    d.dest = pxgArenaU(w);
    d.destHi = pxgArenaU(w + 4u);
    d.source = pxgArenaU(w + 8u);
    d.sourceHi = pxgArenaU(w + 12u);
    d.bytes = pxgArenaU(w + 16u);
    d.bytesHi = pxgArenaU(w + 20u);
    d.pad = pxgArenaU(w + 24u);
    d.padHi = pxgArenaU(w + 28u);
    return d;
}
void pxgArenaStCopyDesc(uint w, PxgCopyDesc d)
{
    pxgArenaSetU(w, d.dest);
    pxgArenaSetU(w + 4u, d.destHi);
    pxgArenaSetU(w + 8u, d.source);
    pxgArenaSetU(w + 12u, d.sourceHi);
    pxgArenaSetU(w + 16u, d.bytes);
    pxgArenaSetU(w + 20u, d.bytesHi);
    pxgArenaSetU(w + 24u, d.pad);
    pxgArenaSetU(w + 28u, d.padHi);
}

PxTriangleMeshEmbeddingInfo pxgArenaLdTriEmbedding(uint w)
{
    PxTriangleMeshEmbeddingInfo e;
    e.uv = pxgArenaLdFloat2(w);
    e.offsetAlongInterpolatedNormal = pxgArenaF(w + 8u);
    e.guideTriangleId = pxgArenaU(w + 12u);
    return e;
}
void pxgArenaStTriEmbedding(uint w, PxTriangleMeshEmbeddingInfo e)
{
    pxgArenaStFloat2(w, e.uv);
    pxgArenaSetF(w + 8u, e.offsetAlongInterpolatedNormal);
    pxgArenaSetU(w + 12u, e.guideTriangleId);
}

PxTetrahedronMeshEmbeddingInfo pxgArenaLdTetEmbedding(uint w)
{
    PxTetrahedronMeshEmbeddingInfo e;
    e.uvw = pxgArenaLdVec3(w);
    e.guideTetrahedronId = pxgArenaU(w + 12u);
    return e;
}
void pxgArenaStTetEmbedding(uint w, PxTetrahedronMeshEmbeddingInfo e)
{
    pxgArenaStVec3(w, e.uvw);
    pxgArenaSetU(w + 12u, e.guideTetrahedronId);
}

PxTrimeshSkinningGpuData pxgArenaLdTrimeshSkinning(uint w)
{
    PxTrimeshSkinningGpuData d;
    d.guideVerticesD = pxgArenaLdBoundedData(w);
    d.guideNormalsD = pxgArenaLdBoundedData(w + 16u);
    d.guideTrianglesD = pxgArenaU(w + 32u);
    d.skinningInfoPerVertexD = pxgArenaU(w + 40u);
    d.skinnedVerticesD = pxgArenaLdBoundedData(w + 48u);
    d.halfSurfaceThickness = pxgArenaF(w + 64u);
    d.nbGuideTriangles = pxgArenaU(w + 68u);
    return d;
}

PxTetmeshSkinningGpuData pxgArenaLdTetmeshSkinning(uint w)
{
    PxTetmeshSkinningGpuData d;
    d.guideVerticesD = pxgArenaLdBoundedData(w);
    d.guideTetrahedraD = pxgArenaU(w + 16u);
    d.skinningInfoPerVertexD = pxgArenaU(w + 24u);
    d.skinnedVerticesD = pxgArenaLdBoundedData(w + 32u);
    return d;
}

#endif // PXG_WGSL

#endif // PXG_WGSL_GPUCOMMON_ARENA_SLANG_H
