// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpucommon/src/CUDA/utility.cu (skinning and interpolation).
// Parameter lists match the native PhysX host launch sites via pxgGridDimX /
// pxgBlockDimX (zero ABI delta).

#ifndef PXG_SLANG_UTILITY_H
#define PXG_SLANG_UTILITY_H

#include "pxg_runtime.slang"
#include "pxg_wgsl_gpucommon_arena.slang"

// A bit experimental. Can help to get smoother transition between triangles.
PxgVec3 pxgModifyBarycentrics(PxgVec3 bary)
{
    // Cubic basis function.
    bary.x = 3.0f * bary.x * bary.x - 2.0f * bary.x * bary.x * bary.x;
    bary.y = 3.0f * bary.y * bary.y - 2.0f * bary.y * bary.y * bary.y;
    bary.z = 3.0f * bary.z * bary.z - 2.0f * bary.z * bary.z * bary.z;

    const float sum = bary.x + bary.y + bary.z;
    bary *= 1.0f / sum;
    return bary;
}

// Phong tessellation (Boubekeur & Alexa). alpha = 0.625 is the tuned value.
PxgVec3 pxgEvaluatePointPhongInterpolation(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 uvw_,
    PxgVec3 nA, PxgVec3 nB, PxgVec3 nC, float halfSurfaceThickness)
{
    const float alpha = 0.625f;
    const PxgVec3 uvw = uvw_;
    const PxgVec3 q = uvw.x * a + uvw.y * b + uvw.z * c;

    const float scale1 = pxgDot(q - a, nA);
    const PxgVec3 projA = q - scale1 * nA;

    const float scale2 = pxgDot(q - b, nB);
    const PxgVec3 projB = q - scale2 * nB;

    const float scale3 = pxgDot(q - c, nC);
    const PxgVec3 projC = q - scale3 * nC;

    const PxgVec3 qStar = uvw.x * projA + uvw.y * projB + uvw.z * projC;

    PxgVec3 dir = qStar - q;
    float offset = pxgNormalize(dir) * alpha;

    // Asymptotic function applied to offset such that the magnitude of offset
    // cannot exceed halfSurfaceThickness.
    float ratio = 0.0f;
    if (halfSurfaceThickness > 0.0f)
    {
        ratio = offset / halfSurfaceThickness;
        ratio = tanh(ratio); // softMin(val, 1)
    }
    offset = ratio * halfSurfaceThickness;

    return q + offset * dir;
}

#if PXG_WGSL
// WGSL: every device pointer is a byte offset into gPxgArena.

[shader("compute")]
[numthreads(256, 1, 1)]
void interleaveBuffers(uint vertices, uint normals, uint length,
    uint interleavedResultBuffer, uint3 tid : SV_DispatchThreadID)
{
    const uint threadIndex = tid.x;
    if (threadIndex >= length)
        return;

    const PxgVec4 v = pxgArenaLdVec4(vertices + threadIndex * 16u);
    const PxgVec4 n = pxgArenaLdVec4(normals + threadIndex * 16u);
    pxgArenaStVec3(interleavedResultBuffer + 2u * threadIndex * 12u, pxgVec3(v.x, v.y, v.z));
    pxgArenaStVec3(interleavedResultBuffer + (2u * threadIndex + 1u) * 12u, pxgVec3(n.x, n.y, n.z));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void normalVectorsAreaWeighted(uint data, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = pxgArenaLdTrimeshSkinning(data + gid.y * 72u);

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.nbGuideTriangles;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        const uint tri = uint(d.guideTrianglesD) + 3u * threadIndex * 4u;

        const PxgVec3 p0 = pxgAt(d.guideVerticesD, pxgArenaU(tri));
        const PxgVec3 p1 = pxgAt(d.guideVerticesD, pxgArenaU(tri + 4u));
        const PxgVec3 p2 = pxgAt(d.guideVerticesD, pxgArenaU(tri + 8u));
        const PxgVec3 n = pxgCross(p1 - p0, p2 - p0);

        pxgAtomicAdd3(pxgAtPtr(d.guideNormalsD, pxgArenaU(tri)), n);
        pxgAtomicAdd3(pxgAtPtr(d.guideNormalsD, pxgArenaU(tri + 4u)), n);
        pxgAtomicAdd3(pxgAtPtr(d.guideNormalsD, pxgArenaU(tri + 8u)), n);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void zeroNormals(uint data, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = pxgArenaLdTrimeshSkinning(data + gid.y * 72u);

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.guideVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
        pxgSetAt(d.guideNormalsD, threadIndex, pxgVec3Zero());
}

[shader("compute")]
[numthreads(256, 1, 1)]
void normalizeNormals(uint data, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = pxgArenaLdTrimeshSkinning(data + gid.y * 72u);

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.guideVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        PxgVec3 n = pxgAt(d.guideNormalsD, threadIndex);
        pxgNormalize(n);
        pxgSetAt(d.guideNormalsD, threadIndex, n);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void interpolateSkinnedClothVertices(uint data, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = pxgArenaLdTrimeshSkinning(data + gid.y * 72u);

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.skinnedVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        const PxTriangleMeshEmbeddingInfo info =
            pxgArenaLdTriEmbedding(uint(d.skinningInfoPerVertexD) + threadIndex * 16u);
        const uint tri = uint(d.guideTrianglesD) + 3u * info.guideTriangleId * 4u;
        const float w = 1.0f - info.uv.x - info.uv.y;

        const PxgVec3 uvw = pxgVec3(info.uv.x, info.uv.y, w);
        PxgVec3 uvwProj = pxgMaximum(uvw, pxgVec3Zero());
        const float sumProj = uvwProj.x + uvwProj.y + uvwProj.z;
        if (sumProj > 0.0f)
            uvwProj *= 1.0f / sumProj;

        const PxgVec3 nA = pxgAt(d.guideNormalsD, pxgArenaU(tri));
        const PxgVec3 nB = pxgAt(d.guideNormalsD, pxgArenaU(tri + 4u));
        const PxgVec3 nC = pxgAt(d.guideNormalsD, pxgArenaU(tri + 8u));

        PxgVec3 normal = uvwProj.x * nA + uvwProj.y * nB + uvwProj.z * nC;
        pxgNormalize(normal);

        const PxgVec3 v0 = pxgAt(d.guideVerticesD, pxgArenaU(tri));
        const PxgVec3 v1 = pxgAt(d.guideVerticesD, pxgArenaU(tri + 4u));
        const PxgVec3 v2 = pxgAt(d.guideVerticesD, pxgArenaU(tri + 8u));

        const PxgVec3 pointPhong = pxgEvaluatePointPhongInterpolation(v0, v1, v2, uvwProj,
            nA, nB, nC, d.halfSurfaceThickness);

        const PxgVec3 pointUVW = uvw.x * v0 + uvw.y * v1 + uvw.z * v2;
        const PxgVec3 pointUVWProj = uvwProj.x * v0 + uvwProj.y * v1 + uvwProj.z * v2;

        const PxgVec3 offsetPoint = pointPhong + info.offsetAlongInterpolatedNormal * normal +
            pointUVW - pointUVWProj;

        pxgSetAt(d.skinnedVerticesD, threadIndex, offsetPoint);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void interpolateSkinnedSoftBodyVertices(uint data, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxTetmeshSkinningGpuData d = pxgArenaLdTetmeshSkinning(data + gid.y * 48u);

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.skinnedVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        const PxTetrahedronMeshEmbeddingInfo info =
            pxgArenaLdTetEmbedding(uint(d.skinningInfoPerVertexD) + threadIndex * 16u);
        const uint tet = uint(d.guideTetrahedraD) + 4u * info.guideTetrahedronId * 4u;
        const float s = 1.0f - info.uvw.x - info.uvw.y - info.uvw.z;

        const PxgVec3 point =
            info.uvw.x * pxgAt(d.guideVerticesD, pxgArenaU(tet)) +
            info.uvw.y * pxgAt(d.guideVerticesD, pxgArenaU(tet + 4u)) +
            info.uvw.z * pxgAt(d.guideVerticesD, pxgArenaU(tet + 8u)) +
            s * pxgAt(d.guideVerticesD, pxgArenaU(tet + 12u));

        pxgSetAt(d.skinnedVerticesD, threadIndex, point);
    }
}

#else

[shader("compute")]
[numthreads(256, 1, 1)]
void interleaveBuffers(float4* vertices, float4* normals, uint length,
    PxgVec3* interleavedResultBuffer, uint3 tid : SV_DispatchThreadID)
{
    const uint threadIndex = tid.x;
    if (threadIndex >= length)
        return;

    const float4 v = vertices[threadIndex];
    const float4 n = normals[threadIndex];
    interleavedResultBuffer[2u * threadIndex] = pxgVec3(v.x, v.y, v.z);
    interleavedResultBuffer[2u * threadIndex + 1u] = pxgVec3(n.x, n.y, n.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void normalVectorsAreaWeighted(PxTrimeshSkinningGpuData* data, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = data[gid.y];

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.nbGuideTriangles;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        uint* tri = &d.guideTrianglesD[3u * threadIndex];

        const PxgVec3 p0 = pxgAt(d.guideVerticesD, tri[0]);
        const PxgVec3 p1 = pxgAt(d.guideVerticesD, tri[1]);
        const PxgVec3 p2 = pxgAt(d.guideVerticesD, tri[2]);
        const PxgVec3 n = pxgCross(p1 - p0, p2 - p0);

        // Atomic accumulate into the shared guide normal, matching AtomicAdd3.
        pxgAtomicAdd3(pxgAtPtr(d.guideNormalsD, tri[0]), n);
        pxgAtomicAdd3(pxgAtPtr(d.guideNormalsD, tri[1]), n);
        pxgAtomicAdd3(pxgAtPtr(d.guideNormalsD, tri[2]), n);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void zeroNormals(PxTrimeshSkinningGpuData* data, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = data[gid.y];

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.guideVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        pxgSetAt(d.guideNormalsD, threadIndex, pxgVec3Zero());
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void normalizeNormals(PxTrimeshSkinningGpuData* data, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = data[gid.y];

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.guideVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        PxgVec3 n = pxgAt(d.guideNormalsD, threadIndex);
        pxgNormalize(n);
        pxgSetAt(d.guideNormalsD, threadIndex, n);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void interpolateSkinnedClothVertices(PxTrimeshSkinningGpuData* data, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    PxTrimeshSkinningGpuData d = data[gid.y];

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.skinnedVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        const PxTriangleMeshEmbeddingInfo info = d.skinningInfoPerVertexD[threadIndex];
        uint* tri = &d.guideTrianglesD[3u * info.guideTriangleId];
        const float w = 1.0f - info.uv.x - info.uv.y;

        const PxgVec3 uvw = pxgVec3(info.uv.x, info.uv.y, w);
        PxgVec3 uvwProj = pxgMaximum(uvw, pxgVec3Zero());
        const float sumProj = uvwProj.x + uvwProj.y + uvwProj.z;
        if (sumProj > 0.0f)
        {
            uvwProj *= 1.0f / sumProj;
        }

        const PxgVec3 nA = pxgAt(d.guideNormalsD, tri[0]);
        const PxgVec3 nB = pxgAt(d.guideNormalsD, tri[1]);
        const PxgVec3 nC = pxgAt(d.guideNormalsD, tri[2]);

        PxgVec3 normal = uvwProj.x * nA + uvwProj.y * nB + uvwProj.z * nC;
        pxgNormalize(normal);

        const PxgVec3 pointPhong = pxgEvaluatePointPhongInterpolation(
            pxgAt(d.guideVerticesD, tri[0]),
            pxgAt(d.guideVerticesD, tri[1]),
            pxgAt(d.guideVerticesD, tri[2]),
            uvwProj, nA, nB, nC, d.halfSurfaceThickness);

        const PxgVec3 pointUVW = uvw.x * pxgAt(d.guideVerticesD, tri[0]) +
            uvw.y * pxgAt(d.guideVerticesD, tri[1]) + uvw.z * pxgAt(d.guideVerticesD, tri[2]);
        const PxgVec3 pointUVWProj = uvwProj.x * pxgAt(d.guideVerticesD, tri[0]) +
            uvwProj.y * pxgAt(d.guideVerticesD, tri[1]) + uvwProj.z * pxgAt(d.guideVerticesD, tri[2]);

        const PxgVec3 offsetPoint = pointPhong + info.offsetAlongInterpolatedNormal * normal +
            pointUVW - pointUVWProj;

        pxgSetAt(d.skinnedVerticesD, threadIndex, offsetPoint);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void interpolateSkinnedSoftBodyVertices(PxTetmeshSkinningGpuData* data,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxTetmeshSkinningGpuData d = data[gid.y];

    const uint bx = pxgBlockDimX(256u);
    const uint xDim = pxgGridDimX() * bx;
    const uint loopEnd = d.skinnedVerticesD.count;
    for (uint threadIndex = gid.x * bx + gtid.x; threadIndex < loopEnd; threadIndex += xDim)
    {
        // Linear barycentric interpolation.
        const PxTetrahedronMeshEmbeddingInfo info = d.skinningInfoPerVertexD[threadIndex];
        uint* tet = &d.guideTetrahedraD[4u * info.guideTetrahedronId];
        const float s = 1.0f - info.uvw.x - info.uvw.y - info.uvw.z;

        const PxgVec3 point =
            info.uvw.x * pxgAt(d.guideVerticesD, tet[0]) +
            info.uvw.y * pxgAt(d.guideVerticesD, tet[1]) +
            info.uvw.z * pxgAt(d.guideVerticesD, tet[2]) +
            s * pxgAt(d.guideVerticesD, tet[3]);

        pxgSetAt(d.skinnedVerticesD, threadIndex, point);
    }
}

#endif // PXG_WGSL

#endif
