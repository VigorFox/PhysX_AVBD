// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Shared arena SDF / heightfield / triangle-mesh helpers. These live in a
// header included by pxg_np_convexmesh.slang so both the particle and the
// SDF translation units can use them without a circular include.

#ifndef PXG_NP_SDF_SHARED_SLANG_H
#define PXG_NP_SDF_SHARED_SLANG_H

#if PXG_WGSL
groupshared PxgShapeWgsl pxgSdfTexShapeSWgsl;

void pxgShapeReadWarpWgsl(out PxgShapeWgsl res, uint ptr)
{
    res = pxgArenaLdShapeWgsl(ptr);
}

void pxgFcpNormalizeSafeWgsl(inout PxgVec3 v)
{
    const float mag = pxgMagnitude(v);
    if (mag > 0.0f)
        v = v * (1.0f / mag);
}

struct PxgPartLinearTex3DHeaderWgsl
{
    uint width;
    uint height;
    uint depth;
    uint format;
};

PxgPartLinearTex3DHeaderWgsl pxgPartReadLinearTex3DHeaderWgsl(uint texObj)
{
    PxgPartLinearTex3DHeaderWgsl h;
    h.width = pxgArenaU(texObj + 0u);
    h.height = pxgArenaU(texObj + 4u);
    h.depth = pxgArenaU(texObj + 8u);
    h.format = pxgArenaU(texObj + 12u);
    return h;
}

float pxgPartReadLinearTexel3DWgsl(uint dataAddr, uint fmt, uint idx)
{
    if (fmt == 0u)
        return pxgArenaF(dataAddr + idx * 4u);
    if (fmt == 1u)
        return float(pxgArenaLdU8(dataAddr + idx)) * (1.0f / 255.0f);
    return float(pxgArenaLdU16(dataAddr + idx * 2u)) * (1.0f / 65535.0f);
}

float pxgPartTex3DWgsl(uint texObj, float x, float y, float z)
{
    if (texObj == 0u)
        return 0.0f;
    const PxgPartLinearTex3DHeaderWgsl h = pxgPartReadLinearTex3DHeaderWgsl(texObj);
    if (h.width == 0u || h.height == 0u || h.depth == 0u)
        return 0.0f;

    const float px = clamp(x - 0.5f, 0.0f, float(h.width - 1u));
    const float py = clamp(y - 0.5f, 0.0f, float(h.height - 1u));
    const float pz = clamp(z - 0.5f, 0.0f, float(h.depth - 1u));

    const uint x0 = uint(floor(px));
    const uint y0 = uint(floor(py));
    const uint z0 = uint(floor(pz));
    const uint x1 = min(x0 + 1u, h.width - 1u);
    const uint y1 = min(y0 + 1u, h.height - 1u);
    const uint z1 = min(z0 + 1u, h.depth - 1u);

    const float tx = px - float(x0);
    const float ty = py - float(y0);
    const float tz = pz - float(z0);

    const uint dataAddr = texObj + 16u;
    const uint planeStride = h.width * h.height;
    const uint yOff0 = y0 * h.width;
    const uint yOff1 = y1 * h.width;
    const uint zOff0 = z0 * planeStride;
    const uint zOff1 = z1 * planeStride;

    const float c000 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff0 + yOff0 + x0);
    const float c100 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff0 + yOff0 + x1);
    const float c010 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff0 + yOff1 + x0);
    const float c110 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff0 + yOff1 + x1);
    const float c001 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff1 + yOff0 + x0);
    const float c101 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff1 + yOff0 + x1);
    const float c011 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff1 + yOff1 + x0);
    const float c111 = pxgPartReadLinearTexel3DWgsl(dataAddr, h.format, zOff1 + yOff1 + x1);

    const float c00 = c000 + (c100 - c000) * tx;
    const float c10 = c010 + (c110 - c010) * tx;
    const float c01 = c001 + (c101 - c001) * tx;
    const float c11 = c011 + (c111 - c011) * tx;
    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

struct PxgPartSparseSDFTextureWgsl
{
    PxgVec3 sdfBoxLower;
    float sdfDx;
    PxgVec3 sdfBoxHigher;
    float invSdfDx;
    uint texture;
    uint textureSubgrids;
    uint3 coarseSize;
    uint subgridSize;
    uint subgridStartSlots;
    float fineToCoarse;
    uint sdfDimsX;
    uint sdfDimsY;
    uint sdfDimsZ;
    uint sdfDimsW;
    float subgridsMinSdfValue;
    float subgridsSdfValueRange;
};

struct PxgTriangleMeshWgsl
{
    uint numVerts;
    uint numTris;
    uint numBv32TreeNodes;
    uint nbPackedNodes;
    uint bv32PackedNodes;
    uint trimeshVerts;
    uint indices;
    uint trimeshFaceRemap;
    uint4 sdfDims;
    PxgVec3 meshLower;
    float spacing;
    uint subgridSize;
    float subgridsMinSdfValue;
    float subgridsMaxSdfValue;
    uint mTexObject;
    uint mTexObjectSparse;
    uint subgridStarts;
};

void pxgPartReadTriangleMeshWgsl(PxgShapeWgsl trimeshShape, out PxgTriangleMeshWgsl triangleMesh)
{
    uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

    const uint4 nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes = pxgArenaLdUint4(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u;

    triangleMesh.numVerts = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.x;
    triangleMesh.numTris = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y;
    triangleMesh.numBv32TreeNodes = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.z;
    triangleMesh.nbPackedNodes = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.w;

    triangleMesh.bv32PackedNodes = trimeshGeomPtr;
    trimeshGeomPtr = trimeshGeomPtr + 1168u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.w;

    triangleMesh.trimeshVerts = trimeshGeomPtr;
    trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.x;

    triangleMesh.indices = trimeshGeomPtr;
    trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y;
    trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y;

    triangleMesh.trimeshFaceRemap = trimeshGeomPtr;
    trimeshGeomPtr = trimeshGeomPtr + nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y * 4u;
    trimeshGeomPtr = trimeshGeomPtr + (nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.x + 1u) * 4u;
    trimeshGeomPtr = trimeshGeomPtr + (nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y * 3u) * 4u;

    trimeshGeomPtr = (trimeshGeomPtr + 15u) & ~15u;

    const uint4 sdfDims = pxgArenaLdUint4(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u;

    const uint numSdfs = sdfDims.x * sdfDims.y * sdfDims.z;

    triangleMesh.sdfDims = sdfDims;

    if (numSdfs != 0u)
    {
        const float4 meshLower_spacing = pxgArenaLdFloat4(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 16u;
        const uint4 sizeInfo = pxgArenaLdUint4(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 16u;

        triangleMesh.meshLower = pxgVec3(meshLower_spacing.x, meshLower_spacing.y,
            meshLower_spacing.z);
        triangleMesh.spacing = meshLower_spacing.w;

        triangleMesh.subgridSize = sizeInfo.x;
        triangleMesh.subgridsMinSdfValue = asfloat(sizeInfo.y);
        triangleMesh.subgridsMaxSdfValue = asfloat(sizeInfo.z);

        triangleMesh.mTexObject = pxgArenaU(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 8u;
        triangleMesh.mTexObjectSparse = pxgArenaU(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 8u;

        triangleMesh.subgridStarts = trimeshGeomPtr;

        trimeshGeomPtr = trimeshGeomPtr + 4u * sizeInfo.w;
    }
}

PxgPartSparseSDFTextureWgsl pxgPartSdfTextureInitializeWgsl(PxgTriangleMeshWgsl mesh)
{
    PxgPartSparseSDFTextureWgsl t;

    t.texture = mesh.mTexObject;

    const float margin = mesh.subgridSize == 0u ? 0.5f : 0.0f;
    t.sdfBoxLower = mesh.meshLower + pxgVec3(mesh.spacing, mesh.spacing, mesh.spacing) * margin;
    t.sdfBoxHigher = mesh.meshLower + pxgVec3((float(mesh.sdfDims.x) - margin) * mesh.spacing,
        (float(mesh.sdfDims.y) - margin) * mesh.spacing,
        (float(mesh.sdfDims.z) - margin) * mesh.spacing);
    t.invSdfDx = 1.f / mesh.spacing;
    t.sdfDx = mesh.spacing;

    t.textureSubgrids = mesh.mTexObjectSparse;
    t.subgridStartSlots = mesh.subgridStarts;
    t.sdfDimsX = mesh.sdfDims.x;
    t.sdfDimsY = mesh.sdfDims.y;
    t.sdfDimsZ = mesh.sdfDims.z;
    t.sdfDimsW = mesh.sdfDims.w;
    t.coarseSize.x = mesh.sdfDims.x / max(1u, mesh.subgridSize);
    t.coarseSize.y = mesh.sdfDims.y / max(1u, mesh.subgridSize);
    t.coarseSize.z = mesh.sdfDims.z / max(1u, mesh.subgridSize);
    t.subgridSize = mesh.subgridSize;
    t.fineToCoarse = 1.0f / float(mesh.subgridSize);

    t.subgridsMinSdfValue = mesh.subgridsMinSdfValue;
    t.subgridsSdfValueRange = mesh.subgridsMaxSdfValue - mesh.subgridsMinSdfValue;

    return t;
}

float pxgPartSdfApplySubgridSdfScaleWgsl(PxgPartSparseSDFTextureWgsl t, float rawSdfValue)
{
    return rawSdfValue * t.subgridsSdfValueRange + t.subgridsMinSdfValue;
}

float pxgPartSdfSampleWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 f)
{
    if (t.subgridSize == 0u)
    {
        return pxgPartTex3DWgsl(t.texture, f.x + 0.5f, f.y + 0.5f, f.z + 0.5f);
    }
    else
    {
        const uint xBase = clamp(uint(f.x * t.fineToCoarse), 0u, t.coarseSize.x - 1u);
        const uint yBase = clamp(uint(f.y * t.fineToCoarse), 0u, t.coarseSize.y - 1u);
        const uint zBase = clamp(uint(f.z * t.fineToCoarse), 0u, t.coarseSize.z - 1u);

        const uint i = zBase * t.coarseSize.x * t.coarseSize.y + yBase * t.coarseSize.x + xBase;
        const uint startSlot = pxgArenaU(t.subgridStartSlots + i * 4u);
        if (startSlot == 0xFFFFFFFFu)
        {
            f = f * t.fineToCoarse;
            return pxgPartTex3DWgsl(t.texture, f.x + 0.5f, f.y + 0.5f, f.z + 0.5f);
        }
        else
        {
            f.x = clamp(f.x - float(xBase * t.subgridSize), 0.0f, float(t.subgridSize + 1u));
            f.y = clamp(f.y - float(yBase * t.subgridSize), 0.0f, float(t.subgridSize + 1u));
            f.z = clamp(f.z - float(zBase * t.subgridSize), 0.0f, float(t.subgridSize + 1u));

            uint triple = startSlot;
            f.x += float(triple & 1023u) * float(t.subgridSize + 1u);
            triple = triple >> 10;
            f.y += float(triple & 1023u) * float(t.subgridSize + 1u);
            triple = triple >> 10;
            f.z += float(triple & 1023u) * float(t.subgridSize + 1u);

            const float v = pxgPartTex3DWgsl(t.textureSubgrids, f.x + 0.5f, f.y + 0.5f, f.z + 0.5f);

            return pxgPartSdfApplySubgridSdfScaleWgsl(t, v);
        }
    }
}

float pxgPartSdfDistanceWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 localPos)
{
    const PxgVec3 clampedGridPt = pxgMinimum(pxgMaximum(localPos, t.sdfBoxLower), t.sdfBoxHigher);

    const float diffMag = pxgMagnitude(localPos - clampedGridPt);
    const PxgVec3 f = pxgMul(clampedGridPt - t.sdfBoxLower,
        pxgVec3(t.invSdfDx, t.invSdfDx, t.invSdfDx));

    return pxgPartSdfSampleWgsl(t, f) + diffMag;
}

PxgVec3 pxgPartVolumeGradWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 localPos)
{
    PxgVec3 grad;

    const PxgVec3 clampedGridPt = pxgMinimum(pxgMaximum(localPos, t.sdfBoxLower), t.sdfBoxHigher);

    const PxgVec3 f = pxgMul(clampedGridPt - t.sdfBoxLower,
        pxgVec3(t.invSdfDx, t.invSdfDx, t.invSdfDx));

    if (f.x >= 1.0f && f.x <= float(t.sdfDimsX) - 2.0f &&
        f.y >= 1.0f && f.y <= float(t.sdfDimsY) - 2.0f &&
        f.z >= 1.0f && f.z <= float(t.sdfDimsZ) - 2.0f)
    {
        grad.x = pxgPartSdfSampleWgsl(t, pxgVec3(f.x + 1.0f, f.y, f.z)) -
            pxgPartSdfSampleWgsl(t, pxgVec3(f.x - 1.0f, f.y, f.z));
        grad.y = pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y + 1.0f, f.z)) -
            pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y - 1.0f, f.z));
        grad.z = pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y, f.z + 1.0f)) -
            pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y, f.z - 1.0f));
    }
    else
    {
        grad.x = pxgPartSdfSampleWgsl(t, pxgVec3(f.x + 0.5f, f.y, f.z)) -
            pxgPartSdfSampleWgsl(t, pxgVec3(f.x - 0.5f, f.y, f.z));
        grad.y = pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y + 0.5f, f.z)) -
            pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y - 0.5f, f.z));
        grad.z = pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y, f.z + 0.5f)) -
            pxgPartSdfSampleWgsl(t, pxgVec3(f.x, f.y, f.z - 0.5f));
    }

    return grad;
}


void pxgContactManagerInputReadWarpWgsl(out PxgContactManagerInputWgsl res, uint ptr)
{
    res = pxgArenaLdContactManagerInputWgsl(ptr);
}

void pxgCachedTransformReadWarpWgsl(out PxsCachedTransformWgsl res, uint ptr)
{
    res = pxgArenaLdCachedTransformWgsl(ptr);
}

float pxgNormalizeDivideWgsl(inout PxgVec3 v)
{
    const float l = pxgMagnitude(v);
    if (l > 0.0f)
        v = v * (1.0f / l);
    return l;
}

PxgVec3 pxgPartClosestPtPointBaryTriangleWgsl(PxgVec3 c)
{
    const float third = 1.0f / 3.0f;
    const float shift = third * (c.x + c.y + c.z - 1.0f);
    c = c - pxgVec3(shift, shift, shift);

    if (c.y < 0.0f && c.z < 0.0f)
        return pxgVec3(1.0f, 0.0f, 0.0f);
    if (c.x < 0.0f && c.z < 0.0f)
        return pxgVec3(0.0f, 1.0f, 0.0f);
    if (c.x < 0.0f && c.y < 0.0f)
        return pxgVec3(0.0f, 0.0f, 1.0f);

    if (c.x < 0.0f)
    {
        const float d = c.x * 0.5f;
        const float y = c.y + d;
        const float z = c.z + d;
        if (y > 1.0f)
            return pxgVec3(0.0f, 1.0f, 0.0f);
        if (z > 1.0f)
            return pxgVec3(0.0f, 0.0f, 1.0f);
        return pxgVec3(0.0f, y, z);
    }
    if (c.y < 0.0f)
    {
        const float d = c.y * 0.5f;
        const float x = c.x + d;
        const float z = c.z + d;
        if (x > 1.0f)
            return pxgVec3(1.0f, 0.0f, 0.0f);
        if (z > 1.0f)
            return pxgVec3(0.0f, 0.0f, 1.0f);
        return pxgVec3(x, 0.0f, z);
    }
    if (c.z < 0.0f)
    {
        const float d = c.z * 0.5f;
        const float x = c.x + d;
        const float y = c.y + d;
        if (x > 1.0f)
            return pxgVec3(1.0f, 0.0f, 0.0f);
        if (y > 1.0f)
            return pxgVec3(0.0f, 1.0f, 0.0f);
        return pxgVec3(x, y, 0.0f);
    }
    return c;
}

float pxgPartSdfSampleWithGradWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 localPos,
    PxgVec3 sdfGradient, out PxgVec3 dir, float tolerance)
{
    const PxgVec3 clampedGridPt = pxgMinimum(pxgMaximum(localPos, t.sdfBoxLower), t.sdfBoxHigher);
    const PxgVec3 diff = localPos - clampedGridPt;
    const PxgVec3 f = pxgMul(clampedGridPt - t.sdfBoxLower,
        pxgVec3(t.invSdfDx, t.invSdfDx, t.invSdfDx));

    const float dist = pxgPartSdfSampleWgsl(t, f);

    if (dist < tolerance)
    {
        PxgVec3 g = sdfGradient;
        pxgNormalizeDivideWgsl(g);
        dir = pxgNormalized(g * abs(dist) + diff);
        return dist + pxgDot(dir, diff);
    }

    return PXG_MAX_REAL;
}

float pxgPartDoTriangleSDFCollisionWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 v0, PxgVec3 v1,
    PxgVec3 v2, out PxgVec3 point, out PxgVec3 dir, float tolerance)
{
    const float third = 1.f / 3.f;
    const PxgVec3 center = (v0 + v1 + v2) * third;
    PxgVec3 p = center;

    float dist = pxgPartSdfDistanceWgsl(t, p);

    const float d0 = pxgPartSdfDistanceWgsl(t, v0);
    const float d1 = pxgPartSdfDistanceWgsl(t, v1);
    const float d2 = pxgPartSdfDistanceWgsl(t, v2);

    PxgVec3 uvw = pxgVec3(0.f, 0.f, 0.f);

    if (d0 < d1 && d0 < d2 && d0 < dist)
    {
        p = v0;
        uvw.x = 1.f;
    }
    else if (d1 < d2 && d1 < dist)
    {
        p = v1;
        uvw.y = 1.f;
    }
    else if (d2 < dist)
    {
        p = v2;
        uvw.z = 1.f;
    }
    else
        uvw = pxgVec3(third, third, third);

    const float difference = sqrt(max(pxgMagnitudeSquared(v0 - p),
        max(pxgMagnitudeSquared(v1 - p), pxgMagnitudeSquared(v2 - p))));

    const float toleranceSq = 1e-3f * 1e-3f;

    PxgVec3 sdfGradient;
    float step = 1.f / (2.f * difference + 1e-12f);

    for (uint iter = 0; iter < 16u; ++iter)
    {
        sdfGradient = pxgPartVolumeGradWgsl(t, p);

        PxgVec3 g = sdfGradient;
        if (pxgNormalizeDivideWgsl(g) == 0.0f)
        {
            sdfGradient = pxgVec3(0.571846586f, 0.705545099f, 0.418566116f);
        }

        const float dfdu = pxgDot(sdfGradient, v0 - p);
        const float dfdv = pxgDot(sdfGradient, v1 - p);
        const float dfdw = pxgDot(sdfGradient, v2 - p);

        PxgVec3 newUVW = uvw;
        newUVW.x -= step * dfdu;
        newUVW.y -= step * dfdv;
        newUVW.z -= step * dfdw;

        step = step * 0.8f;

        newUVW = pxgPartClosestPtPointBaryTriangleWgsl(newUVW);

        p = v0 * newUVW.x + v1 * newUVW.y + v2 * newUVW.z;

        if (pxgMagnitudeSquared(uvw - newUVW) < toleranceSq)
            break;

        uvw = newUVW;
    }

    sdfGradient = pxgPartVolumeGradWgsl(t, p);

    point = p;

    dist = pxgPartSdfSampleWithGradWgsl(t, p, sdfGradient, dir, tolerance);
    return dist;
}

groupshared uint pxgPartSdfWarpCountWgsl[32];
groupshared uint pxgPartSdfGlobalOffsetWgsl;

uint pxgPartWarpScanExclusiveWgsl(uint input)
{
    uint output = 0u;
    const uint idxInGroup = pxgLaneIndex();

    for (uint reductionRadius = 1u; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1)
    {
        const uint val = pxgShflUp(input, reductionRadius);

        if (idxInGroup >= reductionRadius)
        {
            input = input + val;
            output = output + val;
        }
    }

    return output;
}

uint pxgPartThreadBlockScanExclusiveWgsl(uint numElementsFromCallingThread, out uint totalSum,
    uint numWarps, uint groupThreadIndex)
{
    const uint threadIndexInWarp = groupThreadIndex & 31u;
    const uint warpIndex = groupThreadIndex >> 5u;

    const uint perWarpInclusiveScan = pxgPartWarpScanExclusiveWgsl(numElementsFromCallingThread) +
        numElementsFromCallingThread;

    if (threadIndexInWarp == 31u)
        pxgPartSdfWarpCountWgsl[warpIndex] = perWarpInclusiveScan;

    GroupMemoryBarrierWithGroupSync();

    const uint warpCount = threadIndexInWarp < numWarps ? pxgPartSdfWarpCountWgsl[threadIndexInWarp] : 0u;

    const uint total = pxgPartWarpScanExclusiveWgsl(warpCount) + warpCount;

    const uint carryExclusiveScan = pxgShfl(total, warpIndex) - pxgPartSdfWarpCountWgsl[warpIndex];

    totalSum = pxgShfl(total, 31u);

    return carryExclusiveScan + perWarpInclusiveScan - numElementsFromCallingThread;
}

uint pxgPartGlobalScanExclusiveWgsl(uint threadContributesElement, uint atomicCounter, uint numWarps,
    uint groupThreadIndex)
{
    GroupMemoryBarrierWithGroupSync();

    uint threadBlockTotalSum;
    const uint indexInThreadBlock = pxgPartThreadBlockScanExclusiveWgsl(
        threadContributesElement != 0u ? 1u : 0u, threadBlockTotalSum, numWarps, groupThreadIndex);

    if (groupThreadIndex == 0u)
        pxgPartSdfGlobalOffsetWgsl = pxgAtomicAddU32Wgsl(atomicCounter, threadBlockTotalSum);

    GroupMemoryBarrierWithGroupSync();

    return indexInThreadBlock + pxgPartSdfGlobalOffsetWgsl;
}

groupshared uint pxgTtTriangleIndicesSWgsl[1024][2];
groupshared uint pxgTtTrianglesToSubdivideSWgsl[256][2];
groupshared uint pxgTtSdfOffsetWgsl;
groupshared uint pxgTtSdfCurIndexWgsl;
groupshared uint pxgTtSdfNbItemsWgsl;
groupshared uint pxgTtSdfSharedCountWgsl;
groupshared uint pxgTtSdfSubdivWgsl;

uint pxgTtAddIndexToBufferWgsl(uint threadEmitsElement, uint2 index, uint nbElementsInBuffer,
    uint targetCount, uint numWarps, uint groupThreadIndex)
{
    uint total;
    const uint exclusiveSum = pxgPartThreadBlockScanExclusiveWgsl(threadEmitsElement, total,
        numWarps, groupThreadIndex);

    if (threadEmitsElement != 0u)
    {
        const uint writeOffset = nbElementsInBuffer + exclusiveSum;

        if (writeOffset < targetCount)
        {
            pxgTtTriangleIndicesSWgsl[writeOffset][0] = index.x;
            pxgTtTriangleIndicesSWgsl[writeOffset][1] = index.y;
        }
        if (writeOffset == (targetCount - 1u))
            pxgTtSdfOffsetWgsl = index.x + 1u;
    }

    return min(total + nbElementsInBuffer, targetCount);
}

void pxgTtSdfGetSubTriangle4Wgsl(uint id, inout PxgVec3 baryA, inout PxgVec3 baryB, inout PxgVec3 baryC)
{
    const PxgVec3 ab = 0.5f * (baryA + baryB);
    const PxgVec3 bc = 0.5f * (baryB + baryC);
    const PxgVec3 ca = 0.5f * (baryC + baryA);

    switch (id)
    {
    case 0u:
        baryB = ab;
        baryC = ca;
        break;
    case 1u:
        baryA = ab;
        baryC = bc;
        break;
    case 2u:
        baryA = ca;
        baryB = bc;
        break;
    default:
        baryA = ab;
        baryB = bc;
        baryC = ca;
        break;
    }
}

void pxgTtSdfGetSubTriangleWgsl(inout PxgVec3 a, inout PxgVec3 b, inout PxgVec3 c, uint id, uint numSubdivisionSteps)
{
    for (uint i = 0u; i < numSubdivisionSteps; ++i)
    {
        const uint j = numSubdivisionSteps - i - 1u;
        uint local = id >> (2u * j);
        local = local & 3u;
        pxgTtSdfGetSubTriangle4Wgsl(local, a, b, c);
    }
}

uint pxgTtSdfEncodeSubdivisionIdWgsl(uint subdivisionLevel, uint subTriangleIndex)
{
    const uint shift = 30u - 4u;
    return (subdivisionLevel << shift) | subTriangleIndex;
}

void pxgTtSdfDecodeSubdivisionIdWgsl(uint encodedId, out uint subdivisionLevel, out uint subTriangleIndex)
{
    const uint shift = 30u - 4u;
    subdivisionLevel = encodedId >> shift;
    subTriangleIndex = encodedId & ((1u << shift) - 1u);
}

uint pxgTtSdfElevateSubdivisionIdWgsl(uint encodedId, uint subTriangle)
{
    uint subdivisionLevel;
    uint subTriangleIndex;
    pxgTtSdfDecodeSubdivisionIdWgsl(encodedId, subdivisionLevel, subTriangleIndex);
    return pxgTtSdfEncodeSubdivisionIdWgsl(subdivisionLevel + 1u, 4u * subTriangleIndex + subTriangle);
}

void pxgTtSdfGetSubTriangleEncodedWgsl(inout PxgVec3 a, inout PxgVec3 b, inout PxgVec3 c, uint encodedSubIndex)
{
    uint subdivisionLevel;
    uint subTriangleIndex;
    pxgTtSdfDecodeSubdivisionIdWgsl(encodedSubIndex, subdivisionLevel, subTriangleIndex);
    pxgTtSdfGetSubTriangleWgsl(a, b, c, subTriangleIndex, subdivisionLevel);
}

void pxgTtGetTriangleVerticesWgsl(uint meshInd, uint meshVerts, PxgMeshScale scale,
    PxgTransform t, uint triangleIndex, uint encodedSubIndex, out PxgVec3 a, out PxgVec3 b,
    out PxgVec3 c)
{
    const uint4 inds = pxgArenaLdUint4(meshInd + triangleIndex * 16u);

    const float4 tail = pxgArenaLdFloat4(meshVerts + inds.x * 16u);
    a = pxgTransformPoint(t, pxgVertex2Shape(pxgVec3(tail.x, tail.y, tail.z), scale.scale, scale.rotation));
    const float4 tby = pxgArenaLdFloat4(meshVerts + inds.y * 16u);
    b = pxgTransformPoint(t, pxgVertex2Shape(pxgVec3(tby.x, tby.y, tby.z), scale.scale, scale.rotation));
    const float4 tcz = pxgArenaLdFloat4(meshVerts + inds.z * 16u);
    c = pxgTransformPoint(t, pxgVertex2Shape(pxgVec3(tcz.x, tcz.y, tcz.z), scale.scale, scale.rotation));

    if (encodedSubIndex > 0u)
        pxgTtSdfGetSubTriangleEncodedWgsl(a, b, c, encodedSubIndex);
}

uint pxgTtFindInterestingTrianglesAWgsl(uint mesh0NbPrimitives, uint mesh0Ind, uint mesh0Verts,
    PxgMeshScale scale0, PxgMeshScale scale1, float tolerance, PxgPartSparseSDFTextureWgsl sdfMesh1,
    PxgTransform aToB, inout uint startIndex, uint nbSubdivisionIndices,
    uint numWarps, uint3 groupThreadId, uint3 groupDim)
{
    const uint threadIdxX = groupThreadId.x;
    const uint targetCount = min(groupDim.x, 1024u);

    if (threadIdxX == 0u)
    {
        pxgTtSdfOffsetWgsl = startIndex;
        pxgTtSdfCurIndexWgsl = startIndex;
        pxgTtSdfNbItemsWgsl = mesh0NbPrimitives;
        pxgTtSdfSharedCountWgsl = 0u;
        pxgTtSdfSubdivWgsl = nbSubdivisionIndices;
    }

    GroupMemoryBarrierWithGroupSync();

    while (pxgWgUniformB((pxgTtSdfCurIndexWgsl < pxgTtSdfNbItemsWgsl || pxgTtSdfSubdivWgsl > 0u) &&
        pxgTtSdfSharedCountWgsl < targetCount))
    {
        const uint curSubdiv = pxgWgUniform(pxgTtSdfSubdivWgsl);
        const uint i = pxgWgUniform(pxgTtSdfCurIndexWgsl);
        uint ind;
        uint subdivisionLevel = 0u;

        if (threadIdxX < 4u * curSubdiv)
        {
            const uint2 v = uint2(pxgTtTrianglesToSubdivideSWgsl[threadIdxX >> 2u][0],
                pxgTtTrianglesToSubdivideSWgsl[threadIdxX >> 2u][1]);
            ind = v.x;
            subdivisionLevel = pxgTtSdfElevateSubdivisionIdWgsl(v.y, threadIdxX & 3u);
        }
        else
        {
            ind = i + threadIdxX - min(targetCount, 4u * curSubdiv);
        }

        const uint nbPrimitives = pxgTtSdfNbItemsWgsl;
        bool addToBuffer = false;
        if (ind < nbPrimitives)
        {
            PxgVec3 v0;
            PxgVec3 v1;
            PxgVec3 v2;
            pxgTtGetTriangleVerticesWgsl(mesh0Ind, mesh0Verts, scale0, aToB, ind, subdivisionLevel, v0,
                v1, v2);

            const float third = 1.f / 3.f;
            const PxgVec3 centroid = (v0 + v1 + v2) * third;

            const float distInSDFSpace1 = pxgPartSdfDistanceWgsl(sdfMesh1,
                pxgShape2Vertex(centroid, scale1.scale, scale1.rotation));
            float boundingSphereRadius = sqrt(max(pxgMagnitudeSquared(v0 - centroid),
                max(pxgMagnitudeSquared(v1 - centroid), pxgMagnitudeSquared(v2 - centroid))));
            boundingSphereRadius /= min(scale1.scale.x, min(scale1.scale.y, scale1.scale.z));

            addToBuffer = distInSDFSpace1 < (boundingSphereRadius + tolerance);
        }

        GroupMemoryBarrierWithGroupSync();
        const uint nextCount = pxgTtAddIndexToBufferWgsl(addToBuffer ? 1u : 0u, uint2(ind, subdivisionLevel),
            pxgTtSdfSharedCountWgsl, targetCount, numWarps, threadIdxX);
        if (threadIdxX == 0u)
        {
            pxgTtSdfCurIndexWgsl = i + groupDim.x - min(targetCount, 4u * curSubdiv);
            pxgTtSdfSubdivWgsl = 0u;
            pxgTtSdfSharedCountWgsl = nextCount;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (startIndex != pxgTtSdfOffsetWgsl)
        startIndex = pxgTtSdfOffsetWgsl;
    else
        startIndex = mesh0NbPrimitives;

    return pxgTtSdfSharedCountWgsl;
}


#endif

#endif // PXG_NP_SDF_SHARED_SLANG_H
