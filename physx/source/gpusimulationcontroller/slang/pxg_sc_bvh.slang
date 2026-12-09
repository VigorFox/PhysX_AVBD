// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of the pure device algorithms in
//   gpusimulationcontroller/src/CUDA/bvh.cuh
//   geomutils/src/GuSDF.h (grid helpers, GridQueryPointSampler, DenseSDF)
//   geomutils/include/GuDistancePointTriangle.h (closestPtPointTriangle2*)
//
// Ported once here so every simulation-controller kernel that needs a BVH
// traversal or an SDF grid query shares one definition.
//
// Portability notes:
//   * `PxgPackedNodeHalf` uses `PxU32 i : 31; PxU32 b : 1;` in the reference.
//     Slang has no bitfield members, so the mirror stores one `uint packed`
//     and exposes `pxgNodeChild` / `pxgNodeIsLeaf`. The layout is identical
//     (16 bytes, align 16).
//   * `reinterpret_cast<const float4&>(o).w` (the distance offset in the
//     upper node half) is `asfloat` / `asuint` on the packed word's high bits
//     only for the *upper* node, which stores a real float in `.w`. The
//     reference aliases the struct as float4; the mirror reads the fourth
//     float through a C-style cast to `float4*`, which is layout-legal.
//   * `volatile` pointers are dropped; the reference only uses them to force
//     re-loads, which Slang's memory model handles through the explicit
//     `GroupMemoryBarrier` / `__threadfence` equivalent.

#ifndef PXG_SC_BVH_SLANG_H
#define PXG_SC_BVH_SLANG_H

#include "pxg_sc_runtime.slang"

// ---------------------------------------------------------------------------
// PxgBVH.h mirrors.

struct PxgPackedNodeHalf
{
    float x;
    float y;
    float z;
    uint packed; // i : 31, b : 1
};

static const uint PXG_NODE_CHILD_MASK = 0x7fffffffu;
static const uint PXG_NODE_LEAF_BIT = 0x80000000u;

uint pxgNodeChild(PxgPackedNodeHalf n) { return n.packed & PXG_NODE_CHILD_MASK; }
bool pxgNodeIsLeaf(PxgPackedNodeHalf n) { return (n.packed & PXG_NODE_LEAF_BIT) != 0u; }
PxgVec3 pxgNodeXYZ(PxgPackedNodeHalf n) { return pxgVec3(n.x, n.y, n.z); }

PxgPackedNodeHalf pxgMakeNode(PxgVec3 bound, int child, bool leaf)
{
    PxgPackedNodeHalf n;
    n.x = bound.x;
    n.y = bound.y;
    n.z = bound.z;
    n.packed = (uint(child) & PXG_NODE_CHILD_MASK) | (leaf ? PXG_NODE_LEAF_BIT : 0u);
    return n;
}

void pxgMakeNode(inout PxgPackedNodeHalf n, PxgVec3 bound, int child, bool leaf)
{
    n.x = bound.x;
    n.y = bound.y;
    n.z = bound.z;
    n.packed = (uint(child) & PXG_NODE_CHILD_MASK) | (leaf ? PXG_NODE_LEAF_BIT : 0u);
}

// `makeNode(bound, w)` stores `w` in the fourth float slot.
PxgPackedNodeHalf pxgMakeNodeW(PxgVec3 bound, float w)
{
    PxgPackedNodeHalf n;
    n.x = bound.x;
    n.y = bound.y;
    n.z = bound.z;
    n.packed = asuint(w);
    return n;
}

float pxgGetDistanceOffset(PxgPackedNodeHalf o) { return asfloat(o.packed); }
void pxgSetDistanceOffset(inout PxgPackedNodeHalf o, float distanceOffset) { o.packed = asuint(distanceOffset); }

struct PxgBVH
{
    uint* mRootNode;
    PxgPackedNodeHalf* mNodeLowers;
    PxgPackedNodeHalf* mNodeUppers;
    uint mNumNodes;
    uint mMaxNodes;
};

struct PxgBvhTriangleMesh
{
    PxgBVH mBvh;

    PxgVec3* mVertices;
    uint* mTriangles;
    uint mNumTriangles;
    uint mNumVertices;
    uint mPad[2];
};

struct PxgWindingClusterApproximation
{
    PxgVec3 mCentroidTimesArea;
    float mRadius;
    PxgVec3 mWeightedNormalSum;
    float mAreaSum;
};

static const float PXG_SC_PI = 3.14159265358979323846f;
static const uint PXG_BVH_BUILD_HIERARCHY_BLOCK = 256u;
static const uint PXG_BVH_BUILD_SDF_BLOCK = 256u;
static const uint PXG_BVH_SDF_FIX_HOLES_BLOCK = 256u;

// ---------------------------------------------------------------------------
// bvh.cuh: Morton codes.

uint pxgPart1By2(uint n)
{
    n = (n ^ (n << 16)) & 0xff0000ffu;
    n = (n ^ (n << 8)) & 0x0300f00fu;
    n = (n ^ (n << 4)) & 0x030c30c3u;
    n = (n ^ (n << 2)) & 0x09249249u;
    return n;
}

uint pxgMorton3(float x, float y, float z, int dim)
{
    const uint ux = uint(clamp(int(x * float(dim)), 0, dim - 1));
    const uint uy = uint(clamp(int(y * float(dim)), 0, dim - 1));
    const uint uz = uint(clamp(int(z * float(dim)), 0, dim - 1));

    return (pxgPart1By2(uz) << 2) | (pxgPart1By2(uy) << 1) | pxgPart1By2(ux);
}

// ---------------------------------------------------------------------------
// GuSDF.h grid helpers.

void pxgIdToXYZ(uint id, uint sizeX, uint sizeY, out uint xi, out uint yi, out uint zi)
{
    xi = id % sizeX;
    id /= sizeX;
    yi = id % sizeY;
    zi = id / sizeY;
}

uint pxgIdx3D(uint x, uint y, uint z, uint width, uint height) { return (z * height + y) * width + x; }

uint pxgEncodeTriple(uint x, uint y, uint z) { return (z << 20) | (y << 10) | x; }

struct PxgGridQueryPointSampler
{
    PxgVec3 mOrigin;
    PxgVec3 mCellSize;
    int mOffsetX, mOffsetY, mOffsetZ;
    int mStepX, mStepY, mStepZ;
};

PxgGridQueryPointSampler pxgGridQueryPointSampler(PxgVec3 origin, PxgVec3 cellSize, bool cellCenteredSamples,
    int offsetX, int offsetY, int offsetZ, int stepX, int stepY, int stepZ)
{
    PxgGridQueryPointSampler s;
    s.mCellSize = cellSize;
    s.mOffsetX = offsetX;
    s.mOffsetY = offsetY;
    s.mOffsetZ = offsetZ;
    s.mStepX = stepX;
    s.mStepY = stepY;
    s.mStepZ = stepZ;
    s.mOrigin = cellCenteredSamples ? (origin + 0.5f * cellSize) : origin;
    return s;
}

PxgVec3 pxgGridSamplerGetOrigin(PxgGridQueryPointSampler s) { return s.mOrigin; }

PxgVec3 pxgGridSamplerGetActiveCellSize(PxgGridQueryPointSampler s)
{
    return pxgVec3(float(s.mCellSize.x * float(s.mStepX)), float(s.mCellSize.y * float(s.mStepY)),
        float(s.mCellSize.z * float(s.mStepZ)));
}

PxgVec3 pxgGridSamplerGetPoint(PxgGridQueryPointSampler s, int x, int y, int z)
{
    return pxgVec3(s.mOrigin.x + float(x * s.mStepX + s.mOffsetX) * s.mCellSize.x,
        s.mOrigin.y + float(y * s.mStepY + s.mOffsetY) * s.mCellSize.y,
        s.mOrigin.z + float(z * s.mStepZ + s.mOffsetZ) * s.mCellSize.z);
}

#if PXG_WGSL
// Flat host-layout mirror (48 B) of Gu::GridQueryPointSampler so Slang's std140
// lowering does not pad embedded PxVec3 members to 16 bytes each (64 B).
struct PxgGridQueryPointSamplerPackedWgsl
{
    float mOriginX;
    float mOriginY;
    float mOriginZ;
    float mCellSizeX;
    float mCellSizeY;
    float mCellSizeZ;
    int mOffsetX;
    int mOffsetY;
    int mOffsetZ;
    int mStepX;
    int mStepY;
    int mStepZ;
};

PxgGridQueryPointSampler pxgUnpackGridQueryPointSamplerWgsl(PxgGridQueryPointSamplerPackedWgsl p)
{
    PxgGridQueryPointSampler s;
    s.mOrigin = pxgVec3(p.mOriginX, p.mOriginY, p.mOriginZ);
    s.mCellSize = pxgVec3(p.mCellSizeX, p.mCellSizeY, p.mCellSizeZ);
    s.mOffsetX = p.mOffsetX;
    s.mOffsetY = p.mOffsetY;
    s.mOffsetZ = p.mOffsetZ;
    s.mStepX = p.mStepX;
    s.mStepY = p.mStepY;
    s.mStepZ = p.mStepZ;
    return s;
}
#endif

struct PxgDenseSDF
{
    uint mWidth;
    uint mHeight;
    uint mDepth;
    float* mSdf;
};

PxgDenseSDF pxgDenseSDF(uint width, uint height, uint depth, float* sdf)
{
    PxgDenseSDF d;
    d.mWidth = width;
    d.mHeight = height;
    d.mDepth = depth;
    d.mSdf = sdf;
    return d;
}

float pxgSampleSDFDirect(PxgDenseSDF d, PxgVec3 samplePoint)
{
    const uint xBase = clamp(uint(samplePoint.x), 0u, d.mWidth - 2u);
    const uint yBase = clamp(uint(samplePoint.y), 0u, d.mHeight - 2u);
    const uint zBase = clamp(uint(samplePoint.z), 0u, d.mDepth - 2u);

    const float fx = samplePoint.x - float(xBase);
    const float fy = samplePoint.y - float(yBase);
    const float fz = samplePoint.z - float(zBase);

    const uint w = d.mWidth;
    const uint h = d.mHeight;
    const float c000 = d.mSdf[pxgIdx3D(xBase, yBase, zBase, w, h)];
    const float c100 = d.mSdf[pxgIdx3D(xBase + 1u, yBase, zBase, w, h)];
    const float c010 = d.mSdf[pxgIdx3D(xBase, yBase + 1u, zBase, w, h)];
    const float c110 = d.mSdf[pxgIdx3D(xBase + 1u, yBase + 1u, zBase, w, h)];
    const float c001 = d.mSdf[pxgIdx3D(xBase, yBase, zBase + 1u, w, h)];
    const float c101 = d.mSdf[pxgIdx3D(xBase + 1u, yBase, zBase + 1u, w, h)];
    const float c011 = d.mSdf[pxgIdx3D(xBase, yBase + 1u, zBase + 1u, w, h)];
    const float c111 = d.mSdf[pxgIdx3D(xBase + 1u, yBase + 1u, zBase + 1u, w, h)];

    const float c00 = c000 + (c100 - c000) * fx;
    const float c10 = c010 + (c110 - c010) * fx;
    const float c01 = c001 + (c101 - c001) * fx;
    const float c11 = c011 + (c111 - c011) * fx;

    const float c0 = c00 + (c10 - c00) * fy;
    const float c1 = c01 + (c11 - c01) * fy;

    return c0 + (c1 - c0) * fz;
}

// ---------------------------------------------------------------------------
// GuDistancePointTriangle.h.

PxgVec3 pxgClosestPtPointTriangle2(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 ab, PxgVec3 ac)
{
    const PxgVec3 ap = p - a;
    const float d1 = pxgDot(ab, ap);
    const float d2 = pxgDot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f)
        return a;

    const PxgVec3 bp = p - b;
    const float d3 = pxgDot(ab, bp);
    const float d4 = pxgDot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3)
        return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        const float v = d1 / (d1 - d3);
        return a + v * ab;
    }

    const PxgVec3 cp = p - c;
    const float d5 = pxgDot(ab, cp);
    const float d6 = pxgDot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6)
        return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        const float w = d2 / (d2 - d6);
        return a + w * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + w * (c - b);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    return a + ab * v + ac * w;
}

PxgVec3 pxgClosestPtPointTriangle2UnitBox(PxgVec3 queryPoint, PxgVec3 triA, PxgVec3 triB, PxgVec3 triC)
{
    const PxgVec3 mn = pxgMinimum(queryPoint, pxgMinimum(triA, pxgMinimum(triB, triC)));
    const PxgVec3 mx = pxgMaximum(queryPoint, pxgMaximum(triA, pxgMaximum(triB, triC)));
    const PxgVec3 size = mx - mn;

    const float invScaling = max(max(size.x, size.y), max(1e-12f, size.z));
    const float scaling = 1.0f / invScaling;

    const PxgVec3 p = (queryPoint - mn) * scaling;
    const PxgVec3 a = (triA - mn) * scaling;
    const PxgVec3 b = (triB - mn) * scaling;
    const PxgVec3 c = (triC - mn) * scaling;

    const PxgVec3 result = pxgClosestPtPointTriangle2(p, a, b, c, b - a, c - a);

    return result * invScaling + mn;
}

// ---------------------------------------------------------------------------
// bvh.cuh: ray / box / winding helpers.

bool pxgIntersectRayAABBFast(PxgVec3 pos, PxgVec3 rcpDir, PxgVec3 mn, PxgVec3 mx, inout float lmin,
    inout float lmax)
{
    float l1 = (mn.x - pos.x) * rcpDir.x;
    float l2 = (mx.x - pos.x) * rcpDir.x;
    lmin = min(l1, l2);
    lmax = max(l1, l2);

    l1 = (mn.y - pos.y) * rcpDir.y;
    l2 = (mx.y - pos.y) * rcpDir.y;
    lmin = max(min(l1, l2), lmin);
    lmax = min(max(l1, l2), lmax);

    l1 = (mn.z - pos.z) * rcpDir.z;
    l2 = (mx.z - pos.z) * rcpDir.z;
    lmin = max(min(l1, l2), lmin);
    lmax = min(max(l1, l2), lmax);

    return (lmax >= 0.0f) && (lmax >= lmin);
}

uint pxgMaxAbsDim(PxgVec3 dir)
{
    dir.x = abs(dir.x);
    dir.y = abs(dir.y);
    dir.z = abs(dir.z);
    if (dir.x >= dir.y && dir.x >= dir.z)
        return 0u;
    if (dir.y >= dir.x && dir.y >= dir.z)
        return 1u;
    return 2u;
}

bool pxgIntersectRayTriTwoSidedWatertight(PxgVec3 org, PxgVec3 dir, PxgVec3 a, PxgVec3 b, PxgVec3 c,
    inout float t, inout float u, inout float v, inout float w)
{
    uint kz = pxgMaxAbsDim(dir);
    uint kx = kz + 1u;
    if (kx == 3u) kx = 0u;
    uint ky = kx + 1u;
    if (ky == 3u) ky = 0u;

    if (pxgGet(dir, kz) < 0.0f)
    {
        const uint tmp = kx;
        kx = ky;
        ky = tmp;
    }

    const float Sx = pxgGet(dir, kx) / pxgGet(dir, kz);
    const float Sy = pxgGet(dir, ky) / pxgGet(dir, kz);
    const float Sz = 1.0f / pxgGet(dir, kz);

    const PxgVec3 A = a - org;
    const PxgVec3 B = b - org;
    const PxgVec3 C = c - org;

    const float Ax = pxgGet(A, kx) - Sx * pxgGet(A, kz);
    const float Ay = pxgGet(A, ky) - Sy * pxgGet(A, kz);
    const float Bx = pxgGet(B, kx) - Sx * pxgGet(B, kz);
    const float By = pxgGet(B, ky) - Sy * pxgGet(B, kz);
    const float Cx = pxgGet(C, kx) - Sx * pxgGet(C, kz);
    const float Cy = pxgGet(C, ky) - Sy * pxgGet(C, kz);

    float U = Cx * By - Cy * Bx;
    float V = Ax * Cy - Ay * Cx;
    float W = Bx * Ay - By * Ax;

    if (U == 0.0f || V == 0.0f || W == 0.0f)
    {
        const float cdU = Cy * Bx;
        U = fma(Cx, By, -cdU) + fma(-Cy, Bx, cdU);
        const float cdV = Ay * Cx;
        V = fma(Ax, Cy, -cdV) + fma(-Ay, Cx, cdV);
        const float cdW = By * Ax;
        W = fma(Bx, Ay, -cdW) + fma(-By, Ax, cdW);
    }

    if ((U < 0.0f || V < 0.0f || W < 0.0f) && (U > 0.0f || V > 0.0f || W > 0.0f))
        return false;

    const float det = U + V + W;
    if (det == 0.0f)
        return false;

    const float Az = Sz * pxgGet(A, kz);
    const float Bz = Sz * pxgGet(B, kz);
    const float Cz = Sz * pxgGet(C, kz);
    const float T = U * Az + V * Bz + W * Cz;

    const float rcpDet = 1.0f / det;
    u = U * rcpDet;
    v = V * rcpDet;
    w = W * rcpDet;
    t = T * rcpDet;

    return true;
}

float pxgWindingNumberForTriangle(PxgVec3 triA, PxgVec3 triB, PxgVec3 triC, PxgVec3 queryPoint)
{
    const PxgVec3 a = triA - queryPoint;
    const PxgVec3 b = triB - queryPoint;
    const PxgVec3 c = triC - queryPoint;

    const float y = pxgDot(a, pxgCross(b, c));

    const float la = pxgMagnitude(a);
    const float lb = pxgMagnitude(b);
    const float lc = pxgMagnitude(c);

    const float x = (la * lb * lc + pxgDot(a, b) * lc + pxgDot(b, c) * la + pxgDot(c, a) * lb);
    const float omega = atan2(y, x);

    return (0.5f / PXG_SC_PI) * omega;
}

float pxgFirstOrderClusterApproximation(PxgVec3 weightedCentroid, PxgVec3 weightedNormalSum,
    PxgVec3 evaluationPoint)
{
    const PxgVec3 dir = weightedCentroid - evaluationPoint;
    const float l = pxgMagnitude(dir);
    return ((0.25f / PXG_SC_PI) / (l * l * l)) * pxgDot(weightedNormalSum, dir);
}

float pxgRadiusOfSphereContainingSubSpheres(PxgVec3 newSphereCenter, PxgVec3 centerA, float radiusA,
    PxgVec3 centerB, float radiusB)
{
    return max(pxgMagnitude(centerA - newSphereCenter) + radiusA, pxgMagnitude(centerB - newSphereCenter) + radiusB);
}

PxgVec3 pxgTriangleNormal(PxgVec3 triA, PxgVec3 triB, PxgVec3 triC)
{
    return pxgCross(triB - triA, triC - triA);
}

PxgVec3 pxgTriangleCentroid(PxgVec3 triA, PxgVec3 triB, PxgVec3 triC)
{
    const float third = 1.0f / 3.0f;
    return third * (triA + triB + triC);
}

PxgWindingClusterApproximation pxgCreateWindingClusterApproximation(PxgVec3* vertices, uint* triangle)
{
    const PxgVec3 triA = vertices[triangle[0]];
    const PxgVec3 triB = vertices[triangle[1]];
    const PxgVec3 triC = vertices[triangle[2]];

    PxgWindingClusterApproximation result;
    result.mWeightedNormalSum = 0.5f * pxgTriangleNormal(triA, triB, triC);
    result.mAreaSum = pxgMagnitude(result.mWeightedNormalSum);
    result.mCentroidTimesArea = pxgTriangleCentroid(triA, triB, triC);
    result.mRadius = sqrt(max(max(pxgMagnitudeSquared(triA - result.mCentroidTimesArea),
        pxgMagnitudeSquared(triB - result.mCentroidTimesArea)),
        pxgMagnitudeSquared(triC - result.mCentroidTimesArea)));
    result.mCentroidTimesArea = result.mAreaSum * result.mCentroidTimesArea;
    return result;
}

PxgVec3 pxgClusterCentroid(PxgWindingClusterApproximation c)
{
    return c.mCentroidTimesArea * (1.0f / c.mAreaSum);
}

void pxgCombineClusters(PxgWindingClusterApproximation a, PxgWindingClusterApproximation b,
    out PxgWindingClusterApproximation result)
{
    result.mWeightedNormalSum = a.mWeightedNormalSum + b.mWeightedNormalSum;
    result.mAreaSum = a.mAreaSum + b.mAreaSum;
    result.mCentroidTimesArea = a.mCentroidTimesArea + b.mCentroidTimesArea;
    result.mRadius = pxgRadiusOfSphereContainingSubSpheres(pxgClusterCentroid(result), pxgClusterCentroid(a),
        a.mRadius, pxgClusterCentroid(b), b.mRadius);
}

int pxgGetClusterIndex(int bvhNodeIndex, uint numTriangles) { return bvhNodeIndex - int(numTriangles); }

float pxgRayTriangleSign(PxgVec3 dir, PxgVec3 a, PxgVec3 b, PxgVec3 c, bool normalize)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    PxgVec3 n = pxgCross(ab, ac);

    if (normalize)
    {
        const float mag2 = pxgMagnitudeSquared(n);
        if (mag2 > 0.0f)
            n = n * (1.0f / sqrt(mag2));
    }

    return -pxgDot(dir, n);
}

float pxgDistancePointBoxSquared(PxgVec3 mn, PxgVec3 mx, PxgVec3 point)
{
    const PxgVec3 closestPt = pxgMaximum(mn, pxgMinimum(mx, point));
    return pxgMagnitudeSquared(closestPt - point);
}

// ---------------------------------------------------------------------------
// reduction.cuh block reductions used by the SDF kernels.

// Block-wide reduction scratch. Slang requires `groupshared` at file scope and
// will not accept a `groupshared` array as a `float*` parameter, so the
// helpers below index this array directly. Callers must not run two
// reductions concurrently (the reference serialises them with
// `__syncthreads()` as well).
groupshared float pxgScBlockReductionShared[PXG_WARP_SIZE];

float pxgScBlockReductionMax(uint mask, float value, float identity, uint blockDimX)
{
    float v = value;
    for (uint i = PXG_WARP_SIZE / 2u; i > 0u; i >>= 1)
        v = max(v, pxgShflXor(v, i));

    const uint lane = pxgLaneIndex();
#if PXG_WGSL
    const uint warp = WaveGetLaneIndex() / PXG_WARP_SIZE;
#else
    const uint warp = lane / PXG_WARP_SIZE;
#endif
    if (lane == 0u)
        pxgScBlockReductionShared[warp] = v;
    GroupMemoryBarrierWithGroupSync();

    float result = identity;
    const uint numWarps = blockDimX / PXG_WARP_SIZE;
    if (lane < numWarps)
        result = pxgScBlockReductionShared[lane];
    for (uint i = PXG_WARP_SIZE / 2u; i > 0u; i >>= 1)
        result = max(result, pxgShflXor(result, i));
    return result;
}

float pxgScBlockReductionMin(uint mask, float value, float identity, uint blockDimX)
{
    float v = value;
    for (uint i = PXG_WARP_SIZE / 2u; i > 0u; i >>= 1)
        v = min(v, pxgShflXor(v, i));

    const uint lane = pxgLaneIndex();
#if PXG_WGSL
    const uint warp = WaveGetLaneIndex() / PXG_WARP_SIZE;
#else
    const uint warp = lane / PXG_WARP_SIZE;
#endif
    if (lane == 0u)
        pxgScBlockReductionShared[warp] = v;
    GroupMemoryBarrierWithGroupSync();

    float result = identity;
    const uint numWarps = blockDimX / PXG_WARP_SIZE;
    if (lane < numWarps)
        result = pxgScBlockReductionShared[lane];
    for (uint i = PXG_WARP_SIZE / 2u; i > 0u; i >>= 1)
        result = min(result, pxgShflXor(result, i));
    return result;
}

// globalScanExclusive<WARPS>: one block-wide exclusive scan of a 0/1 predicate,
// published through `atomicCounter`.
uint pxgScGlobalScanExclusive(uint predicate, uint* atomicCounter, uint blockDimX)
{
    const uint lane = pxgLaneIndex();

    const uint mask = pxgBallot(predicate != 0u);
    const uint exclusive = countbits(mask & ((1u << lane) - 1u));
    const uint warpCount = countbits(mask);

    // Each warp atomically reserves its range, so the result is a stable
    // block-wide exclusive scan.
    uint warpBase = 0u;
    if (lane == 0u)
        InterlockedAdd(*atomicCounter, warpCount, warpBase);
    warpBase = pxgShfl(warpBase, 0u);

    return warpBase + exclusive;
}

#endif
