// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/femClothPrimitives.cu: the
// `fc*Collision` primitive-contact cores plus the 12 kernels that drive them.
//
// Kept in its own translation unit (`pxg_np_femclothprim_common.slang`) so it
// can be developed in parallel with the softbodyPrimitives cores. The
// `sphereCollision.cuh`, `deformableElementFilter.cuh`, `tetPrimitivesCollide2`
// and `PxgFEMContactWriter` layers are used read-only from
// `pxg_np_convextri.slang` / `pxg_np_particle.slang`; everything new here is
// prefixed `pxgFcp` so the translation units can be merged by inclusion *or*
// linked side by side without duplicate symbols.
//
// `cloth_sdfMeshContactGenLaunch` is **not** ported. It samples
// `SparseSDFTexture` through `CUtexObject` (`tex3D<float>`), and the SDF voxels
// only exist inside that texture object: `PxgTriangleMesh` publishes the two
// handles (`mTexObject` / `mTexObjectSparse`) plus `subgridStarts`, but no
// voxel buffer and no texture dimensions the device could index. A
// bindless-buffer + manual trilinear fetch therefore needs a host-side change
// (`PxgTriangleMesh` would have to publish the SDF voxel buffer) that is
// outside this module's ownership. Recorded as blocked in the README.
//
// The reference keeps its per-warp scratch in `__shared__` and separates the
// phases with `__syncwarp()`. `AllMemoryBarrierWithWaveSync()` is `__threadfence_block()`
// - a fence, not an execution barrier - so every `__syncwarp()` becomes
// `AllMemoryBarrierWithWaveSync()`. The contact buffer is a dedicated
// `groupshared` array instead of aliasing the scratch bytes: the reference
// re-uses `s_scratch` for `s_contactsTransposed` and relies on `volatile` to
// defeat the compiler's aliasing assumptions.
//
// `contain` / `contains` / `trimPolygonByPlanes` are dead in the reference and
// are not ported.

#ifndef PXG_NP_FEMCLOTHPRIM_SLANG_H
#define PXG_NP_FEMCLOTHPRIM_SLANG_H

#include "pxg_np_convextri.slang"
#include "pxg_np_particle.slang"

// PxgNpKernelIndices.h: NP_TRIMESH_WARPS_PER_BLOCK.
static const uint PXG_FCP_TRIMESH_WARPS_PER_BLOCK = 2u;

// Per-warp contact staging. `polyClip4` writes eight floats per contact, so a
// full `PXG_NUM_TMP_CONTACTS_PER_PAIR` window is 256 floats. The reference
// allocates 32 * 16 = 512 floats per warp; the port keeps that size so the
// per-warp footprint matches.
static const uint PXG_FCP_CONTACTS_PER_WARP = 32u * 16u;

// PxVec3::normalizeSafe
float pxgFcpNormalizeSafe(inout PxgVec3 v)
{
    const float mag = pxgMagnitude(v);
    if (mag < 1e-20f)
    {
        v = pxgVec3(0.f, 0.f, 0.f);
        return 0.0f;
    }
    v = v * (1.0f / mag);
    return mag;
}

// PxTransform::transform(const PxTransform&)
PxgTransform pxgFcpTransformMultiply(PxgTransform a, PxgTransform b)
{
    PxgTransform r;
    r.p = pxgQuatRotate(a.q, b.p) + a.p;
    r.q = a.q * b.q;
    return r;
}

// PxEncodeParticleIndex
uint64_t pxgFcpEncodeParticleIndex(uint particleSystemId, uint particleId)
{
    return (uint64_t(particleSystemId) << 32ull) | uint64_t(particleId);
}

// ---------------------------------------------------------------------------
// PxgOutputIndex: hands out a contiguous contact range per warp.

struct PxgFcpOutputIndex
{
    uint mask;
    uint startIndex;
};

// Must be called by a full warp.
PxgFcpOutputIndex pxgFcpOutputIndexCreate(uint mask, uint* totalContactCount)
{
    PxgFcpOutputIndex indexer;
    indexer.mask = mask;
    indexer.startIndex = 0xffffffffu;

    const uint numContactsGenerated = countbits(mask);
    const uint lane = WaveGetLaneIndex();

    if (lane == 0u && numContactsGenerated > 0u)
        indexer.startIndex = pxgAtomicAddU32(totalContactCount, numContactsGenerated);

    indexer.startIndex = pxgShfl(indexer.startIndex, 0u);
    return indexer;
}

bool pxgFcpOutputIndexHasContact(PxgFcpOutputIndex indexer)
{
    return (indexer.mask & (1u << WaveGetLaneIndex())) != 0u;
}

uint pxgFcpOutputIndexGetIndex(PxgFcpOutputIndex indexer)
{
    const uint offset = pxgWarpScanExclusiveMask(indexer.mask, WaveGetLaneIndex());
    return indexer.startIndex + offset;
}

// ---------------------------------------------------------------------------
// PxPlane helpers the polyClip path needs.

// PxPlane::normalize(): `n /= m` is a reciprocal multiply, `d /= m` a division.
void pxgFcpPlaneNormalize(inout PxgCvxPlane p)
{
    const float m = pxgMagnitude(p.n);
    if (m > 0.0f)
    {
        const float inv = 1.0f / m;
        p.n = p.n * inv;
        p.d = p.d / m;
    }
}

PxgVec3 pxgFcpPlaneProject(PxgCvxPlane p, PxgVec3 v)
{
    return v - p.n * pxgCvxPlaneDistance(p, v);
}

// ---------------------------------------------------------------------------
// femClothPrimitives.cu helpers.

bool pxgFcpComputeBarycentric(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 p,
    out float4 barycentric)
{
    const float minEps = -1e-4f;
    const float maxEps = 1.f + 1e-4f;
    const PxgVec3 v0 = b - a;
    const PxgVec3 v1 = c - a;
    const PxgVec3 v2 = p - a;

    const float d00 = pxgDot(v0, v0);
    const float d01 = pxgDot(v0, v1);
    const float d11 = pxgDot(v1, v1);
    const float d20 = pxgDot(v2, v0);
    const float d21 = pxgDot(v2, v1);

    const float denom = d00 * d11 - d01 * d01;
    const float v = (d11 * d20 - d01 * d21) / denom;
    const float w = (d00 * d21 - d01 * d20) / denom;
    const float u = 1.f - v - w;

    barycentric = float4(u, v, w, 0.f);

    return (u >= minEps && u <= maxEps) && (v >= minEps && v <= maxEps) &&
        (w >= minEps && w <= maxEps);
}

uint pxgFcpVertPlaneCollide(PxgVec3 a, PxgTransform planeTransform, float contactDist,
    out float4 normalPens)
{
    const PxgVec3 pInPlaneSpace = pxgTransformInvPoint(planeTransform, a);

    // Get the plane normal.
    const PxgVec3 normal = pxgQuatGetBasisVector0(planeTransform.q);

    if (contactDist >= pInPlaneSpace.x)
    {
        normalPens = float4(normal.x, normal.y, normal.z, pInPlaneSpace.x);
        return 1u;
    }

    normalPens = float4(0.f, 0.f, 0.f, 0.f);
    return 0u;
}

uint pxgFcpTriSphereCollide(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 sphereCenter, float radius,
    float contactDist, bool sweptFaces, out float4 contacts[5], out float4 normalPens[5], out float4 barycentrics[5])
{
    for (uint k = 0u; k < 5u; ++k)
    {
        contacts[k] = float4(0.f, 0.f, 0.f, 0.f);
        normalPens[k] = float4(0.f, 0.f, 0.f, 0.f);
        barycentrics[k] = float4(0.f, 0.f, 0.f, 0.f);
    }

    // The three-vertex variant is compiled out in the reference (`if (0)`):
    // the vertex contacts are generated by the vertex kernels instead.
    uint count = 0u;

    const float inflatedRadius = radius + contactDist;
    const float sqInflatedRadius = inflatedRadius * inflatedRadius;

    float s, t;
    const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(sphereCenter, a, b, c, s, t);

    const PxgVec3 v = closestPt - sphereCenter;
    const float sqDist = pxgDot(v, v);
    const PxgVec3 da = a - sphereCenter;
    const PxgVec3 db = b - sphereCenter;
    const PxgVec3 dc = c - sphereCenter;
    const float minVertDist = sqrt(min(pxgDot(da, da), min(pxgDot(db, db), pxgDot(dc, dc))));
    const float chordSlack = max(1.5e-3f, 8.0e-4f * radius);

    if (sqInflatedRadius > sqDist)
    {
        const float dist = sqrt(sqDist);
        // The swept surface domain needs a face witness even when a
        // nearby vertex approximates the sphere at the start of the step.
        if (sweptFaces || dist + chordSlack < minVertDist)
        {
            PxgVec3 n;
            if (dist > 1e-8f)
            {
                const float recipMag = 1.f / dist;
                n = v * recipMag;
            }
            else
            {
                const PxgVec3 ab = b - a;
                const PxgVec3 ac = c - a;

                // Triangle surface normal.
                n = pxgNormalized(pxgCross(ab, ac));
            }

            const PxgVec3 contact = sphereCenter + n * radius;

            contacts[count] = float4(contact.x, contact.y, contact.z, 0.f);
            normalPens[count] = float4(n.x, n.y, n.z, dist - radius);
            barycentrics[count] = float4(1.f - s - t, s, t, 0.f);
            count++;
        }
    }

    return count;
}

// Return the number of contacts. `mPosition_InvMass` is world space, so this
// works as a local-space mesh.
uint pxgFcpSphereCollision(PxsCachedTransform sphereTransformCache,
    PxsCachedTransform clothTransformCache, float radius, float cDistance, PxgFEMCloth femCloth,
    uint triangleIdx, bool sweptFaces, out float4 outPoint[5], out float4 outNormalPen[5], out float4 outBarycentric[5])
{
    float4* positionInvMass = femCloth.mPosition_InvMass;
    uint4* vertIndices = femCloth.mTriangleVertexIndices;

    const uint4 triIdx = vertIndices[triangleIdx];
    const float4 af = positionInvMass[triIdx.x];
    const float4 bf = positionInvMass[triIdx.y];
    const float4 cf = positionInvMass[triIdx.z];

    const PxgVec3 a = pxgVec3(af.x, af.y, af.z);
    const PxgVec3 b = pxgVec3(bf.x, bf.y, bf.z);
    const PxgVec3 c = pxgVec3(cf.x, cf.y, cf.z);

    const PxgVec3 sphereCenter = sphereTransformCache.transform.p;

    return pxgFcpTriSphereCollide(a, b, c, sphereCenter, radius, cDistance, sweptFaces, outPoint, outNormalPen,
        outBarycentric);
}

PxgVec3 pxgFcpClosestPtPointSegment(PxgVec3 p0, PxgVec3 dir, float len, PxgVec3 point)
{
    float diff = pxgDot(point - p0, dir);
    diff = clamp(diff, 0.f, len);
    return p0 + dir * diff;
}

uint pxgFcpCapsuleCollision(PxsCachedTransform capsuleTransformCache,
    PxsCachedTransform clothTransformCache, PxgShape capsuleShape, PxgShape clothShape,
    float cDistance, PxgFEMCloth femCloth, uint triangleIdx, out float4 outPoint[5],
    out float4 outNormalPen[5], out float4 outBarycentric[5])
{
    for (uint k = 0u; k < 5u; ++k)
    {
        outPoint[k] = float4(0.f, 0.f, 0.f, 0.f);
        outNormalPen[k] = float4(0.f, 0.f, 0.f, 0.f);
        outBarycentric[k] = float4(0.f, 0.f, 0.f, 0.f);
    }
    float4* positionInvMass = femCloth.mPosition_InvMass;
    uint4* vertIndices = femCloth.mTriangleVertexIndices;

    const uint4 triIdx = vertIndices[triangleIdx];
    const float4 af = positionInvMass[triIdx.x];
    const float4 bf = positionInvMass[triIdx.y];
    const float4 cf = positionInvMass[triIdx.z];
    const PxgVec3 a = pxgVec3(af.x, af.y, af.z);
    const PxgVec3 b = pxgVec3(bf.x, bf.y, bf.z);
    const PxgVec3 c = pxgVec3(cf.x, cf.y, cf.z);

    // Geometries: capsule.
    const float halfHeight = capsuleShape.scale.scale.x;
    const float capsuleRadius = capsuleShape.scale.scale.y;

    // Capsule in triangle-mesh space.
    const PxgVec3 dir = pxgQuatGetBasisVector0(capsuleTransformCache.transform.q);
    const PxgVec3 tmp = dir * halfHeight;
    const PxgVec3 p = capsuleTransformCache.transform.p + tmp;
    const PxgVec3 q = capsuleTransformCache.transform.p - tmp;

    const float inflatedRadius = capsuleRadius + cDistance;
    const float sqInflatedRadius = inflatedRadius * inflatedRadius;

    uint numContacts = 0u;

    {
        float t, u, v;
        const float sqDist = pxgDistanceSegmentTriangleSquared(p, q, a, b, c, t, u, v);

        // Capsule overlap with triangles.
        if (sqInflatedRadius > sqDist)
        {
            const PxgVec3 pq = q - p;
            const PxgVec3 pointOnSegment = p + pq * t;
            const float w = 1.f - u - v;
            const PxgVec3 pointOnTriangle = a * w + b * u + c * v;
            const PxgVec3 normal = pxgNormalized(pointOnTriangle - pointOnSegment);

            const float4 barycentric = float4(w, u, v, 0.f);

            const float dist = sqrt(sqDist);
            const float pen = dist - capsuleRadius;

            const PxgVec3 pointOnCapsule = pointOnSegment + normal * capsuleRadius;
            outPoint[numContacts] =
                float4(pointOnCapsule.x, pointOnCapsule.y, pointOnCapsule.z, 0.f);
            outNormalPen[numContacts] = float4(normal.x, normal.y, normal.z, pen);
            outBarycentric[numContacts] = barycentric;
            numContacts++;
        }

        return numContacts;
    }
}

uint pxgFcpVertCapsuleCollide(PxgVec3 a, PxsCachedTransform capsuleTransformCache,
    PxsCachedTransform clothTransformCache, PxgShape capsuleShape, PxgShape clothShape,
    float cDistance, out float4 outPoint, out float4 outNormalPen)
{
    // Geometries: capsule.
    const float halfHeight = capsuleShape.scale.scale.x;
    const float capsuleRadius = capsuleShape.scale.scale.y;

    // Capsule in triangle-mesh space.
    const PxgVec3 dir = pxgQuatGetBasisVector0(capsuleTransformCache.transform.q);
    const PxgVec3 tmp = dir * halfHeight;
    const PxgVec3 p = capsuleTransformCache.transform.p + tmp;
    const PxgVec3 q = capsuleTransformCache.transform.p - tmp;

    const float inflatedRadius = capsuleRadius + cDistance;

    const float len = halfHeight * 2.f;
    const PxgVec3 closest0 = pxgFcpClosestPtPointSegment(q, dir, len, a);

    PxgVec3 nor0 = a - closest0;
    const float dist0 = pxgNormalize(nor0);

    if (dist0 < inflatedRadius)
    {
        outPoint = float4(a.x, a.y, a.z, 0.f);
        outNormalPen = float4(nor0.x, nor0.y, nor0.z, dist0 - capsuleRadius);
        return 1u;
    }

    outPoint = float4(0.f, 0.f, 0.f, 0.f);
    outNormalPen = float4(0.f, 0.f, 0.f, 0.f);
    return 0u;
}

// ---------------------------------------------------------------------------
// ConvexTriangleScratch: the reference derives from `ConvexScratch`.

struct PxgFcpConvexTriangleScratch
{
    PxgConvexScratch convex;
    PxgTransform trimeshToConvexTransform;
    PxgTransform convexTransform;
};

groupshared float pxgFcpContacts[PXG_FCP_TRIMESH_WARPS_PER_BLOCK][PXG_FCP_CONTACTS_PER_WARP];
groupshared PxgFcpConvexTriangleScratch pxgFcpScratch[PXG_FCP_TRIMESH_WARPS_PER_BLOCK];

struct PxgFcpScratchRef : IPxgCvxScratch
{
    uint warpIndex;

    uint64_t getConvexPtrA() { return pxgFcpScratch[warpIndex].convex.convexPtrA; }
    uint getHullDesc() { return pxgFcpScratch[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons; }
    PxgVec3 getConvexScale() { return pxgFcpScratch[warpIndex].convex.convexScale; }
    PxgQuat getConvexScaleRot() { return pxgFcpScratch[warpIndex].convex.convexScaleRot; }
    PxgVec3 getConvexCoM() { return pxgFcpScratch[warpIndex].convex.convexCenterOfMass; }
    float getContactDist() { return pxgFcpScratch[warpIndex].convex.contactDist; }
    PxgVec3 getTriangleLocNormal() { return pxgFcpScratch[warpIndex].convex.triangleLocNormal; }
    PxgVec3 getTriLocVert(uint idx) { return pxgFcpScratch[warpIndex].convex.triLocVerts[idx]; }
    uint getTriAdjTriIdx(uint idx) { return pxgFcpScratch[warpIndex].convex.triAdjTrisIdx[idx]; }
    PxgVec3 getScaledVert(uint idx) { return pxgFcpScratch[warpIndex].convex.convexScaledVerts[idx]; }
    PxgVec3 getPlaneN(uint idx) { return pxgFcpScratch[warpIndex].convex.convexPlaneN[idx]; }
    float getPlaneD(uint idx) { return pxgFcpScratch[warpIndex].convex.convexPlaneD[idx]; }
    [mutating] void setPlane(uint idx, PxgVec3 n, float d)
    {
        pxgFcpScratch[warpIndex].convex.convexPlaneN[idx] = n;
        pxgFcpScratch[warpIndex].convex.convexPlaneD[idx] = d;
    }
};

// PxMat33::PxMat33(const PxVec3&, const PxVec3&, const PxVec3&) is column-major.
PxgMat33 pxgFcpFindRotationMatrixFromZ(PxgVec3 to)
{
    const float e = to.z;
    const float f = abs(e);

    if (f <= 0.9999f)
    {
        // Normal case: `to` and `from` are neither parallel nor anti-parallel.
        const float vx = -to.y;
        const float vy = to.x;
        const float h = 1.0f / (1.0f + e); // Optimization by Gottfried Chen.
        const float hvx = h * vx;
        const float hvxy = hvx * vy;

        const PxgVec3 col0 = pxgVec3(e + hvx * vx, hvxy, vy);
        const PxgVec3 col1 = pxgVec3(hvxy, e + h * vy * vy, -vx);
        const PxgVec3 col2 = pxgVec3(-vy, vx, e);

        return pxgMat33(col0, col1, col2);
    }
    else
    {
        const PxgVec3 from = pxgVec3(0.0f, 0.0f, 1.0f);
        const PxgVec3 absFrom = pxgVec3(0.0f, 1.0f, 0.0f);

        const PxgVec3 u = absFrom - from;
        const PxgVec3 v = absFrom - to;

        const float c1 = -(2.0f / pxgDot(u, u));
        const float c2 = -(2.0f / pxgDot(v, v));
        const float c3 = c1 * c2 * (pxgDot(u, v));

        const PxgVec3 c1u = u * c1;
        const PxgVec3 c2v = v * c2;
        const PxgVec3 c3v = v * c3;

        float temp0 = c1u.x;
        float temp1 = c2v.x;
        float temp2 = c3v.x;

        PxgVec3 col0 = u * temp2 + v * temp1 + u * temp0;
        col0.x = col0.x + 1.f;

        temp0 = c1u.y;
        temp1 = c2v.y;
        temp2 = c3v.y;

        PxgVec3 col1 = u * temp2 + v * temp1 + u * temp0;
        col1.y = col1.y + 1.f;

        temp0 = c1u.z;
        temp1 = c2v.z;
        temp2 = c3v.z;

        PxgVec3 col2 = u * temp2 + v * temp1 + u * temp0;
        col2.z = col2.z + 1.f;

        return pxgMat33(col0, col1, col2);
    }
}

bool pxgFcpContainsParallel(PxgVec3 start, uint numVerts, PxgVec3 p)
{
    const uint tI = WaveGetLaneIndex();

    const float tx = p.x;
    const float ty = p.y;

    const float eps = PXG_EPS_REAL;
    bool intersect = false;

    const PxgVec3 endP = pxgCvxShuffleVec3(start, tI + 1u == numVerts ? 0u : tI + 1u);

    const float jy = endP.y;
    const float iy = start.y;

    const float minY = min(jy, iy);
    const float maxY = max(jy, iy);

    // minY == maxY means the segment is parallel to the ray, so it cannot
    // intersect.
    if ((minY != maxY) && ty >= minY && ty <= maxY && tI < numVerts)
    {
        const float jx = endP.x;
        const float ix = start.x;
        const float jix = ix - jx;
        const float jiy = iy - jy;
        const float jty = ty - jy;
        const float part1 = jty * jix;
        const float part2 = (jx + eps) * jiy;
        const float part3 = tx * jiy;

        const bool comp = jiy > 0.f;
        const float tmp = part1 + part2;
        const float comp1 = comp ? tmp : part3;
        const float comp2 = comp ? part3 : tmp;
        if (comp1 >= comp2)
            intersect = true;
    }

    // An odd number of intersections means the point is contained.
    const uint mask = pxgBallot(intersect);
    const uint numIntersects = countbits(mask);
    return (numIntersects % 2u) == 1u;
}

float pxgFcpSigned2DTriArea(PxgVec3 a, PxgVec3 b, PxgVec3 c)
{
    const PxgVec3 ca = a - c;
    const PxgVec3 cb = b - c;

    const float t0 = ca.x * cb.y;
    const float t1 = ca.y * cb.x;

    return t0 - t1;
}

// pAA is the polygon segment point, pBB the triangle segment point.
bool pxgFcpSegmentIntersect(PxgVec3 ipA, PxgVec3 ipB, PxgVec3 rpA, PxgVec3 rpB, PxgVec3 rMin,
    PxgVec3 rMax, out PxgVec3 pAA, out PxgVec3 pBB)
{
    const PxgVec3 iMin = pxgVec3(min(ipA.x, ipB.x), min(ipA.y, ipB.y), min(ipA.z, ipB.z));
    const PxgVec3 iMax = pxgVec3(max(ipA.x, ipB.x), max(ipA.y, ipB.y), max(ipA.z, ipB.z));

    const bool xCon = iMin.x > rMax.x || rMin.x > iMax.x;
    const bool yCon = iMin.y > rMax.y || rMin.y > iMax.y;

    pAA = pxgVec3(0.f, 0.f, 0.f);
    pBB = pxgVec3(0.f, 0.f, 0.f);

    if (xCon || yCon)
        return false;

    const float a1 = pxgFcpSigned2DTriArea(rpA, rpB, ipA);
    const float a2 = pxgFcpSigned2DTriArea(rpA, rpB, ipB);

    if ((a1 * a2) < 0.f)
    {
        const float a3 = pxgFcpSigned2DTriArea(ipA, ipB, rpA);
        const float a4 = pxgFcpSigned2DTriArea(ipA, ipB, rpB);

        if ((a3 * a4) < 0.f)
        {
            // These two segments intersect in 2D.
            const float t0 = a1 / (a2 - a1);

            pAA = ipA - (ipB - ipA) * t0; // Polygon point.

            const float t1 = a3 / (a4 - a3);
            pBB = rpA - (rpB - rpA) * t1; // Triangle point.
            return true;
        }
    }

    return false;
}

void pxgFcpAddContactsPos(uint mask, PxgVec3 contact, PxgVec3 normal, float pen,
    uint warpIndex, inout uint numContacts)
{
    // Each thread's mask might differ; every thread has to agree on one.
    int b = int(mask & pxgShflXor(mask, 16u));
    b &= int(pxgShflXor(uint(b), 8u));
    b &= int(pxgShflXor(uint(b), 4u));
    b &= int(pxgShflXor(uint(b), 2u));
    b &= int(pxgShflXor(uint(b), 1u));

    const uint count = countbits(uint(b));
    const uint lane = WaveGetLaneIndex();

    const int index = int(pxgWarpScanExclusiveMask(uint(b), lane)) + int(numContacts);

    if ((b & (1 << int(lane))) != 0 && index < int(PXG_NUM_TMP_CONTACTS_PER_PAIR))
    {
        pxgFcpContacts[warpIndex][8 * index + 0] = contact.x;
        pxgFcpContacts[warpIndex][8 * index + 1] = contact.y;
        pxgFcpContacts[warpIndex][8 * index + 2] = contact.z;
        pxgFcpContacts[warpIndex][8 * index + 3] = pen;

        pxgFcpContacts[warpIndex][8 * index + 4] = normal.x;
        pxgFcpContacts[warpIndex][8 * index + 5] = normal.y;
        pxgFcpContacts[warpIndex][8 * index + 6] = normal.z;
        pxgFcpContacts[warpIndex][8 * index + 7] = 0.f;
    }

    numContacts += count;
}

void pxgFcpAddContactsBary(uint mask, float4 barycentric, PxgVec3 normal, float pen,
    uint warpIndex, inout uint numContacts)
{
    int b = int(mask & pxgShflXor(mask, 16u));
    b &= int(pxgShflXor(uint(b), 8u));
    b &= int(pxgShflXor(uint(b), 4u));
    b &= int(pxgShflXor(uint(b), 2u));
    b &= int(pxgShflXor(uint(b), 1u));

    const uint count = countbits(uint(b));
    const uint lane = WaveGetLaneIndex();

    const int index = int(pxgWarpScanExclusiveMask(uint(b), lane)) + int(numContacts);

    if ((b & (1 << int(lane))) != 0 && index < int(PXG_NUM_TMP_CONTACTS_PER_PAIR))
    {
        pxgFcpContacts[warpIndex][8 * index + 0] = barycentric.x;
        pxgFcpContacts[warpIndex][8 * index + 1] = barycentric.y;
        pxgFcpContacts[warpIndex][8 * index + 2] = barycentric.z;
        pxgFcpContacts[warpIndex][8 * index + 3] = pen;

        pxgFcpContacts[warpIndex][8 * index + 4] = normal.x;
        pxgFcpContacts[warpIndex][8 * index + 5] = normal.y;
        pxgFcpContacts[warpIndex][8 * index + 6] = normal.z;
        pxgFcpContacts[warpIndex][8 * index + 7] = 0.f;
    }

    numContacts += count;
}

void pxgFcpAddContactsBary2(uint mask, float4 barycentric0, float4 barycentric1, PxgVec3 normal,
    float pen, uint warpIndex, inout uint numContacts)
{
    int b = int(mask & pxgShflXor(mask, 16u));
    b &= int(pxgShflXor(uint(b), 8u));
    b &= int(pxgShflXor(uint(b), 4u));
    b &= int(pxgShflXor(uint(b), 2u));
    b &= int(pxgShflXor(uint(b), 1u));

    const uint count = countbits(uint(b));
    const uint lane = WaveGetLaneIndex();

    const int index = int(pxgWarpScanExclusiveMask(uint(b), lane)) + int(numContacts);

    if ((b & (1 << int(lane))) != 0 && index < int(PXG_NUM_TMP_CONTACTS_PER_PAIR))
    {
        pxgFcpContacts[warpIndex][12 * index + 0] = barycentric0.x;
        pxgFcpContacts[warpIndex][12 * index + 1] = barycentric0.y;
        pxgFcpContacts[warpIndex][12 * index + 2] = barycentric0.z;
        pxgFcpContacts[warpIndex][12 * index + 3] = pen;

        pxgFcpContacts[warpIndex][12 * index + 4] = barycentric1.x;
        pxgFcpContacts[warpIndex][12 * index + 5] = barycentric1.y;
        pxgFcpContacts[warpIndex][12 * index + 6] = barycentric1.z;
        pxgFcpContacts[warpIndex][12 * index + 7] = 0.f;

        pxgFcpContacts[warpIndex][12 * index + 8] = normal.x;
        pxgFcpContacts[warpIndex][12 * index + 9] = normal.y;
        pxgFcpContacts[warpIndex][12 * index + 10] = normal.z;
        pxgFcpContacts[warpIndex][12 * index + 11] = 0.f;
    }

    numContacts += count;
}

// plane0 is convex, plane1 is the triangle, `axis` is the triangle normal.
uint pxgFcpPolyClip4(PxgCvxPlane plane0, PxgVec3 v0, uint nbVerts0, PxgCvxPlane plane1, PxgVec3 v1,
    PxgVec3 axis, float contactDist, uint warpIndex)
{
    uint numContacts = 0u;

    const uint tI = WaveGetLaneIndex();

    const PxgMat33 rot = pxgFcpFindRotationMatrixFromZ(axis);

    // Transform the triangle points to 2D.
    PxgVec3 triangleP = pxgVec3(0.f, 0.f, 0.f);
    if (tI < 3u)
        triangleP = pxgMat33Transform(rot, v1);

    // Transform the polygon points to 2D.
    PxgVec3 polyPoint = pxgVec3(0.f, 0.f, 0.f);
    if (tI < nbVerts0)
        polyPoint = pxgMat33Transform(rot, v0);

    const float sqContactDist = contactDist * contactDist;

    PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 contactPoint = pxgVec3(0.f, 0.f, 0.f);

    float dist = PXG_MAX_REAL;
    uint mask = 0u;

    // The three-vertex / two-axis-point variants are compiled out in the
    // reference (`if (0)`).

    mask = 0u;
    dist = PXG_MAX_REAL;

    for (int j = 0; j < int(nbVerts0); j++)
    {
        // 2D containment.
        const PxgVec3 v = pxgCvxShuffleVec3(polyPoint, uint(j));

        if (pxgFcpContainsParallel(triangleP, 3u, v))
            mask |= 1u << j;
    }

    if ((mask & (1u << tI)) != 0u)
    {
        const PxgVec3 tProjPoint = pxgFcpPlaneProject(plane1, v0);

        const PxgVec3 dir = v0 - tProjPoint;
        const float cosTheta = pxgDot(dir, plane0.n);

        const float sqDist = pxgDot(dir, dir);

        // The triangle is on the positive side of the polygon.
        if (cosTheta < 0.f)
        {
            if (sqDist > sqContactDist)
            {
                mask &= ~(1u << tI); // Clear the mask.
            }
            else
            {
                dist = sqrt(sqDist);
                normal = -pxgNormalized(dir);
                contactPoint = tProjPoint;
            }
        }
        else
        {
            dist = -sqrt(sqDist);
            normal = pxgNormalized(dir);
            contactPoint = tProjPoint;
        }
    }
    pxgFcpAddContactsPos(mask, contactPoint, normal, dist, warpIndex, numContacts);

    dist = PXG_MAX_REAL;

    PxgVec3 pAA, pBB;
    for (uint rStart = 0u, rEnd = 2u; rStart < 3u; rEnd = rStart++)
    {
        const PxgVec3 rpA = pxgCvxShuffleVec3(triangleP, rStart);
        const PxgVec3 rpB = pxgCvxShuffleVec3(triangleP, rEnd);

        const PxgVec3 rMin = pxgVec3(min(rpA.x, rpB.x), min(rpA.y, rpB.y), min(rpA.z, rpA.z));
        const PxgVec3 rMax = pxgVec3(max(rpA.x, rpB.x), max(rpA.y, rpB.y), max(rpA.z, rpA.z));

        const PxgVec3 ipB = pxgCvxShuffleVec3(polyPoint, tI + 1u == nbVerts0 ? 0u : tI + 1u);
        // Triangle segment (rpA, rpB), polygon segment (ipA, ipB). pAA is the
        // intersection point in the polygon, pBB in the triangle.
        bool hasContacts = (tI < nbVerts0)
            ? pxgFcpSegmentIntersect(polyPoint, ipB, rpA, rpB, rMin, rMax, pAA, pBB)
            : false;

        if (hasContacts)
        {
            // Rotate back to 3D space.
            const PxgVec3 pA = pxgCvxMat33TransformTranspose(rot, pAA);
            contactPoint = pxgCvxMat33TransformTranspose(rot, pBB);

            const PxgVec3 dir = pA - contactPoint;
            const float cosTheta = pxgDot(dir, plane0.n);

            const float sqDist = pxgDot(dir, dir);

            // The triangle is on the positive side of the polygon.
            if (cosTheta < 0.f)
            {
                if (sqDist > sqContactDist)
                    hasContacts = false;
                else
                {
                    dist = sqrt(sqDist);
                    normal = -pxgNormalized(dir);
                }
            }
            else
            {
                dist = -sqrt(sqDist);
                normal = pxgNormalized(dir);
            }
        }

        const uint mask2 = pxgBallot(hasContacts);

        const int index = int(pxgWarpScanExclusiveMask(mask2, tI)) + int(numContacts);

        if (hasContacts && index < int(PXG_NUM_TMP_CONTACTS_PER_PAIR))
        {
            pxgFcpContacts[warpIndex][8 * index + 0] = contactPoint.x;
            pxgFcpContacts[warpIndex][8 * index + 1] = contactPoint.y;
            pxgFcpContacts[warpIndex][8 * index + 2] = contactPoint.z;
            pxgFcpContacts[warpIndex][8 * index + 3] = dist;

            pxgFcpContacts[warpIndex][8 * index + 4] = normal.x;
            pxgFcpContacts[warpIndex][8 * index + 5] = normal.y;
            pxgFcpContacts[warpIndex][8 * index + 6] = normal.z;
            pxgFcpContacts[warpIndex][8 * index + 7] = 0.f;
        }

        numContacts += countbits(mask2);
    }

    return numContacts;
}

uint pxgFcpSelectPolygonFeatureIndex2(uint warpIndex, PxgVec3 minNormal,
    uint featureIndex, inout uint faceIndex2)
{
    // If featureIndex is one of the polygon face indices we are done; otherwise
    // a polygon face index has to be chosen.
    uint polyFaceIndex = featureIndex;
    faceIndex2 = 0xffffffffu;

    if (featureIndex == PXG_EDGE_FEATURE_IDX || featureIndex == PXG_TRI_FEATURE_IDX)
    {
        PxgFcpScratchRef sRef = { warpIndex };
        return pxgSelectPolygonFeatureIndex(sRef, minNormal, featureIndex, faceIndex2);
    }

    return polyFaceIndex;
}

void pxgFcpConvexTriangleContactGen(uint warpIndex,
    PxgNodeIndex rigidId, uint femClothId, uint triangleId, PxgFEMContactWriter* writer,
    PxgShape rigidShape)
{
    // SAT.
    float separation = -PXG_MAX_REAL;
    PxgVec3 minNormal = pxgVec3(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    uint featureIndex = 0xffffffffu;

    const uint64_t convexPtrA = pxgFcpScratch[warpIndex].convex.convexPtrA;
    const uint hullDesc = pxgFcpScratch[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbVerts = pxgCvxGetNbVerts(hullDesc);

    const uint lane = WaveGetLaneIndex();

    for (uint i = lane; i < nbVerts; i += PXG_WARP_SIZE)
    {
        const float4 v = pxgCvxGetVertices(convexPtrA)[i];
        pxgFcpScratch[warpIndex].convex.convexScaledVerts[i] = pxgVertex2Shape(pxgVec3(v.x, v.y, v.z),
            pxgFcpScratch[warpIndex].convex.convexScale, pxgFcpScratch[warpIndex].convex.convexScaleRot);
    }

    pxgWaveBarrier();

    PxgFcpScratchRef sRef = { warpIndex };
    const bool isSATPassed = pxgConvexMeshSAT(false, sRef, featureIndex, separation,
        minNormal);

    const float rest = pxgFcpScratch[warpIndex].convex.restDist;

    if (isSATPassed)
    {
        // Select the best polygon face.
        uint faceIndex2;
        const uint faceIndex1 = pxgFcpSelectPolygonFeatureIndex2(warpIndex, minNormal,
            featureIndex, faceIndex2);

        const PxgVec3 convexScale = pxgFcpScratch[warpIndex].convex.convexScale;
        const PxgQuat convexScaleRot = pxgFcpScratch[warpIndex].convex.convexScaleRot;

        uint* polyDescs = pxgCvxGetPolyDescs(convexPtrA, hullDesc);
        float4* planes = pxgCvxGetPlanes(convexPtrA, hullDesc);

        PxgCvxPlane triPlane = pxgCvxPlaneFromPointNormal(pxgFcpScratch[warpIndex].convex.triLocVerts[0],
            pxgFcpScratch[warpIndex].convex.triangleLocNormal);

        float4* vertices = pxgCvxGetVertices(convexPtrA);
        uint8_t* vertexData8 = pxgCvxGetVertexData8(convexPtrA, hullDesc);

        PxgVec3 verts0 = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 verts1 = pxgVec3(0.f, 0.f, 0.f);

        if (lane < 3u)
            verts1 = pxgFcpScratch[warpIndex].convex.triLocVerts[lane];

        const float contactDist = pxgFcpScratch[warpIndex].convex.contactDist;
        const PxgTransform convexTransform = pxgFcpScratch[warpIndex].convexTransform;

        // `pxgFcpScratch` is read above and the contact buffer is written below.
        pxgWaveBarrier();

        for (uint faceIndex = faceIndex1; faceIndex != 0xffffffffu;)
        {
            const float4 referencePolygonPlane = planes[faceIndex];
            PxgCvxPlane plane0 = pxgCvxPlane(
                pxgVertex2ShapeNormalVector(
                    pxgVec3(referencePolygonPlane.x, referencePolygonPlane.y, referencePolygonPlane.z),
                    convexScale, convexScaleRot),
                referencePolygonPlane.w);
            pxgFcpPlaneNormalize(plane0);

            const uint polyDesc = polyDescs[faceIndex];

            {
                const uint vref = pxgCvxGetVRef8(polyDesc);

                if (lane < pxgCvxGetNbVerts(polyDesc))
                {
                    const float4 v = vertices[vertexData8[vref + lane]];
                    verts0 = pxgVertex2Shape(pxgVec3(v.x, v.y, v.z), convexScale, convexScaleRot);
                }

                // WARNING! Contacts re-use the same per-warp buffer as the
                // intermediate buffers in the reference.
                uint numContactsGenerated = pxgFcpPolyClip4(plane0, verts0,
                    pxgCvxGetNbVerts(polyDesc), triPlane, verts1, minNormal, contactDist,
                    warpIndex);

                // Make sure the shared-memory writes are visible.
                pxgWaveBarrier();

                if (numContactsGenerated != 0u)
                {
                    const PxgVec3 a = pxgCvxShuffleVec3(verts1, 0u);
                    const PxgVec3 b = pxgCvxShuffleVec3(verts1, 1u);
                    const PxgVec3 c = pxgCvxShuffleVec3(verts1, 2u);

                    PxgVec3 pa = pxgVec3(0.f, 0.f, 0.f);
                    float sep = 0.f;
                    PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
                    float4 barycentric = float4(0.f, 0.f, 0.f, 0.f);
                    bool isValid = false;

                    if (lane < numContactsGenerated)
                    {
                        pa = pxgVec3(pxgFcpContacts[warpIndex][8u * lane + 0u],
                            pxgFcpContacts[warpIndex][8u * lane + 1u],
                            pxgFcpContacts[warpIndex][8u * lane + 2u]);
                        sep = pxgFcpContacts[warpIndex][8u * lane + 3u];

                        normal = pxgVec3(pxgFcpContacts[warpIndex][8u * lane + 4u],
                            pxgFcpContacts[warpIndex][8u * lane + 5u],
                            pxgFcpContacts[warpIndex][8u * lane + 6u]);

                        isValid = pxgFcpComputeBarycentric(a, b, c, pa, barycentric);
                    }

                    int mask = int(pxgBallot(isValid));

                    numContactsGenerated = countbits(uint(mask));

                    if (numContactsGenerated != 0u)
                    {
                        if (numContactsGenerated > 5u)
                        {
                            mask = pxgContactReduce(false, true, 5u, true, pa, sep, minNormal, mask,
                                0.f);
                        }

                        const PxgFcpOutputIndex indexer = pxgFcpOutputIndexCreate(uint(mask),
                            writer->totalContactCount);

                        if (mask > 0 && pxgFcpOutputIndexHasContact(indexer))
                        {
                            const uint ind = pxgFcpOutputIndexGetIndex(indexer);

                            // Transform pa / normal to world space.
                            const PxgVec3 worldP = pxgTransformPoint(convexTransform, pa);
                            const PxgVec3 worldNormal = pxgQuatRotate(convexTransform.q, normal);

                            const uint64_t pairInd0 = rigidId.mInd;
                            const uint pairInd1 = pxgCvxEncodeClothIndex(femClothId, triangleId);

                            pxgFemWriteRigidVsDeformableContact(writer, ind,
                                float4(worldP.x, worldP.y, worldP.z, rest),
                                float4(worldNormal.x, worldNormal.y, worldNormal.z, sep), barycentric,
                                pairInd0, pairInd1, rigidShape.materialIndex, rigidId.mInd);
                        }
                    }
                }

                // The contact buffer is read and written in the same loop, so
                // a barrier is required between the reads and the writes.
                pxgWaveBarrier();
            }
            faceIndex = faceIndex2;
            faceIndex2 = 0xffffffffu;
        }
    }
}

void pxgFcpClothConvexCollision(uint warpIndex, float toleranceLength,
    PxgContactManagerInput* cmInputs, uint4 curPair, PxsCachedTransform* transformCache,
    float* contactDistance, float* restDistance, PxgShape* gpuShapes, PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs, uint nbFilterPairs, PxgFEMContactWriter* writer)
{
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;

    PxgShape clothShape;
    PxgShape rigidShape;
    uint clothCacheRef;
    uint rigidCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        clothShape, clothCacheRef, rigidShape, rigidCacheRef);

    PxsCachedTransform clothTransformCache;
    pxgCachedTransformReadWarp(clothTransformCache, transformCache + clothCacheRef);

    PxsCachedTransform rigidTransformCache;
    pxgCachedTransformReadWarp(rigidTransformCache, transformCache + rigidCacheRef);

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[rigidCacheRef];
    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth cloth = femClothes[clothId];

    uint4* triVertInds = cloth.mTriangleVertexIndices;
    const uint4 triIdx = triVertInds[triangleIdx];

    const uint clothMask0 = pxgCvxEncodeClothIndex(clothId, triIdx.x);
    const uint clothMask1 = pxgCvxEncodeClothIndex(clothId, triIdx.y);
    const uint clothMask2 = pxgCvxEncodeClothIndex(clothId, triIdx.z);

    // If all verts are in the filter pair list, the rigid shape / triangle
    // pair does not need contacts.
    const bool skipTriangle = pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd,
                                   clothMask0) &&
        pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask1) &&
        pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask2);

    if (skipTriangle)
        return;

    const uint lane = WaveGetLaneIndex();

    if (lane == 0u)
    {
        const PxgTransform clothToConvexTransform =
            pxgDefTransformGetInverse(rigidTransformCache.transform);
        pxgFcpScratch[warpIndex].trimeshToConvexTransform = pxgFcpTransformMultiply(clothToConvexTransform,
            clothTransformCache.transform);
        pxgFcpScratch[warpIndex].convexTransform = rigidTransformCache.transform;
    }

    pxgWaveBarrier();

    if (lane == 0u)
    {
        // Shapes.
        pxgFcpScratch[warpIndex].convex.contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];
        pxgFcpScratch[warpIndex].convex.restDist = restDistance[cmIdx];
        pxgFcpScratch[warpIndex].convex.convexScaleRot = rigidShape.scale.rotation;

        pxgFcpScratch[warpIndex].convex.convexScale = rigidShape.scale.scale;

        uint8_t* convexPtrA = (uint8_t* )rigidShape.hullOrMeshPtr;
        pxgFcpScratch[warpIndex].convex.convexPtrA = uint64_t(convexPtrA);

        const float4 hull0CenterOfMassF4 = *(float4* )(convexPtrA);
        const PxgVec3 hull0CenterOfMass = pxgVec3(hull0CenterOfMassF4.x, hull0CenterOfMassF4.y,
            hull0CenterOfMassF4.z);

        // Transform the CoM into shape space.
        const PxgVec3 shapeSpaceCenterOfMass0 = pxgVertex2Shape(hull0CenterOfMass,
            rigidShape.scale.scale, rigidShape.scale.rotation);
        pxgFcpScratch[warpIndex].convex.convexCenterOfMass = shapeSpaceCenterOfMass0;

        convexPtrA = convexPtrA + 16;

        const uint4 tmp = *(uint4* )(convexPtrA);
        pxgFcpScratch[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;

        convexPtrA = convexPtrA + 16;

        const float4 polyData0Extents = *(float4* )(convexPtrA);
        const PxgVec3 convexExtents = pxgVec3(polyData0Extents.x, polyData0Extents.y,
            polyData0Extents.z);

        float4* trimeshVerts = cloth.mPosition_InvMass;

        const uint4 triIndices = triVertInds[triangleIdx];

        const float4 triV0F4 = trimeshVerts[triIndices.x];
        const float4 triV1F4 = trimeshVerts[triIndices.y];
        const float4 triV2F4 = trimeshVerts[triIndices.z];

        const PxgVec3 v0 = pxgVec3(triV0F4.x, triV0F4.y, triV0F4.z);
        const PxgVec3 v1 = pxgVec3(triV1F4.x, triV1F4.y, triV1F4.z);
        const PxgVec3 v2 = pxgVec3(triV2F4.x, triV2F4.y, triV2F4.z);

        const PxgTransform trimeshToConv = pxgFcpScratch[warpIndex].trimeshToConvexTransform;
        const PxgVec3 triLocVerts0 = pxgTransformPoint(trimeshToConv, v0);
        const PxgVec3 triLocVerts1 = pxgTransformPoint(trimeshToConv, v1);
        const PxgVec3 triLocVerts2 = pxgTransformPoint(trimeshToConv, v2);

        pxgFcpScratch[warpIndex].convex.triLocVerts[0] = triLocVerts0;
        pxgFcpScratch[warpIndex].convex.triLocVerts[1] = triLocVerts1;
        pxgFcpScratch[warpIndex].convex.triLocVerts[2] = triLocVerts2;

        const PxgVec3 triangleLocNormal =
            pxgNormalized(pxgCross(triLocVerts1 - triLocVerts0, triLocVerts2 - triLocVerts0));

        pxgFcpScratch[warpIndex].convex.triangleLocNormal = triangleLocNormal;
    }

    pxgWaveBarrier();

    pxgFcpConvexTriangleContactGen(warpIndex, rigidId, clothId, triangleIdx, writer,
        rigidShape);
}

// ---------------------------------------------------------------------------
// Cloth vertex vs convex.

PxgVec3 pxgFcpDistancePointSegment(PxgVec3 a, PxgVec3 b, PxgVec3 p)
{
    const PxgVec3 ap = p - a;
    const PxgVec3 ab = b - a;

    const float nom = pxgDot(ap, ab);
    const float denom = pxgDot(ab, ab);
    const float tValue = clamp(nom / denom, 0.f, 1.f);
    const float t = denom > 0.f ? tValue : 0.f;
    return a + ab * t;
}

void pxgFcpComputeClosestPolygon(PxgVec3 pVertexSpace, PxgCvxPlane plane, PxgVec3 vert,
    uint nbVertices, out PxgVec3 closestP, out float pen, PxgTransform transform)
{
    const uint lane = WaveGetLaneIndex();

    const PxgVec3 rpA = pxgCvxShuffleVec3(vert, lane);
    const PxgVec3 rpB = pxgCvxShuffleVec3(vert, lane + 1u == nbVertices ? 0u : lane + 1u);

    const PxgVec3 dir = rpA - rpB;
    const PxgVec3 edgePlaneNormal = pxgNormalized(pxgCross(plane.n, dir));

    // Project the point onto the edge plane.
    bool outside = false;
    float signDist = -PXG_MAX_REAL;
    if (lane < nbVertices)
    {
        signDist = pxgDot(pVertexSpace - rpA, edgePlaneNormal);
        outside = (signDist > 0.f);
    }

    const uint outsideMask = pxgBallot(outside);

    closestP = pxgVec3(0.f, 0.f, 0.f);
    pen = 0.f;

    if (outsideMask != 0u)
    {
        float pToSemSqDist = PXG_MAX_REAL;

        // The point is outside the edge plane.
        if (signDist > 0.f)
        {
            // Square distance from the point to the segment.
            closestP = pxgFcpDistancePointSegment(rpA, rpB, pVertexSpace);

            const PxgVec3 d = closestP - pVertexSpace;
            pToSemSqDist = pxgDot(d, d);
        }

        uint winnerLane;
        pToSemSqDist = pxgCvxWarpMinLane(pToSemSqDist, winnerLane);

        closestP.x = pxgShfl(closestP.x, winnerLane);
        closestP.y = pxgShfl(closestP.y, winnerLane);
        closestP.z = pxgShfl(closestP.z, winnerLane);

        pen = sqrt(pToSemSqDist);
    }
    else
    {
        pen = pxgCvxPlaneDistance(plane, pVertexSpace);
        closestP = pVertexSpace - plane.n * pen;
    }
}

void pxgFcpClosestVertToConvex(uint warpIndex, PxgVec3 shapeSpaceVert,
    out PxgVec3 outContact, out PxgVec3 outNormal, out float pen, PxgTransform transform)
{
    const uint lane = WaveGetLaneIndex();

    const PxgVec3 convexScale = pxgFcpScratch[warpIndex].convex.convexScale;
    const PxgQuat convexScaleRot = pxgFcpScratch[warpIndex].convex.convexScaleRot;
    const PxgVec3 pVertexSpace = pxgShape2Vertex(shapeSpaceVert, convexScale, convexScaleRot);
    const uint64_t convexPtrA = pxgFcpScratch[warpIndex].convex.convexPtrA;
    const uint hullDesc = pxgFcpScratch[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbPolygons = pxgCvxGetNbPolygons(hullDesc);
    uint* polyDescs = pxgCvxGetPolyDescs(convexPtrA, hullDesc);

    float4* vertices = pxgCvxGetVertices(convexPtrA);
    uint8_t* vertexData8 = pxgCvxGetVertexData8(convexPtrA, hullDesc);
    float4* planes = pxgCvxGetPlanes(convexPtrA, hullDesc);

    float maxVal = -PXG_MAX_REAL;
    uint maxIndex = 0u;
    bool outside = false;

    for (uint i = lane; i < nbPolygons; i += PXG_WARP_SIZE)
    {
        const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planes[i].x, planes[i].y, planes[i].z),
            planes[i].w);
        const float signDistVertexSpace = pxgCvxPlaneDistance(plane, pVertexSpace);
        const float scaleCoef = pxgMagnitude(pxgMul(pxgQuatRotate(convexScaleRot, plane.n),
            convexScale));
        const float signDist = signDistVertexSpace * scaleCoef; // Sign handled in vertex space.

        outside = outside || signDist > 0.f;

        if (signDist > maxVal)
        {
            maxVal = signDist;
            maxIndex = i;
        }
    }

    const uint outsideMask = pxgBallot(outside);

    PxgVec3 closestP = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);

    if (outsideMask != 0u)
    {
        // The point is outside some of the planes.
        float minDist = PXG_MAX_REAL;

        // All of the threads go into this loop.
        for (uint i = 0u; i < nbPolygons; i += PXG_WARP_SIZE)
        {
            const uint idx = i + lane;
            bool intersect = false;

            if (idx < nbPolygons)
            {
                const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planes[idx].x, planes[idx].y,
                                                    planes[idx].z),
                    planes[idx].w);
                const float signDist = pxgCvxPlaneDistance(plane, pVertexSpace);

                intersect = signDist > 0.f;
            }

            const uint mask = pxgBallot(intersect);

            for (uint j = mask; j != 0u; j = pxgClearLowestSetBit(j))
            {
                // Polygon id.
                const uint polyIdx = i + pxgLowestSetIndex(j);

                const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planes[polyIdx].x, planes[polyIdx].y,
                                                        planes[polyIdx].z),
                    planes[polyIdx].w);

                const uint polyDesc = polyDescs[polyIdx];
                const uint vref = pxgCvxGetVRef8(polyDesc);

                const uint nbVerts = pxgCvxGetNbVerts(polyDesc);

                PxgVec3 vert = pxgVec3(0.f, 0.f, 0.f);
                if (lane < nbVerts)
                {
                    const float4 v = vertices[vertexData8[vref + lane]];
                    vert = pxgVec3(v.x, v.y, v.z);
                }

                // A warp of threads; polyClosestP is in vertex space.
                PxgVec3 polyClosestP;
                float polyDist;
                pxgFcpComputeClosestPolygon(pVertexSpace, plane, vert, nbVerts, polyClosestP,
                    polyDist, transform);

                if (polyDist < minDist)
                {
                    minDist = polyDist;
                    closestP = polyClosestP;
                }
            }
        }

        // Normal in vertex space.
        normal = pVertexSpace - closestP;

        // maxVal in shape space.
        const PxgVec3 normalShapeSpace = pxgMul(pxgQuatRotate(convexScaleRot, normal), convexScale);
        maxVal = pxgMagnitude(normalShapeSpace); // Positive for points exterior to the rigid.
    }
    else
    {
        uint winnerLane;

        // All inside: get the plane with the largest maxVal (maxVal is
        // negative).
        maxVal = pxgCvxWarpMaxLane(maxVal, winnerLane);
        const uint polyFaceIndex = pxgShfl(maxIndex, winnerLane);

        const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planes[polyFaceIndex].x,
                                                planes[polyFaceIndex].y,
                                                planes[polyFaceIndex].z),
            planes[polyFaceIndex].w);
        closestP = pxgFcpPlaneProject(plane, pVertexSpace);
        normal = plane.n;
    }

    outContact = pxgVec3(0.f, 0.f, 0.f);
    outNormal = pxgVec3(0.f, 0.f, 0.f);
    pen = 0.f;

    if (lane == 0u)
    {
        // Vertex to shape space conversion.
        outContact = pxgVertex2Shape(closestP, convexScale, convexScaleRot);
        outNormal = pxgVertex2ShapeNormalVector(pxgVec3(normal.x, normal.y, normal.z), convexScale,
            convexScaleRot);
        pxgFcpNormalizeSafe(outNormal);

        // maxVal is already in shape space.
        pen = maxVal;
    }
}

void pxgFcpClothVertexConvexCollision(uint warpIndex, uint4 curPair, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, float* contactDistance, float* restDistances,
    PxgShape* gpuShapes, PxgFEMCloth* femClothes, PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs, uint nbFilterPairs, PxgFEMContactWriter* writer)
{
    const uint cmIdx = curPair.x;
    const uint vertexIdx = curPair.y;

    PxgShape clothShape;
    PxgShape rigidShape;
    uint clothCacheRef;
    uint rigidCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        clothShape, clothCacheRef, rigidShape, rigidCacheRef);

    PxsCachedTransform clothTransformCache;
    pxgCachedTransformReadWarp(clothTransformCache, transformCache + clothCacheRef);

    PxsCachedTransform rigidTransformCache;
    pxgCachedTransformReadWarp(rigidTransformCache, transformCache + rigidCacheRef);

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[rigidCacheRef];
    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth cloth = femClothes[clothId];

    const uint clothMask = pxgCvxEncodeClothIndex(clothId, vertexIdx);

    // If the vert index is in the filter pair list, the rigid shape / vertex
    // pair does not need contacts.
    if (pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask))
        return;

    const uint lane = WaveGetLaneIndex();

    const float contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];
    if (lane == 0u)
    {
        uint8_t* convexPtrA = (uint8_t* )rigidShape.hullOrMeshPtr;
        pxgFcpScratch[warpIndex].convex.convexPtrA = uint64_t(convexPtrA);

        convexPtrA = convexPtrA + 16;
        const uint4 tmp = *(uint4* )(convexPtrA);
        pxgFcpScratch[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;

        pxgFcpScratch[warpIndex].convex.convexScaleRot = rigidShape.scale.rotation;
        pxgFcpScratch[warpIndex].convex.convexScale = rigidShape.scale.scale;
        pxgFcpScratch[warpIndex].convex.contactDist = contactDist;
    }

    pxgWaveBarrier();

    const float4 p = cloth.mPosition_InvMass[vertexIdx];
    const PxgVec3 clothP = pxgVec3(p.x, p.y, p.z);

    const PxgTransform transform = rigidTransformCache.transform;
    const PxgVec3 shapeSpaceP = pxgTransformInvPoint(transform, clothP);

    // Contact is in the shape space of the polygon.
    PxgVec3 shapeSpaceClosestP;
    PxgVec3 shapeSpaceNormal;
    float pen;
    pxgFcpClosestVertToConvex(warpIndex, shapeSpaceP, shapeSpaceClosestP, shapeSpaceNormal, pen,
        transform);

    // Transform closestP to world space.
    const PxgVec3 worldP = pxgTransformPoint(transform, shapeSpaceClosestP);

    // Compute the normal.
    const PxgVec3 worldNormal = pxgNormalized(pxgQuatRotate(transform.q, shapeSpaceNormal));

    if (lane == 0u && (pen < contactDist))
    {
        const uint64_t pairInd0 = rigidId.mInd;
        const uint pairInd1 = pxgCvxEncodeClothIndex(clothId, vertexIdx);

        const float4 normalPen = float4(worldNormal.x, worldNormal.y, worldNormal.z, pen);
        const float rest = restDistances[cmIdx];
        const float4 contact = float4(worldP.x, worldP.y, worldP.z, rest);

        const uint ind = pxgAtomicAddU32(writer->totalContactCount, 1u);
        pxgFemWriteRigidVsDeformableContact(writer, ind, contact, normalPen,
            float4(0.f, 0.f, 0.f, 1.f /* 1 in w means a vertex, not a triangle */), pairInd0,
            pairInd1, rigidShape.materialIndex, rigidId.mInd);
    }
}

// ---------------------------------------------------------------------------
// Cloth vs particle system.

void pxgFcpClothParticleCollision(float toleranceLength, PxgContactManagerInput* cmInputs,
    uint4 curPair, PxsCachedTransform* transformCache, float* contactDistance, float* restDistances,
    PxgShape* gpuShapes, PxgDefParticleSystem* particleSystems, PxgFEMCloth* clothes,
    PxgFEMContactWriter* writer)
{
    const uint cmIdx = curPair.x;
    const uint particleIndex = curPair.y;
    const uint triangleIdx = curPair.z;

    PxgShape particleShape;
    PxgShape clothShape;
    uint particleCacheRef;
    uint clothCacheRef;
    pxgDefLoadShapePair(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, particleShape, particleCacheRef, clothShape, clothCacheRef);

    const float cDistance = contactDistance[particleCacheRef] + contactDistance[clothCacheRef];
    const float restDistance = restDistances[cmIdx];

    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth cloth = clothes[clothId];

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgDefParticleSystem particleSystem = particleSystems[particleSystemId];

    float4* sortedPose = particleSystem.mSortedPositions_InvMass;
    float4* meshVerts = cloth.mPosition_InvMass;

    const uint4 triVertIdx = cloth.mTriangleVertexIndices[triangleIdx];

    const float4 a_ = meshVerts[triVertIdx.x];
    const float4 b_ = meshVerts[triVertIdx.y];
    const float4 c_ = meshVerts[triVertIdx.z];

    const PxgVec3 a = pxgVec3(a_.x, a_.y, a_.z);
    const PxgVec3 b = pxgVec3(b_.x, b_.y, b_.z);
    const PxgVec3 c = pxgVec3(c_.x, c_.y, c_.z);

    const float4 p_ = sortedPose[particleIndex];

    const PxgVec3 p = pxgVec3(p_.x, p_.y, p_.z);

    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;

    // p is outside.
    const PxgVec3 closestPt = pxgDefClosestPtPointTriangle2(p, a, b, c, ab, ac);
    const PxgVec3 v = p - closestPt;
    const float sqDist = pxgDot(v, v);

    const float sqContactDistance = cDistance * cDistance;

    if (sqDist <= sqContactDistance)
    {
        const float m = sqrt(sqDist);
        const PxgVec3 n = v * (1.0f / m);
        const float pen = m - restDistance;
        const PxgVec3 contact = p - n * restDistance;

        float4 tBarycentric;
        pxgFcpComputeBarycentric(a, b, c, closestPt, tBarycentric);

        const int index = int(pxgAtomicAddU32(writer->totalContactCount, 1u));

        const uint64_t pairInd0 = pxgFcpEncodeParticleIndex(particleSystemId, particleIndex);
        const uint pairInd1 = pxgCvxEncodeClothIndex(clothId, triangleIdx);

        pxgFemWriteContact(writer, uint(index), float4(contact.x, contact.y, contact.z, 0.f),
            float4(-n.x, -n.y, -n.z, pen), tBarycentric, pairInd0, pairInd1, pairInd0);
    }
}

// ---------------------------------------------------------------------------
// Cloth box vs triangle: re-uses the convex/triangle core.

void pxgFcpClothBoxTriangleCollision(uint warpIndex, float toleranceLength,
    PxgContactManagerInput* cmInputs, uint4 curPair, PxsCachedTransform* transformCache,
    float* contactDistance, float* restDistance, PxgShape* gpuShapes, PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs, uint nbFilterPairs, PxgFEMContactWriter* writer)
{
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;

    PxgShape clothShape;
    PxgShape rigidShape;
    uint clothCacheRef;
    uint rigidCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        clothShape, clothCacheRef, rigidShape, rigidCacheRef);

    PxsCachedTransform clothTransformCache;
    pxgCachedTransformReadWarp(clothTransformCache, transformCache + clothCacheRef);

    PxsCachedTransform rigidTransformCache;
    pxgCachedTransformReadWarp(rigidTransformCache, transformCache + rigidCacheRef);

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[rigidCacheRef];
    const uint clothId = clothShape.particleOrSoftbodyId;

    const PxgFEMCloth cloth = femClothes[clothId];

    uint4* vertIndices = cloth.mTriangleVertexIndices;

    const uint4 triIdx = vertIndices[triangleIdx];

    const uint clothMask0 = pxgCvxEncodeClothIndex(clothId, triIdx.x);
    const uint clothMask1 = pxgCvxEncodeClothIndex(clothId, triIdx.y);
    const uint clothMask2 = pxgCvxEncodeClothIndex(clothId, triIdx.z);

    const bool skipTriangle = pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd,
                                   clothMask0) &&
        pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask1) &&
        pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask2);

    if (skipTriangle)
        return;

    const uint lane = WaveGetLaneIndex();

    if (lane == 0u)
    {
        const PxgTransform clothToConvexTransform =
            pxgDefTransformGetInverse(rigidTransformCache.transform);
        pxgFcpScratch[warpIndex].trimeshToConvexTransform = pxgFcpTransformMultiply(clothToConvexTransform,
            clothTransformCache.transform);
        pxgFcpScratch[warpIndex].convexTransform = rigidTransformCache.transform;
    }

    pxgWaveBarrier();

    if (lane == 0u)
    {
        // Shapes.
        pxgFcpScratch[warpIndex].convex.contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];
        pxgFcpScratch[warpIndex].convex.restDist = restDistance[cmIdx];
        pxgFcpScratch[warpIndex].convex.convexScaleRot = rigidShape.scale.rotation;

        pxgFcpScratch[warpIndex].convex.convexScale = rigidShape.scale.scale;

        uint8_t* convexPtrA = (uint8_t* )rigidShape.hullOrMeshPtr;
        pxgFcpScratch[warpIndex].convex.convexPtrA = uint64_t(convexPtrA);

        const float4 hull0CenterOfMassF4 = *(float4* )(convexPtrA);
        const PxgVec3 hull0CenterOfMass = pxgVec3(hull0CenterOfMassF4.x, hull0CenterOfMassF4.y,
            hull0CenterOfMassF4.z);
        // Transform the CoM into shape space.
        const PxgVec3 shapeSpaceCenterOfMass0 = pxgVertex2Shape(hull0CenterOfMass,
            rigidShape.scale.scale, rigidShape.scale.rotation);

        pxgFcpScratch[warpIndex].convex.convexCenterOfMass = shapeSpaceCenterOfMass0;

        convexPtrA = convexPtrA + 16;

        const uint4 tmp = *(uint4* )(convexPtrA);
        pxgFcpScratch[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;

        convexPtrA = convexPtrA + 16;

        const float4 polyData0Extents = *(float4* )(convexPtrA);
        const PxgVec3 convexExtents = pxgVec3(polyData0Extents.x, polyData0Extents.y,
            polyData0Extents.z);

        float4* trimeshVerts = cloth.mPosition_InvMass;

        uint4* triVertInds = cloth.mTriangleVertexIndices;

        const uint4 triIndices = triVertInds[triangleIdx];

        const float4 triV0F4 = trimeshVerts[triIndices.x];
        const float4 triV1F4 = trimeshVerts[triIndices.y];
        const float4 triV2F4 = trimeshVerts[triIndices.z];

        const PxgVec3 v0 = pxgVec3(triV0F4.x, triV0F4.y, triV0F4.z);
        const PxgVec3 v1 = pxgVec3(triV1F4.x, triV1F4.y, triV1F4.z);
        const PxgVec3 v2 = pxgVec3(triV2F4.x, triV2F4.y, triV2F4.z);

        const PxgTransform trimeshToConv = pxgFcpScratch[warpIndex].trimeshToConvexTransform;
        const PxgVec3 triLocVerts0 = pxgTransformPoint(trimeshToConv, v0);
        const PxgVec3 triLocVerts1 = pxgTransformPoint(trimeshToConv, v1);
        const PxgVec3 triLocVerts2 = pxgTransformPoint(trimeshToConv, v2);

        pxgFcpScratch[warpIndex].convex.triLocVerts[0] = triLocVerts0;
        pxgFcpScratch[warpIndex].convex.triLocVerts[1] = triLocVerts1;
        pxgFcpScratch[warpIndex].convex.triLocVerts[2] = triLocVerts2;

        const PxgVec3 triangleLocNormal =
            pxgNormalized(pxgCross(triLocVerts1 - triLocVerts0, triLocVerts2 - triLocVerts0));

        pxgFcpScratch[warpIndex].convex.triangleLocNormal = triangleLocNormal;
    }

    pxgWaveBarrier();

    pxgFcpConvexTriangleContactGen(warpIndex, rigidId, clothId, triangleIdx, writer,
        rigidShape);
}

// ---------------------------------------------------------------------------
// Cloth triangle vs static triangle (height field / triangle mesh).

PxgVec3 pxgFcpIntersectionPoint(PxgCvxPlane plane, PxgVec3 a, PxgVec3 b)
{
    const float distA = abs(pxgCvxPlaneDistance(plane, a));
    const float distB = abs(pxgCvxPlaneDistance(plane, b));
    const float f = distA / (distA + distB);
    return a * (1.0f - f) + b * f;
}

void pxgFcpInsert(inout PxgVec3 arr[8], int arrCount, int index, PxgVec3 element)
{
    for (int i = arrCount; i > index; --i)
        arr[i] = arr[i - 1];
    arr[index] = element;
}

// Cuts / trims a polygon loop in 3D using a plane. Points on the normal
// direction of the plane are removed. Returns the new loop count; the loop
// vertices are modified in place, so `loop` must provide enough space.
int pxgFcpTrim(PxgCvxPlane plane, inout PxgVec3 loop[8], int loopCount)
{
    if (loopCount < 3)
        return loopCount;

    PxgVec3 intersectionA;
    int changeA = -1;
    PxgVec3 intersectionB;
    int changeB = -1;

    bool keep = false;

    bool prevOutside = pxgCvxPlaneDistance(plane, loop[0]) > 0.0f;
    for (int i = 0; i < loopCount; ++i)
    {
        const bool outside = pxgCvxPlaneDistance(plane, loop[(i + 1) % loopCount]) > 0.0f;
        if (outside != prevOutside)
        {
            const PxgVec3 intersection = pxgFcpIntersectionPoint(plane, loop[i],
                loop[(i + 1) % loopCount]);
            if (changeA < 0)
            {
                changeA = i;
                keep = !prevOutside;
                intersectionA = intersection;
            }
            else
            {
                changeB = i;
                intersectionB = intersection;
            }
        }
        prevOutside = outside;
    }

    if (changeA >= 0 && changeB >= 0)
    {
        int loopIndexer = -1;
        for (int i = 0; i < loopCount; ++i)
        {
            if (keep)
                loop[++loopIndexer] = loop[i];

            if (i == changeA || i == changeB)
            {
                const PxgVec3 pt = i == changeA ? intersectionA : intersectionB;
                if (loopIndexer == i && !keep)
                {
                    pxgFcpInsert(loop, loopCount, ++loopIndexer, pt);
                    ++loopCount;
                    ++i;
                    ++changeB;
                }
                else
                    loop[++loopIndexer] = pt;

                keep = !keep;
            }
        }
        loopCount = loopIndexer + 1;
    }
    else if (prevOutside)
    {
        // No intersection: all points are on the same side of the plane. If all
        // are outside, remove all.
        loopCount = 0;
    }

    return loopCount;
}

PxgCvxPlane pxgFcpCreateEdgePlane(PxgVec3 triNormal, PxgVec3 edgeStart, PxgVec3 edgeEnd)
{
    const PxgVec3 n = pxgNormalized(pxgCross(edgeEnd - edgeStart, triNormal));
    return pxgCvxPlaneFromPointNormal(edgeStart, n);
}

// Requires an array with 8 elements.
int pxgFcpTrimTriangleByTriangle(inout PxgVec3 poly[8], int polyLength, PxgVec3 triA, PxgVec3 triB,
    PxgVec3 triC, float maxDistanceLimitPosNormalDir, float maxDistanceLimitNegNormalDir)
{
    PxgVec3 n = pxgCross(triB - triA, triC - triA);
    pxgFcpNormalizeSafe(n);

    polyLength = pxgFcpTrim(pxgFcpCreateEdgePlane(n, triA, triB), poly, polyLength);
    polyLength = pxgFcpTrim(pxgFcpCreateEdgePlane(n, triB, triC), poly, polyLength);
    polyLength = pxgFcpTrim(pxgFcpCreateEdgePlane(n, triC, triA), poly, polyLength);

    polyLength = pxgFcpTrim(pxgCvxPlaneFromPointNormal(triA + n * maxDistanceLimitPosNormalDir, n),
        poly, polyLength);
    polyLength = pxgFcpTrim(pxgCvxPlaneFromPointNormal(triA - n * maxDistanceLimitNegNormalDir, -n),
        poly, polyLength);

    return polyLength;
}

// Only works together with the trimTriangleByTriangle methods. For more general
// triangle edge planes, point-to-triangle distances must be used.
PxgVec3 pxgFcpGetDeepestPointSimplified(PxgVec3 poly[8], int polyLength, PxgCvxPlane plane,
    float tolerance, out float minDist)
{
    minDist = 1000000000;
    PxgVec3 deepestPoint = pxgVec3(0.f, 0.f, 0.f);
    int count = 0;
    for (int i = 0; i < polyLength; ++i)
    {
        const float d = pxgCvxPlaneDistance(plane, poly[i]);
        if (d < (minDist - tolerance))
        {
            minDist = d;
            deepestPoint = poly[i];
            count = 1;
        }
        else if (d < (minDist + tolerance))
        {
            deepestPoint = deepestPoint + poly[i];
            count++;
        }
    }
    // PxVec3::operator/= multiplies by the reciprocal.
    deepestPoint = deepestPoint * (1.0f / float(count));
    return deepestPoint;
}

struct PxgFcpFemContact
{
    PxgVec3 position;
    PxgVec3 normal;
    float separation;
    float4 barycentric;
};

bool pxgFcpStaticTriangleVsClothCollision(PxgVec3 localA0, PxgVec3 localB0, PxgVec3 localC0,
    PxgFEMCloth* cloth, uint4 clothVertInd, uint clothTriangleIdx, PxgTransform clothTransform,
    float cDistance, inout PxgFcpFemContact contact)
{
    const float4 a1f = cloth->mPosition_InvMass[clothVertInd.x];
    const float4 b1f = cloth->mPosition_InvMass[clothVertInd.y];
    const float4 c1f = cloth->mPosition_InvMass[clothVertInd.z];
    const PxgVec3 a1 = pxgVec3(a1f.x, a1f.y, a1f.z);
    const PxgVec3 b1 = pxgVec3(b1f.x, b1f.y, b1f.z);
    const PxgVec3 c1 = pxgVec3(c1f.x, c1f.y, c1f.z);

    PxgVec3 convexPoly[8];
    convexPoly[0] = a1;
    convexPoly[1] = b1;
    convexPoly[2] = c1;
    for (uint k = 3u; k < 8u; ++k)
        convexPoly[k] = pxgVec3(0.f, 0.f, 0.f);

    const PxgVec3 fixNormal = pxgNormalized(pxgCross(localB0 - localA0, localC0 - localA0));
    const PxgCvxPlane staticTrianglePlane = pxgCvxPlaneFromPointNormal(localA0, fixNormal);

    const int numPolyCorners = pxgFcpTrimTriangleByTriangle(convexPoly, 3, localA0, localB0,
        localC0, cDistance, cDistance);

    // Work in the plane of the static mesh triangle: trim the cloth triangle
    // such that it lies inside the mesh triangle (it potentially becomes a
    // convex polygon with up to 6 corners during that process), then find the
    // deepest point on that trimmed polygon. The deepest point is on a corner,
    // or on an edge if the edge is parallel to the mesh's triangle plane, or
    // all points have the same distance if cloth and static mesh triangle are
    // on parallel planes.
    float sep;
    const PxgVec3 deepestPoint = pxgFcpGetDeepestPointSimplified(convexPoly, numPolyCorners,
        staticTrianglePlane, 0.01f * cDistance, sep);

    const bool hasContact = sep < cDistance;

    if (hasContact)
    {
        float4 barycentric;
        pxgFcpComputeBarycentric(a1, b1, c1, deepestPoint, barycentric);
        contact.barycentric = barycentric;
        contact.position = pxgTransformPoint(clothTransform, deepestPoint);
        contact.normal = pxgQuatRotate(clothTransform.q, fixNormal);
        contact.separation = sep;
    }
    return hasContact;
}

// ---------------------------------------------------------------------------
// Kernels

#if !PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_SphereContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    uint stackSizeBytes,
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint sweptFaces,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    const uint stackSize = stackSizeBytes / 16u;
    const uint midPhasePairsFound = *midphasePairsNum;
    const uint numPairs = min(midPhasePairsFound, stackSize);

    uint4* pairs = (uint4* )stackPtr;

    const uint numWarpsRequired = (numPairs + (PXG_WARP_SIZE - 1u)) / PXG_WARP_SIZE;
    const uint numThreadsRequired = numWarpsRequired * PXG_WARP_SIZE;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    float4 contacts[5];
    float4 normalPens[5];
    float4 tBarycentric[5];

    // Each thread does collision detection between a triangle and a
    // sphere / plane.
    for (uint i = globalThreadIdx; i < numThreadsRequired; i += gridBlocks * groupDim.x)
    {
        uint numContacts = 0u;
        PxgNodeIndex rigidId;
        rigidId.mInd = 0ull;
        uint femClothId = 0xffffffffu;
        uint triangleId = 0xffffffffu;
        uint cmIdx = 0u;

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pairs[i];
            cmIdx = curPair.x;
            triangleId = curPair.y;

            PxgShape clothShape;
            PxgShape rigidShape;
            uint clothCacheRef;
            uint rigidCacheRef;
            pxgDefLoadShapePair(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
                clothShape, clothCacheRef, rigidShape, rigidCacheRef);

            const uint rigidType = rigidShape.type;

            rigidId = shapeToRigidRemapTable[rigidCacheRef];
            femClothId = clothShape.particleOrSoftbodyId;
            rigidMaterialIndex = rigidShape.materialIndex;

            const PxgFEMCloth femCloth = femClothes[femClothId];
            uint4* vertIndices = femCloth.mTriangleVertexIndices;

            const uint4 triIdx = vertIndices[triangleId];

            const uint clothMask0 = pxgCvxEncodeClothIndex(femClothId, triIdx.x);
            const uint clothMask1 = pxgCvxEncodeClothIndex(femClothId, triIdx.y);
            const uint clothMask2 = pxgCvxEncodeClothIndex(femClothId, triIdx.z);

            // If all verts are in the filter pair list, the rigid shape /
            // triangle pair does not need contacts.
            const bool skipTriangle = pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd,
                                           clothMask0) &&
                pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask1) &&
                pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask2);

            if (!skipTriangle)
            {
                const PxsCachedTransform rigidTransformCache = transformCache[rigidCacheRef];
                const float cDistance = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];

                if (rigidType == PXG_GEOMETRY_SPHERE)
                {
                    const PxsCachedTransform clothTransformCache = transformCache[clothCacheRef];

                    const PxgMeshScale rigidScale = rigidShape.scale;

                    numContacts = pxgFcpSphereCollision(rigidTransformCache, clothTransformCache,
                        rigidScale.scale.y, cDistance, femCloth, triangleId, sweptFaces!=0u, contacts,
                        normalPens, tBarycentric);
                }
                else
                {
                    const PxsCachedTransform trimeshTransformCache = transformCache[clothCacheRef];

                    numContacts = pxgFcpCapsuleCollision(rigidTransformCache, trimeshTransformCache,
                        rigidShape, clothShape, cDistance, femCloth, triangleId, contacts,
                        normalPens, tBarycentric);
                }
            }
        }

        // Run sum.
        const uint inclusiveSum = pxgWarpScanAdd(numContacts);

        const uint totalCount = pxgShfl(inclusiveSum, 31u);

        uint startIndex = 0xffffffffu;
        if (threadIndexInWarp == 0u && totalCount > 0u)
            startIndex = pxgAtomicAddU32(writer.totalContactCount, totalCount);

        startIndex = pxgShfl(startIndex, 0u);

        // First 8 bits for the cloth, the second 24 bits for the triangle
        // index.
        if (numContacts > 0u)
        {
            const uint64_t pairInd0 = rigidId.mInd;
            const uint pairInd1 = pxgCvxEncodeClothIndex(femClothId, triangleId);

            const float rest = restDistance[cmIdx];

            for (uint j = 0u; j < numContacts; ++j)
            {
                const uint index = startIndex + (inclusiveSum - numContacts) + j;
                float4 cont = contacts[j];
                cont.w = rest;
                pxgFemWriteRigidVsDeformableContact(&writer, index, cont, normalPens[j],
                    tBarycentric[j], pairInd0, pairInd1, rigidMaterialIndex, rigidId.mInd);
            }
        }
    }

    if (globalThreadIdx == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, midPhasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void cloth_SphereVertexContactGenLaunch(
    uint numWorkItems,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    // 32 sharded blocks deal with one test in parallel.
    const uint cmIdx = groupId.x >> 5u;
    const uint shardIdx = groupId.x & 31u;

    uint rigidMaterialIndex = 0xffffffffu;
    if (cmIdx < numWorkItems)
    {
        PxgShape clothShape;
        PxgShape rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgDefLoadShapePair(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const uint rigidType = rigidShape.type;

        const PxgNodeIndex rigidId = shapeToRigidRemapTable[rigidCacheRef];

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMCloth femCloth = femClothes[femClothId];

        float4* verts = femCloth.mPosition_InvMass;

        const uint numVerts = femCloth.mNbVerts;

        const PxsCachedTransform rigidTransformCache = transformCache[rigidCacheRef];

        const float contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];
        rigidMaterialIndex = rigidShape.materialIndex;

        float4 contact = float4(0.f, 0.f, 0.f, 0.f);
        float4 normalPen = float4(0.f, 0.f, 0.f, 0.f);
        uint64_t pairInd0 = 0ull;
        uint pairInd1 = 0u;

        const uint numRequiredThreads = (numVerts + 31u) & (~31u);

        const uint threadIndexInBlock = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE;

        const uint threadIndexInWarp = groupThreadId.x;

        // Each thread does collision detection between a triangle and
        // sphere / plane.
        const uint blockSpan = groupDim.x * groupDim.y;
        for (uint i = threadIndexInBlock + shardIdx * blockSpan; i < numRequiredThreads; i += blockSpan * 32u)
        {
            // numContacts is either 0 or 1.
            uint numContacts = 0u;

            if (i < numVerts)
            {
                const uint clothMask = pxgCvxEncodeClothIndex(femClothId, i);

                // If the vert index is in the filter pair list, the rigid
                // shape / vertex pair does not need contacts.
                const bool skipVertex = pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd,
                    clothMask);

                if (!skipVertex)
                {
                    contact = verts[i];
                    const PxgVec3 p = pxgVec3(contact.x, contact.y, contact.z);

                    if (rigidType == PXG_GEOMETRY_SPHERE)
                    {
                        const PxgMeshScale scale = rigidShape.scale;
                        const float radius = scale.scale.y;

                        numContacts = pxgCvxSphereSpherePoint(p, rigidTransformCache.transform.p, 0.f,
                            radius, contactDist, normalPen);
                    }
                    else
                    {
                        const PxsCachedTransform trimeshTransformCache = transformCache[clothCacheRef];

                        numContacts = pxgFcpVertCapsuleCollide(p, rigidTransformCache,
                            trimeshTransformCache, rigidShape, clothShape, contactDist, contact,
                            normalPen);
                    }
                }

                if (numContacts > 0u)
                {
                    pairInd0 = rigidId.mInd;
                    pairInd1 = pxgCvxEncodeClothIndex(femClothId, i);
                    contact.w = restDistance[cmIdx];
                }
            }

            const uint mask = pxgBallot(numContacts != 0u);

            const uint totalCount = countbits(mask);

            const uint threadOffset = pxgWarpScanExclusiveMask(mask, threadIndexInWarp);

            uint startIndex = 0xffffffffu;
            if (threadIndexInWarp == 0u && totalCount > 0u)
                startIndex = pxgAtomicAddU32(writer.totalContactCount, totalCount);

            startIndex = pxgShfl(startIndex, 0u);

            // First 8 bits for the cloth, the second 24 bits for the triangle
            // index.
            if (numContacts > 0u)
            {
                const uint index = startIndex + threadOffset;
                pxgFemWriteRigidVsDeformableContact(&writer, index, contact, normalPen,
                    float4(0.f, 0.f, 0.f, 1.f /* vertex contact */), pairInd0, pairInd1,
                    rigidMaterialIndex, rigidId.mInd);
            }
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void cloth_planeVertContactGenLaunch(
    uint numWorkItems,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    // 32 sharded blocks deal with one test in parallel.
    const uint cmIdx = groupId.x >> 5u;
    const uint shardIdx = groupId.x & 31u;

    uint rigidMaterialIndex = 0xffffffffu;
    if (cmIdx < numWorkItems)
    {
        PxgShape clothShape;
        PxgShape rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgDefLoadShapePair(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const PxgNodeIndex rigidId = shapeToRigidRemapTable[rigidCacheRef];

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMCloth femCloth = femClothes[femClothId];

        float4* verts = femCloth.mPosition_InvMass;

        const uint numVerts = femCloth.mNbVerts;

        const PxsCachedTransform rigidTransformCache = transformCache[rigidCacheRef];

        const float contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];
        rigidMaterialIndex = rigidShape.materialIndex;

        float4 contact = float4(0.f, 0.f, 0.f, 0.f);
        float4 normalPen = float4(0.f, 0.f, 0.f, 0.f);
        uint64_t pairInd0 = 0ull;
        uint pairInd1 = 0u;

        const uint numRequiredThreads = (numVerts + 31u) & (~31u);

        const uint threadIndexInBlock = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE;

        const uint threadIndexInWarp = groupThreadId.x;

        // Each thread does collision detection between a triangle and
        // sphere / plane.
        const uint blockSpan = groupDim.x * groupDim.y;
        for (uint i = threadIndexInBlock + shardIdx * blockSpan; i < numRequiredThreads; i += blockSpan * 32u)
        {
            // numContacts is either 0 or 1.
            uint numContacts = 0u;

            if (i < numVerts)
            {
                const float4 p = verts[i];
                const PxgVec3 clothP = pxgVec3(p.x, p.y, p.z);

                numContacts = pxgFcpVertPlaneCollide(clothP, rigidTransformCache.transform,
                    contactDist, normalPen);

                if (numContacts > 0u)
                {
                    const uint clothMask = pxgCvxEncodeClothIndex(femClothId, i);

                    // If the vert index is in the filter pair list, the rigid
                    // shape / vertex pair does not need contacts.
                    numContacts = pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd,
                                     clothMask)
                        ? 0u
                        : numContacts;

                    pairInd0 = rigidId.mInd;
                    pairInd1 = pxgCvxEncodeClothIndex(femClothId, i);

                    const PxgVec3 rigidP = clothP -
                        pxgVec3(normalPen.x, normalPen.y, normalPen.z) * normalPen.w;
                    contact = float4(rigidP.x, rigidP.y, rigidP.z, restDistance[cmIdx]);
                }
            }

            const uint mask = pxgBallot(numContacts != 0u);

            const uint totalCount = countbits(mask);

            const uint threadOffset = pxgWarpScanExclusiveMask(mask, threadIndexInWarp);

            uint startIndex = 0xffffffffu;
            if (threadIndexInWarp == 0u && totalCount > 0u)
                startIndex = pxgAtomicAddU32(writer.totalContactCount, totalCount);

            startIndex = pxgShfl(startIndex, 0u);

            // First 8 bits for the cloth, the second 24 bits for the triangle
            // index.
            if (numContacts > 0u)
            {
                const uint index = startIndex + threadOffset;
                pxgFemWriteRigidVsDeformableContact(&writer, index, contact, normalPen,
                    float4(0.f, 0.f, 0.f, 1.f), pairInd0, pairInd1, rigidMaterialIndex, rigidId.mInd);
            }
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_convexContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    PxgRigidFilterPair* clothRigidPairs,
    uint numClothRigidPairs,
    uint stackSizeBytes,
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIndex = groupThreadId.y;

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);
    uint4* pairs = (uint4* )stackPtr;

    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pairs[i];

        pxgFcpClothConvexCollision(warpIndex, tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable,
            clothRigidPairs, numClothRigidPairs, &writer);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_convexVertexContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    PxgRigidFilterPair* clothAttachmentPairs,
    uint nbClothAttachmentPairs,
    uint stackSizeBytes,
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIndex = groupThreadId.y;

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);
    uint4* pairs = (uint4* )stackPtr;

    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pairs[i];
        pxgFcpClothVertexConvexCollision(warpIndex, curPair, cmInputs, transformCache, contactDistance,
            restDistance, gpuShapes, femClothes, shapeToRigidRemapTable, clothAttachmentPairs,
            nbClothAttachmentPairs, &writer);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_heightfieldVertexContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* clothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    PxgFEMContactWriter writer,
    uint stackSizeBytes,
    uint* stackSizeNeededOnDevice,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    uint4* pairs = (uint4* )stackPtr;
    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    const uint paddedNumPairs = (numPairs + 31u) & (~31u);

    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalThreadIdx; i < paddedNumPairs; i += gridBlocks * groupDim.x)
    {
        bool hasContacts = false;
        uint64_t pairInd0 = 0ull;
        uint pairInd1 = 0u;
        PxgVec3 n = pxgVec3(0.f, 0.f, 0.f);
        float pen = 0.f;
        float4 contact = float4(0.f, 0.f, 0.f, 0.f);

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pairs[i];

            const uint cmIdx = curPair.x;
            const uint clothVertIndex = curPair.y;
            const uint hfTriangleIdx = curPair.z;

            const PxgContactManagerInput npWorkItem = cmInputs[cmIdx];

            PxgShape shape0 = gpuShapes[npWorkItem.shapeRef0];
            PxgShape shape1 = gpuShapes[npWorkItem.shapeRef1];

            PxgShape heightfieldShape;
            PxgShape clothShape;

            uint heightfieldTransformCacheRef;
            uint clothTransformCacheRef;

            if (shape0.particleOrSoftbodyId != 0xffffffffu)
            {
                clothShape = shape0;
                heightfieldShape = shape1;

                clothTransformCacheRef = npWorkItem.transformCacheRef0;
                heightfieldTransformCacheRef = npWorkItem.transformCacheRef1;
            }
            else
            {
                clothShape = shape1;
                heightfieldShape = shape0;

                clothTransformCacheRef = npWorkItem.transformCacheRef1;
                heightfieldTransformCacheRef = npWorkItem.transformCacheRef0;
            }
            rigidMaterialIndex = heightfieldShape.materialIndex;

            const PxgNodeIndex rigidId = shapeToRigidRemapTable[heightfieldTransformCacheRef];

            const PxsCachedTransform heightfieldTransformCache =
                transformCache[heightfieldTransformCacheRef];
            const PxsCachedTransform clothTransformCache = transformCache[clothTransformCacheRef];

            const PxgTransform hfTranform = heightfieldTransformCache.transform;

            uint* heightfieldData = (uint*)heightfieldShape.hullOrMeshPtr;
            const uint nbRows = heightfieldData[0];
            const uint nbCols = heightfieldData[1];
            PxHeightFieldSample* samples = (PxHeightFieldSample*)(heightfieldData + 2);

            PxgVec3 a, b, c;
            // vert is in the local space of the height field.
            uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
            pxgCvxGetTriangleVerts(a, b, c, false, unusedAdj, hfTriangleIdx, heightfieldShape.scale,
                nbRows, nbCols, samples);

            const uint clothId = clothShape.particleOrSoftbodyId;
            PxgFEMCloth* cloth = &clothes[clothShape.particleOrSoftbodyId];

            // World space.
            const float4 p0_ = cloth->mPosition_InvMass[clothVertIndex]; // Before integration.
            const float4 p1_ = cloth->mPosition_InvMass[clothVertIndex];

            const PxgVec3 p0 = pxgVec3(p0_.x, p0_.y, p0_.z);
            const PxgVec3 p1 = pxgVec3(p1_.x, p1_.y, p1_.z);

            const PxgTransform clothToHfTransform = pxgDefTransformGetInverse(hfTranform);
            const PxgTransform clothToHf = pxgFcpTransformMultiply(clothToHfTransform,
                clothTransformCache.transform);

            const PxgVec3 localP0 = pxgTransformPoint(clothToHf, p0);

            const PxgVec3 ab = b - a;
            const PxgVec3 ac = c - a;

            const PxgVec3 normal = pxgCross(ab, ac);

            // p is outside.
            const PxgVec3 localClosestPt = pxgDefClosestPtPointTriangle2(localP0, a, b, c, ab, ac);

            // Transform localClosestPt to world space.
            const PxgVec3 closestPt = pxgTransformPoint(hfTranform, localClosestPt);

            const PxgVec3 v = p0 - closestPt;
            const float sqDist = pxgDot(v, v);

            pen = sqrt(sqDist);
            n = v / pen;

            const PxgVec3 ap1 = p1 - closestPt;
            pen = pxgDot(ap1, n);

            const float cDistance = contactDistance[heightfieldTransformCacheRef] +
                contactDistance[clothTransformCacheRef];

            if ((pen <= cDistance) && pxgDot(normal, n) > 0.f)
            {
                pairInd0 = rigidId.mInd;
                pairInd1 = pxgCvxEncodeClothIndex(clothId, clothVertIndex);

                contact = float4(closestPt.x, closestPt.y, closestPt.z, restDistance[cmIdx]);
            }
        }

        const PxgFcpOutputIndex indexer = pxgFcpOutputIndexCreate(pxgBallot(hasContacts),
            writer.totalContactCount);
        if (hasContacts)
        {
            const uint index = pxgFcpOutputIndexGetIndex(indexer);
            pxgFemWriteRigidVsDeformableContact32(&writer, index, contact,
                float4(n.x, n.y, n.z, pen), float4(0.f, 0.f, 0.f, 1.f /* vertex contact */),
                pairInd0, pairInd1, rigidMaterialIndex, uint(pairInd0));
        }
    }

    if (globalThreadIdx == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_psContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistances,
    PxgShape* gpuShapes,
    PxgDefParticleSystem* particleSystems,
    PxgFEMCloth* clothes,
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

    uint4* pairs = (uint4* )stackPtr;
    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalThreadIdx; i < numPairs; i += gridBlocks * groupDim.x)
    {
        const uint4 curPair = pairs[i];

        pxgFcpClothParticleCollision(tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, restDistances, gpuShapes, particleSystems, clothes, &writer);
    }

    if (globalThreadIdx == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_meshVertexContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* clothes,
    PxgNodeIndex* shapeToRigidRemapTable,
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

    uint4* pairs = (uint4* )stackPtr;
    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);
    const uint paddedNumPairs = (numPairs + 31u) & (~31u);

    // Each warp does collision detection between a triangle and a primitive.
    for (uint i = globalThreadIdx; i < paddedNumPairs; i += gridBlocks * groupDim.x)
    {
        bool hasContacts = false;
        uint64_t pairInd0 = 0ull;
        uint pairInd1 = 0u;
        PxgVec3 n = pxgVec3(0.f, 0.f, 0.f);
        float pen = 0.f;
        float4 contact = float4(0.f, 0.f, 0.f, 0.f);

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pairs[i];

            const uint cmIdx = curPair.x;
            const uint clothVertIndex = curPair.y;
            const uint meshTriangleIdx = curPair.z;

            const PxgContactManagerInput npWorkItem = cmInputs[cmIdx];

            PxgShape shape0 = gpuShapes[npWorkItem.shapeRef0];
            PxgShape shape1 = gpuShapes[npWorkItem.shapeRef1];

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
            rigidMaterialIndex = trimeshShape.materialIndex;

            const PxgNodeIndex rigidId = shapeToRigidRemapTable[trimeshCacheRef];

            const PxsCachedTransform trimeshTransformCache = transformCache[trimeshCacheRef];
            const PxsCachedTransform clothTransformCache = transformCache[clothCacheRef];

            const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
            const PxgMeshScale trimeshScale = trimeshShape.scale;

            uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

            float4* trimeshVerts;
            uint4* trimeshVertIndices;
            PxgBV32DataPacked* trimeshBv32Nodes;
            pxgReadTriangleMesh2(trimeshGeomPtr, trimeshBv32Nodes, trimeshVerts, trimeshVertIndices);

            const uint4 triVertInd = trimeshVertIndices[meshTriangleIdx];

            // This is in vertex space.
            const float4 av = trimeshVerts[triVertInd.x];
            const float4 bv = trimeshVerts[triVertInd.y];
            const float4 cv = trimeshVerts[triVertInd.z];
            const PxgVec3 a = pxgVec3(av.x, av.y, av.z);
            const PxgVec3 b = pxgVec3(bv.x, bv.y, bv.z);
            const PxgVec3 c = pxgVec3(cv.x, cv.y, cv.z);

            const uint clothId = clothShape.particleOrSoftbodyId;
            PxgFEMCloth* cloth = &clothes[clothShape.particleOrSoftbodyId];

            // World space.
            const float4 p0_ = cloth->mPosition_InvMass[clothVertIndex]; // Before integration.
            const float4 p1_ = cloth->mPosition_InvMass[clothVertIndex];

            const PxgVec3 p0 = pxgVec3(p0_.x, p0_.y, p0_.z);
            const PxgVec3 p1 = pxgVec3(p1_.x, p1_.y, p1_.z);

            const PxgVec3 localP0 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, p0),
                trimeshScale.scale, trimeshScale.rotation);

            const PxgVec3 ab = b - a;
            const PxgVec3 ac = c - a;

            const PxgVec3 normal = pxgCross(ab, ac);

            // p is outside.
            const PxgVec3 localClosestPt = pxgDefClosestPtPointTriangle2(localP0, a, b, c, ab, ac);

            // Transform localClosestPt to world space.
            const PxgVec3 closestPt = pxgTransformPoint(trimeshToWorld,
                pxgVertex2Shape(localClosestPt, trimeshScale.scale, trimeshScale.rotation));

            const PxgVec3 v = p0 - closestPt;
            const float sqDist = pxgDot(v, v);

            pen = sqrt(sqDist);
            n = v / pen;

            const PxgVec3 ap1 = p1 - closestPt;
            pen = pxgDot(ap1, n);

            const float cDistance = contactDistance[trimeshCacheRef] + contactDistance[clothCacheRef];

            if ((pen <= cDistance) && pxgDot(normal, n) > 0.f)
            {
                pairInd0 = rigidId.mInd;
                pairInd1 = pxgCvxEncodeClothIndex(clothId, clothVertIndex);

                contact = float4(closestPt.x, closestPt.y, closestPt.z, restDistance[cmIdx]);
            }
        }

        const PxgFcpOutputIndex indexer = pxgFcpOutputIndexCreate(pxgBallot(hasContacts),
            writer.totalContactCount);
        if (hasContacts)
        {
            const uint index = pxgFcpOutputIndexGetIndex(indexer);

            pxgFemWriteRigidVsDeformableContact32(&writer, index, contact,
                float4(n.x, n.y, n.z, pen), float4(0.f, 0.f, 0.f, 1.f /* vertex contact */),
                pairInd0, pairInd1, rigidMaterialIndex, uint(pairInd0));
        }
    }

    if (globalThreadIdx == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void cloth_boxVertexContactGenLaunch(
    uint numWorkItems,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    // One block deals with one test.
    const uint cmIdx = groupId.x;

    uint rigidMaterialIndex = 0xffffffffu;
    if (cmIdx < numWorkItems)
    {
        PxgShape clothShape;
        PxgShape rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgDefLoadShapePair(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const PxgVec3 boxHalfExtents = rigidShape.scale.scale;

        const PxgNodeIndex rigidId = shapeToRigidRemapTable[rigidCacheRef];

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMCloth femCloth = femClothes[femClothId];

        float4* verts = femCloth.mPosition_InvMass;

        const uint numVerts = femCloth.mNbVerts;

        const float contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];
        rigidMaterialIndex = rigidShape.materialIndex;

        float4 contact = float4(0.f, 0.f, 0.f, 0.f);
        float4 normalPen = float4(0.f, 0.f, 0.f, 0.f);
        uint64_t pairInd0 = 0ull;
        uint pairInd1 = 0u;

        const uint numRequiredThreads = (numVerts + 31u) & (~31u);

        const uint threadIndexInBlock = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE;

        const uint threadIndexInWarp = groupThreadId.x;

        const float sphereRadius = 0.f;

        // Each thread does collision detection between a triangle and
        // sphere / plane.
        for (uint i = threadIndexInBlock; i < numRequiredThreads; i += groupDim.x * groupDim.y)
        {
            // numContacts is either 0 or 1.
            uint numContacts = 0u;

            if (i < numVerts)
            {
                const uint clothMask = pxgCvxEncodeClothIndex(femClothId, i);

                // If the vert index is in the filter pair list, the rigid
                // shape / vertex pair does not need contacts.
                const bool skipVertex = pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd,
                    clothMask);

                if (!skipVertex)
                {
                    const float4 p = verts[i];
                    const PxgVec3 clothP = pxgVec3(p.x, p.y, p.z);

                    numContacts = pxgCvxSphereBoxPoint(clothP, transformCache[rigidCacheRef].transform,
                        sphereRadius, boxHalfExtents, contactDist, normalPen);

                    if (numContacts != 0u)
                    {
                        pairInd0 = rigidId.mInd;
                        pairInd1 = pxgCvxEncodeClothIndex(femClothId, i); // Vert id.

                        const PxgVec3 rigidP = clothP -
                            pxgVec3(normalPen.x, normalPen.y, normalPen.z) * normalPen.w;
                        contact = float4(rigidP.x, rigidP.y, rigidP.z, restDistance[cmIdx]);
                    }
                }
            }

            const uint mask = pxgBallot(numContacts != 0u);

            const uint totalCount = countbits(mask);

            const uint threadOffset = pxgWarpScanExclusiveMask(mask, threadIndexInWarp);

            uint startIndex = 0xffffffffu;
            if (threadIndexInWarp == 0u && totalCount > 0u)
                startIndex = pxgAtomicAddU32(writer.totalContactCount, totalCount);

            startIndex = pxgShfl(startIndex, 0u);

            // First 8 bits for the cloth, the second 24 bits for the triangle
            // index.
            if (numContacts > 0u)
            {
                const uint index = startIndex + threadOffset;
                pxgFemWriteRigidVsDeformableContact(&writer, index, contact, normalPen,
                    float4(0.f, 0.f, 0.f, 1.f), pairInd0, pairInd1, rigidMaterialIndex, rigidId.mInd);
            }
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_boxTriangleContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    PxgRigidFilterPair* clothAttachmentPairs,
    uint nbClothAttachmentPairs,
    uint stackSizeBytes,
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIndex = groupThreadId.y;

    const uint globalWarpIdx = warpIndex + groupId.x * groupDim.y;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    uint4* pairs = (uint4* )stackPtr;

    // Each warp does collision detection between a tetrahedron and a primitive.
    for (uint i = globalWarpIdx; i < numPairs; i += gridBlocks * groupDim.y)
    {
        const uint4 curPair = pairs[i];

        pxgFcpClothBoxTriangleCollision(warpIndex, tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable,
            clothAttachmentPairs, nbClothAttachmentPairs, &writer);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_heightfieldContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* clothes,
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
    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    uint4* pairs = (uint4* )stackPtr;

    const uint l = ((numPairs + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE) * PXG_WARP_SIZE;
    PxgFcpFemContact c;

    for (uint i = globalThreadIdx; i < l; i += gridBlocks * groupDim.x)
    {
        bool hasContact = false;
        uint cmIdx = 0u;
        uint clothId = 0u;
        uint clothTriangleIdx = 0u;
        uint ref = 0u;

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pairs[i];

            cmIdx = curPair.x;
            clothTriangleIdx = curPair.y; // Cloth triangle index.
            const uint hfTriangleIdx = curPair.z; // Height field triangle index.

            const PxgContactManagerInput npWorkItem = cmInputs[cmIdx];
            PxgShape clothShape = gpuShapes[npWorkItem.shapeRef0];
            PxgShape heightfieldShape = gpuShapes[npWorkItem.shapeRef1];

            rigidMaterialIndex = heightfieldShape.materialIndex;

            ref = npWorkItem.transformCacheRef1;
            const PxsCachedTransform heightfieldTransformCache = transformCache[ref];
            const PxsCachedTransform clothTransformCache = transformCache[npWorkItem.transformCacheRef0];

            const PxgTransform hfTranform = heightfieldTransformCache.transform;
            const PxgTransform clothTranform = clothTransformCache.transform;

            const float cDistance = contactDistance[npWorkItem.transformCacheRef0] + contactDistance[ref];

            uint* heightfieldData = (uint*)heightfieldShape.hullOrMeshPtr;
            const uint nbRows = heightfieldData[0];
            const uint nbCols = heightfieldData[1];
            PxHeightFieldSample* samples = (PxHeightFieldSample*)(heightfieldData + 2);

            PxgVec3 a0, b0, c0;
            // vert is in the local space of the height field.
            uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
            pxgCvxGetTriangleVerts(a0, b0, c0, false, unusedAdj, hfTriangleIdx, heightfieldShape.scale,
                nbRows, nbCols, samples);

            const PxgTransform hfToClothTransform = pxgFcpTransformMultiply(
                pxgDefTransformGetInverse(clothTranform), hfTranform);
            const PxgVec3 localA0 = pxgTransformPoint(hfToClothTransform, a0);
            const PxgVec3 localB0 = pxgTransformPoint(hfToClothTransform, b0);
            const PxgVec3 localC0 = pxgTransformPoint(hfToClothTransform, c0);

            clothId = clothShape.particleOrSoftbodyId;

            PxgFEMCloth* cloth = &clothes[clothId];
            const uint4 clothVertInd = cloth->mTriangleVertexIndices[clothTriangleIdx];

            hasContact = pxgFcpStaticTriangleVsClothCollision(localA0, localB0, localC0, cloth,
                clothVertInd, clothTriangleIdx, clothTransformCache.transform, cDistance, c);
        }

        const uint index = pxgDefGlobalScanExclusiveSingleWarp(hasContact, writer.totalContactCount);

        if (hasContact)
        {
            const PxgNodeIndex rigidId = shapeToRigidRemapTable[ref];
            pxgFemWriteRigidVsDeformableContact32(&writer, index,
                float4(c.position.x, c.position.y, c.position.z, restDistance[cmIdx]),
                float4(c.normal.x, c.normal.y, c.normal.z, c.separation), c.barycentric,
                rigidId.mInd, pxgCvxEncodeClothIndex(clothId, clothTriangleIdx),
                rigidMaterialIndex, uint(rigidId.mInd));
        }
    }

    if (globalThreadIdx == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_meshContactGenLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* clothes,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    uint* stackSizeNeededOnDevice,
    PxgFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = *midphasePairsNum;
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    const uint globalThreadIdx = groupThreadId.x + groupId.x * groupDim.x;

    uint4* pairs = (uint4* )stackPtr;

    const uint l = ((numPairs + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE) * PXG_WARP_SIZE;
    PxgFcpFemContact c;

    for (uint i = globalThreadIdx; i < l; i += gridBlocks * groupDim.x)
    {
        bool hasContact = false;
        uint cmIdx = 0u;
        uint clothId = 0u;
        uint clothTriangleIdx = 0u;
        PxgNodeIndex rigidId;
        rigidId.mInd = 0ull;

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pairs[i];

            cmIdx = curPair.x;
            clothTriangleIdx = curPair.y; // Cloth triangle index.
            const uint meshTriangleIdx = curPair.z; // Mesh triangle index.

            const PxgContactManagerInput npWorkItem = cmInputs[cmIdx];
            PxgShape shape0 = gpuShapes[npWorkItem.shapeRef0];
            PxgShape shape1 = gpuShapes[npWorkItem.shapeRef1];

            const float cDistance = contactDistance[npWorkItem.transformCacheRef0] +
                contactDistance[npWorkItem.transformCacheRef1];

            PxgShape trimeshShape;
            PxgShape clothShape;
            uint clothCacheRef;
            uint trimeshCacheRef;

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
            rigidMaterialIndex = trimeshShape.materialIndex;

            rigidId = shapeToRigidRemapTable[trimeshCacheRef];

            clothId = clothShape.particleOrSoftbodyId;

            PxgFEMCloth* cloth = &clothes[clothId];
            const uint4 clothVertInd = cloth->mTriangleVertexIndices[clothTriangleIdx];

            const uint clothMask0 = pxgCvxEncodeClothIndex(clothId, clothVertInd.x);
            const uint clothMask1 = pxgCvxEncodeClothIndex(clothId, clothVertInd.y);
            const uint clothMask2 = pxgCvxEncodeClothIndex(clothId, clothVertInd.z);

            // If all verts are in the filter pair list, the rigid shape /
            // triangle pair does not need contacts.
            const bool skipTriangle = pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd,
                                           clothMask0) &&
                pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask1) &&
                pxgCvxFilterFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, clothMask2);

            if (!skipTriangle)
            {
                const PxsCachedTransform trimeshTransformCache = transformCache[trimeshCacheRef];
                const PxsCachedTransform clothTransformCache = transformCache[clothCacheRef];

                const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
                const PxgMeshScale trimeshScale = trimeshShape.scale;

                uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

                float4* trimeshVerts;
                uint4* trimeshVertIndices;
                PxgBV32DataPacked* trimeshBv32Nodes;
            pxgReadTriangleMesh2(trimeshGeomPtr, trimeshBv32Nodes, trimeshVerts, trimeshVertIndices);

                const uint4 triVertInd = trimeshVertIndices[meshTriangleIdx];
                const float4 v0f = trimeshVerts[triVertInd.x];
                const float4 v1f = trimeshVerts[triVertInd.y];
                const float4 v2f = trimeshVerts[triVertInd.z];
                const PxgVec3 triV0 = pxgVec3(v0f.x, v0f.y, v0f.z);
                const PxgVec3 triV1 = pxgVec3(v1f.x, v1f.y, v1f.z);
                const PxgVec3 triV2 = pxgVec3(v2f.x, v2f.y, v2f.z);

                const PxgTransform trimeshToClothTransform = pxgFcpTransformMultiply(
                    pxgDefTransformGetInverse(clothTransformCache.transform), trimeshToWorld);
                const PxgVec3 localA0 = pxgTransformPoint(trimeshToClothTransform,
                    pxgVertex2Shape(triV0, trimeshScale.scale, trimeshScale.rotation));
                const PxgVec3 localB0 = pxgTransformPoint(trimeshToClothTransform,
                    pxgVertex2Shape(triV1, trimeshScale.scale, trimeshScale.rotation));
                const PxgVec3 localC0 = pxgTransformPoint(trimeshToClothTransform,
                    pxgVertex2Shape(triV2, trimeshScale.scale, trimeshScale.rotation));

                hasContact = pxgFcpStaticTriangleVsClothCollision(localA0, localB0, localC0, cloth,
                    clothVertInd, clothTriangleIdx, clothTransformCache.transform, cDistance, c);
            }
        }

        const uint index = pxgDefGlobalScanExclusiveSingleWarp(hasContact, writer.totalContactCount);

        if (hasContact)
        {
            pxgFemWriteRigidVsDeformableContact32(&writer, index,
                float4(c.position.x, c.position.y, c.position.z, restDistance[cmIdx]),
                float4(c.normal.x, c.normal.y, c.normal.z, c.separation), c.barycentric,
                rigidId.mInd, pxgCvxEncodeClothIndex(clothId, clothTriangleIdx), rigidMaterialIndex,
                uint(rigidId.mInd));
        }
    }

    if (globalThreadIdx == 0u)
        InterlockedMax(*stackSizeNeededOnDevice, numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#endif

#if PXG_WGSL
// PxgNodeIndex (8 B: uint64 mInd) in arena form.

PxgVec3 pxgDefClosestPtPointTriangleWgsl(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, out float s, out float t)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    const PxgVec3 ap = p - a;
    const float d1 = pxgDot(ab, ap);
    const float d2 = pxgDot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f)
    {
        s = 0.0f;
        t = 0.0f;
        return a;
    }

    const PxgVec3 bp = p - b;
    const float d3 = pxgDot(ab, bp);
    const float d4 = pxgDot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3)
    {
        s = 1.0f;
        t = 0.0f;
        return b;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        const float v = d1 / (d1 - d3);
        s = v;
        t = 0.0f;
        return a + v * ab;
    }

    const PxgVec3 cp = p - c;
    const float d5 = pxgDot(ab, cp);
    const float d6 = pxgDot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6)
    {
        s = 0.0f;
        t = 1.0f;
        return c;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        const float w = d2 / (d2 - d6);
        s = 0.0f;
        t = w;
        return a + w * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        s = 1.0f - w;
        t = w;
        return b + w * (c - b);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    s = v;
    t = w;
    return a + ab * v + ac * w;
}

uint pxgFcpTriSphereCollideWgsl(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 sphereCenter, float radius,
    float contactDist, bool sweptFaces, out float4 contacts[5], out float4 normalPens[5], out float4 barycentrics[5])
{
    for (uint k = 0u; k < 5u; ++k)
    {
        contacts[k] = float4(0.f, 0.f, 0.f, 0.f);
        normalPens[k] = float4(0.f, 0.f, 0.f, 0.f);
        barycentrics[k] = float4(0.f, 0.f, 0.f, 0.f);
    }

    uint count = 0u;

    const float inflatedRadius = radius + contactDist;
    const float sqInflatedRadius = inflatedRadius * inflatedRadius;

    float s, t;
    const PxgVec3 closestPt = pxgDefClosestPtPointTriangleWgsl(sphereCenter, a, b, c, s, t);

    const PxgVec3 v = closestPt - sphereCenter;
    const float sqDist = pxgDot(v, v);
    const PxgVec3 da = a - sphereCenter;
    const PxgVec3 db = b - sphereCenter;
    const PxgVec3 dc = c - sphereCenter;
    const float minVertDist = sqrt(min(pxgDot(da, da), min(pxgDot(db, db), pxgDot(dc, dc))));
    const float chordSlack = max(1.5e-3f, 8.0e-4f * radius);

    if (sqInflatedRadius > sqDist)
    {
        const float dist = sqrt(sqDist);
        // The swept surface domain needs a face witness even when a
        // nearby vertex approximates the sphere at the start of the step.
        if (sweptFaces || dist + chordSlack < minVertDist)
        {
            PxgVec3 n;
            if (dist > 1e-8f)
            {
                const float recipMag = 1.f / dist;
                n = v * recipMag;
            }
            else
            {
                const PxgVec3 ab = b - a;
                const PxgVec3 ac = c - a;
                n = pxgNormalized(pxgCross(ab, ac));
            }

            const PxgVec3 contact = sphereCenter + n * radius;

            contacts[count] = float4(contact.x, contact.y, contact.z, 0.f);
            normalPens[count] = float4(n.x, n.y, n.z, dist - radius);
            barycentrics[count] = float4(1.f - s - t, s, t, 0.f);
            count++;
        }
    }

    return count;
}

uint pxgFcpSphereCollisionWgsl(PxsCachedTransformWgsl sphereTransformCache,
    PxsCachedTransformWgsl clothTransformCache, float radius, float cDistance, PxgFEMClothWgsl femCloth,
    uint triangleIdx, bool sweptFaces, out float4 outPoint[5], out float4 outNormalPen[5], out float4 outBarycentric[5])
{
    const uint positionInvMass = femCloth.mPosition_InvMass;
    const uint vertIndices = femCloth.mTriangleVertexIndices;

    const uint4 triIdx = pxgArenaLdUint4(vertIndices + triangleIdx * 16u);
    const float4 af = pxgArenaLdFloat4(positionInvMass + triIdx.x * 16u);
    const float4 bf = pxgArenaLdFloat4(positionInvMass + triIdx.y * 16u);
    const float4 cf = pxgArenaLdFloat4(positionInvMass + triIdx.z * 16u);

    const PxgVec3 a = pxgVec3(af.x, af.y, af.z);
    const PxgVec3 b = pxgVec3(bf.x, bf.y, bf.z);
    const PxgVec3 c = pxgVec3(cf.x, cf.y, cf.z);

    const PxgVec3 sphereCenter = sphereTransformCache.transform.p;

    return pxgFcpTriSphereCollideWgsl(a, b, c, sphereCenter, radius, cDistance, sweptFaces, outPoint, outNormalPen,
        outBarycentric);
}

groupshared uint pxgDefNumPairsS;

bool pxgFemWriteContactCoreWgsl(PxgFEMContactWriterWgsl w, uint index, float4 contact, float4 normalPen,
    uint rigidIdLo, uint rigidIdHi)
{
    if (index >= w.maxNumContacts)
        return false;

    pxgArenaSetU(w.contactByX + index * 8u, rigidIdLo);
    pxgArenaSetU(w.contactByX + index * 8u + 4u, rigidIdHi);
    pxgArenaSetU(w.tempContactByX + index * 4u, rigidIdLo);
    pxgArenaSetU(w.contactIndexSortedByX + index * 4u, index);

    pxgArenaStFloat4(w.outPoint + index * 16u, contact);
    pxgArenaStFloat4(w.outNormalPen + index * 16u, normalPen);

    return true;
}

bool pxgFemWriteRigidVsDeformableContactWgsl(PxgFEMContactWriterWgsl w, uint index, float4 contact,
    float4 normalPen, float4 barycentric, uint pairInd0Lo, uint pairInd0Hi, uint pairInd1,
    uint rigidMaterialIndex, uint rigidIdLo, uint rigidIdHi)
{
    const bool result = pxgFemWriteContactCoreWgsl(w, index, contact, normalPen, rigidIdLo, rigidIdHi);
    if (result)
    {
        pxgArenaStFloat4(w.outBarycentric + index * 16u, barycentric);
        pxgArenaSetU(w.outContactInfo + index * 16u, pairInd0Lo);
        pxgArenaSetU(w.outContactInfo + index * 16u + 4u, pairInd0Hi);
        pxgArenaSetU(w.outContactInfo + index * 16u + 8u, pairInd1);
        pxgArenaSetU(w.outContactInfo + index * 16u + 12u,
            (pxgArenaU(w.outContactInfo + index * 16u + 12u) & 0x80000000u) |
            (rigidMaterialIndex & 0x7fffffffu));
        pxgArenaSetU(w.outContactInfo + index * 16u + 12u,
            pxgArenaU(w.outContactInfo + index * 16u + 12u) & ~0x80000000u);
    }
    return result;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_SphereContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint femClothes,
    uint shapeToRigidRemapTable,
    uint stackPtr,
    uint midphasePairsNum,
    uint filterPairs,
    uint nbFilterPairs,
    uint stackSizeBytes,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint sweptFaces,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint stackSize = stackSizeBytes / 16u;
    const uint midPhasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = min(midPhasePairsFound, stackSize);

    if (groupThreadId.x == 0u)
        pxgDefNumPairsS = numPairs;
    GroupMemoryBarrierWithGroupSync();

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    float4 contacts[5];
    float4 normalPens[5];
    float4 tBarycentric[5];

    for (uint base = groupId.x * blockDimX; base < pxgDefNumPairsS; base += gridDimX * blockDimX)
    {
        const uint i = base + groupThreadId.x;
        uint numContacts = 0u;
        PxgNodeIndexWgsl rigidId;
        rigidId.lo = 0u;
        rigidId.hi = 0u;
        uint femClothId = 0xffffffffu;
        uint triangleId = 0xffffffffu;
        uint cmIdx = 0u;

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);
            cmIdx = curPair.x;
            triangleId = curPair.y;

            PxgShapeWgsl clothShape;
            PxgShapeWgsl rigidShape;
            uint clothCacheRef;
            uint rigidCacheRef;
            pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
                clothShape, clothCacheRef, rigidShape, rigidCacheRef);

            const uint rigidType = rigidShape.type;

            rigidId = PxgNodeIndexWgsl(pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u),
                pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u + 4u));
            femClothId = clothShape.particleOrSoftbodyId;
            rigidMaterialIndex = rigidShape.materialIndex;

            const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femClothes + femClothId * 400u);
            const uint vertIndices = femCloth.mTriangleVertexIndices;

            const uint4 triIdx = pxgArenaLdUint4(vertIndices + triangleId * 16u);

            const uint clothMask0 = pxgCvxEncodeClothIndexWgsl(femClothId, triIdx.x);
            const uint clothMask1 = pxgCvxEncodeClothIndexWgsl(femClothId, triIdx.y);
            const uint clothMask2 = pxgCvxEncodeClothIndexWgsl(femClothId, triIdx.z);

            const bool skipTriangle = pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidId.lo,
                                           rigidId.hi, clothMask0) &&
                pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidId.lo, rigidId.hi, clothMask1) &&
                pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidId.lo, rigidId.hi, clothMask2);

            if (!skipTriangle)
            {
                const PxsCachedTransformWgsl rigidTransformCache =
                    pxgArenaLdCachedTransformWgsl(transformCache + rigidCacheRef * 32u);
                const float cDistance = pxgArenaF(contactDistance + clothCacheRef * 4u) +
                    pxgArenaF(contactDistance + rigidCacheRef * 4u);

                if (rigidType == PXG_GEOMETRY_SPHERE)
                {
                    const PxsCachedTransformWgsl clothTransformCache =
                        pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);

                    const PxgMeshScale rigidScale = rigidShape.scale;

                    numContacts = pxgFcpSphereCollisionWgsl(rigidTransformCache, clothTransformCache,
                        rigidScale.scale.y, cDistance, femCloth, triangleId, sweptFaces!=0u, contacts, normalPens, tBarycentric);
                }
            }
        }

        const uint inclusiveSum = pxgWarpScanAddWgsl(numContacts);

        const uint totalCount = pxgShfl(inclusiveSum, 31u);

        uint startIndex = 0xffffffffu;
        if (threadIndexInWarp == 0u && totalCount > 0u)
            startIndex = pxgScratchAtomicAddU(0u, totalCount);

        startIndex = pxgShfl(startIndex, 0u);

        if (numContacts > 0u)
        {
            const uint pairInd0Lo = rigidId.lo;
            const uint pairInd0Hi = rigidId.hi;
            const uint pairInd1 = pxgCvxEncodeClothIndexWgsl(femClothId, triangleId);

            const float rest = pxgArenaF(restDistance + cmIdx * 4u);
            for (uint k = 0u; k < numContacts; ++k)
            {
                const uint index = startIndex + (inclusiveSum - numContacts) + k;
                float4 cont = contacts[k];
                cont.w = rest;
                pxgFemWriteRigidVsDeformableContactWgsl(writer, index, cont, normalPens[k],
                    tBarycentric[k], pairInd0Lo, pairInd0Hi, pairInd1, rigidMaterialIndex,
                    rigidId.lo, rigidId.hi);
            }
        }
    }

    if (globalThreadIdx == 0u)
        pxgScratchAtomicMaxU(1u, midPhasePairsFound * 16u);
}
#endif

#if PXG_WGSL
uint pxgCvxSphereSpherePointWgsl(PxgVec3 p0, PxgVec3 p1, float r0, float r1, float contactDist,
    out float4 outNormalPen)
{
    const PxgVec3 _delta = p0 - p1;
    const float distanceSq = pxgDot(_delta, _delta);
    const float radiusSum = r0 + r1;
    const float inflatedSum = radiusSum + contactDist;

    if ((inflatedSum * inflatedSum) > distanceSq)
    {
        const float eps = 1e-4f;
        const float dist = sqrt(distanceSq);
        const PxgVec3 normal = (eps >= dist) ? pxgVec3(1.0f, 0.0f, 0.0f) : (_delta * (1.0f / dist));
        const float pen = dist - radiusSum;

        outNormalPen = float4(normal.x, normal.y, normal.z, pen);

        return 1u;
    }

    outNormalPen = float4(0.0f, 0.0f, 0.0f, 0.0f);
    return 0u;
}

PxgVec3 pxgFcpClosestPtPointSegmentWgsl(PxgVec3 p0, PxgVec3 dir, float len, PxgVec3 point)
{
    float diff = pxgDot(point - p0, dir);
    diff = clamp(diff, 0.f, len);
    return p0 + dir * diff;
}

uint pxgFcpVertCapsuleCollideWgsl(PxgVec3 a, PxsCachedTransformWgsl capsuleTransformCache,
    PxsCachedTransformWgsl clothTransformCache, PxgShapeWgsl capsuleShape, PxgShapeWgsl clothShape,
    float cDistance, out float4 outPoint, out float4 outNormalPen)
{
    const float halfHeight = capsuleShape.scale.scale.x;
    const float capsuleRadius = capsuleShape.scale.scale.y;

    const PxgVec3 dir = pxgQuatGetBasisVector0(capsuleTransformCache.transform.q);
    const PxgVec3 tmp = dir * halfHeight;
    const PxgVec3 p = capsuleTransformCache.transform.p + tmp;
    const PxgVec3 q = capsuleTransformCache.transform.p - tmp;

    const float inflatedRadius = capsuleRadius + cDistance;

    const float len = halfHeight * 2.f;
    const PxgVec3 closest0 = pxgFcpClosestPtPointSegmentWgsl(q, dir, len, a);

    PxgVec3 nor0 = a - closest0;
    const float dist0 = pxgNormalize(nor0);

    if (dist0 < inflatedRadius)
    {
        outPoint = float4(a.x, a.y, a.z, 0.f);
        outNormalPen = float4(nor0.x, nor0.y, nor0.z, dist0 - capsuleRadius);
        return 1u;
    }

    outPoint = float4(0.f, 0.f, 0.f, 0.f);
    outNormalPen = float4(0.f, 0.f, 0.f, 0.f);
    return 0u;
}

void cloth_SphereVertexContactGenLaunch_WarpBodyWgsl(uint numWorkItems, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint femClothes, uint shapeToRigidRemapTable, uint filterPairs, uint nbFilterPairs, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint blockDimY, uint gridDimX)
{
    const uint cmIdx = groupId.x >> 5u;
    const uint shardIdx = groupId.x & 31u;

    uint rigidMaterialIndex = 0xffffffffu;
    if (cmIdx < numWorkItems)
    {
        PxgShapeWgsl clothShape;
        PxgShapeWgsl rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const uint rigidType = rigidShape.type;

        const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u);
        const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u + 4u);

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femClothes + femClothId * 400u);

        const uint verts = femCloth.mPosition_InvMass;

        const uint numVerts = femCloth.mNbVerts;

        const PxsCachedTransformWgsl rigidTransformCache =
            pxgArenaLdCachedTransformWgsl(transformCache + rigidCacheRef * 32u);

        const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
            pxgArenaF(contactDistance + rigidCacheRef * 4u);
        rigidMaterialIndex = rigidShape.materialIndex;

        float4 contact = float4(0.f, 0.f, 0.f, 0.f);
        float4 normalPen = float4(0.f, 0.f, 0.f, 0.f);
        uint pairInd0Lo = 0u;
        uint pairInd0Hi = 0u;
        uint pairInd1 = 0u;

        const uint numRequiredThreads = (numVerts + 31u) & (~31u);

        const uint threadIndexInBlock = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE;

        const uint threadIndexInWarp = groupThreadId.x;

        const uint blockSpan = blockDimX * blockDimY;
        for (uint i = threadIndexInBlock + shardIdx * blockSpan; i < numRequiredThreads; i += blockSpan * 32u)
        {
            uint numContacts = 0u;

            if (i < numVerts)
            {
                const uint clothMask = pxgCvxEncodeClothIndexWgsl(femClothId, i);

                const bool skipVertex = pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo,
                    rigidIdHi, clothMask);

                if (!skipVertex)
                {
                    contact = pxgArenaLdFloat4(verts + i * 16u);
                    const PxgVec3 p = pxgVec3(contact.x, contact.y, contact.z);

                    if (rigidType == PXG_GEOMETRY_SPHERE)
                    {
                        const PxgMeshScale scale = rigidShape.scale;
                        const float radius = scale.scale.y;

                        numContacts = pxgCvxSphereSpherePointWgsl(p, rigidTransformCache.transform.p, 0.f,
                            radius, contactDist, normalPen);
                    }
                    else
                    {
                        const PxsCachedTransformWgsl trimeshTransformCache =
                            pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);

                        numContacts = pxgFcpVertCapsuleCollideWgsl(p, rigidTransformCache,
                            trimeshTransformCache, rigidShape, clothShape, contactDist, contact,
                            normalPen);
                    }
                }

                if (numContacts > 0u)
                {
                    pairInd0Lo = rigidIdLo;
                    pairInd0Hi = rigidIdHi;
                    pairInd1 = pxgCvxEncodeClothIndexWgsl(femClothId, i);
                    contact.w = pxgArenaF(restDistance + cmIdx * 4u);
                }
            }

            const uint mask = pxgBallot(numContacts != 0u);

            const uint totalCount = countbits(mask);

            const uint threadOffset = pxgWarpScanExclusiveMask(mask, threadIndexInWarp);

            uint startIndex = 0xffffffffu;
            if (threadIndexInWarp == 0u && totalCount > 0u)
                startIndex = pxgScratchAtomicAddU(0u, totalCount);

            startIndex = pxgShfl(startIndex, 0u);

            if (numContacts > 0u)
            {
                const uint index = startIndex + threadOffset;
                pxgFemWriteRigidVsDeformableContactWgsl(writer, index, contact, normalPen,
                    float4(0.f, 0.f, 0.f, 1.f), pairInd0Lo, pairInd0Hi, pairInd1,
                    rigidMaterialIndex, rigidIdLo, rigidIdHi);
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_SphereVertexContactGenLaunch(
    uint numWorkItems,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint femClothes,
    uint shapeToRigidRemapTable,
    uint filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint blockDimY,
    uint gridDimX)
{
    const uint effBlockDimY = (blockDimY != 0u && blockDimY <= 2u) ? blockDimY : 2u;
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_SphereVertexContactGenLaunch_WarpBodyWgsl(numWorkItems, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable, filterPairs, nbFilterPairs, writer, uint3(groupThreadId.x, warpY, 0u), groupId, blockDimX, effBlockDimY, gridDimX);
    }
}
#endif

#if PXG_WGSL
uint pxgFcpVertPlaneCollideWgsl(PxgVec3 a, PxgTransform planeTransform, float contactDist,
    out float4 normalPens)
{
    const PxgVec3 pInPlaneSpace = pxgTransformInvPoint(planeTransform, a);

    const PxgVec3 normal = pxgQuatGetBasisVector0(planeTransform.q);

    if (contactDist >= pInPlaneSpace.x)
    {
        normalPens = float4(normal.x, normal.y, normal.z, pInPlaneSpace.x);
        return 1u;
    }

    normalPens = float4(0.f, 0.f, 0.f, 0.f);
    return 0u;
}

void cloth_planeVertContactGenLaunch_WarpBodyWgsl(uint numWorkItems, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint femClothes, uint shapeToRigidRemapTable, uint filterPairs, uint nbFilterPairs, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint blockDimY, uint gridDimX)
{
    const uint cmIdx = groupId.x >> 5u;
    const uint shardIdx = groupId.x & 31u;

    uint rigidMaterialIndex = 0xffffffffu;
    if (cmIdx < numWorkItems)
    {
        PxgShapeWgsl clothShape;
        PxgShapeWgsl rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u);
        const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u + 4u);

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femClothes + femClothId * 400u);

        const uint verts = femCloth.mPosition_InvMass;

        const uint numVerts = femCloth.mNbVerts;

        const PxsCachedTransformWgsl rigidTransformCache =
            pxgArenaLdCachedTransformWgsl(transformCache + rigidCacheRef * 32u);

        const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
            pxgArenaF(contactDistance + rigidCacheRef * 4u);
        rigidMaterialIndex = rigidShape.materialIndex;

        float4 contact = float4(0.f, 0.f, 0.f, 0.f);
        float4 normalPen = float4(0.f, 0.f, 0.f, 0.f);
        uint pairInd0Lo = 0u;
        uint pairInd0Hi = 0u;
        uint pairInd1 = 0u;

        const uint numRequiredThreads = (numVerts + 31u) & (~31u);

        const uint threadIndexInBlock = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE;

        const uint threadIndexInWarp = groupThreadId.x;

        const uint blockSpan = blockDimX * blockDimY;
        for (uint i = threadIndexInBlock + shardIdx * blockSpan; i < numRequiredThreads; i += blockSpan * 32u)
        {
            uint numContacts = 0u;

            if (i < numVerts)
            {
                const float4 p = pxgArenaLdFloat4(verts + i * 16u);
                const PxgVec3 clothP = pxgVec3(p.x, p.y, p.z);

                numContacts = pxgFcpVertPlaneCollideWgsl(clothP, rigidTransformCache.transform,
                    contactDist, normalPen);

                if (numContacts > 0u)
                {
                    const uint clothMask = pxgCvxEncodeClothIndexWgsl(femClothId, i);

                    numContacts = pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo,
                                     rigidIdHi, clothMask)
                        ? 0u
                        : numContacts;

                    pairInd0Lo = rigidIdLo;
                    pairInd0Hi = rigidIdHi;
                    pairInd1 = pxgCvxEncodeClothIndexWgsl(femClothId, i);

                    const PxgVec3 rigidP = clothP -
                        pxgVec3(normalPen.x, normalPen.y, normalPen.z) * normalPen.w;
                    contact = float4(rigidP.x, rigidP.y, rigidP.z, pxgArenaF(restDistance + cmIdx * 4u));
                }
            }

            const uint mask = pxgBallot(numContacts != 0u);

            const uint totalCount = countbits(mask);

            const uint threadOffset = pxgWarpScanExclusiveMask(mask, threadIndexInWarp);

            uint startIndex = 0xffffffffu;
            if (threadIndexInWarp == 0u && totalCount > 0u)
                startIndex = pxgScratchAtomicAddU(0u, totalCount);

            startIndex = pxgShfl(startIndex, 0u);

            if (numContacts > 0u)
            {
                const uint index = startIndex + threadOffset;
                pxgFemWriteRigidVsDeformableContactWgsl(writer, index, contact, normalPen,
                    float4(0.f, 0.f, 0.f, 1.f), pairInd0Lo, pairInd0Hi, pairInd1,
                    rigidMaterialIndex, rigidIdLo, rigidIdHi);
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_planeVertContactGenLaunch(
    uint numWorkItems,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint femClothes,
    uint shapeToRigidRemapTable,
    uint filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint blockDimY,
    uint gridDimX)
{
    const uint effBlockDimY = (blockDimY != 0u && blockDimY <= 2u) ? blockDimY : 2u;
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_planeVertContactGenLaunch_WarpBodyWgsl(numWorkItems, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable, filterPairs, nbFilterPairs, writer, uint3(groupThreadId.x, warpY, 0u), groupId, blockDimX, effBlockDimY, gridDimX);
    }
}
#endif

#if PXG_WGSL
void cloth_boxVertexContactGenLaunch_WarpBodyWgsl(uint numWorkItems, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint femClothes, uint shapeToRigidRemapTable, uint filterPairs, uint nbFilterPairs, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint blockDimY, uint gridDimX)
{
    const uint cmIdx = groupId.x;

    uint rigidMaterialIndex = 0xffffffffu;
    if (cmIdx < numWorkItems)
    {
        PxgShapeWgsl clothShape;
        PxgShapeWgsl rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const PxgVec3 boxHalfExtents = rigidShape.scale.scale;

        const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u);
        const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u + 4u);

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femClothes + femClothId * 400u);

        const uint verts = femCloth.mPosition_InvMass;

        const uint numVerts = femCloth.mNbVerts;

        const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
            pxgArenaF(contactDistance + rigidCacheRef * 4u);
        rigidMaterialIndex = rigidShape.materialIndex;

        float4 contact = float4(0.f, 0.f, 0.f, 0.f);
        float4 normalPen = float4(0.f, 0.f, 0.f, 0.f);
        uint pairInd0Lo = 0u;
        uint pairInd0Hi = 0u;
        uint pairInd1 = 0u;

        const uint numRequiredThreads = (numVerts + 31u) & (~31u);

        const uint threadIndexInBlock = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE;

        const uint threadIndexInWarp = groupThreadId.x;

        const float sphereRadius = 0.f;

        for (uint i = threadIndexInBlock; i < numRequiredThreads; i += blockDimX * blockDimY)
        {
            uint numContacts = 0u;

            if (i < numVerts)
            {
                const uint clothMask = pxgCvxEncodeClothIndexWgsl(femClothId, i);

                const bool skipVertex = pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo,
                    rigidIdHi, clothMask);

                if (!skipVertex)
                {
                    const float4 p = pxgArenaLdFloat4(verts + i * 16u);
                    const PxgVec3 clothP = pxgVec3(p.x, p.y, p.z);

                    const PxsCachedTransformWgsl rigidTransformCache =
                        pxgArenaLdCachedTransformWgsl(transformCache + rigidCacheRef * 32u);

                    numContacts = pxgCvxSphereBoxPoint(clothP, rigidTransformCache.transform,
                        sphereRadius, boxHalfExtents, contactDist, normalPen);

                    if (numContacts != 0u)
                    {
                        pairInd0Lo = rigidIdLo;
                        pairInd0Hi = rigidIdHi;
                        pairInd1 = pxgCvxEncodeClothIndexWgsl(femClothId, i);

                        const PxgVec3 rigidP = clothP -
                            pxgVec3(normalPen.x, normalPen.y, normalPen.z) * normalPen.w;
                        contact = float4(rigidP.x, rigidP.y, rigidP.z, pxgArenaF(restDistance + cmIdx * 4u));
                    }
                }
            }

            const uint mask = pxgBallot(numContacts != 0u);

            const uint totalCount = countbits(mask);

            const uint threadOffset = pxgWarpScanExclusiveMask(mask, threadIndexInWarp);

            uint startIndex = 0xffffffffu;
            if (threadIndexInWarp == 0u && totalCount > 0u)
                startIndex = pxgAtomicAddU32Wgsl(writer.totalContactCount, totalCount);

            startIndex = pxgShfl(startIndex, 0u);

            if (numContacts > 0u)
            {
                const uint index = startIndex + threadOffset;
                pxgFemWriteRigidVsDeformableContactWgsl(writer, index, contact, normalPen,
                    float4(0.f, 0.f, 0.f, 1.f), pairInd0Lo, pairInd0Hi, pairInd1,
                    rigidMaterialIndex, rigidIdLo, rigidIdHi);
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_boxVertexContactGenLaunch(
    uint numWorkItems,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint femClothes,
    uint shapeToRigidRemapTable,
    uint filterPairs,
    uint nbFilterPairs,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint blockDimY,
    uint gridDimX)
{
    const uint effBlockDimY = (blockDimY != 0u && blockDimY <= 16u) ? blockDimY : 16u;
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_boxVertexContactGenLaunch_WarpBodyWgsl(numWorkItems, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable, filterPairs, nbFilterPairs, writer, uint3(groupThreadId.x, warpY, 0u), groupId, blockDimX, effBlockDimY, gridDimX);
    }
}
#endif

#if PXG_WGSL
PxgFcpOutputIndex pxgFcpOutputIndexCreateWgsl(uint mask, uint totalContactCount)
{
    PxgFcpOutputIndex indexer;
    indexer.mask = mask;
    indexer.startIndex = 0xffffffffu;

    const uint numContactsGenerated = countbits(mask);
    const uint lane = pxgLaneIndex();

    if (lane == 0u && numContactsGenerated > 0u)
        indexer.startIndex = pxgAtomicAddU32Wgsl(totalContactCount, numContactsGenerated);

    indexer.startIndex = pxgShfl(indexer.startIndex, 0u);
    return indexer;
}

uint pxgFcpOutputIndexGetIndexWgsl(PxgFcpOutputIndex indexer)
{
    const uint offset = pxgWarpScanExclusiveMask(indexer.mask, pxgLaneIndex());
    return indexer.startIndex + offset;
}

bool pxgFemWriteRigidVsDeformableContact32Wgsl(PxgFEMContactWriterWgsl w, uint index, float4 contact,
    float4 normalPen, float4 barycentric, uint pairInd0Lo, uint pairInd0Hi, uint pairInd1,
    uint rigidMaterialIndex, uint contactSortedByRigid_)
{
    if (index >= w.maxNumContacts)
        return false;

    pxgArenaStFloat4(w.outPoint + index * 16u, contact);
    pxgArenaStFloat4(w.outNormalPen + index * 16u, normalPen);
    pxgArenaStFloat4(w.outBarycentric + index * 16u, barycentric);

    pxgArenaSetU(w.outContactInfo + index * 16u, pairInd0Lo);
    pxgArenaSetU(w.outContactInfo + index * 16u + 4u, pairInd0Hi);
    pxgArenaSetU(w.outContactInfo + index * 16u + 8u, pairInd1);
    pxgArenaSetU(w.outContactInfo + index * 16u + 12u,
        (pxgArenaU(w.outContactInfo + index * 16u + 12u) & 0x80000000u) |
        (rigidMaterialIndex & 0x7fffffffu));
    pxgArenaSetU(w.outContactInfo + index * 16u + 12u,
        pxgArenaU(w.outContactInfo + index * 16u + 12u) & ~0x80000000u);

    pxgArenaSetU(w.contactSortedByX + index * 4u, contactSortedByRigid_);
    pxgArenaSetU(w.contactIndexSortedByX + index * 4u, index);

    return true;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_heightfieldVertexContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint clothes,
    uint shapeToRigidRemapTable,
    uint stackPtr,
    uint midphasePairsNum,
    PxgFEMContactWriterWgsl writer,
    uint stackSizeBytes,
    uint stackSizeNeededOnDevice,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    if (groupThreadId.x == 0u)
        pxgDefNumPairsS = numPairs;
    GroupMemoryBarrierWithGroupSync();

    for (uint base = groupId.x * blockDimX; base < pxgDefNumPairsS; base += gridDimX * blockDimX)
    {
        const uint i = base + groupThreadId.x;
        bool hasContacts = false;
        uint pairInd0Lo = 0u;
        uint pairInd0Hi = 0u;
        uint pairInd1 = 0u;
        PxgVec3 n = pxgVec3(0.f, 0.f, 0.f);
        float pen = 0.f;
        float4 contact = float4(0.f, 0.f, 0.f, 0.f);

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

            const uint cmIdx = curPair.x;
            const uint clothVertIndex = curPair.y;
            const uint hfTriangleIdx = curPair.z;

            const PxgContactManagerInputWgsl npWorkItem =
                pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

            PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
            PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

            PxgShapeWgsl heightfieldShape;
            PxgShapeWgsl clothShape;

            uint heightfieldTransformCacheRef;
            uint clothTransformCacheRef;

            if (shape0.particleOrSoftbodyId != 0xffffffffu)
            {
                clothShape = shape0;
                heightfieldShape = shape1;

                clothTransformCacheRef = npWorkItem.transformCacheRef0;
                heightfieldTransformCacheRef = npWorkItem.transformCacheRef1;
            }
            else
            {
                clothShape = shape1;
                heightfieldShape = shape0;

                clothTransformCacheRef = npWorkItem.transformCacheRef1;
                heightfieldTransformCacheRef = npWorkItem.transformCacheRef0;
            }
            rigidMaterialIndex = heightfieldShape.materialIndex;

            const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + heightfieldTransformCacheRef * 8u);
            const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + heightfieldTransformCacheRef * 8u + 4u);

            const PxsCachedTransformWgsl heightfieldTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + heightfieldTransformCacheRef * 32u);
            const PxsCachedTransformWgsl clothTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + clothTransformCacheRef * 32u);

            const PxgTransform hfTranform = heightfieldTransformCache.transform;

            const uint heightfieldData = heightfieldShape.hullOrMeshPtrLo;
            const uint nbRows = pxgArenaU(heightfieldData + 0u);
            const uint nbCols = pxgArenaU(heightfieldData + 4u);
            const uint samples = heightfieldData + 8u;

            PxgVec3 a, b, c;
            uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
            pxgCvxGetTriangleVertsWgsl(a, b, c, false, unusedAdj, hfTriangleIdx, heightfieldShape.scale,
                nbRows, nbCols, samples);

            const uint clothId = clothShape.particleOrSoftbodyId;
            const uint clothPositions = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u).mPosition_InvMass;

            const float4 p0_ = pxgArenaLdFloat4(clothPositions + clothVertIndex * 16u);
            const float4 p1_ = pxgArenaLdFloat4(clothPositions + clothVertIndex * 16u);

            const PxgVec3 p0 = pxgVec3(p0_.x, p0_.y, p0_.z);
            const PxgVec3 p1 = pxgVec3(p1_.x, p1_.y, p1_.z);

            const PxgTransform clothToHfTransform = pxgDefTransformGetInverse(hfTranform);
            const PxgTransform clothToHf = pxgFcpTransformMultiply(clothToHfTransform,
                clothTransformCache.transform);

            const PxgVec3 localP0 = pxgTransformPoint(clothToHf, p0);

            const PxgVec3 ab = b - a;
            const PxgVec3 ac = c - a;

            const PxgVec3 normal = pxgCross(ab, ac);

            const PxgVec3 localClosestPt = pxgDefClosestPtPointTriangle2(localP0, a, b, c, ab, ac);

            const PxgVec3 closestPt = pxgTransformPoint(hfTranform, localClosestPt);

            const PxgVec3 v = p0 - closestPt;
            const float sqDist = pxgDot(v, v);

            pen = sqrt(sqDist);
            n = v / pen;

            const PxgVec3 ap1 = p1 - closestPt;
            pen = pxgDot(ap1, n);

            const float cDistance = pxgArenaF(contactDistance + heightfieldTransformCacheRef * 4u) +
                pxgArenaF(contactDistance + clothTransformCacheRef * 4u);

            if ((pen <= cDistance) && pxgDot(normal, n) > 0.f)
            {
                pairInd0Lo = rigidIdLo;
                pairInd0Hi = rigidIdHi;
                pairInd1 = pxgCvxEncodeClothIndexWgsl(clothId, clothVertIndex);

                contact = float4(closestPt.x, closestPt.y, closestPt.z,
                    pxgArenaF(restDistance + cmIdx * 4u));
                hasContacts = true;
            }
        }

        const PxgFcpOutputIndex indexer = pxgFcpOutputIndexCreateWgsl(pxgBallot(hasContacts),
            writer.totalContactCount);
        if (hasContacts)
        {
            const uint index = pxgFcpOutputIndexGetIndexWgsl(indexer);
            pxgFemWriteRigidVsDeformableContact32Wgsl(writer, index, contact,
                float4(n.x, n.y, n.z, pen), float4(0.f, 0.f, 0.f, 1.f),
                pairInd0Lo, pairInd0Hi, pairInd1, rigidMaterialIndex, pairInd0Lo);
        }
    }

    if (globalThreadIdx == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}
#endif

#if PXG_WGSL

bool pxgFcpStaticTriangleVsClothCollisionWgsl(PxgVec3 localA0, PxgVec3 localB0, PxgVec3 localC0,
    uint cloth, uint4 clothVertInd, uint clothTriangleIdx, PxgTransform clothTransform,
    float cDistance, inout PxgFcpFemContact contact)
{
    const uint clothPositions = pxgArenaLdFEMClothWgsl(cloth).mPosition_InvMass;
    const float4 a1f = pxgArenaLdFloat4(clothPositions + clothVertInd.x * 16u);
    const float4 b1f = pxgArenaLdFloat4(clothPositions + clothVertInd.y * 16u);
    const float4 c1f = pxgArenaLdFloat4(clothPositions + clothVertInd.z * 16u);
    const PxgVec3 a1 = pxgVec3(a1f.x, a1f.y, a1f.z);
    const PxgVec3 b1 = pxgVec3(b1f.x, b1f.y, b1f.z);
    const PxgVec3 c1 = pxgVec3(c1f.x, c1f.y, c1f.z);

    PxgVec3 convexPoly[8];
    convexPoly[0] = a1;
    convexPoly[1] = b1;
    convexPoly[2] = c1;
    for (uint k = 3u; k < 8u; ++k)
        convexPoly[k] = pxgVec3(0.f, 0.f, 0.f);

    const PxgVec3 fixNormal = pxgNormalized(pxgCross(localB0 - localA0, localC0 - localA0));
    const PxgCvxPlane staticTrianglePlane = pxgCvxPlaneFromPointNormal(localA0, fixNormal);

    const int numPolyCorners = pxgFcpTrimTriangleByTriangle(convexPoly, 3, localA0, localB0,
        localC0, cDistance, cDistance);

    float sep;
    const PxgVec3 deepestPoint = pxgFcpGetDeepestPointSimplified(convexPoly, numPolyCorners,
        staticTrianglePlane, 0.01f * cDistance, sep);

    const bool hasContact = sep < cDistance;

    if (hasContact)
    {
        float4 barycentric;
        pxgFcpComputeBarycentric(a1, b1, c1, deepestPoint, barycentric);
        contact.barycentric = barycentric;
        contact.position = pxgTransformPoint(clothTransform, deepestPoint);
        contact.normal = pxgQuatRotate(clothTransform.q, fixNormal);
        contact.separation = sep;
    }
    return hasContact;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_heightfieldContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint clothes,
    uint shapeToRigidRemapTable,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeBytes,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    if (groupThreadId.x == 0u)
        pxgDefNumPairsS = numPairs;
    GroupMemoryBarrierWithGroupSync();

    PxgFcpFemContact c;

    for (uint base = groupId.x * blockDimX; base < pxgDefNumPairsS; base += gridDimX * blockDimX)
    {
        const uint i = base + groupThreadId.x;
        bool hasContact = false;
        uint cmIdx = 0u;
        uint clothId = 0u;
        uint clothTriangleIdx = 0u;
        uint ref = 0u;

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

            cmIdx = curPair.x;
            clothTriangleIdx = curPair.y;
            const uint hfTriangleIdx = curPair.z;

            const PxgContactManagerInputWgsl npWorkItem =
                pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);
            PxgShapeWgsl clothShape = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
            PxgShapeWgsl heightfieldShape = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

            rigidMaterialIndex = heightfieldShape.materialIndex;

            ref = npWorkItem.transformCacheRef1;
            const PxsCachedTransformWgsl heightfieldTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + ref * 32u);
            const PxsCachedTransformWgsl clothTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + npWorkItem.transformCacheRef0 * 32u);

            const PxgTransform hfTranform = heightfieldTransformCache.transform;
            const PxgTransform clothTranform = clothTransformCache.transform;

            const float cDistance = pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
                pxgArenaF(contactDistance + ref * 4u);

            const uint heightfieldData = heightfieldShape.hullOrMeshPtrLo;
            const uint nbRows = pxgArenaU(heightfieldData + 0u);
            const uint nbCols = pxgArenaU(heightfieldData + 4u);
            const uint samples = heightfieldData + 8u;

            PxgVec3 a0, b0, c0;
            uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
            pxgCvxGetTriangleVertsWgsl(a0, b0, c0, false, unusedAdj, hfTriangleIdx, heightfieldShape.scale,
                nbRows, nbCols, samples);

            const PxgTransform hfToClothTransform = pxgFcpTransformMultiply(
                pxgDefTransformGetInverse(clothTranform), hfTranform);
            const PxgVec3 localA0 = pxgTransformPoint(hfToClothTransform, a0);
            const PxgVec3 localB0 = pxgTransformPoint(hfToClothTransform, b0);
            const PxgVec3 localC0 = pxgTransformPoint(hfToClothTransform, c0);

            clothId = clothShape.particleOrSoftbodyId;

            const uint cloth = clothes + clothId * 400u;
            const uint clothVertices = pxgArenaLdFEMClothWgsl(cloth).mTriangleVertexIndices;
            const uint4 clothVertInd = pxgArenaLdUint4(clothVertices + clothTriangleIdx * 16u);

            hasContact = pxgFcpStaticTriangleVsClothCollisionWgsl(localA0, localB0, localC0, cloth,
                clothVertInd, clothTriangleIdx, clothTransformCache.transform, cDistance, c);
        }

        const uint index = pxgDefGlobalScanExclusiveSingleWarpWgsl(hasContact ? 1u : 0u,
            writer.totalContactCount);

        if (hasContact)
        {
            const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + ref * 8u);
            const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + ref * 8u + 4u);
            pxgFemWriteRigidVsDeformableContact32Wgsl(writer, index,
                float4(c.position.x, c.position.y, c.position.z, pxgArenaF(restDistance + cmIdx * 4u)),
                float4(c.normal.x, c.normal.y, c.normal.z, c.separation), c.barycentric,
                rigidIdLo, rigidIdHi, pxgCvxEncodeClothIndexWgsl(clothId, clothTriangleIdx),
                rigidMaterialIndex, rigidIdLo);
        }
    }

    if (globalThreadIdx == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_meshContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint clothes,
    uint shapeToRigidRemapTable,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint filterPairs,
    uint nbFilterPairs,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    if (groupThreadId.x == 0u)
        pxgDefNumPairsS = numPairs;
    GroupMemoryBarrierWithGroupSync();

    PxgFcpFemContact c;

    for (uint base = groupId.x * blockDimX; base < pxgDefNumPairsS; base += gridDimX * blockDimX)
    {
        const uint i = base + groupThreadId.x;
        bool hasContact = false;
        uint cmIdx = 0u;
        uint clothId = 0u;
        uint clothTriangleIdx = 0u;
        uint rigidIdLo = 0u;
        uint rigidIdHi = 0u;

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

            cmIdx = curPair.x;
            clothTriangleIdx = curPair.y;
            const uint meshTriangleIdx = curPair.z;

            const PxgContactManagerInputWgsl npWorkItem =
                pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);
            PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
            PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

            const float cDistance = pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
                pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);

            PxgShapeWgsl trimeshShape;
            PxgShapeWgsl clothShape;
            uint clothCacheRef;
            uint trimeshCacheRef;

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
            rigidMaterialIndex = trimeshShape.materialIndex;

            rigidIdLo = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u);
            rigidIdHi = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u + 4u);

            clothId = clothShape.particleOrSoftbodyId;

            const uint cloth = clothes + clothId * 400u;
            const uint clothVertices = pxgArenaLdFEMClothWgsl(cloth).mTriangleVertexIndices;
            const uint4 clothVertInd = pxgArenaLdUint4(clothVertices + clothTriangleIdx * 16u);

            const uint clothMask0 = pxgCvxEncodeClothIndexWgsl(clothId, clothVertInd.x);
            const uint clothMask1 = pxgCvxEncodeClothIndexWgsl(clothId, clothVertInd.y);
            const uint clothMask2 = pxgCvxEncodeClothIndexWgsl(clothId, clothVertInd.z);

            const bool skipTriangle = pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo,
                                           rigidIdHi, clothMask0) &&
                pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask1) &&
                pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask2);

            if (!skipTriangle)
            {
                const PxsCachedTransformWgsl trimeshTransformCache =
                    pxgArenaLdCachedTransformWgsl(transformCache + trimeshCacheRef * 32u);
                const PxsCachedTransformWgsl clothTransformCache =
                    pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);

                const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
                const PxgMeshScale trimeshScale = trimeshShape.scale;

                uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

                uint trimeshVerts;
                uint trimeshVertIndices;
                uint trimeshBv32Nodes;
                pxgReadTriangleMesh2Wgsl(trimeshGeomPtr, trimeshBv32Nodes, trimeshVerts, trimeshVertIndices);

                const uint4 triVertInd = pxgArenaLdUint4(trimeshVertIndices + meshTriangleIdx * 16u);
                const float4 v0f = pxgArenaLdFloat4(trimeshVerts + triVertInd.x * 16u);
                const float4 v1f = pxgArenaLdFloat4(trimeshVerts + triVertInd.y * 16u);
                const float4 v2f = pxgArenaLdFloat4(trimeshVerts + triVertInd.z * 16u);
                const PxgVec3 triV0 = pxgVec3(v0f.x, v0f.y, v0f.z);
                const PxgVec3 triV1 = pxgVec3(v1f.x, v1f.y, v1f.z);
                const PxgVec3 triV2 = pxgVec3(v2f.x, v2f.y, v2f.z);

                const PxgTransform trimeshToClothTransform = pxgFcpTransformMultiply(
                    pxgDefTransformGetInverse(clothTransformCache.transform), trimeshToWorld);
                const PxgVec3 localA0 = pxgTransformPoint(trimeshToClothTransform,
                    pxgVertex2Shape(triV0, trimeshScale.scale, trimeshScale.rotation));
                const PxgVec3 localB0 = pxgTransformPoint(trimeshToClothTransform,
                    pxgVertex2Shape(triV1, trimeshScale.scale, trimeshScale.rotation));
                const PxgVec3 localC0 = pxgTransformPoint(trimeshToClothTransform,
                    pxgVertex2Shape(triV2, trimeshScale.scale, trimeshScale.rotation));

                hasContact = pxgFcpStaticTriangleVsClothCollisionWgsl(localA0, localB0, localC0, cloth,
                    clothVertInd, clothTriangleIdx, clothTransformCache.transform, cDistance, c);
            }
        }

        const uint index = pxgDefGlobalScanExclusiveSingleWarpWgsl(hasContact ? 1u : 0u,
            writer.totalContactCount);

        if (hasContact)
        {
            pxgFemWriteRigidVsDeformableContact32Wgsl(writer, index,
                float4(c.position.x, c.position.y, c.position.z, pxgArenaF(restDistance + cmIdx * 4u)),
                float4(c.normal.x, c.normal.y, c.normal.z, c.separation), c.barycentric,
                rigidIdLo, rigidIdHi, pxgCvxEncodeClothIndexWgsl(clothId, clothTriangleIdx),
                rigidMaterialIndex, rigidIdLo);
        }
    }

    if (globalThreadIdx == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_meshVertexContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint clothes,
    uint shapeToRigidRemapTable,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));
    if (groupThreadId.x == 0u)
        pxgDefNumPairsS = numPairs;
    GroupMemoryBarrierWithGroupSync();

    for (uint base = groupId.x * blockDimX; base < pxgDefNumPairsS; base += gridDimX * blockDimX)
    {
        const uint i = base + groupThreadId.x;
        bool hasContacts = false;
        uint pairInd0Lo = 0u;
        uint pairInd0Hi = 0u;
        uint pairInd1 = 0u;
        PxgVec3 n = pxgVec3(0.f, 0.f, 0.f);
        float pen = 0.f;
        float4 contact = float4(0.f, 0.f, 0.f, 0.f);

        uint rigidMaterialIndex = 0xffffffffu;
        if (i < numPairs)
        {
            const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

            const uint cmIdx = curPair.x;
            const uint clothVertIndex = curPair.y;
            const uint meshTriangleIdx = curPair.z;

            const PxgContactManagerInputWgsl npWorkItem =
                pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

            PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
            PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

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
            rigidMaterialIndex = trimeshShape.materialIndex;

            const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u);
            const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u + 4u);

            const PxsCachedTransformWgsl trimeshTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + trimeshCacheRef * 32u);
            const PxsCachedTransformWgsl clothTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);

            const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
            const PxgMeshScale trimeshScale = trimeshShape.scale;

            uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

            uint trimeshVerts;
            uint trimeshVertIndices;
            uint trimeshBv32Nodes;
            pxgReadTriangleMesh2Wgsl(trimeshGeomPtr, trimeshBv32Nodes, trimeshVerts, trimeshVertIndices);

            const uint4 triVertInd = pxgArenaLdUint4(trimeshVertIndices + meshTriangleIdx * 16u);

            const float4 av = pxgArenaLdFloat4(trimeshVerts + triVertInd.x * 16u);
            const float4 bv = pxgArenaLdFloat4(trimeshVerts + triVertInd.y * 16u);
            const float4 cv = pxgArenaLdFloat4(trimeshVerts + triVertInd.z * 16u);
            const PxgVec3 a = pxgVec3(av.x, av.y, av.z);
            const PxgVec3 b = pxgVec3(bv.x, bv.y, bv.z);
            const PxgVec3 c = pxgVec3(cv.x, cv.y, cv.z);

            const uint clothId = clothShape.particleOrSoftbodyId;
            const uint cloth = clothes + clothId * 400u;
            const uint clothPositions = pxgArenaLdFEMClothWgsl(cloth).mPosition_InvMass;

            const float4 p0_ = pxgArenaLdFloat4(clothPositions + clothVertIndex * 16u);
            const float4 p1_ = pxgArenaLdFloat4(clothPositions + clothVertIndex * 16u);

            const PxgVec3 p0 = pxgVec3(p0_.x, p0_.y, p0_.z);
            const PxgVec3 p1 = pxgVec3(p1_.x, p1_.y, p1_.z);

            const PxgVec3 localP0 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, p0),
                trimeshScale.scale, trimeshScale.rotation);

            const PxgVec3 ab = b - a;
            const PxgVec3 ac = c - a;

            const PxgVec3 normal = pxgCross(ab, ac);

            const PxgVec3 localClosestPt = pxgDefClosestPtPointTriangle2(localP0, a, b, c, ab, ac);

            const PxgVec3 closestPt = pxgTransformPoint(trimeshToWorld,
                pxgVertex2Shape(localClosestPt, trimeshScale.scale, trimeshScale.rotation));

            const PxgVec3 v = p0 - closestPt;
            const float sqDist = pxgDot(v, v);

            pen = sqrt(sqDist);
            n = v / pen;

            const PxgVec3 ap1 = p1 - closestPt;
            pen = pxgDot(ap1, n);

            const float cDistance = pxgArenaF(contactDistance + trimeshCacheRef * 4u) +
                pxgArenaF(contactDistance + clothCacheRef * 4u);

            if ((pen <= cDistance) && pxgDot(normal, n) > 0.f)
            {
                pairInd0Lo = rigidIdLo;
                pairInd0Hi = rigidIdHi;
                pairInd1 = pxgCvxEncodeClothIndexWgsl(clothId, clothVertIndex);

                contact = float4(closestPt.x, closestPt.y, closestPt.z, pxgArenaF(restDistance + cmIdx * 4u));
                hasContacts = true;
            }
        }

        const PxgFcpOutputIndex indexer = pxgFcpOutputIndexCreateWgsl(pxgBallot(hasContacts),
            writer.totalContactCount);
        if (hasContacts)
        {
            const uint index = pxgFcpOutputIndexGetIndexWgsl(indexer);

            pxgFemWriteRigidVsDeformableContact32Wgsl(writer, index, contact,
                float4(n.x, n.y, n.z, pen), float4(0.f, 0.f, 0.f, 1.f),
                pairInd0Lo, pairInd0Hi, pairInd1, rigidMaterialIndex, pairInd0Lo);
        }
    }

    if (globalThreadIdx == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}
#endif

#if PXG_WGSL
void pxgFcpEncodeParticleIndexWgsl(uint particleSystemId, uint particleId, out uint lo, out uint hi)
{
    lo = particleId;
    hi = particleSystemId;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_psContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistances,
    uint gpuShapes,
    uint particleSystems,
    uint clothes,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    for (uint i = globalThreadIdx; i < numPairs; i += gridDimX * blockDimX)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        const uint cmIdx = curPair.x;
        const uint particleIndex = curPair.y;
        const uint triangleIdx = curPair.z;

        PxgShapeWgsl particleShape;
        PxgShapeWgsl clothShape;
        uint particleCacheRef;
        uint clothCacheRef;
        pxgDefLoadShapePairWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
            gpuShapes, particleShape, particleCacheRef, clothShape, clothCacheRef);

        const float cDistance = pxgArenaF(contactDistance + particleCacheRef * 4u) +
            pxgArenaF(contactDistance + clothCacheRef * 4u);
        const float restDistance = pxgArenaF(restDistances + cmIdx * 4u);

        const uint clothId = clothShape.particleOrSoftbodyId;
        const uint cloth = clothes + clothId * 400u;
        const uint clothVertices = pxgArenaLdFEMClothWgsl(cloth).mTriangleVertexIndices;
        const uint meshVerts = pxgArenaLdFEMClothWgsl(cloth).mPosition_InvMass;

        const uint particleSystemId = particleShape.particleOrSoftbodyId;
        const PxgDefParticleSystemWgsl particleSystem =
            pxgArenaLdDefParticleSystemWgsl(particleSystems + particleSystemId * 608u);

        const uint sortedPose = particleSystem.mSortedPositions_InvMass;

        const uint4 triVertIdx = pxgArenaLdUint4(clothVertices + triangleIdx * 16u);

        const float4 a_ = pxgArenaLdFloat4(meshVerts + triVertIdx.x * 16u);
        const float4 b_ = pxgArenaLdFloat4(meshVerts + triVertIdx.y * 16u);
        const float4 c_ = pxgArenaLdFloat4(meshVerts + triVertIdx.z * 16u);

        const PxgVec3 a = pxgVec3(a_.x, a_.y, a_.z);
        const PxgVec3 b = pxgVec3(b_.x, b_.y, b_.z);
        const PxgVec3 c = pxgVec3(c_.x, c_.y, c_.z);

        const float4 p_ = pxgArenaLdFloat4(sortedPose + particleIndex * 16u);
        const PxgVec3 p = pxgVec3(p_.x, p_.y, p_.z);

        const PxgVec3 ab = b - a;
        const PxgVec3 ac = c - a;

        const PxgVec3 closestPt = pxgDefClosestPtPointTriangle2(p, a, b, c, ab, ac);
        const PxgVec3 v = p - closestPt;
        const float sqDist = pxgDot(v, v);

        const float sqContactDistance = cDistance * cDistance;

        if (sqDist <= sqContactDistance)
        {
            const float m = sqrt(sqDist);
            const PxgVec3 n = v * (1.0f / m);
            const float pen = m - restDistance;
            const PxgVec3 contact = p - n * restDistance;

            float4 tBarycentric;
            pxgFcpComputeBarycentric(a, b, c, closestPt, tBarycentric);

            const int index = int(pxgAtomicAddU32Wgsl(writer.totalContactCount, 1u));

            uint pairInd0Lo;
            uint pairInd0Hi;
            pxgFcpEncodeParticleIndexWgsl(particleSystemId, particleIndex, pairInd0Lo, pairInd0Hi);
            const uint pairInd1 = pxgCvxEncodeClothIndexWgsl(clothId, triangleIdx);

            pxgFemWriteContactWgsl(writer, uint(index),
                float4(contact.x, contact.y, contact.z, 0.f),
                float4(-n.x, -n.y, -n.z, pen), tBarycentric, pairInd0Lo, pairInd0Hi, pairInd1);
        }
    }

    if (globalThreadIdx == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}
#endif

#if PXG_WGSL
// ===========================================================================
// Convex-hull SAT / polyclip chain in arena form. `convexPtrA` is the low word
// of the tagged device pointer, i.e. the arena byte offset of the cooked hull.
// ===========================================================================

struct PxgFcpConvexScratchWgsl
{
    uint convexPtrA;
    uint nbEdgesNbHullVerticesNbPolygons;
    PxgVec3 convexScale;
    PxgQuat convexScaleRot;
    PxgVec3 convexCenterOfMass;
    float contactDist;
    float restDist;
    PxgVec3 triangleLocNormal;
    PxgVec3 triLocVerts[3];
    uint triAdjTrisIdx[3];
    PxgVec3 convexPlaneN[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    float convexPlaneD[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    PxgVec3 convexScaledVerts[PXG_CONVEX_MAX_VERTICES_POLYGONS];
};

struct PxgFcpConvexTriangleScratchWgsl
{
    PxgFcpConvexScratchWgsl convex;
    PxgTransform trimeshToConvexTransform;
    PxgTransform convexTransform;
};

groupshared PxgFcpConvexTriangleScratchWgsl pxgFcpScratchWgsl[PXG_FCP_TRIMESH_WARPS_PER_BLOCK];
groupshared float pxgFcpContactsWgsl[PXG_FCP_TRIMESH_WARPS_PER_BLOCK][PXG_FCP_CONTACTS_PER_WARP];

uint pxgCvxGetVerticesWgsl(uint convexPtrA) { return convexPtrA + 48u; }

uint pxgCvxGetPlanesWgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + 16u * pxgCvxGetNbVerts(hullDesc);
}

uint pxgCvxGetPolyDescsWgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + 16u * pxgCvxGetNbVerts(hullDesc) + 16u * pxgCvxGetNbPolygons(hullDesc);
}

uint pxgCvxGetVerticesByEdges16Wgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + 16u * pxgCvxGetNbVerts(hullDesc) + 20u * pxgCvxGetNbPolygons(hullDesc);
}

uint pxgCvxGetFacesByEdges8Wgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + 16u * pxgCvxGetNbVerts(hullDesc) + 20u * pxgCvxGetNbPolygons(hullDesc) +
        4u * pxgCvxGetNbEdges(hullDesc);
}

uint pxgCvxGetVertexData8Wgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + 16u * pxgCvxGetNbVerts(hullDesc) + 20u * pxgCvxGetNbPolygons(hullDesc) +
        4u * pxgCvxGetNbEdges(hullDesc) + 3u * pxgCvxGetNbVerts(hullDesc);
}

bool pxgFcpSatConvexFaceNormalsWgsl(inout PxgFcpConvexTriangleScratchWgsl s, inout uint feature,
    inout PxgVec3 faceNormal, inout float separation)
{
    float _separation = -PXG_MAX_REAL;
    uint _feature = 0u;
    PxgVec3 _faceNormal = faceNormal;

    const uint convexPtrA = s.convex.convexPtrA;
    const uint hullDesc = s.convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbPolygons0 = pxgCvxGetNbPolygons(hullDesc);
    const uint polyDescs = pxgCvxGetPolyDescsWgsl(convexPtrA, hullDesc);
    const uint planes = pxgCvxGetPlanesWgsl(convexPtrA, hullDesc);

    const float contactDist = s.convex.contactDist;
    const PxgVec3 triV0 = s.convex.triLocVerts[0];
    const PxgVec3 triV1 = s.convex.triLocVerts[1];
    const PxgVec3 triV2 = s.convex.triLocVerts[2];

    bool disjoint = false;

    for (uint i = pxgLaneIndex(); i < nbPolygons0; i += PXG_WARP_SIZE)
    {
        const uint polygonData = pxgArenaU(polyDescs + i * 4u);
        const float4 polygonf4 = pxgArenaLdFloat4(planes + i * 16u);
        const PxgVec3 minVertConv = s.convex.convexScaledVerts[pxgCvxGetMinIndex(polygonData)];

        const float planeDist = polygonf4.w;
        const PxgVec3 vertexSpacePlaneNormal = pxgVec3(polygonf4.x, polygonf4.y, polygonf4.z);

        const PxgVec3 convexScale = s.convex.convexScale;
        const PxgQuat convexScaleRot = s.convex.convexScaleRot;

        const PxgVec3 shapeSpacePlaneNormal =
            pxgVertex2ShapeNormalVector(vertexSpacePlaneNormal, convexScale, convexScaleRot);

        const float invMagnitude = 1.0f / pxgMagnitude(shapeSpacePlaneNormal);

        const float min0 = pxgDot(shapeSpacePlaneNormal, minVertConv);
        const float max0 = -planeDist * invMagnitude;

        const float d0 = pxgDot(triV0, shapeSpacePlaneNormal);
        const float d1 = pxgDot(triV1, shapeSpacePlaneNormal);
        const float d2 = pxgDot(triV2, shapeSpacePlaneNormal);

        const float max1 = max(d0, max(d1, d2));
        const float min1 = min(d0, min(d1, d2));

        if ((min1 > max0 + contactDist) || (min0 > max1 + contactDist))
        {
            disjoint = true;
            break;
        }

        s.convex.convexPlaneN[i] = shapeSpacePlaneNormal;
        s.convex.convexPlaneD[i] = -max0;

        const float tempSeparation = min1 - max0;

        if ((i < nbPolygons0) && (_separation < tempSeparation))
        {
            _separation = tempSeparation;
            _feature = i;
            _faceNormal = shapeSpacePlaneNormal;
        }
    }

    if (pxgAny(disjoint))
        return false;

    uint winnerLane;
    _separation = pxgCvxWarpMaxLane(_separation, winnerLane);

    _feature = pxgShfl(_feature, winnerLane);

    if (separation < _separation)
    {
        _faceNormal = pxgCvxShuffleVec3(_faceNormal, winnerLane);

        faceNormal = _faceNormal;
        separation = _separation;
        feature = _feature;
    }

    return true;
}

bool pxgFcpSatTriangleNormalWgsl(PxgFcpConvexTriangleScratchWgsl s, inout uint feature,
    inout PxgVec3 faceNormal, inout float separation)
{
    float _separation = separation;

    const uint nbConvexVertices = pxgCvxGetNbVerts(s.convex.nbEdgesNbHullVerticesNbPolygons);

    const PxgVec3 n0 = s.convex.triangleLocNormal;
    const float triProj = pxgDot(n0, s.convex.triLocVerts[0]);

    float min1 = PXG_MAX_REAL;
    float max1 = -PXG_MAX_REAL;

    for (uint i = pxgLaneIndex(); i < nbConvexVertices; i += PXG_WARP_SIZE)
    {
        const float dist = pxgDot(s.convex.convexScaledVerts[i], n0);
        max1 = max(dist, max1);
        min1 = min(dist, min1);
    }

    min1 = pxgWarpReductionMinWgsl(min1);
    max1 = pxgWarpReductionMaxWgsl(max1);

    const float contactDist = s.convex.contactDist;
    const bool isSeparated = (min1 > triProj + contactDist) || (triProj > max1 + contactDist);

    if (isSeparated)
        return false;

    _separation = min1 - triProj;

    if (separation < _separation)
    {
        faceNormal = -n0;
        separation = _separation;
        feature = PXG_TRI_FEATURE_IDX;
    }

    return true;
}

bool pxgFcpSatEdgeCrossDirection2Wgsl(PxgFcpConvexTriangleScratchWgsl s, inout uint feature,
    inout PxgVec3 faceNormal, inout float separation)
{
    PxgVec3 _faceNormal = faceNormal;
    float _separation = separation;

    const uint convexPtrA = s.convex.convexPtrA;
    const uint hullDesc = s.convex.nbEdgesNbHullVerticesNbPolygons;
    const uint numConvexEdges = pxgCvxGetNbEdges(hullDesc);
    const uint numVertices = pxgCvxGetNbVerts(hullDesc);

    const uint verticesByEdges16 = pxgCvxGetVerticesByEdges16Wgsl(convexPtrA, hullDesc);
    const uint facesByEdges8 = pxgCvxGetFacesByEdges8Wgsl(convexPtrA, hullDesc);

    const PxgVec3 shapeNormal = s.convex.triangleLocNormal;
    const float contactDist = s.convex.contactDist;

    bool isPassed = true;
    for (uint it = 0; it < numConvexEdges * 3u; it += PXG_WARP_SIZE)
    {
        const uint index = it + pxgLaneIndex();

        if (index < numConvexEdges * 3u)
        {
            const uint vStartIndex = index % 3u;

            if (pxgIsActiveEdge(s.convex.triAdjTrisIdx[vStartIndex]))
            {
                const uint vEndIndex = (vStartIndex + 1u) % 3u;

                const uint convexEdgeIdx = index / 3u;

                const uint vIndices = pxgArenaU(verticesByEdges16 + 2u * convexEdgeIdx);
                const uint v0idx1 = pxgU32Low(vIndices);
                const uint v1idx1 = pxgU32High(vIndices);

                const uint fIndices = pxgArenaLdU16(facesByEdges8 + 2u * convexEdgeIdx);

                const uint f10 = pxgU16Low(fIndices);
                const uint f11 = pxgU16High(fIndices);

                if (pxgDot(shapeNormal, s.convex.convexPlaneN[f10]) < 0.0f ||
                    pxgDot(shapeNormal, s.convex.convexPlaneN[f11]) < 0.0f)
                {
                    const PxgVec3 convexEdge =
                        s.convex.convexScaledVerts[v0idx1] - s.convex.convexScaledVerts[v1idx1];

                    const PxgVec3 triEdge = s.convex.triLocVerts[vEndIndex] - s.convex.triLocVerts[vStartIndex];
                    const PxgVec3 v = pxgCross(convexEdge, triEdge);

                    if (pxgMagnitudeSquared(v) > 1e-10f)
                    {
                        const PxgVec3 shapeSpaceV = pxgNormalized(v);

                        float minTri, maxTri;
                        float minConv, maxConv;

                        pxgFcpSupportTriangleWgsl(s, shapeSpaceV, minTri, maxTri);

                        pxgFcpSupportConvexWgsl(s, numVertices, shapeSpaceV, minConv, maxConv);

                        const float tempOverlap0 = minTri - maxConv;
                        const float tempOverlap1 = minConv - maxTri;

                        if (minConv > (maxTri + contactDist) || minTri > (maxConv + contactDist))
                        {
                            isPassed = false;
                        }
                        else
                        {
                            if (_separation < tempOverlap0)
                            {
                                _separation = tempOverlap0;
                                _faceNormal = shapeSpaceV;
                            }

                            if (_separation < tempOverlap1)
                            {
                                _separation = tempOverlap1;
                                _faceNormal = -shapeSpaceV;
                            }
                        }
                    }
                }
            }
        }

        if (pxgAny(!isPassed))
            return false;
    }

    uint winnerLane;
    _separation = pxgCvxWarpMaxLane(_separation, winnerLane);

    if (separation < _separation)
    {
        _faceNormal = pxgCvxShuffleVec3(_faceNormal, winnerLane);

        faceNormal = _faceNormal;
        separation = _separation;
        feature = PXG_EDGE_FEATURE_IDX;
    }

    return true;
}

void pxgFcpSupportConvexWgsl(PxgFcpConvexTriangleScratchWgsl s, uint nbVerts, PxgVec3 dir, out float minVal,
    out float maxVal)
{
    minVal = PXG_MAX_REAL;
    maxVal = -PXG_MAX_REAL;

    for (uint i = 0; i < nbVerts; ++i)
    {
        const float d = pxgDot(s.convex.convexScaledVerts[i], dir);
        minVal = min(d, minVal);
        maxVal = max(d, maxVal);
    }
}

void pxgFcpSupportTriangleWgsl(PxgFcpConvexTriangleScratchWgsl s, PxgVec3 dir, out float minVal, out float maxVal)
{
    minVal = PXG_MAX_REAL;
    maxVal = -PXG_MAX_REAL;

    for (uint i = 0; i < 3u; ++i)
    {
        const float d = pxgDot(s.convex.triLocVerts[i], dir);
        minVal = min(d, minVal);
        maxVal = max(d, maxVal);
    }
}

bool pxgFcpConvexMeshSATWgsl(bool doEdgeEdge, inout PxgFcpConvexTriangleScratchWgsl s, inout uint featureIndex,
    inout float separation, inout PxgVec3 minNormal)
{
    bool passedSAT = pxgFcpSatConvexFaceNormalsWgsl(s, featureIndex, minNormal, separation);

    pxgWaveBarrier();

    if (!passedSAT)
        return false;

    passedSAT = pxgFcpSatTriangleNormalWgsl(s, featureIndex, minNormal, separation);

    if (!passedSAT)
        return false;

    if (doEdgeEdge)
    {
        passedSAT = pxgFcpSatEdgeCrossDirection2Wgsl(s, featureIndex, minNormal, separation);

        if (!passedSAT)
            return false;
    }

    return true;
}

uint pxgFcpSelectPolygonFeatureIndexWgsl(PxgFcpConvexTriangleScratchWgsl s, PxgVec3 minNormal,
    uint featureIndex, inout uint polyIndex2)
{
    uint polyFaceIndex = featureIndex;

    if (featureIndex == PXG_TRI_FEATURE_IDX || featureIndex == PXG_EDGE_FEATURE_IDX)
    {
        const uint convexPtrA = s.convex.convexPtrA;
        const uint hullDesc = s.convex.nbEdgesNbHullVerticesNbPolygons;
        const uint nbPolygons0 = pxgCvxGetNbPolygons(hullDesc);

        float minProj = -PXG_MAX_REAL;
        uint bestConvexFaceIndex = 0u;

        for (uint i = pxgLaneIndex(); i < nbPolygons0; i += PXG_WARP_SIZE)
        {
            const float proj = pxgDot(minNormal, s.convex.convexPlaneN[i]);
            if (minProj < proj)
            {
                minProj = proj;
                bestConvexFaceIndex = i;
            }
        }

        uint winnerLane;
        minProj = pxgCvxWarpMaxLane(minProj, winnerLane);
        polyFaceIndex = pxgShfl(bestConvexFaceIndex, winnerLane);

        const uint nbEdges = pxgCvxGetNbEdges(hullDesc);

        uint closestEdge = 0xffffffffu;
        float maxDpSq = minProj * minProj;
        float maxDpSq2 = -10.0f;

        const uint facesByEdges8 = pxgCvxGetFacesByEdges8Wgsl(convexPtrA, hullDesc);
        for (uint i = pxgLaneIndex(); i < nbEdges; i += PXG_WARP_SIZE)
        {
            const uint index = i * 2u;
            const uint f0 = pxgArenaLdU8(facesByEdges8 + index);
            const uint f1 = pxgArenaLdU8(facesByEdges8 + index + 1u);

            const PxgVec3 edgeN = s.convex.convexPlaneN[f0] + s.convex.convexPlaneN[f1];
            const float enMagSq = pxgDot(edgeN, edgeN);
            const float dp = pxgDot(edgeN, minNormal);
            const float sqDp = dp * dp;

            if ((f0 == polyFaceIndex || f1 == polyFaceIndex) && (sqDp > maxDpSq2))
            {
                maxDpSq2 = sqDp;
                polyIndex2 = f0 == polyFaceIndex ? f1 : f0;
            }

            if (dp > 0.0f && sqDp > (maxDpSq * enMagSq))
            {
                maxDpSq = sqDp / enMagSq;
                closestEdge = i;
            }
        }

        maxDpSq = pxgCvxWarpMaxLane(maxDpSq, winnerLane);
        closestEdge = pxgShfl(closestEdge, winnerLane);

        if (closestEdge != 0xffffffffu)
        {
            const uint index = closestEdge * 2u;
            const uint f0 = pxgArenaLdU8(facesByEdges8 + index);
            const uint f1 = pxgArenaLdU8(facesByEdges8 + index + 1u);

            const float dp0 = pxgDot(s.convex.convexPlaneN[f0], minNormal);
            const float dp1 = pxgDot(s.convex.convexPlaneN[f1], minNormal);

            if (dp0 > dp1)
            {
                polyFaceIndex = f0;
                polyIndex2 = f1;
            }
            else
            {
                polyFaceIndex = f1;
                polyIndex2 = f0;
            }
        }
        else
        {
            maxDpSq2 = pxgCvxWarpMaxLane(maxDpSq2, winnerLane);
            polyIndex2 = pxgShfl(polyIndex2, winnerLane);
        }
    }

    return polyFaceIndex;
}

uint pxgFcpSelectPolygonFeatureIndex2Wgsl(uint warpIndex, PxgVec3 minNormal,
    uint featureIndex, inout uint faceIndex2)
{
    uint polyFaceIndex = featureIndex;
    faceIndex2 = 0xffffffffu;

    if (featureIndex == PXG_EDGE_FEATURE_IDX || featureIndex == PXG_TRI_FEATURE_IDX)
    {
        return pxgFcpSelectPolygonFeatureIndexWgsl(pxgFcpScratchWgsl[warpIndex], minNormal, featureIndex,
            faceIndex2);
    }

    return polyFaceIndex;
}

void pxgFcpAddContactsPosWgsl(uint mask, PxgVec3 contact, PxgVec3 normal, float pen, uint warpIdx,
    inout uint nbContacts)
{
    const uint lane = pxgLaneIndex();
    const uint index = pxgWarpScanExclusiveMask(mask, lane) + nbContacts;

    const bool add = (mask & (1u << lane)) != 0u && index < PXG_NUM_TMP_CONTACTS_PER_PAIR;

    if (add)
    {
        pxgFcpContactsWgsl[warpIdx][8u * index + 0u] = contact.x;
        pxgFcpContactsWgsl[warpIdx][8u * index + 1u] = contact.y;
        pxgFcpContactsWgsl[warpIdx][8u * index + 2u] = contact.z;
        pxgFcpContactsWgsl[warpIdx][8u * index + 3u] = pen;

        pxgFcpContactsWgsl[warpIdx][8u * index + 4u] = normal.x;
        pxgFcpContactsWgsl[warpIdx][8u * index + 5u] = normal.y;
        pxgFcpContactsWgsl[warpIdx][8u * index + 6u] = normal.z;
        pxgFcpContactsWgsl[warpIdx][8u * index + 7u] = 0.f;
    }

    nbContacts += countbits(mask);
}

uint pxgFcpPolyClip4Wgsl(PxgCvxPlane plane0, PxgVec3 v0, uint nbVerts0, PxgCvxPlane plane1, PxgVec3 v1,
    PxgVec3 axis, float contactDist, uint warpIndex)
{
    uint numContacts = 0u;

    const uint tI = pxgLaneIndex();

    const PxgMat33 rot = pxgFcpFindRotationMatrixFromZ(axis);

    PxgVec3 triangleP = pxgVec3(0.f, 0.f, 0.f);
    if (tI < 3u)
        triangleP = pxgMat33Transform(rot, v1);

    PxgVec3 polyPoint = pxgVec3(0.f, 0.f, 0.f);
    if (tI < nbVerts0)
        polyPoint = pxgMat33Transform(rot, v0);

    const float sqContactDist = contactDist * contactDist;

    PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 contactPoint = pxgVec3(0.f, 0.f, 0.f);

    float dist = PXG_MAX_REAL;
    uint mask = 0u;

    for (int j = 0; j < int(nbVerts0); j++)
    {
        const PxgVec3 v = pxgCvxShuffleVec3(polyPoint, uint(j));

        if (pxgFcpContainsParallel(triangleP, 3u, v))
            mask |= 1u << j;
    }

    if ((mask & (1u << tI)) != 0u)
    {
        const PxgVec3 tProjPoint = pxgFcpPlaneProject(plane1, v0);

        const PxgVec3 dir = v0 - tProjPoint;
        const float cosTheta = pxgDot(dir, plane0.n);

        const float sqDist = pxgDot(dir, dir);

        if (cosTheta < 0.f)
        {
            if (sqDist > sqContactDist)
            {
                mask &= ~(1u << tI);
            }
            else
            {
                dist = sqrt(sqDist);
                normal = -pxgNormalized(dir);
                contactPoint = tProjPoint;
            }
        }
        else
        {
            dist = -sqrt(sqDist);
            normal = pxgNormalized(dir);
            contactPoint = tProjPoint;
        }
    }

    pxgFcpAddContactsPosWgsl(mask, contactPoint, normal, dist, warpIndex, numContacts);

    dist = PXG_MAX_REAL;

    PxgVec3 pAA, pBB;
    for (uint rStart = 0u, rEnd = 2u; rStart < 3u; rEnd = rStart++)
    {
        const PxgVec3 rpA = pxgCvxShuffleVec3(triangleP, rStart);
        const PxgVec3 rpB = pxgCvxShuffleVec3(triangleP, rEnd);

        const PxgVec3 rMin = pxgVec3(min(rpA.x, rpB.x), min(rpA.y, rpB.y), min(rpA.z, rpB.z));
        const PxgVec3 rMax = pxgVec3(max(rpA.x, rpB.x), max(rpA.y, rpB.y), max(rpA.z, rpB.z));

        const PxgVec3 ipB = pxgCvxShuffleVec3(polyPoint, tI + 1u == nbVerts0 ? 0u : tI + 1u);
        bool hasContacts = (tI < nbVerts0)
            ? pxgFcpSegmentIntersect(polyPoint, ipB, rpA, rpB, rMin, rMax, pAA, pBB)
            : false;

        if (hasContacts)
        {
            const PxgVec3 pA = pxgCvxMat33TransformTranspose(rot, pAA);
            contactPoint = pxgCvxMat33TransformTranspose(rot, pBB);

            const PxgVec3 dir = pA - contactPoint;
            const float cosTheta = pxgDot(dir, plane0.n);

            const float sqDist = pxgDot(dir, dir);

            if (cosTheta < 0.f)
            {
                if (sqDist > sqContactDist)
                    hasContacts = false;
                else
                {
                    dist = sqrt(sqDist);
                    normal = -pxgNormalized(dir);
                }
            }
            else
            {
                dist = -sqrt(sqDist);
                normal = pxgNormalized(dir);
            }
        }

        const uint mask2 = pxgBallot(hasContacts);

        const uint index = pxgWarpScanExclusiveMask(mask2, tI) + numContacts;

        if (hasContacts && index < PXG_NUM_TMP_CONTACTS_PER_PAIR)
        {
            pxgFcpContactsWgsl[warpIndex][8u * index + 0u] = contactPoint.x;
            pxgFcpContactsWgsl[warpIndex][8u * index + 1u] = contactPoint.y;
            pxgFcpContactsWgsl[warpIndex][8u * index + 2u] = contactPoint.z;
            pxgFcpContactsWgsl[warpIndex][8u * index + 3u] = dist;

            pxgFcpContactsWgsl[warpIndex][8u * index + 4u] = normal.x;
            pxgFcpContactsWgsl[warpIndex][8u * index + 5u] = normal.y;
            pxgFcpContactsWgsl[warpIndex][8u * index + 6u] = normal.z;
            pxgFcpContactsWgsl[warpIndex][8u * index + 7u] = 0.f;
        }

        numContacts += countbits(mask2);
    }

    return numContacts;
}

void pxgFcpConvexTriangleContactGenWgsl(uint warpIndex,
    PxgNodeIndexWgsl rigidId, uint femClothId, uint triangleId, PxgFEMContactWriterWgsl writer,
    PxgShapeWgsl rigidShape)
{
    float separation = -PXG_MAX_REAL;
    PxgVec3 minNormal = pxgVec3(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    uint featureIndex = 0xffffffffu;

    const uint convexPtrA = pxgFcpScratchWgsl[warpIndex].convex.convexPtrA;
    const uint hullDesc = pxgFcpScratchWgsl[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbVerts = pxgCvxGetNbVerts(hullDesc);

    const uint lane = pxgLaneIndex();

    for (uint i = lane; i < nbVerts; i += PXG_WARP_SIZE)
    {
        const float4 v = pxgArenaLdFloat4(pxgCvxGetVerticesWgsl(convexPtrA) + i * 16u);
        pxgFcpScratchWgsl[warpIndex].convex.convexScaledVerts[i] = pxgVertex2Shape(pxgVec3(v.x, v.y, v.z),
            pxgFcpScratchWgsl[warpIndex].convex.convexScale,
            pxgFcpScratchWgsl[warpIndex].convex.convexScaleRot);
    }

    pxgWaveBarrier();

    const bool isSATPassed = pxgFcpConvexMeshSATWgsl(false, pxgFcpScratchWgsl[warpIndex], featureIndex,
        separation, minNormal);

    const float rest = pxgFcpScratchWgsl[warpIndex].convex.restDist;

    if (pxgWgUniformB(isSATPassed))
    {
        uint faceIndex2;
        const uint faceIndex1 = pxgWgUniform(pxgFcpSelectPolygonFeatureIndex2Wgsl(warpIndex, minNormal,
            featureIndex, faceIndex2));
        faceIndex2 = pxgWgUniform(faceIndex2);

        const PxgVec3 convexScale = pxgFcpScratchWgsl[warpIndex].convex.convexScale;
        const PxgQuat convexScaleRot = pxgFcpScratchWgsl[warpIndex].convex.convexScaleRot;

        const uint polyDescs = pxgCvxGetPolyDescsWgsl(convexPtrA, hullDesc);
        const uint planes = pxgCvxGetPlanesWgsl(convexPtrA, hullDesc);

        PxgCvxPlane triPlane = pxgCvxPlaneFromPointNormal(pxgFcpScratchWgsl[warpIndex].convex.triLocVerts[0],
            pxgFcpScratchWgsl[warpIndex].convex.triangleLocNormal);

        const uint vertices = pxgCvxGetVerticesWgsl(convexPtrA);
        const uint vertexData8 = pxgCvxGetVertexData8Wgsl(convexPtrA, hullDesc);

        PxgVec3 verts0 = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 verts1 = pxgVec3(0.f, 0.f, 0.f);

        if (lane < 3u)
            verts1 = pxgFcpScratchWgsl[warpIndex].convex.triLocVerts[lane];

        const float contactDist = pxgFcpScratchWgsl[warpIndex].convex.contactDist;
        const PxgTransform convexTransform = pxgFcpScratchWgsl[warpIndex].convexTransform;

        pxgWaveBarrier();

        for (uint faceIndex = faceIndex1; faceIndex != 0xffffffffu;)
        {
            const float4 referencePolygonPlane = pxgArenaLdFloat4(planes + faceIndex * 16u);
            PxgCvxPlane plane0 = pxgCvxPlane(
                pxgVertex2ShapeNormalVector(
                    pxgVec3(referencePolygonPlane.x, referencePolygonPlane.y, referencePolygonPlane.z),
                    convexScale, convexScaleRot),
                referencePolygonPlane.w);
            pxgFcpPlaneNormalize(plane0);

            const uint polyDesc = pxgArenaU(polyDescs + faceIndex * 4u);

            {
                const uint vref = pxgCvxGetVRef8(polyDesc);

                if (lane < pxgCvxGetNbVerts(polyDesc))
                {
                    const float4 v = pxgArenaLdFloat4(vertices +
                        pxgArenaLdU8(vertexData8 + vref + lane) * 16u);
                    verts0 = pxgVertex2Shape(pxgVec3(v.x, v.y, v.z), convexScale, convexScaleRot);
                }

                uint numContactsGenerated = pxgFcpPolyClip4Wgsl(plane0, verts0,
                    pxgCvxGetNbVerts(polyDesc), triPlane, verts1, minNormal, contactDist,
                    warpIndex);

                pxgWaveBarrier();

                if (numContactsGenerated != 0u)
                {
                    const PxgVec3 a = pxgCvxShuffleVec3(verts1, 0u);
                    const PxgVec3 b = pxgCvxShuffleVec3(verts1, 1u);
                    const PxgVec3 c = pxgCvxShuffleVec3(verts1, 2u);

                    PxgVec3 pa = pxgVec3(0.f, 0.f, 0.f);
                    float sep = 0.f;
                    PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
                    float4 barycentric = float4(0.f, 0.f, 0.f, 0.f);
                    bool isValid = false;

                    if (lane < numContactsGenerated)
                    {
                        pa = pxgVec3(pxgFcpContactsWgsl[warpIndex][8u * lane + 0u],
                            pxgFcpContactsWgsl[warpIndex][8u * lane + 1u],
                            pxgFcpContactsWgsl[warpIndex][8u * lane + 2u]);
                        sep = pxgFcpContactsWgsl[warpIndex][8u * lane + 3u];

                        normal = pxgVec3(pxgFcpContactsWgsl[warpIndex][8u * lane + 4u],
                            pxgFcpContactsWgsl[warpIndex][8u * lane + 5u],
                            pxgFcpContactsWgsl[warpIndex][8u * lane + 6u]);

                        isValid = pxgFcpComputeBarycentric(a, b, c, pa, barycentric);
                    }

                    int mask = int(pxgBallot(isValid));

                    numContactsGenerated = countbits(uint(mask));

                    if (numContactsGenerated != 0u)
                    {
                        if (numContactsGenerated > 5u)
                        {
                            mask = pxgContactReduce(false, true, 5u, true, pa, sep, minNormal, mask,
                                0.f);
                        }

                        const PxgFcpOutputIndex indexer = pxgFcpOutputIndexCreateWgsl(uint(mask),
                            writer.totalContactCount);

                        if (mask > 0 && pxgFcpOutputIndexHasContact(indexer))
                        {
                            const uint ind = pxgFcpOutputIndexGetIndexWgsl(indexer);

                            const PxgVec3 worldP = pxgTransformPoint(convexTransform, pa);
                            const PxgVec3 worldNormal = pxgQuatRotate(convexTransform.q, normal);

                            const uint pairInd1 = pxgCvxEncodeClothIndexWgsl(femClothId, triangleId);

                            pxgFemWriteRigidVsDeformableContactWgsl(writer, ind,
                                float4(worldP.x, worldP.y, worldP.z, rest),
                                float4(worldNormal.x, worldNormal.y, worldNormal.z, sep), barycentric,
                                rigidId.lo, rigidId.hi, pairInd1, rigidShape.materialIndex, rigidId.lo,
                                rigidId.hi);
                        }
                    }
                }

                pxgWaveBarrier();
            }
            faceIndex = faceIndex2;
            faceIndex2 = 0xffffffffu;
        }
    }
}

void pxgFcpClothConvexCollisionWgsl(uint warpIndex, float toleranceLength,
    uint cmInputs, uint4 curPair, uint transformCache,
    uint contactDistance, uint restDistance, uint gpuShapes, uint femClothes,
    uint shapeToRigidRemapTable,
    uint filterPairs, uint nbFilterPairs, PxgFEMContactWriterWgsl writer)
{
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;

    PxgShapeWgsl clothShape;
    PxgShapeWgsl rigidShape;
    uint clothCacheRef;
    uint rigidCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        clothShape, clothCacheRef, rigidShape, rigidCacheRef);

    const PxsCachedTransformWgsl clothTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);
    const PxsCachedTransformWgsl rigidTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + rigidCacheRef * 32u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u + 4u);
    const uint clothId = clothShape.particleOrSoftbodyId;
    const uint cloth = femClothes + clothId * 400u;

    const uint triVertInds = pxgArenaLdFEMClothWgsl(cloth).mTriangleVertexIndices;
    const uint4 triIdx = pxgArenaLdUint4(triVertInds + triangleIdx * 16u);

    const uint clothMask0 = pxgCvxEncodeClothIndexWgsl(clothId, triIdx.x);
    const uint clothMask1 = pxgCvxEncodeClothIndexWgsl(clothId, triIdx.y);
    const uint clothMask2 = pxgCvxEncodeClothIndexWgsl(clothId, triIdx.z);

    const bool skipTriangle = pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo,
                                   rigidIdHi, clothMask0) &&
        pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask1) &&
        pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask2);

    if (pxgWgUniformB(skipTriangle))
        return;

    const uint lane = pxgLaneIndex();

    if (lane == 0u)
    {
        const PxgTransform clothToConvexTransform =
            pxgDefTransformGetInverse(rigidTransformCache.transform);
        pxgFcpScratchWgsl[warpIndex].trimeshToConvexTransform = pxgFcpTransformMultiply(clothToConvexTransform,
            clothTransformCache.transform);
        pxgFcpScratchWgsl[warpIndex].convexTransform = rigidTransformCache.transform;
    }

    pxgWaveBarrier();

    if (lane == 0u)
    {
        pxgFcpScratchWgsl[warpIndex].convex.contactDist =
            pxgArenaF(contactDistance + clothCacheRef * 4u) + pxgArenaF(contactDistance + rigidCacheRef * 4u);
        pxgFcpScratchWgsl[warpIndex].convex.restDist = pxgArenaF(restDistance + cmIdx * 4u);
        pxgFcpScratchWgsl[warpIndex].convex.convexScaleRot = rigidShape.scale.rotation;

        pxgFcpScratchWgsl[warpIndex].convex.convexScale = rigidShape.scale.scale;

        const uint convexPtrA = rigidShape.hullOrMeshPtrLo;
        pxgFcpScratchWgsl[warpIndex].convex.convexPtrA = convexPtrA;

        const float4 hull0CenterOfMassF4 = pxgArenaLdFloat4(convexPtrA);
        const PxgVec3 hull0CenterOfMass = pxgVec3(hull0CenterOfMassF4.x, hull0CenterOfMassF4.y,
            hull0CenterOfMassF4.z);

        const PxgVec3 shapeSpaceCenterOfMass0 = pxgVertex2Shape(hull0CenterOfMass,
            rigidShape.scale.scale, rigidShape.scale.rotation);
        pxgFcpScratchWgsl[warpIndex].convex.convexCenterOfMass = shapeSpaceCenterOfMass0;

        const uint4 tmp = pxgArenaLdUint4(convexPtrA + 16u);
        pxgFcpScratchWgsl[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;

        const uint clothPositions = pxgArenaLdFEMClothWgsl(cloth).mPosition_InvMass;

        const uint4 triIndices = pxgArenaLdUint4(triVertInds + triangleIdx * 16u);

        const float4 triV0F4 = pxgArenaLdFloat4(clothPositions + triIndices.x * 16u);
        const float4 triV1F4 = pxgArenaLdFloat4(clothPositions + triIndices.y * 16u);
        const float4 triV2F4 = pxgArenaLdFloat4(clothPositions + triIndices.z * 16u);

        const PxgVec3 v0 = pxgVec3(triV0F4.x, triV0F4.y, triV0F4.z);
        const PxgVec3 v1 = pxgVec3(triV1F4.x, triV1F4.y, triV1F4.z);
        const PxgVec3 v2 = pxgVec3(triV2F4.x, triV2F4.y, triV2F4.z);

        const PxgTransform trimeshToConv = pxgFcpScratchWgsl[warpIndex].trimeshToConvexTransform;
        const PxgVec3 triLocVerts0 = pxgTransformPoint(trimeshToConv, v0);
        const PxgVec3 triLocVerts1 = pxgTransformPoint(trimeshToConv, v1);
        const PxgVec3 triLocVerts2 = pxgTransformPoint(trimeshToConv, v2);

        pxgFcpScratchWgsl[warpIndex].convex.triLocVerts[0] = triLocVerts0;
        pxgFcpScratchWgsl[warpIndex].convex.triLocVerts[1] = triLocVerts1;
        pxgFcpScratchWgsl[warpIndex].convex.triLocVerts[2] = triLocVerts2;

        const PxgVec3 triangleLocNormal =
            pxgNormalized(pxgCross(triLocVerts1 - triLocVerts0, triLocVerts2 - triLocVerts0));

        pxgFcpScratchWgsl[warpIndex].convex.triangleLocNormal = triangleLocNormal;
    }

    pxgWaveBarrier();

    PxgNodeIndexWgsl rigidId;
    rigidId.lo = rigidIdLo;
    rigidId.hi = rigidIdHi;
    pxgFcpConvexTriangleContactGenWgsl(warpIndex, rigidId, clothId, triangleIdx, writer, rigidShape);
}

void cloth_convexContactGenLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint femClothes, uint shapeToRigidRemapTable, uint stackPtr, uint midphasePairsNum, uint clothRigidPairs, uint numClothRigidPairs, uint stackSizeBytes, uint stackSizeNeededOnDevice, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint blockDimY, uint gridDimX)
{
    const uint warpIndex = pxgWgUniform(groupThreadId.y);

    const uint globalWarpIdx = warpIndex + groupId.x * blockDimY;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    for (uint i = globalWarpIdx; i < numPairs; i += gridDimX * blockDimY)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        pxgFcpClothConvexCollisionWgsl(warpIndex, tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable,
            clothRigidPairs, numClothRigidPairs, writer);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_convexContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint femClothes,
    uint shapeToRigidRemapTable,
    uint stackPtr,
    uint midphasePairsNum,
    uint clothRigidPairs,
    uint numClothRigidPairs,
    uint stackSizeBytes,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint blockDimY,
    uint gridDimX)
{
    const uint effBlockDimY = (blockDimY != 0u && blockDimY <= 2u) ? blockDimY : 2u;
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_convexContactGenLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable, stackPtr, midphasePairsNum, clothRigidPairs, numClothRigidPairs, stackSizeBytes, stackSizeNeededOnDevice, writer, uint3(groupThreadId.x, warpY, 0u), groupId, blockDimX, effBlockDimY, gridDimX);
    }
}
#endif

#if PXG_WGSL
void cloth_boxTriangleContactGenLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint femClothes, uint shapeToRigidRemapTable, uint stackPtr, uint midphasePairsNum, uint clothAttachmentPairs, uint nbClothAttachmentPairs, uint stackSizeBytes, uint stackSizeNeededOnDevice, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint blockDimY, uint gridDimX)
{
    const uint warpIndex = pxgWgUniform(groupThreadId.y);

    const uint globalWarpIdx = warpIndex + groupId.x * blockDimY;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    for (uint i = globalWarpIdx; i < numPairs; i += gridDimX * blockDimY)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);

        // PxgFcpClothBoxTriangleCollision is byte-for-byte the convex collision
        // path (the hull pointer is read through its low word).
        pxgFcpClothConvexCollisionWgsl(warpIndex, tolerenceLength, cmInputs, curPair, transformCache,
            contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable,
            clothAttachmentPairs, nbClothAttachmentPairs, writer);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_boxTriangleContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint femClothes,
    uint shapeToRigidRemapTable,
    uint stackPtr,
    uint midphasePairsNum,
    uint clothAttachmentPairs,
    uint nbClothAttachmentPairs,
    uint stackSizeBytes,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint blockDimY,
    uint gridDimX)
{
    const uint effBlockDimY = (blockDimY != 0u && blockDimY <= 2u) ? blockDimY : 2u;
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_boxTriangleContactGenLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable, stackPtr, midphasePairsNum, clothAttachmentPairs, nbClothAttachmentPairs, stackSizeBytes, stackSizeNeededOnDevice, writer, uint3(groupThreadId.x, warpY, 0u), groupId, blockDimX, effBlockDimY, gridDimX);
    }
}
#endif

#if PXG_WGSL
void pxgFcpClosestVertToConvexWgsl(uint warpIndex, PxgVec3 shapeSpaceVert,
    out PxgVec3 outContact, out PxgVec3 outNormal, out float pen, PxgTransform transform)
{
    const uint lane = pxgLaneIndex();

    const PxgVec3 convexScale = pxgFcpScratchWgsl[warpIndex].convex.convexScale;
    const PxgQuat convexScaleRot = pxgFcpScratchWgsl[warpIndex].convex.convexScaleRot;
    const PxgVec3 pVertexSpace = pxgShape2Vertex(shapeSpaceVert, convexScale, convexScaleRot);
    const uint convexPtrA = pxgFcpScratchWgsl[warpIndex].convex.convexPtrA;
    const uint hullDesc = pxgFcpScratchWgsl[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbPolygons = pxgCvxGetNbPolygons(hullDesc);
    const uint polyDescs = pxgCvxGetPolyDescsWgsl(convexPtrA, hullDesc);

    const uint vertices = pxgCvxGetVerticesWgsl(convexPtrA);
    const uint vertexData8 = pxgCvxGetVertexData8Wgsl(convexPtrA, hullDesc);
    const uint planes = pxgCvxGetPlanesWgsl(convexPtrA, hullDesc);

    float maxVal = -PXG_MAX_REAL;
    uint maxIndex = 0u;
    bool outside = false;

    for (uint i = lane; i < nbPolygons; i += PXG_WARP_SIZE)
    {
        const float4 planeF4 = pxgArenaLdFloat4(planes + i * 16u);
        const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planeF4.x, planeF4.y, planeF4.z), planeF4.w);
        const float signDistVertexSpace = pxgCvxPlaneDistance(plane, pVertexSpace);
        const float scaleCoef = pxgMagnitude(pxgMul(pxgQuatRotate(convexScaleRot, plane.n),
            convexScale));
        const float signDist = signDistVertexSpace * scaleCoef;

        outside = outside || signDist > 0.f;

        if (signDist > maxVal)
        {
            maxVal = signDist;
            maxIndex = i;
        }
    }

    const uint outsideMask = pxgBallot(outside);

    PxgVec3 closestP = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);

    if (outsideMask != 0u)
    {
        float minDist = PXG_MAX_REAL;

        for (uint i = 0u; i < nbPolygons; i += PXG_WARP_SIZE)
        {
            const uint idx = i + lane;
            bool intersect = false;

            if (idx < nbPolygons)
            {
                const float4 planeF4 = pxgArenaLdFloat4(planes + idx * 16u);
                const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planeF4.x, planeF4.y, planeF4.z), planeF4.w);
                const float signDist = pxgCvxPlaneDistance(plane, pVertexSpace);

                intersect = signDist > 0.f;
            }

            const uint mask = pxgBallot(intersect);

            for (uint j = mask; j != 0u; j = pxgClearLowestSetBit(j))
            {
                const uint polyIdx = i + pxgLowestSetIndex(j);

                const float4 planeF4 = pxgArenaLdFloat4(planes + polyIdx * 16u);
                const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planeF4.x, planeF4.y, planeF4.z), planeF4.w);

                const uint polyDesc = pxgArenaU(polyDescs + polyIdx * 4u);
                const uint vref = pxgCvxGetVRef8(polyDesc);

                const uint nbVerts = pxgCvxGetNbVerts(polyDesc);

                PxgVec3 vert = pxgVec3(0.f, 0.f, 0.f);
                if (lane < nbVerts)
                {
                    const float4 v = pxgArenaLdFloat4(vertices +
                        pxgArenaLdU8(vertexData8 + vref + lane) * 16u);
                    vert = pxgVec3(v.x, v.y, v.z);
                }

                PxgVec3 polyClosestP;
                float polyDist;
                pxgFcpComputeClosestPolygon(pVertexSpace, plane, vert, nbVerts, polyClosestP,
                    polyDist, transform);

                if (polyDist < minDist)
                {
                    minDist = polyDist;
                    closestP = polyClosestP;
                }
            }
        }

        normal = pVertexSpace - closestP;

        const PxgVec3 normalShapeSpace = pxgMul(pxgQuatRotate(convexScaleRot, normal), convexScale);
        maxVal = pxgMagnitude(normalShapeSpace);
    }
    else
    {
        uint winnerLane;

        maxVal = pxgCvxWarpMaxLane(maxVal, winnerLane);
        const uint polyFaceIndex = pxgShfl(maxIndex, winnerLane);

        const float4 planeF4 = pxgArenaLdFloat4(planes + polyFaceIndex * 16u);
        const PxgCvxPlane plane = pxgCvxPlane(pxgVec3(planeF4.x, planeF4.y, planeF4.z), planeF4.w);
        closestP = pxgFcpPlaneProject(plane, pVertexSpace);
        normal = plane.n;
    }

    outContact = pxgVec3(0.f, 0.f, 0.f);
    outNormal = pxgVec3(0.f, 0.f, 0.f);
    pen = 0.f;

    if (lane == 0u)
    {
        outContact = pxgVertex2Shape(closestP, convexScale, convexScaleRot);
        outNormal = pxgVertex2ShapeNormalVector(pxgVec3(normal.x, normal.y, normal.z), convexScale,
            convexScaleRot);
        pxgFcpNormalizeSafe(outNormal);

        pen = maxVal;
    }
}

void pxgFcpClothVertexConvexCollisionWgsl(uint warpIndex, uint4 curPair, uint cmInputs,
    uint transformCache, uint contactDistance, uint restDistances,
    uint gpuShapes, uint femClothes, uint shapeToRigidRemapTable,
    uint filterPairs, uint nbFilterPairs, PxgFEMContactWriterWgsl writer)
{
    const uint cmIdx = curPair.x;
    const uint vertexIdx = curPair.y;

    PxgShapeWgsl clothShape;
    PxgShapeWgsl rigidShape;
    uint clothCacheRef;
    uint rigidCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        clothShape, clothCacheRef, rigidShape, rigidCacheRef);

    const PxsCachedTransformWgsl clothTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);
    const PxsCachedTransformWgsl rigidTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + rigidCacheRef * 32u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + rigidCacheRef * 8u + 4u);
    const uint clothId = clothShape.particleOrSoftbodyId;
    const uint cloth = femClothes + clothId * 400u;

    const uint clothMask = pxgCvxEncodeClothIndexWgsl(clothId, vertexIdx);

    if (pxgWgUniformB(pxgCvxFilterFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi, clothMask)))
        return;

    const uint lane = pxgLaneIndex();

    const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
        pxgArenaF(contactDistance + rigidCacheRef * 4u);
    if (lane == 0u)
    {
        pxgFcpScratchWgsl[warpIndex].convex.convexPtrA = rigidShape.hullOrMeshPtrLo;

        const uint4 tmp = pxgArenaLdUint4(rigidShape.hullOrMeshPtrLo + 16u);
        pxgFcpScratchWgsl[warpIndex].convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;

        pxgFcpScratchWgsl[warpIndex].convex.convexScaleRot = rigidShape.scale.rotation;
        pxgFcpScratchWgsl[warpIndex].convex.convexScale = rigidShape.scale.scale;
        pxgFcpScratchWgsl[warpIndex].convex.contactDist = contactDist;
    }

    pxgWaveBarrier();

    const uint clothPositions = pxgArenaLdFEMClothWgsl(cloth).mPosition_InvMass;
    const float4 p = pxgArenaLdFloat4(clothPositions + vertexIdx * 16u);
    const PxgVec3 clothP = pxgVec3(p.x, p.y, p.z);

    const PxgTransform transform = rigidTransformCache.transform;
    const PxgVec3 shapeSpaceP = pxgTransformInvPoint(transform, clothP);

    PxgVec3 shapeSpaceClosestP;
    PxgVec3 shapeSpaceNormal;
    float pen;
    pxgFcpClosestVertToConvexWgsl(warpIndex, shapeSpaceP, shapeSpaceClosestP, shapeSpaceNormal, pen,
        transform);

    const PxgVec3 worldP = pxgTransformPoint(transform, shapeSpaceClosestP);

    const PxgVec3 worldNormal = pxgNormalized(pxgQuatRotate(transform.q, shapeSpaceNormal));

    if (lane == 0u && (pen < contactDist))
    {
        const uint pairInd1 = pxgCvxEncodeClothIndexWgsl(clothId, vertexIdx);

        const float4 normalPen = float4(worldNormal.x, worldNormal.y, worldNormal.z, pen);
        const float rest = pxgArenaF(restDistances + cmIdx * 4u);
        const float4 contact = float4(worldP.x, worldP.y, worldP.z, rest);

        const uint ind = pxgAtomicAddU32Wgsl(writer.totalContactCount, 1u);
        pxgFemWriteRigidVsDeformableContactWgsl(writer, ind, contact, normalPen,
            float4(0.f, 0.f, 0.f, 1.f), rigidIdLo, rigidIdHi, pairInd1,
            rigidShape.materialIndex, rigidIdLo, rigidIdHi);
    }
}

void cloth_convexVertexContactGenLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint restDistance, uint gpuShapes, uint femClothes, uint shapeToRigidRemapTable, uint stackPtr, uint midphasePairsNum, uint clothAttachmentPairs, uint nbClothAttachmentPairs, uint stackSizeBytes, uint stackSizeNeededOnDevice, PxgFEMContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint blockDimY, uint gridDimX)
{
    const uint warpIndex = pxgWgUniform(groupThreadId.y);

    const uint globalWarpIdx = warpIndex + groupId.x * blockDimY;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = pxgWgUniform(min(numMidphasePairsFound, stackSize));

    for (uint i = globalWarpIdx; i < numPairs; i += gridDimX * blockDimY)
    {
        const uint4 curPair = pxgArenaLdUint4(stackPtr + i * 16u);
        pxgFcpClothVertexConvexCollisionWgsl(warpIndex, curPair, cmInputs, transformCache,
            contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable,
            clothAttachmentPairs, nbClothAttachmentPairs, writer);
    }

    if (globalWarpIdx == 0u && groupThreadId.x == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_convexVertexContactGenLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint femClothes,
    uint shapeToRigidRemapTable,
    uint stackPtr,
    uint midphasePairsNum,
    uint clothAttachmentPairs,
    uint nbClothAttachmentPairs,
    uint stackSizeBytes,
    uint stackSizeNeededOnDevice,
    PxgFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint blockDimY,
    uint gridDimX)
{
    const uint effBlockDimY = (blockDimY != 0u && blockDimY <= 2u) ? blockDimY : 2u;
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_convexVertexContactGenLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, contactDistance, restDistance, gpuShapes, femClothes, shapeToRigidRemapTable, stackPtr, midphasePairsNum, clothAttachmentPairs, nbClothAttachmentPairs, stackSizeBytes, stackSizeNeededOnDevice, writer, uint3(groupThreadId.x, warpY, 0u), groupId, blockDimX, effBlockDimY, gridDimX);
    }
}
#endif
