// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/cudaSphere.cu and its device
// dependencies (sphereCollision.cuh, distanceSegmentSegment.cuh).
//
// Entry names and parameter order match the reference kernels. The only ABI
// delta is the thread index, which arrives as SV_DispatchThreadID.

#ifndef PXG_NP_SPHERE_SLANG_H
#define PXG_NP_SPHERE_SLANG_H

#include "pxg_np_runtime.slang"

// ---------------------------------------------------------------------------
// distanceSegmentSegment.cuh

void pxgDistanceSegmentSegmentSquared(PxgVec3 p1, PxgVec3 d1, PxgVec3 p2, PxgVec3 d2,
    out float s, out float t)
{
    const float eps = 1e-6f;
    const PxgVec3 r = p1 - p2;
    const float a = pxgDot(d1, d1);
    const float e = pxgDot(d2, d2);
    const float b = pxgDot(d1, d2);
    const float c = pxgDot(d1, r);
    const float aRecip = a > eps ? (1.f / a) : 0.f;
    const float eRecip = e > eps ? (1.f / e) : 0.f;
    const float f = pxgDot(d2, r);

    const float denom = a * e - b * b;
    const float temp = b * f - c * e;
    const float s0 = clamp(temp / denom, 0.f, 1.f);

    const float sTmp = eps > denom ? 0.5f : s0;

    const float tTmp = (b * sTmp + f) * eRecip;
    const float t2 = clamp(tTmp, 0.f, 1.f);

    const float comp = (b * t2 - c) * aRecip;
    const float s2 = clamp(comp, 0.f, 1.f);

    s = s2;
    t = t2;
}

// ---------------------------------------------------------------------------
// sphereCollision.cuh

// 0 is sphere, 1 is sphere, point = [x, y, z, pen];
uint pxgSphereSphere(PxgTransform transform0, PxgTransform transform1, float r0,
    float r1, float contactDist, out float4 outPointPen, out PxgVec3 outNormal)
{
    const PxgVec3 p0 = transform0.p;
    const PxgVec3 p1 = transform1.p;

    const PxgVec3 _delta = p0 - p1;
    const float distanceSq = pxgDot(_delta, _delta);
    const float radiusSum = r0 + r1;
    const float inflatedSum = radiusSum + contactDist;

    if ((inflatedSum * inflatedSum) > distanceSq)
    {
        const float eps = 1e-4f;
        const float dist = sqrt(distanceSq);
        const PxgVec3 normal = (eps >= dist) ? pxgVec3(1.0f, 0.f, 0.f) : (_delta * (1.f / dist));
        const PxgVec3 point = p1 + (normal * r1);
        const float pen = dist - radiusSum;

        outPointPen = float4(point.x, point.y, point.z, pen);
        outNormal = normal;

        return 1;
    }

    return 0;
}

uint pxgSphereSpherePos(PxgVec3 p0, PxgVec3 p1, float r0, float r1, float contactDist,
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
        const PxgVec3 normal = (eps >= dist) ? pxgVec3(1.0f, 0.f, 0.f) : (_delta * (1.f / dist));
        const float pen = dist - radiusSum;

        outNormalPen = float4(normal.x, normal.y, normal.z, pen);

        return 1;
    }

    return 0;
}

float pxgDistancePointSegmentSquared(PxgVec3 a, PxgVec3 b, PxgVec3 p, out float param)
{
    const PxgVec3 ap = p - a;
    const PxgVec3 ab = b - a;

    const float nom = pxgDot(ap, ab);
    const float denom = pxgDot(ab, ab);
    const float tValue = clamp(nom / denom, 0.f, 1.f);
    const float t = denom > 0.f ? tValue : 0.f;
    const PxgVec3 v = ap - (ab * t);
    param = t;
    return pxgDot(v, v);
}

// 0 is sphere, 1 is capsule
uint pxgSphereCapsule(PxgTransform transform0, PxgTransform transform1, float sphereRadius,
    float capsuleRadius, float halfHeight, float contactDist, out float4 outPointPen, out PxgVec3 outNormal)
{
    const PxgVec3 sphereCenter = transform0.p;
    const PxgQuat q1 = transform1.q;
    const PxgVec3 p1 = transform1.p;

    const PxgVec3 basisVector0 = pxgQuatRotate(q1, pxgVec3(1.f, 0.f, 0.f));
    const PxgVec3 tmp0 = basisVector0 * halfHeight;
    const PxgVec3 s = p1 + tmp0;
    const PxgVec3 e = p1 - tmp0;

    const float radiusSum = sphereRadius + capsuleRadius;
    const float inflatedSum = radiusSum + contactDist;

    float t;
    const float squareDist = pxgDistancePointSegmentSquared(s, e, sphereCenter, t);
    const float sqInflatedSum = inflatedSum * inflatedSum;

    if (sqInflatedSum > squareDist)
    {
        const PxgVec3 p = s + (e - s) * t;
        const PxgVec3 dir = sphereCenter - p;

        const float length = sqrt(pxgMagnitudeSquared(dir));
        const PxgVec3 normal = length > PXG_EPS_REAL ? (dir * (1.f / length)) : pxgVec3(1.0f, 0.f, 0.f);
        const PxgVec3 point = sphereCenter - normal * sphereRadius;
        const float pen = sqrt(squareDist) - radiusSum;

        outPointPen = float4(point.x, point.y, point.z, pen);
        outNormal = normal;

        return 1;
    }

    return 0;
}

// 0 is sphere, 1 is capsule (normal + pen only)
uint pxgSphereCapsuleNormalPen(PxgTransform transform0, PxgTransform transform1, float sphereRadius,
    float capsuleRadius, float halfHeight, float contactDist, out float4 outNormalPen, out float outT)
{
    const PxgVec3 sphereCenter = transform0.p;
    const PxgQuat q1 = transform1.q;
    const PxgVec3 p1 = transform1.p;

    const PxgVec3 basisVector0 = pxgQuatRotate(q1, pxgVec3(1.f, 0.f, 0.f));
    const PxgVec3 tmp0 = basisVector0 * halfHeight;
    const PxgVec3 s = p1 + tmp0;
    const PxgVec3 e = p1 - tmp0;

    const float radiusSum = sphereRadius + capsuleRadius;
    const float inflatedSum = radiusSum + contactDist;

    float t;
    const float squareDist = pxgDistancePointSegmentSquared(s, e, sphereCenter, t);
    const float sqInflatedSum = inflatedSum * inflatedSum;
    outT = 1.0f - t;

    if (sqInflatedSum > squareDist)
    {
        const PxgVec3 p = s + (e - s) * t;
        const PxgVec3 dir = sphereCenter - p;

        const float length = sqrt(pxgMagnitudeSquared(dir));
        const PxgVec3 normal = length > PXG_EPS_REAL ? (dir * (1.f / length)) : pxgVec3(1.0f, 0.f, 0.f);
        const float pen = sqrt(squareDist) - radiusSum;

        outNormalPen = float4(normal.x, normal.y, normal.z, pen);

        return 1;
    }

    return 0;
}

// 0 is sphere, 1 is plane
uint pxgSpherePlane(PxgTransform transform0, PxgTransform transform1, float sphereRadius,
    float contactDist, out float4 outPointPen, out PxgVec3 outNormal)
{
    const PxgVec3 p0 = transform0.p;
    const PxgVec3 p1 = transform1.p;
    const PxgQuat q1 = transform1.q;

    PxgTransform transf1;
    transf1.p = p1;
    transf1.q = q1;
    const PxgVec3 sphereCenterInPlaneSpace = pxgTransformInvPoint(transf1, p0);

    const float separation = sphereCenterInPlaneSpace.x - sphereRadius;

    if (contactDist >= separation)
    {
        const PxgVec3 worldNormal = pxgQuatRotate(q1, pxgVec3(1.f, 0.f, 0.f));
        const PxgVec3 worldPoint = p0 - worldNormal * sphereRadius;

        outPointPen = float4(worldPoint.x, worldPoint.y, worldPoint.z, separation);
        outNormal = worldNormal;

        return 1;
    }

    return 0;
}

uint pxgSpherePlaneNormalPen(PxgTransform transform0, PxgTransform transform1, float sphereRadius,
    float contactDist, out float4 outNormalPen)
{
    const PxgVec3 p0 = transform0.p;
    const PxgVec3 p1 = transform1.p;
    const PxgQuat q1 = transform1.q;

    PxgTransform transf1;
    transf1.p = p1;
    transf1.q = q1;
    const PxgVec3 sphereCenterInPlaneSpace = pxgTransformInvPoint(transf1, p0);

    const float separation = sphereCenterInPlaneSpace.x - sphereRadius;

    if (contactDist >= separation)
    {
        const PxgVec3 worldNormal = pxgQuatRotate(q1, pxgVec3(1.f, 0.f, 0.f));
        outNormalPen = float4(worldNormal.x, worldNormal.y, worldNormal.z, separation);

        return 1;
    }

    return 0;
}

// 0 is sphere, 1 is box
uint pxgSphereBox(PxgTransform transform0, PxgTransform transform1, float sphereRadius,
    PxgVec3 boxExtents, float contactDist, out float4 outPointPen, out PxgVec3 outNormal)
{
    const PxgVec3 sphereOrigin = transform0.p;

    const PxgVec3 sphereCenter = pxgTransformInvPoint(transform1, sphereOrigin);

    const PxgVec3 nBoxExtents = -boxExtents;

    const float inflatedSum = sphereRadius + contactDist;
    const float sqInflatedSum = inflatedSum * inflatedSum;

    const float x = clamp(sphereCenter.x, nBoxExtents.x, boxExtents.x);
    const float y = clamp(sphereCenter.y, nBoxExtents.y, boxExtents.y);
    const float z = clamp(sphereCenter.z, nBoxExtents.z, boxExtents.z);
    const PxgVec3 p = pxgVec3(x, y, z);
    const PxgVec3 v = sphereCenter - p;
    const float lengthSq = pxgDot(v, v);

    if (sqInflatedSum > lengthSq)
    {
        const bool bX = boxExtents.x >= abs(sphereCenter.x);
        const bool bY = boxExtents.y >= abs(sphereCenter.y);
        const bool bZ = boxExtents.z >= abs(sphereCenter.z);

        const bool bInsideBox = bX && bY && bZ;
        if (bInsideBox)
        {
            const PxgVec3 absP = pxgVec3(abs(p.x), abs(p.y), abs(p.z));
            const PxgVec3 distToSurface = boxExtents - absP;

            PxgVec3 localNorm = p.z >= 0.f ? pxgVec3(0.f, 0.f, 1.f) : pxgVec3(0.f, 0.f, -1.f);
            float dist = -distToSurface.z;
            if (distToSurface.x <= distToSurface.y && distToSurface.x <= distToSurface.z)
            {
                localNorm = p.x >= 0.f ? pxgVec3(1.f, 0.f, 0.f) : pxgVec3(-1.0f, 0.f, 0.f);
                dist = -distToSurface.x;
            }
            else if (distToSurface.y <= distToSurface.z)
            {
                localNorm = p.y >= 0.f ? pxgVec3(0.f, 1.f, 0.f) : pxgVec3(0.f, -1.f, 0.f);
                dist = -distToSurface.y;
            }

            const PxgVec3 normal = pxgQuatRotate(transform1.q, localNorm);
            const float penetration = dist - sphereRadius;
            const PxgVec3 point = sphereOrigin - normal * dist;

            outPointPen = float4(point.x, point.y, point.z, penetration);
            outNormal = normal;
        }
        else
        {
            const float recipLength = 1.0f / sqrt(lengthSq);
            const float length = 1 / recipLength;
            const PxgVec3 locNorm = v * recipLength;
            const float penetration = length - sphereRadius;
            const PxgVec3 normal = pxgQuatRotate(transform1.q, locNorm);
            const PxgVec3 point = pxgTransformPoint(transform1, p);

            outPointPen = float4(point.x, point.y, point.z, penetration);
            outNormal = normal;
        }
        return 1;
    }

    return 0;
}

// 0 is sphere, 1 is box (normal + pen only)
uint pxgSphereBoxNormalPen(PxgVec3 sphereOrigin, PxgTransform transform1, float sphereRadius,
    PxgVec3 boxExtents, float contactDist, out float4 outNormalPen)
{
    const PxgVec3 sphereCenter = pxgTransformInvPoint(transform1, sphereOrigin);

    const PxgVec3 nBoxExtents = -boxExtents;

    const float inflatedSum = sphereRadius + contactDist;
    const float sqInflatedSum = inflatedSum * inflatedSum;

    const float x = clamp(sphereCenter.x, nBoxExtents.x, boxExtents.x);
    const float y = clamp(sphereCenter.y, nBoxExtents.y, boxExtents.y);
    const float z = clamp(sphereCenter.z, nBoxExtents.z, boxExtents.z);
    const PxgVec3 p = pxgVec3(x, y, z);
    const PxgVec3 v = sphereCenter - p;
    const float lengthSq = pxgDot(v, v);

    if (sqInflatedSum > lengthSq)
    {
        const bool bX = boxExtents.x >= abs(sphereCenter.x);
        const bool bY = boxExtents.y >= abs(sphereCenter.y);
        const bool bZ = boxExtents.z >= abs(sphereCenter.z);

        const bool bInsideBox = bX && bY && bZ;
        if (bInsideBox)
        {
            const PxgVec3 absP = pxgVec3(abs(p.x), abs(p.y), abs(p.z));
            const PxgVec3 distToSurface = boxExtents - absP;

            PxgVec3 localNorm = p.z >= 0.f ? pxgVec3(0.f, 0.f, 1.f) : pxgVec3(0.f, 0.f, -1.f);
            float dist = -distToSurface.z;
            if (distToSurface.x <= distToSurface.y && distToSurface.x <= distToSurface.z)
            {
                localNorm = p.x >= 0.f ? pxgVec3(1.f, 0.f, 0.f) : pxgVec3(-1.0f, 0.f, 0.f);
                dist = -distToSurface.x;
            }
            else if (distToSurface.y <= distToSurface.z)
            {
                localNorm = p.y >= 0.f ? pxgVec3(0.f, 1.f, 0.f) : pxgVec3(0.f, -1.f, 0.f);
                dist = -distToSurface.y;
            }

            const PxgVec3 normal = pxgQuatRotate(transform1.q, localNorm);
            const float penetration = dist - sphereRadius;

            outNormalPen = float4(normal.x, normal.y, normal.z, penetration);
        }
        else
        {
            const float recipLength = 1.0f / sqrt(lengthSq);
            const float length = 1 / recipLength;
            const PxgVec3 locNorm = v * recipLength;
            const float penetration = length - sphereRadius;
            const PxgVec3 normal = pxgQuatRotate(transform1.q, locNorm);

            outNormalPen = float4(normal.x, normal.y, normal.z, penetration);
        }
        return 1;
    }

    return 0;
}

// 0 is sphere, 1 is box (sphere is in the local space of box); normal is in
// the local space of box.
uint pxgSphereBoxLocal(PxgVec3 sphereCenter, float sphereRadius, PxgVec3 boxExtents,
    float contactDist, out float4 outNormalPen)
{
    const PxgVec3 nBoxExtents = -boxExtents;

    const float inflatedSum = sphereRadius + contactDist;
    const float sqInflatedSum = inflatedSum * inflatedSum;

    const float x = clamp(sphereCenter.x, nBoxExtents.x, boxExtents.x);
    const float y = clamp(sphereCenter.y, nBoxExtents.y, boxExtents.y);
    const float z = clamp(sphereCenter.z, nBoxExtents.z, boxExtents.z);
    const PxgVec3 p = pxgVec3(x, y, z);
    const PxgVec3 v = sphereCenter - p;
    const float lengthSq = pxgDot(v, v);

    if (sqInflatedSum > lengthSq)
    {
        const bool bX = boxExtents.x >= abs(sphereCenter.x);
        const bool bY = boxExtents.y >= abs(sphereCenter.y);
        const bool bZ = boxExtents.z >= abs(sphereCenter.z);

        const bool bInsideBox = bX && bY && bZ;
        if (bInsideBox)
        {
            const PxgVec3 absP = pxgVec3(abs(p.x), abs(p.y), abs(p.z));
            const PxgVec3 distToSurface = boxExtents - absP;

            PxgVec3 localNorm = p.z >= 0.f ? pxgVec3(0.f, 0.f, 1.f) : pxgVec3(0.f, 0.f, -1.f);
            float dist = -distToSurface.z;
            if (distToSurface.x <= distToSurface.y && distToSurface.x <= distToSurface.z)
            {
                localNorm = p.x >= 0.f ? pxgVec3(1.f, 0.f, 0.f) : pxgVec3(-1.0f, 0.f, 0.f);
                dist = -distToSurface.x;
            }
            else if (distToSurface.y <= distToSurface.z)
            {
                localNorm = p.y >= 0.f ? pxgVec3(0.f, 1.f, 0.f) : pxgVec3(0.f, -1.f, 0.f);
                dist = -distToSurface.y;
            }

            const float penetration = dist - sphereRadius;

            outNormalPen = float4(localNorm.x, localNorm.y, localNorm.z, penetration);
        }
        else
        {
            const float recipLength = 1.0f / sqrt(lengthSq);
            const float length = 1 / recipLength;
            const PxgVec3 locNorm = v * recipLength;
            const float penetration = length - sphereRadius;

            outNormalPen = float4(locNorm.x, locNorm.y, locNorm.z, penetration);
        }
        return 1;
    }

    return 0;
}

// 0 is plane, 1 is capsule
uint pxgPlaneCapsule(PxgTransform transform0, PxgTransform transform1,
    float radius, float halfHeight, float contactDist,
    out float4 outPointPen[2], out PxgVec3 outNormal, out float outT)
{
    outPointPen[0] = float4(0.f, 0.f, 0.f, 0.f);
    outPointPen[1] = float4(0.f, 0.f, 0.f, 0.f);
    PxgTransform bToA;
    bToA.p = pxgTransformInvPoint(transform0, transform1.p);
    bToA.q = pxgQuatConjugate(transform0.q) * transform1.q;

    const PxgVec3 planeNormal = pxgNormalized(pxgQuatRotate(transform0.q, pxgVec3(1.f, 0.f, 0.f)));

    outNormal = -planeNormal;

    const PxgVec3 basisVector = pxgQuatRotate(bToA.q, pxgVec3(1.f, 0.f, 0.f));
    const PxgVec3 tmp = basisVector * halfHeight;
    const PxgVec3 s = bToA.p + tmp;
    const PxgVec3 e = bToA.p - tmp;

    const float inflatedRadius = radius + contactDist;
    uint numContacts = 0;
    const float signDist0 = s.x;
    if (inflatedRadius >= signDist0)
    {
        const PxgVec3 worldPoint = pxgTransformPoint(transform0, s) - planeNormal * radius;
        const float pen = signDist0 - radius;
        outPointPen[numContacts] = float4(worldPoint.x, worldPoint.y, worldPoint.z, pen);
        numContacts++;
    }

    const float signDist1 = e.x;
    if (inflatedRadius >= signDist1)
    {
        const PxgVec3 worldPoint = pxgTransformPoint(transform0, e) - planeNormal * radius;
        const float pen = signDist1 - radius;
        outPointPen[numContacts] = float4(worldPoint.x, worldPoint.y, worldPoint.z, pen);
        numContacts++;
    }

    if (contactDist > 0.0f)
    {
        outT = 0.5f + 0.5f * tanh(5.0f * (signDist1 - signDist0) / contactDist);
    }
    else
    {
        outT = signDist0 > signDist1 ? 0.0f : 1.0f;
    }

    return numContacts;
}

void pxgPcmDistancePointSegmentTValue22(
    PxgVec3 a0, PxgVec3 b0,
    PxgVec3 a1, PxgVec3 b1,
    PxgVec3 p0, PxgVec3 p1,
    PxgVec3 p2, PxgVec3 p3,
    out float t0, out float t1,
    out float t2, out float t3)
{
    const PxgVec3 ap00 = p0 - a0;
    const PxgVec3 ap10 = p1 - a0;
    const PxgVec3 ap01 = p2 - a1;
    const PxgVec3 ap11 = p3 - a1;

    const PxgVec3 ab0 = b0 - a0;
    const PxgVec3 ab1 = b1 - a1;

    const float nom00 = pxgDot(ap00, ab0);
    const float nom10 = pxgDot(ap10, ab0);
    const float nom01 = pxgDot(ap01, ab1);
    const float nom11 = pxgDot(ap11, ab1);

    const float denom0 = pxgDot(ab0, ab0);
    const float denom1 = pxgDot(ab1, ab1);

    const float eps = 1e-6f;
    t0 = (abs(denom0) < eps) ? 0.f : (nom00 / denom0);
    t1 = (abs(denom0) < eps) ? 0.f : (nom10 / denom0);
    t2 = (abs(denom1) < eps) ? 0.f : (nom01 / denom1);
    t3 = (abs(denom1) < eps) ? 0.f : (nom11 / denom1);
}

uint pxgCapsuleCapsule(PxgTransform transform0, PxgTransform transform1,
    float radius0, float halfHeight0, float radius1, float halfHeight1,
    float contactDist, out float4 outPointPen[2], out PxgVec3 outNormal,
    out float outT0, out float outT1)
{
    outPointPen[0] = float4(0.f, 0.f, 0.f, 0.f);
    outPointPen[1] = float4(0.f, 0.f, 0.f, 0.f);
    uint numContacts = 0;

    const PxgVec3 positionOffset = (transform0.p + transform1.p) * 0.5f;
    const PxgVec3 p0 = transform0.p - positionOffset;
    const PxgVec3 p1 = transform1.p - positionOffset;

    const PxgVec3 basisVector0 = pxgQuatRotate(transform0.q, pxgVec3(1.f, 0.f, 0.f));
    const PxgVec3 tmp0 = basisVector0 * halfHeight0;
    const PxgVec3 s0 = p0 + tmp0;
    const PxgVec3 e0 = p0 - tmp0;
    const PxgVec3 d0 = e0 - s0;

    const PxgVec3 basisVector1 = pxgQuatRotate(transform1.q, pxgVec3(1.f, 0.f, 0.f));
    const PxgVec3 tmp1 = basisVector1 * halfHeight1;
    const PxgVec3 s1 = p1 + tmp1;
    const PxgVec3 e1 = p1 - tmp1;
    const PxgVec3 d1 = e1 - s1;

    const float sumRadius = radius0 + radius1;
    const float inflatedSum = sumRadius + contactDist;
    const float inflatedSumSquared = inflatedSum * inflatedSum;
    const float a = pxgDot(d0, d0);
    const float e = pxgDot(d1, d1);
    const float eps = 1e-6f;

    float t0, t1;
    pxgDistanceSegmentSegmentSquared(s0, d0, s1, d1, t0, t1);
    outT0 = 1.0f - t0;
    outT1 = 1.0f - t1;

    const PxgVec3 closestA = s0 + d0 * t0;
    const PxgVec3 closestB = s1 + d1 * t1;
    const PxgVec3 vv = closestA - closestB;
    const float sqDist0 = pxgDot(vv, vv);

    if (eps > sqDist0)
    {
        const PxgVec3 _normal = pxgQuatRotateInv(transform0.q, pxgVec3(0.f, 1.f, 0.f));
        const PxgVec3 normal = pxgNormalized(_normal);

        const PxgVec3 _point = closestA - normal * radius0;
        const PxgVec3 p = _point + positionOffset;
        const float pen = -radius0;
        outPointPen[0] = float4(p.x, p.y, p.z, pen);

        outNormal = normal;
        numContacts = 1;
    }
    else
    {
        if (inflatedSumSquared >= sqDist0)
        {
            const float parallelTolerance = 0.9998f;

            const PxgVec3 dir0 = (eps > a) ? pxgVec3(0.f, 0.f, 0.f) : (d0 * (1.f / sqrt(a)));
            const PxgVec3 dir1 = (eps > e) ? pxgVec3(0.f, 0.f, 0.f) : (d1 * (1.f / sqrt(e)));

            const float cosAngle = abs(pxgDot(dir0, dir1));
            if (cosAngle > parallelTolerance)
            {
                float tV0, tV1, tV2, tV3;
                pxgPcmDistancePointSegmentTValue22(s0, e0, s1, e1, s1, e1, s0, e0, tV0, tV1, tV2, tV3);

                if (tV0 >= 0.f && tV0 <= 1.f)
                {
                    const PxgVec3 projS1 = s0 + d0 * tV0;
                    const PxgVec3 v = projS1 - s1;
                    const float sqDist = pxgDot(v, v);

                    const float dist = sqrt(sqDist);
                    const float pen = dist - sumRadius;
                    const PxgVec3 normal = v / dist;
                    const PxgVec3 _p = projS1 - normal * radius0;
                    const PxgVec3 p = _p + positionOffset;
                    outPointPen[numContacts] = float4(p.x, p.y, p.z, pen);
                    outNormal = normal;

                    numContacts++;
                }
                if (tV1 >= 0.f && tV1 <= 1.f)
                {
                    const PxgVec3 projE1 = s0 + d0 * tV1;
                    const PxgVec3 v = projE1 - e1;
                    const float sqDist = pxgDot(v, v);

                    const float dist = sqrt(sqDist);
                    const float pen = dist - sumRadius;
                    const PxgVec3 normal = v / dist;
                    const PxgVec3 _p = projE1 - normal * radius0;
                    const PxgVec3 p = _p + positionOffset;

                    outPointPen[numContacts] = float4(p.x, p.y, p.z, pen);
                    outNormal = normal;

                    numContacts++;
                }

                if (numContacts < 2 && (tV2 >= 0.f && tV2 <= 1.f))
                {
                    const PxgVec3 projS0 = s1 + d1 * tV2;
                    const PxgVec3 v = s0 - projS0;
                    const float sqDist = pxgDot(v, v);

                    const float dist = sqrt(sqDist);
                    const float pen = dist - sumRadius;
                    const PxgVec3 normal = v / dist;
                    const PxgVec3 _p = s0 - normal * radius0;
                    const PxgVec3 p = _p + positionOffset;
                    outPointPen[numContacts] = float4(p.x, p.y, p.z, pen);
                    outNormal = normal;

                    numContacts++;
                }

                if (numContacts < 2 && (tV3 >= 0.f && tV3 <= 1.f))
                {
                    const PxgVec3 projE0 = s1 + d1 * tV3;
                    const PxgVec3 v = e0 - projE0;
                    const float sqDist = pxgDot(v, v);

                    const float dist = sqrt(sqDist);
                    const float pen = dist - sumRadius;
                    const PxgVec3 normal = v / dist;
                    const PxgVec3 _p = e0 - normal * radius0;
                    const PxgVec3 p = _p + positionOffset;

                    outPointPen[numContacts] = float4(p.x, p.y, p.z, pen);
                    outNormal = normal;

                    numContacts++;
                }
            }

            if (numContacts == 0)
            {
                const PxgVec3 normal = pxgNormalized(vv);

                const PxgVec3 _point = closestA - normal * radius0;
                const PxgVec3 p = _point + positionOffset;

                const float dist = sqrt(sqDist0);
                const float pen = dist - sumRadius;

                outPointPen[0] = float4(p.x, p.y, p.z, pen);
                outNormal = normal;

                numContacts = 1;
            }
        }
    }

    return numContacts;
}

// ---------------------------------------------------------------------------
// cudaSphere.cu

#if PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void sphereNphase_Kernel(
    uint numTests,
    float toleranceLength,
    uint cmInputs,
    uint cmOutputs,
    uint shapes,
    uint transformCache,
    uint contactDistance,
    uint materials,
    uint contactStream,
    uint patchStream,
    uint patchAndContactCounters,
    uint touchChangeFlags,
    uint patchChangeFlags,
    uint2 startContactPatches,
    uint2 startContactPoints,
    uint2 startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint globalThreadIndex = dispatchThreadId.x;

    if (globalThreadIndex >= numTests)
        return;

    const uint cmInAddr = cmInputs + globalThreadIndex * 16u;
    const uint shapeRef0 = pxgArenaU(cmInAddr + 0u);
    const uint shapeRef1 = pxgArenaU(cmInAddr + 4u);
    const uint transformCacheRef0 = pxgArenaU(cmInAddr + 8u);
    const uint transformCacheRef1 = pxgArenaU(cmInAddr + 12u);

    PxsCachedTransform transformCache0 = pxgArenaLdCachedTransform(transformCache + transformCacheRef0 * 32u);
    PxsCachedTransform transformCache1 = pxgArenaLdCachedTransform(transformCache + transformCacheRef1 * 32u);

    const float cDistance =
        pxgArenaF(contactDistance + transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + transformCacheRef1 * 4u);

    const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(shapes + shapeRef0 * 48u);
    const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(shapes + shapeRef1 * 48u);

    uint type0 = shape0.type;
    uint type1 = shape1.type;

    PxgVec3 scale0 = shape0.scale.scale;
    PxgVec3 scale1 = shape1.scale.scale;

    const bool flip = (type1 < type0);

    if (flip)
    {
        pxgSwapU32(type0, type1);
        pxgSwapVec3(scale0, scale1);
        pxgSwapCachedTransform(transformCache0, transformCache1);
    }

    const PxgTransform transform0 = transformCache0.transform;
    const PxgTransform transform1 = transformCache1.transform;

    const float sphereRadius = scale0.x;

    float4 pointPen[2];
    PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
    uint nbContacts = 0u;

    if (type0 == PXG_GEOMETRY_SPHERE)
    {
        if (type1 == PXG_GEOMETRY_SPHERE)
        {
            const float sphereRadius1 = scale1.x;
            nbContacts = pxgSphereSphere(transform0, transform1, sphereRadius, sphereRadius1, cDistance, pointPen[0], normal);
        }
        else if (type1 == PXG_GEOMETRY_PLANE)
        {
            nbContacts = pxgSpherePlane(transform0, transform1, sphereRadius, cDistance, pointPen[0], normal);
        }
        else if (type1 == PXG_GEOMETRY_CAPSULE)
        {
            const float capsuleRadius = scale1.y;
            const float halfHeight = scale1.x;
            nbContacts = pxgSphereCapsule(transform0, transform1, sphereRadius, capsuleRadius, halfHeight, cDistance, pointPen[0], normal);
        }
        else if (type1 == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 boxHalfExtents = scale1;
            nbContacts = pxgSphereBox(transform0, transform1, sphereRadius, boxHalfExtents, cDistance, pointPen[0], normal);
        }
    }
    else
    {
        const float capsuleRadius1 = scale1.y;
        const float capsuleHalfHeight1 = scale1.x;

        if (type0 == PXG_GEOMETRY_PLANE)
        {
            float t;
            nbContacts = pxgPlaneCapsule(transform0, transform1, capsuleRadius1, capsuleHalfHeight1, cDistance, pointPen, normal, t);
        }
        else if (type0 == PXG_GEOMETRY_CAPSULE)
        {
            const float capsuleRadius0 = scale0.y;
            const float halfHeight0 = scale0.x;
            float t0, t1;
            nbContacts = pxgCapsuleCapsule(transform0, transform1, capsuleRadius0, halfHeight0,
                capsuleRadius1, capsuleHalfHeight1, cDistance, pointPen, normal, t0, t1);
        }
    }

    if (nbContacts != 0u && flip)
        normal = -normal;

    const uint contactByteOffset = pxgSetContactPointAndForcePointersWgsl(cmOutputs, patchAndContactCounters,
        startContactPoints, startContactForces, contactBytesLimit, forceBytesLimit, globalThreadIndex, nbContacts);

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        for (uint i = 0u; i < nbContacts; ++i)
            pxgArenaStFloat4(contactStream + contactByteOffset + i * 16u, pointPen[i]);
    }

    const uint patchIndex = pxgRegisterContactPatchWgsl(cmOutputs, patchAndContactCounters, touchChangeFlags,
        patchChangeFlags, startContactPatches, patchBytesLimit, globalThreadIndex, nbContacts);

    pxgInsertIntoPatchStreamWgsl(materials, patchStream, shape0, shape1, patchIndex, normal, nbContacts);
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void sphereNphase_Kernel(
    uint numTests,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxsMaterialData* materials,
    uint8_t* contactStream,
    uint8_t* patchStream,
    PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags,
    uint* patchChangeFlags,
    uint8_t* startContactPatches,
    uint8_t* startContactPoints,
    uint8_t* startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint globalThreadIndex = dispatchThreadId.x;

    if (globalThreadIndex >= numTests)
        return;

    const PxgContactManagerInput contactInput = cmInputs[globalThreadIndex];

    const uint transformCacheRef0 = contactInput.transformCacheRef0;
    const uint transformCacheRef1 = contactInput.transformCacheRef1;

    PxsCachedTransform transformCache0 = transformCache[transformCacheRef0];
    PxsCachedTransform transformCache1 = transformCache[transformCacheRef1];

    const float cDistance = contactDistance[transformCacheRef0] + contactDistance[transformCacheRef1];

    const PxgShape shape0 = shapes[contactInput.shapeRef0];
    const PxgShape shape1 = shapes[contactInput.shapeRef1];

    uint type0 = shape0.type;
    uint type1 = shape1.type;

    PxgVec3 scale0 = shape0.scale.scale;
    PxgVec3 scale1 = shape1.scale.scale;

    const bool flip = (type1 < type0);

    if (flip)
    {
        pxgSwapU32(type0, type1);
        pxgSwapVec3(scale0, scale1);
        pxgSwapCachedTransform(transformCache0, transformCache1);
    }

    const PxgTransform transform0 = transformCache0.transform;
    const PxgTransform transform1 = transformCache1.transform;

    const float sphereRadius = scale0.x;

    float4 pointPen[2];
    PxgVec3 normal;
    uint nbContacts = 0;

    if (type0 == PXG_GEOMETRY_SPHERE)
    {
        if (type1 == PXG_GEOMETRY_SPHERE)
        {
            const float sphereRadius1 = scale1.x;
            nbContacts = pxgSphereSphere(transform0, transform1, sphereRadius, sphereRadius1, cDistance, pointPen[0], normal);
        }
        else if (type1 == PXG_GEOMETRY_PLANE)
        {
            nbContacts = pxgSpherePlane(transform0, transform1, sphereRadius, cDistance, pointPen[0], normal);
        }
        else if (type1 == PXG_GEOMETRY_CAPSULE)
        {
            const float capsuleRadius = scale1.y;
            const float halfHeight = scale1.x;
            nbContacts = pxgSphereCapsule(transform0, transform1, sphereRadius, capsuleRadius, halfHeight, cDistance, pointPen[0], normal);
        }
        else if (type1 == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 boxHalfExtents = scale1;
            nbContacts = pxgSphereBox(transform0, transform1, sphereRadius, boxHalfExtents, cDistance, pointPen[0], normal);
        }
    }
    else
    {
        const float capsuleRadius1 = scale1.y;
        const float capsuleHalfHeight1 = scale1.x;

        if (type0 == PXG_GEOMETRY_PLANE)
        {
            float t;
            nbContacts = pxgPlaneCapsule(transform0, transform1, capsuleRadius1, capsuleHalfHeight1, cDistance, pointPen, normal, t);
        }
        else if (type0 == PXG_GEOMETRY_CAPSULE)
        {
            const float capsuleRadius0 = scale0.y;
            const float halfHeight0 = scale0.x;
            float t0, t1;
            nbContacts = pxgCapsuleCapsule(transform0, transform1, capsuleRadius0, halfHeight0,
                capsuleRadius1, capsuleHalfHeight1, cDistance, pointPen, normal, t0, t1);
        }
    }

    if (nbContacts != 0u && flip)
        normal = -normal;

    const uint contactByteOffset = pxgSetContactPointAndForcePointers(cmOutputs, patchAndContactCounters,
        startContactPoints, startContactForces, contactBytesLimit, forceBytesLimit, globalThreadIndex, nbContacts);

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        float4* baseContactStream = (float4*)(contactStream + contactByteOffset);
        for (uint i = 0; i < nbContacts; ++i)
        {
            baseContactStream[i] = pointPen[i];
        }
    }

    const uint patchIndex = pxgRegisterContactPatch(cmOutputs, patchAndContactCounters, touchChangeFlags,
        patchChangeFlags, startContactPatches, patchBytesLimit, globalThreadIndex, nbContacts);

    pxgInsertIntoPatchStream(materials, patchStream, shape0, shape1, patchIndex, normal, nbContacts);
}
#endif

#endif
