// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Scalar math mirroring foundation/PxVec3.h, PxQuat.h, PxMat33.h and
// PxTransform.h. Expressions are kept in the same order as the host so the
// Slang CUDA target produces the same floating-point sequence.

#ifndef AVBD_SLANG_MATH_H
#define AVBD_SLANG_MATH_H

#include "abi.slang"

// ---------------------------------------------------------------------------
// AvbdVec3

AvbdVec3 avbdVec(float x, float y, float z)
{
    AvbdVec3 v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}

AvbdVec3 avbdVecZero()
{
    return avbdVec(0.0f, 0.0f, 0.0f);
}

AvbdVec3 avbdVecOne()
{
    return avbdVec(1.0f, 1.0f, 1.0f);
}

float avbdGet(AvbdVec3 v, uint i)
{
    return i == 0u ? v.x : (i == 1u ? v.y : v.z);
}

void avbdSet(inout AvbdVec3 v, uint i, float s)
{
    if (i == 0u) v.x = s;
    else if (i == 1u) v.y = s;
    else v.z = s;
}

AvbdVec3 operator+(AvbdVec3 a, AvbdVec3 b) { return avbdVec(a.x + b.x, a.y + b.y, a.z + b.z); }
AvbdVec3 operator-(AvbdVec3 a, AvbdVec3 b) { return avbdVec(a.x - b.x, a.y - b.y, a.z - b.z); }
AvbdVec3 operator-(AvbdVec3 a) { return avbdVec(-a.x, -a.y, -a.z); }
AvbdVec3 operator*(AvbdVec3 a, float s) { return avbdVec(a.x * s, a.y * s, a.z * s); }
AvbdVec3 operator*(float s, AvbdVec3 a) { return avbdVec(a.x * s, a.y * s, a.z * s); }
AvbdVec3 operator/(AvbdVec3 a, float s) { return avbdVec(a.x / s, a.y / s, a.z / s); }

void operator+=(inout AvbdVec3 a, AvbdVec3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
void operator-=(inout AvbdVec3 a, AvbdVec3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; }
void operator*=(inout AvbdVec3 a, float s) { a.x *= s; a.y *= s; a.z *= s; }

float avbdDot(AvbdVec3 a, AvbdVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

AvbdVec3 avbdCross(AvbdVec3 a, AvbdVec3 b)
{
    return avbdVec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

AvbdVec3 avbdMul(AvbdVec3 a, AvbdVec3 b) { return avbdVec(a.x * b.x, a.y * b.y, a.z * b.z); }

float avbdMagnitudeSquared(AvbdVec3 v) { return v.x * v.x + v.y * v.y + v.z * v.z; }

float avbdMagnitude(AvbdVec3 v) { return sqrt(avbdMagnitudeSquared(v)); }

// PxVec3::normalize() returns the magnitude and leaves a zero vector alone.
float avbdNormalize(inout AvbdVec3 v)
{
    const float mag = avbdMagnitude(v);
    if (mag != 0.0f)
    {
        const float inv = 1.0f / mag;
        v.x *= inv;
        v.y *= inv;
        v.z *= inv;
    }
    return mag;
}

bool avbdIsZero(AvbdVec3 v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; }

bool avbdVecIsFinite(AvbdVec3 v) { return isfinite(v.x) && isfinite(v.y) && isfinite(v.z); }

// ---------------------------------------------------------------------------
// AvbdQuat

AvbdQuat avbdQuat(float x, float y, float z, float w)
{
    AvbdQuat q;
    q.x = x;
    q.y = y;
    q.z = z;
    q.w = w;
    return q;
}

AvbdQuat avbdQuatIdentity() { return avbdQuat(0.0f, 0.0f, 0.0f, 1.0f); }

AvbdQuat operator+(AvbdQuat a, AvbdQuat b) { return avbdQuat(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
AvbdQuat operator-(AvbdQuat a, AvbdQuat b) { return avbdQuat(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
AvbdQuat operator-(AvbdQuat a) { return avbdQuat(-a.x, -a.y, -a.z, -a.w); }
AvbdQuat operator*(AvbdQuat a, float s) { return avbdQuat(a.x * s, a.y * s, a.z * s, a.w * s); }

// PxQuatT::operator*(const PxQuatT&) - Hamilton product.
AvbdQuat operator*(AvbdQuat a, AvbdQuat b)
{
    return avbdQuat(
        a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z,
        a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
        a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

float avbdQuatMagnitudeSquared(AvbdQuat q) { return q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w; }

AvbdQuat avbdQuatConjugate(AvbdQuat q) { return avbdQuat(-q.x, -q.y, -q.z, q.w); }

AvbdQuat avbdQuatNormalized(AvbdQuat q)
{
    const float s = 1.0f / sqrt(avbdQuatMagnitudeSquared(q));
    return avbdQuat(q.x * s, q.y * s, q.z * s, q.w * s);
}

// PxQuatT::normalize() returns the magnitude and leaves a zero quat alone.
float avbdQuatNormalize(inout AvbdQuat q)
{
    const float mag = sqrt(avbdQuatMagnitudeSquared(q));
    if (mag != 0.0f)
    {
        const float inv = 1.0f / mag;
        q.x *= inv;
        q.y *= inv;
        q.z *= inv;
        q.w *= inv;
    }
    return mag;
}

AvbdVec3 avbdQuatRotate(AvbdQuat q, AvbdVec3 v)
{
    const float vx = 2.0f * v.x;
    const float vy = 2.0f * v.y;
    const float vz = 2.0f * v.z;
    const float w2 = q.w * q.w - 0.5f;
    const float dot2 = q.x * vx + q.y * vy + q.z * vz;
    return avbdVec(
        vx * w2 + (q.y * vz - q.z * vy) * q.w + q.x * dot2,
        vy * w2 + (q.z * vx - q.x * vz) * q.w + q.y * dot2,
        vz * w2 + (q.x * vy - q.y * vx) * q.w + q.z * dot2);
}

AvbdVec3 avbdQuatRotateInv(AvbdQuat q, AvbdVec3 v)
{
    const float vx = 2.0f * v.x;
    const float vy = 2.0f * v.y;
    const float vz = 2.0f * v.z;
    const float w2 = q.w * q.w - 0.5f;
    const float dot2 = q.x * vx + q.y * vy + q.z * vz;
    return avbdVec(
        vx * w2 - (q.y * vz - q.z * vy) * q.w + q.x * dot2,
        vy * w2 - (q.z * vx - q.x * vz) * q.w + q.y * dot2,
        vz * w2 - (q.x * vy - q.y * vx) * q.w + q.z * dot2);
}

// ---------------------------------------------------------------------------
// AvbdMat33. columnN is the N-th basis vector, matching PxMat33T.

AvbdMat33 avbdMat33(AvbdVec3 c0, AvbdVec3 c1, AvbdVec3 c2)
{
    AvbdMat33 m;
    m.column0 = c0;
    m.column1 = c1;
    m.column2 = c2;
    return m;
}

AvbdMat33 avbdMat33Zero()
{
    return avbdMat33(avbdVecZero(), avbdVecZero(), avbdVecZero());
}

AvbdMat33 avbdMat33Diagonal(AvbdVec3 d)
{
    return avbdMat33(avbdVec(d.x, 0.0f, 0.0f), avbdVec(0.0f, d.y, 0.0f), avbdVec(0.0f, 0.0f, d.z));
}

AvbdVec3 avbdMat33Column(AvbdMat33 m, uint i)
{
    return i == 0u ? m.column0 : (i == 1u ? m.column1 : m.column2);
}

// Mathematical element (row, col): PxMat33T::operator()(row, col) == (*this)[col][row].
float avbdMat33Element(AvbdMat33 m, uint row, uint col)
{
    return avbdGet(avbdMat33Column(m, col), row);
}

void avbdMat33SetColumn(inout AvbdMat33 m, uint i, AvbdVec3 v)
{
    if (i == 0u) m.column0 = v;
    else if (i == 1u) m.column1 = v;
    else m.column2 = v;
}

void avbdMat33SetElement(inout AvbdMat33 m, uint row, uint col, float s)
{
    AvbdVec3 c = avbdMat33Column(m, col);
    avbdSet(c, row, s);
    avbdMat33SetColumn(m, col, c);
}

AvbdVec3 avbdMat33Transform(AvbdMat33 m, AvbdVec3 v)
{
    return m.column0 * v.x + m.column1 * v.y + m.column2 * v.z;
}

AvbdMat33 avbdMat33Transpose(AvbdMat33 m)
{
    return avbdMat33(
        avbdVec(m.column0.x, m.column1.x, m.column2.x),
        avbdVec(m.column0.y, m.column1.y, m.column2.y),
        avbdVec(m.column0.z, m.column1.z, m.column2.z));
}

AvbdMat33 avbdMat33Multiply(AvbdMat33 a, AvbdMat33 b)
{
    return avbdMat33(
        avbdMat33Transform(a, b.column0),
        avbdMat33Transform(a, b.column1),
        avbdMat33Transform(a, b.column2));
}

AvbdMat33 avbdMat33Scale(AvbdMat33 m, float s)
{
    return avbdMat33(m.column0 * s, m.column1 * s, m.column2 * s);
}

// PxMat33T(const PxQuatT&)
AvbdMat33 avbdMat33FromQuat(AvbdQuat q)
{
    const float x = q.x;
    const float y = q.y;
    const float z = q.z;
    const float w = q.w;

    const float x2 = x + x;
    const float y2 = y + y;
    const float z2 = z + z;

    const float xx = x2 * x;
    const float yy = y2 * y;
    const float zz = z2 * z;

    const float xy = x2 * y;
    const float xz = x2 * z;
    const float xw = x2 * w;

    const float yz = y2 * z;
    const float yw = y2 * w;
    const float zw = z2 * w;

    return avbdMat33(
        avbdVec(1.0f - yy - zz, xy + zw, xz - yw),
        avbdVec(xy - zw, 1.0f - xx - zz, yz + xw),
        avbdVec(xz + yw, yz - xw, 1.0f - xx - yy));
}

bool avbdMat33IsFinite(AvbdMat33 m)
{
    return avbdVecIsFinite(m.column0) && avbdVecIsFinite(m.column1) && avbdVecIsFinite(m.column2);
}

// ---------------------------------------------------------------------------
// AvbdTransform

AvbdVec3 avbdTransformPoint(AvbdTransform t, AvbdVec3 v)
{
    return avbdQuatRotate(t.q, v) + t.p;
}

AvbdVec3 avbdTransformRotate(AvbdTransform t, AvbdVec3 v)
{
    return avbdQuatRotate(t.q, v);
}

AvbdVec3 avbdTransformRotateInv(AvbdTransform t, AvbdVec3 v)
{
    return avbdQuatRotateInv(t.q, v);
}

AvbdTransform avbdTransform(AvbdVec3 p, AvbdQuat q)
{
    AvbdTransform t;
    t.q = q;
    t.p = p;
    return t;
}

bool avbdTransformIsFinite(AvbdTransform t)
{
    return avbdVecIsFinite(t.p) && isfinite(t.q.x) && isfinite(t.q.y) && isfinite(t.q.z) && isfinite(t.q.w);
}

#endif
