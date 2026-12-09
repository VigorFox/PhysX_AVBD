// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Device mirrors for the shared solver / articulation / simulation
// descriptors.
//
// The layouts are copied verbatim from
// `physx/source/gpuarticulation/slang/pxg_articulation.slang`, where they are
// already verified against the host headers by that module's ABI gate. Keeping
// one copy of the layout is the point: re-deriving it here would drift.
//
// Portability notes (see gpudevice/slang/README.md):
//   * `bool` members are `uint8_t`.
//   * Structs that hold arrays of device pointers are never passed by value
//     (SPIR-V error[E58003]); kernels take `T*` instead.

#ifndef PXG_SC_DESCS_SLANG_H
#define PXG_SC_DESCS_SLANG_H

#include "../../gpudevice/slang/pxg_shared_types.slang"
static const uint PXG_ARTI_WARP_SIZE = 32u;
static const uint PXG_ARTI_LOG2_WARP_SIZE = 5u;
static const uint PXG_ARTI_FULL_MASK = 0xffffffffu;
static const uint PXG_ARTI_MAX_DOF = 6u;
static const uint PXG_ARTI_TENDON_MAX_SIZE = 64u;
static const float PXG_ARTI_MAX_F32 = 3.402823466e+38f;
static const float PXG_ARTI_PI = 3.14159265358979323846f;
static const float PXG_ARTI_TWO_PI = 6.28318530717958647692f;
static const float PXG_ARTI_MIN_RESPONSE = 1e-12f;
static const float PXG_ARTI_EPS_F32 = 1.192092896e-07f;
static const uint PXG_ARTI_INVALID_INDEX = 0xffffffffu;
static const uint PXG_ARTI_INVALID_NODE = 0xffffffffu;

// PxArticulationJointType
static const uint PXG_ARTI_JOINT_FIX = 0u;
static const uint PXG_ARTI_JOINT_PRISMATIC = 1u;
static const uint PXG_ARTI_JOINT_REVOLUTE = 2u;
static const uint PXG_ARTI_JOINT_REVOLUTE_UNWRAPPED = 3u;
static const uint PXG_ARTI_JOINT_SPHERICAL = 4u;
static const uint PXG_ARTI_JOINT_UNDEFINED = 5u;

// PxArticulationMotion
static const uint PXG_ARTI_MOTION_LOCKED = 0u;
static const uint PXG_ARTI_MOTION_LIMITED = 1u;
static const uint PXG_ARTI_MOTION_FREE = 2u;

// PxArticulationDriveType
static const uint PXG_ARTI_DRIVE_FORCE = 0u;
static const uint PXG_ARTI_DRIVE_ACCELERATION = 1u;
static const uint PXG_ARTI_DRIVE_NONE = 2u;

// PxArticulationFlag
static const uint PXG_ARTI_FIX_BASE = 1u;
static const uint PXG_ARTI_DRIVE_LIMITS_ARE_FORCES = 2u;
static const uint PXG_ARTI_DISABLE_SELF_COLLISION = 4u;

// PxgArtiStateDirtyFlag
static const uint PXG_ARTI_VEL_DIRTY = 1u;
static const uint PXG_ARTI_HAS_IMPULSES = 2u;

// PxArticulationAxis
static const uint PXG_ARTI_AXIS_TWIST = 0u;
static const uint PXG_ARTI_AXIS_SWING1 = 1u;
static const uint PXG_ARTI_AXIS_SWING2 = 2u;
static const uint PXG_ARTI_AXIS_X = 3u;
static const uint PXG_ARTI_AXIS_Y = 4u;
static const uint PXG_ARTI_AXIS_Z = 5u;
static const uint PXG_ARTI_AXIS_COUNT = 6u;

// PxArticulationGPUAPIReadType / WriteType. The reference switches on the
// enum; the ordinal values are the ABI.
static const uint PXG_ARTI_READ_JOINT_POSITION = 0u;
static const uint PXG_ARTI_READ_JOINT_VELOCITY = 1u;
static const uint PXG_ARTI_READ_JOINT_ACCELERATION = 2u;
static const uint PXG_ARTI_READ_JOINT_FORCE = 3u;
static const uint PXG_ARTI_READ_JOINT_TARGET_VELOCITY = 4u;
static const uint PXG_ARTI_READ_JOINT_TARGET_POSITION = 5u;
static const uint PXG_ARTI_READ_ROOT_GLOBAL_POSE = 6u;
static const uint PXG_ARTI_READ_ROOT_LINEAR_VELOCITY = 7u;
static const uint PXG_ARTI_READ_ROOT_ANGULAR_VELOCITY = 8u;
static const uint PXG_ARTI_READ_LINK_GLOBAL_POSE = 9u;
static const uint PXG_ARTI_READ_LINK_LINEAR_VELOCITY = 10u;
static const uint PXG_ARTI_READ_LINK_ANGULAR_VELOCITY = 11u;
static const uint PXG_ARTI_READ_LINK_LINEAR_ACCELERATION = 12u;
static const uint PXG_ARTI_READ_LINK_ANGULAR_ACCELERATION = 13u;
static const uint PXG_ARTI_READ_LINK_INCOMING_JOINT_FORCE = 14u;
static const uint PXG_ARTI_READ_FIXED_TENDON = 15u;
static const uint PXG_ARTI_READ_FIXED_TENDON_JOINT = 16u;
static const uint PXG_ARTI_READ_SPATIAL_TENDON = 17u;
static const uint PXG_ARTI_READ_SPATIAL_TENDON_ATTACHMENT = 18u;

static const uint PXG_ARTI_WRITE_JOINT_POSITION = 0u;
static const uint PXG_ARTI_WRITE_JOINT_VELOCITY = 1u;
static const uint PXG_ARTI_WRITE_JOINT_FORCE = 2u;
static const uint PXG_ARTI_WRITE_JOINT_TARGET_VELOCITY = 3u;
static const uint PXG_ARTI_WRITE_JOINT_TARGET_POSITION = 4u;
static const uint PXG_ARTI_WRITE_ROOT_GLOBAL_POSE = 5u;
static const uint PXG_ARTI_WRITE_ROOT_LINEAR_VELOCITY = 6u;
static const uint PXG_ARTI_WRITE_ROOT_ANGULAR_VELOCITY = 7u;
static const uint PXG_ARTI_WRITE_LINK_FORCE = 8u;
static const uint PXG_ARTI_WRITE_LINK_TORQUE = 9u;
static const uint PXG_ARTI_WRITE_FIXED_TENDON = 10u;
static const uint PXG_ARTI_WRITE_FIXED_TENDON_JOINT = 11u;
static const uint PXG_ARTI_WRITE_SPATIAL_TENDON = 12u;
static const uint PXG_ARTI_WRITE_SPATIAL_TENDON_ATTACHMENT = 13u;

// ArticulationDirtyFlag (DyFeatherstoneArticulation.h). The bit order is
// load-bearing: the host publishes these flags through the dirty-list stream.
static const uint PXG_ARTI_DIRTY_JOINTS = 1u << 0;
static const uint PXG_ARTI_DIRTY_POSITIONS = 1u << 1;
static const uint PXG_ARTI_DIRTY_VELOCITIES = 1u << 2;
static const uint PXG_ARTI_DIRTY_FORCES = 1u << 3;
static const uint PXG_ARTI_DIRTY_ROOT_TRANSFORM = 1u << 4;
static const uint PXG_ARTI_DIRTY_ROOT_VELOCITIES = 1u << 5;
static const uint PXG_ARTI_DIRTY_LINKS = 1u << 6;
static const uint PXG_ARTI_IN_DIRTY_LIST = 1u << 7;
static const uint PXG_ARTI_DIRTY_WAKECOUNTER = 1u << 8;
static const uint PXG_ARTI_DIRTY_EXT_ACCEL = 1u << 9;
static const uint PXG_ARTI_DIRTY_LINK_FORCE = 1u << 10;
static const uint PXG_ARTI_DIRTY_LINK_TORQUE = 1u << 11;
static const uint PXG_ARTI_DIRTY_JOINT_TARGET_VEL = 1u << 12;
static const uint PXG_ARTI_DIRTY_JOINT_TARGET_POS = 1u << 13;
static const uint PXG_ARTI_DIRTY_SPATIAL_TENDON = 1u << 14;
static const uint PXG_ARTI_DIRTY_SPATIAL_TENDON_ATTACHMENT = 1u << 15;
static const uint PXG_ARTI_DIRTY_FIXED_TENDON = 1u << 16;
static const uint PXG_ARTI_DIRTY_FIXED_TENDON_JOINT = 1u << 17;
static const uint PXG_ARTI_DIRTY_MIMIC_JOINT = 1u << 18;
static const uint PXG_ARTI_DIRTY_USER_FLAGS = 1u << 19;
static const uint PXG_ARTI_NEEDS_KINEMATIC_UPDATE = 1u << 20;
static const uint PXG_ARTI_DIRTY_ALL = (1u << 21) - 1u;

// PxsRigidBody sleep flags
static const uint PXG_ARTI_ACTIVATE_THIS_FRAME = 1u << 24;
static const uint PXG_ARTI_DEACTIVATE_THIS_FRAME = 1u << 25;

// PxgSolverConstraintDesc::PxgConstraintType
static const uint PXG_CONSTRAINT_1D = 0u;
static const uint PXG_CONSTRAINT_CONTACT = 1u;
static const uint PXG_CONSTRAINT_ARTICULATION_1D = 2u;
static const uint PXG_CONSTRAINT_ARTICULATION_CONTACT = 3u;

// PxgArticulationCoreKernelBlockDim
static const uint PXG_ARTI_BLOCK_COMPUTE_STATIC_CONTACT_CONSTRAINT_COUNT = 512u;

// ---------------------------------------------------------------------------
// PxgMat33 helpers. PxMat33 is column major: m.columnN[component].

PxgMat33 pxgMat33Zero()
{
    return pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
}

PxgMat33 pxgMat33Scale(PxgMat33 m, float s)
{
    return pxgMat33(m.column0 * s, m.column1 * s, m.column2 * s);
}

PxgMat33 pxgMat33Add(PxgMat33 a, PxgMat33 b)
{
    return pxgMat33(a.column0 + b.column0, a.column1 + b.column1, a.column2 + b.column2);
}

PxgMat33 pxgMat33Sub(PxgMat33 a, PxgMat33 b)
{
    return pxgMat33(a.column0 - b.column0, a.column1 - b.column1, a.column2 - b.column2);
}

PxgMat33 pxgMat33Neg(PxgMat33 a)
{
    return pxgMat33(-a.column0, -a.column1, -a.column2);
}

PxgMat33 pxgMat33Diagonal(PxgVec3 d)
{
    return pxgMat33(pxgVec3(d.x, 0.0f, 0.0f), pxgVec3(0.0f, d.y, 0.0f), pxgVec3(0.0f, 0.0f, d.z));
}

float pxgMat33Get(PxgMat33 m, uint col, uint row)
{
    if (col == 0u) return pxgGet(m.column0, row);
    if (col == 1u) return pxgGet(m.column1, row);
    return pxgGet(m.column2, row);
}

void pxgMat33Set(inout PxgMat33 m, uint col, uint row, float v)
{
    if (col == 0u) pxgSet(m.column0, row, v);
    else if (col == 1u) pxgSet(m.column1, row, v);
    else pxgSet(m.column2, row, v);
}

// PxMat33::transformTranspose(v) == transpose(m) * v
PxgVec3 pxgMat33TransformTranspose(PxgMat33 m, PxgVec3 v)
{
    return pxgVec3(pxgDot(m.column0, v), pxgDot(m.column1, v), pxgDot(m.column2, v));
}

// PxMat33::getInverse(). Matches PxMat33T::getInverse().
PxgMat33 pxgMat33Inverse(PxgMat33 m)
{
    const PxgVec3 c0 = m.column0;
    const PxgVec3 c1 = m.column1;
    const PxgVec3 c2 = m.column2;

    const PxgVec3 c12 = pxgCross(c1, c2);
    const PxgVec3 c20 = pxgCross(c2, c0);
    const PxgVec3 c01 = pxgCross(c0, c1);

    const float det = pxgDot(c0, c12);
    const float invDet = 1.0f / det;

    PxgMat33 r;
    r.column0 = c12 * invDet;
    r.column1 = c20 * invDet;
    r.column2 = c01 * invDet;
    return r;
}

// PxMat33::invertSym33() as used by PxSpatialMatrix::invertInertia.
PxgMat33 pxgInvertSym33(PxgMat33 in)
{
    const PxgVec3 v0 = pxgCross(in.column1, in.column2);
    const PxgVec3 v1 = pxgCross(in.column2, in.column0);
    const PxgVec3 v2 = pxgCross(in.column0, in.column1);

    const float det = pxgDot(v0, in.column0);
    if (det != 0.0f)
    {
        const float recipDet = 1.0f / det;
        return pxgMat33(
            v0 * recipDet,
            pxgVec3(v0.y, v1.y, v1.z) * recipDet,
            pxgVec3(v0.z, v1.z, v2.z) * recipDet);
    }
    return pxgMat33Identity();
}

// ---------------------------------------------------------------------------
// PxgQuat helpers.

float pxgQuatDot(PxgQuat a, PxgQuat b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

PxgVec3 pxgQuatGetImaginaryPart(PxgQuat q)
{
    return pxgVec3(q.x, q.y, q.z);
}

PxgQuat pxgQuatFromAxisAngle(float angleRadians, PxgVec3 axis)
{
    const float s = sin(0.5f * angleRadians);
    return pxgQuat(s * axis.x, s * axis.y, s * axis.z, cos(0.5f * angleRadians));
}

PxgQuat pxgQuatIdentity()
{
    return pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
}

// PxExp(PxVec3)
PxgQuat pxgQuatExp(PxgVec3 v)
{
    const float m = pxgMagnitudeSquared(v);
    if (m < 1e-24f)
        return pxgQuatIdentity();
    const float a = sqrt(m);
    const float s = sin(0.5f * a) / a;
    return pxgQuat(v.x * s, v.y * s, v.z * s, cos(0.5f * a));
}

// ---------------------------------------------------------------------------
// PxgTransform helpers.

PxgTransform pxgTransformIdentity()
{
    return pxgTransform(pxgQuatIdentity(), pxgVec3Zero());
}

PxgTransform pxgTransform(PxgQuat q, PxgVec3 p)
{
    PxgTransform t;
    t.q = q;
    t.p = p;
    return t;
}

PxgTransform pxgTransformMul(PxgTransform a, PxgTransform b)
{
    return pxgTransform(a.q * b.q, a.p + pxgQuatRotate(a.q, b.p));
}

PxgTransform pxgTransformInverse(PxgTransform t)
{
    const PxgQuat invQ = pxgQuatConjugate(t.q);
    return pxgTransform(invQ, pxgQuatRotate(invQ, -t.p));
}

PxgVec3 pxgTransformTransformPoint(PxgTransform t, PxgVec3 v)
{
    return pxgQuatRotate(t.q, v) + t.p;
}

// ---------------------------------------------------------------------------
// Cm::UnAlignedSpatialVector mirror.

struct PxgSpatialVector
{
    PxgVec3 top;
    PxgVec3 bottom;
};

PxgSpatialVector pxgSpatialVector(PxgVec3 top, PxgVec3 bottom)
{
    PxgSpatialVector v;
    v.top = top;
    v.bottom = bottom;
    return v;
}

PxgSpatialVector pxgSpatialVectorZero()
{
    return pxgSpatialVector(pxgVec3Zero(), pxgVec3Zero());
}

PxgSpatialVector operator+(PxgSpatialVector a, PxgSpatialVector b)
{
    return pxgSpatialVector(a.top + b.top, a.bottom + b.bottom);
}

PxgSpatialVector operator-(PxgSpatialVector a, PxgSpatialVector b)
{
    return pxgSpatialVector(a.top - b.top, a.bottom - b.bottom);
}

PxgSpatialVector operator-(PxgSpatialVector a)
{
    return pxgSpatialVector(-a.top, -a.bottom);
}

PxgSpatialVector operator*(PxgSpatialVector a, float s)
{
    return pxgSpatialVector(a.top * s, a.bottom * s);
}

void operator+=(inout PxgSpatialVector a, PxgSpatialVector b)
{
    a.top += b.top;
    a.bottom += b.bottom;
}

void operator-=(inout PxgSpatialVector a, PxgSpatialVector b)
{
    a.top -= b.top;
    a.bottom -= b.bottom;
}

void operator*=(inout PxgSpatialVector a, float s)
{
    a.top *= s;
    a.bottom *= s;
}

float pxgSpatialVectorInnerProduct(PxgSpatialVector a, PxgSpatialVector b)
{
    return pxgDot(a.top, b.top) + pxgDot(a.bottom, b.bottom);
}

PxgSpatialVector pxgSpatialVectorMultiply(PxgSpatialVector a, PxgSpatialVector b)
{
    return pxgSpatialVector(pxgMul(a.top, b.top), pxgMul(a.bottom, b.bottom));
}

float pxgSpatialVectorGet(PxgSpatialVector v, uint i)
{
    if (i < 3u) return pxgGet(v.top, i);
    return pxgGet(v.bottom, i - 3u);
}

void pxgSpatialVectorSet(inout PxgSpatialVector v, uint i, float s)
{
    if (i < 3u) pxgSet(v.top, i, s);
    else pxgSet(v.bottom, i - 3u, s);
}

// FeatherstoneArticulation::translateSpatialVector
PxgSpatialVector pxgTranslateSpatialVector(PxgVec3 offset, PxgSpatialVector v)
{
    return pxgSpatialVector(v.top, v.bottom + pxgCross(offset, v.top));
}

void pxgTranslateSpatialVectorInPlace(PxgVec3 offset, inout PxgSpatialVector v)
{
    v.bottom += pxgCross(offset, v.top);
}

// Cm::UnAlignedSpatialVector::rotate(const PxTransform&)
PxgSpatialVector pxgSpatialVectorRotate(PxgSpatialVector v, PxgTransform t)
{
    return pxgSpatialVector(pxgQuatRotate(t.q, v.top), pxgQuatRotate(t.q, v.bottom));
}

// ---------------------------------------------------------------------------
// PxSpatialMatrix mirror: 6x6, column-major.

struct PxgSpatialMatrix
{
    float column[6][6];
};

PxgSpatialVector pxgSpatialMatrixMul(PxgSpatialMatrix m, PxgSpatialVector s)
{
    float st[6];
    st[0] = s.top.x; st[1] = s.top.y; st[2] = s.top.z;
    st[3] = s.bottom.x; st[4] = s.bottom.y; st[5] = s.bottom.z;

    float result[6];
    for (uint i = 0u; i < 6u; ++i)
    {
        result[i] = 0.0f;
        for (uint j = 0u; j < 6u; ++j)
            result[i] += m.column[j][i] * st[j];
    }

    return pxgSpatialVector(pxgVec3(result[0], result[1], result[2]),
        pxgVec3(result[3], result[4], result[5]));
}

PxgSpatialMatrix pxgSpatialMatrixZero()
{
    PxgSpatialMatrix m;
    for (uint i = 0u; i < 6u; ++i)
        for (uint j = 0u; j < 6u; ++j)
            m.column[i][j] = 0.0f;
    return m;
}

PxgMat33 pxgSpatialMatrixTopLeft(PxgSpatialMatrix m)
{
    return pxgMat33(
        pxgVec3(m.column[0][0], m.column[0][1], m.column[0][2]),
        pxgVec3(m.column[1][0], m.column[1][1], m.column[1][2]),
        pxgVec3(m.column[2][0], m.column[2][1], m.column[2][2]));
}

// PxSpatialMatrix::invertInertia()
PxgSpatialMatrix pxgSpatialMatrixInvertInertia(PxgSpatialMatrix in)
{
    PxgMat33 aa = pxgMat33(
        pxgVec3(in.column[0][3], in.column[0][4], in.column[0][5]),
        pxgVec3(in.column[1][3], in.column[1][4], in.column[1][5]),
        pxgVec3(in.column[2][3], in.column[2][4], in.column[2][5]));

    PxgMat33 ll = pxgMat33(
        pxgVec3(in.column[3][0], in.column[3][1], in.column[3][2]),
        pxgVec3(in.column[4][0], in.column[4][1], in.column[4][2]),
        pxgVec3(in.column[5][0], in.column[5][1], in.column[5][2]));

    PxgMat33 la = pxgMat33(
        pxgVec3(in.column[0][0], in.column[0][1], in.column[0][2]),
        pxgVec3(in.column[1][0], in.column[1][1], in.column[1][2]),
        pxgVec3(in.column[2][0], in.column[2][1], in.column[2][2]));

    aa = pxgMat33Scale(pxgMat33Add(aa, pxgMat33Transpose(aa)), 0.5f);
    ll = pxgMat33Scale(pxgMat33Add(ll, pxgMat33Transpose(ll)), 0.5f);

    const PxgMat33 AAInv = pxgInvertSym33(aa);

    const PxgMat33 z = pxgMat33Neg(pxgMat33Multiply(la, AAInv));
    const PxgMat33 S = pxgMat33Add(ll, pxgMat33Multiply(z, pxgMat33Transpose(la)));

    const PxgMat33 LL = pxgInvertSym33(S);

    const PxgMat33 LA = pxgMat33Multiply(LL, z);
    const PxgMat33 AA = pxgMat33Add(AAInv, pxgMat33Multiply(pxgMat33Transpose(z), LA));

    PxgSpatialMatrix result = pxgSpatialMatrixZero();
    const PxgMat33 topleft = pxgMat33Transpose(LA);

    for (uint i = 0u; i < 3u; ++i)
    {
        for (uint j = 0u; j < 3u; ++j)
        {
            result.column[i][j] = pxgMat33Get(topleft, i, j);
            result.column[i][j + 3u] = pxgMat33Get(LL, i, j);
            result.column[i + 3u][j] = pxgMat33Get(AA, i, j);
            result.column[i + 3u][j + 3u] = pxgMat33Get(LA, i, j);
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Dy::SpatialMatrix mirror (bottomRight is the transpose of topLeft).

struct PxgDySpatialMatrix
{
    PxgMat33 topLeft;
    PxgMat33 topRight;
    PxgMat33 bottomLeft;
    uint padding;
};

PxgDySpatialMatrix pxgDySpatialMatrix(PxgMat33 topLeft, PxgMat33 topRight, PxgMat33 bottomLeft)
{
    PxgDySpatialMatrix m;
    m.topLeft = topLeft;
    m.topRight = topRight;
    m.bottomLeft = bottomLeft;
    m.padding = 0u;
    return m;
}

PxgDySpatialMatrix pxgDySpatialMatrixZero()
{
    return pxgDySpatialMatrix(pxgMat33Zero(), pxgMat33Zero(), pxgMat33Zero());
}

PxgMat33 pxgDySpatialMatrixBottomRight(PxgDySpatialMatrix m)
{
    return pxgMat33Transpose(m.topLeft);
}

PxgSpatialVector pxgDySpatialMatrixMul(PxgDySpatialMatrix m, PxgSpatialVector s)
{
    const PxgVec3 top = pxgMat33Transform(m.topLeft, s.top) + pxgMat33Transform(m.topRight, s.bottom);
    const PxgVec3 bottom = pxgMat33Transform(m.bottomLeft, s.top) + pxgMat33TransformTranspose(m.topLeft, s.bottom);
    return pxgSpatialVector(top, bottom);
}

PxgDySpatialMatrix pxgDySpatialMatrixAdd(PxgDySpatialMatrix a, PxgDySpatialMatrix b)
{
    return pxgDySpatialMatrix(pxgMat33Add(a.topLeft, b.topLeft),
        pxgMat33Add(a.topRight, b.topRight),
        pxgMat33Add(a.bottomLeft, b.bottomLeft));
}

PxgDySpatialMatrix pxgDySpatialMatrixSub(PxgDySpatialMatrix a, PxgDySpatialMatrix b)
{
    return pxgDySpatialMatrix(pxgMat33Sub(a.topLeft, b.topLeft),
        pxgMat33Sub(a.topRight, b.topRight),
        pxgMat33Sub(a.bottomLeft, b.bottomLeft));
}

PxgDySpatialMatrix pxgDySpatialMatrixNeg(PxgDySpatialMatrix a)
{
    return pxgDySpatialMatrix(pxgMat33Neg(a.topLeft), pxgMat33Neg(a.topRight), pxgMat33Neg(a.bottomLeft));
}

PxgDySpatialMatrix pxgDySpatialMatrixInvertInertia(PxgDySpatialMatrix m)
{
    PxgSpatialMatrix tmp = pxgSpatialMatrixZero();
    for (uint i = 0u; i < 3u; ++i)
    {
        for (uint j = 0u; j < 3u; ++j)
        {
            tmp.column[i][j] = pxgMat33Get(m.topLeft, i, j);
            tmp.column[i][j + 3u] = pxgMat33Get(m.bottomLeft, i, j);
            tmp.column[i + 3u][j] = pxgMat33Get(m.topRight, i, j);
        }
    }
    const PxgSpatialMatrix inv = pxgSpatialMatrixInvertInertia(tmp);

    PxgDySpatialMatrix r;
    r.topLeft = pxgSpatialMatrixTopLeft(inv);
    r.topRight = pxgMat33(
        pxgVec3(inv.column[3][0], inv.column[3][1], inv.column[3][2]),
        pxgVec3(inv.column[4][0], inv.column[4][1], inv.column[4][2]),
        pxgVec3(inv.column[5][0], inv.column[5][1], inv.column[5][2]));
    r.bottomLeft = pxgMat33(
        pxgVec3(inv.column[0][3], inv.column[0][4], inv.column[0][5]),
        pxgVec3(inv.column[1][3], inv.column[1][4], inv.column[1][5]),
        pxgVec3(inv.column[2][3], inv.column[2][4], inv.column[2][5]));
    r.padding = 0u;
    return r;
}

// Dy::SpatialMatrix::constructSpatialMatrix(columns[6])
PxgDySpatialMatrix pxgDySpatialMatrixFromColumns(PxgSpatialVector columns[6])
{
    PxgMat33 topLeft = pxgMat33Zero();
    PxgMat33 topRight = pxgMat33Zero();
    PxgMat33 bottomLeft = pxgMat33Zero();

    for (uint j = 0u; j < 3u; ++j)
    {
        const PxgVec3 c = columns[j].top;
        pxgMat33Set(topLeft, j, 0u, c.x);
        pxgMat33Set(topLeft, j, 1u, c.y);
        pxgMat33Set(topLeft, j, 2u, c.z);
        const PxgVec3 d = columns[j].bottom;
        pxgMat33Set(bottomLeft, j, 0u, d.x);
        pxgMat33Set(bottomLeft, j, 1u, d.y);
        pxgMat33Set(bottomLeft, j, 2u, d.z);
    }
    for (uint j = 0u; j < 3u; ++j)
    {
        const PxgVec3 c = columns[j + 3u].top;
        pxgMat33Set(topRight, j, 0u, c.x);
        pxgMat33Set(topRight, j, 1u, c.y);
        pxgMat33Set(topRight, j, 2u, c.z);
    }
    return pxgDySpatialMatrix(topLeft, topRight, bottomLeft);
}

// ---------------------------------------------------------------------------
// Cm::transformInertiaTensor
void pxgTransformInertiaTensor(PxgVec3 localInertia, PxgMat33 rot, out PxgMat33 inertia)
{
    const PxgMat33 R = rot;
    const PxgMat33 D = pxgMat33Diagonal(localInertia);
    const PxgMat33 Rt = pxgMat33Transpose(R);
    inertia = pxgMat33Multiply(pxgMat33Multiply(R, D), Rt);
}

// ---------------------------------------------------------------------------
// PxQuat helpers used by the joint code.

// PxQuat::getNormalized() returns a normalised copy.
PxgQuat pxgQuatGetNormalized(PxgQuat q)
{
    PxgQuat r = q;
    pxgQuatNormalize(r);
    return r;
}

// ---------------------------------------------------------------------------
// Warp helpers.

uint pxgArtiWarpScanExclusive(uint mask, uint threadIndexInWarp)
{
    return countbits(mask & ((1u << threadIndexInWarp) - 1u));
}

uint pxgArtiLowestSetBit(uint64_t val)
{
    return val == 0ull ? 0u : uint(firstbitlow(val));
}

uint pxgArtiHighestSetBit(uint64_t val)
{
    // 63 - __clzll(val) == firstbithigh(val)
    return uint(firstbithigh(val));
}

uint pxgArtiPopcll(uint64_t v)
{
    return countbits(v);
}

// ---------------------------------------------------------------------------
// PxVec3 / PxQuat / PxTransform / PxMat33 / PxBounds3 / PxNodeIndex mirrors.

typedef PxgBounds3 PxBounds3Mirror;

// PxNodeIndex is a union of {PxU32 mID; PxU32 mLinkID;} and PxU64 mInd.
struct PxgNodeIndex
{
    uint mID;
    uint mLinkID;
};

uint pxgNodeIndexIndex(PxgNodeIndex n) { return n.mID; }
uint pxgNodeIndexArticulationLinkId(PxgNodeIndex n) { return n.mLinkID >> 1; }
uint pxgNodeIndexIsArticulation(PxgNodeIndex n) { return n.mLinkID & 1u; }
bool pxgNodeIndexIsStaticBody(PxgNodeIndex n) { return n.mID == PXG_ARTI_INVALID_NODE; }
bool pxgNodeIndexIsValid(PxgNodeIndex n) { return n.mID != PXG_ARTI_INVALID_NODE; }

uint64_t pxgNodeIndexGetInd(PxgNodeIndex n)
{
    return (uint64_t(n.mLinkID) << 32) | uint64_t(n.mID);
}

PxgNodeIndex pxgNodeIndexMake(uint id, uint articLinkId)
{
    PxgNodeIndex n;
    n.mID = id;
    n.mLinkID = (articLinkId << 1u) | 1u;
    return n;
}

bool pxgNodeIndexEqual(PxgNodeIndex a, PxgNodeIndex b)
{
    return pxgNodeIndexGetInd(a) == pxgNodeIndexGetInd(b);
}

bool pxgNodeIndexLessEqual(PxgNodeIndex a, PxgNodeIndex b)
{
    return pxgNodeIndexGetInd(a) <= pxgNodeIndexGetInd(b);
}

// reduction.cuh binarySearch
uint pxgBinarySearchNodeIndex(PxgNodeIndex* data, uint numElements, PxgNodeIndex value)
{
    uint left = 0u;
    uint right = numElements;

    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const PxgNodeIndex element = data[pos];

        if (pxgNodeIndexLessEqual(element, value))
        {
            // Found exact value
            left = pos + 1u;
        }
        else
        {
            right = pos;
        }
    }

    return left != 0u ? left - 1u : 0u;
}

typedef PxsCachedTransform PxsCachedTransformMirror;

// ---------------------------------------------------------------------------
// PxGpu* tendon mirrors.

struct PxGpuSpatialTendonData
{
    float stiffness;
    float damping;
    float limitStiffness;
    float offset;
};

struct PxGpuFixedTendonData
{
    float stiffness;
    float damping;
    float limitStiffness;
    float offset;
    float lowLimit;
    float highLimit;
    float restLength;
    float padding;
};

struct PxGpuTendonJointCoefficientData
{
    float coefficient;
    float recipCoefficient;
    uint axis;
    uint pad;
};

struct PxGpuTendonAttachmentData
{
    PxgVec3 relativeOffset;
    float restLength;
    float coefficient;
    float lowLimit;
    float highLimit;
    float padding;
};

// ---------------------------------------------------------------------------
// PxgArticulationLink family.

struct PxgArticulationLink
{
    float4 initialAngVelXYZ_penBiasClamp;
    float4 initialLinVelXYZ_invMassW;

    float maxAngularVelocitySq;
    float maxLinearVelocitySq;
    float linearDamping;
    float angularDamping;

    uint pathToRootOffset;
    uint childrenOffset;
    uint16_t numPathToRoot;
    uint16_t numChildren;
    float offsetSlop;

    uint64_t pathToRoot;
    float cfmScale;
    uint8_t disableGravity;
    uint8_t retainsAccelerations;
    uint8_t padding[2];
};

struct PxgArticulationLinkSleepData
{
    float4 sleepLinVelAccXYZ;
    float4 sleepAngVelAccXYZ;
};

struct PxgArticulationLinkProp
{
    float4 invInertiaXYZ_invMass;
};

struct PxgArticulationTendonElementFixedData
{
    uint64_t children;
    uint parent;
    uint linkInd;
};

struct PxgArticulationTendon
{
    void* mFixedElements;
    void* mModElements;
    uint mNbElements;
};

// ---------------------------------------------------------------------------
// Dy::ArticulationJointCore / ArticulationJointCoreData.

struct PxArticulationLimitMirror
{
    float low;
    float high;
};

struct PxPerformanceEnvelopeMirror
{
    float maxEffort;
    float maxActuatorVelocity;
    float velocityDependentResistance;
    float speedEffortGradient;
};

struct PxArticulationDriveMirror
{
    float stiffness;
    float damping;
    float maxForce;
    int driveType;
    PxPerformanceEnvelopeMirror envelope;
};

struct PxJointFrictionParamsMirror
{
    float staticFrictionEffort;
    float dynamicFrictionEffort;
    float viscousFrictionCoefficient;
};

struct DyArticulationJointCore
{
    PxgTransform parentPose;
    PxgTransform childPose;

    PxArticulationLimitMirror limits[PXG_ARTI_AXIS_COUNT];
    PxArticulationDriveMirror drives[PXG_ARTI_AXIS_COUNT];
    float targetP[PXG_ARTI_AXIS_COUNT];
    float targetV[PXG_ARTI_AXIS_COUNT];
    float armature[PXG_ARTI_AXIS_COUNT];

    float jointPos[PXG_ARTI_AXIS_COUNT];
    float jointVel[PXG_ARTI_AXIS_COUNT];

    float frictionCoefficient;
    PxJointFrictionParamsMirror frictionParams[PXG_ARTI_AXIS_COUNT];
    float maxJointVelocity[PXG_ARTI_AXIS_COUNT];

    uint8_t dofIds[PXG_ARTI_AXIS_COUNT];
    uint8_t motion[PXG_ARTI_AXIS_COUNT];
    uint8_t invDofIds[PXG_ARTI_AXIS_COUNT];

    uint8_t jCalcUpdateFrames;
    uint8_t jointType;
    float padding[2];
};

struct DyArticulationJointCoreData
{
    uint jointOffset;
    uint8_t nbDof;
    uint8_t dofLimitMask;
};

struct DyArticulationMimicJointCore
{
    uint linkA;
    uint axisA;
    uint linkB;
    uint axisB;
    float gearRatio;
    float offset;
    float naturalFrequency;
    float dampingRatio;
};

// Dy::SpatialSubspaceMatrix
struct PxgSpatialSubspaceMatrix
{
    PxgSpatialVector columns[3];
    uint numColumns;
    uint pad;
};

// ---------------------------------------------------------------------------
// PxgArticulationData / PxgArticulation.

struct PxgArticulationData
{
    uint index;
    uint bodySimIndex;
    uint gpuDirtyFlag;
    uint updateDirty;

    uint16_t numLinks;
    uint16_t numJointDofs;
    uint16_t numSpatialTendons;

    uint16_t numFixedTendons;
    uint16_t numMimicJoints;
    uint8_t flags;
    uint8_t confiDirty;

    uint numPathToRoots;
};

struct PxgArticulation
{
    PxgArticulationData data;

    PxgArticulationLink* links;
    DyArticulationJointCore* joints;
    DyArticulationJointCoreData* jointData;

    PxgSpatialVector* motionVelocities;
    PxgSpatialVector* motionAccelerations;
    PxgSpatialVector* linkIncomingJointForces;
    PxgSpatialVector* coriolisVectors;
    PxgSpatialVector* zAForces;

    PxgSpatialVector* externalAccelerations;

    float* jointPositions;
    float* jointVelocities;
    float* jointAccelerations;
    float* jointForce;
    float* jointTargetPositions;
    float* jointTargetVelocities;

    uint* jointOffsets;

    PxgSpatialMatrix* worldSpatialArticulatedInertia;
    PxgSpatialMatrix* spatialResponseMatrixW;
    PxgTransform* linkBody2Worlds;
    uint8_t* linkJointRootStateDataBuffer;
    PxgTransform* linkBody2Actors;
    uint* parents;
    PxgSpatialSubspaceMatrix* motionMatrix;
    PxgSpatialSubspaceMatrix* worldMotionMatrix;

    float* linkWakeCounters;
    PxgArticulationLinkSleepData* linkSleepData;
    PxgArticulationLinkProp* linkProps;
    uint64_t* children;
    uint* pathToRoot;

    PxgQuat* relativeQuat;

    PxgQuat* tempParentToChilds;
    PxgVec3* tempRs;

    PxGpuSpatialTendonData* spatialTendonParams;
    PxgArticulationTendon* spatialTendons;

    PxGpuFixedTendonData* fixedTendonParams;
    PxgArticulationTendon* fixedTendons;

    float* cfms;
    float* cfmScale;

    DyArticulationMimicJointCore* mimicJointCores;

    // PX_ALIGN(16) on the host; PxgSpatialMatrix is only 4-aligned in Slang.
    uint pad0;
    uint pad1;
    PxgSpatialMatrix invSpatialArticulatedInertiaW;
};

struct PxgSolverBodySleepData
{
    float wakeCounter;
    uint internalFlags;
};

struct PxgArticulationOutputDesc
{
    uint8_t* linkAndJointAndRootStateData;
    PxgSolverBodySleepData* sleepData;
};

// ---------------------------------------------------------------------------
// PxgBodySim / PxgShapeSim / PxgSolverBodySleepData.

struct PxgBodySim
{
    float4 linearVelocityXYZ_inverseMassW;
    float4 angularVelocityXYZ_maxPenBiasW;
    float4 maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW;
    float4 inverseInertiaXYZ_contactReportThresholdW;
    float4 sleepLinVelAccXYZ_freezeCountW;
    float4 sleepAngVelAccXYZ_accelScaleW;
    float4 freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex;
    PxgTransform body2World;
    uint pad0;
    PxgTransform body2Actor_maxImpulseW;
    uint pad1;
    uint articulationRemapId;
    uint internalFlags;
    uint16_t lockFlags;
    uint16_t disableGravity;
    float offsetSlop;
    float4 externalLinearAcceleration;
    float4 externalAngularAcceleration;
};

struct PxgShapeSim
{
    PxgTransform mTransform;
    PxBounds3Mirror mLocalBounds;
    uint pad0; // PxNodeIndex has alignof=8 on host (PxU64 union member)
    PxgNodeIndex mBodySimIndex;
    uint mHullDataIndex;
    uint16_t mShapeFlags;
    uint16_t mShapeType;
};

struct PxgIslandContext
{
    uint mBodyStartIndex;
    uint mBodyCount;
    uint mArticulationCount;
    uint mDescStartIndex;
    uint mDescCount;
    int mNumPositionIterations;
    int mNumVelocityIterations;
    uint mStartPartitionIndex;
    uint mNumPartitions;
    uint mBatchStartIndex;
    uint mBatchCount;
    uint mArtiBatchStartIndex;
    uint mArtiBatchCount;
    uint mStaticArtiBatchCount;
    uint mSelfArtiBatchCount;
    uint mStaticRigidBatchCount;
    float mBiasCoefficients[6];
};

struct PartitionNodeData
{
    PxgNodeIndex mNodeIndex0;
    PxgNodeIndex mNodeIndex1;
    uint mNextIndex[2];
};

struct PxgArticulationBlockResponse
{
    float deltaRALin_x[32];
    float deltaRALin_y[32];
    float deltaRALin_z[32];
    float deltaRAAng_x[32];
    float deltaRAAng_y[32];
    float deltaRAAng_z[32];
    float deltaRBLin_x[32];
    float deltaRBLin_y[32];
    float deltaRBLin_z[32];
    float deltaRBAng_x[32];
    float deltaRBAng_y[32];
    float deltaRBAng_z[32];
};

struct PxgBlockConstraintBatch
{
    uint16_t mDescStride;
    uint16_t constraintType;
    uint blockContactIndex;
    uint mConstraintBatchIndex;
    uint startConstraintIndex;
    uint startFrictionIndex;
    uint mStartPartitionIndex;
    uint mArticulationResponseIndex;
    uint mask;

    // PX_ALIGN(128, ...) on every array member on the host.
    uint pad0[24];

    PxgNodeIndex bodyANodeIndex[32];
    PxgNodeIndex bodyBNodeIndex[32];

    uint bodyAIndex[32];
    uint bodyBIndex[32];

    uint remappedBodyAIndex[32];
    uint remappedBodyBIndex[32];

    uint slabId[32];

    void* shapeInteraction[32];
};

struct PxgConstraintBatchHeader
{
    uint16_t mDescStride;
    uint16_t constraintType;
    uint mConstraintBatchIndex;
    uint mStartPartitionIndex;
    uint mask;
};

struct IterativeSolveData
{
    PxgBlockConstraintBatch* blockConstraintBatch;
    void* blockJointConstraintHeaders;
    void* blockJointConstraintRowsCon;
    void* blockJointConstraintRowsMod;

    void* blockContactHeaders;
    void* blockFrictionHeaders;
    void* blockContactPoints;
    void* blockFrictions;

    float4* solverBodyVelPool;
    float4* tempStaticBodyOutputPool;

    uint* solverEncodedReferenceCount;
    void* contactHeaders;
    void* frictionHeaders;
    void* contactPoints;
    void* frictions;

    PxgArticulationBlockResponse* artiResponse;
};

struct IterativeSolveDataTGS
{
    PxgBlockConstraintBatch* blockConstraintBatch;
    void* blockJointConstraintHeaders;
    void* blockJointConstraintRowsCon;
    void* blockJointConstraintRowsMod;

    void* blockContactHeaders;
    void* blockFrictionHeaders;
    void* blockContactPoints;
    void* blockFrictions;

    float4* solverBodyVelPool;
    float4* tempStaticBodyOutputs;

    uint* solverEncodedReferenceCount;

    void* contactHeaders;
    void* frictionHeaders;
    void* contactPoints;

    void* frictions;

    PxgArticulationBlockResponse* artiResponse;
};

struct PxgSolverSharedDescBase
{
    void* blockCurrentFrictionPatches;
    void* blockPreviousFrictionPatches;

    void* currentFrictionPatches;
    void* previousFrictionPatches;

    PxgBodySim* mBodySimBufferDeviceData;
    PxgArticulation* articulations;

    PxgSpatialVector* articulationDeferredZ;
    uint* articulationDirty;
    uint4* articulationSlabMask;
    uint deltaOutOffset;

    float dt;
    float stepDt;
    float invDtF32;
    float stepInvDtF32;

    float lengthScale;
};

struct PxgSolverSharedDescPGS
{
    PxgSolverSharedDescBase base;
    IterativeSolveData iterativeData;
};

struct PxgSolverSharedDescTGS
{
    PxgSolverSharedDescBase base;
    IterativeSolveDataTGS iterativeData;
};

struct PxgSolverCoreDesc
{
    float4* outSolverVelocity;
    void* outBody2World;
    void* solverBodyDataPool;
    void* solverBodyTxIDataPool;
    PxgSolverBodySleepData* solverBodySleepDataPool;

    float4* outArtiVelocity;

    PxgIslandContext* islandContextPool;
    float4* motionVelocityArray;
    uint* constraintsPerPartition;
    uint* artiConstraintsPerPartition;
    void* thresholdStream;
    void* tmpThresholdStream;
    void* exceededForceElements;
    void* prevExceededForceElements;
    void* forceChangeThresholdElements;
    float* thresholdStreamAccumulatedForce;
    float* thresholdStreamAccumulatedForceBetweenBlocks;
    uint* thresholdStreamWriteIndex;
    uint* thresholdStreamWriteIndexBetweenBlocks;
    uint8_t* thresholdStreamWriteable;
    float* accumulatedForceObjectPairs;

    void* constraintWriteBack;
    float* forceBuffer;
    void* frictionPatches;

    uint* mRigidStaticContactCounts;
    uint* mRigidStaticContactStartIndices;

    uint* mRigidStaticJointCounts;
    uint* mRigidStaticJointStartIndices;

    void* solverBodyReferences;
    void* contactManagerOutputBase;
    PxgBodySim* mBodySimBufferDeviceData;
    void* mBodySimPrevVelocitiesBufferDeviceData;

    uint numIslands;
    uint numBatches;
    uint numArticBatches;
    uint numSolverBodies;
    uint numSlabs;
    uint accumulatedBodyDeltaVOffset;

    int sharedThresholdStreamIndex;

    uint8_t enableStabilization;
    uint8_t pad0[3];

    uint nbExceededThresholdElements;
    uint nbPrevExceededThresholdElements;
    uint nbForceChangeElements;

    uint maxLinksPerArticulation;
};

struct PxgPrePrepDesc
{
    PxgBlockConstraintBatch* blockBatches;
    uint numBatches;
    uint numStaticBatches;
    uint numArtiBatches;
    uint numArtiStaticBatches;
    uint numArtiSelfBatches;
    uint nbD6RigidJoints;
    uint nbD6ArtiJoints;
    uint nbTotalArtiJoints;

    uint numTotalContacts;
    uint numTotalConstraints;
    uint numTotalStaticContacts;
    uint numTotalStaticConstraints;

    uint numTotalArtiContacts;
    uint numTotalArtiConstraints;
    uint numTotalStaticArtiContacts;
    uint numTotalStaticArtiConstraints;
    uint numTotalSelfArtiContacts;
    uint numTotalSelfArtiConstraints;

    uint artiStaticConstraintBatchOffset;
    uint artiStaticContactBatchOffset;

    void* blockWorkUnit;
    void* blockContactData;
    void* blockContactPoints;
    void* compressedContacts;
    void* compressedPatches;
    uint8_t* forceBuffer;

    void* cpuCompressedContactsBase;
    void* cpuCompressedPatchesBase;
    float* cpuForceBufferBase;

    void* blockPrepData;
    void* blockPrepVelocityData;
    void* blockPrepParameterData;

    void* constraintData;
    void* constraintRows;

    void* artiConstraintData;
    void* artiConstraintRows;

    void* rigidJointData;
    void* rigidConstraintPrePrep;

    void* artiJointData;
    void* artiConstraintPrePrep;

    void* contactManagerOutputBase;

    uint sharedJointRowIndex;
    uint sharedFrictionConstraintIndex;
    uint sharedContactConstraintIndex;
    uint sharedArticulationResponseIndex;
    uint* solverBodyIndices;

    void* mPartitionIndices;
    uint* mPartitionstartBatchIndices;
    uint* mPartitionArtiStartBatchIndices;
    uint* mPartitionJointCounts;
    uint* mPartitionArtiJointCounts;

    uint* prevFrictionPatchCount;
    uint* currFrictionPatchCount;

    uint* mNpOutputIndices;

    void* mSolverBodyData;

    uint mCmOutputOffsets[38]; // GPU_BUCKET_ID::eCount
    PartitionNodeData* mPartitionNodeData;
    void* mContactConstantData;

    PxgConstraintBatchHeader* mBatchHeaders;
    uint* mContactUniqueIndices;
    uint* mConstraintUniqueIndices;

    uint* mArtiConstraintUniqueIndices;
    uint* mArtiContactUniqueIndices;

    void* mSolverBodyReferences;
    uint mMaxConstraintPartitions;
    uint mTotalSlabs;
    uint mTotalActiveBodies;
    uint mTotalActiveArticulations;
    uint mActiveBodyStartOffset;
    uint nbElementsPerBody;

    void* mShapeInteractions;
    float* mRestDistances;
    void* mTorsionalFrictionData;

    uint* mArtiStaticContactIndices;
    uint* mArtiStaticConstraintIndices;
    uint* mArtiStaticContactCounts;
    uint* mArtiStaticConstraintCounts;

    uint* mArtiSelfContactIndices;
    uint* mArtiSelfConstraintIndices;
    uint* mArtiSelfContactCounts;
    uint* mArtiSelfConstraintCounts;

    uint* mRigidStaticContactIndices;
    uint* mRigidStaticConstraintIndices;
    uint* mRigidStaticContactCounts;
    uint* mRigidStaticConstraintCounts;

    uint* mRigidStaticContactStartIndices;
    uint* mRigidStaticConstraintStartIndices;

    uint* mTempContactUniqueIndices;
    uint* mTempConstraintUniqueIndices;
    uint* mTempContactBlockHeader;
    uint* mTempConstraintBlockHeader;
};

struct PxgConstraintPrepareDesc
{
    uint* jointConstraintBatchIndices;
    uint* contactConstraintBatchIndices;
    uint* artiJointConstraintBatchIndices;
    uint* artiContactConstraintBatchIndices;

    void* solverConstantData;
    void* blockJointPrepPool;
    void* blockJointPrepPool0;
    void* blockJointPrepPool1;

    void* solverBodyDataPool;
    void* solverBodyTxIDataPool;
    void* blockWorkUnit;

    void* blockCurrentFrictionIndices;
    void* blockPreviousFrictionIndices;

    void* blockContactCurrentPrepPool;
    void* blockContactPoints;

    void* blockCurrentAnchorPatches;
    void* blockPreviousAnchorPatches;

    void* currentFrictionPatches;
    void* previousFrictionPatches;

    void* currentAnchorPatches;
    void* previousAnchorPatches;

    void* body2WorldPool;

    void* contactManagerOutputBase;

    uint* constraintUniqueIndices;
    uint* artiConstraintUniqueIndices;
    uint* artiContactUniqueIndices;

    uint num1dConstraintBatches;
    uint numContactBatches;

    uint numStatic1dConstraintBatches;
    uint numStaticContactBatches;

    uint numArti1dConstraintBatches;
    uint numArtiStatic1dConstraintBatches;
    uint numArtiSelf1dConstraintBatches;
    uint numArtiContactBatches;
    uint numArtiStaticContactBatches;
    uint numArtiSelfContactBatches;

    uint totalBodyCount;

    uint numBatches;
    uint numStaticBatches;

    float bounceThresholdF32;
    float frictionOffsetThreshold;
    float correlationDistance;
    float ccdMaxSeparation;

    uint totalPreviousEdges;
    uint totalCurrentEdges;

    uint articContactIndex;
    uint articJointIndex;
    uint nbElementsPerBody;

    float biasCoefficients[6];
};

// ---------------------------------------------------------------------------
// PxgArticulationBlockData.h mirrors.

struct PxgSpatialMatrixBlock
{
    float4 columns[7][32];
};

struct PxgSpatialMatrix6x6Block
{
    float4 columns[9][32];
};

struct PxgMat33Block
{
    float4 mCol0[32];
    float4 mCol1[32];
    float mCol2[32];
};

struct PxgSpatialVectorBlock
{
    float4 mTopxyz_bx[32];
    float2 mbyz[32];
};

struct PxgSpatialTransformBlock
{
    float4 q[32];
    float4 p[32];
};

struct PxgArticulationBitFieldStackData
{
    uint64_t bitField[32];
};

typealias PxgArticulationBitFieldData = PxgArticulationBitFieldStackData;

struct PxgArticulationTraversalStackData
{
    uint indices[32];
    PxgSpatialVectorBlock impulseStack;
    PxgSpatialVectorBlock deltaVStack;
};

struct PxgArticulationInternalConstraintData
{
    PxgSpatialVectorBlock mRow0;
    PxgSpatialVectorBlock mRow1;
    PxgSpatialVectorBlock mDeltaVA;
    PxgSpatialVectorBlock mDeltaVB;

    float mRecipResponse[32];
    float mResponse[32];

    float2 mLimits_LowLimitX_highLimitY[32];
    float2 mLimitError_LowX_highY[32];
    float mHighImpulse[32];
    float mLowImpulse[32];
    float mMaxJointVelocity[32];

    float mDriveImpulse[32];
    float mConstraintMaxImpulse[32];
    float mMaxForce[32];
    uint mDriveType[32];
    float mMaxEffort[32];
    float mMaxActuatorVelocity[32];
    float mVelocityDependentResistance[32];
    float mSpeedEffortGradient[32];
    float mExternalEffort[32];

    float mDriveTargetPos[32];
    float mArmature[32];

    float4 mTargetVelPlusInitialBiasX_DriveBiasCoefficientY_VelMultiplierZ_ImpulseMultiplierW[32];

    float mDriveStiffness[32];
    float mDamping[32];
    float mDriveTargetVel[32];
    float mTargetPosBias[32];

    float mAccumulatedFrictionImpulse[32];

    float mMaxDeprecatedFrictionForce[32];
    float mDeprecatedFrictionCoefficient[32];

    float mStaticFrictionEffort[32];
    float mDynamicFrictionEffort[32];
    float mViscousFrictionCoefficient[32];
};

struct PxgArticulationInternalTendonConstraintData
{
    PxgSpatialVectorBlock mRow0;
    PxgSpatialVectorBlock mRow1;

    PxgSpatialVectorBlock mDeltaVB;

    float mRecipResponse[32];
    float mAccumulatedLength[32];
    float mBiasCoefficient[32];
    float mVelMultiplier[32];
    float mImpulseMultiplier[32];
    float mAppliedForce[32];

    float mLimitBiasCoefficient[32];
    float mLimitImpulseMultiplier[32];
    float mLimitAppliedForce[32];

    uint mLink0[32];
    uint mLink1[32];
    float mDeltaVA[32];

    float mRestDistance[32];
    float mLowLimit[32];
    float mHighLimit[32];
};

struct PxgArticulationBlockDofData
{
    float mJointPositions[32];
    float mJointVelocities[32];
    float mJointUnconstrainedVelocities[32];
    float mPosJointVelocities[32];
    float mJointAccel[32];
    float mQstZ[32];
    float mQstZIcInternal[32];
    float mDeferredQstZ[32];
    float mTmpQstZ[32];

    PxgSpatialVectorBlock mWorldMotionMatrix;
    PxgSpatialVectorBlock mLocalMotionMatrix;
    PxgSpatialVectorBlock mIsInvDW;
    PxgSpatialVectorBlock mIsW;
    float mInvStIsT_x[32];
    float mInvStIsT_y[32];
    float mInvStIsT_z[32];
    uint8_t mDofIds[32];
    uint8_t mMotion[32];

    PxgArticulationInternalConstraintData mConstraintData;

    uint pad[16];
};

struct PxgArticulationBlockLinkData
{
    PxgSpatialMatrixBlock mSpatialArticulatedInertia;
    PxgSpatialMatrix6x6Block mSpatialResponseMatrix;
    PxgMat33Block mIsolatedInertia;
    float mMass[32];

    PxgSpatialVectorBlock mMotionVelocity;
    PxgSpatialVectorBlock mPosMotionVelocity;
    PxgSpatialVectorBlock mDeltaMotion;
    PxgSpatialVectorBlock mScratchImpulse;
    PxgSpatialVectorBlock mScratchDeltaV;

    PxgSpatialVectorBlock mSolverSpatialDeltaVel;
    PxgSpatialVectorBlock mSolverSpatialImpulse;
    PxgSpatialVectorBlock mSolverSpatialInternalConstraintImpulse;

    PxgSpatialVectorBlock mZAVector;
    PxgSpatialVectorBlock mZAIntVector;
    PxgSpatialVectorBlock mCoriolis;
    PxgSpatialVectorBlock mConstraintForces;

    PxgSpatialVectorBlock mMotionAcceleration;
    PxgSpatialVectorBlock mMotionAccelerationInternal;
    PxgSpatialVectorBlock mBiasForce;

    float mDeltaScale[32];

    float mRw_x[32];
    float mRw_y[32];
    float mRw_z[32];
    float4 mRelativeQuat[32];

    uint mNbStaticContacts[32];
    uint mStaticContactStartIndex[32];

    uint mNbStaticJoints[32];
    uint mStaticJointStartIndex[32];

    PxgSpatialTransformBlock mPreTransform;
    PxgSpatialTransformBlock mAccumulatedPose;
    PxgSpatialTransformBlock mChildPose;
    PxgSpatialTransformBlock mParentPose;
    float4 mDeltaQ[32];
    float4 mLinDampingX_AngDampingY_maxLinVelSqZ_maxAngVelSqW[32];
    float4 mInvInertiaXYZ_invMassW[32];
    float mCfm[32];
    uint mChildrenOffset[32];
    uint mNumChildren[32];

    uint mJointOffset[32];
    uint mParents[32];
    uint8_t mDofs[32];
    uint8_t mJointType[32];
    uint8_t mInvDofIds[6][32];
    uint8_t mDisableGravity[32];
    uint8_t mRetainsAcceleration[32];

    uint pad[16];
};

struct PxgArticulationBlockSpatialTendonData
{
    uint mNumAttachments[32];
    uint mNumConstraints[32];
    float mStiffness[32];
    float mDamping[32];
    float mLimitStiffness[32];
    float mOffset[32];
};

struct PxgArticulationBlockFixedTendonData
{
    uint mNumTendonJoints[32];
    uint mNumConstraints[32];
    float mStiffness[32];
    float mDamping[32];
    float mLimitStiffness[32];
    float mOffset[32];
    float mLowLimit[32];
    float mHighLimit[32];
    float mRestLength[32];
};

struct PxgArticulationBlockData
{
    PxgSpatialMatrixBlock mInvSpatialArticulatedInertia;
    uint mFlags[32];
    uint mNumLinks[32];
    uint mNumSpatialTendons[32];
    uint mNumFixedTendons[32];
    uint mNumMimicJoints[32];
    uint mTotalDofs[32];
    uint mArticulationIndex[32];
    float mSleepThreshold[32];

    PxgSpatialVectorBlock mCommonLinkDeltaVelocity;
    uint mLinkWithDeferredImpulse[32];
    PxgSpatialVector* mMotionVelocitiesPtr[32];
    PxgSpatialVectorBlock mRootDeferredZ;

    float4 mCOM_TotalInvMassW[32];

    uint8_t mStateDirty[32];
    uint mTotalSelfConstraintCount;
    uint mSelfConstraintOffset;
    uint pad[22];
};

struct PxgArticulationBlockAttachmentData
{
    PxgVec3 mRelativeOffset[32];
    float mRestDistance[32];
    float mCoefficient[32];

    uint64_t mChildrens[32];
    uint16_t mLinkIndex[32];
    uint mParents[32];
    float mLowLimit[32];
    float mHighLimit[32];
};

struct PxgArticulationBlockTendonJointData
{
    uint mAxis[32];
    float mCoefficient[32];
    float mRecipCoefficient[32];

    uint64_t mChildrens[32];
    uint16_t mLinkIndex[32];
    uint mParents[32];
    uint mConstraintId[32];
};

struct PxgArticulationBlockInternallMimicJointData
{
    uint mDofA[32];
    uint mDofB[32];
    float recipEffectiveInertia[32];
};

struct PxgArticulationBlockMimicJointData
{
    uint mLinkA[32];
    uint mAxisA[32];
    uint mLinkB[32];
    uint mAxisB[32];
    float mGearRatio[32];
    float mOffset[32];
    float mNaturalFrequency[32];
    float mDampingRatio[32];
    PxgArticulationBlockInternallMimicJointData mInternalData;
};

// ---------------------------------------------------------------------------
// Block load / store helpers (PxgArticulationBlockData.h).

void pxgLoadSpatialMatrix(PxgSpatialMatrixBlock block, uint t, out PxgDySpatialMatrix mat)
{
    float4 val = block.columns[0][t];
    pxgMat33Set(mat.topLeft, 0u, 0u, val.x); pxgMat33Set(mat.topLeft, 0u, 1u, val.y);
    pxgMat33Set(mat.topLeft, 0u, 2u, val.z); pxgMat33Set(mat.topLeft, 1u, 0u, val.w);
    val = block.columns[1][t];
    pxgMat33Set(mat.topLeft, 1u, 1u, val.x); pxgMat33Set(mat.topLeft, 1u, 2u, val.y);
    pxgMat33Set(mat.topLeft, 2u, 0u, val.z); pxgMat33Set(mat.topLeft, 2u, 1u, val.w);
    val = block.columns[2][t];
    pxgMat33Set(mat.topLeft, 2u, 2u, val.x); pxgMat33Set(mat.topRight, 0u, 0u, val.y);
    pxgMat33Set(mat.topRight, 0u, 1u, val.z); pxgMat33Set(mat.topRight, 0u, 2u, val.w);
    val = block.columns[3][t];
    pxgMat33Set(mat.topRight, 1u, 0u, val.x); pxgMat33Set(mat.topRight, 1u, 1u, val.y);
    pxgMat33Set(mat.topRight, 1u, 2u, val.z); pxgMat33Set(mat.topRight, 2u, 0u, val.w);
    val = block.columns[4][t];
    pxgMat33Set(mat.topRight, 2u, 1u, val.x); pxgMat33Set(mat.topRight, 2u, 2u, val.y);
    pxgMat33Set(mat.bottomLeft, 0u, 0u, val.z); pxgMat33Set(mat.bottomLeft, 0u, 1u, val.w);
    val = block.columns[5][t];
    pxgMat33Set(mat.bottomLeft, 0u, 2u, val.x); pxgMat33Set(mat.bottomLeft, 1u, 0u, val.y);
    pxgMat33Set(mat.bottomLeft, 1u, 1u, val.z); pxgMat33Set(mat.bottomLeft, 1u, 2u, val.w);
    val = block.columns[6][t];
    pxgMat33Set(mat.bottomLeft, 2u, 0u, val.x); pxgMat33Set(mat.bottomLeft, 2u, 1u, val.y);
    pxgMat33Set(mat.bottomLeft, 2u, 2u, val.z);
    mat.padding = 0u;
}

void pxgStoreSpatialMatrix(inout PxgSpatialMatrixBlock block, uint t, PxgDySpatialMatrix mat)
{
    block.columns[0][t] = float4(pxgMat33Get(mat.topLeft, 0u, 0u), pxgMat33Get(mat.topLeft, 0u, 1u),
        pxgMat33Get(mat.topLeft, 0u, 2u), pxgMat33Get(mat.topLeft, 1u, 0u));
    block.columns[1][t] = float4(pxgMat33Get(mat.topLeft, 1u, 1u), pxgMat33Get(mat.topLeft, 1u, 2u),
        pxgMat33Get(mat.topLeft, 2u, 0u), pxgMat33Get(mat.topLeft, 2u, 1u));
    block.columns[2][t] = float4(pxgMat33Get(mat.topLeft, 2u, 2u), pxgMat33Get(mat.topRight, 0u, 0u),
        pxgMat33Get(mat.topRight, 0u, 1u), pxgMat33Get(mat.topRight, 0u, 2u));
    block.columns[3][t] = float4(pxgMat33Get(mat.topRight, 1u, 0u), pxgMat33Get(mat.topRight, 1u, 1u),
        pxgMat33Get(mat.topRight, 1u, 2u), pxgMat33Get(mat.topRight, 2u, 0u));
    block.columns[4][t] = float4(pxgMat33Get(mat.topRight, 2u, 1u), pxgMat33Get(mat.topRight, 2u, 2u),
        pxgMat33Get(mat.bottomLeft, 0u, 0u), pxgMat33Get(mat.bottomLeft, 0u, 1u));
    block.columns[5][t] = float4(pxgMat33Get(mat.bottomLeft, 0u, 2u), pxgMat33Get(mat.bottomLeft, 1u, 0u),
        pxgMat33Get(mat.bottomLeft, 1u, 1u), pxgMat33Get(mat.bottomLeft, 1u, 2u));
    block.columns[6][t] = float4(pxgMat33Get(mat.bottomLeft, 2u, 0u), pxgMat33Get(mat.bottomLeft, 2u, 1u),
        pxgMat33Get(mat.bottomLeft, 2u, 2u), 0.0f);
}

void pxgLoadSpatialMatrix6x6(PxgSpatialMatrix6x6Block block, uint t, out PxgSpatialMatrix mat)
{
    float4 val = block.columns[0][t];
    mat.column[0][0] = val.x; mat.column[0][1] = val.y; mat.column[0][2] = val.z; mat.column[0][3] = val.w;
    val = block.columns[1][t];
    mat.column[0][4] = val.x; mat.column[0][5] = val.y; mat.column[1][0] = val.z; mat.column[1][1] = val.w;
    val = block.columns[2][t];
    mat.column[1][2] = val.x; mat.column[1][3] = val.y; mat.column[1][4] = val.z; mat.column[1][5] = val.w;
    val = block.columns[3][t];
    mat.column[2][0] = val.x; mat.column[2][1] = val.y; mat.column[2][2] = val.z; mat.column[2][3] = val.w;
    val = block.columns[4][t];
    mat.column[2][4] = val.x; mat.column[2][5] = val.y; mat.column[3][0] = val.z; mat.column[3][1] = val.w;
    val = block.columns[5][t];
    mat.column[3][2] = val.x; mat.column[3][3] = val.y; mat.column[3][4] = val.z; mat.column[3][5] = val.w;
    val = block.columns[6][t];
    mat.column[4][0] = val.x; mat.column[4][1] = val.y; mat.column[4][2] = val.z; mat.column[4][3] = val.w;
    val = block.columns[7][t];
    mat.column[4][4] = val.x; mat.column[4][5] = val.y; mat.column[5][0] = val.z; mat.column[5][1] = val.w;
    val = block.columns[8][t];
    mat.column[5][2] = val.x; mat.column[5][3] = val.y; mat.column[5][4] = val.z; mat.column[5][5] = val.w;
}

void pxgStoreSpatialMatrix6x6(inout PxgSpatialMatrix6x6Block block, uint t, PxgSpatialMatrix mat)
{
    block.columns[0][t] = float4(mat.column[0][0], mat.column[0][1], mat.column[0][2], mat.column[0][3]);
    block.columns[1][t] = float4(mat.column[0][4], mat.column[0][5], mat.column[1][0], mat.column[1][1]);
    block.columns[2][t] = float4(mat.column[1][2], mat.column[1][3], mat.column[1][4], mat.column[1][5]);
    block.columns[3][t] = float4(mat.column[2][0], mat.column[2][1], mat.column[2][2], mat.column[2][3]);
    block.columns[4][t] = float4(mat.column[2][4], mat.column[2][5], mat.column[3][0], mat.column[3][1]);
    block.columns[5][t] = float4(mat.column[3][2], mat.column[3][3], mat.column[3][4], mat.column[3][5]);
    block.columns[6][t] = float4(mat.column[4][0], mat.column[4][1], mat.column[4][2], mat.column[4][3]);
    block.columns[7][t] = float4(mat.column[4][4], mat.column[4][5], mat.column[5][0], mat.column[5][1]);
    block.columns[8][t] = float4(mat.column[5][2], mat.column[5][3], mat.column[5][4], mat.column[5][5]);
}

void pxgZeroSpatialMatrix6x6(inout PxgSpatialMatrix6x6Block block, uint t)
{
    for (uint i = 0u; i < 9u; ++i)
        block.columns[i][t] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}

PxgSpatialVector pxgLoadSpatialVector(PxgSpatialVectorBlock block, uint t)
{
    const float4 top = block.mTopxyz_bx[t];
    const float2 bottom = block.mbyz[t];
    return pxgSpatialVector(pxgVec3(top.x, top.y, top.z), pxgVec3(top.w, bottom.x, bottom.y));
}

void pxgStoreSpatialVector(inout PxgSpatialVectorBlock block, PxgSpatialVector v, uint t)
{
    block.mTopxyz_bx[t] = float4(v.top.x, v.top.y, v.top.z, v.bottom.x);
    block.mbyz[t] = float2(v.bottom.y, v.bottom.z);
}

void pxgAddSpatialVector(inout PxgSpatialVectorBlock block, PxgSpatialVector v, uint t)
{
    block.mTopxyz_bx[t] += float4(v.top.x, v.top.y, v.top.z, v.bottom.x);
    block.mbyz[t] += float2(v.bottom.y, v.bottom.z);
}

PxgTransform pxgLoadSpatialTransform(PxgSpatialTransformBlock block, uint t)
{
    const float4 q = block.q[t];
    const float4 p = block.p[t];
    return pxgTransform(pxgQuat(q.x, q.y, q.z, q.w), pxgVec3(p.x, p.y, p.z));
}

void pxgStoreSpatialTransform(inout PxgSpatialTransformBlock block, uint t, PxgTransform x)
{
    block.q[t] = float4(x.q.x, x.q.y, x.q.z, x.q.w);
    block.p[t] = float4(x.p.x, x.p.y, x.p.z, 0.0f);
}

PxgQuat pxgLoadQuat(float4* f, uint t)
{
    const float4 q = f[t];
    return pxgQuat(q.x, q.y, q.z, q.w);
}

PxgVec3 pxgLoadPxVec3(float4* f, uint t)
{
    const float4 v = f[t];
    return pxgVec3(v.x, v.y, v.z);
}

void pxgLoadPxMat33(PxgMat33Block block, uint t, out PxgMat33 mat)
{
    const float4 v0 = block.mCol0[t];
    const float4 v1 = block.mCol1[t];
    const float v2 = block.mCol2[t];

    mat.column0 = pxgVec3(v0.x, v0.y, v0.z);
    mat.column1 = pxgVec3(v0.w, v1.x, v1.y);
    mat.column2 = pxgVec3(v1.z, v1.w, v2);
}

void pxgStorePxMat33(inout PxgMat33Block block, uint t, PxgMat33 mat)
{
    block.mCol0[t] = float4(mat.column0.x, mat.column0.y, mat.column0.z, mat.column1.x);
    block.mCol1[t] = float4(mat.column1.y, mat.column1.z, mat.column2.x, mat.column2.y);
    block.mCol2[t] = mat.column2.z;
}

// The reference loadSpatialVector/storeSpatialVector(Cm::UnAlignedSpatialVector*)
// branch on pointer alignment; both branches read/write the same 24 bytes, so a
// plain dereference is equivalent.
PxgSpatialVector pxgLoadSpatialVectorPtr(PxgSpatialVector* vector)
{
    return *vector;
}

void pxgStoreSpatialVectorPtr(PxgSpatialVector* vector, PxgSpatialVector src)
{
    *vector = src;
}

// ---------------------------------------------------------------------------
// PxgArticulationCoreDesc.

struct PxgArticulationCoreDesc
{
    PxgBodySim* mBodySimBufferDeviceData;
    PxgSolverBodySleepData* articulationSleepData;
    PxgNodeIndex* islandNodeIndices;
    uint* solverBodyIndices;

    PxgArticulation* articulations;
    uint articulationOffset;
    uint nbArticulations;
    float dt;
    PxgVec3 gravity;
    float invLengthScale;
    uint8_t isExternalForcesEveryTgsIterationEnabled;
    uint8_t isSleepingDisabled;
    uint8_t pad0[2];

    PxgSpatialVector* impulses;
    uint nbSlabs;
    uint nbPartitions;
    uint2* slabHasChanges;
    uint4* slabDirtyMasks;

    PxgArticulationBitFieldStackData* mPathToRootsPerPartition;
    uint* mImpulseHoldingLink;
    float* mPartitionAverageScale;

    PxgArticulationBlockData* mArticulationBlocks;
    PxgArticulationBlockLinkData* mArticulationLinkBlocks;
    PxgArticulationTraversalStackData* mArticulationTraversalStackBlocks;
    PxgArticulationBitFieldStackData* mTempPathToRootBitFieldBlocks;
    PxgArticulationBitFieldStackData* mTempSharedBitFieldBlocks;
    PxgArticulationBitFieldStackData* mTempRootBitFieldBlocks;

    PxgArticulationBitFieldData* mPathToRootBitFieldBlocks;

    PxgArticulationBlockDofData* mArticulationDofBlocks;

    PxgArticulationBlockSpatialTendonData* mArticulationSpatialTendonBlocks;
    PxgArticulationInternalTendonConstraintData* mArticulationSpatialTendonConstraintBlocks;
    PxgArticulationBlockAttachmentData* mArticulationAttachmentBlocks;

    PxgArticulationBlockFixedTendonData* mArticulationFixedTendonBlocks;
    PxgArticulationInternalTendonConstraintData* mArticulationFixedTendonConstraintBlocks;
    PxgArticulationBlockTendonJointData* mArticulationTendonJointBlocks;

    PxgArticulationBlockMimicJointData* mArticulationMimicJointBlocks;

    uint mMaxLinksPerArticulation;
    uint mMaxDofsPerArticulation;
    uint mMaxMimicJointsPerArticulation;
    uint mMaxSpatialTendonsPerArticulation;
    uint mMaxAttachmentPerArticulation;

    uint mMaxFixedTendonsPerArticulation;
    uint mMaxTendonJointPerArticulation;

    uint* mTempContactUniqueIndicesBlock;
    uint* mTempConstraintUniqueIndicesBlock;
    uint* mTempContactHeaderBlock;
    uint* mTempConstraintHeaderBlock;

    uint* mTempSelfContactUniqueIndicesBlock;
    uint* mTempSelfConstraintUniqueIndicesBlock;
    uint* mTempSelfContactHeaderBlock;
    uint* mTempSelfConstraintHeaderBlock;
};

// ---------------------------------------------------------------------------
// PxgShape / PxMeshScale / PxBounds3 mirrors (updateCacheAndBound.cuh).
//
// PxGeometryType
static const uint PXG_GEO_SPHERE = 0u;
static const uint PXG_GEO_PLANE = 1u;
static const uint PXG_GEO_CAPSULE = 2u;
static const uint PXG_GEO_BOX = 3u;
static const uint PXG_GEO_CONVEXMESH = 4u;
static const uint PXG_GEO_TRIANGLEMESH = 5u;
static const uint PXG_GEO_TETRAHEDRONMESH = 6u;
static const uint PXG_GEO_PARTICLESYSTEM = 7u;
static const uint PXG_GEO_CUSTOM = 8u;
static const uint PXG_GEO_HEIGHTFIELD = 9u;

typedef PxgMeshScale PxMeshScaleMirror;

bool pxgMeshScaleIsIdentity(PxMeshScaleMirror s)
{
    return s.scale.x == 1.0f && s.scale.y == 1.0f && s.scale.z == 1.0f;
}

PxgMat33 pxgMeshScaleToMat33(PxMeshScaleMirror s)
{
    const PxgMat33 rot = pxgMat33FromQuat(s.rotation);
    PxgMat33 trans = pxgMat33Transpose(rot);
    trans.column0 *= s.scale.x;
    trans.column1 *= s.scale.y;
    trans.column2 *= s.scale.z;
    return pxgMat33Multiply(trans, rot);
}

PxgTransform pxgGetAbsPose(PxgTransform body2World, PxgTransform shape2Actor, PxgTransform body2Actor)
{
    const PxgTransform t0 = pxgTransformMul(pxgTransformInverse(body2Actor), shape2Actor);
    return pxgTransformMul(body2World, t0);
}

PxgVec3 pxgBasisExtent(PxgMat33 basis, PxgVec3 extent)
{
    const PxgVec3 c0 = basis.column0 * extent.x;
    const PxgVec3 c1 = basis.column1 * extent.y;
    const PxgVec3 c2 = basis.column2 * extent.z;

    PxgVec3 w;
    w.x = abs(c0.x) + abs(c1.x) + abs(c2.x);
    w.y = abs(c0.y) + abs(c1.y) + abs(c2.y);
    w.z = abs(c0.z) + abs(c1.z) + abs(c2.z);
    return w;
}

PxBounds3Mirror pxgBoundsTransformFast(PxgTransform transform, PxBounds3Mirror bounds)
{
    const PxgVec3 center = (bounds.minimum + bounds.maximum) * 0.5f;
    const PxgVec3 extents = (bounds.maximum - bounds.minimum) * 0.5f;
    const PxgVec3 w = pxgBasisExtent(pxgMat33FromQuat(transform.q), extents);

    PxBounds3Mirror r;
    r.minimum = pxgTransformTransformPoint(transform, center) - w;
    r.maximum = pxgTransformTransformPoint(transform, center) + w;
    return r;
}

void pxgSetTransformCache(PxsCachedTransformMirror* cacheArray, PxgTransform transform, uint flags, uint index)
{
    cacheArray[index].transform = transform;
    cacheArray[index].flags = flags;
}

void pxgUpdateBounds(PxgShapeSim shapeSim, PxgShape* convexShapes, PxBounds3Mirror* boundsArray,
    PxgTransform pose, uint index)
{
    const PxBounds3Mirror localBound = shapeSim.mLocalBounds;
    switch (shapeSim.mShapeType)
    {
    case PXG_GEO_SPHERE:
    {
        boundsArray[index].minimum = pose.p + localBound.minimum;
        boundsArray[index].maximum = pose.p + localBound.maximum;
        break;
    }
    case PXG_GEO_CAPSULE:
    {
        const float radius = localBound.maximum.y;
        const float halfHeight = localBound.maximum.x - radius;
        const PxgVec3 d = pxgMat33FromQuat(pose.q).column0;
        PxgVec3 extents;
        extents.x = abs(d.x) * halfHeight + radius;
        extents.y = abs(d.y) * halfHeight + radius;
        extents.z = abs(d.z) * halfHeight + radius;
        boundsArray[index].minimum = pose.p - extents;
        boundsArray[index].maximum = pose.p + extents;
        break;
    }
    case PXG_GEO_BOX:
    {
        const PxgVec3 halfExtents = localBound.maximum;
        const PxgVec3 extents = pxgBasisExtent(pxgMat33FromQuat(pose.q), halfExtents);
        boundsArray[index].minimum = pose.p - extents;
        boundsArray[index].maximum = pose.p + extents;
        break;
    }
    case PXG_GEO_CONVEXMESH:
    {
        const uint hullIndex = shapeSim.mHullDataIndex;
        if (hullIndex != 0xffffffffu)
        {
            const PxgShape shape = convexShapes[hullIndex];
            PxgMat33 rot = pxgMat33FromQuat(pose.q);
            if (!pxgMeshScaleIsIdentity(shape.scale))
                rot = pxgMat33Multiply(rot, pxgMeshScaleToMat33(shape.scale));

            const uint64_t convexPtr = shape.hullOrMeshPtr;
            const uint4 tmp = *((uint4*)(convexPtr) + 1);
            float4* pVertices = (float4*)(convexPtr + 16ull + 16ull + 16ull);

            const uint nbHullVertices = (tmp.x & 0xffffu) >> 8;

            PxgVec3 minV = pxgVec3(PXG_ARTI_MAX_F32, PXG_ARTI_MAX_F32, PXG_ARTI_MAX_F32);
            PxgVec3 maxV = pxgVec3(-PXG_ARTI_MAX_F32, -PXG_ARTI_MAX_F32, -PXG_ARTI_MAX_F32);

            for (uint i = 0u; i < nbHullVertices; ++i)
            {
                const float4 vf = pVertices[i];
                const PxgVec3 v = pxgVec3(vf.x, vf.y, vf.z);
                const PxgVec3 vertexV = pxgMat33Transform(rot, v);
                minV = pxgMinimum(minV, vertexV);
                maxV = pxgMaximum(maxV, vertexV);
            }

            maxV += pose.p;
            minV += pose.p;

            boundsArray[index].minimum = minV;
            boundsArray[index].maximum = maxV;
        }
        else
        {
            boundsArray[index] = pxgBoundsTransformFast(pose, localBound);
        }
        break;
    }
    default:
    {
        boundsArray[index] = pxgBoundsTransformFast(pose, localBound);
        break;
    }
    }
}

void pxgUpdateCacheAndBound(PxgTransform absPos, PxgShapeSim shapeSim, uint index,
    PxsCachedTransformMirror* cacheArray, PxBounds3Mirror* boundsArray, PxgShape* shapes, bool isBP)
{
    pxgSetTransformCache(cacheArray, absPos, 0u, index);
    if (isBP)
        pxgUpdateBounds(shapeSim, shapes, boundsArray, absPos, index);
}

// ---------------------------------------------------------------------------
// articulationDirectGpuApi.cu

void pxgUpdateKinematicInternal(PxgArticulation articulation,
    uint threadIndexInWarp,
    PxgShapeSim* gShapeSimPool,
    PxgShape* gConvexShapes,
    PxsCachedTransformMirror* gTransformCache,
    PxgNodeIndex* gRigidNodeIndices,
    uint* gShapeIndices,
    uint numShapes,
    PxBounds3Mirror* bounds,
    bool zeroSimOutput)
{
    const PxgArticulationData artiData = articulation.data;
    const uint linkCount = artiData.numLinks;

    const uint bodySimIndex = artiData.bodySimIndex;

    PxgQuat* tempNewParentToChilds = articulation.tempParentToChilds;
    PxgVec3* tempRs = articulation.tempRs;

    PxgTransform* body2Worlds = articulation.linkBody2Worlds;
    DyArticulationJointCore* joints = articulation.joints;
    DyArticulationJointCoreData* jointData = articulation.jointData;

    PxgQuat* relativeQuats = articulation.relativeQuat;
    uint* parents = articulation.parents;

    PxgSpatialSubspaceMatrix* motionMatrix = articulation.motionMatrix;

    // each thread deals with a joint
    for (uint linkID = 1u + threadIndexInWarp; linkID < linkCount; linkID += PXG_ARTI_WARP_SIZE)
    {
        const DyArticulationJointCoreData jointDatum = jointData[linkID];

        const DyArticulationJointCore joint = joints[linkID];

        float* jPosition = &articulation.jointPositions[jointDatum.jointOffset];

        PxgQuat newParentToChild;
        PxgVec3 r;

        const PxgVec3 childOffset = -joint.childPose.p;
        const PxgVec3 parentOffset = joint.parentPose.p;

        const PxgQuat relativeQuat = relativeQuats[linkID];

        switch (joint.jointType)
        {
        case PXG_ARTI_JOINT_PRISMATIC:
        {
            newParentToChild = relativeQuat;
            const PxgVec3 u = motionMatrix[linkID].columns[0].bottom;
            const PxgVec3 e = pxgQuatRotate(newParentToChild, parentOffset);
            const PxgVec3 d = childOffset;

            r = e + d + u * jPosition[0];

            break;
        }
        case PXG_ARTI_JOINT_REVOLUTE:
        case PXG_ARTI_JOINT_REVOLUTE_UNWRAPPED:
        {
            const PxgVec3 u = motionMatrix[linkID].columns[0].top;

            PxgQuat jointRotation = pxgQuatFromAxisAngle(-jPosition[0], u);
            if (jointRotation.w < 0.0f) // shortest angle.
                jointRotation = -jointRotation;

            newParentToChild = pxgQuatGetNormalized(jointRotation * relativeQuat);

            const PxgVec3 e = pxgQuatRotate(newParentToChild, parentOffset);
            const PxgVec3 d = childOffset;
            r = e + d;

            break;
        }
        case PXG_ARTI_JOINT_SPHERICAL:
        {
            PxgQuat jointRotation = pxgQuatIdentity();

            PxgVec3 ang = pxgVec3Zero();
            for (uint d = 0u; d < jointDatum.nbDof; ++d)
            {
                ang += motionMatrix[linkID].columns[d].top * -jPosition[d];
            }
            const float angle = pxgNormalize(ang);

            jointRotation = angle < 1e-10f ? pxgQuatIdentity() : pxgQuatFromAxisAngle(angle, ang);
            if (jointRotation.w < 0.0f)
                jointRotation = -jointRotation;

            newParentToChild = pxgQuatGetNormalized(jointRotation * relativeQuat);

            const PxgVec3 e = pxgQuatRotate(newParentToChild, parentOffset);
            const PxgVec3 d = childOffset;
            r = e + d;
            break;
        }
        case PXG_ARTI_JOINT_FIX:
        {
            // this is fix joint so joint don't have velocity
            newParentToChild = relativeQuat;

            const PxgVec3 e = pxgQuatRotate(newParentToChild, parentOffset);
            const PxgVec3 d = childOffset;

            r = e + d;
            break;
        }
        default:
            break;
        }

        tempNewParentToChilds[linkID] = newParentToChild;
        tempRs[linkID] = r;
    }

    AllMemoryBarrierWithWaveSync();

    if (threadIndexInWarp == 0u)
    {
        for (uint linkID = 1u; linkID < linkCount; ++linkID)
        {
            const uint parent = parents[linkID];

            const PxgTransform pBody2World = body2Worlds[parent];

            const PxgQuat newParentToChild = tempNewParentToChilds[linkID];
            const PxgVec3 r = tempRs[linkID];

            PxgTransform body2World = body2Worlds[linkID];

            body2World.q = pxgQuatGetNormalized(pBody2World.q * pxgQuatConjugate(newParentToChild));
            body2World.p = pBody2World.p + pxgQuatRotate(body2World.q, r);

            // We do NOT calculate updated link velocities if this is the automatic pre-sim
            // updateKinematic call, because we will immediately do it again because we also
            // need to clamp the joint velocities.
            if (zeroSimOutput)
            {
                // link velocity update - unfortunately also dependent on parent position and velocity.
                PxgSpatialVector parentVel = articulation.motionVelocities[parent];
                const PxgVec3 c2p = body2World.p - pBody2World.p;
                PxgSpatialVector linkVelocity = pxgTranslateSpatialVector(-c2p, parentVel);

                const DyArticulationJointCoreData jointDatum = jointData[linkID];
                float* jVelocity = &articulation.jointVelocities[jointDatum.jointOffset];
                for (uint ind = 0u; ind < jointDatum.nbDof; ++ind)
                {
                    const PxgSpatialVector worldCol = pxgSpatialVectorRotate(motionMatrix[linkID].columns[ind], body2World);
                    const float jVel = jVelocity[ind];
                    linkVelocity += worldCol * jVel;
                }

                articulation.motionVelocities[linkID] = linkVelocity;
            }

            body2Worlds[linkID] = body2World;
        }
    }

    AllMemoryBarrierWithWaveSync();

    if (zeroSimOutput)
    {
        const uint numLinks = articulation.data.numLinks;
        const uint numDofs = articulation.data.numJointDofs;
        float* linkAccelData = (float*)articulation.motionAccelerations;
        float* linkIncomingJointForceData = (float*)articulation.linkIncomingJointForces;

        const uint numRealsForSpatialVector = 6u;
        const uint maxLinksReal = articulation.data.numLinks * numRealsForSpatialVector;
        const uint linkCountReal = numLinks * numRealsForSpatialVector;

        for (uint index = threadIndexInWarp; index < max(numDofs, maxLinksReal); index += PXG_ARTI_WARP_SIZE)
        {
            if (index < linkCountReal)
            {
                linkAccelData[index] = 0.0f;
                linkIncomingJointForceData[index] = 0.0f;
            }

            if (index < numDofs)
            {
                articulation.jointAccelerations[index] = 0.0f;
            }
        }
    }

    if (numShapes == 0u)
    {
        // guard against no actors have shapes in scene, in which case gRigidNodeIndices, etc.
        // would have zero elements
        return;
    }

    PxgTransform* linkBody2Actors = articulation.linkBody2Actors;

    // each thread deals with a link
    for (uint linkID = threadIndexInWarp; linkID < linkCount; linkID += PXG_ARTI_WARP_SIZE)
    {
        const PxgNodeIndex linkNodeIndex = pxgNodeIndexMake(bodySimIndex, linkID);
        const PxgTransform body2World = body2Worlds[linkID];
        const PxgTransform body2Actor = linkBody2Actors[linkID];

        // this will search for the first pos for the matched node index
        uint pos = pxgBinarySearchNodeIndex(gRigidNodeIndices, numShapes, linkNodeIndex);

        // go backward through the sorted rigid node index array which has an entry for each
        // shape of the link, and update the shape if it belongs to the link, i.e. the rigid
        // node index matches the link node index
        while (pos != 0xffffffffu && pxgNodeIndexEqual(gRigidNodeIndices[pos], linkNodeIndex))
        {
            const uint shapeIndex = gShapeIndices[pos];
            if (shapeIndex != 0xffffffffu)
            {
                const PxgShapeSim shapeSim = gShapeSimPool[shapeIndex];

                const PxgTransform absPos = pxgGetAbsPose(body2World, shapeSim.mTransform, body2Actor);

                // update broad phase bound, transform cache
                pxgUpdateCacheAndBound(absPos, shapeSim, shapeIndex, gTransformCache, bounds, gConvexShapes, true);
            }
            pos--;
        }
    }
}
#endif
