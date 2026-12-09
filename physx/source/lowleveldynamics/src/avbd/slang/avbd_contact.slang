// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Mirror of DyAvbdRigidContactKernels.cuh. The four position-AL kernels keep
// the reference launch geometry: predict/condition/primal/dual, same-color
// in-place Gauss-Seidel, one shared dual per row.
//
// Portable ABI (see abi.slang): solver state is addressed by index into
// `gAvbd`, and the launch scalars arrive as `AvbdUniforms`.

#ifndef AVBD_SLANG_CONTACT_H
#define AVBD_SLANG_CONTACT_H

#include "avbd_math.slang"
#include "avbd_prediction.slang"

static const float AVBD_CONTACT_PENALTY_MIN = 1.0e2f;
static const float AVBD_CONTACT_PENALTY_MAX = 1.0e9f;
static const float AVBD_CONTACT_CONDITIONING = 2.0f;
static const float AVBD_GAMMA = 0.999f;
static const float AVBD_ALPHA = 0.99f;
static const float AVBD_REG = 1.0e-6f;
static const float AVBD_KERNEL_LDLT_REG = 1.0e-6f;

// The row and graph tables are patched in 16-byte chunks. The patch stream is
// a transient upload rather than solver state, so it binds as its own globals;
// the chunk views alias `gAvbd.rows` and `gAvbd.offsets` and are the only
// writers in the predict dispatch.
RWStructuredBuffer<AvbdInputPatch> gAvbdPatches;
RWStructuredBuffer<AvbdInputChunk> gAvbdRowChunks;
RWStructuredBuffer<AvbdInputChunk> gAvbdGraphChunks;

struct AvbdContactPotential
{
    float energy;
    float gradient;
    float curvature;
};

struct AvbdRotationPotential
{
    float energy;
    AvbdVec3 gradient;
    AvbdVec3 coordinate;
    AvbdVec3 conjugate;
    AvbdMat33 gaussNewton;
};

AvbdContactPotential avbdContactPotentialZero()
{
    AvbdContactPotential p;
    p.energy = 0.0f;
    p.gradient = 0.0f;
    p.curvature = 0.0f;
    return p;
}

void avbdApplyContactPenaltyFloor(inout float rho, float floorValue)
{
    if (isfinite(floorValue) && floorValue > 0.0f &&
        (rho <= AVBD_CONTACT_PENALTY_MIN || rho < floorValue))
        rho = min(AVBD_CONTACT_PENALTY_MAX, floorValue);
}

// PxAbs(Fn) * mu, then clamp the 2D tangential impulse to the Coulomb disc.
float avbdProjectCoulomb(float Fn, float mu, inout float Ft0, inout float Ft1)
{
    if (mu <= 0.0f || Fn == 0.0f)
    {
        Ft0 = 0.0f;
        Ft1 = 0.0f;
        return 0.0f;
    }
    const float bound = abs(Fn) * mu;
    const float len = sqrt(Ft0 * Ft0 + Ft1 * Ft1);
    if (len > bound && len > 1.0e-20f)
    {
        const float s = bound / len;
        Ft0 *= s;
        Ft1 *= s;
        return s;
    }
    return 1.0f;
}

void avbdRestoreContactDual(inout AvbdVec3 force, inout AvbdVec3 penalty,
    AvbdVec3 oldForce, AvbdVec3 oldPenalty, AvbdVec3 oldT0, AvbdVec3 oldT1,
    AvbdVec3 t0, AvbdVec3 t1, float mu)
{
    const float warm = AVBD_ALPHA * AVBD_GAMMA;
    for (uint k = 0; k < 3; ++k)
        avbdSet(penalty, k, max(avbdGet(penalty, k),
            clamp(avbdGet(oldPenalty, k) * AVBD_GAMMA, AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MAX)));
    const AvbdVec3 ft = oldT0 * oldForce.y + oldT1 * oldForce.z;
    force = avbdVec(min(0.0f, oldForce.x * warm), avbdDot(t0, ft) * warm, avbdDot(t1, ft) * warm);
    avbdProjectCoulomb(force.x, mu, force.y, force.z);
}

float avbdPositionTangents(float fn, float mu, float c0, float c1,
    float rho0, float rho1, float lambda0, float lambda1, inout float f0, inout float f1, out bool stick)
{
    f0 = rho0 * c0 + lambda0;
    f1 = rho1 * c1 + lambda1;
    stick = sqrt(f0 * f0 + f1 * f1) <= abs(fn) * mu;
    return avbdProjectCoulomb(fn, mu, f0, f1);
}

float avbdGrowContactPenalty(float rho, float beta, float residual)
{
    return min(AVBD_CONTACT_PENALTY_MAX, rho + beta * abs(residual));
}

// Integral of clamp(penalty*C + lambda, minForce, 0). lambda is frozen during primal.
AvbdContactPotential avbdUnilateralContactPotential(float C, float penalty, float lambda, float minForce)
{
    AvbdContactPotential result = avbdContactPotentialZero();
    if (!(penalty > 0.0f))
        return result;
    const float shifted = C + lambda / penalty;
    if (shifted >= 0.0f)
        return result;
    const float lower = min(0.0f, minForce);
    const float saturation = lower / penalty;
    if (shifted < saturation)
    {
        result.energy = lower * (shifted - 0.5f * saturation);
        result.gradient = lower;
        return result;
    }
    result.gradient = penalty * shifted;
    result.energy = 0.5f * result.gradient * shifted;
    result.curvature = penalty;
    return result;
}

float avbdLiveAxisResponse(float invMass, AvbdVec3 invInertia,
    AvbdQuat start, AvbdQuat live, AvbdVec3 axis, AvbdVec3 rLocal)
{
    float w = invMass;
    const AvbdVec3 jAng = avbdCross(avbdQuatRotate(live, rLocal), axis);
    const AvbdVec3 jAngLocal = avbdQuatRotateInv(start, jAng);
    w += jAngLocal.x * jAngLocal.x * invInertia.x;
    w += jAngLocal.y * jAngLocal.y * invInertia.y;
    w += jAngLocal.z * jAngLocal.z * invInertia.z;
    return w;
}

void avbdApplyDelta(inout AvbdTransform b, AvbdVec3 dp, AvbdVec3 dth)
{
    b.p += dp;
    const AvbdQuat dq = avbdQuat(dth.x * 0.5f, dth.y * 0.5f, dth.z * 0.5f, 0.0f);
    b.q = b.q + dq * b.q;
    avbdQuatNormalize(b.q);
}

AvbdVec3 avbdQuatDeltaApply(AvbdQuat q0, AvbdQuat q1)
{
    AvbdQuat qerr = q1 * avbdQuatConjugate(q0);
    if (qerr.w < 0.0f)
        qerr = -qerr;
    return avbdVec(qerr.x * 2.0f, qerr.y * 2.0f, qerr.z * 2.0f);
}

AvbdRotationPotential avbdRotationInertialPotential(AvbdQuat target, AvbdQuat candidate, AvbdMat33 inertia)
{
    AvbdQuat error = candidate * avbdQuatConjugate(target);
    if (error.w < 0.0f)
        error = -error;
    const AvbdVec3 v = avbdVec(error.x, error.y, error.z);
    const AvbdVec3 residual = v * 2.0f;
    const AvbdMat33 jacobian = avbdMat33(
        avbdVec(error.w, -v.z, v.y),
        avbdVec(v.z, error.w, -v.x),
        avbdVec(-v.y, v.x, error.w));
    AvbdRotationPotential result;
    // A quadratic depends on the symmetric part of I. World-frame products
    // may round its two triangles differently; the gradient and metric must
    // still differentiate the same energy.
    AvbdMat33 symmetricInertia = inertia;
    for (uint r = 0; r < 3; ++r)
    {
        for (uint c = 0; c < r; ++c)
        {
            const float s = 0.5f * (avbdMat33Element(inertia, r, c) + avbdMat33Element(inertia, c, r));
            avbdMat33SetElement(symmetricInertia, r, c, s);
            avbdMat33SetElement(symmetricInertia, c, r, s);
        }
    }
    const AvbdVec3 weightedResidual = avbdMat33Transform(symmetricInertia, residual);
    result.coordinate = residual;
    result.conjugate = weightedResidual;
    result.energy = 0.5f * avbdDot(residual, weightedResidual);
    result.gradient = avbdVec(
        avbdDot(jacobian.column0, weightedResidual),
        avbdDot(jacobian.column1, weightedResidual),
        avbdDot(jacobian.column2, weightedResidual));
    const AvbdMat33 weightedJacobian = avbdMat33Multiply(symmetricInertia, jacobian);
    for (uint r = 0; r < 3; ++r)
    {
        for (uint c = 0; c <= r; ++c)
        {
            const float e = avbdDot(avbdMat33Column(jacobian, r), avbdMat33Column(weightedJacobian, c));
            avbdMat33SetElement(result.gaussNewton, r, c, e);
            avbdMat33SetElement(result.gaussNewton, c, r, e);
        }
    }
    return result;
}

void avbdKernelFactor6(inout float A[6][6], inout float L[6][6])
{
    for (uint i = 0; i < 6; ++i)
        for (uint j = 0; j < 6; ++j)
            L[i][j] = 0.0f;
    for (uint i = 0; i < 6; ++i)
    {
        for (uint j = i; j < 6; ++j)
        {
            float sum = A[i][j];
            for (uint k = 0; k < i; ++k)
                sum -= L[i][k] * L[j][k];
            if (i == j)
            {
                if (sum <= AVBD_KERNEL_LDLT_REG)
                    sum = AVBD_KERNEL_LDLT_REG;
                L[i][i] = sqrt(sum);
            }
            else
                L[j][i] = sum / L[i][i];
        }
    }
}

bool avbdKernelBacksolve6(float L[6][6], float b[6], out float x[6])
{
    float y[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0; i < 6; ++i)
    {
        float sum = b[i];
        for (uint k = 0; k < i; ++k)
            sum -= L[i][k] * y[k];
        y[i] = sum / L[i][i];
    }
    for (int i = 5; i >= 0; --i)
    {
        float sum = y[uint(i)];
        for (uint k = uint(i) + 1; k < 6; ++k)
            sum -= L[k][uint(i)] * x[k];
        x[uint(i)] = sum / L[uint(i)][uint(i)];
    }
    for (uint i = 0; i < 6; ++i)
    {
        if (!isfinite(x[i]))
            return false;
    }
    return true;
}

bool avbdKernelLdlt6(inout float A[6][6], float b[6], out float x[6])
{
    float L[6][6];
    avbdKernelFactor6(A, L);
    return avbdKernelBacksolve6(L, b, x);
}

// ---------------------------------------------------------------------------
// Row primitives

AvbdVec3 avbdContactCoordinates(AvbdUniforms uniforms, uint rowIndex)
{
    const AvbdDeviceContact row = gAvbd.rows[rowIndex];
    AvbdVec3 normalPoint[2];
    AvbdVec3 slip = avbdVecZero();
    for (uint side = 0; side < 2; ++side)
    {
        normalPoint[side] = row.normalArms[side];
        const uint b = row.bodies[side];
        if (b == AVBD_MAX_U32) continue;
        const AvbdTransform pose = gAvbd.poses[b];
        const AvbdPredictionInput start = gAvbd.input[b];
        normalPoint[side] = avbdTransformPoint(pose, row.normalArms[side]);
        const AvbdVec3 travel = avbdTransformPoint(pose, row.tangentArms[side]) -
            (start.position + avbdQuatRotate(start.rotation, row.tangentArms[side]));
        slip += side != 0u ? -travel : travel;
    }
    return avbdVec(
        avbdDot(row.axes[0], normalPoint[0] - normalPoint[1]) + row.offset -
            AVBD_ALPHA * min(row.normalC0, 0.0f),
        (1.0f - AVBD_ALPHA) * row.tangentC0 + avbdDot(row.axes[1], slip),
        (1.0f - AVBD_ALPHA) * row.tangentC1 + avbdDot(row.axes[2], slip));
}

AvbdVec3 avbdContactForce(AvbdDeviceContact row, AvbdDeviceDual dual, AvbdVec3 c, out bool stick)
{
    AvbdVec3 f;
    f.x = avbdUnilateralContactPotential(c.x, dual.penalty.x, dual.force.x, row.minForce).gradient;
    avbdPositionTangents(f.x, row.friction, c.y, c.z, dual.penalty.y, dual.penalty.z,
        dual.force.y, dual.force.z, f.y, f.z, stick);
    return f;
}

float avbdContactMobility(AvbdUniforms uniforms, uint rowIndex, uint axis)
{
    const AvbdDeviceContact row = gAvbd.rows[rowIndex];
    float w = 0.0f;
    for (uint side = 0; side < 2; ++side)
    {
        const uint b = row.bodies[side];
        if (b == AVBD_MAX_U32) continue;
        const AvbdPredictionInput body = gAvbd.input[b];
        w += avbdLiveAxisResponse(body.inverseMass, body.inverseInertia, body.rotation, gAvbd.poses[b].q,
            row.axes[axis], axis != 0u ? row.tangentArms[side] : row.normalArms[side]);
    }
    return isfinite(w) && w > 1.e-12f ? w : 0.0f;
}

void avbdConditionTangents(AvbdUniforms uniforms, uint rowIndex, inout AvbdDeviceDual dual)
{
    const float w0 = avbdContactMobility(uniforms, rowIndex, 1u);
    const float w1 = avbdContactMobility(uniforms, rowIndex, 2u);
    if (w0 > 0.0f && w1 > 0.0f)
    {
        const float scale = AVBD_CONTACT_CONDITIONING * (1.0f / (uniforms.dt * uniforms.dt));
        avbdApplyContactPenaltyFloor(dual.penalty.y, scale / w0);
        avbdApplyContactPenaltyFloor(dual.penalty.z, scale / w1);
    }
}

// ---------------------------------------------------------------------------
// Kernels

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdContactPredict(AvbdUniforms uniforms, uint count, AvbdVec3 gravity,
    uint patchCount, uint rowPatches, uint3 tid : SV_DispatchThreadID)
{
    const uint b = tid.x;
    // Prediction reads only body input. Apply independent row/table patches
    // here; the next stream launch is the first consumer of either output.
    if (b < patchCount)
    {
        const AvbdInputPatch patch = gAvbdPatches[b];
        if (b < rowPatches) gAvbdRowChunks[patch.index] = patch.value;
        else gAvbdGraphChunks[patch.index] = patch.value;
    }
    if (b >= count) return;
    const AvbdPredictionResult prediction = avbdRigidPrediction(b, gravity, uniforms.dt);
    const AvbdInertialMotion target = prediction.motion;
    const AvbdInertialMetric metric = prediction.metric;
    if (!avbdVecIsFinite(target.target) || !isfinite(target.rotationTarget.x) ||
        !isfinite(target.rotationTarget.y) || !isfinite(target.rotationTarget.z) ||
        !isfinite(target.rotationTarget.w) || !avbdVecIsFinite(target.velocity) ||
        !avbdVecIsFinite(target.angularVelocity) || !isfinite(metric.massInvH2) ||
        !avbdMat33IsFinite(metric.inertiaWorldInvH2))
        gAvbd.invalid[0].or(1u);
    gAvbd.motion[b] = target;
    gAvbd.metric[b] = metric;
    gAvbd.poses[b] = avbdTransform(target.target, target.rotationTarget);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdContactCondition(AvbdUniforms uniforms, uint count, uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= count) return;
    const AvbdDeviceContact row = gAvbd.rows[i];
    AvbdDeviceDual dual = row.initial;
    if (row.previous != AVBD_MAX_U32)
    {
        const AvbdDeviceHistory old = gAvbd.previous[row.previous];
        avbdRestoreContactDual(dual.force, dual.penalty, old.dual.force, old.dual.penalty,
            old.t0, old.t1, row.axes[1], row.axes[2], row.friction);
    }
    const float w = avbdContactMobility(uniforms, i, 0u);
    if (w > 0.0f) avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (w * uniforms.dt * uniforms.dt));
    if (dual.force.x < 0.0f) avbdConditionTangents(uniforms, i, dual);
    gAvbd.dual[i] = dual;
}

// A lane owns the full local Rigid6 equation. The packed CSR and the launch
// boundary between colors guarantee no neighbor observes a partially updated pose.
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdContactPrimal(AvbdUniforms uniforms, uint begin, uint count, uint3 tid : SV_DispatchThreadID)
{
    const uint lane = tid.x;
    if (lane >= count) return;
    const uint b = gAvbd.blocks[begin + lane];
    const uint end = gAvbd.offsets[b + 1];
    if (gAvbd.offsets[b] == end) return;
    AvbdTransform pose = gAvbd.poses[b];
    const AvbdInertialMotion target = gAvbd.motion[b];
    const AvbdInertialMetric metric = gAvbd.metric[b];
    const AvbdRotationPotential rotation =
        avbdRotationInertialPotential(target.rotationTarget, pose.q, metric.inertiaWorldInvH2);
    float h[6][6];
    for (uint i = 0; i < 6; ++i)
        for (uint j = 0; j < 6; ++j)
            h[i][j] = 0.0f;
    float rhs[6];
    const AvbdVec3 linear = (pose.p - target.target) * metric.massInvH2;
    for (uint j = 0; j < 3; ++j)
    {
        h[j][j] = metric.massInvH2;
        rhs[j] = -avbdGet(linear, j);
        rhs[j + 3] = -avbdGet(rotation.gradient, j);
        for (uint k = 0; k < 3; ++k) h[j + 3][k + 3] = avbdMat33Element(rotation.gaussNewton, k, j);
    }
    for (uint slot = gAvbd.offsets[b]; slot < end; ++slot)
    {
        const uint i = gAvbd.incidences[slot];
        const AvbdDeviceContact row = gAvbd.rows[i];
        const AvbdDeviceDual dual = gAvbd.dual[i];
        bool stick;
        const AvbdVec3 f = avbdContactForce(row, dual, avbdContactCoordinates(uniforms, i), stick);
        const uint side = row.bodies[0] == b ? 0u : 1u;
        const AvbdVec3 normalArm = avbdQuatRotate(pose.q, row.normalArms[side]);
        const AvbdVec3 tangentArm = avbdQuatRotate(pose.q, row.tangentArms[side]);
        for (uint axis = 0; axis < 3; ++axis)
        {
            const AvbdVec3 v = side != 0u ? -row.axes[axis] : row.axes[axis];
            const AvbdVec3 w = avbdCross(axis != 0u ? tangentArm : normalArm, v);
            const float j[6] = {v.x, v.y, v.z, w.x, w.y, w.z};
            for (uint a = 0; a < 6; ++a)
            {
                rhs[a] -= j[a] * avbdGet(f, axis);
                for (uint k = a; k < 6; ++k) h[a][k] += avbdGet(dual.penalty, axis) * j[a] * j[k];
            }
        }
    }
    for (uint j = 0; j < 6; ++j) h[j][j] += AVBD_REG;
    float x[6];
    if (!avbdKernelLdlt6(h, rhs, x))
    {
        gAvbd.invalid[0].or(1u);
        return;
    }
    avbdApplyDelta(pose, avbdVec(x[0], x[1], x[2]), avbdVec(x[3], x[4], x[5]));
    if (!avbdTransformIsFinite(pose))
    {
        gAvbd.invalid[0].or(1u);
        return;
    }
    gAvbd.poses[b] = pose;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdContactDual(AvbdUniforms uniforms, uint count, uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= count) return;
    const AvbdDeviceContact row = gAvbd.rows[i];
    AvbdDeviceDual dual = gAvbd.dual[i];
    const AvbdVec3 c = avbdContactCoordinates(uniforms, i);
    bool stick;
    const AvbdVec3 f = avbdContactForce(row, dual, c, stick);
    const bool newlyLoaded = f.x < 0.0f && dual.force.x >= 0.0f;
    if (f.x < 0.0f) dual.penalty.x = avbdGrowContactPenalty(dual.penalty.x, uniforms.beta, c.x);
    if (stick)
    {
        dual.penalty.y = avbdGrowContactPenalty(dual.penalty.y, uniforms.beta, c.y);
        dual.penalty.z = avbdGrowContactPenalty(dual.penalty.z, uniforms.beta, c.z);
    }
    if (newlyLoaded) avbdConditionTangents(uniforms, i, dual);
    dual.force = f;
    dual.stick = stick ? 1u : 0u;
    if (!avbdVecIsFinite(c) || !avbdVecIsFinite(f) || !avbdVecIsFinite(dual.penalty))
        gAvbd.invalid[0].or(1u);
    gAvbd.dual[i] = dual;
}

#endif
