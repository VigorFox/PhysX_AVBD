// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Mirror of avbdRigidPrediction() in DyAvbdRigidPrediction.h.
//
// Portable ABI: the input is addressed by index into `gAvbd.input` rather than
// by a raw device pointer (see abi.slang).

#ifndef AVBD_SLANG_PREDICTION_H
#define AVBD_SLANG_PREDICTION_H

#include "avbd_math.slang"

AvbdPredictionResult avbdRigidPrediction(uint index, AvbdVec3 gravity, float dt)
{
    const AvbdPredictionInput b = gAvbd.input[index];
    AvbdPredictionResult result;
    result.metric.massInvH2 = 0.0f;
    result.metric.inertiaWorldInvH2 = avbdMat33Zero();
    if (b.inverseMass > 0.0f && dt > 0.0f)
    {
        const float invH2 = 1.0f / (dt * dt);
        result.metric.massInvH2 = invH2 / b.inverseMass;
        AvbdVec3 diagonal = avbdVecZero();
        for (uint i = 0; i < 3; ++i)
        {
            if (avbdGet(b.inverseInertia, i) > 0.0f)
                avbdSet(diagonal, i, 1.0f / avbdGet(b.inverseInertia, i));
        }
        const AvbdMat33 rotation = avbdMat33FromQuat(b.rotation);
        result.metric.inertiaWorldInvH2 = avbdMat33Scale(
            avbdMat33Multiply(avbdMat33Multiply(rotation, avbdMat33Diagonal(diagonal)),
                avbdMat33Transpose(rotation)),
            invH2);
    }
    result.motion.velocity = b.velocity + gravity * dt * b.accelerationScale;
    result.motion.angularVelocity = b.angularVelocity;
    const float linearSq = avbdMagnitudeSquared(result.motion.velocity);
    const float angularSq = avbdMagnitudeSquared(result.motion.angularVelocity);
    if (linearSq > 3.402823466e+38f) result.motion.velocity *= sqrt(3.402823466e+38f / linearSq);
    if (angularSq > 3.402823466e+38f) result.motion.angularVelocity *= sqrt(3.402823466e+38f / angularSq);
    result.motion.target = b.position + result.motion.velocity * dt;
    const AvbdVec3 halfW = result.motion.angularVelocity * (0.5f * dt);
    result.motion.rotationTarget = b.rotation + avbdQuat(halfW.x, halfW.y, halfW.z, 0.0f) * b.rotation;
    avbdQuatNormalize(result.motion.rotationTarget);
    return result;
}

#endif
