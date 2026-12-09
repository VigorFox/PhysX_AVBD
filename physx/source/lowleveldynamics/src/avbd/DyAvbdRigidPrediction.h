// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef DY_AVBD_RIGID_PREDICTION_H
#define DY_AVBD_RIGID_PREDICTION_H

#include "foundation/PxMat33.h"

namespace physx { namespace Dy {

struct AvbdPredictionInput
{
	PxVec3 position;
	PxQuat rotation;
	PxVec3 velocity, angularVelocity, inverseInertia;
	PxReal inverseMass, accelerationScale;
};

struct AvbdVelocityLimits { PxReal linearDecay, angularDecay, linearLimitSq, angularLimitSq; };

struct AvbdInertialMotion
{
	PxVec3 target;
	PxQuat rotationTarget;
	PxVec3 velocity, angularVelocity;
};

struct AvbdInertialMetric
{
	PxReal massInvH2;
	PxMat33 inertiaWorldInvH2;
};

struct AvbdPredictionResult
{
	AvbdInertialMotion motion;
	AvbdInertialMetric metric;
};

// Dynamic-body BDF1 objective at the DCD epoch. Authored damping and speed
// limits belong to velocity publication. Prescribed endpoints remain Host inputs.
PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdPredictionResult avbdRigidPrediction(
	const AvbdPredictionInput& b, const PxVec3& gravity, PxReal dt)
{
	AvbdPredictionResult result;
	result.metric.massInvH2 = 0;
	result.metric.inertiaWorldInvH2 = PxMat33(PxZero);
	if(b.inverseMass > 0 && dt > 0)
	{
		const PxReal invH2 = 1 / (dt * dt);
		result.metric.massInvH2 = invH2 / b.inverseMass;
		PxVec3 diagonal(0);
		for(PxU32 i = 0; i < 3; ++i)
			if(b.inverseInertia[i] > 0)
				diagonal[i] = 1 / b.inverseInertia[i];
		const PxMat33 rotation(b.rotation);
		result.metric.inertiaWorldInvH2 = (rotation * PxMat33::createDiagonal(diagonal) * rotation.getTranspose()) * invH2;
	}
	result.motion.velocity = b.velocity + gravity * dt * b.accelerationScale;
	result.motion.angularVelocity = b.angularVelocity;
	const PxReal linearSq = result.motion.velocity.magnitudeSquared();
	const PxReal angularSq = result.motion.angularVelocity.magnitudeSquared();
	if(linearSq > PX_MAX_F32) result.motion.velocity *= PxSqrt(PX_MAX_F32 / linearSq);
	if(angularSq > PX_MAX_F32) result.motion.angularVelocity *= PxSqrt(PX_MAX_F32 / angularSq);
	result.motion.target = b.position + result.motion.velocity * dt;
	const PxVec3 halfW = result.motion.angularVelocity * (0.5f * dt);
	result.motion.rotationTarget = b.rotation + PxQuat(halfW.x, halfW.y, halfW.z, 0) * b.rotation;
	result.motion.rotationTarget.normalize();
	return result;
}
} }
#endif
