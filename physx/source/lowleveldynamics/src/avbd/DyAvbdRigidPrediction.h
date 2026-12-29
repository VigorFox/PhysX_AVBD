// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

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
	PxMat33 invInertiaWorld;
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
	result.metric.invInertiaWorld = PxMat33(PxZero);
	if(b.inverseMass > 0 && dt > 0)
	{
		const PxReal invH2 = 1 / (dt * dt);
		result.metric.massInvH2 = invH2 / b.inverseMass;
		PxVec3 diagonal(0);
		for(PxU32 i = 0; i < 3; ++i)
			if(b.inverseInertia[i] > 0)
				diagonal[i] = 1 / b.inverseInertia[i];
		const PxMat33 rotation(b.rotation);
		const PxMat33 rotT = rotation.getTranspose();
		result.metric.inertiaWorldInvH2 = (rotation * PxMat33::createDiagonal(diagonal) * rotT) * invH2;
		result.metric.invInertiaWorld = rotation * PxMat33::createDiagonal(b.inverseInertia) * rotT;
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
