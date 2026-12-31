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

// Implicit midpoint in principal momentum coordinates. The Cayley rotation
// by h*D*m carries 2*m-L back to L, preserving world momentum and energy.
// Use double only for enabled, freely rotating bodies. No state is committed
// if the inertia is singular or the bounded Newton solve fails.
PX_CUDA_CALLABLE PX_INLINE bool avbdFreeTop(const PxQuat& rotation, const PxVec3& inverseInertia,
	PxReal dt, AvbdInertialMotion& motion)
{
	if(inverseInertia.minElement() <= 0 || motion.angularVelocity.isZero()) return false;
	const PxVec3d d(inverseInertia.x, inverseInertia.y, inverseInertia.z);
	const PxQuatd q = PxQuatd(rotation.x, rotation.y, rotation.z, rotation.w).getNormalized();
	const PxVec3& w = motion.angularVelocity;
	const PxVec3d local = q.rotateInv(PxVec3d(w.x, w.y, w.z));
	const PxVec3d start(local.x / d.x, local.y / d.y, local.z / d.z);
	const double half = 0.5 * dt;
	const PxVec3d k = PxVec3d(d.z - d.y, d.x - d.z, d.y - d.x) * half;
	PxVec3d m = start;
	for(PxU32 step = 0; step < 8; ++step)
	{
		const PxVec3d residual = m - start - m.cross(d.multiply(m)) * half;
		if(residual.magnitudeSquared() <= 1.e-26 * start.magnitudeSquared())
		{
			const PxVec3d spin = d.multiply(m) * half;
			const PxQuatd end = (q * PxQuatd(spin.x, spin.y, spin.z, 1.0)).getNormalized();
			const PxVec3d world = end.rotate(d.multiply(m * 2.0 - start));
			const PxVec3 next(PxReal(world.x), PxReal(world.y), PxReal(world.z));
			if(!next.isFinite() || !end.isFinite()) return false;
			motion.rotationTarget = PxQuat(PxReal(end.x), PxReal(end.y), PxReal(end.z), PxReal(end.w));
			motion.angularVelocity = next;
			return true;
		}
		const PxVec3d x(1, -k.y*m.z, -k.z*m.y);
		const PxVec3d y(-k.x*m.z, 1, -k.z*m.x);
		const PxVec3d z(-k.x*m.y, -k.y*m.x, 1);
		const double det = x.dot(y.cross(z));
		if(PxAbs(det) < 1.e-14) return false;
		m -= PxVec3d(y.cross(z).dot(residual), z.cross(x).dot(residual), x.cross(y).dot(residual)) / det;
	}
	return false;
}

// Clamp incoming motion before it can move the target. Prescribed endpoints
// bypass prediction. Damping still applies once, at velocity publication.
PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdPredictionResult avbdRigidPrediction(
	const AvbdPredictionInput& b, const PxVec3& gravity, PxReal dt,
	PxReal linearLimitSq = PX_MAX_F32, PxReal angularLimitSq = PX_MAX_F32, bool gyroscopic = false)
{
	AvbdPredictionResult result;
	result.metric.massInvH2 = 0;
	result.metric.inertiaWorldInvH2 = PxMat33(PxZero);
	result.metric.invInertiaWorld = PxMat33(PxZero);
	result.motion.angularVelocity = b.angularVelocity;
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
	const PxReal linearSq = result.motion.velocity.magnitudeSquared();
	const PxReal angularSq = result.motion.angularVelocity.magnitudeSquared();
	if(linearSq > linearLimitSq) result.motion.velocity *= PxSqrt(linearLimitSq / linearSq);
	if(angularSq > angularLimitSq) result.motion.angularVelocity *= PxSqrt(angularLimitSq / angularSq);
	result.motion.target = b.position + result.motion.velocity * dt;
	if(gyroscopic && b.inverseMass > 0 && dt > 0 && avbdFreeTop(b.rotation, b.inverseInertia, dt, result.motion))
	{
		const PxReal nextSq = result.motion.angularVelocity.magnitudeSquared();
		if(nextSq > angularLimitSq) result.motion.angularVelocity *= PxSqrt(angularLimitSq / nextSq);
		return result;
	}
	const PxVec3 halfW = result.motion.angularVelocity * (0.5f * dt);
	result.motion.rotationTarget = b.rotation + PxQuat(halfW.x, halfW.y, halfW.z, 0) * b.rotation;
	result.motion.rotationTarget.normalize();
	return result;
}
} }
#endif
