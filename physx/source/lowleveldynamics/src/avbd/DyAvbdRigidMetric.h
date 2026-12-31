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

#ifndef DY_AVBD_RIGID_METRIC_H
#define DY_AVBD_RIGID_METRIC_H

#include "foundation/PxMat33.h"
#include "foundation/PxQuat.h"
#include <cmath>

namespace physx
{
namespace Dy
{
PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal avbdLiveAxisResponse(PxReal invMass,const PxVec3& invInertia,
    const PxQuat& start,const PxQuat& live,const PxVec3& axis,const PxVec3& rLocal)
{
	PxReal w = invMass;
	// The contact Jacobian belongs to the live nonlinear pose while the
	// inverse-inertia metric is frozen at solve start.  Freezing the arm as
	// well conditions Position-AL with a Hessian from a different pose and is
	// especially visible on large-deformation joint graphs such as chainmail.
	const PxVec3 jAng = live.rotate(rLocal).cross(axis);
	const PxVec3 jAngLocal = start.rotateInv(jAng);
	w += jAngLocal.x * jAngLocal.x * invInertia.x;
	w += jAngLocal.y * jAngLocal.y * invInertia.y;
	w += jAngLocal.z * jAngLocal.z * invInertia.z;
	return w;
}

template<class Pose>
PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdApplyDelta(Pose& b, const PxVec3& dp,
	const PxVec3& dth)
{
	b.p += dp;
	const PxQuat dq(dth.x * 0.5f, dth.y * 0.5f, dth.z * 0.5f, 0.0f);
	b.q = b.q + dq * b.q;
	b.q.normalize();
}

// Inverse of avbdApplyDelta's first-order left multiply q += (dth/2)*q.
// 1D residual must use this chart, not the geodesic log.
PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3 avbdQuatDeltaApply(const PxQuat& q0, const PxQuat& q1)
{
	PxQuat qerr = q1 * q0.getConjugate();
	if(qerr.w < 0.0f)
		qerr = -qerr;
	return PxVec3(qerr.x * 2.0f, qerr.y * 2.0f, qerr.z * 2.0f);
}

PX_FORCE_INLINE PxQuat avbdStoredRotationIncrement(const PxQuat& from,const PxVec3d& delta)
{
    if(delta.isZero())return from;
    const PxQuatd q(from.x,from.y,from.z,from.w),dq(delta.x*.5,delta.y*.5,delta.z*.5,0);
    const PxQuatd result=(q+dq*q).getNormalized();
    return PxQuat(PxReal(result.x),PxReal(result.y),PxReal(result.z),PxReal(result.w));
}
PX_FORCE_INLINE PxVec3d avbdAcceptedRotationDisplacementDouble(const PxQuat& from,const PxQuat& to)
{
    if(from==to || from==-to)return PxVec3d(0);
    const PxQuatd a=PxQuatd(from.x,from.y,from.z,from.w).getNormalized();
    const PxQuatd b=PxQuatd(to.x,to.y,to.z,to.w).getNormalized();PxQuatd d=b*a.getConjugate();
    if(d.w<0)d=-d;const PxVec3d v(d.x,d.y,d.z);const double s=v.magnitude();
    return s>0?v*(2*std::atan2(s,d.w)/s):PxVec3d(0);
}
PX_FORCE_INLINE PxVec3 avbdAcceptedRotationDisplacement(const PxQuat& q0, const PxQuat& q1)
{
	// World logarithm of the actual accepted rotation; this measures its
	// geodesic displacement, not the inverse of the normalized Euler retract.
	PxQuat qerr = q1 * q0.getConjugate();
	if(qerr.w < 0.0f)
		qerr = -qerr;
	const PxReal s = qerr.getImaginaryPart().magnitude();
	if(s == 0.0f)
		return PxVec3(0.0f);
	return qerr.getImaginaryPart() * (2.0f * PxAtan2(s, qerr.w) / s);
}

// A finite positional spring damps material strain, not accumulated world
// displacement projected onto the current tangent. Common finite motion
// leaves C unchanged. The return value uses the existing (k + d/dt) metric.
template<class T> PX_CUDA_CALLABLE PX_FORCE_INLINE T avbdFiniteSpringResidual(T stiffness,
	T dampingOverDt, T current, T initial, T targetStep)
{
	return (stiffness * current + dampingOverDt * (current - initial - targetStep)) /
		(stiffness + dampingOverDt);
}

PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal avbdFiniteSpringResidual(PxReal stiffness,
	PxReal dampingOverDt, PxReal current, PxReal initial, PxReal targetStep)
{
	return avbdFiniteSpringResidual<PxReal>(stiffness, dampingOverDt, current, initial, targetStep);
}

template<class T> struct AvbdRotationPotentialT
{
	T energy;
	PxVec3T<T> gradient;
	PxVec3T<T> coordinate,conjugate;
	PxMat33T<T> gaussNewton;
};
typedef AvbdRotationPotentialT<PxReal> AvbdRotationPotential;

// Pull a row covector through r(q)=2 im(q*qReference^-1).
PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3 avbdRotationChartGradient(const PxQuat& reference,
	const PxQuat& candidate, const PxVec3& covector)
{
	// At the relinearization pose the chart differential is exactly I.
	if(reference==candidate || reference==-candidate) return covector;
	PxQuat error=candidate*reference.getConjugate();
	if(error.w<0.0f) error=-error;
	return covector*error.w+error.getImaginaryPart().cross(covector);
}

// The existing inertial residual is r = 2 im(q*qHat^-1).  For a world
// left increment its derivative is J = w I - [im(q*qHat^-1)]_x, not I.
// Use J^T I r and the PSD metric J^T I J; line search checks the true energy.
template<class T> PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdRotationPotentialT<T> avbdRotationInertialPotential(
	const PxQuatT<T>& target, const PxQuatT<T>& candidate, const PxMat33T<T>& inertia)
{
	AvbdRotationPotentialT<T> result;
	PxMat33T<T> symmetricInertia = inertia;
	symmetricInertia[0][1] = symmetricInertia[1][0] = T(0.5) * (inertia[0][1] + inertia[1][0]);
	symmetricInertia[0][2] = symmetricInertia[2][0] = T(0.5) * (inertia[0][2] + inertia[2][0]);
	symmetricInertia[1][2] = symmetricInertia[2][1] = T(0.5) * (inertia[1][2] + inertia[2][1]);
	if(candidate == target || candidate == -target)
	{
		result.energy = T(0);
		result.gradient = PxVec3T<T>(T(0));
		result.coordinate = PxVec3T<T>(T(0));
		result.conjugate = PxVec3T<T>(T(0));
		result.gaussNewton = symmetricInertia;
		return result;
	}
	PxQuatT<T> error = candidate * target.getConjugate();
	if(error.w < T(0)) error = -error;
	const PxVec3T<T> v(error.x, error.y, error.z);
	const PxVec3T<T> residual = v * T(2);
	const PxMat33T<T> jacobian(PxVec3T<T>(error.w, -v.z, v.y),
		PxVec3T<T>(v.z, error.w, -v.x), PxVec3T<T>(-v.y, v.x, error.w));
	const PxVec3T<T> weightedResidual = symmetricInertia * residual;
	result.coordinate = residual;
	result.conjugate = weightedResidual;
	result.energy = T(0.5) * residual.dot(weightedResidual);
	result.gradient = jacobian.getTranspose() * weightedResidual;
	const PxMat33T<T> weightedJacobian = symmetricInertia * jacobian;
	for(PxU32 r = 0; r < 3; ++r)
		for(PxU32 c = 0; c <= r; ++c)
			result.gaussNewton[r][c] = result.gaussNewton[c][r] = jacobian[r].dot(weightedJacobian[c]);
	return result;
}

PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdRotationPotential avbdRotationInertialPotential(
	const PxQuat& target, const PxQuat& candidate, const PxMat33& inertia)
{
	return avbdRotationInertialPotential<PxReal>(target, candidate, inertia);
}
// Relative angular coordinates (0=twist, 1=swing Y, 2=swing Z) and their
// world derivative for the child frame. The parent derivative is its negative.
// The swing/twist chart is singular at a 180-degree swing; report that domain.
PX_CUDA_CALLABLE PX_FORCE_INLINE bool avbdJointAngularCoordinate(const PxQuat& frameA,
	const PxQuat& frameB, PxU32 component, PxReal& C, PxVec3& gradient)
{
	// Differentiate the relative swing/twist coordinates in the same
	// world chart as the block update; the parent and child see opposite
	// derivatives, including the nominally free twist contribution.
	PxQuat rel = frameA.getConjugate() * frameB;
	if(rel.w < 0.0f) rel = -rel;
	PxReal u, v;
	PxVec3 du, dv;
	PxReal duw, dvw;
	if(component == 0)
	{
		u = rel.x; v = rel.w;
		du = PxVec3(1.0f, 0.0f, 0.0f); duw = 0.0f;
		dv = PxVec3(0.0f); dvw = 1.0f;
	}
	else
	{
		v = rel.w * rel.w + rel.x * rel.x;
		dv = PxVec3(2.0f * rel.x, 0.0f, 0.0f); dvw = 2.0f * rel.w;
		if(component == 1)
		{
			u = rel.w * rel.y - rel.x * rel.z;
			du = PxVec3(-rel.z, rel.w, -rel.x); duw = rel.y;
		}
		else
		{
			u = rel.w * rel.z + rel.x * rel.y;
			du = PxVec3(rel.y, rel.x, rel.w); duw = rel.z;
		}
	}
	const PxReal denom = u * u + v * v;
	if(denom <= 1.0e-16f) return false;
	C = 2.0f * PxAtan2(u, v);
	const PxVec3 g = (du * v - dv * u) * (2.0f / denom);
	const PxReal gw = (duw * v - dvw * u) * (2.0f / denom);
	const PxVec3 imag(rel.x, rel.y, rel.z);
	gradient = frameA.rotate(
		(g * rel.w + imag.cross(g) - imag * gw) * 0.5f);
	return PxIsFinite(C) && gradient.isFinite();
}

// Primitive for a bounded bilateral/unilateral AL row potential. Shared across
// Full CPU, Embedded CPU, Full CUDA, and Embedded CUDA paths.
template<class T>
PX_CUDA_CALLABLE PX_FORCE_INLINE T avbdBoundedRowEnergyT(
	T C, T penalty, T lambda, T lower, T upper)
{
	if(!(penalty > T(0)))
	{
		const T clamped = (lambda < lower) ? lower : ((lambda > upper) ? upper : lambda);
		return clamped * C;
	}
	const T invP = T(1) / penalty;
	const T shifted = C + lambda * invP;
	const T loShift = lower * invP;
	const T hiShift = upper * invP;
	if(shifted < loShift)
		return lower * (shifted - T(0.5) * loShift);
	if(shifted > hiShift)
		return upper * (shifted - T(0.5) * hiShift);
	return T(0.5) * penalty * shifted * shifted;
}

// Derivative and active Gauss-Newton stiffness of avbdBoundedRowEnergyT.
template<class T>
PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdBoundedRowForceAndStiffness(
	T fRaw, T penalty, T lower, T upper, T& outForce, T& outStiffness)
{
	if(fRaw < lower)
	{
		outForce = lower;
		outStiffness = T(0);
	}
	else if(fRaw > upper)
	{
		outForce = upper;
		outStiffness = T(0);
	}
	else
	{
		outForce = fRaw;
		outStiffness = penalty;
	}
}

// One rigid endpoint's spatial effective inverse mass J M^-1 J^T at frozen
// solve-start inertia orientation qStart, with optional inverse mass scales.
PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal avbdEndpointRowMobility(
	PxReal invMass, const PxVec3& invInertia, const PxQuat& qStart,
	const PxVec3& jLin, const PxVec3& jAng,
	PxReal linScale = 1.0f, PxReal angScale = 1.0f)
{
	const PxVec3 jAngLocal = qStart.rotateInv(jAng);
	return (invMass * linScale) * jLin.magnitudeSquared() +
		angScale * (jAngLocal.x * jAngLocal.x * invInertia.x +
			jAngLocal.y * jAngLocal.y * invInertia.y +
			jAngLocal.z * jAngLocal.z * invInertia.z);
}

// Project linear and angular velocities onto unlocked DOFs.
// Bit layout matches PxRigidDynamicLockFlag (bits 0..2 linear XYZ, 3..5 angular XYZ).
PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdApplyLockFlagsToVel(
	PxU16 lockFlags, PxVec3& lin, PxVec3& ang)
{
	if(!lockFlags)
		return;
	if(lockFlags & (1u << 0)) lin.x = 0.0f;
	if(lockFlags & (1u << 1)) lin.y = 0.0f;
	if(lockFlags & (1u << 2)) lin.z = 0.0f;
	if(lockFlags & (1u << 3)) ang.x = 0.0f;
	if(lockFlags & (1u << 4)) ang.y = 0.0f;
	if(lockFlags & (1u << 5)) ang.z = 0.0f;
}

// Clamped Augmented Lagrangian dual update with interior-only penalty growth.
PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdUpdateHardRowDual(
	PxReal C, PxReal dualStep, PxReal minLambda, PxReal maxLambda,
	PxReal rowBeta, PxReal rhoMax, PxReal& lambda, PxReal& rho)
{
	const PxReal next = PxClamp(lambda + dualStep * C, minLambda, maxLambda);
	lambda = next;
	if(next > minLambda && next < maxLambda)
		rho = PxMin(rhoMax, rho + rowBeta * PxAbs(C));
}

PX_CUDA_CALLABLE PX_FORCE_INLINE float avbdGeomSqrt(float x) { return PxSqrt(x); }
PX_CUDA_CALLABLE PX_FORCE_INLINE double avbdGeomSqrt(double x) { return sqrt(x); }

// Closed-form absolute-eigenvalue trust-region rotational geometric stiffness |H_geom|
// for a joint's net linear potential gradient F_grad = sum_r (f_r * jLin_r) acting at
// world lever arm r_w. Exact second variation of F_grad . (p + R(q) * r_local) is
//   H_geom = d * I - 0.5 * (v * r^T + r * v^T),  v = -F_grad,  d = v . r,
// with exact eigenvalues { d, 0.5*(d + m), 0.5*(d - m) }, m = |v| * |r|.
// Taking absolute eigenvalues produces a strictly PSD curvature regularizer with
// denominator 2 * (1 + |cos|) >= 2 (singularity-free everywhere on S^2) that prevents
// Gauss-Newton rotational overshoot under high tension, compression, or impact loads.
template<class T>
PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdAddGeometricStiffness3x3(
	T fx, T fy, T fz, T rx, T ry, T rz,
	T& h00, T& h01, T& h02, T& h11, T& h12, T& h22)
{
	const T r2 = rx * rx + ry * ry + rz * rz;
	const T v2 = fx * fx + fy * fy + fz * fz;
	if(!(r2 > T(1.0e-12) && v2 > T(1.0e-12)))
		return;
	const T vx = -fx, vy = -fy, vz = -fz;
	const T rLen = avbdGeomSqrt(r2);
	const T vLen = avbdGeomSqrt(v2);
	const T invR = T(1) / rLen;
	const T invV = T(1) / vLen;
	const T m = rLen * vLen;
	const T d = vx * rx + vy * ry + vz * rz;
	const T rhx = rx * invR, rhy = ry * invR, rhz = rz * invR;
	const T vhx = vx * invV, vhy = vy * invV, vhz = vz * invV;
	const T g00 = d - vx * rx;
	const T g11 = d - vy * ry;
	const T g22 = d - vz * rz;
	const T g01 = T(-0.5) * (vx * ry + rx * vy);
	const T g02 = T(-0.5) * (vx * rz + rx * vz);
	const T g12 = T(-0.5) * (vy * rz + ry * vz);
	if(d >= T(0))
	{
		const T ux = vhx + rhx, uy = vhy + rhy, uz = vhz + rhz;
		const T u2 = ux * ux + uy * uy + uz * uz;
		const T s = (u2 > T(1.0e-12)) ? ((m - d) / u2) : T(0);
		h00 += g00 + s * ux * ux;
		h01 += g01 + s * ux * uy;
		h02 += g02 + s * ux * uz;
		h11 += g11 + s * uy * uy;
		h12 += g12 + s * uy * uz;
		h22 += g22 + s * uz * uz;
	}
	else
	{
		const T ux = vhx - rhx, uy = vhy - rhy, uz = vhz - rhz;
		const T u2 = ux * ux + uy * uy + uz * uz;
		const T s = (u2 > T(1.0e-12)) ? ((m + d) / u2) : T(0);
		h00 += -g00 + s * ux * ux;
		h01 += -g01 + s * ux * uy;
		h02 += -g02 + s * ux * uz;
		h11 += -g11 + s * uy * uy;
		h12 += -g12 + s * uy * uz;
		h22 += -g22 + s * uz * uz;
	}
}

} // namespace Dy
} // namespace physx
#endif
