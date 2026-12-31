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

#ifndef DY_AVBD_CONTACT_POTENTIAL_H
#define DY_AVBD_CONTACT_POTENTIAL_H

#include "foundation/PxMath.h"
#include "foundation/PxVec3.h"
#include "DyAvbdRigidMetric.h"

namespace physx
{
namespace Dy
{

// PhysX_AVBD_2 keeps the contact AL penalty independent from the OGC query
// stiffness.  The query decides whether a row exists; this value conditions
// the position objective and is the warm-start lower bound.
static constexpr PxReal AVBD_CONTACT_PENALTY_MIN = 1.0e2f;
static constexpr PxReal AVBD_CONTACT_PENALTY_MAX = 1.0e9f;
// AVBD_2 green contact conditioning: rho >= 2 / (J M^-1 J^T dt^2).
// HelloWorld he=2 density-10 boxes have M/dt^2 ~ 2e6; packing rho at
// 1e4-1e5 leaves the stack a soft spring whose BDF1 residual is the
// 1cm overlap / 5.6cm top bounce in the pose log (PGS overlap=0).
static constexpr PxReal AVBD_CONTACT_CONDITIONING = 2.0f;
static constexpr PxReal AVBD_GAMMA = 0.999f;
static constexpr PxReal AVBD_ALPHA = 0.99f;

PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdOrthonormalBasis(const PxVec3& n, PxVec3& t0, PxVec3& t1)
{
	const PxVec3 tmp = PxAbs(n.z) > 0.7071f ? PxVec3(1.0f, 0.0f, 0.0f)
											: PxVec3(0.0f, 0.0f, 1.0f);
	t0 = n.cross(tmp);
	t0.normalize();
	t1 = n.cross(t0);
}

PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdApplyContactPenaltyFloor(PxReal& rho, PxReal floor)
{
	if(PxIsFinite(floor) && floor > 0 && (rho <= AVBD_CONTACT_PENALTY_MIN || rho < floor))
		rho = PxMin(AVBD_CONTACT_PENALTY_MAX, floor);
}

// The projection scale also bounds the tangential Jacobian at fixed load:
// identity in stick, rank-one times bound/length in slip, zero on release.
PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal avbdProjectCoulomb(PxReal Fn, PxReal mu, PxReal& Ft0, PxReal& Ft1)
{
	if(mu <= 0.0f || Fn == 0.0f)
	{
		Ft0 = 0.0f;
		Ft1 = 0.0f;
		return 0.f;
	}
	const PxReal bound = PxAbs(Fn) * mu;
	const PxReal lenSq = Ft0 * Ft0 + Ft1 * Ft1;
	if(lenSq > bound * bound && lenSq > 1.0e-40f)
	{
		const PxReal s = bound / PxSqrt(lenSq);
		Ft0 *= s;
		Ft1 *= s;
		return s;
	}
	return 1.f;
}

PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdRestoreContactDual(PxVec3& force, PxVec3& penalty,
	const PxVec3& oldForce, const PxVec3& oldPenalty, const PxVec3& oldT0, const PxVec3& oldT1,
	const PxVec3& t0, const PxVec3& t1, PxReal mu)
{
	const PxReal warm = AVBD_ALPHA * AVBD_GAMMA;
	for(PxU32 k = 0; k < 3; ++k)
		penalty[k] = PxMax(penalty[k], PxClamp(oldPenalty[k] * AVBD_GAMMA, AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MAX));
	const PxVec3 ft = oldT0 * oldForce.y + oldT1 * oldForce.z;
	force = PxVec3(PxMin(0.f, oldForce.x * warm), t0.dot(ft) * warm, t1.dot(ft) * warm);
	avbdProjectCoulomb(force.x, mu, force.y, force.z);
}

// Position AL uses the unprojected trial for stick and the projected force
// for the reaction. Both backends grow penalties from the same coordinates.
PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal avbdPositionTangents(PxReal fn, PxReal mu, PxReal c0, PxReal c1,
	PxReal rho0, PxReal rho1, PxReal lambda0, PxReal lambda1, PxReal& f0, PxReal& f1, bool* stick = NULL,
	PxReal slidingFriction = PX_MAX_F32)
{
	f0 = rho0 * c0 + lambda0;
	f1 = rho1 * c1 + lambda1;
	if(stick || slidingFriction < mu)
	{
		const PxReal bound = PxAbs(fn) * mu;
		const bool sticking = (f0 * f0 + f1 * f1) <= bound * bound;
		if(stick) *stick = sticking;
		if(!sticking) mu = PxMin(mu, slidingFriction);
	}
	return avbdProjectCoulomb(fn, mu, f0, f1);
}

PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal avbdGrowContactPenalty(PxReal rho, PxReal beta, PxReal residual)
{
	return PxMin(AVBD_CONTACT_PENALTY_MAX, rho + beta * PxAbs(residual));
}

template<class T> PX_CUDA_CALLABLE PX_FORCE_INLINE T avbdInertialPenalty(T rho,T mobility,T dt)
{return rho/(1+rho*dt*dt*mobility);}

template<class Law,class T> PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdProjectedTangentDual(
    const Law& law,PxReal fn,PxReal c0,PxReal c1,T mobility0,T mobility1,PxReal dt,PxReal& f0,PxReal& f1)
{
    f0=PxReal(law.lambdaT0+avbdInertialPenalty(T(law.rhoT0),mobility0,T(dt))*c0);
    f1=PxReal(law.lambdaT1+avbdInertialPenalty(T(law.rhoT1),mobility1,T(dt))*c1);
    avbdProjectCoulomb(fn,law.mu,f0,f1);
}

struct AvbdContactPotential
{
	PxReal energy;
	PxReal gradient;
	PxReal curvature;
};

// Exact integral over the change in gap, including activation and force-limit
// crossings. Integrating the piecewise-linear force avoids subtracting two
// large potential values for a small accepted displacement.
PX_FORCE_INLINE double avbdUnilateralContactEnergyChange(double gap,double change,
	double penalty,double lambda,double minForce)
{
	if(!(penalty>0.0) || change==0.0) return 0.0;
	const double start=gap+lambda/penalty,end=start+change;
	const double lo=PxMin(start,end),hi=PxMax(start,end);
	const double force=PxMin(0.0,minForce),saturation=force/penalty;
	if(start>=0.0 && end>=0.0) return 0.0;
	if(start<=saturation && end<=saturation) return force*change;
	if(lo>=saturation && hi<=0.0) return penalty*change*(start+0.5*change);
	double integral=0.0;
	if(lo<saturation) integral+=force*(PxMin(hi,saturation)-lo);
	const double a=PxMax(lo,saturation),b=PxMin(hi,0.0);
	if(a<b) integral+=0.5*penalty*(b-a)*(a+b);
	return change>0.0 ? integral : -integral;
}

// Primitive for a bounded bilateral force.  Unlike squaring the clamped
// force, this remains linear in C after saturation and still differentiates
// to the authored force limit.
PX_FORCE_INLINE PxReal avbdBoundedRowEnergy(PxReal C, PxReal penalty,
	PxReal lambda, PxReal lower, PxReal upper)
{
	return avbdBoundedRowEnergyT<PxReal>(C, penalty, lambda, lower, upper);
}

// Integral of clamp(penalty*C + lambda, minForce, 0).  The additive
// constant makes the energy zero at release; lambda is frozen during primal.
// lambda=0 gives the quadratic offset well.  A compressive AL multiplier
// keeps the potential active beyond C=0 until C=-lambda/penalty.
PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdContactPotential avbdUnilateralContactPotential(
	PxReal C, PxReal penalty, PxReal lambda, PxReal minForce)
{
	AvbdContactPotential result = {0.0f, 0.0f, 0.0f};
	if(!(penalty > 0.0f))
		return result;
	const PxReal shifted = C + lambda / penalty;
	if(shifted >= 0.0f)
		return result;
	const PxReal lower = PxMin(0.0f, minForce);
	const PxReal saturation = lower / penalty;
	if(shifted < saturation)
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

} // namespace Dy
} // namespace physx

#endif
