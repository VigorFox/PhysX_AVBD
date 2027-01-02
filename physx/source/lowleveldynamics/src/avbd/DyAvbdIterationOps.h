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

#ifndef DY_AVBD_ITERATION_OPS_H
#define DY_AVBD_ITERATION_OPS_H

#include "avbd/DyAvbdInternal.h"

namespace physx
{
namespace Dy
{

// Compute the Chebyshev acceleration weight for joint/point-network sweeps (iter >= 2).
PX_FORCE_INLINE PxReal avbdNextChebyshevOmega(PxU32 iter, PxReal prevOmega, PxReal rho = AVBD_JOINT_CHEBYSHEV_RHO)
{
	const PxReal safeRho = PxClamp(rho, 0.1f, 0.99f);
	const PxReal rhoSq = safeRho * safeRho;
	const PxReal next = (iter == 2u)
		? (2.0f / (2.0f - rhoSq))
		: (1.0f / (1.0f - rhoSq * prevOmega * 0.25f));
	return PxClamp(next, 1.0f, 2.0f);
}

// Extrapolate one rigid body pose along the Chebyshev iterate and re-project any
// locked translational/rotational DOFs back onto its start-of-step manifold.
PX_FORCE_INLINE void avbdApplyChebyshevBodyStep(
	AvbdSolverBody& b,
	const PxVec3& prevPrevP,
	const PxQuat& prevPrevQ,
	PxReal omega,
	bool adaptiveGuard = false,
	const PxVec3* prevP = NULL)
{
	PxReal effOmega = omega;
	if(adaptiveGuard && prevP)
	{
		const PxVec3 dCurr = b.p - *prevP;
		const PxVec3 dPrev = *prevP - prevPrevP;
		const PxReal dPrevSq = dPrev.magnitudeSquared();
		if(dPrevSq > 1.0e-12f && dCurr.magnitudeSquared() > 4.0f * dPrevSq)
			effOmega = 1.0f;
	}
	b.p = prevPrevP + (b.p - prevPrevP) * effOmega;
	PxQuat qCurrent = b.q;
	if(prevPrevQ.dot(qCurrent) < 0.0f)
		qCurrent = -qCurrent;
	b.q = PxQuat(
		prevPrevQ.x + effOmega * (qCurrent.x - prevPrevQ.x),
		prevPrevQ.y + effOmega * (qCurrent.y - prevPrevQ.y),
		prevPrevQ.z + effOmega * (qCurrent.z - prevPrevQ.z),
		prevPrevQ.w + effOmega * (qCurrent.w - prevPrevQ.w)).getNormalized();
	if(b.core && b.core->lockFlags)
	{
		PxVec3 dp = b.p - b.pStart;
		PxVec3 dth = avbdQuatLogWorld(b.qStart, b.q);
		avbdProjectLockedDelta(b, dp, dth);
		b.p = b.pStart;
		b.q = b.qStart;
		avbdApplyDelta(b, dp, dth);
	}
}

struct AvbdContactClosureAccum
{
	bool finiteNpState;
	bool hasNpRow;
	PxReal residual;
	PxReal closing;

	PX_FORCE_INLINE AvbdContactClosureAccum()
		: finiteNpState(true), hasNpRow(false), residual(0.0f), closing(0.0f)
	{
	}
};

// Accumulate unilateral NP complementarity residual and closing displacement
// for one active contact row. Shared by global large-island and small-island
// early-convergence checks.
PX_FORCE_INLINE void avbdAccumulateNpContactClosure(
	const AvbdRowConstRef& row,
	const PxArray<AvbdSolverBody>& bodies,
	PxReal lengthScale,
	AvbdContactClosureAccum& acc)
{
	if(row.header().flags & eAVBD_ROW_INACTIVE)
		return;
	acc.hasNpRow = true;
	const PxReal C = avbdPrimalC(row, bodies, lengthScale);
	const PxReal loadDistance = PxMax(0.0f, -row.scalar().lambda) / PxMax(row.scalar().rho, 1.0e-12f);
	const PxReal relativeDisplacement = row.scalar().n.dot(avbdContactRelDisp(row, bodies));
	if(!PxIsFinite(C) || !PxIsFinite(loadDistance) || !PxIsFinite(relativeDisplacement))
		acc.finiteNpState = false;
	acc.residual = PxMax(acc.residual, PxAbs(PxMin(C, loadDistance)));
	if(C <= 0.0f || loadDistance > 0.0f)
		acc.closing = PxMax(acc.closing, -relativeDisplacement);
}

PX_FORCE_INLINE bool avbdIsContactJointSweepConverged(
	const AvbdContactClosureAccum& acc,
	bool hasSpringObjective,
	PxReal primalNormalizedStep,
	PxReal feasibilityTolerance)
{
	return acc.finiteNpState &&
		(!hasSpringObjective || primalNormalizedStep <= 1.0f) &&
		(acc.hasNpRow
			? (acc.residual <= feasibilityTolerance && acc.closing <= feasibilityTolerance)
			: (primalNormalizedStep <= 1.0f));
}

} // namespace Dy
} // namespace physx

#endif
