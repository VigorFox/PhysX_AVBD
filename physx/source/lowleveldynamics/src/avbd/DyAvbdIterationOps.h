// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef DY_AVBD_ITERATION_OPS_H
#define DY_AVBD_ITERATION_OPS_H

#include "avbd/DyAvbdInternal.h"

namespace physx
{
namespace Dy
{

// Compute the Chebyshev acceleration weight for joint/point-network sweeps (iter >= 2).
PX_FORCE_INLINE PxReal avbdNextChebyshevOmega(PxU32 iter, PxReal prevOmega)
{
	const PxReal rhoSq = AVBD_JOINT_CHEBYSHEV_RHO * AVBD_JOINT_CHEBYSHEV_RHO;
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
	PxReal omega)
{
	b.p = prevPrevP + (b.p - prevPrevP) * omega;
	PxQuat qCurrent = b.q;
	if(prevPrevQ.dot(qCurrent) < 0.0f)
		qCurrent = -qCurrent;
	b.q = PxQuat(
		prevPrevQ.x + omega * (qCurrent.x - prevPrevQ.x),
		prevPrevQ.y + omega * (qCurrent.y - prevPrevQ.y),
		prevPrevQ.z + omega * (qCurrent.z - prevPrevQ.z),
		prevPrevQ.w + omega * (qCurrent.w - prevPrevQ.w)).getNormalized();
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
