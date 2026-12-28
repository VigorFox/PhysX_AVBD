// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef DY_AVBD_JOINT_MATH_H
#define DY_AVBD_JOINT_MATH_H

#include "avbd/DyAvbdRigidMetric.h"
#include "PxConstraintDesc.h"
#include <cmath>

namespace physx
{
namespace Dy
{

// Classify whether a solverPrep 1D row bundle is a pure 3-axis bilateral
// orthogonal translation lock (spherical / ball-socket joint). Shared by
// full CPU AVBD (DyAvbdJointCompile.h) and embedded CPU AVBD
// (DyAvbdEmbeddedBlock.cpp).
PX_FORCE_INLINE bool avbdIsPointLock1DRows(const Px1DConstraint* rows, PxU32 nbRows)
{
	if(!rows || nbRows != 3u)
		return false;
	const PxU16 excluded = PxU16(Px1DConstraintFlag::eANGULAR_CONSTRAINT) |
		PxU16(Px1DConstraintFlag::eSPRING);
	for(PxU32 r = 0u; r < 3u; ++r)
	{
		const Px1DConstraint& pr = rows[r];
		if((pr.flags & excluded) != 0 ||
			!(pr.minImpulse < 0.0f && pr.maxImpulse > 0.0f) ||
			!(PxAbs(pr.linear0.magnitudeSquared() - 1.0f) < 1.0e-3f) ||
			!((pr.linear0 - pr.linear1).magnitudeSquared() < 1.0e-6f))
			return false;
	}
	return PxAbs(rows[0].linear0.dot(rows[1].linear0)) < 1.0e-3f &&
		PxAbs(rows[0].linear0.dot(rows[2].linear0)) < 1.0e-3f &&
		PxAbs(rows[1].linear0.dot(rows[2].linear0)) < 1.0e-3f;
}

// Double-precision regularized 6x6 SPD Cholesky solve with PxRigidDynamicLockFlag
// DOF projection (bits 0..5 = linear XYZ, angular XYZ).
PX_FORCE_INLINE bool avbdSolveCholesky6Double(
	double H[6][6], const double rhsIn[6], PxU16 lockFlags, double reg, double xOut[6])
{
	double rhs[6];
	for(PxU32 i = 0; i < 6; ++i)
		rhs[i] = rhsIn[i];

	if(lockFlags != 0u)
	{
		const PxU32 locked = lockFlags & 0x3fu;
		for(PxU32 d = 0; d < 6; ++d)
		{
			if(locked & (1u << d))
			{
				for(PxU32 j = 0; j < 6; ++j)
					H[d][j] = H[j][d] = 0.0;
				H[d][d] = 1.0;
				rhs[d] = 0.0;
			}
		}
	}

	double L[6][6] = {};
	for(PxU32 i = 0; i < 6; ++i)
	{
		for(PxU32 j = i; j < 6; ++j)
		{
			double sum = H[i][j] + (i == j ? reg : 0.0);
			for(PxU32 k = 0; k < i; ++k)
				sum -= L[i][k] * L[j][k];
			if(i == j)
			{
				if(sum <= 1.0e-12)
					sum = 1.0e-12;
				L[i][i] = std::sqrt(sum);
			}
			else
			{
				L[j][i] = sum / L[i][i];
			}
		}
	}

	double y[6];
	for(PxU32 i = 0; i < 6; ++i)
	{
		double sum = rhs[i];
		for(PxU32 k = 0; k < i; ++k)
			sum -= L[i][k] * y[k];
		y[i] = sum / L[i][i];
	}
	for(PxI32 i = 5; i >= 0; --i)
	{
		double sum = y[PxU32(i)];
		for(PxU32 k = PxU32(i) + 1; k < 6; ++k)
			sum -= L[k][PxU32(i)] * xOut[k];
		xOut[PxU32(i)] = sum / L[PxU32(i)][PxU32(i)];
		if(!PxIsFinite(PxReal(xOut[PxU32(i)])))
			return false;
	}
	return true;
}

} // namespace Dy
} // namespace physx

#endif
