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
// DOF projection (bits 0..5 = linear XYZ, angular XYZ). Reads upper triangle of H.
PX_FORCE_INLINE bool avbdSolveCholesky6Double(
	double H[6][6], const double rhsIn[6], PxU16 lockFlags, double reg, double xOut[6])
{
	double rhs[6] = { rhsIn[0], rhsIn[1], rhsIn[2], rhsIn[3], rhsIn[4], rhsIn[5] };

	if(lockFlags != 0u)
	{
		const PxU32 locked = lockFlags & 0x3fu;
		for(PxU32 d = 0; d < 6; ++d)
		{
			if(locked & (1u << d))
			{
				for(PxU32 j = 0; j < d; ++j)
					H[j][d] = 0.0;
				for(PxU32 j = d + 1; j < 6; ++j)
					H[d][j] = 0.0;
				H[d][d] = 1.0;
				rhs[d] = 0.0;
			}
		}
	}

	double L[6][6];
	double invD[6];
	for(PxU32 i = 0; i < 6; ++i)
	{
		double diag = H[i][i] + reg;
		for(PxU32 k = 0; k < i; ++k)
			diag -= L[i][k] * L[i][k];
		if(diag <= 1.0e-12)
			diag = 1.0e-12;
		const double lii = std::sqrt(diag);
		const double invLii = 1.0 / lii;
		L[i][i] = lii;
		invD[i] = invLii;
		for(PxU32 j = i + 1; j < 6; ++j)
		{
			double sum = H[i][j];
			for(PxU32 k = 0; k < i; ++k)
				sum -= L[i][k] * L[j][k];
			L[j][i] = sum * invLii;
		}
	}

	double y[6];
	for(PxU32 i = 0; i < 6; ++i)
	{
		double sum = rhs[i];
		for(PxU32 k = 0; k < i; ++k)
			sum -= L[i][k] * y[k];
		y[i] = sum * invD[i];
	}
	for(PxI32 i = 5; i >= 0; --i)
	{
		double sum = y[PxU32(i)];
		for(PxU32 k = PxU32(i) + 1; k < 6; ++k)
			sum -= L[k][PxU32(i)] * xOut[k];
		xOut[PxU32(i)] = sum * invD[PxU32(i)];
	}
	return PxIsFinite(PxReal(xOut[0])) && PxIsFinite(PxReal(xOut[1])) && PxIsFinite(PxReal(xOut[2])) &&
		PxIsFinite(PxReal(xOut[3])) && PxIsFinite(PxReal(xOut[4])) && PxIsFinite(PxReal(xOut[5]));
}

} // namespace Dy
} // namespace physx

#endif
