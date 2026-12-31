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

#ifndef DY_AVBD_JOINT_PAIR_RESPONSE_H
#define DY_AVBD_JOINT_PAIR_RESPONSE_H
#include "DyAvbdRigidMetric.h"

namespace physx
{
namespace Dy
{
namespace jointLane
{
// The inertial predictor normalizes (1 + h*w/2) * q0. The inverse of
// that world-left chart divides by the scalar part of q1*conj(q0).
// Subtract q0 before multiplying to avoid cancellation near zero motion.
// The lane has checked that the accepted rotation stays in this chart.
template <class Body>
PX_CUDA_CALLABLE PX_FORCE_INLINE void poseVelocity(const Body& b, PxReal invH, PxVec3& lin, PxVec3& ang)
{
	lin = (b.p - b.pStart) * invH;
	const PxVec3 v = ((b.q - b.qStart) * b.qStart.getConjugate()).getImaginaryPart();
	ang = v * ((2.0f * invH) / b.q.dot(b.qStart));
}

// Same world left increment as avbdApplyDelta. Preserve the stored orientation
// if adding the tangent changed no component. Renormalizing an unchanged q can
// move a point anchor even when the stored rotation displacement is zero.
template <class Pose>
PX_CUDA_CALLABLE PX_FORCE_INLINE bool retractStored(Pose& pose, const PxVec3& dp, const PxVec3& theta)
{
	const PxVec3 p = pose.p;
	pose.p += dp;
	const PxQuat dq(theta.x * 0.5f, theta.y * 0.5f, theta.z * 0.5f, 0.0f);
	const PxQuat raw = pose.q + dq * pose.q;
	if (raw == pose.q)
		return pose.p != p;
	pose.q = raw;
	pose.q.normalize();
	return true;
}

template <int N>
PX_CUDA_CALLABLE PX_FORCE_INLINE bool pairFactor(PxReal (&a)[N][N], int n)
{
	// Lower Cholesky, reciprocal diagonals. No pivot floors on singular input.
	for (int i = 0; i < n; ++i)
	{
		for (int j = 0; j <= i; ++j)
		{
			PxReal v = a[i][j];
			for (int k = 0; k < j; ++k)
				v -= a[i][k] * a[j][k];
			if (i == j)
			{
				if (!(v > 0.0f) || !PxIsFinite(v))
					return false;
				a[i][j] = PxReal(1) / PxSqrt(v);
			}
			else
				a[i][j] = v * a[j][j];
		}
	}
	return true;
}

template <int N>
PX_CUDA_CALLABLE PX_FORCE_INLINE void pairBacksolve(const PxReal (&a)[N][N], PxReal* b, int n)
{
	for (int i = 0; i < n; ++i)
	{
		PxReal v = b[i];
		for (int j = 0; j < i; ++j)
			v -= a[i][j] * b[j];
		b[i] = v * a[i][i];
	}
	for (int i = n - 1; i >= 0; --i)
	{
		PxReal v = b[i];
		for (int j = i + 1; j < n; ++j)
			v -= a[j][i] * b[j];
		b[i] = v * a[i][i];
	}
}

// Give both endpoints the same rounding before cancellation. The two
// angular dot products are mirror images on an exactly symmetric input.
PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal paired(PxReal a, PxReal x, PxReal b, PxReal y)
{
#if defined(__CUDA_ARCH__)
	return __fmul_rn(a, x) + __fmul_rn(b, y);
#else
	return a * x + b * y;
#endif
}

template <unsigned N>
PX_CUDA_CALLABLE PX_FORCE_INLINE void lower(const PxReal (&L)[N][N], PxReal* x)
{
	for (unsigned i = 0; i < N; ++i)
	{
		PxReal v = x[i];
		for (unsigned k = 0; k < i; ++k)
			v -= L[i][k] * x[k];
		x[i] = v * L[i][i];
	}
}

template <unsigned N>
PX_CUDA_CALLABLE PX_FORCE_INLINE void upper(const PxReal (&L)[N][N], PxReal* x)
{
	for (int i = int(N) - 1; i >= 0; --i)
	{
		PxReal v = x[i];
		for (int k = i + 1; k < int(N); ++k)
			v -= L[k][i] * x[k];
		x[i] = v * L[i][i];
	}
}

// Keep the actual representable step. Even an identical pair of
// quaternions may leave an FMA remainder if multiplied before differencing.
PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3 angularWork(const PxQuat& a, const PxQuat& b)
{
	const PxReal w = a.dot(b);
	const PxVec3 v = ((b - a) * a.getConjugate()).getImaginaryPart();
	const PxReal s = v.magnitude();
	return s == 0.0f ? PxVec3(0.0f) : v * ((w < 0.0f ? -2.0f : 2.0f) * PxAtan2(s, PxAbs(w)) / s);
}

PX_CUDA_CALLABLE PX_FORCE_INLINE double dotWide(PxVec3 a, PxVec3 b)
{
	return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z;
}

PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal bilateral(PxReal C, const PxVec3& axis, const PxVec3& ra, const PxVec3& rb,
	const PxVec3 (&dp)[2], const PxVec3 (&dr)[2])
{
	C += axis.dot(dp[0]);
	C += ra.dot(dr[0]);
	C += (-axis).dot(dp[1]);
	C += rb.dot(dr[1]);
	return C;
}

// One sparse two-ended equality per original scalar row. Both primal and
// dual read the same restricted inertia. R^-1 is present only in the primal.
// No host pointers, graph lookup, dynamic allocation or body-sized dense H.
struct TreeMetric
{
	enum { Bodies = 4, MaxRows = 18 };
	struct End { PxU32 slot; PxReal axis[6]; };
	struct Row { End end[2]; PxReal error, compliance, lambda; };
	struct Block { PxReal L[6][6], drive[6]; PxU32 lock; };
	Block blocks[Bodies];
	Row rows[MaxRows];
	PxReal reaction[MaxRows], matrix[MaxRows][MaxRows];

	PX_CUDA_CALLABLE bool factorBlock(PxU32 b)
	{
		Block& block = blocks[b];
		if (!pairFactor(block.L, 6))
			return false;
		lower(block.L, block.drive);
		return true;
	}

	PX_CUDA_CALLABLE bool transformRow(PxU32 i, PxU32 bodies)
	{
		Row& r = rows[i];
		PxReal value = r.error + r.compliance * r.lambda;
		for (PxU32 side = 0; side < 2; ++side)
		{
			End& end = r.end[side];
			if (end.slot >= bodies)
				return false;
			const Block& block = blocks[end.slot];
			for (PxU32 k = 0; k < 6; ++k)
				if (block.lock & (1u << k))
					end.axis[k] = 0.0f;
			lower(block.L, end.axis);
			for (PxU32 k = 0; k < 6; ++k)
				value -= end.axis[k] * block.drive[k];
		}
		reaction[i] = value;
		return true;
	}

	PX_CUDA_CALLABLE void gram(PxU32 i, PxU32 j)
	{
		PxReal h = (i == j) ? rows[i].compliance : 0.0f;
		for (PxU32 a = 0; a < 2; ++a)
		{
			for (PxU32 b = 0; b < 2; ++b)
			{
				const End& x = rows[i].end[a];
				const End& y = rows[j].end[b];
				if (x.slot == y.slot)
					for (PxU32 k = 0; k < 6; ++k)
						h += x.axis[k] * y.axis[k];
			}
		}
		matrix[i][j] = h;
	}

	PX_CUDA_CALLABLE bool factorRows(PxU32 n)
	{
		if (!n)
			return true;
		if (!pairFactor(matrix, int(n)))
			return false;
		pairBacksolve(matrix, reaction, int(n));
		for (PxU32 i = 0; i < n; ++i)
			if (!PxIsFinite(reaction[i]))
				return false;
		return true;
	}

	PX_CUDA_CALLABLE bool solve(PxU32 bodies, PxU32 n, PxReal (*step)[6])
	{
		if (n > MaxRows || !bodies || bodies > Bodies)
			return false;
		for (PxU32 b = 0; b < bodies; ++b)
			if (!factorBlock(b))
				return false;
		for (PxU32 i = 0; i < n; ++i)
		{
			if (!transformRow(i, bodies))
				return false;
			for (PxU32 j = 0; j <= i; ++j)
				gram(i, j);
		}
		if (!factorRows(n))
			return false;
		if (!step)
			return true;
		for (PxU32 b = 0; b < bodies; ++b)
			for (PxU32 k = 0; k < 6; ++k)
				step[b][k] = -blocks[b].drive[k];
		for (PxU32 i = 0; i < n; ++i)
		{
			for (PxU32 a = 0; a < 2; ++a)
			{
				const End& end = rows[i].end[a];
				for (PxU32 k = 0; k < 6; ++k)
					step[end.slot][k] -= end.axis[k] * reaction[i];
			}
		}
		for (PxU32 b = 0; b < bodies; ++b)
		{
			upper(blocks[b].L, step[b]);
			for (PxU32 k = 0; k < 6; ++k)
				if (!PxIsFinite(step[b][k]))
					return false;
		}
		return true;
	}
};

static constexpr PxReal kReg = 1.0e-6f;

} // namespace jointLane
} // namespace Dy
} // namespace physx

#endif // DY_AVBD_JOINT_PAIR_RESPONSE_H
