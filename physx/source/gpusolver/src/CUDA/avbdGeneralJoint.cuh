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

#ifndef PXG_AVBD_GENERAL_JOINT_CUH
#define PXG_AVBD_GENERAL_JOINT_CUH

#include "PxgD6JointPrepDevice.cuh"

namespace physx
{
namespace nativeJoint
{

static constexpr PxReal AVBD_GEN_CHEBYSHEV_RHO = 0.9f;
static constexpr PxReal AVBD_GEN_MAX_ROT_STEP = 0.5f;

__device__ __forceinline__ bool avbdGeneralLdlt6Float(PxReal h[21], PxReal rhs[6], PxU32 lockFlags, PxReal xOut[6])
{
	if (lockFlags != 0u)
	{
		const PxU32 locked = lockFlags & 0x3fu;
		#pragma unroll
		for (int d = 0; d < 6; ++d)
		{
			if (locked & (1u << d))
			{
				#pragma unroll
				for (int j = 0; j < 6; ++j)
				{
					if (j < d)
						h[symIdx(j, d)] = 0.0f;
					else if (j > d)
						h[symIdx(d, j)] = 0.0f;
				}
				h[symIdx(d, d)] = 1.0f;
				rhs[d] = 0.0f;
			}
		}
	}

	PxReal diagFloor[6];
	#pragma unroll
	for (int d = 0; d < 6; ++d)
	{
		h[symIdx(d, d)] += AVBD_REG;
		diagFloor[d] = PxMax(1.0e-12f, 1.0e-7f * h[symIdx(d, d)]);
	}

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		#pragma unroll
		for (int j = i; j < 6; ++j)
		{
			PxReal sum = h[symIdx(i, j)];
			#pragma unroll
			for (int k = 0; k < i; ++k)
				sum -= h[symIdx(k, i)] * h[symIdx(k, j)];
			if (i == j)
			{
				if (sum <= diagFloor[i])
					sum = diagFloor[i];
				h[symIdx(i, i)] = sqrtf(sum);
			}
			else
				h[symIdx(i, j)] = sum / h[symIdx(i, i)];
		}
	}

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		PxReal sum = rhs[i];
		#pragma unroll
		for (int k = 0; k < i; ++k)
			sum -= h[symIdx(k, i)] * rhs[k];
		rhs[i] = sum / h[symIdx(i, i)];
	}

	#pragma unroll
	for (int i = 5; i >= 0; --i)
	{
		PxReal sum = rhs[i];
		#pragma unroll
		for (int k = i + 1; k < 6; ++k)
			sum -= h[symIdx(i, k)] * xOut[k];
		xOut[i] = sum / h[symIdx(i, i)];
		if (!PxIsFinite(xOut[i]))
			return false;
	}
	return true;
}

__device__ __forceinline__ PxReal avbdBoundedRowEnergyFloat(PxReal C, PxReal penalty,
	PxReal lambda, PxReal lower, PxReal upper)
{
	return Dy::avbdBoundedRowEnergyT<PxReal>(C, penalty, lambda, lower, upper);
}

__device__ __forceinline__ bool avbdGeneralLdlt6Double(double h[21], double rhs[6], PxU32 lockFlags, PxReal xOut[6])
{
	if (lockFlags != 0u)
	{
		const PxU32 locked = lockFlags & 0x3fu;
		#pragma unroll
		for (int d = 0; d < 6; ++d)
		{
			if (locked & (1u << d))
			{
				#pragma unroll
				for (int j = 0; j < 6; ++j)
				{
					if (j < d)
						h[symIdx(j, d)] = 0.0;
					else if (j > d)
						h[symIdx(d, j)] = 0.0;
				}
				h[symIdx(d, d)] = 1.0;
				rhs[d] = 0.0;
			}
		}
	}

	#pragma unroll
	for (int d = 0; d < 6; ++d)
		h[symIdx(d, d)] += double(AVBD_REG);

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		#pragma unroll
		for (int j = i; j < 6; ++j)
		{
			double sum = h[symIdx(i, j)];
			#pragma unroll
			for (int k = 0; k < i; ++k)
				sum -= h[symIdx(k, i)] * h[symIdx(k, j)];
			if (i == j)
			{
				if (sum <= 1.0e-12)
					sum = 1.0e-12;
				h[symIdx(i, i)] = sqrt(sum);
			}
			else
				h[symIdx(i, j)] = sum / h[symIdx(i, i)];
		}
	}

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		double sum = rhs[i];
		#pragma unroll
		for (int k = 0; k < i; ++k)
			sum -= h[symIdx(k, i)] * rhs[k];
		rhs[i] = sum / h[symIdx(i, i)];
	}

	double x[6];
	#pragma unroll
	for (int i = 5; i >= 0; --i)
	{
		double sum = rhs[i];
		#pragma unroll
		for (int k = i + 1; k < 6; ++k)
			sum -= h[symIdx(i, k)] * x[k];
		x[i] = sum / h[symIdx(i, i)];
	}

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		xOut[i] = PxReal(x[i]);
		if (!PxIsFinite(xOut[i]))
			return false;
	}
	return true;
}

__device__ __forceinline__ double avbdBoundedRowEnergyDouble(double C, double penalty,
	double lambda, double lower, double upper)
{
	return Dy::avbdBoundedRowEnergyT<double>(C, penalty, lambda, lower, upper);
}

__device__ __forceinline__ PxVec3 avbdGenAcceptedRotDisp(const PxQuat& q0, const PxQuat& q1)
{
	PxQuat qerr = q1 * q0.getConjugate();
	if (qerr.w < 0.0f)
		qerr = -qerr;
	const PxVec3 v(qerr.x, qerr.y, qerr.z);
	const PxReal s = v.magnitude();
	if (s == 0.0f)
		return PxVec3(0.0f);
	return v * (2.0f * atan2f(s, qerr.w) / s);
}

__device__ __forceinline__ PxReal scaledEndpointMobility(PxReal invMass, const PxVec3& invInertia,
	const PxQuat& qStart, const PxVec3& jLin, const PxVec3& jAng, PxReal linScale, PxReal angScale)
{
	if (!(invMass > 0.0f))
		return 0.0f;
	const PxVec3 jAngLocal = qStart.rotateInv(jAng);
	return (invMass * linScale) * jLin.magnitudeSquared() +
		angScale * (jAngLocal.x * jAngLocal.x * invInertia.x +
			jAngLocal.y * jAngLocal.y * invInertia.y +
			jAngLocal.z * jAngLocal.z * invInertia.z);
}

__device__ __forceinline__ PxReal generalHardJointPenalty(bool pointLock, PxReal rowRho,
	const PxVec3& jLinA, const PxVec3& jAngA, const PxVec3& jLinB, const PxVec3& jAngB,
	const AvbdGpuBodyCold& bcA, const AvbdGpuBodyCold& bcB, const Work& w,
	PxReal invH2, PxReal* dualStep = NULL)
{
	if (dualStep)
		*dualStep = rowRho;
	const PxReal invMassA = bcA.isDynamic ? (bcA.invMass * w.invMassScale[0]) : 0.0f;
	const PxReal invMassB = bcB.isDynamic ? (bcB.invMass * w.invMassScale[2]) : 0.0f;
	if (pointLock)
	{
		PxReal minMass = PX_MAX_F32, maxMass = 0.0f;
		if (invMassA > 0.0f)
		{
			const PxReal m = 1.0f / invMassA;
			minMass = PxMin(minMass, m);
			maxMass = PxMax(maxMass, m);
		}
		if (invMassB > 0.0f)
		{
			const PxReal m = 1.0f / invMassB;
			minMass = PxMin(minMass, m);
			maxMass = PxMax(maxMass, m);
		}
		if (maxMass > 0.0f)
		{
			const PxReal massH2 = minMass * invH2;
			if (dualStep)
				*dualStep = PxMin(massH2, rowRho * (rowRho / (rowRho + massH2)));
			return PxMax(rowRho, maxMass * invH2);
		}
	}
	const PxReal mobA = bcA.isDynamic
		? scaledEndpointMobility(bcA.invMass, bcA.invInertia, bcA.startPose.q, jLinA, jAngA, w.invMassScale[0], w.invMassScale[1])
		: 0.0f;
	const PxReal mobB = bcB.isDynamic
		? scaledEndpointMobility(bcB.invMass, bcB.invInertia, bcB.startPose.q, jLinB, jAngB, w.invMassScale[2], w.invMassScale[3])
		: 0.0f;
	const PxReal mobility = mobA + mobB;
	PxReal penalty = rowRho;
	if (PxIsFinite(mobility) && mobility > 1.0e-12f)
	{
		const PxReal massH2 = invH2 / mobility;
		if (PxIsFinite(massH2) && massH2 > 0.0f)
			penalty = PxMax(rowRho, massH2);
	}
	if (dualStep)
		*dualStep = penalty;
	return penalty;
}

__device__ __forceinline__ PxReal generalDrivePenalty(const GeneralJointRows& jr, const Work& w, PxU32 r,
	const AvbdGpuBodyCold& bcA, const AvbdGpuBodyCold& bcB)
{
	PxReal pen = jr.driveK[r] + jr.driveDOverDt[r];
	if (!(pen > 0.0f))
		return 0.0f;
	if (jr.rowFlags[r] & eGEN_ROW_ACCEL_DRIVE)
	{
		const PxReal mobA = bcA.isDynamic
			? scaledEndpointMobility(bcA.invMass, bcA.invInertia, bcA.startPose.q, jr.jLinA[r], jr.jAngA[r], w.invMassScale[0], w.invMassScale[1])
			: 0.0f;
		const PxReal mobB = bcB.isDynamic
			? scaledEndpointMobility(bcB.invMass, bcB.invInertia, bcB.startPose.q, jr.jLinB[r], jr.jAngB[r], w.invMassScale[2], w.invMassScale[3])
			: 0.0f;
		const PxReal mobility = mobA + mobB;
		if (PxIsFinite(mobility) && mobility > 1.0e-12f)
			pen /= mobility;
	}
	return pen;
}

__device__ __forceinline__ PxReal computeJointRowInvMob(
	const PxVec3& jLinA, const PxVec3& jAngA, const PxVec3& jLinB, const PxVec3& jAngB,
	const AvbdGpuBodyCold& bcA, const AvbdGpuBodyCold& bcB, const Work& w)
{
	const PxReal mobA = bcA.isDynamic
		? scaledEndpointMobility(bcA.invMass, bcA.invInertia, bcA.startPose.q, jLinA, jAngA, w.invMassScale[0], w.invMassScale[1])
		: 0.0f;
	const PxReal mobB = bcB.isDynamic
		? scaledEndpointMobility(bcB.invMass, bcB.invInertia, bcB.startPose.q, jLinB, jAngB, w.invMassScale[2], w.invMassScale[3])
		: 0.0f;
	const PxReal mob = mobA + mobB;
	return (PxIsFinite(mob) && mob > 1.0e-12f) ? (1.0f / mob) : 0.0f;
}

__device__ __forceinline__ void finalizeGeneralJointCache(
	GeneralJointRows& jr, const Work& w, const AvbdGpuBodyCold* PX_RESTRICT bodiesCold)
{
	const AvbdGpuBodyCold& bcA = bodiesCold[w.solver[0]];
	const AvbdGpuBodyCold& bcB = bodiesCold[w.solver[1]];
	const PxReal invMassA = bcA.isDynamic ? (bcA.invMass * w.invMassScale[0]) : 0.0f;
	const PxReal invMassB = bcB.isDynamic ? (bcB.invMass * w.invMassScale[2]) : 0.0f;
	PxReal minM = PX_MAX_F32, maxM = 0.0f;
	if (invMassA > 0.0f)
	{
		const PxReal m = 1.0f / invMassA;
		minM = PxMin(minM, m);
		maxM = PxMax(maxM, m);
	}
	if (invMassB > 0.0f)
	{
		const PxReal m = 1.0f / invMassB;
		minM = PxMin(minM, m);
		maxM = PxMax(maxM, m);
	}
	jr.pointMinMass = (maxM > 0.0f) ? minM : 0.0f;
	jr.pointMaxMass = maxM;

	PxU32 jFlags = 0u;
	for (PxU32 r = 0u; r < jr.numRows; ++r)
	{
		const PxU8 rf = jr.rowFlags[r];
		if (rf & eGEN_ROW_ACTIVE)
		{
			if (rf & eGEN_ROW_DRIVE)
				jFlags |= eGEN_JOINT_HAS_DRIVE;
			if (rf & eGEN_ROW_POINT_LOCK)
				jFlags |= eGEN_JOINT_POINT_LOCK;
			jr.invMob[r] = computeJointRowInvMob(jr.jLinA[r], jr.jAngA[r], jr.jLinB[r], jr.jAngB[r], bcA, bcB, w);
		}
		else
		{
			jr.invMob[r] = 0.0f;
		}
	}
	jr.jointFlags = jFlags;
}

__device__ __forceinline__ PxReal generalHardJointPenaltyCached(
	bool pointLock, PxReal rowRho, PxReal invMob, PxReal pointMinMass, PxReal pointMaxMass,
	PxReal invH2, PxReal* dualStep = NULL)
{
	if (pointLock && pointMaxMass > 0.0f)
	{
		const PxReal massH2 = pointMinMass * invH2;
		if (dualStep)
			*dualStep = PxMin(massH2, rowRho * (rowRho / (rowRho + massH2)));
		return PxMax(rowRho, pointMaxMass * invH2);
	}
	const PxReal pen = (invMob > 0.0f) ? PxMax(rowRho, invMob * invH2) : rowRho;
	if (dualStep)
		*dualStep = pen;
	return pen;
}

__device__ __forceinline__ PxReal generalDrivePenaltyCached(const GeneralJointRows& jr, PxU32 r)
{
	PxReal pen = jr.driveK[r] + jr.driveDOverDt[r];
	if (!(pen > 0.0f))
		return 0.0f;
	if ((jr.rowFlags[r] & eGEN_ROW_ACCEL_DRIVE) && jr.invMob[r] > 0.0f)
		pen *= jr.invMob[r];
	return pen;
}

struct JointEvalCache
{
	PxVec3 dPosA, dRotA;
	PxVec3 dPosB, dRotB;
	PxVec3 vPosA, vRotA;
	PxVec3 vPosB, vRotB;
	PxVec3 anchorDiff;
	PxVec3 selfArm;
	PxQuat qErrSelf;
	PxU8 hasVel;
};

__device__ __forceinline__ void buildJointEvalCache(
	const GeneralJointRows& jr, const Work& w,
	const AvbdGpuLivePose* PX_RESTRICT poses, const AvbdGpuBodyCold* PX_RESTRICT bodiesCold,
	PxU32 overrideBody, const PxTransform* overridePose, bool needVelDelta, bool needSelfQErr,
	JointEvalCache& out)
{
	const PxU32 bA = w.solver[0];
	const PxU32 bB = w.solver[1];
	const bool staticA = (w.flags & eWORK_STATIC_A) != 0u;
	const bool staticB = (w.flags & eWORK_STATIC_B) != 0u;

	PxTransform tA(PxIdentity);
	PxTransform tB(PxIdentity);
	if (!staticA)
	{
		if (overridePose && bA == overrideBody)
			tA = *overridePose;
		else
		{
			const AvbdGpuLivePose lpA = poses[bA];
			tA = PxTransform(lpA.p, lpA.q);
		}
	}
	if (!staticB)
	{
		if (overridePose && bB == overrideBody)
			tB = *overridePose;
		else
		{
			const AvbdGpuLivePose lpB = poses[bB];
			tB = PxTransform(lpB.p, lpB.q);
		}
	}

	if (jr.jointFlags & eGEN_JOINT_POINT_LOCK)
	{
		const PxVec3 armA = staticA ? PxVec3(0.0f) : tA.q.rotate(jr.pointLocalA);
		const PxVec3 armB = staticB ? PxVec3(0.0f) : tB.q.rotate(jr.pointLocalB);
		const PxVec3 pA = staticA ? jr.pointLocalA : (tA.p + armA);
		const PxVec3 pB = staticB ? jr.pointLocalB : (tB.p + armB);
		out.anchorDiff = pA - pB;
		out.selfArm = (bA == overrideBody) ? armA : armB;
	}
	else
	{
		out.anchorDiff = PxVec3(0.0f);
		out.selfArm = PxVec3(0.0f);
	}

	const bool purePointLock = ((w.flags & eWORK_POINT_LOCK) != 0u) && ((jr.jointFlags & eGEN_JOINT_POINT_LOCK) != 0u);
	if (!purePointLock)
	{
		if (!staticA)
		{
			out.dPosA = tA.p - jr.pLinA;
			const PxQuat qLinA = jr.qLinA;
			out.dRotA = (tA.q.x == qLinA.x && tA.q.y == qLinA.y && tA.q.z == qLinA.z && tA.q.w == qLinA.w)
				? PxVec3(0.0f) : avbdQuatDeltaApply(qLinA, tA.q);
		}
		else
		{
			out.dPosA = PxVec3(0.0f);
			out.dRotA = PxVec3(0.0f);
		}
		if (!staticB)
		{
			out.dPosB = tB.p - jr.pLinB;
			const PxQuat qLinB = jr.qLinB;
			out.dRotB = (tB.q.x == qLinB.x && tB.q.y == qLinB.y && tB.q.z == qLinB.z && tB.q.w == qLinB.w)
				? PxVec3(0.0f) : avbdQuatDeltaApply(qLinB, tB.q);
		}
		else
		{
			out.dPosB = PxVec3(0.0f);
			out.dRotB = PxVec3(0.0f);
		}
	}

	if (needSelfQErr && !purePointLock)
	{
		const bool isA = (bA == overrideBody);
		const PxQuat& qLin = isA ? jr.qLinA : jr.qLinB;
		const PxQuat& qCur = isA ? tA.q : tB.q;
		if (qLin == qCur || qLin == -qCur)
			out.qErrSelf = PxQuat(0.0f, 0.0f, 0.0f, 1.0f);
		else
		{
			PxQuat err = qCur * qLin.getConjugate();
			if (err.w < 0.0f)
				err = -err;
			out.qErrSelf = err;
		}
	}
	else
	{
		out.qErrSelf = PxQuat(0.0f, 0.0f, 0.0f, 1.0f);
	}

	if (needVelDelta && (jr.jointFlags & eGEN_JOINT_HAS_DRIVE))
	{
		out.hasVel = 1u;
		if (!staticA)
		{
			const AvbdGpuBodyCold& bcA = bodiesCold[bA];
			out.vPosA = tA.p - bcA.startPose.p;
			out.vRotA = avbdQuatDeltaApply(bcA.startPose.q, tA.q);
		}
		else
		{
			out.vPosA = PxVec3(0.0f);
			out.vRotA = PxVec3(0.0f);
		}
		if (!staticB)
		{
			const AvbdGpuBodyCold& bcB = bodiesCold[bB];
			out.vPosB = tB.p - bcB.startPose.p;
			out.vRotB = avbdQuatDeltaApply(bcB.startPose.q, tB.q);
		}
		else
		{
			out.vPosB = PxVec3(0.0f);
			out.vRotB = PxVec3(0.0f);
		}
	}
	else
	{
		out.hasVel = 0u;
	}
}

struct JointEvalSlim
{
	PxVec3 dPosA, dRotA;
	PxVec3 dPosB, dRotB;
	PxVec3 anchorDiff;
};

__device__ __forceinline__ void buildJointEvalSlim(
	const GeneralJointRows& jr, const Work& w,
	const AvbdGpuLivePose* PX_RESTRICT poses,
	PxU32 overrideBody, const PxTransform* overridePose,
	JointEvalSlim& out, PxVec3* selfArmOut = NULL)
{
	const PxU32 bA = w.solver[0];
	const PxU32 bB = w.solver[1];
	const bool staticA = (w.flags & eWORK_STATIC_A) != 0u;
	const bool staticB = (w.flags & eWORK_STATIC_B) != 0u;

	PxTransform tA(PxIdentity);
	PxTransform tB(PxIdentity);
	if (!staticA)
	{
		if (overridePose && bA == overrideBody)
			tA = *overridePose;
		else
		{
			const AvbdGpuLivePose lpA = poses[bA];
			tA = PxTransform(lpA.p, lpA.q);
		}
	}
	if (!staticB)
	{
		if (overridePose && bB == overrideBody)
			tB = *overridePose;
		else
		{
			const AvbdGpuLivePose lpB = poses[bB];
			tB = PxTransform(lpB.p, lpB.q);
		}
	}

	if (jr.jointFlags & eGEN_JOINT_POINT_LOCK)
	{
		const PxVec3 armA = staticA ? PxVec3(0.0f) : tA.q.rotate(jr.pointLocalA);
		const PxVec3 armB = staticB ? PxVec3(0.0f) : tB.q.rotate(jr.pointLocalB);
		const PxVec3 pA = staticA ? jr.pointLocalA : (tA.p + armA);
		const PxVec3 pB = staticB ? jr.pointLocalB : (tB.p + armB);
		out.anchorDiff = pA - pB;
		if (selfArmOut)
			*selfArmOut = (bA == overrideBody) ? armA : armB;
	}
	else
	{
		out.anchorDiff = PxVec3(0.0f);
		if (selfArmOut)
			*selfArmOut = PxVec3(0.0f);
	}

	const bool purePointLock = ((w.flags & eWORK_POINT_LOCK) != 0u) && ((jr.jointFlags & eGEN_JOINT_POINT_LOCK) != 0u);
	if (!purePointLock)
	{
		if (!staticA)
		{
			out.dPosA = tA.p - jr.pLinA;
			const PxQuat qLinA = jr.qLinA;
			out.dRotA = (tA.q.x == qLinA.x && tA.q.y == qLinA.y && tA.q.z == qLinA.z && tA.q.w == qLinA.w)
				? PxVec3(0.0f) : avbdQuatDeltaApply(qLinA, tA.q);
		}
		else
		{
			out.dPosA = PxVec3(0.0f);
			out.dRotA = PxVec3(0.0f);
		}
		if (!staticB)
		{
			out.dPosB = tB.p - jr.pLinB;
			const PxQuat qLinB = jr.qLinB;
			out.dRotB = (tB.q.x == qLinB.x && tB.q.y == qLinB.y && tB.q.z == qLinB.z && tB.q.w == qLinB.w)
				? PxVec3(0.0f) : avbdQuatDeltaApply(qLinB, tB.q);
		}
		else
		{
			out.dPosB = PxVec3(0.0f);
			out.dRotB = PxVec3(0.0f);
		}
	}
}

__device__ __forceinline__ PxReal evalGeneralRowCSlim(
	const GeneralJointRows& jr, const Work& w, PxU32 r, const JointEvalSlim& jc)
{
	if (jr.rowFlags[r] & eGEN_ROW_POINT_LOCK)
		return jr.jLinA[r].dot(jc.anchorDiff);
	PxReal posC = jr.C[r];
	if (!(w.flags & eWORK_STATIC_A))
		posC += jr.jLinA[r].dot(jc.dPosA) + jr.jAngA[r].dot(jc.dRotA);
	if (!(w.flags & eWORK_STATIC_B))
		posC += jr.jLinB[r].dot(jc.dPosB) + jr.jAngB[r].dot(jc.dRotB);
	return posC;
}

__device__ __noinline__ PxReal evalGeneralDriveRowCSlim(
	const GeneralJointRows& jr, const Work& w, PxU32 r, PxReal posC,
	const AvbdGpuLivePose* PX_RESTRICT poses, const AvbdGpuBodyCold* PX_RESTRICT bodiesCold,
	PxU32 overrideBody, const PxTransform* overridePose)
{
	const PxReal total = jr.driveK[r] + jr.driveDOverDt[r];
	if (!(total > 0.0f))
		return 0.0f;
	PxReal velC = -jr.driveVelTarget[r];
	if (!(w.flags & eWORK_STATIC_A))
	{
		const PxU32 bA = w.solver[0];
		const PxTransform tA = (overridePose && bA == overrideBody) ? *overridePose : PxTransform(poses[bA].p, poses[bA].q);
		const AvbdGpuBodyCold& bcA = bodiesCold[bA];
		velC += jr.jLinA[r].dot(tA.p - bcA.startPose.p) + jr.jAngA[r].dot(avbdQuatDeltaApply(bcA.startPose.q, tA.q));
	}
	if (!(w.flags & eWORK_STATIC_B))
	{
		const PxU32 bB = w.solver[1];
		const PxTransform tB = (overridePose && bB == overrideBody) ? *overridePose : PxTransform(poses[bB].p, poses[bB].q);
		const AvbdGpuBodyCold& bcB = bodiesCold[bB];
		velC += jr.jLinB[r].dot(tB.p - bcB.startPose.p) + jr.jAngB[r].dot(avbdQuatDeltaApply(bcB.startPose.q, tB.q));
	}
	return (jr.driveK[r] * posC + jr.driveDOverDt[r] * velC) / total;
}

__device__ __forceinline__ PxReal evalGeneralRowCCached(
	const GeneralJointRows& jr, const Work& w, PxU32 r, const JointEvalCache& jc)
{
	const PxU8 flags = jr.rowFlags[r];
	if (flags & eGEN_ROW_POINT_LOCK)
		return jr.jLinA[r].dot(jc.anchorDiff);

	PxReal posC = jr.C[r];
	if (!(w.flags & eWORK_STATIC_A))
		posC += jr.jLinA[r].dot(jc.dPosA) + jr.jAngA[r].dot(jc.dRotA);
	if (!(w.flags & eWORK_STATIC_B))
		posC += jr.jLinB[r].dot(jc.dPosB) + jr.jAngB[r].dot(jc.dRotB);

	if (flags & eGEN_ROW_DRIVE)
	{
		const PxReal total = jr.driveK[r] + jr.driveDOverDt[r];
		if (!(total > 0.0f))
			return 0.0f;
		PxReal velC = -jr.driveVelTarget[r];
		if (!(w.flags & eWORK_STATIC_A))
			velC += jr.jLinA[r].dot(jc.vPosA) + jr.jAngA[r].dot(jc.vRotA);
		if (!(w.flags & eWORK_STATIC_B))
			velC += jr.jLinB[r].dot(jc.vPosB) + jr.jAngB[r].dot(jc.vRotB);
		return (jr.driveK[r] * posC + jr.driveDOverDt[r] * velC) / total;
	}
	return posC;
}

__device__ __forceinline__ PxReal evalGeneralRowC(const GeneralJointRows& jr, const Work& w, PxU32 r,
	const AvbdGpuLivePose* PX_RESTRICT poses, const AvbdGpuBodyCold* PX_RESTRICT bodiesCold,
	PxU32 overrideBody = PX_MAX_U32, const PxTransform* overridePose = NULL)
{
	const PxU32 bA = w.solver[0];
	const PxU32 bB = w.solver[1];
	const PxU8 flags = jr.rowFlags[r];

	auto getPose = [&](PxU32 b) -> PxTransform
	{
		if (overridePose && b == overrideBody)
			return *overridePose;
		const AvbdGpuLivePose lp = poses[b];
		return PxTransform(lp.p, lp.q);
	};

	if (flags & eGEN_ROW_POINT_LOCK)
	{
		const PxTransform tA = (w.flags & eWORK_STATIC_A) ? PxTransform(PxIdentity) : getPose(bA);
		const PxTransform tB = (w.flags & eWORK_STATIC_B) ? PxTransform(PxIdentity) : getPose(bB);
		const PxVec3 pA = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : (tA.p + tA.q.rotate(jr.pointLocalA));
		const PxVec3 pB = (w.flags & eWORK_STATIC_B) ? jr.pointLocalB : (tB.p + tB.q.rotate(jr.pointLocalB));
		return jr.jLinA[r].dot(pA - pB);
	}

	if (flags & eGEN_ROW_DRIVE)
	{
		PxReal posC = jr.C[r];
		PxReal velC = -jr.driveVelTarget[r];
		if (!(w.flags & eWORK_STATIC_A))
		{
			const PxTransform tA = getPose(bA);
			const AvbdGpuBodyCold& bcA = bodiesCold[bA];
			posC += jr.jLinA[r].dot(tA.p - jr.pLinA);
			posC += jr.jAngA[r].dot(avbdQuatDeltaApply(jr.qLinA, tA.q));
			velC += jr.jLinA[r].dot(tA.p - bcA.startPose.p);
			velC += jr.jAngA[r].dot(avbdQuatDeltaApply(bcA.startPose.q, tA.q));
		}
		if (!(w.flags & eWORK_STATIC_B))
		{
			const PxTransform tB = getPose(bB);
			const AvbdGpuBodyCold& bcB = bodiesCold[bB];
			posC += jr.jLinB[r].dot(tB.p - jr.pLinB);
			posC += jr.jAngB[r].dot(avbdQuatDeltaApply(jr.qLinB, tB.q));
			velC += jr.jLinB[r].dot(tB.p - bcB.startPose.p);
			velC += jr.jAngB[r].dot(avbdQuatDeltaApply(bcB.startPose.q, tB.q));
		}
		const PxReal total = jr.driveK[r] + jr.driveDOverDt[r];
		return (total > 0.0f) ? ((jr.driveK[r] * posC + jr.driveDOverDt[r] * velC) / total) : 0.0f;
	}

	PxReal C = jr.C[r];
	if (!(w.flags & eWORK_STATIC_A))
	{
		const PxTransform tA = getPose(bA);
		C += jr.jLinA[r].dot(tA.p - jr.pLinA);
		C += jr.jAngA[r].dot(avbdQuatDeltaApply(jr.qLinA, tA.q));
	}
	if (!(w.flags & eWORK_STATIC_B))
	{
		const PxTransform tB = getPose(bB);
		C += jr.jLinB[r].dot(tB.p - jr.pLinB);
		C += jr.jAngB[r].dot(avbdQuatDeltaApply(jr.qLinB, tB.q));
	}
	return C;
}

__device__ __noinline__ PxReal evalGeneralBodyScalarEnergy(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, PxU32 cBegin, PxU32 cEnd, PxU32 jBegin, PxU32 jEnd,
	const AvbdGpuBodyPrimal& bp, const PxMat33& inertiaF, const PxQuat& qTargetF,
	const PxTransform& refPose, const PxTransform& cand, const AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2,
	bool parallelRows)
{
	PxReal energy = 0.0f;
	if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
		(b - iter.numRigidBodies) < iter.totalArtiLinks &&
		iter.artiProxies[b - iter.numRigidBodies].hasEffMass != 0u)
	{
		const AvbdGpuArtiProxy& proxy = iter.artiProxies[b - iter.numRigidBodies];
		const PxVec3 dpF = cand.p - bp.target;
		const PxVec3 dthF = avbdGpuQuatLogWorld(bp.rotationTarget, cand.q);
		const PxReal x[6] = { dpF.x, dpF.y, dpF.z, dthF.x, dthF.y, dthF.z };
		#pragma unroll
		for (int rr = 0; rr < 6; ++rr)
		{
			PxReal rowSum = 0.0f;
			#pragma unroll
			for (int cc = 0; cc < 6; ++cc)
				rowSum += proxy.effMassInvH2(PxU32(rr), PxU32(cc)) * x[cc];
			energy += 0.5f * x[rr] * rowSum + x[rr] * proxy.forceBias[rr];
		}
	}
	else
	{
		const PxVec3 dp = cand.p - bp.target;
		energy = 0.5f * bp.massInvH2 * dp.magnitudeSquared() +
			avbdRotationInertialPotential<PxReal>(qTargetF, cand.q, inertiaF).energy;
	}

	for (PxU32 slot = cBegin; slot < cEnd; ++slot)
	{
		const PxU32 rowIdx = iter.bodyRowIndices[slot];
		const AvbdGpuRowPrimal& row = iter.rowsPrimal[rowIdx];
		if (row.flags & eAVBD_GPU_ROW_FS_SELF)
			continue;
		const AvbdGpuDual& dual = iter.duals[rowIdx];
		PxVec3 p0, p1;
		const PxU32 b0 = row.bodyA;
		const PxU32 b1 = row.bodyB;
		if (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS)
		{
			p0 = (b0 == b) ? cand.p : ((b0 != PX_MAX_U32 && b0 != 0u) ? poses[b0].p : row.normalArmA);
			p1 = (b1 == b) ? cand.p : ((b1 != PX_MAX_U32 && b1 != 0u) ? poses[b1].p : row.normalArmB);
		}
		else
		{
			if (b0 == b)
				p0 = cand.p + cand.q.rotate(row.normalArmA);
			else if (b0 != PX_MAX_U32)
				p0 = poses[b0].p + poses[b0].q.rotate(row.normalArmA);
			else
				p0 = row.normalArmA;

			if (b1 == b)
				p1 = cand.p + cand.q.rotate(row.normalArmB);
			else if (b1 != PX_MAX_U32)
				p1 = poses[b1].p + poses[b1].q.rotate(row.normalArmB);
			else
				p1 = row.normalArmB;
		}
		const PxReal cx = row.n.dot(p0 - p1) + row.normalBias;
		energy += avbdBoundedRowEnergyFloat(cx, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
	}

	const bool allPointLock = (p.state->genAllPointLock != 0u);
	for (PxU32 slot = jBegin; slot < jEnd; ++slot)
	{
		const PxU32 jid = p.genBodyJointIds[slot];
		const Work& w = p.work[jid];
		const GeneralJointRows& jr = p.genRows[jid];
		const bool isA = (w.solver[0] == b);
		const PxReal scale = isA ? w.invMassScale[0] : w.invMassScale[2];
		if (!(scale > 0.0f) || jr.numRows == 0u)
			continue;
		JointEvalCache jc;
		buildJointEvalCache(jr, w, poses, iter.bodiesCold, b, &cand, true, false, jc);
		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			const PxU8 rFlags = jr.rowFlags[r];
			if (!(rFlags & eGEN_ROW_ACTIVE))
				continue;
			const PxReal C = evalGeneralRowCCached(jr, w, r, jc);
			if (rFlags & eGEN_ROW_DRIVE)
			{
				const PxReal drivePen = generalDrivePenaltyCached(jr, r);
				if (drivePen > 0.0f)
					energy += scale * avbdBoundedRowEnergyFloat(C, drivePen, 0.0f, jr.minLambda[r], jr.maxLambda[r]);
			}
			else
			{
				const bool useFixedPointPen = ((rFlags & eGEN_ROW_POINT_LOCK) != 0u) && allPointLock;
				const PxReal hardPen = generalHardJointPenaltyCached(useFixedPointPen, jr.rho[r],
					jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2);
				energy += scale * avbdBoundedRowEnergyFloat(C, hardPen, jr.lambda[r], jr.minLambda[r], jr.maxLambda[r]);
			}
		}
	}
	if (iter.softCouplingRows && iter.softCouplingCounts && iter.softCouplingCounts[b] != 0u)
		energy += softCoupling::evalScalarEnergyOnRigid(iter, b, refPose, cand, parallelRows);
	if (softCoupling::particleWrenchCount(iter, b) != 0u)
		energy += softCoupling::evalParticleScalarEnergyOnRigid(iter, b, cand);
	return energy;
}

__device__ __forceinline__ bool detectCpuPreppedPointLock(
	const PxgConstraintData& cd, const Px1DConstraint* PX_RESTRICT srcRows,
	const PxTransform& startA, const PxTransform& startB, PxU32 wFlags,
	PxVec3& trueRAWorld)
{
	const PxVec3 rAWorld(cd.mRaWorld_linBreakForceW.x, cd.mRaWorld_linBreakForceW.y, cd.mRaWorld_linBreakForceW.z);
	const PxVec3 rBWorld(cd.mRbWorld_angBreakForceW.x, cd.mRbWorld_angBreakForceW.y, cd.mRbWorld_angBreakForceW.z);
	trueRAWorld = rAWorld;
	const uint4 meta = cd.mNumRows_Flags_StartIndex;
	if (meta.x != 3u || !rAWorld.isFinite() || !rBWorld.isFinite())
		return false;
	const PxU32 rowStart = meta.z;
	const bool staticA = (wFlags & eWORK_STATIC_A) != 0u;
	const bool staticB = (wFlags & eWORK_STATIC_B) != 0u;
	const PxReal angTolA = 1.0e-3f * (1.0f + rAWorld.magnitude());
	const PxReal angTolB = 1.0e-3f * (1.0f + rBWorld.magnitude());
	const PxU16 excluded = PxU16(Px1DConstraintFlag::eSPRING) | PxU16(Px1DConstraintFlag::eANGULAR_CONSTRAINT);

	PxVec3 linAxes[3];
	PxVec3 errorVec(0.0f);
	for (PxU32 r = 0u; r < 3u; ++r)
	{
		const Px1DConstraint& c1d = srcRows[rowStart + r];
		if ((c1d.flags & excluded) != 0u ||
			!(c1d.minImpulse < 0.0f && c1d.maxImpulse > 0.0f) ||
			c1d.velocityTarget != 0.0f ||
			!PxIsFinite(c1d.geometricError) ||
			PxAbs(c1d.linear0.magnitudeSquared() - 1.0f) >= 1.0e-3f ||
			(c1d.linear0 - c1d.linear1).magnitudeSquared() >= 1.0e-6f)
			return false;
		const PxVec3 expAngA = staticA ? PxVec3(0.0f) : rAWorld.cross(c1d.linear0);
		const PxVec3 expAngB = staticB ? PxVec3(0.0f) : rBWorld.cross(c1d.linear1);
		if ((c1d.angular0 - expAngA).magnitude() > angTolA ||
			(c1d.angular1 - expAngB).magnitude() > angTolB)
			return false;
		linAxes[r] = c1d.linear0;
		errorVec += c1d.linear0 * c1d.geometricError;
	}
	if (PxAbs(linAxes[0].dot(linAxes[1])) >= 1.0e-3f ||
		PxAbs(linAxes[0].dot(linAxes[2])) >= 1.0e-3f ||
		PxAbs(linAxes[1].dot(linAxes[2])) >= 1.0e-3f)
		return false;

	const PxVec3 startPA = staticA ? rAWorld : (startA.p + rAWorld);
	const PxVec3 startPB = staticB ? rBWorld : (startB.p + rBWorld);
	const PxVec3 rawDiff = startPA - startPB;
	const PxReal errTol = 1.0e-3f * (1.0f + rawDiff.magnitude() + errorVec.magnitude());
	const PxReal dShifted = (rawDiff - errorVec * 2.0f).magnitude();
	const PxReal dDirect = (rawDiff - errorVec).magnitude();
	if (PxMin(dShifted, dDirect) > errTol)
		return false;
	trueRAWorld = (dShifted <= dDirect) ? (rAWorld - errorVec) : rAWorld;
	return true;
}

__device__ __noinline__ bool refreshGeneralJoint(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 jid, bool initFromHistory, PxReal dt, PxReal invDt)
{
	const Work& w = p.work[jid];
	GeneralJointRows& jr = p.genRows[jid];
	if (w.flags & eWORK_DISABLED)
	{
		jr.numRows = 0u;
		jr.pointLocalA = PxVec3(0.0f);
		jr.pointLocalB = PxVec3(0.0f);
		jr.body0WorldOffset = PxVec3(0.0f);
		return true;
	}

	const PxU32 bA = w.solver[0];
	const PxU32 bB = w.solver[1];
	const bool isArtiExt = (w.flags & eWORK_ARTIC_EXTERNAL) != 0u;

	// CPU-prepped non-D6 rigid or external articulation joints (Fixed, Revolute, Spherical, Prismatic, Distance, Gear, custom):
	// rows were linearized once on host at step-start poses and uploaded to constraintRows / artiConstraintRows.
	// Bilateral 3D point-anchor rows (e.g. Spherical/Revolute/Fixed linear locks) are upgraded to exact nonlinear
	// anchor evaluation and live lever-arm refresh every iteration so large rotations stay drift-free.
	if (w.flags & eWORK_CPU_PREPPED)
	{
		if (!initFromHistory)
		{
			if (!(jr.jointFlags & eGEN_JOINT_POINT_LOCK))
				return true;
			const AvbdGpuLivePose lpA = iter.livePoses[bA];
			const AvbdGpuLivePose lpB = iter.livePoses[bB];
			const PxTransform poseA = (w.flags & eWORK_STATIC_A) ? PxTransform(PxIdentity) : PxTransform(lpA.p, lpA.q);
			const PxTransform poseB = (w.flags & eWORK_STATIC_B) ? PxTransform(PxIdentity) : PxTransform(lpB.p, lpB.q);
			const PxVec3 armA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : poseA.q.rotate(jr.pointLocalA);
			const PxVec3 armB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : poseB.q.rotate(jr.pointLocalB);
			const PxVec3 pA = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : (poseA.p + armA);
			const PxVec3 pB = (w.flags & eWORK_STATIC_B) ? jr.pointLocalB : (poseB.p + armB);
			const PxVec3 diff = pA - pB;
			const AvbdGpuBodyCold& bcA = iter.bodiesCold[bA];
			const AvbdGpuBodyCold& bcB = iter.bodiesCold[bB];
			for (PxU32 r = 0u; r < jr.numRows; ++r)
			{
				if (jr.rowFlags[r] & eGEN_ROW_POINT_LOCK)
				{
					const PxVec3 axis = jr.jLinA[r];
					jr.jAngA[r] = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : armA.cross(axis);
					jr.jAngB[r] = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : armB.cross(-axis);
					jr.C[r] = axis.dot(diff);
					jr.invMob[r] = computeJointRowInvMob(jr.jLinA[r], jr.jAngA[r], jr.jLinB[r], jr.jAngB[r], bcA, bcB, w);
					if (!PxIsFinite(jr.C[r]))
						return false;
				}
			}
			return true;
		}

		const PxgConstraintData& cd = isArtiExt ? p.pre->artiConstraintData[w.slot] : p.pre->constraintData[w.slot];
		const Px1DConstraint* PX_RESTRICT srcRows = isArtiExt ? p.pre->artiConstraintRows : p.pre->constraintRows;
		const uint4 meta = cd.mNumRows_Flags_StartIndex;
		const PxU32 nbRows = PxMin(meta.x, kMaxGenRowsPerJoint);
		const PxU32 rowStart = meta.z;
		const PxTransform startA = (w.flags & eWORK_STATIC_A) ? PxTransform(PxIdentity) : iter.bodiesCold[bA].startPose;
		const PxTransform startB = (w.flags & eWORK_STATIC_B) ? PxTransform(PxIdentity) : iter.bodiesCold[bB].startPose;
		const PxVec3 rAWorld(cd.mRaWorld_linBreakForceW.x, cd.mRaWorld_linBreakForceW.y, cd.mRaWorld_linBreakForceW.z);
		const PxVec3 rBWorld(cd.mRbWorld_angBreakForceW.x, cd.mRbWorld_angBreakForceW.y, cd.mRbWorld_angBreakForceW.z);
		const PxU32 histSlot = p.pre->nbD6RigidJoints + p.pre->nbD6ArtiJoints + w.wb;
		const bool hasHist = (p.history != nullptr) && (histSlot < p.historySlots);
		const PxU32 nodeA = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
		const PxU32 nodeB = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
		const PxReal lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA * AVBD_JOINT_GAMMA);

		if ((w.flags & eWORK_POINT_LOCK) && nbRows == 3u)
		{
			const bool useFixedPointPen = (p.state->genAllPointLock != 0u);
			History hist;
			bool warm = false;
			if (hasHist)
			{
				hist = p.history[histSlot];
				warm = (hist.mask == 7u) && (hist.revision == p.revision) && (hist.wb == w.wb) &&
					(hist.numRows == 3u) && (hist.pointInitialized != 0u) &&
					(hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
					hist.pointLocalA.isFinite() && hist.pointLocalB.isFinite();
			}

			PxVec3 localA, localB;
			if (warm)
			{
				localA = hist.pointLocalA;
				localB = hist.pointLocalB;
			}
			else
			{
				PxVec3 trueRA = rAWorld;
				detectCpuPreppedPointLock(cd, srcRows, startA, startB, w.flags, trueRA);
				localA = (w.flags & eWORK_STATIC_A) ? trueRA : startA.q.rotateInv(trueRA);
				localB = (w.flags & eWORK_STATIC_B) ? rBWorld : startB.q.rotateInv(rBWorld);
			}

			const AvbdGpuLivePose lpA = iter.livePoses[bA];
			const AvbdGpuLivePose lpB = iter.livePoses[bB];
			const PxTransform poseA = (w.flags & eWORK_STATIC_A) ? PxTransform(PxIdentity) : PxTransform(lpA.p, lpA.q);
			const PxTransform poseB = (w.flags & eWORK_STATIC_B) ? PxTransform(PxIdentity) : PxTransform(lpB.p, lpB.q);
			if (!poseA.isValid() || !poseB.isValid())
				return false;

			const PxVec3 armA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : poseA.q.rotate(localA);
			const PxVec3 armB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : poseB.q.rotate(localB);
			const PxVec3 pA = (w.flags & eWORK_STATIC_A) ? localA : (poseA.p + armA);
			const PxVec3 pB = (w.flags & eWORK_STATIC_B) ? localB : (poseB.p + armB);
			const PxVec3 diff = pA - pB;

			jr.pLinA = poseA.p;
			jr.qLinA = poseA.q;
			jr.pLinB = poseB.p;
			jr.qLinB = poseB.q;
			jr.pointLocalA = localA;
			jr.pointLocalB = localB;
			jr.body0WorldOffset = (w.flags & eWORK_STATIC_A) ? localA : armA;
			jr.numRows = 3u;

			bool outForce = false;
			PxReal sharedMinL = -PX_MAX_F32;
			PxReal sharedMaxL = PX_MAX_F32;
			for (PxU32 r = 0u; r < 3u; ++r)
			{
				const Px1DConstraint& c1d = srcRows[rowStart + r];
				if (c1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE)
					outForce = true;
				sharedMinL = PxMax(sharedMinL, -c1d.maxImpulse);
				sharedMaxL = PxMin(sharedMaxL, -c1d.minImpulse);
			}
			const PxU8 rowFlagBits = PxU8(eGEN_ROW_ACTIVE | eGEN_ROW_POINT_LOCK | (outForce ? eGEN_ROW_OUTPUT_FORCE : 0u));
			for (PxU32 r = 0u; r < 3u; ++r)
			{
				const PxVec3 axis(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
				jr.jLinA[r] = axis;
				jr.jLinB[r] = -axis;
				jr.jAngA[r] = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : armA.cross(axis);
				jr.jAngB[r] = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : armB.cross(-axis);
				jr.C[r] = diff[r];
				jr.C0[r] = diff[r];
				jr.minLambda[r] = sharedMinL;
				jr.maxLambda[r] = sharedMaxL;
				jr.driveK[r] = 0.0f;
				jr.driveDOverDt[r] = 0.0f;
				jr.driveVelTarget[r] = 0.0f;
				jr.rowFlags[r] = rowFlagBits;
				jr.lambda[r] = warm ? PxMin(sharedMaxL, PxMax(sharedMinL, hist.lambda[r] * lamWarm)) : 0.0f;
				jr.rho[r] = useFixedPointPen ? AVBD_POINT_LOCK_PENALTY : (warm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO);
				if (!PxIsFinite(jr.C[r]))
					return false;
			}
			finalizeGeneralJointCache(jr, w, iter.bodiesCold);
			return true;
		}

		PxVec3 linErrVec(0.0f);
		for (PxU32 r = 0u; r < nbRows; ++r)
		{
			const Px1DConstraint& c1d = srcRows[rowStart + r];
			if ((c1d.flags & (PxU16(Px1DConstraintFlag::eSPRING) | PxU16(Px1DConstraintFlag::eANGULAR_CONSTRAINT))) == 0u &&
				c1d.minImpulse < 0.0f && c1d.maxImpulse > 0.0f &&
				c1d.velocityTarget == 0.0f &&
				PxAbs(c1d.linear0.magnitudeSquared() - 1.0f) < 1.0e-3f &&
				(c1d.linear0 - c1d.linear1).magnitudeSquared() < 1.0e-6f)
			{
				linErrVec += c1d.linear0 * c1d.geometricError;
			}
		}
		const PxVec3 rawPA = (w.flags & eWORK_STATIC_A) ? rAWorld : (startA.p + rAWorld);
		const PxVec3 rawPB = (w.flags & eWORK_STATIC_B) ? rBWorld : (startB.p + rBWorld);
		const PxVec3 rawDiff = rawPA - rawPB;
		const PxVec3 effRA = ((rawDiff - linErrVec * 2.0f).magnitudeSquared() < (rawDiff - linErrVec).magnitudeSquared())
			? (rAWorld - linErrVec) : rAWorld;
		const PxVec3 localA = (w.flags & eWORK_STATIC_A) ? effRA : startA.q.rotateInv(effRA);
		const PxVec3 localB = (w.flags & eWORK_STATIC_B) ? rBWorld : startB.q.rotateInv(rBWorld);
		const PxVec3 startPA = (w.flags & eWORK_STATIC_A) ? localA : (startA.p + effRA);
		const PxVec3 startPB = (w.flags & eWORK_STATIC_B) ? localB : (startB.p + rBWorld);
		const PxVec3 startDiff = startPA - startPB;
		const PxReal angTolA = 1.0e-3f * (1.0f + rAWorld.magnitude());
		const PxReal angTolB = 1.0e-3f * (1.0f + rBWorld.magnitude());
		const PxReal errTol = 1.0e-3f * (1.0f + startDiff.magnitude());

		History histGen;
		bool canWarmGen = false;
		if (hasHist)
		{
			histGen = p.history[histSlot];
			canWarmGen = (histGen.mask == 0u) && (histGen.revision == p.revision) &&
				(histGen.wb == w.wb) && (histGen.numRows == nbRows) &&
				(histGen.node[0] == nodeA) && (histGen.node[1] == nodeB);
		}

		jr.pLinA = startA.p;
		jr.qLinA = startA.q;
		jr.pLinB = startB.p;
		jr.qLinB = startB.q;
		jr.pointLocalA = localA;
		jr.pointLocalB = localB;
		jr.body0WorldOffset = rAWorld;
		jr.numRows = nbRows;

		for (PxU32 r = 0u; r < nbRows; ++r)
		{
			const Px1DConstraint& c1d = srcRows[rowStart + r];
			jr.jLinA[r] = c1d.linear0;
			jr.jAngA[r] = c1d.angular0;
			jr.jLinB[r] = -c1d.linear1;
			jr.jAngB[r] = -c1d.angular1;
			jr.C[r] = c1d.geometricError;
			jr.C0[r] = c1d.geometricError;

			PxReal minL = -c1d.maxImpulse;
			PxReal maxL = -c1d.minImpulse;
			PxU8 rFlags = eGEN_ROW_ACTIVE;
			if (c1d.minImpulse >= 0.0f && c1d.maxImpulse > 0.0f)
				rFlags |= eGEN_ROW_UNILATERAL;
			if (c1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE)
				rFlags |= eGEN_ROW_OUTPUT_FORCE;

			PxReal lam = canWarmGen ? PxMin(maxL, PxMax(minL, histGen.lambda[r] * lamWarm)) : 0.0f;
			PxReal rho = canWarmGen ? warmRho(histGen.rho[r]) : AVBD_JOINT_RHO;
			if (c1d.flags & Px1DConstraintFlag::eSPRING)
			{
				rFlags |= eGEN_ROW_DRIVE;
				const PxReal k = PxMax(c1d.mods.spring.stiffness, 0.0f);
				const PxReal dOverDt = PxMax(c1d.mods.spring.damping, 0.0f) * invDt;
				jr.driveK[r] = k;
				jr.driveDOverDt[r] = dOverDt;
				jr.driveVelTarget[r] = c1d.velocityTarget * dt;
				if (c1d.flags & Px1DConstraintFlag::eACCELERATION_SPRING)
					rFlags |= eGEN_ROW_ACCEL_DRIVE;
				if (!(c1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT))
				{
					maxL = PxMin(maxL, 0.0f);
					rFlags |= eGEN_ROW_UNILATERAL;
				}
				else if (!(w.flags & eWORK_DRIVE_LIMITS_ARE_FORCES) && dt > 0.0f)
				{
					minL *= invDt;
					maxL *= invDt;
				}
				rho = k + dOverDt;
				if (!(rho > 0.0f))
					rFlags &= ~PxU8(eGEN_ROW_ACTIVE);
			}
			else
			{
				jr.driveK[r] = 0.0f;
				jr.driveDOverDt[r] = 0.0f;
				jr.driveVelTarget[r] = 0.0f;
				if (rFlags & eGEN_ROW_UNILATERAL)
					lam = PxMin(maxL, PxMax(minL, lam));
				else if (c1d.velocityTarget == 0.0f &&
					PxAbs(c1d.linear0.magnitudeSquared() - 1.0f) < 1.0e-3f &&
					(c1d.linear0 - c1d.linear1).magnitudeSquared() < 1.0e-6f)
				{
					const PxVec3 expAngA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : rAWorld.cross(c1d.linear0);
					const PxVec3 expAngB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : rBWorld.cross(c1d.linear1);
					if ((c1d.angular0 - expAngA).magnitude() <= angTolA &&
						(c1d.angular1 - expAngB).magnitude() <= angTolB &&
						PxAbs(c1d.geometricError - c1d.linear0.dot(startDiff)) <= errTol)
					{
						rFlags |= eGEN_ROW_POINT_LOCK;
					}
				}
			}

			jr.minLambda[r] = minL;
			jr.maxLambda[r] = maxL;
			jr.lambda[r] = lam;
			jr.rho[r] = rho;
			jr.rowFlags[r] = rFlags;

			if (!jr.jLinA[r].isFinite() || !jr.jAngA[r].isFinite() ||
				!jr.jLinB[r].isFinite() || !jr.jAngB[r].isFinite() || !PxIsFinite(jr.C[r]))
				return false;
		}
		finalizeGeneralJointCache(jr, w, iter.bodiesCold);
		return true;
	}

	const PxgD6JointData& j = isArtiExt ? p.pre->artiJointData[w.slot] : p.pre->rigidJointData[w.slot];
	const PxU32 histSlot = isArtiExt ? (p.pre->nbD6RigidJoints + w.slot) : w.slot;
	const AvbdGpuLivePose lpA = iter.livePoses[bA];
	const AvbdGpuLivePose lpB = iter.livePoses[bB];
	const PxTransform poseA = (w.flags & eWORK_STATIC_A) ? PxTransform(PxIdentity) : PxTransform(lpA.p, lpA.q);
	const PxTransform poseB = (w.flags & eWORK_STATIC_B) ? PxTransform(PxIdentity) : PxTransform(lpB.p, lpB.q);

	if (!j.c2b[0].isValid() || !j.c2b[1].isValid() || !poseA.isValid() || !poseB.isValid())
		return false;

	jr.pLinA = poseA.p;
	jr.qLinA = poseA.q;
	jr.pLinB = poseB.p;
	jr.qLinB = poseB.q;

	// Fast exact spherical point-lock path: always bypasses heavy D6JointSolverPrep even in mixed mechanisms.
	if (w.flags & eWORK_POINT_LOCK)
	{
		const bool useFixedPointPen = (p.state->genAllPointLock != 0u);
		const History& hist = p.history[histSlot];
		const PxU32 nodeA = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
		const PxU32 nodeB = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
		const bool warm = initFromHistory && (hist.mask == j.locked) && (hist.revision == p.revision) &&
			(hist.wb == w.wb) && (hist.numRows == 3u) &&
			(hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
			(hist.anchor[0].p == j.c2b[0].p) && (hist.anchor[0].q == j.c2b[0].q) &&
			(hist.anchor[1].p == j.c2b[1].p) && (hist.anchor[1].q == j.c2b[1].q);

		jr.pointLocalA = j.c2b[0].p;
		jr.pointLocalB = j.c2b[1].p;
		const PxVec3 armA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : poseA.q.rotate(jr.pointLocalA);
		const PxVec3 armB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : poseB.q.rotate(jr.pointLocalB);
		const PxVec3 pA = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : (poseA.p + armA);
		const PxVec3 pB = (w.flags & eWORK_STATIC_B) ? jr.pointLocalB : (poseB.p + armB);
		const PxVec3 diff = pA - pB;
		jr.body0WorldOffset = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : armA;
		jr.numRows = 3u;

		const AvbdGpuBodyCold& bcA = iter.bodiesCold[bA];
		const AvbdGpuBodyCold& bcB = iter.bodiesCold[bB];
		const PxReal invMassA = bcA.isDynamic ? (bcA.invMass * w.invMassScale[0]) : 0.0f;
		const PxReal invMassB = bcB.isDynamic ? (bcB.invMass * w.invMassScale[2]) : 0.0f;
		PxReal minM = PX_MAX_F32, maxM = 0.0f;
		if (invMassA > 0.0f) { const PxReal m = 1.0f / invMassA; minM = PxMin(minM, m); maxM = PxMax(maxM, m); }
		if (invMassB > 0.0f) { const PxReal m = 1.0f / invMassB; minM = PxMin(minM, m); maxM = PxMax(maxM, m); }
		jr.pointMinMass = (maxM > 0.0f) ? minM : 0.0f;
		jr.pointMaxMass = maxM;

		for (PxU32 r = 0u; r < 3u; ++r)
		{
			const PxVec3 axis(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
			const PxVec3 jAngA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : armA.cross(axis);
			const PxVec3 jAngB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : armB.cross(-axis);
			jr.jLinA[r] = axis;
			jr.jLinB[r] = -axis;
			jr.jAngA[r] = jAngA;
			jr.jAngB[r] = jAngB;
			jr.C[r] = diff[r];
			jr.minLambda[r] = -PX_MAX_F32;
			jr.maxLambda[r] = PX_MAX_F32;
			jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_POINT_LOCK | eGEN_ROW_OUTPUT_FORCE;
			jr.invMob[r] = computeJointRowInvMob(axis, jAngA, -axis, jAngB, bcA, bcB, w);
			if (initFromHistory)
			{
				const PxReal lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA * AVBD_JOINT_GAMMA);
				jr.lambda[r] = warm ? (hist.lambda[r] * lamWarm) : 0.0f;
				jr.rho[r] = useFixedPointPen ? AVBD_POINT_LOCK_PENALTY : (warm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO);
			}
			if (!PxIsFinite(jr.C[r]))
				return false;
		}
		jr.jointFlags = eGEN_JOINT_POINT_LOCK | eGEN_JOINT_FAST_LOCK_ACTIVE;
		return true;
	}

	// Fast zero-scratch analytical path for pure locked Universal-Twist (4 rows), Revolute (5 rows), and
	// Fixed (6 rows) D6 joints without limits or drives: bypasses D6JointSolverPrep and 1.34KB genScratch1d writes.
	if (w.flags & eWORK_FAST_LOCK)
	{
		const bool isFixed = (j.locked == 63u);
		const bool isTwistLock = (j.locked == 15u);
		const PxQuat qWA = (w.flags & eWORK_STATIC_A) ? j.c2b[0].q : (poseA.q * j.c2b[0].q);
		const PxQuat qWB = (w.flags & eWORK_STATIC_B) ? j.c2b[1].q : (poseB.q * j.c2b[1].q);
		PxU32 freeIdx = 2u;
		PxVec3 freeA(0.0f), freeB(0.0f);
		bool canFast = isFixed || isTwistLock;
		if (!canFast)
		{
			freeIdx = (j.locked == 55u) ? 0u : ((j.locked == 47u) ? 1u : 2u);
			freeA = (freeIdx == 0u) ? qWA.getBasisVector0() : ((freeIdx == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
			freeB = (freeIdx == 0u) ? qWB.getBasisVector0() : ((freeIdx == 1u) ? qWB.getBasisVector1() : qWB.getBasisVector2());
			canFast = (freeA.dot(freeB) > 0.25f);
		}
		if (canFast)
		{
			const PxU32 nbRows = isFixed ? 6u : (isTwistLock ? 4u : 5u);
			const History& hist = p.history[histSlot];
			const PxU32 nodeA = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
			const PxU32 nodeB = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
			const bool warm = initFromHistory && (hist.mask == j.locked) && (hist.revision == p.revision) &&
				(hist.wb == w.wb) && (hist.numRows == nbRows) &&
				(hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
				(hist.anchor[0].p == j.c2b[0].p) && (hist.anchor[0].q == j.c2b[0].q) &&
				(hist.anchor[1].p == j.c2b[1].p) && (hist.anchor[1].q == j.c2b[1].q);
			const PxReal lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u)
				? 0.5f : (AVBD_JOINT_ALPHA * AVBD_JOINT_GAMMA);

			const PxVec3 armA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : poseA.q.rotate(j.c2b[0].p);
			const PxVec3 armB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : poseB.q.rotate(j.c2b[1].p);
			const PxVec3 pA = (w.flags & eWORK_STATIC_A) ? j.c2b[0].p : (poseA.p + armA);
			const PxVec3 pB = (w.flags & eWORK_STATIC_B) ? j.c2b[1].p : (poseB.p + armB);
			const PxVec3 diff = pA - pB;

			if (!initFromHistory && jr.numRows == nbRows && (jr.jointFlags & eGEN_JOINT_FAST_LOCK_ACTIVE))
			{
				for (PxU32 r = 0u; r < 3u; ++r)
				{
					const PxVec3 axis(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
					jr.jAngA[r] = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : armA.cross(axis);
					jr.jAngB[r] = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : armB.cross(-axis);
					jr.C[r] = diff[r];
					if (!PxIsFinite(jr.C[r]))
						return false;
				}
				if (isFixed)
				{
					const PxVec3 angErr = avbdGpuQuatLogWorld(qWB, qWA);
					for (PxU32 k = 0u; k < 3u; ++k)
					{
						jr.C[3u + k] = angErr[k];
						if (!PxIsFinite(angErr[k]))
							return false;
					}
				}
				else if (isTwistLock)
				{
					PxQuat qWBN = qWB;
					if (!(w.flags & eWORK_EXTENDED_LIMITS) && qWA.dot(qWBN) < 0.0f)
						qWBN = -qWBN;
					const PxQuat qB2qA = qWA.getConjugate() * qWBN;
					PxVec3 jRow[3];
					computeJacobianAxes(jRow, qWA, qWBN);
					jr.jAngA[3] = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : jRow[0];
					jr.jAngB[3] = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : -jRow[0];
					jr.C[3] = -qB2qA.x;
					jr.invMob[3] = computeJointRowInvMob(jr.jLinA[3], jr.jAngA[3], jr.jLinB[3], jr.jAngB[3],
						iter.bodiesCold[bA], iter.bodiesCold[bB], w);
					if (!PxIsFinite(jr.C[3]) || !jRow[0].isFinite())
						return false;
				}
				else
				{
					const PxU32 lock0 = (freeIdx + 1u) % 3u;
					const PxU32 lock1 = (freeIdx + 2u) % 3u;
					const PxVec3 a0 = (lock0 == 0u) ? qWA.getBasisVector0() : ((lock0 == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
					const PxVec3 a1 = (lock1 == 0u) ? qWA.getBasisVector0() : ((lock1 == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
					const PxVec3 crossAB = freeA.cross(freeB);
					const PxReal sinTh = crossAB.magnitude();
					const PxVec3 errVec = (sinTh > 1.0e-6f) ? (crossAB * (asinf(PxMin(sinTh, 1.0f)) / sinTh)) : crossAB;
					const PxVec3 axes[2] = { a0, a1 };
					for (PxU32 k = 0u; k < 2u; ++k)
					{
						const PxU32 r = 3u + k;
						const PxReal errK = -axes[k].dot(errVec);
						jr.jAngA[r] = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : axes[k];
						jr.jAngB[r] = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : -axes[k];
						jr.C[r] = errK;
						if (!PxIsFinite(errK))
							return false;
					}
				}
				return true;
			}

			jr.pointLocalA = j.c2b[0].p;
			jr.pointLocalB = j.c2b[1].p;
			jr.body0WorldOffset = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : armA;
			jr.numRows = nbRows;

			const AvbdGpuBodyCold& bcA = iter.bodiesCold[bA];
			const AvbdGpuBodyCold& bcB = iter.bodiesCold[bB];
			jr.pointMinMass = 0.0f;
			jr.pointMaxMass = 0.0f;

			for (PxU32 r = 0u; r < 3u; ++r)
			{
				const PxVec3 axis(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
				const PxVec3 jAngA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : armA.cross(axis);
				const PxVec3 jAngB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : armB.cross(-axis);
				jr.jLinA[r] = axis;
				jr.jLinB[r] = -axis;
				jr.jAngA[r] = jAngA;
				jr.jAngB[r] = jAngB;
				jr.C[r] = diff[r];
				if (initFromHistory)
				{
					jr.lambda[r] = warm ? (hist.lambda[r] * lamWarm) : 0.0f;
					jr.rho[r] = warm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO;
				}
				jr.minLambda[r] = -PX_MAX_F32;
				jr.maxLambda[r] = PX_MAX_F32;
				jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_POINT_LOCK | eGEN_ROW_OUTPUT_FORCE;
				jr.invMob[r] = computeJointRowInvMob(axis, jAngA, -axis, jAngB, bcA, bcB, w);
				if (!PxIsFinite(jr.C[r]))
					return false;
			}

			if (isFixed)
			{
				const PxVec3 angErr = avbdGpuQuatLogWorld(qWB, qWA);
				for (PxU32 k = 0u; k < 3u; ++k)
				{
					const PxU32 r = 3u + k;
					const PxVec3 axis(k == 0u ? 1.0f : 0.0f, k == 1u ? 1.0f : 0.0f, k == 2u ? 1.0f : 0.0f);
					const PxVec3 jAngA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : axis;
					const PxVec3 jAngB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : -axis;
					jr.jLinA[r] = PxVec3(0.0f);
					jr.jLinB[r] = PxVec3(0.0f);
					jr.jAngA[r] = jAngA;
					jr.jAngB[r] = jAngB;
					jr.C[r] = angErr[k];
					if (initFromHistory)
					{
						jr.lambda[r] = warm ? (hist.lambda[r] * lamWarm) : 0.0f;
						jr.rho[r] = warm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO;
					}
					jr.minLambda[r] = -PX_MAX_F32;
					jr.maxLambda[r] = PX_MAX_F32;
					jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_OUTPUT_FORCE;
					jr.invMob[r] = computeJointRowInvMob(PxVec3(0.0f), jAngA, PxVec3(0.0f), jAngB, bcA, bcB, w);
					if (!PxIsFinite(jr.C[r]))
						return false;
				}
			}
			else if (isTwistLock)
			{
				PxQuat qWBN = qWB;
				if (!(w.flags & eWORK_EXTENDED_LIMITS) && qWA.dot(qWBN) < 0.0f)
					qWBN = -qWBN;
				const PxQuat qB2qA = qWA.getConjugate() * qWBN;
				PxVec3 jRow[3];
				computeJacobianAxes(jRow, qWA, qWBN);
				const PxU32 r = 3u;
				const PxVec3 jAngA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : jRow[0];
				const PxVec3 jAngB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : -jRow[0];
				jr.jLinA[r] = PxVec3(0.0f);
				jr.jLinB[r] = PxVec3(0.0f);
				jr.jAngA[r] = jAngA;
				jr.jAngB[r] = jAngB;
				jr.C[r] = -qB2qA.x;
				if (initFromHistory)
				{
					jr.lambda[r] = warm ? (hist.lambda[r] * lamWarm) : 0.0f;
					jr.rho[r] = warm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO;
				}
				jr.minLambda[r] = -PX_MAX_F32;
				jr.maxLambda[r] = PX_MAX_F32;
				jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_OUTPUT_FORCE;
				jr.invMob[r] = computeJointRowInvMob(PxVec3(0.0f), jAngA, PxVec3(0.0f), jAngB, bcA, bcB, w);
				if (!PxIsFinite(jr.C[r]) || !jRow[0].isFinite())
					return false;
			}
			else
			{
				const PxU32 lock0 = (freeIdx + 1u) % 3u;
				const PxU32 lock1 = (freeIdx + 2u) % 3u;
				const PxVec3 a0 = (lock0 == 0u) ? qWA.getBasisVector0() : ((lock0 == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
				const PxVec3 a1 = (lock1 == 0u) ? qWA.getBasisVector0() : ((lock1 == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
				const PxVec3 crossAB = freeA.cross(freeB);
				const PxReal sinTh = crossAB.magnitude();
				const PxVec3 errVec = (sinTh > 1.0e-6f) ? (crossAB * (asinf(PxMin(sinTh, 1.0f)) / sinTh)) : crossAB;
				const PxVec3 axes[2] = { a0, a1 };
				for (PxU32 k = 0u; k < 2u; ++k)
				{
					const PxU32 r = 3u + k;
					const PxReal errK = -axes[k].dot(errVec);
					const PxVec3 jAngA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : axes[k];
					const PxVec3 jAngB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : -axes[k];
					jr.jLinA[r] = PxVec3(0.0f);
					jr.jLinB[r] = PxVec3(0.0f);
					jr.jAngA[r] = jAngA;
					jr.jAngB[r] = jAngB;
					jr.C[r] = errK;
					if (initFromHistory)
					{
						jr.lambda[r] = warm ? (hist.lambda[r] * lamWarm) : 0.0f;
						jr.rho[r] = warm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO;
					}
					jr.minLambda[r] = -PX_MAX_F32;
					jr.maxLambda[r] = PX_MAX_F32;
					jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_OUTPUT_FORCE;
					jr.invMob[r] = computeJointRowInvMob(PxVec3(0.0f), jAngA, PxVec3(0.0f), jAngB, bcA, bcB, w);
					if (!PxIsFinite(jr.C[r]))
						return false;
				}
			}
			jr.jointFlags = eGEN_JOINT_POINT_LOCK | eGEN_JOINT_FAST_LOCK_ACTIVE | (isFixed ? eGEN_JOINT_FIXED_ANG : 0u);
			return true;
		}
	}

	// General D6 row compilation via PhysX's own device D6JointSolverPrep using L2-resident device scratch (zero stack spill).
	Px1DConstraint* PX_RESTRICT rows1d = p.genScratch1d ? (p.genScratch1d + jid * kMaxGenRowsPerJoint) : NULL;
	if (!rows1d)
		return false;
	for (PxU32 r = 0u; r < kMaxGenRowsPerJoint; ++r)
	{
		rows1d[r].linear0 = PxVec3(0.0f);
		rows1d[r].geometricError = 0.0f;
		rows1d[r].angular0 = PxVec3(0.0f);
		rows1d[r].velocityTarget = 0.0f;
		rows1d[r].linear1 = PxVec3(0.0f);
		rows1d[r].minImpulse = -PX_MAX_F32;
		rows1d[r].angular1 = PxVec3(0.0f);
		rows1d[r].maxImpulse = PX_MAX_F32;
		rows1d[r].mods.bounce.restitution = 0.0f;
		rows1d[r].mods.bounce.velocityThreshold = 0.0f;
		rows1d[r].flags = 0u;
		rows1d[r].solveHint = 0u;
	}

	PxVec3 cA2w(0.0f), cB2w(0.0f);
	const bool useExt = (w.flags & eWORK_EXTENDED_LIMITS) != 0u;
	PxU32 nbRows = D6JointSolverPrep(rows1d, j, poseA, poseB, useExt, cA2w, cB2w);
	if (nbRows > kMaxGenRowsPerJoint)
		nbRows = kMaxGenRowsPerJoint;

	jr.pointLocalA = PxVec3(0.0f);
	jr.pointLocalB = PxVec3(0.0f);
	jr.body0WorldOffset = cA2w - poseA.p;

	// Save previous multipliers/penalties safely before overwriting, aligning locked tail on row-count changes.
	PxReal prevLam[kMaxGenRowsPerJoint];
	PxReal prevRho[kMaxGenRowsPerJoint];
	PxU32 prevCount = 0u;
	bool canWarm = false;
	if (initFromHistory)
	{
		const History& hist = p.history[histSlot];
		const PxU32 nodeA = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
		const PxU32 nodeB = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
		canWarm = (hist.mask == j.locked) && (hist.revision == p.revision) && (hist.wb == w.wb) &&
			(hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
			(hist.anchor[0].p == j.c2b[0].p) && (hist.anchor[0].q == j.c2b[0].q) &&
			(hist.anchor[1].p == j.c2b[1].p) && (hist.anchor[1].q == j.c2b[1].q);
		prevCount = hist.numRows;
		for (PxU32 r = 0u; r < kMaxGenRowsPerJoint; ++r)
		{
			// Featherstone-coupled rotating-frame solverPrep rows have no -alpha*C0 softening; dampen warmstart to match CPU.
			const PxReal lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA * AVBD_JOINT_GAMMA);
			prevLam[r] = canWarm ? (hist.lambda[r] * lamWarm) : 0.0f;
			prevRho[r] = canWarm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO;
		}
	}
	else
	{
		canWarm = true;
		prevCount = jr.numRows;
		for (PxU32 r = 0u; r < prevCount; ++r)
		{
			prevLam[r] = jr.lambda[r];
			prevRho[r] = jr.rho[r];
		}
	}

	const PxU32 lockedCount = PxU32(__popc(j.locked & 0x3fu));
	const bool exactMatch = canWarm && (prevCount == nbRows);
	const bool tailAlign = canWarm && !exactMatch && (lockedCount > 0u) && (prevCount >= lockedCount) && (nbRows >= lockedCount);

	jr.numRows = nbRows;
	for (PxU32 r = 0u; r < nbRows; ++r)
	{
		const Px1DConstraint& c1d = rows1d[r];
		jr.jLinA[r] = c1d.linear0;
		jr.jAngA[r] = c1d.angular0;
		jr.jLinB[r] = -c1d.linear1;
		jr.jAngB[r] = -c1d.angular1;
		jr.C[r] = c1d.geometricError;
		if (initFromHistory)
			jr.C0[r] = c1d.geometricError;

		PxReal minL = -c1d.maxImpulse;
		PxReal maxL = -c1d.minImpulse;
		PxU8 rFlags = eGEN_ROW_ACTIVE;
		if (c1d.minImpulse >= 0.0f && c1d.maxImpulse > 0.0f)
			rFlags |= eGEN_ROW_UNILATERAL;
		if (c1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE)
			rFlags |= eGEN_ROW_OUTPUT_FORCE;

		PxReal lam = 0.0f;
		PxReal rho = AVBD_JOINT_RHO;
		if (exactMatch)
		{
			lam = prevLam[r];
			rho = prevRho[r];
		}
		else if (tailAlign && r >= (nbRows - lockedCount))
		{
			const PxU32 oldIdx = (prevCount - lockedCount) + (r - (nbRows - lockedCount));
			lam = prevLam[oldIdx];
			rho = prevRho[oldIdx];
		}

		if (c1d.flags & Px1DConstraintFlag::eSPRING)
		{
			rFlags |= eGEN_ROW_DRIVE;
			const PxReal k = PxMax(c1d.mods.spring.stiffness, 0.0f);
			const PxReal dOverDt = PxMax(c1d.mods.spring.damping, 0.0f) * invDt;
			jr.driveK[r] = k;
			jr.driveDOverDt[r] = dOverDt;
			jr.driveVelTarget[r] = c1d.velocityTarget * dt;
			if (c1d.flags & Px1DConstraintFlag::eACCELERATION_SPRING)
				rFlags |= eGEN_ROW_ACCEL_DRIVE;
			if (!(c1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT))
			{
				// Soft limit: unilateral barrier (only pushes when violated, C < 0).
				maxL = PxMin(maxL, 0.0f);
				rFlags |= eGEN_ROW_UNILATERAL;
			}
			else if (!(w.flags & eWORK_DRIVE_LIMITS_ARE_FORCES) && dt > 0.0f)
			{
				minL *= invDt;
				maxL *= invDt;
			}
			lam = 0.0f;
			rho = k + dOverDt;
			if (!(rho > 0.0f))
				rFlags &= ~PxU8(eGEN_ROW_ACTIVE);
		}
		else
		{
			jr.driveK[r] = 0.0f;
			jr.driveDOverDt[r] = 0.0f;
			jr.driveVelTarget[r] = 0.0f;
			if (rFlags & eGEN_ROW_UNILATERAL)
				lam = PxMin(maxL, PxMax(minL, lam));
		}

		jr.minLambda[r] = minL;
		jr.maxLambda[r] = maxL;
		jr.lambda[r] = lam;
		jr.rho[r] = rho;
		jr.rowFlags[r] = rFlags;

		if (!jr.jLinA[r].isFinite() || !jr.jAngA[r].isFinite() ||
			!jr.jLinB[r].isFinite() || !jr.jAngB[r].isFinite() || !PxIsFinite(jr.C[r]))
			return false;
	}
	finalizeGeneralJointCache(jr, w, iter.bodiesCold);
	return true;
}

__device__ __noinline__ bool runGeneralBodyLineSearch(
	const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, PxU32 cBegin, PxU32 cEnd, PxU32 jBegin, PxU32 jEnd,
	PxTransform& pose, PxVec3 dp, PxVec3 dth, PxVec3 gradLin, PxVec3 gradAng,
	PxReal initialEnergy, AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2,
	PxU32 maxSearches = 4u, bool parallelRows = false)
{
	const AvbdGpuBodyPrimal& bp = iter.bodiesPrimal[b];
	const PxMat33 inertiaF(
		PxVec3(bp.i00, bp.i01, bp.i02),
		PxVec3(bp.i01, bp.i11, bp.i12),
		PxVec3(bp.i02, bp.i12, bp.i22));
	const PxQuat qTargetF = bp.rotationTarget;
	PxReal fraction = 1.0f;
	for (PxU32 search = 0u; search < maxSearches; ++search)
	{
		PxTransform cand = pose;
		avbdApplyDelta(cand, dp * fraction, dth * fraction);
		if (cand.isFinite())
		{
			const PxVec3 accDp = cand.p - pose.p;
			const PxVec3 accDth = avbdGenAcceptedRotDisp(pose.q, cand.q);
			const PxReal slope = gradLin.dot(accDp) + gradAng.dot(accDth);
			const PxReal trialEnergy = evalGeneralBodyScalarEnergy(p, iter, b, cBegin, cEnd, jBegin, jEnd,
				bp, inertiaF, qTargetF, pose, cand, poses, invH2, parallelRows);
			if (PxIsFinite(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
			{
				pose = cand;
				if (!parallelRows || (threadIdx.x & 31u) == 0u)
				{
					poses[b].p = cand.p;
					poses[b].q = cand.q;
				}
				return true;
			}
		}
		fraction *= 0.5f;
	}
	return false;
}

// Lean zero-spill primal solver for rigid bodies whose incident joints are all active fast-lock / point-lock joints.
template<bool WithContacts>
__device__ __noinline__ bool solveFastLockPrimalBody(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2)
{
	const AvbdGpuLivePose lp = poses[b];
	if (!lp.isDynamic)
		return true;

	const PxU32 cBegin = WithContacts ? iter.bodyOffsets[b] : 0u;
	const PxU32 cEnd = WithContacts ? iter.bodyOffsets[b + 1u] : 0u;
	const PxU32 jBegin = p.genBodyJointOffsets[b];
	const PxU32 jEnd = p.genBodyJointOffsets[b + 1u];
	const PxU32 sCnt = (iter.softCouplingRows && iter.softCouplingCounts) ? iter.softCouplingCounts[b] : 0u;
	const PxU32 pCnt = softCoupling::particleWrenchCount(iter, b);
	if (cBegin == cEnd && jBegin == jEnd && sCnt == 0u && pCnt == 0u)
		return true;

	const AvbdGpuBodyPrimal& bp = iter.bodiesPrimal[b];
	PxTransform pose(lp.p, lp.q);

	for (PxU32 sub = 0u; sub < 3u; ++sub)
	{
	PxReal h[21];
	PxReal rhs[6];
	PxReal initialEnergy;
	{
		const PxMat33 inertiaF(
			PxVec3(bp.i00, bp.i01, bp.i02),
			PxVec3(bp.i01, bp.i11, bp.i12),
			PxVec3(bp.i02, bp.i12, bp.i22));
		const AvbdRotationPotentialT<PxReal> rotation = avbdRotationInertialPotential<PxReal>(bp.rotationTarget, pose.q, inertiaF);
		const PxReal massInvH2F = bp.massInvH2;
		const PxVec3 dp0 = pose.p - bp.target;
		rhs[0] = -dp0.x * massInvH2F;
		rhs[1] = -dp0.y * massInvH2F;
		rhs[2] = -dp0.z * massInvH2F;
		rhs[3] = -rotation.gradient.x;
		rhs[4] = -rotation.gradient.y;
		rhs[5] = -rotation.gradient.z;
		#pragma unroll
		for (int k = 0; k < 21; ++k)
			h[k] = 0.0f;
		h[symIdx(0, 0)] = massInvH2F;
		h[symIdx(1, 1)] = massInvH2F;
		h[symIdx(2, 2)] = massInvH2F;
		h[symIdx(3, 3)] = rotation.gaussNewton[0][0];
		h[symIdx(3, 4)] = rotation.gaussNewton[0][1];
		h[symIdx(3, 5)] = rotation.gaussNewton[0][2];
		h[symIdx(4, 4)] = rotation.gaussNewton[1][1];
		h[symIdx(4, 5)] = rotation.gaussNewton[1][2];
		h[symIdx(5, 5)] = rotation.gaussNewton[2][2];
		initialEnergy = 0.5f * massInvH2F * dp0.magnitudeSquared() + rotation.energy;
	}

	bool scalarObjective = true;
	const bool anyNonlinearOrBound = (WithContacts && (cBegin != cEnd)) || (sCnt != 0u);

	if (WithContacts && cBegin != cEnd)
	{
		for (PxU32 slot = cBegin; slot != cEnd; ++slot)
		{
			const PxU32 rowIdx = iter.bodyRowIndices[slot];
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[rowIdx];
			const AvbdGpuDual& dual = iter.duals[rowIdx];
			const bool side = (row.bodyB == b);
			const PxU32 other = side ? row.bodyA : row.bodyB;
			const bool zeroNArms = (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u;
			const bool sameArms = (row.flags & eAVBD_GPU_ROW_SAME_ARMS) != 0u;
			const bool hasFriction = (row.friction > 0.0f);
			const PxVec3 t1 = hasFriction ? row.n.cross(row.t0) : PxVec3(0.0f);

			AvbdGpuLivePose otherPose;
			const bool hasOther = (other != PX_MAX_U32);
			if (hasOther)
				otherPose = poses[other];

			PxVec3 normalArm(0.0f);
			PxVec3 myNormalPt = pose.p;
			PxVec3 otherNormalPt;
			if (zeroNArms)
			{
				otherNormalPt = (hasOther && other != 0u) ? otherPose.p : (side ? row.normalArmA : row.normalArmB);
			}
			else
			{
				normalArm = pose.q.rotate(side ? row.normalArmB : row.normalArmA);
				myNormalPt = pose.p + normalArm;
				const PxVec3& otherLocalNArm = side ? row.normalArmA : row.normalArmB;
				otherNormalPt = hasOther ? (otherPose.p + otherPose.q.rotate(otherLocalNArm)) : otherLocalNArm;
			}

			const PxVec3 nDiff = side ? (otherNormalPt - myNormalPt) : (myNormalPt - otherNormalPt);
			PxVec3 tangentArm = normalArm;
			PxVec3 coord(row.n.dot(nDiff) + row.normalBias, 0.0f, 0.0f);
			if (hasFriction)
			{
				scalarObjective = false;
				if (sameArms)
				{
					coord.y = row.t0.dot(nDiff) + row.tangentBias0;
					coord.z = t1.dot(nDiff) + row.tangentBias1;
				}
				else
				{
					tangentArm = pose.q.rotate(side ? row.tangentArmB : row.tangentArmA);
					const PxVec3 myTPt = pose.p + tangentArm;
					const PxVec3& otherLocalTArm = side ? row.tangentArmA : row.tangentArmB;
					const PxVec3 otherTPt = hasOther ? (otherPose.p + otherPose.q.rotate(otherLocalTArm)) : otherLocalTArm;
					const PxVec3 tDiff = side ? (otherTPt - myTPt) : (myTPt - otherTPt);
					coord.y = row.t0.dot(tDiff) + row.tangentBias0;
					coord.z = t1.dot(tDiff) + row.tangentBias1;
				}
			}
			else if (scalarObjective)
			{
				initialEnergy += avbdBoundedRowEnergyFloat(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
			}

			bool stick = false;
			const PxVec3 f = avbdRowForce(row, dual, coord, stick);
			const PxVec3 vn = side ? -row.n : row.n;
			if (!(f.x < 0.0f))
			{
				if (jBegin == jEnd && b < iter.numRigidBodies && (coord.x + vn.dot(bp.target - pose.p) > 0.0f))
					continue;
				if (zeroNArms)
					avbdAccumPrimalRow3(h, rhs, vn, dual.penalty.x, 0.0f);
				else
					avbdAccumPrimalRow6(h, rhs, vn, normalArm, dual.penalty.x, 0.0f);
				continue;
			}
			if (zeroNArms)
				avbdAccumPrimalRow3(h, rhs, vn, dual.penalty.x, f.x);
			else
				avbdAccumPrimalRow6(h, rhs, vn, normalArm, dual.penalty.x, f.x);

			if (hasFriction)
			{
				const PxVec3 vt0 = side ? -row.t0 : row.t0;
				const PxVec3 vt1 = side ? -t1 : t1;
				avbdAccumPrimalRow6(h, rhs, vt0, tangentArm, dual.penalty.y, f.y);
				avbdAccumPrimalRow6(h, rhs, vt1, tangentArm, dual.penalty.z, f.z);
			}
		}
	}

	const bool allPointLock = (p.state->genAllPointLock != 0u);
	for (PxU32 slot = jBegin; slot < jEnd; ++slot)
	{
		const PxU32 jid = p.genBodyJointIds[slot];
		const Work& w = p.work[jid];
		const GeneralJointRows& jr = p.genRows[jid];
		const bool isA = (w.solver[0] == b);
		const PxReal linScale = isA ? w.invMassScale[0] : w.invMassScale[2];
		const PxReal angScale = isA ? w.invMassScale[1] : w.invMassScale[3];
		const PxU32 nbRows = jr.numRows;
		if ((linScale <= 0.0f && angScale <= 0.0f) || nbRows == 0u)
			continue;
		if (linScale != angScale)
			scalarObjective = false;
		const PxReal crossScale = (linScale == angScale) ? linScale : sqrtf(linScale * angScale);

		const bool staticA = (w.flags & eWORK_STATIC_A) != 0u;
		const bool staticB = (w.flags & eWORK_STATIC_B) != 0u;
		const PxVec3 ptLocalA = jr.pointLocalA;
		const PxVec3 ptLocalB = jr.pointLocalB;
		PxQuat qOther(0.0f, 0.0f, 0.0f, 1.0f);
		PxVec3 selfArm(0.0f);
		PxVec3 diff;
		if (isA)
		{
			selfArm = pose.q.rotate(ptLocalA);
			const PxVec3 pA = pose.p + selfArm;
			PxVec3 pB = ptLocalB;
			if (!staticB)
			{
				const AvbdGpuLivePose lpB = poses[w.solver[1]];
				qOther = lpB.q;
				pB = lpB.p + lpB.q.rotate(ptLocalB);
			}
			diff = pA - pB;
		}
		else
		{
			selfArm = pose.q.rotate(ptLocalB);
			const PxVec3 pB = pose.p + selfArm;
			PxVec3 pA = ptLocalA;
			if (!staticA)
			{
				const AvbdGpuLivePose lpA = poses[w.solver[0]];
				qOther = lpA.q;
				pA = lpA.p + lpA.q.rotate(ptLocalA);
			}
			diff = pA - pB;
		}

		const PxReal ptMinM = jr.pointMinMass;
		const PxReal ptMaxM = jr.pointMaxMass;
		const PxReal pen0 = generalHardJointPenaltyCached(allPointLock, jr.rho[0], jr.invMob[0], ptMinM, ptMaxM, invH2);
		const PxReal pen1 = generalHardJointPenaltyCached(allPointLock, jr.rho[1], jr.invMob[1], ptMinM, ptMaxM, invH2);
		const PxReal pen2 = generalHardJointPenaltyCached(allPointLock, jr.rho[2], jr.invMob[2], ptMinM, ptMaxM, invH2);
		const PxReal lam0 = jr.lambda[0];
		const PxReal lam1 = jr.lambda[1];
		const PxReal lam2 = jr.lambda[2];
		const PxReal f0 = lam0 + pen0 * diff.x;
		const PxReal f1 = lam1 + pen1 * diff.y;
		const PxReal f2 = lam2 + pen2 * diff.z;
		if (scalarObjective)
		{
			initialEnergy += linScale * (
				(pen0 > 0.0f ? (0.5f * f0 * f0 / pen0) : (lam0 * diff.x)) +
				(pen1 > 0.0f ? (0.5f * f1 * f1 / pen1) : (lam1 * diff.y)) +
				(pen2 > 0.0f ? (0.5f * f2 * f2 / pen2) : (lam2 * diff.z)));
		}

		const PxReal s = isA ? 1.0f : -1.0f;
		if (linScale > 0.0f)
		{
			const PxReal fl = s * linScale;
			rhs[0] -= f0 * fl;
			rhs[1] -= f1 * fl;
			rhs[2] -= f2 * fl;
			h[symIdx(0, 0)] += pen0 * linScale;
			h[symIdx(1, 1)] += pen1 * linScale;
			h[symIdx(2, 2)] += pen2 * linScale;
		}
		const PxReal rx = selfArm.x, ry = selfArm.y, rz = selfArm.z;
		if (angScale > 0.0f)
		{
			const PxReal fa = s * angScale;
			const PxReal fa0 = f0 * fa, fa1 = f1 * fa, fa2 = f2 * fa;
			rhs[3] -= ry * fa2 - rz * fa1;
			rhs[4] -= rz * fa0 - rx * fa2;
			rhs[5] -= rx * fa1 - ry * fa0;

			const PxReal pa0 = pen0 * angScale;
			const PxReal pa1 = pen1 * angScale;
			const PxReal pa2 = pen2 * angScale;
			h[symIdx(3, 3)] += pa1 * (rz * rz) + pa2 * (ry * ry);
			h[symIdx(3, 4)] -= pa2 * (rx * ry);
			h[symIdx(3, 5)] -= pa1 * (rx * rz);
			h[symIdx(4, 4)] += pa0 * (rz * rz) + pa2 * (rx * rx);
			h[symIdx(4, 5)] -= pa0 * (ry * rz);
			h[symIdx(5, 5)] += pa0 * (ry * ry) + pa1 * (rx * rx);
		}
		if (linScale > 0.0f && crossScale > 0.0f)
		{
			const PxReal pc0 = pen0 * crossScale;
			const PxReal pc1 = pen1 * crossScale;
			const PxReal pc2 = pen2 * crossScale;
			h[symIdx(0, 4)] += pc0 * rz;
			h[symIdx(0, 5)] -= pc0 * ry;
			h[symIdx(1, 3)] -= pc1 * rz;
			h[symIdx(1, 5)] += pc1 * rx;
			h[symIdx(2, 3)] += pc2 * ry;
			h[symIdx(2, 4)] -= pc2 * rx;
		}

		if (nbRows > 3u && angScale > 0.0f)
		{
			const PxQuat qLinSelf = isA ? jr.qLinA : jr.qLinB;
			const PxVec3 dRotSelf = (pose.q.x == qLinSelf.x && pose.q.y == qLinSelf.y && pose.q.z == qLinSelf.z && pose.q.w == qLinSelf.w)
				? PxVec3(0.0f) : avbdQuatDeltaApply(qLinSelf, pose.q);
			PxVec3 dRotOther(0.0f);
			const bool otherStatic = isA ? staticB : staticA;
			if (!otherStatic)
			{
				const PxQuat qLinOther = isA ? jr.qLinB : jr.qLinA;
				if (qOther.x != qLinOther.x || qOther.y != qLinOther.y || qOther.z != qLinOther.z || qOther.w != qLinOther.w)
					dRotOther = avbdQuatDeltaApply(qLinOther, qOther);
			}
			const PxVec3 dRotDiff = dRotSelf - dRotOther;

			if (jr.jointFlags & eGEN_JOINT_FIXED_ANG)
			{
				#pragma unroll
				for (PxU32 k = 0u; k < 3u; ++k)
				{
					const PxU32 r = 3u + k;
					const PxReal C = jr.C[r] + s * dRotDiff[k];
					const PxReal pen = generalHardJointPenaltyCached(false, jr.rho[r], jr.invMob[r], ptMinM, ptMaxM, invH2);
					const PxReal lam = jr.lambda[r];
					const PxReal f = lam + pen * C;
					if (scalarObjective)
						initialEnergy += linScale * (pen > 0.0f ? (0.5f * f * f / pen) : (lam * C));
					rhs[3u + k] -= s * f * angScale;
					h[symIdx(3 + int(k), 3 + int(k))] += pen * angScale;
				}
			}
			else
			{
				for (PxU32 r = 3u; r < nbRows; ++r)
				{
					const PxVec3 ja = isA ? jr.jAngA[r] : jr.jAngB[r];
					const PxReal C = jr.C[r] + ja.dot(dRotDiff);
					const PxReal pen = generalHardJointPenaltyCached(false, jr.rho[r], jr.invMob[r], ptMinM, ptMaxM, invH2);
					const PxReal lam = jr.lambda[r];
					const PxReal f = lam + pen * C;
					if (scalarObjective)
						initialEnergy += linScale * (pen > 0.0f ? (0.5f * f * f / pen) : (lam * C));
					const PxReal fAng = f * angScale;
					const PxReal pAng = pen * angScale;
					rhs[3] -= ja.x * fAng;
					rhs[4] -= ja.y * fAng;
					rhs[5] -= ja.z * fAng;
					const PxReal px = pAng * ja.x;
					const PxReal py = pAng * ja.y;
					const PxReal pz = pAng * ja.z;
					h[symIdx(3, 3)] += px * ja.x;
					h[symIdx(3, 4)] += px * ja.y;
					h[symIdx(3, 5)] += px * ja.z;
					h[symIdx(4, 4)] += py * ja.y;
					h[symIdx(4, 5)] += py * ja.z;
					h[symIdx(5, 5)] += pz * ja.z;
				}
			}
		}
	}

	bool hasSoftFriction = false;
	if (sCnt != 0u)
		hasSoftFriction = softCoupling::gatherOnRigid<true>(iter, b, pose, h, rhs, scalarObjective, initialEnergy);
	if (pCnt != 0u)
		softCoupling::gatherParticleOnRigid<true>(iter, b, pose, h, rhs, scalarObjective, initialEnergy);

	const PxVec3 gradLin(-rhs[0], -rhs[1], -rhs[2]);
	const PxVec3 gradAng(-rhs[3], -rhs[4], -rhs[5]);
	PxReal x[6];
	if (!avbdGeneralLdlt6Float(h, rhs, bp.lockFlags, x))
		return false;

	PxVec3 dp(x[0], x[1], x[2]);
	PxVec3 dth(x[3], x[4], x[5]);
	const PxReal angMag = dth.magnitude();
	if (angMag > AVBD_GEN_MAX_ROT_STEP)
	{
		const PxReal sc = AVBD_GEN_MAX_ROT_STEP / angMag;
		dp *= sc;
		dth *= sc;
	}

	const PxReal lsTol2 = 1.0e-14f * iter.lengthScale * iter.lengthScale;
	const bool fastQuadraticAccept = !anyNonlinearOrBound && angMag <= 0.04f &&
		dp.magnitudeSquared() <= (4.0e-4f * iter.lengthScale * iter.lengthScale);
	if (scalarObjective && !fastQuadraticAccept)
	{
		const PxTransform prevPose = pose;
		const bool accepted = runGeneralBodyLineSearch(p, iter, b, cBegin, cEnd, jBegin, jEnd,
			pose, dp, dth, gradLin, gradAng, initialEnergy, poses, invH2, hasSoftFriction ? 6u : 4u);
		if (!hasSoftFriction || !accepted)
			return true;
		const PxReal accDisp2 = (pose.p - prevPose.p).magnitudeSquared();
		const PxReal accAng = avbdGenAcceptedRotDisp(prevPose.q, pose.q).magnitude();
		if (accDisp2 <= lsTol2 && accAng <= 1.0e-7f)
			return true;
		continue;
	}

	avbdApplyDelta(pose, dp, dth);
	if (!pose.isFinite())
		return false;
	poses[b].p = pose.p;
	poses[b].q = pose.q;
	return true;
	}
	return true;
}

template<bool WithFeatherstone = true, bool WithContacts = true>
__device__ __noinline__ bool solveGeneralPrimalBody(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2, bool parallelRows = false)
{
	const AvbdGpuLivePose lp = poses[b];
	if (!lp.isDynamic)
		return true;

	const bool hasRows = WithContacts && (iter.counters->numRows != 0u);
	const PxU32 cBegin = hasRows ? iter.bodyOffsets[b] : 0u;
	const PxU32 cEnd = hasRows ? iter.bodyOffsets[b + 1u] : 0u;
	const PxU32 jBegin = p.genBodyJointOffsets[b];
	const PxU32 jEnd = p.genBodyJointOffsets[b + 1u];
	const PxU32 sCnt = (iter.softCouplingRows && iter.softCouplingCounts) ? iter.softCouplingCounts[b] : 0u;
	const PxU32 pCnt = softCoupling::particleWrenchCount(iter, b);
	if (cBegin == cEnd && jBegin == jEnd && sCnt == 0u && pCnt == 0u)
		return true;

	const AvbdGpuBodyPrimal& bp = iter.bodiesPrimal[b];
	PxTransform pose(lp.p, lp.q);

	for (PxU32 sub = 0u; sub < 3u; ++sub)
	{
	PxReal h[21];
	PxReal rhs[6];
	PxReal initialEnergy = 0.0f;
	if (WithFeatherstone && iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
		(b - iter.numRigidBodies) < iter.totalArtiLinks &&
		iter.artiProxies[b - iter.numRigidBodies].hasEffMass != 0u)
	{
		const AvbdGpuArtiProxy& proxy = iter.artiProxies[b - iter.numRigidBodies];
		const PxVec3 dpF = pose.p - bp.target;
		const PxVec3 dthF = avbdGpuQuatLogWorld(bp.rotationTarget, pose.q);
		const PxReal x[6] = { dpF.x, dpF.y, dpF.z, dthF.x, dthF.y, dthF.z };
		#pragma unroll
		for (int rr = 0; rr < 6; ++rr)
		{
			PxReal rowSum = 0.0f;
			#pragma unroll
			for (int cc = 0; cc < 6; ++cc)
			{
				const PxReal mrc = proxy.effMassInvH2(PxU32(rr), PxU32(cc));
				rowSum += mrc * x[cc];
				if (cc >= rr)
					h[symIdx(rr, cc)] = mrc;
			}
			const PxReal gr = proxy.forceBias[rr] + rowSum;
			rhs[rr] = -gr;
			initialEnergy += 0.5f * x[rr] * rowSum + x[rr] * proxy.forceBias[rr];
		}
	}
	else
	{
		const PxMat33 inertiaF(
			PxVec3(bp.i00, bp.i01, bp.i02),
			PxVec3(bp.i01, bp.i11, bp.i12),
			PxVec3(bp.i02, bp.i12, bp.i22));
		const AvbdRotationPotentialT<PxReal> rotation = avbdRotationInertialPotential<PxReal>(bp.rotationTarget, pose.q, inertiaF);
		const PxReal massInvH2F = bp.massInvH2;
		const PxVec3 dp0 = pose.p - bp.target;
		rhs[0] = -dp0.x * massInvH2F;
		rhs[1] = -dp0.y * massInvH2F;
		rhs[2] = -dp0.z * massInvH2F;
		rhs[3] = -rotation.gradient.x;
		rhs[4] = -rotation.gradient.y;
		rhs[5] = -rotation.gradient.z;
		#pragma unroll
		for (int k = 0; k < 21; ++k)
			h[k] = 0.0f;
		h[symIdx(0, 0)] = massInvH2F;
		h[symIdx(1, 1)] = massInvH2F;
		h[symIdx(2, 2)] = massInvH2F;
		h[symIdx(3, 3)] = rotation.gaussNewton[0][0];
		h[symIdx(3, 4)] = rotation.gaussNewton[0][1];
		h[symIdx(3, 5)] = rotation.gaussNewton[0][2];
		h[symIdx(4, 4)] = rotation.gaussNewton[1][1];
		h[symIdx(4, 5)] = rotation.gaussNewton[1][2];
		h[symIdx(5, 5)] = rotation.gaussNewton[2][2];
		initialEnergy = 0.5f * massInvH2F * dp0.magnitudeSquared() + rotation.energy;
	}

	bool scalarObjective = true;
	bool anyNonlinearOrBound = (WithContacts && (cBegin != cEnd)) || (sCnt != 0u);

	// 1) Incident contact rows (single-pose-load, single-arm-rotate, unrolled 3/6-DOF accumulator).
	if (WithContacts && cBegin != cEnd)
	{
		for (PxU32 slot = cBegin; slot != cEnd; ++slot)
		{
			const PxU32 rowIdx = iter.bodyRowIndices[slot];
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[rowIdx];
			if (WithFeatherstone && (row.flags & eAVBD_GPU_ROW_FS_SELF))
				continue;
			const AvbdGpuDual& dual = iter.duals[rowIdx];
			const bool side = (row.bodyB == b);
			const PxU32 other = side ? row.bodyA : row.bodyB;
			const bool zeroNArms = (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u;
			const bool sameArms = (row.flags & eAVBD_GPU_ROW_SAME_ARMS) != 0u;
			const bool hasFriction = (row.friction > 0.0f);
			const PxVec3 t1 = hasFriction ? row.n.cross(row.t0) : PxVec3(0.0f);

			AvbdGpuLivePose otherPose;
			const bool hasOther = (other != PX_MAX_U32);
			if (hasOther)
				otherPose = poses[other];

			PxVec3 normalArm(0.0f);
			PxVec3 myNormalPt = pose.p;
			PxVec3 otherNormalPt;
			if (zeroNArms)
			{
				otherNormalPt = (hasOther && other != 0u) ? otherPose.p : (side ? row.normalArmA : row.normalArmB);
			}
			else
			{
				normalArm = pose.q.rotate(side ? row.normalArmB : row.normalArmA);
				myNormalPt = pose.p + normalArm;
				const PxVec3& otherLocalNArm = side ? row.normalArmA : row.normalArmB;
				otherNormalPt = hasOther ? (otherPose.p + otherPose.q.rotate(otherLocalNArm)) : otherLocalNArm;
			}

			const PxVec3 nDiff = side ? (otherNormalPt - myNormalPt) : (myNormalPt - otherNormalPt);
			PxVec3 tangentArm = normalArm;
			PxVec3 coord(row.n.dot(nDiff) + row.normalBias, 0.0f, 0.0f);
			if (hasFriction)
			{
				scalarObjective = false;
				if (sameArms)
				{
					coord.y = row.t0.dot(nDiff) + row.tangentBias0;
					coord.z = t1.dot(nDiff) + row.tangentBias1;
				}
				else
				{
					tangentArm = pose.q.rotate(side ? row.tangentArmB : row.tangentArmA);
					const PxVec3 myTPt = pose.p + tangentArm;
					const PxVec3& otherLocalTArm = side ? row.tangentArmA : row.tangentArmB;
					const PxVec3 otherTPt = hasOther ? (otherPose.p + otherPose.q.rotate(otherLocalTArm)) : otherLocalTArm;
					const PxVec3 tDiff = side ? (otherTPt - myTPt) : (myTPt - otherTPt);
					coord.y = row.t0.dot(tDiff) + row.tangentBias0;
					coord.z = t1.dot(tDiff) + row.tangentBias1;
				}
			}
			else if (scalarObjective)
			{
				initialEnergy += avbdBoundedRowEnergyFloat(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
			}

			bool stick = false;
			const PxVec3 f = avbdRowForce(row, dual, coord, stick);
			const PxVec3 vn = side ? -row.n : row.n;
			if (!(f.x < 0.0f))
			{
				if (jBegin == jEnd && b < iter.numRigidBodies && (coord.x + vn.dot(bp.target - pose.p) > 0.0f))
					continue;
				if (zeroNArms)
					avbdAccumPrimalRow3(h, rhs, vn, dual.penalty.x, 0.0f);
				else
					avbdAccumPrimalRow6(h, rhs, vn, normalArm, dual.penalty.x, 0.0f);
				continue;
			}
			if (zeroNArms)
				avbdAccumPrimalRow3(h, rhs, vn, dual.penalty.x, f.x);
			else
				avbdAccumPrimalRow6(h, rhs, vn, normalArm, dual.penalty.x, f.x);

			if (hasFriction)
			{
				const PxVec3 vt0 = side ? -row.t0 : row.t0;
				const PxVec3 vt1 = side ? -t1 : t1;
				avbdAccumPrimalRow6(h, rhs, vt0, tangentArm, dual.penalty.y, f.y);
				avbdAccumPrimalRow6(h, rhs, vt1, tangentArm, dual.penalty.z, f.z);
			}
		}
	}

	// 2) Incident general D6 & CPU-prepped joint rows (locked, limits, drives, point-lock).
	const bool allPointLock = (p.state->genAllPointLock != 0u);
	for (PxU32 slot = jBegin; slot < jEnd; ++slot)
	{
		const PxU32 jid = p.genBodyJointIds[slot];
		const Work& w = p.work[jid];
		const GeneralJointRows& jr = p.genRows[jid];
		const bool isA = (w.solver[0] == b);
		const PxReal linScale = isA ? w.invMassScale[0] : w.invMassScale[2];
		const PxReal angScale = isA ? w.invMassScale[1] : w.invMassScale[3];
		const PxU32 nbRows = jr.numRows;
		if ((linScale <= 0.0f && angScale <= 0.0f) || nbRows == 0u)
			continue;
		if (linScale != angScale)
			scalarObjective = false;
		const PxReal crossScale = (linScale == angScale) ? linScale : sqrtf(linScale * angScale);

		// Fast analytical path for pure point-lock (3), universal-twist (4), revolute (5), and fixed (6) D6 joints:
		// skips jLinA/B, jAngA/B[0..2], pLinA/B, min/maxLambda, and rowFlags loads and collapses rows 0..2 into 24 FLOPs.
		const PxU32 jFlags = jr.jointFlags;
		if (jFlags & eGEN_JOINT_FAST_LOCK_ACTIVE)
		{
			const bool staticA = (w.flags & eWORK_STATIC_A) != 0u;
			const bool staticB = (w.flags & eWORK_STATIC_B) != 0u;
			const PxVec3 ptLocalA = jr.pointLocalA;
			const PxVec3 ptLocalB = jr.pointLocalB;
			PxQuat qOther(0.0f, 0.0f, 0.0f, 1.0f);
			PxVec3 selfArm(0.0f);
			PxVec3 diff;
			if (isA)
			{
				selfArm = pose.q.rotate(ptLocalA);
				const PxVec3 pA = pose.p + selfArm;
				PxVec3 pB = ptLocalB;
				if (!staticB)
				{
					const AvbdGpuLivePose lpB = poses[w.solver[1]];
					qOther = lpB.q;
					pB = lpB.p + lpB.q.rotate(ptLocalB);
				}
				diff = pA - pB;
			}
			else
			{
				selfArm = pose.q.rotate(ptLocalB);
				const PxVec3 pB = pose.p + selfArm;
				PxVec3 pA = ptLocalA;
				if (!staticA)
				{
					const AvbdGpuLivePose lpA = poses[w.solver[0]];
					qOther = lpA.q;
					pA = lpA.p + lpA.q.rotate(ptLocalA);
				}
				diff = pA - pB;
			}

			const PxReal pen0 = generalHardJointPenaltyCached(allPointLock, jr.rho[0], jr.invMob[0], jr.pointMinMass, jr.pointMaxMass, invH2);
			const PxReal pen1 = generalHardJointPenaltyCached(allPointLock, jr.rho[1], jr.invMob[1], jr.pointMinMass, jr.pointMaxMass, invH2);
			const PxReal pen2 = generalHardJointPenaltyCached(allPointLock, jr.rho[2], jr.invMob[2], jr.pointMinMass, jr.pointMaxMass, invH2);
			const PxReal lam0 = jr.lambda[0];
			const PxReal lam1 = jr.lambda[1];
			const PxReal lam2 = jr.lambda[2];
			const PxReal f0 = lam0 + pen0 * diff.x;
			const PxReal f1 = lam1 + pen1 * diff.y;
			const PxReal f2 = lam2 + pen2 * diff.z;
			if (scalarObjective)
			{
				initialEnergy += linScale * (
					(pen0 > 0.0f ? (0.5f * f0 * f0 / pen0) : (lam0 * diff.x)) +
					(pen1 > 0.0f ? (0.5f * f1 * f1 / pen1) : (lam1 * diff.y)) +
					(pen2 > 0.0f ? (0.5f * f2 * f2 / pen2) : (lam2 * diff.z)));
			}

			const PxReal s = isA ? 1.0f : -1.0f;
			if (linScale > 0.0f)
			{
				const PxReal fl = s * linScale;
				rhs[0] -= f0 * fl;
				rhs[1] -= f1 * fl;
				rhs[2] -= f2 * fl;
				h[symIdx(0, 0)] += pen0 * linScale;
				h[symIdx(1, 1)] += pen1 * linScale;
				h[symIdx(2, 2)] += pen2 * linScale;
			}
			const PxReal rx = selfArm.x, ry = selfArm.y, rz = selfArm.z;
			if (angScale > 0.0f)
			{
				const PxReal fa = s * angScale;
				const PxReal fa0 = f0 * fa, fa1 = f1 * fa, fa2 = f2 * fa;
				rhs[3] -= ry * fa2 - rz * fa1;
				rhs[4] -= rz * fa0 - rx * fa2;
				rhs[5] -= rx * fa1 - ry * fa0;

				const PxReal pa0 = pen0 * angScale;
				const PxReal pa1 = pen1 * angScale;
				const PxReal pa2 = pen2 * angScale;
				h[symIdx(3, 3)] += pa1 * (rz * rz) + pa2 * (ry * ry);
				h[symIdx(3, 4)] -= pa2 * (rx * ry);
				h[symIdx(3, 5)] -= pa1 * (rx * rz);
				h[symIdx(4, 4)] += pa0 * (rz * rz) + pa2 * (rx * rx);
				h[symIdx(4, 5)] -= pa0 * (ry * rz);
				h[symIdx(5, 5)] += pa0 * (ry * ry) + pa1 * (rx * rx);

				if (WithFeatherstone && iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u)
				{
					const PxReal rSq = selfArm.magnitudeSquared();
					if (rSq > 1.0e-12f)
					{
						PxReal gStiffSum = 0.0f;
						const PxReal g0 = -s * f0 * rx; if (g0 > 0.0f) gStiffSum += g0;
						const PxReal g1 = -s * f1 * ry; if (g1 > 0.0f) gStiffSum += g1;
						const PxReal g2 = -s * f2 * rz; if (g2 > 0.0f) gStiffSum += g2;
						if (gStiffSum > 0.0f)
						{
							const PxReal gs = gStiffSum * angScale;
							const PxReal invRSq = 1.0f / rSq;
							const PxReal u[3] = { rx, ry, rz };
							#pragma unroll
							for (int a = 0; a < 3; ++a)
							{
								#pragma unroll
								for (int k = a; k < 3; ++k)
									h[symIdx(3 + a, 3 + k)] += gs * ((a == k ? 1.0f : 0.0f) - u[a] * u[k] * invRSq);
							}
						}
					}
				}
			}
			if (linScale > 0.0f && crossScale > 0.0f)
			{
				const PxReal pc0 = pen0 * crossScale;
				const PxReal pc1 = pen1 * crossScale;
				const PxReal pc2 = pen2 * crossScale;
				h[symIdx(0, 4)] += pc0 * rz;
				h[symIdx(0, 5)] -= pc0 * ry;
				h[symIdx(1, 3)] -= pc1 * rz;
				h[symIdx(1, 5)] += pc1 * rx;
				h[symIdx(2, 3)] += pc2 * ry;
				h[symIdx(2, 4)] -= pc2 * rx;
			}

			if (nbRows > 3u && angScale > 0.0f)
			{
				const PxQuat qLinSelf = isA ? jr.qLinA : jr.qLinB;
				const PxVec3 dRotSelf = (pose.q.x == qLinSelf.x && pose.q.y == qLinSelf.y && pose.q.z == qLinSelf.z && pose.q.w == qLinSelf.w)
					? PxVec3(0.0f) : avbdQuatDeltaApply(qLinSelf, pose.q);
				PxVec3 dRotOther(0.0f);
				const bool otherStatic = isA ? staticB : staticA;
				if (!otherStatic)
				{
					const PxQuat qLinOther = isA ? jr.qLinB : jr.qLinA;
					if (qOther.x != qLinOther.x || qOther.y != qLinOther.y || qOther.z != qLinOther.z || qOther.w != qLinOther.w)
						dRotOther = avbdQuatDeltaApply(qLinOther, qOther);
				}
				const PxVec3 dRotDiff = dRotSelf - dRotOther;

				if (jFlags & eGEN_JOINT_FIXED_ANG)
				{
					#pragma unroll
					for (PxU32 k = 0u; k < 3u; ++k)
					{
						const PxU32 r = 3u + k;
						const PxReal C = jr.C[r] + s * dRotDiff[k];
						const PxReal pen = generalHardJointPenaltyCached(false, jr.rho[r], jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2);
						const PxReal lam = jr.lambda[r];
						const PxReal f = lam + pen * C;
						if (scalarObjective)
							initialEnergy += linScale * (pen > 0.0f ? (0.5f * f * f / pen) : (lam * C));
						rhs[3u + k] -= s * f * angScale;
						h[symIdx(3 + int(k), 3 + int(k))] += pen * angScale;
					}
				}
				else
				{
					for (PxU32 r = 3u; r < nbRows; ++r)
					{
						const PxVec3 ja = isA ? jr.jAngA[r] : jr.jAngB[r];
						const PxReal C = jr.C[r] + ja.dot(dRotDiff);
						const PxReal pen = generalHardJointPenaltyCached(false, jr.rho[r], jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2);
						const PxReal lam = jr.lambda[r];
						const PxReal f = lam + pen * C;
						if (scalarObjective)
							initialEnergy += linScale * (pen > 0.0f ? (0.5f * f * f / pen) : (lam * C));
						const PxReal fAng = f * angScale;
						const PxReal pAng = pen * angScale;
						rhs[3] -= ja.x * fAng;
						rhs[4] -= ja.y * fAng;
						rhs[5] -= ja.z * fAng;
						const PxReal px = pAng * ja.x;
						const PxReal py = pAng * ja.y;
						const PxReal pz = pAng * ja.z;
						h[symIdx(3, 3)] += px * ja.x;
						h[symIdx(3, 4)] += px * ja.y;
						h[symIdx(3, 5)] += px * ja.z;
						h[symIdx(4, 4)] += py * ja.y;
						h[symIdx(4, 5)] += py * ja.z;
						h[symIdx(5, 5)] += pz * ja.z;
					}
				}
			}
			continue;
		}

		JointEvalSlim jc;
		PxVec3 selfArm(0.0f);
		buildJointEvalSlim(jr, w, poses, b, &pose, jc, WithFeatherstone ? &selfArm : NULL);

		for (PxU32 r = 0u; r < nbRows; ++r)
		{
			const PxU8 rFlags = jr.rowFlags[r];
			if (!(rFlags & eGEN_ROW_ACTIVE))
				continue;

			const PxVec3 jLin = isA ? jr.jLinA[r] : jr.jLinB[r];
			const PxVec3 jAng = isA ? jr.jAngA[r] : jr.jAngB[r];
			PxReal C = evalGeneralRowCSlim(jr, w, r, jc);
			if (rFlags & eGEN_ROW_DRIVE)
				C = evalGeneralDriveRowCSlim(jr, w, r, C, poses, iter.bodiesCold, b, &pose);

			PxReal f = 0.0f;
			PxReal pen = 0.0f;
			if (rFlags & eGEN_ROW_DRIVE)
			{
				const PxReal drivePen = generalDrivePenaltyCached(jr, r);
				if (!(drivePen > 0.0f))
					continue;
				const PxReal raw = drivePen * C;
				const PxReal minL = jr.minLambda[r];
				const PxReal maxL = jr.maxLambda[r];
				if (raw < minL || raw > maxL)
					anyNonlinearOrBound = true;
				f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
				pen = (raw >= minL && raw <= maxL) ? drivePen : 0.0f;
				if (scalarObjective)
					initialEnergy += linScale * avbdBoundedRowEnergyFloat(C, drivePen, 0.0f, minL, maxL);
			}
			else
			{
				const bool useFixedPointPen = ((rFlags & eGEN_ROW_POINT_LOCK) != 0u) && allPointLock;
				const PxReal hardPen = generalHardJointPenaltyCached(useFixedPointPen, jr.rho[r],
					jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2);
				const PxReal raw = jr.lambda[r] + hardPen * C;
				const PxReal minL = jr.minLambda[r];
				const PxReal maxL = jr.maxLambda[r];
				if (scalarObjective)
					initialEnergy += linScale * avbdBoundedRowEnergyFloat(C, hardPen, jr.lambda[r], minL, maxL);
				if ((rFlags & eGEN_ROW_UNILATERAL) || raw < minL || raw > maxL)
					anyNonlinearOrBound = true;
				f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
				if ((rFlags & eGEN_ROW_UNILATERAL) && !(raw < maxL))
					continue;
				pen = (raw >= minL && raw <= maxL) ? hardPen : 0.0f;
			}

			const PxReal jl[3] = { jLin.x, jLin.y, jLin.z };
			const PxReal ja[3] = { jAng.x, jAng.y, jAng.z };
			const bool hasLin = (linScale > 0.0f) && (jl[0] != 0.0f || jl[1] != 0.0f || jl[2] != 0.0f);

			if (hasLin)
			{
				const PxReal fLin = f * linScale;
				const PxReal pLin = pen * linScale;
				#pragma unroll
				for (int a = 0; a < 3; ++a)
				{
					rhs[a] -= jl[a] * fLin;
					const PxReal pJa = pLin * jl[a];
					#pragma unroll
					for (int k = a; k < 3; ++k)
						h[symIdx(a, k)] += pJa * jl[k];
				}
			}
			if (angScale > 0.0f)
			{
				const PxReal fAng = f * angScale;
				const PxReal pAng = pen * angScale;
				#pragma unroll
				for (int a = 0; a < 3; ++a)
				{
					rhs[3 + a] -= ja[a] * fAng;
					const PxReal pJa = pAng * ja[a];
					#pragma unroll
					for (int k = a; k < 3; ++k)
						h[symIdx(3 + a, 3 + k)] += pJa * ja[k];
				}
				if (WithFeatherstone && iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u && (rFlags & eGEN_ROW_POINT_LOCK))
				{
					// Exact additive PSD tension geometric stiffness for nonlinear point-lock anchors.
					const PxVec3 rWorld = selfArm;
					const PxReal rSq = rWorld.magnitudeSquared();
					const PxReal gStiff = -(isA ? 1.0f : -1.0f) * f * jr.jLinA[r].dot(rWorld);
					if (gStiff > 0.0f && rSq > 1.0e-12f)
					{
						const PxReal gs = gStiff * angScale;
						const PxReal invRSq = 1.0f / rSq;
						const PxReal u[3] = { rWorld.x, rWorld.y, rWorld.z };
						#pragma unroll
						for (int a = 0; a < 3; ++a)
						{
							#pragma unroll
							for (int k = a; k < 3; ++k)
								h[symIdx(3 + a, 3 + k)] += gs * ((a == k ? 1.0f : 0.0f) - u[a] * u[k] * invRSq);
						}
					}
				}
			}
			if (hasLin && crossScale > 0.0f && pen > 0.0f)
			{
				const PxReal pCross = pen * crossScale;
				#pragma unroll
				for (int a = 0; a < 3; ++a)
				{
					const PxReal pJa = pCross * jl[a];
					#pragma unroll
					for (int k = 0; k < 3; ++k)
						h[symIdx(a, 3 + k)] += pJa * ja[k];
				}
			}
		}
	}

	bool hasSoftFriction = false;
	if (sCnt != 0u)
		hasSoftFriction = softCoupling::gatherOnRigid<true>(iter, b, pose, h, rhs, scalarObjective, initialEnergy, parallelRows);
	if (pCnt != 0u)
		softCoupling::gatherParticleOnRigid<true>(iter, b, pose, h, rhs, scalarObjective, initialEnergy);

	const PxVec3 gradLin(-rhs[0], -rhs[1], -rhs[2]);
	const PxVec3 gradAng(-rhs[3], -rhs[4], -rhs[5]);
	PxReal x[6];
	if (!avbdGeneralLdlt6Float(h, rhs, bp.lockFlags, x))
		return false;

	PxVec3 dp(x[0], x[1], x[2]);
	PxVec3 dth(x[3], x[4], x[5]);
	const PxReal angMag = dth.magnitude();
	if (angMag > AVBD_GEN_MAX_ROT_STEP)
	{
		const PxReal sc = AVBD_GEN_MAX_ROT_STEP / angMag;
		dp *= sc;
		dth *= sc;
	}

	const PxReal lsTol2 = 1.0e-14f * iter.lengthScale * iter.lengthScale;
	const bool fastQuadraticAccept = !anyNonlinearOrBound && angMag <= 0.04f &&
		dp.magnitudeSquared() <= (4.0e-4f * iter.lengthScale * iter.lengthScale);
	if (scalarObjective && !fastQuadraticAccept)
	{
		const PxTransform prevPose = pose;
		const bool accepted = runGeneralBodyLineSearch(p, iter, b, cBegin, cEnd, jBegin, jEnd,
			pose, dp, dth, gradLin, gradAng, initialEnergy, poses, invH2, hasSoftFriction ? 6u : 4u, parallelRows);
		if (!hasSoftFriction || !accepted)
			return true;
		const PxReal accDisp2 = (pose.p - prevPose.p).magnitudeSquared();
		const PxReal accAng = avbdGenAcceptedRotDisp(prevPose.q, pose.q).magnitude();
		if (accDisp2 <= lsTol2 && accAng <= 1.0e-7f)
			return true;
		continue;
	}

	avbdApplyDelta(pose, dp, dth);
	if (!pose.isFinite())
		return false;
	if (!parallelRows || (threadIdx.x & 31u) == 0u)
	{
		poses[b].p = pose.p;
		poses[b].q = pose.q;
	}
	return true;
	}
	return true;
}

// Fused per-iteration refresh + AL dual update for active fast-lock & pure point-lock joints.
// Returns: 0 = numerical fault, 1 = updated, 2 = fallback to full refreshGeneralJoint + updateGeneralJointDual.
template<bool WithFeatherstone = false>
__device__ __noinline__ PxU8 refreshAndUpdateFastLockDual(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 jid, PxReal invH2, bool* violatedOut = NULL, PxReal violTol = 0.0f)
{
	if (violatedOut)
		*violatedOut = false;
	const Work& w = p.work[jid];
	GeneralJointRows& jr = p.genRows[jid];
	if ((w.flags & eWORK_DISABLED) || jr.numRows == 0u)
		return 1u;

	const PxU32 bA = w.solver[0];
	const PxU32 bB = w.solver[1];
	const bool staticA = (w.flags & eWORK_STATIC_A) != 0u;
	const bool staticB = (w.flags & eWORK_STATIC_B) != 0u;

	PxTransform poseA(PxIdentity);
	PxTransform poseB(PxIdentity);
	if (!staticA)
	{
		const AvbdGpuLivePose lpA = iter.livePoses[bA];
		poseA = PxTransform(lpA.p, lpA.q);
	}
	if (!staticB)
	{
		const AvbdGpuLivePose lpB = iter.livePoses[bB];
		poseB = PxTransform(lpB.p, lpB.q);
	}
	if (!poseA.isValid() || !poseB.isValid())
		return 0u;

	const PxVec3 ptLocalA = jr.pointLocalA;
	const PxVec3 ptLocalB = jr.pointLocalB;
	const PxVec3 pA = staticA ? ptLocalA : (poseA.p + poseA.q.rotate(ptLocalA));
	const PxVec3 pB = staticB ? ptLocalB : (poseB.p + poseB.q.rotate(ptLocalB));
	const PxVec3 diff = pA - pB;
	if (!diff.isFinite())
		return 0u;

	PxReal angC[3];
	PxU32 nbRows = 3u;
	if (w.flags & eWORK_FAST_LOCK)
	{
		const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
		const bool isFixed = (j.locked == 63u);
		const bool isTwistLock = (j.locked == 15u);
		const PxQuat qWA = staticA ? j.c2b[0].q : (poseA.q * j.c2b[0].q);
		const PxQuat qWB = staticB ? j.c2b[1].q : (poseB.q * j.c2b[1].q);
		if (isFixed)
		{
			nbRows = 6u;
			const PxVec3 angErr = avbdGpuQuatLogWorld(qWB, qWA);
			if (!angErr.isFinite())
				return 0u;
			angC[0] = angErr.x;
			angC[1] = angErr.y;
			angC[2] = angErr.z;
			jr.C[3] = angErr.x;
			jr.C[4] = angErr.y;
			jr.C[5] = angErr.z;
		}
		else if (isTwistLock)
		{
			nbRows = 4u;
			PxQuat qWBN = qWB;
			if (!(w.flags & eWORK_EXTENDED_LIMITS) && qWA.dot(qWBN) < 0.0f)
				qWBN = -qWBN;
			const PxQuat qB2qA = qWA.getConjugate() * qWBN;
			PxVec3 jRow[3];
			computeJacobianAxes(jRow, qWA, qWBN);
			if (!PxIsFinite(qB2qA.x) || !jRow[0].isFinite())
				return 0u;
			const PxVec3 jAngA3 = staticA ? PxVec3(0.0f) : jRow[0];
			const PxVec3 jAngB3 = staticB ? PxVec3(0.0f) : -jRow[0];
			jr.jAngA[3] = jAngA3;
			jr.jAngB[3] = jAngB3;
			angC[0] = -qB2qA.x;
			jr.C[3] = angC[0];
			jr.invMob[3] = computeJointRowInvMob(PxVec3(0.0f), jAngA3, PxVec3(0.0f), jAngB3,
				iter.bodiesCold[bA], iter.bodiesCold[bB], w);
		}
		else
		{
			const PxU32 freeIdx = (j.locked == 55u) ? 0u : ((j.locked == 47u) ? 1u : 2u);
			const PxVec3 freeA = (freeIdx == 0u) ? qWA.getBasisVector0() : ((freeIdx == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
			const PxVec3 freeB = (freeIdx == 0u) ? qWB.getBasisVector0() : ((freeIdx == 1u) ? qWB.getBasisVector1() : qWB.getBasisVector2());
			if (!(freeA.dot(freeB) > 0.25f))
				return 2u;
			nbRows = 5u;
			const PxU32 lock0 = (freeIdx + 1u) % 3u;
			const PxU32 lock1 = (freeIdx + 2u) % 3u;
			const PxVec3 a0 = (lock0 == 0u) ? qWA.getBasisVector0() : ((lock0 == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
			const PxVec3 a1 = (lock1 == 0u) ? qWA.getBasisVector0() : ((lock1 == 1u) ? qWA.getBasisVector1() : qWA.getBasisVector2());
			const PxVec3 crossAB = freeA.cross(freeB);
			const PxReal sinTh = crossAB.magnitude();
			const PxVec3 errVec = (sinTh > 1.0e-6f) ? (crossAB * (asinf(PxMin(sinTh, 1.0f)) / sinTh)) : crossAB;
			angC[0] = -a0.dot(errVec);
			angC[1] = -a1.dot(errVec);
			if (!PxIsFinite(angC[0]) || !PxIsFinite(angC[1]))
				return 0u;
			jr.jAngA[3] = staticA ? PxVec3(0.0f) : a0;
			jr.jAngB[3] = staticB ? PxVec3(0.0f) : -a0;
			jr.jAngA[4] = staticA ? PxVec3(0.0f) : a1;
			jr.jAngB[4] = staticB ? PxVec3(0.0f) : -a1;
			jr.C[3] = angC[0];
			jr.C[4] = angC[1];
		}
		jr.qLinA = poseA.q;
		jr.qLinB = poseB.q;
	}

	const bool allPointLock = (p.state->genAllPointLock != 0u);
	const PxReal ptMinM = jr.pointMinMass;
	const PxReal ptMaxM = jr.pointMaxMass;
	const PxReal retention = allPointLock ? AVBD_POINT_LOCK_DUAL_DECAY : 1.0f;
	PxReal linMob = 0.0f;
	if (WithFeatherstone && iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u)
	{
		const AvbdGpuBodyCold& bcA = iter.bodiesCold[bA];
		const AvbdGpuBodyCold& bcB = iter.bodiesCold[bB];
		linMob = (bcA.isDynamic ? (bcA.invMass * w.invMassScale[0]) : 0.0f) +
			(bcB.isDynamic ? (bcB.invMass * w.invMassScale[2]) : 0.0f);
	}

	bool anyViol = false;
	#pragma unroll
	for (PxU32 r = 0u; r < 3u; ++r)
	{
		const PxReal C = diff[r];
		if (violatedOut && !anyViol && PxAbs(C) > violTol)
			anyViol = true;
		const PxReal rhoOld = jr.rho[r];
		PxReal dualStep = rhoOld;
		(void)generalHardJointPenaltyCached(allPointLock, rhoOld, jr.invMob[r], ptMinM, ptMaxM, invH2, &dualStep);
		if (WithFeatherstone && linMob > 1.0e-12f && invH2 > 0.0f)
			dualStep = dualStep / (1.0f + (dualStep / invH2) * linMob);
		const PxReal next = PxMin(PX_MAX_F32, PxMax(-PX_MAX_F32, jr.lambda[r] * retention + dualStep * C));
		jr.lambda[r] = next;
		const PxReal linBeta = (iter.beta > 0.0f) ? iter.beta : AVBD_JOINT_BETA;
		const PxReal penScale = (iter.penaltyScale > 0.0f) ? iter.penaltyScale : 1.0f;
		const bool dimPen = (iter.configFlags & (1u << 7)) != 0u;
		PxReal rhoNew = rhoOld;
		if (!allPointLock && next > -PX_MAX_F32 && next < PX_MAX_F32)
		{
			const PxReal rowRhoMax = dimPen
				? (penScale * PxClamp(PxMax(AVBD_JOINT_RHO_MAX, 3.0e4f * dualStep), AVBD_JOINT_RHO_MAX, 1.0e12f))
				: (penScale * AVBD_JOINT_RHO_MAX);
			rhoNew = PxMin(rowRhoMax, rhoOld + linBeta * PxAbs(C));
			jr.rho[r] = rhoNew;
		}
		if (!PxIsFinite(next) || !PxIsFinite(rhoNew))
			return 0u;
	}

	const PxReal angBeta = (iter.beta > 0.0f)
		? (iter.beta * PxMax(iter.lengthScale, 1.0e-6f) * AVBD_JOINT_BETA_ANGULAR_SCALE)
		: (AVBD_JOINT_BETA * AVBD_JOINT_BETA_ANGULAR_SCALE);
	const PxReal penScaleAng = (iter.penaltyScale > 0.0f) ? iter.penaltyScale : 1.0f;
	const bool dimPenAng = (iter.configFlags & (1u << 7)) != 0u;
	for (PxU32 r = 3u; r < nbRows; ++r)
	{
		const PxReal C = angC[r - 3u];
		if (violatedOut && !anyViol && PxAbs(C) > violTol)
			anyViol = true;
		const PxReal rhoOld = jr.rho[r];
		PxReal dualStep = rhoOld;
		(void)generalHardJointPenaltyCached(false, rhoOld, jr.invMob[r], ptMinM, ptMaxM, invH2, &dualStep);
		const PxReal next = PxMin(PX_MAX_F32, PxMax(-PX_MAX_F32, jr.lambda[r] + dualStep * C));
		jr.lambda[r] = next;
		PxReal rhoNew = rhoOld;
		if (next > -PX_MAX_F32 && next < PX_MAX_F32)
		{
			const PxReal rowRhoMax = dimPenAng
				? (penScaleAng * PxClamp(PxMax(AVBD_JOINT_RHO_MAX, 3.0e4f * dualStep), AVBD_JOINT_RHO_MAX, 1.0e12f))
				: (penScaleAng * AVBD_JOINT_RHO_MAX);
			rhoNew = PxMin(rowRhoMax, rhoOld + angBeta * PxAbs(C));
			jr.rho[r] = rhoNew;
		}
		if (!PxIsFinite(next) || !PxIsFinite(rhoNew))
			return 0u;
	}

	if (violatedOut)
		*violatedOut = anyViol;
	return 1u;
}

__device__ __noinline__ bool updateGeneralJointDual(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 jid, PxReal invH2, bool* violatedOut = NULL, PxReal violTol = 0.0f, bool justRefreshed = false)
{
	if (violatedOut)
		*violatedOut = false;
	const Work& w = p.work[jid];
	GeneralJointRows& jr = p.genRows[jid];
	if ((w.flags & eWORK_DISABLED) || jr.numRows == 0u)
		return true;

	const AvbdGpuBodyCold& bcA = iter.bodiesCold[w.solver[0]];
	const AvbdGpuBodyCold& bcB = iter.bodiesCold[w.solver[1]];
	const bool allPointLock = (p.state->genAllPointLock != 0u);
	JointEvalSlim jc;
	if (!justRefreshed)
		buildJointEvalSlim(jr, w, iter.livePoses, PX_MAX_U32, NULL, jc);

	const PxReal linMob = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u)
		? ((bcA.isDynamic ? (bcA.invMass * w.invMassScale[0]) : 0.0f) +
			(bcB.isDynamic ? (bcB.invMass * w.invMassScale[2]) : 0.0f))
		: 0.0f;

	bool anyViol = false;
	for (PxU32 r = 0u; r < jr.numRows; ++r)
	{
		const PxU8 rFlags = jr.rowFlags[r];
		if (!(rFlags & eGEN_ROW_ACTIVE))
			continue;
		if (rFlags & eGEN_ROW_DRIVE)
		{
			jr.lambda[r] = 0.0f;
			continue;
		}
		const bool useFixedPointPen = ((rFlags & eGEN_ROW_POINT_LOCK) != 0u) && allPointLock;
		PxReal dualStep = jr.rho[r];
		(void)generalHardJointPenaltyCached(useFixedPointPen, jr.rho[r],
			jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2, &dualStep);
		if (linMob > 1.0e-12f && (rFlags & eGEN_ROW_POINT_LOCK) && invH2 > 0.0f)
			dualStep = dualStep / (1.0f + (dualStep / invH2) * linMob);
		const PxReal C = justRefreshed ? jr.C[r] : evalGeneralRowCSlim(jr, w, r, jc);
		if (violatedOut && !anyViol)
		{
			const PxReal viol = (rFlags & eGEN_ROW_UNILATERAL) ? PxMax(0.0f, -C) : PxAbs(C);
			if (viol > violTol)
				anyViol = true;
		}
		const PxReal retention = useFixedPointPen ? AVBD_POINT_LOCK_DUAL_DECAY : 1.0f;
		PxReal next = jr.lambda[r] * retention + dualStep * C;
		next = PxMin(jr.maxLambda[r], PxMax(jr.minLambda[r], next));
		jr.lambda[r] = next;
		if (!useFixedPointPen && next > jr.minLambda[r] && next < jr.maxLambda[r])
		{
			const bool angRow = (jr.jLinA[r].magnitudeSquared() < 1.0e-12f && jr.jLinB[r].magnitudeSquared() < 1.0e-12f);
			const PxReal linBeta = (iter.beta > 0.0f) ? iter.beta : AVBD_JOINT_BETA;
			const PxReal angBeta = (iter.beta > 0.0f)
				? (iter.beta * PxMax(iter.lengthScale, 1.0e-6f) * AVBD_JOINT_BETA_ANGULAR_SCALE)
				: (AVBD_JOINT_BETA * AVBD_JOINT_BETA_ANGULAR_SCALE);
			const PxReal rowBeta = angRow ? angBeta : linBeta;
			const PxReal penScale = (iter.penaltyScale > 0.0f) ? iter.penaltyScale : 1.0f;
			const bool dimPen = (iter.configFlags & (1u << 7)) != 0u;
			const PxReal rowRhoMax = dimPen
				? (penScale * PxClamp(PxMax(AVBD_JOINT_RHO_MAX, 3.0e4f * dualStep), AVBD_JOINT_RHO_MAX, 1.0e12f))
				: (penScale * AVBD_JOINT_RHO_MAX);
			jr.rho[r] = PxMin(rowRhoMax, jr.rho[r] + rowBeta * PxAbs(C));
		}
		if (!PxIsFinite(jr.lambda[r]) || !PxIsFinite(jr.rho[r]))
			return false;
	}
	if (violatedOut)
		*violatedOut = anyViol;
	return true;
}

__device__ __noinline__ void commitGeneralJointWriteback(const Program& p, const PxgSolverCoreDesc& sc,
	const IterativeSolveDataAvbd& iter, PxU32 jid, PxReal dt)
{
	const Work& w = p.work[jid];
	if (w.flags & eWORK_HYBRID_SKIP)
		return;
	const GeneralJointRows& jr = p.genRows[jid];
	const bool isCpuPrepped = (w.flags & eWORK_CPU_PREPPED) != 0u;
	const bool isArtiExt = (w.flags & eWORK_ARTIC_EXTERNAL) != 0u;
	const PxU32 histSlot = isCpuPrepped
		? (p.pre->nbD6RigidJoints + p.pre->nbD6ArtiJoints + w.wb)
		: (isArtiExt ? (p.pre->nbD6RigidJoints + w.slot) : w.slot);
	const bool hasHist = (p.history != nullptr) && (histSlot < p.historySlots);
	if (hasHist)
	{
		History& h = p.history[histSlot];
		h.revision = p.revision;
		h.wb = w.wb;
		h.numRows = jr.numRows;
		h.pointLocalA = jr.pointLocalA;
		h.pointLocalB = jr.pointLocalB;
		h.node[0] = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[w.solver[0]].nodeIndex;
		h.node[1] = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[w.solver[1]].nodeIndex;
		if (!isCpuPrepped)
		{
			const PxgD6JointData& j = isArtiExt ? p.pre->artiJointData[w.slot] : p.pre->rigidJointData[w.slot];
			h.mask = j.locked;
			h.pointInitialized = ((w.flags & eWORK_POINT_LOCK) != 0u && p.state->genAllPointLock != 0u) ? 1u : 0u;
			h.anchor[0] = j.c2b[0];
			h.anchor[1] = j.c2b[1];
		}
		else
		{
			const bool isPtLock = ((w.flags & eWORK_POINT_LOCK) != 0u) && (jr.numRows == 3u);
			h.mask = isPtLock ? 7u : 0u;
			h.pointInitialized = isPtLock ? 1u : 0u;
		}
	}

	PxVec3 lin(0.0f), ang(0.0f);
	if ((jr.jointFlags & eGEN_JOINT_FAST_LOCK_ACTIVE) && !(w.flags & eWORK_DISABLED))
	{
		const PxU32 nbRows = jr.numRows;
		for (PxU32 r = 0u; r < kMaxGenRowsPerJoint; ++r)
		{
			if (r < nbRows)
			{
				const PxReal lam = jr.lambda[r];
				if (hasHist)
				{
					p.history[histSlot].lambda[r] = lam;
					p.history[histSlot].rho[r] = jr.rho[r];
				}
				const PxReal impulse = -lam * dt;
				if (r < 3u)
					lin[r] = impulse;
				else if (!(w.flags & eWORK_STATIC_A))
					ang += jr.jAngA[r] * impulse;
			}
			else if (hasHist)
			{
				p.history[histSlot].lambda[r] = 0.0f;
				p.history[histSlot].rho[r] = 0.0f;
			}
		}
		if (!(w.flags & eWORK_STATIC_A))
		{
			const PxVec3 armA = iter.livePoses[w.solver[0]].q.rotate(jr.pointLocalA);
			ang += armA.cross(lin);
		}
	}
	else
	{
		for (PxU32 r = 0u; r < kMaxGenRowsPerJoint; ++r)
		{
			if (r < jr.numRows)
			{
				if (hasHist)
				{
					p.history[histSlot].lambda[r] = jr.lambda[r];
					p.history[histSlot].rho[r] = jr.rho[r];
				}
				const PxU8 rFlags = jr.rowFlags[r];
				if ((rFlags & (eGEN_ROW_ACTIVE | eGEN_ROW_OUTPUT_FORCE)) == (eGEN_ROW_ACTIVE | eGEN_ROW_OUTPUT_FORCE))
				{
					PxReal force = jr.lambda[r];
					if (rFlags & eGEN_ROW_DRIVE)
					{
						const AvbdGpuBodyCold& bcA = iter.bodiesCold[w.solver[0]];
						const AvbdGpuBodyCold& bcB = iter.bodiesCold[w.solver[1]];
						const PxReal drivePen = generalDrivePenalty(jr, w, r, bcA, bcB);
						const PxReal C = evalGeneralRowC(jr, w, r, iter.livePoses, iter.bodiesCold);
						force = PxMin(jr.maxLambda[r], PxMax(jr.minLambda[r], drivePen * C));
					}
					const PxReal impulse = -force * dt;
					lin += jr.jLinA[r] * impulse;
					ang += jr.jAngA[r] * impulse;
				}
			}
			else if (hasHist)
			{
				p.history[histSlot].lambda[r] = 0.0f;
				p.history[histSlot].rho[r] = 0.0f;
			}
		}
	}

	if (!(w.flags & eWORK_DISABLED))
		ang -= jr.body0WorldOffset.cross(lin);

	const bool linBreakable = (w.linBreakForce < PX_MAX_F32);
	const bool angBreakable = (w.angBreakForce < PX_MAX_F32);
	const bool broken = !(w.flags & eWORK_DISABLED) &&
		((linBreakable && lin.magnitude() > w.linBreakForce * dt) ||
		 (angBreakable && ang.magnitude() > w.angBreakForce * dt));

	PxgConstraintWriteback& out = sc.constraintWriteBack[w.wb];
	out.linearImpulse_broken = make_float4(lin.x, lin.y, lin.z, __uint_as_float(broken ? 1u : 0u));
	out.angularImpulse = make_float4(ang.x, ang.y, ang.z, 0.0f);
}

} // namespace nativeJoint
} // namespace physx

#endif // PXG_AVBD_GENERAL_JOINT_CUH
