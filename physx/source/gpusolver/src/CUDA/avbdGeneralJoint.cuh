// SPDX-License-Identifier: BSD-3-Clause
#pragma once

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
	if (!(penalty > 0.0f))
	{
		const PxReal clamped = (lambda < lower) ? lower : ((lambda > upper) ? upper : lambda);
		return clamped * C;
	}
	const PxReal invP = 1.0f / penalty;
	const PxReal shifted = C + lambda * invP;
	if (shifted < lower * invP)
		return lower * (shifted - 0.5f * lower * invP);
	if (shifted > upper * invP)
		return upper * (shifted - 0.5f * upper * invP);
	return 0.5f * penalty * shifted * shifted;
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
	if (!(penalty > 0.0))
	{
		const double clamped = (lambda < lower) ? lower : ((lambda > upper) ? upper : lambda);
		return clamped * C;
	}
	const double shifted = C + lambda / penalty;
	if (shifted < lower / penalty)
		return lower * (shifted - 0.5 * lower / penalty);
	if (shifted > upper / penalty)
		return upper * (shifted - 0.5 * upper / penalty);
	return 0.5 * penalty * shifted * shifted;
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
	PxReal invH2, PxReal* dualStep = nullptr)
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
			if (rf & eGEN_ROW_ARTIC_INTERNAL)
				jFlags |= eGEN_JOINT_ARTIC_INTERNAL;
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
	PxReal invH2, PxReal* dualStep = nullptr)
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
			out.dRotA = avbdQuatDeltaApply(jr.qLinA, tA.q);
		}
		else
		{
			out.dPosA = PxVec3(0.0f);
			out.dRotA = PxVec3(0.0f);
		}
		if (!staticB)
		{
			out.dPosB = tB.p - jr.pLinB;
			out.dRotB = avbdQuatDeltaApply(jr.qLinB, tB.q);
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

__device__ __forceinline__ PxReal avbdGenArticUnwrap(PxReal angle, PxReal ref)
{
	const PxReal twoPi = 6.28318530717958647692f;
	return angle + twoPi * floorf((ref - angle) * (1.0f / twoPi) + 0.5f);
}

__device__ __forceinline__ PxReal avbdGenWrapPi(PxReal angle)
{
	const PxReal twoPi = 6.28318530717958647692f;
	return angle - twoPi * floorf(angle * (1.0f / twoPi) + 0.5f);
}

__device__ __forceinline__ bool avbdGenArticFrameAxis(
	const PxTransform& FA, const PxTransform& FB,
	const PxVec3& parentPos, const PxVec3& childPos,
	const Dy::ArticulationJointCore& joint, PxU32 axis,
	PxVec3& jLinA, PxVec3& jAngA, PxVec3& jLinB, PxVec3& jAngB, PxReal& C)
{
	const bool linear = (axis >= PxArticulationAxis::eX);
	const PxU32 component = linear ? (axis - PxArticulationAxis::eX) : axis;
	if (linear)
	{
		const bool allLinearLocked =
			joint.motion[PxArticulationAxis::eX] == PxArticulationMotion::eLOCKED &&
			joint.motion[PxArticulationAxis::eY] == PxArticulationMotion::eLOCKED &&
			joint.motion[PxArticulationAxis::eZ] == PxArticulationMotion::eLOCKED;
		PxVec3 local(0.0f);
		local[component] = 1.0f;
		const PxVec3 worldAxis = allLinearLocked ? local : FA.q.rotate(local);
		if (worldAxis.magnitudeSquared() < 1.0e-16f)
			return false;
		const PxVec3 d = FB.p - FA.p;
		C = d.dot(worldAxis);
		const PxVec3 rA = FA.p - parentPos;
		const PxVec3 rB = FB.p - childPos;
		jLinA = -worldAxis;
		jAngA = rA.cross(-worldAxis);
		if (!allLinearLocked)
			jAngA += worldAxis.cross(d);
		jLinB = worldAxis;
		jAngB = rB.cross(worldAxis);
		return PxIsFinite(C) && worldAxis.isFinite();
	}
	PxVec3 gradient;
	if (!Dy::avbdJointAngularCoordinate(FA.q, FB.q, axis, C, gradient))
		return false;
	jLinA = PxVec3(0.0f);
	jLinB = PxVec3(0.0f);
	jAngA = -gradient;
	jAngB = gradient;
	return PxIsFinite(C) && gradient.isFinite();
}

__device__ __forceinline__ bool evalGeneralArticRowLive(const GeneralJointRows& jr, const Work& w, PxU32 r,
	const PxgArticulationCoreDesc* artiCoreDesc,
	const PxTransform& tA, const PxTransform& tB,
	PxVec3& jLinA, PxVec3& jAngA, PxVec3& jLinB, PxVec3& jAngB, PxReal& C)
{
	const PxgArticulation& arti = artiCoreDesc->articulations[w.slot];
	const Dy::ArticulationJointCore& joint = arti.joints[w.wb];
	const PxTransform FA = tA * joint.parentPose;
	const PxTransform FB = tB * joint.childPose;
	const PxU32 axis = jr.articAxis[r];
	PxReal rawC = 0.0f;
	if (!avbdGenArticFrameAxis(FA, FB, tA.p, tB.p, joint, axis, jLinA, jAngA, jLinB, jAngB, rawC))
		return false;

	const PxU8 flags = jr.rowFlags[r];
	const bool unwrapped = (joint.jointType == PxArticulationJointType::eREVOLUTE_UNWRAPPED) && (axis < PxArticulationAxis::eX);
	if (flags & eGEN_ROW_DRIVE)
	{
		const PxReal startC = jr.C0[r];
		if (unwrapped)
			rawC = avbdGenArticUnwrap(rawC, startC);
		const PxReal total = jr.driveK[r] + jr.driveDOverDt[r];
		if (!(total > 0.0f))
		{
			C = rawC;
			return true;
		}
		const PxReal posC = rawC - jr.articTarget[r];
		const PxReal deltaC = unwrapped ? (rawC - startC) : ((axis < PxArticulationAxis::eX) ? avbdGenWrapPi(rawC - startC) : (rawC - startC));
		const PxReal velC = deltaC - jr.driveVelTarget[r];
		C = (jr.driveK[r] * posC + jr.driveDOverDt[r] * velC) / total;
		return PxIsFinite(C);
	}

	if (unwrapped)
	{
		const PxReal startC = (flags & eGEN_ROW_ARTIC_FLIP) ? (jr.articTarget[r] - jr.C0[r]) : (jr.articTarget[r] + jr.C0[r]);
		rawC = avbdGenArticUnwrap(rawC, startC);
	}
	if (flags & eGEN_ROW_ARTIC_FLIP)
	{
		jLinA = -jLinA;
		jAngA = -jAngA;
		jLinB = -jLinB;
		jAngB = -jAngB;
		C = jr.articTarget[r] - rawC;
	}
	else
	{
		C = rawC - jr.articTarget[r];
	}
	return PxIsFinite(C);
}

__device__ __forceinline__ PxReal evalGeneralRowC(const GeneralJointRows& jr, const Work& w, PxU32 r,
	const AvbdGpuLivePose* PX_RESTRICT poses, const AvbdGpuBodyCold* PX_RESTRICT bodiesCold,
	const PxgArticulationCoreDesc* artiCoreDesc = nullptr,
	PxU32 overrideBody = PX_MAX_U32, const PxTransform* overridePose = nullptr)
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

	if (flags & eGEN_ROW_ARTIC_INTERNAL)
	{
		const PxTransform tA = getPose(bA);
		const PxTransform tB = getPose(bB);
		PxVec3 jLA, jAA, jLB, jAB;
		PxReal C = jr.C[r];
		if (artiCoreDesc && evalGeneralArticRowLive(jr, w, r, artiCoreDesc, tA, tB, jLA, jAA, jLB, jAB, C))
			return C;
		return jr.C[r];
	}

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

__device__ __forceinline__ PxReal evalGeneralBodyScalarEnergy(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, PxU32 cBegin, PxU32 cEnd, PxU32 jBegin, PxU32 jEnd,
	const AvbdGpuBodyPrimal& bp, const PxMat33& inertiaF, const PxQuat& qTargetF,
	const PxTransform& cand, const AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2)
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
				rowSum += proxy.effMassInvH2[rr][cc] * x[cc];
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
		const bool hasArticInt = (jr.jointFlags & eGEN_JOINT_ARTIC_INTERNAL) != 0u;
		JointEvalCache jc;
		if (!hasArticInt)
			buildJointEvalCache(jr, w, poses, iter.bodiesCold, b, &cand, true, false, jc);
		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			const PxU8 rFlags = jr.rowFlags[r];
			if (!(rFlags & eGEN_ROW_ACTIVE))
				continue;
			const PxReal C = hasArticInt
				? evalGeneralRowC(jr, w, r, poses, iter.bodiesCold, iter.artiCoreDesc, b, &cand)
				: evalGeneralRowCCached(jr, w, r, jc);
			if (rFlags & eGEN_ROW_DRIVE)
			{
				const PxReal drivePen = generalDrivePenaltyCached(jr, r);
				if (drivePen > 0.0f)
					energy += scale * avbdBoundedRowEnergyFloat(C, drivePen, 0.0f, jr.minLambda[r], jr.maxLambda[r]);
				if ((rFlags & eGEN_ROW_ARTIC_INTERNAL) && jr.lambda[r] != 0.0f)
					energy += scale * jr.lambda[r] * C;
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

	// Internal reduced-coordinate articulation joint (eFIX, ePRISMATIC, eREVOLUTE, eREVOLUTE_UNWRAPPED, eSPHERICAL).
	if (w.flags & eWORK_ARTIC_INTERNAL)
	{
		const PxU32 artiRemapId = w.slot;
		const PxU32 linkId = w.wb;
		const PxgArticulation& arti = iter.artiCoreDesc->articulations[artiRemapId];
		const Dy::ArticulationJointCore& joint = arti.joints[linkId];
		const Dy::ArticulationJointCoreData& jd = arti.jointData[linkId];
		const AvbdGpuLivePose lpA = iter.livePoses[bA];
		const AvbdGpuLivePose lpB = iter.livePoses[bB];
		const PxTransform poseA(lpA.p, lpA.q);
		const PxTransform poseB(lpB.p, lpB.q);
		if (!poseA.isValid() || !poseB.isValid() || !joint.parentPose.isValid() || !joint.childPose.isValid())
			return false;

		const PxTransform frameA = poseA * joint.parentPose;
		const PxTransform frameB = poseB * joint.childPose;
		jr.pLinA = poseA.p;
		jr.qLinA = poseA.q;
		jr.pLinB = poseB.p;
		jr.qLinB = poseB.q;
		jr.pointLocalA = PxVec3(0.0f);
		jr.pointLocalB = PxVec3(0.0f);
		jr.body0WorldOffset = frameA.p - poseA.p;

		const PxU32 histIdx = artiRemapId * p.maxArtiLinks + linkId;
		const bool hasHist = (p.artiHistory != nullptr) && (histIdx < p.totalArtiHistorySlots);
		PxU32 motionMask = 0u;
		for (PxU32 ax = 0u; ax < PxArticulationAxis::eCOUNT; ++ax)
			motionMask |= (PxU32(joint.motion[ax]) & 0x7u) << (ax * 3u);
		const bool canWarm = initFromHistory && hasHist && (p.artiHistory[histIdx].valid != 0u) &&
			(p.artiHistory[histIdx].jointType == joint.jointType) &&
			(p.artiHistory[histIdx].motionMask == motionMask);

		PxTransform startPoseA, startPoseB, startFA, startFB;
		if (initFromHistory)
		{
			startPoseA = iter.bodiesCold[bA].startPose;
			startPoseB = iter.bodiesCold[bB].startPose;
			startFA = startPoseA * joint.parentPose;
			startFB = startPoseB * joint.childPose;
		}

		PxU32 r = 0u;
		for (PxU32 axis = 0u; axis < PxArticulationAxis::eCOUNT; ++axis)
		{
			const PxU8 motion = joint.motion[axis];
			if (motion != PxArticulationMotion::eLOCKED && motion != PxArticulationMotion::eLIMITED)
				continue;

			PxVec3 jLA, jAA, jLB, jAB;
			PxReal C = 0.0f;
			if (!avbdGenArticFrameAxis(frameA, frameB, poseA.p, poseB.p, joint, axis, jLA, jAA, jLB, jAB, C))
				return false;

			if (motion == PxArticulationMotion::eLOCKED)
			{
				if (r >= kMaxGenRowsPerJoint)
					break;
				jr.jLinA[r] = jLA;
				jr.jAngA[r] = jAA;
				jr.jLinB[r] = jLB;
				jr.jAngB[r] = jAB;
				jr.C[r] = C;
				jr.articAxis[r] = PxU8(axis);
				jr.articTarget[r] = 0.0f;
				jr.minLambda[r] = -PX_MAX_F32;
				jr.maxLambda[r] = PX_MAX_F32;
				jr.driveK[r] = 0.0f;
				jr.driveDOverDt[r] = 0.0f;
				jr.driveVelTarget[r] = 0.0f;
				jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_ARTIC_INTERNAL | eGEN_ROW_OUTPUT_FORCE;
				if (initFromHistory)
				{
					PxVec3 sLA, sAA, sLB, sAB;
					PxReal startC = C;
					if (avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, joint, axis, sLA, sAA, sLB, sAB, startC))
						jr.C0[r] = startC;
					else
						jr.C0[r] = C;
					jr.lambda[r] = canWarm ? warmLambda(p.artiHistory[histIdx].lambda[r]) : 0.0f;
					jr.rho[r] = canWarm ? warmRho(p.artiHistory[histIdx].rho[axis]) : AVBD_JOINT_RHO;
				}
				++r;
			}
			else
			{
				if (r + 1u >= kMaxGenRowsPerJoint)
					break;
				const PxReal low = joint.limits[axis].low;
				const PxReal high = joint.limits[axis].high;
				const PxU8 dofIdx = joint.invDofIds[axis];
				const bool unwrapped = (joint.jointType == PxArticulationJointType::eREVOLUTE_UNWRAPPED) && (axis < PxArticulationAxis::eX);
				PxReal startC = C;
				if (initFromHistory)
				{
					PxVec3 sLA, sAA, sLB, sAB;
					if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, joint, axis, sLA, sAA, sLB, sAB, startC))
						startC = C;
					if (unwrapped && dofIdx < jd.nbDof)
					{
						const PxReal ref = (canWarm && dofIdx < 3u)
							? p.artiHistory[histIdx].prevUnwrappedPos[dofIdx]
							: arti.jointPositions[jd.jointOffset + dofIdx];
						startC = avbdGenArticUnwrap(startC, ref);
						C = avbdGenArticUnwrap(C, startC);
					}
				}
				else if (unwrapped)
				{
					startC = low + jr.C0[r];
					C = avbdGenArticUnwrap(C, startC);
				}

				// Lower limit row: C - low >= 0
				jr.jLinA[r] = jLA;
				jr.jAngA[r] = jAA;
				jr.jLinB[r] = jLB;
				jr.jAngB[r] = jAB;
				jr.C[r] = C - low;
				jr.articAxis[r] = PxU8(axis);
				jr.articTarget[r] = low;
				jr.minLambda[r] = -PX_MAX_F32;
				jr.maxLambda[r] = 0.0f;
				jr.driveK[r] = 0.0f;
				jr.driveDOverDt[r] = 0.0f;
				jr.driveVelTarget[r] = 0.0f;
				jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_UNILATERAL | eGEN_ROW_ARTIC_INTERNAL | eGEN_ROW_OUTPUT_FORCE;
				if (initFromHistory)
				{
					jr.C0[r] = startC - low;
					jr.lambda[r] = canWarm ? PxMin(0.0f, warmLambda(p.artiHistory[histIdx].lambda[r])) : 0.0f;
					jr.rho[r] = canWarm ? warmRho(p.artiHistory[histIdx].rho[axis]) : AVBD_JOINT_RHO;
				}
				++r;

				// Upper limit row: high - C >= 0
				jr.jLinA[r] = -jLA;
				jr.jAngA[r] = -jAA;
				jr.jLinB[r] = -jLB;
				jr.jAngB[r] = -jAB;
				jr.C[r] = high - C;
				jr.articAxis[r] = PxU8(axis);
				jr.articTarget[r] = high;
				jr.minLambda[r] = -PX_MAX_F32;
				jr.maxLambda[r] = 0.0f;
				jr.driveK[r] = 0.0f;
				jr.driveDOverDt[r] = 0.0f;
				jr.driveVelTarget[r] = 0.0f;
				jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_UNILATERAL | eGEN_ROW_ARTIC_INTERNAL | eGEN_ROW_ARTIC_FLIP | eGEN_ROW_OUTPUT_FORCE;
				if (initFromHistory)
				{
					jr.C0[r] = high - startC;
					jr.lambda[r] = canWarm ? PxMin(0.0f, warmLambda(p.artiHistory[histIdx].lambda[r])) : 0.0f;
					jr.rho[r] = canWarm ? warmRho(p.artiHistory[histIdx].rho[axis]) : AVBD_JOINT_RHO;
				}
				++r;
			}
		}

		for (PxU32 dofIdx = 0u; dofIdx < jd.nbDof && r < kMaxGenRowsPerJoint; ++dofIdx)
		{
			const PxU32 axis = joint.dofIds[dofIdx];
			if (axis >= PxArticulationAxis::eCOUNT)
				continue;
			const PxArticulationDrive& drv = joint.drives[axis];
			const PxU32 dofGlobal = jd.jointOffset + dofIdx;
			const PxReal jForce = arti.jointForce ? arti.jointForce[dofGlobal] : 0.0f;
			const bool hasDrive = (drv.driveType != PxArticulationDriveType::eNONE) &&
				((drv.stiffness > 0.0f) || (drv.damping > 0.0f)) && (drv.maxForce > 0.0f);
			const bool hasForce = (jForce != 0.0f) && PxIsFinite(jForce);
			if (!hasDrive && !hasForce)
				continue;

			PxVec3 jLA, jAA, jLB, jAB;
			PxReal C = 0.0f;
			if (!avbdGenArticFrameAxis(frameA, frameB, poseA.p, poseB.p, joint, axis, jLA, jAA, jLB, jAB, C))
				return false;

			const bool unwrapped = (joint.jointType == PxArticulationJointType::eREVOLUTE_UNWRAPPED) && (axis < PxArticulationAxis::eX);
			if (initFromHistory)
			{
				PxVec3 sLA, sAA, sLB, sAB;
				PxReal startC = C;
				if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, joint, axis, sLA, sAA, sLB, sAB, startC))
					startC = C;
				if (unwrapped)
				{
					const PxReal ref = (canWarm && dofIdx < 3u)
						? p.artiHistory[histIdx].prevUnwrappedPos[dofIdx]
						: arti.jointPositions[dofGlobal];
					startC = avbdGenArticUnwrap(startC, ref);
					C = avbdGenArticUnwrap(C, startC);
				}
				jr.C0[r] = startC;
			}
			else if (unwrapped)
			{
				C = avbdGenArticUnwrap(C, jr.C0[r]);
			}

			const PxReal targetP = arti.jointTargetPositions ? arti.jointTargetPositions[dofGlobal] : joint.targetP[axis];
			const PxReal targetV = arti.jointTargetVelocities ? arti.jointTargetVelocities[dofGlobal] : joint.targetV[axis];
			const PxReal k = hasDrive ? PxMax(drv.stiffness, 0.0f) : 0.0f;
			const PxReal dOverDt = hasDrive ? (PxMax(drv.damping, 0.0f) * invDt) : 0.0f;
			const PxReal maxF = hasDrive ? PxMax(drv.maxForce, 0.0f) : 0.0f;

			jr.jLinA[r] = jLA;
			jr.jAngA[r] = jAA;
			jr.jLinB[r] = jLB;
			jr.jAngB[r] = jAB;
			jr.C[r] = C;
			jr.articAxis[r] = PxU8(axis);
			jr.articTarget[r] = targetP;
			jr.driveK[r] = k;
			jr.driveDOverDt[r] = dOverDt;
			jr.driveVelTarget[r] = targetV * dt;
			jr.minLambda[r] = -maxF;
			jr.maxLambda[r] = maxF;
			jr.lambda[r] = hasForce ? (-jForce) : 0.0f;
			jr.rho[r] = k + dOverDt;
			PxU8 rFlags = eGEN_ROW_ACTIVE | eGEN_ROW_DRIVE | eGEN_ROW_ARTIC_INTERNAL | eGEN_ROW_OUTPUT_FORCE;
			if (hasDrive && drv.driveType == PxArticulationDriveType::eACCELERATION)
				rFlags |= eGEN_ROW_ACCEL_DRIVE;
			jr.rowFlags[r] = rFlags;
			++r;
		}

		jr.numRows = r;
		finalizeGeneralJointCache(jr, w, iter.bodiesCold);
		return true;
	}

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
		jr.body0WorldOffset = effRA;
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

			PxReal lam = canWarmGen ? (histGen.lambda[r] * lamWarm) : 0.0f;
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
				lam = PxMin(maxL, PxMax(minL, lam));
				if (!(rFlags & eGEN_ROW_UNILATERAL) &&
					!(c1d.flags & Px1DConstraintFlag::eANGULAR_CONSTRAINT) &&
					c1d.velocityTarget == 0.0f &&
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

		for (PxU32 r = 0u; r < 3u; ++r)
		{
			const PxVec3 axis(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
			jr.jLinA[r] = axis;
			jr.jLinB[r] = -axis;
			jr.jAngA[r] = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : armA.cross(axis);
			jr.jAngB[r] = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : armB.cross(-axis);
			jr.C[r] = diff[r];
			if (initFromHistory)
				jr.C0[r] = diff[r];
			jr.minLambda[r] = -PX_MAX_F32;
			jr.maxLambda[r] = PX_MAX_F32;
			jr.driveK[r] = 0.0f;
			jr.driveDOverDt[r] = 0.0f;
			jr.driveVelTarget[r] = 0.0f;
			jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_POINT_LOCK | eGEN_ROW_OUTPUT_FORCE;
			if (initFromHistory)
			{
				const PxReal lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA * AVBD_JOINT_GAMMA);
				jr.lambda[r] = warm ? (hist.lambda[r] * lamWarm) : 0.0f;
				jr.rho[r] = useFixedPointPen ? AVBD_POINT_LOCK_PENALTY : (warm ? warmRho(hist.rho[r]) : AVBD_JOINT_RHO);
			}
			if (!PxIsFinite(jr.C[r]))
				return false;
		}
		finalizeGeneralJointCache(jr, w, iter.bodiesCold);
		return true;
	}

	// General D6 row compilation via PhysX's own device D6JointSolverPrep using L2-resident device scratch (zero stack spill).
	Px1DConstraint* PX_RESTRICT rows1d = p.genScratch1d ? (p.genScratch1d + jid * kMaxGenRowsPerJoint) : nullptr;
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

__device__ __noinline__ bool solveGeneralPrimalBody(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2)
{
	const AvbdGpuLivePose lp = poses[b];
	if (!lp.isDynamic)
		return true;

	const bool hasRows = (iter.counters->numRows != 0u);
	const PxU32 cBegin = hasRows ? iter.bodyOffsets[b] : 0u;
	const PxU32 cEnd = hasRows ? iter.bodyOffsets[b + 1u] : 0u;
	const PxU32 jBegin = p.genBodyJointOffsets[b];
	const PxU32 jEnd = p.genBodyJointOffsets[b + 1u];
	if (cBegin == cEnd && jBegin == jEnd)
		return true;

	const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
	PxTransform pose(lp.p, lp.q);

	const PxMat33 inertiaF(
		PxVec3(bp.i00, bp.i01, bp.i02),
		PxVec3(bp.i01, bp.i11, bp.i12),
		PxVec3(bp.i02, bp.i12, bp.i22));
	const PxQuat qTargetF = bp.rotationTarget;
	const AvbdRotationPotentialT<PxReal> rotation = avbdRotationInertialPotential<PxReal>(qTargetF, pose.q, inertiaF);

	PxReal h[21] = {};
	PxReal rhs[6];
	PxReal initialEnergy = 0.0f;
	if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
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
				const PxReal mrc = proxy.effMassInvH2[rr][cc];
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
		const PxReal massInvH2F = bp.massInvH2;
		const PxVec3 dp0 = pose.p - bp.target;
		rhs[0] = -dp0.x * massInvH2F;
		rhs[1] = -dp0.y * massInvH2F;
		rhs[2] = -dp0.z * massInvH2F;
		rhs[3] = -rotation.gradient.x;
		rhs[4] = -rotation.gradient.y;
		rhs[5] = -rotation.gradient.z;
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
	bool anyNonlinearOrBound = (cBegin != cEnd);

	// 1) Incident contact rows.
	for (PxU32 slot = cBegin; slot < cEnd; ++slot)
	{
		const PxU32 rowIdx = iter.bodyRowIndices[slot];
		const AvbdGpuRowPrimal& row = iter.rowsPrimal[rowIdx];
		if (row.flags & eAVBD_GPU_ROW_FS_SELF)
			continue;
		const AvbdGpuDual& dual = iter.duals[rowIdx];
		const PxVec3 t1 = row.n.cross(row.t0);
		bool stick = false;
		const PxVec3 coord = avbdRowCoordinates(poses, row, t1);
		const PxVec3 f = avbdRowForce(row, dual, coord, stick);

		const bool side = (row.bodyB == b);
		const PxU32 numAxes = (row.friction > 0.0f) ? 3u : 1u;
		if (row.friction > 0.0f)
			scalarObjective = false;
		else
			initialEnergy += avbdBoundedRowEnergyFloat(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
		const PxVec3 axes[3] = { row.n, row.t0, t1 };
		const PxVec3& localNArm = side ? row.normalArmB : row.normalArmA;
		const PxVec3 rotNArm = pose.q.rotate(localNArm);
		const PxVec3 normalArm = (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) ? PxVec3(0.0f) : rotNArm;
		const PxVec3 tangentArm = (row.flags & eAVBD_GPU_ROW_SAME_ARMS)
			? rotNArm
			: pose.q.rotate(side ? row.tangentArmB : row.tangentArmA);
		for (PxU32 axis = 0u; axis < numAxes; ++axis)
		{
			const PxVec3 v = side ? -axes[axis] : axes[axis];
			const PxVec3 w = (axis ? tangentArm : normalArm).cross(v);
			const PxReal jv[6] = { v.x, v.y, v.z, w.x, w.y, w.z };
			const PxReal pen = dual.penalty[axis];
			const PxReal fAxis = f[axis];
			#pragma unroll
			for (int a = 0; a < 6; ++a)
			{
				rhs[a] -= jv[a] * fAxis;
				const PxReal penJa = pen * jv[a];
				#pragma unroll
				for (int k = a; k < 6; ++k)
					h[symIdx(a, k)] += penJa * jv[k];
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
		if ((linScale <= 0.0f && angScale <= 0.0f) || jr.numRows == 0u)
			continue;
		if (linScale != angScale)
			scalarObjective = false;
		const PxReal crossScale = (linScale == angScale) ? linScale : sqrtf(linScale * angScale);
		const bool hasArticInt = (jr.jointFlags & eGEN_JOINT_ARTIC_INTERNAL) != 0u;
		if (hasArticInt)
			anyNonlinearOrBound = true;

		JointEvalCache jc;
		if (!hasArticInt)
			buildJointEvalCache(jr, w, poses, iter.bodiesCold, b, &pose, true, false, jc);

		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			const PxU8 rFlags = jr.rowFlags[r];
			if (!(rFlags & eGEN_ROW_ACTIVE))
				continue;

			PxVec3 jLin = isA ? jr.jLinA[r] : jr.jLinB[r];
			PxVec3 jAng = isA ? jr.jAngA[r] : jr.jAngB[r];
			PxReal C = 0.0f;
			if (rFlags & eGEN_ROW_ARTIC_INTERNAL)
			{
				const AvbdGpuLivePose lp0 = poses[w.solver[0]];
				const AvbdGpuLivePose lp1 = poses[w.solver[1]];
				const PxTransform tA(lp0.p, lp0.q);
				const PxTransform tB(lp1.p, lp1.q);
				PxVec3 jLA, jAA, jLB, jAB;
				if (iter.artiCoreDesc && evalGeneralArticRowLive(jr, w, r, iter.artiCoreDesc, tA, tB, jLA, jAA, jLB, jAB, C))
				{
					jLin = isA ? jLA : jLB;
					jAng = isA ? jAA : jAB;
				}
				else
				{
					C = jr.C[r];
				}
			}
			else
			{
				C = evalGeneralRowCCached(jr, w, r, jc);
			}

			PxReal f = 0.0f;
			PxReal pen = 0.0f;
			if (rFlags & eGEN_ROW_DRIVE)
			{
				const PxReal drivePen = generalDrivePenaltyCached(jr, r);
				const PxReal extF = (rFlags & eGEN_ROW_ARTIC_INTERNAL) ? jr.lambda[r] : 0.0f;
				if (!(drivePen > 0.0f) && extF == 0.0f)
					continue;
				if (drivePen > 0.0f)
				{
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
				if ((rFlags & eGEN_ROW_ARTIC_INTERNAL) && extF != 0.0f)
				{
					f += extF;
					if (scalarObjective)
						initialEnergy += linScale * extF * C;
				}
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

			if (linScale > 0.0f)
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
				if (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u && (rFlags & eGEN_ROW_POINT_LOCK))
				{
					// Exact additive PSD tension geometric stiffness for nonlinear point-lock anchors.
					const PxVec3 rWorld = jc.selfArm;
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
			if (crossScale > 0.0f && pen > 0.0f)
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

	const PxReal grad[6] = { -rhs[0], -rhs[1], -rhs[2], -rhs[3], -rhs[4], -rhs[5] };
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

	const bool fastQuadraticAccept = !anyNonlinearOrBound && angMag <= 0.005f &&
		dp.magnitudeSquared() <= (1.0e-6f * iter.lengthScale * iter.lengthScale);
	if (scalarObjective && !fastQuadraticAccept)
	{
		PxReal fraction = 1.0f;
		for (PxU32 search = 0u; search < 4u; ++search)
		{
			PxTransform cand = pose;
			avbdApplyDelta(cand, dp * fraction, dth * fraction);
			if (cand.isFinite())
			{
				const PxVec3 accDp = cand.p - pose.p;
				const PxVec3 accDth = avbdGenAcceptedRotDisp(pose.q, cand.q);
				const PxReal slope =
					grad[0] * accDp.x + grad[1] * accDp.y + grad[2] * accDp.z +
					grad[3] * accDth.x + grad[4] * accDth.y + grad[5] * accDth.z;
				const PxReal trialEnergy = evalGeneralBodyScalarEnergy(p, iter, b, cBegin, cEnd, jBegin, jEnd,
					bp, inertiaF, qTargetF, cand, poses, invH2);
				if (PxIsFinite(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
				{
					poses[b].p = cand.p;
					poses[b].q = cand.q;
					return true;
				}
			}
			fraction *= 0.5f;
		}
		return true;
	}

	avbdApplyDelta(pose, dp, dth);
	if (!pose.isFinite())
		return false;
	poses[b].p = pose.p;
	poses[b].q = pose.q;
	return true;
}

__device__ __noinline__ bool updateGeneralJointDual(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 jid, PxReal invH2)
{
	const Work& w = p.work[jid];
	GeneralJointRows& jr = p.genRows[jid];
	if ((w.flags & eWORK_DISABLED) || jr.numRows == 0u)
		return true;

	const AvbdGpuBodyCold& bcA = iter.bodiesCold[w.solver[0]];
	const AvbdGpuBodyCold& bcB = iter.bodiesCold[w.solver[1]];
	const bool allPointLock = (p.state->genAllPointLock != 0u);
	const bool hasArticInt = (jr.jointFlags & eGEN_JOINT_ARTIC_INTERNAL) != 0u;
	JointEvalCache jc;
	if (!hasArticInt)
		buildJointEvalCache(jr, w, iter.livePoses, iter.bodiesCold, PX_MAX_U32, nullptr, false, false, jc);

	const PxReal linMob = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u)
		? ((bcA.isDynamic ? (bcA.invMass * w.invMassScale[0]) : 0.0f) +
			(bcB.isDynamic ? (bcB.invMass * w.invMassScale[2]) : 0.0f))
		: 0.0f;

	for (PxU32 r = 0u; r < jr.numRows; ++r)
	{
		const PxU8 rFlags = jr.rowFlags[r];
		if (!(rFlags & eGEN_ROW_ACTIVE))
			continue;
		if (rFlags & eGEN_ROW_DRIVE)
		{
			if (!(rFlags & eGEN_ROW_ARTIC_INTERNAL))
				jr.lambda[r] = 0.0f;
			continue;
		}
		const bool useFixedPointPen = ((rFlags & eGEN_ROW_POINT_LOCK) != 0u) && allPointLock;
		PxReal dualStep = jr.rho[r];
		(void)generalHardJointPenaltyCached(useFixedPointPen, jr.rho[r],
			jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2, &dualStep);
		if (linMob > 1.0e-12f && (rFlags & eGEN_ROW_POINT_LOCK) && invH2 > 0.0f)
			dualStep = dualStep / (1.0f + (dualStep / invH2) * linMob);
		const PxReal C = hasArticInt
			? evalGeneralRowC(jr, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc)
			: evalGeneralRowCCached(jr, w, r, jc);
		const PxReal retention = useFixedPointPen ? AVBD_POINT_LOCK_DUAL_DECAY : 1.0f;
		PxReal next = jr.lambda[r] * retention + dualStep * C;
		next = PxMin(jr.maxLambda[r], PxMax(jr.minLambda[r], next));
		jr.lambda[r] = next;
		if (!useFixedPointPen && next > jr.minLambda[r] && next < jr.maxLambda[r])
		{
			const bool angRow = (jr.jLinA[r].magnitudeSquared() < 1.0e-12f && jr.jLinB[r].magnitudeSquared() < 1.0e-12f);
			const PxReal rowBeta = angRow ? (AVBD_JOINT_BETA * AVBD_JOINT_BETA_ANGULAR_SCALE) : AVBD_JOINT_BETA;
			jr.rho[r] = PxMin(AVBD_JOINT_RHO_MAX, jr.rho[r] + rowBeta * PxAbs(C));
		}
		if (!PxIsFinite(jr.lambda[r]) || !PxIsFinite(jr.rho[r]))
			return false;
	}
	return true;
}

__device__ __forceinline__ void commitGeneralJointWriteback(const Program& p, const PxgSolverCoreDesc& sc,
	const IterativeSolveDataAvbd& iter, PxU32 jid, PxReal dt)
{
	const Work& w = p.work[jid];
	if (w.flags & eWORK_HYBRID_SKIP)
		return;
	const GeneralJointRows& jr = p.genRows[jid];
	const AvbdGpuBodyCold& bcA = iter.bodiesCold[w.solver[0]];
	const AvbdGpuBodyCold& bcB = iter.bodiesCold[w.solver[1]];

	if (w.flags & eWORK_ARTIC_INTERNAL)
	{
		const PxU32 artiRemapId = w.slot;
		const PxU32 linkId = w.wb;
		const PxgArticulation& arti = iter.artiCoreDesc->articulations[artiRemapId];
		const Dy::ArticulationJointCore& joint = arti.joints[linkId];
		const PxU32 histIdx = artiRemapId * p.maxArtiLinks + linkId;
		const bool hasHist = (p.artiHistory != nullptr) && (histIdx < p.totalArtiHistorySlots);
		if (hasHist)
		{
			ArtiHistory& ah = p.artiHistory[histIdx];
			ah.valid = 1u;
			ah.revision = p.revision;
			ah.jointType = joint.jointType;
			PxU32 motionMask = 0u;
			for (PxU32 ax = 0u; ax < PxArticulationAxis::eCOUNT; ++ax)
			{
				motionMask |= (PxU32(joint.motion[ax]) & 0x7u) << (ax * 3u);
				ah.rho[ax] = AVBD_JOINT_RHO;
			}
			ah.motionMask = motionMask;
			for (PxU32 r = 0u; r < kMaxGenRowsPerJoint; ++r)
			{
				if (r < jr.numRows && !(jr.rowFlags[r] & eGEN_ROW_DRIVE))
				{
					ah.lambda[r] = jr.lambda[r];
					const PxU32 ax = jr.articAxis[r];
					if (ax < PxArticulationAxis::eCOUNT)
						ah.rho[ax] = PxMax(ah.rho[ax], jr.rho[r]);
				}
				else
				{
					ah.lambda[r] = 0.0f;
				}
			}
		}

		// Compute parent-to-child incoming joint force in child joint frame (top = force, bottom = torque).
		PxVec3 fWorld(0.0f), tauComWorld(0.0f);
		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			const PxU8 rFlags = jr.rowFlags[r];
			if (!(rFlags & eGEN_ROW_ACTIVE))
				continue;
			PxReal force = jr.lambda[r];
			if (rFlags & eGEN_ROW_DRIVE)
			{
				const PxReal drivePen = generalDrivePenalty(jr, w, r, bcA, bcB);
				PxReal df = 0.0f;
				if (drivePen > 0.0f)
				{
					const PxReal C = evalGeneralRowC(jr, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc);
					df = PxMin(jr.maxLambda[r], PxMax(jr.minLambda[r], drivePen * C));
				}
				force = df + jr.lambda[r];
			}
			fWorld += jr.jLinB[r] * (-force);
			tauComWorld += jr.jAngB[r] * (-force);
		}
		const AvbdGpuLivePose lpB = iter.livePoses[w.solver[1]];
		const PxVec3 dW = lpB.q.rotate(joint.childPose.p);
		const PxVec3 tauJointWorld = tauComWorld - dW.cross(fWorld);
		const PxQuat qChildJoint = lpB.q * joint.childPose.q;
		arti.linkIncomingJointForces[linkId].top = qChildJoint.rotateInv(fWorld);
		arti.linkIncomingJointForces[linkId].bottom = qChildJoint.rotateInv(tauJointWorld);
		return;
	}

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
					const PxReal drivePen = generalDrivePenalty(jr, w, r, bcA, bcB);
					const PxReal C = evalGeneralRowC(jr, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc);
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
