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
// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PXG_AVBD_EMBEDDED_CUH
#define PXG_AVBD_EMBEDDED_CUH

namespace physx
{
namespace nativeJoint
{

static constexpr PxReal AVBD_EMBED_GPU_RHO_INIT = 1.0e3f;
static constexpr PxReal AVBD_EMBED_GPU_RHO_MAX = 1.0e10f;
static constexpr PxReal AVBD_EMBED_GPU_GAMMA = 0.99f;
static constexpr PxReal AVBD_EMBED_GPU_BETA = 10000.0f;
static constexpr PxReal AVBD_EMBED_GPU_BETA_PGS = 3500.0f;
static constexpr PxReal AVBD_EMBED_GPU_BETA_ANG_SCALE = 0.1f;
static constexpr PxReal AVBD_EMBED_GPU_MAX_ROT_STEP = 0.5f;
static constexpr PxReal AVBD_EMBED_GPU_MAX_LIN_STEP = 0.5f;

__device__ __forceinline__ PxQuat embedIntegrateQuatExact(const PxQuat& q0, const PxVec3& omega, PxReal dt)
{
	const PxReal w2 = omega.magnitudeSquared();
	if (w2 <= 0.0f || dt == 0.0f)
		return q0;
	const PxReal w = sqrtf(w2);
	const PxReal halfAngle = 0.5f * dt * w;
	PxReal s, c;
	__sincosf(halfAngle, &s, &c);
	const PxVec3 pqr = omega * (s / w);
	const PxQuat qv(pqr.x, pqr.y, pqr.z, 0.0f);
	PxQuat out = qv * q0 + q0 * c;
	out.normalize();
	return out;
}

__device__ __forceinline__ PxMat33 embedTransformDiagInertia(const PxVec3& diag, const PxQuat& q)
{
	const PxMat33 M(q);
	const float axx = diag.x * M(0, 0), axy = diag.x * M(1, 0), axz = diag.x * M(2, 0);
	const float byx = diag.y * M(0, 1), byy = diag.y * M(1, 1), byz = diag.y * M(2, 1);
	const float czx = diag.z * M(0, 2), czy = diag.z * M(1, 2), czz = diag.z * M(2, 2);

	PxMat33 out;
	out(0, 0) = axx * M(0, 0) + byx * M(0, 1) + czx * M(0, 2);
	out(1, 1) = axy * M(1, 0) + byy * M(1, 1) + czy * M(1, 2);
	out(2, 2) = axz * M(2, 0) + byz * M(2, 1) + czz * M(2, 2);
	out(0, 1) = out(1, 0) = axx * M(1, 0) + byx * M(1, 1) + czx * M(1, 2);
	out(0, 2) = out(2, 0) = axx * M(2, 0) + byx * M(2, 1) + czx * M(2, 2);
	out(1, 2) = out(2, 1) = axy * M(2, 0) + byy * M(2, 1) + czy * M(2, 2);
	return out;
}

__device__ __forceinline__ PxMat33 embedComputeWorldInertia(const PxVec3& invInertia, const PxQuat& q)
{
	const PxVec3 bodyI(
		invInertia.x > 0.0f ? (1.0f / invInertia.x) : 0.0f,
		invInertia.y > 0.0f ? (1.0f / invInertia.y) : 0.0f,
		invInertia.z > 0.0f ? (1.0f / invInertia.z) : 0.0f);
	return embedTransformDiagInertia(bodyI, q);
}

__device__ __forceinline__ PxMat33 embedComputeWorldSqrtInertia(const PxVec3& invInertia, const PxQuat& q)
{
	const PxVec3 sqrtInv(
		invInertia.x > 0.0f ? sqrtf(invInertia.x) : 0.0f,
		invInertia.y > 0.0f ? sqrtf(invInertia.y) : 0.0f,
		invInertia.z > 0.0f ? sqrtf(invInertia.z) : 0.0f);
	const PxVec3 sqrtBodyI(
		sqrtInv.x > 0.0f ? (1.0f / sqrtInv.x) : 0.0f,
		sqrtInv.y > 0.0f ? (1.0f / sqrtInv.y) : 0.0f,
		sqrtInv.z > 0.0f ? (1.0f / sqrtInv.z) : 0.0f);
	return embedTransformDiagInertia(sqrtBodyI, q);
}

__device__ __forceinline__ PxVec3 embedRotationChartGradient(
	const PxQuat& reference, const PxQuat& candidate, const PxVec3& covector)
{
	return Dy::avbdRotationChartGradient(reference, candidate, covector);
}

__device__ __forceinline__ PxReal embedFiniteSpringResidual(
	PxReal stiffness, PxReal dampingOverDt, PxReal current, PxReal initial, PxReal targetStep)
{
	return Dy::avbdFiniteSpringResidual<PxReal>(stiffness, dampingOverDt, current, initial, targetStep);
}

__device__ __forceinline__ PxReal embedEvalRowC(
	const GeneralJointRows& jr, const EmbeddedJointExtra& ex, const Work& w, PxU32 r,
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

	PxReal posC = jr.C[r];
	if (!(w.flags & eWORK_STATIC_A))
	{
		const PxTransform tA = getPose(bA);
		posC += jr.jLinA[r].dot(tA.p - jr.pLinA);
		posC += jr.jAngA[r].dot(avbdQuatDeltaApply(jr.qLinA, tA.q));
	}
	if (!(w.flags & eWORK_STATIC_B))
	{
		const PxTransform tB = getPose(bB);
		posC += jr.jLinB[r].dot(tB.p - jr.pLinB);
		posC += jr.jAngB[r].dot(avbdQuatDeltaApply(jr.qLinB, tB.q));
	}

	if (flags & eGEN_ROW_DRIVE)
	{
		const PxReal total = jr.driveK[r] + jr.driveDOverDt[r];
		if (!(total > 0.0f))
			return 0.0f;
		if (ex.finiteSpring && ex.startC0Valid[r])
		{
			return embedFiniteSpringResidual(jr.driveK[r], jr.driveDOverDt[r],
				posC, ex.startC0[r], jr.driveVelTarget[r]);
		}
		PxReal velC = -jr.driveVelTarget[r];
		if (!(w.flags & eWORK_STATIC_A))
		{
			const PxTransform tA = getPose(bA);
			const AvbdGpuBodyCold& bcA = bodiesCold[bA];
			velC += jr.jLinA[r].dot(tA.p - bcA.startPose.p);
			velC += jr.jAngA[r].dot(avbdQuatDeltaApply(bcA.startPose.q, tA.q));
		}
		if (!(w.flags & eWORK_STATIC_B))
		{
			const PxTransform tB = getPose(bB);
			const AvbdGpuBodyCold& bcB = bodiesCold[bB];
			velC += jr.jLinB[r].dot(tB.p - bcB.startPose.p);
			velC += jr.jAngB[r].dot(avbdQuatDeltaApply(bcB.startPose.q, tB.q));
		}
		return (jr.driveK[r] * posC + jr.driveDOverDt[r] * velC) / total;
	}

	return posC;
}

__device__ __forceinline__ PxReal embedEvalRowCCached(
	const GeneralJointRows& jr, const EmbeddedJointExtra& ex, const Work& w, PxU32 r,
	const JointEvalCache& jc)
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
		if (ex.finiteSpring && ex.startC0Valid[r])
		{
			return embedFiniteSpringResidual(jr.driveK[r], jr.driveDOverDt[r],
				posC, ex.startC0[r], jr.driveVelTarget[r]);
		}
		PxReal velC = -jr.driveVelTarget[r];
		if (!(w.flags & eWORK_STATIC_A))
			velC += jr.jLinA[r].dot(jc.vPosA) + jr.jAngA[r].dot(jc.vRotA);
		if (!(w.flags & eWORK_STATIC_B))
			velC += jr.jLinB[r].dot(jc.vPosB) + jr.jAngB[r].dot(jc.vRotB);
		return (jr.driveK[r] * posC + jr.driveDOverDt[r] * velC) / total;
	}
	return posC;
}

__device__ __noinline__ bool embedRefreshJoint(
	const Program& p, const IterativeSolveDataAvbd& iter, PxU32 jid,
	bool initFromHistory, bool beginSubstep, PxReal h, PxReal totalDt, bool isPgsMode)
{
	const Work& w = p.work[jid];
	GeneralJointRows& jr = p.genRows[jid];
	EmbeddedJointExtra& ex = p.embedExtra[jid];
	if (w.flags & (eWORK_DISABLED | eWORK_HYBRID_SKIP))
	{
		jr.numRows = 0u;
		return true;
	}

	const PxU32 bA = w.solver[0];
	const PxU32 bB = w.solver[1];
	const PxReal invH = (h > 0.0f) ? (1.0f / h) : 0.0f;
	const PxReal invTotalDt = (totalDt > 0.0f) ? (1.0f / totalDt) : 0.0f;
	const bool hasHistSlot = (p.history != NULL) && (w.wb < p.historySlots);

	// CPU-prepped non-D6 rigid joints (Fixed, Revolute, Spherical, Prismatic, Distance, Gear, custom):
	// Rows were linearized once on host at frame-start poses and uploaded to constraintRows.
	// 3-axis bilateral point-anchor rows (Fixed/Revolute/Spherical linear locks) are upgraded to
	// exact nonlinear anchor evaluation and live lever-arm refresh every sweep so large rotations
	// stay drift-free across all TGS substeps and sweeps.
	if (w.flags & eWORK_CPU_PREPPED)
	{
		const PxgConstraintData& cd = p.pre->constraintData[w.slot];
		const Px1DConstraint* PX_RESTRICT srcRows = p.pre->constraintRows;
		const uint4 meta = cd.mNumRows_Flags_StartIndex;
		const PxU32 nbRows = PxMin(meta.x, kMaxGenRowsPerJoint);
		const PxU32 rowStart = meta.z;

		if (!initFromHistory)
		{
			if (jr.jointFlags & eGEN_JOINT_POINT_LOCK)
			{
				const AvbdGpuLivePose lpA = iter.livePoses[bA];
				const AvbdGpuLivePose lpB = iter.livePoses[bB];
				const PxTransform poseA = (w.flags & eWORK_STATIC_A) ? PxTransform(PxIdentity) : PxTransform(lpA.p, lpA.q);
				const PxTransform poseB = (w.flags & eWORK_STATIC_B) ? PxTransform(PxIdentity) : PxTransform(lpB.p, lpB.q);
				const PxVec3 armA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : poseA.q.rotate(jr.pointLocalA);
				const PxVec3 armB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : poseB.q.rotate(jr.pointLocalB);
				const PxVec3 pA = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : (poseA.p + armA);
				const PxVec3 pB = (w.flags & eWORK_STATIC_B) ? jr.pointLocalB : (poseB.p + armB);
				const PxVec3 diff = pA - pB;
				jr.body0WorldOffset = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : armA;
				ex.armWorldA = armA;
				ex.armWorldB = armB;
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
			}
			for (PxU32 r = 0u; r < jr.numRows && r < nbRows; ++r)
			{
				const Px1DConstraint& c1d = srcRows[rowStart + r];
				if (jr.rowFlags[r] & eGEN_ROW_DRIVE)
				{
					const PxReal k = PxMax(c1d.mods.spring.stiffness, 0.0f);
					const PxReal dOverH = PxMax(c1d.mods.spring.damping, 0.0f) * invH;
					jr.driveK[r] = k;
					jr.driveDOverDt[r] = dOverH;
					jr.driveVelTarget[r] = c1d.velocityTarget * h;
					jr.rho[r] = k + dOverH;
					if (ex.finiteSpring && (beginSubstep || !ex.startC0Valid[r]))
					{
						PxReal posC = jr.C[r];
						if (!(w.flags & eWORK_STATIC_A))
						{
							const AvbdGpuLivePose lpA = iter.livePoses[bA];
							posC += jr.jLinA[r].dot(lpA.p - jr.pLinA);
							posC += jr.jAngA[r].dot(avbdQuatDeltaApply(jr.qLinA, lpA.q));
						}
						if (!(w.flags & eWORK_STATIC_B))
						{
							const AvbdGpuLivePose lpB = iter.livePoses[bB];
							posC += jr.jLinB[r].dot(lpB.p - jr.pLinB);
							posC += jr.jAngB[r].dot(avbdQuatDeltaApply(jr.qLinB, lpB.q));
						}
						ex.startC0[r] = posC;
						ex.startC0Valid[r] = 1u;
					}
				}
			}
			if (beginSubstep)
				finalizeGeneralJointCache(jr, w, iter.bodiesCold);
			return true;
		}

		const PxTransform startA = (w.flags & eWORK_STATIC_A) ? PxTransform(PxIdentity) : p.embedBodies[bA].frameStartPose;
		const PxTransform startB = (w.flags & eWORK_STATIC_B) ? PxTransform(PxIdentity) : p.embedBodies[bB].frameStartPose;
		const PxVec3 rAWorld(cd.mRaWorld_linBreakForceW.x, cd.mRaWorld_linBreakForceW.y, cd.mRaWorld_linBreakForceW.z);
		const PxVec3 rBWorld(cd.mRbWorld_angBreakForceW.x, cd.mRbWorld_angBreakForceW.y, cd.mRbWorld_angBreakForceW.z);
		const PxVec3 localA = (w.flags & eWORK_STATIC_A) ? rAWorld : startA.q.rotateInv(rAWorld);
		const PxVec3 localB = (w.flags & eWORK_STATIC_B) ? rBWorld : startB.q.rotateInv(rBWorld);
		const PxVec3 startPA = (w.flags & eWORK_STATIC_A) ? localA : (startA.p + rAWorld);
		const PxVec3 startPB = (w.flags & eWORK_STATIC_B) ? localB : (startB.p + rBWorld);
		const PxVec3 startDiff = startPA - startPB;
		const PxReal angTolA = 1.0e-3f * (1.0f + rAWorld.magnitude());
		const PxReal angTolB = 1.0e-3f * (1.0f + rBWorld.magnitude());
		const PxReal errTol = 1.0e-3f * (1.0f + startDiff.magnitude());

		jr.pLinA = startA.p;
		jr.qLinA = startA.q;
		jr.pLinB = startB.p;
		jr.qLinB = startB.q;
		jr.pointLocalA = localA;
		jr.pointLocalB = localB;
		jr.body0WorldOffset = rAWorld;
		ex.armWorldA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : rAWorld;
		ex.armWorldB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : rBWorld;
		jr.numRows = nbRows;

		bool finiteSprings = (nbRows > 0u);
		for (PxU32 r = 0u; r < nbRows; ++r)
		{
			const Px1DConstraint& c1d = srcRows[rowStart + r];
			finiteSprings &= ((c1d.flags & Px1DConstraintFlag::eSPRING) != 0) &&
				(c1d.mods.spring.stiffness > 0.0f) &&
				(c1d.minImpulse < 0.0f) && (c1d.maxImpulse > 0.0f);
		}
		ex.finiteSpring = finiteSprings ? 1u : 0u;

		const PxU32 nodeA = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
		const PxU32 nodeB = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
		bool canWarm = false;
		if (hasHistSlot)
		{
			const History& hist = p.history[w.wb];
			canWarm = (hist.wb == w.wb) && (hist.revision == p.revision) && (hist.numRows == nbRows) &&
				(hist.node[0] == nodeA) && (hist.node[1] == nodeB);
		}

		PxU32 pointLockMask = 0u;
		PxU32 pointLockCount = 0u;
		PxVec3 pointLockAxes[3];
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

			PxReal lam = 0.0f;
			PxReal rho = AVBD_EMBED_GPU_RHO_INIT;
			ex.accumLambda[r] = 0.0f;
			ex.prevDriveForce[r] = 0.0f;
			ex.driveBaseForce[r] = 0.0f;
			ex.startC0[r] = c1d.geometricError;
			ex.startC0Valid[r] = finiteSprings ? 1u : 0u;

			if (c1d.flags & Px1DConstraintFlag::eSPRING)
			{
				rFlags |= eGEN_ROW_DRIVE;
				const PxReal k = PxMax(c1d.mods.spring.stiffness, 0.0f);
				const PxReal dOverH = PxMax(c1d.mods.spring.damping, 0.0f) * invH;
				jr.driveK[r] = k;
				jr.driveDOverDt[r] = dOverH;
				jr.driveVelTarget[r] = c1d.velocityTarget * h;
				if (c1d.flags & Px1DConstraintFlag::eACCELERATION_SPRING)
					rFlags |= eGEN_ROW_ACCEL_DRIVE;
				if (!(c1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT))
				{
					maxL = PxMin(maxL, 0.0f);
					rFlags |= eGEN_ROW_UNILATERAL;
				}
				else if (!(w.flags & eWORK_DRIVE_LIMITS_ARE_FORCES) && invTotalDt > 0.0f)
				{
					minL *= invTotalDt;
					maxL *= invTotalDt;
				}
				rho = k + dOverH;
				if (!(rho > 0.0f))
					rFlags &= ~PxU8(eGEN_ROW_ACTIVE);
			}
			else
			{
				jr.driveK[r] = 0.0f;
				jr.driveDOverDt[r] = 0.0f;
				jr.driveVelTarget[r] = 0.0f;
				if (canWarm)
				{
					const History& hist = p.history[w.wb];
					// Do not warm-start hard-row lambda across frames without C0 stabilization
					// (prevents integral-windup energy pumping under high mass ratios in TGS and PGS); keep rho warm.
					lam = 0.0f;
					rho = PxClamp(hist.rho[r] * AVBD_EMBED_GPU_GAMMA, AVBD_EMBED_GPU_RHO_INIT, AVBD_EMBED_GPU_RHO_MAX);
				}
				lam = PxClamp(lam, minL, maxL);

				if (!(rFlags & eGEN_ROW_UNILATERAL) &&
					c1d.velocityTarget == 0.0f &&
					PxAbs(c1d.linear0.magnitudeSquared() - 1.0f) < 1.0e-3f &&
					(c1d.linear0 - c1d.linear1).magnitudeSquared() < 1.0e-6f)
				{
					const bool okA = (w.flags & eWORK_STATIC_A) ||
						((c1d.angular0 - rAWorld.cross(c1d.linear0)).magnitude() <= angTolA);
					const bool okB = (w.flags & eWORK_STATIC_B) ||
						((c1d.angular1 - rBWorld.cross(c1d.linear1)).magnitude() <= angTolB);
					if (okA && okB && PxAbs(c1d.geometricError - c1d.linear0.dot(startDiff)) <= errTol)
					{
						if (pointLockCount < 3u)
							pointLockAxes[pointLockCount] = c1d.linear0;
						++pointLockCount;
						pointLockMask |= (1u << r);
					}
				}
			}

			ex.origMinLambda[r] = minL;
			ex.origMaxLambda[r] = maxL;
			jr.minLambda[r] = minL;
			jr.maxLambda[r] = maxL;
			jr.lambda[r] = lam;
			jr.rho[r] = rho;
			jr.rowFlags[r] = rFlags;

			if (!jr.jLinA[r].isFinite() || !jr.jAngA[r].isFinite() ||
				!jr.jLinB[r].isFinite() || !jr.jAngB[r].isFinite() || !PxIsFinite(jr.C[r]))
				return false;
		}

		// Upgrade to exact nonlinear 3D anchor evaluation only when all 3 orthonormal
		// linear lock axes are present (Spherical/Revolute/Fixed), so sliding joints
		// (Prismatic/Distance) never project a non-zero sliding offset onto frozen axes.
		if (pointLockCount == 3u &&
			PxAbs(pointLockAxes[0].dot(pointLockAxes[1])) < 1.0e-2f &&
			PxAbs(pointLockAxes[0].dot(pointLockAxes[2])) < 1.0e-2f &&
			PxAbs(pointLockAxes[1].dot(pointLockAxes[2])) < 1.0e-2f)
		{
			for (PxU32 r = 0u; r < nbRows; ++r)
			{
				if (pointLockMask & (1u << r))
					jr.rowFlags[r] |= eGEN_ROW_POINT_LOCK;
			}
		}
		finalizeGeneralJointCache(jr, w, iter.bodiesCold);
		return true;
	}

	// GPU-prepped D6 rigid joint.
	const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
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

	// Always take the fast exact spherical point-lock path (bypasses heavy D6JointSolverPrep and stack arrays).
	// Adaptive AVBD_EMBED_GPU_RHO_INIT is already used here so mixed mechanisms never stall Gauss-Seidel.
	if (w.flags & eWORK_POINT_LOCK)
	{
		const PxU32 nodeA = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
		const PxU32 nodeB = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
		bool warm = false;
		if (initFromHistory && hasHistSlot)
		{
			const History& hist = p.history[w.wb];
			warm = (hist.mask == j.locked) && (hist.revision == p.revision) &&
				(hist.wb == w.wb) && (hist.numRows == 3u) &&
				(hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
				(hist.anchor[0].p == j.c2b[0].p) && (hist.anchor[0].q == j.c2b[0].q) &&
				(hist.anchor[1].p == j.c2b[1].p) && (hist.anchor[1].q == j.c2b[1].q);
		}

		jr.pointLocalA = j.c2b[0].p;
		jr.pointLocalB = j.c2b[1].p;
		const PxVec3 armA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : poseA.q.rotate(jr.pointLocalA);
		const PxVec3 armB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : poseB.q.rotate(jr.pointLocalB);
		const PxVec3 pA = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : (poseA.p + armA);
		const PxVec3 pB = (w.flags & eWORK_STATIC_B) ? jr.pointLocalB : (poseB.p + armB);
		const PxVec3 diff = pA - pB;
		jr.body0WorldOffset = (w.flags & eWORK_STATIC_A) ? jr.pointLocalA : armA;
		ex.armWorldA = armA;
		ex.armWorldB = armB;
		jr.numRows = 3u;
		ex.finiteSpring = 0u;

		for (PxU32 r = 0u; r < 3u; ++r)
		{
			const PxVec3 axis(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
			jr.jLinA[r] = axis;
			jr.jLinB[r] = -axis;
			jr.jAngA[r] = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : armA.cross(axis);
			jr.jAngB[r] = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : armB.cross(-axis);
			jr.C[r] = diff[r];
			jr.C0[r] = diff[r];
			ex.origMinLambda[r] = -PX_MAX_F32;
			ex.origMaxLambda[r] = PX_MAX_F32;
			jr.minLambda[r] = -PX_MAX_F32;
			jr.maxLambda[r] = PX_MAX_F32;
			jr.driveK[r] = 0.0f;
			jr.driveDOverDt[r] = 0.0f;
			jr.driveVelTarget[r] = 0.0f;
			jr.rowFlags[r] = eGEN_ROW_ACTIVE | eGEN_ROW_POINT_LOCK | eGEN_ROW_OUTPUT_FORCE;
			if (initFromHistory)
			{
				jr.lambda[r] = 0.0f;
				jr.rho[r] = warm
					? PxClamp(p.history[w.wb].rho[r] * AVBD_EMBED_GPU_GAMMA, AVBD_EMBED_GPU_RHO_INIT, AVBD_EMBED_GPU_RHO_MAX)
					: AVBD_EMBED_GPU_RHO_INIT;
				ex.accumLambda[r] = 0.0f;
				ex.prevDriveForce[r] = 0.0f;
				ex.driveBaseForce[r] = 0.0f;
			}
			if (!PxIsFinite(jr.C[r]))
				return false;
		}
		finalizeGeneralJointCache(jr, w, iter.bodiesCold);
		return true;
	}

	// Snapshot previous row state before overwriting so row-signature matching preserves
	// multipliers, adaptive rho, PGS accumLambda, driveBaseForce, and finite-spring startC0.
	const PxU32 oldNbRows = initFromHistory ? 0u : jr.numRows;
	PxVec3 oldJLinA[kMaxGenRowsPerJoint];
	PxVec3 oldJAngA[kMaxGenRowsPerJoint];
	PxReal oldLam[kMaxGenRowsPerJoint];
	PxReal oldRho[kMaxGenRowsPerJoint];
	PxReal oldAccum[kMaxGenRowsPerJoint];
	PxReal oldPrevDrive[kMaxGenRowsPerJoint];
	PxReal oldDriveBase[kMaxGenRowsPerJoint];
	PxReal oldStartC0[kMaxGenRowsPerJoint];
	PxU8 oldRowFlags[kMaxGenRowsPerJoint];
	PxU8 oldStartC0Valid[kMaxGenRowsPerJoint];
	PxU8 oldUsed[kMaxGenRowsPerJoint];

	for (PxU32 r = 0u; r < oldNbRows; ++r)
	{
		oldJLinA[r] = jr.jLinA[r];
		oldJAngA[r] = jr.jAngA[r];
		oldLam[r] = jr.lambda[r];
		oldRho[r] = jr.rho[r];
		oldAccum[r] = ex.accumLambda[r];
		oldPrevDrive[r] = ex.prevDriveForce[r];
		oldDriveBase[r] = ex.driveBaseForce[r];
		oldStartC0[r] = ex.startC0[r];
		oldRowFlags[r] = jr.rowFlags[r];
		oldStartC0Valid[r] = ex.startC0Valid[r];
		oldUsed[r] = 0u;
	}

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
	ex.armWorldA = (w.flags & eWORK_STATIC_A) ? PxVec3(0.0f) : (cA2w - poseA.p);
	ex.armWorldB = (w.flags & eWORK_STATIC_B) ? PxVec3(0.0f) : (cB2w - poseB.p);
	jr.numRows = nbRows;

	bool finiteSprings = (nbRows > 0u);
	for (PxU32 r = 0u; r < nbRows; ++r)
	{
		finiteSprings &= ((rows1d[r].flags & Px1DConstraintFlag::eSPRING) != 0) &&
			(rows1d[r].mods.spring.stiffness > 0.0f) &&
			(rows1d[r].minImpulse < 0.0f) && (rows1d[r].maxImpulse > 0.0f);
	}
	ex.finiteSpring = finiteSprings ? 1u : 0u;

	// History warm-start metadata (used only when initFromHistory == true).
	bool canHistWarm = false;
	PxU32 histCount = 0u;
	if (initFromHistory && hasHistSlot)
	{
		const History& hist = p.history[w.wb];
		const PxU32 nodeA = (w.flags & eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
		const PxU32 nodeB = (w.flags & eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
		canHistWarm = (hist.mask == j.locked) && (hist.revision == p.revision) && (hist.wb == w.wb) &&
			(hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
			(hist.anchor[0].p == j.c2b[0].p) && (hist.anchor[0].q == j.c2b[0].q) &&
			(hist.anchor[1].p == j.c2b[1].p) && (hist.anchor[1].q == j.c2b[1].q);
		histCount = hist.numRows;
	}
	const PxU32 lockedCount = PxU32(__popc(j.locked & 0x3fu));
	const bool histExact = canHistWarm && (histCount == nbRows);
	const bool histTail = canHistWarm && !histExact && (lockedCount > 0u) && (histCount >= lockedCount) && (nbRows >= lockedCount);

	const bool exactCountMatch = (!initFromHistory) && (nbRows == oldNbRows);
	const PxU8 kindMask = PxU8(eGEN_ROW_DRIVE | eGEN_ROW_UNILATERAL);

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
		const bool isDrive = (c1d.flags & Px1DConstraintFlag::eSPRING) != 0;
		bool isUnilateral = (c1d.minImpulse >= 0.0f && c1d.maxImpulse > 0.0f) ||
			(!isDrive && c1d.minImpulse < 0.0f && c1d.maxImpulse <= 0.0f);
		if (isDrive && !(c1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT))
		{
			maxL = PxMin(maxL, 0.0f);
			isUnilateral = true;
		}

		PxU8 rFlags = eGEN_ROW_ACTIVE;
		if (isDrive)
			rFlags |= eGEN_ROW_DRIVE;
		if (isUnilateral)
			rFlags |= eGEN_ROW_UNILATERAL;
		if (c1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE)
			rFlags |= eGEN_ROW_OUTPUT_FORCE;

		PxU32 matchIdx = PX_MAX_U32;
		if (!initFromHistory && oldNbRows > 0u)
		{
			const PxU8 newKind = rFlags & kindMask;
			if (exactCountMatch && !oldUsed[r] && ((oldRowFlags[r] & kindMask) == newKind))
			{
				matchIdx = r;
			}
			else
			{
				const PxReal newNormSq = jr.jLinA[r].magnitudeSquared() + jr.jAngA[r].magnitudeSquared();
				PxReal bestScore = 0.85f;
				for (PxU32 k = 0u; k < oldNbRows; ++k)
				{
					if (oldUsed[k] || ((oldRowFlags[k] & kindMask) != newKind))
						continue;
					const PxReal oldNormSq = oldJLinA[k].magnitudeSquared() + oldJAngA[k].magnitudeSquared();
					if (newNormSq > 1.0e-12f && oldNormSq > 1.0e-12f)
					{
						const PxReal cosSim = (jr.jLinA[r].dot(oldJLinA[k]) + jr.jAngA[r].dot(oldJAngA[k])) /
							sqrtf(newNormSq * oldNormSq);
						if (cosSim > bestScore)
						{
							bestScore = cosSim;
							matchIdx = k;
						}
					}
				}
			}
			if (matchIdx != PX_MAX_U32)
				oldUsed[matchIdx] = 1u;
		}

		PxReal lam = 0.0f;
		PxReal rho = AVBD_EMBED_GPU_RHO_INIT;
		if (isDrive)
		{
			const PxReal k = PxMax(c1d.mods.spring.stiffness, 0.0f);
			const PxReal dOverH = PxMax(c1d.mods.spring.damping, 0.0f) * invH;
			jr.driveK[r] = k;
			jr.driveDOverDt[r] = dOverH;
			jr.driveVelTarget[r] = c1d.velocityTarget * h;
			if (c1d.flags & Px1DConstraintFlag::eACCELERATION_SPRING)
				rFlags |= eGEN_ROW_ACCEL_DRIVE;
			if ((c1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT) &&
				!(w.flags & eWORK_DRIVE_LIMITS_ARE_FORCES) && invTotalDt > 0.0f)
			{
				minL *= invTotalDt;
				maxL *= invTotalDt;
			}
			ex.origMinLambda[r] = minL;
			ex.origMaxLambda[r] = maxL;
			jr.minLambda[r] = minL;
			jr.maxLambda[r] = maxL;
			lam = 0.0f;
			rho = k + dOverH;
			if (!(rho > 0.0f))
				rFlags &= ~PxU8(eGEN_ROW_ACTIVE);
			ex.accumLambda[r] = 0.0f;
			ex.prevDriveForce[r] = (matchIdx != PX_MAX_U32) ? oldPrevDrive[matchIdx] : 0.0f;
			ex.driveBaseForce[r] = (matchIdx != PX_MAX_U32) ? oldDriveBase[matchIdx] : 0.0f;
			if (finiteSprings)
			{
				if (beginSubstep || matchIdx == PX_MAX_U32 || !oldStartC0Valid[matchIdx])
				{
					ex.startC0[r] = c1d.geometricError;
					ex.startC0Valid[r] = 1u;
				}
				else
				{
					ex.startC0[r] = oldStartC0[matchIdx];
					ex.startC0Valid[r] = 1u;
				}
			}
			else
			{
				ex.startC0[r] = 0.0f;
				ex.startC0Valid[r] = 0u;
			}
		}
		else
		{
			jr.driveK[r] = 0.0f;
			jr.driveDOverDt[r] = 0.0f;
			jr.driveVelTarget[r] = 0.0f;
			ex.origMinLambda[r] = minL;
			ex.origMaxLambda[r] = maxL;
			ex.prevDriveForce[r] = 0.0f;
			ex.driveBaseForce[r] = 0.0f;
			ex.startC0[r] = 0.0f;
			ex.startC0Valid[r] = 0u;

			if (initFromHistory)
			{
				ex.accumLambda[r] = 0.0f;
				if (histExact)
				{
					const History& hist = p.history[w.wb];
					lam = 0.0f;
					rho = PxClamp(hist.rho[r] * AVBD_EMBED_GPU_GAMMA, AVBD_EMBED_GPU_RHO_INIT, AVBD_EMBED_GPU_RHO_MAX);
				}
				else if (histTail && r >= (nbRows - lockedCount))
				{
					const History& hist = p.history[w.wb];
					const PxU32 oldIdx = (histCount - lockedCount) + (r - (nbRows - lockedCount));
					lam = 0.0f;
					rho = PxClamp(hist.rho[oldIdx] * AVBD_EMBED_GPU_GAMMA, AVBD_EMBED_GPU_RHO_INIT, AVBD_EMBED_GPU_RHO_MAX);
				}
				jr.minLambda[r] = minL;
				jr.maxLambda[r] = maxL;
				lam = PxClamp(lam, minL, maxL);
			}
			else if (matchIdx != PX_MAX_U32)
			{
				const PxReal acc = oldAccum[matchIdx];
				ex.accumLambda[r] = acc;
				if (isPgsMode)
				{
					jr.minLambda[r] = (minL <= -PX_MAX_F32 * 0.5f) ? minL : (minL - acc);
					jr.maxLambda[r] = (maxL >= PX_MAX_F32 * 0.5f) ? maxL : (maxL - acc);
				}
				else
				{
					jr.minLambda[r] = minL;
					jr.maxLambda[r] = maxL;
				}
				lam = PxClamp(oldLam[matchIdx], jr.minLambda[r], jr.maxLambda[r]);
				rho = PxClamp(oldRho[matchIdx], AVBD_EMBED_GPU_RHO_INIT, AVBD_EMBED_GPU_RHO_MAX);
			}
			else
			{
				ex.accumLambda[r] = 0.0f;
				jr.minLambda[r] = minL;
				jr.maxLambda[r] = maxL;
				lam = 0.0f;
				rho = AVBD_EMBED_GPU_RHO_INIT;
			}
		}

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

__device__ __forceinline__ PxReal embedEvalBodyScalarEnergy(
	const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, PxU32 jBegin, PxU32 jEnd,
	const AvbdGpuBodyPrimal& bp, const PxMat33& inertiaF, const PxQuat& qTargetF,
	const PxTransform& cand, const AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2)
{
	const PxVec3 dp = cand.p - bp.target;
	PxReal energy = 0.5f * bp.massInvH2 * dp.magnitudeSquared() +
		avbdRotationInertialPotential<PxReal>(qTargetF, cand.q, inertiaF).energy;

	for (PxU32 slot = jBegin; slot < jEnd; ++slot)
	{
		const PxU32 jid = p.genBodyJointIds[slot];
		const Work& w = p.work[jid];
		const GeneralJointRows& jr = p.genRows[jid];
		const EmbeddedJointExtra& ex = p.embedExtra[jid];
		const bool isA = (w.solver[0] == b);
		const PxReal scale = isA ? w.invMassScale[0] : w.invMassScale[2];
		if (!(scale > 0.0f) || jr.numRows == 0u)
			continue;
		JointEvalCache jc;
		buildJointEvalCache(jr, w, poses, iter.bodiesCold, b, &cand, (ex.finiteSpring == 0u), false, jc);
		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			const PxU8 rFlags = jr.rowFlags[r];
			if (!(rFlags & eGEN_ROW_ACTIVE))
				continue;
			const PxReal C = embedEvalRowCCached(jr, ex, w, r, jc);
			if (rFlags & eGEN_ROW_DRIVE)
			{
				const PxReal drivePen = generalDrivePenaltyCached(jr, r);
				if (drivePen > 0.0f)
				{
					energy += scale * (avbdBoundedRowEnergyFloat(C, drivePen, 0.0f,
						jr.minLambda[r], jr.maxLambda[r]) - ex.driveBaseForce[r] * C);
				}
			}
			else
			{
				const PxReal hardPen = generalHardJointPenaltyCached(false, jr.rho[r],
					jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2);
				energy += scale * avbdBoundedRowEnergyFloat(C, hardPen, jr.lambda[r],
					jr.minLambda[r], jr.maxLambda[r]);
			}
		}
	}
	return energy;
}

__device__ __noinline__ bool embedSolveBodyPrimal(
	const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 b, AvbdGpuLivePose* PX_RESTRICT poses, PxReal invH2, PxReal checkTol = 0.0f, bool doLineSearch = true)
{
	const AvbdGpuLivePose lp = poses[b];
	if (!lp.isDynamic)
		return true;

	const PxU32 jBegin = p.genBodyJointOffsets[b];
	const PxU32 jEnd = p.genBodyJointOffsets[b + 1u];
	if (jBegin == jEnd)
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

	bool scalarObjective = doLineSearch;
	bool anyNonlinearOrBound = false;
	PxReal initialEnergy = doLineSearch ? (0.5f * massInvH2F * dp0.magnitudeSquared() + rotation.energy) : 0.0f;

	for (PxU32 slot = jBegin; slot < jEnd; ++slot)
	{
		const PxU32 jid = p.genBodyJointIds[slot];
		const Work& w = p.work[jid];
		const GeneralJointRows& jr = p.genRows[jid];
		const EmbeddedJointExtra& ex = p.embedExtra[jid];
		const bool isA = (w.solver[0] == b);
		const PxReal linScale = isA ? w.invMassScale[0] : w.invMassScale[2];
		const PxReal angScale = isA ? w.invMassScale[1] : w.invMassScale[3];
		if ((linScale <= 0.0f && angScale <= 0.0f) || jr.numRows == 0u)
			continue;
		if (linScale != angScale)
			scalarObjective = false;
		const PxReal crossScale = (linScale == angScale) ? linScale : sqrtf(linScale * angScale);

		const PxReal rhsPrev0 = rhs[0], rhsPrev1 = rhs[1], rhsPrev2 = rhs[2];
		JointEvalCache jc;
		buildJointEvalCache(jr, w, poses, iter.bodiesCold, b, &pose, (ex.finiteSpring == 0u), true, jc);
		const PxReal qErrW = jc.qErrSelf.w;
		const PxVec3 qErrV = jc.qErrSelf.getImaginaryPart();

		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			const PxU8 rFlags = jr.rowFlags[r];
			if (!(rFlags & eGEN_ROW_ACTIVE))
				continue;

			const PxVec3 jLin = isA ? jr.jLinA[r] : jr.jLinB[r];
			PxVec3 jAng;
			if (rFlags & eGEN_ROW_POINT_LOCK)
			{
				jAng = jc.selfArm.cross(jLin);
			}
			else
			{
				const PxVec3 rawJAng = isA ? jr.jAngA[r] : jr.jAngB[r];
				jAng = rawJAng * qErrW + qErrV.cross(rawJAng);
			}

			const PxReal C = embedEvalRowCCached(jr, ex, w, r, jc);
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
				if ((rFlags & eGEN_ROW_UNILATERAL) || raw < minL || raw > maxL)
					anyNonlinearOrBound = true;
				f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
				pen = (raw >= minL && raw <= maxL) ? drivePen : 0.0f;
				if (scalarObjective)
					initialEnergy += linScale * (avbdBoundedRowEnergyFloat(C, drivePen, 0.0f, minL, maxL) - ex.driveBaseForce[r] * C);
				f -= ex.driveBaseForce[r];
			}
			else
			{
				const PxReal hardPen = generalHardJointPenaltyCached(false, jr.rho[r],
					jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2);
				const PxReal raw = jr.lambda[r] + hardPen * C;
				const PxReal minL = jr.minLambda[r];
				const PxReal maxL = jr.maxLambda[r];
				if ((rFlags & eGEN_ROW_UNILATERAL) || raw < minL || raw > maxL)
					anyNonlinearOrBound = true;
				f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
				pen = (raw >= minL && raw <= maxL) ? hardPen : 0.0f;
				if (scalarObjective)
					initialEnergy += linScale * avbdBoundedRowEnergyFloat(C, hardPen, jr.lambda[r], minL, maxL);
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

		if (angScale > 0.0f && linScale > 0.0f)
		{
			const PxReal fScale = angScale / linScale;
			const PxVec3 armW = (jr.jointFlags & eGEN_JOINT_POINT_LOCK) ? jc.selfArm : (isA ? ex.armWorldA : ex.armWorldB);
			Dy::avbdAddGeometricStiffness3x3<PxReal>(
				(rhsPrev0 - rhs[0]) * fScale,
				(rhsPrev1 - rhs[1]) * fScale,
				(rhsPrev2 - rhs[2]) * fScale,
				armW.x, armW.y, armW.z,
				h[symIdx(3, 3)], h[symIdx(3, 4)], h[symIdx(3, 5)],
				h[symIdx(4, 4)], h[symIdx(4, 5)], h[symIdx(5, 5)]);
		}
	}

	const PxReal grad[6] = { -rhs[0], -rhs[1], -rhs[2], -rhs[3], -rhs[4], -rhs[5] };
	PxReal x[6];
	if (!avbdGeneralLdlt6Float(h, rhs, bp.lockFlags, x))
		return false;

	PxVec3 dp(x[0], x[1], x[2]);
	PxVec3 dth(x[3], x[4], x[5]);
	const PxReal angMag = dth.magnitude();
	const PxReal linMag = dp.magnitude();
	PxReal stepSc = 1.0f;
	if (angMag > AVBD_EMBED_GPU_MAX_ROT_STEP)
		stepSc = PxMin(stepSc, AVBD_EMBED_GPU_MAX_ROT_STEP / angMag);
	const PxReal maxLin = AVBD_EMBED_GPU_MAX_LIN_STEP * PxMax(iter.lengthScale, 1.0e-3f);
	if (linMag > maxLin)
		stepSc = PxMin(stepSc, maxLin / linMag);
	if (stepSc < 1.0f)
	{
		dp *= stepSc;
		dth *= stepSc;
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
				const PxReal trialEnergy = embedEvalBodyScalarEnergy(p, iter, b, jBegin, jEnd,
					bp, inertiaF, qTargetF, cand, poses, invH2);
				if (PxIsFinite(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
				{
					if (checkTol > 0.0f)
					{
						if (accDp.magnitude() > checkTol || accDth.magnitude() * iter.lengthScale > checkTol)
							atomicExch(&p.state->genStepConverged, 1u);
					}
					poses[b].p = cand.p;
					poses[b].q = cand.q;
					return true;
				}
			}
			fraction *= 0.5f;
		}
		return true;
	}

	const PxTransform origPose = pose;
	avbdApplyDelta(pose, dp, dth);
	if (!pose.isFinite())
		return false;
	if (checkTol > 0.0f)
	{
		const PxReal linStep = (pose.p - origPose.p).magnitude();
		const PxReal angStep = avbdGenAcceptedRotDisp(origPose.q, pose.q).magnitude() * iter.lengthScale;
		if (linStep > checkTol || angStep > checkTol)
			atomicExch(&p.state->genStepConverged, 1u);
	}
	poses[b].p = pose.p;
	poses[b].q = pose.q;
	return true;
}

__device__ __noinline__ bool embedUpdateJointDual(
	const Program& p, const IterativeSolveDataAvbd& iter, PxU32 jid, PxReal h, PxReal totalDt, bool isPgsMode)
{
	const Work& w = p.work[jid];
	GeneralJointRows& jr = p.genRows[jid];
	const EmbeddedJointExtra& ex = p.embedExtra[jid];
	if ((w.flags & (eWORK_DISABLED | eWORK_HYBRID_SKIP)) || jr.numRows == 0u)
		return true;

	const PxReal invH2 = (h > 0.0f) ? (1.0f / (h * h)) : 0.0f;
	const PxReal stepScale = (h > 0.0f && totalDt > h) ? (totalDt / h) : 1.0f;
	const PxReal baseBeta = isPgsMode ? AVBD_EMBED_GPU_BETA_PGS : AVBD_EMBED_GPU_BETA;
	const PxReal beta = (baseBeta / PxMax(iter.lengthScale, 1.0e-6f)) * stepScale;

	JointEvalCache jc;
	buildJointEvalCache(jr, w, iter.livePoses, iter.bodiesCold, PX_MAX_U32, NULL, false, false, jc);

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
		PxReal dualStep = jr.rho[r];
		(void)generalHardJointPenaltyCached(false, jr.rho[r],
			jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2, &dualStep);
		const PxReal C = embedEvalRowCCached(jr, ex, w, r, jc);
		const bool angRow = (jr.jLinA[r].magnitudeSquared() < 1.0e-12f && jr.jLinB[r].magnitudeSquared() < 1.0e-12f);
		const PxReal rowBeta = angRow ? (beta * AVBD_EMBED_GPU_BETA_ANG_SCALE) : beta;
		Dy::avbdUpdateHardRowDual(C, dualStep, jr.minLambda[r], jr.maxLambda[r], rowBeta, AVBD_EMBED_GPU_RHO_MAX, jr.lambda[r], jr.rho[r]);
		if (!PxIsFinite(jr.lambda[r]) || !PxIsFinite(jr.rho[r]))
			return false;
	}
	return true;
}

__device__ __forceinline__ PxU32 embedColorKey(PxU32 b, const PxU32* PX_RESTRICT jOff)
{
	const PxU32 deg = jOff[b + 1u] - jOff[b];
	PxU32 h = b * 0x9E3779B1u;
	h ^= h >> 16;
	h *= 0x85EBCA6Bu;
	h ^= h >> 13;
	return (PxMin(deg, 255u) << 24) | (h & 0x00FFFFFFu);
}

} // namespace nativeJoint
} // namespace physx

// ============================================================================
// Kernel 1: Frame preparation for GPU TGS / PGS embedded AVBD Block-GS.
// Scans active rigid joints, filters ONLY eFORCE_AVBD_SOLVER constraints,
// builds compact body incidence CSR + LDF graph coloring, and loads warm-start.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuEmbeddedPrepareCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT pPtr,
	const PxU32 isTGS,
	const PxU32 bodyOffset,
	const PxU32 numSolverBodies)
{
	const nativeJoint::Program& p = *pPtr;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 nbBlocks = gridDim.x;
	const PxReal h = isTGS ? sharedDesc->stepDt : sharedDesc->dt;
	const PxReal totalDt = sharedDesc->dt;

	if (tid == 0u)
	{
		*p.state = {};
		*iter.counters = {};
	}
	if (tid < nativeJoint::kMaxGenColors)
		p.genColorCounts[tid] = 0u;
	if (tid < nativeJoint::kMaxGenColorRounds)
		p.genColorRoundCounts[tid] = 0u;

	// Stage 0: Initialize per-body frame-start state from primary TGS/PGS solver buffers.
	for (PxU32 b = tid; b < numSolverBodies; b += stride)
	{
		p.bodyJointCount[b] = 0u;

		AvbdGpuLivePose lp = {};
		AvbdGpuBodyPrimal bp = {};
		AvbdGpuBodyCold bc = {};
		nativeJoint::EmbeddedBody eb = {};

		if (b == 0u)
		{
			eb.frameStartPose = PxTransform(PxIdentity);
			eb.isKinematic = 0u;
			eb.sqrtInertia0 = PxMat33(PxZero);
			bc.startPose = PxTransform(PxIdentity);
			bc.nodeIndex = PX_INVALID_NODE;
			bc.isDynamic = 0u;
			lp.p = PxVec3(0.0f);
			lp.q = PxQuat(PxIdentity);
			lp.isDynamic = 0u;
			bp.rotationTarget = PxQuat(PxIdentity);
		}
		else if (b < bodyOffset)
		{
			const PxgSolverBodyData& sd = solverCoreDesc->solverBodyDataPool[b];
			const PxTransform startPose = sd.body2World.getTransform();
			const PxVec3 kinLin(sd.initialLinVelXYZ_invMassW.x, sd.initialLinVelXYZ_invMassW.y, sd.initialLinVelXYZ_invMassW.z);
			const PxVec3 kinAng(sd.initialAngVelXYZ_penBiasClamp.x, sd.initialAngVelXYZ_penBiasClamp.y, sd.initialAngVelXYZ_penBiasClamp.z);
			eb.frameStartPose = startPose;
			eb.kinLinVel = kinLin;
			eb.kinAngVel = kinAng;
			eb.isKinematic = 1u;
			eb.sqrtInertia0 = PxMat33(PxZero);
			eb.savedP = startPose.p;
			eb.savedQ = startPose.q;
			bc.startPose = startPose;
			bc.nodeIndex = sd.islandNodeIndex.index();
			bc.isDynamic = 0u;
			lp.p = startPose.p;
			lp.q = startPose.q;
			lp.isDynamic = 0u;
			bp.target = startPose.p;
			bp.rotationTarget = startPose.q;
		}
		else
		{
			const PxgSolverBodyData& sd = solverCoreDesc->solverBodyDataPool[b];
			const PxU32 nodeIndex = sd.islandNodeIndex.index();
			const PxgBodySim& bodySim = solverCoreDesc->mBodySimBufferDeviceData[nodeIndex];
			const PxTransform startPose = sd.body2World.getTransform();
			const PxReal invMass = sd.initialLinVelXYZ_invMassW.w;
			const float4 invI4 = bodySim.inverseInertiaXYZ_contactReportThresholdW;
			const PxVec3 invInertia(invI4.x, invI4.y, invI4.z);
			const PxU32 lockFlags = bodySim.lockFlags;
			const PxU32 isDyn = (invMass > 0.0f) ? 1u : 0u;

			eb.frameStartPose = startPose;
			eb.isKinematic = 0u;
			eb.sqrtInertia0 = isDyn ? nativeJoint::embedComputeWorldSqrtInertia(invInertia, startPose.q) : PxMat33(PxZero);
			eb.savedP = startPose.p;
			eb.savedQ = startPose.q;

			bc.startPose = startPose;
			bc.invMass = invMass;
			bc.invInertia = invInertia;
			bc.lockFlags = lockFlags;
			bc.nodeIndex = nodeIndex;
			bc.isDynamic = isDyn;

			lp.p = startPose.p;
			lp.q = startPose.q;
			lp.isDynamic = isDyn;
			bp.target = startPose.p;
			bp.rotationTarget = startPose.q;
			bp.lockFlags = lockFlags;
		}

		p.embedBodies[b] = eb;
		iter.bodiesCold[b] = bc;
		iter.bodiesPrimal[b] = bp;
		iter.livePoses[b] = lp;
	}
	avbdGridSync();

	// Stage 1: Filter active rigid joints with PxConstraintFlag::eFORCE_AVBD_SOLVER.
	const PxgPrePrepDesc& pre = *p.pre;
	const PxU32 disabledMask = PxU32(PxConstraintFlag::eDISABLE_CONSTRAINT) | PxU32(PxConstraintFlag::eBROKEN);

	auto resolveRigidEndpoint = [&](const PxNodeIndex& node, PxU32 e, PxU32& bOut, bool& dynOut, PxU32& wFlags) -> bool
	{
		if (node.isStaticBody())
		{
			bOut = 0u;
			dynOut = false;
			wFlags |= e ? nativeJoint::eWORK_STATIC_B : nativeJoint::eWORK_STATIC_A;
			return true;
		}
		if (node.isArticulation())
			return false;
		if (node.index() >= p.nodes)
			return false;
		const PxU32 b = pre.solverBodyIndices[node.index()];
		if (b == 0u || b >= numSolverBodies)
			return false;
		bOut = b;
		dynOut = (iter.bodiesCold[b].isDynamic != 0u);
		if (!dynOut)
			wFlags |= e ? nativeJoint::eWORK_KIN_B : nativeJoint::eWORK_KIN_A;
		return true;
	};

	for (PxU32 id = tid; id < p.rigidJointCount; id += stride)
	{
		nativeJoint::Work& w = p.work[id];
		nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[id];
		ex.accumLinImpulse = PxVec3(0.0f);
		ex.accumAngImpulse = PxVec3(0.0f);
		ex.substep0NbRows = 0u;
		ex.substep0Captured = 0u;
		ex.finiteSpring = 0u;

		w.flags = nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP;
		w.solver[0] = 0u;
		w.solver[1] = 0u;
		w.wb = 0u;
		w.slot = 0u;
		w.locked = 0u;
		w.linBreakForce = PX_MAX_F32;
		w.angBreakForce = PX_MAX_F32;
		w.invMassScale[0] = w.invMassScale[1] = w.invMassScale[2] = w.invMassScale[3] = 1.0f;

		const PxU32 uid = pre.mConstraintUniqueIndices[id];
		if (uid >= p.edges)
			continue;
		const PxU32 slot = pre.mNpOutputIndices[uid];
		if (slot >= p.totalRigidJoints)
			continue;

		const bool isCpuPrepped = (slot >= pre.nbD6RigidJoints);
		if (isCpuPrepped)
		{
			const PxgConstraintData& cd = pre.constraintData[slot];
			const uint4 rowMeta = cd.mNumRows_Flags_StartIndex;
			const PxU32 cFlags = rowMeta.y;
			if (rowMeta.x == 0u || (cFlags & disabledMask) || !(cFlags & PxU32(PxConstraintFlag::eFORCE_AVBD_SOLVER)))
				continue;

			const PxU32 wbIdx = pre.mContactConstantData[uid].mConstraintWriteBackIndex;
			if (wbIdx >= p.writebacks)
				continue;

			const PartitionNodeData& nd = pre.mPartitionNodeData[uid];
			PxU32 bEnd[2] = { 0u, 0u };
			bool isDyn[2] = { false, false };
			PxU32 wFlags = nativeJoint::eWORK_CPU_PREPPED;
			if (!resolveRigidEndpoint(nd.mNodeIndex0, 0u, bEnd[0], isDyn[0], wFlags) ||
				!resolveRigidEndpoint(nd.mNodeIndex1, 1u, bEnd[1], isDyn[1], wFlags))
				continue;
			if (!isDyn[0] && !isDyn[1])
				continue;
			if (!(wFlags & (nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_STATIC_B)) && bEnd[0] == bEnd[1])
				continue;

			const float4 s = cd.mInvMassScale.lin0X_ang0Y_lin1Z_ang1W;
			if (cFlags & PxU32(PxConstraintFlag::eENABLE_EXTENDED_LIMITS))
				wFlags |= nativeJoint::eWORK_EXTENDED_LIMITS;
			if (cFlags & PxU32(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES))
				wFlags |= nativeJoint::eWORK_DRIVE_LIMITS_ARE_FORCES;

			w.slot = slot;
			w.wb = wbIdx;
			w.locked = 0u;
			w.flags = wFlags;
			w.solver[0] = bEnd[0];
			w.solver[1] = bEnd[1];
			w.linBreakForce = cd.mRaWorld_linBreakForceW.w;
			w.angBreakForce = cd.mRbWorld_angBreakForceW.w;
			w.invMassScale[0] = s.x;
			w.invMassScale[1] = s.y;
			w.invMassScale[2] = s.z;
			w.invMassScale[3] = s.w;
			if (isDyn[0])
				atomicAdd(&p.bodyJointCount[bEnd[0]], 1u);
			if (isDyn[1])
				atomicAdd(&p.bodyJointCount[bEnd[1]], 1u);
		}
		else
		{
			const PxgConstraintPrePrep& cp = pre.rigidConstraintPrePrep[slot];
			const PxU32 cFlags = cp.mFlags;
			if ((cFlags & disabledMask) || !(cFlags & PxU32(PxConstraintFlag::eFORCE_AVBD_SOLVER)))
				continue;
			if (cp.writebackIndex >= p.writebacks)
				continue;

			PxU32 bEnd[2] = { 0u, 0u };
			bool isDyn[2] = { false, false };
			PxU32 wFlags = 0u;
			if (!resolveRigidEndpoint(cp.mNodeIndexA, 0u, bEnd[0], isDyn[0], wFlags) ||
				!resolveRigidEndpoint(cp.mNodeIndexB, 1u, bEnd[1], isDyn[1], wFlags))
				continue;
			if (!isDyn[0] && !isDyn[1])
				continue;
			if (!(wFlags & (nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_STATIC_B)) && bEnd[0] == bEnd[1])
				continue;

			const PxgD6JointData& j = pre.rigidJointData[slot];
			const float4 s = j.invMassScale.lin0X_ang0Y_lin1Z_ang1W;
			if (cFlags & PxU32(PxConstraintFlag::eENABLE_EXTENDED_LIMITS))
				wFlags |= nativeJoint::eWORK_EXTENDED_LIMITS;
			if (cFlags & PxU32(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES))
				wFlags |= nativeJoint::eWORK_DRIVE_LIMITS_ARE_FORCES;
			if (j.locked == 7u && !j.limited && !j.driving)
				wFlags |= nativeJoint::eWORK_POINT_LOCK;

			w.slot = slot;
			w.wb = cp.writebackIndex;
			w.locked = j.locked;
			w.flags = wFlags;
			w.solver[0] = bEnd[0];
			w.solver[1] = bEnd[1];
			w.linBreakForce = cp.mLinBreakForce;
			w.angBreakForce = cp.mAngBreakForce;
			w.invMassScale[0] = s.x;
			w.invMassScale[1] = s.y;
			w.invMassScale[2] = s.z;
			w.invMassScale[3] = s.w;
			if (isDyn[0])
				atomicAdd(&p.bodyJointCount[bEnd[0]], 1u);
			if (isDyn[1])
				atomicAdd(&p.bodyJointCount[bEnd[1]], 1u);
		}
	}
	avbdGridSync();

	// Stage 2: 3-pass block prefix scan for per-body joint CSR and active body list.
	const PxU32 perBlock = (numSolverBodies + nbBlocks - 1u) / nbBlocks;
	const PxU32 chunkBegin = PxMin(numSolverBodies, blockIdx.x * perBlock);
	const PxU32 chunkEnd = PxMin(numSolverBodies, chunkBegin + perBlock);

	PxU32 localJSum = 0u;
	PxU32 localASum = 0u;
	for (PxU32 b = chunkBegin + threadIdx.x; b < chunkEnd; b += blockDim.x)
	{
		const PxU32 jCnt = (iter.livePoses[b].isDynamic != 0u) ? p.bodyJointCount[b] : 0u;
		localJSum += jCnt;
		localASum += (jCnt > 0u) ? 1u : 0u;
	}

	__shared__ PxU32 shJ[128];
	__shared__ PxU32 shA[128];
	shJ[threadIdx.x] = localJSum;
	shA[threadIdx.x] = localASum;
	__syncthreads();
	for (PxU32 s = 64u; s > 0u; s >>= 1)
	{
		if (threadIdx.x < s)
		{
			shJ[threadIdx.x] += shJ[threadIdx.x + s];
			shA[threadIdx.x] += shA[threadIdx.x + s];
		}
		__syncthreads();
	}
	if (threadIdx.x == 0u)
	{
		iter.blockSums[blockIdx.x] = shJ[0];
		iter.blockContactCounts[blockIdx.x] = shA[0];
	}
	avbdGridSync();

	if (blockIdx.x == 0u)
	{
		shJ[threadIdx.x] = (threadIdx.x < nbBlocks) ? iter.blockSums[threadIdx.x] : 0u;
		shA[threadIdx.x] = (threadIdx.x < nbBlocks) ? iter.blockContactCounts[threadIdx.x] : 0u;
		__syncthreads();
		for (PxU32 s = 1u; s < 128u; s <<= 1)
		{
			const PxU32 addJ = (threadIdx.x >= s) ? shJ[threadIdx.x - s] : 0u;
			const PxU32 addA = (threadIdx.x >= s) ? shA[threadIdx.x - s] : 0u;
			__syncthreads();
			if (threadIdx.x >= s)
			{
				shJ[threadIdx.x] += addJ;
				shA[threadIdx.x] += addA;
			}
			__syncthreads();
		}
		if (threadIdx.x < nbBlocks)
		{
			iter.blockSums[threadIdx.x] = (threadIdx.x > 0u) ? shJ[threadIdx.x - 1u] : 0u;
			iter.blockContactCounts[threadIdx.x] = (threadIdx.x > 0u) ? shA[threadIdx.x - 1u] : 0u;
		}
		if (threadIdx.x == 127u)
		{
			p.genBodyJointOffsets[numSolverBodies] = shJ[127];
			p.state->numGenActiveBodies = shA[127];
		}
	}
	avbdGridSync();

	const PxU32 numActive = loadVolatile(&p.state->numGenActiveBodies);
	if (numActive == 0u)
		return;

	PxU32 carryJ = iter.blockSums[blockIdx.x];
	PxU32 carryA = iter.blockContactCounts[blockIdx.x];
	for (PxU32 tile = chunkBegin; tile < chunkEnd; tile += 128u)
	{
		const PxU32 b = tile + threadIdx.x;
		const PxU32 jCnt = (b < chunkEnd && iter.livePoses[b].isDynamic != 0u) ? p.bodyJointCount[b] : 0u;
		const PxU32 act = (jCnt > 0u) ? 1u : 0u;

		shJ[threadIdx.x] = jCnt;
		shA[threadIdx.x] = act;
		__syncthreads();
		for (PxU32 s = 1u; s < 128u; s <<= 1)
		{
			const PxU32 addJ = (threadIdx.x >= s) ? shJ[threadIdx.x - s] : 0u;
			const PxU32 addA = (threadIdx.x >= s) ? shA[threadIdx.x - s] : 0u;
			__syncthreads();
			if (threadIdx.x >= s)
			{
				shJ[threadIdx.x] += addJ;
				shA[threadIdx.x] += addA;
			}
			__syncthreads();
		}
		if (b < chunkEnd)
		{
			const PxU32 exclJ = carryJ + ((threadIdx.x > 0u) ? shJ[threadIdx.x - 1u] : 0u);
			const PxU32 exclA = carryA + ((threadIdx.x > 0u) ? shA[threadIdx.x - 1u] : 0u);
			p.genBodyJointOffsets[b] = exclJ;
			p.genBodyJointCursors[b] = exclJ;
			if (act)
			{
				p.genActiveBodies[exclA] = b;
				p.genBodyColors[b] = 0xFFFFFFFFu;
			}
			else
			{
				p.genBodyColors[b] = 0xFFFFFFFEu;
			}
		}
		carryJ += shJ[127];
		carryA += shA[127];
		__syncthreads();
	}
	avbdGridSync();

	// Stage 3: CSR scatter of active embedded joint IDs.
	for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
	{
		const nativeJoint::Work& w = p.work[jid];
		if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
			continue;
		if (!(w.flags & (nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_KIN_A)))
		{
			const PxU32 dst = atomicAdd(&p.genBodyJointCursors[w.solver[0]], 1u);
			p.genBodyJointIds[dst] = jid;
		}
		if (!(w.flags & (nativeJoint::eWORK_STATIC_B | nativeJoint::eWORK_KIN_B)))
		{
			const PxU32 dst = atomicAdd(&p.genBodyJointCursors[w.solver[1]], 1u);
			p.genBodyJointIds[dst] = jid;
		}
	}
	avbdGridSync();

	// Stage 4: Speculative LDF parallel vertex coloring over the embedded joint graph.
	PxU32 localCommitted0 = 0u;
	for (PxU32 k = tid; k < numActive; k += stride)
	{
		const PxU32 b = p.genActiveBodies[k];
		p.genBodyJointCursors[b] = 0u;
		const PxU32 pB = nativeJoint::embedColorKey(b, p.genBodyJointOffsets);
		bool conflict = false;
		const PxU32 jBegin = p.genBodyJointOffsets[b], jEnd = p.genBodyJointOffsets[b + 1u];
		for (PxU32 s = jBegin; s < jEnd && !conflict; ++s)
		{
			const nativeJoint::Work& w = p.work[p.genBodyJointIds[s]];
			const PxU32 other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
			if (other == 0u || other >= numSolverBodies || !iter.livePoses[other].isDynamic)
				continue;
			const PxU32 pO = nativeJoint::embedColorKey(other, p.genBodyJointOffsets);
			if (pO > pB || (pO == pB && other > b))
				conflict = true;
		}
		if (!conflict)
		{
			p.genBodyColors[b] = 0u;
			++localCommitted0;
		}
	}
	for (PxU32 off = 16u; off > 0u; off >>= 1)
		localCommitted0 += __shfl_down_sync(0xFFFFFFFFu, localCommitted0, off);
	if ((threadIdx.x & 31u) == 0u && localCommitted0 > 0u)
		atomicAdd(&p.genColorRoundCounts[0], localCommitted0);
	avbdGridSync();

	PxU32 coloredSoFar = loadVolatile(&p.genColorRoundCounts[0]);
	if (tid == 0u)
		p.genColorCounts[0] = coloredSoFar;

	if (coloredSoFar < numActive)
	{
		for (PxU32 r = 1u; r < nativeJoint::kMaxGenColorRounds; ++r)
		{
			const PxU32 roundTag = (r + 1u) << 8;
			for (PxU32 k = tid; k < numActive; k += stride)
			{
				const PxU32 b = p.genActiveBodies[k];
				if (p.genBodyColors[b] != 0xFFFFFFFFu)
					continue;
				PxU32 usedMask = 0u;
				const PxU32 jBegin = p.genBodyJointOffsets[b], jEnd = p.genBodyJointOffsets[b + 1u];
				for (PxU32 s = jBegin; s < jEnd; ++s)
				{
					const nativeJoint::Work& w = p.work[p.genBodyJointIds[s]];
					const PxU32 other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
					if (other == 0u || other >= numSolverBodies || !iter.livePoses[other].isDynamic)
						continue;
					const PxU32 oc = p.genBodyColors[other];
					if (oc < nativeJoint::kMaxGenColors)
						usedMask |= (1u << oc);
				}
				const PxU32 freeCol = (usedMask != 0xFFFFFFFFu) ? PxU32(__ffs(int(~usedMask)) - 1) : nativeJoint::kMaxGenColors;
				p.genBodyJointCursors[b] = roundTag | freeCol;
			}
			avbdGridSync();

			PxU32 localCommitted = 0u;
			for (PxU32 k = tid; k < numActive; k += stride)
			{
				const PxU32 b = p.genActiveBodies[k];
				if (p.genBodyColors[b] != 0xFFFFFFFFu)
					continue;
				const PxU32 myTag = p.genBodyJointCursors[b];
				const PxU32 pB = nativeJoint::embedColorKey(b, p.genBodyJointOffsets);
				bool conflict = false;
				const PxU32 jBegin = p.genBodyJointOffsets[b], jEnd = p.genBodyJointOffsets[b + 1u];
				for (PxU32 s = jBegin; s < jEnd && !conflict; ++s)
				{
					const nativeJoint::Work& w = p.work[p.genBodyJointIds[s]];
					const PxU32 other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
					if (other == 0u || other >= numSolverBodies || !iter.livePoses[other].isDynamic)
						continue;
					if (p.genBodyJointCursors[other] == myTag)
					{
						const PxU32 pO = nativeJoint::embedColorKey(other, p.genBodyJointOffsets);
						if (pO > pB || (pO == pB && other > b))
							conflict = true;
					}
				}
				if (!conflict)
				{
					const PxU32 freeCol = myTag & 0xFFu;
					p.genBodyColors[b] = freeCol;
					if (freeCol < nativeJoint::kMaxGenColors)
						atomicAdd(&p.genColorCounts[freeCol], 1u);
					++localCommitted;
				}
			}
			for (PxU32 off = 16u; off > 0u; off >>= 1)
				localCommitted += __shfl_down_sync(0xFFFFFFFFu, localCommitted, off);
			if ((threadIdx.x & 31u) == 0u && localCommitted > 0u)
				atomicAdd(&p.genColorRoundCounts[r], localCommitted);
			avbdGridSync();

			coloredSoFar += loadVolatile(&p.genColorRoundCounts[r]);
			if (coloredSoFar >= numActive)
				break;
		}
	}

	if (tid == 0u)
	{
		PxU32 nAct = 0u;
		for (PxU32 c = 0u; c < nativeJoint::kMaxGenColors; ++c)
		{
			p.genColorCursors[c] = 0u;
			if (p.genColorCounts[c] > 0u)
				shJ[nAct++] = c;
		}
		for (PxU32 i = 1u; i < nAct; ++i)
		{
			const PxU32 key = shJ[i];
			const PxU32 keyCnt = p.genColorCounts[key];
			PxU32 j = i;
			while (j > 0u && p.genColorCounts[shJ[j - 1u]] < keyCnt)
			{
				shJ[j] = shJ[j - 1u];
				--j;
			}
			shJ[j] = key;
		}
		PxU32 off = 0u;
		for (PxU32 idx = 0u; idx < nAct; ++idx)
		{
			const PxU32 origC = shJ[idx];
			const PxU32 cnt = p.genColorCounts[origC];
			p.genColorOffsets[idx] = off;
			p.genColorCursors[origC] = off;
			off += cnt;
		}
		p.genColorOffsets[nAct] = off;
		p.state->numGenColors = nAct;
		p.state->genOverflowCount = 0u;
		p.state->genAllPointLock = 1u;
	}
	avbdGridSync();

	for (PxU32 k = tid; k < numActive; k += stride)
	{
		const PxU32 b = p.genActiveBodies[k];
		const PxU32 col = p.genBodyColors[b];
		if (col < nativeJoint::kMaxGenColors)
		{
			const PxU32 dst = atomicAdd(&p.genColorCursors[col], 1u);
			p.genColorBodies[dst] = b;
		}
		else
		{
			const PxU32 dst = atomicAdd(&p.state->genOverflowCount, 1u);
			p.genOverflowBodies[dst] = b;
		}
	}

	// Stage 5: Classify all-point-lock homogeneity, then initial joint prep + history warm-start.
	for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
	{
		const nativeJoint::Work& w = p.work[jid];
		if (!(w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP)) &&
			!(w.flags & nativeJoint::eWORK_POINT_LOCK))
			atomicExch(&p.state->genAllPointLock, 0u);
	}
	avbdGridSync();

	for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
	{
		nativeJoint::embedRefreshJoint(p, iter, jid, true, true, h, totalDt, isTGS == 0u);
	}
	avbdGridSync();

	// For PGS, advance kinematic endpoints to end-of-frame prescribed pose after initial prep.
	if (!isTGS)
	{
		for (PxU32 b = 1u + tid; b < bodyOffset; b += stride)
		{
			const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
			if (!eb.isKinematic)
				continue;
			const PxVec3 pHat = eb.frameStartPose.p + eb.kinLinVel * totalDt;
			const PxQuat qHat = nativeJoint::embedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, totalDt);
			iter.livePoses[b].p = pHat;
			iter.livePoses[b].q = qHat;
			iter.bodiesPrimal[b].target = pHat;
			iter.bodiesPrimal[b].rotationTarget = qHat;
		}
	}
}

// ============================================================================
// Kernel 2: Substep / position-iteration embedded AVBD Block-GS operator.
// Reads canonical TGS/PGS solver velocities right after contacts/RC/deformables,
// runs adaptive colored AVBD sweeps, and writes updated velocities straight back
// before PhysX's own propagateAverageSolverBodyVelocityTGS / propagateSolverBodyVelocity.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void avbdGpuEmbeddedStepCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	float4* PX_RESTRICT primaryVelPool,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT pPtr,
	const PxU32 isTGS,
	const PxU32 iterIdx,
	const PxU32 posIters)
{
	const nativeJoint::Program& p = *pPtr;
	const PxU32 numActive = loadVolatile(&p.state->numGenActiveBodies);
	if (numActive == 0u)
		return;

	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 bodyOffset = iter.bodyOffset;
	const PxU32 totalBodies = solverCoreDesc->numSolverBodies;
	const PxU32 outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;

	const PxReal totalDt = sharedDesc->dt;
	const PxReal h = isTGS ? sharedDesc->stepDt : totalDt;
	const PxReal invH = isTGS ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
	const PxReal invH2 = invH * invH;
	if (!(h > 0.0f))
		return;

	// Phase A: Pull canonical velocities & poses from primary TGS / PGS buffers.
	if (isTGS)
	{
		const PxReal tStart = PxReal(iterIdx) * h;
		const PxReal tEnd = PxReal(iterIdx + 1u) * h;

		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = p.genActiveBodies[k];
			const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
			AvbdGpuBodyCold& bc = iter.bodiesCold[b];
			const PxgSolverTxIData& txI = solverCoreDesc->solverBodyTxIDataPool[b];

			const PxVec3 pStart = eb.frameStartPose.p + txI.deltaBody2World.p;
			const PxQuat qStart = (txI.deltaBody2World.q * eb.frameStartPose.q).getNormalized();
			bc.startPose = PxTransform(pStart, qStart);

			const float4 curVel0 = primaryVelPool[outputOffset + b];
			const float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
			const PxVec3 vTgs(curVel0.x, curVel0.y, curVel0.z);
			const PxVec3 wTgs = txI.sqrtInvInertia * PxVec3(curVel0.w, curVel1.x, curVel1.y);

			const PxVec3 pHat = pStart + vTgs * h;
			const PxQuat qHat = nativeJoint::embedIntegrateQuatExact(qStart, wTgs, h);
			const PxMat33 worldI = nativeJoint::embedComputeWorldInertia(bc.invInertia, qStart) * invH2;

			AvbdGpuBodyPrimal bp;
			bp.target = pHat;
			bp.massInvH2 = (bc.invMass > 0.0f) ? (invH2 / bc.invMass) : 0.0f;
			bp.rotationTarget = qHat;
			bp.i00 = worldI.column0.x;
			bp.i11 = worldI.column1.y;
			bp.i22 = worldI.column2.z;
			bp.lockFlags = bc.lockFlags;
			bp.i01 = worldI.column0.y;
			bp.i02 = worldI.column0.z;
			bp.i12 = worldI.column1.z;
			bp.pad = 0.0f;
			iter.bodiesPrimal[b] = bp;

			// Initialize at substep-start pose so beginSubstep refresh captures substep-start C0.
			poses[b].p = pStart;
			poses[b].q = qStart;
		}

		for (PxU32 b = 1u + tid; b < bodyOffset; b += stride)
		{
			const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
			if (!eb.isKinematic)
				continue;
			const PxVec3 pStart = eb.frameStartPose.p + eb.kinLinVel * tStart;
			const PxQuat qStart = nativeJoint::embedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, tStart);
			const PxVec3 pHat = eb.frameStartPose.p + eb.kinLinVel * tEnd;
			const PxQuat qHat = nativeJoint::embedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, tEnd);
			iter.bodiesCold[b].startPose = PxTransform(pStart, qStart);
			iter.bodiesPrimal[b].target = pHat;
			iter.bodiesPrimal[b].rotationTarget = qHat;
			poses[b].p = pStart;
			poses[b].q = qStart;
		}
		avbdGridSync();

		// TGS substep lambda policy: reset hard-row lambda = 0 on substep s > 0 (keep adaptive rho warm).
		if (iterIdx > 0u)
		{
			for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
			{
				const nativeJoint::Work& w = p.work[jid];
				if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
					continue;
				nativeJoint::GeneralJointRows& jr = p.genRows[jid];
				for (PxU32 r = 0u; r < jr.numRows; ++r)
				{
					if (!(jr.rowFlags[r] & nativeJoint::eGEN_ROW_DRIVE))
						jr.lambda[r] = 0.0f;
				}
			}
			avbdGridSync();
		}

		for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
			nativeJoint::embedRefreshJoint(p, iter, jid, false, true, h, totalDt, false);
		avbdGridSync();

		// Advance dynamic and kinematic endpoints to inertial prediction (pHat, qHat)
		// so momentum in ker(J) is preserved from sweep 0 instead of diffusing from rest.
		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = p.genActiveBodies[k];
			poses[b].p = iter.bodiesPrimal[b].target;
			poses[b].q = iter.bodiesPrimal[b].rotationTarget;
		}
		for (PxU32 b = 1u + tid; b < bodyOffset; b += stride)
		{
			if (!p.embedBodies[b].isKinematic)
				continue;
			poses[b].p = iter.bodiesPrimal[b].target;
			poses[b].q = iter.bodiesPrimal[b].rotationTarget;
		}
		avbdGridSync();

		for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
			nativeJoint::embedRefreshJoint(p, iter, jid, false, false, h, totalDt, false);
		avbdGridSync();
	}
	else
	{
		// PGS Havok-style Incremental Block-GS Projection:
		// iterIdx == 0 solves full-step AVBD from warm-started lambda;
		// iterIdx > 0 solves incremental residual with shifted cumulative bounds [origMin - accum, origMax - accum]
		// and drive baseline prevDriveForce.
		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = p.genActiveBodies[k];
			const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
			const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
			const PxgSolverBodyData& sd = solverCoreDesc->solverBodyDataPool[b];
			const PxgSolverTxIData& txI = solverCoreDesc->solverBodyTxIDataPool[b];

			const float4 dLin = primaryVelPool[outputOffset + b];
			const float4 dAngState = primaryVelPool[outputOffset + b + totalBodies];
			const PxVec3 vPgs(
				sd.initialLinVelXYZ_invMassW.x + dLin.x,
				sd.initialLinVelXYZ_invMassW.y + dLin.y,
				sd.initialLinVelXYZ_invMassW.z + dLin.z);
			const PxVec3 wPgs = PxVec3(
				sd.initialAngVelXYZ_penBiasClamp.x,
				sd.initialAngVelXYZ_penBiasClamp.y,
				sd.initialAngVelXYZ_penBiasClamp.z) +
				txI.sqrtInvInertia * PxVec3(dAngState.x, dAngState.y, dAngState.z);

			const PxVec3 pStart = eb.frameStartPose.p;
			const PxQuat qStart = eb.frameStartPose.q;
			const PxVec3 pHat = pStart + vPgs * h;
			const PxQuat qHat = nativeJoint::embedIntegrateQuatExact(qStart, wPgs, h);
			const PxMat33 worldI = nativeJoint::embedComputeWorldInertia(bc.invInertia, qStart) * invH2;

			AvbdGpuBodyPrimal bp;
			bp.target = pHat;
			bp.massInvH2 = (bc.invMass > 0.0f) ? (invH2 / bc.invMass) : 0.0f;
			bp.rotationTarget = qHat;
			bp.i00 = worldI.column0.x;
			bp.i11 = worldI.column1.y;
			bp.i22 = worldI.column2.z;
			bp.lockFlags = bc.lockFlags;
			bp.i01 = worldI.column0.y;
			bp.i02 = worldI.column0.z;
			bp.i12 = worldI.column1.z;
			bp.pad = 0.0f;
			iter.bodiesPrimal[b] = bp;

			poses[b].p = pHat;
			poses[b].q = qHat;
		}
		avbdGridSync();

		if (iterIdx > 0u)
		{
			for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
			{
				const nativeJoint::Work& w = p.work[jid];
				if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
					continue;
				nativeJoint::GeneralJointRows& jr = p.genRows[jid];
				nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
				for (PxU32 r = 0u; r < jr.numRows; ++r)
				{
					if (jr.rowFlags[r] & nativeJoint::eGEN_ROW_DRIVE)
					{
						ex.driveBaseForce[r] = ex.prevDriveForce[r];
						jr.lambda[r] = 0.0f;
					}
					else
					{
						jr.lambda[r] = 0.0f;
						const PxReal lo = ex.origMinLambda[r];
						const PxReal hi = ex.origMaxLambda[r];
						jr.minLambda[r] = (lo <= -PX_MAX_F32 * 0.5f) ? lo : (lo - ex.accumLambda[r]);
						jr.maxLambda[r] = (hi >= PX_MAX_F32 * 0.5f) ? hi : (hi - ex.accumLambda[r]);
					}
				}
				nativeJoint::embedRefreshJoint(p, iter, jid, false, false, h, totalDt, true);
			}
			avbdGridSync();
		}
		else
		{
			for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
				nativeJoint::embedRefreshJoint(p, iter, jid, false, false, h, totalDt, true);
			avbdGridSync();
		}
	}

	// Phase B: Adaptive colored AVBD primal-dual Gauss-Seidel sweeps scaled by posIters with early exit.
	const PxU32 numColors = loadVolatile(&p.state->numGenColors);
	const PxU32 overflowCount = loadVolatile(&p.state->genOverflowCount);
	const PxU32 safePos = PxMax(posIters, 1u);
	const PxU32 nbSweeps = isTGS
		? (iterIdx == 0u ? PxClamp(96u / safePos, 10u, 24u) : PxClamp(64u / safePos, 6u, 16u))
		: (iterIdx == 0u ? PxClamp(96u / PxMax(safePos >> 1, 1u), 16u, 32u) : PxClamp(48u / PxMax(safePos >> 1, 1u), 6u, 12u));
	const PxReal tol = 1.0e-4f * PxMax(iter.lengthScale, 1.0e-3f);

	for (PxU32 sweep = 0u; sweep < nbSweeps; ++sweep)
	{
		const PxReal stepTol = (sweep >= 1u) ? tol : 0.0f;
		if (sweep >= 1u)
		{
			if (tid == 0u)
				p.state->genStepConverged = 0u;
			avbdGridSync();
		}

		for (PxU32 c = 0u; c < numColors; ++c)
		{
			const PxU32 cBegin = p.genColorOffsets[c];
			const PxU32 cEnd = p.genColorOffsets[c + 1u];
			for (PxU32 k = cBegin + tid; k < cEnd; k += stride)
				nativeJoint::embedSolveBodyPrimal(p, iter, p.genColorBodies[k], poses, invH2, stepTol, true);
			avbdGridSync();
		}
		if (overflowCount > 0u)
		{
			if (tid == 0u)
			{
				for (PxU32 k = 0u; k < overflowCount; ++k)
					nativeJoint::embedSolveBodyPrimal(p, iter, p.genOverflowBodies[k], poses, invH2, stepTol, true);
			}
			avbdGridSync();
		}

		for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
			nativeJoint::embedRefreshJoint(p, iter, jid, false, false, h, totalDt, isTGS == 0u);
		avbdGridSync();

		for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
			nativeJoint::embedUpdateJointDual(p, iter, jid, h, totalDt, isTGS == 0u);
		avbdGridSync();

		if (sweep >= 1u)
		{
			for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
			{
				const nativeJoint::Work& w = p.work[jid];
				if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
					continue;
				const nativeJoint::GeneralJointRows& jr = p.genRows[jid];
				const nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
				if (jr.numRows == 0u)
					continue;
				nativeJoint::JointEvalCache jc;
				nativeJoint::buildJointEvalCache(jr, w, poses, iter.bodiesCold, PX_MAX_U32, NULL, false, false, jc);
				bool exceeded = false;
				for (PxU32 r = 0u; r < jr.numRows; ++r)
				{
					const PxU8 rf = jr.rowFlags[r];
					if (!(rf & nativeJoint::eGEN_ROW_ACTIVE) || (rf & nativeJoint::eGEN_ROW_DRIVE))
						continue;
					const PxReal C = nativeJoint::embedEvalRowCCached(jr, ex, w, r, jc);
					PxReal err;
					if (rf & nativeJoint::eGEN_ROW_UNILATERAL)
					{
						const bool isUpper = (ex.origMinLambda[r] >= 0.0f && ex.origMaxLambda[r] > 0.0f);
						err = isUpper ? ((C > 0.0f) ? C : 0.0f) : ((C < 0.0f) ? -C : 0.0f);
					}
					else
					{
						err = PxAbs(C);
					}
					if (err > tol)
					{
						exceeded = true;
						break;
					}
				}
				if (exceeded)
					atomicExch(&p.state->genStepConverged, 1u);
			}
			avbdGridSync();

			if (loadVolatile(&p.state->genStepConverged) == 0u)
				break;
		}
	}

	// Phase C: Push updated velocities back into primary TGS/PGS velocity buffer and track impulses.
	if (isTGS)
	{
		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = p.genActiveBodies[k];
			const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
			const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
			const AvbdGpuLivePose lp = poses[b];
			const PxVec3 vNew = maskLockedLinear((lp.p - bc.startPose.p) * invH, bc.lockFlags);
			const PxVec3 wNew = maskLockedAngular(nativeJoint::avbdGenAcceptedRotDisp(bc.startPose.q, lp.q) * invH, bc.lockFlags);
			if (vNew.isFinite() && wNew.isFinite())
			{
				const PxVec3 angMom = eb.sqrtInertia0 * wNew;
				primaryVelPool[outputOffset + b] = make_float4(vNew.x, vNew.y, vNew.z, angMom.x);
				float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
				curVel1.x = angMom.y;
				curVel1.y = angMom.z;
				primaryVelPool[outputOffset + b + totalBodies] = curVel1;
			}
		}

		for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
		{
			const nativeJoint::Work& w = p.work[jid];
			if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
				continue;
			const nativeJoint::GeneralJointRows& jr = p.genRows[jid];
			nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
			const AvbdGpuBodyCold& bcA = iter.bodiesCold[w.solver[0]];
			const AvbdGpuBodyCold& bcB = iter.bodiesCold[w.solver[1]];

			PxVec3 subLin(0.0f);
			PxVec3 subAng(0.0f);
			for (PxU32 r = 0u; r < jr.numRows; ++r)
			{
				const PxU8 rf = jr.rowFlags[r];
				if ((rf & (nativeJoint::eGEN_ROW_ACTIVE | nativeJoint::eGEN_ROW_OUTPUT_FORCE)) !=
					(nativeJoint::eGEN_ROW_ACTIVE | nativeJoint::eGEN_ROW_OUTPUT_FORCE))
					continue;
				PxReal force = jr.lambda[r];
				if (rf & nativeJoint::eGEN_ROW_DRIVE)
				{
					const PxReal pen = nativeJoint::generalDrivePenalty(jr, w, r, bcA, bcB);
					const PxReal C = nativeJoint::embedEvalRowC(jr, ex, w, r, poses, iter.bodiesCold);
					force = PxClamp(pen * C, jr.minLambda[r], jr.maxLambda[r]);
				}
				const PxReal imp = -force * h;
				subLin += jr.jLinA[r] * imp;
				subAng += jr.jAngA[r] * imp;
			}
			subAng -= jr.body0WorldOffset.cross(subLin);
			ex.accumLinImpulse += subLin;
			ex.accumAngImpulse += subAng;

			if (iterIdx == 0u)
			{
				ex.substep0NbRows = jr.numRows;
				for (PxU32 r = 0u; r < jr.numRows; ++r)
					ex.substep0Lambda[r] = jr.lambda[r];
				ex.substep0Captured = 1u;
			}
		}
	}
	else
	{
		// PGS: accumulate applied multipliers / drive baseline, then write updated deltaV back.
		for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
		{
			const nativeJoint::Work& w = p.work[jid];
			if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
				continue;
			const nativeJoint::GeneralJointRows& jr = p.genRows[jid];
			nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
			const AvbdGpuBodyCold& bcA = iter.bodiesCold[w.solver[0]];
			const AvbdGpuBodyCold& bcB = iter.bodiesCold[w.solver[1]];

			for (PxU32 r = 0u; r < jr.numRows; ++r)
			{
				const PxU8 rf = jr.rowFlags[r];
				if (!(rf & nativeJoint::eGEN_ROW_ACTIVE))
					continue;
				if (rf & nativeJoint::eGEN_ROW_DRIVE)
				{
					const PxReal pen = nativeJoint::generalDrivePenalty(jr, w, r, bcA, bcB);
					const PxReal C = nativeJoint::embedEvalRowC(jr, ex, w, r, poses, iter.bodiesCold);
					ex.prevDriveForce[r] = PxClamp(pen * C, ex.origMinLambda[r], ex.origMaxLambda[r]);
				}
				else
				{
					const PxReal nextAccum = (iterIdx == 0u) ? jr.lambda[r] : (ex.accumLambda[r] + jr.lambda[r]);
					ex.accumLambda[r] = PxClamp(nextAccum, ex.origMinLambda[r], ex.origMaxLambda[r]);
				}
			}

			if (iterIdx + 1u == posIters)
			{
				PxVec3 lin(0.0f);
				PxVec3 ang(0.0f);
				for (PxU32 r = 0u; r < jr.numRows; ++r)
				{
					const PxU8 rf = jr.rowFlags[r];
					if ((rf & (nativeJoint::eGEN_ROW_ACTIVE | nativeJoint::eGEN_ROW_OUTPUT_FORCE)) !=
						(nativeJoint::eGEN_ROW_ACTIVE | nativeJoint::eGEN_ROW_OUTPUT_FORCE))
						continue;
					const PxReal force = (rf & nativeJoint::eGEN_ROW_DRIVE) ? ex.prevDriveForce[r] : ex.accumLambda[r];
					const PxReal imp = -force * h;
					lin += jr.jLinA[r] * imp;
					ang += jr.jAngA[r] * imp;
				}
				ang -= jr.body0WorldOffset.cross(lin);
				ex.accumLinImpulse = lin;
				ex.accumAngImpulse = ang;
				ex.substep0NbRows = jr.numRows;
				for (PxU32 r = 0u; r < jr.numRows; ++r)
					ex.substep0Lambda[r] = ex.accumLambda[r];
				ex.substep0Captured = 1u;
			}
		}

		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = p.genActiveBodies[k];
			nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
			const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
			const PxgSolverBodyData& sd = solverCoreDesc->solverBodyDataPool[b];
			const AvbdGpuLivePose lp = poses[b];
			const PxVec3 vNew = maskLockedLinear((lp.p - eb.frameStartPose.p) * invH, bc.lockFlags);
			const PxVec3 wNew = maskLockedAngular(nativeJoint::avbdGenAcceptedRotDisp(eb.frameStartPose.q, lp.q) * invH, bc.lockFlags);
			if (vNew.isFinite() && wNew.isFinite())
			{
				const PxVec3 dLin(
					vNew.x - sd.initialLinVelXYZ_invMassW.x,
					vNew.y - sd.initialLinVelXYZ_invMassW.y,
					vNew.z - sd.initialLinVelXYZ_invMassW.z);
				const PxVec3 dAng(
					wNew.x - sd.initialAngVelXYZ_penBiasClamp.x,
					wNew.y - sd.initialAngVelXYZ_penBiasClamp.y,
					wNew.z - sd.initialAngVelXYZ_penBiasClamp.z);
				const PxVec3 dAngState = eb.sqrtInertia0 * dAng;
				primaryVelPool[outputOffset + b] = make_float4(dLin.x, dLin.y, dLin.z, 0.0f);
				primaryVelPool[outputOffset + b + totalBodies] = make_float4(dAngState.x, dAngState.y, dAngState.z, 0.0f);
			}
			if (iterIdx + 1u == posIters)
			{
				eb.savedP = lp.p;
				eb.savedQ = lp.q;
			}
		}
		if (iterIdx + 1u == posIters)
		{
			for (PxU32 b = 1u + tid; b < bodyOffset; b += stride)
			{
				p.embedBodies[b].savedP = poses[b].p;
				p.embedBodies[b].savedQ = poses[b].q;
			}
		}
	}
}

// ============================================================================
// Kernel 3: Velocity-iteration zero-error projection for GPU TGS / PGS embedded AVBD.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void avbdGpuEmbeddedVelIterCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	float4* PX_RESTRICT primaryVelPool,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT pPtr,
	const PxU32 isTGS)
{
	const nativeJoint::Program& p = *pPtr;
	const PxU32 numActive = loadVolatile(&p.state->numGenActiveBodies);
	if (numActive == 0u)
		return;

	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 bodyOffset = iter.bodyOffset;
	const PxU32 totalBodies = solverCoreDesc->numSolverBodies;
	const PxU32 outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;

	const PxReal h = isTGS ? sharedDesc->stepDt : sharedDesc->dt;
	const PxReal invH = isTGS ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
	const PxReal invH2 = invH * invH;
	if (!(h > 0.0f))
		return;

	// Pull current velocities around converged poses.
	for (PxU32 k = tid; k < numActive; k += stride)
	{
		const PxU32 b = p.genActiveBodies[k];
		const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
		AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		const PxgSolverTxIData& txI = solverCoreDesc->solverBodyTxIDataPool[b];

		PxVec3 pStart, vCur, wCur;
		PxQuat qStart;
		if (isTGS)
		{
			pStart = eb.frameStartPose.p + txI.deltaBody2World.p;
			qStart = (txI.deltaBody2World.q * eb.frameStartPose.q).getNormalized();
			const float4 curVel0 = primaryVelPool[outputOffset + b];
			const float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
			vCur = PxVec3(curVel0.x, curVel0.y, curVel0.z);
			wCur = txI.sqrtInvInertia * PxVec3(curVel0.w, curVel1.x, curVel1.y);
		}
		else
		{
			pStart = eb.savedP;
			qStart = eb.savedQ;
			const PxgSolverBodyData& sd = solverCoreDesc->solverBodyDataPool[b];
			const float4 dLin = primaryVelPool[outputOffset + b];
			const float4 dAngState = primaryVelPool[outputOffset + b + totalBodies];
			vCur = PxVec3(
				sd.initialLinVelXYZ_invMassW.x + dLin.x,
				sd.initialLinVelXYZ_invMassW.y + dLin.y,
				sd.initialLinVelXYZ_invMassW.z + dLin.z);
			wCur = PxVec3(
				sd.initialAngVelXYZ_penBiasClamp.x,
				sd.initialAngVelXYZ_penBiasClamp.y,
				sd.initialAngVelXYZ_penBiasClamp.z) +
				txI.sqrtInvInertia * PxVec3(dAngState.x, dAngState.y, dAngState.z);
		}

		bc.startPose = PxTransform(pStart, qStart);

		const PxVec3 pHat = pStart + vCur * h;
		const PxQuat qHat = nativeJoint::embedIntegrateQuatExact(qStart, wCur, h);
		poses[b].p = pHat;
		poses[b].q = qHat;
		const PxMat33 worldI = nativeJoint::embedComputeWorldInertia(bc.invInertia, qStart) * invH2;

		AvbdGpuBodyPrimal bp;
		bp.target = pHat;
		bp.massInvH2 = (bc.invMass > 0.0f) ? (invH2 / bc.invMass) : 0.0f;
		bp.rotationTarget = qHat;
		bp.i00 = worldI.column0.x;
		bp.i11 = worldI.column1.y;
		bp.i22 = worldI.column2.z;
		bp.lockFlags = bc.lockFlags;
		bp.i01 = worldI.column0.y;
		bp.i02 = worldI.column0.z;
		bp.i12 = worldI.column1.z;
		bp.pad = 0.0f;
		iter.bodiesPrimal[b] = bp;
	}

	for (PxU32 b = 1u + tid; b < bodyOffset; b += stride)
	{
		const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
		if (!eb.isKinematic)
			continue;
		const PxVec3 pStart = isTGS ? poses[b].p : eb.savedP;
		const PxQuat qStart = isTGS ? poses[b].q : eb.savedQ;
		iter.bodiesCold[b].startPose = PxTransform(pStart, qStart);
		poses[b].p = pStart + eb.kinLinVel * h;
		poses[b].q = nativeJoint::embedIntegrateQuatExact(qStart, eb.kinAngVel, h);
	}
	avbdGridSync();

	// Save position-step row state and configure zero-error velocity projection rows.
	for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
	{
		const nativeJoint::Work& w = p.work[jid];
		if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
			continue;
		nativeJoint::GeneralJointRows& jr = p.genRows[jid];
		nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
		ex.pad[0] = ex.finiteSpring;
		ex.pad[1] = jr.jointFlags;
		ex.finiteSpring = 0u;

		jr.pLinA = (w.flags & nativeJoint::eWORK_STATIC_A) ? PxVec3(0.0f) : iter.bodiesCold[w.solver[0]].startPose.p;
		jr.qLinA = (w.flags & nativeJoint::eWORK_STATIC_A) ? PxQuat(PxIdentity) : iter.bodiesCold[w.solver[0]].startPose.q;
		jr.pLinB = (w.flags & nativeJoint::eWORK_STATIC_B) ? PxVec3(0.0f) : iter.bodiesCold[w.solver[1]].startPose.p;
		jr.qLinB = (w.flags & nativeJoint::eWORK_STATIC_B) ? PxQuat(PxIdentity) : iter.bodiesCold[w.solver[1]].startPose.q;

		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			ex.savedC[r] = jr.C[r];
			ex.savedLambda[r] = jr.lambda[r];
			ex.savedRho[r] = jr.rho[r];
			ex.savedDriveK[r] = jr.driveK[r];
			ex.savedRowFlags[r] = jr.rowFlags[r];
			ex.driveBaseForce[r] = 0.0f;

			const PxU8 rf = jr.rowFlags[r];
			if (!(rf & nativeJoint::eGEN_ROW_ACTIVE))
				continue;
			if (rf & nativeJoint::eGEN_ROW_DRIVE)
			{
				jr.driveK[r] = 0.0f;
				if (!(jr.driveDOverDt[r] > 0.0f))
					jr.rowFlags[r] &= ~PxU8(nativeJoint::eGEN_ROW_ACTIVE);
			}
			else if (rf & nativeJoint::eGEN_ROW_UNILATERAL)
			{
				const PxReal activeLoad = isTGS ? jr.lambda[r] : ex.accumLambda[r];
				if (PxAbs(activeLoad) <= 1.0e-6f)
					jr.rowFlags[r] &= ~PxU8(nativeJoint::eGEN_ROW_ACTIVE);
				jr.C[r] = 0.0f;
				jr.lambda[r] = 0.0f;
				jr.rho[r] = 0.0f;
				jr.minLambda[r] = ex.origMinLambda[r];
				jr.maxLambda[r] = ex.origMaxLambda[r];
			}
			else
			{
				jr.rowFlags[r] &= ~PxU8(nativeJoint::eGEN_ROW_POINT_LOCK);
				jr.C[r] = 0.0f;
				jr.lambda[r] = 0.0f;
				jr.rho[r] = 0.0f;
				jr.minLambda[r] = ex.origMinLambda[r];
				jr.maxLambda[r] = ex.origMaxLambda[r];
			}
		}
		nativeJoint::finalizeGeneralJointCache(jr, w, iter.bodiesCold);
	}
	avbdGridSync();

	// 4 colored primal-dual velocity projection sweeps (strictly quadratic C0=0 -> direct Newton, no line search).
	const PxU32 numColors = loadVolatile(&p.state->numGenColors);
	const PxU32 overflowCount = loadVolatile(&p.state->genOverflowCount);
	for (PxU32 sweep = 0u; sweep < 4u; ++sweep)
	{
		for (PxU32 c = 0u; c < numColors; ++c)
		{
			const PxU32 cBegin = p.genColorOffsets[c];
			const PxU32 cEnd = p.genColorOffsets[c + 1u];
			for (PxU32 k = cBegin + tid; k < cEnd; k += stride)
				nativeJoint::embedSolveBodyPrimal(p, iter, p.genColorBodies[k], poses, invH2, 0.0f, false);
			avbdGridSync();
		}
		if (overflowCount > 0u)
		{
			if (tid == 0u)
			{
				for (PxU32 k = 0u; k < overflowCount; ++k)
					nativeJoint::embedSolveBodyPrimal(p, iter, p.genOverflowBodies[k], poses, invH2, 0.0f, false);
			}
			avbdGridSync();
		}

		for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
		{
			const nativeJoint::Work& w = p.work[jid];
			if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
				continue;
			nativeJoint::GeneralJointRows& jr = p.genRows[jid];
			const nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
			if (jr.numRows == 0u)
				continue;
			nativeJoint::JointEvalCache jc;
			nativeJoint::buildJointEvalCache(jr, w, poses, iter.bodiesCold, PX_MAX_U32, NULL, false, false, jc);
			for (PxU32 r = 0u; r < jr.numRows; ++r)
			{
				const PxU8 rf = jr.rowFlags[r];
				if (!(rf & nativeJoint::eGEN_ROW_ACTIVE) || (rf & nativeJoint::eGEN_ROW_DRIVE))
					continue;
				PxReal dualStep = jr.rho[r];
				(void)nativeJoint::generalHardJointPenaltyCached(false, jr.rho[r],
					jr.invMob[r], jr.pointMinMass, jr.pointMaxMass, invH2, &dualStep);
				const PxReal C = nativeJoint::embedEvalRowCCached(jr, ex, w, r, jc);
				jr.lambda[r] = PxClamp(jr.lambda[r] + dualStep * C, jr.minLambda[r], jr.maxLambda[r]);
			}
		}
		avbdGridSync();
	}

	// Write projected velocities back and restore saved row & pose state.
	for (PxU32 k = tid; k < numActive; k += stride)
	{
		const PxU32 b = p.genActiveBodies[k];
		const nativeJoint::EmbeddedBody& eb = p.embedBodies[b];
		const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		const AvbdGpuLivePose lp = poses[b];
		const PxVec3 vNew = maskLockedLinear((lp.p - bc.startPose.p) * invH, bc.lockFlags);
		const PxVec3 wNew = maskLockedAngular(nativeJoint::avbdGenAcceptedRotDisp(bc.startPose.q, lp.q) * invH, bc.lockFlags);
		if (vNew.isFinite() && wNew.isFinite())
		{
			if (isTGS)
			{
				const PxVec3 angMom = eb.sqrtInertia0 * wNew;
				primaryVelPool[outputOffset + b] = make_float4(vNew.x, vNew.y, vNew.z, angMom.x);
				float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
				curVel1.x = angMom.y;
				curVel1.y = angMom.z;
				primaryVelPool[outputOffset + b + totalBodies] = curVel1;
			}
			else
			{
				const PxgSolverBodyData& sd = solverCoreDesc->solverBodyDataPool[b];
				const PxVec3 dLin(
					vNew.x - sd.initialLinVelXYZ_invMassW.x,
					vNew.y - sd.initialLinVelXYZ_invMassW.y,
					vNew.z - sd.initialLinVelXYZ_invMassW.z);
				const PxVec3 dAng(
					wNew.x - sd.initialAngVelXYZ_penBiasClamp.x,
					wNew.y - sd.initialAngVelXYZ_penBiasClamp.y,
					wNew.z - sd.initialAngVelXYZ_penBiasClamp.z);
				const PxVec3 dAngState = eb.sqrtInertia0 * dAng;
				primaryVelPool[outputOffset + b] = make_float4(dLin.x, dLin.y, dLin.z, 0.0f);
				primaryVelPool[outputOffset + b + totalBodies] = make_float4(dAngState.x, dAngState.y, dAngState.z, 0.0f);
			}
		}
		poses[b].p = bc.startPose.p;
		poses[b].q = bc.startPose.q;
	}

	for (PxU32 b = 1u + tid; b < bodyOffset; b += stride)
	{
		if (!p.embedBodies[b].isKinematic)
			continue;
		poses[b].p = iter.bodiesCold[b].startPose.p;
		poses[b].q = iter.bodiesCold[b].startPose.q;
	}

	for (PxU32 jid = tid; jid < p.rigidJointCount; jid += stride)
	{
		const nativeJoint::Work& w = p.work[jid];
		if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
			continue;
		nativeJoint::GeneralJointRows& jr = p.genRows[jid];
		nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
		ex.finiteSpring = ex.pad[0];
		jr.jointFlags = ex.pad[1];
		for (PxU32 r = 0u; r < jr.numRows; ++r)
		{
			jr.C[r] = ex.savedC[r];
			jr.lambda[r] = ex.savedLambda[r];
			jr.rho[r] = ex.savedRho[r];
			jr.driveK[r] = ex.savedDriveK[r];
			jr.rowFlags[r] = ex.savedRowFlags[r];
		}
	}
}

// ============================================================================
// Kernel 4: Joint force/breakage writeback & warm-start history persistence.
// ============================================================================
extern "C" __global__ void avbdGpuEmbeddedWritebackLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT pPtr)
{
	const nativeJoint::Program& p = *pPtr;
	const PxU32 jid = blockIdx.x * blockDim.x + threadIdx.x;
	if (jid >= p.rigidJointCount)
		return;

	const nativeJoint::Work& w = p.work[jid];
	if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_HYBRID_SKIP))
		return;

	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const nativeJoint::GeneralJointRows& jr = p.genRows[jid];
	const nativeJoint::EmbeddedJointExtra& ex = p.embedExtra[jid];
	const PxReal totalDt = sharedDesc->dt;

	const PxVec3 lin = ex.accumLinImpulse;
	const PxVec3 ang = ex.accumAngImpulse;
	const bool linBreakable = (w.linBreakForce < PX_MAX_F32);
	const bool angBreakable = (w.angBreakForce < PX_MAX_F32);
	const bool broken =
		(linBreakable && lin.magnitude() > w.linBreakForce * totalDt) ||
		(angBreakable && ang.magnitude() > w.angBreakForce * totalDt);

	PxgConstraintWriteback& out = solverCoreDesc->constraintWriteBack[w.wb];
	out.linearImpulse_broken = make_float4(lin.x, lin.y, lin.z, __uint_as_float(broken ? 1u : 0u));
	out.angularImpulse = make_float4(ang.x, ang.y, ang.z, 0.0f);

	if (p.history != NULL && w.wb < p.historySlots)
	{
		nativeJoint::History& h = p.history[w.wb];
		const bool isCpuPrepped = (w.flags & nativeJoint::eWORK_CPU_PREPPED) != 0u;
		h.revision = p.revision;
		h.wb = w.wb;
		h.numRows = ex.substep0Captured ? ex.substep0NbRows : jr.numRows;
		h.pointInitialized = ((w.flags & nativeJoint::eWORK_POINT_LOCK) != 0u && p.state->genAllPointLock != 0u) ? 1u : 0u;
		h.pointLocalA = jr.pointLocalA;
		h.pointLocalB = jr.pointLocalB;
		h.node[0] = (w.flags & nativeJoint::eWORK_STATIC_A) ? PX_INVALID_NODE : iter.bodiesCold[w.solver[0]].nodeIndex;
		h.node[1] = (w.flags & nativeJoint::eWORK_STATIC_B) ? PX_INVALID_NODE : iter.bodiesCold[w.solver[1]].nodeIndex;
		if (!isCpuPrepped)
		{
			const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
			h.mask = j.locked;
			h.anchor[0] = j.c2b[0];
			h.anchor[1] = j.c2b[1];
		}
		else
		{
			h.mask = 0u;
			h.anchor[0] = PxTransform(PxIdentity);
			h.anchor[1] = PxTransform(PxIdentity);
		}
		for (PxU32 r = 0u; r < nativeJoint::kMaxGenRowsPerJoint; ++r)
		{
			if (r < h.numRows)
			{
				h.lambda[r] = ex.substep0Captured ? ex.substep0Lambda[r] : jr.lambda[r];
				h.rho[r] = (r < jr.numRows) ? jr.rho[r] : nativeJoint::AVBD_EMBED_GPU_RHO_INIT;
			}
			else
			{
				h.lambda[r] = 0.0f;
				h.rho[r] = 0.0f;
			}
		}
	}
}

#endif // PXG_AVBD_EMBEDDED_CUH
