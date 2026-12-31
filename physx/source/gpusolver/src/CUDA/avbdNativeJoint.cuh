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

#ifndef PXG_AVBD_NATIVE_JOINT_CUH
#define PXG_AVBD_NATIVE_JOINT_CUH

#include "avbd/AvbdNativeJoint.h"
#include "avbd/DyAvbdJointPair.h"
#include "avbd/DyAvbdJointPairResponse.h"
#include "avbd/DyAvbdSupportedDual.h"
#include "PxgD6JointData.h"
#include "PxgConstraintHelper.h"
#include "PxConstraint.h"
#include "PxgConstraintWriteBack.h"

namespace physx
{
namespace nativeJoint
{
using namespace Dy;
using namespace Dy::jointLane;

static_assert(AVBD_GPU_ITERATIONS == 4u, "paired sweep budget");

static constexpr PxReal AVBD_JOINT_RHO = 1.0e4f;
static constexpr PxReal AVBD_JOINT_BETA = 1000.0f;
static constexpr PxReal AVBD_JOINT_RHO_MAX = 1.0e8f;
static constexpr PxReal AVBD_JOINT_BETA_ANGULAR_SCALE = 0.01f;
static constexpr PxReal AVBD_POINT_LOCK_PENALTY = 1.0e6f;
static constexpr PxReal AVBD_POINT_LOCK_DUAL_DECAY = 0.99f;
static constexpr PxReal AVBD_JOINT_ALPHA = 0.99f;
static constexpr PxReal AVBD_JOINT_GAMMA = 0.999f;

struct PairEndpoint
{
	PxVec3 p;
	PxVec3 pHat;
	PxVec3 pStart;
	PxVec3 invInertia;
	PxQuat q;
	PxQuat qStart;
	PxQuat qHat;
	PxReal invMass;
	PxReal massInvH2;
	PxReal i00, i11, i22, i01, i02, i12;
};

struct PairRowData
{
	PxVec3 jLinA[6];
	PxVec3 jAngA[6];
	PxVec3 jAngB[6];
	PxReal error[6];
	PxReal lambda[6];
	PxReal rho[6];
};

struct PairDelta
{
	PxReal x[2][6];
};

struct Pose
{
	PxVec3 p;
	PxQuat q;
};

__device__ __forceinline__ PxMat33 symInertiaMat(const PairEndpoint& e)
{
	return PxMat33(
		PxVec3(e.i00, e.i01, e.i02),
		PxVec3(e.i01, e.i11, e.i12),
		PxVec3(e.i02, e.i12, e.i22));
}

__device__ __forceinline__ PxMat33 primalInertiaMat(const AvbdGpuBodyPrimal& bp)
{
	return PxMat33(
		PxVec3(bp.i00, bp.i01, bp.i02),
		PxVec3(bp.i01, bp.i11, bp.i12),
		PxVec3(bp.i02, bp.i12, bp.i22));
}

__device__ __forceinline__ PxReal warmLambda(PxReal previous)
{
	return previous * AVBD_JOINT_ALPHA * AVBD_JOINT_GAMMA;
}

__device__ __forceinline__ PxReal warmRho(PxReal previous)
{
	return PxClamp(previous * AVBD_JOINT_GAMMA, AVBD_JOINT_RHO, AVBD_JOINT_RHO_MAX);
}

__device__ __forceinline__ PxReal endpointMobility(PxReal invMass, const PxVec3& invInertia, const PxQuat& qStart,
	const PxVec3& jLin, const PxVec3& jAng)
{
	if (!(invMass > 0.0f))
		return 0.0f;
	const PxVec3 jAngLocal = qStart.rotateInv(jAng);
	return invMass * jLin.magnitudeSquared() +
		jAngLocal.x * jAngLocal.x * invInertia.x +
		jAngLocal.y * jAngLocal.y * invInertia.y +
		jAngLocal.z * jAngLocal.z * invInertia.z;
}

__device__ __forceinline__ PxReal hardJointPenalty(bool pointLock, PxReal rowRho,
	const PxVec3& jLinA, const PxVec3& jAngA, const PxVec3& jLinB, const PxVec3& jAngB,
	PxReal invMassA, const PxVec3& invInertiaA, const PxQuat& qStartA,
	PxReal invMassB, const PxVec3& invInertiaB, const PxQuat& qStartB,
	PxReal invH2, PxReal* dualStep = NULL)
{
	if (dualStep)
		*dualStep = rowRho;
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
	const PxReal mobility =
		endpointMobility(invMassA, invInertiaA, qStartA, jLinA, jAngA) +
		endpointMobility(invMassB, invInertiaB, qStartB, jLinB, jAngB);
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

__device__ __forceinline__ void updateEqualityDual(bool pointLock, const PxVec3& jLinA, const PxVec3& jLinB,
	PxReal dualStep, PxReal C, PxReal& lambda, PxReal& rho)
{
	const PxReal retention = pointLock ? AVBD_POINT_LOCK_DUAL_DECAY : 1.0f;
	PxReal next = lambda * retention + dualStep * C;
	next = PxMin(PX_MAX_F32, PxMax(-PX_MAX_F32, next));
	lambda = next;
	if (!pointLock && next > -PX_MAX_F32 && next < PX_MAX_F32)
	{
		const bool angularRow = (jLinA.magnitudeSquared() < 1.0e-12f && jLinB.magnitudeSquared() < 1.0e-12f);
		const PxReal rowBeta = angularRow ? (AVBD_JOINT_BETA * AVBD_JOINT_BETA_ANGULAR_SCALE) : AVBD_JOINT_BETA;
		rho = PxMin(AVBD_JOINT_RHO_MAX, rho + rowBeta * PxAbs(C));
	}
}

__device__ __forceinline__ void restrict6x6(PxReal (&H)[6][6], PxReal (&g)[6], PxU32 lockMask)
{
	if (!lockMask)
		return;
	for (PxU32 d = 0; d < 6; ++d)
	{
		if (lockMask & (1u << d))
		{
			for (PxU32 j = 0; j < 6; ++j)
				H[d][j] = H[j][d] = 0.0f;
			H[d][d] = 1.0f;
			g[d] = 0.0f;
		}
	}
}

__device__ __forceinline__ void reportReject(const Program& p, IterativeSolveDataAvbd& iter, PxU32 tid)
{
	avbdGridSync();
	const PxU32 reason = loadVolatile(&iter.counters->invalid);
	avbdGridSync();
	if (reason && !tid)
	{
		if (reason == 1u)
			atomicOr(&iter.counters->invalid, PxU32(mismatch));
		*p.status = reason;
		__threadfence_system();
	}
}

// ============================================================================
// Mode A: Compact low-register disjoint pair solver (N = 3 spherical, N = 6 fixed)
// ============================================================================

template <int N, bool dual>
__device__ __forceinline__ bool buildPairGeometry(const PxTransform (&anchor)[2], const PxVec3& distance,
	const PairEndpoint (&body)[2], Partial& h, PairRowData& rows, Wrench& load, PxReal dt, PxReal invH2)
{
	const PairEndpoint& a = body[0];
	const PairEndpoint& b = body[1];
	const PxVec3 halfD = distance * 0.5f;
	const PxVec3 armA = a.q.rotate(anchor[0].p);
	const PxVec3 armB = b.q.rotate(anchor[1].p);
	const PxVec3 frameAp = (halfD + armA) + a.p;
	const PxVec3 frameBp = (armB - halfD) + b.p;
	const PxVec3 diff = frameAp - frameBp;

	PxMat33 linBasis;
	PxVec3 angRows[3];
	PxVec3 angErr(0.0f);
	if (N == 6)
	{
		const PxQuat qA = a.q * anchor[0].q;
		PxQuat qB = b.q * anchor[1].q;
		if (qA.dot(qB) < 0.0f)
			qB = -qB;
		linBasis = PxMat33(qA);
		computeJacobianAxes(angRows, qA, qB);
		angErr = -(qA.getConjugate() * qB).getImaginaryPart();
	}

	PxVec3 angTorque(0.0f);
	for (int i = 0; i < N; ++i)
	{
		PxVec3 jLinA(0.0f), jAngA(0.0f), jAngB(0.0f);
		PxReal C = 0.0f;
		if (N == 3)
		{
			jLinA = PxVec3(i == 0 ? 1.0f : 0.0f, i == 1 ? 1.0f : 0.0f, i == 2 ? 1.0f : 0.0f);
			jAngA = armA.cross(jLinA);
			jAngB = armB.cross(-jLinA);
			C = diff[i];
		}
		else if (i < 3)
		{
			jLinA = linBasis[i];
			jAngA = armA.cross(jLinA);
			jAngB = -(armB.cross(jLinA));
			C = jLinA.dot(diff);
		}
		else
		{
			jAngA = angRows[i - 3];
			jAngB = -jAngA;
			C = angErr[i - 3];
		}

		PxReal lam = h.lambda[i];
		PxReal rho = h.rho[i];
		PxReal tau = rho;
		const PxReal penalty = hardJointPenalty(N == 3, rho, jLinA, jAngA, -jLinA, jAngB,
			a.invMass, a.invInertia, a.qStart, b.invMass, b.invInertia, b.qStart, invH2, &tau);
		if (!(penalty > 0.0f) || !PxIsFinite(penalty) || !PxIsFinite(C))
			return false;
		if (dual)
		{
			updateEqualityDual(N == 3, jLinA, -jLinA, tau, C, lam, rho);
			h.lambda[i] = lam;
			h.rho[i] = rho;
			if (!PxIsFinite(lam) || !PxIsFinite(rho))
				return false;
			if (i >= 3)
				angTorque += jAngA * (-lam);
		}
		rows.jLinA[i] = jLinA;
		rows.jAngA[i] = jAngA;
		rows.jAngB[i] = jAngB;
		rows.error[i] = C;
		rows.lambda[i] = lam;
		rows.rho[i] = PxMax(rho, penalty);
	}
	if (dual)
	{
		load.force = avbdAcceptedPairForce(a, b, dt);
		load.torque = angTorque;
	}
	return true;
}

template <int N>
__device__ __noinline__ bool solvePairProposal(const PairEndpoint (&body)[2], const PxVec3& distance,
	const PairRowData& rows, PairDelta& deltaOut, PairDelta& gradOut)
{
	PxReal mass[2], rot[2][3][3], g[2][6];
	for (int b = 0; b < 2; ++b)
	{
		const PairEndpoint& e = body[b];
		if (!(e.massInvH2 > 0.0f) || !PxIsFinite(e.massInvH2))
			return false;
		const AvbdRotationPotential r = avbdRotationInertialPotential(e.qHat, e.q, symInertiaMat(e));
		mass[b] = e.massInvH2 + kReg;
		const PxVec3 linG = (e.p - e.pHat) * e.massInvH2;
		for (int i = 0; i < 3; ++i)
		{
			g[b][i] = linG[i];
			g[b][3 + i] = r.gradient[i];
			for (int j = 0; j < 3; ++j)
				rot[b][i][j] = r.gaussNewton[i][j] + (i == j ? kReg : 0.0f);
		}
	}

	// Assemble total gradient before free-rotation restriction.
	for (int b = 0; b < 2; ++b)
	{
		for (int k = 0; k < 6; ++k)
			gradOut.x[b][k] = g[b][k];
	}
	for (int r = 0; r < N; ++r)
	{
		const PxReal mult = rows.lambda[r] + rows.rho[r] * rows.error[r];
		for (int k = 0; k < 3; ++k)
		{
			gradOut.x[0][k] += mult * rows.jLinA[r][k];
			gradOut.x[1][k] -= mult * rows.jLinA[r][k];
			gradOut.x[0][3 + k] += mult * rows.jAngA[r][k];
			gradOut.x[1][3 + k] += mult * rows.jAngB[r][k];
		}
	}

	// Factor pair common-rotation inertia W to project free common rotation.
	const PxReal mu = mass[0] * mass[1] / (mass[0] + mass[1]);
	const PxReal r2 = distance.magnitudeSquared();
	PxReal w[3][3];
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			w[i][j] = rot[0][i][j] + rot[1][i][j] + mu * ((i == j ? r2 : 0.0f) - distance[i] * distance[j]);
	if (!pairFactor(w, 3))
		return false;

	// Factor per-body angular inertia L[b] and whiten gradients.
	PxReal L[2][3][3], ig[2][3], inv[2];
	for (int b = 0; b < 2; ++b)
	{
		inv[b] = 1.0f / mass[b];
		for (int i = 0; i < 3; ++i)
		{
			ig[b][i] = g[b][3 + i];
			for (int k = 0; k <= i; ++k)
				L[b][i][k] = rot[b][i][k];
		}
		if (!pairFactor(L[b], 3))
			return false;
		lower(L[b], ig[b]);
	}

	const PxReal scale = PxSqrt(inv[0] + inv[1]);
	PxReal u[9];
	for (int i = 0; i < 3; ++i)
	{
		u[i] = (inv[0] * g[0][i] - inv[1] * g[1][i]) / scale;
		u[i + 3] = ig[0][i];
		u[i + 6] = ig[1][i];
	}

	PxReal Y[N][9], rhs[N], S[N][N];
	for (int r = 0; r < N; ++r)
	{
		if (!(rows.rho[r] > 0.0f) || !PxIsFinite(rows.rho[r]))
			return false;
		PxVec3 pVec = rows.jLinA[r];
		PxVec3 aVec = rows.jAngA[r];
		PxVec3 bVec = rows.jAngB[r];

		// Project free common rotation out of this row Jacobian directly.
		PxReal cm[3];
		for (int i = 0; i < 3; ++i)
		{
			const int j = (i + 1) % 3, k = (i + 2) % 3;
			cm[i] = aVec[i] + bVec[i] + distance[j] * pVec[k] - distance[k] * pVec[j];
		}
		pairBacksolve(w, cm, 3);
		for (int i = 0; i < 3; ++i)
		{
			const int j = (i + 1) % 3, k = (i + 2) % 3;
			pVec[i] -= mu * (cm[j] * distance[k] - cm[k] * distance[j]);
			for (int c = 0; c < 3; ++c)
			{
				aVec[i] -= rot[0][i][c] * cm[c];
				bVec[i] -= rot[1][i][c] * cm[c];
			}
		}

		const PxReal compliance = 1.0f / rows.rho[r];
		PxReal v = rows.error[r] + compliance * rows.lambda[r];
		for (int i = 0; i < 3; ++i)
		{
			Y[r][i] = pVec[i] * scale;
			Y[r][i + 3] = aVec[i];
			Y[r][i + 6] = bVec[i];
		}
		lower(L[0], Y[r] + 3);
		lower(L[1], Y[r] + 6);
		for (int i = 0; i < 3; ++i)
			v -= Y[r][i] * u[i];
		for (int i = 3; i < 6; ++i)
			v -= paired(Y[r][i], u[i], Y[r][i + 3], u[i + 3]);
		rhs[r] = v;
		for (int k = 0; k <= r; ++k)
		{
			PxReal hVal = (k == r) ? compliance : 0.0f;
			for (int i = 0; i < 3; ++i)
				hVal += Y[r][i] * Y[k][i];
			for (int i = 3; i < 6; ++i)
				hVal += paired(Y[r][i], Y[k][i], Y[r][i + 3], Y[k][i + 3]);
			S[r][k] = hVal;
		}
	}

	if (!pairFactor(S, N))
		return false;
	pairBacksolve(S, rhs, N);

	for (int i = 0; i < 3; ++i)
	{
		PxReal t = 0.0f, p0 = -ig[0][i], p1 = -ig[1][i];
		for (int r = 0; r < N; ++r)
		{
			t += Y[r][i] * rhs[r];
			p0 -= Y[r][i + 3] * rhs[r];
			p1 -= Y[r][i + 6] * rhs[r];
		}
		t /= scale;
		deltaOut.x[0][i] = (-g[0][i] - t) * inv[0];
		deltaOut.x[1][i] = (-g[1][i] + t) * inv[1];
		deltaOut.x[0][i + 3] = p0;
		deltaOut.x[1][i + 3] = p1;
	}
	upper(L[0], deltaOut.x[0] + 3);
	upper(L[1], deltaOut.x[1] + 3);

	for (int b = 0; b < 2; ++b)
		for (int i = 0; i < 6; ++i)
			if (!PxIsFinite(deltaOut.x[b][i]))
				return false;
	return true;
}

template <int N>
__device__ __forceinline__ double pairChangeEnergy(const PairEndpoint (&body)[2], const PxTransform (&anchor)[2],
	const PairRowData& rows, const Pose (&p)[2], const Pose (&orig)[2])
{
	const PxReal differentialScale = (N == 3) ? 1.0f : 18446744073709551616.0f;
	double delta = 0.0;
	PxVec3 displacement[2], rotation[2];
	for (int b = 0; b < 2; ++b)
	{
		const PairEndpoint& e = body[b];
		const PxVec3 dp = p[b].p - orig[b].p;
		const PxVec3 err = orig[b].p - e.pHat;
		delta += double(e.massInvH2) * dotWide(dp, err + dp * 0.5f);
		const PxMat33 inertia = symInertiaMat(e);
		const PxQuat dq = p[b].q - orig[b].q;
		const PxVec3 mid = (orig[b].q * e.qHat.getConjugate()).getImaginaryPart() * 2.0f;
		const PxVec3 dr = (dq * e.qHat.getConjugate()).getImaginaryPart() * 2.0f;
		delta += dotWide(dr, inertia * (mid + dr * 0.5f));
		if (N == 3)
		{
			const PxVec3 arm = anchor[b].p;
			const PxQuat sum = p[b].q + orig[b].q;
			const PxVec3 u = dq.getImaginaryPart(), v = sum.getImaginaryPart();
			const PxVec3 shift =
				arm * (2.0f * dq.w * sum.w) + (u * sum.w + v * dq.w).cross(arm) + u * v.dot(arm) + v * u.dot(arm);
			displacement[b] = dp + shift;
		}
		else
		{
			displacement[b] = dp * differentialScale;
			const PxVec3 d = ((dq * differentialScale) * orig[b].q.getConjugate()).getImaginaryPart();
			rotation[b] = d * (p[b].q.dot(orig[b].q) < 0.0f ? -2.0f : 2.0f);
		}
	}
	for (int i = 0; i < N; ++i)
	{
		PxReal dc;
		if (N == 3)
			dc = (displacement[0] - displacement[1])[i];
		else
			dc = bilateral(0.0f, rows.jLinA[i], rows.jAngA[i], rows.jAngB[i], displacement, rotation);
		const PxReal conjugate = rows.lambda[i] + rows.rho[i] * rows.error[i];
		const double change = double(dc) / differentialScale;
		delta += change * (conjugate + 0.5f * rows.rho[i] * change);
	}
	return delta;
}

template <int N>
__device__ __noinline__ bool admitPairStep(const PairEndpoint (&body)[2], const PxTransform (&anchor)[2],
	const PairRowData& rows, const PairDelta& delta, const PairDelta& grad, Pose (&accepted)[2])
{
	Pose orig[2], trial[2];
	for (int b = 0; b < 2; ++b)
	{
		orig[b].p = body[b].p;
		orig[b].q = body[b].q;
	}
	PxU32 kind = 2u;
	PxReal fraction = 1.0f;
#pragma unroll 1
	for (int iterIdx = 0; iterIdx < 16; ++iterIdx, fraction *= 0.5f)
	{
		bool changed = false, finite = true;
		double slope = 0.0;
		for (int b = 0; b < 2; ++b)
		{
			const PxReal* x = delta.x[b];
			trial[b] = orig[b];
			changed |= retractStored(trial[b], PxVec3(x[0], x[1], x[2]) * fraction, PxVec3(x[3], x[4], x[5]) * fraction);
			finite &= trial[b].p.isFinite() && trial[b].q.isFinite();
			const PxVec3 dp = trial[b].p - orig[b].p;
			const PxVec3 angle = angularWork(orig[b].q, trial[b].q);
			for (int k = 0; k < 3; ++k)
				slope += double(grad.x[b][k]) * dp[k] + double(grad.x[b][k + 3]) * angle[k];
		}
		if (finite && changed && trial[0].q == orig[0].q && trial[1].q == orig[1].q &&
			(slope >= 0.0 || delta.x[0][3] != 0.0f || delta.x[0][4] != 0.0f || delta.x[0][5] != 0.0f ||
			 delta.x[1][3] != 0.0f || delta.x[1][4] != 0.0f || delta.x[1][5] != 0.0f))
		{
			const PxReal ia = 1.0f / body[0].massInvH2, ib = 1.0f / body[1].massInvH2;
			const PxReal mobility = ia + ib;
			const PxVec3 gradient = PxVec3(grad.x[0][0], grad.x[0][1], grad.x[0][2]) * ia -
				PxVec3(grad.x[1][0], grad.x[1][1], grad.x[1][2]) * ib;
			PxVec3 relative(0.0f);
			for (int r = 0; r < 3; ++r)
			{
				const PxVec3 n = rows.jLinA[r];
				relative -= n * (n.dot(gradient) / (1.0f + mobility * rows.rho[r]));
			}
			slope = 0.0;
			changed = false;
			const PxVec3 unit = relative * (fraction / mobility);
			for (int b = 0; b < 2; ++b)
			{
				trial[b].p = orig[b].p + unit * (b ? -ib : ia);
				const PxVec3 dp = trial[b].p - orig[b].p;
				changed |= (trial[b].p != orig[b].p);
				finite &= trial[b].p.isFinite();
				for (int k = 0; k < 3; ++k)
					slope += double(grad.x[b][k]) * dp[k];
			}
		}
		if (!changed)
		{
			kind = 0u;
			break;
		}
		if (!finite)
			continue;
		const double value = pairChangeEnergy<N>(body, anchor, rows, trial, orig);
		if (!PxIsFinite(value) || !PxIsFinite(slope))
			return false;
		if (slope <= 0.0 && value <= 1.0e-4 * slope)
		{
			kind = 1u;
			break;
		}
	}
	if (kind == 2u)
		return false;
	for (int b = 0; b < 2; ++b)
	{
		accepted[b] = (kind == 1u) ? trial[b] : orig[b];
		if (!(accepted[b].q.dot(body[b].qStart) > 0.0f))
			return false;
	}
	return true;
}

template <int N>
__device__ __noinline__ bool sweepDisjointPair(const Program& p, const IterativeSolveDataAvbd& iter,
	PxU32 id, PxU32 it, PxReal dt, PxReal invDt)
{
	Work& w = p.work[id];
	const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
	const History& hist = p.history[w.slot];
	const PxReal invH2 = invDt * invDt;

	bool warm = (it == 0u) && (hist.mask == j.locked) && (hist.revision == p.revision) && (hist.wb == w.wb);
	PairEndpoint body[2];
	PxTransform anchor[2];
	PxVec3 startPos[2], startVel[2];
	for (int b = 0; b < 2; ++b)
	{
		const AvbdGpuBodyCold& bc = iter.bodiesCold[w.solver[b]];
		const AvbdGpuBodyPrimal& bp = iter.bodiesPrimal[w.solver[b]];
		anchor[b] = j.c2b[b];
		if (!(bc.invMass > 0.0f) || !PxIsFinite(bc.invMass) || !bc.invInertia.isFinite() || bc.invInertia.minElement() <= 0.0f ||
			!bc.startPose.p.isFinite() || !bc.startPose.q.isUnit() || !bc.velocity.isFinite() || !bc.angularVelocity.isFinite() ||
			!anchor[b].isValid())
			return false;
		warm = warm && (hist.node[b] == bc.nodeIndex) && (anchor[b].p == hist.anchor[b].p) && (anchor[b].q == hist.anchor[b].q);
		startPos[b] = bc.startPose.p;
		startVel[b] = bc.velocity;
		body[b].invMass = bc.invMass;
		body[b].invInertia = bc.invInertia;
		body[b].qStart = bc.startPose.q;
		body[b].qHat = bp.rotationTarget;
		body[b].massInvH2 = bp.massInvH2;
		body[b].i00 = bp.i00;
		body[b].i11 = bp.i11;
		body[b].i22 = bp.i22;
		body[b].i01 = bp.i01;
		body[b].i02 = bp.i02;
		body[b].i12 = bp.i12;
	}

	const PxVec3 distance = startPos[0] - startPos[1];
	const AvbdPairOrigin origin(startVel[0], startVel[1], dt);
	Partial h;
	if (it == 0u)
	{
		for (int i = 0; i < N; ++i)
		{
			h.lambda[i] = warm ? warmLambda(hist.lambda[i]) : 0.0f;
			h.rho[i] = (N == 3) ? AVBD_POINT_LOCK_PENALTY : (warm ? warmRho(hist.rho[i]) : AVBD_JOINT_RHO);
		}
	}
	else
		h = w.partial;

	for (int b = 0; b < 2; ++b)
	{
		body[b].pStart = origin.start;
		body[b].pHat = origin.target(b);
		body[b].p = (it == 0u) ? body[b].pHat : h.p[b];
		body[b].q = (it == 0u) ? body[b].qHat : h.q[b];
	}

	PairRowData rows;
	Wrench wrench = { PxVec3(0.0f), PxVec3(0.0f) };
	if (!buildPairGeometry<N, false>(anchor, distance, body, h, rows, wrench, dt, invH2))
		return false;

	PairDelta delta, grad;
	if (!solvePairProposal<N>(body, distance, rows, delta, grad))
		return false;

	Pose accepted[2];
	if (!admitPairStep<N>(body, anchor, rows, delta, grad, accepted))
		return false;

	for (int b = 0; b < 2; ++b)
	{
		body[b].p = accepted[b].p;
		body[b].q = accepted[b].q;
	}

	if (!buildPairGeometry<N, true>(anchor, distance, body, h, rows, wrench, dt, invH2))
		return false;

	if (it + 1u < AVBD_GPU_ITERATIONS)
	{
		for (int b = 0; b < 2; ++b)
		{
			h.p[b] = body[b].p;
			h.q[b] = body[b].q;
		}
		for (int i = N; i < 6; ++i)
			h.lambda[i] = h.rho[i] = 0.0f;
		w.partial = h;
		return true;
	}

	if (!wrench.force.isFinite() || !wrench.torque.isFinite())
		return false;
	for (int b = 0; b < 2; ++b)
	{
		Body& dst = w.next.end[b];
		jointLane::poseVelocity(body[b], invDt, dst.v, dst.w);
		dst.p = startPos[b] + (body[b].p - body[b].pStart);
		dst.q = body[b].q;
		if (!dst.p.isFinite() || !dst.q.isUnit() || !dst.v.isFinite() || !dst.w.isFinite())
			return false;
	}
	for (int i = 0; i < 6; ++i)
	{
		w.next.lambda[i] = (i < N) ? h.lambda[i] : 0.0f;
		w.next.rho[i] = (i < N) ? h.rho[i] : 0.0f;
	}
	w.reaction = wrench;
	return true;
}

__device__ __forceinline__ void commitDisjointPair(const Program& p, const PxgSolverCoreDesc& sc,
	IterativeSolveDataAvbd& iter, PxU32 id, PxReal dt)
{
	const Work& w = p.work[id];
	if (w.flags & eWORK_HYBRID_SKIP)
		return;
	const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
	History& h = p.history[w.slot];
	h.mask = j.locked;
	h.revision = p.revision;
	h.wb = w.wb;
	for (int e = 0; e < 2; ++e)
	{
		const PxU32 b = w.solver[e];
		const Body& end = w.next.end[e];
		iter.livePoses[b].p = end.p;
		iter.livePoses[b].q = end.q;
		iter.velocities[b] = { end.v, end.w };
		h.node[e] = iter.bodiesCold[b].nodeIndex;
		h.anchor[e] = j.c2b[e];
	}
	for (int k = 0; k < 6; ++k)
	{
		h.lambda[k] = w.next.lambda[k];
		h.rho[k] = w.next.rho[k];
	}
	PxgConstraintWriteback& out = sc.constraintWriteBack[w.wb];
	const PxVec3 v = w.reaction.force * dt;
	const PxVec3 a = w.reaction.torque * dt;
	out.linearImpulse_broken = make_float4(v.x, v.y, v.z, 0.0f);
	out.angularImpulse = make_float4(a.x, a.y, a.z, 0.0f);
}

// ============================================================================
// Mode B: Coupled joint trees (TreeMetric) + multi-warp Schur networks (span67)
// ============================================================================

struct SetupShared
{
	PxU32 claimedGid;
	PxU32 nodeList[129];
	PxU32 edgeRows[128];
	PxU8 starEdge[129][4];
	PxU8 starDeg[129];
	PxU8 starMask[129];
	EdgePattern<128>::Bits adj128[128];
	EdgePattern<128>::Bits bucket128[9];
};

__device__ __noinline__ void discoverNetworkComponent(const Program& p, IterativeSolveDataAvbd& iter,
	PxU32 seedGid, PxU32 numJointGroups, SetupShared& sh)
{
	const CoupledGroup& seed = p.groups[seedGid];
	if (iter.counters->numRows == 0u)
		return; // Free contactless multi-joint tree (netKind = eGROUP_FREE_TREE).

	// Quick check: count contacts on seed group and detect static-only >4 contact pair.
	PxU32 seedContacts = 0u;
	bool seedHasDynamicPeer = false;
	for (PxU32 bi = 0; bi < seed.numBodies; ++bi)
	{
		const PxU32 b = seed.bodies[bi];
		const PxU32 begin = iter.bodyOffsets[b], end = iter.bodyOffsets[b + 1u];
		for (PxU32 s = begin; s < end; ++s)
		{
			const PxU32 r = iter.bodyRowIndices[s];
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
			const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
			if (other != PX_MAX_U32 && other != 0u)
			{
				if (!iter.livePoses[other].isDynamic)
				{
					atomicExch(&p.state->anyGeneral, 1u);
					return;
				}
				seedHasDynamicPeer = true;
			}
			++seedContacts;
		}
	}
	if (seedContacts == 0u)
		return; // Free contactless multi-joint tree (netKind = eGROUP_FREE_TREE).

	// Static-only streaming path for a single pair with > 4 static contacts (e.g., box on plane).
	if (!seedHasDynamicPeer && seedContacts > kMaxPortsPerGroup &&
		seed.numBodies == 2u && seed.numJoints == 1u && seedContacts <= kMaxStaticStreamContacts)
	{
		if (iter.bodiesCold[seed.bodies[0]].lockFlags || iter.bodiesCold[seed.bodies[1]].lockFlags)
		{
			atomicExch(&p.state->anyGeneral, 1u);
			return;
		}
		p.groups[seedGid].netKind = eGROUP_STATIC_STREAM;
		p.groups[seedGid].numPorts = seedContacts;
		for (PxU32 bi = 0; bi < 2u; ++bi)
		{
			const PxU32 b = seed.bodies[bi];
			for (PxU32 s = iter.bodyOffsets[b]; s < iter.bodyOffsets[b + 1u]; ++s)
			{
				const PxU32 r = iter.bodyRowIndices[s];
				atomicOr(&iter.rowsPrimal[r].flags, PxU32(eAVBD_GPU_ROW_COUPLED_JOINT));
			}
		}
		return;
	}

	// Bounded BFS over contact edges starting from seedGid.
	// Canonical emitter: lowest JointGroup ID in the connected component.
	PxU32 numNodes = 1u;
	PxU32 numEdges = 0u;
	sh.nodeList[0] = seedGid;
	sh.starDeg[0] = 0u;
	sh.starMask[0] = 0u;

	for (PxU32 ni = 0u; ni < numNodes; ++ni)
	{
		const PxU32 code = sh.nodeList[ni];
		const bool isFreeBody = (code & 0x80000000u) != 0u;
		const PxU32 bodyCount = isFreeBody ? 1u : p.groups[code].numBodies;

		for (PxU32 bi = 0u; bi < bodyCount; ++bi)
		{
			const PxU32 b = isFreeBody ? (code & 0x7FFFFFFFu) : p.groups[code].bodies[bi];
			const PxU32 begin = iter.bodyOffsets[b], end = iter.bodyOffsets[b + 1u];
			for (PxU32 s = begin; s < end; ++s)
			{
				const PxU32 r = iter.bodyRowIndices[s];
				const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
				const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
				if (other == b)
				{
					atomicExch(&p.state->anyGeneral, 1u);
					return;
				}
				PxU32 peerCode = PX_MAX_U32;
				if (other != PX_MAX_U32 && other != 0u)
				{
					if (!iter.livePoses[other].isDynamic)
					{
						atomicExch(&p.state->anyGeneral, 1u);
						return;
					}
					const PxU32 peerGid = p.bodyGroupId[other];
					if (peerGid < numJointGroups)
					{
						if (peerGid == code)
						{
							atomicExch(&p.state->anyGeneral, 1u);
							return; // internal contact within same equality group
						}
						if (peerGid < seedGid)
							return; // earlier JointGroup will emit this component
						peerCode = peerGid;
					}
					else
					{
						peerCode = 0x80000000u | other;
					}
				}

				// Locate or insert edge r.
				PxU32 eIdx = 0u;
				while (eIdx < numEdges && sh.edgeRows[eIdx] != r)
					++eIdx;
				const bool firstVisit = (eIdx == numEdges);
				if (firstVisit)
				{
					if (numEdges >= kMaxNetEdges128)
					{
						atomicExch(&p.state->anyGeneral, 1u);
						return;
					}
					sh.edgeRows[numEdges++] = r;
				}
				const PxU32 deg = sh.starDeg[ni];
				if (deg >= kMaxPortsPerGroup)
				{
					atomicExch(&p.state->anyGeneral, 1u);
					return;
				}
				sh.starEdge[ni][deg] = PxU8(eIdx);
				if (firstVisit)
					sh.starMask[ni] |= PxU8(1u << deg);
				sh.starDeg[ni] = PxU8(deg + 1u);

				if (peerCode != PX_MAX_U32)
				{
					PxU32 pIdx = 0u;
					while (pIdx < numNodes && sh.nodeList[pIdx] != peerCode)
						++pIdx;
					if (pIdx == numNodes)
					{
						if (numNodes >= 129u)
						{
							atomicExch(&p.state->anyGeneral, 1u);
							return;
						}
						sh.nodeList[numNodes] = peerCode;
						sh.starDeg[numNodes] = 0u;
						sh.starMask[numNodes] = 0u;
						++numNodes;
					}
				}
			}
		}
	}

	// Canonical emitter reached the complete component! Allocate free-body groups, ports, and network tile.
	for (PxU32 ni = 0u; ni < numNodes; ++ni)
	{
		const PxU32 code = sh.nodeList[ni];
		if (code & 0x80000000u)
		{
			const PxU32 fb = code & 0x7FFFFFFFu;
			const PxU32 fgid = atomicAdd(&p.state->numGroups, 1u);
			if (fgid >= p.maxGroups)
			{
				atomicExch(&p.state->anyGeneral, 1u);
				return;
			}
			CoupledGroup& fg = p.groups[fgid];
			fg.bodies[0] = fb;
			fg.numBodies = 1u;
			fg.numJoints = 0u;
			fg.numEqRows = 0u;
			fg.numPorts = 0u;
			fg.netKind = 0u;
			fg.netIndex = 0u;
			fg.portIndex = 0u;
			fg.starIndex = 0u;
			sh.nodeList[ni] = fgid;
		}
	}

	const PxU32 portBase = atomicAdd(&p.state->numPorts, numNodes);
	if (portBase + numNodes > p.maxPorts)
	{
		atomicExch(&p.state->anyGeneral, 1u);
		return;
	}

	const bool useWide = (numEdges > kMaxNetEdges32);
	PxU32 netIdx = 0u;
	if (!useWide)
	{
		netIdx = atomicAdd(&p.state->numNets32, 1u);
		if (netIdx >= p.maxNets32)
		{
			atomicExch(&p.state->anyGeneral, 1u);
			return;
		}
		CoupledNet<32>& net = p.nets32[netIdx];
		net.plan.nodes = numNodes;
		net.plan.edges = numEdges;
		net.portOffset = portBase;
		for (PxU32 ni = 0u; ni < numNodes; ++ni)
		{
			net.groupIds[ni] = sh.nodeList[ni];
			auto& st = net.plan.stars[ni];
			st.root = sh.nodeList[ni];
			st.n = sh.starDeg[ni];
			st.mask = sh.starMask[ni];
			for (PxU32 t = 0u; t < st.n; ++t)
				st.edge[t] = sh.starEdge[ni][t];
		}
		for (PxU32 e = 0u; e < numEdges; ++e)
		{
			net.rowIds[e] = sh.edgeRows[e];
			net.active[e] = 0;
			net.values[3 * e + 0] = 0.0f;
			net.values[3 * e + 1] = 0.0f;
			net.values[3 * e + 2] = 0.0f;
			net.stick[e] = 0u;
		}
		EdgePattern<32>::Bits adj32[32];
		EdgePattern<32>::Bits bucket32[9];
		if (!net.plan.compileWithScratch(adj32, bucket32))
		{
			atomicExch(&p.state->anyGeneral, 1u);
			return;
		}
	}
	else
	{
		netIdx = atomicAdd(&p.state->numNets128, 1u);
		if (netIdx >= p.maxNets128)
		{
			atomicExch(&p.state->anyGeneral, 1u);
			return;
		}
		CoupledNet<128>& net = p.nets128[netIdx];
		net.plan.nodes = numNodes;
		net.plan.edges = numEdges;
		net.portOffset = portBase;
		for (PxU32 ni = 0u; ni < numNodes; ++ni)
		{
			net.groupIds[ni] = sh.nodeList[ni];
			auto& st = net.plan.stars[ni];
			st.root = sh.nodeList[ni];
			st.n = sh.starDeg[ni];
			st.mask = sh.starMask[ni];
			for (PxU32 t = 0u; t < st.n; ++t)
				st.edge[t] = sh.starEdge[ni][t];
		}
		for (PxU32 e = 0u; e < numEdges; ++e)
		{
			net.rowIds[e] = sh.edgeRows[e];
			net.active[e] = 0;
			net.values[3 * e + 0] = 0.0f;
			net.values[3 * e + 1] = 0.0f;
			net.values[3 * e + 2] = 0.0f;
			net.stick[e] = 0u;
		}
		if (!net.plan.compileWithScratch(sh.adj128, sh.bucket128))
		{
			atomicExch(&p.state->anyGeneral, 1u);
			return;
		}
	}

	for (PxU32 ni = 0u; ni < numNodes; ++ni)
	{
		CoupledGroup& g = p.groups[sh.nodeList[ni]];
		g.netKind = useWide ? eGROUP_NET128 : eGROUP_NET32;
		g.netIndex = netIdx;
		g.portIndex = portBase + ni;
		g.starIndex = ni;
		g.numPorts = sh.starDeg[ni];
		for (PxU32 t = 0u; t < sh.starDeg[ni]; ++t)
			g.portRows[t] = sh.edgeRows[sh.starEdge[ni][t]];
	}
	for (PxU32 e = 0u; e < numEdges; ++e)
	{
		const PxU32 r = sh.edgeRows[e];
		atomicOr(&iter.rowsPrimal[r].flags, PxU32(eAVBD_GPU_ROW_COUPLED_JOINT));
	}
}

__device__ __forceinline__ bool refreshCoupledJoint(const Program& p, const IterativeSolveDataAvbd& iter, PxU32 jid)
{
	const Work& w = p.work[jid];
	const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
	CoupledJointRows& jr = p.jointRows[jid];
	const PxU32 bA = w.solver[0], bB = w.solver[1];
	const AvbdGpuLivePose lpA = iter.livePoses[bA];
	const AvbdGpuLivePose lpB = iter.livePoses[bB];
	const AvbdGpuBodyCold& bcA = iter.bodiesCold[bA];
	const AvbdGpuBodyCold& bcB = iter.bodiesCold[bB];

	const PxVec3 half = (bcA.startPose.p - bcB.startPose.p) * 0.5f;
	const PxVec3 da = lpA.p - bcA.startPose.p;
	const PxVec3 db = lpB.p - bcB.startPose.p;
	const PxVec3 pa = half + da;
	const PxVec3 pb = db - half;
	const PxVec3 lostA = da - (pa - half);
	const PxVec3 lostB = db - (pb + half);

	const PxVec3 armA = lpA.q.rotate(j.c2b[0].p);
	const PxVec3 armB = lpB.q.rotate(j.c2b[1].p);
	const PxVec3 diff = ((half + armA) + da) - ((armB - half) + db);

	if (w.locked == 7u)
	{
		jr.numRows = 3u;
		for (int i = 0; i < 3; ++i)
		{
			const PxVec3 axis(i == 0 ? 1.0f : 0.0f, i == 1 ? 1.0f : 0.0f, i == 2 ? 1.0f : 0.0f);
			jr.jLinA[i] = axis;
			jr.jAngA[i] = armA.cross(axis);
			jr.jAngB[i] = armB.cross(-axis);
			jr.error[i] = diff[i] + (lostA - lostB)[i];
			if (!PxIsFinite(jr.error[i]))
				return false;
		}
		return true;
	}

	jr.numRows = 6u;
	const PxQuat qA = lpA.q * j.c2b[0].q;
	PxQuat qB = lpB.q * j.c2b[1].q;
	if (qA.dot(qB) < 0.0f)
		qB = -qB;
	const PxMat33 basis(qA);
	PxVec3 angRows[3];
	computeJacobianAxes(angRows, qA, qB);
	const PxVec3 angErr = -(qA.getConjugate() * qB).getImaginaryPart();

	for (int i = 0; i < 3; ++i)
	{
		const PxVec3 axis = basis[i];
		jr.jLinA[i] = axis;
		jr.jAngA[i] = armA.cross(axis);
		jr.jAngB[i] = -(armB.cross(axis));
		jr.error[i] = axis.dot(diff) + axis.dot(lostA - lostB);
		if (!PxIsFinite(jr.error[i]))
			return false;
	}
	for (int i = 0; i < 3; ++i)
	{
		jr.jLinA[3 + i] = PxVec3(0.0f);
		jr.jAngA[3 + i] = angRows[i];
		jr.jAngB[3 + i] = -angRows[i];
		jr.error[3 + i] = angErr[i];
		if (!PxIsFinite(jr.error[3 + i]))
			return false;
	}
	return true;
}

struct GroupScratch
{
	TreeMetric metric;
	TreeMetric::End axes[12];
	TreeProjection<4> map;
	Interface<4> face;
	PxReal cross[12][18];
	PxReal step[4][6];
	PxReal grad[4][6];
	PxReal diagH[4][6];
	PxReal inertH[4][6][6];
	PxReal eqPenalty[18];
	PxU32 eqSlotA[18];
	PxU32 eqSlotB[18];
	PxReal eqJac[18][2][6];
	PxReal origP[4][3];
	PxReal origQ[4][4];
};

union CoupledShared
{
	struct
	{
		EdgePattern<128> sym;
		EdgeFactorT<128> fac;
		PxI32 act[128];
		PxReal val[384];
		__align__(16) PxReal part[4];
	} red128;
	struct
	{
		EdgePattern<32> sym;
		EdgeFactorT<32> fac;
		PxI32 act[32];
		PxReal val[96];
	} red32[2];
	GroupScratch grp;
};

__device__ __forceinline__ void contactRowAxesForBody(const AvbdGpuRowPrimal& row, const AvbdGpuLivePose& lp,
	PxU32 b, PxVec3 (&lin)[3], PxVec3 (&ang)[3])
{
	const bool first = (row.bodyA == b);
	const PxReal sign = first ? 1.0f : -1.0f;
	const PxVec3 t1 = row.n.cross(row.t0);
	lin[0] = row.n * sign;
	lin[1] = row.t0 * sign;
	lin[2] = t1 * sign;
	if (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS)
	{
		ang[0] = PxVec3(0.0f);
	}
	else
	{
		const PxVec3 nArm = lp.q.rotate(first ? row.normalArmA : row.normalArmB);
		ang[0] = nArm.cross(lin[0]);
	}
	const PxVec3 tArm = (row.flags & eAVBD_GPU_ROW_SAME_ARMS)
		? lp.q.rotate(first ? row.normalArmA : row.normalArmB)
		: lp.q.rotate(first ? row.tangentArmA : row.tangentArmB);
	ang[1] = tArm.cross(lin[1]);
	ang[2] = tArm.cross(lin[2]);
}

__device__ __noinline__ bool coupledPrimalGroup(const Program& p, IterativeSolveDataAvbd& iter,
	PxU32 gid, PxU32 it, PxReal invH2, GroupScratch& sc, PxU32 lane)
{
	const CoupledGroup& g = p.groups[gid];
	const PxU32 nb = g.numBodies;
	const PxU32 nr = g.numEqRows;
	bool ok = true;

	// Sweep 0 initialization of joint dual state + geometry refresh.
	if (it == 0u && lane < g.numJoints)
	{
		const PxU32 jid = g.joints[lane];
		const Work& w = p.work[jid];
		const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
		const History& hist = p.history[w.slot];
		CoupledJointRows& jr = p.jointRows[jid];
		bool warm = (hist.mask == j.locked) && (hist.revision == p.revision) && (hist.wb == w.wb);
		PxU32 slotA = 0u, slotB = 0u;
		for (PxU32 s = 0u; s < nb; ++s)
		{
			if (g.bodies[s] == w.solver[0]) slotA = s;
			if (g.bodies[s] == w.solver[1]) slotB = s;
		}
		jr.bodySlotA = slotA;
		jr.bodySlotB = slotB;
		for (int e = 0; e < 2; ++e)
		{
			const AvbdGpuBodyCold& bc = iter.bodiesCold[w.solver[e]];
			warm = warm && (hist.node[e] == bc.nodeIndex) &&
				(j.c2b[e].p == hist.anchor[e].p) && (j.c2b[e].q == hist.anchor[e].q);
		}
		const bool pointLock = (w.locked == 7u);
		const PxU32 nRows = pointLock ? 3u : 6u;
		for (PxU32 k = 0u; k < 6u; ++k)
		{
			// Coupled contact groups reconstruct lambda from scratch on sweep 0;
			// contactless free trees retain warm lambda.
			jr.lambda[k] = (k < nRows && warm && g.netKind == eGROUP_FREE_TREE) ? warmLambda(hist.lambda[k]) : 0.0f;
			jr.rho[k] = (k < nRows) ? (pointLock ? AVBD_POINT_LOCK_PENALTY : (warm ? warmRho(hist.rho[k]) : AVBD_JOINT_RHO)) : 0.0f;
		}
		ok = refreshCoupledJoint(p, iter, jid);
	}
	__syncwarp();
	if (!__all_sync(0xFFFFFFFFu, ok))
		return false;

	// Step 1: Assemble per-body inertial Hessian + gradient + accepted contact tractions.
	if (lane < nb)
	{
		const PxU32 b = g.bodies[lane];
		const AvbdGpuLivePose lp = iter.livePoses[b];
		const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
		const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		sc.origP[lane][0] = lp.p.x; sc.origP[lane][1] = lp.p.y; sc.origP[lane][2] = lp.p.z;
		sc.origQ[lane][0] = lp.q.x; sc.origQ[lane][1] = lp.q.y; sc.origQ[lane][2] = lp.q.z; sc.origQ[lane][3] = lp.q.w;

		TreeMetric::Block& blk = sc.metric.blocks[lane];
		blk.lock = bc.lockFlags & 0x3fu;
		const AvbdRotationPotential rot = avbdRotationInertialPotential(bp.rotationTarget, lp.q, primalInertiaMat(bp));
		const PxVec3 linG = (lp.p - bp.target) * bp.massInvH2;
		for (int i = 0; i < 6; ++i)
		{
			for (int j = 0; j < 6; ++j)
				blk.L[i][j] = 0.0f;
		}
		blk.L[0][0] = blk.L[1][1] = blk.L[2][2] = bp.massInvH2;
		for (int i = 0; i < 3; ++i)
		{
			blk.drive[i] = linG[i];
			blk.drive[3 + i] = rot.gradient[i];
			for (int j = 0; j < 3; ++j)
				blk.L[3 + i][3 + j] = rot.gaussNewton[i][j];
		}
		restrict6x6(blk.L, blk.drive, blk.lock);
		for (int i = 0; i < 6; ++i)
			blk.L[i][i] += kReg;

		// Add accepted contact tractions from incident NP rows on this body.
		if (g.netKind != eGROUP_FREE_TREE && iter.counters->numRows > 0u)
		{
			const PxU32 cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
			for (PxU32 s = cBegin; s < cEnd; ++s)
			{
				const PxU32 r = iter.bodyRowIndices[s];
				const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
				const PxVec3 f = iter.duals[r].force;
				PxVec3 lin[3], ang[3];
				contactRowAxesForBody(row, lp, b, lin, ang);
				const PxU32 numAxes = (row.friction > 0.0f) ? 3u : 1u;
				for (PxU32 ax = 0u; ax < numAxes; ++ax)
				{
					const PxReal load = f[ax];
					if (load == 0.0f)
						continue;
					for (int k = 0; k < 3; ++k)
					{
						if (!(blk.lock & (1u << k)))
							blk.drive[k] += load * lin[ax][k];
						if (!(blk.lock & (1u << (3 + k))))
							blk.drive[3 + k] += load * ang[ax][k];
					}
				}
			}
		}

		for (int i = 0; i < 6; ++i)
		{
			sc.grad[lane][i] = blk.drive[i];
			sc.diagH[lane][i] = blk.L[i][i];
			for (int j = 0; j < 6; ++j)
				sc.inertH[lane][i][j] = blk.L[i][j];
		}
		ok = sc.metric.factorBlock(lane);
	}

	// Step 2: Populate equality rows into TreeMetric (parallel across lanes < nr).
	if (lane < nr)
	{
		PxU32 cursor = 0u, jLocal = 0u, rLocal = 0u;
		for (PxU32 ji = 0u; ji < g.numJoints; ++ji)
		{
			const PxU32 cnt = p.jointRows[g.joints[ji]].numRows;
			if (lane < cursor + cnt)
			{
				jLocal = ji;
				rLocal = lane - cursor;
				break;
			}
			cursor += cnt;
		}
		const PxU32 jid = g.joints[jLocal];
		const Work& w = p.work[jid];
		const CoupledJointRows& jr = p.jointRows[jid];
		const AvbdGpuBodyCold& bcA = iter.bodiesCold[w.solver[0]];
		const AvbdGpuBodyCold& bcB = iter.bodiesCold[w.solver[1]];
		const PxVec3 jLinA = jr.jLinA[rLocal];
		const PxVec3 jAngA = jr.jAngA[rLocal];
		const PxVec3 jAngB = jr.jAngB[rLocal];
		const PxReal penalty = hardJointPenalty(w.locked == 7u, jr.rho[rLocal],
			jLinA, jAngA, -jLinA, jAngB,
			bcA.invMass, bcA.invInertia, bcA.startPose.q,
			bcB.invMass, bcB.invInertia, bcB.startPose.q, invH2);
		if (!(penalty > 0.0f) || !PxIsFinite(penalty))
			ok = false;

		TreeMetric::Row& mr = sc.metric.rows[lane];
		mr.error = jr.error[rLocal];
		mr.compliance = (penalty > 0.0f) ? (1.0f / penalty) : 0.0f;
		mr.lambda = jr.lambda[rLocal];
		mr.end[0].slot = jr.bodySlotA;
		mr.end[1].slot = jr.bodySlotB;
		sc.eqPenalty[lane] = penalty;
		sc.eqSlotA[lane] = jr.bodySlotA;
		sc.eqSlotB[lane] = jr.bodySlotB;
		for (int k = 0; k < 3; ++k)
		{
			mr.end[0].axis[k] = sc.eqJac[lane][0][k] = jLinA[k];
			mr.end[0].axis[3 + k] = sc.eqJac[lane][0][3 + k] = jAngA[k];
			mr.end[1].axis[k] = sc.eqJac[lane][1][k] = -jLinA[k];
			mr.end[1].axis[3 + k] = sc.eqJac[lane][1][3 + k] = jAngB[k];
		}
	}
	__syncwarp();
	if (!__all_sync(0xFFFFFFFFu, ok))
		return false;

	// Accumulate total gradient & diagonal curvature per body for line search.
	if (lane < nb)
	{
		const PxU32 lockMask = sc.metric.blocks[lane].lock;
		for (PxU32 r = 0u; r < nr; ++r)
		{
			const PxReal pen = sc.eqPenalty[r];
			const PxReal mult = sc.metric.rows[r].lambda + pen * sc.metric.rows[r].error;
			for (int side = 0; side < 2; ++side)
			{
				const PxU32 slot = side ? sc.eqSlotB[r] : sc.eqSlotA[r];
				if (slot != lane)
					continue;
				for (int k = 0; k < 6; ++k)
				{
					if (lockMask & (1u << k))
						continue;
					const PxReal jVal = sc.eqJac[r][side][k];
					sc.grad[lane][k] += mult * jVal;
					sc.diagH[lane][k] += pen * jVal * jVal;
				}
			}
		}
	}
	__syncwarp();

	// Step 3: Solve TreeMetric in warp-parallel.
	if (nr > 0u)
	{
		if (lane < nr)
			ok = sc.metric.transformRow(lane, nb);
		__syncwarp();
		if (!__all_sync(0xFFFFFFFFu, ok))
			return false;
		for (PxU32 k = lane; k < nr * nr; k += 32u)
		{
			const PxU32 ri = k / nr, rj = k % nr;
			if (rj <= ri)
				sc.metric.gram(ri, rj);
		}
		__syncwarp();
		if (lane == 0u)
			ok = sc.metric.factorRows(nr);
		__syncwarp();
		if (!__all_sync(0xFFFFFFFFu, ok))
			return false;
	}

	if (lane < nb)
	{
		for (int k = 0; k < 6; ++k)
			sc.step[lane][k] = -sc.metric.blocks[lane].drive[k];
		for (PxU32 r = 0u; r < nr; ++r)
		{
			const PxReal react = sc.metric.reaction[r];
			for (int side = 0; side < 2; ++side)
			{
				const TreeMetric::End& end = sc.metric.rows[r].end[side];
				if (end.slot == lane)
					for (int k = 0; k < 6; ++k)
						sc.step[lane][k] -= end.axis[k] * react;
			}
		}
		upper(sc.metric.blocks[lane].L, sc.step[lane]);
		for (int k = 0; k < 6; ++k)
			if (!PxIsFinite(sc.step[lane][k]))
				ok = false;
	}
	__syncwarp();
	if (!__all_sync(0xFFFFFFFFu, ok))
		return false;

	// Step 4: Bounded 16-halving Armijo line search on the exact assembled quadratic model (lane 0).
	if (lane == 0u)
	{
		Pose cand[4];
		PxReal deltaAcc[4][6];
		PxReal fraction = 1.0f;
		bool diagonalSearch = false;
		bool acceptedAny = false;
#pragma unroll 1
		for (int attempt = 0; attempt < 16; ++attempt, fraction *= 0.5f)
		{
			auto doRetract = [&](bool separable, double& slopeOut, bool& changedOut, bool& finiteOut)
			{
				slopeOut = 0.0;
				changedOut = false;
				finiteOut = true;
				for (PxU32 s = 0u; s < nb; ++s)
				{
					const Pose origS = {
						PxVec3(sc.origP[s][0], sc.origP[s][1], sc.origP[s][2]),
						PxQuat(sc.origQ[s][0], sc.origQ[s][1], sc.origQ[s][2], sc.origQ[s][3])
					};
					cand[s] = origS;
					const PxU32 lockMask = sc.metric.blocks[s].lock;
					PxReal dv[6];
					for (int k = 0; k < 6; ++k)
					{
						if (lockMask & (1u << k))
							dv[k] = 0.0f;
						else if (separable)
							dv[k] = fraction * (-sc.grad[s][k] / (sc.diagH[s][k] * PxReal(6u * nb)));
						else
							dv[k] = fraction * sc.step[s][k];
					}
					changedOut |= retractStored(cand[s], PxVec3(dv[0], dv[1], dv[2]), PxVec3(dv[3], dv[4], dv[5]));
					const PxQuat qStart = iter.bodiesCold[g.bodies[s]].startPose.q;
					finiteOut &= cand[s].p.isFinite() && cand[s].q.isFinite() && (cand[s].q.dot(qStart) > 0.0f);
					const PxVec3 dp = cand[s].p - origS.p;
					const PxVec3 ang = angularWork(origS.q, cand[s].q);
					for (int k = 0; k < 3; ++k)
					{
						deltaAcc[s][k] = dp[k];
						deltaAcc[s][3 + k] = ang[k];
						slopeOut += double(sc.grad[s][k]) * dp[k] + double(sc.grad[s][3 + k]) * ang[k];
					}
				}
			};

			double slope = 0.0;
			bool changed = false, finite = true;
			doRetract(diagonalSearch, slope, changed, finite);
			if (!diagonalSearch && slope > 0.0)
				doRetract(true, slope, changed, finite);

			if (!changed)
			{
				acceptedAny = true; // converged to stored float precision
				break;
			}
			if (!finite)
				continue;

			// Model quadratic change: g^T d + 0.5 d^T H_inert d + 0.5 sum_r rho_r (J_r d)^2.
			double quad = 0.0;
			for (PxU32 s = 0u; s < nb; ++s)
			{
				for (int i = 0; i < 6; ++i)
				{
					double hd = 0.0;
					for (int j = 0; j < 6; ++j)
						hd += double(sc.inertH[s][i][j]) * double(deltaAcc[s][j]);
					quad += double(deltaAcc[s][i]) * hd;
				}
			}
			for (PxU32 r = 0u; r < nr; ++r)
			{
				double jd = 0.0;
				const PxU32 sA = sc.eqSlotA[r], sB = sc.eqSlotB[r];
				for (int k = 0; k < 6; ++k)
					jd += double(sc.eqJac[r][0][k]) * double(deltaAcc[sA][k]) +
						double(sc.eqJac[r][1][k]) * double(deltaAcc[sB][k]);
				quad += double(sc.eqPenalty[r]) * jd * jd;
			}
			const double modelChange = slope + 0.5 * quad;
			if (!PxIsFinite(modelChange) || !PxIsFinite(slope))
			{
				ok = false;
				break;
			}
			if (modelChange > 0.0)
				diagonalSearch = true;
			if (slope <= 0.0 && modelChange <= 1.0e-4 * slope)
			{
				for (PxU32 s = 0u; s < nb; ++s)
				{
					iter.livePoses[g.bodies[s]].p = cand[s].p;
					iter.livePoses[g.bodies[s]].q = cand[s].q;
				}
				acceptedAny = true;
				break;
			}
		}
		if (!acceptedAny)
			ok = false;
	}
	__syncwarp();
	if (!__all_sync(0xFFFFFFFFu, ok))
		return false;

	// Step 5: Refresh joint equality rows at the new accepted poses.
	if (lane < g.numJoints)
		ok = refreshCoupledJoint(p, iter, g.joints[lane]);
	__syncwarp();
	return __all_sync(0xFFFFFFFFu, ok);
}

// Assemble TreeMetric (compliance = 0) and project to PortResponse<4> for network groups,
// or update equality dual directly for contactless free trees (netKind == eGROUP_FREE_TREE).
__device__ __noinline__ bool coupledAssemblePortOrFreeDual(const Program& p, IterativeSolveDataAvbd& iter,
	PxU32 gid, PxReal invH2, GroupScratch& sc, PxU32 lane)
{
	const CoupledGroup& g = p.groups[gid];
	if (g.netKind == eGROUP_STATIC_STREAM)
		return true; // handled by coupledStaticStreamDual

	const PxU32 nb = g.numBodies;
	const PxU32 nr = g.numEqRows;
	const PxU32 edges = (g.netKind == eGROUP_FREE_TREE) ? 0u : g.numPorts;
	const PxU32 width = 3u * edges;
	bool ok = true;

	if (lane == 0u)
	{
		sc.face.begin(edges);
		sc.map.rows = nr;
	}
	if (lane < nb)
	{
		const PxU32 b = g.bodies[lane];
		const AvbdGpuLivePose lp = iter.livePoses[b];
		const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
		const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		TreeMetric::Block& blk = sc.metric.blocks[lane];
		blk.lock = bc.lockFlags & 0x3fu;
		const AvbdRotationPotential rot = avbdRotationInertialPotential(bp.rotationTarget, lp.q, primalInertiaMat(bp));
		const PxVec3 linG = (lp.p - bp.target) * bp.massInvH2;
		for (int i = 0; i < 6; ++i)
			for (int j = 0; j < 6; ++j)
				blk.L[i][j] = 0.0f;
		blk.L[0][0] = blk.L[1][1] = blk.L[2][2] = bp.massInvH2;
		for (int i = 0; i < 3; ++i)
		{
			blk.drive[i] = linG[i];
			blk.drive[3 + i] = rot.gradient[i];
			for (int j = 0; j < 3; ++j)
				blk.L[3 + i][3 + j] = rot.gaussNewton[i][j];
		}
		restrict6x6(blk.L, blk.drive, blk.lock);
		ok = sc.metric.factorBlock(lane);
	}
	if (lane < nr)
	{
		PxU32 cursor = 0u, jLocal = 0u, rLocal = 0u;
		for (PxU32 ji = 0u; ji < g.numJoints; ++ji)
		{
			const PxU32 cnt = p.jointRows[g.joints[ji]].numRows;
			if (lane < cursor + cnt)
			{
				jLocal = ji;
				rLocal = lane - cursor;
				break;
			}
			cursor += cnt;
		}
		const CoupledJointRows& jr = p.jointRows[g.joints[jLocal]];
		TreeMetric::Row& mr = sc.metric.rows[lane];
		mr.error = jr.error[rLocal];
		mr.compliance = 0.0f;
		mr.lambda = 0.0f;
		mr.end[0].slot = jr.bodySlotA;
		mr.end[1].slot = jr.bodySlotB;
		for (int k = 0; k < 3; ++k)
		{
			mr.end[0].axis[k] = jr.jLinA[rLocal][k];
			mr.end[0].axis[3 + k] = jr.jAngA[rLocal][k];
			mr.end[1].axis[k] = -jr.jLinA[rLocal][k];
			mr.end[1].axis[3 + k] = jr.jAngB[rLocal][k];
		}
	}
	__syncwarp();
	if (!__all_sync(0xFFFFFFFFu, ok))
		return false;

	if (nr > 0u)
	{
		if (lane < nr)
			ok = sc.metric.transformRow(lane, nb);
		__syncwarp();
		if (!__all_sync(0xFFFFFFFFu, ok))
			return false;
		for (PxU32 k = lane; k < nr * nr; k += 32u)
		{
			const PxU32 ri = k / nr, rj = k % nr;
			if (rj <= ri)
				sc.metric.gram(ri, rj);
		}
		__syncwarp();
		if (lane == 0u)
			ok = sc.metric.factorRows(nr);
		__syncwarp();
		if (!__all_sync(0xFFFFFFFFu, ok))
			return false;
	}

	// Free contactless multi-joint tree: commit exact joint reactions directly!
	if (g.netKind == eGROUP_FREE_TREE)
	{
		if (lane == 0u)
		{
			PxU32 cursor = 0u;
			for (PxU32 ji = 0u; ji < g.numJoints; ++ji)
			{
				const PxU32 jid = g.joints[ji];
				const Work& w = p.work[jid];
				CoupledJointRows& jr = p.jointRows[jid];
				const bool pointLock = (w.locked == 7u);
				for (PxU32 r = 0u; r < jr.numRows; ++r)
				{
					const PxReal f = sc.metric.reaction[cursor++];
					if (!PxIsFinite(f))
						ok = false;
					jr.lambda[r] = f;
					if (!pointLock)
					{
						const bool angRow = (jr.jLinA[r].magnitudeSquared() < 1.0e-12f);
						const PxReal rowBeta = angRow ? (AVBD_JOINT_BETA * AVBD_JOINT_BETA_ANGULAR_SCALE) : AVBD_JOINT_BETA;
						jr.rho[r] = PxMin(AVBD_JOINT_RHO_MAX, jr.rho[r] + rowBeta * PxAbs(jr.error[r]));
					}
				}
			}
		}
		__syncwarp();
		return __all_sync(0xFFFFFFFFu, ok);
	}

	// Network port assembly (exact span67 aligned.cu::assemble).
	const PxU8 starMask = (g.netKind == eGROUP_NET32)
		? p.nets32[g.netIndex].plan.stars[g.starIndex].mask
		: p.nets128[g.netIndex].plan.stars[g.starIndex].mask;

	if (lane < nr)
		sc.map.reaction[lane] = sc.metric.reaction[lane];
	if (lane < edges)
	{
		const PxU32 r = g.portRows[lane];
		const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
		const AvbdGpuDual& dual = iter.duals[r];
		sc.face.mu[lane] = row.friction;
		sc.face.lower[lane] = row.minForce;
		sc.face.value[3 * lane + 0] = dual.force.x;
		sc.face.value[3 * lane + 1] = dual.force.y;
		sc.face.value[3 * lane + 2] = dual.force.z;
		if (starMask & (1u << lane))
		{
			const PxVec3 t1 = row.n.cross(row.t0);
			const PxVec3 c = avbdRowCoordinates(iter.livePoses, row, t1);
			sc.face.rhs[3 * lane + 0] = c.x;
			sc.face.rhs[3 * lane + 1] = c.y;
			sc.face.rhs[3 * lane + 2] = c.z;
		}
	}
	__syncwarp();

	if (lane < width)
	{
		const PxU32 portIdx = lane / 3u;
		const PxU32 comp = lane % 3u;
		const PxU32 r = g.portRows[portIdx];
		const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
		PxU32 slot = PX_MAX_U32;
		for (PxU32 s = 0u; s < nb; ++s)
		{
			if (g.bodies[s] == row.bodyA || g.bodies[s] == row.bodyB)
			{
				slot = s;
				break;
			}
		}
		TreeMetric::End& ax = sc.axes[lane];
		ax.slot = slot;
		if (slot < nb)
		{
			const PxU32 b = g.bodies[slot];
			PxVec3 lin[3], ang[3];
			contactRowAxesForBody(row, iter.livePoses[b], b, lin, ang);
			for (int k = 0; k < 3; ++k)
			{
				ax.axis[k] = lin[comp][k];
				ax.axis[3 + k] = ang[comp][k];
			}
		}
		ok = sc.map.column(sc.metric, sc.axes, sc.face, lane, sc.cross[lane]);
	}
	__syncwarp();
	if (!__all_sync(0xFFFFFFFFu, ok))
		return false;

	if (lane < width)
		sc.map.assemble(sc.axes, sc.face, lane, sc.cross[lane]);
	__syncwarp();

	// Write compact PortResponse<4> to device port bank.
	PortResponse<4>& dst = p.ports[g.portIndex];
	if (lane == 0u)
	{
		dst.face.n = edges;
		dst.map.rows = nr;
	}
	if (lane < edges)
	{
		dst.equal[lane] = PortResponse<4>::matching(sc.axes, edges, lane);
		dst.face.mu[lane] = sc.face.mu[lane];
		dst.face.lower[lane] = sc.face.lower[lane];
	}
	if (lane < width)
	{
		dst.face.rhs[lane] = sc.face.rhs[lane];
		dst.face.value[lane] = sc.face.value[lane];
	}
	for (PxU32 k = lane; k < width * width; k += 32u)
		dst.face.S[k / width][k % width] = sc.face.S[k / width][k % width];
	for (PxU32 k = lane; k < width * nr; k += 32u)
		dst.map.response[k / nr][k % nr] = sc.map.response[k / nr][k % nr];
	if (lane < nr)
		dst.map.reaction[lane] = sc.map.reaction[lane];
	__syncwarp();
	return true;
}

// Multi-warp exact span67 EdgeFactorT reduction (Cap = 32 single-warp, Cap = 128 4-warp block).
template <unsigned Cap>
__device__ __forceinline__ bool reduceBarrier(bool ok)
{
	if (Cap == 32u)
	{
		__syncwarp();
		return __all_sync(0xFFFFFFFFu, ok);
	}
	return __syncthreads_and(int(ok)) != 0;
}

__device__ __noinline__ bool coupledReduceNet32(CoupledNet<32>& net, const PortResponse<4>* allPorts,
	EdgePattern<32>& sym, EdgeFactorT<32>& fac, PxI32* active, PxReal* value, PxU32 lane)
{
	const EdgePlanT<32>& plan = net.plan;
	const PortResponse<4>* ports = allPorts + net.portOffset;
	const bool live = lane < plan.edges;
	if (live)
	{
		active[lane] = net.active[lane];
		sym.before[lane] = plan.before[lane];
		sym.after[lane] = plan.after[lane];
		sym.start[lane] = plan.start[lane];
		fac.prepare(plan, ports, lane);
	}
	__syncwarp();
	bool ok = !live || fac.assemble(plan, ports, active, lane);
	if (!reduceBarrier<32u>(ok))
		return false;
	const PxU32 phase = live ? PxU32(plan.level[lane]) : 32u;
	for (PxU32 l = 0u; l < plan.levels; ++l)
	{
		if (phase == l)
			ok = fac.factor(sym, lane);
		if (!reduceBarrier<32u>(ok))
			return false;
	}
	for (PxU32 l = plan.levels; l; --l)
	{
		if (phase == l - 1u)
			ok = fac.back(sym, lane);
		if (!reduceBarrier<32u>(ok))
			return false;
	}
	if (live)
		ok = fac.decide(plan, ports, lane, active[lane], value[3 * lane]);
	if (!reduceBarrier<32u>(ok))
		return false;
	PxReal bound = 0.0f;
	if (live)
		ok = fac.trial(plan, ports, lane, value, bound);
	if (!reduceBarrier<32u>(ok))
		return false;
	for (int delta = 16; delta; delta /= 2)
		bound = PxMax(bound, __shfl_xor_sync(0xFFFFFFFFu, bound, delta));
	if (live)
	{
		bool stick = false;
		ok = fac.finish(lane, bound, value, stick);
		if (ok)
		{
			net.stick[lane] = PxU8(stick ? 1u : 0u);
			net.active[lane] = active[lane];
			net.values[3 * lane + 0] = value[3 * lane + 0];
			net.values[3 * lane + 1] = value[3 * lane + 1];
			net.values[3 * lane + 2] = value[3 * lane + 2];
		}
	}
	return reduceBarrier<32u>(ok);
}

__device__ __noinline__ bool coupledReduceNet128(CoupledNet<128>& net, const PortResponse<4>* allPorts,
	EdgePattern<128>& sym, EdgeFactorT<128>& fac, PxI32* active, PxReal* value, PxReal* partial, PxU32 lane)
{
	const EdgePlanT<128>& plan = net.plan;
	const PortResponse<4>* ports = allPorts + net.portOffset;
	const bool live = lane < plan.edges;
	if (live)
	{
		active[lane] = net.active[lane];
		sym.before[lane] = plan.before[lane];
		sym.after[lane] = plan.after[lane];
		sym.start[lane] = plan.start[lane];
		fac.prepare(plan, ports, lane);
	}
	__syncthreads();
	bool ok = !live || fac.assemble(plan, ports, active, lane);
	if (!reduceBarrier<128u>(ok))
		return false;
	const PxU32 phase = live ? PxU32(plan.level[lane]) : 128u;
	for (PxU32 l = 0u; l < plan.levels; ++l)
	{
		if (phase == l)
			ok = fac.factor(sym, lane);
		if (!reduceBarrier<128u>(ok))
			return false;
	}
	for (PxU32 l = plan.levels; l; --l)
	{
		if (phase == l - 1u)
			ok = fac.back(sym, lane);
		if (!reduceBarrier<128u>(ok))
			return false;
	}
	if (live)
		ok = fac.decide(plan, ports, lane, active[lane], value[3 * lane]);
	if (!reduceBarrier<128u>(ok))
		return false;
	PxReal bound = 0.0f;
	if (live)
		ok = fac.trial(plan, ports, lane, value, bound);
	if (!reduceBarrier<128u>(ok))
		return false;
	for (int delta = 16; delta; delta /= 2)
		bound = PxMax(bound, __shfl_xor_sync(0xFFFFFFFFu, bound, delta));
	if (!(lane & 31u))
		partial[lane >> 5] = bound;
	__syncthreads();
	for (PxU32 w = 0u; w < 4u; ++w)
		bound = PxMax(bound, partial[w]);
	if (live)
	{
		bool stick = false;
		ok = fac.finish(lane, bound, value, stick);
		if (ok)
		{
			net.stick[lane] = PxU8(stick ? 1u : 0u);
			net.active[lane] = active[lane];
			net.values[3 * lane + 0] = value[3 * lane + 0];
			net.values[3 * lane + 1] = value[3 * lane + 1];
			net.values[3 * lane + 2] = value[3 * lane + 2];
		}
	}
	return reduceBarrier<128u>(ok);
}

// Recover exact joint equality reactions from solved contact forces and publish coupled contact duals.
__device__ __noinline__ bool coupledPublishPort(const Program& p, IterativeSolveDataAvbd& iter,
	PxU32 gid, PxReal dt, PxU32 lane)
{
	const CoupledGroup& g = p.groups[gid];
	if (g.netKind != eGROUP_NET32 && g.netKind != eGROUP_NET128)
		return true;

	PortResponse<4>& port = p.ports[g.portIndex];
	const PxReal* netValues = (g.netKind == eGROUP_NET32) ? p.nets32[g.netIndex].values : p.nets128[g.netIndex].values;
	const PxU8* netStick = (g.netKind == eGROUP_NET32) ? p.nets32[g.netIndex].stick : p.nets128[g.netIndex].stick;
	const PxU32* netRows = (g.netKind == eGROUP_NET32) ? p.nets32[g.netIndex].rowIds : p.nets128[g.netIndex].rowIds;
	const PxU8* starEdge = (g.netKind == eGROUP_NET32)
		? p.nets32[g.netIndex].plan.stars[g.starIndex].edge
		: p.nets128[g.netIndex].plan.stars[g.starIndex].edge;
	const PxU8 starMask = (g.netKind == eGROUP_NET32)
		? p.nets32[g.netIndex].plan.stars[g.starIndex].mask
		: p.nets128[g.netIndex].plan.stars[g.starIndex].mask;

	const PxU32 edges = port.face.n;
	if (lane < 3u * edges)
		port.face.value[lane] = netValues[3u * starEdge[lane / 3u] + (lane % 3u)];
	__syncwarp();

	bool ok = true;
	if (lane < port.map.rows)
		ok = port.map.recoverRow(port.face, lane);
	__syncwarp();
	if (!__all_sync(0xFFFFFFFFu, ok))
		return false;

	// Update joint reaction forces and adaptive rho.
	if (lane == 0u && g.numJoints > 0u)
	{
		PxU32 cursor = 0u;
		for (PxU32 ji = 0u; ji < g.numJoints; ++ji)
		{
			const PxU32 jid = g.joints[ji];
			const Work& w = p.work[jid];
			CoupledJointRows& jr = p.jointRows[jid];
			const bool pointLock = (w.locked == 7u);
			for (PxU32 r = 0u; r < jr.numRows; ++r)
			{
				const PxReal f = port.map.reaction[cursor++];
				if (!PxIsFinite(f))
					ok = false;
				jr.lambda[r] = f;
				if (!pointLock)
				{
					const bool angRow = (jr.jLinA[r].magnitudeSquared() < 1.0e-12f);
					const PxReal rowBeta = angRow ? (AVBD_JOINT_BETA * AVBD_JOINT_BETA_ANGULAR_SCALE) : AVBD_JOINT_BETA;
					jr.rho[r] = PxMin(AVBD_JOINT_RHO_MAX, jr.rho[r] + rowBeta * PxAbs(jr.error[r]));
				}
			}
		}
	}

	// Each contact edge is published once by its gap-contributing star vertex.
	if (lane < edges && (starMask & (1u << lane)))
	{
		const PxU32 e = starEdge[lane];
		const PxU32 r = netRows[e];
		const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
		AvbdGpuDual dual = iter.duals[r];
		const PxVec3 f(netValues[3u * e + 0u], netValues[3u * e + 1u], netValues[3u * e + 2u]);
		const bool stick = (netStick[e] != 0u);
		const PxVec3 t1 = row.n.cross(row.t0);
		const PxVec3 c = avbdRowCoordinates(iter.livePoses, row, t1);
		const bool newlyLoaded = (f.x < 0.0f && dual.force.x >= 0.0f);
		if (f.x < 0.0f)
			dual.penalty.x = avbdGrowContactPenalty(dual.penalty.x, iter.beta, c.x);
		if (stick)
		{
			dual.penalty.y = avbdGrowContactPenalty(dual.penalty.y, iter.beta, c.y);
			dual.penalty.z = avbdGrowContactPenalty(dual.penalty.z, iter.beta, c.z);
		}
		if (newlyLoaded)
			avbdConditionRowTangents(iter.bodiesCold, iter.livePoses, row, t1, dt, dual);
		dual.force = f;
		dual.stick = stick ? 1u : 0u;
		if (!f.isFinite() || !dual.penalty.isFinite())
			ok = false;
		iter.duals[r] = dual;
	}
	__syncwarp();
	return __all_sync(0xFFFFFFFFu, ok);
}

// Static-only streaming SupportedDual for a single pair with > 4 static contacts (5..256).
__device__ __noinline__ bool coupledStaticStreamDual(const Program& p, IterativeSolveDataAvbd& iter,
	PxU32 gid, PxReal dt, PxReal invH2)
{
	const CoupledGroup& g = p.groups[gid];
	const PxU32 jid = g.joints[0];
	const Work& w = p.work[jid];
	CoupledJointRows& jr = p.jointRows[jid];

	SupportedDual d;
	d.count = jr.numRows;
	PxVec3 dx[2], dw[2];
	for (PxU32 b = 0u; b < 2u; ++b)
	{
		const PxU32 id = g.bodies[b];
		const AvbdGpuBodyCold& bc = iter.bodiesCold[id];
		const AvbdGpuBodyPrimal& bp = iter.bodiesPrimal[id];
		const AvbdGpuLivePose lp = iter.livePoses[id];
		d.body[b] = { bc.invMass, bc.invInertia };
		dx[b] = bp.target - lp.p;
		dw[b] = bc.startPose.q.rotateInv(angularWork(lp.q, bp.rotationTarget));
	}
	auto travel = [&](PxU32 b, const SupportedDual::Axis& axis)
	{
		return dx[b].dot(axis.linear) + dw[b].dot(axis.angular);
	};
	const PxQuat qStart[2] = {
		iter.bodiesCold[g.bodies[0]].startPose.q,
		iter.bodiesCold[g.bodies[1]].startPose.q
	};
	for (PxU32 r = 0u; r < jr.numRows; ++r)
	{
		const PxU32 sA = jr.bodySlotA;
		const PxU32 sB = jr.bodySlotB;
		d.axis[r][sA] = { jr.jLinA[r], qStart[sA].rotateInv(jr.jAngA[r]) };
		d.axis[r][sB] = { -jr.jLinA[r], qStart[sB].rotateInv(jr.jAngB[r]) };
		d.rhs[r] = (jr.error[r] + travel(0u, d.axis[r][0]) + travel(1u, d.axis[r][1])) * invH2;
	}

	// Pass 0: accumulate pre-sweep normal and tangential forces into SupportedDual and factor joint Schur block.
	for (PxU32 b = 0u; b < 2u; ++b)
	{
		const PxU32 id = g.bodies[b];
		const AvbdGpuBodyCold& bc = iter.bodiesCold[id];
		const AvbdGpuLivePose lp = iter.livePoses[id];
		for (PxU32 s = iter.bodyOffsets[id]; s < iter.bodyOffsets[id + 1u]; ++s)
		{
			const PxU32 ri = iter.bodyRowIndices[s];
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[ri];
			const PxVec3 f = iter.duals[ri].force;
			if (f.x == 0.0f && f.y == 0.0f && f.z == 0.0f)
				continue;
			PxVec3 lin[3], ang[3];
			contactRowAxesForBody(row, lp, id, lin, ang);
			if (f.x != 0.0f)
				d.subtract(b, { lin[0], bc.startPose.q.rotateInv(ang[0]) }, f.x);
			if (row.friction > 0.0f)
			{
				if (f.y != 0.0f)
					d.subtract(b, { lin[1], bc.startPose.q.rotateInv(ang[1]) }, f.y);
				if (f.z != 0.0f)
					d.subtract(b, { lin[2], bc.startPose.q.rotateInv(ang[2]) }, f.z);
			}
		}
	}
	if (!d.factor())
		return false;

	// Symmetric PGS sweeps on the reduced 3D contact+friction Schur complement (reusing already-factored d.L).
	constexpr PxU32 kStaticSweeps = 4u;
	for (PxU32 sw = 0u; sw < kStaticSweeps; ++sw)
	{
		const bool reverse = (sw & 1u) != 0u;
		const bool finalSweep = (sw + 1u == kStaticSweeps);
		for (PxU32 bi = 0u; bi < 2u; ++bi)
		{
			const PxU32 b = reverse ? (1u - bi) : bi;
			const PxU32 id = g.bodies[b];
			const AvbdGpuBodyCold& bc = iter.bodiesCold[id];
			const AvbdGpuLivePose lp = iter.livePoses[id];
			const PxU32 begin = iter.bodyOffsets[id], end = iter.bodyOffsets[id + 1u];
			const PxU32 count = end - begin;
			for (PxU32 k = 0u; k < count; ++k)
			{
				const PxU32 s = reverse ? (end - 1u - k) : (begin + k);
				const PxU32 ri = iter.bodyRowIndices[s];
				const AvbdGpuRowPrimal& row = iter.rowsPrimal[ri];
				AvbdGpuDual dual = iter.duals[ri];
				PxVec3 lin[3], ang[3];
				contactRowAxesForBody(row, lp, id, lin, ang);
				const SupportedDual::Axis nAx = { lin[0], bc.startPose.q.rotateInv(ang[0]) };
				const PxVec3 t1 = row.n.cross(row.t0);
				const PxVec3 c = avbdRowCoordinates(iter.livePoses, row, t1);
				PxReal nextN = 0.0f;
				if (!d.projectGS(b, nAx, (c.x + travel(b, nAx)) * invH2, dual.force.x, row.minForce, nextN))
					return false;
				PxReal fT0 = 0.0f, fT1 = 0.0f;
				bool stick = false;
				if (row.friction > 0.0f)
				{
					const SupportedDual::Axis t0Ax = { lin[1], bc.startPose.q.rotateInv(ang[1]) };
					const SupportedDual::Axis t1Ax = { lin[2], bc.startPose.q.rotateInv(ang[2]) };
					if (!d.projectFrictionGS(b, t0Ax, t1Ax,
						(c.y + travel(b, t0Ax)) * invH2, (c.z + travel(b, t1Ax)) * invH2,
						dual.force.y, dual.force.z, -row.friction * nextN, fT0, fT1, stick))
						return false;
				}
				if (!finalSweep)
				{
					iter.duals[ri].force = PxVec3(nextN, fT0, fT1);
				}
				else
				{
					const bool newlyLoaded = (nextN < 0.0f && dual.penalty.y <= 0.0f);
					if (nextN < 0.0f)
						dual.penalty.x = avbdGrowContactPenalty(dual.penalty.x, iter.beta, c.x);
					if (stick)
					{
						dual.penalty.y = avbdGrowContactPenalty(dual.penalty.y, iter.beta, c.y);
						dual.penalty.z = avbdGrowContactPenalty(dual.penalty.z, iter.beta, c.z);
					}
					if (newlyLoaded)
						avbdConditionRowTangents(iter.bodiesCold, iter.livePoses, row, t1, dt, dual);
					dual.force = PxVec3(nextN, fT0, fT1);
					dual.stick = stick ? 1u : 0u;
					iter.duals[ri] = dual;
				}
			}
		}
	}

	const bool pointLock = (w.locked == 7u);
	for (PxU32 r = 0u; r < jr.numRows; ++r)
	{
		if (!PxIsFinite(d.reaction[r]))
			return false;
		jr.lambda[r] = d.reaction[r];
		if (!pointLock)
		{
			const bool angRow = (jr.jLinA[r].magnitudeSquared() < 1.0e-12f);
			const PxReal rowBeta = angRow ? (AVBD_JOINT_BETA * AVBD_JOINT_BETA_ANGULAR_SCALE) : AVBD_JOINT_BETA;
			jr.rho[r] = PxMin(AVBD_JOINT_RHO_MAX, jr.rho[r] + rowBeta * PxAbs(jr.error[r]));
		}
	}
	return true;
}

__device__ __forceinline__ void commitCoupledBodyVelocity(const IterativeSolveDataAvbd& iter, PxU32 b, PxReal invDt)
{
	const AvbdGpuLivePose lp = iter.livePoses[b];
	const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
	struct PosePair { PxVec3 p, pStart; PxQuat q, qStart; } pp = { lp.p, bc.startPose.p, lp.q, bc.startPose.q };
	PxVec3 lin, ang;
	jointLane::poseVelocity(pp, invDt, lin, ang);
	iter.velocities[b] = { lin, ang };
}

__device__ __forceinline__ void commitCoupledJointWriteback(const Program& p, const PxgSolverCoreDesc& sc,
	const IterativeSolveDataAvbd& iter, PxU32 jid, PxReal dt)
{
	const Work& w = p.work[jid];
	const PxgD6JointData& j = p.pre->rigidJointData[w.slot];
	const CoupledJointRows& jr = p.jointRows[jid];
	History& h = p.history[w.slot];
	h.mask = j.locked;
	h.revision = p.revision;
	h.wb = w.wb;
	for (int e = 0; e < 2; ++e)
	{
		h.node[e] = iter.bodiesCold[w.solver[e]].nodeIndex;
		h.anchor[e] = j.c2b[e];
	}
	PxVec3 lin(0.0f), ang(0.0f);
	for (PxU32 k = 0u; k < 6u; ++k)
	{
		h.lambda[k] = (k < jr.numRows) ? jr.lambda[k] : 0.0f;
		h.rho[k] = (k < jr.numRows) ? jr.rho[k] : 0.0f;
		if (k < jr.numRows)
		{
			const PxReal impulse = -jr.lambda[k] * dt;
			if (k < 3u)
				lin += jr.jLinA[k] * impulse;
			else
				ang += jr.jAngA[k] * impulse;
		}
	}
	if (w.flags & eWORK_HYBRID_SKIP)
		return;
	PxgConstraintWriteback& out = sc.constraintWriteBack[w.wb];
	out.linearImpulse_broken = make_float4(lin.x, lin.y, lin.z, 0.0f);
	out.angularImpulse = make_float4(ang.x, ang.y, ang.z, 0.0f);
}

} // namespace nativeJoint
} // namespace physx

#endif // PXG_AVBD_NATIVE_JOINT_CUH
