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

#ifndef PXG_AVBD_SOFT_COUPLING_GATHER_CUH
#define PXG_AVBD_SOFT_COUPLING_GATHER_CUH

namespace physx
{
namespace softCoupling
{

__device__ __forceinline__ constexpr int symIdx6(int i, int j)
{
	return ((i == 0) ? 0 : (i == 1) ? 6 : (i == 2) ? 11 : (i == 3) ? 15 : (i == 4) ? 18 : 20) + (j - i);
}

struct ContactEval
{
	PxVec3 force;
	PxVec3 tAxis0;  // unit sliding direction u (when sliding) or tangent basis t0 (when sticking)
	PxVec3 tAxis1;  // orthogonal unit tangent direction n x u
	PxReal sn;      // normal Hessian slope
	PxReal st0;     // tangent Hessian slope along tAxis0 (0 when sliding, rhoT when sticking)
	PxReal st1;     // tangent Hessian slope along tAxis1 (rhoT * cap / len when sliding, rhoT when sticking)
	PxReal cap;     // Coulomb tangential cone radius mu * max(-fn, 0)
	bool stick;     // true iff compressive contact is inside the Coulomb cone
};

__device__ __forceinline__ PxReal contactTangentMetric(PxReal rho, PxReal rhoT)
{
	return (rhoT > 0.0f) ? rhoT : (rho / Dy::AVBD_CONTACT_CONDITIONING);
}

// Exact convex scalar energy of unilateral normal + Huber-Coulomb tangential potential
// with frozen Coulomb cone radius capFrozen (matching evalContactLaw gradient at capFrozen = ev.cap).
__device__ __forceinline__ PxReal contactHuberEnergy(
	const AvbdGpuCouplingRow& row,
	const PxVec3& n,
	const PxVec3& delta,
	PxReal capFrozen)
{
	const PxReal motion = delta.dot(n);
	const PxReal cn = row.gap + motion;
	PxReal e = Dy::avbdBoundedRowEnergyT<PxReal>(cn, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
	const PxReal rhoT = contactTangentMetric(row.rho, row.rhoT);
	if (capFrozen > 0.0f && rhoT > 0.0f)
	{
		const PxVec3 slip = delta - n * motion;
		const PxVec3 tang = (row.dual - n * row.dual.dot(n)) + slip * rhoT;
		const PxReal len = tang.magnitude();
		e += (len <= capFrozen)
			? (0.5f * len * len / rhoT)
			: (capFrozen * (len - 0.5f * capFrozen) / rhoT);
	}
	return e;
}

// Exact variational unilateral Huber-Coulomb contact law.
// Returns force f = dE/d(delta) and exact SPSD second variation:
//   normal: sn * (n n^T)
//   sticking (|tang| <= cap): rhoT * (I - n n^T)
//   sliding  (|tang| >  cap): (rhoT * cap / |tang|) * (v v^T), zero curvature along sliding direction u.
__device__ __forceinline__ ContactEval evalContactLaw(
	const PxVec3& n,
	PxReal gap,
	PxReal rho,
	PxReal rhoTIn,
	PxReal friction,
	const PxVec3& dual,
	const PxVec3& delta)
{
	ContactEval ev;
	const PxReal motion = delta.dot(n);
	const auto normal = Dy::avbdUnilateralContactPotential(
		gap + motion, rho, dual.dot(n), -PX_MAX_F32);
	const PxReal fn = normal.gradient;
	ev.sn = (fn < 0.0f) ? rho : 0.0f;
	const PxReal cap = friction * PxMax(-fn, 0.0f);
	ev.cap = cap;
	const PxReal rhoT = contactTangentMetric(rho, rhoTIn);
	if (!(cap > 0.0f) || !(rhoT > 0.0f))
	{
		ev.force = n * fn;
		ev.tAxis0 = PxVec3(0.0f);
		ev.tAxis1 = PxVec3(0.0f);
		ev.st0 = 0.0f;
		ev.st1 = 0.0f;
		ev.cap = 0.0f;
		ev.stick = false;
		return ev;
	}
	const PxVec3 slip = delta - n * motion;
	const PxVec3 tang = (dual - n * dual.dot(n)) + slip * rhoT;
	const PxReal len = tang.magnitude();
	if (len > cap && len > 1.0e-12f)
	{
		const PxVec3 u = tang * (1.0f / len);
		ev.force = n * fn + u * cap;
		ev.tAxis0 = u;
		ev.tAxis1 = n.cross(u);
		ev.st0 = 0.0f;
		ev.st1 = rhoT * (cap / len);
		ev.stick = false;
	}
	else
	{
		ev.force = n * fn + tang;
		Dy::avbdOrthonormalBasis(n, ev.tAxis0, ev.tAxis1);
		ev.st0 = rhoT;
		ev.st1 = rhoT;
		ev.stick = true;
	}
	return ev;
}

__device__ __forceinline__ ContactEval evalContactForce(
	const AvbdGpuCouplingRow& row,
	const PxVec3& n,
	const PxVec3& delta)
{
	return evalContactLaw(n, row.gap, row.rho, row.rhoT, row.friction, row.dual, delta);
}

__device__ __forceinline__ ContactEval evalFemContactForce(
	const AvbdGpuFemAttachRow& row,
	const PxVec3& delta)
{
	return evalContactLaw(row.normal, row.gap, row.rho, row.rhoT, row.friction, row.dual, delta);
}

__device__ __forceinline__ PxMat33 outer3Scaled(const PxVec3& u, PxReal k)
{
	return PxMat33(u * (u.x * k), u * (u.y * k), u * (u.z * k));
}

// Exact 3x3 SPSD Hessian for nodal primal updates (cloth & volume vertices).
__device__ __forceinline__ PxMat33 contactHessian3(const PxVec3& n, const ContactEval& ev)
{
	if (ev.stick)
		return outer3Scaled(n, ev.sn - ev.st1) + PxMat33(PxIdentity) * ev.st1;
	PxMat33 H = outer3Scaled(n, ev.sn);
	if (ev.st1 > 0.0f)
		H += outer3Scaled(ev.tAxis1, ev.st1);
	return H;
}

__device__ __forceinline__ void accumAxisHessian6(PxReal h[21], const PxVec3& u, const PxVec3& rArm, PxReal k)
{
	const PxVec3 w = rArm.cross(u);
	const PxReal j[6] = { u.x, u.y, u.z, w.x, w.y, w.z };
	#pragma unroll
	for (int a = 0; a < 6; ++a)
	{
		const PxReal kJa = k * j[a];
		#pragma unroll
		for (int c = a; c < 6; ++c)
			h[symIdx6(a, c)] += kJa * j[c];
	}
}

// All lanes need the same result for the subsequent LDLT and Armijo decisions.
__device__ __forceinline__ PxReal sumCouplingWarp(PxReal x)
{
	#pragma unroll
	for (int offset = 16; offset; offset >>= 1)
		x += __shfl_down_sync(0xffffffffu, x, offset);
	return __shfl_sync(0xffffffffu, x, 0);
}

// Per-rigid-body CSR gather for all incident soft-rigid contacts and 3D bilateral attachments.
// Zero FP64 atomicAdd, zero host-side sync, zero overhead when softCouplingRows == NULL.
// Returns true if any active soft-rigid contact carries nonzero Coulomb friction.
template<bool UpdateEnergy>
__device__ __noinline__ bool gatherOnRigid(
	const IterativeSolveDataAvbd& iter,
	PxU32 b,
	const PxTransform& pose,
	PxReal h[21],
	PxReal rhs[6],
	bool scalarObjective,
	PxReal& initialEnergy,
	bool parallelRows = false)
{
	if (!iter.softCouplingRows || !iter.softCouplingCounts)
		return false;
	const PxU32 sCnt = iter.softCouplingCounts[b];
	if (sCnt == 0u)
		return false;
	const PxU32 sBegin = iter.softCouplingOffsets[b];
	const PxU32 sEnd = sBegin + sCnt;
	const PxU32 lane = parallelRows ? (threadIdx.x & 31u) : 0u;
	// Count inertia, rigid contacts and joints exactly once.
	if (lane != 0u)
	{
		#pragma unroll
		for (int i = 0; i < 21; ++i)
			h[i] = 0.f;
		#pragma unroll
		for (int i = 0; i < 6; ++i)
			rhs[i] = 0.f;
		initialEnergy = 0.f;
	}
	bool hasSoftFriction = false;
	for (PxU32 slot = sBegin + lane; slot < sEnd; slot += parallelRows ? 32u : 1u)
	{
		const PxU32 rIdx = iter.softCouplingRowIds[slot];
		const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
		if (!(row.flags & eAVBD_COUPLE_ACTIVE) || !(row.rho > 0.0f))
			continue;
		const PxVec3 rArm = pose.q.rotate(row.localAnchor);
		if (row.flags & eAVBD_COUPLE_CONTACT)
		{
			const PxVec3 n = row.normal;
			const PxVec3 rigidDisp = (pose.p + rArm) - row.startAnchor;
			const PxVec3 delta = (row.femPoint - row.femStartPoint) - rigidDisp;
			const ContactEval ev = evalContactForce(row, n, delta);
			if (row.friction > 0.0f)
				hasSoftFriction = true;
			if (UpdateEnergy && scalarObjective)
				initialEnergy += contactHuberEnergy(row, n, delta, ev.cap);
			const PxVec3 tau = rArm.cross(ev.force);
			rhs[0] += ev.force.x;
			rhs[1] += ev.force.y;
			rhs[2] += ev.force.z;
			rhs[3] += tau.x;
			rhs[4] += tau.y;
			rhs[5] += tau.z;
			if (ev.sn > 0.0f)
				accumAxisHessian6(h, n, rArm, ev.sn);
			// Use exact Huber second variation (st0 = 0 when sliding) whenever backed by
			// exact Huber Armijo line search; fall back to convex MM majorizer (st1) otherwise.
			const PxReal k0 = (UpdateEnergy && scalarObjective) ? ev.st0 : (ev.stick ? ev.st0 : ev.st1);
			if (k0 > 0.0f)
				accumAxisHessian6(h, ev.tAxis0, rArm, k0);
			if (ev.st1 > 0.0f)
				accumAxisHessian6(h, ev.tAxis1, rArm, ev.st1);
		}
		else
		{
			const PxVec3 err = row.femPoint - (pose.p + rArm);
			const PxVec3 f = row.dual + err * row.rho;
			if (UpdateEnergy && scalarObjective)
				initialEnergy += 0.5f * f.magnitudeSquared() / row.rho;
			const PxVec3 tau = rArm.cross(f);
			rhs[0] += f.x;
			rhs[1] += f.y;
			rhs[2] += f.z;
			rhs[3] += tau.x;
			rhs[4] += tau.y;
			rhs[5] += tau.z;
			const PxReal k = row.rho;
			const PxReal rx = rArm.x, ry = rArm.y, rz = rArm.z;
			h[symIdx6(0, 0)] += k;
			h[symIdx6(1, 1)] += k;
			h[symIdx6(2, 2)] += k;
			h[symIdx6(0, 4)] += k * rz;
			h[symIdx6(0, 5)] -= k * ry;
			h[symIdx6(1, 3)] -= k * rz;
			h[symIdx6(1, 5)] += k * rx;
			h[symIdx6(2, 3)] += k * ry;
			h[symIdx6(2, 4)] -= k * rx;
			h[symIdx6(3, 3)] += k * (ry * ry + rz * rz);
			h[symIdx6(3, 4)] -= k * rx * ry;
			h[symIdx6(3, 5)] -= k * rx * rz;
			h[symIdx6(4, 4)] += k * (rx * rx + rz * rz);
			h[symIdx6(4, 5)] -= k * ry * rz;
			h[symIdx6(5, 5)] += k * (rx * rx + ry * ry);
		}
	}
	if (parallelRows)
	{
		#pragma unroll
		for (int i = 0; i < 21; ++i)
			h[i] = sumCouplingWarp(h[i]);
		#pragma unroll
		for (int i = 0; i < 6; ++i)
			rhs[i] = sumCouplingWarp(rhs[i]);
		initialEnergy = sumCouplingWarp(initialEnergy);
		hasSoftFriction = __any_sync(0xffffffffu, hasSoftFriction);
	}
	return hasSoftFriction;
}

__device__ __noinline__ PxReal evalScalarEnergyOnRigid(
	const IterativeSolveDataAvbd& iter,
	PxU32 b,
	const PxTransform& refPose,
	const PxTransform& cand,
	bool parallelRows)
{
	if (!iter.softCouplingRows || !iter.softCouplingCounts)
		return 0.0f;
	const PxU32 sCnt = iter.softCouplingCounts[b];
	if (sCnt == 0u)
		return 0.0f;
	const PxU32 sBegin = iter.softCouplingOffsets[b];
	const PxU32 sEnd = sBegin + sCnt;
	PxReal energy = 0.0f;
	const PxU32 lane = parallelRows ? (threadIdx.x & 31u) : 0u;
	for (PxU32 slot = sBegin + lane; slot < sEnd; slot += parallelRows ? 32u : 1u)
	{
		const PxU32 rIdx = iter.softCouplingRowIds[slot];
		const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
		if (!(row.flags & eAVBD_COUPLE_ACTIVE) || !(row.rho > 0.0f))
			continue;
		const PxVec3 rArm = cand.q.rotate(row.localAnchor);
		if (row.flags & eAVBD_COUPLE_CONTACT)
		{
			const PxVec3 n = row.normal;
			PxReal cap0 = 0.0f;
			if (row.friction > 0.0f)
			{
				const PxVec3 rArm0 = refPose.q.rotate(row.localAnchor);
				const PxVec3 rigidDisp0 = (refPose.p + rArm0) - row.startAnchor;
				const PxVec3 delta0 = (row.femPoint - row.femStartPoint) - rigidDisp0;
				const PxReal fn0 = Dy::avbdUnilateralContactPotential(
					row.gap + delta0.dot(n), row.rho, row.dual.dot(n), -PX_MAX_F32).gradient;
				cap0 = row.friction * PxMax(-fn0, 0.0f);
			}
			const PxVec3 rigidDisp = (cand.p + rArm) - row.startAnchor;
			const PxVec3 delta = (row.femPoint - row.femStartPoint) - rigidDisp;
			energy += contactHuberEnergy(row, n, delta, cap0);
		}
		else
		{
			const PxVec3 err = row.femPoint - (cand.p + rArm);
			const PxVec3 f = row.dual + err * row.rho;
			energy += 0.5f * f.magnitudeSquared() / row.rho;
		}
	}
	return parallelRows ? sumCouplingWarp(energy) : energy;
}

__device__ __forceinline__ PxU32 particleWrenchCount(const IterativeSolveDataAvbd& iter, PxU32 b)
{
	return (iter.particleRigidWrenches != NULL) ? iter.particleRigidWrenches[b].count : 0u;
}

// O(1) rigid-body accumulation of aggregated particle-fluid 6x6 Hessian & wrench,
// linearized consistently around (pw.refP, pw.refQ) so multi-sweep joints / RC articulations
// and Armijo line search never double-count impulses across inner sweeps.
template<bool UpdateEnergy>
__device__ __forceinline__ bool gatherParticleOnRigid(
	const IterativeSolveDataAvbd& iter,
	PxU32 b,
	const PxTransform& pose,
	PxReal h[21],
	PxReal rhs[6],
	bool scalarObjective,
	PxReal& initialEnergy)
{
	if (!iter.particleRigidWrenches)
		return false;
	const AvbdGpuParticleRigidWrench& pw = iter.particleRigidWrenches[b];
	if (pw.count == 0u)
		return false;

	const PxVec3 dp = pose.p - pw.refP;
	const PxVec3 dth = avbdGpuQuatLogWorld(pw.refQ, pose.q);
	const PxReal dq[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

	#pragma unroll
	for (int i = 0; i < 21; ++i)
		h[i] += pw.h[i];

	PxReal quadE = 0.0f;
	PxReal linE = 0.0f;
	#pragma unroll
	for (int a = 0; a < 6; ++a)
	{
		PxReal hDq = pw.h[symIdx6(a, a)] * dq[a];
		#pragma unroll
		for (int c = 0; c < a; ++c)
			hDq += pw.h[symIdx6(c, a)] * dq[c];
		#pragma unroll
		for (int c = a + 1; c < 6; ++c)
			hDq += pw.h[symIdx6(a, c)] * dq[c];
		rhs[a] += pw.rhs[a] - hDq;
		if (UpdateEnergy && scalarObjective)
		{
			quadE += 0.5f * dq[a] * hDq;
			linE -= dq[a] * pw.rhs[a];
		}
	}
	if (UpdateEnergy && scalarObjective)
		initialEnergy += quadE + linE;
	return true;
}

__device__ __forceinline__ PxReal evalParticleScalarEnergyOnRigid(
	const IterativeSolveDataAvbd& iter,
	PxU32 b,
	const PxTransform& cand)
{
	if (!iter.particleRigidWrenches)
		return 0.0f;
	const AvbdGpuParticleRigidWrench& pw = iter.particleRigidWrenches[b];
	if (pw.count == 0u)
		return 0.0f;

	const PxVec3 dp = cand.p - pw.refP;
	const PxVec3 dth = avbdGpuQuatLogWorld(pw.refQ, cand.q);
	const PxReal dq[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

	PxReal energy = 0.0f;
	#pragma unroll
	for (int a = 0; a < 6; ++a)
	{
		PxReal hDq = pw.h[symIdx6(a, a)] * dq[a];
		#pragma unroll
		for (int c = 0; c < a; ++c)
			hDq += pw.h[symIdx6(c, a)] * dq[c];
		#pragma unroll
		for (int c = a + 1; c < 6; ++c)
			hDq += pw.h[symIdx6(a, c)] * dq[c];
		energy += 0.5f * dq[a] * hDq - dq[a] * pw.rhs[a];
	}
	return energy;
}

} // namespace softCoupling
} // namespace physx

#endif // PXG_AVBD_SOFT_COUPLING_GATHER_CUH
