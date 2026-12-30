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

// Unified unilateral Coulomb contact law matching SurfacePrimal and CPU AVBD.
// Returns f = dE/d(delta) where delta = (p_fem - p_fem0) - (p_rb - p_rb0) and
// normal points from rigid into FEM (gap + delta.dot(n) < 0 is penetration).
__device__ __forceinline__ void evalContactForce(
	const AvbdGpuCouplingRow& row,
	const PxVec3& n,
	const PxVec3& delta,
	PxVec3& force,
	PxReal& normalSlope,
	PxReal& tangentSlope)
{
	const PxReal motion = delta.dot(n);
	const auto normal = Dy::avbdUnilateralContactPotential(
		row.gap + motion, row.rho, row.dual.dot(n), -PX_MAX_F32);
	const PxReal fn = normal.gradient;
	normalSlope = (fn < 0.0f) ? row.rho : 0.0f;
	const PxVec3 slip = delta - n * motion;
	const PxReal tangentMetric = row.rho / Dy::AVBD_CONTACT_CONDITIONING;
	const PxVec3 tang = (row.dual - n * row.dual.dot(n)) + slip * tangentMetric;
	const PxReal len = tang.magnitude();
	const PxReal cap = row.friction * PxMax(-fn, 0.0f);
	const PxReal scale = (len > cap && len > 0.0f) ? (cap / len) : 1.0f;
	tangentSlope = (cap > 0.0f) ? (tangentMetric * scale) : 0.0f;
	force = n * fn + tang * scale;
}

// Unified unilateral Coulomb contact law for FEM-FEM rows (volume-volume & cloth-volume).
// Returns f = dE/d(delta) where delta = (p0 - p0Start) - (p1 - p1Start) and
// normal points from endpoint 1 into endpoint 0 (gap + delta.dot(n) < 0 is penetration).
__device__ __forceinline__ void evalFemContactForce(
	const AvbdGpuFemAttachRow& row,
	const PxVec3& delta,
	PxVec3& force,
	PxReal& normalSlope,
	PxReal& tangentSlope)
{
	const PxVec3 n = row.normal;
	const PxReal motion = delta.dot(n);
	const auto normal = Dy::avbdUnilateralContactPotential(
		row.gap + motion, row.rho, row.dual.dot(n), -PX_MAX_F32);
	const PxReal fn = normal.gradient;
	normalSlope = (fn < 0.0f) ? row.rho : 0.0f;
	const PxVec3 slip = delta - n * motion;
	const PxReal tangentMetric = row.rho / Dy::AVBD_CONTACT_CONDITIONING;
	const PxVec3 tang = (row.dual - n * row.dual.dot(n)) + slip * tangentMetric;
	const PxReal len = tang.magnitude();
	const PxReal cap = row.friction * PxMax(-fn, 0.0f);
	const PxReal scale = (len > cap && len > 0.0f) ? (cap / len) : 1.0f;
	tangentSlope = (cap > 0.0f) ? (tangentMetric * scale) : 0.0f;
	force = n * fn + tang * scale;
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

// Per-rigid-body CSR gather for all incident soft-rigid contacts and 3D bilateral attachments.
// Zero FP64 atomicAdd, zero host-side sync, zero overhead when softCouplingRows == NULL.
template<bool UpdateEnergy>
__device__ __noinline__ void gatherOnRigid(
	const IterativeSolveDataAvbd& iter,
	PxU32 b,
	const PxTransform& pose,
	PxReal h[21],
	PxReal rhs[6],
	bool& scalarObjective,
	PxReal& initialEnergy)
{
	if (!iter.softCouplingRows || !iter.softCouplingCounts)
		return;
	const PxU32 sCnt = iter.softCouplingCounts[b];
	if (sCnt == 0u)
		return;
	const PxU32 sBegin = iter.softCouplingOffsets[b];
	const PxU32 sEnd = sBegin + sCnt;
	for (PxU32 slot = sBegin; slot < sEnd; ++slot)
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
			PxVec3 f(0.0f);
			PxReal sn = 0.0f, st = 0.0f;
			evalContactForce(row, n, delta, f, sn, st);
			if (row.friction > 0.0f)
				scalarObjective = false;
			else if (UpdateEnergy && scalarObjective)
			{
				const PxReal cn = row.gap + delta.dot(n);
				initialEnergy += Dy::avbdBoundedRowEnergyT<PxReal>(cn, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
			}
			const PxVec3 tau = rArm.cross(f);
			rhs[0] += f.x;
			rhs[1] += f.y;
			rhs[2] += f.z;
			rhs[3] += tau.x;
			rhs[4] += tau.y;
			rhs[5] += tau.z;
			if (sn > 0.0f)
				accumAxisHessian6(h, n, rArm, sn);
			if (st > 0.0f)
			{
				PxVec3 t0, t1;
				Dy::avbdOrthonormalBasis(n, t0, t1);
				accumAxisHessian6(h, t0, rArm, st);
				accumAxisHessian6(h, t1, rArm, st);
			}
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
}

__device__ __noinline__ PxReal evalScalarEnergyOnRigid(
	const IterativeSolveDataAvbd& iter,
	PxU32 b,
	const PxTransform& cand)
{
	if (!iter.softCouplingRows || !iter.softCouplingCounts)
		return 0.0f;
	const PxU32 sCnt = iter.softCouplingCounts[b];
	if (sCnt == 0u)
		return 0.0f;
	const PxU32 sBegin = iter.softCouplingOffsets[b];
	const PxU32 sEnd = sBegin + sCnt;
	PxReal energy = 0.0f;
	for (PxU32 slot = sBegin; slot < sEnd; ++slot)
	{
		const PxU32 rIdx = iter.softCouplingRowIds[slot];
		const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
		if (!(row.flags & eAVBD_COUPLE_ACTIVE) || !(row.rho > 0.0f))
			continue;
		const PxVec3 rArm = cand.q.rotate(row.localAnchor);
		if (row.flags & eAVBD_COUPLE_CONTACT)
		{
			const PxVec3 n = row.normal;
			const PxVec3 rigidDisp = (cand.p + rArm) - row.startAnchor;
			const PxVec3 delta = (row.femPoint - row.femStartPoint) - rigidDisp;
			const PxReal cn = row.gap + delta.dot(n);
			energy += Dy::avbdBoundedRowEnergyT<PxReal>(cn, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
		}
		else
		{
			const PxVec3 err = row.femPoint - (cand.p + rArm);
			const PxVec3 f = row.dual + err * row.rho;
			energy += 0.5f * f.magnitudeSquared() / row.rho;
		}
	}
	return energy;
}

} // namespace softCoupling
} // namespace physx

#endif // PXG_AVBD_SOFT_COUPLING_GATHER_CUH
