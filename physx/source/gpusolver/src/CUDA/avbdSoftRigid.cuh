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

#ifndef PXG_AVBD_SOFT_RIGID_CUH
#define PXG_AVBD_SOFT_RIGID_CUH

#include "avbd/AvbdVolumeTable.h"
#include "PxgSoftBody.h"

namespace physx
{
namespace softRigid
{

// Uncoupled standalone compact-cloth substep helpers (zero dynamic rigid coupling).
template<bool BlockLocal = false>
__device__ __noinline__ void beginClothSubstepStandalone(const SurfaceTable& t, const SurfaceView& fc,
	PxU32 s, PxU32 substeps, PxReal dt, PxReal h, PxU32 tid, PxU32 stride)
{
	const float dampFull = 1.0f - PxMin(1.0f, t.linearDamping * dt);
	const float dampSub = 1.0f - PxMin(1.0f, t.linearDamping * h);
	for (PxU32 i = tid; i < t.count; i += stride)
	{
		const float invM = t.state[i].invMass;
		PxVec3 start, hat;
		if (s == 0u)
		{
			start = t.state[i].frameStart;
			const PxVec3 vIn = xyz(fc.mVelocity_InvMass[i]);
			const PxVec3 v0 = (dampFull > 1.0e-6f) ? (vIn / dampFull - t.gravity * dt) : PxVec3(0.0f);
			hat = (invM > 0.0f) ? (start + (v0 + t.gravity * h) * (dampSub * h)) : start;
		}
		else
		{
			start = xyz(fc.mPosition_InvMass[i]);
			const PxVec3 vSub = (start - t.state[i].start) / h;
			hat = (invM > 0.0f) ? (start + (vSub + t.gravity * h) * (dampSub * h)) : start;
		}
		t.state[i].start = start;
		t.state[i].hat = hat;
		surfaceElasticSeed(t, fc, i);
	}
	surfaceBarrier<BlockLocal>();

	const PxU32 n = PxMin(*t.nrRows, t.capacity);
	const float invSub = 1.0f / float(substeps);
	for (PxU32 i = tid; i < n; i += stride)
	{
		SurfaceRigidRow& row = t.rows[i];
		if (row.arity == 0u || row.slot != t.slot)
			continue;
		if (row.body != 0u)
		{
			if (s == 0u)
			{
				row.endPoint -= row.rigidTravel;
				row.rigidTravel *= invSub;
			}
			row.endPoint += row.rigidTravel;
		}
		float w = row.rigidMobility;
		PxVec3 trial = -row.rigidTravel;
		for (PxU32 k = 0u; k < row.arity; ++k)
		{
			const SurfaceState& st = t.state[row.vertices[k]];
			w += row.weights[k] * row.weights[k] * st.invMass;
			trial += (st.hat - st.start) * row.weights[k];
		}
		if (w > 0.0f)
		{
			row.rho = AVBD_CONTACT_CONDITIONING / (w * h * h);
			const float motion = trial.dot(row.normal);
			const float gap = row.gap + motion;
			row.dual = row.normal * (PxMin(0.0f, gap) / (w * h * h));
		}
		row.seedImpulseDt = PxVec3(0.0f);
		row.seedInverseMobility = 0.0f;
	}
	surfaceBarrier<BlockLocal>();
}

template<bool BlockLocal = false>
__device__ __noinline__ void endClothSubstepStandalone(const SurfaceTable& t, const SurfaceView& fc,
	PxU32 tid, PxU32 stride)
{
	const PxU32 n = PxMin(*t.nrRows, t.capacity);
	for (PxU32 i = tid; i < n; i += stride)
	{
		SurfaceRigidRow& row = t.rows[i];
		if (row.arity == 0u || row.slot != t.slot)
			continue;
		row.gap += surfaceDelta(t, row, fc).dot(row.normal);
	}
	surfaceBarrier<BlockLocal>();
}

} // namespace softRigid

namespace softCoupling
{
__device__ __forceinline__ PxVec3 evalFemPoint(
	bool isVolume,
	PxU32 actorSlot,
	PxU32 arity,
	const PxU32 nodes[4],
	const PxReal weights[4],
	const PxgFEMCloth* PX_RESTRICT cloths,
	PxU32 numCloths,
	const PxVec3* PX_RESTRICT volumePosCurr,
	PxU32 totalVolumeVerts)
{
	PxVec3 pt(0.0f);
	if (isVolume)
	{
		if (volumePosCurr)
		{
			for (PxU32 k = 0u; k < arity; ++k)
			{
				const PxU32 gv = nodes[k];
				if (gv < totalVolumeVerts)
					pt += volumePosCurr[gv] * weights[k];
			}
		}
	}
	else if (cloths && actorSlot < numCloths)
	{
		const float4* pos = cloths[actorSlot].mPosition_InvMass;
		if (pos)
		{
			for (PxU32 k = 0u; k < arity; ++k)
			{
				const float4 p = pos[nodes[k]];
				pt += PxVec3(p.x, p.y, p.z) * weights[k];
			}
		}
	}
	return pt;
}
} // namespace softCoupling
} // namespace physx

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuResetSoftCouplingLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	if (tid == 0u && iter.softCouplingCounters)
		*iter.softCouplingCounters = {};
	if (iter.softCouplingCounts)
	{
		for (PxU32 b = tid; b < iter.totalBodies; b += stride)
			iter.softCouplingCounts[b] = 0u;
	}
}

extern "C" __global__ __launch_bounds__(256, 1) void avbdGpuBuildSoftCouplingCsrLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.softCouplingRows || !iter.softCouplingCounters || !iter.softCouplingCounts ||
		!iter.softCouplingOffsets || !iter.softCouplingCursors || !iter.softCouplingRowIds)
		return;

	__shared__ PxU32 sh[256];
	const PxU32 n = iter.totalBodies;
	PxU32 carry = 0u;
	for (PxU32 tile = 0u; tile < n; tile += 256u)
	{
		const PxU32 b = tile + threadIdx.x;
		const PxU32 cnt = (b < n && iter.livePoses[b].isDynamic) ? iter.softCouplingCounts[b] : 0u;
		sh[threadIdx.x] = cnt;
		__syncthreads();
		for (PxU32 s = 1u; s < 256u; s <<= 1)
		{
			const PxU32 add = (threadIdx.x >= s) ? sh[threadIdx.x - s] : 0u;
			__syncthreads();
			if (threadIdx.x >= s)
				sh[threadIdx.x] += add;
			__syncthreads();
		}
		if (b < n)
		{
			const PxU32 excl = carry + ((threadIdx.x > 0u) ? sh[threadIdx.x - 1u] : 0u);
			iter.softCouplingOffsets[b] = excl;
			iter.softCouplingCursors[b] = excl;
			if (!iter.livePoses[b].isDynamic)
				iter.softCouplingCounts[b] = 0u;
		}
		carry += sh[255];
		__syncthreads();
	}
	if (threadIdx.x == 0u)
	{
		iter.softCouplingOffsets[n] = carry;
		iter.softCouplingCounters->numDynamicRows = carry;
	}
	__syncthreads();

	if (carry == 0u)
		return;

	const PxU32 numRows = PxMin(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
	for (PxU32 i = threadIdx.x; i < numRows; i += 256u)
	{
		const AvbdGpuCouplingRow& row = iter.softCouplingRows[i];
		if ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_DYNAMIC_RB)) !=
			(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_DYNAMIC_RB))
			continue;
		const PxU32 rb = row.body;
		if (rb == 0u || rb >= n || !iter.livePoses[rb].isDynamic)
			continue;
		const PxU32 dst = atomicAdd(&iter.softCouplingCursors[rb], 1u);
		if (dst < iter.softCouplingCapacity)
			iter.softCouplingRowIds[dst] = i;
	}
	__syncthreads();

	// Multiplicity-aware per-body conditioning for dynamic soft-rigid contacts:
	// (a) For buried volume contacts, normalize by multiplicity so internal tet witnesses
	//     cannot overpower static ground contacts or create discontinuous exit torque spikes.
	// (b) For regular dynamic contacts (cloth or volume), scale the rigid body's per-contact
	//     effective mobility by its simultaneous contact count so initial normal and tangential
	//     AL metrics stay invariant to FEM mesh resolution (avoiding N-fold over-stiff friction).
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxU32 dynContactMask = eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT | eAVBD_COUPLE_DYNAMIC_RB;
	const PxU32 volContactMask = dynContactMask | eAVBD_COUPLE_IS_VOLUME;
	for (PxU32 b = threadIdx.x; b < n; b += 256u)
	{
		const PxU32 beg = iter.softCouplingOffsets[b];
		const PxU32 end = iter.softCouplingOffsets[b + 1u];
		if (beg >= end || end > iter.softCouplingCapacity || !iter.bodiesCold)
			continue;
		bool hasBuried = false;
		PxU32 buriedCnt = 0u;
		PxU32 contactCnt = 0u;
		PxU32 closingCnt = 0u;
		for (PxU32 slot = beg; slot < end; ++slot)
		{
			const AvbdGpuCouplingRow& r = iter.softCouplingRows[iter.softCouplingRowIds[slot]];
			if ((r.flags & dynContactMask) == dynContactMask)
			{
				++contactCnt;
				if (r.flags & eAVBD_COUPLE_CLOSING)
					++closingCnt;
				if ((r.flags & volContactMask) == volContactMask && (r.flags & eAVBD_COUPLE_BURIED))
				{
					hasBuried = true;
					++buriedCnt;
				}
			}
		}
		if (contactCnt == 0u)
			continue;
		const AvbdGpuBodyCold& bcBody = iter.bodiesCold[b];
		if (!(bcBody.invMass > 1.0e-12f))
			continue;
		if (hasBuried)
		{
			PxReal bodyCap = 1.5f;
			if (b < iter.numRigidBodies && bcBody.maxPenBias < 0.0f && PxIsFinite(bcBody.maxPenBias))
				bodyCap = PxMin(bodyCap, -bcBody.maxPenBias);
			const PxReal maxNegGap = -bodyCap * dt;
			const PxU32 effCnt = PxMax(buriedCnt, end - beg);
			const PxReal buriedRhoCap = (0.35f * invDt2 / bcBody.invMass) / PxReal(PxMax(1u, effCnt));
			for (PxU32 slot = beg; slot < end; ++slot)
			{
				AvbdGpuCouplingRow& r = iter.softCouplingRows[iter.softCouplingRowIds[slot]];
				if ((r.flags & volContactMask) != volContactMask)
					continue;
				if ((r.flags & eAVBD_COUPLE_BURIED) || r.gap < -0.004f)
				{
					r.flags |= eAVBD_COUPLE_BURIED;
					r.localAnchor = PxVec3(0.0f);
					r.startAnchor = bcBody.startPose.p;
					r.rigidMobility = bcBody.invMass;
					r.friction = 0.0f;
					r.gap = PxMax(r.gap, maxNegGap);
					r.rho = PxMin(r.rho, buriedRhoCap);
					r.rhoT = 0.0f;
				}
			}
			continue;
		}
		if (invDt2 > 0.0f)
		{
			// Condition by predicted closing (load-bearing) contact multiplicity rather than
			// total speculative contactOffset count, so separated bystander rows cannot dilute
			// active normal or tangential stiffness on fine meshes.
			const PxReal mult = PxReal(PxMax(1u, closingCnt));
			for (PxU32 slot = beg; slot < end; ++slot)
			{
				AvbdGpuCouplingRow& r = iter.softCouplingRows[iter.softCouplingRowIds[slot]];
				if ((r.flags & dynContactMask) != dynContactMask)
					continue;
				const PxReal effRigidMob = r.rigidMobility * mult;
				const PxReal effTransMob = bcBody.invMass * mult;
				const bool isVol = (r.flags & eAVBD_COUPLE_IS_VOLUME) != 0u;
				// Collective normal support and tangential sliding across a multi-contact
				// sheet patch act through the rigid body's translational mobility
				// (bcBody.invMass * mult) rather than single-point corner rocking mobility
				// (r.rigidMobility). Bounding normal stiffness at 4 * M and tangential
				// stiffness at 2 * M keeps normal convergence crisp (rho >= 2 * rhoT) and
				// invariant across mesh resolution and corner-vs-center contact placement,
				// while naturally reducing to invDt2 / r.femMobility on deformable cloth.
				const PxReal effTangRigidMob = isVol ? effRigidMob : (0.5f * effTransMob);
				const PxReal effW = r.femMobility + effTangRigidMob;
				if (effW > 1.0e-12f)
					r.rhoT = PxMin(invDt2 / effW, AVBD_CONTACT_PENALTY_MAX);
				const PxReal effNormMob = isVol ? effRigidMob : effTransMob;
				if (effNormMob > 1.0e-12f)
				{
					const PxReal normBudget = 4.0f * invDt2 / effNormMob;
					r.rho = PxMin(r.rho, normBudget);
				}
			}
		}
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuSyncCouplingFemLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxgFEMCloth* PX_RESTRICT cloths,
	PxU32 numCloths,
	const PxVec3* PX_RESTRICT volumePosCurr,
	PxU32 totalVolumeVerts)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.softCouplingCounters)
		return;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	if (iter.softCouplingRows)
	{
		const PxU32 numRows = PxMin(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
		for (PxU32 i = tid; i < numRows; i += stride)
		{
			AvbdGpuCouplingRow& row = iter.softCouplingRows[i];
			if ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_DYNAMIC_RB)) !=
				(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_DYNAMIC_RB))
				continue;
			row.femPoint = softCoupling::evalFemPoint(
				(row.flags & eAVBD_COUPLE_IS_VOLUME) != 0u, row.actorSlot,
				row.arity, row.nodes, row.weights,
				cloths, numCloths, volumePosCurr, totalVolumeVerts);
		}
	}

	if (iter.softFemAttachRows)
	{
		const PxU32 numFem = PxMin(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity);
		for (PxU32 a = tid; a < numFem; a += stride)
		{
			AvbdGpuFemAttachRow& row = iter.softFemAttachRows[a];
			if (!(row.flags & eAVBD_FEM_ATT_ACTIVE))
				continue;
			row.p0 = softCoupling::evalFemPoint(
				(row.flags & eAVBD_FEM_ATT_VOL0) != 0u, row.actor0,
				row.arity0, row.nodes0, row.weights0,
				cloths, numCloths, volumePosCurr, totalVolumeVerts);
			row.p1 = softCoupling::evalFemPoint(
				(row.flags & eAVBD_FEM_ATT_VOL1) != 0u, row.actor1,
				row.arity1, row.nodes1, row.weights1,
				cloths, numCloths, volumePosCurr, totalVolumeVerts);
		}
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuUpdateCouplingDualLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxgFEMCloth* PX_RESTRICT cloths,
	PxU32 numCloths,
	const PxVec3* PX_RESTRICT volumePosCurr,
	PxU32 totalVolumeVerts,
	PxReal contactGrow,
	PxReal attachGrow)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.softCouplingCounters)
		return;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	if (iter.softCouplingRows)
	{
		const PxU32 numRows = PxMin(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
		for (PxU32 i = tid; i < numRows; i += stride)
		{
			AvbdGpuCouplingRow& row = iter.softCouplingRows[i];
			if (!(row.flags & eAVBD_COUPLE_ACTIVE) || !(row.rho > 0.0f))
				continue;
			const PxVec3 pFem = softCoupling::evalFemPoint(
				(row.flags & eAVBD_COUPLE_IS_VOLUME) != 0u, row.actorSlot,
				row.arity, row.nodes, row.weights,
				cloths, numCloths, volumePosCurr, totalVolumeVerts);
			row.femPoint = pFem;

			const bool hasBody = (row.body != 0u && row.body < iter.totalBodies);
			if (row.flags & eAVBD_COUPLE_CONTACT)
			{
				const PxVec3 n = row.normal;
				PxVec3 rigidDisp(0.0f);
				if (hasBody)
				{
					const AvbdGpuLivePose lp = iter.livePoses[row.body];
					rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
				}
				const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
				const softCoupling::ContactEval ev = softCoupling::evalContactForce(row, n, delta);
				row.dual = ev.force;
				if (ev.sn > 0.0f && !(row.flags & eAVBD_COUPLE_BURIED))
					row.rho = PxMin(row.rho * contactGrow, AVBD_CONTACT_PENALTY_MAX);
				if (ev.stick && !(row.flags & eAVBD_COUPLE_BURIED))
					row.rhoT = PxMin(softCoupling::contactTangentMetric(row.rho, row.rhoT) * contactGrow, AVBD_CONTACT_PENALTY_MAX);
			}
			else
			{
				PxVec3 pRb = row.localAnchor;
				if (hasBody)
				{
					const AvbdGpuLivePose lp = iter.livePoses[row.body];
					pRb = lp.p + lp.q.rotate(row.localAnchor);
				}
				const PxVec3 err = pFem - pRb;
				row.dual += err * row.rho;
				const PxReal wTot = PxMax(1.0e-12f, row.femMobility + row.rigidMobility);
				const PxReal rhoCap = PxMin(512.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
				row.rho = PxMin(row.rho * attachGrow, rhoCap);
			}
		}
	}

	if (iter.softFemAttachRows)
	{
		const PxU32 numFem = PxMin(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity);
		for (PxU32 a = tid; a < numFem; a += stride)
		{
			AvbdGpuFemAttachRow& row = iter.softFemAttachRows[a];
			if (!(row.flags & eAVBD_FEM_ATT_ACTIVE) || !(row.rho > 0.0f))
				continue;
			const PxVec3 p0 = softCoupling::evalFemPoint(
				(row.flags & eAVBD_FEM_ATT_VOL0) != 0u, row.actor0,
				row.arity0, row.nodes0, row.weights0,
				cloths, numCloths, volumePosCurr, totalVolumeVerts);
			const PxVec3 p1 = softCoupling::evalFemPoint(
				(row.flags & eAVBD_FEM_ATT_VOL1) != 0u, row.actor1,
				row.arity1, row.nodes1, row.weights1,
				cloths, numCloths, volumePosCurr, totalVolumeVerts);
			row.p0 = p0;
			row.p1 = p1;
			if (row.flags & eAVBD_FEM_ATT_CONTACT)
			{
				const PxVec3 delta = (p0 - row.p0Start) - (p1 - row.p1Start);
				const softCoupling::ContactEval ev = softCoupling::evalFemContactForce(row, delta);
				row.dual = ev.force;
				if (ev.sn > 0.0f)
					row.rho = PxMin(row.rho * contactGrow, AVBD_CONTACT_PENALTY_MAX);
				if (ev.stick)
					row.rhoT = PxMin(softCoupling::contactTangentMetric(row.rho, row.rhoT) * contactGrow, AVBD_CONTACT_PENALTY_MAX);
			}
			else
			{
				row.dual += (p0 - p1) * row.rho;
				const PxReal femGrow = (attachGrow > 2.0f) ? 3.2f : PxMax(attachGrow, 1.5f);
				const PxReal rhoCap = PxMin(4096.0f * invDt2 / PxMax(1.0e-12f, row.invW), AVBD_CONTACT_PENALTY_MAX);
				row.rho = PxMin(row.rho * femGrow, rhoCap);
			}
		}
	}
}

#endif // PXG_AVBD_SOFT_RIGID_CUH
