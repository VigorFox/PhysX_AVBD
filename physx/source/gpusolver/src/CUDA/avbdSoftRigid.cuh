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
				PxVec3 n = row.normal;
				PxVec3 rigidDisp(0.0f);
				if (hasBody)
				{
					const AvbdGpuLivePose lp = iter.livePoses[row.body];
					n = lp.q.rotate(row.localNormal);
					row.normal = n;
					rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
				}
				const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
				PxVec3 f(0.0f);
				PxReal sn = 0.0f, st = 0.0f;
				softCoupling::evalContactForce(row, n, delta, f, sn, st);
				row.dual = f;
				if (sn > 0.0f)
					row.rho = PxMin(row.rho * contactGrow, AVBD_CONTACT_PENALTY_MAX);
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
			row.dual += (p0 - p1) * row.rho;
			const PxReal femGrow = PxMax(attachGrow, 1.5f);
			const PxReal rhoCap = PxMin(4096.0f * invDt2 / PxMax(1.0e-12f, row.invW), AVBD_CONTACT_PENALTY_MAX);
			row.rho = PxMin(row.rho * femGrow, rhoCap);
		}
	}
}

#endif // PXG_AVBD_SOFT_RIGID_CUH
