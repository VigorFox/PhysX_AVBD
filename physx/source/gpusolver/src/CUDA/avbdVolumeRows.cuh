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

#ifndef PXG_AVBD_VOLUME_ROWS_CUH
#define PXG_AVBD_VOLUME_ROWS_CUH

#include "avbd/AvbdVolumeTable.h"
#include "PxgSoftBody.h"
#include "PxsDeformableVolumeMaterialCore.h"

namespace physx
{
namespace volumeNodal
{

__device__ __forceinline__ PxVec3 vec3(float4 v) { return PxVec3(v.x, v.y, v.z); }

__device__ __forceinline__ PxReal evalTetDet(
	const Dy::AvbdNodalVolumeElement& e,
	const PxVec3* PX_RESTRICT pos,
	PxU32 overrideV,
	const PxVec3& overrideP)
{
	PxVec3 x[4];
	#pragma unroll
	for (PxU32 j = 0u; j < 4u; ++j)
	{
		const PxU32 u = e.nodes[j];
		x[j] = (u == overrideV) ? overrideP : pos[u];
	}
	const PxMat33 F = Dy::avbdVolumeGradient<PxReal>(e, x);
	return F.column0.dot(F.column1.cross(F.column2));
}

__device__ __noinline__ void solveVertex3x3(
	const AvbdGlobalVolumePool& pool,
	const IterativeSolveDataAvbd& iter,
	PxU32 v,
	PxReal dt)
{
	const PxU32 actIdx = pool.vertexActor[v];
	if (pool.actorInvalid[actIdx] != 0u)
		return;
	const PxReal invM = pool.invMass[v];
	if (!(invM > 0.0f))
		return;

	const AvbdVolumeActorDesc& act = pool.actors[actIdx];
	const PxVec3 p = pool.posCurr[v];
	const PxReal inertia = 1.0f / (dt * dt * invM);
	PxVec3 g = (p - pool.posHat[v]) * inertia;
	PxMat33 H = PxMat33(PxIdentity) * inertia;
	const bool hasVisc = (act.hasElasticDamp != 0u) && (pool.startMetrics != NULL) && (act.elasticityDamping > 0.0f);
	const PxReal visc = hasVisc ? (act.elasticityDamping / dt) : 0.0f;
	// Exact polynomial increment coefficients matching CPU DyAvbdDynamics (zero FP32 E_cand - E_0 cancellation).
	PxVec3 qg = g;
	PxMat33 qh = H;
	PxVec3 cubic(0.0f);
	PxReal quartic = 0.0f;
	PxReal E0Contact = 0.0f;
	bool hasContact = false;

	// 1) Incident Stable Neo-Hookean tetrahedra via shared Dy::avbdSampleNodalVolume<PxReal>.
	const PxU32 tBegin = pool.vertexTetOffsets[v];
	const PxU32 tEnd = pool.vertexTetOffsets[v + 1u];
	for (PxU32 tIdx = tBegin; tIdx < tEnd; ++tIdx)
	{
		const PxU32 ref = pool.vertexTetRefs[tIdx];
		const PxU32 tet = ref >> 2;
		const PxU32 corner = ref & 3u;
		const Dy::AvbdNodalVolumeElement& e = pool.elements[tet];
		PxVec3 x[4];
		#pragma unroll
		for (PxU32 j = 0u; j < 4u; ++j)
			x[j] = pool.posCurr[e.nodes[j]];
		Dy::AvbdNodalWorkT<PxReal> work;
		const PxMat33* startM = hasVisc ? (pool.startMetrics + tet) : NULL;
		const Dy::AvbdNodalShellSampleT<PxReal> s = Dy::avbdSampleNodalVolume<PxReal>(
			e, x, act.mu, act.lambda, corner, NULL, startM, visc, hasVisc ? &work : NULL);
		if (!s.valid)
		{
			atomicOr(&pool.actorInvalid[actIdx], 2u);
			return;
		}
		g += s.gradient;
		H += s.metric;
		if (hasVisc)
		{
			qg += s.gradient;
			qh += s.metric + PxMat33(PxIdentity) * work.geometric;
			if (work.geometric > 0.0f)
				H += PxMat33(PxIdentity) * work.geometric;
			cubic += work.cubic;
			quartic += work.quartic;
		}
	}

	// 2) Incident unified soft-rigid contacts & 3D bilateral attachments.
	const AvbdGpuLivePose* PX_RESTRICT livePoses = iter.livePoses;
	const AvbdGpuCouplingRow* PX_RESTRICT cRows = iter.softCouplingRows;
	if (cRows)
	{
		for (PxU32 ref = pool.coupleHeads[v]; ref != PX_MAX_U32;)
		{
			const AvbdGpuCouplingRow& row = cRows[ref >> 2];
			const PxU32 k = ref & 3u;
			if ((row.flags & eAVBD_COUPLE_ACTIVE) && (row.rho > 0.0f))
			{
				const PxReal w = row.weights[k];
				PxVec3 pFem(0.0f);
				for (PxU32 m = 0u; m < row.arity; ++m)
					pFem += pool.posCurr[row.nodes[m]] * row.weights[m];
				if (row.flags & eAVBD_COUPLE_CONTACT)
				{
					PxVec3 n = row.normal;
					PxVec3 rigidDisp(0.0f);
					if (row.body != 0u && livePoses)
					{
						const AvbdGpuLivePose lp = livePoses[row.body];
						n = lp.q.rotate(row.localNormal);
						rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
					}
					const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
					PxVec3 f(0.0f);
					PxReal sn = 0.0f, st = 0.0f;
					softCoupling::evalContactForce(row, n, delta, f, sn, st);
					g += f * w;
					H += (Dy::avbdNodalOuter(n, n) * (sn - st) + PxMat33(PxIdentity) * st) * (w * w);
					if (hasVisc)
					{
						hasContact = true;
						const PxReal cn = row.gap + delta.dot(n);
						E0Contact += Dy::avbdBoundedRowEnergyT<PxReal>(cn, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
					}
				}
				else
				{
					PxVec3 pRb = row.localAnchor;
					if (row.body != 0u && livePoses)
					{
						const AvbdGpuLivePose lp = livePoses[row.body];
						pRb = lp.p + lp.q.rotate(row.localAnchor);
					}
					const PxVec3 err = pFem - pRb;
					const PxVec3 f = row.dual + err * row.rho;
					const PxVec3 gw = f * w;
					const PxReal kw = row.rho * w * w;
					g += gw;
					H += PxMat33(PxIdentity) * kw;
					if (hasVisc)
					{
						qg += gw;
						qh += PxMat33(PxIdentity) * kw;
					}
				}
			}
			ref = row.next[k];
		}
	}

	// 3) Incident unified FEM-FEM bilateral attachments (volume-volume & cloth-volume).
	const AvbdGpuFemAttachRow* PX_RESTRICT fRows = iter.softFemAttachRows;
	if (fRows)
	{
		for (PxU32 ref = pool.femAttachHeads[v]; ref != PX_MAX_U32;)
		{
			const AvbdGpuFemAttachRow& fRow = fRows[ref >> 3];
			const PxU32 side = (ref >> 2) & 1u;
			const PxU32 k = ref & 3u;
			if ((fRow.flags & eAVBD_FEM_ATT_ACTIVE) && (fRow.rho > 0.0f))
			{
				const PxU32 arity = (side == 0u) ? fRow.arity0 : fRow.arity1;
				const PxU32* nds = (side == 0u) ? fRow.nodes0 : fRow.nodes1;
				const PxReal* wts = (side == 0u) ? fRow.weights0 : fRow.weights1;
				PxVec3 pSelf(0.0f);
				for (PxU32 m = 0u; m < arity; ++m)
					pSelf += pool.posCurr[nds[m]] * wts[m];
				const PxVec3 pOther = (side == 0u) ? fRow.p1 : fRow.p0;
				const PxVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
				const PxVec3 f = fRow.dual + err * fRow.rho;
				const PxReal sign = (side == 0u) ? 1.0f : -1.0f;
				const PxReal w = wts[k];
				const bool sameDomainJacobi = ((fRow.flags & (eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1)) ==
					(eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1));
				const PxReal mmScale = sameDomainJacobi ? 2.0f : 1.0f;
				const PxVec3 gw = f * (sign * w);
				const PxReal kw = fRow.rho * w * w;
				g += gw;
				H += PxMat33(PxIdentity) * (mmScale * kw);
				if (hasVisc)
				{
					qg += gw;
					qh += PxMat33(PxIdentity) * kw;
				}
			}
			ref = (side == 0u) ? fRow.next0[k] : fRow.next1[k];
		}
	}

	// 4) Solve 3x3 SPD system: H * dp = -g.
	PxVec3 dp(0.0f);
	if (!Dy::avbdSolveNodal3<PxReal>(H, g, dp))
	{
		atomicOr(&pool.actorInvalid[actIdx], 4u);
		return;
	}

	// 5) Exact analytical affine-J inversion guard across all incident tetrahedra.
	// With one moving vertex, J(p + alpha * dp) is strictly linear in alpha.
	PxReal alpha = 1.0f;
	const PxVec3 pFull = p + dp;
	for (PxU32 tIdx = tBegin; tIdx < tEnd; ++tIdx)
	{
		const PxU32 tet = pool.vertexTetRefs[tIdx] >> 2;
		const Dy::AvbdNodalVolumeElement& e = pool.elements[tet];
		const PxReal minJ = pool.tetMinJ[tet];
		const PxReal J1 = evalTetDet(e, pool.posCurr, v, pFull);
		if (!PxIsFinite(J1))
		{
			alpha = 0.0f;
			break;
		}
		if (J1 < minJ)
		{
			const PxReal J0 = evalTetDet(e, pool.posCurr, v, p);
			const PxReal denom = J0 - J1;
			if (J0 > minJ && denom > 1.0e-12f)
				alpha = PxMin(alpha, 0.85f * (J0 - minJ) / denom);
			else
				alpha = 0.0f;
		}
	}

	if (!(alpha > 0.0f))
		return;

	auto pathValid = [&](const PxVec3& pCand) -> bool
	{
		if (!pCand.isFinite())
			return false;
		for (PxU32 tIdx = tBegin; tIdx < tEnd; ++tIdx)
		{
			const PxU32 tet = pool.vertexTetRefs[tIdx] >> 2;
			const Dy::AvbdNodalVolumeElement& e = pool.elements[tet];
			PxVec3 start[4], end[4];
			#pragma unroll
			for (PxU32 j = 0u; j < 4u; ++j)
			{
				const PxU32 u = e.nodes[j];
				start[j] = pool.posStart[u];
				end[j] = (u == v) ? pCand : pool.posCurr[u];
			}
			if (!Dy::avbdNodalVolumePath<PxReal>(e, start, end))
				return false;
		}
		return true;
	};

	// 6) When Kelvin-Voigt viscosity is active (exact quartic single-vertex potential),
	// evaluate the analytical polynomial energy increment dE(dx) without FP32 subtraction
	// cancellation or redundant tet re-sampling, matching CPU DyAvbdDynamics.
	if (hasVisc)
	{
		const PxReal baseSlope = g.dot(dp);
		if (!(baseSlope < 0.0f))
			return;
		for (PxU32 ls = 0u; ls < 8u; ++ls)
		{
			const PxVec3 dx = dp * alpha;
			const PxVec3 pCand = p + dx;
			const PxReal l2 = dx.magnitudeSquared();
			PxReal dE = dx.dot(qg + (qh * dx) * 0.5f) + l2 * (cubic.dot(dx) + quartic * l2);
			if (hasContact && cRows)
			{
				PxReal EcContact = 0.0f;
				for (PxU32 ref = pool.coupleHeads[v]; ref != PX_MAX_U32;)
				{
					const AvbdGpuCouplingRow& row = cRows[ref >> 2];
					const PxU32 k = ref & 3u;
					if ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT)) ==
						(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT) && (row.rho > 0.0f))
					{
						PxVec3 pFem(0.0f);
						for (PxU32 m = 0u; m < row.arity; ++m)
						{
							const PxU32 u = row.nodes[m];
							pFem += ((u == v) ? pCand : pool.posCurr[u]) * row.weights[m];
						}
						PxVec3 n = row.normal;
						PxVec3 rigidDisp(0.0f);
						if (row.body != 0u && livePoses)
						{
							const AvbdGpuLivePose lp = livePoses[row.body];
							n = lp.q.rotate(row.localNormal);
							rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
						}
						const PxReal cn = row.gap + ((pFem - row.femStartPoint) - rigidDisp).dot(n);
						EcContact += Dy::avbdBoundedRowEnergyT<PxReal>(cn, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
					}
					ref = row.next[k];
				}
				dE += (EcContact - E0Contact);
			}
			const PxReal slope = baseSlope * alpha;
			if (PxIsFinite(dE) && dE <= 1.0e-4f * slope && pathValid(pCand))
			{
				pool.posCurr[v] = pCand;
				return;
			}
			alpha *= 0.5f;
		}
		return;
	}

	// 7) Enforce inductive Bernstein continuous-path validity so every accepted vertex
	// move preserves avbdNodalVolumePath(posStart, posCurr) across all incident tets.
	for (PxU32 ls = 0u; ls < 6u; ++ls)
	{
		const PxVec3 pNext = p + dp * alpha;
		if (pathValid(pNext))
		{
			pool.posCurr[v] = pNext;
			return;
		}
		alpha *= 0.5f;
	}
}

} // namespace volumeNodal
} // namespace physx

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeBeginVertsLaunch(
	AvbdGlobalVolumePool pool,
	const PxgSoftBody* PX_RESTRICT softBodies,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const PxReal dt = sharedDesc->dt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	const PxU32 volContactErr = (pool.volumeContacts && (*pool.volumeContacts != 0u)) ? 1u : 0u;
	for (PxU32 a = tid; a < pool.nbActiveActors; a += stride)
	{
		pool.actorInvalid[a] = volContactErr;
		pool.actorHatBad[a] = 0u;
	}

	for (PxU32 v = tid; v < pool.totalVerts; v += stride)
	{
		const PxU32 actIdx = pool.vertexActor[v];
		const PxU32 localV = pool.vertexLocalId[v];
		const AvbdVolumeActorDesc& act = pool.actors[actIdx];
		const PxgSoftBody& sb = softBodies[act.slot];
		const float4 p = sb.mSimPosition_InvMass[localV];
		const float4 vel = sb.mSimVelocity_InvMass[localV];
		const PxVec3 start(p.x, p.y, p.z);
		const PxVec3 v0(vel.x, vel.y, vel.z);
		if (!(p.w >= 0.0f && PxIsFinite(p.w) && start.isFinite() && v0.isFinite()))
		{
			atomicOr(&pool.actorInvalid[actIdx], 4u);
			pool.posStart[v] = PxVec3(0.0f);
			pool.posCurr[v] = PxVec3(0.0f);
			pool.posHat[v] = PxVec3(0.0f);
			pool.invMass[v] = 0.0f;
		}
		else
		{
			const PxReal damp = 1.0f - PxMin(1.0f, PxMax(0.0f, act.linearDamping) * dt);
			const PxVec3 hat = (p.w > 0.0f) ? (start + (v0 + act.gravity * dt) * (damp * dt)) : start;
			pool.posStart[v] = start;
			pool.posCurr[v] = start;
			pool.posHat[v] = hat;
			pool.invMass[v] = p.w;
		}
		pool.coupleHeads[v] = PX_MAX_U32;
		pool.femAttachHeads[v] = PX_MAX_U32;
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeBeginTetsLaunch(
	AvbdGlobalVolumePool pool)
{
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	for (PxU32 k = tid; k < pool.totalTets; k += stride)
	{
		const PxU32 actIdx = pool.tetActor[k];
		const Dy::AvbdNodalVolumeElement& e = pool.elements[k];
		PxVec3 x0[4], xH[4];
		#pragma unroll
		for (PxU32 j = 0u; j < 4u; ++j)
		{
			const PxU32 u = e.nodes[j];
			x0[j] = pool.posStart[u];
			xH[j] = pool.posHat[u];
		}
		const PxMat33 F0 = Dy::avbdVolumeGradient<PxReal>(e, x0);
		const PxReal J0 = F0.column0.dot(F0.column1.cross(F0.column2));
		if (!(J0 > 0.0f) || !PxIsFinite(J0))
		{
			atomicOr(&pool.actorInvalid[actIdx], 2u);
			pool.tetMinJ[k] = 0.05f;
			continue;
		}
		const PxReal minJ = Dy::avbdNodalVolumeLowerBound<PxReal>(J0);
		pool.tetMinJ[k] = minJ;
		if (pool.startMetrics != NULL)
			pool.startMetrics[k] = F0.getTranspose() * F0;

		const PxMat33 FH = Dy::avbdVolumeGradient<PxReal>(e, xH);
		const PxReal JH = FH.column0.dot(FH.column1.cross(FH.column2));
		if (!PxIsFinite(JH) || JH < minJ || !Dy::avbdNodalVolumePath<PxReal>(e, x0, xH))
			atomicExch(&pool.actorHatBad[actIdx], 1u);
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeAdmitHatLaunch(
	AvbdGlobalVolumePool pool)
{
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	for (PxU32 v = tid; v < pool.totalVerts; v += stride)
	{
		const PxU32 actIdx = pool.vertexActor[v];
		if (pool.actorInvalid[actIdx] == 0u && pool.actorHatBad[actIdx] == 0u)
			pool.posCurr[v] = pool.posHat[v];
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuVolumeCompileContactsLaunch(
	AvbdGlobalVolumePool pool,
	const PxgSoftBody* PX_RESTRICT softBodies,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!pool.rigidContacts || !iter.softCouplingRows || !iter.softCouplingCounters)
		return;
	const PxU32 count = *pool.rigidContacts;
	const AvbdVolumeNp& np = pool.np;
	if (count > np.capacity)
	{
		if (blockIdx.x == 0u && threadIdx.x == 0u && pool.nbActiveActors > 0u)
			atomicOr(&pool.actorInvalid[0], 16u);
		return;
	}
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 i = tid; i < count; i += stride)
	{
		const PxgFemOtherContactInfo info = np.info[i];
		const PxU32 key = PxU32(info.pairInd1);
		const PxU32 slot = PxGetSoftBodyId(key);
		const PxU32 origTet = PxGetSoftBodyElementIndex(key);
		if (slot >= pool.numSoftBodySlots)
			continue;
		const PxU32 actIdx = pool.slotToActive[slot];
		if (actIdx >= pool.nbActiveActors)
			continue;
		if (origTet == PX_MAX_NB_DEFORMABLE_VOLUME_TET)
			continue;
		const AvbdVolumeActorDesc& act = pool.actors[actIdx];
		const PxgSoftBody& sb = softBodies[slot];
		if (origTet >= act.tetCount || info.getRigidMaterialIndex() >= np.rigidMaterialCount ||
			sb.mMaterialIndices[origTet] >= np.volumeMaterialCount)
		{
			atomicOr(&pool.actorInvalid[actIdx], 32u);
			continue;
		}

		const float4 n4 = np.normals[i];
		const float4 p4 = np.points[i];
		const float4 bc4 = np.barycentrics[i];
		const PxVec3 worldN(n4.x, n4.y, n4.z);
		const PxVec3 worldP(p4.x, p4.y, p4.z);
		const PxReal gap = n4.w - p4.w;
		const PxsMaterialData& rigidMat = np.rigidMaterials[info.getRigidMaterialIndex()];
		const PxsDeformableVolumeMaterialData& volMat = np.volumeMaterials[sb.mMaterialIndices[origTet]];
		const PxReal friction = combineScalars(rigidMat.dynamicFriction, volMat.dynamicFriction, rigidMat.fricCombineMode);

		if (!worldN.isNormalized() || !worldP.isFinite() || !PxIsFinite(gap) ||
			!PxIsFinite(bc4.x) || !PxIsFinite(bc4.y) || !PxIsFinite(bc4.z) || !PxIsFinite(bc4.w) ||
			PxAbs(bc4.x + bc4.y + bc4.z + bc4.w - 1.0f) > 1.0e-4f ||
			!PxIsFinite(friction) || friction < 0.0f)
		{
			atomicOr(&pool.actorInvalid[actIdx], 32u);
			continue;
		}

		const PxNodeIndex node(info.pairInd0);
		PxU32 rb = 0u;
		bool isDyn = false;
		if (!node.isStaticBody())
		{
			if (node.isArticulation())
			{
				if (!iter.useFeatherstoneCoupling || !iter.artiCoreDesc || !iter.artiLinkBase)
				{
					atomicOr(&pool.actorInvalid[actIdx], 1u);
					continue;
				}
				const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[node.index()].articulationRemapId;
				const PxU32 base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
				if (base == 0xFFFFFFFFu)
				{
					atomicOr(&pool.actorInvalid[actIdx], 1u);
					continue;
				}
				rb = base + node.articulationLinkId();
			}
			else
			{
				rb = pool.solverIndices ? pool.solverIndices[node.index()] : 0u;
			}
			if (rb == 0u || rb >= pool.numRigidBodies)
			{
				atomicOr(&pool.actorInvalid[actIdx], 1u);
				continue;
			}
		}

		const Dy::AvbdNodalVolumeElement& e = pool.elements[act.tetBase + origTet];
		const PxReal rawW[4] = { bc4.x, bc4.y, bc4.z, bc4.w };
		PxU32 arity = 0u;
		PxU32 nodes[4] = { 0u, 0u, 0u, 0u };
		PxReal wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

		// Snap exact/near-vertex contacts to arity = 1 to minimize per-vertex contact valence.
		for (PxU32 j = 0u; j < 4u; ++j)
		{
			const PxU32 gv = e.nodes[j];
			if (worldP == pool.posStart[gv] || rawW[j] > 0.9995f)
			{
				arity = 1u;
				nodes[0] = gv;
				wts[0] = 1.0f;
				break;
			}
		}
		if (arity == 0u)
		{
			PxReal wSum = 0.0f;
			for (PxU32 j = 0u; j < 4u; ++j)
			{
				if (PxAbs(rawW[j]) > 1.0e-5f)
				{
					nodes[arity] = e.nodes[j];
					wts[arity] = rawW[j];
					wSum += rawW[j];
					++arity;
				}
			}
			if (arity == 0u || !(PxAbs(wSum) > 1.0e-6f))
				continue;
			const PxReal invWSum = 1.0f / wSum;
			for (PxU32 k = 0u; k < arity; ++k)
				wts[k] *= invWSum;
		}

		PxVec3 femStart(0.0f);
		PxReal femMob = 0.0f;
		for (PxU32 k = 0u; k < arity; ++k)
		{
			femStart += pool.posStart[nodes[k]] * wts[k];
			femMob += wts[k] * wts[k] * pool.invMass[nodes[k]];
		}

		PxVec3 localN = worldN;
		PxVec3 liveN = worldN;
		PxVec3 localAnchor = worldP;
		PxReal rigidMob = 0.0f;
		if (rb != 0u)
		{
			const AvbdGpuBodyCold& bcBody = iter.bodiesCold[rb];
			const AvbdGpuLivePose lp = iter.livePoses[rb];
			isDyn = (bcBody.isDynamic != 0u);
			localAnchor = bcBody.startPose.transformInv(worldP);
			localN = bcBody.startPose.q.rotateInv(worldN);
			liveN = lp.q.rotate(localN);
			if (isDyn)
			{
				const PxVec3 rW = worldP - bcBody.startPose.p;
				const PxVec3 rn = bcBody.startPose.q.rotateInv(rW.cross(worldN));
				rigidMob = bcBody.invMass +
					rn.x * rn.x * bcBody.invInertia.x +
					rn.y * rn.y * bcBody.invInertia.y +
					rn.z * rn.z * bcBody.invInertia.z;
			}
		}

		const PxReal wTot = femMob + rigidMob;
		if (!(wTot > 1.0e-12f))
			continue;

		const PxU32 rIdx = atomicAdd(&iter.softCouplingCounters->numRows, 1u);
		if (rIdx >= iter.softCouplingCapacity)
		{
			atomicOr(&iter.softCouplingCounters->overflow, 1u);
			continue;
		}

		AvbdGpuCouplingRow cRow = {};
		cRow.normal = liveN;
		cRow.gap = gap;
		cRow.localNormal = localN;
		cRow.friction = friction;
		cRow.localAnchor = localAnchor;
		cRow.rho = PxMin(AVBD_CONTACT_CONDITIONING * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
		cRow.startAnchor = worldP;
		cRow.body = rb;
		cRow.dual = PxVec3(0.0f);
		cRow.flags = eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT | eAVBD_COUPLE_IS_VOLUME |
			(isDyn ? eAVBD_COUPLE_DYNAMIC_RB : 0u);
		cRow.femPoint = femStart;
		cRow.actorSlot = slot;
		cRow.femStartPoint = femStart;
		cRow.arity = arity;
		for (PxU32 k = 0u; k < 4u; ++k)
		{
			cRow.nodes[k] = nodes[k];
			cRow.weights[k] = wts[k];
			cRow.next[k] = PX_MAX_U32;
		}
		cRow.rigidMobility = rigidMob;
		cRow.femMobility = femMob;
		cRow.srcRowIdx = i;

		iter.softCouplingRows[rIdx] = cRow;
		for (PxU32 k = 0u; k < arity; ++k)
			iter.softCouplingRows[rIdx].next[k] = atomicExch(pool.coupleHeads + nodes[k], (rIdx << 2) | k);
		if (isDyn)
			atomicAdd(&iter.softCouplingCounts[rb], 1u);
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuVolumeCompileAttachLaunch(
	AvbdGlobalVolumePool pool,
	const PxgSoftBody* PX_RESTRICT softBodies,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!pool.rawAttach || !pool.activeAttachIds || pool.nbRigidAttach == 0u ||
		!iter.softCouplingRows || !iter.softCouplingCounters)
		return;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 a = tid; a < pool.nbRigidAttach; a += stride)
	{
		const PxgFEMRigidAttachment att = pool.rawAttach[pool.activeAttachIds[a]];
		const PxU32 elemId = att.index1;
		const PxU32 slot = PxGetSoftBodyId(elemId);
		const PxU32 elemIdx = PxGetSoftBodyElementIndex(elemId);
		if (slot >= pool.numSoftBodySlots)
			continue;
		const PxU32 actIdx = pool.slotToActive[slot];
		if (actIdx >= pool.nbActiveActors)
			continue;
		const AvbdVolumeActorDesc& act = pool.actors[actIdx];
		const PxgSoftBody& sb = softBodies[slot];

		PxU32 arity = 0u;
		PxU32 nodes[4] = { 0u, 0u, 0u, 0u };
		PxReal wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		if (PxGetIsVertexType(att.baryOrType1))
		{
			if (elemIdx >= act.vertexCount)
			{
				atomicOr(&pool.actorInvalid[actIdx], 32u);
				continue;
			}
			arity = 1u;
			nodes[0] = act.vertexBase + elemIdx;
			wts[0] = 1.0f;
		}
		else
		{
			if (elemIdx >= act.tetCount)
			{
				atomicOr(&pool.actorInvalid[actIdx], 32u);
				continue;
			}
			const uint4 tet = sb.mSimTetIndices[elemIdx];
			if (PxMax(PxMax(tet.x, tet.y), PxMax(tet.z, tet.w)) >= act.vertexCount)
			{
				atomicOr(&pool.actorInvalid[actIdx], 32u);
				continue;
			}
			const PxU32 rawN[4] = { act.vertexBase + tet.x, act.vertexBase + tet.y, act.vertexBase + tet.z, act.vertexBase + tet.w };
			const PxReal rawW[4] = { att.baryOrType1.x, att.baryOrType1.y, att.baryOrType1.z, att.baryOrType1.w };
			for (PxU32 k = 0u; k < 4u; ++k)
			{
				if (PxAbs(rawW[k]) > 1.0e-6f)
				{
					nodes[arity] = rawN[k];
					wts[arity] = rawW[k];
					++arity;
				}
			}
		}
		if (arity == 0u)
			continue;

		const PxNodeIndex node(att.index0);
		PxU32 rb = 0u;
		if (node.isArticulation())
		{
			if (!iter.useFeatherstoneCoupling || !iter.artiCoreDesc || !iter.artiLinkBase)
			{
				atomicOr(&pool.actorInvalid[actIdx], 1u);
				continue;
			}
			const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[node.index()].articulationRemapId;
			const PxU32 base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
			if (base == 0xFFFFFFFFu)
			{
				atomicOr(&pool.actorInvalid[actIdx], 1u);
				continue;
			}
			rb = base + node.articulationLinkId();
		}
		else if (!node.isStaticBody())
		{
			rb = pool.solverIndices ? pool.solverIndices[node.index()] : 0u;
		}
		if (rb >= pool.numRigidBodies)
		{
			atomicOr(&pool.actorInvalid[actIdx], 1u);
			continue;
		}

		PxVec3 femStart(0.0f);
		PxReal femMob = 0.0f;
		for (PxU32 k = 0u; k < arity; ++k)
		{
			femStart += pool.posStart[nodes[k]] * wts[k];
			femMob += wts[k] * wts[k] * pool.invMass[nodes[k]];
		}

		bool isDyn = false;
		PxReal rigidMob = 0.0f;
		PxVec3 startAnchor = att.localPose0;
		if (rb != 0u)
		{
			const AvbdGpuBodyCold& bcBody = iter.bodiesCold[rb];
			const AvbdGpuLivePose lp = iter.livePoses[rb];
			startAnchor = bcBody.startPose.p + bcBody.startPose.q.rotate(att.localPose0);
			if (bcBody.isDynamic)
			{
				isDyn = true;
				const PxVec3 rArm = lp.q.rotate(att.localPose0);
				const PxReal maxInvI = PxMax(bcBody.invInertia.x, PxMax(bcBody.invInertia.y, bcBody.invInertia.z));
				rigidMob = bcBody.invMass + rArm.magnitudeSquared() * maxInvI;
			}
		}

		const PxReal wTot = femMob + rigidMob;
		if (!(wTot > 1.0e-12f))
			continue;

		const PxU32 rIdx = atomicAdd(&iter.softCouplingCounters->numRows, 1u);
		if (rIdx >= iter.softCouplingCapacity)
		{
			atomicOr(&iter.softCouplingCounters->overflow, 1u);
			continue;
		}

		AvbdGpuCouplingRow cRow = {};
		cRow.localAnchor = att.localPose0;
		cRow.startAnchor = startAnchor;
		cRow.body = rb;
		cRow.rho = PxMin(8.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
		cRow.dual = PxVec3(0.0f);
		cRow.flags = eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME | (isDyn ? eAVBD_COUPLE_DYNAMIC_RB : 0u);
		cRow.femPoint = femStart;
		cRow.actorSlot = slot;
		cRow.femStartPoint = femStart;
		cRow.arity = arity;
		for (PxU32 k = 0u; k < 4u; ++k)
		{
			cRow.nodes[k] = nodes[k];
			cRow.weights[k] = wts[k];
			cRow.next[k] = PX_MAX_U32;
		}
		cRow.rigidMobility = rigidMob;
		cRow.femMobility = femMob;
		cRow.srcRowIdx = a;

		iter.softCouplingRows[rIdx] = cRow;
		for (PxU32 k = 0u; k < arity; ++k)
			iter.softCouplingRows[rIdx].next[k] = atomicExch(pool.coupleHeads + nodes[k], (rIdx << 2) | k);
		if (isDyn)
			atomicAdd(&iter.softCouplingCounts[rb], 1u);
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuVolumePrimalColorLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	PxU32 colorIdx)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
	if (colorIdx >= pool.nbColors)
		return;
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxReal dt = sharedDesc->dt;
	const PxU32 begin = pool.globalColorOffsets[colorIdx];
	const PxU32 end = pool.globalColorOffsets[colorIdx + 1u];
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 i = begin + tid; i < end; i += stride)
		volumeNodal::solveVertex3x3(pool, iter, pool.globalColorOrder[i], dt);
}

// Single-block fused vertex-colored 3x3 AVBD primal sweep for small/medium scene volume pools
// (eliminates per-color kernel launch overhead across all sweeps with __syncthreads()).
// Alternates forward/backward color order for symmetric Gauss-Seidel momentum conservation.
extern "C" __global__ __launch_bounds__(256, 2) void avbdGpuVolumePrimalFusedLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	PxU32 sweeps,
	PxU32 parity)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
	if (pool.nbActiveActors == 0u || pool.nbColors == 0u)
		return;
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxReal dt = sharedDesc->dt;
	for (PxU32 sw = 0u; sw < sweeps; ++sw)
	{
		const bool rev = (((sw + parity) & 1u) != 0u);
		for (PxU32 ci = 0u; ci < pool.nbColors; ++ci)
		{
			const PxU32 c = rev ? (pool.nbColors - 1u - ci) : ci;
			const PxU32 begin = pool.globalColorOffsets[c];
			const PxU32 end = pool.globalColorOffsets[c + 1u];
			for (PxU32 i = begin + threadIdx.x; i < end; i += blockDim.x)
				volumeNodal::solveVertex3x3(pool, iter, pool.globalColorOrder[i], dt);
			__syncthreads();
		}
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeCertifyTetsLaunch(
	AvbdGlobalVolumePool pool)
{
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	for (PxU32 k = tid; k < pool.totalTets; k += stride)
	{
		const PxU32 actIdx = pool.tetActor[k];
		if (pool.actorInvalid[actIdx] != 0u)
			continue;
		const Dy::AvbdNodalVolumeElement& e = pool.elements[k];
		PxVec3 start[4], end[4];
		#pragma unroll
		for (PxU32 j = 0u; j < 4u; ++j)
		{
			const PxU32 u = e.nodes[j];
			start[j] = pool.posStart[u];
			end[j] = pool.posCurr[u];
		}
		if (!Dy::avbdNodalVolumePath<PxReal>(e, start, end))
			atomicOr(&pool.actorInvalid[actIdx], 8u);
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumePublishVertsLaunch(
	AvbdGlobalVolumePool pool,
	PxgSoftBody* PX_RESTRICT softBodies,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 a = tid; a < pool.nbActiveActors; a += stride)
	{
		const PxU32 inv = pool.actorInvalid[a];
		if (inv != 0u)
		{
			if (pool.failure)
			{
				atomicOr(const_cast<PxU32*>(pool.failure), inv);
				__threadfence_system();
			}
			atomicOr(&sharedDesc->iterativeData.counters->invalid, 2u);
		}
	}

	for (PxU32 v = tid; v < pool.totalVerts; v += stride)
	{
		const PxU32 actIdx = pool.vertexActor[v];
		if (pool.actorInvalid[actIdx] != 0u)
			continue;
		const AvbdVolumeActorDesc& act = pool.actors[actIdx];
		PxgSoftBody& sb = softBodies[act.slot];
		const PxU32 localV = pool.vertexLocalId[v];
		const PxReal invM = pool.invMass[v];
		const PxVec3 x = pool.posCurr[v];
		PxVec3 vel = (x - pool.posStart[v]) * invDt;
		if (act.maxLinearVelocity < PX_MAX_REAL)
		{
			const PxReal vSq = vel.magnitudeSquared();
			const PxReal limSq = act.maxLinearVelocity * act.maxLinearVelocity;
			if (vSq > limSq && vSq > 1.0e-12f)
				vel *= act.maxLinearVelocity * PxRecipSqrt(vSq);
		}
		sb.mSimPosition_InvMass[localV] = make_float4(x.x, x.y, x.z, invM);
		sb.mSimVelocity_InvMass[localV] = make_float4(vel.x, vel.y, vel.z, invM);
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeSyncCollMeshLaunch(
	AvbdGlobalVolumePool pool,
	PxgSoftBody* PX_RESTRICT softBodies)
{
	const PxU32 actIdx = blockIdx.x;
	if (actIdx >= pool.nbActiveActors || pool.actorInvalid[actIdx] != 0u)
		return;
	PxgSoftBody& sb = softBodies[pool.actors[actIdx].slot];
	const float4* PX_RESTRICT p = sb.mSimPosition_InvMass;
	for (PxU32 i = threadIdx.x; i < sb.mNumVerts; i += blockDim.x)
	{
		const uint4 tet = sb.mSimTetIndices[sb.mVertsRemapInGridModel[i]];
		const float4 w = sb.mVertsBarycentricInGridModel[i];
		const float origW = sb.mPosition_InvMass[i].w;
		const float4 c = p[tet.x] * w.x + p[tet.y] * w.y + p[tet.z] * w.z + p[tet.w] * w.w;
		sb.mPosition_InvMass[i] = make_float4(c.x, c.y, c.z, origW);
	}
}

#endif // PXG_AVBD_VOLUME_ROWS_CUH
