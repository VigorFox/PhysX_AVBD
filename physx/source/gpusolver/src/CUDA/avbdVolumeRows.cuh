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

// A static point support can be open at assembly and close under the free
// material step. Keep the nearest open plane while gathering incident rows.
// All other planes still participate in the ordinary primal and dual updates.
struct OpenPointSupport
{
	PxVec3 normal = PxVec3(0.f);
	PxReal shiftedGap = 0.f;
	PxReal penalty = 0.f;

	__device__ __forceinline__ void include(const AvbdGpuCouplingRow& row, const PxVec3& delta, PxReal slope)
	{
		if (slope != 0.f || row.body != 0u || row.arity != 1u)
			return;
		const PxReal gap = row.gap + delta.dot(row.normal) + row.dual.dot(row.normal) / row.rho;
		if (penalty == 0.f || gap < shiftedGap)
		{
			normal = row.normal;
			shiftedGap = gap;
			penalty = row.rho;
		}
	}

	__device__ __forceinline__ bool solve(const PxMat33& H, const PxVec3& g, PxVec3& dp) const
	{
		PxReal L[3][3];
		if (!Dy::avbdFactorNodal3(H, L) || !Dy::avbdSolveFactoredNodal3(L, g, dp))
			return false;
		const PxReal gap = shiftedGap + normal.dot(dp);
		if (penalty > 0.f && gap < 0.f)
		{
			// Rank-one update for H + rho*n*n'. Reuse the local factorization,
			// leaving the inversion guard and the single shared dual update intact.
			PxVec3 response;
			if (!Dy::avbdSolveFactoredNodal3(L, -normal, response))
				return false;
			dp -= response * (gap / (normal.dot(response) + 1.f / penalty));
		}
		return dp.isFinite();
	}
};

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
	OpenPointSupport support;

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
					const PxVec3 n = row.normal;
					PxVec3 rigidDisp(0.0f);
					if (row.body != 0u && livePoses)
					{
						const AvbdGpuLivePose lp = livePoses[row.body];
						rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
					}
					const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
					const softCoupling::ContactEval ev = softCoupling::evalContactForce(row, n, delta);
					support.include(row, delta, ev.sn);
					g += ev.force * w;
					H += softCoupling::contactHessian3(n, ev) * (w * w);
					if (hasVisc)
					{
						hasContact = true;
						const PxReal cn = row.gap + delta.dot(n);
						const PxReal fn = Dy::avbdUnilateralContactPotential(cn, row.rho, row.dual.dot(n), -PX_MAX_F32).gradient;
						E0Contact += Dy::avbdBoundedRowEnergyT<PxReal>(cn, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
						if (row.friction > 0.0f && fn < 0.0f)
						{
							const PxReal tMet = softCoupling::contactTangentMetric(row.rho, row.rhoT);
							const PxVec3 slip = delta - n * delta.dot(n);
							const PxVec3 tang = (row.dual - n * row.dual.dot(n)) + slip * tMet;
							const PxReal len = tang.magnitude();
							const PxReal cap = row.friction * (-fn);
							E0Contact += (len <= cap)
								? (0.5f * len * len / tMet)
								: (cap * (len - 0.5f * cap) / tMet);
						}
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

	// 3) Incident unified FEM-FEM bilateral attachments & unilateral contacts (volume-volume & cloth-volume).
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
				const PxReal sign = (side == 0u) ? 1.0f : -1.0f;
				const PxReal w = wts[k];
				const bool sameDomainJacobi = ((fRow.flags & (eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1)) ==
					(eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1));
				const PxReal mmScale = sameDomainJacobi ? 2.0f : 1.0f;
				if (fRow.flags & eAVBD_FEM_ATT_CONTACT)
				{
					const PxVec3 delta = (side == 0u)
						? ((pSelf - fRow.p0Start) - (pOther - fRow.p1Start))
						: ((pOther - fRow.p0Start) - (pSelf - fRow.p1Start));
					const softCoupling::ContactEval ev = softCoupling::evalFemContactForce(fRow, delta);
					const PxVec3 gw = ev.force * (sign * w);
					const PxMat33 kMat = softCoupling::contactHessian3(fRow.normal, ev) * (w * w);
					g += gw;
					H += kMat * mmScale;
					if (hasVisc)
					{
						qg += gw;
						qh += kMat;
					}
				}
				else
				{
					const PxVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
					const PxVec3 f = fRow.dual + err * fRow.rho;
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
			}
			ref = (side == 0u) ? fRow.next0[k] : fRow.next1[k];
		}
	}

	// 3b) O(1) aggregated particle-fluid contact load & added-mass Hessian on vertex v.
	if (pool.particleFemLoads)
	{
		const AvbdGpuParticleFemVertLoad ld = pool.particleFemLoads[v];
		const PxReal hTrace = ld.h00 + ld.h11 + ld.h22;
		if (hTrace > 0.0f || ld.gx != 0.0f || ld.gy != 0.0f || ld.gz != 0.0f)
		{
			const PxMat33 hLd(
				PxVec3(ld.h00, ld.h01, ld.h02),
				PxVec3(ld.h01, ld.h11, ld.h12),
				PxVec3(ld.h02, ld.h12, ld.h22));
			const PxVec3 dpRef = p - PxVec3(ld.refX, ld.refY, ld.refZ);
			const PxVec3 gw = PxVec3(ld.gx, ld.gy, ld.gz) + hLd * dpRef;
			g += gw;
			H += hLd;
			if (hasVisc)
			{
				qg += gw;
				qh += hLd;
			}
		}
	}

	// 4) Solve 3x3 SPD system: H * dp = -g.
	PxVec3 dp(0.0f);
	if (!support.solve(H, g, dp))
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
						const PxVec3 n = row.normal;
						PxVec3 rigidDisp(0.0f);
						if (row.body != 0u && livePoses)
						{
							const AvbdGpuLivePose lp = livePoses[row.body];
							rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
						}
						const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
						const PxReal cnCand = row.gap + delta.dot(n);
						PxVec3 pFem0(0.0f);
						for (PxU32 m = 0u; m < row.arity; ++m)
							pFem0 += pool.posCurr[row.nodes[m]] * row.weights[m];
						const PxReal cn0 = row.gap + ((pFem0 - row.femStartPoint) - rigidDisp).dot(n);
						const PxReal fnFrozen = Dy::avbdUnilateralContactPotential(cn0, row.rho, row.dual.dot(n), -PX_MAX_F32).gradient;
						EcContact += Dy::avbdBoundedRowEnergyT<PxReal>(cnCand, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
						if (row.friction > 0.0f && fnFrozen < 0.0f)
						{
							const PxReal tMet = softCoupling::contactTangentMetric(row.rho, row.rhoT);
							const PxVec3 slip = delta - n * delta.dot(n);
							const PxVec3 tang = (row.dual - n * row.dual.dot(n)) + slip * tMet;
							const PxReal len = tang.magnitude();
							const PxReal cap = row.friction * (-fnFrozen);
							EcContact += (len <= cap)
								? (0.5f * len * len / tMet)
								: (cap * (len - 0.5f * cap) / tMet);
						}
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

// 8-lane sub-warp collaborative 3x3 nodal solver: parallelizes incident tetrahedra
// (Stable Neo-Hookean + Kelvin-Voigt + affine-J bound + Bernstein path check) across
// 8 lockstep warp lanes per vertex so small/medium volume pools utilize all block warps.
__device__ __forceinline__ void solveVertex3x3SubWarp8(
	const AvbdGlobalVolumePool& pool,
	const IterativeSolveDataAvbd& iter,
	PxU32 v,
	PxReal dt,
	PxU32 lane,
	PxU32 subMask)
{
	const PxU32 actIdx = pool.vertexActor[v];
	if (pool.actorInvalid[actIdx] != 0u)
		return;
	const PxReal invM = pool.invMass[v];
	if (!(invM > 0.0f))
		return;

	const AvbdVolumeActorDesc& act = pool.actors[actIdx];
	const PxVec3 p = pool.posCurr[v];
	const bool hasVisc = (act.hasElasticDamp != 0u) && (pool.startMetrics != NULL) && (act.elasticityDamping > 0.0f);
	const PxReal visc = hasVisc ? (act.elasticityDamping / dt) : 0.0f;

	PxVec3 g(0.0f);
	PxMat33 H(PxZero);
	PxReal geomNegSum = 0.0f;
	PxVec3 cubic(0.0f);
	PxReal quartic = 0.0f;
	PxU32 localBad = 0u;

	const PxU32 tBegin = pool.vertexTetOffsets[v];
	const PxU32 tEnd = pool.vertexTetOffsets[v + 1u];
	for (PxU32 tIdx = tBegin + lane; tIdx < tEnd; tIdx += 8u)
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
			localBad = 1u;
			break;
		}
		g += s.gradient;
		H += s.metric;
		if (hasVisc)
		{
			if (work.geometric > 0.0f)
				H += PxMat33(PxIdentity) * work.geometric;
			else
				geomNegSum += work.geometric;
			cubic += work.cubic;
			quartic += work.quartic;
		}
	}

	auto reduceSum8 = [&](PxReal val) -> PxReal
	{
		val += __shfl_down_sync(subMask, val, 4, 8);
		val += __shfl_down_sync(subMask, val, 2, 8);
		val += __shfl_down_sync(subMask, val, 1, 8);
		return val;
	};
	auto reduceVec8 = [&](const PxVec3& a) -> PxVec3
	{
		return PxVec3(reduceSum8(a.x), reduceSum8(a.y), reduceSum8(a.z));
	};

	const PxU32 anyBad = __any_sync(subMask, localBad != 0u);
	if (anyBad)
	{
		if (lane == 0u)
			atomicOr(&pool.actorInvalid[actIdx], 2u);
		return;
	}

	g = reduceVec8(g);
	// H is symmetric 3x3: reduce 6 unique components only.
	PxReal h00 = reduceSum8(H.column0.x);
	PxReal h01 = reduceSum8(H.column0.y);
	PxReal h02 = reduceSum8(H.column0.z);
	PxReal h11 = reduceSum8(H.column1.y);
	PxReal h12 = reduceSum8(H.column1.z);
	PxReal h22 = reduceSum8(H.column2.z);

	PxVec3 qg(0.0f);
	PxMat33 qh(PxZero);
	if (hasVisc)
	{
		geomNegSum = reduceSum8(geomNegSum);
		cubic = reduceVec8(cubic);
		quartic = reduceSum8(quartic);
	}

	const AvbdGpuLivePose* PX_RESTRICT livePoses = iter.livePoses;
	const AvbdGpuCouplingRow* PX_RESTRICT cRows = iter.softCouplingRows;
	PxVec3 dp(0.0f);
	PxReal baseSlope = 0.0f;
	PxReal E0Contact = 0.0f;
	bool hasContact = false;
	PxU32 solveOk = 1u;

	if (lane == 0u)
	{
		OpenPointSupport support;
		const PxReal inertia = 1.0f / (dt * dt * invM);
		const PxVec3 gInert = (p - pool.posHat[v]) * inertia;
		g += gInert;
		H = PxMat33(
			PxVec3(h00 + inertia, h01, h02),
			PxVec3(h01, h11 + inertia, h12),
			PxVec3(h02, h12, h22 + inertia));
		if (hasVisc)
		{
			qg = g;
			qh = H + PxMat33(PxIdentity) * geomNegSum;
		}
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
						const PxVec3 n = row.normal;
						PxVec3 rigidDisp(0.0f);
						if (row.body != 0u && livePoses)
						{
							const AvbdGpuLivePose lp = livePoses[row.body];
							rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
						}
						const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
						const softCoupling::ContactEval ev = softCoupling::evalContactForce(row, n, delta);
						support.include(row, delta, ev.sn);
						g += ev.force * w;
						H += softCoupling::contactHessian3(n, ev) * (w * w);
						if (hasVisc)
						{
							hasContact = true;
							const PxReal cn = row.gap + delta.dot(n);
							const PxReal fn = Dy::avbdUnilateralContactPotential(cn, row.rho, row.dual.dot(n), -PX_MAX_F32).gradient;
							E0Contact += Dy::avbdBoundedRowEnergyT<PxReal>(cn, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
							if (row.friction > 0.0f && fn < 0.0f)
							{
								const PxReal tMet = softCoupling::contactTangentMetric(row.rho, row.rhoT);
								const PxVec3 slip = delta - n * delta.dot(n);
								const PxVec3 tang = (row.dual - n * row.dual.dot(n)) + slip * tMet;
								const PxReal len = tang.magnitude();
								const PxReal cap = row.friction * (-fn);
								E0Contact += (len <= cap)
									? (0.5f * len * len / tMet)
									: (cap * (len - 0.5f * cap) / tMet);
							}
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
					const PxReal sign = (side == 0u) ? 1.0f : -1.0f;
					const PxReal w = wts[k];
					const bool sameDomainJacobi = ((fRow.flags & (eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1)) ==
						(eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1));
					const PxReal mmScale = sameDomainJacobi ? 2.0f : 1.0f;
					if (fRow.flags & eAVBD_FEM_ATT_CONTACT)
					{
						const PxVec3 delta = (side == 0u)
							? ((pSelf - fRow.p0Start) - (pOther - fRow.p1Start))
							: ((pOther - fRow.p0Start) - (pSelf - fRow.p1Start));
						const softCoupling::ContactEval ev = softCoupling::evalFemContactForce(fRow, delta);
						const PxVec3 gw = ev.force * (sign * w);
						const PxMat33 kMat = softCoupling::contactHessian3(fRow.normal, ev) * (w * w);
						g += gw;
						H += kMat * mmScale;
						if (hasVisc)
						{
							qg += gw;
							qh += kMat;
						}
					}
					else
					{
						const PxVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
						const PxVec3 f = fRow.dual + err * fRow.rho;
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
				}
				ref = (side == 0u) ? fRow.next0[k] : fRow.next1[k];
			}
		}

		if (pool.particleFemLoads)
		{
			const AvbdGpuParticleFemVertLoad ld = pool.particleFemLoads[v];
			const PxReal hTrace = ld.h00 + ld.h11 + ld.h22;
			if (hTrace > 0.0f || ld.gx != 0.0f || ld.gy != 0.0f || ld.gz != 0.0f)
			{
				const PxMat33 hLd(
					PxVec3(ld.h00, ld.h01, ld.h02),
					PxVec3(ld.h01, ld.h11, ld.h12),
					PxVec3(ld.h02, ld.h12, ld.h22));
				const PxVec3 dpRef = p - PxVec3(ld.refX, ld.refY, ld.refZ);
				const PxVec3 gw = PxVec3(ld.gx, ld.gy, ld.gz) + hLd * dpRef;
				g += gw;
				H += hLd;
				if (hasVisc)
				{
					qg += gw;
					qh += hLd;
				}
			}
		}

		if (!support.solve(H, g, dp))
		{
			atomicOr(&pool.actorInvalid[actIdx], 4u);
			solveOk = 0u;
		}
		else if (hasVisc)
		{
			baseSlope = g.dot(dp);
			if (!(baseSlope < 0.0f))
				solveOk = 2u;
		}
		else if (dp.magnitudeSquared() < 1.0e-22f)
		{
			solveOk = 2u;
		}
	}

	solveOk = __shfl_sync(subMask, solveOk, 0, 8);
	if (solveOk != 1u)
		return;

	dp.x = __shfl_sync(subMask, dp.x, 0, 8);
	dp.y = __shfl_sync(subMask, dp.y, 0, 8);
	dp.z = __shfl_sync(subMask, dp.z, 0, 8);

	// Parallel affine-J inversion guard across all 8 lanes.
	PxReal alpha = 1.0f;
	const PxVec3 pFull = p + dp;
	for (PxU32 tIdx = tBegin + lane; tIdx < tEnd; tIdx += 8u)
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
	alpha = PxMin(alpha, __shfl_xor_sync(subMask, alpha, 4, 8));
	alpha = PxMin(alpha, __shfl_xor_sync(subMask, alpha, 2, 8));
	alpha = PxMin(alpha, __shfl_xor_sync(subMask, alpha, 1, 8));
	if (!(alpha > 0.0f))
		return;

	auto pathValidParallel = [&](const PxVec3& pCand) -> bool
	{
		PxU32 bad = pCand.isFinite() ? 0u : 1u;
		if (!bad)
		{
			for (PxU32 tIdx = tBegin + lane; tIdx < tEnd; tIdx += 8u)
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
				{
					bad = 1u;
					break;
				}
			}
		}
		return !__any_sync(subMask, bad != 0u);
	};

	if (hasVisc)
	{
		// Exact negative geometric curvature adjustment for qh on lane 0:
		// H had max(0, work.geometric), whereas qh needs signed work.geometric.
		// Since work.geometric < 0 only decreases dE, using qh with H is a safe conservative upper bound
		// when energy decreases; compute exact dE using qg, qh, cubic, quartic on lane 0.
		for (PxU32 ls = 0u; ls < 8u; ++ls)
		{
			const PxVec3 dx = dp * alpha;
			const PxVec3 pCand = p + dx;
			PxU32 energyOk = 0u;
			if (lane == 0u)
			{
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
							const PxVec3 n = row.normal;
							PxVec3 rigidDisp(0.0f);
							if (row.body != 0u && livePoses)
							{
								const AvbdGpuLivePose lp = livePoses[row.body];
								rigidDisp = (lp.p + lp.q.rotate(row.localAnchor)) - row.startAnchor;
							}
							const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
							const PxReal cnCand = row.gap + delta.dot(n);
							PxVec3 pFem0(0.0f);
							for (PxU32 m = 0u; m < row.arity; ++m)
								pFem0 += pool.posCurr[row.nodes[m]] * row.weights[m];
							const PxReal cn0 = row.gap + ((pFem0 - row.femStartPoint) - rigidDisp).dot(n);
							const PxReal fnFrozen = Dy::avbdUnilateralContactPotential(cn0, row.rho, row.dual.dot(n), -PX_MAX_F32).gradient;
							EcContact += Dy::avbdBoundedRowEnergyT<PxReal>(cnCand, row.rho, row.dual.dot(n), -PX_MAX_F32, 0.0f);
							if (row.friction > 0.0f && fnFrozen < 0.0f)
							{
								const PxReal tMet = softCoupling::contactTangentMetric(row.rho, row.rhoT);
								const PxVec3 slip = delta - n * delta.dot(n);
								const PxVec3 tang = (row.dual - n * row.dual.dot(n)) + slip * tMet;
								const PxReal len = tang.magnitude();
								const PxReal cap = row.friction * (-fnFrozen);
								EcContact += (len <= cap)
									? (0.5f * len * len / tMet)
									: (cap * (len - 0.5f * cap) / tMet);
							}
						}
						ref = row.next[k];
					}
					dE += (EcContact - E0Contact);
				}
				const PxReal slope = baseSlope * alpha;
				if (PxIsFinite(dE) && dE <= 1.0e-4f * slope)
					energyOk = 1u;
			}
			if (__shfl_sync(subMask, energyOk, 0, 8) && pathValidParallel(pCand))
			{
				if (lane == 0u)
					pool.posCurr[v] = pCand;
				return;
			}
			alpha *= 0.5f;
		}
		return;
	}

	for (PxU32 ls = 0u; ls < 6u; ++ls)
	{
		const PxVec3 pNext = p + dp * alpha;
		if (pathValidParallel(pNext))
		{
			if (lane == 0u)
				pool.posCurr[v] = pNext;
			return;
		}
		alpha *= 0.5f;
	}
}

} // namespace volumeNodal
} // namespace physx

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeBeginVertsLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	const PxgSoftBody* PX_RESTRICT softBodies,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
	const PxReal dt = sharedDesc->dt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 a = tid; a < pool.nbActiveActors; a += stride)
	{
		pool.actorInvalid[a] = 0u;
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
			PxVec3 vPred = v0 + act.gravity * dt;
			if (p.w > 0.0f && act.maxLinearVelocity > 0.0f && act.maxLinearVelocity < PX_MAX_REAL)
			{
				const PxReal vSq = vPred.magnitudeSquared();
				const PxReal limSq = act.maxLinearVelocity * act.maxLinearVelocity;
				if (vSq > limSq && vSq > 1.0e-12f)
					vPred *= act.maxLinearVelocity * PxRecipSqrt(vSq);
			}
			const PxReal damp = 1.0f - PxMin(1.0f, PxMax(0.0f, act.linearDamping) * dt);
			const PxVec3 hat = (p.w > 0.0f) ? (start + vPred * (damp * dt)) : start;
			pool.posStart[v] = start;
			pool.posCurr[v] = start;
			pool.posHat[v] = hat;
			pool.invMass[v] = p.w;
		}
		if (pool.vertStiff)
		{
			PxReal kEl = 0.0f;
			const PxReal viscMult = (act.hasElasticDamp != 0u && act.elasticityDamping > 0.0f && dt > 0.0f)
				? (1.0f + act.elasticityDamping / dt) : 1.0f;
			const PxReal mod = (2.0f * act.mu + act.lambda) * viscMult;
			const PxU32 tBegin = pool.vertexTetOffsets[v];
			const PxU32 tEnd = pool.vertexTetOffsets[v + 1u];
			for (PxU32 tIdx = tBegin; tIdx < tEnd; ++tIdx)
			{
				const PxU32 ref = pool.vertexTetRefs[tIdx];
				const Dy::AvbdNodalVolumeElement& e = pool.elements[ref >> 2];
				kEl += e.volume * mod * e.cornerShape(ref & 3u).magnitudeSquared();
			}
			pool.vertStiff[v] = kEl;
		}
		pool.coupleHeads[v] = PX_MAX_U32;
		pool.femAttachHeads[v] = PX_MAX_U32;
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeBeginTetsLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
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
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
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
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	const PxgSoftBody* PX_RESTRICT softBodies,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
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
	const PxReal invDt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
	const PxReal invDt2 = invDt * invDt;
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

		// Canonicalize node order ascending so duplicate contacts across incident tets
		// always share nodes[0] and live in the same coupleHeads[nodes[0]] bucket.
		for (PxU32 a = 1u; a < arity; ++a)
		{
			const PxU32 keyN = nodes[a];
			const PxReal keyW = wts[a];
			PxU32 b = a;
			while (b > 0u && nodes[b - 1u] > keyN)
			{
				nodes[b] = nodes[b - 1u];
				wts[b] = wts[b - 1u];
				--b;
			}
			nodes[b] = keyN;
			wts[b] = keyW;
		}

		PxVec3 femStart(0.0f);
		PxVec3 femVel(0.0f);
		PxReal femMob = 0.0f;
		PxReal femComp = 0.0f;
		for (PxU32 k = 0u; k < arity; ++k)
		{
			const PxU32 vk = nodes[k];
			const PxReal wk = wts[k];
			const PxReal im = pool.invMass[vk];
			femStart += pool.posStart[vk] * wk;
			femVel += (pool.posHat[vk] - pool.posStart[vk]) * (wk * invDt);
			femMob += wk * wk * im;
			const PxReal kEl = pool.vertStiff ? pool.vertStiff[vk] : 0.0f;
			const PxReal denom = invDt2 + im * kEl;
			if (im > 0.0f && denom > 1.0e-12f)
				femComp += wk * wk * (im / denom);
		}

		PxVec3 localN = worldN;
		PxVec3 localAnchor = worldP;
		PxVec3 startAnchor = worldP;
		PxReal rigidMob = 0.0f;
		PxVec3 rbVel(0.0f);
		PxReal bodyCap = PX_MAX_F32;
		if (rb != 0u)
		{
			const AvbdGpuBodyCold& bcBody = iter.bodiesCold[rb];
			isDyn = (bcBody.isDynamic != 0u);
			localAnchor = bcBody.startPose.transformInv(worldP);
			localN = bcBody.startPose.q.rotateInv(worldN);
			const PxVec3 rW = worldP - bcBody.startPose.p;
			rbVel = bcBody.velocity + bcBody.angularVelocity.cross(rW);
			if (isDyn)
			{
				const PxVec3 rn = bcBody.startPose.q.rotateInv(rW.cross(worldN));
				rigidMob = bcBody.invMass +
					rn.x * rn.x * bcBody.invInertia.x +
					rn.y * rn.y * bcBody.invInertia.y +
					rn.z * rn.z * bcBody.invInertia.z;
				if (rb < iter.numRigidBodies && bcBody.maxPenBias < 0.0f && PxIsFinite(bcBody.maxPenBias))
					bodyCap = -bcBody.maxPenBias;
			}
		}

		// Limit pre-existing overlap against the world as well as dynamic bodies.
		// Motion explained by this step's closing velocity is a genuine impact.
		const PxReal vClose = PxMax(0.0f, (rbVel - femVel).dot(worldN));
		const PxReal safeDepenVel = PxMin(bodyCap, 1.5f);
		const PxReal maxNegGap = -safeDepenVel * dt;
		const bool isBuried = (isDyn || node.isStaticBody()) && (dt > 0.0f) &&
			(gap < -PxMax(0.015f, vClose * dt + 0.010f));
		if (isBuried && isDyn)
		{
			// Depenetrate buried dynamic bodies cleanly through COM without spurious
			// internal-tet lever torques or buried friction snags.
			const AvbdGpuBodyCold& bcBody = iter.bodiesCold[rb];
			localAnchor = PxVec3(0.0f);
			startAnchor = bcBody.startPose.p;
			rigidMob = bcBody.invMass;
		}

		const PxReal wTot = femMob + rigidMob;
		if (!(wTot > 1.0e-12f))
			continue;

		const PxReal totalComp = femComp + rigidMob * dt * dt;
		const PxReal kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);
		const PxReal rhoInertial = Dy::AVBD_CONTACT_CONDITIONING * invDt2 / wTot;
		const PxReal rhoFloor = (isDyn ? 4.0f : 8.0f) * kEff;

		PxReal gapEff = gap;
		PxReal fricEff = friction;
		PxReal rhoInit = PxMax(rhoFloor, rhoInertial);
		if (isBuried)
		{
			gapEff = PxMax(gap, maxNegGap);
			if (isDyn)
			{
				fricEff = 0.0f;
				const PxReal rbCapRho = (rigidMob > 1.0e-12f) ? (4.0f * invDt2 / rigidMob) : Dy::AVBD_CONTACT_PENALTY_MAX;
				rhoInit = PxMin(PxMax(2.0f * kEff, rhoInertial), rbCapRho);
			}
		}

		const PxU32 rIdx = atomicAdd(&iter.softCouplingCounters->numRows, 1u);
		if (rIdx >= iter.softCouplingCapacity)
		{
			atomicOr(&iter.softCouplingCounters->overflow, 1u);
			if (iter.overflowReport)
				atomicOr(const_cast<PxU32*>(iter.overflowReport), 2u);
			continue;
		}

		bool isClosing = true;
		if (isDyn)
		{
			const AvbdGpuLivePose lp = iter.livePoses[rb];
			const PxVec3 rigidDisp = (lp.p + lp.q.rotate(localAnchor)) - startAnchor;
			isClosing = (gapEff + (femVel * dt - rigidDisp).dot(worldN)) <= 0.0f;
		}

		AvbdGpuCouplingRow cRow = {};
		cRow.normal = worldN;
		cRow.gap = gapEff;
		cRow.localNormal = localN;
		cRow.friction = fricEff;
		cRow.localAnchor = localAnchor;
		cRow.rho = PxMin(rhoInit, Dy::AVBD_CONTACT_PENALTY_MAX);
		cRow.startAnchor = startAnchor;
		cRow.body = rb;
		cRow.dual = PxVec3(0.0f);
		cRow.flags = eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT | eAVBD_COUPLE_IS_VOLUME |
			(isDyn ? eAVBD_COUPLE_DYNAMIC_RB : 0u) | (isBuried ? eAVBD_COUPLE_BURIED : 0u) |
			(isClosing ? eAVBD_COUPLE_CLOSING : 0u);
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
		cRow.rhoT = PxMin(invDt2 / wTot, Dy::AVBD_CONTACT_PENALTY_MAX);

		iter.softCouplingRows[rIdx] = cRow;
		for (PxU32 k = 0u; k < arity; ++k)
			iter.softCouplingRows[rIdx].next[k] = atomicExch(pool.coupleHeads + nodes[k], (rIdx << 2) | k);
		if (isDyn)
			atomicAdd(&iter.softCouplingCounts[rb], 1u);
	}
}

// Race-free deterministic deduplication of per-tet softbody contact witnesses.
// Because nodes[0..arity-1] are sorted ascending, duplicate contacts across adjacent
// tetrahedra always share pool.coupleHeads[nodes[0]]. Only eAVBD_COUPLE_ACTIVE is
// cleared on losing duplicates while readers check static type bits (CONTACT|IS_VOLUME),
// guaranteeing exactly one deterministic winner (tightest gap, lowest srcRowIdx) survives.
extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuVolumeDedupContactsLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.softCouplingRows || !iter.softCouplingCounters)
		return;
	const PxU32 numRows = PxMin(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 volContactBits = eAVBD_COUPLE_CONTACT | eAVBD_COUPLE_IS_VOLUME;

	for (PxU32 rIdx = tid; rIdx < numRows; rIdx += stride)
	{
		const AvbdGpuCouplingRow row = iter.softCouplingRows[rIdx];
		if ((row.flags & (eAVBD_COUPLE_ACTIVE | volContactBits)) != (eAVBD_COUPLE_ACTIVE | volContactBits))
			continue;
		if (row.arity == 0u || row.nodes[0] >= pool.totalVerts)
			continue;

		bool beaten = false;
		for (PxU32 ref = pool.coupleHeads[row.nodes[0]]; ref != PX_MAX_U32;)
		{
			const PxU32 otherIdx = ref >> 2;
			const PxU32 k = ref & 3u;
			const AvbdGpuCouplingRow& other = iter.softCouplingRows[otherIdx];
			if (otherIdx != rIdx &&
				(other.flags & volContactBits) == volContactBits &&
				other.actorSlot == row.actorSlot &&
				other.body == row.body &&
				other.arity == row.arity &&
				other.normal.dot(row.normal) > 0.995f &&
				PxAbs(other.friction - row.friction) <= 1.0e-3f)
			{
				bool sameNodes = true;
				for (PxU32 m = 0u; m < row.arity; ++m)
				{
					if (other.nodes[m] != row.nodes[m])
					{
						sameNodes = false;
						break;
					}
				}
				if (sameNodes && (row.arity == 1u ||
					(other.femStartPoint - row.femStartPoint).magnitudeSquared() <= 1.0e-5f))
				{
					if ((other.gap < row.gap - 1.0e-6f) ||
						(PxAbs(other.gap - row.gap) <= 1.0e-6f && other.srcRowIdx < row.srcRowIdx))
					{
						beaten = true;
						break;
					}
				}
			}
			ref = other.next[k];
		}

		if (beaten)
		{
			atomicAnd(&iter.softCouplingRows[rIdx].flags, ~eAVBD_COUPLE_ACTIVE);
			if ((row.flags & eAVBD_COUPLE_DYNAMIC_RB) && row.body != 0u && row.body < iter.totalBodies)
				atomicSub(&iter.softCouplingCounts[row.body], 1u);
		}
	}
}

namespace physx
{
namespace volumeNodal
{

template<int N>
__device__ __forceinline__ bool solveLdltN(
	double H[N][N], const double rhsIn[N], PxU32 lockMaskUpper6, double xOut[N])
{
	double rhs[N];
	for (int i = 0; i < N; ++i)
		rhs[i] = rhsIn[i];

	if (N == 12 && lockMaskUpper6 != 0u)
	{
		for (int d = 0; d < 6; ++d)
		{
			if (lockMaskUpper6 & (1u << d))
			{
				const int idx = 6 + d;
				for (int j = 0; j < idx; ++j)
					H[j][idx] = 0.0;
				for (int j = idx + 1; j < N; ++j)
					H[idx][j] = 0.0;
				H[idx][idx] = 1.0;
				rhs[idx] = 0.0;
			}
		}
	}

	double L[N][N];
	double D[N];
	double invD[N];
	double t[N];
	for (int i = 0; i < N; ++i)
	{
		double diag = H[i][i] + 1.0e-9;
		for (int k = 0; k < i; ++k)
		{
			t[k] = L[i][k] * D[k];
			diag -= L[i][k] * t[k];
		}
		if (diag <= 1.0e-12)
			diag = 1.0e-12;
		D[i] = diag;
		const double invDi = 1.0 / diag;
		invD[i] = invDi;
		for (int j = i + 1; j < N; ++j)
		{
			double sum = H[i][j];
			for (int k = 0; k < i; ++k)
				sum -= t[k] * L[j][k];
			L[j][i] = sum * invDi;
		}
	}

	double y[N];
	for (int i = 0; i < N; ++i)
	{
		double sum = rhs[i];
		for (int k = 0; k < i; ++k)
			sum -= L[i][k] * y[k];
		y[i] = sum;
	}
	for (int i = N - 1; i >= 0; --i)
	{
		double sum = y[i] * invD[i];
		for (int k = i + 1; k < N; ++k)
			sum -= L[k][i] * xOut[k];
		if (!isfinite(sum))
			return false;
		xOut[i] = sum;
	}
	return true;
}

__device__ __forceinline__ PxQuat macroExpQuat(const PxVec3& dth)
{
	const PxReal ang2 = dth.magnitudeSquared();
	if (!(ang2 > 1.0e-18f))
		return PxQuat(PxIdentity);
	const PxReal ang = sqrtf(ang2);
	PxReal s, c;
	__sincosf(0.5f * ang, &s, &c);
	const PxReal sc = s / ang;
	PxQuat q(dth.x * sc, dth.y * sc, dth.z * sc, c);
	q.normalize();
	return q;
}

template<int N>
__device__ __forceinline__ void accumMacroAxis(
	double H[N][N], const PxVec3& u, const PxVec3& rS, const PxVec3& rR, PxReal k, bool coupled)
{
	if (!(k > 0.0f))
		return;
	const PxVec3 wS = rS.cross(u);
	double j[12];
	j[0] = double(u.x); j[1] = double(u.y); j[2] = double(u.z);
	j[3] = double(wS.x); j[4] = double(wS.y); j[5] = double(wS.z);
	if (N == 12 && coupled)
	{
		const PxVec3 wR = rR.cross(u);
		j[6] = -double(u.x); j[7] = -double(u.y); j[8] = -double(u.z);
		j[9] = -double(wR.x); j[10] = -double(wR.y); j[11] = -double(wR.z);
		for (int a = 0; a < 12; ++a)
		{
			const double kJa = double(k) * j[a];
			for (int c = a; c < 12; ++c)
				H[a][c] += kJa * j[c];
		}
	}
	else
	{
		for (int a = 0; a < 6; ++a)
		{
			const double kJa = double(k) * j[a];
			for (int c = a; c < 6; ++c)
				H[a][c] += kJa * j[c];
		}
	}
}

template<int N>
__device__ __forceinline__ void accumCouplingRowMacro(
	const AvbdGlobalVolumePool& pool,
	const IterativeSolveDataAvbd& iter,
	const AvbdGpuCouplingRow& row,
	const PxVec3& com,
	PxU32 targetRb,
	const PxTransform& poseTarget,
	double H[N][N],
	double rhs[N])
{
	if (!(row.flags & eAVBD_COUPLE_ACTIVE) || !(row.rho > 0.0f))
		return;
	PxVec3 pFem(0.0f);
	for (PxU32 m = 0u; m < row.arity; ++m)
		pFem += pool.posCurr[row.nodes[m]] * row.weights[m];
	const PxVec3 rS = pFem - com;
	const bool isTarget = (N == 12 && targetRb != 0u && row.body == targetRb);
	PxVec3 rR(0.0f);
	if (row.flags & eAVBD_COUPLE_CONTACT)
	{
		const PxVec3 n = row.normal;
		PxVec3 rigidDisp(0.0f);
		if (row.body != 0u && iter.livePoses)
		{
			PxVec3 rbP;
			PxQuat rbQ;
			if (isTarget)
			{
				rbP = poseTarget.p;
				rbQ = poseTarget.q;
			}
			else
			{
				const AvbdGpuLivePose lp = iter.livePoses[row.body];
				rbP = lp.p;
				rbQ = lp.q;
			}
			rR = rbQ.rotate(row.localAnchor);
			rigidDisp = (rbP + rR) - row.startAnchor;
		}
		const PxVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
		const softCoupling::ContactEval ev = softCoupling::evalContactForce(row, n, delta);
		const PxVec3 tauS = rS.cross(ev.force);
		rhs[0] -= double(ev.force.x); rhs[1] -= double(ev.force.y); rhs[2] -= double(ev.force.z);
		rhs[3] -= double(tauS.x); rhs[4] -= double(tauS.y); rhs[5] -= double(tauS.z);
		if (isTarget)
		{
			const PxVec3 tauR = rR.cross(ev.force);
			rhs[6] += double(ev.force.x); rhs[7] += double(ev.force.y); rhs[8] += double(ev.force.z);
			rhs[9] += double(tauR.x); rhs[10] += double(tauR.y); rhs[11] += double(tauR.z);
		}
		accumMacroAxis<N>(H, n, rS, rR, ev.sn, isTarget);
		if (ev.st0 > 0.0f)
			accumMacroAxis<N>(H, ev.tAxis0, rS, rR, ev.st0, isTarget);
		if (ev.st1 > 0.0f)
			accumMacroAxis<N>(H, ev.tAxis1, rS, rR, ev.st1, isTarget);
	}
	else
	{
		PxVec3 pRb = row.localAnchor;
		if (row.body != 0u && iter.livePoses)
		{
			PxVec3 rbP;
			PxQuat rbQ;
			if (isTarget)
			{
				rbP = poseTarget.p;
				rbQ = poseTarget.q;
			}
			else
			{
				const AvbdGpuLivePose lp = iter.livePoses[row.body];
				rbP = lp.p;
				rbQ = lp.q;
			}
			rR = rbQ.rotate(row.localAnchor);
			pRb = rbP + rR;
		}
		const PxVec3 err = pFem - pRb;
		const PxVec3 f = row.dual + err * row.rho;
		const PxVec3 tauS = rS.cross(f);
		rhs[0] -= double(f.x); rhs[1] -= double(f.y); rhs[2] -= double(f.z);
		rhs[3] -= double(tauS.x); rhs[4] -= double(tauS.y); rhs[5] -= double(tauS.z);
		if (isTarget)
		{
			const PxVec3 tauR = rR.cross(f);
			rhs[6] += double(f.x); rhs[7] += double(f.y); rhs[8] += double(f.z);
			rhs[9] += double(tauR.x); rhs[10] += double(tauR.y); rhs[11] += double(tauR.z);
		}
		accumMacroAxis<N>(H, PxVec3(1.0f, 0.0f, 0.0f), rS, rR, row.rho, isTarget);
		accumMacroAxis<N>(H, PxVec3(0.0f, 1.0f, 0.0f), rS, rR, row.rho, isTarget);
		accumMacroAxis<N>(H, PxVec3(0.0f, 0.0f, 1.0f), rS, rR, row.rho, isTarget);
	}
}

template<int N>
__device__ __forceinline__ void accumFemAttachRowMacro(
	const AvbdGlobalVolumePool& pool,
	const AvbdGpuFemAttachRow& fRow,
	PxU32 actorSlot,
	const PxVec3& com,
	double H[N][N],
	double rhs[N],
	PxU32 coupledOtherSlot = PX_MAX_U32,
	const PxVec3& otherCom = PxVec3(0.0f))
{
	if (!(fRow.flags & eAVBD_FEM_ATT_ACTIVE) || !(fRow.rho > 0.0f))
		return;
	const bool isSide0 = ((fRow.flags & eAVBD_FEM_ATT_VOL0) != 0u) && (fRow.actor0 == actorSlot);
	const bool isSide1 = ((fRow.flags & eAVBD_FEM_ATT_VOL1) != 0u) && (fRow.actor1 == actorSlot);
	if (isSide0 == isSide1)
		return;
	const PxU32 arity = isSide0 ? fRow.arity0 : fRow.arity1;
	const PxU32* nds = isSide0 ? fRow.nodes0 : fRow.nodes1;
	const PxReal* wts = isSide0 ? fRow.weights0 : fRow.weights1;
	PxVec3 pSelf(0.0f);
	for (PxU32 m = 0u; m < arity; ++m)
		pSelf += pool.posCurr[nds[m]] * wts[m];
	const bool otherIsVol = isSide0 ? ((fRow.flags & eAVBD_FEM_ATT_VOL1) != 0u) : ((fRow.flags & eAVBD_FEM_ATT_VOL0) != 0u);
	const PxU32 otherSlot = isSide0 ? fRow.actor1 : fRow.actor0;
	PxVec3 pOther(0.0f);
	if (otherIsVol)
	{
		const PxU32 oArity = isSide0 ? fRow.arity1 : fRow.arity0;
		const PxU32* oNds = isSide0 ? fRow.nodes1 : fRow.nodes0;
		const PxReal* oWts = isSide0 ? fRow.weights1 : fRow.weights0;
		for (PxU32 m = 0u; m < oArity; ++m)
			pOther += pool.posCurr[oNds[m]] * oWts[m];
	}
	else
	{
		pOther = isSide0 ? fRow.p1 : fRow.p0;
	}
	const bool isCoupledOther = (N == 12) && otherIsVol && (coupledOtherSlot != PX_MAX_U32) && (otherSlot == coupledOtherSlot);
	const PxVec3 rS = pSelf - com;
	const PxVec3 rO = isCoupledOther ? (pOther - otherCom) : PxVec3(0.0f);
	if (fRow.flags & eAVBD_FEM_ATT_CONTACT)
	{
		const PxVec3 delta = isSide0
			? ((pSelf - fRow.p0Start) - (pOther - fRow.p1Start))
			: ((pOther - fRow.p0Start) - (pSelf - fRow.p1Start));
		const softCoupling::ContactEval ev = softCoupling::evalFemContactForce(fRow, delta);
		const PxVec3 fAct = ev.force * (isSide0 ? 1.0f : -1.0f);
		const PxVec3 tauS = rS.cross(fAct);
		rhs[0] -= double(fAct.x); rhs[1] -= double(fAct.y); rhs[2] -= double(fAct.z);
		rhs[3] -= double(tauS.x); rhs[4] -= double(tauS.y); rhs[5] -= double(tauS.z);
		if (isCoupledOther)
		{
			const PxVec3 tauO = rO.cross(fAct);
			rhs[6] += double(fAct.x); rhs[7] += double(fAct.y); rhs[8] += double(fAct.z);
			rhs[9] += double(tauO.x); rhs[10] += double(tauO.y); rhs[11] += double(tauO.z);
		}
		if (ev.sn > 0.0f)
			accumMacroAxis<N>(H, fRow.normal, rS, rO, ev.sn, isCoupledOther);
		if (ev.st0 > 0.0f)
			accumMacroAxis<N>(H, ev.tAxis0, rS, rO, ev.st0, isCoupledOther);
		if (ev.st1 > 0.0f)
			accumMacroAxis<N>(H, ev.tAxis1, rS, rO, ev.st1, isCoupledOther);
		return;
	}
	const PxVec3 err = isSide0 ? (pSelf - pOther) : (pOther - pSelf);
	const PxVec3 f = (fRow.dual + err * fRow.rho) * (isSide0 ? 1.0f : -1.0f);
	const PxVec3 tauS = rS.cross(f);
	rhs[0] -= double(f.x); rhs[1] -= double(f.y); rhs[2] -= double(f.z);
	rhs[3] -= double(tauS.x); rhs[4] -= double(tauS.y); rhs[5] -= double(tauS.z);
	if (isCoupledOther)
	{
		const PxVec3 tauO = rO.cross(f);
		rhs[6] += double(f.x); rhs[7] += double(f.y); rhs[8] += double(f.z);
		rhs[9] += double(tauO.x); rhs[10] += double(tauO.y); rhs[11] += double(tauO.z);
	}
	accumMacroAxis<N>(H, PxVec3(1.0f, 0.0f, 0.0f), rS, rO, fRow.rho, isCoupledOther);
	accumMacroAxis<N>(H, PxVec3(0.0f, 1.0f, 0.0f), rS, rO, fRow.rho, isCoupledOther);
	accumMacroAxis<N>(H, PxVec3(0.0f, 0.0f, 1.0f), rS, rO, fRow.rho, isCoupledOther);
}

} // namespace volumeNodal
} // namespace physx

// Variational 6-DOF softbody rigid-mode coarse step + coupled 12-DOF rigid-soft
// action-reaction macro-balance. Internal Neo-Hookean + Kelvin-Voigt energies are
// strictly rigid-motion invariant (dW = 0, det(F') = det(F)), so minimizing the exact
// incremental potential over the 6-DOF rigid subspace eliminates finite-GS lateral
// momentum drift on static planes and breaks common-mode locking on rigid-soft impacts.
extern "C" __global__ __launch_bounds__(128, 2) void avbdGpuVolumeMacroBalanceLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxU32* PX_RESTRICT bodyJointOffsets)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
	if (pool.nbActiveActors == 0u)
		return;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxReal dt = sharedDesc->dt;
	if (!(dt > 0.0f))
		return;
	const double invDt2 = 1.0 / (double(dt) * double(dt));
	const PxU32 tid = threadIdx.x;

	struct RedA { double m, cx, cy, cz, hx, hy, hz; PxU32 pinned; };
	struct RedB { double i00, i01, i02, i11, i12, i22, gx, gy, gz; };
	union RedUnion { RedA a[128]; RedB b[128]; };
	__shared__ RedUnion shRed;
	__shared__ PxU32 shRows[512];
	__shared__ PxU32 shFemRows[128];
	__shared__ PxU32 shOtherRows[256];
	__shared__ PxU32 shOtherFemRows[128];
	__shared__ PxU32 shRowCount, shFemCount, shOtherRowCount, shOtherFemCount;
	__shared__ PxU32 shDynRbs[4], shNbDynRbs, shOtherVols[4], shNbOtherVols, shHasLowerVol, shSolvedVvPair, shPathBad;
	__shared__ double shMass, shCom[3], shComHat[3], shIS[6], shGAng[3];
	__shared__ double shMassB, shComB[3], shComHatB[3], shISB[6], shGAngB[3];
	__shared__ PxReal shStep[12];
	__shared__ PxReal shAlpha;

	const PxU32 numCoupleRows = (iter.softCouplingRows && iter.softCouplingCounters)
		? PxMin(iter.softCouplingCounters->numRows, iter.softCouplingCapacity) : 0u;
	const PxU32 numFemRows = (iter.softFemAttachRows && iter.softCouplingCounters)
		? PxMin(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity) : 0u;

	for (PxU32 actIdx = 0u; actIdx < pool.nbActiveActors; ++actIdx)
	{
		if (pool.actorInvalid[actIdx] != 0u)
			continue;
		const AvbdVolumeActorDesc& act = pool.actors[actIdx];
		if (act.vertexCount < 4u)
			continue;

		// 1) Collect active coupling rows & FEM-FEM rows belonging to actIdx.
		if (tid == 0u)
		{
			shRowCount = 0u;
			shFemCount = 0u;
			shNbDynRbs = 0u;
			shNbOtherVols = 0u;
			shHasLowerVol = 0u;
			shSolvedVvPair = 0u;
		}
		__syncthreads();

		for (PxU32 i = tid; i < numCoupleRows; i += 128u)
		{
			const AvbdGpuCouplingRow& row = iter.softCouplingRows[i];
			if ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME)) ==
				(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME) &&
				row.actorSlot == act.slot && row.rho > 0.0f)
			{
				const PxU32 pos = atomicAdd(&shRowCount, 1u);
				if (pos < 512u)
					shRows[pos] = i;
			}
		}
		for (PxU32 i = tid; i < numFemRows; i += 128u)
		{
			const AvbdGpuFemAttachRow& fRow = iter.softFemAttachRows[i];
			if ((fRow.flags & eAVBD_FEM_ATT_ACTIVE) && fRow.rho > 0.0f)
			{
				const bool s0 = ((fRow.flags & eAVBD_FEM_ATT_VOL0) != 0u) && (fRow.actor0 == act.slot);
				const bool s1 = ((fRow.flags & eAVBD_FEM_ATT_VOL1) != 0u) && (fRow.actor1 == act.slot);
				if (s0 != s1)
				{
					const PxU32 pos = atomicAdd(&shFemCount, 1u);
					if (pos < 128u)
						shFemRows[pos] = i;
				}
			}
		}
		__syncthreads();

		if (shRowCount == 0u && shFemCount == 0u)
			continue;

		// Discover unique eligible dynamic non-articulation joint-free rigid bodies touching actIdx.
		if (tid == 0u)
		{
			const PxU32 scanLim = (shRowCount <= 512u) ? shRowCount : numCoupleRows;
			const bool useList = (shRowCount <= 512u);
			for (PxU32 idx = 0u; idx < scanLim && shNbDynRbs < 4u; ++idx)
			{
				const PxU32 rIdx = useList ? shRows[idx] : idx;
				const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
				if (!useList)
				{
					if ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME)) !=
						(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME) ||
						row.actorSlot != act.slot || !(row.rho > 0.0f))
						continue;
				}
				if (!(row.flags & eAVBD_COUPLE_DYNAMIC_RB))
					continue;
				const PxU32 rb = row.body;
				if (rb == 0u || rb >= iter.numRigidBodies || !iter.livePoses || !iter.bodiesPrimal)
					continue;
				if (!iter.livePoses[rb].isDynamic || !(iter.bodiesPrimal[rb].massInvH2 > 0.0f))
					continue;
				if (bodyJointOffsets != NULL && bodyJointOffsets[rb + 1u] != bodyJointOffsets[rb])
					continue;
				bool dup = false;
				for (PxU32 d = 0u; d < shNbDynRbs; ++d)
				{
					if (shDynRbs[d] == rb) { dup = true; break; }
				}
				if (!dup)
					shDynRbs[shNbDynRbs++] = rb;
			}
			// Discover unique other volume actors touching actIdx via FEM-FEM rows.
			const PxU32 femScanLim = (shFemCount <= 128u) ? shFemCount : numFemRows;
			const bool useFemListScan = (shFemCount <= 128u);
			for (PxU32 idx = 0u; idx < femScanLim; ++idx)
			{
				const PxU32 fIdx = useFemListScan ? shFemRows[idx] : idx;
				const AvbdGpuFemAttachRow& fRow = iter.softFemAttachRows[fIdx];
				if (!(fRow.flags & eAVBD_FEM_ATT_ACTIVE) || !(fRow.rho > 0.0f))
					continue;
				if ((fRow.flags & (eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1)) !=
					(eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1))
					continue;
				PxU32 oSlot = PX_MAX_U32;
				if (fRow.actor0 == act.slot && fRow.actor1 != act.slot)
					oSlot = fRow.actor1;
				else if (fRow.actor1 == act.slot && fRow.actor0 != act.slot)
					oSlot = fRow.actor0;
				if (oSlot == PX_MAX_U32 || !pool.slotToActive || oSlot >= pool.numSoftBodySlots)
					continue;
				const PxU32 oAct = pool.slotToActive[oSlot];
				if (oAct >= pool.nbActiveActors || oAct == actIdx || pool.actorInvalid[oAct] != 0u)
					continue;
				if (oAct < actIdx)
				{
					shHasLowerVol = 1u;
					continue;
				}
				if (shNbOtherVols < 4u)
				{
					bool dup = false;
					for (PxU32 d = 0u; d < shNbOtherVols; ++d)
						if (shOtherVols[d] == oAct) { dup = true; break; }
					if (!dup)
						shOtherVols[shNbOtherVols++] = oAct;
				}
			}
		}
		__syncthreads();

		// 1b) Coupled 12-DOF Volume-Volume macro-balance for exact action-reaction momentum conservation.
		for (PxU32 vp = 0u; vp < shNbOtherVols; ++vp)
		{
			const PxU32 oActIdx = shOtherVols[vp];
			const AvbdVolumeActorDesc& oAct = pool.actors[oActIdx];
			if (oAct.vertexCount < 4u)
				continue;

			// Reduce actIdx (A)
			RedA la = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0u };
			for (PxU32 lv = tid; lv < act.vertexCount; lv += 128u)
			{
				const PxU32 v = act.vertexBase + lv;
				const PxReal invM = pool.invMass[v];
				if (!(invM > 0.0f)) { la.pinned = 1u; break; }
				const double m = 1.0 / double(invM);
				const PxVec3 x = pool.posCurr[v], xh = pool.posHat[v];
				la.m += m; la.cx += m * double(x.x); la.cy += m * double(x.y); la.cz += m * double(x.z);
				la.hx += m * double(xh.x); la.hy += m * double(xh.y); la.hz += m * double(xh.z);
			}
			shRed.a[tid] = la;
			__syncthreads();
			for (PxU32 s = 64u; s > 0u; s >>= 1)
			{
				if (tid < s)
				{
					shRed.a[tid].m += shRed.a[tid + s].m;
					shRed.a[tid].cx += shRed.a[tid + s].cx; shRed.a[tid].cy += shRed.a[tid + s].cy; shRed.a[tid].cz += shRed.a[tid + s].cz;
					shRed.a[tid].hx += shRed.a[tid + s].hx; shRed.a[tid].hy += shRed.a[tid + s].hy; shRed.a[tid].hz += shRed.a[tid + s].hz;
					shRed.a[tid].pinned |= shRed.a[tid + s].pinned;
				}
				__syncthreads();
			}
			if (shRed.a[0].pinned != 0u || !(shRed.a[0].m > 1.0e-12))
				break;
			if (tid == 0u)
			{
				const double M = shRed.a[0].m, invM = 1.0 / M;
				shMass = M;
				shCom[0] = shRed.a[0].cx * invM; shCom[1] = shRed.a[0].cy * invM; shCom[2] = shRed.a[0].cz * invM;
				shComHat[0] = shRed.a[0].hx * invM; shComHat[1] = shRed.a[0].hy * invM; shComHat[2] = shRed.a[0].hz * invM;
			}
			__syncthreads();

			// Reduce oActIdx (B)
			RedA laB = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0u };
			for (PxU32 lv = tid; lv < oAct.vertexCount; lv += 128u)
			{
				const PxU32 v = oAct.vertexBase + lv;
				const PxReal invM = pool.invMass[v];
				if (!(invM > 0.0f)) { laB.pinned = 1u; break; }
				const double m = 1.0 / double(invM);
				const PxVec3 x = pool.posCurr[v], xh = pool.posHat[v];
				laB.m += m; laB.cx += m * double(x.x); laB.cy += m * double(x.y); laB.cz += m * double(x.z);
				laB.hx += m * double(xh.x); laB.hy += m * double(xh.y); laB.hz += m * double(xh.z);
			}
			shRed.a[tid] = laB;
			__syncthreads();
			for (PxU32 s = 64u; s > 0u; s >>= 1)
			{
				if (tid < s)
				{
					shRed.a[tid].m += shRed.a[tid + s].m;
					shRed.a[tid].cx += shRed.a[tid + s].cx; shRed.a[tid].cy += shRed.a[tid + s].cy; shRed.a[tid].cz += shRed.a[tid + s].cz;
					shRed.a[tid].hx += shRed.a[tid + s].hx; shRed.a[tid].hy += shRed.a[tid + s].hy; shRed.a[tid].hz += shRed.a[tid + s].hz;
					shRed.a[tid].pinned |= shRed.a[tid + s].pinned;
				}
				__syncthreads();
			}
			if (shRed.a[0].pinned != 0u || !(shRed.a[0].m > 1.0e-12))
				continue;
			if (tid == 0u)
			{
				const double M = shRed.a[0].m, invM = 1.0 / M;
				shMassB = M;
				shComB[0] = shRed.a[0].cx * invM; shComB[1] = shRed.a[0].cy * invM; shComB[2] = shRed.a[0].cz * invM;
				shComHatB[0] = shRed.a[0].hx * invM; shComHatB[1] = shRed.a[0].hy * invM; shComHatB[2] = shRed.a[0].hz * invM;
				shOtherRowCount = 0u;
				shOtherFemCount = 0u;
			}
			__syncthreads();

			// Reduce inertia & angular gradient for A
			{
				const double cx = shCom[0], cy = shCom[1], cz = shCom[2];
				RedB lb = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
				for (PxU32 lv = tid; lv < act.vertexCount; lv += 128u)
				{
					const PxU32 v = act.vertexBase + lv;
					const double m = 1.0 / double(pool.invMass[v]);
					const PxVec3 x = pool.posCurr[v], xh = pool.posHat[v];
					const double rx = double(x.x) - cx, ry = double(x.y) - cy, rz = double(x.z) - cz;
					const double dx = double(x.x) - double(xh.x), dy = double(x.y) - double(xh.y), dz = double(x.z) - double(xh.z);
					lb.i00 += m * (ry * ry + rz * rz); lb.i01 -= m * (rx * ry); lb.i02 -= m * (rx * rz);
					lb.i11 += m * (rx * rx + rz * rz); lb.i12 -= m * (ry * rz); lb.i22 += m * (rx * rx + ry * ry);
					lb.gx += m * (ry * dz - rz * dy); lb.gy += m * (rz * dx - rx * dz); lb.gz += m * (rx * dy - ry * dx);
				}
				shRed.b[tid] = lb;
				__syncthreads();
				for (PxU32 s = 64u; s > 0u; s >>= 1)
				{
					if (tid < s)
					{
						shRed.b[tid].i00 += shRed.b[tid + s].i00; shRed.b[tid].i01 += shRed.b[tid + s].i01; shRed.b[tid].i02 += shRed.b[tid + s].i02;
						shRed.b[tid].i11 += shRed.b[tid + s].i11; shRed.b[tid].i12 += shRed.b[tid + s].i12; shRed.b[tid].i22 += shRed.b[tid + s].i22;
						shRed.b[tid].gx += shRed.b[tid + s].gx; shRed.b[tid].gy += shRed.b[tid + s].gy; shRed.b[tid].gz += shRed.b[tid + s].gz;
					}
					__syncthreads();
				}
				if (tid == 0u)
				{
					shIS[0] = shRed.b[0].i00; shIS[1] = shRed.b[0].i01; shIS[2] = shRed.b[0].i02;
					shIS[3] = shRed.b[0].i11; shIS[4] = shRed.b[0].i12; shIS[5] = shRed.b[0].i22;
					shGAng[0] = shRed.b[0].gx * invDt2; shGAng[1] = shRed.b[0].gy * invDt2; shGAng[2] = shRed.b[0].gz * invDt2;
				}
				__syncthreads();
			}

			// Reduce inertia & angular gradient for B
			{
				const double cx = shComB[0], cy = shComB[1], cz = shComB[2];
				RedB lb = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
				for (PxU32 lv = tid; lv < oAct.vertexCount; lv += 128u)
				{
					const PxU32 v = oAct.vertexBase + lv;
					const double m = 1.0 / double(pool.invMass[v]);
					const PxVec3 x = pool.posCurr[v], xh = pool.posHat[v];
					const double rx = double(x.x) - cx, ry = double(x.y) - cy, rz = double(x.z) - cz;
					const double dx = double(x.x) - double(xh.x), dy = double(x.y) - double(xh.y), dz = double(x.z) - double(xh.z);
					lb.i00 += m * (ry * ry + rz * rz); lb.i01 -= m * (rx * ry); lb.i02 -= m * (rx * rz);
					lb.i11 += m * (rx * rx + rz * rz); lb.i12 -= m * (ry * rz); lb.i22 += m * (rx * rx + ry * ry);
					lb.gx += m * (ry * dz - rz * dy); lb.gy += m * (rz * dx - rx * dz); lb.gz += m * (rx * dy - ry * dx);
				}
				shRed.b[tid] = lb;
				__syncthreads();
				for (PxU32 s = 64u; s > 0u; s >>= 1)
				{
					if (tid < s)
					{
						shRed.b[tid].i00 += shRed.b[tid + s].i00; shRed.b[tid].i01 += shRed.b[tid + s].i01; shRed.b[tid].i02 += shRed.b[tid + s].i02;
						shRed.b[tid].i11 += shRed.b[tid + s].i11; shRed.b[tid].i12 += shRed.b[tid + s].i12; shRed.b[tid].i22 += shRed.b[tid + s].i22;
						shRed.b[tid].gx += shRed.b[tid + s].gx; shRed.b[tid].gy += shRed.b[tid + s].gy; shRed.b[tid].gz += shRed.b[tid + s].gz;
					}
					__syncthreads();
				}
				if (tid == 0u)
				{
					shISB[0] = shRed.b[0].i00; shISB[1] = shRed.b[0].i01; shISB[2] = shRed.b[0].i02;
					shISB[3] = shRed.b[0].i11; shISB[4] = shRed.b[0].i12; shISB[5] = shRed.b[0].i22;
					shGAngB[0] = shRed.b[0].gx * invDt2; shGAngB[1] = shRed.b[0].gy * invDt2; shGAngB[2] = shRed.b[0].gz * invDt2;
				}
				__syncthreads();
			}

			// Collect B's coupling rows and non-mutual FEM rows
			for (PxU32 i = tid; i < numCoupleRows; i += 128u)
			{
				const AvbdGpuCouplingRow& row = iter.softCouplingRows[i];
				if ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME)) ==
					(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME) &&
					row.actorSlot == oAct.slot && row.rho > 0.0f)
				{
					const PxU32 pos = atomicAdd(&shOtherRowCount, 1u);
					if (pos < 256u)
						shOtherRows[pos] = i;
				}
			}
			for (PxU32 i = tid; i < numFemRows; i += 128u)
			{
				const AvbdGpuFemAttachRow& fRow = iter.softFemAttachRows[i];
				if ((fRow.flags & eAVBD_FEM_ATT_ACTIVE) && fRow.rho > 0.0f)
				{
					const bool s0 = ((fRow.flags & eAVBD_FEM_ATT_VOL0) != 0u) && (fRow.actor0 == oAct.slot);
					const bool s1 = ((fRow.flags & eAVBD_FEM_ATT_VOL1) != 0u) && (fRow.actor1 == oAct.slot);
					if (s0 != s1)
					{
						const PxU32 pos = atomicAdd(&shOtherFemCount, 1u);
						if (pos < 128u)
							shOtherFemRows[pos] = i;
					}
				}
			}
			__syncthreads();

			if (tid == 0u)
			{
				for (int k = 0; k < 12; ++k) shStep[k] = 0.0f;
				shAlpha = 0.0f;
				const PxVec3 comAF(static_cast<PxReal>(shCom[0]), static_cast<PxReal>(shCom[1]), static_cast<PxReal>(shCom[2]));
				const PxVec3 comBF(static_cast<PxReal>(shComB[0]), static_cast<PxReal>(shComB[1]), static_cast<PxReal>(shComB[2]));
				const PxTransform idt(PxIdentity);
				const double mAInvDt2 = shMass * invDt2;
				const double mBInvDt2 = shMassB * invDt2;

				double H12[12][12] = {};
				double rhs12[12] = {};
				H12[0][0] = mAInvDt2; H12[1][1] = mAInvDt2; H12[2][2] = mAInvDt2;
				H12[3][3] = shIS[0] * invDt2; H12[3][4] = shIS[1] * invDt2; H12[3][5] = shIS[2] * invDt2;
				H12[4][4] = shIS[3] * invDt2; H12[4][5] = shIS[4] * invDt2; H12[5][5] = shIS[5] * invDt2;
				rhs12[0] = -mAInvDt2 * (shCom[0] - shComHat[0]);
				rhs12[1] = -mAInvDt2 * (shCom[1] - shComHat[1]);
				rhs12[2] = -mAInvDt2 * (shCom[2] - shComHat[2]);
				rhs12[3] = -shGAng[0]; rhs12[4] = -shGAng[1]; rhs12[5] = -shGAng[2];

				H12[6][6] = mBInvDt2; H12[7][7] = mBInvDt2; H12[8][8] = mBInvDt2;
				H12[9][9] = shISB[0] * invDt2; H12[9][10] = shISB[1] * invDt2; H12[9][11] = shISB[2] * invDt2;
				H12[10][10] = shISB[3] * invDt2; H12[10][11] = shISB[4] * invDt2; H12[11][11] = shISB[5] * invDt2;
				rhs12[6] = -mBInvDt2 * (shComB[0] - shComHatB[0]);
				rhs12[7] = -mBInvDt2 * (shComB[1] - shComHatB[1]);
				rhs12[8] = -mBInvDt2 * (shComB[2] - shComHatB[2]);
				rhs12[9] = -shGAngB[0]; rhs12[10] = -shGAngB[1]; rhs12[11] = -shGAngB[2];

				// A's coupling rows (block [0..5])
				const bool useListA = (shRowCount <= 512u);
				const PxU32 scanLimA = useListA ? shRowCount : numCoupleRows;
				for (PxU32 idx = 0u; idx < scanLimA; ++idx)
				{
					const PxU32 rIdx = useListA ? shRows[idx] : idx;
					const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
					if (!useListA && ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME)) !=
						(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME) || row.actorSlot != act.slot))
						continue;
					volumeNodal::accumCouplingRowMacro<12>(pool, iter, row, comAF, 0u, idt, H12, rhs12);
				}

				// A's FEM rows (mutual A-B rows couple [0..5] and [6..11] symmetrically!)
				const bool useFemA = (shFemCount <= 128u);
				const PxU32 femLimA = useFemA ? shFemCount : numFemRows;
				for (PxU32 idx = 0u; idx < femLimA; ++idx)
				{
					const PxU32 fIdx = useFemA ? shFemRows[idx] : idx;
					volumeNodal::accumFemAttachRowMacro<12>(pool, iter.softFemAttachRows[fIdx], act.slot, comAF, H12, rhs12, oAct.slot, comBF);
				}

				// B's coupling rows and non-mutual FEM rows (block [6..11])
				double H6B[6][6] = {};
				double rhs6B[6] = {};
				const bool useListB = (shOtherRowCount <= 256u);
				const PxU32 scanLimB = useListB ? shOtherRowCount : numCoupleRows;
				for (PxU32 idx = 0u; idx < scanLimB; ++idx)
				{
					const PxU32 rIdx = useListB ? shOtherRows[idx] : idx;
					const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
					if (!useListB && ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME)) !=
						(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME) || row.actorSlot != oAct.slot))
						continue;
					volumeNodal::accumCouplingRowMacro<6>(pool, iter, row, comBF, 0u, idt, H6B, rhs6B);
				}
				const bool useFemB = (shOtherFemCount <= 128u);
				const PxU32 femLimB = useFemB ? shOtherFemCount : numFemRows;
				for (PxU32 idx = 0u; idx < femLimB; ++idx)
				{
					const PxU32 fIdx = useFemB ? shOtherFemRows[idx] : idx;
					const AvbdGpuFemAttachRow& fRow = iter.softFemAttachRows[fIdx];
					if (((fRow.flags & eAVBD_FEM_ATT_VOL0) && fRow.actor0 == act.slot) ||
						((fRow.flags & eAVBD_FEM_ATT_VOL1) && fRow.actor1 == act.slot))
						continue;
					volumeNodal::accumFemAttachRowMacro<6>(pool, fRow, oAct.slot, comBF, H6B, rhs6B);
				}
				for (int a = 0; a < 6; ++a)
				{
					rhs12[6 + a] += rhs6B[a];
					for (int c = a; c < 6; ++c)
						H12[6 + a][6 + c] += H6B[a][c];
				}

				double dx12[12] = {};
				if (volumeNodal::solveLdltN<12>(H12, rhs12, 0u, dx12))
				{
					PxVec3 dcA(static_cast<PxReal>(dx12[0]), static_cast<PxReal>(dx12[1]), static_cast<PxReal>(dx12[2]));
					PxVec3 dthA(static_cast<PxReal>(dx12[3]), static_cast<PxReal>(dx12[4]), static_cast<PxReal>(dx12[5]));
					PxVec3 dcB(static_cast<PxReal>(dx12[6]), static_cast<PxReal>(dx12[7]), static_cast<PxReal>(dx12[8]));
					PxVec3 dthB(static_cast<PxReal>(dx12[9]), static_cast<PxReal>(dx12[10]), static_cast<PxReal>(dx12[11]));
					const PxReal maxAng = PxMax(dthA.magnitude(), dthB.magnitude());
					if (maxAng > 0.35f)
					{
						const PxReal sc = 0.35f / maxAng;
						dcA *= sc; dthA *= sc; dcB *= sc; dthB *= sc;
					}
					if (dcA.magnitudeSquared() + dthA.magnitudeSquared() +
						dcB.magnitudeSquared() + dthB.magnitudeSquared() > 1.0e-18f)
					{
						shStep[0] = dcA.x; shStep[1] = dcA.y; shStep[2] = dcA.z;
						shStep[3] = dthA.x; shStep[4] = dthA.y; shStep[5] = dthA.z;
						shStep[6] = dcB.x; shStep[7] = dcB.y; shStep[8] = dcB.z;
						shStep[9] = dthB.x; shStep[10] = dthB.y; shStep[11] = dthB.z;
						shAlpha = 1.0f;
					}
				}
				shSolvedVvPair = 1u;
			}
			__syncthreads();

			if (!(shAlpha > 0.0f))
				continue;

			const PxVec3 comAF(static_cast<PxReal>(shCom[0]), static_cast<PxReal>(shCom[1]), static_cast<PxReal>(shCom[2]));
			const PxVec3 comBF(static_cast<PxReal>(shComB[0]), static_cast<PxReal>(shComB[1]), static_cast<PxReal>(shComB[2]));
			const PxVec3 dcA(shStep[0], shStep[1], shStep[2]);
			const PxVec3 dthA(shStep[3], shStep[4], shStep[5]);
			const PxVec3 dcB(shStep[6], shStep[7], shStep[8]);
			const PxVec3 dthB(shStep[9], shStep[10], shStep[11]);
			PxReal acceptAlpha = 0.0f;
			PxReal candAlpha = shAlpha;
			for (PxU32 ls = 0u; ls < 5u; ++ls)
			{
				if (tid == 0u) shPathBad = 0u;
				__syncthreads();
				const PxVec3 stepDcA = dcA * candAlpha;
				const PxQuat stepQA = volumeNodal::macroExpQuat(dthA * candAlpha);
				for (PxU32 lt = tid; lt < act.tetCount; lt += 128u)
				{
					const Dy::AvbdNodalVolumeElement& e = pool.elements[act.tetBase + lt];
					PxVec3 st[4], en[4];
					#pragma unroll
					for (PxU32 j = 0u; j < 4u; ++j)
					{
						const PxU32 u = e.nodes[j];
						st[j] = pool.posStart[u];
						en[j] = comAF + stepDcA + stepQA.rotate(pool.posCurr[u] - comAF);
					}
					if (!Dy::avbdNodalVolumePath<PxReal>(e, st, en)) { atomicExch(&shPathBad, 1u); break; }
				}
				const PxVec3 stepDcB = dcB * candAlpha;
				const PxQuat stepQB = volumeNodal::macroExpQuat(dthB * candAlpha);
				for (PxU32 lt = tid; lt < oAct.tetCount; lt += 128u)
				{
					const Dy::AvbdNodalVolumeElement& e = pool.elements[oAct.tetBase + lt];
					PxVec3 st[4], en[4];
					#pragma unroll
					for (PxU32 j = 0u; j < 4u; ++j)
					{
						const PxU32 u = e.nodes[j];
						st[j] = pool.posStart[u];
						en[j] = comBF + stepDcB + stepQB.rotate(pool.posCurr[u] - comBF);
					}
					if (!Dy::avbdNodalVolumePath<PxReal>(e, st, en)) { atomicExch(&shPathBad, 1u); break; }
				}
				__syncthreads();
				if (shPathBad == 0u) { acceptAlpha = candAlpha; break; }
				candAlpha *= 0.5f;
			}

			if (acceptAlpha > 0.0f)
			{
				const PxVec3 stepDcA = dcA * acceptAlpha;
				const PxQuat stepQA = volumeNodal::macroExpQuat(dthA * acceptAlpha);
				for (PxU32 lv = tid; lv < act.vertexCount; lv += 128u)
				{
					const PxU32 v = act.vertexBase + lv;
					pool.posCurr[v] = comAF + stepDcA + stepQA.rotate(pool.posCurr[v] - comAF);
				}
				const PxVec3 stepDcB = dcB * acceptAlpha;
				const PxQuat stepQB = volumeNodal::macroExpQuat(dthB * acceptAlpha);
				for (PxU32 lv = tid; lv < oAct.vertexCount; lv += 128u)
				{
					const PxU32 v = oAct.vertexBase + lv;
					pool.posCurr[v] = comBF + stepDcB + stepQB.rotate(pool.posCurr[v] - comBF);
				}
				__syncthreads();
				if (iter.softFemAttachRows)
				{
					for (PxU32 fi = tid; fi < numFemRows; fi += 128u)
					{
						AvbdGpuFemAttachRow& fRow = iter.softFemAttachRows[fi];
						if (!(fRow.flags & eAVBD_FEM_ATT_ACTIVE))
							continue;
						if ((fRow.flags & eAVBD_FEM_ATT_VOL0) && (fRow.actor0 == act.slot || fRow.actor0 == oAct.slot))
						{
							PxVec3 p0(0.0f);
							for (PxU32 m = 0u; m < fRow.arity0; ++m)
								p0 += pool.posCurr[fRow.nodes0[m]] * fRow.weights0[m];
							fRow.p0 = p0;
						}
						if ((fRow.flags & eAVBD_FEM_ATT_VOL1) && (fRow.actor1 == act.slot || fRow.actor1 == oAct.slot))
						{
							PxVec3 p1(0.0f);
							for (PxU32 m = 0u; m < fRow.arity1; ++m)
								p1 += pool.posCurr[fRow.nodes1[m]] * fRow.weights1[m];
							fRow.p1 = p1;
						}
					}
					__syncthreads();
				}
			}
		}

		// Skip uncoupled 6-DOF solve when this volume was already solved symmetrically in a 12-DOF VV pair.
		if (shNbDynRbs == 0u && (shSolvedVvPair != 0u || shHasLowerVol != 0u))
			continue;

		const PxU32 nbPasses = (shNbDynRbs > 0u) ? shNbDynRbs : 1u;
		for (PxU32 pass = 0u; pass < nbPasses; ++pass)
		{
			// 2) Parallel FP64 vertex reduction for total mass, COM, COM_hat, and pinned check.
			RedA la = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0u };
			for (PxU32 lv = tid; lv < act.vertexCount; lv += 128u)
			{
				const PxU32 v = act.vertexBase + lv;
				const PxReal invM = pool.invMass[v];
				if (!(invM > 0.0f))
				{
					la.pinned = 1u;
					break;
				}
				const double m = 1.0 / double(invM);
				const PxVec3 x = pool.posCurr[v];
				const PxVec3 xh = pool.posHat[v];
				la.m += m;
				la.cx += m * double(x.x); la.cy += m * double(x.y); la.cz += m * double(x.z);
				la.hx += m * double(xh.x); la.hy += m * double(xh.y); la.hz += m * double(xh.z);
			}
			shRed.a[tid] = la;
			__syncthreads();
			for (PxU32 s = 64u; s > 0u; s >>= 1)
			{
				if (tid < s)
				{
					shRed.a[tid].m += shRed.a[tid + s].m;
					shRed.a[tid].cx += shRed.a[tid + s].cx;
					shRed.a[tid].cy += shRed.a[tid + s].cy;
					shRed.a[tid].cz += shRed.a[tid + s].cz;
					shRed.a[tid].hx += shRed.a[tid + s].hx;
					shRed.a[tid].hy += shRed.a[tid + s].hy;
					shRed.a[tid].hz += shRed.a[tid + s].hz;
					shRed.a[tid].pinned |= shRed.a[tid + s].pinned;
				}
				__syncthreads();
			}
			if (shRed.a[0].pinned != 0u || !(shRed.a[0].m > 1.0e-12))
				break;

			if (tid == 0u)
			{
				const double M = shRed.a[0].m;
				const double invM = 1.0 / M;
				shMass = M;
				shCom[0] = shRed.a[0].cx * invM;
				shCom[1] = shRed.a[0].cy * invM;
				shCom[2] = shRed.a[0].cz * invM;
				shComHat[0] = shRed.a[0].hx * invM;
				shComHat[1] = shRed.a[0].hy * invM;
				shComHat[2] = shRed.a[0].hz * invM;
			}
			__syncthreads();

			const double cx = shCom[0], cy = shCom[1], cz = shCom[2];
			RedB lb = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
			for (PxU32 lv = tid; lv < act.vertexCount; lv += 128u)
			{
				const PxU32 v = act.vertexBase + lv;
				const double m = 1.0 / double(pool.invMass[v]);
				const PxVec3 x = pool.posCurr[v];
				const PxVec3 xh = pool.posHat[v];
				const double rx = double(x.x) - cx;
				const double ry = double(x.y) - cy;
				const double rz = double(x.z) - cz;
				const double dx = double(x.x) - double(xh.x);
				const double dy = double(x.y) - double(xh.y);
				const double dz = double(x.z) - double(xh.z);
				lb.i00 += m * (ry * ry + rz * rz);
				lb.i01 -= m * (rx * ry);
				lb.i02 -= m * (rx * rz);
				lb.i11 += m * (rx * rx + rz * rz);
				lb.i12 -= m * (ry * rz);
				lb.i22 += m * (rx * rx + ry * ry);
				lb.gx += m * (ry * dz - rz * dy);
				lb.gy += m * (rz * dx - rx * dz);
				lb.gz += m * (rx * dy - ry * dx);
			}
			shRed.b[tid] = lb;
			__syncthreads();
			for (PxU32 s = 64u; s > 0u; s >>= 1)
			{
				if (tid < s)
				{
					shRed.b[tid].i00 += shRed.b[tid + s].i00;
					shRed.b[tid].i01 += shRed.b[tid + s].i01;
					shRed.b[tid].i02 += shRed.b[tid + s].i02;
					shRed.b[tid].i11 += shRed.b[tid + s].i11;
					shRed.b[tid].i12 += shRed.b[tid + s].i12;
					shRed.b[tid].i22 += shRed.b[tid + s].i22;
					shRed.b[tid].gx += shRed.b[tid + s].gx;
					shRed.b[tid].gy += shRed.b[tid + s].gy;
					shRed.b[tid].gz += shRed.b[tid + s].gz;
				}
				__syncthreads();
			}
			if (tid == 0u)
			{
				shIS[0] = shRed.b[0].i00; shIS[1] = shRed.b[0].i01; shIS[2] = shRed.b[0].i02;
				shIS[3] = shRed.b[0].i11; shIS[4] = shRed.b[0].i12; shIS[5] = shRed.b[0].i22;
				shGAng[0] = shRed.b[0].gx * invDt2;
				shGAng[1] = shRed.b[0].gy * invDt2;
				shGAng[2] = shRed.b[0].gz * invDt2;
			}
			__syncthreads();

			const PxU32 targetRb = (shNbDynRbs > 0u) ? shDynRbs[pass] : 0u;

			// 3) Thread 0 assembles and solves the exact 6x6 or coupled 12x12 system.
			if (tid == 0u)
			{
				for (int k = 0; k < 12; ++k)
					shStep[k] = 0.0f;
				shAlpha = 0.0f;

				const PxVec3 comF(static_cast<PxReal>(shCom[0]), static_cast<PxReal>(shCom[1]), static_cast<PxReal>(shCom[2]));
				const double mInvDt2 = shMass * invDt2;
				const bool useList = (shRowCount <= 512u);
				const PxU32 scanLim = useList ? shRowCount : numCoupleRows;
				const bool useFemList = (shFemCount <= 128u);
				const PxU32 femLim = useFemList ? shFemCount : numFemRows;

				if (targetRb == 0u)
				{
					double H6[6][6] = {};
					double rhs6[6] = {};
					H6[0][0] = mInvDt2; H6[1][1] = mInvDt2; H6[2][2] = mInvDt2;
					H6[3][3] = shIS[0] * invDt2; H6[3][4] = shIS[1] * invDt2; H6[3][5] = shIS[2] * invDt2;
					H6[4][4] = shIS[3] * invDt2; H6[4][5] = shIS[4] * invDt2;
					H6[5][5] = shIS[5] * invDt2;
					rhs6[0] = -mInvDt2 * (shCom[0] - shComHat[0]);
					rhs6[1] = -mInvDt2 * (shCom[1] - shComHat[1]);
					rhs6[2] = -mInvDt2 * (shCom[2] - shComHat[2]);
					rhs6[3] = -shGAng[0];
					rhs6[4] = -shGAng[1];
					rhs6[5] = -shGAng[2];

					const PxTransform idt(PxIdentity);
					for (PxU32 idx = 0u; idx < scanLim; ++idx)
					{
						const PxU32 rIdx = useList ? shRows[idx] : idx;
						const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
						if (!useList && ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME)) !=
							(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME) || row.actorSlot != act.slot))
							continue;
						volumeNodal::accumCouplingRowMacro<6>(pool, iter, row, comF, 0u, idt, H6, rhs6);
					}
					for (PxU32 idx = 0u; idx < femLim; ++idx)
					{
						const PxU32 fIdx = useFemList ? shFemRows[idx] : idx;
						volumeNodal::accumFemAttachRowMacro<6>(pool, iter.softFemAttachRows[fIdx], act.slot, comF, H6, rhs6);
					}

					double dx6[6] = {};
					if (volumeNodal::solveLdltN<6>(H6, rhs6, 0u, dx6))
					{
						PxVec3 dcS(static_cast<PxReal>(dx6[0]), static_cast<PxReal>(dx6[1]), static_cast<PxReal>(dx6[2]));
						PxVec3 dthS(static_cast<PxReal>(dx6[3]), static_cast<PxReal>(dx6[4]), static_cast<PxReal>(dx6[5]));
						const PxReal angMag = dthS.magnitude();
						if (angMag > 0.35f)
						{
							const PxReal sc = 0.35f / angMag;
							dcS *= sc;
							dthS *= sc;
						}
						if (dcS.magnitudeSquared() + dthS.magnitudeSquared() > 1.0e-18f)
						{
							shStep[0] = dcS.x; shStep[1] = dcS.y; shStep[2] = dcS.z;
							shStep[3] = dthS.x; shStep[4] = dthS.y; shStep[5] = dthS.z;
							shAlpha = 1.0f;
						}
					}
				}
				else
				{
					const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[targetRb];
					const AvbdGpuLivePose lp = iter.livePoses[targetRb];
					const PxTransform poseR(lp.p, lp.q);

					double H12[12][12] = {};
					double rhs12[12] = {};
					H12[0][0] = mInvDt2; H12[1][1] = mInvDt2; H12[2][2] = mInvDt2;
					H12[3][3] = shIS[0] * invDt2; H12[3][4] = shIS[1] * invDt2; H12[3][5] = shIS[2] * invDt2;
					H12[4][4] = shIS[3] * invDt2; H12[4][5] = shIS[4] * invDt2;
					H12[5][5] = shIS[5] * invDt2;
					rhs12[0] = -mInvDt2 * (shCom[0] - shComHat[0]);
					rhs12[1] = -mInvDt2 * (shCom[1] - shComHat[1]);
					rhs12[2] = -mInvDt2 * (shCom[2] - shComHat[2]);
					rhs12[3] = -shGAng[0];
					rhs12[4] = -shGAng[1];
					rhs12[5] = -shGAng[2];

					// Rigid body R inertia block [6..11].
					const double rbM = double(bp.massInvH2);
					H12[6][6] = rbM; H12[7][7] = rbM; H12[8][8] = rbM;
					rhs12[6] = -rbM * double(lp.p.x - bp.target.x);
					rhs12[7] = -rbM * double(lp.p.y - bp.target.y);
					rhs12[8] = -rbM * double(lp.p.z - bp.target.z);

					const PxQuatd qHatR(bp.rotationTarget.x, bp.rotationTarget.y, bp.rotationTarget.z, bp.rotationTarget.w);
					const PxQuatd qCurR(lp.q.x, lp.q.y, lp.q.z, lp.q.w);
					const PxMat33d inertiaR(
						PxVec3d(bp.i00, bp.i01, bp.i02),
						PxVec3d(bp.i01, bp.i11, bp.i12),
						PxVec3d(bp.i02, bp.i12, bp.i22));
					const Dy::AvbdRotationPotentialT<double> rotPotR =
						Dy::avbdRotationInertialPotential<double>(qHatR, qCurR, inertiaR);
					H12[9][9] = rotPotR.gaussNewton[0][0];
					H12[9][10] = rotPotR.gaussNewton[0][1];
					H12[9][11] = rotPotR.gaussNewton[0][2];
					H12[10][10] = rotPotR.gaussNewton[1][1];
					H12[10][11] = rotPotR.gaussNewton[1][2];
					H12[11][11] = rotPotR.gaussNewton[2][2];
					rhs12[9] = -rotPotR.gradient.x;
					rhs12[10] = -rotPotR.gradient.y;
					rhs12[11] = -rotPotR.gradient.z;

					// Include rigid-rigid contact rows touching R (e.g. floor support under R).
					if (iter.bodyRowCounts && iter.bodyOffsets && iter.bodyRowIndices && iter.rowsPrimal && iter.duals)
					{
						const PxU32 rc = iter.bodyRowCounts[targetRb];
						if (rc > 0u)
						{
							PxReal hRb[21] = {};
							PxReal rhsRb[6] = {};
							const PxU32 cBegin = iter.bodyOffsets[targetRb];
							for (PxU32 slot = 0u; slot < rc; ++slot)
								avbdAccumPrimalContactRow(targetRb, poseR, iter.livePoses, iter, iter.bodyRowIndices[cBegin + slot], hRb, rhsRb);
							for (int a = 0; a < 6; ++a)
							{
								rhs12[6 + a] += double(rhsRb[a]);
								for (int c = a; c < 6; ++c)
									H12[6 + a][6 + c] += double(hRb[softCoupling::symIdx6(a, c)]);
							}
						}
					}

					// Include any other soft-coupling rows touching R from different actors.
					if (iter.softCouplingCounts && iter.softCouplingOffsets && iter.softCouplingRowIds)
					{
						const PxU32 sCnt = iter.softCouplingCounts[targetRb];
						const PxU32 sBegin = iter.softCouplingOffsets[targetRb];
						PxReal hOther[21] = {};
						PxReal rhsOther[6] = {};
						bool anyOther = false;
						for (PxU32 slot = 0u; slot < sCnt; ++slot)
						{
							const AvbdGpuCouplingRow& oRow = iter.softCouplingRows[iter.softCouplingRowIds[sBegin + slot]];
							if (!(oRow.flags & eAVBD_COUPLE_ACTIVE) || !(oRow.rho > 0.0f))
								continue;
							if ((oRow.flags & eAVBD_COUPLE_IS_VOLUME) && oRow.actorSlot == act.slot)
								continue;
							anyOther = true;
							const PxVec3 rArm = poseR.q.rotate(oRow.localAnchor);
							if (oRow.flags & eAVBD_COUPLE_CONTACT)
							{
								const PxVec3 n = oRow.normal;
								const PxVec3 delta = (oRow.femPoint - oRow.femStartPoint) - ((poseR.p + rArm) - oRow.startAnchor);
								const softCoupling::ContactEval ev = softCoupling::evalContactForce(oRow, n, delta);
								const PxVec3 tau = rArm.cross(ev.force);
								rhsOther[0] += ev.force.x; rhsOther[1] += ev.force.y; rhsOther[2] += ev.force.z;
								rhsOther[3] += tau.x; rhsOther[4] += tau.y; rhsOther[5] += tau.z;
								if (ev.sn > 0.0f) softCoupling::accumAxisHessian6(hOther, n, rArm, ev.sn);
								if (ev.st0 > 0.0f) softCoupling::accumAxisHessian6(hOther, ev.tAxis0, rArm, ev.st0);
								if (ev.st1 > 0.0f) softCoupling::accumAxisHessian6(hOther, ev.tAxis1, rArm, ev.st1);
							}
							else
							{
								const PxVec3 f = oRow.dual + (oRow.femPoint - (poseR.p + rArm)) * oRow.rho;
								const PxVec3 tau = rArm.cross(f);
								rhsOther[0] += f.x; rhsOther[1] += f.y; rhsOther[2] += f.z;
								rhsOther[3] += tau.x; rhsOther[4] += tau.y; rhsOther[5] += tau.z;
								softCoupling::accumAxisHessian6(hOther, PxVec3(1.0f, 0.0f, 0.0f), rArm, oRow.rho);
								softCoupling::accumAxisHessian6(hOther, PxVec3(0.0f, 1.0f, 0.0f), rArm, oRow.rho);
								softCoupling::accumAxisHessian6(hOther, PxVec3(0.0f, 0.0f, 1.0f), rArm, oRow.rho);
							}
						}
						if (anyOther)
						{
							for (int a = 0; a < 6; ++a)
							{
								rhs12[6 + a] += double(rhsOther[a]);
								for (int c = a; c < 6; ++c)
									H12[6 + a][6 + c] += double(hOther[softCoupling::symIdx6(a, c)]);
							}
						}
					}

					// Accumulate all active coupling rows of actIdx (coupled off-diagonal for targetRb).
					for (PxU32 idx = 0u; idx < scanLim; ++idx)
					{
						const PxU32 rIdx = useList ? shRows[idx] : idx;
						const AvbdGpuCouplingRow& row = iter.softCouplingRows[rIdx];
						if (!useList && ((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME)) !=
							(eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_IS_VOLUME) || row.actorSlot != act.slot))
							continue;
						volumeNodal::accumCouplingRowMacro<12>(pool, iter, row, comF, targetRb, poseR, H12, rhs12);
					}
					for (PxU32 idx = 0u; idx < femLim; ++idx)
					{
						const PxU32 fIdx = useFemList ? shFemRows[idx] : idx;
						volumeNodal::accumFemAttachRowMacro<12>(pool, iter.softFemAttachRows[fIdx], act.slot, comF, H12, rhs12);
					}

					double dx12[12] = {};
					if (volumeNodal::solveLdltN<12>(H12, rhs12, PxU32(bp.lockFlags) & 0x3fu, dx12))
					{
						PxVec3 dcS(static_cast<PxReal>(dx12[0]), static_cast<PxReal>(dx12[1]), static_cast<PxReal>(dx12[2]));
						PxVec3 dthS(static_cast<PxReal>(dx12[3]), static_cast<PxReal>(dx12[4]), static_cast<PxReal>(dx12[5]));
						PxVec3 dpR(static_cast<PxReal>(dx12[6]), static_cast<PxReal>(dx12[7]), static_cast<PxReal>(dx12[8]));
						PxVec3 dthR(static_cast<PxReal>(dx12[9]), static_cast<PxReal>(dx12[10]), static_cast<PxReal>(dx12[11]));
						const PxReal maxAng = PxMax(dthS.magnitude(), dthR.magnitude());
						PxReal stepSc = 1.0f;
						if (maxAng > 0.35f)
							stepSc = PxMin(stepSc, 0.35f / maxAng);
						const PxReal linR = dpR.magnitude();
						if (linR > 0.50f)
							stepSc = PxMin(stepSc, 0.50f / linR);
						if (stepSc < 1.0f)
						{
							dcS *= stepSc; dthS *= stepSc;
							dpR *= stepSc; dthR *= stepSc;
						}
						if (dcS.magnitudeSquared() + dthS.magnitudeSquared() +
							dpR.magnitudeSquared() + dthR.magnitudeSquared() > 1.0e-18f)
						{
							shStep[0] = dcS.x; shStep[1] = dcS.y; shStep[2] = dcS.z;
							shStep[3] = dthS.x; shStep[4] = dthS.y; shStep[5] = dthS.z;
							shStep[6] = dpR.x; shStep[7] = dpR.y; shStep[8] = dpR.z;
							shStep[9] = dthR.x; shStep[10] = dthR.y; shStep[11] = dthR.z;
							shAlpha = 1.0f;
						}
					}
				}
			}
			__syncthreads();

			if (!(shAlpha > 0.0f))
				continue;

			// 4) Parallel Bernstein continuous-path certification over actIdx's tetrahedra.
			const PxVec3 comF(static_cast<PxReal>(shCom[0]), static_cast<PxReal>(shCom[1]), static_cast<PxReal>(shCom[2]));
			const PxVec3 dcS(shStep[0], shStep[1], shStep[2]);
			const PxVec3 dthS(shStep[3], shStep[4], shStep[5]);
			const PxVec3 dpR(shStep[6], shStep[7], shStep[8]);
			const PxVec3 dthR(shStep[9], shStep[10], shStep[11]);
			PxReal acceptAlpha = 0.0f;
			PxReal candAlpha = shAlpha;
			for (PxU32 ls = 0u; ls < 5u; ++ls)
			{
				if (tid == 0u)
					shPathBad = 0u;
				__syncthreads();
				const PxVec3 stepDc = dcS * candAlpha;
				const PxQuat stepQ = volumeNodal::macroExpQuat(dthS * candAlpha);
				for (PxU32 lt = tid; lt < act.tetCount; lt += 128u)
				{
					const Dy::AvbdNodalVolumeElement& e = pool.elements[act.tetBase + lt];
					PxVec3 st[4], en[4];
					#pragma unroll
					for (PxU32 j = 0u; j < 4u; ++j)
					{
						const PxU32 u = e.nodes[j];
						st[j] = pool.posStart[u];
						en[j] = comF + stepDc + stepQ.rotate(pool.posCurr[u] - comF);
					}
					if (!Dy::avbdNodalVolumePath<PxReal>(e, st, en))
					{
						atomicExch(&shPathBad, 1u);
						break;
					}
				}
				__syncthreads();
				if (shPathBad == 0u)
				{
					acceptAlpha = candAlpha;
					break;
				}
				candAlpha *= 0.5f;
			}

			if (acceptAlpha > 0.0f)
			{
				const PxVec3 stepDc = dcS * acceptAlpha;
				const PxQuat stepQ = volumeNodal::macroExpQuat(dthS * acceptAlpha);
				for (PxU32 lv = tid; lv < act.vertexCount; lv += 128u)
				{
					const PxU32 v = act.vertexBase + lv;
					pool.posCurr[v] = comF + stepDc + stepQ.rotate(pool.posCurr[v] - comF);
				}
				if (tid == 0u && targetRb != 0u)
				{
					PxTransform poseR(iter.livePoses[targetRb].p, iter.livePoses[targetRb].q);
					avbdApplyDelta(poseR, dpR * acceptAlpha, dthR * acceptAlpha);
					if (poseR.isFinite())
					{
						iter.livePoses[targetRb].p = poseR.p;
						iter.livePoses[targetRb].q = poseR.q;
					}
				}
				__syncthreads();
				if (shFemCount > 0u && iter.softFemAttachRows)
				{
					const bool useFemListWrite = (shFemCount <= 128u);
					const PxU32 fLim = useFemListWrite ? shFemCount : numFemRows;
					for (PxU32 fi = tid; fi < fLim; fi += 128u)
					{
						const PxU32 fIdx = useFemListWrite ? shFemRows[fi] : fi;
						AvbdGpuFemAttachRow& fRow = iter.softFemAttachRows[fIdx];
						if (!(fRow.flags & eAVBD_FEM_ATT_ACTIVE))
							continue;
						if ((fRow.flags & eAVBD_FEM_ATT_VOL0) && fRow.actor0 == act.slot)
						{
							PxVec3 p0(0.0f);
							for (PxU32 m = 0u; m < fRow.arity0; ++m)
								p0 += pool.posCurr[fRow.nodes0[m]] * fRow.weights0[m];
							fRow.p0 = p0;
						}
						if ((fRow.flags & eAVBD_FEM_ATT_VOL1) && fRow.actor1 == act.slot)
						{
							PxVec3 p1(0.0f);
							for (PxU32 m = 0u; m < fRow.arity1; ++m)
								p1 += pool.posCurr[fRow.nodes1[m]] * fRow.weights1[m];
							fRow.p1 = p1;
						}
					}
					__syncthreads();
				}
			}
		}
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuVolumeCompileAttachLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	const PxgSoftBody* PX_RESTRICT softBodies,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!pool.rawAttach || !pool.activeAttachIds || pool.nbRigidAttach == 0u ||
		!iter.softCouplingRows || !iter.softCouplingCounters)
		return;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
	const PxReal invDt2 = invDt * invDt;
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
		PxReal femComp = 0.0f;
		for (PxU32 k = 0u; k < arity; ++k)
		{
			const PxU32 vk = nodes[k];
			const PxReal wk = wts[k];
			const PxReal im = pool.invMass[vk];
			femStart += pool.posStart[vk] * wk;
			femMob += wk * wk * im;
			const PxReal kEl = pool.vertStiff ? pool.vertStiff[vk] : 0.0f;
			const PxReal denom = invDt2 + im * kEl;
			if (im > 0.0f && denom > 1.0e-12f)
				femComp += wk * wk * (im / denom);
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
		const PxReal totalComp = femComp + rigidMob * dt * dt;
		const PxReal kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);

		const PxU32 rIdx = atomicAdd(&iter.softCouplingCounters->numRows, 1u);
		if (rIdx >= iter.softCouplingCapacity)
		{
			atomicOr(&iter.softCouplingCounters->overflow, 1u);
			if (iter.overflowReport)
				atomicOr(const_cast<PxU32*>(iter.overflowReport), 2u);
			continue;
		}

		AvbdGpuCouplingRow cRow = {};
		cRow.localAnchor = att.localPose0;
		cRow.startAnchor = startAnchor;
		cRow.body = rb;
		cRow.rho = PxMin(PxMax(8.0f * kEff, 8.0f * invDt2 / wTot), Dy::AVBD_CONTACT_PENALTY_MAX);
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
// Parallelizes incident tetrahedra across 8-lane sub-warps per vertex (32 vertices/wave)
// and alternates forward/backward color order for symmetric Gauss-Seidel momentum conservation.
extern "C" __global__ __launch_bounds__(256, 1) void avbdGpuVolumePrimalFusedLaunch(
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
	const PxU32 lane = threadIdx.x & 7u;
	const PxU32 groupId = threadIdx.x >> 3;
	const PxU32 numGroups = blockDim.x >> 3;
	const PxU32 subMask = 0xFFu << (threadIdx.x & 24u);
	for (PxU32 sw = 0u; sw < sweeps; ++sw)
	{
		if (iter.softFemAttachRows && iter.softCouplingCounters)
		{
			const PxU32 numFem = PxMin(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity);
			for (PxU32 a = threadIdx.x; a < numFem; a += blockDim.x)
			{
				AvbdGpuFemAttachRow& fRow = iter.softFemAttachRows[a];
				if (!(fRow.flags & eAVBD_FEM_ATT_ACTIVE))
					continue;
				if (fRow.flags & eAVBD_FEM_ATT_VOL0)
				{
					PxVec3 p0(0.0f);
					for (PxU32 m = 0u; m < fRow.arity0; ++m)
						p0 += pool.posCurr[fRow.nodes0[m]] * fRow.weights0[m];
					fRow.p0 = p0;
				}
				if (fRow.flags & eAVBD_FEM_ATT_VOL1)
				{
					PxVec3 p1(0.0f);
					for (PxU32 m = 0u; m < fRow.arity1; ++m)
						p1 += pool.posCurr[fRow.nodes1[m]] * fRow.weights1[m];
					fRow.p1 = p1;
				}
			}
			__syncthreads();
		}
		const bool rev = (((sw + parity) & 1u) != 0u);
		for (PxU32 ci = 0u; ci < pool.nbColors; ++ci)
		{
			const PxU32 c = rev ? (pool.nbColors - 1u - ci) : ci;
			const PxU32 begin = pool.globalColorOffsets[c];
			const PxU32 end = pool.globalColorOffsets[c + 1u];
			for (PxU32 i = begin + groupId; i < end; i += numGroups)
				volumeNodal::solveVertex3x3SubWarp8(pool, iter, pool.globalColorOrder[i], dt, lane, subMask);
			__syncthreads();
		}
	}
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVolumeCertifyTetsLaunch(
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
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
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	PxgSoftBody* PX_RESTRICT softBodies,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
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
	const AvbdGlobalVolumePool* PX_RESTRICT poolPtr,
	PxgSoftBody* PX_RESTRICT softBodies)
{
	const AvbdGlobalVolumePool& pool = *poolPtr;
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
