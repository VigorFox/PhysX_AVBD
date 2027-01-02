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

#ifndef PXG_AVBD_PARTICLE_CUH
#define PXG_AVBD_PARTICLE_CUH

#include "PxgParticleSystem.h"
#include "PxsPBDMaterialCore.h"

namespace physx
{
namespace avbdParticle
{

// SPD diagonal Majorize-Minimize upper bound for k * (u u^T):
// d_a = k * |u_a| * (|u_x| + |u_y| + |u_z|) >= k * (u u^T) for all orientations,
// while staying strictly axis-decoupled on orthogonal corners (e.g. floor + wall).
__device__ __forceinline__ PxVec3 mmDiagMajorizer(const PxVec3& u, PxReal k)
{
	const PxReal ax = PxAbs(u.x);
	const PxReal ay = PxAbs(u.y);
	const PxReal az = PxAbs(u.z);
	const PxReal l1 = ax + ay + az;
	return PxVec3(k * ax * l1, k * ay * l1, k * az * l1);
}

__device__ __forceinline__ PxVec3 evalRigidDisp(
	const IterativeSolveDataAvbd& iter,
	const AvbdGpuParticleContactRow& row,
	PxVec3& outRArm)
{
	if (row.bodyId == 0u || row.bodyId >= iter.totalBodies)
	{
		outRArm = PxVec3(0.0f);
		return PxVec3(0.0f);
	}
	const AvbdGpuLivePose lp = iter.livePoses[row.bodyId];
	const PxTransform& t0 = iter.bodiesCold[row.bodyId].startPose;
	outRArm = lp.q.rotate(row.localAnchor);
	return (lp.p + outRArm) - (t0.p + t0.q.rotate(row.localAnchor));
}

} // namespace avbdParticle

// Prepare compact AVBD particle-primitive contact rows directly from raw NP buffer
// (eliminates legacy dual 64-bit radix sorts and 96B velocity constraint blocks).
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticlePrepareContactsLaunch(
	const PxgParticleSystem* PX_RESTRICT particleSystems,
	const PxgParticlePrimitiveContact* PX_RESTRICT rawContacts,
	const PxU32* PX_RESTRICT rawContactCount,
	const PxgPrePrepDesc* PX_RESTRICT prePrepDesc,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxReal outerItersF)
{
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	if (!iter.particleContactRows || !rawContacts || !rawContactCount)
		return;

	const PxU32 numContacts = PxMin(*rawContactCount, iter.particleContactCapacity);
	if (numContacts == 0u)
		return;

	const PxReal dt = sharedDesc->dt;
	const PxReal invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxU32* PX_RESTRICT solverBodyIndices = prePrepDesc ? prePrepDesc->solverBodyIndices : NULL;

	for (PxU32 i = tid; i < numContacts; i += stride)
	{
		AvbdGpuParticleContactRow row = {};
		const PxgParticlePrimitiveContact c = rawContacts[i];

		const PxU32 particleSysId = PxGetParticleSystemId(c.particleId);
		const PxU32 particleIdx = PxGetParticleIndex(c.particleId);
		const PxgParticleSystem& ps = particleSystems[particleSysId];

		if (particleIdx >= ps.mCommonData.mNumParticles)
		{
			iter.particleContactRows[i] = row;
			continue;
		}

		const float4 origPos4 = ps.mSortedOriginPos_InvMass[particleIdx];
		const PxReal invMassP = origPos4.w;
		if (!(invMassP > 0.0f))
		{
			iter.particleContactRows[i] = row;
			continue;
		}

		const PxVec3 nOut(c.normal_pen.x, c.normal_pen.y, c.normal_pen.z);
		const PxReal nLenSq = nOut.magnitudeSquared();
		const PxReal g0 = c.normal_pen.w;
		if (!(nLenSq > 0.25f) || !nOut.isFinite() || !PxIsFinite(g0))
		{
			iter.particleContactRows[i] = row;
			continue;
		}
		const PxVec3 nUnit = nOut * rsqrtf(nLenSq);

		const PxNodeIndex rigidId = reinterpret_cast<const PxNodeIndex&>(c.rigidId);
		PxU32 bodyId = 0u;
		bool validBody = true;
		if (rigidId.isArticulation())
		{
			if (!iter.useFeatherstoneCoupling || !iter.artiCoreDesc || !iter.artiLinkBase)
			{
				validBody = false;
			}
			else
			{
				const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[rigidId.index()].articulationRemapId;
				if (artiRemapId >= iter.totalArticulationCapacity)
				{
					validBody = false;
				}
				else
				{
					const PxU32 base = iter.artiLinkBase[artiRemapId];
					if (base == 0xFFFFFFFFu)
						validBody = false;
					else
						bodyId = base + rigidId.articulationLinkId();
				}
			}
		}
		else if (!rigidId.isStaticBody())
		{
			if (solverBodyIndices)
				bodyId = solverBodyIndices[rigidId.index()];
			else
				validBody = false;
		}

		if (!validBody || (bodyId != 0u && bodyId >= iter.totalBodies))
		{
			iter.particleContactRows[i] = row;
			continue;
		}

		const PxU32 phase = ps.mSortedPhaseArray[particleIdx];
		const PxU32 group = PxGetGroup(phase);
		const PxU32 mi = ps.mPhaseGroupToMaterialHandle[group];
		const PxsParticleMaterialData& mat = getParticleMaterial<PxsParticleMaterialData>(
			ps.mParticleMaterials, mi, ps.mParticleMaterialStride);

		const PxVec3 pOrig(origPos4.x, origPos4.y, origPos4.z);
		const PxVec3 pSurf = pOrig - nUnit * g0;

		PxVec3 localAnchor(0.0f);
		bool isDyn = false;
		if (bodyId != 0u && iter.bodiesCold && iter.livePoses)
		{
			const PxTransform& t0 = iter.bodiesCold[bodyId].startPose;
			localAnchor = t0.q.rotateInv(pSurf - t0.p);
			isDyn = (iter.livePoses[bodyId].isDynamic != 0u);
		}

		const PxReal massP = 1.0f / invMassP;
		const PxReal boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
			? iter.particleBoundaryStiffnessScale : 200.0f;
		// Exact substepped Schur-eliminated particle added-mass stiffness for dynamic rigid/RC contacts:
		// Particle substep tau = h / N imparts impulse J = (m_p / tau) * d = (N * m_p / h) * d,
		// corresponding to full-step AVBD force F = J / h = (N * m_p / h^2) * d = rho_sub * d.
		// With interpolated rigid displacement alpha_k * u_B, dF/du_B = -alpha_k * rho_sub = -(k+1) * m_p / h^2,
		// giving exact 1-substep momentum conservation and exact Archimedes buoyancy.
		const PxReal rho = isDyn
			? (outerItersF * massP * invH2)
			: (boundaryScale * massP * invH2);

		row.normal = nUnit;
		row.gap = g0;
		row.localAnchor = localAnchor;
		row.rho = rho;
		row.dual = PxVec3(0.0f);
		row.friction = PxMax(0.0f, mat.friction);
		row.bodyId = bodyId;
		row.particleIdx = particleIdx;
		const PxU32 rowFlags = eAVBD_PARTICLE_CONTACT_ACTIVE | (isDyn ? eAVBD_PARTICLE_CONTACT_DYNAMIC_RIGID : 0u);
		row.sysAndFlags = (particleSysId << 4) | (rowFlags & 0xFu);
		row.invMassP = invMassP;

		if (isDyn)
		{
			if (iter.particleDynContactCounter)
				atomicAdd(iter.particleDynContactCounter, 1u);
			if (iter.particleRigidWrenches && bodyId < iter.totalBodies)
			{
				atomicAdd(&iter.particleRigidWrenches[bodyId].count, 1u);
				// Accumulate total touching fluid stiffness sum(m_p / h^2) in h[0] prior to
				// Featherstone init so static/rigid contacts on bodyId condition their penalty
				// against the coupled fluid added-mass stiffness.
				atomicAdd(&iter.particleRigidWrenches[bodyId].h[0], rho);
			}
		}

		iter.particleContactRows[i] = row;
	}
}

// Reset per-body aggregated particle-fluid wrenches and snapshot current live rigid poses
// before accumulating wrenches for the current unified outer iteration.
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleResetWrenchesLaunch(
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.particleRigidWrenches)
		return;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	if (tid == 0u && iter.particleDynContactCounter)
		*iter.particleDynContactCounter = 0u;
	for (PxU32 b = tid; b < iter.totalBodies; b += stride)
	{
		AvbdGpuParticleRigidWrench& w = iter.particleRigidWrenches[b];
		#pragma unroll
		for (int k = 0; k < 21; ++k)
			w.h[k] = 0.0f;
		#pragma unroll
		for (int k = 0; k < 6; ++k)
			w.rhs[k] = 0.0f;
		w.count = 0u;
		if (iter.livePoses)
		{
			const AvbdGpuLivePose lp = iter.livePoses[b];
			w.refP = lp.p;
			w.refQ = lp.q;
		}
	}
}

// Accumulate exact 6x6 Hessian & 6x1 wrench from all active dynamic-rigid/RC particle contacts
// into per-body AvbdGpuParticleRigidWrench using warp-uniform butterfly reduction to cut atomic traffic.
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleAccumRigidWrenchLaunch(
	const PxgParticleSystem* PX_RESTRICT particleSystems,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxReal timeAlpha)
{
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.particleContactRows || !iter.particleContactCount || !iter.particleRigidWrenches)
		return;

	const PxU32 numContacts = PxMin(*iter.particleContactCount, iter.particleContactCapacity);
	if (numContacts == 0u)
		return;

	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 lane = threadIdx.x & 31u;

	const PxU32 alignedEnd = (numContacts + 31u) & ~31u;
	for (PxU32 i = tid; i < alignedEnd; i += stride)
	{
		PxU32 bodyId = PX_MAX_U32;
		PxReal hLoc[21] = {};
		PxReal rhsLoc[6] = {};
		PxU32 cntLoc = 0u;

		if (i < numContacts)
		{
			const AvbdGpuParticleContactRow& row = iter.particleContactRows[i];
			const PxU32 want = eAVBD_PARTICLE_CONTACT_ACTIVE | eAVBD_PARTICLE_CONTACT_DYNAMIC_RIGID;
			if ((row.flags() & want) == want && row.bodyId > 0u && row.bodyId < iter.totalBodies)
			{
				const PxgParticleSystem& ps = particleSystems[row.particleSysId()];
				const float4 dp4 = ps.mSortedDeltaP[row.particleIdx];
				const PxVec3 dp(dp4.x, dp4.y, dp4.z);

				PxVec3 rArm;
				const PxVec3 rigidDisp = avbdParticle::evalRigidDisp(iter, row, rArm);
				const PxVec3 delta = dp - rigidDisp * timeAlpha;

				const PxReal rhoT = row.rho * (1.0f / Dy::AVBD_CONTACT_CONDITIONING);
				const softCoupling::ContactEval ev = softCoupling::evalContactLaw(
					row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);

				if (ev.sn > 0.0f || ev.force.magnitudeSquared() > 0.0f)
				{
					bodyId = row.bodyId;
					cntLoc = 1u;
					const PxVec3 tau = rArm.cross(ev.force);
					rhsLoc[0] = ev.force.x;
					rhsLoc[1] = ev.force.y;
					rhsLoc[2] = ev.force.z;
					rhsLoc[3] = tau.x;
					rhsLoc[4] = tau.y;
					rhsLoc[5] = tau.z;

					if (ev.sn > 0.0f)
						softCoupling::accumAxisHessian6(hLoc, row.normal, rArm, ev.sn * timeAlpha);
					const PxReal k0 = ev.stick ? ev.st0 : ev.st1;
					if (k0 > 0.0f)
						softCoupling::accumAxisHessian6(hLoc, ev.tAxis0, rArm, k0 * timeAlpha);
					if (ev.st1 > 0.0f)
						softCoupling::accumAxisHessian6(hLoc, ev.tAxis1, rArm, ev.st1 * timeAlpha);
				}
			}
		}

		// Fast path: if all 32 lanes hit the exact same dynamic body, warp-reduce all 27 floats in registers!
		const unsigned sameMask = __match_any_sync(0xffffffffu, bodyId);
		if (sameMask == 0xffffffffu && bodyId != PX_MAX_U32)
		{
			#pragma unroll
			for (int off = 16; off > 0; off >>= 1)
			{
				#pragma unroll
				for (int k = 0; k < 21; ++k)
					hLoc[k] += __shfl_down_sync(0xffffffffu, hLoc[k], off);
				#pragma unroll
				for (int k = 0; k < 6; ++k)
					rhsLoc[k] += __shfl_down_sync(0xffffffffu, rhsLoc[k], off);
				cntLoc += __shfl_down_sync(0xffffffffu, cntLoc, off);
			}
			if (lane == 0u)
			{
				AvbdGpuParticleRigidWrench& dst = iter.particleRigidWrenches[bodyId];
				#pragma unroll
				for (int k = 0; k < 21; ++k)
					if (hLoc[k] != 0.0f) atomicAdd(&dst.h[k], hLoc[k]);
				#pragma unroll
				for (int k = 0; k < 6; ++k)
					if (rhsLoc[k] != 0.0f) atomicAdd(&dst.rhs[k], rhsLoc[k]);
				atomicAdd(&dst.count, cntLoc);
			}
		}
		else if (cntLoc != 0u)
		{
			AvbdGpuParticleRigidWrench& dst = iter.particleRigidWrenches[bodyId];
			#pragma unroll
			for (int k = 0; k < 21; ++k)
				if (hLoc[k] != 0.0f) atomicAdd(&dst.h[k], hLoc[k]);
			#pragma unroll
			for (int k = 0; k < 6; ++k)
				if (rhsLoc[k] != 0.0f) atomicAdd(&dst.rhs[k], rhsLoc[k]);
			atomicAdd(&dst.count, cntLoc);
		}
	}
}

// Project particles against all primitive contacts (static, kinematic, dynamic rigid, articulation)
// using exact Schur-consistent AL dual update (for dynamic rigid/RC contacts) + bounce-free
// stiff MM boundary projection on the particle side.
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleProjectContactsLaunch(
	PxgParticleSystem* PX_RESTRICT particleSystems,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxReal timeAlpha,
	const PxReal invOuterIters)
{
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.particleContactRows || !iter.particleContactCount)
		return;

	const PxU32 numContacts = PxMin(*iter.particleContactCount, iter.particleContactCapacity);
	if (numContacts == 0u)
		return;

	const PxReal dt = sharedDesc->dt;
	const PxReal invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxReal subDt = dt * invOuterIters;

	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 i = tid; i < numContacts; i += stride)
	{
		AvbdGpuParticleContactRow& row = iter.particleContactRows[i];
		const PxU32 rFlags = row.flags();
		if (!(rFlags & eAVBD_PARTICLE_CONTACT_ACTIVE))
			continue;

		PxgParticleSystem& ps = particleSystems[row.particleSysId()];
		const PxU32 pIdx = row.particleIdx;
		const float4 dp4 = ps.mSortedDeltaP[pIdx];
		const PxVec3 dp(dp4.x, dp4.y, dp4.z);

		PxVec3 rArm;
		const PxVec3 rigidDisp = avbdParticle::evalRigidDisp(iter, row, rArm);
		const PxVec3 delta = dp - rigidDisp * timeAlpha;

		// For dynamic rigid/RC contacts, accumulate exact Newton's 3rd law impulse into row.dual
		// at the post-rigid / pre-particle-projection state using exact substep Schur stiffness row.rho = N * m_p / h^2.
		// Then project the particle cleanly out of the rigid/static body with zero residual penetration,
		// using substep tangential slip (v_p * subDt - rigidDisp / N) and exact 1x Coulomb friction cap.
		const PxReal massP = (row.invMassP > 0.0f) ? (1.0f / row.invMassP) : 0.0f;
		const PxReal physRho = massP * invH2;
		if (rFlags & eAVBD_PARTICLE_CONTACT_DYNAMIC_RIGID)
		{
			const PxReal rhoT = row.rho * (1.0f / Dy::AVBD_CONTACT_CONDITIONING);
			const softCoupling::ContactEval evDual = softCoupling::evalContactLaw(
				row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);
			row.dual = evDual.force;
		}
		const float4 v4 = ps.mSortedVelocities[pIdx];
		const PxVec3 subRel = PxVec3(v4.x, v4.y, v4.z) * subDt - rigidDisp * invOuterIters;
		const PxVec3 subSlip = subRel - row.normal * subRel.dot(row.normal);
		const PxVec3 deltaProj = row.normal * delta.dot(row.normal) + subSlip;

		const PxReal boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
			? iter.particleBoundaryStiffnessScale : 200.0f;
		const PxReal projRho = boundaryScale * physRho;
		const PxReal projFric = (projRho > 0.0f) ? (row.friction * (physRho / projRho)) : 0.0f;

		const softCoupling::ContactEval ev = softCoupling::evalContactLaw(
			row.normal, row.gap, projRho, projRho, projFric, PxVec3(0.0f), deltaProj);

		// Force applied by obstacle ON particle is -ev.force (since ev.force.dot(n) <= 0 pushes rigid along -n).
		const PxVec3 fParticle = -ev.force;
		PxVec3 diagH(0.0f);
		if (ev.sn > 0.0f)
			diagH += avbdParticle::mmDiagMajorizer(row.normal, ev.sn);
		// Convex MM majorizer along both tangent axes: use st1 = rhoT*(cap/len) along sliding
		// direction tAxis0 so tangential friction can never overshoot or reverse slip without line search.
		const PxReal k0 = ev.stick ? ev.st0 : ev.st1;
		if (k0 > 0.0f)
			diagH += avbdParticle::mmDiagMajorizer(ev.tAxis0, k0);
		if (ev.st1 > 0.0f)
			diagH += avbdParticle::mmDiagMajorizer(ev.tAxis1, ev.st1);

		if (diagH.x > 0.0f || diagH.y > 0.0f || diagH.z > 0.0f)
		{
			float4* PX_RESTRICT forceAccum = reinterpret_cast<float4*>(ps.mAccumDeltaP);
			float4* PX_RESTRICT hessAccum = reinterpret_cast<float4*>(ps.mDelta);
			atomicAdd(&forceAccum[pIdx].x, fParticle.x);
			atomicAdd(&forceAccum[pIdx].y, fParticle.y);
			atomicAdd(&forceAccum[pIdx].z, fParticle.z);
			atomicAdd(&forceAccum[pIdx].w, 1.0f);
			atomicAdd(&hessAccum[pIdx].x, diagH.x);
			atomicAdd(&hessAccum[pIdx].y, diagH.y);
			atomicAdd(&hessAccum[pIdx].z, diagH.z);
			// Split-impulse budget on substep 0 for deep non-CCD tunneling (|row.gap| > 0.20 * restOffset):
			// normal shallow contacts keep full substep velocity transfer (splashes & sinking), while deep
			// overlaps recover position 100% cleanly without Baumgarte velocity spikes (e.g. MultiMat).
			if (timeAlpha <= invOuterIters * 1.5f)
			{
				const PxReal splitFrac = (iter.particleSplitImpulseThreshold >= 0.0f)
					? iter.particleSplitImpulseThreshold : 0.20f;
				const PxReal excessPen = -row.gap - splitFrac * ps.mData.mRestOffset;
				if (excessPen > 0.0f)
					atomicAdd(&hessAccum[pIdx].w, excessPen);
			}
		}
	}
}

// Apply accumulated particle-primitive AVBD forces with exact MM diagonal inertia + contact Hessian.
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleApplyContactsLaunch(
	PxgParticleSystem* PX_RESTRICT particleSystems,
	const PxU32* PX_RESTRICT activeParticleSystems,
	const PxgSolverSharedDescBase* PX_RESTRICT sharedDesc,
	const PxReal invOuterIters)
{
	__shared__ __align__(16) PxU8 particleSystemMemory[sizeof(PxgParticleSystem)];
	PxgParticleSystem& shParticleSystem = *(reinterpret_cast<PxgParticleSystem*>(particleSystemMemory));

	const PxU32 particleId = activeParticleSystems[blockIdx.y];
	const PxU32* sIterData = reinterpret_cast<const PxU32*>(&particleSystems[particleId]);
	PxU32* dIterData = reinterpret_cast<PxU32*>(particleSystemMemory);
	const PxU32 numWords = PxU32(sizeof(PxgParticleSystem) / sizeof(PxU32));
	for (PxU32 w = threadIdx.x; w < numWords; w += blockDim.x)
		dIterData[w] = sIterData[w];
	__syncthreads();

	const PxU32 numParticles = shParticleSystem.mCommonData.mNumParticles;
	const PxU32 p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= numParticles)
		return;

	float4* PX_RESTRICT forceAccum = reinterpret_cast<float4*>(shParticleSystem.mAccumDeltaP);
	const float4 f4 = forceAccum[p];
	if (f4.w == 0.0f)
		return;

	float4* PX_RESTRICT hessAccum = reinterpret_cast<float4*>(shParticleSystem.mDelta);
	const float4 h4 = hessAccum[p];

	float4* PX_RESTRICT sortedPos = shParticleSystem.mSortedPositions_InvMass;
	float4* PX_RESTRICT sortedDp = shParticleSystem.mSortedDeltaP;
	float4* PX_RESTRICT sortedVel = shParticleSystem.mSortedVelocities;
	const float4 pos4 = sortedPos[p];
	if (pos4.w > 0.0f)
	{
		const PxReal dt = sharedDesc->dt;
		const PxReal massInvH2 = (dt > 0.0f) ? (1.0f / (pos4.w * dt * dt)) : 0.0f;
		const PxReal dx = f4.x / (massInvH2 + h4.x);
		const PxReal dy = f4.y / (massInvH2 + h4.y);
		const PxReal dz = f4.z / (massInvH2 + h4.z);

		const float4 dp4 = sortedDp[p];
		sortedPos[p] = make_float4(pos4.x + dx, pos4.y + dy, pos4.z + dz, pos4.w);
		sortedDp[p] = make_float4(dp4.x + dx, dp4.y + dy, dp4.z + dz, dp4.w);

		const PxReal subDt = dt * invOuterIters;
		const PxReal invSubDt = (subDt > 0.0f) ? (1.0f / subDt) : 0.0f;
		const PxVec3 dPos(dx, dy, dz);
		PxVec3 dVel = dPos * invSubDt;
		if (h4.w > 0.0f)
		{
			const PxReal dLenSq = dPos.magnitudeSquared();
			if (dLenSq > 1.0e-12f)
			{
				const PxReal dLen = PxSqrt(dLenSq);
				const PxReal depLen = PxMin(dLen, h4.w);
				const PxReal dynLen = dLen - depLen;
				dVel = dPos * ((dynLen * invSubDt) / dLen);
			}
			else
			{
				dVel = PxVec3(0.0f);
			}
		}

		const float4 v4 = sortedVel[p];
		PxVec3 vNew(v4.x + dVel.x, v4.y + dVel.y, v4.z + dVel.z);
		const PxReal maxVel = shParticleSystem.mData.mMaxVelocity;
		if (maxVel < 1.0e15f)
		{
			const PxReal vNewSq = vNew.magnitudeSquared();
			if (vNewSq > maxVel * maxVel)
				vNew *= (maxVel * rsqrtf(vNewSq));
		}
		sortedVel[p] = make_float4(vNew.x, vNew.y, vNew.z, pos4.w);
	}

	forceAccum[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
	hessAccum[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// ============================================================================
// Phase 3: Unified GPU AVBD Particle <-> Cloth & SoftBody Primal-Dual Coupling
// Exact Schur-eliminated added-mass stiffness (rho = m_p / h^2), O(1) per-FEM-vertex
// gradient + symmetric 3x3 PSD Hessian aggregation into cloth V-cycle/GS and volume GS,
// and shared SPD diagonal MM particle projection with rigid contacts.
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleFemPrepareLaunch(
	const AvbdGpuParticleFemDesc* PX_RESTRICT descPtr,
	const PxgSolverSharedDescBase* PX_RESTRICT sharedDesc,
	const PxReal outerItersF)
{
	const AvbdGpuParticleFemDesc desc = *descPtr;
	if (!desc.rows || !desc.rowCount || !desc.particleSystems)
		return;

	const PxReal dt = sharedDesc->dt;
	const PxReal invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	// 1) Compile raw particle-cloth narrowphase contacts.
	if (desc.cloths && desc.clothTables && desc.clothSlotToActive && desc.activeClothVertOffsets &&
		desc.clothContactCount && desc.clothContactInfos && desc.clothNormalPens && desc.clothBarycentrics)
	{
		const PxU32 nbContacts = PxMin(*desc.clothContactCount, desc.clothContactCapacity);
		for (PxU32 i = tid; i < nbContacts; i += stride)
		{
			const PxgFemOtherContactInfo info = desc.clothContactInfos[i];
			const PxU32 pSysId = PxGetParticleSystemId(info.pairInd0);
			const PxU32 pIdx = PxGetParticleIndex(info.pairInd0);
			if (pSysId >= desc.nbTotalParticleSystems)
				continue;
			const PxgParticleSystem& ps = desc.particleSystems[pSysId];
			if (pIdx >= ps.mCommonData.mNumParticles)
				continue;

			const float4 pNp4 = ps.mSortedPositions_InvMass[pIdx];
			if (!(pNp4.w > 0.0f))
				continue;
			const float4 p04 = ps.mSortedOriginPos_InvMass[pIdx];

			const PxU32 pair1 = PxU32(info.pairInd1);
			const PxU32 cSlot = PxGetClothId(pair1);
			const PxU32 triIdx = PxGetClothElementIndex(pair1);
			if (cSlot >= desc.numClothSlots)
				continue;
			const PxU32 actCloth = desc.clothSlotToActive[cSlot];
			if (actCloth >= desc.nbActiveCloths)
				continue;

			const PxgFEMCloth& cl = desc.cloths[cSlot];
			if (triIdx >= cl.mNbTriangles)
				continue;
			const uint4 tri = cl.mTriangleVertexIndices[triIdx];
			if (PxMax(tri.x, PxMax(tri.y, tri.z)) >= cl.mNbVerts)
				continue;

			const float4 np4 = desc.clothNormalPens[i];
			// clothParticleCollision stores normal_pen.xyz = -n where n = (p - closestPt)/|...|,
			// so nOut = -normal_pen.xyz points outward from cloth toward particle.
			PxVec3 nOut(-np4.x, -np4.y, -np4.z);
			if (!nOut.isFinite() || !(nOut.normalize() > 1.0e-6f) || !PxIsFinite(np4.w))
				continue;

			const float4 bary = desc.clothBarycentrics[i];
			const PxReal rawW[3] = { bary.x, bary.y, bary.z };
			const PxU32 triIds[3] = { tri.x, tri.y, tri.z };
			PxU32 nodes[4] = { 0u, 0u, 0u, 0u };
			PxReal wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			PxU32 arity = 0u;
			PxReal wSum = 0.0f;
			for (PxU32 k = 0u; k < 3u; ++k)
			{
				if (PxIsFinite(rawW[k]) && rawW[k] > 1.0e-5f)
				{
					nodes[arity] = triIds[k];
					wts[arity] = rawW[k];
					wSum += rawW[k];
					++arity;
				}
			}
			if (arity == 0u || !(wSum > 1.0e-4f))
				continue;

			const PxReal invSum = 1.0f / wSum;
			PxVec3 qNp(0.0f);
			for (PxU32 k = 0u; k < arity; ++k)
			{
				wts[k] *= invSum;
				const float4 v4 = cl.mPosition_InvMass[nodes[k]];
				qNp += PxVec3(v4.x, v4.y, v4.z) * wts[k];
			}

			const PxVec3 pNp(pNp4.x, pNp4.y, pNp4.z);
			const PxVec3 p0(p04.x, p04.y, p04.z);
			const PxReal gapBase = np4.w - (pNp - qNp).dot(nOut);
			const PxReal g0 = gapBase + (p0 - qNp).dot(nOut);
			if (!PxIsFinite(g0))
				continue;

			const PxU32 phase = ps.mSortedPhaseArray[pIdx];
			const PxU32 group = PxGetGroup(phase);
			const PxU32 mi = ps.mPhaseGroupToMaterialHandle[group];
			const PxsParticleMaterialData& psMat = getParticleMaterial<PxsParticleMaterialData>(
				ps.mParticleMaterials, mi, ps.mParticleMaterialStride);
			PxReal clothFric = 0.0f;
			if (desc.clothMaterials && desc.clothMaterialCount > 0u && cl.mMaterialIndices)
			{
				const PxU32 cm = cl.mMaterialIndices[triIdx];
				if (cm < desc.clothMaterialCount)
					clothFric = desc.clothMaterials[cm].dynamicFriction;
			}

			const PxU32 rIdx = atomicAdd(desc.rowCount, 1u);
			if (rIdx >= desc.rowCapacity)
				continue;

			const PxReal massP = 1.0f / pNp4.w;
			const PxReal rho = outerItersF * massP * invH2;
			AvbdGpuParticleFemContactRow row = {};
			row.normal = nOut;
			row.gap = g0;
			row.dual = PxVec3(0.0f);
			row.rho = rho;
			for (PxU32 k = 0u; k < 3u; ++k)
				row.weights[k] = wts[k];
			for (PxU32 k = 0u; k < 4u; ++k)
				row.nodes[k] = nodes[k];
			row.particleIdx = pIdx;
			row.femVertBase = desc.activeClothVertOffsets[actCloth];
			row.sysAndSlot = (pSysId << 16) | (cSlot & 0xFFFFu);
			row.friction = 0.5f * (PxMax(0.0f, psMat.friction) + PxMax(0.0f, clothFric));
			row.arityAndFlags = (arity & 7u) | (eAVBD_PFEM_ACTIVE << 4);
			desc.rows[rIdx] = row;

			// Force compact cloth into the unified 4-iteration loop instead of standalone pre-solve.
			if (desc.clothTables[actCloth].femAttachCount)
				atomicAdd(desc.clothTables[actCloth].femAttachCount, 1u);
		}
	}

	// 2) Compile raw particle-softbody narrowphase contacts (already remapped to simulation tetrahedra).
	if (desc.softBodies && desc.volPool && desc.volPool->nbActiveActors > 0u && desc.volPool->slotToActive &&
		desc.volContactCount && desc.volContactInfos && desc.volNormalPens && desc.volBarycentrics)
	{
		const AvbdGlobalVolumePool& vp = *desc.volPool;
		const PxU32 nbContacts = PxMin(*desc.volContactCount, desc.volContactCapacity);
		for (PxU32 i = tid; i < nbContacts; i += stride)
		{
			const PxgFemOtherContactInfo info = desc.volContactInfos[i];
			const PxU32 pSysId = PxGetParticleSystemId(info.pairInd0);
			const PxU32 pIdx = PxGetParticleIndex(info.pairInd0);
			if (pSysId >= desc.nbTotalParticleSystems)
				continue;
			const PxgParticleSystem& ps = desc.particleSystems[pSysId];
			if (pIdx >= ps.mCommonData.mNumParticles)
				continue;

			const float4 pNp4 = ps.mSortedPositions_InvMass[pIdx];
			if (!(pNp4.w > 0.0f))
				continue;
			const float4 p04 = ps.mSortedOriginPos_InvMass[pIdx];

			const PxU32 pair1 = PxU32(info.pairInd1);
			const PxU32 sbSlot = PxGetSoftBodyId(pair1);
			const PxU32 simTetIdx = PxGetSoftBodyElementIndex(pair1);
			if (sbSlot >= vp.numSoftBodySlots || simTetIdx == PX_MAX_NB_DEFORMABLE_VOLUME_TET)
				continue;
			const PxU32 actVol = vp.slotToActive[sbSlot];
			if (actVol >= vp.nbActiveActors)
				continue;
			const AvbdVolumeActorDesc& act = vp.actors[actVol];
			if (simTetIdx >= act.tetCount)
				continue;

			const Dy::AvbdNodalVolumeElement& elem = vp.elements[act.tetBase + simTetIdx];
			const PxgSoftBody& sb = desc.softBodies[sbSlot];

			const float4 np4 = desc.volNormalPens[i];
			// sbParticleCollision stores n = -(p - closestP) pointing particle -> softbody,
			// so nOut = -normal_pen.xyz points outward from softbody toward particle.
			PxVec3 nOut(-np4.x, -np4.y, -np4.z);
			if (!nOut.isFinite() || !(nOut.normalize() > 1.0e-6f) || !PxIsFinite(np4.w))
				continue;

			const float4 bary = desc.volBarycentrics[i];
			const PxReal rawW[4] = { bary.x, bary.y, bary.z, bary.w };
			PxU32 nodes[4] = { 0u, 0u, 0u, 0u };
			PxReal wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			PxU32 arity = 0u;
			PxReal wSum = 0.0f;
			for (PxU32 k = 0u; k < 4u; ++k)
			{
				if (PxIsFinite(rawW[k]) && rawW[k] > 1.0e-5f)
				{
					nodes[arity] = elem.nodes[k];
					wts[arity] = rawW[k];
					wSum += rawW[k];
					++arity;
				}
			}
			if (arity == 0u || !(wSum > 1.0e-4f))
				continue;

			const PxReal invSum = 1.0f / wSum;
			PxVec3 qNp(0.0f);
			for (PxU32 k = 0u; k < arity; ++k)
			{
				wts[k] *= invSum;
				const PxU32 localV = nodes[k] - act.vertexBase;
				const float4 v4 = sb.mSimPosition_InvMass[localV];
				qNp += PxVec3(v4.x, v4.y, v4.z) * wts[k];
			}

			const PxVec3 pNp(pNp4.x, pNp4.y, pNp4.z);
			const PxVec3 p0(p04.x, p04.y, p04.z);
			const PxReal gapBase = np4.w - (pNp - qNp).dot(nOut);
			const PxReal g0 = gapBase + (p0 - qNp).dot(nOut);
			if (!PxIsFinite(g0))
				continue;

			const PxU32 phase = ps.mSortedPhaseArray[pIdx];
			const PxU32 group = PxGetGroup(phase);
			const PxU32 mi = ps.mPhaseGroupToMaterialHandle[group];
			const PxsParticleMaterialData& psMat = getParticleMaterial<PxsParticleMaterialData>(
				ps.mParticleMaterials, mi, ps.mParticleMaterialStride);
			PxReal volFric = 0.0f;
			if (desc.volMaterials && desc.volMaterialCount > 0u && sb.mMaterialIndices)
			{
				const PxU32 vm = sb.mMaterialIndices[simTetIdx];
				if (vm < desc.volMaterialCount)
					volFric = desc.volMaterials[vm].dynamicFriction;
			}

			const PxU32 rIdx = atomicAdd(desc.rowCount, 1u);
			if (rIdx >= desc.rowCapacity)
				continue;

			const PxReal massP = 1.0f / pNp4.w;
			const PxReal rho = outerItersF * massP * invH2;
			AvbdGpuParticleFemContactRow row = {};
			row.normal = nOut;
			row.gap = g0;
			row.dual = PxVec3(0.0f);
			row.rho = rho;
			for (PxU32 k = 0u; k < 3u; ++k)
				row.weights[k] = wts[k];
			for (PxU32 k = 0u; k < 4u; ++k)
				row.nodes[k] = nodes[k];
			row.particleIdx = pIdx;
			row.femVertBase = desc.totalClothVerts;
			row.sysAndSlot = (pSysId << 16) | (actVol & 0xFFFFu);
			row.friction = 0.5f * (PxMax(0.0f, psMat.friction) + PxMax(0.0f, volFric));
			row.arityAndFlags = (arity & 7u) | ((eAVBD_PFEM_ACTIVE | eAVBD_PFEM_IS_VOLUME) << 4);
			desc.rows[rIdx] = row;
		}
	}
}

// Reset per-FEM-vertex aggregated particle loads and snapshot current FEM vertex positions
// as linearization references before cloth V-cycle/GS and volume GS primal solve.
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleFemResetLoadsLaunch(
	const AvbdGpuParticleFemDesc* PX_RESTRICT descPtr)
{
	const AvbdGpuParticleFemDesc desc = *descPtr;
	if (!desc.vertLoads)
		return;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 gv = tid; gv < desc.totalFemVerts; gv += stride)
	{
		PxVec3 refP(0.0f);
		if (gv < desc.totalClothVerts && desc.cloths && desc.activeClothVertOffsets && desc.activeClothSlots)
		{
			PxU32 lo = 0u, hi = desc.nbActiveCloths;
			while (lo + 1u < hi)
			{
				const PxU32 mid = (lo + hi) >> 1;
				if (desc.activeClothVertOffsets[mid] <= gv)
					lo = mid;
				else
					hi = mid;
			}
			const PxU32 cSlot = desc.activeClothSlots[lo];
			const PxU32 localV = gv - desc.activeClothVertOffsets[lo];
			const float4 p4 = desc.cloths[cSlot].mPosition_InvMass[localV];
			refP = PxVec3(p4.x, p4.y, p4.z);
		}
		else if (gv >= desc.totalClothVerts && desc.volPool)
		{
			const PxU32 volV = gv - desc.totalClothVerts;
			if (volV < desc.volPool->totalVerts)
				refP = desc.volPool->posCurr[volV];
		}

		AvbdGpuParticleFemVertLoad ld = {};
		ld.refX = refP.x;
		ld.refY = refP.y;
		ld.refZ = refP.z;
		desc.vertLoads[gv] = ld;
	}
}

// Accumulate exact particle-fluid contact gradient (-b_k * ev.force) and symmetric 3x3 PSD
// added-mass Hessian (b_k^2 * H_contact) onto FEM vertices before surface/volume primal solve.
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleFemAccumLoadsLaunch(
	const AvbdGpuParticleFemDesc* PX_RESTRICT descPtr,
	const PxReal timeAlpha)
{
	const AvbdGpuParticleFemDesc desc = *descPtr;
	if (!desc.rows || !desc.rowCount || !desc.particleSystems || !desc.vertLoads)
		return;

	const PxU32 numRows = PxMin(*desc.rowCount, desc.rowCapacity);
	if (numRows == 0u)
		return;

	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 i = tid; i < numRows; i += stride)
	{
		const AvbdGpuParticleFemContactRow& row = desc.rows[i];
		const PxU32 flags = row.arityAndFlags >> 4;
		if (!(flags & eAVBD_PFEM_ACTIVE))
			continue;
		const PxU32 arity = row.arityAndFlags & 7u;

		const PxgParticleSystem& ps = desc.particleSystems[row.particleSysId()];
		const PxU32 pIdx = row.particleIdx;
		const float4 p4 = ps.mSortedPositions_InvMass[pIdx];
		const float4 p04 = ps.mSortedOriginPos_InvMass[pIdx];
		const PxVec3 dpP(p4.x - p04.x, p4.y - p04.y, p4.z - p04.z);

		const bool isVol = (flags & eAVBD_PFEM_IS_VOLUME) != 0u;
		PxVec3 qDisp(0.0f);
		PxReal invMassV[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		if (isVol)
		{
			if (!desc.volPool)
				continue;
			const AvbdGlobalVolumePool& vp = *desc.volPool;
			for (PxU32 k = 0u; k < arity; ++k)
			{
				const PxU32 v = row.nodes[k];
				invMassV[k] = vp.invMass[v];
				qDisp += (vp.posCurr[v] - vp.posStart[v]) * row.weightAt(k);
			}
		}
		else
		{
			const PxU32 aSlot = row.actorSlot();
			const PxgFEMCloth& cl = desc.cloths[aSlot];
			const PxU32 actCloth = desc.clothSlotToActive[aSlot];
			const SurfaceTable& tab = desc.clothTables[actCloth];
			for (PxU32 k = 0u; k < arity; ++k)
			{
				const PxU32 v = row.nodes[k];
				const float4 v4 = cl.mPosition_InvMass[v];
				invMassV[k] = v4.w;
				qDisp += (PxVec3(v4.x, v4.y, v4.z) - tab.state[v].start) * row.weightAt(k);
			}
		}

		const PxVec3 delta = dpP - qDisp * timeAlpha;
		const PxReal rhoT = row.rho * (1.0f / Dy::AVBD_CONTACT_CONDITIONING);
		const softCoupling::ContactEval ev = softCoupling::evalContactLaw(
			row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);
		if (ev.sn == 0.0f && ev.force.magnitudeSquared() == 0.0f)
			continue;

		const PxMat33 hMat = softCoupling::contactHessian3(row.normal, ev);
		const PxReal h00 = hMat.column0.x, h01 = hMat.column0.y, h02 = hMat.column0.z;
		const PxReal h11 = hMat.column1.y, h12 = hMat.column1.z, h22 = hMat.column2.z;

		for (PxU32 k = 0u; k < arity; ++k)
		{
			if (!(invMassV[k] > 0.0f))
				continue;
			const PxU32 gv = row.femVertBase + row.nodes[k];
			if (gv >= desc.totalFemVerts)
				continue;
			const PxReal b = row.weightAt(k);
			const PxReal ab2 = timeAlpha * b * b;
			AvbdGpuParticleFemVertLoad& dst = desc.vertLoads[gv];
			// Gradient dU/dq_k = -b_k * ev.force, Hessian d^2U/dq_k^2 = alpha_k * b_k^2 * H_contact.
			atomicAdd(&dst.gx, -b * ev.force.x);
			atomicAdd(&dst.gy, -b * ev.force.y);
			atomicAdd(&dst.gz, -b * ev.force.z);
			atomicAdd(&dst.h00, ab2 * h00);
			atomicAdd(&dst.h01, ab2 * h01);
			atomicAdd(&dst.h02, ab2 * h02);
			atomicAdd(&dst.h11, ab2 * h11);
			atomicAdd(&dst.h12, ab2 * h12);
			atomicAdd(&dst.h22, ab2 * h22);
		}
	}
}

// Update AL dual force at post-FEM / pre-particle state (exact Schur stiffness rho = m_p / h^2)
// and project particles cleanly out of cloth/softbody into the shared (mAccumDeltaP, mDelta)
// buffers consumed by avbdGpuParticleApplyContactsLaunch alongside rigid/static contacts.
extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuParticleFemProjectLaunch(
	const AvbdGpuParticleFemDesc* PX_RESTRICT descPtr,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxReal timeAlpha,
	const PxReal invOuterIters)
{
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const AvbdGpuParticleFemDesc desc = *descPtr;
	if (!desc.rows || !desc.rowCount || !desc.particleSystems)
		return;

	const PxU32 numRows = PxMin(*desc.rowCount, desc.rowCapacity);
	if (numRows == 0u)
		return;

	const PxReal dt = sharedDesc->dt;
	const PxReal invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
	const PxReal subDt = dt * invOuterIters;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 i = tid; i < numRows; i += stride)
	{
		AvbdGpuParticleFemContactRow& row = desc.rows[i];
		const PxU32 flags = row.arityAndFlags >> 4;
		if (!(flags & eAVBD_PFEM_ACTIVE))
			continue;
		const PxU32 arity = row.arityAndFlags & 7u;

		PxgParticleSystem& ps = desc.particleSystems[row.particleSysId()];
		const PxU32 pIdx = row.particleIdx;
		const float4 p4 = ps.mSortedPositions_InvMass[pIdx];
		const float4 p04 = ps.mSortedOriginPos_InvMass[pIdx];
		const PxVec3 dpP(p4.x - p04.x, p4.y - p04.y, p4.z - p04.z);

		const bool isVol = (flags & eAVBD_PFEM_IS_VOLUME) != 0u;
		PxVec3 qDisp(0.0f);
		if (isVol)
		{
			if (!desc.volPool)
				continue;
			const AvbdGlobalVolumePool& vp = *desc.volPool;
			for (PxU32 k = 0u; k < arity; ++k)
			{
				const PxU32 v = row.nodes[k];
				qDisp += (vp.posCurr[v] - vp.posStart[v]) * row.weightAt(k);
			}
		}
		else
		{
			const PxU32 aSlot = row.actorSlot();
			const PxgFEMCloth& cl = desc.cloths[aSlot];
			const PxU32 actCloth = desc.clothSlotToActive[aSlot];
			const SurfaceTable& tab = desc.clothTables[actCloth];
			for (PxU32 k = 0u; k < arity; ++k)
			{
				const PxU32 v = row.nodes[k];
				const float4 v4 = cl.mPosition_InvMass[v];
				qDisp += (PxVec3(v4.x, v4.y, v4.z) - tab.state[v].start) * row.weightAt(k);
			}
		}

		const PxVec3 delta = dpP - qDisp * timeAlpha;

		// 1) Exact Newton's 3rd law AL dual update at substep Schur stiffness row.rho = N * m_p / h^2.
		const PxReal rhoT = row.rho * (1.0f / Dy::AVBD_CONTACT_CONDITIONING);
		const softCoupling::ContactEval evDual = softCoupling::evalContactLaw(
			row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);
		row.dual = evDual.force;

		// 2) Stiff non-penetrating particle projection with convex SPD MM diagonal majorizer,
		//    substep tangential slip, and exact 1x physical Coulomb friction cone.
		const float4 v4 = ps.mSortedVelocities[pIdx];
		const PxVec3 subRel = PxVec3(v4.x, v4.y, v4.z) * subDt - qDisp * invOuterIters;
		const PxVec3 subSlip = subRel - row.normal * subRel.dot(row.normal);
		const PxVec3 deltaProj = row.normal * delta.dot(row.normal) + subSlip;

		const PxReal massP = (p04.w > 0.0f) ? (1.0f / p04.w) : 0.0f;
		const PxReal physRho = massP * invH2;
		const PxReal boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
			? iter.particleBoundaryStiffnessScale : 200.0f;
		const PxReal projRho = boundaryScale * physRho;
		const PxReal projFric = (projRho > 0.0f) ? (row.friction * (physRho / projRho)) : 0.0f;
		const softCoupling::ContactEval ev = softCoupling::evalContactLaw(
			row.normal, row.gap, projRho, projRho, projFric, PxVec3(0.0f), deltaProj);

		const PxVec3 fParticle = -ev.force;
		PxVec3 diagH(0.0f);
		if (ev.sn > 0.0f)
			diagH += avbdParticle::mmDiagMajorizer(row.normal, ev.sn);
		const PxReal k0 = ev.stick ? ev.st0 : ev.st1;
		if (k0 > 0.0f)
			diagH += avbdParticle::mmDiagMajorizer(ev.tAxis0, k0);
		if (ev.st1 > 0.0f)
			diagH += avbdParticle::mmDiagMajorizer(ev.tAxis1, ev.st1);

		if (diagH.x > 0.0f || diagH.y > 0.0f || diagH.z > 0.0f)
		{
			float4* PX_RESTRICT forceAccum = reinterpret_cast<float4*>(ps.mAccumDeltaP);
			float4* PX_RESTRICT hessAccum = reinterpret_cast<float4*>(ps.mDelta);
			atomicAdd(&forceAccum[pIdx].x, fParticle.x);
			atomicAdd(&forceAccum[pIdx].y, fParticle.y);
			atomicAdd(&forceAccum[pIdx].z, fParticle.z);
			atomicAdd(&forceAccum[pIdx].w, 1.0f);
			atomicAdd(&hessAccum[pIdx].x, diagH.x);
			atomicAdd(&hessAccum[pIdx].y, diagH.y);
			atomicAdd(&hessAccum[pIdx].z, diagH.z);
			if (timeAlpha <= invOuterIters * 1.5f)
			{
				const PxReal splitFrac = (iter.particleSplitImpulseThreshold >= 0.0f)
					? iter.particleSplitImpulseThreshold : 0.20f;
				const PxReal excessPen = -row.gap - splitFrac * ps.mData.mRestOffset;
				if (excessPen > 0.0f)
					atomicAdd(&hessAccum[pIdx].w, excessPen);
			}
		}
	}
}

} // namespace physx

#endif
