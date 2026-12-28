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

// Included at the bottom of avbdSolver.cu.
//
// Embedded Havok/Newton-style ADMM / Block-GS coupling between GPU AVBD and
// PhysX native PxgArticulationCore (Featherstone), matching CPU Phase 1
// (DyAvbdFeatherstoneCoupling.inl) with zero per-iteration host syncs.

#ifndef PXG_AVBD_FEATHERSTONE_CUH
#define PXG_AVBD_FEATHERSTONE_CUH

namespace physx
{
namespace avbdFs
{

__device__ __noinline__ void jacobiEigen6x6(const double A[6][6], double evals[6], double Q[6][6])
{
	double D[6][6];
	for (PxU32 r = 0u; r < 6u; ++r)
	{
		for (PxU32 c = 0u; c < 6u; ++c)
		{
			D[r][c] = 0.5 * (A[r][c] + A[c][r]);
			Q[r][c] = (r == c) ? 1.0 : 0.0;
		}
	}
	for (PxU32 sweep = 0u; sweep < 32u; ++sweep)
	{
		double maxOff = 0.0;
		PxU32 p = 0u, q = 1u;
		for (PxU32 r = 0u; r < 6u; ++r)
		{
			for (PxU32 c = r + 1u; c < 6u; ++c)
			{
				const double v = fabs(D[r][c]);
				if (v > maxOff)
				{
					maxOff = v;
					p = r;
					q = c;
				}
			}
		}
		if (maxOff <= 1.0e-14)
			break;
		const double app = D[p][p], aqq = D[q][q], apq = D[p][q];
		const double tau = (aqq - app) / (2.0 * apq);
		const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
		                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
		const double cs = 1.0 / sqrt(1.0 + t * t);
		const double sn = t * cs;
		D[p][p] = app - t * apq;
		D[q][q] = aqq + t * apq;
		D[p][q] = D[q][p] = 0.0;
		for (PxU32 k = 0u; k < 6u; ++k)
		{
			if (k == p || k == q)
				continue;
			const double dkp = D[k][p], dkq = D[k][q];
			D[k][p] = D[p][k] = cs * dkp - sn * dkq;
			D[k][q] = D[q][k] = sn * dkp + cs * dkq;
		}
		for (PxU32 k = 0u; k < 6u; ++k)
		{
			const double qkp = Q[k][p], qkq = Q[k][q];
			Q[k][p] = cs * qkp - sn * qkq;
			Q[k][q] = sn * qkp + cs * qkq;
		}
	}
	for (PxU32 i = 0u; i < 6u; ++i)
		evals[i] = D[i][i];
}

__device__ __forceinline__ void refreshProxyMetric(
	AvbdGpuArtiProxy& proxy,
	AvbdGpuBodyPrimal& bp,
	AvbdGpuBodyCold& bc,
	PxReal invDt2)
{
	const PxReal scaleInvH2 = proxy.effScale * invDt2;
	for (PxU32 r = 0u; r < 6u; ++r)
	{
		for (PxU32 c = 0u; c < 6u; ++c)
			proxy.effMassInvH2[r][c] = proxy.baseEffMass[r][c] * scaleInvH2;
	}
	bp.massInvH2 = (proxy.effMassInvH2[0][0] + proxy.effMassInvH2[1][1] + proxy.effMassInvH2[2][2]) * (1.0f / 3.0f);
	bp.i00 = proxy.effMassInvH2[3][3];
	bp.i11 = proxy.effMassInvH2[4][4];
	bp.i22 = proxy.effMassInvH2[5][5];
	bp.i01 = proxy.effMassInvH2[3][4];
	bp.i02 = proxy.effMassInvH2[3][5];
	bp.i12 = proxy.effMassInvH2[4][5];

	const PxReal invScale = 1.0f / PxMax(proxy.effScale, 1.0e-3f);
	bc.invMass = proxy.baseInvMass * invScale;
	bc.invInertia = proxy.baseInvInertia * invScale;
}

__device__ __forceinline__ void readFsLinkVelocity(
	const PxgArticulationBlockLinkData& linkBlock,
	PxU32 lane,
	PxVec3& linVel,
	PxVec3& angVel, AvbdGpuCounters* counters)
{
	const Cm::UnAlignedSpatialVector mv = loadSpatialVector(linkBlock.mMotionVelocity, lane);
	angVel = mv.top;
	linVel = mv.bottom;
	if (!linVel.isFinite() || !angVel.isFinite())
	{
		atomicOr(&counters->invalid, PxU32(nativeJoint::numerical));
		linVel = angVel = PxVec3(0.0f);
	}
}

// One warp owns a tree. Each lane represents one world-space point-lock axis.
// Eliminate the two signed impulses together on their paths to the root. The
// reduced response is J M^-1 J^T, including the off-diagonal link responses.
// Accumulating q^T D^-1 q during elimination avoids a second tree traversal.
static constexpr PxU32 loopWidth = 30u;
static constexpr PxU32 warpMask = 0xffffffffu;

__device__ __forceinline__ void addLoopResponse(PxReal* row, PxReal left, PxReal right, PxU32 n)
{
	for (PxU32 i = 0; i < n; ++i)
		row[i] += left * __shfl_sync(warpMask, right, i);
}

__device__ __noinline__ void prepareLoopResponse(const IterativeSolveDataAvbd& iter,
	const nativeJoint::Program& jobs, PxU32 a, PxU32 jid, PxU32 n, PxReal* result)
{
	const PxU32 lane = threadIdx.x & 31u;
	const PxU32 slot = a & 31u;
	const PxgArticulationCoreDesc& desc = *iter.artiCoreDesc;
	const auto& block = desc.mArticulationBlocks[a >> 5];
	const auto* links = desc.mArticulationLinkBlocks + (a >> 5) * desc.mMaxLinksPerArticulation;
	const auto* dofs = desc.mArticulationDofBlocks + (a >> 5) * desc.mMaxDofsPerArticulation;
	const PxU32 root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
	const nativeJoint::Work& w = jobs.work[jid];
	const auto& j = jobs.pre->artiJointData[w.slot];
	const PxTransform pA = iter.bodiesCold[w.solver[0]].startPose;
	const PxTransform pB = iter.bodiesCold[w.solver[1]].startPose;
	const PxVec3 rA = pA.q.rotate(j.c2b[0].p), rB = pB.q.rotate(j.c2b[1].p);
	const PxU32 axis = lane % 3u;
	PxVec3 dir(0.f);
	dir[axis] = 1.f;
	const PxVec3 angA = rA.cross(dir), angB = dir.cross(rB);
	if (lane < n)
	{
		auto& jr = jobs.genRows[jid];
		jr.jLinA[axis] = dir;
		jr.jLinB[axis] = -dir;
		jr.jAngA[axis] = angA;
		jr.jAngB[axis] = angB;
		jr.C[axis] = ((pA.p - pB.p) + (rA - rB))[axis];
		jr.lambda[axis] = jr.rho[axis] = 0.f;
		jr.rowFlags[axis] = nativeJoint::eGEN_ROW_ACTIVE | nativeJoint::eGEN_ROW_OUTPUT_FORCE;
		if (!axis)
		{
			jr.numRows = 3u;
			jr.jointFlags = 0u;
			jr.body0WorldOffset = rA;
			jr.pointLocalA = j.c2b[0].p;
			jr.pointLocalB = j.c2b[1].p;
		}
	}

	using Spatial = Cm::UnAlignedSpatialVector;
	Spatial zA(dir, angA), zB(-dir, angB);
	PxU32 lA = w.solver[0] - root, lB = w.solver[1] - root;
	PxReal row[loopWidth] = {};
	for (PxU32 l = block.mNumLinks[slot] - 1u; l > 0u; --l)
	{
		const bool onA = l == lA, onB = l == lB;
		if (!__any_sync(warpMask, onA || onB))
			continue;
		const auto& link = links[l];
		Spatial z = onA ? zA : Spatial::Zero();
		if (onB) z += zB;
		const auto* d = dofs + link.mJointOffset[slot];
		const PxU32 count = link.mDofs[slot];
		PxReal q[3] = {};
		for (PxU32 k = 0; k < count; ++k)
			q[k] = loadSpatialVector(d[k].mWorldMotionMatrix, slot).innerProduct(z);
		for (PxU32 k = 0; k < count; ++k)
		{
			PxReal dq = d[k].mInvStIsT_x[slot] * q[0];
			if (count > 1u) dq += d[k].mInvStIsT_y[slot] * q[1];
			if (count > 2u) dq += d[k].mInvStIsT_z[slot] * q[2];
			addLoopResponse(row, dq, q[k], n);
			z += loadSpatialVector(d[k].mIsInvDW, slot) * (-q[k]);
		}
		z.bottom += PxVec3(link.mRw_x[slot], link.mRw_y[slot], link.mRw_z[slot]).cross(z.top);
		if (onA) { zA = z; lA = link.mParents[slot]; }
		if (onB) { zB = onA ? Spatial::Zero() : z; lB = link.mParents[slot]; }
	}
	if (!(block.mFlags[slot] & PxArticulationFlag::eFIX_BASE))
	{
		PxSpatialMatrix inv;
		loadSpatialMatrix(block.mInvSpatialArticulatedInertia, slot, inv);
		const Spatial z = zA + zB, dv = inv * z;
		for (PxU32 i = 0; i < 3u; ++i)
		{
			addLoopResponse(row, dv.bottom[i], z.top[i], n);
			addLoopResponse(row, dv.top[i], z.bottom[i], n);
		}
	}

	// In-place Gauss-Jordan on the regularized symmetric response. Redundant
	// axes (e.g. out of plane) must not receive an unbounded multiplier.
	PxReal scale = lane < n ? row[lane] : 0.f;
	for (int offset = 16; offset; offset >>= 1)
		scale = PxMax(scale, __shfl_xor_sync(warpMask, scale, offset));
	if (lane < n)
		row[lane] += PxMax(1.e-6f, scale * 1.e-5f);
	for (PxU32 k = 0; k < n; ++k)
	{
		const PxReal pivot = __shfl_sync(warpMask, row[k], k);
		if (!(pivot > 0.f) || !PxIsFinite(pivot))
		{
			if (!lane) atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
			return;
		}
		const PxReal f = row[k] / pivot;
		row[k] = lane == k ? 1.f : 0.f;
		for (PxU32 i = 0; i < n; ++i)
		{
			const PxReal v = __shfl_sync(warpMask, row[i], k);
			row[i] = lane == k ? v / pivot : row[i] - f * v;
		}
	}
	if (lane < n)
		for (PxU32 i = 0; i < n; ++i)
			result[i] = row[i];
}

// A contact within a looped tree must see the velocity generated by both
// endpoints. The diagonal is used only to scale the residual. The actual
// impulse response comes from the shared Featherstone flush.
__device__ __forceinline__ PxReal pointMobility(const AvbdGpuArtiProxy& p, const PxVec3& dir, const PxVec3& arm)
{
	if (!p.hasEffMass)
		return 0.f;
	const PxVec3 t = arm.cross(dir);
	const PxReal j[6] = {dir.x, dir.y, dir.z, t.x, t.y, t.z};
	PxReal w = 0.f;
	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		PxReal v = 0.f;
		#pragma unroll
		for (int k = 0; k < 6; ++k)
			v += p.respExact[i][k] * j[k];
		w += j[i] * v;
	}
	return PxMax(0.f, w);
}

__device__ __noinline__ void prepareSelfContact(const IterativeSolveDataAvbd& iter, PxU32 r)
{
	auto& row = iter.rowsPrimal[r];
	row.flags |= eAVBD_GPU_ROW_FS_SELF;
	atomicAdd(&iter.artiProxies[row.bodyA - iter.numRigidBodies].selfContactCount, 1u);
	atomicAdd(&iter.artiProxies[row.bodyB - iter.numRigidBodies].selfContactCount, 1u);
	// The matched history is a force, not yet an impulse in mMotionVelocity.
	// Seed only closed supports. Consume the seed exactly once on the first
	// harvest so subsequent deltas cannot double-apply the warm start.
	iter.duals[r].pad = iter.rowsCold[r].normalC0 <= 0.f ? -iter.duals[r].force.x : 0.f;
	iter.duals[r].force = PxVec3(0.f);
	iter.duals[r].stick = 0u;
	const auto& pA = iter.artiProxies[row.bodyA - iter.numRigidBodies];
	const auto& pB = iter.artiProxies[row.bodyB - iter.numRigidBodies];
	const PxQuat qA = iter.bodiesCold[row.bodyA].startPose.q, qB = iter.bodiesCold[row.bodyB].startPose.q;
	const PxVec3 axes[] = {row.n, row.t0, row.n.cross(row.t0)};
	for (int i = 0; i < 3; ++i)
	{
		const bool tangent = i && !(row.flags & eAVBD_GPU_ROW_SAME_ARMS);
		const PxVec3 a = qA.rotate(tangent ? row.tangentArmA : row.normalArmA);
		const PxVec3 b = qB.rotate(tangent ? row.tangentArmB : row.normalArmB);
		const PxReal w = pointMobility(pA, axes[i], a) + pointMobility(pB, axes[i], b);
		row.fsSelfMass[i] = w > 1.e-7f ? 1.f / w : 0.f;
	}
}

__device__ __noinline__ void solveSelfContact(const IterativeSolveDataAvbd& iter, PxU32 r, PxReal dt, PxReal invDt)
{
	const auto& row = iter.rowsPrimal[r];
	const PxU32 a = iter.artiLinkOwner[row.bodyA - iter.numRigidBodies] >> 16;
	const PxU32 root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
	const auto& desc = *iter.artiCoreDesc;
	const auto* links = desc.mArticulationLinkBlocks + (a >> 5) * desc.mMaxLinksPerArticulation;
	const auto vA = loadSpatialVector(links[row.bodyA - root].mMotionVelocity, a & 31u);
	const auto vB = loadSpatialVector(links[row.bodyB - root].mMotionVelocity, a & 31u);
	const PxQuat qA = iter.bodiesCold[row.bodyA].startPose.q, qB = iter.bodiesCold[row.bodyB].startPose.q;
	const PxVec3 dv = vA.bottom - vB.bottom;
	const PxVec3 vn = dv + vA.top.cross(qA.rotate(row.normalArmA)) - vB.top.cross(qB.rotate(row.normalArmB));
	const PxVec3 vt = (row.flags & eAVBD_GPU_ROW_SAME_ARMS) ? vn :
		dv + vA.top.cross(qA.rotate(row.tangentArmA)) - vB.top.cross(qB.rotate(row.tangentArmB));
	const PxReal gap = iter.rowsCold[r].normalC0;
	const PxReal target = -(gap < 0.f ? 0.5f : 1.f) * gap * invDt;
	auto& dual = iter.duals[r];
	const PxVec3 old = -dual.force * dt;
	const PxVec3 residual(target - row.n.dot(vn), -row.t0.dot(vt), -row.n.cross(row.t0).dot(vt));
	// Bound Jacobi steps for coincident manifold points sharing a link.
	const PxU32 degree = PxMax(iter.artiProxies[row.bodyA - iter.numRigidBodies].selfContactCount,
		iter.artiProxies[row.bodyB - iter.numRigidBodies].selfContactCount);
	const PxReal relaxation = PxMin(0.12f, 1.7f / PxReal(degree));
	PxVec3 next = old + row.fsSelfMass.multiply(residual) * relaxation;
	if (!next.isFinite())
	{
		atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		return;
	}
	// A closed rolling support may change witnesses while carrying load.
	// Decay its matched seed continuously and let the projected residual
	// unload it. A velocity-sign switch injects chatter near zero speed.
	next.x += 0.65f * dual.pad * dt;
	dual.pad = 0.f;
	next.x = PxClamp(next.x, 0.f, -row.minForce * dt);
	const PxReal limit = row.friction * next.x;
	const PxReal mag = PxSqrt(next.y * next.y + next.z * next.z);
	if (mag > limit)
	{
		next.y *= limit / mag;
		next.z *= limit / mag;
	}
	const PxVec3 d = next - old;
	// VelocityPrepare consumes the dual later and rewrites the scratch slot.
	dual.force = -next * invDt;
	iter.velStateRW[r] = { d.x, d.y, d.z, 0u };
}

template<bool prepare>
__device__ __noinline__ void selfLoops(const IterativeSolveDataAvbd& iter, const nativeJoint::Program& jobs, PxReal invDt)
{
	if (!jobs.count)
		return;
	const PxU32 lane = threadIdx.x & 31u;
	for (PxU32 a = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; a < iter.nbActiveArticulations; a += (gridDim.x * blockDim.x) >> 5)
	{
		const PxU32 root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
		PxU32 id = jobs.bodyGroupId[root];
		if (id == PX_MAX_U32)
			continue;
		// Larger trees use block Jacobi on the same velocity snapshot. Each
		// constraint belongs to exactly one batch. Average the corrections
		// so overlapping batches cannot multiply the response of a shared DOF.
		const PxU32 locksPerBatch = loopWidth / 3u;
		const PxU32 batches = (iter.artiProxies[root - iter.numRigidBodies].loopCount + locksPerBatch - 1u) / locksPerBatch;
		for (PxU32 batch = 0; batch < batches; ++batch)
		{
			PxU32 jid = id, n = 0;
			while (id != PX_MAX_U32 && n < loopWidth)
			{
				if (lane / 3u == n / 3u) jid = id;
				id = jobs.genRows[id].nextFsLoop;
				n += 3u;
			}
			// The native D6 prep scratch has no other consumer for these rows.
			static_assert(3 * loopWidth * sizeof(PxReal) <= nativeJoint::kMaxGenRowsPerJoint * sizeof(Px1DConstraint), "loop scratch");
			const PxU32 axis = lane % 3u;
			PxReal* response = reinterpret_cast<PxReal*>(jobs.genScratch1d + jid * nativeJoint::kMaxGenRowsPerJoint) + axis * loopWidth;
			if (prepare)
			{
				prepareLoopResponse(iter, jobs, a, jid, n, response);
				continue;
			}
			const auto& w = jobs.work[jid];
			auto& jr = jobs.genRows[jid];
			const PxU32 slot = a & 31u;
			auto& desc = *iter.artiCoreDesc;
			auto* links = desc.mArticulationLinkBlocks + (a >> 5) * desc.mMaxLinksPerArticulation;
			const auto vA = loadSpatialVector(links[w.solver[0] - root].mMotionVelocity, slot);
			const auto vB = loadSpatialVector(links[w.solver[1] - root].mMotionVelocity, slot);
			const PxReal speed = (vA.bottom - vB.bottom)[axis] +
				jr.jAngA[axis].dot(vA.top) + jr.jAngB[axis].dot(vB.top);
			const PxReal rhs = -0.8f * invDt * jr.C[axis] - speed;
			PxReal impulse = 0.f;
			for (PxU32 i = 0; i < n; ++i)
				impulse += response[i] * __shfl_sync(warpMask, rhs, i);
			impulse /= PxReal(batches);
			if (__any_sync(warpMask, !PxIsFinite(impulse * invDt)))
			{
				if (!lane) atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
				continue;
			}
			if (lane < n)
				jr.lambda[axis] -= impulse * invDt;
			// One writer per link, including shared endpoints.
			const PxU32 count = desc.mArticulationBlocks[a >> 5].mNumLinks[slot];
			for (PxU32 first = 0; first < count; first += 32u)
			{
				const bool inRange = (first + lane) < count;
				const PxU32 b = root + first + lane;
				Cm::UnAlignedSpatialVector z = Cm::UnAlignedSpatialVector::Zero();
				bool touched = false;
				for (PxU32 i = 0; i < n; i += 3u)
				{
					const PxU32 j = __shfl_sync(warpMask, jid, i);
					const PxVec3 f(__shfl_sync(warpMask, impulse, i), __shfl_sync(warpMask, impulse, i+1), __shfl_sync(warpMask, impulse, i+2));
					if (!inRange)
						continue;
					const auto& e = jobs.work[j];
					if (b == e.solver[0] || b == e.solver[1])
					{
						const bool sideA = b == e.solver[0];
						const auto& r = jobs.genRows[j];
						const PxVec3 arm = iter.bodiesCold[b].startPose.q.rotate(sideA ? r.pointLocalA : r.pointLocalB);
						const PxVec3 neg = sideA ? -f : f;
						z += Cm::UnAlignedSpatialVector(neg, arm.cross(neg));
						touched = true;
					}
				}
				if (inRange && touched)
				{
					addSpatialVector(links[first + lane].mScratchImpulse, z, slot);
					addSpatialVector(links[first + lane].mSolverSpatialImpulse, z, slot);
				}
			}
		}
		if (id != PX_MAX_U32 && !lane)
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::scope));
		if (!prepare && !lane)
			iter.artiCoreDesc->mArticulationBlocks[a >> 5].mStateDirty[a & 31u] = PxgArtiStateDirtyFlag::eHAS_IMPULSES;
	}
}

} // namespace avbdFs

extern "C" __global__ void avbdGpuFeatherstonePrepareLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	PX_UNUSED(solverCoreDesc);
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 linkSlot = blockIdx.x * blockDim.x + threadIdx.x;
	if (linkSlot >= iter.totalArtiLinks)
		return;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	if (!artiDesc)
	{
		atomicOr(&iter.counters->invalid, 2u);
		return;
	}

	const PxU32 packed = iter.artiLinkOwner[linkSlot];
	const PxU32 a = packed >> 16;
	const PxU32 l = packed & 0xFFFFu;
	if (a >= iter.nbActiveArticulations)
	{
		atomicOr(&iter.counters->invalid, 2u);
		return;
	}

	const PxU32 blockIdxArti = a >> 5;
	const PxU32 lane = a & 31u;
	const PxU32 maxLinks = artiDesc->mMaxLinksPerArticulation;
	const PxgArticulationBlockData& artiBlock = artiDesc->mArticulationBlocks[blockIdxArti];
	const PxgArticulationBlockLinkData* artiLinks = artiDesc->mArticulationLinkBlocks + blockIdxArti * maxLinks;
	const PxU32 numLinks = artiBlock.mNumLinks[lane];
	const PxU32 nodeIndex = artiDesc->islandNodeIndices[a + artiDesc->articulationOffset].index();
	const PxU32 artiRemapId = artiBlock.mArticulationIndex[lane];
	const PxU32 base = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
	const PxU32 b = base + l;

	if (l >= numLinks || artiRemapId >= iter.totalArticulationCapacity || b >= iter.totalBodies)
	{
		atomicOr(&iter.counters->invalid, 2u);
		return;
	}

	if (l == 0u)
	{
		iter.artiLinkBase[artiRemapId] = base;
		artiDesc->solverBodyIndices[nodeIndex] = a;
		if (a == 0u && iter.artiAnyScaleBoosted)
			*iter.artiAnyScaleBoosted = 0u;
	}

	iter.bodyRowCounts[b] = 0u;
	iter.velBodyHasStatic[b] = 0u;

	const PxgArticulationBlockLinkData& linkBlock = artiLinks[l];
	const PxTransform startPose = loadSpatialTransform(linkBlock.mAccumulatedPose, lane);
	const bool fixBase = (artiBlock.mFlags[lane] & PxArticulationFlag::eFIX_BASE) != 0u;
	const float4 invInertiaInvMass = linkBlock.mInvInertiaXYZ_invMassW[lane];
	const bool isFixedRoot = (l == 0u) && fixBase;

	AvbdGpuArtiProxy proxy = {};
	proxy.artiIndex = a;
	proxy.linkIndex = l;
	proxy.effScale = 1.0f;
	proxy.treeOmega = 0.75f;

	if (isFixedRoot)
	{
		proxy.hasEffMass = 0u;
		proxy.fsPos = startPose.p;
		proxy.fsRot = startPose.q;
		iter.artiProxies[linkSlot] = proxy;

		AvbdGpuLivePose lp;
		lp.p = startPose.p;
		lp.isDynamic = 0u;
		lp.q = startPose.q;
		iter.livePoses[b] = lp;

		AvbdGpuBodyPrimal bp = {};
		bp.target = startPose.p;
		bp.rotationTarget = startPose.q;
		iter.bodiesPrimal[b] = bp;

		AvbdGpuBodyCold bc = {};
		bc.startPose = startPose;
		bc.maxContactImpulse = PX_MAX_REAL;
		bc.limits = { 1.0f, 1.0f, PX_MAX_F32, PX_MAX_F32 };
		bc.nodeIndex = nodeIndex;
		bc.isDynamic = 0u;
		bc.pairLane = 0u;
		bc.reserved = artiRemapId;
		iter.bodiesCold[b] = bc;
		iter.velocities[b] = { PxVec3(0.0f), PxVec3(0.0f) };
		return;
	}

	// Convert PhysX spatial response matrix (col 0..2=linImp, col 3..5=angImp;
	// row 0..2=angVel, row 3..5=linVel) to AVBD symmetric (lin[0..2], ang[3..5]) W_exact.
	PxSpatialMatrix resp;
	loadSpatialMatrix(linkBlock.mSpatialResponseMatrix, lane, resp);

	double W[6][6];
	for (PxU32 col = 0u; col < 6u; ++col)
	{
		for (PxU32 d = 0u; d < 3u; ++d)
		{
			W[d][col] = double(resp.column[col][3u + d]);
			W[3u + d][col] = double(resp.column[col][d]);
		}
	}
	for (PxU32 r = 0u; r < 6u; ++r)
	{
		for (PxU32 c = r + 1u; c < 6u; ++c)
		{
			const double sym = 0.5 * (W[r][c] + W[c][r]);
			W[r][c] = W[c][r] = sym;
		}
	}
	for (PxU32 r = 0u; r < 6u; ++r)
		for (PxU32 c = 0u; c < 6u; ++c)
			proxy.respExact[r][c] = PxReal(W[r][c]);

	double evals[6] = {};
	double Q[6][6] = {};
	avbdFs::jacobiEigen6x6(W, evals, Q);

	double maxEval = 0.0;
	for (PxU32 d = 0u; d < 6u; ++d)
		maxEval = fmax(maxEval, evals[d]);

	const double rawInvM = double(invInertiaInvMass.w);
	const double rawInvI = (double(invInertiaInvMass.x) + double(invInertiaInvMass.y) + double(invInertiaInvMass.z)) / 3.0;
	const double movableTol = fmax(maxEval * 1.0e-4, 1.0e-10);
	const double lockedEps = fmax(maxEval * 1.0e-3, 1.0e-8);

	double Wreg[6][6] = {};
	double M0[6][6] = {};
	double Mmov[6][6] = {};
	if (maxEval > 1.0e-10)
	{
		for (PxU32 k = 0u; k < 6u; ++k)
		{
			const bool movable = (evals[k] > movableTol);
			const double lamReg = movable ? evals[k] : lockedEps;
			const double invLam0 = 1.0 / lamReg;
			const double invLamMov = movable ? (1.0 / evals[k]) : 0.0;
			for (PxU32 r = 0u; r < 6u; ++r)
			{
				for (PxU32 c = 0u; c < 6u; ++c)
				{
					const double qrk = Q[r][k] * Q[c][k];
					Wreg[r][c] += lamReg * qrk;
					M0[r][c] += invLam0 * qrk;
					Mmov[r][c] += invLamMov * qrk;
				}
			}
		}
	}
	else
	{
		const double invM = fmax(rawInvM, 1.0e-6);
		const double invI = fmax(rawInvI, 1.0e-6);
		for (PxU32 d = 0u; d < 3u; ++d)
		{
			Wreg[d][d] = invM;
			M0[d][d] = 1.0 / invM;
			Wreg[d + 3u][d + 3u] = invI;
			M0[d + 3u][d + 3u] = 1.0 / invI;
		}
	}

	for (PxU32 r = 0u; r < 6u; ++r)
	{
		for (PxU32 c = 0u; c < 6u; ++c)
		{
			proxy.baseEffMass[r][c] = PxReal(M0[r][c]);
			proxy.movEffMass[r][c] = PxReal(Mmov[r][c]);
		}
	}

	proxy.baseInvMass = PxReal(fmax(fmax(Wreg[0][0], fmax(Wreg[1][1], Wreg[2][2])), lockedEps));
	const PxVec3 basis[3] = {
		startPose.q.getBasisVector0(),
		startPose.q.getBasisVector1(),
		startPose.q.getBasisVector2()
	};
	PxVec3 localInvI(0.0f);
	for (PxU32 ax = 0u; ax < 3u; ++ax)
	{
		double respAx = 0.0;
		for (PxU32 r = 0u; r < 3u; ++r)
			for (PxU32 c = 0u; c < 3u; ++c)
				respAx += double(basis[ax][r]) * Wreg[r + 3u][c + 3u] * double(basis[ax][c]);
		localInvI[ax] = PxReal(fmax(respAx, lockedEps));
	}
	proxy.baseInvInertia = localInvI;
	proxy.hasEffMass = 1u;

	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invDt2 = invDt * invDt;

	PxVec3 linVel, angVel;
	avbdFs::readFsLinkVelocity(linkBlock, lane, linVel, angVel, iter.counters);
	proxy.fsPos = startPose.p + linVel * dt;
	proxy.fsRot = (avbdGpuExpWorldQuat(angVel * dt) * startPose.q).getNormalized();

	AvbdGpuLivePose lp;
	lp.p = proxy.fsPos;
	lp.isDynamic = 1u;
	lp.q = proxy.fsRot;
	iter.livePoses[b] = lp;

	AvbdGpuBodyPrimal bp = {};
	bp.target = proxy.fsPos;
	bp.rotationTarget = proxy.fsRot;
	bp.lockFlags = 0u;

	const float4 dampLim = linkBlock.mLinDampingX_AngDampingY_maxLinVelSqZ_maxAngVelSqW[lane];
	AvbdGpuBodyCold bc = {};
	bc.startPose = startPose;
	bc.velocity = linVel;
	bc.angularVelocity = angVel;
	bc.maxContactImpulse = PX_MAX_REAL;
	bc.lockFlags = 0u;
	bc.limits.linearDecay = 1.0f / (1.0f + PxMax(0.0f, dampLim.x) * dt);
	bc.limits.angularDecay = 1.0f / (1.0f + PxMax(0.0f, dampLim.y) * dt);
	bc.limits.linearLimitSq = dampLim.z;
	bc.limits.angularLimitSq = dampLim.w;
	bc.nodeIndex = nodeIndex;
	bc.isDynamic = 1u;
	bc.hasContact = 0u;
	bc.pairLane = 1u;
	bc.reserved = artiRemapId;

	avbdFs::refreshProxyMetric(proxy, bp, bc, invDt2);

	iter.artiProxies[linkSlot] = proxy;
	iter.bodiesPrimal[b] = bp;
	iter.bodiesCold[b] = bc;
	iter.velocities[b] = { linVel, angVel };
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneInitCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs)
{
	PX_UNUSED(solverCoreDesc);
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED)
		return;

	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 numSolverBodies = iter.totalBodies;
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 nbBlocks = gridDim.x;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	if (tid < nativeJoint::kMaxGenColors)
		jobs.genColorCounts[tid] = 0u;
	if (tid < nativeJoint::kMaxGenColorRounds)
		jobs.genColorRoundCounts[tid] = 0u;
	if (numRows == 0u)
	{
		for (PxU32 b = tid; b <= numSolverBodies; b += stride)
			iter.bodyOffsets[b] = 0u;
	}

	const PxU32 perBlock = (numSolverBodies + nbBlocks - 1u) / nbBlocks;
	const PxU32 chunkBegin = PxMin(numSolverBodies, blockIdx.x * perBlock);
	const PxU32 chunkEnd = PxMin(numSolverBodies, chunkBegin + perBlock);

	PxU32 localJSum = 0u;
	PxU32 localASum = 0u;
	for (PxU32 b = chunkBegin + threadIdx.x; b < chunkEnd; b += blockDim.x)
	{
		const bool dyn = (poses[b].isDynamic != 0u);
		const PxU32 jCnt = dyn ? jobs.bodyJointCount[b] : 0u;
		const PxU32 cCnt = dyn ? iter.bodyRowCounts[b] : 0u;
		localJSum += jCnt;
		localASum += (jCnt > 0u || cCnt > 0u) ? 1u : 0u;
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
		const PxU32 valJ = (threadIdx.x < nbBlocks) ? iter.blockSums[threadIdx.x] : 0u;
		const PxU32 valA = (threadIdx.x < nbBlocks) ? iter.blockContactCounts[threadIdx.x] : 0u;
		shJ[threadIdx.x] = valJ;
		shA[threadIdx.x] = valA;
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
			jobs.genBodyJointOffsets[numSolverBodies] = shJ[127];
			jobs.state->numGenActiveBodies = shA[127];
			jobs.state->numGenColors = 0u;
			jobs.state->genOverflowCount = 0u;
			jobs.state->genAllPointLock = 0u;
			jobs.state->genHasHardJoint = 0u;
			jobs.state->genHasContact = (numRows > 0u) ? 1u : 0u;
			if (shJ[127] > jobs.maxGenJointRefs)
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::scope));
		}
	}
	avbdGridSync();

	if (loadVolatile(&iter.counters->invalid) != 0u)
	{
		nativeJoint::reportReject(jobs, iter, tid);
		return;
	}

	PxU32 carryJ = iter.blockSums[blockIdx.x];
	PxU32 carryA = iter.blockContactCounts[blockIdx.x];
	for (PxU32 tile = chunkBegin; tile < chunkEnd; tile += 128u)
	{
		const PxU32 b = tile + threadIdx.x;
		const bool dyn = (b < chunkEnd) && (poses[b].isDynamic != 0u);
		const PxU32 jCnt = dyn ? jobs.bodyJointCount[b] : 0u;
		const PxU32 cCnt = dyn ? iter.bodyRowCounts[b] : 0u;
		const PxU32 act = (jCnt > 0u || cCnt > 0u) ? 1u : 0u;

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
			jobs.genBodyJointOffsets[b] = exclJ;
			jobs.genBodyJointCursors[b] = exclJ;
			iter.bodiesCold[b].pairLane = (jCnt > 0u || (b >= iter.numRigidBodies && dyn)) ? 1u : 0u;
			if (act)
			{
				jobs.genActiveBodies[exclA] = b;
				jobs.genBodyColors[b] = 0xFFFFFFFFu;
			}
			else
			{
				jobs.genBodyColors[b] = 0xFFFFFFFEu;
			}
		}
		carryJ += shJ[127];
		carryA += shA[127];
		__syncthreads();
	}
	avbdGridSync();

	// Scatter joint IDs onto dynamic endpoints.
	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
	{
		const nativeJoint::Work& w = jobs.work[jid];
		if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_FS_LOOP))
			continue;
		if (!(w.flags & (nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_KIN_A)))
		{
			const PxU32 dst = atomicAdd(&jobs.genBodyJointCursors[w.solver[0]], 1u);
			jobs.genBodyJointIds[dst] = jid;
		}
		if (!(w.flags & (nativeJoint::eWORK_STATIC_B | nativeJoint::eWORK_KIN_B)))
		{
			const PxU32 dst = atomicAdd(&jobs.genBodyJointCursors[w.solver[1]], 1u);
			jobs.genBodyJointIds[dst] = jid;
		}
	}
	avbdGridSync();

	// Ping-pong propagate pairLane across contact-connected components touching any joint or RC link.
	if (numRows > 0u)
	{
		for (PxU32 b = tid; b < numSolverBodies; b += stride)
			jobs.genBodyJointCursors[b] = iter.bodiesCold[b].pairLane;
		avbdGridSync();

		for (PxU32 pass = 0u; pass < 64u; ++pass)
		{
			if (tid == 0u)
				jobs.state->nextGroupCursor = 0u;
			avbdGridSync();

			for (PxU32 r = tid; r < numRows; r += stride)
			{
				const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
				const PxU32 bA = row.bodyA;
				const PxU32 bB = row.bodyB;
				if (bA < numSolverBodies && bB < numSolverBodies &&
					poses[bA].isDynamic && poses[bB].isDynamic)
				{
					const PxU32 pA = iter.bodiesCold[bA].pairLane;
					const PxU32 pB = iter.bodiesCold[bB].pairLane;
					if (pA != 0u && pB == 0u)
					{
						atomicExch(&jobs.genBodyJointCursors[bB], 1u);
						atomicExch(&jobs.state->nextGroupCursor, 1u);
					}
					else if (pB != 0u && pA == 0u)
					{
						atomicExch(&jobs.genBodyJointCursors[bA], 1u);
						atomicExch(&jobs.state->nextGroupCursor, 1u);
					}
				}
			}
			avbdGridSync();

			if (loadVolatile(&jobs.state->nextGroupCursor) == 0u)
				break;
			for (PxU32 b = tid; b < numSolverBodies; b += stride)
				iter.bodiesCold[b].pairLane = jobs.genBodyJointCursors[b];
			avbdGridSync();
		}

		for (PxU32 r = tid; r < numRows; r += stride)
		{
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
			const PxU32 bA = row.bodyA;
			const PxU32 bB = row.bodyB;
			const bool coupledA = (bA < numSolverBodies) && (poses[bA].isDynamic != 0u) && (iter.bodiesCold[bA].pairLane != 0u);
			const bool coupledB = (bB < numSolverBodies) && (poses[bB].isDynamic != 0u) && (iter.bodiesCold[bB].pairLane != 0u);
			if (coupledA || coupledB)
				iter.rowsPrimal[r].flags |= PxU32(eAVBD_GPU_ROW_COUPLED_JOINT);
			if (jobs.artiExtJointCount && (coupledA || coupledB) && bA >= iter.numRigidBodies && bB >= iter.numRigidBodies &&
				bA < numSolverBodies && bB < numSolverBodies)
			{
				const PxU32 a = iter.artiLinkOwner[bA - iter.numRigidBodies] >> 16;
				if (a == (iter.artiLinkOwner[bB - iter.numRigidBodies] >> 16) &&
					jobs.bodyGroupId[iter.numRigidBodies + iter.artiActiveLinkOffsets[a]] != PX_MAX_U32)
					avbdFs::prepareSelfContact(iter, r);
			}
		}
		avbdGridSync();
	}

	// Speculative LDF vertex coloring over the combined joint + contact graph.
	const PxU32 numActive = loadVolatile(&jobs.state->numGenActiveBodies);
	if (numActive > 0u)
	{
		PxU32 localCommitted0 = 0u;
		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = jobs.genActiveBodies[k];
			jobs.genBodyJointCursors[b] = 0u;
			const PxU32 pB = avbdGenColorKey(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
			bool conflict = false;

			const PxU32 cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
			for (PxU32 s = cBegin; s < cEnd && !conflict; ++s)
			{
				const AvbdGpuRowPrimal& row = iter.rowsPrimal[iter.bodyRowIndices[s]];
				const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
				if (other >= numSolverBodies || !poses[other].isDynamic)
					continue;
				const PxU32 pO = avbdGenColorKey(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
				if (pO > pB || (pO == pB && other > b))
					conflict = true;
			}
			const PxU32 jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
			for (PxU32 s = jBegin; s < jEnd && !conflict; ++s)
			{
				const nativeJoint::Work& w = jobs.work[jobs.genBodyJointIds[s]];
				const PxU32 other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
				if (other == 0u || other >= numSolverBodies || !poses[other].isDynamic)
					continue;
				const PxU32 pO = avbdGenColorKey(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
				if (pO > pB || (pO == pB && other > b))
					conflict = true;
			}
			if (!conflict)
			{
				jobs.genBodyColors[b] = 0u;
				++localCommitted0;
			}
		}
		for (PxU32 off = 16u; off > 0u; off >>= 1)
			localCommitted0 += __shfl_down_sync(0xFFFFFFFFu, localCommitted0, off);
		if ((threadIdx.x & 31u) == 0u && localCommitted0 > 0u)
			atomicAdd(&jobs.genColorRoundCounts[0], localCommitted0);
		avbdGridSync();

		PxU32 coloredSoFar = loadVolatile(&jobs.genColorRoundCounts[0]);
		if (tid == 0u)
			jobs.genColorCounts[0] = coloredSoFar;

		if (coloredSoFar < numActive)
		{
			for (PxU32 r = 1u; r < nativeJoint::kMaxGenColorRounds; ++r)
			{
				const PxU32 roundTag = (r + 1u) << 8;
				for (PxU32 k = tid; k < numActive; k += stride)
				{
					const PxU32 b = jobs.genActiveBodies[k];
					if (jobs.genBodyColors[b] != 0xFFFFFFFFu)
						continue;
					PxU32 usedMask = 0u;
					const PxU32 cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
					for (PxU32 s = cBegin; s < cEnd; ++s)
					{
						const AvbdGpuRowPrimal& row = iter.rowsPrimal[iter.bodyRowIndices[s]];
						const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
						if (other >= numSolverBodies || !poses[other].isDynamic)
							continue;
						const PxU32 oc = jobs.genBodyColors[other];
						if (oc < nativeJoint::kMaxGenColors)
							usedMask |= (1u << oc);
					}
					const PxU32 jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
					for (PxU32 s = jBegin; s < jEnd; ++s)
					{
						const nativeJoint::Work& w = jobs.work[jobs.genBodyJointIds[s]];
						const PxU32 other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
						if (other == 0u || other >= numSolverBodies || !poses[other].isDynamic)
							continue;
						const PxU32 oc = jobs.genBodyColors[other];
						if (oc < nativeJoint::kMaxGenColors)
							usedMask |= (1u << oc);
					}
					const PxU32 freeCol = (usedMask != 0xFFFFFFFFu) ? PxU32(__ffs(int(~usedMask)) - 1) : nativeJoint::kMaxGenColors;
					jobs.genBodyJointCursors[b] = roundTag | freeCol;
				}
				avbdGridSync();

				PxU32 localCommitted = 0u;
				for (PxU32 k = tid; k < numActive; k += stride)
				{
					const PxU32 b = jobs.genActiveBodies[k];
					if (jobs.genBodyColors[b] != 0xFFFFFFFFu)
						continue;
					const PxU32 myTag = jobs.genBodyJointCursors[b];
					const PxU32 pB = avbdGenColorKey(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
					bool conflict = false;

					const PxU32 cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
					for (PxU32 s = cBegin; s < cEnd && !conflict; ++s)
					{
						const AvbdGpuRowPrimal& row = iter.rowsPrimal[iter.bodyRowIndices[s]];
						const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
						if (other >= numSolverBodies || !poses[other].isDynamic)
							continue;
						if (jobs.genBodyJointCursors[other] == myTag)
						{
							const PxU32 pO = avbdGenColorKey(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
							if (pO > pB || (pO == pB && other > b))
								conflict = true;
						}
					}
					const PxU32 jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
					for (PxU32 s = jBegin; s < jEnd && !conflict; ++s)
					{
						const nativeJoint::Work& w = jobs.work[jobs.genBodyJointIds[s]];
						const PxU32 other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
						if (other == 0u || other >= numSolverBodies || !poses[other].isDynamic)
							continue;
						if (jobs.genBodyJointCursors[other] == myTag)
						{
							const PxU32 pO = avbdGenColorKey(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
							if (pO > pB || (pO == pB && other > b))
								conflict = true;
						}
					}
					if (!conflict)
					{
						const PxU32 freeCol = myTag & 0xFFu;
						jobs.genBodyColors[b] = freeCol;
						if (freeCol < nativeJoint::kMaxGenColors)
							atomicAdd(&jobs.genColorCounts[freeCol], 1u);
						++localCommitted;
					}
				}
				for (PxU32 off = 16u; off > 0u; off >>= 1)
					localCommitted += __shfl_down_sync(0xFFFFFFFFu, localCommitted, off);
				if ((threadIdx.x & 31u) == 0u && localCommitted > 0u)
					atomicAdd(&jobs.genColorRoundCounts[r], localCommitted);
				avbdGridSync();

				coloredSoFar += loadVolatile(&jobs.genColorRoundCounts[r]);
				if (coloredSoFar >= numActive)
					break;
			}
		}

		if (tid == 0u)
		{
			PxU32 nAct = 0u;
			for (PxU32 c = 0u; c < nativeJoint::kMaxGenColors; ++c)
			{
				jobs.genColorCursors[c] = 0u;
				if (jobs.genColorCounts[c] > 0u)
					shJ[nAct++] = c;
			}
			for (PxU32 i = 1u; i < nAct; ++i)
			{
				const PxU32 key = shJ[i];
				const PxU32 keyCnt = jobs.genColorCounts[key];
				PxU32 j = i;
				while (j > 0u && jobs.genColorCounts[shJ[j - 1u]] < keyCnt)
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
				const PxU32 cnt = jobs.genColorCounts[origC];
				jobs.genColorOffsets[idx] = off;
				jobs.genColorCursors[origC] = off;
				off += cnt;
			}
			jobs.genColorOffsets[nAct] = off;
			jobs.state->numGenColors = nAct;
			jobs.state->genOverflowCount = 0u;
		}
		avbdGridSync();

		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = jobs.genActiveBodies[k];
			const PxU32 col = jobs.genBodyColors[b];
			if (col < nativeJoint::kMaxGenColors)
			{
				const PxU32 dst = atomicAdd(&jobs.genColorCursors[col], 1u);
				jobs.genColorBodies[dst] = b;
			}
			else
			{
				const PxU32 dst = atomicAdd(&jobs.state->genOverflowCount, 1u);
				jobs.genOverflowBodies[dst] = b;
			}
		}
		avbdGridSync();
	}

	// Initialize general joint rows from history.
	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
	{
		if (!(jobs.work[jid].flags & nativeJoint::eWORK_FS_LOOP) && !nativeJoint::refreshGeneralJoint(jobs, iter, jid, true, dt, invDt))
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
	}
	avbdGridSync();

	if (jobs.artiExtJointCount)
	{
		avbdFs::selfLoops<true>(iter, jobs, invDt);
		avbdGridSync();
	}
	if (loadVolatile(&iter.counters->invalid) != 0u)
		nativeJoint::reportReject(jobs, iter, tid);
}

extern "C" __global__ __launch_bounds__(128, 2) void avbdGpuFeatherstoneStepCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs,
	const PxU32 innerSweeps)
{
	PX_UNUSED(solverCoreDesc);
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u)
		return;

	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxU32 numColors = loadVolatile(&jobs.state->numGenColors);
	const PxU32 overflowCount = loadVolatile(&jobs.state->genOverflowCount);
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	// The post-drive phase only projects the loop rows on the native link velocities.
	if (!innerSweeps)
	{
		avbdFs::selfLoops<false>(iter, jobs, invDt);
		return;
	}
	// Refloor contact penalties after adapting link proxy scales.
	if (numRows > 0u && iter.artiAnyScaleBoosted && loadVolatile(iter.artiAnyScaleBoosted) != 0u)
	{
		for (PxU32 r = tid; r < numRows; r += stride)
		{
			const AvbdGpuRowPrimal& rowP = iter.rowsPrimal[r];
			if (rowP.flags & eAVBD_GPU_ROW_FS_SELF)
				continue;
			const PxU32 bA = rowP.bodyA;
			const PxU32 bB = rowP.bodyB;
			const bool aArtic = (bA != PX_MAX_U32 && bA >= iter.numRigidBodies &&
				(bA - iter.numRigidBodies) < iter.totalArtiLinks &&
				iter.artiProxies[bA - iter.numRigidBodies].hasEffMass != 0u);
			const bool bArtic = (bB != PX_MAX_U32 && bB >= iter.numRigidBodies &&
				(bB - iter.numRigidBodies) < iter.totalArtiLinks &&
				iter.artiProxies[bB - iter.numRigidBodies].hasEffMass != 0u);
			if (!aArtic && !bArtic)
				continue;

			AvbdGpuDual dual = iter.duals[r];
			const PxReal wN = avbdRowMobilityCold(iter.bodiesCold, poses, rowP, rowP.n, false);
			if (wN > 0.0f && dt > 0.0f)
				avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
			if (dual.force.x < 0.0f)
				avbdConditionRowTangents(iter.bodiesCold, poses, rowP, rowP.n.cross(rowP.t0), dt, dual);
			iter.duals[r] = dual;
		}
		avbdGridSync();
		if (tid == 0u)
			*iter.artiAnyScaleBoosted = 0u;
		avbdGridSync();
	}

	const PxU32 sweeps = PxMax(1u, innerSweeps);
	for (PxU32 sw = 0u; sw < sweeps; ++sw)
	{
		// 1) Colored Gauss-Seidel primal sweep across all active rigid bodies and RC link proxies.
		for (PxU32 c = 0u; c < numColors; ++c)
		{
			const PxU32 cBegin = jobs.genColorOffsets[c];
			const PxU32 cEnd = jobs.genColorOffsets[c + 1u];
			for (PxU32 k = cBegin + tid; k < cEnd; k += stride)
			{
				if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, jobs.genColorBodies[k], poses, invH2))
					atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
			}
			avbdGridSync();
		}
		if (overflowCount > 0u)
		{
			if (tid == 0u)
			{
				for (PxU32 k = 0u; k < overflowCount; ++k)
				{
					if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, jobs.genOverflowBodies[k], poses, invH2))
						atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
				}
			}
			avbdGridSync();
		}

		if (loadVolatile(&iter.counters->invalid) != 0u)
		{
			nativeJoint::reportReject(jobs, iter, tid);
			return;
		}

		// 2) Refresh joint Jacobians at updated live poses.
		for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		{
			if (!(jobs.work[jid].flags & nativeJoint::eWORK_FS_LOOP) && !nativeJoint::refreshGeneralJoint(jobs, iter, jid, false, dt, invDt))
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}
		avbdGridSync();

		// 3) Update contact and joint dual multipliers.
		for (PxU32 r = tid; r < numRows; r += stride)
			if (!(iter.rowsPrimal[r].flags & eAVBD_GPU_ROW_FS_SELF))
				avbdUpdateDualRowNoInline(r, poses, iter, dt);
			else if (sw + 1u == sweeps)
				avbdFs::solveSelfContact(iter, r, dt, invDt);
		for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		{
			if (!(jobs.work[jid].flags & nativeJoint::eWORK_FS_LOOP) && !nativeJoint::updateGeneralJointDual(jobs, iter, jid, invH2))
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}
		avbdGridSync();

		if (loadVolatile(&iter.counters->invalid) != 0u)
		{
			nativeJoint::reportReject(jobs, iter, tid);
			return;
		}
	}
}

extern "C" __global__ void avbdGpuFeatherstoneHarvestLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid != 0u)
		return;

	const PxU32 a = blockIdx.x * blockDim.x + threadIdx.x;
	if (a == 0u && iter.artiAnyScaleBoosted)
		*iter.artiAnyScaleBoosted = 0u;
	if (a >= iter.nbActiveArticulations)
		return;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 blockIdxArti = a >> 5;
	const PxU32 lane = a & 31u;
	const PxU32 maxLinks = artiDesc->mMaxLinksPerArticulation;
	PxgArticulationBlockData& artiBlock = artiDesc->mArticulationBlocks[blockIdxArti];
	PxgArticulationBlockLinkData* artiLinks = artiDesc->mArticulationLinkBlocks + blockIdxArti * maxLinks;
	const PxU32 numLinks = artiBlock.mNumLinks[lane];
	const PxU32 linkBase = iter.artiActiveLinkOffsets[a];
	const PxU32 bodyBase = iter.numRigidBodies + linkBase;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal omega = (numLinks > 0u) ? iter.artiProxies[linkBase].treeOmega : 0.75f;

	bool anyApplied = false;
	for (PxU32 l = 0u; l < numLinks; ++l)
	{
		const PxU32 linkSlot = linkBase + l;
		const PxU32 b = bodyBase + l;
		AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];
		if (!proxy.hasEffMass)
		{
			proxy.applied = 0u;
			continue;
		}

		// Apply same-tree contact impulses before the drive and loop projection.
		if (proxy.selfContactCount)
		{
			Cm::UnAlignedSpatialVector z = Cm::UnAlignedSpatialVector::Zero();
			for (PxU32 s = iter.bodyOffsets[b]; s < iter.bodyOffsets[b + 1u]; ++s)
			{
				const PxU32 r = iter.bodyRowIndices[s];
				const auto& row = iter.rowsPrimal[r];
				if (!(row.flags & eAVBD_GPU_ROW_FS_SELF))
					continue;
				const bool sideA = b == row.bodyA;
				const PxReal sign = sideA ? -1.f : 1.f;
				const auto& d = iter.velStateRW[r];
				const PxVec3 fn = row.n * (sign * d.normalImpulse);
				const PxVec3 ft = (row.t0 * d.tangentImpulse0 + row.n.cross(row.t0) * d.tangentImpulse1) * sign;
				const PxQuat q = iter.bodiesCold[b].startPose.q;
				const PxVec3 rn = q.rotate(sideA ? row.normalArmA : row.normalArmB);
				const PxVec3 rt = (row.flags & eAVBD_GPU_ROW_SAME_ARMS) ? rn : q.rotate(sideA ? row.tangentArmA : row.tangentArmB);
				z += Cm::UnAlignedSpatialVector(fn + ft, rn.cross(fn) + rt.cross(ft));
			}
			addSpatialVector(artiLinks[l].mScratchImpulse, z, lane);
			addSpatialVector(artiLinks[l].mSolverSpatialImpulse, z, lane);
			anyApplied = true;
		}
		const AvbdGpuLivePose lp = iter.livePoses[b];
		const PxVec3 dp = lp.p - proxy.fsPos;
		const PxVec3 dth = avbdGpuQuatLogWorld(proxy.fsRot, lp.q);
		const PxReal dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
		const PxReal coeff = omega * proxy.effScale * invDt;
		PxReal dJ[6];
		#pragma unroll
		for (PxU32 r = 0u; r < 6u; ++r)
		{
			PxReal sum = 0.0f;
			#pragma unroll
			for (PxU32 c = 0u; c < 6u; ++c)
				sum += proxy.movEffMass[r][c] * dx[c];
			dJ[r] = sum * coeff;
		}

		const PxVec3 dJLin(dJ[0], dJ[1], dJ[2]);
		const PxVec3 dJAng(dJ[3], dJ[4], dJ[5]);
		const bool finite = dJLin.isFinite() && dJAng.isFinite();
		const bool nonZero = finite && (dJLin.magnitudeSquared() + dJAng.magnitudeSquared() > 1.0e-18f);

		proxy.prevFsPos = proxy.fsPos;
		proxy.prevFsRot = proxy.fsRot;
		proxy.reqDp = dp;
		proxy.reqDth = dth;
		proxy.dJLin = nonZero ? dJLin : PxVec3(0.0f);
		proxy.dJAng = nonZero ? dJAng : PxVec3(0.0f);
		proxy.applied = nonZero ? 1u : 0u;

		if (nonZero)
		{
			proxy.impLin += dJLin;
			proxy.impAng += dJAng;
			// PhysX GPU articulation spatial impulse convention: top = -linImp, bottom = -angImp.
			const Cm::UnAlignedSpatialVector negImp(-dJLin, -dJAng);
			addSpatialVector(artiLinks[l].mScratchImpulse, negImp, lane);
			addSpatialVector(artiLinks[l].mSolverSpatialImpulse, negImp, lane);
			anyApplied = true;
		}
	}

	if (anyApplied)
		artiBlock.mStateDirty[lane] = PxgArtiStateDirtyFlag::eHAS_IMPULSES;
}

extern "C" __global__ void avbdGpuFeatherstoneAdaptLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid != 0u)
		return;

	const PxU32 a = blockIdx.x * blockDim.x + threadIdx.x;
	if (a >= iter.nbActiveArticulations)
		return;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 blockIdxArti = a >> 5;
	const PxU32 lane = a & 31u;
	const PxU32 maxLinks = artiDesc->mMaxLinksPerArticulation;
	PxgArticulationBlockData& artiBlock = artiDesc->mArticulationBlocks[blockIdxArti];
	PxgArticulationBlockLinkData* artiLinks = artiDesc->mArticulationLinkBlocks + blockIdxArti * maxLinks;
	const PxU32 numLinks = artiBlock.mNumLinks[lane];
	const PxU32 linkBase = iter.artiActiveLinkOffsets[a];
	const PxU32 bodyBase = iter.numRigidBodies + linkBase;
	const PxReal dt = sharedDesc->dt;
	const PxReal lenScaleSq = PxMax(iter.lengthScale * iter.lengthScale, 1.0e-4f);

	bool needPullback = false;
	bool anyBoosted = false;

	PxU32 activeCount = 0u;
	double treeReqWork = 0.0;
	double treeActWork = 0.0;
	double treeReqGeomSq = 0.0;
	double treeActGeomSq = 0.0;

	for (PxU32 l = 0u; l < numLinks; ++l)
	{
		const PxU32 linkSlot = linkBase + l;
		const PxU32 b = bodyBase + l;
		AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];
		if (!proxy.hasEffMass || !proxy.applied)
			continue;

		const PxTransform startPose = iter.bodiesCold[b].startPose;
		PxVec3 vLin, vAng;
		avbdFs::readFsLinkVelocity(artiLinks[l], lane, vLin, vAng, iter.counters);
		const PxVec3 newFsPos = startPose.p + vLin * dt;
		const PxQuat newFsRot = (avbdGpuExpWorldQuat(vAng * dt) * startPose.q).getNormalized();
		const PxVec3 actDp = newFsPos - proxy.prevFsPos;
		const PxVec3 actDth = avbdGpuQuatLogWorld(proxy.prevFsRot, newFsRot);

		const PxReal dj[6] = {
			proxy.dJLin.x, proxy.dJLin.y, proxy.dJLin.z,
			proxy.dJAng.x, proxy.dJAng.y, proxy.dJAng.z
		};
		const PxReal act[6] = {
			actDp.x, actDp.y, actDp.z,
			actDth.x, actDth.y, actDth.z
		};

		PxReal freeWork = 0.0f;
		PxReal actWork = 0.0f;
		#pragma unroll
		for (PxU32 r = 0u; r < 6u; ++r)
		{
			PxReal wDj = 0.0f;
			#pragma unroll
			for (PxU32 c = 0u; c < 6u; ++c)
				wDj += proxy.respExact[r][c] * dj[c];
			freeWork += dj[r] * wDj;
			actWork += dj[r] * act[r];
		}
		freeWork *= dt;
		const PxReal reqWork = freeWork / proxy.effScale;
		const PxReal reqGeomSq = proxy.reqDp.magnitudeSquared() + proxy.reqDth.magnitudeSquared() * lenScaleSq;
		const PxReal actGeomSq = actDp.magnitudeSquared() + actDth.magnitudeSquared() * lenScaleSq;

		// Store per-link work ratio in scratch padding for second pass.
		proxy.pad1 = __float_as_uint((reqWork > 1.0e-12f) ? (actWork / reqWork) : -1.0f);
		proxy.pad2 = __float_as_uint((reqGeomSq > 1.0e-12f && actGeomSq > 2.25f * reqGeomSq)
			? sqrtf(actGeomSq / reqGeomSq) : 0.0f);

		++activeCount;
		treeReqWork += reqWork;
		treeActWork += actWork;
		treeReqGeomSq += reqGeomSq;
		treeActGeomSq += actGeomSq;
	}

	if (activeCount > 1u)
	{
		const double treeRatio = (treeReqWork > 1.0e-12) ? (treeActWork / treeReqWork) : 0.0;
		const bool treeGeomOvershoot = (treeReqGeomSq > 1.0e-12) && (treeActGeomSq > 2.25 * treeReqGeomSq);
		const bool treeOvershoot = (treeReqWork > 1.0e-12 && treeRatio > 1.25) || treeGeomOvershoot;
		if (treeOvershoot)
		{
			const double geomRatio = treeGeomOvershoot ? sqrt(treeActGeomSq / fmax(treeReqGeomSq, 1.0e-12)) : 1.0;
			const double effectiveRatio = fmax(treeRatio, geomRatio);
			const PxReal keep = PxClamp(PxReal(0.80 / fmax(effectiveRatio, 1.25)), 0.005f, 0.80f);
			const PxReal beta = 1.0f - keep;
			for (PxU32 l = 0u; l < numLinks; ++l)
			{
				AvbdGpuArtiProxy& proxy = iter.artiProxies[linkBase + l];
				if (!proxy.hasEffMass || !proxy.applied)
					continue;
				const PxVec3 undoLin = -proxy.dJLin * beta;
				const PxVec3 undoAng = -proxy.dJAng * beta;
				proxy.impLin += undoLin;
				proxy.impAng += undoAng;
				const Cm::UnAlignedSpatialVector negUndo(-undoLin, -undoAng);
				addSpatialVector(artiLinks[l].mScratchImpulse, negUndo, lane);
				addSpatialVector(artiLinks[l].mSolverSpatialImpulse, negUndo, lane);
				if (proxy.effScale > 1.0f)
					proxy.effScale = PxMax(1.0f, proxy.effScale * keep);
			}
			iter.artiProxies[linkBase].treeOmega = PxClamp(iter.artiProxies[linkBase].treeOmega * keep, 0.02f, 0.75f);
			needPullback = true;
		}
		else
		{
			if (treeReqWork > 1.0e-12 && treeRatio > 0.0 && treeRatio < 0.75)
				iter.artiProxies[linkBase].treeOmega = PxMin(0.75f, iter.artiProxies[linkBase].treeOmega * 1.10f);
			if (treeReqWork > 1.0e-12 && treeRatio > 0.0 && treeRatio < 0.45)
			{
				for (PxU32 l = 0u; l < numLinks; ++l)
				{
					AvbdGpuArtiProxy& proxy = iter.artiProxies[linkBase + l];
					if (!proxy.hasEffMass || !proxy.applied)
						continue;
					const double linkRatio = double(__uint_as_float(proxy.pad1));
					if (linkRatio > 0.0 && linkRatio < 0.45)
					{
						const double denom = fmax(fmax(linkRatio, treeRatio), 0.25);
						const PxReal boost = PxClamp(PxReal(1.0 / denom), 1.0f, 2.5f);
						const PxReal newScale = PxMin(128.0f, proxy.effScale * boost);
						if (newScale > proxy.effScale * 1.05f)
							anyBoosted = true;
						proxy.effScale = newScale;
					}
				}
			}
		}
	}
	else if (activeCount == 1u)
	{
		for (PxU32 l = 0u; l < numLinks; ++l)
		{
			AvbdGpuArtiProxy& proxy = iter.artiProxies[linkBase + l];
			if (!proxy.hasEffMass || !proxy.applied)
				continue;
			const float rawRatio = __uint_as_float(proxy.pad1);
			const float rawGeom = __uint_as_float(proxy.pad2);
			const bool hasWork = (rawRatio >= -0.5f);
			const bool geomOvershoot = (rawGeom > 0.0f);
			if (hasWork || geomOvershoot)
			{
				const double ratio = hasWork ? double(rawRatio) : 0.0;
				if (ratio > 1.25 || geomOvershoot)
				{
					const double effectiveRatio = fmax(ratio, geomOvershoot ? double(rawGeom) : 1.0);
					const PxReal keep = PxClamp(PxReal(0.85 / fmax(effectiveRatio, 1.25)), 0.02f, 0.80f);
					const PxReal beta = 1.0f - keep;
					const PxVec3 undoLin = -proxy.dJLin * beta;
					const PxVec3 undoAng = -proxy.dJAng * beta;
					proxy.impLin += undoLin;
					proxy.impAng += undoAng;
					const Cm::UnAlignedSpatialVector negUndo(-undoLin, -undoAng);
					addSpatialVector(artiLinks[l].mScratchImpulse, negUndo, lane);
					addSpatialVector(artiLinks[l].mSolverSpatialImpulse, negUndo, lane);
					needPullback = true;
					proxy.effScale = PxMax(0.25f, proxy.effScale * keep);
				}
				else if (ratio > 0.0 && ratio < 0.45)
				{
					const double denom = fmax(ratio, 0.25);
					const PxReal boost = PxClamp(PxReal(1.0 / denom), 1.0f, 2.5f);
					const PxReal newScale = PxMin(128.0f, proxy.effScale * boost);
					if (newScale > proxy.effScale * 1.05f)
						anyBoosted = true;
					proxy.effScale = newScale;
				}
			}
		}
	}

	if (needPullback)
		artiBlock.mStateDirty[lane] = PxgArtiStateDirtyFlag::eHAS_IMPULSES;
	if (anyBoosted && iter.artiAnyScaleBoosted)
		atomicExch(iter.artiAnyScaleBoosted, 1u);
}

extern "C" __global__ void avbdGpuFeatherstoneSyncLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	PxU32 allowPoseSnap)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid != 0u)
		return;

	const PxU32 a = blockIdx.x * blockDim.x + threadIdx.x;
	if (a >= iter.nbActiveArticulations)
		return;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 blockIdxArti = a >> 5;
	const PxU32 lane = a & 31u;
	const PxU32 maxLinks = artiDesc->mMaxLinksPerArticulation;
	const PxgArticulationBlockData& artiBlock = artiDesc->mArticulationBlocks[blockIdxArti];
	const PxgArticulationBlockLinkData* artiLinks = artiDesc->mArticulationLinkBlocks + blockIdxArti * maxLinks;
	const PxU32 numLinks = artiBlock.mNumLinks[lane];
	const PxU32 linkBase = iter.artiActiveLinkOffsets[a];
	const PxU32 bodyBase = iter.numRigidBodies + linkBase;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invDt2 = invDt * invDt;

	for (PxU32 l = 0u; l < numLinks; ++l)
	{
		const PxU32 linkSlot = linkBase + l;
		const PxU32 b = bodyBase + l;
		AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];
		if (!proxy.hasEffMass)
			continue;

		AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
		AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		if (allowPoseSnap == 2u)
		{
			proxy.effScale = 1.0f;
			proxy.impLin = PxVec3(0.0f);
			proxy.impAng = PxVec3(0.0f);
		}
		avbdFs::refreshProxyMetric(proxy, bp, bc, invDt2);

		PxVec3 vLin, vAng;
		avbdFs::readFsLinkVelocity(artiLinks[l], lane, vLin, vAng, iter.counters);
		bc.velocity = vLin;
		bc.angularVelocity = vAng;

		proxy.fsPos = bc.startPose.p + vLin * dt;
		proxy.fsRot = (avbdGpuExpWorldQuat(vAng * dt) * bc.startPose.q).getNormalized();
		bp.target = proxy.fsPos;
		bp.rotationTarget = proxy.fsRot;
		iter.bodiesPrimal[b] = bp;

		proxy.forceBias[0] = proxy.impLin.x * invDt;
		proxy.forceBias[1] = proxy.impLin.y * invDt;
		proxy.forceBias[2] = proxy.impLin.z * invDt;
		proxy.forceBias[3] = proxy.impAng.x * invDt;
		proxy.forceBias[4] = proxy.impAng.y * invDt;
		proxy.forceBias[5] = proxy.impAng.z * invDt;

		if (allowPoseSnap != 0u)
		{
			iter.livePoses[b].p = proxy.fsPos;
			iter.livePoses[b].q = proxy.fsRot;
		}
	}
}

extern "C" __global__ void avbdGpuFeatherstoneCommitLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid != 0u)
		return;

	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	for (PxU32 b = tid; b < iter.totalBodies; b += stride)
	{
		if (b < iter.numRigidBodies)
		{
			if (iter.livePoses[b].isDynamic && iter.bodiesCold[b].pairLane != 0u)
				nativeJoint::commitCoupledBodyVelocity(iter, b, invDt);
		}
		else
		{
			const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
			iter.velocities[b] = { bc.velocity, bc.angularVelocity };
		}
	}

	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		nativeJoint::commitGeneralJointWriteback(jobs, *solverCoreDesc, iter, jid, dt);
}

// Non-cooperative Featherstone step kernels enabling CUDA Graph capture at generalBlocks > 1
// (256-1024+ parallel RC environments with zero cooperative launch barriers).
extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepRefloorLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (!iter.artiAnyScaleBoosted || loadVolatile(iter.artiAnyScaleBoosted) == 0u ||
		loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u)
		return;

	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxReal dt = sharedDesc->dt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	for (PxU32 r = tid; r < numRows; r += stride)
	{
		const AvbdGpuRowPrimal& rowP = iter.rowsPrimal[r];
		if (rowP.flags & eAVBD_GPU_ROW_FS_SELF)
			continue;
		const PxU32 bA = rowP.bodyA;
		const PxU32 bB = rowP.bodyB;
		const bool aArtic = (bA != PX_MAX_U32 && bA >= iter.numRigidBodies &&
			(bA - iter.numRigidBodies) < iter.totalArtiLinks &&
			iter.artiProxies[bA - iter.numRigidBodies].hasEffMass != 0u);
		const bool bArtic = (bB != PX_MAX_U32 && bB >= iter.numRigidBodies &&
			(bB - iter.numRigidBodies) < iter.totalArtiLinks &&
			iter.artiProxies[bB - iter.numRigidBodies].hasEffMass != 0u);
		if (!aArtic && !bArtic)
			continue;

		AvbdGpuDual dual = iter.duals[r];
		const PxReal wN = avbdRowMobilityCold(iter.bodiesCold, poses, rowP, rowP.n, false);
		if (wN > 0.0f && dt > 0.0f)
			avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
		if (dual.force.x < 0.0f)
			avbdConditionRowTangents(iter.bodiesCold, poses, rowP, rowP.n.cross(rowP.t0), dt, dual);
		iter.duals[r] = dual;
	}
	if (tid == 0u)
		*iter.artiAnyScaleBoosted = 0u;
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepPrimalColorLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs,
	const PxU32 colorIdx)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u)
		return;
	if (colorIdx >= loadVolatile(&jobs.state->numGenColors))
		return;

	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 cBegin = jobs.genColorOffsets[colorIdx];
	const PxU32 cEnd = jobs.genColorOffsets[colorIdx + 1u];
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	for (PxU32 k = cBegin + tid; k < cEnd; k += stride)
	{
		if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, jobs.genColorBodies[k], poses, invH2))
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepPrimalTailLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs,
	const PxU32 startColor)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u)
		return;

	const PxU32 numColors = loadVolatile(&jobs.state->numGenColors);
	const PxU32 overflowCount = loadVolatile(&jobs.state->genOverflowCount);
	if (startColor >= numColors && overflowCount == 0u)
		return;

	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	for (PxU32 c = startColor; c < numColors; ++c)
	{
		const PxU32 cBegin = jobs.genColorOffsets[c];
		const PxU32 cEnd = jobs.genColorOffsets[c + 1u];
		for (PxU32 k = cBegin + threadIdx.x; k < cEnd; k += blockDim.x)
		{
			if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, jobs.genColorBodies[k], poses, invH2))
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}
		__syncthreads();
	}
	if (overflowCount > 0u && threadIdx.x == 0u)
	{
		for (PxU32 k = 0u; k < overflowCount; ++k)
		{
			if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, jobs.genOverflowBodies[k], poses, invH2))
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepRefreshLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u)
		return;

	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
	{
		if (!(jobs.work[jid].flags & nativeJoint::eWORK_FS_LOOP) &&
			!nativeJoint::refreshGeneralJoint(jobs, iter, jid, false, dt, invDt))
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepDualLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs,
	const PxU32 isLastSweep)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u)
		return;

	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	for (PxU32 r = tid; r < numRows; r += stride)
	{
		if (!(iter.rowsPrimal[r].flags & eAVBD_GPU_ROW_FS_SELF))
			avbdUpdateDualRowNoInline(r, poses, iter, dt);
		else if (isLastSweep)
			avbdFs::solveSelfContact(iter, r, dt, invDt);
	}
	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
	{
		if (!(jobs.work[jid].flags & nativeJoint::eWORK_FS_LOOP) &&
			!nativeJoint::updateGeneralJointDual(jobs, iter, jid, invH2))
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
	}
}

// Fused single-launch [optional Sync] + Refloor + Primal + Dual + Harvest for independent static-contact
// Featherstone articulations (no external joints, no dynamic-dynamic contacts, no self-contacts).
extern "C" __global__ __launch_bounds__(64, 8) void avbdGpuFeatherstoneStaticStepHarvestLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	nativeJoint::Program jobs,
	const PxU32 doSyncFirst)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u)
		return;

	const PxU32 a = blockIdx.x * blockDim.x + threadIdx.x;
	if (a == 0u && iter.artiAnyScaleBoosted)
		*iter.artiAnyScaleBoosted = 0u;
	if (a >= iter.nbActiveArticulations)
		return;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 blockIdxArti = a >> 5;
	const PxU32 lane = a & 31u;
	const PxU32 maxLinks = artiDesc->mMaxLinksPerArticulation;
	PxgArticulationBlockData& artiBlock = artiDesc->mArticulationBlocks[blockIdxArti];
	PxgArticulationBlockLinkData* artiLinks = artiDesc->mArticulationLinkBlocks + blockIdxArti * maxLinks;
	const PxU32 numLinks = artiBlock.mNumLinks[lane];
	const PxU32 linkBase = iter.artiActiveLinkOffsets[a];
	const PxU32 bodyBase = iter.numRigidBodies + linkBase;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	const PxReal omega = (numLinks > 0u) ? iter.artiProxies[linkBase].treeOmega : 0.75f;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	bool anyApplied = false;
	for (PxU32 l = 0u; l < numLinks; ++l)
	{
		const PxU32 linkSlot = linkBase + l;
		const PxU32 b = bodyBase + l;
		AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];
		if (!proxy.hasEffMass)
		{
			proxy.applied = 0u;
			continue;
		}

		if (doSyncFirst != 0u)
		{
			AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
			AvbdGpuBodyCold& bc = iter.bodiesCold[b];
			avbdFs::refreshProxyMetric(proxy, bp, bc, invH2);

			PxVec3 vLin, vAng;
			avbdFs::readFsLinkVelocity(artiLinks[l], lane, vLin, vAng, iter.counters);
			bc.velocity = vLin;
			bc.angularVelocity = vAng;

			proxy.fsPos = bc.startPose.p + vLin * dt;
			proxy.fsRot = (avbdGpuExpWorldQuat(vAng * dt) * bc.startPose.q).getNormalized();
			bp.target = proxy.fsPos;
			bp.rotationTarget = proxy.fsRot;
			iter.bodiesPrimal[b] = bp;

			proxy.forceBias[0] = proxy.impLin.x * invDt;
			proxy.forceBias[1] = proxy.impLin.y * invDt;
			proxy.forceBias[2] = proxy.impLin.z * invDt;
			proxy.forceBias[3] = proxy.impAng.x * invDt;
			proxy.forceBias[4] = proxy.impAng.y * invDt;
			proxy.forceBias[5] = proxy.impAng.z * invDt;

			poses[b].p = proxy.fsPos;
			poses[b].q = proxy.fsRot;
		}

		const PxU32 cBegin = iter.bodyOffsets[b];
		const PxU32 cEnd = iter.bodyOffsets[b + 1u];
		if (cBegin < cEnd)
		{
			for (PxU32 s = cBegin; s < cEnd; ++s)
			{
				const PxU32 r = iter.bodyRowIndices[s];
				const AvbdGpuRowPrimal& rowP = iter.rowsPrimal[r];
				AvbdGpuDual dual = iter.duals[r];
				const PxReal wN = avbdRowMobilityCold(iter.bodiesCold, poses, rowP, rowP.n, false);
				if (wN > 0.0f && dt > 0.0f)
					avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
				if (dual.force.x < 0.0f)
					avbdConditionRowTangents(iter.bodiesCold, poses, rowP, rowP.n.cross(rowP.t0), dt, dual);
				iter.duals[r] = dual;
			}
			if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, b, poses, invH2))
			{
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
				return;
			}
			for (PxU32 s = cBegin; s < cEnd; ++s)
				avbdUpdateDualRowNoInline(iter.bodyRowIndices[s], poses, iter, dt);
		}

		const AvbdGpuLivePose lp = poses[b];
		const PxVec3 dp = lp.p - proxy.fsPos;
		const PxVec3 dth = avbdGpuQuatLogWorld(proxy.fsRot, lp.q);
		const PxReal dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
		const PxReal coeff = omega * proxy.effScale * invDt;
		PxReal dJ[6];
		#pragma unroll
		for (PxU32 r = 0u; r < 6u; ++r)
		{
			PxReal sum = 0.0f;
			#pragma unroll
			for (PxU32 c = 0u; c < 6u; ++c)
				sum += proxy.movEffMass[r][c] * dx[c];
			dJ[r] = sum * coeff;
		}

		const PxVec3 dJLin(dJ[0], dJ[1], dJ[2]);
		const PxVec3 dJAng(dJ[3], dJ[4], dJ[5]);
		const bool finite = dJLin.isFinite() && dJAng.isFinite();
		const bool nonZero = finite && (dJLin.magnitudeSquared() + dJAng.magnitudeSquared() > 1.0e-18f);

		proxy.prevFsPos = proxy.fsPos;
		proxy.prevFsRot = proxy.fsRot;
		proxy.reqDp = dp;
		proxy.reqDth = dth;
		proxy.dJLin = nonZero ? dJLin : PxVec3(0.0f);
		proxy.dJAng = nonZero ? dJAng : PxVec3(0.0f);
		proxy.applied = nonZero ? 1u : 0u;

		if (nonZero)
		{
			proxy.impLin += dJLin;
			proxy.impAng += dJAng;
			const Cm::UnAlignedSpatialVector negImp(-dJLin, -dJAng);
			addSpatialVector(artiLinks[l].mScratchImpulse, negImp, lane);
			addSpatialVector(artiLinks[l].mSolverSpatialImpulse, negImp, lane);
			anyApplied = true;
		}
	}

	if (anyApplied)
		artiBlock.mStateDirty[lane] = PxgArtiStateDirtyFlag::eHAS_IMPULSES;
}

} // namespace physx

#endif // PXG_AVBD_FEATHERSTONE_CUH
