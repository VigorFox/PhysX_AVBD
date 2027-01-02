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

__device__ __forceinline__ bool invertSpd6x6Float(const PxReal W[6][6], PxReal maxDiag, PxReal invOut[6][6])
{
	const PxReal pivTol = fmaxf(maxDiag * 1.0e-4f, 1.0e-10f);
	PxReal L[6][6];
	PxReal D[6];
	for (PxU32 j = 0u; j < 6u; ++j)
	{
		PxReal sum = W[j][j];
		for (PxU32 k = 0u; k < j; ++k)
			sum -= L[j][k] * L[j][k] * D[k];
		if (!(sum > pivTol) || !PxIsFinite(sum))
			return false;
		D[j] = sum;
		const PxReal invD = 1.0f / sum;
		L[j][j] = 1.0f;
		for (PxU32 i = j + 1u; i < 6u; ++i)
		{
			PxReal s = W[i][j];
			for (PxU32 k = 0u; k < j; ++k)
				s -= L[i][k] * L[j][k] * D[k];
			L[i][j] = s * invD;
		}
	}
	for (PxU32 c = 0u; c < 6u; ++c)
	{
		PxReal y[6];
		for (PxU32 i = 0u; i < 6u; ++i)
		{
			if (i < c)
			{
				y[i] = 0.0f;
			}
			else
			{
				PxReal s = (i == c) ? 1.0f : 0.0f;
				for (PxU32 k = c; k < i; ++k)
					s -= L[i][k] * y[k];
				y[i] = s;
			}
		}
		PxReal x[6];
		for (int i = 5; i >= 0; --i)
		{
			PxReal s = y[i] / D[i];
			for (int k = i + 1; k < 6; ++k)
				s -= L[k][i] * x[k];
			x[i] = s;
			invOut[i][c] = s;
		}
	}
	for (PxU32 r = 0u; r < 6u; ++r)
	{
		for (PxU32 c = r + 1u; c < 6u; ++c)
		{
			const PxReal sym = 0.5f * (invOut[r][c] + invOut[c][r]);
			invOut[r][c] = invOut[c][r] = sym;
		}
	}
	return true;
}

__device__ __noinline__ void jacobiEigen6x6Float(const PxReal A[6][6], PxReal evals[6], PxReal Q[6][6])
{
	PxReal D[6][6];
	PxReal diagScale = 0.0f;
	for (PxU32 r = 0u; r < 6u; ++r)
	{
		diagScale = fmaxf(diagScale, fabsf(A[r][r]));
		for (PxU32 c = 0u; c < 6u; ++c)
		{
			D[r][c] = 0.5f * (A[r][c] + A[c][r]);
			Q[r][c] = (r == c) ? 1.0f : 0.0f;
		}
	}
	const PxReal offTol = fmaxf(diagScale * 1.0e-6f, 1.0e-12f);
	for (PxU32 sweep = 0u; sweep < 24u; ++sweep)
	{
		PxReal maxOff = 0.0f;
		PxU32 p = 0u, q = 1u;
		for (PxU32 r = 0u; r < 6u; ++r)
		{
			for (PxU32 c = r + 1u; c < 6u; ++c)
			{
				const PxReal v = fabsf(D[r][c]);
				if (v > maxOff)
				{
					maxOff = v;
					p = r;
					q = c;
				}
			}
		}
		if (maxOff <= offTol)
			break;
		const PxReal app = D[p][p], aqq = D[q][q], apq = D[p][q];
		const PxReal tau = (aqq - app) / (2.0f * apq);
		const PxReal t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
		                               : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
		const PxReal cs = rsqrtf(1.0f + t * t);
		const PxReal sn = t * cs;
		D[p][p] = app - t * apq;
		D[q][q] = aqq + t * apq;
		D[p][q] = D[q][p] = 0.0f;
		for (PxU32 k = 0u; k < 6u; ++k)
		{
			if (k == p || k == q)
				continue;
			const PxReal dkp = D[k][p], dkq = D[k][q];
			D[k][p] = D[p][k] = cs * dkp - sn * dkq;
			D[k][q] = D[q][k] = sn * dkp + cs * dkq;
		}
		for (PxU32 k = 0u; k < 6u; ++k)
		{
			const PxReal qkp = Q[k][p], qkq = Q[k][q];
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
	#pragma unroll
	for (PxU32 k = 0u; k < 21u; ++k)
		proxy.effMassInvH2.v[k] = proxy.baseEffMass.v[k] * scaleInvH2;
	bp.massInvH2 = (proxy.effMassInvH2(0u, 0u) + proxy.effMassInvH2(1u, 1u) + proxy.effMassInvH2(2u, 2u)) * (1.0f / 3.0f);
	bp.i00 = proxy.effMassInvH2(3u, 3u);
	bp.i11 = proxy.effMassInvH2(4u, 4u);
	bp.i22 = proxy.effMassInvH2(5u, 5u);
	bp.i01 = proxy.effMassInvH2(3u, 4u);
	bp.i02 = proxy.effMassInvH2(3u, 5u);
	bp.i12 = proxy.effMassInvH2(4u, 5u);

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
			v += p.respExact(PxU32(i), PxU32(k)) * j[k];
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

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstonePrepareLaunch(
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

	PxReal W[6][6];
	for (PxU32 col = 0u; col < 6u; ++col)
	{
		for (PxU32 d = 0u; d < 3u; ++d)
		{
			W[d][col] = resp.column[col][3u + d];
			W[3u + d][col] = resp.column[col][d];
		}
	}
	PxReal maxDiag = 0.0f;
	for (PxU32 r = 0u; r < 6u; ++r)
	{
		maxDiag = fmaxf(maxDiag, W[r][r]);
		for (PxU32 c = r + 1u; c < 6u; ++c)
		{
			const PxReal sym = 0.5f * (W[r][c] + W[c][r]);
			W[r][c] = W[c][r] = sym;
		}
	}
	for (PxU32 r = 0u; r < 6u; ++r)
		for (PxU32 c = r; c < 6u; ++c)
			proxy.respExact.at(r, c) = W[r][c];

	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invDt2 = invDt * invDt;

	PxVec3 linVel, angVel;
	avbdFs::readFsLinkVelocity(linkBlock, lane, linVel, angVel, iter.counters);
	proxy.fsPos = startPose.p + linVel * dt;
	proxy.fsRot = (avbdGpuExpWorldQuat(angVel * dt) * startPose.q).getNormalized();

	PxReal Wreg[6][6];
	PxReal baseEffFull[6][6];
	PxReal lockedEps = fmaxf(maxDiag * 1.0e-3f, 1.0e-8f);
	if (avbdFs::invertSpd6x6Float(W, maxDiag, baseEffFull))
	{
		for (PxU32 r = 0u; r < 6u; ++r)
		{
			for (PxU32 c = 0u; c < 6u; ++c)
				Wreg[r][c] = W[r][c];
			for (PxU32 c = r; c < 6u; ++c)
			{
				const PxReal symVal = 0.5f * (baseEffFull[r][c] + baseEffFull[c][r]);
				proxy.baseEffMass.at(r, c) = symVal;
				proxy.movEffMass.at(r, c) = symVal;
			}
		}
	}
	else
	{
		PxReal evals[6] = {};
		PxReal Q[6][6] = {};
		avbdFs::jacobiEigen6x6Float(W, evals, Q);

		PxReal maxEval = 0.0f;
		for (PxU32 d = 0u; d < 6u; ++d)
			maxEval = fmaxf(maxEval, evals[d]);

		if (maxEval <= 1.0e-10f)
		{
			// Zero spatial mobility (e.g. eFIX link rigidly welded to a fixed base):
			// treat as immovable (infinite effective mass) so contacts cannot phase through it.
			proxy.hasEffMass = 0u;
			AvbdGpuLivePose lp;
			lp.p = proxy.fsPos;
			lp.isDynamic = 0u;
			lp.q = proxy.fsRot;
			iter.livePoses[b] = lp;

			AvbdGpuBodyPrimal bp = {};
			bp.target = proxy.fsPos;
			bp.rotationTarget = proxy.fsRot;
			iter.bodiesPrimal[b] = bp;

			AvbdGpuBodyCold bc = {};
			bc.startPose = startPose;
			bc.velocity = linVel;
			bc.angularVelocity = angVel;
			bc.maxContactImpulse = PX_MAX_REAL;
			bc.limits.linearDecay = 1.0f;
			bc.limits.angularDecay = 1.0f;
			bc.limits.linearLimitSq = PX_MAX_REAL;
			bc.limits.angularLimitSq = PX_MAX_REAL;
			bc.nodeIndex = nodeIndex;
			bc.isDynamic = 0u;
			bc.hasContact = 0u;
			bc.pairLane = 0u;
			bc.reserved = artiRemapId;
			iter.bodiesCold[b] = bc;

			iter.artiProxies[linkSlot] = proxy;
			iter.velocities[b] = { linVel, angVel };
			return;
		}

		const PxReal movableTol = fmaxf(maxEval * 1.0e-4f, 1.0e-10f);
		lockedEps = fmaxf(maxEval * 1.0e-3f, 1.0e-8f);

		for (PxU32 r = 0u; r < 6u; ++r)
			for (PxU32 c = 0u; c < 6u; ++c)
				Wreg[r][c] = 0.0f;
		for (PxU32 k = 0u; k < 21u; ++k)
		{
			proxy.baseEffMass.v[k] = 0.0f;
			proxy.movEffMass.v[k] = 0.0f;
		}
		for (PxU32 k = 0u; k < 6u; ++k)
		{
			const bool movable = (evals[k] > movableTol);
			const PxReal lamReg = movable ? evals[k] : lockedEps;
			const PxReal invLam0 = 1.0f / lamReg;
			const PxReal invLamMov = movable ? (1.0f / evals[k]) : 0.0f;
			for (PxU32 r = 0u; r < 6u; ++r)
			{
				for (PxU32 c = 0u; c < 6u; ++c)
				{
					const PxReal qrk = Q[r][k] * Q[c][k];
					Wreg[r][c] += lamReg * qrk;
					if (c >= r)
					{
						proxy.baseEffMass.at(r, c) += invLam0 * qrk;
						proxy.movEffMass.at(r, c) += invLamMov * qrk;
					}
				}
			}
		}
	}

	proxy.baseInvMass = fmaxf(fmaxf(Wreg[0][0], fmaxf(Wreg[1][1], Wreg[2][2])), lockedEps);
	const PxVec3 basis[3] = {
		startPose.q.getBasisVector0(),
		startPose.q.getBasisVector1(),
		startPose.q.getBasisVector2()
	};
	PxVec3 localInvI(0.0f);
	for (PxU32 ax = 0u; ax < 3u; ++ax)
	{
		PxReal respAx = 0.0f;
		for (PxU32 r = 0u; r < 3u; ++r)
			for (PxU32 c = 0u; c < 3u; ++c)
				respAx += basis[ax][r] * Wreg[r + 3u][c + 3u] * basis[ax][c];
		localInvI[ax] = fmaxf(respAx, lockedEps);
	}
	proxy.baseInvInertia = localInvI;
	proxy.hasEffMass = 1u;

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
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	PX_UNUSED(solverCoreDesc);
	const nativeJoint::Program jobs = *jobsPtr;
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

	// Autonomous GPU O(log N) Union-Find connected-component island discovery BEFORE
	// building genActiveBodies: classifies every dynamic rigid body's island into
	// pure rigid-contact (pairLane == 0, routed to the fast 4-iter contact lane) vs
	// coupled (pairLane == 1: touches joints, softbodies/cloths, or RC articulations).
	for (PxU32 b = tid; b < numSolverBodies; b += stride)
	{
		const bool dyn = (poses[b].isDynamic != 0u);
		const PxU32 jCnt = dyn ? jobs.bodyJointCount[b] : 0u;
		const PxU32 sCnt = (dyn && iter.softCouplingCounts) ? iter.softCouplingCounts[b] : 0u;
		const PxU32 pCnt = dyn ? softCoupling::particleWrenchCount(iter, b) : 0u;
		// Bit 0: joints, Bit 1: cloth/softbody, Bit 2: RC articulation, Bit 3: particle fluid only.
		const PxU32 seed = (jCnt > 0u ? 1u : 0u) | (sCnt > 0u ? 2u : 0u) |
			((dyn && b >= iter.numRigidBodies) ? 4u : 0u) | (pCnt > 0u ? 8u : 0u);
		jobs.genBodyColors[b] = b;
		jobs.genBodyJointCursors[b] = seed;
		iter.bodiesCold[b].pairLane = seed;
	}
	avbdGridSync();

	if (numRows > 0u || jobs.count > 0u)
	{
		for (PxU32 pass = 0u; pass < 16u; ++pass)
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
					const PxU32 rA = avbdGpuUfFindRO(jobs.genBodyColors, bA);
					const PxU32 rB = avbdGpuUfFindRO(jobs.genBodyColors, bB);
					if (rA != rB)
					{
						const PxU32 lo = (rA < rB) ? rA : rB;
						const PxU32 hi = (rA < rB) ? rB : rA;
						atomicMin(&jobs.genBodyColors[hi], lo);
						atomicExch(&jobs.state->nextGroupCursor, 1u);
					}
				}
			}
			for (PxU32 jid = tid; jid < jobs.count; jid += stride)
			{
				const nativeJoint::Work& w = jobs.work[jid];
				if (w.flags & (nativeJoint::eWORK_DISABLED | nativeJoint::eWORK_FS_LOOP |
					nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_KIN_A |
					nativeJoint::eWORK_STATIC_B | nativeJoint::eWORK_KIN_B))
					continue;
				const PxU32 bA = w.solver[0];
				const PxU32 bB = w.solver[1];
				if (bA < numSolverBodies && bB < numSolverBodies &&
					poses[bA].isDynamic && poses[bB].isDynamic)
				{
					const PxU32 rA = avbdGpuUfFindRO(jobs.genBodyColors, bA);
					const PxU32 rB = avbdGpuUfFindRO(jobs.genBodyColors, bB);
					if (rA != rB)
					{
						const PxU32 lo = (rA < rB) ? rA : rB;
						const PxU32 hi = (rA < rB) ? rB : rA;
						atomicMin(&jobs.genBodyColors[hi], lo);
						atomicExch(&jobs.state->nextGroupCursor, 1u);
					}
				}
			}
			avbdGridSync();

			for (PxU32 b = tid; b < numSolverBodies; b += stride)
			{
				const PxU32 p = jobs.genBodyColors[b];
				const PxU32 gp = jobs.genBodyColors[p];
				if (gp != p)
					jobs.genBodyColors[b] = gp;
			}
			avbdGridSync();

			if (loadVolatile(&jobs.state->nextGroupCursor) == 0u)
				break;
		}

		for (PxU32 b = tid; b < numSolverBodies; b += stride)
		{
			const PxU32 root = avbdGpuUfFindRO(jobs.genBodyColors, b);
			jobs.genBodyColors[b] = root;
			const PxU32 seed = iter.bodiesCold[b].pairLane;
			if (seed != 0u)
				atomicOr(&jobs.genBodyJointCursors[root], seed);
		}
		avbdGridSync();

		for (PxU32 b = tid; b < numSolverBodies; b += stride)
		{
			const PxU32 root = jobs.genBodyColors[b];
			const PxU32 rootSeed = jobs.genBodyJointCursors[root];
			// pairLane == 0: pure rigid; 1: joint/FEM/RC coupled; 2: free particle-coupled rigid (retains restitution).
			iter.bodiesCold[b].pairLane = (poses[b].isDynamic && rootSeed != 0u)
				? (((rootSeed & 7u) != 0u) ? 1u : 2u) : 0u;
		}
		avbdGridSync();

		for (PxU32 r = tid; r < numRows; r += stride)
		{
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
			const PxU32 bA = row.bodyA;
			const PxU32 bB = row.bodyB;
			const bool dynA = (bA < numSolverBodies) && (poses[bA].isDynamic != 0u);
			const bool dynB = (bB < numSolverBodies) && (poses[bB].isDynamic != 0u);
			const bool coupledA = dynA && (iter.bodiesCold[bA].pairLane != 0u);
			const bool coupledB = dynB && (iter.bodiesCold[bB].pairLane != 0u);
			if (coupledA || coupledB)
			{
				iter.rowsPrimal[r].flags |= PxU32(eAVBD_GPU_ROW_COUPLED_JOINT);
				if (iter.particleRigidWrenches)
				{
					const PxReal kFluidA = (dynA && iter.particleRigidWrenches[bA].count > 0u) ? iter.particleRigidWrenches[bA].h[0] : 0.0f;
					const PxReal kFluidB = (dynB && iter.particleRigidWrenches[bB].count > 0u) ? iter.particleRigidWrenches[bB].h[0] : 0.0f;
					const PxReal kFluid = PxMax(kFluidA, kFluidB);
					if (kFluid > 0.0f)
					{
						// Condition rigid contact penalty against coupled fluid added-mass stiffness
						// so heavy fluid waves cannot push dynamic bodies into static walls/floors.
						avbdApplyContactPenaltyFloor(iter.duals[r].penalty.x, AVBD_CONTACT_CONDITIONING * kFluid);
						const bool staticOther = (!dynA || !dynB);
						if (staticOther && iter.rowsCold[r].normalC0 < 0.0f)
						{
							const PxReal c0Neg = iter.rowsCold[r].normalC0;
							const PxReal recover = PxMin(-0.25f * c0Neg, 0.025f * PxMax(iter.lengthScale, 1.0e-3f));
							iter.rowsPrimal[r].normalBias = iter.rowsCold[r].offset - (c0Neg + recover);
						}
					}
				}
				if (jobs.artiExtJointCount && bA >= iter.numRigidBodies && bB >= iter.numRigidBodies &&
					bA < numSolverBodies && bB < numSolverBodies)
				{
					const PxU32 a = iter.artiLinkOwner[bA - iter.numRigidBodies] >> 16;
					if (a == (iter.artiLinkOwner[bB - iter.numRigidBodies] >> 16) &&
						jobs.bodyGroupId[iter.numRigidBodies + iter.artiActiveLinkOffsets[a]] != PX_MAX_U32)
						avbdFs::prepareSelfContact(iter, r);
				}
			}
			else
			{
				iter.rowsPrimal[r].flags &= ~PxU32(eAVBD_GPU_ROW_COUPLED_JOINT);
			}
		}
		avbdGridSync();
	}
	else
	{
		for (PxU32 b = tid; b < numSolverBodies; b += stride)
		{
			const PxU32 seed = iter.bodiesCold[b].pairLane;
			iter.bodiesCold[b].pairLane = (poses[b].isDynamic && seed != 0u)
				? (((seed & 7u) != 0u) ? 1u : 2u) : 0u;
		}
		avbdGridSync();
	}

	const PxU32 perBlock = (numSolverBodies + nbBlocks - 1u) / nbBlocks;
	const PxU32 chunkBegin = PxMin(numSolverBodies, blockIdx.x * perBlock);
	const PxU32 chunkEnd = PxMin(numSolverBodies, chunkBegin + perBlock);

	PxU32 localJSum = 0u;
	PxU32 localASum = 0u;
	for (PxU32 b = chunkBegin + threadIdx.x; b < chunkEnd; b += blockDim.x)
	{
		const bool dyn = (poses[b].isDynamic != 0u);
		const bool coupled = dyn && (iter.bodiesCold[b].pairLane != 0u);
		const PxU32 jCnt = coupled ? jobs.bodyJointCount[b] : 0u;
		const PxU32 cCnt = coupled ? iter.bodyRowCounts[b] : 0u;
		const PxU32 sCnt = (coupled && iter.softCouplingCounts) ? iter.softCouplingCounts[b] : 0u;
		const PxU32 pCnt = coupled ? softCoupling::particleWrenchCount(iter, b) : 0u;
		localJSum += jCnt;
		localASum += (jCnt > 0u || cCnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;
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
		const bool coupled = dyn && (iter.bodiesCold[b].pairLane != 0u);
		const PxU32 jCnt = coupled ? jobs.bodyJointCount[b] : 0u;
		const PxU32 cCnt = coupled ? iter.bodyRowCounts[b] : 0u;
		const PxU32 sCnt = (coupled && iter.softCouplingCounts) ? iter.softCouplingCounts[b] : 0u;
		const PxU32 pCnt = coupled ? softCoupling::particleWrenchCount(iter, b) : 0u;
		const PxU32 act = (jCnt > 0u || cCnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;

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

	// Speculative LDF vertex coloring over coupled-island bodies only (pure rigid islands stay on the 4-iter lane).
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
	const nativeJoint::Program* PX_RESTRICT jobsPtr,
	const PxU32 innerSweeps)
{
	PX_UNUSED(solverCoreDesc);
	const nativeJoint::Program jobs = *jobsPtr;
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

		// 3) Update coupled-island contact and joint dual multipliers (pure rigid rows stay on the 4-iter lane).
		for (PxU32 r = tid; r < numRows; r += stride)
		{
			const PxU32 rFlags = iter.rowsPrimal[r].flags;
			if (!(rFlags & eAVBD_GPU_ROW_COUPLED_JOINT))
				continue;
			if (!(rFlags & eAVBD_GPU_ROW_FS_SELF))
				avbdUpdateDualRowNoInline(r, poses, iter, dt);
			else if (sw + 1u == sweeps)
				avbdFs::solveSelfContact(iter, r, dt, invDt);
		}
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

extern "C" __global__ __launch_bounds__(32, 8) void avbdGpuFeatherstoneAdaptLaunch(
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

	const PxReal treeOmega = iter.artiProxies[linkBase].treeOmega;
	PxU32 activeCount = 0u;
	PxU32 singleLinkIdx = 0u;
	PxReal singleLinkRatio = -1.0f;
	PxReal singleLinkGeom = 0.0f;
	PxReal treeReqWork = 0.0f;
	PxReal treeActWork = 0.0f;
	PxReal treeReqGeomSq = 0.0f;
	PxReal treeActGeomSq = 0.0f;

	for (PxU32 l = 0u; l < numLinks; ++l)
	{
		const PxU32 linkSlot = linkBase + l;
		const PxU32 b = bodyBase + l;
		AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];
		if (!proxy.hasEffMass || !(proxy.applied & 1u))
			continue;

		const PxTransform startPose = iter.bodiesCold[b].startPose;
		PxVec3 vLin, vAng;
		avbdFs::readFsLinkVelocity(artiLinks[l], lane, vLin, vAng, iter.counters);
		const PxVec3 newFsPos = startPose.p + vLin * dt;
		const PxQuat newFsRot = (avbdGpuExpWorldQuat(vAng * dt) * startPose.q).getNormalized();
		const PxVec3 actDp = newFsPos - proxy.prevFsPos;
		const PxVec3 actDth = avbdGpuQuatLogWorld(proxy.prevFsRot, newFsRot);

		const PxVec3 dJLin = proxy.dJLin;
		const PxVec3 dJAng = proxy.dJAng;
		const PxVec3 reqDp = proxy.reqDp;
		const PxVec3 reqDth = proxy.reqDth;

		// Exact identity: dJ = (omega * effScale / dt) * M_mov * dx and W * M_mov = P_mov,
		// so (dJ^T * W * dJ * dt) / effScale == omega * (dJLin.dot(reqDp) + dJAng.dot(reqDth)).
		const PxReal reqWork = treeOmega * (dJLin.dot(reqDp) + dJAng.dot(reqDth));
		const PxReal actWork = dJLin.dot(actDp) + dJAng.dot(actDth);
		const PxReal reqGeomSq = reqDp.magnitudeSquared() + reqDth.magnitudeSquared() * lenScaleSq;
		const PxReal actGeomSq = actDp.magnitudeSquared() + actDth.magnitudeSquared() * lenScaleSq;

		const PxReal linkRatio = (reqWork > 1.0e-12f) ? (actWork / reqWork) : -1.0f;
		// Store per-link work ratio in scratch padding for multi-link boost pass; keep single-link state in registers.
		if (activeCount == 0u)
		{
			singleLinkIdx = l;
			singleLinkRatio = linkRatio;
			singleLinkGeom = (reqGeomSq > 1.0e-12f && actGeomSq > 2.25f * reqGeomSq)
				? sqrtf(actGeomSq / reqGeomSq) : 0.0f;
		}
		proxy.pad1 = __float_as_uint(linkRatio);

		++activeCount;
		treeReqWork += reqWork;
		treeActWork += actWork;
		treeReqGeomSq += reqGeomSq;
		treeActGeomSq += actGeomSq;
	}

	if (activeCount > 1u)
	{
		const PxReal treeRatio = (treeReqWork > 1.0e-12f) ? (treeActWork / treeReqWork) : 0.0f;
		const bool treeGeomOvershoot = (treeReqGeomSq > 1.0e-12f) && (treeActGeomSq > 2.25f * treeReqGeomSq);
		const bool treeOvershoot = (treeReqWork > 1.0e-12f && treeRatio > 1.25f) || treeGeomOvershoot;
		if (treeOvershoot)
		{
			const PxReal geomRatio = treeGeomOvershoot ? sqrtf(treeActGeomSq / fmaxf(treeReqGeomSq, 1.0e-12f)) : 1.0f;
			const PxReal effectiveRatio = fmaxf(treeRatio, geomRatio);
			const PxReal keep = PxClamp(0.80f / fmaxf(effectiveRatio, 1.25f), 0.005f, 0.80f);
			const PxReal beta = 1.0f - keep;
			for (PxU32 l = 0u; l < numLinks; ++l)
			{
				AvbdGpuArtiProxy& proxy = iter.artiProxies[linkBase + l];
				if (!proxy.hasEffMass || !(proxy.applied & 1u))
					continue;
				const PxVec3 undoLin = -proxy.dJLin * beta;
				const PxVec3 undoAng = -proxy.dJAng * beta;
				proxy.impLin += undoLin;
				proxy.impAng += undoAng;
				const Cm::UnAlignedSpatialVector negUndo(-undoLin, -undoAng);
				addSpatialVector(artiLinks[l].mScratchImpulse, negUndo, lane);
				addSpatialVector(artiLinks[l].mSolverSpatialImpulse, negUndo, lane);
				if (proxy.effScale > 1.0f)
				{
					proxy.effScale = PxMax(1.0f, proxy.effScale * keep);
					proxy.applied |= 2u;
				}
			}
			iter.artiProxies[linkBase].treeOmega = PxClamp(iter.artiProxies[linkBase].treeOmega * keep, 0.02f, 0.75f);
			needPullback = true;
		}
		else
		{
			if (treeReqWork > 1.0e-12f && treeRatio > 0.0f && treeRatio < 0.75f)
				iter.artiProxies[linkBase].treeOmega = PxMin(0.75f, iter.artiProxies[linkBase].treeOmega * 1.10f);
			if (treeReqWork > 1.0e-12f && treeRatio > 0.0f && treeRatio < 0.45f)
			{
				for (PxU32 l = 0u; l < numLinks; ++l)
				{
					AvbdGpuArtiProxy& proxy = iter.artiProxies[linkBase + l];
					if (!proxy.hasEffMass || !(proxy.applied & 1u))
						continue;
					const PxReal linkRatio = __uint_as_float(proxy.pad1);
					if (linkRatio > 0.0f && linkRatio < 0.45f)
					{
						const PxReal denom = fmaxf(fmaxf(linkRatio, treeRatio), 0.25f);
						const PxReal boost = PxClamp(1.0f / denom, 1.0f, 4.0f);
						const PxReal newScale = PxMin(128.0f, proxy.effScale * boost);
						if (newScale > proxy.effScale * 1.05f)
							anyBoosted = true;
						if (newScale != proxy.effScale)
						{
							proxy.effScale = newScale;
							proxy.applied |= 2u;
						}
					}
				}
			}
		}
	}
	else if (activeCount == 1u)
	{
		const PxU32 l = singleLinkIdx;
		AvbdGpuArtiProxy& proxy = iter.artiProxies[linkBase + l];
		const bool hasWork = (singleLinkRatio >= -0.5f);
		const bool geomOvershoot = (singleLinkGeom > 0.0f);
		if (hasWork || geomOvershoot)
		{
			const PxReal ratio = hasWork ? singleLinkRatio : 0.0f;
			if (ratio > 1.25f || geomOvershoot)
			{
				const PxReal effectiveRatio = fmaxf(ratio, geomOvershoot ? singleLinkGeom : 1.0f);
				const PxReal keep = PxClamp(0.85f / fmaxf(effectiveRatio, 1.25f), 0.02f, 0.80f);
				const PxReal beta = 1.0f - keep;
				const PxVec3 undoLin = -proxy.dJLin * beta;
				const PxVec3 undoAng = -proxy.dJAng * beta;
				proxy.impLin += undoLin;
				proxy.impAng += undoAng;
				const Cm::UnAlignedSpatialVector negUndo(-undoLin, -undoAng);
				addSpatialVector(artiLinks[l].mScratchImpulse, negUndo, lane);
				addSpatialVector(artiLinks[l].mSolverSpatialImpulse, negUndo, lane);
				needPullback = true;
				const PxReal newScale = PxMax(0.25f, proxy.effScale * keep);
				if (newScale != proxy.effScale)
				{
					proxy.effScale = newScale;
					proxy.applied |= 2u;
				}
			}
			else if (ratio > 0.0f && ratio < 0.45f)
			{
				const PxReal denom = fmaxf(ratio, 0.25f);
				const PxReal boost = PxClamp(1.0f / denom, 1.0f, 4.0f);
				const PxReal newScale = PxMin(128.0f, proxy.effScale * boost);
				if (newScale > proxy.effScale * 1.05f)
					anyBoosted = true;
				if (newScale != proxy.effScale)
				{
					proxy.effScale = newScale;
					proxy.applied |= 2u;
				}
			}
		}
	}

	if (needPullback)
		artiBlock.mStateDirty[lane] = PxgArtiStateDirtyFlag::eHAS_IMPULSES;
	if (anyBoosted && iter.artiAnyScaleBoosted)
		atomicExch(iter.artiAnyScaleBoosted, 1u);
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneSyncLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	PxU32 allowPoseSnap)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid != 0u)
		return;

	const PxU32 linkSlot = blockIdx.x * blockDim.x + threadIdx.x;
	if (linkSlot >= iter.totalArtiLinks)
		return;

	AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];
	if (!proxy.hasEffMass)
		return;

	const PxU32 a = proxy.artiIndex;
	const PxU32 l = proxy.linkIndex;
	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 blockIdxArti = a >> 5;
	const PxU32 lane = a & 31u;
	const PxU32 maxLinks = artiDesc->mMaxLinksPerArticulation;
	const PxgArticulationBlockLinkData& artiLink = artiDesc->mArticulationLinkBlocks[blockIdxArti * maxLinks + l];
	const PxU32 b = iter.numRigidBodies + linkSlot;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invDt2 = invDt * invDt;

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
	avbdFs::readFsLinkVelocity(artiLink, lane, vLin, vAng, iter.counters);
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

extern "C" __global__ void avbdGpuFeatherstoneCommitLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	const nativeJoint::Program jobs = *jobsPtr;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid != 0u)
		return;
	if (jobs.count == 0u && iter.nbActiveArticulations == 0u &&
		loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED)
		return;

	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 maxLinks = artiDesc ? artiDesc->mMaxLinksPerArticulation : 0u;
	for (PxU32 b = tid; b < iter.totalBodies; b += stride)
	{
		if (b < iter.numRigidBodies)
		{
			if (iter.livePoses[b].isDynamic && iter.bodiesCold[b].pairLane != 0u)
				nativeJoint::commitCoupledBodyVelocity(iter, b, invDt);
		}
		else
		{
			const PxU32 linkSlot = b - iter.numRigidBodies;
			const AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];
			if (proxy.hasEffMass && artiDesc)
			{
				const PxU32 a = proxy.artiIndex;
				const PxU32 l = proxy.linkIndex;
				const PxgArticulationBlockLinkData& artiLink = artiDesc->mArticulationLinkBlocks[(a >> 5) * maxLinks + l];
				PxVec3 vLin, vAng;
				avbdFs::readFsLinkVelocity(artiLink, a & 31u, vLin, vAng, iter.counters);
				iter.bodiesCold[b].velocity = vLin;
				iter.bodiesCold[b].angularVelocity = vAng;
				iter.velocities[b] = { vLin, vAng };
			}
			else
			{
				const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
				iter.velocities[b] = { bc.velocity, bc.angularVelocity };
			}
		}
	}

	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		nativeJoint::commitGeneralJointWriteback(jobs, *solverCoreDesc, iter, jid, dt);
}

// Non-cooperative Featherstone step kernels enabling CUDA Graph capture at generalBlocks > 1
// (256-1024+ parallel RC environments with zero cooperative launch barriers).
extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepRefloorLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	const nativeJoint::Program jobs = *jobsPtr;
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

// Same color, same local solve. Distribute a long soft CSR segment across
// a warp without launching another kernel or allocating a second work list.
__device__ inline void avbdSolvePrimalColor(const nativeJoint::Program& jobs, const IterativeSolveDataAvbd& iter,
	PxU32 begin, PxU32 end, PxU32 tid, PxU32 stride, AvbdGpuLivePose* poses, PxReal invH2)
{
	const PxU32 dense = 8u;
	if (!iter.softCouplingCounts || !iter.softCouplingCounters || iter.softCouplingCounters->numDynamicRows < dense)
	{
		for (PxU32 k = begin + tid; k < end; k += stride)
			if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, jobs.genColorBodies[k], poses, invH2))
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		return;
	}
	// Stripe consecutive bodies across warps even for a short color. Each
	// body is read once, then handled by its lane or by the entire warp.
	const PxU32 lane = tid & 31u;
	for (PxU32 tile = begin + tid / 32u; tile < end; tile += stride)
	{
		const PxU32 k = tile + lane * (stride / 32u);
		const PxU32 b = k < end ? jobs.genColorBodies[k] : 0u;
		const bool useWarp = k < end && iter.softCouplingCounts[b] >= dense;
		PxU32 mask = __ballot_sync(0xffffffffu, useWarp);
		if (k < end && !useWarp && !nativeJoint::solveGeneralPrimalBody(jobs, iter, b, poses, invH2))
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		for (; mask; mask &= mask - 1u)
		{
			const PxU32 body = __shfl_sync(0xffffffffu, b, __ffs(mask) - 1);
			if (!nativeJoint::solveGeneralPrimalBody(jobs, iter, body, poses, invH2, true) && lane == 0u)
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}
	}
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepPrimalColorLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr,
	const PxU32 colorIdx)
{
	const nativeJoint::Program jobs = *jobsPtr;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		__any_sync(0xffffffffu, loadVolatile(&iter.counters->invalid) != 0u))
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

	avbdSolvePrimalColor(jobs, iter, cBegin, cEnd, tid, stride, poses, invH2);
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStepPrimalTailLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr,
	const PxU32 startColor)
{
	const nativeJoint::Program jobs = *jobsPtr;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (__syncthreads_or(loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED ||
		loadVolatile(&iter.counters->invalid) != 0u))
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
		avbdSolvePrimalColor(jobs, iter, cBegin, cEnd, threadIdx.x, blockDim.x, poses, invH2);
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
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	const nativeJoint::Program jobs = *jobsPtr;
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
	const nativeJoint::Program* PX_RESTRICT jobsPtr,
	const PxU32 isLastSweep)
{
	const nativeJoint::Program jobs = *jobsPtr;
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
		const PxU32 rFlags = iter.rowsPrimal[r].flags;
		if (!(rFlags & eAVBD_GPU_ROW_COUPLED_JOINT))
			continue;
		if (!(rFlags & eAVBD_GPU_ROW_FS_SELF))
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

// Cold Armijo line search for frictionless static-contact articulation link proxies (outlined for zero hot-path spill).
__device__ __noinline__ void runStaticArtiLineSearch(
	PxU32 b, const AvbdGpuArtiProxy& proxy, PxVec3 targetP, PxQuat targetQ,
	PxU32 cBegin, PxU32 cEnd, const PxTransform& pose, PxVec3 dp, PxVec3 dth,
	PxVec3 gradLin, PxVec3 gradAng, PxReal initialEnergy,
	AvbdGpuLivePose* PX_RESTRICT poses, const IterativeSolveDataAvbd& iter)
{
	PxReal fraction = 1.0f;
	for (PxU32 search = 0u; search < 4u; ++search)
	{
		PxTransform cand = pose;
		avbdApplyDelta(cand, dp * fraction, dth * fraction);
		if (cand.isFinite())
		{
			const PxVec3 accDp = cand.p - pose.p;
			const PxVec3 accDth = nativeJoint::avbdGenAcceptedRotDisp(pose.q, cand.q);
			const PxReal slope = gradLin.dot(accDp) + gradAng.dot(accDth);
			const PxVec3 dpC = cand.p - targetP;
			const PxVec3 dthC = avbdGpuQuatLogWorld(targetQ, cand.q);
			const PxReal xc[6] = { dpC.x, dpC.y, dpC.z, dthC.x, dthC.y, dthC.z };
			PxReal trialEnergy = 0.0f;
			#pragma unroll
			for (int rr = 0; rr < 6; ++rr)
			{
				PxReal rs = 0.0f;
				#pragma unroll
				for (int cc = 0; cc < 6; ++cc)
					rs += proxy.effMassInvH2(PxU32(rr), PxU32(cc)) * xc[cc];
				trialEnergy += 0.5f * xc[rr] * rs + xc[rr] * proxy.forceBias[rr];
			}
			for (PxU32 slot = cBegin; slot < cEnd; ++slot)
			{
				const PxU32 rowIdx = iter.bodyRowIndices[slot];
				const AvbdGpuRowPrimal& row = iter.rowsPrimal[rowIdx];
				const AvbdGpuDual& dual = iter.duals[rowIdx];
				const bool side = (row.bodyB == b);
				const PxVec3 p0 = (!side)
					? ((row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) ? cand.p : (cand.p + cand.q.rotate(row.normalArmA)))
					: row.normalArmA;
				const PxVec3 p1 = side
					? ((row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) ? cand.p : (cand.p + cand.q.rotate(row.normalArmB)))
					: row.normalArmB;
				const PxReal cx = row.n.dot(p0 - p1) + row.normalBias;
				trialEnergy += nativeJoint::avbdBoundedRowEnergyFloat(cx, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
			}
			if (PxIsFinite(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
			{
				poses[b].p = cand.p;
				poses[b].q = cand.q;
				return;
			}
		}
		fraction *= 0.5f;
	}
}

// Lean zero-stack inline primal contact solve for static-contact articulation link proxies.
__device__ __forceinline__ bool solveStaticArtiContactPrimal(
	PxU32 b, const AvbdGpuArtiProxy& proxy, PxVec3 targetP, PxQuat targetQ, bool poseAtTarget,
	PxU32 cBegin, PxU32 cEnd, AvbdGpuLivePose* PX_RESTRICT poses, const IterativeSolveDataAvbd& iter)
{
	PxTransform pose;
	if (poseAtTarget)
	{
		pose = PxTransform(targetP, targetQ);
	}
	else
	{
		const AvbdGpuLivePose lp = poses[b];
		pose = PxTransform(lp.p, lp.q);
	}

	PxReal h[21];
	PxReal rhs[6];
	PxReal initialEnergy = 0.0f;
	if (poseAtTarget)
	{
		#pragma unroll
		for (int rr = 0; rr < 6; ++rr)
		{
			#pragma unroll
			for (int cc = rr; cc < 6; ++cc)
				h[symIdx(rr, cc)] = proxy.effMassInvH2(PxU32(rr), PxU32(cc));
			rhs[rr] = -proxy.forceBias[rr];
		}
	}
	else
	{
		const PxVec3 dp0 = pose.p - targetP;
		const PxVec3 dth0 = avbdGpuQuatLogWorld(targetQ, pose.q);
		const PxReal x0[6] = { dp0.x, dp0.y, dp0.z, dth0.x, dth0.y, dth0.z };
		#pragma unroll
		for (int rr = 0; rr < 6; ++rr)
		{
			PxReal rowSum = 0.0f;
			#pragma unroll
			for (int cc = 0; cc < 6; ++cc)
			{
				const PxReal mrc = proxy.effMassInvH2(PxU32(rr), PxU32(cc));
				rowSum += mrc * x0[cc];
				if (cc >= rr)
					h[symIdx(rr, cc)] = mrc;
			}
			rhs[rr] = -(proxy.forceBias[rr] + rowSum);
			initialEnergy += 0.5f * x0[rr] * rowSum + x0[rr] * proxy.forceBias[rr];
		}
	}

	bool scalarObjective = true;
	for (PxU32 slot = cBegin; slot < cEnd; ++slot)
	{
		const PxU32 rowIdx = iter.bodyRowIndices[slot];
		const AvbdGpuRowPrimal& row = iter.rowsPrimal[rowIdx];
		const AvbdGpuDual& dual = iter.duals[rowIdx];
		const bool side = (row.bodyB == b);
		const PxU32 other = side ? row.bodyA : row.bodyB;
		const bool zeroNArms = (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u;
		const bool sameArms = (row.flags & eAVBD_GPU_ROW_SAME_ARMS) != 0u;
		const bool hasFriction = (row.friction > 0.0f);
		const PxVec3 t1 = hasFriction ? row.n.cross(row.t0) : PxVec3(0.0f);

		AvbdGpuLivePose otherPose;
		const bool hasOther = (other != PX_MAX_U32);
		if (hasOther)
			otherPose = poses[other];

		PxVec3 normalArm(0.0f);
		PxVec3 myNormalPt = pose.p;
		PxVec3 otherNormalPt;
		if (zeroNArms)
		{
			otherNormalPt = (hasOther && other != 0u) ? otherPose.p : (side ? row.normalArmA : row.normalArmB);
		}
		else
		{
			normalArm = pose.q.rotate(side ? row.normalArmB : row.normalArmA);
			myNormalPt = pose.p + normalArm;
			const PxVec3& otherLocalNArm = side ? row.normalArmA : row.normalArmB;
			otherNormalPt = hasOther ? (otherPose.p + otherPose.q.rotate(otherLocalNArm)) : otherLocalNArm;
		}

		const PxVec3 nDiff = side ? (otherNormalPt - myNormalPt) : (myNormalPt - otherNormalPt);
		PxVec3 tangentArm = normalArm;
		PxVec3 coord(row.n.dot(nDiff) + row.normalBias, 0.0f, 0.0f);
		if (hasFriction)
		{
			scalarObjective = false;
			if (sameArms)
			{
				coord.y = row.t0.dot(nDiff) + row.tangentBias0;
				coord.z = t1.dot(nDiff) + row.tangentBias1;
			}
			else
			{
				tangentArm = pose.q.rotate(side ? row.tangentArmB : row.tangentArmA);
				const PxVec3 myTPt = pose.p + tangentArm;
				const PxVec3& otherLocalTArm = side ? row.tangentArmA : row.tangentArmB;
				const PxVec3 otherTPt = hasOther ? (otherPose.p + otherPose.q.rotate(otherLocalTArm)) : otherLocalTArm;
				const PxVec3 tDiff = side ? (otherTPt - myTPt) : (myTPt - otherTPt);
				coord.y = row.t0.dot(tDiff) + row.tangentBias0;
				coord.z = t1.dot(tDiff) + row.tangentBias1;
			}
		}
		else if (scalarObjective)
		{
			initialEnergy += nativeJoint::avbdBoundedRowEnergyFloat(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
		}

		bool stick = false;
		const PxVec3 f = avbdRowForce(row, dual, coord, stick);
		const PxVec3 vn = side ? -row.n : row.n;
		if (!(f.x < 0.0f))
		{
			if (zeroNArms)
				avbdAccumPrimalRow3(h, rhs, vn, dual.penalty.x, 0.0f);
			else
				avbdAccumPrimalRow6(h, rhs, vn, normalArm, dual.penalty.x, 0.0f);
			continue;
		}
		if (zeroNArms)
			avbdAccumPrimalRow3(h, rhs, vn, dual.penalty.x, f.x);
		else
			avbdAccumPrimalRow6(h, rhs, vn, normalArm, dual.penalty.x, f.x);

		if (hasFriction)
		{
			const PxVec3 vt0 = side ? -row.t0 : row.t0;
			const PxVec3 vt1 = side ? -t1 : t1;
			avbdAccumPrimalRow6(h, rhs, vt0, tangentArm, dual.penalty.y, f.y);
			avbdAccumPrimalRow6(h, rhs, vt1, tangentArm, dual.penalty.z, f.z);
		}
	}

	const PxVec3 gradLin(-rhs[0], -rhs[1], -rhs[2]);
	const PxVec3 gradAng(-rhs[3], -rhs[4], -rhs[5]);
	PxReal x[6];
	if (!nativeJoint::avbdGeneralLdlt6Float(h, rhs, 0u, x))
		return false;

	PxVec3 dp(x[0], x[1], x[2]);
	PxVec3 dth(x[3], x[4], x[5]);
	const PxReal angMag = dth.magnitude();
	if (angMag > nativeJoint::AVBD_GEN_MAX_ROT_STEP)
	{
		const PxReal sc = nativeJoint::AVBD_GEN_MAX_ROT_STEP / angMag;
		dp *= sc;
		dth *= sc;
	}

	if (scalarObjective)
	{
		runStaticArtiLineSearch(b, proxy, targetP, targetQ, cBegin, cEnd, pose, dp, dth, gradLin, gradAng, initialEnergy, poses, iter);
		return true;
	}

	avbdApplyDelta(pose, dp, dth);
	if (!pose.isFinite())
		return false;
	poses[b].p = pose.p;
	poses[b].q = pose.q;
	return true;
}

// Fused 1-thread-per-link [optional Sync] + Refloor + Inline Primal + Inline Dual + Harvest for
// independent static-contact Featherstone articulations (full SM occupancy, zero ABI stack spill).
extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuFeatherstoneStaticStepHarvestLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxU32 doSyncFirst)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&iter.counters->invalid) != 0u)
		return;

	const PxU32 linkSlot = blockIdx.x * blockDim.x + threadIdx.x;
	if (linkSlot == 0u && iter.artiAnyScaleBoosted)
		*iter.artiAnyScaleBoosted = 0u;
	if (linkSlot >= iter.totalArtiLinks)
		return;

	const PxU32 b = iter.numRigidBodies + linkSlot;
	const PxU32 cBegin = iter.bodyOffsets[b];
	const PxU32 cEnd = iter.bodyOffsets[b + 1u];
	AvbdGpuArtiProxy& proxy = iter.artiProxies[linkSlot];

	if (doSyncFirst == 0u && cBegin < cEnd)
	{
		for (PxU32 s = cBegin; s < cEnd; ++s)
			iter.rowsPrimal[iter.bodyRowIndices[s]].flags |= PxU32(eAVBD_GPU_ROW_COUPLED_JOINT);
	}

	if (cBegin == cEnd || !proxy.hasEffMass)
	{
		proxy.applied = 0u;
		return;
	}

	const PxU32 a = proxy.artiIndex;
	const PxU32 l = proxy.linkIndex;
	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 blockIdxArti = a >> 5;
	const PxU32 lane = a & 31u;
	const PxU32 maxLinks = artiDesc->mMaxLinksPerArticulation;
	PxgArticulationBlockData& artiBlock = artiDesc->mArticulationBlocks[blockIdxArti];
	PxgArticulationBlockLinkData& artiLink = artiDesc->mArticulationLinkBlocks[blockIdxArti * maxLinks + l];
	const PxU32 linkBase = iter.artiActiveLinkOffsets[a];
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	const PxReal omega = iter.artiProxies[linkBase].treeOmega;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	PxVec3 targetP;
	PxQuat targetQ;
	if (doSyncFirst != 0u)
	{
		const bool scaleChanged = (proxy.applied & 2u) != 0u;
		AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		PxVec3 vLin, vAng;
		avbdFs::readFsLinkVelocity(artiLink, lane, vLin, vAng, iter.counters);
		bc.velocity = vLin;
		bc.angularVelocity = vAng;

		targetP = bc.startPose.p + vLin * dt;
		targetQ = (avbdGpuExpWorldQuat(vAng * dt) * bc.startPose.q).getNormalized();
		proxy.fsPos = targetP;
		proxy.fsRot = targetQ;

		if (scaleChanged)
		{
			AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
			avbdFs::refreshProxyMetric(proxy, bp, bc, invH2);
			bp.target = targetP;
			bp.rotationTarget = targetQ;
			iter.bodiesPrimal[b] = bp;
		}
		else
		{
			iter.bodiesPrimal[b].target = targetP;
			iter.bodiesPrimal[b].rotationTarget = targetQ;
		}

		proxy.forceBias[0] = proxy.impLin.x * invDt;
		proxy.forceBias[1] = proxy.impLin.y * invDt;
		proxy.forceBias[2] = proxy.impLin.z * invDt;
		proxy.forceBias[3] = proxy.impAng.x * invDt;
		proxy.forceBias[4] = proxy.impAng.y * invDt;
		proxy.forceBias[5] = proxy.impAng.z * invDt;

		poses[b].p = targetP;
		poses[b].q = targetQ;

		if (scaleChanged)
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
		}
	}
	else
	{
		targetP = proxy.fsPos;
		targetQ = proxy.fsRot;
	}

	if (!solveStaticArtiContactPrimal(b, proxy, targetP, targetQ, doSyncFirst != 0u, cBegin, cEnd, poses, iter))
	{
		atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		return;
	}
	for (PxU32 s = cBegin; s < cEnd; ++s)
		avbdUpdateDualRow(iter.bodyRowIndices[s], poses, iter, dt);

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
			sum += proxy.movEffMass(r, c) * dx[c];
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
		addSpatialVector(artiLink.mScratchImpulse, negImp, lane);
		addSpatialVector(artiLink.mSolverSpatialImpulse, negImp, lane);
		PxU32* dirtyWords = reinterpret_cast<PxU32*>(artiBlock.mStateDirty);
		atomicOr(&dirtyWords[lane >> 2], PxU32(PxgArtiStateDirtyFlag::eHAS_IMPULSES) << ((lane & 3u) * 8u));
	}
}

} // namespace physx

#endif // PXG_AVBD_FEATHERSTONE_CUH
