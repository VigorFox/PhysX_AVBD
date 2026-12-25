// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// Included at the bottom of avbdSolver.cu.
//
// Embedded Havok/Newton-style ADMM / Block-GS coupling between GPU AVBD and
// PhysX native PxgArticulationCore (Featherstone), matching CPU Phase 1
// (DyAvbdFeatherstoneCoupling.inl) with zero per-iteration host syncs.

#pragma once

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
	PxVec3& angVel)
{
	const Cm::UnAlignedSpatialVector mv = loadSpatialVector(linkBlock.mMotionVelocity, lane);
	angVel = mv.top;
	linVel = mv.bottom;
	if (!linVel.isFinite())
		linVel = PxVec3(0.0f);
	if (!angVel.isFinite())
		angVel = PxVec3(0.0f);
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
	avbdFs::readFsLinkVelocity(linkBlock, lane, linVel, angVel);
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
		if (w.flags & nativeJoint::eWORK_DISABLED)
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
		if (!nativeJoint::refreshGeneralJoint(jobs, iter, jid, true, dt, invDt))
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
	}
	avbdGridSync();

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

	// 0) Folded contact penalty refloor if previous Featherstone adapt boosted any link proxy scale.
	if (numRows > 0u && iter.artiAnyScaleBoosted && loadVolatile(iter.artiAnyScaleBoosted) != 0u)
	{
		for (PxU32 r = tid; r < numRows; r += stride)
		{
			const AvbdGpuRowPrimal& rowP = iter.rowsPrimal[r];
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
			if (!nativeJoint::refreshGeneralJoint(jobs, iter, jid, false, dt, invDt))
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}
		avbdGridSync();

		// 3) Update contact and joint dual multipliers.
		for (PxU32 r = tid; r < numRows; r += stride)
			avbdUpdateDualRowNoInline(r, poses, iter, dt);
		for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		{
			if (!nativeJoint::updateGeneralJointDual(jobs, iter, jid, invH2))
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
		avbdFs::readFsLinkVelocity(artiLinks[l], lane, vLin, vAng);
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
		avbdFs::readFsLinkVelocity(artiLinks[l], lane, vLin, vAng);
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

extern "C" __global__ void avbdGpuFeatherstoneRefloorLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid != 0u)
		return;
	if (!iter.artiAnyScaleBoosted || *iter.artiAnyScaleBoosted == 0u)
		return;

	const PxU32 numRows = iter.counters->numRows;
	const PxReal dt = sharedDesc->dt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	for (PxU32 r = tid; r < numRows; r += stride)
	{
		const AvbdGpuRowPrimal& rowP = iter.rowsPrimal[r];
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
		const PxReal wN = avbdRowMobilityCold(iter.bodiesCold, iter.livePoses, rowP, rowP.n, false);
		if (wN > 0.0f && dt > 0.0f)
			avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
		if (dual.force.x < 0.0f)
			avbdConditionRowTangents(iter.bodiesCold, iter.livePoses, rowP, rowP.n.cross(rowP.t0), dt, dual);
		iter.duals[r] = dual;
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

} // namespace physx
