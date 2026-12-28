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

__device__ __forceinline__ void zeroAccum(AvbdSoftRigidAccum* PX_RESTRICT accum,
	PxU32 numRigidBodies, PxU32 tid, PxU32 stride, bool clearTouched)
{
	if (!accum)
		return;
	for (PxU32 b = tid; b < numRigidBodies; b += stride)
	{
		AvbdSoftRigidAccum& a = accum[b];
		#pragma unroll
		for (int i = 0; i < 6; ++i)
			a.rhs[i] = 0.0;
		#pragma unroll
		for (int i = 0; i < 21; ++i)
			a.h[i] = 0.0;
		if (clearTouched)
		{
			a.touched = 0u;
			a.pad = 0u;
		}
	}
}

__device__ __forceinline__ void atomicAccumContact(AvbdSoftRigidAccum& acc,
	const PxVec3& fOnRigid, const PxVec3& rArm, const PxVec3& n, PxReal kn, PxReal kt)
{
	const PxVec3 tau = rArm.cross(fOnRigid);
	atomicAdd(&acc.rhs[0], double(fOnRigid.x));
	atomicAdd(&acc.rhs[1], double(fOnRigid.y));
	atomicAdd(&acc.rhs[2], double(fOnRigid.z));
	atomicAdd(&acc.rhs[3], double(tau.x));
	atomicAdd(&acc.rhs[4], double(tau.y));
	atomicAdd(&acc.rhs[5], double(tau.z));

	if (kn > 0.0f || kt > 0.0f)
	{
		double localH[21];
		#pragma unroll
		for (int i = 0; i < 21; ++i)
			localH[i] = 0.0;
		PxVec3 t0, t1;
		avbdOrthonormalBasis(n, t0, t1);
		const PxVec3 axes[3] = { n, t0, t1 };
		const PxReal ks[3] = { kn, kt, kt };
		for (int ax = 0; ax < 3; ++ax)
		{
			const double kVal = double(ks[ax]);
			if (!(kVal > 0.0))
				continue;
			const PxVec3& u = axes[ax];
			const PxVec3 w = rArm.cross(u);
			const double jv[6] = { double(u.x), double(u.y), double(u.z), double(w.x), double(w.y), double(w.z) };
			#pragma unroll
			for (int a = 0; a < 6; ++a)
			{
				const double kJa = kVal * jv[a];
				#pragma unroll
				for (int c = a; c < 6; ++c)
					localH[symIdx(a, c)] += kJa * jv[c];
			}
		}
		#pragma unroll
		for (int i = 0; i < 21; ++i)
			if (localH[i] != 0.0)
				atomicAdd(&acc.h[i], localH[i]);
	}
	atomicExch(&acc.touched, 1u);
}

__device__ __noinline__ void solveCoupledRigids(IterativeSolveDataAvbd& iter,
	const AvbdSoftRigidAccum* PX_RESTRICT accum, PxU32 numRigidBodies, PxU32 tid, PxU32 stride,
	bool useSubstep = false, PxReal massScale = 1.0f)
{
	if (!accum)
		return;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;
	const double mScaleD = double(massScale);
	for (PxU32 b = 1u + tid; b < numRigidBodies; b += stride)
	{
		const AvbdSoftRigidAccum& acc = accum[b];
		if (!acc.touched)
			continue;
		const AvbdGpuLivePose lp = poses[b];
		if (!lp.isDynamic)
			continue;

		const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
		const PxVec3 targetP = useSubstep ? PxVec3(acc.subTargetP[0], acc.subTargetP[1], acc.subTargetP[2]) : bp.target;
		const PxQuat targetQ = useSubstep ? PxQuat(acc.subTargetQ[0], acc.subTargetQ[1], acc.subTargetQ[2], acc.subTargetQ[3]) : bp.rotationTarget;
		PxTransform pose(lp.p, lp.q);

		double h[21];
		double rhs[6];
		#pragma unroll
		for (int i = 0; i < 21; ++i)
			h[i] = acc.h[i];

		if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
			(b - iter.numRigidBodies) < iter.totalArtiLinks &&
			iter.artiProxies[b - iter.numRigidBodies].hasEffMass != 0u)
		{
			const AvbdGpuArtiProxy& proxy = iter.artiProxies[b - iter.numRigidBodies];
			const PxVec3 dpF = pose.p - targetP;
			const PxVec3 dthF = avbdGpuQuatLogWorld(targetQ, pose.q);
			const double x[6] = {
				double(dpF.x), double(dpF.y), double(dpF.z),
				double(dthF.x), double(dthF.y), double(dthF.z)
			};
			for (int rr = 0; rr < 6; ++rr)
			{
				double gr = double(proxy.forceBias[rr]);
				for (int cc = 0; cc < 6; ++cc)
				{
					const double mrc = double(proxy.effMassInvH2[rr][cc]) * mScaleD;
					gr += mrc * x[cc];
					if (cc >= rr)
						h[symIdx(rr, cc)] += mrc;
				}
				rhs[rr] = -gr + acc.rhs[rr];
			}
		}
		else
		{
			PxMat33T<double> inertiaD;
			inertiaD.column0 = PxVec3T<double>(double(bp.i00) * mScaleD, double(bp.i01) * mScaleD, double(bp.i02) * mScaleD);
			inertiaD.column1 = PxVec3T<double>(double(bp.i01) * mScaleD, double(bp.i11) * mScaleD, double(bp.i12) * mScaleD);
			inertiaD.column2 = PxVec3T<double>(double(bp.i02) * mScaleD, double(bp.i12) * mScaleD, double(bp.i22) * mScaleD);
			const PxQuatT<double> qTargetD(double(targetQ.x), double(targetQ.y),
				double(targetQ.z), double(targetQ.w));
			const PxQuatT<double> qPoseD(double(pose.q.x), double(pose.q.y), double(pose.q.z), double(pose.q.w));
			const AvbdRotationPotentialT<double> rotation = avbdRotationInertialPotential<double>(qTargetD, qPoseD, inertiaD);

			const double massInvH2D = double(bp.massInvH2) * mScaleD;
			rhs[0] = -(double(pose.p.x) - double(targetP.x)) * massInvH2D + acc.rhs[0];
			rhs[1] = -(double(pose.p.y) - double(targetP.y)) * massInvH2D + acc.rhs[1];
			rhs[2] = -(double(pose.p.z) - double(targetP.z)) * massInvH2D + acc.rhs[2];
			rhs[3] = -rotation.gradient.x + acc.rhs[3];
			rhs[4] = -rotation.gradient.y + acc.rhs[4];
			rhs[5] = -rotation.gradient.z + acc.rhs[5];

			h[symIdx(0, 0)] += massInvH2D;
			h[symIdx(1, 1)] += massInvH2D;
			h[symIdx(2, 2)] += massInvH2D;
			h[symIdx(3, 3)] += rotation.gaussNewton[0][0];
			h[symIdx(3, 4)] += rotation.gaussNewton[0][1];
			h[symIdx(3, 5)] += rotation.gaussNewton[0][2];
			h[symIdx(4, 4)] += rotation.gaussNewton[1][1];
			h[symIdx(4, 5)] += rotation.gaussNewton[1][2];
			h[symIdx(5, 5)] += rotation.gaussNewton[2][2];
		}

		// Include incident rigid-rigid / rigid-static contacts so coupled bodies respect floors and other rigids.
		const PxU32 cBegin = (iter.bodyRowCounts[b] > 0u) ? iter.bodyOffsets[b] : 0u;
		const PxU32 cEnd = (iter.bodyRowCounts[b] > 0u) ? iter.bodyOffsets[b + 1u] : 0u;
		for (PxU32 slot = cBegin; slot < cEnd; ++slot)
		{
			const PxU32 rowIdx = iter.bodyRowIndices[slot];
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[rowIdx];
			const AvbdGpuDual& dual = iter.duals[rowIdx];
			const PxVec3 t1 = row.n.cross(row.t0);
			bool stick = false;
			const PxVec3 f = avbdRowForce(row, dual, avbdRowCoordinates(poses, row, t1), stick);

			const bool side = (row.bodyB == b);
			const PxU32 numAxes = (row.friction > 0.0f) ? 3u : 1u;
			const PxVec3 axes[3] = { row.n, row.t0, t1 };
			const PxVec3& localNArm = side ? row.normalArmB : row.normalArmA;
			const PxVec3 normalArm = (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) ? PxVec3(0.0f) : pose.q.rotate(localNArm);
			const PxVec3 tangentArm = (row.flags & eAVBD_GPU_ROW_SAME_ARMS)
				? pose.q.rotate(localNArm)
				: pose.q.rotate(side ? row.tangentArmB : row.tangentArmA);
			for (PxU32 axis = 0u; axis < numAxes; ++axis)
			{
				const PxVec3 v = side ? -axes[axis] : axes[axis];
				const PxVec3 w = (axis ? tangentArm : normalArm).cross(v);
				const double jv[6] = { double(v.x), double(v.y), double(v.z), double(w.x), double(w.y), double(w.z) };
				const double pen = double(dual.penalty[axis]);
				const double fAxis = double(f[axis]);
				#pragma unroll
				for (int a = 0; a < 6; ++a)
				{
					rhs[a] -= jv[a] * fAxis;
					const double penJa = pen * jv[a];
					#pragma unroll
					for (int k = a; k < 6; ++k)
						h[symIdx(a, k)] += penJa * jv[k];
				}
			}
		}

		PxReal x[6];
		if (!nativeJoint::avbdGeneralLdlt6Double(h, rhs, bp.lockFlags, x))
		{
			atomicOr(&iter.counters->invalid, 1u);
			continue;
		}
		PxVec3 dp(x[0], x[1], x[2]);
		PxVec3 dth(x[3], x[4], x[5]);
		const PxReal angMag = dth.magnitude();
		if (angMag > 0.5f)
		{
			const PxReal sc = 0.5f / angMag;
			dp *= sc;
			dth *= sc;
		}
		avbdApplyDelta(pose, dp, dth);
		if (pose.isFinite())
		{
			poses[b].p = pose.p;
			poses[b].q = pose.q;
		}
		else
		{
			atomicOr(&iter.counters->invalid, 1u);
		}
	}
}

__device__ __noinline__ void commitCoupledRigids(IterativeSolveDataAvbd& iter,
	const AvbdSoftRigidAccum* PX_RESTRICT accum, PxU32 numRigidBodies, PxU32 hasJoints,
	PxReal invDt, bool failed, PxU32 tid, PxU32 stride, bool useSubstep = false, PxReal invH = 0.0f)
{
	if (!accum)
		return;
	if (failed)
	{
		if (tid == 0u)
			atomicOr(&iter.counters->invalid, 2u);
		return;
	}

	for (PxU32 b = 1u + tid; b < numRigidBodies; b += stride)
	{
		const AvbdSoftRigidAccum& acc = accum[b];
		if (!acc.touched)
			continue;
		if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies)
			continue;
		const AvbdGpuLivePose lp = iter.livePoses[b];
		if (!lp.isDynamic)
			continue;
		AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		const PxVec3 refP = useSubstep ? PxVec3(acc.subStartP[0], acc.subStartP[1], acc.subStartP[2]) : bc.startPose.p;
		const PxQuat refQ = useSubstep ? PxQuat(acc.subStartQ[0], acc.subStartQ[1], acc.subStartQ[2], acc.subStartQ[3]) : bc.startPose.q;
		const PxReal rate = useSubstep ? invH : invDt;
		const PxVec3 vLin = maskLockedLinear((lp.p - refP) * rate, bc.lockFlags);
		const PxVec3 vAng = maskLockedAngular(avbdQuatDeltaApply(refQ, lp.q) * rate, bc.lockFlags);
		// Always update unconstrained target/velocity so subsequent deformables in a multi-actor
		// scene (or Mode A/B/C joints) compose cleanly on top of this impulse.
		iter.bodiesPrimal[b].target = lp.p;
		iter.bodiesPrimal[b].rotationTarget = lp.q;
		bc.velocity = vLin;
		bc.angularVelocity = vAng;
		if (!hasJoints)
		{
			bc.pairLane = 1u;
			iter.velocities[b] = { vLin, vAng };
		}
	}
	avbdGridSync();

	if (!hasJoints)
	{
		const PxU32 numRows = loadVolatile(&iter.counters->numRows);
		for (PxU32 r = tid; r < numRows; r += stride)
		{
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
			const PxU32 bA = row.bodyA;
			const PxU32 bB = row.bodyB;
			const bool dynA = (bA < iter.totalBodies) && (iter.livePoses[bA].isDynamic != 0u);
			const bool dynB = (bB < iter.totalBodies) && (iter.livePoses[bB].isDynamic != 0u);
			const bool coupledA = dynA && (iter.bodiesCold[bA].pairLane != 0u);
			const bool coupledB = dynB && (iter.bodiesCold[bB].pairLane != 0u);
			if ((coupledA || coupledB) && (!dynA || coupledA) && (!dynB || coupledB))
				iter.rowsPrimal[r].flags |= PxU32(eAVBD_GPU_ROW_COUPLED_JOINT);
		}
		avbdGridSync();
	}
}

__device__ __forceinline__ void refreshClothDynamicRows(const SurfaceTable& t,
	const IterativeSolveDataAvbd& iter, PxU32 tid, PxU32 stride)
{
	const PxU32 n = PxMin(*t.nrRows, t.capacity);
	for (PxU32 i = tid; i < n; i += stride)
	{
		SurfaceRigidRow& row = t.rows[i];
		if (row.arity == 0u || !row.isDynamic)
			continue;
		const AvbdGpuLivePose lp = iter.livePoses[row.body];
		row.rigidTravel = lp.p + lp.q.rotate(row.localAnchor) - row.startAnchor;
		row.normal = lp.q.rotate(row.localNormal);
	}
	if (t.attachRows && t.attachCount)
	{
		for (PxU32 a = tid; a < t.attachCount; a += stride)
		{
			SurfaceAttachRow& row = t.attachRows[a];
			if (row.arity == 0u || !row.isDynamic)
				continue;
			const AvbdGpuLivePose lp = iter.livePoses[row.body];
			row.targetWorld = lp.p + lp.q.rotate(row.localAnchor);
		}
	}
}

__device__ __noinline__ void initClothSubstepRigids(const SurfaceTable& t,
	IterativeSolveDataAvbd& iter, PxReal invDt, PxU32 tid, PxU32 stride)
{
	const PxU32 n = PxMin(*t.nrRows, t.capacity);
	for (PxU32 i = tid; i < n; i += stride)
	{
		const SurfaceRigidRow& row = t.rows[i];
		if (row.arity != 0u && row.isDynamic && row.body < t.numRigidBodies)
			atomicExch(&t.rigidAccum[row.body].touched, 1u);
	}
	if (t.attachRows && t.attachCount)
	{
		for (PxU32 a = tid; a < t.attachCount; a += stride)
		{
			const SurfaceAttachRow& row = t.attachRows[a];
			if (row.arity != 0u && row.isDynamic && row.body < t.numRigidBodies)
				atomicExch(&t.rigidAccum[row.body].touched, 1u);
		}
	}
	avbdGridSync();
	for (PxU32 b = 1u + tid; b < t.numRigidBodies; b += stride)
	{
		AvbdSoftRigidAccum& acc = t.rigidAccum[b];
		if (!acc.touched)
			continue;
		const AvbdGpuLivePose lp = iter.livePoses[b];
		if (!lp.isDynamic)
			continue;
		const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		const AvbdGpuBodyPrimal& bp = iter.bodiesPrimal[b];
		const PxVec3 vLin = (bp.target - bc.startPose.p) * invDt;
		const PxVec3 vAng = avbdQuatDeltaApply(bc.startPose.q, bp.rotationTarget) * invDt;
		acc.subStartP[0] = bc.startPose.p.x; acc.subStartP[1] = bc.startPose.p.y; acc.subStartP[2] = bc.startPose.p.z;
		acc.subStartQ[0] = bc.startPose.q.x; acc.subStartQ[1] = bc.startPose.q.y; acc.subStartQ[2] = bc.startPose.q.z; acc.subStartQ[3] = bc.startPose.q.w;
		acc.subVelLin[0] = vLin.x; acc.subVelLin[1] = vLin.y; acc.subVelLin[2] = vLin.z;
		acc.subVelAng[0] = vAng.x; acc.subVelAng[1] = vAng.y; acc.subVelAng[2] = vAng.z;
		iter.livePoses[b].p = bc.startPose.p;
		iter.livePoses[b].q = bc.startPose.q;
	}
	avbdGridSync();
}

__device__ __noinline__ void beginClothSubstep(const SurfaceTable& t, const SurfaceView& fc,
	IterativeSolveDataAvbd& iter, PxU32 s, PxU32 substeps, PxReal dt, PxReal h, PxU32 tid, PxU32 stride, bool hasDyn)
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
	if (hasDyn)
	{
		for (PxU32 b = 1u + tid; b < t.numRigidBodies; b += stride)
		{
			AvbdSoftRigidAccum& acc = t.rigidAccum[b];
			if (!acc.touched)
				continue;
			if (!iter.livePoses[b].isDynamic)
				continue;
			PxTransform tr(
				PxVec3(acc.subStartP[0], acc.subStartP[1], acc.subStartP[2]),
				PxQuat(acc.subStartQ[0], acc.subStartQ[1], acc.subStartQ[2], acc.subStartQ[3]));
			const PxVec3 dp = PxVec3(acc.subVelLin[0], acc.subVelLin[1], acc.subVelLin[2]) * h;
			const PxVec3 dth = PxVec3(acc.subVelAng[0], acc.subVelAng[1], acc.subVelAng[2]) * h;
			avbdApplyDelta(tr, dp, dth);
			acc.subTargetP[0] = tr.p.x; acc.subTargetP[1] = tr.p.y; acc.subTargetP[2] = tr.p.z;
			acc.subTargetQ[0] = tr.q.x; acc.subTargetQ[1] = tr.q.y; acc.subTargetQ[2] = tr.q.z; acc.subTargetQ[3] = tr.q.w;
			iter.livePoses[b].p = tr.p;
			iter.livePoses[b].q = tr.q;
		}
	}
	avbdGridSync();

	const PxU32 n = PxMin(*t.nrRows, t.capacity);
	const float invSub = 1.0f / float(substeps);
	for (PxU32 i = tid; i < n; i += stride)
	{
		SurfaceRigidRow& row = t.rows[i];
		if (row.arity == 0u)
			continue;
		if (row.isDynamic)
		{
			const AvbdGpuLivePose lp = iter.livePoses[row.body];
			row.rigidTravel = lp.p + lp.q.rotate(row.localAnchor) - row.startAnchor;
			row.normal = lp.q.rotate(row.localNormal);
		}
		else if (row.body != 0u)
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
			const auto& st = t.state[row.vertices[k]];
			w += row.weights[k] * row.weights[k] * st.invMass;
			trial += (st.hat - st.start) * row.weights[k];
		}
		if (w > 0.0f)
		{
			row.rho = AVBD_CONTACT_CONDITIONING / (w * h * h);
			if (s == 0u || !row.isDynamic)
			{
				const float motion = trial.dot(row.normal);
				const float gap = row.gap + motion;
				row.dual = row.normal * (PxMin(0.0f, gap) / (w * h * h));
			}
			else
			{
				const float prevFn = PxMin(0.0f, row.dual.dot(row.normal)) * 0.85f;
				PxVec3 prevFt = (row.dual - row.normal * row.dual.dot(row.normal)) * 0.85f;
				const float cap = row.friction * (-prevFn);
				const float ftLen = prevFt.magnitude();
				if (ftLen > cap && ftLen > 0.0f)
					prevFt *= (cap / ftLen);
				row.dual = row.normal * prevFn + prevFt;
			}
		}
		row.seedImpulseDt = PxVec3(0.0f);
		row.seedInverseMobility = 0.0f;
	}
	if (t.attachRows && t.attachCount)
	{
		const float frac = float(s + 1u) * invSub;
		const float invH2 = 1.0f / (h * h);
		for (PxU32 a = tid; a < t.attachCount; a += stride)
		{
			SurfaceAttachRow& row = t.attachRows[a];
			if (row.arity == 0u)
				continue;
			if (row.body == 0u)
			{
				row.targetWorld = row.localAnchor;
			}
			else if (row.isDynamic)
			{
				const AvbdGpuLivePose lp = iter.livePoses[row.body];
				row.targetWorld = lp.p + lp.q.rotate(row.localAnchor);
			}
			else
			{
				const AvbdGpuBodyCold& bc = iter.bodiesCold[row.body];
				const AvbdGpuLivePose lp = iter.livePoses[row.body];
				const PxVec3 p0 = bc.startPose.p + bc.startPose.q.rotate(row.localAnchor);
				const PxVec3 p1 = lp.p + lp.q.rotate(row.localAnchor);
				row.targetWorld = p0 + (p1 - p0) * frac;
			}
			float wTot = row.rigidMobility;
			for (PxU32 k = 0u; k < row.arity; ++k)
				wTot += row.weights[k] * row.weights[k] * t.state[row.vertices[k]].invMass;
			row.rho = (wTot > 1.e-12f) ? PxMin(32.0f * invH2 / wTot, AVBD_CONTACT_PENALTY_MAX) : 0.0f;
			if (s > 0u)
				row.dual *= 0.85f;
		}
	}
	avbdGridSync();
}

__device__ __noinline__ void endClothSubstep(const SurfaceTable& t, const SurfaceView& fc,
	const IterativeSolveDataAvbd& iter, PxReal invH, PxU32 tid, PxU32 stride, bool hasDyn)
{
	const PxU32 n = PxMin(*t.nrRows, t.capacity);
	for (PxU32 i = tid; i < n; i += stride)
	{
		SurfaceRigidRow& row = t.rows[i];
		if (row.arity == 0u)
			continue;
		row.gap += surfaceDelta(t, row, fc).dot(row.normal);
		if (row.isDynamic)
		{
			const AvbdGpuLivePose lp = iter.livePoses[row.body];
			row.startAnchor = lp.p + lp.q.rotate(row.localAnchor);
		}
	}
	if (hasDyn)
	{
		for (PxU32 b = 1u + tid; b < t.numRigidBodies; b += stride)
		{
			AvbdSoftRigidAccum& acc = t.rigidAccum[b];
			if (!acc.touched)
				continue;
			const AvbdGpuLivePose lp = iter.livePoses[b];
			if (!lp.isDynamic)
				continue;
			const PxVec3 prevP(acc.subStartP[0], acc.subStartP[1], acc.subStartP[2]);
			const PxQuat prevQ(acc.subStartQ[0], acc.subStartQ[1], acc.subStartQ[2], acc.subStartQ[3]);
			const PxVec3 vLin = (lp.p - prevP) * invH;
			const PxVec3 vAng = avbdQuatDeltaApply(prevQ, lp.q) * invH;
			acc.subVelLin[0] = vLin.x; acc.subVelLin[1] = vLin.y; acc.subVelLin[2] = vLin.z;
			acc.subVelAng[0] = vAng.x; acc.subVelAng[1] = vAng.y; acc.subVelAng[2] = vAng.z;
			acc.subStartP[0] = lp.p.x; acc.subStartP[1] = lp.p.y; acc.subStartP[2] = lp.p.z;
			acc.subStartQ[0] = lp.q.x; acc.subStartQ[1] = lp.q.y; acc.subStartQ[2] = lp.q.z; acc.subStartQ[3] = lp.q.w;
		}
	}
	avbdGridSync();
}

__device__ __noinline__ void accumulateClothDynamicRigids(const SurfaceTable& t,
	const SurfaceView& fc, const IterativeSolveDataAvbd& iter, PxU32 tid, PxU32 stride)
{
	const PxU32 n = PxMin(*t.nrRows, t.capacity);
	const PxU32 nAligned = (n + 31u) & ~31u;
	const PxU32 lane = threadIdx.x & 31u;
	for (PxU32 i = tid; i < nAligned; i += stride)
	{
		PxU32 body = PX_MAX_U32;
		double rhs[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
		double h[21];
		#pragma unroll
		for (int k = 0; k < 21; ++k)
			h[k] = 0.0;

		if (i < n)
		{
			const SurfaceRigidRow& row = t.rows[i];
			if (row.arity != 0u && row.isDynamic && row.body < t.numRigidBodies)
			{
				body = row.body;
				const AvbdGpuLivePose lp = iter.livePoses[body];
				const PxVec3 rArm = lp.q.rotate(row.localAnchor);
				const PxVec3 rigidDisp = (lp.p + rArm) - row.startAnchor;
				PxVec3 delta = -rigidDisp;
				for (PxU32 k = 0u; k < row.arity; ++k)
					delta += (xyz(fc.mPosition_InvMass[row.vertices[k]]) - t.state[row.vertices[k]].start) * row.weights[k];
				PxVec3 f(0.0f);
				float sn = 0.0f, st = 0.0f;
				surfaceForce(row, delta, f, sn, st);
				const PxVec3 tau = rArm.cross(f);
				rhs[0] = double(f.x); rhs[1] = double(f.y); rhs[2] = double(f.z);
				rhs[3] = double(tau.x); rhs[4] = double(tau.y); rhs[5] = double(tau.z);
				if (sn > 0.0f || st > 0.0f)
				{
					PxVec3 t0, t1;
					avbdOrthonormalBasis(row.normal, t0, t1);
					const PxVec3 axes[3] = { row.normal, t0, t1 };
					const PxReal ks[3] = { sn, st, st };
					for (int ax = 0; ax < 3; ++ax)
					{
						const double kVal = double(ks[ax]);
						if (!(kVal > 0.0))
							continue;
						const PxVec3& u = axes[ax];
						const PxVec3 w = rArm.cross(u);
						const double jv[6] = { double(u.x), double(u.y), double(u.z), double(w.x), double(w.y), double(w.z) };
						#pragma unroll
						for (int a = 0; a < 6; ++a)
						{
							const double kJa = kVal * jv[a];
							#pragma unroll
							for (int c = a; c < 6; ++c)
								h[symIdx(a, c)] += kJa * jv[c];
						}
					}
				}
			}
		}

		// Warp-combine contacts targeting the same rigid body to eliminate FP64 atomic contention.
		const PxU32 validMask = __ballot_sync(0xffffffffu, body != PX_MAX_U32);
		if (!validMask)
			continue;
		const PxU32 firstLane = PxU32(__ffs(validMask) - 1);
		const PxU32 targetBody = __shfl_sync(0xffffffffu, body, firstLane);
		const PxU32 sameMask = __ballot_sync(0xffffffffu, body == targetBody);
		if (sameMask == validMask)
		{
			#pragma unroll
			for (int off = 16; off > 0; off >>= 1)
			{
				#pragma unroll
				for (int k = 0; k < 6; ++k)
					rhs[k] += __shfl_down_sync(0xffffffffu, rhs[k], off);
				#pragma unroll
				for (int k = 0; k < 21; ++k)
					h[k] += __shfl_down_sync(0xffffffffu, h[k], off);
			}
			if (lane == 0u)
			{
				AvbdSoftRigidAccum& acc = t.rigidAccum[targetBody];
				#pragma unroll
				for (int k = 0; k < 6; ++k)
					atomicAdd(&acc.rhs[k], rhs[k]);
				#pragma unroll
				for (int k = 0; k < 21; ++k)
					if (h[k] != 0.0)
						atomicAdd(&acc.h[k], h[k]);
				atomicExch(&acc.touched, 1u);
			}
		}
		else if (body != PX_MAX_U32)
		{
			AvbdSoftRigidAccum& acc = t.rigidAccum[body];
			#pragma unroll
			for (int k = 0; k < 6; ++k)
				atomicAdd(&acc.rhs[k], rhs[k]);
			#pragma unroll
			for (int k = 0; k < 21; ++k)
				if (h[k] != 0.0)
					atomicAdd(&acc.h[k], h[k]);
			atomicExch(&acc.touched, 1u);
		}
	}
	if (t.attachRows && t.attachCount)
	{
		for (PxU32 a = tid; a < t.attachCount; a += stride)
		{
			const SurfaceAttachRow& row = t.attachRows[a];
			if (row.arity == 0u || !row.isDynamic || row.body >= t.numRigidBodies || !(row.rho > 0.0f))
				continue;
			const AvbdGpuLivePose lp = iter.livePoses[row.body];
			const PxVec3 rArm = lp.q.rotate(row.localAnchor);
			PxVec3 xc(0.0f);
			for (PxU32 k = 0u; k < row.arity; ++k)
				xc += xyz(fc.mPosition_InvMass[row.vertices[k]]) * row.weights[k];
			const PxVec3 err = xc - (lp.p + rArm);
			const PxVec3 fOnRigid = row.dual + err * row.rho;
			atomicAccumContact(t.rigidAccum[row.body], fOnRigid, rArm, PxVec3(1.0f, 0.0f, 0.0f), row.rho, row.rho);
		}
	}
}

__device__ __forceinline__ void refreshVolumeDynamicRows(const AvbdVolumeTable& t,
	const IterativeSolveDataAvbd& iter, PxU32 tid, PxU32 stride)
{
	const PxU32 n = PxMin(*t.rigidContacts, t.np.capacity);
	for (PxU32 i = tid; i < n; i += stride)
	{
		AvbdVolumeContact& row = t.contacts[i];
		if (!row.isDynamic || row.body >= t.numRigidBodies)
			continue;
		const AvbdGpuLivePose lp = iter.livePoses[row.body];
		row.rigidDisp = (lp.p + lp.q.rotate(row.localArm)) - row.startPoint;
	}
	if (t.attachments && t.attachCount)
	{
		for (PxU32 a = tid; a < t.attachCount; a += stride)
		{
			AvbdVolumeAttach& att = t.attachments[a];
			if (!att.active || !att.isDynamic || att.body >= t.numRigidBodies)
				continue;
			const AvbdGpuLivePose lp = iter.livePoses[att.body];
			att.targetDisp = (lp.p + lp.q.rotate(att.localAnchor)) - att.startPoint;
		}
	}
}

__device__ __forceinline__ void accumulateVolumeDynamicRigids(const AvbdVolumeTable& t,
	const PxgSoftBody& b, const IterativeSolveDataAvbd& iter, PxReal dt, PxU32 tid, PxU32 stride)
{
	const PxReal invDt2 = 1.0f / (dt * dt);
	const bool hasContacts = (t.rigidContacts != NULL) && (*t.rigidContacts != 0u);
	const PxU32 activeMask = hasContacts ? t.activeCounts[t.nbColors] : 0u;

	// 1) Embedded tet contacts (unique kept contacts per active sorted tet).
	for (PxU32 mask = activeMask; mask; mask &= mask - 1u)
	{
		const PxU32 c = PxU32(__ffs(mask) - 1);
		const PxU32 nActive = t.activeCounts[c];
		for (PxU32 k = tid; k < nActive; k += stride)
		{
			const PxU32 sortedTet = t.activeTets[t.colors[c] + k];
			const PxU32* verts = t.elements[sortedTet].nodes;
			PxU32 ci = t.heads[sortedTet];
			for (PxU32 cj = 0u; ci != PX_MAX_U32 && cj < AvbdVolumeTable::MaxContactsPerTet; ++cj)
			{
				const AvbdVolumeContact& row = t.contacts[ci];
				ci = row.next;
				if (!row.isDynamic || row.body >= t.numRigidBodies)
					continue;
				PxReal mobSoft = 0.0f;
				PxVec3 softDisp(0.0f);
				for (PxU32 a = 0u; a < 4u; ++a)
				{
					const PxReal w = row.weights[a];
					mobSoft += b.mSimPosition_InvMass[verts[a]].w * w * w;
					softDisp += t.motion[verts[a]] * w;
				}
				const AvbdGpuLivePose lp = iter.livePoses[row.body];
				const PxVec3 rArm = lp.q.rotate(row.localArm);
				const PxVec3 rigidDisp = (lp.p + rArm) - row.startPoint;
				const PxVec3 rel = softDisp - rigidDisp;
				const PxReal dn = row.normal.dot(rel);
				const PxReal penGap = row.gap + dn;
				const PxReal mobTot = PxMax(1.0e-9f, mobSoft + row.rigidMobility);
				const PxReal kn = invDt2 / mobTot;
				const PxVec3 dualSoft = row.reaction * invDt2;
				const PxReal dualN = row.normal.dot(dualSoft);
				const PxReal fnOnSoft = PxMax(0.0f, dualN - kn * penGap);
				const PxVec3 slip = rel - row.normal * dn;
				const PxVec3 dualT = dualSoft - row.normal * dualN;
				const PxReal kt = kn / AVBD_CONTACT_CONDITIONING;
				PxVec3 ftOnSoft = dualT - slip * kt;
				const PxReal ftMag = ftOnSoft.magnitude();
				const PxReal cap = row.friction * fnOnSoft;
				const PxReal scale = (ftMag > cap && ftMag > 0.0f) ? (cap / ftMag) : 1.0f;
				ftOnSoft *= scale;
				const PxVec3 fOnRigid = -(row.normal * fnOnSoft + ftOnSoft);
				const PxReal sn = (fnOnSoft > 0.0f) ? kn : 0.0f;
				const PxReal st = (cap > 0.0f) ? (kt * scale) : 0.0f;
				atomicAccumContact(t.rigidAccum[row.body], fOnRigid, rArm, row.normal, sn, st);
			}
		}
	}

	// 2) Vertex-exact contacts (one unique support row per active vertex).
	const PxU32 vCount = hasContacts ? t.activeCounts[t.nbColors + 1u] : 0u;
	for (PxU32 k = tid; k < vCount; k += stride)
	{
		const PxU32 v = t.activeVertices[k];
		const AvbdVolumeContact& row = t.contacts[t.support[v]];
		if (!row.isDynamic || row.body >= t.numRigidBodies)
			continue;
		const PxReal mobSoft = b.mSimPosition_InvMass[v].w;
		const PxVec3 softDisp = t.motion[v];
		const AvbdGpuLivePose lp = iter.livePoses[row.body];
		const PxVec3 rArm = lp.q.rotate(row.localArm);
		const PxVec3 rigidDisp = (lp.p + rArm) - row.startPoint;
		const PxVec3 rel = softDisp - rigidDisp;
		const PxReal dn = row.normal.dot(rel);
		const PxReal penGap = row.gap + dn;
		const PxReal mobTot = PxMax(1.0e-9f, mobSoft + row.rigidMobility);
		const PxReal kn = invDt2 / mobTot;
		const PxVec3 dualSoft = row.reaction * invDt2;
		const PxReal dualN = row.normal.dot(dualSoft);
		const PxReal fnOnSoft = PxMax(0.0f, dualN - kn * penGap);
		const PxVec3 slip = rel - row.normal * dn;
		const PxVec3 dualT = dualSoft - row.normal * dualN;
		const PxReal kt = kn / AVBD_CONTACT_CONDITIONING;
		PxVec3 ftOnSoft = dualT - slip * kt;
		const PxReal ftMag = ftOnSoft.magnitude();
		const PxReal cap = row.friction * fnOnSoft;
		const PxReal scale = (ftMag > cap && ftMag > 0.0f) ? (cap / ftMag) : 1.0f;
		ftOnSoft *= scale;
		const PxVec3 fOnRigid = -(row.normal * fnOnSoft + ftOnSoft);
		const PxReal sn = (fnOnSoft > 0.0f) ? kn : 0.0f;
		const PxReal st = (cap > 0.0f) ? (kt * scale) : 0.0f;
		atomicAccumContact(t.rigidAccum[row.body], fOnRigid, rArm, row.normal, sn, st);
	}

	// 3) Dynamic rigid-volume bilateral attachments.
	if (t.attachments && t.attachCount)
	{
		for (PxU32 a = tid; a < t.attachCount; a += stride)
		{
			const AvbdVolumeAttach& att = t.attachments[a];
			if (!att.active || !att.isDynamic || att.body >= t.numRigidBodies)
				continue;
			PxReal mobSoft = 0.0f;
			PxVec3 softDisp(0.0f);
			for (PxU32 k = 0u; k < 4u; ++k)
			{
				const PxReal w = att.weights[k];
				if (w != 0.0f)
				{
					mobSoft += b.mSimPosition_InvMass[att.nodes[k]].w * w * w;
					softDisp += t.motion[att.nodes[k]] * w;
				}
			}
			const AvbdGpuLivePose lp = iter.livePoses[att.body];
			const PxVec3 rArm = lp.q.rotate(att.localAnchor);
			const PxVec3 rigidDisp = (lp.p + rArm) - att.startPoint;
			const PxVec3 err = softDisp - rigidDisp;
			const PxReal mobTot = PxMax(1.0e-9f, mobSoft + att.rigidMobility);
			const PxReal kStiff = invDt2 / mobTot;
			const PxVec3 dualSoft = att.reaction * invDt2;
			const PxVec3 fOnRigid = -dualSoft + err * kStiff;
			atomicAccumContact(t.rigidAccum[att.body], fOnRigid, rArm, PxVec3(1.0f, 0.0f, 0.0f), kStiff, kStiff);
		}
	}
}

} // namespace softRigid
} // namespace physx

#endif // PXG_AVBD_SOFT_RIGID_CUH
