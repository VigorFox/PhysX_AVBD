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

#include <cooperative_groups.h>
#include "foundation/PxMath.h"
#include "foundation/PxMat33.h"
#include "foundation/PxVec3.h"
#include "foundation/PxVec4.h"
#include "foundation/PxTransform.h"
#include "foundation/PxUtilities.h"
#include "PxgBodySim.h"
#include "PxgSolverBody.h"
#include "PxgSolverCoreDesc.h"
#include "PxgSolverConstraintDesc.h"
#include "PxgPartitionNode.h"
#include "PxgConstraintPrep.h"
#include "PxgSolverFlags.h"
#include "PxgSolverKernelIndices.h"
#include "PxgArticulation.h"
#include "PxgArticulationCoreDesc.h"
#include "DyArticulationJointCore.h"
#include "DyFeatherstoneArticulationJointData.h"
#include "PxsRigidBody.h"
#include "PxContact.h"
#include "geometry/PxGeometry.h"
#include "PxsNphaseCommon.h"
#include "PxsContactManagerState.h"
#include "PxgBucket.h"
#include "PxgContactManager.h"
#include "PxgConvexConvexShape.h"
#include "PxsTransformCache.h"
#include "DyThresholdTable.h"
#include "avbd/DyAvbdRigidPrediction.h"
#include "avbd/DyAvbdRigidMetric.h"
#include "avbd/DyAvbdContactPotential.h"
#include "avbd/DyAvbdVelocityContact.h"
#include "avbd/DyAvbdKernelsScalar.h"
#include "integration.cuh"
#include "avbdSolver.cuh"

using namespace physx;
using namespace physx::Dy;

extern "C" __host__ void initSolverKernelsAvbd() {}

namespace
{
__device__ __forceinline__ PxVec3 maskLockedLinear(const PxVec3& v, PxU32 lockFlags)
{
	return PxVec3(
		(lockFlags & PxRigidDynamicLockFlag::eLOCK_LINEAR_X) ? 0.0f : v.x,
		(lockFlags & PxRigidDynamicLockFlag::eLOCK_LINEAR_Y) ? 0.0f : v.y,
		(lockFlags & PxRigidDynamicLockFlag::eLOCK_LINEAR_Z) ? 0.0f : v.z);
}

__device__ __forceinline__ PxVec3 maskLockedAngular(const PxVec3& v, PxU32 lockFlags)
{
	return PxVec3(
		(lockFlags & PxRigidDynamicLockFlag::eLOCK_ANGULAR_X) ? 0.0f : v.x,
		(lockFlags & PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y) ? 0.0f : v.y,
		(lockFlags & PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z) ? 0.0f : v.z);
}

__device__ __forceinline__ PxVec3 maskLinear3Bit(const PxVec3& v, PxU32 linMask)
{
	return PxVec3(
		(linMask & 1u) ? 0.0f : v.x,
		(linMask & 2u) ? 0.0f : v.y,
		(linMask & 4u) ? 0.0f : v.z);
}

__device__ __forceinline__ PxU32 lockFlagsTo6DofMask(PxU32 lockFlags)
{
	return lockFlags & 0x3fu;
}

__device__ __forceinline__ PxU32 avbdColorPrio(PxU32 x)
{
	x ^= x >> 16;
	x *= 0x7feb352du;
	x ^= x >> 15;
	x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}

__device__ __forceinline__ PxU32 avbdColorKey(PxU32 b, const PxU32* PX_RESTRICT bodyOffsets)
{
	const PxU32 deg = PxMin(bodyOffsets[b + 1u] - bodyOffsets[b], 255u);
	return (deg << 24) | (avbdColorPrio(b) & 0x00FFFFFFu);
}

__device__ __forceinline__ PxU32 loadVolatile(const PxU32* p)
{
	return *reinterpret_cast<const volatile PxU32*>(p);
}

__device__ __forceinline__ void avbdGridSync()
{
	if (gridDim.x == 1u)
		__syncthreads();
	else
		cooperative_groups::this_grid().sync();
}

__device__ __forceinline__ constexpr int symIdx(int i, int j)
{
	return ((i == 0) ? 0 : (i == 1) ? 6 : (i == 2) ? 11 : (i == 3) ? 15 : (i == 4) ? 18 : 20) + (j - i);
}

// In-place upper-triangular 6x6 Cholesky factor + backsolve matching Dy::avbdKernelLdlt6
// using 21 symmetric scalars instead of two 36-element matrices.
__device__ __forceinline__ bool avbdKernelLdlt6InPlace(PxReal h[21], PxReal rhs[6], PxU32 lockFlags, PxReal x[6])
{
	if (lockFlags != 0u)
	{
		const PxU32 locked = lockFlagsTo6DofMask(lockFlags);
		#pragma unroll
		for (int d = 0; d < 6; ++d)
		{
			if (locked & (1u << d))
			{
				#pragma unroll
				for (int j = 0; j < 6; ++j)
				{
					if (j < d)
						h[symIdx(j, d)] = 0.0f;
					else if (j > d)
						h[symIdx(d, j)] = 0.0f;
				}
				h[symIdx(d, d)] = 1.0f;
				rhs[d] = 0.0f;
			}
		}
	}

	#pragma unroll
	for (int d = 0; d < 6; ++d)
		h[symIdx(d, d)] += AVBD_REG;

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		#pragma unroll
		for (int j = i; j < 6; ++j)
		{
			PxReal sum = h[symIdx(i, j)];
			#pragma unroll
			for (int k = 0; k < i; ++k)
				sum -= h[symIdx(k, i)] * h[symIdx(k, j)];
			if (i == j)
			{
				if (sum <= AVBD_KERNEL_LDLT_REG)
					sum = AVBD_KERNEL_LDLT_REG;
				h[symIdx(i, i)] = PxSqrt(sum);
			}
			else
				h[symIdx(i, j)] = sum / h[symIdx(i, i)];
		}
	}

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		PxReal sum = rhs[i];
		#pragma unroll
		for (int k = 0; k < i; ++k)
			sum -= h[symIdx(k, i)] * rhs[k];
		rhs[i] = sum / h[symIdx(i, i)];
	}

	#pragma unroll
	for (int i = 5; i >= 0; --i)
	{
		PxReal sum = rhs[i];
		#pragma unroll
		for (int k = i + 1; k < 6; ++k)
			sum -= h[symIdx(i, k)] * x[k];
		x[i] = sum / h[symIdx(i, i)];
	}

	#pragma unroll
	for (int i = 0; i < 6; ++i)
	{
		if (!PxIsFinite(x[i]))
			return false;
	}
	return true;
}

__device__ __forceinline__ PxVec3 avbdRowCoordinates(
	const AvbdGpuLivePose* PX_RESTRICT livePoses,
	const AvbdGpuRowPrimal& row,
	const PxVec3& t1)
{
	PxVec3 normalPoint[2];
	const PxU32 b0 = row.bodyA;
	const PxU32 b1 = row.bodyB;

	if (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS)
	{
		normalPoint[0] = (b0 != PX_MAX_U32 && b0 != 0u) ? livePoses[b0].p : row.normalArmA;
		normalPoint[1] = (b1 != PX_MAX_U32 && b1 != 0u) ? livePoses[b1].p : row.normalArmB;
	}
	else
	{
		if (b0 != PX_MAX_U32)
		{
			const AvbdGpuLivePose& lp0 = livePoses[b0];
			normalPoint[0] = lp0.p + lp0.q.rotate(row.normalArmA);
		}
		else
			normalPoint[0] = row.normalArmA;

		if (b1 != PX_MAX_U32)
		{
			const AvbdGpuLivePose& lp1 = livePoses[b1];
			normalPoint[1] = lp1.p + lp1.q.rotate(row.normalArmB);
		}
		else
			normalPoint[1] = row.normalArmB;
	}

	if (row.flags & eAVBD_GPU_ROW_SAME_ARMS)
	{
		const PxVec3 diff = normalPoint[0] - normalPoint[1];
		return PxVec3(
			row.n.dot(diff) + row.normalBias,
			row.t0.dot(diff) + row.tangentBias0,
			t1.dot(diff) + row.tangentBias1);
	}

	PxVec3 tPoint0 = row.tangentArmA;
	PxVec3 tPoint1 = row.tangentArmB;
	if (b0 != PX_MAX_U32)
	{
		const AvbdGpuLivePose& lp0 = livePoses[b0];
		tPoint0 = lp0.p + lp0.q.rotate(tPoint0);
	}
	if (b1 != PX_MAX_U32)
	{
		const AvbdGpuLivePose& lp1 = livePoses[b1];
		tPoint1 = lp1.p + lp1.q.rotate(tPoint1);
	}
	const PxVec3 tDiff = tPoint0 - tPoint1;
	return PxVec3(
		row.n.dot(normalPoint[0] - normalPoint[1]) + row.normalBias,
		row.t0.dot(tDiff) + row.tangentBias0,
		t1.dot(tDiff) + row.tangentBias1);
}

__device__ __forceinline__ PxVec3 avbdRowForce(
	const AvbdGpuRowPrimal& row,
	const AvbdGpuDual& dual,
	const PxVec3& c,
	bool& stick)
{
	PxVec3 f;
	f.x = avbdUnilateralContactPotential(c.x, dual.penalty.x, dual.force.x, row.minForce).gradient;
	if (row.friction > 0.0f)
		avbdPositionTangents(f.x, row.friction, c.y, c.z, dual.penalty.y, dual.penalty.z,
			dual.force.y, dual.force.z, f.y, f.z, &stick);
	else
	{
		f.y = 0.0f;
		f.z = 0.0f;
		stick = false;
	}
	return f;
}

__device__ __forceinline__ PxReal avbdRowMobilityCold(
	const AvbdGpuBodyCold* PX_RESTRICT bodiesCold,
	const AvbdGpuLivePose* PX_RESTRICT livePoses,
	const AvbdGpuRowPrimal& row,
	const PxVec3& axisVec,
	bool useTangentArm)
{
	PxReal w = 0.0f;
	for (PxU32 side = 0; side < 2u; ++side)
	{
		const PxU32 b = side ? row.bodyB : row.bodyA;
		if (b == PX_MAX_U32)
			continue;
		const AvbdGpuLivePose& lp = livePoses[b];
		if (!lp.isDynamic)
			continue;
		const AvbdGpuBodyCold& body = bodiesCold[b];
		const PxVec3& arm = useTangentArm ? (side ? row.tangentArmB : row.tangentArmA) : (side ? row.normalArmB : row.normalArmA);
		w += avbdLiveAxisResponse(body.invMass, body.invInertia, body.startPose.q, lp.q, axisVec, arm);
	}
	return (PxIsFinite(w) && w > 1.0e-12f) ? w : 0.0f;
}

__device__ __forceinline__ void avbdConditionRowTangents(
	const AvbdGpuBodyCold* PX_RESTRICT bodiesCold,
	const AvbdGpuLivePose* PX_RESTRICT livePoses,
	const AvbdGpuRowPrimal& row,
	const PxVec3& t1,
	PxReal dt,
	AvbdGpuDual& dual)
{
	const PxReal w0 = avbdRowMobilityCold(bodiesCold, livePoses, row, row.t0, true);
	const PxReal w1 = avbdRowMobilityCold(bodiesCold, livePoses, row, t1, true);
	if (w0 > 0.0f && w1 > 0.0f && dt > 0.0f)
	{
		const PxReal scale = AVBD_CONTACT_CONDITIONING * (1.0f / (dt * dt));
		avbdApplyContactPenaltyFloor(dual.penalty.y, scale / w0);
		avbdApplyContactPenaltyFloor(dual.penalty.z, scale / w1);
	}
}

__device__ __forceinline__ void avbdSolvePrimalBody(
	PxU32 b,
	AvbdGpuLivePose* PX_RESTRICT poses,
	const IterativeSolveDataAvbd& iter)
{
	if (iter.bodiesCold[b].pairLane != 0u)
		return;
	const PxU32 begin = iter.bodyOffsets[b];
	const PxU32 end = iter.bodyOffsets[b + 1u];
	if (begin == end)
		return;

	const AvbdGpuLivePose lp = poses[b];
	const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
	PxTransform pose(lp.p, lp.q);

	PxMat33 inertiaWorldInvH2;
	inertiaWorldInvH2.column0 = PxVec3(bp.i00, bp.i01, bp.i02);
	inertiaWorldInvH2.column1 = PxVec3(bp.i01, bp.i11, bp.i12);
	inertiaWorldInvH2.column2 = PxVec3(bp.i02, bp.i12, bp.i22);

	const AvbdRotationPotential rotation = avbdRotationInertialPotential(bp.rotationTarget, pose.q, inertiaWorldInvH2);

	PxReal h[21] = {};
	PxReal rhs[6];
	const PxVec3 linear = (pose.p - bp.target) * bp.massInvH2;
	rhs[0] = -linear.x;
	rhs[1] = -linear.y;
	rhs[2] = -linear.z;
	rhs[3] = -rotation.gradient.x;
	rhs[4] = -rotation.gradient.y;
	rhs[5] = -rotation.gradient.z;
	h[symIdx(0, 0)] = bp.massInvH2;
	h[symIdx(1, 1)] = bp.massInvH2;
	h[symIdx(2, 2)] = bp.massInvH2;
	h[symIdx(3, 3)] = rotation.gaussNewton[0][0];
	h[symIdx(3, 4)] = rotation.gaussNewton[0][1];
	h[symIdx(3, 5)] = rotation.gaussNewton[0][2];
	h[symIdx(4, 4)] = rotation.gaussNewton[1][1];
	h[symIdx(4, 5)] = rotation.gaussNewton[1][2];
	h[symIdx(5, 5)] = rotation.gaussNewton[2][2];

	for (PxU32 slot = begin; slot < end; ++slot)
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
		PxU32 axisStart = 0u;
		if (row.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS)
		{
			const PxVec3 v = side ? -row.n : row.n;
			const PxReal pen = dual.penalty.x;
			const PxReal f0 = f.x;
			const PxReal vArr[3] = { v.x, v.y, v.z };
			#pragma unroll
			for (int a = 0; a < 3; ++a)
			{
				rhs[a] -= vArr[a] * f0;
				const PxReal penVa = pen * vArr[a];
				#pragma unroll
				for (int k = a; k < 3; ++k)
					h[symIdx(a, k)] += penVa * vArr[k];
			}
			axisStart = 1u;
		}
		if (axisStart < numAxes)
		{
			const PxVec3& localNArm = side ? row.normalArmB : row.normalArmA;
			const PxVec3 normalArm = (axisStart == 0u) ? pose.q.rotate(localNArm) : PxVec3(0.0f);
			const PxVec3 tangentArm = (row.flags & eAVBD_GPU_ROW_SAME_ARMS)
				? normalArm
				: pose.q.rotate(side ? row.tangentArmB : row.tangentArmA);
			for (PxU32 axis = axisStart; axis < numAxes; ++axis)
			{
				const PxVec3 v = side ? -axes[axis] : axes[axis];
				const PxVec3 w = (axis ? tangentArm : normalArm).cross(v);
				const PxReal j[6] = { v.x, v.y, v.z, w.x, w.y, w.z };
				const PxReal pen = dual.penalty[axis];
				const PxReal fAxis = f[axis];
				#pragma unroll
				for (int a = 0; a < 6; ++a)
				{
					rhs[a] -= j[a] * fAxis;
					const PxReal penJa = pen * j[a];
					#pragma unroll
					for (int k = a; k < 6; ++k)
						h[symIdx(a, k)] += penJa * j[k];
				}
			}
		}
	}

	PxReal x[6];
	if (!avbdKernelLdlt6InPlace(h, rhs, bp.lockFlags, x))
	{
		atomicOr(&iter.counters->invalid, 1u);
		return;
	}
	avbdApplyDelta(pose, PxVec3(x[0], x[1], x[2]), PxVec3(x[3], x[4], x[5]));
	if (!pose.isFinite())
	{
		atomicOr(&iter.counters->invalid, 1u);
		return;
	}
	poses[b].p = pose.p;
	poses[b].q = pose.q;
}

__device__ __forceinline__ void avbdUpdateDualRow(
	PxU32 r,
	const AvbdGpuLivePose* PX_RESTRICT poses,
	const IterativeSolveDataAvbd& iter,
	PxReal dt)
{
	const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
	AvbdGpuDual dual = iter.duals[r];
	const PxVec3 t1 = row.n.cross(row.t0);
	const PxVec3 c = avbdRowCoordinates(poses, row, t1);
	bool stick = false;
	const PxVec3 f = avbdRowForce(row, dual, c, stick);
	const bool newlyLoaded = (f.x < 0.0f && dual.force.x >= 0.0f);

	if (f.x < 0.0f)
		dual.penalty.x = avbdGrowContactPenalty(dual.penalty.x, iter.beta, c.x);
	if (stick)
	{
		dual.penalty.y = avbdGrowContactPenalty(dual.penalty.y, iter.beta, c.y);
		dual.penalty.z = avbdGrowContactPenalty(dual.penalty.z, iter.beta, c.z);
	}
	if (newlyLoaded)
		avbdConditionRowTangents(iter.bodiesCold, poses, row, t1, dt, dual);

	dual.force = f;
	dual.stick = stick ? 1u : 0u;
	if (!c.isFinite() || !f.isFinite() || !dual.penalty.isFinite())
		atomicOr(&iter.counters->invalid, 1u);
	iter.duals[r] = dual;
}

__device__ __forceinline__ PxReal avbdComputeNormalKktError(PxReal normalImpulse, PxReal maxNormalImpulse, PxReal gap)
{
	PxReal e = (normalImpulse > 1.0e-8f) ? PxAbs(gap) : PxMax(0.0f, -gap);
	if (normalImpulse >= maxNormalImpulse)
		e = (maxNormalImpulse == 0.0f) ? 0.0f : PxMax(0.0f, gap);
	return e;
}

// Phase-1 normal-only visitor: touches 48B CoreRO (+ 16B StateRW) always; skips 48B AngRO and angular velocity for zero-spin spheres.
template<bool CheckOnly, bool TrackDirty>
__device__ __forceinline__ void avbdVisitVelNormal(
	AvbdVelocityPair* PX_RESTRICT velocities,
	const AvbdGpuVelNormalCoreRO& roCore,
	const AvbdGpuVelNormalAngRO* PX_RESTRICT angArr,
	PxU32 rowIdx,
	AvbdGpuVelStateRW& st,
	AvbdMaterialResidual& res,
	bool& dirtyFlag,
	PxU32* PX_RESTRICT velEpoch,
	PxU32 sweepTag)
{
	const PxU32 flags = roCore.flags;
	if (!(flags & eAVBD_VEL_SOLVE_NORMAL))
		return;

	const PxU32 b0 = roCore.bodyA;
	const PxU32 b1 = roCore.bodyB;
	const bool dynA = (flags & eAVBD_VEL_DYN_A) != 0u;
	const bool dynB = (flags & eAVBD_VEL_DYN_B) != 0u;

	if (flags & eAVBD_VEL_ZERO_SPIN)
	{
		PxVec3 vLinA = (b0 != PX_MAX_U32) ? velocities[b0].linear : PxVec3(0.0f);
		PxVec3 vLinB = (b1 != PX_MAX_U32) ? velocities[b1].linear : PxVec3(0.0f);
		const PxReal gap = roCore.n.dot(vLinA - vLinB) - roCore.normalTarget;
		if (CheckOnly || TrackDirty)
		{
			const PxReal e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
			const PxReal s = PxMax(PxAbs(gap), PxAbs(roCore.normalTarget));
			if (CheckOnly)
			{
				res.include(e, s);
				return;
			}
			if (e > 1.0e-5f * PxMax(1.0f, s))
				dirtyFlag = true;
		}

		const PxReal oldN = st.normalImpulse;
		const PxReal newN = PxClamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
		st.normalImpulse = newN;
		const PxReal dN = newN - oldN;
		if (PxAbs(dN) < 1.0e-12f)
			return;

		const PxVec3 impulse = roCore.n * dN;
		if (dynA)
		{
			velocities[b0].linear = vLinA + maskLinear3Bit(impulse * roCore.invMassA, (flags >> eAVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
			if (velEpoch)
				velEpoch[b0] = sweepTag;
		}
		if (dynB)
		{
			velocities[b1].linear = vLinB - maskLinear3Bit(impulse * roCore.invMassB, (flags >> eAVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
			if (velEpoch)
				velEpoch[b1] = sweepTag;
		}
		return;
	}

	const AvbdGpuVelNormalAngRO roAng = angArr[rowIdx];
	AvbdVelocityPair vA = (b0 != PX_MAX_U32) ? velocities[b0] : AvbdVelocityPair{ PxVec3(0.0f), PxVec3(0.0f) };
	AvbdVelocityPair vB = (b1 != PX_MAX_U32) ? velocities[b1] : AvbdVelocityPair{ PxVec3(0.0f), PxVec3(0.0f) };

	PxVec3 relative(0.0f);
	if (b0 != PX_MAX_U32)
		relative += vA.linear + vA.angular.cross(roAng.armA);
	if (b1 != PX_MAX_U32)
		relative -= vB.linear + vB.angular.cross(roAng.armB);

	const PxReal gap = relative.dot(roCore.n) - roCore.normalTarget;
	if (CheckOnly || TrackDirty)
	{
		const PxReal e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
		const PxReal s = PxMax(PxAbs(gap), PxAbs(roCore.normalTarget));
		if (CheckOnly)
		{
			res.include(e, s);
			return;
		}
		if (e > 1.0e-5f * PxMax(1.0f, s))
			dirtyFlag = true;
	}

	const PxReal oldN = st.normalImpulse;
	const PxReal newN = PxClamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
	st.normalImpulse = newN;
	const PxReal dN = newN - oldN;
	if (PxAbs(dN) < 1.0e-12f)
		return;

	const PxVec3 impulse = roCore.n * dN;
	if (dynA)
	{
		vA.linear += maskLinear3Bit(impulse * roCore.invMassA, (flags >> eAVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
		vA.angular += roAng.spin0A * dN;
		velocities[b0] = vA;
		if (velEpoch)
			velEpoch[b0] = sweepTag;
	}
	if (dynB)
	{
		vB.linear -= maskLinear3Bit(impulse * roCore.invMassB, (flags >> eAVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
		vB.angular -= roAng.spin0B * dN;
		velocities[b1] = vB;
		if (velEpoch)
			velEpoch[b1] = sweepTag;
	}
}

enum AvbdVelFullMode { FullReplay = 0, FullUpdateFriction = 1, FullCheckFriction = 2 };

// Full velocity visitor for Replay & Phase-2 Friction: touches CoreRO + AngRO + TangentRO + StateRW, zero FP64.
template<AvbdVelFullMode Mode, bool TrackDirty>
__device__ __forceinline__ void avbdVisitVelFull(
	AvbdVelocityPair* PX_RESTRICT velocities,
	const AvbdGpuVelNormalCoreRO& roCore,
	const AvbdGpuVelNormalAngRO& roAng,
	const AvbdGpuVelTangentRO& roT,
	AvbdGpuVelStateRW& st,
	AvbdMaterialResidual& res,
	bool& dirtyFlag,
	PxU32* PX_RESTRICT velEpoch,
	PxU32 sweepTag)
{
	const PxU32 flags = roCore.flags;
	const bool solveN = (flags & eAVBD_VEL_SOLVE_NORMAL) != 0u;
	const bool solveT = (flags & eAVBD_VEL_SOLVE_TANGENT) != 0u;
	if (!solveN && !solveT)
		return;

	const PxU32 b0 = roCore.bodyA;
	const PxU32 b1 = roCore.bodyB;
	const bool dynA = (flags & eAVBD_VEL_DYN_A) != 0u;
	const bool dynB = (flags & eAVBD_VEL_DYN_B) != 0u;
	AvbdVelocityPair vA = (b0 != PX_MAX_U32) ? velocities[b0] : AvbdVelocityPair{ PxVec3(0.0f), PxVec3(0.0f) };
	AvbdVelocityPair vB = (b1 != PX_MAX_U32) ? velocities[b1] : AvbdVelocityPair{ PxVec3(0.0f), PxVec3(0.0f) };

	const PxVec3 t1 = roCore.n.cross(roT.t0);
	PxVec3 change(0.0f);

	if (Mode == FullReplay)
	{
		change.x = st.normalImpulse;
		change.y = st.tangentImpulse0;
		change.z = st.tangentImpulse1;
	}
	else
	{
		PxVec3 relative(0.0f);
		if (b0 != PX_MAX_U32)
			relative += vA.linear + vA.angular.cross(roAng.armA);
		if (b1 != PX_MAX_U32)
			relative -= vB.linear + vB.angular.cross(roAng.armB);

		if (Mode == FullCheckFriction)
		{
			if (solveN)
			{
				const PxReal gap = relative.dot(roCore.n) - roCore.normalTarget;
				const PxReal e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
				res.include(e, PxMax(PxAbs(gap), PxAbs(roCore.normalTarget)));
			}
			if (solveT)
			{
				const PxReal vt0 = relative.dot(roT.t0);
				const PxReal vt1 = relative.dot(t1);
				PxReal j0 = st.tangentImpulse0 - roT.tangentStep * vt0;
				PxReal j1 = st.tangentImpulse1 - roT.tangentStep * vt1;
				avbdProjectCoulomb(st.normalImpulse, roT.friction, j0, j1);
				const PxReal d0 = j0 - st.tangentImpulse0;
				const PxReal d1 = j1 - st.tangentImpulse1;
				res.include(PxSqrt(d0 * d0 + d1 * d1) / roT.tangentStep, PxSqrt(vt0 * vt0 + vt1 * vt1));
			}
			return;
		}

		// Mode == FullUpdateFriction: normal first, then tangent using updated normalImpulse.
		if (solveN)
		{
			const PxReal gap = relative.dot(roCore.n) - roCore.normalTarget;
			if (TrackDirty)
			{
				const PxReal e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
				const PxReal s = PxMax(PxAbs(gap), PxAbs(roCore.normalTarget));
				if (e > 1.0e-5f * PxMax(1.0f, s))
					dirtyFlag = true;
			}
			const PxReal oldN = st.normalImpulse;
			const PxReal newN = PxClamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
			st.normalImpulse = newN;
			const PxReal dN = newN - oldN;
			if (PxAbs(dN) >= 1.0e-12f)
			{
				change.x = dN;
				relative += roT.normalResponse * dN;
			}
		}
		if (solveT)
		{
			const PxReal vt0 = relative.dot(roT.t0);
			const PxReal vt1 = relative.dot(t1);
			PxReal j0 = st.tangentImpulse0 - roT.tangentStep * vt0;
			PxReal j1 = st.tangentImpulse1 - roT.tangentStep * vt1;
			bool stick = false;
			if (roT.tangentInverse.x > 0.0f)
			{
				const PxVec3& inv = roT.tangentInverse;
				const PxReal a = st.tangentImpulse0 - inv.x * vt0 - inv.y * vt1;
				const PxReal b = st.tangentImpulse1 - inv.y * vt0 - inv.z * vt1;
				const PxReal radius = st.normalImpulse * roT.friction;
				const PxReal maxAB = PxMax(PxAbs(a), PxAbs(b));
				if (PxIsFinite(a) && PxIsFinite(b) && radius > 0.0f && maxAB <= radius)
				{
					const PxReal na = a / radius;
					const PxReal nb = b / radius;
					stick = (na * na + nb * nb) <= 1.0f;
					if (stick)
					{
						j0 = a;
						j1 = b;
					}
				}
			}
			if (!stick)
				avbdProjectCoulomb(st.normalImpulse, roT.friction, j0, j1);
			const PxReal d0 = j0 - st.tangentImpulse0;
			const PxReal d1 = j1 - st.tangentImpulse1;
			if (TrackDirty)
			{
				if ((d0 * d0 + d1 * d1) * roT.invTangentStepSq > 1.0e-10f * PxMax(1.0f, vt0 * vt0 + vt1 * vt1))
					dirtyFlag = true;
			}
			if (PxAbs(d0) >= 1.0e-12f)
				change.y = d0;
			if (PxAbs(d1) >= 1.0e-12f)
				change.z = d1;
			st.tangentImpulse0 = j0;
			st.tangentImpulse1 = j1;
		}
	}

	if (change.isZero())
		return;

	const PxVec3 impulse = roCore.n * change.x + roT.t0 * change.y + t1 * change.z;
	if (dynA)
	{
		const PxVec3 dv = maskLinear3Bit(impulse * roCore.invMassA, (flags >> eAVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
		const PxVec3 dw = roAng.spin0A * change.x + roT.spin1A * change.y + roT.spin2A * change.z;
		vA.linear += dv;
		vA.angular += dw;
		velocities[b0] = vA;
		if (velEpoch && Mode != FullReplay)
			velEpoch[b0] = sweepTag;
	}
	if (dynB)
	{
		const PxVec3 dv = maskLinear3Bit(impulse * roCore.invMassB, (flags >> eAVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
		const PxVec3 dw = roAng.spin0B * change.x + roT.spin1B * change.y + roT.spin2B * change.z;
		vB.linear -= dv;
		vB.angular -= dw;
		velocities[b1] = vB;
		if (velEpoch && Mode != FullReplay)
			velEpoch[b1] = sweepTag;
	}
}

// Fast 48B isotropic-sphere velocity visitor: packed contiguously in velPackedNormalAngRO, zero velTangentRO access.
template<AvbdVelFullMode Mode, bool TrackDirty>
__device__ __forceinline__ void avbdVisitVelIsoSphere(
	AvbdVelocityPair* PX_RESTRICT velocities,
	const AvbdGpuVelNormalCoreRO& roCore,
	const AvbdGpuVelIsoTangentRO& roIso,
	AvbdGpuVelStateRW& st,
	AvbdMaterialResidual& res,
	bool& dirtyFlag,
	PxU32* PX_RESTRICT velEpoch,
	PxU32 sweepTag)
{
	const PxU32 flags = roCore.flags;
	const bool solveN = (flags & eAVBD_VEL_SOLVE_NORMAL) != 0u;
	const bool solveT = (flags & eAVBD_VEL_SOLVE_TANGENT) != 0u;
	if (!solveN && !solveT)
		return;

	const PxU32 b0 = roCore.bodyA;
	const PxU32 b1 = roCore.bodyB;
	const bool dynA = (flags & eAVBD_VEL_DYN_A) != 0u;
	const bool dynB = (flags & eAVBD_VEL_DYN_B) != 0u;
	AvbdVelocityPair vA = (b0 != PX_MAX_U32 && b0 != 0u) ? velocities[b0] : AvbdVelocityPair{ PxVec3(0.0f), PxVec3(0.0f) };
	AvbdVelocityPair vB = (b1 != PX_MAX_U32 && b1 != 0u) ? velocities[b1] : AvbdVelocityPair{ PxVec3(0.0f), PxVec3(0.0f) };

	const PxVec3 t1 = roCore.n.cross(roIso.t0);
	PxVec3 change(0.0f);

	if (Mode == FullReplay)
	{
		change.x = st.normalImpulse;
		change.y = st.tangentImpulse0;
		change.z = st.tangentImpulse1;
	}
	else
	{
		const PxVec3 linRel = vA.linear - vB.linear;
		PxReal vt0 = linRel.dot(roIso.t0) + roIso.armA * vA.angular.dot(t1) - roIso.armB * vB.angular.dot(t1);
		PxReal vt1 = linRel.dot(t1) - roIso.armA * vA.angular.dot(roIso.t0) + roIso.armB * vB.angular.dot(roIso.t0);

		if (Mode == FullCheckFriction)
		{
			if (solveN)
			{
				const PxReal gap = linRel.dot(roCore.n) - roCore.normalTarget;
				const PxReal e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
				res.include(e, PxMax(PxAbs(gap), PxAbs(roCore.normalTarget)));
			}
			if (solveT)
			{
				PxReal j0 = st.tangentImpulse0 - roIso.tangentStep * vt0;
				PxReal j1 = st.tangentImpulse1 - roIso.tangentStep * vt1;
				avbdProjectCoulomb(st.normalImpulse, roIso.friction, j0, j1);
				const PxReal d0 = j0 - st.tangentImpulse0;
				const PxReal d1 = j1 - st.tangentImpulse1;
				res.include(PxSqrt(d0 * d0 + d1 * d1) * roIso.invTangentStep, PxSqrt(vt0 * vt0 + vt1 * vt1));
			}
			return;
		}

		if (solveN)
		{
			const PxReal gap = linRel.dot(roCore.n) - roCore.normalTarget;
			if (TrackDirty)
			{
				const PxReal e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
				const PxReal s = PxMax(PxAbs(gap), PxAbs(roCore.normalTarget));
				if (e > 1.0e-5f * PxMax(1.0f, s))
					dirtyFlag = true;
			}
			const PxReal oldN = st.normalImpulse;
			const PxReal newN = PxClamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
			st.normalImpulse = newN;
			const PxReal dN = newN - oldN;
			if (PxAbs(dN) >= 1.0e-12f)
			{
				change.x = dN;
				vt0 += roIso.normalRespT0 * dN;
				vt1 += roIso.normalRespT1 * dN;
			}
		}
		if (solveT)
		{
			PxReal j0 = st.tangentImpulse0 - roIso.tangentStep * vt0;
			PxReal j1 = st.tangentImpulse1 - roIso.tangentStep * vt1;
			avbdProjectCoulomb(st.normalImpulse, roIso.friction, j0, j1);
			const PxReal d0 = j0 - st.tangentImpulse0;
			const PxReal d1 = j1 - st.tangentImpulse1;
			if (TrackDirty)
			{
				const PxReal r = roIso.invTangentStep;
				if ((d0 * d0 + d1 * d1) * (r * r) > 1.0e-10f * PxMax(1.0f, vt0 * vt0 + vt1 * vt1))
					dirtyFlag = true;
			}
			if (PxAbs(d0) >= 1.0e-12f)
				change.y = d0;
			if (PxAbs(d1) >= 1.0e-12f)
				change.z = d1;
			st.tangentImpulse0 = j0;
			st.tangentImpulse1 = j1;
		}
	}

	if (change.isZero())
		return;

	const PxVec3 impulse = roCore.n * change.x + roIso.t0 * change.y + t1 * change.z;
	const PxVec3 unitTorque = t1 * change.y - roIso.t0 * change.z;
	if (dynA)
	{
		vA.linear += impulse * roCore.invMassA;
		vA.angular += unitTorque * roIso.armInvIA;
		velocities[b0] = vA;
		if (velEpoch && Mode != FullReplay)
			velEpoch[b0] = sweepTag;
	}
	if (dynB)
	{
		vB.linear -= impulse * roCore.invMassB;
		vB.angular -= unitTorque * roIso.armInvIB;
		velocities[b1] = vB;
		if (velEpoch && Mode != FullReplay)
			velEpoch[b1] = sweepTag;
	}
}
} // namespace

extern "C" __global__ void avbdGpuClearDestroyedWarmLaunch(
	PxU32* PX_RESTRICT warmCountPrev,
	const PxU32* PX_RESTRICT destroyedEdgeIndices,
	const PxU32 nbDestroyedEdges,
	const PxU32 capacity)
{
	const PxU32 idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < nbDestroyedEdges)
	{
		const PxU32 edgeIndex = destroyedEdgeIndices[idx];
		if (edgeIndex < capacity)
			warmCountPrev[edgeIndex] = 0u;
	}
}

extern "C" __global__ void avbdGpuPreIntegrationAllLaunch(
	const AvbdGpuPreIntDesc* PX_RESTRICT descPtr)
{
	const AvbdGpuPreIntDesc d = *descPtr;
	const PxU32 offset = d.offset;
	const PxU32 nbSolverBodies = d.nbSolverBodies;
	const PxU32 warmEdges = d.warmEdges;
	const PxReal dt = d.dt;
	const PxVec3 gravity = d.gravity;
	PxgSolverBodyData* PX_RESTRICT solverBodyDataPool = d.solverBodyDataPool;
	PxgSolverBodySleepData* PX_RESTRICT solverBodySleepDataPool = d.solverBodySleepDataPool;
	PxgSolverTxIData* PX_RESTRICT solverTxIDataPool = d.solverTxIDataPool;
	const PxgBodySim* PX_RESTRICT bodySimPool = d.bodySimPool;
	const PxNodeIndex* PX_RESTRICT islandNodeIndices = d.islandNodeIndices;
	PxAlignedTransform* PX_RESTRICT gTransforms = d.gTransforms;
	float4* PX_RESTRICT gOutVelocityPool = reinterpret_cast<float4*>(d.gOutVelocityPool);
	PxU32* PX_RESTRICT solverBodyIndices = d.solverBodyIndices;
	AvbdGpuLivePose* PX_RESTRICT livePoses = d.livePoses;
	AvbdGpuBodyPrimal* PX_RESTRICT bodiesPrimal = d.bodiesPrimal;
	AvbdGpuBodyCold* PX_RESTRICT bodiesCold = d.bodiesCold;
	PxU32* PX_RESTRICT bodyRowCounts = d.bodyRowCounts;
	AvbdGpuCounters* PX_RESTRICT counters = d.counters;
	PxU32* PX_RESTRICT colorCounts = d.colorCounts;
	PxU32* PX_RESTRICT colorRoundCounts = d.colorRoundCounts;
	PxU32* PX_RESTRICT velBodyHasStatic = d.velBodyHasStatic;
	PxU32* PX_RESTRICT edgeWarmCountCurr = d.edgeWarmCountCurr;
	PxU32* PX_RESTRICT edgeWarmClaimed = d.edgeWarmClaimed;

	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	if (tid == 0u)
		*counters = {};
	if (tid < AVBD_GPU_MAX_COLORS)
		colorCounts[tid] = 0u;
	if (tid < AVBD_GPU_MAX_COLOR_ROUNDS)
		colorRoundCounts[tid] = 0u;

	for (PxU32 e = tid; e < warmEdges; e += stride)
	{
		edgeWarmCountCurr[e] = 0u;
		edgeWarmClaimed[e] = 0u;
	}

	if (tid >= nbSolverBodies)
		return;

	bodyRowCounts[tid] = 0u;
	velBodyHasStatic[tid] = 0u;

	if (tid < offset)
	{
		// World and kinematic bodies also occupy slots in the ordinary DMA.
		const PxNodeIndex nodeIdx = islandNodeIndices[tid];
		const PxgSolverBodyData& bd = solverBodyDataPool[tid];
		solverBodySleepDataPool[tid].wakeCounter = 0.0f;
		solverBodySleepDataPool[tid].internalFlags = 0u;
		if (!nodeIdx.isStaticBody())
			solverBodyIndices[nodeIdx.index()] = tid;
		gTransforms[tid] = bd.body2World;
		gOutVelocityPool[tid] = bd.initialLinVelXYZ_invMassW;
		gOutVelocityPool[tid + nbSolverBodies] = bd.initialAngVelXYZ_penBiasClamp;
		solverTxIDataPool[tid].deltaBody2World = PxTransform(PxIdentity);
		solverTxIDataPool[tid].sqrtInvInertia = PxMat33(PxZero);

		const PxTransform startPose = bd.body2World.getTransform();
		const PxVec3 linVel(bd.initialLinVelXYZ_invMassW.x, bd.initialLinVelXYZ_invMassW.y, bd.initialLinVelXYZ_invMassW.z);
		const PxVec3 angVel(bd.initialAngVelXYZ_penBiasClamp.x, bd.initialAngVelXYZ_penBiasClamp.y, bd.initialAngVelXYZ_penBiasClamp.z);

		AvbdGpuLivePose lp;
		AvbdGpuBodyPrimal bp = {};
		AvbdGpuBodyCold bc = {};
		bc.startPose = startPose;
		bc.limits = { 1.0f, 1.0f, PX_MAX_F32, PX_MAX_F32 };
		bc.isDynamic = 0u;

		if (tid == 0u)
		{
			bc.startPose = PxTransform(PxIdentity);
			lp.p = PxVec3(0.0f);
			lp.isDynamic = 0u;
			lp.q = PxQuat(PxIdentity);
			bp.rotationTarget = PxQuat(PxIdentity);
			bc.nodeIndex = PX_INVALID_NODE;
			bc.maxContactImpulse = PX_MAX_REAL;
		}
		else
		{
			const PxVec3 pHat = startPose.p + linVel * dt;
			const PxReal angle = angVel.magnitude() * dt;
			PxQuat qHat = (angle > 0.0f) ? (PxQuat(angle, angVel.getNormalized()) * startPose.q) : startPose.q;
			qHat.normalize();
			lp.p = pHat;
			lp.isDynamic = 0u;
			lp.q = qHat;
			bp.target = pHat;
			bp.rotationTarget = qHat;
			bc.velocity = linVel;
			bc.angularVelocity = angVel;
			bc.nodeIndex = nodeIdx.index();
			bc.maxContactImpulse = bd.maxImpulse;
		}
		livePoses[tid] = lp;
		bodiesPrimal[tid] = bp;
		bodiesCold[tid] = bc;
		return;
	}

	const PxU32 nodeIndex = islandNodeIndices[tid].index();
	solverBodyIndices[nodeIndex] = tid;

	const PxgBodySim& bodySim = bodySimPool[nodeIndex];
	const float4 linVelInvMass = bodySim.linearVelocityXYZ_inverseMassW;
	const float4 angVelPenBias = bodySim.angularVelocityXYZ_maxPenBiasW;
	const float4 maxSqDamp = bodySim.maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW;
	const float4 invInertiaThresh = bodySim.inverseInertiaXYZ_contactReportThresholdW;
	const float4 sleepAngScale = bodySim.sleepAngVelAccXYZ_accelScaleW;
	const PxU32 lockFlags = bodySim.lockFlags;

	PxVec3 linVel = maskLockedLinear(
		PxVec3(linVelInvMass.x + bodySim.externalLinearAcceleration.x * dt,
			linVelInvMass.y + bodySim.externalLinearAcceleration.y * dt,
			linVelInvMass.z + bodySim.externalLinearAcceleration.z * dt),
		lockFlags);
	PxVec3 angVel = maskLockedAngular(
		PxVec3(angVelPenBias.x + bodySim.externalAngularAcceleration.x * dt,
			angVelPenBias.y + bodySim.externalAngularAcceleration.y * dt,
			angVelPenBias.z + bodySim.externalAngularAcceleration.z * dt),
		lockFlags);

	const PxTransform startPose = bodySim.body2World.getTransform();
	const PxReal invMass = linVelInvMass.w;
	const PxVec3 invInertia(invInertiaThresh.x, invInertiaThresh.y, invInertiaThresh.z);
	const PxVec3 grav = bodySim.disableGravity ? PxVec3(0.0f) : maskLockedLinear(gravity, lockFlags);

	AvbdPredictionInput predIn;
	predIn.position = startPose.p;
	predIn.rotation = startPose.q;
	predIn.velocity = linVel;
	predIn.angularVelocity = angVel;
	predIn.inverseInertia = invInertia;
	predIn.inverseMass = invMass;
	predIn.accelerationScale = sleepAngScale.w;

	const AvbdPredictionResult pred = avbdRigidPrediction(predIn, grav, dt);
	const PxU32 isDyn = (invMass > 0.0f) ? 1u : 0u;

	AvbdGpuLivePose lp;
	lp.p = pred.motion.target;
	lp.isDynamic = isDyn;
	lp.q = pred.motion.rotationTarget;
	livePoses[tid] = lp;

	AvbdGpuBodyPrimal bp;
	bp.target = pred.motion.target;
	bp.massInvH2 = pred.metric.massInvH2;
	bp.rotationTarget = pred.motion.rotationTarget;
	bp.i00 = pred.metric.inertiaWorldInvH2.column0.x;
	bp.i11 = pred.metric.inertiaWorldInvH2.column1.y;
	bp.i22 = pred.metric.inertiaWorldInvH2.column2.z;
	bp.lockFlags = lockFlags;
	bp.i01 = pred.metric.inertiaWorldInvH2.column0.y;
	bp.i02 = pred.metric.inertiaWorldInvH2.column0.z;
	bp.i12 = pred.metric.inertiaWorldInvH2.column1.z;
	bp.pad = 0.0f;
	bodiesPrimal[tid] = bp;

	AvbdGpuBodyCold bc;
	bc.startPose = startPose;
	bc.velocity = pred.motion.velocity;
	bc.invMass = invMass;
	bc.angularVelocity = pred.motion.angularVelocity;
	bc.maxContactImpulse = bodySim.body2Actor_maxImpulseW.p.w;
	bc.invInertia = invInertia;
	bc.lockFlags = lockFlags;
	bc.limits.linearDecay = 1.0f / (1.0f + PxMax(0.0f, maxSqDamp.z) * dt);
	bc.limits.angularDecay = 1.0f / (1.0f + PxMax(0.0f, maxSqDamp.w) * dt);
	bc.limits.linearLimitSq = maxSqDamp.x;
	bc.limits.angularLimitSq = maxSqDamp.y;
	bc.nodeIndex = nodeIndex;
	bc.isDynamic = isDyn;
	bc.hasContact = 0u;
	bc.pairLane = 0u;
	bc.reserved = 0u;
	bodiesCold[tid] = bc;

	PxgSolverBodyData& data = solverBodyDataPool[tid];
	data.body2World = bodySim.body2World;
	data.initialLinVelXYZ_invMassW = make_float4(linVel.x, linVel.y, linVel.z, invMass);
	data.initialAngVelXYZ_penBiasClamp = make_float4(angVel.x, angVel.y, angVel.z, angVelPenBias.w);
	data.offsetSlop = bodySim.offsetSlop;
	data.reportThreshold = invInertiaThresh.w;
	data.islandNodeIndex = PxNodeIndex(nodeIndex);
	data.maxImpulse = bc.maxContactImpulse;
	PxU32 flags = 0u;
	if (bodySim.internalFlags & PxsRigidBody::eSPECULATIVE_CCD_GPU)
		flags |= PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD;
	data.flags = flags;

	solverTxIDataPool[tid].deltaBody2World = PxTransform(PxIdentity);
	solverTxIDataPool[tid].sqrtInvInertia = PxMat33(PxZero);
	gTransforms[tid] = bodySim.body2World;
	gOutVelocityPool[tid] = linVelInvMass;
	gOutVelocityPool[tid + nbSolverBodies] = angVelPenBias;
}

extern "C" __global__ void avbdGpuPreIntegrateArticulationsLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	PX_UNUSED(solverCoreDesc);
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 a = blockIdx.x * blockDim.x + threadIdx.x;
	if (a >= iter.nbActiveArticulations)
		return;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	if (!artiDesc)
	{
		atomicOr(&iter.counters->invalid, 2u);
		return;
	}

	const PxU32 nodeIndex = artiDesc->islandNodeIndices[a + artiDesc->articulationOffset].index();
	artiDesc->solverBodyIndices[nodeIndex] = a;
	const PxgBodySim& bodySim = artiDesc->mBodySimBufferDeviceData[nodeIndex];
	const PxU32 artiRemapId = bodySim.articulationRemapId;
	PxgArticulation& arti = artiDesc->articulations[artiRemapId];
	const PxgArticulationData& artiData = arti.data;
	const PxU32 numLinks = artiData.numLinks;
	const PxU32 base = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];

	// Zero 16-byte alignment tail padding in linkJointRootStateDataBuffer so warpCopy<uint4> DMA-back is initcheck-clean.
	if (arti.linkJointRootStateDataBuffer)
	{
		const PxU32 rawBytes = PxgArticulationLinkJointRootStateData::computeSingleArticulationStateDataBufferByteSizeRaw(numLinks, artiData.numJointDofs);
		const PxU32 alignedBytes = PxgArticulationLinkJointRootStateData::computeStateDataBufferByteSizeAligned16(numLinks, artiData.numJointDofs, 1u);
		PxU32* padWords = reinterpret_cast<PxU32*>(arti.linkJointRootStateDataBuffer);
		for (PxU32 byteOff = rawBytes; byteOff < alignedBytes; byteOff += 4u)
			padWords[byteOff >> 2] = 0u;
	}

	if (artiData.numSpatialTendons > 0u || artiData.numFixedTendons > 0u || artiData.numMimicJoints > 0u ||
		artiRemapId >= iter.totalArticulationCapacity || base + numLinks > iter.totalBodies)
	{
		if (arti.motionAccelerations)
		{
			for (PxU32 l = 0u; l < numLinks; ++l)
				arti.motionAccelerations[l] = Cm::UnAlignedSpatialVector::Zero();
		}
		if (arti.linkIncomingJointForces)
		{
			for (PxU32 l = 0u; l < numLinks; ++l)
				arti.linkIncomingJointForces[l] = Cm::UnAlignedSpatialVector::Zero();
		}
		if (arti.jointAccelerations)
		{
			for (PxU32 d = 0u; d < artiData.numJointDofs; ++d)
				arti.jointAccelerations[d] = 0.0f;
		}
		atomicOr(&iter.counters->invalid, 2u); // nativeJoint::scope
		return;
	}

	iter.artiLinkBase[artiRemapId] = base;

	// Ensure joint motionMatrix / relativeQuat / jointOffsets are valid (required by Direct GPU API kinematic updates).
	for (PxU32 l = 1u; l < numLinks; ++l)
	{
		Dy::ArticulationJointCore& joint = arti.joints[l];
		const Dy::ArticulationJointCoreData& jd = arti.jointData[l];
		if (joint.jCalcUpdateFrames)
		{
			Cm::UnAlignedSpatialVector jointAxis[3];
			for (PxU32 d = 0u; d < jd.nbDof && d < 3u; ++d)
			{
				jointAxis[d] = Cm::UnAlignedSpatialVector::Zero();
				const PxU32 ind = joint.dofIds[d];
				if (ind < 6u)
					jointAxis[d][ind] = 1.0f;
			}
			joint.setJointFrame(arti.motionMatrix[l].columns, jointAxis, arti.relativeQuat[l], jd.nbDof);
		}
		if (arti.jointOffsets)
			arti.jointOffsets[l] = jd.jointOffset;
	}

	const PxReal dt = sharedDesc->dt;
	const PxVec3 gravity = artiDesc->gravity;
	const bool fixBase = (artiData.flags & PxArticulationFlag::eFIX_BASE) != 0u;
	const PxU32 dirtyUnion = artiData.gpuDirtyFlag | artiData.updateDirty;
	const bool needVelProp = artiData.confiDirty ||
		((dirtyUnion & (Dy::ArticulationDirtyFlag::eDIRTY_VELOCITIES |
			Dy::ArticulationDirtyFlag::eDIRTY_ROOT_VELOCITIES |
			Dy::ArticulationDirtyFlag::eDIRTY_POSITIONS |
			Dy::ArticulationDirtyFlag::eDIRTY_ROOT_TRANSFORM)) != 0u);

	for (PxU32 l = 0u; l < numLinks; ++l)
	{
		const PxU32 b = base + l;
		iter.bodyRowCounts[b] = 0u;
		iter.velBodyHasStatic[b] = 0u;

		const PxTransform startPose = arti.linkBody2Worlds[l];
		const PxgArticulationLink& link = arti.links[l];
		const float4 invInertiaInvMass = arti.linkProps[l].invInertiaXYZ_invMass;
		const bool isFixedRoot = (l == 0u) && fixBase;
		const PxReal invMass = isFixedRoot ? 0.0f : invInertiaInvMass.w;
		const PxVec3 invInertia = isFixedRoot
			? PxVec3(0.0f)
			: PxVec3(invInertiaInvMass.x, invInertiaInvMass.y, invInertiaInvMass.z);

		PxVec3 linVel(0.0f), angVel(0.0f);
		if (!isFixedRoot)
		{
			if (needVelProp)
			{
				if (l == 0u)
				{
					if (artiData.gpuDirtyFlag & Dy::ArticulationDirtyFlag::eDIRTY_ROOT_VELOCITIES)
					{
						angVel = arti.motionVelocities[0].top;
						linVel = arti.motionVelocities[0].bottom;
					}
					else
					{
						const float4 ivL = link.initialLinVelXYZ_invMassW;
						const float4 ivA = link.initialAngVelXYZ_penBiasClamp;
						linVel = PxVec3(ivL.x, ivL.y, ivL.z);
						angVel = PxVec3(ivA.x, ivA.y, ivA.z);
					}
				}
				else
				{
					const PxU32 pIdx = arti.parents[l];
					const AvbdVelocityPair pVel = iter.velocities[base + pIdx];
					const PxVec3 rw = startPose.p - arti.linkBody2Worlds[pIdx].p;
					Cm::UnAlignedSpatialVector linkVel(pVel.angular, pVel.linear + (-rw).cross(pVel.angular));
					const Dy::ArticulationJointCoreData& jd = arti.jointData[l];
					for (PxU32 d = 0u; d < jd.nbDof && d < 3u; ++d)
					{
						const Cm::UnAlignedSpatialVector worldCol = arti.motionMatrix[l].columns[d].rotate(startPose);
						const PxReal jv = arti.jointVelocities[jd.jointOffset + d];
						linkVel += worldCol * jv;
					}
					angVel = linkVel.top;
					linVel = linkVel.bottom;
				}
			}
			else
			{
				angVel = arti.motionVelocities[l].top;
				linVel = arti.motionVelocities[l].bottom;
			}
		}

		// Stash exact propagated pre-acceleration velocity in iter.velocities[b] for child propagation.
		iter.velocities[b] = { linVel, angVel };

		if (!isFixedRoot && arti.externalAccelerations)
		{
			// Note: externalAccelerations stores top = linear accel, bottom = angular accel.
			const Cm::UnAlignedSpatialVector extA = arti.externalAccelerations[l];
			linVel += extA.top * dt;
			angVel += extA.bottom * dt;
		}

		const PxU32 isDyn = (!isFixedRoot && invMass > 0.0f) ? 1u : 0u;
		if (!isDyn)
		{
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
			continue;
		}

		const PxVec3 grav = link.disableGravity ? PxVec3(0.0f) : gravity;
		AvbdPredictionInput predIn;
		predIn.position = startPose.p;
		predIn.rotation = startPose.q;
		predIn.velocity = linVel;
		predIn.angularVelocity = angVel;
		predIn.inverseInertia = invInertia;
		predIn.inverseMass = invMass;
		predIn.accelerationScale = 1.0f;

		const AvbdPredictionResult pred = avbdRigidPrediction(predIn, grav, dt);

		AvbdGpuLivePose lp;
		lp.p = pred.motion.target;
		lp.isDynamic = 1u;
		lp.q = pred.motion.rotationTarget;
		iter.livePoses[b] = lp;

		AvbdGpuBodyPrimal bp;
		bp.target = pred.motion.target;
		bp.massInvH2 = pred.metric.massInvH2;
		bp.rotationTarget = pred.motion.rotationTarget;
		bp.i00 = pred.metric.inertiaWorldInvH2.column0.x;
		bp.i11 = pred.metric.inertiaWorldInvH2.column1.y;
		bp.i22 = pred.metric.inertiaWorldInvH2.column2.z;
		bp.lockFlags = 0u;
		bp.i01 = pred.metric.inertiaWorldInvH2.column0.y;
		bp.i02 = pred.metric.inertiaWorldInvH2.column0.z;
		bp.i12 = pred.metric.inertiaWorldInvH2.column1.z;
		bp.pad = 0.0f;
		iter.bodiesPrimal[b] = bp;

		AvbdGpuBodyCold bc;
		bc.startPose = startPose;
		bc.velocity = pred.motion.velocity;
		bc.invMass = invMass;
		bc.angularVelocity = pred.motion.angularVelocity;
		bc.maxContactImpulse = PX_MAX_REAL;
		bc.invInertia = invInertia;
		bc.lockFlags = 0u;
		bc.limits.linearDecay = 1.0f / (1.0f + PxMax(0.0f, link.linearDamping) * dt);
		bc.limits.angularDecay = 1.0f / (1.0f + PxMax(0.0f, link.angularDamping) * dt);
		bc.limits.linearLimitSq = link.maxLinearVelocitySq;
		bc.limits.angularLimitSq = link.maxAngularVelocitySq;
		bc.nodeIndex = nodeIndex;
		bc.isDynamic = 1u;
		bc.hasContact = 0u;
		bc.pairLane = 1u;
		bc.reserved = artiRemapId;
		iter.bodiesCold[b] = bc;
	}
}

extern "C" __global__ void avbdGpuBuildContactsLaunch(
	const PxgPrePrepDesc* PX_RESTRICT prePrepDesc,
	const PxgConstraintPrepareDesc* PX_RESTRICT prepareDesc,
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid & ~1u)
		return;

	const PxU32 totalDynamicBatches = prepareDesc->numContactBatches;
	const PxU32 totalRigidBatches = totalDynamicBatches + prepareDesc->numStaticContactBatches;
	const PxU32 totalArtiBatches = prepareDesc->numArtiContactBatches + prepareDesc->numArtiStaticContactBatches + prepareDesc->numArtiSelfContactBatches;
	const PxU32 totalBatches = totalRigidBatches + totalArtiBatches;

	const PxU32 warpIndex = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
	const PxU32 lane = threadIdx.x & 31u;
	if (warpIndex >= totalBatches)
		return;

	const PxU32 patchMetaSlot = warpIndex * 32u + lane;
	if (patchMetaSlot >= iter.maxPatchMeta)
		return;

	const bool isArtiBatch = (warpIndex >= totalRigidBatches);
	const PxU32 batchIdx = isArtiBatch
		? (prepareDesc->artiContactConstraintBatchIndices[warpIndex - totalRigidBatches] + prepareDesc->numBatches)
		: prepareDesc->contactConstraintBatchIndices[warpIndex];
	const PxgBlockConstraintBatch& batch = iter.blockConstraintBatch[batchIdx];
	if (lane >= batch.mDescStride)
	{
		AvbdGpuPatchMeta empty = {};
		empty.partitionId = PX_MAX_U32;
		iter.patchMeta[patchMetaSlot] = empty;
		return;
	}

	const PxgBlockContactData& contactData = prepareDesc->blockContactCurrentPrepPool[batch.mConstraintBatchIndex];
	const PxgBlockWorkUnit& wu = prepareDesc->blockWorkUnit[batch.mConstraintBatchIndex];
	const PxgBlockContactPoint* PX_RESTRICT blockPoints = prepareDesc->blockContactPoints + batch.blockContactIndex;

	const PxNodeIndex igNodeA = batch.bodyANodeIndex[lane];
	const PxNodeIndex igNodeB = batch.bodyBNodeIndex[lane];
	auto resolveContactBody = [&](const PxNodeIndex& nIdx, PxU32 rawIdx, PxU32 remapIdx) -> PxU32
	{
		if (nIdx.isStaticBody())
			return PX_MAX_U32;
		if (nIdx.isArticulation())
		{
			if (remapIdx >= iter.totalArticulationCapacity)
				return PX_MAX_U32;
			const PxU32 base = iter.artiLinkBase[remapIdx];
			if (base == 0xFFFFFFFFu)
				return PX_MAX_U32;
			const PxU32 b = base + nIdx.articulationLinkId();
			return (b < iter.totalBodies) ? b : PX_MAX_U32;
		}
		return (rawIdx == 0u || rawIdx >= iter.numRigidBodies) ? PX_MAX_U32 : rawIdx;
	};

	const PxU32 bodyA = resolveContactBody(igNodeA, batch.bodyAIndex[lane], batch.remappedBodyAIndex[lane]);
	const PxU32 bodyB = resolveContactBody(igNodeB, batch.bodyBIndex[lane], batch.remappedBodyBIndex[lane]);
	const PxU32 nodeA = igNodeA.isArticulation()
		? ((igNodeA.index() & 0x00FFFFFFu) | ((igNodeA.articulationLinkId() + 1u) << 24))
		: igNodeA.index();
	const PxU32 nodeB = igNodeB.isArticulation()
		? ((igNodeB.index() & 0x00FFFFFFu) | ((igNodeB.articulationLinkId() + 1u) << 24))
		: igNodeB.index();

	const bool dynA = (bodyA != PX_MAX_U32 && iter.livePoses[bodyA].isDynamic != 0u);
	const bool dynB = (bodyB != PX_MAX_U32 && iter.livePoses[bodyB].isDynamic != 0u);
	const PxU32 isDynamicPair = (dynA && dynB) ? 1u : 0u;

	const PxgMaterialContactData& matData = contactData.contactData[lane];
	const float4 nRest = contactData.normal_restitutionW[lane];
	PxVec3 normal(nRest.x, nRest.y, nRest.z);
	const PxReal normalLenSq = normal.magnitudeSquared();

	const PxU32 nbPoints = matData.mNumContacts;
	const PxU32 wbBase = wu.mWriteback[lane];
	const PxU32 edgeIndex = wu.mEdgeIndex[lane];
	const bool hasForceThreshold = ((matData.mSolverFlags & PxgSolverContactFlags::eHAS_FORCE_THRESHOLDS) != 0u) &&
		(bodyA == PX_MAX_U32 || bodyA < iter.numRigidBodies) &&
		(bodyB == PX_MAX_U32 || bodyB < iter.numRigidBodies);

	AvbdGpuPatchMeta meta = {};
	meta.isDynamicPair = isDynamicPair;
	meta.hasForceThreshold = hasForceThreshold ? 1u : 0u;
	meta.bodyA = (bodyA == PX_MAX_U32) ? 0u : bodyA;
	meta.bodyB = (bodyB == PX_MAX_U32) ? 0u : bodyB;
	meta.partitionId = PX_MAX_U32;
	meta.shapeInteraction = batch.shapeInteraction[lane];

	if (nbPoints == 0u || (!dynA && !dynB) || bodyA == bodyB || normalLenSq < 1.0e-16f)
	{
		if (wbBase != 0xFFFFFFFFu)
		{
			for (PxU32 c = 0; c < nbPoints; ++c)
			{
				if (wbBase + c < iter.maxForceBufferElems)
					solverCoreDesc->forceBuffer[wbBase + c] = 0.0f;
			}
		}
		iter.patchMeta[patchMetaSlot] = meta;
		return;
	}

	PxU32 partitionId = PX_MAX_U32;
	if (isDynamicPair && !isArtiBatch && warpIndex < totalDynamicBatches && iter.nbTruePartitions > 0u)
	{
		PxU32 lo = 0u;
		PxU32 hi = iter.nbTruePartitions;
		while (lo + 1u < hi)
		{
			const PxU32 mid = (lo + hi) >> 1;
			if (warpIndex >= iter.partitionBatchOffsets[mid])
				lo = mid;
			else
				hi = mid;
		}
		partitionId = lo;
	}
	meta.partitionId = partitionId;

	normal *= rsqrtf(normalLenSq);
	PxVec3 t0, t1;
	avbdOrthonormalBasis(normal, t0, t1);

	const PxReal mu = (matData.mSolverFlags & PxgSolverContactFlags::eDISABLE_FRICTION)
		? 0.0f
		: PxMax(matData.staticFriction, matData.dynamicFriction);
	const PxReal rest = PxClamp(nRest.w, 0.0f, 1.0f);
	const PxReal restDist = matData.restDistance;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;

	const PxTransform poseA = (bodyA != PX_MAX_U32) ? iter.bodiesCold[bodyA].startPose : PxTransform(PxIdentity);
	const PxTransform poseB = (bodyB != PX_MAX_U32) ? iter.bodiesCold[bodyB].startPose : PxTransform(PxIdentity);
	PxU32 sphereMask = 0u;
	PxVec3 sphereCenterLocal[2] = { PxVec3(0.0f), PxVec3(0.0f) };
	if (iter.cmInputs && iter.gpuShapes && iter.gpuShapeNodes && iter.gpuTransformCache)
	{
		const PxgConstraintBatchHeader& batchHeader = prePrepDesc->mBatchHeaders[batchIdx];
		if (batchHeader.constraintType == PxgSolverConstraintDesc::eCONTACT ||
			batchHeader.constraintType == PxgSolverConstraintDesc::eARTICULATION_CONTACT)
		{
			const PxU32 uniqueIndex = (batchHeader.constraintType == PxgSolverConstraintDesc::eCONTACT)
				? prePrepDesc->mContactUniqueIndices[batchHeader.mStartPartitionIndex + lane]
				: prePrepDesc->mArtiContactUniqueIndices[batchHeader.mStartPartitionIndex + lane];
			const PxU32 npIndex = prePrepDesc->mNpOutputIndices[uniqueIndex];
			const PxU32 tIndex = PxsContactManagerBase::computeBucketIndexFromId(npIndex);
			if (tIndex != GPU_BUCKET_ID::eFallback && tIndex < GPU_BUCKET_ID::eCount)
			{
				const PxU32 cmOutputIndex = prePrepDesc->mCmOutputOffsets[tIndex] + (npIndex >> PxsContactManagerBase::MaxBucketBits);
				if (cmOutputIndex < iter.numGpuCmInputs)
				{
					const PxgContactManagerInput cmIn = iter.cmInputs[cmOutputIndex];
					const PxU32 shapeRefs[2] = { cmIn.shapeRef0, cmIn.shapeRef1 };
					const PxU32 tcRefs[2] = { cmIn.transformCacheRef0, cmIn.transformCacheRef1 };
					const PxNodeIndex shapeNodes[2] = { iter.gpuShapeNodes[tcRefs[0]], iter.gpuShapeNodes[tcRefs[1]] };
					const bool swapped = (!igNodeA.isStaticBody() && (shapeNodes[1] == igNodeA) && !(shapeNodes[0] == igNodeA)) ||
						(!igNodeB.isStaticBody() && (shapeNodes[0] == igNodeB) && !(shapeNodes[1] == igNodeB));
					const PxU32 bodies[2] = { bodyA, bodyB };
					const PxTransform poses[2] = { poseA, poseB };
					for (PxU32 side = 0u; side < 2u; ++side)
					{
						const PxU32 src = swapped ? (1u - side) : side;
						if (bodies[side] != PX_MAX_U32 && iter.gpuShapes[shapeRefs[src]].type == PxGeometryType::eSPHERE)
						{
							const PxVec3 worldCenter = iter.gpuTransformCache[tcRefs[src]].transform.p;
							sphereCenterLocal[side] = poses[side].q.rotateInv(worldCenter - poses[side].p);
							sphereMask |= (1u << side);
						}
					}
				}
			}
		}
	}
	const PxReal capPair = PxMin(
		(bodyA != PX_MAX_U32) ? iter.bodiesCold[bodyA].maxContactImpulse : PX_MAX_REAL,
		(bodyB != PX_MAX_U32) ? iter.bodiesCold[bodyB].maxContactImpulse : PX_MAX_REAL);

	const PxU32 prevWarmCount = (edgeIndex < iter.maxEdgeWarm) ? PxMin(iter.edgeWarmCountPrev[edgeIndex], AVBD_GPU_MAX_WARM_PER_EDGE) : 0u;
	const PxReal corr = 0.025f * iter.lengthScale;
	const PxReal corrSq = corr * corr;

	PxU32 validMask = 0u;
	PxU32 validCount = 0u;
	for (PxU32 c = 0; c < nbPoints && c < 32u; ++c)
	{
		const float4 tvMax = blockPoints[c].targetVel_maxImpulseW[lane];
		const PxReal maxImp = PxMin(tvMax.w, capPair);
		const PxU32 wbIdx = (wbBase != 0xFFFFFFFFu) ? (wbBase + c) : 0xFFFFFFFFu;
		if (maxImp <= 0.0f)
		{
			if (wbIdx != 0xFFFFFFFFu && wbIdx < iter.maxForceBufferElems)
				solverCoreDesc->forceBuffer[wbIdx] = 0.0f;
			continue;
		}
		validMask |= (1u << c);
		++validCount;
	}

	if (validCount == 0u)
	{
		iter.patchMeta[patchMetaSlot] = meta;
		return;
	}

	const PxU32 baseRow = atomicAdd(&iter.counters->numRows, validCount);
	if (baseRow + validCount > iter.maxRows)
	{
		atomicOr(&iter.counters->overflow, 1u);
		iter.patchMeta[patchMetaSlot] = meta;
		return;
	}

	if (isDynamicPair)
		iter.counters->hasDynamicPairs = 1u;

	meta.rowStart = baseRow;
	meta.rowCount = validCount;
	iter.patchMeta[patchMetaSlot] = meta;

	if (dynA)
		atomicAdd(&iter.bodyRowCounts[bodyA], validCount);
	if (dynB)
		atomicAdd(&iter.bodyRowCounts[bodyB], validCount);

	PxU32 outLocal = 0u;
	for (PxU32 c = 0; c < nbPoints && c < 32u; ++c)
	{
		if (!(validMask & (1u << c)))
			continue;

		const float4 ptSep = blockPoints[c].point_separationW[lane];
		const float4 tvMax = blockPoints[c].targetVel_maxImpulseW[lane];
		const PxVec3 point(ptSep.x, ptSep.y, ptSep.z);
		const PxReal separation = ptSep.w;
		const PxReal maxImp = PxMin(tvMax.w, capPair);
		const PxReal rawInitialC0 = separation - restDist;

		PxVec3 rA = (bodyA != PX_MAX_U32) ? poseA.q.rotateInv(point - poseA.p) : point;
		PxVec3 rB = (bodyB != PX_MAX_U32) ? poseB.q.rotateInv(point - poseB.p) : point;
		const PxVec3 detRA = rA;
		const PxVec3 detRB = rB;

		PxVec3 dualForce(0.0f);
		PxVec3 dualPenalty(AVBD_CONTACT_PENALTY_MIN);
		if (!isDynamicPair)
			dualPenalty *= AVBD_GPU_PEN_SCALE_STATIC;

		bool persistentMatched = false;
		if (prevWarmCount > 0u)
		{
			PxU32 bestSlot = PX_MAX_U32;
			PxReal bestScore = PX_MAX_F32;
			const AvbdGpuWarmEntry* PX_RESTRICT prevEntries = iter.edgeWarmPrev + size_t(edgeIndex) * AVBD_GPU_MAX_WARM_PER_EDGE;
			for (PxU32 k = 0; k < prevWarmCount; ++k)
			{
				const PxU32 claimed = iter.edgeWarmClaimed[edgeIndex];
				if (claimed & (1u << k))
					continue;
				const AvbdGpuWarmEntry& old = prevEntries[k];
				if (old.nodeA != nodeA || old.nodeB != nodeB)
					continue;
				if (old.n.dot(normal) < 0.9659258f)
					continue;
				const PxVec3 oldWorldA = (bodyA != PX_MAX_U32) ? poseA.transform(old.detectionRA) : old.detectionRA;
				const PxVec3 oldWorldB = (bodyB != PX_MAX_U32) ? poseB.transform(old.detectionRB) : old.detectionRB;
				const PxReal score = 0.5f * ((oldWorldA - point).magnitudeSquared() + (oldWorldB - point).magnitudeSquared());
				if (PxIsFinite(score) && score <= corrSq && score < bestScore)
				{
					bestScore = score;
					bestSlot = k;
				}
			}
			if (bestSlot != PX_MAX_U32)
			{
				const PxU32 prevClaim = atomicOr(&iter.edgeWarmClaimed[edgeIndex], 1u << bestSlot);
				if (!(prevClaim & (1u << bestSlot)))
				{
					const AvbdGpuWarmEntry& old = prevEntries[bestSlot];
					if (old.stick && mu > 0.0f)
					{
						const PxVec3 oldA = (bodyA != PX_MAX_U32) ? poseA.transform(old.rA) : old.rA;
						const PxVec3 oldB = (bodyB != PX_MAX_U32) ? poseB.transform(old.rB) : old.rB;
						const PxVec3 oldDelta = oldA - oldB;
						const PxVec3 tangentDrift = oldDelta - normal * oldDelta.dot(normal);
						if (old.n.dot(normal) >= 0.999f && tangentDrift.magnitudeSquared() <= corrSq)
						{
							if (sphereMask)
							{
								// Transport tangential separation to the new witness so rolling spheres
								// do not drag stale material arms while preserving static friction strain.
								const PxVec3 halfSlip = 0.5f * tangentDrift;
								rA = detRA + (bodyA != PX_MAX_U32 ? poseA.q.rotateInv(halfSlip) : halfSlip);
								rB = detRB - (bodyB != PX_MAX_U32 ? poseB.q.rotateInv(halfSlip) : halfSlip);
							}
							else
							{
								rA = old.rA;
								rB = old.rB;
							}
						}
					}
					avbdRestoreContactDual(dualForce, dualPenalty, old.dualForce, old.dualPenalty, old.t0, old.t1, t0, t1, mu);
					persistentMatched = true;
				}
			}
		}

		PxVec3 normRA = detRA;
		PxVec3 normRB = detRB;
		PxReal normalOffset = rawInitialC0;
		PxReal sphereRad0 = 0.0f;
		PxReal sphereRad1 = 0.0f;
		if (sphereMask & 1u)
		{
			const PxReal radial = normal.dot(poseA.q.rotate(detRA - sphereCenterLocal[0]));
			normalOffset += radial;
			normRA = sphereCenterLocal[0];
			sphereRad0 = radial;
		}
		if (sphereMask & 2u)
		{
			const PxReal radial = normal.dot(poseB.q.rotate(detRB - sphereCenterLocal[1]));
			normalOffset -= radial;
			normRB = sphereCenterLocal[1];
			sphereRad1 = radial;
		}
		const bool sameArms = (normRA == rA) && (normRB == rB);
		const bool zeroNormalArms = (bodyA == PX_MAX_U32 || bodyA == 0u || normRA.isZero()) && (bodyB == PX_MAX_U32 || bodyB == 0u || normRB.isZero());

		PxReal conditionedC0 = rawInitialC0;
		if (!persistentMatched)
		{
			const PxReal threshold = 0.05f * iter.lengthScale;
			const PxReal maxDepth = 0.20f * iter.lengthScale;
			if (conditionedC0 < -threshold)
			{
				const PxReal t = PxClamp((maxDepth + conditionedC0) / (maxDepth - threshold), 0.0f, 1.0f);
				conditionedC0 *= t;
			}
		}

		const PxVec3 initialA = (bodyA != PX_MAX_U32) ? poseA.transform(rA) : rA;
		const PxVec3 initialB = (bodyB != PX_MAX_U32) ? poseB.transform(rB) : rB;
		const PxVec3 initialDelta = initialA - initialB;

		AvbdGpuRowPrimal rowP = {};
		rowP.n = normal;
		const PxReal c0Neg = PxMin(conditionedC0, 0.0f);
		PxReal normalBiasVal = normalOffset - AVBD_ALPHA * c0Neg;
		if (iter.useFeatherstoneCoupling != 0u && c0Neg < 0.0f)
		{
			const bool aArtic = (bodyA != PX_MAX_U32 && bodyA >= iter.numRigidBodies &&
				(bodyA - iter.numRigidBodies) < iter.totalArtiLinks &&
				iter.artiProxies[bodyA - iter.numRigidBodies].hasEffMass != 0u);
			const bool bArtic = (bodyB != PX_MAX_U32 && bodyB >= iter.numRigidBodies &&
				(bodyB - iter.numRigidBodies) < iter.totalArtiLinks &&
				iter.artiProxies[bodyB - iter.numRigidBodies].hasEffMass != 0u);
			const bool staticOther = (bodyA == PX_MAX_U32 || bodyB == PX_MAX_U32);
			if ((aArtic || bArtic) && staticOther)
			{
				const PxReal recover = PxMin(-0.25f * c0Neg, 0.025f * PxMax(iter.lengthScale, 1.0e-3f));
				normalBiasVal = normalOffset - (c0Neg + recover);
			}
		}
		rowP.normalBias = normalBiasVal;
		rowP.t0 = t0;
		rowP.tangentBias0 = -AVBD_ALPHA * initialDelta.dot(t0);
		rowP.normalArmA = normRA;
		rowP.tangentBias1 = -AVBD_ALPHA * initialDelta.dot(t1);
		rowP.normalArmB = normRB;
		rowP.friction = mu;
		rowP.bodyA = bodyA;
		rowP.bodyB = bodyB;
		rowP.flags = (sameArms ? eAVBD_GPU_ROW_SAME_ARMS : 0u) | (isDynamicPair ? eAVBD_GPU_ROW_DYNAMIC_PAIR : 0u) |
			(zeroNormalArms ? eAVBD_GPU_ROW_ZERO_NORMAL_ARMS : 0u);
		rowP.minForce = (maxImp < 1.0e15f && dt > 0.0f) ? (-maxImp * invDt) : -PX_MAX_REAL;
		rowP.tangentArmA = rA;
		rowP.tangentArmB = rB;

		AvbdGpuRowCold rowC = {};
		rowC.detectionArms[0] = detRA;
		rowC.detectionArms[1] = detRB;
		rowC.offset = normalOffset;
		rowC.normalC0 = conditionedC0;
		rowC.restitution = rest;
		rowC.edgeIndex = edgeIndex;
		rowC.writebackIndex = (wbBase != 0xFFFFFFFFu && (wbBase + c) < iter.maxForceBufferElems) ? (wbBase + c) : 0xFFFFFFFFu;
		rowC.fresh = persistentMatched ? 0u : 1u;
		rowC.nodeIndexA = nodeA;
		rowC.nodeIndexB = nodeB;
		rowC.partitionId = partitionId;
		rowC.sphereMask = sphereMask;
		rowC.sphereRadius[0] = sphereRad0;
		rowC.sphereRadius[1] = sphereRad1;

		AvbdGpuDual dual = {};
		dual.force = dualForce;
		dual.penalty = dualPenalty;
		dual.stick = 0u;

		const PxReal wN = avbdRowMobilityCold(iter.bodiesCold, iter.livePoses, rowP, normal, false);
		if (wN > 0.0f && dt > 0.0f)
			avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
		if (dual.force.x < 0.0f)
			avbdConditionRowTangents(iter.bodiesCold, iter.livePoses, rowP, t1, dt, dual);

		const PxU32 rowIdx = baseRow + (outLocal++);
		iter.rowsPrimal[rowIdx] = rowP;
		iter.rowsCold[rowIdx] = rowC;
		iter.duals[rowIdx] = dual;
	}
}

extern "C" __global__ __launch_bounds__(256) void avbdGpuGraphAndColorCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	PX_UNUSED(solverCoreDesc);
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (loadVolatile(&iter.counters->invalid) & ~1u)
		return;
	const PxU32 n = iter.totalBodies;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 nbBlocks = gridDim.x;
	const PxU32 hasDynPairs = loadVolatile(&iter.counters->hasDynamicPairs);

	// Zero active velocity partition counts before VelocityPrepare/Solve runs.
	for (PxU32 e = tid; e < iter.nbTruePartitions; e += stride)
	{
		iter.velPartPatchCounts[e] = 0u;
		iter.velPartRowCounts[e] = 0u;
	}

	// Pass 1a: Per-block sum of row counts & contact bodies.
	const PxU32 perBlock = (n + nbBlocks - 1u) / nbBlocks;
	const PxU32 chunkBegin = PxMin(n, blockIdx.x * perBlock);
	const PxU32 chunkEnd = PxMin(n, chunkBegin + perBlock);

	PxU32 localRowSum = 0u;
	PxU32 localContactSum = 0u;
	for (PxU32 b = chunkBegin + threadIdx.x; b < chunkEnd; b += blockDim.x)
	{
		const PxU32 cnt = iter.livePoses[b].isDynamic ? iter.bodyRowCounts[b] : 0u;
		localRowSum += cnt;
		localContactSum += (cnt > 0u) ? 1u : 0u;
	}

	__shared__ PxU32 shRow[AVBD_GPU_BLOCK_DIM];
	__shared__ PxU32 shContact[AVBD_GPU_BLOCK_DIM];
	shRow[threadIdx.x] = localRowSum;
	shContact[threadIdx.x] = localContactSum;
	__syncthreads();

	for (PxU32 s = AVBD_GPU_BLOCK_DIM >> 1; s > 0u; s >>= 1)
	{
		if (threadIdx.x < s)
		{
			shRow[threadIdx.x] += shRow[threadIdx.x + s];
			shContact[threadIdx.x] += shContact[threadIdx.x + s];
		}
		__syncthreads();
	}

	if (threadIdx.x == 0u)
	{
		iter.blockSums[blockIdx.x] = shRow[0];
		iter.blockContactCounts[blockIdx.x] = shContact[0];
	}

	avbdGridSync();

	// Pass 1b: Block 0 computes exclusive offsets across blocks.
	if (blockIdx.x == 0u)
	{
		const PxU32 valR = (threadIdx.x < nbBlocks) ? iter.blockSums[threadIdx.x] : 0u;
		const PxU32 valC = (threadIdx.x < nbBlocks) ? iter.blockContactCounts[threadIdx.x] : 0u;
		shRow[threadIdx.x] = valR;
		shContact[threadIdx.x] = valC;
		__syncthreads();

		for (PxU32 s = 1u; s < AVBD_GPU_BLOCK_DIM; s <<= 1)
		{
			const PxU32 addR = (threadIdx.x >= s) ? shRow[threadIdx.x - s] : 0u;
			const PxU32 addC = (threadIdx.x >= s) ? shContact[threadIdx.x - s] : 0u;
			__syncthreads();
			if (threadIdx.x >= s)
			{
				shRow[threadIdx.x] += addR;
				shContact[threadIdx.x] += addC;
			}
			__syncthreads();
		}

		if (threadIdx.x < nbBlocks)
		{
			iter.blockSums[threadIdx.x] = (threadIdx.x > 0u) ? shRow[threadIdx.x - 1u] : 0u;
			iter.blockContactCounts[threadIdx.x] = (threadIdx.x > 0u) ? shContact[threadIdx.x - 1u] : 0u;
		}
		if (threadIdx.x == AVBD_GPU_BLOCK_DIM - 1u)
		{
			if (iter.counters->numRows > iter.maxRows)
				iter.counters->numRows = iter.maxRows;
			iter.bodyOffsets[n] = shRow[AVBD_GPU_BLOCK_DIM - 1u];
			iter.counters->totalContactBodies = shContact[AVBD_GPU_BLOCK_DIM - 1u];
		}
	}

	avbdGridSync();

	// Pass 1c: Each block performs local tile scans starting from its block prefix base.
	PxU32 carryR = iter.blockSums[blockIdx.x];
	PxU32 carryC = iter.blockContactCounts[blockIdx.x];
	for (PxU32 tile = chunkBegin; tile < chunkEnd; tile += AVBD_GPU_BLOCK_DIM)
	{
		const PxU32 b = tile + threadIdx.x;
		const PxU32 cnt = (b < chunkEnd && iter.livePoses[b].isDynamic) ? iter.bodyRowCounts[b] : 0u;
		const PxU32 hasC = (cnt > 0u) ? 1u : 0u;

		shRow[threadIdx.x] = cnt;
		shContact[threadIdx.x] = hasC;
		__syncthreads();

		for (PxU32 s = 1u; s < AVBD_GPU_BLOCK_DIM; s <<= 1)
		{
			const PxU32 addR = (threadIdx.x >= s) ? shRow[threadIdx.x - s] : 0u;
			const PxU32 addC = (threadIdx.x >= s) ? shContact[threadIdx.x - s] : 0u;
			__syncthreads();
			if (threadIdx.x >= s)
			{
				shRow[threadIdx.x] += addR;
				shContact[threadIdx.x] += addC;
			}
			__syncthreads();
		}

		if (b < chunkEnd)
		{
			const PxU32 exclR = carryR + ((threadIdx.x > 0u) ? shRow[threadIdx.x - 1u] : 0u);
			const PxU32 exclC = carryC + ((threadIdx.x > 0u) ? shContact[threadIdx.x - 1u] : 0u);
			iter.bodyOffsets[b] = exclR;
			iter.bodyWriteCursors[b] = exclR;
			if (hasC)
			{
				iter.contactBodies[exclC] = b;
				iter.bodyColors[b] = hasDynPairs ? 0xFFFFFFFFu : 0u;
			}
			else
			{
				iter.bodyColors[b] = 0xFFFFFFFEu;
			}
		}

		carryR += shRow[AVBD_GPU_BLOCK_DIM - 1u];
		carryC += shContact[AVBD_GPU_BLOCK_DIM - 1u];
		__syncthreads();
	}

	avbdGridSync();

	const PxU32 totalContactBodies = loadVolatile(&iter.counters->totalContactBodies);
	if (totalContactBodies == 0u)
		return;

	// Pass 2: Parallel CSR scatter over active rows.
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	for (PxU32 r = tid; r < numRows; r += stride)
	{
		const AvbdGpuRowPrimal& row = iter.rowsPrimal[r];
		const PxU32 bodies[2] = { row.bodyA, row.bodyB };
		for (PxU32 s = 0; s < 2u; ++s)
		{
			const PxU32 b = bodies[s];
			if (b < n && iter.livePoses[b].isDynamic)
			{
				const PxU32 dst = atomicAdd(&iter.bodyWriteCursors[b], 1u);
				iter.bodyRowIndices[dst] = r;
			}
		}
	}

	avbdGridSync();

	// Fast path when there are no dynamic-dynamic contacts: single color 0 bucket.
	if (hasDynPairs == 0u)
	{
		if (tid == 0u)
		{
			iter.counters->numVertexColors = 1u;
			iter.counters->primalHeadColors = (totalContactBodies > AVBD_GPU_PRIMAL_TAIL_MAX) ? 1u : 0u;
			iter.counters->coloredBodies = totalContactBodies;
			iter.counters->overflowCount = 0u;
			iter.colorOffsets[0] = 0u;
			iter.colorOffsets[1] = totalContactBodies;
		}
		for (PxU32 k = tid; k < totalContactBodies; k += stride)
			iter.colorBodies[k] = iter.contactBodies[k];
		return;
	}

	// Pass 3a: LDF + hash-priority Speculative Parallel First-Fit Coloring (reusing bodyWriteCursors as specColors).
	// Direct Round 0 greedily commits local maxima as color 0 without an extra speculate pass.
	PxU32 localCommitted0 = 0u;
	for (PxU32 k = tid; k < totalContactBodies; k += stride)
	{
		const PxU32 b = iter.contactBodies[k];
		iter.bodyWriteCursors[b] = 0u;
		const PxU32 pB = avbdColorKey(b, iter.bodyOffsets);
		const PxU32 begin = iter.bodyOffsets[b];
		const PxU32 end = iter.bodyOffsets[b + 1u];
		bool conflict = false;

		for (PxU32 slot = begin; slot < end; ++slot)
		{
			const AvbdGpuRowPrimal& row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
			const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
			if (other >= n || !iter.livePoses[other].isDynamic)
				continue;
			const PxU32 pO = avbdColorKey(other, iter.bodyOffsets);
			if (pO > pB || (pO == pB && other > b))
			{
				conflict = true;
				break;
			}
		}

		if (!conflict)
		{
			iter.bodyColors[b] = 0u;
			++localCommitted0;
		}
	}
	for (PxU32 off = 16u; off > 0u; off >>= 1)
		localCommitted0 += __shfl_down_sync(0xFFFFFFFFu, localCommitted0, off);
	if ((threadIdx.x & 31u) == 0u && localCommitted0 > 0u)
		atomicAdd(&iter.colorRoundCounts[0], localCommitted0);

	avbdGridSync();

	PxU32 coloredSoFar = loadVolatile(&iter.colorRoundCounts[0]);
	if (tid == 0u)
		iter.colorCounts[0] = coloredSoFar;

	if (coloredSoFar < totalContactBodies)
	{
		for (PxU32 r = 1u; r < AVBD_GPU_MAX_COLOR_ROUNDS; ++r)
		{
			const PxU32 roundTag = (r + 1u) << 8;
			for (PxU32 k = tid; k < totalContactBodies; k += stride)
			{
				const PxU32 b = iter.contactBodies[k];
				if (iter.bodyColors[b] != 0xFFFFFFFFu)
					continue;

				const PxU32 begin = iter.bodyOffsets[b];
				const PxU32 end = iter.bodyOffsets[b + 1u];
				PxU32 usedMask = 0u;

				for (PxU32 slot = begin; slot < end; ++slot)
				{
					const AvbdGpuRowPrimal& row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
					const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
					if (other >= n || !iter.livePoses[other].isDynamic)
						continue;
					const PxU32 oc = iter.bodyColors[other];
					if (oc < AVBD_GPU_MAX_COLORS)
						usedMask |= (1u << oc);
				}

				const PxU32 freeCol = (usedMask != 0xFFFFFFFFu) ? PxU32(__ffs(int(~usedMask)) - 1) : AVBD_GPU_MAX_COLORS;
				iter.bodyWriteCursors[b] = roundTag | freeCol;
			}

			avbdGridSync();

			PxU32 localCommitted = 0u;
			for (PxU32 k = tid; k < totalContactBodies; k += stride)
			{
				const PxU32 b = iter.contactBodies[k];
				if (iter.bodyColors[b] != 0xFFFFFFFFu)
					continue;

				const PxU32 myTag = iter.bodyWriteCursors[b];
				const PxU32 pB = avbdColorKey(b, iter.bodyOffsets);
				const PxU32 begin = iter.bodyOffsets[b];
				const PxU32 end = iter.bodyOffsets[b + 1u];
				bool conflict = false;

				for (PxU32 slot = begin; slot < end; ++slot)
				{
					const AvbdGpuRowPrimal& row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
					const PxU32 other = (row.bodyA == b) ? row.bodyB : row.bodyA;
					if (other >= n || !iter.livePoses[other].isDynamic)
						continue;
					if (iter.bodyWriteCursors[other] == myTag)
					{
						const PxU32 pO = avbdColorKey(other, iter.bodyOffsets);
						if (pO > pB || (pO == pB && other > b))
						{
							conflict = true;
							break;
						}
					}
				}

				if (!conflict)
				{
					const PxU32 freeCol = myTag & 0xFFu;
					iter.bodyColors[b] = freeCol;
					if (freeCol < AVBD_GPU_MAX_COLORS)
						atomicAdd(&iter.colorCounts[freeCol], 1u);
					++localCommitted;
				}
			}
			for (PxU32 off = 16u; off > 0u; off >>= 1)
				localCommitted += __shfl_down_sync(0xFFFFFFFFu, localCommitted, off);
			if ((threadIdx.x & 31u) == 0u && localCommitted > 0u)
				atomicAdd(&iter.colorRoundCounts[r], localCommitted);

			avbdGridSync();
			coloredSoFar += loadVolatile(&iter.colorRoundCounts[r]);
			if (coloredSoFar >= totalContactBodies)
				break;
		}
	}

	// Pass 3b: Sort non-empty color buckets descending by count (using shRow in shared mem) and compute offsets.
	if (tid == 0u)
	{
		PxU32 nAct = 0u;
		for (PxU32 c = 0u; c < AVBD_GPU_MAX_COLORS; ++c)
		{
			iter.colorCursors[c] = 0u;
			if (iter.colorCounts[c] > 0u)
				shRow[nAct++] = c;
		}
		for (PxU32 i = 1u; i < nAct; ++i)
		{
			const PxU32 key = shRow[i];
			const PxU32 keyCnt = iter.colorCounts[key];
			PxU32 j = i;
			while (j > 0u && iter.colorCounts[shRow[j - 1u]] < keyCnt)
			{
				shRow[j] = shRow[j - 1u];
				--j;
			}
			shRow[j] = key;
		}
		PxU32 off = 0u;
		PxU32 headCols = 0u;
		for (PxU32 idx = 0u; idx < nAct; ++idx)
		{
			const PxU32 origC = shRow[idx];
			const PxU32 cnt = iter.colorCounts[origC];
			iter.colorOffsets[idx] = off;
			iter.colorCursors[origC] = off;
			off += cnt;
			if (cnt > AVBD_GPU_PRIMAL_TAIL_MAX)
				headCols = idx + 1u;
		}
		iter.colorOffsets[nAct] = off;
		iter.counters->coloredBodies = off;
		iter.counters->numVertexColors = nAct;
		iter.counters->primalHeadColors = headCols;
		iter.counters->overflowCount = 0u;
	}

	avbdGridSync();

	// Pass 3c: Scatter contact bodies into dense per-color contiguous lists.
	for (PxU32 k = tid; k < totalContactBodies; k += stride)
	{
		const PxU32 b = iter.contactBodies[k];
		const PxU32 col = iter.bodyColors[b];
		if (col < AVBD_GPU_MAX_COLORS)
		{
			const PxU32 dst = atomicAdd(&iter.colorCursors[col], 1u);
			iter.colorBodies[dst] = b;
		}
		else
		{
			const PxU32 dst = atomicAdd(&iter.counters->overflowCount, 1u);
			iter.overflowBodies[dst] = b;
		}
	}
}

#include "PxgFEMCloth.h"
#include "avbd/surface/SurfacePrimal.cuh"
#include "avbdSurfaceRows.cuh"
#include "avbdNativeJoint.cuh"
#include "avbdGeneralJoint.cuh"
#include "avbdSoftRigid.cuh"
#include "avbdVolumeRows.cuh"

__device__ __noinline__ void avbdSolvePrimalBodyNoInline(
	PxU32 b,
	AvbdGpuLivePose* PX_RESTRICT poses,
	const IterativeSolveDataAvbd& iter)
{
	avbdSolvePrimalBody(b, poses, iter);
}

__device__ __noinline__ void avbdUpdateDualRowNoInline(
	PxU32 r,
	const AvbdGpuLivePose* PX_RESTRICT poses,
	const IterativeSolveDataAvbd& iter,
	PxReal dt)
{
	avbdUpdateDualRow(r, poses, iter, dt);
}

template<bool withSheet, bool withVolume = false>
__device__ __forceinline__ void solveAvbdPrimalDual(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxU32 useSharedPose, const SurfaceTable* sheet, PxgFEMCloth* cloth,
	const AvbdVolumeTable* volume = nullptr, PxgSoftBody* body = nullptr)
{
	extern __shared__ PxU8 shPoseRaw[];
	AvbdGpuLivePose* shPoses = reinterpret_cast<AvbdGpuLivePose*>(shPoseRaw);

	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const bool solveRigid = (!withSheet && !withVolume);
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	if (solveRigid && numRows == 0u)
		return;

	const PxU32 numSolverBodies = iter.totalBodies;
	const PxU32 numColors = loadVolatile(&iter.counters->numVertexColors);
	const PxU32 headColors = (gridDim.x == 1u) ? numColors : PxMin(numColors, loadVolatile(&iter.counters->primalHeadColors));
	const PxU32 overflowCount = loadVolatile(&iter.counters->overflowCount);
	const PxReal dt = sharedDesc->dt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 primalTid = threadIdx.x * gridDim.x + blockIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	const bool useSh = (solveRigid && gridDim.x == 1u && useSharedPose != 0u);
	AvbdGpuLivePose* PX_RESTRICT poses = useSh ? shPoses : iter.livePoses;
	if (useSh)
	{
		for (PxU32 b = threadIdx.x; b < numSolverBodies; b += blockDim.x)
			shPoses[b] = iter.livePoses[b];
		__syncthreads();
	}

	const bool sheetHasDynamic = withSheet && (sheet->dynamicCount != nullptr) && (*sheet->dynamicCount != 0u);
	if (withSheet && sheet->count <= 4096u)
	{
		// Substep compact sheets (4 substeps x 4 full V-cycle iterations) to reduce
		// BDF1 numerical damping 4x while keeping dynamic contact duals warm-started
		// across substeps for lively swing, smooth folds, and zero resting drift.
		const PxU32 substeps = 4u;
		const PxU32 itersPerSub = 4u;
		const PxReal h = dt * (1.0f / float(substeps));
		const PxReal invH = float(substeps) * sharedDesc->invDtF32;
		const PxReal massScale = float(substeps * substeps);
		const float sheetDynGrow = 1.5f;

		if (sheetHasDynamic)
		{
			softRigid::zeroAccum(sheet->rigidAccum, sheet->numRigidBodies, tid, stride, true);
			avbdGridSync();
			softRigid::initClothSubstepRigids(*sheet, iter, sharedDesc->invDtF32, tid, stride);
		}
		for (PxU32 s = 0u; s < substeps; ++s)
		{
			softRigid::beginClothSubstep(*sheet, *cloth, iter, s, substeps, dt, h, tid, stride, sheetHasDynamic);
			buildSurfaceOgc(*sheet, *cloth, h, tid, stride);
			if (sheet->diagnostics[3])
			{
				publishSurface(*sheet, *cloth, h, tid, stride, dt);
				if (!tid)
				{
					*sheet->failure = 1u;
					atomicOr(&iter.counters->invalid, 2u);
					__threadfence_system();
				}
				return;
			}
			seedSurface(*sheet, *cloth, tid, stride);
			avbdGridSync();
			for (PxU32 it = 0u; it < itersPerSub; ++it)
			{
				surfacePrimal(*sheet, *cloth, h, tid, stride, it, itersPerSub, true);
				if (sheetHasDynamic)
				{
					softRigid::zeroAccum(sheet->rigidAccum, sheet->numRigidBodies, tid, stride, false);
					avbdGridSync();
					softRigid::accumulateClothDynamicRigids(*sheet, *cloth, iter, tid, stride);
					avbdGridSync();
					softRigid::solveCoupledRigids(iter, sheet->rigidAccum, sheet->numRigidBodies, tid, stride, true, massScale);
					avbdGridSync();
					softRigid::refreshClothDynamicRows(*sheet, iter, tid, stride);
					avbdGridSync();
				}
				surfaceDual(*sheet, *cloth, tid, stride, PX_MAX_U32, sheetDynGrow);
				avbdGridSync();
			}
			if (s + 1u < substeps)
				softRigid::endClothSubstep(*sheet, *cloth, iter, invH, tid, stride, sheetHasDynamic);
		}
		if (!tid && sheet->diagnostics[3])
		{
			*sheet->failure = 1u;
			atomicOr(&iter.counters->invalid, 2u);
			__threadfence_system();
		}
		publishSurface(*sheet, *cloth, h, tid, stride, dt);
		if (sheetHasDynamic)
		{
			avbdGridSync();
			softRigid::commitCoupledRigids(iter, sheet->rigidAccum, sheet->numRigidBodies, sheet->hasJoints,
				sharedDesc->invDtF32, sheet->diagnostics[3] != 0u, tid, stride, true, invH);
		}
		return;
	}
	if (withSheet)
	{
		if (sheetHasDynamic)
		{
			softRigid::zeroAccum(sheet->rigidAccum, sheet->numRigidBodies, tid, stride, true);
			avbdGridSync();
		}
		buildSurfaceOgc(*sheet, *cloth, dt, tid, stride);
		if (sheet->diagnostics[3])
		{
			if (!tid)
			{
				*sheet->failure = 1u;
				atomicOr(&iter.counters->invalid, 2u);
				__threadfence_system();
			}
			return;
		}
		seedSurface(*sheet, *cloth, tid, stride);
		avbdGridSync();
	}
	if (withVolume) volumeRows::begin(*volume, *body, iter, dt, tid, stride);
	const PxU32 totalIters = AVBD_GPU_ITERATIONS;
	const float sheetDynGrow = 4.f;
	for (PxU32 it = 0u; it < totalIters; ++it)
	{
		if (solveRigid)
		{
			for (PxU32 c = 0u; c < headColors; ++c)
			{
				const PxU32 cBegin = iter.colorOffsets[c];
				const PxU32 cEnd = iter.colorOffsets[c + 1u];
				for (PxU32 k = cBegin + primalTid; k < cEnd; k += stride)
					avbdSolvePrimalBody(iter.colorBodies[k], poses, iter);
				avbdGridSync();
			}

			if (headColors < numColors)
			{
				if (blockIdx.x == 0u)
				{
					for (PxU32 c = headColors; c < numColors; ++c)
					{
						const PxU32 cBegin = iter.colorOffsets[c];
						const PxU32 cEnd = iter.colorOffsets[c + 1u];
						for (PxU32 k = cBegin + threadIdx.x; k < cEnd; k += blockDim.x)
							avbdSolvePrimalBody(iter.colorBodies[k], poses, iter);
						__syncthreads();
					}
				}
				avbdGridSync();
			}

			if (overflowCount > 0u)
			{
				if (tid == 0u)
				{
					for (PxU32 k = 0u; k < overflowCount; ++k)
						avbdSolvePrimalBody(iter.overflowBodies[k], poses, iter);
				}
				avbdGridSync();
			}
		}

		if (withSheet)
		{
			surfacePrimal(*sheet, *cloth, dt, tid, stride, it, totalIters);
			if (sheetHasDynamic)
			{
				softRigid::zeroAccum(sheet->rigidAccum, sheet->numRigidBodies, tid, stride, false);
				avbdGridSync();
				softRigid::accumulateClothDynamicRigids(*sheet, *cloth, iter, tid, stride);
				avbdGridSync();
				softRigid::solveCoupledRigids(iter, sheet->rigidAccum, sheet->numRigidBodies, tid, stride);
				avbdGridSync();
				softRigid::refreshClothDynamicRows(*sheet, iter, tid, stride);
				avbdGridSync();
			}
			surfaceDual(*sheet, *cloth, tid, stride, PX_MAX_U32, sheetDynGrow);
		}
		if (withVolume) volumeRows::primal(*volume, *body, iter, dt, tid, stride, it);
		if (solveRigid)
		{
			for (PxU32 r = tid; r < numRows; r += stride)
				avbdUpdateDualRow(r, poses, iter, dt);
		}
		avbdGridSync();
	}

	if (withSheet)
	{
		if (!tid && sheet->diagnostics[3])
		{
			*sheet->failure = 1u;
			atomicOr(&iter.counters->invalid, 2u);
			__threadfence_system();
		}
		publishSurface(*sheet, *cloth, dt, tid, stride);
		if (sheetHasDynamic)
		{
			avbdGridSync();
			softRigid::commitCoupledRigids(iter, sheet->rigidAccum, sheet->numRigidBodies, sheet->hasJoints,
				sharedDesc->invDtF32, sheet->diagnostics[3] != 0u, tid, stride);
		}
	}
	if (withVolume)
	{
		volumeRows::publish(*volume, *body, dt, tid, stride);
		if (!tid && (*volume->invalid) != 0u)
			atomicOr(&iter.counters->invalid, 2u);
		if (volume->dynamicCount && *volume->dynamicCount != 0u)
		{
			avbdGridSync();
			softRigid::commitCoupledRigids(iter, volume->rigidAccum, volume->numRigidBodies, volume->hasJoints,
				sharedDesc->invDtF32, (*volume->invalid) != 0u, tid, stride);
		}
	}
	if (useSh)
	{
		for (PxU32 b = threadIdx.x; b < numSolverBodies; b += blockDim.x)
			iter.livePoses[b] = shPoses[b];
	}
}

extern "C" __global__ __launch_bounds__(256, 3) void avbdGpuPrimalDualCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxU32 useSharedPose)
{
    solveAvbdPrimalDual<false>(solverCoreDesc,sharedDesc,useSharedPose,NULL,NULL);
}

extern "C" __global__ __launch_bounds__(256, 3) void avbdGpuSurfaceCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxU32 useSharedPose, SurfaceTable table, PxgFEMCloth* cloths)
{
    solveAvbdPrimalDual<true>(solverCoreDesc,sharedDesc,useSharedPose,&table,cloths+table.slot);
}

extern "C" __global__ __launch_bounds__(128, 6) void avbdGpuVolumeCoopLaunch(
	const PxgSolverCoreDesc* solver, PxgSolverSharedDesc<IterativeSolveDataAvbd>* shared,
	const AvbdVolumeTable* tablePtr, PxgSoftBody* bodies)
{
	const AvbdVolumeTable table = *tablePtr;
	solveAvbdPrimalDual<false, true>(solver, shared, 0u, nullptr, nullptr, &table, bodies + table.slot);
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuJointSetupCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT pPtr)
{
	PX_UNUSED(solverCoreDesc);
	const nativeJoint::Program p = *pPtr;
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 numSolverBodies = iter.totalBodies;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	if (tid == 0u)
	{
		*p.state = {};
		const PxU32 expectedRigid = p.pre->numTotalConstraints + p.pre->numTotalStaticConstraints;
		const PxU32 expectedArtiExt = p.pre->numTotalArtiConstraints +
			p.pre->numTotalStaticArtiConstraints + p.pre->numTotalSelfArtiConstraints;
		const bool badDt = !(dt > 0.0f) || !PxIsFinite(dt) || !PxIsFinite(invDt) || !PxIsFinite(invDt * invDt);
		const bool badCount = (p.rigidJointCount != expectedRigid) ||
			(p.artiExtJointCount != expectedArtiExt) ||
			(p.count != p.rigidJointCount + p.artiExtJointCount + p.artiIntJointCount) ||
			(p.dense && (p.staticCount != 0u || p.artiExtJointCount != 0u || p.artiIntJointCount != 0u || p.count != p.pre->nbD6RigidJoints));
		if (p.unsupported || badDt || badCount)
		{
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::scope));
		}
		if (iter.nbActiveArticulations > 0u)
			p.state->anyGeneral = 1u;
	}
	if (p.count > 0u || iter.nbActiveArticulations > 0u)
	{
		for (PxU32 b = tid; b < numSolverBodies; b += stride)
		{
			p.bodyJointCount[b] = 0u;
			p.bodyGroupId[b] = PX_MAX_U32;
		}
	}
	avbdGridSync();

	if (loadVolatile(&iter.counters->invalid) & ~1u)
	{
		nativeJoint::reportReject(p, iter, tid);
		return;
	}
	if (p.count == 0u)
	{
		if (iter.nbActiveArticulations > 0u && tid == 0u)
			p.state->mode = nativeJoint::eMODE_GENERAL_COLORED;
		return;
	}

	// Step 1: Validate and bind every active joint slot (rigid, external articulation, internal articulation).
	const PxgPrePrepDesc& pre = *p.pre;
	const PxU32 artiExtEnd = p.rigidJointCount + p.artiExtJointCount;
	auto resolveAnyEndpoint = [&](const PxNodeIndex& node, PxU32 e, PxU32& bOut, bool& dynOut, PxU32& wFlags, PxU32& faultOut)
	{
		if (node.isStaticBody())
		{
			bOut = 0u;
			dynOut = false;
			wFlags |= e ? nativeJoint::eWORK_STATIC_B : nativeJoint::eWORK_STATIC_A;
			return;
		}
		if (node.isArticulation())
		{
			if (node.index() >= p.nodes || !iter.artiCoreDesc)
			{
				faultOut = nativeJoint::endpoint;
				return;
			}
			const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[node.index()].articulationRemapId;
			if (artiRemapId >= iter.totalArticulationCapacity)
			{
				faultOut = nativeJoint::endpoint;
				return;
			}
			const PxU32 base = iter.artiLinkBase[artiRemapId];
			if (base == 0xFFFFFFFFu)
			{
				faultOut = nativeJoint::endpoint;
				return;
			}
			const PxU32 b = base + node.articulationLinkId();
			if (b >= numSolverBodies)
			{
				faultOut = nativeJoint::endpoint;
				return;
			}
			bOut = b;
			dynOut = (iter.bodiesCold[b].isDynamic != 0u);
			if (!dynOut)
				wFlags |= e ? nativeJoint::eWORK_KIN_B : nativeJoint::eWORK_KIN_A;
			return;
		}
		if (node.index() >= p.nodes)
		{
			faultOut = nativeJoint::endpoint;
			return;
		}
		const PxU32 b = pre.solverBodyIndices[node.index()];
		if (!b || b >= iter.numRigidBodies)
		{
			faultOut = nativeJoint::endpoint;
			return;
		}
		const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		if (bc.nodeIndex != node.index())
		{
			faultOut = nativeJoint::endpoint;
			return;
		}
		bOut = b;
		dynOut = (bc.isDynamic != 0u);
		if (!dynOut)
			wFlags |= e ? nativeJoint::eWORK_KIN_B : nativeJoint::eWORK_KIN_A;
	};

	for (PxU32 id = tid; id < p.count; id += stride)
	{
		PxU32 fault = 0u;

		if (id >= artiExtEnd)
		{
			// Range 3: Internal reduced-coordinate articulation joint.
			const PxU32 localIntId = id - artiExtEnd;
			const PxU32 packed = p.artiJointOwner[localIntId];
			const PxU32 activeArtiIdx = packed >> 16;
			const PxU32 linkId = packed & 0xFFFFu;
			const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
			if (!artiDesc || activeArtiIdx >= iter.nbActiveArticulations)
			{
				fault = nativeJoint::endpoint;
			}
			else
			{
				const PxU32 nodeIndex = artiDesc->islandNodeIndices[activeArtiIdx + artiDesc->articulationOffset].index();
				const PxU32 artiRemapId = artiDesc->mBodySimBufferDeviceData[nodeIndex].articulationRemapId;
				const PxgArticulation& arti = artiDesc->articulations[artiRemapId];
				const PxU32 numLinks = arti.data.numLinks;
				const PxU32 base = iter.artiLinkBase[artiRemapId];
				if (linkId == 0u || linkId >= numLinks || base == 0xFFFFFFFFu)
				{
					fault = nativeJoint::endpoint;
				}
				else
				{
					const PxU32 parentLinkId = arti.parents[linkId];
					const PxU32 bA = base + parentLinkId;
					const PxU32 bB = base + linkId;
					if (parentLinkId >= numLinks || bA >= numSolverBodies || bB >= numSolverBodies || bA == bB)
					{
						fault = nativeJoint::endpoint;
					}
					else
					{
						nativeJoint::Work& w = p.work[id];
						w.solver[0] = bA;
						w.solver[1] = bB;
						w.slot = artiRemapId;
						w.wb = linkId;
						w.locked = 0u;
						w.linBreakForce = PX_MAX_F32;
						w.angBreakForce = PX_MAX_F32;
						w.invMassScale[0] = w.invMassScale[1] = w.invMassScale[2] = w.invMassScale[3] = 1.0f;
						const bool dynA = (iter.bodiesCold[bA].isDynamic != 0u);
						const bool dynB = (iter.bodiesCold[bB].isDynamic != 0u);
						PxU32 wFlags = nativeJoint::eWORK_ARTIC_INTERNAL;
						if (!dynA)
							wFlags |= nativeJoint::eWORK_KIN_A;
						if (!dynB)
							wFlags |= nativeJoint::eWORK_KIN_B;
						if (!dynA && !dynB)
							wFlags |= nativeJoint::eWORK_DISABLED;
						w.flags = wFlags;
						atomicExch(&p.state->anyGeneral, 1u);
						if (!(wFlags & nativeJoint::eWORK_DISABLED))
						{
							if (dynA)
							{
								atomicAdd(&p.bodyJointCount[bA], 1u);
								atomicCAS(&iter.bodiesCold[bA].pairLane, 0u, id + 1u);
							}
							if (dynB)
							{
								atomicAdd(&p.bodyJointCount[bB], 1u);
								atomicCAS(&iter.bodiesCold[bB].pairLane, 0u, id + 1u);
							}
						}
					}
				}
			}
			if (fault)
				atomicOr(&iter.counters->invalid, fault);
			continue;
		}

		const bool isArtiExt = (id >= p.rigidJointCount);
		const PxU32 uid = isArtiExt
			? pre.mArtiConstraintUniqueIndices[id - p.rigidJointCount]
			: (p.dense ? id : pre.mConstraintUniqueIndices[id]);
		if ((isArtiExt || !p.dense) && uid >= p.edges)
			fault = nativeJoint::edge;
		const PxU32 slot = fault ? 0u : ((isArtiExt || !p.dense) ? pre.mNpOutputIndices[uid] : id);
		const PxU32 nbD6 = isArtiExt ? pre.nbD6ArtiJoints : pre.nbD6RigidJoints;
		const PxU32 totalSlots = isArtiExt ? p.totalArtiJoints : p.totalRigidJoints;
		const bool isCpuPrepped = !fault && (slot >= nbD6);
		if (!fault && (slot >= totalSlots || (isCpuPrepped && !isArtiExt && p.dense)))
			fault = nativeJoint::data;

		if (!fault)
		{
			nativeJoint::Work& w = p.work[id];
			w.slot = slot;

			if (isCpuPrepped)
			{
				w.wb = pre.mContactConstantData[uid].mConstraintWriteBackIndex;
				if (w.wb >= p.writebacks)
				{
					fault = nativeJoint::writeback;
				}
				else
				{
					const PxgConstraintData& cd = isArtiExt ? pre.artiConstraintData[slot] : pre.constraintData[slot];
					const uint4 rowMeta = cd.mNumRows_Flags_StartIndex;
					w.locked = 0u;
					if (rowMeta.x == 0u)
					{
						w.flags = nativeJoint::eWORK_CPU_PREPPED | nativeJoint::eWORK_DISABLED |
							(isArtiExt ? nativeJoint::eWORK_ARTIC_EXTERNAL : 0u);
						w.linBreakForce = PX_MAX_F32;
						w.angBreakForce = PX_MAX_F32;
						w.invMassScale[0] = w.invMassScale[1] = w.invMassScale[2] = w.invMassScale[3] = 1.0f;
						w.solver[0] = 0u;
						w.solver[1] = 0u;
						atomicExch(&p.state->anyGeneral, 1u);
					}
					else
					{
						const float4 s = cd.mInvMassScale.lin0X_ang0Y_lin1Z_ang1W;
						if (!PxIsFinite(s.x) || !PxIsFinite(s.y) || !PxIsFinite(s.z) || !PxIsFinite(s.w) ||
							s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
						{
							fault = nativeJoint::scope;
						}
						else
						{
							const PxU32 cFlags = rowMeta.y;
							w.linBreakForce = cd.mRaWorld_linBreakForceW.w;
							w.angBreakForce = cd.mRbWorld_angBreakForceW.w;
							w.invMassScale[0] = s.x;
							w.invMassScale[1] = s.y;
							w.invMassScale[2] = s.z;
							w.invMassScale[3] = s.w;

							PxU32 wFlags = nativeJoint::eWORK_CPU_PREPPED | (isArtiExt ? nativeJoint::eWORK_ARTIC_EXTERNAL : 0u);
							if (cFlags & (PxU32(PxConstraintFlag::eDISABLE_CONSTRAINT) | PxU32(PxConstraintFlag::eBROKEN)))
								wFlags |= nativeJoint::eWORK_DISABLED;
							if (cFlags & PxU32(PxConstraintFlag::eENABLE_EXTENDED_LIMITS))
								wFlags |= nativeJoint::eWORK_EXTENDED_LIMITS;
							if (cFlags & PxU32(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES))
								wFlags |= nativeJoint::eWORK_DRIVE_LIMITS_ARE_FORCES;
							if (w.linBreakForce != PX_MAX_F32 || w.angBreakForce != PX_MAX_F32)
								wFlags |= nativeJoint::eWORK_HAS_BREAK;
							if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f)
								wFlags |= nativeJoint::eWORK_HAS_MASS_SCALE;

							const PartitionNodeData& nd = pre.mPartitionNodeData[uid];
							PxU32 bEnd[2] = { 0u, 0u };
							bool isDyn[2] = { false, false };
							for (PxU32 e = 0u; e < 2u && !fault; ++e)
								resolveAnyEndpoint(e ? nd.mNodeIndex1 : nd.mNodeIndex0, e, bEnd[e], isDyn[e], wFlags, fault);
							if (!fault && !(wFlags & (nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_STATIC_B)) && bEnd[0] == bEnd[1])
								fault = nativeJoint::endpoint;
							if (!fault && !isDyn[0] && !isDyn[1])
								wFlags |= nativeJoint::eWORK_DISABLED;

							if (!fault)
							{
								if (!isArtiExt && !(wFlags & nativeJoint::eWORK_DISABLED) && rowMeta.x == 3u)
								{
									const PxTransform stA = (wFlags & nativeJoint::eWORK_STATIC_A) ? PxTransform(PxIdentity) : iter.bodiesCold[bEnd[0]].startPose;
									const PxTransform stB = (wFlags & nativeJoint::eWORK_STATIC_B) ? PxTransform(PxIdentity) : iter.bodiesCold[bEnd[1]].startPose;
									PxVec3 dummyRA(0.0f);
									if (nativeJoint::detectCpuPreppedPointLock(cd, pre.constraintRows, stA, stB, wFlags, dummyRA))
										wFlags |= nativeJoint::eWORK_POINT_LOCK;
								}
								w.flags = wFlags;
								w.solver[0] = bEnd[0];
								w.solver[1] = bEnd[1];
								atomicExch(&p.state->anyGeneral, 1u);
								if (!(wFlags & nativeJoint::eWORK_DISABLED))
								{
									for (int e = 0; e < 2; ++e)
									{
										if (!isDyn[e])
											continue;
										const PxU32 b = bEnd[e];
										AvbdGpuBodyCold& bc = iter.bodiesCold[b];
										atomicAdd(&p.bodyJointCount[b], 1u);
										if (iter.bodyRowCounts[b] > 0u)
											atomicExch(&p.state->anyContact, 1u);
										atomicCAS(&bc.pairLane, 0u, id + 1u);
									}
								}
							}
						}
					}
				}
			}
			else
			{
			const PxgConstraintPrePrep& cp = isArtiExt ? pre.artiConstraintPrePrep[slot] : pre.rigidConstraintPrePrep[slot];
			w.wb = cp.writebackIndex;
			if ((isArtiExt || !p.dense) && w.wb != pre.mContactConstantData[uid].mConstraintWriteBackIndex)
				fault = nativeJoint::mismatch;
			else if (w.wb >= p.writebacks)
				fault = nativeJoint::writeback;
			else
			{
				const PxgD6JointData& j = isArtiExt ? pre.artiJointData[slot] : pre.rigidJointData[slot];
				const float4 s = j.invMassScale.lin0X_ang0Y_lin1Z_ang1W;
				if (!PxIsFinite(s.x) || !PxIsFinite(s.y) || !PxIsFinite(s.z) || !PxIsFinite(s.w) ||
					s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
				{
					fault = nativeJoint::scope;
				}
				else
				{
					w.locked = j.locked;
					w.linBreakForce = cp.mLinBreakForce;
					w.angBreakForce = cp.mAngBreakForce;
					w.invMassScale[0] = s.x;
					w.invMassScale[1] = s.y;
					w.invMassScale[2] = s.z;
					w.invMassScale[3] = s.w;

					PxU32 wFlags = isArtiExt ? nativeJoint::eWORK_ARTIC_EXTERNAL : 0u;
					if (cp.mFlags & (PxU32(PxConstraintFlag::eDISABLE_CONSTRAINT) | PxU32(PxConstraintFlag::eBROKEN)))
						wFlags |= nativeJoint::eWORK_DISABLED;
					if (cp.mFlags & PxU32(PxConstraintFlag::eENABLE_EXTENDED_LIMITS))
						wFlags |= nativeJoint::eWORK_EXTENDED_LIMITS;
					if (cp.mFlags & PxU32(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES))
						wFlags |= nativeJoint::eWORK_DRIVE_LIMITS_ARE_FORCES;
					const bool hasBreak = (cp.mLinBreakForce != PX_MAX_F32 || cp.mAngBreakForce != PX_MAX_F32);
					const bool hasMassScale = (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f);
					if (hasBreak)
						wFlags |= nativeJoint::eWORK_HAS_BREAK;
					if (hasMassScale)
						wFlags |= nativeJoint::eWORK_HAS_MASS_SCALE;

					PxU32 bEnd[2] = { 0u, 0u };
					bool isDyn[2] = { false, false };
					for (PxU32 e = 0u; e < 2u && !fault; ++e)
						resolveAnyEndpoint(e ? cp.mNodeIndexB : cp.mNodeIndexA, e, bEnd[e], isDyn[e], wFlags, fault);
					if (!fault && !(wFlags & (nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_STATIC_B)) && bEnd[0] == bEnd[1])
						fault = nativeJoint::endpoint;
					if (!fault && !isDyn[0] && !isDyn[1])
						wFlags |= nativeJoint::eWORK_DISABLED;

					if (!fault)
					{
						const bool disabled = (wFlags & nativeJoint::eWORK_DISABLED) != 0u;
						const bool hasStaticOrKin = (wFlags & (nativeJoint::eWORK_STATIC_A | nativeJoint::eWORK_STATIC_B |
							nativeJoint::eWORK_KIN_A | nativeJoint::eWORK_KIN_B)) != 0u;
						const bool modeABLock = (j.locked == 7u || j.locked == 63u);
						const bool needsGeneral = isArtiExt || disabled || hasStaticOrKin || !modeABLock ||
							j.limited != 0u || j.driving != 0u || hasMassScale || hasBreak;

						if (!needsGeneral && !p.dense &&
							pre.constraintData[slot].mNumRows_Flags_StartIndex.x != (j.locked == 7u ? 3u : 6u))
						{
							fault = nativeJoint::preparation;
						}
						else
						{
							if (!isArtiExt && j.locked == 7u && !j.limited && !j.driving && !disabled)
								wFlags |= nativeJoint::eWORK_POINT_LOCK;
							w.flags = wFlags;
							w.solver[0] = bEnd[0];
							w.solver[1] = bEnd[1];
							if (needsGeneral)
								atomicExch(&p.state->anyGeneral, 1u);
							if (!disabled && isArtiExt && iter.useFeatherstoneCoupling && j.locked == 7u &&
								!j.limited && !j.driving && !hasMassScale && bEnd[0] >= iter.numRigidBodies &&
								bEnd[1] >= iter.numRigidBodies && cp.mNodeIndexA.index() == cp.mNodeIndexB.index())
							{
								// Mode C owns bodyGroupId exclusively here. Link the rows once per tree
								// and leave them out of the independent proxy incidence counts.
								const PxU32 a = iter.artiLinkOwner[bEnd[0] - iter.numRigidBodies] >> 16;
								const PxU32 root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
								w.flags |= nativeJoint::eWORK_FS_LOOP;
								p.genRows[id].nextFsLoop = atomicExch(&p.bodyGroupId[root], id);
								atomicAdd(&iter.artiProxies[root - iter.numRigidBodies].loopCount, 1u);
								continue;
							}
							if (!disabled)
							{
								for (int e = 0; e < 2; ++e)
								{
									if (!isDyn[e])
										continue;
									const PxU32 b = bEnd[e];
									AvbdGpuBodyCold& bc = iter.bodiesCold[b];
									const PxU32 deg = atomicAdd(&p.bodyJointCount[b], 1u);
									if (!isArtiExt)
									{
										if (deg < nativeJoint::kMaxJointsPerGroup)
											p.bodyJointIds[b * nativeJoint::kMaxJointsPerGroup + deg] = id;
										else
											atomicExch(&p.state->anyGeneral, 1u);
										if (deg > 0u || bc.lockFlags != 0u)
											atomicExch(&p.state->anyShared, 1u);
									}
									if (iter.bodyRowCounts[b] > 0u)
										atomicExch(&p.state->anyContact, 1u);
									atomicCAS(&bc.pairLane, 0u, id + 1u);
								}
							}
						}
					}
				}
			}
			}
		}
		if (fault)
			atomicOr(&iter.counters->invalid, fault);
	}
	avbdGridSync();

	if (loadVolatile(&iter.counters->invalid) & ~1u)
	{
		nativeJoint::reportReject(p, iter, tid);
		return;
	}

	// Route directly to Mode C when any joint uses general D6 features or high-degree topology.
	if (loadVolatile(&p.state->anyGeneral) != 0u)
	{
		if (tid == 0u)
			p.state->mode = nativeJoint::eMODE_GENERAL_COLORED;
		return;
	}

	// Fast path: all joints are disjoint contactless 2-body pairs.
	const bool coupled = (loadVolatile(&p.state->anyContact) != 0u) || (loadVolatile(&p.state->anyShared) != 0u);
	if (!coupled)
	{
		if (tid == 0u)
			p.state->mode = nativeJoint::eMODE_DISJOINT_PAIRS;
		return;
	}

	// Coupled Mode B Phase 1: Build acyclic equality tree groups (<= 4 bodies, <= 3 joints, <= 18 rows).
	for (PxU32 b = tid; b < numSolverBodies; b += stride)
	{
		if (p.bodyJointCount[b] == 0u)
			continue;
		PxU32 qBodies[4] = { b, 0u, 0u, 0u };
		PxU32 qJoints[3] = { 0u, 0u, 0u };
		PxU32 qCount = 1u, qJCount = 0u, totalRows = 0u, minBody = b;
		bool badTree = false;
		for (PxU32 qi = 0u; qi < qCount && !badTree; ++qi)
		{
			const PxU32 u = qBodies[qi];
			const PxU32 deg = p.bodyJointCount[u];
			for (PxU32 t = 0u; t < deg; ++t)
			{
				const PxU32 jid = p.bodyJointIds[u * nativeJoint::kMaxJointsPerGroup + t];
				bool seenJ = false;
				for (PxU32 k = 0u; k < qJCount; ++k)
					if (qJoints[k] == jid) { seenJ = true; break; }
				if (seenJ)
					continue;
				if (qJCount >= nativeJoint::kMaxJointsPerGroup)
				{
					badTree = true;
					break;
				}
				const nativeJoint::Work& w = p.work[jid];
				const PxU32 other = (w.solver[0] == u) ? w.solver[1] : w.solver[0];
				bool seenB = false;
				for (PxU32 k = 0u; k < qCount; ++k)
					if (qBodies[k] == other) { seenB = true; break; }
				if (seenB || qCount >= nativeJoint::kMaxBodiesPerGroup)
				{
					badTree = true; // cycle or > 4 bodies in joint tree -> Mode C
					break;
				}
				qJoints[qJCount++] = jid;
				qBodies[qCount++] = other;
				if (other < minBody)
					minBody = other;
				totalRows += (w.locked == 7u) ? 3u : 6u;
			}
		}
		if (badTree)
		{
			atomicExch(&p.state->anyGeneral, 1u);
			continue;
		}
		if (b != minBody)
			continue; // canonical emitter is minBody
		if (qJCount + 1u != qCount || totalRows > Dy::jointLane::TreeMetric::MaxRows)
		{
			atomicExch(&p.state->anyGeneral, 1u);
			continue;
		}
		PxU32 lockedBodies = 0u;
		for (PxU32 k = 0u; k < qCount; ++k)
			if (iter.bodiesCold[qBodies[k]].lockFlags != 0u)
				++lockedBodies;
		if (lockedBodies > 1u)
		{
			atomicExch(&p.state->anyGeneral, 1u);
			continue;
		}
		const PxU32 gid = atomicAdd(&p.state->numGroups, 1u);
		if (gid >= p.maxGroups)
		{
			atomicExch(&p.state->anyGeneral, 1u);
			continue;
		}
		nativeJoint::CoupledGroup& g = p.groups[gid];
		g.numBodies = qCount;
		g.numJoints = qJCount;
		g.numEqRows = totalRows;
		g.numPorts = 0u;
		g.netKind = nativeJoint::eGROUP_FREE_TREE;
		g.netIndex = 0u;
		g.portIndex = 0u;
		g.starIndex = 0u;
		for (PxU32 k = 0u; k < qCount; ++k)
		{
			g.bodies[k] = qBodies[k];
			p.bodyGroupId[qBodies[k]] = gid;
			iter.bodiesCold[qBodies[k]].pairLane = 1u;
		}
		for (PxU32 k = 0u; k < qJCount; ++k)
			g.joints[k] = qJoints[k];
	}
	avbdGridSync();

	if (loadVolatile(&p.state->anyGeneral) != 0u)
	{
		for (PxU32 b = tid; b < numSolverBodies; b += stride)
			iter.bodiesCold[b].pairLane = (p.bodyJointCount[b] > 0u) ? 1u : 0u;
		if (tid == 0u)
			p.state->mode = nativeJoint::eMODE_GENERAL_COLORED;
		return;
	}

	const PxU32 numJointGroups = loadVolatile(&p.state->numGroups);
	if (tid == 0u)
		p.state->numJointGroups = numJointGroups;
	avbdGridSync();

	// Coupled Mode B Phase 2: Block-parallel contact network discovery and EdgePlanT compilation.
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	if (numRows > 0u)
	{
		__shared__ nativeJoint::SetupShared sh;
		while (true)
		{
			if (threadIdx.x == 0u)
				sh.claimedGid = atomicAdd(&p.state->nextGroupCursor, 1u);
			__syncthreads();
			const PxU32 gid = sh.claimedGid;
			if (gid >= numJointGroups)
				break;
			if (threadIdx.x == 0u)
				nativeJoint::discoverNetworkComponent(p, iter, gid, numJointGroups, sh);
			__syncthreads();
		}
	}
	avbdGridSync();

	if (loadVolatile(&p.state->anyGeneral) != 0u)
	{
		for (PxU32 r = tid; r < numRows; r += stride)
			iter.rowsPrimal[r].flags &= ~PxU32(eAVBD_GPU_ROW_COUPLED_JOINT);
		for (PxU32 b = tid; b < numSolverBodies; b += stride)
			iter.bodiesCold[b].pairLane = (p.bodyJointCount[b] > 0u) ? 1u : 0u;
		if (tid == 0u)
			p.state->mode = nativeJoint::eMODE_GENERAL_COLORED;
		return;
	}

	if (loadVolatile(&iter.counters->invalid) & ~1u)
	{
		nativeJoint::reportReject(p, iter, tid);
		return;
	}

	// Coupled Mode B Phase 3: Mark newly added 1-body free groups in bodyGroupId & pairLane.
	const PxU32 totalGroups = loadVolatile(&p.state->numGroups);
	for (PxU32 gid = numJointGroups + tid; gid < totalGroups; gid += stride)
	{
		const PxU32 fb = p.groups[gid].bodies[0];
		p.bodyGroupId[fb] = gid;
		iter.bodiesCold[fb].pairLane = 1u;
	}
	avbdGridSync();

	if (tid == 0u)
		p.state->mode = nativeJoint::eMODE_COUPLED_NETWORK;
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuActivePairs(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	const nativeJoint::Program jobs = *jobsPtr;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_DISJOINT_PAIRS)
		return;

	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxU32 numColors = loadVolatile(&iter.counters->numVertexColors);
	const PxU32 headColors = (gridDim.x == 1u) ? numColors : PxMin(numColors, loadVolatile(&iter.counters->primalHeadColors));
	const PxU32 overflowCount = loadVolatile(&iter.counters->overflowCount);
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 primalTid = threadIdx.x * gridDim.x + blockIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	for (PxU32 it = 0u; it < AVBD_GPU_ITERATIONS; ++it)
	{
		// Disjoint pairs own both endpoints and their dual update in this sweep.
		for (PxU32 k = tid; k < jobs.count; k += stride)
		{
			const bool ok = (jobs.work[k].locked == 7u)
				? nativeJoint::sweepDisjointPair<3>(jobs, iter, k, it, dt, invDt)
				: nativeJoint::sweepDisjointPair<6>(jobs, iter, k, it, dt, invDt);
			if (!ok)
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}

		// Remote rigid contacts (disjoint from all pair endpoints).
		for (PxU32 c = 0u; c < headColors; ++c)
		{
			const PxU32 cBegin = iter.colorOffsets[c];
			const PxU32 cEnd = iter.colorOffsets[c + 1u];
			for (PxU32 k = cBegin + primalTid; k < cEnd; k += stride)
			{
				const PxU32 b = iter.colorBodies[k];
				if (!iter.bodiesCold[b].pairLane)
					avbdSolvePrimalBodyNoInline(b, poses, iter);
			}
			avbdGridSync();
		}
		if (headColors < numColors)
		{
			if (blockIdx.x == 0u)
			{
				for (PxU32 c = headColors; c < numColors; ++c)
				{
					const PxU32 cBegin = iter.colorOffsets[c];
					const PxU32 cEnd = iter.colorOffsets[c + 1u];
					for (PxU32 k = cBegin + threadIdx.x; k < cEnd; k += blockDim.x)
					{
						const PxU32 b = iter.colorBodies[k];
						if (!iter.bodiesCold[b].pairLane)
							avbdSolvePrimalBodyNoInline(b, poses, iter);
					}
					__syncthreads();
				}
			}
			avbdGridSync();
		}
		if (overflowCount > 0u)
		{
			if (tid == 0u)
			{
				for (PxU32 k = 0u; k < overflowCount; ++k)
				{
					const PxU32 b = iter.overflowBodies[k];
					if (!iter.bodiesCold[b].pairLane)
						avbdSolvePrimalBodyNoInline(b, poses, iter);
				}
			}
			avbdGridSync();
		}
		for (PxU32 r = tid; r < numRows; r += stride)
			avbdUpdateDualRowNoInline(r, poses, iter, dt);

		avbdGridSync();
		if (loadVolatile(&iter.counters->invalid) != 0u)
		{
			nativeJoint::reportReject(jobs, iter, tid);
			return;
		}
		avbdGridSync();
	}

	for (PxU32 k = tid; k < jobs.count; k += stride)
		nativeJoint::commitDisjointPair(jobs, *solverCoreDesc, iter, k, dt);
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuCoupledJointCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	const nativeJoint::Program jobs = *jobsPtr;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_COUPLED_NETWORK)
		return;

	__shared__ __align__(16) PxU8 shRaw[sizeof(nativeJoint::CoupledShared)];
	nativeJoint::CoupledShared& sh = *reinterpret_cast<nativeJoint::CoupledShared*>(shRaw);
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxU32 numColors = loadVolatile(&iter.counters->numVertexColors);
	const PxU32 headColors = (gridDim.x == 1u) ? numColors : PxMin(numColors, loadVolatile(&iter.counters->primalHeadColors));
	const PxU32 overflowCount = loadVolatile(&iter.counters->overflowCount);
	const PxU32 numGroups = loadVolatile(&jobs.state->numGroups);
	const PxU32 numNets32 = loadVolatile(&jobs.state->numNets32);
	const PxU32 numNets128 = loadVolatile(&jobs.state->numNets128);
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 primalTid = threadIdx.x * gridDim.x + blockIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 warp = threadIdx.x >> 5;
	const PxU32 lane = threadIdx.x & 31u;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	for (PxU32 it = 0u; it < AVBD_GPU_ITERATIONS; ++it)
	{
		// 1) Primal: uncoupled rigid bodies + coupled joint/contact equality groups.
		for (PxU32 c = 0u; c < headColors; ++c)
		{
			const PxU32 cBegin = iter.colorOffsets[c];
			const PxU32 cEnd = iter.colorOffsets[c + 1u];
			for (PxU32 k = cBegin + primalTid; k < cEnd; k += stride)
			{
				const PxU32 b = iter.colorBodies[k];
				if (!iter.bodiesCold[b].pairLane)
					avbdSolvePrimalBodyNoInline(b, poses, iter);
			}
			avbdGridSync();
		}
		if (headColors < numColors)
		{
			if (blockIdx.x == 0u)
			{
				for (PxU32 c = headColors; c < numColors; ++c)
				{
					const PxU32 cBegin = iter.colorOffsets[c];
					const PxU32 cEnd = iter.colorOffsets[c + 1u];
					for (PxU32 k = cBegin + threadIdx.x; k < cEnd; k += blockDim.x)
					{
						const PxU32 b = iter.colorBodies[k];
						if (!iter.bodiesCold[b].pairLane)
							avbdSolvePrimalBodyNoInline(b, poses, iter);
					}
					__syncthreads();
				}
			}
			avbdGridSync();
		}
		if (overflowCount > 0u)
		{
			if (tid == 0u)
			{
				for (PxU32 k = 0u; k < overflowCount; ++k)
				{
					const PxU32 b = iter.overflowBodies[k];
					if (!iter.bodiesCold[b].pairLane)
						avbdSolvePrimalBodyNoInline(b, poses, iter);
				}
			}
			avbdGridSync();
		}

		if (warp == 0u)
		{
			for (PxU32 gid = blockIdx.x; gid < numGroups; gid += gridDim.x)
			{
				if (!nativeJoint::coupledPrimalGroup(jobs, iter, gid, it, invH2, sh.grp, lane))
				{
					if (lane == 0u)
						atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
				}
			}
		}
		avbdGridSync();

		if (loadVolatile(&iter.counters->invalid) != 0u)
		{
			nativeJoint::reportReject(jobs, iter, tid);
			return;
		}
		avbdGridSync();

		// 2) Dual Stage A: uncoupled NP rows + PortResponse assembly + free trees + static streaming pairs.
		for (PxU32 r = tid; r < numRows; r += stride)
		{
			if (!(iter.rowsPrimal[r].flags & eAVBD_GPU_ROW_COUPLED_JOINT))
				avbdUpdateDualRowNoInline(r, poses, iter, dt);
		}
		if (warp == 0u)
		{
			for (PxU32 gid = blockIdx.x; gid < numGroups; gid += gridDim.x)
			{
				bool ok = true;
				if (jobs.groups[gid].netKind == nativeJoint::eGROUP_STATIC_STREAM)
				{
					if (lane == 0u)
						ok = nativeJoint::coupledStaticStreamDual(jobs, iter, gid, dt, invH2);
					__syncwarp();
					ok = __all_sync(0xFFFFFFFFu, ok);
				}
				else
				{
					ok = nativeJoint::coupledAssemblePortOrFreeDual(jobs, iter, gid, invH2, sh.grp, lane);
				}
				if (!ok && lane == 0u)
					atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
			}
		}
		avbdGridSync();

		if (loadVolatile(&iter.counters->invalid) != 0u)
		{
			nativeJoint::reportReject(jobs, iter, tid);
			return;
		}
		avbdGridSync();

		// 3) Dual Stage B: span67 EdgeFactorT reduction (32-edge single-warp & 128-edge 4-warp tiles).
		if (numNets32 > 0u && warp < 2u)
		{
			for (PxU32 ni = blockIdx.x * 2u + warp; ni < numNets32; ni += gridDim.x * 2u)
			{
				auto& tile = sh.red32[warp];
				if (!nativeJoint::coupledReduceNet32(jobs.nets32[ni], jobs.ports,
					tile.sym, tile.fac, tile.act, tile.val, lane))
				{
					if (lane == 0u)
						atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
				}
			}
		}
		avbdGridSync();

		if (numNets128 > 0u)
		{
			for (PxU32 ni = blockIdx.x; ni < numNets128; ni += gridDim.x)
			{
				if (!nativeJoint::coupledReduceNet128(jobs.nets128[ni], jobs.ports,
					sh.red128.sym, sh.red128.fac, sh.red128.act, sh.red128.val, sh.red128.part, threadIdx.x))
				{
					if (threadIdx.x == 0u)
						atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
				}
			}
		}
		avbdGridSync();

		if (loadVolatile(&iter.counters->invalid) != 0u)
		{
			nativeJoint::reportReject(jobs, iter, tid);
			return;
		}
		avbdGridSync();

		// 4) Dual Stage C: Recover exact joint reactions and publish coupled contact duals.
		if ((numNets32 > 0u || numNets128 > 0u) && warp == 0u)
		{
			for (PxU32 gid = blockIdx.x; gid < numGroups; gid += gridDim.x)
			{
				if (!nativeJoint::coupledPublishPort(jobs, iter, gid, dt, lane))
				{
					if (lane == 0u)
						atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
				}
			}
		}
		avbdGridSync();

		if (loadVolatile(&iter.counters->invalid) != 0u)
		{
			nativeJoint::reportReject(jobs, iter, tid);
			return;
		}
		avbdGridSync();
	}

	// Commit BDF velocities for all coupled bodies and writebacks/history for all joints.
	for (PxU32 gid = tid; gid < numGroups; gid += stride)
	{
		const nativeJoint::CoupledGroup& g = jobs.groups[gid];
		for (PxU32 k = 0u; k < g.numBodies; ++k)
			nativeJoint::commitCoupledBodyVelocity(iter, g.bodies[k], invDt);
	}
	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		nativeJoint::commitCoupledJointWriteback(jobs, *solverCoreDesc, iter, jid, dt);
}

__device__ __forceinline__ PxU32 avbdGenColorKey(PxU32 b, const PxU32* PX_RESTRICT cOff, const PxU32* PX_RESTRICT jOff)
{
	const PxU32 deg = (cOff[b + 1u] - cOff[b]) + (jOff[b + 1u] - jOff[b]);
	const PxU32 h = avbdColorPrio(b);
	return (PxMin(deg, 255u) << 24) | (h & 0x00FFFFFFu);
}

extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuGeneralJointCoopLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	const nativeJoint::Program jobs = *jobsPtr;
	if (loadVolatile(&jobs.state->mode) != nativeJoint::eMODE_GENERAL_COLORED)
		return;

	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 numSolverBodies = iter.totalBodies;
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal invH2 = invDt * invDt;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 nbBlocks = gridDim.x;
	AvbdGpuLivePose* PX_RESTRICT poses = iter.livePoses;

	// Stage 1: Reset color counters and perform 3-pass block-parallel prefix scan for per-body joint CSR and active body list.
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

	// Stage 2: Parallel CSR scatter of joint IDs onto dynamic endpoints.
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

	// Stage 2b: Race-free ping-pong propagation of pairLane across contact-connected components touching any joint body.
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

	// Stage 3: Speculative LDF parallel vertex coloring over the combined joint + contact graph.
	const PxU32 numActive = loadVolatile(&jobs.state->numGenActiveBodies);
	if (numActive > 0u)
	{
		// Round 0: greedy local-maximum independent set -> color 0.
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

	// Stage 4: Classify point-lock homogeneity first so spherical loop joints in mixed mechanisms use hard AL,
	// then initialize all Mode C general D6 joint rows and classify step budget.
	const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
	if (tid == 0u)
	{
		jobs.state->genAllPointLock = hasArti ? 0u : 1u;
		jobs.state->genHasHardJoint = 0u;
		jobs.state->genHasContact = (numRows > 0u) ? 1u : 0u;
	}
	avbdGridSync();

	if (!hasArti)
	{
		for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		{
			const nativeJoint::Work& w = jobs.work[jid];
			if (!(w.flags & nativeJoint::eWORK_DISABLED) && !(w.flags & nativeJoint::eWORK_POINT_LOCK))
				atomicExch(&jobs.state->genAllPointLock, 0u);
		}
		avbdGridSync();
	}

	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
	{
		if (!nativeJoint::refreshGeneralJoint(jobs, iter, jid, true, dt, invDt))
		{
			atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
			continue;
		}
		const nativeJoint::Work& w = jobs.work[jid];
		if (!(w.flags & nativeJoint::eWORK_DISABLED))
		{
			const nativeJoint::GeneralJointRows& jr = jobs.genRows[jid];
			for (PxU32 r = 0u; r < jr.numRows; ++r)
			{
				if ((jr.rowFlags[r] & nativeJoint::eGEN_ROW_ACTIVE) && !(jr.rowFlags[r] & nativeJoint::eGEN_ROW_DRIVE))
				{
					atomicExch(&jobs.state->genHasHardJoint, 1u);
					break;
				}
			}
		}
	}
	avbdGridSync();

	if (loadVolatile(&iter.counters->invalid) != 0u)
	{
		nativeJoint::reportReject(jobs, iter, tid);
		return;
	}

	const bool allPointLock = !hasArti && (loadVolatile(&jobs.state->genAllPointLock) != 0u);
	const bool hasHardJoint = (loadVolatile(&jobs.state->genHasHardJoint) != 0u);
	const bool hasContact = (loadVolatile(&jobs.state->genHasContact) != 0u);
	const bool useCheby = allPointLock && !hasContact;
	const PxU32 reqIters = PxClamp(iter.maxPositionIterations * 4u, 32u, 128u);
	const PxU32 maxIters = allPointLock ? (hasContact ? 24u : 16u) : (hasArti ? 128u : (!hasHardJoint && !hasContact ? 8u : reqIters));
	const PxU32 numColors = loadVolatile(&jobs.state->numGenColors);
	const PxU32 overflowCount = loadVolatile(&jobs.state->genOverflowCount);

	if (useCheby)
	{
		for (PxU32 k = tid; k < numActive; k += stride)
		{
			const PxU32 b = jobs.genActiveBodies[k];
			const AvbdGpuLivePose lp = poses[b];
			jobs.genChebyPrevP[b] = lp.p;
			jobs.genChebyPrevPrevP[b] = lp.p;
			jobs.genChebyPrevQ[b] = lp.q;
			jobs.genChebyPrevPrevQ[b] = lp.q;
		}
		avbdGridSync();
	}

	// Stage 5: Unified colored primal-dual AVBD sweeps over joints + contacts.
	PxReal chebyOmega = 1.0f;
	for (PxU32 it = 0u; it < maxIters; ++it)
	{
		if (useCheby)
		{
			for (PxU32 k = tid; k < numActive; k += stride)
			{
				const PxU32 b = jobs.genActiveBodies[k];
				jobs.genChebyPrevPrevP[b] = jobs.genChebyPrevP[b];
				jobs.genChebyPrevPrevQ[b] = jobs.genChebyPrevQ[b];
				const AvbdGpuLivePose lp = poses[b];
				jobs.genChebyPrevP[b] = lp.p;
				jobs.genChebyPrevQ[b] = lp.q;
			}
			avbdGridSync();
		}

		// Colored primal Gauss-Seidel pass.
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

		// Refresh joint Jacobians and geometric errors at the updated live poses.
		for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		{
			if (!nativeJoint::refreshGeneralJoint(jobs, iter, jid, false, dt, invDt))
				atomicOr(&iter.counters->invalid, PxU32(nativeJoint::numerical));
		}
		avbdGridSync();

		// Update contact and joint dual multipliers.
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

		if (useCheby && it >= 2u && (it + 1u) < maxIters)
		{
			const PxReal rhoSq = nativeJoint::AVBD_GEN_CHEBYSHEV_RHO * nativeJoint::AVBD_GEN_CHEBYSHEV_RHO;
			chebyOmega = (it == 2u) ? (2.0f / (2.0f - rhoSq)) : (1.0f / (1.0f - rhoSq * chebyOmega * 0.25f));
			chebyOmega = PxClamp(chebyOmega, 1.0f, 2.0f);
			for (PxU32 k = tid; k < numActive; k += stride)
			{
				const PxU32 b = jobs.genActiveBodies[k];
				if (iter.bodiesCold[b].lockFlags != 0u)
					continue;
				const PxVec3 pPrevPrev = jobs.genChebyPrevPrevP[b];
				const PxVec3 pNext = pPrevPrev + (poses[b].p - pPrevPrev) * chebyOmega;
				PxQuat qPrevPrev = jobs.genChebyPrevPrevQ[b];
				PxQuat qCurr = poses[b].q;
				if (qPrevPrev.dot(qCurr) < 0.0f)
					qCurr = -qCurr;
				PxQuat qNext = qPrevPrev + (qCurr - qPrevPrev) * chebyOmega;
				const PxReal qMag = qNext.magnitude();
				if (pNext.isFinite() && qMag > 1.0e-8f && PxIsFinite(qMag))
				{
					poses[b].p = pNext;
					poses[b].q = qNext * (1.0f / qMag);
				}
			}
			avbdGridSync();
		}
	}

	// Stage 6: Commit BDF pose-delta velocities for all joint-coupled bodies and publish joint writebacks/history.
	for (PxU32 b = tid; b < numSolverBodies; b += stride)
	{
		if (poses[b].isDynamic && iter.bodiesCold[b].pairLane != 0u)
			nativeJoint::commitCoupledBodyVelocity(iter, b, invDt);
	}
	for (PxU32 jid = tid; jid < jobs.count; jid += stride)
		nativeJoint::commitGeneralJointWriteback(jobs, *solverCoreDesc, iter, jid, dt);
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuVelocityPrepareLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc)
{
	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid & ~1u)
	{
		for (PxU32 e = blockIdx.x * blockDim.x + threadIdx.x; e < iter.maxEdgeWarm; e += gridDim.x * blockDim.x)
		{
			const PxU32 count = PxMin(iter.edgeWarmCountPrev[e], AVBD_GPU_MAX_WARM_PER_EDGE);
			iter.edgeWarmCountCurr[e] = count;
			for (PxU32 k = 0u; k < count; ++k)
			{
				const size_t r = size_t(e) * AVBD_GPU_MAX_WARM_PER_EDGE + k;
				iter.edgeWarmCurr[r] = iter.edgeWarmPrev[r];
			}
		}
		return;
	}
	PX_UNUSED(solverCoreDesc);
	const PxU32 numSolverBodies = iter.totalBodies;
	const PxU32 numRows = iter.counters->numRows;
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	// Stage 1: Velocity Start (initialize velocities & zero per-body epochs).
	for (PxU32 b = tid; b < numSolverBodies; b += stride)
	{
		iter.velBodyEpoch[b] = 0u;
		if (b == 0u)
		{
			iter.velocities[0] = { PxVec3(0.0f), PxVec3(0.0f) };
			continue;
		}
		const AvbdGpuLivePose lp = iter.livePoses[b];
		const AvbdGpuBodyCold& body = iter.bodiesCold[b];
		if (!lp.isDynamic)
		{
			iter.velocities[b] = { body.velocity, body.angularVelocity };
			continue;
		}
		const bool hasContact = (iter.bodyRowCounts[b] != 0u);
		PxVec3 v = body.pairLane ? iter.velocities[b].linear : hasContact ? body.velocity : ((lp.p - body.startPose.p) * invDt);
		PxVec3 w = body.pairLane ? iter.velocities[b].angular : hasContact ? body.angularVelocity : (avbdQuatDeltaApply(body.startPose.q, lp.q) * invDt);

		v *= body.limits.linearDecay;
		const PxReal linSq = v.magnitudeSquared();
		if (linSq > body.limits.linearLimitSq && linSq > 1.0e-12f)
			v *= PxSqrt(body.limits.linearLimitSq / linSq);

		w *= body.limits.angularDecay;
		const PxReal angSq = w.magnitudeSquared();
		if (angSq > body.limits.angularLimitSq && angSq > 1.0e-12f)
			w *= PxSqrt(body.limits.angularLimitSq / angSq);

		iter.velocities[b] = { maskLockedLinear(v, body.lockFlags), maskLockedAngular(w, body.lockFlags) };
	}

	// Stage 2: Velocity Prepare + Next-frame Warm Entry Recording.
	for (PxU32 i = tid; i < numRows; i += stride)
	{
		const AvbdGpuRowPrimal rowP = iter.rowsPrimal[i];
		const AvbdGpuRowCold rowC = iter.rowsCold[i];
		const AvbdGpuDual dual = iter.duals[i];
		const PxVec3 t1 = rowP.n.cross(rowP.t0);
		const PxU32 b0 = rowP.bodyA;
		const PxU32 b1 = rowP.bodyB;
		const PxVec3 rA = (rowP.flags & eAVBD_GPU_ROW_SAME_ARMS) ? rowP.normalArmA : rowP.tangentArmA;
		const PxVec3 rB = (rowP.flags & eAVBD_GPU_ROW_SAME_ARMS) ? rowP.normalArmB : rowP.tangentArmB;

		if (rowC.edgeIndex < iter.maxEdgeWarm)
		{
			const PxU32 slot = atomicAdd(&iter.edgeWarmCountCurr[rowC.edgeIndex], 1u);
			if (slot < AVBD_GPU_MAX_WARM_PER_EDGE)
			{
				AvbdGpuWarmEntry entry;
				entry.n = rowP.n;
				entry.t0 = rowP.t0;
				entry.t1 = t1;
				entry.detectionRA = rowC.detectionArms[0];
				entry.detectionRB = rowC.detectionArms[1];
				entry.rA = rA;
				entry.rB = rB;
				entry.dualForce = dual.force;
				entry.dualPenalty = dual.penalty;
				entry.nodeA = rowC.nodeIndexA;
				entry.nodeB = rowC.nodeIndexB;
				entry.stick = dual.stick;
				entry.pad = 0u;
				iter.edgeWarmCurr[size_t(rowC.edgeIndex) * AVBD_GPU_MAX_WARM_PER_EDGE + slot] = entry;
			}
		}

		if (rowP.flags & eAVBD_GPU_ROW_COUPLED_JOINT)
		{
			AvbdGpuVelNormalCoreRO roCore = {};
			roCore.origRowIdx = i;
			roCore.flags = 0u;
			iter.velNormalCoreRO[i] = roCore;
			AvbdGpuVelStateRW st = {};
			st.normalImpulse = PxMax(0.0f, -dual.force.x * dt);
			st.tangentImpulse0 = -dual.force.y * dt;
			st.tangentImpulse1 = -dual.force.z * dt;
			st.flags = 0u;
			iter.velStateRW[i] = st;
			continue;
		}

		PxVec3 fresh[2] = { rowP.normalArmA, rowP.normalArmB };
		PxReal incoming = 0.0f;
		for (PxU32 s = 0; s < 2u; ++s)
		{
			const PxU32 b = s ? b1 : b0;
			if (b == PX_MAX_U32)
				continue;
			const AvbdGpuBodyCold& body = iter.bodiesCold[b];
			const AvbdGpuLivePose lp = iter.livePoses[b];
			const PxVec3& nArm = s ? rowP.normalArmB : rowP.normalArmA;
			const PxVec3 arm = body.startPose.q.rotate(nArm);
			const PxReal speed = rowP.n.dot(body.velocity + body.angularVelocity.cross(arm));
			incoming += s ? -speed : speed;
			fresh[s] = lp.p + lp.q.rotate(nArm);
		}

		const PxReal gap = rowP.n.dot(fresh[0] - fresh[1]) + rowC.offset;
		PxVec3 velN = rowP.n;
		PxVec3 velT0 = rowP.t0;
		PxVec3 velT1 = t1;
		if (rowC.sphereMask == 3u)
		{
			PxVec3 n = fresh[0] - fresh[1];
			if (n.normalize() > 0.0f)
			{
				const PxVec3 u = velN;
				const PxVec3 c = u.cross(n);
				const PxReal dot = u.dot(n);
				const PxQuat q = (dot > -1.0f ? PxQuat(c.x, c.y, c.z, 1.0f + dot) :
					PxAbs(u.x) < 0.1f ? PxQuat(0.0f, u.z, -u.y, 0.0f) : PxQuat(u.y, -u.x, 0.0f, 0.0f)).getNormalized();
				velN = n;
				velT0 = q.rotate(velT0);
				velT1 = q.rotate(velT1);
			}
		}
		if (rowC.sphereMask & 1u)
			fresh[0] += velN * rowC.sphereRadius[0];
		if (rowC.sphereMask & 2u)
			fresh[1] += velN * rowC.sphereRadius[1];
		const PxVec3 common = (rowC.sphereMask == 1u) ? fresh[0] : (rowC.sphereMask == 2u) ? fresh[1] : ((fresh[0] + fresh[1]) * 0.5f);

		const PxReal detectionRate = (dt > 0.0f) ? (rowC.normalC0 * invDt) : PX_MAX_F32;
		const bool impact = (incoming < iter.bounceThreshold) && (-incoming > detectionRate);
		const bool active = impact || (dual.force.x < 0.0f) || (gap <= 0.0f);
		const bool finiteBudget = (rowP.minForce > -1.0e15f);
		const PxReal maxNormalImp = finiteBudget ? PxMax(0.0f, -rowP.minForce * dt) : PX_MAX_F32;
		const PxReal normalTarget = impact ? (-rowC.restitution * incoming) : 0.0f;

		PxReal nImp = 0.0f;
		PxReal tImp0 = 0.0f;
		PxReal tImp1 = 0.0f;
		if (!rowC.fresh && !finiteBudget)
		{
			nImp = PxMax(0.0f, -dual.force.x * dt);
			tImp0 = -dual.force.y * dt;
			tImp1 = -dual.force.z * dt;
		}
		if (rowP.friction > 0.0f)
			avbdProjectCoulomb(nImp, rowP.friction, tImp0, tImp1);
		else
		{
			tImp0 = 0.0f;
			tImp1 = 0.0f;
		}

		AvbdGpuVelNormalCoreRO roCore = {};
		roCore.n = velN;
		roCore.normalTarget = normalTarget;
		roCore.maxNormalImpulse = maxNormalImp;
		roCore.bodyA = b0;
		roCore.bodyB = b1;
		roCore.origRowIdx = i;

		AvbdGpuVelNormalAngRO roAng = {};

		AvbdGpuVelTangentRO roT = {};
		roT.t0 = velT0;
		roT.friction = rowP.friction;

		PxVec3 diag(0.0f);
		PxReal cross = 0.0f;
		PxU32 vFlags = 0u;
		PxVec3 normalResp(0.0f);
		bool isoOk = true;
		PxReal isoArm[2] = { 0.0f, 0.0f };
		PxReal isoArmInvI[2] = { 0.0f, 0.0f };

		for (PxU32 s = 0; s < 2u; ++s)
		{
			const PxU32 b = s ? b1 : b0;
			if (b == PX_MAX_U32)
				continue;
			const AvbdGpuLivePose lp = iter.livePoses[b];
			const PxVec3 arm = common - lp.p;
			if (s == 0u)
				roAng.armA = arm;
			else
				roAng.armB = arm;

			if (!lp.isDynamic)
			{
				if (b != 0u && !iter.bodiesCold[b].angularVelocity.isZero())
					isoOk = false;
				continue;
			}

			const AvbdGpuBodyCold& body = iter.bodiesCold[b];
			const PxU32 lf = body.lockFlags;
			if (isoOk)
			{
				const PxReal ix = body.invInertia.x;
				const PxReal armCrossSq = arm.cross(velN).magnitudeSquared();
				if (lf != 0u ||
					PxAbs(ix - body.invInertia.y) > 1.0e-6f * ix ||
					PxAbs(ix - body.invInertia.z) > 1.0e-6f * ix ||
					armCrossSq > 1.0e-10f * PxMax(1.0f, arm.magnitudeSquared()))
				{
					isoOk = false;
				}
				else
				{
					const PxReal armS = arm.dot(velN);
					isoArm[s] = armS;
					isoArmInvI[s] = armS * ix;
				}
			}
			const PxVec3 im3(
				(lf & PxRigidDynamicLockFlag::eLOCK_LINEAR_X) ? 0.0f : body.invMass,
				(lf & PxRigidDynamicLockFlag::eLOCK_LINEAR_Y) ? 0.0f : body.invMass,
				(lf & PxRigidDynamicLockFlag::eLOCK_LINEAR_Z) ? 0.0f : body.invMass);

			if (s == 0u)
			{
				vFlags |= eAVBD_VEL_DYN_A | ((lf & 7u) << eAVBD_VEL_LOCK_LIN_A_SHIFT);
				roCore.invMassA = body.invMass;
			}
			else
			{
				vFlags |= eAVBD_VEL_DYN_B | ((lf & 7u) << eAVBD_VEL_LOCK_LIN_B_SHIFT);
				roCore.invMassB = body.invMass;
			}

			const PxVec3 dir[3] = { velN, velT0, velT1 };
			PxVec3 spinFree[3];
			for (PxU32 k = 0; k < 3u; ++k)
			{
				const PxVec3& d = dir[k];
				const PxVec3 jAng = maskLockedAngular(arm.cross(d), lf);
				const PxVec3 local = body.startPose.q.rotateInv(jAng);
				const PxVec3 weighted = local.multiply(body.invInertia);
				spinFree[k] = maskLockedAngular(body.startPose.q.rotate(weighted), lf);

				const PxVec3 linResp(d.x * im3.x, d.y * im3.y, d.z * im3.z);
				diag[k] += d.dot(linResp) + jAng.dot(spinFree[k]);
				if (k == 0u)
					normalResp += linResp + spinFree[0].cross(arm);
			}
			if (s == 0u)
			{
				roAng.spin0A = spinFree[0];
				roT.spin1A = spinFree[1];
				roT.spin2A = spinFree[2];
			}
			else
			{
				roAng.spin0B = spinFree[0];
				roT.spin1B = spinFree[1];
				roT.spin2B = spinFree[2];
			}

			const PxVec3 jAng2 = maskLockedAngular(arm.cross(velT1), lf);
			const PxVec3 linResp1(velT0.x * im3.x, velT0.y * im3.y, velT0.z * im3.z);
			cross += velT1.dot(linResp1) + jAng2.dot(spinFree[1]);
		}

		roT.normalResponse = normalResp;
		if (active && diag.x > 0.0f)
		{
			roCore.normalEffectiveMass = 1.0f / diag.x;
			vFlags |= eAVBD_VEL_SOLVE_NORMAL;
			if ((rowP.flags & eAVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u &&
				(b0 == PX_MAX_U32 || b0 == 0u || (rowC.sphereMask & 1u) != 0u) &&
				(b1 == PX_MAX_U32 || b1 == 0u || (rowC.sphereMask & 2u) != 0u))
			{
				vFlags |= eAVBD_VEL_ZERO_SPIN;
				roAng.spin0A = PxVec3(0.0f);
				roAng.spin0B = PxVec3(0.0f);
			}
			if (rowP.friction > 0.0f)
			{
				AvbdMaterialRow tmp = {};
				avbdSetTangentMetric(tmp, diag.y, diag.z, cross);
				if (tmp.solveTangent)
				{
					vFlags |= eAVBD_VEL_SOLVE_TANGENT;
					roT.tangentStep = tmp.tangentStep;
					roT.tangentInverse = tmp.tangentInverse;
					roT.invTangentStepSq = 1.0f / (tmp.tangentStep * tmp.tangentStep);
				}
			}
			if (isoOk && ((vFlags & eAVBD_VEL_ZERO_SPIN) != 0u))
			{
				if ((vFlags & eAVBD_VEL_SOLVE_TANGENT) != 0u)
				{
					const PxReal maxD = PxMax(diag.y, diag.z);
					if (PxAbs(cross) > 1.0e-6f * maxD || PxAbs(diag.y - diag.z) > 1.0e-6f * maxD)
						isoOk = false;
				}
				if (isoOk)
					vFlags |= eAVBD_VEL_ISO_SPHERE;
			}
		}
		roCore.flags = vFlags;

		AvbdGpuVelStateRW st = { 0.0f, 0.0f, 0.0f, vFlags };
		if ((vFlags & eAVBD_VEL_SOLVE_NORMAL) != 0u)
		{
			st.normalImpulse = nImp;
			st.tangentImpulse0 = tImp0;
			st.tangentImpulse1 = tImp1;
			if (rowC.partitionId >= iter.nbTruePartitions)
			{
				const PxU32 dynBody = (vFlags & eAVBD_VEL_DYN_A) ? b0 : b1;
				iter.velBodyHasStatic[dynBody] = 1u;
			}
		}

		iter.velNormalCoreRO[i] = roCore;
		if ((vFlags & eAVBD_VEL_ISO_SPHERE) != 0u)
		{
			AvbdGpuVelIsoTangentRO roIso = {};
			roIso.t0 = velT0;
			roIso.friction = rowP.friction;
			roIso.tangentStep = roT.tangentStep;
			roIso.invTangentStep = (roT.tangentStep > 0.0f) ? (1.0f / roT.tangentStep) : 0.0f;
			roIso.armA = isoArm[0];
			roIso.armB = isoArm[1];
			roIso.armInvIA = isoArmInvI[0];
			roIso.armInvIB = isoArmInvI[1];
			roIso.normalRespT0 = normalResp.dot(velT0);
			roIso.normalRespT1 = normalResp.dot(velT1);
			*reinterpret_cast<AvbdGpuVelIsoTangentRO*>(&iter.velNormalAngRO[i]) = roIso;
		}
		else
		{
			iter.velNormalAngRO[i] = roAng;
			iter.velTangentRO[i] = roT;
		}
		iter.velStateRW[i] = st;
	}
}

extern "C" __global__ __launch_bounds__(512, 2) void avbdGpuVelocitySolveCoopLaunch(
	const PxgConstraintPrepareDesc* PX_RESTRICT prepareDesc,
	PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxU32 useSharedVel)
{
	if (sharedDesc->iterativeData.counters->invalid & ~1u)
		return;
	extern __shared__ PxU8 shVelRaw[];
	AvbdVelocityPair* shVel = reinterpret_cast<AvbdVelocityPair*>(shVelRaw);

	IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const PxU32 numSolverBodies = iter.totalBodies;
	const PxU32 numRows = loadVolatile(&iter.counters->numRows);
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;
	const PxU32 nbParts = iter.nbTruePartitions;
	const PxU32 dynPatches = PxMin(iter.maxPatchMeta, prepareDesc->numContactBatches * 32u);

	if (numRows == 0u)
		return;

	// Prologue 1: Compact static-endpoint active bodies and count active patches/rows per dynamic partition.
	for (PxU32 b = tid; b < numSolverBodies; b += stride)
	{
		if (iter.velBodyHasStatic[b] != 0u)
		{
			const PxU32 dst = atomicAdd(&iter.counters->velStaticBodyCount, 1u);
			iter.velStaticBodies[dst] = b;
		}
	}
	if (nbParts > 0u)
	{
		for (PxU32 slot = tid; slot < dynPatches; slot += stride)
		{
			const AvbdGpuPatchMeta pm = iter.patchMeta[slot];
			if (pm.rowCount == 0u || !pm.isDynamicPair || pm.partitionId >= nbParts)
				continue;
			PxU32 act = 0u;
			const PxU32 rEnd = pm.rowStart + pm.rowCount;
			for (PxU32 r = pm.rowStart; r < rEnd; ++r)
			{
				if (iter.velNormalCoreRO[r].flags & eAVBD_VEL_SOLVE_NORMAL)
					++act;
			}
			if (act > 0u)
			{
				atomicAdd(&iter.velPartPatchCounts[pm.partitionId], 1u);
				atomicAdd(&iter.velPartRowCounts[pm.partitionId], act);
			}
		}
	}

	const bool useSh = (gridDim.x == 1u && useSharedVel != 0u);
	AvbdVelocityPair* PX_RESTRICT velBuf = useSh ? shVel : iter.velocities;
	if (useSh)
	{
		for (PxU32 b = threadIdx.x; b < numSolverBodies; b += blockDim.x)
			shVel[b] = iter.velocities[b];
	}

	avbdGridSync();

	// Prologue 1b: Sort non-empty partitions by patch count descending (multi-block) and scan offsets.
	if (tid == 0u)
	{
		PxU32 patchOff = 0u;
		PxU32 rowOff = 0u;
		PxU32 activeP = 0u;
		PxU32 headP = 0u;
		if (nbParts <= 128u)
		{
			PxU32 activeIds[128];
			for (PxU32 p = 0u; p < nbParts; ++p)
			{
				iter.velPartBases[p] = { 0u, 0u };
				iter.velPartPatchCursors[p] = 0u;
				iter.velPartRowCursors[p] = 0u;
				if (iter.velPartPatchCounts[p] > 0u)
					activeIds[activeP++] = p;
			}
			if (gridDim.x > 1u && activeP > 1u)
			{
				for (PxU32 i = 1u; i < activeP; ++i)
				{
					const PxU32 key = activeIds[i];
					const PxU32 keyCnt = iter.velPartPatchCounts[key];
					PxU32 j = i;
					while (j > 0u && iter.velPartPatchCounts[activeIds[j - 1u]] < keyCnt)
					{
						activeIds[j] = activeIds[j - 1u];
						--j;
					}
					activeIds[j] = key;
				}
			}
			for (PxU32 a = 0u; a < activeP; ++a)
			{
				const PxU32 p = activeIds[a];
				const PxU32 pCnt = iter.velPartPatchCounts[p];
				const PxU32 rCnt = iter.velPartRowCounts[p];
				iter.velPartBases[p] = { patchOff, rowOff };
				iter.velPartPatchOffsets[a] = patchOff;
				iter.velPartSingleRowBases[a] = (pCnt == rCnt) ? rowOff : PX_MAX_U32;
				if (gridDim.x > 1u && pCnt > AVBD_GPU_VEL_TAIL_MAX)
					headP = a + 1u;
				patchOff += pCnt;
				rowOff += rCnt;
			}
		}
		else
		{
			for (PxU32 p = 0u; p < nbParts; ++p)
			{
				const PxU32 pCnt = iter.velPartPatchCounts[p];
				const PxU32 rCnt = iter.velPartRowCounts[p];
				iter.velPartBases[p] = { patchOff, rowOff };
				iter.velPartPatchCursors[p] = 0u;
				iter.velPartRowCursors[p] = 0u;
				if (pCnt > 0u)
				{
					iter.velPartPatchOffsets[activeP] = patchOff;
					iter.velPartSingleRowBases[activeP] = (pCnt == rCnt) ? rowOff : PX_MAX_U32;
					if (gridDim.x > 1u && pCnt > AVBD_GPU_VEL_TAIL_MAX)
						headP = activeP + 1u;
					++activeP;
					patchOff += pCnt;
					rowOff += rCnt;
				}
			}
		}
		iter.velPartPatchOffsets[activeP] = patchOff;
		iter.counters->velActiveDynPatches = patchOff;
		iter.counters->velActiveDynRows = rowOff;
		iter.counters->velActiveStaticRows = 0u;
		iter.counters->velActiveParts = activeP;
		iter.counters->velHeadParts = (gridDim.x == 1u) ? activeP : headP;
	}

	avbdGridSync();

	const PxU32 numStaticVelBodies = loadVolatile(&iter.counters->velStaticBodyCount);
	const PxU32 totalActiveDynRows = loadVolatile(&iter.counters->velActiveDynRows);
	const PxU32 nbActiveParts = loadVolatile(&iter.counters->velActiveParts);
	const PxU32 headParts = (gridDim.x == 1u) ? nbActiveParts : PxMin(nbActiveParts, loadVolatile(&iter.counters->velHeadParts));

	// Prologue 2: Scatter active dynamic patches & static rows contiguously into velPacked* arrays.
	if (totalActiveDynRows > 0u || numStaticVelBodies > 0u)
	{
		if (totalActiveDynRows > 0u)
		{
			for (PxU32 slot = tid; slot < dynPatches; slot += stride)
			{
				const AvbdGpuPatchMeta pm = iter.patchMeta[slot];
				if (pm.rowCount == 0u || !pm.isDynamicPair || pm.partitionId >= nbParts)
					continue;
				PxU32 act = 0u;
				const PxU32 rEnd = pm.rowStart + pm.rowCount;
				for (PxU32 r = pm.rowStart; r < rEnd; ++r)
				{
					if (iter.velNormalCoreRO[r].flags & eAVBD_VEL_SOLVE_NORMAL)
						++act;
				}
				if (act == 0u)
					continue;

				const PxU32 partId = pm.partitionId;
				const AvbdGpuSpan base = iter.velPartBases[partId];
				const PxU32 pLocal = atomicAdd(&iter.velPartPatchCursors[partId], 1u);
				const PxU32 pDst = base.x + pLocal;
				const bool allSingle = (iter.velPartPatchCounts[partId] == iter.velPartRowCounts[partId]);
				const PxU32 rLocal = allSingle ? pLocal : atomicAdd(&iter.velPartRowCursors[partId], act);
				const PxU32 rDst = base.y + rLocal;
				if (!allSingle)
					iter.velPackedPatchSpans[pDst] = { rDst, act };

				PxU32 outR = rDst;
				for (PxU32 r = pm.rowStart; r < rEnd; ++r)
				{
					const AvbdGpuVelNormalCoreRO roCore = iter.velNormalCoreRO[r];
					if (roCore.flags & eAVBD_VEL_SOLVE_NORMAL)
					{
						iter.velPackedNormalCoreRO[outR] = roCore;
						iter.velPackedNormalAngRO[outR] = iter.velNormalAngRO[r];
						if (!(roCore.flags & eAVBD_VEL_ISO_SPHERE))
							iter.velPackedTangentRO[outR] = iter.velTangentRO[r];
						iter.velPackedStateRW[outR] = iter.velStateRW[r];
						++outR;
					}
				}
			}
		}

		for (PxU32 k = tid; k < numStaticVelBodies; k += stride)
		{
			const PxU32 b = iter.velStaticBodies[k];
			const PxU32 begin = iter.bodyOffsets[b];
			const PxU32 end = iter.bodyOffsets[b + 1u];
			PxU32 sAct = 0u;
			for (PxU32 slot = begin; slot < end; ++slot)
			{
				const PxU32 r = iter.bodyRowIndices[slot];
				if ((iter.velNormalCoreRO[r].flags & eAVBD_VEL_SOLVE_NORMAL) && (iter.rowsCold[r].partitionId >= nbParts))
					++sAct;
			}
			if (sAct == 0u)
			{
				iter.velStaticBodySpans[k] = { 0u, 0u };
				continue;
			}
			const PxU32 sBase = totalActiveDynRows + atomicAdd(&iter.counters->velActiveStaticRows, sAct);
			iter.velStaticBodySpans[k] = { sBase, sAct };
			PxU32 outR = sBase;
			for (PxU32 slot = begin; slot < end; ++slot)
			{
				const PxU32 r = iter.bodyRowIndices[slot];
				const AvbdGpuVelNormalCoreRO roCore = iter.velNormalCoreRO[r];
				if ((roCore.flags & eAVBD_VEL_SOLVE_NORMAL) && (iter.rowsCold[r].partitionId >= nbParts))
				{
					iter.velPackedNormalCoreRO[outR] = roCore;
					iter.velPackedNormalAngRO[outR] = iter.velNormalAngRO[r];
					if (!(roCore.flags & eAVBD_VEL_ISO_SPHERE))
						iter.velPackedTangentRO[outR] = iter.velTangentRO[r];
					iter.velPackedStateRW[outR] = iter.velStateRW[r];
					++outR;
				}
			}
		}

		avbdGridSync();
	}

	const PxU32 totalActiveAllRows = totalActiveDynRows + loadVolatile(&iter.counters->velActiveStaticRows);

	// Stage 3: Coalesced active-only Velocity Solve.
	if (nbActiveParts == 0u)
	{
		// Single-body static-contact components: coalesced span per body + immediate break.
		for (PxU32 k = tid; k < numStaticVelBodies; k += stride)
		{
			const AvbdGpuSpan span = iter.velStaticBodySpans[k];
			const PxU32 rBegin = span.x;
			const PxU32 rEnd = rBegin + span.y;
			if (rBegin == rEnd)
				continue;
			AvbdMaterialResidual unused;
			bool dummyDirty = false;
			for (PxU32 r = rBegin; r < rEnd; ++r)
			{
				const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
				AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
				if (roCore.flags & eAVBD_VEL_ISO_SPHERE)
				{
					const AvbdGpuVelIsoTangentRO& roIso = *reinterpret_cast<const AvbdGpuVelIsoTangentRO*>(&iter.velPackedNormalAngRO[r]);
					avbdVisitVelIsoSphere<FullReplay, false>(velBuf, roCore, roIso, st, unused, dummyDirty, NULL, 0u);
				}
				else
				{
					avbdVisitVelFull<FullReplay, false>(velBuf, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r], st, unused, dummyDirty, NULL, 0u);
				}
			}

			for (PxU32 phase = 1u; phase <= 2u; ++phase)
			{
				for (PxU32 sweep = 1u; sweep <= AVBD_MATERIAL_MAX_ITERS; ++sweep)
				{
					bool preDirty = false;
					for (PxU32 r = rBegin; r < rEnd; ++r)
					{
						const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
						AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
						if (phase == 1u)
						{
							avbdVisitVelNormal<false, true>(velBuf, roCore, iter.velPackedNormalAngRO, r, st, unused, preDirty, NULL, 0u);
						}
						else if (roCore.flags & eAVBD_VEL_ISO_SPHERE)
						{
							const AvbdGpuVelIsoTangentRO& roIso = *reinterpret_cast<const AvbdGpuVelIsoTangentRO*>(&iter.velPackedNormalAngRO[r]);
							avbdVisitVelIsoSphere<FullUpdateFriction, true>(velBuf, roCore, roIso, st, unused, preDirty, NULL, 0u);
						}
						else
						{
							avbdVisitVelFull<FullUpdateFriction, true>(velBuf, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r], st, unused, preDirty, NULL, 0u);
						}
						iter.velPackedStateRW[r] = st;
					}
					if (preDirty && sweep < AVBD_MATERIAL_MAX_ITERS)
						continue;
					AvbdMaterialResidual residual;
					for (PxU32 r = rBegin; r < rEnd; ++r)
					{
						const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
						AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
						if (phase == 1u)
						{
							avbdVisitVelNormal<true, false>(velBuf, roCore, iter.velPackedNormalAngRO, r, st, residual, dummyDirty, NULL, 0u);
						}
						else if (roCore.flags & eAVBD_VEL_ISO_SPHERE)
						{
							const AvbdGpuVelIsoTangentRO& roIso = *reinterpret_cast<const AvbdGpuVelIsoTangentRO*>(&iter.velPackedNormalAngRO[r]);
							avbdVisitVelIsoSphere<FullCheckFriction, false>(velBuf, roCore, roIso, st, residual, dummyDirty, NULL, 0u);
						}
						else
						{
							avbdVisitVelFull<FullCheckFriction, false>(velBuf, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r], st, residual, dummyDirty, NULL, 0u);
						}
					}
					if (residual.converged())
						break;
				}
			}
		}
		avbdGridSync();
	}
	else
	{
		PxU32* PX_RESTRICT velEpoch = iter.velBodyEpoch;

		auto visitRow = [&](PxU32 mode, PxU32 r, bool trackDirty, bool& dirtyFlag, PxU32 sweepTag, bool useEpochSkip)
		{
			const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
			if (mode != 0u && useEpochSkip)
			{
				const PxU32 flags = roCore.flags;
				const bool dA = (flags & eAVBD_VEL_DYN_A) != 0u;
				const bool dB = (flags & eAVBD_VEL_DYN_B) != 0u;
				if ((!dA || velEpoch[roCore.bodyA] + 1u < sweepTag) &&
					(!dB || velEpoch[roCore.bodyB] + 1u < sweepTag))
					return;
			}
			AvbdMaterialResidual unused;
			AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
			const bool isIso = (roCore.flags & eAVBD_VEL_ISO_SPHERE) != 0u;
			if (mode == 0u)
			{
				if (isIso)
				{
					const AvbdGpuVelIsoTangentRO& roIso = *reinterpret_cast<const AvbdGpuVelIsoTangentRO*>(&iter.velPackedNormalAngRO[r]);
					avbdVisitVelIsoSphere<FullReplay, false>(velBuf, roCore, roIso, st, unused, dirtyFlag, NULL, 0u);
				}
				else
				{
					avbdVisitVelFull<FullReplay, false>(velBuf, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r], st, unused, dirtyFlag, NULL, 0u);
				}
			}
			else if (mode == 1u)
			{
				if (trackDirty)
					avbdVisitVelNormal<false, true>(velBuf, roCore, iter.velPackedNormalAngRO, r, st, unused, dirtyFlag, velEpoch, sweepTag);
				else
					avbdVisitVelNormal<false, false>(velBuf, roCore, iter.velPackedNormalAngRO, r, st, unused, dirtyFlag, velEpoch, sweepTag);
				iter.velPackedStateRW[r] = st;
			}
			else
			{
				if (isIso)
				{
					const AvbdGpuVelIsoTangentRO& roIso = *reinterpret_cast<const AvbdGpuVelIsoTangentRO*>(&iter.velPackedNormalAngRO[r]);
					if (trackDirty)
						avbdVisitVelIsoSphere<FullUpdateFriction, true>(velBuf, roCore, roIso, st, unused, dirtyFlag, velEpoch, sweepTag);
					else
						avbdVisitVelIsoSphere<FullUpdateFriction, false>(velBuf, roCore, roIso, st, unused, dirtyFlag, velEpoch, sweepTag);
				}
				else
				{
					if (trackDirty)
						avbdVisitVelFull<FullUpdateFriction, true>(velBuf, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r], st, unused, dirtyFlag, velEpoch, sweepTag);
					else
						avbdVisitVelFull<FullUpdateFriction, false>(velBuf, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r], st, unused, dirtyFlag, velEpoch, sweepTag);
				}
				iter.velPackedStateRW[r] = st;
			}
		};

		const PxU32 bodyStripedTid = threadIdx.x * gridDim.x + blockIdx.x;
		const PxU32 warpStripedTid = (((threadIdx.x >> 5) * gridDim.x + blockIdx.x) << 5) | (threadIdx.x & 31u);

		auto runPartitionedPass = [&](PxU32 mode, PxU32 dirtyEpoch, PxU32 sweepTag, bool useEpochSkip)
		{
			bool localDirty = false;
			const bool trackDirty = (dirtyEpoch != 0u);

			if (numStaticVelBodies > 0u)
			{
				for (PxU32 k = bodyStripedTid; k < numStaticVelBodies; k += stride)
				{
					const AvbdGpuSpan span = iter.velStaticBodySpans[k];
					const PxU32 rEnd = span.x + span.y;
					for (PxU32 r = span.x; r < rEnd; ++r)
						visitRow(mode, r, trackDirty, localDirty, sweepTag, useEpochSkip);
				}
				avbdGridSync();
			}

			for (PxU32 p = 0u; p < headParts; ++p)
			{
				const PxU32 pBegin = iter.velPartPatchOffsets[p];
				const PxU32 pEnd = iter.velPartPatchOffsets[p + 1u];
				const PxU32 singleRowBase = iter.velPartSingleRowBases[p];
				for (PxU32 pi = pBegin + warpStripedTid; pi < pEnd; pi += stride)
				{
					const AvbdGpuSpan span = (singleRowBase != PX_MAX_U32)
						? AvbdGpuSpan{ singleRowBase + (pi - pBegin), 1u }
						: iter.velPackedPatchSpans[pi];
					const PxU32 rEnd = span.x + span.y;
					for (PxU32 r = span.x; r < rEnd; ++r)
						visitRow(mode, r, trackDirty, localDirty, sweepTag, useEpochSkip);
				}
				if (trackDirty && p + 1u == nbActiveParts)
				{
					if (__syncthreads_or(localDirty) && threadIdx.x == 0u)
						atomicMax(&iter.counters->velPending, dirtyEpoch);
				}
				avbdGridSync();
			}

			if (headParts < nbActiveParts)
			{
				if (blockIdx.x == 0u)
				{
					for (PxU32 p = headParts; p < nbActiveParts; ++p)
					{
						const PxU32 pBegin = iter.velPartPatchOffsets[p];
						const PxU32 pEnd = iter.velPartPatchOffsets[p + 1u];
						const PxU32 singleRowBase = iter.velPartSingleRowBases[p];
						for (PxU32 pi = pBegin + threadIdx.x; pi < pEnd; pi += blockDim.x)
						{
							const AvbdGpuSpan span = (singleRowBase != PX_MAX_U32)
								? AvbdGpuSpan{ singleRowBase + (pi - pBegin), 1u }
								: iter.velPackedPatchSpans[pi];
							const PxU32 rEnd = span.x + span.y;
							for (PxU32 r = span.x; r < rEnd; ++r)
								visitRow(mode, r, trackDirty, localDirty, sweepTag, useEpochSkip);
						}
						__syncthreads();
					}
				}
				if (trackDirty)
				{
					if (__syncthreads_or(localDirty) && threadIdx.x == 0u)
						atomicMax(&iter.counters->velPending, dirtyEpoch);
				}
				avbdGridSync();
			}
		};

		// Mode 0: Replay
		runPartitionedPass(0u, 0u, 0u, false);

		// Phase 1: UpdateNormal (touching ONLY 48B velPackedNormalCoreRO + 16B velPackedStateRW for spheres),
		// Phase 2: UpdateFriction, with velEpoch active-front skipping + exact immediate exit.
		PxU32 checkEpoch = 0u;
		for (PxU32 phase = 1u; phase <= 2u; ++phase)
		{
			const PxU32 phaseBase = (phase == 1u) ? 1u : 64u;
			for (PxU32 sweep = 1u; sweep <= AVBD_MATERIAL_MAX_ITERS; ++sweep)
			{
				const PxU32 sweepTag = phaseBase + sweep;
				const PxU32 dirtyEpoch = (sweep < AVBD_MATERIAL_MAX_ITERS) ? (++checkEpoch) : 0u;
				runPartitionedPass(phase, dirtyEpoch, sweepTag, sweep >= 2u);
				if (sweep >= AVBD_MATERIAL_MAX_ITERS)
					break;
				if (loadVolatile(&iter.counters->velPending) >= dirtyEpoch)
					continue;

				const PxU32 verifyEpoch = ++checkEpoch;
				bool localPending = false;
				bool dummyDirty = false;
				for (PxU32 r = tid; r < totalActiveAllRows; r += stride)
				{
					AvbdMaterialResidual res;
					const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
					AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
					if (phase == 1u)
					{
						avbdVisitVelNormal<true, false>(velBuf, roCore, iter.velPackedNormalAngRO, r, st, res, dummyDirty, NULL, 0u);
					}
					else if (roCore.flags & eAVBD_VEL_ISO_SPHERE)
					{
						const AvbdGpuVelIsoTangentRO& roIso = *reinterpret_cast<const AvbdGpuVelIsoTangentRO*>(&iter.velPackedNormalAngRO[r]);
						avbdVisitVelIsoSphere<FullCheckFriction, false>(velBuf, roCore, roIso, st, res, dummyDirty, NULL, 0u);
					}
					else
					{
						avbdVisitVelFull<FullCheckFriction, false>(velBuf, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r], st, res, dummyDirty, NULL, 0u);
					}
					localPending |= !res.converged();
				}
				if (__syncthreads_or(localPending) && threadIdx.x == 0u)
					atomicMax(&iter.counters->velPending, verifyEpoch);
				avbdGridSync();
				if (loadVolatile(&iter.counters->velPending) < verifyEpoch)
					break;
			}
		}
	}

	if (useSh)
	{
		for (PxU32 b = threadIdx.x; b < numSolverBodies; b += blockDim.x)
			iter.velocities[b] = shVel[b];
	}

	// Scatter packed dynamic & static impulses back to original row order for Stage 4 writeback.
	if (totalActiveAllRows > 0u)
	{
		for (PxU32 r = tid; r < totalActiveAllRows; r += stride)
		{
			const PxU32 origRowIdx = iter.velPackedNormalCoreRO[r].origRowIdx;
			iter.velStateRW[origRowIdx] = iter.velPackedStateRW[r];
		}
		avbdGridSync();
	}

	// Stage 4: Force Buffer & Threshold Stream Writeback.
	const PxU32 actualContactBatches = prepareDesc->numContactBatches + prepareDesc->numStaticContactBatches +
		prepareDesc->numArtiContactBatches + prepareDesc->numArtiStaticContactBatches + prepareDesc->numArtiSelfContactBatches;
	const PxU32 totalPatches = PxMin(iter.maxPatchMeta, actualContactBatches * 32u);
	for (PxU32 slot = tid; slot < totalPatches; slot += stride)
	{
		const AvbdGpuPatchMeta& pm = iter.patchMeta[slot];
		if (pm.rowCount == 0u)
			continue;

		PxReal totalNormalImpulse = 0.0f;
		const PxU32 rowEnd = pm.rowStart + pm.rowCount;
		for (PxU32 r = pm.rowStart; r < rowEnd; ++r)
		{
			const AvbdGpuVelStateRW& st = iter.velStateRW[r];
			if (!PxIsFinite(st.normalImpulse) || !PxIsFinite(st.tangentImpulse0) || !PxIsFinite(st.tangentImpulse1))
				atomicOr(&iter.counters->invalid, 1u);

			const PxReal nImp = st.normalImpulse;
			totalNormalImpulse += nImp;
			const PxU32 wbIdx = iter.rowsCold[r].writebackIndex;
			if (wbIdx != 0xFFFFFFFFu)
				solverCoreDesc->forceBuffer[wbIdx] = nImp;
		}

		if (!pm.hasForceThreshold || totalNormalImpulse == 0.0f ||
			pm.bodyA >= iter.numRigidBodies || pm.bodyB >= iter.numRigidBodies)
			continue;

		const PxgSolverBodyData& bd0 = solverCoreDesc->solverBodyDataPool[pm.bodyA];
		const PxgSolverBodyData& bd1 = solverCoreDesc->solverBodyDataPool[pm.bodyB];
		const PxReal rt0 = bd0.reportThreshold;
		const PxReal rt1 = bd1.reportThreshold;
		if (rt0 < PX_MAX_REAL || rt1 < PX_MAX_REAL)
		{
			Dy::ThresholdStreamElement elt;
			elt.normalForce = totalNormalImpulse;
			elt.threshold = PxMin(rt0, rt1);
			elt.nodeIndexA = bd0.islandNodeIndex;
			elt.nodeIndexB = bd1.islandNodeIndex;
			elt.shapeInteraction = pm.shapeInteraction;
			PxOrder(elt.nodeIndexA, elt.nodeIndexB);
			const PxI32 idx = atomicAdd(&solverCoreDesc->sharedThresholdStreamIndex, 1);
			solverCoreDesc->thresholdStream[idx] = elt;
		}
	}
}

extern "C" __global__ void avbdGpuIntegrateCoreParallelLaunch(
	const PxU32 offset,
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const PxU32* PX_RESTRICT islandIds,
	const PxU32* PX_RESTRICT islandStaticTouchCounts,
	const PxU32* PX_RESTRICT numCountedInteractions)
{
	const PxU32 a = offset + blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 numSolverBodies = solverCoreDesc->numSolverBodies;
	if (a >= numSolverBodies)
		return;

	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	const AvbdGpuLivePose lp = iter.livePoses[a];
	const AvbdGpuBodyCold& bodyCold = iter.bodiesCold[a];
	const PxU32 nodeIndex = bodyCold.nodeIndex;
	PxgBodySim& bodySim = solverCoreDesc->mBodySimBufferDeviceData[nodeIndex];

	if (iter.counters->invalid & ~1u)
	{
		PxgSolverBodySleepData& hold = solverCoreDesc->solverBodySleepDataPool[a];
		hold.internalFlags = bodySim.internalFlags;
		hold.wakeCounter = bodySim.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.y;
		return;
	}

	PxAlignedTransform finalPose(
		lp.p.x, lp.p.y, lp.p.z,
		PxAlignedQuat(lp.q.x, lp.q.y, lp.q.z, lp.q.w));

	const AvbdVelocityPair& vel = iter.velocities[a];
	float4 linVel = make_float4(vel.linear.x, vel.linear.y, vel.linear.z, 0.0f);
	float4 angVel = make_float4(vel.angular.x, vel.angular.y, vel.angular.z, 0.0f);

	const PxReal invDt = sharedDesc->invDtF32;
	const PxVec3 linearMotionVel = maskLockedLinear((lp.p - bodyCold.startPose.p) * invDt, bodyCold.lockFlags);
	const PxVec3 angularMotionVel = maskLockedAngular(avbdQuatDeltaApply(bodyCold.startPose.q, lp.q) * invDt, bodyCold.lockFlags);

	const PxU32 staticTouchCount = islandStaticTouchCounts[islandIds[nodeIndex]];
	PxgSolverBodySleepData& sleepData = solverCoreDesc->solverBodySleepDataPool[a];
	const float4 inverseInertia = bodySim.inverseInertiaXYZ_contactReportThresholdW;

	const bool freeze = sleepCheck(linVel, angVel, finalPose, bodySim, sleepData, inverseInertia,
		linearMotionVel, angularMotionVel, bodyCold.invMass, sharedDesc->dt, invDt,
		solverCoreDesc->enableStabilization, staticTouchCount != 0u, numCountedInteractions[nodeIndex], nodeIndex);

	if (freeze)
	{
		finalPose = PxAlignedTransform(
			bodyCold.startPose.p.x, bodyCold.startPose.p.y, bodyCold.startPose.p.z,
			PxAlignedQuat(bodyCold.startPose.q.x, bodyCold.startPose.q.y, bodyCold.startPose.q.z, bodyCold.startPose.q.w));
	}

	const PxVec3 outLin = maskLockedLinear(PxVec3(linVel.x, linVel.y, linVel.z), bodyCold.lockFlags);
	const PxVec3 outAng = maskLockedAngular(PxVec3(angVel.x, angVel.y, angVel.z), bodyCold.lockFlags);

	solverCoreDesc->outSolverVelocity[a] = make_float4(outLin.x, outLin.y, outLin.z, 0.0f);
	solverCoreDesc->outSolverVelocity[a + numSolverBodies] = make_float4(outAng.x, outAng.y, outAng.z, 0.0f);
	solverCoreDesc->outBody2World[a] = finalPose;

	PxgBodySimVelocities* prevVelocities = solverCoreDesc->mBodySimPrevVelocitiesBufferDeviceData;
	if (prevVelocities)
	{
		PxgBodySimVelocities& prev = prevVelocities[nodeIndex];
		prev.linearVelocity = bodySim.linearVelocityXYZ_inverseMassW;
		prev.angularVelocity = bodySim.angularVelocityXYZ_maxPenBiasW;
	}

	bodySim.linearVelocityXYZ_inverseMassW.x = outLin.x;
	bodySim.linearVelocityXYZ_inverseMassW.y = outLin.y;
	bodySim.linearVelocityXYZ_inverseMassW.z = outLin.z;
	bodySim.angularVelocityXYZ_maxPenBiasW.x = outAng.x;
	bodySim.angularVelocityXYZ_maxPenBiasW.y = outAng.y;
	bodySim.angularVelocityXYZ_maxPenBiasW.z = outAng.z;
	bodySim.body2World = finalPose;
}

static __device__ __forceinline__ PxReal avbdArtiSleepCheck1T(
	PxgArticulationLinkSleepData& sleepData,
	PxReal& wakeCounter,
	const PxTransform& body2World,
	const PxVec3& linearMotionVel,
	const PxVec3& angularMotionVel,
	const PxReal dt,
	const PxReal sleepThreshold,
	const float4 inverseInertiaXYZ_invMassW)
{
	const PxReal wakeCounterResetTime = 20.0f * 0.02f;
	const float4 sleepLinVelAccXYZ = sleepData.sleepLinVelAccXYZ;
	const float4 sleepAngVelAccXYZ = sleepData.sleepAngVelAccXYZ;
	PxReal wc = wakeCounter;
	bool alreadyUpdateWC = false;
	PxVec3 sleepLinVelAcc(0.0f), sleepAngVelAcc(0.0f);

	if (wc < wakeCounterResetTime * 0.5f || wc < dt)
	{
		const PxVec3 inertia(
			inverseInertiaXYZ_invMassW.x > 0.0f ? (1.0f / inverseInertiaXYZ_invMassW.x) : 1.0f,
			inverseInertiaXYZ_invMassW.y > 0.0f ? (1.0f / inverseInertiaXYZ_invMassW.y) : 1.0f,
			inverseInertiaXYZ_invMassW.z > 0.0f ? (1.0f / inverseInertiaXYZ_invMassW.z) : 1.0f);
		sleepLinVelAcc = linearMotionVel + PxVec3(sleepLinVelAccXYZ.x, sleepLinVelAccXYZ.y, sleepLinVelAccXYZ.z);
		sleepAngVelAcc = body2World.q.rotateInv(angularMotionVel) + PxVec3(sleepAngVelAccXYZ.x, sleepAngVelAccXYZ.y, sleepAngVelAccXYZ.z);
		const PxReal invMass = (inverseInertiaXYZ_invMassW.w == 0.0f) ? 1.0f : inverseInertiaXYZ_invMassW.w;
		const PxReal angular = sleepAngVelAcc.multiply(sleepAngVelAcc).dot(inertia) * invMass;
		const PxReal linear = sleepLinVelAcc.magnitudeSquared();
		const PxReal normalizedEnergy = 0.5f * (angular + linear);
		if (normalizedEnergy >= sleepThreshold)
		{
			sleepLinVelAcc = PxVec3(0.0f);
			sleepAngVelAcc = PxVec3(0.0f);
			const PxReal factor = (sleepThreshold == 0.0f) ? 2.0f : PxMin(normalizedEnergy / sleepThreshold, 2.0f);
			wc = factor * 0.5f * wakeCounterResetTime;
			alreadyUpdateWC = true;
		}
	}

	if (!alreadyUpdateWC)
		wc = PxMax(wc - dt, 0.0f);

	if (wc == 0.0f)
	{
		sleepLinVelAcc = PxVec3(0.0f);
		sleepAngVelAcc = PxVec3(0.0f);
	}

	wakeCounter = wc;
	sleepData.sleepLinVelAccXYZ = make_float4(sleepLinVelAcc.x, sleepLinVelAcc.y, sleepLinVelAcc.z, 0.0f);
	sleepData.sleepAngVelAccXYZ = make_float4(sleepAngVelAcc.x, sleepAngVelAcc.y, sleepAngVelAcc.z, 0.0f);
	return wc;
}

extern "C" __global__ void avbdGpuIntegrateArticulationsLaunch(
	const PxgSolverCoreDesc* PX_RESTRICT solverCoreDesc,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT sharedDesc,
	const nativeJoint::Program* PX_RESTRICT jobsPtr)
{
	PX_UNUSED(solverCoreDesc);
	const nativeJoint::Program jobs = *jobsPtr;
	const IterativeSolveDataAvbd& iter = sharedDesc->iterativeData;
	if (iter.counters->invalid & ~1u)
		return;

	const PxU32 a = blockIdx.x * blockDim.x + threadIdx.x;
	if (a >= iter.nbActiveArticulations)
		return;

	const PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
	const PxU32 nodeIndex = artiDesc->islandNodeIndices[a + artiDesc->articulationOffset].index();
	const PxgBodySim& bodySim = artiDesc->mBodySimBufferDeviceData[nodeIndex];
	const PxU32 artiRemapId = bodySim.articulationRemapId;
	PxgArticulation& arti = artiDesc->articulations[artiRemapId];
	const PxU32 numLinks = arti.data.numLinks;
	const PxU32 base = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
	const PxReal dt = sharedDesc->dt;
	const PxReal invDt = sharedDesc->invDtF32;
	const PxReal sleepThreshold = bodySim.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.z;

	arti.data.confiDirty = false;
	arti.data.gpuDirtyFlag = 0u;
	arti.data.updateDirty = 0u;

	PxReal maxWc = 0.0f;
	for (PxU32 l = 0u; l < numLinks; ++l)
	{
		const PxU32 b = base + l;
		const AvbdGpuLivePose lp = iter.livePoses[b];
		const AvbdGpuBodyCold& bc = iter.bodiesCold[b];
		const AvbdVelocityPair vel = iter.velocities[b];
		const PxTransform finalPose(lp.p, lp.q);
		const Cm::UnAlignedSpatialVector prevV = arti.motionVelocities[l];
		const Cm::UnAlignedSpatialVector outV(vel.angular, vel.linear);
		const Cm::UnAlignedSpatialVector outA((vel.angular - prevV.top) * invDt, (vel.linear - prevV.bottom) * invDt);

		arti.linkBody2Worlds[l] = finalPose;
		arti.motionVelocities[l] = outV;
		arti.motionAccelerations[l] = outA;

		PxgArticulationLink& link = arti.links[l];
		link.initialLinVelXYZ_invMassW.x = outV.bottom.x;
		link.initialLinVelXYZ_invMassW.y = outV.bottom.y;
		link.initialLinVelXYZ_invMassW.z = outV.bottom.z;
		link.initialAngVelXYZ_penBiasClamp.x = outV.top.x;
		link.initialAngVelXYZ_penBiasClamp.y = outV.top.y;
		link.initialAngVelXYZ_penBiasClamp.z = outV.top.z;

		if (arti.externalAccelerations && !link.retainsAccelerations)
			arti.externalAccelerations[l] = Cm::UnAlignedSpatialVector::Zero();

		if (!artiDesc->isSleepingDisabled)
		{
			const PxVec3 posLinVel = (lp.p - bc.startPose.p) * invDt;
			const PxVec3 posAngVel = avbdQuatDeltaApply(bc.startPose.q, lp.q) * invDt;
			PxReal lwc = arti.linkWakeCounters[l];
			avbdArtiSleepCheck1T(arti.linkSleepData[l], lwc, finalPose, posLinVel, posAngVel,
				dt, sleepThreshold, arti.linkProps[l].invInertiaXYZ_invMass);
			arti.linkWakeCounters[l] = lwc;
			maxWc = PxMax(maxWc, lwc);
		}
	}

	if (arti.linkIncomingJointForces && numLinks > 0u)
		arti.linkIncomingJointForces[0] = Cm::UnAlignedSpatialVector::Zero();

	for (PxU32 l = 1u; l < numLinks; ++l)
	{
		const PxU32 pIdx = arti.parents[l];
		const PxTransform pPose = arti.linkBody2Worlds[pIdx];
		const PxTransform cPose = arti.linkBody2Worlds[l];
		Dy::ArticulationJointCore& joint = arti.joints[l];
		const Dy::ArticulationJointCoreData& jd = arti.jointData[l];
		const PxTransform FA = pPose * joint.parentPose;
		const PxTransform FB = cPose * joint.childPose;
		const Cm::UnAlignedSpatialVector pVel = arti.motionVelocities[pIdx];
		const Cm::UnAlignedSpatialVector cVel = arti.motionVelocities[l];
		const PxU32 histIdx = artiRemapId * jobs.maxArtiLinks + l;
		const bool hasHist = (jobs.artiHistory != nullptr) && (histIdx < jobs.totalArtiHistorySlots);

		for (PxU32 d = 0u; d < jd.nbDof; ++d)
		{
			const PxU32 axis = joint.dofIds[d];
			if (axis >= PxArticulationAxis::eCOUNT)
				continue;
			const PxU32 dofIdx = jd.jointOffset + d;
			PxVec3 jLA, jAA, jLB, jAB;
			PxReal qVal = 0.0f;
			if (nativeJoint::avbdGenArticFrameAxis(FA, FB, pPose.p, cPose.p, joint, axis, jLA, jAA, jLB, jAB, qVal))
			{
				if (joint.jointType == PxArticulationJointType::eREVOLUTE_UNWRAPPED && axis < PxArticulationAxis::eX)
				{
					qVal = nativeJoint::avbdGenArticUnwrap(qVal, arti.jointPositions[dofIdx]);
					if (hasHist && d < 3u)
						jobs.artiHistory[histIdx].prevUnwrappedPos[d] = qVal;
				}
				const PxReal prevJv = arti.jointVelocities[dofIdx];
				const PxReal jv = jLA.dot(pVel.bottom) + jAA.dot(pVel.top) + jLB.dot(cVel.bottom) + jAB.dot(cVel.top);
				arti.jointPositions[dofIdx] = qVal;
				arti.jointVelocities[dofIdx] = jv;
				arti.jointAccelerations[dofIdx] = (jv - prevJv) * invDt;
				joint.jointPos[axis] = qVal;
				joint.jointVel[axis] = jv;
			}
		}
	}

	if (!artiDesc->isSleepingDisabled)
	{
		PxgSolverBodySleepData artiSleepData = artiDesc->articulationSleepData[artiRemapId];
		const PxReal oldWc = artiSleepData.wakeCounter;
		PxU32 newFlags = artiSleepData.internalFlags & (~(PxsRigidBody::eACTIVATE_THIS_FRAME | PxsRigidBody::eDEACTIVATE_THIS_FRAME));
		if (oldWc == 0.0f && maxWc != 0.0f)
			newFlags |= PxsRigidBody::eACTIVATE_THIS_FRAME;
		else if (maxWc == 0.0f && oldWc != 0.0f)
			newFlags |= PxsRigidBody::eDEACTIVATE_THIS_FRAME;
		artiSleepData.internalFlags = newFlags;
		artiSleepData.wakeCounter = maxWc;
		artiDesc->articulationSleepData[artiRemapId] = artiSleepData;
	}
}

#include "avbdEmbedded.cuh"
#include "avbdFeatherstone.cuh"
