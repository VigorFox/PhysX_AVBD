// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "DyAvbdRigidContactStep.h"
#include "DyAvbdRigidMetric.h"
#include "DyAvbdContactPotential.h"
#include "DyAvbdKernelsScalar.h"

namespace {
__device__ PxVec3 coordinates(const AvbdContactStepView& step, const AvbdDeviceContact& row)
{
	PxVec3 normalPoint[2], slip(0.f);
	for(PxU32 side = 0; side < 2; ++side)
	{
		normalPoint[side] = row.normalArms[side];
		const PxU32 b = row.bodies[side];
		if(b == PX_MAX_U32) continue;
		const PxTransform& pose = step.poses[b];
		const AvbdPredictionInput& start = step.input[b];
		normalPoint[side] = pose.transform(row.normalArms[side]);
		const PxVec3 travel = pose.transform(row.tangentArms[side]) -
			(start.position + start.rotation.rotate(row.tangentArms[side]));
		slip += side ? -travel : travel;
	}
	return PxVec3(row.axes[0].dot(normalPoint[0] - normalPoint[1]) + row.offset - AVBD_ALPHA * PxMin(row.normalC0, 0.f),
		(1.f - AVBD_ALPHA) * row.tangentC0 + row.axes[1].dot(slip),
		(1.f - AVBD_ALPHA) * row.tangentC1 + row.axes[2].dot(slip));
}

__device__ PxVec3 force(const AvbdDeviceContact& row, const AvbdDeviceDual& dual, PxVec3 c, bool& stick)
{
	PxVec3 f;
	f.x = avbdUnilateralContactPotential(c.x, dual.penalty.x, dual.force.x, row.minForce).gradient;
	avbdPositionTangents(f.x, row.friction, c.y, c.z, dual.penalty.y, dual.penalty.z,
		dual.force.y, dual.force.z, f.y, f.z, &stick);
	return f;
}

__device__ PxReal mobility(const AvbdContactStepView& step, const AvbdDeviceContact& row, PxU32 axis)
{
	PxReal w = 0;
	for(PxU32 side = 0; side < 2; ++side)
	{
		const PxU32 b = row.bodies[side];
		if(b == PX_MAX_U32) continue;
		const auto& body = step.input[b];
		w += avbdLiveAxisResponse(body.inverseMass, body.inverseInertia, body.rotation, step.poses[b].q,
			row.axes[axis], axis ? row.tangentArms[side] : row.normalArms[side]);
	}
	return PxIsFinite(w) && w > 1.e-12f ? w : 0.f;
}

__device__ void conditionTangents(const AvbdContactStepView& step, const AvbdDeviceContact& row, AvbdDeviceDual& dual)
{
	const PxReal w0 = mobility(step, row, 1), w1 = mobility(step, row, 2);
	if(w0 > 0 && w1 > 0)
	{
		const PxReal scale = AVBD_CONTACT_CONDITIONING * (1.f / (step.dt * step.dt));
		avbdApplyContactPenaltyFloor(dual.penalty.y, scale / w0);
		avbdApplyContactPenaltyFloor(dual.penalty.z, scale / w1);
	}
}
}

extern "C" __global__ void avbdContactPredict(AvbdContactStepView step, PxU32 count, PxVec3 gravity,
	const AvbdInputPatch* patches, PxU32 patchCount, PxU32 rowPatches)
{
	const PxU32 b = blockIdx.x * blockDim.x + threadIdx.x;
	// Prediction reads only body input. Apply independent row/table patches
	// here; the next stream launch is the first consumer of either output.
	if(b < patchCount)
	{
		auto* target = b < rowPatches ? reinterpret_cast<AvbdInputChunk*>(step.rows) :
			reinterpret_cast<AvbdInputChunk*>(step.offsets);
		target[patches[b].index] = patches[b].value;
	}
	if(b >= count) return;
	const auto prediction = avbdRigidPrediction(step.input[b], gravity, step.dt);
	const auto& target = prediction.motion;
	const auto& metric = prediction.metric;
	if(!target.target.isFinite() || !target.rotationTarget.isFinite() || !target.velocity.isFinite() ||
		!target.angularVelocity.isFinite() || !PxIsFinite(metric.massInvH2) || !metric.inertiaWorldInvH2.column0.isFinite() ||
		!metric.inertiaWorldInvH2.column1.isFinite() || !metric.inertiaWorldInvH2.column2.isFinite())
		atomicOr(step.invalid, 1u);
	step.motion[b] = target;
	step.metric[b] = metric;
	step.poses[b] = PxTransform(target.target, target.rotationTarget);
}

extern "C" __global__ void avbdContactCondition(AvbdContactStepView step, PxU32 count)
{
	const PxU32 i = blockIdx.x * blockDim.x + threadIdx.x;
	if(i >= count) return;
	const auto& row = step.rows[i];
	auto dual = row.initial;
	if(row.previous != PX_MAX_U32)
	{
		const auto& old = step.previous[row.previous];
		avbdRestoreContactDual(dual.force, dual.penalty, old.dual.force, old.dual.penalty,
			old.t0, old.t1, row.axes[1], row.axes[2], row.friction);
	}
	const PxReal w = mobility(step, row, 0);
	if(w > 0) avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (w * step.dt * step.dt));
	if(dual.force.x < 0) conditionTangents(step, row, dual);
	step.dual[i] = dual;
}

// A lane owns the full local Rigid6 equation. The packed CSR and the launch
// boundary between colors guarantee no neighbor observes a partially updated pose.
extern "C" __global__ void avbdContactPrimal(AvbdContactStepView step, PxU32 begin, PxU32 count)
{
	const PxU32 lane = blockIdx.x * blockDim.x + threadIdx.x;
	if(lane >= count) return;
	const PxU32 b = step.blocks[begin + lane];
	const PxU32 end = step.offsets[b + 1];
	if(step.offsets[b] == end) return;
	auto pose = step.poses[b];
	const auto& target = step.motion[b];
	const auto& metric = step.metric[b];
	const auto rotation = avbdRotationInertialPotential(target.rotationTarget, pose.q, metric.inertiaWorldInvH2);
	PxReal h[6][6] = {}, rhs[6];
	const PxVec3 linear = (pose.p - target.target) * metric.massInvH2;
	for(PxU32 j = 0; j < 3; ++j)
	{
		h[j][j] = metric.massInvH2;
		rhs[j] = -linear[j];
		rhs[j + 3] = -rotation.gradient[j];
		for(PxU32 k = 0; k < 3; ++k) h[j + 3][k + 3] = rotation.gaussNewton[j][k];
	}
	for(PxU32 slot = step.offsets[b]; slot < end; ++slot)
	{
		const PxU32 i = step.incidences[slot];
		const auto& row = step.rows[i];
		const auto& dual = step.dual[i];
		bool stick;
		const PxVec3 f = force(row, dual, coordinates(step, row), stick);
		const PxU32 side = row.bodies[0] == b ? 0 : 1;
		const PxVec3 normalArm = pose.q.rotate(row.normalArms[side]);
		const PxVec3 tangentArm = pose.q.rotate(row.tangentArms[side]);
		for(PxU32 axis = 0; axis < 3; ++axis)
		{
			const PxVec3 v = side ? -row.axes[axis] : row.axes[axis];
			const PxVec3 w = (axis ? tangentArm : normalArm).cross(v);
			const PxReal j[6] = {v.x, v.y, v.z, w.x, w.y, w.z};
			for(PxU32 a = 0; a < 6; ++a)
			{
				rhs[a] -= j[a] * f[axis];
				for(PxU32 k = a; k < 6; ++k) h[a][k] += dual.penalty[axis] * j[a] * j[k];
			}
		}
	}
	for(PxU32 j = 0; j < 6; ++j) h[j][j] += AVBD_REG;
	PxReal x[6];
	if(!avbdKernelLdlt6(h, rhs, x)) { atomicOr(step.invalid, 1u); return; }
	avbdApplyDelta(pose, PxVec3(x[0], x[1], x[2]), PxVec3(x[3], x[4], x[5]));
	if(!pose.isFinite()) { atomicOr(step.invalid, 1u); return; }
	step.poses[b] = pose;
}

extern "C" __global__ void avbdContactDual(AvbdContactStepView step, PxU32 count)
{
	const PxU32 i = blockIdx.x * blockDim.x + threadIdx.x;
	if(i >= count) return;
	const auto& row = step.rows[i];
	auto dual = step.dual[i];
	const PxVec3 c = coordinates(step, row);
	bool stick;
	const PxVec3 f = force(row, dual, c, stick);
	const bool newlyLoaded = f.x < 0 && dual.force.x >= 0;
	if(f.x < 0) dual.penalty.x = avbdGrowContactPenalty(dual.penalty.x, step.beta, c.x);
	if(stick)
	{
		dual.penalty.y = avbdGrowContactPenalty(dual.penalty.y, step.beta, c.y);
		dual.penalty.z = avbdGrowContactPenalty(dual.penalty.z, step.beta, c.z);
	}
	if(newlyLoaded) conditionTangents(step, row, dual);
	dual.force = f;
	dual.stick = stick;
	if(!c.isFinite() || !f.isFinite() || !dual.penalty.isFinite()) atomicOr(step.invalid, 1u);
	step.dual[i] = dual;
}

#include "DyAvbdRigidVelocityKernels.cuh"
