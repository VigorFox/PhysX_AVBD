// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef DY_AVBD_PREDICTION_BATCH_H
#define DY_AVBD_PREDICTION_BATCH_H

#include "DyAvbdDynamics.h"
#include "DyAvbdRigidPrediction.h"
#include "PxsRigidBody.h"

namespace physx { namespace Dy {

inline AvbdPredictionInput avbdPredictionInput(const AvbdSolverBody& b)
{
	const PxReal scale = b.disableGravity ? 0.f : (b.rigid ? b.rigid->mAccelScale : 1.f);
	return { b.p, b.q, b.linVel, b.angVel, b.invInertia, b.invMass, scale };
}

inline void avbdApplyInertialMotion(AvbdSolverBody& b, const AvbdInertialMotion& r)
{
	b.pHat = r.target;
	b.qHat = r.rotationTarget;
	b.linVel = r.velocity;
	b.angVel = r.angularVelocity;
}

inline void avbdApplyPrediction(AvbdSolverBody& b, const AvbdPredictionResult& r)
{
	avbdApplyInertialMotion(b, r.motion);
	b.massInvH2 = r.metric.massInvH2;
	b.inertiaWorldInvH2 = r.metric.inertiaWorldInvH2;
}

struct AvbdPredictionBatch
{
	AvbdCudaPrediction* state;
	PxArray<AvbdSolverBody>& bodies;
	PxVec3 gravity;
	PxReal dt;
	PxU32 deviceError;
};

struct AvbdContactBatch
{
	AvbdCudaPrediction* state;
	PxArray<AvbdSolverBody>& bodies;
	AvbdRows& rows;
	PxArray<AvbdContactWarm>& warm;
	const PxReal* materialImpulses;
	PxVec3 gravity;
	PxReal dt, beta, bounceThreshold;
	PxU32 iterations, deviceError;
	bool invalidOutput;
	PxU64 hostAssemblyStart;
    PxU32 packRanges;
    AvbdCudaHostTimes* times;
};

AvbdBodyUpload avbdCollectCudaBodies(AvbdCudaPrediction* state, const PxU32* ordered, const PxNodeIndex* active, PxU32 count);
void avbdSizeCudaRowStaging(AvbdCudaPrediction* state, PxU32 count);
void avbdStageCudaRow(AvbdCudaPrediction* state, const PxArray<AvbdSolverBody>& bodies,
    const AvbdRows& rows, const AvbdContactWarm& warm, PxU32 i);
bool avbdPrepareCudaTopology(AvbdCudaPrediction* state, const PxArray<AvbdSolverBody>& bodies,
	const AvbdRows& rows, const PxArray<AvbdContactWarm>& warm);
AvbdCudaPrediction* avbdBindCudaPrediction(KernelTable& table, PxCudaContextManager* manager);
void avbdReleaseCudaPrediction(AvbdCudaPrediction* state);
} }
#endif
