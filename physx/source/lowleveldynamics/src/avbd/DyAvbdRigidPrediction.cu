// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "DyAvbdRigidPrediction.h"

using namespace physx;
using namespace physx::Dy;

extern "C" __global__ void avbdPredictRigidBatch(const AvbdPredictionInput* input,
	AvbdPredictionResult* output, PxU32 count, PxVec3 gravity, PxReal dt)
{
	const PxU32 i = blockIdx.x * blockDim.x + threadIdx.x;
	if(i < count)
		output[i] = avbdRigidPrediction(input[i], gravity, dt);
}
#include "DyAvbdRigidContactKernels.cuh"
