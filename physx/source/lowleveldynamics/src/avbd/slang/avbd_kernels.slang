// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the AVBD device kernels. Entry names and
// parameter order must match the host launch tables in DyAvbdCudaPrediction.cpp.
//
// Portable ABI (see abi.slang): buffers are `ParameterBlock` members, scalars
// are the entry-point uniform parameter.

#include "avbd_velocity.slang"

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdPredictRigidBatch(AvbdUniforms uniforms, uint count, uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i < count)
        gAvbd.output[i] = avbdRigidPrediction(i, uniforms.gravity, uniforms.dt);
}
