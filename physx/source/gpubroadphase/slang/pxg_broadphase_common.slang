// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the gpubroadphase device kernels. Entry names
// match PxgBroadPhaseKernelIndices.h so the host kernel wrangler can bind
// either module.

#include "pxg_broadphase.slang"
#include "pxg_aggregate.slang"
