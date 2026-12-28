// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef PX_GPU_COOPERATIVE_LAUNCH_H
#define PX_GPU_COOPERATIVE_LAUNCH_H

#include "common/PxPhysXCommonConfig.h"
#include "cudamanager/PxCudaContextManager.h"

// The caller holds the context. Zero resident blocks selects stream-ordered
// color launches on devices without cooperative grid support.
PX_C_EXPORT PX_PHYSX_GPU_API physx::PxU32 PX_CALL_CONV PxGpuLaunchCooperative1D(
	physx::PxCudaContextManager& manager, CUfunction kernel, CUstream stream, physx::PxU32 lanes,
	physx::PxU32 wantedBlocks, physx::PxU32& residentBlocks, void** args);

namespace physx
{
	PxU32 PxgLaunchCooperative1D(
		PxCudaContextManager& manager, CUfunction kernel, CUstream stream, PxU32 lanes,
		PxU32 wantedBlocks, PxU32& residentBlocks, void** args);
}

#ifndef PX_PHYSX_GPU_STATIC
namespace physx
{
	extern decltype(&::PxGpuLaunchCooperative1D) g_PxGpuLaunchCooperative;
}
#endif
#endif
