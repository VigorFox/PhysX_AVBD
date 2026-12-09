// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// WebGPU PxCudaContext / PxCudaContextManager for Slang WGSL PhysXGpu kernels.
// Device pointers are 32-bit offsets into a single mega-arena storage buffer.

#ifndef PXG_WEBGPU_CUDA_CONTEXT_H
#define PXG_WEBGPU_CUDA_CONTEXT_H

#include "foundation/PxPreprocessor.h"

#if PX_SUPPORT_GPU_PHYSX

namespace physx
{

class PxCudaContextManager;
class PxCudaContextManagerDesc;
class PxErrorCallback;

bool isWebGpuBackendAvailable();
PxCudaContextManager* createWebGpuCudaContextManager(
	const PxCudaContextManagerDesc& desc,
	PxErrorCallback& errorCallback,
	bool launchSynchronous);
void addWebGpuBackendRef(PxCudaContextManager* mgr);

} // namespace physx

#endif

#endif
