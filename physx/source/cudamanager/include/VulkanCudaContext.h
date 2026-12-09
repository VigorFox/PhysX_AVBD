// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Vulkan 1.2 PxCudaContext / PxCudaContextManager implementation for running
// Slang-compiled PhysXGpu kernels (VK_KHR_buffer_device_address + push constants)
// with zero CUDA Toolkit / driver dependency.

#ifndef PXG_VULKAN_CUDA_CONTEXT_H
#define PXG_VULKAN_CUDA_CONTEXT_H

#include "foundation/PxPreprocessor.h"

#if PX_SUPPORT_GPU_PHYSX

namespace physx
{

class PxCudaContextManager;
class PxCudaContextManagerDesc;
class PxErrorCallback;

bool isVulkanBackendAvailable();
PxCudaContextManager* createVulkanCudaContextManager(
	const PxCudaContextManagerDesc& desc,
	PxErrorCallback& errorCallback,
	bool launchSynchronous);
void addVulkanBackendRef(PxCudaContextManager* mgr);

} // namespace physx

#endif

#endif
