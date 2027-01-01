// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Apple Metal 3 PxCudaContext / PxCudaContextManager implementation for running
// PhysXGpu Slang compute kernels on macOS with Unified Memory Architecture (UMA)
// zero-copy host/device sharing.

#ifndef PXG_METAL_CUDA_CONTEXT_H
#define PXG_METAL_CUDA_CONTEXT_H

#include "foundation/PxPreprocessor.h"

#if PX_SUPPORT_GPU_PHYSX

namespace physx
{
class PxCudaContextManager;
class PxCudaContextManagerDesc;
class PxErrorCallback;

#if defined(PX_PHYSX_METAL) && PX_OSX

bool isMetalBackendAvailable();

PxCudaContextManager* createMetalCudaContextManager(
	const PxCudaContextManagerDesc& desc,
	PxErrorCallback& errorCallback,
	bool launchSynchronous);

void addMetalBackendRef(PxCudaContextManager* mgr);

#else

inline bool isMetalBackendAvailable() { return false; }

inline PxCudaContextManager* createMetalCudaContextManager(
	const PxCudaContextManagerDesc&,
	PxErrorCallback&,
	bool)
{
	return NULL;
}

inline void addMetalBackendRef(PxCudaContextManager*) {}

#endif // PX_PHYSX_METAL && PX_OSX

} // namespace physx

#endif // PX_SUPPORT_GPU_PHYSX

#endif // PXG_METAL_CUDA_CONTEXT_H
