// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Runtime resolution of the CUDA driver API. See PxCudaDriverApi.h.
//
// The SDK no longer links `cuda.lib`; every entry point is resolved from the
// installed driver. CUDA 13 renamed several symbols (`cuCtxCreate_v4`,
// `cuMemAlloc_v2`, ...), so each lookup tries the versioned name first.

#include "cudamanager/PxCudaDriverApi.h"

#if PX_SUPPORT_GPU_PHYSX

// The header #defines every cuXxx to PxGpuDriverApi::get().cuXxx for call
// sites. Inside this file the constructor must assign the members directly,
// otherwise get() re-enters its own static initialization and deadlocks.
#undef cuInit
#undef cuDriverGetVersion
#undef cuDeviceGet
#undef cuDeviceGetName
#undef cuDeviceGetAttribute
#undef cuDeviceTotalMem
#undef cuCtxCreate
#undef cuCtxDestroy
#undef cuCtxGetDevice
#undef cuCtxGetStreamPriorityRange
#undef cuCtxPushCurrent
#undef cuCtxPopCurrent
#undef cuCtxSynchronize
#undef cuMemAlloc
#undef cuMemFree
#undef cuMemHostAlloc
#undef cuMemFreeHost
#undef cuMemHostGetDevicePointer
#undef cuMemGetInfo
#undef cuModuleLoadDataEx
#undef cuModuleGetFunction
#undef cuModuleGetGlobal
#undef cuModuleUnload
#undef cuStreamCreate
#undef cuStreamCreateWithPriority
#undef cuStreamDestroy
#undef cuStreamSynchronize
#undef cuStreamQuery
#undef cuStreamWaitEvent
#undef cuEventCreate
#undef cuEventDestroy
#undef cuEventQuery
#undef cuEventRecord
#undef cuEventSynchronize
#undef cuLaunchKernel
#undef cuFuncGetAttribute
#undef cuFuncSetAttribute
#undef cuGetErrorString
#undef cuLaunchCooperativeKernel
#undef cuOccupancyMaxActiveBlocksPerMultiprocessor
#undef cuMemcpyDtoH
#undef cuMemcpyDtoHAsync
#undef cuMemcpyHtoD
#undef cuMemcpyHtoDAsync
#undef cuMemcpyDtoD
#undef cuMemcpyDtoDAsync
#undef cuMemcpyPeerAsync
#undef cuMemsetD8
#undef cuMemsetD8Async
#undef cuMemsetD16
#undef cuMemsetD32
#undef cuMemsetD32Async
#undef cuArrayDestroy
#undef cuArray3DCreate
#undef cuTexObjectCreate
#undef cuTexObjectDestroy
#undef cuMemcpy3DAsync
#undef cuStreamBeginCapture
#undef cuStreamEndCapture
#undef cuGraphInstantiate
#undef cuGraphDestroy
#undef cuGraphExecDestroy
#undef cuGraphLaunch

#include "foundation/PxErrorCallback.h"
#include "foundation/PxMemory.h"
#include "foundation/PxString.h"

#if PX_WINDOWS_FAMILY
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace physx
{

namespace
{
void* gDriverHandle = NULL;

void* openDriver()
{
#if PX_WINDOWS_FAMILY
	return (void*)::LoadLibraryA("nvcuda.dll");
#elif PX_EMSCRIPTEN || PX_OSX
	return NULL;
#else
	void* handle = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
	if (!handle)
		handle = ::dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
	return handle;
#endif
}

void* findSymbol(void* handle, const char* name)
{
	if (!handle || !name)
		return NULL;
#if PX_WINDOWS_FAMILY
	return (void*)::GetProcAddress((HMODULE)handle, name);
#else
	return ::dlsym(handle, name);
#endif
}

// Resolves `name`, falling back to `alt` when the versioned symbol is absent.
template <class Fn>
bool resolve(Fn& fn, const char* name, const char* alt = NULL)
{
	fn = reinterpret_cast<Fn>(findSymbol(gDriverHandle, name));
	if (!fn && alt)
		fn = reinterpret_cast<Fn>(findSymbol(gDriverHandle, alt));
	return fn != NULL;
}

} // namespace

PxGpuDriverApi::PxGpuDriverApi()
	: loaded(false), available(false)
{
	PxMemZero(this, sizeof(PxGpuDriverApi));

	gDriverHandle = openDriver();
	if (!gDriverHandle)
		return;

	bool ok = true;
	ok &= resolve(cuInit, "cuInit");
	ok &= resolve(cuDriverGetVersion, "cuDriverGetVersion");
	ok &= resolve(cuDeviceGet, "cuDeviceGet");
	ok &= resolve(cuDeviceGetName, "cuDeviceGetName");
	ok &= resolve(cuDeviceGetAttribute, "cuDeviceGetAttribute");
	ok &= resolve(cuDeviceTotalMem, "cuDeviceTotalMem_v2", "cuDeviceTotalMem");
	ok &= resolve(cuCtxCreate, "cuCtxCreate_v4", "cuCtxCreate_v2");
	ok &= resolve(cuCtxDestroy, "cuCtxDestroy_v2", "cuCtxDestroy");
	ok &= resolve(cuCtxGetDevice, "cuCtxGetDevice");
	ok &= resolve(cuCtxGetStreamPriorityRange, "cuCtxGetStreamPriorityRange");
	ok &= resolve(cuCtxPushCurrent, "cuCtxPushCurrent_v2", "cuCtxPushCurrent");
	ok &= resolve(cuCtxPopCurrent, "cuCtxPopCurrent_v2", "cuCtxPopCurrent");
	ok &= resolve(cuCtxSynchronize, "cuCtxSynchronize");

	ok &= resolve(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc");
	ok &= resolve(cuMemFree, "cuMemFree_v2", "cuMemFree");
	ok &= resolve(cuMemHostAlloc, "cuMemHostAlloc");
	ok &= resolve(cuMemFreeHost, "cuMemFreeHost");
	ok &= resolve(cuMemHostGetDevicePointer, "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer");
	ok &= resolve(cuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo");

	ok &= resolve(cuModuleLoadDataEx, "cuModuleLoadDataEx");
	ok &= resolve(cuModuleGetFunction, "cuModuleGetFunction");
	ok &= resolve(cuModuleGetGlobal, "cuModuleGetGlobal_v2", "cuModuleGetGlobal");
	ok &= resolve(cuModuleUnload, "cuModuleUnload");

	ok &= resolve(cuStreamCreate, "cuStreamCreate");
	ok &= resolve(cuStreamCreateWithPriority, "cuStreamCreateWithPriority");
	ok &= resolve(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
	ok &= resolve(cuStreamSynchronize, "cuStreamSynchronize");
	ok &= resolve(cuStreamQuery, "cuStreamQuery");
	ok &= resolve(cuStreamWaitEvent, "cuStreamWaitEvent");
	ok &= resolve(cuEventCreate, "cuEventCreate");
	ok &= resolve(cuEventDestroy, "cuEventDestroy_v2", "cuEventDestroy");
	ok &= resolve(cuEventQuery, "cuEventQuery");
	ok &= resolve(cuEventRecord, "cuEventRecord");
	ok &= resolve(cuEventSynchronize, "cuEventSynchronize");

	ok &= resolve(cuLaunchKernel, "cuLaunchKernel");
	ok &= resolve(cuFuncGetAttribute, "cuFuncGetAttribute");
	ok &= resolve(cuFuncSetAttribute, "cuFuncSetAttribute");
	ok &= resolve(cuGetErrorString, "cuGetErrorString");
	ok &= resolve(cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel");
	ok &= resolve(cuOccupancyMaxActiveBlocksPerMultiprocessor,
		"cuOccupancyMaxActiveBlocksPerMultiprocessor");

	ok &= resolve(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
	ok &= resolve(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
	ok &= resolve(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
	ok &= resolve(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
	ok &= resolve(cuMemcpyDtoD, "cuMemcpyDtoD_v2", "cuMemcpyDtoD");
	ok &= resolve(cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync");
	ok &= resolve(cuMemcpyPeerAsync, "cuMemcpyPeerAsync");
	ok &= resolve(cuMemsetD8, "cuMemsetD8_v2", "cuMemsetD8");
	ok &= resolve(cuMemsetD8Async, "cuMemsetD8Async");
	ok &= resolve(cuMemsetD16, "cuMemsetD16_v2", "cuMemsetD16");
	ok &= resolve(cuMemsetD32, "cuMemsetD32_v2", "cuMemsetD32");
	ok &= resolve(cuMemsetD32Async, "cuMemsetD32Async");
	ok &= resolve(cuArrayDestroy, "cuArrayDestroy");
	ok &= resolve(cuArray3DCreate, "cuArray3DCreate");
	ok &= resolve(cuTexObjectCreate, "cuTexObjectCreate");
	ok &= resolve(cuTexObjectDestroy, "cuTexObjectDestroy");
	ok &= resolve(cuMemcpy3DAsync, "cuMemcpy3DAsync_v2", "cuMemcpy3DAsync");

	// Optional CUDA Graph API (CUDA 11.4+ drivers).
	resolve(cuStreamBeginCapture, "cuStreamBeginCapture_v2");
	resolve(cuStreamEndCapture, "cuStreamEndCapture");
	resolve(cuGraphInstantiate, "cuGraphInstantiateWithFlags");
	resolve(cuGraphDestroy, "cuGraphDestroy");
	resolve(cuGraphExecDestroy, "cuGraphExecDestroy");
	resolve(cuGraphLaunch, "cuGraphLaunch");

	loaded = true;
	available = ok;
}

PxGpuDriverApi& PxGpuDriverApi::get()
{
	static PxGpuDriverApi instance;
	return instance;
}

} // namespace physx

#endif // PX_SUPPORT_GPU_PHYSX
