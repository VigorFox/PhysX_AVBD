// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Portable CUDA driver API.
//
// The PhysX GPU libraries used to `#include <cuda.h>` and link `cuda.lib`,
// which made the CUDA Toolkit a build-time dependency. This header declares
// the same entry points as function pointers resolved from the installed
// driver at runtime (`nvcuda.dll` / `libcuda.so`), so the SDK builds and
// links without the CUDA Toolkit.
//
// Every `cu*` call in host code keeps its source spelling through the
// `#define` shims at the bottom. Device code never includes this header.

#ifndef PX_CUDA_DRIVER_API_H
#define PX_CUDA_DRIVER_API_H

#include "foundation/PxPreprocessor.h"

#if PX_SUPPORT_GPU_PHYSX

#include "PxCudaTypes.h"
#include "foundation/PxSimpleTypes.h"

// Transitional: a few TUs still include cuda.h transitively. Only define the
// portable layer when the real driver API is absent.
#ifndef CUDA_VERSION

// ---------------------------------------------------------------------------
// CUresult and the error codes the SDK tests for.

typedef int CUresult;

#define CUDA_SUCCESS 0
#define CUDA_ERROR_INVALID_VALUE 1
#define CUDA_ERROR_OUT_OF_MEMORY 2
#define CUDA_ERROR_NOT_INITIALIZED 3
#define CUDA_ERROR_DEINITIALIZED 4
#define CUDA_ERROR_INVALID_CONTEXT 201
#define CUDA_ERROR_NO_BINARY_FOR_GPU 209
#define CUDA_ERROR_NOT_READY 600
#define CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES 701
#define CUDA_ERROR_UNKNOWN 999

// Context creation flags.
#define CU_CTX_SCHED_AUTO 0x00
#define CU_CTX_SCHED_SPIN 0x01
#define CU_CTX_SCHED_YIELD 0x02
#define CU_CTX_SCHED_BLOCKING_SYNC 0x04
#define CU_CTX_MAP_HOST 0x08

// Host allocation flags (PxCudaTypes.h already declares these when cuda.h is
// absent; guard so both include orders work).
#ifndef CU_MEMHOSTALLOC_PORTABLE
#define CU_MEMHOSTALLOC_PORTABLE 0x01
#endif
#ifndef CU_MEMHOSTALLOC_DEVICEMAP
#define CU_MEMHOSTALLOC_DEVICEMAP 0x02
#endif
#ifndef CU_MEMHOSTALLOC_WRITECOMBINED
#define CU_MEMHOSTALLOC_WRITECOMBINED 0x04
#endif

// The lowercase spellings used by PhysX host code are declared locally where
// needed; do not #define them here (they shadow local constants).

// Calling convention used by the driver entry points.
#if PX_WINDOWS_FAMILY
#define CUDAAPI __stdcall
#else
#define CUDAAPI
#endif

// Context creation flags (continued).
#define CU_CTX_LMEM_RESIZE_TO_MAX 0x10

// Stream / event flags.
#define CU_STREAM_DEFAULT 0x00
#define CU_STREAM_NON_BLOCKING 0x01
#define CU_EVENT_DEFAULT 0x00
#define CU_EVENT_BLOCKING_SYNC 0x01
#define CU_EVENT_DISABLE_TIMING 0x02

// JIT options (only ever passed as zero-option loads by the SDK).
typedef int CUjit_option;

// Texture / array handles. The SDK only stores and passes them; the driver
// entry points that consume them stay in the CUDA backend.
typedef struct CUarray_st* CUarray;
typedef struct CUtexref_st* CUtexRef;
typedef unsigned long long CUtexObject;

// CUDA Graph handles and stream capture mode.
typedef struct CUgraph_st* CUgraph;
typedef struct CUgraphExec_st* CUgraphExec;

typedef enum CUstreamCaptureMode_enum
{
	CU_STREAM_CAPTURE_MODE_GLOBAL = 0,
	CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
	CU_STREAM_CAPTURE_MODE_RELAXED = 2
} CUstreamCaptureMode;

// Array element formats used by PxgGeometryManager.
typedef enum CUarray_format_enum
{
	CU_AD_FORMAT_UNSIGNED_INT8 = 0x01,
	CU_AD_FORMAT_UNSIGNED_INT16 = 0x02,
	CU_AD_FORMAT_UNSIGNED_INT32 = 0x03,
	CU_AD_FORMAT_SIGNED_INT8 = 0x08,
	CU_AD_FORMAT_SIGNED_INT16 = 0x09,
	CU_AD_FORMAT_SIGNED_INT32 = 0x0a,
	CU_AD_FORMAT_HALF = 0x10,
	CU_AD_FORMAT_FLOAT = 0x20
} CUarray_format;

// CUDA 13 context creation parameters. The SDK passes NULL.
struct CUctxCreateParams;

// 3D array descriptor (PxgGeometryManager).
typedef struct CUDA_ARRAY3D_DESCRIPTOR_st
{
	size_t Width;
	size_t Height;
	size_t Depth;
	CUarray_format Format;
	unsigned int NumChannels;
	unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR;

typedef enum CUmemorytype_enum
{
	CU_MEMORYTYPE_HOST = 0x01,
	CU_MEMORYTYPE_DEVICE = 0x02,
	CU_MEMORYTYPE_ARRAY = 0x03,
	CU_MEMORYTYPE_UNIFIED = 0x04
} CUmemorytype;

typedef struct CUDA_MEMCPY3D_st
{
	size_t srcXInBytes;
	size_t srcY;
	size_t srcZ;
	size_t srcLOD;
	CUmemorytype srcMemoryType;
	const void* srcHost;
	CUdeviceptr srcDevice;
	CUarray srcArray;
	void* reserved0;
	size_t srcPitch;
	size_t srcHeight;

	size_t dstXInBytes;
	size_t dstY;
	size_t dstZ;
	size_t dstLOD;
	CUmemorytype dstMemoryType;
	void* dstHost;
	CUdeviceptr dstDevice;
	CUarray dstArray;
	void* reserved1;
	size_t dstPitch;
	size_t dstHeight;

	size_t WidthInBytes;
	size_t Height;
	size_t Depth;
} CUDA_MEMCPY3D;

// Texture object creation (PxgGeometryManager). Only the members the SDK
// populates are declared; the driver reads the full struct, so the trailing
// reserved space keeps the size correct.
typedef enum CUresourcetype_enum
{
	CU_RESOURCE_TYPE_ARRAY = 0x01,
	CU_RESOURCE_TYPE_MIPMAPPED_ARRAY = 0x02,
	CU_RESOURCE_TYPE_LINEAR = 0x03,
	CU_RESOURCE_TYPE_PITCH2D = 0x04
} CUresourcetype;

typedef struct CUDA_RESOURCE_DESC_st
{
	CUresourcetype resType;
	union
	{
		struct { CUarray hArray; } array;
		struct { unsigned int devPtr; CUarray_format format; unsigned int numChannels; size_t width; size_t height; size_t pitchInBytes; } linear;
		int reserved[32];
	} res;
	unsigned int flags;
} CUDA_RESOURCE_DESC;

typedef enum CUaddress_mode_enum
{
	CU_TR_ADDRESS_MODE_WRAP = 0x00,
	CU_TR_ADDRESS_MODE_CLAMP = 0x01,
	CU_TR_ADDRESS_MODE_MIRROR = 0x02,
	CU_TR_ADDRESS_MODE_BORDER = 0x03
} CUaddress_mode;

typedef enum CUfilter_mode_enum
{
	CU_TR_FILTER_MODE_POINT = 0x00,
	CU_TR_FILTER_MODE_LINEAR = 0x01
} CUfilter_mode;

typedef struct CUDA_TEXTURE_DESC_st
{
	CUaddress_mode addressMode[3];
	CUfilter_mode filterMode;
	unsigned int flags;
	unsigned int maxAnisotropy;
	CUfilter_mode mipmapFilterMode;
	float mipmapLevelBias;
	float minMipmapLevelClamp;
	float maxMipmapLevelClamp;
	float borderColor[4];
	int reserved[12];
} CUDA_TEXTURE_DESC;

typedef enum CUdevice_attribute_enum
{
	CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
	CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13,
	CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
	CU_DEVICE_ATTRIBUTE_INTEGRATED = 18,
	CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19,
	CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
	CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
	CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
	CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
	CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
	CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 95
} CUdevice_attribute;

typedef enum CUfunction_attribute_enum
{
	CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
	CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
} CUfunction_attribute;

// ---------------------------------------------------------------------------
// Runtime-resolved entry points.

namespace physx
{

struct PxGpuDriverApi
{
	// Device / context
	CUresult (*cuInit)(unsigned int);
	CUresult (*cuDriverGetVersion)(int*);
	CUresult (*cuDeviceGet)(CUdevice*, int);
	CUresult (*cuDeviceGetName)(char*, int, CUdevice);
	CUresult (*cuDeviceGetAttribute)(int*, CUdevice_attribute, CUdevice);
	CUresult (*cuDeviceTotalMem)(size_t*, CUdevice);
	CUresult (*cuCtxCreate)(CUcontext*, CUctxCreateParams*, unsigned int, CUdevice);
	CUresult (*cuCtxDestroy)(CUcontext);
	CUresult (*cuCtxGetDevice)(CUdevice*);
	CUresult (*cuCtxGetStreamPriorityRange)(int*, int*);
	CUresult (*cuCtxPushCurrent)(CUcontext);
	CUresult (*cuCtxPopCurrent)(CUcontext*);
	CUresult (*cuCtxSynchronize)();

	// Memory
	CUresult (*cuMemAlloc)(CUdeviceptr*, size_t);
	CUresult (*cuMemFree)(CUdeviceptr);
	CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int);
	CUresult (*cuMemFreeHost)(void*);
	CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr*, void*, unsigned int);
	CUresult (*cuMemGetInfo)(size_t*, size_t*);

	// Modules
	CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
	CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
	CUresult (*cuModuleGetGlobal)(CUdeviceptr*, size_t*, CUmodule, const char*);
	CUresult (*cuModuleUnload)(CUmodule);

	// Streams / events
	CUresult (*cuStreamCreate)(CUstream*, unsigned int);
	CUresult (*cuStreamCreateWithPriority)(CUstream*, unsigned int, int);
	CUresult (*cuStreamDestroy)(CUstream);
	CUresult (*cuStreamSynchronize)(CUstream);
	CUresult (*cuStreamQuery)(CUstream);
	CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
	CUresult (*cuEventCreate)(CUevent*, unsigned int);
	CUresult (*cuEventDestroy)(CUevent);
	CUresult (*cuEventQuery)(CUevent);
	CUresult (*cuEventRecord)(CUevent, CUstream);
	CUresult (*cuEventSynchronize)(CUevent);

	// Launches
	CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
		unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**);
	CUresult (*cuFuncGetAttribute)(int*, CUfunction_attribute, CUfunction);
	CUresult (*cuFuncSetAttribute)(CUfunction, CUfunction_attribute, int);
	CUresult (*cuGetErrorString)(CUresult, const char**);
	CUresult (*cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
		unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**);
	CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int*, CUfunction, int, size_t);

	// Copies / sets
	CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
	CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
	CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
	CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
	CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
	CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
	CUresult (*cuMemcpyPeerAsync)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream);
	CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
	CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
	CUresult (*cuMemsetD16)(CUdeviceptr, unsigned short, size_t);
	CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
	CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);

	// Texture / array interop (PxgGeometryManager).
	CUresult (*cuArray3DCreate)(CUarray*, const CUDA_ARRAY3D_DESCRIPTOR*);
	CUresult (*cuArrayDestroy)(CUarray);
	CUresult (*cuTexObjectCreate)(CUtexObject*, const void*, const void*, const void*);
	CUresult (*cuTexObjectDestroy)(CUtexObject);
	CUresult (*cuMemcpy3DAsync)(const CUDA_MEMCPY3D*, CUstream);

	// Optional CUDA Graph API (resolved when driver supports it).
	CUresult (*cuStreamBeginCapture)(CUstream, CUstreamCaptureMode);
	CUresult (*cuStreamEndCapture)(CUstream, CUgraph*);
	CUresult (*cuGraphInstantiate)(CUgraphExec*, CUgraph, unsigned long long);
	CUresult (*cuGraphDestroy)(CUgraph);
	CUresult (*cuGraphExecDestroy)(CUgraphExec);
	CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);

	bool loaded;
	bool available;

	// Resolves every entry point from the installed driver. Idempotent.
	static PxGpuDriverApi& get();

private:
	PxGpuDriverApi();
	PxGpuDriverApi(const PxGpuDriverApi&);
	PxGpuDriverApi& operator=(const PxGpuDriverApi&);
};

} // namespace physx

// Source-compatibility shims: host code keeps calling cuXxx(...).
// Opt-in per translation unit (PX_USE_PORTABLE_CUDA_DRIVER) so a TU that also
// includes cuda.h is not poisoned by the macros. nvcc pre-includes cuda.h, so
// the shims are compiled out of device TUs entirely.
#if defined(PX_USE_PORTABLE_CUDA_DRIVER) && !defined(__CUDACC__)
#define cuInit physx::PxGpuDriverApi::get().cuInit
#define cuDriverGetVersion physx::PxGpuDriverApi::get().cuDriverGetVersion
#define cuDeviceGet physx::PxGpuDriverApi::get().cuDeviceGet
#define cuDeviceGetName physx::PxGpuDriverApi::get().cuDeviceGetName
#define cuDeviceGetAttribute physx::PxGpuDriverApi::get().cuDeviceGetAttribute
#define cuDeviceTotalMem physx::PxGpuDriverApi::get().cuDeviceTotalMem
#define cuCtxCreate physx::PxGpuDriverApi::get().cuCtxCreate
#define cuCtxDestroy physx::PxGpuDriverApi::get().cuCtxDestroy
#define cuCtxGetDevice physx::PxGpuDriverApi::get().cuCtxGetDevice
#define cuCtxGetStreamPriorityRange physx::PxGpuDriverApi::get().cuCtxGetStreamPriorityRange
#define cuCtxPushCurrent physx::PxGpuDriverApi::get().cuCtxPushCurrent
#define cuCtxPopCurrent physx::PxGpuDriverApi::get().cuCtxPopCurrent
#define cuCtxSynchronize physx::PxGpuDriverApi::get().cuCtxSynchronize
#define cuMemAlloc physx::PxGpuDriverApi::get().cuMemAlloc
#define cuMemFree physx::PxGpuDriverApi::get().cuMemFree
#define cuMemHostAlloc physx::PxGpuDriverApi::get().cuMemHostAlloc
#define cuMemFreeHost physx::PxGpuDriverApi::get().cuMemFreeHost
#define cuMemHostGetDevicePointer physx::PxGpuDriverApi::get().cuMemHostGetDevicePointer
#define cuMemGetInfo physx::PxGpuDriverApi::get().cuMemGetInfo
#define cuModuleLoadDataEx physx::PxGpuDriverApi::get().cuModuleLoadDataEx
#define cuModuleGetFunction physx::PxGpuDriverApi::get().cuModuleGetFunction
#define cuModuleGetGlobal physx::PxGpuDriverApi::get().cuModuleGetGlobal
#define cuModuleUnload physx::PxGpuDriverApi::get().cuModuleUnload
#define cuStreamCreate physx::PxGpuDriverApi::get().cuStreamCreate
#define cuStreamCreateWithPriority physx::PxGpuDriverApi::get().cuStreamCreateWithPriority
#define cuStreamDestroy physx::PxGpuDriverApi::get().cuStreamDestroy
#define cuStreamSynchronize physx::PxGpuDriverApi::get().cuStreamSynchronize
#define cuStreamQuery physx::PxGpuDriverApi::get().cuStreamQuery
#define cuStreamWaitEvent physx::PxGpuDriverApi::get().cuStreamWaitEvent
#define cuEventCreate physx::PxGpuDriverApi::get().cuEventCreate
#define cuEventDestroy physx::PxGpuDriverApi::get().cuEventDestroy
#define cuEventQuery physx::PxGpuDriverApi::get().cuEventQuery
#define cuEventRecord physx::PxGpuDriverApi::get().cuEventRecord
#define cuEventSynchronize physx::PxGpuDriverApi::get().cuEventSynchronize
#define cuLaunchKernel physx::PxGpuDriverApi::get().cuLaunchKernel
#define cuFuncGetAttribute physx::PxGpuDriverApi::get().cuFuncGetAttribute
#define cuFuncSetAttribute physx::PxGpuDriverApi::get().cuFuncSetAttribute
#define cuGetErrorString physx::PxGpuDriverApi::get().cuGetErrorString
#define cuLaunchCooperativeKernel physx::PxGpuDriverApi::get().cuLaunchCooperativeKernel
#define cuOccupancyMaxActiveBlocksPerMultiprocessor \
	physx::PxGpuDriverApi::get().cuOccupancyMaxActiveBlocksPerMultiprocessor
#define cuMemcpyDtoH physx::PxGpuDriverApi::get().cuMemcpyDtoH
#define cuMemcpyDtoHAsync physx::PxGpuDriverApi::get().cuMemcpyDtoHAsync
#define cuMemcpyHtoD physx::PxGpuDriverApi::get().cuMemcpyHtoD
#define cuMemcpyHtoDAsync physx::PxGpuDriverApi::get().cuMemcpyHtoDAsync
#define cuMemcpyDtoD physx::PxGpuDriverApi::get().cuMemcpyDtoD
#define cuMemcpyDtoDAsync physx::PxGpuDriverApi::get().cuMemcpyDtoDAsync
#define cuMemcpyPeerAsync physx::PxGpuDriverApi::get().cuMemcpyPeerAsync
#define cuMemsetD8 physx::PxGpuDriverApi::get().cuMemsetD8
#define cuMemsetD8Async physx::PxGpuDriverApi::get().cuMemsetD8Async
#define cuMemsetD16 physx::PxGpuDriverApi::get().cuMemsetD16
#define cuMemsetD32 physx::PxGpuDriverApi::get().cuMemsetD32
#define cuMemsetD32Async physx::PxGpuDriverApi::get().cuMemsetD32Async
#define cuArrayDestroy physx::PxGpuDriverApi::get().cuArrayDestroy
#define cuArray3DCreate physx::PxGpuDriverApi::get().cuArray3DCreate
#define cuTexObjectCreate physx::PxGpuDriverApi::get().cuTexObjectCreate
#define cuTexObjectDestroy physx::PxGpuDriverApi::get().cuTexObjectDestroy
#define cuMemcpy3DAsync physx::PxGpuDriverApi::get().cuMemcpy3DAsync
#define cuStreamBeginCapture physx::PxGpuDriverApi::get().cuStreamBeginCapture
#define cuStreamEndCapture physx::PxGpuDriverApi::get().cuStreamEndCapture
#define cuGraphInstantiate physx::PxGpuDriverApi::get().cuGraphInstantiate
#define cuGraphDestroy physx::PxGpuDriverApi::get().cuGraphDestroy
#define cuGraphExecDestroy physx::PxGpuDriverApi::get().cuGraphExecDestroy
#define cuGraphLaunch physx::PxGpuDriverApi::get().cuGraphLaunch
#endif // PX_USE_PORTABLE_CUDA_DRIVER

#endif // !CUDA_VERSION

#endif // PX_SUPPORT_GPU_PHYSX
#endif // PX_CUDA_DRIVER_API_H
