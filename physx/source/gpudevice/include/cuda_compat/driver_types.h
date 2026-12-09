// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PX_CUDA_COMPAT_DRIVER_TYPES_H
#define PX_CUDA_COMPAT_DRIVER_TYPES_H

#ifndef __DRIVER_TYPES_H__
#define __DRIVER_TYPES_H__
#endif

#include "vector_types.h"

#if !defined(CUDARTAPI)
#if defined(_WIN32)
#define CUDARTAPI __stdcall
#else
#define CUDARTAPI
#endif
#endif

enum cudaError
{
	cudaSuccess = 0
};
typedef enum cudaError cudaError_t;

enum cudaChannelFormatKind
{
	cudaChannelFormatKindSigned = 0,
	cudaChannelFormatKindUnsigned = 1,
	cudaChannelFormatKindFloat = 2,
	cudaChannelFormatKindNone = 3
};

struct cudaChannelFormatDesc
{
	int x;
	int y;
	int z;
	int w;
	enum cudaChannelFormatKind f;
};

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;

inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

#endif // PX_CUDA_COMPAT_DRIVER_TYPES_H
