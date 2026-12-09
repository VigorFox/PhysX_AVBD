// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PX_CUDA_COMPAT_VECTOR_TYPES_H
#define PX_CUDA_COMPAT_VECTOR_TYPES_H

#ifndef __VECTOR_TYPES_H__
#define __VECTOR_TYPES_H__
#endif

// Portable host-only fallback for CUDA <vector_types.h> when compiling
// PhysXGpu without a CUDA Toolkit (PX_PHYSX_GPU_SLANG=ON, PX_GENERATE_GPU_PROJECTS=OFF).

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __inline__
#define __inline__ inline
#endif
#ifndef __constant__
#define __constant__ static
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __align__
#define __align__(n) alignas(n)
#endif
#ifndef __builtin_align__
#define __builtin_align__(n) alignas(n)
#endif

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

#if !defined(__CUDACC__)
#define PXG_VEC_ALIGN(n) alignas(n)

struct PXG_VEC_ALIGN(1) char1 { signed char x; };
struct PXG_VEC_ALIGN(2) char2 { signed char x, y; };
struct char3 { signed char x, y, z; };
struct PXG_VEC_ALIGN(4) char4 { signed char x, y, z, w; };

struct PXG_VEC_ALIGN(1) uchar1 { unsigned char x; };
struct PXG_VEC_ALIGN(2) uchar2 { unsigned char x, y; };
struct uchar3 { unsigned char x, y, z; };
struct PXG_VEC_ALIGN(4) uchar4 { unsigned char x, y, z, w; };

struct PXG_VEC_ALIGN(2) short1 { short x; };
struct PXG_VEC_ALIGN(4) short2 { short x, y; };
struct short3 { short x, y, z; };
struct PXG_VEC_ALIGN(8) short4 { short x, y, z, w; };

struct PXG_VEC_ALIGN(2) ushort1 { unsigned short x; };
struct PXG_VEC_ALIGN(4) ushort2 { unsigned short x, y; };
struct ushort3 { unsigned short x, y, z; };
struct PXG_VEC_ALIGN(8) ushort4 { unsigned short x, y, z, w; };

struct PXG_VEC_ALIGN(4) int1 { int x; };
struct PXG_VEC_ALIGN(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct PXG_VEC_ALIGN(16) int4 { int x, y, z, w; };

struct PXG_VEC_ALIGN(4) uint1 { unsigned int x; };
struct PXG_VEC_ALIGN(8) uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct PXG_VEC_ALIGN(16) uint4 { unsigned int x, y, z, w; };

struct PXG_VEC_ALIGN(8) longlong1 { long long x; };
struct PXG_VEC_ALIGN(16) longlong2 { long long x, y; };
struct PXG_VEC_ALIGN(8) ulonglong1 { unsigned long long x; };
struct PXG_VEC_ALIGN(16) ulonglong2 { unsigned long long x, y; };

struct PXG_VEC_ALIGN(4) float1 { float x; };
struct PXG_VEC_ALIGN(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct PXG_VEC_ALIGN(16) float4 { float x, y, z, w; };

struct PXG_VEC_ALIGN(8) double1 { double x; };
struct PXG_VEC_ALIGN(16) double2 { double x, y; };
struct double3 { double x, y, z; };
struct PXG_VEC_ALIGN(16) double4 { double x, y, z, w; };

#undef PXG_VEC_ALIGN

struct dim3
{
	unsigned int x, y, z;
	dim3(unsigned int vx = 1u, unsigned int vy = 1u, unsigned int vz = 1u) : x(vx), y(vy), z(vz) {}
	dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
	operator uint3() const
	{
		uint3 r = { x, y, z };
		return r;
	}
};

inline void __syncwarp(unsigned int = 0xffffffffu) {}
#endif // !__CUDACC__

#endif // PX_CUDA_COMPAT_VECTOR_TYPES_H
