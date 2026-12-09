// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PX_CUDA_COMPAT_VECTOR_FUNCTIONS_H
#define PX_CUDA_COMPAT_VECTOR_FUNCTIONS_H

#ifndef __VECTOR_FUNCTIONS_H__
#define __VECTOR_FUNCTIONS_H__
#endif

#include "vector_types.h"

inline char1 make_char1(signed char x) { char1 r = { x }; return r; }
inline char2 make_char2(signed char x, signed char y) { char2 r = { x, y }; return r; }
inline char3 make_char3(signed char x, signed char y, signed char z) { char3 r = { x, y, z }; return r; }
inline char4 make_char4(signed char x, signed char y, signed char z, signed char w) { char4 r = { x, y, z, w }; return r; }

inline uchar1 make_uchar1(unsigned char x) { uchar1 r = { x }; return r; }
inline uchar2 make_uchar2(unsigned char x, unsigned char y) { uchar2 r = { x, y }; return r; }
inline uchar3 make_uchar3(unsigned char x, unsigned char y, unsigned char z) { uchar3 r = { x, y, z }; return r; }
inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) { uchar4 r = { x, y, z, w }; return r; }

inline short1 make_short1(short x) { short1 r = { x }; return r; }
inline short2 make_short2(short x, short y) { short2 r = { x, y }; return r; }
inline short3 make_short3(short x, short y, short z) { short3 r = { x, y, z }; return r; }
inline short4 make_short4(short x, short y, short z, short w) { short4 r = { x, y, z, w }; return r; }

inline ushort1 make_ushort1(unsigned short x) { ushort1 r = { x }; return r; }
inline ushort2 make_ushort2(unsigned short x, unsigned short y) { ushort2 r = { x, y }; return r; }
inline ushort3 make_ushort3(unsigned short x, unsigned short y, unsigned short z) { ushort3 r = { x, y, z }; return r; }
inline ushort4 make_ushort4(unsigned short x, unsigned short y, unsigned short z, unsigned short w) { ushort4 r = { x, y, z, w }; return r; }

inline int1 make_int1(int x) { int1 r = { x }; return r; }
inline int2 make_int2(int x, int y) { int2 r = { x, y }; return r; }
inline int3 make_int3(int x, int y, int z) { int3 r = { x, y, z }; return r; }
inline int4 make_int4(int x, int y, int z, int w) { int4 r = { x, y, z, w }; return r; }

inline uint1 make_uint1(unsigned int x) { uint1 r = { x }; return r; }
inline uint2 make_uint2(unsigned int x, unsigned int y) { uint2 r = { x, y }; return r; }
inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { uint3 r = { x, y, z }; return r; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { uint4 r = { x, y, z, w }; return r; }

inline longlong1 make_longlong1(long long x) { longlong1 r = { x }; return r; }
inline longlong2 make_longlong2(long long x, long long y) { longlong2 r = { x, y }; return r; }
inline ulonglong1 make_ulonglong1(unsigned long long x) { ulonglong1 r = { x }; return r; }
inline ulonglong2 make_ulonglong2(unsigned long long x, unsigned long long y) { ulonglong2 r = { x, y }; return r; }

inline float1 make_float1(float x) { float1 r = { x }; return r; }
inline float2 make_float2(float x, float y) { float2 r = { x, y }; return r; }
inline float3 make_float3(float x, float y, float z) { float3 r = { x, y, z }; return r; }
inline float4 make_float4(float x, float y, float z, float w) { float4 r = { x, y, z, w }; return r; }

inline double1 make_double1(double x) { double1 r = { x }; return r; }
inline double2 make_double2(double x, double y) { double2 r = { x, y }; return r; }
inline double3 make_double3(double x, double y, double z) { double3 r = { x, y, z }; return r; }
inline double4 make_double4(double x, double y, double z, double w) { double4 r = { x, y, z, w }; return r; }

#endif // PX_CUDA_COMPAT_VECTOR_FUNCTIONS_H
