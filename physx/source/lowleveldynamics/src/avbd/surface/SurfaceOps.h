// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#ifndef DY_AVBD_SURFACE_OPS_H
#define DY_AVBD_SURFACE_OPS_H
#if defined(__CUDACC__)
#define AVBD_SHEET_FN __device__ inline
#else
#define AVBD_SHEET_FN inline
#endif

namespace physx {
#if defined(__CUDACC__)
template<class T>
AVBD_SHEET_FN T surfaceAdd(T* p,T count) { return atomicAdd(p,count); }
AVBD_SHEET_FN PxU32 surfaceExchange(PxU32* p,PxU32 v) { return atomicExch(p,v); }
AVBD_SHEET_FN PxU32 surfaceFirstBit(PxU32 mask) { return __ffs(mask)-1; }
AVBD_SHEET_FN PxU32 surfaceBitCount(PxU32 mask) { return __popc(mask); }
#else
inline PxU32 surfaceAdd(PxU32* p,PxU32 count)
{
    return PxU32(PxAtomicAdd(reinterpret_cast<volatile PxI32*>(p),PxI32(count)))-count;
}
inline unsigned long long surfaceAdd(unsigned long long* p,unsigned long long count)
{
    auto ptr=reinterpret_cast<volatile PxI64*>(p);
    return static_cast<unsigned long long>(PxAtomicAdd(ptr,PxI64(count)))-count;
}
inline PxU32 surfaceExchange(PxU32* p,PxU32 v)
{
    return PxU32(PxAtomicExchange(reinterpret_cast<volatile PxI32*>(p),PxI32(v)));
}
inline PxU32 surfaceFirstBit(PxU32 mask) { return PxLowestSetBit(mask); }
inline PxU32 surfaceBitCount(PxU32 mask) { return PxBitCount(mask); }
#endif
}

#endif // DY_AVBD_SURFACE_OPS_H
