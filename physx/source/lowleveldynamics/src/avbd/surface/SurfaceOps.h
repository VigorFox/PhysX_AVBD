#pragma once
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
