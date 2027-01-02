// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Portable device runtime for the PhysX GPU libraries.
//
// Every helper maps to a Slang builtin, so one source compiles to CUDA
// (`-target cuda`), SPIR-V (`-target spirv`) and DXIL (`-target dxil`).
// The CUDA reference in gpucommon/src/CUDA is the behavioural contract:
//   shuffle.cuh, atomic.cuh, reduction.cuh, utils.cuh, vector.cuh
//
// Mapping notes:
//   __shfl_sync(m, v, l)        -> WaveShuffle(v, l)
//   __shfl_xor_sync(m, v, k)    -> WaveShuffle(v, lane ^ k)
//   __shfl_up_sync(m, v, d)     -> WaveShuffle(v, lane - d)   (guarded)
//   __ballot_sync(m, p)         -> WaveActiveBallot(p).x
//   __any_sync / __all_sync     -> WaveActiveAnyTrue / WaveActiveAllTrue
//   __popc / __ffs / __clz      -> countbits / firstbitlow+1 / 31-firstbithigh
//   __syncthreads               -> GroupMemoryBarrierWithGroupSync
//   atomicAdd / atomicOr / ...  -> InterlockedAdd / InterlockedOr / ...

#ifndef PXG_SLANG_RUNTIME_H
#define PXG_SLANG_RUNTIME_H

static const uint PXG_LOG2_WARP_SIZE = 5u;
static const uint PXG_WARP_SIZE = 32u;
static const uint PXG_FULL_MASK = 0xffffffffu;
static const uint PXG_MAX_U32 = 0xffffffffu;

// WGSL has no 8- or 16-bit integers. Every shared layout that carries
// uint8_t/uint16_t is widened to 32 bits for the WebGPU target, and the host
// writes the widened mirror (see PxgWgsl* in PxgShapeManager.h). CUDA and
// SPIR-V keep the packed layout, so their ABI is unchanged.
#if defined(PXG_TARGET_WGSL) || defined(PXG_WEBGPU)
#define uint8_t uint
#define uint16_t uint
#define int8_t int
#define int16_t int
#endif

// ---------------------------------------------------------------------------
// PxVec3 / PxVec4 / PxQuat / PxMat33 / PxTransform mirrors.
// PxVec3 is 12 bytes with 4-byte alignment; keep scalar members so the Slang
// layout matches the host for every target.

struct PxgVec3 { float x; float y; float z; };
struct PxgVec4 { float x; float y; float z; float w; };
struct PxgQuat { float x; float y; float z; float w; };
struct PxgMat33 { PxgVec3 column0; PxgVec3 column1; PxgVec3 column2; };
struct PxgTransform { PxgQuat q; PxgVec3 p; };

PxgVec3 pxgVec3(float x, float y, float z) { PxgVec3 v; v.x = x; v.y = y; v.z = z; return v; }
PxgVec3 pxgVec3Zero() { return pxgVec3(0.0f, 0.0f, 0.0f); }
PxgVec3 pxgVec3One() { return pxgVec3(1.0f, 1.0f, 1.0f); }
PxgVec4 pxgVec4(float x, float y, float z, float w) { PxgVec4 v; v.x = x; v.y = y; v.z = z; v.w = w; return v; }

float pxgGet(PxgVec3 v, uint i) { return i == 0u ? v.x : (i == 1u ? v.y : v.z); }
void pxgSet(inout PxgVec3 v, uint i, float s) { if (i == 0u) v.x = s; else if (i == 1u) v.y = s; else v.z = s; }

PxgVec3 operator+(PxgVec3 a, PxgVec3 b) { return pxgVec3(a.x + b.x, a.y + b.y, a.z + b.z); }
PxgVec3 operator-(PxgVec3 a, PxgVec3 b) { return pxgVec3(a.x - b.x, a.y - b.y, a.z - b.z); }
PxgVec3 operator-(PxgVec3 a) { return pxgVec3(-a.x, -a.y, -a.z); }
PxgVec3 operator*(PxgVec3 a, float s) { return pxgVec3(a.x * s, a.y * s, a.z * s); }
PxgVec3 operator*(float s, PxgVec3 a) { return pxgVec3(a.x * s, a.y * s, a.z * s); }
PxgVec3 operator/(PxgVec3 a, float s) { return pxgVec3(a.x / s, a.y / s, a.z / s); }
void operator+=(inout PxgVec3 a, PxgVec3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
void operator-=(inout PxgVec3 a, PxgVec3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; }
void operator*=(inout PxgVec3 a, float s) { a.x *= s; a.y *= s; a.z *= s; }

// A plain "a.x*b.x + a.y*b.y + a.z*b.z" is contracted into a different FMA tree by each
// IHV's SPIR-V compiler, so two vendors disagree by ULPs on identical inputs. The SPIR-V
// Fma instruction is IEEE-754 exactly rounded, so an explicit fma chain makes the dot
// bit-identical everywhere while staying a single instruction per term on the GPU.
float pxgDot(PxgVec3 a, PxgVec3 b)
{
    return fma(a.x, b.x, fma(a.y, b.y, a.z * b.z));
}
PxgVec3 pxgCross(PxgVec3 a, PxgVec3 b)
{
    return pxgVec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
PxgVec3 pxgMul(PxgVec3 a, PxgVec3 b) { return pxgVec3(a.x * b.x, a.y * b.y, a.z * b.z); }
PxgVec3 pxgMaximum(PxgVec3 a, PxgVec3 b) { return pxgVec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }
PxgVec3 pxgMinimum(PxgVec3 a, PxgVec3 b) { return pxgVec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)); }
float pxgMagnitudeSquared(PxgVec3 v) { return v.x * v.x + v.y * v.y + v.z * v.z; }
float pxgMagnitude(PxgVec3 v) { return sqrt(pxgMagnitudeSquared(v)); }

// sqrt() is only required to be accurate to 2.5 ULP and some IHV compilers fold
// 1.0f/sqrt() into the low precision RSQ instruction, so two vendors can disagree by
// 1 ULP on an identical input. Seeding with rsqrt() and running one Newton-Raphson
// step converges both lowerings onto the correctly rounded reciprocal square root,
// which keeps the normalized result bit-identical across vendors.
float pxgRecipSqrtCorrectFromMagSq(float x)
{
    if (x > 1e-30f && x < 1e38f)
    {
        const float r0 = rsqrt(x);
        return r0 * (1.5f - 0.5f * (x * r0) * r0);
    }
    return 1.0f / sqrt(x);
}

float pxgRecipSqrtCorrect(PxgVec3 v)
{
    return pxgRecipSqrtCorrectFromMagSq(pxgMagnitudeSquared(v));
}

// PxVec3::normalizeSafe() / normalizeFast(): returns the magnitude, leaves zero
// alone. Note PxVec3::normalize() divides by the magnitude instead of
// multiplying by its reciprocal, so it is 1 ULP apart; use pxgNormalizeDivide
// where the reference calls normalize().
float pxgNormalize(inout PxgVec3 v)
{
    const float magSq = pxgMagnitudeSquared(v);
    const float mag = sqrt(magSq);
    if (mag != 0.0f)
    {
        const float inv = pxgRecipSqrtCorrectFromMagSq(magSq);
        v.x *= inv;
        v.y *= inv;
        v.z *= inv;
    }
    return mag;
}

PxgVec3 pxgNormalized(PxgVec3 v) { pxgNormalize(v); return v; }

// PxVec3::normalize(): divides by the magnitude.
float pxgNormalizeDivide(inout PxgVec3 v)
{
    const float magSq = pxgMagnitudeSquared(v);
    const float mag = sqrt(magSq);
    if (mag > 0.0f)
    {
        const float inv = pxgRecipSqrtCorrectFromMagSq(magSq);
        v.x *= inv;
        v.y *= inv;
        v.z *= inv;
    }
    return mag;
}

PxgVec3 pxgNormalizedDivide(PxgVec3 v) { pxgNormalizeDivide(v); return v; }

// ---------------------------------------------------------------------------
// PxQuat

PxgQuat pxgQuat(float x, float y, float z, float w) { PxgQuat q; q.x = x; q.y = y; q.z = z; q.w = w; return q; }

PxgQuat operator+(PxgQuat a, PxgQuat b) { return pxgQuat(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
PxgQuat operator-(PxgQuat a, PxgQuat b) { return pxgQuat(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
PxgQuat operator-(PxgQuat a) { return pxgQuat(-a.x, -a.y, -a.z, -a.w); }
PxgQuat operator*(PxgQuat a, float s) { return pxgQuat(a.x * s, a.y * s, a.z * s, a.w * s); }

PxgQuat operator*(PxgQuat a, PxgQuat b)
{
    return pxgQuat(
        a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z,
        a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
        a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

PxgQuat pxgQuatConjugate(PxgQuat q) { return pxgQuat(-q.x, -q.y, -q.z, q.w); }
float pxgQuatMagnitudeSquared(PxgQuat q) { return q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w; }

float pxgQuatNormalize(inout PxgQuat q)
{
    const float mag = sqrt(pxgQuatMagnitudeSquared(q));
    if (mag != 0.0f)
    {
        const float inv = 1.0f / mag;
        q.x *= inv;
        q.y *= inv;
        q.z *= inv;
        q.w *= inv;
    }
    return mag;
}

PxgVec3 pxgQuatRotate(PxgQuat q, PxgVec3 v)
{
    const float vx = 2.0f * v.x;
    const float vy = 2.0f * v.y;
    const float vz = 2.0f * v.z;
    const float w2 = q.w * q.w - 0.5f;
    // Explicit IEEE fma chains: the plain "a*x + b*y + c*z" form is contracted into a
    // different FMA tree by each IHV's SPIR-V compiler, which made the rotated lever arm
    // (and hence the friction effective mass) differ by ULPs between vendors.
    const float dot2 = fma(q.x, vx, fma(q.y, vy, q.z * vz));
    return pxgVec3(
        fma(vx, w2, fma(fma(q.y, vz, -(q.z * vy)), q.w, q.x * dot2)),
        fma(vy, w2, fma(fma(q.z, vx, -(q.x * vz)), q.w, q.y * dot2)),
        fma(vz, w2, fma(fma(q.x, vy, -(q.y * vx)), q.w, q.z * dot2)));
}

PxgVec3 pxgQuatRotateInv(PxgQuat q, PxgVec3 v)
{
    const float vx = 2.0f * v.x;
    const float vy = 2.0f * v.y;
    const float vz = 2.0f * v.z;
    const float w2 = q.w * q.w - 0.5f;
    const float dot2 = fma(q.x, vx, fma(q.y, vy, q.z * vz));
    return pxgVec3(
        fma(vx, w2, fma(-fma(q.y, vz, -(q.z * vy)), q.w, q.x * dot2)),
        fma(vy, w2, fma(-fma(q.z, vx, -(q.x * vz)), q.w, q.y * dot2)),
        fma(vz, w2, fma(-fma(q.x, vy, -(q.y * vx)), q.w, q.z * dot2)));
}

// ---------------------------------------------------------------------------
// Avbd-free PxMat33 mirror (column-major, matching PxMat33T).

PxgMat33 pxgMat33(PxgVec3 c0, PxgVec3 c1, PxgVec3 c2)
{
    PxgMat33 m;
    m.column0 = c0;
    m.column1 = c1;
    m.column2 = c2;
    return m;
}

PxgMat33 pxgMat33Identity()
{
    return pxgMat33(pxgVec3(1.0f, 0.0f, 0.0f), pxgVec3(0.0f, 1.0f, 0.0f), pxgVec3(0.0f, 0.0f, 1.0f));
}

PxgMat33 pxgMat33FromQuat(PxgQuat q)
{
    const float x = q.x, y = q.y, z = q.z, w = q.w;
    const float x2 = x + x, y2 = y + y, z2 = z + z;
    const float xx = x2 * x, yy = y2 * y, zz = z2 * z;
    const float xy = x2 * y, xz = x2 * z, xw = x2 * w;
    const float yz = y2 * z, yw = y2 * w, zw = z2 * w;
    // The off-diagonal terms are products added to products, i.e. FMA-contraction
    // candidates; evaluate them as explicit fma so every IHV rounds identically.
    return pxgMat33(
        pxgVec3(1.0f - yy - zz, fma(x2, y, z2 * w), fma(x2, z, -(y2 * w))),
        pxgVec3(fma(x2, y, -(z2 * w)), 1.0f - xx - zz, fma(y2, z, x2 * w)),
        pxgVec3(fma(x2, z, y2 * w), fma(y2, z, -(x2 * w)), 1.0f - xx - yy));
}

// Evaluated as an explicit IEEE fma chain. A plain "c0*v.x + c1*v.y + c2*v.z" is
// contracted into a different FMA tree by each IHV's SPIR-V compiler, which made
// intermediate inertia transforms (and hence the friction effective mass) differ by
// ULPs between vendors.
PxgVec3 pxgMat33Transform(PxgMat33 m, PxgVec3 v)
{
    return pxgVec3(
        fma(m.column0.x, v.x, fma(m.column1.x, v.y, m.column2.x * v.z)),
        fma(m.column0.y, v.x, fma(m.column1.y, v.y, m.column2.y * v.z)),
        fma(m.column0.z, v.x, fma(m.column1.z, v.y, m.column2.z * v.z)));
}

PxgMat33 pxgMat33Transpose(PxgMat33 m)
{
    return pxgMat33(
        pxgVec3(m.column0.x, m.column1.x, m.column2.x),
        pxgVec3(m.column0.y, m.column1.y, m.column2.y),
        pxgVec3(m.column0.z, m.column1.z, m.column2.z));
}

PxgMat33 pxgMat33Multiply(PxgMat33 a, PxgMat33 b)
{
    return pxgMat33(
        pxgMat33Transform(a, b.column0),
        pxgMat33Transform(a, b.column1),
        pxgMat33Transform(a, b.column2));
}

PxgVec3 pxgTransformPoint(PxgTransform t, PxgVec3 v) { return pxgQuatRotate(t.q, v) + t.p; }

// ---------------------------------------------------------------------------
// PxTypedBoundedData<T> mirror: { T* data; PxU32 stride; PxU32 count; }
// stride == 0 means sizeof(T).

struct PxgVec3BoundedData
{
#if PXG_WGSL
    uint data;
#else
    PxgVec3* data;
#endif
    uint stride;
    uint count;
};

// `PXG_WGSL` is supplied by the build (`-D PXG_WGSL=1`) for the WebGPU target.
// Defining it here as well makes every TU report E15400 "macro redefined", and
// Slang then reports the later `#if PXG_WGSL` blocks as undefined.

// A device pointer inside a shared struct. WGSL has no pointers, and Slang's
// WGSL backend lowers `T*` members to `ptr<, T>` (invalid WGSL), so the WebGPU
// target stores a 32-bit arena byte offset instead. CUDA and SPIR-V keep `T*`.
// Slang's preprocessor does not expand function-like macros in type position,
// so each struct spells the two variants out with `#if PXG_WGSL`.

// Wave-level memory barrier. WGSL compute has no wave barrier, and the
// workgroup barrier is at least as strong, so the WebGPU target uses it.
// Defined for every target: the SPIR-V/CUDA builds call it from the shared
// broadphase helpers.
#if PXG_WGSL
void pxgWaveBarrier() { GroupMemoryBarrierWithGroupSync(); }
void pxgStorageGroupBarrier()
{
    __intrinsic_asm "storageBarrier(); workgroupBarrier()";
}
#else
void pxgWaveBarrier() { AllMemoryBarrierWithWaveSync(); }
void pxgStorageGroupBarrier() { AllMemoryBarrierWithGroupSync(); }
uint pxgWgUniform(uint v) { return v; }
int pxgWgUniformI(int v) { return v; }
bool pxgWgUniformB(bool v) { return v; }
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// WGSL portable ABI: WGSL has no pointers, so every device pointer becomes a
// 32-bit byte offset into one `array<atomic<u32>>` storage buffer. `(T)word`
// is a *numeric* conversion in Slang's WGSL backend and silently corrupts the
// value, so every access goes through .load()/.store() and asfloat/asuint/asint.

RWStructuredBuffer<Atomic<uint>> gPxgArena;
RWStructuredBuffer<Atomic<uint>> gPxgArenaAtomic;
uint pxgScratchAtomicAddU(uint slot, uint v) { return gPxgArenaAtomic[slot].add(v); }
uint pxgScratchAtomicOrU(uint slot, uint v) { return gPxgArenaAtomic[slot].or(v); }
uint pxgScratchAtomicMaxU(uint slot, uint v) { return gPxgArenaAtomic[slot].max(v); }
uint pxgScratchLoadU(uint slot) { return gPxgArenaAtomic[slot].load(); }
void pxgScratchSetU(uint slot, uint v) { gPxgArenaAtomic[slot].store(v); }
uint pxgScratchAtomicExchangeU(uint slot, uint v) { return gPxgArenaAtomic[slot].exchange(v); }
uint pxgDiffuseContactCountSlot(uint particleSystems, uint particleSystemId, uint particleIndex)
{
    uint base = 1024u;
    for (uint s = 0u; s < particleSystemId; ++s)
        base += pxgArenaU(particleSystems + s * 608u + 128u);
    return base + particleIndex;
}

// WebGPU has no float atomics, so every float atomic is a u32 compare-exchange
// loop over the bit pattern. Naga rejects a `return` inside the retry loop (it
// emits a bare `return;` in a value-returning function), so the CAS is written
// as a trailing-return loop.
float pxgArenaAtomicAddF(uint w, float v)
{
    const uint word = w >> 2;
    uint old = gPxgArena[word].load();
    uint next = asuint(asfloat(old) + v);
    uint prev = gPxgArena[word].compareExchange(old, next);
    while (prev != old)
    {
        old = prev;
        next = asuint(asfloat(old) + v);
        prev = gPxgArena[word].compareExchange(old, next);
    }
    return asfloat(next);
}
void pxgArenaAtomicAddF3(uint w, PxgVec3 v)
{
    pxgArenaAtomicAddF(w, v.x);
    pxgArenaAtomicAddF(w + 4u, v.y);
    pxgArenaAtomicAddF(w + 8u, v.z);
}

uint pxgArenaAtomicAddU(uint w, uint v) { return gPxgArena[w >> 2].add(v); }
uint pxgArenaAtomicOr(uint w, uint v) { return gPxgArena[w >> 2].or(v); }
uint pxgArenaAtomicAnd(uint w, uint v) { return gPxgArena[w >> 2].and(v); }
uint pxgArenaAtomicMaxU(uint w, uint v) { return gPxgArena[w >> 2].max(v); }
uint pxgArenaAtomicMinU(uint w, uint v) { return gPxgArena[w >> 2].min(v); }
uint pxgArenaAtomicExchangeU(uint w, uint v) { return gPxgArena[w >> 2].exchange(v); }
uint pxgArenaAtomicCompareExchangeU(uint w, uint cmp, uint v) { return gPxgArena[w >> 2].compareExchange(cmp, v); }

uint pxgArenaLdU8(uint byteAddr)
{
    return (gPxgArena[byteAddr >> 2u].load() >> ((byteAddr & 3u) * 8u)) & 0xffu;
}
uint pxgArenaLdU16(uint byteAddr)
{
    return (gPxgArena[byteAddr >> 2u].load() >> ((byteAddr & 2u) * 8u)) & 0xffffu;
}
void pxgArenaStU8(uint byteAddr, uint val)
{
    const uint shift = (byteAddr & 3u) * 8u;
    const uint mask = 0xffu << shift;
    const uint bits = (val & 0xffu) << shift;
    const uint word = byteAddr >> 2u;
    gPxgArena[word].and(~mask);
    if (bits != 0u) gPxgArena[word].or(bits);
}
void pxgArenaStU16(uint byteAddr, uint val)
{
    const uint shift = (byteAddr & 2u) * 8u;
    const uint mask = 0xffffu << shift;
    const uint bits = (val & 0xffffu) << shift;
    const uint word = byteAddr >> 2u;
    gPxgArena[word].and(~mask);
    if (bits != 0u) gPxgArena[word].or(bits);
}

float pxgArenaF(uint w) { return asfloat(gPxgArena[w >> 2].load()); }
void pxgArenaSetF(uint w, float v) { gPxgArena[w >> 2].store(asuint(v)); }
uint pxgArenaU(uint w) { return gPxgArena[w >> 2].load(); }
void pxgArenaSetU(uint w, uint v) { gPxgArena[w >> 2].store(v); }
int pxgArenaI(uint w) { return asint(gPxgArena[w >> 2].load()); }
void pxgArenaSetI(uint w, int v) { gPxgArena[w >> 2].store(asuint(v)); }

uint64_t pxgArenaU64(uint w)
{
    return uint64_t(gPxgArena[w >> 2].load()) | (uint64_t(gPxgArena[(w + 4u) >> 2].load()) << 32u);
}
void pxgArenaSetU64(uint w, uint64_t v)
{
    gPxgArena[w >> 2].store(uint(v & 0xffffffffull));
    gPxgArena[(w + 4u) >> 2].store(uint(v >> 32u));
}

PxgVec3 pxgArenaLdVec3(uint w)
{
    return pxgVec3(asfloat(gPxgArena[w >> 2].load()), asfloat(gPxgArena[(w + 4u) >> 2].load()),
        asfloat(gPxgArena[(w + 8u) >> 2].load()));
}
void pxgArenaStVec3(uint w, PxgVec3 v)
{
    gPxgArena[w >> 2].store(asuint(v.x));
    gPxgArena[(w + 4u) >> 2].store(asuint(v.y));
    gPxgArena[(w + 8u) >> 2].store(asuint(v.z));
}

PxgVec4 pxgArenaLdVec4(uint w)
{
    return pxgVec4(asfloat(gPxgArena[w >> 2].load()), asfloat(gPxgArena[(w + 4u) >> 2].load()),
        asfloat(gPxgArena[(w + 8u) >> 2].load()), asfloat(gPxgArena[(w + 12u) >> 2].load()));
}

// Integer vectors keep their bits, so they need their own accessor.
uint4 pxgArenaLdUint4(uint w)
{
    return uint4(gPxgArena[w >> 2].load(), gPxgArena[(w + 4u) >> 2].load(),
        gPxgArena[(w + 8u) >> 2].load(), gPxgArena[(w + 12u) >> 2].load());
}
void pxgArenaStUint4(uint w, uint4 v)
{
    gPxgArena[w >> 2].store(v.x);
    gPxgArena[(w + 4u) >> 2].store(v.y);
    gPxgArena[(w + 8u) >> 2].store(v.z);
    gPxgArena[(w + 12u) >> 2].store(v.w);
}
void pxgArenaStVec4(uint w, PxgVec4 v)
{
    gPxgArena[w >> 2].store(asuint(v.x));
    gPxgArena[(w + 4u) >> 2].store(asuint(v.y));
    gPxgArena[(w + 8u) >> 2].store(asuint(v.z));
    gPxgArena[(w + 12u) >> 2].store(asuint(v.w));
}

uint2 pxgArenaLdUint2(uint w)
{
    return uint2(gPxgArena[w >> 2].load(), gPxgArena[(w + 4u) >> 2].load());
}
void pxgArenaStUint2(uint w, uint2 v)
{
    gPxgArena[w >> 2].store(v.x);
    gPxgArena[(w + 4u) >> 2].store(v.y);
}
void pxgArenaStPtr(uint byteAddr, uint off)
{
    pxgArenaStUint2(byteAddr, uint2(off, off != 0u ? 0x57000000u : 0u));
}
uint2 pxgAddU64(uint2 base, uint off)
{
    const uint lo = base.x + off;
    const uint carry = (lo < base.x) ? 1u : 0u;
    return uint2(lo, base.y + carry);
}

float2 pxgArenaLdFloat2(uint w)
{
    return float2(asfloat(gPxgArena[w >> 2].load()), asfloat(gPxgArena[(w + 4u) >> 2].load()));
}
void pxgArenaStFloat2(uint w, float2 v)
{
    gPxgArena[w >> 2].store(asuint(v.x));
    gPxgArena[(w + 4u) >> 2].store(asuint(v.y));
}

// float4 accessors for the solver layouts, which spell their members `float4`.
float4 pxgArenaLdFloat4(uint w)
{
    return float4(asfloat(gPxgArena[w >> 2].load()), asfloat(gPxgArena[(w + 4u) >> 2].load()),
        asfloat(gPxgArena[(w + 8u) >> 2].load()), asfloat(gPxgArena[(w + 12u) >> 2].load()));
}
void pxgArenaStFloat4(uint w, float4 v)
{
    gPxgArena[w >> 2].store(asuint(v.x));
    gPxgArena[(w + 4u) >> 2].store(asuint(v.y));
    gPxgArena[(w + 8u) >> 2].store(asuint(v.z));
    gPxgArena[(w + 12u) >> 2].store(asuint(v.w));
}

PxgQuat pxgArenaLdQuat(uint w)
{
    return PxgQuat(asfloat(gPxgArena[w >> 2].load()), asfloat(gPxgArena[(w + 4u) >> 2].load()),
        asfloat(gPxgArena[(w + 8u) >> 2].load()), asfloat(gPxgArena[(w + 12u) >> 2].load()));
}
void pxgArenaStQuat(uint w, PxgQuat q)
{
    gPxgArena[w >> 2].store(asuint(q.x));
    gPxgArena[(w + 4u) >> 2].store(asuint(q.y));
    gPxgArena[(w + 8u) >> 2].store(asuint(q.z));
    gPxgArena[(w + 12u) >> 2].store(asuint(q.w));
}

PxgMat33 pxgArenaLdMat33(uint w)
{
    PxgMat33 m;
    m.column0 = pxgArenaLdVec3(w);
    m.column1 = pxgArenaLdVec3(w + 12u);
    m.column2 = pxgArenaLdVec3(w + 24u);
    return m;
}
void pxgArenaStMat33(uint w, PxgMat33 m)
{
    pxgArenaStVec3(w, m.column0);
    pxgArenaStVec3(w + 12u, m.column1);
    pxgArenaStVec3(w + 24u, m.column2);
}

PxgTransform pxgArenaLdTransform(uint w)
{
    PxgTransform t;
    t.q = pxgArenaLdQuat(w);
    t.p = pxgArenaLdVec3(w + 16u);
    return t;
}
void pxgArenaStTransform(uint w, PxgTransform t)
{
    pxgArenaStQuat(w, t.q);
    pxgArenaStVec3(w + 16u, t.p);
}

// PxTypedBoundedData<T> is 16 bytes: { T* data; PxU32 stride; PxU32 count; }.
PxgVec3BoundedData pxgArenaLdBoundedData(uint w)
{
    PxgVec3BoundedData d;
    d.data = pxgArenaU(w);
    d.stride = pxgArenaU(w + 8u);
    d.count = pxgArenaU(w + 12u);
    return d;
}
void pxgArenaStBoundedData(uint w, PxgVec3BoundedData d)
{
    pxgArenaStPtr(w, uint(d.data));
    pxgArenaSetU(w + 8u, d.stride);
    pxgArenaSetU(w + 12u, d.count);
}

// `p` is a byte offset, `i` an element index.
#define PXG_LD(T, p, i) pxgArenaLd##T((uint)(p) + (uint)(i) * uint(sizeof(T)))
#define PXG_ST(T, p, i, v) pxgArenaSt##T((uint)(p) + (uint)(i) * uint(sizeof(T)), v)
#define PXG_ADDR(T, p, i) ((uint)(p) + (uint)(i) * uint(sizeof(T)))

#else
#define PXG_LD(T, p, i) ((p)[i])
#define PXG_ST(T, p, i, v) ((p)[i] = (v))
#define PXG_ADDR(T, p, i) ((uint64_t)((p) + (i)))
#endif

#if defined(PXG_TARGET_WGSL) || defined(PXG_WEBGPU)
// WGSL has no 8-bit integers, so the stride arithmetic stays in 32-bit bytes and
// the element is loaded through the arena accessors.
uint pxgAtPtr(PxgVec3BoundedData d, uint idx)
{
    const uint theStride = d.stride == 0u ? 12u : d.stride;
    return uint(d.data) + theStride * idx;
}

PxgVec3 pxgAt(PxgVec3BoundedData d, uint idx)
{
    return pxgArenaLdVec3(pxgAtPtr(d, idx));
}

void pxgSetAt(PxgVec3BoundedData d, uint idx, PxgVec3 v)
{
    pxgArenaStVec3(pxgAtPtr(d, idx), v);
}
#else
PxgVec3* pxgAtPtr(PxgVec3BoundedData d, uint idx)
{
    const uint theStride = d.stride == 0u ? 12u : d.stride;
    return (PxgVec3*)((uint8_t*)d.data + (uint64_t)theStride * idx);
}

PxgVec3 pxgAt(PxgVec3BoundedData d, uint idx)
{
    return *pxgAtPtr(d, idx);
}

void pxgSetAt(PxgVec3BoundedData d, uint idx, PxgVec3 v)
{
    *pxgAtPtr(d, idx) = v;
}
#endif

// ---------------------------------------------------------------------------
// Bit helpers (utils.cuh)

uint pxgLowestSetIndex(uint val) { return firstbitlow(val); }
int pxgLowestSetIndexSigned(int val) { return int(firstbitlow(uint(val))) - 1; }
int pxgHighestSetIndexSigned(int val) { return 31 - int(firstbithigh(uint(val))); }
uint pxgClearLowestSetBit(uint val) { return val & (val - 1u); }
bool pxgTestBit(int map, int index) { return (map & (1 << index)) != 0; }

// ---------------------------------------------------------------------------
// Grid/block dimensions. CUDA exposes gridDim/blockDim dynamically; SPIR-V
// reads NumWorkgroups and uses the compile-time [numthreads] fallback for
// WorkgroupSize so kernel signatures match the native PhysX host launch sites
// with zero extra parameters.

#if defined(PXG_TARGET_WGSL) || defined(PXG_WEBGPU)
// WGSL exposes no readable num_workgroups builtin through Slang, so the host
// writes both dimensions into the global uniform block before each dispatch.
struct PxgGlobalDims
{
    uint gridDimX;
    uint blockDimX;
    uint pad0;
    uint pad1;
};

uniform PxgGlobalDims gPxgDims;

uint pxgGridDimX() { return gPxgDims.gridDimX; }
uint pxgBlockDimX(uint fallback) { return gPxgDims.blockDimX; }
#elif defined(PXG_TARGET_METAL)
// Slang does not expose Metal's [[threadgroups_per_grid]] builtin yet, so we
// thread a synthetic global uniform through KernelContext and rewrite it to
// [[threadgroups_per_grid]] in tools/build_pxg_metalpak.py (works for both
// direct and indirect compute dispatches, including nested helpers).
uniform uint gPxgNumWorkgroupsX;

uint pxgGridDimX() { return gPxgNumWorkgroupsX; }
uint pxgBlockDimX(uint fallback) { return fallback; }
#else
__target_intrinsic(cuda, "gridDim.x")
uint pxgGridDimX()
{
    return spirv_asm {
        %nw:$$uint3 = OpLoad builtin(NumWorkgroups:uint3);
        result:$$uint = OpCompositeExtract %nw 0;
    };
}

__target_intrinsic(cuda, "blockDim.x")
uint pxgBlockDimX(uint fallback)
{
    return fallback;
}
#endif

// ---------------------------------------------------------------------------
// Warp primitives.
// On CUDA, emit direct warp intrinsics via __target_switch so Slang does not
// instrument every branch and loop in the caller with synthetic __ballot_sync
// mask-tracking. Portable SPIR-V/DXIL targets use Slang Wave* ops.

#if PXG_WGSL
// Naga rejects every subgroup built-in, so the WebGPU target emulates warp
// communication through workgroup shared memory. The launcher rewrites
// `subgroup_invocation_id` into the *linearised* local invocation id, so
// `WaveGetLaneIndex()` is the thread's index inside the whole workgroup; the
// lane is that value modulo the wave width and the warp base is `tid & ~31`.
//
// One scratch array is shared by the shuffle and ballot helpers because a
// kernel never has both in flight between the barriers.
groupshared uint pxgWgUniformScratch;

[noinline]
uint pxgWgUniform(uint v)
{
    GroupMemoryBarrierWithGroupSync();
    if (WaveGetLaneIndex() == 0u)
        pxgWgUniformScratch = v;
    GroupMemoryBarrierWithGroupSync();
    return pxgWgUniformScratch;
}

int pxgWgUniformI(int v) { return int(pxgWgUniform(uint(v))); }
bool pxgWgUniformB(bool v) { return pxgWgUniform(v ? 1u : 0u) != 0u; }

groupshared uint pxgWarpScratch[1024];

uint pxgLaneIndex() { return WaveGetLaneIndex() & (PXG_WARP_SIZE - 1u); }
uint pxgLaneCount() { return PXG_WARP_SIZE; }

uint pxgShfl(uint value, uint lane)
{
    const uint tid = WaveGetLaneIndex();
    pxgWarpScratch[tid] = value;
    GroupMemoryBarrierWithGroupSync();
    const uint result = pxgWarpScratch[(tid & 0xffffffe0u) + (lane & (PXG_WARP_SIZE - 1u))];
    GroupMemoryBarrierWithGroupSync();
    return result;
}

float pxgShfl(float value, uint lane)
{
    return asfloat(pxgShfl(asuint(value), lane));
}

// __shfl_up_sync. The source lane is taken modulo the warp width, matching
// CUDA; callers guard the lanes below `delta`, so the value is discarded.
uint pxgShflUp(uint value, uint delta)
{
    return pxgShfl(value, (pxgLaneIndex() - delta) & (PXG_WARP_SIZE - 1u));
}

float pxgShflUp(float value, uint delta)
{
    return asfloat(pxgShflUp(asuint(value), delta));
}

// __shfl_xor_sync
uint pxgShflXor(uint value, uint laneMask)
{
    return pxgShfl(value, pxgLaneIndex() ^ laneMask);
}

float pxgShflXor(float value, uint laneMask)
{
    return asfloat(pxgShflXor(asuint(value), laneMask));
}

uint pxgBallot(bool pred)
{
    const uint tid = WaveGetLaneIndex();
    pxgWarpScratch[tid] = pred ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();
    const uint base = tid & 0xffffffe0u;
    uint mask = 0u;
    for (uint i = 0u; i < PXG_WARP_SIZE; ++i)
        mask |= (pxgWarpScratch[base + i] != 0u) ? (1u << i) : 0u;
    GroupMemoryBarrierWithGroupSync();
    return mask;
}

// WavePrefixSum is a subgroup builtin, so the inclusive scan is a Hillis-Steele
// sweep over the shared-memory shuffle.
uint pxgWarpScanAddWgsl(uint value)
{
    uint result = value;
    for (uint i = 1u; i < PXG_WARP_SIZE; i <<= 1)
    {
        const uint temp = pxgShflUp(result, i);
        if (pxgLaneIndex() >= i)
            result += temp;
    }
    return result;
}

float pxgWarpScanAddWgsl(float value)
{
    float result = value;
    for (uint i = 1u; i < PXG_WARP_SIZE; i <<= 1)
    {
        const float temp = pxgShflUp(result, i);
        if (pxgLaneIndex() >= i)
            result += temp;
    }
    return result;
}

uint pxgWarpReductionAddWgsl(uint value)
{
    uint result = value;
    for (uint i = PXG_WARP_SIZE >> 1; i > 0u; i >>= 1)
        result += pxgShflXor(result, i);
    return result;
}

float pxgWarpReductionAddWgsl(float value)
{
    float result = value;
    for (uint i = PXG_WARP_SIZE >> 1; i > 0u; i >>= 1)
        result += pxgShflXor(result, i);
    return result;
}

uint pxgWarpReductionMaxWgsl(uint value)
{
    uint result = value;
    for (uint i = PXG_WARP_SIZE >> 1; i > 0u; i >>= 1)
        result = max(result, pxgShflXor(result, i));
    return result;
}

float pxgWarpReductionMaxWgsl(float value)
{
    float result = value;
    for (uint i = PXG_WARP_SIZE >> 1; i > 0u; i >>= 1)
        result = max(result, pxgShflXor(result, i));
    return result;
}

uint pxgWarpReductionMinWgsl(uint value)
{
    uint result = value;
    for (uint i = PXG_WARP_SIZE >> 1; i > 0u; i >>= 1)
        result = min(result, pxgShflXor(result, i));
    return result;
}

float pxgWarpReductionMinWgsl(float value)
{
    float result = value;
    for (uint i = PXG_WARP_SIZE >> 1; i > 0u; i >>= 1)
        result = min(result, pxgShflXor(result, i));
    return result;
}
#else
uint pxgLaneIndex() { return WaveGetLaneIndex(); }
uint pxgLaneCount() { return WaveGetLaneCount(); }

uint pxgShfl(uint value, uint lane)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "__shfl_sync(__activemask(), $0, $1)";
    default: return WaveShuffle(value, lane);
    }
}

float pxgShfl(float value, uint lane)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "__shfl_sync(__activemask(), $0, $1)";
    default: return WaveShuffle(value, lane);
    }
}

// __shfl_up_sync. The source lane is taken modulo the warp width, matching
// CUDA; callers guard the lanes below `delta`, so the value is discarded.
uint pxgShflUp(uint value, uint delta)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "__shfl_up_sync(__activemask(), $0, $1)";
    default: return WaveShuffle(value, (WaveGetLaneIndex() - delta) & (PXG_WARP_SIZE - 1u));
    }
}

float pxgShflUp(float value, uint delta)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "__shfl_up_sync(__activemask(), $0, $1)";
    default: return WaveShuffle(value, (WaveGetLaneIndex() - delta) & (PXG_WARP_SIZE - 1u));
    }
}

// __shfl_xor_sync
uint pxgShflXor(uint value, uint laneMask)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "__shfl_xor_sync(__activemask(), $0, $1)";
    default: return WaveShuffle(value, WaveGetLaneIndex() ^ laneMask);
    }
}

float pxgShflXor(float value, uint laneMask)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "__shfl_xor_sync(__activemask(), $0, $1)";
    default: return WaveShuffle(value, WaveGetLaneIndex() ^ laneMask);
    }
}

uint pxgBallot(bool pred)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "__ballot_sync(__activemask(), $0)";
    default: return WaveActiveBallot(pred).x;
    }
}
#endif

uint pxgPopc(uint v) { return countbits(v); }

#if PXG_WGSL
bool pxgAny(bool pred) { return pxgBallot(pred) != 0u; }
bool pxgAll(bool pred) { return pxgBallot(pred) == 0xffffffffu; }

uint pxgWarpReductionAdd(uint value) { return pxgWarpReductionAddWgsl(value); }
float pxgWarpReductionAdd(float value) { return pxgWarpReductionAddWgsl(value); }
uint pxgWarpReductionMin(uint value) { return pxgWarpReductionMinWgsl(value); }
float pxgWarpReductionMin(float value) { return pxgWarpReductionMinWgsl(value); }
uint pxgWarpReductionMax(uint value) { return pxgWarpReductionMaxWgsl(value); }
float pxgWarpReductionMax(float value) { return pxgWarpReductionMaxWgsl(value); }
uint pxgWarpReductionAnd(uint value) { return pxgBallot(value != 0u) == 0xffffffffu ? 1u : 0u; }
uint pxgWarpReductionOr(uint value) { return pxgBallot(value != 0u) != 0u ? 1u : 0u; }

uint pxgWarpScanAdd(uint value) { return pxgWarpScanAddWgsl(value); }
float pxgWarpScanAdd(float value) { return pxgWarpScanAddWgsl(value); }
uint pxgWarpScanExclusiveAdd(uint value) { return pxgWarpScanAddWgsl(value) - value; }
float pxgWarpScanExclusiveAdd(float value) { return pxgWarpScanAddWgsl(value) - value; }
#else
bool pxgAny(bool pred)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "(__any_sync(__activemask(), $0) != 0)";
    default: return WaveActiveAnyTrue(pred);
    }
}

bool pxgAll(bool pred)
{
    __target_switch
    {
    case cuda: __intrinsic_asm "(__all_sync(__activemask(), $0) != 0)";
    default: return WaveActiveAllTrue(pred);
    }
}

// ---------------------------------------------------------------------------
// Reductions (reduction.cuh). "warpReduction" broadcasts to every active lane.

uint pxgWarpReductionAdd(uint value) { return WaveActiveSum(value); }
float pxgWarpReductionAdd(float value) { return WaveActiveSum(value); }
uint pxgWarpReductionMin(uint value) { return WaveActiveMin(value); }
float pxgWarpReductionMin(float value) { return WaveActiveMin(value); }
uint pxgWarpReductionMax(uint value) { return WaveActiveMax(value); }
float pxgWarpReductionMax(float value) { return WaveActiveMax(value); }
uint pxgWarpReductionAnd(uint value) { return WaveActiveBitAnd(value); }
uint pxgWarpReductionOr(uint value) { return WaveActiveBitOr(value); }

// Inclusive scan.
uint pxgWarpScanAdd(uint value) { return WavePrefixSum(value) + value; }
float pxgWarpScanAdd(float value) { return WavePrefixSum(value) + value; }

// Exclusive scan.
uint pxgWarpScanExclusiveAdd(uint value) { return WavePrefixSum(value); }
float pxgWarpScanExclusiveAdd(float value) { return WavePrefixSum(value); }
#endif

// Exclusive scan restricted to the first nbElems lanes, returning
// (inclusive scan) - value, matching warpScanAdd in reduction.cuh.
uint pxgWarpScanAdd(uint nbElems, uint threadIndexInWarp, uint originalValue, uint value)
{
    uint val = originalValue;
    for (uint i = 1; i < nbElems; i <<= 1)
    {
        const uint temp = pxgShflUp(val, i);
        if (threadIndexInWarp >= i) val += temp;
    }
    return val - value;
}

// Exclusive scan that also publishes the exclusive value to shared memory.
// The reference uses __syncwarp; here only a memory fence is safe because the
// guard makes the barrier divergent. Callers provide the execution barrier.
uint pxgWarpScanAddWriteToSharedMem(uint nbElems, uint index, uint threadIndexInWarp,
    uint* sData, uint originalValue, uint value)
{
    uint result = 0u;
    if (threadIndexInWarp < nbElems)
    {
        uint val = originalValue;
        for (uint i = 1; i < nbElems; i <<= 1)
        {
            const uint temp = pxgShflUp(val, i);
            if (threadIndexInWarp >= i) val += temp;
        }
        val -= value;
        sData[index] = val;
        result = val;
    }
    return result;
}

uint pxgWarpScanMax(uint nbElems, uint originalValue)
{
    uint val = originalValue;
    for (uint i = 1; i < nbElems; i <<= 1)
    {
        const uint temp = pxgShflUp(val, i);
        if (pxgLaneIndex() >= i) val = max(temp, val);
    }
    return val;
}

// Exclusive scan over the lanes selected by `mask`; every lane contributes 0/1.
uint pxgWarpScanExclusiveMask(uint mask, uint threadIndexInWarp)
{
    return countbits(mask & ((1u << threadIndexInWarp) - 1u));
}

uint pxgWarpCountAndBroadcast(uint mask, bool threadContributesElement)
{
    return countbits(pxgBallot(threadContributesElement));
}

// ---------------------------------------------------------------------------
// Atomics (atomic.cuh). Destinations are device-buffer pointers so the
// SPIR-V/DXIL targets can prove the atomic address space.

void pxgAtomicAdd(float* target, float v)
{
#if defined(PXG_NO_FLOAT_ATOMIC) && PXG_NO_FLOAT_ATOMIC
    uint* uTarget = (uint*)uint64_t(target);
    uint oldBits = *uTarget;
    while (true)
    {
        uint nextBits = asuint(asfloat(oldBits) + v);
        uint prevBits = 0u;
        InterlockedCompareExchange(*uTarget, oldBits, nextBits, prevBits);
        if (prevBits == oldBits)
            return;
        oldBits = prevBits;
    }
#else
    InterlockedAdd(*target, v);
#endif
}

#if PXG_WGSL
void pxgAtomicAdd3(uint target, PxgVec3 v) { pxgArenaAtomicAddF3(target, v); }
#endif
void pxgAtomicAdd3(PxgVec3* target, PxgVec3 v)
{
    pxgAtomicAdd(&target->x, v.x);
    pxgAtomicAdd(&target->y, v.y);
    pxgAtomicAdd(&target->z, v.z);
}

// Vector-element address (&vec.x) cannot form a device pointer in Metal MSL (Slang
// would spill a thread-local copy and lose atomicity). Compute the element device
// address directly from the vector base pointer so SPIR-V & Metal 3 both emit real
// device-memory float atomics.
void pxgAtomicAddFloat4Comp(float4* target, uint comp, float v)
{
    pxgAtomicAdd((float*)uint64_t(target) + comp, v);
}

void pxgAtomicAddFloat2Comp(float2* target, uint comp, float v)
{
    pxgAtomicAdd((float*)uint64_t(target) + comp, v);
}

void pxgAtomicAddFloat4XYZ(float4* target, PxgVec3 v)
{
    float* f = (float*)uint64_t(target);
    pxgAtomicAdd(f + 0u, v.x);
    pxgAtomicAdd(f + 1u, v.y);
    pxgAtomicAdd(f + 2u, v.z);
}

void pxgAtomicAddFloat4XYZ(float4* target, float3 v)
{
    float* f = (float*)uint64_t(target);
    pxgAtomicAdd(f + 0u, v.x);
    pxgAtomicAdd(f + 1u, v.y);
    pxgAtomicAdd(f + 2u, v.z);
}

void pxgAtomicAddFloat4XYZW(float4* target, PxgVec3 v, float w)
{
    float* f = (float*)uint64_t(target);
    pxgAtomicAdd(f + 0u, v.x);
    pxgAtomicAdd(f + 1u, v.y);
    pxgAtomicAdd(f + 2u, v.z);
    pxgAtomicAdd(f + 3u, w);
}

// red.global.add.f32: the reference drops the return value to stay at L2.
void pxgRedAddGlobal(float* addr, float val)
{
    pxgAtomicAdd(addr, val);
}

void pxgAtomicOr64(uint64_t* address, uint64_t mask)
{
#if defined(PXG_TARGET_METAL)
    uint* u32 = (uint*)uint64_t(address);
    const uint lo = uint(mask & 0xffffffffull);
    const uint hi = uint(mask >> 32u);
    if (lo != 0u) InterlockedOr(u32[0], lo);
    if (hi != 0u) InterlockedOr(u32[1], hi);
#else
    InterlockedOr(*address, mask);
#endif
}

#endif
