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

#include "avbd/DyAvbdContactMaterial.h"
#include "avbd/DyAvbdHingeBatch.h"
#include "avbd/DyAvbdMembraneBatch.h"
#include "avbd/DyKernelTable.h"
#include <immintrin.h>

namespace physx { namespace Dy {
namespace {
struct AvxSpatial
{
    __m256d value;
    static AvxSpatial load(const PxReal* f) {return {_mm256_cvtps_pd(_mm_loadu_ps(f))};}
    static AvxSpatial join(const double* a,const double* b)
    {
        return {_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(a)),_mm_loadu_pd(b),1)};
    }
    static AvxSpatial splat(double v) {return {_mm256_set1_pd(v)};}
    void split(double* a,double* b) const
    {
        _mm_storeu_pd(a,_mm256_castpd256_pd128(value));
        _mm_storeu_pd(b,_mm256_extractf128_pd(value,1));
    }
    double sum() const
    {
        const __m128d pair=_mm_add_pd(_mm256_castpd256_pd128(value),_mm256_extractf128_pd(value,1));
        return _mm_cvtsd_f64(_mm_add_sd(pair,_mm_unpackhi_pd(pair,pair)));
    }
    AvxSpatial operator+(const AvxSpatial& r) const {return {_mm256_add_pd(value,r.value)};}
    AvxSpatial operator*(const AvxSpatial& r) const {return {_mm256_mul_pd(value,r.value)};}
};
}

void avbdContactMaterialAvx256(void* data)
{
    avbdContactMaterialBatchImpl<AvxSpatial>(data);
}

void avbdRankOneAvx256(void* data)
{
    const AvbdRankOneArgs& a=*static_cast<AvbdRankOneArgs*>(data);
    const PxReal j[6]={a.linear.x,a.linear.y,a.linear.z,a.angular.x,a.angular.y,a.angular.z};
    const __m256 head=_mm256_setr_ps(j[0],j[1],j[2],j[3],j[4],j[5],j[0],j[1]);
    const __m128 tail=_mm_loadu_ps(j+2);
    for(PxU32 r=0;r<6;r+=2)
    {
        const __m256 even=_mm256_set1_ps(a.scale*j[r]), odd=_mm256_set1_ps(a.scale*j[r+1]);
        PxReal* x=a.matrix[r]; PxReal* y=a.matrix[r+1]+2;
        const __m256 weights=_mm256_blend_ps(even,odd,0xc0);
        _mm256_storeu_ps(x,_mm256_add_ps(_mm256_loadu_ps(x),_mm256_mul_ps(weights,head)));
        _mm_storeu_ps(y,_mm_add_ps(_mm_loadu_ps(y),_mm_mul_ps(_mm256_castps256_ps128(odd),tail)));
    }
}

namespace {
struct Avx8Vec3 { __m256 x, y, z; };

template<PxU32 Verts>
PX_FORCE_INLINE __m256 avxLoadVertices(
    const PxReal (&px)[Verts][8], const PxReal (&py)[Verts][8], const PxReal (&pz)[Verts][8],
    PxU32, __m256 signMask, __m256 maxVal, Avx8Vec3 (&out)[Verts])
{
    __m256 finiteMask = _mm256_cmp_ps(_mm256_setzero_ps(), _mm256_setzero_ps(), _CMP_EQ_OQ);
    for(PxU32 v = 0; v < Verts; ++v)
    {
        out[v] = {_mm256_loadu_ps(px[v]), _mm256_loadu_ps(py[v]), _mm256_loadu_ps(pz[v])};
        finiteMask = _mm256_and_ps(finiteMask, _mm256_cmp_ps(_mm256_andnot_ps(signMask, out[v].x), maxVal, _CMP_LE_OQ));
        finiteMask = _mm256_and_ps(finiteMask, _mm256_cmp_ps(_mm256_andnot_ps(signMask, out[v].y), maxVal, _CMP_LE_OQ));
        finiteMask = _mm256_and_ps(finiteMask, _mm256_cmp_ps(_mm256_andnot_ps(signMask, out[v].z), maxVal, _CMP_LE_OQ));
    }
    return finiteMask;
}

PX_FORCE_INLINE Avx8Vec3 avxSub(const Avx8Vec3& a, const Avx8Vec3& b)
{
    return {_mm256_sub_ps(a.x, b.x), _mm256_sub_ps(a.y, b.y), _mm256_sub_ps(a.z, b.z)};
}
PX_FORCE_INLINE Avx8Vec3 avxAdd(const Avx8Vec3& a, const Avx8Vec3& b)
{
    return {_mm256_add_ps(a.x, b.x), _mm256_add_ps(a.y, b.y), _mm256_add_ps(a.z, b.z)};
}
PX_FORCE_INLINE Avx8Vec3 avxMul(const Avx8Vec3& a, __m256 b)
{
    return {_mm256_mul_ps(a.x, b), _mm256_mul_ps(a.y, b), _mm256_mul_ps(a.z, b)};
}
PX_FORCE_INLINE __m256 avxDot(const Avx8Vec3& a, const Avx8Vec3& b)
{
    return _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a.x, b.x), _mm256_mul_ps(a.y, b.y)), _mm256_mul_ps(a.z, b.z));
}
PX_FORCE_INLINE Avx8Vec3 avxCross(const Avx8Vec3& a, const Avx8Vec3& b)
{
    return {
        _mm256_sub_ps(_mm256_mul_ps(a.y, b.z), _mm256_mul_ps(a.z, b.y)),
        _mm256_sub_ps(_mm256_mul_ps(a.z, b.x), _mm256_mul_ps(a.x, b.z)),
        _mm256_sub_ps(_mm256_mul_ps(a.x, b.y), _mm256_mul_ps(a.y, b.x))
    };
}
PX_FORCE_INLINE __m256 avxLaneBitMask(PxU32 count)
{
    alignas(32) static const PxU32 masks[9][8] = {
        {0u,0u,0u,0u,0u,0u,0u,0u},
        {0xFFFFFFFFu,0u,0u,0u,0u,0u,0u,0u},
        {0xFFFFFFFFu,0xFFFFFFFFu,0u,0u,0u,0u,0u,0u},
        {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0u,0u,0u,0u,0u},
        {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0u,0u,0u,0u},
        {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0u,0u,0u},
        {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0u,0u},
        {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0u},
        {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu}
    };
    return _mm256_load_ps(reinterpret_cast<const float*>(masks[PxMin(count, 8u)]));
}
PX_FORCE_INLINE float avxSum8Mask(__m256 v, __m256 bitMask)
{
    const __m256 masked = _mm256_and_ps(v, bitMask);
    const __m128 hi = _mm256_extractf128_ps(masked, 1);
    const __m128 lo = _mm256_castps256_ps128(masked);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
PX_FORCE_INLINE void avxSum4x8(__m256 a, __m256 b, __m256 c, __m256 d, __m256 bitMask,
    float& oa, float& ob, float& oc, float& od)
{
    const __m256 ab = _mm256_hadd_ps(_mm256_and_ps(a, bitMask), _mm256_and_ps(b, bitMask));
    const __m256 cd = _mm256_hadd_ps(_mm256_and_ps(c, bitMask), _mm256_and_ps(d, bitMask));
    const __m256 sum2 = _mm256_hadd_ps(ab, cd);
    const __m128 total = _mm_add_ps(_mm256_castps256_ps128(sum2), _mm256_extractf128_ps(sum2, 1));
    float out[4];
    _mm_storeu_ps(out, total);
    oa = out[0]; ob = out[1]; oc = out[2]; od = out[3];
}
PX_FORCE_INLINE __m256 avxRsqrtExact(__m256 x)
{
    // Use IEEE-754 sqrt + div instead of _mm256_rsqrt_ps so Intel and AMD CPUs
    // produce identical normals and hinge energies without vendor ROM drift.
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(x));
}
PX_FORCE_INLINE float avxMin8(__m256 m)
{
    const __m128 hi = _mm256_extractf128_ps(m, 1);
    const __m128 lo = _mm256_castps256_ps128(m);
    __m128 s = _mm_min_ps(lo, hi);
    s = _mm_min_ps(s, _mm_movehl_ps(s, s));
    s = _mm_min_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

void avbdHingeBatch8AvxImpl(AvbdHingeBatch8Args& a, float)
{
    auto& out = a.output;
    out = AvbdNodalShellSampleT<AvbdNodalReal>();
    out.valid = true;
    out.areaRatio = std::numeric_limits<AvbdNodalReal>::max();
    if(!a.count) return;
    for(PxU32 i = 0; i < a.count; ++i)
        if(!(a.bending[i] >= 0 && a.rest[i]->length > 0))
            out.valid = false;
    const __m256 signMask = _mm256_set1_ps(-0.0f);
    const __m256 maxVal = _mm256_set1_ps(PX_MAX_F32);
    Avx8Vec3 x[4];
    const __m256 finiteMask = avxLoadVertices(a.px, a.py, a.pz, a.count, signMask, maxVal, x);
    if(_mm256_movemask_ps(finiteMask) != 0xff) out.valid = false;
    float stiffness[8], cosines[8], sines[8];
    for(PxU32 lane = 0; lane < 8; ++lane)
    {
        const PxU32 i = lane < a.count ? lane : 0u;
        const auto& r = *a.rest[i];
        stiffness[lane] = float(a.bending[i] * r.length);
        cosines[lane] = float(r.restCos);
        sines[lane] = float(r.restSin);
    }
    const Avx8Vec3 e = avxSub(x[0], x[2]), f = avxSub(x[1], x[2]), h = avxSub(x[3], x[2]);
    const Avx8Vec3 raw0 = avxCross(h, e), raw1 = avxCross(f, h);
    const __m256 r0sq = avxDot(raw0, raw0);
    const __m256 r1sq = avxDot(raw1, raw1);
    const float minRsq = avxMin8(_mm256_min_ps(r0sq, r1sq));
    if(!(minRsq > 0.0f) || !PxIsFinite(minRsq))
    {
        out.areaRatio = 0.0f;
        out.valid = false;
        return;
    }
    out.areaRatio = PxSqrt(minRsq);
    const __m256 invR0 = avxRsqrtExact(r0sq), invR1 = avxRsqrtExact(r1sq);
    const Avx8Vec3 n0 = avxMul(raw0, invR0), n1 = avxMul(raw1, invR1);
    const __m256 k = _mm256_loadu_ps(stiffness), rc = _mm256_loadu_ps(cosines), rs = _mm256_loadu_ps(sines);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 bitMask = avxLaneBitMask(a.count);
    // Armijo compares the assembled energy directly with the trial. Use
    // identical arithmetic for flat rest hinges even at zero displacement.
    const __m256 flatMask = _mm256_and_ps(_mm256_cmp_ps(rc, one, _CMP_EQ_OQ), _mm256_cmp_ps(rs, zero, _CMP_EQ_OQ));
    const bool flat = _mm256_movemask_ps(flatMask) == 0xff;
    if(flat)
    {
        const Avx8Vec3 diff = avxSub(n0, n1);
        const __m256 energy = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), k), avxDot(diff, diff));
        const float energyOut = avxSum8Mask(energy, bitMask);
        if(!PxIsFinite(energyOut)) out.valid = false;
        out.energy = energyOut;
        if(a.energyOnly) return;
    }
    const __m256 hSq = avxDot(h, h);
    const float minHsq = avxMin8(hSq);
    if(!(minHsq > 0.0f) || !PxIsFinite(minHsq))
    {
        out.valid = false;
        return;
    }
    const __m256 invLen = avxRsqrtExact(hSq);
    const __m256 length = _mm256_mul_ps(hSq, invLen);
    const Avx8Vec3 axis = avxMul(h, invLen);
    const __m256 cosine = avxDot(n0, n1), sine = avxDot(axis, avxCross(n0, n1));
    if(!flat)
    {
        const __m256 dc = _mm256_sub_ps(cosine, rc), ds = _mm256_sub_ps(sine, rs);
        const __m256 energy = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), k),
            _mm256_add_ps(_mm256_mul_ps(dc, dc), _mm256_mul_ps(ds, ds)));
        const float energyOut = avxSum8Mask(energy, bitMask);
        if(!PxIsFinite(energyOut)) out.valid = false;
        out.energy = energyOut;
        if(a.energyOnly) return;
    }
    // The gather pads the last batch with copies of lane zero.
    const __m256 corner = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.corner)));
    const __m256 w0 = _mm256_and_ps(one, _mm256_cmp_ps(corner, zero, _CMP_EQ_OQ));
    const __m256 w1 = _mm256_and_ps(one, _mm256_cmp_ps(corner, one, _CMP_EQ_OQ));
    const __m256 w2 = _mm256_and_ps(one, _mm256_cmp_ps(corner, _mm256_set1_ps(2.0f), _CMP_EQ_OQ));
    const __m256 w3 = _mm256_and_ps(one, _mm256_cmp_ps(corner, _mm256_set1_ps(3.0f), _CMP_EQ_OQ));
    const __m256 edge = _mm256_sub_ps(w3, w2);
    const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(edge, avxDot(axis, e)), _mm256_mul_ps(_mm256_sub_ps(w0, w2), length)), invR0);
    const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(edge, avxDot(axis, f)), _mm256_mul_ps(_mm256_sub_ps(w1, w2), length)), invR1);
    const Avx8Vec3 theta = avxAdd(avxMul(n0, d0), avxMul(n1, d1));
    const Avx8Vec3 gradient = avxMul(theta, _mm256_mul_ps(k, _mm256_sub_ps(_mm256_mul_ps(sine, rc), _mm256_mul_ps(cosine, rs))));
    if(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(signMask, length), maxVal, _CMP_LE_OQ)) != 0xff)
        out.valid = false;
    float gxOut, gyOut, gzOut, xxOut, yyOut, zzOut, xyOut, xzOut, yzOut;
    avxSum4x8(gradient.x, gradient.y, gradient.z, _mm256_mul_ps(_mm256_mul_ps(theta.x, theta.x), k),
        bitMask, gxOut, gyOut, gzOut, xxOut);
    avxSum4x8(_mm256_mul_ps(_mm256_mul_ps(theta.y, theta.y), k), _mm256_mul_ps(_mm256_mul_ps(theta.z, theta.z), k),
        _mm256_mul_ps(_mm256_mul_ps(theta.x, theta.y), k), _mm256_mul_ps(_mm256_mul_ps(theta.x, theta.z), k),
        bitMask, yyOut, zzOut, xyOut, xzOut);
    yzOut = avxSum8Mask(_mm256_mul_ps(_mm256_mul_ps(theta.y, theta.z), k), bitMask);
    if(!PxIsFinite(gxOut) || !PxIsFinite(gyOut) || !PxIsFinite(gzOut) ||
       !PxIsFinite(xxOut) || !PxIsFinite(yyOut) || !PxIsFinite(zzOut) ||
       !PxIsFinite(xyOut) || !PxIsFinite(xzOut) || !PxIsFinite(yzOut))
        out.valid = false;
    out.gradient = AvbdNodalVec3(gxOut, gyOut, gzOut);
    out.metric = AvbdNodalMat33(AvbdNodalVec3(xxOut, xyOut, xzOut), AvbdNodalVec3(xyOut, yyOut, yzOut), AvbdNodalVec3(xzOut, yzOut, zzOut));
}

template<class T> void avbdHingeBatch8AvxImpl(AvbdHingeBatch8Args& a, T)
{
    AvbdHingeBatch8Kernel<T>::sample(a);
}
} // namespace

void avbdMembraneBatch8Avx256(void* data)
{
    // Use the shared four-lane membrane reduction (two halves per packet)
    // on non-FMA CPUs. The separate AVX reduction amplified peak strain on
    // dense and translated sheets. Keep the eight-lane hinge implementation.
    AvbdMembraneBatch8Kernel<AvbdNodalReal>::sample(*static_cast<AvbdMembraneBatch8Args*>(data));
}

void avbdHingeBatch8Avx256(void* data)
{
    avbdHingeBatch8AvxImpl(*static_cast<AvbdHingeBatch8Args*>(data), AvbdNodalReal(0));
}
} }
