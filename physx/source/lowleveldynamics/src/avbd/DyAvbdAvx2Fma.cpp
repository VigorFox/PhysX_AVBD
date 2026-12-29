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

// Compiled with /arch:AVX2 (MSVC) or -mavx2 -mfma (GCC/Clang).
// Dispatched only when runtime CPUID confirms OSXSAVE + AVX + AVX2 + FMA.

#include "avbd/DyAvbdContactMaterial.h"
#include "avbd/DyAvbdHingeBatch.h"
#include "avbd/DyAvbdMembraneBatch.h"
#include "avbd/DyAvbdVolumeBatch.h"
#include "avbd/DyKernelTable.h"
#include <immintrin.h>

namespace physx { namespace Dy {
namespace {

struct Avx2FmaSpatial
{
    __m256d value;
    static PX_FORCE_INLINE Avx2FmaSpatial load(const PxReal* f) { return { _mm256_cvtps_pd(_mm_loadu_ps(f)) }; }
    static PX_FORCE_INLINE Avx2FmaSpatial join(const double* a, const double* b)
    {
        return { _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(a)), _mm_loadu_pd(b), 1) };
    }
    static PX_FORCE_INLINE Avx2FmaSpatial splat(double v) { return { _mm256_set1_pd(v) }; }
    PX_FORCE_INLINE void split(double* a, double* b) const
    {
        _mm_storeu_pd(a, _mm256_castpd256_pd128(value));
        _mm_storeu_pd(b, _mm256_extractf128_pd(value, 1));
    }
    PX_FORCE_INLINE double sum() const
    {
        const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(value), _mm256_extractf128_pd(value, 1));
        return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
    }
    PX_FORCE_INLINE Avx2FmaSpatial operator+(const Avx2FmaSpatial& r) const { return { _mm256_add_pd(value, r.value) }; }
    PX_FORCE_INLINE Avx2FmaSpatial operator*(const Avx2FmaSpatial& r) const { return { _mm256_mul_pd(value, r.value) }; }
};

struct PatchVel2BodyAvx2Fma
{
    __m256d c0, c1, c2;
    AvbdMaterialVelocityDelta* a;
    AvbdMaterialVelocityDelta* b;

    PX_FORCE_INLINE PatchVel2BodyAvx2Fma(AvbdMaterialVelocityDelta* va, AvbdMaterialVelocityDelta* vb)
        : a(va), b(vb)
    {
        c0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(va->coordinate[0])), _mm_loadu_pd(vb->coordinate[0]), 1);
        c1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(va->coordinate[1])), _mm_loadu_pd(vb->coordinate[1]), 1);
        c2 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(va->coordinate[2])), _mm_loadu_pd(vb->coordinate[2]), 1);
    }

    PX_FORCE_INLINE PxReal speed(const AvbdMaterialAxis& axis) const
    {
        __m256d acc = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(axis.jacobian[0])), c0);
        acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(axis.jacobian[1])), c1, acc);
        acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(axis.jacobian[2])), c2, acc);
        const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
        return PxReal(axis.baseSpeed + _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair))));
    }

    PX_FORCE_INLINE void scatter(const AvbdMaterialAxis& axis, PxReal impulse)
    {
        if(!PxIsFinite(impulse) || PxAbs(impulse) < 1e-12f) return;
        const __m256d f = _mm256_set1_pd(double(impulse));
        c0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(axis.response[0])), f, c0);
        c1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(axis.response[1])), f, c1);
        c2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(axis.response[2])), f, c2);
    }

    PX_FORCE_INLINE void store() const
    {
        _mm_storeu_pd(a->coordinate[0], _mm256_castpd256_pd128(c0));
        _mm_storeu_pd(b->coordinate[0], _mm256_extractf128_pd(c0, 1));
        _mm_storeu_pd(a->coordinate[1], _mm256_castpd256_pd128(c1));
        _mm_storeu_pd(b->coordinate[1], _mm256_extractf128_pd(c1, 1));
        _mm_storeu_pd(a->coordinate[2], _mm256_castpd256_pd128(c2));
        _mm_storeu_pd(b->coordinate[2], _mm256_extractf128_pd(c2, 1));
    }
};

template<PxU32 Side>
struct PatchVel1BodyAvx2Fma
{
    __m128d c0, c1, c2;
    AvbdMaterialVelocityDelta* d;

    PX_FORCE_INLINE explicit PatchVel1BodyAvx2Fma(AvbdMaterialVelocityDelta* vd)
        : d(vd)
    {
        c0 = _mm_loadu_pd(vd->coordinate[0]);
        c1 = _mm_loadu_pd(vd->coordinate[1]);
        c2 = _mm_loadu_pd(vd->coordinate[2]);
    }

    static PX_FORCE_INLINE __m128d load2(const PxReal* f)
    {
        return _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(f + 2u * Side))));
    }

    PX_FORCE_INLINE PxReal speed(const AvbdMaterialAxis& axis) const
    {
        __m128d acc = _mm_mul_pd(load2(axis.jacobian[0]), c0);
        acc = _mm_fmadd_pd(load2(axis.jacobian[1]), c1, acc);
        acc = _mm_fmadd_pd(load2(axis.jacobian[2]), c2, acc);
        return PxReal(axis.baseSpeed + _mm_cvtsd_f64(_mm_add_sd(acc, _mm_unpackhi_pd(acc, acc))));
    }

    PX_FORCE_INLINE void scatter(const AvbdMaterialAxis& axis, PxReal impulse)
    {
        if(!PxIsFinite(impulse) || PxAbs(impulse) < 1e-12f) return;
        const __m128d f = _mm_set1_pd(double(impulse));
        c0 = _mm_fmadd_pd(load2(axis.response[0]), f, c0);
        c1 = _mm_fmadd_pd(load2(axis.response[1]), f, c1);
        c2 = _mm_fmadd_pd(load2(axis.response[2]), f, c2);
    }

    PX_FORCE_INLINE void store() const
    {
        _mm_storeu_pd(d->coordinate[0], c0);
        _mm_storeu_pd(d->coordinate[1], c1);
        _mm_storeu_pd(d->coordinate[2], c2);
    }
};

template<bool Measure, bool Friction>
PX_FORCE_INLINE void visitPatchAvx2Fma(AvbdContactMaterial& p, const AvbdMaterialPatch& patch,
    AvbdMaterialRow* states, AvbdMaterialResidual& residual)
{
    const bool dynA = patch.invMass[0] > 0.0f;
    const bool dynB = patch.invMass[1] > 0.0f && patch.body[1] != patch.body[0];
    const PxU32 end = patch.begin + patch.count;
    if(dynA && dynB)
    {
        PatchVel2BodyAvx2Fma v(&p.delta[patch.body[0]], &p.delta[patch.body[1]]);
        for(PxU32 i = patch.begin; i < end; ++i)
        {
            const AvbdMaterialPoint& point = p.points[i];
            contactMaterial::visitPoint<Measure, Friction>(v, states[point.state], point, residual);
        }
        if(!Measure) v.store();
    }
    else if(dynA)
    {
        PatchVel1BodyAvx2Fma<0> v(&p.delta[patch.body[0]]);
        for(PxU32 i = patch.begin; i < end; ++i)
        {
            const AvbdMaterialPoint& point = p.points[i];
            contactMaterial::visitPoint<Measure, Friction>(v, states[point.state], point, residual);
        }
        if(!Measure) v.store();
    }
    else if(dynB)
    {
        PatchVel1BodyAvx2Fma<1> v(&p.delta[patch.body[1]]);
        for(PxU32 i = patch.begin; i < end; ++i)
        {
            const AvbdMaterialPoint& point = p.points[i];
            contactMaterial::visitPoint<Measure, Friction>(v, states[point.state], point, residual);
        }
        if(!Measure) v.store();
    }
    else
    {
        contactMaterial::visit<Measure, Friction, Avx2FmaSpatial>(p, patch, states, residual);
    }
}

template<bool PhaseFriction>
inline void solveIndependentIslandPhaseAvx2Fma(
    AvbdContactMaterial& p, AvbdMaterialComponent& local, AvbdMaterialRow* states)
{
    AvbdMaterialResidual dummy;
    PxU32 iter = 0;
    PxU32 nextCheck = 1;
    const bool singlePatch = (local.end - local.begin == 1u);
    if(PhaseFriction && singlePatch)
    {
        const AvbdMaterialPatch& patch = p.patches[p.islandPatches[local.begin]];
        if(patch.count == 1u && contactMaterial::solveSinglePoint<Avx2FmaSpatial>(p, patch, states))
        {
            iter = 1u;
            AvbdMaterialResidual measured;
            visitPatchAvx2Fma<true, PhaseFriction>(p, patch, states, measured);
            local.residual = measured;
            if(measured.converged())
                return;
            nextCheck = 2u;
        }
    }
    while(iter < AVBD_MATERIAL_MAX_ITERS)
    {
        const PxU32 target = PxMin(AVBD_MATERIAL_MAX_ITERS, nextCheck);
        for(; iter < target; ++iter)
            for(PxU32 j = local.begin; j < local.end; ++j)
                visitPatchAvx2Fma<false, PhaseFriction>(p, p.patches[p.islandPatches[j]], states, dummy);
        if(iter >= AVBD_MATERIAL_MAX_ITERS && !p.measureFinal)
            break;
        AvbdMaterialResidual measured;
        for(PxU32 j = local.begin; j < local.end; ++j)
            visitPatchAvx2Fma<true, PhaseFriction>(p, p.patches[p.islandPatches[j]], states, measured);
        local.residual = measured;
        if(measured.converged())
            break;
        nextCheck = PxMin(AVBD_MATERIAL_MAX_ITERS, PxMax(1u, 2u * iter));
    }
}

template<bool Friction>
void runContactMaterialBatchAvx2Fma(AvbdMaterialBatch& args)
{
    auto& p = args.program;
    for(PxU32 i = args.begin; i < args.end; ++i)
    {
        AvbdMaterialResidual result;
        if(args.operation == AvbdMaterialBatch::IndependentIslands)
        {
            auto& job = p.jobs[p.coloredJobs() + i];
            for(PxU32 id = job.begin; id < job.end; ++id)
            {
                AvbdMaterialComponent& local = p.islands[id];
                bool hasBounce = false;
                for(PxU32 j = local.begin; j < local.end && !hasBounce; ++j)
                {
                    const AvbdMaterialPatch& patch = p.patches[p.islandPatches[j]];
                    for(PxU32 pt = patch.begin; pt < patch.begin + patch.count; ++pt)
                        if(args.states[p.points[pt].state].normalTarget > 0.0f)
                            { hasBounce = true; break; }
                }
                if(hasBounce)
                    solveIndependentIslandPhaseAvx2Fma<false>(p, local, args.states);
                solveIndependentIslandPhaseAvx2Fma<true>(p, local, args.states);
                local.certified = local.residual.converged();
                local.friction = true;
                result.include(local.residual.error, local.residual.scale);
            }
            job.residual = result;
        }
        else if(args.operation == AvbdMaterialBatch::Residual)
        {
            auto& job = p.jobs[i];
            for(PxU32 j = job.begin; j < job.end; ++j)
                visitPatchAvx2Fma<true, Friction>(p, p.patches[p.order[j]], args.states, result);
            job.residual = result;
        }
        else
        {
            for(PxU32 j = p.jobs[i].begin; j < p.jobs[i].end; ++j)
                visitPatchAvx2Fma<false, Friction>(p, p.patches[p.order[j]], args.states, result);
        }
    }
}

struct Fma8Vec3 { __m256 x, y, z; };

template<PxU32 Verts>
PX_FORCE_INLINE __m256 fmaLoadVertices(
    const PxReal (&px)[Verts][8], const PxReal (&py)[Verts][8], const PxReal (&pz)[Verts][8],
    __m256 signMask, __m256 maxVal, Fma8Vec3 (&out)[Verts])
{
    __m256 finiteMask = _mm256_cmp_ps(_mm256_setzero_ps(), _mm256_setzero_ps(), _CMP_EQ_OQ);
    for(PxU32 v = 0; v < Verts; ++v)
    {
        out[v] = { _mm256_loadu_ps(px[v]), _mm256_loadu_ps(py[v]), _mm256_loadu_ps(pz[v]) };
        finiteMask = _mm256_and_ps(finiteMask, _mm256_cmp_ps(_mm256_andnot_ps(signMask, out[v].x), maxVal, _CMP_LE_OQ));
        finiteMask = _mm256_and_ps(finiteMask, _mm256_cmp_ps(_mm256_andnot_ps(signMask, out[v].y), maxVal, _CMP_LE_OQ));
        finiteMask = _mm256_and_ps(finiteMask, _mm256_cmp_ps(_mm256_andnot_ps(signMask, out[v].z), maxVal, _CMP_LE_OQ));
    }
    return finiteMask;
}

PX_FORCE_INLINE Fma8Vec3 fmaSub(const Fma8Vec3& a, const Fma8Vec3& b)
{
    return { _mm256_sub_ps(a.x, b.x), _mm256_sub_ps(a.y, b.y), _mm256_sub_ps(a.z, b.z) };
}
PX_FORCE_INLINE Fma8Vec3 fmaMul(const Fma8Vec3& a, __m256 b)
{
    return { _mm256_mul_ps(a.x, b), _mm256_mul_ps(a.y, b), _mm256_mul_ps(a.z, b) };
}
PX_FORCE_INLINE Fma8Vec3 fmaMadd(const Fma8Vec3& a, __m256 s, const Fma8Vec3& b)
{
    return { _mm256_fmadd_ps(a.x, s, b.x), _mm256_fmadd_ps(a.y, s, b.y), _mm256_fmadd_ps(a.z, s, b.z) };
}
PX_FORCE_INLINE __m256 fmaDot(const Fma8Vec3& a, const Fma8Vec3& b)
{
    return _mm256_fmadd_ps(a.z, b.z, _mm256_fmadd_ps(a.y, b.y, _mm256_mul_ps(a.x, b.x)));
}
PX_FORCE_INLINE Fma8Vec3 fmaCross(const Fma8Vec3& a, const Fma8Vec3& b)
{
    return {
        _mm256_fmsub_ps(a.y, b.z, _mm256_mul_ps(a.z, b.y)),
        _mm256_fmsub_ps(a.z, b.x, _mm256_mul_ps(a.x, b.z)),
        _mm256_fmsub_ps(a.x, b.y, _mm256_mul_ps(a.y, b.x))
    };
}
PX_FORCE_INLINE __m256 fmaLaneBitMask(PxU32 count)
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
PX_FORCE_INLINE float fmaSum8Mask(__m256 v, __m256 bitMask)
{
    const __m256 masked = _mm256_and_ps(v, bitMask);
    const __m128 hi = _mm256_extractf128_ps(masked, 1);
    const __m128 lo = _mm256_castps256_ps128(masked);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
PX_FORCE_INLINE void fmaSum4x8(__m256 a, __m256 b, __m256 c, __m256 d, __m256 bitMask,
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
PX_FORCE_INLINE __m256 fmaRsqrtNr(__m256 x)
{
    const __m256 r = _mm256_rsqrt_ps(x);
    const __m256 xr = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), r);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(xr, r, _mm256_set1_ps(1.5f)));
}
PX_FORCE_INLINE float fmaMin8(__m256 m)
{
    const __m128 hi = _mm256_extractf128_ps(m, 1);
    const __m128 lo = _mm256_castps256_ps128(m);
    __m128 s = _mm_min_ps(lo, hi);
    s = _mm_min_ps(s, _mm_movehl_ps(s, s));
    s = _mm_min_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

void avbdMembraneBatch8FmaImpl(AvbdMembraneBatch8Args& a, float)
{
    auto& o = a.output;
    if(!a.count) { o.clear(); return; }
    o.valid = true;
    for(PxU32 i = 0; i < a.count; ++i)
    {
        if(a.corner[i] >= 3u || !(a.rest[i]->area > 0 && a.mu[i] > 0 && a.mu[i] + a.lambda[i] > 0))
        {
            o.valid = false;
            return;
        }
    }
    const __m256 signMask = _mm256_set1_ps(-0.0f);
    const __m256 maxVal = _mm256_set1_ps(PX_MAX_F32);
    Fma8Vec3 x[3];
    if(_mm256_movemask_ps(fmaLoadVertices(a.px, a.py, a.pz, signMask, maxVal, x)) != 0xff)
    {
        o.valid = false;
        return;
    }
    float coeff[8][8];
    for(PxU32 lane = 0; lane < 8; ++lane)
    {
        const PxU32 i = lane < a.count ? lane : 0u;
        const auto& r = *a.rest[i];
        coeff[0][lane] = float(r.shape[1].x);
        coeff[1][lane] = float(r.shape[2].x);
        coeff[2][lane] = float(r.shape[1].y);
        coeff[3][lane] = float(r.shape[2].y);
        coeff[4][lane] = float(a.mu[i] * r.area);
        coeff[5][lane] = float(a.lambda[i] * r.area);
        const auto shape = r.shape[a.corner[i]];
        coeff[6][lane] = float(shape.x);
        coeff[7][lane] = float(shape.y);
    }
    __m256 c[8];
    for(PxU32 i = 0; i < 8; ++i) c[i] = _mm256_loadu_ps(coeff[i]);
    const Fma8Vec3 e = fmaSub(x[1], x[0]), f = fmaSub(x[2], x[0]);
    const Fma8Vec3 F0 = fmaMadd(f, c[1], fmaMul(e, c[0]));
    const Fma8Vec3 F1 = fmaMadd(f, c[3], fmaMul(e, c[2]));
    const __m256 one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f), eighth = _mm256_set1_ps(0.125f);
    const __m256 u = c[4], l = c[5], s = c[6], t = c[7];
    const __m256 aa = _mm256_sub_ps(fmaDot(F0, F0), one);
    const __m256 bb = _mm256_sub_ps(fmaDot(F1, F1), one);
    const __m256 ab = fmaDot(F0, F1);
    const __m256 trace = _mm256_add_ps(aa, bb);
    const Fma8Vec3 area = fmaCross(F0, F1);
    const __m256 area2 = fmaDot(area, area);
    o.valid = _mm256_movemask_ps(_mm256_cmp_ps(area2, _mm256_setzero_ps(), _CMP_GT_OQ)) == 0xff;
    const __m256 halfLTrace = _mm256_mul_ps(_mm256_mul_ps(half, l), trace);
    const __m256 ua = _mm256_fmadd_ps(u, aa, halfLTrace);
    const __m256 ub = _mm256_fmadd_ps(u, bb, halfLTrace);
    const __m256 uc = _mm256_mul_ps(u, ab);
    const Fma8Vec3 gradient = fmaMadd(
        F1, _mm256_fmadd_ps(s, uc, _mm256_mul_ps(t, ub)),
        fmaMul(F0, _mm256_fmadd_ps(s, ua, _mm256_mul_ps(t, uc))));
    const Fma8Vec3 w = fmaMadd(F1, t, fmaMul(F0, s));
    const __m256 ss = _mm256_fmadd_ps(s, s, _mm256_mul_ps(t, t));
    const __m256 d = _mm256_mul_ps(u, ss), q = _mm256_add_ps(u, l);
    const auto metric = [&](__m256 ax, __m256 ay, __m256 bx, __m256 by, __m256 wx, __m256 wy)
    {
        return _mm256_fmadd_ps(_mm256_fmadd_ps(ax, ay, _mm256_mul_ps(bx, by)), d, _mm256_mul_ps(_mm256_mul_ps(wx, wy), q));
    };
    const __m256 ab2 = _mm256_mul_ps(ab, ab);
    const __m256 energy = _mm256_fmadd_ps(
        _mm256_mul_ps(quarter, u), _mm256_fmadd_ps(aa, aa, _mm256_fmadd_ps(bb, bb, _mm256_add_ps(ab2, ab2))),
        _mm256_mul_ps(_mm256_mul_ps(eighth, l), _mm256_mul_ps(trace, trace)));
    const Fma8Vec3 cubic = fmaMul(w, _mm256_mul_ps(_mm256_fmadd_ps(half, l, u), ss));
    const __m256 bitMask = fmaLaneBitMask(a.count);
    const __m256 geometric = _mm256_fmadd_ps(
        ua, _mm256_mul_ps(s, s),
        _mm256_fmadd_ps(ub, _mm256_mul_ps(t, t), _mm256_mul_ps(_mm256_add_ps(uc, uc), _mm256_mul_ps(s, t))));
    const __m256 quarticV = _mm256_mul_ps(_mm256_fmadd_ps(quarter, u, _mm256_mul_ps(eighth, l)), _mm256_mul_ps(ss, ss));
    float energyOut, gxOut, gyOut, gzOut;
    float xxOut, yyOut, zzOut, xyOut;
    float xzOut, yzOut, fullOut, positiveOut;
    float cxOut, cyOut, czOut, quarticOut;
    fmaSum4x8(energy, gradient.x, gradient.y, gradient.z, bitMask, energyOut, gxOut, gyOut, gzOut);
    fmaSum4x8(
        metric(F0.x, F0.x, F1.x, F1.x, w.x, w.x),
        metric(F0.y, F0.y, F1.y, F1.y, w.y, w.y),
        metric(F0.z, F0.z, F1.z, F1.z, w.z, w.z),
        metric(F0.x, F0.y, F1.x, F1.y, w.x, w.y),
        bitMask, xxOut, yyOut, zzOut, xyOut);
    fmaSum4x8(
        metric(F0.x, F0.z, F1.x, F1.z, w.x, w.z),
        metric(F0.y, F0.z, F1.y, F1.z, w.y, w.z),
        geometric, _mm256_max_ps(geometric, _mm256_setzero_ps()),
        bitMask, xzOut, yzOut, fullOut, positiveOut);
    fmaSum4x8(cubic.x, cubic.y, cubic.z, quarticV, bitMask, cxOut, cyOut, czOut, quarticOut);
    if(!PxIsFinite(energyOut) || !PxIsFinite(gxOut) || !PxIsFinite(gyOut) || !PxIsFinite(gzOut) ||
       !PxIsFinite(xxOut) || !PxIsFinite(yyOut) || !PxIsFinite(zzOut) || !PxIsFinite(xyOut) ||
       !PxIsFinite(xzOut) || !PxIsFinite(yzOut) || !PxIsFinite(fullOut) || !PxIsFinite(positiveOut) ||
       !PxIsFinite(cxOut) || !PxIsFinite(cyOut) || !PxIsFinite(czOut) || !PxIsFinite(quarticOut))
        o.valid = false;
    o.energy = energyOut;
    o.gradient = AvbdNodalVec3(gxOut, gyOut, gzOut);
    o.metric = AvbdNodalMat33(AvbdNodalVec3(xxOut + positiveOut, xyOut, xzOut), AvbdNodalVec3(xyOut, yyOut + positiveOut, yzOut), AvbdNodalVec3(xzOut, yzOut, zzOut + positiveOut));
    o.polynomialMetric = AvbdNodalMat33(AvbdNodalVec3(xxOut + fullOut, xyOut, xzOut), AvbdNodalVec3(xyOut, yyOut + fullOut, yzOut), AvbdNodalVec3(xzOut, yzOut, zzOut + fullOut));
    o.cubic = AvbdNodalVec3(cxOut, cyOut, czOut);
    o.quartic = quarticOut;
}

void avbdHingeBatch8FmaImpl(AvbdHingeBatch8Args& a, float)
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
    Fma8Vec3 x[4];
    if(_mm256_movemask_ps(fmaLoadVertices(a.px, a.py, a.pz, signMask, maxVal, x)) != 0xff) out.valid = false;
    float stiffness[8], cosines[8], sines[8], w[4][8] = {};
    for(PxU32 lane = 0; lane < 8; ++lane)
    {
        const PxU32 i = lane < a.count ? lane : 0u;
        const auto& r = *a.rest[i];
        stiffness[lane] = float(a.bending[i] * r.length);
        cosines[lane] = float(r.restCos);
        sines[lane] = float(r.restSin);
        if(!a.energyOnly && a.corner[i] < 4u) w[a.corner[i]][lane] = 1.0f;
    }
    const Fma8Vec3 e = fmaSub(x[0], x[2]), f = fmaSub(x[1], x[2]), h = fmaSub(x[3], x[2]);
    const Fma8Vec3 raw0 = fmaCross(h, e), raw1 = fmaCross(f, h);
    const __m256 r0sq = fmaDot(raw0, raw0);
    const __m256 r1sq = fmaDot(raw1, raw1);
    const float minRsq = fmaMin8(_mm256_min_ps(r0sq, r1sq));
    if(!(minRsq > 0.0f) || !PxIsFinite(minRsq))
    {
        out.areaRatio = 0.0f;
        out.valid = false;
        return;
    }
    out.areaRatio = PxSqrt(minRsq);
    const __m256 invR0 = fmaRsqrtNr(r0sq), invR1 = fmaRsqrtNr(r1sq);
    const Fma8Vec3 n0 = fmaMul(raw0, invR0), n1 = fmaMul(raw1, invR1);
    const __m256 k = _mm256_loadu_ps(stiffness), rc = _mm256_loadu_ps(cosines), rs = _mm256_loadu_ps(sines);
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    const __m256 bitMask = fmaLaneBitMask(a.count);
    if(a.energyOnly)
    {
        const __m256 flatMask = _mm256_and_ps(_mm256_cmp_ps(rc, one, _CMP_EQ_OQ), _mm256_cmp_ps(rs, zero, _CMP_EQ_OQ));
        if(_mm256_movemask_ps(flatMask) == 0xff)
        {
            const Fma8Vec3 diff = fmaSub(n0, n1);
            const __m256 energy = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), k), fmaDot(diff, diff));
            const float energyOut = fmaSum8Mask(energy, bitMask);
            if(!PxIsFinite(energyOut)) out.valid = false;
            out.energy = energyOut;
            return;
        }
    }
    const __m256 hSq = fmaDot(h, h);
    const float minHsq = fmaMin8(hSq);
    if(!(minHsq > 0.0f) || !PxIsFinite(minHsq))
    {
        out.valid = false;
        return;
    }
    const __m256 invLen = fmaRsqrtNr(hSq);
    const __m256 length = _mm256_mul_ps(hSq, invLen);
    const Fma8Vec3 axis = fmaMul(h, invLen);
    const __m256 cosine = fmaDot(n0, n1), sine = fmaDot(axis, fmaCross(n0, n1));
    const __m256 dc = _mm256_sub_ps(cosine, rc), ds = _mm256_sub_ps(sine, rs);
    const __m256 energy = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), k), _mm256_fmadd_ps(dc, dc, _mm256_mul_ps(ds, ds)));
    const float energyOut = fmaSum8Mask(energy, bitMask);
    if(!PxIsFinite(energyOut)) out.valid = false;
    out.energy = energyOut;
    if(a.energyOnly) return;
    const __m256 w0 = _mm256_loadu_ps(w[0]), w1 = _mm256_loadu_ps(w[1]), w2 = _mm256_loadu_ps(w[2]), w3 = _mm256_loadu_ps(w[3]);
    const __m256 edge = _mm256_sub_ps(w3, w2);
    const __m256 d0 = _mm256_mul_ps(_mm256_fmsub_ps(edge, fmaDot(axis, e), _mm256_mul_ps(_mm256_sub_ps(w0, w2), length)), invR0);
    const __m256 d1 = _mm256_mul_ps(_mm256_fmsub_ps(edge, fmaDot(axis, f), _mm256_mul_ps(_mm256_sub_ps(w1, w2), length)), invR1);
    const Fma8Vec3 theta = fmaMadd(n1, d1, fmaMul(n0, d0));
    const Fma8Vec3 gradient = fmaMul(theta, _mm256_mul_ps(k, _mm256_fmsub_ps(sine, rc, _mm256_mul_ps(cosine, rs))));
    if(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(signMask, length), maxVal, _CMP_LE_OQ)) != 0xff)
        out.valid = false;
    float gxOut, gyOut, gzOut, xxOut, yyOut, zzOut, xyOut, xzOut, yzOut;
    fmaSum4x8(gradient.x, gradient.y, gradient.z, _mm256_mul_ps(_mm256_mul_ps(theta.x, theta.x), k),
        bitMask, gxOut, gyOut, gzOut, xxOut);
    fmaSum4x8(_mm256_mul_ps(_mm256_mul_ps(theta.y, theta.y), k), _mm256_mul_ps(_mm256_mul_ps(theta.z, theta.z), k),
        _mm256_mul_ps(_mm256_mul_ps(theta.x, theta.y), k), _mm256_mul_ps(_mm256_mul_ps(theta.x, theta.z), k),
        bitMask, yyOut, zzOut, xyOut, xzOut);
    yzOut = fmaSum8Mask(_mm256_mul_ps(_mm256_mul_ps(theta.y, theta.z), k), bitMask);
    if(!PxIsFinite(gxOut) || !PxIsFinite(gyOut) || !PxIsFinite(gzOut) ||
       !PxIsFinite(xxOut) || !PxIsFinite(yyOut) || !PxIsFinite(zzOut) ||
       !PxIsFinite(xyOut) || !PxIsFinite(xzOut) || !PxIsFinite(yzOut))
        out.valid = false;
    out.gradient = AvbdNodalVec3(gxOut, gyOut, gzOut);
    out.metric = AvbdNodalMat33(AvbdNodalVec3(xxOut, xyOut, xzOut), AvbdNodalVec3(xyOut, yyOut, yzOut), AvbdNodalVec3(xzOut, yzOut, zzOut));
}

void avbdVolumeBatch8FmaImpl(AvbdVolumeBatch8Args& a, float)
{
    auto& o = a.output;
    if(!a.count) { o.clear(); return; }
    o.valid = true;
    for(PxU32 i = 0; i < a.count; ++i)
    {
        if(a.corner[i] >= 4u || !(a.rest[i]->volume > 0 && a.mu[i] > 0 && a.lambda[i] + (2.0f / 3.0f) * a.mu[i] > 0))
        {
            o.valid = false;
            return;
        }
    }
    const __m256 signMask = _mm256_set1_ps(-0.0f);
    const __m256 maxVal = _mm256_set1_ps(PX_MAX_F32);
    Fma8Vec3 x[4];
    if(_mm256_movemask_ps(fmaLoadVertices(a.px, a.py, a.pz, signMask, maxVal, x)) != 0xff)
    {
        o.valid = false;
        return;
    }

    float sh[15][8];
    for(PxU32 lane = 0; lane < 8; ++lane)
    {
        const PxU32 i = lane < a.count ? lane : 0u;
        const auto& r = *a.rest[i];
        sh[0][lane] = float(r.shape[1].x); sh[1][lane] = float(r.shape[2].x); sh[2][lane] = float(r.shape[3].x);
        sh[3][lane] = float(r.shape[1].y); sh[4][lane] = float(r.shape[2].y); sh[5][lane] = float(r.shape[3].y);
        sh[6][lane] = float(r.shape[1].z); sh[7][lane] = float(r.shape[2].z); sh[8][lane] = float(r.shape[3].z);
        const auto sc = r.shape[a.corner[i]];
        sh[9][lane]  = float(sc.x); sh[10][lane] = float(sc.y); sh[11][lane] = float(sc.z);
        sh[12][lane] = float(r.volume);
        sh[13][lane] = float(a.mu[i]);
        sh[14][lane] = float(a.lambda[i]);
    }
    const Fma8Vec3 e0 = fmaSub(x[1], x[0]), e1 = fmaSub(x[2], x[0]), e2 = fmaSub(x[3], x[0]);
    const Fma8Vec3 F0 = fmaMadd(e2, _mm256_loadu_ps(sh[2]), fmaMadd(e1, _mm256_loadu_ps(sh[1]), fmaMul(e0, _mm256_loadu_ps(sh[0]))));
    const Fma8Vec3 F1 = fmaMadd(e2, _mm256_loadu_ps(sh[5]), fmaMadd(e1, _mm256_loadu_ps(sh[4]), fmaMul(e0, _mm256_loadu_ps(sh[3]))));
    const Fma8Vec3 F2 = fmaMadd(e2, _mm256_loadu_ps(sh[8]), fmaMadd(e1, _mm256_loadu_ps(sh[7]), fmaMul(e0, _mm256_loadu_ps(sh[6]))));

    const Fma8Vec3 C0 = fmaCross(F1, F2);
    const Fma8Vec3 C1 = fmaCross(F2, F0);
    const Fma8Vec3 C2 = fmaCross(F0, F1);

    const __m256 J = fmaDot(F0, C0);
    const __m256 zero = _mm256_setzero_ps();
    if(_mm256_movemask_ps(_mm256_cmp_ps(J, zero, _CMP_GT_OQ)) != 0xff)
    {
        o.valid = false;
        return;
    }

    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 three = _mm256_set1_ps(3.0f);
    const __m256 d = _mm256_sub_ps(J, one);
    const __m256 sx = _mm256_loadu_ps(sh[9]), sy = _mm256_loadu_ps(sh[10]), sz = _mm256_loadu_ps(sh[11]);
    const __m256 vol = _mm256_loadu_ps(sh[12]);
    const __m256 mu = _mm256_loadu_ps(sh[13]);
    const __m256 lam = _mm256_loadu_ps(sh[14]);
    const __m256 bulk = _mm256_add_ps(lam, mu);

    const __m256 norm = _mm256_add_ps(_mm256_add_ps(fmaDot(F0, F0), fmaDot(F1, F1)), fmaDot(F2, F2));
    __m256 energy = _mm256_mul_ps(vol,
        _mm256_fmadd_ps(_mm256_mul_ps(half, bulk), _mm256_mul_ps(d, d),
            _mm256_fmsub_ps(_mm256_mul_ps(half, mu), _mm256_sub_ps(norm, three), _mm256_mul_ps(mu, d))));

    const Fma8Vec3 Fs = fmaMadd(F2, sz, fmaMadd(F1, sy, fmaMul(F0, sx)));
    const Fma8Vec3 g  = fmaMadd(C2, sz, fmaMadd(C1, sy, fmaMul(C0, sx)));

    const __m256 muVol = _mm256_mul_ps(mu, vol);
    const __m256 bulkVol = _mm256_mul_ps(bulk, vol);
    // Compute (Fs - g) * mu + g * (bulk * d) to avoid catastrophic cancellation at F = R.
    Fma8Vec3 grad = fmaMul(fmaMadd(g, _mm256_mul_ps(bulk, d), fmaMul(fmaSub(Fs, g), mu)), vol);

    const __m256 ss = _mm256_fmadd_ps(sz, sz, _mm256_fmadd_ps(sy, sy, _mm256_mul_ps(sx, sx)));
    const __m256 diagM = _mm256_mul_ps(muVol, ss);
    __m256 mxx = _mm256_fmadd_ps(bulkVol, _mm256_mul_ps(g.x, g.x), diagM);
    __m256 myy = _mm256_fmadd_ps(bulkVol, _mm256_mul_ps(g.y, g.y), diagM);
    __m256 mzz = _mm256_fmadd_ps(bulkVol, _mm256_mul_ps(g.z, g.z), diagM);
    __m256 mxy = _mm256_mul_ps(bulkVol, _mm256_mul_ps(g.x, g.y));
    __m256 mxz = _mm256_mul_ps(bulkVol, _mm256_mul_ps(g.x, g.z));
    __m256 myz = _mm256_mul_ps(bulkVol, _mm256_mul_ps(g.y, g.z));

    __m256 geom = zero;
    Fma8Vec3 cubic = { zero, zero, zero };
    __m256 quarticV = zero;

    if(a.hasViscosity)
    {
        float sm[7][8];
        for(PxU32 lane = 0; lane < 8; ++lane)
        {
            const PxU32 i = lane < a.count ? lane : 0u;
            const AvbdNodalMat33* m0 = a.startMetric[i];
            if(m0 && a.viscosity[i] > 0.0f)
            {
                sm[0][lane] = float(m0->column0.x);
                sm[1][lane] = float(m0->column0.y);
                sm[2][lane] = float(m0->column0.z);
                sm[3][lane] = float(m0->column1.y);
                sm[4][lane] = float(m0->column1.z);
                sm[5][lane] = float(m0->column2.z);
                sm[6][lane] = float(a.viscosity[i] * a.rest[i]->volume);
            }
            else
            {
                sm[0][lane] = sm[1][lane] = sm[2][lane] = sm[3][lane] = sm[4][lane] = sm[5][lane] = sm[6][lane] = 0.0f;
            }
        }
        const __m256 d00 = _mm256_mul_ps(half, _mm256_sub_ps(fmaDot(F0, F0), _mm256_loadu_ps(sm[0])));
        const __m256 d01 = _mm256_mul_ps(half, _mm256_sub_ps(fmaDot(F0, F1), _mm256_loadu_ps(sm[1])));
        const __m256 d02 = _mm256_mul_ps(half, _mm256_sub_ps(fmaDot(F0, F2), _mm256_loadu_ps(sm[2])));
        const __m256 d11 = _mm256_mul_ps(half, _mm256_sub_ps(fmaDot(F1, F1), _mm256_loadu_ps(sm[3])));
        const __m256 d12 = _mm256_mul_ps(half, _mm256_sub_ps(fmaDot(F1, F2), _mm256_loadu_ps(sm[4])));
        const __m256 d22 = _mm256_mul_ps(half, _mm256_sub_ps(fmaDot(F2, F2), _mm256_loadu_ps(sm[5])));
        const __m256 vScale = _mm256_loadu_ps(sm[6]);

        const __m256 tr = _mm256_add_ps(_mm256_add_ps(d00, d11), d22);
        const __m256 twoMu = _mm256_add_ps(mu, mu);
        const __m256 lamTr = _mm256_mul_ps(lam, tr);
        const __m256 st00 = _mm256_fmadd_ps(twoMu, d00, lamTr);
        const __m256 st11 = _mm256_fmadd_ps(twoMu, d11, lamTr);
        const __m256 st22 = _mm256_fmadd_ps(twoMu, d22, lamTr);
        const __m256 st01 = _mm256_mul_ps(twoMu, d01);
        const __m256 st02 = _mm256_mul_ps(twoMu, d02);
        const __m256 st12 = _mm256_mul_ps(twoMu, d12);

        const __m256 offSq = _mm256_fmadd_ps(d12, d12, _mm256_fmadd_ps(d02, d02, _mm256_mul_ps(d01, d01)));
        const __m256 diffFrob = _mm256_fmadd_ps(d22, d22, _mm256_fmadd_ps(d11, d11, _mm256_fmadd_ps(d00, d00, _mm256_add_ps(offSq, offSq))));
        energy = _mm256_fmadd_ps(vScale,
            _mm256_fmadd_ps(mu, diffFrob, _mm256_mul_ps(_mm256_mul_ps(half, lam), _mm256_mul_ps(tr, tr))),
            energy);

        const __m256 sts0 = _mm256_fmadd_ps(st02, sz, _mm256_fmadd_ps(st01, sy, _mm256_mul_ps(st00, sx)));
        const __m256 sts1 = _mm256_fmadd_ps(st12, sz, _mm256_fmadd_ps(st11, sy, _mm256_mul_ps(st01, sx)));
        const __m256 sts2 = _mm256_fmadd_ps(st22, sz, _mm256_fmadd_ps(st12, sy, _mm256_mul_ps(st02, sx)));

        const Fma8Vec3 Fsts = fmaMadd(F2, sts2, fmaMadd(F1, sts1, fmaMul(F0, sts0)));
        grad = fmaMadd(Fsts, vScale, grad);

        const __m256 kMuSs = _mm256_mul_ps(_mm256_mul_ps(vScale, mu), ss);
        const __m256 kBulk = _mm256_mul_ps(vScale, bulk);
        const auto addFFt = [&](__m256 fx, __m256 fy, __m256 gx, __m256 gy, __m256 hx, __m256 hy, __m256 wx, __m256 wy, __m256& dst)
        {
            const __m256 fft = _mm256_fmadd_ps(hx, hy, _mm256_fmadd_ps(gx, gy, _mm256_mul_ps(fx, fy)));
            dst = _mm256_fmadd_ps(kMuSs, fft, _mm256_fmadd_ps(kBulk, _mm256_mul_ps(wx, wy), dst));
        };
        addFFt(F0.x, F0.x, F1.x, F1.x, F2.x, F2.x, Fs.x, Fs.x, mxx);
        addFFt(F0.y, F0.y, F1.y, F1.y, F2.y, F2.y, Fs.y, Fs.y, myy);
        addFFt(F0.z, F0.z, F1.z, F1.z, F2.z, F2.z, Fs.z, Fs.z, mzz);
        addFFt(F0.x, F0.y, F1.x, F1.y, F2.x, F2.y, Fs.x, Fs.y, mxy);
        addFFt(F0.x, F0.z, F1.x, F1.z, F2.x, F2.z, Fs.x, Fs.z, mxz);
        addFFt(F0.y, F0.z, F1.y, F1.z, F2.y, F2.z, Fs.y, Fs.z, myz);

        geom = _mm256_mul_ps(vScale, _mm256_fmadd_ps(sz, sts2, _mm256_fmadd_ps(sy, sts1, _mm256_mul_ps(sx, sts0))));
        cubic = fmaMul(Fs, _mm256_mul_ps(_mm256_mul_ps(vScale, _mm256_fmadd_ps(half, lam, mu)), ss));
        quarticV = _mm256_mul_ps(_mm256_mul_ps(vScale, _mm256_fmadd_ps(_mm256_set1_ps(0.25f), mu, _mm256_mul_ps(_mm256_set1_ps(0.125f), lam))),
            _mm256_mul_ps(ss, ss));
    }

    const __m256 bitMask = fmaLaneBitMask(a.count);
    float energyOut, gxOut, gyOut, gzOut;
    float xxOut, yyOut, zzOut, xyOut;
    float xzOut, yzOut, fullOut = 0.0f, positiveOut = 0.0f;
    float cxOut = 0.0f, cyOut = 0.0f, czOut = 0.0f, quarticOut = 0.0f;
    fmaSum4x8(energy, grad.x, grad.y, grad.z, bitMask, energyOut, gxOut, gyOut, gzOut);
    fmaSum4x8(mxx, myy, mzz, mxy, bitMask, xxOut, yyOut, zzOut, xyOut);
    if(a.hasViscosity)
    {
        fmaSum4x8(mxz, myz, geom, _mm256_max_ps(geom, zero), bitMask, xzOut, yzOut, fullOut, positiveOut);
        fmaSum4x8(cubic.x, cubic.y, cubic.z, quarticV, bitMask, cxOut, cyOut, czOut, quarticOut);
    }
    else
    {
        xzOut = fmaSum8Mask(mxz, bitMask);
        yzOut = fmaSum8Mask(myz, bitMask);
    }

    if(!PxIsFinite(energyOut) || !PxIsFinite(gxOut) || !PxIsFinite(gyOut) || !PxIsFinite(gzOut) ||
       !PxIsFinite(xxOut) || !PxIsFinite(yyOut) || !PxIsFinite(zzOut) || !PxIsFinite(xyOut) ||
       !PxIsFinite(xzOut) || !PxIsFinite(yzOut) || !PxIsFinite(fullOut) || !PxIsFinite(positiveOut) ||
       !PxIsFinite(cxOut) || !PxIsFinite(cyOut) || !PxIsFinite(czOut) || !PxIsFinite(quarticOut))
        o.valid = false;

    o.energy = energyOut;
    o.gradient = AvbdNodalVec3(gxOut, gyOut, gzOut);
    o.metric = AvbdNodalMat33(
        AvbdNodalVec3(xxOut + positiveOut, xyOut, xzOut),
        AvbdNodalVec3(xyOut, yyOut + positiveOut, yzOut),
        AvbdNodalVec3(xzOut, yzOut, zzOut + positiveOut));
    o.polynomialMetric = AvbdNodalMat33(
        AvbdNodalVec3(xxOut + fullOut, xyOut, xzOut),
        AvbdNodalVec3(xyOut, yyOut + fullOut, yzOut),
        AvbdNodalVec3(xzOut, yzOut, zzOut + fullOut));
    o.cubic = AvbdNodalVec3(cxOut, cyOut, czOut);
    o.quartic = quarticOut;
}

template<class T> void avbdMembraneBatch8FmaImpl(AvbdMembraneBatch8Args& a, T)
{
    AvbdMembraneBatch8Kernel<T>::sample(a);
}
template<class T> void avbdHingeBatch8FmaImpl(AvbdHingeBatch8Args& a, T)
{
    AvbdHingeBatch8Kernel<T>::sample(a);
}
template<class T> void avbdVolumeBatch8FmaImpl(AvbdVolumeBatch8Args& a, T)
{
    AvbdVolumeBatch8Kernel<T>::sample(a);
}

} // namespace

void avbdContactMaterialAvx2Fma(void* data)
{
    AvbdMaterialBatch& args = *static_cast<AvbdMaterialBatch*>(data);
    if(args.program.friction) runContactMaterialBatchAvx2Fma<true>(args);
    else runContactMaterialBatchAvx2Fma<false>(args);
}

void avbdRankOneAvx2Fma(void* data)
{
    const AvbdRankOneArgs& a = *static_cast<AvbdRankOneArgs*>(data);
    const PxReal j[6] = { a.linear.x, a.linear.y, a.linear.z, a.angular.x, a.angular.y, a.angular.z };
    const __m256 head = _mm256_setr_ps(j[0], j[1], j[2], j[3], j[4], j[5], j[0], j[1]);
    const __m128 tail = _mm_loadu_ps(j + 2);
    for(PxU32 r = 0; r < 6; r += 2)
    {
        const __m256 even = _mm256_set1_ps(a.scale * j[r]), odd = _mm256_set1_ps(a.scale * j[r + 1]);
        PxReal* x = a.matrix[r]; PxReal* y = a.matrix[r + 1] + 2;
        const __m256 weights = _mm256_blend_ps(even, odd, 0xc0);
        _mm256_storeu_ps(x, _mm256_fmadd_ps(weights, head, _mm256_loadu_ps(x)));
        _mm_storeu_ps(y, _mm_fmadd_ps(_mm256_castps256_ps128(odd), tail, _mm_loadu_ps(y)));
    }
}

void avbdMembraneBatch8Avx2Fma(void* data)
{
    avbdMembraneBatch8FmaImpl(*static_cast<AvbdMembraneBatch8Args*>(data), AvbdNodalReal(0));
}

void avbdHingeBatch8Avx2Fma(void* data)
{
    avbdHingeBatch8FmaImpl(*static_cast<AvbdHingeBatch8Args*>(data), AvbdNodalReal(0));
}

void avbdVolumeBatch8Avx2Fma(void* data)
{
    avbdVolumeBatch8FmaImpl(*static_cast<AvbdVolumeBatch8Args*>(data), AvbdNodalReal(0));
}

} }
