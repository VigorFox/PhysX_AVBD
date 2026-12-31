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

#ifndef DY_AVBD_CONTACT_MATERIAL_H
#define DY_AVBD_CONTACT_MATERIAL_H

#include "DyAvbdVelocityContact.h"
#include "foundation/PxArray.h"
#include "foundation/PxVec3.h"
#include "foundation/PxBitUtils.h"
#if PX_X64
#include <emmintrin.h>
#elif PX_A64 && PX_NEON
#include <arm_neon.h>
#endif

namespace physx { namespace Dy {

struct AvbdMaterialVelocityDelta
{
    // One adjacent pair per coordinate can be loaded by either SIMD width.
    // Pad to 64 bytes so distinct bodies do not false-share a cache line across cores.
    double coordinate[3][2] = {};
    double pad[2] = {};
    void addLinear(const PxVec3& value, double scale=1.)
    {
        for(PxU32 k=0;k<3;++k) coordinate[k][0]+=double(value[k])*scale;
    }
    void addAngular(const PxVec3& value, double scale=1.)
    {
        for(PxU32 k=0;k<3;++k) coordinate[k][1]+=double(value[k])*scale;
    }
    PxVec3 linearPx() const {return PxVec3(PxReal(coordinate[0][0]),PxReal(coordinate[1][0]),PxReal(coordinate[2][0]));}
    PxVec3 angularPx() const {return PxVec3(PxReal(coordinate[0][1]),PxReal(coordinate[1][1]),PxReal(coordinate[2][1]));}
};

// A span only shares writable endpoints. Every point retains its own arms,
// Jacobians, force limit, two tangents and original NP row identity.
struct AvbdMaterialPatch
{
    PxU32 begin, count, body[2];
    PxReal invMass[2];
};

struct AvbdMaterialComponent
{
    PxU32 begin, end;  // Patch span inside islandPatches.
    AvbdMaterialResidual residual;
    bool certified = false;
    bool friction = false;
};

struct AvbdMaterialJob
{
    PxU32 begin, end;
    AvbdMaterialResidual residual;
};

struct AvbdMaterialCoopSlot
{
    PxI32 cursor;
    PxI32 done;
    PxI32 flag;
    PxI32 pad[13];
};

struct AvbdContactMaterial
{
    enum { PointsPerPatch=4, PatchesPerTask=32, IslandPatchLimit=192, MaxSweepsPerCheck=4, MaxColorsPerWave=4 };
    struct BodyColors {PxU32 mask=0, spill=32;};
    struct PackOwner {PxU32 epoch=0, patch=0;};
    struct CachedPatchKey {PxU32 body0, body1, component; PxU8 dynMask;};
    PxArray<AvbdMaterialVelocityDelta> delta;
    PxArray<AvbdMaterialPoint> points;
    PxArray<AvbdMaterialPatch> patches;
    // After scheduling: wave -> job, job -> ordered patches.
    PxArray<PxU32> offsets, order;
    PxArray<PxU32> colorOffsets, islandPatches;
    // Colored jobs index order; independent jobs index contiguous components.
    PxArray<AvbdMaterialJob> jobs;
    PxArray<AvbdMaterialComponent> islands;
    PxArray<AvbdMaterialCoopSlot> coopSlots;
    PxArray<BodyColors> scratchUsed;
    PxArray<PxU32> scratchColors, scratchCounts, scratchStarts, scratchColorStarts, scratchColored;
    PxArray<PxU32> scratchIslandOffsets, scratchParent, scratchSize, scratchNext;
    PxArray<PackOwner> scratchOwner;
    PxArray<CachedPatchKey> cachedKeys;
    PxU32 cachedWorkers=0, cachedBodies=0;
    PxU32 color=0, cursor=0, iteration=0, islandCursor=0;
    PxU8 sweepsPerCheck=1, coloredSweeps=0;
    // Separate convergence checks from the bounded per-job update window.
    PxU32 nextCheck=1;
    bool checksResidual() const {return iteration+sweepsPerCheck==nextCheck;}
    bool friction=false;
    bool islandsDone=false;
    bool coloredHasBounce=false;
    bool coloredSpinPending=false;
    bool measureFinal=false;

    void clearSchedule()
    {
        offsets.clear(); order.clear(); jobs.clear();
        colorOffsets.clear(); islandPatches.clear(); islands.clear();
    }
    void begin(PxU32 bodies)
    {
        delta.resize(bodies);
        if(bodies) PxMemZero(delta.begin(), size_t(bodies)*sizeof(AvbdMaterialVelocityDelta));
        points.clear(); patches.clear();
        color=cursor=iteration=islandCursor=coloredSweeps=0;
        sweepsPerCheck=1; nextCheck=1; friction=false; islandsDone=false; coloredHasBounce=false; coloredSpinPending=false;
    }
    void schedule(const PxArray<PxU32>& components, PxU32 workers);
    void packColorWaves(const PxArray<PxU32>& colored);
    PxU32 coloredJobs() const { return offsets.empty() ? 0 : offsets.back(); }
};

// In a short run of colors, patches that touch the same writable endpoint
// stay in original GS order on one lane. Separate connected components of
// that run commute. Split the run if a component cannot fit a bounded lane.
inline void AvbdContactMaterial::packColorWaves(const PxArray<PxU32>& colored)
{
    if(colored.empty()) return;
    order.reserve(colored.size());
    offsets.pushBack(0);
    PxU32 firstInJob=0;
    const auto finishJob=[&](PxU32 end)
    {
        jobs.pushBack({firstInJob,end,{}});
        firstInJob=end;
    };
    scratchOwner.resize(delta.size());
    scratchParent.resize(colored.size());
    scratchSize.resize(colored.size());
    scratchNext.resize(colored.size());
    auto& owner=scratchOwner;
    auto& parent=scratchParent;
    auto& size=scratchSize;
    auto& next=scratchNext;
    if(!owner.empty()) PxMemZero(owner.begin(), size_t(owner.size())*sizeof(PackOwner));
    PxU32 epoch=0;
    const auto root=[&](PxU32 i)
    {
        while(i!=parent[i])
        {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    };
    const auto connect=[&](PxU32 first, PxU32 last)
    {
        ++epoch;
        for(PxU32 i=first;i<last;++i)
        {
            parent[i]=i;
            size[i]=1;
            PxU32 joined=i;
            const auto& patch=patches[colored[i]];
            for(PxU32 s=0;s<2;++s) if(patch.invMass[s]>0)
            {
                PackOwner& entry=owner[patch.body[s]];
                if(entry.epoch==epoch)
                {
                    PxU32 other=root(entry.patch);
                    if(other==joined) continue;
                    if(size[other]>size[joined]) PxSwap(other,joined);
                    size[joined]+=size[other];
                    size[other]=0;
                    parent[other]=joined;
                    if(size[joined]>PatchesPerTask) return false;
                }
                entry.epoch=epoch;
                entry.patch=joined;
            }
        }
        return true;
    };
    for(PxU32 firstColor=0;firstColor+1<colorOffsets.size();)
    {
        const PxU32 first=colorOffsets[firstColor];
        PxU32 span=PxMin(PxU32(MaxColorsPerWave),colorOffsets.size()-1-firstColor);
        while(span>1 && !connect(first,colorOffsets[firstColor+span])) span=(span+1)/2;
        const PxU32 last=colorOffsets[firstColor+span];
        if(span==1)
        {
            for(PxU32 i=first;i<last;++i) order.pushBack(colored[i]);
            for(PxU32 i=first;i<last;i+=PatchesPerTask)
                finishJob(i+PxMin(PxU32(PatchesPerTask),last-i));
        }
        else
        {
            PxU32 write=first;
            for(PxU32 i=first;i<last;++i) if(size[i])
            {
                if(write-firstInJob+size[i]>PatchesPerTask) finishJob(write);
                next[i]=write;
                write+=size[i];
            }
            if(write!=firstInJob) finishJob(write);
            order.resize(last);
            for(PxU32 i=first;i<last;++i)
                order[next[root(i)]++]=colored[i];
        }
        firstColor+=span;
        offsets.pushBack(jobs.size());
    }
}

// Compact independent components share a job up to the next residual check. Larger components
// expose disjoint endpoint pairs through colors; bits 0..31 have a bounded
// first-fit search and higher colors advance monotonically per endpoint.
inline void AvbdContactMaterial::schedule(const PxArray<PxU32>& components,PxU32 workers)
{
    if(patches.empty()){clearSchedule(); cachedKeys.clear(); return;}
    const auto root=[&](const AvbdMaterialPatch& patch)
    {return components[patch.body[patch.invMass[0]>0 ? 0 : 1]];};
    bool canReuse=(workers==cachedWorkers && delta.size()==cachedBodies && patches.size()==cachedKeys.size());
    for(PxU32 i=0;canReuse && i<patches.size();++i)
    {
        const auto& patch=patches[i];
        const auto& key=cachedKeys[i];
        const PxU8 dynMask=PxU8((patch.invMass[0]>0 ? 1u : 0u)|(patch.invMass[1]>0 ? 2u : 0u));
        canReuse=(patch.body[0]==key.body0 && patch.body[1]==key.body1 &&
            dynMask==key.dynMask && root(patch)==key.component);
    }
    if(canReuse)
    {
        for(auto& job:jobs) job.residual=AvbdMaterialResidual();
        for(auto& isl:islands){isl.residual=AvbdMaterialResidual(); isl.certified=false; isl.friction=false;}
        return;
    }
    clearSchedule();
    cachedWorkers=workers; cachedBodies=delta.size();
    cachedKeys.resizeUninitialized(patches.size());
    scratchUsed.resize(delta.size());
    for(auto& b:scratchUsed){b.mask=0; b.spill=32;}
    scratchColors.resizeUninitialized(patches.size());
    if(!patches.empty()) PxMemSet(scratchColors.begin(), 0xff, size_t(patches.size())*sizeof(PxU32));
    scratchCounts.resize(components.size());
    if(!scratchCounts.empty()) PxMemZero(scratchCounts.begin(), size_t(components.size())*sizeof(PxU32));
    scratchStarts.resize(components.size());
    auto& used=scratchUsed;
    auto& colors=scratchColors;
    auto& counts=scratchCounts;
    auto& starts=scratchStarts;
    for(PxU32 i=0;i<patches.size();++i)
    {
        const auto& patch=patches[i];
        const PxU32 comp=root(patch);
        ++counts[comp];
        cachedKeys[i]={patch.body[0],patch.body[1],comp,
            PxU8((patch.invMass[0]>0 ? 1u : 0u)|(patch.invMass[1]>0 ? 2u : 0u))};
    }
    PxU32 total=0;
    for(PxU32 n:counts) if(n<=IslandPatchLimit) total+=n;
    const PxU32 target=PxClamp(total/(4*PxClamp(workers,1u,32u)),8u,PxU32(IslandPatchLimit));
    scratchIslandOffsets.clear();
    auto& islandOffsets=scratchIslandOffsets;
    islandPatches.resize(total);
    PxU32 offset=0,firstPatch=0;
    for(PxU32 i=0;i<counts.size();++i)
    {
        const PxU32 n=counts[i];
        if(!n || n>IslandPatchLimit) continue;
        if(islandOffsets.empty() || n>target || offset-firstPatch>target-n)
        {
            firstPatch=offset;
            islandOffsets.pushBack(islands.size());
        }
        starts[i]=offset;
        islands.pushBack({offset,offset+n,{}});
        offset+=n;
    }
    if(total) islandOffsets.pushBack(islands.size());
    for(PxU32 i=0;i<patches.size();++i)
    {
        const auto& patch=patches[i];
        const PxU32 component=cachedKeys[i].component;
        if(counts[component]<=IslandPatchLimit)
        {
            islandPatches[starts[component]++]=i;
            continue;
        }
        PxU32 mask=0, spill=32;
        for(PxU32 s=0;s<2;++s) if(patch.invMass[s]>0)
        {
            const auto& body=used[patch.body[s]];
            mask|=body.mask; spill=PxMax(spill,body.spill);
        }
        const PxU32 c=(~mask) ? PxLowestSetBit(~mask) : spill;
        for(PxU32 s=0;s<2;++s) if(patch.invMass[s]>0)
        {
            auto& body=used[patch.body[s]];
            if(c<32) body.mask|=1u<<c;
            else body.spill=c+1;
        }
        colors[i]=c;
        if(colorOffsets.size()<c+2) colorOffsets.resize(c+2,0);
        ++colorOffsets[c+1];
    }
    for(PxU32 i=1;i<colorOffsets.size();++i) colorOffsets[i]+=colorOffsets[i-1];
    scratchColorStarts.resizeUninitialized(colorOffsets.size());
    for(PxU32 i=0;i<colorOffsets.size();++i) scratchColorStarts[i]=colorOffsets[i];
    scratchColored.resizeUninitialized(patches.size()-total);
    auto& colorStarts=scratchColorStarts;
    auto& colored=scratchColored;
    for(PxU32 i=0;i<patches.size();++i)
        if(colors[i]!=PX_MAX_U32) colored[colorStarts[colors[i]]++]=i;
    packColorWaves(colored);
    for(PxU32 i=1;i<islandOffsets.size();++i)
        jobs.pushBack({islandOffsets[i-1],islandOffsets[i],{}});
}

struct AvbdMaterialBatch
{
    AvbdContactMaterial& program;
    AvbdMaterialRow* states;
    PxU32 begin, end;
    enum Operation { Update, Residual, IndependentIslands } operation;
    bool friction;
    bool anyChanged;
    bool largeStep;
};

namespace contactMaterial {
// All backends evaluate the same four spatial coefficients and the same contact law.
struct ScalarSpatial
{
    double x[4];
    static ScalarSpatial load(const PxReal* f) {return {{f[0],f[1],f[2],f[3]}};}
    static ScalarSpatial join(const double* a,const double* b) {return {{a[0],a[1],b[0],b[1]}};}
    static ScalarSpatial splat(double v) {return {{v,v,v,v}};}
    void split(double* a,double* b) const {a[0]=x[0];a[1]=x[1];b[0]=x[2];b[1]=x[3];}
    double sum() const {return (x[0]+x[2])+(x[1]+x[3]);}
    ScalarSpatial operator+(const ScalarSpatial& r) const {return {{x[0]+r.x[0],x[1]+r.x[1],x[2]+r.x[2],x[3]+r.x[3]}};}
    ScalarSpatial operator*(const ScalarSpatial& r) const {return {{x[0]*r.x[0],x[1]*r.x[1],x[2]*r.x[2],x[3]*r.x[3]}};}
};

#if PX_X64
struct Sse2Spatial
{
    __m128d a,b;
    static Sse2Spatial load(const PxReal* f)
    {
        const __m128 x=_mm_loadu_ps(f);
        return {_mm_cvtps_pd(x),_mm_cvtps_pd(_mm_movehl_ps(x,x))};
    }
    static Sse2Spatial join(const double* a,const double* b) {return {_mm_loadu_pd(a),_mm_loadu_pd(b)};}
    static Sse2Spatial splat(double v) {return {_mm_set1_pd(v),_mm_set1_pd(v)};}
    void split(double* lo,double* hi) const {_mm_storeu_pd(lo,a);_mm_storeu_pd(hi,b);}
    double sum() const
    {
        const __m128d pair=_mm_add_pd(a,b);
        return _mm_cvtsd_f64(_mm_add_sd(pair,_mm_unpackhi_pd(pair,pair)));
    }
    Sse2Spatial operator+(const Sse2Spatial& r) const {return {_mm_add_pd(a,r.a),_mm_add_pd(b,r.b)};}
    Sse2Spatial operator*(const Sse2Spatial& r) const {return {_mm_mul_pd(a,r.a),_mm_mul_pd(b,r.b)};}
};
typedef Sse2Spatial NativeSpatial;
#elif PX_A64 && PX_NEON
struct NeonSpatial
{
    float64x2_t a,b;
    static NeonSpatial load(const PxReal* f)
    {
        const float32x4_t x=vld1q_f32(f);
        return {vcvt_f64_f32(vget_low_f32(x)),vcvt_f64_f32(vget_high_f32(x))};
    }
    static NeonSpatial join(const double* lo,const double* hi) {return {vld1q_f64(lo),vld1q_f64(hi)};}
    static NeonSpatial splat(double v) {return {vdupq_n_f64(v),vdupq_n_f64(v)};}
    void split(double* lo,double* hi) const {vst1q_f64(lo,a);vst1q_f64(hi,b);}
    double sum() const {return vaddvq_f64(vaddq_f64(a,b));}
    NeonSpatial operator+(const NeonSpatial& r) const {return {vaddq_f64(a,r.a),vaddq_f64(b,r.b)};}
    NeonSpatial operator*(const NeonSpatial& r) const {return {vmulq_f64(a,r.a),vmulq_f64(b,r.b)};}
};
typedef NeonSpatial NativeSpatial;
#else
typedef ScalarSpatial NativeSpatial;
#endif

template<class V> struct PatchVelocity
{
    V coordinate[3];
    AvbdMaterialVelocityDelta zero;
    AvbdMaterialVelocityDelta *a,*b;

    PatchVelocity(AvbdContactMaterial& p,const AvbdMaterialPatch& patch)
    {
        a=patch.invMass[0]>0 ? &p.delta[patch.body[0]] : &zero;
        b=patch.invMass[1]>0 && patch.body[1]!=patch.body[0] ? &p.delta[patch.body[1]] : &zero;
        for(PxU32 k=0;k<3;++k) coordinate[k]=V::join(a->coordinate[k],b->coordinate[k]);
    }

    PxReal speed(const AvbdMaterialAxis& axis) const
    {
        const V dot=V::load(axis.jacobian[0])*coordinate[0]+V::load(axis.jacobian[1])*coordinate[1]+V::load(axis.jacobian[2])*coordinate[2];
        return PxReal(axis.baseSpeed+dot.sum());
    }

    void scatter(const AvbdMaterialAxis& axis,PxReal impulse)
    {
        if(!PxIsFinite(impulse) || PxAbs(impulse)<1e-12f) return;
        const V force=V::splat(impulse);
        for(PxU32 k=0;k<3;++k) coordinate[k]=coordinate[k]+V::load(axis.response[k])*force;
    }

    void store()
    {
        if(a != &zero && b != &zero)
        {
            for(PxU32 k=0;k<3;++k) coordinate[k].split(a->coordinate[k],b->coordinate[k]);
        }
        else if(a != &zero)
        {
            double dummy[2];
            for(PxU32 k=0;k<3;++k) coordinate[k].split(a->coordinate[k],dummy);
        }
        else if(b != &zero)
        {
            double dummy[2];
            for(PxU32 k=0;k<3;++k) coordinate[k].split(dummy,b->coordinate[k]);
        }
    }
};

template<bool Measure,bool Friction,class V>
inline void visit(AvbdContactMaterial& p, const AvbdMaterialPatch& patch,
    AvbdMaterialRow* states, AvbdMaterialResidual& residual)
{
    PatchVelocity<V> v(p,patch);
    for(PxU32 i=patch.begin;i<patch.begin+patch.count;++i)
    {
        const AvbdMaterialPoint& point=p.points[i];
        AvbdMaterialRow& state=states[point.state];
        visitPoint<Measure,Friction>(v,state,point,residual);
    }
    if(!Measure) v.store();
}
}

#include "DyAvbdSingleContact.inl"

template<class V, bool PhaseFriction>
inline void avbdSolveIndependentIslandPhase(
    AvbdContactMaterial& p, AvbdMaterialComponent& local, AvbdMaterialRow* states)
{
    AvbdMaterialResidual dummy;
    PxU32 iter = 0;
    PxU32 nextCheck = 1;
    const bool singlePatch = (local.end - local.begin == 1u);
    if(PhaseFriction && singlePatch)
    {
        const AvbdMaterialPatch& patch = p.patches[p.islandPatches[local.begin]];
        if(patch.count == 1u && contactMaterial::solveSinglePoint<V>(p, patch, states))
        {
            iter = 1u;
            AvbdMaterialResidual measured;
            contactMaterial::visit<true, PhaseFriction, V>(p, patch, states, measured);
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
                contactMaterial::visit<false, PhaseFriction, V>(p, p.patches[p.islandPatches[j]], states, dummy);
        if(iter >= AVBD_MATERIAL_MAX_ITERS && !p.measureFinal)
            break;
        AvbdMaterialResidual measured;
        for(PxU32 j = local.begin; j < local.end; ++j)
            contactMaterial::visit<true, PhaseFriction, V>(p, p.patches[p.islandPatches[j]], states, measured);
        local.residual = measured;
        if(measured.converged())
            break;
        nextCheck = PxMin(AVBD_MATERIAL_MAX_ITERS, PxMax(1u, 2u * iter));
    }
}

template<class V,bool Friction> inline void avbdRunContactMaterialBatch(void* data)
{
    AvbdMaterialBatch& args=*static_cast<AvbdMaterialBatch*>(data);
    auto& p=args.program;
    for(PxU32 i=args.begin;i<args.end;++i)
    {
        AvbdMaterialResidual result;
        if(args.operation==AvbdMaterialBatch::IndependentIslands)
        {
            auto& job=p.jobs[p.coloredJobs()+i];
            // Solve each disconnected component completely in one L1-resident pass
            // with zero inter-sweep barriers. Only components with active bounce
            // targets run the normal-only phase before coupled normal+friction.
            for(PxU32 id=job.begin; id<job.end; ++id)
            {
                AvbdMaterialComponent& local=p.islands[id];
                bool hasBounce = false;
                for(PxU32 j=local.begin; j<local.end && !hasBounce; ++j)
                {
                    const AvbdMaterialPatch& patch=p.patches[p.islandPatches[j]];
                    for(PxU32 pt=patch.begin; pt<patch.begin+patch.count; ++pt)
                        if(args.states[p.points[pt].state].normalTarget > 0.0f)
                            { hasBounce = true; break; }
                }
                if(hasBounce)
                    avbdSolveIndependentIslandPhase<V, false>(p, local, args.states);
                avbdSolveIndependentIslandPhase<V, true>(p, local, args.states);
                local.certified = local.residual.converged();
                local.friction = true;
                result.include(local.residual.error, local.residual.scale);
            }
            job.residual = result;
        }
        else if(args.operation==AvbdMaterialBatch::Residual)
        {
            auto& job=p.jobs[i];
            for(PxU32 j=job.begin;j<job.end;++j)
                contactMaterial::visit<true,Friction,V>(p,p.patches[p.order[j]],args.states,result);
            job.residual=result;
        }
        else
            for(PxU32 j=p.jobs[i].begin;j<p.jobs[i].end;++j)
                contactMaterial::visit<false,Friction,V>(p,p.patches[p.order[j]],args.states,result);
    }
}

template<class V> inline void avbdContactMaterialBatchImpl(void* data)
{
    AvbdMaterialBatch& args = *static_cast<AvbdMaterialBatch*>(data);
    args.anyChanged = true;
    args.largeStep = false;
    if(args.friction) avbdRunContactMaterialBatch<V,true>(data);
    else avbdRunContactMaterialBatch<V,false>(data);
}

inline void avbdContactMaterialBatch(void* data) {avbdContactMaterialBatchImpl<contactMaterial::NativeSpatial>(data);}

} }
#endif
