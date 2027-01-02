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

#ifndef DY_AVBD_SURFACE_OGC_CUH
#define DY_AVBD_SURFACE_OGC_CUH
// Resident triangle pairs, including opposite features of incident faces.
// The baked face order gives each pair one writer. A plane at both ends of the linear trajectory
// separates the entire swept pair. Candidate domains are bounded capsules.
AVBD_SHEET_FN SurfaceBox emptySurfaceBox(){return {PxVec3(PX_MAX_F32),PxVec3(-PX_MAX_F32)};}
AVBD_SHEET_FN SurfaceBox mergeSurfaceBox(SurfaceBox a,SurfaceBox b){return {a.lo.minimum(b.lo),a.hi.maximum(b.hi)};}
AVBD_SHEET_FN bool overlapsSurface(SurfaceBox a,SurfaceBox b)
{return a.lo.x<=b.hi.x && a.hi.x>=b.lo.x && a.lo.y<=b.hi.y && a.hi.y>=b.lo.y && a.lo.z<=b.hi.z && a.hi.z>=b.lo.z;}
AVBD_SHEET_FN PxU32 vnode(SurfaceIndices tri,PxU32 k){return k==0?tri.x:(k==1?tri.y:tri.z);}

#include "SurfacePairDomain.cuh"
#include "SurfacePairBatch.cuh"
#include "SurfacePlaneRanges.cuh"
AVBD_SHEET_FN void boundSurfaceFace(const SurfaceTable& t,PxU32 f,const SurfaceView& fc,float dt)
{
    const auto tri=fc.mTriangleVertexIndices[f];auto b=emptySurfaceBox();
    float rf=0.f;
    for(PxU32 k=0;k<3;++k)
    {
        const PxU32 v=vnode(tri,k);
        b=mergeSurfaceBox(b,{t.state[v].start.minimum(t.seeds[v]),t.state[v].start.maximum(t.seeds[v])});
        rf=PxMax(rf,surfaceVertRadius(t,v));
    }
    const float sep=t.ogcSep;
    const PxVec3 margin(rf+0.5f*sep+8*PX_EPS_F32*(1+b.lo.abs().maximum(b.hi.abs()).maxElement()));
    t.faceBoxes[f]={b.lo-margin,b.hi+margin};
    for(PxU32 k=0;k<3;++k)
    {
        const PxU32 ids[]={vnode(tri,k),vnode(tri,(k+1)%3),vnode(tri,(k+2)%3)};
        certifySurfacePair<1,3>(t,ids,dt);
    }
}

AVBD_SHEET_FN void boundSurfaceLeaf(const SurfaceTable& t,PxU32 l)
{
    auto b=emptySurfaceBox();
    for(PxU32 f=8*l;f<PxMin(8*l+8,t.faces);++f)b=mergeSurfaceBox(b,t.faceBoxes[f]);
    t.boxes[t.leaves+l]=b;
}

AVBD_SHEET_FN void collectSurfacePairs(const SurfaceTable& t,PxU32 a)
{
    PxU32 stack[32],top=1;stack[0]=1;
    const auto box=t.faceBoxes[a];
    while(top)
    {
        const PxU32 node=stack[--top];
        if(!overlapsSurface(box,t.boxes[node]))continue;
        if(node>=t.leaves)
        {
            const PxU32 begin=(node-t.leaves)*8;
            appendSurfaceLeafPairs(t,a,begin,box);
        }
        else {stack[top++]=node*2+1;stack[top++]=node*2;}
    }
}

#if defined(__CUDACC__)
template<bool BlockLocal = false>
AVBD_SHEET_FN void surfaceBarrier()
{
    if(BlockLocal) __syncthreads();
    else avbdGridSync();
}

template<bool BlockLocal = false>
AVBD_SHEET_FN void buildSurfaceOgc(const SurfaceTable& t,SurfaceView& fc,float dt,PxU32 tid,PxU32 stride)
{
    if(!tid)
    {
        if(t.featureCount) { t.featureCount[2]=t.featureCount[0]; t.featureCount[0]=0; }
        if(t.pairCount) *t.pairCount=0;
        if(t.planeCount) *t.planeCount=0;
    }
    surfaceBarrier<BlockLocal>();
    const PxU32 topLvl = (t.numLevels > 0u) ? (t.numLevels - 1u) : 0u;
    if(*t.nrRows)
    {
        const PxU32 rows=PxMin(*t.nrRows,t.capacity);
        for(PxU32 i=tid;i<t.levels[topLvl].count;i+=stride)restrictSurfaceElastic(t,dt,i);
        surfaceBarrier<BlockLocal>();
        for(PxU32 i=tid;i<rows;i+=stride)seedSurfaceRowSlip(t,t.rows[i]);
        surfaceBarrier<BlockLocal>();
        for(PxU32 v=tid;v<t.count;v+=stride)t.residual[v]=surfaceSlipSeed(t,v);
        surfaceBarrier<BlockLocal>();
        for(PxU32 i=tid;i<t.levels[0].count;i+=stride)restrictSurfaceSlip(t,i);
        surfaceBarrier<BlockLocal>();
    }
    const PxU32 prevTotalFeat = t.featureCount ? t.featureCount[2] : 0u;
    for(PxU32 v=tid;v<t.count;v+=stride)
    {
        if(t.selfHeads) t.selfHeads[v]=PX_MAX_U32;
        const PxVec3 sd=t.state[v].invMass>0?predictOnSupport(t,fc,v):t.state[v].start;
        t.seeds[v]=sd;
        if(!t.disableSelfCollision && t.planeRanges)
            surfaceStoreVertRadius(t,v,t.state[v].start,sd,prevTotalFeat);
    }
    surfaceBarrier<BlockLocal>();
    if(t.disableSelfCollision || !t.features || t.featureCapacity == 0u)
        return;
    for(PxU32 f=tid;f<t.faces;f+=stride)
        boundSurfaceFace(t,f,fc,dt);
    surfaceBarrier<BlockLocal>();
    for(PxU32 l=tid;l<t.leaves;l+=stride)
        boundSurfaceLeaf(t,l);
    surfaceBarrier<BlockLocal>();
    for(PxU32 base=t.leaves/2;base>0;base/=2)
    {
        for(PxU32 j=tid;j<base;j+=stride)
        {
            const auto node=base+j;t.boxes[node]=mergeSurfaceBox(t.boxes[2*node],t.boxes[2*node+1]);
        }
        surfaceBarrier<BlockLocal>();
    }
    for(PxU32 a=tid;a<t.faces;a+=stride)
        collectSurfacePairs(t,a);
    surfaceBarrier<BlockLocal>();
    const auto pairCount=*t.pairCount;
    if(pairCount>t.pairCapacity)return;
    for(unsigned long long j=tid;j<pairCount;j+=stride)
    {
        const auto pair=t.pairs[j];
        querySurfacePair(t,fc,pair.x,pair.y,dt);
    }
    surfaceBarrier<BlockLocal>();
    if(t.diagnostics[3])return;
    for(PxU32 v=tid;v<t.count;v+=stride)packSurfacePlaneRange(t,v);
    surfaceBarrier<BlockLocal>();
    if(!tid)
    {
        const PxU32 fcNow = *t.featureCount;
        const PxU32 plNow = *t.planeCount;
        atomicMax(t.diagnostics+4, fcNow);
        if(fcNow) surfaceAdd(t.diagnostics+5, 1u);
        if(t.failure &&
           (fcNow > (t.featureCapacity / 5u) * 3u ||
            pairCount > (t.pairCapacity / 5u) * 3u ||
            plNow > ((6u * t.featureCapacity) / 5u) * 3u))
            atomicOr((unsigned int*)(t.failure + 2), 1u << (t.slot & 31u));
    }
}

#endif
AVBD_SHEET_FN PxVec3 clipSurfaceCapsule(const PxVec3& start,const PxVec3& travel,float travelSq,float radius,PxVec3 p)
{
    const PxVec3 a=start+travel*(travelSq>0.f?PxClamp((p-start).dot(travel)/travelSq,0.f,1.f):0.f);
    const PxVec3 corr=p-a;
    const float normSq=corr.magnitudeSquared();
    if(normSq>radius*radius) p=a+corr*(radius*PxRecipSqrt(normSq));
    return p;
}

template<bool seedOnly = false>
AVBD_SHEET_FN PxVec3 projectSurfaceOgc(const SurfaceTable& t,const SurfaceView& fc,PxU32 id,PxVec3 p,const PxVec3& accepted)
{
    if(t.disableSelfCollision || !t.planeRanges || !t.features)
        return p;
    const auto start=t.state[id].start,travel=t.seeds[id]-start;
    const float travelSq=travel.magnitudeSquared();
    const float guard=4*PX_EPS_F32*(1+start.abs().maxElement());
    const auto range=t.planeRanges[id];
    const float rv=surfaceVertRadius(t,id);

    p=clipSurfaceCapsule(start,travel,travelSq,rv,p);

    auto planeFloor=[&](PxU32 entry,float original) -> float
    {
        if(!seedOnly) return surfacePlaneFloor(t,entry,original);
        const PxU32 code=t.planeRows[entry];
        const auto& feat=t.features[code>>1];
        float base=original;
        if(feat.split==3 && feat.rho>0.f)
        {
            // Keep kinematic initial seeding from crushing resting layers inside
            // the smooth OGC barrier; primal solves smoothly below.
            const float sep=t.ogcSep;
            const float pad=0.5f*(PxMin(feat.gap,sep)-PxMin(feat.gap,0.1f*sep));
            base=PxMin(0.f,original+PxMax(0.f,pad));
        }
        const float shift=t.planeShift[code>>1];
        return base+((code&1)?-shift:shift);
    };

    // Stage 1: Exact ray-clip from feasible `accepted` to `p` against all OGC halfspaces.
    const PxVec3 disp=p-accepted;
    float fraction=1.f;
    PxVec3 hitNormal(0.f);
    bool hitPlane=false;
    for(PxU32 entry=range.x;entry<range.y;++entry)
    {
        const auto plane=t.planes[entry];
        const auto n=xyz(plane);
        const float floor=planeFloor(entry,plane.w);
        const float value=n.dot(disp);
        if(value<0.f)
        {
            const float slack=n.dot(accepted-start)-floor;
            if(slack+value<guard)
            {
                const float frac=PxMax(0.f,slack-guard)/(-value);
                if(frac<fraction)
                {
                    fraction=frac;
                    hitNormal=n;
                    hitPlane=true;
                }
            }
        }
    }
    const PxVec3 hitP=accepted+disp*fraction;
    if(!hitPlane)return hitP;

    // Stage 2: Slide remaining displacement tangentially along the blocking plane
    // without multi-plane wedge extrusion, keeping rigid/capsule/OGC feasibility.
    const PxVec3 rem=p-hitP;
    const PxVec3 remT=rem-hitNormal*hitNormal.dot(rem);
    if(remT.magnitudeSquared()<=guard*guard)return hitP;

    PxVec3 slideCand=admissibleRigid<seedOnly>(t,fc,id,hitP+remT);
    slideCand=clipSurfaceCapsule(start,travel,travelSq,rv,slideCand);
    const PxVec3 slideDisp=slideCand-hitP;
    if(slideDisp.dot(disp)<=0.f)return hitP;

    float slideFrac=1.f;
    PxVec3 slideHitNormal(0.f);
    bool hitSlidePlane=false;
    for(PxU32 entry=range.x;entry<range.y;++entry)
    {
        const auto plane=t.planes[entry];
        const auto n=xyz(plane);
        const float floor=planeFloor(entry,plane.w);
        const float value=n.dot(slideDisp);
        if(value<0.f)
        {
            const float slack=n.dot(hitP-start)-floor;
            if(slack+value<0.f)
            {
                const float frac=PxMax(0.f,slack)/(-value);
                if(frac<slideFrac)
                {
                    slideFrac=frac;
                    slideHitNormal=n;
                    hitSlidePlane=true;
                }
            }
        }
    }
    const PxVec3 slideP=hitP+slideDisp*slideFrac;
    if(!hitSlidePlane || slideFrac>=0.999f)return slideP;

    // Stage 3: Exact 3D active-set ridge slide along the intersection line
    // of blocking planes (hitNormal x slideHitNormal). Strictly tangent to
    // both planes and non-expansive (zero wedge extrusion).
    const PxVec3 ridgeRaw=hitNormal.cross(slideHitNormal);
    const float ridgeLenSq=ridgeRaw.magnitudeSquared();
    if(ridgeLenSq<=1.0e-8f)return slideP;
    const PxVec3 ridge=ridgeRaw*PxRecipSqrt(ridgeLenSq);
    const PxVec3 rem2=p-slideP;
    const float along=rem2.dot(ridge);
    if(PxAbs(along)<=guard)return slideP;

    PxVec3 ridgeCand=admissibleRigid<seedOnly>(t,fc,id,slideP+ridge*along);
    ridgeCand=clipSurfaceCapsule(start,travel,travelSq,rv,ridgeCand);
    const PxVec3 ridgeDisp=ridgeCand-slideP;
    if(ridgeDisp.dot(rem2)<=0.f)return slideP;
    float ridgeFrac=1.f;
    for(PxU32 entry=range.x;entry<range.y;++entry)
    {
        const auto plane=t.planes[entry];
        const auto n=xyz(plane);
        const float floor=planeFloor(entry,plane.w);
        const float value=n.dot(ridgeDisp);
        if(value<0.f)
        {
            const float slack=n.dot(slideP-start)-floor;
            if(slack+value<0.f)
                ridgeFrac=PxMin(ridgeFrac,PxMax(0.f,slack)/(-value));
        }
    }
    const PxVec3 ridgeP=slideP+ridgeDisp*ridgeFrac;
    return (ridgeP-p).magnitudeSquared()<(slideP-p).magnitudeSquared()?ridgeP:slideP;
}

AVBD_SHEET_FN float selfMotion(const SurfaceTable& t,const SurfaceFeature& r,
    const SurfaceView& fc,PxU32 currentColor,PxU32 dest)
{
    PxVec3 displacement(0.f);
    for(PxU32 k=0;k<r.size;++k)
    {
        const auto i=r.ids[k];
        const auto x=i!=dest && t.nodeColor[i]==currentColor?t.snapshot[i]:xyz(fc.mPosition_InvMass[i]);
        displacement+=(x-t.state[i].start)*r.weights[k];
    }
    return r.n.dot(displacement);
}

#endif // DY_AVBD_SURFACE_OGC_CUH
