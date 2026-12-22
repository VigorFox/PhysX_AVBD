#pragma once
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
    for(PxU32 k=0;k<3;++k)
    {
        const PxU32 v=vnode(tri,k);
        b=mergeSurfaceBox(b,{t.state[v].start.minimum(t.seeds[v]),t.state[v].start.maximum(t.seeds[v])});
    }
    const PxVec3 margin(1.5f*t.radius+8*PX_EPS_F32*(1+b.lo.abs().maximum(b.hi.abs()).maxElement()));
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
AVBD_SHEET_FN void buildSurfaceOgc(const SurfaceTable& t,SurfaceView& fc,float dt,PxU32 tid,PxU32 stride)
{
    if(!tid)
    {
        *t.featureCount=0;
        *t.pairCount=0;
        *t.planeCount=0;
    }
    for(PxU32 v=tid;v<t.count;v+=stride)
    {
        t.selfHeads[v]=PX_MAX_U32;
        t.seeds[v]=t.state[v].invMass>0?predictOnSupport(t,v):t.state[v].start;
    }
    avbdGridSync();
    for(PxU32 f=tid;f<t.faces;f+=stride)
        boundSurfaceFace(t,f,fc,dt);
    avbdGridSync();
    for(PxU32 l=tid;l<t.leaves;l+=stride)
        boundSurfaceLeaf(t,l);
    avbdGridSync();
    for(PxU32 base=t.leaves/2;base>0;base/=2)
    {
        for(PxU32 j=tid;j<base;j+=stride)
        {
            const auto node=base+j;t.boxes[node]=mergeSurfaceBox(t.boxes[2*node],t.boxes[2*node+1]);
        }
        avbdGridSync();
    }
    for(PxU32 a=tid;a<t.faces;a+=stride)
        collectSurfacePairs(t,a);
    avbdGridSync();
    const auto pairCount=*t.pairCount;
    if(pairCount>t.pairCapacity)return;
    for(unsigned long long j=tid;j<pairCount;j+=stride)
    {
        const auto pair=t.pairs[j];
        querySurfacePair(t,fc,pair.x,pair.y,dt);
    }
    avbdGridSync();
    if(t.diagnostics[3])return;
    for(PxU32 v=tid;v<t.count;v+=stride)packSurfacePlaneRange(t,v);
    avbdGridSync();
    if(!tid){atomicMax(t.diagnostics+4,*t.featureCount);if(*t.featureCount)surfaceAdd(t.diagnostics+5,1u);}
}

#endif
AVBD_SHEET_FN PxVec3 projectSurfaceOgc(const SurfaceTable& t,PxU32 id,PxVec3 p,const PxVec3& accepted)
{
    const auto start=t.state[id].start,travel=t.seeds[id]-start;
    const float d=travel.magnitudeSquared();
    // Correct the violating normal coordinate before clipping to the swept
    // capsule. Scaling the entire displacement at a tight plane erases slip.
    const float guard=4*PX_EPS_F32*(1+start.abs().maxElement());
    const auto range=t.planeRanges[id];
    bool corrected=false;
    for(PxU32 entry=range.x;entry<range.y;++entry)
    {
        const auto plane=t.planes[entry];
        const auto n=xyz(plane);
        const float floor=surfacePlaneFloor(t,entry,plane.w);
        const float violation=floor-n.dot(p-start);
        if(violation>0){p+=n*(violation+guard);corrected=true;}
    }
    if(corrected)p=admissibleRigid(t,id,p);
    const auto a=start+travel*(d>0?PxClamp((p-start).dot(travel)/d,0.f,1.f):0.f);
    const auto corr=p-a;
    const float norm=corr.magnitude();
    if(!corrected && norm<=t.radius)return p;
    if(norm>t.radius)p=a+corr*(t.radius/norm);
    const auto disp=p-accepted;float fraction=1;
    for(PxU32 entry=range.x;entry<range.y;++entry)
    {
        const auto plane=t.planes[entry];
        const auto normal=xyz(plane);
        const float floor=surfacePlaneFloor(t,entry,plane.w);
        const float value=normal.dot(disp);
        const float bound=floor-normal.dot(accepted-start);
        if(value<bound && value<0)
        {
            fraction=PxMin(fraction,PxMin(0.f,bound+guard)/value);
        }
    }
    return accepted+disp*fraction;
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
