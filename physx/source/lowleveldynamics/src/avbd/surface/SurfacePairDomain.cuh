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

#ifndef DY_AVBD_SURFACE_PAIR_DOMAIN_CUH
#define DY_AVBD_SURFACE_PAIR_DOMAIN_CUH
struct SurfacePairAxis
{
    PxVec3 n;
    float startA,startB,endA,endB,room,gap;
};
#include "SurfaceAxisBounds.cuh"
template<unsigned split,unsigned size>
AVBD_SHEET_FN void certifySurfacePair(const SurfaceTable& t,const PxU32* ids,float dt)
{
    const auto origin=t.state[ids[0]].start;
    constexpr bool material=(split==3);
    const float eps=8*PX_EPS_F32*(1+origin.abs().maxElement());
    const float sep=t.ogcSep;
    PxVec3 x[6],y[6],ea[3],eb[3],centers[2]={PxVec3(0),PxVec3(0)};
    float rv[6], rA=0.f, rB=0.f;
    for(PxU32 k=0;k<size;++k)
    {
        x[k]=t.state[ids[k]].start-origin;y[k]=t.seeds[ids[k]]-origin;
        centers[k<split?0:1]+=x[k];
        rv[k]=surfaceVertRadius(t,ids[k]);
        if(k<split) rA=PxMax(rA,rv[k]); else rB=PxMax(rB,rv[k]);
    }
    const float budget=(material?(rA+rB+sep):(rA+rB))+4*eps;
    const PxU32 na=split,nb=size-split;
    for(PxU32 k=0;k<na;++k)ea[k]=x[(k+1)%na]-x[k];
    for(PxU32 k=0;k<nb;++k)eb[k]=x[split+(k+1)%nb]-x[split+k];
    SurfacePairAxis best={};best.room=-PX_MAX_F32;
    const auto test=[&](PxVec3 n){return trySurfaceAxis<split,size>(n,x,y,budget,best);};
    if(test(centers[0]/float(na)-centers[1]/float(nb)))return;
    const PxVec3 an=na==3?ea[0].cross(ea[1]):PxVec3(0),bn=nb==3?eb[0].cross(eb[1]):PxVec3(0);
    if(test(an)||test(bn))return;
    for(PxU32 j=0;j<nb;++j)
    {
        if(test(bn.cross(eb[j])) || test(an.cross(eb[j])))return;
        for(PxU32 i=0;i<na;++i)if(test(ea[i].cross(eb[j])))return;
    }
    for(PxU32 i=0;i<na;++i)if(test(an.cross(ea[i])) || test(bn.cross(ea[i])))return;
    if(na==1 && nb==2)
    {
        const auto e=eb[0];
        if(test(e.cross(x[0]-x[1]).cross(e)) || test(e))return;
    }
    if(!(best.gap>0))
    {
        surfaceAdd(t.diagnostics+3,1u);
        return;
    }
    // Adjacent simplices share material. Their opposite features need a
    // strict separating plane, but have no second layer of cloth between
    // them. Keep the hard geometric plane margin well inside the smooth
    // OGC barrier radius (0.5 * t.radius) so resting layers settle smoothly
    // under the OGC potential instead of locking against floor == 0 walls.
    const float margin=.5f*PxMin(best.gap,material?PxMax(eps,.1f*sep):eps);
    const float plane=PxClamp((best.endA+best.endB)*.5f,best.startB+margin,best.startA-margin);
    float coeff[6],floor[6],lower[6],weightA=0,weightB=0;
    PxU32 planes=0;
    for(PxU32 i=0;i<size;++i)
    {
        const float d=x[i].dot(best.n);
        floor[i]=PxMin(0.f,(i<split?plane-d:d-plane)+margin);
        const float travel=(i<split?1.f:-1.f)*best.n.dot(y[i]-x[i]);
        lower[i]=PxMin(0.f,travel)-rv[i]-eps;
        if(lower[i]<floor[i])planes|=1u<<i;
        coeff[i]=i<split?float(d-best.startA<=eps):float(best.startB-d<=eps);
        if(i<split)weightA+=coeff[i];else weightB+=coeff[i];
    }
    float gapLower=best.gap;
    for(PxU32 i=0;i<size;++i)
    {
        coeff[i]/=(i<split?weightA:-weightB);
        gapLower+=PxAbs(coeff[i])*lower[i];
    }
    const bool force=material && gapLower<sep+eps;
    // No relative contact is possible if the worst signed endpoint slacks
    // still overlap a separating-plane interval for every independent trial.
    float minA=PX_MAX_F32,minB=PX_MAX_F32,limitA=PX_MAX_F32,limitB=PX_MAX_F32;
    for(PxU32 k=0;k<size;++k)
    {
        const float travel=(k<split?1.f:-1.f)*best.n.dot(y[k]-x[k]);
        const float upper=PxMax(0.f,travel)+rv[k]+eps-floor[k];
        float& minimum=k<split?minA:minB;
        float& limit=k<split?limitA:limitB;
        minimum=PxMin(minimum,lower[k]-floor[k]);
        limit=PxMin(limit,upper);
    }
    if(!force && (!planes || minA+minB>=0))return;
    // Each possible endpoint plane is bounded by the tightest corner on
    // its tightening side, even with all corners at maximum travel.
    for(PxU32 k=0;k<size;++k)
        if(lower[k]-floor[k]<=(k<split?limitA:limitB))planes|=1u<<k;
    const PxU32 row=surfaceAdd(t.featureCount,1u);
    if(row>=t.featureCapacity)
    {
        surfaceAdd(t.diagnostics+3,1u);
#if defined(__CUDACC__)
        if(t.failure) atomicOr(const_cast<PxU32*>(t.failure), 1u << 16);
#endif
        return;
    }
    auto& r=t.features[row];
    t.planeShift[row]=0;
    r.n=best.n;r.split=split;r.size=size;r.gap=best.gap;r.dual=PxVec3(0);
    float mobility=0;
    for(PxU32 i=0;i<size;++i)
    {
        r.floor[i]=floor[i];
        r.ids[i]=ids[i];
        r.weights[i]=coeff[i];
        mobility+=r.weights[i]*r.weights[i]*t.state[ids[i]].invMass;
        if((planes&(1u<<i)) || (force && coeff[i]!=0))
        {
            r.next[i]=surfaceExchange(t.selfHeads+ids[i],6*row+i);
        }
    }
    r.rho=force && mobility>0?AVBD_CONTACT_CONDITIONING/(mobility*dt*dt):0;
    surfaceAdd(t.diagnostics+(material?6:7),1u);
}

AVBD_SHEET_FN void querySurfacePair(const SurfaceTable& t,const SurfaceView& fc,PxU32 a,PxU32 b,float dt)
{
    const auto p=fc.mTriangleVertexIndices[a],q=fc.mTriangleVertexIndices[b];
    PxU32 pa[3],qa[3],np=0,nq=0;
    for(PxU32 k=0;k<3;++k)
    {
        const auto v=vnode(p,k), w=vnode(q,k);
        if(v!=q.x && v!=q.y && v!=q.z)pa[np++]=v;
        if(w!=p.x && w!=p.y && w!=p.z)qa[nq++]=w;
    }
    if(np==0)return;
    PxU32 ids[6];
    for(PxU32 i=0;i<np;++i)ids[i]=pa[i];
    for(PxU32 i=0;i<3;++i)ids[np+i]=vnode(q,i);
    if(np==3)certifySurfacePair<3,6>(t,ids,dt);
    else if(np==2)certifySurfacePair<2,5>(t,ids,dt);
    else certifySurfacePair<1,4>(t,ids,dt);
    if(np<3)
    {
        for(PxU32 i=0;i<nq;++i)ids[i]=qa[i];
        for(PxU32 i=0;i<3;++i)ids[nq+i]=vnode(p,i);
        if(np==2)certifySurfacePair<2,5>(t,ids,dt);
        else certifySurfacePair<1,4>(t,ids,dt);
    }
}

#endif // DY_AVBD_SURFACE_PAIR_DOMAIN_CUH
