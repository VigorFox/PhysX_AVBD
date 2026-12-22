#pragma once
#include "SurfaceTable.h"
#include "SurfaceOps.h"

#include "avbd/DyAvbdOgcActivation.h"
using namespace physx;
using namespace physx::Dy;
AVBD_SHEET_FN PxVec3 xyz(SurfacePosition a){ return PxVec3(a.x,a.y,a.z); }
AVBD_SHEET_FN SurfacePosition pack(PxVec3 a,float w){ return SurfacePosition{a.x,a.y,a.z,w}; }

template<bool withMetric>
AVBD_SHEET_FN bool surfaceMembrane(const SurfaceElement& e,const PxVec3* x,PxU32 k,PxVec3& g,PxMat33& H,float maxTravel=0)
{
    const auto a=(x[1]-x[0])*e.rest.shape[1].x+(x[2]-x[0])*e.rest.shape[2].x;
    const auto b=(x[1]-x[0])*e.rest.shape[1].y+(x[2]-x[0])*e.rest.shape[2].y;
    const auto area=a.cross(b);
    const float J=area.magnitude();
    if(!(J>0))return false;
    const auto n=area/J;
    const float T=PxSqrt(a.magnitudeSquared()+b.magnitudeSquared()+2*J);
    const auto da=a-(a+b.cross(n))/T, db=b-(b+n.cross(a))/T;
    const float s=e.rest.shape[k].x, h=e.rest.shape[k].y;
    const float u=2*e.mu*e.rest.area, l=e.lambda*e.rest.area;
    const auto arm=b*s-a*h;
    g+=(da*s+db*h)*u+arm.cross(n)*(l*(J-1));
    if(withMetric)
    {
        const float arm2=arm.magnitudeSquared(), shape2=s*s+h*h;
        const float frozen=u*shape2+l*arm2;
        // For a single moving corner the opposite edge stays fixed. Its
        // altitude director can rotate: |a'|-|a|-n.dot(a'-a) is at least
        // |(a'-a)_t|^2/(2*(|a|+|a'-a|)). Here |a'-a| <= |arm|*maxTravel.
        // Eliminate only the transverse curvature covered by this bound.
        const float ratio=arm2/J;
        const float released=(u*(shape2+ratio)/T+l*ratio)/(1+PxSqrt(arm2)*maxTravel/J);
        // Write the same metric as a sum of positive curvature directions.
        // Subtracting two modulus-scale tensors erases the normal pivot for
        // a lightly loaded folded corner even when inertia is strictly positive.
        if(!(arm2>0))return false;
        const PxVec3 along=arm*PxRecipSqrt(arm2);
        const PxVec3 across=n.cross(along);
        H+=avbdNodalOuter(along,along)*(u*shape2)+avbdNodalOuter(across,across)*frozen
            +avbdNodalOuter(n,n)*PxMax(0.f,frozen-released);
    }
    return true;
}

AVBD_SHEET_FN void surfaceElasticSeed(const SurfaceTable& t, const SurfaceView& fc, PxU32 i, float dt)
{
        PxVec3 elastic(0); PxMat33 unused;
        for(PxU32 j=t.offsets[i];j<t.offsets[i+1];++j)
        {
            const PxU32 ref=t.refs[j];const auto& e=t.elements[ref/4];
            if(e.rest.kind!=AvbdNodalShellRest::Membrane)continue;
            PxVec3 nodes[3];
            for(PxU32 k=0;k<3;++k)nodes[k]=xyz(fc.mPosition_InvMass[e.node[k]]);
            if(!surfaceMembrane<false>(e,nodes,ref%4,elastic,unused))surfaceAdd(t.diagnostics+3,1u);
        }
        t.residual[i]=elastic*(dt*dt*t.state[i].invMass);
}

#if defined(__CUDACC__)
extern "C" __global__ void beginSurfaceEpoch(SurfaceTable t,SurfaceView* cloths,float dt)
{
    auto& fc=cloths[t.slot];
    for(PxU32 i=blockIdx.x*blockDim.x+threadIdx.x;i<t.count;i+=blockDim.x*gridDim.x)
    {
        auto x=fc.mPosition_InvMass[i];
        const PxVec3 start=xyz(x);
        t.state[i]={start,x.w>0?start+xyz(fc.mVelocity_InvMass[i])*dt:start,x.w};
        t.heads[i]=PX_MAX_U32;
        surfaceElasticSeed(t,fc,i,dt);
    }
}

#endif
AVBD_SHEET_FN PxVec3 surfaceDelta(const SurfaceTable& t,const SurfaceRigidRow& row,
    const SurfaceView& fc)
{
    PxVec3 d=-row.rigidTravel;
    for(PxU32 k=0;k<row.arity;++k)
        d+=(xyz(fc.mPosition_InvMass[row.vertices[k]])-t.state[row.vertices[k]].start)*row.weights[k];
    return d;
}
AVBD_SHEET_FN void surfaceForce(const SurfaceRigidRow& row, PxVec3 delta,
    PxVec3& force,float& normalSlope,float& tangentSlope)
{
    const float motion=delta.dot(row.normal);
    auto normal=avbdUnilateralContactPotential(row.gap+motion,row.rho,row.dual.dot(row.normal),-PX_MAX_F32);
    const float fn=normal.gradient;
    normalSlope=fn<0?row.rho:0;
    const PxVec3 slip=delta-row.normal*motion;
    // For a particle against a prescribed support the inverse effective mass
    // is the same in each tangent direction. A sticking slip d requires a
    // force -d/(W*dt^2). Only the unilateral normal uses the penalty floor.
    const float tangentMetric=row.rho/AVBD_CONTACT_CONDITIONING;
    PxVec3 tang=row.dual-row.normal*row.dual.dot(row.normal)+slip*tangentMetric;
    const float length=tang.magnitude(), cap=row.friction*PxMax(-fn,0.f);
    const float scale=length>cap?cap/length:1.f;
    tangentSlope=cap>0?tangentMetric*scale:0;
    force=row.normal*fn+tang*scale;
}
#include "SurfaceSupport.cuh"
#include "SurfaceOgc.cuh"
template<bool residualOnly>
AVBD_SHEET_FN void solveSurfaceNode(const SurfaceTable& t,SurfaceView& fc,PxU32 id,float dt)
{
    const auto state=t.state[id];
    if(state.invMass==0){if(residualOnly)t.residual[id]=PxVec3(0);return;}
    const PxVec3 p=xyz(fc.mPosition_InvMass[id]);
    const float inertia=1/(dt*dt*state.invMass);
    const float maxTravel=residualOnly?0.f:t.radius+PxSqrt(PxMax((p-state.start).magnitudeSquared(),
        (p-t.seeds[id]).magnitudeSquared()));
    PxVec3 g=(p-state.hat)*inertia;
    PxMat33 H=PxMat33(PxIdentity)*inertia;
    for(PxU32 j=t.offsets[id];j<t.offsets[id+1];++j)
    {
        const PxU32 ref=t.refs[j],k=ref%4;
        const auto& e=t.elements[ref/4];
        PxVec3 x[4];
        for(PxU32 a=0;a<e.rest.arity();++a) x[a]=xyz(fc.mPosition_InvMass[e.node[a]]);
        if(e.rest.kind==AvbdNodalShellRest::Membrane)
        {
            if(!surfaceMembrane<!residualOnly>(e,x,k,g,H,maxTravel)){surfaceAdd(t.diagnostics+3,1u);return;}
        }
        else
        {
            const auto h=avbdSampleNodalShell(e.rest,x,e.mu,e.lambda,e.bend,k);
            if(!h.valid){surfaceAdd(t.diagnostics+3,1u);return;}
            g+=h.gradient; H+=h.metric;
        }
    }
    for(PxU32 ref=t.heads[id];ref!=PX_MAX_U32;)
    {
        const auto& row=t.rows[ref/3];const auto k=ref%3;
        PxVec3 f(0);float sn,st;
        surfaceForce(row,surfaceDelta(t,row,fc),f,sn,st);
        const float w=row.weights[k];
        g+=f*w;
        H+=(avbdNodalOuter(row.normal,row.normal)*(sn-st)+PxMat33(PxIdentity)*st)*(w*w);
        ref=row.next[k];
    }
    const auto range=t.planeRanges[id];
    for(PxU32 j=range.x;j<range.z;++j)
    {
        const PxU32 ref=t.forceRefs[j];
        const auto& r=t.features[ref/6];const auto k=ref%6;
        const float gap=r.gap+selfMotion(t,r,fc,residualOnly?PX_MAX_U32:t.nodeColor[id],id);
        const auto env=avbdOGCNormalEnvelope(gap,r.dual.x,r.rho,.5f*t.radius,r.rho);
        const float w=r.weights[k];
        g-=r.n*(w*env.force); H+=avbdNodalOuter(r.n,r.n)*(w*w*env.hessian);
    }
    if(residualOnly)
    {
        // Restrict the coarse displacement to the tangent of a binding NP
        // support when the residual points into it. Its reaction acts here;
        // smearing the unavailable normal motion into free neighbors lifts
        // them. Use the same projector on restriction and prolongation.
        PxVec3 normal(0);
        float inward=0;
        const float guard=8*PX_EPS_F32*(1+p.abs().maxElement());
        for(PxU32 ref=t.heads[id];ref!=PX_MAX_U32;)
        {
            const auto& row=t.rows[ref/3];
            const float gap=row.normal.dot(p-row.endPoint)-row.restOffset;
            const float load=row.normal.dot(g);
            if(gap<=guard && load>inward){normal=row.normal;inward=load;}
            ref=row.next[ref%3];
        }
        t.supportNormals[id]=normal;
        t.residual[id]=g-normal*inward;
        return;
    }
    PxVec3 dp;
    if(!avbdSolveNodal3(H,g,dp)){surfaceAdd(t.diagnostics+3,1u);return;}
    fc.mPosition_InvMass[id]=pack(projectSurfaceOgc(t,id,admissibleRigid(t,id,p+dp),p),state.invMass);
}

AVBD_SHEET_FN void seedSurface(const SurfaceTable& t,SurfaceView& fc,PxU32 tid,PxU32 stride)
{
    for(PxU32 i=tid;i<t.count;i+=stride)
    {
        const auto s=t.state[i];
        fc.mPosition_InvMass[i]=pack(s.invMass>0?projectSurfaceOgc(t,i,t.seeds[i],s.start):s.start,s.invMass);
    }
}

#include "SurfaceBasis.cuh"
#include "SurfaceEndPlane.cuh"

#if defined(__CUDACC__)
AVBD_SHEET_FN void surfacePrimal(const SurfaceTable& t, SurfaceView& fc,float dt,PxU32 tid,PxU32 stride,PxU32 iteration)
{
    if (iteration == 0)
    {
        recenterSurfaceEndPlanes(t,fc,tid,stride);
        avbdGridSync();
        for (PxU32 v = tid; v < t.count; v += stride)
        {
            const SurfacePosition accepted = fc.mPosition_InvMass[v];
            if (accepted.w > 0)
                fc.mPosition_InvMass[v] = pack(projectSurfaceOgc(t,v,t.seeds[v],xyz(accepted)),accepted.w);
        }
        avbdGridSync();
    }
    recenterSurfaceEndPlanes(t,fc,tid,stride);
    for(PxU32 i=tid;i<t.count;i+=stride)t.snapshot[i]=xyz(fc.mPosition_InvMass[i]);
    avbdGridSync();
    for(PxU32 c=0;c<t.colors;++c)
    {
        for(PxU32 j=t.colorEnds[c]+tid;j<t.colorEnds[c+1];j+=stride)
            solveSurfaceNode<false>(t,fc,t.order[j],dt);
        avbdGridSync();
    }
    // Restrict the first three corrections at spans 2, 4 and 8. Use the
    // final correction near individual supports before publishing velocity.
    const PxU32 level=iteration<3?iteration:0;
    surfaceBasisPrimal(t,fc,dt,tid,stride,t.levels[level]);
}
#endif
AVBD_SHEET_FN void surfaceDual(const SurfaceTable& t,SurfaceView& fc,PxU32 tid,PxU32 stride, PxU32 end = PX_MAX_U32)
{
    for(PxU32 i=tid;i<end && i<PxMin(*t.featureCount,t.featureCapacity);i+=stride)
    {
        auto& r=t.features[i];
        if(r.rho==0)continue;
        const float gap=r.gap+selfMotion(t,r,fc,PX_MAX_U32,PX_MAX_U32);
        r.dual.x=-avbdOGCNormalResolvent(-r.dual.x-r.rho*gap,r.rho,.5f*t.radius,r.rho);
    }
    for(PxU32 i=tid;i<end && i<PxMin(*t.nrRows,t.capacity);i+=stride)
    {
        auto& r=t.rows[i];
        if(r.arity==0)continue;
        PxVec3 force;float sn,st;
        surfaceForce(r,surfaceDelta(t,r,fc),force,sn,st);
        r.dual=force;
    }
}
#if defined(__CUDACC__)
AVBD_SHEET_FN void publishSurface(const SurfaceTable& t,SurfaceView& fc,float dt,PxU32 tid,PxU32 stride)
{
    for(PxU32 i=tid;i<t.count;i+=stride)
    {
        if(t.diagnostics[3])
        {
            fc.mPosition_InvMass[i]=pack(t.state[i].start,t.state[i].invMass);
            continue;
        }
        const SurfacePosition x=fc.mPosition_InvMass[i];
        const auto d=xyz(x)-t.state[i].start;
        fc.mVelocity_InvMass[i]=pack(d/dt,x.w);
        fc.mAccumulatedDeltaPos[i]=pack(d,x.w);
        fc.mPrevPositionInContactOffset[i]=x;
    }
}

#endif
