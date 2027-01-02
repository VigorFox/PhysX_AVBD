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

#ifndef DY_AVBD_SURFACE_PRIMAL_CUH
#define DY_AVBD_SURFACE_PRIMAL_CUH
#include "SurfaceTable.h"
#include "SurfaceOps.h"

#include "avbd/DyAvbdOgcActivation.h"
using namespace physx;
using namespace physx::Dy;
AVBD_SHEET_FN PxVec3 xyz(SurfacePosition a){ return PxVec3(a.x,a.y,a.z); }
AVBD_SHEET_FN SurfacePosition pack(PxVec3 a,float w){ return SurfacePosition{a.x,a.y,a.z,w}; }

template<bool withMetric>
AVBD_SHEET_FN bool surfaceMembrane(const SurfaceElement& e,float mu,float lambda,const PxVec3* x,PxU32 k,PxVec3& g,PxMat33& H)
{
    const auto d1=x[1]-x[0], d2=x[2]-x[0];
    const auto a=d1*e.mem.s1x;
    const auto b=d1*e.mem.s1y+d2*e.mem.s2y;
    const auto area=a.cross(b);
    const float J=area.magnitude();
    if(!(J>0))return false;
    const auto n=area/J;
    const float T=PxSqrt(a.magnitudeSquared()+b.magnitudeSquared()+2*J);
    const auto da=a-(a+b.cross(n))/T, db=b-(b+n.cross(a))/T;
    float s, h;
    e.memShape(k, s, h);
    const float u=2*mu*e.mem.area, l=lambda*e.mem.area;
    const auto arm=b*s-a*h;
    g+=(da*s+db*h)*u+arm.cross(n)*(l*(J-1));
    if(withMetric)
    {
        const float arm2=arm.magnitudeSquared(), shape2=s*s+h*h;
        const float frozen=u*shape2+l*arm2;
        // Exact SPD-projected normal curvature of the corotated + area membrane
        // potential: zero when slack/compressed so local 3x3 Gauss-Seidel can
        // fold and relax smoothly out-of-plane without velocity-dependent locking,
        // and exact geometric tension stiffness when stretched.
        const float ratio=arm2/J;
        const float released=u*(shape2+ratio)/T+l*ratio;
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

AVBD_SHEET_FN PxU32 surfaceFloatToBits(float v){ union { float f; PxU32 u; } b = { v }; return b.u; }
AVBD_SHEET_FN float surfaceBitsToFloat(PxU32 u){ union { PxU32 u; float f; } b = { u }; return b.f; }
AVBD_SHEET_FN float surfaceVertRadius(const SurfaceTable& t, PxU32 v)
{
    const float baseRad = t.radius;
    if (t.disableSelfCollision || !t.planeRanges)
        return baseRad;
    const float minRad = 0.20f * baseRad;
    const float maxRad = 3.f * baseRad;
    const float rv = surfaceBitsToFloat(t.planeRanges[v].w);
    return (rv >= minRad && rv <= maxRad) ? rv : baseRad;
}
AVBD_SHEET_FN void surfaceStoreVertRadius(const SurfaceTable& t, PxU32 v, const PxVec3& start, const PxVec3& seed, PxU32 prevTotalFeat = 0u)
{
    (void)start; (void)seed;
    const float baseRad = t.radius;
    const float minRad = 0.20f * baseRad;
    const float maxRad = 3.f * baseRad;
    const float dxEl = t.snapshot[v].x;
    const SurfaceIndices prev = t.planeRanges[v];
    const PxU32 prevPlanes = (prev.y > prev.x) ? (prev.y - prev.x) : 0u;
    const float prevRv = surfaceBitsToFloat(prev.w);
    const float curR = (prevRv >= minRad && prevRv <= maxRad) ? prevRv : baseRad;
    const bool onSupport = (t.heads[v] != PX_MAX_U32);
    const float elasticRad = (t.state[v].invMass > 0.f && !onSupport)
        ? PxClamp(PxMax(baseRad, 2.f * dxEl), baseRad, maxRad)
        : baseRad;
    float rv = elasticRad;
    if (t.state[v].invMass > 0.f)
    {
        const float load = (t.featureCapacity > 0u) ? (float(prevTotalFeat) / float(t.featureCapacity)) : 0.f;
        if (load <= 0.65f && prevPlanes <= 160u)
        {
            rv = (curR < baseRad) ? PxMin(elasticRad, curR * 1.15f + 0.02f * baseRad) : elasticRad;
        }
        else
        {
            const float pressure = PxClamp((load - 0.65f) / 0.25f, 0.f, 1.f);
            const float targetPlanes = 160.f + (48.f - 160.f) * pressure;
            const float softFloor = (load < 0.85f)
                ? PxClamp(PxMax(minRad, 1.5f * dxEl), minRad, baseRad)
                : minRad;
            if (float(prevPlanes) > targetPlanes)
                rv = PxClamp(curR * PxSqrt(targetPlanes / float(prevPlanes)), softFloor, elasticRad);
            else if (curR < baseRad)
                rv = (float(prevPlanes) <= 0.80f * targetPlanes)
                    ? PxMin(elasticRad, curR * 1.10f + 0.01f * baseRad)
                    : curR;
        }
    }
    t.planeRanges[v].w = surfaceFloatToBits(rv);
}

AVBD_SHEET_FN void surfaceElasticSeed(const SurfaceTable& t, const SurfaceView& fc, PxU32 i)
{
        PxVec3 elastic(0); PxMat33 unused;
        for(PxU32 j=t.offsets[i];j<t.offsets[i+1];++j)
        {
            const PxU32 ref=t.refs[j];const auto& e=t.elements[ref/4];
            if(!e.isMembrane())continue;
            PxVec3 nodes[3];
            for(PxU32 k=0;k<3;++k)nodes[k]=xyz(fc.mPosition_InvMass[e.node[k]]);
            if(!surfaceMembrane<false>(e,t.mu,t.lambda,nodes,ref%4,elastic,unused))surfaceAdd(t.diagnostics+3,1u);
        }
        t.residual[i]=elastic;
        const float kEl = t.vertStiff ? t.vertStiff[i] : 0.f;
        const float dxEl = (kEl > 1.0e-12f) ? (elastic.magnitude() / kEl) : 0.f;
        t.snapshot[i] = PxVec3(dxEl, 0.f, 0.f);
}

#if defined(__CUDACC__)
extern "C" __global__ void beginSurfaceEpoch(SurfaceTable t,SurfaceView* cloths,float dt)
{
    auto& fc=cloths[t.slot];
    for(PxU32 i=blockIdx.x*blockDim.x+threadIdx.x;i<t.count;i+=blockDim.x*gridDim.x)
    {
        auto x=fc.mPosition_InvMass[i];
        const PxVec3 start=xyz(x);
        t.state[i]={start,x.w>0?start+xyz(fc.mVelocity_InvMass[i])*dt:start,start,x.w};
        t.heads[i]=PX_MAX_U32;
        if(t.attachHeads) t.attachHeads[i]=PX_MAX_U32;
        if(t.coupleHeads) t.coupleHeads[i]=PX_MAX_U32;
        if(t.femAttachHeads) t.femAttachHeads[i]=PX_MAX_U32;
        surfaceElasticSeed(t,fc,i);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void avbdGpuSurfaceBeginAllLaunch(
    SurfaceTable* tables, PxU32 nbTables, SurfaceView* cloths,
    const PxgSolverSharedDesc<IterativeSolveDataAvbd>* sharedDesc)
{
    const PxU32 a = blockIdx.y;
    if(a >= nbTables) return;
    SurfaceTable& t = tables[a];
    auto& fc = cloths[t.slot];
    const float dt = sharedDesc->dt;
    const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    const PxU32 stride = gridDim.x * blockDim.x;
    if(tid == 0u)
    {
        if(t.diagnostics) t.diagnostics[3] = 0u;
        if(t.dynamicCount) *t.dynamicCount = 0u;
        if(t.femAttachCount) *t.femAttachCount = 0u;
        if(t.solvedStandalone) *t.solvedStandalone = 0u;
    }
    for(PxU32 i = tid; i < t.count; i += stride)
    {
        auto x = fc.mPosition_InvMass[i];
        const PxVec3 start = xyz(x);
        PxVec3 vPred = xyz(fc.mVelocity_InvMass[i]);
        if(x.w > 0.f && t.maxLinearVelocity > 0.f && t.maxLinearVelocity < PX_MAX_REAL)
        {
            const float vSq = vPred.magnitudeSquared();
            const float limSq = t.maxLinearVelocity * t.maxLinearVelocity;
            if(vSq > limSq && vSq > 1.0e-12f)
                vPred *= t.maxLinearVelocity * PxRecipSqrt(vSq);
        }
        t.state[i] = {start, x.w > 0.f ? start + vPred * dt : start, start, x.w};
        t.heads[i] = PX_MAX_U32;
        if(t.attachHeads) t.attachHeads[i] = PX_MAX_U32;
        if(t.coupleHeads) t.coupleHeads[i] = PX_MAX_U32;
        if(t.femAttachHeads) t.femAttachHeads[i] = PX_MAX_U32;
        surfaceElasticSeed(t, fc, i);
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
#if defined(__CUDACC__)
#define AVBD_SHEET_NOINLINE __device__ __noinline__
#else
#define AVBD_SHEET_NOINLINE inline
#endif

template<bool residualOnly>
AVBD_SHEET_NOINLINE void solveStaticSurfaceContact(const SurfaceTable& t, PxU32 id,
    const SurfaceState& state, const PxVec3& p, float inertia,
    const PxVec3& g, const PxMat33& H, PxVec3& dp,
    PxVec3& staticNormal, PxVec3& staticResidual, float& extraStiff, bool& hasStaticResidual)
{
    PxU32 bestRow=PX_MAX_U32;
    float bestPen=0.f, bestGap=0.f;
    for(PxU32 ref=t.heads[id];ref!=PX_MAX_U32;)
    {
        const auto& row=t.rows[ref/3];
        if(!row.isDynamic && row.arity==1)
        {
            const float gap=row.normal.dot(p-row.endPoint)-row.restOffset;
            const float pen=gap+row.normal.dot(dp);
            if(pen<bestPen){bestPen=pen;bestGap=gap;bestRow=ref/3;}
        }
        ref=row.next[ref%3];
    }
    if(bestRow==PX_MAX_U32)return;
    // Exact Schur-complement Signorini-Coulomb contact solve on the deepest
    // binding static/kinematic plane: enforces n.dot(dp) = -gap and solves
    // the exact coupled 3D Coulomb stick/slip problem without penalty lag.
    const auto& row=t.rows[bestRow];
    staticNormal=row.normal;
    PxVec3 u(0.f);
    if(!avbdSolveNodal3<float>(H,-staticNormal,u,NULL,inertia))return;
    const float wn=staticNormal.dot(u);
    if(!(wn>0.f))return;
    const float fn=bestPen/wn;
    const PxVec3 dpNoFric=dp-u*fn;
    const PxVec3 toTarget=state.start+row.rigidTravel-p;
    const PxVec3 dpStick=toTarget-staticNormal*(staticNormal.dot(toTarget)+bestGap);
    const PxVec3 dsFree=dpNoFric-dpStick;
    const float dsLen=dsFree.magnitude();
    const float cap=row.friction*(-fn);
    float alpha=1.f;
    if(cap>0.f)
    {
        if(dsLen>0.f)
        {
            const float q=dsFree.dot(H*dsFree);
            alpha=q>0.f?PxMax(0.f,1.f-(cap*dsLen)/q):0.f;
        }
        else
        {
            alpha=0.f;
        }
    }
    dp=dpStick+dsFree*alpha;
    if(residualOnly)
    {
        // Smooth physical Coulomb residual and secant tangent stiffness for
        // coarse basis at contact-penalty scale (matching arity==3 rows so
        // fine-grid membrane Hessians do not freeze coarse clusters on moving
        // kinematic supports).
        (void)inertia;
        const PxVec3 gT=g-staticNormal*staticNormal.dot(g);
        const PxVec3 slipVec=-toTarget+staticNormal*staticNormal.dot(toTarget);
        const float slipLen=slipVec.magnitude();
        const float stCap=row.rho/AVBD_CONTACT_CONDITIONING;
        const float activeSlip=(alpha>0.f && dsLen>0.f)?PxMax(slipLen,dsLen):slipLen;
        const float st=(cap>0.f)?((activeSlip*stCap>cap)?(cap/activeSlip):stCap):0.f;
        PxVec3 fric(0.f);
        if(cap>0.f)
        {
            if(alpha>0.f && dsLen>0.f)
            {
                fric=dsFree*(cap/dsLen);
            }
            else
            {
                fric=slipVec*st-gT;
                const float fLen=fric.magnitude();
                if(fLen>cap && fLen>0.f) fric*=(cap/fLen);
            }
        }
        staticResidual=gT+fric;
        extraStiff+=PxMax(row.rho,st);
        hasStaticResidual=true;
    }
}

#include "SurfaceOgc.cuh"

template<bool residualOnly>
AVBD_SHEET_NOINLINE void solveSurfaceNode(const SurfaceTable& t,SurfaceView& fc,PxU32 id,float dt,bool substepped=false
#if defined(__CUDACC__)
    ,const AvbdGpuLivePose* livePoses=NULL
#endif
)
{
    const auto state=t.state[id];
    if(state.invMass==0)
    {
        if(residualOnly)
        {
            t.residual[id]=PxVec3(0);
            t.supportNormals[id]=PxVec3(0);
            t.snapshot[id]=PxVec3(0);
        }
        return;
    }
    const PxVec3 p=xyz(fc.mPosition_InvMass[id]);
    const float inertia=1/(dt*dt*state.invMass);
    (void)substepped;
    PxVec3 g=(p-state.hat)*inertia;
    PxMat33 H=PxMat33(PxIdentity)*inertia;
    float extraStiff=0.f;
    const bool needMetric=!residualOnly || (t.heads[id]!=PX_MAX_U32);
    for(PxU32 j=t.offsets[id];j<t.offsets[id+1];++j)
    {
        const PxU32 ref=t.refs[j],k=ref%4;
        const auto& e=t.elements[ref/4];
        PxVec3 x[4];
        const PxU32 ar=e.arity();
        for(PxU32 a=0;a<ar;++a) x[a]=xyz(fc.mPosition_InvMass[e.node[a]]);
        if(e.isMembrane())
        {
            const bool ok=needMetric?surfaceMembrane<true>(e,t.mu,t.lambda,x,k,g,H):surfaceMembrane<false>(e,t.mu,t.lambda,x,k,g,H);
            if(!ok){surfaceAdd(t.diagnostics+3,1u);return;}
            if(t.elasticDamp>0.f)
            {
                // Rotation-invariant Kelvin-Voigt membrane damping on Green strain rate.
                const float eta=t.elasticDamp/dt;
                const PxVec3 d1=x[1]-x[0], d2=x[2]-x[0];
                const PxVec3 a=d1*e.mem.s1x;
                const PxVec3 b=d1*e.mem.s1y+d2*e.mem.s2y;
                const PxVec3 s0=t.state[e.node[0]].start, s1=t.state[e.node[1]].start, s2=t.state[e.node[2]].start;
                const PxVec3 d10=s1-s0, d20=s2-s0;
                const PxVec3 a0=d10*e.mem.s1x;
                const PxVec3 b0=d10*e.mem.s1y+d20*e.mem.s2y;
                const float e00=0.5f*(a.magnitudeSquared()-a0.magnitudeSquared());
                const float e11=0.5f*(b.magnitudeSquared()-b0.magnitudeSquared());
                const float e01=0.5f*(a.dot(b)-a0.dot(b0));
                const float tr=e00+e11;
                const float u=t.mu*e.mem.area*eta, l=t.lambda*e.mem.area*eta;
                const float s00=2.f*u*e00+l*tr, s11=2.f*u*e11+l*tr, s01=2.f*u*e01;
                float sx, sy;
                e.memShape(k, sx, sy);
                g+=a*(s00*sx+s01*sy)+b*(s01*sx+s11*sy);
                if(needMetric)
                {
                    const PxVec3 fs=a*sx+b*sy;
                    const float ss=sx*sx+sy*sy;
                    H+=(avbdNodalOuter(a,a)+avbdNodalOuter(b,b))*(u*ss)+avbdNodalOuter(fs,fs)*(u+l);
                }
            }
        }
        else
        {
            AvbdNodalShellRest hRest;
            hRest.kind=AvbdNodalShellRest::Hinge;
            hRest.length=e.hinge.length;
            hRest.restCos=e.hinge.restCos;
            hRest.restSin=e.hinge.restSin;
            const auto h=avbdSampleNodalShell(hRest,x,t.mu,t.lambda,e.hinge.bend,k);
            if(!h.valid){surfaceAdd(t.diagnostics+3,1u);return;}
            g+=h.gradient; if(needMetric)H+=h.metric;
            if(t.bendDamp>0.f && e.hinge.bend>0.f)
            {
                // Rotation-invariant viscous dihedral damping relative to step start.
                const PxVec3 s0=t.state[e.node[0]].start, s1=t.state[e.node[1]].start,
                             s2=t.state[e.node[2]].start, s3=t.state[e.node[3]].start;
                const PxVec3 es=s0-s2, fs=s1-s2, hs=s3-s2;
                PxVec3 ns0=hs.cross(es), ns1=fs.cross(hs);
                const float rs0=ns0.magnitude(), rs1=ns1.magnitude(), ls=hs.magnitude();
                const PxVec3 ec=x[0]-x[2], fc0=x[1]-x[2], hc=x[3]-x[2];
                PxVec3 nc0=hc.cross(ec), nc1=fc0.cross(hc);
                const float rc0=nc0.magnitude(), rc1=nc1.magnitude(), lc=hc.magnitude();
                if(rs0>0.f && rs1>0.f && ls>0.f && rc0>0.f && rc1>0.f && lc>0.f)
                {
                    ns0/=rs0; ns1/=rs1; nc0/=rc0; nc1/=rc1;
                    const PxVec3 axS=hs/ls, axC=hc/lc;
                    const float cosS=ns0.dot(ns1), sinS=axS.dot(ns0.cross(ns1));
                    const float cosC=nc0.dot(nc1), sinC=axC.dot(nc0.cross(nc1));
                    const float dSin=sinC*cosS-cosC*sinS;
                    const float w0=(k==0u?1.f:0.f), w1=(k==1u?1.f:0.f), w2=(k==2u?1.f:0.f), w3=(k==3u?1.f:0.f);
                    const float edgeW=w3-w2;
                    const PxVec3 dTheta=nc0*((edgeW*axC.dot(ec)-(w0-w2)*lc)/rc0)+
                        nc1*((edgeW*axC.dot(fc0)-(w1-w2)*lc)/rc1);
                    const float kd=e.hinge.bend*e.hinge.length*(t.bendDamp/dt);
                    g+=dTheta*(kd*dSin);
                    if(residualOnly) extraStiff+=kd*dTheta.magnitudeSquared();
                    if(needMetric) H+=avbdNodalOuter(dTheta,dTheta)*kd;
                }
            }
        }
    }
    if(!t.disableSelfCollision && t.planeRanges && t.features)
    {
        const auto range=t.planeRanges[id];
        const PxU32 myColor=residualOnly?PX_MAX_U32:t.nodeColor[id];
        for(PxU32 j=range.x;j<range.z;++j)
        {
            const PxU32 ref=t.forceRefs[j];
            const auto& r=t.features[ref/6];const auto k=ref%6;
            const float gap=r.gap+selfMotion(t,r,fc,myColor,id);
            const auto env=avbdOGCNormalEnvelope(gap,r.dual.x,r.rho,t.ogcSep,r.rho);
            const float w=r.weights[k];
            g-=r.n*(w*env.force);
            if(residualOnly)
            {
                // Coherent layer shift changes the feature gap by sum_a w_a = 1,
                // so the nodal share of layer-level OGC stiffness scales as |w|.
                extraStiff+=PxAbs(w)*env.hessian;
                if(needMetric) H+=avbdNodalOuter(r.n,r.n)*(PxAbs(w)*env.hessian);
            }
            else
            {
                // Parallel same-color OGC updates read t.snapshot (Jacobi).
                // Majorize (sum_{same} w_a dx_a)^2 by (sum_{same} |w_a|) * sum |w_a| dx_a^2
                // so dense multi-layer folds cannot ping-pong across iterations.
                float sameWeight=0.f;
                for(PxU32 a=0;a<r.size;++a)
                    if(t.nodeColor[r.ids[a]]==myColor) sameWeight+=PxAbs(r.weights[a]);
                H+=avbdNodalOuter(r.n,r.n)*(PxAbs(w)*sameWeight*env.hessian);
            }
        }
    }
    const float guard=8*PX_EPS_F32*(1+p.abs().maxElement());
    bool hasStaticPlane=false;
    for(PxU32 ref=t.heads[id];ref!=PX_MAX_U32;)
    {
        const auto& row=t.rows[ref/3];const auto k=ref%3;
        if(!row.isDynamic && row.arity==1)
        {
            hasStaticPlane=true;
        }
        else
        {
            const float w=row.weights[k];
            PxVec3 f(0);float sn=0.f,st=0.f;
            surfaceForce(row,surfaceDelta(t,row,fc),f,sn,st);
            g+=f*w;
            if(residualOnly) extraStiff+=(row.isDynamic?st:PxMax(sn,st))*(w*w);
            if(needMetric) H+=(avbdNodalOuter(row.normal,row.normal)*(sn-st)+PxMat33(PxIdentity)*st)*(w*w);
        }
        ref=row.next[k];
    }
    if(t.attachHeads && t.attachRows)
    {
        for(PxU32 ref=t.attachHeads[id];ref!=PX_MAX_U32;)
        {
            const auto& aRow=t.attachRows[ref/3];
            const auto k=ref%3;
            const float w=aRow.weights[k];
            PxVec3 xc(0.f);
            for(PxU32 m=0u;m<aRow.arity;++m)
                xc+=xyz(fc.mPosition_InvMass[aRow.vertices[m]])*aRow.weights[m];
            const PxVec3 err=xc-aRow.targetWorld;
            const PxVec3 f=aRow.dual+err*aRow.rho;
            g+=f*w;
            if(residualOnly) extraStiff+=aRow.rho*(w*w);
            if(needMetric) H+=PxMat33(PxIdentity)*(aRow.rho*(w*w));
            ref=aRow.next[k];
        }
    }
#if defined(__CUDACC__)
    if(t.coupleHeads && t.couplingRows)
    {
        for(PxU32 ref=t.coupleHeads[id];ref!=PX_MAX_U32;)
        {
            const AvbdGpuCouplingRow& row=t.couplingRows[ref>>2];
            const PxU32 k=ref&3u;
            if((row.flags & eAVBD_COUPLE_ACTIVE) && (row.rho>0.f))
            {
                const float w=row.weights[k];
                if(row.flags & eAVBD_COUPLE_CONTACT)
                {
                    const PxVec3 n=row.normal;
                    PxVec3 rigidDisp(0.f);
                    if(row.body!=0u && livePoses)
                    {
                        const AvbdGpuLivePose lp=livePoses[row.body];
                        rigidDisp=(lp.p+lp.q.rotate(row.localAnchor))-row.startAnchor;
                    }
                    PxVec3 delta=-rigidDisp;
                    for(PxU32 m=0u;m<row.arity;++m)
                        delta+=(xyz(fc.mPosition_InvMass[row.nodes[m]])-t.state[row.nodes[m]].start)*row.weights[m];
                    const softCoupling::ContactEval ev=softCoupling::evalContactForce(row,n,delta);
                    g+=ev.force*w;
                    if(residualOnly) extraStiff+=ev.st1*(w*w);
                    if(needMetric) H+=softCoupling::contactHessian3(n,ev)*(w*w);
                }
                else
                {
                    PxVec3 xc(0.f);
                    for(PxU32 m=0u;m<row.arity;++m)
                        xc+=xyz(fc.mPosition_InvMass[row.nodes[m]])*row.weights[m];
                    PxVec3 pRb=row.localAnchor;
                    if(row.body!=0u && livePoses)
                    {
                        const AvbdGpuLivePose lp=livePoses[row.body];
                        pRb=lp.p+lp.q.rotate(row.localAnchor);
                    }
                    const PxVec3 f=row.dual+(xc-pRb)*row.rho;
                    g+=f*w;
                    if(residualOnly) extraStiff+=row.rho*(w*w);
                    if(needMetric) H+=PxMat33(PxIdentity)*(row.rho*(w*w));
                }
            }
            ref=row.next[k];
        }
    }
    if(t.femAttachHeads && t.femAttachRows)
    {
        for(PxU32 ref=t.femAttachHeads[id];ref!=PX_MAX_U32;)
        {
            const AvbdGpuFemAttachRow& fRow=t.femAttachRows[ref>>3];
            const PxU32 side=(ref>>2)&1u;
            const PxU32 k=ref&3u;
            if((fRow.flags & eAVBD_FEM_ATT_ACTIVE) && (fRow.rho>0.f))
            {
                const PxU32 arity=(side==0u)?fRow.arity0:fRow.arity1;
                const PxU32* nds=(side==0u)?fRow.nodes0:fRow.nodes1;
                const PxReal* wts=(side==0u)?fRow.weights0:fRow.weights1;
                PxVec3 pSelf(0.f);
                for(PxU32 m=0u;m<arity;++m)
                    pSelf+=xyz(fc.mPosition_InvMass[nds[m]])*wts[m];
                const PxVec3 pOther=(side==0u)?fRow.p1:fRow.p0;
                const float sign=(side==0u)?1.f:-1.f;
                const float w=wts[k];
                const bool sameDomainJacobi=!(fRow.flags & (eAVBD_FEM_ATT_VOL0 | eAVBD_FEM_ATT_VOL1));
                const float mmScale=sameDomainJacobi ? 2.f : 1.f;
                if(fRow.flags & eAVBD_FEM_ATT_CONTACT)
                {
                    const PxVec3 delta=(side==0u)
                        ? ((pSelf-fRow.p0Start)-(pOther-fRow.p1Start))
                        : ((pOther-fRow.p0Start)-(pSelf-fRow.p1Start));
                    const softCoupling::ContactEval ev=softCoupling::evalFemContactForce(fRow,delta);
                    g+=ev.force*(sign*w);
                    if(residualOnly) extraStiff+=mmScale*ev.st1*(w*w);
                    if(needMetric) H+=softCoupling::contactHessian3(fRow.normal,ev)*(mmScale*w*w);
                }
                else
                {
                    const PxVec3 err=(side==0u)?(pSelf-pOther):(pOther-pSelf);
                    const PxVec3 f=fRow.dual+err*fRow.rho;
                    g+=f*(sign*w);
                    if(residualOnly) extraStiff+=mmScale*fRow.rho*(w*w);
                    if(needMetric) H+=PxMat33(PxIdentity)*(mmScale*fRow.rho*(w*w));
                }
            }
            ref=(side==0u)?fRow.next0[k]:fRow.next1[k];
        }
    }
    if(t.particleFemLoads)
    {
        const AvbdGpuParticleFemVertLoad ld=t.particleFemLoads[id];
        const float hTrace=ld.h00+ld.h11+ld.h22;
        if(hTrace>0.f || ld.gx!=0.f || ld.gy!=0.f || ld.gz!=0.f)
        {
            const PxMat33 hLd(
                PxVec3(ld.h00,ld.h01,ld.h02),
                PxVec3(ld.h01,ld.h11,ld.h12),
                PxVec3(ld.h02,ld.h12,ld.h22));
            const PxVec3 dpRef=p-PxVec3(ld.refX,ld.refY,ld.refZ);
            g+=PxVec3(ld.gx,ld.gy,ld.gz)+hLd*dpRef;
            if(residualOnly) extraStiff+=hTrace;
            if(needMetric) H+=hLd;
        }
    }
#endif
    PxVec3 dp(0.f);
    PxVec3 staticNormal(0.f), staticResidual(0.f);
    bool hasStaticResidual=false;
    if(!residualOnly || hasStaticPlane)
    {
        if(!avbdSolveNodal3<float>(H,g,dp,NULL,inertia)){surfaceAdd(t.diagnostics+3,1u);return;}
        if(hasStaticPlane)
            solveStaticSurfaceContact<residualOnly>(t,id,state,p,inertia,g,H,dp,
                staticNormal,staticResidual,extraStiff,hasStaticResidual);
    }
    if(residualOnly)
    {
        if(hasStaticResidual)
        {
            t.supportNormals[id]=staticNormal;
            t.residual[id]=staticResidual;
            t.snapshot[id]=PxVec3(extraStiff,0.f,0.f);
            return;
        }
        // Restrict the coarse displacement to the tangent of a binding dynamic
        // or triangle support when the residual points into it.
        PxVec3 normal(0);
        float inward=0;
        for(PxU32 ref=t.heads[id];ref!=PX_MAX_U32;)
        {
            const auto& row=t.rows[ref/3];
            const float gap=(row.isDynamic || row.arity!=1)
                ? (row.gap+surfaceDelta(t,row,fc).dot(row.normal))
                : (row.normal.dot(p-row.endPoint)-row.restOffset);
            const float load=row.normal.dot(g);
            if(gap<=guard && load>inward){normal=row.normal;inward=load;}
            ref=row.next[ref%3];
        }
#if defined(__CUDACC__)
        if(t.coupleHeads && t.couplingRows)
        {
            for(PxU32 ref=t.coupleHeads[id];ref!=PX_MAX_U32;)
            {
                const AvbdGpuCouplingRow& row=t.couplingRows[ref>>2];
                if((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT)) ==
                    (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT))
                {
                    const PxVec3 n=row.normal;
                    PxVec3 rigidDisp(0.f);
                    if(row.body!=0u && livePoses)
                    {
                        const AvbdGpuLivePose lp=livePoses[row.body];
                        rigidDisp=(lp.p+lp.q.rotate(row.localAnchor))-row.startAnchor;
                    }
                    PxVec3 delta=-rigidDisp;
                    for(PxU32 m=0u;m<row.arity;++m)
                        delta+=(xyz(fc.mPosition_InvMass[row.nodes[m]])-t.state[row.nodes[m]].start)*row.weights[m];
                    const float gap=row.gap+delta.dot(n);
                    const float load=n.dot(g);
                    if(gap<=guard && load>inward){normal=n;inward=load;}
                }
                ref=row.next[ref&3u];
            }
        }
#endif
        t.supportNormals[id]=normal;
        t.residual[id]=g-normal*inward;
        t.snapshot[id]=PxVec3(extraStiff,0.f,0.f);
        return;
    }
    fc.mPosition_InvMass[id]=pack(projectSurfaceOgc(t,fc,id,admissibleRigid(t,fc,id,p+dp),p),state.invMass);
}

AVBD_SHEET_FN void seedSurface(const SurfaceTable& t,SurfaceView& fc,PxU32 tid,PxU32 stride)
{
    for(PxU32 i=tid;i<t.count;i+=stride)
    {
        const auto s=t.state[i];
        fc.mPosition_InvMass[i]=pack(s.invMass>0?projectSurfaceOgc<true>(t,fc,i,t.seeds[i],s.start):s.start,s.invMass);
    }
}

#include "SurfaceBasis.cuh"
#include "SurfaceEndPlane.cuh"

#if defined(__CUDACC__)
template<bool BlockLocal = false>
AVBD_SHEET_FN void surfacePrimal(const SurfaceTable& t, SurfaceView& fc,float dt,PxU32 tid,PxU32 stride,
    PxU32 iteration,PxU32 totalIterations=4u,bool substepped=false,const AvbdGpuLivePose* livePoses=NULL)
{
    if (iteration == 0)
    {
        // Advect moving end-planes across stacked pleats so coherent skirt
        // motion reaches t.seeds without artificial half-step OGC drag.
        const PxU32 sweeps = substepped ? 1u : 2u;
        for (PxU32 sweep = 0; sweep < sweeps; ++sweep)
        {
            recenterSurfaceEndPlanes(t,fc,tid,stride);
            surfaceBarrier<BlockLocal>();
            for (PxU32 v = tid; v < t.count; v += stride)
            {
                const SurfacePosition accepted = fc.mPosition_InvMass[v];
                if (accepted.w > 0)
                    fc.mPosition_InvMass[v] = pack(projectSurfaceOgc<true>(t,fc,v,t.seeds[v],xyz(accepted)),accepted.w);
            }
            surfaceBarrier<BlockLocal>();
        }
    }
    // Pre-smoothed fine-to-coarse V-cycle: run colored 3x3 GS BEFORE coarse
    // basis restriction on non-final iterations (spans 2 -> 4 -> 8) so raw
    // OGC-clipped seed residuals are smoothed prior to coarse projection, and
    // run span-2 basis BEFORE final colored GS polish so BDF velocity
    // publication always follows local contact/elastic convergence.
    const bool finalIter = (iteration + 1u >= totalIterations);
    const PxU32 topLvl = (t.numLevels > 0u) ? (t.numLevels - 1u) : 0u;
    const PxU32 numLevels = (topLvl > 1u && t.levels[topLvl].count < 16u) ? topLvl : (topLvl + 1u);
    if (finalIter)
    {
        recenterSurfaceEndPlanes(t,fc,tid,stride);
        surfaceBarrier<BlockLocal>();
        surfaceBasisPrimal<BlockLocal>(t,fc,dt,tid,stride,t.levels[0],livePoses);
    }
    recenterSurfaceEndPlanes(t,fc,tid,stride);
    for(PxU32 i=tid;i<t.count;i+=stride)t.snapshot[i]=xyz(fc.mPosition_InvMass[i]);
    surfaceBarrier<BlockLocal>();
    const bool revColors=(iteration&1u)!=0u;
    for(PxU32 ci=0;ci<t.colors;++ci)
    {
        const PxU32 c=revColors?(t.colors-1u-ci):ci;
        for(PxU32 j=t.colorEnds[c]+tid;j<t.colorEnds[c+1];j+=stride)
            solveSurfaceNode<false>(t,fc,t.order[j],dt,substepped,livePoses);
        surfaceBarrier<BlockLocal>();
    }
    recenterSurfaceEndPlanes(t,fc,tid,stride);
    if (!finalIter)
    {
        surfaceBarrier<BlockLocal>();
        surfaceBasisPrimal<BlockLocal>(t,fc,dt,tid,stride,t.levels[iteration % numLevels],livePoses);
        recenterSurfaceEndPlanes(t,fc,tid,stride);
    }
}
#endif
AVBD_SHEET_FN void surfaceDual(const SurfaceTable& t,SurfaceView& fc,PxU32 tid,PxU32 stride, PxU32 end = PX_MAX_U32, float dynGrow = 4.f)
{
    if(!t.disableSelfCollision && t.featureCount && t.features)
    {
        for(PxU32 i=tid;i<end && i<PxMin(*t.featureCount,t.featureCapacity);i+=stride)
        {
            auto& r=t.features[i];
            if(r.rho==0)continue;
            const float gap=r.gap+selfMotion(t,r,fc,PX_MAX_U32,PX_MAX_U32);
            r.dual.x=-avbdOGCNormalResolvent(-r.dual.x-r.rho*gap,r.rho,t.ogcSep,r.rho);
        }
    }
    for(PxU32 i=tid;i<end && i<PxMin(*t.nrRows,t.capacity);i+=stride)
    {
        auto& r=t.rows[i];
        if(r.arity==0 || r.slot!=t.slot)continue;
        PxVec3 force;float sn,st;
        surfaceForce(r,surfaceDelta(t,r,fc),force,sn,st);
        r.dual=force;
        if(r.isDynamic && sn>0.f)
            r.rho=PxMin(r.rho*dynGrow,AVBD_CONTACT_PENALTY_MAX);
    }
    if(t.attachRows && t.attachCount)
    {
        for(PxU32 i=tid;i<end && i<t.attachCount;i+=stride)
        {
            auto& r=t.attachRows[i];
            if(r.arity==0u || !(r.rho>0.f)) continue;
            PxVec3 xc(0.f);
            for(PxU32 m=0u;m<r.arity;++m)
                xc+=xyz(fc.mPosition_InvMass[r.vertices[m]])*r.weights[m];
            const PxVec3 err=xc-r.targetWorld;
            r.dual+=err*r.rho;
            r.rho=PxMin(r.rho*2.0f,AVBD_CONTACT_PENALTY_MAX);
        }
    }
}
#if defined(__CUDACC__)
AVBD_SHEET_FN void publishSurface(const SurfaceTable& t,SurfaceView& fc,float dt,PxU32 tid,PxU32 stride,float fullDt=0.f)
{
    for(PxU32 i=tid;i<t.count;i+=stride)
    {
        if(t.diagnostics[3])
        {
            const SurfacePosition fs=pack(t.state[i].frameStart,t.state[i].invMass);
            fc.mPosition_InvMass[i]=fs;
            fc.mVelocity_InvMass[i]=pack(PxVec3(0.f),t.state[i].invMass);
            fc.mAccumulatedDeltaPos[i]=pack(PxVec3(0.f),t.state[i].invMass);
            fc.mPrevPositionInContactOffset[i]=fs;
            continue;
        }
        const SurfacePosition x=fc.mPosition_InvMass[i];
        const auto dSub=xyz(x)-t.state[i].start;
        const auto dFrame=xyz(x)-t.state[i].frameStart;
        PxVec3 vel=dSub/dt;
        if(fullDt>dt)
        {
            // Clamp substep velocity magnitude by gravity-compensated full-step
            // average speed (matching TGS cloth velocity averaging without losing
            // free-fall gravity acceleration or adding a velocity floor at rest).
            const PxVec3 frameVel=dFrame/fullDt;
            PxVec3 avgVel=frameVel;
            const float gSq=t.gravity.magnitudeSquared();
            if(gSq>0.f)
            {
                const float gMag=PxSqrt(gSq);
                const PxVec3 gDir=t.gravity/gMag;
                const float vFall=frameVel.dot(gDir);
                if(vFall>0.f)
                {
                    const float maxRamp=0.5f*(fullDt-dt)*gMag;
                    const float rampRatio=(fullDt-dt)/(fullDt+dt);
                    avgVel+=gDir*PxMin(maxRamp,rampRatio*vFall);
                }
            }
            const float avgSq=avgVel.magnitudeSquared();
            const float velSq=vel.magnitudeSquared();
            if(avgSq<velSq && velSq>0.f)
                vel*=PxSqrt(avgSq/velSq);
            const float settleTol=fc.mSettlingThreshold*fullDt;
            if(settleTol>0.f && dFrame.magnitudeSquared()<settleTol*settleTol)
                vel*=1.f-PxMin(1.f,fc.mSettlingDamping*fullDt);
        }
        if(x.w>0.f && t.maxLinearVelocity>0.f && t.maxLinearVelocity<PX_MAX_REAL)
        {
            const float vSq=vel.magnitudeSquared();
            const float limSq=t.maxLinearVelocity*t.maxLinearVelocity;
            if(vSq>limSq && vSq>1.0e-12f)
                vel*=t.maxLinearVelocity*PxRecipSqrt(vSq);
        }
        fc.mVelocity_InvMass[i]=pack(vel,x.w);
        fc.mAccumulatedDeltaPos[i]=pack(dFrame,x.w);
        fc.mPrevPositionInContactOffset[i]=x;
    }
}

#endif

#endif // DY_AVBD_SURFACE_PRIMAL_CUH
