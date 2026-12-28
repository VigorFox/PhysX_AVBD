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

#ifndef PXG_AVBD_VOLUME_ROWS_CUH
#define PXG_AVBD_VOLUME_ROWS_CUH
#include "avbd/AvbdVolumeTable.h"
#include "PxgSoftBody.h"
#include "PxsDeformableVolumeMaterialCore.h"

namespace physx {
namespace volumeRows {
__device__ inline PxVec3 vector3(float4 v) { return PxVec3(v.x,v.y,v.z); }

// Free displacement excludes this row's previous response. Return its
// new displacement contribution, with one Coulomb disk per witness.
__device__ inline PxVec3 supportResponse(const AvbdVolumeContact& row,const PxVec3& free,bool* isStick=NULL)
{
    const PxVec3 n=row.normal;
    const PxReal dn=n.dot(free), normal=-(row.gap+dn);
    if(normal<=0)
    {
        if(isStick)*isStick=false;
        return PxVec3(0);
    }
    const PxReal radius=row.friction*normal;
    PxVec3 tangent=n*dn-free;
    const PxReal norm2=tangent.magnitudeSquared();
    const bool stick=(row.friction>0 && norm2<=radius*radius);
    if(isStick)*isStick=stick;
    if(norm2>radius*radius)tangent*=radius/PxSqrt(norm2);
    return n*normal+tangent;
}

// Local coupled Gauss-Seidel contact solve on one sorted tetrahedron whose
// four vertices are exclusively owned by this thread within its color.
__device__ inline PxReal projectTetContacts(const AvbdVolumeTable& t,const PxgSoftBody& b,
    PxU32 sortedTet,PxU32 passes)
{
    const PxU32* v=t.elements[sortedTet].nodes;
    const PxReal invM[4]={
        b.mSimPosition_InvMass[v[0]].w, b.mSimPosition_InvMass[v[1]].w,
        b.mSimPosition_InvMass[v[2]].w, b.mSimPosition_InvMass[v[3]].w};
    PxVec3 m[4]={t.motion[v[0]], t.motion[v[1]], t.motion[v[2]], t.motion[v[3]]};
    PxReal maxPen=0.f;
    for(PxU32 pass=0;pass<passes;++pass)
    {
        maxPen=0.f;
        PxU32 i=t.heads[sortedTet];
        for(PxU32 j=0;i!=PX_MAX_U32 && j<AvbdVolumeTable::MaxContactsPerTet;++j)
        {
            auto& row=t.contacts[i];
            PxReal mobility=0;
            PxVec3 displacement(0);
            PxReal coeff[4];
            for(PxU32 a=0;a<4;++a)
            {
                const PxReal w=row.weights[a];
                coeff[a]=invM[a]*w;
                mobility+=coeff[a]*w;
                displacement+=m[a]*w;
            }
            i=row.next;
            if(mobility==0)
            {
                if(row.gap+row.normal.dot(displacement)<0)atomicOr(t.invalid,4u);
                continue;
            }
            const PxReal curGap=row.gap+row.normal.dot(displacement-row.rigidDisp);
            if(curGap<0.f)maxPen=PxMax(maxPen,-curGap);
            const PxVec3 free=(displacement-row.rigidDisp)-row.reaction*mobility;
            const PxVec3 next=supportResponse(row,free)/mobility, delta=next-row.reaction;
            row.reaction=next;
            for(PxU32 a=0;a<4;++a)m[a]+=delta*coeff[a];
        }
        if(pass==0 && i!=PX_MAX_U32)atomicOr(t.invalid,16u);
    }
    for(PxU32 a=0;a<4;++a)t.motion[v[a]]=m[a];
    return maxPen;
}

// A GPU NP witness has already been mapped onto a simulation tetrahedron.
// Exact one-vertex supports have a diagonal response. Group all other
// witnesses by sorted simulation tetrahedron on the same color intervals,
// then deduplicate identical embedded witnesses within each active tet.
__device__ __noinline__ void compileContacts(const AvbdVolumeTable& t,const PxgSoftBody& b,
    const IterativeSolveDataAvbd& iter,PxU32 count,PxU32 tid,PxU32 stride)
{
    const auto& np=t.np;
    if(count>np.capacity || b.mNumTetsGM!=t.rows || b.mNumVertsGM!=t.count)
    {
        if(!tid)atomicOr(t.invalid,16u);
        return;
    }
    if(!tid && t.stats)
    {
        atomicAdd(t.stats,1u);
        atomicAdd(t.stats+1,count);
        atomicMax(t.stats+3,count);
    }
    for(PxU32 i=tid;i<count;i+=stride)
    {
        auto& row=t.contacts[i];
        row.next=PX_MAX_U32;
        row.body=0u;
        row.isDynamic=0u;
        row.rigidMobility=0.f;
        row.rigidDisp=PxVec3(0.f);
        row.localArm=PxVec3(0.f);
        row.startPoint=PxVec3(0.f);
        const PxgFemOtherContactInfo info=np.info[i];
        const PxNodeIndex node(info.pairInd0);
        const PxU32 key=PxU32(info.pairInd1), origTet=PxGetSoftBodyElementIndex(key);
        if(PxGetSoftBodyId(key)!=t.slot)
        {
            atomicOr(t.invalid,1u);
            continue;
        }
        if(node.isArticulation() && (!iter.useFeatherstoneCoupling || !iter.artiCoreDesc || !iter.artiLinkBase))
        {
            atomicOr(t.invalid,1u);
            continue;
        }
        if(origTet==PX_MAX_NB_DEFORMABLE_VOLUME_TET)continue; // Invalidated by native remapping.
        if(origTet>=t.rows || info.getRigidMaterialIndex()>=np.rigidMaterialCount ||
           b.mMaterialIndices[origTet]>=np.volumeMaterialCount)
        {
            atomicOr(t.invalid,32u);
            continue;
        }
        const float4 n=np.normals[i],p=np.points[i],bc=np.barycentrics[i];
        const auto& rigid=np.rigidMaterials[info.getRigidMaterialIndex()];
        const auto& mat=np.volumeMaterials[b.mMaterialIndices[origTet]];
        row.weights=PxVec4(bc.x,bc.y,bc.z,bc.w);
        row.normal=vector3(n);
        row.gap=n.w-p.w;
        row.friction=combineScalars(rigid.dynamicFriction,mat.dynamicFriction,rigid.fricCombineMode);
        row.reaction=PxVec3(0);
        if(!row.normal.isNormalized() || !row.weights.isFinite() ||
           PxAbs(bc.x+bc.y+bc.z+bc.w-1)>1.e-4f || !PxIsFinite(row.gap) ||
           !PxIsFinite(row.friction) || row.friction<0 || !vector3(p).isFinite())
        {
            atomicOr(t.invalid,32u);
            continue;
        }
        if(node.isStaticBody())
        {
            // Static supports accept separated or touching geometry; deep initial overlap fails closed.
            const PxReal roundoff=32*PX_EPS_REAL*(1+vector3(p).magnitude());
            if(n.w < -roundoff)
            {
                atomicOr(t.invalid,1u);
                continue;
            }
        }
        else
        {
            PxU32 rb = 0u;
            if (node.isArticulation())
            {
                const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[node.index()].articulationRemapId;
                if (artiRemapId < iter.totalArticulationCapacity)
                {
                    const PxU32 base = iter.artiLinkBase[artiRemapId];
                    if (base != 0xFFFFFFFFu)
                        rb = base + node.articulationLinkId();
                }
            }
            else
            {
                rb = t.solverIndices ? t.solverIndices[node.index()] : 0u;
            }
            if(rb==0u || rb>=t.numRigidBodies)
            {
                atomicOr(t.invalid,1u);
                continue;
            }
            if(n.w < -0.25f)
            {
                atomicOr(t.invalid,1u);
                continue;
            }
            const AvbdGpuBodyCold& bcBody=iter.bodiesCold[rb];
            const AvbdGpuLivePose lp=iter.livePoses[rb];
            const PxVec3 pWorld=vector3(p);
            row.body=rb;
            row.isDynamic=bcBody.isDynamic ? 1u : 0u;
            row.startPoint=pWorld;
            row.localArm=bcBody.startPose.transformInv(pWorld);
            row.rigidDisp=(lp.p+lp.q.rotate(row.localArm))-pWorld;
            if(row.isDynamic)
            {
                const PxVec3 rW=pWorld-bcBody.startPose.p;
                const PxVec3 rn=bcBody.startPose.q.rotateInv(rW.cross(row.normal));
                row.rigidMobility=bcBody.invMass+
                    rn.x*rn.x*bcBody.invInertia.x+
                    rn.y*rn.y*bcBody.invInertia.y+
                    rn.z*rn.z*bcBody.invInertia.z;
                if(t.dynamicCount) atomicAdd(t.dynamicCount,1u);
            }
        }
        const PxU32 sortedTet=t.tetToSorted[origTet];
        const PxU32* nodes=t.elements[sortedTet].nodes;
        row.next=sortedTet;
        row.vertex=PX_MAX_U32;
        for(PxU32 j=0;j<4;++j)
        {
            // Remapping a vertex through a tetrahedron inverse can round
            // its barycentrics. Exact position equality is also a certificate.
            if(vector3(p)!=vector3(b.mSimPosition_InvMass[nodes[j]]) &&
               (row.weights[j]!=1 || row.weights[(j+1)&3]!=0 || row.weights[(j+2)&3]!=0 || row.weights[(j+3)&3]!=0))
                continue;
            const PxU32 v=nodes[j];
            row.vertex=v;
            row.weights=PxVec4(0.f);
            row.weights[j]=1;
            if(atomicMin(t.support+v,i)==PX_MAX_U32)
            {
                t.activeVertices[atomicAdd(t.activeCounts+t.nbColors+1,1u)]=v;
                if(t.stats)atomicAdd(t.stats+4,1u);
            }
            break;
        }
    }
    avbdGridSync();
    for(PxU32 i=tid;i<count;i+=stride)
    {
        auto& row=t.contacts[i];
        const PxU32 sortedTet=row.next;
        if(sortedTet==PX_MAX_U32)continue;
        if(row.vertex!=PX_MAX_U32)
        {
            // Only identical half-spaces on the same rigid body with identical friction
            // represent the same constraint. Preserve distinct corner planes and partners.
            const auto& first=t.contacts[t.support[row.vertex]];
            if(row.body==first.body && row.normal.dot(first.normal)>0.9999f &&
               PxAbs(row.gap-first.gap)<1.e-4f && PxAbs(row.friction-first.friction)<1.e-4f) continue;
        }
        const PxU32 prev=atomicExch(t.heads+sortedTet,i);
        row.next=prev;
        if(prev!=PX_MAX_U32)continue;
        PxU32 color=0;
        while(color+1<t.nbColors && sortedTet>=t.colors[color+1])++color;
        const PxU32 lane=atomicAdd(t.activeCounts+color,1u);
        t.activeTets[t.colors[color]+lane]=sortedTet;
        atomicOr(t.activeCounts+t.nbColors,1u<<color);
        if(t.stats)atomicAdd(t.stats+2,1u);
    }
    avbdGridSync();
    // Deduplicate identical embedded witnesses reported by multiple incident
    // collision tets within each active simulation tetrahedron.
    const PxU32 activeMask=t.activeCounts[t.nbColors];
    for(PxU32 mask=activeMask;mask;mask&=mask-1)
    {
        const PxU32 c=PxU32(__ffs(mask)-1);
        const PxU32 nActive=t.activeCounts[c];
        for(PxU32 k=tid;k<nActive;k+=stride)
        {
            const PxU32 sortedTet=t.activeTets[t.colors[c]+k];
            PxU32 keptHead=PX_MAX_U32;
            PxU32 keptCount=0;
            PxU32 cur=t.heads[sortedTet];
            while(cur!=PX_MAX_U32)
            {
                const PxU32 nxt=t.contacts[cur].next;
                const auto& r=t.contacts[cur];
                bool dup=false;
                for(PxU32 p=keptHead;p!=PX_MAX_U32;p=t.contacts[p].next)
                {
                    const auto& q=t.contacts[p];
                    const PxVec4 dw=r.weights-q.weights;
                    const PxReal wDiff=PxMax(PxMax(PxAbs(dw.x),PxAbs(dw.y)),PxMax(PxAbs(dw.z),PxAbs(dw.w)));
                    if(r.body==q.body && wDiff<1.e-4f && r.normal.dot(q.normal)>0.9999f &&
                       PxAbs(r.gap-q.gap)<1.e-4f && PxAbs(r.friction-q.friction)<1.e-4f)
                    {
                        // Keep the tighter gap when witnesses coincide.
                        if(r.gap<q.gap) t.contacts[p].gap=r.gap;
                        dup=true;
                        break;
                    }
                }
                if(!dup)
                {
                    t.contacts[cur].next=keptHead;
                    keptHead=cur;
                    ++keptCount;
                }
                cur=nxt;
            }
            t.heads[sortedTet]=keptHead;
            if(keptCount>AvbdVolumeTable::MaxContactsPerTet) atomicOr(t.invalid,16u);
        }
    }
}

// Exact static-support Schur response of the four mass blocks. Evaluate
// the unilateral and Coulomb projections against the same primal iterate.
// The row stores one accumulated dual; apply only its change, once per pass.
__device__ __noinline__ void solveContacts(const AvbdVolumeTable& t,const PxgSoftBody& b,
    PxU32 tid,PxU32 stride,PxU32 tetSweeps)
{
    const PxU32 activeMask=t.activeCounts[t.nbColors];
    if(activeMask)
    {
        for(PxU32 pass=0;pass<tetSweeps;++pass)
        {
            for(PxU32 mask=activeMask;mask;mask&=mask-1)
            {
                const PxU32 c=PxU32(__ffs(mask)-1);
                const PxU32 nActive=t.activeCounts[c];
                for(PxU32 k=tid;k<nActive;k+=stride)
                    projectTetContacts(t,b,t.activeTets[t.colors[c]+k],pass==0 ? 2u : 1u);
                avbdGridSync();
            }
        }
    }
    const PxU32 count=t.activeCounts[t.nbColors+1];
    if(!count)return;
    for(PxU32 k=tid;k<count;k+=stride)
    {
        const PxU32 v=t.activeVertices[k];
        auto& row=t.contacts[t.support[v]];
        const PxReal w=b.mSimPosition_InvMass[v].w;
        if(!w)
        {
            if(row.gap<0)atomicOr(t.invalid,4u);
            continue;
        }
        const PxVec3 free=(t.motion[v]-row.rigidDisp)-row.reaction*w;
        const PxVec3 response=supportResponse(row,free);
        row.reaction=response/w;
        t.motion[v]=free+row.rigidDisp+response;
    }
    avbdGridSync();
}

// Store the increment, not a rounded world coordinate that would be
// subtracted again in BDF. BP did not advance these buffers.
__device__ inline PxVec3 target(const AvbdVolumeTable& t, const PxgSoftBody& b, PxU32 i, PxReal dt)
{
    const PxReal damp = 1.0f - PxMin(1.0f, PxMax(0.0f, t.linearDamping) * dt);
    return (vector3(b.mSimVelocity_InvMass[i])+t.gravity*dt)*(damp*dt);
}
__device__ __noinline__ void begin(const AvbdVolumeTable& t, const PxgSoftBody& b,
    const IterativeSolveDataAvbd& iter, PxReal dt, PxU32 tid, PxU32 stride)
{
    if(!tid)
    {
        *t.invalid=*t.volumeContacts ? 1u : 0u;
        if(t.dynamicCount) *t.dynamicCount=0u;
    }
    if(t.rigidAccum && t.numRigidBodies)
        softRigid::zeroAccum(t.rigidAccum,t.numRigidBodies,tid,stride,true);
    const PxU32 count=*t.rigidContacts;
    if(count)
    {
        for(PxU32 i=tid;i<t.count;i+=stride)t.support[i]=PX_MAX_U32;
        if(tid<=t.nbColors+1)t.activeCounts[tid]=0;
        for(PxU32 i=tid;i<t.rows;i+=stride)t.heads[i]=PX_MAX_U32;
    }
    avbdGridSync();
    for(PxU32 i=tid;i<t.count;i+=stride)
    {
        const float4 p=b.mSimPosition_InvMass[i];
        const PxVec3 v=vector3(b.mSimVelocity_InvMass[i]);
        if(!(p.w>=0 && PxIsFinite(p.w) && v.isFinite())) atomicOr(t.invalid,4u);
        t.motion[i]=p.w>0 ? target(t,b,i,dt) : PxVec3(0);
    }
    if(count)
    {
        compileContacts(t,b,iter,count,tid,stride);
        avbdGridSync();
        if(t.activeCounts[t.nbColors] || t.activeCounts[t.nbColors+1])
            solveContacts(t,b,tid,stride,2u);
    }
    else
        avbdGridSync();
}

// Evaluate material strain with the active vertex half-space eliminated.
// Record both normal-constrained and sticking-tangent corner masks.
__device__ inline PxVec3 constrainedMotion(const AvbdVolumeTable& t,PxU32 v,PxReal w,
    PxU32 j,PxU32& constrained,PxU32& stickMask,PxVec3& normal)
{
    PxVec3 m=t.motion[v];
    const PxU32 i=t.support[v];
    if(i!=PX_MAX_U32 && w>0)
    {
        const auto& row=t.contacts[i];
        if(row.isDynamic) return m;
        const PxVec3 free=(m-row.rigidDisp)-row.reaction*w;
        bool stick=false;
        const PxVec3 resp=supportResponse(row,free,&stick);
        if(row.normal.dot(free)+row.gap<0 && (!constrained || normal==row.normal))
        {
            constrained|=1u<<j;
            if(stick)stickMask|=1u<<j;
            normal=row.normal;
        }
        m=free+row.rigidDisp+resp;
    }
    return m;
}

// Eliminate active coplanar embedded contact rows in W-orthogonal basis.
// Kept out-of-line so vertex-only and free sweeps avoid local stack arrays.
__device__ __noinline__ void eliminateEmbeddedMetrics(
    const AvbdVolumeTable& t, const PxgSoftBody& b, const Dy::AvbdNodalVolumeElement& e,
    PxU32 k, const PxReal* weight, PxU32 constrained, PxU32 stickMask,
    Dy::AvbdSym3T<PxReal>& At, Dy::AvbdSym3T<PxReal>& An, PxVec3& normal, bool& splitNormal)
{
    const PxReal wTotal=weight[0]+weight[1]+weight[2]+weight[3];
    PxReal ebN[3][4], ebT[3][4];
    PxU32 cntN=0, cntT=0;
    PxU32 ci=t.heads[k];
    for(PxU32 cj=0;ci!=PX_MAX_U32 && cj<AvbdVolumeTable::MaxContactsPerTet;++cj)
    {
        const auto& row=t.contacts[ci];
        ci=row.next;
        if(row.isDynamic) continue;
        PxVec3 disp=-row.rigidDisp;
        PxReal mob=0;
        for(PxU32 a=0;a<4;++a)
        {
            const PxReal bw=row.weights[a];
            mob+=b.mSimPosition_InvMass[e.nodes[a]].w*bw*bw;
            disp+=t.motion[e.nodes[a]]*bw;
        }
        if(mob<=0)continue;
        const PxVec3 free=disp-row.reaction*mob;
        bool stick=false;
        supportResponse(row,free,&stick);
        if(row.normal.dot(free)+row.gap<0 && ((!constrained && cntN==0) || normal==row.normal))
        {
            normal=row.normal;
            if(cntN<3u)
            {
                PxReal u[4];
                for(PxU32 a=0;a<4;++a) u[a]=(constrained & (1u<<a)) ? 0.f : row.weights[a];
                for(PxU32 p=0;p<cntN;++p)
                {
                    PxReal dot=0;
                    for(PxU32 a=0;a<4;++a) dot+=weight[a]*ebN[p][a]*u[a];
                    for(PxU32 a=0;a<4;++a) u[a]-=dot*ebN[p][a];
                }
                PxReal norm2=0;
                for(PxU32 a=0;a<4;++a) norm2+=weight[a]*u[a]*u[a];
                if(norm2>1.e-10f*wTotal)
                {
                    const PxReal invN=1.f/PxSqrt(norm2);
                    PxVec3 q(0);
                    for(PxU32 a=0;a<4;++a)
                    {
                        ebN[cntN][a]=u[a]*invN;
                        q+=e.shape[a]*(weight[a]*ebN[cntN][a]);
                    }
                    An.addOuter(q, -1.f);
                    ++cntN;
                    splitNormal=true;
                }
            }
            if(stick && cntT<3u)
            {
                PxReal u[4];
                for(PxU32 a=0;a<4;++a) u[a]=(stickMask & (1u<<a)) ? 0.f : row.weights[a];
                for(PxU32 p=0;p<cntT;++p)
                {
                    PxReal dot=0;
                    for(PxU32 a=0;a<4;++a) dot+=weight[a]*ebT[p][a]*u[a];
                    for(PxU32 a=0;a<4;++a) u[a]-=dot*ebT[p][a];
                }
                PxReal norm2=0;
                for(PxU32 a=0;a<4;++a) norm2+=weight[a]*u[a]*u[a];
                if(norm2>1.e-10f*wTotal)
                {
                    const PxReal invN=1.f/PxSqrt(norm2);
                    PxVec3 q(0);
                    for(PxU32 a=0;a<4;++a)
                    {
                        ebT[cntT][a]=u[a]*invN;
                        q+=e.shape[a]*(weight[a]*ebT[cntT][a]);
                    }
                    At.addOuter(q, -1.f);
                    ++cntT;
                }
            }
        }
    }
}

// Zero-contact material sweep kept out-of-line so its register footprint stays minimal.
__device__ __noinline__ void updateMaterialFree(const AvbdVolumeTable& t, const PxgSoftBody& b,
    PxReal dt, PxU32 tid, PxU32 stride, PxU32 sweep)
{
    const PxReal dt2=dt*dt;
    for(PxU32 col=0;col<t.nbColors;++col)
    {
        const PxU32 beginIdx=t.colors[col], endIdx=t.colors[col+1];
        for(PxU32 k=beginIdx+tid;k<endIdx;k+=stride)
        {
            const Dy::AvbdNodalVolumeElement& e=t.elements[k];
            const PxU32 base=e.nodes[0];
            const float4 origin=b.mSimPosition_InvMass[base];
            const PxVec3 baseMotion=t.motion[base];
            PxVec3 x[4], xStart[4];
            PxReal weight[4];
            x[0]=PxVec3(0); xStart[0]=PxVec3(0);
            const PxReal vScale=dt2*e.volume;
            weight[0]=origin.w*vScale;
            for(PxU32 j=1;j<4;++j)
            {
                const PxU32 v=e.nodes[j];
                const float4 p=b.mSimPosition_InvMass[v];
                const PxVec3 relStart=vector3(p)-vector3(origin);
                xStart[j]=relStart;
                x[j]=relStart+(t.motion[v]-baseMotion);
                weight[j]=p.w*vScale;
            }
            const PxMat33 previous=sweep?t.stress[k]:PxMat33(PxZero);
            PxMat33 change;
            Dy::AvbdSym3T<PxReal> At, An;
            for(PxU32 j=0;j<4;++j) At.addOuter(e.shape[j], weight[j]);
            const PxReal visc=(t.elasticityDamping>0.f)?(t.elasticityDamping/dt):0.f;
            if(!Dy::avbdVolumeStressStepMetrics<PxReal>(e,x,t.mu,t.lambda,previous,change,At,false,An,PxVec3(0),true,visc>0.f?xStart:NULL,visc))
            {
                t.stress[k]=PxMat33(PxZero);
                atomicOr(t.invalid,2u);
                continue;
            }
            for(PxU32 j=0;j<4;++j)
                t.motion[e.nodes[j]]-=change*e.shape[j]*weight[j];
            t.stress[k]=previous+change;
        }
        avbdGridSync();
    }
}

// Contact-present material sweep with exact vertex normal/stick elimination and
// rank-k W-orthogonal barycentric elimination for embedded tet contacts.
__device__ __noinline__ void updateMaterialContacts(const AvbdVolumeTable& t, const PxgSoftBody& b,
    PxReal dt, PxU32 tid, PxU32 stride, PxU32 sweep)
{
    const PxReal dt2=dt*dt;
    const bool anyEmbedded=(t.activeCounts[t.nbColors]!=0);
    for(PxU32 col=0;col<t.nbColors;++col)
    {
        const PxU32 beginIdx=t.colors[col], endIdx=t.colors[col+1];
        for(PxU32 k=beginIdx+tid;k<endIdx;k+=stride)
        {
            const Dy::AvbdNodalVolumeElement& e=t.elements[k];
            const bool hasTetContacts=anyEmbedded && (t.heads[k]!=PX_MAX_U32);
            if(hasTetContacts)
                projectTetContacts(t,b,k,2u);
            const PxU32 base=e.nodes[0];
            PxU32 constrained=0, stickMask=0;
            PxVec3 normal(0);
            const float4 origin=b.mSimPosition_InvMass[base];
            const PxVec3 baseMotion=constrainedMotion(t,base,origin.w,0,constrained,stickMask,normal);
            PxVec3 x[4], xStart[4];
            PxReal weight[4];
            x[0]=PxVec3(0); xStart[0]=PxVec3(0);
            const PxReal vScale=dt2*e.volume;
            weight[0]=origin.w*vScale;
            for(PxU32 j=1;j<4;++j)
            {
                const PxU32 v=e.nodes[j];
                const float4 p=b.mSimPosition_InvMass[v];
                const PxVec3 relStart=vector3(p)-vector3(origin);
                xStart[j]=relStart;
                x[j]=relStart+(constrainedMotion(t,v,p.w,j,constrained,stickMask,normal)-baseMotion);
                weight[j]=p.w*vScale;
            }
            Dy::AvbdSym3T<PxReal> At, An;
            for(PxU32 j=0;j<4;++j)
            {
                if(!(stickMask & (1u<<j))) At.addOuter(e.shape[j], weight[j]);
                if(!(constrained & (1u<<j))) An.addOuter(e.shape[j], weight[j]);
            }
            bool splitNormal=(constrained & ~stickMask)!=0;
            if(hasTetContacts)
                eliminateEmbeddedMetrics(t,b,e,k,weight,constrained,stickMask,At,An,normal,splitNormal);
            const PxMat33 previous=sweep?t.stress[k]:PxMat33(PxZero);
            PxMat33 change;
            const PxReal visc=(t.elasticityDamping>0.f)?(t.elasticityDamping/dt):0.f;
            if(!Dy::avbdVolumeStressStepMetrics<PxReal>(e,x,t.mu,t.lambda,previous,change,At,splitNormal,An,normal,true,visc>0.f?xStart:NULL,visc))
            {
                t.stress[k]=PxMat33(PxZero);
                atomicOr(t.invalid,2u);
                continue;
            }
            // Four writes are safe because rows of one color have disjoint supports.
            for(PxU32 j=0;j<4;++j)
                t.motion[e.nodes[j]]-=change*e.shape[j]*weight[j];
            t.stress[k]=previous+change;
            if(hasTetContacts)
                projectTetContacts(t,b,k,2u);
        }
        avbdGridSync();
    }
}

__device__ inline void primal(const AvbdVolumeTable& t, const PxgSoftBody& b,
    IterativeSolveDataAvbd& iter, PxReal dt, PxU32 tid, PxU32 stride, PxU32 sweep)
{
    if(*t.rigidContacts)
    {
        const bool hasDyn=(t.dynamicCount!=NULL) && (*t.dynamicCount!=0u);
        updateMaterialContacts(t,b,dt,tid,stride,sweep);
        if(hasDyn)
        {
            const PxU32 pairs=(sweep==3u) ? 8u : 4u;
            for(PxU32 p=0u;p<pairs;++p)
            {
                solveContacts(t,b,tid,stride,2u);
                softRigid::zeroAccum(t.rigidAccum,t.numRigidBodies,tid,stride,false);
                avbdGridSync();
                softRigid::accumulateVolumeDynamicRigids(t,b,iter,dt,tid,stride);
                avbdGridSync();
                softRigid::solveCoupledRigids(iter,t.rigidAccum,t.numRigidBodies,tid,stride);
                avbdGridSync();
                softRigid::refreshVolumeDynamicRows(t,iter,tid,stride);
                avbdGridSync();
            }
            solveContacts(t,b,tid,stride,2u);
        }
        else
            solveContacts(t,b,tid,stride,sweep==3u ? 16u : 2u);
    }
    else
        updateMaterialFree(t,b,dt,tid,stride,sweep);
}

__device__ __noinline__ void publish(const AvbdVolumeTable& t, PxgSoftBody& b, PxReal dt, PxU32 tid, PxU32 stride)
{
    for(PxU32 k=tid;k<t.rows;k+=stride)
    {
        const Dy::AvbdNodalVolumeElement& e=t.elements[k];
        PxVec3 start[4],end[4];
        for(PxU32 j=0;j<4;++j)
        {
            const PxU32 v=e.nodes[j];
            start[j]=vector3(b.mSimPosition_InvMass[v]);
            end[j]=start[j]+t.motion[v];
        }
        if(!Dy::avbdNodalVolumePath<PxReal>(e,start,end)) atomicOr(t.invalid,8u);
    }
    avbdGridSync();
    if(*t.invalid)
    {
        if(!tid) { *t.failure=*t.invalid; __threadfence_system(); }
        return;
    }
    for(PxU32 i=tid;i<t.count;i+=stride)
    {
        const float4 prev=b.mSimPosition_InvMass[i];
        const PxVec3 x=vector3(prev)+t.motion[i], v=t.motion[i]/dt;
        b.mSimPosition_InvMass[i]=make_float4(x.x,x.y,x.z,prev.w);
        b.mSimVelocity_InvMass[i]=make_float4(v.x,v.y,v.z,prev.w);
    }
    avbdGridSync();
    for(PxU32 i=tid;i<b.mNumVerts;i+=stride)
    {
        const uint4 tet=b.mSimTetIndices[b.mVertsRemapInGridModel[i]];
        const float4 w=b.mVertsBarycentricInGridModel[i];
        const float4* p=b.mSimPosition_InvMass;
        b.mPosition_InvMass[i]=p[tet.x]*w.x+p[tet.y]*w.y+p[tet.z]*w.z+p[tet.w]*w.w;
    }
}
}
}

#endif // PXG_AVBD_VOLUME_ROWS_CUH
