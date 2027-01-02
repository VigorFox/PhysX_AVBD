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

template<bool useHat = false>
AVBD_SHEET_FN PxVec3 admissibleRigid(const SurfaceTable& t,const SurfaceView& fc,PxU32 id,PxVec3 p)
{
    for(PxU32 ref=t.heads[id];ref!=PX_MAX_U32;)
    {
        const auto& row=t.rows[ref/3];
        if(!row.isDynamic)
        {
            if(row.arity==1 || row.isHalfSpace)
            {
                const float gap=row.normal.dot(p-row.endPoint)-row.restOffset;
                if(gap<0) p-=row.normal*gap;
            }
            else if(row.arity==3)
            {
                // Overhanging triangle on a sharp rigid corner/edge: project only
                // the barycentric contact point with minimum-norm weights.
                const PxU32 slot=ref%3;
                const float wk=row.weights[slot];
                if(wk>0.f)
                {
                    PxVec3 cp(0.f);
                    float w2=0.f;
                    for(PxU32 j=0;j<3;++j)
                    {
                        const float wj=row.weights[j];
                        w2+=wj*wj;
                        const PxVec3 xj=(j==slot) ? p
                            : (useHat ? t.state[row.vertices[j]].hat : xyz(fc.mPosition_InvMass[row.vertices[j]]));
                        cp+=xj*wj;
                    }
                    const float gap=row.normal.dot(cp-row.endPoint)-row.restOffset;
                    if(gap<0.f && w2>0.f)
                        p-=row.normal*(gap*(wk/w2));
                }
            }
        }
        ref=row.next[ref%3];
    }
    return p;
}

// Restrict the nodal membrane gradient onto the coarsest cooked basis so
// internal flat-patch ripples cancel by Newton's third law, and condition by
// basis stiffness plus lumped inertia so curved-support Laplace pressure
// yields an implicit normal load without explicit CFL spikes.
AVBD_SHEET_FN void restrictSurfaceElastic(const SurfaceTable& t,float dt,PxU32 i)
{
    const PxU32 topLvl = (t.numLevels > 0u) ? (t.numLevels - 1u) : 0u;
    const auto& level=t.levels[topLvl];
    PxVec3 g(0);
    float mass=0;
    for(PxU32 j=level.offsets[i];j<level.offsets[i+1];++j)
    {
        const auto term=level.terms[j];
        const float inv=t.state[term.vertex].invMass;
        if(inv>0)
        {
            g+=t.residual[term.vertex]*term.weight;
            mass+=term.weight/inv;
        }
    }
    const float diagonal=level.diagonal[i]+mass/(dt*dt);
    level.delta[i]=diagonal>0 ? g/diagonal : PxVec3(0);
}

AVBD_SHEET_FN void seedSurfaceRowSlip(const SurfaceTable& t,SurfaceRigidRow& row)
{
    if(!row.arity || row.slot!=t.slot)return;
    float w=row.rigidMobility;
    PxVec3 trial=-row.rigidTravel,elastic(0);
    const PxU32 topLvl = (t.numLevels > 0u) ? (t.numLevels - 1u) : 0u;
    const auto& level=t.levels[topLvl];
    for(PxU32 k=0;k<row.arity;++k)
    {
        const PxU32 v=row.vertices[k];
        const auto& state=t.state[v];
        const float wk=row.weights[k];
        w+=wk*wk*state.invMass;
        trial+=(state.hat-state.start)*wk;
        const auto b=level.interpolation[v];
        PxVec3 el(0);
        for(PxU32 c=0;c<4;++c)
            el+=level.delta[b.id[c]]*b.w[c];
        elastic+=el*wk;
    }
    if(!(w>0))return;
    const float motion=trial.dot(row.normal),gap=row.gap+motion;
    const float load=elastic.dot(row.normal)-gap;
    if(load>0)
    {
        const PxVec3 slip=trial-row.normal*motion;
        const float len=slip.magnitude();
        if(len>0)
        {
            row.seedImpulseDt=-slip*(PxMin(1.f,row.friction*load/len)/w);
            row.seedInverseMobility=1.f/w;
        }
    }
}

// Seed only the tangential correction. A uniform slip should not be
// multiplied by the number of incident triangle witnesses. Lump the row
// sum of J^T W^-1 J here, using sum_k w_k = 1. Keep the true squared
// weights in the contact equation and its dual.
AVBD_SHEET_FN PxVec3 surfaceSlipSeed(const SurfaceTable& t,PxU32 i)
{
    const auto state=t.state[i];
    PxVec3 slide(0.f);
    float leverage=0;
    for(PxU32 ref=t.heads[i];ref!=PX_MAX_U32;)
    {
        const auto& row=t.rows[ref/3];
        const float weight=row.weights[ref%3];
        slide+=row.seedImpulseDt*(state.invMass*weight);
        leverage+=weight*state.invMass*row.seedInverseMobility;
        ref=row.next[ref%3];
    }
    return slide/PxMax(1.f,leverage);
}

// Restrict to the finest cooked material basis with lumped nodal mass.
// Neighboring witnesses can start sticking at different instants, but
// they seed one displacement field before constructing the swept domain.
// The row seed stage has consumed residual, and the first primal restriction
// overwrites delta. Neither the inertial target nor the accepted mesh changes.
AVBD_SHEET_FN void restrictSurfaceSlip(const SurfaceTable& t,PxU32 i)
{
    const auto& level=t.levels[0];
    PxVec3 sum(0);
    float mass=0;
    for(PxU32 j=level.offsets[i];j<level.offsets[i+1];++j)
    {
        const auto term=level.terms[j];
        const float inv=t.state[term.vertex].invMass;
        if(inv>0)
        {
            const float m=term.weight/inv;
            sum+=t.residual[term.vertex]*m;
            mass+=m;
        }
    }
    level.delta[i]=mass>0 ? sum/mass : PxVec3(0);
}

AVBD_SHEET_FN PxVec3 predictOnSupport(const SurfaceTable& t,const SurfaceView& fc,PxU32 i)
{
    if(!*t.nrRows)return t.state[i].hat;
    const auto& level=t.levels[0];
    const auto b=level.interpolation[i];
    PxVec3 slip(0);
    for(PxU32 k=0;k<4;++k)
        slip+=level.delta[b.id[k]]*b.w[k];
    PxVec3 seed=admissibleRigid<true>(t,fc,i,t.state[i].hat+slip);
    const float invM=t.state[i].invMass;
    if(invM>0.f)
    {
        // Expand OGC swept capsule to cover predicted dynamic-rigid impact travel.
        for(PxU32 ref=t.heads[i];ref!=PX_MAX_U32;)
        {
            const auto& row=t.rows[ref/3];
            if(row.isDynamic)
            {
                const float pen=row.gap+row.normal.dot((seed-t.state[i].start)-row.rigidTravel);
                if(pen<0.f)
                {
                    const float share=invM/(invM+row.rigidMobility);
                    seed-=row.normal*(pen*share);
                }
            }
            ref=row.next[ref%3];
        }
#if defined(__CUDACC__)
        if(t.coupleHeads && t.couplingRows)
        {
            for(PxU32 ref=t.coupleHeads[i];ref!=PX_MAX_U32;)
            {
                const AvbdGpuCouplingRow& row=t.couplingRows[ref>>2];
                if((row.flags & (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT)) ==
                    (eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT))
                {
                    const float pen=row.gap+row.normal.dot(seed-t.state[i].start);
                    if(pen<0.f)
                    {
                        const float share=invM/(invM+row.rigidMobility);
                        seed-=row.normal*(pen*share);
                    }
                }
                ref=row.next[ref&3u];
            }
        }
#endif
    }
    return seed;
}
