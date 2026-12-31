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

#ifndef DY_AVBD_SURFACE_BASIS_CUH
#define DY_AVBD_SURFACE_BASIS_CUH

// CPU tasks own whole cooked support stencils. CUDA reduces one per warp.
AVBD_SHEET_FN void restrictSurfaceBasis(const SurfaceTable& t, const SurfaceView& fc,
    float dt, const SurfaceLevel& level, PxU32 i, PxU32 lane, PxU32 width)
{
        PxVec3 g(0), moment(0), centroid(0);
        const PxU32 begin=level.offsets[i],end=level.offsets[i+1];
        const PxVec3 pivot=begin<end?xyz(fc.mPosition_InvMass[level.terms[begin].vertex]):PxVec3(0);
        float mass=0, second=0, extraStiff=0;
        for(PxU32 j=level.offsets[i]+lane;j<level.offsets[i+1];j+=width)
        {
            const auto term=level.terms[j];
            const auto inv=t.state[term.vertex].invMass;
            if(inv>0)
            {
                const PxVec3 arm=xyz(fc.mPosition_InvMass[term.vertex])-pivot;
                const float m=term.weight/inv;
                const PxVec3 force=t.residual[term.vertex]*term.weight;
                centroid+=arm*m;
                second+=arm.magnitudeSquared()*m;
                moment+=arm.cross(force);
                g+=force;
                mass+=term.weight/inv;
                extraStiff+=t.snapshot[term.vertex].x*term.weight;
            }
        }
#if defined(__CUDACC__)
        for(PxU32 offset=16;offset;offset/=2)
        {
            g.x+=__shfl_down_sync(0xffffffffu,g.x,offset);
            g.y+=__shfl_down_sync(0xffffffffu,g.y,offset);
            g.z+=__shfl_down_sync(0xffffffffu,g.z,offset);
            for(PxU32 c=0;c<3;++c)
            {
                centroid[c]+=__shfl_down_sync(0xffffffffu,centroid[c],offset);
                moment[c]+=__shfl_down_sync(0xffffffffu,moment[c],offset);
            }
            second+=__shfl_down_sync(0xffffffffu,second,offset);
            mass+=__shfl_down_sync(0xffffffffu,mass,offset);
            extraStiff+=__shfl_down_sync(0xffffffffu,extraStiff,offset);
        }
#endif
        if(!lane)
        {
            const float dampFactor=1.f+PxMax(0.f,t.elasticDamp/dt);
            const float diagonal=level.stiffness[i]*dampFactor+extraStiff+mass/(dt*dt);
            level.delta[i]=diagonal>0?-g/diagonal:PxVec3(0);
            const PxVec3 center=mass>0?centroid/mass:PxVec3(0);
            const float radius2=mass>0?second/mass-center.magnitudeSquared():0;
            level.centers[i]=pivot+center;
            level.rotations[i]=radius2>0&&diagonal>0?-(moment-center.cross(g))/(diagonal*radius2):PxVec3(0);
        }
}

AVBD_SHEET_FN PxVec3 prolongSurfaceBasisPos(const SurfaceTable& t, const SurfaceView& fc,
    const SurfaceLevel& level, PxU32 v)
{
        const auto x=fc.mPosition_InvMass[v];
        if(x.w==0)return xyz(x);
        const auto b=level.interpolation[v];
        PxVec3 delta(0);
        for(PxU32 k=0;k<4;++k)
        {
            const PxU32 i=b.id[k];
            delta+=(level.delta[i]+level.rotations[i].cross(xyz(x)-level.centers[i]))*b.w[k];
        }
        const auto normal=t.supportNormals[v];
        delta-=normal*normal.dot(delta);
        return projectSurfaceOgc(t,fc,v,admissibleRigid(t,fc,v,xyz(x)+delta),xyz(x));
}

#if defined(__CUDACC__)
// Restrict the gradient of the same incremental potential, then prolongate a
// smooth displacement. No new spring, multiplier or velocity publication.
template<bool BlockLocal = false>
AVBD_SHEET_FN void surfaceBasisPrimal(const SurfaceTable& t,SurfaceView& fc,float dt,
    PxU32 tid,PxU32 stride,const SurfaceLevel& level,const AvbdGpuLivePose* livePoses=NULL)
{
    for(PxU32 v=tid;v<t.count;v+=stride)solveSurfaceNode<true>(t,fc,v,dt,false,livePoses);
    surfaceBarrier<BlockLocal>();
    const PxU32 lane=threadIdx.x%32;
    for(PxU32 i=tid/32;i<level.count;i+=stride/32)
    {
        restrictSurfaceBasis(t,fc,dt,level,i,lane,32);

    }
    surfaceBarrier<BlockLocal>();
    for(PxU32 v=tid;v<t.count;v+=stride)
    {
        t.residual[v]=prolongSurfaceBasisPos(t,fc,level,v);
    }
    surfaceBarrier<BlockLocal>();
    for(PxU32 v=tid;v<t.count;v+=stride)
    {
        const auto x=fc.mPosition_InvMass[v];
        if(x.w!=0) fc.mPosition_InvMass[v]=pack(t.residual[v],x.w);
    }
    surfaceBarrier<BlockLocal>();
}
#endif

#endif // DY_AVBD_SURFACE_BASIS_CUH
