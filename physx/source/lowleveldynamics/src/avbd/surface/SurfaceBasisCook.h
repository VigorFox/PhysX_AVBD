#pragma once
#include "SurfaceCook.h"

namespace physx {
// A partition of unity on the rest sheet. The cooked mesh can reorder its
// vertices. Only rest positions and element gradients determine the chart.
struct SurfaceBasisCook
{
    PxArray<SurfaceBasisNode> interpolation;
    PxArray<SurfaceBasisTerm> terms;
    PxArray<PxU32> offsets;
    PxArray<float> stiffness;
    PxArray<float> diagonal;

    bool build(const PxTriangleMesh& mesh,const SurfaceCook& cook,PxU32 span)
    {
        auto points=mesh.getVertices();
        const auto n=mesh.getNbVertices();
        PxVec3 lo=points[0],hi=lo;
        for(PxU32 i=1;i<n;++i){lo=lo.minimum(points[i]);hi=hi.maximum(points[i]);}
        PxU32 axes[]={0,1,2};
        const auto extent=hi-lo;
        std::sort(axes,axes+3,[&](PxU32 a,PxU32 b){return extent[a]>extent[b];});
        const auto a=axes[0],b=axes[1];
        if(!(extent[b]>0) || extent[axes[2]]>1.e-5f*extent[a])return false;
        const float spacing=PxSqrt(extent[a]*extent[b]/n)*span;
        const auto nx=PxMax(1u,PxU32(PxCeil(extent[a]/spacing)));
        const auto ny=PxMax(1u,PxU32(PxCeil(extent[b]/spacing)));
        const PxU32 count=(nx+1)*(ny+1);
        offsets.resize(count+1,0);stiffness.resize(count,0);diagonal.resize(count,0);interpolation.resize(n);
        for(PxU32 v=0;v<n;++v)
        {
            const auto uv=points[v]-lo;
            const float x=PxClamp(uv[a]*nx/extent[a],0.f,float(nx));
            const float y=PxClamp(uv[b]*ny/extent[b],0.f,float(ny));
            const auto i=PxMin(nx-1,PxU32(x)), j=PxMin(ny-1,PxU32(y));
            const float u=x-i,s=y-j;
            const auto id=j*(nx+1)+i;
            interpolation[v]={{id,id+1,id+nx+1,id+nx+2},{(1-u)*(1-s),u*(1-s),(1-u)*s,u*s}};
            for(PxU32 k=0;k<4;++k)if(interpolation[v].w[k]>0)++offsets[interpolation[v].id[k]+1];
        }
        for(PxU32 i=1;i<=count;++i)
        {
            if(offsets[i]>4*(span+2)*(span+2))return false;
            offsets[i]+=offsets[i-1];
        }
        terms.resize(offsets.back());auto cursor=offsets;
        for(PxU32 v=0;v<n;++v)for(PxU32 k=0;k<4;++k)
        {
            const auto& p=interpolation[v];
            if(p.w[k]>0)terms[cursor[p.id[k]]++]={v,p.w[k]};
        }
        for(const auto& e:cook.elements)
        {
            if(e.rest.kind!=Dy::AvbdNodalShellRest::Membrane)continue;
            PxU32 ids[12],size=0;
            PxVec3 gradients[12];
            for(PxU32 v=0;v<3;++v)
            {
                const auto& p=interpolation[e.node[v]];
                for(PxU32 k=0;k<4;++k)if(p.w[k]>0)
                {
                    PxU32 s=0;while(s<size && ids[s]!=p.id[k])++s;
                    if(s==size){ids[size]=p.id[k];gradients[size++]=PxVec3(0);}
                    gradients[s]+=e.rest.shape[v]*p.w[k];
                }
            }
            const float coeff=e.rest.area*(2*e.mu+e.lambda);
            for(PxU32 i=0;i<size;++i)
            {
                diagonal[ids[i]]+=coeff*gradients[i].magnitudeSquared();
                for(PxU32 j=0;j<size;++j)
                    stiffness[ids[i]]+=coeff*PxAbs(gradients[i].dot(gradients[j]));
            }
        }
        return true;
    }
};
}
