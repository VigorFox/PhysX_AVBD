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

#ifndef DY_AVBD_SURFACE_COOK_H
#define DY_AVBD_SURFACE_COOK_H
#include "SurfaceTable.h"
#include "geometry/PxTriangleMesh.h"
#include "foundation/PxArray.h"
#include "foundation/PxSort.h"
namespace physx {
struct SurfaceCook
{
    PxArray<SurfaceElement> elements;
    PxArray<PxU32> offsets, refs, order, colorEnds, colors;
    PxArray<float> vertStiff;
    float minEdge = PX_MAX_F32;
    struct Edge { PxU32 a,b,wing,face; };
    template<class Material>
    bool build(const PxTriangleMesh& mesh, const Material& mat)
    {
        const auto* p=mesh.getVertices();
        const bool small=mesh.getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
        const auto* indices=mesh.getTriangles();
        const PxU32 n=mesh.getNbVertices(), faces=mesh.getNbTriangles();
        PxArray<Edge> edges;
        if(!n || !faces || !(mat.youngs>0 && mat.thickness>0 && mat.poissons>=0 && mat.poissons<.5f)) return false;
        for(PxU32 i=0;i<faces;++i)
        {
            SurfaceElement e={};
            for(PxU32 j=0;j<3;++j)
                e.node[j]=small?static_cast<const PxU16*>(indices)[3*i+j]:static_cast<const PxU32*>(indices)[3*i+j];
            const PxVec3 a=p[e.node[1]]-p[e.node[0]], b=p[e.node[2]]-p[e.node[0]];
            const float len=a.magnitude(), twiceArea=a.cross(b).magnitude();
            if(!(len>0 && twiceArea>0)) return false;
            minEdge=PxMin(minEdge,PxMin(len,PxMin(b.magnitude(),(p[e.node[2]]-p[e.node[1]]).magnitude())));
            e.rest.area=twiceArea*.5f;
            e.rest.shape[1]=PxVec3(1/len,-a.dot(b)/(len*twiceArea),0);
            e.rest.shape[2]=PxVec3(0,len/twiceArea,0);
            e.rest.shape[0]=-e.rest.shape[1]-e.rest.shape[2];
            const float Et=mat.youngs*mat.thickness, nu=mat.poissons;
            // The official surface solver multiplies the 3D Lame parameters
            // by the rest volume. Our element already stores the rest area.
            e.mu=Et/(2*(1+nu)); e.lambda=Et*nu/((1+nu)*(1-2*nu));
            elements.pushBack(e);
            for(PxU32 c=0;c<3;++c)
            {
                const auto a0=e.node[c], b0=e.node[(c+1)%3];
                edges.pushBack({PxMin(a0,b0),PxMax(a0,b0),e.node[(c+2)%3],i});
            }
        }
        PxSort(edges.begin(),edges.size(),[](const Edge& x,const Edge& y)
            {return x.a==y.a?x.b<y.b:x.a<y.a;});
        for(PxU32 i=0;i<edges.size();)
        {
            PxU32 j=i+1;
            while(j<edges.size() && edges[i].a==edges[j].a && edges[i].b==edges[j].b) ++j;
            if(j-i>2) return false;
            if(j-i==2)
            {
                const auto a=edges[i], b=edges[i+1];
                SurfaceElement e={};
                e.rest.kind=Dy::AvbdNodalShellRest::Hinge;
                e.node[0]=a.wing; e.node[1]=b.wing; e.node[2]=a.a; e.node[3]=a.b;
                const PxVec3 edge=p[a.b]-p[a.a];
                const PxVec3 n0=edge.cross(p[a.wing]-p[a.a]).getNormalized();
                const PxVec3 n1=(p[b.wing]-p[a.a]).cross(edge).getNormalized();
                e.rest.length=edge.magnitude();
                e.rest.restCos=n0.dot(n1); e.rest.restSin=edge.getNormalized().dot(n0.cross(n1));
                const float dualLength=2*(elements[a.face].rest.area+elements[b.face].rest.area)/(3*e.rest.length);
                e.bend=mat.bendingStiffness*mat.thickness*mat.thickness*mat.thickness/dualLength;
                elements.pushBack(e);
            }
            i=j;
        }
        offsets.resize(n+1,0);
        for(const auto& e:elements)
            for(PxU32 k=0;k<e.rest.arity();++k) ++offsets[e.node[k]+1];
        for(PxU32 v=0;v<n;++v) offsets[v+1]+=offsets[v];
        refs.resize(offsets.back());
        auto cursor=offsets;
        for(PxU32 i=0;i<elements.size();++i)
            for(PxU32 k=0;k<elements[i].rest.arity();++k) refs[cursor[elements[i].node[k]]++]=4*i+k;
        colors.resize(n,PX_MAX_U32); PxArray<PxU32> used;
        for(PxU32 v=0;v<n;++v)
        {
            for(PxU32 j=offsets[v];j<offsets[v+1];++j)
            {
                const auto& e=elements[refs[j]/4];
                for(PxU32 k=0;k<e.rest.arity();++k)
                {
                    const auto c=colors[e.node[k]];
                    if(c!=PX_MAX_U32) used[c]=v;
                }
            }
            PxU32 c=0;
            while(c<used.size() && used[c]==v) ++c;
            if(c==used.size()) used.pushBack(PX_MAX_U32);
            colors[v]=c;
        }
        colorEnds.resize(used.size()+1,0);
        for(auto c:colors) ++colorEnds[c+1];
        for(PxU32 c=0;c<used.size();++c) colorEnds[c+1]+=colorEnds[c];
        order.resize(n);
        cursor=colorEnds;
        for(PxU32 v=0;v<n;++v) order[cursor[colors[v]]++]=v;
        vertStiff.resize(n, 0.f);
        for(PxU32 i=0;i<faces;++i)
        {
            const SurfaceElement& e=elements[i];
            const float mod=(2.f*e.mu+e.lambda)*e.rest.area;
            for(PxU32 k=0;k<3;++k)
            {
                const float s2=e.rest.shape[k].x*e.rest.shape[k].x+e.rest.shape[k].y*e.rest.shape[k].y;
                vertStiff[e.node[k]]+=mod*s2;
            }
        }
        return true;
    }
};
}

#endif // DY_AVBD_SURFACE_COOK_H
