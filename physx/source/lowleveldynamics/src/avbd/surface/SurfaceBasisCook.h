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

#ifndef DY_AVBD_SURFACE_BASIS_COOK_H
#define DY_AVBD_SURFACE_BASIS_COOK_H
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

    bool buildGraphBasis(const SurfaceCook& cook, PxU32 n, PxU32 span)
    {
        if (!n)
            return false;
        const PxU32 hopRadius = PxMax(1u, span);
        const PxU32 maxHops = 2u * hopRadius;

        // Build undirected vertex adjacency from membrane triangle edges.
        PxArray<PxU32> adjOffsets(n + 1u, 0u);
        for (const auto& e : cook.elements)
        {
            if (!e.isMembrane())
                continue;
            for (PxU32 k = 0u; k < 3u; ++k)
                adjOffsets[e.node[k] + 1u] += 2u;
        }
        for (PxU32 v = 0u; v < n; ++v)
            adjOffsets[v + 1u] += adjOffsets[v];
        PxArray<PxU32> adjNeighbors(adjOffsets.back());
        PxArray<PxU32> adjCursor = adjOffsets;
        for (const auto& e : cook.elements)
        {
            if (!e.isMembrane())
                continue;
            for (PxU32 k = 0u; k < 3u; ++k)
            {
                const PxU32 a = e.node[k];
                const PxU32 b = e.node[(k + 1u) % 3u];
                adjNeighbors[adjCursor[a]++] = b;
                adjNeighbors[adjCursor[b]++] = a;
            }
        }

        // Greedy geodesic seed selection with hop radius = span.
        PxArray<PxU8> covered(n, 0u);
        PxArray<PxU32> seeds;
        PxArray<PxU32> queue;
        queue.reserve(n);
        PxArray<PxU32> qDist;
        qDist.reserve(n);
        PxArray<PxU32> visitStamp(n, 0u);
        PxU32 stamp = 0u;

        for (PxU32 v = 0u; v < n; ++v)
        {
            if (covered[v])
                continue;
            seeds.pushBack(v);
            ++stamp;
            queue.clear();
            qDist.clear();
            visitStamp[v] = stamp;
            covered[v] = 1u;
            queue.pushBack(v);
            qDist.pushBack(0u);
            for (PxU32 head = 0u; head < queue.size(); ++head)
            {
                const PxU32 u = queue[head];
                const PxU32 d = qDist[head];
                if (d >= hopRadius)
                    continue;
                for (PxU32 j = adjOffsets[u]; j < adjOffsets[u + 1u]; ++j)
                {
                    const PxU32 nb = adjNeighbors[j];
                    if (visitStamp[nb] != stamp)
                    {
                        visitStamp[nb] = stamp;
                        covered[nb] = 1u;
                        queue.pushBack(nb);
                        qDist.pushBack(d + 1u);
                    }
                }
            }
        }

        const PxU32 count = seeds.size();
        if (!count)
            return false;

        // Find up to 4 nearest geodesic seeds per vertex within 2 * span hops.
        PxArray<PxU32> topSeed(4u * n, PX_MAX_U32);
        PxArray<PxU32> topDist(4u * n, PX_MAX_U32);
        for (PxU32 s = 0u; s < count; ++s)
        {
            const PxU32 root = seeds[s];
            ++stamp;
            queue.clear();
            qDist.clear();
            visitStamp[root] = stamp;
            queue.pushBack(root);
            qDist.pushBack(0u);
            for (PxU32 head = 0u; head < queue.size(); ++head)
            {
                const PxU32 u = queue[head];
                const PxU32 d = qDist[head];
                PxU32* sRow = &topSeed[4u * u];
                PxU32* dRow = &topDist[4u * u];
                if (d < dRow[3])
                {
                    PxU32 pos = 3u;
                    while (pos > 0u && d < dRow[pos - 1u])
                    {
                        dRow[pos] = dRow[pos - 1u];
                        sRow[pos] = sRow[pos - 1u];
                        --pos;
                    }
                    dRow[pos] = d;
                    sRow[pos] = s;
                }
                if (d >= maxHops)
                    continue;
                for (PxU32 j = adjOffsets[u]; j < adjOffsets[u + 1u]; ++j)
                {
                    const PxU32 nb = adjNeighbors[j];
                    if (visitStamp[nb] != stamp)
                    {
                        visitStamp[nb] = stamp;
                        queue.pushBack(nb);
                        qDist.pushBack(d + 1u);
                    }
                }
            }
        }

        offsets.resize(count + 1u, 0u);
        stiffness.resize(count, 0.f);
        diagonal.resize(count, 0.f);
        interpolation.resize(n);
        for (PxU32 v = 0u; v < n; ++v)
        {
            const PxU32* sRow = &topSeed[4u * v];
            const PxU32* dRow = &topDist[4u * v];
            if (sRow[0] == PX_MAX_U32)
                return false;
            float wSum = 0.f;
            SurfaceBasisNode node = {};
            for (PxU32 k = 0u; k < 4u; ++k)
            {
                if (sRow[k] != PX_MAX_U32)
                {
                    node.id[k] = sRow[k];
                    node.w[k] = float(maxHops + 1u - dRow[k]);
                    wSum += node.w[k];
                }
                else
                {
                    node.id[k] = sRow[0];
                    node.w[k] = 0.f;
                }
            }
            if (!(wSum > 0.f))
                return false;
            const float invSum = 1.f / wSum;
            for (PxU32 k = 0u; k < 4u; ++k)
            {
                node.w[k] *= invSum;
                if (node.w[k] > 0.f)
                    ++offsets[node.id[k] + 1u];
            }
            interpolation[v] = node;
        }
        for (PxU32 i = 1u; i <= count; ++i)
            offsets[i] += offsets[i - 1u];
        return true;
    }

    bool build(const PxTriangleMesh& mesh,const SurfaceCook& cook,PxU32 span)
    {
        auto points=mesh.getVertices();
        const auto n=mesh.getNbVertices();
        if(!n)return false;
        PxVec3 lo=points[0],hi=lo;
        for(PxU32 i=1;i<n;++i){lo=lo.minimum(points[i]);hi=hi.maximum(points[i]);}
        PxU32 axes[]={0,1,2};
        const auto extent=hi-lo;
        if(extent[axes[0]]<extent[axes[1]])PxSwap(axes[0],axes[1]);
        if(extent[axes[1]]<extent[axes[2]])PxSwap(axes[1],axes[2]);
        if(extent[axes[0]]<extent[axes[1]])PxSwap(axes[0],axes[1]);
        const auto a=axes[0],b=axes[1];
        if(!(extent[b]>0))return false;
        bool ok = false;
        if(extent[axes[2]]<=1.e-5f*extent[a])
        {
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
            ok = true;
            for(PxU32 i=1;i<=count;++i)
            {
                if(offsets[i]>4*(span+2)*(span+2)){ok=false;break;}
                offsets[i]+=offsets[i-1];
            }
            if(!ok)
            {
                offsets.clear();stiffness.clear();diagonal.clear();interpolation.clear();
            }
        }
        if(!ok)
        {
            if(!buildGraphBasis(cook,n,span))return false;
        }
        terms.resize(offsets.back());auto cursor=offsets;
        for(PxU32 v=0;v<n;++v)for(PxU32 k=0;k<4;++k)
        {
            const auto& p=interpolation[v];
            if(p.w[k]>0)terms[cursor[p.id[k]]++]={v,p.w[k]};
        }
        for(const auto& e:cook.elements)
        {
            if(!e.isMembrane())continue;
            PxU32 ids[12],size=0;
            PxVec3 gradients[12];
            for(PxU32 v=0;v<3;++v)
            {
                float sx, sy;
                e.memShape(v, sx, sy);
                const PxVec3 shV(sx, sy, 0.f);
                const auto& p=interpolation[e.node[v]];
                for(PxU32 k=0;k<4;++k)if(p.w[k]>0)
                {
                    PxU32 s=0;while(s<size && ids[s]!=p.id[k])++s;
                    if(s==size){ids[size]=p.id[k];gradients[size++]=PxVec3(0);}
                    gradients[s]+=shV*p.w[k];
                }
            }
            const float coeff=e.mem.area*(2*cook.mu+cook.lambda);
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

#endif // DY_AVBD_SURFACE_BASIS_COOK_H
