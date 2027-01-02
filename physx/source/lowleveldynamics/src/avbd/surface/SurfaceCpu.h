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

#ifndef DY_AVBD_SURFACE_CPU_H
#define DY_AVBD_SURFACE_CPU_H
#include "SurfaceBasisCook.h"
#include "SurfacePrimal.cuh"
#include "SurfaceRowSeed.h"

namespace physx
{
namespace Dy
{
// Compact execution table for a flat shell with prescribed supports. The
// shared step owns the iteration counter, particle predictor and BDF commit.
struct AvbdSurfaceProgram : PxUserAllocated
{
    PX_NOCOPY(AvbdSurfaceProgram)
public:
    AvbdSurfaceProgram() {}
    struct Material
    {
        PxReal youngs, poissons, thickness, bendingStiffness;
    };
    struct BasisStorage
    {
        SurfaceBasisCook cook;
        PxArray<PxVec3> delta, centers, rotations;
    };
    enum Operation
    {
        Elastic, RigidRows, ElasticBasis, RowSlip, Slip, SlipBasis, Predict, Faces, Leaves, Merge, Query, Certify,
        Pack, Seed, Recenter, Reseed, Snapshot, Color, Residual, Restrict,
        Prolong, ProlongWrite, Dual, Accept
    };
    struct Range { Operation op; PxU32 size, offset; };
    PxU32 positionIterations = 4;
    SurfaceCook cook;
    BasisStorage storage[3];
    Material material;
    SurfaceTable table = {};
    SurfaceView view = {};
    AvbdSoftParticle* particles = NULL;
    PxArray<SurfaceIndices> triangles, ranges;
    PxArray<SurfaceState> states;
    PxArray<SurfacePosition> positions, planes;
    PxArray<SurfaceRigidRow> contacts;
    PxArray<PxU32> heads, selfHeads, planeRows, forceRefs;
    PxArray<PxVec3> seeds, snapshot, residual, supportNormals;
    PxArray<SurfaceBox> boxes, faceBoxes;
    PxArray<SurfaceFeature> features;
    PxArray<SurfacePair> pairs;
    PxArray<float> shifts;
    PxArray<Range> work;
    PxU32 diagnostics[8] = {};
    unsigned long long pairCount = 0;
    PxU32 featureCount = 0, prevFeatureCount = 0, planeCount = 0, rowCount = 0;
    PxU32 next = 0, level = 0;
    Range active = {};

    bool bake(const PxTriangleMesh& mesh, const Material& mat)
    {
        material = mat;
        if(!cook.build(mesh,mat))return false;
        SurfaceTable& t=table;
        t.count=mesh.getNbVertices();
        t.faces=mesh.getNbTriangles();
        if(t.count>PX_MAX_U32/192 || t.faces>PX_MAX_U32/8)return false;
        t.radius=mat.thickness;
        t.ogcSep=0.5f*mat.thickness;
        t.mu=cook.mu;
        t.lambda=cook.lambda;
        t.vertStiff=cook.vertStiff.begin();
        t.elements=cook.elements.begin();
        t.offsets=cook.offsets.begin();
        t.refs=cook.refs.begin();
        t.order=cook.order.begin();
        t.colorEnds=cook.colorEnds.begin();
        t.colors=cook.colorEnds.size()-1;
        t.nodeColor=cook.colors.begin();
        t.numLevels=3u;
        t.disableSelfCollision=0u;
        for(PxU32 k=0;k<3;++k)
        {
            BasisStorage& b=storage[k];
            if(!b.cook.build(mesh,cook,2u<<k))return false;
            SurfaceLevel& l=t.levels[k];
            l.count=b.cook.stiffness.size();
            l.interpolation=b.cook.interpolation.begin();
            l.terms=b.cook.terms.begin();
            l.offsets=b.cook.offsets.begin();
            l.stiffness=b.cook.stiffness.begin();
            l.diagonal=b.cook.diagonal.begin();
            if(!b.delta.resizeUninitialized(l.count) || !b.centers.resizeUninitialized(l.count) ||
               !b.rotations.resizeUninitialized(l.count))return false;
            l.delta=b.delta.begin(); l.centers=b.centers.begin(); l.rotations=b.rotations.begin();
        }
        if(!triangles.resizeUninitialized(t.faces) || !positions.resizeUninitialized(t.count))return false;
        for(PxU32 f=0;f<t.faces;++f)
        {
            const auto& e=t.elements[f];
            triangles[f]={e.node[0],e.node[1],e.node[2],0};
        }
        view={positions.begin(),triangles.begin()};
        t.leaves=1;
        while(t.leaves<(t.faces+7)/8)t.leaves*=2;
        t.featureCapacity=32*t.count;
        t.pairCapacity=6*t.featureCapacity;
        t.featureCount=&featureCount; t.planeCount=&planeCount;
        t.nrRows=&rowCount; t.pairCount=&pairCount; t.diagnostics=diagnostics;
        const bool ok = bind(states,t.state,t.count) && bind(heads,t.heads,t.count) &&
            bind(selfHeads,t.selfHeads,t.count) && bind(seeds,t.seeds,t.count) &&
            bind(snapshot,t.snapshot,t.count) && bind(residual,t.residual,t.count) &&
            bind(supportNormals,t.supportNormals,t.count) && bind(boxes,t.boxes,2*t.leaves) &&
            bind(faceBoxes,t.faceBoxes,t.faces) && bind(features,t.features,t.featureCapacity) &&
            bind(pairs,t.pairs,t.pairCapacity) && bind(shifts,t.planeShift,t.featureCapacity) &&
            bind(ranges,t.planeRanges,t.count) && bind(planes,t.planes,t.pairCapacity) &&
            bind(planeRows,t.planeRows,t.pairCapacity) && bind(forceRefs,t.forceRefs,t.pairCapacity);
        if(ok) PxMemZero(t.planeRanges,sizeof(SurfaceIndices)*t.count);
        return ok;
    }

    template<class T> static bool bind(PxArray<T>& buffer,T*& address,PxU32 size)
    {
        if(!buffer.resizeUninitialized(size))return false;
        address=buffer.begin();
        return true;
    }

    void begin(AvbdSoftParticle* points)
    {
        particles=points;
        contacts.clear();
        pairCount=0; prevFeatureCount=featureCount; featureCount=planeCount=0;
        PxMemZero(diagnostics,sizeof(diagnostics));
        for(PxU32 v=0;v<table.count;++v)
        {
            const auto& p=points[v];
            positions[v]=PxVec4(p.pStart,p.invMass);
            states[v]={p.pStart,p.pHat,p.pStart,p.invMass};
            heads[v]=selfHeads[v]=PX_MAX_U32;
        }
    }

    void bakeRanges(PxU32 iteration,PxU32 iterations)
    {
        next=0; work.clear();
        const SurfaceTable& t=table;
        const bool finalIter=(iteration+1u>=iterations);
        const PxU32 topLvl=(t.numLevels>0u)?(t.numLevels-1u):0u;
        const PxU32 numLevels=(topLvl>1u && t.levels[topLvl].count<16u)?topLvl:(topLvl+1u);
        level=finalIter?0u:(iteration%numLevels);
        if(!iteration)
        {
            rowCount=contacts.size();
            table.capacity=rowCount;
            table.rows=contacts.begin();
            work.pushBack({Elastic,t.count,0});
            work.pushBack({RigidRows,rowCount,0});
            if(rowCount)
            {
                work.pushBack({ElasticBasis,t.levels[topLvl].count,0});
                work.pushBack({RowSlip,rowCount,0});
                work.pushBack({Slip,t.count,0});
                work.pushBack({SlipBasis,t.levels[0].count,0});
            }
            work.pushBack({Predict,t.count,0});
            work.pushBack({Faces,t.faces,0});
            work.pushBack({Leaves,t.leaves,0});
            for(PxU32 base=t.leaves/2;base;base/=2)work.pushBack({Merge,base,base});
            work.pushBack({Query,t.faces,0});
            work.pushBack({Certify,0,0});
            work.pushBack({Pack,t.count,0});
            work.pushBack({Seed,t.count,0});
            for(PxU32 sweep=0;sweep<2;++sweep)
            {
                work.pushBack({Recenter,0,0});
                work.pushBack({Reseed,t.count,0});
            }
        }
        // Pre-smoothed fine-to-coarse V-cycle: colored GS precedes coarse basis
        // on non-final iterations (spans 2 -> 4 -> 8) so raw OGC-clipped seed
        // residuals do not alias into coarse hem kicks; final iteration runs
        // span-2 basis before colored GS polish prior to BDF velocity writeback.
        const bool revColors=(iteration&1u)!=0u;
        if(finalIter)
        {
            work.pushBack({Recenter,0,0});
            work.pushBack({Residual,t.count,0});
            work.pushBack({Restrict,t.levels[0].count,0});
            work.pushBack({Recenter,0,0});
            work.pushBack({Prolong,t.count,0});
            work.pushBack({ProlongWrite,t.count,0});
            work.pushBack({Recenter,0,0});
            work.pushBack({Snapshot,t.count,0});
            for(PxU32 ci=0;ci<t.colors;++ci)
            {
                const PxU32 c=revColors?(t.colors-1u-ci):ci;
                work.pushBack({Color,t.colorEnds[c+1]-t.colorEnds[c],t.colorEnds[c]});
            }
            work.pushBack({Dual,0,0});
            work.pushBack({Accept,t.count,0});
        }
        else
        {
            work.pushBack({Recenter,0,0});
            work.pushBack({Snapshot,t.count,0});
            for(PxU32 ci=0;ci<t.colors;++ci)
            {
                const PxU32 c=revColors?(t.colors-1u-ci):ci;
                work.pushBack({Color,t.colorEnds[c+1]-t.colorEnds[c],t.colorEnds[c]});
            }
            work.pushBack({Residual,t.count,0});
            work.pushBack({Restrict,t.levels[level].count,0});
            work.pushBack({Recenter,0,0});
            work.pushBack({Prolong,t.count,0});
            work.pushBack({ProlongWrite,t.count,0});
            work.pushBack({Dual,0,0});
        }
    }

    void execute(PxU32 first,PxU32 end,float dt)
    {
        const SurfaceTable& t=table;
        const auto& basis=t.levels[level];
        switch(active.op)
        {
        case Elastic:
            for(PxU32 v=first;v<end;++v)surfaceElasticSeed(t,view,v);
            break;
        case RigidRows:
            for(PxU32 i=first;i<end;++i)
                if(!seedSurfaceRow(t,contacts[i],i,dt))contacts[i].arity=0;
            break;
        case ElasticBasis:
            for(PxU32 i=first;i<end;++i)restrictSurfaceElastic(t,dt,i);
            break;
        case RowSlip:
            for(PxU32 i=first;i<end;++i)seedSurfaceRowSlip(t,contacts[i]);
            break;
        case Slip:
            for(PxU32 v=first;v<end;++v)t.residual[v]=surfaceSlipSeed(t,v);
            break;
        case SlipBasis:
            for(PxU32 i=first;i<end;++i)restrictSurfaceSlip(t,i);
            break;
        case Predict:
            for(PxU32 v=first;v<end;++v)
            {
                seeds[v]=states[v].invMass>0 ? predictOnSupport(t,view,v) : states[v].start;
                surfaceStoreVertRadius(t,v,states[v].start,seeds[v],prevFeatureCount);
            }
            break;
        case Faces:
            for(PxU32 f=first;f<end;++f)boundSurfaceFace(t,f,view,dt);
            break;
        case Leaves:
            for(PxU32 i=first;i<end;++i)boundSurfaceLeaf(t,i);
            break;
        case Merge:
            for(PxU32 j=first;j<end;++j)
            {
                const PxU32 i=j+active.offset;
                boxes[i]=mergeSurfaceBox(boxes[2*i],boxes[2*i+1]);
            }
            break;
        case Query:
            for(PxU32 f=first;f<end;++f)collectSurfacePairs(t,f);
            break;
        case Certify:
            for(PxU32 i=first;i<end;++i)querySurfacePair(t,view,pairs[i].x,pairs[i].y,dt);
            break;
        case Pack:
            for(PxU32 v=first;v<end;++v)packSurfacePlaneRange(t,v);
            break;
        case Seed:
        case Reseed:
            for(PxU32 v=first;v<end;++v)
                if(states[v].invMass>0)
                    positions[v]=PxVec4(projectSurfaceOgc<true>(t,view,v,seeds[v],positions[v].getXYZ()),states[v].invMass);
            break;
        case Recenter:
            recenterSurfaceEndPlanes(t,view,first,1,end);
            break;
        case Snapshot:
            for(PxU32 v=first;v<end;++v)snapshot[v]=positions[v].getXYZ();
            break;
        case Color:
            for(PxU32 i=first;i<end;++i)solveSurfaceNode<false>(t,view,t.order[i+active.offset],dt);
            break;
        case Residual:
            for(PxU32 v=first;v<end;++v)solveSurfaceNode<true>(t,view,v,dt);
            break;
        case Restrict:
            for(PxU32 i=first;i<end;++i)restrictSurfaceBasis(t,view,dt,basis,i,0,1);
            break;
        case Prolong:
            for(PxU32 v=first;v<end;++v)t.residual[v]=prolongSurfaceBasisPos(t,view,basis,v);
            break;
        case ProlongWrite:
            for(PxU32 v=first;v<end;++v)
                if(states[v].invMass>0)positions[v]=PxVec4(t.residual[v],states[v].invMass);
            break;
        case Dual:
            surfaceDual(t,view,first,1,end);
            break;
        case Accept:
            for(PxU32 v=first;v<end;++v)
            {
                const PxVec3 x=positions[v].getXYZ();
                if(!x.isFinite())surfaceAdd(t.diagnostics+3,1u);
                particles[v].p=x;
            }
            break;
        }
    }
};
}
}

#endif // DY_AVBD_SURFACE_CPU_H
