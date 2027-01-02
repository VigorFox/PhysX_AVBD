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

#ifndef DY_AVBD_NODAL_CONTACT_H
#define DY_AVBD_NODAL_CONTACT_H
#include "PxsDeformableContact.h"
#include "GuDistancePointTriangle.h"
#include "avbd/DyAvbdFiniteFeaturePath.h"
#include "avbd/DyAvbdTetSeparation.h"
#include "foundation/PxUnionCast.h"
#include "foundation/PxSort.h"
#include <limits>
namespace physx { namespace Dy {
struct AvbdLocalTetScratch
{
    AvbdNodalReal oppositeMinimum=0;
    PxReal weight=0,initialGap=0,geometryRadius=0;
};

// Borrowed, immutable NP facts. State and multipliers remain in the common
// block/row arrays. No collision detection or second integration loop here.
struct AvbdNodalContact
{
    const PxsContactGeometry* geometry;
    const PxsDeformableContact* feature;
    PxU32 first[2]; // simulation block base, or rigid block (MAX: static)
    PxReal restDistance;
    PxU32 loadNodes[2]; // Dominant opposite signed entries of an inter-actor nodal Jacobian.
    PxReal loadWeights[2];
    PxU32 frictionSlot;
    bool hasOppositeMinimum=false, recoverOverlap=false;
    PxU8 volumeBoxSide=2; // dynamic box opposite a tetrahedral solid, or neither
    // Immutable for this feature in this DCD epoch. Trial vertices are always read live.
    enum Projection { General, TrianglePair, SeparatedTets, StaticSide0, StaticSide1 };
    Projection projection=General;
    AvbdNodalVec3 axis=AvbdNodalVec3(0);
    struct ProjectionRange {AvbdNodalReal projectedRadius,staticMinimum,staticScale,startFloor;};
    union
    {
        ProjectionRange range={};
        AvbdTetMotionBudget motion;
    };
    static_assert(sizeof(AvbdTetMotionBudget)<=sizeof(ProjectionRange),"tet budget uses projection storage");
    // Mixed solid/box force coordinates use the rigid DCD frame. A fixed
    // boundary or two deformable endpoints retain the world coordinate.
    PxU32 rigidFrame=PX_MAX_U32;
};

// Work-conjugate mixed-contact coordinate. Pull relative witness travel
// into the DCD frame, push a row axis into the current frame, and apply its
// rigid wrench at the current opposing material point.
PX_FORCE_INLINE PxVec3 avbdNodalMaterialVector(const PxQuat& start,const PxQuat& end,const PxVec3& travel)
{ return start.rotate(end.rotateInv(travel)); }
PX_FORCE_INLINE PxVec3 avbdNodalWorldAxis(const PxQuat& start,const PxQuat& end,const PxVec3& axis)
{ return end.rotate(start.rotateInv(axis)); }
PX_FORCE_INLINE PxVec3 avbdNodalWitnessArm(const PxQuat& end,const PxVec3& local,const PxVec3& travel,PxReal rigidSign)
{ return end.rotate(local)-travel*rigidSign; }

// Embeddings and GJK witnesses may carry signed barycentrics. The support
// span identifies the endpoint even when a coefficient is negative.
PX_FORCE_INLINE PxU32 avbdNodalPairSide(const AvbdNodalContact& contact,PxU32 block)
{
    return block-contact.first[0]<contact.geometry->deformable[0]->simulation.vertices ? 0u : 1u;
}

// Ordered max of (positive normal displacement, contact side). Each finite
// feature contributes at most four vertices with four embedding weights each.
// The winning row supplies the normal; the complete path certificate still
// admits or rejects the joint initial iterate before colored primal starts.
PX_FORCE_INLINE PxI64 avbdImpactVote(PxReal delta,PxU32 contactSide)
{
    const PxU32 tieBreak=PX_MAX_U32-contactSide;
    return PxI64((PxU64(PxUnionCast<PxU32>(PxF32(delta)))<<32)|PxU64(tieBreak));
}

template<class Travel,class Nominate> PX_INLINE void avbdNominateFixedImpact(
    const AvbdNodalContact& domain,PxU32 side,PxReal loadedGap,
    const Travel& travel,const Nominate& nominate)
{
    const auto& facts=*domain.geometry;
    const auto& feature=*domain.feature;
    const auto& mesh=facts.deformable[side]->state->mesh;
    const PxReal sign=side ? -1.f : 1.f;
    const bool vertex=(feature.vertexMask&(1u<<side))!=0;
    const PxReal clearance=domain.restDistance+facts.shapes[0].radius+facts.shapes[1].radius;
    const auto& obstacle=facts.shapes[1-side];
    const PxVec3 origin=obstacle.shapeToWorld.p;
    const PxReal extent=obstacle.kind==PxsContactShapeGeometry::eBOX ?
        obstacle.halfExtents.dot(obstacle.shapeToWorld.q.rotateInv(feature.normal).abs()) : 0.f;
    const PxReal offset=-clearance-extent;
    for(PxU32 v=0;v<(vertex?1u:mesh.arity);++v)
    {
        const PxU32 id=vertex ? feature.feature[side] : mesh.vertices[mesh.arity*feature.feature[side]+v];
        const auto& q=mesh.points[id];
        const PxVec3 start(PxReal(q.x),PxReal(q.y),PxReal(q.z));
        const PxReal gap=sign*feature.normal.dot(start-origin)+offset;
        const auto& embedded=mesh.supports[id];
        for(PxU32 k=0;k<embedded.count;++k)
        {
            if(embedded.weights[k]<=0)continue;
            const PxU32 block=domain.first[side]+embedded.nodes[k];
            const PxReal relative=sign*feature.normal.dot(travel(block));
            // Only an inward trajectory crossing the hard domain competes.
            // Interior/tangential inertia stays available to store material strain.
            if(relative < -PxMax(0.f,gap))
            {
                const PxReal target=-PxMax(0.f,gap-loadedGap);
                nominate(block,target-relative);
            }
        }
    }
}

// Project two approaching embedded vertices along the DCD separating normal.
// Each pair has scalar mobility J M^-1 J^T. Reduce overlapping proposals
// before publishing an initial guess. Each tet has at most four vertices,
// and each embedded vertex has at most four simulation supports.
template<class Particle,class Nominate> PX_INLINE void avbdNominatePairImpact(
    const AvbdNodalContact& contact,PxReal loadedGap,const Particle& particle,const Nominate& nominate)
{
    struct Vertex { PxU32 id;PxReal height,mobility,multiplier; };
    Vertex vertices[2][4]={};PxU32 count[2];
    const auto& facts=*contact.geometry;
    const auto& feature=*contact.feature;
    for(PxU32 side=0;side<2;++side)
    {
        const auto& mesh=facts.deformable[side]->state->mesh;
        const bool point=(feature.vertexMask&(1u<<side))!=0;
        count[side]=point?1:mesh.arity;
        for(PxU32 i=0;i<count[side];++i)
        {
            auto& v=vertices[side][i];
            v.id=point?feature.feature[side]:mesh.vertices[mesh.arity*feature.feature[side]+i];
            const auto start=mesh.points[v.id];
            PxVec3 offset=PxVec3(PxReal(start.x),PxReal(start.y),PxReal(start.z))-feature.point[0];
            const auto& embedding=mesh.supports[v.id];
            for(PxU32 k=0;k<embedding.count;++k)
            {
                const auto& p=particle(contact.first[side]+embedding.nodes[k]);
                const PxReal w=PxReal(embedding.weights[k]);
                offset+=(p.pHat-p.pStart)*w;
                v.mobility+=p.invMass*w*w;
            }
            v.height=feature.normal.dot(offset);
        }
    }
    const PxReal clearance=contact.restDistance+facts.shapes[0].radius+facts.shapes[1].radius;
    for(PxU32 a=0;a<count[0];++a)for(PxU32 b=0;b<count[1];++b)
    {
        auto& u=vertices[0][a];auto& v=vertices[1][b];
        const PxReal gap=u.height-v.height-clearance;
        if(gap>=0 || u.mobility+v.mobility<=0)continue;
        const PxReal multiplier=(loadedGap-gap)/(u.mobility+v.mobility);
        u.multiplier=PxMax(u.multiplier,multiplier);
        v.multiplier=PxMax(v.multiplier,multiplier);
    }
    for(PxU32 side=0;side<2;++side)for(PxU32 i=0;i<count[side];++i)
    {
        const auto& v=vertices[side][i];
        if(v.multiplier==0)continue;
        const auto& embedding=facts.deformable[side]->state->mesh.supports[v.id];
        for(PxU32 k=0;k<embedding.count;++k)
        {
            const PxU32 b=contact.first[side]+embedding.nodes[k];
            const PxReal delta=particle(b).invMass*PxReal(embedding.weights[k])*v.multiplier;
            if(delta!=0)nominate(b,side?-delta:delta);
        }
    }
}

struct AvbdNodalFriction
{
    const PxsContactGeometry* pair=NULL;
    PxU64 epoch=0,birthEpoch=0;
    PxU32 feature[2];
    PxU8 vertexMask;
    PxVec3 normal,traction;
    PxVec3 stickSlip=PxVec3(0);
    PxReal normalLambda=0.f;
};

// Read the last accepted physical step. Sampling an iterate neither ages nor
// updates the source. A new CM can reuse the same geometry pool address.
template<class Law> PX_INLINE bool avbdReadNodalFriction(const AvbdNodalFriction& old,
    const AvbdNodalFriction& current,bool carrySlip,Law& law)
{
    if(old.pair!=current.pair || old.birthEpoch!=current.birthEpoch || current.epoch<=old.epoch ||
       current.epoch-old.epoch!=1 || old.vertexMask!=current.vertexMask ||
       old.feature[0]!=current.feature[0] || old.feature[1]!=current.feature[1] ||
       old.normal.dot(current.normal)<=0) return false;
    const PxVec3 t0=law.c.t0.vec();
    const PxVec3 t1=law.tangent1();
    if(carrySlip && old.normal==current.normal)
    {
        law.c.tangentC0=old.stickSlip.dot(t0);
        law.c.tangentC1=old.stickSlip.dot(t1);
    }
    law.c.lambdaT0=old.traction.dot(t0);
    law.c.lambdaT1=old.traction.dot(t1);
    return true;
}

// The primary table has eight probes. Overflow is dense, so a hash collision
// never resets a loaded contact. Only the previous, immutable tail is indexed.
struct AvbdFrictionKey
{
    PxU64 pair, features;
    PxU8 mask;

    explicit AvbdFrictionKey(const AvbdNodalFriction& f)
        : pair(reinterpret_cast<size_t>(f.pair)), features((PxU64(f.feature[0])<<32)|f.feature[1]), mask(f.vertexMask) {}
    bool operator<(const AvbdFrictionKey& rhs) const
    {
        if(pair!=rhs.pair)return pair<rhs.pair;
        if(features!=rhs.features)return features<rhs.features;
        return mask<rhs.mask;
    }
    PxU32 digit(PxU32 pass) const
    {
        if(!pass)return mask;
        const PxU64 word=pass<=8 ? features : pair;
        return PxU32(word>>(8*((pass-1)%8))) & 255;
    }
};

struct AvbdFrictionOverflow
{
    PxArray<PxU32> slots,scratch;
    void build(const PxArray<AvbdNodalFriction>& previous,PxU32 capacity)
    {
        slots.resize(previous.size()-capacity);
        for(PxU32 i=0;i<slots.size();++i)slots[i]=capacity+i;
        if(slots.size()<2)return;
        if(slots.size()<=32)
        {
            PxSort(slots.begin(),slots.size(),[&](PxU32 a,PxU32 b)
                {return AvbdFrictionKey(previous[a])<AvbdFrictionKey(previous[b]);});
            return;
        }
        // Larger tails use fixed-width count/scan/scatter, independent of hash clustering.
        scratch.resize(slots.size());
        for(PxU32 pass=0;pass<1+8+sizeof(size_t);++pass)
        {
            PxU32 offsets[256]={};
            for(PxU32 slot:slots)++offsets[AvbdFrictionKey(previous[slot]).digit(pass)];
            PxU32 prefix=0;
            for(PxU32& offset:offsets){const PxU32 count=offset;offset=prefix;prefix+=count;}
            for(PxU32 slot:slots)scratch[offsets[AvbdFrictionKey(previous[slot]).digit(pass)]++]=slot;
            slots.swap(scratch);
        }
    }
    PxU32 find(const PxArray<AvbdNodalFriction>& previous,const AvbdNodalFriction& feature) const
    {
        if(slots.empty())return PX_MAX_U32;
        const AvbdFrictionKey key(feature);
        PxU32 lo=0,hi=slots.size();
        while(lo<hi)
        {
            const PxU32 mid=lo+((hi-lo)>>1);
            if(AvbdFrictionKey(previous[slots[mid]])<key) lo=mid+1u;
            else hi=mid;
        }
        return lo<slots.size() && !(key<AvbdFrictionKey(previous[slots[lo]])) ? slots[lo] : PX_MAX_U32;
    }
};

// Fixed-load derivative of the saturated Coulomb disk. Its radial (sliding)
// eigenvalue vanishes. Only the direction perpendicular to traction remains.
template<class T> PX_FORCE_INLINE PxMat33T<T> avbdNodalSlidingMetric(const PxVec3T<T>& j0,
    const PxVec3T<T>& j1,T f0,T f1,T limit,T scale,T rho)
{
    const PxVec3T<T> transverse=j1*(f0/limit)-j0*(f1/limit);
    return avbdNodalOuter(transverse,transverse)*(scale*rho);
}

template<class Node,class Visit> PX_INLINE PxVec3 avbdNodalCollisionPoint(const AvbdNodalContact& c,PxU32 side,PxU32 vertex,const Node& node,const Visit& visit)
{
    const auto& mesh=c.geometry->deformable[side]->state->mesh;
    if(mesh.leafBase && !mesh.embeddingElements)
    {
        const PxU32 b=c.first[side]+vertex;
        const PxVec3 x=node(b);
        visit(b,PxReal(1),x);
        return x;
    }
    const auto& support=mesh.supports[vertex];PxVec3 p(0);
    for(PxU32 k=0;k<support.count;++k)
    {
        const PxU32 b=c.first[side]+support.nodes[k];
        const PxReal w=PxReal(support.weights[k]);
        const auto x=node(b);
        p+=x*w;
        visit(b,w,x);
    }
    return p;
}

template<class Node> PX_INLINE PxVec3 avbdNodalCollisionPoint(const AvbdNodalContact& c,PxU32 side,PxU32 vertex,const Node& node)
{ return avbdNodalCollisionPoint(c,side,vertex,node,[](PxU32,PxReal,const PxVec3&){}); }

// Adjacent NP features can share collision vertices. Scratch is private to one
// CSR range and one pose. Assembly measures all corners on each feature's
// own axis, including corners without a force weight on the active node.
class AvbdNodalTrialVertices
{
    struct Entry { const void* view; PxU32 vertex, base; PxVec3 position; PxReal magnitude,weight; };
    Entry entries[32];
    PxU32 occupied=0;
public:
    PxReal extent=0,magnitude=0,moving[2]={0,0};
    PxU32 active=PX_MAX_U32;
    template<bool measure=false,class Node> PX_FORCE_INLINE PxVec3 read(const AvbdNodalContact& contact,
        PxU32 side,PxU32 vertex,const Node& node)
    {
        const auto* view=contact.geometry->deformable[side];
        const PxU32 base=contact.first[side],slot=(vertex+16*side)&31,bit=1u<<slot;
        Entry& e=entries[slot];
        if(!(occupied&bit) || e.vertex!=vertex || e.view!=view || e.base!=base)
        {
            e.view=view;
            e.vertex=vertex;
            e.base=base;
            if(measure)
            {
                e.magnitude=0;
                e.weight=0;
                e.position=avbdNodalCollisionPoint(contact,side,vertex,node,[&](PxU32 b,PxReal w,const PxVec3& x)
                {
                    e.magnitude+=PxAbs(w)*x.abs().maxElement();
                    if(b==active)e.weight+=PxAbs(w);
                });
            }
            else e.position=avbdNodalCollisionPoint(contact,side,vertex,node);
            occupied|=bit;
        }
        if(measure)
        {
            magnitude=PxMax(magnitude,e.magnitude);
            moving[side]=PxMax(moving[side],e.weight);
        }
        return e.position;
    }
};

// On two affine tetrahedra the minimum separating gap is concave in time.
// A nonnegative DCD gap is reusable for every trial in this epoch. A start
// within the roundoff interval still goes through the general certificate.
template<class Position> PX_INLINE bool avbdTetsSeparated(const AvbdNodalContact& c,const Position& position,
    PxU32 frozenSide=2,AvbdNodalReal* frozenMinimum=NULL,bool trial=false,PxReal* surplus=NULL)
{
    const auto& f=*c.feature;
    const AvbdNodalVec3 origin(f.point[0].x,f.point[0].y,f.point[0].z);
    AvbdNodalReal minima[2];
    for(PxU32 s=0;s<2;++s)
    {
        if(s==frozenSide && trial){minima[s]=*frozenMinimum;continue;}
        const auto& mesh=c.geometry->deformable[s]->state->mesh;
        const PxU32* ids=&mesh.vertices[4*f.feature[s]];
        if(!avbdTetSideMinimum(c.axis,origin,s,[&](PxU32 i){return position(s,ids[i]);},minima[s]))return false;
        if(s==frozenSide)*frozenMinimum=minima[s];
    }
    const auto clearance=c.restDistance+c.geometry->shapes[0].radius+c.geometry->shapes[1].radius;
    if(surplus)*surplus=PxReal((minima[0]+minima[1])-clearance);
    return minima[0]+minima[1]>=clearance;
}

// A close GJK witness can separate the witness points but miss an opposite
// corner. Find a fixed proof axis once per DCD epoch, never inside a trial.
// The force normal remains the one selected by narrow phase.
PX_INLINE bool avbdPrepareTetSeparation(AvbdNodalContact& c)
{
    const auto& f=*c.feature;
    const auto point=[&](PxU32 s,PxU32 v){return c.geometry->deformable[s]->state->mesh.points[v];};
    c.axis=AvbdNodalVec3(f.normal.x,f.normal.y,f.normal.z);
    if(avbdTetsSeparated(c,point))return true;
    if(f.separation<c.restDistance)return false;
    const auto test=[&](AvbdNodalVec3 axis)
    {
        if(!(axis.normalize()>0) || !axis.isFinite() || axis.isZero())return false;
        c.axis=axis;
        if(avbdTetsSeparated(c,point))return true;
        c.axis=-axis;
        return avbdTetsSeparated(c,point);
    };
    AvbdNodalVec3 edges[2][6];
    for(PxU32 s=0;s<2;++s)
    {
        AvbdNodalVec3 x[4];
        const auto& mesh=c.geometry->deformable[s]->state->mesh;
        for(PxU32 i=0;i<4;++i)
        {
            const auto p=point(s,mesh.vertices[4*f.feature[s]+i]);
            x[i]=AvbdNodalVec3(p.x,p.y,p.z);
        }
        PxU32 count=0;
        for(PxU32 i=0;i<4;++i)
        {
            if(test((x[(i+1)%4]-x[i]).cross(x[(i+2)%4]-x[i])))return true;
            for(PxU32 j=0;j<i;++j)edges[s][count++]=x[i]-x[j];
        }
    }
    for(const auto& a:edges[0])for(const auto& b:edges[1])if(test(a.cross(b)))return true;
    return false;
}

// Maximum change of both embedded features per unit particle displacement.
// A colored owner computes this once, on the first full measurement of the row.
PX_INLINE PxReal avbdTetEmbeddingRate(const AvbdNodalContact& c)
{
    PxReal rate=0;
    for(PxU32 side=0;side<2;++side)
    {
        const auto& mesh=c.geometry->deformable[side]->state->mesh;
        if(mesh.leafBase && !mesh.embeddingElements)
        {
            rate+=1;
            continue;
        }
        PxReal maximum=0;
        const PxU32 first=4*c.feature->feature[side];
        for(PxU32 i=0;i<4;++i)
        {
            const auto& support=mesh.supports[mesh.vertices[first+i]];
            PxReal weight=0;
            for(PxU32 k=0;k<support.count;++k)weight+=PxAbs(PxReal(support.weights[k]));
            maximum=PxMax(maximum,weight);
        }
        rate+=maximum;
    }
    return rate;
}

// A full assembly measures both features and records the opposite extremum
// for this local solve. The shared radius additionally covers any next owner.
template<class Node> PX_INLINE bool avbdMeasureTetPair(const AvbdNodalContact& c,PxU32 frozen,
    const Node& node,AvbdNodalTrialVertices& vertices,AvbdLocalTetScratch& tetScratch,AvbdTetMotionBudget* shared)
{
    vertices.magnitude=vertices.moving[0]=vertices.moving[1]=0;
    PxReal gap=0;
    const bool valid=avbdTetsSeparated(c,[&](PxU32 s,PxU32 v){return vertices.read<true>(c,s,v,node);},
        frozen,&tetScratch.oppositeMinimum,false,&gap);
    const auto& f=*c.feature;
    const auto n=c.axis.abs();
    const PxReal l1=PxReal(n.x+n.y+n.z);
    const PxReal clearance=c.restDistance+c.geometry->shapes[0].radius+c.geometry->shapes[1].radius;
    const PxReal error=avbdTetProjectionError(l1*(vertices.magnitude+f.point[0].abs().maxElement())+PxAbs(clearance));
    const PxReal activeRate=vertices.moving[0]+vertices.moving[1];
    tetScratch.geometryRadius=avbdTetDisplacementRadius(gap,error,l1*activeRate,activeRate==0);
    if(shared)
    {
        if(shared->embeddingRate==0)shared->embeddingRate=avbdTetEmbeddingRate(c);
        const PxReal rate=l1*shared->embeddingRate*(1+32*std::numeric_limits<PxReal>::epsilon());
        shared->radius=valid?avbdTetDisplacementRadius(gap,error,rate,false):0;
    }
    return valid;
}

// A rest-filtered self-contact witness can lie on two non-nearest features.
// Its force direction need not separate the complete triangles. A fixed axis
// separating both endpoints of their affine paths separates the entire step.
using AvbdTrianglePoints=AvbdNodalVec3[2][3];

template<class Position> PX_INLINE bool avbdReadTriangles(const AvbdNodalContact& c,
    const Position& position,AvbdTrianglePoints& points)
{
    const auto& origin=c.feature->point[0];
    const AvbdNodalVec3 base(origin.x,origin.y,origin.z);
    for(PxU32 side=0;side<2;++side)
    {
        const auto& mesh=c.geometry->deformable[side]->state->mesh;
        if(mesh.arity!=3 || c.feature->vertexMask)return false;
        const auto* ids=&mesh.vertices[3*c.feature->feature[side]];
        for(PxU32 i=0;i<3;++i)
        {
            const auto p=position(side,ids[i]);
            points[side][i]=AvbdNodalVec3(p.x,p.y,p.z)-base;
            if(!points[side][i].isFinite())return false;
        }
    }
    return true;
}

// Strict intervals exclude coplanar intersections and keep contact thickness.
// Sign identifies which side must remain ahead for the entire affine segment.
PX_INLINE int avbdTriangleOrder(const AvbdTrianglePoints& points,const AvbdNodalVec3& axis,AvbdNodalReal radius)
{
    using R=AvbdNodalReal;
    R low[2],high[2],scale=0;
    const auto absolute=axis.abs();
    for(PxU32 s=0;s<2;++s)
    {
        low[s]=std::numeric_limits<R>::max();high[s]=-low[s];
        for(PxU32 i=0;i<3;++i)
        {
            const R p=axis.dot(points[s][i]);
            low[s]=PxMin(low[s],p);high[s]=PxMax(high[s],p);
            scale=PxMax(scale,absolute.dot(points[s][i].abs()));
        }
    }
    const R bound=radius+R(16)*std::numeric_limits<R>::epsilon()*(scale+radius);
    if(!PxIsFinite(bound))return 0;
    if(low[0]-high[1]>bound)return 1;
    return low[1]-high[0]>bound?-1:0;
}

template<class Test> PX_INLINE bool avbdTriangleAxes(const AvbdTrianglePoints& start,const Test& test)
{
    AvbdNodalVec3 edge[2][3];
    for(PxU32 s=0;s<2;++s)
    {
        for(PxU32 i=0;i<3;++i)edge[s][i]=start[s][(i+1)%3]-start[s][i];
        const auto normal=edge[s][0].cross(edge[s][1]);
        if(test(normal))return true;
        for(PxU32 i=0;i<3;++i)if(test(normal.cross(edge[s][i])))return true;
    }
    for(PxU32 i=0;i<3;++i)for(PxU32 j=0;j<3;++j)
        if(test(edge[0][i].cross(edge[1][j])))return true;
    return false;
}

template<class Node> PX_INLINE bool avbdTrianglePairPath(const AvbdNodalContact& c,const Node& node,PxU32* visits)
{
    AvbdTrianglePoints start,end;
    if(!avbdReadTriangles(c,[&](PxU32 s,PxU32 id){return c.geometry->deformable[s]->state->mesh.points[id];},start) ||
       !avbdReadTriangles(c,[&](PxU32 s,PxU32 id){return avbdNodalCollisionPoint(c,s,id,node);},end))return false;
    if(visits)*visits+=6;
    const AvbdNodalReal radius=c.restDistance+c.geometry->shapes[0].radius+c.geometry->shapes[1].radius;
    return avbdTriangleAxes(start,[&](const AvbdNodalVec3& axis)
    {
        const auto clearance=radius*axis.magnitude();
        const int order=avbdTriangleOrder(start,axis,clearance);
        return order && order==avbdTriangleOrder(end,axis,clearance);
    });
}

// The box/plane contribution and the tolerated start depth belong to the DCD
// snapshot. Only the minimum over the moving feature changes between trials.
template<class Position> PX_INLINE bool avbdFixedSupportGap(const AvbdNodalContact& c,PxU32 side,
    const Position& position,AvbdNodalReal& gap,PxU32* visits)
{
    using R=AvbdNodalReal;
    const auto& mesh=c.geometry->deformable[side]->state->mesh;
    const bool vertex=(c.feature->vertexMask&(1u<<side))!=0;
    const auto& obstacle=c.geometry->shapes[1-side];
    const auto& p=obstacle.kind==PxsContactShapeGeometry::ePLANE?obstacle.shapeToWorld.p:c.feature->point[0];
    const AvbdNodalVec3 origin(p.x,p.y,p.z);
    R minimum=std::numeric_limits<R>::max(),scale=0;
    const PxU32 count=vertex?1:mesh.arity;
    const PxU32 first=c.feature->feature[side];
    for(PxU32 i=0;i<count;++i)
    {
        const auto x=position(side,vertex?first:mesh.vertices[count*first+i]);
        const auto h=c.axis.dot(AvbdNodalVec3(x.x,x.y,x.z)-origin);
        if(!PxIsFinite(h))return false;
        minimum=PxMin(minimum,h);scale=PxMax(scale,PxAbs(h));
    }
    if(visits)*visits+=count;
    gap=(minimum+c.range.staticMinimum)-c.range.projectedRadius;
    return PxIsFinite(gap) && gap>=-R(64)*std::numeric_limits<R>::epsilon()*(scale+c.range.staticScale+PxAbs(c.range.projectedRadius));
}

PX_INLINE void avbdPrepareNodalProjection(AvbdNodalContact& c, bool fixedRigidCenter=false)
{
    using V=AvbdNodalVec3;using R=AvbdNodalReal;
    const auto& facts=*c.geometry;
    c.projection=AvbdNodalContact::General;
    const auto old=[&](PxU32 s,PxU32 id){return facts.deformable[s]->state->mesh.points[id];};
    const R radius=c.restDistance+facts.shapes[0].radius+facts.shapes[1].radius;
    const auto& n=c.feature->normal;
    if(facts.deformable[0] && facts.deformable[1])
    {
        if(facts.deformable[0]->state->mesh.arity!=3 || facts.deformable[1]->state->mesh.arity!=3)return;
        AvbdTrianglePoints start;
        if(!avbdReadTriangles(c,old,start))return;
        const auto save=[&](const V& axis)
        {
            const R clearance=radius*axis.magnitude();
            const int order=avbdTriangleOrder(start,axis,clearance);
            if(!order)return false;
            c.axis=order>0?axis:-axis;c.range.projectedRadius=clearance;c.projection=AvbdNodalContact::TrianglePair;
            return true;
        };
        if(!save(V(n.x,n.y,n.z)))avbdTriangleAxes(start,save);
        return;
    }
    const PxU32 soft=facts.deformable[0]?0u:1u;
    const auto& shape=facts.shapes[1-soft];
    const bool staticRigid=c.first[1-soft]==PX_MAX_U32;
    const bool fixedSphere=shape.kind==PxsContactShapeGeometry::eSPHERE && (staticRigid || fixedRigidCenter);
    if(!facts.deformable[soft] || (!fixedSphere && (!staticRigid ||
        (shape.kind!=PxsContactShapeGeometry::ePLANE && shape.kind!=PxsContactShapeGeometry::eBOX))))return;
    c.axis=soft?-V(n.x,n.y,n.z):V(n.x,n.y,n.z);
    c.range.projectedRadius=radius;c.range.staticMinimum=0;c.range.staticScale=0;
    if(shape.kind==PxsContactShapeGeometry::eBOX)
    {
        const auto& q=shape.shapeToWorld.q;
        const auto local=PxQuatT<R>(q.x,q.y,q.z,q.w).rotateInv(c.axis);
        const auto h=local.multiply(V(shape.halfExtents.x,shape.halfExtents.y,shape.halfExtents.z)).abs();
        const auto& p=shape.shapeToWorld.p;const auto& o=c.feature->point[0];
        const R center=c.axis.dot(V(p.x,p.y,p.z)-V(o.x,o.y,o.z)),extent=h.x+h.y+h.z;
        c.range.staticMinimum=-center-extent;c.range.staticScale=PxAbs(center)+extent;
    }
    else if(shape.kind==PxsContactShapeGeometry::eSPHERE)
    {
        const auto& p=shape.shapeToWorld.p;const auto& o=c.feature->point[0];
        const R center=c.axis.dot(V(p.x,p.y,p.z)-V(o.x,o.y,o.z));
        c.range.staticMinimum=-center;c.range.staticScale=PxAbs(center);
    }
    R gap;
    if(avbdFixedSupportGap(c,soft,old,gap,NULL))
    {
        c.range.startFloor=PxMin(R(0),gap);
        c.projection=soft?AvbdNodalContact::StaticSide1:AvbdNodalContact::StaticSide0;
    }
}

// The minimum of affine corner gaps is concave, so the chord between the
// two endpoint minima gives a conservative time to the fixed support plane.
template<class Node> PX_INLINE PxReal avbdSheetBoxPredictorFraction(const AvbdNodalContact& c,const Node& node)
{
    using R=AvbdNodalReal;
    if(c.projection!=AvbdNodalContact::StaticSide0 && c.projection!=AvbdNodalContact::StaticSide1)return 0;
    const PxU32 side=c.projection==AvbdNodalContact::StaticSide1?1:0;
    const auto& shape=c.geometry->shapes[1-side];
    const auto& mesh=c.geometry->deformable[side]->state->mesh;
    if((shape.kind!=PxsContactShapeGeometry::eBOX && shape.kind!=PxsContactShapeGeometry::eSPHERE &&
        shape.kind!=PxsContactShapeGeometry::ePLANE) || mesh.arity!=3)return 0;
    R start=0,end=0;
    if(!avbdFixedSupportGap(c,side,[&](PxU32,PxU32 id){return mesh.points[id];},start,NULL))return 0;
    avbdFixedSupportGap(c,side,[&](PxU32 s,PxU32 id){return avbdNodalCollisionPoint(c,s,id,node);},end,NULL);
    if(!(start>0 && end<0))return 0;
    const R shapeScale=shape.kind==PxsContactShapeGeometry::eBOX?shape.halfExtents.maxElement():shape.radius;
    const R guard=R(32)*std::numeric_limits<PxReal>::epsilon()*(start+PxAbs(end)+shapeScale);
    return PxReal(PxMax(R(0),start-guard)/(start-end));
}

PX_FORCE_INLINE PxVec3T<double> avbdClosestPtOriginTriangleDouble(
    const PxVec3T<double>& triA,const PxVec3T<double>& triB,const PxVec3T<double>& triC)
{
    using Vd=PxVec3T<double>;
    const Vd mn=Vd(0.0).minimum(triA.minimum(triB.minimum(triC)));
    const Vd mx=Vd(0.0).maximum(triA.maximum(triB.maximum(triC)));
    const Vd sz=mx-mn;
    const double invScaling=PxMax(PxMax(sz.x,sz.y),PxMax(1.0e-15,sz.z));
    const double scaling=1.0/invScaling;
    const Vd p=(Vd(0.0)-mn)*scaling;
    const Vd a=(triA-mn)*scaling,b=(triB-mn)*scaling,c=(triC-mn)*scaling;
    const Vd ab=b-a,ac=c-a,ap=p-a;
    const double d1=ab.dot(ap),d2=ac.dot(ap);
    if(d1<=0.0 && d2<=0.0)return a*invScaling+mn;
    const Vd bp=p-b;
    const double d3=ab.dot(bp),d4=ac.dot(bp);
    if(d3>=0.0 && d4<=d3)return b*invScaling+mn;
    const double vc=d1*d4-d3*d2;
    if(vc<=0.0 && d1>=0.0 && d3<=0.0)return (a+ab*(d1/(d1-d3)))*invScaling+mn;
    const Vd cp=p-c;
    const double d5=ab.dot(cp),d6=ac.dot(cp);
    if(d6>=0.0 && d5<=d6)return c*invScaling+mn;
    const double vb=d5*d2-d1*d6;
    if(vb<=0.0 && d2>=0.0 && d6<=0.0)return (a+ac*(d2/(d2-d6)))*invScaling+mn;
    const double va=d3*d6-d5*d4;
    if(va<=0.0 && (d4-d3)>=0.0 && (d5-d6)>=0.0)return (b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6))))*invScaling+mn;
    const double denom=va+vb+vc;
    if(!(denom>0.0) || !PxIsFinite(denom))return a*invScaling+mn;
    return (a+ab*(vb/denom)+ac*(vc/denom))*invScaling+mn;
}

PX_FORCE_INLINE bool avbdClosestBoxTriangleNormalDouble(
    const PxVec3T<double> (&tri)[3],const PxVec3T<double>& half,
    PxVec3T<double>& outUnitNormal,double& outDistance)
{
    using Vd=PxVec3T<double>;
    const auto clampBox=[&](const Vd& v)
    {
        return Vd(PxClamp(v.x,-half.x,half.x),PxClamp(v.y,-half.y,half.y),PxClamp(v.z,-half.z,half.z));
    };
    Vd bestQ=clampBox((tri[0]+tri[1]+tri[2])*(1.0/3.0));
    double bestDistSq=(avbdClosestPtOriginTriangleDouble(tri[0]-bestQ,tri[1]-bestQ,tri[2]-bestQ)).magnitudeSquared();
    for(PxU32 v=0;v<3;++v)
    {
        const Vd q=clampBox(tri[v]);
        const double dSq=(avbdClosestPtOriginTriangleDouble(tri[0]-q,tri[1]-q,tri[2]-q)).magnitudeSquared();
        if(dSq<bestDistSq){bestDistSq=dSq;bestQ=q;}
    }
    Vd q=bestQ;
    for(PxU32 iter=0;iter<6;++iter)
    {
        const Vd rel=avbdClosestPtOriginTriangleDouble(tri[0]-q,tri[1]-q,tri[2]-q);
        const Vd qNext=clampBox(q+rel);
        if((qNext-q).magnitudeSquared()<=1.0e-24){q=qNext;break;}
        q=qNext;
    }
    const Vd diff=avbdClosestPtOriginTriangleDouble(tri[0]-q,tri[1]-q,tri[2]-q);
    const double d=diff.magnitude();
    if(!PxIsFinite(d) || !(d>0.0))return false;
    outUnitNormal=diff/d;
    outDistance=d;
    return outUnitNormal.isFinite();
}

template<class Trial> PX_INLINE bool avbdTriangleFixedBoxPath(const AvbdNodalContact& c,PxU32 side,
    const Trial& trial,AvbdNodalReal radius,PxU32* visits)
{
    using V=AvbdNodalVec3;using R=AvbdNodalReal;using Q=PxQuatT<R>;
    const auto world=[](const PxVec3& p){return V(p.x,p.y,p.z);};
    const auto& mesh=c.geometry->deformable[side]->state->mesh;
    const auto& shape=c.geometry->shapes[1-side];
    const auto& q=shape.shapeToWorld.q;
    if((c.feature->vertexMask&(1u<<side))!=0)
    {
        using Vd=PxVec3T<double>;using Qd=PxQuatT<double>;
        const Qd qd=Qd(double(q.x),double(q.y),double(q.z),double(q.w)).getNormalized();
        const Vd cd(double(shape.shapeToWorld.p.x),double(shape.shapeToWorld.p.y),double(shape.shapeToWorld.p.z));
        const Vd hd(double(shape.halfExtents.x),double(shape.halfExtents.y),double(shape.halfExtents.z));
        const PxU32 id=c.feature->feature[side];
        const auto& p=mesh.points[id];
        const PxVec3 pe=trial(side,id);
        const Vd a=qd.rotateInv(Vd(double(p.x),double(p.y),double(p.z))-cd);
        const Vd b=qd.rotateInv(Vd(double(pe.x),double(pe.y),double(pe.z))-cd);
        if(!a.isFinite() || !b.isFinite())return false;
        if(visits)*visits+=2;
        const double maxCoord=PxMax(hd.maxElement(),PxMax(a.abs().maxElement(),b.abs().maxElement()));
        const double r=double(radius);
        if(!PxIsFinite(maxCoord) || !PxIsFinite(r) || r<0.0)return false;
        const auto clampBox=[&](const Vd& v)
        {
            return Vd(PxClamp(v.x,-hd.x,hd.x),PxClamp(v.y,-hd.y,hd.y),PxClamp(v.z,-hd.z,hd.z));
        };
        const Vd diff0=a-clampBox(a),diff1=b-clampBox(b);
        const double d0=diff0.magnitude(),d1=diff1.magnitude();
        const double startTol=64.0*double(std::numeric_limits<PxReal>::epsilon())*(maxCoord+r);
        if(!PxIsFinite(d0) || !PxIsFinite(d1) || !(d0>0.0) || !(d1>0.0) || d0<r-startTol)return false;
        const double floorRadius=PxMin(r,d0);
        const double eps64=64.0*std::numeric_limits<double>::epsilon()*(maxCoord+r);
        if(d1<floorRadius-eps64)return false;
        const Vd mid=(a+b)*0.5;
        const Vd diffMid=mid-clampBox(mid);
        const double dMid=diffMid.magnitude();
        if(!PxIsFinite(dMid) || !(dMid>0.0) || dMid<floorRadius-eps64)return false;
        const Vd u0=diff0/d0,uMid=diffMid/dMid,u1=diff1/d1;
        if(!u0.isFinite() || !uMid.isFinite() || !u1.isFinite())return false;
        const auto support=[&](const Vd& u){return u.abs().dot(hd)+floorRadius*u.magnitude();};
        const auto clearPt=[&](const Vd& u)
        {
            const double bound=support(u)-eps64;
            return u.dot(a)>=bound && u.dot(b)>=bound;
        };
        if(clearPt(uMid) || clearPt(u1) || clearPt(u0))return true;
        const auto certifySeg=[&](const Vd& pa,const Vd& ua,const Vd& pb,const Vd& ub)
        {
            const Vd uHalf=(ua+ub)*0.5;
            if(!(uHalf.magnitudeSquared()>1.0e-12))return false;
            const double c0=ua.dot(pa),c1=(ua.dot(pb)+ub.dot(pa))*0.5,c2=ub.dot(pb);
            return c0>=support(ua)-eps64 && c1>=support(uHalf)-eps64 && c2>=support(ub)-eps64;
        };
        return certifySeg(a,u0,mid,uMid) && certifySeg(mid,uMid,b,u1);
    }
    // Every point of an affine moving triangle lies in the convex hull
    // of its six endpoint corners. A separating slab for all six is
    // a certificate for the entire path, even while sliding around a box edge.
    const Q boxRotation(q.x,q.y,q.z,q.w);
    const V center=world(shape.shapeToWorld.p),half=world(shape.halfExtents);
    V x[2][3];
    for(PxU32 v=0;v<3;++v)
    {
        const auto id=mesh.vertices[3*c.feature->feature[side]+v];
        const auto& p=mesh.points[id];
        x[0][v]=boxRotation.rotateInv(V(p.x,p.y,p.z)-center);
        x[1][v]=boxRotation.rotateInv(world(trial(side,id))-center);
        if(!x[0][v].isFinite() || !x[1][v].isFinite())return false;
    }
    if(visits)*visits+=6;
    V low=x[0][0],high=low;
    for(const auto& pose:x)for(const auto& point:pose)
    {
        low=low.minimum(point);high=high.maximum(point);
    }
    const V scale=low.abs().maximum(high.abs());
    const R eps=R(32)*std::numeric_limits<R>::epsilon();
    for(PxU32 i=0;i<3;++i)
    {
        const R extent=half[i]+radius,bound=extent+eps*(scale[i]+extent);
        if(low[i]>bound || high[i]<-bound)return true;
    }
    const auto clear=[&](const V& direction)
    {
        const V absolute=direction.abs();
        const R extent=absolute.dot(half)+radius*direction.magnitude();
        const R bound=extent+eps*(absolute.dot(scale)+extent);
        const R first=direction.dot(x[0][0]);
        if(!PxIsFinite(bound) || !(PxAbs(first)>bound))return false;
        const V oriented=first>0?direction:-direction;
        for(const auto& pose:x)for(const auto& point:pose)
            if(!(oriented.dot(point)>bound))return false;
        return true;
    };
    const V basis[]={V(1,0,0),V(0,1,0),V(0,0,1)};
    for(const auto& pose:x)
    {
        if(clear((pose[1]-pose[0]).cross(pose[2]-pose[0])))return true;
        for(PxU32 v=0;v<3;++v)for(const auto& axis:basis)
            if(clear((pose[(v+1)%3]-pose[v]).cross(axis)))return true;
    }
    // A triangle can roll around a box corner while its changing face stays
    // separated. The six-point hull discards the shared time coordinate.
    // The face normal is quadratic in time and its plane offset is cubic.
    const V e0=x[0][1]-x[0][0],f0=x[0][2]-x[0][0];
    const V e1=x[1][1]-x[1][0],f1=x[1][2]-x[1][0];
    const V n0=e0.cross(f0),n1=(e0.cross(f1)+e1.cross(f0))*R(.5),n2=e1.cross(f1);
    const V normals[]={n0,(n0+n1*2)/3,(n1*2+n2)/3,n2};
    const R sign=n0.dot(x[0][0])>=0?R(1):R(-1);
    const V normalScale=n0.abs().maximum(n1.abs()).maximum(n2.abs());
    // The box support and the round skin are convex functions of the normal.
    // Bounding each Bernstein control bounds their weighted sum at every time.
    const R roundoff=eps*(normalScale.dot(scale+half)+radius*normalScale.magnitude());
    R bounds[4];
    for(PxU32 k=0;k<4;++k)
        bounds[k]=normals[k].abs().dot(half)+radius*normals[k].magnitude()+roundoff;
    bool faceClear=true;
    for(PxU32 v=0;v<3 && faceClear;++v)
    {
        const V p=x[0][v],end=x[1][v];
        const R offsets[]={n0.dot(p),(n0.dot(end)+2*n1.dot(p))/3,(2*n1.dot(end)+n2.dot(p))/3,n2.dot(end)};
        for(PxU32 k=0;k<4;++k)
            if(!(sign*offsets[k]>bounds[k])){faceClear=false;break;}
    }
    if(faceClear)return true;
    // A rounded box (box + sphere of radius) also has spherical corners and
    // cylindrical edges whose separating normals are not sharp-box SAT axes.
    // Certify rolling over them using the convex support function h(u) = |u|.H + r|u|.
    if(!(radius>R(0)))return false;
    using Vd=PxVec3T<double>;using Qd=PxQuatT<double>;
    const Qd qd=Qd(double(q.x),double(q.y),double(q.z),double(q.w)).getNormalized();
    const Vd cd(double(shape.shapeToWorld.p.x),double(shape.shapeToWorld.p.y),double(shape.shapeToWorld.p.z));
    const Vd hd(double(shape.halfExtents.x),double(shape.halfExtents.y),double(shape.halfExtents.z));
    Vd xd[2][3];
    double maxCoord=hd.maxElement();
    for(PxU32 v=0;v<3;++v)
    {
        const auto id=mesh.vertices[3*c.feature->feature[side]+v];
        const auto& p=mesh.points[id];
        const PxVec3 pe=trial(side,id);
        xd[0][v]=qd.rotateInv(Vd(double(p.x),double(p.y),double(p.z))-cd);
        xd[1][v]=qd.rotateInv(Vd(double(pe.x),double(pe.y),double(pe.z))-cd);
        if(!xd[0][v].isFinite() || !xd[1][v].isFinite())return false;
        maxCoord=PxMax(maxCoord,PxMax(xd[0][v].abs().maxElement(),xd[1][v].abs().maxElement()));
    }
    const double r=double(radius);
    if(!PxIsFinite(maxCoord) || !PxIsFinite(r))return false;
    Vd u0,uMid,u1;double d0=0.0,dMid=0.0,d1=0.0;
    if(!avbdClosestBoxTriangleNormalDouble(xd[0],hd,u0,d0) ||
       !avbdClosestBoxTriangleNormalDouble(xd[1],hd,u1,d1))return false;
    const double startTol=64.0*double(std::numeric_limits<PxReal>::epsilon())*(maxCoord+r);
    if(d0<r-startTol)return false;
    const double floorRadius=PxMin(r,d0);
    const double eps64=64.0*std::numeric_limits<double>::epsilon()*(maxCoord+r);
    if(d1<floorRadius-eps64)return false;
    const Vd mid[3]={(xd[0][0]+xd[1][0])*0.5,(xd[0][1]+xd[1][1])*0.5,(xd[0][2]+xd[1][2])*0.5};
    if(!avbdClosestBoxTriangleNormalDouble(mid,hd,uMid,dMid) || dMid<floorRadius-eps64)return false;
    const auto support=[&](const Vd& u)
    {
        return u.abs().dot(hd)+floorRadius*u.magnitude();
    };
    const auto clearStatic=[&](const Vd& u)
    {
        const double b=support(u)-eps64;
        for(const auto& pose:xd)for(const auto& point:pose)
            if(!(u.dot(point)>=b))return false;
        return true;
    };
    if(clearStatic(uMid) || clearStatic(u1) || clearStatic(u0))return true;
    const auto certifySegment=[&](const Vd (&a)[3],const Vd& ua,const Vd (&b)[3],const Vd& ub)
    {
        const Vd uHalf=(ua+ub)*0.5;
        if(!(uHalf.magnitudeSquared()>1.0e-12))return false;
        const double b0=support(ua)-eps64;
        const double b1=support(uHalf)-eps64;
        const double b2=support(ub)-eps64;
        for(PxU32 v=0;v<3;++v)
        {
            const double c0v=ua.dot(a[v]);
            const double c1v=(ua.dot(b[v])+ub.dot(a[v]))*0.5;
            const double c2v=ub.dot(b[v]);
            if(!(c0v>=b0 && c1v>=b1 && c2v>=b2))return false;
        }
        return true;
    };
    return certifySegment(xd[0],u0,mid,uMid) && certifySegment(mid,uMid,xd[1],u1);
}

template<class Trial> PX_INLINE bool avbdTriangleSpherePath(const AvbdNodalContact& c,PxU32 side,
    const Trial& trial,const PxVec3& endCenter,AvbdNodalReal radius,PxU32* visits)
{
    using Vd=PxVec3T<double>;
    const auto world=[](const PxVec3& p){return Vd(double(p.x),double(p.y),double(p.z));};
    const auto& mesh=c.geometry->deformable[side]->state->mesh;
    const auto& shape=c.geometry->shapes[1-side];
    const Vd c0=world(shape.shapeToWorld.p),c1=world(endCenter);
    if((c.feature->vertexMask&(1u<<side))!=0)
    {
        const PxU32 id=c.feature->feature[side];
        const auto& p=mesh.points[id];
        const Vd a=Vd(double(p.x),double(p.y),double(p.z))-c0;
        const Vd b=world(trial(side,id))-c1;
        if(!a.isFinite() || !b.isFinite())return false;
        if(visits)*visits+=2;
        const double maxCoord=PxMax(a.abs().maxElement(),b.abs().maxElement());
        const double r=double(radius);
        if(!PxIsFinite(maxCoord) || !PxIsFinite(r) || r<0.0)return false;
        const double d0=a.magnitude(),d1=b.magnitude();
        const double startTol=64.0*double(std::numeric_limits<PxReal>::epsilon())*(maxCoord+r);
        if(!PxIsFinite(d0) || !PxIsFinite(d1) || !(d0>0.0) || !(d1>0.0) || d0<r-startTol)return false;
        const double floorRadius=PxMin(r,d0);
        const double eps64=64.0*std::numeric_limits<double>::epsilon()*(maxCoord+r);
        if(d1<floorRadius-eps64)return false;
        const Vd ab=b-a;
        const double ab2=ab.magnitudeSquared();
        const double tStar=ab2>0.0?PxClamp(-a.dot(ab)/ab2,0.0,1.0):0.0;
        const double dMin=(a+ab*tStar).magnitude();
        return PxIsFinite(dMin) && dMin>=floorRadius-eps64;
    }
    Vd x[2][3];
    for(PxU32 v=0;v<3;++v)
    {
        const auto id=mesh.vertices[3*c.feature->feature[side]+v];
        const auto& p=mesh.points[id];
        x[0][v]=Vd(double(p.x),double(p.y),double(p.z))-c0;
        x[1][v]=world(trial(side,id))-c1;
        if(!x[0][v].isFinite() || !x[1][v].isFinite())return false;
    }
    if(visits)*visits+=6;
    double maxCoord=0.0;
    for(const auto& pose:x)for(const auto& point:pose)
        maxCoord=PxMax(maxCoord,point.abs().maxElement());
    const double r=double(radius);
    if(!PxIsFinite(maxCoord) || !PxIsFinite(r) || r<0.0)return false;
    const Vd p0=avbdClosestPtOriginTriangleDouble(x[0][0],x[0][1],x[0][2]);
    const Vd p1=avbdClosestPtOriginTriangleDouble(x[1][0],x[1][1],x[1][2]);
    const double d0=p0.magnitude(),d1=p1.magnitude();
    const double startTol=64.0*double(std::numeric_limits<PxReal>::epsilon())*(maxCoord+r);
    if(!PxIsFinite(d0) || !PxIsFinite(d1) || !(d0>0.0) || !(d1>0.0) || d0<r-startTol)
        return false;
    const double floorRadius=PxMin(r,d0);
    const double eps64=64.0*std::numeric_limits<double>::epsilon()*(maxCoord+r);
    if(d1<floorRadius-eps64)
        return false;
    const auto clear=[&](const Vd& direction)
    {
        const double mag=direction.magnitude();
        if(!PxIsFinite(mag) || !(mag>0.0))return false;
        const double bound=(floorRadius-eps64)*mag;
        for(const auto& pose:x)for(const auto& point:pose)
            if(!(direction.dot(point)>=bound))return false;
        return true;
    };
    const Vd mid[3]={(x[0][0]+x[1][0])*0.5,(x[0][1]+x[1][1])*0.5,(x[0][2]+x[1][2])*0.5};
    const Vd pMid=avbdClosestPtOriginTriangleDouble(mid[0],mid[1],mid[2]);
    const double dMid=pMid.magnitude();
    if(!PxIsFinite(dMid) || !(dMid>0.0) || dMid<floorRadius-eps64)
        return false;
    if(clear(pMid) || clear(p1) || clear(p0))
        return true;
    const auto certifySegment=[&](const Vd (&a)[3],const Vd& ua,const Vd (&b)[3],const Vd& ub)
    {
        const Vd uHalf=(ua+ub)*0.5;
        const double b0=floorRadius-eps64;
        const double b1=floorRadius*uHalf.magnitude()-eps64;
        const double b2=floorRadius-eps64;
        for(PxU32 v=0;v<3;++v)
        {
            const double c0v=ua.dot(a[v]);
            const double c1v=(ua.dot(b[v])+ub.dot(a[v]))*0.5;
            const double c2v=ub.dot(b[v]);
            if(!(c0v>=b0 && c1v>=b1 && c2v>=b2))return false;
        }
        return true;
    };
    const Vd u0=p0/d0,uMid=pMid/dMid,u1=p1/d1;
    return certifySegment(x[0],u0,mid,uMid) && certifySegment(mid,uMid,x[1],u1);
}

// Borrow the native NP arrays in place. Device inputs can supply the same
// corner and pose accessors from indexed buffers.
template<class Trial,class Bodies> struct AvbdHostFeaturePath
{
    const AvbdNodalContact& c;
    const Trial& trial;
    const Bodies& bodies;
    const PxsContactShapeGeometry& shape(PxU32 s) const {return c.geometry->shapes[s];}
    PxVec3 rigidVertex(PxU32 s,PxU32 i) const {return avbdNodalRigidVertex(shape(s),i);}
    bool soft(PxU32 s) const {return c.geometry->deformable[s]!=NULL;}
    PxU32 movingSide() const
    {
        for(PxU32 s=0;s<2;++s)if(!soft(s) && c.first[s]!=PX_MAX_U32)return s;
        return 2;
    }
    auto endPose(PxU32 s) const -> decltype(bodies[c.first[s]]) {return bodies[c.first[s]];}
    PxReal radius() const {return c.restDistance+shape(0).radius+shape(1).radius;}
    PxVec3 normal() const {return c.feature->normal;}
    PxVec3 origin() const {return c.feature->point[0];}
    PxU32 vertexMask() const {return c.feature->vertexMask;}
    PxU32 meshArity(PxU32 s) const {return c.geometry->deformable[s]->state->mesh.arity;}
    PxU32 simulationArity(PxU32 s) const {return c.geometry->deformable[s]->simulation.arity;}
    PxU32 count(PxU32 s) const
    {
        return soft(s)?((vertexMask()&(1u<<s))?1u:meshArity(s)):PxMax(1u,shape(s).count);
    }
    PxU32 vertex(PxU32 s,PxU32 i) const
    {
        const PxU32 feature=c.feature->feature[s];
        if(vertexMask()&(1u<<s))return feature;
        const auto& mesh=c.geometry->deformable[s]->state->mesh;
        return mesh.vertices[mesh.arity*feature+i];
    }
    AvbdNodalVec3 startPoint(PxU32 s,PxU32 i) const
    {
        const auto& p=c.geometry->deformable[s]->state->mesh.points[vertex(s,i)];
        return AvbdNodalVec3(p.x,p.y,p.z);
    }
    PxVec3 endPoint(PxU32 s,PxU32 i) const {return trial(s,vertex(s,i));}
};

template<class Node,class Bodies> PX_INLINE bool avbdNodalContactPath(const AvbdNodalContact& c,
    const Node& node,const Bodies& bodies,PxU32* visits=NULL)
{
    const auto trial=[&](PxU32 side,PxU32 id){return avbdNodalCollisionPoint(c,side,id,node);};
    if(c.projection==AvbdNodalContact::TrianglePair)
    {
        AvbdTrianglePoints end;
        if(visits)*visits+=6;
        if(!avbdReadTriangles(c,trial,end))return false;
        if(avbdTriangleOrder(end,c.axis,c.range.projectedRadius)==1)return true;
    }
    else if(c.projection>=AvbdNodalContact::StaticSide0)
    {
        AvbdNodalReal gap;
        const PxU32 side=c.projection==AvbdNodalContact::StaticSide1?1u:0u;
        if(avbdFixedSupportGap(c,side,trial,gap,visits) && gap>=c.range.startFloor)return true;
    }
    if(c.projection==AvbdNodalContact::SeparatedTets)
    {
        if(visits)*visits+=8;
        return avbdTetsSeparated(c,[&](PxU32 s,PxU32 v){return avbdNodalCollisionPoint(c,s,v,node);});
    }
    const AvbdHostFeaturePath<decltype(trial),Bodies> feature={c,trial,bodies};
    if(!(feature.soft(0) && feature.soft(1)))
    {
        const PxU32 soft=feature.soft(0)?0u:1u,rigid=1u-soft;
        if(feature.shape(rigid).kind==PxsContactShapeGeometry::eSPHERE)
        {
            const PxVec3 endCenter=c.first[rigid]==PX_MAX_U32?feature.shape(rigid).shapeToWorld.p:
                (feature.endPose(rigid).p+feature.endPose(rigid).q.rotate(feature.shape(rigid).shapeToBody.p));
            if((feature.vertexMask()&(1u<<soft))!=0)
                return avbdTriangleSpherePath(c,soft,trial,endCenter,feature.radius(),visits);
            if(feature.meshArity(soft)==3 && !feature.vertexMask() &&
                avbdTriangleSpherePath(c,soft,trial,endCenter,feature.radius(),visits))
                return true;
        }
    }
    const auto alternative=[&]()
    {
        if(feature.soft(0) && feature.soft(1))return avbdTrianglePairPath(c,node,visits);
        const PxU32 soft=feature.soft(0)?0u:1u,rigid=1u-soft;
        if(feature.shape(rigid).kind==PxsContactShapeGeometry::eSPHERE)
        {
            const PxVec3 endCenter=c.first[rigid]==PX_MAX_U32?feature.shape(rigid).shapeToWorld.p:
                (feature.endPose(rigid).p+feature.endPose(rigid).q.rotate(feature.shape(rigid).shapeToBody.p));
            return avbdTriangleSpherePath(c,soft,trial,endCenter,feature.radius(),visits);
        }
        return avbdTriangleFixedBoxPath(c,soft,trial,feature.radius(),visits);
    };
    if(avbdFiniteFeaturePath(feature,alternative,visits,c.recoverOverlap,c.volumeBoxSide<2))return true;
    const PxU32 soft=feature.soft(0)?0u:1u;
    if(feature.shape(1-soft).kind!=PxsContactShapeGeometry::eCAPSULE ||
        feature.vertexMask() || feature.meshArity(soft)!=3)return false;
    // A bending triangle may leave the original DCD plane while still
    // separating both capsule tips throughout the entire rotation.
    const PxVec3 a=feature.endPoint(soft,0);
    PxVec3 axis=(feature.endPoint(soft,1)-a).cross(feature.endPoint(soft,2)-a);
    if(!(axis.normalize()>0))return false;
    if(axis.dot(feature.normal())<0)axis=-axis;
    return avbdFiniteFeaturePath(feature,alternative,visits,false,false,&axis);
}
} }
#endif
