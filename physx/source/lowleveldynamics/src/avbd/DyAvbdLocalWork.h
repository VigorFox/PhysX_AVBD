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

#ifndef DY_AVBD_LOCAL_WORK_H
#define DY_AVBD_LOCAL_WORK_H
#include "DyAvbdNonlinearBlock.h"
#include "DyAvbdNodalShell.h"
#include "DyAvbdRowTree.h"
#include "foundation/PxArray.h"
#include "foundation/PxAtomic.h"
#include "foundation/PxTransform.h"
#include "foundation/PxVec4.h"
#include "foundation/PxUserAllocated.h"
namespace physx { namespace Dy {
// Numerical scratch for one color, never a second pose/dual owner. The same
// leaf functions serve inline and dispatcher execution of a Rigid6 update.
struct AvbdLocalPartial
{
    AvbdNonlinearBlock model;
    double energy=0;
    bool scalar=true,valid=true;
    void merge(const AvbdLocalPartial& a,const AvbdLocalPartial& b,bool trial)
    {
        energy=a.energy+b.energy;scalar=a.scalar && b.scalar;valid=a.valid && b.valid;
        if(!trial)
        {
            for(PxU32 k=0;k<36;++k){model.K[k]=a.model.K[k]+b.model.K[k];model.M[k]=a.model.M[k]+b.model.M[k];}
            for(PxU32 k=0;k<6;++k)model.gradient[k]=a.model.gradient[k]+b.model.gradient[k];
        }
    }
};
// Additive local terms. The first leaf includes inertia. The block solves
// and checks its single candidate only after all leaf contributions arrive.
struct AvbdNodalAssembly
{
    AvbdNodalPlaneRange plane;
    AvbdNodalVec3 gradient=AvbdNodalVec3(0),polynomialGradient=AvbdNodalVec3(0),cubic=AvbdNodalVec3(0);
    AvbdNodalMat33 metric=AvbdNodalMat33(PxZero),polynomialMetric=AvbdNodalMat33(PxZero);
    AvbdNodalReal quartic=0,nonlinearEnergy=0;
    PxU32 leafOpenMask=0;
    PxReal leafOpenRadius=PX_MAX_REAL;
    PX_FORCE_INLINE bool decreases(const AvbdNodalVec3& accepted,AvbdNodalReal nextEnergy) const
    {
        const auto length2=accepted.magnitudeSquared();
        const auto change=accepted.dot(polynomialGradient+polynomialMetric*accepted*AvbdNodalReal(.5))+
            length2*(cubic.dot(accepted)+quartic*length2)+(nextEnergy-nonlinearEnergy);
        return gradient.dot(accepted)<0 && change<=AvbdNodalReal(1.e-4)*gradient.dot(accepted);
    }
    void add(const AvbdNodalAssembly& b)
    {
        plane.merge(b.plane);
        gradient+=b.gradient;metric+=b.metric;polynomialGradient+=b.polynomialGradient;
        polynomialMetric+=b.polynomialMetric;cubic+=b.cubic;quartic+=b.quartic;
        nonlinearEnergy+=b.nonlinearEnergy;
    }
};

struct AvbdNodalOpenChunks
{
    PxU8 anyMask=0;
    PxU32 mask[8];
    PxReal radius[8];
    PX_FORCE_INLINE void mark(PxU32 local,PxReal r)
    {
        const PxU32 c=local>>5,bit=local&31u;
        if(c>=8u)return;
        const PxU8 cbit=PxU8(1u<<c);
        if(!(anyMask&cbit)){anyMask|=cbit;mask[c]=0;radius[c]=r;}
        else radius[c]=PxMin(radius[c],r);
        mask[c]|=(1u<<bit);
    }
};

struct AvbdNodalEnergy
{
    AvbdNodalReal energy=0;
    bool valid=true;
    PxU8 excluded=0;
};
struct AvbdNodalTrial
{
    AvbdNodalVec3 direction=AvbdNodalVec3(0);
    PxVec3 original=PxVec3(0),candidate=PxVec3(0);
    AvbdNodalReal fraction=1;
    bool done=false;
};
struct AvbdLocalBlockState
{
    PxU32 body=0,root=0,search=0;
    PxTransform original=PxTransform(PxIdentity),candidate=PxTransform(PxIdentity);
    PxVec3 dp=PxVec3(0),dth=PxVec3(0),gradientLinear=PxVec3(0),gradientAngular=PxVec3(0);
    PxReal metric[6][6]={},fraction=1,result=0;
    double initialEnergy=0;
    bool scalar=true,initialFeasible=true,done=false;
};
struct AvbdLocalWork : PxUserAllocated {
    PX_NOCOPY(AvbdLocalWork)
public:
    AvbdLocalWork() {}
    enum { RowLimit=256, PrimalLeafRows=64, CpuJoinsPerTask=8, SearchLimit=16 };
    enum Phase { Assemble, ReduceAssembly, Direction, Trial, ReduceTrial, Accept };
    struct Node { PxU32 state,begin,end,left,right; };
    struct Root {
        PxU32 block,begin,base;
        AvbdRowTiles tiles;
    };
    // Multiple simultaneous roots share one compact prefix per level. The
    // prefixes depend solely on their leaf counts. Body IDs and live row
    // addresses are bound from this sweep, including on a reused color.
    struct Batch {
        PxArray<PxU32> counts,offsets;
        PxU64 bytes() const { return (PxU64(counts.capacity()) + offsets.capacity()) * sizeof(PxU32); }
        void prepare(const PxArray<Root>& roots,PxU32 levels) {
            bool same=counts.size()==roots.size();
            for(PxU32 i=0;same && i<roots.size();++i)same=counts[i]==roots[i].tiles.count;
            if(same)return;
            counts.resize(roots.size());
            for(PxU32 i=0;i<roots.size();++i)counts[i]=roots[i].tiles.count;
            offsets.resize((levels+1)*(counts.size()+1));
            for(PxU32 stage=0;stage<=levels;++stage) {
                PxU32* p=offsets.begin()+stage*(counts.size()+1);
                p[0]=0;
                for(PxU32 i=0;i<counts.size();++i)
                    p[i+1]=p[i]+(stage?AvbdRowTree{counts[i]}.joins(stage-1):counts[i]);
            }
        }
    };
    PxArray<Root> roots;
    PxArray<Batch> batches;
    PxU64 prefixBytes=0;
    const Batch* batch=NULL;
    PxArray<AvbdLocalBlockState> states;
    PxArray<AvbdLocalPartial> partials;
    PxArray<AvbdNodalAssembly> nodal;
    PxArray<AvbdNodalEnergy> nodalEnergy;
    PxArray<AvbdNodalTrial> nodalTrials;
    PxU32 cursor=0,level=0,search=0,nodes=0,leaves=0,levels=0;
    bool active=false;
    Phase phase=Assemble;
    void start() {
        cursor=level=search=nodes=leaves=levels=0;
        roots.clear();batch=NULL;phase=Assemble;
    }
    void add(PxU32 block,PxU32 begin,PxU32 end) {
        const AvbdRowTiles tiles(end-begin,PrimalLeafRows);
        roots.pushBack({block,begin,nodes,tiles});
        nodes+=AvbdRowTree{tiles.count}.size();leaves+=tiles.count;
        levels=PxMax(levels,AvbdRowTree::depth(tiles.count));
    }
    void prepare(PxU32 color,PxU32 colors) {
        active=true;
        if(roots.size()>1) {
            if(batches.size()<colors)
            {
                batches.resize(colors);
                prefixBytes=0;
                for(const auto& existing:batches)prefixBytes+=existing.bytes();
            }
            auto& entry=batches[color];
            const PxU64 previous=entry.bytes();
            entry.prepare(roots,levels);
            prefixBytes=prefixBytes-previous+entry.bytes();
            batch=&entry;
        }
        states.resize(roots.size());
        for(PxU32 i=0;i<roots.size();++i) {
            states[i]=AvbdLocalBlockState();
            states[i].body=roots[i].block;
            states[i].root=roots[i].base+AvbdRowTree{roots[i].tiles.count}.size()-1;
        }
    }
    PxU64 scratchBytes() const {
        return prefixBytes + PxU64(roots.capacity()) * sizeof(Root) + PxU64(batches.capacity()) * sizeof(Batch)
            + PxU64(partials.capacity()) * sizeof(AvbdLocalPartial) + PxU64(states.capacity()) * sizeof(AvbdLocalBlockState)
            + PxU64(nodal.capacity()) * sizeof(AvbdNodalAssembly) + PxU64(nodalEnergy.capacity()) * sizeof(AvbdNodalEnergy)
            + PxU64(nodalTrials.capacity()) * sizeof(AvbdNodalTrial);
    }
    bool leafPhase() const {return phase==Assemble || phase==Trial;}
    bool rootPhase() const {return phase==Direction || phase==Accept;}
    const PxU32* prefix() const {return batch->offsets.begin()+(leafPhase()?0:level+1)*(roots.size()+1);}
    PxU32 jobs() const {
        if(rootPhase())return roots.size();
        if(roots.size()==1)return leafPhase()?leaves:AvbdRowTree{leaves}.joins(level);
        return prefix()[roots.size()];
    }
    PxU32 cpuBatchLimit() const {
        return phase==ReduceAssembly || phase==ReduceTrial?
            PxU32(CpuJoinsPerTask):1u;
    }
    PxU32 owner(PxU32 job) const {
        if(rootPhase())return job;
        if(roots.size()==1)return 0;
        const PxU32* p=prefix();
        PxU32 lo=0,hi=roots.size();
        while(lo+1<hi) {
            const PxU32 mid=lo+(hi-lo)/2;
            if(p[mid]<=job)lo=mid;else hi=mid;
        }
        return lo;
    }
    Node locate(PxU32 job,PxU32& id) const {
        const PxU32 s=owner(job);
        const Root& r=roots[s];
        const PxU32 i=batch?job-prefix()[s]:job;
        if(leafPhase()) {
            id=r.base+i;
            return {s,r.begin+r.tiles.offset(i),r.begin+r.tiles.offset(i+1),0,0};
        }
        const AvbdRowTree tree={r.tiles.count};
        id=r.base+tree.firstJoin(level)+i;
        return {s,0,0,r.base+tree.child(level,2*i),r.base+tree.child(level,2*i+1)};
    }
};

struct AvbdIncidenceTree
{
    struct Root { PxU32 body, root; };
    PxArray<Root> states;
    PxArray<AvbdLocalWork::Node> nodes;
    PxArray<PxU32> leaves;

    void add(PxU32 block, PxU32 begin, PxU32 end)
    {
        PX_ASSERT(end > begin);
        const AvbdRowTiles tiles(end - begin, AvbdLocalWork::RowLimit);
        const AvbdRowTree shape = {tiles.count};
        const PxU32 owner = states.size(), base = nodes.size();
        states.pushBack({block, base + shape.size() - 1});
        for(PxU32 leaf = 0; leaf < tiles.count; ++leaf)
        {
            leaves.pushBack(nodes.size());
            nodes.pushBack({owner, begin + tiles.offset(leaf), begin + tiles.offset(leaf + 1), 0, 0});
        }
        for(PxU32 level = 0; level < shape.depth(tiles.count); ++level)
        {
            for(PxU32 join = 0; join < shape.joins(level); ++join)
                nodes.pushBack({owner, 0, 0, base + shape.child(level, 2 * join), base + shape.child(level, 2 * join + 1)});
        }
    }
};
// Rare over-valent support. Each leaf writes its own incident load. The last
// child at a binary join publishes the sum, with at most 32 ancestors.
struct AvbdWideNomination : PxUserAllocated
{
    AvbdIncidenceTree tree;
    PxArray<PxU32> parent;
    PxArray<PxI32> pending;
    PxArray<PxVec4> load;
    bool reduce(PxU32 id,PxVec4 value)
    {
        load[id]=value;
        while(parent[id]!=PX_MAX_U32)
        {
            id=parent[id];if(PxAtomicDecrement(&pending[id]))return false;
            const auto& join=tree.nodes[id];load[id]=load[join.left]+load[join.right];
            pending[id]=2; // Reuse after the phase join.
        }
        return true;
    }
    void prepare()
    {
        parent.resize(tree.nodes.size(),PX_MAX_U32);
        pending.resize(tree.nodes.size(),2);
        load.resize(tree.nodes.size());
        for(PxU32 id=0;id<tree.nodes.size();++id)
        {
            const auto& n=tree.nodes[id];
            if(n.left!=n.right)parent[n.left]=parent[n.right]=id;
        }
    }
};
} }
#endif
