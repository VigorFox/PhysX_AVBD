#pragma once
#include "DyAvbdLocalWork.h"
namespace physx { namespace Dy {
// Borrowed slices of the ORIGINAL numerical buffers; no copy or extra owner.
struct AvbdLocalWorkView
{
    AvbdLocalWork::Phase phase;
    PxU32 level;
    const AvbdLocalWork::Root& root;
    AvbdLocalBlockState* states;
    AvbdLocalPartial* partials;
    AvbdNodalAssembly* nodal;
    AvbdNodalEnergy* nodalEnergy;
    AvbdNodalTrial* nodalTrials;
    AvbdLocalWorkView(AvbdLocalWork& w,PxU32 owner,PxU32 p,PxU32 l)
        :phase(AvbdLocalWork::Phase(p)),level(l),root(w.roots[owner]),states(w.states.begin()+owner),
         partials(w.partials.begin()),nodal(w.nodal.begin()),nodalEnergy(w.nodalEnergy.begin()),
         nodalTrials(w.nodalTrials.empty()?NULL:w.nodalTrials.begin()+owner){}
    AvbdLocalWork::Node locate(PxU32 job,PxU32& id) const
    {
        if(phase==AvbdLocalWork::Assemble || phase==AvbdLocalWork::Trial)
        {
            id=root.base+job;
            return {0,root.begin+root.tiles.offset(job),root.begin+root.tiles.offset(job+1),0,0};
        }
        const AvbdRowTree tree={root.tiles.count};id=root.base+tree.firstJoin(level)+job;
        return {0,0,0,root.base+tree.child(level,2*job),root.base+tree.child(level,2*job+1)};
    }
};
} }
