#pragma once
#define AVBD_COMPACT_PHYSX
#include "UnifiedPrimalFlow.h"
#include "WideWorkView.h"
#include "task/PxTask.h"
namespace avbdDispatchLab {
template<class W,class R> struct UnifiedScopeSource
{
    const UnifiedPrimalShape& shape;W writesFn;R rowsFn;
    std::size_t size()const{return shape.scopes.size();}
    std::uint32_t color(std::uint32_t s)const{return shape.scopes[s].color;}
    template<class F>void writes(std::uint32_t s,const F& emit)const{writesFn(s,emit);}
    template<class F>void rows(std::uint32_t s,const F& emit)const{rowsFn(s,emit);}
};
template<class W,class R> UnifiedScopeSource<W,R> unifiedSource(const UnifiedPrimalShape& shape,W w,R r){return {shape,w,r};}
}
namespace physx { namespace Dy {
struct AvbdUnifiedPrimal : PxUserAllocated
{
    PX_NOCOPY(AvbdUnifiedPrimal)
    AvbdUnifiedPrimal() {}
    avbdDispatchLab::UnifiedScopePlan compiler;
    avbdDispatchLab::UnifiedScopePlan::Graph forward,reverse;
    avbdDispatchLab::UnifiedPrimalShape shape;
    avbdDispatchLab::UnifiedPrimalFlow flow;
    AvbdLocalWork work;
    avbdDispatchLab::PrimalArray<PxU32> rootForScope,firstTile;
    PxArray<PxBaseTask*> lanes;
    PxU64 compileTicks=0,started=0;
    bool available=false,active=false;
    ~AvbdUnifiedPrimal(){for(auto* lane:lanes)PX_DELETE(lane);}
};
} }
