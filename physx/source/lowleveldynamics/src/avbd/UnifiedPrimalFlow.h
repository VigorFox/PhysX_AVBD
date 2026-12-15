#pragma once
#include "UnifiedScopePlan.h"
#include <cassert>
#ifdef AVBD_COMPACT_PHYSX
#include "foundation/PxMutex.h"
#else
#include <mutex>
#endif

namespace avbdDispatchLab {
// Execution metadata only. The operator receives an original tile or an
// original local-work phase/job, and returns the original root's done flag.
struct UnifiedPrimalShape
{
    using U32=std::uint32_t;
    struct Scope {U32 kind,payload,color,leaves,first,root;};
    struct Node {U32 parent,left,right,level,job;};
    PrimalArray<Scope> scopes;
    PrimalArray<Node> nodes;
    template<class Tree> bool add(U32 kind,U32 payload,U32 color,U32 leaves,const Tree& tree)
    {
        const U32 none=UnifiedScopePlan::None;
        if(scopes.size()>=65536 || kind>2 || (kind && !leaves))return false;
        const std::uint64_t count=kind==2?std::uint64_t(leaves)*2-1:(kind==1?leaves:0);
        if(count+nodes.size()>1048576)return false;
        const U32 first=U32(nodes.size()),size=U32(count);
        scopes.push_back({kind,payload,color,leaves,first,kind==2?first+size-1:none});
        nodes.resize(first+size,{none,none,none,0,0});
        for(U32 i=0;i<leaves && kind;++i)nodes[first+i].job=i;
        if(kind==2)for(U32 level=0;level<tree.depth(leaves);++level)
            for(U32 job=0;job<tree.joins(level);++job)
            {
                const U32 id=first+tree.firstJoin(level)+job,a=first+tree.child(level,2*job),b=first+tree.child(level,2*job+1);
                assert(a<id && b<id && a!=b);nodes[id]={none,a,b,level,job};
                assert(nodes[a].parent==none && nodes[b].parent==none);nodes[a].parent=nodes[b].parent=id;
            }
        return true;
    }
};

class UnifiedPrimalFlow
{
public:
    using U32=std::uint32_t;using U64=std::uint64_t;
    enum Phase {Assemble,ReduceAssembly,Direction,Trial,ReduceTrial,Accept,Begin,Ordinary,SplitLeaf,SplitFinish,Release};
    enum Action {Retired,Requeue,Complete};
    struct Completion {bool accepted,rejected;explicit operator bool()const{return accepted;}};
    struct Item {U32 scope,node,phase,level,job,generation,slot;U64 token,epoch;};
private:
#ifdef AVBD_COMPACT_PHYSX
    using Mutex=physx::PxMutex;
#else
    using Mutex=std::mutex;
#endif
    struct Guard {Mutex& m;explicit Guard(Mutex& v):m(v){m.lock();}~Guard(){m.unlock();}};
    struct State {U32 dependencies=0,status=0,generation=0,phase=0,cursor=0,remaining=0,search=0,release=0;};
    struct Ledger {U64 token=0;U32 state=0;};
    struct Pending {U32 generation=0,count=0;};
    struct Entry {Item item;bool cursor=false;};
    Mutex mutex;
    const UnifiedPrimalShape* shape=nullptr;const UnifiedScopePlan::Graph* graph=nullptr;
    PrimalArray<State> states;PrimalArray<Pending> pending;
    PrimalArray<Ledger> ledger;PrimalArray<Entry> ring;
    U32 head=0,tail=0,size=0,ready=0,inflight=0,remainingScopes=0,lanes=0,gate=0,activeCount=0,queued=0;
    bool active[32]={},failed=false;U64 epoch=0,serial=0;
    U32 actionSlot(U32 s)const{return U32(shape->nodes.size())+s;}
    void push(const Entry& entry)
    {assert(size<ring.size());ring[tail]=entry;tail=(tail+1)%U32(ring.size());++size;peakRing=std::max(peakRing,size);}
    Item make(U32 s,U32 node,U32 phase,U32 slot)
    {
        const auto& st=states[s];const auto& n=node==UnifiedScopePlan::None?UnifiedPrimalShape::Node{}:shape->nodes[node];
        return {s,node,phase,n.level,n.job,st.generation,slot,++serial,epoch};
    }
    void enqueue(U32 s,U32 node,U32 phase)
    {
        const U32 slot=node==UnifiedScopePlan::None?actionSlot(s):node;
        auto item=make(s,node,phase,slot);auto& l=ledger[slot];assert(!l.state);l={item.token,1};push({item,false});++ready;
    }
    void leaves(U32 s,U32 phase)
    {
        auto& st=states[s];const auto& sc=shape->scopes[s];++st.generation;st.phase=phase;st.cursor=0;st.remaining=sc.leaves;
        // One cursor entry exposes all original bounded leaf jobs lazily.
        Item item={};item.scope=s;push({item,true});ready+=sc.leaves;
    }
    void activate(U32 s)
    {
        auto& st=states[s];assert(!st.dependencies && !st.status);st.status=1;
        const auto& sc=shape->scopes[s];
        if(sc.kind==0){st.generation=1;enqueue(s,UnifiedScopePlan::None,Ordinary);}
        else if(sc.kind==1)leaves(s,SplitLeaf);
        else enqueue(s,UnifiedScopePlan::None,Begin);
    }
    void release(U32 s)
    {
        auto& st=states[s];const U32 stop=std::min(graph->offsets[s+1],st.release+64);
        for(;st.release<stop;++st.release)
        {const U32 child=graph->children[st.release];assert(states[child].dependencies);if(!--states[child].dependencies)activate(child);}
        if(st.release<graph->offsets[s+1])enqueue(s,UnifiedScopePlan::None,Release);
    }
    void completeScope(U32 s)
    {
        auto& st=states[s];assert(st.status==1 && remainingScopes);st.status=2;--remainingScopes;++completedScopes;
        st.release=graph->offsets[s];release(s);
    }
    void abortReady()
    {
        failed=true;head=tail=size=ready=remainingScopes=0;
        for(auto& l:ledger)if(l.state==1)l.state=0;
    }
    void completed()
    {assert(!gate && !activeCount && !queued && !size && !ready && !inflight && !remainingScopes);}
    U32 reserveLocked(U32 out[32],bool retain)
    {
        const U32 debt=queued+U32(retain);U32 quota=ready>debt?ready-debt:0,count=0;
        for(U32 i=0;i<lanes && quota;++i)if(!active[i])
        {active[i]=true;++activeCount;++queued;++gate;out[count++]=i;--quota;}
        peakActive=std::max(peakActive,activeCount);return count;
    }
    bool popLocked(Item& item)
    {
        if(!ready){++empty;return false;}assert(size && !failed);
        Entry entry=ring[head];head=(head+1)%U32(ring.size());--size;--ready;
        if(entry.cursor)
        {
            const U32 s=entry.item.scope;auto& st=states[s];const auto& sc=shape->scopes[s];assert(st.cursor<sc.leaves);
            const U32 node=sc.first+st.cursor++;item=make(s,node,st.phase,node);auto& l=ledger[node];assert(!l.state);l={item.token,2};
            if(st.cursor<sc.leaves)push(entry);
        }
        else
        {item=entry.item;auto& l=ledger[item.slot];assert(l.state==1 && l.token==item.token);l.state=2;}
        ++inflight;++physical;++phaseJobs[item.phase];return true;
    }
    Completion finishLocked(const Item& item,bool done,bool abort)
    {
        if(item.epoch!=epoch || item.slot>=ledger.size())return {false,failed};
        auto& l=ledger[item.slot];if(l.state!=2 || l.token!=item.token)return {false,failed};
        l.state=0;assert(inflight);--inflight;
        if(abort && !failed)abortReady();if(failed)return {true,true};
        auto& st=states[item.scope];assert(item.generation==st.generation);
        if(item.phase==Ordinary || item.phase==SplitFinish)completeScope(item.scope);
        else if(item.phase==Release)release(item.scope);
        else if(item.phase==Begin)leaves(item.scope,Assemble);
        else if(item.phase==SplitLeaf)
        {assert(st.remaining);if(!--st.remaining)enqueue(item.scope,UnifiedScopePlan::None,SplitFinish);}
        else if(item.phase==Direction || item.phase==Accept)
        {
            if(done)completeScope(item.scope);
            else if(item.phase==Accept && ++st.search>=16)abortReady();
            else leaves(item.scope,Trial);
        }
        else
        {
            const auto& n=shape->nodes[item.node];
            if(n.parent==UnifiedScopePlan::None)
            {assert(item.node==shape->scopes[item.scope].root);enqueue(item.scope,UnifiedScopePlan::None,item.phase==Assemble || item.phase==ReduceAssembly?Direction:Accept);}
            else
            {
                auto& p=pending[n.parent];if(p.generation!=st.generation){p.generation=st.generation;p.count=2;}
                assert(p.count);if(!--p.count)enqueue(item.scope,n.parent,item.phase==Assemble || item.phase==ReduceAssembly?ReduceAssembly:ReduceTrial);
            }
        }
        return {true,failed};
    }
public:
    U32 callbacks=0,physical=0,completedScopes=0,peakActive=0,peakRing=0,empty=0,phaseJobs[11]={};
    void begin(const UnifiedPrimalShape& program,const UnifiedScopePlan::Graph& g,U32 workers)
    {
        Guard hold(mutex);assert(!gate && !activeCount && !inflight && workers && workers<=32);
        assert(program.scopes.size()==g.degree.size() && g.offsets.size()==g.degree.size()+1);
        shape=&program;graph=&g;lanes=workers;gate=1;head=tail=size=ready=inflight=0;queued=0;failed=false;++epoch;
        remainingScopes=U32(program.scopes.size());states.assign(program.scopes.size(),State());pending.assign(program.nodes.size(),Pending());
        ledger.assign(program.nodes.size()+program.scopes.size(),Ledger());ring.resize(ledger.size()+1);
        callbacks=physical=completedScopes=peakActive=peakRing=empty=0;for(auto& n:phaseJobs)n=0;
        for(U32 i=0;i<states.size();++i)states[i].dependencies=g.degree[i];
        for(U32 s:g.order)if(!states[s].dependencies)activate(s);
    }
    bool reserveInline()
    {
        Guard hold(mutex);if(!ready)return false;assert(!active[0]);active[0]=true;++activeCount;++queued;++gate;peakActive=1;return true;
    }
    U32 reserve(U32 out[32],bool retain=false)
    {
        Guard hold(mutex);return reserveLocked(out,retain);
    }
    void entered(){Guard hold(mutex);assert(queued);--queued;++callbacks;}
    bool take(Item& item)
    {
        Guard hold(mutex);return popLocked(item);
    }
    Completion finish(const Item& item,bool done,bool abort)
    {
        Guard hold(mutex);return finishLocked(item,done,abort);
    }
    bool enterAndTake(Item& item,U32 out[32],U32& wakeCount)
    {
        Guard hold(mutex);assert(queued);--queued;++callbacks;
        const bool ok=popLocked(item);
        wakeCount=ok?reserveLocked(out,false):0;
        return ok;
    }
    Completion finishAndNext(const Item& doneItem,bool done,bool abort,bool wantNext,Item& nextItem,bool& haveNext,U32 out[32],U32& wakeCount)
    {
        Guard hold(mutex);
        const Completion c=finishLocked(doneItem,done,abort);
        haveNext=false;wakeCount=0;
        if(c && !c.rejected)
        {
            if(wantNext && ready)haveNext=popLocked(nextItem);
            wakeCount=reserveLocked(out,false);
        }
        return c;
    }
    Action retire(U32 slot)
    {
        Guard hold(mutex);assert(active[slot] && activeCount && gate);
        if(ready>queued){++queued;return Requeue;}
        active[slot]=false;--activeCount;if(--gate)return Retired;completed();return Complete;
    }
    void enterControl(){Guard hold(mutex);assert(gate);++gate;}
    bool leaveControl(){Guard hold(mutex);assert(gate);if(--gate)return false;completed();return true;}
    bool rejected(){Guard hold(mutex);return failed;}
    U64 metadataBytes()const
    {return states.capacity()*sizeof(State)+pending.capacity()*sizeof(Pending)+ledger.capacity()*sizeof(Ledger)+ring.capacity()*sizeof(Entry);}
};
}
