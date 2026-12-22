#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <cassert>
#ifdef AVBD_COMPACT_PHYSX
#include "foundation/PxArray.h"
#else
#include <vector>
#endif

namespace avbdDispatchLab {
#ifdef AVBD_COMPACT_PHYSX
template<class T>struct PrimalArray : physx::PxArray<T>
{
    using Base=physx::PxArray<T>;
    void growCap(physx::PxU32 need){if(need>this->capacity())this->reserve(physx::PxMax(need,this->capacity()*2u));}
    void push_back(const T& value){this->pushBack(value);}
    void resize(std::size_t count){assert(count<=0xffffffffu);growCap(physx::PxU32(count));Base::resize(physx::PxU32(count));}
    void resize(std::size_t count,const T& value){assert(count<=0xffffffffu);growCap(physx::PxU32(count));Base::resize(physx::PxU32(count),value);}
    void assign(std::size_t count,const T& value){this->clear();resize(count,value);}
};
#else
template<class T>using PrimalArray=std::vector<T>;
#endif
// Integer execution metadata only. No body state, row payload or copied read
// support. A source can enumerate the existing unified block/row CSR directly.
struct UnifiedScopePlan
{
    using U32=std::uint32_t;using U64=std::uint64_t;
    enum : U32 { None=~U32(0) };
    enum { ScopeLimit=65536,KeyLimit=8388608,EdgeLimit=8388608 };
    struct Graph
    {
        PrimalArray<U32> order,offsets,children,degree;
        U64 bytes() const {return U64(order.capacity()+offsets.capacity()+children.capacity()+degree.capacity())*sizeof(U32);}
    };
    struct Edge {U32 parent,child;};
    PrimalArray<U32> last,lastEpoch,keysSeen,parentsSeen,cursor;
    PrimalArray<Edge> edges;
    U32 keyEpoch=0,parentEpoch=0,stepEpoch=0;
    U64 keyVisits=0,uniqueKeys=0;
    bool valid=false;

    template<class Source> bool compile(Graph& out,const Source& source,U32 blocks,U32 rows,bool reverse)
    {
        valid=false;keyVisits=uniqueKeys=0;
        out.order.clear();out.offsets.clear();out.children.clear();out.degree.clear();edges.clear();
        const U64 keys=U64(blocks)+rows;
        const auto size=source.size();
        if(size>ScopeLimit || keys>KeyLimit)return false;
        const U32 n=U32(size);
        if(last.size()<keys){last.resize(std::size_t(keys),None);lastEpoch.resize(std::size_t(keys),0);}
        if(!++stepEpoch){std::fill(lastEpoch.begin(),lastEpoch.end(),0);++stepEpoch;}
        keysSeen.resize(std::size_t(keys),0);parentsSeen.resize(n,0);
        out.order.resize(n);out.degree.assign(n,0);
        bool sorted=true;
        U32 prevC=0;
        for(U32 i=0;i<n;++i)
        {
            out.order[i]=i;
            const U32 c=source.color(i);
            if(i && (reverse?prevC<c:prevC>c))sorted=false;
            prevC=c;
        }
        if(!sorted)std::sort(out.order.begin(),out.order.end(),[&](U32 a,U32 b){
            const U32 ca=source.color(a),cb=source.color(b);
            return ca==cb?a<b:(reverse?ca>cb:ca<cb);
        });
        bool ok=true;
        for(U32 s:out.order)
        {
            if(!++keyEpoch){std::fill(keysSeen.begin(),keysSeen.end(),0);++keyEpoch;}
            if(!++parentEpoch){std::fill(parentsSeen.begin(),parentsSeen.end(),0);++parentEpoch;}
            const auto visit=[&](U32 key)
            {
                ++keyVisits;if(key>=keys){ok=false;return;}
                if(keysSeen[key]==keyEpoch)return;
                keysSeen[key]=keyEpoch;++uniqueKeys;
                const U32 prior=(lastEpoch[key]==stepEpoch)?last[key]:None;
                if(prior!=None && parentsSeen[prior]!=parentEpoch)
                {
                    if(source.color(prior)==source.color(s) || edges.size()>=EdgeLimit){ok=false;return;}
                    parentsSeen[prior]=parentEpoch;edges.push_back({prior,s});++out.degree[s];
                }
                lastEpoch[key]=stepEpoch;last[key]=s;
            };
            source.writes(s,[&](U32 b){if(b>=blocks)ok=false;else visit(b);});
            source.rows(s,[&](U32 r){if(r>=rows)ok=false;else visit(blocks+r);});
            if(!ok)return false;
        }
        out.offsets.assign(std::size_t(n)+1,0);
        for(const auto& e:edges)++out.offsets[e.parent+1];
        for(U32 i=1;i<out.offsets.size();++i)out.offsets[i]+=out.offsets[i-1];
        cursor=out.offsets;out.children.resize(edges.size());
        for(const auto& e:edges)out.children[cursor[e.parent]++]=e.child;
        valid=true;return true;
    }
    template<class Source> bool compileReverseFromForward(Graph& rev,const Graph& fwd,const Source& source)
    {
        const U32 n=U32(fwd.order.size());
        rev.order.resize(n);
        U32 dst=0;
        for(U32 end=n;end>0;)
        {
            const U32 c=source.color(fwd.order[end-1]);
            U32 start=end-1;
            while(start>0 && source.color(fwd.order[start-1])==c)--start;
            for(U32 j=start;j<end;++j)rev.order[dst++]=fwd.order[j];
            end=start;
        }
        rev.degree.assign(n,0);
        rev.offsets.assign(std::size_t(n)+1,0);
        for(const auto& e:edges){++rev.degree[e.parent];++rev.offsets[e.child+1];}
        for(U32 i=1;i<rev.offsets.size();++i)rev.offsets[i]+=rev.offsets[i-1];
        cursor=rev.offsets;
        rev.children.resize(edges.size());
        for(const auto& e:edges)rev.children[cursor[e.child]++]=e.parent;
        return true;
    }
    U64 compilerBytes() const
    {return U64(last.capacity()+lastEpoch.capacity()+keysSeen.capacity()+parentsSeen.capacity()+cursor.capacity())*sizeof(U32)+U64(edges.capacity())*sizeof(Edge);}
};
}
