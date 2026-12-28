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

#ifndef DY_AVBD_CONTACT_WARM_INDEX_H
#define DY_AVBD_CONTACT_WARM_INDEX_H
#include "foundation/PxArray.h"
#include "foundation/PxHashMap.h"

namespace physx { namespace Dy {
// Transient lookup into the one existing history. No copied force or new
// identity: matching already requires the same Host contact manager pointer.
struct AvbdContactWarmIndex
{
    PxHashMap<const void*,PxU32> heads;
    PxArray<PxU32> next;
    AvbdContactWarmIndex() = default;
    template<class History> explicit AvbdContactWarmIndex(const History& previous) { build(previous); }
    template<class History> void build(const History& previous)
    {
        next.resize(previous.size(),PX_MAX_U32);
        for(PxU32 end=previous.size();end>0;--end)
        {
            const PxU32 i=end-1;const void* key=previous[i].cm;
            const auto* found=heads.find(key);
            if(found)next[i]=found->second;
            heads[key]=i;
        }
    }
    // Update only manager lists whose row indices changed. Endpoints and
    // witnesses are still verified by the narrow-phase matcher at every step.
    template<class History> void update(const History& previous)
    {
        const PxU32 old = keys.size(), count = previous.size(), extent = PxMax(old,count);
        if(count > old)
        {
            keys.resize(count,NULL);
            next.resize(count,PX_MAX_U32);
            before.resize(count,PX_MAX_U32);
        }
        for(PxU32 end=extent; end>0; --end)
        {
            const PxU32 i=end-1;
            const void* key=i<count ? previous[i].cm : NULL;
            if(keys[i]==key) continue;
            if(keys[i])
            {
                if(before[i]!=PX_MAX_U32) next[before[i]]=next[i];
                else if(next[i]!=PX_MAX_U32) heads[keys[i]]=next[i];
                else heads.erase(keys[i]);
                if(next[i]!=PX_MAX_U32) before[next[i]]=before[i];
            }
            keys[i]=key;
            if(key)
            {
                next[i]=first(key);
                before[i]=PX_MAX_U32;
                if(next[i]!=PX_MAX_U32) before[next[i]]=i;
                heads[key]=i;
            }
        }
        keys.resize(count); next.resize(count); before.resize(count);
    }
    PxU32 first(const void* key, PxU32 hint) const
    {
        return hint<keys.size() && keys[hint]==key && before[hint]==PX_MAX_U32 ? hint : first(key);
    }
    PxU32 first(const void* key) const
    {const auto* found=heads.find(key);return found?found->second:PX_MAX_U32;}
private:
    PxArray<const void*> keys;
    PxArray<PxU32> before;
};
} }
#endif
