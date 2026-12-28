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

#ifndef DY_AVBD_BODY_INDEX_H
#define DY_AVBD_BODY_INDEX_H
#include "foundation/PxHashMap.h"
namespace physx { struct PxsBodyCore; namespace Dy {
// Packing-call scratch only. Rebuild from the current Host body list; do not
// retain identities across sleep/removal/reordering or publish physical state.
// Kernels consume the resulting dense block indices, not this CPU lookup.
class AvbdBodyIndex
{
    PxHashMap<const PxsBodyCore*,PxU32> mIndices;
public:
    template<class Bodies> void build(const Bodies& bodies)
    {
        mIndices.clear();
        for(PxU32 i=0;i<bodies.size();++i)if(bodies[i].core)insert(bodies[i].core,i);
    }
    void insert(const PxsBodyCore* core,PxU32 index)
    {if(core)mIndices.insert(core,index);} // Preserve the first matching entry.
    PxU32 find(const PxsBodyCore* core) const
    {const auto* entry=core?mIndices.find(core):NULL;return entry?entry->second:PX_MAX_U32;}
};
} }
#endif
