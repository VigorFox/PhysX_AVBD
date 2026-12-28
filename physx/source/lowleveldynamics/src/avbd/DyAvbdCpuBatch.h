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

#ifndef DY_AVBD_CPU_BATCH_H
#define DY_AVBD_CPU_BATCH_H
#include "foundation/PxSimpleTypes.h"
#include <algorithm>

namespace physx { namespace Dy {
// CPU dispatch geometry only. A pack never crosses a dependency wave; the
// Table still receives one bounded numerical tile per launch. No queue drain.
struct AvbdCpuBatch
{
    enum { TileWidth=32, TilesPerTask=32, TaskLimit=32 };
    PxU32 width=0,tasks=0,items=0,tiles=0;
    AvbdCpuBatch(PxU32 remaining=0,PxU32 workers=0)
    {
        if(!remaining)return;
        const PxU32 lanes=std::min(PxU32(TaskLimit),std::max(PxU32(1),workers));
        const PxU32 total=remaining/TileWidth+(remaining%TileWidth!=0);
        tasks=std::min(lanes,total);tiles=std::min(total,tasks*TilesPerTask);
        width=(tiles/tasks+(tiles%tasks!=0))*TileWidth;
        items=std::min(remaining,tiles*TileWidth);
    }
    PxU32 offset(PxU32 task) const
    {return !tasks || task>=tasks?items:(tiles/tasks*task+std::min(task,tiles%tasks))*TileWidth;}
};
} }
#endif
