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

#ifndef DY_AVBD_COLOR_TASKS_H
#define DY_AVBD_COLOR_TASKS_H
#include "DyAvbdLocalWork.h"
#include "DyAvbdNodalShell.h"
#include "UnifiedPrimalState.h"

namespace physx { namespace Dy {
struct AvbdColorTasks : PxUserAllocated
{
    PX_NOCOPY(AvbdColorTasks)
public:
    AvbdColorTasks() {}
    enum { LeafRows=16 };
    struct Tile
    {
        PxU32 begin,end,split,partial;
        PxU32 blocks,rows;
    };
    struct Split
    {
        PxU32 block,first,count;
        volatile PxI32 remaining;
    };
    struct Wave
    {
        PxU32 first,count,blocks,maxBlocks,maxRows,splitBlocks,leaves;
    };
    PxArray<Tile> tiles;
    PxArray<Wave> waves;
    PxArray<PxU32> offsets,wideOffsets,wideBlocks;
    PxArray<Split> splits;
    PxArray<AvbdNodalAssembly> nodal;
    PxArray<AvbdLocalPartial> rigid;
    // Incidence tiles address spans, not row IDs. Equal shape and quotas
    // suffice even when the actual material or contact row IDs have changed.
    PxArray<PxU32> incidenceOffsets,incidenceShape;
    PxU32 workers=0,firstTile=0,lanes=0,tileCount=0;
    volatile PxI32 nextTile=0;
    AvbdUnifiedPrimal* unified=NULL;
    PxU32 materialCompileCursor=0;
    bool materialCompiling=false;
    bool materialSchedulePending=false;
    ~AvbdColorTasks() { PX_DELETE(unified); }
    void clear()
    {
        if(unified)
        {
            PX_ASSERT(!unified->active);
            unified->available = false;
        }
        materialCompiling = false;
        materialSchedulePending = false;
        materialCompileCursor = 0;
        offsets.clear();
        wideOffsets.clear();
        wideBlocks.clear();
        tiles.clear();
        waves.clear();
        splits.clear();
        nodal.clear();
        rigid.clear();
        incidenceOffsets.clear();
        incidenceShape.clear();
    }
};
} }
#endif
