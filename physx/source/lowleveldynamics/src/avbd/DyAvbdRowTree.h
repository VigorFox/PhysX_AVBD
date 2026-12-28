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

#ifndef DY_AVBD_ROW_TREE_H
#define DY_AVBD_ROW_TREE_H
#include "avbd/DyAvbdRowTiles.h"
#include "foundation/PxBitUtils.h"

namespace physx { namespace Dy {
// Leaves occupy [0,n). Level d pairs adjacent live entries, carrying an odd
// last entry forward. Only its index travels; there is no unary reduction.
struct AvbdRowTree
{
    PxU32 leaves;
    PX_CUDA_CALLABLE static PX_FORCE_INLINE PxU32 depth(PxU32 count)
    {
        if(count <= 1) return 0;
#if defined(__CUDA_ARCH__)
        return 32u - __clz(count - 1);
#else
        return 1u + PxHighestSetBitUnsafe(count - 1);
#endif
    }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 live(PxU32 level) const { return 1 + ((leaves - 1) >> level); }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 joins(PxU32 level) const { return live(level) / 2; }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 firstJoin(PxU32 level) const { return 2 * leaves - live(level); }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 child(PxU32 level, PxU32 ordinal) const
    {
        const PxU32 begin = ordinal << level;
        const PxU32 width = 1u << level;
        const PxU32 available = leaves - begin;
        const PxU32 height = available < width ? depth(available) : level;
        return height ? firstJoin(height - 1) + (begin >> height) : begin;
    }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 size() const { return 2 * leaves - 1; }
};
}}
#endif
