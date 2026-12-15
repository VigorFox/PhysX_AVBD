// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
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
