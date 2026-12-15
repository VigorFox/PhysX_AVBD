// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_ROW_TILES_H
#define DY_AVBD_ROW_TILES_H
#include "foundation/PxSimpleTypes.h"

namespace physx { namespace Dy {
// Relative boundaries in a contiguous CSR range. A device work group can
// locate its rows by tile index, independently of host dispatcher width.
struct AvbdRowTiles
{
    PxU32 count, width, extra;

    PX_CUDA_CALLABLE explicit AvbdRowTiles(PxU32 rows, PxU32 maxWidth)
        : count(rows ? 1 + (rows - 1) / maxWidth : 0),
          width(count ? rows / count : 0), extra(count ? rows % count : 0) {}

    PX_CUDA_CALLABLE PxU32 offset(PxU32 tile) const
    {
        return tile * width + (tile < extra ? tile : extra);
    }
};
} }
#endif
