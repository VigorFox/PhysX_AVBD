// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the two `SparseSDFTexture` kernels
// (`evaluatePointDistancesSDFBatch`, `cloth_sdfMeshContactGenLaunch`).
//
// The device layers and the entry points live in `pxg_np_sdftex.slang`; this
// file only aggregates them so `slangc -entry X` can emit each one.

#ifndef PXG_NP_SDFTEX_COMMON_SLANG_H
#define PXG_NP_SDFTEX_COMMON_SLANG_H

#include "pxg_np_sdftex.slang"

#endif
