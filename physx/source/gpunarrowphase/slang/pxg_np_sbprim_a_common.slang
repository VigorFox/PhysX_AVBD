// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the soft-body primitive-contact kernels
// (`sb_primitiveContactGenLaunch`, `sb_psContactGenLaunch`,
// `sb_clothVertContactGenLaunch`).
//
// The device layer and the entry points live in pxg_np_sbprim_a.slang; this
// file only aggregates them so `slangc -entry X` can emit each one. Kept
// separate from pxg_np_common.slang so the remaining `softbodyPrimitives` /
// `femClothPrimitives` cores can be ported in parallel; the orchestrator
// merges the translation units at the end.

#ifndef PXG_NP_SBPRIM_A_COMMON_SLANG_H
#define PXG_NP_SBPRIM_A_COMMON_SLANG_H

#include "pxg_np_sbprim_a.slang"

#endif
