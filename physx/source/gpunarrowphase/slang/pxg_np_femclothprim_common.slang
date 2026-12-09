// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the femClothPrimitives device layer and the
// primitive-contact kernels that drive it. Kept separate from
// pxg_np_common.slang so the softbodyPrimitives cores can be ported in
// parallel; the orchestrator merges the translation units.

#include "pxg_np_femclothprim.slang"
