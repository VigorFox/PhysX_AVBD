// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Translation unit for the updateBodiesAndShapes.cu kernels.
//
// Kept separate from pxg_sc_common.slang so the rigid-body transform / bound /
// shape bookkeeping family compiles and gates on its own; the orchestrator
// merges the TUs at the end.

#include "pxg_sc_update_bodies.slang"
