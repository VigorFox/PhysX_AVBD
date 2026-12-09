// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the bv32 traversal device layer and the
// midphase kernels that drive it. Kept separate from pxg_np_common.slang so
// the convex/triangle layer can be ported in parallel; the orchestrator merges
// the two translation units.

#include "pxg_np_bv32.slang"
