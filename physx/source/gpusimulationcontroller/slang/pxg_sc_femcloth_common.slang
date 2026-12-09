// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the FEM-cloth device kernels. Kept separate from
// `pxg_sc_common.slang` so the two families can be compiled and A/B'd
// independently; the orchestrator merges the TUs at the end.

#include "pxg_sc_femcloth.slang"
