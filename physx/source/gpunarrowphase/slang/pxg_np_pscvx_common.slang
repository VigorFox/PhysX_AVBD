// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the particle/convex contact-generation kernels
// and the GJK/EPA device layer they drive. Kept separate from
// `pxg_np_common.slang` so the remaining narrowphase layers can be ported in
// parallel; the orchestrator merges the translation units.

#include "pxg_np_pscvx.slang"
