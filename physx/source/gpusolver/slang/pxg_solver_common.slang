// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Core translation unit for the gpusolver device kernels. Entry names match
// PxgKernelNames.h so the host kernel wrangler can bind either module.
//
// The constraint-prepare family lives in `pxg_solver_constraintprep_common.slang`
// so it can be gated independently and so its solver mirrors are declared
// exactly once per TU.

#include "pxg_solver.slang"
