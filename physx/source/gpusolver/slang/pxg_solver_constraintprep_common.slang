// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the gpusolver constraint-prepare kernels.
// Entry names match PxgKernelNames.h so the host kernel wrangler can bind
// either module.

#include "pxg_solver_constraintprep.slang"
#include "pxg_solver_avbd_embedded.slang"
#include "pxg_solver_avbd_coupling.slang"
#include "pxg_solver_avbd_rigid.slang"
#include "pxg_solver_avbd_joints.slang"
#include "pxg_solver_avbd_featherstone.slang"
#include "pxg_solver_avbd_volume.slang"
#include "pxg_solver_avbd_surface.slang"
#include "pxg_solver_avbd_particle.slang"
