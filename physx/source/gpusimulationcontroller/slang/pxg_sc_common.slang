// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Core translation unit for the gpusimulationcontroller device kernels. Entry
// names match the reference `.cu` files so the host kernel wrangler can bind
// either module.
//
// The deformable families live in their own translation units so each can be
// gated independently and so the shared type mirrors are declared exactly
// once per TU:
//
//   pxg_sc_deformable_common.slang     PxgFEMCloth / PxgSoftBody / PxgParticleSystem mirrors
//   pxg_sc_femcloth_common.slang       FEMClothExternalSolve / FEMCloth / FEMClothConstraintPrep
//   pxg_sc_softbody_common.slang       softBodyGM / softBody
//   pxg_sc_update_bodies_common.slang  updateBodiesAndShapes
//
// Every file has its own include guard, so a consumer may include any of them
// individually.

#include "pxg_sc_algorithms.slang"
#include "pxg_sc_anisotropy.slang"
#include "pxg_sc_diffuse_particles.slang"
#include "pxg_sc_isosurface.slang"
#include "pxg_sc_particlesystem.slang"
#include "pxg_sc_rigid_delta_accum.slang"
#include "pxg_sc_sdf_construction.slang"
#include "pxg_sc_sparse_grid.slang"
#include "pxg_sc_update_transform.slang"
