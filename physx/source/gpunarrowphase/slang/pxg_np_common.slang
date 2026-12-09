// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Core translation unit for the gpunarrowphase device kernels. Entry names
// match PxgNpKernelIndices.h / PxgKernelIds so the host kernel wrangler can
// bind either module.
//
// The remaining families live in their own translation units so each can be
// gated independently and so the shared type mirrors are declared exactly
// once per TU:
//
//   pxg_np_bv32_common.slang          BV32 tree traversal midphase
//   pxg_np_convextri_common.slang     convex/triangle SAT + convexMesh/box/heightfield
//   pxg_np_deformable_common.slang    deformable closest-point + cloth midphase
//   pxg_np_gjk_common.slang           squawk GJK/EPA + convexCore
//   pxg_np_particle_common.slang      particle collision + SDF + soft-body midphase
//   pxg_np_sbprim_a_common.slang      soft-body primitive contact (GJK/EPA, particle, cloth-vert)
//   pxg_np_sbprim_b_common.slang      soft-body primitive contact (mesh, heightfield, cloth)
//   pxg_np_femclothprim_common.slang  FEM cloth primitive contact
//   pxg_np_pscvx_common.slang         particle-convex collision
//   pxg_np_tritri_common.slang        triangle-triangle collision + patch clustering
//   pxg_np_sdftex_common.slang        SDF texture sampling kernels
//
// Every file has its own include guard, so a consumer may include any of them
// individually.

#include "pxg_np_types.slang"
#include "pxg_np_sphere.slang"
#include "pxg_np_pairmanagement.slang"
#include "pxg_np_compress.slang"
#include "pxg_np_convexmesh.slang"
#include "pxg_np_trimesh.slang"
#include "pxg_np_correlate.slang"
#include "pxg_np_convexmidphase.slang"
