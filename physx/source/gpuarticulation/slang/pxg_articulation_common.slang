// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the gpuarticulation device kernels. Entry names
// match the CUDA reference so the host kernel wrangler can bind either module.
//
// Compile:
//   slangc pxg_articulation_common.slang -target cuda  <all -entry X -stage compute> -o out.cu
//   slangc pxg_articulation_common.slang -target spirv <all -entry X -stage compute> -o out.spv

#include "pxg_articulation.slang"
