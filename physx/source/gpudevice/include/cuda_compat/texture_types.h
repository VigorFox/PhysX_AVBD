// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PX_CUDA_COMPAT_TEXTURE_TYPES_H
#define PX_CUDA_COMPAT_TEXTURE_TYPES_H

#ifndef __TEXTURE_TYPES_H__
#define __TEXTURE_TYPES_H__
#endif

#include "driver_types.h"

enum cudaTextureAddressMode
{
	cudaAddressModeWrap = 0,
	cudaAddressModeClamp = 1,
	cudaAddressModeMirror = 2,
	cudaAddressModeBorder = 3
};

enum cudaTextureFilterMode
{
	cudaFilterModePoint = 0,
	cudaFilterModeLinear = 1
};

enum cudaTextureReadMode
{
	cudaReadModeElementType = 0,
	cudaReadModeNormalizedFloat = 1
};

struct textureReference
{
	int normalized;
	enum cudaTextureFilterMode filterMode;
	enum cudaTextureAddressMode addressMode[3];
	struct cudaChannelFormatDesc channelDesc;
	int sRGB;
	unsigned int maxAnisotropy;
	enum cudaTextureFilterMode mipmapFilterMode;
	float mipmapLevelBias;
	float minMipmapLevelClamp;
	float maxMipmapLevelClamp;
	int disableTrilinearOptimization;
};

#endif // PX_CUDA_COMPAT_TEXTURE_TYPES_H
