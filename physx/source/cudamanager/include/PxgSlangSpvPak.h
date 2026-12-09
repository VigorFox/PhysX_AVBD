// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Compact packed binary container for Slang SPIR-V compute modules +
// reflected push-constant parameter layouts across all 6 PhysXGpu modules.

#ifndef PXG_SLANG_SPV_PAK_H
#define PXG_SLANG_SPV_PAK_H

#include <stdint.h>

namespace physx
{

static constexpr uint32_t PXG_SPV_PAK_MAGIC = 0x56505350u; // 'PSPV'
static constexpr uint32_t PXG_SPV_PAK_VERSION = 1u;

enum PxgSpvParamKind : uint8_t
{
	PXG_SPV_PARAM_USER = 0,
	PXG_SPV_PARAM_BLOCK_DIM_X = 1,
	PXG_SPV_PARAM_BLOCK_DIM_Y = 2,
	PXG_SPV_PARAM_GRID_DIM_X = 3,
	PXG_SPV_PARAM_GROUP_DIM_3 = 4
};

enum PxgSpvParamFlag : uint8_t
{
	PXG_SPV_FLAG_BOOL = 1u << 0
};

#pragma pack(push, 1)
struct PxgSpvPakHeader
{
	uint32_t magic;
	uint32_t version;
	uint32_t tuCount;
	uint32_t entryCount;
	uint32_t paramCount;
	uint32_t tusOffset;
	uint32_t entriesOffset;
	uint32_t paramsOffset;
	uint32_t stringsOffset;
	uint32_t stringsSize;
	uint32_t spvDataOffset;
	uint32_t spvDataSize;
};

struct PxgSpvTuDesc
{
	uint32_t spvOffset; // relative to spvDataOffset
	uint32_t spvSize;
};

struct PxgSpvParamDesc
{
	uint16_t offset;
	uint16_t size;
	uint8_t kind;
	uint8_t flags;
	uint16_t userIndex;
};

struct PxgSpvEntryDesc
{
	uint32_t nameOffset; // relative to stringsOffset
	uint16_t tuIndex;
	uint16_t pushConstantBytes;
	uint16_t wgX;
	uint16_t wgY;
	uint16_t wgZ;
	uint16_t paramCount;
	uint32_t paramStart;
};
#pragma pack(pop)

} // namespace physx

#endif
