// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Compact packed binary container for Slang Metal compute modules (MSL source
// or precompiled .metallib) + reflected constant-buffer parameter layouts
// across all 6 PhysXGpu modules.

#ifndef PXG_SLANG_METAL_PAK_H
#define PXG_SLANG_METAL_PAK_H

#include <stdint.h>

namespace physx
{

static constexpr uint32_t PXG_METAL_PAK_MAGIC = 0x4C544D50u; // 'PMTL'
static constexpr uint32_t PXG_METAL_PAK_VERSION = 1u;

enum PxgMetalBlobFormat : uint16_t
{
	PXG_METAL_BLOB_MSL = 0,       // UTF-8 Metal Shading Language source
	PXG_METAL_BLOB_METALLIB = 1   // Precompiled Metal library binary (.metallib)
};

enum PxgMetalTuFlag : uint16_t
{
	PXG_METAL_TU_USES_SIMDGROUP = 1u << 0
};

enum PxgMetalParamKind : uint8_t
{
	PXG_METAL_PARAM_USER = 0,
	PXG_METAL_PARAM_BLOCK_DIM_X = 1,
	PXG_METAL_PARAM_BLOCK_DIM_Y = 2,
	PXG_METAL_PARAM_GRID_DIM_X = 3,
	PXG_METAL_PARAM_GROUP_DIM_3 = 4
};

enum PxgMetalParamFlag : uint8_t
{
	PXG_METAL_FLAG_BOOL = 1u << 0
};

#pragma pack(push, 1)
struct PxgMetalPakHeader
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
	uint32_t blobDataOffset;
	uint32_t blobDataSize;
};

struct PxgMetalTuDesc
{
	uint32_t blobOffset; // relative to blobDataOffset
	uint32_t blobSize;
	uint16_t format;     // PxgMetalBlobFormat
	uint16_t flags;      // PxgMetalTuFlag
};

struct PxgMetalParamDesc
{
	uint16_t offset;
	uint16_t size;
	uint8_t kind;        // PxgMetalParamKind
	uint8_t flags;       // PxgMetalParamFlag
	uint16_t userIndex;
};

struct PxgMetalEntryDesc
{
	uint32_t nameOffset; // relative to stringsOffset
	uint16_t tuIndex;
	uint16_t paramBytes;
	uint16_t wgX;
	uint16_t wgY;
	uint16_t wgZ;
	uint16_t paramCount;
	uint32_t paramStart;
	uint16_t entryBufIndex; // [[buffer(N)]] slot for EntryPointParams (normalized to 0)
	uint16_t reserved;
};
#pragma pack(pop)

} // namespace physx

#endif // PXG_SLANG_METAL_PAK_H
