// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// 32-bit mirrors of the shared GPU layouts for the WebGPU (WGSL) target.
//
// WGSL has no 8- or 16-bit integers, so `pxg_runtime.slang` widens
// uint8_t/uint16_t to 32 bits for that target. Any struct the host writes into
// the arena must therefore be converted to the widened layout, or the kernel
// reads every field after the first narrow member from the wrong offset.
//
// CUDA and SPIR-V keep the packed layout; the conversion is a no-op there.

#ifndef PXG_WGSL_MIRROR_H
#define PXG_WGSL_MIRROR_H

#include "foundation/PxSimpleTypes.h"
#include "foundation/PxVec3.h"
#include "foundation/PxVec4.h"
#include "foundation/PxQuat.h"
#include "foundation/PxTransform.h"
#include "PxNodeIndex.h"
#include "PxgSolverBody.h"
#include "PxgAggregate.h"

namespace physx
{

// PxgSolverExtBody2 with PxU16 linkIndex/isKinematic widened to 32 bits.
// Field order matches the Slang mirror in gpusolver/slang/pxg_solver.slang.
struct PxgSolverExtBody2Wgsl
{
	PxSpatialMatrix mSpatialResponse;
	Cm::UnAlignedSpatialVector velocity;
	PxTransform body2World;
	PxReal penBiasClamp;
	PxReal maxImpulse;
	PxU32 linkIndex;
	PxU32 isKinematic;
	PxU32 bodyIndex;
	PxNodeIndex islandNodeIndex;
	PxReal cfm;
	PxReal offsetSlop;
};

// The widened mirror is larger than the packed struct because two PxU16 members
// widened by two bytes each to match the 32-bit-aligned WGSL struct layout.

inline void toWgslMirror(const PxgSolverExtBody2& src, PxgSolverExtBody2Wgsl& dst)
{
	dst.mSpatialResponse = src.mSpatialResponse;
	dst.velocity = src.velocity;
	dst.body2World = src.body2World;
	dst.penBiasClamp = src.penBiasClamp;
	dst.maxImpulse = src.maxImpulse;
	dst.linkIndex = src.linkIndex;
	dst.isKinematic = src.isKinematic;
	dst.bodyIndex = src.bodyIndex;
	dst.islandNodeIndex = src.islandNodeIndex;
	dst.cfm = src.cfm;
	dst.offsetSlop = src.offsetSlop;
}

inline void fromWgslMirror(const PxgSolverExtBody2Wgsl& src, PxgSolverExtBody2& dst)
{
	dst.mSpatialResponse = src.mSpatialResponse;
	dst.velocity = src.velocity;
	dst.body2World = src.body2World;
	dst.penBiasClamp = src.penBiasClamp;
	dst.maxImpulse = src.maxImpulse;
	dst.linkIndex = PxU16(src.linkIndex);
	dst.isKinematic = PxU16(src.isKinematic);
	dst.bodyIndex = src.bodyIndex;
	dst.islandNodeIndex = src.islandNodeIndex;
	dst.cfm = src.cfm;
	dst.offsetSlop = src.offsetSlop;
}

// ---------------------------------------------------------------------------
// PxgAggregate / PxgAggregatePair (gpubroadphase).
//
// Both end in `bool`/`PxU16` members, which the WGSL mirror widens to 32 bits.
// PxgAggregate keeps its 136-byte size because the trailing padding absorbs the
// growth; PxgAggregatePair grows from 12 to 20 bytes.

struct PxgSapBox1DWgsl
{
	PxU32 mMinMax[2];
};

struct PxgAggregateWgsl
{
	PxU32* updateBoundIndices;
	PxU32* boundIndices[2];
	PxU32* sortedProjections[2];
	PxU32* sortedHandles[2];
	PxgSapBox1DWgsl* sapBox1D[2];
	PxU32* startMasks[2];
	PxU32* comparisons[2];
	PxU32 prevComparisons;
	PxU32 prevSize;
	PxU32 mIndex;
	PxU32 size;
	PxU32 filterHint;
	PxU32 mEnvID;
	PxU32 isNew;
};

struct PxgAggregatePairWgsl
{
	PxU32 actorHandle0;
	PxU32 actorHandle1;
	PxU32 isNew;
	PxU32 isDead;
	PxU32 pad;
};

inline void toWgslMirror(const PxgAggregate& src, PxgAggregateWgsl& dst)
{
	dst.updateBoundIndices = reinterpret_cast<PxU32*>(src.updateBoundIndices);
	for (PxU32 i = 0; i < 2; ++i)
	{
		dst.boundIndices[i] = reinterpret_cast<PxU32*>(src.boundIndices[i]);
		dst.sortedProjections[i] = reinterpret_cast<PxU32*>(src.sortedProjections[i]);
		dst.sortedHandles[i] = reinterpret_cast<PxU32*>(src.sortedHandles[i]);
		dst.sapBox1D[i] = reinterpret_cast<PxgSapBox1DWgsl*>(src.sapBox1D[i]);
		dst.startMasks[i] = reinterpret_cast<PxU32*>(src.startMasks[i]);
		dst.comparisons[i] = reinterpret_cast<PxU32*>(src.comparisons[i]);
	}
	dst.prevComparisons = src.prevComparisons;
	dst.prevSize = src.prevSize;
	dst.mIndex = src.mIndex;
	dst.size = src.size;
	dst.filterHint = src.filterHint;
	dst.mEnvID = src.mEnvID;
	dst.isNew = src.isNew ? 1u : 0u;
}

inline void fromWgslMirror(const PxgAggregateWgsl& src, PxgAggregate& dst)
{
	dst.updateBoundIndices = reinterpret_cast<PxU32*>(src.updateBoundIndices);
	for (PxU32 i = 0; i < 2; ++i)
	{
		dst.boundIndices[i] = reinterpret_cast<PxU32*>(src.boundIndices[i]);
		dst.sortedProjections[i] = reinterpret_cast<PxU32*>(src.sortedProjections[i]);
		dst.sortedHandles[i] = reinterpret_cast<PxU32*>(src.sortedHandles[i]);
		dst.sapBox1D[i] = reinterpret_cast<PxgSapBox1D*>(src.sapBox1D[i]);
		dst.startMasks[i] = reinterpret_cast<PxU32*>(src.startMasks[i]);
		dst.comparisons[i] = reinterpret_cast<PxU32*>(src.comparisons[i]);
	}
	dst.prevComparisons = src.prevComparisons;
	dst.prevSize = src.prevSize;
	dst.mIndex = src.mIndex;
	dst.size = src.size;
	dst.filterHint = src.filterHint;
	dst.mEnvID = src.mEnvID;
	dst.isNew = src.isNew != 0u;
}

inline void toWgslMirror(const PxgAggregatePair& src, PxgAggregatePairWgsl& dst)
{
	dst.actorHandle0 = src.actorHandle0;
	dst.actorHandle1 = src.actorHandle1;
	dst.isNew = src.isNew ? 1u : 0u;
	dst.isDead = src.isDead ? 1u : 0u;
	dst.pad = src.pad;
}

inline void fromWgslMirror(const PxgAggregatePairWgsl& src, PxgAggregatePair& dst)
{
	dst.actorHandle0 = src.actorHandle0;
	dst.actorHandle1 = src.actorHandle1;
	dst.isNew = src.isNew != 0u;
	dst.isDead = src.isDead != 0u;
	dst.pad = PxU16(src.pad);
}

} // namespace physx

#endif // PXG_WGSL_MIRROR_H
