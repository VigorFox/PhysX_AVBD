// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Prints the host layout of the gpubroadphase device structs.
// tools/pxg_broadphase_slang_abi_check.py compares this against Slang
// reflection JSON.

#include "PxgBroadPhaseDesc.h"
#include "PxgIntegerAABB.h"
#include "PxgSapBox1D.h"
#include "PxgBroadPhasePairReport.h"
#include "PxgAggregate.h"
#include "PxgAggregateDesc.h"
#include "BpVolumeData.h"
#include "foundation/PxBounds3.h"
#include "foundation/PxVec3.h"

#include <cstddef>
#include <cstdio>

using namespace physx;

using PxgVec3 = PxVec3;
using PxgBounds3 = PxBounds3;

// Bp::VolumeData keeps its members private; mirror the layout instead of
// punching a hole in the header.
struct PxgVolumeData
{
	void* mUserData;
	PxU32 mAggregate;
};
static_assert(sizeof(PxgVolumeData) == sizeof(Bp::VolumeData), "Bp::VolumeData layout changed");

#define PXG_STRUCT(S) std::printf("struct %s %zu %zu\n", #S, sizeof(S), alignof(S))
#define PXG_FIELD(S, F) \
	std::printf("field %s %s %zu %zu\n", #S, #F, offsetof(S, F), sizeof(((S*)0)->F))

int main()
{
	PXG_STRUCT(PxgVec3);
	PXG_FIELD(PxgVec3, x);
	PXG_FIELD(PxgVec3, y);
	PXG_FIELD(PxgVec3, z);

	PXG_STRUCT(PxgBounds3);
	PXG_FIELD(PxgBounds3, minimum);
	PXG_FIELD(PxgBounds3, maximum);

	PXG_STRUCT(PxgSapBox1D);
	PXG_FIELD(PxgSapBox1D, mMinMax);

	PXG_STRUCT(PxgIntegerAABB);
	PXG_FIELD(PxgIntegerAABB, mMinMax);

	PXG_STRUCT(PxgHandleRegion);
	PXG_FIELD(PxgHandleRegion, handleIndex);
	PXG_FIELD(PxgHandleRegion, regionIndex);

	PXG_STRUCT(PxgIntegerRegion);
	PXG_FIELD(PxgIntegerRegion, minRange);
	PXG_FIELD(PxgIntegerRegion, maxRange);

	PXG_STRUCT(PxgBroadPhasePair);
	PXG_FIELD(PxgBroadPhasePair, mVolA);
	PXG_FIELD(PxgBroadPhasePair, mVolB);

	PXG_STRUCT(PxgVolumeData);
	PXG_FIELD(PxgVolumeData, mUserData);
	PXG_FIELD(PxgVolumeData, mAggregate);

	PXG_STRUCT(PxgFreeBufferList);
	PXG_FIELD(PxgFreeBufferList, numFreeIndices);
	PXG_FIELD(PxgFreeBufferList, maxIndex);

	PXG_STRUCT(PxgAggregate);
	PXG_FIELD(PxgAggregate, updateBoundIndices);
	PXG_FIELD(PxgAggregate, boundIndices);
	PXG_FIELD(PxgAggregate, sortedProjections);
	PXG_FIELD(PxgAggregate, sortedHandles);
	PXG_FIELD(PxgAggregate, sapBox1D);
	PXG_FIELD(PxgAggregate, startMasks);
	PXG_FIELD(PxgAggregate, comparisons);
	PXG_FIELD(PxgAggregate, prevComparisons);
	PXG_FIELD(PxgAggregate, prevSize);
	PXG_FIELD(PxgAggregate, mIndex);
	PXG_FIELD(PxgAggregate, size);
	PXG_FIELD(PxgAggregate, filterHint);
	PXG_FIELD(PxgAggregate, mEnvID);
	PXG_FIELD(PxgAggregate, isNew);

	PXG_STRUCT(PxgAggregatePair);
	PXG_FIELD(PxgAggregatePair, actorHandle0);
	PXG_FIELD(PxgAggregatePair, actorHandle1);
	PXG_FIELD(PxgAggregatePair, isNew);
	PXG_FIELD(PxgAggregatePair, isDead);
	PXG_FIELD(PxgAggregatePair, pad);

	PXG_STRUCT(PxgBroadPhaseDesc);
	PXG_FIELD(PxgBroadPhaseDesc, updateData_createdHandles);
	PXG_FIELD(PxgBroadPhaseDesc, numCreatedHandles);
	PXG_FIELD(PxgBroadPhaseDesc, updateData_removedHandles);
	PXG_FIELD(PxgBroadPhaseDesc, numRemovedHandles);
	PXG_FIELD(PxgBroadPhaseDesc, updateData_updatedHandles);
	PXG_FIELD(PxgBroadPhaseDesc, numUpdatedHandles);
	PXG_FIELD(PxgBroadPhaseDesc, aabbMngr_changedHandleMap);
	PXG_FIELD(PxgBroadPhaseDesc, aabbMngr_changedHandleBitMapWordCounts);
	PXG_FIELD(PxgBroadPhaseDesc, aabbMngr_addedHandleMap);
	PXG_FIELD(PxgBroadPhaseDesc, aabbMngr_removedHandleMap);
	PXG_FIELD(PxgBroadPhaseDesc, aabbMngr_aggregatedBoundHandles);
	PXG_FIELD(PxgBroadPhaseDesc, updateData_fpBounds);
	PXG_FIELD(PxgBroadPhaseDesc, updateData_contactDistances);
	PXG_FIELD(PxgBroadPhaseDesc, newIntegerBounds);
	PXG_FIELD(PxgBroadPhaseDesc, updateData_groups);
	PXG_FIELD(PxgBroadPhaseDesc, updateData_envIDs);
	PXG_FIELD(PxgBroadPhaseDesc, oldIntegerBounds);
	PXG_FIELD(PxgBroadPhaseDesc, boxSapBox1D);
	PXG_FIELD(PxgBroadPhaseDesc, boxNewSapBox1D);
	PXG_FIELD(PxgBroadPhaseDesc, boxProjections);
	PXG_FIELD(PxgBroadPhaseDesc, boxHandles);
	PXG_FIELD(PxgBroadPhaseDesc, numPreviousHandles);
	PXG_FIELD(PxgBroadPhaseDesc, sharedFoundPairIndex);
	PXG_FIELD(PxgBroadPhaseDesc, sharedLostPairIndex);
	PXG_FIELD(PxgBroadPhaseDesc, sharedFoundAggPairIndex);
	PXG_FIELD(PxgBroadPhaseDesc, sharedLostAggPairIndex);
	PXG_FIELD(PxgBroadPhaseDesc, foundPairReport);
	PXG_FIELD(PxgBroadPhaseDesc, lostPairReport);
	PXG_FIELD(PxgBroadPhaseDesc, foundAggPairReport);
	PXG_FIELD(PxgBroadPhaseDesc, lostAggPairReport);
	PXG_FIELD(PxgBroadPhaseDesc, foundActorPairReport);
	PXG_FIELD(PxgBroadPhaseDesc, lostActorPairReport);
	PXG_FIELD(PxgBroadPhaseDesc, foundPairReportMap);
	PXG_FIELD(PxgBroadPhaseDesc, lostPairReportMap);
	PXG_FIELD(PxgBroadPhaseDesc, aabbMngr_volumeData);
	PXG_FIELD(PxgBroadPhaseDesc, activeRegionsHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, startRegionsHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, orderedActiveRegionHandles);
	PXG_FIELD(PxgBroadPhaseDesc, orderedStartRegionHandles);
	PXG_FIELD(PxgBroadPhaseDesc, blockOverlapChecksRegion);
	PXG_FIELD(PxgBroadPhaseDesc, overlapChecksRegion);
	PXG_FIELD(PxgBroadPhaseDesc, overlapChecksTotalRegion);
	PXG_FIELD(PxgBroadPhaseDesc, overlapChecksHandleRegiones);
	PXG_FIELD(PxgBroadPhaseDesc, regionRange);
	PXG_FIELD(PxgBroadPhaseDesc, startRegionAccum);
	PXG_FIELD(PxgBroadPhaseDesc, blockStartRegionAccum);
	PXG_FIELD(PxgBroadPhaseDesc, startRegionAccumTotal);
	PXG_FIELD(PxgBroadPhaseDesc, regionAccum);
	PXG_FIELD(PxgBroadPhaseDesc, blockRegionAccum);
	PXG_FIELD(PxgBroadPhaseDesc, regionAccumTotal);
	PXG_FIELD(PxgBroadPhaseDesc, endPtHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, blockEndPtHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, endPointHandles);
	PXG_FIELD(PxgBroadPhaseDesc, totalEndPtHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, blockTotalEndPtHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, startPtHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, blockStartPtHistogram);
	PXG_FIELD(PxgBroadPhaseDesc, startPointHandles);
	PXG_FIELD(PxgBroadPhaseDesc, boxProjectionRanks);
	PXG_FIELD(PxgBroadPhaseDesc, incrementalComparisons);
	PXG_FIELD(PxgBroadPhaseDesc, incrementalBlockComparisons);
	PXG_FIELD(PxgBroadPhaseDesc, aggReportBlock);
	PXG_FIELD(PxgBroadPhaseDesc, actorReportBlock);
	PXG_FIELD(PxgBroadPhaseDesc, totalIncrementalComparisons);
	PXG_FIELD(PxgBroadPhaseDesc, max_found_lost_pairs);
	PXG_FIELD(PxgBroadPhaseDesc, max_found_lost_agg_pairs);
	PXG_FIELD(PxgBroadPhaseDesc, found_lost_pairs_overflow_flags);

	PXG_STRUCT(PxgAggregateDesc);
	PXG_FIELD(PxgAggregateDesc, foundPairReport);
	PXG_FIELD(PxgAggregateDesc, lostPairReport);
	PXG_FIELD(PxgAggregateDesc, foundPairReportMap);
	PXG_FIELD(PxgAggregateDesc, lostPairReportMap);
	PXG_FIELD(PxgAggregateDesc, sharedFoundPairIndex);
	PXG_FIELD(PxgAggregateDesc, sharedLostPairIndex);
	PXG_FIELD(PxgAggregateDesc, aggregates);
	PXG_FIELD(PxgAggregateDesc, numAgregates);
	PXG_FIELD(PxgAggregateDesc, freeBufferList);
	PXG_FIELD(PxgAggregateDesc, freeIndices);
	PXG_FIELD(PxgAggregateDesc, removeBitmap);
	PXG_FIELD(PxgAggregateDesc, removeHistogram);
	PXG_FIELD(PxgAggregateDesc, nbRemoved);
	PXG_FIELD(PxgAggregateDesc, aggPairs);
	PXG_FIELD(PxgAggregateDesc, aggPairCount);
	PXG_FIELD(PxgAggregateDesc, max_found_lost_pairs);
	PXG_FIELD(PxgAggregateDesc, max_agg_pairs);
	PXG_FIELD(PxgAggregateDesc, aggPairOverflowCount);
	PXG_FIELD(PxgAggregateDesc, foundCandidatePairOverflowCount);
	PXG_FIELD(PxgAggregateDesc, found_pairs_overflow_flags);
	PXG_FIELD(PxgAggregateDesc, lost_pairs_overflow_flags);
	PXG_FIELD(PxgAggregateDesc, agg_pairs_overflow_flags);

	return 0;
}
