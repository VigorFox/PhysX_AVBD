// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Broadphase Slang runtime and type mirrors.
// Builds on gpudevice/slang/pxg_shared_math.slang (which provides pxg_runtime
// and PxgBounds3) instead of duplicating the shared device runtime.

#ifndef PXG_BROADPHASE_SLANG_RUNTIME_H
#define PXG_BROADPHASE_SLANG_RUNTIME_H

#include "../../gpudevice/slang/pxg_shared_math.slang"

// ===========================================================================
// Broadphase type mirrors.
//
// Layouts must match the host structs in gpubroadphase/include; the
// pxg_broadphase_slang_abi_check gate compares them field by field.
// ===========================================================================

static const uint PXG_BP_INVALID_PROJECTION = 0xffffffffu;
static const uint PXG_BP_INVALID_SAP_BOX = 0xffffffffu;
static const uint PXG_BP_INVALID_HANDLE = 0x3fffffffu;

// PxgSapBox1D: mMinMax[0] = min, mMinMax[1] = max.
struct PxgSapBox1D
{
    uint mMinMax[2];
};

// PxgIntegerAABB. The reference exposes the same members as methods; the
// encoding itself lives in the host, the device only compares and clears.
struct PxgIntegerAABB
{
    uint mMinMax[6];

    uint getMin(uint i) { return mMinMax[i]; }
    uint getMax(uint i) { return mMinMax[3u + i]; }

    bool intersects(PxgIntegerAABB b)
    {
        return !(b.mMinMax[0] > mMinMax[3] || mMinMax[0] > b.mMinMax[3] ||
            b.mMinMax[1] > mMinMax[4] || mMinMax[1] > b.mMinMax[4] ||
            b.mMinMax[2] > mMinMax[5] || mMinMax[2] > b.mMinMax[5]);
    }

    bool intersects1D(PxgIntegerAABB b, uint axis)
    {
        const uint maxAxis = axis + 3u;
        return !(b.mMinMax[axis] > mMinMax[maxAxis] || mMinMax[axis] > b.mMinMax[maxAxis]);
    }

    [mutating]
    void setEmpty()
    {
        mMinMax[0] = 0xff7fffffu;
        mMinMax[1] = 0xff7fffffu;
        mMinMax[2] = 0xff7fffffu;
        mMinMax[3] = 0x00800000u;
        mMinMax[4] = 0x00800000u;
        mMinMax[5] = 0x00800000u;
    }

    bool isEmpty()
    {
        return mMinMax[0] == 0xff7fffffu && mMinMax[1] == 0xff7fffffu && mMinMax[2] == 0xff7fffffu &&
            mMinMax[3] == 0x00800000u && mMinMax[4] == 0x00800000u && mMinMax[5] == 0x00800000u;
    }
};

// Total overlap-check bookkeeping.
struct PxgHandleRegion
{
    uint handleIndex;
    uint regionIndex;
};

struct PxgIntegerRegion
{
    uint4 minRange;
    uint4 maxRange;
};

// PxgBroadPhasePair. mVolA < mVolB is maintained by the constructor.
struct PxgBroadPhasePair
{
    uint mVolA;
    uint mVolB;
};

PxgBroadPhasePair pxgBroadPhasePair(uint volA, uint volB)
{
    PxgBroadPhasePair p;
    p.mVolA = min(volA, volB);
    p.mVolB = max(volA, volB);
    return p;
}

PxgBroadPhasePair pxgBroadPhasePairDefault()
{
    PxgBroadPhasePair p;
    p.mVolA = PXG_BP_INVALID_HANDLE;
    p.mVolB = PXG_BP_INVALID_HANDLE;
    return p;
}

// Bp::VolumeData: { void* mUserData; PxU32 mAggregate; }
struct PxgVolumeData
{
    uint64_t mUserData;
    uint mAggregate;
};

bool pxgVolumeDataIsSingleActor(PxgVolumeData v) { return v.mAggregate == PXG_MAX_U32; }

#if PXG_WGSL
// WGSL has no uint64_t, so mUserData is carried as two 32-bit words and the
// struct keeps its 16-byte host layout.
struct PxgVolumeDataWgsl
{
    uint mUserDataLo;
    uint mUserDataHi;
    uint mAggregate;
    uint pad;
};

PxgVolumeDataWgsl pxgArenaLdVolumeData(uint w)
{
    PxgVolumeDataWgsl v;
    v.mUserDataLo = pxgArenaU(w);
    v.mUserDataHi = pxgArenaU(w + 4u);
    v.mAggregate = pxgArenaU(w + 8u);
    v.pad = pxgArenaU(w + 12u);
    return v;
}

bool pxgVolumeDataIsSingleActorWgsl(PxgVolumeDataWgsl v) { return v.mAggregate == PXG_MAX_U32; }
bool pxgVolumeDataIsAggregateWgsl(PxgVolumeDataWgsl v)
{
    return !pxgVolumeDataIsSingleActorWgsl(v) && ((v.mAggregate & 1u) != 0u);
}
uint pxgVolumeDataGetAggregateWgsl(PxgVolumeDataWgsl v) { return v.mAggregate >> 1; }
#endif
bool pxgVolumeDataIsAggregate(PxgVolumeData v)
{
    return !pxgVolumeDataIsSingleActor(v) && ((v.mAggregate & 1u) != 0u);
}
uint pxgVolumeDataGetAggregate(PxgVolumeData v) { return v.mAggregate >> 1; }

struct PxgFreeBufferList
{
    uint numFreeIndices;
    uint maxIndex;
};

// PxgAggregate. 136 bytes on a 64-bit host.
struct PxgAggregate
{
    uint* updateBoundIndices;
    uint* boundIndices[2];
    uint* sortedProjections[2];
    uint* sortedHandles[2];
    PxgSapBox1D* sapBox1D[2];
    uint* startMasks[2];
    uint* comparisons[2];
    uint prevComparisons;
    uint prevSize;
    uint mIndex;
    uint size;
    uint filterHint;
    uint mEnvID;
    uint8_t isNew;
};

// ---------------------------------------------------------------------------
// WebGPU arena mirrors.
//
// These are *separate* structs rather than `#if PXG_WGSL` variants of the
// packed ones: the packed `PxgAggregate` is shared by every kernel in this TU,
// so converting its fields in place would break every kernel that has not been
// ported yet. A kernel opts in by taking a `uint` offset and calling the
// matching `pxgArenaLd*` loader; unported kernels keep the pointer ABI and
// simply continue to fail the WGSL pipeline gate on their own.
#if PXG_WGSL
struct PxgAggregateWgsl
{
    uint updateBoundIndices;
    uint boundIndices[2];
    uint sortedProjections[2];
    uint sortedHandles[2];
    uint sapBox1D[2];
    uint startMasks[2];
    uint comparisons[2];
    uint prevComparisons;
    uint prevSize;
    uint mIndex;
    uint size;
    uint filterHint;
    uint mEnvID;
    uint isNew;
};

struct PxgIntegerRegionWgsl
{
    uint4 minRange;
    uint4 maxRange;
};

struct PxgAggregateDescWgsl
{
    uint foundPairReport;
    uint lostPairReport;
    uint foundPairReportMap;
    uint lostPairReportMap;
    uint sharedFoundPairIndex;
    uint sharedLostPairIndex;
    uint aggregates;
    uint numAgregates;
    uint freeBufferList;
    uint freeIndices;
    uint removeBitmap;
    uint removeHistogram;
    uint nbRemoved;
    uint aggPairs;
    uint aggPairCount;
    uint max_found_lost_pairs;
    uint max_agg_pairs;
    uint aggPairOverflowCount;
    uint foundCandidatePairOverflowCount;
    uint found_pairs_overflow_flags;
    uint lost_pairs_overflow_flags;
    uint agg_pairs_overflow_flags;
};
#endif

struct PxgAggregatePair
{
    uint actorHandle0;
    uint actorHandle1;
    uint8_t isNew;
    uint8_t isDead;
    uint16_t pad;
};

// PxgBroadPhaseDesc. Field order must match the host header exactly.
// WGSL has no pointers, so the WebGPU mirror stores 32-bit arena byte offsets.
// It is a separate struct (not an `#if PXG_WGSL` variant) so unported kernels
// in this TU keep the pointer ABI and fail on their own instead of cascading.
#if PXG_WGSL
struct PxgBroadPhaseDescWgsl
{
    uint updateData_createdHandles;
    uint numCreatedHandles;
    uint updateData_removedHandles;
    uint numRemovedHandles;
    uint updateData_updatedHandles;
    uint numUpdatedHandles;
    uint aabbMngr_changedHandleMap;
    uint aabbMngr_changedHandleBitMapWordCounts;
    uint aabbMngr_addedHandleMap;
    uint aabbMngr_removedHandleMap;
    uint aabbMngr_aggregatedBoundHandles;
    uint updateData_fpBounds;
    uint updateData_contactDistances;
    uint newIntegerBounds;
    uint updateData_groups;
    uint updateData_envIDs;
    uint oldIntegerBounds;
    uint boxSapBox1D[3];
    uint boxNewSapBox1D[3];
    uint boxProjections[3];
    uint boxHandles[2][3];
    uint numPreviousHandles;
    uint sharedFoundPairIndex;
    uint sharedLostPairIndex;
    uint sharedFoundAggPairIndex;
    uint sharedLostAggPairIndex;
    uint foundPairReport;
    uint lostPairReport;
    uint foundAggPairReport;
    uint lostAggPairReport;
    uint foundActorPairReport;
    uint lostActorPairReport;
    uint foundPairReportMap;
    uint lostPairReportMap;
    uint aabbMngr_volumeData;
    uint activeRegionsHistogram;
    uint startRegionsHistogram;
    uint orderedActiveRegionHandles;
    uint orderedStartRegionHandles;
    uint blockOverlapChecksRegion;
    uint overlapChecksRegion;
    // uint64_t on the host: two words, low first.
    uint overlapChecksTotalRegionLo;
    uint overlapChecksTotalRegionHi;
    uint overlapChecksHandleRegiones;
    uint regionRange;
    uint startRegionAccum;
    uint blockStartRegionAccum;
    uint startRegionAccumTotal;
    uint regionAccum;
    uint blockRegionAccum;
    uint regionAccumTotal;
    uint endPtHistogram[2][3];
    uint blockEndPtHistogram[2][3];
    uint endPointHandles[2][3];
    uint totalEndPtHistogram[3];
    uint blockTotalEndPtHistogram[3];
    uint startPtHistogram[2][3];
    uint blockStartPtHistogram[2][3];
    uint startPointHandles[2][3];
    uint boxProjectionRanks[3];
    uint incrementalComparisons[3];
    uint incrementalBlockComparisons[3];
    uint aggReportBlock[2];
    uint actorReportBlock[2];
    uint totalIncrementalComparisons[3];
    uint max_found_lost_pairs;
    uint max_found_lost_agg_pairs;
    uint found_lost_pairs_overflow_flags;
};
#endif

struct PxgBroadPhaseDesc
{
    uint* updateData_createdHandles;
    uint numCreatedHandles;

    uint* updateData_removedHandles;
    uint numRemovedHandles;

    uint* updateData_updatedHandles;
    uint numUpdatedHandles;

    uint* aabbMngr_changedHandleMap;
    uint aabbMngr_changedHandleBitMapWordCounts;
    uint* aabbMngr_addedHandleMap;
    uint* aabbMngr_removedHandleMap;
    uint* aabbMngr_aggregatedBoundHandles;

    PxgBounds3* updateData_fpBounds;
    float* updateData_contactDistances;
    PxgIntegerAABB* newIntegerBounds;
    uint* updateData_groups;
    uint* updateData_envIDs;

    PxgIntegerAABB* oldIntegerBounds;
    PxgSapBox1D* boxSapBox1D[3];
    PxgSapBox1D* boxNewSapBox1D[3];

    uint* boxProjections[3];
    uint* boxHandles[2][3];
    uint numPreviousHandles;
    uint sharedFoundPairIndex;
    uint sharedLostPairIndex;

    uint sharedFoundAggPairIndex;
    uint sharedLostAggPairIndex;

    PxgBroadPhasePair* foundPairReport;
    PxgBroadPhasePair* lostPairReport;

    PxgBroadPhasePair* foundAggPairReport;
    PxgBroadPhasePair* lostAggPairReport;

    PxgBroadPhasePair* foundActorPairReport;
    PxgBroadPhasePair* lostActorPairReport;

    PxgBroadPhasePair* foundPairReportMap;
    PxgBroadPhasePair* lostPairReportMap;

    PxgVolumeData* aabbMngr_volumeData;

    uint* activeRegionsHistogram;
    uint* startRegionsHistogram;
    uint* orderedActiveRegionHandles;
    uint* orderedStartRegionHandles;

    uint64_t* blockOverlapChecksRegion;
    uint64_t* overlapChecksRegion;
    uint64_t overlapChecksTotalRegion;

    PxgHandleRegion* overlapChecksHandleRegiones;

    PxgIntegerRegion* regionRange;

    uint* startRegionAccum;
    uint* blockStartRegionAccum;
    uint startRegionAccumTotal;

    uint* regionAccum;
    uint* blockRegionAccum;
    uint regionAccumTotal;

    uint* endPtHistogram[2][3];
    uint* blockEndPtHistogram[2][3];
    uint* endPointHandles[2][3];

    uint* totalEndPtHistogram[3];
    uint* blockTotalEndPtHistogram[3];

    uint* startPtHistogram[2][3];
    uint* blockStartPtHistogram[2][3];
    uint* startPointHandles[2][3];

    uint* boxProjectionRanks[3];

    uint* incrementalComparisons[3];
    uint* incrementalBlockComparisons[3];

    uint* aggReportBlock[2];
    uint* actorReportBlock[2];

    uint totalIncrementalComparisons[3];

    uint max_found_lost_pairs;
    uint max_found_lost_agg_pairs;

    uint8_t found_lost_pairs_overflow_flags;
};

// PxgAggregateDesc.
struct PxgAggregateDesc
{
    PxgBroadPhasePair* foundPairReport;
    PxgBroadPhasePair* lostPairReport;

    PxgBroadPhasePair* foundPairReportMap;
    PxgBroadPhasePair* lostPairReportMap;
    uint sharedFoundPairIndex;
    uint sharedLostPairIndex;

    PxgAggregate* aggregates;
    uint numAgregates;

    PxgFreeBufferList* freeBufferList;
    uint* freeIndices;
    uint* removeBitmap;
    uint* removeHistogram;
    uint nbRemoved;

    PxgAggregatePair* aggPairs;
    uint* aggPairCount;

    uint max_found_lost_pairs;
    uint max_agg_pairs;

    uint aggPairOverflowCount;
    uint foundCandidatePairOverflowCount;

    uint8_t found_pairs_overflow_flags;
    uint8_t lost_pairs_overflow_flags;
    uint8_t agg_pairs_overflow_flags;
};

// ---------------------------------------------------------------------------
// Handle encoding (PxgBroadPhaseDesc.h).

uint pxgBpCreateHandle(uint handle, bool isStart, bool isNew)
{
    return (handle << 3) | uint(isStart) | (uint(isNew) << 1);
}

uint pxgBpMarkDeleted(uint handle) { return handle | (1u << 2); }
uint pxgBpGetHandle(uint sortedHandle) { return sortedHandle >> 3; }
bool pxgBpIsStartProjection(uint sortedHandle) { return (sortedHandle & 1u) != 0u; }
bool pxgBpIsNewProjection(uint sortedHandle) { return ((sortedHandle >> 1) & 1u) != 0u; }
bool pxgBpIsDeletedProjection(uint sortedHandle) { return (sortedHandle & (1u << 2)) != 0u; }

// ---------------------------------------------------------------------------
// reduction.cuh: binarySearch, warpScanAdd, warpScanAddWriteToSharedMem.

// Largest index into the (sorted) data array s.t. data[index] <= value.
uint pxgBpBinarySearchU32(uint* data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;
    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint element = data[pos];
        if (element <= value)
            left = pos + 1u;
        else
            right = pos;
    }
    return left != 0u ? left - 1u : 0u;
}

// 64-bit flavour, used by the region overlap-check histograms.
uint pxgBpBinarySearchU64(uint64_t* data, uint numElements, uint64_t value)
{
    uint left = 0u;
    uint right = numElements;
    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint64_t element = data[pos];
        if (element <= value)
            left = pos + 1u;
        else
            right = pos;
    }
    return left != 0u ? left - 1u : 0u;
}

#if PXG_WGSL
uint pxgBpBinarySearchU32Wgsl(uint data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;
    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint element = pxgArenaU(data + pos * 4u);
        if (element <= value)
            left = pos + 1u;
        else
            right = pos;
    }
    return left != 0u ? left - 1u : 0u;
}

uint pxgBpBSearchFirstProjectionWgsl(uint projections, uint numElements, uint proj)
{
    uint left = 0u;
    uint right = numElements;
    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint element = pxgArenaU(projections + pos * 4u);
        if (element < proj)
            left = pos + 1u;
        else
            right = pos;
    }
    return left;
}
#endif

// Same, but returns the insertion point (used by countComparisons).
uint pxgBpBSearchFirstProjection(uint* projections, uint numElements, uint proj)
{
    uint left = 0u;
    uint right = numElements;
    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint element = projections[pos];
        if (element < proj)
            left = pos + 1u;
        else
            right = pos;
    }
    return left;
}

// Exclusive scan restricted to the first nbElems lanes; returns 0 elsewhere.
// All 32 warp lanes execute pxgShflUp unconditionally so WGSL barrier
// uniformity is preserved on hardware and browsers.
uint pxgBpWarpScanAdd(uint nbElems, uint threadIndexInWarp, uint originalValue, uint value)
{
    uint val = (threadIndexInWarp < nbElems) ? originalValue : 0u;
    for (uint i = 1u; i < nbElems; i <<= 1)
    {
        const uint temp = pxgShflUp(val, i);
        if (threadIndexInWarp >= i && threadIndexInWarp < nbElems) val += temp;
    }
    return (threadIndexInWarp < nbElems) ? (val - value) : 0u;
}

// Exclusive scan that also publishes the exclusive value to shared memory.
// The reference uses __syncwarp here; only a memory fence is safe because the
// guard makes the barrier divergent. Callers provide the execution barrier.
uint pxgBpWarpScanAddWriteToSharedMem(uint nbElems, uint index, uint threadIndexInWarp,
    uint* sData, uint originalValue, uint value)
{
    uint result = 0u;
    if (threadIndexInWarp < nbElems)
    {
        uint val = originalValue;
        for (uint i = 1u; i < nbElems; i <<= 1)
        {
            const uint temp = pxgShflUp(val, i);
            if (threadIndexInWarp >= i) val += temp;
        }
        val -= value;
        sData[index] = val;
        result = val;
    }
    return result;
}

// __shfl_up_sync for 64-bit values. Uses pxgShflUp on both halves so CUDA
// emits direct __shfl_up_sync without synthetic __ballot_sync tracking.
uint64_t pxgBpShflUp64(uint64_t value, uint delta)
{
    const uint lo = pxgShflUp(uint(value & 0xffffffffull), delta);
    const uint hi = pxgShflUp(uint(value >> 32ull), delta);
    return (uint64_t(hi) << 32ull) | uint64_t(lo);
}

// uint64_t flavour, used by the overlap-check histograms.
uint64_t pxgBpWarpScanAdd64(uint nbElems, uint threadIndexInWarp, uint64_t originalValue,
    uint64_t value)
{
    uint64_t result = 0ull;
    if (threadIndexInWarp < nbElems)
    {
        uint64_t val = originalValue;
        for (uint i = 1u; i < nbElems; i <<= 1)
        {
            const uint64_t temp = pxgBpShflUp64(val, i);
            if (threadIndexInWarp >= i) val += temp;
        }
        result = val - value;
    }
    return result;
}

uint64_t pxgBpWarpScanAddWriteToSharedMem64(uint nbElems, uint index, uint threadIndexInWarp,
    uint64_t* sData, uint64_t originalValue, uint64_t value)
{
    uint64_t result = 0ull;
    if (threadIndexInWarp < nbElems)
    {
        uint64_t val = originalValue;
        for (uint i = 1u; i < nbElems; i <<= 1)
        {
            const uint64_t temp = pxgBpShflUp64(val, i);
            if (threadIndexInWarp >= i) val += temp;
        }
        val -= value;
        sData[index] = val;
        result = val;
    }
    return result;
}

// 32-bit atomic add returning the previous value (atomicAdd).
uint pxgAtomicAddU32(uint* target, uint v)
{
    uint original;
    InterlockedAdd(*target, v, original);
    return original;
}

// copy.cuh: warpCopy<uint>.
void pxgBpWarpCopyU32(uint* dest, uint* source, uint totalSize, uint idxInWarp)
{
    const uint requiredThreads = totalSize / 4u;
    for (uint i = idxInWarp; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = source[i];
}

#if PXG_WGSL
// ---------------------------------------------------------------------------
// Arena accessors for the broadphase payloads. WGSL has no pointers, so a
// device pointer is a 32-bit byte offset into `gPxgArena`; `(T)word` is a
// *numeric* conversion in Slang's WGSL backend, so every field goes through
// asfloat/asuint. `PxgAggregate` and `PxgAggregatePair` end in narrow members,
// which the WGSL target widens to 32 bits (see PxgWgslMirror.h on the host).

PxgSapBox1D pxgArenaLdSapBox1D(uint w)
{
    PxgSapBox1D b;
    b.mMinMax[0] = pxgArenaU(w);
    b.mMinMax[1] = pxgArenaU(w + 4u);
    return b;
}
void pxgArenaStSapBox1D(uint w, PxgSapBox1D b)
{
    pxgArenaSetU(w, b.mMinMax[0]);
    pxgArenaSetU(w + 4u, b.mMinMax[1]);
}

PxgIntegerAABB pxgArenaLdIntegerAABB(uint w)
{
    PxgIntegerAABB a;
    for (uint i = 0u; i < 6u; ++i)
        a.mMinMax[i] = pxgArenaU(w + i * 4u);
    return a;
}
void pxgArenaStIntegerAABB(uint w, PxgIntegerAABB a)
{
    for (uint i = 0u; i < 6u; ++i)
        pxgArenaSetU(w + i * 4u, a.mMinMax[i]);
}

PxgBroadPhasePair pxgArenaLdBroadPhasePair(uint w)
{
    PxgBroadPhasePair p;
    p.mVolA = pxgArenaU(w);
    p.mVolB = pxgArenaU(w + 4u);
    return p;
}
void pxgArenaStBroadPhasePair(uint w, PxgBroadPhasePair p)
{
    pxgArenaSetU(w, p.mVolA);
    pxgArenaSetU(w + 4u, p.mVolB);
}

PxgHandleRegion pxgArenaLdHandleRegion(uint w)
{
    PxgHandleRegion r;
    r.handleIndex = pxgArenaU(w);
    r.regionIndex = pxgArenaU(w + 4u);
    return r;
}
void pxgArenaStHandleRegion(uint w, PxgHandleRegion r)
{
    pxgArenaSetU(w, r.handleIndex);
    pxgArenaSetU(w + 4u, r.regionIndex);
}

PxgAggregatePair pxgArenaLdAggregatePair(uint w)
{
    PxgAggregatePair p;
    p.actorHandle0 = pxgArenaU(w + 0u);
    p.actorHandle1 = pxgArenaU(w + 4u);
    const uint flags = pxgArenaU(w + 8u);
    p.isNew = flags & 0xffu;
    p.isDead = (flags >> 8u) & 0xffu;
    p.pad = (flags >> 16u) & 0xffffu;
    return p;
}
void pxgArenaStAggregatePair(uint w, PxgAggregatePair p)
{
    pxgArenaSetU(w + 0u, p.actorHandle0);
    pxgArenaSetU(w + 4u, p.actorHandle1);
    const uint flags = (uint(p.isNew) & 0xffu)
        | ((uint(p.isDead) & 0xffu) << 8u)
        | ((uint(p.pad) & 0xffffu) << 16u);
    pxgArenaSetU(w + 8u, flags);
}

PxgAggregate pxgArenaLdAggregate(uint w)
{
    PxgAggregate a;
    a.updateBoundIndices = (uint*)pxgArenaU(w + 0u);
    for (uint i = 0u; i < 2u; ++i)
    {
        a.boundIndices[i] = (uint*)pxgArenaU(w + 8u + i * 8u);
        a.sortedProjections[i] = (uint*)pxgArenaU(w + 24u + i * 8u);
        a.sortedHandles[i] = (uint*)pxgArenaU(w + 40u + i * 8u);
        a.sapBox1D[i] = (PxgSapBox1D*)pxgArenaU(w + 56u + i * 8u);
        a.startMasks[i] = (uint*)pxgArenaU(w + 72u + i * 8u);
        a.comparisons[i] = (uint*)pxgArenaU(w + 88u + i * 8u);
    }
    a.prevComparisons = pxgArenaU(w + 104u);
    a.prevSize = pxgArenaU(w + 108u);
    a.mIndex = pxgArenaU(w + 112u);
    a.size = pxgArenaU(w + 116u);
    a.filterHint = pxgArenaU(w + 120u);
    a.mEnvID = pxgArenaU(w + 124u);
    a.isNew = uint8_t(pxgArenaLdU8(w + 128u));
    return a;
}
void pxgArenaStAggregate(uint w, PxgAggregate a)
{
    pxgArenaStPtr(w + 0u, uint((uint64_t)a.updateBoundIndices));
    for (uint i = 0u; i < 2u; ++i)
    {
        pxgArenaStPtr(w + 8u + i * 8u, uint((uint64_t)a.boundIndices[i]));
        pxgArenaStPtr(w + 24u + i * 8u, uint((uint64_t)a.sortedProjections[i]));
        pxgArenaStPtr(w + 40u + i * 8u, uint((uint64_t)a.sortedHandles[i]));
        pxgArenaStPtr(w + 56u + i * 8u, uint((uint64_t)a.sapBox1D[i]));
        pxgArenaStPtr(w + 72u + i * 8u, uint((uint64_t)a.startMasks[i]));
        pxgArenaStPtr(w + 88u + i * 8u, uint((uint64_t)a.comparisons[i]));
    }
    pxgArenaSetU(w + 104u, a.prevComparisons);
    pxgArenaSetU(w + 108u, a.prevSize);
    pxgArenaSetU(w + 112u, a.mIndex);
    pxgArenaSetU(w + 116u, a.size);
    pxgArenaSetU(w + 120u, a.filterHint);
    pxgArenaSetU(w + 124u, a.mEnvID);
    pxgArenaStU8(w + 128u, uint(a.isNew));
}

PxgAggregateWgsl pxgArenaLdAggregateWgsl(uint w)
{
    PxgAggregateWgsl a;
    a.updateBoundIndices = pxgArenaU(w + 0u);
    for (uint i = 0u; i < 2u; ++i)
    {
        a.boundIndices[i] = pxgArenaU(w + 8u + i * 8u);
        a.sortedProjections[i] = pxgArenaU(w + 24u + i * 8u);
        a.sortedHandles[i] = pxgArenaU(w + 40u + i * 8u);
        a.sapBox1D[i] = pxgArenaU(w + 56u + i * 8u);
        a.startMasks[i] = pxgArenaU(w + 72u + i * 8u);
        a.comparisons[i] = pxgArenaU(w + 88u + i * 8u);
    }
    a.prevComparisons = pxgArenaU(w + 104u);
    a.prevSize = pxgArenaU(w + 108u);
    a.mIndex = pxgArenaU(w + 112u);
    a.size = pxgArenaU(w + 116u);
    a.filterHint = pxgArenaU(w + 120u);
    a.mEnvID = pxgArenaU(w + 124u);
    a.isNew = pxgArenaLdU8(w + 128u);
    return a;
}

PxgIntegerRegionWgsl pxgArenaLdIntegerRegion(uint w)
{
    PxgIntegerRegionWgsl r;
    r.minRange = pxgArenaLdUint4(w);
    r.maxRange = pxgArenaLdUint4(w + 16u);
    return r;
}
void pxgArenaStIntegerRegion(uint w, PxgIntegerRegionWgsl r)
{
    pxgArenaStUint4(w, r.minRange);
    pxgArenaStUint4(w + 16u, r.maxRange);
}

PxgAggregateDescWgsl pxgArenaLdAggregateDescWgsl(uint w)
{
    PxgAggregateDescWgsl d;
    d.foundPairReport = pxgArenaU(w + 0u);
    d.lostPairReport = pxgArenaU(w + 8u);
    d.foundPairReportMap = pxgArenaU(w + 16u);
    d.lostPairReportMap = pxgArenaU(w + 24u);
    d.sharedFoundPairIndex = pxgArenaU(w + 32u);
    d.sharedLostPairIndex = pxgArenaU(w + 36u);
    d.aggregates = pxgArenaU(w + 40u);
    d.numAgregates = pxgArenaU(w + 48u);
    d.freeBufferList = pxgArenaU(w + 56u);
    d.freeIndices = pxgArenaU(w + 64u);
    d.removeBitmap = pxgArenaU(w + 72u);
    d.removeHistogram = pxgArenaU(w + 80u);
    d.nbRemoved = pxgArenaU(w + 88u);
    d.aggPairs = pxgArenaU(w + 96u);
    d.aggPairCount = pxgArenaU(w + 104u);
    d.max_found_lost_pairs = pxgArenaU(w + 112u);
    d.max_agg_pairs = pxgArenaU(w + 116u);
    d.aggPairOverflowCount = pxgArenaU(w + 120u);
    d.foundCandidatePairOverflowCount = pxgArenaU(w + 124u);
    d.found_pairs_overflow_flags = pxgArenaLdU8(w + 128u);
    d.lost_pairs_overflow_flags = pxgArenaLdU8(w + 129u);
    d.agg_pairs_overflow_flags = pxgArenaLdU8(w + 130u);
    return d;
}

// Offsets follow the exact x64 C++ PxgBroadPhaseDesc host layout (936 bytes).
PxgBroadPhaseDescWgsl pxgArenaLdBroadPhaseDescWgsl(uint w)
{
    PxgBroadPhaseDescWgsl d;
    d.updateData_createdHandles = pxgArenaU(w + 0u);
    d.numCreatedHandles = pxgArenaU(w + 8u);
    d.updateData_removedHandles = pxgArenaU(w + 16u);
    d.numRemovedHandles = pxgArenaU(w + 24u);
    d.updateData_updatedHandles = pxgArenaU(w + 32u);
    d.numUpdatedHandles = pxgArenaU(w + 40u);
    d.aabbMngr_changedHandleMap = pxgArenaU(w + 48u);
    d.aabbMngr_changedHandleBitMapWordCounts = pxgArenaU(w + 56u);
    d.aabbMngr_addedHandleMap = pxgArenaU(w + 64u);
    d.aabbMngr_removedHandleMap = pxgArenaU(w + 72u);
    d.aabbMngr_aggregatedBoundHandles = pxgArenaU(w + 80u);
    d.updateData_fpBounds = pxgArenaU(w + 88u);
    d.updateData_contactDistances = pxgArenaU(w + 96u);
    d.newIntegerBounds = pxgArenaU(w + 104u);
    d.updateData_groups = pxgArenaU(w + 112u);
    d.updateData_envIDs = pxgArenaU(w + 120u);
    d.oldIntegerBounds = pxgArenaU(w + 128u);
    for (uint i = 0u; i < 3u; ++i)
    {
        d.boxSapBox1D[i] = pxgArenaU(w + 136u + i * 8u);
        d.boxNewSapBox1D[i] = pxgArenaU(w + 160u + i * 8u);
        d.boxProjections[i] = pxgArenaU(w + 184u + i * 8u);
        d.totalEndPtHistogram[i] = pxgArenaU(w + 616u + i * 8u);
        d.blockTotalEndPtHistogram[i] = pxgArenaU(w + 640u + i * 8u);
        d.boxProjectionRanks[i] = pxgArenaU(w + 808u + i * 8u);
        d.incrementalComparisons[i] = pxgArenaU(w + 832u + i * 8u);
        d.incrementalBlockComparisons[i] = pxgArenaU(w + 856u + i * 8u);
        d.totalIncrementalComparisons[i] = pxgArenaU(w + 912u + i * 4u);
    }
    for (uint i = 0u; i < 6u; ++i)
    {
        d.boxHandles[i / 3u][i % 3u] = pxgArenaU(w + 208u + i * 8u);
        d.endPtHistogram[i / 3u][i % 3u] = pxgArenaU(w + 472u + i * 8u);
        d.blockEndPtHistogram[i / 3u][i % 3u] = pxgArenaU(w + 520u + i * 8u);
        d.endPointHandles[i / 3u][i % 3u] = pxgArenaU(w + 568u + i * 8u);
        d.startPtHistogram[i / 3u][i % 3u] = pxgArenaU(w + 664u + i * 8u);
        d.blockStartPtHistogram[i / 3u][i % 3u] = pxgArenaU(w + 712u + i * 8u);
        d.startPointHandles[i / 3u][i % 3u] = pxgArenaU(w + 760u + i * 8u);
    }
    for (uint i = 0u; i < 2u; ++i)
    {
        d.aggReportBlock[i] = pxgArenaU(w + 880u + i * 8u);
        d.actorReportBlock[i] = pxgArenaU(w + 896u + i * 8u);
    }
    d.numPreviousHandles = pxgArenaU(w + 256u);
    d.sharedFoundPairIndex = pxgArenaU(w + 260u);
    d.sharedLostPairIndex = pxgArenaU(w + 264u);
    d.sharedFoundAggPairIndex = pxgArenaU(w + 268u);
    d.sharedLostAggPairIndex = pxgArenaU(w + 272u);
    d.foundPairReport = pxgArenaU(w + 280u);
    d.lostPairReport = pxgArenaU(w + 288u);
    d.foundAggPairReport = pxgArenaU(w + 296u);
    d.lostAggPairReport = pxgArenaU(w + 304u);
    d.foundActorPairReport = pxgArenaU(w + 312u);
    d.lostActorPairReport = pxgArenaU(w + 320u);
    d.foundPairReportMap = pxgArenaU(w + 328u);
    d.lostPairReportMap = pxgArenaU(w + 336u);
    d.aabbMngr_volumeData = pxgArenaU(w + 344u);
    d.activeRegionsHistogram = pxgArenaU(w + 352u);
    d.startRegionsHistogram = pxgArenaU(w + 360u);
    d.orderedActiveRegionHandles = pxgArenaU(w + 368u);
    d.orderedStartRegionHandles = pxgArenaU(w + 376u);
    d.blockOverlapChecksRegion = pxgArenaU(w + 384u);
    d.overlapChecksRegion = pxgArenaU(w + 392u);
    d.overlapChecksTotalRegionLo = pxgArenaU(w + 400u);
    d.overlapChecksTotalRegionHi = pxgArenaU(w + 404u);
    d.overlapChecksHandleRegiones = pxgArenaU(w + 408u);
    d.regionRange = pxgArenaU(w + 416u);
    d.startRegionAccum = pxgArenaU(w + 424u);
    d.blockStartRegionAccum = pxgArenaU(w + 432u);
    d.startRegionAccumTotal = pxgArenaU(w + 440u);
    d.regionAccum = pxgArenaU(w + 448u);
    d.blockRegionAccum = pxgArenaU(w + 456u);
    d.regionAccumTotal = pxgArenaU(w + 464u);
    d.max_found_lost_pairs = pxgArenaU(w + 924u);
    d.max_found_lost_agg_pairs = pxgArenaU(w + 928u);
    d.found_lost_pairs_overflow_flags = pxgArenaLdU8(w + 932u);
    return d;
}

// `gPxgArena` is atomic-word addressed, so a byte offset indexes at `w >> 2`.
#define PXG_BP_AGGREGATE_STRIDE 136u
#define PXG_BP_AGGREGATE_PAIR_STRIDE 12u
#define PXG_BP_AABB_STRIDE 24u
#define PXG_BP_PAIR_STRIDE 8u
#define PXG_BP_SAPBOX_STRIDE 8u
#define PXG_BP_REGION_STRIDE 32u

#endif // PXG_WGSL

#endif
