// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Device mirrors for the simulation-controller descriptors that are not shared
// with gpusolver / gpuarticulation:
//   PxgSimulationCoreDesc.h, PxgBoundTransformUpdate.h,
//   PxsRigidBody.h (flags only), PxgSimulationCoreKernelIndices.h
//
// The `PxgShape` / `PxgShapeSim` / `PxsCachedTransform` / `PxBounds3` mirrors
// and the `updateCacheAndBound.cuh` helpers already live in
// `pxg_sc_descs.slang` and are reused here.
//
// Layouts mirror the host C++ headers byte-for-byte.

#ifndef PXG_SC_DESCS_SIM_SLANG_H
#define PXG_SC_DESCS_SIM_SLANG_H

#include "pxg_sc_descs.slang"

// ---------------------------------------------------------------------------
// PxgSimulationCoreKernelIndices.h

static const uint PXG_SC_UPDATE_TRANSFORMCACHE_AND_BOUNDARRAY_BLOCK = 256u;
static const uint PXG_SC_MERGE_TRANSFORMCACHE_AND_BOUNDARRAY_CHANGES_BLOCK = 256u;
static const uint PXG_SC_UPDATE_AABBMGR_HANDLES_BLOCK = 256u;
static const uint PXG_SC_COMPUTE_FROZEN_UNFROZEN_HISTOGRAM_BLOCK = 256u;
static const uint PXG_SC_OUTPUT_FROZEN_UNFROZEN_HISTOGRAM_BLOCK = 256u;
static const uint PXG_SC_CREATE_FROZEN_UNFROZEN_ARRAY_BLOCK = 256u;
static const uint PXG_SC_UPDATE_BODIES_AND_SHAPES_BLOCK = 256u;
static const uint PXG_SC_UPDATE_LINKS_AND_JOINTCORES_BLOCK = 256u;
static const uint PXG_SC_UPDATE_JOINTS_BLOCK = 256u;
static const uint PXG_SC_UPDATE_BODY_EXTERNAL_VELOCITIES_BLOCK = 256u;
static const uint PXG_SC_NEW_ARTICULATION_BLOCK = 256u;

static const uint PXG_SC_UPDATE_TRANSFORMCACHE_AND_BOUNDARRAY_GRID = 256u;
static const uint PXG_SC_UPDATE_AABBMGR_HANDLES_GRID = 64u;
static const uint PXG_SC_COMPUTE_FROZEN_UNFROZEN_HISTOGRAM_GRID = 32u;
static const uint PXG_SC_OUTPUT_FROZEN_UNFROZEN_HISTOGRAM_GRID = 32u;
static const uint PXG_SC_CREATE_FROZEN_UNFROZEN_ARRAY_GRID = 64u;
static const uint PXG_SC_UPDATE_BODIES_AND_SHAPES_GRID = 64u;
static const uint PXG_SC_UPDATE_LINKS_AND_JOINTCORES_GRID = 64u;
static const uint PXG_SC_UPDATE_JOINTS_GRID = 64u;
static const uint PXG_SC_UPDATE_BODY_EXTERNAL_VELOCITIES_GRID = 64u;
static const uint PXG_SC_NEW_ARTICULATION_GRID = 64u;

// ---------------------------------------------------------------------------
// PxgBoundTransformUpdate.h

struct PxgBoundTransformUpdate
{
    uint indexTo;
    uint indexFrom; // MSB stores whether the bound is new
};

// ---------------------------------------------------------------------------
// PxsRigidBody.h: PxsRigidBodyFlag values used by the simulation controller.

static const uint PXG_SC_RB_FROZEN = 1u << 0;
static const uint PXG_SC_RB_FREEZE_THIS_FRAME = 1u << 1;
static const uint PXG_SC_RB_UNFREEZE_THIS_FRAME = 1u << 2;
static const uint PXG_SC_RB_ACTIVATE_THIS_FRAME = 1u << 3;
static const uint PXG_SC_RB_DEACTIVATE_THIS_FRAME = 1u << 4;

// PxShapeFlag values used by the simulation controller.
static const uint PXG_SC_SHAPE_SIMULATION_SHAPE = 1u << 0;
static const uint PXG_SC_SHAPE_SCENE_QUERY_SHAPE = 1u << 1;
static const uint PXG_SC_SHAPE_TRIGGER_SHAPE = 1u << 2;

// PxsTransformFlag
static const uint PXG_SC_TRANSFORM_FROZEN = 1u;

// ---------------------------------------------------------------------------
// PxgSimulationCoreDesc.h

struct PxgSimulationCoreDesc
{
    uint* mChangedAABBMgrHandles;
    uint* mFrozen;
    uint* mUnfrozen;
    uint* mFrozenBlockAndRes;
    uint* mUnfrozenBlockAndRes;
    uint* mUpdated;
    uint* mActivate;
    uint* mDeactivate;

    PxgBodySim* mBodySimBufferDeviceData;
    PxgShapeSim* mShapeSimsBufferDeviceData;
    PxgArticulation* mArticulationPool;
    PxgSolverBodySleepData* mArticulationSleepDataPool;

    PxsCachedTransform* mTransformCache;
    PxBounds3Mirror* mBounds;

    uint* mBodyDataIndices;

    PxgSolverBodySleepData* mSleepData;
    PxgShape* mShapes;

    uint mNbTotalShapes;
    uint mBitMapWordCounts;

    uint mTotalFrozenShapes;
    uint mTotalUnfrozenShapes;

    float mSpeculativeBoundsLeadTime;
    float mSpeculativeBoundsPad;
};

struct PxgUpdateActorDataDesc
{
    PxgBodySim* mBodySimBufferDeviceData;

    PxgShape* mShapes;

    PxsCachedTransform* mTransformCache;
    PxBounds3Mirror* mBounds;

    PxgNodeIndex* mRigidNodeIndices;
    uint* mShapeIndices;

    uint* mUpdated;
    uint* mChangedAABBMgrHandles;

    uint mBitMapWordCounts;

    PxgShapeSim* mShapeSimsBufferDeviceData;
};

#if PXG_WGSL
struct PxgNodeIndexWgsl
{
    uint lo;
    uint hi;
};

PxgNodeIndexWgsl pxgArenaLdNodeIndexWgsl(uint w)
{
    PxgNodeIndexWgsl n;
    n.lo = pxgArenaU(w);
    n.hi = pxgArenaU(w + 4u);
    return n;
}

uint pxgNodeIndexIndexWgsl(PxgNodeIndexWgsl n) { return n.lo; }
uint pxgNodeIndexArticulationLinkIdWgsl(PxgNodeIndexWgsl n) { return n.hi >> 1u; }
uint pxgNodeIndexIsArticulationWgsl(PxgNodeIndexWgsl n) { return n.hi & 1u; }
bool pxgNodeIndexIsStaticBodyWgsl(PxgNodeIndexWgsl n) { return n.lo == PXG_ARTI_INVALID_NODE; }
bool pxgNodeIndexEqualWgsl(PxgNodeIndexWgsl a, PxgNodeIndexWgsl b) { return a.lo == b.lo && a.hi == b.hi; }

uint pxgBinarySearchNodeIndexWgsl(uint data, uint numElements, PxgNodeIndexWgsl value)
{
    uint left = 0u;
    uint right = numElements;

    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const PxgNodeIndexWgsl element = pxgArenaLdNodeIndexWgsl(data + pos * 8u);

        if (element.hi < value.hi || (element.hi == value.hi && element.lo <= value.lo))
            left = pos + 1u;
        else
            right = pos;
    }

    return left != 0u ? left - 1u : 0xffffffffu;
}

PxBounds3Mirror pxgArenaLdBounds3MirrorWgsl(uint w)
{
    PxBounds3Mirror b;
    b.minimum = pxgArenaLdVec3(w);
    b.maximum = pxgArenaLdVec3(w + 12u);
    return b;
}

void pxgArenaStBounds3MirrorWgsl(uint w, PxBounds3Mirror b)
{
    pxgArenaStVec3(w, b.minimum);
    pxgArenaStVec3(w + 12u, b.maximum);
}

// PxgShapeSim -- 72 bytes (matches host PxgShapeSim x64 ABI).
struct PxgShapeSimWgsl
{
    PxgTransform mTransform;
    PxBounds3Mirror mLocalBounds;
    PxgNodeIndexWgsl mBodySimIndex;
    uint mHullDataIndex;
    uint mShapeFlags;
    uint mShapeType;
};

PxgShapeSimWgsl pxgArenaLdShapeSimWgsl(uint w)
{
    PxgShapeSimWgsl s;
    s.mTransform = pxgArenaLdTransform(w);
    s.mLocalBounds = pxgArenaLdBounds3MirrorWgsl(w + 28u);
    s.mBodySimIndex = pxgArenaLdNodeIndexWgsl(w + 56u);
    s.mHullDataIndex = pxgArenaU(w + 64u);
    s.mShapeFlags = pxgArenaLdU16(w + 68u);
    s.mShapeType = pxgArenaLdU16(w + 70u);
    return s;
}

// PxgNewShapeSim -- 80 bytes (PxgShapeSim @0..72 + mElementIndex @72, 4B tail pad).
struct PxgNewShapeSimWgsl
{
    PxgTransform mTransform;
    PxBounds3Mirror mLocalBounds;
    PxgNodeIndexWgsl mBodySimIndex;
    uint mHullDataIndex;
    uint mShapeFlags;
    uint mShapeType;
    uint mElementIndex;
};

PxgNewShapeSimWgsl pxgArenaLdNewShapeSimWgsl(uint w)
{
    PxgNewShapeSimWgsl s;
    s.mTransform = pxgArenaLdTransform(w);
    s.mLocalBounds = pxgArenaLdBounds3MirrorWgsl(w + 28u);
    s.mBodySimIndex = pxgArenaLdNodeIndexWgsl(w + 56u);
    s.mHullDataIndex = pxgArenaU(w + 64u);
    s.mShapeFlags = pxgArenaLdU16(w + 68u);
    s.mShapeType = pxgArenaLdU16(w + 70u);
    s.mElementIndex = pxgArenaU(w + 72u);
    return s;
}

void pxgSetTransformCacheWgsl(uint cacheArray, PxgTransform transform, uint flags, uint index)
{
    const uint base = cacheArray + index * 32u;
    pxgArenaStTransform(base, transform);
    pxgArenaSetU(base + 28u, flags);
}

void pxgUpdateBoundsWgsl(PxgShapeSimWgsl shapeSim, uint convexShapes, uint boundsArray,
    PxgTransform pose, uint index)
{
    const PxBounds3Mirror localBound = shapeSim.mLocalBounds;
    switch (shapeSim.mShapeType)
    {
    case PXG_GEO_SPHERE:
    {
        PxBounds3Mirror b;
        b.minimum = pose.p + localBound.minimum;
        b.maximum = pose.p + localBound.maximum;
        pxgArenaStBounds3MirrorWgsl(boundsArray + index * 24u, b);
        break;
    }
    case PXG_GEO_CAPSULE:
    {
        const float radius = localBound.maximum.y;
        const float halfHeight = localBound.maximum.x - radius;
        const PxgVec3 d = pxgMat33FromQuat(pose.q).column0;
        PxgVec3 extents;
        extents.x = abs(d.x) * halfHeight + radius;
        extents.y = abs(d.y) * halfHeight + radius;
        extents.z = abs(d.z) * halfHeight + radius;
        PxBounds3Mirror b;
        b.minimum = pose.p - extents;
        b.maximum = pose.p + extents;
        pxgArenaStBounds3MirrorWgsl(boundsArray + index * 24u, b);
        break;
    }
    case PXG_GEO_BOX:
    {
        const PxgVec3 halfExtents = localBound.maximum;
        const PxgVec3 extents = pxgBasisExtent(pxgMat33FromQuat(pose.q), halfExtents);
        PxBounds3Mirror b;
        b.minimum = pose.p - extents;
        b.maximum = pose.p + extents;
        pxgArenaStBounds3MirrorWgsl(boundsArray + index * 24u, b);
        break;
    }
    case PXG_GEO_CONVEXMESH:
    {
        const uint hullIndex = shapeSim.mHullDataIndex;
        if (hullIndex != 0xffffffffu)
        {
            const PxgShapeWgsl shape = pxgArenaLdShapeWgsl(convexShapes + hullIndex * 48u);
            PxgMat33 rot = pxgMat33FromQuat(pose.q);
            if (!pxgMeshScaleIsIdentity(shape.scale))
                rot = pxgMat33Multiply(rot, pxgMeshScaleToMat33(shape.scale));

            const uint convexPtr = shape.hullOrMeshPtrLo;
            const uint4 tmp = pxgArenaLdUint4(convexPtr + 16u);
            const uint pVertices = convexPtr + 16u + 16u + 16u;

            const uint nbHullVertices = (tmp.x & 0xffffu) >> 8;

            PxgVec3 minV = pxgVec3(PXG_ARTI_MAX_F32, PXG_ARTI_MAX_F32, PXG_ARTI_MAX_F32);
            PxgVec3 maxV = pxgVec3(-PXG_ARTI_MAX_F32, -PXG_ARTI_MAX_F32, -PXG_ARTI_MAX_F32);

            for (uint i = 0u; i < nbHullVertices; ++i)
            {
                const float4 vf = pxgArenaLdFloat4(pVertices + i * 16u);
                const PxgVec3 v = pxgVec3(vf.x, vf.y, vf.z);
                const PxgVec3 vertexV = pxgMat33Transform(rot, v);
                minV = pxgMinimum(minV, vertexV);
                maxV = pxgMaximum(maxV, vertexV);
            }

            maxV += pose.p;
            minV += pose.p;

            PxBounds3Mirror b;
            b.minimum = minV;
            b.maximum = maxV;
            pxgArenaStBounds3MirrorWgsl(boundsArray + index * 24u, b);
        }
        else
        {
            pxgArenaStBounds3MirrorWgsl(boundsArray + index * 24u, pxgBoundsTransformFast(pose, localBound));
        }
        break;
    }
    default:
    {
        pxgArenaStBounds3MirrorWgsl(boundsArray + index * 24u, pxgBoundsTransformFast(pose, localBound));
        break;
    }
    }
}

void pxgUpdateCacheAndBoundWgsl(PxgTransform absPos, PxgShapeSimWgsl shapeSim, uint index,
    uint cacheArray, uint boundsArray, uint shapes, bool isBP)
{
    pxgSetTransformCacheWgsl(cacheArray, absPos, 0u, index);
    if (isBP)
        pxgUpdateBoundsWgsl(shapeSim, shapes, boundsArray, absPos, index);
}

struct PxgUpdateActorDataDescWgsl
{
    uint mBodySimBufferDeviceData;
    uint mShapes;
    uint mTransformCache;
    uint mBounds;
    uint mRigidNodeIndices;
    uint mShapeIndices;
    uint mUpdated;
    uint mChangedAABBMgrHandles;
    uint mBitMapWordCounts;
    uint mShapeSimsBufferDeviceData;
};

PxgUpdateActorDataDescWgsl pxgArenaLdUpdateActorDataDescWgsl(uint w)
{
    PxgUpdateActorDataDescWgsl d;
    d.mBodySimBufferDeviceData = pxgArenaU(w + 0u);
    d.mShapes = pxgArenaU(w + 8u);
    d.mTransformCache = pxgArenaU(w + 16u);
    d.mBounds = pxgArenaU(w + 24u);
    d.mRigidNodeIndices = pxgArenaU(w + 32u);
    d.mShapeIndices = pxgArenaU(w + 40u);
    d.mUpdated = pxgArenaU(w + 48u);
    d.mChangedAABBMgrHandles = pxgArenaU(w + 56u);
    d.mBitMapWordCounts = pxgArenaU(w + 64u);
    d.mShapeSimsBufferDeviceData = pxgArenaU(w + 72u);
    return d;
}
#endif

#endif
