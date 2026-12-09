// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Canonical shared PhysX GPU struct mirrors for Slang modules.
//
// Consolidates the core cross-module host-ABI structs (shapes, contact
// managers, contact patches, cached transforms, aligned transforms) in one
// #ifndef-guarded header under gpudevice/slang/ so gpunarrowphase,
// gpusimulationcontroller, and downstream modules do not maintain diverging
// copies. Layouts mirror the host C++ structs byte-for-byte across targets.

#ifndef PXG_SLANG_SHARED_TYPES_H
#define PXG_SLANG_SHARED_TYPES_H

#include "pxg_shared_math.slang"

// PxMeshScale: { PxVec3 scale; PxQuat rotation; } -- 28 bytes, 4-byte aligned.
struct PxgMeshScale
{
    PxgVec3 scale;
    PxgQuat rotation;
};

// PxgShape -- 48 bytes on a 64-bit host.
struct PxgShape
{
    PxgMeshScale scale;
    uint materialIndex;
    uint64_t hullOrMeshPtr;
    uint type;
    uint particleOrSoftbodyId;
};

#if PXG_WGSL
// WGSL has no 64-bit integers, so the mesh pointer is two 32-bit words and the
// 48-byte layout is unchanged.
struct PxgShapeWgsl
{
    PxgMeshScale scale;
    uint materialIndex;
    uint hullOrMeshPtrLo;
    uint hullOrMeshPtrHi;
    uint type;
    uint particleOrSoftbodyId;
};

PxgShapeWgsl pxgArenaLdShapeWgsl(uint w)
{
    PxgShapeWgsl d;
    d.scale.scale.x = asfloat(pxgArenaU(w + 0u));
    d.scale.scale.y = asfloat(pxgArenaU(w + 4u));
    d.scale.scale.z = asfloat(pxgArenaU(w + 8u));
    d.scale.rotation.x = asfloat(pxgArenaU(w + 12u));
    d.scale.rotation.y = asfloat(pxgArenaU(w + 16u));
    d.scale.rotation.z = asfloat(pxgArenaU(w + 20u));
    d.scale.rotation.w = asfloat(pxgArenaU(w + 24u));
    d.materialIndex = pxgArenaU(w + 28u);
    d.hullOrMeshPtrLo = pxgArenaU(w + 32u);
    d.hullOrMeshPtrHi = pxgArenaU(w + 36u);
    d.type = pxgArenaU(w + 40u);
    d.particleOrSoftbodyId = pxgArenaU(w + 44u);
    return d;
}
#endif

// PxgContactManagerInput -- 16 bytes.
struct PxgContactManagerInput
{
    uint shapeRef0;
    uint shapeRef1;
    uint transformCacheRef0;
    uint transformCacheRef1;
};

// PxsContactManagerOutput -- 48 bytes.
struct PxsContactManagerOutput
{
    uint8_t* contactPatches;
    uint8_t* contactPoints;
    float* contactForces;
    uint8_t* frictionPatches;
    uint8_t allflagsStart;
    uint8_t nbPatches;
    uint8_t statusFlag;
    uint8_t prevPatches;
    uint16_t nbContacts;
    uint16_t flags;
    uint64_t geometry;
};

#if PXG_WGSL
// WGSL has no 8/16-bit or 64-bit integers, so pointers are 8-byte uint2 words
// and narrow fields are packed/unpacked at exact x64 host byte offsets inside
// the 48-byte PxsContactManagerOutput layout.
struct PxsContactManagerOutputWgsl
{
    uint2 contactPatches;
    uint2 contactPoints;
    uint2 contactForces;
    uint2 frictionPatches;
    uint allflagsStart;
    uint nbPatches;
    uint statusFlag;
    uint prevPatches;
    uint nbContacts;
    uint flags;
    uint geometryLo;
    uint geometryHi;
};

PxsContactManagerOutputWgsl pxgArenaLdContactManagerOutputWgsl(uint w)
{
    PxsContactManagerOutputWgsl d;
    d.contactPatches = pxgArenaLdUint2(w + 0u);
    d.contactPoints = pxgArenaLdUint2(w + 8u);
    d.contactForces = pxgArenaLdUint2(w + 16u);
    d.frictionPatches = pxgArenaLdUint2(w + 24u);
    const uint w32 = pxgArenaU(w + 32u);
    d.allflagsStart = w32 & 0xffu;
    d.nbPatches = (w32 >> 8u) & 0xffu;
    d.statusFlag = (w32 >> 16u) & 0xffu;
    d.prevPatches = (w32 >> 24u) & 0xffu;
    const uint w36 = pxgArenaU(w + 36u);
    d.nbContacts = w36 & 0xffffu;
    d.flags = (w36 >> 16u) & 0xffffu;
    d.geometryLo = pxgArenaU(w + 40u);
    d.geometryHi = pxgArenaU(w + 44u);
    return d;
}
void pxgArenaStContactManagerOutputWgsl(uint w, PxsContactManagerOutputWgsl d)
{
    pxgArenaStUint2(w + 0u, d.contactPatches);
    pxgArenaStUint2(w + 8u, d.contactPoints);
    pxgArenaStUint2(w + 16u, d.contactForces);
    pxgArenaStUint2(w + 24u, d.frictionPatches);
    const uint w32 = (d.allflagsStart & 0xffu)
        | ((d.nbPatches & 0xffu) << 8u)
        | ((d.statusFlag & 0xffu) << 16u)
        | ((d.prevPatches & 0xffu) << 24u);
    pxgArenaSetU(w + 32u, w32);
    pxgArenaSetU(w + 36u, (d.nbContacts & 0xffffu) | ((d.flags & 0xffffu) << 16u));
    pxgArenaSetU(w + 40u, d.geometryLo);
    pxgArenaSetU(w + 44u, d.geometryHi);
}
#endif

// PxContactPatch -- 64 bytes, 16-byte aligned.
struct PxContactPatch
{
    float mMassModification[4];
    PxgVec3 normal;
    float restitution;
    float dynamicFriction;
    float staticFriction;
    float damping;
    uint16_t startContactIndex;
    uint8_t nbContacts;
    uint8_t materialFlags;
    uint16_t internalFlags;
    uint16_t materialIndex0;
    uint16_t materialIndex1;
    uint16_t pad[5];
};

// PxContact -- 16 bytes.
struct PxContact
{
    PxgVec3 contact;
    float separation;
};

// PxsCachedTransform -- 32 bytes, 16-byte aligned.
struct PxsCachedTransform
{
    PxgTransform transform;
    uint flags;
};

// PxAlignedQuat / PxAlignedTransform (AlignedTransform.h) -- 16 / 32 bytes.
struct PxgAlignedQuat
{
    float4 q;
};

struct PxgAlignedTransform
{
    PxgAlignedQuat q;
    float4 p;
};

#endif
