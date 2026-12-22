// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_RIGID_CONTACT_STEP_H
#define DY_AVBD_RIGID_CONTACT_STEP_H

#include "DyAvbdRigidPrediction.h"
#include "DyAvbdVelocityContact.h"
#include "foundation/PxTransform.h"

namespace physx { namespace Dy {

// Frozen NP witnesses and the writable AL coordinates of one shared row.
struct AvbdDeviceDual
{
	PxVec3 force, penalty;
	PxU32 stick;
};

struct AvbdDeviceHistory
{
	AvbdDeviceDual dual;
	PxVec3 t0, t1;
};
struct AvbdVelocityPair { PxVec3 linear, angular; };
struct AvbdVelocityTile { PxU32 begin, end, colors; };
// One word per tiled material row. Each dynamic endpoint has one lane
// responsible for loading and publishing its velocity for the entire tile.
struct AvbdTileLane
{
	enum { World = 2047, MaxRows = 1024 };
	PxU32 bits;
	PX_CUDA_CALLABLE PxU32 color() const { return bits & 127u; }
	PX_CUDA_CALLABLE PxU32 slot(PxU32 side) const { return (bits >> (7+11*side)) & World; }
	PX_CUDA_CALLABLE bool owns(PxU32 side) const { return ((bits >> (29+side)) & 1u) != 0; }
	static PxU32 pack(PxU32 color,PxU32 a,PxU32 b,bool loadA,bool loadB)
	{ return color | (a<<7) | (b<<18) | (PxU32(loadA)<<29) | (PxU32(loadB)<<30); }
};

// All three velocity coordinates act at the same material point. Keep the
// common arms and masses once, and prepare each angular impulse response.
struct AvbdVelocityAxis
{
    PxVec3 direction, spin[2];
};
struct AvbdVelocityPoint
{
    AvbdVelocityAxis axes[3];
    PxVec3 arms[2], normalResponse;
    PxReal inverseMass[2], friction;
};

struct AvbdDeviceContact
{
	PxU32 bodies[2];
	PxVec3 axes[3], normalArms[2], tangentArms[2];
	PxReal offset, normalC0, tangentC0, tangentC1, friction, minForce;
	PxReal restitution, sphereRadius[2];
	PxU32 sphereMask, fresh, previous;
	AvbdDeviceDual initial;
	PxU32 padding[2];
};

struct AvbdInputChunk { PxU32 words[4]; };
struct AvbdInputPatch { AvbdInputChunk value; PxU32 index; };
static_assert(sizeof(AvbdDeviceContact) % sizeof(AvbdInputChunk) == 0, "complete contact input chunks");

struct AvbdContactStepView
{
	AvbdPredictionInput* input;
	AvbdDeviceContact* rows;
	PxU32 *offsets, *incidences, *blocks;
	AvbdInertialMotion* motion;
	AvbdInertialMetric* metric;
	PxTransform* poses;
	AvbdDeviceDual* dual;
	PxU32* invalid;
	const AvbdDeviceHistory* previous;
	AvbdDeviceHistory* next;
	AvbdVelocityLimits* limits;
	AvbdVelocityPair* velocity;
	AvbdVelocityPoint* points;
	AvbdMaterialRow* material;
	PxReal* impulses;
	PxU32* colorOffsets;
	PxU32 *materialOrder, *islandOffsets, *tileLanes, *activeThrough;
	AvbdVelocityTile* tiles;
	PxReal dt, beta, bounceThreshold;
};


} }
#endif
