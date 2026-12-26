// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "avbd/DyAvbdNodalVolume.h"
#include "avbd/AvbdSoftRigidCoupling.h"

namespace physx
{
struct PxgFemOtherContactInfo;
struct PxsMaterialData;
struct PxsDeformableVolumeMaterialData;

// A packed contact in the same displacement coordinates as the material.
// reaction is dt times impulse. It belongs to this witness for one step.
struct AvbdVolumeContact
{
    PxVec3 normal;
    PxReal gap;
    PxVec4 weights;
    PxVec3 reaction;
    PxReal friction;
    PxU32 next, vertex;
    PxVec3 localArm;
    PxU32 body;
    PxVec3 startPoint;
    PxReal rigidMobility;
    PxVec3 rigidDisp;
    PxU32 isDynamic;
};
struct AvbdVolumeNp
{
    const PxgFemOtherContactInfo* info;
    const float4 *points, *normals, *barycentrics;
    const PxsMaterialData* rigidMaterials;
    const PxsDeformableVolumeMaterialData* volumeMaterials;
    PxU32 rigidMaterialCount, volumeMaterialCount, capacity;
};
struct AvbdVolumeTable
{
    enum { MaxColors=32, MaxValence=64, MaxContactsPerTet=32 };
    const Dy::AvbdNodalVolumeElement* elements;
    const PxU32* colors;
    PxMat33* stress;
    PxVec3* motion;
    PxU32 slot, count, rows, nbColors;
    PxReal mu, lambda;
    PxVec3 gravity;
    const PxU32 *rigidContacts, *volumeContacts;
    AvbdVolumeNp np;
    const PxU32 *tetColors, *tetToSorted;
    AvbdVolumeContact* contacts;
    PxU32 *heads, *activeTets, *activeCounts, *stats;
    PxU32 *support, *activeVertices;
    PxU32* invalid;
    volatile PxU32* failure;
    const PxU32* solverIndices;
    AvbdSoftRigidAccum* rigidAccum;
    PxU32* dynamicCount;
    PxU32 numRigidBodies;
    PxU32 hasJoints;
};
}
