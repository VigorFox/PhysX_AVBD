// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#ifndef DY_AVBD_VOLUME_TABLE_H
#define DY_AVBD_VOLUME_TABLE_H
#include "avbd/DyAvbdNodalVolume.h"
#include "avbd/AvbdSoftRigidCoupling.h"

namespace physx
{
struct PxgFemOtherContactInfo;
struct PxsMaterialData;
struct PxsDeformableVolumeMaterialData;
class PxgFEMRigidAttachment;
class PxgFEMFEMAttachment;
class PxgFEMCloth;
class PxgSoftBody;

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
struct AvbdVolumeAttach
{
    PxU32 nodes[4];
    PxVec4 weights;
    PxVec3 localAnchor;
    PxU32 body;
    PxVec3 startPoint;
    PxU32 isDynamic;
    PxVec3 targetDisp;
    PxReal rigidMobility;
    PxVec3 reaction;
    PxU32 active;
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
    PxReal linearDamping;
    PxReal elasticityDamping;
    const PxgFEMRigidAttachment* rawAttach;
    const PxU32* activeAttachIds;
    const PxgFEMFEMAttachment* rawVvAttach;
    const PxU32* activeVvIds;
    const PxgFEMFEMAttachment* rawCvAttach;
    const PxU32* activeCvIds;
    const PxgFEMCloth* cloths;
    const PxgSoftBody* allSoftBodies;
    AvbdVolumeAttach* attachments;
    PxU32 attachCount;
    PxU32 nbRigidAttach;
    PxU32 nbVvAttach;
    PxU32 nbCvAttach;
    PxU32 numCloths;
    PxU32 numSoftBodies;
};
}

#endif // DY_AVBD_VOLUME_TABLE_H
