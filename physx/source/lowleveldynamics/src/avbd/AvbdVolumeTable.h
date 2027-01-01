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
struct PxgFemFemContactInfo;
struct PxsMaterialData;
struct PxsDeformableVolumeMaterialData;
struct PxsDeformableSurfaceMaterialData;
class PxgFEMRigidAttachment;
class PxgFEMFEMAttachment;
class PxgFEMCloth;
class PxgSoftBody;

struct AvbdFemContactNp
{
	const PxgFemFemContactInfo* vvInfo;
	const float4* vvNormalPen;
	const float4* vvBary0;
	const float4* vvBary1;
	const PxU32* vvCount;
	PxU32 vvCapacity;

	const PxgFemFemContactInfo* cvInfo;
	const float4* cvNormalPen;
	const float4* cvBary0;
	const float4* cvBary1;
	const PxU32* cvCount;
	PxU32 cvCapacity;

	const PxsDeformableVolumeMaterialData* volMaterials;
	const PxsDeformableSurfaceMaterialData* clothMaterials;
	PxU32 volMaterialCount;
	PxU32 clothMaterialCount;
};

struct AvbdVolumeNp
{
	const PxgFemOtherContactInfo* info;
	const float4* points;
	const float4* normals;
	const float4* barycentrics;
	const PxsMaterialData* rigidMaterials;
	const PxsDeformableVolumeMaterialData* volumeMaterials;
	PxU32 rigidMaterialCount;
	PxU32 volumeMaterialCount;
	PxU32 capacity;
};

// Per-active-volume material & offset metadata uploaded once per step (64 bytes).
PX_ALIGN_PREFIX(16)
struct AvbdVolumeActorDesc
{
	PxVec3 gravity;
	PxReal mu;
	PxReal lambda;
	PxReal linearDamping;
	PxReal elasticityDamping;
	PxReal maxLinearVelocity;
	PxU32 slot;
	PxU32 vertexBase;
	PxU32 vertexCount;
	PxU32 tetBase;
	PxU32 tetCount;
	PxU32 hasElasticDamp;
	PxU32 pad[2];
}
PX_ALIGN_SUFFIX(16);

// Scene-wide batched SoA pool for vertex-colored 3x3 AVBD Neo-Hookean softbodies.
// All active deformable volumes share one contiguous color-bucketed vertex table,
// eliminating per-actor serial cooperative launches and tet-color overflow limits.
struct AvbdGlobalVolumePool
{
	const Dy::AvbdNodalVolumeElement* elements; // totalTets, global vertex indices
	const PxU32* tetActor;                      // totalTets -> active actor index
	const PxU32* vertexTetOffsets;              // totalVerts + 1
	const PxU32* vertexTetRefs;                 // 4 * totalTets: (globalTet << 2) | corner
	const PxU32* vertexActor;                   // totalVerts -> active actor index
	const PxU32* vertexLocalId;                 // totalVerts -> local sim vertex index
	const PxU32* globalColorOrder;              // totalVerts sorted by global vertex color
	const PxU32* globalColorOffsets;            // nbColors + 1
	const AvbdVolumeActorDesc* actors;          // nbActiveActors
	const PxU32* slotToActive;                  // numSoftBodySlots -> active index or PX_MAX_U32

	PxVec3* posStart;                           // totalVerts
	PxVec3* posCurr;                            // totalVerts
	PxVec3* posHat;                             // totalVerts
	PxReal* invMass;                            // totalVerts
	PxReal* vertStiff;                          // totalVerts (nodal elastic stiffness for contact conditioning)
	PxU32* coupleHeads;                         // totalVerts (AvbdGpuCouplingRow list)
	PxU32* femAttachHeads;                      // totalVerts (AvbdGpuFemAttachRow list)
	const AvbdGpuParticleFemVertLoad* particleFemLoads; // totalVerts (O(1) particle-fluid load, NULL if no particles)
	PxReal* tetMinJ;                            // totalTets
	PxMat33* startMetrics;                      // totalTets (NULL when no actor has elasticityDamping)
	PxU32* actorInvalid;                        // nbActiveActors
	PxU32* actorHatBad;                         // nbActiveActors
	volatile PxU32* failure;                    // mapped host failure word

	PxU32 totalVerts;
	PxU32 totalTets;
	PxU32 nbColors;
	PxU32 nbActiveActors;
	PxU32 numSoftBodySlots;
	PxU32 numRigidBodies;
	const PxU32* solverIndices;
	AvbdVolumeNp np;
	const PxU32* rigidContacts;
	const PxU32* volumeContacts;

	const PxgFEMRigidAttachment* rawAttach;
	const PxU32* activeAttachIds;
	PxU32 nbRigidAttach;
};
}

#endif // DY_AVBD_VOLUME_TABLE_H
