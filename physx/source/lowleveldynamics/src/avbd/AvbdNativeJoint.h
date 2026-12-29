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

#ifndef DY_AVBD_NATIVE_JOINT_H
#define DY_AVBD_NATIVE_JOINT_H
#include "foundation/PxTransform.h"
#include "DyAvbdSupportedDual.h"

namespace physx
{
struct PxgPrePrepDesc;
struct Px1DConstraint;

namespace nativeJoint
{
static constexpr PxU32 kMaxBodiesPerGroup = Dy::jointLane::TreeMetric::Bodies;
static constexpr PxU32 kMaxJointsPerGroup = 3u;
static constexpr PxU32 kMaxPortsPerGroup = 4u;
static constexpr PxU32 kMaxNetEdges32 = 32u;
static constexpr PxU32 kMaxNetEdges128 = 128u;
static constexpr PxU32 kMaxStaticStreamContacts = 256u;
static constexpr PxU32 kMaxGenRowsPerJoint = 12u;
static constexpr PxU32 kMaxGenColors = 32u;
static constexpr PxU32 kMaxGenColorRounds = 64u;

enum Fault : PxU32
{
	scope = 2,
	edge = 4,
	data = 8,
	endpoint = 16,
	overlap = 32,
	contact = 64,
	numerical = 128,
	writeback = 256,
	mismatch = 512,
	preparation = 1024
};

enum Mode : PxU32
{
	eMODE_REJECTED = 0u,
	eMODE_DISJOINT_PAIRS = 1u,
	eMODE_COUPLED_NETWORK = 2u,
	eMODE_GENERAL_COLORED = 3u
};

enum WorkFlags : PxU32
{
	eWORK_STATIC_A = 1u << 0,
	eWORK_STATIC_B = 1u << 1,
	eWORK_KIN_A = 1u << 2,
	eWORK_KIN_B = 1u << 3,
	eWORK_POINT_LOCK = 1u << 4,
	eWORK_DISABLED = 1u << 5,
	eWORK_EXTENDED_LIMITS = 1u << 6,
	eWORK_DRIVE_LIMITS_ARE_FORCES = 1u << 7,
	eWORK_HAS_BREAK = 1u << 8,
	eWORK_HAS_MASS_SCALE = 1u << 9,
	eWORK_CPU_PREPPED = 1u << 10,
	eWORK_ARTIC_EXTERNAL = 1u << 11,
	eWORK_ARTIC_INTERNAL = 1u << 12,
	eWORK_HYBRID_SKIP = 1u << 13,
	eWORK_FS_LOOP = 1u << 14, // Same-tree point lock owned by the reduced-coordinate solve.
	eWORK_FAST_LOCK = 1u << 15 // Pure locked linear + fixed/revolute angular D6 (no limits/drives), zero-scratch refresh.
};

enum GenRowFlags : PxU8
{
	eGEN_ROW_ACTIVE = 1u << 0,
	eGEN_ROW_UNILATERAL = 1u << 1,
	eGEN_ROW_DRIVE = 1u << 2,
	eGEN_ROW_POINT_LOCK = 1u << 3,
	eGEN_ROW_ACCEL_DRIVE = 1u << 4,
	eGEN_ROW_OUTPUT_FORCE = 1u << 5,
	eGEN_ROW_ARTIC_INTERNAL = 1u << 6,
	eGEN_ROW_ARTIC_FLIP = 1u << 7
};

enum GroupNetKind : PxU32
{
	eGROUP_FREE_TREE = 0u,
	eGROUP_NET32 = 1u,
	eGROUP_NET128 = 2u,
	eGROUP_STATIC_STREAM = 3u
};

struct Wrench
{
	PxVec3 force;
	PxVec3 torque;
};

struct Body
{
	PxVec3 p;
	PxQuat q;
	PxVec3 v;
	PxVec3 w;
};

struct Partial
{
	PxVec3 p[2];
	PxQuat q[2];
	PxReal lambda[6];
	PxReal rho[6];
};

struct State
{
	Body end[2];
	PxReal lambda[6];
	PxReal rho[6];
};

struct Work
{
	PxU32 solver[2];
	PxU32 slot;
	PxU32 wb;
	PxU32 locked;
	PxU32 flags;
	PxReal linBreakForce;
	PxReal angBreakForce;
	PxReal invMassScale[4]; // lin0, ang0, lin1, ang1
	Partial partial;
	State next;
	Wrench reaction;
};

struct History
{
	PxU32 node[2];
	PxU32 revision;
	PxU32 mask;
	PxU32 wb;
	PxU32 numRows;
	PxU32 pointInitialized;
	PxU32 pad;
	PxTransform anchor[2];
	PxVec3 pointLocalA;
	PxReal padA;
	PxVec3 pointLocalB;
	PxReal padB;
	PxReal lambda[kMaxGenRowsPerJoint];
	PxReal rho[kMaxGenRowsPerJoint];
};

struct ArtiHistory
{
	PxU32 valid;
	PxU32 revision;
	PxU32 jointType;
	PxU32 motionMask;
	PxReal lambda[kMaxGenRowsPerJoint];
	PxReal rho[6];
	PxReal prevUnwrappedPos[3];
	PxReal pad;
};

struct CoupledGroup
{
	PxU32 bodies[kMaxBodiesPerGroup];
	PxU32 joints[kMaxJointsPerGroup];
	PxU32 portRows[kMaxPortsPerGroup];
	PxU32 numBodies;
	PxU32 numJoints;
	PxU32 numEqRows;
	PxU32 numPorts;
	PxU32 netKind;
	PxU32 netIndex;
	PxU32 portIndex;
	PxU32 starIndex;
};

template <unsigned Limit>
struct CoupledNet
{
	Dy::jointLane::EdgePlanT<Limit> plan;
	PxU32 rowIds[Limit];
	PxU32 groupIds[Limit + 1];
	PxU32 portOffset;
	PxI32 active[Limit];
	PxReal values[3 * Limit];
	PxU8 stick[Limit];
};

struct CoupledJointRows
{
	PxVec3 jLinA[6];
	PxVec3 jAngA[6];
	PxVec3 jAngB[6];
	PxReal error[6];
	PxReal lambda[6];
	PxReal rho[6];
	PxU32 numRows;
	PxU32 bodySlotA;
	PxU32 bodySlotB;
	PxU32 pad;
};

enum GeneralJointFlags : PxU32
{
	eGEN_JOINT_HAS_DRIVE = 1u << 0,
	eGEN_JOINT_POINT_LOCK = 1u << 1,
	eGEN_JOINT_ARTIC_INTERNAL = 1u << 2,
	eGEN_JOINT_FAST_LOCK_ACTIVE = 1u << 3,
	eGEN_JOINT_FIXED_ANG = 1u << 4
};

// Mode C general D6 joint state (all 64 lock masks, static/kinematic endpoints, limits, drives, chains/loops).
struct GeneralJointRows
{
	PxVec3 jLinA[kMaxGenRowsPerJoint];
	PxVec3 jAngA[kMaxGenRowsPerJoint];
	PxVec3 jLinB[kMaxGenRowsPerJoint];
	PxVec3 jAngB[kMaxGenRowsPerJoint];
	PxReal C[kMaxGenRowsPerJoint];
	PxReal C0[kMaxGenRowsPerJoint];
	PxReal lambda[kMaxGenRowsPerJoint];
	PxReal rho[kMaxGenRowsPerJoint];
	PxReal minLambda[kMaxGenRowsPerJoint];
	PxReal maxLambda[kMaxGenRowsPerJoint];
	PxReal driveK[kMaxGenRowsPerJoint];
	PxReal driveDOverDt[kMaxGenRowsPerJoint];
	PxReal driveVelTarget[kMaxGenRowsPerJoint];
	PxReal articTarget[kMaxGenRowsPerJoint];
	PxReal invMob[kMaxGenRowsPerJoint];
	PxVec3 pLinA;
	PxReal pointMinMass;
	PxVec3 pLinB;
	PxReal pointMaxMass;
	PxQuat qLinA;
	PxQuat qLinB;
	PxVec3 body0WorldOffset;
	PxU32 numRows;
	PxVec3 pointLocalA;
	PxU32 jointFlags;
	PxVec3 pointLocalB;
	PxU32 nextFsLoop;
	PxU8 rowFlags[kMaxGenRowsPerJoint];
	PxU8 articAxis[kMaxGenRowsPerJoint];
};

// Per-body auxiliary state for GPU TGS/PGS substep-embedded AVBD Block-GS.
struct EmbeddedBody
{
	PxTransform frameStartPose;
	PxVec3 kinLinVel;
	PxU32 isKinematic;
	PxVec3 kinAngVel;
	PxU32 pad0;
	PxMat33 sqrtInertia0;
	PxVec3 savedP;
	PxU32 pad1;
	PxQuat savedQ;
};

// Per-joint auxiliary state for GPU TGS/PGS substep-embedded AVBD Block-GS
// (PGS cumulative bounds/drive baselines, TGS substep-0 warm-start capture, vel-iter save/restore).
struct EmbeddedJointExtra
{
	PxReal origMinLambda[kMaxGenRowsPerJoint];
	PxReal origMaxLambda[kMaxGenRowsPerJoint];
	PxReal accumLambda[kMaxGenRowsPerJoint];
	PxReal prevDriveForce[kMaxGenRowsPerJoint];
	PxReal driveBaseForce[kMaxGenRowsPerJoint];
	PxReal substep0Lambda[kMaxGenRowsPerJoint];
	PxReal startC0[kMaxGenRowsPerJoint];
	PxReal savedC[kMaxGenRowsPerJoint];
	PxReal savedLambda[kMaxGenRowsPerJoint];
	PxReal savedRho[kMaxGenRowsPerJoint];
	PxReal savedDriveK[kMaxGenRowsPerJoint];
	PxU8 savedRowFlags[kMaxGenRowsPerJoint];
	PxU8 startC0Valid[kMaxGenRowsPerJoint];
	PxVec3 accumLinImpulse;
	PxU32 substep0NbRows;
	PxVec3 accumAngImpulse;
	PxU32 substep0Captured;
	PxU32 finiteSpring;
	PxU32 pad[3];
	PxVec3 armWorldA;
	PxU32 armPad0;
	PxVec3 armWorldB;
	PxU32 armPad1;
};

struct DeviceState
{
	PxU32 mode;
	PxU32 anyContact;
	PxU32 anyShared;
	PxU32 anyGeneral;
	PxU32 numJointGroups;
	PxU32 numGroups;
	PxU32 numNets32;
	PxU32 numNets128;
	PxU32 numPorts;
	PxU32 nextGroupCursor;
	PxU32 numGenActiveBodies;
	PxU32 numGenColors;
	PxU32 genOverflowCount;
	PxU32 genAllPointLock;
	PxU32 genHasHardJoint;
	PxU32 genHasContact;
	PxU32 genConvergedSweeps;
	PxU32 genStepConverged;
};

struct Program
{
	const PxgPrePrepDesc* pre;
	Work* work;
	History* history;
	volatile PxU32* status;
	DeviceState* state;
	PxU32* bodyJointCount;
	PxU32* bodyJointIds;
	PxU32* bodyGroupId;
	CoupledGroup* groups;
	CoupledJointRows* jointRows;
	Dy::jointLane::PortResponse<4>* ports;
	CoupledNet<32>* nets32;
	CoupledNet<128>* nets128;

	// Mode C general colored joint + contact buffers.
	GeneralJointRows* genRows;
	Px1DConstraint* genScratch1d;
	ArtiHistory* artiHistory;
	const PxU32* artiJointOwner; // pairs of (activeArtiIdx, linkId) packed as (activeArtiIdx << 16) | linkId
	PxU32* genBodyJointOffsets;
	PxU32* genBodyJointCursors;
	PxU32* genBodyJointIds;
	PxU32* genActiveBodies;
	PxU32* genBodyColors;
	PxU32* genColorCounts;
	PxU32* genColorRoundCounts;
	PxU32* genColorOffsets;
	PxU32* genColorCursors;
	PxU32* genColorBodies;
	PxU32* genOverflowBodies;
	PxVec3* genChebyPrevP;
	PxVec3* genChebyPrevPrevP;
	PxQuat* genChebyPrevQ;
	PxQuat* genChebyPrevPrevQ;

	// Embedded TGS/PGS Block-GS buffers (NULL in standalone GPU AVBD).
	EmbeddedBody* embedBodies;
	EmbeddedJointExtra* embedExtra;
	PxU32 historySlots;

	PxU32 count;
	PxU32 rigidJointCount;
	PxU32 staticCount;
	PxU32 artiExtJointCount;
	PxU32 artiIntJointCount;
	PxU32 totalRigidJoints;
	PxU32 totalArtiJoints;
	PxU32 maxArtiLinks;
	PxU32 totalArtiHistorySlots;
	PxU32 nodes;
	PxU32 edges;
	PxU32 writebacks;
	PxU32 unsupported;
	PxU32 dense;
	PxU32 revision;
	PxU32 maxGroups;
	PxU32 maxPorts;
	PxU32 maxNets32;
	PxU32 maxNets128;
	PxU32 maxGenJointRefs;
};
} // namespace nativeJoint
} // namespace physx

#endif // DY_AVBD_NATIVE_JOINT_H
