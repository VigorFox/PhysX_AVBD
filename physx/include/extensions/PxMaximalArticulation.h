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

#ifndef PX_MAXIMAL_ARTICULATION_H
#define PX_MAXIMAL_ARTICULATION_H

#include "PxPhysXConfig.h"
#include "foundation/PxFlags.h"
#include "foundation/PxTransform.h"
#include "foundation/PxVec3.h"

#if !PX_DOXYGEN
namespace physx
{
#endif

class PxAggregate;
class PxD6Joint;
class PxPhysics;
class PxRigidDynamic;
class PxScene;

class PxMaximalArticulation;
class PxMaximalArticulationLink;
class PxMaximalArticulationJoint;

/**
\brief Configuration flags for a PxMaximalArticulation.

A PxMaximalArticulation represents a multibody mechanism in maximal coordinates:
each link is a PxRigidDynamic and each internal or closed-loop joint is a
GPU-compatible PxD6Joint grouped in a PxAggregate. Because all links and joints
are native rigid bodies and constraints, PxMaximalArticulation runs identically
on CPU/GPU PGS, CPU/GPU TGS, and CPU/GPU AVBD, supports arbitrary closed loops
natively, works with PxDirectGPUAPI, and couples two-way with GPU deformables.
*/
struct PxMaximalArticulationFlag
{
	enum Enum
	{
		/**
		\brief Fix the root link in world space (implemented via kinematic root body).
		*/
		eFIX_BASE					= (1 << 0),

		/**
		\brief Disable collisions between all links belonging to this articulation via PxAggregate.
		*/
		eDISABLE_SELF_COLLISION		= (1 << 1),

		/**
		\brief Enable collisions between directly joined link pairs (when self-collision is enabled).
		*/
		eENABLE_COLLISION_ON_JOINTS	= (1 << 2),

		/**
		\brief Solve this articulation's joints with the substep-embedded AVBD Block-GS solver even when the scene uses PGS or TGS.
		Sets PxConstraintFlag::eFORCE_AVBD_SOLVER on all internal and closed-loop joints.
		*/
		eFORCE_AVBD_SOLVER			= (1 << 3)
	};
};

typedef PxFlags<PxMaximalArticulationFlag::Enum, PxU8> PxMaximalArticulationFlags;
PX_FLAGS_OPERATORS(PxMaximalArticulationFlag::Enum, PxU8)

/**
\brief Joint type for a PxMaximalArticulationJoint.
*/
struct PxMaximalArticulationJointType
{
	enum Enum
	{
		eFIX				= 0,	//!< All 6 DOFs locked
		ePRISMATIC			= 1,	//!< Translational motion along configured linear axes (angular locked)
		eREVOLUTE			= 2,	//!< Single-axis rotation in [-2*Pi, 2*Pi] (linear locked)
		eREVOLUTE_UNWRAPPED	= 3,	//!< Single-axis multi-turn rotation with sliding window tracking (linear locked)
		eSPHERICAL			= 4,	//!< Rotational motion with independent twist and pyramid swing limits (linear locked)
		eD6					= 5,	//!< General 6-DOF maximal joint (arbitrary linear + angular combination)
		eUNDEFINED			= 6
	};
};

/**
\brief Degree-of-freedom axis indices for PxMaximalArticulationJoint.
Ordering matches PxArticulationAxis (angular first, then linear).
*/
struct PxMaximalArticulationAxis
{
	enum Enum
	{
		eTWIST	= 0,	//!< Rotational motion around X axis
		eSWING1	= 1,	//!< Rotational motion around Y axis
		eSWING2	= 2,	//!< Rotational motion around Z axis
		eX		= 3,	//!< Translational motion along X axis
		eY		= 4,	//!< Translational motion along Y axis
		eZ		= 5,	//!< Translational motion along Z axis
		eCOUNT	= 6
	};
};

/**
\brief Motion mode for a single axis of a PxMaximalArticulationJoint.
*/
struct PxMaximalArticulationMotion
{
	enum Enum
	{
		eLOCKED		= 0,
		eLIMITED	= 1,
		eFREE		= 2
	};
};

/**
\brief Drive mode for a single axis of a PxMaximalArticulationJoint.
*/
struct PxMaximalArticulationDriveType
{
	enum Enum
	{
		eFORCE			= 0,
		eACCELERATION	= 1,
		eNONE			= 2
	};
};

/**
\brief Lower and upper joint limit bounds for one axis.
*/
struct PxMaximalArticulationLimit
{
	PxMaximalArticulationLimit() : low(0.0f), high(0.0f) {}
	PxMaximalArticulationLimit(PxReal low_, PxReal high_) : low(low_), high(high_) {}

	PxReal low;
	PxReal high;
};

/**
\brief Implicit spring-damper PD drive parameters for one axis.
*/
struct PxMaximalArticulationDrive
{
	PxMaximalArticulationDrive()
		: stiffness(0.0f)
		, damping(0.0f)
		, maxForce(PX_MAX_F32)
		, driveType(PxMaximalArticulationDriveType::eNONE)
	{}

	PxMaximalArticulationDrive(PxReal stiffness_, PxReal damping_, PxReal maxForce_,
		PxMaximalArticulationDriveType::Enum driveType_ = PxMaximalArticulationDriveType::eFORCE)
		: stiffness(stiffness_)
		, damping(damping_)
		, maxForce(maxForce_)
		, driveType(driveType_)
	{}

	PxReal									stiffness;
	PxReal									damping;
	PxReal									maxForce;
	PxMaximalArticulationDriveType::Enum	driveType;
};

/**
\brief Flags selecting which fields to read or write via PxMaximalArticulationCache.
*/
struct PxMaximalArticulationCacheFlag
{
	enum Enum
	{
		eVELOCITY					= (1 << 0),
		ePOSITION					= (1 << 1),
		eFORCE						= (1 << 2),
		eROOT_TRANSFORM				= (1 << 3),
		eROOT_VELOCITIES			= (1 << 4),
		eLINK_POSE					= (1 << 5),
		eLINK_VELOCITY				= (1 << 6),
		eLINK_INCOMING_JOINT_FORCE	= (1 << 7),
		eJOINT_TARGET_POSITIONS		= (1 << 8),
		eJOINT_TARGET_VELOCITIES	= (1 << 9),
		eALL						= (eVELOCITY | ePOSITION | eFORCE | eROOT_TRANSFORM | eROOT_VELOCITIES |
									   eLINK_POSE | eLINK_VELOCITY | eLINK_INCOMING_JOINT_FORCE |
									   eJOINT_TARGET_POSITIONS | eJOINT_TARGET_VELOCITIES)
	};
};

typedef PxFlags<PxMaximalArticulationCacheFlag::Enum, PxU32> PxMaximalArticulationCacheFlags;
PX_FLAGS_OPERATORS(PxMaximalArticulationCacheFlag::Enum, PxU32)

/**
\brief Structured state cache for reading/writing maximal articulation state in bulk.

Joint arrays are indexed by spanning-tree DOF order (sum of inbound joint DOFs
for links 1..nbLinks-1, in PxMaximalArticulationAxis order per joint).
Link arrays are indexed by link index [0..nbLinks-1].
*/
class PxMaximalArticulationCache
{
public:
	virtual			~PxMaximalArticulationCache() {}
	virtual	void	release() = 0;

	PxReal*			jointPosition;
	PxReal*			jointVelocity;
	PxReal*			jointForce;
	PxReal*			jointTargetPositions;
	PxReal*			jointTargetVelocities;

	PxTransform*	linkPose;
	PxVec3*			linkLinVel;
	PxVec3*			linkAngVel;
	PxVec3*			linkIncomingJointForce;
	PxVec3*			linkIncomingJointTorque;

	PxTransform		rootTransform;
	PxVec3			rootLinVel;
	PxVec3			rootAngVel;

	PxU32			nbLinks;
	PxU32			nbDofs;
};

/**
\brief A joint connecting two links inside a PxMaximalArticulation (tree or closed loop).
*/
class PxMaximalArticulationJoint
{
public:
	virtual	~PxMaximalArticulationJoint() {}

	virtual	PxMaximalArticulationLink&				getParentLink() const = 0;
	virtual	PxMaximalArticulationLink&				getChildLink() const = 0;
	virtual	bool									isLoopJoint() const = 0;

	/**
	\brief Returns the underlying GPU-compatible PxD6Joint backing this joint.
	Can be used with PxDirectGPUAPI::getD6JointData() or advanced D6 queries.
	*/
	virtual	PxD6Joint*								getD6Joint() const = 0;

	virtual	void									setParentPose(const PxTransform& pose) = 0;
	virtual	PxTransform								getParentPose() const = 0;
	virtual	void									setChildPose(const PxTransform& pose) = 0;
	virtual	PxTransform								getChildPose() const = 0;

	virtual	void									setJointType(PxMaximalArticulationJointType::Enum jointType) = 0;
	virtual	PxMaximalArticulationJointType::Enum	getJointType() const = 0;

	virtual	void									setMotion(PxMaximalArticulationAxis::Enum axis, PxMaximalArticulationMotion::Enum motion) = 0;
	virtual	PxMaximalArticulationMotion::Enum		getMotion(PxMaximalArticulationAxis::Enum axis) const = 0;

	virtual	void									setLimitParams(PxMaximalArticulationAxis::Enum axis, const PxMaximalArticulationLimit& limit) = 0;
	virtual	PxMaximalArticulationLimit				getLimitParams(PxMaximalArticulationAxis::Enum axis) const = 0;

	virtual	void									setDriveParams(PxMaximalArticulationAxis::Enum axis, const PxMaximalArticulationDrive& drive) = 0;
	virtual	PxMaximalArticulationDrive				getDriveParams(PxMaximalArticulationAxis::Enum axis) const = 0;

	virtual	void									setDriveTarget(PxMaximalArticulationAxis::Enum axis, PxReal target, bool autowake = true) = 0;
	virtual	PxReal									getDriveTarget(PxMaximalArticulationAxis::Enum axis) const = 0;

	virtual	void									setDriveVelocity(PxMaximalArticulationAxis::Enum axis, PxReal velocity, bool autowake = true) = 0;
	virtual	PxReal									getDriveVelocity(PxMaximalArticulationAxis::Enum axis) const = 0;

	/**
	\brief Sets a persistent generalized force (N) or torque (N*m) applied along the given axis
	during PxMaximalArticulation::preStep(). Positive force accelerates child positively relative to parent.
	*/
	virtual	void									setJointForce(PxMaximalArticulationAxis::Enum axis, PxReal force, bool autowake = true) = 0;
	virtual	PxReal									getJointForce(PxMaximalArticulationAxis::Enum axis) const = 0;

	/**
	\brief Computes the live joint position (m) or angle (rad) along the given axis from current link poses.
	For eREVOLUTE_UNWRAPPED, returns the continuous multi-turn unwrapped angle.
	*/
	virtual	PxReal									getJointPosition(PxMaximalArticulationAxis::Enum axis) const = 0;

	/**
	\brief Computes the live joint relative velocity (m/s or rad/s) along the given axis from current link velocities.
	*/
	virtual	PxReal									getJointVelocity(PxMaximalArticulationAxis::Enum axis) const = 0;

	/**
	\brief Retrieves the constraint force and torque applied by parent onto child, expressed in the child joint frame.
	*/
	virtual	void									getIncomingForce(PxVec3& linear, PxVec3& angular) const = 0;

	virtual	void									setBreakForce(PxReal linear, PxReal angular) = 0;
	virtual	void									getBreakForce(PxReal& linear, PxReal& angular) const = 0;

	virtual	void									setInvMassScale0(PxReal scale) = 0;
	virtual	void									setInvInertiaScale0(PxReal scale) = 0;
	virtual	void									setInvMassScale1(PxReal scale) = 0;
	virtual	void									setInvInertiaScale1(PxReal scale) = 0;

	virtual	PxU32									getDofCount() const = 0;
};

/**
\brief A rigid body link belonging to a PxMaximalArticulation.
*/
class PxMaximalArticulationLink
{
public:
	virtual	~PxMaximalArticulationLink() {}

	virtual	PxMaximalArticulation&			getArticulation() const = 0;

	/**
	\brief Returns the underlying PxRigidDynamic backing this link.
	Use this to attach shapes, compute mass/inertia, access getGPUIndex() for Direct GPU API,
	or attach soft-body constraints.
	*/
	virtual	PxRigidDynamic&					getRigidDynamic() const = 0;

	virtual	PxMaximalArticulationLink*		getParent() const = 0;
	virtual	PxMaximalArticulationJoint*		getInboundJoint() const = 0;

	virtual	PxU32							getLinkIndex() const = 0;
	virtual	PxU32							getInboundJointDof() const = 0;
	virtual	PxU32							getInboundJointDofOffset() const = 0;

	virtual	PxU32							getNbChildren() const = 0;
	virtual	PxU32							getChildren(PxMaximalArticulationLink** userBuffer, PxU32 bufferSize, PxU32 startIndex = 0) const = 0;

	virtual	PxTransform						getGlobalPose() const = 0;
	virtual	void							setGlobalPose(const PxTransform& pose, bool autowake = true) = 0;
	virtual	PxVec3							getLinearVelocity() const = 0;
	virtual	void							setLinearVelocity(const PxVec3& velocity, bool autowake = true) = 0;
	virtual	PxVec3							getAngularVelocity() const = 0;
	virtual	void							setAngularVelocity(const PxVec3& velocity, bool autowake = true) = 0;

	/**
	\brief Retrieves the inbound joint force and torque applied to this link, expressed in the child joint frame.
	Returns zero vectors for the root link.
	*/
	virtual	void							getIncomingJointForce(PxVec3& linear, PxVec3& angular) const = 0;
};

/**
\brief Solver-agnostic maximal-coordinate multibody articulation with native closed loops.

Works across CPU/GPU PGS, CPU/GPU TGS, and CPU/GPU AVBD without solver-specific branches.
*/
class PxMaximalArticulation
{
public:
	PxMaximalArticulation() : userData(NULL) {}
	virtual	~PxMaximalArticulation() {}

	void*							userData;	//!< user can assign this to whatever, usually to create a 1:1 relationship with a user object.

	/**
	\brief Removes the articulation from any scene and releases all links, joints, and aggregates.
	*/
	virtual	void							release() = 0;

	virtual	PxPhysics&						getPhysics() const = 0;
	virtual	PxScene*						getScene() const = 0;
	virtual	PxAggregate*					getAggregate() const = 0;

	virtual	void							setArticulationFlags(PxMaximalArticulationFlags flags) = 0;
	virtual	void							setArticulationFlag(PxMaximalArticulationFlag::Enum flag, bool value) = 0;
	virtual	PxMaximalArticulationFlags		getArticulationFlags() const = 0;

	/**
	\brief Creates a link in the articulation.
	Pass parent == NULL for the first (root) link, and a valid existing link in this articulation for all subsequent links.
	*/
	virtual	PxMaximalArticulationLink*		createLink(PxMaximalArticulationLink* parent, const PxTransform& pose) = 0;

	/**
	\brief Creates a native closed-loop joint between any two links in this articulation.
	*/
	virtual	PxMaximalArticulationJoint*		createLoopJoint(PxMaximalArticulationLink& link0, const PxTransform& localFrame0,
												PxMaximalArticulationLink& link1, const PxTransform& localFrame1) = 0;

	virtual	PxU32							getNbLinks() const = 0;
	virtual	PxU32							getLinks(PxMaximalArticulationLink** userBuffer, PxU32 bufferSize, PxU32 startIndex = 0) const = 0;
	virtual	PxMaximalArticulationLink*		getRootLink() const = 0;

	virtual	PxU32							getNbLoopJoints() const = 0;
	virtual	PxU32							getLoopJoints(PxMaximalArticulationJoint** userBuffer, PxU32 bufferSize, PxU32 startIndex = 0) const = 0;

	/**
	\brief Returns total spanning-tree DOFs (sum of inbound joint DOFs for links 1..nbLinks-1).
	*/
	virtual	PxU32							getDofs() const = 0;

	/**
	\brief Inserts all links (grouped in a PxAggregate) and joints into the scene.
	*/
	virtual	bool							addToScene(PxScene& scene) = 0;

	/**
	\brief Removes the articulation aggregate and all links/joints from its current scene.
	*/
	virtual	void							removeFromScene() = 0;

	/**
	\brief Synchronizes per-step maximal articulation features before PxScene::simulate():
	- Updates sliding-window re-centering for eREVOLUTE_UNWRAPPED multi-turn joints.
	- Applies persistent generalized joint forces/torques configured via setJointForce().
	Safe and lightweight to call before every simulate() call on all solvers (PGS, TGS, AVBD, CPU & GPU).
	*/
	virtual	void							preStep() = 0;

	virtual	void							setSolverIterationCounts(PxU32 minPositionIters, PxU32 minVelocityIters = 1) = 0;
	virtual	void							getSolverIterationCounts(PxU32& minPositionIters, PxU32& minVelocityIters) const = 0;

	virtual	void							setSleepThreshold(PxReal threshold) = 0;
	virtual	PxReal							getSleepThreshold() const = 0;
	virtual	void							setStabilizationThreshold(PxReal threshold) = 0;
	virtual	PxReal							getStabilizationThreshold() const = 0;
	virtual	void							setWakeCounter(PxReal wakeCounterValue) = 0;
	virtual	PxReal							getWakeCounter() const = 0;
	virtual	void							wakeUp() = 0;
	virtual	void							putToSleep() = 0;
	virtual	bool							isSleeping() const = 0;

	virtual	void							setMaxLinearVelocity(PxReal maxLinVel) = 0;
	virtual	void							setMaxAngularVelocity(PxReal maxAngVel) = 0;
	virtual	void							setMaxDepenetrationVelocity(PxReal maxDepenVel) = 0;

	virtual	PxMaximalArticulationCache*		createCache() const = 0;
	virtual	void							copyInternalStateToCache(PxMaximalArticulationCache& cache, PxMaximalArticulationCacheFlags flags) const = 0;
	virtual	void							applyCache(PxMaximalArticulationCache& cache, PxMaximalArticulationCacheFlags flags, bool autowake = true) = 0;
};

/**
\brief Creates a standalone maximal-coordinate articulation backed by PxRigidDynamic, PxD6Joint, and PxAggregate.
*/
PxMaximalArticulation* PxCreateMaximalArticulation(PxPhysics& physics);

#if !PX_DOXYGEN
} // namespace physx
#endif

#endif
