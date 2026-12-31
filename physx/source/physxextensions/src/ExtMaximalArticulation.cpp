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

#include "extensions/PxMaximalArticulation.h"
#include "extensions/PxD6Joint.h"
#include "extensions/PxRigidBodyExt.h"
#include "foundation/PxArray.h"
#include "foundation/PxFoundation.h"
#include "foundation/PxMath.h"
#include "foundation/PxMathUtils.h"
#include "foundation/PxUserAllocated.h"
#include "PxAggregate.h"
#include "PxConstraint.h"
#include "PxPhysics.h"
#include "PxRigidDynamic.h"
#include "PxScene.h"

namespace physx
{
namespace Ext
{

namespace
{

PX_FORCE_INLINE PxD6Motion::Enum toD6Motion(PxMaximalArticulationMotion::Enum m)
{
	switch(m)
	{
	case PxMaximalArticulationMotion::eLOCKED:  return PxD6Motion::eLOCKED;
	case PxMaximalArticulationMotion::eLIMITED: return PxD6Motion::eLIMITED;
	case PxMaximalArticulationMotion::eFREE:    return PxD6Motion::eFREE;
	}
	return PxD6Motion::eLOCKED;
}

PX_FORCE_INLINE PxD6Axis::Enum toD6Axis(PxMaximalArticulationAxis::Enum a)
{
	switch(a)
	{
	case PxMaximalArticulationAxis::eTWIST:  return PxD6Axis::eTWIST;
	case PxMaximalArticulationAxis::eSWING1: return PxD6Axis::eSWING1;
	case PxMaximalArticulationAxis::eSWING2: return PxD6Axis::eSWING2;
	case PxMaximalArticulationAxis::eX:      return PxD6Axis::eX;
	case PxMaximalArticulationAxis::eY:      return PxD6Axis::eY;
	case PxMaximalArticulationAxis::eZ:      return PxD6Axis::eZ;
	case PxMaximalArticulationAxis::eCOUNT:  break;
	}
	return PxD6Axis::eX;
}

PX_FORCE_INLINE PxD6Drive::Enum toD6Drive(PxMaximalArticulationAxis::Enum a)
{
	switch(a)
	{
	case PxMaximalArticulationAxis::eTWIST:  return PxD6Drive::eTWIST;
	case PxMaximalArticulationAxis::eSWING1: return PxD6Drive::eSWING1;
	case PxMaximalArticulationAxis::eSWING2: return PxD6Drive::eSWING2;
	case PxMaximalArticulationAxis::eX:      return PxD6Drive::eX;
	case PxMaximalArticulationAxis::eY:      return PxD6Drive::eY;
	case PxMaximalArticulationAxis::eZ:      return PxD6Drive::eZ;
	case PxMaximalArticulationAxis::eCOUNT:  break;
	}
	return PxD6Drive::eX;
}

PX_FORCE_INLINE PxVec3 axisUnitVector(PxU32 axisIdx)
{
	switch(axisIdx)
	{
	case PxMaximalArticulationAxis::eTWIST:
	case PxMaximalArticulationAxis::eX:      return PxVec3(1.0f, 0.0f, 0.0f);
	case PxMaximalArticulationAxis::eSWING1:
	case PxMaximalArticulationAxis::eY:      return PxVec3(0.0f, 1.0f, 0.0f);
	case PxMaximalArticulationAxis::eSWING2:
	case PxMaximalArticulationAxis::eZ:      return PxVec3(0.0f, 0.0f, 1.0f);
	default:                                 return PxVec3(1.0f, 0.0f, 0.0f);
	}
}

PX_FORCE_INLINE PxQuat revoluteAxisPerm(PxU32 angAxisIdx)
{
	// Permutes local +X onto the requested revolute axis (0:X, 1:Y, 2:Z)
	// so every revolute joint maps onto PxD6Axis::eTWIST with exact asymmetric limits and 1D twist drive.
	if(angAxisIdx == 1u)
		return PxQuat(PxHalfPi, PxVec3(0.0f, 0.0f, 1.0f));
	if(angAxisIdx == 2u)
		return PxQuat(-PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f));
	return PxQuat(PxIdentity);
}

PX_FORCE_INLINE PxReal computeTwistAngle(const PxQuat& twistIn)
{
	PxQuat twist = twistIn;
	const PxReal mag = twist.magnitude();
	if(mag > 1.0e-8f)
		twist *= (1.0f / mag);
	else
		return 0.0f;
	if(twist.w < 0.0f)
		twist = -twist;
	PxReal angle = twist.getAngle();
	if(twist.x < 0.0f)
		angle = -angle;
	return angle;
}

PX_FORCE_INLINE PxReal computeSwingAngle(PxReal swingYZ, PxReal swingW)
{
	return 4.0f * PxAtan2(swingYZ, 1.0f + swingW);
}

PX_FORCE_INLINE PxReal unwrapAngleNear(PxReal rawAngle, PxReal reference)
{
	PxReal delta = rawAngle - reference;
	delta -= PxTwoPi * PxFloor((delta + PxPi) / PxTwoPi);
	return reference + delta;
}

PX_FORCE_INLINE PxD6JointDrive makeD6Drive(const PxMaximalArticulationDrive& d)
{
	if(d.driveType == PxMaximalArticulationDriveType::eNONE || (d.stiffness <= 0.0f && d.damping <= 0.0f))
		return PxD6JointDrive(0.0f, 0.0f, 0.0f, false);

	PxD6JointDrive out(d.stiffness, d.damping, PxMax(0.0f, d.maxForce), d.driveType == PxMaximalArticulationDriveType::eACCELERATION);
	out.flags |= PxD6JointDriveFlag::eOUTPUT_FORCE;
	return out;
}

PX_FORCE_INLINE bool isDynamicNonKinematic(const PxRigidDynamic& actor)
{
	return !(actor.getRigidBodyFlags() & PxRigidBodyFlag::eKINEMATIC);
}

} // anonymous namespace

class MaximalArticulation;
class MaximalArticulationLink;
class MaximalArticulationJoint;

class MaximalArticulationCache : public PxMaximalArticulationCache, public PxUserAllocated
{
	PX_NOCOPY(MaximalArticulationCache)
public:
	MaximalArticulationCache(PxU32 links, PxU32 dofs)
	{
		nbLinks = links;
		nbDofs = dofs;
		rootTransform = PxTransform(PxIdentity);
		rootLinVel = PxVec3(0.0f);
		rootAngVel = PxVec3(0.0f);

		mJointPosition.resize(dofs, 0.0f);
		mJointVelocity.resize(dofs, 0.0f);
		mJointForce.resize(dofs, 0.0f);
		mJointTargetPositions.resize(dofs, 0.0f);
		mJointTargetVelocities.resize(dofs, 0.0f);

		mLinkPose.resize(links, PxTransform(PxIdentity));
		mLinkLinVel.resize(links, PxVec3(0.0f));
		mLinkAngVel.resize(links, PxVec3(0.0f));
		mLinkIncomingForce.resize(links, PxVec3(0.0f));
		mLinkIncomingTorque.resize(links, PxVec3(0.0f));

		jointPosition = dofs ? mJointPosition.begin() : NULL;
		jointVelocity = dofs ? mJointVelocity.begin() : NULL;
		jointForce = dofs ? mJointForce.begin() : NULL;
		jointTargetPositions = dofs ? mJointTargetPositions.begin() : NULL;
		jointTargetVelocities = dofs ? mJointTargetVelocities.begin() : NULL;

		linkPose = links ? mLinkPose.begin() : NULL;
		linkLinVel = links ? mLinkLinVel.begin() : NULL;
		linkAngVel = links ? mLinkAngVel.begin() : NULL;
		linkIncomingJointForce = links ? mLinkIncomingForce.begin() : NULL;
		linkIncomingJointTorque = links ? mLinkIncomingTorque.begin() : NULL;
	}

	virtual void release() PX_OVERRIDE
	{
		PX_DELETE_THIS;
	}

private:
	PxArray<PxReal>			mJointPosition;
	PxArray<PxReal>			mJointVelocity;
	PxArray<PxReal>			mJointForce;
	PxArray<PxReal>			mJointTargetPositions;
	PxArray<PxReal>			mJointTargetVelocities;

	PxArray<PxTransform>	mLinkPose;
	PxArray<PxVec3>			mLinkLinVel;
	PxArray<PxVec3>			mLinkAngVel;
	PxArray<PxVec3>			mLinkIncomingForce;
	PxArray<PxVec3>			mLinkIncomingTorque;
};

class MaximalArticulationJoint : public PxMaximalArticulationJoint, public PxUserAllocated
{
	PX_NOCOPY(MaximalArticulationJoint)
public:
	MaximalArticulationJoint(MaximalArticulation& artic, MaximalArticulationLink& parent, MaximalArticulationLink& child,
		const PxTransform& parentPose, const PxTransform& childPose, bool isLoop);
	virtual ~MaximalArticulationJoint();

	virtual PxMaximalArticulationLink&				getParentLink() const PX_OVERRIDE;
	virtual PxMaximalArticulationLink&				getChildLink() const PX_OVERRIDE;
	virtual bool									isLoopJoint() const PX_OVERRIDE { return mIsLoop; }
	virtual PxD6Joint*								getD6Joint() const PX_OVERRIDE { return mD6; }

	virtual void									setParentPose(const PxTransform& pose) PX_OVERRIDE;
	virtual PxTransform								getParentPose() const PX_OVERRIDE { return mParentPose; }
	virtual void									setChildPose(const PxTransform& pose) PX_OVERRIDE;
	virtual PxTransform								getChildPose() const PX_OVERRIDE { return mChildPose; }

	virtual void									setJointType(PxMaximalArticulationJointType::Enum jointType) PX_OVERRIDE;
	virtual PxMaximalArticulationJointType::Enum	getJointType() const PX_OVERRIDE { return mType; }

	virtual void									setMotion(PxMaximalArticulationAxis::Enum axis, PxMaximalArticulationMotion::Enum motion) PX_OVERRIDE;
	virtual PxMaximalArticulationMotion::Enum		getMotion(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE { return mMotion[axis]; }

	virtual void									setLimitParams(PxMaximalArticulationAxis::Enum axis, const PxMaximalArticulationLimit& limit) PX_OVERRIDE;
	virtual PxMaximalArticulationLimit				getLimitParams(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE { return mLimits[axis]; }

	virtual void									setDriveParams(PxMaximalArticulationAxis::Enum axis, const PxMaximalArticulationDrive& drive) PX_OVERRIDE;
	virtual PxMaximalArticulationDrive				getDriveParams(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE { return mDrives[axis]; }

	virtual void									setDriveTarget(PxMaximalArticulationAxis::Enum axis, PxReal target, bool autowake = true) PX_OVERRIDE;
	virtual PxReal									getDriveTarget(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE { return mDriveTarget[axis]; }

	virtual void									setDriveVelocity(PxMaximalArticulationAxis::Enum axis, PxReal velocity, bool autowake = true) PX_OVERRIDE;
	virtual PxReal									getDriveVelocity(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE { return mDriveVelocity[axis]; }

	virtual void									setJointForce(PxMaximalArticulationAxis::Enum axis, PxReal force, bool autowake = true) PX_OVERRIDE;
	virtual PxReal									getJointForce(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE { return mJointForce[axis]; }

	virtual PxReal									getJointPosition(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE;
	virtual PxReal									getJointVelocity(PxMaximalArticulationAxis::Enum axis) const PX_OVERRIDE;

	virtual void									getIncomingForce(PxVec3& linear, PxVec3& angular) const PX_OVERRIDE;

	virtual void									setBreakForce(PxReal linear, PxReal angular) PX_OVERRIDE;
	virtual void									getBreakForce(PxReal& linear, PxReal& angular) const PX_OVERRIDE;

	virtual void									setInvMassScale0(PxReal scale) PX_OVERRIDE;
	virtual void									setInvInertiaScale0(PxReal scale) PX_OVERRIDE;
	virtual void									setInvMassScale1(PxReal scale) PX_OVERRIDE;
	virtual void									setInvInertiaScale1(PxReal scale) PX_OVERRIDE;

	virtual PxU32									getDofCount() const PX_OVERRIDE;

	PxU32											getActiveAxisMask() const;
	PxU32											getActiveRevoluteAxis() const;
	void											syncToD6(bool forceRecenterWindow = false);
	void											setCollisionEnabled(bool enabled);
	void											setForceAvbdSolver(bool enabled);
	void											preStep();
	void											resetUnwrappedAngle(PxReal angle);
	void											destroyD6();

private:
	void											updateUnwrappedAngleConst() const;
	void											wakeEndpointsIfNeeded(bool autowake);

	MaximalArticulation&							mArticulation;
	MaximalArticulationLink&						mParent;
	MaximalArticulationLink&						mChild;
	PxD6Joint*										mD6;
	PxTransform										mParentPose;
	PxTransform										mChildPose;
	PxMaximalArticulationJointType::Enum			mType;
	PxMaximalArticulationMotion::Enum				mMotion[PxMaximalArticulationAxis::eCOUNT];
	PxMaximalArticulationLimit						mLimits[PxMaximalArticulationAxis::eCOUNT];
	PxMaximalArticulationDrive						mDrives[PxMaximalArticulationAxis::eCOUNT];
	PxReal											mDriveTarget[PxMaximalArticulationAxis::eCOUNT];
	PxReal											mDriveVelocity[PxMaximalArticulationAxis::eCOUNT];
	PxReal											mJointForce[PxMaximalArticulationAxis::eCOUNT];
	mutable PxReal									mUnwrappedAngle;
	mutable bool									mUnwrappedInitialized;
	PxReal											mWindowCenter;
	bool											mIsLoop;
};

class MaximalArticulationLink : public PxMaximalArticulationLink, public PxUserAllocated
{
	PX_NOCOPY(MaximalArticulationLink)
public:
	MaximalArticulationLink(MaximalArticulation& artic, PxRigidDynamic* actor, MaximalArticulationLink* parent, PxU32 index)
		: mArticulation(artic)
		, mActor(actor)
		, mParent(parent)
		, mInboundJoint(NULL)
		, mIndex(index)
	{}

	virtual ~MaximalArticulationLink() {}

	virtual PxMaximalArticulation&			getArticulation() const PX_OVERRIDE;
	virtual PxRigidDynamic&					getRigidDynamic() const PX_OVERRIDE { return *mActor; }
	virtual PxMaximalArticulationLink*		getParent() const PX_OVERRIDE { return mParent; }
	virtual PxMaximalArticulationJoint*		getInboundJoint() const PX_OVERRIDE { return mInboundJoint; }
	virtual PxU32							getLinkIndex() const PX_OVERRIDE { return mIndex; }
	virtual PxU32							getInboundJointDof() const PX_OVERRIDE;
	virtual PxU32							getInboundJointDofOffset() const PX_OVERRIDE;
	virtual PxU32							getNbChildren() const PX_OVERRIDE { return mChildren.size(); }
	virtual PxU32							getChildren(PxMaximalArticulationLink** userBuffer, PxU32 bufferSize, PxU32 startIndex = 0) const PX_OVERRIDE;

	virtual PxTransform						getGlobalPose() const PX_OVERRIDE { return mActor->getGlobalPose(); }
	virtual void							setGlobalPose(const PxTransform& pose, bool autowake = true) PX_OVERRIDE;
	virtual PxVec3							getLinearVelocity() const PX_OVERRIDE { return mActor->getLinearVelocity(); }
	virtual void							setLinearVelocity(const PxVec3& velocity, bool autowake = true) PX_OVERRIDE;
	virtual PxVec3							getAngularVelocity() const PX_OVERRIDE { return mActor->getAngularVelocity(); }
	virtual void							setAngularVelocity(const PxVec3& velocity, bool autowake = true) PX_OVERRIDE;
	virtual void							getIncomingJointForce(PxVec3& linear, PxVec3& angular) const PX_OVERRIDE;

	void									setInboundJoint(MaximalArticulationJoint* joint) { mInboundJoint = joint; }
	MaximalArticulationJoint*				getInboundJointInternal() const { return mInboundJoint; }
	void									addChild(MaximalArticulationLink* child) { mChildren.pushBack(child); }
	void									removeLastChild() { if(!mChildren.empty()) mChildren.popBack(); }
	PxRigidDynamic*							getActorPtr() const { return mActor; }

private:
	MaximalArticulation&					mArticulation;
	PxRigidDynamic*							mActor;
	MaximalArticulationLink*				mParent;
	MaximalArticulationJoint*				mInboundJoint;
	PxArray<MaximalArticulationLink*>		mChildren;
	PxU32									mIndex;
};

class MaximalArticulation : public PxMaximalArticulation, public PxUserAllocated
{
	PX_NOCOPY(MaximalArticulation)
public:
	explicit MaximalArticulation(PxPhysics& physics)
		: mPhysics(physics)
		, mAggregate(NULL)
		, mFlags(0)
		, mMinPosIters(8u)
		, mMinVelIters(1u)
		, mSleepThreshold(0.005f)
		, mStabilizationThreshold(0.0025f)
		, mWakeCounter(0.4f)
		, mMaxLinVel(PX_MAX_F32)
		, mMaxAngVel(100.0f)
		, mMaxDepenVel(PX_MAX_F32)
		, mHasCustomSleepThreshold(false)
		, mHasCustomStabilizationThreshold(false)
		, mHasCustomWakeCounter(false)
		, mHasCustomMaxLinVel(false)
		, mHasCustomMaxAngVel(false)
		, mHasCustomMaxDepenVel(false)
	{}

	virtual ~MaximalArticulation() {}

	virtual void							release() PX_OVERRIDE;
	virtual PxPhysics&						getPhysics() const PX_OVERRIDE { return mPhysics; }
	virtual PxScene*						getScene() const PX_OVERRIDE;
	virtual PxAggregate*					getAggregate() const PX_OVERRIDE { return mAggregate; }

	virtual void							setArticulationFlags(PxMaximalArticulationFlags flags) PX_OVERRIDE;
	virtual void							setArticulationFlag(PxMaximalArticulationFlag::Enum flag, bool value) PX_OVERRIDE;
	virtual PxMaximalArticulationFlags		getArticulationFlags() const PX_OVERRIDE { return mFlags; }

	virtual PxMaximalArticulationLink*		createLink(PxMaximalArticulationLink* parent, const PxTransform& pose) PX_OVERRIDE;
	virtual PxMaximalArticulationJoint*		createLoopJoint(PxMaximalArticulationLink& link0, const PxTransform& localFrame0,
												PxMaximalArticulationLink& link1, const PxTransform& localFrame1) PX_OVERRIDE;

	virtual PxU32							getNbLinks() const PX_OVERRIDE { return mLinks.size(); }
	virtual PxU32							getLinks(PxMaximalArticulationLink** userBuffer, PxU32 bufferSize, PxU32 startIndex = 0) const PX_OVERRIDE;
	virtual PxMaximalArticulationLink*		getRootLink() const PX_OVERRIDE { return mLinks.empty() ? NULL : mLinks[0]; }

	virtual PxU32							getNbLoopJoints() const PX_OVERRIDE { return mLoopJoints.size(); }
	virtual PxU32							getLoopJoints(PxMaximalArticulationJoint** userBuffer, PxU32 bufferSize, PxU32 startIndex = 0) const PX_OVERRIDE;

	virtual PxU32							getDofs() const PX_OVERRIDE;

	virtual bool							addToScene(PxScene& scene) PX_OVERRIDE;
	virtual void							removeFromScene() PX_OVERRIDE;
	virtual void							preStep() PX_OVERRIDE;

	virtual void							setSolverIterationCounts(PxU32 minPositionIters, PxU32 minVelocityIters = 1) PX_OVERRIDE;
	virtual void							getSolverIterationCounts(PxU32& minPositionIters, PxU32& minVelocityIters) const PX_OVERRIDE;

	virtual void							setSleepThreshold(PxReal threshold) PX_OVERRIDE;
	virtual PxReal							getSleepThreshold() const PX_OVERRIDE { return mSleepThreshold; }
	virtual void							setStabilizationThreshold(PxReal threshold) PX_OVERRIDE;
	virtual PxReal							getStabilizationThreshold() const PX_OVERRIDE { return mStabilizationThreshold; }
	virtual void							setWakeCounter(PxReal wakeCounterValue) PX_OVERRIDE;
	virtual PxReal							getWakeCounter() const PX_OVERRIDE { return mWakeCounter; }
	virtual void							wakeUp() PX_OVERRIDE;
	virtual void							putToSleep() PX_OVERRIDE;
	virtual bool							isSleeping() const PX_OVERRIDE;

	virtual void							setMaxLinearVelocity(PxReal maxLinVel) PX_OVERRIDE;
	virtual void							setMaxAngularVelocity(PxReal maxAngVel) PX_OVERRIDE;
	virtual void							setMaxDepenetrationVelocity(PxReal maxDepenVel) PX_OVERRIDE;

	virtual PxMaximalArticulationCache*		createCache() const PX_OVERRIDE;
	virtual void							copyInternalStateToCache(PxMaximalArticulationCache& cache, PxMaximalArticulationCacheFlags flags) const PX_OVERRIDE;
	virtual void							applyCache(PxMaximalArticulationCache& cache, PxMaximalArticulationCacheFlags flags, bool autowake = true) PX_OVERRIDE;

	PxU32									computeInboundDofOffset(PxU32 linkIndex) const;

private:
	void									applyActorProperties(PxRigidDynamic& actor, bool isRoot);

	PxPhysics&								mPhysics;
	PxAggregate*							mAggregate;
	PxMaximalArticulationFlags				mFlags;

	PxArray<MaximalArticulationLink*>		mLinks;
	PxArray<MaximalArticulationJoint*>		mTreeJoints;
	PxArray<MaximalArticulationJoint*>		mLoopJoints;

	PxU32									mMinPosIters;
	PxU32									mMinVelIters;
	PxReal									mSleepThreshold;
	PxReal									mStabilizationThreshold;
	PxReal									mWakeCounter;
	PxReal									mMaxLinVel;
	PxReal									mMaxAngVel;
	PxReal									mMaxDepenVel;
	bool									mHasCustomSleepThreshold;
	bool									mHasCustomStabilizationThreshold;
	bool									mHasCustomWakeCounter;
	bool									mHasCustomMaxLinVel;
	bool									mHasCustomMaxAngVel;
	bool									mHasCustomMaxDepenVel;
};

///////////////////////////////////////////////////////////////////////////////
// MaximalArticulationJoint
///////////////////////////////////////////////////////////////////////////////

MaximalArticulationJoint::MaximalArticulationJoint(MaximalArticulation& artic, MaximalArticulationLink& parent,
	MaximalArticulationLink& child, const PxTransform& parentPose, const PxTransform& childPose, bool isLoop)
	: mArticulation(artic)
	, mParent(parent)
	, mChild(child)
	, mD6(NULL)
	, mParentPose(parentPose)
	, mChildPose(childPose)
	, mType(PxMaximalArticulationJointType::eFIX)
	, mUnwrappedAngle(0.0f)
	, mUnwrappedInitialized(false)
	, mWindowCenter(0.0f)
	, mIsLoop(isLoop)
{
	for(PxU32 i = 0u; i < PxMaximalArticulationAxis::eCOUNT; ++i)
	{
		mMotion[i] = PxMaximalArticulationMotion::eLOCKED;
		mLimits[i] = PxMaximalArticulationLimit(0.0f, 0.0f);
		mDrives[i] = PxMaximalArticulationDrive();
		mDriveTarget[i] = 0.0f;
		mDriveVelocity[i] = 0.0f;
		mJointForce[i] = 0.0f;
	}

	mD6 = PxD6JointCreate(artic.getPhysics(), &parent.getRigidDynamic(), parentPose, &child.getRigidDynamic(), childPose);
	if(mD6)
	{
		mD6->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES, true);
		const bool enableCollision = artic.getArticulationFlags().isSet(PxMaximalArticulationFlag::eENABLE_COLLISION_ON_JOINTS);
		mD6->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, enableCollision);
		const bool forceAvbd = artic.getArticulationFlags().isSet(PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER);
		mD6->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, forceAvbd);
		mD6->setAngularDriveConfig(PxD6AngularDriveConfig::eSWING_TWIST);
		syncToD6(true);
	}
}

MaximalArticulationJoint::~MaximalArticulationJoint()
{
	destroyD6();
}

void MaximalArticulationJoint::destroyD6()
{
	if(mD6)
	{
		mD6->release();
		mD6 = NULL;
	}
}

PxMaximalArticulationLink& MaximalArticulationJoint::getParentLink() const
{
	return mParent;
}

PxMaximalArticulationLink& MaximalArticulationJoint::getChildLink() const
{
	return mChild;
}

void MaximalArticulationJoint::wakeEndpointsIfNeeded(bool autowake)
{
	if(!autowake || !mArticulation.getScene())
		return;
	PxRigidDynamic& a0 = mParent.getRigidDynamic();
	PxRigidDynamic& a1 = mChild.getRigidDynamic();
	if(isDynamicNonKinematic(a0))
		a0.wakeUp();
	if(isDynamicNonKinematic(a1))
		a1.wakeUp();
}

void MaximalArticulationJoint::setParentPose(const PxTransform& pose)
{
	PX_CHECK_AND_RETURN(pose.isSane(), "PxMaximalArticulationJoint::setParentPose: pose is not valid.");
	mParentPose = pose;
	syncToD6(true);
}

void MaximalArticulationJoint::setChildPose(const PxTransform& pose)
{
	PX_CHECK_AND_RETURN(pose.isSane(), "PxMaximalArticulationJoint::setChildPose: pose is not valid.");
	mChildPose = pose;
	syncToD6(true);
}

void MaximalArticulationJoint::setJointType(PxMaximalArticulationJointType::Enum jointType)
{
	mType = jointType;
	mUnwrappedInitialized = false;
	syncToD6(true);
}

void MaximalArticulationJoint::setMotion(PxMaximalArticulationAxis::Enum axis, PxMaximalArticulationMotion::Enum motion)
{
	if(axis >= PxMaximalArticulationAxis::eCOUNT)
		return;
	mMotion[axis] = motion;
	if(mType == PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED)
		mUnwrappedInitialized = false;
	syncToD6(true);
}

void MaximalArticulationJoint::setLimitParams(PxMaximalArticulationAxis::Enum axis, const PxMaximalArticulationLimit& limit)
{
	PX_CHECK_AND_RETURN(axis < PxMaximalArticulationAxis::eCOUNT, "PxMaximalArticulationJoint::setLimitParams: invalid axis.");
	PX_CHECK_AND_RETURN(PxIsFinite(limit.low) && PxIsFinite(limit.high), "PxMaximalArticulationJoint::setLimitParams: limit bounds must be finite.");
	mLimits[axis] = limit;
	syncToD6(false);
}

void MaximalArticulationJoint::setDriveParams(PxMaximalArticulationAxis::Enum axis, const PxMaximalArticulationDrive& drive)
{
	PX_CHECK_AND_RETURN(axis < PxMaximalArticulationAxis::eCOUNT, "PxMaximalArticulationJoint::setDriveParams: invalid axis.");
	PX_CHECK_AND_RETURN(PxIsFinite(drive.stiffness) && PxIsFinite(drive.damping) && PxIsFinite(drive.maxForce),
		"PxMaximalArticulationJoint::setDriveParams: drive parameters must be finite.");
	mDrives[axis] = drive;
	syncToD6(false);
}

void MaximalArticulationJoint::setDriveTarget(PxMaximalArticulationAxis::Enum axis, PxReal target, bool autowake)
{
	PX_CHECK_AND_RETURN(axis < PxMaximalArticulationAxis::eCOUNT, "PxMaximalArticulationJoint::setDriveTarget: invalid axis.");
	PX_CHECK_AND_RETURN(PxIsFinite(target), "PxMaximalArticulationJoint::setDriveTarget: target must be finite.");
	mDriveTarget[axis] = target;
	syncToD6(false);
	wakeEndpointsIfNeeded(autowake);
}

void MaximalArticulationJoint::setDriveVelocity(PxMaximalArticulationAxis::Enum axis, PxReal velocity, bool autowake)
{
	PX_CHECK_AND_RETURN(axis < PxMaximalArticulationAxis::eCOUNT, "PxMaximalArticulationJoint::setDriveVelocity: invalid axis.");
	PX_CHECK_AND_RETURN(PxIsFinite(velocity), "PxMaximalArticulationJoint::setDriveVelocity: velocity must be finite.");
	mDriveVelocity[axis] = velocity;
	syncToD6(false);
	wakeEndpointsIfNeeded(autowake);
}

void MaximalArticulationJoint::setJointForce(PxMaximalArticulationAxis::Enum axis, PxReal force, bool autowake)
{
	PX_CHECK_AND_RETURN(axis < PxMaximalArticulationAxis::eCOUNT, "PxMaximalArticulationJoint::setJointForce: invalid axis.");
	PX_CHECK_AND_RETURN(PxIsFinite(force), "PxMaximalArticulationJoint::setJointForce: force must be finite.");
	mJointForce[axis] = force;
	wakeEndpointsIfNeeded(autowake);
}

void MaximalArticulationJoint::setBreakForce(PxReal linear, PxReal angular)
{
	if(mD6)
		mD6->setBreakForce(linear, angular);
}

void MaximalArticulationJoint::getBreakForce(PxReal& linear, PxReal& angular) const
{
	if(mD6)
		mD6->getBreakForce(linear, angular);
	else
	{
		linear = PX_MAX_F32;
		angular = PX_MAX_F32;
	}
}

void MaximalArticulationJoint::setInvMassScale0(PxReal scale)
{
	if(mD6)
		mD6->setInvMassScale0(scale);
}

void MaximalArticulationJoint::setInvInertiaScale0(PxReal scale)
{
	if(mD6)
		mD6->setInvInertiaScale0(scale);
}

void MaximalArticulationJoint::setInvMassScale1(PxReal scale)
{
	if(mD6)
		mD6->setInvMassScale1(scale);
}

void MaximalArticulationJoint::setInvInertiaScale1(PxReal scale)
{
	if(mD6)
		mD6->setInvInertiaScale1(scale);
}

void MaximalArticulationJoint::setCollisionEnabled(bool enabled)
{
	if(mD6)
		mD6->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, enabled);
}

void MaximalArticulationJoint::setForceAvbdSolver(bool enabled)
{
	if(mD6)
		mD6->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, enabled);
}

PxU32 MaximalArticulationJoint::getActiveRevoluteAxis() const
{
	for(PxU32 a = 0u; a < 3u; ++a)
	{
		if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
			return a;
	}
	return 0u;
}

PxU32 MaximalArticulationJoint::getActiveAxisMask() const
{
	PxU32 mask = 0u;
	switch(mType)
	{
	case PxMaximalArticulationJointType::eFIX:
	case PxMaximalArticulationJointType::eUNDEFINED:
		return 0u;

	case PxMaximalArticulationJointType::ePRISMATIC:
		for(PxU32 a = PxMaximalArticulationAxis::eX; a <= PxMaximalArticulationAxis::eZ; ++a)
		{
			if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
				mask |= (1u << a);
		}
		return mask;

	case PxMaximalArticulationJointType::eREVOLUTE:
	case PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED:
		for(PxU32 a = PxMaximalArticulationAxis::eTWIST; a <= PxMaximalArticulationAxis::eSWING2; ++a)
		{
			if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
			{
				mask |= (1u << a);
				break;
			}
		}
		return mask;

	case PxMaximalArticulationJointType::eSPHERICAL:
		for(PxU32 a = PxMaximalArticulationAxis::eTWIST; a <= PxMaximalArticulationAxis::eSWING2; ++a)
		{
			if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
				mask |= (1u << a);
		}
		return mask;

	case PxMaximalArticulationJointType::eD6:
		for(PxU32 a = 0u; a < PxMaximalArticulationAxis::eCOUNT; ++a)
		{
			if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
				mask |= (1u << a);
		}
		return mask;
	}
	return 0u;
}

PxU32 MaximalArticulationJoint::getDofCount() const
{
	PxU32 mask = getActiveAxisMask();
	PxU32 count = 0u;
	while(mask)
	{
		count += (mask & 1u);
		mask >>= 1u;
	}
	return count;
}

void MaximalArticulationJoint::updateUnwrappedAngleConst() const
{
	const PxU32 revAxis = getActiveRevoluteAxis();
	const PxQuat qPerm = revoluteAxisPerm(revAxis);
	const PxTransform wP = mParent.getGlobalPose() * mParentPose * PxTransform(PxVec3(0.0f), qPerm);
	const PxTransform wC = mChild.getGlobalPose() * mChildPose * PxTransform(PxVec3(0.0f), qPerm);
	const PxQuat qRel = wP.q.getConjugate() * wC.q;
	PxQuat swing, twist;
	PxSeparateSwingTwist(qRel, swing, twist);
	const PxReal rawPhi = computeTwistAngle(twist);
	if(!mUnwrappedInitialized)
	{
		mUnwrappedAngle = rawPhi;
		mUnwrappedInitialized = true;
	}
	else
	{
		mUnwrappedAngle = unwrapAngleNear(rawPhi, mUnwrappedAngle);
	}
}

void MaximalArticulationJoint::resetUnwrappedAngle(PxReal angle)
{
	mUnwrappedAngle = angle;
	mUnwrappedInitialized = true;
	mWindowCenter = angle;
	syncToD6(false);
}

void MaximalArticulationJoint::syncToD6(bool forceRecenterWindow)
{
	if(!mD6)
		return;

	const PxTolerancesScale& scale = mArticulation.getPhysics().getTolerancesScale();

	// Reset defaults before applying the active joint type.
	mD6->setAngularDriveConfig(PxD6AngularDriveConfig::eSWING_TWIST);
	mD6->setConstraintFlag(PxConstraintFlag::eENABLE_EXTENDED_LIMITS, false);
	for(PxU32 i = 0u; i < PxD6Axis::eCOUNT; ++i)
		mD6->setMotion(PxD6Axis::Enum(i), PxD6Motion::eLOCKED);
	for(PxU32 i = 0u; i < PxD6Drive::eSLERP; ++i)
		mD6->setDrive(PxD6Drive::Enum(i), PxD6JointDrive(0.0f, 0.0f, 0.0f, false));
	mD6->setDrivePosition(PxTransform(PxIdentity));
	mD6->setDriveVelocity(PxVec3(0.0f), PxVec3(0.0f));

	if(mType == PxMaximalArticulationJointType::eFIX || mType == PxMaximalArticulationJointType::eUNDEFINED)
	{
		mD6->setLocalPose(PxJointActorIndex::eACTOR0, mParentPose);
		mD6->setLocalPose(PxJointActorIndex::eACTOR1, mChildPose);
		return;
	}

	if(mType == PxMaximalArticulationJointType::ePRISMATIC)
	{
		mD6->setLocalPose(PxJointActorIndex::eACTOR0, mParentPose);
		mD6->setLocalPose(PxJointActorIndex::eACTOR1, mChildPose);

		PxVec3 driveP(0.0f);
		PxVec3 driveV(0.0f);
		for(PxU32 i = 0u; i < 3u; ++i)
		{
			const PxMaximalArticulationAxis::Enum a = PxMaximalArticulationAxis::Enum(PxMaximalArticulationAxis::eX + i);
			const PxD6Axis::Enum d6a = toD6Axis(a);
			mD6->setMotion(d6a, toD6Motion(mMotion[a]));
			if(mMotion[a] == PxMaximalArticulationMotion::eLIMITED && mLimits[a].low < mLimits[a].high)
				mD6->setLinearLimit(d6a, PxJointLinearLimitPair(scale, mLimits[a].low, mLimits[a].high));
			if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
			{
				mD6->setDrive(toD6Drive(a), makeD6Drive(mDrives[a]));
				driveP[i] = mDriveTarget[a];
				driveV[i] = mDriveVelocity[a];
			}
		}
		mD6->setDrivePosition(PxTransform(driveP, PxQuat(PxIdentity)));
		mD6->setDriveVelocity(driveV, PxVec3(0.0f));
		return;
	}

	if(mType == PxMaximalArticulationJointType::eREVOLUTE ||
	   mType == PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED)
	{
		const PxU32 mask = getActiveAxisMask();
		if(mask == 0u)
		{
			mD6->setLocalPose(PxJointActorIndex::eACTOR0, mParentPose);
			mD6->setLocalPose(PxJointActorIndex::eACTOR1, mChildPose);
			return;
		}

		const PxU32 revAxis = getActiveRevoluteAxis();
		const PxQuat qPerm = revoluteAxisPerm(revAxis);
		const bool unwrapped = (mType == PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED);

		if(unwrapped)
		{
			updateUnwrappedAngleConst();
			if(forceRecenterWindow || PxAbs(mUnwrappedAngle - mWindowCenter) > 0.5f)
				mWindowCenter = mUnwrappedAngle;
		}
		else
		{
			mWindowCenter = 0.0f;
		}

		const PxQuat q0 = unwrapped ? (qPerm * PxQuat(mWindowCenter, PxVec3(1.0f, 0.0f, 0.0f))) : qPerm;
		mD6->setLocalPose(PxJointActorIndex::eACTOR0, mParentPose * PxTransform(PxVec3(0.0f), q0));
		mD6->setLocalPose(PxJointActorIndex::eACTOR1, mChildPose * PxTransform(PxVec3(0.0f), qPerm));
		mD6->setMotion(PxD6Axis::eTWIST, toD6Motion(mMotion[revAxis]));

		if(mMotion[revAxis] == PxMaximalArticulationMotion::eLIMITED && mLimits[revAxis].low < mLimits[revAxis].high)
		{
			if(unwrapped)
			{
				PxReal relLow = mLimits[revAxis].low - mWindowCenter;
				PxReal relHigh = mLimits[revAxis].high - mWindowCenter;
				if(relHigh <= -2.9f)
				{
					relLow = -3.0f;
					relHigh = -2.9f;
				}
				else if(relLow >= 2.9f)
				{
					relLow = 2.9f;
					relHigh = 3.0f;
				}
				else
				{
					relLow = PxClamp(relLow, -3.0f, 2.95f);
					relHigh = PxClamp(relHigh, -2.95f, 3.0f);
					if(relHigh <= relLow)
						relHigh = relLow + 1.0e-3f;
				}
				mD6->setTwistLimit(PxJointAngularLimitPair(relLow, relHigh));
			}
			else
			{
				const PxReal limBound = PxTwoPi - 1.0e-4f;
				const PxReal lo = PxClamp(mLimits[revAxis].low, -limBound, limBound);
				const PxReal hi = PxClamp(mLimits[revAxis].high, -limBound, limBound);
				if(lo < hi)
				{
					if(PxAbs(lo) >= PxPi - 1.0e-3f || PxAbs(hi) >= PxPi - 1.0e-3f)
						mD6->setConstraintFlag(PxConstraintFlag::eENABLE_EXTENDED_LIMITS, true);
					mD6->setTwistLimit(PxJointAngularLimitPair(lo, hi));
				}
			}
		}

		mD6->setDrive(PxD6Drive::eTWIST, makeD6Drive(mDrives[revAxis]));
		const PxReal relTarget = unwrapped
			? PxClamp(mDriveTarget[revAxis] - mWindowCenter, -2.0f, 2.0f)
			: mDriveTarget[revAxis];
		mD6->setDrivePosition(PxTransform(PxVec3(0.0f), PxQuat(relTarget, PxVec3(1.0f, 0.0f, 0.0f))));
		// Negated angular drive velocity matches PhysX D6 swing-twist convention (w0 - w1 = +v).
		mD6->setDriveVelocity(PxVec3(0.0f), PxVec3(-mDriveVelocity[revAxis], 0.0f, 0.0f));
		return;
	}

	// eSPHERICAL or eD6
	mD6->setLocalPose(PxJointActorIndex::eACTOR0, mParentPose);
	mD6->setLocalPose(PxJointActorIndex::eACTOR1, mChildPose);

	const bool allowLinear = (mType == PxMaximalArticulationJointType::eD6);
	PxVec3 driveP(0.0f);
	PxVec3 driveLinV(0.0f);
	if(allowLinear)
	{
		for(PxU32 i = 0u; i < 3u; ++i)
		{
			const PxMaximalArticulationAxis::Enum a = PxMaximalArticulationAxis::Enum(PxMaximalArticulationAxis::eX + i);
			const PxD6Axis::Enum d6a = toD6Axis(a);
			mD6->setMotion(d6a, toD6Motion(mMotion[a]));
			if(mMotion[a] == PxMaximalArticulationMotion::eLIMITED && mLimits[a].low < mLimits[a].high)
				mD6->setLinearLimit(d6a, PxJointLinearLimitPair(scale, mLimits[a].low, mLimits[a].high));
			if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
			{
				mD6->setDrive(toD6Drive(a), makeD6Drive(mDrives[a]));
				driveP[i] = mDriveTarget[a];
				driveLinV[i] = mDriveVelocity[a];
			}
		}
	}

	const PxMaximalArticulationMotion::Enum mT = mMotion[PxMaximalArticulationAxis::eTWIST];
	const PxMaximalArticulationMotion::Enum mS1 = mMotion[PxMaximalArticulationAxis::eSWING1];
	const PxMaximalArticulationMotion::Enum mS2 = mMotion[PxMaximalArticulationAxis::eSWING2];

	mD6->setMotion(PxD6Axis::eTWIST, toD6Motion(mT));
	mD6->setMotion(PxD6Axis::eSWING1, toD6Motion(mS1));
	mD6->setMotion(PxD6Axis::eSWING2, toD6Motion(mS2));

	const PxReal piMargin = PxPi - 1.0e-3f;
	if(mT == PxMaximalArticulationMotion::eLIMITED &&
	   mLimits[PxMaximalArticulationAxis::eTWIST].low < mLimits[PxMaximalArticulationAxis::eTWIST].high)
	{
		const PxReal lo = PxClamp(mLimits[PxMaximalArticulationAxis::eTWIST].low, -piMargin, piMargin);
		const PxReal hi = PxClamp(mLimits[PxMaximalArticulationAxis::eTWIST].high, -piMargin, piMargin);
		if(lo < hi)
			mD6->setTwistLimit(PxJointAngularLimitPair(lo, hi));
	}

	const bool s1Lim = (mS1 == PxMaximalArticulationMotion::eLIMITED) &&
		(mLimits[PxMaximalArticulationAxis::eSWING1].low < mLimits[PxMaximalArticulationAxis::eSWING1].high);
	const bool s2Lim = (mS2 == PxMaximalArticulationMotion::eLIMITED) &&
		(mLimits[PxMaximalArticulationAxis::eSWING2].low < mLimits[PxMaximalArticulationAxis::eSWING2].high);
	if(s1Lim || s2Lim)
	{
		const bool oneLimOneFree = (s1Lim && mS2 == PxMaximalArticulationMotion::eFREE) ||
								   (s2Lim && mS1 == PxMaximalArticulationMotion::eFREE);
		if(oneLimOneFree)
		{
			const PxMaximalArticulationAxis::Enum limAxis = s1Lim ? PxMaximalArticulationAxis::eSWING1 : PxMaximalArticulationAxis::eSWING2;
			const PxReal lo = mLimits[limAxis].low;
			const PxReal hi = mLimits[limAxis].high;
			if(PxAbs(lo + hi) < 1.0e-4f && hi > 1.0e-4f && hi < PxHalfPi - 1.0e-3f)
			{
				const PxReal yA = s1Lim ? hi : (PxHalfPi - 1.0e-3f);
				const PxReal zA = s2Lim ? hi : (PxHalfPi - 1.0e-3f);
				mD6->setSwingLimit(PxJointLimitCone(yA, zA));
			}
			else
			{
				// Asymmetric limit with free orthogonal swing: bound orthogonal swing near +-Pi using pyramid limit.
				mD6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLIMITED);
				mD6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLIMITED);
				const PxReal yLo = s1Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING1].low, -piMargin, piMargin) : -piMargin;
				const PxReal yHi = s1Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING1].high, -piMargin, piMargin) : piMargin;
				const PxReal zLo = s2Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING2].low, -piMargin, piMargin) : -piMargin;
				const PxReal zHi = s2Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING2].high, -piMargin, piMargin) : piMargin;
				mD6->setPyramidSwingLimit(PxJointLimitPyramid(yLo, yHi, zLo, zHi));
			}
		}
		else
		{
			const PxReal yLo = s1Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING1].low, -piMargin, piMargin) : -0.5f;
			const PxReal yHi = s1Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING1].high, -piMargin, piMargin) : 0.5f;
			const PxReal zLo = s2Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING2].low, -piMargin, piMargin) : -0.5f;
			const PxReal zHi = s2Lim ? PxClamp(mLimits[PxMaximalArticulationAxis::eSWING2].high, -piMargin, piMargin) : 0.5f;
			mD6->setPyramidSwingLimit(PxJointLimitPyramid(yLo, yHi, zLo, zHi));
		}
	}

	PxVec3 driveAngTarget(0.0f);
	PxVec3 driveAngVel(0.0f);
	for(PxU32 i = 0u; i < 3u; ++i)
	{
		const PxMaximalArticulationAxis::Enum a = PxMaximalArticulationAxis::Enum(PxMaximalArticulationAxis::eTWIST + i);
		if(mMotion[a] != PxMaximalArticulationMotion::eLOCKED)
		{
			mD6->setDrive(toD6Drive(a), makeD6Drive(mDrives[a]));
			driveAngTarget[i] = mDriveTarget[a];
			driveAngVel[i] = -mDriveVelocity[a];
		}
	}
	mD6->setDrivePosition(PxTransform(driveP, PxExp(driveAngTarget)));
	mD6->setDriveVelocity(driveLinV, driveAngVel);
}

void MaximalArticulationJoint::preStep()
{
	if(mType == PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED && getActiveAxisMask() != 0u)
	{
		updateUnwrappedAngleConst();
		if(PxAbs(mUnwrappedAngle - mWindowCenter) > 0.5f)
			syncToD6(true);
	}

	const PxU32 mask = getActiveAxisMask();
	if(mask == 0u)
		return;

	bool anyForce = false;
	for(PxU32 a = 0u; a < PxMaximalArticulationAxis::eCOUNT; ++a)
	{
		if((mask & (1u << a)) && mJointForce[a] != 0.0f)
		{
			anyForce = true;
			break;
		}
	}
	if(!anyForce)
		return;

	PxRigidDynamic& parentActor = mParent.getRigidDynamic();
	PxRigidDynamic& childActor = mChild.getRigidDynamic();
	const bool dynParent = isDynamicNonKinematic(parentActor);
	const bool dynChild = isDynamicNonKinematic(childActor);
	if(!dynParent && !dynChild)
		return;

	const PxTransform wP = parentActor.getGlobalPose() * mParentPose;
	const PxTransform wC = childActor.getGlobalPose() * mChildPose;

	PxVec3 torqueWorld(0.0f);
	for(PxU32 a = 0u; a < 3u; ++a)
	{
		if((mask & (1u << a)) && mJointForce[a] != 0.0f)
			torqueWorld += wP.q.rotate(axisUnitVector(a)) * mJointForce[a];
	}
	if(torqueWorld.magnitudeSquared() > 0.0f)
	{
		if(dynChild)
			childActor.addTorque(torqueWorld, PxForceMode::eFORCE, true);
		if(dynParent)
			parentActor.addTorque(-torqueWorld, PxForceMode::eFORCE, true);
	}

	PxVec3 forceWorld(0.0f);
	for(PxU32 a = 3u; a < 6u; ++a)
	{
		if((mask & (1u << a)) && mJointForce[a] != 0.0f)
			forceWorld += wP.q.rotate(axisUnitVector(a)) * mJointForce[a];
	}
	if(forceWorld.magnitudeSquared() > 0.0f)
	{
		if(dynChild)
			PxRigidBodyExt::addForceAtPos(childActor, forceWorld, wC.p, PxForceMode::eFORCE, true);
		if(dynParent)
			PxRigidBodyExt::addForceAtPos(parentActor, -forceWorld, wP.p, PxForceMode::eFORCE, true);
	}
}

PxReal MaximalArticulationJoint::getJointPosition(PxMaximalArticulationAxis::Enum axis) const
{
	if(axis >= PxMaximalArticulationAxis::eCOUNT)
		return 0.0f;

	const PxU32 mask = getActiveAxisMask();
	if((mask & (1u << axis)) == 0u)
		return 0.0f;

	if(mType == PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED)
	{
		updateUnwrappedAngleConst();
		return mUnwrappedAngle;
	}

	if(mType == PxMaximalArticulationJointType::eREVOLUTE)
	{
		const PxU32 revAxis = getActiveRevoluteAxis();
		const PxQuat qPerm = revoluteAxisPerm(revAxis);
		const PxTransform wP = mParent.getGlobalPose() * mParentPose * PxTransform(PxVec3(0.0f), qPerm);
		const PxTransform wC = mChild.getGlobalPose() * mChildPose * PxTransform(PxVec3(0.0f), qPerm);
		const PxQuat qRel = wP.q.getConjugate() * wC.q;
		PxQuat swing, twist;
		PxSeparateSwingTwist(qRel, swing, twist);
		return computeTwistAngle(twist);
	}

	const PxTransform wP = mParent.getGlobalPose() * mParentPose;
	const PxTransform wC = mChild.getGlobalPose() * mChildPose;
	const PxTransform cB2cA = wP.transformInv(wC);

	if(axis >= PxMaximalArticulationAxis::eX)
		return cB2cA.p[axis - PxMaximalArticulationAxis::eX];

	PxQuat qRel = cB2cA.q;
	if(qRel.w < 0.0f)
		qRel = -qRel;
	PxQuat swing, twist;
	PxSeparateSwingTwist(qRel, swing, twist);
	if(axis == PxMaximalArticulationAxis::eTWIST)
		return computeTwistAngle(twist);
	if(axis == PxMaximalArticulationAxis::eSWING1)
		return computeSwingAngle(swing.y, swing.w);
	return computeSwingAngle(swing.z, swing.w);
}

PxReal MaximalArticulationJoint::getJointVelocity(PxMaximalArticulationAxis::Enum axis) const
{
	if(axis >= PxMaximalArticulationAxis::eCOUNT)
		return 0.0f;

	const PxU32 mask = getActiveAxisMask();
	if((mask & (1u << axis)) == 0u)
		return 0.0f;

	const PxRigidDynamic& parentActor = mParent.getRigidDynamic();
	const PxRigidDynamic& childActor = mChild.getRigidDynamic();
	const PxTransform gP = parentActor.getGlobalPose();
	const PxTransform gC = childActor.getGlobalPose();
	const PxTransform wP = gP * mParentPose;
	const PxTransform wC = gC * mChildPose;
	const PxVec3 worldAxis = wP.q.rotate(axisUnitVector(axis));

	const PxVec3 wParent = parentActor.getAngularVelocity();
	const PxVec3 wChild = childActor.getAngularVelocity();

	if(axis < PxMaximalArticulationAxis::eX)
		return worldAxis.dot(wChild - wParent);

	const PxVec3 comP = (gP * parentActor.getCMassLocalPose()).p;
	const PxVec3 comC = (gC * childActor.getCMassLocalPose()).p;
	const PxVec3 vParentAtJ = parentActor.getLinearVelocity() + wParent.cross(wP.p - comP);
	const PxVec3 vChildAtJ = childActor.getLinearVelocity() + wChild.cross(wC.p - comC);
	return worldAxis.dot(vChildAtJ - vParentAtJ);
}

void MaximalArticulationJoint::getIncomingForce(PxVec3& linear, PxVec3& angular) const
{
	linear = PxVec3(0.0f);
	angular = PxVec3(0.0f);
	if(!mD6)
		return;
	PxConstraint* c = mD6->getConstraint();
	if(!c)
		return;

	// PxConstraint::getForce returns world-space force/torque applied to actor0 (parent) about cB2w.p.
	// Negating yields force/torque applied by parent onto child at child joint anchor, rotated into child joint frame.
	PxVec3 linWorld(0.0f), angWorld(0.0f);
	c->getForce(linWorld, angWorld);
	const PxTransform wC = mChild.getGlobalPose() * mChildPose;
	linear = wC.q.rotateInv(-linWorld);
	angular = wC.q.rotateInv(-angWorld);
}

///////////////////////////////////////////////////////////////////////////////
// MaximalArticulationLink
///////////////////////////////////////////////////////////////////////////////

PxMaximalArticulation& MaximalArticulationLink::getArticulation() const
{
	return mArticulation;
}

PxU32 MaximalArticulationLink::getInboundJointDof() const
{
	return mInboundJoint ? mInboundJoint->getDofCount() : 0u;
}

PxU32 MaximalArticulationLink::getInboundJointDofOffset() const
{
	return mArticulation.computeInboundDofOffset(mIndex);
}

PxU32 MaximalArticulationLink::getChildren(PxMaximalArticulationLink** userBuffer, PxU32 bufferSize, PxU32 startIndex) const
{
	if(!userBuffer || startIndex >= mChildren.size())
		return 0u;
	const PxU32 count = PxMin(bufferSize, mChildren.size() - startIndex);
	for(PxU32 i = 0u; i < count; ++i)
		userBuffer[i] = mChildren[startIndex + i];
	return count;
}

void MaximalArticulationLink::setGlobalPose(const PxTransform& pose, bool autowake)
{
	PX_CHECK_AND_RETURN(pose.isSane(), "PxMaximalArticulationLink::setGlobalPose: pose is not valid.");
	mActor->setGlobalPose(pose, autowake);
}

void MaximalArticulationLink::setLinearVelocity(const PxVec3& velocity, bool autowake)
{
	PX_CHECK_AND_RETURN(velocity.isFinite(), "PxMaximalArticulationLink::setLinearVelocity: velocity is not finite.");
	if(isDynamicNonKinematic(*mActor))
		mActor->setLinearVelocity(velocity, autowake);
}

void MaximalArticulationLink::setAngularVelocity(const PxVec3& velocity, bool autowake)
{
	PX_CHECK_AND_RETURN(velocity.isFinite(), "PxMaximalArticulationLink::setAngularVelocity: velocity is not finite.");
	if(isDynamicNonKinematic(*mActor))
		mActor->setAngularVelocity(velocity, autowake);
}

void MaximalArticulationLink::getIncomingJointForce(PxVec3& linear, PxVec3& angular) const
{
	if(mInboundJoint)
		mInboundJoint->getIncomingForce(linear, angular);
	else
	{
		linear = PxVec3(0.0f);
		angular = PxVec3(0.0f);
	}
}

///////////////////////////////////////////////////////////////////////////////
// MaximalArticulation
///////////////////////////////////////////////////////////////////////////////

PxScene* MaximalArticulation::getScene() const
{
	if(mAggregate)
		return mAggregate->getScene();
	return mLinks.empty() ? NULL : mLinks[0]->getRigidDynamic().getScene();
}

void MaximalArticulation::release()
{
	removeFromScene();

	for(PxU32 i = 0u; i < mLoopJoints.size(); ++i)
	{
		mLoopJoints[i]->destroyD6();
		PX_DELETE(mLoopJoints[i]);
	}
	mLoopJoints.clear();

	for(PxU32 i = 0u; i < mTreeJoints.size(); ++i)
	{
		mTreeJoints[i]->destroyD6();
		PX_DELETE(mTreeJoints[i]);
	}
	mTreeJoints.clear();

	for(PxU32 i = 0u; i < mLinks.size(); ++i)
	{
		PxRigidDynamic* actor = mLinks[i]->getActorPtr();
		if(actor)
			actor->release();
		PX_DELETE(mLinks[i]);
	}
	mLinks.clear();

	PX_DELETE_THIS;
}

void MaximalArticulation::applyActorProperties(PxRigidDynamic& actor, bool isRoot)
{
	if(isRoot)
	{
		const bool fixBase = mFlags.isSet(PxMaximalArticulationFlag::eFIX_BASE);
		actor.setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, fixBase);
	}
	actor.setSolverIterationCounts(mMinPosIters, mMinVelIters);
	if(mHasCustomSleepThreshold)
		actor.setSleepThreshold(mSleepThreshold);
	if(mHasCustomStabilizationThreshold)
		actor.setStabilizationThreshold(mStabilizationThreshold);
	if(mHasCustomWakeCounter && isDynamicNonKinematic(actor))
		actor.setWakeCounter(mWakeCounter);
	if(mHasCustomMaxLinVel)
		actor.setMaxLinearVelocity(mMaxLinVel);
	if(mHasCustomMaxAngVel)
		actor.setMaxAngularVelocity(mMaxAngVel);
	if(mHasCustomMaxDepenVel)
		actor.setMaxDepenetrationVelocity(mMaxDepenVel);
}

void MaximalArticulation::setArticulationFlags(PxMaximalArticulationFlags flags)
{
	mFlags = flags;
	if(!mLinks.empty())
	{
		const bool fixBase = mFlags.isSet(PxMaximalArticulationFlag::eFIX_BASE);
		mLinks[0]->getRigidDynamic().setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, fixBase);
	}
	const bool enableJointCollision = mFlags.isSet(PxMaximalArticulationFlag::eENABLE_COLLISION_ON_JOINTS);
	const bool forceAvbd = mFlags.isSet(PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER);
	for(PxU32 i = 0u; i < mTreeJoints.size(); ++i)
	{
		mTreeJoints[i]->setCollisionEnabled(enableJointCollision);
		mTreeJoints[i]->setForceAvbdSolver(forceAvbd);
	}
	for(PxU32 i = 0u; i < mLoopJoints.size(); ++i)
	{
		mLoopJoints[i]->setCollisionEnabled(enableJointCollision);
		mLoopJoints[i]->setForceAvbdSolver(forceAvbd);
	}
}

void MaximalArticulation::setArticulationFlag(PxMaximalArticulationFlag::Enum flag, bool value)
{
	PxMaximalArticulationFlags next = mFlags;
	if(value)
		next |= flag;
	else
		next &= ~flag;
	setArticulationFlags(next);
}

PxMaximalArticulationLink* MaximalArticulation::createLink(PxMaximalArticulationLink* parent, const PxTransform& pose)
{
	PX_CHECK_AND_RETURN_NULL(pose.isSane(), "PxMaximalArticulation::createLink: pose is not valid.");

	if(getScene())
	{
		PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
			"PxMaximalArticulation::createLink: cannot add links while articulation is in a scene.");
		return NULL;
	}

	if(mLinks.empty())
	{
		if(parent != NULL)
		{
			PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER, PX_FL,
				"PxMaximalArticulation::createLink: first link (root) must have parent == NULL.");
			return NULL;
		}
	}
	else
	{
		if(parent == NULL || &parent->getArticulation() != this)
		{
			PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER, PX_FL,
				"PxMaximalArticulation::createLink: non-root link must specify a parent belonging to this articulation.");
			return NULL;
		}
	}

	PxRigidDynamic* actor = mPhysics.createRigidDynamic(pose);
	if(!actor)
		return NULL;

	const PxU32 linkIndex = mLinks.size();
	applyActorProperties(*actor, linkIndex == 0u);

	MaximalArticulationLink* parentImpl = static_cast<MaximalArticulationLink*>(parent);
	MaximalArticulationLink* link = PX_NEW(MaximalArticulationLink)(*this, actor, parentImpl, linkIndex);
	if(!link)
	{
		actor->release();
		return NULL;
	}

	mLinks.pushBack(link);
	if(parentImpl)
	{
		parentImpl->addChild(link);
		MaximalArticulationJoint* joint = PX_NEW(MaximalArticulationJoint)(
			*this, *parentImpl, *link, PxTransform(PxIdentity), PxTransform(PxIdentity), false);
		if(!joint)
		{
			parentImpl->removeLastChild();
			mLinks.popBack();
			actor->release();
			PX_DELETE(link);
			return NULL;
		}
		link->setInboundJoint(joint);
		mTreeJoints.pushBack(joint);
	}
	return link;
}

PxMaximalArticulationJoint* MaximalArticulation::createLoopJoint(PxMaximalArticulationLink& link0, const PxTransform& localFrame0,
	PxMaximalArticulationLink& link1, const PxTransform& localFrame1)
{
	PX_CHECK_AND_RETURN_NULL(localFrame0.isSane() && localFrame1.isSane(),
		"PxMaximalArticulation::createLoopJoint: local frames must be valid transforms.");
	if(&link0 == &link1 || &link0.getArticulation() != this || &link1.getArticulation() != this)
	{
		PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER, PX_FL,
			"PxMaximalArticulation::createLoopJoint: links must be distinct and belong to this articulation.");
		return NULL;
	}

	MaximalArticulationLink& l0 = static_cast<MaximalArticulationLink&>(link0);
	MaximalArticulationLink& l1 = static_cast<MaximalArticulationLink&>(link1);
	MaximalArticulationJoint* joint = PX_NEW(MaximalArticulationJoint)(*this, l0, l1, localFrame0, localFrame1, true);
	if(joint)
		mLoopJoints.pushBack(joint);
	return joint;
}

PxU32 MaximalArticulation::getLinks(PxMaximalArticulationLink** userBuffer, PxU32 bufferSize, PxU32 startIndex) const
{
	if(!userBuffer || startIndex >= mLinks.size())
		return 0u;
	const PxU32 count = PxMin(bufferSize, mLinks.size() - startIndex);
	for(PxU32 i = 0u; i < count; ++i)
		userBuffer[i] = mLinks[startIndex + i];
	return count;
}

PxU32 MaximalArticulation::getLoopJoints(PxMaximalArticulationJoint** userBuffer, PxU32 bufferSize, PxU32 startIndex) const
{
	if(!userBuffer || startIndex >= mLoopJoints.size())
		return 0u;
	const PxU32 count = PxMin(bufferSize, mLoopJoints.size() - startIndex);
	for(PxU32 i = 0u; i < count; ++i)
		userBuffer[i] = mLoopJoints[startIndex + i];
	return count;
}

PxU32 MaximalArticulation::getDofs() const
{
	PxU32 total = 0u;
	for(PxU32 i = 1u; i < mLinks.size(); ++i)
		total += mLinks[i]->getInboundJointDof();
	return total;
}

PxU32 MaximalArticulation::computeInboundDofOffset(PxU32 linkIndex) const
{
	PxU32 offset = 0u;
	const PxU32 limit = PxMin(linkIndex, mLinks.size());
	for(PxU32 i = 1u; i < limit; ++i)
		offset += mLinks[i]->getInboundJointDof();
	return offset;
}

bool MaximalArticulation::addToScene(PxScene& scene)
{
	if(getScene())
	{
		PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
			"PxMaximalArticulation::addToScene: articulation is already in a scene.");
		return false;
	}
	if(mLinks.empty())
		return false;

	// If a prior scene was released before removeFromScene(), clean up the detached aggregate first.
	if(mAggregate)
		removeFromScene();

	PxU32 totalShapes = 0u;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
	{
		applyActorProperties(mLinks[i]->getRigidDynamic(), i == 0u);
		totalShapes += mLinks[i]->getRigidDynamic().getNbShapes();
	}

	for(PxU32 i = 0u; i < mTreeJoints.size(); ++i)
		mTreeJoints[i]->syncToD6(true);
	for(PxU32 i = 0u; i < mLoopJoints.size(); ++i)
		mLoopJoints[i]->syncToD6(true);

	const bool enableSelfCollision = !mFlags.isSet(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION);
	const PxU32 maxActors = PxMax(mLinks.size(), 1u);
	const PxU32 maxShapes = PxMax(totalShapes + 16u, maxActors * 2u);
	mAggregate = mPhysics.createAggregate(maxActors, maxShapes,
		PxGetAggregateFilterHint(PxAggregateType::eGENERIC, enableSelfCollision));

	if(mAggregate)
	{
		bool allAdded = true;
		for(PxU32 i = 0u; i < mLinks.size(); ++i)
		{
			if(!mAggregate->addActor(mLinks[i]->getRigidDynamic()))
			{
				allAdded = false;
				break;
			}
		}
		if(allAdded && scene.addAggregate(*mAggregate))
			return true;

		for(PxU32 i = 0u; i < mLinks.size(); ++i)
			mAggregate->removeActor(mLinks[i]->getRigidDynamic());
		mAggregate->release();
		mAggregate = NULL;
		return false;
	}

	// Fallback if aggregate creation failed: add actors directly.
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
		scene.addActor(mLinks[i]->getRigidDynamic());
	return true;
}

void MaximalArticulation::removeFromScene()
{
	PxScene* scene = getScene();
	if(mAggregate)
	{
		if(scene)
			scene->removeAggregate(*mAggregate);
		for(PxU32 i = 0u; i < mLinks.size(); ++i)
			mAggregate->removeActor(mLinks[i]->getRigidDynamic());
		mAggregate->release();
		mAggregate = NULL;
	}
	else if(scene)
	{
		for(PxU32 i = 0u; i < mLinks.size(); ++i)
		{
			PxRigidDynamic& a = mLinks[i]->getRigidDynamic();
			if(a.getScene() == scene)
				scene->removeActor(a);
		}
	}
}

void MaximalArticulation::preStep()
{
	for(PxU32 i = 0u; i < mTreeJoints.size(); ++i)
		mTreeJoints[i]->preStep();
	for(PxU32 i = 0u; i < mLoopJoints.size(); ++i)
		mLoopJoints[i]->preStep();
}

void MaximalArticulation::setSolverIterationCounts(PxU32 minPositionIters, PxU32 minVelocityIters)
{
	mMinPosIters = PxMax(1u, minPositionIters);
	mMinVelIters = PxMax(1u, minVelocityIters);
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
		mLinks[i]->getRigidDynamic().setSolverIterationCounts(mMinPosIters, mMinVelIters);
}

void MaximalArticulation::getSolverIterationCounts(PxU32& minPositionIters, PxU32& minVelocityIters) const
{
	minPositionIters = mMinPosIters;
	minVelocityIters = mMinVelIters;
}

void MaximalArticulation::setSleepThreshold(PxReal threshold)
{
	mSleepThreshold = threshold;
	mHasCustomSleepThreshold = true;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
		mLinks[i]->getRigidDynamic().setSleepThreshold(threshold);
}

void MaximalArticulation::setStabilizationThreshold(PxReal threshold)
{
	mStabilizationThreshold = threshold;
	mHasCustomStabilizationThreshold = true;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
		mLinks[i]->getRigidDynamic().setStabilizationThreshold(threshold);
}

void MaximalArticulation::setWakeCounter(PxReal wakeCounterValue)
{
	mWakeCounter = wakeCounterValue;
	mHasCustomWakeCounter = true;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
	{
		PxRigidDynamic& a = mLinks[i]->getRigidDynamic();
		if(isDynamicNonKinematic(a))
			a.setWakeCounter(wakeCounterValue);
	}
}

void MaximalArticulation::wakeUp()
{
	if(!getScene())
		return;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
	{
		PxRigidDynamic& a = mLinks[i]->getRigidDynamic();
		if(isDynamicNonKinematic(a))
			a.wakeUp();
	}
}

void MaximalArticulation::putToSleep()
{
	if(!getScene())
		return;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
	{
		PxRigidDynamic& a = mLinks[i]->getRigidDynamic();
		if(isDynamicNonKinematic(a))
			a.putToSleep();
	}
}

bool MaximalArticulation::isSleeping() const
{
	if(!getScene())
		return false;
	bool hasDynamic = false;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
	{
		const PxRigidDynamic& a = mLinks[i]->getRigidDynamic();
		if(isDynamicNonKinematic(a))
		{
			hasDynamic = true;
			if(!a.isSleeping())
				return false;
		}
	}
	return hasDynamic;
}

void MaximalArticulation::setMaxLinearVelocity(PxReal maxLinVel)
{
	mMaxLinVel = maxLinVel;
	mHasCustomMaxLinVel = true;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
		mLinks[i]->getRigidDynamic().setMaxLinearVelocity(maxLinVel);
}

void MaximalArticulation::setMaxAngularVelocity(PxReal maxAngVel)
{
	mMaxAngVel = maxAngVel;
	mHasCustomMaxAngVel = true;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
		mLinks[i]->getRigidDynamic().setMaxAngularVelocity(maxAngVel);
}

void MaximalArticulation::setMaxDepenetrationVelocity(PxReal maxDepenVel)
{
	mMaxDepenVel = maxDepenVel;
	mHasCustomMaxDepenVel = true;
	for(PxU32 i = 0u; i < mLinks.size(); ++i)
		mLinks[i]->getRigidDynamic().setMaxDepenetrationVelocity(maxDepenVel);
}

PxMaximalArticulationCache* MaximalArticulation::createCache() const
{
	return PX_NEW(MaximalArticulationCache)(mLinks.size(), getDofs());
}

void MaximalArticulation::copyInternalStateToCache(PxMaximalArticulationCache& cache, PxMaximalArticulationCacheFlags flags) const
{
	if(mLinks.empty())
		return;

	if(flags & PxMaximalArticulationCacheFlag::eROOT_TRANSFORM)
		cache.rootTransform = mLinks[0]->getGlobalPose();

	if(flags & PxMaximalArticulationCacheFlag::eROOT_VELOCITIES)
	{
		cache.rootLinVel = mLinks[0]->getLinearVelocity();
		cache.rootAngVel = mLinks[0]->getAngularVelocity();
	}

	const PxU32 nLinks = PxMin(cache.nbLinks, mLinks.size());
	for(PxU32 i = 0u; i < nLinks; ++i)
	{
		if((flags & PxMaximalArticulationCacheFlag::eLINK_POSE) && cache.linkPose)
			cache.linkPose[i] = mLinks[i]->getGlobalPose();
		if((flags & PxMaximalArticulationCacheFlag::eLINK_VELOCITY) && cache.linkLinVel && cache.linkAngVel)
		{
			cache.linkLinVel[i] = mLinks[i]->getLinearVelocity();
			cache.linkAngVel[i] = mLinks[i]->getAngularVelocity();
		}
		if((flags & PxMaximalArticulationCacheFlag::eLINK_INCOMING_JOINT_FORCE) &&
		   cache.linkIncomingJointForce && cache.linkIncomingJointTorque)
		{
			mLinks[i]->getIncomingJointForce(cache.linkIncomingJointForce[i], cache.linkIncomingJointTorque[i]);
		}
	}

	PxU32 dofCursor = 0u;
	for(PxU32 i = 1u; i < mLinks.size(); ++i)
	{
		MaximalArticulationJoint* joint = mLinks[i]->getInboundJointInternal();
		if(!joint)
			continue;
		const PxU32 mask = joint->getActiveAxisMask();
		for(PxU32 a = 0u; a < PxMaximalArticulationAxis::eCOUNT; ++a)
		{
			if((mask & (1u << a)) == 0u)
				continue;
			if(dofCursor >= cache.nbDofs)
				return;
			const PxMaximalArticulationAxis::Enum axis = PxMaximalArticulationAxis::Enum(a);
			if((flags & PxMaximalArticulationCacheFlag::ePOSITION) && cache.jointPosition)
				cache.jointPosition[dofCursor] = joint->getJointPosition(axis);
			if((flags & PxMaximalArticulationCacheFlag::eVELOCITY) && cache.jointVelocity)
				cache.jointVelocity[dofCursor] = joint->getJointVelocity(axis);
			if((flags & PxMaximalArticulationCacheFlag::eFORCE) && cache.jointForce)
				cache.jointForce[dofCursor] = joint->getJointForce(axis);
			if((flags & PxMaximalArticulationCacheFlag::eJOINT_TARGET_POSITIONS) && cache.jointTargetPositions)
				cache.jointTargetPositions[dofCursor] = joint->getDriveTarget(axis);
			if((flags & PxMaximalArticulationCacheFlag::eJOINT_TARGET_VELOCITIES) && cache.jointTargetVelocities)
				cache.jointTargetVelocities[dofCursor] = joint->getDriveVelocity(axis);
			++dofCursor;
		}
	}
}

void MaximalArticulation::applyCache(PxMaximalArticulationCache& cache, PxMaximalArticulationCacheFlags flags, bool autowake)
{
	if(mLinks.empty())
		return;

	const PxU32 nLinks = mLinks.size();

	// 1. Direct link poses take precedence over spanning-tree FK when requested explicitly.
	if((flags & PxMaximalArticulationCacheFlag::eLINK_POSE) && cache.linkPose)
	{
		const PxU32 count = PxMin(cache.nbLinks, nLinks);
		for(PxU32 i = 0u; i < count; ++i)
			mLinks[i]->setGlobalPose(cache.linkPose[i], autowake);
	}
	else if((flags & PxMaximalArticulationCacheFlag::ePOSITION) && cache.jointPosition)
	{
		// Spanning-tree forward kinematics in topological link order (parentIndex < childIndex guaranteed).
		PxArray<PxTransform> poses(nLinks);
		poses[0] = (flags & PxMaximalArticulationCacheFlag::eROOT_TRANSFORM)
			? cache.rootTransform
			: mLinks[0]->getGlobalPose();
		if(flags & PxMaximalArticulationCacheFlag::eROOT_TRANSFORM)
			mLinks[0]->setGlobalPose(poses[0], autowake);

		PxU32 dofCursor = 0u;
		for(PxU32 i = 1u; i < nLinks; ++i)
		{
			MaximalArticulationLink* link = mLinks[i];
			MaximalArticulationLink* parent = static_cast<MaximalArticulationLink*>(link->getParent());
			MaximalArticulationJoint* joint = link->getInboundJointInternal();
			if(!parent || !joint)
			{
				poses[i] = link->getGlobalPose();
				continue;
			}

			const PxU32 mask = joint->getActiveAxisMask();
			PxReal qVals[PxMaximalArticulationAxis::eCOUNT] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
			for(PxU32 a = 0u; a < PxMaximalArticulationAxis::eCOUNT; ++a)
			{
				if((mask & (1u << a)) != 0u && dofCursor < cache.nbDofs)
					qVals[a] = cache.jointPosition[dofCursor++];
			}

			PxTransform tRel(PxIdentity);
			const PxMaximalArticulationJointType::Enum jType = joint->getJointType();
			if(jType == PxMaximalArticulationJointType::ePRISMATIC)
			{
				tRel.p = PxVec3(qVals[PxMaximalArticulationAxis::eX],
					qVals[PxMaximalArticulationAxis::eY],
					qVals[PxMaximalArticulationAxis::eZ]);
			}
			else if(jType == PxMaximalArticulationJointType::eREVOLUTE ||
					jType == PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED)
			{
				if(mask != 0u)
				{
					const PxU32 revAxis = joint->getActiveRevoluteAxis();
					tRel.q = PxQuat(qVals[revAxis], axisUnitVector(revAxis));
				}
			}
			else if(jType == PxMaximalArticulationJointType::eSPHERICAL)
			{
				tRel.q = PxExp(PxVec3(qVals[PxMaximalArticulationAxis::eTWIST],
					qVals[PxMaximalArticulationAxis::eSWING1],
					qVals[PxMaximalArticulationAxis::eSWING2]));
			}
			else if(jType == PxMaximalArticulationJointType::eD6)
			{
				tRel.p = PxVec3(qVals[PxMaximalArticulationAxis::eX],
					qVals[PxMaximalArticulationAxis::eY],
					qVals[PxMaximalArticulationAxis::eZ]);
				tRel.q = PxExp(PxVec3(qVals[PxMaximalArticulationAxis::eTWIST],
					qVals[PxMaximalArticulationAxis::eSWING1],
					qVals[PxMaximalArticulationAxis::eSWING2]));
			}

			const PxTransform wP = poses[parent->getLinkIndex()] * joint->getParentPose();
			const PxTransform tChild = wP * tRel * joint->getChildPose().getInverse();
			poses[i] = tChild;
			link->setGlobalPose(tChild, autowake);

			if(jType == PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED && mask != 0u)
				joint->resetUnwrappedAngle(qVals[joint->getActiveRevoluteAxis()]);
		}
	}
	else if(flags & PxMaximalArticulationCacheFlag::eROOT_TRANSFORM)
	{
		// Rigidly relocate the entire articulation so all joint coordinates and closed loops remain intact.
		const PxTransform oldRoot = mLinks[0]->getGlobalPose();
		const PxTransform delta = cache.rootTransform * oldRoot.getInverse();
		for(PxU32 i = 0u; i < nLinks; ++i)
			mLinks[i]->setGlobalPose(delta * mLinks[i]->getGlobalPose(), autowake);
	}

	// 2. Link / joint velocities.
	if((flags & PxMaximalArticulationCacheFlag::eLINK_VELOCITY) && cache.linkLinVel && cache.linkAngVel)
	{
		const PxU32 count = PxMin(cache.nbLinks, nLinks);
		for(PxU32 i = 0u; i < count; ++i)
		{
			mLinks[i]->setLinearVelocity(cache.linkLinVel[i], autowake);
			mLinks[i]->setAngularVelocity(cache.linkAngVel[i], autowake);
		}
	}
	else if((flags & PxMaximalArticulationCacheFlag::eVELOCITY) && cache.jointVelocity)
	{
		PxArray<PxVec3> linVels(nLinks);
		PxArray<PxVec3> angVels(nLinks);

		if(flags & PxMaximalArticulationCacheFlag::eROOT_VELOCITIES)
		{
			linVels[0] = cache.rootLinVel;
			angVels[0] = cache.rootAngVel;
			mLinks[0]->setLinearVelocity(linVels[0], autowake);
			mLinks[0]->setAngularVelocity(angVels[0], autowake);
		}
		else
		{
			linVels[0] = mLinks[0]->getLinearVelocity();
			angVels[0] = mLinks[0]->getAngularVelocity();
		}

		PxU32 dofCursor = 0u;
		for(PxU32 i = 1u; i < nLinks; ++i)
		{
			MaximalArticulationLink* link = mLinks[i];
			MaximalArticulationLink* parent = static_cast<MaximalArticulationLink*>(link->getParent());
			MaximalArticulationJoint* joint = link->getInboundJointInternal();
			if(!parent || !joint)
			{
				linVels[i] = link->getLinearVelocity();
				angVels[i] = link->getAngularVelocity();
				continue;
			}

			const PxU32 mask = joint->getActiveAxisMask();
			PxReal vVals[PxMaximalArticulationAxis::eCOUNT] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
			for(PxU32 a = 0u; a < PxMaximalArticulationAxis::eCOUNT; ++a)
			{
				if((mask & (1u << a)) != 0u && dofCursor < cache.nbDofs)
					vVals[a] = cache.jointVelocity[dofCursor++];
			}

			const PxU32 pIdx = parent->getLinkIndex();
			const PxRigidDynamic& pActor = parent->getRigidDynamic();
			const PxRigidDynamic& cActor = link->getRigidDynamic();
			const PxTransform gP = pActor.getGlobalPose();
			const PxTransform gC = cActor.getGlobalPose();
			const PxTransform wP = gP * joint->getParentPose();
			const PxTransform wC = gC * joint->getChildPose();
			const PxVec3 comP = (gP * pActor.getCMassLocalPose()).p;
			const PxVec3 comC = (gC * cActor.getCMassLocalPose()).p;

			const PxVec3 wRelWorld = wP.q.rotate(PxVec3(
				vVals[PxMaximalArticulationAxis::eTWIST],
				vVals[PxMaximalArticulationAxis::eSWING1],
				vVals[PxMaximalArticulationAxis::eSWING2]));
			const PxVec3 vRelWorld = wP.q.rotate(PxVec3(
				vVals[PxMaximalArticulationAxis::eX],
				vVals[PxMaximalArticulationAxis::eY],
				vVals[PxMaximalArticulationAxis::eZ]));

			const PxVec3 wChild = angVels[pIdx] + wRelWorld;
			const PxVec3 vParentAtJ = linVels[pIdx] + angVels[pIdx].cross(wP.p - comP);
			const PxVec3 vChildAtJ = vParentAtJ + vRelWorld;
			const PxVec3 vChildCom = vChildAtJ + wChild.cross(comC - wC.p);

			linVels[i] = vChildCom;
			angVels[i] = wChild;
			link->setLinearVelocity(vChildCom, autowake);
			link->setAngularVelocity(wChild, autowake);
		}
	}
	else if(flags & PxMaximalArticulationCacheFlag::eROOT_VELOCITIES)
	{
		mLinks[0]->setLinearVelocity(cache.rootLinVel, autowake);
		mLinks[0]->setAngularVelocity(cache.rootAngVel, autowake);
	}

	// 3. Joint forces, drive targets, and drive velocities.
	const bool applyForce = flags.isSet(PxMaximalArticulationCacheFlag::eFORCE) && (cache.jointForce != NULL);
	const bool applyTargetP = flags.isSet(PxMaximalArticulationCacheFlag::eJOINT_TARGET_POSITIONS) && (cache.jointTargetPositions != NULL);
	const bool applyTargetV = flags.isSet(PxMaximalArticulationCacheFlag::eJOINT_TARGET_VELOCITIES) && (cache.jointTargetVelocities != NULL);
	if(applyForce || applyTargetP || applyTargetV)
	{
		PxU32 dofCursor = 0u;
		for(PxU32 i = 1u; i < nLinks; ++i)
		{
			MaximalArticulationJoint* joint = mLinks[i]->getInboundJointInternal();
			if(!joint)
				continue;
			const PxU32 mask = joint->getActiveAxisMask();
			for(PxU32 a = 0u; a < PxMaximalArticulationAxis::eCOUNT; ++a)
			{
				if((mask & (1u << a)) == 0u)
					continue;
				if(dofCursor >= cache.nbDofs)
					return;
				const PxMaximalArticulationAxis::Enum axis = PxMaximalArticulationAxis::Enum(a);
				if(applyForce)
					joint->setJointForce(axis, cache.jointForce[dofCursor], autowake);
				if(applyTargetP)
					joint->setDriveTarget(axis, cache.jointTargetPositions[dofCursor], autowake);
				if(applyTargetV)
					joint->setDriveVelocity(axis, cache.jointTargetVelocities[dofCursor], autowake);
				++dofCursor;
			}
		}
	}
}

} // namespace Ext

PxMaximalArticulation* PxCreateMaximalArticulation(PxPhysics& physics)
{
	return PX_NEW(Ext::MaximalArticulation)(physics);
}

} // namespace physx
