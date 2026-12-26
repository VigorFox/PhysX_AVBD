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

#ifndef PXG_D6_JOINT_PREP_DEVICE_CUH
#define PXG_D6_JOINT_PREP_DEVICE_CUH

#include "PxgD6JointData.h"
#include "PxgConstraintHelper.h"
#include <assert.h>

namespace physx
{

static PX_FORCE_INLINE PX_CUDA_CALLABLE float computeSwingAngle(float swingYZ, float swingW)
{
	return 4.0f * PxAtan2(swingYZ, 1.0f + swingW); // tan (t/2) = sin(t)/(1+cos t), so this is the quarter angle
}

static PX_FORCE_INLINE PX_CUDA_CALLABLE PxReal computePhi(const PxQuat& q)
{
	PxQuat twist = q;
	twist.normalize();

	PxReal angle = twist.getAngle();
	if (twist.x < 0.0f)
		angle = -angle;
	return angle;
}

static PX_CUDA_CALLABLE PxU32 setupConeSwingLimits(Px1DConstraint* constraint, PxU32 constraintCount, const PxgConstraintHelper& ch, const PxgD6JointData& data, const PxQuat& swing, const PxTransform& cA2w)
{
	PxVec3 axis;
	PxReal error;
	const Cm::ConeLimitHelperTanLess coneHelper(data.swingLimit.yAngle, data.swingLimit.zAngle);
	coneHelper.getLimit(swing, axis, error);
	ch.angularLimit(&constraint[constraintCount++], cA2w.rotate(axis), error, data.swingLimit);

	return constraintCount;
}

static PX_CUDA_CALLABLE PxU32 setupPyramidSwingLimits(Px1DConstraint* constraint, PxU32 constraintCount, PxgConstraintHelper& ch, const PxgD6JointData& data, const PxQuat& swing, const PxTransform& cA2w, bool useY, bool useZ)
{
	const PxQuat q = cA2w.q * swing;
	const PxgJointLimitPyramid& l = data.pyramidSwingLimit;
	if (useY)
		constraintCount = ch.anglePair(constraint, constraintCount, computeSwingAngle(swing.y, swing.w), l.yAngleMin, l.yAngleMax, q.getBasisVector1(), l);
	if (useZ)
		constraintCount = ch.anglePair(constraint, constraintCount, computeSwingAngle(swing.z, swing.w), l.zAngleMin, l.zAngleMax, q.getBasisVector2(), l);

	return constraintCount;
}

static PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 setupSingleSwingLimit(Px1DConstraint* constraints, PxU32 constraintCount, PxgConstraintHelper& ch, const PxgD6JointData& data, const PxVec3& axis, float swingYZ, float swingW, float swingLimitYZ)
{
	return ch.anglePair(constraints, constraintCount, computeSwingAngle(swingYZ, swingW), -swingLimitYZ, swingLimitYZ, axis, data.swingLimit);
}

static PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 setupDualConeSwingLimits(Px1DConstraint* constraints, PxU32 constraintCount, PxgConstraintHelper& ch, const PxgD6JointData& data, const PxVec3& axis, float sin, float swingLimitYZ)
{
	return ch.anglePair(constraints, constraintCount, PxAsin(sin), -swingLimitYZ, swingLimitYZ, axis.getNormalized(), data.swingLimit);
}

static PX_CUDA_CALLABLE PxU32 setupLinearLimit(Px1DConstraint* constraints, PxU32 constraintCount, PxgConstraintHelper& ch, const PxgJointLinearLimitPair& limit, const float origin, const PxVec3& axis)
{
	constraintCount = ch.linearLimit(constraints, constraintCount, axis, origin, limit.upper, limit);
	constraintCount = ch.linearLimit(constraints, constraintCount, -axis, -origin, -limit.lower, limit);
	return constraintCount;
}

PX_FORCE_INLINE PX_CUDA_CALLABLE void applyNeighborhoodOperator(const PxTransform& cA2w, PxTransform& cB2w)
{
	if (cA2w.q.dot(cB2w.q) < 0.0f)
		cB2w.q = -cB2w.q;
}

static constexpr PxU32 gDriveXDataIndex = 0;
PX_COMPILE_TIME_ASSERT(gDriveXDataIndex < PxgD6JointData::sDriveEntryCapacity);

static constexpr PxU32 gDriveYDataIndex = 1;
PX_COMPILE_TIME_ASSERT(gDriveYDataIndex < PxgD6JointData::sDriveEntryCapacity);

static constexpr PxU32 gDriveZDataIndex = 2;
PX_COMPILE_TIME_ASSERT(gDriveZDataIndex < PxgD6JointData::sDriveEntryCapacity);

static constexpr PxU32 gDriveTwistDataIndex = 3;
PX_COMPILE_TIME_ASSERT(gDriveTwistDataIndex < PxgD6JointData::sDriveEntryCapacity);

static constexpr PxU32 gDriveSwing1DataIndex = 4;
PX_COMPILE_TIME_ASSERT(gDriveSwing1DataIndex < PxgD6JointData::sDriveEntryCapacity);

static constexpr PxU32 gDriveSwing2DataIndex = 5;
PX_COMPILE_TIME_ASSERT(gDriveSwing2DataIndex < PxgD6JointData::sDriveEntryCapacity);

static constexpr PxU32 gDriveSlerpDataIndex = gDriveSwing2DataIndex;
PX_COMPILE_TIME_ASSERT(gDriveSlerpDataIndex < PxgD6JointData::sDriveEntryCapacity);

static __device__ PxU32 D6JointSolverPrep(Px1DConstraint* constraints, const PxgD6JointData& data,
	const PxTransform& bA2w, const PxTransform& bB2w,
	bool useExtendedLimits,
	PxVec3& cA2wOut, PxVec3& cB2wOut)
{
	PxTransform cA2w, cB2w;
	PxgConstraintHelper g(cA2w, cB2w, data, bA2w, bB2w);

	const PxU32 SWING1_FLAG = 1 << PxgD6Axis::eSWING1,
		SWING2_FLAG = 1 << PxgD6Axis::eSWING2,
		TWIST_FLAG = 1 << PxgD6Axis::eTWIST;

	const PxU32 ANGULAR_MASK = SWING1_FLAG | SWING2_FLAG | TWIST_FLAG;
	const PxU32 LINEAR_MASK = (1 << PxgD6Axis::eX) | (1 << PxgD6Axis::eY) | (1 << PxgD6Axis::eZ);

	const PxgD6JointDrive* drives = data.drive;
	PxU32 locked = data.locked, limited = data.limited, driving = data.driving;

	PxU32 constraintCount = 0;

	if (!useExtendedLimits)
		applyNeighborhoodOperator(cA2w, cB2w);

	const PxTransform cB2cA = cA2w.transformInv(cB2w);

	assert(data.c2b[0].isValid());
	assert(data.c2b[1].isValid());
	assert(cA2w.isValid());
	assert(cB2w.isValid());
	assert(cB2cA.isValid());

	PxMat33 cA2w_m(cA2w.q), cB2w_m(cB2w.q);

	PxVec3 bX = cB2w_m.column0, aY = cA2w_m.column1, aZ = cA2w_m.column2;

	if (driving & ((1 << PxgD6Drive::eX) | (1 << PxgD6Drive::eY) | (1 << PxgD6Drive::eZ)))
	{
		const PxVec3 posErr = data.drivePosition.p - cB2cA.p;
		for (PxU32 i = 0; i < 3; i++)
		{
			if (driving & (1 << (PxgD6Drive::eX + i)))
				g.linear(&constraints[constraintCount++], cA2w_m[i], -data.driveLinearVelocity[i], posErr[i], drives[gDriveXDataIndex + i]);

			PX_COMPILE_TIME_ASSERT(gDriveYDataIndex == (gDriveXDataIndex + 1));
			PX_COMPILE_TIME_ASSERT(gDriveZDataIndex == (gDriveYDataIndex + 1));
			PX_COMPILE_TIME_ASSERT(PxgD6Drive::eY == (PxgD6Drive::eX + 1));
			PX_COMPILE_TIME_ASSERT(PxgD6Drive::eZ == (PxgD6Drive::eY + 1));
		}
	}

	if (driving & ((1 << PxgD6Drive::eSLERP) | (1 << PxgD6Drive::eTWIST) | (1 << PxgD6Drive::eSWING1) | (1 << PxgD6Drive::eSWING2)))
	{
		const PxQuat d2cA_q = cB2cA.q.dot(data.drivePosition.q) > 0 ? data.drivePosition.q : -data.drivePosition.q;

		if (driving & (1 << PxgD6Drive::eSLERP))
		{
			const PxQuat delta = d2cA_q.getConjugate() * cB2cA.q;
			const PxVec3 velTarget = -cA2w.rotate(data.driveAngularVelocity);
			PxVec3 axis[3] = { PxVec3(1.f, 0, 0), PxVec3(0, 1.f, 0), PxVec3(0, 0, 1.f) };

			if (drives[gDriveSlerpDataIndex].stiffness != 0)
				computeJacobianAxes(axis, cA2w.q * d2cA_q, cB2w.q);

			for (PxU32 i = 0; i < 3; i++)
				g.angular(&constraints[constraintCount++], axis[i], axis[i].dot(velTarget), -delta.getImaginaryPart()[i], drives[gDriveSlerpDataIndex], PxConstraintSolveHint::eSLERP_SPRING);
		}
		else
		{
			const PxVec3& v = data.driveAngularVelocity;
			const PxQuat delta = cB2cA.q * d2cA_q.getConjugate();

			if (driving & (1 << PxgD6Drive::eTWIST))
			{
				const PxReal errX = -2.0f * delta.x;
				g.angular(&constraints[constraintCount++], cA2w_m.column0, v.x, errX, drives[gDriveTwistDataIndex]);
			}

			if (driving & ((1 << PxgD6Drive::eSWING1) | (1 << PxgD6Drive::eSWING2)))
			{
				const PxVec3 err = delta.getBasisVector0();

				if (driving & (1 << PxgD6Drive::eSWING1))
				{
					const PxReal errY = err.z;
					g.angular(&constraints[constraintCount++], aY, v.y, errY, drives[gDriveSwing1DataIndex]);
				}

				if (driving & (1 << PxgD6Drive::eSWING2))
				{
					const PxReal errZ = -err.y;
					g.angular(&constraints[constraintCount++], aZ, v.z, errZ, drives[gDriveSwing2DataIndex]);
				}
			}
		}
	}

	if (limited & ANGULAR_MASK)
	{
		PxQuat swing, twist;
		PxSeparateSwingTwist(cB2cA.q, swing, twist);

		if (limited & SWING1_FLAG && limited & SWING2_FLAG)
		{
			if (data.mUseConeLimit)
				constraintCount = setupConeSwingLimits(constraints, constraintCount, g, data, swing, cA2w);
			if (data.mUsePyramidLimits)
				constraintCount = setupPyramidSwingLimits(constraints, constraintCount, g, data, swing, cA2w, true, true);
		}
		else
		{
			if (limited & SWING1_FLAG)
			{
				if (locked & SWING2_FLAG)
				{
					if (data.mUsePyramidLimits)
						constraintCount = setupPyramidSwingLimits(constraints, constraintCount, g, data, swing, cA2w, true, false);
					else
						constraintCount = setupSingleSwingLimit(constraints, constraintCount, g, data, aY, swing.y, swing.w, data.swingLimit.yAngle);
				}
				else
				{
					constraintCount = setupDualConeSwingLimits(constraints, constraintCount, g, data, aZ.cross(bX), -aZ.dot(bX), data.swingLimit.yAngle);
				}
			}
			if (limited & SWING2_FLAG)
			{
				if (locked & SWING1_FLAG)
				{
					if (data.mUsePyramidLimits)
						constraintCount = setupPyramidSwingLimits(constraints, constraintCount, g, data, swing, cA2w, false, true);
					else
						constraintCount = setupSingleSwingLimit(constraints, constraintCount, g, data, aZ, swing.z, swing.w, data.swingLimit.zAngle);
				}
				else
				{
					constraintCount = setupDualConeSwingLimits(constraints, constraintCount, g, data, -aY.cross(bX), aY.dot(bX), data.swingLimit.zAngle);
				}
			}
		}

		if (limited & TWIST_FLAG)
		{
			constraintCount = g.anglePair(constraints, constraintCount, computePhi(twist), data.twistLimit.lower, data.twistLimit.upper, cB2w_m.column0, data.twistLimit);
		}
	}

	if (limited & LINEAR_MASK)
	{
		if (data.mUseDistanceLimit)
		{
			PxVec3 limitDir = PxVec3(0);
			for (PxU32 i = 0; i < 3; i++)
			{
				if (limited & (1 << (PxgD6Axis::eX + i)))
					limitDir += cA2w_m[i] * cB2cA.p[i];
			}
			PxReal distance = limitDir.magnitude();
			if (distance > data.distanceMinDist)
				constraintCount = g.linearLimit(constraints, constraintCount, limitDir * (1.0f / distance), distance, data.distanceLimit.value, data.distanceLimit);
		}

		if (data.mUseNewLinearLimits)
		{
			const PxVec3& bOriginInA = cB2cA.p;
			if ((limited & (1 << PxgD6Axis::eX)) && data.linearLimitX.lower <= data.linearLimitX.upper)
				constraintCount = setupLinearLimit(constraints, constraintCount, g, data.linearLimitX, bOriginInA.x, cA2w_m.column0);
			if ((limited & (1 << PxgD6Axis::eY)) && data.linearLimitY.lower <= data.linearLimitY.upper)
				constraintCount = setupLinearLimit(constraints, constraintCount, g, data.linearLimitY, bOriginInA.y, cA2w_m.column1);
			if ((limited & (1 << PxgD6Axis::eZ)) && data.linearLimitZ.lower <= data.linearLimitZ.upper)
				constraintCount = setupLinearLimit(constraints, constraintCount, g, data.linearLimitZ, bOriginInA.z, cA2w_m.column2);
		}
	}

	PxU32 angularLocked = locked & ANGULAR_MASK;

	if (angularLocked == SWING1_FLAG)
	{
		g.angularHard(&constraints[constraintCount++], bX.cross(aZ), -bX.dot(aZ));
		locked &= ~SWING1_FLAG;
	}
	else if (angularLocked == SWING2_FLAG)
	{
		locked &= ~SWING2_FLAG;
		g.angularHard(&constraints[constraintCount++], bX.cross(aY), -bX.dot(aY));
	}

	cB2wOut = cB2w.p;

	PxVec3 ra;
	constraintCount = g.prepareLockedAxes(constraints, constraintCount, cA2w.q, cB2w.q, cB2cA.p, locked & 7, locked >> 3, ra);
	cA2wOut = ra + bA2w.p;

	return constraintCount;
}

} // namespace physx

#endif
