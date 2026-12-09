// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Prints the host layout of every AVBD device struct. tools/slang_abi_check.py
// compares this against Slang's reflection JSON for the same source.

#include "DyAvbdRigidContactStep.h"
#include "DyAvbdVelocityContact.h"

#include <cstddef>
#include <cstdio>

using namespace physx::Dy;

// Slang ABI names for the PhysX math aggregates.
using AvbdVec3 = physx::PxVec3;
using AvbdQuat = physx::PxQuat;
using AvbdMat33 = physx::PxMat33;
using AvbdTransform = physx::PxTransform;

#define AVBD_STRUCT(S) std::printf("struct %s %zu %zu\n", #S, sizeof(S), alignof(S))
#define AVBD_FIELD(S, F) \
	std::printf("field %s %s %zu %zu\n", #S, #F, offsetof(S, F), sizeof(((S*)0)->F))

int main()
{
	AVBD_STRUCT(AvbdVec3);
	AVBD_FIELD(AvbdVec3, x);
	AVBD_FIELD(AvbdVec3, y);
	AVBD_FIELD(AvbdVec3, z);

	AVBD_STRUCT(AvbdQuat);
	AVBD_FIELD(AvbdQuat, x);
	AVBD_FIELD(AvbdQuat, y);
	AVBD_FIELD(AvbdQuat, z);
	AVBD_FIELD(AvbdQuat, w);

	AVBD_STRUCT(AvbdMat33);
	AVBD_FIELD(AvbdMat33, column0);
	AVBD_FIELD(AvbdMat33, column1);
	AVBD_FIELD(AvbdMat33, column2);

	AVBD_STRUCT(AvbdTransform);
	AVBD_FIELD(AvbdTransform, q);
	AVBD_FIELD(AvbdTransform, p);

	AVBD_STRUCT(AvbdPredictionInput);
	AVBD_FIELD(AvbdPredictionInput, position);
	AVBD_FIELD(AvbdPredictionInput, rotation);
	AVBD_FIELD(AvbdPredictionInput, velocity);
	AVBD_FIELD(AvbdPredictionInput, angularVelocity);
	AVBD_FIELD(AvbdPredictionInput, inverseInertia);
	AVBD_FIELD(AvbdPredictionInput, inverseMass);
	AVBD_FIELD(AvbdPredictionInput, accelerationScale);

	AVBD_STRUCT(AvbdVelocityLimits);
	AVBD_FIELD(AvbdVelocityLimits, linearDecay);
	AVBD_FIELD(AvbdVelocityLimits, angularDecay);
	AVBD_FIELD(AvbdVelocityLimits, linearLimitSq);
	AVBD_FIELD(AvbdVelocityLimits, angularLimitSq);

	AVBD_STRUCT(AvbdInertialMotion);
	AVBD_FIELD(AvbdInertialMotion, target);
	AVBD_FIELD(AvbdInertialMotion, rotationTarget);
	AVBD_FIELD(AvbdInertialMotion, velocity);
	AVBD_FIELD(AvbdInertialMotion, angularVelocity);

	AVBD_STRUCT(AvbdInertialMetric);
	AVBD_FIELD(AvbdInertialMetric, massInvH2);
	AVBD_FIELD(AvbdInertialMetric, inertiaWorldInvH2);

	AVBD_STRUCT(AvbdPredictionResult);
	AVBD_FIELD(AvbdPredictionResult, motion);
	AVBD_FIELD(AvbdPredictionResult, metric);

	AVBD_STRUCT(AvbdDeviceDual);
	AVBD_FIELD(AvbdDeviceDual, force);
	AVBD_FIELD(AvbdDeviceDual, penalty);
	AVBD_FIELD(AvbdDeviceDual, stick);

	AVBD_STRUCT(AvbdDeviceHistory);
	AVBD_FIELD(AvbdDeviceHistory, dual);
	AVBD_FIELD(AvbdDeviceHistory, t0);
	AVBD_FIELD(AvbdDeviceHistory, t1);

	AVBD_STRUCT(AvbdVelocityPair);
	AVBD_FIELD(AvbdVelocityPair, linear);
	AVBD_FIELD(AvbdVelocityPair, angular);

	AVBD_STRUCT(AvbdVelocityTile);
	AVBD_FIELD(AvbdVelocityTile, begin);
	AVBD_FIELD(AvbdVelocityTile, end);
	AVBD_FIELD(AvbdVelocityTile, colors);

	AVBD_STRUCT(AvbdVelocityAxis);
	AVBD_FIELD(AvbdVelocityAxis, direction);
	AVBD_FIELD(AvbdVelocityAxis, spin);

	AVBD_STRUCT(AvbdVelocityPoint);
	AVBD_FIELD(AvbdVelocityPoint, axes);
	AVBD_FIELD(AvbdVelocityPoint, arms);
	AVBD_FIELD(AvbdVelocityPoint, normalResponse);
	AVBD_FIELD(AvbdVelocityPoint, inverseMass);
	AVBD_FIELD(AvbdVelocityPoint, friction);

	AVBD_STRUCT(AvbdDeviceContact);
	AVBD_FIELD(AvbdDeviceContact, bodies);
	AVBD_FIELD(AvbdDeviceContact, axes);
	AVBD_FIELD(AvbdDeviceContact, normalArms);
	AVBD_FIELD(AvbdDeviceContact, tangentArms);
	AVBD_FIELD(AvbdDeviceContact, offset);
	AVBD_FIELD(AvbdDeviceContact, normalC0);
	AVBD_FIELD(AvbdDeviceContact, tangentC0);
	AVBD_FIELD(AvbdDeviceContact, tangentC1);
	AVBD_FIELD(AvbdDeviceContact, friction);
	AVBD_FIELD(AvbdDeviceContact, minForce);
	AVBD_FIELD(AvbdDeviceContact, restitution);
	AVBD_FIELD(AvbdDeviceContact, sphereRadius);
	AVBD_FIELD(AvbdDeviceContact, sphereMask);
	AVBD_FIELD(AvbdDeviceContact, fresh);
	AVBD_FIELD(AvbdDeviceContact, previous);
	AVBD_FIELD(AvbdDeviceContact, initial);
	AVBD_FIELD(AvbdDeviceContact, padding);

	AVBD_STRUCT(AvbdInputChunk);
	AVBD_FIELD(AvbdInputChunk, words);

	AVBD_STRUCT(AvbdInputPatch);
	AVBD_FIELD(AvbdInputPatch, value);
	AVBD_FIELD(AvbdInputPatch, index);

	AVBD_STRUCT(AvbdMaterialRow);
	AVBD_FIELD(AvbdMaterialRow, rowIndex);
	AVBD_FIELD(AvbdMaterialRow, armA);
	AVBD_FIELD(AvbdMaterialRow, armB);
	AVBD_FIELD(AvbdMaterialRow, positionNormalImpulse);
	AVBD_FIELD(AvbdMaterialRow, normalImpulse);
	AVBD_FIELD(AvbdMaterialRow, normalCapacity);
	AVBD_FIELD(AvbdMaterialRow, tangentImpulse0);
	AVBD_FIELD(AvbdMaterialRow, tangentImpulse1);
	AVBD_FIELD(AvbdMaterialRow, normalTarget);
	AVBD_FIELD(AvbdMaterialRow, normalEffectiveMass);
	AVBD_FIELD(AvbdMaterialRow, maxNormalImpulse);
	AVBD_FIELD(AvbdMaterialRow, tangentStep);
	AVBD_FIELD(AvbdMaterialRow, tangentInverse);
	AVBD_FIELD(AvbdMaterialRow, solveNormal);
	AVBD_FIELD(AvbdMaterialRow, solveTangent);
	AVBD_FIELD(AvbdMaterialRow, normalLinearOnly);

	AVBD_STRUCT(AvbdMaterialResidual);
	AVBD_FIELD(AvbdMaterialResidual, error);
	AVBD_FIELD(AvbdMaterialResidual, scale);

	AVBD_STRUCT(AvbdContactStepView);
	AVBD_FIELD(AvbdContactStepView, input);
	AVBD_FIELD(AvbdContactStepView, rows);
	AVBD_FIELD(AvbdContactStepView, offsets);
	AVBD_FIELD(AvbdContactStepView, incidences);
	AVBD_FIELD(AvbdContactStepView, blocks);
	AVBD_FIELD(AvbdContactStepView, motion);
	AVBD_FIELD(AvbdContactStepView, metric);
	AVBD_FIELD(AvbdContactStepView, poses);
	AVBD_FIELD(AvbdContactStepView, dual);
	AVBD_FIELD(AvbdContactStepView, invalid);
	AVBD_FIELD(AvbdContactStepView, previous);
	AVBD_FIELD(AvbdContactStepView, next);
	AVBD_FIELD(AvbdContactStepView, limits);
	AVBD_FIELD(AvbdContactStepView, velocity);
	AVBD_FIELD(AvbdContactStepView, points);
	AVBD_FIELD(AvbdContactStepView, material);
	AVBD_FIELD(AvbdContactStepView, impulses);
	AVBD_FIELD(AvbdContactStepView, colorOffsets);
	AVBD_FIELD(AvbdContactStepView, materialOrder);
	AVBD_FIELD(AvbdContactStepView, islandOffsets);
	AVBD_FIELD(AvbdContactStepView, tileLanes);
	AVBD_FIELD(AvbdContactStepView, activeThrough);
	AVBD_FIELD(AvbdContactStepView, tiles);
	AVBD_FIELD(AvbdContactStepView, dt);
	AVBD_FIELD(AvbdContactStepView, beta);
	AVBD_FIELD(AvbdContactStepView, bounceThreshold);

	return 0;
}
