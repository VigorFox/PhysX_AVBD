// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Standalone non-CUDA AVBD verification: never creates PxCudaContextManager,
// keeping desc.cudaContextManager = NULL to prove Vulkan/WebGPU decoupling.

#include "PxPhysicsAPI.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace physx;

namespace {
struct ContactCounter : PxSimulationEventCallback
{
	PxRigidActor* watched = NULL;
	PxReal impulseY = 0;
	void onContact(const PxContactPairHeader& h, const PxContactPair* pairs, PxU32 count) PX_OVERRIDE
	{
		if(h.actors[0] != watched && h.actors[1] != watched) return;
		for(PxU32 i = 0; i < count; ++i)
		{
			PxContactPairPoint pts[8];
			const PxU32 n = pairs[i].extractContacts(pts, 8);
			for(PxU32 j = 0; j < n; ++j) impulseY += PxAbs(pts[j].impulse.y);
		}
	}
	void onConstraintBreak(PxConstraintInfo*, PxU32) PX_OVERRIDE {}
	void onWake(PxActor**, PxU32) PX_OVERRIDE {}
	void onSleep(PxActor**, PxU32) PX_OVERRIDE {}
	void onTrigger(PxTriggerPair*, PxU32) PX_OVERRIDE {}
	void onAdvance(const PxRigidBody*const*, const PxTransform*, PxU32) PX_OVERRIDE {}
};

PxFilterFlags contactNotifyFilter(PxFilterObjectAttributes, PxFilterData,
	PxFilterObjectAttributes, PxFilterData, PxPairFlags& flags, const void*, PxU32)
{
	flags = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eNOTIFY_TOUCH_FOUND |
		PxPairFlag::eNOTIFY_TOUCH_PERSISTS | PxPairFlag::eNOTIFY_CONTACT_POINTS;
	return PxFilterFlag::eDEFAULT;
}
} // namespace

int main()
{
	PxDefaultAllocator alloc;
	PxDefaultErrorCallback errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	if(!foundation) return 2;
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
	if(!physics) return 2;
	PxMaterial* material = physics->createMaterial(0.5f, 0.5f, 0.0f);
	PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(4);

	ContactCounter reporter;
	PxSceneDesc desc(physics->getTolerancesScale());
	desc.gravity = PxVec3(0.f, -9.81f, 0.f);
	desc.solverType = PxSolverType::eAVBD;
	desc.cpuDispatcher = dispatcher;
	desc.cudaContextManager = NULL;
	desc.filterShader = contactNotifyFilter;
	desc.simulationEventCallback = &reporter;

	PxScene* scene = physics->createScene(desc);
	if(!scene) return 2;
	PxRigidStatic* floor = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *material);
	scene->addActor(*floor);

	// 1. Resting sphere on static box (contact impulse check)
	PxRigidStatic* support = PxCreateStatic(*physics, PxTransform(PxVec3(-4.f, 0.5f, 0.f)), PxBoxGeometry(1.f, 0.5f, 1.f), *material);
	PxRigidDynamic* ball = PxCreateDynamic(*physics, PxTransform(PxVec3(-4.f, 1.4f, 0.f)), PxSphereGeometry(0.4f), *material, 1.f);
	ball->setSolverIterationCounts(4, 1);
	ball->setLinearDamping(0.f);
	ball->setAngularDamping(0.f);
	scene->addActor(*support);
	scene->addActor(*ball);
	reporter.watched = ball;

	// 2. 600-body connected sliding strip (exercises multi-block WGSL path >256)
	std::vector<PxRigidDynamic*> strip;
	strip.reserve(600);
	for(PxU32 i = 0; i < 600; ++i)
	{
		auto* b = PxCreateDynamic(*physics, PxTransform(PxVec3(0.8f * i, 0.4f, 4.f)), PxSphereGeometry(0.4f), *material, 1.f);
		b->setSolverIterationCounts(4, 1);
		b->setSleepThreshold(0.f);
		b->setLinearDamping(0.f);
		b->setAngularDamping(0.f);
		b->setLinearVelocity(PxVec3(0.f, 0.f, 0.7f));
		scene->addActor(*b);
		strip.push_back(b);
	}

	const PxReal dt = 1.f / 60.f;
	const PxReal weightImpulse = ball->getMass() * 9.81f * dt;
	PxReal impSum = 0.f;
	PxU32 impCount = 0;
	PxReal maxStripHeightErr = 0.f;
	bool pass = true;

	for(PxU32 f = 0; f < 40; ++f)
	{
		reporter.impulseY = 0.f;
		scene->simulate(dt);
		PxU32 stepErr = 0;
		pass &= scene->fetchResults(true, &stepErr) && stepErr == 0;
		if(f >= 4 && reporter.impulseY > 0.f)
		{
			impSum += reporter.impulseY;
			++impCount;
		}
		for(PxU32 i = 0; i < 600; ++i)
		{
			const PxVec3 p = strip[i]->getGlobalPose().p;
			pass &= p.isFinite() && strip[i]->getLinearVelocity().isFinite();
			maxStripHeightErr = PxMax(maxStripHeightErr, PxAbs(p.y - 0.4f));
		}
	}
	const PxReal supportRatio = impCount ? impSum / (impCount * weightImpulse) : 0.f;
	const PxReal restY = ball->getGlobalPose().p.y;
	PxReal avgZ = 0.f;
	for(PxU32 i = 0; i < 600; ++i) avgZ += (strip[i]->getGlobalPose().p.z - 4.f) / 600.f;

	pass &= PxAbs(restY - 1.4f) < 0.01f && impCount > 5 && PxAbs(supportRatio - 1.f) < 0.03f;
	pass &= maxStripHeightErr < 0.02f && avgZ > 0.25f && avgZ < 0.45f;

	std::printf("[AVBD_NO_CUDA_PROBE] restY=%g supportOverWeight=%g stripHeightErr=%g avgZ=%g pass=%u\n",
		double(restY), double(supportRatio), double(maxStripHeightErr), double(avgZ), unsigned(pass));

	for(auto* b : strip) b->release();
	ball->release();
	support->release();
	floor->release();
	scene->release();
	dispatcher->release();
	material->release();
	physics->release();
	foundation->release();
	return pass ? 0 : 1;
}
