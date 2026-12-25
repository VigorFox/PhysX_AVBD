// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxPhysicsAPI.h"
#include "PxDirectGPUAPI.h"
#include "foundation/PxProfiler.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxD6Joint.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

using namespace physx;

namespace
{
struct ZoneStat
{
	double totalMs = 0.0;
	PxU64 calls = 0;
};

struct ProbeProfiler : PxProfilerCallback
{
	std::mutex mutex;
	bool recording = false;
	std::map<std::string, ZoneStat> stats;

	void* zoneStart(const char* /*eventName*/, bool /*detached*/, uint64_t /*contextId*/) PX_OVERRIDE
	{
		if (!recording)
			return NULL;
		auto* stamp = new std::chrono::steady_clock::time_point(std::chrono::steady_clock::now());
		return stamp;
	}

	void zoneEnd(void* profilerData, const char* eventName, bool /*detached*/, uint64_t /*contextId*/) PX_OVERRIDE
	{
		auto* stamp = static_cast<std::chrono::steady_clock::time_point*>(profilerData);
		if (!stamp)
			return;
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - *stamp).count();
		delete stamp;
		if (!recording)
			return;
		std::lock_guard<std::mutex> lock(mutex);
		ZoneStat& s = stats[eventName ? eventName : "(null)"];
		s.totalMs += ms;
		++s.calls;
	}

	void dumpAndReset(const char* workload, const char* mode)
	{
		std::vector<std::pair<std::string, ZoneStat>> items;
		{
			std::lock_guard<std::mutex> lock(mutex);
			items.assign(stats.begin(), stats.end());
			stats.clear();
		}
		std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
			return a.second.totalMs > b.second.totalMs;
		});
		const size_t limit = PxMin<size_t>(items.size(), 16u);
		for (size_t i = 0; i < limit; ++i)
		{
			std::printf("[GPU_FULL_PROFILE] workload=%s mode=%s zone=%s totalMs=%.4f calls=%llu\n",
				workload, mode, items[i].first.c_str(), items[i].second.totalMs,
				static_cast<unsigned long long>(items[i].second.calls));
		}
	}
};

struct Errors : PxDefaultErrorCallback
{
	std::atomic<unsigned> count{ 0 };
	std::atomic<unsigned> invalidOpCount{ 0 };
	bool suppressExpectedInvalidOp = false;

	void reportError(PxErrorCode::Enum code, const char* text, const char* file, int line) PX_OVERRIDE
	{
		if (code == PxErrorCode::eINVALID_OPERATION)
		{
			++invalidOpCount;
			if (suppressExpectedInvalidOp)
				return;
		}
		if (code >= PxErrorCode::eINVALID_PARAMETER)
			++count;
		PxDefaultErrorCallback::reportError(code, text, file, line);
	}
};

struct ScopedAssertCapture : PxAssertHandler
{
	PxAssertHandler& prev;
	unsigned count;

	ScopedAssertCapture() : prev(PxGetAssertHandler()), count(0u)
	{
		PxSetAssertHandler(*this);
	}
	~ScopedAssertCapture()
	{
		PxSetAssertHandler(prev);
	}
	void operator()(const char* /*exp*/, const char* /*file*/, int /*line*/, bool& ignore) PX_OVERRIDE
	{
		++count;
		ignore = true;
	}
};

struct ContactReport : PxSimulationEventCallback
{
	PxRigidActor* watched = NULL;
	PxReal lastImpulseY = 0.0f;
	PxReal maxImpulseY = 0.0f;
	PxU32 contactFrames = 0;

	void onContact(const PxContactPairHeader& header, const PxContactPair* pairs, PxU32 nbPairs) PX_OVERRIDE
	{
		if (header.actors[0] != watched && header.actors[1] != watched)
			return;
		PxReal sum = 0.0f;
		for (PxU32 i = 0; i < nbPairs; ++i)
		{
			PxContactPairPoint pts[8];
			const PxU32 n = pairs[i].extractContacts(pts, 8);
			for (PxU32 j = 0; j < n; ++j)
				sum += PxAbs(pts[j].impulse.y);
		}
		if (sum > 0.0f)
			++contactFrames;
		lastImpulseY = sum;
		maxImpulseY = PxMax(maxImpulseY, sum);
	}
	void onConstraintBreak(PxConstraintInfo*, PxU32) PX_OVERRIDE {}
	void onWake(PxActor**, PxU32) PX_OVERRIDE {}
	void onSleep(PxActor**, PxU32) PX_OVERRIDE {}
	void onTrigger(PxTriggerPair*, PxU32) PX_OVERRIDE {}
	void onAdvance(const PxRigidBody* const*, const PxTransform*, PxU32) PX_OVERRIDE {}
};

PxFilterFlags notifyContacts(PxFilterObjectAttributes, PxFilterData, PxFilterObjectAttributes, PxFilterData,
	PxPairFlags& flags, const void*, PxU32)
{
	flags = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eNOTIFY_TOUCH_FOUND |
		PxPairFlag::eNOTIFY_TOUCH_PERSISTS | PxPairFlag::eNOTIFY_CONTACT_POINTS;
	return PxFilterFlag::eDEFAULT;
}

PxSceneDesc makeAvbdGpuDesc(PxPhysics& physics, PxCpuDispatcher* dispatcher, PxCudaContextManager* cuda, bool directGpu = false)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = PxSolverType::eAVBD;
	desc.cudaContextManager = cuda;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	if (directGpu)
		desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	desc.gpuDynamicsConfig.maxRigidContactCount = 1024 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 256 * 1024;
	return desc;
}

bool stepScene(PxScene& scene, PxReal dt, double* elapsedMs = NULL)
{
	const auto t0 = std::chrono::steady_clock::now();
	scene.simulate(dt);
	PxU32 err = 0;
	const bool ok = scene.fetchResults(true, &err) && err == 0u;
	if (elapsedMs)
		*elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	return ok;
}

bool testRebound(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*floor);

	PxRigidDynamic* ball = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 1.4f, 0.0f)), PxSphereGeometry(0.4f), mat, 1.0f);
	ball->setSolverIterationCounts(4, 1);
	ball->setSleepThreshold(0.0f);
	ball->setLinearDamping(0.0f);
	ball->setAngularDamping(0.0f);
	scene->addActor(*ball);

	const PxReal dt = 1.0f / 60.0f;
	PxReal maxUpVel = 0.0f;
	PxReal minY = 10.0f;
	bool ok = true;
	for (PxU32 f = 0; f < 90; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxVec3 p = ball->getGlobalPose().p;
		const PxVec3 v = ball->getLinearVelocity();
		ok &= p.isFinite() && v.isFinite();
		minY = PxMin(minY, p.y);
		maxUpVel = PxMax(maxUpVel, v.y);
	}
	const PxReal expected = 2.28900f;
	const bool pass = ok && errors.count == err0 &&
		PxAbs(maxUpVel - expected) < 0.06f && minY > 0.35f && minY < 0.42f;
	std::printf("[GPU_FULL_TEST] case=rebound reboundVy=%.5f expected=%.5f minY=%.5f pass=%u\n",
		double(maxUpVel), double(expected), double(minY), unsigned(pass));

	ball->release();
	floor->release();
	scene->release();
	return pass;
}

bool testRestSleepWakeRebound(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxMaterial* mat = physics.createMaterial(0.3f, 0.3f, 0.5f);
	ContactReport report;
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	desc.filterShader = notifyContacts;
	desc.simulationEventCallback = &report;
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidStatic* lowerFloor = PxCreatePlane(physics, PxPlane(0, 1, 0, 1.0f), *mat);
	PxRigidStatic* slab = PxCreateStatic(physics, PxTransform(PxVec3(0.0f, -0.5f, 0.0f)), PxBoxGeometry(2.0f, 0.5f, 2.0f), *mat);
	PxRigidDynamic* ball = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 0.4f, 0.0f)), PxSphereGeometry(0.4f), *mat, 1.0f);
	ball->setSolverIterationCounts(4, 1);
	ball->setLinearDamping(0.0f);
	ball->setAngularDamping(0.0f);
	report.watched = ball;

	scene->addActor(*lowerFloor);
	scene->addActor(*slab);
	scene->addActor(*ball);

	const PxReal dt = 1.0f / 60.0f;
	const PxReal weightImpulse = ball->getMass() * 9.81f * dt;
	bool ok = true;
	PxReal supportRatio = 0.0f;
	bool sleptOnSlab = false;

	for (PxU32 f = 0; f < 240; ++f)
	{
		ok &= stepScene(*scene, dt);
		if (f == 20)
			supportRatio = report.lastImpulseY / weightImpulse;
		if (ball->isSleeping())
		{
			sleptOnSlab = true;
			break;
		}
	}

	// Remove support slab -> must wake, fall onto y=-1.0 floor, rebound, settle at y=-0.6, and re-sleep.
	scene->removeActor(*slab);
	bool wokeAfterRemoval = false;
	PxReal maxAirRebound = -100.0f;
	bool resleptOnFloor = false;
	for (PxU32 f = 0; f < 300; ++f)
	{
		ok &= stepScene(*scene, dt);
		if (!ball->isSleeping())
			wokeAfterRemoval = true;
		maxAirRebound = PxMax(maxAirRebound, ball->getLinearVelocity().y);
		if (wokeAfterRemoval && f > 20 && ball->isSleeping())
		{
			resleptOnFloor = true;
			break;
		}
	}
	const PxReal finalY = ball->getGlobalPose().p.y;
	const bool pass = ok && errors.count == err0 &&
		supportRatio > 0.95f && supportRatio < 1.05f &&
		sleptOnSlab && wokeAfterRemoval && maxAirRebound > 0.5f && resleptOnFloor &&
		PxAbs(finalY - (-0.6f)) < 0.03f;
	std::printf("[GPU_FULL_TEST] case=rest_sleep_wake_rebound supportRatio=%.4f slept1=%u woke=%u rebound=%.4f slept2=%u finalY=%.4f pass=%u\n",
		double(supportRatio), unsigned(sleptOnSlab), unsigned(wokeAfterRemoval),
		double(maxAirRebound), unsigned(resleptOnFloor), double(finalY), unsigned(pass));

	ball->release();
	slab->release();
	lowerFloor->release();
	scene->release();
	mat->release();
	return pass;
}

bool testCoulombSlide(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxMaterial* mat = physics.createMaterial(0.4f, 0.4f, 0.0f);
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), *mat);
	scene->addActor(*floor);

	PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 0.5f, 0.0f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.0f);
	box->setSolverIterationCounts(4, 1);
	box->setSleepThreshold(0.0f);
	box->setLinearDamping(0.0f);
	box->setAngularDamping(0.0f);
	box->setLinearVelocity(PxVec3(3.0f, 0.0f, 0.0f));
	scene->addActor(*box);

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	for (PxU32 f = 0; f < 120; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= box->getGlobalPose().isFinite() && box->getLinearVelocity().isFinite();
	}

	const PxTransform pose = box->getGlobalPose();
	const PxReal speed = box->getLinearVelocity().magnitude();
	const PxReal expectedX = 1.11636f;
	const bool upright = PxAbs(pose.q.rotate(PxVec3(0, 1, 0)).y) > 0.99f;
	const bool pass = ok && errors.count == err0 &&
		PxAbs(pose.p.x - expectedX) < 0.06f && speed < 0.01f && upright && PxAbs(pose.p.y - 0.5f) < 0.02f;
	std::printf("[GPU_FULL_TEST] case=coulomb_slide x=%.5f expected=%.5f speed=%.6f upright=%u pass=%u\n",
		double(pose.p.x), double(expectedX), double(speed), unsigned(upright), unsigned(pass));

	box->release();
	floor->release();
	scene->release();
	mat->release();
	return pass;
}

bool testDynamicPairImpact(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	desc.gravity = PxVec3(0.0f);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidDynamic* a = PxCreateDynamic(physics, PxTransform(PxVec3(-0.45f, 0.0f, 0.0f)), PxSphereGeometry(0.4f), mat, 1.0f);
	PxRigidDynamic* b = PxCreateDynamic(physics, PxTransform(PxVec3(0.45f, 0.0f, 0.0f)), PxSphereGeometry(0.4f), mat, 1.0f);
	for (auto* body : { a, b })
	{
		body->setSolverIterationCounts(4, 1);
		body->setSleepThreshold(0.0f);
		body->setLinearDamping(0.0f);
		body->setAngularDamping(0.0f);
	}
	a->setLinearVelocity(PxVec3(2.0f, 0.0f, 0.0f));
	b->setLinearVelocity(PxVec3(-2.0f, 0.0f, 0.0f));
	scene->addActor(*a);
	scene->addActor(*b);

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	PxReal maxMomentumErr = 0.0f;
	for (PxU32 f = 0; f < 30; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxVec3 net = a->getLinearVelocity() + b->getLinearVelocity();
		maxMomentumErr = PxMax(maxMomentumErr, net.magnitude());
	}
	const PxReal va = a->getLinearVelocity().x;
	const PxReal vb = b->getLinearVelocity().x;
	const bool pass = ok && errors.count == err0 && maxMomentumErr < 1.0e-3f &&
		PxAbs(va - (-1.0f)) < 0.05f && PxAbs(vb - 1.0f) < 0.05f;
	std::printf("[GPU_FULL_TEST] case=dynamic_pair_impact va=%.5f vb=%.5f netErr=%.6f pass=%u\n",
		double(va), double(vb), double(maxMomentumErr), unsigned(pass));

	a->release();
	b->release();
	scene->release();
	return pass;
}

bool testEccentricSpin(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*floor);

	PxRigidDynamic* box = PxCreateDynamic(physics,
		PxTransform(PxVec3(0.0f, 1.4f, 0.0f), PxQuat(0.37f, PxVec3(0, 0, 1))),
		PxBoxGeometry(0.3f, 0.5f, 0.4f), mat, 1.0f);
	box->setSolverIterationCounts(4, 1);
	box->setSleepThreshold(0.0f);
	box->setLinearDamping(0.0f);
	box->setAngularDamping(0.0f);
	scene->addActor(*box);

	const PxReal dt = 1.0f / 60.0f;
	PxReal peakAng = 0.0f;
	PxReal minY = 10.0f;
	bool ok = true;
	for (PxU32 f = 0; f < 180; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxTransform p = box->getGlobalPose();
		ok &= p.isFinite() && box->getLinearVelocity().isFinite() && box->getAngularVelocity().isFinite();
		peakAng = PxMax(peakAng, box->getAngularVelocity().magnitude());
		minY = PxMin(minY, p.p.y);
	}
	const PxReal finalY = box->getGlobalPose().p.y;
	const bool pass = ok && errors.count == err0 && peakAng > 1.0f && minY > 0.25f && finalY > 0.28f && finalY < 0.55f;
	std::printf("[GPU_FULL_TEST] case=eccentric_spin peakAng=%.4f minY=%.4f finalY=%.4f pass=%u\n",
		double(peakAng), double(minY), double(finalY), unsigned(pass));

	box->release();
	floor->release();
	scene->release();
	return pass;
}

bool testLockedAxes(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxMaterial* mat = physics.createMaterial(0.3f, 0.3f, 0.0f);
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	// Tilted ramp pushes a dynamic box laterally (+X) while X and angular Y/Z are locked.
	PxRigidStatic* ramp = PxCreateStatic(physics,
		PxTransform(PxVec3(0.0f, 0.0f, 0.0f), PxQuat(-0.4f, PxVec3(0, 0, 1))),
		PxBoxGeometry(5.0f, 0.2f, 5.0f), *mat);
	scene->addActor(*ramp);

	PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)), PxBoxGeometry(0.4f, 0.4f, 0.4f), *mat, 1.0f);
	box->setSolverIterationCounts(4, 1);
	box->setSleepThreshold(0.0f);
	box->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_X |
		PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y | PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
	scene->addActor(*box);

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	PxReal maxLockedErr = 0.0f;
	for (PxU32 f = 0; f < 90; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxVec3 v = box->getLinearVelocity();
		const PxVec3 w = box->getAngularVelocity();
		const PxVec3 p = box->getGlobalPose().p;
		maxLockedErr = PxMax(maxLockedErr, PxMax(PxAbs(p.x), PxMax(PxAbs(v.x), PxMax(PxAbs(w.y), PxAbs(w.z)))));
	}
	const bool movedDownY = box->getGlobalPose().p.y < 0.82f && box->getGlobalPose().p.y > 0.76f;
	const bool pass = ok && errors.count == err0 && maxLockedErr < 1.0e-5f && movedDownY;
	std::printf("[GPU_FULL_TEST] case=locked_axes maxLockedErr=%.6g finalY=%.4f pass=%u\n",
		double(maxLockedErr), double(box->getGlobalPose().p.y), unsigned(pass));

	box->release();
	ramp->release();
	scene->release();
	mat->release();
	return pass;
}

bool testKinematicPusher(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxMaterial* mat = physics.createMaterial(0.2f, 0.2f, 0.0f);
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), *mat);
	scene->addActor(*floor);

	PxRigidDynamic* pusher = PxCreateDynamic(physics, PxTransform(PxVec3(-1.5f, 0.5f, 0.0f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.0f);
	pusher->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
	scene->addActor(*pusher);

	PxRigidDynamic* target = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 0.5f, 0.0f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.0f);
	target->setSolverIterationCounts(4, 1);
	target->setSleepThreshold(0.0f);
	target->setLinearDamping(0.0f);
	target->setAngularDamping(0.0f);
	scene->addActor(*target);

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	PxReal minSep = 10.0f;
	for (PxU32 f = 0; f < 60; ++f)
	{
		const PxReal kx = -1.5f + 2.0f * dt * PxReal(f + 1);
		pusher->setKinematicTarget(PxTransform(PxVec3(kx, 0.5f, 0.0f)));
		ok &= stepScene(*scene, dt);
		minSep = PxMin(minSep, target->getGlobalPose().p.x - kx);
	}
	const PxReal tx = target->getGlobalPose().p.x;
	const bool pass = ok && errors.count == err0 && tx > 1.35f && minSep > 0.90f;
	std::printf("[GPU_FULL_TEST] case=kinematic_pusher targetX=%.4f minSep=%.4f pass=%u\n",
		double(tx), double(minSep), unsigned(pass));

	target->release();
	pusher->release();
	floor->release();
	scene->release();
	mat->release();
	return pass;
}

bool testDirectGpuApi(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda, true);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*floor);

	const PxU32 count = 64u;
	std::vector<PxRigidDynamic*> bodies(count);
	std::vector<PxRigidDynamicGPUIndex> gpuIndices(count);
	for (PxU32 i = 0; i < count; ++i)
	{
		const PxVec3 p(2.0f * (i % 8), 0.5f, 2.0f * (i / 8));
		bodies[i] = PxCreateDynamic(physics, PxTransform(p), PxSphereGeometry(0.4f), mat, 1.0f);
		bodies[i]->setSolverIterationCounts(4, 1);
		scene->addActor(*bodies[i]);
	}

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	for (PxU32 f = 0; f < 60; ++f)
		ok &= stepScene(*scene, dt);

	for (PxU32 i = 0; i < count; ++i)
		gpuIndices[i] = bodies[i]->getGPUIndex();

	std::vector<PxTransform> hostPoses(count);
	std::vector<PxVec3> hostVels(count);
	PxCudaContext* cu = cuda->getCudaContext();
	CUdeviceptr dPoses = 0, dVels = 0, dIndices = 0;
	{
		PxScopedCudaLock lock(*cuda);
		cu->memAlloc(&dPoses, count * sizeof(PxTransform));
		cu->memAlloc(&dVels, count * sizeof(PxVec3));
		cu->memAlloc(&dIndices, count * sizeof(PxRigidDynamicGPUIndex));
		cu->memcpyHtoD(dIndices, gpuIndices.data(), count * sizeof(PxRigidDynamicGPUIndex));
	}

	PxDirectGPUAPI& direct = scene->getDirectGPUAPI();
	ok &= direct.getRigidDynamicData(reinterpret_cast<void*>(dPoses),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIndices),
		PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, count);
	ok &= direct.getRigidDynamicData(reinterpret_cast<void*>(dVels),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIndices),
		PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY, count);

	{
		PxScopedCudaLock lock(*cuda);
		cu->memcpyDtoH(hostPoses.data(), dPoses, count * sizeof(PxTransform));
		cu->memcpyDtoH(hostVels.data(), dVels, count * sizeof(PxVec3));
		cu->memFree(dIndices);
		cu->memFree(dPoses);
		cu->memFree(dVels);
	}

	PxReal maxYErr = 0.0f;
	for (PxU32 i = 0; i < count; ++i)
	{
		ok &= hostPoses[i].isFinite() && hostVels[i].isFinite();
		maxYErr = PxMax(maxYErr, PxAbs(hostPoses[i].p.y - 0.4f));
	}
	const bool pass = ok && errors.count == err0 && maxYErr < 0.02f;
	std::printf("[GPU_FULL_TEST] case=direct_gpu_api maxYErr=%.5f pass=%u\n",
		double(maxYErr), unsigned(pass));

	for (auto* b : bodies)
		b->release();
	floor->release();
	scene->release();
	return pass;
}

bool testFailClosedJoint(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidDynamic* a = PxCreateDynamic(physics, PxTransform(PxVec3(0, 2, 0)), PxSphereGeometry(0.4f), mat, 1.0f);
	PxRigidDynamic* b = PxCreateDynamic(physics, PxTransform(PxVec3(0, 1, 0)), PxSphereGeometry(0.4f), mat, 1.0f);
	scene->addActor(*a);
	scene->addActor(*b);
	// 1) Verify PxArticulationReducedCoordinate insertion is accepted by default via embedded GPU Featherstone ADMM.
	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	PxArticulationLink* root = arti->createLink(NULL, PxTransform(PxVec3(5, 2, 0)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.5f, 0.5f, 0.5f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);
	PxArticulationLink* child = arti->createLink(root, PxTransform(PxVec3(5.5f, 2, 0)));
	PxRigidActorExt::createExclusiveShape(*child, PxBoxGeometry(0.2f, 0.2f, 0.2f), mat);
	PxRigidBodyExt::updateMassAndInertia(*child, 1.0f);
	PxArticulationJointReducedCoordinate* aj = child->getInboundJoint();
	aj->setJointType(PxArticulationJointType::eREVOLUTE);
	aj->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
	aj->setParentPose(PxTransform(PxIdentity));
	aj->setChildPose(PxTransform(PxVec3(-0.5f, 0, 0)));
	bool rcAccepted = false;
	{
		ScopedAssertCapture assertCap;
		const unsigned invRc0 = errors.invalidOpCount;
		const bool added = scene->addArticulation(*arti);
		rcAccepted = added && (assertCap.count == 0u) && (errors.invalidOpCount == invRc0) && (scene->getNbArticulations() == 1u);
		if (added)
			scene->removeArticulation(*arti);
	}
	arti->release();

	// 2) Inject a genuinely unsupported GPU AVBD step-time feature (PBD particle system) and verify zero-drift rollback.
	PxPBDParticleSystem* ps = physics.createPBDParticleSystem(*cuda);
	if (!ps)
	{
		b->release();
		a->release();
		scene->release();
		return false;
	}
	scene->addActor(*ps);
	const PxTransform poseA0 = a->getGlobalPose();
	const PxTransform poseB0 = b->getGlobalPose();

	const unsigned inv0 = errors.invalidOpCount;
	errors.suppressExpectedInvalidOp = true;
	const bool stepped = stepScene(*scene, 1.0f / 60.0f);
	errors.suppressExpectedInvalidOp = false;
	const bool reported = errors.invalidOpCount > inv0;
	const bool rolledBack = (a->getGlobalPose().p - poseA0.p).magnitude() < 1.0e-6f &&
		(b->getGlobalPose().p - poseB0.p).magnitude() < 1.0e-6f &&
		a->getLinearVelocity().magnitude() < 1.0e-6f && b->getLinearVelocity().magnitude() < 1.0e-6f;
	const bool pass = rcAccepted && stepped && reported && rolledBack;
	std::printf("[GPU_FULL_TEST] case=fail_closed_joint rcAccepted=%u stepped=%u reported=%u rolledBack=%u pass=%u\n",
		unsigned(rcAccepted), unsigned(stepped), unsigned(reported), unsigned(rolledBack), unsigned(pass));

	scene->removeActor(*ps);
	ps->release();
	b->release();
	a->release();
	scene->release();
	return pass;
}

bool testConnectedStrip396(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*floor);

	std::vector<PxRigidDynamic*> bodies;
	const PxU32 longStrip = 396u;
	for (PxU32 strip = 0; strip < 2u; ++strip)
	{
		const PxU32 len = strip ? longStrip : 12u;
		for (PxU32 i = 0; i < len; ++i)
		{
			auto* b = PxCreateDynamic(physics, PxTransform(PxVec3(0.8f * i, 0.4f, 4.0f * strip)), PxSphereGeometry(0.4f), mat, 1.0f);
			b->setSolverIterationCounts(4, 1);
			b->setSleepThreshold(0.0f);
			b->setLinearDamping(0.0f);
			b->setAngularDamping(0.0f);
			b->setLinearVelocity(PxVec3(0.0f, 0.0f, 0.7f));
			scene->addActor(*b);
			bodies.push_back(b);
		}
	}

	bool ok = true;
	PxReal heightError = 0.0f, slip = 0.0f, travel = 0.0f, neighborSpeed = 0.0f;
	for (PxU32 f = 0; f < 40; ++f)
	{
		if (f == 12 || f == 24)
		{
			auto* mid = bodies[12 + longStrip / 2];
			PxTransform p = mid->getGlobalPose();
			p.p.x = (f == 12) ? -4.0f : (0.8f * (longStrip / 2));
			mid->setGlobalPose(p);
		}
		if (f == 30)
		{
			auto* first = bodies[12];
			first->setLinearVelocity(first->getLinearVelocity() + PxVec3(1.0f, 0.0f, 0.0f));
		}
		ok &= stepScene(*scene, 1.0f / 60.0f);
		for (PxU32 i = 0; i < bodies.size(); ++i)
		{
			const auto pose = bodies[i]->getGlobalPose();
			const auto v = bodies[i]->getLinearVelocity();
			const auto w = bodies[i]->getAngularVelocity();
			ok &= pose.isFinite() && v.isFinite() && w.isFinite();
			heightError = PxMax(heightError, PxAbs(pose.p.y - 0.4f));
			if (f >= 30 && i == 13)
				neighborSpeed = PxMax(neighborSpeed, v.x);
			if (f > 30)
				slip = PxMax(slip, PxAbs(v.z - 0.4f * w.x));
			if (f == 39)
				travel += (pose.p.z - (i >= 12 ? 4.0f : 0.0f)) / bodies.size();
		}
	}

	const bool pass = ok && errors.count == err0 &&
		heightError < 0.02f && slip < 0.03f && travel > 0.25f && travel < 0.45f &&
		neighborSpeed > 0.01f && neighborSpeed < 1.0f;
	std::printf("[GPU_FULL_TEST] case=connected_strip_396 heightError=%g lateSlip=%g travel=%g neighborSpeed=%g pass=%u\n",
		double(heightError), double(slip), double(travel), double(neighborSpeed), unsigned(pass));

	for (auto* b : bodies)
		b->release();
	floor->release();
	scene->release();
	return pass;
}

bool testDensePile512(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxSceneDesc desc = makeAvbdGpuDesc(physics, disp, cuda);
	PxScene* scene = physics.createScene(desc);
	if (!scene)
		return false;

	std::vector<PxRigidStatic*> statics;
	statics.push_back(PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat));
	const PxReal wallDist = 3.35f;
	const PxBoxGeometry xWallGeom(0.15f, 4.0f, wallDist + 0.15f);
	const PxBoxGeometry zWallGeom(wallDist + 0.15f, 4.0f, 0.15f);
	statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(wallDist, 4.0f, 0.0f)), xWallGeom, mat));
	statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(-wallDist, 4.0f, 0.0f)), xWallGeom, mat));
	statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(0.0f, 4.0f, wallDist)), zWallGeom, mat));
	statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(0.0f, 4.0f, -wallDist)), zWallGeom, mat));
	for (auto* s : statics)
		scene->addActor(*s);

	std::vector<PxRigidDynamic*> bodies;
	bodies.reserve(512u);
	for (PxU32 iy = 0; iy < 8u; ++iy)
	{
		const PxReal stag = (iy & 1u) ? 0.15f : -0.15f;
		for (PxU32 iz = 0; iz < 8u; ++iz)
		{
			for (PxU32 ix = 0; ix < 8u; ++ix)
			{
				const PxVec3 p(-2.66f + 0.76f * ix + stag, 0.42f + 0.78f * iy, -2.66f + 0.76f * iz + stag);
				auto* b = PxCreateDynamic(physics, PxTransform(p), PxSphereGeometry(0.37f), mat, 1.0f);
				b->setSolverIterationCounts(4, 1);
				b->setSleepThreshold(0.0f);
				scene->addActor(*b);
				bodies.push_back(b);
			}
		}
	}

	bool ok = true;
	PxReal minY = 10.0f, maxSpeed = 0.0f, sumSpeed = 0.0f;
	for (PxU32 f = 0; f < 120; ++f)
	{
		ok &= stepScene(*scene, 1.0f / 60.0f);
		for (auto* b : bodies)
		{
			const PxTransform p = b->getGlobalPose();
			const PxVec3 v = b->getLinearVelocity();
			ok &= p.isFinite() && v.isFinite();
			minY = PxMin(minY, p.p.y);
			if (f == 119)
			{
				const PxReal s = v.magnitude();
				sumSpeed += s;
				maxSpeed = PxMax(maxSpeed, s);
			}
		}
	}

	const PxReal meanSpeed = sumSpeed / PxReal(bodies.size());
	const bool pass = ok && errors.count == err0 && minY > 0.34f && meanSpeed < 0.05f && maxSpeed < 1.0f;
	std::printf("[GPU_FULL_TEST] case=dense_pile_512 minY=%.5f finalMeanSpeed=%.5f finalMaxSpeed=%.5f pass=%u\n",
		double(minY), double(meanSpeed), double(maxSpeed), unsigned(pass));

	for (auto* b : bodies)
		b->release();
	for (auto* s : statics)
		s->release();
	scene->release();
	return pass;
}

enum BenchMode
{
	eBENCH_CPU_AVBD = 0,
	eBENCH_HYBRID_AVBD = 1,
	eBENCH_FULL_GPU_AVBD = 2,
	eBENCH_FULL_GPU_AVBD_DIRECT = 3,
	eBENCH_GPU_TGS = 4,
	eBENCH_GPU_TGS_DIRECT = 5
};

const char* benchModeName(BenchMode m)
{
	switch (m)
	{
	case eBENCH_CPU_AVBD: return "cpu_avbd";
	case eBENCH_HYBRID_AVBD: return "hybrid_avbd";
	case eBENCH_FULL_GPU_AVBD: return "full_gpu_avbd";
	case eBENCH_FULL_GPU_AVBD_DIRECT: return "full_gpu_avbd_direct";
	case eBENCH_GPU_TGS: return "gpu_tgs";
	case eBENCH_GPU_TGS_DIRECT: return "gpu_tgs_direct";
	default: return "unknown";
	}
}

struct BenchScene
{
	PxScene* scene = NULL;
	std::vector<PxRigidStatic*> statics;
	std::vector<PxRigidDynamic*> bodies;
	std::vector<double> ms;
};

BenchScene createBenchStacks(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, BenchMode mode, PxU32 columns)
{
	BenchScene out;
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = (mode == eBENCH_GPU_TGS || mode == eBENCH_GPU_TGS_DIRECT) ? PxSolverType::eTGS : PxSolverType::eAVBD;
	if (mode != eBENCH_CPU_AVBD)
		desc.cudaContextManager = cuda;
	if (mode == eBENCH_FULL_GPU_AVBD || mode == eBENCH_FULL_GPU_AVBD_DIRECT ||
		mode == eBENCH_GPU_TGS || mode == eBENCH_GPU_TGS_DIRECT)
	{
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
		if (mode == eBENCH_FULL_GPU_AVBD_DIRECT || mode == eBENCH_GPU_TGS_DIRECT)
			desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	}
	desc.gpuDynamicsConfig.maxRigidContactCount = 1024 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 256 * 1024;

	out.scene = physics.createScene(desc);
	auto* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	out.scene->addActor(*floor);
	out.statics.push_back(floor);
	out.bodies.reserve(columns * 2u);
	for (PxU32 cell = 0; cell < columns; ++cell)
	{
		for (PxU32 layer = 0; layer < 2u; ++layer)
		{
			const PxVec3 p(2.0f * (cell % 64u), 0.4f + 0.8f * layer, 2.0f * (cell / 64u));
			PxRigidDynamic* b = PxCreateDynamic(physics, PxTransform(p), PxSphereGeometry(0.4f), mat, 1.0f);
			b->setSolverIterationCounts(4, 1);
			b->setSleepThreshold(0.0f);
			out.scene->addActor(*b);
			out.bodies.push_back(b);
		}
	}
	return out;
}

BenchScene createBenchStrip(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, BenchMode mode)
{
	BenchScene out;
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = (mode == eBENCH_GPU_TGS || mode == eBENCH_GPU_TGS_DIRECT) ? PxSolverType::eTGS : PxSolverType::eAVBD;
	if (mode != eBENCH_CPU_AVBD)
		desc.cudaContextManager = cuda;
	if (mode == eBENCH_FULL_GPU_AVBD || mode == eBENCH_FULL_GPU_AVBD_DIRECT ||
		mode == eBENCH_GPU_TGS || mode == eBENCH_GPU_TGS_DIRECT)
	{
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
		if (mode == eBENCH_FULL_GPU_AVBD_DIRECT || mode == eBENCH_GPU_TGS_DIRECT)
			desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	}
	desc.gpuDynamicsConfig.maxRigidContactCount = 512 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 128 * 1024;

	out.scene = physics.createScene(desc);
	auto* floor = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	out.scene->addActor(*floor);
	out.statics.push_back(floor);
	const PxU32 longStrip = 396u;
	out.bodies.reserve(longStrip + 12u);
	for (PxU32 strip = 0; strip < 2u; ++strip)
	{
		const PxU32 len = strip ? longStrip : 12u;
		for (PxU32 i = 0; i < len; ++i)
		{
			auto* b = PxCreateDynamic(physics, PxTransform(PxVec3(0.8f * i, 0.4f, 4.0f * strip)), PxSphereGeometry(0.4f), mat, 1.0f);
			b->setSolverIterationCounts(4, 1);
			b->setSleepThreshold(0.0f);
			b->setLinearDamping(0.0f);
			b->setAngularDamping(0.0f);
			b->setLinearVelocity(PxVec3(0.0f, 0.0f, 0.7f));
			out.scene->addActor(*b);
			out.bodies.push_back(b);
		}
	}
	return out;
}

BenchScene createBenchPile(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, BenchMode mode)
{
	BenchScene out;
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = (mode == eBENCH_GPU_TGS || mode == eBENCH_GPU_TGS_DIRECT) ? PxSolverType::eTGS : PxSolverType::eAVBD;
	if (mode != eBENCH_CPU_AVBD)
		desc.cudaContextManager = cuda;
	if (mode == eBENCH_FULL_GPU_AVBD || mode == eBENCH_FULL_GPU_AVBD_DIRECT ||
		mode == eBENCH_GPU_TGS || mode == eBENCH_GPU_TGS_DIRECT)
	{
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
		if (mode == eBENCH_FULL_GPU_AVBD_DIRECT || mode == eBENCH_GPU_TGS_DIRECT)
			desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	}
	desc.gpuDynamicsConfig.maxRigidContactCount = 1024 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 256 * 1024;

	out.scene = physics.createScene(desc);
	out.statics.push_back(PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat));
	const PxReal wallDist = 6.55f;
	const PxBoxGeometry xWallGeom(0.15f, 4.0f, wallDist + 0.15f);
	const PxBoxGeometry zWallGeom(wallDist + 0.15f, 4.0f, 0.15f);
	out.statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(wallDist, 4.0f, 0.0f)), xWallGeom, mat));
	out.statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(-wallDist, 4.0f, 0.0f)), xWallGeom, mat));
	out.statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(0.0f, 4.0f, wallDist)), zWallGeom, mat));
	out.statics.push_back(PxCreateStatic(physics, PxTransform(PxVec3(0.0f, 4.0f, -wallDist)), zWallGeom, mat));
	for (auto* s : out.statics)
		out.scene->addActor(*s);

	// 16 x 16 x 8 = 2,048 dynamic spheres in a dense 3D multi-color pile.
	out.bodies.reserve(2048u);
	for (PxU32 iy = 0; iy < 8u; ++iy)
	{
		const PxReal stag = (iy & 1u) ? 0.15f : -0.15f;
		for (PxU32 iz = 0; iz < 16u; ++iz)
		{
			for (PxU32 ix = 0; ix < 16u; ++ix)
			{
				const PxVec3 p(-5.70f + 0.76f * ix + stag, 0.42f + 0.78f * iy, -5.70f + 0.76f * iz + stag);
				auto* b = PxCreateDynamic(physics, PxTransform(p), PxSphereGeometry(0.37f), mat, 1.0f);
				b->setSolverIterationCounts(4, 1);
				b->setSleepThreshold(0.0f);
				out.scene->addActor(*b);
				out.bodies.push_back(b);
			}
		}
	}
	return out;
}

enum BenchKind
{
	eWORKLOAD_STACKS_4096 = 0,
	eWORKLOAD_STACKS_8192 = 1,
	eWORKLOAD_STACKS_16384 = 2,
	eWORKLOAD_PILE_2048 = 3,
	eWORKLOAD_STRIP_396 = 4
};

void reportBench(const char* workload, BenchMode mode, std::vector<double>& ms)
{
	std::sort(ms.begin(), ms.end());
	const size_t n = ms.size();
	const double p50 = ms[n / 2];
	const double p95 = ms[(n * 95 + 99) / 100 - 1];
	double sum = 0.0;
	for (double v : ms)
		sum += v;
	std::printf("[GPU_FULL_BENCH] workload=%s mode=%s frames=%zu p50Ms=%.4f p95Ms=%.4f meanMs=%.4f\n",
		workload, benchModeName(mode), n, p50, p95, sum / double(n));
}

bool runBenchWorkload(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, const char* name, BenchKind kind, ProbeProfiler* profiler)
{
	std::vector<BenchMode> modes;
	if (kind == eWORKLOAD_STACKS_16384 || kind == eWORKLOAD_PILE_2048)
	{
		modes = {
			eBENCH_HYBRID_AVBD,
			eBENCH_FULL_GPU_AVBD, eBENCH_FULL_GPU_AVBD_DIRECT,
			eBENCH_GPU_TGS, eBENCH_GPU_TGS_DIRECT
		};
	}
	else
	{
		modes = {
			eBENCH_CPU_AVBD, eBENCH_HYBRID_AVBD,
			eBENCH_FULL_GPU_AVBD, eBENCH_FULL_GPU_AVBD_DIRECT,
			eBENCH_GPU_TGS, eBENCH_GPU_TGS_DIRECT
		};
	}

	const PxU32 nbModes = PxU32(modes.size());
	std::vector<BenchScene> scenes(nbModes);
	for (PxU32 m = 0; m < nbModes; ++m)
	{
		if (kind == eWORKLOAD_STACKS_4096)
			scenes[m] = createBenchStacks(physics, mat, disp, cuda, modes[m], 2048u);
		else if (kind == eWORKLOAD_STACKS_8192)
			scenes[m] = createBenchStacks(physics, mat, disp, cuda, modes[m], 4096u);
		else if (kind == eWORKLOAD_STACKS_16384)
			scenes[m] = createBenchStacks(physics, mat, disp, cuda, modes[m], 8192u);
		else if (kind == eWORKLOAD_PILE_2048)
			scenes[m] = createBenchPile(physics, mat, disp, cuda, modes[m]);
		else
			scenes[m] = createBenchStrip(physics, mat, disp, cuda, modes[m]);
	}

	const PxReal dt = 1.0f / 60.0f;
	const PxU32 totalFrames = 45u;
	bool ok = true;
	for (PxU32 f = 0; f < totalFrames; ++f)
	{
		for (PxU32 k = 0; k < nbModes; ++k)
		{
			const PxU32 m = (f + k) % nbModes;
			double dtMs = 0.0;
			ok &= stepScene(*scenes[m].scene, dt, &dtMs);
			if (f >= 5u)
				scenes[m].ms.push_back(dtMs);
		}
	}

	for (PxU32 m = 0; m < nbModes; ++m)
	{
		reportBench(name, modes[m], scenes[m].ms);
		if (profiler)
		{
			profiler->recording = true;
			for (PxU32 f = 0; f < 10u; ++f)
				ok &= stepScene(*scenes[m].scene, dt);
			profiler->recording = false;
			profiler->dumpAndReset(name, benchModeName(modes[m]));
		}
		for (auto* b : scenes[m].bodies)
			b->release();
		for (auto* s : scenes[m].statics)
			s->release();
		scenes[m].scene->release();
	}
	return ok;
}
} // namespace

int main(int argc, char** argv)
{
	bool skipBench = false;
	bool enableProfile = false;
	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--no-bench") == 0)
			skipBench = true;
		else if (std::strcmp(argv[i], "--profile") == 0)
			enableProfile = true;
	}
	Errors errors;
	PxDefaultAllocator alloc;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	if (!foundation)
		return 2;

	ProbeProfiler profiler;
	if (enableProfile)
		PxSetProfilerCallback(&profiler);

	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, cudaDesc);
	if (!cuda || !cuda->contextIsValid())
	{
		std::printf("No valid CUDA context\n");
		foundation->release();
		return 2;
	}

	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);
	PxMaterial* mat = physics->createMaterial(0.3f, 0.3f, 0.5f);

	bool pass = true;
	pass &= testRebound(*physics, *mat, disp, cuda, errors);
	pass &= testRestSleepWakeRebound(*physics, disp, cuda, errors);
	pass &= testCoulombSlide(*physics, disp, cuda, errors);
	pass &= testDynamicPairImpact(*physics, *mat, disp, cuda, errors);
	pass &= testEccentricSpin(*physics, *mat, disp, cuda, errors);
	pass &= testLockedAxes(*physics, disp, cuda, errors);
	pass &= testKinematicPusher(*physics, disp, cuda, errors);
	pass &= testDirectGpuApi(*physics, *mat, disp, cuda, errors);
	pass &= testFailClosedJoint(*physics, *mat, disp, cuda, errors);
	pass &= testConnectedStrip396(*physics, *mat, disp, cuda, errors);
	pass &= testDensePile512(*physics, *mat, disp, cuda, errors);

	if (pass && !skipBench)
	{
		ProbeProfiler* p = enableProfile ? &profiler : NULL;
		pass &= runBenchWorkload(*physics, *mat, disp, cuda, "stacks_4096", eWORKLOAD_STACKS_4096, p);
		pass &= runBenchWorkload(*physics, *mat, disp, cuda, "stacks_8192", eWORKLOAD_STACKS_8192, p);
		pass &= runBenchWorkload(*physics, *mat, disp, cuda, "stacks_16384", eWORKLOAD_STACKS_16384, p);
		pass &= runBenchWorkload(*physics, *mat, disp, cuda, "pile_2048", eWORKLOAD_PILE_2048, p);
		pass &= runBenchWorkload(*physics, *mat, disp, cuda, "strip_396", eWORKLOAD_STRIP_396, p);
	}

	if (enableProfile)
		PxSetProfilerCallback(NULL);

	std::printf("[GPU_FULL_SUMMARY] pass=%u totalErrors=%u\n", unsigned(pass), errors.count.load());

	mat->release();
	disp->release();
	physics->release();
	cuda->release();
	foundation->release();
	return pass ? 0 : 1;
}
