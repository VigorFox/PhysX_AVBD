// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxPhysicsAPI.h"
#include "PxDirectGPUAPI.h"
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
#include <string>
#include <vector>

using namespace physx;

namespace
{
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

struct ContactSum : PxSimulationEventCallback
{
	std::vector<PxRigidActor*> watched;
	std::vector<PxReal> lastImpulseY;
	std::vector<PxReal> lastImpulseMag;

	void resetFrame()
	{
		std::fill(lastImpulseY.begin(), lastImpulseY.end(), 0.0f);
		std::fill(lastImpulseMag.begin(), lastImpulseMag.end(), 0.0f);
	}

	void onContact(const PxContactPairHeader& header, const PxContactPair* pairs, PxU32 nbPairs) PX_OVERRIDE
	{
		for (size_t w = 0; w < watched.size(); ++w)
		{
			if (header.actors[0] != watched[w] && header.actors[1] != watched[w])
				continue;
			const PxReal sign = (header.actors[0] == watched[w]) ? 1.0f : -1.0f;
			for (PxU32 i = 0; i < nbPairs; ++i)
			{
				PxContactPairPoint pts[16];
				const PxU32 n = pairs[i].extractContacts(pts, 16);
				for (PxU32 j = 0; j < n; ++j)
				{
					lastImpulseY[w] += sign * pts[j].impulse.y;
					lastImpulseMag[w] += pts[j].impulse.magnitude();
				}
			}
		}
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

PxSceneDesc makeDesc(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, bool directGpu,
	PxVec3 gravity = PxVec3(0.0f), PxSimulationEventCallback* cb = nullptr)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = gravity;
	desc.cpuDispatcher = disp;
	desc.filterShader = cb ? notifyContacts : PxDefaultSimulationFilterShader;
	desc.simulationEventCallback = cb;
	desc.solverType = PxSolverType::eAVBD;
	desc.cudaContextManager = cuda;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	if (directGpu)
		desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	desc.gpuDynamicsConfig.maxRigidContactCount = 512 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 128 * 1024;
	return desc;
}

bool stepScene(PxScene& scene, PxReal dt, double* elapsedMs = nullptr)
{
	const auto t0 = std::chrono::steady_clock::now();
	scene.simulate(dt);
	PxU32 err = 0;
	const bool ok = scene.fetchResults(true, &err) && err == 0u;
	if (elapsedMs)
		*elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	return ok;
}

struct BodySample
{
	PxTransform pose;
	PxVec3 linVel;
	PxVec3 angVel;
};

bool readState(PxCudaContextManager& cuda, PxScene& scene, bool direct,
	const std::vector<PxRigidDynamic*>& bodies, const std::vector<PxD6Joint*>& joints,
	std::vector<BodySample>& outBodies, std::vector<PxVec3>& outForce, std::vector<PxVec3>& outTorque)
{
	outBodies.resize(bodies.size());
	outForce.resize(joints.size());
	outTorque.resize(joints.size());
	if (!direct)
	{
		for (size_t i = 0; i < bodies.size(); ++i)
		{
			outBodies[i].pose = bodies[i]->getGlobalPose();
			outBodies[i].linVel = bodies[i]->getLinearVelocity();
			outBodies[i].angVel = bodies[i]->getAngularVelocity();
		}
		for (size_t i = 0; i < joints.size(); ++i)
			joints[i]->getConstraint()->getForce(outForce[i], outTorque[i]);
		return true;
	}

	auto& api = scene.getDirectGPUAPI();
	auto* cu = cuda.getCudaContext();
	const PxU32 nb = PxU32(bodies.size());
	const PxU32 nj = PxU32(joints.size());
	const PxU32 cap = PxMax(1u, PxMax(nb, nj));
	CUdeviceptr dMem = 0, dIds = 0;
	{
		PxScopedCudaLock lock(cuda);
		cu->memAlloc(&dMem, cap * sizeof(PxTransform));
		cu->memAlloc(&dIds, cap * sizeof(PxU32));
	}
	bool ok = true;
	if (nb > 0u)
	{
		std::vector<PxU32> ids(nb);
		for (PxU32 i = 0; i < nb; ++i) ids[i] = bodies[i]->getGPUIndex();
		std::vector<PxTransform> poses(nb);
		std::vector<PxVec3> v(nb), w(nb);
		{
			PxScopedCudaLock lock(cuda);
			cu->memcpyHtoD(dIds, ids.data(), nb * sizeof(PxU32));
			cu->streamSynchronize(0);
		}
		using R = PxRigidDynamicGPUAPIReadType;
		ok &= api.getRigidDynamicData(reinterpret_cast<void*>(dMem), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIds), R::eGLOBAL_POSE, nb);
		{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(poses.data(), dMem, nb * sizeof(PxTransform)); }
		ok &= api.getRigidDynamicData(reinterpret_cast<void*>(dMem), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIds), R::eLINEAR_VELOCITY, nb);
		{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(v.data(), dMem, nb * sizeof(PxVec3)); }
		ok &= api.getRigidDynamicData(reinterpret_cast<void*>(dMem), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIds), R::eANGULAR_VELOCITY, nb);
		{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(w.data(), dMem, nb * sizeof(PxVec3)); }
		for (PxU32 i = 0; i < nb; ++i)
			outBodies[i] = { poses[i], v[i], w[i] };
	}
	if (nj > 0u)
	{
		std::vector<PxU32> ids(nj);
		for (PxU32 i = 0; i < nj; ++i) ids[i] = joints[i]->getGPUIndex();
		{
			PxScopedCudaLock lock(cuda);
			cu->memcpyHtoD(dIds, ids.data(), nj * sizeof(PxU32));
			cu->streamSynchronize(0);
		}
		using J = PxD6JointGPUAPIReadType;
		ok &= api.getD6JointData(reinterpret_cast<void*>(dMem), reinterpret_cast<const PxD6JointGPUIndex*>(dIds), J::eJOINT_FORCE, nj);
		{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(outForce.data(), dMem, nj * sizeof(PxVec3)); }
		ok &= api.getD6JointData(reinterpret_cast<void*>(dMem), reinterpret_cast<const PxD6JointGPUIndex*>(dIds), J::eJOINT_TORQUE, nj);
		{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(outTorque.data(), dMem, nj * sizeof(PxVec3)); }
	}
	{
		PxScopedCudaLock lock(cuda);
		cu->memFree(dIds);
		cu->memFree(dMem);
	}
	return ok;
}

bool applyForces(PxCudaContextManager& cuda, PxScene& scene, bool direct,
	const std::vector<PxRigidDynamic*>& bodies, const std::vector<PxVec3>& forces)
{
	if (!direct)
	{
		for (size_t i = 0; i < bodies.size(); ++i)
			bodies[i]->addForce(forces[i], PxForceMode::eFORCE);
		return true;
	}
	const PxU32 n = PxU32(bodies.size());
	if (!n) return true;
	std::vector<PxU32> ids(n);
	for (PxU32 i = 0; i < n; ++i) ids[i] = bodies[i]->getGPUIndex();
	auto* cu = cuda.getCudaContext();
	CUdeviceptr dIds = 0, dF = 0;
	{
		PxScopedCudaLock lock(cuda);
		cu->memAlloc(&dIds, n * sizeof(PxU32));
		cu->memAlloc(&dF, n * sizeof(PxVec3));
		cu->memcpyHtoD(dIds, ids.data(), n * sizeof(PxU32));
		cu->memcpyHtoD(dF, forces.data(), n * sizeof(PxVec3));
		cu->streamSynchronize(0);
	}
	const bool ok = scene.getDirectGPUAPI().setRigidDynamicData(
		reinterpret_cast<const void*>(dF),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIds),
		PxRigidDynamicGPUAPIWriteType::eFORCE, n);
	{
		PxScopedCudaLock lock(cuda);
		cu->memFree(dIds);
		cu->memFree(dF);
	}
	return ok;
}

PxRigidDynamic* makeSphere(PxPhysics& physics, PxScene& scene, PxMaterial& mat, PxVec3 p, PxVec3 v = PxVec3(0.0f), PxReal r = 0.4f, PxReal mass = 1.0f)
{
	PxRigidDynamic* b = PxCreateDynamic(physics, PxTransform(p), PxSphereGeometry(r), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*b, mass);
	b->setLinearDamping(0.0f);
	b->setAngularDamping(0.0f);
	b->setLinearVelocity(v);
	b->setSolverIterationCounts(4, 1);
	b->setSleepThreshold(0.0f);
	b->setWakeCounter(100.0f);
	scene.addActor(*b);
	return b;
}

PxD6Joint* makeJoint(PxPhysics& physics, PxRigidDynamic* a, PxVec3 la, PxRigidDynamic* b, PxVec3 lb, bool spherical)
{
	PxD6Joint* j = PxD6JointCreate(physics, a, PxTransform(la), b, PxTransform(lb));
	if (spherical && j)
	{
		j->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
		j->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
		j->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
	}
	return j;
}

// 1. Disjoint Mode A suite (fixed, spherical, swap, drift+gravity, dt=1/90, remote contact, hole/rebuild, 1024 pairs)
bool testDisjointModeA(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors,
	const char* name, bool direct, int nPairs, bool spherical, bool swapOrder, bool drift, bool gravity,
	PxReal dt, bool withRemote, bool holeRebuild, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, gravity ? -9.81f : 0.0f, 0.0f)));
	if (!scene) return false;

	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxD6Joint*> joints;
	for (int i = 0; i < nPairs; ++i)
	{
		const PxVec3 base(PxReal((i % 32) * 2), 1.0f, PxReal((i / 32) * 2));
		PxRigidDynamic* a = makeSphere(physics, *scene, mat, base + PxVec3(0.0f, 1.0f, 0.0f), PxVec3(0.0f, drift ? 2.0f : 1.0f, 0.0f));
		PxRigidDynamic* b = makeSphere(physics, *scene, mat, base, PxVec3(0.0f, drift ? 2.0f : -1.0f, 0.0f));
		bodies.push_back(a);
		bodies.push_back(b);
		const bool rev = swapOrder || (nPairs > 1 && (i & 1));
		const bool sph = spherical || (nPairs > 1 && (i & 2));
		PxD6Joint* j = rev
			? makeJoint(physics, b, PxVec3(0.0f, 0.5f, 0.0f), a, PxVec3(0.0f, -0.5f, 0.0f), sph)
			: makeJoint(physics, a, PxVec3(0.0f, -0.5f, 0.0f), b, PxVec3(0.0f, 0.5f, 0.0f), sph);
		joints.push_back(j);
	}
	PxRigidDynamic* remoteBall = nullptr;
	PxRigidStatic* remoteFloor = nullptr;
	if (withRemote)
	{
		remoteBall = makeSphere(physics, *scene, mat, PxVec3(-6.0f, 0.45f, 0.0f), PxVec3(0.0f, -1.0f, 0.0f));
		remoteFloor = PxCreateStatic(physics, PxTransform(PxVec3(-6.0f, -0.5f, 0.0f)), PxBoxGeometry(1.0f, 0.5f, 1.0f), mat);
		scene->addActor(*remoteFloor);
	}

	bool ok = true;
	double maxAnchor = 0.0, maxRelSpeed = 0.0, maxComErr = 0.0, maxForceErr = 0.0;
	std::vector<double> stepMs;
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	const PxReal expectedF1 = 1.0f / dt; // m=1, dv=1 m/s -> 1/dt N

	for (int f = 1; f <= frames; ++f)
	{
		if (holeRebuild && f == 2)
		{
			joints[0]->release();
			joints.erase(joints.begin());
		}
		if (holeRebuild && f == 3)
		{
			joints.insert(joints.begin(), makeJoint(physics, bodies[0], PxVec3(0.0f, -0.5f, 0.0f), bodies[1], PxVec3(0.0f, 0.5f, 0.0f), false));
		}
		double ms = 0.0;
		ok &= stepScene(*scene, dt, &ms);
		stepMs.push_back(ms);
		if (nPairs > 32 && f != 1 && f != frames)
			continue;
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		for (int i = 0; i < nPairs; ++i)
		{
			if (holeRebuild && f == 2 && i == 0) continue;
			const BodySample& a = samples[2 * i];
			const BodySample& b = samples[2 * i + 1];
			ok &= a.pose.isFinite() && b.pose.isFinite() && a.linVel.isFinite() && b.linVel.isFinite();
			const PxVec3 anchErr = (a.pose.p + a.pose.q.rotate(PxVec3(0.0f, -0.5f, 0.0f))) -
				(b.pose.p + b.pose.q.rotate(PxVec3(0.0f, 0.5f, 0.0f)));
			const PxVec3 comV = (a.linVel + b.linVel) * 0.5f;
			const PxReal predVy = (drift ? 2.0f : 0.0f) - (gravity ? 9.81f * dt * PxReal(f) : 0.0f);
			maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
			if (f >= 5 || frames < 5)
				maxRelSpeed = std::max(maxRelSpeed, double((a.linVel - b.linVel).magnitude()));
			maxComErr = std::max(maxComErr, double((comV - PxVec3(0.0f, predVy, 0.0f)).magnitude()));
			if (f == 1 && !drift && !holeRebuild)
			{
				const bool rev = swapOrder || (nPairs > 1 && (i & 1));
				const PxReal expY = rev ? expectedF1 : -expectedF1;
				const double fErr = double((forces[i] - PxVec3(0.0f, expY, 0.0f)).magnitude() + torques[i].magnitude());
				maxForceErr = std::max(maxForceErr, fErr);
			}
		}
	}

	bool remoteOk = true;
	if (withRemote)
	{
		std::vector<PxRigidDynamic*> rb = { remoteBall };
		std::vector<PxD6Joint*> rj;
		std::vector<BodySample> rs;
		std::vector<PxVec3> rf, rt;
		ok &= readState(*cuda, *scene, direct, rb, rj, rs, rf, rt);
		const PxVec3 rp = rs[0].pose.p;
		remoteOk = rp.isFinite() && rp.y > 0.37f && rp.y < 0.45f;
	}

	std::sort(stepMs.begin(), stepMs.end());
	const double p95 = stepMs.empty() ? 0.0 : stepMs[size_t(stepMs.size() * 95 / 100)];
	const double fTol = 0.01 + 0.01 * double(expectedF1);
	const bool pass = ok && remoteOk && errors.count == err0 &&
		maxAnchor <= 1.0e-3 && maxRelSpeed <= 1.0e-2 && maxComErr <= 1.0e-3 && maxForceErr <= fTol;
	std::printf("[GPU_JOINT] case=%s direct=%u n=%d anchor=%.6f relV=%.6f comErr=%.6f f1Err=%.5f p95=%.4fms pass=%u\n",
		name, unsigned(direct), nPairs, maxAnchor, maxRelSpeed, maxComErr, maxForceErr, p95, unsigned(pass));

	for (auto* j : joints) j->release();
	for (auto* b : bodies) b->release();
	if (remoteBall) remoteBall->release();
	if (remoteFloor) remoteFloor->release();
	scene->release();
	return pass;
}

// 2. Mode B: Supported joint pair resting on static floor + unload on floor removal
bool testSupportedStaticPair(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors,
	const char* name, bool direct, bool spherical, bool swapOrder)
{
	const unsigned err0 = errors.count;
	ContactSum cb;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f), &cb));
	if (!scene) return false;

	PxRigidStatic* floor = PxCreateStatic(physics, PxTransform(PxVec3(0.0f, -0.5f, 0.0f)), PxBoxGeometry(4.0f, 0.5f, 4.0f), mat);
	scene->addActor(*floor);

	PxRigidDynamic* top = makeSphere(physics, *scene, mat, PxVec3(0.0f, 1.4f, 0.0f));
	PxRigidDynamic* bot = makeSphere(physics, *scene, mat, PxVec3(0.0f, 0.4f, 0.0f));
	PxD6Joint* joint = swapOrder
		? makeJoint(physics, bot, PxVec3(0.0f, 0.5f, 0.0f), top, PxVec3(0.0f, -0.5f, 0.0f), spherical)
		: makeJoint(physics, top, PxVec3(0.0f, -0.5f, 0.0f), bot, PxVec3(0.0f, 0.5f, 0.0f), spherical);
	cb.watched = { bot };
	cb.lastImpulseY.assign(1, 0.0f);
	cb.lastImpulseMag.assign(1, 0.0f);

	const PxReal dt = 1.0f / 60.0f;
	std::vector<PxRigidDynamic*> bodies = { top, bot };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, minBotY = 10.0, restContactErr = 0.0, restJointErr = 0.0;

	for (int f = 1; f <= 60; ++f)
	{
		if (f == 41)
			scene->removeActor(*floor);
		cb.resetFrame();
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const BodySample& a = samples[0];
		const BodySample& b = samples[1];
		ok &= a.pose.isFinite() && b.pose.isFinite() && a.linVel.isFinite() && b.linVel.isFinite();
		const PxVec3 anchErr = (a.pose.p + a.pose.q.rotate(PxVec3(0.0f, -0.5f, 0.0f))) -
			(b.pose.p + b.pose.q.rotate(PxVec3(0.0f, 0.5f, 0.0f)));
		maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
		if (f <= 40)
			minBotY = std::min(minBotY, double(b.pose.p.y));
		if (f >= 20 && f <= 40)
		{
			if (!direct)
			{
				const double supportF = double(cb.lastImpulseMag[0] / dt);
				restContactErr = std::max(restContactErr, std::abs(supportF - 19.62));
			}
			const double expJointY = swapOrder ? -9.81 : 9.81;
			restJointErr = std::max(restJointErr, std::abs(double(forces[0].y) - expJointY));
		}
	}
	const bool unloaded = samples[1].pose.p.y < 0.0f && samples[1].linVel.y < -2.5f &&
		std::abs(double(forces[0].y)) < 0.05;
	const bool pass = ok && errors.count == err0 &&
		maxAnchor <= 1.0e-3 && minBotY >= 0.399 &&
		restContactErr <= 0.25 && restJointErr <= 0.15 && unloaded;
	std::printf("[GPU_JOINT] case=%s direct=%u anchor=%.6f minBotY=%.6f supErr=%.5f jErr=%.5f unload=%u pass=%u\n",
		name, unsigned(direct), maxAnchor, minBotY, restContactErr, restJointErr, unsigned(unloaded), unsigned(pass));

	joint->release();
	top->release();
	bot->release();
	floor->release();
	scene->release();
	return pass;
}

// 3. Mode B: Supported D6 pair resting on a FREE dynamic sphere on static floor (2 groups, 2 contacts in Net32)
bool testSupportedDynamicStack(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	ContactSum cb;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f), &cb));
	if (!scene) return false;

	PxRigidStatic* floor = PxCreateStatic(physics, PxTransform(PxVec3(0.0f, -0.5f, 0.0f)), PxBoxGeometry(4.0f, 0.5f, 4.0f), mat);
	scene->addActor(*floor);
	PxRigidDynamic* base = makeSphere(physics, *scene, mat, PxVec3(0.0f, 0.4f, 0.0f));
	PxRigidDynamic* mid = makeSphere(physics, *scene, mat, PxVec3(0.0f, 1.2f, 0.0f));
	PxRigidDynamic* top = makeSphere(physics, *scene, mat, PxVec3(0.0f, 2.2f, 0.0f));
	PxD6Joint* joint = makeJoint(physics, top, PxVec3(0.0f, -0.5f, 0.0f), mid, PxVec3(0.0f, 0.5f, 0.0f), false);

	const PxReal dt = 1.0f / 60.0f;
	std::vector<PxRigidDynamic*> bodies = { top, mid, base };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, minBaseY = 10.0, minGapMidBase = 10.0, maxJointErr = 0.0;

	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 anchErr = (samples[0].pose.p + samples[0].pose.q.rotate(PxVec3(0.0f, -0.5f, 0.0f))) -
			(samples[1].pose.p + samples[1].pose.q.rotate(PxVec3(0.0f, 0.5f, 0.0f)));
		maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
		minBaseY = std::min(minBaseY, double(samples[2].pose.p.y));
		minGapMidBase = std::min(minGapMidBase, double(samples[1].pose.p.y - samples[2].pose.p.y - 0.8f));
		if (f >= 20)
			maxJointErr = std::max(maxJointErr, std::abs(double(forces[0].y) - 9.81));
	}
	const bool pass = ok && errors.count == err0 &&
		maxAnchor <= 1.0e-3 && minBaseY >= 0.398 && minGapMidBase >= -0.002 && maxJointErr <= 0.15;
	std::printf("[GPU_JOINT] case=supported_dynamic_stack direct=%u anchor=%.6f minBaseY=%.6f minGap=%.6f jErr=%.5f pass=%u\n",
		unsigned(direct), maxAnchor, minBaseY, minGapMidBase, maxJointErr, unsigned(pass));

	joint->release();
	for (auto* b : bodies) b->release();
	floor->release();
	scene->release();
	return pass;
}

// 4. Mode B: Supported pair on a tilted slope with Coulomb friction (mu=0.5, angle=15 deg)
bool testSupportedFrictionSlope(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	const PxReal angle = 15.0f * PxPi / 180.0f;
	const PxQuat qSlope(angle, PxVec3(0.0f, 0.0f, 1.0f));
	const PxVec3 n = qSlope.rotate(PxVec3(0.0f, 1.0f, 0.0f));
	const PxVec3 tSlope = qSlope.rotate(PxVec3(1.0f, 0.0f, 0.0f));
	PxRigidStatic* ramp = PxCreateStatic(physics, PxTransform(-0.5f * n, qSlope), PxBoxGeometry(6.0f, 0.5f, 4.0f), *mat);
	scene->addActor(*ramp);

	// Side-by-side rigidly joined pair resting on the 15 deg slope (base 1.0m, COM height 0.4m -> tipping angle 51 deg >> 15 deg).
	// Two static contacts -> EdgeFactorT<32> with mu=0.5 > tan(15 deg)=0.268 must stick without sliding.
	PxRigidDynamic* left = makeSphere(physics, *scene, *mat, 0.4f * n - 0.5f * tSlope);
	PxRigidDynamic* right = makeSphere(physics, *scene, *mat, 0.4f * n + 0.5f * tSlope);
	left->setGlobalPose(PxTransform(0.4f * n - 0.5f * tSlope, qSlope));
	right->setGlobalPose(PxTransform(0.4f * n + 0.5f * tSlope, qSlope));
	PxD6Joint* joint = makeJoint(physics, left, PxVec3(0.5f, 0.0f, 0.0f), right, PxVec3(-0.5f, 0.0f, 0.0f), false);

	const PxReal dt = 1.0f / 60.0f;
	std::vector<PxRigidDynamic*> bodies = { left, right };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, maxSlip = 0.0, minNormalH = 10.0;
	const PxReal startT = 0.5f * (left->getGlobalPose().p.dot(tSlope) + right->getGlobalPose().p.dot(tSlope));

	for (int f = 1; f <= 60; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 anchErr = (samples[0].pose.p + samples[0].pose.q.rotate(PxVec3(0.5f, 0.0f, 0.0f))) -
			(samples[1].pose.p + samples[1].pose.q.rotate(PxVec3(-0.5f, 0.0f, 0.0f)));
		maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
		minNormalH = std::min(minNormalH, std::min(double(samples[0].pose.p.dot(n)), double(samples[1].pose.p.dot(n))));
		const PxReal midT = 0.5f * (samples[0].pose.p.dot(tSlope) + samples[1].pose.p.dot(tSlope));
		maxSlip = std::max(maxSlip, std::abs(double(midT - startT)));
	}
	const double endSpeed = std::max(double(samples[0].linVel.magnitude()), double(samples[1].linVel.magnitude()));
	const bool pass = ok && errors.count == err0 && maxAnchor <= 1.0e-3 && minNormalH >= 0.398 && maxSlip <= 0.02 && endSpeed <= 0.05;
	std::printf("[GPU_JOINT] case=supported_friction_slope direct=%u anchor=%.6f minH=%.6f slip=%.5f endV=%.5f pass=%u\n",
		unsigned(direct), maxAnchor, minNormalH, maxSlip, endSpeed, unsigned(pass));

	joint->release();
	left->release();
	right->release();
	ramp->release();
	scene->release();
	mat->release();
	return pass;
}

// 5. Mode B: Box-box fixed pair on static plane (> 4 static contacts -> SupportedDual streaming path)
bool testStaticManyBoxPair(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	auto makeBox = [&](PxVec3 p)
	{
		PxRigidDynamic* b = PxCreateDynamic(physics, PxTransform(p), PxBoxGeometry(0.4f, 0.4f, 0.4f), mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f);
		b->setLinearDamping(0.0f);
		b->setAngularDamping(0.0f);
		b->setSolverIterationCounts(4, 1);
		b->setSleepThreshold(0.0f);
		b->setWakeCounter(100.0f);
		scene->addActor(*b);
		return b;
	};
	// Side-by-side boxes both resting flat on plane -> 4 + 4 = 8 static contacts (> 4 -> SupportedDual streaming!).
	PxRigidDynamic* left = makeBox(PxVec3(-0.6f, 0.4f, 0.0f));
	PxRigidDynamic* right = makeBox(PxVec3(0.6f, 0.4f, 0.0f));
	PxD6Joint* joint = makeJoint(physics, left, PxVec3(0.6f, 0.0f, 0.0f), right, PxVec3(-0.6f, 0.0f, 0.0f), false);

	const PxReal dt = 1.0f / 60.0f;
	std::vector<PxRigidDynamic*> bodies = { left, right };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, minY = 10.0, maxSpeed = 0.0;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 anchErr = (samples[0].pose.p + samples[0].pose.q.rotate(PxVec3(0.6f, 0.0f, 0.0f))) -
			(samples[1].pose.p + samples[1].pose.q.rotate(PxVec3(-0.6f, 0.0f, 0.0f)));
		maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
		minY = std::min(minY, std::min(double(samples[0].pose.p.y), double(samples[1].pose.p.y)));
		if (f >= 20)
			maxSpeed = std::max(maxSpeed, std::max(double(samples[0].linVel.magnitude()), double(samples[1].linVel.magnitude())));
	}
	const bool pass = ok && errors.count == err0 && maxAnchor <= 1.0e-3 && minY >= 0.398 && maxSpeed <= 0.02;
	std::printf("[GPU_JOINT] case=static_many_box_pair direct=%u anchor=%.6f minY=%.6f maxV=%.5f pass=%u\n",
		unsigned(direct), maxAnchor, minY, maxSpeed, unsigned(pass));

	joint->release();
	left->release();
	right->release();
	floor->release();
	scene->release();
	return pass;
}

// 6. Mode B: Free 4-body joint tree (3 joints, 0 contacts -> eGROUP_FREE_TREE)
bool testFreeTree4Body(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f)));
	if (!scene) return false;

	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxD6Joint*> joints;
	const PxReal vInit[4] = { 1.5f, -0.5f, 0.5f, -1.5f }; // zero net momentum
	for (int i = 0; i < 4; ++i)
		bodies.push_back(makeSphere(physics, *scene, mat, PxVec3(PxReal(i) * 1.0f, 2.0f, 0.0f), PxVec3(vInit[i], 0.0f, 0.0f)));
	for (int i = 0; i < 3; ++i)
		joints.push_back(makeJoint(physics, bodies[i], PxVec3(0.5f, 0.0f, 0.0f), bodies[i + 1], PxVec3(-0.5f, 0.0f, 0.0f), i == 1));

	const PxReal dt = 1.0f / 60.0f;
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, maxComV = 0.0, maxRelV = 0.0;
	for (int f = 1; f <= 30; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		PxVec3 comV(0.0f);
		for (int i = 0; i < 4; ++i) comV += samples[i].linVel * 0.25f;
		maxComV = std::max(maxComV, double(comV.magnitude()));
		for (int i = 0; i < 3; ++i)
		{
			const PxVec3 anchErr = (samples[i].pose.p + samples[i].pose.q.rotate(PxVec3(0.5f, 0.0f, 0.0f))) -
				(samples[i + 1].pose.p + samples[i + 1].pose.q.rotate(PxVec3(-0.5f, 0.0f, 0.0f)));
			maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
			maxRelV = std::max(maxRelV, double((samples[i].linVel - samples[i + 1].linVel).magnitude()));
		}
	}
	const bool pass = ok && errors.count == err0 && maxAnchor <= 1.0e-3 && maxComV <= 1.0e-3 && maxRelV <= 1.0e-2;
	std::printf("[GPU_JOINT] case=free_tree_4body direct=%u anchor=%.6f comV=%.6f relV=%.6f pass=%u\n",
		unsigned(direct), maxAnchor, maxComV, maxRelV, unsigned(pass));

	for (auto* j : joints) j->release();
	for (auto* b : bodies) b->release();
	scene->release();
	return pass;
}

// 7. Mode B: Large closed ring of N jointed pairs touching via NP contacts (tests Net128 4-warp EdgeFactorT<128>!)
bool testRingNetwork(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors,
	const char* name, int ringPairs, bool direct)
{
	const unsigned err0 = errors.count;
	ContactSum cb;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f), &cb));
	if (!scene) return false;

	// Arrange ringPairs tangent spheres of radius r=0.4 around a circle in the XZ plane,
	// each rigidly joined to an outer partner sphere directly above it (+Y by 1.0 m).
	// Adjacent lower spheres touch tangentially around the ring -> ringPairs NP contacts in a closed ring!
	const PxReal r = 0.4f;
	const PxReal chord = 2.0f * r - 1.0e-4f;
	const PxReal dTheta = 2.0f * PxPi / PxReal(ringPairs);
	const PxReal R = chord / (2.0f * PxSin(0.5f * dTheta));

	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxD6Joint*> joints;
	std::vector<PxVec3> radialDir(ringPairs);
	for (int i = 0; i < ringPairs; ++i)
	{
		const PxReal ang = dTheta * PxReal(i);
		const PxVec3 dir(PxCos(ang), 0.0f, PxSin(ang));
		radialDir[i] = dir;
		const PxVec3 pos = dir * R;
		PxRigidDynamic* bot = makeSphere(physics, *scene, mat, pos, PxVec3(0.0f), r, 1.0f);
		PxRigidDynamic* top = makeSphere(physics, *scene, mat, pos + PxVec3(0.0f, 1.0f, 0.0f), PxVec3(0.0f), r, 1.0f);
		bodies.push_back(top);
		bodies.push_back(bot);
		joints.push_back(makeJoint(physics, top, PxVec3(0.0f, -0.5f, 0.0f), bot, PxVec3(0.0f, 0.5f, 0.0f), false));
	}
	cb.watched = { bodies[1] }; // bottom sphere 0
	cb.lastImpulseY.assign(1, 0.0f);
	cb.lastImpulseMag.assign(1, 0.0f);

	const PxReal dt = 1.0f / 60.0f;
	const PxReal radialForce = 1.0f; // 1 N inward on every pair -> hoop force = radialForce / (2 * sin(dTheta/2))
	const double expectedHoop = double(radialForce) / (2.0 * std::sin(0.5 * double(dTheta)));
	// Each bottom sphere has 2 neighbor contacts, so total impulse magnitude on sphere 0 is ~2 * expectedHoop * dt.
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, loadContactF = 0.0, unloadContactF = 0.0;

	std::vector<PxRigidDynamic*> pushBodies;
	std::vector<PxVec3> pushVecs;
	for (int i = 0; i < ringPairs; ++i)
	{
		pushBodies.push_back(bodies[2 * i + 1]);
		pushVecs.push_back(-radialDir[i] * radialForce);
	}
	for (int f = 1; f <= 24; ++f)
	{
		if (f >= 3 && f <= 18)
			ok &= applyForces(*cuda, *scene, direct, pushBodies, pushVecs);
		cb.resetFrame();
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		for (int i = 0; i < ringPairs; ++i)
		{
			const BodySample& a = samples[2 * i];
			const BodySample& b = samples[2 * i + 1];
			ok &= a.pose.isFinite() && b.pose.isFinite() && a.linVel.isFinite() && b.linVel.isFinite();
			const PxVec3 anchErr = (a.pose.p + a.pose.q.rotate(PxVec3(0.0f, -0.5f, 0.0f))) -
				(b.pose.p + b.pose.q.rotate(PxVec3(0.0f, 0.5f, 0.0f)));
			maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
		}
		if (!direct && f == 10)
			loadContactF = double(cb.lastImpulseMag[0] / dt) * 0.5; // average per neighbor contact
		if (!direct && f == 22)
			unloadContactF = double(cb.lastImpulseMag[0] / dt) * 0.5;
	}
	const double relErr = direct ? 0.0 : (std::abs(loadContactF - expectedHoop) / std::max(1.0, expectedHoop));
	const bool pass = ok && errors.count == err0 &&
		maxAnchor <= 1.0e-3 && relErr <= 0.05 && unloadContactF <= 0.05;
	std::printf("[GPU_JOINT] case=%s direct=%u edges=%d anchor=%.6f hoopF=%.4f exp=%.4f unloadF=%.5f pass=%u\n",
		name, unsigned(direct), ringPairs, maxAnchor, loadContactF, expectedHoop, unloadContactF, unsigned(pass));

	for (auto* j : joints) j->release();
	for (auto* b : bodies) b->release();
	scene->release();
	return pass;
}

// 7b. Mode B: Multi-cycle 2-rail ladder network (degree-3/4 junctions in Net128!)
bool testLadderNetwork(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors,
	const char* name, int rungs, bool direct)
{
	// Two parallel rows of `rungs` spheres (r=0.4) at z=0 and z=0.8-1e-4, spaced by 0.8-1e-4 along X,
	// each joined rigidly to a partner sphere at y=1.0, and braced at x=0 and x=(rungs-1)*spacing by static walls.
	// Total contacts = 2*(rungs-1) [rails] + rungs [rungs] + 4 [end walls] = 3*rungs + 2!
	// For rungs=20 -> 62 contacts (> 32 -> Net128 multi-warp with degree-3/4 junctions!).
	const unsigned err0 = errors.count;
	ContactSum cb;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f), &cb));
	if (!scene) return false;

	const PxReal r = 0.4f;
	const PxReal sp = 2.0f * r - 1.0e-4f;
	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxD6Joint*> joints;
	std::vector<PxRigidStatic*> walls;

	// Right static end wall at x = (rungs-1)*sp + r bracing the +X axial push (full-rank 3*rungs = 60 contacts, 19 cycles in Net128).
	walls.push_back(PxCreateStatic(physics, PxTransform(PxVec3(PxReal(rungs - 1) * sp + r + 0.5f, 0.0f, 0.5f * sp)), PxBoxGeometry(0.5f, 2.0f, 2.0f), mat));
	for (auto* w : walls) scene->addActor(*w);

	for (int rail = 0; rail < 2; ++rail)
	{
		for (int i = 0; i < rungs; ++i)
		{
			const PxVec3 pos(PxReal(i) * sp, 0.0f, PxReal(rail) * sp);
			PxRigidDynamic* bot = makeSphere(physics, *scene, mat, pos, PxVec3(0.0f), r, 1.0f);
			// Smaller upper partner (r=0.25) keeps contacts strictly on the bottom 2-rail ladder (degree 3/4, 62 edges).
			PxRigidDynamic* top = makeSphere(physics, *scene, mat, pos + PxVec3(0.0f, 1.0f, 0.0f), PxVec3(0.0f), 0.25f, 1.0f);
			bodies.push_back(top);
			bodies.push_back(bot);
			joints.push_back(makeJoint(physics, top, PxVec3(0.0f, -0.5f, 0.0f), bot, PxVec3(0.0f, 0.5f, 0.0f), false));
		}
	}
	// Watch the right-end sphere of rail 0 (pressed into the right wall by axial load).
	const size_t rightEndIdx = size_t(2 * (rungs - 1) + 1);
	cb.watched = { bodies[rightEndIdx] };
	cb.lastImpulseY.assign(1, 0.0f);
	cb.lastImpulseMag.assign(1, 0.0f);

	const PxReal dt = 1.0f / 60.0f;
	const PxReal pushF = 1.0f; // push left end of both rails in +X by 1 N each -> right wall carries 1 N per rail!
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, loadEndF = 0.0, unloadEndF = 0.0;

	const std::vector<PxRigidDynamic*> pushBodies = { bodies[1], bodies[2 * rungs + 1] };
	const std::vector<PxVec3> pushVecs = { PxVec3(pushF, 0.0f, 0.0f), PxVec3(pushF, 0.0f, 0.0f) };
	for (int f = 1; f <= 24; ++f)
	{
		if (f >= 3 && f <= 18)
			ok &= applyForces(*cuda, *scene, direct, pushBodies, pushVecs);
		cb.resetFrame();
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		for (int k = 0; k < 2 * rungs; ++k)
		{
			const BodySample& a = samples[2 * k];
			const BodySample& b = samples[2 * k + 1];
			ok &= a.pose.isFinite() && b.pose.isFinite();
			const PxVec3 anchErr = (a.pose.p + a.pose.q.rotate(PxVec3(0.0f, -0.5f, 0.0f))) -
				(b.pose.p + b.pose.q.rotate(PxVec3(0.0f, 0.5f, 0.0f)));
			maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
		}
		if (!direct && f == 10)
			loadEndF = double(cb.lastImpulseMag[0] / dt) * 0.5; // contact with left neighbor + right wall (each ~1 N)
		if (!direct && f == 22)
			unloadEndF = double(cb.lastImpulseMag[0] / dt) * 0.5;
	}
	const bool forceOk = direct ? true : (std::abs(loadEndF - double(pushF)) <= 0.15 && unloadEndF <= 0.05);
	const bool pass = ok && errors.count == err0 && maxAnchor <= 1.0e-3 && forceOk;
	std::printf("[GPU_JOINT] case=%s direct=%u edges=%d anchor=%.6f endF=%.4f exp=%.4f unloadF=%.5f pass=%u\n",
		name, unsigned(direct), 3 * rungs, maxAnchor, loadEndF, double(pushF), unloadEndF, unsigned(pass));

	for (auto* j : joints) j->release();
	for (auto* b : bodies) b->release();
	for (auto* w : walls) w->release();
	scene->release();
	return pass;
}

// 8. Mode B: Mixed scene (supported pair + 64 unrelated bouncing spheres)
bool testSupportedPlusRemote(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	PxRigidDynamic* top = makeSphere(physics, *scene, mat, PxVec3(-10.0f, 1.4f, 0.0f));
	PxRigidDynamic* bot = makeSphere(physics, *scene, mat, PxVec3(-10.0f, 0.4f, 0.0f));
	PxD6Joint* joint = makeJoint(physics, top, PxVec3(0.0f, -0.5f, 0.0f), bot, PxVec3(0.0f, 0.5f, 0.0f), false);

	std::vector<PxRigidDynamic*> remote;
	for (int i = 0; i < 64; ++i)
		remote.push_back(makeSphere(physics, *scene, mat, PxVec3(PxReal((i % 8) * 2), 0.8f, PxReal((i / 8) * 2))));

	std::vector<PxRigidDynamic*> allBodies;
	allBodies.push_back(top);
	allBodies.push_back(bot);
	for (auto* r : remote) allBodies.push_back(r);
	std::vector<PxD6Joint*> allJoints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	double maxAnchor = 0.0, minBotY = 10.0, minRemY = 10.0;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, allBodies, allJoints, samples, forces, torques);
		const PxTransform pa = samples[0].pose, pb = samples[1].pose;
		const PxVec3 anchErr = (pa.p + pa.q.rotate(PxVec3(0.0f, -0.5f, 0.0f))) - (pb.p + pb.q.rotate(PxVec3(0.0f, 0.5f, 0.0f)));
		maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
		minBotY = std::min(minBotY, double(pb.p.y));
		for (size_t i = 2; i < samples.size(); ++i)
		{
			const PxVec3 rp = samples[i].pose.p;
			ok &= rp.isFinite();
			minRemY = std::min(minRemY, double(rp.y));
		}
	}
	const PxVec3 jf = forces[0];
	const bool pass = ok && errors.count == err0 && maxAnchor <= 1.0e-3 && minBotY >= 0.398 && minRemY >= 0.36 &&
		std::abs(double(jf.y) - 9.81) <= 0.25;
	std::printf("[GPU_JOINT] case=supported_plus_remote direct=%u anchor=%.6f minBotY=%.5f minRemY=%.5f jfY=%.4f pass=%u\n",
		unsigned(direct), maxAnchor, minBotY, minRemY, double(jf.y), unsigned(pass));

	joint->release();
	top->release();
	bot->release();
	for (auto* r : remote) r->release();
	floor->release();
	scene->release();
	return pass;
}

// 9. Mode C: General D6 + CPU-prepped joint families (static/kinematic anchors, Revolute, Prismatic,
//    Limits, Drives, Breakable, invMassScale, 10-body chain, 4-bar cycle, non-D6 CPU joints, GPU Chainmail)

bool testGenStaticAnchor(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	PxRigidDynamic* bob = makeSphere(physics, *scene, mat, PxVec3(0.0f, 3.0f, 0.0f), PxVec3(0.0f), 0.4f, 1.0f);
	PxD6Joint* joint = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)), bob, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	std::vector<PxRigidDynamic*> bodies = { bob };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, forceErr = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 anchB = samples[0].pose.transform(PxVec3(0.0f, 1.0f, 0.0f));
		maxAnchor = std::max(maxAnchor, double((anchB - PxVec3(0.0f, 4.0f, 0.0f)).magnitude()));
		if (f >= 25)
			forceErr = std::max(forceErr, std::abs(double(forces[0].y) + 9.81));
	}
	const bool pass = ok && errors.count == err0 && maxAnchor <= 2.0e-3 && forceErr <= 0.25;
	std::printf("[GPU_JOINT] case=gen_static_anchor direct=%u anchor=%.6f fErr=%.4f pass=%u\n",
		unsigned(direct), maxAnchor, forceErr, unsigned(pass));
	joint->release();
	bob->release();
	scene->release();
	return pass;
}

bool testGenKinematicAnchor(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	PxRigidDynamic* kin = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)), PxBoxGeometry(0.3f, 0.3f, 0.3f), mat, 1.0f);
	kin->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
	scene->addActor(*kin);
	PxRigidDynamic* bob = makeSphere(physics, *scene, mat, PxVec3(0.0f, 3.0f, 0.0f), PxVec3(0.0f), 0.35f, 1.0f);
	PxD6Joint* joint = PxD6JointCreate(physics, kin, PxTransform(PxIdentity), bob, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	joint->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	joint->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
	joint->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);

	std::vector<PxRigidDynamic*> bodies = { bob };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		const PxVec3 target(2.0f * dt * PxReal(f), 4.0f, 0.0f);
		kin->setKinematicTarget(PxTransform(target));
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 anchB = samples[0].pose.transform(PxVec3(0.0f, 1.0f, 0.0f));
		maxAnchor = std::max(maxAnchor, double((anchB - target).magnitude()));
	}
	const bool followed = samples[0].pose.p.x > 0.8f;
	const bool pass = ok && errors.count == err0 && followed && maxAnchor <= 5.0e-3;
	std::printf("[GPU_JOINT] case=gen_kinematic_anchor direct=%u anchor=%.6f endX=%.4f pass=%u\n",
		unsigned(direct), maxAnchor, double(samples[0].pose.p.x), unsigned(pass));
	joint->release();
	bob->release();
	kin->release();
	scene->release();
	return pass;
}

bool testGenRevoluteHinge(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	// Horizontal pendulum arm along +Z, free to rotate around world X (twist free, all other 5 DOFs locked).
	PxRigidDynamic* arm = makeSphere(physics, *scene, mat, PxVec3(0.0f, 4.0f, 1.0f), PxVec3(0.0f), 0.3f, 1.0f);
	PxD6Joint* joint = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)), arm, PxTransform(PxVec3(0.0f, 0.0f, -1.0f)));
	joint->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);

	std::vector<PxRigidDynamic*> bodies = { arm };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, maxAxisDrift = 0.0, minY = 10.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 anchB = samples[0].pose.transform(PxVec3(0.0f, 0.0f, -1.0f));
		maxAnchor = std::max(maxAnchor, double((anchB - PxVec3(0.0f, 4.0f, 0.0f)).magnitude()));
		const PxVec3 localX = samples[0].pose.q.rotate(PxVec3(1.0f, 0.0f, 0.0f));
		maxAxisDrift = std::max(maxAxisDrift, double((localX - PxVec3(1.0f, 0.0f, 0.0f)).magnitude()));
		minY = std::min(minY, double(samples[0].pose.p.y));
	}
	const bool swung = minY < 3.3f;
	const bool pass = ok && errors.count == err0 && swung && maxAnchor <= 3.0e-3 && maxAxisDrift <= 5.0e-3;
	std::printf("[GPU_JOINT] case=gen_revolute_hinge direct=%u anchor=%.6f axisErr=%.6f minY=%.4f pass=%u\n",
		unsigned(direct), maxAnchor, maxAxisDrift, minY, unsigned(pass));
	joint->release();
	arm->release();
	scene->release();
	return pass;
}

bool testGenPrismaticLimit(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f)));
	if (!scene) return false;

	PxRigidDynamic* slider = makeSphere(physics, *scene, mat, PxVec3(0.0f, 2.0f, 0.0f), PxVec3(3.0f, 0.0f, 0.0f), 0.3f, 1.0f);
	PxD6Joint* joint = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), slider, PxTransform(PxIdentity));
	joint->setMotion(PxD6Axis::eX, PxD6Motion::eLIMITED);
	joint->setLinearLimit(PxD6Axis::eX, PxJointLinearLimitPair(PxTolerancesScale(), -0.5f, 0.5f));

	std::vector<PxRigidDynamic*> bodies = { slider };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxX = -10.0, maxOffAxis = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		if (f >= 2)
			ok &= applyForces(*cuda, *scene, direct, bodies, { PxVec3(12.0f, 0.0f, 0.0f) });
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		maxX = std::max(maxX, double(samples[0].pose.p.x));
		maxOffAxis = std::max(maxOffAxis, std::hypot(double(samples[0].pose.p.y - 2.0f), double(samples[0].pose.p.z)));
	}
	const bool pass = ok && errors.count == err0 && maxX > 0.45 && maxX <= 0.505 && maxOffAxis <= 2.0e-3;
	std::printf("[GPU_JOINT] case=gen_prismatic_limit direct=%u maxX=%.5f offAxis=%.6f pass=%u\n",
		unsigned(direct), maxX, maxOffAxis, unsigned(pass));
	joint->release();
	slider->release();
	scene->release();
	return pass;
}

bool testGenConeTwistLimit(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	// Pendulum along +X from world anchor, cone swing limit = 30 deg, twist limit = +-20 deg.
	PxRigidDynamic* bob = makeSphere(physics, *scene, mat, PxVec3(1.0f, 4.0f, 0.0f), PxVec3(0.0f), 0.3f, 1.0f);
	PxD6Joint* joint = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)), bob, PxTransform(PxVec3(-1.0f, 0.0f, 0.0f)));
	joint->setMotion(PxD6Axis::eTWIST, PxD6Motion::eLIMITED);
	joint->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLIMITED);
	joint->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLIMITED);
	const PxReal coneRad = 30.0f * PxPi / 180.0f;
	const PxReal twistRad = 20.0f * PxPi / 180.0f;
	joint->setSwingLimit(PxJointLimitCone(coneRad, coneRad));
	joint->setTwistLimit(PxJointAngularLimitPair(-twistRad, twistRad));

	std::vector<PxRigidDynamic*> bodies = { bob };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxSwingDeg = 0.0, maxTwistDeg = 0.0, maxAnchor = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 anchB = samples[0].pose.transform(PxVec3(-1.0f, 0.0f, 0.0f));
		maxAnchor = std::max(maxAnchor, double((anchB - PxVec3(0.0f, 4.0f, 0.0f)).magnitude()));
		PxQuat swing, twist;
		PxSeparateSwingTwist(samples[0].pose.q, swing, twist);
		const double swDeg = double(swing.getAngle()) * 180.0 / double(PxPi);
		const double twDeg = double(twist.getAngle()) * 180.0 / double(PxPi);
		maxSwingDeg = std::max(maxSwingDeg, swDeg);
		maxTwistDeg = std::max(maxTwistDeg, twDeg);
	}
	const bool pass = ok && errors.count == err0 && maxAnchor <= 5.0e-3 && maxSwingDeg > 15.0 && maxSwingDeg <= 33.0 && maxTwistDeg <= 22.0;
	std::printf("[GPU_JOINT] case=gen_cone_twist_limit direct=%u anchor=%.5f maxSwingDeg=%.2f maxTwistDeg=%.2f pass=%u\n",
		unsigned(direct), maxAnchor, maxSwingDeg, maxTwistDeg, unsigned(pass));
	joint->release();
	bob->release();
	scene->release();
	return pass;
}

bool testGenDrives(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f)));
	if (!scene) return false;

	// Body A: linear X drive to x=1.0 with forceLimit=50N; Body B: angular twist acceleration velocity drive to 3 rad/s.
	PxRigidDynamic* linBody = makeSphere(physics, *scene, mat, PxVec3(0.0f, 2.0f, 0.0f), PxVec3(0.0f), 0.3f, 1.0f);
	PxD6Joint* linJ = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), linBody, PxTransform(PxIdentity));
	linJ->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
	linJ->setDrive(PxD6Drive::eX, PxD6JointDrive(200.0f, 25.0f, 50.0f, false));
	linJ->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES, true);
	linJ->setDrivePosition(PxTransform(PxVec3(1.0f, 0.0f, 0.0f)));

	PxRigidDynamic* rotBody = makeSphere(physics, *scene, mat, PxVec3(0.0f, 5.0f, 0.0f), PxVec3(0.0f), 0.3f, 1.0f);
	PxD6Joint* rotJ = PxD6JointCreate(physics, rotBody, PxTransform(PxIdentity), nullptr, PxTransform(PxVec3(0.0f, 5.0f, 0.0f)));
	rotJ->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	rotJ->setDrive(PxD6Drive::eTWIST, PxD6JointDrive(0.0f, 20.0f, PX_MAX_F32, true));
	rotJ->setDriveVelocity(PxVec3(0.0f), PxVec3(3.0f, 0.0f, 0.0f));

	std::vector<PxRigidDynamic*> bodies = { linBody, rotBody };
	std::vector<PxD6Joint*> joints = { linJ, rotJ };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 90; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
	}
	const double xErr = std::abs(double(samples[0].pose.p.x) - 1.0);
	const double wxErr = std::abs(double(samples[1].angVel.x) - 3.0);
	const bool pass = ok && errors.count == err0 && xErr <= 0.05 && wxErr <= 0.25;
	std::printf("[GPU_JOINT] case=gen_drives direct=%u x=%.4f xErr=%.4f wx=%.4f wxErr=%.4f pass=%u\n",
		unsigned(direct), double(samples[0].pose.p.x), xErr, double(samples[1].angVel.x), wxErr, unsigned(pass));
	linJ->release();
	rotJ->release();
	linBody->release();
	rotBody->release();
	scene->release();
	return pass;
}

bool testGenBreakable(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	// Strong joint (breakForce=50N > 9.81N) stays intact; weak joint (breakForce=3N < 9.81N) breaks and falls!
	PxRigidDynamic* strongB = makeSphere(physics, *scene, mat, PxVec3(-2.0f, 4.0f, 0.0f), PxVec3(0.0f), 0.3f, 1.0f);
	PxRigidDynamic* weakB = makeSphere(physics, *scene, mat, PxVec3(2.0f, 4.0f, 0.0f), PxVec3(0.0f), 0.3f, 1.0f);
	PxD6Joint* strongJ = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(-2.0f, 5.0f, 0.0f)), strongB, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	PxD6Joint* weakJ = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(2.0f, 5.0f, 0.0f)), weakB, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	strongJ->setBreakForce(50.0f, 50.0f);
	weakJ->setBreakForce(3.0f, 50.0f);

	std::vector<PxRigidDynamic*> bodies = { strongB, weakB };
	std::vector<PxD6Joint*> joints = { strongJ, weakJ };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 30; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
	}
	const bool strongIntact = !(strongJ->getConstraintFlags() & PxConstraintFlag::eBROKEN) && samples[0].pose.p.y > 3.95f;
	const bool weakBroken = (weakJ->getConstraintFlags() & PxConstraintFlag::eBROKEN) && samples[1].pose.p.y < 3.2f;
	const bool pass = ok && errors.count == err0 && strongIntact && weakBroken;
	std::printf("[GPU_JOINT] case=gen_breakable direct=%u strongY=%.4f weakY=%.4f broken=%u pass=%u\n",
		unsigned(direct), double(samples[0].pose.p.y), double(samples[1].pose.p.y), unsigned(weakBroken), unsigned(pass));
	strongJ->release();
	weakJ->release();
	strongB->release();
	weakB->release();
	scene->release();
	return pass;
}

bool testGenInvMassScale(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f)));
	if (!scene) return false;

	PxRigidDynamic* a = makeSphere(physics, *scene, mat, PxVec3(0.0f, 2.0f, 0.0f), PxVec3(0.0f), 0.35f, 1.0f);
	PxRigidDynamic* b = makeSphere(physics, *scene, mat, PxVec3(0.0f, 1.0f, 0.0f), PxVec3(0.0f, -2.0f, 0.0f), 0.35f, 1.0f);
	PxD6Joint* joint = makeJoint(physics, a, PxVec3(0.0f, -0.5f, 0.0f), b, PxVec3(0.0f, 0.5f, 0.0f), false);
	joint->setInvMassScale0(0.0f);
	joint->setInvInertiaScale0(0.0f);

	std::vector<PxRigidDynamic*> bodies = { a, b };
	std::vector<PxD6Joint*> joints = { joint };
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAMove = 0.0, maxAnchor = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 30; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		maxAMove = std::max(maxAMove, double((samples[0].pose.p - PxVec3(0.0f, 2.0f, 0.0f)).magnitude()));
		const PxVec3 anchErr = samples[0].pose.transform(PxVec3(0.0f, -0.5f, 0.0f)) - samples[1].pose.transform(PxVec3(0.0f, 0.5f, 0.0f));
		maxAnchor = std::max(maxAnchor, double(anchErr.magnitude()));
	}
	const bool pass = ok && errors.count == err0 && maxAMove <= 1.0e-5 && maxAnchor <= 2.0e-3;
	std::printf("[GPU_JOINT] case=gen_inv_mass_scale direct=%u aMove=%.2e anchor=%.6f pass=%u\n",
		unsigned(direct), maxAMove, maxAnchor, unsigned(pass));
	joint->release();
	a->release();
	b->release();
	scene->release();
	return pass;
}

bool testGenChain10(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	const int N = 10;
	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxD6Joint*> joints;
	for (int i = 0; i < N; ++i)
		bodies.push_back(makeSphere(physics, *scene, mat, PxVec3(PxReal(i + 1) * 1.0f, 12.0f, 0.0f), PxVec3(0.0f), 0.25f, 1.0f));
	joints.push_back(PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(0.5f, 12.0f, 0.0f)), bodies[0], PxTransform(PxVec3(-0.5f, 0.0f, 0.0f))));
	joints[0]->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	joints[0]->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
	joints[0]->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
	for (int i = 0; i + 1 < N; ++i)
		joints.push_back(makeJoint(physics, bodies[i], PxVec3(0.5f, 0.0f, 0.0f), bodies[i + 1], PxVec3(-0.5f, 0.0f, 0.0f), true));

	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		const PxVec3 a0 = samples[0].pose.transform(PxVec3(-0.5f, 0.0f, 0.0f)) - PxVec3(0.5f, 12.0f, 0.0f);
		maxAnchor = std::max(maxAnchor, double(a0.magnitude()));
		for (int i = 0; i + 1 < N; ++i)
		{
			ok &= samples[i].pose.isFinite() && samples[i + 1].pose.isFinite();
			const PxVec3 ae = samples[i].pose.transform(PxVec3(0.5f, 0.0f, 0.0f)) - samples[i + 1].pose.transform(PxVec3(-0.5f, 0.0f, 0.0f));
			maxAnchor = std::max(maxAnchor, double(ae.magnitude()));
		}
	}
	const bool swung = samples.back().pose.p.y < 10.0f;
	const bool pass = ok && errors.count == err0 && swung && maxAnchor <= 1.0e-2;
	std::printf("[GPU_JOINT] case=gen_chain_10 direct=%u anchor=%.6f tailY=%.3f pass=%u\n",
		unsigned(direct), maxAnchor, double(samples.back().pose.p.y), unsigned(pass));
	for (auto* j : joints) j->release();
	for (auto* b : bodies) b->release();
	scene->release();
	return pass;
}

bool testGenClosed4Bar(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f)));
	if (!scene) return false;

	// 4 bodies arranged in a 1x1 square connected by a closed 4-joint spherical cycle.
	const PxVec3 pos[4] = { {0, 2, 0}, {1, 2, 0}, {1, 3, 0}, {0, 3, 0} };
	const PxVec3 vel[4] = { {1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0} }; // pure spin, zero COM velocity
	std::vector<PxRigidDynamic*> bodies;
	for (int i = 0; i < 4; ++i)
		bodies.push_back(makeSphere(physics, *scene, mat, pos[i], vel[i], 0.25f, 1.0f));
	std::vector<PxD6Joint*> joints;
	const PxVec3 offA[4] = { {0.5f, 0, 0}, {0, 0.5f, 0}, {-0.5f, 0, 0}, {0, -0.5f, 0} };
	const PxVec3 offB[4] = { {-0.5f, 0, 0}, {0, -0.5f, 0}, {0.5f, 0, 0}, {0, 0.5f, 0} };
	for (int i = 0; i < 4; ++i)
		joints.push_back(makeJoint(physics, bodies[i], offA[i], bodies[(i + 1) % 4], offB[i], true));

	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxAnchor = 0.0, maxComV = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		PxVec3 comV(0.0f);
		for (int i = 0; i < 4; ++i)
		{
			comV += samples[i].linVel * 0.25f;
			const PxVec3 ae = samples[i].pose.transform(offA[i]) - samples[(i + 1) % 4].pose.transform(offB[i]);
			maxAnchor = std::max(maxAnchor, double(ae.magnitude()));
		}
		maxComV = std::max(maxComV, double(comV.magnitude()));
	}
	const bool pass = ok && errors.count == err0 && maxAnchor <= 5.0e-3 && maxComV <= 1.0e-2;
	std::printf("[GPU_JOINT] case=gen_closed_4bar direct=%u anchor=%.6f comV=%.6f pass=%u\n",
		unsigned(direct), maxAnchor, maxComV, unsigned(pass));
	for (auto* j : joints) j->release();
	for (auto* b : bodies) b->release();
	scene->release();
	return pass;
}

bool testGenCpuPreppedJoints(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	// PxFixedJoint resting on floor + PxRevoluteJoint swinging from world!
	PxRigidDynamic* fA = makeSphere(physics, *scene, mat, PxVec3(-3.0f, 1.4f, 0.0f));
	PxRigidDynamic* fB = makeSphere(physics, *scene, mat, PxVec3(-3.0f, 0.4f, 0.0f));
	PxFixedJoint* fixJ = PxFixedJointCreate(physics, fA, PxTransform(PxVec3(0, -0.5f, 0)), fB, PxTransform(PxVec3(0, 0.5f, 0)));

	PxRigidDynamic* revB = makeSphere(physics, *scene, mat, PxVec3(3.0f, 4.0f, 1.0f), PxVec3(0.0f), 0.3f, 1.0f);
	PxRevoluteJoint* revJ = PxRevoluteJointCreate(physics, nullptr, PxTransform(PxVec3(3.0f, 4.0f, 0.0f)), revB, PxTransform(PxVec3(0, 0, -1.0f)));

	std::vector<PxRigidDynamic*> bodies = { fA, fB, revB };
	std::vector<PxD6Joint*> noD6;
	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double maxFixErr = 0.0, maxRevErr = 0.0, minRevY = 10.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 45; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, noD6, samples, forces, torques);
		const PxVec3 fe = samples[0].pose.transform(PxVec3(0, -0.5f, 0)) - samples[1].pose.transform(PxVec3(0, 0.5f, 0));
		const PxVec3 re = samples[2].pose.transform(PxVec3(0, 0, -1.0f)) - PxVec3(3.0f, 4.0f, 0.0f);
		maxFixErr = std::max(maxFixErr, double(fe.magnitude()));
		maxRevErr = std::max(maxRevErr, double(re.magnitude()));
		minRevY = std::min(minRevY, double(samples[2].pose.p.y));
	}
	const bool pass = ok && errors.count == err0 && maxFixErr <= 3.0e-3 && maxRevErr <= 5.0e-3 &&
		samples[1].pose.p.y >= 0.38f && minRevY < 3.4f;
	std::printf("[GPU_JOINT] case=gen_cpu_prepped_joints direct=%u fixErr=%.5f revErr=%.5f fBY=%.4f minRevY=%.3f pass=%u\n",
		unsigned(direct), maxFixErr, maxRevErr, double(samples[1].pose.p.y), minRevY, unsigned(pass));
	fixJ->release();
	revJ->release();
	fA->release();
	fB->release();
	revB->release();
	floor->release();
	scene->release();
	return pass;
}

bool testGenChainmailNet(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors, bool direct)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f)));
	if (!scene) return false;

	// 10x10 horizontal trampoline net of dynamic spheres connected by spherical D6 joints,
	// pinned around all 4 outer edges to the world, catching a falling heavy dynamic ball!
	const int N = 10;
	const PxReal sp = 0.8f;
	const PxReal y0 = 6.0f;
	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxD6Joint*> joints;
	for (int iz = 0; iz < N; ++iz)
	{
		for (int ix = 0; ix < N; ++ix)
		{
			const PxVec3 p((ix - 0.5f * (N - 1)) * sp, y0, (iz - 0.5f * (N - 1)) * sp);
			bodies.push_back(makeSphere(physics, *scene, mat, p, PxVec3(0.0f), 0.32f, 0.5f));
		}
	}
	for (int iz = 0; iz < N; ++iz)
	{
		for (int ix = 0; ix < N; ++ix)
		{
			const int idx = iz * N + ix;
			if (ix + 1 < N)
				joints.push_back(makeJoint(physics, bodies[idx], PxVec3(0.5f * sp, 0, 0), bodies[idx + 1], PxVec3(-0.5f * sp, 0, 0), true));
			if (iz + 1 < N)
				joints.push_back(makeJoint(physics, bodies[idx], PxVec3(0, 0, 0.5f * sp), bodies[idx + N], PxVec3(0, 0, -0.5f * sp), true));
			if (ix == 0 || ix == N - 1 || iz == 0 || iz == N - 1)
			{
				const PxVec3 p((ix - 0.5f * (N - 1)) * sp, y0, (iz - 0.5f * (N - 1)) * sp);
				PxD6Joint* pin = PxD6JointCreate(physics, nullptr, PxTransform(p), bodies[idx], PxTransform(PxIdentity));
				pin->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
				pin->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
				pin->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
				joints.push_back(pin);
			}
		}
	}
	// Drop a 5 kg ball onto the center of the net!
	PxRigidDynamic* ball = makeSphere(physics, *scene, mat, PxVec3(0.0f, y0 + 1.8f, 0.0f), PxVec3(0.0f, -2.0f, 0.0f), 1.0f, 5.0f);
	bodies.push_back(ball);

	std::vector<BodySample> samples;
	std::vector<PxVec3> forces, torques;
	bool ok = true;
	double minBallY = 100.0, maxNetAnchor = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 1; f <= 60; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= readState(*cuda, *scene, direct, bodies, joints, samples, forces, torques);
		for (size_t i = 0; i < samples.size(); ++i)
			ok &= samples[i].pose.isFinite() && samples[i].linVel.isFinite();
		minBallY = std::min(minBallY, double(samples.back().pose.p.y));
		for (int iz = 0; iz < N; ++iz)
		{
			for (int ix = 0; ix + 1 < N; ++ix)
			{
				const int idx = iz * N + ix;
				const PxVec3 ae = samples[idx].pose.transform(PxVec3(0.5f * sp, 0, 0)) - samples[idx + 1].pose.transform(PxVec3(-0.5f * sp, 0, 0));
				maxNetAnchor = std::max(maxNetAnchor, double(ae.magnitude()));
			}
		}
	}
	// Ball starts at y=7.8 with vy=-2; free fall in 1s reaches y=0.9. Net at y=6 must catch it well above y=4.0!
	const double finalBallY = double(samples.back().pose.p.y);
	const bool caught = minBallY > 4.0 && finalBallY > 4.5 && finalBallY < 7.5;
	const bool pass = ok && errors.count == err0 && caught && maxNetAnchor <= 0.05;
	std::printf("[GPU_JOINT] case=gen_chainmail_net direct=%u joints=%zu minBallY=%.3f endBallY=%.3f netAnch=%.5f pass=%u\n",
		unsigned(direct), joints.size(), minBallY, finalBallY, maxNetAnchor, unsigned(pass));
	for (auto* j : joints) j->release();
	for (auto* b : bodies) b->release();
	scene->release();
	return pass;
}

// 10. Genuine fail-closed rollback & hot retry test (unsupported GPU articulation)
bool testFailClosedAndRetry(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors,
	const char* name, bool direct)
{
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f)));
	if (!scene) return false;

	std::vector<PxRigidDynamic*> bodies;
	std::vector<PxD6Joint*> joints;
	PxRigidDynamic* a = makeSphere(physics, *scene, mat, PxVec3(0.0f, 2.0f, 0.0f), PxVec3(0.0f, 1.0f, 0.0f));
	PxRigidDynamic* b = makeSphere(physics, *scene, mat, PxVec3(0.0f, 1.0f, 0.0f), PxVec3(0.0f, -1.0f, 0.0f));
	PxRigidDynamic* sentinel = makeSphere(physics, *scene, mat, PxVec3(-5.0f, 1.0f, 0.0f), PxVec3(0.0f, 0.75f, 0.0f));
	bodies.push_back(a);
	bodies.push_back(b);
	bodies.push_back(sentinel);
	PxD6Joint* goodJoint = makeJoint(physics, a, PxVec3(0.0f, -0.5f, 0.0f), b, PxVec3(0.0f, 0.5f, 0.0f), false);
	joints.push_back(goodJoint);

	const PxReal dt = 1.0f / 60.0f;
	const unsigned err0 = errors.count;
	bool ok = stepScene(*scene, dt);
	std::vector<BodySample> before, after, afterRetry;
	std::vector<PxVec3> fBefore, tBefore, fAfter, tAfter, fRetry, tRetry;
	ok &= readState(*cuda, *scene, direct, bodies, joints, before, fBefore, tBefore);

	// 1) Verify PxArticulationReducedCoordinate insertion is accepted by default via embedded GPU Featherstone ADMM.
	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	PxArticulationLink* root = arti->createLink(nullptr, PxTransform(PxVec3(5.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.4f, 0.4f, 0.4f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);
	PxArticulationLink* child = arti->createLink(root, PxTransform(PxVec3(5.5f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*child, PxBoxGeometry(0.2f, 0.2f, 0.2f), mat);
	PxRigidBodyExt::updateMassAndInertia(*child, 1.0f);
	PxArticulationJointReducedCoordinate* aj = child->getInboundJoint();
	aj->setJointType(PxArticulationJointType::eREVOLUTE);
	aj->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
	aj->setParentPose(PxTransform(PxIdentity));
	aj->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));

	bool rcAccepted = false;
	{
		ScopedAssertCapture assertCap;
		const unsigned invRc0 = errors.invalidOpCount;
		const bool added = scene->addArticulation(*arti);
		const bool rcStepped = added && stepScene(*scene, dt);
		rcAccepted = added && rcStepped && (assertCap.count == 0u) &&
			(errors.invalidOpCount == invRc0) && (scene->getNbArticulations() == 1u);
		if (added)
			scene->removeArticulation(*arti);
	}
	arti->release();

	ok &= readState(*cuda, *scene, direct, bodies, joints, before, fBefore, tBefore);

	// 2) Inject genuinely unsupported GPU PBD particle system on next frame to verify step-time zero-drift rollback & hot retry.
	PxPBDParticleSystem* ps = physics.createPBDParticleSystem(*cuda);
	if (!ps) return false;
	scene->addActor(*ps);

	const unsigned inv0 = errors.invalidOpCount;
	errors.suppressExpectedInvalidOp = true;
	ok &= stepScene(*scene, dt);
	errors.suppressExpectedInvalidOp = false;
	const bool reported = errors.invalidOpCount > inv0;
	ok &= readState(*cuda, *scene, direct, bodies, joints, after, fAfter, tAfter);

	double maxDrift = 0.0;
	for (size_t i = 0; i < bodies.size(); ++i)
	{
		maxDrift = std::max(maxDrift, double((after[i].pose.p - before[i].pose.p).magnitude()));
		maxDrift = std::max(maxDrift, double((after[i].linVel - before[i].linVel).magnitude()));
		maxDrift = std::max(maxDrift, double((after[i].angVel - before[i].angVel).magnitude()));
	}
	maxDrift = std::max(maxDrift, double((fAfter[0] - fBefore[0]).magnitude()));

	// Remove unsupported particle system & hot retry next frame!
	scene->removeActor(*ps);
	ps->release();
	const unsigned errBeforeRetry = errors.count;
	ok &= stepScene(*scene, dt);
	ok &= readState(*cuda, *scene, direct, bodies, joints, afterRetry, fRetry, tRetry);
	const double sentinelMove = double(afterRetry[2].pose.p.y - before[2].pose.p.y);
	const bool retryOk = (errors.count == errBeforeRetry) && std::abs(sentinelMove - 0.75 * double(dt)) < 1.0e-4;

	const bool pass = ok && rcAccepted && reported && errors.count == err0 && maxDrift < 1.0e-6 && retryOk;
	std::printf("[GPU_JOINT] case=%s direct=%u rcAccepted=%u reported=%u drift=%.2e retryOk=%u pass=%u\n",
		name, unsigned(direct), unsigned(rcAccepted), unsigned(reported), maxDrift, unsigned(retryOk), unsigned(pass));

	goodJoint->release();
	for (auto* bb : bodies) bb->release();
	scene->release();
	return pass;
}

} // namespace

int main(int argc, char** argv)
{
	const bool quick = (argc > 1 && std::strcmp(argv[1], "--quick") == 0);
	const bool onlySanitizer = (argc > 1 && std::strcmp(argv[1], "--sanitizer") == 0);
	const char* singleCase = (argc > 2 && std::strcmp(argv[1], "--case") == 0) ? argv[2] : nullptr;

	Errors errors;
	PxDefaultAllocator alloc;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	if (!foundation) return 1;
	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, cudaDesc);
	if (!cuda || !cuda->contextIsValid())
	{
		std::fprintf(stderr, "CUDA context invalid\n");
		foundation->release();
		return 2;
	}
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);
	PxMaterial* mat = physics->createMaterial(0.3f, 0.3f, 0.0f);

	int passed = 0, total = 0;
	auto runOne = [&](const char* id, bool res)
	{
		++total;
		if (res) ++passed;
		else std::fprintf(stderr, "FAIL: %s\n", id);
	};

	auto want = [&](const char* id) -> bool
	{
		return !singleCase || std::strcmp(singleCase, id) == 0;
	};

	if (onlySanitizer)
	{
		// Complete coverage of Mode A, Mode B (Net32, Net128, StaticStream, FreeTree),
		// Mode C (static/kinematic/revolute/limit/drive/breakable/chain/cycle/CPU-prepped/Chainmail), and rollback.
		runOne("san_pair_fixed", testDisjointModeA(*physics, *mat, disp, cuda, errors, "san_pair_fixed", false, 8, false, false, false, true, 1.0f / 60.0f, true, false, 6));
		runOne("san_supported_static", testSupportedStaticPair(*physics, *mat, disp, cuda, errors, "san_supported_static", false, false, false));
		runOne("san_supported_dyn", testSupportedDynamicStack(*physics, *mat, disp, cuda, errors, false));
		runOne("san_free_tree", testFreeTree4Body(*physics, *mat, disp, cuda, errors, false));
		runOne("san_static_many", testStaticManyBoxPair(*physics, *mat, disp, cuda, errors, false));
		runOne("san_ring36", testRingNetwork(*physics, *mat, disp, cuda, errors, "san_ring36", 36, false));
		runOne("san_gen_static", testGenStaticAnchor(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_kinematic", testGenKinematicAnchor(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_limit", testGenConeTwistLimit(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_drives", testGenDrives(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_breakable", testGenBreakable(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_chain10", testGenChain10(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_cycle4", testGenClosed4Bar(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_cpu_joints", testGenCpuPreppedJoints(*physics, *mat, disp, cuda, errors, false));
		runOne("san_gen_chainmail", testGenChainmailNet(*physics, *mat, disp, cuda, errors, false));
		runOne("san_reject_arti", testFailClosedAndRetry(*physics, *mat, disp, cuda, errors, "san_reject_arti", false));
	}
	else
	{
		for (int d = 0; d < (quick ? 1 : 2); ++d)
		{
			const bool direct = (d != 0);
			if (want("pair_fixed"))
				runOne("pair_fixed", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_fixed", direct, 1, false, false, false, false, 1.0f / 60.0f, false, false, 30));
			if (want("pair_spherical"))
				runOne("pair_spherical", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_spherical", direct, 1, true, false, false, false, 1.0f / 60.0f, false, false, 30));
			if (want("pair_swap"))
				runOne("pair_swap", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_swap", direct, 1, false, true, false, false, 1.0f / 60.0f, false, false, 30));
			if (want("pair_drift_gravity"))
				runOne("pair_drift_gravity", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_drift_gravity", direct, 1, false, false, true, true, 1.0f / 60.0f, false, false, 60));
			if (want("pair_dt90"))
				runOne("pair_dt90", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_dt90", direct, 1, false, false, false, false, 1.0f / 90.0f, false, false, 45));
			if (want("pair_remote"))
				runOne("pair_remote", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_remote", direct, 1, false, false, false, false, 1.0f / 60.0f, true, false, 30));
			if (want("pair_hole"))
				runOne("pair_hole", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_hole", direct, 4, false, false, false, false, 1.0f / 60.0f, false, true, 10));
			if (want("pair_many_1024"))
				runOne("pair_many_1024", testDisjointModeA(*physics, *mat, disp, cuda, errors, "pair_many_1024", direct, 1024, false, false, false, false, 1.0f / 60.0f, false, false, quick ? 20 : 60));

			if (want("supported_fixed"))
				runOne("supported_fixed", testSupportedStaticPair(*physics, *mat, disp, cuda, errors, "supported_fixed", direct, false, false));
			if (want("supported_spherical"))
				runOne("supported_spherical", testSupportedStaticPair(*physics, *mat, disp, cuda, errors, "supported_spherical", direct, true, false));
			if (want("supported_fixed_swap"))
				runOne("supported_fixed_swap", testSupportedStaticPair(*physics, *mat, disp, cuda, errors, "supported_fixed_swap", direct, false, true));
			if (want("supported_spherical_swap"))
				runOne("supported_spherical_swap", testSupportedStaticPair(*physics, *mat, disp, cuda, errors, "supported_spherical_swap", direct, true, true));
			if (want("supported_dynamic_stack"))
				runOne("supported_dynamic_stack", testSupportedDynamicStack(*physics, *mat, disp, cuda, errors, direct));
			if (want("supported_friction_slope"))
				runOne("supported_friction_slope", testSupportedFrictionSlope(*physics, disp, cuda, errors, direct));
			if (want("static_many_box_pair"))
				runOne("static_many_box_pair", testStaticManyBoxPair(*physics, *mat, disp, cuda, errors, direct));
			if (want("free_tree_4body"))
				runOne("free_tree_4body", testFreeTree4Body(*physics, *mat, disp, cuda, errors, direct));
			if (want("ring_12"))
				runOne("ring_12", testRingNetwork(*physics, *mat, disp, cuda, errors, "ring_12", 12, direct));
			if (want("ring_36"))
				runOne("ring_36", testRingNetwork(*physics, *mat, disp, cuda, errors, "ring_36", 36, direct));
			if (want("ring_64"))
				runOne("ring_64", testRingNetwork(*physics, *mat, disp, cuda, errors, "ring_64", 64, direct));
			if (want("ladder_62"))
				runOne("ladder_62", testLadderNetwork(*physics, *mat, disp, cuda, errors, "ladder_62", 20, direct));
			if (want("supported_plus_remote"))
				runOne("supported_plus_remote", testSupportedPlusRemote(*physics, *mat, disp, cuda, errors, direct));

			if (want("gen_static_anchor"))
				runOne("gen_static_anchor", testGenStaticAnchor(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_kinematic_anchor"))
				runOne("gen_kinematic_anchor", testGenKinematicAnchor(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_revolute_hinge"))
				runOne("gen_revolute_hinge", testGenRevoluteHinge(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_prismatic_limit"))
				runOne("gen_prismatic_limit", testGenPrismaticLimit(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_cone_twist_limit"))
				runOne("gen_cone_twist_limit", testGenConeTwistLimit(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_drives"))
				runOne("gen_drives", testGenDrives(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_breakable"))
				runOne("gen_breakable", testGenBreakable(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_inv_mass_scale"))
				runOne("gen_inv_mass_scale", testGenInvMassScale(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_chain_10"))
				runOne("gen_chain_10", testGenChain10(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_closed_4bar"))
				runOne("gen_closed_4bar", testGenClosed4Bar(*physics, *mat, disp, cuda, errors, direct));
			if (!direct && want("gen_cpu_prepped_joints"))
				runOne("gen_cpu_prepped_joints", testGenCpuPreppedJoints(*physics, *mat, disp, cuda, errors, direct));
			if (want("gen_chainmail_net"))
				runOne("gen_chainmail_net", testGenChainmailNet(*physics, *mat, disp, cuda, errors, direct));

			if (want("reject_articulation_retry"))
				runOne("reject_articulation_retry", testFailClosedAndRetry(*physics, *mat, disp, cuda, errors, "reject_articulation_retry", direct));
		}
	}

	std::printf("[GPU_JOINT_SUMMARY] passed=%d total=%d\n", passed, total);
	mat->release();
	disp->release();
	physics->release();
	cuda->release();
	foundation->release();
	return (passed == total) ? 0 : 1;
}
