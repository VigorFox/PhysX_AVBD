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

	void reportError(PxErrorCode::Enum code, const char* text, const char* file, int line) PX_OVERRIDE
	{
		if (code >= PxErrorCode::eINVALID_PARAMETER)
			++count;
		PxDefaultErrorCallback::reportError(code, text, file, line);
	}
};

static PxFilterFlags scissorFilter(
	PxFilterObjectAttributes attributes0, PxFilterData filterData0,
	PxFilterObjectAttributes attributes1, PxFilterData filterData1,
	PxPairFlags& pairFlags, const void* constantBlock, PxU32 constantBlockSize)
{
	PX_UNUSED(attributes0);
	PX_UNUSED(attributes1);
	PX_UNUSED(constantBlock);
	PX_UNUSED(constantBlockSize);
	if (filterData0.word2 != 0 && filterData0.word2 == filterData1.word2)
		return PxFilterFlag::eKILL;
	pairFlags |= PxPairFlag::eCONTACT_DEFAULT;
	return PxFilterFlag::eDEFAULT;
}

PxSceneDesc makeDesc(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	bool directGpu, PxVec3 gravity = PxVec3(0.0f, -9.81f, 0.0f), bool enableSleep = false,
	PxSimulationFilterShader shader = PxDefaultSimulationFilterShader)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = gravity;
	desc.cpuDispatcher = disp;
	desc.filterShader = shader;
	desc.solverType = PxSolverType::eAVBD;
	desc.cudaContextManager = cuda;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	if (directGpu)
		desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	if (!enableSleep)
		desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
	desc.gpuDynamicsConfig.maxRigidContactCount = 512 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 128 * 1024;
	return desc;
}

bool stepScene(PxScene& scene, PxReal dt)
{
	scene.simulate(dt);
	PxU32 err = 0;
	return scene.fetchResults(true, &err) && err == 0u;
}

struct PackedSpatialForce
{
	PxVec3 force;
	PxVec3 torque;
};

bool readArticulationDirect(PxCudaContextManager& cuda, PxScene& scene,
	PxArticulationReducedCoordinate& arti,
	std::vector<PxTransform>& linkPoses,
	std::vector<PxReal>& jointPos,
	std::vector<PxReal>& jointVel,
	std::vector<PackedSpatialForce>& incomingForces)
{
	const PxU32 nLinks = arti.getNbLinks();
	const PxU32 nDofs = arti.getDofs();
	linkPoses.resize(nLinks);
	jointPos.resize(PxMax(1u, nDofs));
	jointVel.resize(PxMax(1u, nDofs));
	incomingForces.resize(nLinks);

	auto& api = scene.getDirectGPUAPI();
	auto* cu = cuda.getCudaContext();
	const PxArticulationGPUIndex gpuIdx = arti.getGPUIndex();
	CUdeviceptr dIdx = 0, dPoses = 0, dDofs = 0, dForces = 0;
	{
		PxScopedCudaLock lock(cuda);
		cu->memAlloc(&dIdx, sizeof(PxArticulationGPUIndex));
		cu->memAlloc(&dPoses, nLinks * sizeof(PxTransform));
		cu->memAlloc(&dDofs, PxMax(1u, nDofs) * sizeof(PxReal));
		cu->memAlloc(&dForces, nLinks * sizeof(PackedSpatialForce));
		cu->memcpyHtoD(dIdx, &gpuIdx, sizeof(PxArticulationGPUIndex));
		cu->streamSynchronize(0);
	}
	bool ok = true;
	ok &= api.getArticulationData(reinterpret_cast<void*>(dPoses), reinterpret_cast<const PxArticulationGPUIndex*>(dIdx),
		PxArticulationGPUAPIReadType::eLINK_GLOBAL_POSE, 1u);
	{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(linkPoses.data(), dPoses, nLinks * sizeof(PxTransform)); }

	if (nDofs > 0u)
	{
		ok &= api.getArticulationData(reinterpret_cast<void*>(dDofs), reinterpret_cast<const PxArticulationGPUIndex*>(dIdx),
			PxArticulationGPUAPIReadType::eJOINT_POSITION, 1u);
		{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(jointPos.data(), dDofs, nDofs * sizeof(PxReal)); }

		ok &= api.getArticulationData(reinterpret_cast<void*>(dDofs), reinterpret_cast<const PxArticulationGPUIndex*>(dIdx),
			PxArticulationGPUAPIReadType::eJOINT_VELOCITY, 1u);
		{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(jointVel.data(), dDofs, nDofs * sizeof(PxReal)); }
	}

	ok &= api.getArticulationData(reinterpret_cast<void*>(dForces), reinterpret_cast<const PxArticulationGPUIndex*>(dIdx),
		PxArticulationGPUAPIReadType::eLINK_INCOMING_JOINT_FORCE, 1u);
	{ PxScopedCudaLock lock(cuda); cu->memcpyDtoH(incomingForces.data(), dForces, nLinks * sizeof(PackedSpatialForce)); }

	{
		PxScopedCudaLock lock(cuda);
		cu->memFree(dIdx);
		cu->memFree(dPoses);
		cu->memFree(dDofs);
		cu->memFree(dForces);
	}
	return ok;
}

// 1. Fixed-base 2-link revolute pendulum under gravity
bool testFixedPendulum(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, bool direct, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct));
	if (!scene) return false;

	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, true);

	PxArticulationLink* root = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, 5.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.2f, 0.2f, 0.2f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);

	// Horizontal arm 1 along +X (length 1.0)
	PxArticulationLink* l1 = arti->createLink(root, PxTransform(PxVec3(0.5f, 5.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*l1, PxBoxGeometry(0.5f, 0.08f, 0.08f), mat);
	PxRigidBodyExt::updateMassAndInertia(*l1, 1.0f);
	PxArticulationJointReducedCoordinate* j1 = l1->getInboundJoint();
	j1->setJointType(PxArticulationJointType::eREVOLUTE);
	j1->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE); // Z-axis hinge
	j1->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
	j1->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));

	// Horizontal arm 2 along +X (length 1.0)
	PxArticulationLink* l2 = arti->createLink(l1, PxTransform(PxVec3(1.5f, 5.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*l2, PxBoxGeometry(0.5f, 0.08f, 0.08f), mat);
	PxRigidBodyExt::updateMassAndInertia(*l2, 1.0f);
	PxArticulationJointReducedCoordinate* j2 = l2->getInboundJoint();
	j2->setJointType(PxArticulationJointType::eREVOLUTE);
	j2->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
	j2->setParentPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f)));
	j2->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));

	scene->addArticulation(*arti);
	PxArticulationCache* cache = arti->createCache();

	bool ok = true;
	double maxAnchor = 0.0;
	double minY2 = 1e9, maxForceMag = 0.0;
	const PxReal dt = 1.0f / 60.0f;

	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		PxTransform p0, p1, p2;
		PxReal fMag = 0.0f;
		if (!direct)
		{
			arti->copyInternalStateToCache(*cache, PxArticulationCacheFlag::eALL | PxArticulationCacheFlag::eLINK_INCOMING_JOINT_FORCE);
			p0 = root->getGlobalPose();
			p1 = l1->getGlobalPose();
			p2 = l2->getGlobalPose();
			fMag = cache->linkIncomingJointForce[l1->getLinkIndex()].force.magnitude();
			ok &= PxIsFinite(cache->jointPosition[0]) && PxIsFinite(cache->jointVelocity[0]);
		}
		else
		{
			std::vector<PxTransform> poses;
			std::vector<PxReal> jp, jv;
			std::vector<PackedSpatialForce> inF;
			ok &= readArticulationDirect(*cuda, *scene, *arti, poses, jp, jv, inF);
			p0 = poses[root->getLinkIndex()];
			p1 = poses[l1->getLinkIndex()];
			p2 = poses[l2->getLinkIndex()];
			fMag = inF[l1->getLinkIndex()].force.magnitude();
			ok &= PxIsFinite(jp[0]) && PxIsFinite(jv[0]);
		}
		ok &= p0.isFinite() && p1.isFinite() && p2.isFinite();
		const PxReal e01 = ((p0 * PxTransform(PxVec3(0.0f))).p - (p1 * PxTransform(PxVec3(-0.5f, 0.0f, 0.0f))).p).magnitude();
		const PxReal e12 = ((p1 * PxTransform(PxVec3(0.5f, 0.0f, 0.0f))).p - (p2 * PxTransform(PxVec3(-0.5f, 0.0f, 0.0f))).p).magnitude();
		maxAnchor = std::max(maxAnchor, double(PxMax(e01, e12)));
		minY2 = std::min(minY2, double(p2.p.y));
		maxForceMag = std::max(maxForceMag, double(fMag));
	}

	const bool swung = (frames < 30) ? (minY2 < 4.99) : (minY2 < 4.2);
	const bool hasIncoming = (maxForceMag > 0.05);
	const bool pass = ok && (errors.count == err0) && maxAnchor < 5.0e-3 && swung && hasIncoming;
	std::printf("[GPU_ARTI] case=arti_fixed_pendulum direct=%u anchor=%.5f minY2=%.3f inF=%.3f pass=%u\n",
		unsigned(direct), maxAnchor, minY2, maxForceMag, unsigned(pass));

	cache->release();
	arti->release();
	scene->release();
	return pass;
}

// 2. Floating-base 2-link articulation drop + ground contact + sleep/wake
bool testFloatingDropSleep(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, bool sanitizer)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false, PxVec3(0.0f, -9.81f, 0.0f), true));
	if (!scene) return false;

	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*ground);

	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, false);
	arti->setSleepThreshold(0.05f);
	arti->setWakeCounter(0.4f);

	const PxReal dropY = sanitizer ? 0.30f : 0.65f;
	PxArticulationLink* root = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, dropY, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.4f, 0.25f, 0.4f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 2.0f);
	root->setLinearDamping(0.5f);
	root->setAngularDamping(0.5f);

	PxArticulationLink* child = arti->createLink(root, PxTransform(PxVec3(0.8f, dropY, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*child, PxBoxGeometry(0.4f, 0.25f, 0.4f), mat);
	PxRigidBodyExt::updateMassAndInertia(*child, 2.0f);
	child->setLinearDamping(0.5f);
	child->setAngularDamping(0.5f);

	PxArticulationJointReducedCoordinate* j = child->getInboundJoint();
	j->setJointType(PxArticulationJointType::eFIX);
	j->setParentPose(PxTransform(PxVec3(0.4f, 0.0f, 0.0f)));
	j->setChildPose(PxTransform(PxVec3(-0.4f, 0.0f, 0.0f)));

	scene->addArticulation(*arti);

	bool ok = true;
	bool slept = false;
	double minY = 1e9, maxAnchor = 0.0;
	const int settleFrames = sanitizer ? 4 : 140;
	const PxReal dt = 1.0f / 60.0f;

	for (int f = 0; f < settleFrames; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxTransform p0 = root->getGlobalPose();
		const PxTransform p1 = child->getGlobalPose();
		ok &= p0.isFinite() && p1.isFinite();
		minY = std::min(minY, double(PxMin(p0.p.y, p1.p.y)));
		const PxReal e = ((p0 * PxTransform(PxVec3(0.4f, 0.0f, 0.0f))).p - (p1 * PxTransform(PxVec3(-0.4f, 0.0f, 0.0f))).p).magnitude();
		maxAnchor = std::max(maxAnchor, double(e));
		if (arti->isSleeping())
			slept = true;
	}

	// Wake up via cache root velocity and verify it moves again!
	bool wakeMoved = true;
	if (!sanitizer)
	{
		const PxVec3 beforeWake = root->getGlobalPose().p;
		PxArticulationCache* cache = arti->createCache();
		arti->copyInternalStateToCache(*cache, PxArticulationCacheFlag::eROOT_TRANSFORM | PxArticulationCacheFlag::eROOT_VELOCITIES);
		cache->rootLinkData->worldLinVel = PxVec3(2.0f, 3.0f, 0.0f);
		arti->applyCache(*cache, PxArticulationCacheFlag::eROOT_VELOCITIES, true);
		for (int f = 0; f < 10; ++f)
			ok &= stepScene(*scene, dt);
		const PxVec3 afterWake = root->getGlobalPose().p;
		wakeMoved = !arti->isSleeping() && (afterWake - beforeWake).magnitude() > 0.15f;
		cache->release();
	}

	const bool grounded = (minY > 0.20 && root->getGlobalPose().p.y < 1.5f);
	const bool sleepOk = sanitizer ? true : slept;
	const bool pass = ok && (errors.count == err0) && grounded && maxAnchor < 5.0e-3 && sleepOk && wakeMoved;
	std::printf("[GPU_ARTI] case=arti_floating_drop minY=%.3f anchor=%.5f slept=%u wakeMoved=%u pass=%u\n",
		minY, maxAnchor, unsigned(slept), unsigned(wakeMoved), unsigned(pass));

	arti->release();
	ground->release();
	scene->release();
	return pass;
}

// 3. Prismatic joint limits + orthogonal lock
bool testPrismaticLimit(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false));
	if (!scene) return false;

	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, true);

	PxArticulationLink* root = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.3f, 0.3f, 0.3f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);

	PxArticulationLink* slider = arti->createLink(root, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*slider, PxBoxGeometry(0.25f, 0.25f, 0.25f), mat);
	PxRigidBodyExt::updateMassAndInertia(*slider, 1.0f);

	PxArticulationJointReducedCoordinate* j = slider->getInboundJoint();
	j->setJointType(PxArticulationJointType::ePRISMATIC);
	j->setMotion(PxArticulationAxis::eY, PxArticulationMotion::eLIMITED);
	j->setLimitParams(PxArticulationAxis::eY, PxArticulationLimit(-0.5f, 0.4f));
	j->setParentPose(PxTransform(PxIdentity));
	j->setChildPose(PxTransform(PxIdentity));

	scene->addArticulation(*arti);
	PxArticulationCache* cache = arti->createCache();

	bool ok = true;
	double minQ = 1e9, maxQ = -1e9, maxOrtho = 0.0;
	const PxReal dt = 1.0f / 60.0f;

	// First half: gravity pulls slider down onto -0.5 limit.
	for (int f = 0; f < frames / 2; ++f)
	{
		ok &= stepScene(*scene, dt);
		arti->copyInternalStateToCache(*cache, PxArticulationCacheFlag::ePOSITION);
		const PxReal q = cache->jointPosition[0];
		minQ = std::min(minQ, double(q));
		const PxVec3 p = slider->getGlobalPose().p;
		maxOrtho = std::max(maxOrtho, double(PxSqrt(p.x * p.x + p.z * p.z)));
	}
	const double lowStop = cache->jointPosition[0];

	// Second half: drive up past +0.4 limit -> must clamp cleanly at +0.4!
	j->setDriveParams(PxArticulationAxis::eY, PxArticulationDrive(500.0f, 20.0f, 1000.0f, PxArticulationDriveType::eFORCE));
	j->setDriveTarget(PxArticulationAxis::eY, 1.2f);
	for (int f = 0; f < frames / 2; ++f)
	{
		ok &= stepScene(*scene, dt);
		arti->copyInternalStateToCache(*cache, PxArticulationCacheFlag::ePOSITION);
		const PxReal q = cache->jointPosition[0];
		maxQ = std::max(maxQ, double(q));
		const PxVec3 p = slider->getGlobalPose().p;
		maxOrtho = std::max(maxOrtho, double(PxSqrt(p.x * p.x + p.z * p.z)));
	}
	const double highStop = cache->jointPosition[0];

	const bool limitsOk = (frames < 40) ? (minQ >= -0.53 && maxQ <= 0.43) :
		(minQ >= -0.53 && lowStop <= -0.45 && maxQ <= 0.43 && highStop >= 0.35);
	const bool pass = ok && (errors.count == err0) && limitsOk && maxOrtho < 5.0e-3;
	std::printf("[GPU_ARTI] case=arti_prismatic_limit low=%.4f(min=%.4f) high=%.4f(max=%.4f) ortho=%.5f pass=%u\n",
		lowStop, minQ, highStop, maxQ, maxOrtho, unsigned(pass));

	cache->release();
	arti->release();
	scene->release();
	return pass;
}

// 4. Revolute drives (eFORCE + eACCELERATION + maxForce + direct jointForce + eREVOLUTE_UNWRAPPED)
bool testRevoluteDriveForceUnwrapped(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false, PxVec3(0.0f)));
	if (!scene) return false;

	auto makeArm = [&](PxVec3 origin, PxArticulationJointType::Enum jtype, bool limited = false, PxReal lo = 0.0f, PxReal hi = 0.0f)
	{
		PxArticulationReducedCoordinate* a = physics.createArticulationReducedCoordinate();
		a->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		a->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, true);
		PxArticulationLink* r = a->createLink(nullptr, PxTransform(origin));
		PxRigidActorExt::createExclusiveShape(*r, PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
		PxRigidBodyExt::updateMassAndInertia(*r, 1.0f);
		PxArticulationLink* c = a->createLink(r, PxTransform(origin + PxVec3(0.5f, 0.0f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*c, PxBoxGeometry(0.5f, 0.08f, 0.08f), mat);
		PxRigidBodyExt::updateMassAndInertia(*c, 1.0f);
		PxArticulationJointReducedCoordinate* j = c->getInboundJoint();
		j->setJointType(jtype);
		j->setMotion(PxArticulationAxis::eSWING2, limited ? PxArticulationMotion::eLIMITED : PxArticulationMotion::eFREE);
		if (limited)
			j->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(lo, hi));
		j->setParentPose(PxTransform(PxIdentity));
		j->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
		scene->addArticulation(*a);
		return std::pair<PxArticulationReducedCoordinate*, PxArticulationJointReducedCoordinate*>(a, j);
	};

	auto aForce = makeArm(PxVec3(0.0f, 2.0f, 0.0f), PxArticulationJointType::eREVOLUTE);
	aForce.second->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(80.0f, 15.0f, 50.0f, PxArticulationDriveType::eFORCE));
	aForce.second->setDriveTarget(PxArticulationAxis::eSWING2, 0.7f);

	auto aAccel = makeArm(PxVec3(4.0f, 2.0f, 0.0f), PxArticulationJointType::eREVOLUTE);
	aAccel.second->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(80.0f, 15.0f, 50.0f, PxArticulationDriveType::eACCELERATION));
	aAccel.second->setDriveTarget(PxArticulationAxis::eSWING2, -0.6f);

	auto aDirectF = makeArm(PxVec3(8.0f, 2.0f, 0.0f), PxArticulationJointType::eREVOLUTE);
	auto aUnwrap = makeArm(PxVec3(12.0f, 2.0f, 0.0f), PxArticulationJointType::eREVOLUTE_UNWRAPPED, true, -6.0f, 5.0f);
	aUnwrap.second->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(60.0f, 10.0f, 80.0f, PxArticulationDriveType::eFORCE));
	aUnwrap.second->setDriveTarget(PxArticulationAxis::eSWING2, 4.2f);

	PxArticulationCache* cForce = aForce.first->createCache();
	PxArticulationCache* cAccel = aAccel.first->createCache();
	PxArticulationCache* cDirect = aDirectF.first->createCache();
	PxArticulationCache* cUnwrap = aUnwrap.first->createCache();

	cDirect->jointForce[0] = 2.0f;
	aDirectF.first->applyCache(*cDirect, PxArticulationCacheFlag::eFORCE);

	bool ok = true;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
		ok &= stepScene(*scene, dt);

	aForce.first->copyInternalStateToCache(*cForce, PxArticulationCacheFlag::ePOSITION | PxArticulationCacheFlag::eVELOCITY);
	aAccel.first->copyInternalStateToCache(*cAccel, PxArticulationCacheFlag::ePOSITION | PxArticulationCacheFlag::eVELOCITY);
	aDirectF.first->copyInternalStateToCache(*cDirect, PxArticulationCacheFlag::ePOSITION | PxArticulationCacheFlag::eVELOCITY);
	aUnwrap.first->copyInternalStateToCache(*cUnwrap, PxArticulationCacheFlag::ePOSITION | PxArticulationCacheFlag::eVELOCITY);

	const PxReal qF = cForce->jointPosition[0];
	const PxReal qA = cAccel->jointPosition[0];
	const PxReal wD = cDirect->jointVelocity[0];
	const PxReal qU = cUnwrap->jointPosition[0];

	const bool drivesOk = (frames < 40)
		? (qF > 0.01f && qA < -0.01f && wD > 0.05f && qU > 0.01f)
		: (std::abs(qF - 0.7f) < 0.08f && std::abs(qA - (-0.6f)) < 0.08f && wD > 1.0f && qU > 3.5f && qU < 5.05f);
	const bool pass = ok && (errors.count == err0) && drivesOk;
	std::printf("[GPU_ARTI] case=arti_revolute_drive_force qForce=%.3f qAccel=%.3f wDirectF=%.3f qUnwrap=%.3f pass=%u\n",
		qF, qA, wD, qU, unsigned(pass));

	cForce->release(); cAccel->release(); cDirect->release(); cUnwrap->release();
	aForce.first->release(); aAccel.first->release(); aDirectF.first->release(); aUnwrap.first->release();
	scene->release();
	return pass;
}

// 5. Spherical 3-link chain with 3-axis limits under gravity
bool testSphericalChain(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false));
	if (!scene) return false;

	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, true);

	PxArticulationLink* prev = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, 6.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*prev, PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(*prev, 1.0f);

	std::vector<PxArticulationLink*> links = { prev };
	for (int i = 0; i < 3; ++i)
	{
		PxArticulationLink* lk = arti->createLink(prev, PxTransform(PxVec3(0.5f + PxReal(i), 6.0f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*lk, PxBoxGeometry(0.45f, 0.08f, 0.08f), mat);
		PxRigidBodyExt::updateMassAndInertia(*lk, 1.0f);
		PxArticulationJointReducedCoordinate* j = lk->getInboundJoint();
		j->setJointType(PxArticulationJointType::eSPHERICAL);
		j->setParentPose(PxTransform(PxVec3(i == 0 ? 0.0f : 0.5f, 0.0f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
		for (int ax = 0; ax < 3; ++ax)
		{
			j->setMotion(PxArticulationAxis::Enum(ax), PxArticulationMotion::eLIMITED);
			j->setLimitParams(PxArticulationAxis::Enum(ax), PxArticulationLimit(-0.6f, 0.6f));
		}
		links.push_back(lk);
		prev = lk;
	}

	scene->addArticulation(*arti);
	PxArticulationCache* cache = arti->createCache();

	bool ok = true;
	double maxAnchor = 0.0, maxAngle = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		arti->copyInternalStateToCache(*cache, PxArticulationCacheFlag::ePOSITION);
		for (PxU32 d = 0; d < arti->getDofs(); ++d)
			maxAngle = std::max(maxAngle, double(std::abs(cache->jointPosition[d])));
		for (size_t i = 1; i < links.size(); ++i)
		{
			const PxTransform pA = links[i - 1]->getGlobalPose();
			const PxTransform pB = links[i]->getGlobalPose();
			const PxVec3 aA = pA.transform(PxVec3(i == 1 ? 0.0f : 0.5f, 0.0f, 0.0f));
			const PxVec3 aB = pB.transform(PxVec3(-0.5f, 0.0f, 0.0f));
			maxAnchor = std::max(maxAnchor, double((aA - aB).magnitude()));
		}
	}

	const bool pass = ok && (errors.count == err0) && maxAnchor < 8.0e-3 && maxAngle < 0.66;
	std::printf("[GPU_ARTI] case=arti_spherical_chain anchor=%.5f maxAngle=%.3f pass=%u\n",
		maxAnchor, maxAngle, unsigned(pass));

	cache->release();
	arti->release();
	scene->release();
	return pass;
}

// 6. Two-way contact between articulation links and dynamic rigid bodies
bool testArtiRigidContact(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false));
	if (!scene) return false;

	// Hanging pendulum struck by a horizontal rigid sphere
	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, true);
	PxArticulationLink* root = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);

	PxArticulationLink* bob = arti->createLink(root, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*bob, PxBoxGeometry(0.3f, 0.3f, 0.3f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*bob, 2.0f);
	PxArticulationJointReducedCoordinate* j = bob->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
	j->setParentPose(PxTransform(PxIdentity));
	j->setChildPose(PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	scene->addArticulation(*arti);

	const PxReal strikerStartX = (frames < 30) ? -0.70f : -1.2f;
	PxRigidDynamic* striker = PxCreateDynamic(physics, PxTransform(PxVec3(strikerStartX, 2.0f, 0.0f)), PxSphereGeometry(0.35f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*striker, 2.0f);
	striker->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
	striker->setLinearVelocity(PxVec3(4.0f, 0.0f, 0.0f));
	scene->addActor(*striker);

	// Also a box resting on top of the fixed root platform
	PxRigidDynamic* topBox = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 3.55f, 0.0f)), PxBoxGeometry(0.25f, 0.25f, 0.25f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*topBox, 1.0f);
	scene->addActor(*topBox);

	bool ok = true;
	double maxBobX = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		maxBobX = std::max(maxBobX, double(bob->getGlobalPose().p.x));
	}
	const PxReal strikerVx = striker->getLinearVelocity().x;
	const PxReal topBoxY = topBox->getGlobalPose().p.y;

	const bool contactOk = (frames < 30) ? (topBoxY > 3.35f && topBoxY < 3.60f) :
		(maxBobX > 0.25 && strikerVx < 3.0f && topBoxY > 3.35f && topBoxY < 3.60f);
	const bool pass = ok && (errors.count == err0) && contactOk;
	std::printf("[GPU_ARTI] case=arti_rigid_contact maxBobX=%.3f strikerVx=%.3f topBoxY=%.3f pass=%u\n",
		maxBobX, strikerVx, topBoxY, unsigned(pass));

	topBox->release();
	striker->release();
	arti->release();
	scene->release();
	return pass;
}

// 7. Full 18-link, 8-loop Loaded Scissor Lift (Ordinary & Direct GPU API)
bool testScissorLift(PxPhysics& physics, PxMaterial& /*sharedMat*/, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, bool direct, int frames, PxU32 requestedIterations)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, direct, PxVec3(0.0f, -9.81f, 0.0f), false, scissorFilter));
	if (!scene) return false;
	PxMaterial* scissorMat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxMaterial& mat = *scissorMat;

	PxRigidStatic* groundPlane = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*groundPlane);

	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	const PxReal runnerLength = 2.0f;
	const PxReal placementDistance = 1.8f;
	const PxReal cosAng = placementDistance / runnerLength;
	const PxReal angle = PxAcos(cosAng);
	const PxReal sinAng = PxSin(angle);
	const PxQuat leftRot(-angle, PxVec3(1.0f, 0.0f, 0.0f));
	const PxQuat rightRot(angle, PxVec3(1.0f, 0.0f, 0.0f));

	PxArticulationLink* base = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, 0.25f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.5f, 0.25f, 1.5f), mat);
	PxRigidBodyExt::updateMassAndInertia(*base, 3.0f);
	arti->setSolverIterationCounts(requestedIterations);

	PxArticulationLink* leftRoot = arti->createLink(base, PxTransform(PxVec3(0.0f, 0.55f, -0.9f)));
	PxRigidActorExt::createExclusiveShape(*leftRoot, PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(*leftRoot, 1.0f);

	PxArticulationLink* rightRoot = arti->createLink(base, PxTransform(PxVec3(0.0f, 0.55f, 0.9f)));
	PxRigidActorExt::createExclusiveShape(*rightRoot, PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(*rightRoot, 1.0f);

	PxArticulationJointReducedCoordinate* joint = leftRoot->getInboundJoint();
	joint->setJointType(PxArticulationJointType::eFIX);
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, -0.9f)));
	joint->setChildPose(PxTransform(PxVec3(0.0f, -0.05f, 0.0f)));

	PxArticulationJointReducedCoordinate* driveJoint = rightRoot->getInboundJoint();
	driveJoint->setJointType(PxArticulationJointType::ePRISMATIC);
	driveJoint->setMotion(PxArticulationAxis::eZ, PxArticulationMotion::eLIMITED);
	driveJoint->setLimitParams(PxArticulationAxis::eZ, PxArticulationLimit(-1.4f, 0.2f));
	driveJoint->setDriveParams(PxArticulationAxis::eZ, PxArticulationDrive(100000.0f, 0.0f, PX_MAX_F32));
	driveJoint->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, 0.9f)));
	driveJoint->setChildPose(PxTransform(PxVec3(0.0f, -0.05f, 0.0f)));

	std::vector<PxD6Joint*> loopJoints;
	const PxU32 linkHeight = 3;
	PxArticulationLink* currLeft = leftRoot;
	PxArticulationLink* currRight = rightRoot;
	PxQuat rightParentRot(PxIdentity), leftParentRot(PxIdentity);
	for (PxU32 i = 0; i < linkHeight; ++i)
	{
		const PxVec3 pos(0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
		PxArticulationLink* leftLink = arti->createLink(currLeft, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), leftRot));
		PxRigidActorExt::createExclusiveShape(*leftLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*leftLink, 1.0f);
		const PxVec3 leftAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), -0.9f);
		joint = leftLink->getInboundJoint();
		joint->setParentPose(PxTransform(currLeft->getGlobalPose().transformInv(leftAnchor), leftParentRot));
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), rightRot));
		joint->setJointType(PxArticulationJointType::eREVOLUTE);
		joint->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		joint->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-PxPi, angle));
		leftParentRot = leftRot;

		PxArticulationLink* rightLink = arti->createLink(currRight, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), rightRot));
		PxRigidActorExt::createExclusiveShape(*rightLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*rightLink, 1.0f);
		const PxVec3 rightAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), 0.9f);
		joint = rightLink->getInboundJoint();
		joint->setJointType(PxArticulationJointType::eREVOLUTE);
		joint->setParentPose(PxTransform(currRight->getGlobalPose().transformInv(rightAnchor), rightParentRot));
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), leftRot));
		joint->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		joint->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-angle, PxPi));
		rightParentRot = rightRot;

		PxD6Joint* d6 = PxD6JointCreate(physics, leftLink, PxTransform(PxIdentity), rightLink, PxTransform(PxIdentity));
		d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
		d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
		d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
		loopJoints.push_back(d6);

		currLeft = rightLink;
		currRight = leftLink;
	}

	PxArticulationLink* leftTop = arti->createLink(currLeft, currLeft->getGlobalPose().transform(PxTransform(PxVec3(-0.5f, 0.0f, -1.0f), leftParentRot)));
	PxRigidActorExt::createExclusiveShape(*leftTop, PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(*leftTop, 1.0f);

	PxArticulationLink* rightTop = arti->createLink(currRight, currRight->getGlobalPose().transform(PxTransform(PxVec3(-0.5f, 0.0f, 1.0f), rightParentRot)));
	PxRigidActorExt::createExclusiveShape(*rightTop, PxCapsuleGeometry(0.05f, 0.8f), mat);
	PxRigidBodyExt::updateMassAndInertia(*rightTop, 1.0f);

	joint = leftTop->getInboundJoint();
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), currLeft->getGlobalPose().q.getConjugate()));
	joint->setChildPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f), leftTop->getGlobalPose().q.getConjugate()));
	joint->setJointType(PxArticulationJointType::eREVOLUTE);
	joint->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);

	joint = rightTop->getInboundJoint();
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), currRight->getGlobalPose().q.getConjugate()));
	joint->setChildPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f), rightTop->getGlobalPose().q.getConjugate()));
	joint->setJointType(PxArticulationJointType::eREVOLUTE);
	joint->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);

	currLeft = leftRoot;
	currRight = rightRoot;
	rightParentRot = PxQuat(PxIdentity);
	leftParentRot = PxQuat(PxIdentity);
	for (PxU32 i = 0; i < linkHeight; ++i)
	{
		const PxVec3 pos(-0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
		PxArticulationLink* leftLink = arti->createLink(currLeft, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), leftRot));
		PxRigidActorExt::createExclusiveShape(*leftLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*leftLink, 1.0f);
		const PxVec3 leftAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), -0.9f);
		joint = leftLink->getInboundJoint();
		joint->setJointType(PxArticulationJointType::eREVOLUTE);
		joint->setParentPose(PxTransform(currLeft->getGlobalPose().transformInv(leftAnchor), leftParentRot));
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), rightRot));
		joint->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		joint->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-PxPi, angle));
		leftParentRot = leftRot;

		PxArticulationLink* rightLink = arti->createLink(currRight, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), rightRot));
		PxRigidActorExt::createExclusiveShape(*rightLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*rightLink, 1.0f);
		const PxVec3 rightAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), 0.9f);
		joint = rightLink->getInboundJoint();
		joint->setParentPose(PxTransform(currRight->getGlobalPose().transformInv(rightAnchor), rightParentRot));
		joint->setJointType(PxArticulationJointType::eREVOLUTE);
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), leftRot));
		joint->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		joint->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-angle, PxPi));
		rightParentRot = rightRot;

		PxD6Joint* d6 = PxD6JointCreate(physics, leftLink, PxTransform(PxIdentity), rightLink, PxTransform(PxIdentity));
		d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
		d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
		d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
		loopJoints.push_back(d6);

		currLeft = rightLink;
		currRight = leftLink;
	}

	PxD6Joint* d6L = PxD6JointCreate(physics, currLeft, PxTransform(PxVec3(0.0f, 0.0f, -1.0f)), leftTop, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	d6L->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	d6L->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
	d6L->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
	loopJoints.push_back(d6L);

	PxD6Joint* d6R = PxD6JointCreate(physics, currRight, PxTransform(PxVec3(0.0f, 0.0f, 1.0f)), rightTop, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	d6R->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	d6R->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
	d6R->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
	loopJoints.push_back(d6R);

	const PxTransform topPose(PxVec3(0.0f, leftTop->getGlobalPose().p.y + 0.15f, 0.0f));
	PxArticulationLink* top = arti->createLink(leftTop, topPose);
	PxRigidActorExt::createExclusiveShape(*top, PxBoxGeometry(0.5f, 0.1f, 1.5f), mat);
	PxRigidBodyExt::updateMassAndInertia(*top, 1.0f);
	joint = top->getInboundJoint();
	joint->setJointType(PxArticulationJointType::eFIX);
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
	joint->setChildPose(PxTransform(PxVec3(0.0f, -0.15f, -0.9f)));

	scene->addArticulation(*arti);
	for (PxU32 i = 0; i < arti->getNbLinks(); ++i)
	{
		PxArticulationLink* lk = nullptr;
		arti->getLinks(&lk, 1, i);
		lk->setLinearDamping(0.2f);
		lk->setAngularDamping(0.2f);
		lk->setMaxAngularVelocity(20.0f);
		lk->setMaxLinearVelocity(100.0f);
		if (lk != top)
		{
			for (PxU32 s = 0; s < lk->getNbShapes(); ++s)
			{
				PxShape* sh = nullptr;
				lk->getShapes(&sh, 1, s);
				sh->setSimulationFilterData(PxFilterData(0, 0, 1, 0));
			}
		}
	}

	std::vector<PxRigidDynamic*> boxes;
	const PxVec3 boxPos[8] = {
		PxVec3(-0.25f, 5.0f, 0.5f), PxVec3(0.25f, 5.0f, 0.5f),
		PxVec3(-0.25f, 4.5f, 0.5f), PxVec3(0.25f, 4.5f, 0.5f),
		PxVec3(-0.25f, 5.0f, 0.0f), PxVec3(0.25f, 5.0f, 0.0f),
		PxVec3(-0.25f, 4.5f, 0.0f), PxVec3(0.25f, 4.5f, 0.0f)
	};
	for (int i = 0; i < 8; ++i)
	{
		PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(boxPos[i]));
		PxShape* sh = PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.25f, 0.25f, 0.25f), mat);
		sh->setContactOffset(0.2f);
		PxRigidBodyExt::updateMassAndInertia(*b, 0.5f);
		scene->addActor(*b);
		boxes.push_back(b);
	}

	const PxReal initTopY = topPose.p.y;
	bool ok = true;
	const PxReal dt = 1.0f / 60.0f;
	PxReal driveTarget = 0.0f;
	double maxTopY = initTopY, maxBaseTilt = 0.0, maxBaseY = 0.0;
	const PxU32 baseIdx = base->getLinkIndex();
	const PxU32 topIdx = top->getLinkIndex();

	CUdeviceptr dArtiIdx = 0, dDrive = 0;
	CUdeviceptr dCargoIdx = 0, dCargoPoses = 0;
	std::vector<PxTransform> cargo(boxes.size());
	std::vector<PxRigidDynamicGPUIndex> cargoIndices(boxes.size());
	const PxU32 nbDofs = arti->getDofs();
	std::vector<PxReal> driveBuf(nbDofs, 0.0f);
	if (direct)
	{
		ok &= stepScene(*scene, dt);
		auto* cu = cuda->getCudaContext();
		const PxArticulationGPUIndex gIdx = arti->getGPUIndex();
		for (size_t i = 0; i < boxes.size(); ++i)
			cargoIndices[i] = boxes[i]->getGPUIndex();
		PxScopedCudaLock lock(*cuda);
		ok = ok && cu->memAlloc(&dCargoIdx, cargoIndices.size() * sizeof(PxRigidDynamicGPUIndex)) == 0;
		ok = ok && cu->memAlloc(&dCargoPoses, cargo.size() * sizeof(PxTransform)) == 0;
		ok = ok && cu->memcpyHtoD(dCargoIdx, cargoIndices.data(), cargoIndices.size() * sizeof(PxRigidDynamicGPUIndex)) == 0;
		ok = ok && cu->memAlloc(&dArtiIdx, sizeof(PxArticulationGPUIndex)) == 0;
		ok = ok && cu->memAlloc(&dDrive, nbDofs * sizeof(PxReal)) == 0;
		ok = ok && cu->memcpyHtoD(dArtiIdx, &gIdx, sizeof(PxArticulationGPUIndex)) == 0;
		ok = ok && cu->memcpyHtoD(dDrive, driveBuf.data(), nbDofs * sizeof(PxReal)) == 0;
		ok = ok && cu->streamSynchronize(0) == 0;
	}

	// Find DOF index of driveJoint (rightRoot) without calling copyInternalStateToCache (Direct GPU API safe).
	PxU32 driveDofOffset = 0u;
	{
		PxU32 off = 0u;
		for (PxU32 l = 1; l < arti->getNbLinks(); ++l)
		{
			PxArticulationLink* lk = nullptr;
			for (PxU32 k = 0; k < arti->getNbLinks(); ++k)
			{
				PxArticulationLink* tmp = nullptr;
				arti->getLinks(&tmp, 1, k);
				if (tmp->getLinkIndex() == l) { lk = tmp; break; }
			}
			if (lk == rightRoot) { driveDofOffset = off; break; }
			if (lk) off += lk->getInboundJointDof();
		}
	}

	double maxTopTilt = 0.0, maxLoopErr = 0.0, minCargoY = 1e9;
	// A rising platform can mask loss of support in the world-space height.
	// These are center coordinates in the platform frame, not a box-box distance.
	PxReal minCargoLocalY = PX_MAX_F32, maxCargoLocalX = 0.f;
	int lowFrame = 0;
	int completed = 0;
	const bool route = scene->getSolverType() == PxSolverType::eAVBD &&
		scene->getFlags().isSet(PxSceneFlag::eENABLE_GPU_DYNAMICS) &&
		scene->getFlags().isSet(PxSceneFlag::eENABLE_DIRECT_GPU_API) == direct;
	for (int f = 0; ok && f < frames; ++f)
	{
		driveTarget = PxMax(-1.2f, driveTarget - dt * 0.25f);
		if (!direct)
		{
			driveJoint->setDriveTarget(PxArticulationAxis::eZ, driveTarget);
		}
		else
		{
			driveBuf[driveDofOffset] = driveTarget;
			auto* cu = cuda->getCudaContext();
			{
				PxScopedCudaLock lock(*cuda);
				cu->memcpyHtoD(dDrive, driveBuf.data(), nbDofs * sizeof(PxReal));
				cu->streamSynchronize(0);
			}
			ok &= scene->getDirectGPUAPI().setArticulationData(
				reinterpret_cast<const void*>(dDrive),
				reinterpret_cast<const PxArticulationGPUIndex*>(dArtiIdx),
				PxArticulationGPUAPIWriteType::eJOINT_TARGET_POSITION, 1u);
		}

		ok &= stepScene(*scene, dt);

		PxTransform pBase, pTop;
		std::vector<PxTransform> poses;
		if (!direct)
		{
			pBase = base->getGlobalPose();
			pTop = top->getGlobalPose();
			for (size_t i = 0; i < boxes.size(); ++i)
				cargo[i] = boxes[i]->getGlobalPose();
		}
		else
		{
			std::vector<PxReal> jp, jv;
			std::vector<PackedSpatialForce> inF;
			ok &= readArticulationDirect(*cuda, *scene, *arti, poses, jp, jv, inF);
			ok &= scene->getDirectGPUAPI().getRigidDynamicData(reinterpret_cast<void*>(dCargoPoses),
				reinterpret_cast<const PxRigidDynamicGPUIndex*>(dCargoIdx),
				PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, PxU32(boxes.size()));
			if (!ok) break;
			PxScopedCudaLock lock(*cuda);
			ok &= cuda->getCudaContext()->memcpyDtoH(cargo.data(), dCargoPoses, cargo.size() * sizeof(PxTransform)) == 0;
			if (!ok) break;
			pBase = poses[baseIdx];
			pTop = poses[topIdx];
		}
		for (const auto& pose : cargo)
		{
			ok &= pose.isFinite();
			minCargoY = std::min(minCargoY, double(pose.p.y));
			const PxVec3 local = pTop.transformInv(pose.p);
			if (local.y < minCargoLocalY)
			{
				minCargoLocalY = local.y;
				lowFrame = f + 1;
			}
			maxCargoLocalX = PxMax(maxCargoLocalX, PxAbs(local.x));
		}
		for (auto* lj : loopJoints)
		{
			PxRigidActor *a0 = nullptr, *a1 = nullptr;
			lj->getActors(a0, a1);
			if (!a0 || !a1) { ok = false; break; }
			const PxTransform t0 = direct ? poses[static_cast<PxArticulationLink*>(a0)->getLinkIndex()] : a0->getGlobalPose();
			const PxTransform t1 = direct ? poses[static_cast<PxArticulationLink*>(a1)->getLinkIndex()] : a1->getGlobalPose();
			const PxVec3 w0 = t0.transform(lj->getLocalPose(PxJointActorIndex::eACTOR0).p);
			const PxVec3 w1 = t1.transform(lj->getLocalPose(PxJointActorIndex::eACTOR1).p);
			ok &= w0.isFinite() && w1.isFinite();
			maxLoopErr = std::max(maxLoopErr, double((w0 - w1).magnitude()));
		}
		ok &= pBase.isFinite() && pTop.isFinite();
		if (!ok) break;
		maxTopY = std::max(maxTopY, double(pTop.p.y));
		maxBaseY = std::max(maxBaseY, double(pBase.p.y));
		const PxVec3 up = pBase.q.rotate(PxVec3(0.0f, 1.0f, 0.0f));
		const double bTilt = std::acos(PxClamp(up.y, -1.0f, 1.0f)) * 57.29578;
		const PxVec3 tUp = pTop.q.rotate(PxVec3(0.0f, 1.0f, 0.0f));
		const double tTilt = std::acos(PxClamp(tUp.y, -1.0f, 1.0f)) * 57.29578;
		maxBaseTilt = std::max(maxBaseTilt, bTilt);
		maxTopTilt = std::max(maxTopTilt, tTilt);
		++completed;
	}

	if (direct)
	{
		auto* cu = cuda->getCudaContext();
		PxScopedCudaLock lock(*cuda);
		if (dArtiIdx) cu->memFree(dArtiIdx);
		if (dDrive) cu->memFree(dDrive);
		if (dCargoIdx) cu->memFree(dCargoIdx);
		if (dCargoPoses) cu->memFree(dCargoPoses);
	}

	const bool lifted = (frames < 16) ? (maxTopY >= initTopY - 1.0e-3)
		: (maxTopY > initTopY + ((frames >= 60) ? 0.35 : 0.01));
	// A box falling off the rising platform can still be above the world-height cutoff.
	const bool cargoSupported = minCargoY > 3.8 && minCargoLocalY > 0.f;
	const bool baseStable = (maxBaseY < 0.45 && maxBaseTilt < 5.0 && maxTopTilt < 10.0 && maxLoopErr < 5.0e-3 && cargoSupported);
	// A detached mechanism or a failed GPU read is never a coverage success.
	const bool safe = route && ok && errors.count == err0 && maxLoopErr < runnerLength &&
		maxBaseY < initTopY && maxTopY < initTopY + 2.0 * linkHeight * runnerLength;
	const bool covered = completed == frames && loopJoints.size() == 8 && cargo.size() == 8 && lifted;
	const bool pass = safe && covered && baseStable;
	std::printf("[GPU_ARTI] case=arti_scissor_lift direct=%u frames=%d requestedIterations=%u initTopY=%.3f maxTopY=%.3f maxBaseY=%.3f baseTiltDeg=%.2f topTiltDeg=%.2f loopErr=%.7f minCargoY=%.7f minCargoLocalY=%.7f lowFrame=%d maxCargoLocalX=%.7f safe=%u covered=%u completed=%d pass=%u\n",
		unsigned(direct), frames, unsigned(requestedIterations), initTopY, maxTopY, maxBaseY, maxBaseTilt, maxTopTilt, maxLoopErr, minCargoY,
		double(minCargoLocalY), lowFrame, double(maxCargoLocalX), unsigned(safe), unsigned(covered), completed, unsigned(pass));

	for (auto* b : boxes) b->release();
	for (auto* j : loopJoints) j->release();
	arti->release();
	groundPlane->release();
	scissorMat->release();
	scene->release();
	return pass;
}

// 8. Self-collision between links of the same articulation
bool testSelfCollision(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false));
	if (!scene) return false;

	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, false);

	// Large fixed base block at (0, 2, 0), half-extents (0.6, 0.5, 0.6)
	PxArticulationLink* root = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.6f, 0.5f, 0.6f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 2.0f);

	// Link 1: horizontal offset arm sticking out to x = 1.0, y = 3.0 (fixed to root)
	PxArticulationLink* arm = arti->createLink(root, PxTransform(PxVec3(1.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*arm, PxBoxGeometry(0.1f, 0.1f, 0.1f), mat);
	PxRigidBodyExt::updateMassAndInertia(*arm, 1.0f);
	PxArticulationJointReducedCoordinate* j1 = arm->getInboundJoint();
	j1->setJointType(PxArticulationJointType::eFIX);
	j1->setParentPose(PxTransform(PxVec3(1.0f, 1.0f, 0.0f)));
	j1->setChildPose(PxTransform(PxIdentity));

	// Link 2: pendulum hanging from arm, starts angled out and swings inward to hit root!
	PxArticulationLink* striker = arti->createLink(arm, PxTransform(PxVec3(1.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*striker, PxBoxGeometry(0.3f, 0.3f, 0.3f), mat);
	PxRigidBodyExt::updateMassAndInertia(*striker, 1.0f);
	PxArticulationJointReducedCoordinate* j2 = striker->getInboundJoint();
	j2->setJointType(PxArticulationJointType::eREVOLUTE);
	j2->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
	j2->setParentPose(PxTransform(PxIdentity));
	j2->setChildPose(PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	// Drive striker toward -X into the root block (root right face is at x = 0.6, striker halfX = 0.3 -> center must stay >= 0.85)
	j2->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(80.0f, 5.0f, 200.0f, PxArticulationDriveType::eFORCE));
	j2->setDriveTarget(PxArticulationAxis::eSWING2, -0.8f);

	scene->addArticulation(*arti);

	bool ok = true;
	double minX = 1e9;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxTransform p = striker->getGlobalPose();
		ok &= p.isFinite();
		minX = std::min(minX, double(p.p.x));
	}

	// Without self-collision, target -0.8 rad puts striker.x = 1.0 - sin(0.8) = 0.28.
	// With self-collision against root (x=0.6) + striker halfX=0.3, striker.x stops near ~0.90!
	const bool stopped = (minX > 0.78);
	const bool pass = ok && (errors.count == err0) && stopped;
	std::printf("[GPU_ARTI] case=arti_self_collision minStrikerX=%.3f pass=%u\n", minX, unsigned(pass));

	arti->release();
	scene->release();
	return pass;
}

// 9. Mixed scene: articulation + rigid stack + Mode C D6 joint coexisting cleanly
bool testMixedScene(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false));
	if (!scene) return false;

	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*ground);

	// 1) Fixed pendulum articulation at x=0
	PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, true);
	PxArticulationLink* root = arti->createLink(nullptr, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);
	PxArticulationLink* pend = arti->createLink(root, PxTransform(PxVec3(0.5f, 4.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*pend, PxBoxGeometry(0.5f, 0.08f, 0.08f), mat);
	PxRigidBodyExt::updateMassAndInertia(*pend, 1.0f);
	PxArticulationJointReducedCoordinate* aj = pend->getInboundJoint();
	aj->setJointType(PxArticulationJointType::eREVOLUTE);
	aj->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
	aj->setParentPose(PxTransform(PxIdentity));
	aj->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	scene->addArticulation(*arti);

	// 2) Free rigid stack of 3 boxes at x=5
	std::vector<PxRigidDynamic*> stack;
	for (int i = 0; i < 3; ++i)
	{
		PxRigidDynamic* b = PxCreateDynamic(physics, PxTransform(PxVec3(5.0f, 0.5f + PxReal(i) * 1.0f, 0.0f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f);
		scene->addActor(*b);
		stack.push_back(b);
	}

	// 3) Mode C D6 hinge joint with world at x=-5
	PxRigidDynamic* hinged = PxCreateDynamic(physics, PxTransform(PxVec3(-4.5f, 4.0f, 0.0f)), PxBoxGeometry(0.5f, 0.1f, 0.1f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*hinged, 1.0f);
	scene->addActor(*hinged);
	PxD6Joint* d6 = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(-5.0f, 4.0f, 0.0f)), hinged, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);

	bool ok = true;
	const PxReal dt = 1.0f / 60.0f;
	PxReal minPendY = PX_MAX_F32, minHingeY = PX_MAX_F32;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxTransform a = pend->getGlobalPose(), b = hinged->getGlobalPose();
		ok &= a.isFinite() && b.isFinite();
		minPendY = PxMin(minPendY, a.p.y);
		minHingeY = PxMin(minHingeY, b.p.y);
	}

	const PxReal topStackY = stack.back()->getGlobalPose().p.y;
	const PxReal d6Anchor = (hinged->getGlobalPose().transform(PxVec3(-0.5f, 0.0f, 0.0f)) - PxVec3(-5.0f, 4.0f, 0.0f)).magnitude();
	const PxReal artiAnchor = (pend->getGlobalPose().transform(PxVec3(-0.5f, 0.0f, 0.0f)) - PxVec3(0.0f, 4.0f, 0.0f)).magnitude();

	const bool moved = frames < 20 || (minPendY < 3.9f && minHingeY < 3.9f);
	const bool pass = ok && (errors.count == err0) &&
		topStackY > 2.3f && topStackY < 2.7f &&
		d6Anchor < 5.0e-3f && artiAnchor < 5.0e-3f && moved;
	std::printf("[GPU_ARTI] case=arti_mixed_scene stackY=%.3f d6Err=%.5f artiErr=%.5f minPendY=%.5f minHingeY=%.5f pass=%u\n",
		topStackY, d6Anchor, artiAnchor, minPendY, minHingeY, unsigned(pass));

	d6->release();
	hinged->release();
	for (auto* b : stack) b->release();
	arti->release();
	ground->release();
	scene->release();
	return pass;
}

// More than one warp of scalar loop axes. An omitted point lock lets its
// slider fall under gravity, even if every other joint stays closed.
bool testLoopBatches(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false));
	if (!scene) return false;
	auto* tree = physics.createArticulationReducedCoordinate();
	tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	auto* root = tree->createLink(nullptr, PxTransform(PxIdentity));
	PxRigidActorExt::createExclusiveShape(*root, PxSphereGeometry(0.1f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*root, 1.f);
	std::vector<PxD6Joint*> locks;
	std::vector<PxArticulationLink*> sliders;
	for (int i = 1; i <= 12; ++i)
	{
		const PxTransform offset(PxVec3(0.5f * i, 0.f, 0.f));
		auto* link = tree->createLink(root, offset);
		PxRigidActorExt::createExclusiveShape(*link, PxSphereGeometry(0.1f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*link, 1.f);
		auto* joint = link->getInboundJoint();
		joint->setJointType(PxArticulationJointType::ePRISMATIC);
		joint->setMotion(PxArticulationAxis::eY, PxArticulationMotion::eFREE);
		joint->setParentPose(offset);
		joint->setChildPose(PxTransform(PxIdentity));
		auto* lock = PxD6JointCreate(physics, root, offset, link, PxTransform(PxIdentity));
		for (auto axis : {PxD6Axis::eTWIST, PxD6Axis::eSWING1, PxD6Axis::eSWING2})
			lock->setMotion(axis, PxD6Motion::eFREE);
		locks.push_back(lock);
		sliders.push_back(link);
	}
	scene->addArticulation(*tree);
	bool ok = true;
	PxReal error = 0.f;
	for (int f = 0; f < frames && ok; ++f)
	{
		ok &= stepScene(*scene, 1.f / 60.f);
		for (auto* link : sliders)
		{
			const PxTransform pose = link->getGlobalPose();
			ok &= pose.isFinite();
			error = PxMax(error, PxAbs(pose.p.y));
		}
	}
	const bool pass = ok && errors.count == err0 && error < 5.e-3f;
	std::printf("[GPU_ARTI] case=arti_loop_batches locks=%u error=%.7f pass=%u\n",
		unsigned(locks.size()), double(error), unsigned(pass));
	for (auto* lock : locks) lock->release();
	tree->release();
	scene->release();
	return pass;
}

// A spatial tendon parallel to a free prismatic axis must do work. A revolute
// joint with a line of action through its pivot cannot distinguish a missing row.
bool testSpatialTendon(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	Errors& errors)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeDesc(physics, disp, cuda, false, PxVec3(0.0f)));
	if (!scene) return false;

	PxRigidDynamic* sentinel = PxCreateDynamic(physics, PxTransform(PxVec3(-4.0f, 3.0f, 0.0f)), PxSphereGeometry(0.3f), mat, 1.0f);
	sentinel->setLinearVelocity(PxVec3(0.0f, 1.0f, 0.0f));
	scene->addActor(*sentinel);
	auto* freeTree = physics.createArticulationReducedCoordinate();
	auto* freeRoot = freeTree->createLink(nullptr, PxTransform(PxVec3(0.f, 3.f, 0.f)));
	PxRigidActorExt::createExclusiveShape(*freeRoot, PxSphereGeometry(0.2f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*freeRoot, 1.f);
	scene->addArticulation(*freeTree);
	const PxReal dt = 1.0f / 60.0f;
	bool ok = stepScene(*scene, dt);
	PxReal displacement[2] = {};
	for (int loaded = 0; loaded < 2; ++loaded)
	{
		PxArticulationReducedCoordinate* arti = physics.createArticulationReducedCoordinate();
		arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		auto* root = arti->createLink(nullptr, PxTransform(PxIdentity));
		auto* child = arti->createLink(root, PxTransform(PxVec3(0.8f, 0.0f, 0.0f)));
		for (auto* link : {root, child})
		{
			PxRigidActorExt::createExclusiveShape(*link, PxBoxGeometry(0.1f, 0.1f, 0.1f), mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*link, 1.0f);
		}
		auto* joint = child->getInboundJoint();
		joint->setJointType(PxArticulationJointType::ePRISMATIC);
		joint->setMotion(PxArticulationAxis::eX, PxArticulationMotion::eFREE);
		joint->setParentPose(PxTransform(PxIdentity));
		joint->setChildPose(PxTransform(PxVec3(-0.8f, 0.0f, 0.0f)));
		auto* tendon = arti->createSpatialTendon();
		tendon->setStiffness(loaded ? 100.0f : 0.0f);
		tendon->setDamping(10.0f);
		auto* a = tendon->createAttachment(nullptr, 1.f, PxVec3(0.f), root);
		tendon->createAttachment(a, 1.f, PxVec3(0.f), child)->setRestLength(0.6f);
		scene->addArticulation(*arti);
		for (int i = 0; i < 12; ++i)
		{
			ok &= stepScene(*scene, dt);
			ok &= child->getGlobalPose().isFinite();
		}
		displacement[loaded] = 0.8f - child->getGlobalPose().p.x;
		scene->removeArticulation(*arti);
		arti->release();
		ok &= stepScene(*scene, dt);
	}
	const PxReal drift = PxMax((sentinel->getGlobalPose().p - PxVec3(-4.f, 3.f + 27.f * dt, 0.f)).magnitude(),
		(freeRoot->getGlobalPose().p - PxVec3(0.f, 3.f, 0.f)).magnitude());
	freeTree->release();
	const bool pass = ok && errors.count == err0 && drift < 1.e-4f && PxAbs(displacement[0]) < 1.e-5f &&
		displacement[1] > 0.10f && displacement[1] < 0.25f;
	std::printf("[GPU_ARTI] case=arti_spatial_tendon control=%.6f contraction=%.6f drift=%.2e pass=%u\n",
		double(displacement[0]), double(displacement[1]), double(drift), unsigned(pass));
	sentinel->release();
	scene->release();
	return pass;
}

} // namespace

int main(int argc, char** argv)
{
	PxU32 liftIterations = 32; // Retain the official articulation example's request.
	if (argc == 5 && std::strcmp(argv[1], "--case") == 0 && std::strcmp(argv[3], "--iterations") == 0 &&
		(!std::strcmp(argv[2], "arti_scissor_lift") || !std::strcmp(argv[2], "arti_scissor_long")))
	{
		char* end = NULL;
		const unsigned long n = std::strtoul(argv[4], &end, 10);
		if (*argv[4] < '0' || *argv[4] > '9' || *end || !n || n > 128) return 2;
		liftIterations = PxU32(n);
		argc = 3;
	}
	if (argc != 1 && !(argc == 2 && std::strcmp(argv[1], "--sanitizer") == 0) &&
		!(argc == 3 && std::strcmp(argv[1], "--case") == 0))
	{
		std::fprintf(stderr, "Expected --sanitizer or --case NAME.\n");
		return 2;
	}
	const bool sanitizer = (argc > 1 && std::strcmp(argv[1], "--sanitizer") == 0);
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
	PxMaterial* mat = physics->createMaterial(0.5f, 0.5f, 0.0f);

	int passed = 0, total = 0;
	auto want = [&](const char* name) { return !singleCase || std::strcmp(singleCase, name) == 0; };
	auto runOne = [&](const char* name, bool res)
	{
		++total;
		if (res) ++passed;
		else std::fprintf(stderr, "FAIL: %s\n", name);
	};

	const int fShort = sanitizer ? 4 : 60;
	const int fMed = sanitizer ? 4 : 90;
	const bool longLift = singleCase && std::strcmp(singleCase, "arti_scissor_long") == 0;
	const int fLift = longLift ? 600 : (sanitizer ? 4 : 120);

	if (want("arti_fixed_pendulum"))
	{
		runOne("arti_fixed_pendulum_ord", testFixedPendulum(*physics, *mat, disp, cuda, errors, false, fShort));
		runOne("arti_fixed_pendulum_direct", testFixedPendulum(*physics, *mat, disp, cuda, errors, true, fShort));
	}
	if (want("arti_floating_drop"))
		runOne("arti_floating_drop", testFloatingDropSleep(*physics, *mat, disp, cuda, errors, sanitizer));
	if (want("arti_prismatic_limit"))
		runOne("arti_prismatic_limit", testPrismaticLimit(*physics, *mat, disp, cuda, errors, fMed));
	if (want("arti_revolute_drive_force"))
		runOne("arti_revolute_drive_force", testRevoluteDriveForceUnwrapped(*physics, *mat, disp, cuda, errors, fMed));
	if (want("arti_spherical_chain"))
		runOne("arti_spherical_chain", testSphericalChain(*physics, *mat, disp, cuda, errors, fShort));
	if (want("arti_rigid_contact"))
		runOne("arti_rigid_contact", testArtiRigidContact(*physics, *mat, disp, cuda, errors, fShort));
	if (longLift || want("arti_scissor_lift"))
	{
		runOne("arti_scissor_lift_ord", testScissorLift(*physics, *mat, disp, cuda, errors, false, fLift, liftIterations));
		runOne("arti_scissor_lift_direct", testScissorLift(*physics, *mat, disp, cuda, errors, true, fLift, liftIterations));
	}
	if (want("arti_self_collision"))
		runOne("arti_self_collision", testSelfCollision(*physics, *mat, disp, cuda, errors, fShort));
	if (want("arti_mixed_scene"))
		runOne("arti_mixed_scene", testMixedScene(*physics, *mat, disp, cuda, errors, fShort));
	if (want("arti_loop_batches"))
		runOne("arti_loop_batches", testLoopBatches(*physics, *mat, disp, cuda, errors, fShort));
	if (want("arti_spatial_tendon"))
		runOne("arti_spatial_tendon", testSpatialTendon(*physics, *mat, disp, cuda, errors));

	std::printf("[GPU_ARTI_SUMMARY] passed=%d total=%d\n", passed, total);

	mat->release();
	disp->release();
	physics->release();
	cuda->release();
	foundation->release();
	if (!total)
		std::fprintf(stderr, "No matching articulation case.\n");
	return (total > 0 && passed == total) ? 0 : 1;
}
