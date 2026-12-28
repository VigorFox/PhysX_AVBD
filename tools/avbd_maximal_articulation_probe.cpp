// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxPhysicsAPI.h"
#include "PxDirectGPUAPI.h"
#include "extensions/PxMaximalArticulation.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "cooking/PxCooking.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct Backend
{
	const char* name;
	PxSolverType::Enum solver;
	bool gpu;
};

static const Backend kAllBackends[6] = {
	{ "CPU_PGS",  PxSolverType::ePGS,  false },
	{ "CPU_TGS",  PxSolverType::eTGS,  false },
	{ "CPU_AVBD", PxSolverType::eAVBD, false },
	{ "GPU_PGS",  PxSolverType::ePGS,  true  },
	{ "GPU_TGS",  PxSolverType::eTGS,  true  },
	{ "GPU_AVBD", PxSolverType::eAVBD, true  }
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

PxSceneDesc makeSceneDesc(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	const Backend& backend, bool directGpu = false,
	PxVec3 gravity = PxVec3(0.0f, -9.81f, 0.0f), bool enableSleep = false,
	PxSimulationFilterShader shader = PxDefaultSimulationFilterShader)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = gravity;
	desc.cpuDispatcher = disp;
	desc.filterShader = shader;
	desc.solverType = backend.solver;
	if (!enableSleep)
		desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
	if (backend.gpu)
	{
		desc.cudaContextManager = cuda;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
		if (directGpu)
			desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
		desc.gpuDynamicsConfig.maxRigidContactCount = 512 * 1024;
		desc.gpuDynamicsConfig.maxRigidPatchCount = 128 * 1024;
	}
	return desc;
}

bool stepScene(PxScene& scene, PxReal dt)
{
	scene.simulate(dt);
	PxU32 err = 0;
	return scene.fetchResults(true, &err) && err == 0u;
}

double jointAnchorErr(const PxMaximalArticulationJoint& j)
{
	const PxTransform w0 = j.getParentLink().getGlobalPose() * j.getParentPose();
	const PxTransform w1 = j.getChildLink().getGlobalPose() * j.getChildPose();
	return double((w0.p - w1.p).magnitude());
}

// 1. Fixed-base revolute pendulum (Z axis permuted onto twist), FK cache round-trip, incoming joint force
bool testFixedPendulum(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend));
	if (!scene) return false;

	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* root = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(root->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(root->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* bob = arti->createLink(root, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(bob->getRigidDynamic(), PxBoxGeometry(0.1f, 0.5f, 0.1f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(bob->getRigidDynamic(), 2.0f);

	PxMaximalArticulationJoint* j = bob->getInboundJoint();
	j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	j->setParentPose(PxTransform(PxIdentity));
	j->setChildPose(PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));

	// Verify FK cache round-trip before simulation.
	PxMaximalArticulationCache* cache = arti->createCache();
	bool ok = (cache != NULL && cache->nbDofs == 1u && cache->nbLinks == 2u);
	double fkErr = 999.0;
	if (ok)
	{
		cache->jointPosition[0] = 0.8f;
		arti->applyCache(*cache, PxMaximalArticulationCacheFlag::ePOSITION);
		arti->copyInternalStateToCache(*cache, PxMaximalArticulationCacheFlag::ePOSITION);
		fkErr = std::fabs(double(cache->jointPosition[0]) - 0.8);
		ok &= (fkErr < 1.0e-4) && (jointAnchorErr(*j) < 1.0e-5);
	}

	ok &= arti->addToScene(*scene);

	double maxAnchorErr = 0.0, maxForce = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		arti->preStep();
		ok &= stepScene(*scene, dt);
		maxAnchorErr = std::max(maxAnchorErr, jointAnchorErr(*j));
		PxVec3 fLin(0.0f), fAng(0.0f);
		bob->getIncomingJointForce(fLin, fAng);
		ok &= fLin.isFinite() && fAng.isFinite();
		maxForce = std::max(maxForce, double(fLin.magnitude()));
	}

	arti->copyInternalStateToCache(*cache, PxMaximalArticulationCacheFlag::eALL);
	const double finalAngle = double(cache->jointPosition[0]);
	const double swingDelta = std::fabs(finalAngle - 0.8);
	const bool swingOk = (frames < 20) ? (swingDelta > 0.02) : (swingDelta > 0.25);
	const bool pass = ok && (errors.count == err0) && swingOk && (maxAnchorErr < 0.01) && (maxForce > 5.0);

	std::printf("[MAX_ARTI] backend=%-8s case=fixed_pendulum       fkErr=%.1e anchorErr=%.4f swing=%.3f maxForce=%.1f pass=%u\n",
		backend.name, fkErr, maxAnchorErr, swingDelta, maxForce, unsigned(pass));

	cache->release();
	arti->release();
	scene->release();
	return pass;
}

// 2. Prismatic asymmetric limits + eFORCE drive target tracking & clamping
bool testPrismaticLimitDrive(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false, PxVec3(0.0f)));
	if (!scene) return false;

	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* root = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(root->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(root->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* slider = arti->createLink(root, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(slider->getRigidDynamic(), PxBoxGeometry(0.2f, 0.2f, 0.2f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(slider->getRigidDynamic(), 1.5f);

	PxMaximalArticulationJoint* j = slider->getInboundJoint();
	j->setJointType(PxMaximalArticulationJointType::ePRISMATIC);
	j->setMotion(PxMaximalArticulationAxis::eX, PxMaximalArticulationMotion::eLIMITED);
	j->setLimitParams(PxMaximalArticulationAxis::eX, PxMaximalArticulationLimit(-0.5f, 0.4f));
	j->setDriveParams(PxMaximalArticulationAxis::eX,
		PxMaximalArticulationDrive(800.0f, 60.0f, 2000.0f, PxMaximalArticulationDriveType::eFORCE));

	bool ok = arti->addToScene(*scene);
	const PxReal dt = 1.0f / 60.0f;
	const int seg = std::max(8, frames / 3);

	// Phase A: track +0.30 inside limits
	j->setDriveTarget(PxMaximalArticulationAxis::eX, 0.30f);
	for (int f = 0; f < seg; ++f) { arti->preStep(); ok &= stepScene(*scene, dt); }
	const double qMid = double(j->getJointPosition(PxMaximalArticulationAxis::eX));

	// Phase B: push to +0.85 -> clamped at +0.40
	j->setDriveTarget(PxMaximalArticulationAxis::eX, 0.85f);
	for (int f = 0; f < seg; ++f) { arti->preStep(); ok &= stepScene(*scene, dt); }
	const double qHi = double(j->getJointPosition(PxMaximalArticulationAxis::eX));

	// Phase C: push to -0.85 -> clamped at -0.50
	j->setDriveTarget(PxMaximalArticulationAxis::eX, -0.85f);
	for (int f = 0; f < seg + seg / 2; ++f) { arti->preStep(); ok &= stepScene(*scene, dt); }
	const double qLo = double(j->getJointPosition(PxMaximalArticulationAxis::eX));

	const bool check = (frames < 30)
		? (qMid > 0.10 && qHi <= 0.45 && qLo < qHi)
		: (std::fabs(qMid - 0.30) < 0.03 && qHi >= 0.36 && qHi <= 0.43 && qLo <= -0.45 && qLo >= -0.53);
	const bool pass = ok && (errors.count == err0) && check;

	std::printf("[MAX_ARTI] backend=%-8s case=prismatic_lim_drive  qMid=%.3f qHi=%.3f qLo=%.3f pass=%u\n",
		backend.name, qMid, qHi, qLo, unsigned(pass));

	arti->release();
	scene->release();
	return pass;
}

// 3. Revolute drives (eFORCE, eACCELERATION, +velocity sign, direct setJointForce, and multi-turn eREVOLUTE_UNWRAPPED > Pi)
bool testRevoluteDrivesUnwrappedForce(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false, PxVec3(0.0f)));
	if (!scene) return false;

	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* root = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(root->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(root->getRigidDynamic(), 1.0f);

	auto makeBranch = [&](PxVec3 offset) -> PxMaximalArticulationLink*
	{
		PxMaximalArticulationLink* lk = arti->createLink(root, PxTransform(PxVec3(0.0f, 3.0f, 0.0f) + offset));
		PxRigidActorExt::createExclusiveShape(lk->getRigidDynamic(), PxBoxGeometry(0.3f, 0.1f, 0.1f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(lk->getRigidDynamic(), 1.0f);
		lk->getInboundJoint()->setParentPose(PxTransform(offset));
		lk->getInboundJoint()->setChildPose(PxTransform(PxIdentity));
		return lk;
	};

	// (a) eREVOLUTE on eSWING1 (Y axis) with eFORCE drive targeting +1.1 rad
	PxMaximalArticulationLink* lkForce = makeBranch(PxVec3(-2.0f, 0.0f, 0.0f));
	PxMaximalArticulationJoint* jForce = lkForce->getInboundJoint();
	jForce->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	jForce->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
	jForce->setDriveParams(PxMaximalArticulationAxis::eSWING1,
		PxMaximalArticulationDrive(400.0f, 30.0f, 1000.0f, PxMaximalArticulationDriveType::eFORCE));
	jForce->setDriveTarget(PxMaximalArticulationAxis::eSWING1, 1.1f);

	// (b) eREVOLUTE on eTWIST (X axis) with eACCELERATION drive targeting -0.9 rad
	PxMaximalArticulationLink* lkAccel = makeBranch(PxVec3(0.0f, 0.0f, 0.0f));
	PxMaximalArticulationJoint* jAccel = lkAccel->getInboundJoint();
	jAccel->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	jAccel->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
	jAccel->setDriveParams(PxMaximalArticulationAxis::eTWIST,
		PxMaximalArticulationDrive(300.0f, 25.0f, 1000.0f, PxMaximalArticulationDriveType::eACCELERATION));
	jAccel->setDriveTarget(PxMaximalArticulationAxis::eTWIST, -0.9f);

	// (c) eREVOLUTE on eSWING2 (Z axis) driven by velocity drive (+2.5 rad/s -> verifies sign!)
	PxMaximalArticulationLink* lkVel = makeBranch(PxVec3(2.0f, 0.0f, 0.0f));
	PxMaximalArticulationJoint* jVel = lkVel->getInboundJoint();
	jVel->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	jVel->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	jVel->setDriveParams(PxMaximalArticulationAxis::eSWING2,
		PxMaximalArticulationDrive(0.0f, 40.0f, 500.0f, PxMaximalArticulationDriveType::eFORCE));
	jVel->setDriveVelocity(PxMaximalArticulationAxis::eSWING2, 2.5f);

	// (d) eREVOLUTE on eSWING2 driven ONLY by direct setJointForce(+2.0 N*m) via preStep()
	PxMaximalArticulationLink* lkDirect = makeBranch(PxVec3(-2.0f, -1.5f, 0.0f));
	PxMaximalArticulationJoint* jDirect = lkDirect->getInboundJoint();
	jDirect->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	jDirect->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	jDirect->setJointForce(PxMaximalArticulationAxis::eSWING2, 2.0f);

	// (e) eREVOLUTE_UNWRAPPED multi-turn on eSWING2 targeting +4.2 rad (crosses +Pi!) with limits [-6, +6]
	PxMaximalArticulationLink* lkUnwrap = makeBranch(PxVec3(2.0f, -1.5f, 0.0f));
	PxMaximalArticulationJoint* jUnwrap = lkUnwrap->getInboundJoint();
	jUnwrap->setJointType(PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED);
	jUnwrap->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLIMITED);
	jUnwrap->setLimitParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationLimit(-6.0f, 6.0f));
	jUnwrap->setDriveParams(PxMaximalArticulationAxis::eSWING2,
		PxMaximalArticulationDrive(120.0f, 18.0f, 400.0f, PxMaximalArticulationDriveType::eFORCE));
	jUnwrap->setDriveTarget(PxMaximalArticulationAxis::eSWING2, 4.2f);

	bool ok = arti->addToScene(*scene);
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		arti->preStep();
		ok &= stepScene(*scene, dt);
	}

	const double qForce = double(jForce->getJointPosition(PxMaximalArticulationAxis::eSWING1));
	const double qAccel = double(jAccel->getJointPosition(PxMaximalArticulationAxis::eTWIST));
	const double vDrive = double(jVel->getJointVelocity(PxMaximalArticulationAxis::eSWING2));
	const double vDirect = double(jDirect->getJointVelocity(PxMaximalArticulationAxis::eSWING2));
	const double qUnwrap = double(jUnwrap->getJointPosition(PxMaximalArticulationAxis::eSWING2));

	const bool check = (frames < 30)
		? (qForce > 0.3 && qAccel < -0.3 && vDrive > 1.0 && vDirect > 0.5 && qUnwrap > 0.5)
		: (std::fabs(qForce - 1.1) < 0.05 && std::fabs(qAccel + 0.9) < 0.05 &&
		   std::fabs(vDrive - 2.5) < 0.15 && vDirect > 2.0 && std::fabs(qUnwrap - 4.2) < 0.15);
	const bool pass = ok && (errors.count == err0) && check;

	std::printf("[MAX_ARTI] backend=%-8s case=rev_drives_unwrap    qF=%.2f qA=%.2f vDrv=%.2f vDir=%.2f qUnw=%.2f pass=%u\n",
		backend.name, qForce, qAccel, vDrive, vDirect, qUnwrap, unsigned(pass));

	arti->release();
	scene->release();
	return pass;
}

// 4. Spherical 3-link chain with asymmetric twist + pyramid swing limits
bool testSpherical3LinkChain(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false, PxVec3(-4.0f, -9.81f, 3.0f)));
	if (!scene) return false;

	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* prev = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 5.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(prev->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(prev->getRigidDynamic(), 1.0f);

	std::vector<PxMaximalArticulationJoint*> joints;
	for (int i = 0; i < 3; ++i)
	{
		PxMaximalArticulationLink* lk = arti->createLink(prev, PxTransform(PxVec3(0.0f, 4.5f - PxReal(i), 0.0f)));
		PxRigidActorExt::createExclusiveShape(lk->getRigidDynamic(), PxBoxGeometry(0.12f, 0.45f, 0.12f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(lk->getRigidDynamic(), 1.5f);
		lk->getRigidDynamic().setAngularDamping(0.2f);
		PxMaximalArticulationJoint* j = lk->getInboundJoint();
		j->setParentPose(PxTransform(PxVec3(0.0f, (i == 0) ? 0.0f : -0.5f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.5f, 0.0f)));
		j->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
		j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLIMITED);
		j->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLIMITED);
		j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLIMITED);
		j->setLimitParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationLimit(-0.4f, 0.5f));
		j->setLimitParams(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationLimit(-0.3f, 0.6f));
		j->setLimitParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationLimit(-0.5f, 0.4f));
		joints.push_back(j);
		prev = lk;
	}

	bool ok = arti->addToScene(*scene);
	double maxAnchorErr = 0.0, maxLimViol = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		arti->preStep();
		ok &= stepScene(*scene, dt);
		for (auto* j : joints)
		{
			maxAnchorErr = std::max(maxAnchorErr, jointAnchorErr(*j));
			const double t = double(j->getJointPosition(PxMaximalArticulationAxis::eTWIST));
			const double s1 = double(j->getJointPosition(PxMaximalArticulationAxis::eSWING1));
			const double s2 = double(j->getJointPosition(PxMaximalArticulationAxis::eSWING2));
			ok &= std::isfinite(t) && std::isfinite(s1) && std::isfinite(s2);
			maxLimViol = std::max(maxLimViol, std::max({ 0.0, -0.4 - t, t - 0.5, -0.3 - s1, s1 - 0.6, -0.5 - s2, s2 - 0.4 }));
		}
	}

	const bool pass = ok && (errors.count == err0) && (maxAnchorErr < 0.02) && (maxLimViol < 0.12);
	std::printf("[MAX_ARTI] backend=%-8s case=spherical_3link      anchorErr=%.4f limViol=%.3f pass=%u\n",
		backend.name, maxAnchorErr, maxLimViol, unsigned(pass));

	arti->release();
	scene->release();
	return pass;
}

// 5. Floating 4-bar closed-loop mechanism using native createLoopJoint + ground contact + sleep/wake API
bool testFloating4BarClosedLoop(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false,
		PxVec3(0.0f, -9.81f, 0.0f), true));
	if (!scene) return false;

	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*ground);

	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(24, 4);

	// 4-bar square frame in XY plane at y = 1.0..2.0
	PxMaximalArticulationLink* l0 = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 0.5f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(l0->getRigidDynamic(), PxBoxGeometry(0.5f, 0.1f, 0.2f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(l0->getRigidDynamic(), 2.0f);

	PxMaximalArticulationLink* l1 = arti->createLink(l0, PxTransform(PxVec3(0.5f, 1.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(l1->getRigidDynamic(), PxBoxGeometry(0.1f, 0.5f, 0.2f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(l1->getRigidDynamic(), 1.5f);

	PxMaximalArticulationLink* l2 = arti->createLink(l1, PxTransform(PxVec3(0.0f, 1.5f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(l2->getRigidDynamic(), PxBoxGeometry(0.5f, 0.1f, 0.2f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(l2->getRigidDynamic(), 1.5f);

	PxMaximalArticulationLink* l3 = arti->createLink(l2, PxTransform(PxVec3(-0.5f, 1.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(l3->getRigidDynamic(), PxBoxGeometry(0.1f, 0.5f, 0.2f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(l3->getRigidDynamic(), 1.5f);

	auto cfgHinge = [](PxMaximalArticulationJoint* j, PxVec3 p0, PxVec3 p1)
	{
		j->setParentPose(PxTransform(p0));
		j->setChildPose(PxTransform(p1));
		j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLIMITED);
		j->setLimitParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationLimit(-0.6f, 0.6f));
	};
	cfgHinge(l1->getInboundJoint(), PxVec3(0.5f, 0.0f, 0.0f), PxVec3(0.0f, -0.5f, 0.0f));
	cfgHinge(l2->getInboundJoint(), PxVec3(0.0f, 0.5f, 0.0f), PxVec3(0.5f, 0.0f, 0.0f));
	cfgHinge(l3->getInboundJoint(), PxVec3(-0.5f, 0.0f, 0.0f), PxVec3(0.0f, 0.5f, 0.0f));

	// Close the loop natively between l3 and l0!
	PxMaximalArticulationJoint* loopJ = arti->createLoopJoint(*l3, PxTransform(PxVec3(0.0f, -0.5f, 0.0f)),
		*l0, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	loopJ->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
	loopJ->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
	loopJ->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
	loopJ->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);

	bool ok = (arti->getNbLoopJoints() == 1u) && arti->addToScene(*scene);
	double maxLoopErr = 0.0;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		arti->preStep();
		ok &= stepScene(*scene, dt);
		maxLoopErr = std::max(maxLoopErr, jointAnchorErr(*loopJ));
	}

	// Test putToSleep / wakeUp API
	arti->putToSleep();
	const bool slept = arti->isSleeping();
	arti->wakeUp();
	const bool woke = !arti->isSleeping();
	const double baseY = double(l0->getGlobalPose().p.y);

	const bool pass = ok && (errors.count == err0) && slept && woke && (maxLoopErr < 0.015) && (baseY > 0.05 && baseY < 0.8);
	std::printf("[MAX_ARTI] backend=%-8s case=floating_4bar_loop   loopErr=%.4f baseY=%.3f sleep/wake=%u/%u pass=%u\n",
		backend.name, maxLoopErr, baseY, unsigned(slept), unsigned(woke), unsigned(pass));

	arti->release();
	ground->release();
	scene->release();
	return pass;
}

// 6. Full 18-link, 8-closed-loop Loaded Scissor Lift built 100% with PxMaximalArticulation
bool testScissorLiftMaximal(PxPhysics& physics, PxMaterial& /*sharedMat*/, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false,
		PxVec3(0.0f, -9.81f, 0.0f), false, scissorFilter));
	if (!scene) return false;

	PxMaterial* scissorMat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxMaterial& mat = *scissorMat;

	PxRigidStatic* groundPlane = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), mat);
	scene->addActor(*groundPlane);

	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setSolverIterationCounts(32, 4);

	const PxReal runnerLength = 2.0f;
	const PxReal placementDistance = 1.8f;
	const PxReal cosAng = placementDistance / runnerLength;
	const PxReal angle = PxAcos(cosAng);
	const PxReal sinAng = PxSin(angle);
	const PxQuat leftRot(-angle, PxVec3(1.0f, 0.0f, 0.0f));
	const PxQuat rightRot(angle, PxVec3(1.0f, 0.0f, 0.0f));

	PxMaximalArticulationLink* base = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 0.25f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.5f, 0.25f, 1.5f), mat);
	PxRigidBodyExt::updateMassAndInertia(base->getRigidDynamic(), 3.0f);

	PxMaximalArticulationLink* leftRoot = arti->createLink(base, PxTransform(PxVec3(0.0f, 0.55f, -0.9f)));
	PxRigidActorExt::createExclusiveShape(leftRoot->getRigidDynamic(), PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(leftRoot->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* rightRoot = arti->createLink(base, PxTransform(PxVec3(0.0f, 0.55f, 0.9f)));
	PxRigidActorExt::createExclusiveShape(rightRoot->getRigidDynamic(), PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(rightRoot->getRigidDynamic(), 1.0f);

	PxMaximalArticulationJoint* joint = leftRoot->getInboundJoint();
	joint->setJointType(PxMaximalArticulationJointType::eFIX);
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, -0.9f)));
	joint->setChildPose(PxTransform(PxVec3(0.0f, -0.05f, 0.0f)));

	PxMaximalArticulationJoint* driveJoint = rightRoot->getInboundJoint();
	driveJoint->setJointType(PxMaximalArticulationJointType::ePRISMATIC);
	driveJoint->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eLIMITED);
	driveJoint->setLimitParams(PxMaximalArticulationAxis::eZ, PxMaximalArticulationLimit(-1.4f, 0.2f));
	driveJoint->setDriveParams(PxMaximalArticulationAxis::eZ,
		PxMaximalArticulationDrive(100000.0f, 0.0f, PX_MAX_F32, PxMaximalArticulationDriveType::eFORCE));
	driveJoint->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, 0.9f)));
	driveJoint->setChildPose(PxTransform(PxVec3(0.0f, -0.05f, 0.0f)));

	auto addSphericalLoop = [&](PxMaximalArticulationLink& a, const PxTransform& fa,
		PxMaximalArticulationLink& b, const PxTransform& fb)
	{
		PxMaximalArticulationJoint* lj = arti->createLoopJoint(a, fa, b, fb);
		lj->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
		lj->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		lj->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
		lj->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	};

	const PxU32 linkHeight = 3;
	PxMaximalArticulationLink* currLeft = leftRoot;
	PxMaximalArticulationLink* currRight = rightRoot;
	PxQuat rightParentRot(PxIdentity), leftParentRot(PxIdentity);
	for (PxU32 i = 0; i < linkHeight; ++i)
	{
		const PxVec3 pos(0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
		PxMaximalArticulationLink* leftLink = arti->createLink(currLeft, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), leftRot));
		PxRigidActorExt::createExclusiveShape(leftLink->getRigidDynamic(), PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(leftLink->getRigidDynamic(), 1.0f);
		const PxVec3 leftAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), -0.9f);
		joint = leftLink->getInboundJoint();
		joint->setParentPose(PxTransform(currLeft->getGlobalPose().transformInv(leftAnchor), leftParentRot));
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), rightRot));
		joint->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		joint->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLIMITED);
		joint->setLimitParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationLimit(-PxPi, angle));
		leftParentRot = leftRot;

		PxMaximalArticulationLink* rightLink = arti->createLink(currRight, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), rightRot));
		PxRigidActorExt::createExclusiveShape(rightLink->getRigidDynamic(), PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(rightLink->getRigidDynamic(), 1.0f);
		const PxVec3 rightAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), 0.9f);
		joint = rightLink->getInboundJoint();
		joint->setParentPose(PxTransform(currRight->getGlobalPose().transformInv(rightAnchor), rightParentRot));
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), leftRot));
		joint->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		joint->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLIMITED);
		joint->setLimitParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationLimit(-angle, PxPi));
		rightParentRot = rightRot;

		addSphericalLoop(*leftLink, PxTransform(PxIdentity), *rightLink, PxTransform(PxIdentity));
		currLeft = rightLink;
		currRight = leftLink;
	}

	PxMaximalArticulationLink* leftTop = arti->createLink(currLeft, currLeft->getGlobalPose().transform(PxTransform(PxVec3(-0.5f, 0.0f, -1.0f), leftParentRot)));
	PxRigidActorExt::createExclusiveShape(leftTop->getRigidDynamic(), PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(leftTop->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* rightTop = arti->createLink(currRight, currRight->getGlobalPose().transform(PxTransform(PxVec3(-0.5f, 0.0f, 1.0f), rightParentRot)));
	PxRigidActorExt::createExclusiveShape(rightTop->getRigidDynamic(), PxCapsuleGeometry(0.05f, 0.8f), mat);
	PxRigidBodyExt::updateMassAndInertia(rightTop->getRigidDynamic(), 1.0f);

	joint = leftTop->getInboundJoint();
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), currLeft->getGlobalPose().q.getConjugate()));
	joint->setChildPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f), leftTop->getGlobalPose().q.getConjugate()));
	joint->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	joint->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);

	joint = rightTop->getInboundJoint();
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), currRight->getGlobalPose().q.getConjugate()));
	joint->setChildPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f), rightTop->getGlobalPose().q.getConjugate()));
	joint->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	joint->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);

	currLeft = leftRoot;
	currRight = rightRoot;
	rightParentRot = PxQuat(PxIdentity);
	leftParentRot = PxQuat(PxIdentity);
	for (PxU32 i = 0; i < linkHeight; ++i)
	{
		const PxVec3 pos(-0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
		PxMaximalArticulationLink* leftLink = arti->createLink(currLeft, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), leftRot));
		PxRigidActorExt::createExclusiveShape(leftLink->getRigidDynamic(), PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(leftLink->getRigidDynamic(), 1.0f);
		const PxVec3 leftAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), -0.9f);
		joint = leftLink->getInboundJoint();
		joint->setParentPose(PxTransform(currLeft->getGlobalPose().transformInv(leftAnchor), leftParentRot));
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), rightRot));
		joint->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		joint->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLIMITED);
		joint->setLimitParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationLimit(-PxPi, angle));
		leftParentRot = leftRot;

		PxMaximalArticulationLink* rightLink = arti->createLink(currRight, PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), rightRot));
		PxRigidActorExt::createExclusiveShape(rightLink->getRigidDynamic(), PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(rightLink->getRigidDynamic(), 1.0f);
		const PxVec3 rightAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), 0.9f);
		joint = rightLink->getInboundJoint();
		joint->setParentPose(PxTransform(currRight->getGlobalPose().transformInv(rightAnchor), rightParentRot));
		joint->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), leftRot));
		joint->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		joint->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLIMITED);
		joint->setLimitParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationLimit(-angle, PxPi));
		rightParentRot = rightRot;

		addSphericalLoop(*leftLink, PxTransform(PxIdentity), *rightLink, PxTransform(PxIdentity));
		currLeft = rightLink;
		currRight = leftLink;
	}

	addSphericalLoop(*currLeft, PxTransform(PxVec3(0.0f, 0.0f, -1.0f)), *leftTop, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	addSphericalLoop(*currRight, PxTransform(PxVec3(0.0f, 0.0f, 1.0f)), *rightTop, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));

	const PxTransform topPose(PxVec3(0.0f, leftTop->getGlobalPose().p.y + 0.15f, 0.0f));
	PxMaximalArticulationLink* top = arti->createLink(leftTop, topPose);
	PxRigidActorExt::createExclusiveShape(top->getRigidDynamic(), PxBoxGeometry(0.5f, 0.1f, 1.5f), mat);
	PxRigidBodyExt::updateMassAndInertia(top->getRigidDynamic(), 1.0f);
	joint = top->getInboundJoint();
	joint->setJointType(PxMaximalArticulationJointType::eFIX);
	joint->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
	joint->setChildPose(PxTransform(PxVec3(0.0f, -0.15f, -0.9f)));

	for (PxU32 i = 0; i < arti->getNbLinks(); ++i)
	{
		PxMaximalArticulationLink* lk = NULL;
		arti->getLinks(&lk, 1, i);
		PxRigidDynamic& rd = lk->getRigidDynamic();
		rd.setLinearDamping(0.2f);
		rd.setAngularDamping(0.2f);
		rd.setMaxAngularVelocity(20.0f);
		rd.setMaxLinearVelocity(100.0f);
		if (lk != top)
		{
			for (PxU32 s = 0; s < rd.getNbShapes(); ++s)
			{
				PxShape* sh = NULL;
				rd.getShapes(&sh, 1, s);
				sh->setSimulationFilterData(PxFilterData(0, 0, 1, 0));
			}
		}
	}

	bool ok = (arti->getNbLinks() == 18u && arti->getNbLoopJoints() == 8u) && arti->addToScene(*scene);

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

	std::vector<PxMaximalArticulationJoint*> loops(arti->getNbLoopJoints());
	arti->getLoopJoints(loops.data(), PxU32(loops.size()));

	const double initTopY = double(topPose.p.y);
	const PxReal dt = 1.0f / 60.0f;
	PxReal driveTarget = 0.0f;
	double maxTopY = initTopY, maxBaseTilt = 0.0, maxTopTilt = 0.0, maxLoopErr = 0.0, minCargoY = 1e9;

	for (int f = 0; f < frames; ++f)
	{
		driveTarget = PxMax(-1.2f, driveTarget - dt * 0.25f);
		driveJoint->setDriveTarget(PxMaximalArticulationAxis::eZ, driveTarget);
		arti->preStep();
		ok &= stepScene(*scene, dt);

		const PxTransform pBase = base->getGlobalPose();
		const PxTransform pTop = top->getGlobalPose();
		ok &= pBase.isFinite() && pTop.isFinite();
		maxTopY = std::max(maxTopY, double(pTop.p.y));
		const double bDot = std::max(-1.0, std::min(1.0, double(pBase.q.rotate(PxVec3(0, 1, 0)).y)));
		const double tDot = std::max(-1.0, std::min(1.0, double(pTop.q.rotate(PxVec3(0, 1, 0)).y)));
		maxBaseTilt = std::max(maxBaseTilt, std::acos(bDot) * 180.0 / 3.14159265358979323846);
		maxTopTilt = std::max(maxTopTilt, std::acos(tDot) * 180.0 / 3.14159265358979323846);
		for (auto* b : boxes)
			minCargoY = std::min(minCargoY, double(b->getGlobalPose().p.y));
		for (auto* lj : loops)
			maxLoopErr = std::max(maxLoopErr, jointAnchorErr(*lj));
	}

	int keptBoxes = 0;
	double avgCargoY = 0.0;
	for (auto* b : boxes)
	{
		const double by = double(b->getGlobalPose().p.y);
		avgCargoY += by;
		if (by > 2.0) ++keptBoxes;
	}
	avgCargoY /= double(boxes.size());

	const double lift = maxTopY - initTopY;
	bool metricsOk = true;
	if (backend.solver == PxSolverType::eAVBD)
	{
		metricsOk = (frames < 50)
			? (maxLoopErr < 0.02 && maxBaseTilt < 5.0 && maxTopTilt < 10.0)
			: (lift > 0.25 && maxLoopErr < 0.01 && maxBaseTilt < 3.0 && maxTopTilt < 8.0 && keptBoxes >= 6 && avgCargoY > 3.5);
	}
	else
	{
		// Upstream PGS/TGS maximal D6 comparison: require finite, clean, non-exploding solve.
		metricsOk = std::isfinite(lift) && std::isfinite(maxLoopErr) && (maxBaseTilt < 45.0) && (maxLoopErr < 1.0);
	}
	const bool pass = ok && (errors.count == err0) && metricsOk;

	std::printf("[MAX_ARTI] backend=%-8s case=scissor_18L_8loop    lift=%.3f loopErr=%.4f baseTilt=%.2f topTilt=%.2f cargo=%d/8(avgY=%.2f,minY=%.2f) pass=%u\n",
		backend.name, lift, maxLoopErr, maxBaseTilt, maxTopTilt, keptBoxes, avgCargoY, minCargoY, unsigned(pass));

	for (auto* b : boxes) b->release();
	arti->release();
	groundPlane->release();
	scissorMat->release();
	scene->release();
	return pass;
}

// 7. Direct GPU API read/write compatibility (GPU_PGS, GPU_TGS, GPU_AVBD)
bool testDirectGpuApiMaximal(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, true));
	if (!scene) return false;

	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* root = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(root->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(root->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* bob = arti->createLink(root, PxTransform(PxVec3(1.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(bob->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(bob->getRigidDynamic(), 2.0f);

	PxMaximalArticulationJoint* j = bob->getInboundJoint();
	j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	j->setParentPose(PxTransform(PxIdentity));
	j->setChildPose(PxTransform(PxVec3(-1.0f, 0.0f, 0.0f)));

	bool ok = arti->addToScene(*scene);
	const PxReal dt = 1.0f / 60.0f;
	ok &= stepScene(*scene, dt); // first step initializes Direct GPU indices

	const PxRigidDynamicGPUIndex bobIdx = bob->getRigidDynamic().getGPUIndex();
	const PxD6JointGPUIndex jIdx = j->getD6Joint()->getGPUIndex();
	ok &= (bobIdx != 0xFFFFFFFFu) && (jIdx != PX_INVALID_D6_JOINT_GPU_INDEX);

	auto* cu = cuda->getCudaContext();
	auto& api = scene->getDirectGPUAPI();
	CUdeviceptr dBodyIdx = 0, dPose = 0, dVel = 0, dJIdx = 0, dJForce = 0;
	{
		PxScopedCudaLock lock(*cuda);
		cu->memAlloc(&dBodyIdx, sizeof(PxRigidDynamicGPUIndex));
		cu->memAlloc(&dPose, sizeof(PxTransform));
		cu->memAlloc(&dVel, sizeof(PxVec3));
		cu->memAlloc(&dJIdx, sizeof(PxD6JointGPUIndex));
		cu->memAlloc(&dJForce, sizeof(PxVec3));
		cu->memcpyHtoD(dBodyIdx, &bobIdx, sizeof(PxRigidDynamicGPUIndex));
		cu->memcpyHtoD(dJIdx, &jIdx, sizeof(PxD6JointGPUIndex));
		const PxVec3 kick(0.0f, -2.0f, 0.0f);
		cu->memcpyHtoD(dVel, &kick, sizeof(PxVec3));
		cu->streamSynchronize(0);
	}

	ok &= api.setRigidDynamicData(reinterpret_cast<const void*>(dVel),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(dBodyIdx),
		PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY, 1u);

	double maxForce = 0.0;
	PxTransform finalPose(PxIdentity);
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= api.getRigidDynamicData(reinterpret_cast<void*>(dPose),
			reinterpret_cast<const PxRigidDynamicGPUIndex*>(dBodyIdx),
			PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, 1u);
		ok &= api.getD6JointData(reinterpret_cast<void*>(dJForce),
			reinterpret_cast<const PxD6JointGPUIndex*>(dJIdx),
			PxD6JointGPUAPIReadType::eJOINT_FORCE, 1u);
		PxVec3 jf(0.0f);
		{
			PxScopedCudaLock lock(*cuda);
			cu->memcpyDtoH(&finalPose, dPose, sizeof(PxTransform));
			cu->memcpyDtoH(&jf, dJForce, sizeof(PxVec3));
			cu->streamSynchronize(0);
		}
		ok &= finalPose.isFinite() && jf.isFinite();
		maxForce = std::max(maxForce, double(jf.magnitude()));
	}

	{
		PxScopedCudaLock lock(*cuda);
		cu->memFree(dBodyIdx);
		cu->memFree(dPose);
		cu->memFree(dVel);
		cu->memFree(dJIdx);
		cu->memFree(dJForce);
	}

	const double dist = double((finalPose.p - PxVec3(0.0f, 3.0f, 0.0f)).magnitude());
	const double radiusErr = std::fabs(dist - 1.0);
	const bool pass = ok && (errors.count == err0) && (radiusErr < 0.02) && (finalPose.p.y < 2.95f) && (maxForce > 2.0);

	std::printf("[MAX_ARTI] backend=%-8s case=direct_gpu_api       bobY=%.3f radErr=%.4f maxForce=%.1f pass=%u\n",
		backend.name, double(finalPose.p.y), radiusErr, maxForce, unsigned(pass));

	arti->release();
	scene->release();
	return pass;
}

// 8. Automatic GPU Soft-Body Two-Way Coupling: PxMaximalArticulation prismatic gripper squeezing a GPU Neo-Hookean cube
struct VolumeFixture
{
	PxDeformableVolumeMesh* mesh = NULL;
	PxDeformableVolumeMaterial* mat = NULL;
	PxDeformableVolume* volume = NULL;
	PxVec4* pos = NULL;
	PxVec4* vel = NULL;
	PxVec4* collPos = NULL;
	PxVec4* restPos = NULL;
	PxU32 nbSimVerts = 0;
	PxU32 nbCollVerts = 0;

	bool init(PxPhysics& physics, PxScene& scene, PxCudaContextManager& cuda,
		PxU32 cells, PxVec3 center, PxReal halfSize, PxReal youngs, PxReal poissons, PxReal friction, PxReal density)
	{
		PxArray<PxVec3> verts;
		PxArray<PxU32> indices;
		const PxU32 side = cells + 1;
		for (PxU32 z = 0; z < side; ++z)
			for (PxU32 y = 0; y < side; ++y)
				for (PxU32 x = 0; x < side; ++x)
					verts.pushBack(center + PxVec3(-halfSize, -halfSize, -halfSize) +
						PxVec3(PxReal(x), PxReal(y), PxReal(z)) * (2.0f * halfSize / PxReal(cells)));
		for (PxU32 z = 0; z < cells; ++z)
			for (PxU32 y = 0; y < cells; ++y)
				for (PxU32 x = 0; x < cells; ++x)
				{
					const PxU32 a = (z * side + y) * side + x;
					const PxU32 end = a + 1 + side + side * side;
					const PxU32 ring[] = { 1, 1 + side, side, side + side * side, side * side, 1 + side * side, 1 };
					for (PxU32 j = 0; j < 6; ++j)
						for (PxU32 id : { a, a + ring[j], a + ring[j + 1], end })
							indices.pushBack(id);
				}

		PxTetrahedronMeshDesc td(verts, indices);
		PxCookingParams params(physics.getTolerancesScale());
		params.buildGPUData = true;
		mesh = PxCreateDeformableVolumeMesh(params, td, td, PxDeformableVolumeSimulationDataDesc(),
			physics.getPhysicsInsertionCallback());
		if (!mesh) return false;

		mat = physics.createDeformableVolumeMaterial(youngs, poissons, friction, 0.0f);
		if (!mat) return false;
		mat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);

		volume = physics.createDeformableVolume(cuda);
		PxShape* shape = physics.createShape(PxTetrahedronMeshGeometry(mesh->getCollisionMesh()), &mat, 1, true,
			PxShapeFlag::eSIMULATION_SHAPE);
		if (!volume || !shape) return false;
		shape->setContactOffset(0.06f);
		shape->setRestOffset(0.0f);
		const bool ok = volume->attachShape(*shape) &&
			volume->attachSimulationMesh(*mesh->getSimulationMesh(), *mesh->getDeformableVolumeAuxData());
		shape->release();
		if (!ok) return false;

		volume->setLinearDamping(0.0f);
		volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
		volume->setSolverIterationCounts(4, 1);

		PxDeformableVolumeExt::allocateAndInitializeHostMirror(*volume, &cuda, pos, vel, collPos, restPos);
		PxDeformableVolumeExt::updateMass(*volume, density, 50.0f, pos);
		nbSimVerts = mesh->getSimulationMesh()->getNbVertices();
		nbCollVerts = mesh->getCollisionMesh()->getNbVertices();

		PxDeformableVolumeExt::updateEmbeddedCollisionMesh(*volume, pos, collPos);
		PxDeformableVolumeExt::copyToDevice(*volume, PxDeformableVolumeDataFlag::eALL, pos, vel, collPos, restPos);
		return scene.addActor(*volume);
	}

	bool readback(PxCudaContextManager& cuda)
	{
		PxScopedCudaLock lock(cuda);
		auto* cu = cuda.getCudaContext();
		return cu->memcpyDtoH(pos, reinterpret_cast<CUdeviceptr>(volume->getSimPositionInvMassBufferD()), nbSimVerts * sizeof(PxVec4)) == 0 &&
			cu->memcpyDtoH(vel, reinterpret_cast<CUdeviceptr>(volume->getSimVelocityBufferD()), nbSimVerts * sizeof(PxVec4)) == 0 &&
			cu->memcpyDtoH(collPos, reinterpret_cast<CUdeviceptr>(volume->getPositionInvMassBufferD()), nbCollVerts * sizeof(PxVec4)) == 0;
	}

	void release(PxCudaContextManager& cuda)
	{
		if (volume) { volume->release(); volume = NULL; }
		if (mat) { mat->release(); mat = NULL; }
		if (mesh) { mesh->release(); mesh = NULL; }
		if (pos) { PX_EXT_PINNED_MEMORY_FREE(cuda, pos); pos = NULL; }
		if (vel) { PX_EXT_PINNED_MEMORY_FREE(cuda, vel); vel = NULL; }
		if (collPos) { PX_EXT_PINNED_MEMORY_FREE(cuda, collPos); collPos = NULL; }
		if (restPos) { PX_EXT_PINNED_MEMORY_FREE(cuda, restPos); restPos = NULL; }
	}
};

bool testMaximalGripperSoftVolume(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	const Backend gpuAvbd = { "GPU_AVBD", PxSolverType::eAVBD, true };
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, gpuAvbd, false, PxVec3(0.0f)));
	if (!scene) return false;

	VolumeFixture vol;
	if (!vol.init(physics, *scene, *cuda, 3, PxVec3(0.0f, 1.5f, 0.0f), 0.35f, 1.5e4f, 0.3f, 0.6f, 200.0f))
		return false;

	// Two-finger prismatic maximal-articulation gripper closing smoothly on the soft cube along +-X.
	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* palm = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 2.3f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(palm->getRigidDynamic(), PxBoxGeometry(0.6f, 0.08f, 0.25f), mat);
	PxRigidBodyExt::updateMassAndInertia(palm->getRigidDynamic(), 2.0f);

	const PxReal fingerInitX = 0.55f;
	PxMaximalArticulationLink* fL = arti->createLink(palm, PxTransform(PxVec3(-fingerInitX, 1.5f, 0.0f)));
	PxShape* shL = PxRigidActorExt::createExclusiveShape(fL->getRigidDynamic(), PxBoxGeometry(0.12f, 0.45f, 0.35f), mat);
	shL->setContactOffset(0.06f);
	PxRigidBodyExt::setMassAndUpdateInertia(fL->getRigidDynamic(), 1.5f);

	PxMaximalArticulationLink* fR = arti->createLink(palm, PxTransform(PxVec3(fingerInitX, 1.5f, 0.0f)));
	PxShape* shR = PxRigidActorExt::createExclusiveShape(fR->getRigidDynamic(), PxBoxGeometry(0.12f, 0.45f, 0.35f), mat);
	shR->setContactOffset(0.06f);
	PxRigidBodyExt::setMassAndUpdateInertia(fR->getRigidDynamic(), 1.5f);

	auto cfgFinger = [&](PxMaximalArticulationJoint* j, PxReal xSign)
	{
		j->setParentPose(PxTransform(PxVec3(xSign * fingerInitX, -0.8f, 0.0f)));
		j->setChildPose(PxTransform(PxIdentity));
		j->setJointType(PxMaximalArticulationJointType::ePRISMATIC);
		j->setMotion(PxMaximalArticulationAxis::eX, PxMaximalArticulationMotion::eLIMITED);
		j->setLimitParams(PxMaximalArticulationAxis::eX, PxMaximalArticulationLimit(-0.45f, 0.45f));
		j->setDriveParams(PxMaximalArticulationAxis::eX,
			PxMaximalArticulationDrive(1200.0f, 120.0f, 600.0f, PxMaximalArticulationDriveType::eFORCE));
		j->setDriveTarget(PxMaximalArticulationAxis::eX, 0.0f);
	};
	cfgFinger(fL->getInboundJoint(), -1.0f);
	cfgFinger(fR->getInboundJoint(), +1.0f);

	bool ok = arti->addToScene(*scene);
	const PxReal dt = 1.0f / 60.0f;
	double minWidthX = 1e9, maxFingerForce = 0.0;
	const int rampFrames = (frames < 20) ? 8 : 30;

	for (int f = 0; f < frames; ++f)
	{
		const PxReal alpha = PxMin(1.0f, PxReal(f + 1) / PxReal(rampFrames));
		const PxReal squeeze = 0.14f * alpha;
		fL->getInboundJoint()->setDriveTarget(PxMaximalArticulationAxis::eX, +squeeze);
		fR->getInboundJoint()->setDriveTarget(PxMaximalArticulationAxis::eX, -squeeze);
		arti->preStep();
		ok &= stepScene(*scene, dt);
		ok &= vol.readback(*cuda);

		double minX = 1e9, maxX = -1e9;
		for (PxU32 v = 0; v < vol.nbSimVerts; ++v)
		{
			ok &= vol.pos[v].isFinite() && vol.vel[v].isFinite();
			minX = std::min(minX, double(vol.pos[v].x));
			maxX = std::max(maxX, double(vol.pos[v].x));
		}
		minWidthX = std::min(minWidthX, maxX - minX);

		PxVec3 flL(0.0f), faL(0.0f), flR(0.0f), faR(0.0f);
		fL->getIncomingJointForce(flL, faL);
		fR->getIncomingJointForce(flR, faR);
		ok &= flL.isFinite() && flR.isFinite();
		maxFingerForce = std::max(maxFingerForce, double(std::max(flL.magnitude(), flR.magnitude())));
	}

	const double fingerGap = double(fR->getGlobalPose().p.x - fL->getGlobalPose().p.x);
	const double compression = 0.70 - minWidthX;
	// Soft cube compressed and pushed back on fingers so fingers stop short of full unconstrained travel (0.74 - 0.50 = 0.24)
	const bool coupledOk = (frames < 20)
		? (compression > 0.01 && maxFingerForce > 5.0)
		: (compression > 0.015 && minWidthX > 0.45 && maxFingerForce > 20.0 && fingerGap > 0.80);
	const bool pass = ok && (errors.count == err0) && coupledOk;

	std::printf("[MAX_ARTI] backend=GPU_AVBD case=gripper_soft_volume  initW=0.700 minW=%.3f comp=%.3f gap=%.3f force=%.1f pass=%u\n",
		minWidthX, compression, fingerGap, maxFingerForce, unsigned(pass));

	arti->release();
	vol.release(*cuda);
	scene->release();
	return pass;
}

// 9. Lifecycle safety: releasing PxScene before PxMaximalArticulation::release(),
//    re-adding to a second scene, and verifying userData.
bool testSceneReleaseBeforeArticulationRelease(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& b)
{
	const PxU32 err0 = errors.count.load();
	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	if (!arti)
		return false;

	int sentinel = 42;
	arti->userData = &sentinel;
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);

	PxMaximalArticulationLink* root = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxMaximalArticulationLink* child = arti->createLink(root, PxTransform(PxVec3(1.0f, 3.0f, 0.0f)));
	if (!root || !child)
	{
		arti->release();
		return false;
	}
	PxRigidActorExt::createExclusiveShape(root->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidActorExt::createExclusiveShape(child->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), mat);
	PxRigidBodyExt::updateMassAndInertia(root->getRigidDynamic(), 10.0f);
	PxRigidBodyExt::updateMassAndInertia(child->getRigidDynamic(), 10.0f);

	PxMaximalArticulationJoint* j = child->getInboundJoint();
	j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	j->setParentPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f)));
	j->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));

	PxSceneDesc desc1 = makeSceneDesc(physics, disp, cuda, b);
	PxScene* scene1 = physics.createScene(desc1);
	bool ok = (scene1 != NULL) && arti->addToScene(*scene1) && (arti->getScene() == scene1);
	for (int f = 0; ok && f < 5; ++f)
	{
		arti->preStep();
		ok &= stepScene(*scene1, 1.0f / 60.0f);
	}
	// Release scene1 BEFORE releasing articulation (must detach cleanly without UAF)
	if (scene1)
		scene1->release();
	ok &= (arti->getScene() == NULL) && (arti->userData == &sentinel);

	// Re-add the same articulation to a fresh scene2, step, then release scene2 first again
	PxSceneDesc desc2 = makeSceneDesc(physics, disp, cuda, b);
	PxScene* scene2 = physics.createScene(desc2);
	ok &= (scene2 != NULL) && arti->addToScene(*scene2) && (arti->getScene() == scene2);
	for (int f = 0; ok && f < 5; ++f)
	{
		arti->preStep();
		ok &= stepScene(*scene2, 1.0f / 60.0f);
	}
	if (scene2)
		scene2->release();
	ok &= (arti->getScene() == NULL);

	arti->release();
	ok &= (errors.count.load() == err0);
	std::printf("[MAX_ARTI] backend=%-8s case=scene_release_first  pass=%u errs=%u\n",
		b.name, unsigned(ok), errors.count.load() - err0);
	return ok;
}

} // anonymous namespace

int main(int argc, char** argv)
{
	bool sanitizer = false;
	for (int i = 1; i < argc; ++i)
		if (std::strcmp(argv[i], "--sanitizer") == 0)
			sanitizer = true;

	PxDefaultAllocator alloc;
	Errors errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	if (!foundation) return 1;
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, NULL);
	if (!physics) return 1;
	PxInitExtensions(*physics, NULL);

	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, cudaDesc);
	if (!cuda || !cuda->contextIsValid())
	{
		std::printf("CUDA context unavailable\n");
		return 1;
	}
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(2);
	PxMaterial* mat = physics->createMaterial(0.5f, 0.5f, 0.0f);

	int passed = 0, total = 0;
	auto run = [&](bool r) { ++total; if (r) ++passed; };

	if (sanitizer)
	{
		// Focused GPU AVBD sanitizer pass across all mechanism types, Direct GPU API, and soft coupling
		const Backend gpuAvbd = kAllBackends[5];
		run(testFixedPendulum(*physics, *mat, disp, cuda, errors, gpuAvbd, 12));
		run(testPrismaticLimitDrive(*physics, *mat, disp, cuda, errors, gpuAvbd, 24));
		run(testRevoluteDrivesUnwrappedForce(*physics, *mat, disp, cuda, errors, gpuAvbd, 18));
		run(testSpherical3LinkChain(*physics, *mat, disp, cuda, errors, gpuAvbd, 15));
		run(testFloating4BarClosedLoop(*physics, *mat, disp, cuda, errors, gpuAvbd, 15));
		run(testScissorLiftMaximal(*physics, *mat, disp, cuda, errors, gpuAvbd, 20));
		run(testDirectGpuApiMaximal(*physics, *mat, disp, cuda, errors, gpuAvbd, 10));
		run(testMaximalGripperSoftVolume(*physics, *mat, disp, cuda, errors, 18));
	}
	else
	{
		// Full 6-backend matrix (CPU_PGS, CPU_TGS, CPU_AVBD, GPU_PGS, GPU_TGS, GPU_AVBD)
		for (const Backend& b : kAllBackends)
		{
			run(testFixedPendulum(*physics, *mat, disp, cuda, errors, b, 60));
			run(testPrismaticLimitDrive(*physics, *mat, disp, cuda, errors, b, 150));
			run(testRevoluteDrivesUnwrappedForce(*physics, *mat, disp, cuda, errors, b, 180));
			run(testSpherical3LinkChain(*physics, *mat, disp, cuda, errors, b, 90));
			run(testFloating4BarClosedLoop(*physics, *mat, disp, cuda, errors, b, 90));
			run(testScissorLiftMaximal(*physics, *mat, disp, cuda, errors, b, 240));
		}
		// Direct GPU API on all 3 GPU backends (GPU_PGS, GPU_TGS, GPU_AVBD)
		for (int i = 3; i < 6; ++i)
			run(testDirectGpuApiMaximal(*physics, *mat, disp, cuda, errors, kAllBackends[i], 30));
		// Lifecycle safety: scene->release() before articulation->release() on CPU_AVBD & GPU_AVBD
		run(testSceneReleaseBeforeArticulationRelease(*physics, *mat, disp, cuda, errors, kAllBackends[2]));
		run(testSceneReleaseBeforeArticulationRelease(*physics, *mat, disp, cuda, errors, kAllBackends[5]));
		// Automatic GPU soft-body two-way coupling on GPU_AVBD
		run(testMaximalGripperSoftVolume(*physics, *mat, disp, cuda, errors, 90));
	}

	std::printf("[MAX_ARTI] SUMMARY passed=%d total=%d errors=%u\n", passed, total, errors.count.load());

	mat->release();
	disp->release();
	cuda->release();
	PxCloseExtensions();
	physics->release();
	foundation->release();
	return (passed == total && errors.count.load() == 0u) ? 0 : 1;
}
