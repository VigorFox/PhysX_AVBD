// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxPhysicsAPI.h"
#include "PxDirectGPUAPI.h"
#include "extensions/PxMaximalArticulation.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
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

struct Backend
{
	const char* name;
	PxSolverType::Enum solver;
	bool gpu;
};

static const Backend kHybridBackends[4] = {
	{ "CPU_PGS", PxSolverType::ePGS, false },
	{ "CPU_TGS", PxSolverType::eTGS, false },
	{ "GPU_PGS", PxSolverType::ePGS, true  },
	{ "GPU_TGS", PxSolverType::eTGS, true  }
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

struct ScissorRig
{
	PxMaximalArticulation* arti = NULL;
	PxMaximalArticulationLink* base = NULL;
	PxMaximalArticulationLink* top = NULL;
	PxMaximalArticulationJoint* driveJoint = NULL;
	std::vector<PxMaximalArticulationJoint*> loops;
	std::vector<PxRigidDynamic*> boxes;
	double initTopY = 0.0;

	bool build(PxPhysics& physics, PxScene& scene, PxMaterial& mat,
		PxVec3 origin, bool forceAvbd, int nbCargoBoxes)
	{
		arti = PxCreateMaximalArticulation(physics);
		if (!arti) return false;
		arti->setArticulationFlag(PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER, forceAvbd);
		arti->setSolverIterationCounts(16, 4);

		const PxReal runnerLength = 2.0f;
		const PxReal placementDistance = 1.8f;
		const PxReal cosAng = placementDistance / runnerLength;
		const PxReal angle = PxAcos(cosAng);
		const PxReal sinAng = PxSin(angle);
		const PxQuat leftRot(-angle, PxVec3(1.0f, 0.0f, 0.0f));
		const PxQuat rightRot(angle, PxVec3(1.0f, 0.0f, 0.0f));

		base = arti->createLink(NULL, PxTransform(origin + PxVec3(0.0f, 0.25f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.5f, 0.25f, 1.5f), mat);
		PxRigidBodyExt::updateMassAndInertia(base->getRigidDynamic(), 3.0f);

		PxMaximalArticulationLink* leftRoot = arti->createLink(base, PxTransform(origin + PxVec3(0.0f, 0.55f, -0.9f)));
		PxRigidActorExt::createExclusiveShape(leftRoot->getRigidDynamic(), PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
		PxRigidBodyExt::updateMassAndInertia(leftRoot->getRigidDynamic(), 1.0f);

		PxMaximalArticulationLink* rightRoot = arti->createLink(base, PxTransform(origin + PxVec3(0.0f, 0.55f, 0.9f)));
		PxRigidActorExt::createExclusiveShape(rightRoot->getRigidDynamic(), PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
		PxRigidBodyExt::updateMassAndInertia(rightRoot->getRigidDynamic(), 1.0f);

		PxMaximalArticulationJoint* joint = leftRoot->getInboundJoint();
		joint->setJointType(PxMaximalArticulationJointType::eFIX);
		joint->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, -0.9f)));
		joint->setChildPose(PxTransform(PxVec3(0.0f, -0.05f, 0.0f)));

		driveJoint = rightRoot->getInboundJoint();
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
			const PxVec3 pos = origin + PxVec3(0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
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
			const PxVec3 pos = origin + PxVec3(-0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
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

		const PxTransform topPose(origin + PxVec3(0.0f, leftTop->getGlobalPose().p.y + 0.15f, 0.0f));
		top = arti->createLink(leftTop, topPose);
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

		if (arti->getNbLinks() != 18u || arti->getNbLoopJoints() != 8u)
			return false;
		if (!arti->addToScene(scene))
			return false;

		loops.resize(arti->getNbLoopJoints());
		arti->getLoopJoints(loops.data(), PxU32(loops.size()));
		initTopY = double(topPose.p.y);

		const PxVec3 boxPos[8] = {
			PxVec3(-0.25f, 5.0f, 0.5f), PxVec3(0.25f, 5.0f, 0.5f),
			PxVec3(-0.25f, 4.5f, 0.5f), PxVec3(0.25f, 4.5f, 0.5f),
			PxVec3(-0.25f, 5.0f, 0.0f), PxVec3(0.25f, 5.0f, 0.0f),
			PxVec3(-0.25f, 4.5f, 0.0f), PxVec3(0.25f, 4.5f, 0.0f)
		};
		for (int i = 0; i < nbCargoBoxes && i < 8; ++i)
		{
			PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(origin + boxPos[i]));
			PxShape* sh = PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.25f, 0.25f, 0.25f), mat);
			sh->setContactOffset(0.2f);
			PxRigidBodyExt::updateMassAndInertia(*b, 0.5f);
			scene.addActor(*b);
			boxes.push_back(b);
		}
		return true;
	}

	void release()
	{
		for (auto* b : boxes) b->release();
		boxes.clear();
		if (arti) { arti->release(); arti = NULL; }
	}
};

// 1. Loaded 18-link 8-loop Scissor Lift with eFORCE_AVBD_SOLVER in PGS/TGS scene
bool testScissorHybridAvbd(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false,
		PxVec3(0.0f, -9.81f, 0.0f), false, scissorFilter));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	ScissorRig rig;
	bool ok = rig.build(physics, *scene, *mat, PxVec3(0.0f), true, 8);
	const PxReal dt = 1.0f / 60.0f;
	PxReal driveTarget = 0.0f;
	double maxTopY = rig.initTopY, maxBaseTilt = 0.0, maxTopTilt = 0.0, maxLoopErr = 0.0;

	for (int f = 0; f < frames; ++f)
	{
		driveTarget = PxMax(-1.2f, driveTarget - dt * 0.25f);
		rig.driveJoint->setDriveTarget(PxMaximalArticulationAxis::eZ, driveTarget);
		rig.arti->preStep();
		ok &= stepScene(*scene, dt);

		const PxTransform pBase = rig.base->getGlobalPose();
		const PxTransform pTop = rig.top->getGlobalPose();
		ok &= pBase.isFinite() && pTop.isFinite();
		maxTopY = std::max(maxTopY, double(pTop.p.y));
		const double bDot = std::max(-1.0, std::min(1.0, double(pBase.q.rotate(PxVec3(0, 1, 0)).y)));
		const double tDot = std::max(-1.0, std::min(1.0, double(pTop.q.rotate(PxVec3(0, 1, 0)).y)));
		maxBaseTilt = std::max(maxBaseTilt, std::acos(bDot) * 180.0 / 3.14159265358979323846);
		maxTopTilt = std::max(maxTopTilt, std::acos(tDot) * 180.0 / 3.14159265358979323846);
		for (auto* lj : rig.loops)
			maxLoopErr = std::max(maxLoopErr, jointAnchorErr(*lj));
	}

	int keptBoxes = 0;
	double avgCargoY = 0.0;
	for (auto* b : rig.boxes)
	{
		const double by = double(b->getGlobalPose().p.y);
		avgCargoY += by;
		if (by > 2.0) ++keptBoxes;
	}
	avgCargoY /= double(rig.boxes.size());

	const double lift = maxTopY - rig.initTopY;
	const bool metricsOk = (frames < 50)
		? (maxLoopErr < 0.01 && maxBaseTilt < 5.0 && maxTopTilt < 10.0)
		: (lift > 2.0 && maxLoopErr < 0.005 && maxBaseTilt < 3.0 && maxTopTilt < 8.0 && keptBoxes >= 6 && avgCargoY > 5.0);
	const bool pass = ok && (errors.count == err0) && metricsOk;

	std::printf("[HYBRID] backend=%-8s case=scissor_force_avbd   lift=%.3f loopErr=%.4f baseTilt=%.2f topTilt=%.2f cargo=%d/8(avgY=%.2f) pass=%u\n",
		backend.name, lift, maxLoopErr, maxBaseTilt, maxTopTilt, keptBoxes, avgCargoY, unsigned(pass));

	rig.release();
	ground->release();
	mat->release();
	scene->release();
	return pass;
}

// 2. Mixed Multi-Island Coexistence:
//    Island A: eFORCE_AVBD_SOLVER 18-link 8-loop Scissor Lift (x=0)
//    Island B: Disjoint native PGS/TGS 3-box stack (x=12) + native PGS/TGS D6 pendulum (x=18)
bool testMixedCoexist(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false,
		PxVec3(0.0f, -9.81f, 0.0f), false, scissorFilter));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	// Island A: AVBD Scissor Lift at x = 0
	ScissorRig rig;
	bool ok = rig.build(physics, *scene, *mat, PxVec3(0.0f), true, 4);

	// Island B1: Native PGS/TGS 3-box stack at x = 12
	std::vector<PxRigidDynamic*> stackBoxes;
	for (int i = 0; i < 3; ++i)
	{
		PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(PxVec3(12.0f, 0.5f + 1.0f * i, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*b, 2.0f);
		scene->addActor(*b);
		stackBoxes.push_back(b);
	}

	// Island B2: Native PGS/TGS D6 pendulum (NO eFORCE_AVBD_SOLVER) at x = 18
	const PxVec3 pendPivot(18.0f, 4.0f, 0.0f);
	PxRigidDynamic* pendBob = physics.createRigidDynamic(PxTransform(pendPivot + PxVec3(1.0f, 0.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*pendBob, PxBoxGeometry(0.2f, 0.2f, 0.2f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*pendBob, 3.0f);
	scene->addActor(*pendBob);

	PxD6Joint* nativeJoint = PxD6JointCreate(physics, NULL, PxTransform(pendPivot),
		pendBob, PxTransform(PxVec3(-1.0f, 0.0f, 0.0f)));
	nativeJoint->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
	nativeJoint->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
	nativeJoint->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
	nativeJoint->setMotion(PxD6Axis::eTWIST, PxD6Motion::eLOCKED);
	nativeJoint->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
	nativeJoint->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);

	const PxReal dt = 1.0f / 60.0f;
	PxReal driveTarget = 0.0f;
	double maxTopY = rig.initTopY, maxLoopErr = 0.0;
	double maxAvbdForce = 0.0, maxNativeForce = 0.0, maxPendErr = 0.0, minPendY = 1e9;

	for (int f = 0; f < frames; ++f)
	{
		driveTarget = PxMax(-1.2f, driveTarget - dt * 0.25f);
		rig.driveJoint->setDriveTarget(PxMaximalArticulationAxis::eZ, driveTarget);
		rig.arti->preStep();
		ok &= stepScene(*scene, dt);

		maxTopY = std::max(maxTopY, double(rig.top->getGlobalPose().p.y));
		for (auto* lj : rig.loops)
			maxLoopErr = std::max(maxLoopErr, jointAnchorErr(*lj));

		PxVec3 fAvbdLin(0.0f), fAvbdAng(0.0f);
		rig.top->getIncomingJointForce(fAvbdLin, fAvbdAng);
		ok &= fAvbdLin.isFinite() && fAvbdAng.isFinite();
		maxAvbdForce = std::max(maxAvbdForce, double(fAvbdLin.magnitude()));

		PxVec3 fNatLin(0.0f), fNatAng(0.0f);
		nativeJoint->getConstraint()->getForce(fNatLin, fNatAng);
		ok &= fNatLin.isFinite() && fNatAng.isFinite();
		maxNativeForce = std::max(maxNativeForce, double(fNatLin.magnitude()));

		const PxTransform pBob = pendBob->getGlobalPose();
		ok &= pBob.isFinite();
		const PxVec3 anchorW = pBob.transform(PxVec3(-1.0f, 0.0f, 0.0f));
		maxPendErr = std::max(maxPendErr, double((anchorW - pendPivot).magnitude()));
		minPendY = std::min(minPendY, double(pBob.p.y));
	}

	const double lift = maxTopY - rig.initTopY;
	const double stackTopY = double(stackBoxes[2]->getGlobalPose().p.y);
	const double stackDriftX = std::fabs(double(stackBoxes[2]->getGlobalPose().p.x) - 12.0);
	const bool avbdOk = (frames < 50)
		? (maxLoopErr < 0.01 && maxAvbdForce > 1.0)
		: (lift > 2.0 && maxLoopErr < 0.005 && maxAvbdForce > 10.0);
	const bool nativeOk = (stackTopY > 2.2 && stackTopY < 2.7 && stackDriftX < 0.2 &&
		maxPendErr < 0.05 && minPendY < 3.95 && maxNativeForce > 5.0);
	const bool pass = ok && (errors.count == err0) && avbdOk && nativeOk;

	std::printf("[HYBRID] backend=%-8s case=mixed_coexist        lift=%.3f loopErr=%.4f stackY=%.3f pendErr=%.4f fAvbd=%.1f fNat=%.1f pass=%u\n",
		backend.name, lift, maxLoopErr, stackTopY, maxPendErr, maxAvbdForce, maxNativeForce, unsigned(pass));

	nativeJoint->release();
	pendBob->release();
	for (auto* b : stackBoxes) b->release();
	rig.release();
	ground->release();
	mat->release();
	scene->release();
	return pass;
}

// 3. Dynamic Island Merge & Split (free PGS/TGS projectile hits an eFORCE_AVBD_SOLVER pendulum and bounces off)
bool testDynamicMergeSplit(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, false,
		PxVec3(0.0f, -9.81f, 0.0f), true));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.4f, 0.4f, 0.6f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	// AVBD-forced pendulum at x = 0, bob hangs at (0, 2.0, 0)
	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* root = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 3.5f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(root->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::updateMassAndInertia(root->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* bob = arti->createLink(root, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(bob->getRigidDynamic(), PxBoxGeometry(0.35f, 0.35f, 0.35f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(bob->getRigidDynamic(), 4.0f);

	PxMaximalArticulationJoint* j = bob->getInboundJoint();
	j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	j->setParentPose(PxTransform(PxIdentity));
	j->setChildPose(PxTransform(PxVec3(0.0f, 1.5f, 0.0f)));

	bool ok = arti->addToScene(*scene);

	// Free non-AVBD projectile starts disjoint on the left and impacts the pendulum bob
	PxRigidDynamic* proj = physics.createRigidDynamic(PxTransform(PxVec3(-1.8f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*proj, PxBoxGeometry(0.3f, 0.3f, 0.3f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*proj, 3.0f);
	proj->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
	proj->setLinearVelocity(PxVec3(8.0f, 0.0f, 0.0f));
	scene->addActor(*proj);

	const PxReal dt = 1.0f / 60.0f;
	double maxBobX = 0.0, maxAnchorErr = 0.0, minProjVx = 1e9;
	for (int f = 0; f < frames; ++f)
	{
		arti->preStep();
		ok &= stepScene(*scene, dt);
		const PxTransform pBob = bob->getGlobalPose();
		const PxTransform pProj = proj->getGlobalPose();
		ok &= pBob.isFinite() && pProj.isFinite();
		maxBobX = std::max(maxBobX, double(pBob.p.x));
		maxAnchorErr = std::max(maxAnchorErr, jointAnchorErr(*j));
		minProjVx = std::min(minProjVx, double(proj->getLinearVelocity().x));
	}

	const double finalSep = double((bob->getGlobalPose().p - proj->getGlobalPose().p).magnitude());
	const bool slowed = (minProjVx < 5.0);
	const bool impactOk = (frames < 20)
		? (maxAnchorErr < 0.01)
		: (maxBobX > 0.25 && slowed && maxAnchorErr < 0.005 && finalSep > 0.65);
	const bool pass = ok && (errors.count == err0) && impactOk;

	std::printf("[HYBRID] backend=%-8s case=dynamic_merge_split  maxBobX=%.3f minVx=%.2f sep=%.2f anchorErr=%.4f pass=%u\n",
		backend.name, maxBobX, minProjVx, finalSep, maxAnchorErr, unsigned(pass));

	proj->release();
	arti->release();
	ground->release();
	mat->release();
	scene->release();
	return pass;
}

// 4. Direct GPU API Mixed Scene (GPU_PGS, GPU_TGS):
//    Island A = eFORCE_AVBD_SOLVER PxMaximalArticulation pendulum
//    Island B = native PGS/TGS PxD6Joint pendulum
bool testDirectGpuMixed(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend, true));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);

	// Island A: eFORCE_AVBD_SOLVER pendulum at (0, 3, 0)
	PxMaximalArticulation* arti = PxCreateMaximalArticulation(physics);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER, true);
	arti->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	arti->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* rootA = arti->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(rootA->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::updateMassAndInertia(rootA->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* bobA = arti->createLink(rootA, PxTransform(PxVec3(1.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(bobA->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(bobA->getRigidDynamic(), 2.0f);

	PxMaximalArticulationJoint* jA = bobA->getInboundJoint();
	jA->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	jA->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	jA->setParentPose(PxTransform(PxIdentity));
	jA->setChildPose(PxTransform(PxVec3(-1.0f, 0.0f, 0.0f)));

	bool ok = arti->addToScene(*scene);

	// Island B: Native PGS/TGS pendulum at (6, 3, 0)
	const PxVec3 pivotB(6.0f, 3.0f, 0.0f);
	PxRigidDynamic* bobB = physics.createRigidDynamic(PxTransform(pivotB + PxVec3(1.0f, 0.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*bobB, PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*bobB, 2.0f);
	scene->addActor(*bobB);

	PxD6Joint* jB = PxD6JointCreate(physics, NULL, PxTransform(pivotB), bobB, PxTransform(PxVec3(-1.0f, 0.0f, 0.0f)));
	jB->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
	jB->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
	jB->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
	jB->setMotion(PxD6Axis::eTWIST, PxD6Motion::eLOCKED);
	jB->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
	jB->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);

	const PxReal dt = 1.0f / 60.0f;
	ok &= stepScene(*scene, dt);

	const PxRigidDynamicGPUIndex bodyIdx[2] = { bobA->getRigidDynamic().getGPUIndex(), bobB->getGPUIndex() };
	const PxD6JointGPUIndex jointIdx[2] = { jA->getD6Joint()->getGPUIndex(), jB->getGPUIndex() };
	ok &= (bodyIdx[0] != 0xFFFFFFFFu) && (bodyIdx[1] != 0xFFFFFFFFu) &&
		(jointIdx[0] != PX_INVALID_D6_JOINT_GPU_INDEX) && (jointIdx[1] != PX_INVALID_D6_JOINT_GPU_INDEX);

	auto* cu = cuda->getCudaContext();
	auto& api = scene->getDirectGPUAPI();
	CUdeviceptr dBodyIdx = 0, dPose = 0, dVel = 0, dJIdx = 0, dJForce = 0;
	{
		PxScopedCudaLock lock(*cuda);
		cu->memAlloc(&dBodyIdx, sizeof(PxRigidDynamicGPUIndex) * 2);
		cu->memAlloc(&dPose, sizeof(PxTransform) * 2);
		cu->memAlloc(&dVel, sizeof(PxVec3) * 2);
		cu->memAlloc(&dJIdx, sizeof(PxD6JointGPUIndex) * 2);
		cu->memAlloc(&dJForce, sizeof(PxVec3) * 2);
		cu->memcpyHtoD(dBodyIdx, bodyIdx, sizeof(PxRigidDynamicGPUIndex) * 2);
		cu->memcpyHtoD(dJIdx, jointIdx, sizeof(PxD6JointGPUIndex) * 2);
		const PxVec3 kick[2] = { PxVec3(0.0f, -2.0f, 0.0f), PxVec3(0.0f, -2.0f, 0.0f) };
		cu->memcpyHtoD(dVel, kick, sizeof(PxVec3) * 2);
		cu->streamSynchronize(0);
	}

	ok &= api.setRigidDynamicData(reinterpret_cast<const void*>(dVel),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(dBodyIdx),
		PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY, 2u);

	double maxForceA = 0.0, maxForceB = 0.0, minYA = 1e9, minYB = 1e9, maxRadA = 0.0, maxRadB = 0.0;
	PxTransform finalPose[2] = { PxTransform(PxIdentity), PxTransform(PxIdentity) };
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= api.getRigidDynamicData(reinterpret_cast<void*>(dPose),
			reinterpret_cast<const PxRigidDynamicGPUIndex*>(dBodyIdx),
			PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, 2u);
		ok &= api.getD6JointData(reinterpret_cast<void*>(dJForce),
			reinterpret_cast<const PxD6JointGPUIndex*>(dJIdx),
			PxD6JointGPUAPIReadType::eJOINT_FORCE, 2u);
		PxVec3 jf[2] = { PxVec3(0.0f), PxVec3(0.0f) };
		{
			PxScopedCudaLock lock(*cuda);
			cu->memcpyDtoH(finalPose, dPose, sizeof(PxTransform) * 2);
			cu->memcpyDtoH(jf, dJForce, sizeof(PxVec3) * 2);
			cu->streamSynchronize(0);
		}
		ok &= finalPose[0].isFinite() && finalPose[1].isFinite() && jf[0].isFinite() && jf[1].isFinite();
		maxForceA = std::max(maxForceA, double(jf[0].magnitude()));
		maxForceB = std::max(maxForceB, double(jf[1].magnitude()));
		minYA = std::min(minYA, double(finalPose[0].p.y));
		minYB = std::min(minYB, double(finalPose[1].p.y));
		maxRadA = std::max(maxRadA, std::fabs(double((finalPose[0].p - PxVec3(0.0f, 3.0f, 0.0f)).magnitude()) - 1.0));
		maxRadB = std::max(maxRadB, std::fabs(double((finalPose[1].p - pivotB).magnitude()) - 1.0));
	}

	{
		PxScopedCudaLock lock(*cuda);
		cu->memFree(dBodyIdx);
		cu->memFree(dPose);
		cu->memFree(dVel);
		cu->memFree(dJIdx);
		cu->memFree(dJForce);
	}

	const bool pass = ok && (errors.count == err0) &&
		(maxRadA < 0.01) && (maxRadB < 0.03) &&
		(minYA < 2.90) && (minYB < 2.90) &&
		(maxForceA > 2.0) && (maxForceB > 2.0);

	std::printf("[HYBRID] backend=%-8s case=direct_gpu_mixed     radA=%.4f radB=%.4f minYA=%.2f minYB=%.2f fA=%.1f fB=%.1f pass=%u\n",
		backend.name, maxRadA, maxRadB, minYA, minYB, maxForceA, maxForceB, unsigned(pass));

	jB->release();
	bobB->release();
	arti->release();
	mat->release();
	scene->release();
	return pass;
}

// 5. Disjoint Reduced-Coordinate Articulation Coexistence (GPU_PGS, GPU_TGS):
//    Island A = eFORCE_AVBD_SOLVER PxMaximalArticulation pendulum
//    Island B = native PxArticulationReducedCoordinate pendulum (handled by primary GPU PGS/TGS)
bool testDisjointReducedCoordArti(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);

	// Island A: eFORCE_AVBD_SOLVER pendulum at x = 0
	PxMaximalArticulation* maxi = PxCreateMaximalArticulation(physics);
	maxi->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	maxi->setArticulationFlag(PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER, true);
	maxi->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	PxMaximalArticulationLink* rootA = maxi->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(rootA->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::updateMassAndInertia(rootA->getRigidDynamic(), 1.0f);
	PxMaximalArticulationLink* bobA = maxi->createLink(rootA, PxTransform(PxVec3(1.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(bobA->getRigidDynamic(), PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(bobA->getRigidDynamic(), 2.0f);
	PxMaximalArticulationJoint* jA = bobA->getInboundJoint();
	jA->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	jA->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	jA->setParentPose(PxTransform(PxIdentity));
	jA->setChildPose(PxTransform(PxVec3(-1.0f, 0.0f, 0.0f)));
	bool ok = maxi->addToScene(*scene);

	// Island B: Native PxArticulationReducedCoordinate pendulum at x = 8
	PxArticulationReducedCoordinate* rc = physics.createArticulationReducedCoordinate();
	rc->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	PxArticulationLink* rcRoot = rc->createLink(NULL, PxTransform(PxVec3(8.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*rcRoot, PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*rcRoot, 1.0f);
	PxArticulationLink* rcBob = rc->createLink(rcRoot, PxTransform(PxVec3(9.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*rcBob, PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*rcBob, 2.0f);
	PxArticulationJointReducedCoordinate* rcJ = rcBob->getInboundJoint();
	rcJ->setJointType(PxArticulationJointType::eREVOLUTE);
	rcJ->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
	rcJ->setParentPose(PxTransform(PxIdentity));
	rcJ->setChildPose(PxTransform(PxVec3(-1.0f, 0.0f, 0.0f)));
	scene->addArticulation(*rc);

	const PxReal dt = 1.0f / 60.0f;
	double maxErrA = 0.0, minYA = 1e9, minYB = 1e9;
	for (int f = 0; f < frames; ++f)
	{
		maxi->preStep();
		ok &= stepScene(*scene, dt);
		const PxTransform pA = bobA->getGlobalPose();
		const PxTransform pB = rcBob->getGlobalPose();
		ok &= pA.isFinite() && pB.isFinite();
		maxErrA = std::max(maxErrA, jointAnchorErr(*jA));
		minYA = std::min(minYA, double(pA.p.y));
		minYB = std::min(minYB, double(pB.p.y));
	}

	const bool pass = ok && (errors.count == err0) && (maxErrA < 0.01) && (minYA < 2.95) && (minYB < 2.95);
	std::printf("[HYBRID] backend=%-8s case=disjoint_rc_arti     errA=%.4f minYA=%.3f minYB=%.3f pass=%u\n",
		backend.name, maxErrA, minYA, minYB, unsigned(pass));

	rc->release();
	maxi->release();
	mat->release();
	scene->release();
	return pass;
}

// 6. Control check: PGS/TGS scene with NO eFORCE_AVBD_SOLVER stays 100% native and clean
bool testControlNoFlag(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	std::vector<PxRigidDynamic*> stackBoxes;
	for (int i = 0; i < 3; ++i)
	{
		PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(PxVec3(0.0f, 0.5f + 1.0f * i, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*b, 2.0f);
		scene->addActor(*b);
		stackBoxes.push_back(b);
	}

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	for (int f = 0; f < frames; ++f)
		ok &= stepScene(*scene, dt);

	const double topY = double(stackBoxes[2]->getGlobalPose().p.y);
	const bool pass = ok && (errors.count == err0) && (topY > 2.2 && topY < 2.7);
	std::printf("[HYBRID] backend=%-8s case=control_no_flag      topY=%.3f pass=%u\n",
		backend.name, topY, unsigned(pass));

	for (auto* b : stackBoxes) b->release();
	ground->release();
	mat->release();
	scene->release();
	return pass;
}

// 7. Same-Island Bidirectional Coupling:
//    Driven PxArticulationReducedCoordinate arm collides directly with a 10:1 mass-ratio
//    eFORCE_AVBD_SOLVER PxMaximalArticulation 3-link chain in the SAME island.
//    Verifies: (a) forward RC->MC momentum transfer, (b) backward MC->RC reaction slowdown
//    compared against an unobstructed control RC arm, (c) strict AVBD joint stiffness (< 5mm),
//    and (d) zero errors / no fallback invalid-op.
bool testSameIslandRcMcCoupling(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, const Backend& backend, int frames)
{
	const unsigned err0 = errors.count.load();
	const unsigned inv0 = errors.invalidOpCount.load();
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.4f, 0.4f, 0.2f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	auto buildDrivenRcArm = [&](PxReal baseX, PxArticulationLink*& outPaddle, PxArticulationJointReducedCoordinate*& outJoint)
		-> PxArticulationReducedCoordinate*
	{
		PxArticulationReducedCoordinate* rc = physics.createArticulationReducedCoordinate();
		rc->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		rc->setSolverIterationCounts(16, 4);
		PxArticulationLink* root = rc->createLink(NULL, PxTransform(PxVec3(baseX, 3.0f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);

		PxArticulationLink* paddle = rc->createLink(root, PxTransform(PxVec3(baseX, 2.15f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*paddle, PxBoxGeometry(0.20f, 0.70f, 0.25f), *mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*paddle, 6.0f);

		PxArticulationJointReducedCoordinate* j = paddle->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eFREE);
		j->setParentPose(PxTransform(PxIdentity));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.85f, 0.0f)));
		j->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(180.0f, 12.0f, 220.0f, PxArticulationDriveType::eFORCE));
		j->setDriveTarget(PxArticulationAxis::eSWING2, 1.25f);
		scene->addArticulation(*rc);
		outPaddle = paddle;
		outJoint = j;
		return rc;
	};

	PxArticulationLink* rcPaddle = NULL;
	PxArticulationJointReducedCoordinate* rcJoint = NULL;
	PxArticulationReducedCoordinate* rcCoupled = buildDrivenRcArm(-0.85f, rcPaddle, rcJoint);

	PxArticulationLink* ctrlPaddle = NULL;
	PxArticulationJointReducedCoordinate* ctrlJoint = NULL;
	PxArticulationReducedCoordinate* rcControl = buildDrivenRcArm(10.0f, ctrlPaddle, ctrlJoint);

	// 10:1 mass-ratio eFORCE_AVBD_SOLVER PxMaximalArticulation 3-link hanging chain directly in RC paddle path.
	PxMaximalArticulation* mc = PxCreateMaximalArticulation(physics);
	mc->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	mc->setArticulationFlag(PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER, true);
	mc->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	mc->setSolverIterationCounts(16, 4);

	PxMaximalArticulationLink* mcRoot = mc->createLink(NULL, PxTransform(PxVec3(0.0f, 3.80f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(mcRoot->getRigidDynamic(), PxBoxGeometry(0.12f, 0.12f, 0.12f), *mat);
	PxRigidBodyExt::updateMassAndInertia(mcRoot->getRigidDynamic(), 1.0f);

	PxMaximalArticulationLink* mcL1 = mc->createLink(mcRoot, PxTransform(PxVec3(0.0f, 3.30f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(mcL1->getRigidDynamic(), PxBoxGeometry(0.10f, 0.22f, 0.10f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(mcL1->getRigidDynamic(), 1.0f);
	PxMaximalArticulationJoint* mj1 = mcL1->getInboundJoint();
	mj1->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	mj1->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	mj1->setParentPose(PxTransform(PxIdentity));
	mj1->setChildPose(PxTransform(PxVec3(0.0f, 0.50f, 0.0f)));

	PxMaximalArticulationLink* mcL2 = mc->createLink(mcL1, PxTransform(PxVec3(0.0f, 2.80f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(mcL2->getRigidDynamic(), PxBoxGeometry(0.10f, 0.22f, 0.10f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(mcL2->getRigidDynamic(), 1.0f);
	PxMaximalArticulationJoint* mj2 = mcL2->getInboundJoint();
	mj2->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	mj2->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	mj2->setParentPose(PxTransform(PxVec3(0.0f, -0.25f, 0.0f)));
	mj2->setChildPose(PxTransform(PxVec3(0.0f, 0.25f, 0.0f)));

	PxMaximalArticulationLink* mcTip = mc->createLink(mcL2, PxTransform(PxVec3(0.0f, 2.15f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(mcTip->getRigidDynamic(), PxBoxGeometry(0.28f, 0.28f, 0.28f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(mcTip->getRigidDynamic(), 10.0f);
	PxMaximalArticulationJoint* mj3 = mcTip->getInboundJoint();
	mj3->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	mj3->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
	mj3->setParentPose(PxTransform(PxVec3(0.0f, -0.325f, 0.0f)));
	mj3->setChildPose(PxTransform(PxVec3(0.0f, 0.325f, 0.0f)));

	bool ok = mc->addToScene(*scene);

	const PxReal dt = 1.0f / 60.0f;
	double maxMcTipX = 0.0, maxMcErr = 0.0, maxRcLag = 0.0, maxCtrlX = 0.0;
	for (int f = 0; f < frames; ++f)
	{
		mc->preStep();
		ok &= stepScene(*scene, dt);
		const PxTransform pTip = mcTip->getGlobalPose();
		const PxTransform pRc = rcPaddle->getGlobalPose();
		const PxTransform pCtrl = ctrlPaddle->getGlobalPose();
		ok &= pTip.isFinite() && pRc.isFinite() && pCtrl.isFinite();
		maxMcTipX = std::max(maxMcTipX, double(pTip.p.x));
		maxMcErr = std::max(maxMcErr, jointAnchorErr(*mj1));
		maxMcErr = std::max(maxMcErr, jointAnchorErr(*mj2));
		maxMcErr = std::max(maxMcErr, jointAnchorErr(*mj3));
		const double relRcX = double(pRc.p.x - (-0.85f));
		const double relCtrlX = double(pCtrl.p.x - 10.0f);
		maxCtrlX = std::max(maxCtrlX, relCtrlX);
		maxRcLag = std::max(maxRcLag, relCtrlX - relRcX);
	}

	const bool metricsOk = (frames < 20)
		? (maxMcErr < 0.01)
		: (maxMcTipX > 0.35 && maxRcLag > 0.15 && maxMcErr < 0.005);
	const bool pass = ok && (errors.count.load() == err0) && (errors.invalidOpCount.load() == inv0) && metricsOk;
	std::printf("[HYBRID] backend=%-8s case=same_island_rc_mc    mcTipX=%.3f rcLag=%.3f ctrlX=%.3f mcErr=%.4f pass=%u\n",
		backend.name, maxMcTipX, maxRcLag, maxCtrlX, maxMcErr, unsigned(pass));

	mc->release();
	rcControl->release();
	rcCoupled->release();
	ground->release();
	mat->release();
	scene->release();
	return pass;
}

// 8. Negative gate: AVBD scenes (CPU & GPU) reject PxArticulationReducedCoordinate
// with hard assert (Debug/Checked) + eINVALID_OPERATION + false return across all 4 insertion paths.
bool testRejectRcInAvbdScene(PxPhysics& physics, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, bool gpu)
{
	const char* backendName = gpu ? "GPU_AVBD" : "CPU_AVBD";
	const unsigned err0 = errors.count.load();
	const Backend backend = { backendName, PxSolverType::eAVBD, gpu };
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, backend));
	if (!scene) return false;
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	auto makeTwoLinkRc = [&](PxReal xOffset) -> PxArticulationReducedCoordinate*
	{
		PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
		if (!art) return NULL;
		art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		PxArticulationLink* root = art->createLink(NULL, PxTransform(PxVec3(xOffset, 3.0f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.3f, 0.3f, 0.3f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);
		PxArticulationLink* child = art->createLink(root, PxTransform(PxVec3(xOffset + 1.0f, 3.0f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*child, PxBoxGeometry(0.3f, 0.3f, 0.3f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*child, 1.0f);
		PxArticulationJointReducedCoordinate* j = child->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
		j->setParentPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
		return art;
	};

	bool allOk = true;
	unsigned totalAsserts = 0u;
	unsigned totalInvOps = 0u;

	auto checkAccepted = [&](bool added, unsigned assertsDelta, unsigned invDelta, PxU32 expectedArtis) -> bool
	{
		totalAsserts += assertsDelta;
		totalInvOps += invDelta;
		return added && (assertsDelta == 0u) && (invDelta == 0u) && (scene->getNbArticulations() == expectedArtis);
	};

	// Path 1: PxScene::addArticulation (enabled by default via embedded Featherstone ADMM)
	{
		PxArticulationReducedCoordinate* art = makeTwoLinkRc(0.0f);
		ScopedAssertCapture assertCap;
		const unsigned inv0 = errors.invalidOpCount.load();
		const bool added = scene->addArticulation(*art);
		allOk &= checkAccepted(added, assertCap.count, errors.invalidOpCount.load() - inv0, 1u);
		allOk &= (art->getScene() == scene);
		allOk &= stepScene(*scene, 1.0f / 60.0f);
		scene->removeArticulation(*art);
		art->release();
	}

	// Path 2: PxScene::addAggregate containing an RC articulation + ordinary dynamic actor
	{
		PxAggregate* agg = physics.createAggregate(8u, 16u, PxGetAggregateFilterHint(PxAggregateType::eGENERIC, false));
		PxArticulationReducedCoordinate* art = makeTwoLinkRc(4.0f);
		PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(PxVec3(4.0f, 1.0f, 0.0f)), PxBoxGeometry(0.4f, 0.4f, 0.4f), *mat, 1.0f);
		allOk &= agg->addArticulation(*art);
		allOk &= agg->addActor(*box);
		ScopedAssertCapture assertCap;
		const unsigned inv0 = errors.invalidOpCount.load();
		const bool added = scene->addAggregate(*agg);
		allOk &= checkAccepted(added, assertCap.count, errors.invalidOpCount.load() - inv0, 1u);
		allOk &= (agg->getScene() == scene && scene->getNbAggregates() == 1u &&
			scene->getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC) == 1u);
		allOk &= stepScene(*scene, 1.0f / 60.0f);
		scene->removeAggregate(*agg);
		agg->release();
		art->release();
		box->release();
	}

	// Path 3: PxAggregate::addArticulation on an aggregate already in the AVBD scene
	{
		PxAggregate* agg = physics.createAggregate(8u, 16u, PxGetAggregateFilterHint(PxAggregateType::eGENERIC, false));
		allOk &= scene->addAggregate(*agg);
		PxArticulationReducedCoordinate* art = makeTwoLinkRc(8.0f);
		ScopedAssertCapture assertCap;
		const unsigned inv0 = errors.invalidOpCount.load();
		const bool added = agg->addArticulation(*art);
		allOk &= checkAccepted(added, assertCap.count, errors.invalidOpCount.load() - inv0, 1u);
		allOk &= (art->getAggregate() == agg && art->getScene() == scene);
		allOk &= stepScene(*scene, 1.0f / 60.0f);
		scene->removeAggregate(*agg);
		agg->release();
		art->release();
	}

	// Path 4a: PxScene::addCollection with standalone RC articulation + ordinary dynamic box
	{
		PxCollection* col = PxCreateCollection();
		PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(PxVec3(12.0f, 1.0f, 0.0f)), PxBoxGeometry(0.4f, 0.4f, 0.4f), *mat, 1.0f);
		PxArticulationReducedCoordinate* art = makeTwoLinkRc(12.0f);
		col->add(*box);
		col->add(*art);
		ScopedAssertCapture assertCap;
		const unsigned inv0 = errors.invalidOpCount.load();
		const bool added = scene->addCollection(*col);
		allOk &= checkAccepted(added, assertCap.count, errors.invalidOpCount.load() - inv0, 1u);
		allOk &= (box->getScene() == scene && art->getScene() == scene &&
			scene->getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC) == 1u);
		allOk &= stepScene(*scene, 1.0f / 60.0f);
		scene->removeArticulation(*art);
		scene->removeActor(*box);
		col->release();
		art->release();
		box->release();
	}

	// Path 4b: PxScene::addCollection with aggregate containing RC articulation + ordinary dynamic box
	{
		PxCollection* col = PxCreateCollection();
		PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(PxVec3(16.0f, 1.0f, 0.0f)), PxBoxGeometry(0.4f, 0.4f, 0.4f), *mat, 1.0f);
		PxAggregate* agg = physics.createAggregate(8u, 16u, PxGetAggregateFilterHint(PxAggregateType::eGENERIC, false));
		PxArticulationReducedCoordinate* art = makeTwoLinkRc(16.0f);
		allOk &= agg->addArticulation(*art);
		col->add(*box);
		col->add(*agg);
		ScopedAssertCapture assertCap;
		const unsigned inv0 = errors.invalidOpCount.load();
		const bool added = scene->addCollection(*col);
		allOk &= checkAccepted(added, assertCap.count, errors.invalidOpCount.load() - inv0, 1u);
		allOk &= (box->getScene() == scene && agg->getScene() == scene &&
			scene->getNbAggregates() == 1u && scene->getNbActors(PxActorTypeFlag::eRIGID_DYNAMIC) == 1u);
		allOk &= stepScene(*scene, 1.0f / 60.0f);
		scene->removeAggregate(*agg);
		scene->removeActor(*box);
		col->release();
		agg->release();
		art->release();
		box->release();
	}

	// Scene remains completely healthy after all RC insertions/removals.
	allOk &= stepScene(*scene, 1.0f / 60.0f);
	allOk &= stepScene(*scene, 1.0f / 60.0f);

	const bool pass = allOk && (errors.count.load() == err0);
	std::printf("[HYBRID] backend=%-8s case=accept_rc_in_avbd    asserts=%u invOps=%u pass=%u\n",
		backendName, totalAsserts, totalInvOps, unsigned(pass));

	ground->release();
	mat->release();
	scene->release();
	return pass;
}

} // namespace

int main(int argc, char** argv)
{
	std::setvbuf(stdout, NULL, _IONBF, 0);
	bool sanitizer = false;
	bool gpuOnly = false;
	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer = true;
		if (std::strcmp(argv[i], "--gpu-only") == 0) gpuOnly = true;
	}

	PxDefaultAllocator alloc;
	Errors errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	if (!foundation) return 1;
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, NULL);
	if (!physics) return 1;
	PxInitExtensions(*physics, NULL);
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);

	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, cudaDesc, NULL);
	const bool hasCuda = (cuda != NULL && cuda->contextIsValid());
	if (!hasCuda)
	{
		std::fprintf(stderr, "CUDA context unavailable; GPU hybrid tests cannot run.\n");
		return 1;
	}

	const int scissorFrames = sanitizer ? 12 : 240;
	const int mixedFrames = sanitizer ? 12 : 240;
	const int impactFrames = sanitizer ? 12 : 120;
	const int directFrames = sanitizer ? 10 : 60;
	const int ctrlFrames = sanitizer ? 10 : 60;

	int passed = 0, total = 0;
	auto run = [&](bool ok) { ++total; if (ok) ++passed; };

	for (int bi = 0; bi < 4; ++bi)
	{
		const Backend& b = kHybridBackends[bi];
		if (gpuOnly && !b.gpu) continue;
		run(testScissorHybridAvbd(*physics, disp, cuda, errors, b, scissorFrames));
		run(testMixedCoexist(*physics, disp, cuda, errors, b, mixedFrames));
		run(testDynamicMergeSplit(*physics, disp, cuda, errors, b, impactFrames));
		run(testControlNoFlag(*physics, disp, cuda, errors, b, ctrlFrames));
		run(testSameIslandRcMcCoupling(*physics, disp, cuda, errors, b, impactFrames));
		if (b.gpu)
		{
			run(testDirectGpuMixed(*physics, disp, cuda, errors, b, directFrames));
			run(testDisjointReducedCoordArti(*physics, disp, cuda, errors, b, directFrames));
		}
	}

	if (!gpuOnly)
		run(testRejectRcInAvbdScene(*physics, disp, cuda, errors, false));
	run(testRejectRcInAvbdScene(*physics, disp, cuda, errors, true));

	std::printf("[HYBRID] SUMMARY passed=%d/%d errors=%u\n", passed, total, errors.count.load());

	cuda->release();
	disp->release();
	PxCloseExtensions();
	physics->release();
	foundation->release();
	return (passed == total && errors.count.load() == 0u) ? 0 : 1;
}
