// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Phase 2 PoC verification suite for GPU AVBD <-> Native PxgArticulationCore
// (Featherstone) embedded ADMM / Block-GS coupling
// (enabled via PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE=1).

#include "PxPhysicsAPI.h"
#include "PxDirectGPUAPI.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableSurfaceExt.h"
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

static void setEnvFlag(const char* name, const char* value)
{
#ifdef _WIN32
	_putenv_s(name, value ? value : "");
#else
	if (value && value[0]) setenv(name, value, 1);
	else unsetenv(name);
#endif
}

static bool stepScene(PxScene& scene, PxReal dt)
{
	scene.simulate(dt);
	PxU32 err = 0;
	return scene.fetchResults(true, &err) && err == 0u;
}

static PxReal computeMaxArticJointDrift(PxArticulationReducedCoordinate& art)
{
	const PxU32 nbLinks = art.getNbLinks();
	std::vector<PxArticulationLink*> links(nbLinks);
	art.getLinks(links.data(), nbLinks);
	PxReal maxDrift = 0.0f;
	for (PxU32 i = 1; i < nbLinks; ++i)
	{
		PxArticulationLink* child = links[i];
		PxArticulationJointReducedCoordinate* joint = child->getInboundJoint();
		if (!joint) continue;
		PxArticulationLink& parent = joint->getParentArticulationLink();
		const PxTransform pPose = parent.getGlobalPose();
		const PxTransform cPose = child->getGlobalPose();
		const PxVec3 anchorP = pPose.transform(joint->getParentPose().p);
		const PxVec3 anchorC = cPose.transform(joint->getChildPose().p);
		const PxReal drift = (anchorP - anchorC).magnitude();
		if (drift > maxDrift) maxDrift = drift;
	}
	return maxDrift;
}

static bool checkArticFinite(PxArticulationReducedCoordinate& art, PxReal& maxSpeedOut)
{
	const PxU32 nbLinks = art.getNbLinks();
	std::vector<PxArticulationLink*> links(nbLinks);
	art.getLinks(links.data(), nbLinks);
	for (PxU32 i = 0; i < nbLinks; ++i)
	{
		const PxTransform t = links[i]->getGlobalPose();
		const PxVec3 v = links[i]->getLinearVelocity();
		const PxVec3 w = links[i]->getAngularVelocity();
		if (!t.isSane() || !v.isFinite() || !w.isFinite())
			return false;
		maxSpeedOut = PxMax(maxSpeedOut, v.magnitude());
	}
	return true;
}

static PxScene* createGpuScene(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	PxSolverType::Enum solver, bool directGpu = false, PxVec3 gravity = PxVec3(0.0f, -9.81f, 0.0f),
	bool enableFeatherstone = true)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = gravity;
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = solver;
	desc.cudaContextManager = cuda;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS | PxSceneFlag::eDISABLE_SLEEPING;
	if (!enableFeatherstone)
		desc.avbdConfig.flags.clear(PxAvbdConfigFlag::eENABLE_FEATHERSTONE_COUPLING);
	if (directGpu)
		desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	desc.gpuDynamicsConfig.maxRigidContactCount = 512 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 128 * 1024;
	return physics.createScene(desc);
}

// -----------------------------------------------------------------------------
// Probe 0: Verify GPU embedded Featherstone coupling is ENABLED by default
//          and per-scene PxAvbdConfig opt-out triggers the rejection gate
//          cleanly without affecting concurrent scenes in the same process.
// -----------------------------------------------------------------------------
static bool runProbe0DefaultGate(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	PxScene* sceneOff = createGpuScene(physics, disp, cuda, PxSolverType::eAVBD, false, PxVec3(0.0f, -9.81f, 0.0f), false);
	PxArticulationReducedCoordinate* artOff = physics.createArticulationReducedCoordinate();
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxArticulationLink* rootOff = artOff->createLink(NULL, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*rootOff, PxBoxGeometry(0.2f, 0.2f, 0.2f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*rootOff, 1.0f);

	errors.suppressExpectedInvalidOp = true;
	const unsigned invBefore = errors.invalidOpCount.load();
	unsigned assertsOff = 0;
	bool addedOff = false;
	{
		ScopedAssertCapture cap;
		addedOff = sceneOff->addArticulation(*artOff);
		assertsOff = cap.count;
	}
	errors.suppressExpectedInvalidOp = false;
	const unsigned invDelta = errors.invalidOpCount.load() - invBefore;
	artOff->release();
	sceneOff->release();

	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	PxScene* sceneOn = createGpuScene(physics, disp, cuda, PxSolverType::eAVBD);
	PxArticulationReducedCoordinate* artOn = physics.createArticulationReducedCoordinate();
	PxArticulationLink* rootOn = artOn->createLink(NULL, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*rootOn, PxBoxGeometry(0.2f, 0.2f, 0.2f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*rootOn, 1.0f);

	unsigned assertsOn = 0;
	const unsigned errBefore = errors.count.load();
	bool addedOn = false;
	{
		ScopedAssertCapture cap;
		addedOn = sceneOn->addArticulation(*artOn);
		assertsOn = cap.count;
	}
	bool stepOk = addedOn && stepScene(*sceneOn, 1.0f / 60.0f);
	const unsigned errDeltaOn = errors.count.load() - errBefore;
	artOn->release();
	sceneOn->release();
	mat->release();

	const bool pass = (!addedOff && invDelta >= 1u && assertsOff >= 1u) &&
		(addedOn && stepOk && assertsOn == 0u && errDeltaOn == 0u);
	std::printf("[PROBE_0_GPU_GATE] status=%s addedOff=%u invOff=%u assertsOff=%u addedOn=%u stepOk=%u assertsOn=%u errOn=%u\n",
		pass ? "PASS" : "FAIL", unsigned(addedOff), invDelta, assertsOff,
		unsigned(addedOn), unsigned(stepOk), assertsOn, errDeltaOn);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 1: Animation pipeline fidelity vs native GPU_TGS
//          6-link fixBase RC arm with stiff PD drive + limit + armature +
//          fixed tendon + mimic joint tracking a sinusoidal animation curve.
// -----------------------------------------------------------------------------
struct AnimTrace
{
	std::vector<PxReal> finalAngles;
	PxReal maxDrift = 0.0f;
	PxReal maxSpeed = 0.0f;
	bool ok = true;
};

static AnimTrace runAnimArmGpu(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, PxSolverType::Enum solver)
{
	AnimTrace out;
	PxScene* scene = createGpuScene(physics, disp, cuda, solver);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	const PxU32 kLinks = 6;
	const PxReal halfLen = 0.25f;
	std::vector<PxArticulationLink*> links(kLinks, NULL);
	std::vector<PxArticulationJointReducedCoordinate*> joints(kLinks, NULL);

	links[0] = art->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*links[0], PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*links[0], 5.0f);

	for (PxU32 i = 1; i < kLinks; ++i)
	{
		const PxVec3 pos(PxReal(i) * (2.0f * halfLen), 3.0f, 0.0f);
		links[i] = art->createLink(links[i - 1], PxTransform(pos));
		PxRigidActorExt::createExclusiveShape(*links[i], PxBoxGeometry(halfLen * 0.9f, 0.08f, 0.08f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*links[i], 2.0f);

		PxArticulationJointReducedCoordinate* j = links[i]->getInboundJoint();
		joints[i] = j;
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(PxVec3(i == 1 ? 0.15f : halfLen, 0.0f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(-halfLen, 0.0f, 0.0f)));
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-1.0f, 1.0f));
		j->setArmature(PxArticulationAxis::eSWING2, 0.05f);
		if (i < 5)
		{
			PxArticulationDrive drive(800.0f, 60.0f, 5000.0f, PxArticulationDriveType::eFORCE);
			j->setDriveParams(PxArticulationAxis::eSWING2, drive);
		}
	}

	PxArticulationFixedTendon* tendon = art->createFixedTendon();
	tendon->setStiffness(40.0f);
	tendon->setDamping(4.0f);
	tendon->setRestLength(0.0f);
	PxArticulationTendonJoint* tj0 = tendon->createTendonJoint(NULL, PxArticulationAxis::eSWING2, 1.0f, 1.0f, links[1]);
	tendon->createTendonJoint(tj0, PxArticulationAxis::eSWING2, 1.0f, 1.0f, links[2]);

	art->createMimicJoint(*joints[5], PxArticulationAxis::eSWING2, *joints[4], PxArticulationAxis::eSWING2, -1.0f, 0.0f);

	scene->addArticulation(*art);

	const PxReal dt = 1.0f / 60.0f;
	for (PxU32 step = 0; step < 120; ++step)
	{
		const PxReal t = PxReal(step) * dt;
		for (PxU32 i = 1; i < 5; ++i)
		{
			const PxReal target = 0.55f * PxSin(2.5f * t + 0.4f * PxReal(i));
			joints[i]->setDriveTarget(PxArticulationAxis::eSWING2, target);
		}
		if (!stepScene(*scene, dt)) { out.ok = false; break; }
		if (!checkArticFinite(*art, out.maxSpeed)) { out.ok = false; break; }
		out.maxDrift = PxMax(out.maxDrift, computeMaxArticJointDrift(*art));
	}

	out.finalAngles.resize(kLinks - 1, 0.0f);
	for (PxU32 i = 1; i < kLinks; ++i)
		out.finalAngles[i - 1] = joints[i]->getJointPosition(PxArticulationAxis::eSWING2);

	art->release();
	scene->release();
	mat->release();
	return out;
}

static bool runProbe1AnimationFidelity(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const AnimTrace ref = runAnimArmGpu(physics, disp, cuda, PxSolverType::eTGS);
	const AnimTrace avbd = runAnimArmGpu(physics, disp, cuda, PxSolverType::eAVBD);
	PxReal maxAngleDiff = 0.0f;
	for (size_t i = 0; i < ref.finalAngles.size() && i < avbd.finalAngles.size(); ++i)
		maxAngleDiff = PxMax(maxAngleDiff, PxAbs(ref.finalAngles[i] - avbd.finalAngles[i]));
	const PxReal refMimicDiff = ref.finalAngles.size() >= 5
		? PxAbs(ref.finalAngles[4] - ref.finalAngles[3]) : 99.0f;
	const PxReal mimicDiff = avbd.finalAngles.size() >= 5
		? PxAbs(avbd.finalAngles[4] - avbd.finalAngles[3]) : 99.0f;
	const bool pass = ref.ok && avbd.ok && maxAngleDiff < 0.05f &&
		mimicDiff < PxMax(0.02f, refMimicDiff * 2.0f + 0.01f) && avbd.maxDrift < 1.0e-3f;
	std::printf("[PROBE_1_GPU_ANIM_FIDELITY] status=%s maxAngleDiffVsTGS=%.5f rad mimicDiff=%.5f (TGS=%.5f) maxDrift=%.6f m maxSpeed=%.3f\n",
		pass ? "PASS" : "FAIL", double(maxAngleDiff), double(mimicDiff), double(refMimicDiff), double(avbd.maxDrift), double(avbd.maxSpeed));
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 2a: Driven RC arm striking an AVBD 4-box stack + hanging 5-link MC chain
// -----------------------------------------------------------------------------
static bool runProbe2aStrikeRigidAndMC(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createGpuScene(physics, disp, cuda, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* l0 = art->createLink(NULL, PxTransform(PxVec3(0.0f, 1.1f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*l0, PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*l0, 10.0f);

	PxArticulationLink* l1 = art->createLink(l0, PxTransform(PxVec3(0.55f, 1.1f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*l1, PxBoxGeometry(0.4f, 0.12f, 0.12f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*l1, 5.0f);
	PxArticulationJointReducedCoordinate* j1 = l1->getInboundJoint();
	j1->setJointType(PxArticulationJointType::eREVOLUTE);
	j1->setParentPose(PxTransform(PxVec3(0.15f, 0.0f, 0.0f)));
	j1->setChildPose(PxTransform(PxVec3(-0.4f, 0.0f, 0.0f)));
	j1->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j1->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j1->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j1->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-1.4f, 1.4f));
	j1->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(1500.0f, 80.0f, 8000.0f, PxArticulationDriveType::eFORCE));
	j1->setJointPosition(PxArticulationAxis::eSWING1, -0.7f);

	PxArticulationLink* l2 = art->createLink(l1, PxTransform(PxVec3(1.35f, 1.1f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*l2, PxBoxGeometry(0.4f, 0.14f, 0.14f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*l2, 4.0f);
	PxArticulationJointReducedCoordinate* j2 = l2->getInboundJoint();
	j2->setJointType(PxArticulationJointType::eREVOLUTE);
	j2->setParentPose(PxTransform(PxVec3(0.4f, 0.0f, 0.0f)));
	j2->setChildPose(PxTransform(PxVec3(-0.4f, 0.0f, 0.0f)));
	j2->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j2->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j2->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j2->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-1.2f, 1.2f));
	j2->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(800.0f, 50.0f, 4000.0f, PxArticulationDriveType::eFORCE));

	scene->addArticulation(*art);

	std::vector<PxRigidDynamic*> stackBoxes;
	std::vector<PxVec3> stackInitPos;
	for (PxU32 i = 0; i < 4; ++i)
	{
		PxVec3 p(1.15f, 0.25f + PxReal(i) * 0.50f, 0.35f);
		PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(p), PxBoxGeometry(0.22f, 0.24f, 0.22f), *mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*box, 2.0f);
		scene->addActor(*box);
		stackBoxes.push_back(box);
		stackInitPos.push_back(p);
	}

	std::vector<PxRigidDynamic*> mcLinks;
	std::vector<PxSphericalJoint*> mcJoints;
	const PxReal mcHalf = 0.16f;
	for (PxU32 i = 0; i < 5; ++i)
	{
		PxVec3 p(1.25f, 2.2f - PxReal(i) * (2.0f * mcHalf), -0.35f);
		PxRigidDynamic* link = PxCreateDynamic(physics, PxTransform(p), PxBoxGeometry(0.08f, mcHalf * 0.9f, 0.08f), *mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*link, 1.0f);
		scene->addActor(*link);
		mcLinks.push_back(link);
		if (i == 0)
		{
			mcJoints.push_back(PxSphericalJointCreate(physics, NULL, PxTransform(PxVec3(1.25f, 2.2f + mcHalf, -0.35f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f))));
		}
		else
		{
			mcJoints.push_back(PxSphericalJointCreate(physics, mcLinks[i - 1], PxTransform(PxVec3(0.0f, -mcHalf, 0.0f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f))));
		}
	}

	PxReal maxArtDrift = 0.0f, maxSpeed = 0.0f, maxStackDisp = 0.0f, maxMcDisp = 0.0f, maxMcErr = 0.0f;
	bool finite = true;
	const PxReal dt = 1.0f / 60.0f;
	for (PxU32 step = 0; step < 120; ++step)
	{
		const PxReal target = (step < 60) ? 0.85f : -0.85f;
		j1->setDriveTarget(PxArticulationAxis::eSWING1, target);
		j2->setDriveTarget(PxArticulationAxis::eSWING1, 0.25f * target);
		if (!stepScene(*scene, dt)) { finite = false; break; }
		if (!checkArticFinite(*art, maxSpeed)) { finite = false; break; }
		maxArtDrift = PxMax(maxArtDrift, computeMaxArticJointDrift(*art));

		for (size_t i = 0; i < stackBoxes.size(); ++i)
		{
			const PxTransform t = stackBoxes[i]->getGlobalPose();
			const PxVec3 v = stackBoxes[i]->getLinearVelocity();
			if (!t.isSane() || !v.isFinite()) { finite = false; break; }
			maxSpeed = PxMax(maxSpeed, v.magnitude());
			maxStackDisp = PxMax(maxStackDisp, (t.p - stackInitPos[i]).magnitude());
		}
		for (size_t i = 0; i < mcLinks.size(); ++i)
		{
			const PxTransform t = mcLinks[i]->getGlobalPose();
			const PxVec3 v = mcLinks[i]->getLinearVelocity();
			if (!t.isSane() || !v.isFinite()) { finite = false; break; }
			maxSpeed = PxMax(maxSpeed, v.magnitude());
			maxMcDisp = PxMax(maxMcDisp, PxAbs(t.p.z - (-0.35f)) + PxAbs(t.p.x - 1.25f));
			if (i > 0)
			{
				const PxVec3 a0 = mcLinks[i - 1]->getGlobalPose().transform(PxVec3(0.0f, -mcHalf, 0.0f));
				const PxVec3 a1 = t.transform(PxVec3(0.0f, mcHalf, 0.0f));
				maxMcErr = PxMax(maxMcErr, (a0 - a1).magnitude());
			}
		}
		if (!finite) break;
	}

	const unsigned errDelta = errors.count.load() - errBefore;
	for (auto* sj : mcJoints) sj->release();
	art->release();
	scene->release();
	mat->release();

	const bool pass = finite && errDelta == 0u && maxSpeed < 50.0f && maxArtDrift < 1.0e-3f &&
		maxMcErr < 0.03f && maxStackDisp > 0.15f && maxMcDisp > 0.10f;
	std::printf("[PROBE_2A_GPU_STRIKE_RIGID_MC] status=%s maxArtDrift=%.6f maxMcErr=%.5f maxStackDisp=%.3f maxMcDisp=%.3f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(maxArtDrift), double(maxMcErr), double(maxStackDisp), double(maxMcDisp), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 2b: Saturated drive (low maxForce) + stiff drive slamming static wall
// -----------------------------------------------------------------------------
static bool runProbe2bDriveWallAndSaturation(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	bool allPass = true;
	const PxReal maxForces[3] = { 15.0f, 8000.0f, 15.0f };
	const PxReal armMasses[3] = { 2.0f, 2.0f, 0.2f };
	const char* labels[3] = { "SATURATED", "STIFF", "LIGHT_SAT" };

	for (int mode = 0; mode < 3; ++mode)
	{
		PxReal tgsMaxPen = 0.0f, tgsFinalPen = 0.0f;
		for (int solverIdx = 0; solverIdx < 2; ++solverIdx)
		{
			const PxSolverType::Enum solverType = (solverIdx == 0) ? PxSolverType::eTGS : PxSolverType::eAVBD;
			PxScene* scene = createGpuScene(physics, disp, cuda, solverType);
			PxMaterial* mat = physics.createMaterial(0.4f, 0.4f, 0.0f);
			PxRigidStatic* wall = PxCreateStatic(physics, PxTransform(PxVec3(0.8f, 1.0f, 0.65f)), PxBoxGeometry(1.0f, 1.0f, 0.50f), *mat);
			scene->addActor(*wall);

			PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
			art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
			art->setSolverIterationCounts(8, 2);

			PxArticulationLink* l0 = art->createLink(NULL, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
			PxRigidActorExt::createExclusiveShape(*l0, PxBoxGeometry(0.1f, 0.1f, 0.1f), *mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*l0, 5.0f);

			PxArticulationLink* l1 = art->createLink(l0, PxTransform(PxVec3(0.6f, 1.0f, 0.0f)));
			PxRigidActorExt::createExclusiveShape(*l1, PxBoxGeometry(0.5f, 0.1f, 0.1f), *mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*l1, armMasses[mode]);
			PxArticulationJointReducedCoordinate* j1 = l1->getInboundJoint();
			j1->setJointType(PxArticulationJointType::eREVOLUTE);
			j1->setParentPose(PxTransform(PxVec3(0.1f, 0.0f, 0.0f)));
			j1->setChildPose(PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
			j1->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
			j1->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eFREE);
			j1->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
			j1->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(2000.0f, 100.0f, maxForces[mode], PxArticulationDriveType::eFORCE));
			j1->setDriveTarget(PxArticulationAxis::eSWING1, -0.8f);

			scene->addArticulation(*art);

			PxReal maxSpeed = 0.0f, maxPen = 0.0f, finalPen = 0.0f, maxDrift = 0.0f;
			bool finite = true;
			for (PxU32 step = 0; step < 90; ++step)
			{
				if (!stepScene(*scene, 1.0f / 60.0f)) { finite = false; break; }
				if (!checkArticFinite(*art, maxSpeed)) { finite = false; break; }
				maxDrift = PxMax(maxDrift, computeMaxArticJointDrift(*art));
				const PxTransform t1 = l1->getGlobalPose();
				const PxVec3 tip = t1.transform(PxVec3(0.5f, 0.0f, 0.1f));
				const PxReal pen = tip.z - 0.15f;
				maxPen = PxMax(maxPen, pen);
				finalPen = pen;
			}
			if (solverIdx == 0)
			{
				tgsMaxPen = maxPen;
				tgsFinalPen = finalPen;
			}
			else
			{
				const bool pass = finite && maxSpeed < 20.0f && maxDrift < 1.0e-3f &&
					maxPen < PxMax(0.05f, tgsMaxPen + 0.03f) && finalPen < PxMax(0.03f, tgsFinalPen + 0.025f);
				allPass = allPass && pass;
				std::printf("[PROBE_2B_GPU_WALL_%s] status=%s maxPen=%.5f (TGS=%.5f) finalPen=%.5f (TGS=%.5f) maxDrift=%.6f maxSpeed=%.3f\n",
					labels[mode], pass ? "PASS" : "FAIL", double(maxPen), double(tgsMaxPen),
					double(finalPen), double(tgsFinalPen), double(maxDrift), double(maxSpeed));
			}
			art->release();
			scene->release();
			mat->release();
		}
	}
	return allPass && (errors.count.load() == errBefore);
}

// -----------------------------------------------------------------------------
// Probe 3a: High mass ratio 50:1 (50kg AVBD rigid block dropped on 1kg floating RC)
// -----------------------------------------------------------------------------
static bool runProbe3aMassRatio50to1(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createGpuScene(physics, disp, cuda, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.6f, 0.6f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* torso = art->createLink(NULL, PxTransform(PxVec3(0.0f, 0.26f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*torso, PxBoxGeometry(0.25f, 0.25f, 0.25f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*torso, 0.6f);

	for (int side = -1; side <= 1; side += 2)
	{
		PxArticulationLink* limb = art->createLink(torso, PxTransform(PxVec3(PxReal(side) * 0.50f, 0.26f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*limb, PxBoxGeometry(0.22f, 0.18f, 0.18f), *mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*limb, 0.2f);
		PxArticulationJointReducedCoordinate* j = limb->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(PxVec3(PxReal(side) * 0.25f, 0.0f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(-PxReal(side) * 0.25f, 0.0f, 0.0f)));
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-0.6f, 0.6f));
		j->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(40.0f, 6.0f, 200.0f, PxArticulationDriveType::eFORCE));
	}
	scene->addArticulation(*art);

	PxRigidDynamic* heavy = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 1.6f, 0.0f)), PxBoxGeometry(0.35f, 0.35f, 0.35f), *mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*heavy, 50.0f);
	scene->addActor(*heavy);

	PxReal maxSpeed = 0.0f, maxDrift = 0.0f, minTorsoY = 100.0f;
	bool finite = true;
	for (PxU32 step = 0; step < 180; ++step)
	{
		if (!stepScene(*scene, 1.0f / 60.0f)) { finite = false; break; }
		if (!checkArticFinite(*art, maxSpeed)) { finite = false; break; }
		maxDrift = PxMax(maxDrift, computeMaxArticJointDrift(*art));
		const PxTransform ht = heavy->getGlobalPose();
		const PxVec3 hv = heavy->getLinearVelocity();
		if (!ht.isSane() || !hv.isFinite()) { finite = false; break; }
		maxSpeed = PxMax(maxSpeed, hv.magnitude());
		minTorsoY = PxMin(minTorsoY, torso->getGlobalPose().p.y);
	}
	const PxReal finalTorsoY = torso->getGlobalPose().p.y;
	const PxReal finalHeavyY = heavy->getGlobalPose().p.y;
	const unsigned errDelta = errors.count.load() - errBefore;

	art->release();
	scene->release();
	mat->release();

	const bool pass = finite && errDelta == 0u && maxSpeed < 25.0f && maxDrift < 1.0e-3f &&
		minTorsoY > 0.15f && finalHeavyY > 0.65f;
	std::printf("[PROBE_3A_GPU_MASS_50_TO_1] status=%s minTorsoY=%.4f finalTorsoY=%.4f finalHeavyY=%.4f maxDrift=%.6f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(minTorsoY), double(finalTorsoY), double(finalHeavyY), double(maxDrift), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 3b: Floating RC character landing on AVBD MC spring-hinged bridge plank
// -----------------------------------------------------------------------------
static bool runProbe3bRcOnMcBridge(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createGpuScene(physics, disp, cuda, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.6f, 0.6f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	PxRigidDynamic* plank = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), PxBoxGeometry(1.5f, 0.10f, 0.6f), *mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*plank, 8.0f);
	scene->addActor(*plank);

	PxD6Joint* jLeft = PxD6JointCreate(physics, NULL, PxTransform(PxVec3(-1.4f, 2.0f, 0.0f)), plank, PxTransform(PxVec3(-1.4f, 0.0f, 0.0f)));
	jLeft->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
	jLeft->setMotion(PxD6Axis::eY, PxD6Motion::eFREE);
	jLeft->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
	jLeft->setDrive(PxD6Drive::eY, PxD6JointDrive(600.0f, 60.0f, PX_MAX_F32, false));

	PxD6Joint* jRight = PxD6JointCreate(physics, NULL, PxTransform(PxVec3(1.4f, 2.0f, 0.0f)), plank, PxTransform(PxVec3(1.4f, 0.0f, 0.0f)));
	jRight->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
	jRight->setMotion(PxD6Axis::eY, PxD6Motion::eFREE);
	jRight->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
	jRight->setDrive(PxD6Drive::eY, PxD6JointDrive(600.0f, 60.0f, PX_MAX_F32, false));

	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	art->setSolverIterationCounts(8, 2);
	PxArticulationLink* body = art->createLink(NULL, PxTransform(PxVec3(0.0f, 2.75f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*body, PxBoxGeometry(0.25f, 0.25f, 0.25f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*body, 6.0f);
	for (int s = -1; s <= 1; s += 2)
	{
		PxArticulationLink* leg = art->createLink(body, PxTransform(PxVec3(PxReal(s) * 0.25f, 2.40f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*leg, PxBoxGeometry(0.10f, 0.15f, 0.10f), *mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*leg, 2.0f);
		PxArticulationJointReducedCoordinate* j = leg->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(PxVec3(PxReal(s) * 0.25f, -0.25f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.15f, 0.0f)));
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-0.3f, 0.3f));
		j->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(300.0f, 30.0f, 2000.0f, PxArticulationDriveType::eFORCE));
	}
	scene->addArticulation(*art);

	PxReal maxSpeed = 0.0f, maxDrift = 0.0f;
	bool finite = true;
	for (PxU32 step = 0; step < 180; ++step)
	{
		if (!stepScene(*scene, 1.0f / 60.0f)) { finite = false; break; }
		if (!checkArticFinite(*art, maxSpeed)) { finite = false; break; }
		maxDrift = PxMax(maxDrift, computeMaxArticJointDrift(*art));
		const PxTransform pt = plank->getGlobalPose();
		const PxVec3 pv = plank->getLinearVelocity();
		if (!pt.isSane() || !pv.isFinite()) { finite = false; break; }
		maxSpeed = PxMax(maxSpeed, pv.magnitude());
	}
	const PxReal finalPlankY = plank->getGlobalPose().p.y;
	const PxReal finalBodyY = body->getGlobalPose().p.y;
	const PxReal finalPlankSpeed = plank->getLinearVelocity().magnitude();
	const unsigned errDelta = errors.count.load() - errBefore;

	jLeft->release();
	jRight->release();
	art->release();
	scene->release();
	mat->release();

	const bool pass = finite && errDelta == 0u && maxSpeed < 20.0f && maxDrift < 1.0e-3f &&
		finalPlankY > 1.65f && finalPlankY < 1.98f && finalBodyY > finalPlankY + 0.30f && finalPlankSpeed < 0.5f;
	std::printf("[PROBE_3B_GPU_RC_ON_MC_BRIDGE] status=%s plankY=%.4f bodyY=%.4f plankSpeed=%.4f maxDrift=%.6f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(finalPlankY), double(finalBodyY), double(finalPlankSpeed), double(maxDrift), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 5: Cross-domain bilateral joint - driven RC arm holding a 4-link AVBD
//          MC flail attached directly to the RC hand via PxSphericalJoint!
// -----------------------------------------------------------------------------
static bool runProbe5RcHoldingMcFlail(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createGpuScene(physics, disp, cuda, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);

	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* l0 = art->createLink(NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*l0, PxBoxGeometry(0.12f, 0.12f, 0.12f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*l0, 5.0f);

	PxArticulationLink* hand = art->createLink(l0, PxTransform(PxVec3(0.55f, 3.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*hand, PxBoxGeometry(0.4f, 0.08f, 0.08f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*hand, 3.0f);
	PxArticulationJointReducedCoordinate* j1 = hand->getInboundJoint();
	j1->setJointType(PxArticulationJointType::eREVOLUTE);
	j1->setParentPose(PxTransform(PxVec3(0.12f, 0.0f, 0.0f)));
	j1->setChildPose(PxTransform(PxVec3(-0.4f, 0.0f, 0.0f)));
	j1->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j1->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
	j1->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
	j1->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-1.2f, 1.2f));
	j1->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(600.0f, 45.0f, 3000.0f, PxArticulationDriveType::eFORCE));

	scene->addArticulation(*art);

	const PxReal mcHalf = 0.15f;
	std::vector<PxRigidDynamic*> flail;
	std::vector<PxSphericalJoint*> joints;
	const PxVec3 tipWorld(0.95f, 3.0f, 0.0f);
	for (int i = 0; i < 4; ++i)
	{
		const PxVec3 p = tipWorld + PxVec3(0.0f, -mcHalf - PxReal(i) * (2.0f * mcHalf), 0.0f);
		PxRigidDynamic* link = PxCreateDynamic(physics, PxTransform(p),
			(i == 3) ? static_cast<const PxGeometry&>(PxSphereGeometry(0.14f))
			         : static_cast<const PxGeometry&>(PxBoxGeometry(0.06f, mcHalf * 0.85f, 0.06f)),
			*mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*link, (i == 3) ? 3.0f : 0.6f);
		scene->addActor(*link);
		flail.push_back(link);
		if (i == 0)
		{
			joints.push_back(PxSphericalJointCreate(physics, hand, PxTransform(PxVec3(0.4f, 0.0f, 0.0f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f))));
		}
		else
		{
			joints.push_back(PxSphericalJointCreate(physics, flail[i - 1], PxTransform(PxVec3(0.0f, -mcHalf, 0.0f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f))));
		}
	}

	PxReal maxArtDrift = 0.0f, maxAttachErr = 0.0f, maxFlailErr = 0.0f, maxSpeed = 0.0f;
	bool finite = true;
	const PxReal dt = 1.0f / 60.0f;
	for (PxU32 step = 0; step < 120; ++step)
	{
		const PxReal t = PxReal(step) * dt;
		j1->setDriveTarget(PxArticulationAxis::eSWING2, 0.7f * PxSin(3.0f * t));
		if (!stepScene(*scene, dt)) { finite = false; break; }
		if (!checkArticFinite(*art, maxSpeed)) { finite = false; break; }
		maxArtDrift = PxMax(maxArtDrift, computeMaxArticJointDrift(*art));

		const PxVec3 handAnchor = hand->getGlobalPose().transform(PxVec3(0.4f, 0.0f, 0.0f));
		const PxVec3 link0Anchor = flail[0]->getGlobalPose().transform(PxVec3(0.0f, mcHalf, 0.0f));
		maxAttachErr = PxMax(maxAttachErr, (handAnchor - link0Anchor).magnitude());
		for (size_t i = 0; i < flail.size(); ++i)
		{
			if (!flail[i]->getGlobalPose().isSane() || !flail[i]->getLinearVelocity().isFinite())
			{
				finite = false;
				break;
			}
			maxSpeed = PxMax(maxSpeed, flail[i]->getLinearVelocity().magnitude());
			if (i > 0)
			{
				const PxVec3 a0 = flail[i - 1]->getGlobalPose().transform(PxVec3(0.0f, -mcHalf, 0.0f));
				const PxVec3 a1 = flail[i]->getGlobalPose().transform(PxVec3(0.0f, mcHalf, 0.0f));
				maxFlailErr = PxMax(maxFlailErr, (a0 - a1).magnitude());
			}
		}
		if (!finite) break;
	}

	const unsigned errDelta = errors.count.load() - errBefore;
	for (auto* sj : joints) sj->release();
	art->release();
	scene->release();
	mat->release();

	const bool pass = finite && errDelta == 0u && maxSpeed < 25.0f && maxArtDrift < 1.0e-3f &&
		maxAttachErr < 0.015f && maxFlailErr < 0.015f;
	std::printf("[PROBE_5_GPU_RC_HOLDING_MC_FLAIL] status=%s maxArtDrift=%.6f maxAttachErr=%.5f maxFlailErr=%.5f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(maxArtDrift), double(maxAttachErr), double(maxFlailErr), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 6: Direct-GPU API (setArticulationData / getArticulationData) fidelity
//          comparing GPU_AVBD against GPU_TGS with eENABLE_DIRECT_GPU_API.
// -----------------------------------------------------------------------------
struct DirectGpuTrace
{
	std::vector<PxReal> jointPos;
	std::vector<PxTransform> linkPoses;
	bool ok = true;
};

static DirectGpuTrace runDirectGpuArm(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, PxSolverType::Enum solver, PxU32 posIters = 8u)
{
	DirectGpuTrace out;
	PxScene* scene = createGpuScene(physics, disp, cuda, solver, /*directGpu=*/true);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(posIters, 2);

	const PxU32 kLinks = 4;
	const PxReal halfLen = 0.25f;
	std::vector<PxArticulationLink*> links(kLinks, NULL);
	links[0] = art->createLink(NULL, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*links[0], PxBoxGeometry(0.12f, 0.12f, 0.12f), *mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*links[0], 5.0f);

	for (PxU32 i = 1; i < kLinks; ++i)
	{
		links[i] = art->createLink(links[i - 1], PxTransform(PxVec3(PxReal(i) * (2.0f * halfLen), 2.0f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*links[i], PxBoxGeometry(halfLen * 0.9f, 0.08f, 0.08f), *mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*links[i], 2.0f);
		PxArticulationJointReducedCoordinate* j = links[i]->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(PxVec3(i == 1 ? 0.12f : halfLen, 0.0f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(-halfLen, 0.0f, 0.0f)));
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-1.0f, 1.0f));
		j->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(800.0f, 60.0f, 4000.0f, PxArticulationDriveType::eFORCE));
	}
	scene->addArticulation(*art);

	// First step initializes GPU articulation structures before Direct GPU API use.
	const PxReal dt = 1.0f / 60.0f;
	if (!stepScene(*scene, dt)) { out.ok = false; art->release(); scene->release(); mat->release(); return out; }

	PxDirectGPUAPI& api = scene->getDirectGPUAPI();
	const PxArticulationGPUAPIMaxCounts counts = api.getArticulationGPUAPIMaxCounts();
	const PxArticulationGPUIndex hIdx = art->getGPUIndex();

	PxCudaContext* cu = cuda->getCudaContext();
	CUdeviceptr dIdx = 0, dTarget = 0, dPos = 0, dPoses = 0;
	{
		PxScopedCudaLock lock(*cuda);
		out.ok = counts.maxDofs >= kLinks - 1 && counts.maxLinks >= kLinks &&
			cu->memAlloc(&dIdx, sizeof(PxArticulationGPUIndex)) == 0 &&
			cu->memAlloc(&dTarget, sizeof(PxReal) * counts.maxDofs) == 0 &&
			cu->memAlloc(&dPos, sizeof(PxReal) * counts.maxDofs) == 0 &&
			cu->memAlloc(&dPoses, sizeof(PxTransform) * counts.maxLinks) == 0 &&
			cu->memcpyHtoD(dIdx, &hIdx, sizeof(PxArticulationGPUIndex)) == 0;
	}

	std::vector<PxReal> hTarget(counts.maxDofs, 0.0f);
	for (PxU32 step = 1; out.ok && step < 90; ++step)
	{
		const PxReal t = PxReal(step) * dt;
		for (PxU32 d = 0; d < counts.maxDofs; ++d)
			hTarget[d] = 0.5f * PxSin(2.5f * t + 0.4f * PxReal(d));
		{
			PxScopedCudaLock lock(*cuda);
			out.ok = cu->memcpyHtoD(dTarget, hTarget.data(), sizeof(PxReal) * counts.maxDofs) == 0;
		}
		if (!out.ok || !api.setArticulationData(reinterpret_cast<void*>(dTarget),
			reinterpret_cast<const PxArticulationGPUIndex*>(dIdx),
			PxArticulationGPUAPIWriteType::eJOINT_TARGET_POSITION, 1u))
		{
			out.ok = false;
			break;
		}
		if (!stepScene(*scene, dt)) { out.ok = false; break; }
	}

	out.jointPos.resize(counts.maxDofs, 0.0f);
	out.linkPoses.resize(counts.maxLinks, PxTransform(PxIdentity));
	if (out.ok)
	{
		out.ok = api.getArticulationData(reinterpret_cast<void*>(dPos),
				reinterpret_cast<const PxArticulationGPUIndex*>(dIdx),
				PxArticulationGPUAPIReadType::eJOINT_POSITION, 1u) &&
			api.getArticulationData(reinterpret_cast<void*>(dPoses),
				reinterpret_cast<const PxArticulationGPUIndex*>(dIdx),
				PxArticulationGPUAPIReadType::eLINK_GLOBAL_POSE, 1u);
		if (out.ok)
		{
			PxScopedCudaLock lock(*cuda);
			out.ok = cu->memcpyDtoH(out.jointPos.data(), dPos, sizeof(PxReal) * counts.maxDofs) == 0 &&
				cu->memcpyDtoH(out.linkPoses.data(), dPoses, sizeof(PxTransform) * counts.maxLinks) == 0;
		}
	}

	{
		PxScopedCudaLock lock(*cuda);
		if (dIdx) cu->memFree(dIdx);
		if (dTarget) cu->memFree(dTarget);
		if (dPos) cu->memFree(dPos);
		if (dPoses) cu->memFree(dPoses);
	}

	art->release();
	scene->release();
	mat->release();
	return out;
}

static bool runProbe6DirectGpuApi(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors,
	PxU32 requestedIterations)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	const DirectGpuTrace refPgs = runDirectGpuArm(physics, disp, cuda, PxSolverType::ePGS, 64u);
	const DirectGpuTrace refTgs = runDirectGpuArm(physics, disp, cuda, PxSolverType::eTGS, 8u);
	const DirectGpuTrace avbd = runDirectGpuArm(physics, disp, cuda, PxSolverType::eAVBD, requestedIterations);
	const unsigned errDelta = errors.count.load() - errBefore;
	// The arm has three joint coordinates and four links. GPU buffer capacities may be larger.
	const auto valid = [](const DirectGpuTrace& trace) {
		if (!trace.ok || trace.jointPos.size() < 3 || trace.linkPoses.size() < 4) return false;
		for (size_t i = 0; i < 3; ++i) if (!PxIsFinite(trace.jointPos[i])) return false;
		for (size_t i = 0; i < 4; ++i) if (!trace.linkPoses[i].isFinite()) return false;
		return true;
	};
	const bool covered = valid(refPgs) && valid(refTgs) && valid(avbd) && errDelta == 0u;
	PxReal maxAngleDiffPgs = 0.0f, maxPoseDiffPgs = 0.0f;
	PxReal maxAngleDiffTgs = 0.0f, maxPoseDiffTgs = 0.0f;
	for (size_t i = 0; covered && i < 3; ++i)
	{
		maxAngleDiffPgs = PxMax(maxAngleDiffPgs, PxAbs(refPgs.jointPos[i] - avbd.jointPos[i]));
		maxAngleDiffTgs = PxMax(maxAngleDiffTgs, PxAbs(refTgs.jointPos[i] - avbd.jointPos[i]));
	}
	for (size_t i = 0; covered && i < 4; ++i)
	{
		maxPoseDiffPgs = PxMax(maxPoseDiffPgs, (refPgs.linkPoses[i].p - avbd.linkPoses[i].p).magnitude());
		maxPoseDiffTgs = PxMax(maxPoseDiffTgs, (refTgs.linkPoses[i].p - avbd.linkPoses[i].p).magnitude());
	}
	const bool pass = covered &&
		maxAngleDiffPgs < 0.002f && maxPoseDiffPgs < 0.002f && maxAngleDiffTgs < 0.05f;
	std::printf("[DIRECT_FIDELITY] covered=%u requested=%u referencePGS=64 referenceTGS=8 quality=%u\n",
		unsigned(covered), requestedIterations, unsigned(pass));
	std::printf("[PROBE_6_GPU_DIRECT_API] status=%s diffVsPGS64=(%.6f rad, %.6f m) diffVsTGS=(%.5f rad, %.5f m) errs=%u\n",
		pass ? "PASS" : "FAIL", double(maxAngleDiffPgs), double(maxPoseDiffPgs),
		double(maxAngleDiffTgs), double(maxPoseDiffTgs), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 4: Animated RC skeleton arm coupled bidirectionally with GPU AVBD cloth
// -----------------------------------------------------------------------------
static bool runProbe4AnimatedRcVsAvbdCloth(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createGpuScene(physics, disp, cuda, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* shoulder = art->createLink(NULL, PxTransform(PxVec3(-0.9f, 1.6f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*shoulder, PxSphereGeometry(0.15f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*shoulder, 5.0f);

	PxArticulationLink* arm = art->createLink(shoulder, PxTransform(PxVec3(0.0f, 1.6f, 0.0f)));
	PxShape* armShape = PxRigidActorExt::createExclusiveShape(*arm, PxSphereGeometry(0.45f), *mat);
	armShape->setContactOffset(0.04f);
	armShape->setRestOffset(0.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*arm, 6.0f);
	PxArticulationJointReducedCoordinate* j = arm->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
	j->setChildPose(PxTransform(PxVec3(-0.9f, 0.0f, 0.0f)));
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-0.8f, 0.8f));
	j->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(800.0f, 60.0f, 4000.0f, PxArticulationDriveType::eFORCE));

	scene->addArticulation(*art);

	// 13x13 GPU AVBD cloth draped directly over the RC sphere arm at y = 2.35 m
	const PxU32 nx = 13u, nz = 13u;
	const PxReal sizeX = 2.4f, sizeZ = 2.4f;
	PxArray<PxVec3> verts;
	PxArray<PxU32> tris;
	verts.reserve(nx * nz);
	tris.reserve(6u * (nx - 1u) * (nz - 1u));
	for (PxU32 ix = 0u; ix < nx; ++ix)
	{
		for (PxU32 iz = 0u; iz < nz; ++iz)
		{
			const PxReal x = (PxReal(ix) / PxReal(nx - 1u) - 0.5f) * sizeX;
			const PxReal z = (PxReal(iz) / PxReal(nz - 1u) - 0.5f) * sizeZ;
			verts.pushBack(PxVec3(x, 0.0f, z));
		}
	}
	for (PxU32 ix = 1u; ix < nx; ++ix)
	{
		for (PxU32 iz = 1u; iz < nz; ++iz)
		{
			const PxU32 v00 = (ix - 1u) * nz + (iz - 1u);
			const PxU32 v10 = ix * nz + (iz - 1u);
			const PxU32 v01 = (ix - 1u) * nz + iz;
			const PxU32 v11 = ix * nz + iz;
			tris.pushBack(v00); tris.pushBack(v10); tris.pushBack(v01);
			tris.pushBack(v01); tris.pushBack(v10); tris.pushBack(v11);
		}
	}

	PxTriangleMeshDesc md;
	md.points.count = verts.size();
	md.points.stride = sizeof(PxVec3);
	md.points.data = verts.begin();
	md.triangles.count = tris.size() / 3u;
	md.triangles.stride = 3u * sizeof(PxU32);
	md.triangles.data = tris.begin();

	PxCookingParams cp(physics.getTolerancesScale());
	cp.meshWeldTolerance = 0.001f;
	cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
	cp.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
	cp.midphaseDesc = PxMeshMidPhase::eBVH34;
	cp.buildGPUData = true;
	cp.buildTriangleAdjacencies = false;
	PxTriangleMesh* mesh = PxCreateTriangleMesh(cp, md, physics.getPhysicsInsertionCallback());

	const PxReal thickness = 0.015f;
	const PxReal youngs = 1.0e6f;
	const PxReal bending = 0.2f;
	PxDeformableSurfaceMaterial* surfMat = physics.createDeformableSurfaceMaterial(
		youngs, 0.3f, 0.25f, thickness, bending, 0.0f, 0.0f);
	PxDeformableSurface* surface = physics.createDeformableSurface(*cuda);
	PxDeformableSurfaceMaterial* mats[] = { surfMat };
	PxShape* surfShape = physics.createShape(PxTriangleMeshGeometry(mesh), mats, 1, true,
		PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
	surfShape->setContactOffset(2.5f * thickness);
	surfShape->setRestOffset(thickness);
	surface->attachShape(*surfShape);
	surfShape->release();

	const PxU32 nbVerts = mesh->getNbVertices();
	PxVec4* pos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *cuda, nbVerts * 3u);
	PxVec4* vel = pos + nbVerts;
	PxVec4* rest = pos + 2u * nbVerts;
	const PxTransform clothXform(PxVec3(0.0f, 2.35f, 0.0f));
	const PxVec3* cv = mesh->getVertices();
	for (PxU32 k = 0u; k < nbVerts; ++k)
	{
		pos[k] = PxVec4(clothXform.transform(cv[k]), 1.0f);
		vel[k] = PxVec4(0.0f);
		rest[k] = PxVec4(cv[k], 0.0f);
	}
	PxDeformableSurfaceExt::distributeDensityToVertices(*surface, 100.0f, thickness, pos);

	surface->setSelfCollisionFilterDistance(thickness * 2.5f);
	surface->setSolverIterationCounts(4, 1);
	surface->setLinearDamping(0.0f);
	surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	surface->setMaxLinearVelocity(1000.0f);
	surface->setNbCollisionPairUpdatesPerTimestep(1);
	surface->setNbCollisionSubsteps(1);
	scene->addActor(*surface);
	PxDeformableSurfaceExt::copyToDevice(*surface, PxDeformableSurfaceDataFlag::eALL, nbVerts, pos, vel, rest);

	PxReal maxSpeed = 0.0f, maxDrift = 0.0f, minVertDistToArm = 100.0f;
	PxReal maxVertY = -100.0f, minVertY = 100.0f;
	bool finite = true;
	const PxReal dt = 1.0f / 60.0f;
	for (PxU32 step = 0u; step < 90u; ++step)
	{
		const PxReal t = PxReal(step) * dt;
		const PxReal target = (step < 30u) ? 0.0f : 0.45f * PxSin(2.2f * (t - 0.5f));
		j->setDriveTarget(PxArticulationAxis::eSWING1, target);
		if (!stepScene(*scene, dt)) { finite = false; break; }
		if (!checkArticFinite(*art, maxSpeed)) { finite = false; break; }
		maxDrift = PxMax(maxDrift, computeMaxArticJointDrift(*art));

		{
			PxScopedCudaLock lock(*cuda);
			auto* cu = cuda->getCudaContext();
			const size_t bytes = sizeof(PxVec4) * nbVerts;
			if (cu->memcpyDtoH(pos, reinterpret_cast<CUdeviceptr>(surface->getPositionInvMassBufferD()), bytes) != 0 ||
				cu->memcpyDtoH(vel, reinterpret_cast<CUdeviceptr>(surface->getVelocityBufferD()), bytes) != 0)
			{
				finite = false;
				break;
			}
		}

		const PxVec3 armCenter = arm->getGlobalPose().p;
		for (PxU32 i = 0u; i < nbVerts; ++i)
		{
			const PxVec3 vp = pos[i].getXYZ();
			const PxVec3 vv = vel[i].getXYZ();
			if (!vp.isFinite() || !vv.isFinite()) { finite = false; break; }
			maxSpeed = PxMax(maxSpeed, vv.magnitude());
			minVertDistToArm = PxMin(minVertDistToArm, (vp - armCenter).magnitude());
			if (step == 89u)
			{
				maxVertY = PxMax(maxVertY, vp.y);
				minVertY = PxMin(minVertY, vp.y);
			}
		}
		if (!finite) break;
	}

	const unsigned errDelta = errors.count.load() - errBefore;
	surface->release();
	PX_EXT_PINNED_MEMORY_FREE(*cuda, pos);
	mesh->release();
	surfMat->release();
	art->release();
	scene->release();
	mat->release();

	const bool pass = finite && errDelta == 0u && maxSpeed < 25.0f && maxDrift < 1.0e-3f &&
		minVertDistToArm > 0.40f && maxVertY > 1.95f && minVertY > -0.05f;
	std::printf("[PROBE_4_GPU_RC_VS_AVBD_CLOTH] status=%s minVertDist=%.4f (r=0.45) maxVertY=%.4f minVertY=%.4f maxDrift=%.6f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(minVertDistToArm), double(maxVertY), double(minVertY),
		double(maxDrift), double(maxSpeed), errDelta);
	return pass;
}

} // namespace

int main(int argc, char** argv)
{
	// Vary only the AVBD arm. Keep both references and the impact fixtures fixed.
	PxU32 directIterations = 8u;
	if (argc != 1)
	{
		if (argc != 3 || std::strcmp(argv[1], "--direct-iterations") != 0)
		{
			std::fprintf(stderr, "Expected --direct-iterations N (1-128).\n");
			return 2;
		}
		char* end = NULL;
		const unsigned long n = std::strtoul(argv[2], &end, 10);
		if (*argv[2] < '0' || *argv[2] > '9' || *end || !n || n > 128) return 2;
		directIterations = PxU32(n);
	}
	PxDefaultAllocator allocator;
	Errors errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
	if (!foundation) return 2;
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), true);
	if (!physics) return 2;
	PxInitExtensions(*physics, NULL);
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);

	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, cudaDesc);
	if (!cuda || !cuda->contextIsValid())
	{
		std::printf("CUDA context creation failed!\n");
		return 3;
	}

	int passed = 0;
	const int total = 9;
	passed += runProbe0DefaultGate(*physics, disp, cuda, errors) ? 1 : 0;
	passed += runProbe1AnimationFidelity(*physics, disp, cuda) ? 1 : 0;
	passed += runProbe2aStrikeRigidAndMC(*physics, disp, cuda, errors) ? 1 : 0;
	passed += runProbe2bDriveWallAndSaturation(*physics, disp, cuda, errors) ? 1 : 0;
	passed += runProbe3aMassRatio50to1(*physics, disp, cuda, errors) ? 1 : 0;
	passed += runProbe3bRcOnMcBridge(*physics, disp, cuda, errors) ? 1 : 0;
	passed += runProbe4AnimatedRcVsAvbdCloth(*physics, disp, cuda, errors) ? 1 : 0;
	passed += runProbe5RcHoldingMcFlail(*physics, disp, cuda, errors) ? 1 : 0;
	passed += runProbe6DirectGpuApi(*physics, disp, cuda, errors, directIterations) ? 1 : 0;

	std::printf("\nSUMMARY: %d/%d probes passed (totalErrors=%u)\n", passed, total, errors.count.load());

	cuda->release();
	disp->release();
	PxCloseExtensions();
	physics->release();
	foundation->release();
	return (passed == total) ? 0 : 1;
}
