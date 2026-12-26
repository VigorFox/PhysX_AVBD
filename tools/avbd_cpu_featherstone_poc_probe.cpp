// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Phase 1 PoC verification suite for CPU AVBD <-> Native Featherstone coupling
// (enabled via PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE=1).

#include "PxPhysicsAPI.h"
#include "extensions/PxDeformableSurfaceExt.h"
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
	scene.fetchResults(true, &err);
	return err == 0;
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

static PxScene* createCpuScene(PxPhysics& physics, PxCpuDispatcher* disp, PxSolverType::Enum solver,
	PxVec3 gravity = PxVec3(0.0f, -9.81f, 0.0f))
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = gravity;
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = solver;
	desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
	return physics.createScene(desc);
}

// -----------------------------------------------------------------------------
// Probe 0: Verify embedded Featherstone coupling is ENABLED by default (env unset),
//          and explicit opt-out via PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE=0 still
//          triggers the 2c87a012 rejection gate cleanly.
// -----------------------------------------------------------------------------
static bool runProbe0DefaultGate(PxPhysics& physics, PxCpuDispatcher* disp, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "0");
	PxScene* sceneOff = createCpuScene(physics, disp, PxSolverType::eAVBD);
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
	PxScene* sceneOn = createCpuScene(physics, disp, PxSolverType::eAVBD);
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
	std::printf("[PROBE_0_GATE] status=%s addedOff=%u invOff=%u assertsOff=%u addedOn=%u stepOk=%u assertsOn=%u errOn=%u\n",
		pass ? "PASS" : "FAIL", unsigned(addedOff), invDelta, assertsOff,
		unsigned(addedOn), unsigned(stepOk), assertsOn, errDeltaOn);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 1: Animation pipeline fidelity vs native TGS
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

static AnimTrace runAnimArm(PxPhysics& physics, PxCpuDispatcher* disp, PxSolverType::Enum solver)
{
	AnimTrace out;
	PxScene* scene = createCpuScene(physics, disp, solver);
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

	// Fixed tendon across links 1 -> 2 (tests native Featherstone tendon support).
	PxArticulationFixedTendon* tendon = art->createFixedTendon();
	tendon->setStiffness(40.0f);
	tendon->setDamping(4.0f);
	tendon->setRestLength(0.0f);
	PxArticulationTendonJoint* tj0 = tendon->createTendonJoint(NULL, PxArticulationAxis::eSWING2, 1.0f, 1.0f, links[1]);
	tendon->createTendonJoint(tj0, PxArticulationAxis::eSWING2, 1.0f, 1.0f, links[2]);

	// Mimic joint enforcing q5 + (-1.0)*q4 = 0 -> q5 == q4 (tests native Featherstone mimic joint support).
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

static bool runProbe1AnimationFidelity(PxPhysics& physics, PxCpuDispatcher* disp)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const AnimTrace ref = runAnimArm(physics, disp, PxSolverType::eTGS);
	const AnimTrace avbd = runAnimArm(physics, disp, PxSolverType::eAVBD);
	PxReal maxAngleDiff = 0.0f;
	for (size_t i = 0; i < ref.finalAngles.size() && i < avbd.finalAngles.size(); ++i)
		maxAngleDiff = PxMax(maxAngleDiff, PxAbs(ref.finalAngles[i] - avbd.finalAngles[i]));
	const PxReal refMimicDiff = ref.finalAngles.size() >= 5
		? PxAbs(ref.finalAngles[4] - ref.finalAngles[3]) : 99.0f;
	const PxReal mimicDiff = avbd.finalAngles.size() >= 5
		? PxAbs(avbd.finalAngles[4] - avbd.finalAngles[3]) : 99.0f;
	const bool pass = ref.ok && avbd.ok && maxAngleDiff < 0.05f && mimicDiff < PxMax(0.02f, refMimicDiff * 2.0f + 0.01f) && avbd.maxDrift < 1.0e-3f;
	std::printf("[PROBE_1_ANIM_FIDELITY] status=%s maxAngleDiffVsTGS=%.5f rad mimicDiff=%.5f (TGS=%.5f) maxDrift=%.6f m maxSpeed=%.3f\n",
		pass ? "PASS" : "FAIL", double(maxAngleDiff), double(mimicDiff), double(refMimicDiff), double(avbd.maxDrift), double(avbd.maxSpeed));
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 2a: Driven RC arm striking an AVBD 4-box stack + hanging 5-link MC chain
// -----------------------------------------------------------------------------
static bool runProbe2aStrikeRigidAndMC(PxPhysics& physics, PxCpuDispatcher* disp, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createCpuScene(physics, disp, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	// 3-link fixBase RC arm centered at (0, 1.1, 0), swinging around Y axis (eSWING1).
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

	// 4-box AVBD rigid stack placed in arm swing path at (1.15, *, 0.35).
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

	// Hanging 5-link AVBD maximal-coordinate chain at (1.25, *, -0.35).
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
			PxSphericalJoint* sj = PxSphericalJointCreate(physics, NULL, PxTransform(PxVec3(1.25f, 2.2f + mcHalf, -0.35f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f)));
			mcJoints.push_back(sj);
		}
		else
		{
			PxSphericalJoint* sj = PxSphericalJointCreate(physics, mcLinks[i - 1], PxTransform(PxVec3(0.0f, -mcHalf, 0.0f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f)));
			mcJoints.push_back(sj);
		}
	}

	PxReal maxArtDrift = 0.0f, maxSpeed = 0.0f, maxStackDisp = 0.0f, maxMcDisp = 0.0f, maxMcErr = 0.0f;
	bool finite = true;
	const PxReal dt = 1.0f / 60.0f;
	for (PxU32 step = 0; step < 120; ++step)
	{
		// Swing from -0.7 rad through 0 to +0.85 rad, then swing back to -0.85 rad to hit both stack and MC chain.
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
	std::printf("[PROBE_2A_STRIKE_RIGID_MC] status=%s maxArtDrift=%.6f maxMcErr=%.5f maxStackDisp=%.3f maxMcDisp=%.3f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(maxArtDrift), double(maxMcErr), double(maxStackDisp), double(maxMcDisp), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 2b: Saturated drive (low maxForce) + stiff drive slamming static wall
// -----------------------------------------------------------------------------
static bool runProbe2bDriveWallAndSaturation(PxPhysics& physics, PxCpuDispatcher* disp, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	bool allPass = true;
	// Test 3 wall-strike regimes:
	//   [0] SATURATED (2 kg arm, low maxForce=15 N*m -> hits maxForce cliff)
	//   [1] STIFF     (2 kg arm, high stiffness=2000, maxForce=8000 N*m)
	//   [2] LIGHT_SAT (0.2 kg light arm, low maxForce=15 N*m -> brutal saturation cliff)
	const PxReal maxForces[3] = { 15.0f, 8000.0f, 15.0f };
	const PxReal armMasses[3] = { 2.0f, 2.0f, 0.2f };
	const char* labels[3] = { "SATURATED", "STIFF", "LIGHT_SAT" };

	for (int mode = 0; mode < 3; ++mode)
	{
		PxReal tgsMaxPen = 0.0f, tgsFinalPen = 0.0f;
		for (int solverIdx = 0; solverIdx < 2; ++solverIdx)
		{
			const PxSolverType::Enum solverType = (solverIdx == 0) ? PxSolverType::eTGS : PxSolverType::eAVBD;
			PxScene* scene = createCpuScene(physics, disp, solverType);
			PxMaterial* mat = physics.createMaterial(0.4f, 0.4f, 0.0f);
			// Solid static wall with inner face at z = 0.15 (halfZ = 0.50 -> center at z = 0.65)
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
			// Drive hard into the wall (+z corresponds to negative Y rotation: -0.8 rad)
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
				std::printf("[PROBE_2B_WALL_%s] status=%s maxPen=%.5f (TGS=%.5f) finalPen=%.5f (TGS=%.5f) maxDrift=%.6f maxSpeed=%.3f\n",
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
static bool runProbe3aMassRatio50to1(PxPhysics& physics, PxCpuDispatcher* disp, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createCpuScene(physics, disp, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.6f, 0.6f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	// 1 kg floating-base 3-link RC character resting on ground (torso y=0.25, two arm links)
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

	// 50 kg heavy AVBD rigid block dropped directly onto the 1 kg RC character!
	PxRigidDynamic* heavy = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 1.6f, 0.0f)), PxBoxGeometry(0.35f, 0.35f, 0.35f), *mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*heavy, 50.0f);
	scene->addActor(*heavy);

	PxReal maxSpeed = 0.0f, maxDrift = 0.0f, minTorsoY = 100.0f, minHeavyY = 100.0f;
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
		minHeavyY = PxMin(minHeavyY, ht.p.y);
	}
	const PxReal finalTorsoY = torso->getGlobalPose().p.y;
	const PxReal finalHeavyY = heavy->getGlobalPose().p.y;
	const unsigned errDelta = errors.count.load() - errBefore;

	art->release();
	scene->release();
	mat->release();

	const bool pass = finite && errDelta == 0u && maxSpeed < 25.0f && maxDrift < 1.0e-3f &&
		minTorsoY > 0.15f && finalHeavyY > 0.65f;
	std::printf("[PROBE_3A_MASS_50_TO_1] status=%s minTorsoY=%.4f finalTorsoY=%.4f finalHeavyY=%.4f maxDrift=%.6f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(minTorsoY), double(finalTorsoY), double(finalHeavyY), double(maxDrift), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 3b: Floating RC character landing on AVBD MC spring-hinged bridge plank
// -----------------------------------------------------------------------------
static bool runProbe3bRcOnMcBridge(PxPhysics& physics, PxCpuDispatcher* disp, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createCpuScene(physics, disp, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.6f, 0.6f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	// Dynamic AVBD bridge plank suspended at y = 2.0 by two compliant D6 joints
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

	// 10 kg floating RC character dropped onto the plank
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

	// Expected equilibrium sag: total weight (18kg * 9.81 = 176.6N) / (2 * 600 N/m) = ~0.147 m -> plankY ~ 1.85 m
	const bool pass = finite && errDelta == 0u && maxSpeed < 20.0f && maxDrift < 1.0e-3f &&
		finalPlankY > 1.65f && finalPlankY < 1.98f && finalBodyY > finalPlankY + 0.30f && finalPlankSpeed < 0.5f;
	std::printf("[PROBE_3B_RC_ON_MC_BRIDGE] status=%s plankY=%.4f bodyY=%.4f plankSpeed=%.4f maxDrift=%.6f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(finalPlankY), double(finalBodyY), double(finalPlankSpeed), double(maxDrift), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 4: Animated RC skeleton arm coupled bidirectionally with CPU AVBD cloth
// -----------------------------------------------------------------------------
static bool runProbe4AnimatedRcVsAvbdCloth(PxPhysics& physics, PxCpuDispatcher* disp, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createCpuScene(physics, disp, PxSolverType::eAVBD);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* ground = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	// 2-link fixBase RC arm with sphere hand/forearm at y = 1.6m sweeping under draped cloth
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

	// Create 13x13 CPU AVBD cloth draped directly over the RC sphere arm at y = 2.35m
	const PxU32 width = 13, height = 13;
	const PxReal spacing = 0.2f;
	PxArray<PxVec3> vertices;
	PxArray<PxU32> triangles;
	vertices.reserve(width * height);
	triangles.reserve(6 * (width - 1) * (height - 1));
	for (PxU32 z = 0; z < height; ++z)
	{
		for (PxU32 x = 0; x < width; ++x)
		{
			vertices.pushBack(PxVec3(
				(PxReal(x) - 0.5f * PxReal(width - 1)) * spacing,
				2.35f,
				(PxReal(z) - 0.5f * PxReal(height - 1)) * spacing));
		}
	}
	for (PxU32 z = 0; z + 1 < height; ++z)
	{
		for (PxU32 x = 0; x + 1 < width; ++x)
		{
			const PxU32 v00 = z * width + x;
			const PxU32 v10 = v00 + 1;
			const PxU32 v01 = v00 + width;
			const PxU32 v11 = v01 + 1;
			if ((x + z) & 1)
			{
				triangles.pushBack(v00); triangles.pushBack(v01); triangles.pushBack(v11);
				triangles.pushBack(v00); triangles.pushBack(v11); triangles.pushBack(v10);
			}
			else
			{
				triangles.pushBack(v00); triangles.pushBack(v01); triangles.pushBack(v10);
				triangles.pushBack(v01); triangles.pushBack(v11); triangles.pushBack(v10);
			}
		}
	}
	PxTriangleMeshDesc desc;
	desc.points.count = vertices.size();
	desc.points.stride = sizeof(PxVec3);
	desc.points.data = vertices.begin();
	desc.triangles.count = triangles.size() / 3;
	desc.triangles.stride = 3 * sizeof(PxU32);
	desc.triangles.data = triangles.begin();
	PxCookingParams cooking(physics.getTolerancesScale());
	cooking.buildGPUData = false;
	cooking.buildTriangleAdjacencies = true;
	PxTriangleMesh* mesh = PxCreateTriangleMesh(cooking, desc, physics.getPhysicsInsertionCallback());

	const PxReal arealYoungs = 2.0e4f;
	const PxReal thickness = 0.02f;
	PxDeformableSurfaceMaterial* surfMat = physics.createDeformableSurfaceMaterial(
		arealYoungs / thickness, 0.3f, 0.25f, thickness, 0.2f);
	PxDeformableSurface* surface = physics.createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
	PxDeformableSurfaceMaterial* mats[] = { surfMat };
	PxShape* surfShape = physics.createShape(PxTriangleMeshGeometry(mesh), mats, 1, true,
		PxShapeFlag::eVISUALIZATION | PxShapeFlag::eSCENE_QUERY_SHAPE | PxShapeFlag::eSIMULATION_SHAPE);
	surfShape->setContactOffset(0.04f);
	surfShape->setRestOffset(0.01f);
	surface->attachShape(*surfShape);
	surfShape->release();

	PxVec4* posBuf = surface->getPositionInvMassBufferH();
	PxVec4* velBuf = surface->getVelocityBufferH();
	PxVec4* restBuf = surface->getRestPositionBufferH();
	const PxReal invMass = PxReal(vertices.size()) / 625.0f;
	for (PxU32 i = 0; i < vertices.size(); ++i)
	{
		posBuf[i] = PxVec4(vertices[i], invMass);
		velBuf[i] = PxVec4(0.0f);
		restBuf[i] = PxVec4(vertices[i], 0.0f);
	}
	surface->setLinearDamping(0.2f);
	surface->setSolverIterationCounts(8, 1);
	surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	surface->markDirty(PxDeformableSurfaceDataFlag::eALL);
	scene->addActor(*surface);

	PxReal maxSpeed = 0.0f, maxDrift = 0.0f, minVertDistToArm = 100.0f;
	PxReal maxVertY = -100.0f, minVertY = 100.0f;
	bool finite = true;
	const PxReal dt = 1.0f / 60.0f;
	for (PxU32 step = 0; step < 90; ++step)
	{
		const PxReal t = PxReal(step) * dt;
		// Wait 30 frames for cloth to drape onto the RC sphere, then swing arm smoothly.
		const PxReal target = (step < 30) ? 0.0f : 0.45f * PxSin(2.2f * (t - 0.5f));
		j->setDriveTarget(PxArticulationAxis::eSWING1, target);
		if (!stepScene(*scene, dt)) { finite = false; break; }
		if (!checkArticFinite(*art, maxSpeed)) { finite = false; break; }
		maxDrift = PxMax(maxDrift, computeMaxArticJointDrift(*art));

		const PxVec3 armCenter = arm->getGlobalPose().p;
		const PxVec4* curPos = surface->getPositionInvMassBufferH();
		const PxVec4* curVel = surface->getVelocityBufferH();
		for (PxU32 i = 0; i < vertices.size(); ++i)
		{
			const PxVec3 vp = curPos[i].getXYZ();
			const PxVec3 vv = curVel[i].getXYZ();
			if (!vp.isFinite() || !vv.isFinite()) { finite = false; break; }
			maxSpeed = PxMax(maxSpeed, vv.magnitude());
			const PxReal d = (vp - armCenter).magnitude();
			minVertDistToArm = PxMin(minVertDistToArm, d);
			if (step == 89)
			{
				maxVertY = PxMax(maxVertY, vp.y);
				minVertY = PxMin(minVertY, vp.y);
			}
		}
		if (!finite) break;
	}

	const unsigned errDelta = errors.count.load() - errBefore;
	surface->release();
	mesh->release();
	surfMat->release();
	art->release();
	scene->release();
	mat->release();

	// Arm sphere radius = 0.45m -> cloth vertices must stay outside sphere (minVertDistToArm > 0.40m)
	// and top of draped cloth must stay supported near top of sphere (maxVertY > 1.95m), zero errors.
	const bool pass = finite && errDelta == 0u && maxSpeed < 25.0f && maxDrift < 1.0e-3f &&
		minVertDistToArm > 0.40f && maxVertY > 1.95f && minVertY > -0.05f;
	std::printf("[PROBE_4_RC_VS_AVBD_CLOTH] status=%s minVertDist=%.4f (r=0.45) maxVertY=%.4f minVertY=%.4f maxDrift=%.6f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(minVertDistToArm), double(maxVertY), double(minVertY), double(maxDrift), double(maxSpeed), errDelta);
	return pass;
}

// -----------------------------------------------------------------------------
// Probe 5: Cross-domain bilateral joint - driven RC arm holding a 4-link AVBD
//          MC flail attached directly to the RC hand via PxSphericalJoint!
// -----------------------------------------------------------------------------
static bool runProbe5RcHoldingMcFlail(PxPhysics& physics, PxCpuDispatcher* disp, Errors& errors)
{
	setEnvFlag("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	const unsigned errBefore = errors.count.load();
	PxScene* scene = createCpuScene(physics, disp, PxSolverType::eAVBD);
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

	// 4-link MC flail attached directly to RC hand tip (+0.4, 0, 0), ending in a heavy 3 kg mace head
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
	std::printf("[PROBE_5_RC_HOLDING_MC_FLAIL] status=%s maxArtDrift=%.6f maxAttachErr=%.5f maxFlailErr=%.5f maxSpeed=%.3f errs=%u\n",
		pass ? "PASS" : "FAIL", double(maxArtDrift), double(maxAttachErr), double(maxFlailErr), double(maxSpeed), errDelta);
	return pass;
}

} // namespace

int main()
{
	PxDefaultAllocator allocator;
	Errors errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
	if (!foundation) return 2;
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), true);
	if (!physics) return 2;
	PxInitExtensions(*physics, NULL);
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);

	bool allOk = true;
	allOk &= runProbe0DefaultGate(*physics, disp, errors);
	allOk &= runProbe1AnimationFidelity(*physics, disp);
	allOk &= runProbe2aStrikeRigidAndMC(*physics, disp, errors);
	allOk &= runProbe2bDriveWallAndSaturation(*physics, disp, errors);
	allOk &= runProbe3aMassRatio50to1(*physics, disp, errors);
	allOk &= runProbe3bRcOnMcBridge(*physics, disp, errors);
	allOk &= runProbe4AnimatedRcVsAvbdCloth(*physics, disp, errors);
	allOk &= runProbe5RcHoldingMcFlail(*physics, disp, errors);

	std::printf("[CPU_AVBD_FEATHERSTONE_POC] overall=%s totalErrors=%u\n",
		allOk ? "PASS" : "FAIL", errors.count.load());

	disp->release();
	PxCloseExtensions();
	physics->release();
	foundation->release();
	return allOk ? 0 : 1;
}
