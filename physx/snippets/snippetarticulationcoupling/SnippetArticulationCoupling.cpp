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
// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.

// ****************************************************************************
// Comprehensive multi-solver RC/MC/Rigid/Cloth coupling arena.
// Runs 6 simultaneous coupling bays across CPU/GPU AVBD, TGS, and PGS with
// live visual diagnostics, runtime solver hot-switching, eFORCE_AVBD_SOLVER
// toggling, and headless --verify-all automated matrix verification.
// ****************************************************************************

#include "SnippetArticulationCoupling.h"
#include "../snippetutils/SnippetUtils.h"
#include "extensions/PxMaximalArticulation.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxCudaHelpersExt.h"
#include "cooking/PxCooking.h"
#if PX_SUPPORT_GPU_PHYSX
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#endif
#if PX_EMSCRIPTEN
#include <emscripten/emscripten.h>
#endif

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

namespace couplingDemo
{

namespace
{

struct CouplingErrorCallback : PxDefaultErrorCallback
{
	std::atomic<PxU32> fatalCount{ 0u };
	bool quiet = false;

	virtual void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) PX_OVERRIDE
	{
		if (code >= PxErrorCode::eINVALID_PARAMETER)
			++fatalCount;
		if (!quiet || code >= PxErrorCode::eINVALID_PARAMETER)
			PxDefaultErrorCallback::reportError(code, message, file, line);
	}
};

struct JointCheckPair
{
	PxRigidActor* actorA;
	PxVec3 localA;
	PxRigidActor* actorB;
	PxVec3 localB;
	bool lockZ; // false for sliding rail along Z
};

struct ArenaState
{
	PxDefaultAllocator allocator;
	CouplingErrorCallback errorCallback;
	PxFoundation* foundation = NULL;
	PxPhysics* physics = NULL;
	PxDefaultCpuDispatcher* dispatcher = NULL;
#if PX_SUPPORT_GPU_PHYSX
	PxCudaContextManager* cudaManager = NULL;
#endif
	PxScene* scene = NULL;
	PxMaterial* mat = NULL;
	PxMaterial* lowFricMat = NULL;

	BackendMode backend = eBACKEND_GPU_AVBD;
	bool forceAvbdOnMc = true;
	PxU32 maxPosIters = 16u;
	bool paused = false;
	bool singleStepPending = false;
	bool initialized = false;

	ArenaMetrics metrics;
	double stepMsAccum = 0.0;

	// Render-categorized handles
	std::vector<PxRigidActor*> staticActors;
	std::vector<PxRigidActor*> rigidActors;
	std::vector<PxRigidActor*> mcChainActors;
	std::vector<PxRigidActor*> mcScissorActors;
	std::vector<PxArticulationReducedCoordinate*> rcArticulations;
	std::vector<PxMaximalArticulation*> mcArticulations;
	std::vector<PxJoint*> joints;

	// Bay 1: RC fighter arm (drive + limit + tendon + mimic) + tower + MC curtain
	PxArticulationReducedCoordinate* b1Art = NULL;
	PxArticulationJointReducedCoordinate* b1UpperJ = NULL;
	PxArticulationJointReducedCoordinate* b1ForearmJ = NULL;
	PxArticulationJointReducedCoordinate* b1FingerJ = NULL;
	std::vector<PxRigidDynamic*> b1Tower;
	std::vector<PxVec3> b1TowerInitPos;
	std::vector<JointCheckPair> b1CurtainChecks;

	// Bay 2: RC arm wielding 5-link MC flail + pin cluster
	PxArticulationReducedCoordinate* b2Art = NULL;
	PxArticulationLink* b2Hand = NULL;
	PxArticulationJointReducedCoordinate* b2ArmJ = NULL;
	std::vector<PxRigidDynamic*> b2Flail;
	std::vector<JointCheckPair> b2FlailChecks;
	std::vector<PxRigidDynamic*> b2Pins;
	std::vector<PxVec3> b2PinInitPos;

	// Bay 3: Floating RC rig + 40kg crate on MC spring bridge
	PxArticulationReducedCoordinate* b3Art = NULL;
	PxArticulationLink* b3Torso = NULL;
	PxRigidDynamic* b3Plank = NULL;
	PxRigidDynamic* b3Crate = NULL;
	PxVec3 b3SpringAnchorL = PxVec3(0.0f);
	PxVec3 b3SpringAnchorR = PxVec3(0.0f);

	// Bay 4: Closed-loop MC Scissor Lift carrying floating RC bot
	PxMaximalArticulation* b4Scissor = NULL;
	PxMaximalArticulationJoint* b4DriveJoint = NULL;
	PxMaximalArticulationLink* b4TopPlate = NULL;
	PxReal b4TopYMin = PX_MAX_F32;
	PxReal b4TopYMax = -PX_MAX_F32;
	std::vector<JointCheckPair> b4LoopChecks;
	PxArticulationReducedCoordinate* b4BotArt = NULL;
	PxArticulationLink* b4BotChassis = NULL;
	PxArticulationJointReducedCoordinate* b4BotArmL = NULL;
	PxArticulationJointReducedCoordinate* b4BotArmR = NULL;

	// Bay 5: Saturated RC ram vs immovable wall + heavy rigid wedge
	PxArticulationReducedCoordinate* b5Art = NULL;
	PxArticulationLink* b5Arm = NULL;
	PxArticulationJointReducedCoordinate* b5ArmJ = NULL;
	PxRigidDynamic* b5Wedge = NULL;
	PxVec3 b5WedgeInitPos = PxVec3(0.0f);
	PxReal b5WallFaceX = 0.0f;

	// Bay 6: Animated RC sphere arm + draped deformable cloth (or rigid proxy)
	PxArticulationReducedCoordinate* b6Art = NULL;
	PxArticulationLink* b6Arm = NULL;
	PxArticulationJointReducedCoordinate* b6ArmJ = NULL;
	PxTriangleMesh* b6ClothMesh = NULL;
	PxDeformableSurfaceMaterial* b6ClothMat = NULL;
	PxDeformableSurface* b6Cloth = NULL;
	bool b6ClothIsGpu = false;
	bool b6ClothPosSynced = false;
	PxVec4* b6GpuPinnedPos = NULL;
	PxVec4* b6GpuPinnedVel = NULL;
	PxVec4* b6GpuPinnedRest = NULL;
	PxU32 b6ClothNbVerts = 0u;
};

static ArenaState gArena;

#if PX_SUPPORT_GPU_PHYSX
class CouplingClothPostSolveCallback : public PxPostSolveCallback
{
public:
	virtual void onPostSolve(CUevent) PX_OVERRIDE
	{
		if (gArena.b6ClothIsGpu && gArena.b6Cloth && gArena.b6GpuPinnedPos &&
			gArena.b6ClothNbVerts > 0u && gArena.cudaManager)
		{
			PxScopedCudaLock lock(*gArena.cudaManager);
			auto* cu = gArena.cudaManager->getCudaContext();
			const size_t bytes = sizeof(PxVec4) * gArena.b6ClothNbVerts;
			if (cu && cu->memcpyDtoHAsync(gArena.b6GpuPinnedPos,
				reinterpret_cast<CUdeviceptr>(gArena.b6Cloth->getPositionInvMassBufferD()), bytes, 0) == 0)
			{
				gArena.b6ClothPosSynced = true;
			}
		}
	}
};
static CouplingClothPostSolveCallback gCouplingClothPostSolveCb;
#endif

static bool isGpuBackend(BackendMode mode)
{
	return mode == eBACKEND_GPU_AVBD || mode == eBACKEND_GPU_TGS || mode == eBACKEND_GPU_PGS;
}

static PxSolverType::Enum toSolverType(BackendMode mode)
{
	switch (mode)
	{
	case eBACKEND_GPU_AVBD:
	case eBACKEND_CPU_AVBD:
		return PxSolverType::eAVBD;
	case eBACKEND_GPU_TGS:
	case eBACKEND_CPU_TGS:
		return PxSolverType::eTGS;
	case eBACKEND_GPU_PGS:
	case eBACKEND_CPU_PGS:
	default:
		return PxSolverType::ePGS;
	}
}

static PxFilterFlags arenaFilterShader(
	PxFilterObjectAttributes attributes0, PxFilterData filterData0,
	PxFilterObjectAttributes attributes1, PxFilterData filterData1,
	PxPairFlags& pairFlags, const void* constantBlock, PxU32 constantBlockSize)
{
	PX_UNUSED(attributes0);
	PX_UNUSED(attributes1);
	PX_UNUSED(constantBlock);
	PX_UNUSED(constantBlockSize);
	if (filterData0.word2 != 0u && filterData0.word2 == filterData1.word2)
		return PxFilterFlag::eKILL;
	pairFlags = PxPairFlag::eCONTACT_DEFAULT;
	return PxFilterFlag::eDEFAULT;
}

static void tagNoSelfCollide(PxRigidActor* actor, PxU32 groupId)
{
	if (!actor)
		return;
	const PxU32 nb = actor->getNbShapes();
	for (PxU32 i = 0u; i < nb; ++i)
	{
		PxShape* shape = NULL;
		actor->getShapes(&shape, 1u, i);
		if (shape)
			shape->setSimulationFilterData(PxFilterData(0u, 0u, groupId, 0u));
	}
}

static PxD6Joint* createSphericalD6(PxRigidActor* a, const PxTransform& fa,
	PxRigidActor* b, const PxTransform& fb, bool forceAvbd)
{
	PxD6Joint* j = PxD6JointCreate(*gArena.physics, a, fa, b, fb);
	if (!j)
		return NULL;
	j->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
	j->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
	j->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
	j->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	j->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
	j->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
	j->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, false);
	if (forceAvbd)
		j->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, true);
	gArena.joints.push_back(j);
	return j;
}

static PxReal computeArticJointDrift(PxArticulationReducedCoordinate* art)
{
	if (!art)
		return 0.0f;
	PxReal maxDrift = 0.0f;
	const PxU32 n = art->getNbLinks();
	std::vector<PxArticulationLink*> links(n, NULL);
	art->getLinks(links.data(), n);
	for (PxU32 i = 1u; i < n; ++i)
	{
		PxArticulationLink* link = links[i];
		PxArticulationJointReducedCoordinate* j = link->getInboundJoint();
		if (!j)
			continue;
		const PxTransform wp = j->getParentArticulationLink().getGlobalPose() * j->getParentPose();
		const PxTransform wc = link->getGlobalPose() * j->getChildPose();
		PxVec3 d = wc.p - wp.p;
		if (j->getJointType() == PxArticulationJointType::ePRISMATIC)
		{
			if (j->getMotion(PxArticulationAxis::eX) != PxArticulationMotion::eLOCKED)
			{
				const PxVec3 ax = wp.q.getBasisVector0();
				d -= ax * ax.dot(d);
			}
			if (j->getMotion(PxArticulationAxis::eY) != PxArticulationMotion::eLOCKED)
			{
				const PxVec3 ax = wp.q.getBasisVector1();
				d -= ax * ax.dot(d);
			}
			if (j->getMotion(PxArticulationAxis::eZ) != PxArticulationMotion::eLOCKED)
			{
				const PxVec3 ax = wp.q.getBasisVector2();
				d -= ax * ax.dot(d);
			}
		}
		maxDrift = PxMax(maxDrift, d.magnitude());
	}
	return maxDrift;
}

static PxReal computeJointPairErr(const JointCheckPair& p)
{
	const PxTransform poseA = p.actorA ? p.actorA->getGlobalPose() : PxTransform(PxIdentity);
	const PxTransform poseB = p.actorB ? p.actorB->getGlobalPose() : PxTransform(PxIdentity);
	const PxVec3 wa = poseA.transform(p.localA);
	const PxVec3 wb = poseB.transform(p.localB);
	PxVec3 diff = wa - wb;
	if (!p.lockZ)
	{
		PxVec3 localDiff = poseA.q.rotateInv(diff);
		localDiff.z = 0.0f;
		return localDiff.magnitude();
	}
	return diff.magnitude();
}

// ============================================================================
// Bay 1 (x = -9, z = 0): Animated RC Fighter Arm (Drive + Limit + Tendon +
// Mimic) striking a 5-box rigid tower and a 2-strand x 5-link MC chain curtain.
// ============================================================================
static void buildBay1(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gArena.physics;
	PxScene& scene = *gArena.scene;
	PxMaterial& mat = *gArena.mat;

	// Visual pedestal (2 cm clean gap below fixed RC base)
	PxRigidStatic* ped = PxCreateStatic(phys, PxTransform(PxVec3(bx - 1.4f, 0.64f, bz)),
		PxBoxGeometry(0.28f, 0.64f, 0.28f), mat);
	scene.addActor(*ped);
	gArena.staticActors.push_back(ped);

	PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(bx - 1.4f, 1.5f, bz)));
	PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.20f, 0.20f, 0.20f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*base, 5.0f);

	PxArticulationLink* upper = art->createLink(base, PxTransform(PxVec3(bx - 0.75f, 1.5f, bz)));
	PxRigidActorExt::createExclusiveShape(*upper, PxBoxGeometry(0.45f, 0.12f, 0.12f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*upper, 4.0f);
	PxArticulationJointReducedCoordinate* j1 = upper->getInboundJoint();
	j1->setJointType(PxArticulationJointType::eREVOLUTE);
	j1->setParentPose(PxTransform(PxVec3(0.20f, 0.0f, 0.0f)));
	j1->setChildPose(PxTransform(PxVec3(-0.45f, 0.0f, 0.0f)));
	j1->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j1->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j1->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j1->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-1.25f, 1.25f));
	j1->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(1400.0f, 90.0f, 6000.0f, PxArticulationDriveType::eFORCE));

	PxArticulationLink* forearm = art->createLink(upper, PxTransform(PxVec3(bx + 0.10f, 1.5f, bz)));
	PxRigidActorExt::createExclusiveShape(*forearm, PxBoxGeometry(0.40f, 0.11f, 0.11f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*forearm, 3.0f);
	PxArticulationJointReducedCoordinate* j2 = forearm->getInboundJoint();
	j2->setJointType(PxArticulationJointType::eREVOLUTE);
	j2->setParentPose(PxTransform(PxVec3(0.45f, 0.0f, 0.0f)));
	j2->setChildPose(PxTransform(PxVec3(-0.40f, 0.0f, 0.0f)));
	j2->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j2->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j2->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j2->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-1.15f, 1.15f));
	j2->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(900.0f, 65.0f, 4000.0f, PxArticulationDriveType::eFORCE));

	PxArticulationLink* finger = art->createLink(forearm, PxTransform(PxVec3(bx + 0.70f, 1.5f, bz)));
	PxRigidActorExt::createExclusiveShape(*finger, PxBoxGeometry(0.20f, 0.09f, 0.09f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*finger, 1.5f);
	PxArticulationJointReducedCoordinate* j3 = finger->getInboundJoint();
	j3->setJointType(PxArticulationJointType::eREVOLUTE);
	j3->setParentPose(PxTransform(PxVec3(0.40f, 0.0f, 0.0f)));
	j3->setChildPose(PxTransform(PxVec3(-0.20f, 0.0f, 0.0f)));
	j3->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j3->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j3->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j3->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-1.35f, 1.35f));

	// Fixed tendon coupling upper & forearm
	PxArticulationFixedTendon* tendon = art->createFixedTendon();
	tendon->setStiffness(80.0f);
	tendon->setDamping(8.0f);
	PxArticulationTendonJoint* tjRoot = tendon->createTendonJoint(NULL, PxArticulationAxis::eSWING1, 0.0f, 1.0f, base);
	PxArticulationTendonJoint* tj1 = tendon->createTendonJoint(tjRoot, PxArticulationAxis::eSWING1, 1.0f, 1.0f, upper);
	tendon->createTendonJoint(tj1, PxArticulationAxis::eSWING1, -0.5f, 1.0f, forearm);

	// Mimic joint: PhysX enforces qA + gearRatio * qB + offset = 0, so gearRatio = -1 makes finger match forearm 1:1
	art->createMimicJoint(*j2, PxArticulationAxis::eSWING1, *j3, PxArticulationAxis::eSWING1, -1.0f, 0.0f);

	tagNoSelfCollide(base, 11u);
	tagNoSelfCollide(upper, 11u);
	tagNoSelfCollide(forearm, 11u);
	tagNoSelfCollide(finger, 11u);

	scene.addArticulation(*art);
	gArena.rcArticulations.push_back(art);
	gArena.b1Art = art;
	gArena.b1UpperJ = j1;
	gArena.b1ForearmJ = j2;
	gArena.b1FingerJ = j3;

	// 5-box rigid tower in +Z sweep path (5 mm initial clearance for strict OGC separation)
	for (PxU32 i = 0u; i < 5u; ++i)
	{
		const PxVec3 pos(bx + 0.10f, 0.225f + 0.445f * PxReal(i), bz + 0.85f);
		PxRigidDynamic* box = PxCreateDynamic(phys, PxTransform(pos), PxBoxGeometry(0.22f, 0.22f, 0.22f), mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*box, 1.0f);
		box->setSolverIterationCounts(8, 2);
		scene.addActor(*box);
		gArena.rigidActors.push_back(box);
		gArena.b1Tower.push_back(box);
		gArena.b1TowerInitPos.push_back(pos);
	}

	// Hanging 2-strand x 5-link MC chain curtain in -Z sweep path
	PxRigidStatic* bar = PxCreateStatic(phys, PxTransform(PxVec3(bx + 0.05f, 3.05f, bz - 0.85f)),
		PxBoxGeometry(0.60f, 0.07f, 0.07f), mat);
	scene.addActor(*bar);
	gArena.staticActors.push_back(bar);

	const PxReal halfH = 0.20f;
	const PxReal strandX[2] = { bx - 0.22f, bx + 0.32f };
	for (int s = 0; s < 2; ++s)
	{
		PxRigidDynamic* prev = NULL;
		const PxVec3 topAnchor(strandX[s], 2.98f, bz - 0.85f);
		for (int k = 0; k < 5; ++k)
		{
			const PxVec3 p = topAnchor + PxVec3(0.0f, -halfH - PxReal(k) * (2.0f * halfH), 0.0f);
			PxRigidDynamic* link = PxCreateDynamic(phys, PxTransform(p),
				PxBoxGeometry(0.08f, halfH * 0.86f, 0.08f), mat, 1.0f);
			PxRigidBodyExt::setMassAndUpdateInertia(*link, 0.8f);
			link->setSolverIterationCounts(8, 2);
			tagNoSelfCollide(link, 12u + PxU32(s));
			scene.addActor(*link);
			gArena.mcChainActors.push_back(link);
			if (k == 0)
			{
				const PxVec3 barLocal = bar->getGlobalPose().transformInv(topAnchor);
				createSphericalD6(bar, PxTransform(barLocal), link, PxTransform(PxVec3(0.0f, halfH, 0.0f)), gArena.forceAvbdOnMc);
				gArena.b1CurtainChecks.push_back({ bar, barLocal, link, PxVec3(0.0f, halfH, 0.0f), true });
			}
			else
			{
				createSphericalD6(prev, PxTransform(PxVec3(0.0f, -halfH, 0.0f)), link, PxTransform(PxVec3(0.0f, halfH, 0.0f)), gArena.forceAvbdOnMc);
				gArena.b1CurtainChecks.push_back({ prev, PxVec3(0.0f, -halfH, 0.0f), link, PxVec3(0.0f, halfH, 0.0f), true });
			}
			prev = link;
		}
	}
}

// ============================================================================
// Bay 2 (x = 0, z = 0): Cross-Domain Bilateral Coupling: Driven RC Arm
// wielding a 5-link heavy MC flail (PxD6Joint spherical directly bridging RC
// hand to MC chain ending in 3.5 kg mace striking 4 rigid pins).
// ============================================================================
static void buildBay2(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gArena.physics;
	PxScene& scene = *gArena.scene;
	PxMaterial& mat = *gArena.mat;

	PxRigidStatic* towerPost = PxCreateStatic(phys, PxTransform(PxVec3(bx - 0.35f, 0.95f, bz)),
		PxBoxGeometry(0.16f, 0.95f, 0.16f), mat);
	scene.addActor(*towerPost);
	gArena.staticActors.push_back(towerPost);

	PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* shoulder = art->createLink(NULL, PxTransform(PxVec3(bx, 2.05f, bz)));
	PxRigidActorExt::createExclusiveShape(*shoulder, PxBoxGeometry(0.16f, 0.16f, 0.16f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*shoulder, 5.0f);

	PxArticulationLink* hand = art->createLink(shoulder, PxTransform(PxVec3(bx + 0.65f, 2.05f, bz)));
	PxRigidActorExt::createExclusiveShape(*hand, PxBoxGeometry(0.50f, 0.09f, 0.09f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*hand, 4.0f);
	PxArticulationJointReducedCoordinate* j = hand->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setParentPose(PxTransform(PxVec3(0.15f, 0.0f, 0.0f)));
	j->setChildPose(PxTransform(PxVec3(-0.50f, 0.0f, 0.0f)));
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-1.25f, 1.25f));
	j->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(1100.0f, 70.0f, 5000.0f, PxArticulationDriveType::eFORCE));

	tagNoSelfCollide(shoulder, 21u);
	tagNoSelfCollide(hand, 21u);

	scene.addArticulation(*art);
	gArena.rcArticulations.push_back(art);
	gArena.b2Art = art;
	gArena.b2Hand = hand;
	gArena.b2ArmJ = j;

	// 5-link MC flail attached directly to RC hand tip (+0.50, 0, 0)
	const PxReal mcHalf = 0.17f;
	const PxVec3 tipWorld(bx + 1.15f, 2.05f, bz);
	for (int i = 0; i < 5; ++i)
	{
		const bool isMace = (i == 4);
		const PxVec3 p = tipWorld + PxVec3(0.0f, -mcHalf - PxReal(i) * (2.0f * mcHalf), 0.0f);
		PxRigidDynamic* link = PxCreateDynamic(phys, PxTransform(p),
			isMace ? static_cast<const PxGeometry&>(PxSphereGeometry(0.20f))
			       : static_cast<const PxGeometry&>(PxBoxGeometry(0.065f, mcHalf * 0.84f, 0.065f)),
			mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*link, isMace ? 3.5f : 0.7f);
		link->setSolverIterationCounts(8, 2);
		tagNoSelfCollide(link, 22u);
		scene.addActor(*link);
		gArena.mcChainActors.push_back(link);
		gArena.b2Flail.push_back(link);

		if (i == 0)
		{
			createSphericalD6(hand, PxTransform(PxVec3(0.50f, 0.0f, 0.0f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f)), gArena.forceAvbdOnMc);
			gArena.b2FlailChecks.push_back({ hand, PxVec3(0.50f, 0.0f, 0.0f), link, PxVec3(0.0f, mcHalf, 0.0f), true });
		}
		else
		{
			createSphericalD6(gArena.b2Flail[i - 1], PxTransform(PxVec3(0.0f, -mcHalf, 0.0f)),
				link, PxTransform(PxVec3(0.0f, mcHalf, 0.0f)), gArena.forceAvbdOnMc);
			gArena.b2FlailChecks.push_back({ gArena.b2Flail[i - 1], PxVec3(0.0f, -mcHalf, 0.0f), link, PxVec3(0.0f, mcHalf, 0.0f), true });
		}
	}

	// 4 rigid target pins along the horizontal centrifugal flail arc (10 mm ground clearance)
	const PxVec3 pinOffsets[4] = {
		PxVec3(1.05f, 0.41f, -0.58f),
		PxVec3(1.05f, 0.41f,  0.58f),
		PxVec3(0.80f, 0.41f, -0.95f),
		PxVec3(0.80f, 0.41f,  0.95f)
	};
	for (int i = 0; i < 4; ++i)
	{
		const PxVec3 p(bx + pinOffsets[i].x, pinOffsets[i].y, bz + pinOffsets[i].z);
		PxRigidDynamic* pin = PxCreateDynamic(phys, PxTransform(p), PxBoxGeometry(0.14f, 0.40f, 0.14f), mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*pin, 0.9f);
		pin->setSolverIterationCounts(8, 2);
		scene.addActor(*pin);
		gArena.rigidActors.push_back(pin);
		gArena.b2Pins.push_back(pin);
		gArena.b2PinInitPos.push_back(p);
	}
}

// ============================================================================
// Bay 3 (x = +9, z = 0): High Mass-Ratio (40 kg heavy crate on floating-base
// 3-link RC rig) standing on a compliant MC spring-suspended plank bridge.
// ============================================================================
static void buildBay3(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gArena.physics;
	PxScene& scene = *gArena.scene;
	PxMaterial& mat = *gArena.mat;

	// Overhead static gantry posts
	PxRigidStatic* postL = PxCreateStatic(phys, PxTransform(PxVec3(bx - 1.55f, 1.95f, bz)),
		PxBoxGeometry(0.12f, 1.95f, 0.18f), mat);
	PxRigidStatic* postR = PxCreateStatic(phys, PxTransform(PxVec3(bx + 1.55f, 1.95f, bz)),
		PxBoxGeometry(0.12f, 1.95f, 0.18f), mat);
	PxRigidStatic* beam = PxCreateStatic(phys, PxTransform(PxVec3(bx, 3.85f, bz)),
		PxBoxGeometry(1.70f, 0.10f, 0.18f), mat);
	scene.addActor(*postL);
	scene.addActor(*postR);
	scene.addActor(*beam);
	gArena.staticActors.push_back(postL);
	gArena.staticActors.push_back(postR);
	gArena.staticActors.push_back(beam);

	// Bridge plank suspended by 2 compliant vertical MC D6 springs
	PxRigidDynamic* plank = PxCreateDynamic(phys, PxTransform(PxVec3(bx, 2.0f, bz)),
		PxBoxGeometry(1.30f, 0.10f, 0.72f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*plank, 8.0f);
	plank->setSolverIterationCounts(8, 2);
	plank->setLinearDamping(0.25f);
	scene.addActor(*plank);
	gArena.mcChainActors.push_back(plank);
	gArena.b3Plank = plank;

	gArena.b3SpringAnchorL = PxVec3(bx - 1.15f, 3.75f, bz);
	gArena.b3SpringAnchorR = PxVec3(bx + 1.15f, 3.75f, bz);
	for (int side = -1; side <= 1; side += 2)
	{
		const PxReal sx = PxReal(side) * 1.15f;
		PxD6Joint* sj = PxD6JointCreate(phys, NULL, PxTransform(PxVec3(bx + sx, 2.0f, bz)),
			plank, PxTransform(PxVec3(sx, 0.0f, 0.0f)));
		sj->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
		sj->setMotion(PxD6Axis::eY, PxD6Motion::eFREE);
		sj->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
		sj->setMotion(PxD6Axis::eTWIST, PxD6Motion::eLOCKED);
		sj->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
		sj->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLOCKED);
		sj->setDrive(PxD6Drive::eY, PxD6JointDrive(600.0f, 90.0f, PX_MAX_F32, false));
		sj->setDrivePosition(PxTransform(PxIdentity));
		if (gArena.forceAvbdOnMc)
			sj->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, true);
		gArena.joints.push_back(sj);
	}

	// Floating-base 3-link RC rig standing on the bridge plank
	PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
	const PxU32 hiPos = PxMin(16u, PxMax(1u, gArena.maxPosIters));
	const PxU32 hiVel = PxMax(1u, hiPos / 4u);
	art->setSolverIterationCounts(hiPos, hiVel);

	PxArticulationLink* torso = art->createLink(NULL, PxTransform(PxVec3(bx, 2.38f, bz)));
	PxRigidActorExt::createExclusiveShape(*torso, PxBoxGeometry(0.40f, 0.18f, 0.34f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*torso, 8.0f);

	for (int side = -1; side <= 1; side += 2)
	{
		const PxReal sx = PxReal(side) * 0.56f;
		PxArticulationLink* leg = art->createLink(torso, PxTransform(PxVec3(bx + sx, 2.26f, bz)));
		PxRigidActorExt::createExclusiveShape(*leg, PxBoxGeometry(0.14f, 0.14f, 0.28f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*leg, 1.5f);
		PxArticulationJointReducedCoordinate* j = leg->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(PxVec3(PxReal(side) * 0.42f, -0.10f, 0.0f)));
		j->setChildPose(PxTransform(PxVec3(-PxReal(side) * 0.14f, 0.02f, 0.0f)));
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-0.35f, 0.35f));
		j->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(450.0f, 45.0f, 2500.0f, PxArticulationDriveType::eFORCE));
		j->setDriveTarget(PxArticulationAxis::eSWING2, 0.0f);
		tagNoSelfCollide(leg, 31u);
	}
	tagNoSelfCollide(torso, 31u);

	scene.addArticulation(*art);
	gArena.rcArticulations.push_back(art);
	gArena.b3Art = art;
	gArena.b3Torso = torso;

	// Heavy 40 kg rigid crate resting directly on the RC torso (26.7:1 vs leg links!)
	PxRigidDynamic* crate = PxCreateDynamic(phys, PxTransform(PxVec3(bx, 2.86f, bz)),
		PxBoxGeometry(0.32f, 0.28f, 0.30f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*crate, 40.0f);
	crate->setSolverIterationCounts(hiPos, hiVel);
	scene.addActor(*crate);
	gArena.rigidActors.push_back(crate);
	gArena.b3Crate = crate;

	// Analytical equilibrium: total mass = 8 (plank) + 8 (torso) + 3 (legs) + 40 (crate) = 59 kg
	gArena.metrics.b3PlankExpectedY = 2.0f - (59.0f * 9.81f) / 1200.0f;
}

// ============================================================================
// Bay 4 (x = -9, z = -9): Same-Island Closed-Loop MC Scissor Lift
// (PxMaximalArticulation with eFORCE_AVBD_SOLVER) lifting a floating-base
// 3-link RC articulated bot!
// ============================================================================
static void buildBay4(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gArena.physics;
	PxScene& scene = *gArena.scene;
	PxMaterial& mat = *gArena.mat;

	PxMaximalArticulation* mc = PxCreateMaximalArticulation(phys);
	PxMaximalArticulationFlags flags = PxMaximalArticulationFlag::eFIX_BASE | PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION;
	if (gArena.forceAvbdOnMc)
		flags |= PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER;
	mc->setArticulationFlags(flags);
	const PxU32 b4Pos = PxMin(16u, PxMax(1u, gArena.maxPosIters));
	const PxU32 b4Vel = PxMax(1u, b4Pos / 4u);
	mc->setSolverIterationCounts(b4Pos, b4Vel);

	const PxReal runnerLen = 1.8f;
	const PxReal halfRunner = 0.9f;
	const PxReal spanZ = 1.6f;
	const PxReal halfSpan = 0.8f;
	const PxReal cosA = spanZ / runnerLen;
	const PxReal ang = PxAcos(cosA);
	const PxReal sinA = PxSin(ang);
	const PxQuat leftRot(-ang, PxVec3(1.0f, 0.0f, 0.0f));
	const PxQuat rightRot(ang, PxVec3(1.0f, 0.0f, 0.0f));

	PxMaximalArticulationLink* base = mc->createLink(NULL, PxTransform(PxVec3(bx, 0.255f, bz)));
	PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.72f, 0.25f, 1.25f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(base->getRigidDynamic(), 10.0f);

	PxMaximalArticulationLink* leftRoot = mc->createLink(base, PxTransform(PxVec3(bx, 0.555f, bz - halfSpan)));
	PxRigidActorExt::createExclusiveShape(leftRoot->getRigidDynamic(), PxBoxGeometry(0.60f, 0.06f, 0.06f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(leftRoot->getRigidDynamic(), 1.5f);
	{
		PxMaximalArticulationJoint* j = leftRoot->getInboundJoint();
		j->setJointType(PxMaximalArticulationJointType::eFIX);
		j->setParentPose(PxTransform(PxVec3(0.0f, 0.30f, -halfSpan)));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
	}

	PxMaximalArticulationLink* rightRoot = mc->createLink(base, PxTransform(PxVec3(bx, 0.555f, bz + halfSpan)));
	PxRigidActorExt::createExclusiveShape(rightRoot->getRigidDynamic(), PxBoxGeometry(0.60f, 0.06f, 0.06f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(rightRoot->getRigidDynamic(), 1.5f);
	PxMaximalArticulationJoint* driveJ = rightRoot->getInboundJoint();
	driveJ->setJointType(PxMaximalArticulationJointType::ePRISMATIC);
	driveJ->setParentPose(PxTransform(PxVec3(0.0f, 0.30f, halfSpan)));
	driveJ->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
	driveJ->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eLIMITED);
	driveJ->setLimitParams(PxMaximalArticulationAxis::eZ, PxMaximalArticulationLimit(-1.05f, 0.10f));
	driveJ->setDriveParams(PxMaximalArticulationAxis::eZ,
		PxMaximalArticulationDrive(80000.0f, 1200.0f, 250000.0f, PxMaximalArticulationDriveType::eFORCE));

	// 2 scissor stages x 2 sides (sideX = -0.52 and +0.52)
	const PxReal sideX[2] = { -0.52f, 0.52f };
	PxMaximalArticulationLink* topL[2] = { NULL, NULL };
	PxMaximalArticulationLink* topR[2] = { NULL, NULL };
	const PxReal stageH = 2.0f * halfRunner * sinA;

	for (int s = 0; s < 2; ++s)
	{
		const PxReal sx = sideX[s];
		PxMaximalArticulationLink* prevL = leftRoot;
		PxMaximalArticulationLink* prevR = rightRoot;
		for (int st = 0; st < 2; ++st)
		{
			const PxReal cy = 0.555f + (PxReal(st) + 0.5f) * stageH;
			const PxVec3 leftAnchorW(bx + sx, 0.555f + PxReal(st) * stageH, bz - halfSpan);
			const PxVec3 rightAnchorW(bx + sx, 0.555f + PxReal(st) * stageH, bz + halfSpan);

			PxMaximalArticulationLink* lLink = mc->createLink(prevL, PxTransform(PxVec3(bx + sx, cy, bz), leftRot));
			PxRigidActorExt::createExclusiveShape(lLink->getRigidDynamic(), PxBoxGeometry(0.05f, 0.05f, halfRunner), mat);
			PxRigidBodyExt::setMassAndUpdateInertia(lLink->getRigidDynamic(), 1.2f);
			{
				PxMaximalArticulationJoint* j = lLink->getInboundJoint();
				j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
				const PxTransform pPose = prevL->getGlobalPose();
				j->setParentPose(PxTransform(pPose.transformInv(leftAnchorW), pPose.q.getConjugate()));
				j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -halfRunner), leftRot.getConjugate()));
				j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
			}

			PxMaximalArticulationLink* rLink = mc->createLink(prevR, PxTransform(PxVec3(bx + sx, cy, bz), rightRot));
			PxRigidActorExt::createExclusiveShape(rLink->getRigidDynamic(), PxBoxGeometry(0.05f, 0.05f, halfRunner), mat);
			PxRigidBodyExt::setMassAndUpdateInertia(rLink->getRigidDynamic(), 1.2f);
			{
				PxMaximalArticulationJoint* j = rLink->getInboundJoint();
				j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
				const PxTransform pPose = prevR->getGlobalPose();
				j->setParentPose(PxTransform(pPose.transformInv(rightAnchorW), pPose.q.getConjugate()));
				j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, halfRunner), rightRot.getConjugate()));
				j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
			}

			// Central scissor X-pivot closed loop (spherical)
			PxMaximalArticulationJoint* pivot = mc->createLoopJoint(*lLink, PxTransform(PxIdentity), *rLink, PxTransform(PxIdentity));
			pivot->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
			pivot->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
			pivot->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
			pivot->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
			gArena.b4LoopChecks.push_back({ &lLink->getRigidDynamic(), PxVec3(0.0f), &rLink->getRigidDynamic(), PxVec3(0.0f), true });

			prevL = rLink;
			prevR = lLink;
		}
		topL[s] = prevL; // top ends at z = -halfSpan (local 0,0,-halfRunner)
		topR[s] = prevR; // top ends at z = +halfSpan (local 0,0,+halfRunner)
	}

	// Horizontal top deck plate connected via back hinge + back loop + front Z-sliding rail loops
	const PxReal deckBottomY = 0.555f + 2.0f * stageH;
	const PxReal deckHalfY = 0.10f;
	const PxReal deckCenterY = deckBottomY + deckHalfY;
	PxMaximalArticulationLink* topPlate = mc->createLink(topL[0], PxTransform(PxVec3(bx, deckCenterY, bz)));
	PxRigidActorExt::createExclusiveShape(topPlate->getRigidDynamic(), PxBoxGeometry(0.85f, deckHalfY, 1.25f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(topPlate->getRigidDynamic(), 3.0f);
	{
		PxMaximalArticulationJoint* j = topPlate->getInboundJoint();
		j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		const PxVec3 hingeW(bx + sideX[0], deckBottomY, bz - halfSpan);
		const PxTransform pPose = topL[0]->getGlobalPose();
		j->setParentPose(PxTransform(pPose.transformInv(hingeW), pPose.q.getConjugate()));
		j->setChildPose(PxTransform(PxVec3(sideX[0], -deckHalfY, -halfSpan), PxQuat(PxIdentity)));
		j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
	}
	// Back-right spherical loop joint
	{
		const PxVec3 hingeW(bx + sideX[1], deckBottomY, bz - halfSpan);
		const PxVec3 localParent = topL[1]->getGlobalPose().transformInv(hingeW);
		const PxVec3 localDeck(sideX[1], -deckHalfY, -halfSpan);
		PxMaximalArticulationJoint* lj = mc->createLoopJoint(*topL[1], PxTransform(localParent), *topPlate, PxTransform(localDeck));
		lj->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
		lj->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		lj->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
		lj->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
		gArena.b4LoopChecks.push_back({ &topL[1]->getRigidDynamic(), localParent, &topPlate->getRigidDynamic(), localDeck, true });
	}
	// Front-left & front-right sliding rail loops: actor0 = topPlate so Z-rail stays horizontal in deck frame!
	for (int s = 0; s < 2; ++s)
	{
		const PxVec3 railW(bx + sideX[s], deckBottomY, bz + halfSpan);
		const PxTransform pPose = topR[s]->getGlobalPose();
		const PxVec3 localRunner = pPose.transformInv(railW);
		const PxVec3 localDeck(sideX[s], -deckHalfY, halfSpan);
		PxMaximalArticulationJoint* rj = mc->createLoopJoint(*topPlate,
			PxTransform(localDeck, PxQuat(PxIdentity)),
			*topR[s], PxTransform(localRunner, pPose.q.getConjugate()));
		rj->setJointType(PxMaximalArticulationJointType::eD6);
		rj->setMotion(PxMaximalArticulationAxis::eX, PxMaximalArticulationMotion::eLOCKED);
		rj->setMotion(PxMaximalArticulationAxis::eY, PxMaximalArticulationMotion::eLOCKED);
		rj->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eFREE);
		rj->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		rj->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
		rj->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
		gArena.b4LoopChecks.push_back({ &topPlate->getRigidDynamic(), localDeck, &topR[s]->getRigidDynamic(), localRunner, false });
	}

	mc->addToScene(scene);
	gArena.mcArticulations.push_back(mc);
	const PxU32 nbMcLinks = mc->getNbLinks();
	std::vector<PxMaximalArticulationLink*> mcLinks(nbMcLinks, NULL);
	mc->getLinks(mcLinks.data(), nbMcLinks);
	for (PxU32 i = 0u; i < nbMcLinks; ++i)
		gArena.mcScissorActors.push_back(&mcLinks[i]->getRigidDynamic());

	gArena.b4Scissor = mc;
	gArena.b4DriveJoint = driveJ;
	gArena.b4TopPlate = topPlate;
	gArena.b4TopYMin = deckCenterY;
	gArena.b4TopYMax = deckCenterY;

	// Floating-base 3-link RC articulated bot riding directly on top of the MC scissor platform!
	PxArticulationReducedCoordinate* bot = phys.createArticulationReducedCoordinate();
	bot->setSolverIterationCounts(b4Pos, b4Vel);
	const PxReal botY = deckCenterY + deckHalfY + 0.24f;
	PxArticulationLink* chassis = bot->createLink(NULL, PxTransform(PxVec3(bx, botY, bz)));
	PxRigidActorExt::createExclusiveShape(*chassis, PxBoxGeometry(0.34f, 0.22f, 0.34f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*chassis, 3.5f);

	PxArticulationJointReducedCoordinate* armJoints[2] = { NULL, NULL };
	for (int side = -1; side <= 1; side += 2)
	{
		const int idx = (side < 0) ? 0 : 1;
		PxArticulationLink* arm = bot->createLink(chassis,
			PxTransform(PxVec3(bx + PxReal(side) * 0.58f, botY + 0.08f, bz)));
		PxRigidActorExt::createExclusiveShape(*arm, PxBoxGeometry(0.22f, 0.07f, 0.07f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*arm, 0.7f);
		PxArticulationJointReducedCoordinate* aj = arm->getInboundJoint();
		aj->setJointType(PxArticulationJointType::eREVOLUTE);
		aj->setParentPose(PxTransform(PxVec3(PxReal(side) * 0.36f, 0.08f, 0.0f)));
		aj->setChildPose(PxTransform(PxVec3(-PxReal(side) * 0.22f, 0.0f, 0.0f)));
		aj->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		aj->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		aj->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		aj->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-0.8f, 0.8f));
		aj->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(180.0f, 18.0f, 800.0f, PxArticulationDriveType::eFORCE));
		tagNoSelfCollide(arm, 41u);
		armJoints[idx] = aj;
	}
	tagNoSelfCollide(chassis, 41u);

	scene.addArticulation(*bot);
	gArena.rcArticulations.push_back(bot);
	gArena.b4BotArt = bot;
	gArena.b4BotChassis = chassis;
	gArena.b4BotArmL = armJoints[0];
	gArena.b4BotArmR = armJoints[1];
}

// ============================================================================
// Bay 5 (x = 0, z = -9): Saturated RC Actuator Ram pushing into immovable wall
// and a heavy 20 kg rigid block (verifies drive force saturation & anti-windup).
// ============================================================================
static void buildBay5(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gArena.physics;
	PxScene& scene = *gArena.scene;
	PxMaterial& mat = *gArena.mat;

	// Immovable steel wall
	const PxReal wallCenterX = bx + 1.15f;
	const PxReal wallHalfX = 0.20f;
	PxRigidStatic* wall = PxCreateStatic(phys, PxTransform(PxVec3(wallCenterX, 1.10f, bz)),
		PxBoxGeometry(wallHalfX, 1.10f, 0.90f), mat);
	scene.addActor(*wall);
	gArena.staticActors.push_back(wall);
	gArena.b5WallFaceX = wallCenterX - wallHalfX;

	// Heavy 20 kg rigid block sitting in front of the wall (tall enough to sit cleanly in the ram's strike plane)
	const PxVec3 wedgePos(bx + 0.44f, 0.56f, bz - 0.12f);
	PxRigidDynamic* wedge = PxCreateDynamic(phys, PxTransform(wedgePos),
		PxBoxGeometry(0.24f, 0.55f, 0.28f), *gArena.lowFricMat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*wedge, 20.0f);
	wedge->setSolverIterationCounts(8, 2);
	scene.addActor(*wedge);
	gArena.rigidActors.push_back(wedge);
	gArena.b5Wedge = wedge;
	gArena.b5WedgeInitPos = wedgePos;

	// Pedestal (top at y = 0.80, clean 7 cm gap below RC base and 9 cm below RC ram arm)
	PxRigidStatic* ped = PxCreateStatic(phys, PxTransform(PxVec3(bx - 0.15f, 0.40f, bz - 0.95f)),
		PxBoxGeometry(0.22f, 0.40f, 0.22f), mat);
	scene.addActor(*ped);
	gArena.staticActors.push_back(ped);

	PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(bx - 0.15f, 1.05f, bz - 0.95f)));
	PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.18f, 0.18f, 0.18f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*base, 5.0f);

	PxArticulationLink* arm = art->createLink(base, PxTransform(PxVec3(bx - 0.15f, 1.05f, bz - 0.20f)));
	PxRigidActorExt::createExclusiveShape(*arm, PxBoxGeometry(0.14f, 0.16f, 0.65f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*arm, 4.0f);
	PxArticulationJointReducedCoordinate* j = arm->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.10f)));
	j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -0.65f)));
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-0.9f, 1.35f));
	// High stiffness with tight maxForce = 260 N*m so drive saturates cleanly against wall!
	j->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(4000.0f, 140.0f, 260.0f, PxArticulationDriveType::eFORCE));

	tagNoSelfCollide(base, 51u);
	tagNoSelfCollide(arm, 51u);

	scene.addArticulation(*art);
	gArena.rcArticulations.push_back(art);
	gArena.b5Art = art;
	gArena.b5Arm = arm;
	gArena.b5ArmJ = j;
}

// ============================================================================
// Bay 6 (x = +9, z = -9): Bidirectional Animated RC Sphere Arm draped with
// Deformable Cloth (GPU FEM/AVBD cloth on GPU backends, CPU AVBD cloth on
// CPU_AVBD, and a draped MC bead-net proxy on CPU_TGS/CPU_PGS).
// ============================================================================
static void buildBay6(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gArena.physics;
	PxScene& scene = *gArena.scene;
	PxMaterial& mat = *gArena.mat;

	PxRigidStatic* ped = PxCreateStatic(phys, PxTransform(PxVec3(bx - 0.90f, 0.70f, bz)),
		PxBoxGeometry(0.18f, 0.70f, 0.18f), mat);
	scene.addActor(*ped);
	gArena.staticActors.push_back(ped);

	PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	art->setSolverIterationCounts(8, 2);

	PxArticulationLink* shoulder = art->createLink(NULL, PxTransform(PxVec3(bx - 0.90f, 1.60f, bz)));
	PxRigidActorExt::createExclusiveShape(*shoulder, PxSphereGeometry(0.15f), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*shoulder, 5.0f);

	PxArticulationLink* arm = art->createLink(shoulder, PxTransform(PxVec3(bx, 1.60f, bz)));
	PxShape* armShape = PxRigidActorExt::createExclusiveShape(*arm, PxSphereGeometry(0.45f), mat);
	armShape->setContactOffset(0.04f);
	armShape->setRestOffset(0.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*arm, 6.0f);
	PxArticulationJointReducedCoordinate* j = arm->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
	j->setChildPose(PxTransform(PxVec3(-0.90f, 0.0f, 0.0f)));
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
	j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
	j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
	j->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-0.80f, 0.80f));
	j->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(800.0f, 60.0f, 4000.0f, PxArticulationDriveType::eFORCE));

	tagNoSelfCollide(shoulder, 61u);
	tagNoSelfCollide(arm, 61u);

	scene.addArticulation(*art);
	gArena.rcArticulations.push_back(art);
	gArena.b6Art = art;
	gArena.b6Arm = arm;
	gArena.b6ArmJ = j;

	const bool useGpuCloth = isGpuBackend(gArena.backend);
	const bool useCpuAvbdCloth = (gArena.backend == eBACKEND_CPU_AVBD);

	if (useGpuCloth || useCpuAvbdCloth)
	{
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

		PxCookingParams cp(phys.getTolerancesScale());
		cp.meshWeldTolerance = 0.001f;
		cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
		cp.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
		cp.midphaseDesc = PxMeshMidPhase::eBVH34;
		cp.buildGPUData = useGpuCloth;
		cp.buildTriangleAdjacencies = useCpuAvbdCloth;
		gArena.b6ClothMesh = PxCreateTriangleMesh(cp, md, phys.getPhysicsInsertionCallback());

		const PxReal thickness = 0.015f;
		// Match GPU sheet Et/mass (~87 s^-2 on 8.64 kg) and flexural stiffness
		// (bending * t^3 * L / dualL ~ 0.025 N*m) to CPU_AVBD's 400 kg fabric
		// (Et/mass = 50 s^-2, k_bend = 0.04 N*m) so coarse 13x13 landing does
		// not trigger membrane compression buckling on any GPU solver.
		const PxReal youngs = useGpuCloth ? 5.0e4f : (2.0e4f / thickness);
		const PxReal bending = useGpuCloth ? 5.0e3f : 0.2f;
		gArena.b6ClothMat = phys.createDeformableSurfaceMaterial(youngs, 0.3f, 0.45f, thickness, bending, 0.0f, 0.0f);

		if (useGpuCloth)
		{
#if PX_SUPPORT_GPU_PHYSX
			gArena.b6Cloth = phys.createDeformableSurface(*gArena.cudaManager);
			gArena.b6ClothIsGpu = true;
#endif
		}
		else
		{
			gArena.b6Cloth = phys.createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
			gArena.b6ClothIsGpu = false;
		}

		if (gArena.b6Cloth && gArena.b6ClothMesh && gArena.b6ClothMat)
		{
			PxDeformableSurfaceMaterial* mats[] = { gArena.b6ClothMat };
			PxShape* shape = phys.createShape(PxTriangleMeshGeometry(gArena.b6ClothMesh), mats, 1, true,
				PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
			shape->setContactOffset(2.5f * thickness);
			shape->setRestOffset(thickness);
			gArena.b6Cloth->attachShape(*shape);
			shape->release();

			gArena.b6ClothNbVerts = gArena.b6ClothMesh->getNbVertices();
			const PxTransform xform(PxVec3(bx, 2.35f, bz));
			const PxVec3* cv = gArena.b6ClothMesh->getVertices();

			if (gArena.b6ClothIsGpu)
			{
#if PX_SUPPORT_GPU_PHYSX
				gArena.b6GpuPinnedPos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *gArena.cudaManager, gArena.b6ClothNbVerts * 3u);
				gArena.b6GpuPinnedVel = gArena.b6GpuPinnedPos + gArena.b6ClothNbVerts;
				gArena.b6GpuPinnedRest = gArena.b6GpuPinnedPos + 2u * gArena.b6ClothNbVerts;
				for (PxU32 k = 0u; k < gArena.b6ClothNbVerts; ++k)
				{
					gArena.b6GpuPinnedPos[k] = PxVec4(xform.transform(cv[k]), 1.0f);
					gArena.b6GpuPinnedVel[k] = PxVec4(0.0f);
					gArena.b6GpuPinnedRest[k] = PxVec4(cv[k], 0.0f);
				}
				PxDeformableSurfaceExt::distributeDensityToVertices(*gArena.b6Cloth, 100.0f, thickness, gArena.b6GpuPinnedPos);
				gArena.b6Cloth->setSelfCollisionFilterDistance(thickness * 2.5f);
				gArena.b6Cloth->setSolverIterationCounts(4, 1);
				gArena.b6Cloth->setLinearDamping(0.2f);
				gArena.b6Cloth->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
				gArena.b6Cloth->setMaxLinearVelocity(1000.0f);
				gArena.b6Cloth->setNbCollisionPairUpdatesPerTimestep(1);
				gArena.b6Cloth->setNbCollisionSubsteps(1);
				scene.addActor(*gArena.b6Cloth);
				PxDeformableSurfaceExt::copyToDevice(*gArena.b6Cloth, PxDeformableSurfaceDataFlag::eALL,
					gArena.b6ClothNbVerts, gArena.b6GpuPinnedPos, gArena.b6GpuPinnedVel, gArena.b6GpuPinnedRest);
#endif
			}
			else
			{
				PxVec4* posBuf = gArena.b6Cloth->getPositionInvMassBufferH();
				PxVec4* velBuf = gArena.b6Cloth->getVelocityBufferH();
				PxVec4* restBuf = gArena.b6Cloth->getRestPositionBufferH();
				const PxReal invMass = PxReal(gArena.b6ClothNbVerts) / 400.0f;
				for (PxU32 k = 0u; k < gArena.b6ClothNbVerts; ++k)
				{
					const PxVec3 wp = xform.transform(cv[k]);
					posBuf[k] = PxVec4(wp, invMass);
					velBuf[k] = PxVec4(0.0f);
					restBuf[k] = PxVec4(wp, 0.0f);
				}
				gArena.b6Cloth->setLinearDamping(0.2f);
				gArena.b6Cloth->setSolverIterationCounts(8, 1);
				gArena.b6Cloth->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
				gArena.b6Cloth->markDirty(PxDeformableSurfaceDataFlag::eALL);
				scene.addActor(*gArena.b6Cloth);
			}
			gArena.metrics.b6HasCloth = true;
		}
	}
	else
	{
		// CPU TGS/PGS do not have CPU FEM cloth; build a 4x4 MC bead-blanket draped over the RC sphere!
		const int g = 4;
		const PxReal spacing = 0.42f;
		PxRigidDynamic* grid[4][4] = {};
		for (int ix = 0; ix < g; ++ix)
		{
			for (int iz = 0; iz < g; ++iz)
			{
				const PxVec3 p(bx + (PxReal(ix) - 1.5f) * spacing, 2.35f, bz + (PxReal(iz) - 1.5f) * spacing);
				PxRigidDynamic* bead = PxCreateDynamic(phys, PxTransform(p), PxSphereGeometry(0.11f), mat, 1.0f);
				PxRigidBodyExt::setMassAndUpdateInertia(*bead, 0.35f);
				bead->setSolverIterationCounts(8, 2);
				tagNoSelfCollide(bead, 62u);
				scene.addActor(*bead);
				gArena.mcChainActors.push_back(bead);
				grid[ix][iz] = bead;
				if (ix > 0)
					createSphericalD6(grid[ix - 1][iz], PxTransform(PxVec3(0.5f * spacing, 0.0f, 0.0f)),
						bead, PxTransform(PxVec3(-0.5f * spacing, 0.0f, 0.0f)), gArena.forceAvbdOnMc);
				if (iz > 0)
					createSphericalD6(grid[ix][iz - 1], PxTransform(PxVec3(0.0f, 0.0f, 0.5f * spacing)),
						bead, PxTransform(PxVec3(0.0f, 0.0f, -0.5f * spacing)), gArena.forceAvbdOnMc);
			}
		}
		gArena.metrics.b6HasCloth = false;
	}
}

static void releaseSceneOnly()
{
	if (gArena.b6Cloth)
	{
		gArena.b6Cloth->release();
		gArena.b6Cloth = NULL;
	}
#if PX_SUPPORT_GPU_PHYSX
	if (gArena.b6GpuPinnedPos && gArena.cudaManager)
	{
		PX_EXT_PINNED_MEMORY_FREE(*gArena.cudaManager, gArena.b6GpuPinnedPos);
		gArena.b6GpuPinnedPos = gArena.b6GpuPinnedVel = gArena.b6GpuPinnedRest = NULL;
	}
#endif
	if (gArena.b6ClothMat) { gArena.b6ClothMat->release(); gArena.b6ClothMat = NULL; }
	if (gArena.b6ClothMesh) { gArena.b6ClothMesh->release(); gArena.b6ClothMesh = NULL; }

	for (size_t i = 0; i < gArena.joints.size(); ++i)
		if (gArena.joints[i]) gArena.joints[i]->release();
	gArena.joints.clear();

	for (size_t i = 0; i < gArena.mcArticulations.size(); ++i)
		if (gArena.mcArticulations[i]) gArena.mcArticulations[i]->release();
	gArena.mcArticulations.clear();

	for (size_t i = 0; i < gArena.rcArticulations.size(); ++i)
		if (gArena.rcArticulations[i]) gArena.rcArticulations[i]->release();
	gArena.rcArticulations.clear();

	for (size_t i = 0; i < gArena.rigidActors.size(); ++i)
		if (gArena.rigidActors[i]) gArena.rigidActors[i]->release();
	gArena.rigidActors.clear();

	for (size_t i = 0; i < gArena.mcChainActors.size(); ++i)
		if (gArena.mcChainActors[i]) gArena.mcChainActors[i]->release();
	gArena.mcChainActors.clear();

	for (size_t i = 0; i < gArena.staticActors.size(); ++i)
		if (gArena.staticActors[i]) gArena.staticActors[i]->release();
	gArena.staticActors.clear();

	gArena.mcScissorActors.clear();
	gArena.b1Art = NULL; gArena.b1UpperJ = gArena.b1ForearmJ = gArena.b1FingerJ = NULL;
	gArena.b1Tower.clear(); gArena.b1TowerInitPos.clear(); gArena.b1CurtainChecks.clear();
	gArena.b2Art = NULL; gArena.b2Hand = NULL; gArena.b2ArmJ = NULL;
	gArena.b2Flail.clear(); gArena.b2FlailChecks.clear(); gArena.b2Pins.clear(); gArena.b2PinInitPos.clear();
	gArena.b3Art = NULL; gArena.b3Torso = NULL; gArena.b3Plank = NULL; gArena.b3Crate = NULL;
	gArena.b4Scissor = NULL; gArena.b4DriveJoint = NULL; gArena.b4TopPlate = NULL;
	gArena.b4LoopChecks.clear(); gArena.b4BotArt = NULL; gArena.b4BotChassis = NULL;
	gArena.b4BotArmL = gArena.b4BotArmR = NULL;
	gArena.b5Art = NULL; gArena.b5Arm = NULL; gArena.b5ArmJ = NULL; gArena.b5Wedge = NULL;
	gArena.b6Art = NULL; gArena.b6Arm = NULL; gArena.b6ArmJ = NULL;
	gArena.b6ClothNbVerts = 0u;
	gArena.b6ClothPosSynced = false;

	if (gArena.scene)
	{
#if PX_SUPPORT_GPU_PHYSX
		gArena.scene->setDeformableSurfaceGpuPostSolveCallback(NULL);
#endif
		gArena.scene->release();
		gArena.scene = NULL;
	}
}

static bool buildScene()
{
	releaseSceneOnly();
	gArena.errorCallback.fatalCount.store(0u);
	gArena.metrics = ArenaMetrics();
	gArena.metrics.b6MinVertDist = 100.0f;
	gArena.stepMsAccum = 0.0;

	const bool useGpu = isGpuBackend(gArena.backend);
#if PX_SUPPORT_GPU_PHYSX
	if (useGpu && (!gArena.cudaManager || !gArena.cudaManager->contextIsValid()))
	{
		std::printf("[COUPLING] CUDA unavailable; falling back to CPU_AVBD.\n");
		gArena.backend = eBACKEND_CPU_AVBD;
	}
#else
	if (useGpu)
		gArena.backend = eBACKEND_CPU_AVBD;
#endif

	PxSceneDesc desc(gArena.physics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = gArena.dispatcher;
	desc.filterShader = arenaFilterShader;
	desc.solverType = toSolverType(gArena.backend);
	desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;

#if PX_SUPPORT_GPU_PHYSX
	if (isGpuBackend(gArena.backend))
	{
		desc.cudaContextManager = gArena.cudaManager;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
#if PX_EMSCRIPTEN
		desc.gpuDynamicsConfig.tempBufferCapacity = 8 * 1024 * 1024;
		desc.gpuDynamicsConfig.maxRigidContactCount = 65536;
		desc.gpuDynamicsConfig.maxRigidPatchCount = 16384;
		desc.gpuDynamicsConfig.heapCapacity = 16 * 1024 * 1024;
		desc.gpuDynamicsConfig.foundLostPairsCapacity = 16384;
		desc.gpuDynamicsConfig.foundLostAggregatePairsCapacity = 1024;
		desc.gpuDynamicsConfig.totalAggregatePairsCapacity = 1024;
		desc.gpuDynamicsConfig.maxDeformableSurfaceContacts = 65536;
		desc.gpuDynamicsConfig.maxDeformableVolumeContacts = 4096;
		desc.gpuDynamicsConfig.maxParticleContacts = 4096;
		desc.gpuDynamicsConfig.collisionStackSize = 16 * 1024 * 1024;
#else
		desc.gpuDynamicsConfig.maxRigidContactCount = 512 * 1024;
		desc.gpuDynamicsConfig.maxRigidPatchCount = 128 * 1024;
#endif
	}
#endif

	gArena.scene = gArena.physics->createScene(desc);
	if (!gArena.scene)
		return false;

	PxRigidStatic* ground = PxCreatePlane(*gArena.physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *gArena.mat);
	gArena.scene->addActor(*ground);
	gArena.staticActors.push_back(ground);

	// 2 x 3 Coupling Verification Arena
	buildBay1(-9.0f,  0.0f);
	buildBay2( 0.0f,  0.0f);
	buildBay3( 9.0f,  0.0f);
	buildBay4(-9.0f, -9.0f);
	buildBay5( 0.0f, -9.0f);
	buildBay6( 9.0f, -9.0f);
#if PX_SUPPORT_GPU_PHYSX
	if (gArena.b6ClothIsGpu && gArena.b6Cloth)
		gArena.scene->setDeformableSurfaceGpuPostSolveCallback(&gCouplingClothPostSolveCb);
#endif

	std::printf("\n[COUPLING_ARENA] Built 6-bay scene: backend=%s forceAvbdOnMc=%u cloth=%s\n",
		getBackendName(gArena.backend), unsigned(gArena.forceAvbdOnMc),
		gArena.metrics.b6HasCloth ? (gArena.b6ClothIsGpu ? "GPU" : "CPU_AVBD") : "MC_PROXY");
	return true;
}

static void updateDrivesAndMetrics(PxReal dt)
{
	ArenaMetrics& m = gArena.metrics;
	const PxReal t = m.simTime;

	// Bay 1 drives: smooth fighter sweep striking tower (+Z) and MC curtain (-Z)
	if (gArena.b1UpperJ && gArena.b1ForearmJ)
	{
		gArena.b1UpperJ->setDriveTarget(PxArticulationAxis::eSWING1, 0.92f * PxSin(2.2f * t));
		gArena.b1ForearmJ->setDriveTarget(PxArticulationAxis::eSWING1, 0.50f * PxSin(2.2f * t + 0.5f));
	}

	// Bay 2 drive: energetic horizontal flail whip smashing through the 4 target pins
	if (gArena.b2ArmJ)
		gArena.b2ArmJ->setDriveTarget(PxArticulationAxis::eSWING1, 1.05f * PxSin(3.0f * t));

	// Bay 4 drives: MC scissor lift smooth vertical cycle + waving RC bot arms
	if (gArena.b4DriveJoint)
	{
		const PxReal cycle = 0.5f * (1.0f - PxCos(1.6f * t));
		gArena.b4DriveJoint->setDriveTarget(PxMaximalArticulationAxis::eZ, -0.82f * cycle);
	}
	if (gArena.b4BotArmL && gArena.b4BotArmR)
	{
		const PxReal wave = 0.45f * PxSin(3.5f * t);
		gArena.b4BotArmL->setDriveTarget(PxArticulationAxis::eSWING2, wave);
		gArena.b4BotArmR->setDriveTarget(PxArticulationAxis::eSWING2, -wave);
	}

	// Bay 5 drive: push hard into wall (saturating 260 N*m limit) then reverse cleanly
	if (gArena.b5ArmJ)
	{
		const PxReal phase = PxSin(1.8f * t);
		gArena.b5ArmJ->setDriveTarget(PxArticulationAxis::eSWING1, (phase >= -0.25f) ? 1.25f : -0.60f);
	}

	// Bay 6 drive: wait 30 frames for cloth drape, then sweep smoothly
	if (gArena.b6ArmJ)
	{
		const PxReal target = (m.frame < 30u) ? 0.0f : 0.45f * PxSin(2.2f * (t - 0.5f));
		gArena.b6ArmJ->setDriveTarget(PxArticulationAxis::eSWING1, target);
	}

	for (size_t i = 0; i < gArena.mcArticulations.size(); ++i)
		gArena.mcArticulations[i]->preStep();

	gArena.b6ClothPosSynced = false;
	const auto t0 = std::chrono::steady_clock::now();
	gArena.scene->simulate(dt);
	PxU32 errState = 0u;
	const bool fetched = gArena.scene->fetchResults(true, &errState);
	const auto t1 = std::chrono::steady_clock::now();

	const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
	m.lastStepMs = ms;
	gArena.stepMsAccum += ms;
	++m.frame;
	m.simTime += dt;
	m.avgStepMs = gArena.stepMsAccum / double(m.frame);
	m.errorCount = gArena.errorCallback.fatalCount.load();
	if (!fetched || errState != 0u)
		m.finite = false;

	// 1) Global RC drift + finite check across all 6 RC articulations
	PxReal curDrift = 0.0f;
	for (size_t ai = 0; ai < gArena.rcArticulations.size(); ++ai)
	{
		PxArticulationReducedCoordinate* art = gArena.rcArticulations[ai];
		curDrift = PxMax(curDrift, computeArticJointDrift(art));
		const PxU32 nl = art->getNbLinks();
		std::vector<PxArticulationLink*> links(nl, NULL);
		art->getLinks(links.data(), nl);
		for (PxU32 li = 0u; li < nl; ++li)
		{
			if (!links[li]->getGlobalPose().isFinite() ||
				!links[li]->getLinearVelocity().isFinite() ||
				!links[li]->getAngularVelocity().isFinite())
				m.finite = false;
		}
	}
	m.curRcDrift = curDrift;
	m.maxRcDrift = PxMax(m.maxRcDrift, curDrift);

	// 2) Bay 1 metrics
	if (gArena.b1ForearmJ && gArena.b1FingerJ)
	{
		const PxReal qFore = gArena.b1ForearmJ->getJointPosition(PxArticulationAxis::eSWING1);
		const PxReal qFing = gArena.b1FingerJ->getJointPosition(PxArticulationAxis::eSWING1);
		m.b1MimicErr = PxMax(m.b1MimicErr, PxAbs(qFore - qFing));
	}
	for (size_t i = 0; i < gArena.b1CurtainChecks.size(); ++i)
		m.b1CurtainErr = PxMax(m.b1CurtainErr, computeJointPairErr(gArena.b1CurtainChecks[i]));
	for (size_t i = 0; i < gArena.b1Tower.size(); ++i)
	{
		const PxVec3 p = gArena.b1Tower[i]->getGlobalPose().p;
		if (!p.isFinite()) m.finite = false;
		m.b1TowerDisp = PxMax(m.b1TowerDisp, (p - gArena.b1TowerInitPos[i]).magnitude());
	}
	const bool expectTightMc = (toSolverType(gArena.backend) == PxSolverType::eAVBD) || gArena.forceAvbdOnMc;
	m.b1Pass = m.finite && m.b1MimicErr < 0.08f && m.b1CurtainErr < (expectTightMc ? 0.03f : 0.15f);

	// 3) Bay 2 metrics (cross-domain RC hand <-> MC flail)
	for (size_t i = 0; i < gArena.b2FlailChecks.size(); ++i)
	{
		const PxReal err = computeJointPairErr(gArena.b2FlailChecks[i]);
		if (i == 0u)
			m.b2AttachErr = PxMax(m.b2AttachErr, err);
		else
			m.b2FlailErr = PxMax(m.b2FlailErr, err);
	}
	for (size_t i = 0; i < gArena.b2Pins.size(); ++i)
	{
		const PxVec3 p = gArena.b2Pins[i]->getGlobalPose().p;
		if (!p.isFinite()) m.finite = false;
		m.b2PinDisp = PxMax(m.b2PinDisp, (p - gArena.b2PinInitPos[i]).magnitude());
	}
	const PxReal flailCap = expectTightMc ? 0.025f : 0.15f;
	const bool flailActive = (m.frame < 120u) || (m.b2PinDisp > 0.25f);
	m.b2Pass = m.finite && m.b2AttachErr < flailCap && m.b2FlailErr < flailCap && flailActive;

	// 4) Bay 3 metrics (40 kg crate on floating RC rig on compliant MC bridge)
	if (gArena.b3Plank && gArena.b3Torso && gArena.b3Crate)
	{
		const PxVec3 pPlank = gArena.b3Plank->getGlobalPose().p;
		const PxVec3 pTorso = gArena.b3Torso->getGlobalPose().p;
		const PxVec3 pCrate = gArena.b3Crate->getGlobalPose().p;
		if (!pPlank.isFinite() || !pTorso.isFinite() || !pCrate.isFinite())
			m.finite = false;
		m.b3PlankY = pPlank.y;
		m.b3CrateClearance = pCrate.y - pTorso.y;
		m.b3Pass = m.finite && pPlank.y > 1.15f && pPlank.y < 2.25f &&
			pTorso.y > pPlank.y + 0.15f && m.b3CrateClearance > 0.25f;
	}

	// 5) Bay 4 metrics (closed-loop MC scissor lift + floating RC bot)
	for (size_t i = 0; i < gArena.b4LoopChecks.size(); ++i)
		m.b4LoopErr = PxMax(m.b4LoopErr, computeJointPairErr(gArena.b4LoopChecks[i]));
	if (gArena.b4TopPlate && gArena.b4BotChassis)
	{
		const PxVec3 pTop = gArena.b4TopPlate->getGlobalPose().p;
		const PxVec3 pBot = gArena.b4BotChassis->getGlobalPose().p;
		if (!pTop.isFinite() || !pBot.isFinite())
			m.finite = false;
		gArena.b4TopYMin = PxMin(gArena.b4TopYMin, pTop.y);
		gArena.b4TopYMax = PxMax(gArena.b4TopYMax, pTop.y);
		m.b4TopY = pTop.y;
		m.b4Stroke = gArena.b4TopYMax - gArena.b4TopYMin;
		m.b4BotClearance = pBot.y - pTop.y;
		const PxReal loopCap = expectTightMc ? 0.03f : 0.20f;
		m.b4Pass = m.finite && m.b4LoopErr < loopCap && m.b4BotClearance > 0.10f && pTop.y > 1.8f;
	}

	// 6) Bay 5 metrics (saturated RC ram vs wall + heavy block)
	if (gArena.b5Arm && gArena.b5Wedge)
	{
		const PxTransform armPose = gArena.b5Arm->getGlobalPose();
		const PxVec3 tip = armPose.transform(PxVec3(0.14f, 0.0f, 0.65f));
		const PxReal pen = tip.x - gArena.b5WallFaceX;
		m.b5CurWallPen = PxMax(0.0f, pen);
		m.b5MaxWallPen = PxMax(m.b5MaxWallPen, m.b5CurWallPen);
		m.b5WedgeDisp = PxMax(m.b5WedgeDisp, (gArena.b5Wedge->getGlobalPose().p - gArena.b5WedgeInitPos).magnitude());
		m.b5Pass = m.finite && m.b5MaxWallPen < 0.25f;
	}

	// 7) Bay 6 metrics (RC sphere arm + deformable cloth)
	if (gArena.b6Arm && gArena.b6Cloth && gArena.b6ClothNbVerts > 0u)
	{
		const PxVec4* posPtr = NULL;
		if (gArena.b6ClothIsGpu)
		{
#if PX_SUPPORT_GPU_PHYSX
			if (gArena.b6ClothPosSynced)
			{
				posPtr = gArena.b6GpuPinnedPos;
			}
			else
			{
				PxScopedCudaLock lock(*gArena.cudaManager);
				auto* cu = gArena.cudaManager->getCudaContext();
				const size_t bytes = sizeof(PxVec4) * gArena.b6ClothNbVerts;
				if (cu->memcpyDtoH(gArena.b6GpuPinnedPos,
					reinterpret_cast<CUdeviceptr>(gArena.b6Cloth->getPositionInvMassBufferD()), bytes) == 0)
					posPtr = gArena.b6GpuPinnedPos;
				else
					m.finite = false;
			}
#endif
		}
		else
		{
			posPtr = gArena.b6Cloth->getPositionInvMassBufferH();
		}

		if (posPtr)
		{
			const PxVec3 armCenter = gArena.b6Arm->getGlobalPose().p;
			PxReal frameMaxY = -100.0f;
			PxReal frameMinY = 100.0f;
			for (PxU32 i = 0u; i < gArena.b6ClothNbVerts; ++i)
			{
				const PxVec3 vp = posPtr[i].getXYZ();
				if (!vp.isFinite()) { m.finite = false; break; }
				m.b6MinVertDist = PxMin(m.b6MinVertDist, (vp - armCenter).magnitude());
				frameMaxY = PxMax(frameMaxY, vp.y);
				frameMinY = PxMin(frameMinY, vp.y);
			}
			m.b6MaxVertY = frameMaxY;
			m.b6Pass = m.finite && m.b6MinVertDist > 0.36f && frameMaxY > 1.80f && frameMinY > -0.10f;
		}
	}
	else
	{
		m.b6Pass = m.finite;
	}
}

static bool parseBackendArg(const char* name, BackendMode& out)
{
	if (!name) return false;
	if (std::strcmp(name, "gpu-avbd") == 0 || std::strcmp(name, "gpu_avbd") == 0) { out = eBACKEND_GPU_AVBD; return true; }
	if (std::strcmp(name, "cpu-avbd") == 0 || std::strcmp(name, "cpu_avbd") == 0) { out = eBACKEND_CPU_AVBD; return true; }
	if (std::strcmp(name, "gpu-tgs") == 0  || std::strcmp(name, "gpu_tgs") == 0)  { out = eBACKEND_GPU_TGS;  return true; }
	if (std::strcmp(name, "cpu-tgs") == 0  || std::strcmp(name, "cpu_tgs") == 0)  { out = eBACKEND_CPU_TGS;  return true; }
	if (std::strcmp(name, "gpu-pgs") == 0  || std::strcmp(name, "gpu_pgs") == 0)  { out = eBACKEND_GPU_PGS;  return true; }
	if (std::strcmp(name, "cpu-pgs") == 0  || std::strcmp(name, "cpu_pgs") == 0)  { out = eBACKEND_CPU_PGS;  return true; }
	return false;
}

static void printSummaryLine(BackendMode mode, bool forceAvbd, const ArenaMetrics& m)
{
	std::printf(
		"[COUPLING_RESULT] backend=%-8s forceAvbd=%u status=%-4s frames=%u avgMs=%.2f "
		"rcDrift=%.5f B1(mim=%.4f,curt=%.4f,twr=%.2f) B2(att=%.4f,fl=%.4f,pin=%.2f) "
		"B3(plkY=%.3f/exp=%.3f,clr=%.2f) B4(loop=%.4f,stk=%.2f,bot=%.2f) "
		"B5(pen=%.4f,wdg=%.2f) B6(cloth=%u,d=%.3f,top=%.2f) errs=%u\n",
		getBackendName(mode), unsigned(forceAvbd), m.allPass() ? "PASS" : "FAIL",
		m.frame, m.avgStepMs, double(m.maxRcDrift),
		double(m.b1MimicErr), double(m.b1CurtainErr), double(m.b1TowerDisp),
		double(m.b2AttachErr), double(m.b2FlailErr), double(m.b2PinDisp),
		double(m.b3PlankY), double(m.b3PlankExpectedY), double(m.b3CrateClearance),
		double(m.b4LoopErr), double(m.b4Stroke), double(m.b4BotClearance),
		double(m.b5MaxWallPen), double(m.b5WedgeDisp),
		unsigned(m.b6HasCloth), double(m.b6MinVertDist), double(m.b6MaxVertY),
		m.errorCount);
}

} // namespace

const char* getBackendName(BackendMode mode)
{
	switch (mode)
	{
	case eBACKEND_GPU_AVBD: return "GPU_AVBD";
	case eBACKEND_CPU_AVBD: return "CPU_AVBD";
	case eBACKEND_GPU_TGS:  return "GPU_TGS";
	case eBACKEND_CPU_TGS:  return "CPU_TGS";
	case eBACKEND_GPU_PGS:  return "GPU_PGS";
	case eBACKEND_CPU_PGS:  return "CPU_PGS";
	default: return "UNKNOWN";
	}
}

BackendMode getActiveBackend() { return gArena.backend; }
bool isForceAvbdEnabled() { return gArena.forceAvbdOnMc; }
bool isPaused() { return gArena.paused; }
void setPaused(bool p) { gArena.paused = p; }
void requestSingleStep() { gArena.singleStepPending = true; }
const ArenaMetrics& getMetrics() { return gArena.metrics; }

bool initArena(BackendMode mode, bool forceAvbdOnMc)
{
	if (!gArena.initialized)
	{
		gArena.foundation = PxCreateFoundation(PX_PHYSICS_VERSION, gArena.allocator, gArena.errorCallback);
		if (!gArena.foundation)
			return false;
		gArena.physics = PxCreatePhysics(PX_PHYSICS_VERSION, *gArena.foundation, PxTolerancesScale(), true);
		if (!gArena.physics)
			return false;
		PxInitExtensions(*gArena.physics, NULL);
#if PX_EMSCRIPTEN
		gArena.dispatcher = PxDefaultCpuDispatcherCreate(0);
#else
		gArena.dispatcher = PxDefaultCpuDispatcherCreate(4);
#endif
		gArena.mat = gArena.physics->createMaterial(0.55f, 0.50f, 0.0f);
		gArena.lowFricMat = gArena.physics->createMaterial(0.18f, 0.15f, 0.0f);
#if PX_SUPPORT_GPU_PHYSX
		PxCudaContextManagerDesc cudaDesc;
		gArena.cudaManager = PxCreateCudaContextManager(*gArena.foundation, cudaDesc);
		if (gArena.cudaManager && !gArena.cudaManager->contextIsValid())
		{
			gArena.cudaManager->release();
			gArena.cudaManager = NULL;
		}
#endif
		gArena.initialized = true;
	}

	gArena.backend = mode;
	gArena.forceAvbdOnMc = forceAvbdOnMc;
	gArena.paused = false;
	gArena.singleStepPending = false;
	return buildScene();
}

void stepArena()
{
	if (!gArena.scene)
		return;
	if (gArena.paused && !gArena.singleStepPending)
		return;
	gArena.singleStepPending = false;
	updateDrivesAndMetrics(1.0f / 60.0f);
	if (gArena.metrics.frame % 120u == 0u)
		printSummaryLine(gArena.backend, gArena.forceAvbdOnMc, gArena.metrics);
}

bool switchBackend(BackendMode mode)
{
	gArena.backend = mode;
	return buildScene();
}

bool toggleForceAvbd()
{
	gArena.forceAvbdOnMc = !gArena.forceAvbdOnMc;
	return buildScene();
}

bool resetArena()
{
	return buildScene();
}

void cleanupArena()
{
	releaseSceneOnly();
	if (gArena.lowFricMat) { gArena.lowFricMat->release(); gArena.lowFricMat = NULL; }
	if (gArena.mat) { gArena.mat->release(); gArena.mat = NULL; }
#if PX_SUPPORT_GPU_PHYSX
	if (gArena.cudaManager) { gArena.cudaManager->release(); gArena.cudaManager = NULL; }
#endif
	if (gArena.dispatcher) { gArena.dispatcher->release(); gArena.dispatcher = NULL; }
	if (gArena.initialized)
	{
		PxCloseExtensions();
		gArena.initialized = false;
	}
	if (gArena.physics) { gArena.physics->release(); gArena.physics = NULL; }
	if (gArena.foundation) { gArena.foundation->release(); gArena.foundation = NULL; }
}

void collectRenderSnapshot(RenderActorsSnapshot& out)
{
	out.staticActors = gArena.staticActors;
	out.rigidActors = gArena.rigidActors;
	out.mcChainActors = gArena.mcChainActors;
	out.mcScissorActors = gArena.mcScissorActors;
	out.rcLinks.clear();
	for (size_t ai = 0; ai < gArena.rcArticulations.size(); ++ai)
	{
		PxArticulationReducedCoordinate* art = gArena.rcArticulations[ai];
		const PxU32 nl = art->getNbLinks();
		std::vector<PxArticulationLink*> links(nl, NULL);
		art->getLinks(links.data(), nl);
		for (PxU32 li = 0u; li < nl; ++li)
			out.rcLinks.push_back(links[li]);
	}

	out.debugLines.clear();
	const PxVec3 green(0.15f, 0.95f, 0.30f);
	const PxVec3 red(1.00f, 0.15f, 0.15f);
	const PxVec3 cyan(0.15f, 0.85f, 0.98f);
	const PxVec3 yellow(1.00f, 0.90f, 0.15f);

	// Bay 2: highlight cross-domain RC-hand <-> MC-flail bridge anchor health
	if (!gArena.b2FlailChecks.empty())
	{
		const JointCheckPair& p = gArena.b2FlailChecks[0];
		const PxVec3 wa = p.actorA->getGlobalPose().transform(p.localA);
		const PxVec3 wb = p.actorB->getGlobalPose().transform(p.localB);
		const PxVec3 col = ((wa - wb).magnitude() < 0.02f) ? green : red;
		out.debugLines.push_back({ wa - PxVec3(0.0f, 0.0f, 0.25f), wa + PxVec3(0.0f, 0.0f, 0.25f), col });
		out.debugLines.push_back({ wa, wb, col });
	}

	// Bay 3: draw spring suspension lines + green analytical equilibrium height line
	if (gArena.b3Plank)
	{
		const PxTransform tp = gArena.b3Plank->getGlobalPose();
		out.debugLines.push_back({ gArena.b3SpringAnchorL, tp.transform(PxVec3(-1.15f, 0.0f, 0.0f)), cyan });
		out.debugLines.push_back({ gArena.b3SpringAnchorR, tp.transform(PxVec3( 1.15f, 0.0f, 0.0f)), cyan });
		const PxReal ey = gArena.metrics.b3PlankExpectedY;
		out.debugLines.push_back({ PxVec3(9.0f - 1.45f, ey, 0.82f), PxVec3(9.0f + 1.45f, ey, 0.82f), green });
	}

	// Bay 4: highlight closed-loop scissor X-pivot health markers
	for (size_t i = 0; i < gArena.b4LoopChecks.size(); ++i)
	{
		const JointCheckPair& p = gArena.b4LoopChecks[i];
		const PxVec3 wa = p.actorA->getGlobalPose().transform(p.localA);
		const PxVec3 wb = p.actorB->getGlobalPose().transform(p.localB);
		const PxReal err = computeJointPairErr(p);
		const PxVec3 col = (err < 0.02f) ? green : red;
		out.debugLines.push_back({ wa - PxVec3(0.08f, 0.0f, 0.0f), wa + PxVec3(0.08f, 0.0f, 0.0f), col });
		if (err > 0.002f)
			out.debugLines.push_back({ wa, wb, yellow });
	}

	// Bay 5: draw wall contact plane guide
	out.debugLines.push_back({ PxVec3(gArena.b5WallFaceX, 0.05f, -9.9f), PxVec3(gArena.b5WallFaceX, 2.15f, -9.9f), yellow });
	out.debugLines.push_back({ PxVec3(gArena.b5WallFaceX, 0.05f, -8.1f), PxVec3(gArena.b5WallFaceX, 2.15f, -8.1f), yellow });

	// Bay 6: cloth mesh & live vertices
	out.clothMesh = gArena.b6ClothMesh;
	if (gArena.b6Cloth)
		out.clothPositions = gArena.b6ClothIsGpu ? gArena.b6GpuPinnedPos : gArena.b6Cloth->getPositionInvMassBufferH();
	else
		out.clothPositions = NULL;
}

} // namespace couplingDemo

#ifdef RENDER_SNIPPET
extern void renderLoopCoupling(couplingDemo::BackendMode initialMode, bool initialForceAvbd);
#endif

int snippetMain(int argc, const char* const* argv)
{
	using namespace couplingDemo;
	std::setvbuf(stdout, NULL, _IONBF, 0);

	bool headless = false;
	bool verifyAll = false;
	bool traceBays = false;
	BackendMode mode = eBACKEND_GPU_AVBD;
	bool forceAvbd = true;
	PxU32 frames = 180u;

#if PX_EMSCRIPTEN
	{
		const int webSolver = EM_ASM_INT({
			const s = (new URLSearchParams(location.search).get('solver') || '').toLowerCase();
			if (s === 'gpu_avbd' || s === 'gpu-avbd' || s === 'avbd') return 0;
			if (s === 'cpu_avbd' || s === 'cpu-avbd') return 1;
			if (s === 'gpu_tgs' || s === 'gpu-tgs' || s === 'tgs') return 2;
			if (s === 'cpu_tgs' || s === 'cpu-tgs') return 3;
			if (s === 'gpu_pgs' || s === 'gpu-pgs' || s === 'pgs') return 4;
			if (s === 'cpu_pgs' || s === 'cpu-pgs') return 5;
			return -1;
		});
		if (webSolver >= 0 && webSolver < int(eBACKEND_COUNT))
			mode = BackendMode(webSolver);
		const int webForceAvbd = EM_ASM_INT({
			const f = new URLSearchParams(location.search).get('forceAvbd');
			if (f === '0' || f === 'false' || f === 'off') return 0;
			if (f === '1' || f === 'true' || f === 'on') return 1;
			return -1;
		});
		if (webForceAvbd == 0)
			forceAvbd = false;
		else if (webForceAvbd == 1)
			forceAvbd = true;
	}
#endif

	for (int i = 1; i < argc; ++i)
	{
		const char* arg = argv[i];
		if (!arg) continue;
		if (std::strcmp(arg, "--headless") == 0) headless = true;
		else if (std::strcmp(arg, "--verify-all") == 0) { verifyAll = true; headless = true; }
		else if (std::strcmp(arg, "--trace-bays") == 0) { traceBays = true; headless = true; }
		else if (std::strcmp(arg, "--no-force-avbd") == 0) forceAvbd = false;
		else if (std::strncmp(arg, "--solver=", 9) == 0) parseBackendArg(arg + 9, mode);
		else if (std::strncmp(arg, "--frames=", 9) == 0) frames = PxMax(1u, PxU32(std::strtoul(arg + 9, NULL, 10)));
		else if (std::strncmp(arg, "--iter-cap=", 11) == 0) gArena.maxPosIters = PxMax(1u, PxU32(std::strtoul(arg + 11, NULL, 10)));
	}

#ifndef RENDER_SNIPPET
	headless = true;
#endif

	if (verifyAll)
	{
		int passed = 0;
		const int total = int(eBACKEND_COUNT);
		for (int bi = 0; bi < int(eBACKEND_COUNT); ++bi)
		{
			const BackendMode bm = BackendMode(bi);
			if (!initArena(bm, forceAvbd))
			{
				std::printf("[COUPLING_RESULT] backend=%-8s status=FAIL (init failed)\n", getBackendName(bm));
				continue;
			}
			for (PxU32 f = 0u; f < frames; ++f)
				updateDrivesAndMetrics(1.0f / 60.0f);
			const ArenaMetrics m = getMetrics();
			printSummaryLine(bm, forceAvbd, m);
			if (m.allPass())
				++passed;
		}
		cleanupArena();
		std::printf("\n[COUPLING_MATRIX_SUMMARY] passed=%d/%d\n", passed, total);
		return (passed == total) ? 0 : 1;
	}

	if (headless)
	{
		if (!initArena(mode, forceAvbd))
			return 2;
		PxReal prevTopVy = 0.0f, maxTopDvy = 0.0f, maxTopW = 0.0f, maxTopTilt = 0.0f;
		PxReal prevBotVy = 0.0f, maxBotDvy = 0.0f;
		PxReal minQUpper = 10.0f, maxQUpper = -10.0f, maxUpperTrackErr = 0.0f, maxCurtZ = 0.0f;
		for (PxU32 f = 0u; f < frames; ++f)
		{
			updateDrivesAndMetrics(1.0f / 60.0f);
			if (traceBays)
			{
				const PxReal t = PxReal(f) / 60.0f;
				const PxReal tgtU = 0.92f * PxSin(2.2f * t);
				const PxReal qU = gArena.b1UpperJ ? gArena.b1UpperJ->getJointPosition(PxArticulationAxis::eSWING1) : 0.0f;
				const PxReal qF = gArena.b1ForearmJ ? gArena.b1ForearmJ->getJointPosition(PxArticulationAxis::eSWING1) : 0.0f;
				const PxReal qG = gArena.b1FingerJ ? gArena.b1FingerJ->getJointPosition(PxArticulationAxis::eSWING1) : 0.0f;
				minQUpper = PxMin(minQUpper, qU);
				maxQUpper = PxMax(maxQUpper, qU);
				maxUpperTrackErr = PxMax(maxUpperTrackErr, PxAbs(qU - tgtU));
				PxReal curtZ = 0.0f;
				for (size_t i = 0; i < gArena.b1CurtainChecks.size(); ++i)
				{
					const PxVec3 p = gArena.b1CurtainChecks[i].actorB->getGlobalPose().p;
					curtZ = PxMax(curtZ, PxAbs(p.z - (-0.85f)));
				}
				maxCurtZ = PxMax(maxCurtZ, curtZ);
				const PxTransform tp = gArena.b4TopPlate ? gArena.b4TopPlate->getGlobalPose() : PxTransform(PxIdentity);
				const PxVec3 tv = gArena.b4TopPlate ? gArena.b4TopPlate->getRigidDynamic().getLinearVelocity() : PxVec3(0.0f);
				const PxVec3 tw = gArena.b4TopPlate ? gArena.b4TopPlate->getRigidDynamic().getAngularVelocity() : PxVec3(0.0f);
				const PxVec3 bv = gArena.b4BotChassis ? gArena.b4BotChassis->getLinearVelocity() : PxVec3(0.0f);
				const PxVec3 up = tp.q.getBasisVector1();
				const PxReal tiltDeg = PxAcos(PxClamp(up.y, -1.0f, 1.0f)) * (180.0f / PxPi);
				if (f > 5u)
				{
					maxTopDvy = PxMax(maxTopDvy, PxAbs(tv.y - prevTopVy));
					maxBotDvy = PxMax(maxBotDvy, PxAbs(bv.y - prevBotVy));
					maxTopW = PxMax(maxTopW, tw.magnitude());
					maxTopTilt = PxMax(maxTopTilt, tiltDeg);
				}
				prevTopVy = tv.y;
				prevBotVy = bv.y;
				if ((f % 15u) == 0u || (f >= 75u && f <= 135u && (f % 5u) == 0u))
				{
					PxReal b6MinY = 100.0f, b6MaxY = -100.0f, b6MeanSpd = 0.0f, b6MaxSpd = 0.0f;
					PxReal b6GndSpd = 0.0f, b6GndMaxSpd = 0.0f;
					PxU32 b6GndCnt = 0u;
					PxVec3 b6Com(0.0f);
					if (gArena.b6Cloth && gArena.b6ClothNbVerts > 0u)
					{
						const PxVec4* posPtr = NULL;
						const PxVec4* velPtr = NULL;
						if (gArena.b6ClothIsGpu)
						{
#if PX_SUPPORT_GPU_PHYSX
							PxScopedCudaLock lock(*gArena.cudaManager);
							auto* cu = gArena.cudaManager->getCudaContext();
							const size_t bytes = sizeof(PxVec4) * gArena.b6ClothNbVerts;
							cu->memcpyDtoH(gArena.b6GpuPinnedPos,
								reinterpret_cast<CUdeviceptr>(gArena.b6Cloth->getPositionInvMassBufferD()), bytes);
							cu->memcpyDtoH(gArena.b6GpuPinnedVel,
								reinterpret_cast<CUdeviceptr>(gArena.b6Cloth->getVelocityBufferD()), bytes);
							posPtr = gArena.b6GpuPinnedPos;
							velPtr = gArena.b6GpuPinnedVel;
#endif
						}
						else
						{
							posPtr = gArena.b6Cloth->getPositionInvMassBufferH();
							velPtr = gArena.b6Cloth->getVelocityBufferH();
						}
						if (posPtr && velPtr)
						{
							for (PxU32 k = 0u; k < gArena.b6ClothNbVerts; ++k)
							{
								const PxVec3 p = posPtr[k].getXYZ();
								const PxVec3 v = velPtr[k].getXYZ();
								const PxReal spd = v.magnitude();
								b6MinY = PxMin(b6MinY, p.y);
								b6MaxY = PxMax(b6MaxY, p.y);
								b6Com += p;
								b6MeanSpd += spd;
								b6MaxSpd = PxMax(b6MaxSpd, spd);
								if (p.y < 0.15f)
								{
									++b6GndCnt;
									b6GndSpd += spd;
									b6GndMaxSpd = PxMax(b6GndMaxSpd, spd);
								}
							}
							b6Com /= PxReal(gArena.b6ClothNbVerts);
							b6MeanSpd /= PxReal(gArena.b6ClothNbVerts);
							if (b6GndCnt > 0u) b6GndSpd /= PxReal(b6GndCnt);
							PxReal b6MeanStretch = 0.0f, b6MaxStretch = 0.0f;
							PxU32 b6EdgeCnt = 0u;
							if (gArena.b6ClothMesh)
							{
								const PxU32 nbT = gArena.b6ClothMesh->getNbTriangles();
								const PxVec3* rv = gArena.b6ClothMesh->getVertices();
								const bool s16 = gArena.b6ClothMesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
								const void* idxBuf = gArena.b6ClothMesh->getTriangles();
								for (PxU32 ti = 0u; ti < nbT; ++ti)
								{
									PxU32 v[3];
									for (PxU32 c = 0u; c < 3u; ++c)
										v[c] = s16 ? static_cast<const PxU16*>(idxBuf)[3u * ti + c]
											: static_cast<const PxU32*>(idxBuf)[3u * ti + c];
									for (PxU32 c = 0u; c < 3u; ++c)
									{
										const PxU32 a = v[c], b = v[(c + 1u) % 3u];
										const PxReal l0 = (rv[a] - rv[b]).magnitude();
										if (l0 > 1.0e-5f)
										{
											const PxReal s = (posPtr[a].getXYZ() - posPtr[b].getXYZ()).magnitude() / l0;
											b6MeanStretch += s;
											b6MaxStretch = PxMax(b6MaxStretch, s);
											++b6EdgeCnt;
										}
									}
								}
								if (b6EdgeCnt > 0u) b6MeanStretch /= PxReal(b6EdgeCnt);
							}
							const PxVec3 armP = gArena.b6Arm ? gArena.b6Arm->getGlobalPose().p : PxVec3(0.0f);
							const PxReal offXZ = PxSqrt((b6Com.x - armP.x) * (b6Com.x - armP.x) + (b6Com.z - armP.z) * (b6Com.z - armP.z));
							std::printf("[TRACE %s f=%3u] B1(qU=%+.3f/tgt=%+.3f qF=%+.3f qG=%+.3f curtDZ=%.3f) B4(topY=%.3f vy=%+.3f w=(%+.2f,%+.2f,%+.2f) tilt=%.2f botVy=%+.3f) B6(minY=%.3f maxY=%.3f com=(%.2f,%.2f,%.2f) arm=(%.2f,%.2f) off=%.2f str=%.3f/%.3f vMean=%.3f vMax=%.3f gnd=%u gndV=%.3f/%.3f)\n",
								getBackendName(mode), f, double(qU), double(tgtU), double(qF), double(qG), double(curtZ),
								double(tp.p.y), double(tv.y), double(tw.x), double(tw.y), double(tw.z), double(tiltDeg), double(bv.y),
								double(b6MinY), double(b6MaxY),
								double(b6Com.x), double(b6Com.y), double(b6Com.z),
								double(armP.x), double(armP.z), double(offXZ),
								double(b6MeanStretch), double(b6MaxStretch),
								double(b6MeanSpd), double(b6MaxSpd), b6GndCnt, double(b6GndSpd), double(b6GndMaxSpd));
						}
					}
				}
			}
		}
		if (traceBays)
		{
			std::printf("[TRACE_SUMMARY %s] B1(qU=[%+.3f,%+.3f] maxTrackErr=%.3f maxCurtDZ=%.3f) B4(maxTopDvy=%.3f maxTopW=%.3f maxTilt=%.2fdeg maxBotDvy=%.3f)\n",
				getBackendName(mode), double(minQUpper), double(maxQUpper), double(maxUpperTrackErr), double(maxCurtZ),
				double(maxTopDvy), double(maxTopW), double(maxTopTilt), double(maxBotDvy));
		}
		const ArenaMetrics m = getMetrics();
		printSummaryLine(mode, forceAvbd, m);
		cleanupArena();
		return m.allPass() ? 0 : 1;
	}

#ifdef RENDER_SNIPPET
	renderLoopCoupling(mode, forceAvbd);
#endif
	return 0;
}
