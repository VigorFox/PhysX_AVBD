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
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

// ****************************************************************************
// Articulation All-Joints RC & MC Gallery.
// Showcases all PhysX articulation joint types (Fix, Revolute, Revolute
// Unwrapped multi-turn, Prismatic 2-axis, Spherical 3-link gimbal, native D6
// multi-DOF, Closed-Loop Scissor Lift & 4-Bar Crank-Rocker, plus RC Mimic &
// Fixed Tendon) in paired RC (PxArticulationReducedCoordinate) and MC
// (PxMaximalArticulation) twins, with live switching across:
//   - GPU AVBD (MC = Native GPU AVBD)
//   - GPU TGS  (MC = Native GPU TGS vs Embedded GPU AVBD)
//   - GPU PGS  (MC = Native GPU PGS vs Embedded GPU AVBD)
//   - Coordinate Mode: RC+MC side-by-side / RC Only / MC Only
// ****************************************************************************

#include "SnippetDirectGPUAPIArticulation.h"
#include "../snippetutils/SnippetUtils.h"
#include "extensions/PxMaximalArticulation.h"
#if PX_SUPPORT_GPU_PHYSX
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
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
#include <vector>

using namespace physx;

namespace articShowcase
{

namespace
{

static const PxReal kTwinOffsetX = 1.55f;
static const PxReal kRadToDeg = 180.0f / PxPi;
#if PX_EMSCRIPTEN
static const PxU32 kArticPosIters = 12u;
static const PxU32 kArticVelIters = 2u;
#else
static const PxU32 kArticPosIters = 12u;
static const PxU32 kArticVelIters = 3u;
#endif

struct GalleryErrorCallback : PxDefaultErrorCallback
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
	bool lockZ; // false for Z sliding rail in actorA frame
};

struct GalleryState
{
	PxDefaultAllocator allocator;
	GalleryErrorCallback errorCallback;
	PxFoundation* foundation = NULL;
	PxPhysics* physics = NULL;
	PxDefaultCpuDispatcher* dispatcher = NULL;
#if PX_SUPPORT_GPU_PHYSX
	PxCudaContextManager* cudaManager = NULL;
#endif
	PxScene* scene = NULL;
	PxMaterial* mat = NULL;

	SolverPreset solverPreset = eSOLVER_GPU_AVBD;
	CoordMode coordMode = eCOORD_BOTH;
	bool paused = false;
	bool singleStepPending = false;
	bool initialized = false;

	GalleryMetrics metrics;
	double stepMsAccum = 0.0;

	// Render-categorized handles
	std::vector<PxRigidActor*> staticActors;
	std::vector<PxRigidActor*> rigidActors;
	std::vector<PxArticulationReducedCoordinate*> rcArtics;
	std::vector<PxMaximalArticulation*> mcArtics;
	std::vector<PxRigidActor*> mcLinkActors;
	std::vector<PxRigidActor*> mcD6Actors;
	std::vector<PxJoint*> joints;

	// Station 1: Scissor Lift + Cargo
	PxArticulationJointReducedCoordinate* s1RcDrive = NULL;
	PxArticulationLink* s1RcTop = NULL;
	PxReal s1RcTopMinY = PX_MAX_F32;
	PxReal s1RcTopMaxY = -PX_MAX_F32;
	std::vector<JointCheckPair> s1RcLoops;

	PxMaximalArticulationJoint* s1McDrive = NULL;
	PxMaximalArticulationLink* s1McTop = NULL;
	PxReal s1McTopMinY = PX_MAX_F32;
	PxReal s1McTopMaxY = -PX_MAX_F32;
	std::vector<JointCheckPair> s1McLoops;

	// Station 2: Revolute + Revolute-Unwrapped Multi-Turn
	PxArticulationJointReducedCoordinate* s2RcRev = NULL;
	PxArticulationJointReducedCoordinate* s2RcUnwrap = NULL;
	PxMaximalArticulationJoint* s2McRev = NULL;
	PxMaximalArticulationJoint* s2McUnwrap = NULL;

	// Station 3: Prismatic 2-Axis XY Gantry + 12 kg Payload
	PxArticulationJointReducedCoordinate* s3RcPrisY = NULL;
	PxArticulationJointReducedCoordinate* s3RcPrisX = NULL;
	PxArticulationLink* s3RcTray = NULL;
	PxRigidDynamic* s3RcPayload = NULL;

	PxMaximalArticulationJoint* s3McPrisY = NULL;
	PxMaximalArticulationJoint* s3McPrisX = NULL;
	PxMaximalArticulationLink* s3McTray = NULL;
	PxRigidDynamic* s3McPayload = NULL;

	// Station 4: Spherical 3-Link Gimbal Chain
	PxArticulationReducedCoordinate* s4RcArt = NULL;
	PxArticulationJointReducedCoordinate* s4RcJ1 = NULL;
	PxArticulationLink* s4RcBob = NULL;
	PxVec3 s4RcBobInit = PxVec3(0.0f);

	PxMaximalArticulation* s4McArt = NULL;
	PxMaximalArticulationJoint* s4McJ1 = NULL;
	PxMaximalArticulationLink* s4McBob = NULL;
	PxVec3 s4McBobInit = PxVec3(0.0f);
	std::vector<JointCheckPair> s4McChecks;

	// Station 5: Fix 4-Segment Cantilever + 15 kg Anvil
	PxArticulationLink* s5RcTip = NULL;
	PxRigidDynamic* s5RcAnvil = NULL;
	PxMaximalArticulationLink* s5McTip = NULL;
	PxRigidDynamic* s5McAnvil = NULL;
	PxVec3 s5RefCenter = PxVec3(0.0f, 2.02f, -4.67f);

	// Station 6: Closed-Loop 4-Bar Crank-Rocker + MC Native D6 + RC Mimic/Tendon
	PxArticulationJointReducedCoordinate* s6RcCrankJ = NULL;
	PxArticulationJointReducedCoordinate* s6RcRockerJ = NULL;
	PxArticulationJointReducedCoordinate* s6RcMimicJ = NULL;
	std::vector<JointCheckPair> s6RcLoops;

	PxMaximalArticulationJoint* s6McCrankJ = NULL;
	PxMaximalArticulationJoint* s6McD6J = NULL;
	PxReal s6McD6MinY = PX_MAX_F32;
	PxReal s6McD6MaxY = -PX_MAX_F32;
	std::vector<JointCheckPair> s6McLoops;
};

static GalleryState gState;

static bool presetUsesGpu(SolverPreset p)
{
	return p == eSOLVER_GPU_AVBD ||
		p == eSOLVER_GPU_TGS_MC_TGS || p == eSOLVER_GPU_TGS_MC_AVBD ||
		p == eSOLVER_GPU_PGS_MC_PGS || p == eSOLVER_GPU_PGS_MC_AVBD;
}

static PxSolverType::Enum presetSolverType(SolverPreset p)
{
	switch (p)
	{
	case eSOLVER_GPU_AVBD:
	case eSOLVER_CPU_AVBD:
		return PxSolverType::eAVBD;
	case eSOLVER_GPU_TGS_MC_TGS:
	case eSOLVER_GPU_TGS_MC_AVBD:
	case eSOLVER_CPU_TGS_MC_TGS:
	case eSOLVER_CPU_TGS_MC_AVBD:
		return PxSolverType::eTGS;
	case eSOLVER_GPU_PGS_MC_PGS:
	case eSOLVER_GPU_PGS_MC_AVBD:
	case eSOLVER_CPU_PGS_MC_PGS:
	case eSOLVER_CPU_PGS_MC_AVBD:
	default:
		return PxSolverType::ePGS;
	}
}

static bool presetForceAvbdOnMc(SolverPreset p)
{
	return p == eSOLVER_GPU_TGS_MC_AVBD || p == eSOLVER_GPU_PGS_MC_AVBD ||
		p == eSOLVER_CPU_TGS_MC_AVBD || p == eSOLVER_CPU_PGS_MC_AVBD;
}

static bool presetMcUsesAvbd(SolverPreset p)
{
	return presetSolverType(p) == PxSolverType::eAVBD || presetForceAvbdOnMc(p);
}

static bool buildRcEnabled()
{
	return gState.coordMode == eCOORD_BOTH || gState.coordMode == eCOORD_RC_ONLY;
}

static bool buildMcEnabled()
{
	return gState.coordMode == eCOORD_BOTH || gState.coordMode == eCOORD_MC_ONLY;
}

static PxFilterFlags galleryFilterShader(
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

static void registerMcLinks(PxMaximalArticulation* mc, PxMaximalArticulationLink* specialD6Link = NULL)
{
	if (!mc)
		return;
	const PxU32 n = mc->getNbLinks();
	std::vector<PxMaximalArticulationLink*> links(n, NULL);
	mc->getLinks(links.data(), n);
	for (PxU32 i = 0u; i < n; ++i)
	{
		if (links[i] == specialD6Link)
			gState.mcD6Actors.push_back(&links[i]->getRigidDynamic());
		else
			gState.mcLinkActors.push_back(&links[i]->getRigidDynamic());
	}
}

static PxMaximalArticulation* createConfiguredMc(bool fixBase, PxU32 posIters = kArticPosIters, PxU32 velIters = kArticVelIters)
{
	PxMaximalArticulation* mc = PxCreateMaximalArticulation(*gState.physics);
	PxMaximalArticulationFlags flags = PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION;
	if (fixBase)
		flags |= PxMaximalArticulationFlag::eFIX_BASE;
	if (presetForceAvbdOnMc(gState.solverPreset))
		flags |= PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER;
	mc->setArticulationFlags(flags);
	mc->setSolverIterationCounts(posIters, velIters);
	return mc;
}

static PxReal computeRcDrift(PxArticulationReducedCoordinate* art)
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

static PxReal computeMcTreeDrift(PxMaximalArticulation* mc)
{
	if (!mc)
		return 0.0f;
	PxReal maxDrift = 0.0f;
	const PxU32 n = mc->getNbLinks();
	std::vector<PxMaximalArticulationLink*> links(n, NULL);
	mc->getLinks(links.data(), n);
	for (PxU32 i = 1u; i < n; ++i)
	{
		PxMaximalArticulationLink* link = links[i];
		PxMaximalArticulationJoint* j = link->getInboundJoint();
		if (!j)
			continue;
		const PxTransform wp = j->getParentLink().getGlobalPose() * j->getParentPose();
		const PxTransform wc = link->getGlobalPose() * j->getChildPose();
		PxVec3 d = wc.p - wp.p;
		const PxMaximalArticulationJointType::Enum jt = j->getJointType();
		if (jt == PxMaximalArticulationJointType::ePRISMATIC || jt == PxMaximalArticulationJointType::eD6)
		{
			if (j->getMotion(PxMaximalArticulationAxis::eX) != PxMaximalArticulationMotion::eLOCKED)
			{
				const PxVec3 ax = wp.q.getBasisVector0();
				d -= ax * ax.dot(d);
			}
			if (j->getMotion(PxMaximalArticulationAxis::eY) != PxMaximalArticulationMotion::eLOCKED)
			{
				const PxVec3 ax = wp.q.getBasisVector1();
				d -= ax * ax.dot(d);
			}
			if (j->getMotion(PxMaximalArticulationAxis::eZ) != PxMaximalArticulationMotion::eLOCKED)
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
	const PxVec3 diff = wa - wb;
	if (!p.lockZ)
	{
		PxVec3 localDiff = poseA.q.rotateInv(diff);
		localDiff.z = 0.0f;
		return localDiff.magnitude();
	}
	return diff.magnitude();
}

static void spawnScissorCargo(PxReal tx, PxReal deckTopY, PxReal bz)
{
	PxPhysics& phys = *gState.physics;
	PxScene& scene = *gState.scene;
	PxMaterial& mat = *gState.mat;

	const PxReal h = 0.19f;
	for (int layer = 0; layer < 2; ++layer)
	{
		for (int side = -1; side <= 1; side += 2)
		{
			const PxVec3 pos(tx + PxReal(side) * 0.24f, deckTopY + h + 0.008f + PxReal(layer) * (2.0f * h + 0.006f), bz);
			PxRigidDynamic* box = PxCreateDynamic(phys, PxTransform(pos), PxBoxGeometry(h, h, h), mat, 1.0f);
			PxRigidBodyExt::setMassAndUpdateInertia(*box, 1.2f);
			box->setSolverIterationCounts(12u, 2u);
			scene.addActor(*box);
			gState.rigidActors.push_back(box);
		}
	}
}

// ============================================================================
// Station 1 (x = -10.5, z = +4.0): Closed-Loop Scissor Lift + Cargo Boxes
// Joints: eFIX + ePRISMATIC (drive+limit) + eREVOLUTE + Closed-Loop Spherical
//         & D6 Sliding Rail. Paired RC (left) and MC (right) twins!
// ============================================================================
static void buildStation1Scissor(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gState.physics;
	PxScene& scene = *gState.scene;
	PxMaterial& mat = *gState.mat;

	const PxReal runnerLen = 1.8f;
	const PxReal halfRunner = 0.9f;
	const PxReal spanZ = 1.6f;
	const PxReal halfSpan = 0.8f;
	const PxReal cosA = spanZ / runnerLen;
	const PxReal ang = PxAcos(cosA);
	const PxReal sinA = PxSin(ang);
	const PxQuat leftRot(-ang, PxVec3(1.0f, 0.0f, 0.0f));
	const PxQuat rightRot(ang, PxVec3(1.0f, 0.0f, 0.0f));
	const PxReal stageH = 2.0f * halfRunner * sinA;
	const PxReal sideX[2] = { -0.46f, 0.46f };
	const PxReal deckBottomY = 0.555f + 2.0f * stageH;
	const PxReal deckHalfY = 0.09f;
	const PxReal deckCenterY = deckBottomY + deckHalfY;

	// ---- RC Scissor Twin (left) ----
	if (buildRcEnabled())
	{
		const PxReal tx = bx - kTwinOffsetX;
		PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
		art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		art->setSolverIterationCounts(kArticPosIters, kArticVelIters);

		PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(tx, 0.255f, bz)));
		PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.66f, 0.25f, 1.20f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*base, 10.0f);

		PxArticulationLink* leftRoot = art->createLink(base, PxTransform(PxVec3(tx, 0.555f, bz - halfSpan)));
		PxRigidActorExt::createExclusiveShape(*leftRoot, PxBoxGeometry(0.55f, 0.055f, 0.055f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*leftRoot, 1.5f);
		{
			PxArticulationJointReducedCoordinate* j = leftRoot->getInboundJoint();
			j->setJointType(PxArticulationJointType::eFIX);
			j->setParentPose(PxTransform(PxVec3(0.0f, 0.30f, -halfSpan)));
			j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
		}

		PxArticulationLink* rightRoot = art->createLink(base, PxTransform(PxVec3(tx, 0.555f, bz + halfSpan)));
		PxRigidActorExt::createExclusiveShape(*rightRoot, PxBoxGeometry(0.55f, 0.055f, 0.055f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*rightRoot, 1.5f);
		PxArticulationJointReducedCoordinate* driveJ = rightRoot->getInboundJoint();
		driveJ->setJointType(PxArticulationJointType::ePRISMATIC);
		driveJ->setParentPose(PxTransform(PxVec3(0.0f, 0.30f, halfSpan)));
		driveJ->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
		driveJ->setMotion(PxArticulationAxis::eZ, PxArticulationMotion::eLIMITED);
		driveJ->setLimitParams(PxArticulationAxis::eZ, PxArticulationLimit(-1.05f, 0.10f));
		driveJ->setDriveParams(PxArticulationAxis::eZ,
			PxArticulationDrive(80000.0f, 1200.0f, 250000.0f, PxArticulationDriveType::eFORCE));

		PxArticulationLink* topL[2] = { NULL, NULL };
		PxArticulationLink* topR[2] = { NULL, NULL };
		for (int s = 0; s < 2; ++s)
		{
			const PxReal sx = sideX[s];
			PxArticulationLink* prevL = leftRoot;
			PxArticulationLink* prevR = rightRoot;
			for (int st = 0; st < 2; ++st)
			{
				const PxReal cy = 0.555f + (PxReal(st) + 0.5f) * stageH;
				const PxVec3 leftAnchorW(tx + sx, 0.555f + PxReal(st) * stageH, bz - halfSpan);
				const PxVec3 rightAnchorW(tx + sx, 0.555f + PxReal(st) * stageH, bz + halfSpan);

				PxArticulationLink* lLink = art->createLink(prevL, PxTransform(PxVec3(tx + sx, cy, bz), leftRot));
				PxRigidActorExt::createExclusiveShape(*lLink, PxBoxGeometry(0.045f, 0.045f, halfRunner), mat);
				PxRigidBodyExt::setMassAndUpdateInertia(*lLink, 1.2f);
				{
					PxArticulationJointReducedCoordinate* j = lLink->getInboundJoint();
					j->setJointType(PxArticulationJointType::eREVOLUTE);
					const PxTransform pPose = prevL->getGlobalPose();
					j->setParentPose(PxTransform(pPose.transformInv(leftAnchorW), pPose.q.getConjugate()));
					j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -halfRunner), leftRot.getConjugate()));
					j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
				}

				PxArticulationLink* rLink = art->createLink(prevR, PxTransform(PxVec3(tx + sx, cy, bz), rightRot));
				PxRigidActorExt::createExclusiveShape(*rLink, PxBoxGeometry(0.045f, 0.045f, halfRunner), mat);
				PxRigidBodyExt::setMassAndUpdateInertia(*rLink, 1.2f);
				{
					PxArticulationJointReducedCoordinate* j = rLink->getInboundJoint();
					j->setJointType(PxArticulationJointType::eREVOLUTE);
					const PxTransform pPose = prevR->getGlobalPose();
					j->setParentPose(PxTransform(pPose.transformInv(rightAnchorW), pPose.q.getConjugate()));
					j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, halfRunner), rightRot.getConjugate()));
					j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
				}

				PxD6Joint* pivot = PxD6JointCreate(phys, lLink, PxTransform(PxIdentity), rLink, PxTransform(PxIdentity));
				pivot->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
				pivot->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
				pivot->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
				pivot->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, false);
				gState.joints.push_back(pivot);
				gState.s1RcLoops.push_back({ lLink, PxVec3(0.0f), rLink, PxVec3(0.0f), true });

				prevL = rLink;
				prevR = lLink;
			}
			topL[s] = prevL;
			topR[s] = prevR;
		}

		PxArticulationLink* topPlate = art->createLink(topL[0], PxTransform(PxVec3(tx, deckCenterY, bz)));
		PxRigidActorExt::createExclusiveShape(*topPlate, PxBoxGeometry(0.75f, deckHalfY, 1.15f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*topPlate, 3.0f);
		{
			PxArticulationJointReducedCoordinate* j = topPlate->getInboundJoint();
			j->setJointType(PxArticulationJointType::eREVOLUTE);
			const PxVec3 hingeW(tx + sideX[0], deckBottomY, bz - halfSpan);
			const PxTransform pPose = topL[0]->getGlobalPose();
			j->setParentPose(PxTransform(pPose.transformInv(hingeW), pPose.q.getConjugate()));
			j->setChildPose(PxTransform(PxVec3(sideX[0], -deckHalfY, -halfSpan), PxQuat(PxIdentity)));
			j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
		}
		{
			const PxVec3 hingeW(tx + sideX[1], deckBottomY, bz - halfSpan);
			const PxVec3 localParent = topL[1]->getGlobalPose().transformInv(hingeW);
			const PxVec3 localDeck(sideX[1], -deckHalfY, -halfSpan);
			PxD6Joint* lj = PxD6JointCreate(phys, topL[1], PxTransform(localParent), topPlate, PxTransform(localDeck));
			lj->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
			lj->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
			lj->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
			lj->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, false);
			gState.joints.push_back(lj);
			gState.s1RcLoops.push_back({ topL[1], localParent, topPlate, localDeck, true });
		}
		for (int s = 0; s < 2; ++s)
		{
			const PxVec3 railW(tx + sideX[s], deckBottomY, bz + halfSpan);
			const PxTransform pPose = topR[s]->getGlobalPose();
			const PxVec3 localRunner = pPose.transformInv(railW);
			const PxVec3 localDeck(sideX[s], -deckHalfY, halfSpan);
			PxD6Joint* rj = PxD6JointCreate(phys, topPlate, PxTransform(localDeck, PxQuat(PxIdentity)),
				topR[s], PxTransform(localRunner, pPose.q.getConjugate()));
			rj->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
			rj->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
			rj->setMotion(PxD6Axis::eZ, PxD6Motion::eFREE);
			rj->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
			rj->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
			rj->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
			rj->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, false);
			gState.joints.push_back(rj);
			gState.s1RcLoops.push_back({ topPlate, localDeck, topR[s], localRunner, false });
		}

		const PxU32 nl = art->getNbLinks();
		std::vector<PxArticulationLink*> links(nl, NULL);
		art->getLinks(links.data(), nl);
		for (PxU32 i = 0u; i < nl; ++i)
		{
			links[i]->setLinearDamping(0.15f);
			links[i]->setAngularDamping(0.15f);
			tagNoSelfCollide(links[i], 101u);
		}
		scene.addArticulation(*art);
		gState.rcArtics.push_back(art);
		gState.s1RcDrive = driveJ;
		gState.s1RcTop = topPlate;
		gState.s1RcTopMinY = deckCenterY;
		gState.s1RcTopMaxY = deckCenterY;

		spawnScissorCargo(tx, deckCenterY + deckHalfY, bz);
	}

	// ---- MC Scissor Twin (right) ----
	if (buildMcEnabled())
	{
		const PxReal tx = bx + kTwinOffsetX;
		PxMaximalArticulation* mc = createConfiguredMc(true, kArticPosIters, kArticVelIters);

		PxMaximalArticulationLink* base = mc->createLink(NULL, PxTransform(PxVec3(tx, 0.255f, bz)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.66f, 0.25f, 1.20f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(base->getRigidDynamic(), 10.0f);

		PxMaximalArticulationLink* leftRoot = mc->createLink(base, PxTransform(PxVec3(tx, 0.555f, bz - halfSpan)));
		PxRigidActorExt::createExclusiveShape(leftRoot->getRigidDynamic(), PxBoxGeometry(0.55f, 0.055f, 0.055f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(leftRoot->getRigidDynamic(), 1.5f);
		{
			PxMaximalArticulationJoint* j = leftRoot->getInboundJoint();
			j->setJointType(PxMaximalArticulationJointType::eFIX);
			j->setParentPose(PxTransform(PxVec3(0.0f, 0.30f, -halfSpan)));
			j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
		}

		PxMaximalArticulationLink* rightRoot = mc->createLink(base, PxTransform(PxVec3(tx, 0.555f, bz + halfSpan)));
		PxRigidActorExt::createExclusiveShape(rightRoot->getRigidDynamic(), PxBoxGeometry(0.55f, 0.055f, 0.055f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(rightRoot->getRigidDynamic(), 1.5f);
		PxMaximalArticulationJoint* driveJ = rightRoot->getInboundJoint();
		driveJ->setJointType(PxMaximalArticulationJointType::ePRISMATIC);
		driveJ->setParentPose(PxTransform(PxVec3(0.0f, 0.30f, halfSpan)));
		driveJ->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
		driveJ->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eLIMITED);
		driveJ->setLimitParams(PxMaximalArticulationAxis::eZ, PxMaximalArticulationLimit(-1.05f, 0.10f));
		driveJ->setDriveParams(PxMaximalArticulationAxis::eZ,
			PxMaximalArticulationDrive(80000.0f, 1200.0f, 250000.0f, PxMaximalArticulationDriveType::eFORCE));

		PxMaximalArticulationLink* topL[2] = { NULL, NULL };
		PxMaximalArticulationLink* topR[2] = { NULL, NULL };
		for (int s = 0; s < 2; ++s)
		{
			const PxReal sx = sideX[s];
			PxMaximalArticulationLink* prevL = leftRoot;
			PxMaximalArticulationLink* prevR = rightRoot;
			for (int st = 0; st < 2; ++st)
			{
				const PxReal cy = 0.555f + (PxReal(st) + 0.5f) * stageH;
				const PxVec3 leftAnchorW(tx + sx, 0.555f + PxReal(st) * stageH, bz - halfSpan);
				const PxVec3 rightAnchorW(tx + sx, 0.555f + PxReal(st) * stageH, bz + halfSpan);

				PxMaximalArticulationLink* lLink = mc->createLink(prevL, PxTransform(PxVec3(tx + sx, cy, bz), leftRot));
				PxRigidActorExt::createExclusiveShape(lLink->getRigidDynamic(), PxBoxGeometry(0.045f, 0.045f, halfRunner), mat);
				PxRigidBodyExt::setMassAndUpdateInertia(lLink->getRigidDynamic(), 1.2f);
				{
					PxMaximalArticulationJoint* j = lLink->getInboundJoint();
					j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
					const PxTransform pPose = prevL->getGlobalPose();
					j->setParentPose(PxTransform(pPose.transformInv(leftAnchorW), pPose.q.getConjugate()));
					j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -halfRunner), leftRot.getConjugate()));
					j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
				}

				PxMaximalArticulationLink* rLink = mc->createLink(prevR, PxTransform(PxVec3(tx + sx, cy, bz), rightRot));
				PxRigidActorExt::createExclusiveShape(rLink->getRigidDynamic(), PxBoxGeometry(0.045f, 0.045f, halfRunner), mat);
				PxRigidBodyExt::setMassAndUpdateInertia(rLink->getRigidDynamic(), 1.2f);
				{
					PxMaximalArticulationJoint* j = rLink->getInboundJoint();
					j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
					const PxTransform pPose = prevR->getGlobalPose();
					j->setParentPose(PxTransform(pPose.transformInv(rightAnchorW), pPose.q.getConjugate()));
					j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, halfRunner), rightRot.getConjugate()));
					j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
				}

				PxMaximalArticulationJoint* pivot = mc->createLoopJoint(*lLink, PxTransform(PxIdentity), *rLink, PxTransform(PxIdentity));
				pivot->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
				pivot->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
				pivot->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
				pivot->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
				gState.s1McLoops.push_back({ &lLink->getRigidDynamic(), PxVec3(0.0f), &rLink->getRigidDynamic(), PxVec3(0.0f), true });

				prevL = rLink;
				prevR = lLink;
			}
			topL[s] = prevL;
			topR[s] = prevR;
		}

		PxMaximalArticulationLink* topPlate = mc->createLink(topL[0], PxTransform(PxVec3(tx, deckCenterY, bz)));
		PxRigidActorExt::createExclusiveShape(topPlate->getRigidDynamic(), PxBoxGeometry(0.75f, deckHalfY, 1.15f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(topPlate->getRigidDynamic(), 3.0f);
		{
			PxMaximalArticulationJoint* j = topPlate->getInboundJoint();
			j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
			const PxVec3 hingeW(tx + sideX[0], deckBottomY, bz - halfSpan);
			const PxTransform pPose = topL[0]->getGlobalPose();
			j->setParentPose(PxTransform(pPose.transformInv(hingeW), pPose.q.getConjugate()));
			j->setChildPose(PxTransform(PxVec3(sideX[0], -deckHalfY, -halfSpan), PxQuat(PxIdentity)));
			j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		}
		{
			const PxVec3 hingeW(tx + sideX[1], deckBottomY, bz - halfSpan);
			const PxVec3 localParent = topL[1]->getGlobalPose().transformInv(hingeW);
			const PxVec3 localDeck(sideX[1], -deckHalfY, -halfSpan);
			PxMaximalArticulationJoint* lj = mc->createLoopJoint(*topL[1], PxTransform(localParent), *topPlate, PxTransform(localDeck));
			lj->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
			lj->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
			lj->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
			lj->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
			gState.s1McLoops.push_back({ &topL[1]->getRigidDynamic(), localParent, &topPlate->getRigidDynamic(), localDeck, true });
		}
		for (int s = 0; s < 2; ++s)
		{
			const PxVec3 railW(tx + sideX[s], deckBottomY, bz + halfSpan);
			const PxTransform pPose = topR[s]->getGlobalPose();
			const PxVec3 localRunner = pPose.transformInv(railW);
			const PxVec3 localDeck(sideX[s], -deckHalfY, halfSpan);
			PxMaximalArticulationJoint* rj = mc->createLoopJoint(*topPlate, PxTransform(localDeck, PxQuat(PxIdentity)),
				*topR[s], PxTransform(localRunner, pPose.q.getConjugate()));
			rj->setJointType(PxMaximalArticulationJointType::eD6);
			rj->setMotion(PxMaximalArticulationAxis::eX, PxMaximalArticulationMotion::eLOCKED);
			rj->setMotion(PxMaximalArticulationAxis::eY, PxMaximalArticulationMotion::eLOCKED);
			rj->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eFREE);
			rj->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
			rj->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
			rj->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
			gState.s1McLoops.push_back({ &topPlate->getRigidDynamic(), localDeck, &topR[s]->getRigidDynamic(), localRunner, false });
		}

		const PxU32 nl = mc->getNbLinks();
		std::vector<PxMaximalArticulationLink*> links(nl, NULL);
		mc->getLinks(links.data(), nl);
		for (PxU32 i = 0u; i < nl; ++i)
		{
			links[i]->getRigidDynamic().setLinearDamping(0.15f);
			links[i]->getRigidDynamic().setAngularDamping(0.15f);
		}
		mc->addToScene(scene);
		gState.mcArtics.push_back(mc);
		registerMcLinks(mc);
		gState.s1McDrive = driveJ;
		gState.s1McTop = topPlate;
		gState.s1McTopMinY = deckCenterY;
		gState.s1McTopMaxY = deckCenterY;

		spawnScissorCargo(tx, deckCenterY + deckHalfY, bz);
	}
}

// ============================================================================
// Station 2 (x = 0.0, z = +4.0): eREVOLUTE (limited shoulder) +
// eREVOLUTE_UNWRAPPED (multi-turn +/-576 deg rotor) serial chain.
// ============================================================================
static void buildStation2Revolute(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gState.physics;
	PxScene& scene = *gState.scene;
	PxMaterial& mat = *gState.mat;

	// ---- RC Twin (left) ----
	if (buildRcEnabled())
	{
		const PxReal tx = bx - kTwinOffsetX;
		PxRigidStatic* ped = PxCreateStatic(phys, PxTransform(PxVec3(tx, 0.72f, bz)),
			PxBoxGeometry(0.22f, 0.72f, 0.22f), mat);
		scene.addActor(*ped);
		gState.staticActors.push_back(ped);

		PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
		art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		art->setSolverIterationCounts(kArticPosIters, kArticVelIters);

		PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(tx, 1.66f, bz)));
		PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.20f, 0.20f, 0.20f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*base, 5.0f);

		// Link 1: Limited Revolute shoulder arm around Z (eSWING2)
		PxArticulationLink* arm = art->createLink(base, PxTransform(PxVec3(tx, 2.28f, bz)));
		PxRigidActorExt::createExclusiveShape(*arm, PxBoxGeometry(0.085f, 0.42f, 0.085f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*arm, 2.5f);
		PxArticulationJointReducedCoordinate* jRev = arm->getInboundJoint();
		jRev->setJointType(PxArticulationJointType::eREVOLUTE);
		jRev->setParentPose(PxTransform(PxVec3(0.0f, 0.20f, 0.0f)));
		jRev->setChildPose(PxTransform(PxVec3(0.0f, -0.42f, 0.0f)));
		jRev->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		jRev->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		jRev->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		jRev->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-1.05f, 1.05f));
		jRev->setDriveParams(PxArticulationAxis::eSWING2,
			PxArticulationDrive(700.0f, 55.0f, 3500.0f, PxArticulationDriveType::eFORCE));

		// Link 2: Multi-turn Unwrapped Revolute rotor around Z (eSWING2), offset forward in +Z
		PxArticulationLink* rotor = art->createLink(arm, PxTransform(PxVec3(tx + 0.16f, 2.70f, bz + 0.22f)));
		PxRigidActorExt::createExclusiveShape(*rotor, PxBoxGeometry(0.42f, 0.065f, 0.055f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*rotor, 1.4f);
		PxArticulationJointReducedCoordinate* jUnwrap = rotor->getInboundJoint();
		jUnwrap->setJointType(PxArticulationJointType::eREVOLUTE_UNWRAPPED);
		jUnwrap->setParentPose(PxTransform(PxVec3(0.0f, 0.42f, 0.22f)));
		jUnwrap->setChildPose(PxTransform(PxVec3(-0.16f, 0.0f, 0.0f)));
		jUnwrap->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLOCKED);
		jUnwrap->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		jUnwrap->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
		jUnwrap->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-4.0f * PxPi, 4.0f * PxPi));
		jUnwrap->setDriveParams(PxArticulationAxis::eSWING2,
			PxArticulationDrive(260.0f, 24.0f, 1500.0f, PxArticulationDriveType::eFORCE));

		tagNoSelfCollide(base, 201u);
		tagNoSelfCollide(arm, 201u);
		tagNoSelfCollide(rotor, 201u);
		scene.addArticulation(*art);
		gState.rcArtics.push_back(art);
		gState.s2RcRev = jRev;
		gState.s2RcUnwrap = jUnwrap;
	}

	// ---- MC Twin (right) ----
	if (buildMcEnabled())
	{
		const PxReal tx = bx + kTwinOffsetX;
		PxRigidStatic* ped = PxCreateStatic(phys, PxTransform(PxVec3(tx, 0.72f, bz)),
			PxBoxGeometry(0.22f, 0.72f, 0.22f), mat);
		scene.addActor(*ped);
		gState.staticActors.push_back(ped);

		PxMaximalArticulation* mc = createConfiguredMc(true, kArticPosIters, kArticVelIters);

		PxMaximalArticulationLink* base = mc->createLink(NULL, PxTransform(PxVec3(tx, 1.66f, bz)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.20f, 0.20f, 0.20f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(base->getRigidDynamic(), 5.0f);

		PxMaximalArticulationLink* arm = mc->createLink(base, PxTransform(PxVec3(tx, 2.28f, bz)));
		PxRigidActorExt::createExclusiveShape(arm->getRigidDynamic(), PxBoxGeometry(0.085f, 0.42f, 0.085f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(arm->getRigidDynamic(), 2.5f);
		PxMaximalArticulationJoint* jRev = arm->getInboundJoint();
		jRev->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		jRev->setParentPose(PxTransform(PxVec3(0.0f, 0.20f, 0.0f)));
		jRev->setChildPose(PxTransform(PxVec3(0.0f, -0.42f, 0.0f)));
		jRev->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLOCKED);
		jRev->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLOCKED);
		jRev->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLIMITED);
		jRev->setLimitParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationLimit(-1.05f, 1.05f));
		jRev->setDriveParams(PxMaximalArticulationAxis::eSWING2,
			PxMaximalArticulationDrive(700.0f, 55.0f, 3500.0f, PxMaximalArticulationDriveType::eFORCE));

		PxMaximalArticulationLink* rotor = mc->createLink(arm, PxTransform(PxVec3(tx + 0.16f, 2.70f, bz + 0.22f)));
		PxRigidActorExt::createExclusiveShape(rotor->getRigidDynamic(), PxBoxGeometry(0.42f, 0.065f, 0.055f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(rotor->getRigidDynamic(), 1.4f);
		PxMaximalArticulationJoint* jUnwrap = rotor->getInboundJoint();
		jUnwrap->setJointType(PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED);
		jUnwrap->setParentPose(PxTransform(PxVec3(0.0f, 0.42f, 0.22f)));
		jUnwrap->setChildPose(PxTransform(PxVec3(-0.16f, 0.0f, 0.0f)));
		jUnwrap->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLOCKED);
		jUnwrap->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLOCKED);
		jUnwrap->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLIMITED);
		jUnwrap->setLimitParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationLimit(-4.0f * PxPi, 4.0f * PxPi));
		jUnwrap->setDriveParams(PxMaximalArticulationAxis::eSWING2,
			PxMaximalArticulationDrive(260.0f, 24.0f, 1500.0f, PxMaximalArticulationDriveType::eFORCE));

		mc->addToScene(scene);
		gState.mcArtics.push_back(mc);
		registerMcLinks(mc);
		gState.s2McRev = jRev;
		gState.s2McUnwrap = jUnwrap;
	}
}

// ============================================================================
// Station 3 (x = +10.5, z = +4.0): Chained 2-Axis Prismatic XY Gantry
// (ePRISMATIC Y vertical hydraulic lift + ePRISMATIC X cross-carriage)
// carrying a 12 kg crimson rigid payload crate.
// ============================================================================
static void buildStation3Prismatic(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gState.physics;
	PxScene& scene = *gState.scene;
	PxMaterial& mat = *gState.mat;

	// ---- RC Twin (left) ----
	if (buildRcEnabled())
	{
		const PxReal tx = bx - kTwinOffsetX;
		PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
		art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		art->setSolverIterationCounts(kArticPosIters, kArticVelIters);

		PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(tx, 0.255f, bz)));
		PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.68f, 0.25f, 0.48f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*base, 12.0f);

		// Link 1: Vertical Y prismatic hydraulic column + top cross-rail
		PxArticulationLink* lift = art->createLink(base, PxTransform(PxVec3(tx, 0.905f, bz)));
		PxRigidActorExt::createExclusiveShape(*lift, PxBoxGeometry(0.14f, 0.34f, 0.14f), mat);
		PxShape* railShape = PxRigidActorExt::createExclusiveShape(*lift, PxBoxGeometry(0.68f, 0.07f, 0.16f), mat);
		railShape->setLocalPose(PxTransform(PxVec3(0.0f, 0.36f, 0.0f)));
		PxRigidBodyExt::setMassAndUpdateInertia(*lift, 4.0f);

		PxArticulationJointReducedCoordinate* jY = lift->getInboundJoint();
		jY->setJointType(PxArticulationJointType::ePRISMATIC);
		jY->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, 0.0f)));
		jY->setChildPose(PxTransform(PxVec3(0.0f, -0.40f, 0.0f)));
		jY->setMotion(PxArticulationAxis::eX, PxArticulationMotion::eLOCKED);
		jY->setMotion(PxArticulationAxis::eY, PxArticulationMotion::eLIMITED);
		jY->setMotion(PxArticulationAxis::eZ, PxArticulationMotion::eLOCKED);
		jY->setLimitParams(PxArticulationAxis::eY, PxArticulationLimit(-0.08f, 1.45f));
		jY->setDriveParams(PxArticulationAxis::eY,
			PxArticulationDrive(18000.0f, 1100.0f, 80000.0f, PxArticulationDriveType::eFORCE));

		// Link 2: Horizontal X prismatic carriage tray
		PxArticulationLink* tray = art->createLink(lift, PxTransform(PxVec3(tx, 1.435f, bz)));
		PxRigidActorExt::createExclusiveShape(*tray, PxBoxGeometry(0.36f, 0.08f, 0.36f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*tray, 2.5f);

		PxArticulationJointReducedCoordinate* jX = tray->getInboundJoint();
		jX->setJointType(PxArticulationJointType::ePRISMATIC);
		jX->setParentPose(PxTransform(PxVec3(0.0f, 0.53f, 0.0f)));
		jX->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
		jX->setMotion(PxArticulationAxis::eX, PxArticulationMotion::eLIMITED);
		jX->setMotion(PxArticulationAxis::eY, PxArticulationMotion::eLOCKED);
		jX->setMotion(PxArticulationAxis::eZ, PxArticulationMotion::eLOCKED);
		jX->setLimitParams(PxArticulationAxis::eX, PxArticulationLimit(-0.55f, 0.55f));
		jX->setDriveParams(PxArticulationAxis::eX,
			PxArticulationDrive(9000.0f, 550.0f, 35000.0f, PxArticulationDriveType::eFORCE));

		tagNoSelfCollide(base, 301u);
		tagNoSelfCollide(lift, 301u);
		tagNoSelfCollide(tray, 301u);
		scene.addArticulation(*art);
		gState.rcArtics.push_back(art);
		gState.s3RcPrisY = jY;
		gState.s3RcPrisX = jX;
		gState.s3RcTray = tray;

		PxRigidDynamic* crate = PxCreateDynamic(phys, PxTransform(PxVec3(tx, 1.76f, bz)),
			PxBoxGeometry(0.24f, 0.24f, 0.24f), mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*crate, 12.0f);
		crate->setSolverIterationCounts(kArticPosIters, kArticVelIters);
		scene.addActor(*crate);
		gState.rigidActors.push_back(crate);
		gState.s3RcPayload = crate;
	}

	// ---- MC Twin (right) ----
	if (buildMcEnabled())
	{
		const PxReal tx = bx + kTwinOffsetX;
		PxMaximalArticulation* mc = createConfiguredMc(true, kArticPosIters, kArticVelIters);

		PxMaximalArticulationLink* base = mc->createLink(NULL, PxTransform(PxVec3(tx, 0.255f, bz)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.68f, 0.25f, 0.48f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(base->getRigidDynamic(), 12.0f);

		PxMaximalArticulationLink* lift = mc->createLink(base, PxTransform(PxVec3(tx, 0.905f, bz)));
		PxRigidActorExt::createExclusiveShape(lift->getRigidDynamic(), PxBoxGeometry(0.14f, 0.34f, 0.14f), mat);
		PxShape* railShape = PxRigidActorExt::createExclusiveShape(lift->getRigidDynamic(), PxBoxGeometry(0.68f, 0.07f, 0.16f), mat);
		railShape->setLocalPose(PxTransform(PxVec3(0.0f, 0.36f, 0.0f)));
		PxRigidBodyExt::setMassAndUpdateInertia(lift->getRigidDynamic(), 4.0f);

		PxMaximalArticulationJoint* jY = lift->getInboundJoint();
		jY->setJointType(PxMaximalArticulationJointType::ePRISMATIC);
		jY->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, 0.0f)));
		jY->setChildPose(PxTransform(PxVec3(0.0f, -0.40f, 0.0f)));
		jY->setMotion(PxMaximalArticulationAxis::eX, PxMaximalArticulationMotion::eLOCKED);
		jY->setMotion(PxMaximalArticulationAxis::eY, PxMaximalArticulationMotion::eLIMITED);
		jY->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eLOCKED);
		jY->setLimitParams(PxMaximalArticulationAxis::eY, PxMaximalArticulationLimit(-0.08f, 1.45f));
		jY->setDriveParams(PxMaximalArticulationAxis::eY,
			PxMaximalArticulationDrive(18000.0f, 1100.0f, 80000.0f, PxMaximalArticulationDriveType::eFORCE));

		PxMaximalArticulationLink* tray = mc->createLink(lift, PxTransform(PxVec3(tx, 1.435f, bz)));
		PxRigidActorExt::createExclusiveShape(tray->getRigidDynamic(), PxBoxGeometry(0.36f, 0.08f, 0.36f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(tray->getRigidDynamic(), 2.5f);

		PxMaximalArticulationJoint* jX = tray->getInboundJoint();
		jX->setJointType(PxMaximalArticulationJointType::ePRISMATIC);
		jX->setParentPose(PxTransform(PxVec3(0.0f, 0.53f, 0.0f)));
		jX->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
		jX->setMotion(PxMaximalArticulationAxis::eX, PxMaximalArticulationMotion::eLIMITED);
		jX->setMotion(PxMaximalArticulationAxis::eY, PxMaximalArticulationMotion::eLOCKED);
		jX->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eLOCKED);
		jX->setLimitParams(PxMaximalArticulationAxis::eX, PxMaximalArticulationLimit(-0.55f, 0.55f));
		jX->setDriveParams(PxMaximalArticulationAxis::eX,
			PxMaximalArticulationDrive(9000.0f, 550.0f, 35000.0f, PxMaximalArticulationDriveType::eFORCE));

		mc->addToScene(scene);
		gState.mcArtics.push_back(mc);
		registerMcLinks(mc);
		gState.s3McPrisY = jY;
		gState.s3McPrisX = jX;
		gState.s3McTray = tray;

		PxRigidDynamic* crate = PxCreateDynamic(phys, PxTransform(PxVec3(tx, 1.76f, bz)),
			PxBoxGeometry(0.24f, 0.24f, 0.24f), mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*crate, 12.0f);
		crate->setSolverIterationCounts(kArticPosIters, kArticVelIters);
		scene.addActor(*crate);
		gState.rigidActors.push_back(crate);
		gState.s3McPayload = crate;
	}
}

// ============================================================================
// Station 4 (x = -10.5, z = -5.5): Spherical 3-Link Ball-and-Socket Chain
// (eSPHERICAL with twist & swing limits + figure-8 conical drive).
// Joint frames rotate local +X onto -Y so eTWIST is axial rod twist and
// eSWING1/eSWING2 are symmetric horizontal cone swings!
// ============================================================================
static void buildStation4Spherical(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gState.physics;
	PxScene& scene = *gState.scene;
	PxMaterial& mat = *gState.mat;

	const PxQuat qHang(-PxHalfPi, PxVec3(0.0f, 0.0f, 1.0f));
	const PxReal rootY = 3.50f;
	const PxReal linkLen = 0.66f;
	const PxReal halfL = 0.33f;

	auto addCraneFrame = [&](PxReal tx)
	{
		PxRigidStatic* mast = PxCreateStatic(phys, PxTransform(PxVec3(tx, 1.92f, bz - 0.85f)),
			PxBoxGeometry(0.12f, 1.92f, 0.12f), mat);
		PxRigidStatic* boom = PxCreateStatic(phys, PxTransform(PxVec3(tx, 3.74f, bz - 0.42f)),
			PxBoxGeometry(0.12f, 0.10f, 0.56f), mat);
		scene.addActor(*mast);
		scene.addActor(*boom);
		gState.staticActors.push_back(mast);
		gState.staticActors.push_back(boom);
	};

	// ---- RC Twin (left) ----
	if (buildRcEnabled())
	{
		const PxReal tx = bx - kTwinOffsetX;
		addCraneFrame(tx);

		PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
		art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		art->setSolverIterationCounts(kArticPosIters, kArticVelIters);

		PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(tx, rootY, bz)));
		PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.14f, 0.12f, 0.14f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*base, 5.0f);
		tagNoSelfCollide(base, 401u);

		PxArticulationLink* prev = base;
		PxArticulationJointReducedCoordinate* firstJ = NULL;
		for (int i = 0; i < 3; ++i)
		{
			const PxReal cy = rootY - 0.12f - halfL - PxReal(i) * linkLen;
			PxArticulationLink* link = art->createLink(prev, PxTransform(PxVec3(tx, cy, bz)));
			if (i < 2)
			{
				PxRigidActorExt::createExclusiveShape(*link, PxBoxGeometry(0.075f, 0.27f, 0.075f), mat);
				PxRigidBodyExt::setMassAndUpdateInertia(*link, 1.2f);
			}
			else
			{
				PxRigidActorExt::createExclusiveShape(*link, PxSphereGeometry(0.22f), mat);
				PxShape* stem = PxRigidActorExt::createExclusiveShape(*link, PxBoxGeometry(0.055f, 0.15f, 0.055f), mat);
				stem->setLocalPose(PxTransform(PxVec3(0.0f, 0.17f, 0.0f)));
				PxRigidBodyExt::setMassAndUpdateInertia(*link, 2.5f);
				gState.s4RcBob = link;
				gState.s4RcBobInit = PxVec3(tx, cy, bz);
			}

			PxArticulationJointReducedCoordinate* j = link->getInboundJoint();
			j->setJointType(PxArticulationJointType::eSPHERICAL);
			const PxReal pOffY = (i == 0) ? -0.12f : -halfL;
			j->setParentPose(PxTransform(PxVec3(0.0f, pOffY, 0.0f), qHang));
			j->setChildPose(PxTransform(PxVec3(0.0f, halfL, 0.0f), qHang));
			j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
			j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLIMITED);
			j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLIMITED);
			const PxReal swLim = (i == 0) ? 0.90f : 0.85f;
			j->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-0.55f, 0.55f));
			j->setLimitParams(PxArticulationAxis::eSWING1, PxArticulationLimit(-swLim, swLim));
			j->setLimitParams(PxArticulationAxis::eSWING2, PxArticulationLimit(-swLim, swLim));
			if (i == 0)
			{
				j->setDriveParams(PxArticulationAxis::eTWIST, PxArticulationDrive(45.0f, 6.0f, 250.0f, PxArticulationDriveType::eFORCE));
				j->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(220.0f, 22.0f, 900.0f, PxArticulationDriveType::eFORCE));
				j->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(220.0f, 22.0f, 900.0f, PxArticulationDriveType::eFORCE));
				firstJ = j;
			}
			else
			{
				j->setDriveParams(PxArticulationAxis::eTWIST, PxArticulationDrive(8.0f, 2.5f, 120.0f, PxArticulationDriveType::eFORCE));
				j->setDriveParams(PxArticulationAxis::eSWING1, PxArticulationDrive(12.0f, 3.0f, 150.0f, PxArticulationDriveType::eFORCE));
				j->setDriveParams(PxArticulationAxis::eSWING2, PxArticulationDrive(12.0f, 3.0f, 150.0f, PxArticulationDriveType::eFORCE));
			}

			tagNoSelfCollide(link, 401u);
			prev = link;
		}
		scene.addArticulation(*art);
		gState.rcArtics.push_back(art);
		gState.s4RcArt = art;
		gState.s4RcJ1 = firstJ;
	}

	// ---- MC Twin (right) ----
	if (buildMcEnabled())
	{
		const PxReal tx = bx + kTwinOffsetX;
		addCraneFrame(tx);

		PxMaximalArticulation* mc = createConfiguredMc(true, kArticPosIters, kArticVelIters);

		PxMaximalArticulationLink* base = mc->createLink(NULL, PxTransform(PxVec3(tx, rootY, bz)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.14f, 0.12f, 0.14f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(base->getRigidDynamic(), 5.0f);

		PxMaximalArticulationLink* prev = base;
		PxMaximalArticulationJoint* firstJ = NULL;
		for (int i = 0; i < 3; ++i)
		{
			const PxReal cy = rootY - 0.12f - halfL - PxReal(i) * linkLen;
			PxMaximalArticulationLink* link = mc->createLink(prev, PxTransform(PxVec3(tx, cy, bz)));
			if (i < 2)
			{
				PxRigidActorExt::createExclusiveShape(link->getRigidDynamic(), PxBoxGeometry(0.075f, 0.27f, 0.075f), mat);
				PxRigidBodyExt::setMassAndUpdateInertia(link->getRigidDynamic(), 1.2f);
			}
			else
			{
				PxRigidActorExt::createExclusiveShape(link->getRigidDynamic(), PxSphereGeometry(0.22f), mat);
				PxShape* stem = PxRigidActorExt::createExclusiveShape(link->getRigidDynamic(), PxBoxGeometry(0.055f, 0.15f, 0.055f), mat);
				stem->setLocalPose(PxTransform(PxVec3(0.0f, 0.17f, 0.0f)));
				PxRigidBodyExt::setMassAndUpdateInertia(link->getRigidDynamic(), 2.5f);
				gState.s4McBob = link;
				gState.s4McBobInit = PxVec3(tx, cy, bz);
			}

			PxMaximalArticulationJoint* j = link->getInboundJoint();
			j->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
			const PxReal pOffY = (i == 0) ? -0.12f : -halfL;
			j->setParentPose(PxTransform(PxVec3(0.0f, pOffY, 0.0f), qHang));
			j->setChildPose(PxTransform(PxVec3(0.0f, halfL, 0.0f), qHang));
			j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLIMITED);
			j->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLIMITED);
			j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLIMITED);
			const PxReal swLim = (i == 0) ? 0.90f : 0.85f;
			j->setLimitParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationLimit(-0.55f, 0.55f));
			j->setLimitParams(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationLimit(-swLim, swLim));
			j->setLimitParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationLimit(-swLim, swLim));
			if (i == 0)
			{
				j->setDriveParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationDrive(45.0f, 6.0f, 250.0f, PxMaximalArticulationDriveType::eFORCE));
				j->setDriveParams(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationDrive(220.0f, 22.0f, 900.0f, PxMaximalArticulationDriveType::eFORCE));
				j->setDriveParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationDrive(220.0f, 22.0f, 900.0f, PxMaximalArticulationDriveType::eFORCE));
				firstJ = j;
			}
			else
			{
				j->setDriveParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationDrive(8.0f, 2.5f, 120.0f, PxMaximalArticulationDriveType::eFORCE));
				j->setDriveParams(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationDrive(12.0f, 3.0f, 150.0f, PxMaximalArticulationDriveType::eFORCE));
				j->setDriveParams(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationDrive(12.0f, 3.0f, 150.0f, PxMaximalArticulationDriveType::eFORCE));
			}

			gState.s4McChecks.push_back({ &prev->getRigidDynamic(), PxVec3(0.0f, pOffY, 0.0f),
				&link->getRigidDynamic(), PxVec3(0.0f, halfL, 0.0f), true });
			prev = link;
		}
		mc->addToScene(scene);
		gState.mcArtics.push_back(mc);
		registerMcLinks(mc);
		gState.s4McArt = mc;
		gState.s4McJ1 = firstJ;
	}
}

// ============================================================================
// Station 5 (x = 0.0, z = -5.5): eFIX 4-Segment Horizontal Cantilever holding
// a 20 kg Crimson Anvil Block (25:1 mass ratio + 2.2 m lever arm).
// Immediately contrasts RC (exact), MC-AVBD (rock solid), and MC-TGS/PGS!
// ============================================================================
static void buildStation5FixCantilever(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gState.physics;
	PxScene& scene = *gState.scene;
	PxMaterial& mat = *gState.mat;

	const PxReal beamY = 2.02f;
	const PxReal anchorZ = bz - 1.35f;
	const PxReal segLen = 0.56f;
	const PxReal halfSeg = 0.28f;
	const PxReal tipZ = anchorZ + 0.22f + 3.5f * segLen; // anchor + 2.18 m
	gState.s5RefCenter = PxVec3(bx, beamY, tipZ);
	gState.metrics.s5RefTipY = beamY;

	auto addAnchorAndAnvil = [&](PxReal tx) -> PxRigidDynamic*
	{
		PxRigidStatic* pillar = PxCreateStatic(phys, PxTransform(PxVec3(tx, 0.89f, anchorZ)),
			PxBoxGeometry(0.26f, 0.89f, 0.26f), mat);
		scene.addActor(*pillar);
		gState.staticActors.push_back(pillar);

		PxRigidDynamic* anvil = PxCreateDynamic(phys, PxTransform(PxVec3(tx, beamY + 0.10f + 0.245f, tipZ)),
			PxBoxGeometry(0.22f, 0.24f, 0.22f), mat, 1.0f);
		PxRigidBodyExt::setMassAndUpdateInertia(*anvil, 15.0f);
		anvil->setSolverIterationCounts(kArticPosIters, kArticVelIters);
		scene.addActor(*anvil);
		gState.rigidActors.push_back(anvil);
		return anvil;
	};

	// ---- RC Twin (left) ----
	if (buildRcEnabled())
	{
		const PxReal tx = bx - kTwinOffsetX;
		gState.s5RcAnvil = addAnchorAndAnvil(tx);

		PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
		art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		art->setSolverIterationCounts(kArticPosIters, kArticVelIters);

		PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(tx, beamY, anchorZ)));
		PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.22f, 0.20f, 0.22f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*base, 10.0f);
		tagNoSelfCollide(base, 501u);

		PxArticulationLink* prev = base;
		for (int i = 0; i < 4; ++i)
		{
			const PxReal cz = anchorZ + 0.22f + halfSeg + PxReal(i) * segLen;
			PxArticulationLink* seg = art->createLink(prev, PxTransform(PxVec3(tx, beamY, cz)));
			const PxVec3 ext = (i == 3) ? PxVec3(0.28f, 0.10f, 0.27f) : PxVec3(0.14f, 0.10f, 0.27f);
			PxRigidActorExt::createExclusiveShape(*seg, PxBoxGeometry(ext), mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*seg, 0.8f);

			PxArticulationJointReducedCoordinate* j = seg->getInboundJoint();
			j->setJointType(PxArticulationJointType::eFIX);
			const PxReal pOffZ = (i == 0) ? 0.22f : halfSeg;
			j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, pOffZ)));
			j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -halfSeg)));

			tagNoSelfCollide(seg, 501u);
			prev = seg;
		}
		scene.addArticulation(*art);
		gState.rcArtics.push_back(art);
		gState.s5RcTip = prev;
	}

	// ---- MC Twin (right) ----
	if (buildMcEnabled())
	{
		const PxReal tx = bx + kTwinOffsetX;
		gState.s5McAnvil = addAnchorAndAnvil(tx);

		PxMaximalArticulation* mc = createConfiguredMc(true, kArticPosIters, kArticVelIters);

		PxMaximalArticulationLink* base = mc->createLink(NULL, PxTransform(PxVec3(tx, beamY, anchorZ)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.22f, 0.20f, 0.22f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(base->getRigidDynamic(), 10.0f);

		PxMaximalArticulationLink* prev = base;
		for (int i = 0; i < 4; ++i)
		{
			const PxReal cz = anchorZ + 0.22f + halfSeg + PxReal(i) * segLen;
			PxMaximalArticulationLink* seg = mc->createLink(prev, PxTransform(PxVec3(tx, beamY, cz)));
			const PxVec3 ext = (i == 3) ? PxVec3(0.28f, 0.10f, 0.27f) : PxVec3(0.14f, 0.10f, 0.27f);
			PxRigidActorExt::createExclusiveShape(seg->getRigidDynamic(), PxBoxGeometry(ext), mat);
			PxRigidBodyExt::setMassAndUpdateInertia(seg->getRigidDynamic(), 0.8f);

			PxMaximalArticulationJoint* j = seg->getInboundJoint();
			j->setJointType(PxMaximalArticulationJointType::eFIX);
			const PxReal pOffZ = (i == 0) ? 0.22f : halfSeg;
			j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, pOffZ)));
			j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -halfSeg)));

			prev = seg;
		}
		mc->addToScene(scene);
		gState.mcArtics.push_back(mc);
		registerMcLinks(mc);
		gState.s5McTip = prev;
	}
}

// ============================================================================
// Station 6 (x = +10.5, z = -5.5): Closed-Loop Planar 4-Bar Crank-Rocker
// (Grashof s+l = 1.80 < p+q = 2.20, YZ plane, rotation around X = eTWIST)
// PLUS:
//   - On MC twin: native 6-DOF eD6 joint (simultaneous linear Y + angular
//     Twist & Swing1 driven swivel-piston, highlighted in teal/green!)
//   - On RC twin: Mimic Joint + Fixed Tendon follower arm mirroring rocker 1:1
// ============================================================================
static void buildStation6FourBarAndD6(PxReal bx, PxReal bz)
{
	PxPhysics& phys = *gState.physics;
	PxScene& scene = *gState.scene;
	PxMaterial& mat = *gState.mat;

	// Exact Grashof crank-rocker geometry in YZ plane (zero initial loop error!):
	// A = (0, y0, -0.70), D = (0, y0, +0.70), L1 = 0.40, L2 = 1.30, L3 = 0.90
	const PxReal y0 = 1.35f;
	const PxReal zA = bz - 0.70f;
	const PxReal zD = bz + 0.70f;
	const PxReal L1 = 0.40f;
	const PxReal L2 = 1.30f;
	const PxReal L3 = 0.90f;

	// Start crank straight up (+Y): B = (y0 + L1, zA)
	const PxReal yB = y0 + L1;
	const PxReal zB = zA;
	const PxReal dyBD = y0 - yB;
	const PxReal dzBD = zD - zB;
	const PxReal dBD = PxSqrt(dyBD * dyBD + dzBD * dzBD);
	const PxReal aC = (L2 * L2 - L3 * L3 + dBD * dBD) / (2.0f * dBD);
	const PxReal hC = PxSqrt(PxMax(0.0f, L2 * L2 - aC * aC));
	// Unit vector u = (dzBD, dyBD)/dBD in (z, y); upward normal n = (-uy, uz) = (-dyBD, dzBD)/dBD
	const PxReal uz = dzBD / dBD;
	const PxReal uy = dyBD / dBD;
	const PxReal zC = zB + aC * uz - hC * uy;
	const PxReal yC = yB + aC * uy + hC * uz;

	// Angle helper: angle in YZ plane around +X axis such that local +Z rotates to (0, sin(a), cos(a)) ->
	// Wait: PxQuat(theta, +X) maps (0, 0, 1) -> (0, -sin(theta), cos(theta))!
	// So to map local +Z onto unit vector (0, vy, vz), set theta = atan2(-vy, vz)!
	auto rotXAlignZ = [](PxReal dy, PxReal dz) -> PxQuat
	{
		const PxReal theta = PxAtan2(-dy, dz);
		return PxQuat(theta, PxVec3(1.0f, 0.0f, 0.0f));
	};

	const PxQuat qCrank = rotXAlignZ(yB - y0, zB - zA);
	const PxQuat qCoupler = rotXAlignZ(yC - yB, zC - zB);
	const PxQuat qRocker = rotXAlignZ(yC - y0, zC - zD);

	const PxReal yMid1 = 0.5f * (y0 + yB), zMid1 = 0.5f * (zA + zB);
	const PxReal yMid2 = 0.5f * (yB + yC), zMid2 = 0.5f * (zB + zC);
	const PxReal yMid3 = 0.5f * (y0 + yC), zMid3 = 0.5f * (zD + zC);

	// ---- RC Twin (left): 4-Bar Closed-Loop + Mimic & Fixed Tendon Follower ----
	if (buildRcEnabled())
	{
		const PxReal tx = bx - kTwinOffsetX;
		PxArticulationReducedCoordinate* art = phys.createArticulationReducedCoordinate();
		art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		art->setSolverIterationCounts(kArticPosIters, kArticVelIters);

		// Ground frame base with twin pivot towers
		PxArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(tx, 0.20f, bz)));
		PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.32f, 0.20f, 1.45f), mat);
		PxShape* tA = PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.10f, 0.55f, 0.10f), mat);
		tA->setLocalPose(PxTransform(PxVec3(0.0f, 0.65f, -0.70f)));
		PxShape* tD = PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.10f, 0.55f, 0.10f), mat);
		tD->setLocalPose(PxTransform(PxVec3(0.0f, 0.65f, 0.70f)));
		PxRigidBodyExt::setMassAndUpdateInertia(*base, 15.0f);

		// Crank AB: eREVOLUTE_UNWRAPPED around +X (eTWIST)
		PxArticulationLink* crank = art->createLink(base, PxTransform(PxVec3(tx, yMid1, zMid1), qCrank));
		PxRigidActorExt::createExclusiveShape(*crank, PxBoxGeometry(0.055f, 0.055f, 0.5f * L1), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*crank, 1.5f);
		PxArticulationJointReducedCoordinate* jCrank = crank->getInboundJoint();
		jCrank->setJointType(PxArticulationJointType::eREVOLUTE_UNWRAPPED);
		jCrank->setParentPose(PxTransform(PxVec3(0.0f, y0 - 0.20f, -0.70f), qCrank));
		jCrank->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -0.5f * L1), PxQuat(PxIdentity)));
		jCrank->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
		jCrank->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		jCrank->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
		jCrank->setDriveParams(PxArticulationAxis::eTWIST,
			PxArticulationDrive(450.0f, 36.0f, 3000.0f, PxArticulationDriveType::eFORCE));

		// Coupler BC: eREVOLUTE around +X (eTWIST)
		PxArticulationLink* coupler = art->createLink(crank, PxTransform(PxVec3(tx, yMid2, zMid2), qCoupler));
		PxRigidActorExt::createExclusiveShape(*coupler, PxBoxGeometry(0.050f, 0.050f, 0.5f * L2), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*coupler, 1.6f);
		{
			PxArticulationJointReducedCoordinate* j = coupler->getInboundJoint();
			j->setJointType(PxArticulationJointType::eREVOLUTE);
			j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.5f * L1), qCrank.getConjugate() * qCoupler));
			j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -0.5f * L2), PxQuat(PxIdentity)));
			j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
			j->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
			j->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);
		}

		// Rocker DC: eREVOLUTE around +X (eTWIST) attached to ground tower D
		PxArticulationLink* rocker = art->createLink(base, PxTransform(PxVec3(tx, yMid3, zMid3), qRocker));
		PxRigidActorExt::createExclusiveShape(*rocker, PxBoxGeometry(0.055f, 0.055f, 0.5f * L3), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*rocker, 1.6f);
		PxArticulationJointReducedCoordinate* jRocker = rocker->getInboundJoint();
		jRocker->setJointType(PxArticulationJointType::eREVOLUTE);
		jRocker->setParentPose(PxTransform(PxVec3(0.0f, y0 - 0.20f, 0.70f), qRocker));
		jRocker->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -0.5f * L3), PxQuat(PxIdentity)));
		jRocker->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
		jRocker->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		jRocker->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);

		// Closing loop joint at C: spherical PxD6Joint between coupler tip and rocker tip
		PxD6Joint* loopC = PxD6JointCreate(phys,
			coupler, PxTransform(PxVec3(0.0f, 0.0f, 0.5f * L2)),
			rocker, PxTransform(PxVec3(0.0f, 0.0f, 0.5f * L3)));
		loopC->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
		loopC->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
		loopC->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
		loopC->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED, false);
		gState.joints.push_back(loopC);
		gState.s6RcLoops.push_back({ coupler, PxVec3(0.0f, 0.0f, 0.5f * L2), rocker, PxVec3(0.0f, 0.0f, 0.5f * L3), true });

		// RC Bonus: Mimic + Fixed Tendon follower arm mounted on front of base (z = bz + 1.35)
		PxArticulationLink* follower = art->createLink(base, PxTransform(PxVec3(tx, y0 + 0.35f, bz + 1.35f)));
		PxRigidActorExt::createExclusiveShape(*follower, PxBoxGeometry(0.06f, 0.35f, 0.06f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*follower, 0.8f);
		PxArticulationJointReducedCoordinate* jMimic = follower->getInboundJoint();
		jMimic->setJointType(PxArticulationJointType::eREVOLUTE);
		jMimic->setParentPose(PxTransform(PxVec3(0.0f, y0 - 0.20f, 1.35f)));
		jMimic->setChildPose(PxTransform(PxVec3(0.0f, -0.35f, 0.0f)));
		jMimic->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		jMimic->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-1.5f, 1.5f));
		jMimic->setMotion(PxArticulationAxis::eSWING1, PxArticulationMotion::eLOCKED);
		jMimic->setMotion(PxArticulationAxis::eSWING2, PxArticulationMotion::eLOCKED);

		// Mimic joint mirrors rocker twist angle 1:1 (qRocker + (-1) * qMimic = 0)
		art->createMimicJoint(*jRocker, PxArticulationAxis::eTWIST, *jMimic, PxArticulationAxis::eTWIST, -1.0f, 0.0f);

		// Fixed tendon gently coupling crank & rocker
		PxArticulationFixedTendon* tendon = art->createFixedTendon();
		tendon->setStiffness(25.0f);
		tendon->setDamping(4.0f);
		PxArticulationTendonJoint* tjRoot = tendon->createTendonJoint(NULL, PxArticulationAxis::eTWIST, 0.0f, 1.0f, base);
		tendon->createTendonJoint(tjRoot, PxArticulationAxis::eTWIST, 1.0f, 1.0f, rocker);

		tagNoSelfCollide(base, 601u);
		tagNoSelfCollide(crank, 601u);
		tagNoSelfCollide(coupler, 601u);
		tagNoSelfCollide(rocker, 601u);
		tagNoSelfCollide(follower, 601u);

		scene.addArticulation(*art);
		gState.rcArtics.push_back(art);
		gState.s6RcCrankJ = jCrank;
		gState.s6RcRockerJ = jRocker;
		gState.s6RcMimicJ = jMimic;
	}

	// ---- MC Twin (right): 4-Bar Closed-Loop + Native Multi-DOF eD6 Swivel-Piston ----
	if (buildMcEnabled())
	{
		const PxReal tx = bx + kTwinOffsetX;
		PxMaximalArticulation* mc = createConfiguredMc(true, kArticPosIters, kArticVelIters);

		PxMaximalArticulationLink* base = mc->createLink(NULL, PxTransform(PxVec3(tx, 0.20f, bz)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.32f, 0.20f, 1.45f), mat);
		PxShape* tA = PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.10f, 0.55f, 0.10f), mat);
		tA->setLocalPose(PxTransform(PxVec3(0.0f, 0.65f, -0.70f)));
		PxShape* tD = PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.10f, 0.55f, 0.10f), mat);
		tD->setLocalPose(PxTransform(PxVec3(0.0f, 0.65f, 0.70f)));
		PxRigidBodyExt::setMassAndUpdateInertia(base->getRigidDynamic(), 15.0f);

		PxMaximalArticulationLink* crank = mc->createLink(base, PxTransform(PxVec3(tx, yMid1, zMid1), qCrank));
		PxRigidActorExt::createExclusiveShape(crank->getRigidDynamic(), PxBoxGeometry(0.055f, 0.055f, 0.5f * L1), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(crank->getRigidDynamic(), 1.5f);
		PxMaximalArticulationJoint* jCrank = crank->getInboundJoint();
		jCrank->setJointType(PxMaximalArticulationJointType::eREVOLUTE_UNWRAPPED);
		jCrank->setParentPose(PxTransform(PxVec3(0.0f, y0 - 0.20f, -0.70f), qCrank));
		jCrank->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -0.5f * L1), PxQuat(PxIdentity)));
		jCrank->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		jCrank->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLOCKED);
		jCrank->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLOCKED);
		jCrank->setDriveParams(PxMaximalArticulationAxis::eTWIST,
			PxMaximalArticulationDrive(450.0f, 36.0f, 3000.0f, PxMaximalArticulationDriveType::eFORCE));

		PxMaximalArticulationLink* coupler = mc->createLink(crank, PxTransform(PxVec3(tx, yMid2, zMid2), qCoupler));
		PxRigidActorExt::createExclusiveShape(coupler->getRigidDynamic(), PxBoxGeometry(0.050f, 0.050f, 0.5f * L2), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(coupler->getRigidDynamic(), 1.6f);
		{
			PxMaximalArticulationJoint* j = coupler->getInboundJoint();
			j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
			j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.5f * L1), qCrank.getConjugate() * qCoupler));
			j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -0.5f * L2), PxQuat(PxIdentity)));
			j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
			j->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLOCKED);
			j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLOCKED);
		}

		PxMaximalArticulationLink* rocker = mc->createLink(base, PxTransform(PxVec3(tx, yMid3, zMid3), qRocker));
		PxRigidActorExt::createExclusiveShape(rocker->getRigidDynamic(), PxBoxGeometry(0.055f, 0.055f, 0.5f * L3), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(rocker->getRigidDynamic(), 1.6f);
		{
			PxMaximalArticulationJoint* j = rocker->getInboundJoint();
			j->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
			j->setParentPose(PxTransform(PxVec3(0.0f, y0 - 0.20f, 0.70f), qRocker));
			j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -0.5f * L3), PxQuat(PxIdentity)));
			j->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
			j->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLOCKED);
			j->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLOCKED);
		}

		// Native MC closed-loop spherical joint at C
		PxMaximalArticulationJoint* loopC = mc->createLoopJoint(
			*coupler, PxTransform(PxVec3(0.0f, 0.0f, 0.5f * L2)),
			*rocker, PxTransform(PxVec3(0.0f, 0.0f, 0.5f * L3)));
		loopC->setJointType(PxMaximalArticulationJointType::eSPHERICAL);
		loopC->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		loopC->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eFREE);
		loopC->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eFREE);
		gState.s6McLoops.push_back({ &coupler->getRigidDynamic(), PxVec3(0.0f, 0.0f, 0.5f * L2),
			&rocker->getRigidDynamic(), PxVec3(0.0f, 0.0f, 0.5f * L3), true });

		// MC Bonus: Native 6-DOF eD6 joint combining linear Y lift + angular Twist & Swing1 swivel!
		PxMaximalArticulationLink* d6Link = mc->createLink(base, PxTransform(PxVec3(tx, y0, bz + 1.35f)));
		PxRigidActorExt::createExclusiveShape(d6Link->getRigidDynamic(), PxBoxGeometry(0.32f, 0.07f, 0.08f), mat);
		PxShape* crossBar = PxRigidActorExt::createExclusiveShape(d6Link->getRigidDynamic(), PxBoxGeometry(0.08f, 0.24f, 0.08f), mat);
		crossBar->setLocalPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f)));
		PxRigidBodyExt::setMassAndUpdateInertia(d6Link->getRigidDynamic(), 1.5f);

		PxMaximalArticulationJoint* jD6 = d6Link->getInboundJoint();
		jD6->setJointType(PxMaximalArticulationJointType::eD6);
		jD6->setParentPose(PxTransform(PxVec3(0.0f, y0 - 0.20f, 1.35f)));
		jD6->setChildPose(PxTransform(PxIdentity));
		jD6->setMotion(PxMaximalArticulationAxis::eX, PxMaximalArticulationMotion::eLOCKED);
		jD6->setMotion(PxMaximalArticulationAxis::eY, PxMaximalArticulationMotion::eLIMITED);
		jD6->setMotion(PxMaximalArticulationAxis::eZ, PxMaximalArticulationMotion::eLOCKED);
		jD6->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eLIMITED);
		jD6->setMotion(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationMotion::eLIMITED);
		jD6->setMotion(PxMaximalArticulationAxis::eSWING2, PxMaximalArticulationMotion::eLOCKED);
		jD6->setLimitParams(PxMaximalArticulationAxis::eY, PxMaximalArticulationLimit(-0.35f, 0.45f));
		jD6->setLimitParams(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationLimit(-0.85f, 0.85f));
		jD6->setLimitParams(PxMaximalArticulationAxis::eSWING1, PxMaximalArticulationLimit(-0.85f, 0.85f));
		jD6->setDriveParams(PxMaximalArticulationAxis::eY,
			PxMaximalArticulationDrive(2500.0f, 140.0f, 10000.0f, PxMaximalArticulationDriveType::eFORCE));
		jD6->setDriveParams(PxMaximalArticulationAxis::eTWIST,
			PxMaximalArticulationDrive(180.0f, 18.0f, 800.0f, PxMaximalArticulationDriveType::eFORCE));
		jD6->setDriveParams(PxMaximalArticulationAxis::eSWING1,
			PxMaximalArticulationDrive(180.0f, 18.0f, 800.0f, PxMaximalArticulationDriveType::eFORCE));

		mc->addToScene(scene);
		gState.mcArtics.push_back(mc);
		registerMcLinks(mc, d6Link);
		gState.s6McCrankJ = jCrank;
		gState.s6McD6J = jD6;
		gState.s6McD6MinY = 0.0f;
		gState.s6McD6MaxY = 0.0f;
	}
}

static void releaseSceneOnly()
{
	for (size_t i = 0; i < gState.joints.size(); ++i)
		if (gState.joints[i]) gState.joints[i]->release();
	gState.joints.clear();

	for (size_t i = 0; i < gState.mcArtics.size(); ++i)
		if (gState.mcArtics[i]) gState.mcArtics[i]->release();
	gState.mcArtics.clear();
	gState.mcLinkActors.clear();
	gState.mcD6Actors.clear();

	for (size_t i = 0; i < gState.rcArtics.size(); ++i)
		if (gState.rcArtics[i]) gState.rcArtics[i]->release();
	gState.rcArtics.clear();

	for (size_t i = 0; i < gState.rigidActors.size(); ++i)
		if (gState.rigidActors[i]) gState.rigidActors[i]->release();
	gState.rigidActors.clear();

	for (size_t i = 0; i < gState.staticActors.size(); ++i)
		if (gState.staticActors[i]) gState.staticActors[i]->release();
	gState.staticActors.clear();

	gState.s1RcDrive = NULL; gState.s1RcTop = NULL; gState.s1RcLoops.clear();
	gState.s1McDrive = NULL; gState.s1McTop = NULL; gState.s1McLoops.clear();
	gState.s2RcRev = NULL; gState.s2RcUnwrap = NULL;
	gState.s2McRev = NULL; gState.s2McUnwrap = NULL;
	gState.s3RcPrisY = NULL; gState.s3RcPrisX = NULL; gState.s3RcTray = NULL; gState.s3RcPayload = NULL;
	gState.s3McPrisY = NULL; gState.s3McPrisX = NULL; gState.s3McTray = NULL; gState.s3McPayload = NULL;
	gState.s4RcArt = NULL; gState.s4RcJ1 = NULL; gState.s4RcBob = NULL;
	gState.s4McArt = NULL; gState.s4McJ1 = NULL; gState.s4McBob = NULL; gState.s4McChecks.clear();
	gState.s5RcTip = NULL; gState.s5RcAnvil = NULL; gState.s5McTip = NULL; gState.s5McAnvil = NULL;
	gState.s6RcCrankJ = NULL; gState.s6RcRockerJ = NULL; gState.s6RcMimicJ = NULL; gState.s6RcLoops.clear();
	gState.s6McCrankJ = NULL; gState.s6McD6J = NULL; gState.s6McLoops.clear();

	if (gState.scene)
	{
		gState.scene->release();
		gState.scene = NULL;
	}
}

static bool buildScene()
{
	releaseSceneOnly();
	gState.errorCallback.fatalCount.store(0u);
	gState.metrics = GalleryMetrics();
	gState.stepMsAccum = 0.0;

	const bool wantGpu = presetUsesGpu(gState.solverPreset);
#if PX_SUPPORT_GPU_PHYSX
	if (wantGpu && (!gState.cudaManager || !gState.cudaManager->contextIsValid()))
	{
		std::printf("[ARTIC_GALLERY] GPU context unavailable; falling back to CPU equivalent.\n");
		gState.solverPreset = SolverPreset(int(gState.solverPreset) + int(eSOLVER_GPU_COUNT));
	}
#else
	if (wantGpu)
		gState.solverPreset = SolverPreset(int(gState.solverPreset) + int(eSOLVER_GPU_COUNT));
#endif

	PxSceneDesc desc(gState.physics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = gState.dispatcher;
	desc.filterShader = galleryFilterShader;
	desc.solverType = presetSolverType(gState.solverPreset);
	desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;

#if PX_SUPPORT_GPU_PHYSX
	if (presetUsesGpu(gState.solverPreset))
	{
		desc.cudaContextManager = gState.cudaManager;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
#if PX_EMSCRIPTEN
		desc.gpuMaxNumPartitions = 8;
		desc.gpuDynamicsConfig.tempBufferCapacity = 8 * 1024 * 1024;
		desc.gpuDynamicsConfig.maxRigidContactCount = 65536;
		desc.gpuDynamicsConfig.maxRigidPatchCount = 16384;
		desc.gpuDynamicsConfig.heapCapacity = 16 * 1024 * 1024;
		desc.gpuDynamicsConfig.foundLostPairsCapacity = 16384;
		desc.gpuDynamicsConfig.foundLostAggregatePairsCapacity = 1024;
		desc.gpuDynamicsConfig.totalAggregatePairsCapacity = 1024;
		desc.gpuDynamicsConfig.maxDeformableSurfaceContacts = 4096;
		desc.gpuDynamicsConfig.maxDeformableVolumeContacts = 4096;
		desc.gpuDynamicsConfig.maxParticleContacts = 4096;
		desc.gpuDynamicsConfig.collisionStackSize = 8 * 1024 * 1024;
#else
		desc.gpuDynamicsConfig.maxRigidContactCount = 262144;
		desc.gpuDynamicsConfig.maxRigidPatchCount = 65536;
#endif
	}
#endif

	gState.scene = gState.physics->createScene(desc);
	if (!gState.scene)
		return false;

	PxRigidStatic* ground = PxCreatePlane(*gState.physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *gState.mat);
	gState.scene->addActor(*ground);
	gState.staticActors.push_back(ground);

	// 2 x 3 All-Joints RC & MC Gallery
	buildStation1Scissor(      -10.5f,  4.0f);
	buildStation2Revolute(       0.0f,  4.0f);
	buildStation3Prismatic(     10.5f,  4.0f);
	buildStation4Spherical(    -10.5f, -5.5f);
	buildStation5FixCantilever(  0.0f, -5.5f);
	buildStation6FourBarAndD6(  10.5f, -5.5f);

	std::printf("\n[ARTIC_GALLERY] Built 6-station showcase: preset=%s mcBackend=%s coord=%s\n",
		getSolverPresetName(gState.solverPreset),
		getMcBackendLabel(gState.solverPreset),
		getCoordModeName(gState.coordMode));
	return true;
}

static void stepOnceInternal(PxReal dt)
{
	GalleryMetrics& m = gState.metrics;
	const PxReal t = m.simTime;

	// ---- Update all joint drives identically across RC & MC twins ----
	// Station 1: Scissor lift smooth vertical cycle
	{
		const PxReal zTarget = -0.80f * 0.5f * (1.0f - PxCos(1.6f * t));
		if (gState.s1RcDrive) gState.s1RcDrive->setDriveTarget(PxArticulationAxis::eZ, zTarget);
		if (gState.s1McDrive) gState.s1McDrive->setDriveTarget(PxMaximalArticulationAxis::eZ, zTarget);
	}
	// Station 2: Limited Revolute (+/-0.90 rad) + Multi-Turn Unwrapped (+/-3.2*Pi = +/-576 deg)
	{
		const PxReal revTgt = 0.90f * PxSin(2.0f * t);
		const PxReal unwrapTgt = 3.2f * PxPi * PxSin(0.55f * t);
		if (gState.s2RcRev) gState.s2RcRev->setDriveTarget(PxArticulationAxis::eSWING2, revTgt);
		if (gState.s2McRev) gState.s2McRev->setDriveTarget(PxMaximalArticulationAxis::eSWING2, revTgt);
		if (gState.s2RcUnwrap) gState.s2RcUnwrap->setDriveTarget(PxArticulationAxis::eSWING2, unwrapTgt);
		if (gState.s2McUnwrap) gState.s2McUnwrap->setDriveTarget(PxMaximalArticulationAxis::eSWING2, unwrapTgt);
	}
	// Station 3: 2-Axis XY Prismatic Gantry
	{
		const PxReal yTgt = 0.62f * (1.0f - PxCos(1.9f * t));
		const PxReal xTgt = 0.42f * PxSin(2.3f * t);
		if (gState.s3RcPrisY) gState.s3RcPrisY->setDriveTarget(PxArticulationAxis::eY, yTgt);
		if (gState.s3McPrisY) gState.s3McPrisY->setDriveTarget(PxMaximalArticulationAxis::eY, yTgt);
		if (gState.s3RcPrisX) gState.s3RcPrisX->setDriveTarget(PxArticulationAxis::eX, xTgt);
		if (gState.s3McPrisX) gState.s3McPrisX->setDriveTarget(PxMaximalArticulationAxis::eX, xTgt);
	}
	// Station 4: Spherical 3-Link Gimbal Figure-8 Conical Drive
	{
		const PxReal twTgt = 0.35f * PxSin(1.7f * t);
		const PxReal s1Tgt = 0.56f * PxSin(2.1f * t);
		const PxReal s2Tgt = 0.42f * PxSin(4.2f * t);
		if (gState.s4RcJ1)
		{
			gState.s4RcJ1->setDriveTarget(PxArticulationAxis::eTWIST, twTgt);
			gState.s4RcJ1->setDriveTarget(PxArticulationAxis::eSWING1, s1Tgt);
			gState.s4RcJ1->setDriveTarget(PxArticulationAxis::eSWING2, s2Tgt);
		}
		if (gState.s4McJ1)
		{
			gState.s4McJ1->setDriveTarget(PxMaximalArticulationAxis::eTWIST, twTgt);
			gState.s4McJ1->setDriveTarget(PxMaximalArticulationAxis::eSWING1, s1Tgt);
			gState.s4McJ1->setDriveTarget(PxMaximalArticulationAxis::eSWING2, s2Tgt);
		}
	}
	// Station 6: Continuous 4-Bar Unwrapped Crank + MC Native 6-DOF eD6 Swivel-Piston
	{
		const PxReal crankTgt = 2.6f * t;
		if (gState.s6RcCrankJ) gState.s6RcCrankJ->setDriveTarget(PxArticulationAxis::eTWIST, crankTgt);
		if (gState.s6McCrankJ) gState.s6McCrankJ->setDriveTarget(PxMaximalArticulationAxis::eTWIST, crankTgt);
		if (gState.s6McD6J)
		{
			gState.s6McD6J->setDriveTarget(PxMaximalArticulationAxis::eY, 0.34f * PxSin(2.4f * t));
			gState.s6McD6J->setDriveTarget(PxMaximalArticulationAxis::eTWIST, 0.65f * PxSin(1.9f * t));
			gState.s6McD6J->setDriveTarget(PxMaximalArticulationAxis::eSWING1, 0.60f * PxCos(1.5f * t));
		}
	}

	// Synchronize MC sliding-window unwrapped joints before simulate()
	for (size_t i = 0; i < gState.mcArtics.size(); ++i)
		gState.mcArtics[i]->preStep();

	const auto t0 = std::chrono::steady_clock::now();
	gState.scene->simulate(dt);
	PxU32 errState = 0u;
	const bool fetched = gState.scene->fetchResults(true, &errState);
	const auto t1 = std::chrono::steady_clock::now();

	const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
	m.lastStepMs = ms;
	++m.frame;
	m.simTime += dt;
	if (m.frame == 1u)
	{
		m.step0Ms = ms;
		m.avgStepMs = ms;
	}
	else
	{
		gState.stepMsAccum += ms;
		m.avgStepMs = gState.stepMsAccum / double(m.frame - 1u);
	}
	m.errorCount = gState.errorCallback.fatalCount.load();
	if (!fetched || errState != 0u)
		m.finite = false;

	// ---- Collect Global & Per-Station Diagnostics ----
	const bool tightMc = presetMcUsesAvbd(gState.solverPreset);

	for (size_t i = 0; i < gState.rcArtics.size(); ++i)
	{
		PxArticulationReducedCoordinate* art = gState.rcArtics[i];
		m.maxRcDrift = PxMax(m.maxRcDrift, computeRcDrift(art));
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
	for (size_t i = 0; i < gState.mcArtics.size(); ++i)
	{
		PxMaximalArticulation* mc = gState.mcArtics[i];
		m.maxMcDrift = PxMax(m.maxMcDrift, computeMcTreeDrift(mc));
		const PxU32 nl = mc->getNbLinks();
		std::vector<PxMaximalArticulationLink*> links(nl, NULL);
		mc->getLinks(links.data(), nl);
		for (PxU32 li = 0u; li < nl; ++li)
		{
			if (!links[li]->getGlobalPose().isFinite() ||
				!links[li]->getLinearVelocity().isFinite() ||
				!links[li]->getAngularVelocity().isFinite())
				m.finite = false;
		}
	}
	for (size_t i = 0; i < gState.rigidActors.size(); ++i)
	{
		if (!gState.rigidActors[i]->getGlobalPose().isFinite())
			m.finite = false;
	}

	// Station 1: Scissor Lift
	bool s1Ok = m.finite;
	for (size_t i = 0; i < gState.s1RcLoops.size(); ++i)
		m.s1RcLoopErr = PxMax(m.s1RcLoopErr, computeJointPairErr(gState.s1RcLoops[i]));
	for (size_t i = 0; i < gState.s1McLoops.size(); ++i)
		m.s1McLoopErr = PxMax(m.s1McLoopErr, computeJointPairErr(gState.s1McLoops[i]));
	if (gState.s1RcTop)
	{
		const PxReal y = gState.s1RcTop->getGlobalPose().p.y;
		gState.s1RcTopMinY = PxMin(gState.s1RcTopMinY, y);
		gState.s1RcTopMaxY = PxMax(gState.s1RcTopMaxY, y);
		m.s1RcStroke = gState.s1RcTopMaxY - gState.s1RcTopMinY;
		s1Ok = s1Ok && m.s1RcLoopErr < 0.08f && y > 1.8f;
		if (m.frame >= 90u) s1Ok = s1Ok && m.s1RcStroke > 0.35f;
	}
	if (gState.s1McTop)
	{
		const PxReal y = gState.s1McTop->getGlobalPose().p.y;
		gState.s1McTopMinY = PxMin(gState.s1McTopMinY, y);
		gState.s1McTopMaxY = PxMax(gState.s1McTopMaxY, y);
		m.s1McStroke = gState.s1McTopMaxY - gState.s1McTopMinY;
		s1Ok = s1Ok && m.s1McLoopErr < (tightMc ? 0.04f : 0.22f) && y > 1.8f;
		if (m.frame >= 90u) s1Ok = s1Ok && m.s1McStroke > 0.35f;
	}
	m.s1Pass = s1Ok;

	// Station 2: Revolute + Revolute-Unwrapped Multi-Turn
	bool s2Ok = m.finite;
	if (gState.s2RcRev && gState.s2RcUnwrap)
	{
		m.s2RcRevDeg = gState.s2RcRev->getJointPosition(PxArticulationAxis::eSWING2) * kRadToDeg;
		m.s2RcUnwrapDeg = gState.s2RcUnwrap->getJointPosition(PxArticulationAxis::eSWING2) * kRadToDeg;
		m.s2RcMaxAbsUnwrapDeg = PxMax(m.s2RcMaxAbsUnwrapDeg, PxAbs(m.s2RcUnwrapDeg));
		s2Ok = s2Ok && PxAbs(m.s2RcRevDeg) < 75.0f;
		if (m.frame >= 150u) s2Ok = s2Ok && m.s2RcMaxAbsUnwrapDeg > 360.0f;
	}
	if (gState.s2McRev && gState.s2McUnwrap)
	{
		m.s2McRevDeg = gState.s2McRev->getJointPosition(PxMaximalArticulationAxis::eSWING2) * kRadToDeg;
		m.s2McUnwrapDeg = gState.s2McUnwrap->getJointPosition(PxMaximalArticulationAxis::eSWING2) * kRadToDeg;
		m.s2McMaxAbsUnwrapDeg = PxMax(m.s2McMaxAbsUnwrapDeg, PxAbs(m.s2McUnwrapDeg));
		s2Ok = s2Ok && PxAbs(m.s2McRevDeg) < 85.0f;
		if (m.frame >= 150u) s2Ok = s2Ok && m.s2McMaxAbsUnwrapDeg > 360.0f;
	}
	m.s2Pass = s2Ok;

	// Station 3: Prismatic XY Gantry + 12 kg Payload
	bool s3Ok = m.finite;
	if (gState.s3RcPrisY && gState.s3RcTray && gState.s3RcPayload)
	{
		m.s3RcPosY = gState.s3RcPrisY->getJointPosition(PxArticulationAxis::eY);
		m.s3RcPayloadClr = gState.s3RcPayload->getGlobalPose().p.y - gState.s3RcTray->getGlobalPose().p.y;
		s3Ok = s3Ok && m.s3RcPosY > -0.20f && m.s3RcPosY < 1.60f && m.s3RcPayloadClr > 0.15f;
	}
	if (gState.s3McPrisY && gState.s3McTray && gState.s3McPayload)
	{
		m.s3McPosY = gState.s3McPrisY->getJointPosition(PxMaximalArticulationAxis::eY);
		m.s3McPayloadClr = gState.s3McPayload->getGlobalPose().p.y - gState.s3McTray->getGlobalPose().p.y;
		s3Ok = s3Ok && m.s3McPosY > -0.25f && m.s3McPosY < 1.65f && m.s3McPayloadClr > 0.15f;
	}
	m.s3Pass = s3Ok;

	// Station 4: Spherical 3-Link Gimbal Chain
	bool s4Ok = m.finite;
	if (gState.s4RcArt && gState.s4RcBob)
	{
		m.s4RcDrift = PxMax(m.s4RcDrift, computeRcDrift(gState.s4RcArt));
		m.s4RcBobDisp = PxMax(m.s4RcBobDisp, (gState.s4RcBob->getGlobalPose().p - gState.s4RcBobInit).magnitude());
		s4Ok = s4Ok && m.s4RcDrift < 0.02f;
		if (m.frame >= 60u) s4Ok = s4Ok && m.s4RcBobDisp > 0.25f;
	}
	if (gState.s4McArt && gState.s4McBob)
	{
		for (size_t i = 0; i < gState.s4McChecks.size(); ++i)
			m.s4McDrift = PxMax(m.s4McDrift, computeJointPairErr(gState.s4McChecks[i]));
		m.s4McBobDisp = PxMax(m.s4McBobDisp, (gState.s4McBob->getGlobalPose().p - gState.s4McBobInit).magnitude());
		s4Ok = s4Ok && m.s4McDrift < (tightMc ? 0.03f : 0.15f);
		if (m.frame >= 60u) s4Ok = s4Ok && m.s4McBobDisp > 0.25f;
	}
	m.s4Pass = s4Ok;

	// Station 5: Fix 4-Segment Cantilever + 15 kg Anvil (verify BOTH tip stiffness AND anvil resting on tip!)
	bool s5Ok = m.finite;
	if (gState.s5RcTip && gState.s5RcAnvil)
	{
		m.s5RcTipY = gState.s5RcTip->getGlobalPose().p.y;
		m.s5RcMaxSag = PxMax(m.s5RcMaxSag, PxAbs(m.s5RefTipY - m.s5RcTipY));
		m.s5RcAnvilClr = gState.s5RcAnvil->getGlobalPose().p.y - m.s5RcTipY;
		s5Ok = s5Ok && m.s5RcMaxSag < 0.08f && m.s5RcAnvilClr > 0.20f;
	}
	if (gState.s5McTip && gState.s5McAnvil)
	{
		m.s5McTipY = gState.s5McTip->getGlobalPose().p.y;
		m.s5McMaxSag = PxMax(m.s5McMaxSag, PxAbs(m.s5RefTipY - m.s5McTipY));
		m.s5McAnvilClr = gState.s5McAnvil->getGlobalPose().p.y - m.s5McTipY;
		// AVBD keeps high-mass-ratio cantilever super stiff; native PGS/TGS naturally sags more but stays bounded
		s5Ok = s5Ok && m.s5McMaxSag < (tightMc ? 0.15f : 1.00f);
		if (tightMc)
			s5Ok = s5Ok && m.s5McAnvilClr > 0.20f;
	}
	m.s5Pass = s5Ok;

	// Station 6: Closed-Loop 4-Bar + MC Native D6 + RC Mimic/Tendon
	bool s6Ok = m.finite;
	for (size_t i = 0; i < gState.s6RcLoops.size(); ++i)
		m.s6RcLoopErr = PxMax(m.s6RcLoopErr, computeJointPairErr(gState.s6RcLoops[i]));
	for (size_t i = 0; i < gState.s6McLoops.size(); ++i)
		m.s6McLoopErr = PxMax(m.s6McLoopErr, computeJointPairErr(gState.s6McLoops[i]));
	if (gState.s6RcRockerJ && gState.s6RcMimicJ)
	{
		const PxReal qR = gState.s6RcRockerJ->getJointPosition(PxArticulationAxis::eTWIST);
		const PxReal qM = gState.s6RcMimicJ->getJointPosition(PxArticulationAxis::eTWIST);
		m.s6RcMimicErr = PxMax(m.s6RcMimicErr, PxAbs(qR - qM));
		s6Ok = s6Ok && m.s6RcLoopErr < 0.08f && m.s6RcMimicErr < 0.12f;
	}
	if (gState.s6McD6J)
	{
		m.s6McD6PosY = gState.s6McD6J->getJointPosition(PxMaximalArticulationAxis::eY);
		gState.s6McD6MinY = PxMin(gState.s6McD6MinY, m.s6McD6PosY);
		gState.s6McD6MaxY = PxMax(gState.s6McD6MaxY, m.s6McD6PosY);
		m.s6McD6Stroke = gState.s6McD6MaxY - gState.s6McD6MinY;
		s6Ok = s6Ok && m.s6McLoopErr < (tightMc ? 0.04f : 0.18f);
		if (m.frame >= 60u) s6Ok = s6Ok && m.s6McD6Stroke > 0.25f;
	}
	m.s6Pass = s6Ok;
}

static bool parseSolverArg(const char* name, SolverPreset& out)
{
	if (!name) return false;
	if (std::strcmp(name, "gpu-avbd") == 0 || std::strcmp(name, "gpu_avbd") == 0 || std::strcmp(name, "avbd") == 0)
		{ out = eSOLVER_GPU_AVBD; return true; }
	if (std::strcmp(name, "gpu-tgs-tgs") == 0 || std::strcmp(name, "gpu-tgs-mc-tgs") == 0 || std::strcmp(name, "gpu_tgs_mc_tgs") == 0 || std::strcmp(name, "tgs") == 0)
		{ out = eSOLVER_GPU_TGS_MC_TGS; return true; }
	if (std::strcmp(name, "gpu-tgs-avbd") == 0 || std::strcmp(name, "gpu-tgs-mc-avbd") == 0 || std::strcmp(name, "gpu_tgs_mc_avbd") == 0)
		{ out = eSOLVER_GPU_TGS_MC_AVBD; return true; }
	if (std::strcmp(name, "gpu-pgs-pgs") == 0 || std::strcmp(name, "gpu-pgs-mc-pgs") == 0 || std::strcmp(name, "gpu_pgs_mc_pgs") == 0 || std::strcmp(name, "pgs") == 0)
		{ out = eSOLVER_GPU_PGS_MC_PGS; return true; }
	if (std::strcmp(name, "gpu-pgs-avbd") == 0 || std::strcmp(name, "gpu-pgs-mc-avbd") == 0 || std::strcmp(name, "gpu_pgs_mc_avbd") == 0)
		{ out = eSOLVER_GPU_PGS_MC_AVBD; return true; }
	if (std::strcmp(name, "cpu-avbd") == 0 || std::strcmp(name, "cpu_avbd") == 0)
		{ out = eSOLVER_CPU_AVBD; return true; }
	if (std::strcmp(name, "cpu-tgs-tgs") == 0 || std::strcmp(name, "cpu_tgs_mc_tgs") == 0)
		{ out = eSOLVER_CPU_TGS_MC_TGS; return true; }
	if (std::strcmp(name, "cpu-tgs-avbd") == 0 || std::strcmp(name, "cpu_tgs_mc_avbd") == 0)
		{ out = eSOLVER_CPU_TGS_MC_AVBD; return true; }
	if (std::strcmp(name, "cpu-pgs-pgs") == 0 || std::strcmp(name, "cpu_pgs_mc_pgs") == 0)
		{ out = eSOLVER_CPU_PGS_MC_PGS; return true; }
	if (std::strcmp(name, "cpu-pgs-avbd") == 0 || std::strcmp(name, "cpu_pgs_mc_avbd") == 0)
		{ out = eSOLVER_CPU_PGS_MC_AVBD; return true; }
	return false;
}

static bool parseCoordArg(const char* name, CoordMode& out)
{
	if (!name) return false;
	if (std::strcmp(name, "both") == 0 || std::strcmp(name, "rc+mc") == 0 || std::strcmp(name, "rc_mc") == 0)
		{ out = eCOORD_BOTH; return true; }
	if (std::strcmp(name, "rc") == 0 || std::strcmp(name, "rc_only") == 0)
		{ out = eCOORD_RC_ONLY; return true; }
	if (std::strcmp(name, "mc") == 0 || std::strcmp(name, "mc_only") == 0)
		{ out = eCOORD_MC_ONLY; return true; }
	return false;
}

static void printSummaryLine(SolverPreset preset, CoordMode coord, const GalleryMetrics& m)
{
	std::printf(
		"[ARTIC_RESULT] preset=%-15s mc=%-13s coord=%-5s status=%-4s frames=%u avgMs=%.2f "
		"S1(rcStk=%.2f/err=%.4f,mcStk=%.2f/err=%.4f) S2(rcUnw=%.0fd,mcUnw=%.0fd) "
		"S3(rcY=%.2f,mcY=%.2f) S4(rcDr=%.4f,mcDr=%.4f) "
		"S5(rcSag=%.4f,mcSag=%.4f) S6(rcLp=%.4f/mim=%.4f,mcLp=%.4f/d6=%.2f) errs=%u\n",
		getSolverPresetName(preset), getMcBackendLabel(preset), getCoordModeName(coord),
		m.allPass() ? "PASS" : "FAIL", m.frame, m.avgStepMs,
		double(m.s1RcStroke), double(m.s1RcLoopErr), double(m.s1McStroke), double(m.s1McLoopErr),
		double(m.s2RcMaxAbsUnwrapDeg), double(m.s2McMaxAbsUnwrapDeg),
		double(m.s3RcPosY), double(m.s3McPosY),
		double(m.s4RcDrift), double(m.s4McDrift),
		double(m.s5RcMaxSag), double(m.s5McMaxSag),
		double(m.s6RcLoopErr), double(m.s6RcMimicErr), double(m.s6McLoopErr), double(m.s6McD6Stroke),
		m.errorCount);
}

} // anonymous namespace

const char* getSolverPresetName(SolverPreset preset)
{
	switch (preset)
	{
	case eSOLVER_GPU_AVBD:        return "GPU_AVBD";
	case eSOLVER_GPU_TGS_MC_TGS:  return "GPU_TGS_MC_TGS";
	case eSOLVER_GPU_TGS_MC_AVBD: return "GPU_TGS_MC_AVBD";
	case eSOLVER_GPU_PGS_MC_PGS:  return "GPU_PGS_MC_PGS";
	case eSOLVER_GPU_PGS_MC_AVBD: return "GPU_PGS_MC_AVBD";
	case eSOLVER_CPU_AVBD:        return "CPU_AVBD";
	case eSOLVER_CPU_TGS_MC_TGS:  return "CPU_TGS_MC_TGS";
	case eSOLVER_CPU_TGS_MC_AVBD: return "CPU_TGS_MC_AVBD";
	case eSOLVER_CPU_PGS_MC_PGS:  return "CPU_PGS_MC_PGS";
	case eSOLVER_CPU_PGS_MC_AVBD: return "CPU_PGS_MC_AVBD";
	default:                      return "UNKNOWN";
	}
}

const char* getMcBackendLabel(SolverPreset preset)
{
	switch (preset)
	{
	case eSOLVER_GPU_AVBD:
	case eSOLVER_CPU_AVBD:
		return "AVBD_NATIVE";
	case eSOLVER_GPU_TGS_MC_AVBD:
	case eSOLVER_CPU_TGS_MC_AVBD:
	case eSOLVER_GPU_PGS_MC_AVBD:
	case eSOLVER_CPU_PGS_MC_AVBD:
		return "AVBD_EMBEDDED";
	case eSOLVER_GPU_TGS_MC_TGS:
	case eSOLVER_CPU_TGS_MC_TGS:
		return "TGS_NATIVE";
	case eSOLVER_GPU_PGS_MC_PGS:
	case eSOLVER_CPU_PGS_MC_PGS:
		return "PGS_NATIVE";
	default:
		return "UNKNOWN";
	}
}

const char* getCoordModeName(CoordMode mode)
{
	switch (mode)
	{
	case eCOORD_BOTH:    return "RC+MC";
	case eCOORD_RC_ONLY: return "RC";
	case eCOORD_MC_ONLY: return "MC";
	default:             return "RC+MC";
	}
}

SolverPreset getActiveSolverPreset() { return gState.solverPreset; }
CoordMode getActiveCoordMode() { return gState.coordMode; }
bool isForceAvbdActive() { return presetForceAvbdOnMc(gState.solverPreset); }
bool isPaused() { return gState.paused; }
void setPaused(bool paused) { gState.paused = paused; }
void requestSingleStep() { gState.singleStepPending = true; }
const GalleryMetrics& getMetrics() { return gState.metrics; }

bool initGallery(SolverPreset preset, CoordMode coordMode)
{
	if (!gState.initialized)
	{
		gState.foundation = PxCreateFoundation(PX_PHYSICS_VERSION, gState.allocator, gState.errorCallback);
		if (!gState.foundation)
			return false;
		gState.physics = PxCreatePhysics(PX_PHYSICS_VERSION, *gState.foundation, PxTolerancesScale(), true);
		if (!gState.physics)
			return false;
		PxInitExtensions(*gState.physics, NULL);
#if PX_EMSCRIPTEN
		gState.dispatcher = PxDefaultCpuDispatcherCreate(0);
#else
		const PxU32 numCores = SnippetUtils::getNbPhysicalCores();
		gState.dispatcher = PxDefaultCpuDispatcherCreate(numCores > 1u ? PxMin(numCores - 1u, 4u) : 1u);
#endif
		gState.mat = gState.physics->createMaterial(0.60f, 0.55f, 0.0f);
#if PX_SUPPORT_GPU_PHYSX
		PxCudaContextManagerDesc cudaDesc;
		gState.cudaManager = PxCreateCudaContextManager(*gState.foundation, cudaDesc);
		if (gState.cudaManager && !gState.cudaManager->contextIsValid())
		{
			gState.cudaManager->release();
			gState.cudaManager = NULL;
		}
#endif
		gState.initialized = true;
	}

	gState.solverPreset = preset;
	gState.coordMode = coordMode;
	gState.paused = false;
	gState.singleStepPending = false;
	return buildScene();
}

void stepGallery()
{
	if (!gState.scene)
		return;
	if (gState.paused && !gState.singleStepPending)
		return;
	gState.singleStepPending = false;
	stepOnceInternal(1.0f / 60.0f);
	if (gState.metrics.frame % 120u == 0u)
		printSummaryLine(gState.solverPreset, gState.coordMode, gState.metrics);
}

bool switchSolverPreset(SolverPreset preset)
{
	gState.solverPreset = preset;
	return buildScene();
}

bool toggleMcAvbd()
{
	switch (gState.solverPreset)
	{
	case eSOLVER_GPU_TGS_MC_TGS:  gState.solverPreset = eSOLVER_GPU_TGS_MC_AVBD; break;
	case eSOLVER_GPU_TGS_MC_AVBD: gState.solverPreset = eSOLVER_GPU_TGS_MC_TGS;  break;
	case eSOLVER_GPU_PGS_MC_PGS:  gState.solverPreset = eSOLVER_GPU_PGS_MC_AVBD; break;
	case eSOLVER_GPU_PGS_MC_AVBD: gState.solverPreset = eSOLVER_GPU_PGS_MC_PGS;  break;
	case eSOLVER_CPU_TGS_MC_TGS:  gState.solverPreset = eSOLVER_CPU_TGS_MC_AVBD; break;
	case eSOLVER_CPU_TGS_MC_AVBD: gState.solverPreset = eSOLVER_CPU_TGS_MC_TGS;  break;
	case eSOLVER_CPU_PGS_MC_PGS:  gState.solverPreset = eSOLVER_CPU_PGS_MC_AVBD; break;
	case eSOLVER_CPU_PGS_MC_AVBD: gState.solverPreset = eSOLVER_CPU_PGS_MC_PGS;  break;
	case eSOLVER_GPU_AVBD:        gState.solverPreset = eSOLVER_GPU_TGS_MC_TGS;  break;
	case eSOLVER_CPU_AVBD:        gState.solverPreset = eSOLVER_CPU_TGS_MC_TGS;  break;
	default: break;
	}
	return buildScene();
}

bool switchCoordMode(CoordMode coordMode)
{
	gState.coordMode = coordMode;
	return buildScene();
}

bool cycleCoordMode()
{
	gState.coordMode = CoordMode((int(gState.coordMode) + 1) % int(eCOORD_COUNT));
	return buildScene();
}

bool resetGallery()
{
	return buildScene();
}

void cleanupGallery()
{
	releaseSceneOnly();
	if (gState.mat) { gState.mat->release(); gState.mat = NULL; }
#if PX_SUPPORT_GPU_PHYSX
	if (gState.cudaManager) { gState.cudaManager->release(); gState.cudaManager = NULL; }
#endif
	if (gState.dispatcher) { gState.dispatcher->release(); gState.dispatcher = NULL; }
	if (gState.initialized)
	{
		PxCloseExtensions();
		gState.initialized = false;
	}
	if (gState.physics) { gState.physics->release(); gState.physics = NULL; }
	if (gState.foundation) { gState.foundation->release(); gState.foundation = NULL; }
}

void collectRenderSnapshot(RenderSnapshot& out)
{
	out.staticActors = gState.staticActors;
	out.rigidActors = gState.rigidActors;
	out.mcLinks = gState.mcLinkActors;
	out.mcD6Links = gState.mcD6Actors;
	out.rcLinks.clear();
	for (size_t ai = 0; ai < gState.rcArtics.size(); ++ai)
	{
		PxArticulationReducedCoordinate* art = gState.rcArtics[ai];
		const PxU32 nl = art->getNbLinks();
		std::vector<PxArticulationLink*> links(nl, NULL);
		art->getLinks(links.data(), nl);
		for (PxU32 li = 0u; li < nl; ++li)
			out.rcLinks.push_back(links[li]);
	}

	out.debugLines.clear();
	const PxVec3 green(0.15f, 0.95f, 0.30f);
	const PxVec3 red(1.00f, 0.18f, 0.18f);
	const PxVec3 yellow(1.00f, 0.90f, 0.15f);
	const PxVec3 cyan(0.20f, 0.88f, 0.98f);

	auto drawLoopSet = [&](const std::vector<JointCheckPair>& loops)
	{
		for (size_t i = 0; i < loops.size(); ++i)
		{
			const JointCheckPair& p = loops[i];
			const PxVec3 wa = p.actorA->getGlobalPose().transform(p.localA);
			const PxVec3 wb = p.actorB->getGlobalPose().transform(p.localB);
			const PxReal err = computeJointPairErr(p);
			const PxVec3 col = (err < 0.025f) ? green : red;
			out.debugLines.push_back({ wa - PxVec3(0.08f, 0.0f, 0.0f), wa + PxVec3(0.08f, 0.0f, 0.0f), col });
			if (err > 0.003f)
				out.debugLines.push_back({ wa, wb, yellow });
		}
	};

	drawLoopSet(gState.s1RcLoops);
	drawLoopSet(gState.s1McLoops);
	drawLoopSet(gState.s6RcLoops);
	drawLoopSet(gState.s6McLoops);

	// Station 5: Green analytical zero-sag reference height bar across both RC and MC cantilever tips
	{
		const PxVec3 c = gState.s5RefCenter;
		out.debugLines.push_back({ PxVec3(c.x - 2.35f, c.y, c.z + 0.35f), PxVec3(c.x + 2.35f, c.y, c.z + 0.35f), green });
		if (gState.s5McTip)
		{
			const PxVec3 tipP = gState.s5McTip->getGlobalPose().p;
			const PxVec3 refP(tipP.x, c.y, tipP.z);
			if (PxAbs(tipP.y - c.y) > 0.01f)
				out.debugLines.push_back({ refP, tipP, yellow });
		}
	}

	// Station 4: Vertical equilibrium plumb lines beneath spherical gimbal hubs
	if (gState.s4RcBob)
		out.debugLines.push_back({ PxVec3(gState.s4RcBobInit.x, 3.38f, gState.s4RcBobInit.z),
			PxVec3(gState.s4RcBobInit.x, 1.30f, gState.s4RcBobInit.z), cyan });
	if (gState.s4McBob)
		out.debugLines.push_back({ PxVec3(gState.s4McBobInit.x, 3.38f, gState.s4McBobInit.z),
			PxVec3(gState.s4McBobInit.x, 1.30f, gState.s4McBobInit.z), cyan });
}

} // namespace articShowcase

#ifdef RENDER_SNIPPET
extern void renderLoopArticulation(articShowcase::SolverPreset initialPreset, articShowcase::CoordMode initialCoord);
#endif

int snippetMain(int argc, const char* const* argv)
{
	using namespace articShowcase;
	std::setvbuf(stdout, NULL, _IONBF, 0);

	bool headless = false;
	bool verifyAll = false;
	bool verifyGpuOnly = false;
	SolverPreset preset = eSOLVER_GPU_AVBD;
	CoordMode coordMode = eCOORD_BOTH;
	PxU32 frames = 210u;

#if PX_EMSCRIPTEN
	{
		const int webSolver = EM_ASM_INT({
			const s = (new URLSearchParams(location.search).get('solver') || '').toLowerCase();
			if (s === 'gpu_avbd' || s === 'gpu-avbd' || s === 'avbd') return 0;
			if (s === 'gpu_tgs_mc_tgs' || s === 'gpu-tgs-tgs' || s === 'tgs') return 1;
			if (s === 'gpu_tgs_mc_avbd' || s === 'gpu-tgs-avbd') return 2;
			if (s === 'gpu_pgs_mc_pgs' || s === 'gpu-pgs-pgs' || s === 'pgs') return 3;
			if (s === 'gpu_pgs_mc_avbd' || s === 'gpu-pgs-avbd') return 4;
			return -1;
		});
		if (webSolver >= 0 && webSolver < int(eSOLVER_GPU_COUNT))
			preset = SolverPreset(webSolver);

		const int webCoord = EM_ASM_INT({
			const c = (new URLSearchParams(location.search).get('coord') || '').toLowerCase();
			if (c === 'both' || c === 'rc+mc' || c === 'rc_mc') return 0;
			if (c === 'rc' || c === 'rc_only') return 1;
			if (c === 'mc' || c === 'mc_only') return 2;
			return -1;
		});
		if (webCoord >= 0 && webCoord < int(eCOORD_COUNT))
			coordMode = CoordMode(webCoord);
	}
#endif

	for (int i = 1; i < argc; ++i)
	{
		const char* arg = argv[i];
		if (!arg) continue;
		if (std::strcmp(arg, "--headless") == 0) headless = true;
		else if (std::strcmp(arg, "--verify-all") == 0) { verifyAll = true; headless = true; }
		else if (std::strcmp(arg, "--verify-gpu") == 0) { verifyAll = true; verifyGpuOnly = true; headless = true; }
		else if (std::strncmp(arg, "--solver=", 9) == 0) parseSolverArg(arg + 9, preset);
		else if (std::strncmp(arg, "--coord=", 8) == 0) parseCoordArg(arg + 8, coordMode);
		else if (std::strncmp(arg, "--frames=", 9) == 0) frames = PxMax(1u, PxU32(std::strtoul(arg + 9, NULL, 10)));
	}

#ifndef RENDER_SNIPPET
	headless = true;
#endif

	if (verifyAll)
	{
		int passed = 0;
		int total = 0;
		const int presetCount = verifyGpuOnly ? int(eSOLVER_GPU_COUNT) : int(eSOLVER_TOTAL_COUNT);
		// Verify all presets in RC+MC mode, plus RC-only and MC-only isolation on GPU AVBD & GPU TGS
		for (int pi = 0; pi < presetCount; ++pi)
		{
			++total;
			const SolverPreset sp = SolverPreset(pi);
			if (!initGallery(sp, eCOORD_BOTH))
			{
				std::printf("[ARTIC_RESULT] preset=%-15s coord=RC+MC status=FAIL (init failed)\n", getSolverPresetName(sp));
				continue;
			}
			for (PxU32 f = 0u; f < frames; ++f)
				stepOnceInternal(1.0f / 60.0f);
			const GalleryMetrics m = getMetrics();
			printSummaryLine(sp, eCOORD_BOTH, m);
			if (m.allPass())
				++passed;
		}
		const CoordMode extraCoords[2] = { eCOORD_RC_ONLY, eCOORD_MC_ONLY };
		const SolverPreset extraPresets[2] = { eSOLVER_GPU_AVBD, eSOLVER_GPU_TGS_MC_TGS };
		for (int ci = 0; ci < 2; ++ci)
		{
			for (int pi = 0; pi < 2; ++pi)
			{
				++total;
				if (!initGallery(extraPresets[pi], extraCoords[ci]))
				{
					std::printf("[ARTIC_RESULT] preset=%-15s coord=%-5s status=FAIL (init failed)\n",
						getSolverPresetName(extraPresets[pi]), getCoordModeName(extraCoords[ci]));
					continue;
				}
				for (PxU32 f = 0u; f < frames; ++f)
					stepOnceInternal(1.0f / 60.0f);
				const GalleryMetrics m = getMetrics();
				printSummaryLine(extraPresets[pi], extraCoords[ci], m);
				if (m.allPass())
					++passed;
			}
		}
		cleanupGallery();
		std::printf("\n[ARTIC_GALLERY_SUMMARY] passed=%d/%d\n", passed, total);
		return (passed == total) ? 0 : 1;
	}

	if (headless)
	{
		if (!initGallery(preset, coordMode))
			return 2;
		for (PxU32 f = 0u; f < frames; ++f)
			stepOnceInternal(1.0f / 60.0f);
		const GalleryMetrics m = getMetrics();
		printSummaryLine(preset, coordMode, m);
		cleanupGallery();
		return m.allPass() ? 0 : 1;
	}

#ifdef RENDER_SNIPPET
	renderLoopArticulation(preset, coordMode);
#endif
	return 0;
}
