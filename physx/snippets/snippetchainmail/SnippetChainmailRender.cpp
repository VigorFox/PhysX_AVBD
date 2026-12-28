#ifdef RENDER_SNIPPET
#include <cstdio>
#include <vector>
#include "PxPhysicsAPI.h"
#include "../snippetrender/SnippetCamera.h"
#include "../snippetrender/SnippetRender.h"

using namespace physx;

struct ChainmailRenderSnapshot
{
	std::vector<PxRigidActor*> staticActors;
	std::vector<PxRigidActor*> cornerActors;
	std::vector<PxRigidActor*> netActors;
	std::vector<PxRigidActor*> heavyBalls;
	std::vector<PxRigidActor*> projectileBalls;
};

extern void initPhysics(bool);
extern void stepPhysics(bool);
extern void cleanupPhysics(bool);
extern void keyPress(unsigned char, const PxTransform&);
extern bool chainmailIsGpuAvbd();
extern PxU32 chainmailGetFrameCount();
extern double chainmailGetLastStepMs();
extern double chainmailGetAvgStepMs();
extern PxReal chainmailGetCenterY();
extern PxReal chainmailGetBallY();
extern PxReal chainmailGetBallMinY();
extern PxReal chainmailGetMaxJointErr();
extern bool chainmailHasBallTouchedNet();
extern PxU32 chainmailGetJointCount();
extern void chainmailCollectRenderSnapshot(ChainmailRenderSnapshot& out);

namespace
{
Snippets::Camera* sCamera = NULL;

void renderHud()
{
	const char* solverLabel = chainmailIsGpuAvbd() ? "GPU_AVBD" : "CPU_AVBD";
	const PxReal ballY = chainmailGetBallY();
	const char* status = !chainmailHasBallTouchedNet()
		? "DROPPING"
		: (ballY > 20.0f ? "CAUGHT [OK]" : "DROPPED [FAIL]");
	char line[256];
	std::snprintf(line, sizeof(line),
		"SOLVER: %s | FRAME: %u | STEP: %.2f ms (avg %.2f ms) | STATUS: %s",
		solverLabel, unsigned(chainmailGetFrameCount()),
		chainmailGetLastStepMs(), chainmailGetAvgStepMs(), status);
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"NET: 30x30 (900 bodies, %u spherical joints) | BALL_Y: %.2f m (min %.2f m) | CENTER_Y: %.2f m | JOINT_ERR: %.4f m",
		unsigned(chainmailGetJointCount()), double(ballY), double(chainmailGetBallMinY()),
		double(chainmailGetCenterY()), double(chainmailGetMaxJointErr()));
	Snippets::print(line);

	Snippets::print("KEYS: [1] GPU AVBD | [2] CPU AVBD | [R] Reset | [Space] Shoot Ball | [B] Drop Heavy Ball");
}

void renderCallback()
{
	stepPhysics(true);
	Snippets::startRender(sCamera);

	ChainmailRenderSnapshot snap;
	chainmailCollectRenderSnapshot(snap);

	const PxVec3 staticColor(0.42f, 0.46f, 0.52f);
	const PxVec3 cornerColor(0.96f, 0.76f, 0.18f);
	const PxVec3 netColor(0.32f, 0.66f, 0.92f);
	const PxVec3 heavyBallColor(0.92f, 0.28f, 0.22f);
	const PxVec3 projColor(0.24f, 0.86f, 0.46f);

	if(!snap.staticActors.empty())
		Snippets::renderActors(snap.staticActors.data(), PxU32(snap.staticActors.size()), false, staticColor);
	if(!snap.netActors.empty())
		Snippets::renderActors(snap.netActors.data(), PxU32(snap.netActors.size()), true, netColor);
	if(!snap.cornerActors.empty())
		Snippets::renderActors(snap.cornerActors.data(), PxU32(snap.cornerActors.size()), true, cornerColor);
	if(!snap.heavyBalls.empty())
		Snippets::renderActors(snap.heavyBalls.data(), PxU32(snap.heavyBalls.size()), true, heavyBallColor);
	if(!snap.projectileBalls.empty())
		Snippets::renderActors(snap.projectileBalls.data(), PxU32(snap.projectileBalls.size()), true, projColor);

	renderHud();
	Snippets::finishRender();
}

void exitCallback()
{
	delete sCamera;
	sCamera = NULL;
	cleanupPhysics(true);
}
} // namespace

void renderLoop()
{
	sCamera = new Snippets::Camera(PxVec3(24.0f, 48.0f, 24.0f), PxVec3(-24.0f, -13.0f, -24.0f).getNormalized());
	Snippets::setupDefault("PhysX Snippet Chainmail (GPU / CPU AVBD)", sCamera, keyPress, renderCallback, exitCallback);
	initPhysics(true);
	glutMainLoop();
}
#endif
