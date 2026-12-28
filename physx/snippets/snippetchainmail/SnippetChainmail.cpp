// PhysX AVBD chainmail visual sample (GPU AVBD + CPU AVBD).
// Headless regression contracts live in SnippetChainmailHeadless.cpp.
#include <ctype.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "PxPhysicsAPI.h"
#include "../snippetcommon/SnippetPVD.h"
#include "../snippetutils/SnippetUtils.h"
#if !PX_EMSCRIPTEN
#include "SnippetChainmailHeadless.h"
#else
#include <emscripten/emscripten.h>
#endif

using namespace physx;

static PxDefaultAllocator gAllocator;
static PxDefaultErrorCallback gErrorCallback;
static PxFoundation* gFoundation = NULL;
static PxPhysics* gPhysics = NULL;
static PxDefaultCpuDispatcher* gDispatcher = NULL;
static PxScene* gScene = NULL;
static PxMaterial* gMaterial = NULL;
static PxPvd* gPvd = NULL;
static bool gExtensionsInitialized = false;
#if PX_SUPPORT_GPU_PHYSX
static PxCudaContextManager* gCudaContextManager = NULL;
#endif

static const PxU32 gWidth = 30, gHeight = 30;
static const PxReal gSpacing = 0.65f, gMeshY = 35.0f;
static PxRigidDynamic* gNodes[gWidth * gHeight] = {};
static PxRigidStatic* gGround = NULL;
static PxRigidDynamic* gPrimaryBall = NULL;
static std::vector<PxRigidDynamic*> gExtraHeavyBalls;
static std::vector<PxRigidDynamic*> gProjectileBalls;
static std::vector<PxSphericalJoint*> gJoints;

static bool gUseGpuAvbd = true;
static bool gGpuAvailable = false;
static PxU32 gFrameCount = 0u;
static double gLastStepMs = 0.0;
static double gTotalStepMs = 0.0;
static PxReal gCenterY = gMeshY;
static PxReal gBallY = 70.0f;
static PxReal gBallMinY = 70.0f;
static PxReal gMaxJointErr = 0.0f;
static bool gBallTouchedNet = false;

struct ChainmailRenderSnapshot
{
	std::vector<PxRigidActor*> staticActors;
	std::vector<PxRigidActor*> cornerActors;
	std::vector<PxRigidActor*> netActors;
	std::vector<PxRigidActor*> heavyBalls;
	std::vector<PxRigidActor*> projectileBalls;
};

static void addStrut(PxRigidDynamic& body, const PxVec3& direction)
{
	const PxReal radius = 0.06f;
	PxShape* shape = gPhysics->createShape(PxCapsuleGeometry(radius, gSpacing * 0.5f - radius), *gMaterial, true);
	const PxQuat rotation = direction.x > 0.5f ? PxQuat(PxIdentity) : PxQuat(-PxHalfPi, PxVec3(0, 1, 0));
	shape->setLocalPose(PxTransform(direction * (gSpacing * 0.5f), rotation));
	PxFilterData data; data.word0 = 1;
	shape->setSimulationFilterData(data);
	body.attachShape(*shape);
	shape->release();
}

static PxFilterFlags chainmailFilter(PxFilterObjectAttributes, PxFilterData a,
	PxFilterObjectAttributes, PxFilterData b, PxPairFlags& pairFlags, const void*, PxU32)
{
	if(a.word0 == 1 && b.word0 == 1)
		return PxFilterFlag::eSUPPRESS;
	pairFlags = PxPairFlag::eCONTACT_DEFAULT;
	return PxFilterFlags();
}

static void releaseSceneOnly()
{
	for(size_t i = 0; i < gJoints.size(); ++i)
	{
		if(gJoints[i])
			gJoints[i]->release();
	}
	gJoints.clear();
	gExtraHeavyBalls.clear();
	gProjectileBalls.clear();
	gPrimaryBall = NULL;
	gGround = NULL;
	std::memset(gNodes, 0, sizeof(gNodes));
	PX_RELEASE(gScene);
}

static void buildChainmailScene()
{
	releaseSceneOnly();

	gFrameCount = 0u;
	gLastStepMs = 0.0;
	gTotalStepMs = 0.0;
	gCenterY = gMeshY;
	gBallY = 70.0f;
	gBallMinY = 70.0f;
	gMaxJointErr = 0.0f;
	gBallTouchedNet = false;

	const bool useGpu = gUseGpuAvbd && gGpuAvailable;
	gUseGpuAvbd = useGpu;

	PxSceneDesc desc(gPhysics->getTolerancesScale());
	desc.gravity = PxVec3(0, -9.81f, 0);
	desc.solverType = PxSolverType::eAVBD;
	desc.cpuDispatcher = gDispatcher;
	desc.filterShader = chainmailFilter;

#if PX_SUPPORT_GPU_PHYSX
	if(useGpu && gCudaContextManager)
	{
		desc.cudaContextManager = gCudaContextManager;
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
		desc.gpuDynamicsConfig.maxDeformableSurfaceContacts = 1024;
		desc.gpuDynamicsConfig.maxDeformableVolumeContacts = 1024;
		desc.gpuDynamicsConfig.maxParticleContacts = 1024;
		desc.gpuDynamicsConfig.collisionStackSize = 16 * 1024 * 1024;
#endif
	}
#endif

	gScene = gPhysics->createScene(desc);
	if(!gScene)
		return;

	gGround = PxCreatePlane(*gPhysics, PxPlane(0, 1, 0, 0), *gMaterial);
	gScene->addActor(*gGround);

	const PxReal x0 = -gSpacing * PxReal(gWidth - 1) * 0.5f;
	const PxReal z0 = -gSpacing * PxReal(gHeight - 1) * 0.5f;
	for(PxU32 r = 0; r < gHeight; ++r)
	{
		for(PxU32 c = 0; c < gWidth; ++c)
		{
			const PxU32 i = r * gWidth + c;
			const PxVec3 p(x0 + c * gSpacing, gMeshY, z0 + r * gSpacing);
			gNodes[i] = PxCreateDynamic(*gPhysics, PxTransform(p), PxSphereGeometry(0.12f), *gMaterial, 3.0f);
			gNodes[i]->setAngularDamping(0.5f);
			if(c + 1 < gWidth) addStrut(*gNodes[i], PxVec3(1, 0, 0));
			if(r + 1 < gHeight) addStrut(*gNodes[i], PxVec3(0, 0, 1));
			PxShape* shapes[3];
			const PxU32 n = gNodes[i]->getShapes(shapes, 3);
			PxFilterData data; data.word0 = 1;
			for(PxU32 s = 0; s < n; ++s) shapes[s]->setSimulationFilterData(data);
			const bool corner = (r == 0 || r + 1 == gHeight) && (c == 0 || c + 1 == gWidth);
			if(corner)
				gNodes[i]->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
			gScene->addActor(*gNodes[i]);
			if(corner)
				gNodes[i]->setKinematicTarget(PxTransform(p));
		}
	}

	const PxVec3 hx(gSpacing * 0.5f, 0, 0), hz(0, 0, gSpacing * 0.5f);
	gJoints.reserve((gWidth - 1u) * gHeight + gWidth * (gHeight - 1u));
	for(PxU32 r = 0; r < gHeight; ++r)
	{
		for(PxU32 c = 0; c < gWidth; ++c)
		{
			const PxU32 i = r * gWidth + c;
			if(c + 1 < gWidth)
				gJoints.push_back(PxSphericalJointCreate(*gPhysics, gNodes[i], PxTransform(hx), gNodes[i + 1], PxTransform(-hx)));
			if(r + 1 < gHeight)
				gJoints.push_back(PxSphericalJointCreate(*gPhysics, gNodes[i], PxTransform(hz), gNodes[i + gWidth], PxTransform(-hz)));
		}
	}

	gPrimaryBall = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(0, 70, 0)), PxSphereGeometry(2.0f), *gMaterial, 300.0f);
	gPrimaryBall->setAngularDamping(0.5f);
	gScene->addActor(*gPrimaryBall);

	std::printf("[CHAINMAIL] Built 30x30 chainmail net (900 bodies, %u spherical joints, 10t ball): backend=%s\n",
		unsigned(gJoints.size()), gUseGpuAvbd ? "GPU_AVBD" : "CPU_AVBD");
	std::fflush(stdout);
}

bool chainmailIsGpuAvbd() { return gUseGpuAvbd; }
PxU32 chainmailGetFrameCount() { return gFrameCount; }
double chainmailGetLastStepMs() { return gLastStepMs; }
double chainmailGetAvgStepMs() { return gFrameCount ? (gTotalStepMs / double(gFrameCount)) : 0.0; }
PxReal chainmailGetCenterY() { return gCenterY; }
PxReal chainmailGetBallY() { return gBallY; }
PxReal chainmailGetBallMinY() { return gBallMinY; }
PxReal chainmailGetMaxJointErr() { return gMaxJointErr; }
bool chainmailHasBallTouchedNet() { return gBallTouchedNet; }
PxU32 chainmailGetJointCount() { return PxU32(gJoints.size()); }

void chainmailSwitchBackend(bool useGpu)
{
	gUseGpuAvbd = useGpu && gGpuAvailable;
	buildChainmailScene();
}

void chainmailReset()
{
	buildChainmailScene();
}

void chainmailDropHeavyBall()
{
	if(!gScene || !gPhysics || !gMaterial)
		return;
	const PxU32 idx = PxU32(gExtraHeavyBalls.size());
	const PxReal ox = (idx % 2u == 0u) ? -1.5f : 1.5f;
	const PxReal oz = ((idx / 2u) % 2u == 0u) ? 1.5f : -1.5f;
	PxRigidDynamic* ball = PxCreateDynamic(*gPhysics, PxTransform(PxVec3(ox, 68.0f, oz)), PxSphereGeometry(2.0f), *gMaterial, 300.0f);
	if(ball)
	{
		ball->setAngularDamping(0.5f);
		gScene->addActor(*ball);
		gExtraHeavyBalls.push_back(ball);
	}
}

void chainmailCollectRenderSnapshot(ChainmailRenderSnapshot& out)
{
	out.staticActors.clear();
	out.cornerActors.clear();
	out.netActors.clear();
	out.heavyBalls.clear();
	out.projectileBalls.clear();
	if(gGround)
		out.staticActors.push_back(gGround);
	for(PxU32 r = 0; r < gHeight; ++r)
	{
		for(PxU32 c = 0; c < gWidth; ++c)
		{
			PxRigidDynamic* node = gNodes[r * gWidth + c];
			if(!node) continue;
			const bool corner = (r == 0 || r + 1 == gHeight) && (c == 0 || c + 1 == gWidth);
			if(corner)
				out.cornerActors.push_back(node);
			else
				out.netActors.push_back(node);
		}
	}
	if(gPrimaryBall)
		out.heavyBalls.push_back(gPrimaryBall);
	for(size_t i = 0; i < gExtraHeavyBalls.size(); ++i)
		out.heavyBalls.push_back(gExtraHeavyBalls[i]);
	for(size_t i = 0; i < gProjectileBalls.size(); ++i)
		out.projectileBalls.push_back(gProjectileBalls[i]);
}

void initPhysics(bool interactive)
{
	gFoundation = PxCreateFoundation(PX_PHYSICS_VERSION, gAllocator, gErrorCallback);
#if !PX_EMSCRIPTEN
	if(interactive)
	{
		gPvd = PxCreatePvd(*gFoundation);
		PxPvdTransport* transport = PxDefaultPvdSocketTransportCreate(PVD_HOST, 5425, 10);
		gPvd->connect(*transport, PxPvdInstrumentationFlag::eALL);
	}
#else
	PX_UNUSED(interactive);
#endif
	gPhysics = PxCreatePhysics(PX_PHYSICS_VERSION, *gFoundation, PxTolerancesScale(), true, gPvd);
	gExtensionsInitialized = PxInitExtensions(*gPhysics, gPvd);
#if PX_EMSCRIPTEN
	gDispatcher = PxDefaultCpuDispatcherCreate(0);
#else
	gDispatcher = PxDefaultCpuDispatcherCreate(4);
#endif
	gMaterial = gPhysics->createMaterial(0.5f, 0.5f, 0.2f);

	gGpuAvailable = false;
#if PX_SUPPORT_GPU_PHYSX
	{
		PxCudaContextManagerDesc cudaDesc;
		gCudaContextManager = PxCreateCudaContextManager(*gFoundation, cudaDesc, PxGetProfilerCallback());
		if(gCudaContextManager && gCudaContextManager->contextIsValid())
			gGpuAvailable = true;
		else
			PX_RELEASE(gCudaContextManager);
	}
#endif

	gUseGpuAvbd = gGpuAvailable;
#if PX_EMSCRIPTEN
	{
		const int qMode = EM_ASM_INT({
			const s = (new URLSearchParams(location.search).get('solver') || '').toLowerCase();
			if(s === 'cpu_avbd' || s === 'cpu-avbd' || s === 'cpu') return 1;
			if(s === 'gpu_avbd' || s === 'gpu-avbd' || s === 'gpu') return 0;
			return -1;
		});
		if(qMode == 1)
			gUseGpuAvbd = false;
		else if(qMode == 0 && gGpuAvailable)
			gUseGpuAvbd = true;
	}
#else
	if(const char* envGpu = std::getenv("PHYSX_CHAINMAIL_GPU"))
	{
		if(envGpu[0] == '0')
			gUseGpuAvbd = false;
		else if(envGpu[0] == '1' && gGpuAvailable)
			gUseGpuAvbd = true;
	}
#endif

	buildChainmailScene();
}

void stepPhysics(bool)
{
	if(!gScene)
		return;
	const auto t0 = std::chrono::steady_clock::now();
	gScene->simulate(1.0f / 60.0f);
	gScene->fetchResults(true);
	const auto t1 = std::chrono::steady_clock::now();

	gLastStepMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
	gTotalStepMs += gLastStepMs;
	++gFrameCount;

	if(gNodes[(gHeight / 2u) * gWidth + (gWidth / 2u)])
		gCenterY = gNodes[(gHeight / 2u) * gWidth + (gWidth / 2u)]->getGlobalPose().p.y;
	if(gPrimaryBall)
	{
		gBallY = gPrimaryBall->getGlobalPose().p.y;
		if(gBallY < gBallMinY)
			gBallMinY = gBallY;
		if(gBallY < gCenterY + 3.0f)
			gBallTouchedNet = true;
	}
	if((gFrameCount & 3u) == 0u || gFrameCount <= 4u)
	{
		PxReal maxErr = 0.0f;
		for(size_t i = 0; i < gJoints.size(); ++i)
		{
			PxRigidActor* a = NULL;
			PxRigidActor* b = NULL;
			gJoints[i]->getActors(a, b);
			const PxVec3 pa = a->getGlobalPose().transform(gJoints[i]->getLocalPose(PxJointActorIndex::eACTOR0)).p;
			const PxVec3 pb = b->getGlobalPose().transform(gJoints[i]->getLocalPose(PxJointActorIndex::eACTOR1)).p;
			const PxReal err = (pa - pb).magnitude();
			if(err > maxErr)
				maxErr = err;
		}
		gMaxJointErr = maxErr;
	}
}

void cleanupPhysics(bool)
{
	releaseSceneOnly();
	PX_RELEASE(gMaterial);
#if PX_SUPPORT_GPU_PHYSX
	PX_RELEASE(gCudaContextManager);
#endif
	PX_RELEASE(gDispatcher);
	if(gExtensionsInitialized) { PxCloseExtensions(); gExtensionsInitialized = false; }
	PX_RELEASE(gPhysics);
	if(gPvd) { PxPvdTransport* transport = gPvd->getTransport(); PX_RELEASE(gPvd); PX_RELEASE(transport); }
	PX_RELEASE(gFoundation);
}

void keyPress(unsigned char key, const PxTransform& camera)
{
	switch(key)
	{
	case '1':
		chainmailSwitchBackend(true);
		break;
	case '2':
		chainmailSwitchBackend(false);
		break;
	case 'r':
	case 'R':
		chainmailReset();
		break;
	case 'b':
	case 'B':
		chainmailDropHeavyBall();
		break;
	case ' ':
		if(gScene && gPhysics && gMaterial)
		{
			PxRigidDynamic* ball = PxCreateDynamic(*gPhysics, camera, PxSphereGeometry(1.0f), *gMaterial, 100.0f);
			if(ball)
			{
				ball->setLinearVelocity(camera.rotate(PxVec3(0, 0, -1)) * 50.0f);
				gScene->addActor(*ball);
				gProjectileBalls.push_back(ball);
			}
		}
		break;
	default:
		break;
	}
}

int snippetMain(int argc, const char* const* argv)
{
#if !PX_EMSCRIPTEN
	if(snippetChainmailHeadlessShouldRun(argc, argv))
		return snippetChainmailHeadlessMain(argc, argv);
#else
	PX_UNUSED(argc);
	PX_UNUSED(argv);
#endif
#ifdef RENDER_SNIPPET
	extern void renderLoop();
	renderLoop();
#else
	initPhysics(false);
	for(PxU32 i = 0; i < 600; ++i)
		stepPhysics(false);
	std::printf("[CHAINMAIL_MAIN] backend=%s frames=%u avgStepMs=%.3f ballY=%.3f ballMinY=%.3f centerY=%.3f maxJointErr=%.5f\n",
		gUseGpuAvbd ? "GPU_AVBD" : "CPU_AVBD", unsigned(gFrameCount), chainmailGetAvgStepMs(),
		double(gBallY), double(gBallMinY), double(gCenterY), double(gMaxJointErr));
	cleanupPhysics(false);
#endif
	return 0;
}
