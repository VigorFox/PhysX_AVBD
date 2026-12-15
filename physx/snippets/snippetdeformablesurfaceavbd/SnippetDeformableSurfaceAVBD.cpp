#include "PxPhysicsAPI.h"
#include "../snippetjointsoftbody/SnippetJointSoftBodyPvd.h"
#include "SnippetDeformableSurfaceAVBD.h"
#include "SnippetDeformableSurfaceAVBDCommon.h"
#include "SnippetDeformableSurfaceAVBDHeadless.h"
#include "SnippetJointSurface.h"
#include "../snippetcommon/SnippetDeformableAvbdLaunch.h"
#include "../snippetcommon/SnippetHeadless.h"
#include "../snippetutils/SnippetUtils.h"

using namespace physx;

PxScene* gSurfaceAvbdScene = NULL;
PxDeformableSurface* gSurfaceAvbdRenderSurface = NULL;
PxTriangleMesh* gSurfaceAvbdRenderMesh = NULL;

namespace
{
PxDefaultAllocator gAllocator;
Snippets::TrackingErrorCallback gErrorCallback;
PxFoundation* gFoundation = NULL;
PxPhysics* gPhysics = NULL;
PxDefaultCpuDispatcher* gDispatcher = NULL;
JointSoftBodySnippet::PvdVisualization gPvd;
PxMaterial* gRigidMaterial = NULL;
PxDeformableSurfaceMaterial* gSurfaceMaterial = NULL;
PxRigidDynamic* gSphere = NULL;
SurfaceAvbdSnippet::SurfaceBuffers gBuffers;
PxReal gSimTime = 0.0f;
bool gExtensionsInitialized = false;
bool gLivePvd = false;
bool gPause = false;
bool gOneFrame = false;
}

const PxVec4* surfaceRenderPositions()
{
	return gBuffers.positions;
}

bool initPhysics(bool interactive)
{
	gErrorCallback.reset();
	gFoundation = PxCreateFoundation(PX_PHYSICS_VERSION, gAllocator, gErrorCallback);
	if(!gFoundation)
		return false;
	if(!gPvd.init(*gFoundation, interactive && gLivePvd))
		return false;
	gPhysics = PxCreatePhysics(PX_PHYSICS_VERSION, *gFoundation,
		PxTolerancesScale(), true, gPvd.get());
	if(!gPhysics)
		return false;
	gExtensionsInitialized = PxInitExtensions(*gPhysics, gPvd.get());
	const PxU32 numCores = SnippetUtils::getNbPhysicalCores();
	gDispatcher = PxDefaultCpuDispatcherCreate(numCores == 0 ? 0 : numCores - 1);
	PxSceneDesc sceneDesc(gPhysics->getTolerancesScale());
	sceneDesc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	sceneDesc.solverType = PxSolverType::eAVBD;
	sceneDesc.cpuDispatcher = gDispatcher;
	sceneDesc.filterShader = PxDefaultSimulationFilterShader;
	if(!gBuffers.configure(*gFoundation, sceneDesc)) return false;
	gSurfaceAvbdScene = gPhysics->createScene(sceneDesc);
	gRigidMaterial = gPhysics->createMaterial(0.5f, 0.5f, 0.0f);
	if(!gExtensionsInitialized || !gDispatcher || !gSurfaceAvbdScene || !gRigidMaterial)
		return false;
	gPvd.configureScene(*gSurfaceAvbdScene);

	PxRigidStatic* ground = PxCreatePlane(*gPhysics,
		PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *gRigidMaterial);
	if(!ground || !gSurfaceAvbdScene->addActor(*ground))
		return false;
	gSphere = SurfaceAvbdSnippet::createRotatingSphereObstacle(
		*gPhysics, *gSurfaceAvbdScene, *gRigidMaterial);
	if(!gSphere)
		return false;

	gSurfaceAvbdRenderSurface = SurfaceAvbdSnippet::createRotatingSphereSurface(
		*gPhysics, *gSurfaceAvbdScene, gSurfaceAvbdRenderMesh, gSurfaceMaterial, gBuffers);
	gSimTime = 0.0f;
	gPause = false;
	gOneFrame = false;
	return gSurfaceAvbdRenderSurface != NULL && !gErrorCallback.getFatalCount();
}

void stepPhysics(bool)
{
	if(!gSurfaceAvbdScene || !gSurfaceAvbdRenderSurface || (gPause && !gOneFrame))
		return;
	gOneFrame = false;
	const PxReal dt = 1.0f / 60.0f;
	if(gSphere)
		SurfaceAvbdSnippet::updateRotatingSphereTarget(*gSphere, gSimTime);
	if(gPvd.connected() && gSurfaceAvbdRenderMesh && gSurfaceAvbdRenderSurface)
		gPvd.wireMesh(*gSurfaceAvbdScene, *gSurfaceAvbdRenderMesh,
			gBuffers.positions, 0xfff25729);
	PxU32 error = 0;
	if(!gSurfaceAvbdScene->simulate(dt) || !gSurfaceAvbdScene->fetchResults(true, &error) || error ||
		gErrorCallback.getFatalCount() || !gBuffers.read(*gSurfaceAvbdRenderSurface, false))
	{
		gPause = true;
		std::fprintf(stderr, "[AVBD_SURFACE_VISUAL] simulation failed; paused.\n");
		return;
	}
	gSimTime += dt;
}

void cleanupPhysics(bool)
{
	gSphere = NULL;
	gSimTime = 0.0f;
	PX_RELEASE(gSurfaceAvbdRenderSurface);
	PX_RELEASE(gSurfaceAvbdScene);
	PX_RELEASE(gSurfaceAvbdRenderMesh);
	PX_RELEASE(gSurfaceMaterial);
	PX_RELEASE(gRigidMaterial);
	PX_RELEASE(gDispatcher);
	if(gExtensionsInitialized)
	{
		PxCloseExtensions();
		gExtensionsInitialized = false;
	}
	PX_RELEASE(gPhysics);
	gBuffers.release();
	gPvd.release();
	PX_RELEASE(gFoundation);
}

void keyPress(unsigned char key, const PxTransform&)
{
	if(key == 'p' || key == 'P' || key == ' ')
		gPause = !gPause;
	else if(key == 'o' || key == 'O')
	{
		gPause = true;
		gOneFrame = true;
	}
	else if(key == 'r' || key == 'R')
	{
		cleanupPhysics(true);
		initPhysics(true);
	}
}

int snippetMain(int argc, const char*const* argv)
{
	Snippets::DeformableAvbdLaunch launch;
	if(!launch.parse(argc, argv)) return 2;
	argc = int(launch.args.size());
	argv = launch.args.data();
	if(launch.model == Snippets::DeformableAvbdLaunch::Rigid6)
		return JointSurfaceSnippet::runApplication(argc, argv);
	if(!launch.configureParticle3()) return 2;
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	const char* backend = "cuda";
#else
	const char* backend = "cpu";
#endif
	std::printf("[AVBD_SURFACE_ROUTE] model=particle3 stateDof=3 commonStep=budget iterations=4 backend=%s\n", backend);
	if(snippetDeformableSurfaceAvbdHeadlessShouldRun(argc, argv))
		return snippetDeformableSurfaceAvbdHeadlessMain(argc, argv);
#ifdef RENDER_SNIPPET
	for(int i = 1; i < argc; ++i)
		if(!std::strcmp(argv[i], "--pvd"))
			gLivePvd = true;
	if(!gLivePvd)
		std::printf("[AVBD_SURFACE_VISUAL] Use --pvd for live debugger streaming.\n");
	extern int renderLoop();
	return renderLoop();
#else
	if(initPhysics(false))
		for(PxU32 i = 0; i < 300; ++i)
			stepPhysics(false);
	cleanupPhysics(false);
#endif
	return 0;
}
