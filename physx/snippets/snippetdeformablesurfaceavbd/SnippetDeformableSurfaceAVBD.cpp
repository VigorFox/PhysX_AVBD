#include "PxPhysicsAPI.h"
#include "../snippetcommon/SnippetAvbdPvd.h"
#include "SnippetDeformableSurfaceAVBD.h"
#include "SnippetDeformableSurfaceAVBDCommon.h"
#include "SnippetDeformableSurfaceAVBDHeadless.h"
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
Snippets::AvbdPvdVisualization gPvd;
PxMaterial* gRigidMaterial = NULL;
PxDeformableSurfaceMaterial* gSurfaceMaterial = NULL;
PxRigidDynamic* gSphere = NULL;
SurfaceAvbdSnippet::SurfaceBuffers gBuffers;
PxReal gSimTime = 0.0f;
bool gExtensionsInitialized = false;
bool gLivePvd = false;
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
bool gRotatingSphere = true;
#else
bool gRotatingSphere = false;
#endif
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
	gRigidMaterial = gRotatingSphere ? gPhysics->createMaterial(0.5f, 0.5f, 0.0f)
		: gPhysics->createMaterial(0.7f, 0.6f, 0.0f);
	if(!gExtensionsInitialized || !gDispatcher || !gSurfaceAvbdScene || !gRigidMaterial)
		return false;
	gPvd.configureScene(*gSurfaceAvbdScene);

	PxRigidStatic* ground = PxCreatePlane(*gPhysics,
		PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *gRigidMaterial);
	if(!ground || !gSurfaceAvbdScene->addActor(*ground))
		return false;
	if(gRotatingSphere)
	{
		gSphere = SurfaceAvbdSnippet::createRotatingSphereObstacle(
			*gPhysics, *gSurfaceAvbdScene, *gRigidMaterial);
		if(!gSphere)
			return false;
		gSurfaceAvbdRenderSurface = SurfaceAvbdSnippet::createRotatingSphereSurface(
			*gPhysics, *gSurfaceAvbdScene, gSurfaceAvbdRenderMesh, gSurfaceMaterial, gBuffers);
	}
	else
	{
		PxRigidStatic* box = PxCreateStatic(*gPhysics, PxTransform(PxVec3(0, 1, 0)),
			PxBoxGeometry(1.15f, 1, 1.15f), *gRigidMaterial);
		if(!box || !gSurfaceAvbdScene->addActor(*box))
			return false;
		gSurfaceAvbdRenderSurface = SurfaceAvbdSnippet::createDrapedSurface(
			*gPhysics, *gSurfaceAvbdScene, gSurfaceAvbdRenderMesh, gSurfaceMaterial,
			0.2f, SurfaceAvbdSnippet::kReferenceDrapeGrid);
		if(!gSurfaceAvbdRenderSurface ||
			!gBuffers.bind(*gSurfaceAvbdRenderSurface, gSurfaceAvbdRenderMesh->getNbVertices()))
			return false;
	}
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
	if(!launch.configureParticle3()) return 2;
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	const char* backend = "cuda";
#else
	const char* backend = "cpu";
#endif
	std::printf("[AVBD_SURFACE_ROUTE] model=particle3 stateDof=3 commonStep=budget iterations=%u backend=%s\n", launch.iterations, backend);
	if(snippetDeformableSurfaceAvbdHeadlessShouldRun(argc, argv))
		return snippetDeformableSurfaceAvbdHeadlessMain(argc, argv);
	for(int i = 1; i < argc; ++i)
	{
		if(!std::strcmp(argv[i], "--pvd"))
			gLivePvd = true;
		else if(!std::strcmp(argv[i], "--rotating-sphere"))
			gRotatingSphere = true;
	}
#ifdef RENDER_SNIPPET
	if(!gLivePvd)
		std::printf("[AVBD_SURFACE_VISUAL] Use --pvd for live debugger streaming.\n");
	extern int renderLoop(bool rotatingSphere);
	return renderLoop(gRotatingSphere);
#else
	const bool initialized = initPhysics(false);
	for(PxU32 i = 0; initialized && !gPause && i < 300; ++i)
		stepPhysics(false);
	const bool passed = initialized && !gPause && !gErrorCallback.getFatalCount();
	cleanupPhysics(false);
	return passed ? 0 : 1;
#endif
}
