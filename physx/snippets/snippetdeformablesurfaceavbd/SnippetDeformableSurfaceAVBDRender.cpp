#ifdef RENDER_SNIPPET

#include "SnippetDeformableSurfaceAVBD.h"
#include "../snippetrender/SnippetCamera.h"
#include "../snippetrender/SnippetRender.h"

#include <cstdio>
#include <cstdlib>

using namespace physx;

namespace
{
Snippets::Camera* gCamera = NULL;
PxU32 gFrameCount = 0;
PxU32 gFrameLimit = 0;

void renderCallback()
{
	// Present the authored pose before the first synchronous simulate/fetch.
	// A visual frame limit counts simulation steps in addition to this pose.
	if(gFrameLimit && gFrameCount > gFrameLimit)
	{
		glutLeaveMainLoop();
		return;
	}
	if(gFrameCount)
		stepPhysics(true);
	Snippets::startRender(gCamera);
	if(gSurfaceAvbdScene)
	{
		const PxVec3 dynColor(1.0f, 0.5f, 0.25f);
		const PxActorTypeFlags types = PxActorTypeFlag::eRIGID_DYNAMIC |
			PxActorTypeFlag::eRIGID_STATIC;
		const PxU32 count = gSurfaceAvbdScene->getNbActors(types);
		if(count)
		{
			PxArray<PxRigidActor*> actors(count);
			gSurfaceAvbdScene->getActors(types,
				reinterpret_cast<PxActor**>(actors.begin()), count);
			Snippets::renderActors(actors.begin(), count, true, dynColor);
		}
	}
	if(gSurfaceAvbdRenderSurface && gSurfaceAvbdRenderMesh)
	{
		const PxVec3 clothColor(0.6f * 0.75f, 0.8f * 0.75f, 1.0f * 0.75f);
		const bool indices16 = gSurfaceAvbdRenderMesh->getTriangleMeshFlags().isSet(
			PxTriangleMeshFlag::e16_BIT_INDICES);
		const PxVec4* posInvMass = surfaceRenderPositions();
		const PxU32 nbVerts = gSurfaceAvbdRenderMesh->getNbVertices();
		const PxU32 nbTris = gSurfaceAvbdRenderMesh->getNbTriangles();
		const void* tris = gSurfaceAvbdRenderMesh->getTriangles();
		Snippets::renderMesh(nbVerts, posInvMass, nbTris, tris, indices16,
			clothColor, NULL, false, true);
		Snippets::renderMesh(nbVerts, posInvMass, nbTris, tris, indices16,
			clothColor, NULL, true, true);
	}
	Snippets::showFPS();
	Snippets::finishRender();
	if(gFrameCount == 0 && gSurfaceAvbdRenderMesh)
	{
		std::printf("[AVBD_SURFACE_VISUAL] First frame presented: %u vertices, %u triangles.\n",
			gSurfaceAvbdRenderMesh->getNbVertices(), gSurfaceAvbdRenderMesh->getNbTriangles());
		std::fflush(stdout);
	}
	++gFrameCount;
}

void exitCallback()
{
	delete gCamera;
	gCamera = NULL;
	cleanupPhysics(true);
}
}

int renderLoop(bool rotatingSphere)
{
	if(!initPhysics(true))
	{
		cleanupPhysics(true);
		return 1;
	}
	gCamera = rotatingSphere
		? new Snippets::Camera(PxVec3(15.0f, 10.0f, 15.0f), PxVec3(-0.6f, -0.2f, -0.6f))
		: new Snippets::Camera(PxVec3(7.5f, 5.5f, 8.0f), PxVec3(-0.62f, -0.28f, -0.73f));
	gFrameCount = 0;
	const char* frameLimit = std::getenv("PHYSX_AVBD_VISUAL_MAX_FRAMES");
	gFrameLimit = frameLimit ? PxU32(std::strtoul(frameLimit, NULL, 10)) : 0;
	Snippets::setupDefault("PhysX Snippet Deformable Surface AVBD",
		gCamera, keyPress, renderCallback, exitCallback);
	Snippets::initFPS();
	glutMainLoop();
	return 0;
}

#endif
