// A static contact in one disconnected patch must not freeze the other patch.
#include "ProbeChecks.h"

int main() {

  try {
    PxDefaultAllocator allocator;
    Errors errors;
    auto *foundation =
        PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
    require(foundation, "foundation");
    auto *physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation,
                                    PxTolerancesScale(), false, nullptr);
    require(physics && PxInitExtensions(*physics, nullptr), "physics");
    auto *dispatcher = PxDefaultCpuDispatcherCreate(4);
    PxSceneDesc sceneDesc(physics->getTolerancesScale());
    sceneDesc.gravity = PxVec3(0, -9.81f, 0);
    sceneDesc.cpuDispatcher = dispatcher;
    sceneDesc.filterShader = PxDefaultSimulationFilterShader;
    sceneDesc.solverType = PxSolverType::eAVBD;

    sceneDesc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
    auto *scene = physics->createScene(sceneDesc);
    require(scene, "scene");
    auto *rigidMaterial = physics->createMaterial(0, 0, 0);
    auto *ground = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *rigidMaterial);
    require(ground && scene->addActor(*ground), "ground");
    // The 20 cm edges match the cloth fixture. A small fixed self-query
    // horizon must not cap free fall merely because another patch is grounded.
    const PxVec3 vertices[] = {PxVec3(0, .001f, 0), PxVec3(.2f, .001f, 0),
                               PxVec3(0, .001f, .2f), PxVec3(5, 3, 0),
                               PxVec3(5.2f, 3, 0),   PxVec3(5, 3, .2f)};
    const PxU32 triangles[] = {0, 2, 1, 3, 5, 4};
    PxTriangleMeshDesc desc;
    desc.points.count = 6;
    desc.points.stride = sizeof(PxVec3);
    desc.points.data = vertices;
    desc.triangles.count = 2;
    desc.triangles.stride = 3 * sizeof(PxU32);
    desc.triangles.data = triangles;
    PxCookingParams params(physics->getTolerancesScale());
    params.buildGPUData = false;
    params.buildTriangleAdjacencies = true;
    auto *mesh = PxCreateTriangleMesh(params, desc,
                                      physics->getPhysicsInsertionCallback());
    require(mesh && mesh->getNbVertices() == 6, "mesh");
    auto *material =
        physics->createDeformableSurfaceMaterial(2e4f, .3f, 0, .02f, .2f);
    auto *surface =
        physics->createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
    require(material && surface, "surface");
    PxDeformableSurfaceMaterial *materials[] = {material};
    auto *shape =
        physics->createShape(PxTriangleMeshGeometry(mesh), materials, 1, true);
    require(shape && surface->attachShape(*shape), "shape");
    shape->release();
    auto *positions = surface->getPositionInvMassBufferH();
    auto *velocities = surface->getVelocityBufferH();
    auto *rest = surface->getRestPositionBufferH();
    require(positions && velocities && rest, "buffers");
    for (PxU32 i = 0; i < 6; ++i) {
      positions[i] = PxVec4(mesh->getVertices()[i], 1);
      velocities[i] = PxVec4(0.0f);
      rest[i] = PxVec4(mesh->getVertices()[i], 0);
    }
    surface->setLinearDamping(0);
    surface->setSolverIterationCounts(12);
    surface->setDeformableBodyFlag(
        PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
    surface->markDirty(PxDeformableSurfaceDataFlag::eALL);
    require(scene->addActor(*surface), "add surface");
    const int frames = 30;
    const float dt = 1.f / 60;
    bool finite = true;
    float minY = 100;
    for (int f = 0; f < frames; ++f) {
      scene->simulate(dt);
      require(scene->fetchResults(true), "fetch");
      for (PxU32 i = 0; i < 6; ++i) {
        finite &= positions[i].isFinite() && velocities[i].isFinite();
        minY = PxMin(minY, positions[i].y);
      }
    }
    float freeY = 0, speed = 0;
    PxU32 count = 0;
    for (PxU32 i = 0; i < 6; ++i)
      if (mesh->getVertices()[i].x > 4) {
        freeY += positions[i].y;
        speed += velocities[i].y;
        ++count;
      }
    require(count == 3, "free vertices");
    freeY /= float(count);
    speed /= float(count);
    const float expectedY = 3 - 9.81f * dt * dt * frames * (frames + 1) * .5f;
    const float expectedSpeed = -9.81f * dt * frames;
    const bool pass = count == 3 && finite && errors.count == 0 &&
                      minY >= -1e-5f && PxAbs(freeY - expectedY) < .02f &&
                      PxAbs(speed - expectedSpeed) < .05f;
    std::printf("SURFACE_CONTACT_MOTION freeY=%.9g expectedY=%.9g speed=%.9g "
                "expectedSpeed=%.9g minY=%.9g errors=%u result=%s\n",
                freeY, expectedY, speed, expectedSpeed, minY, errors.count.load(),
                pass ? "PASS" : "FAIL");
    surface->release();
    material->release();
    mesh->release();
    ground->release();
    rigidMaterial->release();
    scene->release();
    dispatcher->release();
    PxCloseExtensions();
    physics->release();
    foundation->release();
    return pass ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "SURFACE_CONTACT_MOTION error=%s\n", e.what());
    return 2;
  }
}
