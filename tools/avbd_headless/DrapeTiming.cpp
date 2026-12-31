// Same authored mass and box for the reference grid and the denser box case.
// Only simulate/fetch is timed. The main static-box gate checks triangle overlap.
#include "ProbeChecks.h"
#include "SnippetDeformableSurfaceAVBDCommon.h"
#include <chrono>
#include <cstring>

int main(int argc, char** argv)
{
    using namespace SurfaceAvbdSnippet;
    if(argc != 2 || (std::strcmp(argv[1], "25") && std::strcmp(argv[1], "50"))) return 2;
    const DrapeGrid grid = !std::strcmp(argv[1], "25") ? kReferenceDrapeGrid : kDrapeGrid;
    PxDefaultAllocator allocator;
    Errors errors;
    PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
    if(!foundation) return 2;
    PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), true);
    if(!physics || !PxInitExtensions(*physics, nullptr)) return 2;
    PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(4);
    PxSceneDesc desc(physics->getTolerancesScale());
    desc.gravity = PxVec3(0, -9.81f, 0);
    desc.solverType = PxSolverType::eAVBD;
    desc.cpuDispatcher = dispatcher;
    desc.filterShader = PxDefaultSimulationFilterShader;
    PxScene* scene = physics->createScene(desc);
    PxMaterial* rigid = physics->createMaterial(.7f, .6f, 0);
    if(!scene || !rigid) return 2;
    PxRigidStatic* ground = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *rigid);
    PxRigidStatic* box = PxCreateStatic(*physics, PxTransform(PxVec3(0, 1, 0)),
                                        PxBoxGeometry(1.15f, 1, 1.15f), *rigid);
    if(!ground || !box || !scene->addActor(*ground) || !scene->addActor(*box)) return 2;
    PxTriangleMesh* mesh = nullptr;
    PxDeformableSurfaceMaterial* material = nullptr;
    PxDeformableSurface* sheet = createDrapedSurface(*physics, *scene, mesh, material, .2f, grid);
    if(!sheet || !mesh || mesh->getNbVertices() != grid.width * grid.height) return 2;
    sheet->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
    sheet->setSolverIterationCounts(12);
    using Clock = std::chrono::steady_clock;
    double total = 0, contact = 0;
    unsigned completed = 0, topFrames = 0, sleeping = 0;
    float minHeight = PX_MAX_F32;
    bool valid = true;
    for(unsigned frame = 1; frame <= 100 && valid; ++frame)
    {
        const auto start = Clock::now();
        if(!scene->simulate(1.f/60) || !scene->fetchResults(true)) break;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        total += ms;
        if(frame >= 60) contact += ms;
        ++completed;
        sleeping += sheet->isSleeping() ? 1u : 0u;
        bool supported = false;
        const PxVec4* p = sheet->getPositionInvMassBufferH();
        const PxVec4* v = sheet->getVelocityBufferH();
        for(PxU32 i = 0; i < mesh->getNbVertices(); ++i)
        {
            valid &= p[i].isFinite() && v[i].isFinite() && p[i].y > -.01f;
            minHeight = PxMin(p[i].y, minHeight);
            if(PxAbs(p[i].x) < 1.14f && PxAbs(p[i].z) < 1.14f)
            {
                valid &= p[i].y > 1.99f;
                supported |= p[i].y < 2.15f;
            }
        }
        if(frame >= 60 && supported) ++topFrames;
    }
    const PxU32 nodes = mesh->getNbVertices();
    sheet->release();
    box->release();
    ground->release();
    scene->release();
    mesh->release();
    material->release();
    rigid->release();
    dispatcher->release();
    PxCloseExtensions();
    physics->release();
    foundation->release();
    const bool ok = valid && !errors.count && completed == 100 && topFrames == 41 &&
                    !sleeping && minHeight < 1.5f;
    std::printf("nodes=%u frames=%u topFrames=%u sleeping=%u minY=%g errors=%u valid=%u\n",
                nodes, completed, topFrames, sleeping, double(minHeight), errors.count.load(), unsigned(ok));
    if(ok) std::printf("meanMs=%.6f frames60to100Ms=%.6f\n", total / 100, contact / 41);
    return ok ? 0 : 1;
}
