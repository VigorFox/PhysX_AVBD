// Check the material used by the solve, independently of setter readback.
#include "ProbeChecks.h"
#include "SnippetDeformableVolumeAVBDCommon.h"

static void step(PxScene& scene)
{
    require(scene.simulate(1.f / 60) && scene.fetchResults(true), "volume step");
}

enum class Edit { Unchanged, Live, Detached };

static float expansion(PxPhysics& physics, PxCpuDispatcher& cpu, Edit mode)
{
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.solverType = PxSolverType::eAVBD;
    desc.gravity = PxVec3(0);
    desc.cpuDispatcher = &cpu;
    desc.filterShader = PxDefaultSimulationFilterShader;
    desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
    auto* scene = physics.createScene(desc);
    require(scene, "scene");
    PxDeformableVolumeMesh* mesh = nullptr;
    auto* volume = VolumeAvbdSnippet::createCube(physics, *scene, mesh, PxVec3(0), 1,
        PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
    require(volume, "host cube");
    step(*scene);
    PxDeformableVolumeMaterial* material = nullptr;
    require(volume->getShape()->getDeformableVolumeMaterials(&material, 1) == 1, "material");
    if(mode == Edit::Detached) scene->removeActor(*volume);
    if(mode != Edit::Unchanged) material->setYoungsModulus(2.e3f);
    if(mode == Edit::Detached)
    {
        step(*scene); // The edit is no longer pending when the volume returns.
        require(scene->addActor(*volume), "volume reinsertion");
    }
    auto* p = volume->getSimPositionInvMassBufferD();
    auto* v = volume->getSimVelocityBufferD();
    const PxU32 n = volume->getSimulationMesh()->getNbVertices();
    require(p && v && n == 8, "host buffers");
    // Uniform dilation, with no translation or net torque.
    for(PxU32 i = 0; i < n; ++i)
        v[i] = PxVec4(p[i].getXYZ(), v[i].w);
    volume->markDirty(PxDeformableVolumeDataFlag::eSIM_VELOCITY);
    step(*scene);
    p = volume->getSimPositionInvMassBufferD();
    v = volume->getSimVelocityBufferD();
    float radial = 0;
    for(PxU32 i = 0; i < n; ++i)
    {
        require(p[i].isFinite() && v[i].isFinite(), "nonfinite cube");
        radial += p[i].getXYZ().dot(v[i].getXYZ());
    }
    volume->release();
    mesh->release();
    scene->release();
    return radial / float(n);
}

int main()
{
    try
    {
        PxDefaultAllocator allocator;
        Errors errors;
        auto* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
        require(foundation, "foundation");
        auto* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
        require(physics && PxInitExtensions(*physics, nullptr), "physics");
        auto* cpu = PxDefaultCpuDispatcherCreate(2);
        require(cpu, "dispatcher");
        const float stiff = expansion(*physics, *cpu, Edit::Unchanged);
        const float live = expansion(*physics, *cpu, Edit::Live);
        const float detached = expansion(*physics, *cpu, Edit::Detached);
        std::printf("radial stiff=%g live=%g reinsert=%g\n", stiff, live, detached);
        cpu->release();
        PxCloseExtensions();
        physics->release();
        foundation->release();
        return !errors.count && live > stiff + .05f && PxAbs(live - detached) < .01f ? 0 : 1;
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
