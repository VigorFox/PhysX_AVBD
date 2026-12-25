// Checked mixed-SDK regression. No render loop, PVD or network access.
#include "PxPhysicsAPI.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "cooking/PxCooking.h"
#include <atomic>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace physx;

#define CHECK(expr) do { if(!(expr)) { std::printf("FAIL line %d: %s\n", __LINE__, #expr); std::exit(1); } } while(0)

struct Errors : PxErrorCallback
{
    std::atomic<int> invalid{0}, unexpected{0};
    void reportError(PxErrorCode::Enum e, const char* msg, const char*, int) override
    {
        std::printf("PhysX %d %s\n", int(e), msg);
        if(e == PxErrorCode::eINVALID_OPERATION) ++invalid;
        else if(e != PxErrorCode::eDEBUG_INFO && e != PxErrorCode::eDEBUG_WARNING) ++unexpected;
    }
};

static void reject(PxScene& scene, PxActor& actor, Errors& errors)
{
    const int before = errors.invalid;
    CHECK(!scene.addActor(actor));
    CHECK(!actor.getScene() && errors.invalid == before + 1);
}

static void releaseMirror(PxVec4*& p, PxCudaContextManager* manager)
{
    if(manager) { PX_EXT_PINNED_MEMORY_FREE(*manager, p); }
    else { PX_FREE(p); }
}

static void verify(PxVec4* src, PxVec4* expected, PxU32 n, PxCudaContextManager* manager)
{
    CHECK(src && expected && n);
    const size_t bytes = n * sizeof(PxVec4);
    if(!manager)
    {
        CHECK(std::memcmp(src, expected, bytes) == 0);
        return;
    }
    PxArray<PxVec4> host;
    host.resize(n);
    PxScopedCudaLock lock(*manager);
    CHECK(!manager->getCudaContext()->memcpyDtoH(host.begin(), reinterpret_cast<CUdeviceptr>(src), bytes));
    CHECK(std::memcmp(host.begin(), expected, bytes) == 0);
}

static PxDeformableVolumeMesh* cube(PxPhysics& physics, bool device)
{
    PxArray<PxVec3> vertices;
    for(PxU32 i=0; i<8; ++i)
        vertices.pushBack(PxVec3((i&1)?1.f:-1.f, (i&2)?6.f:4.f, (i&4)?1.f:-1.f));
    PxArray<PxU32> indices;
    for(PxU32 id : {0,1,2,4, 1,3,2,7, 1,4,5,7, 2,4,6,7, 1,2,4,7}) indices.pushBack(id);
    PxTetrahedronMeshDesc td(vertices, indices);
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData = device;
    return PxCreateDeformableVolumeMesh(params, td, td, PxDeformableVolumeSimulationDataDesc(), physics.getPhysicsInsertionCallback());
}

static void run(PxPhysics& physics, PxScene& cpu, PxScene& gpu, PxCudaContextManager* manager, Errors& errors)
{
    auto* volume = manager ? physics.createDeformableVolume(*manager) : physics.createDeformableVolume();
    auto* sheet = manager ? physics.createDeformableSurface(*manager) : physics.createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
    CHECK(volume && sheet && volume->getCudaContextManager() == manager && sheet->getCudaContextManager() == manager);
    auto* mesh = cube(physics, manager != nullptr);
    auto* mat = physics.createDeformableVolumeMaterial(2.e4f, .3f, 0.f, 0.f);
    CHECK(mesh && mat);
    mat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
    // The same geometry without a device midphase used to crash on first upload.
    if(manager)
    {
        auto* cpuMesh = cube(physics, false);
        auto* invalid = physics.createDeformableVolume(*manager);
        CHECK(cpuMesh && invalid);
        auto* raw = physics.createShape(PxTetrahedronMeshGeometry(cpuMesh->getCollisionMesh()), &mat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
        CHECK(raw && invalid->attachShape(*raw));
        CHECK(invalid->attachSimulationMesh(*cpuMesh->getSimulationMesh(), *cpuMesh->getDeformableVolumeAuxData()));
        reject(gpu, *invalid, errors);
        raw->release();
        invalid->release();
        cpuMesh->release();
    }
    auto* shape = physics.createShape(PxTetrahedronMeshGeometry(mesh->getCollisionMesh()), &mat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
    CHECK(shape && volume->attachShape(*shape) && volume->attachSimulationMesh(*mesh->getSimulationMesh(), *mesh->getDeformableVolumeAuxData()));
    shape->release();
    PxVec4 *p=nullptr, *v=nullptr, *r=nullptr, *c=nullptr;
    PxDeformableVolumeExt::allocateAndInitializeHostMirror(*volume, manager, p, v, c, r);
    PxDeformableVolumeExt::updateMass(*volume, 100, 50, p);
    PxDeformableVolumeExt::copyToDevice(*volume, PxDeformableVolumeDataFlag::eALL, p, v, c, r);
    const PxU32 n = mesh->getSimulationMesh()->getNbVertices();
    const PxU32 nc = mesh->getCollisionMesh()->getNbVertices();
    verify(volume->getPositionInvMassBufferD(), c, nc, manager);
    verify(volume->getRestPositionBufferD(), r, nc, manager);
    CUstream stream = nullptr;
    if(manager)
    {
        PxScopedCudaLock lock(*manager);
        CHECK(!manager->getCudaContext()->streamCreate(&stream, 1));
    }
    for(PxU32 i=0; i<n; ++i) v[i].x = .25f;
    PxDeformableVolumeExt::copyToDevice(*volume, PxDeformableVolumeDataFlag::eSIM_VELOCITY, nullptr, v, nullptr, nullptr, stream);
    if(manager)
    {
        PxScopedCudaLock lock(*manager);
        CHECK(!manager->getCudaContext()->streamSynchronize(stream));
    }
    verify(volume->getSimVelocityBufferD(), v, n, manager);
    verify(volume->getSimPositionInvMassBufferD(), p, n, manager);
    for(auto* ptr : {p,v,r,c}) releaseMirror(ptr, manager);
    const PxVec3 vertices[] = { PxVec3(10,4,0), PxVec3(11,4,0), PxVec3(10,5,0), PxVec3(11,5,0) };
    const PxU32 indices[] = {0,1,2, 2,1,3};
    PxTriangleMeshDesc td;
    td.points.data = vertices; td.points.count = 4; td.points.stride = sizeof(PxVec3);
    td.triangles.data = indices; td.triangles.count = 2; td.triangles.stride = 3*sizeof(PxU32);
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData = true;
    params.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* clothMesh = PxCreateTriangleMesh(params, td, physics.getPhysicsInsertionCallback());
    auto* clothMat = physics.createDeformableSurfaceMaterial(2.e4f, .3f, .2f, .04f, 0.f, 0.f, 0.f);
    CHECK(clothMesh && clothMat);
    shape = physics.createShape(PxTriangleMeshGeometry(clothMesh), &clothMat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
    CHECK(shape && sheet->attachShape(*shape));
    shape->release();
    p = v = r = nullptr;
    const PxU32 nv = PxDeformableSurfaceExt::allocateAndInitializeHostMirror(*sheet, nullptr, nullptr, nullptr, 1, PxTransform(PxIdentity), manager, p, v, r);
    CHECK(nv == 4 && p && v && r);
    PxDeformableSurfaceExt::copyToDevice(*sheet, PxDeformableSurfaceDataFlag::eALL, nv, p, v, r);
    for(PxU32 i=0; i<nv; ++i) v[i].x = .25f;
    PxDeformableSurfaceExt::copyToDevice(*sheet, PxDeformableSurfaceDataFlag::eVELOCITY, nv, nullptr, v, nullptr, stream);
    if(manager)
    {
        PxScopedCudaLock lock(*manager);
        CHECK(!manager->getCudaContext()->streamSynchronize(stream));
        CHECK(!manager->getCudaContext()->streamDestroy(stream));
    }
    verify(manager ? sheet->getPositionInvMassBufferD() : sheet->getPositionInvMassBufferH(), p, nv, manager);
    verify(manager ? sheet->getVelocityBufferD() : sheet->getVelocityBufferH(), v, nv, manager);
    verify(manager ? sheet->getRestPositionBufferD() : sheet->getRestPositionBufferH(), r, nv, manager);
    for(auto* ptr : {p,v,r}) releaseMirror(ptr, manager);
    std::printf("PASS %s mirror roundtrip and velocity-only update\n", manager ? "device" : "host");
    reject(manager ? cpu : gpu, *volume, errors);
    reject(manager ? cpu : gpu, *sheet, errors);
    if(manager && gpu.getSolverType()!=PxSolverType::eAVBD)
    {
        // Existing GPU FEM control. AVBD volume dynamics on CUDA is outside this test.
        volume->setSolverIterationCounts(4,1);
        sheet->setSolverIterationCounts(4,1);
        volume->setLinearDamping(0);
        sheet->setLinearDamping(0);
        volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
        sheet->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
        CHECK(gpu.addActor(*volume) && gpu.addActor(*sheet));
        const auto x = [manager](const PxVec4* src) {
            PxVec4 result;
            PxScopedCudaLock lock(*manager);
            CHECK(!manager->getCudaContext()->memcpyDtoH(&result, reinterpret_cast<CUdeviceptr>(src), sizeof(result)));
            return result.x;
        };
        const float a=x(volume->getSimPositionInvMassBufferD()), b=x(sheet->getPositionInvMassBufferD());
        for(int step=0; step<8; ++step) CHECK(gpu.simulate(1.f/60) && gpu.fetchResults(true));
        const float dx=x(volume->getSimPositionInvMassBufferD())-a, du=x(sheet->getPositionInvMassBufferD())-b;
        std::printf("GPU control dx=%f du=%f\n",dx,du);
        CHECK(dx > .025f && dx < .04f && du > .025f && du < .04f);
        gpu.removeActor(*sheet);
        gpu.removeActor(*volume);
    }
    if(!manager)
    {
        volume->setLinearDamping(0);
        sheet->setLinearDamping(0);
        volume->setSolverIterationCounts(4,1);
        sheet->setSolverIterationCounts(4,1);
        volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
        sheet->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
        for(int round=0; round<3; ++round)
        {
            CHECK(cpu.addActor(*volume) && cpu.addActor(*sheet));
            const float x = volume->getSimPositionInvMassBufferD()[0].x, u = sheet->getPositionInvMassBufferH()[0].x;
            for(int step=0; step<8; ++step) CHECK(cpu.simulate(1.f/60) && cpu.fetchResults(true));
            const float dx = volume->getSimPositionInvMassBufferD()[0].x - x, du = sheet->getPositionInvMassBufferH()[0].x - u;
            std::printf("host cycle %d dx=%f du=%f\n", round, dx, du);
            CHECK(dx > .025f && dx < .04f && du > .025f && du < .04f);
            cpu.removeActor(*volume);
            cpu.removeActor(*sheet);
            CHECK(!volume->getScene() && !sheet->getScene());
        }
    }
    sheet->release(); clothMesh->release(); clothMat->release();
    volume->release(); mesh->release(); mat->release();
}

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    PxDefaultAllocator alloc;
    Errors errors;
    auto* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
    PxCudaContextManagerDesc cudaDesc;
    auto* manager = PxCreateCudaContextManager(*foundation, cudaDesc);
    CHECK(manager && manager->contextIsValid());
    auto* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
    CHECK(physics && PxInitExtensions(*physics,nullptr));
    auto* dispatcher = PxDefaultCpuDispatcherCreate(argc>1 ? std::atoi(argv[1]) : 4);
    PxSceneDesc desc(physics->getTolerancesScale());
    desc.cpuDispatcher = dispatcher;
    desc.cudaContextManager = manager;
    desc.solverType = PxSolverType::eAVBD;
    desc.filterShader = PxDefaultSimulationFilterShader;
    desc.gravity = PxVec3(0.f);
    auto* cpu = physics->createScene(desc);
    desc.broadPhaseType = PxBroadPhaseType::eGPU;
    desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
    if(argc>2 && !std::strcmp(argv[2],"tgs")) desc.solverType=PxSolverType::eTGS;
    if(argc>2 && !std::strcmp(argv[2],"pgs")) desc.solverType=PxSolverType::ePGS;
    auto* gpu = physics->createScene(desc);
    CHECK(cpu && gpu && cpu->getCudaContextManager() == manager && gpu->getCudaContextManager() == manager);
    run(*physics, *cpu, *gpu, manager, errors);
    run(*physics, *cpu, *gpu, nullptr, errors);
    gpu->release(); cpu->release(); dispatcher->release();
    PxCloseExtensions(); physics->release(); manager->release(); foundation->release();
    CHECK(errors.invalid == 5 && errors.unexpected == 0);
    std::puts("PASS host/device ownership and scene re-entry");
    return 0;
}
