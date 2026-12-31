// Public CPU fixtures. Each control uses fresh scene state and an identical mesh.
#include "ProbeChecks.h"
#include <cstring>

namespace {
struct Sheet
{
    PxTriangleMesh* mesh = nullptr;
    PxDeformableSurfaceMaterial* material = nullptr;
    PxDeformableSurface* body = nullptr;
    PxRigidStatic* plane = nullptr;
    PxMaterial* floorMaterial = nullptr;
    PxScene* scene = nullptr;
    std::vector<PxVec3> rest;

    ~Sheet()
    {
        PX_RELEASE(body);
        PX_RELEASE(plane);
        PX_RELEASE(scene);
        PX_RELEASE(mesh);
        PX_RELEASE(material);
        PX_RELEASE(floorMaterial);
    }

    bool create(PxPhysics& physics, PxCpuDispatcher& cpu, float separation, float friction)
    {
        const bool twoTriangles = separation > 0;
        PxSceneDesc desc(physics.getTolerancesScale());
        desc.cpuDispatcher = &cpu;
        desc.filterShader = PxDefaultSimulationFilterShader;
        desc.solverType = PxSolverType::eAVBD;
        desc.gravity = PxVec3(0, -9.81f, 0);
        desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
        scene = physics.createScene(desc);
        if(!scene) return false;

        std::vector<PxU32> indices;
        if(twoTriangles)
        {
            for(float h : {0.f, separation})
            {
                rest.emplace_back(-1.f, h, -1.f);
                rest.emplace_back(0.f, h, 1.f);
                rest.emplace_back(1.f, h, -1.f);
            }
            indices = {0, 1, 2, 3, 4, 5};
        }
        else
        {
            floorMaterial = physics.createMaterial(0, 0, 0);
            if(!floorMaterial) return false;
            plane = PxCreatePlane(physics, PxPlane(0, 1, 0, 0), *floorMaterial);
            if(!plane || !scene->addActor(*plane)) return false;
            for(PxU32 z = 0; z < 6; ++z)
                for(PxU32 x = 0; x < 6; ++x)
                {
                    rest.emplace_back((x-2.5f)*.35f, .015f, (z-2.5f)*.35f);
                    if(x == 5 || z == 5) continue;
                    const PxU32 a = 6*z+x;
                    indices.insert(indices.end(), {a,a+6,a+1, a+6,a+7,a+1});
                }
        }
        PxTriangleMeshDesc geometry;
        geometry.points.count = PxU32(rest.size());
        geometry.points.stride = sizeof(PxVec3);
        geometry.points.data = rest.data();
        geometry.triangles.count = PxU32(indices.size()/3);
        geometry.triangles.stride = 3*sizeof(PxU32);
        geometry.triangles.data = indices.data();
        PxCookingParams cooking(physics.getTolerancesScale());
        cooking.buildTriangleAdjacencies = true;
        cooking.buildGPUData = false;
        mesh = PxCreateTriangleMesh(cooking, geometry, physics.getPhysicsInsertionCallback());
        if(!mesh || mesh->getNbVertices() != rest.size()) return false;
        material = physics.createDeformableSurfaceMaterial(1.e6f, .3f, friction, .02f, .2f);
        body = physics.createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
        if(!material || !body) return false;
        PxShape* shape = physics.createShape(PxTriangleMeshGeometry(mesh), &material, 1, true,
            PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
        if(!shape) return false;
        const bool attached = body->attachShape(*shape);
        shape->release();
        if(!attached) return false;

        body->setLinearDamping(twoTriangles ? .08f : 0.f);
        body->setSolverIterationCounts(twoTriangles ? 8 : 32);
        body->setSettlingDamping(0);
        body->setSettlingThreshold(0);
        if(twoTriangles) body->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
        // Cooking may reorder vertices. The lower triangle is identified by height.
        rest.assign(mesh->getVertices(), mesh->getVertices()+mesh->getNbVertices());
        return true;
    }

    bool start(float speed, bool self, float filter = 0, bool movingPair = false)
    {
        auto* p = body->getPositionInvMassBufferH();
        auto* v = body->getVelocityBufferH();
        auto* r = body->getRestPositionBufferH();
        if(!p || !v || !r) return false;
        body->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, !self);
        body->setSelfCollisionFilterDistance(filter);
        for(PxU32 i = 0; i < rest.size(); ++i)
        {
            const bool pinned = !plane && !movingPair && rest[i].y == 0;
            p[i] = PxVec4(rest[i], pinned ? 0.f : 1.f);
            r[i] = PxVec4(rest[i], 0.f);
            v[i] = plane ? PxVec4(speed,0,0,0) : PxVec4(0,pinned ? 0.f : -speed,0,0);
            if(movingPair) v[i] = PxVec4(12.f,rest[i].y == 0 ? speed : -speed,0,0);
        }
        body->markDirty(PxDeformableSurfaceDataFlag::eALL);
        return scene->addActor(*body);
    }

    bool step()
    {
        scene->simulate(1.f/60);
        if(!scene->fetchResults(true)) return false;
        for(PxU32 i = 0; i < rest.size(); ++i)
            if(!body->getPositionInvMassBufferH()[i].isFinite() ||
               !body->getVelocityBufferH()[i].isFinite()) return false;
        return true;
    }
};

bool crossing(PxPhysics& physics, PxCpuDispatcher& cpu, bool fast)
{
    const float h = fast ? .2f : .04f;
    const float speed = fast ? 30.f : .5f;
    // Two separate disabled controls rule out wrong input, gravity and a frozen actor.
    for(unsigned lane = 0; lane < (fast ? 2u : 3u); ++lane)
    {
        Sheet s;
        if(!s.create(physics, cpu, h, .08f) || !s.start(speed, lane != 0, lane == 2 ? .1f : 0.f))
            return false;
        float lowest = h;
        for(unsigned frame = 1; frame <= (fast ? 2u : 24u); ++frame)
        {
            if(!s.step()) return false;
            const auto* p = s.body->getPositionInvMassBufferH();
            for(PxU32 i = 0; i < s.rest.size(); ++i)
            {
                if(s.rest[i].y == 0)
                {
                    if((p[i].getXYZ()-s.rest[i]).magnitude() > 1.e-5f) return false;
                }
                else lowest = PxMin(lowest,p[i].y);
            }
        }
        std::printf("speed=%g self=%u filter=%g minHeight=%g\n", speed, lane!=0, lane==2?.1:0., lowest);
        if(lane == 1 ? lowest < -1.e-4f : lowest >= -.05f) return false;
    }
    return true;
}

// Neither triangle can cross the original gap alone. Their common
// tangential motion should survive the equal and opposite normal response.
bool approaching(PxPhysics& physics, PxCpuDispatcher& cpu)
{
    for(bool self : {false,true})
    {
        Sheet s;
        if(!s.create(physics,cpu,.2f,0) || !s.start(9.f,self,0,true) || !s.step())return false;
        const auto* p=s.body->getPositionInvMassBufferH();
        float top=PX_MAX_F32,bottom=-PX_MAX_F32,dx=0;
        for(PxU32 i=0;i<s.rest.size();++i)
        {
            if(s.rest[i].y>0)top=PxMin(top,p[i].y);
            else bottom=PxMax(bottom,p[i].y);
            dx+=p[i].x-s.rest[i].x;
        }
        dx/=float(s.rest.size());
        std::printf("movingPair self=%u gap=%g centerDx=%g\n",unsigned(self),top-bottom,dx);
        if(PxAbs(dx-.2f)>1.e-5f)return false;
        if(self ? top-bottom < -1.e-4f : top-bottom >= -.05f)return false;
    }
    return true;
}

enum class Edit { Fresh, Reinsert, Live };
bool slide(PxPhysics& physics, PxCpuDispatcher& cpu, Edit edit)
{
    float distance[2] = {};
    Sheet s;
    for(unsigned lane = 0; lane < 2; ++lane)
    {
        Sheet fresh;
        Sheet& sample = edit == Edit::Reinsert ? s : fresh;
        const float mu = lane ? 2.f : 0.f;
        if(lane && edit == Edit::Reinsert)
        {
            sample.scene->removeActor(*sample.body);
            sample.material->setDynamicFriction(mu);
            // Consume the material event while detached to isolate insertion.
            sample.scene->simulate(1.f/60);
            if(!sample.scene->fetchResults(true)) return false;
        }
        else if(!sample.create(physics,cpu,0,edit == Edit::Live ? 0.f : mu)) return false;
        if(!sample.start(.5f,false)) return false;
        if(edit == Edit::Live)
        {
            for(unsigned i = 0; i < 15; ++i)
                if(!sample.step()) return false;
            sample.material->setDynamicFriction(mu);
        }
        if(sample.material->getDynamicFriction()!=mu) return false;
        for(unsigned i = 0; i < 300; ++i)
            if(!sample.step()) return false;
        float peak = 0;
        for(PxU32 i = 0; i < sample.rest.size(); ++i)
        {
            const auto pos = sample.body->getPositionInvMassBufferH()[i];
            if(pos.y < -.05f) return false;
            distance[lane] += (pos.x-sample.rest[i].x)/float(sample.rest.size());
            peak = PxMax(peak,sample.body->getVelocityBufferH()[i].getXYZ().magnitude());
        }
        std::printf("edit=%u mu=%g dx=%g finalSpeed=%g\n", unsigned(edit), mu, distance[lane], peak);
        if(lane && peak >= .2f) return false;
    }
    return distance[0] > .2f && PxAbs(distance[1]) < .5f*distance[0];
}
}

int main(int argc, char** argv)
{
    if(argc != 2) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
    if(!foundation) return 2;
    auto* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
    auto* dispatcher = PxDefaultCpuDispatcherCreate(2);
    bool ok = false;
    if(physics && dispatcher && PxInitExtensions(*physics, nullptr))
    {
        if(!std::strcmp(argv[1],"self")) ok = crossing(*physics,*dispatcher,false);
        if(!std::strcmp(argv[1],"swept")) ok = crossing(*physics,*dispatcher,true);
        if(!std::strcmp(argv[1],"approaching")) ok = approaching(*physics,*dispatcher);
        if(!std::strcmp(argv[1],"friction")) ok = slide(*physics,*dispatcher,Edit::Fresh);
        if(!std::strcmp(argv[1],"reinsert")) ok = slide(*physics,*dispatcher,Edit::Reinsert);
        if(!std::strcmp(argv[1],"live")) ok = slide(*physics,*dispatcher,Edit::Live);
        PxCloseExtensions();
    }
    PX_RELEASE(dispatcher);
    PX_RELEASE(physics);
    PX_RELEASE(foundation);
    return ok && !errors.count.load() ? 0 : 1;
}
