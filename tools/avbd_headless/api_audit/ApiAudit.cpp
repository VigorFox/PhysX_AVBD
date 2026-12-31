// Public API experiments. See docs/AVBD_API_BEHAVIOR_AUDIT.md for controls and interpretation.
// Each run uses a fresh scene. A successful fetch alone does not imply that poses were published.
#include "ProbeChecks.h"
#include "SnippetDeformableVolumeAVBDCommon.h"
#if defined(_WIN32) && !defined(PX_PHYSX_STATIC_LIB)
#include <windows.h>
#endif
#include <cstdlib>
#include <cstring>

namespace
{
enum Remote
{
    None,
    Volume,
    Sheet,
    Coupled
};
enum Floor
{
    Plane,
    Box,
    Mesh
};
enum Policy
{
    Default,
    NegativeOffset,
    Modify,
    Capped,
    PositiveOffset,
    ModifyCapped,
    ModifySeparation
};

static constexpr float dt = 1.f / 60;
PxPhysics *physics;
PxDefaultCpuDispatcher *cpu;
struct GroundEdit : PxContactModifyCallback
{
    std::atomic<unsigned> calls{0};
    PxRigidDynamic *support = nullptr;
    Policy policy = Default;
    void onContactModify(PxContactModifyPair *pairs, PxU32 count) override
    {
        for (PxU32 i = 0; i < count; ++i)
        {
            auto &pair = pairs[i];
            if (support && pair.actor[0] != support && pair.actor[1] != support)
                continue;
            ++calls;
            for (PxU32 j = 0; j < pair.contacts.size(); ++j)
            {
                if (policy == ModifyCapped)
                    pair.contacts.setMaxImpulse(j, 1.f);
                else if (policy == ModifySeparation)
                    pair.contacts.setSeparation(j, pair.contacts.getSeparation(j) + .01f);
            }
        }
    }
};
PxFilterFlags modifyShader(PxFilterObjectAttributes, PxFilterData a, PxFilterObjectAttributes, PxFilterData b,
                           PxPairFlags &flags, const void *, PxU32)
{
    flags = PxPairFlag::eCONTACT_DEFAULT;
    if (a.word0 || b.word0)
        flags |= PxPairFlag::eMODIFY_CONTACTS;
    return PxFilterFlag::eDEFAULT;
}

PxScene *scene(PxSolverType::Enum solver, bool gravity = false, GroundEdit *modify = nullptr)
{
    PxSceneDesc d(physics->getTolerancesScale());
    d.cpuDispatcher = cpu;
    d.solverType = solver;
    d.filterShader = PxDefaultSimulationFilterShader;
    d.gravity = PxVec3(0, gravity ? -9.81f : 0, 0);
    if (modify)
    {
        d.filterShader = modifyShader;
        d.contactModifyCallback = modify;
    }
    PxScene *s = physics->createScene(d);
    require(s, "scene");
    return s;
}

void step(PxScene *s, int frames = 1)
{
    for (int j = 0; j < frames; ++j)
    {
        require(s->simulate(dt), "simulate");
        require(s->fetchResults(true), "fetch");
    }
}

void actor(PxSolverType::Enum solver, const char *name, float speed, float spin, float vmax = 1e6f,
           float wmax = 1e6f, float damp = 0, float x = 0, int frames = 1, bool lock = false)
{
    auto *s = scene(solver);
    auto *m = physics->createMaterial(0, 0, 0);
    require(m, "material");
    auto *b = PxCreateDynamic(*physics, PxTransform(PxVec3(x, 0, 0)), PxSphereGeometry(.5f), *m, 1);
    require(b, "free sphere");
    b->setMaxLinearVelocity(vmax);
    b->setMaxAngularVelocity(wmax);
    if (lock)
        b->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_X |
                                    PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
    b->setLinearDamping(damp);
    b->setAngularDamping(damp);
    b->setLinearVelocity(PxVec3(speed, 0, 0));
    b->setAngularVelocity(PxVec3(0, 0, spin));
    require(s->addActor(*b), "add");
    step(s, frames);
    std::printf("rigid %s dx=%.9g angle=%.9g vx=%.9g wz=%.9g vmax=%g wmax=%g\n", name, b->getGlobalPose().p.x - x,
                b->getGlobalPose().q.getAngle(), b->getLinearVelocity().x, b->getAngularVelocity().z,
                b->getMaxLinearVelocity(), b->getMaxAngularVelocity());
    b->release();
    m->release();
    s->release();
}

void ground(PxSolverType::Enum solver, float us, float ud, float y, float maxdep = 1000.f, int frames = 30,
            bool disable = false)
{
    auto *s = scene(solver, true);
    auto *m = physics->createMaterial(us, ud, 0);
    require(m, "material");
    if (disable)
        m->setFlag(PxMaterialFlag::eDISABLE_FRICTION, true);
    auto *plane = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *m);
    require(plane && s->addActor(*plane), "plane");
    auto *b = PxCreateDynamic(*physics, PxTransform(PxVec3(0, y, 0)), PxSphereGeometry(.5f), *m, 1);
    require(b, "sliding sphere");
    b->setMaxDepenetrationVelocity(maxdep);
    b->setLinearDamping(0);
    b->setAngularDamping(0);
    b->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_ANGULAR_X | PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y |
                                PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
    b->setLinearVelocity(PxVec3(y < .5f ? 0 : 10, 0, 0));
    require(s->addActor(*b), "body");
    step(s, frames);
    std::printf("ground disabled=%d us=%g ud=%g maxdep=%g dx=%.8g y=%.8g vx=%.8g vy=%.8g\n", int(disable),
                m->getStaticFriction(), m->getDynamicFriction(), b->getMaxDepenetrationVelocity(),
                b->getGlobalPose().p.x, b->getGlobalPose().p.y, b->getLinearVelocity().x,
                b->getLinearVelocity().y);
    b->release();
    plane->release();
    m->release();
    s->release();
}

// With no other forces, the implicit normal equation has an analytic solution.
void spring(PxSolverType::Enum solver, float mass, float damping, bool acceleration, float speed)
{
    auto *s = scene(solver);
    auto *m = physics->createMaterial(0, 0, 0);
    require(m, "material");
    m->setRestitution(-1200);
    m->setDamping(damping);
    m->setFlag(PxMaterialFlag::eCOMPLIANT_ACCELERATION_SPRING, acceleration);
    auto *plane = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *m);
    require(plane && s->addActor(*plane), "plane");
    auto *b = PxCreateDynamic(*physics, PxTransform(PxVec3(0, .47f, 0)), PxSphereGeometry(.5f), *m, 1);
    require(b && PxRigidBodyExt::setMassAndUpdateInertia(*b, mass), "mass");
    b->setLinearDamping(0);
    b->setLinearVelocity(PxVec3(0, speed, 0));
    require(s->addActor(*b), "body");
    step(s);
    std::printf("spring mass=%g damping=%g acceleration=%d speed=%g y=%.9g vy=%.9g\n",
                b->getMass(), m->getDamping(), int(acceleration), speed,
                b->getGlobalPose().p.y, b->getLinearVelocity().y);
    b->release();
    plane->release();
    m->release();
    s->release();
}

void freeTop(PxSolverType::Enum solver, float speed, int frames)
{
    auto *s = scene(solver);
    auto *m = physics->createMaterial(0, 0, 0);
    auto *b = PxCreateDynamic(*physics, PxTransform(PxVec3(0), PxQuat(.71f, PxVec3(0, 1, 0))),
                              PxBoxGeometry(.15f, .5f, .3f), *m, 1);
    require(b, "free top");
    b->setAngularDamping(0);
    b->setSleepThreshold(0);
    b->setMaxAngularVelocity(1000);
    b->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES, true);
    b->setAngularVelocity(PxVec3(.75f, .5f, -.35f) * speed);
    require(s->addActor(*b), "add top");
    const auto momentum = [&]()
    {
        const auto q = (b->getGlobalPose() * b->getCMassLocalPose()).q;
        return q.rotate(b->getMassSpaceInertiaTensor().multiply(q.rotateInv(b->getAngularVelocity())));
    };
    const PxVec3 initial = momentum();
    const float twiceEnergy = initial.dot(b->getAngularVelocity());
    float drift = 0, energy = 0, change = 0;
    for (int frame = 0; frame < frames; ++frame)
    {
        step(s);
        const auto current = momentum();
        const auto w = b->getAngularVelocity();
        require(current.isFinite() && w.isFinite(), "finite rotation");
        drift = PxMax(drift, (current - initial).magnitude() / initial.magnitude());
        energy = PxMax(energy, PxAbs(current.dot(w) / twiceEnergy - 1.f));
        change = PxMax(change, (w / speed - PxVec3(.75f, .5f, -.35f)).magnitude());
    }
    std::printf("top speed=%g frames=%d momentum=%.9g energy=%.9g change=%g\n", speed, frames, drift, energy, change);
    b->release();
    m->release();
    s->release();
}

PxTriangleMesh *triangle(const PxVec3 (&vertices)[3])
{
    const PxU32 triangles[] = {0, 2, 1};
    PxTriangleMeshDesc desc;
    desc.points.count = 3;
    desc.points.stride = sizeof(PxVec3);
    desc.points.data = vertices;
    desc.triangles.count = 1;
    desc.triangles.stride = 3 * sizeof(PxU32);
    desc.triangles.data = triangles;
    PxCookingParams params(physics->getTolerancesScale());
    params.buildGPUData = false;
    params.buildTriangleAdjacencies = true;
    auto *mesh = PxCreateTriangleMesh(params, desc, physics->getPhysicsInsertionCallback());
    require(mesh, "mesh");
    return mesh;
}

PxDeformableSurface *addSheet(PxScene *s, float speed, float vmax, float settle, unsigned iterations,
                              PxVec3 center, bool selfCollision = false)
{
    auto *mesh = triangle({{0, 0, 0}, {1, 0, 0}, {0, 0, 1}});
    auto *m = physics->createDeformableSurfaceMaterial(2e4f, .3f, 0, .02f, .2f);
    auto *b = physics->createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
    require(b && m, "sheet");
    auto *shape = physics->createShape(PxTriangleMeshGeometry(mesh), &m, 1, true);
    require(shape && b->attachShape(*shape), "attach");
    shape->release();
    auto *p = b->getPositionInvMassBufferH();
    auto *v = b->getVelocityBufferH();
    auto *r = b->getRestPositionBufferH();
    require(p && v && r, "host buffers");
    for (unsigned i = 0; i < 3; i++)
    {
        p[i] = PxVec4(mesh->getVertices()[i] + center, 1);
        v[i] = PxVec4(speed, 0, 0, 0);
        r[i] = PxVec4(mesh->getVertices()[i], 0);
    }
    b->setSleepThreshold(0);
    b->setSettlingThreshold(1);
    b->setSettlingDamping(settle);
    b->setLinearDamping(0);
    b->setMaxLinearVelocity(vmax);
    b->setSolverIterationCounts(iterations);
    b->setNbCollisionPairUpdatesPerTimestep(1);
    b->setNbCollisionSubsteps(1);
    b->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, !selfCollision);
    b->markDirty(PxDeformableSurfaceDataFlag::eALL);
    require(s->addActor(*b), "add sheet");
    m->release();
    mesh->release();
    return b;
}

void sheet(float speed, float settle, unsigned iterations, int frames)
{
    auto *s = scene(PxSolverType::eAVBD);
    auto *b = addSheet(s, speed, 3, settle, iterations, PxVec3(0));
    const float start = b->getPositionInvMassBufferH()[0].x;
    PxU32 it, vi;
    b->getSolverIterationCounts(it, vi);
    std::fprintf(stderr, "SHEET requested=%u\n", it);
    step(s, frames);
    std::printf("sheet n=%d speed=%g vmax=%g settle=%g it=%u dx=%.8g vx=%.8g\n", frames, speed,
                b->getMaxLinearVelocity(), b->getSettlingDamping(), it,
                b->getPositionInvMassBufferH()[0].x - start, b->getVelocityBufferH()[0].x);
    s->removeActor(*b);
    b->release();
    s->release();
}

void volume(float speed, float settle, unsigned iterations, int frames)
{
    auto *s = scene(PxSolverType::eAVBD);
    PxDeformableVolumeMesh *mesh = nullptr;
    auto *b = VolumeAvbdSnippet::createCube(*physics, *s, mesh, PxVec3(0), 1,
                                            PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
    require(b, "cube");
    b->setLinearDamping(0);
    b->setSleepThreshold(0);
    b->setSettlingThreshold(1);
    b->setSettlingDamping(settle);
    b->setMaxLinearVelocity(3);
    b->setSolverIterationCounts(iterations);
    auto *v = b->getSimVelocityBufferD();
    require(v && b->getSimPositionInvMassBufferD(), "volume buffers");
    const float start = b->getSimPositionInvMassBufferD()[0].x;
    for (PxU32 i = 0; i < b->getSimulationMesh()->getNbVertices(); ++i)
        v[i] = PxVec4(speed, 0, 0, v[i].w);
    b->markDirty(PxDeformableVolumeDataFlag::eSIM_VELOCITY);
    PxU32 it, vi;
    b->getSolverIterationCounts(it, vi);
    std::fprintf(stderr, "VOLUME requested=%u\n", it);
    step(s, frames);
    std::printf("cube n=%d speed=%g vmax=%g settle=%g it=%u dx=%.8g vx=%.8g\n", frames, speed,
                b->getMaxLinearVelocity(), b->getSettlingDamping(), it,
                b->getSimPositionInvMassBufferD()[0].x - start, b->getSimVelocityBufferD()[0].x);
    b->release();
    mesh->release();
    s->release();
}

// The articulation owns its contact velocity even when a live sheet
// selects the common solver. Translation along a frictionless floor is free.
void articulationDrop(bool withSheet)
{
    auto *s = scene(PxSolverType::eAVBD);
    auto *m = physics->createMaterial(0, 0, 0);
    auto *plane = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *m);
    require(plane && s->addActor(*plane), "articulation floor");
    auto *tree = physics->createArticulationReducedCoordinate();
    require(tree, "articulation");
    auto *root = tree->createLink(nullptr, PxTransform(PxVec3(0, .6f, 0)));
    auto *child = tree->createLink(root, PxTransform(PxVec3(0, 1.8f, 0)));
    require(root && child, "links");
    for (auto *link : {root, child})
    {
        require(PxRigidActorExt::createExclusiveShape(*link, PxSphereGeometry(.5f), *m), "link shape");
        require(PxRigidBodyExt::setMassAndUpdateInertia(*link, 1), "link mass");
        link->setLinearDamping(0);
    }
    auto *joint = child->getInboundJoint();
    joint->setJointType(PxArticulationJointType::eFIX);
    joint->setParentPose(PxTransform(PxVec3(0, .6f, 0)));
    joint->setChildPose(PxTransform(PxVec3(0, -.6f, 0)));
    require(s->addArticulation(*tree), "add articulation");
    tree->setRootLinearVelocity(PxVec3(1, -1, 0));
    tree->updateKinematic(PxArticulationKinematicFlag::eVELOCITY);
    auto *cloth = withSheet ? addSheet(s, .5f, 3, 0, 4, PxVec3(10), true) : nullptr;
    step(s, 15);
    const auto p = root->getGlobalPose().p;
    const auto v = tree->getRootLinearVelocity();
    std::printf("tree sheet=%d x=%.9g y=%.9g vx=%.9g vy=%.9g length=%.9g clothX=%.9g\n", int(withSheet),
                p.x, p.y, v.x, v.y, (p - child->getGlobalPose().p).magnitude(),
                cloth ? cloth->getPositionInvMassBufferH()[0].x : 0.f);
    PX_RELEASE(cloth);
    tree->release();
    plane->release();
    m->release();
    s->release();
}

void bounce(PxSolverType::Enum solver, Remote remote, float restitution, float limit, float y, Floor floorKind,
            Errors &errors, Policy policy = Default, float damping = 0, float threshold = 2)
{
    unsigned before = errors.count.load(), errState = 0;
    GroundEdit callback;
    const bool modify = policy == Modify || policy == ModifyCapped || policy == ModifySeparation;
    callback.policy = policy;
    auto *s = scene(solver, false, modify ? &callback : nullptr);
    s->setBounceThresholdVelocity(threshold);
    auto *m = physics->createMaterial(0, 0, 0);
    require(m, "material");
    m->setRestitution(restitution);
    m->setDamping(damping);
    PxTriangleMesh *groundMesh = floorKind == Mesh ? triangle({{-8, 0, -8}, {8, 0, -8}, {0, 0, 8}}) : nullptr;
    auto *plane = groundMesh
                      ? PxCreateStatic(*physics, PxTransform(PxIdentity), PxTriangleMeshGeometry(groundMesh), *m)
                  : floorKind == Box
                      ? PxCreateStatic(*physics, PxTransform(PxVec3(0, -.5f, 0)), PxBoxGeometry(4, .5f, 4), *m)
                      : PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *m);
    if (modify || policy == PositiveOffset)
    {
        PxShape *shape = nullptr;
        require(plane && plane->getShapes(&shape, 1) == 1, "ground shape");
        if (modify)
            shape->setSimulationFilterData(PxFilterData(1, 0, 0, 0));
        else
        {
            shape->setContactOffset(.04f);
            shape->setRestOffset(.03f);
        }
    }
    require(plane && s->addActor(*plane), "plane");
    auto *b = PxCreateDynamic(*physics, PxTransform(PxVec3(0, y, 0)), PxSphereGeometry(.5f), *m, 1);
    require(b && PxRigidBodyExt::setMassAndUpdateInertia(*b, 1), "mass");
    b->setLinearDamping(0);
    b->setAngularDamping(0);
    if (limit < PX_MAX_F32)
        b->setMaxContactImpulse(limit);
    if (policy == NegativeOffset && remote != Coupled)
    {
        PxShape *shape = nullptr;
        require(b->getShapes(&shape, 1) == 1, "shape");
        shape->setRestOffset(-.01f);
    }
    // Isolated free body. It must advance 15/60 m even if the impact has a local problem.
    auto *witness = PxCreateDynamic(*physics, PxTransform(PxVec3(0, 10, 10)), PxSphereGeometry(.25f), *m, 1);
    require(witness, "witness body");
    witness->setLinearDamping(0);
    witness->setLinearVelocity(PxVec3(1, 0, 0));
    require(s->addActor(*witness), "witness");
    b->setLinearVelocity(PxVec3(0, -6, 0));
    require(s->addActor(*b), "ball");
    PxDeformableVolumeMesh *mesh = nullptr;
    // No geometry shared with the impact pair. Use the same helper as the public volume snippet.
    auto *cube = remote == Volume ? VolumeAvbdSnippet::createCube(*physics, *s, mesh, PxVec3(100, 100, 100), 1,
                                                                  PxDeformableVolumeMaterialModel::eNEO_HOOKEAN)
                                  : nullptr;
    require(remote != Volume || cube, "remote cube");
    if (cube)
        cube->setSolverIterationCounts(32);
    auto *cloth = remote == Sheet ? addSheet(s, 0, 1000, 0, 4, PxVec3(100)) : nullptr;
    // Two islands share the same static ground. Only the second box touches cloth.
    PxRigidDynamic *support = nullptr;
    if (remote == Coupled)
    {
        support =
            PxCreateDynamic(*physics, PxTransform(PxVec3(2, .52f, 0)), PxBoxGeometry(.75f, .5f, .75f), *m, 10);
        require(support && s->addActor(*support), "support");
        support->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_ANGULAR_X |
                                          PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y |
                                          PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
        if (policy == NegativeOffset)
        {
            PxShape *shape = nullptr;
            require(support->getShapes(&shape, 1) == 1, "support shape");
            shape->setRestOffset(-.01f);
        }
        callback.support = support;
        if (policy == Capped)
            support->setMaxContactImpulse(1.f);
        support->setLinearVelocity(PxVec3(0, -1.5f, 0));
        cloth = addSheet(s, 0, 1000, 0, 4, PxVec3(1.5f, 1.035f, -.5f));
        for (PxU32 i = 0; i < 3; ++i)
            cloth->getVelocityBufferH()[i].y = -3;
        cloth->markDirty(PxDeformableSurfaceDataFlag::eVELOCITY);
    }
    float minGap = PX_MAX_F32, minBottom = PX_MAX_F32, firstVy = 0;
    float peak = -6, minY = y, maxJ = 0, old = -6;
    for (int i = 0; i < 15; ++i)
    {
        require(s->simulate(dt), "simulate");
        PxU32 state = 0;
        require(s->fetchResults(true, &state), "fetch");
        errState |= state;
        if (support)
        {
            const float supportY = support->getGlobalPose().p.y;
            if (!i)
                firstVy = support->getLinearVelocity().y;
            minBottom = PxMin(minBottom, supportY - .5f);
            for (PxU32 j = 0; j < 3; ++j)
                minGap = PxMin(minGap, cloth->getPositionInvMassBufferH()[j].y - supportY - .5f);
        }
        const float vy = b->getLinearVelocity().y;
        if (std::getenv("AVBD_AUDIT_TRACE"))
            std::printf("trace i=%d y=%.9g vy=%.9g errors=%u state=%u\n", i, b->getGlobalPose().p.y, vy,
                        errors.count.load() - before, state);
        peak = PxMax(peak, vy);
        maxJ = PxMax(maxJ, vy - old);
        old = vy;
        minY = PxMin(minY, b->getGlobalPose().p.y);
    }
    std::printf("bounce remote=%d e=%g damping=%g threshold=%g cap=%g peakVy=%.9g minY=%.9g maxJ=%.9g y=%g "
                "floor=%d errors=%u state=%u policy=%d callbacks=%u witness=%.9g\n",
                int(remote), m->getRestitution(), m->getDamping(), s->getBounceThresholdVelocity(),
                b->getMaxContactImpulse(), peak, minY, maxJ, y, int(floorKind), errors.count.load() - before,
                errState, int(policy), callback.calls.load(), witness->getGlobalPose().p.x);
    if (support)
        std::printf("coupled minGap=%g minBottom=%g clothY=%g supportY=%g firstVy=%g policy=%d floor=%d\n",
                    minGap, minBottom, cloth->getPositionInvMassBufferH()[0].y, support->getGlobalPose().p.y,
                    firstVy, int(policy), int(floorKind));
    PX_RELEASE(support);
    PX_RELEASE(groundMesh);
    PX_RELEASE(cloth);
    witness->release();
    PX_RELEASE(cube);
    PX_RELEASE(mesh);
    b->release();
    plane->release();
    m->release();
    s->release();
}

struct Touch : PxSimulationEventCallback
{
    unsigned frame = 0, found = 0, lost = 0;
    float gap = 0, impulse = 0;
    void onConstraintBreak(PxConstraintInfo *, PxU32) override {}
    void onWake(PxActor **, PxU32) override {}
    void onSleep(PxActor **, PxU32) override {}
    void onTrigger(PxTriggerPair *, PxU32) override {}
    void onAdvance(const PxRigidBody *const *, const PxTransform *, const PxU32) override {}
    void onContact(const PxContactPairHeader &, const PxContactPair *pairs, PxU32 count) override
    {
        for (PxU32 i = 0; i < count; i++)
        {
            PxContactPairPoint pt[8];
            const unsigned n = pairs[i].extractContacts(pt, 8);
            if (pairs[i].events & PxPairFlag::eNOTIFY_TOUCH_FOUND)
            {
                found = frame;
                if (n)
                {
                    gap = pt[0].separation;
                    impulse = pt[0].impulse.magnitude();
                }
            }
            if (pairs[i].events & PxPairFlag::eNOTIFY_TOUCH_LOST)
                lost = frame;
        }
    }
};
PxFilterFlags reportShader(PxFilterObjectAttributes, PxFilterData, PxFilterObjectAttributes, PxFilterData,
                           PxPairFlags &flags, const void *, PxU32)
{
    flags = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eNOTIFY_TOUCH_FOUND | PxPairFlag::eNOTIFY_TOUCH_PERSISTS |
            PxPairFlag::eNOTIFY_TOUCH_LOST | PxPairFlag::eNOTIFY_CONTACT_POINTS;
    return PxFilterFlag::eDEFAULT;
}
// Two paths share exactly the same targets and final gap. Only their initial box height differs.
void kinematic(PxSolverType::Enum solver, float start)
{
    const float end = 4.2f;
    Touch cb;
    PxSceneDesc d(physics->getTolerancesScale());
    d.cpuDispatcher = cpu;
    d.solverType = solver;
    d.gravity = PxVec3(0, -9.81f, 0);
    d.filterShader = reportShader;
    d.simulationEventCallback = &cb;
    auto *s = physics->createScene(d);
    require(s, "kinematic scene");
    auto *m = physics->createMaterial(.5f, .5f, .6f);
    require(m, "material");
    auto *ball = PxCreateDynamic(*physics, PxTransform(PxVec3(0, 6, 0)), PxSphereGeometry(.2f), *m, 10);
    auto *box =
        PxCreateDynamic(*physics, PxTransform(PxVec3(0, start, 0)), PxBoxGeometry(1.5f, .2f, 1.5f), *m, 10);
    require(ball && box && s->addActor(*box) && s->addActor(*ball), "pair");
    box->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
    PxShape *a = nullptr, *b = nullptr;
    require(ball->getShapes(&a, 1) && box->getShapes(&b, 1), "shapes");
    for (int i = 1; i <= 5; ++i)
    {
        cb.frame = i;
        box->setKinematicTarget(PxTransform(PxVec3(0, end + .01f * (i - 1), 0)));
        step(s);
    }
    std::printf("kinematic start=%g offset=%g found=%u lost=%u gap=%.9g J=%.9g ballY=%g boxY=%g\n", start,
                a->getContactOffset() + b->getContactOffset(), cb.found, cb.lost, cb.gap, cb.impulse,
                ball->getGlobalPose().p.y, box->getGlobalPose().p.y);
    ball->release();
    box->release();
    m->release();
    s->release();
}
} // namespace

int main(int argc, char **argv)
{
    const bool meshOnly = argc == 2 && std::strcmp(argv[1], "--mesh") == 0;
    const bool touchOnly = argc == 2 && std::strcmp(argv[1], "--touch") == 0;
    const bool budgetsOnly = argc == 2 && std::strcmp(argv[1], "--budgets") == 0;
    const bool coupledOnly = argc == 2 && std::strcmp(argv[1], "--coupled") == 0;
    if (argc > 1 && !meshOnly && !touchOnly && !budgetsOnly && !coupledOnly)
    {
        std::fprintf(stderr, "Usage: ApiAudit [--mesh|--touch|--budgets|--coupled]\n");
        return 2;
    }
#if defined(_WIN32) && !defined(PX_PHYSX_STATIC_LIB)
    char path[MAX_PATH] = {};
    const auto module = GetModuleHandleA("PhysX_64.dll");
    require(module && GetModuleFileNameA(module, path, MAX_PATH), "loaded PhysX DLL");
    std::printf("module=%s\n", path);
#endif

    PxDefaultAllocator a;
    Errors errors;
    auto *foundation = PxCreateFoundation(PX_PHYSICS_VERSION, a, errors);
    require(foundation, "foundation");
    physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, nullptr);
    require(physics && PxInitExtensions(*physics, nullptr), "physics");
    cpu = PxDefaultCpuDispatcherCreate(2);
    require(cpu, "dispatcher");
    for (auto solver : {PxSolverType::eTGS, PxSolverType::eAVBD})
    {
        if (budgetsOnly || coupledOnly)
            break;
        std::printf("solver=%s\n", solver == PxSolverType::eTGS ? "TGS" : "AVBD");
        if (!meshOnly)
        {
            for (float start : {.6f, 4.2f, 5.6f})
                for (int trial = 0; trial < 30; ++trial)
                    kinematic(solver, start);
            if (touchOnly)
                continue;
            if (solver == PxSolverType::eAVBD)
            {
                articulationDrop(false);
                articulationDrop(true);
                freeTop(solver, 10, 6000);
                freeTop(solver, 60, 600);
            }
            actor(solver, "caps", 60, 60, 3, 3);
            actor(solver, "lock", 6, 6, 100, 100, 0, 0, 1, true);
            actor(solver, "fast", 60, 60);
            actor(solver, "spin", 0, 120);
            actor(solver, "spin60", 0, 60, 1e6f, 1e6f, 0, 0, 60);
            actor(solver, "slow", .01f, 0);
            actor(solver, "far", .01f, 0, 1e6f, 1e6f, 0, 10000);
            actor(solver, "damp", 6, 6, 100, 100, 30);
            ground(solver, 0, 0, .5f);
            ground(solver, 1, 0, .5f);
            ground(solver, 1, 1, .5f);
            ground(solver, 1, 1, .5f, 1000, 30, true);
            ground(solver, 0, 0, .35f, .1f, 1);
            ground(solver, 0, 0, .35f, 1000, 1);
            for (float mass : {1.f, 2.f})
                for (float damping : {0.f, 60.f})
                    for (bool acceleration : {false, true})
                        for (float speed : {-1.f, 3.f})
                            spring(solver, mass, damping, acceleration, speed);
        }
        for (auto remote : {None, Volume, Sheet})
        {
            if (remote != None && solver != PxSolverType::eAVBD)
                continue;
            bounce(solver, remote, 0, PX_MAX_F32, 1.05f, Mesh, errors);
            if (meshOnly)
                continue;
            for (auto floorKind : {Plane, Box})
                for (float y : {1.f, 1.03f, 1.05f, 1.08f})
                    for (float limit : {PX_MAX_F32, 1000.f, .25f})
                        for (float e : {0.f, 1.f})
                            bounce(solver, remote, e, limit, y, floorKind, errors);
            for (float e : {-100.f, -10000.f})
                for (float damping : {0.f, 50.f})
                    bounce(solver, remote, e, PX_MAX_F32, 1.05f, Box, errors, Default, damping);
            bounce(solver, remote, 1, PX_MAX_F32, 1.05f, Box, errors, Default, 0, 10);
            for (auto policy : {NegativeOffset, Modify})
                bounce(solver, remote, 0, PX_MAX_F32, 1.05f, Box, errors, policy);
        }
    }
    if (!meshOnly && !touchOnly && !budgetsOnly && !coupledOnly)
        bounce(PxSolverType::eAVBD, Coupled, 0, 1000.f, .55f, Box, errors);
    if (coupledOnly)
    {
        std::printf("solver=AVBD\n");
        for (auto policy : {NegativeOffset, Modify, Capped, PositiveOffset, ModifyCapped, ModifySeparation})
            bounce(PxSolverType::eAVBD, Coupled, 0, 1000.f, .55f, Box, errors, policy);
        bounce(PxSolverType::eAVBD, Coupled, 0, 1000.f, .55f, Mesh, errors);
    }
    if (!meshOnly && !touchOnly && !coupledOnly)
        for (auto it : {4u, 32u})
            for (float settle : {0.f, 40.f})
            {
                sheet(60, settle, it, 1);
                sheet(.5f, settle, it, 30);
                volume(60, settle, it, 1);
                volume(.5f, settle, it, 30);
            }
    if (budgetsOnly)
    for (bool self : {false, true})
    {
        auto *s = scene(PxSolverType::eAVBD);
        auto *first = addSheet(s, .5f, 3, 0, 4, PxVec3(0), self);
        auto *second = addSheet(s, .5f, 3, 0, 32, PxVec3(0, 2, 0), self);
        std::fprintf(stderr, "INDEPENDENT_SHEETS self=%d\n", int(self));
        step(s);
        first->setSolverIterationCounts(8);
        second->setSolverIterationCounts(4);
        step(s);
        first->release();
        second->release();
        s->release();
    }
    cpu->release();
    PxCloseExtensions();
    physics->release();
    foundation->release();
    std::printf("errors=%u\n", errors.count.load());
    return errors.count ? 1 : 0;
}
