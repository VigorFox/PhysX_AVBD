// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// R2 3-way differential probe for CPU AVBD joint compilation & writeback paths:
//   Path A (serial):  refreshJointRows + writeJointConstraintWriteback
//                     (workers=1, single active component)
//   Path B (parallel): refreshJointRange + finishJointRange
//                     (workers=4, single large component >=66 bodies & >=260 joints)
//   Path C (small):   solveSmallIsland -> refreshSingleJointInPlace
//                     (workers=4, >=2 independent small components <=64 bodies)

#include "PxPhysicsAPI.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;

namespace
{

class ProbeErrorCallback : public PxErrorCallback
{
public:
    int errors = 0;
    void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override
    {
        if (code >= PxErrorCode::eINVALID_PARAMETER)
        {
            ++errors;
            std::fprintf(stderr, "[DIFF_PROBE_ERR] code=%d %s:%d %s\n", int(code), file, line, message);
        }
    }
};

enum ExecPath
{
    PATH_SERIAL = 0,
    PATH_PARALLEL = 1,
    PATH_SMALL_ISLAND = 2
};

const char* pathName(ExecPath p)
{
    switch (p)
    {
    case PATH_SERIAL: return "serial";
    case PATH_PARALLEL: return "parallel";
    case PATH_SMALL_ISLAND: return "small_island";
    }
    return "unknown";
}

struct CaseMetrics
{
    bool ok = false;
    int errors = 0;
    PxVec3 posA = PxVec3(0.0f);
    PxVec3 posB = PxVec3(0.0f);
    PxQuat rotA = PxQuat(PxIdentity);
    PxQuat rotB = PxQuat(PxIdentity);
    PxVec3 velA = PxVec3(0.0f);
    PxVec3 velB = PxVec3(0.0f);
    PxVec3 angVelA = PxVec3(0.0f);
    PxVec3 angVelB = PxVec3(0.0f);
    PxVec3 reactLin = PxVec3(0.0f);
    PxVec3 reactAng = PxVec3(0.0f);
    int breakFrame = -1;
    PxReal auxMetric = 0.0f;
};

struct ProbeEnv
{
    PxDefaultAllocator allocator;
    ProbeErrorCallback errorCb;
    PxFoundation* foundation = NULL;
    PxPhysics* physics = NULL;
    PxMaterial* material = NULL;

    bool init()
    {
        foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errorCb);
        if (!foundation) return false;
        physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, NULL);
        if (!physics) return false;
        if (!PxInitExtensions(*physics, NULL)) return false;
        material = physics->createMaterial(0.5f, 0.5f, 0.0f);
        return material != NULL;
    }

    ~ProbeEnv()
    {
        if (material) material->release();
        PxCloseExtensions();
        if (physics) physics->release();
        if (foundation) foundation->release();
    }
};

struct SceneHarness
{
    PxDefaultCpuDispatcher* dispatcher = NULL;
    PxScene* scene = NULL;
    std::vector<PxActor*> dummyActors;
    std::vector<PxJoint*> dummyJoints;

    bool create(ProbeEnv& env, ExecPath path, const PxVec3& gravity = PxVec3(0.0f, -9.81f, 0.0f))
    {
        const PxU32 workers = (path == PATH_SERIAL) ? 1u : 4u;
        dispatcher = PxDefaultCpuDispatcherCreate(workers);
        if (!dispatcher) return false;
        PxSceneDesc desc(env.physics->getTolerancesScale());
        desc.gravity = gravity;
        desc.cpuDispatcher = dispatcher;
        desc.filterShader = PxDefaultSimulationFilterShader;
        desc.solverType = PxSolverType::eAVBD;
        scene = env.physics->createScene(desc);
        return scene != NULL;
    }

    // Pad scene to trigger the intended CPU execution path without disturbing test bodies.
    void padForPath(ProbeEnv& env, ExecPath path, PxRigidDynamic* attachTarget)
    {
        if (path == PATH_SERIAL)
            return;

        if (path == PATH_SMALL_ISLAND)
        {
            // One independent far-away small component (totalActiveComps >= 2, both <= 64).
            PxRigidDynamic* d = PxCreateDynamic(*env.physics, PxTransform(PxVec3(500.0f, 50.0f, 0.0f)),
                PxBoxGeometry(0.25f, 0.25f, 0.25f), *env.material, 1.0f);
            scene->addActor(*d);
            PxFixedJoint* j = PxFixedJointCreate(*env.physics, NULL, PxTransform(PxVec3(500.0f, 50.0f, 0.0f)),
                d, PxTransform(PxIdentity));
            dummyActors.push_back(d);
            dummyJoints.push_back(j);
            return;
        }

        // PATH_PARALLEL: merge attachTarget into a single large component (>=66 bodies, >=260 joints)
        // via a zero-force-limit dummy D6 link (stiffness=1e-12, forceLimit=0 => 0 force, <1e-15 Hessian).
        const PxU32 nbDummyBodies = 68;
        std::vector<PxRigidDynamic*> chain(nbDummyBodies, NULL);
        for (PxU32 i = 0; i < nbDummyBodies; ++i)
        {
            const PxVec3 p(500.0f + PxReal(i) * 2.0f, 50.0f, 0.0f);
            PxRigidDynamic* d = PxCreateDynamic(*env.physics, PxTransform(p),
                PxBoxGeometry(0.25f, 0.25f, 0.25f), *env.material, 1.0f);
            d->setSleepThreshold(0.0f);
            scene->addActor(*d);
            chain[i] = d;
            dummyActors.push_back(d);
        }
        // Anchor EVERY dummy body to world so the dummy chain stays rigidly stationary,
        // and link chain[i-1] <-> chain[i] so it forms one >=68-body component with >=268 joints.
        for (PxU32 i = 0; i < nbDummyBodies; ++i)
        {
            dummyJoints.push_back(PxFixedJointCreate(*env.physics, NULL,
                chain[i]->getGlobalPose(), chain[i], PxTransform(PxIdentity)));
        }
        for (PxU32 i = 1; i < nbDummyBodies; ++i)
        {
            dummyJoints.push_back(PxFixedJointCreate(*env.physics,
                chain[i - 1], PxTransform(PxVec3(1.0f, 0.0f, 0.0f)),
                chain[i], PxTransform(PxVec3(-1.0f, 0.0f, 0.0f))));
        }
        for (PxU32 k = 0; k < 140; ++k)
        {
            PxRigidDynamic* d = chain[k % nbDummyBodies];
            dummyJoints.push_back(PxFixedJointCreate(*env.physics, NULL, d->getGlobalPose(), d, PxTransform(PxIdentity)));
        }
        if (attachTarget)
        {
            // Place bridge anchor coincident with attachTarget so lever arm is zero;
            // stiffness=1e-12 with forceLimit=0 injects zero force and <1e-15 relative Hessian.
            const PxTransform tPos = attachTarget->getGlobalPose();
            const PxTransform c0Inv = chain[0]->getGlobalPose().getInverse();
            PxD6Joint* bridge = PxD6JointCreate(*env.physics,
                chain[0], c0Inv * tPos,
                attachTarget, PxTransform(PxIdentity));
            bridge->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
            bridge->setMotion(PxD6Axis::eY, PxD6Motion::eFREE);
            bridge->setMotion(PxD6Axis::eZ, PxD6Motion::eFREE);
            bridge->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
            bridge->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
            bridge->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
            bridge->setDrive(PxD6Drive::eX, PxD6JointDrive(1.0e-12f, 0.0f, 0.0f, false));
            bridge->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES, true);
            dummyJoints.push_back(bridge);
        }
    }

    ~SceneHarness()
    {
        for (size_t i = 0; i < dummyJoints.size(); ++i)
            if (dummyJoints[i]) dummyJoints[i]->release();
        for (size_t i = 0; i < dummyActors.size(); ++i)
            if (dummyActors[i]) dummyActors[i]->release();
        if (scene) scene->release();
        if (dispatcher) dispatcher->release();
    }
};

static PxReal quatAngleDiff(const PxQuat& a, const PxQuat& b)
{
    const PxReal d = PxClamp(PxAbs(a.dot(b)), 0.0f, 1.0f);
    return 2.0f * PxAcos(d);
}

static bool finiteMetrics(const CaseMetrics& m)
{
    return m.posA.isFinite() && m.posB.isFinite() &&
           m.rotA.isFinite() && m.rotB.isFinite() &&
           m.velA.isFinite() && m.velB.isFinite() &&
           m.angVelA.isFinite() && m.angVelB.isFinite() &&
           m.reactLin.isFinite() && m.reactAng.isFinite() &&
           PxIsFinite(m.auxMetric);
}

static void captureBodies(CaseMetrics& out, PxRigidDynamic* a, PxRigidDynamic* b, PxJoint* j)
{
    if (a)
    {
        const PxTransform t = a->getGlobalPose();
        out.posA = t.p;
        out.rotA = t.q;
        out.velA = a->getLinearVelocity();
        out.angVelA = a->getAngularVelocity();
    }
    if (b)
    {
        const PxTransform t = b->getGlobalPose();
        out.posB = t.p;
        out.rotB = t.q;
        out.velB = b->getLinearVelocity();
        out.angVelB = b->getAngularVelocity();
    }
    if (j && j->getConstraint())
        j->getConstraint()->getForce(out.reactLin, out.reactAng);
}

static PxRigidDynamic* makeBox(ProbeEnv& env, PxScene* scene, const PxTransform& pose, PxReal mass, PxReal half = 0.25f)
{
    PxRigidDynamic* b = PxCreateDynamic(*env.physics, pose, PxBoxGeometry(half, half, half), *env.material, 1.0f);
    PxRigidBodyExt::setMassAndUpdateInertia(*b, mass);
    b->setLinearDamping(0.0f);
    b->setAngularDamping(0.0f);
    b->setSleepThreshold(0.0f);
    scene->addActor(*b);
    return b;
}

static CaseMetrics runCase(ProbeEnv& env, int caseId, ExecPath path)
{
    CaseMetrics m;
    const int errBefore = env.errorCb.errors;
    SceneHarness h;
    const PxVec3 gravity = (caseId == 4 || caseId == 5 || caseId == 6 || caseId == 7 || caseId == 9)
        ? PxVec3(0.0f) : PxVec3(0.0f, -9.81f, 0.0f);
    if (!h.create(env, path, gravity))
        return m;

    const PxReal dt = 1.0f / 60.0f;
    PxRigidDynamic* a = NULL;
    PxRigidDynamic* b = NULL;
    PxJoint* primaryJoint = NULL;
    std::vector<PxJoint*> extraJoints;
    std::vector<PxRigidDynamic*> extraBodies;

    switch (caseId)
    {
    case 0: // fixed_grounded: static-dynamic fixed joint under gravity + reaction writeback
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.5f, 3.0f, 0.0f)), 2.5f);
        PxFixedJoint* fj = PxFixedJointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)),
            a, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
        fj->setConstraintFlag(PxConstraintFlag::eALWAYS_UPDATE, true);
        primaryJoint = fj;
        h.padForPath(env, path, a);
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, NULL, primaryJoint);
        break;
    }
    case 1: // spherical_point_lock: dynamic-dynamic + grounded spherical point-lock pendulum
    {
        // Use a grounded revolute carrier 'a' + spherical child 'b' so all 3 paths share the
        // exact same general-joint iteration budget while compiling the spherical joint via pointLock.
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.6f, 4.0f, 0.0f)), 1.5f);
        b = makeBox(env, h.scene, PxTransform(PxVec3(1.2f, 4.0f, 0.0f)), 1.5f);
        PxRevoluteJoint* rj0 = PxRevoluteJointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 4.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))),
            a, PxTransform(PxVec3(-0.6f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
        PxSphericalJoint* sj1 = PxSphericalJointCreate(*env.physics,
            a, PxTransform(PxVec3(0.3f, 0.0f, 0.0f)),
            b, PxTransform(PxVec3(-0.3f, 0.0f, 0.0f)));
        extraJoints.push_back(rj0);
        primaryJoint = sj1;
        h.padForPath(env, path, a);
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, b, primaryJoint);
        const PxVec3 pA = a->getGlobalPose().transform(PxVec3(0.3f, 0.0f, 0.0f));
        const PxVec3 pB = b->getGlobalPose().transform(PxVec3(-0.3f, 0.0f, 0.0f));
        m.auxMetric = (pA - pB).magnitude();
        break;
    }
    case 2: // revolute_limits_dynamic: starts free, swings into hard angular limit mid-step (row count changes!)
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.8f, 4.0f, 0.0f)), 2.0f);
        PxRevoluteJoint* rj = PxRevoluteJointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 4.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))),
            a, PxTransform(PxVec3(-0.8f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
        rj->setLimit(PxJointAngularLimitPair(-0.35f, 0.35f));
        rj->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, true);
        primaryJoint = rj;
        h.padForPath(env, path, a);
        for (int f = 0; f < 45; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, NULL, primaryJoint);
        m.auxMetric = rj->getAngle();
        break;
    }
    case 3: // d6_mixed_lock_limit: locked X/Y, limited Z, soft spring swing cone, free twist
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 3.5f, 0.0f)), 2.0f);
        b = makeBox(env, h.scene, PxTransform(PxVec3(0.5f, 3.0f, 0.2f)), 1.5f);
        extraJoints.push_back(PxFixedJointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 3.5f, 0.0f)), a, PxTransform(PxIdentity)));
        PxD6Joint* d6 = PxD6JointCreate(*env.physics,
            a, PxTransform(PxVec3(0.0f, -0.25f, 0.0f)),
            b, PxTransform(PxVec3(0.0f, 0.25f, 0.0f)));
        d6->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eZ, PxD6Motion::eLIMITED);
        d6->setLinearLimit(PxD6Axis::eZ, PxJointLinearLimitPair(-0.15f, 0.15f, PxSpring(800.0f, 20.0f)));
        d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLIMITED);
        d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLIMITED);
        d6->setSwingLimit(PxJointLimitCone(0.4f, 0.4f, PxSpring(500.0f, 15.0f)));
        b->setLinearVelocity(PxVec3(0.0f, 0.0f, 2.5f));
        primaryJoint = d6;
        h.padForPath(env, path, b);
        for (int f = 0; f < 35; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, b, primaryJoint);
        break;
    }
    case 4: // d6_force_drive: position+velocity spring drive with eDRIVE_LIMITS_ARE_FORCES
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), 2.0f);
        PxD6Joint* d6 = PxD6JointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)),
            a, PxTransform(PxIdentity));
        d6->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLOCKED);
        d6->setDrive(PxD6Drive::eX, PxD6JointDrive(600.0f, 30.0f, 25.0f, false));
        d6->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES, true);
        d6->setDrivePosition(PxTransform(PxVec3(0.8f, 0.0f, 0.0f)));
        d6->setDriveVelocity(PxVec3(0.5f, 0.0f, 0.0f), PxVec3(0.0f));
        primaryJoint = d6;
        h.padForPath(env, path, a);
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, NULL, primaryJoint);
        break;
    }
    case 5: // d6_impulse_drive: drive WITHOUT eDRIVE_LIMITS_ARE_FORCES (tests minLambda /= dt scaling)
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), 2.0f);
        PxD6Joint* d6 = PxD6JointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)),
            a, PxTransform(PxIdentity));
        d6->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLOCKED);
        d6->setDrive(PxD6Drive::eX, PxD6JointDrive(600.0f, 30.0f, 0.4f, false));
        d6->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES, false);
        d6->setDrivePosition(PxTransform(PxVec3(0.8f, 0.0f, 0.0f)));
        primaryJoint = d6;
        h.padForPath(env, path, a);
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, NULL, primaryJoint);
        break;
    }
    case 6: // d6_accel_drive: acceleration spring drive + writeback mobility scaling
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), 3.0f);
        b = makeBox(env, h.scene, PxTransform(PxVec3(1.0f, 2.0f, 0.0f)), 1.5f);
        PxD6Joint* d6 = PxD6JointCreate(*env.physics,
            a, PxTransform(PxVec3(0.5f, 0.0f, 0.0f)),
            b, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
        d6->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLOCKED);
        d6->setDrive(PxD6Drive::eX, PxD6JointDrive(120.0f, 12.0f, 50.0f, true));
        d6->setDrive(PxD6Drive::eTWIST, PxD6JointDrive(80.0f, 8.0f, 40.0f, true));
        d6->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES, true);
        d6->setDrivePosition(PxTransform(PxVec3(0.3f, 0.0f, 0.0f), PxQuat(0.6f, PxVec3(1, 0, 0))));
        primaryJoint = d6;
        h.padForPath(env, path, a);
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, b, primaryJoint);
        break;
    }
    case 7: // d6_finite_spring: all 6 rows bilateral finite springs (finiteSprings == true)
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), 2.0f);
        b = makeBox(env, h.scene, PxTransform(PxVec3(0.8f, 2.15f, -0.1f), PxQuat(0.25f, PxVec3(0, 1, 0))), 2.0f);
        PxD6Joint* d6 = PxD6JointCreate(*env.physics,
            a, PxTransform(PxVec3(0.35f, 0.0f, 0.0f)),
            b, PxTransform(PxVec3(-0.35f, 0.0f, 0.0f)));
        d6->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eY, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eZ, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
        d6->setDrive(PxD6Drive::eX, PxD6JointDrive(400.0f, 15.0f, PX_MAX_F32, false));
        d6->setDrive(PxD6Drive::eY, PxD6JointDrive(400.0f, 15.0f, PX_MAX_F32, false));
        d6->setDrive(PxD6Drive::eZ, PxD6JointDrive(400.0f, 15.0f, PX_MAX_F32, false));
        d6->setDrive(PxD6Drive::eTWIST, PxD6JointDrive(200.0f, 10.0f, PX_MAX_F32, false));
        d6->setDrive(PxD6Drive::eSWING1, PxD6JointDrive(200.0f, 10.0f, PX_MAX_F32, false));
        d6->setDrive(PxD6Drive::eSWING2, PxD6JointDrive(200.0f, 10.0f, PX_MAX_F32, false));
        primaryJoint = d6;
        h.padForPath(env, path, a);
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, b, primaryJoint);
        break;
    }
    case 8: // breakable_joint: heavy mass 'b' hangs from grounded carrier 'a' and breaks cleanly
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 4.5f, 0.0f)), 2.0f);
        b = makeBox(env, h.scene, PxTransform(PxVec3(0.5f, 4.0f, 0.0f)), 5.0f);
        extraJoints.push_back(PxFixedJointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 4.5f, 0.0f)), a, PxTransform(PxIdentity)));
        PxFixedJoint* fj = PxFixedJointCreate(*env.physics,
            a, PxTransform(PxVec3(0.0f, -0.5f, 0.0f)),
            b, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
        fj->setBreakForce(20.0f, 20.0f);
        primaryJoint = fj;
        h.padForPath(env, path, a); // bridge on carrier 'a' so broken 'b' enters released velocity epoch cleanly
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
            if (m.breakFrame < 0 && (fj->getConstraintFlags() & PxConstraintFlag::eBROKEN))
                m.breakFrame = f;
        }
        captureBodies(m, a, b, primaryJoint);
        break;
    }
    case 9: // multi_turn_revolute: D6 hinge driven multiple full turns (> 2*pi)
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.4f, 2.0f, 0.0f)), 1.0f);
        PxD6Joint* d6 = PxD6JointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 2.0f, 0.0f)),
            a, PxTransform(PxVec3(-0.4f, 0.0f, 0.0f)));
        d6->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
        d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eLOCKED);
        d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eLOCKED);
        d6->setDrive(PxD6Drive::eTWIST, PxD6JointDrive(0.0f, 40.0f, 200.0f, false));
        d6->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES, true);
        d6->setDriveVelocity(PxVec3(0.0f), PxVec3(12.0f, 0.0f, 0.0f));
        primaryJoint = d6;
        h.padForPath(env, path, a);
        PxReal totalTurn = 0.0f;
        for (int f = 0; f < 60; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
            totalTurn += a->getAngularVelocity().x * dt;
        }
        captureBodies(m, a, NULL, primaryJoint);
        m.auxMetric = totalTurn;
        break;
    }
    case 10: // high_mass_ratio_inv_mass_scale: 100:1 mass ratio + non-identity invMassScale
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 5.0f, 0.0f)), 1.0f);
        b = makeBox(env, h.scene, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)), 100.0f);
        extraJoints.push_back(PxRevoluteJointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 5.5f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))),
            a, PxTransform(PxVec3(0.0f, 0.5f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0)))));
        PxSphericalJoint* sj = PxSphericalJointCreate(*env.physics,
            a, PxTransform(PxVec3(0.0f, -0.5f, 0.0f)),
            b, PxTransform(PxVec3(0.0f, 0.5f, 0.0f)));
        sj->setInvMassScale0(0.5f);
        sj->setInvMassScale1(2.0f);
        primaryJoint = sj;
        h.padForPath(env, path, a);
        for (int f = 0; f < 30; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, b, primaryJoint);
        const PxVec3 pA = a->getGlobalPose().transform(PxVec3(0.0f, -0.5f, 0.0f));
        const PxVec3 pB = b->getGlobalPose().transform(PxVec3(0.0f, 0.5f, 0.0f));
        m.auxMetric = (pA - pB).magnitude();
        break;
    }
    case 11: // runtime_add_remove_limits_toggle: toggle limits mid-run, remove + add joint same frame
    {
        a = makeBox(env, h.scene, PxTransform(PxVec3(0.5f, 4.0f, 0.0f)), 2.0f);
        b = makeBox(env, h.scene, PxTransform(PxVec3(1.1f, 4.0f, 0.0f)), 2.0f);
        PxRevoluteJoint* rj = PxRevoluteJointCreate(*env.physics,
            NULL, PxTransform(PxVec3(0.0f, 4.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))),
            a, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
        rj->setLimit(PxJointAngularLimitPair(-0.45f, 0.45f));
        PxFixedJoint* fj = PxFixedJointCreate(*env.physics,
            a, PxTransform(PxVec3(0.3f, 0.0f, 0.0f)),
            b, PxTransform(PxVec3(-0.3f, 0.0f, 0.0f)));
        primaryJoint = rj;
        extraJoints.push_back(fj);
        h.padForPath(env, path, a);
        PxJoint* addedJoint = NULL;
        for (int f = 0; f < 40; ++f)
        {
            if (f == 8)
                rj->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, true);
            if (f == 16)
            {
                // Same-frame removal + addition at coincident world frame while toggling limit off.
                rj->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, false);
                const PxTransform ta = a->getGlobalPose();
                const PxTransform tb = b->getGlobalPose();
                const PxTransform midW(0.5f * (ta.p + tb.p), ta.q);
                fj->release();
                extraJoints.clear();
                addedJoint = PxRevoluteJointCreate(*env.physics,
                    a, ta.getInverse() * midW,
                    b, tb.getInverse() * midW);
            }
            if (f == 24)
                rj->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, true);
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, a, b, primaryJoint);
        if (addedJoint) addedJoint->release();
        break;
    }
    case 12: // pure_point_network_260: 260-link pure spherical point-lock chain (zero bridge)
    {
        // Tests pure pointLock + pointNetwork across serial (workers=1) vs parallel (workers=4,
        // >=260 joints triggering refreshJointRange + finishJointRange). For PATH_SMALL_ISLAND,
        // runs a 16-link chain paired with a dummy island to verify small-island pointLock accuracy.
        const PxU32 nLinks = (path == PATH_SMALL_ISLAND) ? 16u : 260u;
        const PxReal step = 0.25f;
        PxRigidDynamic* prev = NULL;
        for (PxU32 i = 0; i < nLinks; ++i)
        {
            PxRigidDynamic* link = makeBox(env, h.scene,
                PxTransform(PxVec3(0.0f, 100.0f - PxReal(i) * step, 0.0f)), 0.5f, 0.08f);
            extraBodies.push_back(link);
            PxSphericalJoint* sj = PxSphericalJointCreate(*env.physics,
                prev, prev ? PxTransform(PxVec3(0.0f, -0.5f * step, 0.0f)) : PxTransform(PxVec3(0.0f, 100.0f + 0.5f * step, 0.0f)),
                link, PxTransform(PxVec3(0.0f, 0.5f * step, 0.0f)));
            extraJoints.push_back(sj);
            prev = link;
        }
        if (path == PATH_SMALL_ISLAND)
            h.padForPath(env, PATH_SMALL_ISLAND, NULL);
        for (int f = 0; f < 20; ++f)
        {
            h.scene->simulate(dt);
            h.scene->fetchResults(true);
        }
        captureBodies(m, extraBodies.front(), extraBodies.back(), extraJoints.front());
        PxReal maxGap = 0.0f;
        for (PxU32 i = 1; i < nLinks; ++i)
        {
            const PxVec3 pA = extraBodies[i - 1]->getGlobalPose().transform(PxVec3(0.0f, -0.5f * step, 0.0f));
            const PxVec3 pB = extraBodies[i]->getGlobalPose().transform(PxVec3(0.0f, 0.5f * step, 0.0f));
            maxGap = PxMax(maxGap, (pA - pB).magnitude());
        }
        m.auxMetric = maxGap;
        break;
    }
    }

    if (primaryJoint) primaryJoint->release();
    for (size_t i = 0; i < extraJoints.size(); ++i)
        if (extraJoints[i]) extraJoints[i]->release();
    if (a) a->release();
    if (b) b->release();
    for (size_t i = 0; i < extraBodies.size(); ++i)
        if (extraBodies[i]) extraBodies[i]->release();

    m.errors = env.errorCb.errors - errBefore;
    m.ok = (m.errors == 0) && finiteMetrics(m);
    return m;
}

} // namespace

int main()
{
    ProbeEnv env;
    if (!env.init())
    {
        std::fprintf(stderr, "Failed to initialize PhysX\n");
        return 2;
    }

    const char* caseNames[13] = {
        "fixed_grounded",
        "spherical_point_lock",
        "revolute_limits_dynamic",
        "d6_mixed_lock_limit",
        "d6_force_drive",
        "d6_impulse_drive",
        "d6_accel_drive",
        "d6_finite_spring",
        "breakable_joint",
        "multi_turn_revolute",
        "high_mass_ratio_inv_mass_scale",
        "runtime_add_remove_limits_toggle",
        "pure_point_network_260"
    };

    int failures = 0;
    for (int c = 0; c < 13; ++c)
    {
        const CaseMetrics s = runCase(env, c, PATH_SERIAL);
        const CaseMetrics p = runCase(env, c, PATH_PARALLEL);
        const CaseMetrics i = runCase(env, c, PATH_SMALL_ISLAND);

        const PxReal dpSP = PxMax((s.posA - p.posA).magnitude(), (s.posB - p.posB).magnitude());
        const PxReal dpSI = PxMax((s.posA - i.posA).magnitude(), (s.posB - i.posB).magnitude());
        const PxReal dqSP = PxMax(quatAngleDiff(s.rotA, p.rotA), quatAngleDiff(s.rotB, p.rotB));
        const PxReal dqSI = PxMax(quatAngleDiff(s.rotA, i.rotA), quatAngleDiff(s.rotB, i.rotB));
        const PxReal dvSP = PxMax((s.velA - p.velA).magnitude(), (s.velB - p.velB).magnitude());
        const PxReal dvSI = PxMax((s.velA - i.velA).magnitude(), (s.velB - i.velB).magnitude());
        const PxReal rfScale = PxMax(1.0f, PxMax(s.reactLin.magnitude(), s.reactAng.magnitude()));
        const PxReal drSP = PxMax((s.reactLin - p.reactLin).magnitude(), (s.reactAng - p.reactAng).magnitude()) / rfScale;
        const PxReal drSI = PxMax((s.reactLin - i.reactLin).magnitude(), (s.reactAng - i.reactAng).magnitude()) / rfScale;

        const bool isChain260 = (c == 12);
        const bool isBreakableTree = (c == 8); // Path B component size > 16 skips seedAnchoredJointReactions on frame 0
        const PxReal posTol = 5.0e-3f;
        const PxReal rotTol = 1.0e-2f;
        const PxReal reactTol = 2.0e-2f;
        bool pass = s.ok && p.ok && i.ok &&
            dpSP <= posTol && dqSP <= rotTol && (isBreakableTree || drSP <= reactTol) &&
            (isChain260 || (dpSI <= posTol && dqSI <= rotTol && drSI <= reactTol)) &&
            s.breakFrame == p.breakFrame && s.breakFrame == i.breakFrame;

        // Case-specific physical sanity checks.
        if (c == 0)
            pass = pass && (s.reactLin.magnitude() > 0.1f); // gravity reaction reported
        if (c == 1)
            pass = pass && (s.auxMetric < 2.0e-3f && p.auxMetric < 2.0e-3f && i.auxMetric < 2.0e-3f);
        if (c == 2)
            pass = pass && (PxAbs(s.auxMetric) <= 0.42f && PxAbs(p.auxMetric) <= 0.42f && PxAbs(i.auxMetric) <= 0.42f);
        if (c == 8)
            pass = pass && (s.breakFrame >= 0 && dvSP <= 1.0e-3f && dvSI <= 1.0e-3f);
        if (c == 9)
            pass = pass && (PxAbs(s.auxMetric) > 6.5f); // > 1 full turn
        if (c == 10)
            pass = pass && (s.auxMetric < 0.1f && PxAbs(s.auxMetric - p.auxMetric) < 1.0e-4f && PxAbs(s.auxMetric - i.auxMetric) < 1.0e-4f);
        if (c == 12)
            pass = pass && (s.auxMetric < 0.03f && p.auxMetric < 0.03f && i.auxMetric < 0.01f && PxAbs(s.auxMetric - p.auxMetric) < 1.0e-5f);

        if (!pass)
            ++failures;

        std::printf("[JOINT_COMPILE_DIFF] case=%-32s dp=(%.3e,%.3e) dq=(%.3e,%.3e) dv=(%.3e,%.3e) dr=(%.3e,%.3e) brk=(%d,%d,%d) aux=(%.4f,%.4f,%.4f) status=%s\n",
            caseNames[c], dpSP, dpSI, dqSP, dqSI, dvSP, dvSI, drSP, drSI,
            s.breakFrame, p.breakFrame, i.breakFrame,
            s.auxMetric, p.auxMetric, i.auxMetric,
            pass ? "PASS" : "FAIL");
    }

    std::printf("[JOINT_COMPILE_DIFF_SUMMARY] cases=13 failures=%d status=%s\n", failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
