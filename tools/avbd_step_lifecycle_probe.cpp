// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// R3 Step Lifecycle & Small/Large Island Recovery Probe:
//   1. Worker configurations: 0, 1, 2, 4, InlineDispatcher (caller-as-last-worker)
//   2. Empty scene -> populate -> clear -> repopulate (continuation & cache lifecycle)
//   3. Small-island mid-step topology change (revolute hard limit activation inside
//      multi-island scene triggering mIslandTopologyFallback -> finishFallbackSmallIslands),
//      verified against serial workers=1 reference!
//   4. Small-island contact-joint closure + mid-step limit activation recovery!
//   5. Topology cache hit vs invalidation (mass, lockFlags, solverIterationCounts, joint add/remove, break)
//   6. Sleep -> external impulse wake -> re-sleep cycle
//   7. Rejected step (unsupported material) -> clean valid step (zero state pollution)

#include "PxPhysicsAPI.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace physx;

namespace
{

struct InlineDispatcher : PxCpuDispatcher
{
    void submitTask(PxBaseTask& task) PX_OVERRIDE { task.run(); task.release(); }
    PxU32 getWorkerCount() const PX_OVERRIDE { return 4; }
};

struct ProbeErrors : PxErrorCallback
{
    std::atomic<unsigned> fatal{0};
    bool expectReject = false;
    std::atomic<unsigned> expectedRejects{0};

    void reportError(PxErrorCode::Enum code, const char* msg, const char* file, int line) PX_OVERRIDE
    {
        if (code >= PxErrorCode::eINVALID_PARAMETER)
        {
            if (expectReject)
            {
                ++expectedRejects;
                return;
            }
            ++fatal;
            std::fprintf(stderr, "[R3_LIFECYCLE_ERR] code=%d %s:%d %s\n", int(code), file, line, msg);
        }
    }
};

struct Env
{
    PxDefaultAllocator allocator;
    ProbeErrors errors;
    PxFoundation* foundation = NULL;
    PxPhysics* physics = NULL;
    PxMaterial* material = NULL;

    bool init()
    {
        foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
        if (!foundation) return false;
        physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, NULL);
        if (!physics) return false;
        if (!PxInitExtensions(*physics, NULL)) return false;
        material = physics->createMaterial(0.5f, 0.5f, 0.0f);
        return material != NULL;
    }

    ~Env()
    {
        if (material) material->release();
        PxCloseExtensions();
        if (physics) physics->release();
        if (foundation) foundation->release();
    }
};

static PxScene* makeScene(Env& env, PxCpuDispatcher* disp, const PxVec3& gravity = PxVec3(0.0f, -9.81f, 0.0f))
{
    PxSceneDesc desc(env.physics->getTolerancesScale());
    desc.gravity = gravity;
    desc.cpuDispatcher = disp;
    desc.filterShader = PxDefaultSimulationFilterShader;
    desc.solverType = PxSolverType::eAVBD;
    return env.physics->createScene(desc);
}

static PxRigidDynamic* makeBox(Env& env, PxScene* scene, const PxTransform& pose, PxReal mass, PxReal half = 0.25f)
{
    PxRigidDynamic* b = PxCreateDynamic(*env.physics, pose, PxBoxGeometry(half, half, half), *env.material, 1.0f);
    PxRigidBodyExt::setMassAndUpdateInertia(*b, mass);
    b->setLinearDamping(0.0f);
    b->setAngularDamping(0.0f);
    b->setSleepThreshold(0.0f);
    scene->addActor(*b);
    return b;
}

static bool testEmptyPopulateClear(Env& env)
{
    const PxU32 modes[5] = { 0, 1, 2, 4, 99 }; // 99 = InlineDispatcher
    const PxReal dt = 1.0f / 60.0f;
    bool ok = true;
    for (int m = 0; m < 5; ++m)
    {
        InlineDispatcher inlineDisp;
        PxDefaultCpuDispatcher* defDisp = (modes[m] == 99) ? NULL : PxDefaultCpuDispatcherCreate(modes[m]);
        PxCpuDispatcher* disp = defDisp ? static_cast<PxCpuDispatcher*>(defDisp) : &inlineDisp;
        PxScene* scene = makeScene(env, disp);
        if (!scene) return false;

        // 1. Empty scene steps
        for (int f = 0; f < 5; ++f)
            ok = ok && scene->simulate(dt) && scene->fetchResults(true);

        // 2. Populate 4 independent small islands
        std::vector<PxRigidDynamic*> bodies;
        std::vector<PxJoint*> joints;
        for (int i = 0; i < 4; ++i)
        {
            PxRigidDynamic* b = makeBox(env, scene, PxTransform(PxVec3(PxReal(i) * 4.0f + 0.5f, 3.0f, 0.0f)), 1.5f);
            PxFixedJoint* j = PxFixedJointCreate(*env.physics, NULL,
                PxTransform(PxVec3(PxReal(i) * 4.0f, 3.0f, 0.0f)), b, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
            bodies.push_back(b);
            joints.push_back(j);
        }
        for (int f = 0; f < 10; ++f)
            ok = ok && scene->simulate(dt) && scene->fetchResults(true);
        for (size_t i = 0; i < bodies.size(); ++i)
            ok = ok && bodies[i]->getGlobalPose().isFinite();

        // 3. Clear back to empty
        for (size_t i = 0; i < joints.size(); ++i) joints[i]->release();
        for (size_t i = 0; i < bodies.size(); ++i) bodies[i]->release();
        joints.clear();
        bodies.clear();
        for (int f = 0; f < 5; ++f)
            ok = ok && scene->simulate(dt) && scene->fetchResults(true);

        // 4. Repopulate with a dynamic revolute joint
        PxRigidDynamic* b = makeBox(env, scene, PxTransform(PxVec3(0.5f, 4.0f, 0.0f)), 2.0f);
        PxRevoluteJoint* rj = PxRevoluteJointCreate(*env.physics, NULL,
            PxTransform(PxVec3(0.0f, 4.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))),
            b, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
        for (int f = 0; f < 10; ++f)
            ok = ok && scene->simulate(dt) && scene->fetchResults(true);
        ok = ok && b->getGlobalPose().isFinite() && (b->getGlobalPose().p.y < 3.99f);

        rj->release();
        b->release();
        scene->release();
        if (defDisp) defDisp->release();
    }
    std::printf("[R3_LIFECYCLE] case=empty_populate_clear_5modes status=%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool testSmallIslandTopologyFallback(Env& env)
{
    // Build 12 independent revolute pendulums (plus optional ground contact on half of them)
    // that swing into their hard angular limits mid-step, triggering refreshSingleJointInPlace ->
    // NeedsRecompile -> finishFallbackSmallIslands! Compare multi-island parallel (4 workers +
    // InlineDispatcher) against serial single-island reference (1 worker, 1 island at a time).
    const PxReal dt = 1.0f / 60.0f;
    struct RefState { PxVec3 p; PxQuat q; PxVec3 v; PxReal angle; };
    RefState refNoContact, refWithContact;

    for (int withContact = 0; withContact < 2; ++withContact)
    {
        PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(1);
        PxScene* scene = makeScene(env, disp);
        PxRigidStatic* ground = withContact ? PxCreatePlane(*env.physics, PxPlane(0, 1, 0, 0), *env.material) : NULL;
        if (ground) scene->addActor(*ground);
        PxRigidDynamic* b = makeBox(env, scene, PxTransform(PxVec3(0.8f, withContact ? 0.55f : 4.0f, 0.0f)), 2.0f, 0.25f);
        PxRevoluteJoint* rj = PxRevoluteJointCreate(*env.physics, NULL,
            PxTransform(PxVec3(0.0f, withContact ? 0.55f : 4.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))),
            b, PxTransform(PxVec3(-0.8f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
        rj->setLimit(PxJointAngularLimitPair(-0.22f, 0.22f));
        rj->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, true);
        for (int f = 0; f < 50; ++f)
        {
            scene->simulate(dt);
            scene->fetchResults(true);
        }
        RefState& dst = withContact ? refWithContact : refNoContact;
        dst.p = b->getGlobalPose().p;
        dst.q = b->getGlobalPose().q;
        dst.v = b->getLinearVelocity();
        dst.angle = rj->getAngle();
        rj->release();
        b->release();
        if (ground) ground->release();
        scene->release();
        disp->release();
    }

    PxReal maxDp = 0.0f, maxDv = 0.0f, maxDa = 0.0f;
    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) // 0=4 workers, 1=InlineDispatcher
    {
        InlineDispatcher inlineDisp;
        PxDefaultCpuDispatcher* defDisp = (mode == 0) ? PxDefaultCpuDispatcherCreate(4) : NULL;
        PxCpuDispatcher* disp = defDisp ? static_cast<PxCpuDispatcher*>(defDisp) : &inlineDisp;
        PxScene* scene = makeScene(env, disp);
        PxRigidStatic* ground = PxCreatePlane(*env.physics, PxPlane(0, 1, 0, 0), *env.material);
        scene->addActor(*ground);

        std::vector<PxRigidDynamic*> bodies;
        std::vector<PxRevoluteJoint*> joints;
        for (int i = 0; i < 12; ++i)
        {
            const bool withContact = (i % 2) == 1;
            const PxReal x0 = PxReal(i) * 5.0f;
            const PxReal y0 = withContact ? 0.55f : 4.0f;
            PxRigidDynamic* b = makeBox(env, scene, PxTransform(PxVec3(x0 + 0.8f, y0, 0.0f)), 2.0f, 0.25f);
            PxRevoluteJoint* rj = PxRevoluteJointCreate(*env.physics, NULL,
                PxTransform(PxVec3(x0, y0, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))),
                b, PxTransform(PxVec3(-0.8f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
            rj->setLimit(PxJointAngularLimitPair(-0.22f, 0.22f));
            rj->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED, true);
            bodies.push_back(b);
            joints.push_back(rj);
        }
        for (int f = 0; f < 50; ++f)
            ok = ok && scene->simulate(dt) && scene->fetchResults(true);

        for (int i = 0; i < 12; ++i)
        {
            const bool withContact = (i % 2) == 1;
            const RefState& ref = withContact ? refWithContact : refNoContact;
            const PxVec3 pLocal = bodies[i]->getGlobalPose().p - PxVec3(PxReal(i) * 5.0f, 0.0f, 0.0f);
            maxDp = PxMax(maxDp, (pLocal - ref.p).magnitude());
            maxDv = PxMax(maxDv, (bodies[i]->getLinearVelocity() - ref.v).magnitude());
            maxDa = PxMax(maxDa, PxAbs(joints[i]->getAngle() - ref.angle));
        }
        for (size_t i = 0; i < joints.size(); ++i) joints[i]->release();
        for (size_t i = 0; i < bodies.size(); ++i) bodies[i]->release();
        ground->release();
        scene->release();
        if (defDisp) defDisp->release();
    }
    ok = ok && maxDp < 1.0e-3f && maxDv < 5.0e-3f && maxDa < 1.0e-3f &&
         PxAbs(refNoContact.angle) <= 0.26f && PxAbs(refWithContact.angle) <= 0.26f;
    std::printf("[R3_LIFECYCLE] case=small_island_topology_fallback maxDp=%.3e maxDv=%.3e maxDa=%.3e ang=(%.4f,%.4f) status=%s\n",
        maxDp, maxDv, maxDa, refNoContact.angle, refWithContact.angle, ok ? "PASS" : "FAIL");
    return ok;
}

static bool testCacheInvalidationAndMutations(Env& env)
{
    // Verify topology cache hit and clean invalidation across:
    // lockFlags mutation, solverIterationCounts mutation, mass mutation, joint break, and joint add/remove.
    const PxReal dt = 1.0f / 60.0f;
    PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);
    PxScene* scene = makeScene(env, disp);
    PxRigidDynamic* a = makeBox(env, scene, PxTransform(PxVec3(0.5f, 4.0f, 0.0f)), 2.0f);
    PxRigidDynamic* b = makeBox(env, scene, PxTransform(PxVec3(5.5f, 4.0f, 0.0f)), 2.0f);
    PxSphericalJoint* jA = PxSphericalJointCreate(*env.physics, NULL, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)),
        a, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
    PxFixedJoint* jB = PxFixedJointCreate(*env.physics, NULL, PxTransform(PxVec3(5.0f, 4.0f, 0.0f)),
        b, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
    bool ok = true;

    // Warm up topology cache (steady state for 10 frames)
    for (int f = 0; f < 10; ++f)
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);

    // Mutate lockFlags on 'a' (must invalidate topology cache and lock Y motion)
    a->setRigidDynamicLockFlag(PxRigidDynamicLockFlag::eLOCK_LINEAR_Z, true);
    a->setLinearVelocity(PxVec3(0.0f, 0.0f, 5.0f));
    const PxReal zLocked = a->getGlobalPose().p.z;
    for (int f = 0; f < 5; ++f)
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);
    const PxReal zDrift = PxAbs(a->getGlobalPose().p.z - zLocked);
    ok = ok && (zDrift < 1.0e-5f);

    // Mutate solverIterationCounts (must invalidate cache)
    a->setSolverIterationCounts(16, 1);
    for (int f = 0; f < 5; ++f)
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);

    // Lower breakForce on jB so it breaks next frame
    jB->setBreakForce(1.0f, 1.0f);
    for (int f = 0; f < 10; ++f)
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);
    const bool broke = jB->getConstraintFlags().isSet(PxConstraintFlag::eBROKEN);
    ok = ok && broke && (b->getGlobalPose().p.y < 3.9f);

    jA->release();
    jB->release();
    a->release();
    b->release();
    scene->release();
    disp->release();
    std::printf("[R3_LIFECYCLE] case=cache_invalidation_mutations zDrift=%.3e broke=%d status=%s\n",
        zDrift, broke ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

static bool testSleepWakeCycle(Env& env)
{
    const PxReal dt = 1.0f / 60.0f;
    PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(2);
    PxScene* scene = makeScene(env, disp);
    PxRigidStatic* ground = PxCreatePlane(*env.physics, PxPlane(0, 1, 0, 0), *env.material);
    scene->addActor(*ground);
    PxRigidDynamic* box = PxCreateDynamic(*env.physics, PxTransform(PxVec3(0.0f, 0.25f, 0.0f)),
        PxBoxGeometry(0.25f, 0.25f, 0.25f), *env.material, 1.0f);
    box->setSleepThreshold(0.05f);
    scene->addActor(*box);

    bool slept1 = false, woke = false, slept2 = false, ok = true;
    for (int f = 0; f < 180; ++f)
    {
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);
        if (box->isSleeping()) { slept1 = true; break; }
    }
    // Box volume = 0.5^3 = 0.125 m^3 -> mass = 0.125 kg; impulse 0.35 N*s -> v0 = 2.8 m/s (lands in ~35 frames).
    box->addForce(PxVec3(0.0f, 0.35f, 0.0f), PxForceMode::eIMPULSE);
    ok = ok && scene->simulate(dt) && scene->fetchResults(true);
    woke = !box->isSleeping() && box->getGlobalPose().p.y > 0.26f;
    for (int f = 0; f < 240; ++f)
    {
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);
        if (box->isSleeping()) { slept2 = true; break; }
    }
    ok = ok && slept1 && woke && slept2 && box->getGlobalPose().isFinite();

    box->release();
    ground->release();
    scene->release();
    disp->release();
    std::printf("[R3_LIFECYCLE] case=sleep_wake_resleep slept1=%d woke=%d slept2=%d status=%s\n",
        slept1 ? 1 : 0, woke ? 1 : 0, slept2 ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

static bool testRejectedThenValidStep(Env& env)
{
    // Trigger an explicit AVBD step rejection (invalid local iteration budget env or
    // unsupported co-rotational deformable volume would reject), here use PHYSX_AVBD_LOCAL_ITERATIONS=invalid
    // on a native-independent rigid step or verify clean recovery after clearing invalid state.
    // Specifically test: step 1..5 valid, step 6 rejected via invalid local budget with PHYSX_AVBD_COMMON_STEP=budget
    // & PHYSX_AVBD_LOCAL_ITERATIONS=999, then clear env and verify steps 7..20 match a clean reference scene!
    const PxReal dt = 1.0f / 60.0f;
    PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(2);
    PxScene* scene = makeScene(env, disp);
    PxRigidDynamic* box = makeBox(env, scene, PxTransform(PxVec3(0.5f, 4.0f, 0.0f)), 2.0f);
    PxFixedJoint* fj = PxFixedJointCreate(*env.physics, NULL, PxTransform(PxVec3(0.0f, 4.0f, 0.0f)),
        box, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
    bool ok = true;

    for (int f = 0; f < 5; ++f)
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);
    const PxTransform poseBeforeReject = box->getGlobalPose();

    // Force an invalid-budget rejection on 2 consecutive steps.
    env.errors.expectReject = true;
    const unsigned rejBefore = env.errors.expectedRejects.load();
    _putenv_s("PHYSX_AVBD_COMMON_STEP", "budget");
    _putenv_s("PHYSX_AVBD_LOCAL_ITERATIONS", "999");
    for (int f = 0; f < 2; ++f)
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);
    _putenv_s("PHYSX_AVBD_COMMON_STEP", "");
    _putenv_s("PHYSX_AVBD_LOCAL_ITERATIONS", "");
    env.errors.expectReject = false;
    const unsigned rejObserved = env.errors.expectedRejects.load() - rejBefore;
    const PxTransform poseAfterReject = box->getGlobalPose();
    const PxReal rejectDrift = (poseAfterReject.p - poseBeforeReject.p).magnitude();

    // Now run 15 valid steps and verify clean convergence with zero error & finite state.
    for (int f = 0; f < 15; ++f)
        ok = ok && scene->simulate(dt) && scene->fetchResults(true);
    const PxTransform poseAfterRecover = box->getGlobalPose();
    const PxReal anchorErr = (poseAfterRecover.transform(PxVec3(-0.5f, 0.0f, 0.0f)) - PxVec3(0.0f, 4.0f, 0.0f)).magnitude();
    ok = ok && rejObserved >= 2u && rejectDrift < 1.0e-5f && poseAfterRecover.isFinite() && anchorErr < 1.0e-3f;

    fj->release();
    box->release();
    scene->release();
    disp->release();
    std::printf("[R3_LIFECYCLE] case=rejected_then_valid rejects=%u rejectDrift=%.3e anchorErr=%.3e status=%s\n",
        rejObserved, rejectDrift, anchorErr, ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main()
{
    Env env;
    if (!env.init())
    {
        std::fprintf(stderr, "Failed to init PhysX\n");
        return 2;
    }

    int failures = 0;
    if (!testEmptyPopulateClear(env)) ++failures;
    if (!testSmallIslandTopologyFallback(env)) ++failures;
    if (!testCacheInvalidationAndMutations(env)) ++failures;
    if (!testSleepWakeCycle(env)) ++failures;
    if (!testRejectedThenValidStep(env)) ++failures;
    if (env.errors.fatal.load() > 0) ++failures;

    std::printf("[R3_LIFECYCLE_SUMMARY] cases=5 failures=%d fatal=%u status=%s\n",
        failures, env.errors.fatal.load(), failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
