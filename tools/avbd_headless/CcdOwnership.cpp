// Public API regression: AVBD has one collision response owner regardless of CCD flags.
#include "ProbeChecks.h"
#include "extensions/PxRaycastCCD.h"
#include <algorithm>

struct Events : PxSimulationEventCallback, PxCCDContactModifyCallback {
    unsigned ccd = 0, modified = 0, discrete = 0;
    void onConstraintBreak(PxConstraintInfo*, PxU32) override {}
    void onWake(PxActor**, PxU32) override {}
    void onSleep(PxActor**, PxU32) override {}
    void onTrigger(PxTriggerPair*, PxU32) override {}
    void onAdvance(const PxRigidBody* const*, const PxTransform*, PxU32) override {}
    void onCCDContactModify(PxContactModifyPair*, PxU32 count) override { modified += count; }
    void onContact(const PxContactPairHeader&, const PxContactPair* pairs, PxU32 count) override {
        for(PxU32 i=0; i<count; ++i) {
            if(pairs[i].events & PxPairFlag::eNOTIFY_TOUCH_CCD) ++ccd;
            if(pairs[i].events & PxPairFlag::eNOTIFY_TOUCH_FOUND) ++discrete;
        }
    }
};
static PxFilterFlags filter(PxFilterObjectAttributes, PxFilterData a,
    PxFilterObjectAttributes, PxFilterData b, PxPairFlags& flags, const void*, PxU32) {
    flags = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eNOTIFY_TOUCH_FOUND;
    if((a.word0 | b.word0) & 8)
        flags |= PxPairFlag::eDETECT_CCD_CONTACT | PxPairFlag::eNOTIFY_TOUCH_CCD;
    return PxFilterFlag::eDEFAULT;
}
struct Sample { PxTransform pose; PxVec3 linear, angular; };
static std::vector<Sample> simulate(PxPhysics& physics, PxCpuDispatcher& dispatcher,
    PxMaterial& material, unsigned mask, unsigned& discrete) {
    Events events;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.solverType=PxSolverType::eAVBD; desc.gravity=PxVec3(0);
    desc.cpuDispatcher=&dispatcher; desc.filterShader=filter;
    desc.simulationEventCallback=&events; desc.ccdContactModifyCallback=&events;
    if(mask & 1) desc.flags |= PxSceneFlag::eENABLE_CCD | PxSceneFlag::eDISABLE_CCD_RESWEEP;
    PxScene* scene=physics.createScene(desc); require(scene,"scene");
    PxRigidStatic* wall=PxCreateStatic(physics,PxTransform(PxVec3(0)),PxBoxGeometry(.1f,2,2),material);
    PxRigidDynamic* mover=PxCreateDynamic(physics,PxTransform(PxVec3(-2,0,0)),PxSphereGeometry(.2f),material,1);
    require(wall && mover,"actors");
    mover->setLinearDamping(0); mover->setAngularDamping(0);
    mover->setWakeCounter(10);
    mover->setLinearVelocity(PxVec3(12,0,0));
    PxShape* shape=nullptr; mover->getShapes(&shape,1); require(shape,"shape");
    auto bodyFlags = [&](unsigned mode) {
        PxRigidBodyFlags flags;
        if(mode & 2) flags |= PxRigidBodyFlag::eENABLE_CCD | PxRigidBodyFlag::eENABLE_CCD_FRICTION |
            PxRigidBodyFlag::eENABLE_CCD_MAX_CONTACT_IMPULSE;
        if(mode & 4) flags |= PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD;
        mover->setRigidBodyFlags(flags);
        require(mover->getRigidBodyFlags()==flags,"body flag readback");
        PxFilterData data; data.word0=mode; shape->setSimulationFilterData(data);
    };
    bodyFlags(mask);
    require(scene->addActor(*wall) && scene->addActor(*mover),"add actors");
    {
        RaycastCCDManager raycast(scene);
        require(raycast.registerRaycastCCDObject(mover,shape),"raycast registration");
        std::vector<Sample> samples;
        for(unsigned frame=0; frame<40; ++frame) {
            // Both initial flags and changes on a live/contacting body must be inert.
            if(frame==4 || frame==8 || frame==18 || frame==20) {
                bodyFlags((frame==4 || frame==18) ? 0 : mask);
                require(scene->resetFiltering(*mover),"refilter");
            }
            if(frame==25) { mover->putToSleep(); require(mover->isSleeping(),"explicit sleep"); }
            if(frame==26) { mover->wakeUp(); require(!mover->isSleeping(),"explicit wake"); }
            if(frame==30) { scene->removeActor(*mover); require(scene->addActor(*mover),"readd"); }
            scene->simulate(1.f/60); require(scene->fetchResults(true),"fetch");
            const PxTransform before=mover->getGlobalPose();
            if(mask & 16) raycast.doRaycastCCD(true);
            const PxTransform pose=mover->getGlobalPose();
            require((pose.p-before.p).magnitude()<1e-7f,"post-fetch raycast changed AVBD pose");
            require(pose.isFinite() && mover->getLinearVelocity().isFinite() && mover->getAngularVelocity().isFinite(),"non-finite sample");
            // An all-off reference must still respond to the wall through OGC.
            require(pose.p.x<0,"OGC wall crossing");
            samples.push_back({pose,mover->getLinearVelocity(),mover->getAngularVelocity()});
            PxSimulationStatistics stats; scene->getSimulationStatistics(stats);
            for(unsigned a=0;a<PxGeometryType::eGEOMETRY_COUNT;++a)
                for(unsigned b=0;b<PxGeometryType::eGEOMETRY_COUNT;++b)
                    require(stats.nbCCDPairs[a][b]==0,"AVBD CCD pairs");
        }
        require(events.ccd==0 && events.modified==0,"AVBD CCD callback");
        require(events.discrete>0,"ordinary contact notifications missing");
        discrete=events.discrete;
        require(raycast.unregisterRaycastCCDObject(mover,shape),"unregister");
        mover->release(); wall->release(); scene->release();
        return samples;
    }
}
static void raycastOwnership(PxPhysics& physics, PxCpuDispatcher& dispatcher,
    PxMaterial& material, PxSolverType::Enum solver) {
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.solverType=solver; desc.gravity=PxVec3(0); desc.cpuDispatcher=&dispatcher;
    desc.filterShader=PxDefaultSimulationFilterShader;
    PxScene* scene=physics.createScene(desc); require(scene,"raycast scene");
    auto* wall=PxCreateStatic(physics,PxTransform(PxVec3(0)),PxBoxGeometry(.1f,2,2),material);
    auto* actor=PxCreateDynamic(physics,PxTransform(PxVec3(-2,0,0)),PxSphereGeometry(.2f),material,1);
    require(wall && actor && scene->addActor(*wall) && scene->addActor(*actor),"raycast actors");
    PxShape* shape=nullptr; actor->getShapes(&shape,1);
    {
        RaycastCCDManager manager(scene); require(manager.registerRaycastCCDObject(actor,shape),"register");
        scene->simulate(1.f/60); require(scene->fetchResults(true),"raycast fetch");
        // Force a crossing after simulation to expose a second pose writer even
        // when OGC would already stop the corresponding simulated trajectory.
        actor->setGlobalPose(PxTransform(PxVec3(2,0,0)));
        manager.doRaycastCCD(true);
        const float x=actor->getGlobalPose().p.x;
        const bool pass=solver==PxSolverType::eAVBD ? std::abs(x-2)<1e-7f : x<-.1f;
        std::printf("RAYCAST_OWNER solver=%d x=%.9g result=%s\n",int(solver),double(x),pass?"PASS":"FAIL");
        require(pass,"raycast owner contract");
        require(manager.unregisterRaycastCCDObject(actor,shape),"unregister");
    }
    actor->release(); wall->release(); scene->release();
}
int main() {
    try {
        PxDefaultAllocator allocator; Errors errors;
        PxFoundation* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
        require(foundation,"foundation");
        PxPhysics* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale(),false,nullptr);
        require(physics && PxInitExtensions(*physics,nullptr),"physics");
        auto* dispatcher=PxDefaultCpuDispatcherCreate(2);
        auto* material=physics->createMaterial(0,0,0);
        float maxError=0; unsigned baselineEvents=0;
        const auto baseline=simulate(*physics,*dispatcher,*material,0,baselineEvents);
        for(unsigned mask=1;mask<32;++mask) {
            unsigned events=0;
            const auto samples=simulate(*physics,*dispatcher,*material,mask,events);
            require(events==baselineEvents,"CCD flags changed ordinary events");
            for(size_t i=0;i<samples.size();++i) {
                maxError=std::max(maxError,(samples[i].pose.p-baseline[i].pose.p).magnitude());
                maxError=std::max(maxError,1.f-std::abs(samples[i].pose.q.dot(baseline[i].pose.q)));
                maxError=std::max(maxError,(samples[i].linear-baseline[i].linear).magnitude());
                maxError=std::max(maxError,(samples[i].angular-baseline[i].angular).magnitude());
            }
        }
        std::printf("OGC_CCD_FLAGS variants=32 maxError=%.9g discreteEvents=%u\n",double(maxError),baselineEvents);
        require(maxError<1e-5f,"CCD flags affected AVBD trajectory");
        raycastOwnership(*physics,*dispatcher,*material,PxSolverType::eAVBD);
        raycastOwnership(*physics,*dispatcher,*material,PxSolverType::eTGS);
        raycastOwnership(*physics,*dispatcher,*material,PxSolverType::ePGS);
        require(errors.count==0,"SDK errors");
        material->release(); dispatcher->release(); PxCloseExtensions(); physics->release(); foundation->release();
        std::puts("OGC_CCD_POLICY result=PASS"); return 0;
    } catch(const std::exception& error) { std::fprintf(stderr,"OGC_CCD_POLICY FAIL %s\n",error.what()); return 1; }
}
