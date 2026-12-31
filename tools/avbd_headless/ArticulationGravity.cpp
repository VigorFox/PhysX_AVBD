// SPDX-License-Identifier: BSD-3-Clause
#include "ProbeChecks.h"
int main() {
    PxDefaultAllocator allocator;Errors errors;
    PxFoundation* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    PxPhysics* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale(),false,nullptr);
    PxDefaultCpuDispatcher* dispatcher=PxDefaultCpuDispatcherCreate(2);
    PxSceneDesc desc(physics->getTolerancesScale());desc.solverType=PxSolverType::eAVBD;
    desc.gravity=PxVec3(0,-9.81f,0);desc.cpuDispatcher=dispatcher;desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eDISABLE_SLEEPING;
    PxScene* scene=physics->createScene(desc);
    PxArticulationReducedCoordinate* art=physics->createArticulationReducedCoordinate();
    art->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
    PxArticulationLink* root=art->createLink(nullptr,PxTransform(PxVec3(0,3,0)));
    PxArticulationLink* child=art->createLink(root,PxTransform(PxVec3(0,3,0)));
    PxArticulationLink* links[]={root,child};
    for(PxArticulationLink* link:links) {
        link->setMass(1);link->setMassSpaceInertiaTensor(PxVec3(1));
        link->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
    }
    PxArticulationJointReducedCoordinate* joint=child->getInboundJoint();
    joint->setJointType(PxArticulationJointType::ePRISMATIC);
    joint->setMotion(PxArticulationAxis::eX,PxArticulationMotion::eFREE);
    const PxTransform frame(PxQuat(PxPiDivTwo,PxVec3(0,0,1)));
    joint->setParentPose(frame);joint->setChildPose(frame);
    if(!scene->addArticulation(*art)) return 1;
    bool pass=true;art->wakeUp();
    for(int i=0;i<120 && pass;++i){scene->simulate(1.f/60);pass=scene->fetchResults(true);}
    const PxVec3 disabled=child->getGlobalPose().p;
    pass=pass && (disabled-PxVec3(0,3,0)).magnitude()<1e-4f;
    child->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,false);art->wakeUp();
    bool fetched=true;
    for(int i=0;i<30 && fetched;++i){scene->simulate(1.f/60);fetched=scene->fetchResults(true);}
    const PxVec3 enabled=child->getGlobalPose().p;
    pass=pass && fetched && disabled.y-enabled.y>.5f && (root->getGlobalPose().p-PxVec3(0,3,0)).magnitude()<1e-5f;
    std::printf("ARTICULATION_FLAGS disabledY=%g enabledY=%g result=%s\n",disabled.y,enabled.y,pass?"PASS":"FAIL");
    scene->removeArticulation(*art);art->release();scene->release();dispatcher->release();physics->release();foundation->release();
    return pass && errors.count.load()==0 ? 0 : 1;
}
