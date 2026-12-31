#include "PxPhysicsAPI.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
using namespace physx;

struct Errors : PxErrorCallback {
  unsigned count = 0, frame = 0;
  void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override {
    if (code != PxErrorCode::eDEBUG_INFO) {
      ++count;
      std::fprintf(stderr, "frame=%u %s:%d %s\n", frame, file, line, message);
    }
  }
};

int main(int argc, char** argv) {
  const bool tgs = argc > 1 && std::strcmp(argv[1], "tgs") == 0;
  const unsigned seed = argc > 2 ? unsigned(std::atoi(argv[2])) : 0;
  const unsigned frames = argc > 3 ? unsigned(std::atoi(argv[3])) : 8000;
  const int only = argc > 4 ? std::atoi(argv[4]) : -1;
  const float launchDistance = argc > 5 ? float(std::atof(argv[5])) : 12.f;
  PxDefaultAllocator allocator; Errors errors;
  PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
  PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
  PxInitExtensions(*physics, nullptr);
  PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(2);
  PxSceneDesc desc(physics->getTolerancesScale());
  desc.gravity = PxVec3(0,-9.81f,0); desc.cpuDispatcher = dispatcher;
  desc.solverType = tgs ? PxSolverType::eTGS : PxSolverType::eAVBD;
  desc.filterShader = PxDefaultSimulationFilterShader;
  PxScene* scene = physics->createScene(desc);
  PxMaterial* material = physics->createMaterial(.5f,.5f,.6f);
  scene->addActor(*PxCreatePlane(*physics,PxPlane(0,1,0,0),*material));
  std::vector<PxRigidDynamic*> bodies;
  std::vector<PxJoint*> joints;
  for (int chain=0; chain<5; ++chain) {
    if (only >= 0 && only != chain) continue;
    PxRigidDynamic* previous = nullptr;
    for (unsigned i=0; i<5; ++i) {
      auto* body = PxCreateDynamic(*physics, PxTransform(PxVec3(2.f+i*4,20,-10.f*chain)),
          PxBoxGeometry(2,.5f,.5f),*material,1.f);
      const PxTransform a = i ? PxTransform(PxVec3(2,0,0)) : PxTransform(PxVec3(0,20,-10.f*chain));
      const PxTransform b(PxVec3(-2,0,0));
      PxJoint* joint = nullptr;
      if (chain==0) {
        auto* j=PxSphericalJointCreate(*physics,previous,a,body,b);
        j->setLimitCone(PxJointLimitCone(PxPi/4,PxPi/4));
        j->setSphericalJointFlag(PxSphericalJointFlag::eLIMIT_ENABLED,true); joint=j;
      } else if (chain==1) {
        auto* j=PxFixedJointCreate(*physics,previous,a,body,b);
        j->setBreakForce(1000,100000);
        j->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES,true);
        j->setConstraintFlag(PxConstraintFlag::eDISABLE_PREPROCESSING,true); joint=j;
      } else if (chain==2) {
        auto* j=PxD6JointCreate(*physics,previous,a,body,b);
        j->setAngularDriveConfig(PxD6AngularDriveConfig::eSLERP);
        j->setMotion(PxD6Axis::eSWING1,PxD6Motion::eFREE);
        j->setMotion(PxD6Axis::eSWING2,PxD6Motion::eFREE);
        j->setMotion(PxD6Axis::eTWIST,PxD6Motion::eFREE);
        j->setDrive(PxD6Drive::eSLERP,PxD6JointDrive(0,1000,FLT_MAX,true)); joint=j;
      } else if (chain==3) {
        auto* j=PxPrismaticJointCreate(*physics,previous,a,body,b);
        j->setLimit(PxJointLinearLimitPair(-2,2,PxSpring(0,0)));
        j->setPrismaticJointFlag(PxPrismaticJointFlag::eLIMIT_ENABLED,true); joint=j;
      } else {
        auto* j=PxRevoluteJointCreate(*physics,previous,a,body,b);
        j->setLimit(PxJointAngularLimitPair(-PxPi/4,PxPi/4));
        j->setRevoluteJointFlag(PxRevoluteJointFlag::eLIMIT_ENABLED,true); joint=j;
      }
      scene->addActor(*body); bodies.push_back(body); joints.push_back(joint); previous=body;
    }
  }
  const unsigned chainBodies = unsigned(bodies.size());
  int result=0;
  // Account for energy introduced by each launch before simulate(). Bodies
  // are never removed, so changes in E - supplied measure internal work.
  double supplied = 0;
  for (const auto* body : bodies)
    supplied += body->getMass() * 9.81 * body->getGlobalPose().p.y;
  std::printf("frame,max_position,max_v,max_w,kinetic,errors,potential,supplied,shots\n");
  for (unsigned frame=0; frame<frames; ++frame) {
    errors.frame=frame;
    if (frame>=120 && (frame-120)%120==0 && (frame-120)/120<14) {
      const unsigned shot=(frame-120)/120;
      const unsigned target=(seed+shot)% (chainBodies/5);
      const PxVec3 direction=PxVec3(.15f*float(int(seed%3)-1),.05f*float(int(shot%3)-1),-1).getNormalized();
      const PxVec3 aim=bodies[target*5+2]->getGlobalPose().p+PxVec3(0,.25f,0);
      auto* ball=PxCreateDynamic(*physics,PxTransform(aim-direction*launchDistance),PxSphereGeometry(3),*material,10);
      ball->setAngularDamping(.5f); ball->setLinearVelocity(direction*200);
      supplied += ball->getMass() * (.5 * double(ball->getLinearVelocity().magnitudeSquared()) +
                                     9.81 * ball->getGlobalPose().p.y);
      scene->addActor(*ball); bodies.push_back(ball);
    }
    scene->simulate(1.f/60);
    if (!scene->fetchResults(true)) {result=2;break;}
    float p=0,v=0,w=0; double ke=0, pe=0;
    bool finite=true;
    for (auto* body:bodies) {
      const auto pose=body->getGlobalPose();
      const auto lv=body->getLinearVelocity(),av=body->getAngularVelocity();
      finite &= pose.isValid() && lv.isFinite() && av.isFinite();
      p=PxMax(p,pose.p.magnitude()); v=PxMax(v,lv.magnitude()); w=PxMax(w,av.magnitude());
      pe += body->getMass() * 9.81 * pose.p.y;
      const auto localW=pose.q.rotateInv(av);
      ke+=.5*body->getMass()*double(lv.magnitudeSquared())+.5*double(localW.dot(body->getMassSpaceInertiaTensor().multiply(localW)));
    }
    std::printf("%u,%.9g,%.9g,%.9g,%.12g,%u,%.12g,%.12g,%u\n",frame,p,v,w,ke,errors.count,
        pe,supplied,unsigned(bodies.size())-chainBodies);
    if (!finite || !std::isfinite(ke) || errors.count) {
      for(unsigned i=0;i<bodies.size();++i) {
        const auto p0=bodies[i]->getGlobalPose().p,lv=bodies[i]->getLinearVelocity(),av=bodies[i]->getAngularVelocity();
        std::fprintf(stderr,"body=%u p=(%g,%g,%g) v=(%g,%g,%g) w=(%g,%g,%g)\n",i,p0.x,p0.y,p0.z,lv.x,lv.y,lv.z,av.x,av.y,av.z);
      }
      result=1; break;
    }
  }
  for (auto* joint:joints) joint->release();
  scene->release(); material->release(); dispatcher->release();
  PxCloseExtensions(); physics->release(); foundation->release();
  return result;
}
