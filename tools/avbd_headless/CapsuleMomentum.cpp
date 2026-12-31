// A spinning capsule exchanges angular momentum with unit-mass particles.
#include "ProbeChecks.h"
#include <cstring>
int main(int argc, char** argv) {
  const bool control = argc == 2 && std::strcmp(argv[1], "free") == 0;
  const bool reverse = argc == 2 && std::strcmp(argv[1], "reverse") == 0;
  if(argc != 1 && !control && !reverse) return 2;

  try {
    PxDefaultAllocator allocator;Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale(),false,nullptr);
    require(physics && PxInitExtensions(*physics,nullptr),"physics");
    auto* dispatcher=PxDefaultCpuDispatcherCreate(4);
    PxSceneDesc sceneDesc(physics->getTolerancesScale());
    sceneDesc.gravity=PxVec3(0);sceneDesc.cpuDispatcher=dispatcher;
    sceneDesc.filterShader=PxDefaultSimulationFilterShader;sceneDesc.solverType=PxSolverType::eAVBD;

    auto* scene=physics->createScene(sceneDesc);require(scene,"scene");
    const PxU32 side=13,count=side*side;
    std::vector<PxVec3> vertices;std::vector<PxU32> triangles;
    for(PxU32 z=0;z<side;++z) for(PxU32 x=0;x<side;++x)
      vertices.push_back(PxVec3(PxReal(x),0,PxReal(z)));
    for(PxU32 z=0;z+1<side;++z) for(PxU32 x=0;x+1<side;++x) {
      const PxU32 a=z*side+x;
      for(PxU32 v:{a,a+side,a+1,a+side,a+side+1,a+1}) triangles.push_back(v);
    }
    PxTriangleMeshDesc desc;desc.points.count=count;desc.points.stride=sizeof(PxVec3);desc.points.data=vertices.data();
    desc.triangles.count=PxU32(triangles.size()/3);desc.triangles.stride=3*sizeof(PxU32);desc.triangles.data=triangles.data();
    PxCookingParams params(physics->getTolerancesScale());params.buildGPUData=false;params.buildTriangleAdjacencies=true;
    auto* mesh=PxCreateTriangleMesh(params,desc,physics->getPhysicsInsertionCallback());require(mesh && mesh->getNbVertices()==count,"mesh");
    auto* material=physics->createDeformableSurfaceMaterial(1e6f,.3f,0,.02f,0);
    auto* surface=physics->createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
    PxDeformableSurfaceMaterial* materials[]={material};
    auto* shape=physics->createShape(PxTriangleMeshGeometry(mesh),materials,1,true);
    require(shape && surface->attachShape(*shape),"surface shape");shape->release();
    auto* positions=surface->getPositionInvMassBufferH();auto* velocities=surface->getVelocityBufferH();
    auto* rest=surface->getRestPositionBufferH();
    require(positions && velocities && rest,"host buffers");
    for(PxU32 i=0;i<count;++i) {
      positions[i]=PxVec4(mesh->getVertices()[i],1.0f);
      velocities[i]=PxVec4(0.0f);rest[i]=PxVec4(mesh->getVertices()[i],0);
    }
    surface->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);surface->setLinearDamping(0);
    surface->setSettlingThreshold(0);surface->setSettlingDamping(0);surface->setSleepThreshold(0);
    surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    surface->setSolverIterationCounts(8);surface->markDirty(PxDeformableSurfaceDataFlag::eALL);
    require(scene->addActor(*surface),"surface added");
    auto* rigidMaterial=physics->createMaterial(0,0,0);
    // The low tip starts 25 mm above an interior vertex. A 2 degree
    // rotation crosses the sheet without wrapping the orientation.
    // Mirror the swing, offset the tip into a face and change the inertia
    // for a sustained contact independent of the vertex-aligned first hit.
    const float sign=reverse ? -1.f : 1.f;
    const float x=reverse ? 5.28f-.8660254f : 5.8660254f;
    auto* rigid=PxCreateDynamic(*physics,PxTransform(PxVec3(x,control ? 4.f : .625f,reverse ? 5.15f : 5.f),
        PxQuat(sign*PxPi/6,PxVec3(0,0,1))),
        PxCapsuleGeometry(.1f,1.0f),*rigidMaterial,10);
    require(rigid && PxRigidBodyExt::setMassAndUpdateInertia(*rigid,reverse ? 4.f : 10.f),"rigid");
    rigid->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);rigid->setAngularDamping(0);
    rigid->setMaxAngularVelocity(300);rigid->setAngularVelocity(PxVec3(0,0,sign*PxPi/90*60));
    rigid->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_X|PxRigidDynamicLockFlag::eLOCK_LINEAR_Y|
        PxRigidDynamicLockFlag::eLOCK_LINEAR_Z|PxRigidDynamicLockFlag::eLOCK_ANGULAR_X|PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y);
    rigid->setSolverIterationCounts(16,1);require(scene->addActor(*rigid),"rigid added");
    const PxVec3 pivot=rigid->getGlobalPose().p;
    const auto rigidInertia=[&]() {
      const PxMat33 rotation(rigid->getGlobalPose().q);
      return rotation*PxMat33::createDiagonal(rigid->getMassSpaceInertiaTensor())*rotation.getTranspose();
    };
    const PxVec3 incomingW=rigid->getAngularVelocity();
    const double incomingL=(rigidInertia()*incomingW).z;
    const double incomingEnergy=.5*double(incomingW.dot(rigidInertia()*incomingW));
    PxReal peakDisplacement=0;
    double peakError=0,peakRatio=0;
    for(unsigned frame=0;frame<(reverse?10u:1u);++frame) {
      scene->simulate(1.0f/60);require(scene->fetchResults(true),"fetch");
      PxReal maximum=0;double outgoingL=0,outgoingEnergy=0;
      for(PxU32 i=0;i<count;++i) {
        require(positions[i].isFinite() && velocities[i].isFinite(),"finite parallel state");
        maximum=PxMax(maximum,(positions[i].getXYZ()-mesh->getVertices()[i]).magnitude());
        outgoingL+=double((positions[i].getXYZ()-pivot).cross(velocities[i].getXYZ()).z);
        outgoingEnergy+=.5*double(velocities[i].getXYZ().magnitudeSquared());
      }
      const PxVec3 outgoingW=rigid->getAngularVelocity();
      outgoingL+=double((rigidInertia()*outgoingW).z);
      outgoingEnergy+=.5*double(outgoingW.dot(rigidInertia()*outgoingW));
      const double relativeError=std::abs(outgoingL-incomingL)/std::abs(incomingL);
      std::printf("maxDisplacement=%g relativeError=%g energyRatio=%g\n", double(maximum),relativeError,outgoingEnergy/incomingEnergy);
      require(errors.count==0 && (control ? maximum<1e-4f : maximum>1e-4f) && surface->getWorldBounds().isValid(),"finite renewed contact response");
      require(relativeError<=1e-3 && outgoingEnergy<=incomingEnergy*1.001,"contact impulses preserve momentum and do not increase kinetic energy");
      peakDisplacement=PxMax(peakDisplacement,maximum);
      peakError=PxMax(peakError,relativeError);
      peakRatio=PxMax(peakRatio,outgoingEnergy/incomingEnergy);
    }
    scene->removeActor(*surface);surface->release();rigid->release();mesh->release();material->release();rigidMaterial->release();
    scene->release();dispatcher->release();PxCloseExtensions();physics->release();foundation->release();
    std::printf("CAPSULE_MOMENTUM nodes=%u workers=4 displacement=%.9g momentumRelativeError=%.9g energyRatio=%.9g result=PASS\n",
        count,double(peakDisplacement),peakError,peakRatio);
    return 0;
  } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
