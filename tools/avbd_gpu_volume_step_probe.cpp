// Checked mixed-SDK regression. No render loop, PVD or network access.
#include "PxPhysicsAPI.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "cooking/PxCooking.h"
#include <atomic>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "avbd_probe_volume_energy.h"
#include <algorithm>
#include <chrono>
#include <vector>
#include <string>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#else
#include <ctime>
#endif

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

static PxDeformableVolumeMesh* cube(PxPhysics& physics, PxU32 cells, bool embedded, PxU32 collCells = 1)
{
    PxArray<PxVec3> vertices;
    PxArray<PxU32> indices;
    if(cells==1)
    {
        for(PxU32 i=0; i<8; ++i)
            vertices.pushBack(PxVec3((i&1)?1.f:-1.f, (i&2)?6.f:4.f, (i&4)?1.f:-1.f));
        for(PxU32 id : {0,1,2,4, 1,3,2,7, 1,4,5,7, 2,4,6,7, 1,2,4,7}) indices.pushBack(id);
    }
    else
    {
        const PxU32 side=cells+1;
        for(PxU32 z=0;z<side;++z) for(PxU32 y=0;y<side;++y) for(PxU32 x=0;x<side;++x)
            vertices.pushBack(PxVec3(-1,4,-1)+PxVec3(PxReal(x),PxReal(y),PxReal(z))*(2.f/cells));
        for(PxU32 z=0;z<cells;++z) for(PxU32 y=0;y<cells;++y) for(PxU32 x=0;x<cells;++x)
        {
            const PxU32 a=(z*side+y)*side+x, end=a+1+side+side*side;
            const PxU32 ring[]={1,1+side,side,side+side*side,side*side,1+side*side,1};
            for(PxU32 j=0;j<6;++j)
                for(PxU32 id:{a,a+ring[j],a+ring[j+1],end}) indices.pushBack(id);
        }
    }
    PxTetrahedronMeshDesc td(vertices, indices);
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData = true;
    // Deliberately dissimilar collision mesh. Neither a copy of simulation
    // vertices nor freshly baked identity weights can pass this observation.
    PxArray<PxVec3> inner;
    PxArray<PxU32> innerIndices;
    if(collCells<=1)
    {
        for(PxU32 i=0;i<8;++i)
            inner.pushBack(PxVec3((i&1)?.85f:-.85f,(i&2)?5.88f:4.12f,(i&4)?.87f:-.87f));
        for(PxU32 id : {0,1,2,4, 1,3,2,7, 1,4,5,7, 2,4,6,7, 1,2,4,7}) innerIndices.pushBack(id);
    }
    else
    {
        const PxU32 cside=collCells+1;
        for(PxU32 z=0;z<cside;++z) for(PxU32 y=0;y<cside;++y) for(PxU32 x=0;x<cside;++x)
            inner.pushBack(PxVec3(-.85f,4.12f,-.87f)+PxVec3(1.70f*x/collCells,1.76f*y/collCells,1.74f*z/collCells));
        for(PxU32 z=0;z<collCells;++z) for(PxU32 y=0;y<collCells;++y) for(PxU32 x=0;x<collCells;++x)
        {
            const PxU32 a=(z*cside+y)*cside+x, end=a+1+cside+cside*cside;
            const PxU32 ring[]={1,1+cside,cside,cside+cside*cside,cside*cside,1+cside*cside,1};
            for(PxU32 j=0;j<6;++j)
                for(PxU32 id:{a,a+ring[j],a+ring[j+1],end}) innerIndices.pushBack(id);
        }
    }
    PxTetrahedronMeshDesc small(inner,innerIndices);
    return PxCreateDeformableVolumeMesh(params, td, embedded?small:td, PxDeformableVolumeSimulationDataDesc(), physics.getPhysicsInsertionCallback());
}

static double cpuMs()
{
#ifdef _WIN32
    FILETIME a,b,k,u;
    CHECK(GetProcessTimes(GetCurrentProcess(),&a,&b,&k,&u));
    const auto ticks=[](FILETIME t){return (PxU64(t.dwHighDateTime)<<32)+t.dwLowDateTime;};
    return double(ticks(k)+ticks(u))*.0001;
#else
    return 1000.*std::clock()/CLOCKS_PER_SEC;
#endif
}

int main(int argc,char** argv)
{
    std::setvbuf(stdout,nullptr,_IONBF,0);
    const PxU32 workers=argc>1?PxU32(std::atoi(argv[1])):4;
    const std::string mode=argc>2?argv[2]:"strain";
    const bool plane=mode=="plane" || mode=="plane-release";
    const bool release=mode=="plane-release" || mode=="box-release";
    const bool slide=mode=="box-slide", tilt=mode=="box-tilt", coexist=mode=="box-coexist";
    const bool support=plane || release || slide || tilt || coexist || mode=="box" || mode=="box-embedded";
    const bool disabled=mode=="disabled-gravity", embeddedMesh=mode=="embedded" || mode=="box-embedded";
    const bool gravity=mode=="gravity" || support, compressed=mode=="compression-release" || mode=="embedded", strain=mode=="strain";
    const bool retry=mode=="contact-retry";
    const bool reject=mode=="material" || mode=="contact" || mode=="inverted" || mode=="self" || mode=="limit" || mode=="ccd" || mode=="budget" || mode=="rebind";
    if(!reject && !retry && !disabled && !gravity && !strain && !compressed && mode!="rest" && mode!="flight") return 2;
    const bool moving=retry || strain || mode=="flight" || reject;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    PxCudaContextManagerDesc cudaDesc;
    auto* manager=PxCreateCudaContextManager(*foundation,cudaDesc);
    CHECK(manager && manager->contextIsValid());
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    CHECK(physics && PxInitExtensions(*physics,nullptr));
    auto* dispatcher=PxDefaultCpuDispatcherCreate(workers);
    PxSceneDesc desc(physics->getTolerancesScale());
    desc.cpuDispatcher=dispatcher;
    desc.cudaContextManager=manager;
    desc.solverType=PxSolverType::eAVBD;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=(disabled || gravity)?PxVec3(0,-9.81f,0):PxVec3(0);
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    auto* scene=physics->createScene(desc);
    CHECK(scene && scene->getSolverType()==PxSolverType::eAVBD && scene->getCudaContextManager()==manager);
    const PxU32 cells=argc>3?PxU32(std::atoi(argv[3])):1;
    const PxU32 collCells=argc>4?PxU32(std::atoi(argv[4])):1;
    CHECK(cells>0 && cells<=20);
    auto* mesh=cube(*physics,cells,embeddedMesh,collCells);
    auto* material=physics->createDeformableVolumeMaterial(2.e4f,.3f,slide?.5f:0.f,0.f);
    CHECK(mesh && material);
    material->setMaterialModel(mode=="material"?PxDeformableVolumeMaterialModel::eCO_ROTATIONAL:PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
    auto* volume=physics->createDeformableVolume(*manager);
    auto* shape=physics->createShape(PxTetrahedronMeshGeometry(mesh->getCollisionMesh()),&material,1,true,PxShapeFlag::eSIMULATION_SHAPE);
    CHECK(shape && volume && volume->attachShape(*shape) && volume->attachSimulationMesh(*mesh->getSimulationMesh(),*mesh->getDeformableVolumeAuxData()));
    shape->release();
    volume->setLinearDamping(0);
    if(disabled)volume->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
    volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,mode!="self");
    if(mode=="limit")volume->setMaxLinearVelocity(.1f);
    if(mode=="ccd")volume->setDeformableBodyFlag(PxDeformableBodyFlag::eENABLE_SPECULATIVE_CCD,true);
    volume->setSolverIterationCounts(mode=="budget"?3:4,1);
    PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
    PxDeformableVolumeExt::allocateAndInitializeHostMirror(*volume,manager,p,v,c,r);
    PxDeformableVolumeExt::updateMass(*volume,100.f,50.f,p);
    const auto* sim=mesh->getSimulationMesh();
    const PxU32 n=sim->getNbVertices(),nc=mesh->getCollisionMesh()->getNbVertices();
    const PxVec3 velocity=slide?PxVec3(1,0,0):moving?PxVec3(.5f,-.25f,.2f):PxVec3(0);
    const PxQuat rotation=support?PxQuat(tilt?.14f:0.f,PxVec3(0,0,1)):PxQuat(.51f,PxVec3(1,2,3).getNormalized());
    const auto axis=rotation.rotate(PxVec3(0,1,0));
    const auto vec=[](const PxVec3& x){return PxVec3d(x.x,x.y,x.z);};
    std::vector<PxVec4> start,embedded(nc);
    double mass=0;
    PxVec3d center0(0);
    for(PxU32 i=0;i<n;++i)
    {
        PxVec3 x=p[i].getXYZ()-PxVec3(0,5,0);
        if(compressed)x.y*=.85f;
        if(strain){x.x*=1.05f;x.z*=.98f;x.y+=.08f*x.x*x.z;}
        if(mode=="inverted")x.y=-x.y;
        x=rotation.rotate(x)+PxVec3(3,4,2);
        p[i]=PxVec4(x,p[i].w);
        v[i]=PxVec4(velocity,p[i].w);
        start.push_back(p[i]);
        mass+=1./p[i].w;
        center0+=vec(x)/double(p[i].w);
    }
    center0/=mass;
    PxDeformableVolumeExt::updateEmbeddedCollisionMesh(*volume,p,c);
    PxDeformableVolumeExt::copyToDevice(*volume,PxDeformableVolumeDataFlag::eALL,p,v,c,r);
    PxRigidStatic* obstacle=nullptr;
    PxRigidStatic* coFloor=nullptr;
    PxRigidDynamic* coA=nullptr;
    PxRigidDynamic* coB=nullptr;
    PxFixedJoint* coJoint=nullptr;
    PxReal floorY=PX_MAX_F32;
    for(PxU32 i=0;i<nc;++i)floorY=PxMin(floorY,c[i].y-.05f);
    if(support)
    {
        const PxReal friction=slide?.5f:0.f;
        auto* mat=physics->createMaterial(friction,friction,0);
        obstacle=plane ? PxCreatePlane(*physics,PxPlane(0,1,0,-floorY),*mat) :
            PxCreateStatic(*physics,PxTransform(PxVec3(3,floorY-.5f,2)),PxBoxGeometry(4,.5f,4),*mat);
        CHECK(obstacle && scene->addActor(*obstacle));
        if(coexist)
        {
            coFloor=PxCreateStatic(*physics,PxTransform(PxVec3(25.f,0.f,0.f)),PxBoxGeometry(6.f,0.5f,6.f),*mat);
            coA=PxCreateDynamic(*physics,PxTransform(PxVec3(24.4f,2.0f,0.f)),PxBoxGeometry(0.4f,0.4f,0.4f),*mat,1.f);
            coB=PxCreateDynamic(*physics,PxTransform(PxVec3(25.6f,2.0f,0.f)),PxBoxGeometry(0.4f,0.4f,0.4f),*mat,1.f);
            CHECK(coFloor && coA && coB);
            coA->setSolverIterationCounts(4,1);
            coB->setSolverIterationCounts(4,1);
            scene->addActor(*coFloor);
            scene->addActor(*coA);
            scene->addActor(*coB);
            coJoint=PxFixedJointCreate(*physics,coA,PxTransform(PxVec3(0.6f,0.f,0.f)),coB,PxTransform(PxVec3(-0.6f,0.f,0.f)));
            CHECK(coJoint);
        }
        mat->release();
    }
    if(mode=="contact" || retry)
    {
        auto* mat=physics->createMaterial(0,0,0);
        obstacle=PxCreateStatic(*physics,PxTransform(PxVec3(3,2.7f,2)),PxBoxGeometry(3,.65f,3),*mat);
        CHECK(obstacle && scene->addActor(*obstacle));
        mat->release();
    }
    CHECK(scene->addActor(*volume));
    CHECK(!errors.invalid && !errors.unexpected);
    const auto read=[&](){
        PxScopedCudaLock lock(*manager);
        auto* ctx=manager->getCudaContext();
        CHECK(!ctx->memcpyDtoH(p,reinterpret_cast<CUdeviceptr>(volume->getSimPositionInvMassBufferD()),n*sizeof(*p)));
        CHECK(!ctx->memcpyDtoH(v,reinterpret_cast<CUdeviceptr>(volume->getSimVelocityBufferD()),n*sizeof(*v)));
        CHECK(!ctx->memcpyDtoH(c,reinterpret_cast<CUdeviceptr>(volume->getPositionInvMassBufferD()),nc*sizeof(*c)));
    };
    if(retry)
    {
        CHECK(scene->simulate(1.f/60) && scene->fetchResults(true) && errors.invalid==1);
        read();
        for(PxU32 i=0;i<n;++i) CHECK(p[i]==start[i] && v[i].getXYZ()==velocity);
        obstacle->release();
        obstacle=nullptr;
        errors.invalid=0;
    }
    if(mode=="rebind")
    {
        CHECK(scene->simulate(1.f/60) && scene->fetchResults(true) && !errors.invalid);
        read();
        scene->removeActor(*volume);
        for(PxU32 i=0;i<n;++i){p[i]=start[i];v[i]=PxVec4(velocity,p[i].w);}
        PxDeformableVolumeExt::updateEmbeddedCollisionMesh(*volume,p,c);
        PxDeformableVolumeExt::copyToDevice(*volume,PxDeformableVolumeDataFlag::eALL,p,v,c,r);
        CHECK(scene->addActor(*volume));
    }
    double minJ=1,peakMotion=0,peakCom=0,peakP=0,height=0,peakK=0,embedding=0;
    const auto energy=[&](){
        double k=0;
        for(PxU32 i=0;i<n;++i) k+=.5*vec(v[i].getXYZ()).magnitudeSquared()/double(p[i].w);
        peakK=PxMax(peakK,k);
        return k+avbdProbeVolumeEnergy(*sim,p,2.e4,.3,minJ);
    };
    const double initial=energy();
    double peakEnergy=initial;
    const auto acceleration=disabled?PxVec3d(0):vec(desc.gravity);
    const PxReal dt=1.f/60;
    bool finite=true,unchanged=true;
    std::vector<double> wall;
    double cpu=0;
    const PxU32 endLoad=tilt?210u:180u;
    const PxU32 totalFrames=reject?1u:(release?(endLoad+60u):endLoad);
    double gapMin=PX_MAX_F64,ratio=0,tailSpeed=0,unload=0,finalX=0,baseVx=0,comX60=0,comXEnd=0;
    const double g=-double(desc.gravity.y);
    const double available=initial+mass*g*(center0.y-floorY);
    double maximum=available;
    PxVec3d last=vec(velocity);
    const bool trace=std::getenv("PHYSX_AVBD_VOLUME_TRACE")!=nullptr;
    for(PxU32 f=1;f<=totalFrames;++f)
    {
        if(release && f==endLoad+1)
        {
            obstacle->release();
            obstacle=nullptr;
        }
        using Clock=std::chrono::steady_clock;
        const double before=cpuMs();
        const auto begin=Clock::now();
        const bool ok=scene->simulate(dt) && scene->fetchResults(true);
        wall.push_back(std::chrono::duration<double,std::milli>(Clock::now()-begin).count());
        cpu+=cpuMs()-before;
        read();
        PxDeformableVolumeExt::updateEmbeddedCollisionMesh(*volume,p,embedded.data());
        for(PxU32 i=0;i<nc;++i)
        {
            finite &= c[i].isFinite();
            embedding=PxMax(embedding,double((c[i].getXYZ()-embedded[i].getXYZ()).magnitude()));
        }
        PxVec3d center(0),momentum(0);
        const auto translation=vec(velocity)*(f*double(dt))+acceleration*(.5*double(dt)*dt*f*(f+1));
        const auto expected=vec(velocity)+acceleration*(f*double(dt));
        double lo=PX_MAX_F64,hi=-PX_MAX_F64;
        for(PxU32 i=0;i<n;++i)
        {
            finite &= p[i].isFinite() && v[i].isFinite() && p[i].w==start[i].w;
            unchanged &= p[i]==start[i] && v[i].getXYZ()==velocity;
            center+=vec(p[i].getXYZ())/double(p[i].w);
            momentum+=vec(v[i].getXYZ())/double(p[i].w);
            peakMotion=PxMax(peakMotion,(vec(p[i].getXYZ())-vec(start[i].getXYZ())-translation).magnitude());
            const double y=axis.dot(p[i].getXYZ());
            lo=PxMin(lo,y);hi=PxMax(hi,y);
        }
        height=PxMax(height,(hi-lo)/2.);
        peakCom=PxMax(peakCom,(center/mass-center0-translation).magnitude());
        peakP=PxMax(peakP,(momentum/mass-expected).magnitude()/PxMax(.1,expected.magnitude()));
        const double current=energy();
        peakEnergy=PxMax(peakEnergy,current);
        if(support)
        {
            double gap=PX_MAX_F64;
            for(PxU32 i=0;i<nc;++i)gap=PxMin(gap,double(c[i].y)-floorY);
            const auto mean=momentum/mass;
            const auto response=(mean-last-acceleration*double(dt))/(g*dt);
            const double mechanical=current+g*(center.y-mass*floorY);
            maximum=PxMax(maximum,mechanical);
            if(f<=endLoad)
            {
                gapMin=PxMin(gapMin,gap);
                if(f>endLoad-30)
                {
                    ratio+=response.y/30;
                    tailSpeed=PxMax(tailSpeed,PxAbs(mean.y));
                }
            }
            else unload=PxMax(unload,response.magnitude());
            if(f==60) comX60=center.x/mass;
            if(f==endLoad)
            {
                comXEnd=center.x/mass;
                double sumVx=0; PxU32 baseCount=0;
                for(PxU32 i=0;i<n;++i)
                    if(double(p[i].y)-floorY<=1.e-3){ sumVx+=PxAbs(double(v[i].x)); ++baseCount; }
                baseVx=baseCount ? (sumVx/baseCount) : PxAbs(mean.x);
            }
            finalX=mean.x;
            last=mean;
            if(trace)std::printf("[SUPPORT_FRAME] frame=%u gap=%g centerY=%g vy=%g vx=%g normal=%g tangent=%g energy=%g minJ=%g\n",
                f,gap,center.y/mass,mean.y,mean.x,response.y,response.x,mechanical/available,minJ);
        }
        if(!ok)finite=false;
        if(!ok || errors.invalid || errors.unexpected) break;
    }
    std::sort(wall.begin(),wall.end());
    bool coexistOk=true;
    if(coexist && coA && coB)
    {
        const PxVec3 pa=coA->getGlobalPose().transform(PxVec3(0.6f,0.f,0.f));
        const PxVec3 pb=coB->getGlobalPose().transform(PxVec3(-0.6f,0.f,0.f));
        const PxReal fixErr=(pa-pb).magnitude();
        const PxReal yA=coA->getGlobalPose().p.y;
        coexistOk=pa.isFinite() && pb.isFinite() && fixErr<0.02f && yA>0.85f && yA<1.05f;
        std::printf("[VOLUME_RIGID_COEXIST] yA=%.6g fixErr=%.6g status=%s\n",double(yA),double(fixErr),coexistOk?"PASS":"FAIL");
    }
    const bool pass=finite && !errors.unexpected && embedding<1.e-5 && coexistOk &&
        (support ? !errors.invalid && wall.size()==totalFrames && minJ>0 && gapMin>=-.001 &&
            PxAbs(ratio-1)<.05 && tailSpeed<.1 && unload<.005 && maximum<=1.05*available &&
            (!slide || (baseVx<.05 && PxAbs(comXEnd-comX60)<.30)) :
        reject ? errors.invalid>0 && unchanged :
        !errors.invalid && wall.size()==totalFrames && minJ>0 && peakCom<.001 && peakP<.005 &&
        ((compressed || strain)?peakMotion>.01:peakMotion<.001) && (gravity || peakEnergy<=1.05*initial+.001) &&
        (!compressed || (height>1.02 && peakK>.25*initial)));
    if(support)std::printf("[STATIC_SUPPORT] gapMin=%.9g supportRatio=%.9g tailSpeed=%.9g unload=%.9g vx=%.9g baseVx=%.9g comDriftX=%.9g energyRatio=%.9g minJ=%.9g\n",
        gapMin,ratio,tailSpeed,unload,finalX,baseVx,PxAbs(comXEnd-comX60),maximum/available,minJ);
    std::printf("[GPU_VOLUME] mode=%s workers=%u frames=%zu nodes=%u collisionNodes=%u com=%.8g momentum=%.8g shape=%.8g minJ=%.8g initial=%.8g peak=%.8g height=%.8g kineticFraction=%.8g embedding=%.8g unchanged=%d invalid=%d p95=%.5g cpu=%.5g status=%s\n",
        mode.c_str(),workers,wall.size(),n,nc,peakCom,peakP,peakMotion,minJ,initial,peakEnergy,height,compressed?peakK/initial:0.,embedding,int(unchanged),errors.invalid.load(),
        wall[(95*(wall.size()-1))/100],cpu/wall.size(),pass?"PASS":"FAIL");
    if(coJoint) coJoint->release();
    if(coA) coA->release();
    if(coB) coB->release();
    if(coFloor) coFloor->release();
    if(obstacle) obstacle->release();
    volume->release();mesh->release();material->release();
    for(auto* ptr:{p,v,c,r}) { PX_EXT_PINNED_MEMORY_FREE(*manager,ptr); }
    scene->release();dispatcher->release();PxCloseExtensions();physics->release();manager->release();foundation->release();
    return pass && !errors.unexpected && errors.invalid==(reject?1:0) ? 0:1;
}
