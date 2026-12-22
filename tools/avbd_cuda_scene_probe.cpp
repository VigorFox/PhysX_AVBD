// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxPhysicsAPI.h"
#include "foundation/PxTime.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#if PX_WINDOWS
#include "foundation/windows/PxWindowsInclude.h"
#include "foundation/PxProfiler.h"
#endif
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace physx;

namespace {
#if PX_WINDOWS
// Opt-in diagnostic for the default dispatcher. Never changes placement.
struct CoordinatorPlacement : PxProfilerCallback
{
    struct Sample
    {
        PxU64 start=0, nodes=0, edges=0;
        DWORD cpu=0;
    };
    static Sample& current()
    {
        thread_local Sample sample;
        return sample;
    }
    void* zoneStart(const char* name, bool, uint64_t) PX_OVERRIDE
    {
        if(name[0]!='A' && name[0]!='I') return NULL;
        Sample& s=current();
        if(!std::strcmp(name,"AVBD.update"))
        {
            s={PxTime::getCurrentCounterValue(),0,0,GetCurrentProcessorNumber()};
            return &s;
        }
        if(!s.start) return NULL;
        PxU64* stamp=NULL;
        if(!std::strcmp(name,"IterateIslandsNodes")) stamp=&s.nodes;
        if(!std::strcmp(name,"IterateIslandsContactEdges")) stamp=&s.edges;
        if(stamp) *stamp=PxTime::getCurrentCounterValue();
        return stamp;
    }
    void zoneEnd(void* data, const char*, bool, uint64_t) PX_OVERRIDE
    {
        if(!data) return;
        Sample& s=current();
        // Explicitly compare the two member addresses before the enclosing object.
        if(data==&s.nodes || data==&s.edges)
        {
            auto& stamp=*static_cast<PxU64*>(data);
            stamp=PxTime::getCurrentCounterValue()-stamp;
            return;
        }
        std::fprintf(stderr,"[AVBD_HOST_COORDINATOR] start=%llu cpuIn=%lu cpuOut=%lu nodeTicks=%llu edgeTicks=%llu\n",
            static_cast<unsigned long long>(s.start),s.cpu,GetCurrentProcessorNumber(),
            static_cast<unsigned long long>(s.nodes),static_cast<unsigned long long>(s.edges));
        s.start=0;
    }
};
#endif

FILE* frameLog=stderr;

struct Errors : PxDefaultErrorCallback
{
	std::atomic<unsigned> count{0};
	void reportError(PxErrorCode::Enum code, const char* text, const char* file, int line) PX_OVERRIDE
	{
		if(code >= PxErrorCode::eINVALID_PARAMETER) ++count;
		PxDefaultErrorCallback::reportError(code, text, file, line);
	}
};

struct Island
{
	PxScene* scene;
	PxRigidStatic* floor;
	PxU32 lastError;
	std::vector<PxRigidDynamic*> bodies;
	std::vector<double> ms;

	void add(PxPhysics& physics, PxMaterial& material, unsigned count)
	{
		for(unsigned i = unsigned(bodies.size()); i < count; ++i)
		{
			// The sphere and one tilted box hit the floor. The others keep
			// rotating in free flight after the batch grows past a CUDA block.
			const bool pair = i == 3 || i == 4;
			const PxVec3 p(2.f * i, pair ? 7.f : (i == 0 || i == 2) ? 1.4f : 3.f, 0);
			const PxTransform pose(p, PxQuat(0.37f, PxVec3(0, 0, 1)));
			PxRigidDynamic* b = i && !pair ? PxCreateDynamic(physics, pose, PxBoxGeometry(.3f, .5f, .4f), material, 1) :
				PxCreateDynamic(physics, pose, PxSphereGeometry(.4f), material, 1);
			b->setSolverIterationCounts(4, 1);
			b->setSleepThreshold(0);
			b->setLinearDamping(0);
			b->setAngularDamping(0);
			if(i)
			{
				b->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, i != 2);
				if(pair) b->setLinearVelocity(PxVec3(i == 3 ? 1.8f : -1.8f, 0, 0));
				else b->setAngularVelocity(PxVec3(.1f, .2f, .3f));
			}
			scene->addActor(*b);
			bodies.push_back(b);
		}
	}

	bool step(PxReal dt, bool splitFetch = false, const char* workload = NULL, PxU32 frame = 0)
	{
		static const bool trace = std::getenv("PHYSX_AVBD_CUDA_HOST_PROFILE") != NULL;
		const PxU64 begin = trace && workload ? PxTime::getCurrentCounterValue() : 0;
		const auto start = std::chrono::steady_clock::now();
		scene->simulate(dt);
		lastError = 0;
		bool ok;
		if(splitFetch)
		{
			const PxContactPairHeader* pairs = NULL;
			PxU32 count = 0;
			ok = scene->fetchResultsStart(pairs, count, true);
			if(ok) scene->fetchResultsFinish(&lastError);
		}
		else ok = scene->fetchResults(true, &lastError);
		ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
		if(begin)
		{
			const PxU64 end = PxTime::getCurrentCounterValue();
			const auto& freq = PxTime::getBootCounterFrequency();
			std::fprintf(frameLog,"[AVBD_FRAME] case=%s frame=%u start=%llu end=%llu tickUs=%.9g\n",
				workload,frame,static_cast<unsigned long long>(begin),static_cast<unsigned long long>(end),
				.01*double(freq.mNumerator)/double(freq.mDenominator));
		}
		return ok && lastError == 0;
	}
	double p95()
	{
		std::sort(ms.begin(), ms.end());
		return ms[(ms.size() * 95 + 99) / 100 - 1];
	}
};
}

namespace {
struct ContactReport : PxSimulationEventCallback
{
	PxRigidActor* watched = NULL;
	PxReal impulse = 0;
	void onContact(const PxContactPairHeader& header,const PxContactPair* pairs,PxU32 count) PX_OVERRIDE
	{
		if(header.actors[0] != watched && header.actors[1] != watched) return;
		for(PxU32 i = 0; i < count; ++i)
		{
			PxContactPairPoint points[8];
			const PxU32 n = pairs[i].extractContacts(points,8);
			for(PxU32 j = 0; j < n; ++j) impulse += PxAbs(points[j].impulse.y);
		}
	}
	void onConstraintBreak(PxConstraintInfo*,PxU32) PX_OVERRIDE {}
	void onWake(PxActor**,PxU32) PX_OVERRIDE {}
	void onSleep(PxActor**,PxU32) PX_OVERRIDE {}
	void onTrigger(PxTriggerPair*,PxU32) PX_OVERRIDE {}
	void onAdvance(const PxRigidBody*const*,const PxTransform*,PxU32) PX_OVERRIDE {}
};
PxFilterFlags notifyContacts(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
	PxPairFlags& flags,const void*,PxU32)
{
	flags = PxPairFlag::eCONTACT_DEFAULT | PxPairFlag::eNOTIFY_TOUCH_FOUND |
		PxPairFlag::eNOTIFY_TOUCH_PERSISTS | PxPairFlag::eNOTIFY_CONTACT_POINTS;
	return PxFilterFlag::eDEFAULT;
}

struct StripResult { PxReal travel; bool pass; PxReal neighborSpeed = 0; };
StripResult runConnected(PxPhysics& physics,PxMaterial& material,PxSceneDesc desc,bool gpu,PxU32 longStrip,bool editStrip)
{
	Island island = {};
	island.scene = physics.createScene(desc);
	if(!island.scene) return {0,false};
	island.floor = PxCreatePlane(physics,PxPlane(0,1,0,0),material);
	island.scene->addActor(*island.floor);
	// Neighboring spheres touch laterally while every sphere slides on
	// the floor. Vary the second length across the CTA capacity boundary.
	for(PxU32 strip=0; strip<2; ++strip)
		for(PxU32 i=0; i<(strip ? longStrip : 12u); ++i)
		{
			auto* b=PxCreateDynamic(physics,PxTransform(PxVec3(.8f*i,.4f,4.f*strip)),PxSphereGeometry(.4f),material,1);
			b->setSolverIterationCounts(4,1);
			b->setSleepThreshold(0); b->setLinearDamping(0); b->setAngularDamping(0);
			b->setLinearVelocity(PxVec3(0,0,.7f));
			island.scene->addActor(*b); island.bodies.push_back(b);
		}
	bool ok=true; PxReal heightError=0, slip=0, travel=0, neighborSpeed=0;
	for(PxU32 f=0; f<40; ++f)
	{
		if(f==5) island.ms.clear();
		if(editStrip && (f==12 || f==24))
		{
			// Split and rejoin a component across the CTA scheduling boundary.
			auto* middle = island.bodies[12+longStrip/2];
			PxTransform pose = middle->getGlobalPose();
			pose.p.x = f==12 ? -4.f : .8f*(longStrip/2);
			middle->setGlobalPose(pose);
		}
		if(editStrip && f==30)
		{
			// Exercise shared endpoint writes after relinking. A uniform slide
			// alone supplies almost no axial impulse to the neighboring sphere.
			auto* first = island.bodies[12];
			first->setLinearVelocity(first->getLinearVelocity()+PxVec3(1,0,0));
		}
		ok &= island.step(1.f/60,false,gpu ? "strip" : NULL,f);
		for(PxU32 i=0; i<island.bodies.size(); ++i)
		{
			const auto& body=*island.bodies[i];
			const auto pose=body.getGlobalPose();
			const auto v=body.getLinearVelocity(), w=body.getAngularVelocity();
			ok &= pose.isFinite() && v.isFinite() && w.isFinite();
			heightError=PxMax(heightError,PxAbs(pose.p.y-.4f));
			if(editStrip && f>=30 && i==13) neighborSpeed=PxMax(neighborSpeed,v.x);
			if(f>30) slip=PxMax(slip,PxAbs(v.z-.4f*w.x));
			if(f==39) travel+=(pose.p.z-(i>=12 ? 4.f : 0.f))/island.bodies.size();
		}
	}
	ok &= heightError<.02f && slip<.03f && travel>.25f && travel<.45f;
	ok &= !editStrip || (neighborSpeed>.01f && neighborSpeed<1.f);
	std::printf("[AVBD_CUDA_CONNECTED] gpu=%u frames=40 heightError=%g lateSlip=%g travel=%g neighborSpeed=%g p95Ms=%.4f pass=%u\n",
		unsigned(gpu),double(heightError),double(slip),double(travel),double(neighborSpeed),island.p95(),unsigned(ok));
	for(auto* b:island.bodies) b->release();
	island.floor->release(); island.scene->release();
	return {travel,ok,neighborSpeed};
}

// Move the last supported sphere from one pair to a different loaded pair,
// then detach it. The other 30 pairs retain their contacts throughout.
StripResult runLocalEdit(PxPhysics& physics, PxMaterial& material, PxSceneDesc desc, bool gpu, PxU32 pairs)
{
	Island island = {};
	island.scene = physics.createScene(desc);
	if(!island.scene) return {0,false};
	island.floor = PxCreatePlane(physics,PxPlane(0,1,0,0),material);
	island.scene->addActor(*island.floor);
	for(PxU32 i = 0; i < 2*pairs; ++i)
	{
		const PxVec3 start(3.f*((i/2)%32)+.8f*(i%2),.4f,3.f*((i/2)/32));
        // Additional rows of boxes exercise multi-point manifolds in parallel.
        const bool box = (i/2)/32 && i/2+1 < pairs && i%2;
        const PxBoxGeometry boxGeometry(.35f,.4f,.35f);
        const PxSphereGeometry sphereGeometry(.4f);
		auto* body = PxCreateDynamic(physics,PxTransform(start),
            box ? static_cast<const PxGeometry&>(boxGeometry) : static_cast<const PxGeometry&>(sphereGeometry),material,1);
		body->setSolverIterationCounts(4,1);
		body->setSleepThreshold(0);
		island.scene->addActor(*body);
		island.bodies.push_back(body);
	}
	bool ok = true;
	PxReal heightError = 0, drift = 0, transmission = 0, freeMotionError = 0;
    std::vector<PxRigidDynamic*> flying;
	for(PxU32 frame = 0; frame < 48; ++frame)
	{
		auto* moved = island.bodies[2*pairs-1];
		if(frame == 12 || frame == 30)
		{
			moved->setGlobalPose(PxTransform(PxVec3(frame == 12 ? -.8f : -5.f,.4f,0)));
			moved->setAngularVelocity(PxVec3(0));
			moved->setLinearVelocity(PxVec3(frame == 12 ? 1.5f : 0.f,0,0));
		}
		if(frame == 36)
		{
			// New four-point manifolds grow the upload packet after existing
			// bodies have already populated its pinned prefix.
			const PxU32 count = pairs>=256 ? 2*pairs : 1;
			for(PxU32 i=0; i<count; ++i)
			{
				const PxTransform pose(PxVec3(-9.f-2.f*(i%32),.4f,2.f*(i/32)));
				auto* added = count==1 ? PxCreateDynamic(physics,pose,PxSphereGeometry(.4f),material,1) :
					PxCreateDynamic(physics,pose,PxBoxGeometry(.35f,.4f,.35f),material,1);
				added->setSolverIterationCounts(4,1);
				added->setSleepThreshold(0);
				island.scene->addActor(*added);
				island.bodies.push_back(added);
                if(pairs>=256 && !(i&1))
                {
                    // Interleave active islands with nodes but no contact edges.
                    auto* freeBody=PxCreateDynamic(physics,PxTransform(pose.p+PxVec3(0,4,0)),PxSphereGeometry(.1f),material,1);
                    freeBody->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
                    freeBody->setLinearVelocity(PxVec3(.6f,0,0));
                    island.scene->addActor(*freeBody);
                    flying.push_back(freeBody);
                }
			}
		}
		if(frame == 42)
		{
			for(auto* body:flying) body->release();
            flying.clear();
			while(island.bodies.size()>2*pairs)
			{
				island.bodies.back()->release();
				island.bodies.pop_back();
			}
		}
		if(gpu && frame == 30)
		{
			const PxTransform before = moved->getGlobalPose();
			auto* context = desc.cudaContextManager->getCudaContext();
			context->setAbortMode(true);
			const bool rejected = !island.step(1.f/60) && island.lastError != 0;
			context->setAbortMode(false);
			ok &= rejected && (moved->getGlobalPose().p-before.p).magnitude() < 1.e-6f;
		}
		ok &= island.step(1.f/60);
        for(PxU32 j=0;j<flying.size();++j)
        {
            const PxVec3 expected(-9.f-2.f*((2*j)%32)+.01f*(frame-35),4.4f,2.f*((2*j)/32));
            freeMotionError=PxMax(freeMotionError,(flying[j]->getGlobalPose().p-expected).magnitude());
        }
		for(PxU32 i = 0; i < island.bodies.size(); ++i)
		{
			const auto p = island.bodies[i]->getGlobalPose().p;
			ok &= p.isFinite() && island.bodies[i]->getLinearVelocity().isFinite();
			heightError = PxMax(heightError,PxAbs(p.y-.4f));
			if(i >= 2 && i < 2*pairs-2) drift = PxMax(drift,PxAbs(p.x-(3.f*((i/2)%32)+.8f*(i%2))));
		}
		if(frame >= 12 && frame < 30)
			transmission = PxMax(transmission,island.bodies[1]->getLinearVelocity().x);
	}
	ok &= heightError < .015f && drift < .005f && transmission > .1f && freeMotionError < .001f;
	std::printf("[AVBD_CUDA_EDIT] gpu=%u frames=48 heightError=%g quietDrift=%g transmitted=%g freeMotionError=%g pass=%u\n",
		unsigned(gpu),double(heightError),double(drift),double(transmission),double(freeMotionError),unsigned(ok));
	for(auto* body : island.bodies) body->release();
	island.floor->release(); island.scene->release();
	return {transmission,ok};
}

struct ReleaseResult { PxReal support, rebound, slide; bool pass; };
ReleaseResult runRelease(PxPhysics& physics, PxMaterial& material, PxSceneDesc desc, bool gpu, bool loaded)
{
	ContactReport report;
	desc.simulationEventCallback = &report;
	desc.filterShader = notifyContacts;
	Island island = {};
	island.scene = physics.createScene(desc);
	if(!island.scene) return {0,0,0,false};
	island.floor = PxCreatePlane(physics,PxPlane(0,1,0,0),material);
	auto* support = PxCreateStatic(physics,PxTransform(PxVec3(0,.5f,0)),PxBoxGeometry(1,.5f,1),material);
	auto* ball = PxCreateDynamic(physics,PxTransform(PxVec3(0,1.4f,0)),PxSphereGeometry(.4f),material,1);
	auto* box = PxCreateDynamic(physics,PxTransform(PxVec3(4,.4f,0)),PxBoxGeometry(.4f,.4f,.4f),material,1);
	island.scene->addActor(*island.floor); island.scene->addActor(*support);
	for(auto* body : {ball,box})
	{
		body->setSolverIterationCounts(4,1);
		body->setLinearDamping(0); body->setAngularDamping(0);
		island.scene->addActor(*body);
	}
	if(loaded)
	{
		// Keep the host assembly batches active while the watched pair sleeps,
		// loses its support, and re-enters the waking contact set.
		for(PxU32 i=0; i<512; ++i)
		{
			const PxVec3 position(2.f*(i%32),.4f,4.f+2.f*(i/32));
			auto* background = PxCreateDynamic(physics,PxTransform(position),PxSphereGeometry(.4f),material,1);
			background->setSolverIterationCounts(4,1);
			background->setSleepThreshold(0);
			island.scene->addActor(*background);
			island.bodies.push_back(background);
		}
	}
	report.watched = ball;
	const PxReal dt = 1.f/60, weightImpulse = ball->getMass()*9.81f*dt;
	bool ok = true;
	PxReal sum = 0; PxU32 loads = 0;
	for(PxU32 i = 0; i < 240; ++i)
	{
		report.impulse = 0; ok &= island.step(dt);
		if(i >= 4 && report.impulse > 0) {sum += report.impulse; ++loads;}
	}
	const bool slept = ball->isSleeping() && box->isSleeping();
	const PxReal restY = ball->getGlobalPose().p.y;
	island.scene->removeActor(*support,true);
	support->release();
	box->setLinearVelocity(PxVec3(3,0,0));
	PxReal rebound = 0, flightImpulse = 0, flightAccelError = 0, lastV = 0;
	bool woke = false; PxU32 flight = 0;
	for(PxU32 i = 0; i < 300; ++i)
	{
		report.impulse = 0; ok &= island.step(dt);
		const PxReal y = ball->getGlobalPose().p.y, v = ball->getLinearVelocity().y;
		if(i < 10 && !ball->isSleeping() && v < -.01f) woke = true;
		if(y > .55f && v < -.2f && i < 25)
		{
			++flight;
			flightImpulse = PxMax(flightImpulse,report.impulse);
			flightAccelError = PxMax(flightAccelError,PxAbs((v-lastV)/dt+9.81f));
		}
		rebound = PxMax(rebound,v); lastV = v;
	}
	const bool settled = ball->isSleeping() && box->isSleeping();
	const PxReal slide = box->getGlobalPose().p.x-4.f, load = loads ? sum/(loads*weightImpulse) : 0;
	ok &= slept && woke && settled && PxAbs(restY-1.4f)<.01f && loads>5 && PxAbs(load-1)<.02f &&
		flight>=10 && flightImpulse<1.e-5f && flightAccelError<.02f && rebound>1 && rebound<2 &&
		slide>.7f && slide<1.6f && PxAbs(ball->getGlobalPose().p.y-.4f)<.01f;
	std::printf("[AVBD_CUDA_RELEASE] gpu=%u supportOverWeight=%g sleep=%u wake=%u sleepAgain=%u "
		"airFrames=%u airImpulse=%g accelerationError=%g rebound=%g slide=%g pass=%u\n",
		unsigned(gpu),double(load),unsigned(slept),unsigned(woke),unsigned(settled),flight,double(flightImpulse),
		double(flightAccelError),double(rebound),double(slide),unsigned(ok));
	for(auto* background : island.bodies) background->release();
	ball->release(); box->release(); island.floor->release(); island.scene->release();
	return {load,rebound,slide,ok};
}
}

int main(int argc, char** argv)
{
	std::setvbuf(stdout, NULL, _IONBF, 0);
    if(argc>7)
    {
        frameLog=std::fopen(argv[7],"w");
        if(!frameLog) return 2;
    }
	PxDefaultAllocator allocator;
	Errors errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
	if(!foundation) return 2;
#if PX_WINDOWS
    static CoordinatorPlacement placement;
    if(std::getenv("PHYSX_AVBD_PROBE_PLACEMENT")) PxSetProfilerCallback(&placement);
#endif
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, PxCudaContextManagerDesc());
	if(!physics || !cuda || !cuda->contextIsValid()) return 2;
	const PxU32 workers = argc > 2 ? PxU32(std::strtoul(argv[2], NULL, 10)) : 4;
	if(workers != 4 && workers != 8) return 2;
	auto* dispatcher = PxDefaultCpuDispatcherCreate(workers);
	PxMaterial* material = physics->createMaterial(.4f, .4f, .35f);
	PxSceneDesc desc(physics->getTolerancesScale());
	desc.cpuDispatcher = dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = PxSolverType::eAVBD;
	desc.gravity = PxVec3(0, -9.81f, 0);
	Island scenes[2] = {};
	for(unsigned i = 0; i < 2; ++i)
	{
		desc.cudaContextManager = i ? cuda : NULL;
		scenes[i].scene = physics->createScene(desc);
		if(!scenes[i].scene) return 2;
		scenes[i].floor = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *material);
		scenes[i].scene->addActor(*scenes[i].floor);
		scenes[i].add(*physics, *material, 2);
	}
	const PxReal dt = 1.f / 60;
	PxReal positionError = 0, velocityError = 0, rotationError = 0, angularError = 0;
	PxReal freeFallError = 0, minHeight = PX_MAX_F32, rebound = 0, boxPeakAngular = 0;
	PxReal pairDrift = 0, pairRelease = 0, minPairDistance = PX_MAX_F32;
	bool pass = true;
	for(unsigned frame = 0; frame < 120; ++frame)
	{
		if(frame == 16)
			for(auto& s : scenes) s.add(*physics, *material, 131);
		// A public axis lock temporarily selects the existing host primal.
		// Contact history must also survive crossing this capability boundary.
		if(frame == 65 || frame == 72)
			for(auto& s : scenes) s.bodies[1]->setRigidDynamicLockFlag(PxRigidDynamicLockFlag::eLOCK_LINEAR_X, frame == 65);
		pass &= scenes[frame & 1].step(dt) && scenes[1 - (frame & 1)].step(dt);
		for(unsigned i = 0; i < scenes[0].bodies.size(); ++i)
		{
			const auto& a = *scenes[0].bodies[i];
			const auto& b = *scenes[1].bodies[i];
			const auto pa = a.getGlobalPose(), pb = b.getGlobalPose();
			pass &= pa.isFinite() && pb.isFinite() && a.getLinearVelocity().isFinite() && b.getLinearVelocity().isFinite()
				&& a.getAngularVelocity().isFinite() && b.getAngularVelocity().isFinite();
			positionError = PxMax(positionError, (pa.p - pb.p).magnitude());
			velocityError = PxMax(velocityError, (a.getLinearVelocity() - b.getLinearVelocity()).magnitude());
			rotationError = PxMax(rotationError, PxMin((pa.q - pb.q).magnitude(), (pa.q + pb.q).magnitude()));
			angularError = PxMax(angularError, (a.getAngularVelocity() - b.getAngularVelocity()).magnitude());
		}
		if(frame >= 16)
		{
			const auto& a = *scenes[1].bodies[3];
			const auto& b = *scenes[1].bodies[4];
			pairDrift = PxMax(pairDrift, (a.getLinearVelocity() + b.getLinearVelocity()).magnitude());
			pairRelease = PxMax(pairRelease, b.getLinearVelocity().x - a.getLinearVelocity().x);
			minPairDistance = PxMin(minPairDistance, b.getGlobalPose().p.x - a.getGlobalPose().p.x);
		}
		const auto& sphere = *scenes[1].bodies[0];
		if(frame >= 16) boxPeakAngular = PxMax(boxPeakAngular, scenes[1].bodies[2]->getAngularVelocity().magnitude());
		minHeight = PxMin(minHeight, sphere.getGlobalPose().p.y);
		rebound = PxMax(rebound, sphere.getLinearVelocity().y);
		if(frame == 11)
			freeFallError = PxAbs(sphere.getGlobalPose().p.y - (1.4f - 9.81f * dt * dt * 12 * 13 / 2));
	}
	pass &= positionError < .002f && velocityError < .02f && rotationError < .001f && angularError < .01f &&
		freeFallError < .001f && minHeight > .37f && minHeight < .43f && rebound > .25f && boxPeakAngular > 1.f;
	pass &= pairDrift < .01f && pairRelease > .5f && minPairDistance > .75f && minPairDistance < .83f;
	std::printf("[AVBD_CUDA_PAIR] momentumPerMass=%g releaseSpeed=%g minDistance=%g\n",
		double(pairDrift), double(pairRelease), double(minPairDistance));
	pass &= errors.count == 0;
	std::printf("[AVBD_CUDA_SCENE] gpu=%s frames=120 workers=%u iterations=4 positionError=%g velocityError=%g "
		"rotationError=%g angularError=%g freeFallError=%g minHeight=%g rebound=%g boxPeakAngular=%g cpuP95Ms=%.4f hybridP95Ms=%.4f\n",
		cuda->getDeviceName(), workers, double(positionError), double(velocityError), double(rotationError), double(angularError),
		double(freeFallError), double(minHeight), double(rebound), double(boxPeakAngular), scenes[0].p95(), scenes[1].p95());
	// Abort a populated batch, then retry. A stale-output or CPU fall-through
	// would rotate the airborne box during the rejected step.
	auto& hybrid = scenes[1];
	for(bool split : { false, true })
	{
		const auto before = hybrid.bodies[1]->getGlobalPose();
		const PxVec3 beforeVelocity = hybrid.bodies[1]->getAngularVelocity();
		const auto supportPose = hybrid.bodies[0]->getGlobalPose();
		const auto supportVelocity = hybrid.bodies[0]->getLinearVelocity();
		const unsigned beforeAbort = errors.count;
		cuda->getCudaContext()->setAbortMode(true);
		const bool rejectedStep = !hybrid.step(dt, split);
		const PxU32 deviceError = hybrid.lastError;
		cuda->getCudaContext()->setAbortMode(false);
		const auto rejected = hybrid.bodies[1]->getGlobalPose();
		const bool held = rejectedStep && deviceError != 0 && before.p == rejected.p && before.q == rejected.q &&
			beforeVelocity == hybrid.bodies[1]->getAngularVelocity() && supportPose == hybrid.bodies[0]->getGlobalPose() &&
			supportVelocity == hybrid.bodies[0]->getLinearVelocity() && errors.count == beforeAbort + 1;
		const bool resumed = hybrid.step(dt, split) && (hybrid.bodies[1]->getGlobalPose().q - before.q).magnitude() > .001f;
		pass &= scenes[0].step(dt, split);
		for(PxU32 i = 0; i < 3; ++i)
		{
			const auto& cpu = *scenes[0].bodies[i];
			const auto& gpu = *hybrid.bodies[i];
			pass &= (cpu.getGlobalPose().p - gpu.getGlobalPose().p).magnitude() < .002f &&
				(cpu.getLinearVelocity() - gpu.getLinearVelocity()).magnitude() < .02f;
		}
		std::printf("[AVBD_CUDA_RETRY] split=%u hardwareError=%u held=%u resumed=%u\n",
			unsigned(split), deviceError, unsigned(held), unsigned(resumed));
		pass &= held && resumed && errors.count == beforeAbort + 1;
	}
	unsigned errorsBefore = errors.count;
	for(auto& s : scenes)
	{
		for(auto* b : s.bodies) b->release();
		s.floor->release();
		s.scene->release();
	}
	// A contact-rich step through the production SDK, including NP, assembly,
	// four colored sweeps, restitution and publication in both measurements.
	desc.flags.clear(PxSceneFlag::eENABLE_GPU_DYNAMICS);
	Island stacks[2] = {};
	const PxU32 columns = argc > 1 ? PxU32(std::strtoul(argv[1], NULL, 10)) : 512;
	if(!columns || columns > 8192) return 2;
	for(PxU32 i = 0; i < 2; ++i)
	{
		desc.cudaContextManager = i ? cuda : NULL;
		auto& stack = stacks[i];
		stack.scene = physics->createScene(desc);
		if(!stack.scene) return 2;
		stack.floor = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *material);
		stack.scene->addActor(*stack.floor);
		for(PxU32 cell = 0; cell < columns; ++cell)
			for(PxU32 layer = 0; layer < 2; ++layer)
			{
				const PxVec3 p(2.f * (cell % 32), .4f + .8f * layer, 2.f * (cell / 32));
				auto* b = PxCreateDynamic(*physics, PxTransform(p), PxSphereGeometry(.4f), *material, 1);
				b->setSolverIterationCounts(4, 1);
				b->setSleepThreshold(0);
				stack.scene->addActor(*b);
				stack.bodies.push_back(b);
			}
	}
	PxReal heightError = 0, peakLateSpeed = 0, lateralDrift = 0;
	for(PxU32 f = 0; f < 90; ++f)
	{
		if(f == 10) for(auto& stack : stacks) stack.ms.clear();
		for(PxU32 j = 0; j < 2; ++j)
		{
			auto& stack = stacks[(f + j) & 1];
			pass &= stack.step(dt,false,&stack == &stacks[1] ? "stack" : NULL,f);
			for(PxU32 i = 0; i < stack.bodies.size(); ++i)
			{
				const auto pose = stack.bodies[i]->getGlobalPose();
				const auto velocity = stack.bodies[i]->getLinearVelocity();
				pass &= pose.isFinite() && velocity.isFinite();
				heightError = PxMax(heightError, PxAbs(pose.p.y - (.4f + .8f * (i % 2))));
				lateralDrift = PxMax(lateralDrift, PxAbs(pose.p.x - 2.f * ((i / 2) % 32)) +
					PxAbs(pose.p.z - 2.f * ((i / 2) / 32)));
				if(f >= 60) peakLateSpeed = PxMax(peakLateSpeed, velocity.magnitude());
			}
		}
	}
	std::printf("[AVBD_CUDA_STACKS] bodies=%u workers=%u frames=90 measured=80 maxHeightError=%g lateralDrift=%g lateSpeed=%g cpuP95Ms=%.4f hybridP95Ms=%.4f\n",
		2 * columns, workers, double(heightError), double(lateralDrift), double(peakLateSpeed), stacks[0].p95(), stacks[1].p95());
	pass &= heightError < .03f && lateralDrift < .01f && peakLateSpeed < .12f;
	for(auto& stack : stacks)
	{
		for(auto* b : stack.bodies) b->release();
		stack.floor->release();
		stack.scene->release();
	}
	desc.cudaContextManager = NULL;
	const PxU32 longStrip = argc > 3 ? PxU32(std::strtoul(argv[3],NULL,10)) : 160;
	if(longStrip < 129 || longStrip > 1024) return 2;
	const bool editStrip = argc > 4 && std::strtoul(argv[4],NULL,10) != 0;
	const auto connectedCPU = runConnected(*physics,*material,desc,false,longStrip,editStrip);
	desc.cudaContextManager = cuda;
	const auto connectedGPU = runConnected(*physics,*material,desc,true,longStrip,editStrip);
	pass &= connectedCPU.pass && connectedGPU.pass && PxAbs(connectedCPU.travel-connectedGPU.travel)<.02f &&
		PxAbs(connectedCPU.neighborSpeed-connectedGPU.neighborSpeed)<=.25f*connectedCPU.neighborSpeed+1.e-4f;
	desc.cudaContextManager = NULL;
	const bool loadedRelease = argc > 6 && std::strtoul(argv[6],NULL,10) != 0;
	const auto releaseCPU = runRelease(*physics,*material,desc,false,loadedRelease);
	desc.cudaContextManager = cuda;
	const auto releaseGPU = runRelease(*physics,*material,desc,true,loadedRelease);
	pass &= releaseCPU.pass && releaseGPU.pass && PxAbs(releaseCPU.rebound-releaseGPU.rebound)<.04f &&
		PxAbs(releaseCPU.slide-releaseGPU.slide)<.05f;
	desc.cudaContextManager = NULL;
	const PxU32 editPairs = argc > 5 ? PxU32(std::strtoul(argv[5],NULL,10)) : 32;
    if(editPairs < 32 || editPairs > 1024) return 2;
	PxSceneDesc editDesc=desc;
    if(std::getenv("PHYSX_AVBD_PROBE_ORDERED_EDITS")) editDesc.flags |= PxSceneFlag::eENABLE_ENHANCED_DETERMINISM;
	const auto editCPU = runLocalEdit(*physics,*material,editDesc,false,editPairs);
	desc.cudaContextManager = cuda;
    editDesc.cudaContextManager=cuda;
	const auto editGPU = runLocalEdit(*physics,*material,editDesc,true,editPairs);
	pass &= editCPU.pass && editGPU.pass && PxAbs(editCPU.travel-editGPU.travel)<.05f;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	// Exercise both accepted controller modes through the same public factory.
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	for(auto solver : { PxSolverType::ePGS, PxSolverType::eTGS, PxSolverType::eAVBD })
	{
		desc.solverType = solver;
		Island native = {};
		native.scene = physics->createScene(desc);
		if(!native.scene) return 2;
		native.floor = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *material);
		native.scene->addActor(*native.floor);
		native.add(*physics, *material, 1);
		for(unsigned f = 0; f < 120; ++f) pass &= native.step(dt);
		const PxReal y = native.bodies[0]->getGlobalPose().p.y;
		pass &= native.scene->getFlags().isSet(PxSceneFlag::eENABLE_GPU_DYNAMICS) && y > .37f && y < .43f;
		const char* solverName = solver == PxSolverType::ePGS ? "pgs" : (solver == PxSolverType::eTGS ? "tgs" : "avbd");
		std::printf("[NATIVE_GPU_SCENE] solver=%s finalHeight=%g\n", solverName, double(y));
		native.bodies[0]->release();
		native.floor->release();
		native.scene->release();
	}
	pass &= errors.count == errorsBefore + 1;
	material->release();
	dispatcher->release();
	physics->release();
	cuda->release();
	foundation->release();
	return pass ? 0 : 1;
}
