// Verification probe for per-scene PxAvbdConfig multi-scene isolation (P3),
// dynamic GPU/CPU hardware & capacity limits (P0), unified iteration budgets &
// cloth eDISABLE_SELF_COLLISION (P1), and dimensionless penalty / PBF tuning (P2).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxParticleExt.h"

using namespace physx;

namespace
{
struct ProbeErrorCallback : public PxErrorCallback
{
	int errorCount = 0;
	int invalidOpCount = 0;
	bool suppressExpectedInvalidOp = false;

	void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override
	{
		if (code == PxErrorCode::eINVALID_OPERATION)
		{
			++invalidOpCount;
			if (suppressExpectedInvalidOp)
				return;
		}
		if (code >= PxErrorCode::eINVALID_PARAMETER)
		{
			++errorCount;
			std::fprintf(stderr, "[PX_ERR %d] %s (%s:%d)\n", int(code), message, file, line);
		}
	}
};

struct ScopedAssertCapture : public PxAssertHandler
{
	PxAssertHandler& prev;
	int count = 0;
	ScopedAssertCapture() : prev(PxGetAssertHandler()) { PxSetAssertHandler(*this); }
	~ScopedAssertCapture() { PxSetAssertHandler(prev); }
	void operator()(const char*, const char*, int, bool& ignore) override { ++count; ignore = true; }
};

static void setEnvVar(const char* name, const char* val)
{
#ifdef _WIN32
	_putenv_s(name, val ? val : "");
#else
	if (val && val[0]) setenv(name, val, 1);
	else unsetenv(name);
#endif
}

struct Runtime
{
	PxDefaultAllocator alloc;
	ProbeErrorCallback err;
	PxFoundation* foundation = nullptr;
	PxPhysics* physics = nullptr;
	PxCudaContextManager* cuda = nullptr;
	PxDefaultCpuDispatcher* dispatcher = nullptr;

	bool init()
	{
		foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, err);
		if (!foundation) return false;
		physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, nullptr);
		if (!physics) return false;
		PxCudaContextManagerDesc desc;
		cuda = PxCreateCudaContextManager(*foundation, desc);
		if (!cuda || !cuda->contextIsValid()) return false;
		dispatcher = PxDefaultCpuDispatcherCreate(4);
		return dispatcher != nullptr;
	}

	void release()
	{
		if (dispatcher) { dispatcher->release(); dispatcher = nullptr; }
		if (physics) { physics->release(); physics = nullptr; }
		if (cuda) { cuda->release(); cuda = nullptr; }
		if (foundation) { foundation->release(); foundation = nullptr; }
	}
};

static bool stepN(PxScene& scene, int steps, PxReal dt = 1.0f / 60.0f)
{
	for (int i = 0; i < steps; ++i)
	{
		scene.simulate(dt);
		if (!scene.fetchResults(true))
			return false;
	}
	return true;
}

static PxArticulationReducedCoordinate* makeSimpleArtic(PxPhysics& physics, PxMaterial& mat, PxReal y)
{
	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	PxArticulationLink* root = art->createLink(nullptr, PxTransform(PxVec3(0.0f, y, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*root, PxBoxGeometry(0.2f, 0.2f, 0.2f), mat);
	PxRigidBodyExt::updateMassAndInertia(*root, 1.0f);
	PxArticulationLink* child = art->createLink(root, PxTransform(PxVec3(0.5f, y, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*child, PxBoxGeometry(0.2f, 0.2f, 0.2f), mat);
	PxRigidBodyExt::updateMassAndInertia(*child, 1.0f);
	PxArticulationJointReducedCoordinate* j = child->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
	j->setParentPose(PxTransform(PxVec3(0.25f, 0.0f, 0.0f)));
	j->setChildPose(PxTransform(PxVec3(-0.25f, 0.0f, 0.0f)));
	return art;
}

// Case 1: Single-process multi-scene isolation under hostile global env vars (CPU & GPU).
static bool testMultiSceneIsolation(Runtime& rt)
{
	// Poison process environment with conflicting/invalid legacy vars.
	setEnvVar("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "0");
	setEnvVar("PHYSX_AVBD_COMMON_STEP", "invalid_legacy_mode");
	setEnvVar("PHYSX_AVBD_LOCAL_ITERATIONS", "9999");
	setEnvVar("PHYSX_AVBD_CPU_ISA", "scalar");

	PxMaterial* mat = rt.physics->createMaterial(0.5f, 0.5f, 0.0f);
	const int errStart = rt.err.errorCount;

	// Create 2 concurrent CPU AVBD scenes with DIFFERENT per-scene PxAvbdConfig
	PxSceneDesc cpuDescA(rt.physics->getTolerancesScale());
	cpuDescA.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	cpuDescA.cpuDispatcher = rt.dispatcher;
	cpuDescA.filterShader = PxDefaultSimulationFilterShader;
	cpuDescA.solverType = PxSolverType::eAVBD;
	cpuDescA.avbdConfig.maxCpuWorkers = 2u;
	cpuDescA.avbdConfig.cpuIsaMode = PxAvbdCpuIsaMode::eAUTO;
	// Default: eENABLE_FEATHERSTONE_COUPLING is ON, eALLOW_ENVIRONMENT_OVERRIDES is OFF.

	PxSceneDesc cpuDescB = cpuDescA;
	cpuDescB.avbdConfig.flags.clear(PxAvbdConfigFlag::eENABLE_FEATHERSTONE_COUPLING);
	cpuDescB.avbdConfig.maxCpuWorkers = 1u;
	cpuDescB.avbdConfig.cpuIsaMode = PxAvbdCpuIsaMode::eSCALAR;

	PxScene* cpuA = rt.physics->createScene(cpuDescA);
	PxScene* cpuB = rt.physics->createScene(cpuDescB);

	// Create 2 concurrent GPU AVBD scenes with DIFFERENT per-scene PxAvbdConfig
	PxSceneDesc gpuDescA(rt.physics->getTolerancesScale());
	gpuDescA.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	gpuDescA.cpuDispatcher = rt.dispatcher;
	gpuDescA.cudaContextManager = rt.cuda;
	gpuDescA.filterShader = PxDefaultSimulationFilterShader;
	gpuDescA.solverType = PxSolverType::eAVBD;
	gpuDescA.broadPhaseType = PxBroadPhaseType::eGPU;
	gpuDescA.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	gpuDescA.avbdConfig.gpuMaxCoopBlocks = 32u;

	PxSceneDesc gpuDescB = gpuDescA;
	gpuDescB.avbdConfig.flags.clear(PxAvbdConfigFlag::eENABLE_FEATHERSTONE_COUPLING);
	gpuDescB.avbdConfig.gpuMaxCoopBlocks = 16u;

	PxScene* gpuA = rt.physics->createScene(gpuDescA);
	PxScene* gpuB = rt.physics->createScene(gpuDescB);

	bool ok = (cpuA && cpuB && gpuA && gpuB);

	// Verify getAvbdConfig round-trip isolation across all 4 scenes
	if (ok)
	{
		ok &= (cpuA->getAvbdConfig().maxCpuWorkers == 2u);
		ok &= (cpuB->getAvbdConfig().maxCpuWorkers == 1u);
		ok &= (cpuA->getAvbdConfig().cpuIsaMode == PxAvbdCpuIsaMode::eAUTO);
		ok &= (cpuB->getAvbdConfig().cpuIsaMode == PxAvbdCpuIsaMode::eSCALAR);
		ok &= (gpuA->getAvbdConfig().gpuMaxCoopBlocks == 32u);
		ok &= (gpuB->getAvbdConfig().gpuMaxCoopBlocks == 16u);
	}

	// Scene A (CPU & GPU) MUST accept articulations despite PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE=0 in env!
	PxArticulationReducedCoordinate* artCpuA = makeSimpleArtic(*rt.physics, *mat, 2.0f);
	PxArticulationReducedCoordinate* artCpuB = makeSimpleArtic(*rt.physics, *mat, 2.0f);
	PxArticulationReducedCoordinate* artGpuA = makeSimpleArtic(*rt.physics, *mat, 2.0f);
	PxArticulationReducedCoordinate* artGpuB = makeSimpleArtic(*rt.physics, *mat, 2.0f);

	const bool addedCpuA = cpuA->addArticulation(*artCpuA);
	const bool addedGpuA = gpuA->addArticulation(*artGpuA);

	// Scene B (CPU & GPU) opted out via per-scene PxAvbdConfig -> MUST reject articulations cleanly!
	rt.err.suppressExpectedInvalidOp = true;
	const int invBefore = rt.err.invalidOpCount;
	bool addedCpuB = true;
	bool addedGpuB = true;
	{
		ScopedAssertCapture cap;
		addedCpuB = cpuB->addArticulation(*artCpuB);
		addedGpuB = gpuB->addArticulation(*artGpuB);
	}
	const int invDelta = rt.err.invalidOpCount - invBefore;
	rt.err.suppressExpectedInvalidOp = false;

	// Step all 4 concurrent scenes interleaved in the same process
	for (int s = 0; s < 15 && ok; ++s)
	{
		ok &= stepN(*cpuA, 1);
		ok &= stepN(*cpuB, 1);
		ok &= stepN(*gpuA, 1);
		ok &= stepN(*gpuB, 1);
	}

	// Verify runtime setAvbdConfig works per-scene without touching siblings
	PxAvbdConfig updated = gpuA->getAvbdConfig();
	updated.gpuMaxCoopBlocks = 48u;
	gpuA->setAvbdConfig(updated);
	ok &= (gpuA->getAvbdConfig().gpuMaxCoopBlocks == 48u);
	ok &= (gpuB->getAvbdConfig().gpuMaxCoopBlocks == 16u);
	ok &= stepN(*gpuA, 5);

	const int errDelta = rt.err.errorCount - errStart;

	artCpuA->release();
	artCpuB->release();
	artGpuA->release();
	artGpuB->release();
	cpuA->release();
	cpuB->release();
	gpuA->release();
	gpuB->release();
	mat->release();

	// Clean env back
	setEnvVar("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE", "");
	setEnvVar("PHYSX_AVBD_COMMON_STEP", "");
	setEnvVar("PHYSX_AVBD_LOCAL_ITERATIONS", "");
	setEnvVar("PHYSX_AVBD_CPU_ISA", "");

	const bool pass = ok && addedCpuA && addedGpuA && !addedCpuB && !addedGpuB && invDelta >= 2 && errDelta == 0;
	std::printf("[CASE 1] multi_scene_isolation: %s (cpuA=%d gpuA=%d cpuB=%d gpuB=%d inv=%d err=%d)\n",
		pass ? "PASS" : "FAIL", int(addedCpuA), int(addedGpuA), int(addedCpuB), int(addedGpuB), invDelta, errDelta);
	return pass;
}

// Case 2: GPU pure-rigid AVBD honors per-actor solverIterationCounts (pos & vel).
static bool testGpuRigidIterationCounts(Runtime& rt)
{
	auto runStack = [&](PxU32 posIters, PxU32 velIters, PxReal& outTopY, PxReal& outDrift) -> bool
	{
		PxSceneDesc desc(rt.physics->getTolerancesScale());
		desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
		desc.cpuDispatcher = rt.dispatcher;
		desc.cudaContextManager = rt.cuda;
		desc.filterShader = PxDefaultSimulationFilterShader;
		desc.solverType = PxSolverType::eAVBD;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS | PxSceneFlag::eDISABLE_SLEEPING;

		PxScene* scene = rt.physics->createScene(desc);
		PxMaterial* mat = rt.physics->createMaterial(0.6f, 0.6f, 0.0f);
		PxRigidStatic* plane = PxCreatePlane(*rt.physics, PxPlane(0, 1, 0, 0), *mat);
		scene->addActor(*plane);

		std::vector<PxRigidDynamic*> boxes;
		for (int i = 0; i < 6; ++i)
		{
			PxRigidDynamic* b = PxCreateDynamic(*rt.physics, PxTransform(PxVec3(0.0f, 0.5f + i * 1.0f, 0.0f)),
				PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 10.0f);
			b->setSolverIterationCounts(posIters, velIters);
			scene->addActor(*b);
			boxes.push_back(b);
		}
		const int errBefore = rt.err.errorCount;
		const bool stepped = stepN(*scene, 90);
		const PxVec3 topP = boxes.back()->getGlobalPose().p;
		outTopY = topP.y;
		outDrift = std::hypot(topP.x, topP.z);
		const bool finite = topP.isFinite();
		const int errDelta = rt.err.errorCount - errBefore;
		scene->release();
		mat->release();
		return stepped && finite && errDelta == 0;
	};

	PxReal y2 = 0.0f, d2 = 0.0f;
	PxReal y12 = 0.0f, d12 = 0.0f;
	const bool ok2 = runStack(2u, 1u, y2, d2);
	const bool ok12 = runStack(12u, 4u, y12, d12);
	const bool pass = ok2 && ok12 && y12 > 5.35f && y12 < 5.65f && d12 < 0.10f;
	std::printf("[CASE 2] gpu_rigid_iters: %s (iters=2/1 y=%.4f drift=%.4f | iters=12/4 y=%.4f drift=%.4f)\n",
		pass ? "PASS" : "FAIL", y2, d2, y12, d12);
	return pass;
}

// Case 3: GPU AVBD cloth accepts PxDeformableBodyFlag::eDISABLE_SELF_COLLISION and drapes cleanly.
static bool testGpuClothDisableSelfCollision(Runtime& rt)
{
	PxSceneDesc desc(rt.physics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = rt.dispatcher;
	desc.cudaContextManager = rt.cuda;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = PxSolverType::eAVBD;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;

	PxScene* scene = rt.physics->createScene(desc);
	PxMaterial* rMat = rt.physics->createMaterial(0.5f, 0.5f, 0.0f);
	PxRigidStatic* floor = PxCreatePlane(*rt.physics, PxPlane(0, 1, 0, 0), *rMat);
	scene->addActor(*floor);
	PxRigidStatic* sphere = PxCreateStatic(*rt.physics, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)), PxSphereGeometry(0.6f), *rMat);
	scene->addActor(*sphere);

	const int N = 12;
	std::vector<PxVec3> verts;
	std::vector<PxU32> tris;
	const PxReal size = 2.0f;
	for (int z = 0; z < N; ++z)
		for (int x = 0; x < N; ++x)
			verts.push_back(PxVec3((PxReal(x) / (N - 1) - 0.5f) * size, 2.0f, (PxReal(z) / (N - 1) - 0.5f) * size));
	for (int z = 0; z < N - 1; ++z)
	{
		for (int x = 0; x < N - 1; ++x)
		{
			PxU32 i0 = z * N + x, i1 = i0 + 1, i2 = i0 + N, i3 = i2 + 1;
			tris.push_back(i0); tris.push_back(i2); tris.push_back(i1);
			tris.push_back(i1); tris.push_back(i2); tris.push_back(i3);
		}
	}

	PxTriangleMeshDesc meshDesc;
	meshDesc.points.count = PxU32(verts.size());
	meshDesc.points.stride = sizeof(PxVec3);
	meshDesc.points.data = verts.data();
	meshDesc.triangles.count = PxU32(tris.size() / 3);
	meshDesc.triangles.stride = 3 * sizeof(PxU32);
	meshDesc.triangles.data = tris.data();

	PxCookingParams cookParams(rt.physics->getTolerancesScale());
	cookParams.buildGPUData = true;
	PxTriangleMesh* triMesh = PxCreateTriangleMesh(cookParams, meshDesc, rt.physics->getPhysicsInsertionCallback());

	const PxReal thickness = 0.01f;
	PxDeformableSurfaceMaterial* sMat = rt.physics->createDeformableSurfaceMaterial(1.0e5f, 0.3f, 0.4f, thickness, 1.0e-3f, 0.0f, 0.0f);
	PxDeformableSurface* cloth = rt.physics->createDeformableSurface(*rt.cuda);
	PxTriangleMeshGeometry geom(triMesh);
	PxShape* shape = rt.physics->createShape(geom, &sMat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
	shape->setContactOffset(2.5f * thickness);
	shape->setRestOffset(thickness);
	cloth->attachShape(*shape);
	shape->release();
	cloth->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
	cloth->setSolverIterationCounts(4, 1);
	cloth->setLinearDamping(0.2f);
	cloth->setMaxLinearVelocity(100.0f);

	const PxU32 nbVerts = triMesh->getNbVertices();
	PxVec4* posInvMass = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, nbVerts * 3u);
	PxVec4* vel = posInvMass + nbVerts;
	PxVec4* restPos = posInvMass + 2u * nbVerts;
	const PxVec3* meshVerts = triMesh->getVertices();
	for (PxU32 i = 0; i < nbVerts; ++i)
	{
		posInvMass[i] = PxVec4(meshVerts[i], 1.0f);
		vel[i] = PxVec4(0.0f);
		restPos[i] = PxVec4(meshVerts[i], 0.0f);
	}
	PxDeformableSurfaceExt::distributeDensityToVertices(*cloth, 400.0f, thickness, posInvMass);
	scene->addActor(*cloth);
	PxDeformableSurfaceExt::copyToDevice(*cloth, PxDeformableSurfaceDataFlag::eALL, nbVerts, posInvMass, vel, restPos);

	const int errBefore = rt.err.errorCount;
	const bool stepped = stepN(*scene, 80);

	PxVec4* outPos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, nbVerts);
	{
		PxScopedCudaLock lock(*rt.cuda);
		rt.cuda->getCudaContext()->streamSynchronize(nullptr);
		rt.cuda->getCudaContext()->memcpyDtoH(outPos, reinterpret_cast<CUdeviceptr>(cloth->getPositionInvMassBufferD()), nbVerts * sizeof(PxVec4));
	}

	PxReal minY = 1e9f, maxY = -1e9f;
	bool allFinite = true;
	for (PxU32 i = 0; i < nbVerts; ++i)
	{
		if (!outPos[i].isFinite()) allFinite = false;
		minY = PxMin(minY, outPos[i].y);
		maxY = PxMax(maxY, outPos[i].y);
	}
	const int errDelta = rt.err.errorCount - errBefore;

	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, posInvMass);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, outPos);
	scene->removeActor(*cloth);
	cloth->release();
	scene->release();
	sMat->release();
	triMesh->release();
	rMat->release();

	// Cloth draped over y=1.0, r=0.6 sphere: apex near ~1.60, skirt hanging lower (~0.6..1.5), well above floor
	const bool pass = stepped && allFinite && errDelta == 0 && maxY > 1.45f && maxY < 1.85f && minY > 0.0f && minY < maxY - 0.15f;
	std::printf("[CASE 3] gpu_cloth_disable_self_collision: %s (minY=%.4f maxY=%.4f finite=%d err=%d)\n",
		pass ? "PASS" : "FAIL", minY, maxY, int(allFinite), errDelta);
	return pass;
}

// Case 4: Dimensionless inertial penalty scaling on heavy-mass (10,000 kg) + tiny-dt (1/240s) D6 chain (CPU & GPU).
static bool testDimensionlessHeavyJoint(Runtime& rt, bool useGpu)
{
	PxSceneDesc desc(rt.physics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = rt.dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = PxSolverType::eAVBD;
	desc.wakeCounterResetValue = 1.25f;
	if (useGpu)
	{
		desc.cudaContextManager = rt.cuda;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS | PxSceneFlag::eDISABLE_SLEEPING;
	}

	PxScene* scene = rt.physics->createScene(desc);
	PxMaterial* mat = rt.physics->createMaterial(0.5f, 0.5f, 0.0f);

	// 10,000 kg heavy block suspended by a spherical D6 joint at tiny dt = 1/240s (k_eff = 5.76e8 N/m!)
	PxRigidDynamic* heavy = PxCreateDynamic(*rt.physics, PxTransform(PxVec3(0.0f, 5.0f, 0.0f)),
		PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 10000.0f);
	heavy->setMass(10000.0f);
	heavy->setMassSpaceInertiaTensor(PxVec3(1666.0f));
	heavy->setSolverIterationCounts(8, 2);
	scene->addActor(*heavy);

	PxD6Joint* joint = PxD6JointCreate(*rt.physics,
		nullptr, PxTransform(PxVec3(0.0f, 6.0f, 0.0f)),
		heavy, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)));
	joint->setMotion(PxD6Axis::eX, PxD6Motion::eLOCKED);
	joint->setMotion(PxD6Axis::eY, PxD6Motion::eLOCKED);
	joint->setMotion(PxD6Axis::eZ, PxD6Motion::eLOCKED);
	joint->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	joint->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
	joint->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);

	const int errBefore = rt.err.errorCount;
	const bool stepped = stepN(*scene, 120, 1.0f / 240.0f);
	const PxTransform pose = heavy->getGlobalPose();
	const PxVec3 anchorWorld = pose.transform(PxVec3(0.0f, 1.0f, 0.0f));
	const PxReal anchorErr = (anchorWorld - PxVec3(0.0f, 6.0f, 0.0f)).magnitude();
	const int errDelta = rt.err.errorCount - errBefore;

	joint->release();
	scene->release();
	mat->release();

	const bool pass = stepped && pose.isSane() && errDelta == 0 && anchorErr < 0.005f;
	std::printf("[CASE 4%s] heavy_10t_240hz_joint (%s): %s (anchorErr=%.6f m err=%d)\n",
		useGpu ? "b" : "a", useGpu ? "GPU" : "CPU", pass ? "PASS" : "FAIL", anchorErr, errDelta);
	return pass;
}

// Case 5: GPU PBF particle fluid per-scene config knobs (boundary stiffness, split-impulse, vel filter, coeff).
static bool testGpuPbfPerSceneConfig(Runtime& rt)
{
	PxSceneDesc desc(rt.physics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = rt.dispatcher;
	desc.cudaContextManager = rt.cuda;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = PxSolverType::eAVBD;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	desc.avbdConfig.particleBoundaryStiffnessScale = 250.0f;
	desc.avbdConfig.particleSplitImpulseThreshold = 0.25f;
	desc.avbdConfig.particleVelocityFilterRatio = 2.5f;
	desc.avbdConfig.particleVelocityFilterScale = 0.90f;
	desc.avbdConfig.particlePbfCoeffOverride = 0.80f;

	PxScene* scene = rt.physics->createScene(desc);
	PxMaterial* rMat = rt.physics->createMaterial(0.2f, 0.2f, 0.0f);
	scene->addActor(*PxCreatePlane(*rt.physics, PxPlane(0, 1, 0, 0), *rMat));

	const PxReal spacing = 0.1f;
	const PxReal fluidRest = 0.5f * spacing;
	const PxReal contactOff = 2.0f * fluidRest;
	PxPBDParticleSystem* ps = rt.physics->createPBDParticleSystem(*rt.cuda, 96);
	ps->setRestOffset(fluidRest);
	ps->setContactOffset(contactOff);
	ps->setParticleContactOffset(contactOff);
	ps->setSolidRestOffset(fluidRest);
	ps->setFluidRestOffset(fluidRest);
	ps->setSolverIterationCounts(4, 1);

	PxPBDMaterial* pMat = rt.physics->createPBDMaterial(0.05f, 0.05f, 0.0f, 0.001f, 0.5f, 0.005f, 0.01f, 0.0f, 0.0f);
	const PxU32 phase = ps->createPhase(pMat, PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid | PxParticlePhaseFlag::eParticlePhaseSelfCollide));

	const int nx = 8, ny = 8, nz = 8;
	const PxU32 nP = nx * ny * nz;
	PxVec4* pos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, nP);
	PxVec4* vel = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, nP);
	PxU32* ph = PX_EXT_PINNED_MEMORY_ALLOC(PxU32, *rt.cuda, nP);
	PxU32 k = 0;
	for (int y = 0; y < ny; ++y)
		for (int z = 0; z < nz; ++z)
			for (int x = 0; x < nx; ++x, ++k)
			{
				pos[k] = PxVec4((x - nx * 0.5f) * spacing, 0.2f + y * spacing, (z - nz * 0.5f) * spacing, 1.0f / 0.001f);
				vel[k] = PxVec4(0.0f);
				ph[k] = phase;
			}
	ExtGpu::PxParticleBufferDesc bdesc;
	bdesc.maxParticles = nP;
	bdesc.numActiveParticles = nP;
	bdesc.positions = pos;
	bdesc.velocities = vel;
	bdesc.phases = ph;
	scene->addActor(*ps);
	PxParticleBuffer* buf = ExtGpu::PxCreateAndPopulateParticleBuffer(bdesc, rt.cuda);
	ps->addParticleBuffer(buf);

	const int errBefore = rt.err.errorCount;
	const bool stepped = stepN(*scene, 60);
	{
		PxScopedCudaLock lock(*rt.cuda);
		rt.cuda->getCudaContext()->streamSynchronize(nullptr);
		rt.cuda->getCudaContext()->memcpyDtoH(pos, reinterpret_cast<CUdeviceptr>(buf->getPositionInvMasses()), nP * sizeof(PxVec4));
	}
	bool allFinite = true;
	PxReal minY = 1e9f;
	for (PxU32 i = 0; i < nP; ++i)
	{
		if (!pos[i].isFinite()) allFinite = false;
		minY = PxMin(minY, pos[i].y);
	}
	const int errDelta = rt.err.errorCount - errBefore;

	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, pos);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, vel);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, ph);
	ps->removeParticleBuffer(buf);
	buf->release();
	scene->removeActor(*ps);
	ps->release();
	scene->release();
	pMat->release();
	rMat->release();

	const bool pass = stepped && allFinite && errDelta == 0 && minY > -0.05f && minY < 0.15f;
	std::printf("[CASE 5] gpu_pbf_per_scene_config: %s (minY=%.4f finite=%d err=%d)\n",
		pass ? "PASS" : "FAIL", minY, int(allFinite), errDelta);
	return pass;
}

} // namespace

int main()
{
	Runtime rt;
	if (!rt.init())
	{
		std::fprintf(stderr, "Failed to initialize PhysX + CUDA runtime.\n");
		return 2;
	}

	int passed = 0;
	const int total = 6;
	if (testMultiSceneIsolation(rt)) ++passed;
	if (testGpuRigidIterationCounts(rt)) ++passed;
	if (testGpuClothDisableSelfCollision(rt)) ++passed;
	if (testDimensionlessHeavyJoint(rt, false)) ++passed;
	if (testDimensionlessHeavyJoint(rt, true)) ++passed;
	if (testGpuPbfPerSceneConfig(rt)) ++passed;

	std::printf("SUMMARY: %d/%d PASSED\n", passed, total);
	rt.release();
	return (passed == total) ? 0 : 1;
}
