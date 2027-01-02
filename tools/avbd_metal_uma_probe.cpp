// Apple Metal 3 Unified Memory Architecture (UMA) zero-copy & GPU AVBD verification probe.
// Validates:
//   1. Metal backend selection, UMA capability, and indirect dispatch support.
//   2. Zero-copy UMA pointer identity: memHostAlloc <-> memHostGetDevicePointer <-> getUnifiedHostPtr,
//      plus direct CPU access to memAlloc device buffers (matching memcpyDtoH bit-for-bit).
//   3. GPU AVBD rigid body stack stability (60 steps).
//   4. GPU AVBD deformable cloth draping + zero-copy getUnifiedHostPtr vertex readback vs copyDToH.
//   5. GPU AVBD PBF fluid dam-break + zero-copy getUnifiedHostPtr particle readback vs copyDToH.

#include <chrono>
#include <cmath>
#include <cstdint>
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
struct QuietErrorCallback : public PxErrorCallback
{
	int errorCount = 0;
	void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) override
	{
		if (code >= PxErrorCode::eINVALID_PARAMETER)
		{
			++errorCount;
			std::fprintf(stderr, "[PX_ERR %d] %s (%s:%d)\n", int(code), message, file, line);
		}
	}
};

struct Runtime
{
	PxDefaultAllocator alloc;
	QuietErrorCallback err;
	PxFoundation* foundation = nullptr;
	PxPhysics* physics = nullptr;
	PxCudaContextManager* cuda = nullptr;
	PxDefaultCpuDispatcher* dispatcher = nullptr;

	bool init()
	{
		foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, err);
		if (!foundation)
			return false;
		physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, nullptr);
		if (!physics)
			return false;
		PxCudaContextManagerDesc desc;
		cuda = PxCreateCudaContextManager(*foundation, desc);
		if (!cuda || !cuda->contextIsValid())
			return false;
		dispatcher = PxDefaultCpuDispatcherCreate(2);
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

static PxScene* createGpuAvbdScene(Runtime& rt)
{
	PxSceneDesc desc(rt.physics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = rt.dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.cudaContextManager = rt.cuda;
	desc.staticStructure = PxPruningStructureType::eDYNAMIC_AABB_TREE;
	desc.flags |= PxSceneFlag::eENABLE_PCM | PxSceneFlag::eENABLE_GPU_DYNAMICS;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.solverType = PxSolverType::eAVBD;
	desc.gpuDynamicsConfig.maxRigidContactCount = 1u << 18;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 1u << 16;
	desc.gpuDynamicsConfig.foundLostPairsCapacity = 1u << 17;
	desc.gpuDynamicsConfig.collisionStackSize = 64u * 1024u * 1024u;
	return rt.physics->createScene(desc);
}

static bool testBackendAndUmaZeroCopy(Runtime& rt)
{
	PxScopedCudaLock lock(*rt.cuda);
	PxCudaContext* ctx = rt.cuda->getCudaContext();
	if (!ctx)
		return false;

	const bool isMetal = ctx->usesMetalBackend();
	const bool isUma = ctx->supportsUnifiedMemory();
	const bool hasIndirect = ctx->supportsIndirectDispatch();

	std::printf("[METAL_UMA] device=\"%s\" metal=%d uma=%d integrated=%d indirect=%d memMB=%zu sharedMem=%d maxTg=%u\n",
		rt.cuda->getDeviceName(),
		int(isMetal), int(isUma), int(rt.cuda->isIntegrated()), int(hasIndirect),
		rt.cuda->getDeviceTotalMemBytes() / (1024u * 1024u),
		rt.cuda->getSharedMemPerBlock(),
		rt.cuda->getMaxThreadsPerBlock());

	// 1. Pinned host allocation aliasing test (zero copy between host & device address).
	const size_t count = 4096u;
	const size_t bytes = count * sizeof(uint32_t);
	void* pinnedHost = nullptr;
	if (ctx->memHostAlloc(&pinnedHost, bytes, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE).value != 0 || !pinnedHost)
	{
		std::fprintf(stderr, "[METAL_UMA] FAIL: memHostAlloc failed\n");
		return false;
	}
	CUdeviceptr pinnedDev = 0;
	if (ctx->memHostGetDevicePointer(&pinnedDev, pinnedHost, 0).value != 0 || !pinnedDev)
	{
		std::fprintf(stderr, "[METAL_UMA] FAIL: memHostGetDevicePointer failed\n");
		ctx->memFreeHost(pinnedHost);
		return false;
	}

	uint32_t* hostU32 = static_cast<uint32_t*>(pinnedHost);
	for (size_t i = 0; i < count; ++i)
		hostU32[i] = uint32_t(0x13570000u ^ (i * 2654435761u));

	bool aliasOk = true;
	if (isMetal)
	{
		void* unifiedPinned = ctx->getUnifiedHostPtr(pinnedDev);
		if (unifiedPinned != pinnedHost)
		{
			std::fprintf(stderr, "[METAL_UMA] FAIL: getUnifiedHostPtr(pinnedDev)=%p != pinnedHost=%p\n",
				unifiedPinned, pinnedHost);
			aliasOk = false;
		}
		// Self-alias copy must be a zero-copy no-op preserving contents.
		if (ctx->memcpyDtoH(pinnedHost, pinnedDev, bytes).value != 0)
			aliasOk = false;
		for (size_t i = 0; i < count; ++i)
		{
			if (hostU32[i] != uint32_t(0x13570000u ^ (i * 2654435761u)))
			{
				aliasOk = false;
				break;
			}
		}
	}

	// 2. Device buffer direct UMA CPU access vs GPU memset / DtoD / memcpyDtoH.
	CUdeviceptr devA = 0, devB = 0;
	CUstream stream = nullptr;
	bool devUmaOk = true;
	if (ctx->memAlloc(&devA, bytes).value != 0 || ctx->memAlloc(&devB, bytes).value != 0 ||
		ctx->streamCreate(&stream, 0).value != 0)
	{
		std::fprintf(stderr, "[METAL_UMA] FAIL: memAlloc / streamCreate failed\n");
		devUmaOk = false;
	}
	else
	{
		uint32_t* cpuA = static_cast<uint32_t*>(ctx->getUnifiedHostPtr(devA));
		uint32_t* cpuB = static_cast<uint32_t*>(ctx->getUnifiedHostPtr(devB));
		if (isMetal)
		{
			if (!cpuA || !cpuB ||
				(reinterpret_cast<uintptr_t>(cpuA) & 255u) != 0u ||
				(reinterpret_cast<uintptr_t>(cpuB) & 255u) != 0u)
			{
				std::fprintf(stderr, "[METAL_UMA] FAIL: device UMA pointers invalid/unaligned cpuA=%p cpuB=%p\n",
					static_cast<void*>(cpuA), static_cast<void*>(cpuB));
				devUmaOk = false;
			}
		}

		if (devUmaOk)
		{
			// Write directly into unified device buffer A from CPU (zero memcpyHtoD!).
			if (cpuA)
			{
				for (size_t i = 0; i < count; ++i)
					cpuA[i] = uint32_t(0xA5A50000u + i);
			}
			else
			{
				std::vector<uint32_t> tmp(count);
				for (size_t i = 0; i < count; ++i)
					tmp[i] = uint32_t(0xA5A50000u + i);
				ctx->memcpyHtoD(devA, tmp.data(), bytes);
			}

			// Fill devB with 0xCAFEBABE, then verify via direct UMA read & memcpyDtoH.
			ctx->memsetD32Async(devB, 0xCAFEBABEu, count, stream);
			ctx->streamSynchronize(stream);

			std::vector<uint32_t> readback(count, 0u);
			ctx->memcpyDtoH(readback.data(), devB, bytes);
			for (size_t i = 0; i < count; ++i)
			{
				if (readback[i] != 0xCAFEBABEu || (cpuB && cpuB[i] != 0xCAFEBABEu))
				{
					std::fprintf(stderr, "[METAL_UMA] FAIL: memset mismatch at %zu: rb=%08x uma=%08x\n",
						i, readback[i], cpuB ? cpuB[i] : 0u);
					devUmaOk = false;
					break;
				}
			}

			// Copy devA -> devB, then verify direct UMA read matches CPU-written devA bit-for-bit.
			ctx->memcpyDtoDAsync(devB, devA, bytes, stream);
			ctx->streamSynchronize(stream);
			ctx->memcpyDtoH(readback.data(), devB, bytes);
			for (size_t i = 0; i < count && devUmaOk; ++i)
			{
				const uint32_t expected = uint32_t(0xA5A50000u + i);
				if (readback[i] != expected || (cpuB && cpuB[i] != expected))
				{
					std::fprintf(stderr, "[METAL_UMA] FAIL: DtoD mismatch at %zu: rb=%08x uma=%08x exp=%08x\n",
						i, readback[i], cpuB ? cpuB[i] : 0u, expected);
					devUmaOk = false;
					break;
				}
			}
		}
	}

	if (stream) ctx->streamDestroy(stream);
	if (devB) ctx->memFree(devB);
	if (devA) ctx->memFree(devA);
	ctx->memFreeHost(pinnedHost);

#if PX_OSX
	const bool backendOk = isMetal && hasIndirect;
#else
	const bool backendOk = hasIndirect;
#endif
	const bool pass = backendOk && aliasOk && devUmaOk;
	std::printf("[METAL_UMA] uma_zero_copy pass=%d metal=%d uma=%d aliasOk=%d devUmaOk=%d\n",
		int(pass), int(isMetal), int(isUma), int(aliasOk), int(devUmaOk));
	return pass;
}

static bool testAvbdRigidStack(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuAvbdScene(rt);
	PxMaterial* mat = rt.physics->createMaterial(0.5f, 0.5f, 0.0f);

	PxRigidStatic* ground = PxCreatePlane(*rt.physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat);
	scene->addActor(*ground);

	std::vector<PxRigidDynamic*> boxes;
	const int kCount = 5;
	for (int i = 0; i < kCount; ++i)
	{
		PxRigidDynamic* b = rt.physics->createRigidDynamic(PxTransform(PxVec3(0.0f, 0.52f + float(i) * 1.02f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*b, 10.0f);
		b->setSolverIterationCounts(4, 1);
		scene->addActor(*b);
		boxes.push_back(b);
	}

	double step0Ms = 0.0;
	double steadySumMs = 0.0;
	int steadyCount = 0;
	const int kWarmup = 5;
	for (int s = 0; s < 60; ++s)
	{
		const auto ts0 = std::chrono::steady_clock::now();
		scene->simulate(1.0f / 60.0f);
		scene->fetchResults(true);
		const double stepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
		if (s == 0)
			step0Ms = stepMs;
		else if (s >= kWarmup)
		{
			steadySumMs += stepMs;
			++steadyCount;
		}
	}
	const double steadyMs = steadyCount ? (steadySumMs / double(steadyCount)) : step0Ms;

	bool allFinite = true;
	float minY = 1e9f, topY = -1e9f, maxLateral = 0.0f;
	for (int i = 0; i < kCount; ++i)
	{
		const PxTransform pose = boxes[i]->getGlobalPose();
		if (!pose.isFinite())
			allFinite = false;
		if (pose.p.y < minY) minY = pose.p.y;
		if (pose.p.y > topY) topY = pose.p.y;
		const float lat = std::sqrt(pose.p.x * pose.p.x + pose.p.z * pose.p.z);
		if (lat > maxLateral) maxLateral = lat;
	}

	scene->release();
	mat->release();

	const int errs = rt.err.errorCount - errBefore;
	const bool pass = allFinite && errs == 0 && minY > 0.42f && topY > 4.2f && topY < 5.0f && maxLateral < 0.25f;
	std::printf("[METAL_UMA] avbd_rigid_stack pass=%d minY=%.3f topY=%.3f maxLat=%.4f step0=%.2fms steady=%.3fms/step errs=%d\n",
		int(pass), minY, topY, maxLateral, step0Ms, steadyMs, errs);
	return pass;
}

static bool testAvbdClothUmaZeroCopy(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuAvbdScene(rt);
	PxMaterial* mat = rt.physics->createMaterial(0.4f, 0.4f, 0.0f);

	// Kinematic rotating sphere under a 32x32 AVBD cloth.
	PxRigidDynamic* sphere = rt.physics->createRigidDynamic(PxTransform(PxVec3(0.0f, 2.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*sphere, PxSphereGeometry(1.0f), *mat);
	sphere->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
	scene->addActor(*sphere);

	const PxU32 N = 32u;
	const float size = 3.2f;
	std::vector<PxVec3> verts;
	std::vector<PxU32> tris;
	for (PxU32 iz = 0; iz <= N; ++iz)
	{
		for (PxU32 ix = 0; ix <= N; ++ix)
		{
			const float x = (float(ix) / float(N) - 0.5f) * size;
			const float z = (float(iz) / float(N) - 0.5f) * size;
			verts.push_back(PxVec3(x, 0.0f, z));
		}
	}
	for (PxU32 iz = 0; iz < N; ++iz)
	{
		for (PxU32 ix = 0; ix < N; ++ix)
		{
			const PxU32 v00 = iz * (N + 1u) + ix;
			const PxU32 v10 = v00 + 1u;
			const PxU32 v01 = v00 + (N + 1u);
			const PxU32 v11 = v01 + 1u;
			tris.push_back(v00); tris.push_back(v01); tris.push_back(v10);
			tris.push_back(v10); tris.push_back(v01); tris.push_back(v11);
		}
	}

	PxTriangleMeshDesc md;
	md.points.count = PxU32(verts.size());
	md.points.stride = sizeof(PxVec3);
	md.points.data = verts.data();
	md.triangles.count = PxU32(tris.size() / 3u);
	md.triangles.stride = 3u * sizeof(PxU32);
	md.triangles.data = tris.data();
	PxCookingParams cp(rt.physics->getTolerancesScale());
	cp.buildGPUData = true;
	PxTriangleMesh* mesh = PxCreateTriangleMesh(cp, md, rt.physics->getPhysicsInsertionCallback());

	const float thickness = 0.01f;
	PxDeformableSurfaceMaterial* sMat = rt.physics->createDeformableSurfaceMaterial(5.0e5f, 0.3f, 0.4f, thickness, 2.0e-3f, 0.0f, 0.0f);
	PxDeformableSurface* surf = rt.physics->createDeformableSurface(*rt.cuda);
	PxShape* sShape = rt.physics->createShape(PxTriangleMeshGeometry(mesh), &sMat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
	sShape->setContactOffset(2.5f * thickness);
	sShape->setRestOffset(thickness);
	surf->attachShape(*sShape);
	sShape->release();

	const PxU32 nbVerts = mesh->getNbVertices();
	PxVec4* cPos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, nbVerts * 3u);
	PxVec4* cVel = cPos + nbVerts;
	PxVec4* cRest = cPos + 2u * nbVerts;
	const PxVec3* cv = mesh->getVertices();
	const PxTransform clothStart(PxVec3(0.0f, 3.25f, 0.0f));
	for (PxU32 k = 0; k < nbVerts; ++k)
	{
		cPos[k] = PxVec4(clothStart.transform(cv[k]), 1.0f);
		cVel[k] = PxVec4(0.0f);
		cRest[k] = PxVec4(cv[k], 0.0f);
	}
	PxDeformableSurfaceExt::distributeDensityToVertices(*surf, 400.0f, thickness, cPos);
	surf->setSelfCollisionFilterDistance(thickness * 2.5f);
	surf->setSolverIterationCounts(4, 1);
	surf->setLinearDamping(0.05f);
	surf->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	surf->setMaxLinearVelocity(100.0f);
	surf->setNbCollisionPairUpdatesPerTimestep(1);
	surf->setNbCollisionSubsteps(1);
	scene->addActor(*surf);
	PxDeformableSurfaceExt::copyToDevice(*surf, PxDeformableSurfaceDataFlag::eALL, nbVerts, cPos, cVel, cRest);

	double step0Ms = 0.0;
	double steadySumMs = 0.0;
	int steadyCount = 0;
	const int kWarmup = 5;
	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < 90; ++s)
	{
		const auto ts0 = std::chrono::steady_clock::now();
		const float angle = float(s + 1) * dt * 1.2f;
		sphere->setKinematicTarget(PxTransform(PxVec3(0.0f, 2.0f, 0.0f), PxQuat(angle, PxVec3(0.0f, 1.0f, 0.0f))));
		scene->simulate(dt);
		scene->fetchResults(true);
		const double stepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
		if (s == 0)
			step0Ms = stepMs;
		else if (s >= kWarmup)
		{
			steadySumMs += stepMs;
			++steadyCount;
		}
	}
	const double steadyMs = steadyCount ? (steadySumMs / double(steadyCount)) : step0Ms;

	// Read back via zero-copy getUnifiedHostPtr AND verify bit-for-bit equality against memcpyDtoH.
	bool umaMatch = true;
	bool allFinite = true;
	float minY = 1e9f, maxY = -1e9f, minSphereDist = 1e9f;
	{
		PxScopedCudaLock lock(*rt.cuda);
		PxCudaContext* ctx = rt.cuda->getCudaContext();
		ctx->streamSynchronize(nullptr);
		const CUdeviceptr devPtr = reinterpret_cast<CUdeviceptr>(surf->getPositionInvMassBufferD());
		const PxVec4* umaPos = static_cast<const PxVec4*>(ctx->getUnifiedHostPtr(devPtr));
		ctx->memcpyDtoH(cPos, devPtr, sizeof(PxVec4) * nbVerts);
		if (ctx->usesMetalBackend() && !umaPos)
			umaMatch = false;
		for (PxU32 k = 0; k < nbVerts; ++k)
		{
			const PxVec4& p = cPos[k];
			if (umaPos && std::memcmp(&umaPos[k], &p, sizeof(PxVec4)) != 0)
				umaMatch = false;
			if (!p.isFinite())
				allFinite = false;
			if (p.y < minY) minY = p.y;
			if (p.y > maxY) maxY = p.y;
			const float d = (PxVec3(p.x, p.y, p.z) - PxVec3(0.0f, 2.0f, 0.0f)).magnitude();
			if (d < minSphereDist) minSphereDist = d;
		}
	}

	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, cPos);
	scene->removeActor(*surf);
	surf->release();
	sMat->release();
	mesh->release();
	scene->release();
	mat->release();

	const int errs = rt.err.errorCount - errBefore;
	const bool pass = umaMatch && allFinite && errs == 0 && maxY > 2.95f && maxY < 3.15f && minY < 2.6f && minSphereDist > 0.96f;
	std::printf("[METAL_UMA] avbd_cloth_uma pass=%d verts=%u umaBitExact=%d minY=%.3f maxY=%.3f minDist=%.3f step0=%.2fms steady=%.3fms/step errs=%d\n",
		int(pass), nbVerts, int(umaMatch), minY, maxY, minSphereDist, step0Ms, steadyMs, errs);
	return pass;
}

static bool testAvbdPbfUmaZeroCopy(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuAvbdScene(rt);
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);

	auto addBox = [&](const PxVec3& c, const PxVec3& he) {
		PxRigidStatic* a = rt.physics->createRigidStatic(PxTransform(c));
		PxRigidActorExt::createExclusiveShape(*a, PxBoxGeometry(he), *mat);
		scene->addActor(*a);
	};
	addBox(PxVec3(0.0f, -0.5f, 0.0f), PxVec3(2.2f, 0.5f, 2.2f));
	addBox(PxVec3(-1.7f, 1.5f, 0.0f), PxVec3(0.5f, 2.0f, 2.2f));
	addBox(PxVec3( 1.7f, 1.5f, 0.0f), PxVec3(0.5f, 2.0f, 2.2f));
	addBox(PxVec3(0.0f, 1.5f, -1.7f), PxVec3(2.2f, 2.0f, 0.5f));
	addBox(PxVec3(0.0f, 1.5f,  1.7f), PxVec3(2.2f, 2.0f, 0.5f));

	const PxU32 nx = 10u, ny = 10u, nz = 10u;
	const PxU32 count = nx * ny * nz;
	const float spacing = 0.10f;
	const float fluidRestOffset = 0.5f * spacing;
	const float restOffset = fluidRestOffset / 0.6f;

	PxPBDMaterial* pMat = rt.physics->createPBDMaterial(0.02f, 0.02f, 0.0f, 0.002f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	PxPBDParticleSystem* ps = rt.physics->createPBDParticleSystem(*rt.cuda, 96);
	ps->setSolverIterationCounts(4, 1);
	ps->setRestOffset(restOffset);
	ps->setContactOffset(restOffset + 0.01f);
	ps->setParticleContactOffset(restOffset);
	ps->setSolidRestOffset(restOffset);
	ps->setFluidRestOffset(fluidRestOffset);
	ps->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD, false);
	ps->setMaxDepenetrationVelocity(15.0f);
	ps->setMaxVelocity(25.0f);
	scene->addActor(*ps);

	PxVec4* initPos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, count);
	PxVec4* initVel = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, count);
	PxU32* initPhases = PX_EXT_PINNED_MEMORY_ALLOC(PxU32, *rt.cuda, count);
	const PxU32 phase = ps->createPhase(pMat, PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid | PxParticlePhaseFlag::eParticlePhaseSelfCollide));
	const float mass = 1000.0f * 0.74f * (spacing * spacing * spacing);
	const float invMass = 1.0f / mass;

	PxU32 idx = 0;
	for (PxU32 iy = 0; iy < ny; ++iy)
		for (PxU32 iz = 0; iz < nz; ++iz)
			for (PxU32 ix = 0; ix < nx; ++ix)
			{
				initPos[idx] = PxVec4(-1.05f + ix * spacing, 0.12f + iy * spacing, -0.45f + iz * spacing, invMass);
				initVel[idx] = PxVec4(0.0f);
				initPhases[idx] = phase;
				++idx;
			}

	ExtGpu::PxParticleBufferDesc bdesc;
	bdesc.maxParticles = count;
	bdesc.numActiveParticles = count;
	bdesc.positions = initPos;
	bdesc.velocities = initVel;
	bdesc.phases = initPhases;
	PxParticleBuffer* pb = ExtGpu::PxCreateAndPopulateParticleBuffer(bdesc, rt.cuda);
	ps->addParticleBuffer(pb);

	double step0Ms = 0.0;
	double steadySumMs = 0.0;
	int steadyCount = 0;
	const int kWarmup = 5;
	for (int s = 0; s < 60; ++s)
	{
		const auto ts0 = std::chrono::steady_clock::now();
		scene->simulate(1.0f / 60.0f);
		scene->fetchResults(true);
		const double stepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
		if (s == 0)
			step0Ms = stepMs;
		else if (s >= kWarmup)
		{
			steadySumMs += stepMs;
			++steadyCount;
		}
	}
	const double steadyMs = steadyCount ? (steadySumMs / double(steadyCount)) : step0Ms;

	bool umaMatch = true;
	bool allFinite = true;
	float minY = 1e9f, maxY = -1e9f, maxX = -1e9f;
	{
		PxScopedCudaLock lock(*rt.cuda);
		PxCudaContext* ctx = rt.cuda->getCudaContext();
		ctx->streamSynchronize(nullptr);
		const CUdeviceptr devPtr = reinterpret_cast<CUdeviceptr>(pb->getPositionInvMasses());
		const PxVec4* umaPos = static_cast<const PxVec4*>(ctx->getUnifiedHostPtr(devPtr));
		ctx->memcpyDtoH(initPos, devPtr, sizeof(PxVec4) * count);
		if (ctx->usesMetalBackend() && !umaPos)
			umaMatch = false;
		for (PxU32 k = 0; k < count; ++k)
		{
			const PxVec4& p = initPos[k];
			if (umaPos && std::memcmp(&umaPos[k], &p, sizeof(PxVec4)) != 0)
				umaMatch = false;
			if (!p.isFinite())
				allFinite = false;
			if (p.y < minY) minY = p.y;
			if (p.y > maxY) maxY = p.y;
			if (p.x > maxX) maxX = p.x;
		}
	}

	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, initPos);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, initVel);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, initPhases);
	ps->removeParticleBuffer(pb);
	pb->release();
	scene->removeActor(*ps);
	ps->release();
	pMat->release();
	scene->release();
	mat->release();

	const int errs = rt.err.errorCount - errBefore;
	const bool pass = umaMatch && allFinite && errs == 0 && minY >= -0.05f && maxY < 3.5f && maxX > 0.25f;
	std::printf("[METAL_UMA] avbd_pbf_uma pass=%d particles=%u umaBitExact=%d minY=%.3f maxY=%.3f maxX=%.3f step0=%.2fms steady=%.3fms/step errs=%d\n",
		int(pass), count, int(umaMatch), minY, maxY, maxX, step0Ms, steadyMs, errs);
	return pass;
}

} // namespace

int main()
{
	Runtime rt;
	if (!rt.init())
	{
		std::fprintf(stderr, "[METAL_UMA] FAIL: Runtime initialization failed\n");
		rt.release();
		return 1;
	}

	int passed = 0;
	const int total = 4;
	passed += testBackendAndUmaZeroCopy(rt) ? 1 : 0;
	passed += testAvbdRigidStack(rt) ? 1 : 0;
	passed += testAvbdClothUmaZeroCopy(rt) ? 1 : 0;
	passed += testAvbdPbfUmaZeroCopy(rt) ? 1 : 0;

	std::printf("[METAL_UMA] SUMMARY: %d/%d PASS\n", passed, total);
	rt.release();
	return (passed == total) ? 0 : 1;
}
