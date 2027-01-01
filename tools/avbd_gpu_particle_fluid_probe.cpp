// Standalone GPU AVBD PBF particle fluid verification & benchmark probe.
// Covers Phase 1 (dam-break static tank, kinematic paddle, static trimesh bowl),
// and will be extended for Phase 2 (buoyancy, rigid/RC splash) & Phase 3 (cloth/soft).

#include <chrono>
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
#include "extensions/PxDeformableVolumeExt.h"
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

static PxScene* createGpuScene(Runtime& rt, PxSolverType::Enum solverType, PxU32 maxParticleContacts = 0u)
{
	PxSceneDesc desc(rt.physics->getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = rt.dispatcher;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.cudaContextManager = rt.cuda;
	desc.staticStructure = PxPruningStructureType::eDYNAMIC_AABB_TREE;
	desc.flags |= PxSceneFlag::eENABLE_PCM | PxSceneFlag::eENABLE_GPU_DYNAMICS;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.solverType = solverType;
	desc.gpuDynamicsConfig.maxRigidContactCount = 1u << 19;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 1u << 17;
	desc.gpuDynamicsConfig.foundLostPairsCapacity = 1u << 18;
	desc.gpuDynamicsConfig.collisionStackSize = 128u * 1024u * 1024u;
	if (maxParticleContacts > 0u)
		desc.gpuDynamicsConfig.maxParticleContacts = maxParticleContacts;
	return rt.physics->createScene(desc);
}

static void addStaticBox(PxPhysics* physics, PxScene* scene, PxMaterial* mat, const PxVec3& center, const PxVec3& halfExtents)
{
	PxRigidStatic* actor = physics->createRigidStatic(PxTransform(center));
	PxShape* shape = PxRigidActorExt::createExclusiveShape(*actor, PxBoxGeometry(halfExtents), *mat);
	PX_UNUSED(shape);
	scene->addActor(*actor);
}

struct ParticleHandles
{
	PxPBDParticleSystem* system = nullptr;
	PxParticleBuffer* buffer = nullptr;
	PxPBDMaterial* material = nullptr;
	PxU32 count = 0;
};

static ParticleHandles createFluidBlock(
	Runtime& rt, PxScene* scene,
	PxU32 nx, PxU32 ny, PxU32 nz,
	const PxVec3& origin, PxReal spacing, PxReal density,
	PxU32 posIters = 4u, PxReal friction = 0.02f, PxReal viscosity = 0.002f)
{
	ParticleHandles h;
	h.count = nx * ny * nz;
	const PxReal fluidRestOffset = 0.5f * spacing;
	const PxReal restOffset = fluidRestOffset / 0.6f;

	h.material = rt.physics->createPBDMaterial(friction, 0.02f, 0.0f, viscosity, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	h.system = rt.physics->createPBDParticleSystem(*rt.cuda, 96);
	h.system->setSolverIterationCounts(posIters, 1);
	h.system->setRestOffset(restOffset);
	h.system->setContactOffset(restOffset + 0.01f);
	h.system->setParticleContactOffset(restOffset);
	h.system->setSolidRestOffset(restOffset);
	h.system->setFluidRestOffset(fluidRestOffset);
	h.system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD, false);
	h.system->setMaxLinearVelocity(restOffset * 100.0f);
	scene->addActor(*h.system);

	// HCP tight-pack volume per particle is spacing^3 / sqrt(2) ~= 0.707 * spacing^3;
	// use 0.74 * spacing^3 so settled fluid bulk density matches target density closely.
	const PxReal particleMass = density * 0.74f * spacing * spacing * spacing;
	const PxU32 phase = h.system->createPhase(h.material,
		PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid | PxParticlePhaseFlag::eParticlePhaseSelfCollide));

	PxVec4* pos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, h.count);
	PxVec4* vel = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *rt.cuda, h.count);
	PxU32* phases = PX_EXT_PINNED_MEMORY_ALLOC(PxU32, *rt.cuda, h.count);

	PxU32 idx = 0;
	for (PxU32 ix = 0; ix < nx; ++ix)
	{
		for (PxU32 iy = 0; iy < ny; ++iy)
		{
			for (PxU32 iz = 0; iz < nz; ++iz)
			{
				pos[idx] = PxVec4(
					origin.x + ix * spacing,
					origin.y + iy * spacing,
					origin.z + iz * spacing,
					1.0f / particleMass);
				vel[idx] = PxVec4(0.0f);
				phases[idx] = phase;
				++idx;
			}
		}
	}

	ExtGpu::PxParticleBufferDesc bdesc;
	bdesc.maxParticles = h.count;
	bdesc.numActiveParticles = h.count;
	bdesc.positions = pos;
	bdesc.velocities = vel;
	bdesc.phases = phases;
	h.buffer = ExtGpu::PxCreateAndPopulateParticleBuffer(bdesc, rt.cuda);
	h.system->addParticleBuffer(h.buffer);

	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, pos);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, vel);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, phases);
	return h;
}

static bool readBackParticles(Runtime& rt, ParticleHandles& h, std::vector<PxVec4>& outPos, std::vector<PxVec4>& outVel)
{
	outPos.resize(h.count);
	outVel.resize(h.count);
	PxScopedCudaLock lock(*rt.cuda);
	PxCudaContext* ctx = rt.cuda->getCudaContext();
	if (ctx->streamSynchronize(nullptr) != 0)
		return false;
	if (ctx->memcpyDtoH(outPos.data(), reinterpret_cast<CUdeviceptr>(h.buffer->getPositionInvMasses()), sizeof(PxVec4) * h.count) != 0)
		return false;
	if (ctx->memcpyDtoH(outVel.data(), reinterpret_cast<CUdeviceptr>(h.buffer->getVelocities()), sizeof(PxVec4) * h.count) != 0)
		return false;
	return true;
}

struct ParticleStats
{
	bool allFinite = true;
	float minX = 1e9f, maxX = -1e9f;
	float minY = 1e9f, maxY = -1e9f;
	float minZ = 1e9f, maxZ = -1e9f;
	float avgY = 0.0f;
	float avgX = 0.0f;
	float maxSpeed = 0.0f;
	double avgStepMs = 0.0;
};

static ParticleStats analyzeParticles(const std::vector<PxVec4>& pos, const std::vector<PxVec4>& vel, double avgMs)
{
	ParticleStats s;
	s.avgStepMs = avgMs;
	double sumX = 0.0, sumY = 0.0;
	for (size_t i = 0; i < pos.size(); ++i)
	{
		const PxVec4& p = pos[i];
		const PxVec4& v = vel[i];
		if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
			!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
		{
			s.allFinite = false;
			continue;
		}
		if (p.x < s.minX) s.minX = p.x;
		if (p.x > s.maxX) s.maxX = p.x;
		if (p.y < s.minY) s.minY = p.y;
		if (p.y > s.maxY) s.maxY = p.y;
		if (p.z < s.minZ) s.minZ = p.z;
		if (p.z > s.maxZ) s.maxZ = p.z;
		sumX += p.x;
		sumY += p.y;
		const float spd = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
		if (spd > s.maxSpeed) s.maxSpeed = spd;
	}
	if (!pos.empty())
	{
		s.avgX = float(sumX / double(pos.size()));
		s.avgY = float(sumY / double(pos.size()));
	}
	return s;
}

static bool testDamBreak(Runtime& rt, PxSolverType::Enum solverType, const char* tag, ParticleStats& outStats)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, solverType);
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);

	// Closed box tank: interior x in [-3, 3], y >= 0, z in [-1.5, 1.5]
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(4.0f, 0.5f, 2.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(-3.5f, 3.0f, 0.0f), PxVec3(0.5f, 3.5f, 2.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(3.5f, 3.0f, 0.0f), PxVec3(0.5f, 3.5f, 2.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 3.0f, -2.0f), PxVec3(4.0f, 3.5f, 0.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 3.0f, 2.0f), PxVec3(4.0f, 3.5f, 0.5f));

	// Dam-break water column on the left side: 20 x 20 x 20 = 8000 particles, spacing 0.1m -> 2m x 2m x 2m
	// Fit inside z in [-1.5, 1.5]: 20 x 20 x 20 at spacing 0.12m -> 2.4m x 2.4m x 2.4m (make tank z in [-1.4, 1.4], 20x20x20 @ 0.10m = 2.0x2.0x2.0m).
	ParticleHandles h = createFluidBlock(rt, scene, 20, 20, 20, PxVec3(-2.75f, 0.15f, -0.95f), 0.10f, 1000.0f, 4u);

	const int steps = 180;
	const float dt = 1.0f / 60.0f;
	auto t0 = std::chrono::steady_clock::now();
	for (int s = 0; s < steps; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}
	{
		PxScopedCudaLock lock(*rt.cuda);
		rt.cuda->getCudaContext()->streamSynchronize(nullptr);
	}
	auto t1 = std::chrono::steady_clock::now();
	const double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(steps);

	std::vector<PxVec4> pos, vel;
	const bool readOk = readBackParticles(rt, h, pos, vel);
	outStats = analyzeParticles(pos, vel, avgMs);

	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	h.material->release();
	mat->release();
	scene->release();

	const bool noErrors = (rt.err.errorCount == errBefore);
	const float spreadX = outStats.maxX - outStats.minX;
	// Volume = 8000 * 0.1^3 = 8 m^3 in 6m x 3m floor -> equilibrium depth = 8/18 = 0.444m, avgY ~ 0.22..0.60m.
	const bool pass = readOk && noErrors && outStats.allFinite &&
		outStats.minY >= -0.05f && outStats.maxY <= 5.0f &&
		outStats.minX >= -3.05f && outStats.maxX <= 3.05f &&
		outStats.minZ >= -1.55f && outStats.maxZ <= 1.55f &&
		spreadX >= 4.0f && outStats.avgY >= 0.18f && outStats.avgY <= 0.85f &&
		outStats.maxSpeed < 20.0f;

	std::printf("[AVBD_PBF] %s pass=%d finite=%d minY=%.4f maxY=%.4f avgY=%.4f spreadX=%.3f maxV=%.3f ms=%.3f errs=%d\n",
		tag, int(pass), int(outStats.allFinite), outStats.minY, outStats.maxY, outStats.avgY,
		spreadX, outStats.maxSpeed, outStats.avgStepMs, rt.err.errorCount - errBefore);
	return pass;
}

static bool testKinematicPaddle(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, PxSolverType::eAVBD);
	PxMaterial* mat = rt.physics->createMaterial(0.05f, 0.05f, 0.0f);

	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(5.0f, 0.5f, 2.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(-4.5f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(4.5f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, -2.0f), PxVec3(5.0f, 3.0f, 0.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, 2.0f), PxVec3(5.0f, 3.0f, 0.5f));

	// Kinematic pushing paddle starting at x = -3.4, moving to x = 0.0
	PxRigidDynamic* paddle = rt.physics->createRigidDynamic(PxTransform(PxVec3(-3.4f, 1.5f, 0.0f)));
	paddle->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
	PxShape* pShape = PxRigidActorExt::createExclusiveShape(*paddle, PxBoxGeometry(0.25f, 1.5f, 1.45f), *mat);
	PX_UNUSED(pShape);
	scene->addActor(*paddle);

	ParticleHandles h = createFluidBlock(rt, scene, 16, 12, 16, PxVec3(-2.6f, 0.15f, -0.75f), 0.10f, 1000.0f, 4u);

	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < 120; ++s)
	{
		const float t = float(s + 1) / 120.0f;
		const float px = -3.4f + 3.4f * t; // moves from -3.4 to 0.0 (front face at x = +0.25)
		paddle->setKinematicTarget(PxTransform(PxVec3(px, 1.5f, 0.0f)));
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	std::vector<PxVec4> pos, vel;
	const bool readOk = readBackParticles(rt, h, pos, vel);
	ParticleStats st = analyzeParticles(pos, vel, 0.0);

	// Count particles that tunneled behind the paddle back face (x < -0.35)
	int tunneled = 0;
	for (const PxVec4& p : pos)
	{
		if (p.x < -0.35f)
			++tunneled;
	}
	const float tunnelRatio = pos.empty() ? 1.0f : float(tunneled) / float(pos.size());

	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	h.material->release();
	mat->release();
	scene->release();

	const bool noErrors = (rt.err.errorCount == errBefore);
	const bool pass = readOk && noErrors && st.allFinite && st.minY >= -0.05f &&
		st.avgX > 1.0f && tunnelRatio < 0.01f && st.maxSpeed < 25.0f;

	std::printf("[AVBD_PBF] kinematic_paddle pass=%d finite=%d avgX=%.3f minX=%.3f tunnel=%.4f minY=%.4f maxV=%.3f errs=%d\n",
		int(pass), int(st.allFinite), st.avgX, st.minX, tunnelRatio, st.minY, st.maxSpeed, rt.err.errorCount - errBefore);
	return pass;
}

static bool testStaticTrimeshBowl(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, PxSolverType::eAVBD);
	PxMaterial* mat = rt.physics->createMaterial(0.05f, 0.05f, 0.0f);

	// Build a static triangle-mesh flat dish with sloped walls (exercises mOneWayContactInfos path!)
	std::vector<PxVec3> verts;
	std::vector<PxU32> tris;
	const int N = 12;
	const float halfSpan = 2.4f;
	for (int iz = 0; iz <= N; ++iz)
	{
		for (int ix = 0; ix <= N; ++ix)
		{
			const float u = (float(ix) / float(N)) * 2.0f - 1.0f;
			const float v = (float(iz) / float(N)) * 2.0f - 1.0f;
			const float x = u * halfSpan;
			const float z = v * halfSpan;
			const float r = std::max(std::fabs(u), std::fabs(v));
			const float y = (r > 0.55f) ? ((r - 0.55f) * 3.0f) : 0.0f;
			verts.push_back(PxVec3(x, y, z));
		}
	}
	for (int iz = 0; iz < N; ++iz)
	{
		for (int ix = 0; ix < N; ++ix)
		{
			const PxU32 v00 = PxU32(iz * (N + 1) + ix);
			const PxU32 v10 = v00 + 1u;
			const PxU32 v01 = v00 + PxU32(N + 1);
			const PxU32 v11 = v01 + 1u;
			// Upward-facing winding (+Y normal)
			tris.push_back(v00); tris.push_back(v01); tris.push_back(v10);
			tris.push_back(v10); tris.push_back(v01); tris.push_back(v11);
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

	PxRigidStatic* bowl = rt.physics->createRigidStatic(PxTransform(PxIdentity));
	PxShape* bowlShape = PxRigidActorExt::createExclusiveShape(*bowl, PxTriangleMeshGeometry(triMesh), *mat);
	PX_UNUSED(bowlShape);
	scene->addActor(*bowl);

	ParticleHandles h = createFluidBlock(rt, scene, 12, 12, 12, PxVec3(-0.55f, 0.35f, -0.55f), 0.10f, 1000.0f, 4u);

	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < 150; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	std::vector<PxVec4> pos, vel;
	const bool readOk = readBackParticles(rt, h, pos, vel);
	ParticleStats st = analyzeParticles(pos, vel, 0.0);

	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	h.material->release();
	mat->release();
	scene->release();
	triMesh->release();

	const bool noErrors = (rt.err.errorCount == errBefore);
	const bool pass = readOk && noErrors && st.allFinite &&
		st.minY >= -0.05f && st.avgY >= 0.12f && st.avgY <= 0.70f &&
		st.minX >= -2.5f && st.maxX <= 2.5f && st.minZ >= -2.5f && st.maxZ <= 2.5f &&
		st.maxSpeed < 15.0f;

	std::printf("[AVBD_PBF] static_trimesh_bowl pass=%d finite=%d minY=%.4f avgY=%.4f maxY=%.4f maxV=%.3f errs=%d\n",
		int(pass), int(st.allFinite), st.minY, st.avgY, st.maxY, st.maxSpeed, rt.err.errorCount - errBefore);
	return pass;
}

static bool testArchimedesBuoyancy(Runtime& rt, PxSolverType::Enum solverType, const char* tag)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, solverType);
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);

	// Closed water basin: interior x in [-2.6, 2.6], y >= 0, z in [-1.4, 1.4]
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(3.6f, 0.5f, 2.4f));
	addStaticBox(rt.physics, scene, mat, PxVec3(-3.1f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.4f));
	addStaticBox(rt.physics, scene, mat, PxVec3(3.1f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.4f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, -1.9f), PxVec3(3.6f, 3.0f, 0.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, 1.9f), PxVec3(3.6f, 3.0f, 0.5f));

	// Calm water pool filling the basin: 36 x 12 x 20 = 8640 particles at spacing 0.13m
	// Water covers x in [-2.34, +2.21], y in [0.12, 1.55], z in [-1.24, +1.23]
	ParticleHandles h = createFluidBlock(rt, scene, 36, 12, 20, PxVec3(-2.34f, 0.12f, -1.24f), 0.13f, 1000.0f, 4u, 0.02f, 0.02f);

	const float dt = 1.0f / 60.0f;
	// Settle water for 60 frames first so hydrostatic pressure is established cleanly.
	for (int s = 0; s < 60; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	// Drop 4 cubes (0.50m side) across the tank with densities 0.3, 0.5, 0.8, and 2.0 x rho_water.
	// Note: particle-rigid restOffset (0.1083m) vs fluidRestOffset (0.065m) creates a 4.33cm halo
	// around the 0.50m cube (excluded fluid cavity = 0.5867^3 = 0.202 m^3 = 1.615x geometric volume),
	// so 2000 kg/m^3 has effective cavity density ~1238 kg/m^3 > rho_water and must sink cleanly.
	const float densities[4] = { 300.0f, 500.0f, 800.0f, 2000.0f };
	const float xs[4] = { -1.65f, -0.55f, 0.55f, 1.65f };
	PxRigidDynamic* boxes[4] = {};
	for (int i = 0; i < 4; ++i)
	{
		boxes[i] = rt.physics->createRigidDynamic(PxTransform(PxVec3(xs[i], 1.55f, 0.0f)));
		PxShape* sh = PxRigidActorExt::createExclusiveShape(*boxes[i], PxBoxGeometry(0.25f, 0.25f, 0.25f), *mat);
		PX_UNUSED(sh);
		PxRigidBodyExt::updateMassAndInertia(*boxes[i], densities[i]);
		boxes[i]->setLinearDamping(0.3f);
		boxes[i]->setAngularDamping(0.5f);
		scene->addActor(*boxes[i]);
	}

	// Simulate 280 frames to reach buoyancy equilibrium.
	for (int s = 0; s < 280; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	float ys[4] = {};
	bool allBoxFinite = true;
	for (int i = 0; i < 4; ++i)
	{
		const PxTransform pose = boxes[i]->getGlobalPose();
		ys[i] = pose.p.y;
		if (!pose.isFinite())
			allBoxFinite = false;
	}

	std::vector<PxVec4> pos, vel;
	const bool readOk = readBackParticles(rt, h, pos, vel);
	ParticleStats st = analyzeParticles(pos, vel, 0.0);

	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	h.material->release();
	mat->release();
	scene->release();

	const bool noErrors = (rt.err.errorCount == errBefore);
	// Monotonic Archimedes height ordering: light (0.3) > medium (0.5) > heavy-float (0.8) > sink (1.5).
	const bool ordered = (ys[0] > ys[1] + 0.03f) && (ys[1] > ys[2] + 0.03f) && (ys[2] > ys[3] + 0.15f);
	// Cube half-height (0.25m) + one bottom layer of particles (2*restOffset ~= 0.22m) ~= 0.47m.
	const bool sunkCorrectly = (ys[3] >= 0.20f && ys[3] <= 0.55f);
	const bool floatCorrectly = (ys[0] >= 0.90f && ys[0] <= 2.20f);
	const bool pass = readOk && noErrors && allBoxFinite && st.allFinite &&
		st.minY >= -0.05f && ordered && sunkCorrectly && floatCorrectly;

	std::printf("[AVBD_PBF] %s pass=%d y03=%.3f y05=%.3f y08=%.3f y15=%.3f waterAvgY=%.3f minY=%.4f errs=%d\n",
		tag, int(pass), ys[0], ys[1], ys[2], ys[3], st.avgY, st.minY, rt.err.errorCount - errBefore);
	return pass;
}

static bool testRigidSplashDrag(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, PxSolverType::eAVBD);
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);

	// Pool interior x,z in [-1.6, 1.6], depth ~1.1m
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(2.2f, 0.5f, 2.2f));
	addStaticBox(rt.physics, scene, mat, PxVec3(-2.1f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.2f));
	addStaticBox(rt.physics, scene, mat, PxVec3(2.1f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.2f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, -2.1f), PxVec3(2.2f, 3.0f, 0.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, 2.1f), PxVec3(2.2f, 3.0f, 0.5f));

	// Spawn snugly wall-to-wall and settle calmly before dropping the sphere so the pool
	// is genuinely quiet without relying on artificial boundary drag.
	ParticleHandles h = createFluidBlock(rt, scene, 24, 12, 24, PxVec3(-1.495f, 0.12f, -1.495f), 0.13f, 1000.0f, 4u, 0.02f, 0.02f);
	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < 120; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	std::vector<PxVec4> posBefore, velBefore;
	readBackParticles(rt, h, posBefore, velBefore);
	ParticleStats beforeSt = analyzeParticles(posBefore, velBefore, 0.0);
	float beforeMaxVy = 0.0f;
	for (const PxVec4& v : velBefore)
		if (v.y > beforeMaxVy)
			beforeMaxVy = v.y;

	// Drop heavy sphere (r = 0.35m, density 2500 kg/m^3) from y = 2.60m into the calm ~1.0m deep pool.
	PxRigidDynamic* ball = rt.physics->createRigidDynamic(PxTransform(PxVec3(0.0f, 2.60f, 0.0f)));
	PxShape* bShape = PxRigidActorExt::createExclusiveShape(*ball, PxSphereGeometry(0.35f), *mat);
	PX_UNUSED(bShape);
	PxRigidBodyExt::updateMassAndInertia(*ball, 2500.0f);
	scene->addActor(*ball);

	float peakWaterY = beforeSt.maxY;
	float peakUpVy = 0.0f;
	float speedAfterImpact = 0.0f;
	for (int s = 0; s < 80; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
		if (s == 45)
			speedAfterImpact = -ball->getLinearVelocity().y;
		if (s >= 22 && s <= 60 && (s % 2 == 0))
		{
			std::vector<PxVec4> pTmp, vTmp;
			readBackParticles(rt, h, pTmp, vTmp);
			ParticleStats tmpSt = analyzeParticles(pTmp, vTmp, 0.0);
			if (tmpSt.maxY > peakWaterY)
				peakWaterY = tmpSt.maxY;
			for (const PxVec4& v : vTmp)
				if (v.y > peakUpVy)
					peakUpVy = v.y;
		}
	}

	const PxTransform ballPose = ball->getGlobalPose();
	std::vector<PxVec4> posAfter, velAfter;
	const bool readOk = readBackParticles(rt, h, posAfter, velAfter);
	ParticleStats afterSt = analyzeParticles(posAfter, velAfter, 0.0);

	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	h.material->release();
	mat->release();
	scene->release();

	// Free fall speed after 46 frames (0.767s) would be g*t = 7.52 m/s. Water drag must clearly slow the sphere
	// and impart strong upward splash momentum to the fluid (peakUpVy > beforeMaxVy + 1.0 m/s).
	const float freeFallSpeed = 9.81f * (46.0f * dt);
	const float splashLift = peakWaterY - beforeSt.maxY;
	const bool noErrors = (rt.err.errorCount == errBefore);
	const bool pass = readOk && noErrors && ballPose.isFinite() && afterSt.allFinite &&
		afterSt.minY >= -0.05f && ballPose.p.y >= 0.30f && ballPose.p.y <= 1.20f &&
		speedAfterImpact < freeFallSpeed * 0.85f &&
		(splashLift > 0.12f || peakUpVy > beforeMaxVy + 1.0f);

	std::printf("[AVBD_PBF] rigid_splash_drag pass=%d ballY=%.3f impactVy=%.3f(free=%.3f) splashLift=%.3f peakUpVy=%.2f(pre=%.2f) minY=%.4f errs=%d\n",
		int(pass), ballPose.p.y, speedAfterImpact, freeFallSpeed, splashLift, peakUpVy, beforeMaxVy, afterSt.minY, rt.err.errorCount - errBefore);
	return pass;
}

static bool testRcArticulationPaddle(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, PxSolverType::eAVBD);
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);

	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(3.6f, 0.5f, 2.2f));
	addStaticBox(rt.physics, scene, mat, PxVec3(-3.1f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.2f));
	addStaticBox(rt.physics, scene, mat, PxVec3(3.1f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.2f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, -1.7f), PxVec3(3.6f, 3.0f, 0.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, 1.7f), PxVec3(3.6f, 3.0f, 0.5f));

	// Fixed-base Featherstone RC articulation arm hanging down into the water basin.
	PxArticulationReducedCoordinate* arti = rt.physics->createArticulationReducedCoordinate();
	arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
	arti->setSolverIterationCounts(4, 1);

	PxArticulationLink* base = arti->createLink(nullptr, PxTransform(PxVec3(-1.2f, 2.1f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*base, PxBoxGeometry(0.15f, 0.15f, 0.15f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*base, 1000.0f);

	PxArticulationLink* arm = arti->createLink(base, PxTransform(PxVec3(-1.2f, 1.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*arm, PxBoxGeometry(0.15f, 0.90f, 0.85f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*arm, 500.0f);

	PxArticulationJointReducedCoordinate* j = arm->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
	j->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-1.2f, 1.2f));
	// Revolute twist axis along +Z: rotate X->Z via -90 deg around Y
	const PxQuat zAxisRot(PxHalfPi, PxVec3(0.0f, -1.0f, 0.0f));
	j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 0.0f), zAxisRot));
	j->setChildPose(PxTransform(PxVec3(0.0f, 1.1f, 0.0f), zAxisRot));
	PxArticulationDrive drive(40000.0f, 4000.0f, 50000.0f, PxArticulationDriveType::eFORCE);
	j->setDriveParams(PxArticulationAxis::eTWIST, drive);
	j->setDriveTarget(PxArticulationAxis::eTWIST, -0.55f);
	scene->addArticulation(*arti);

	ParticleHandles h = createFluidBlock(rt, scene, 18, 10, 16, PxVec3(-0.75f, 0.15f, -0.80f), 0.11f, 1000.0f, 4u);

	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < 30; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}
	std::vector<PxVec4> posBefore, velBefore;
	readBackParticles(rt, h, posBefore, velBefore);
	ParticleStats stBefore = analyzeParticles(posBefore, velBefore, 0.0);

	// Sweep RC arm forward through water (+0.55 rad -> sweeps paddle in +X direction).
	// Track peak rightward water shift during the sweep so a lively reflected wave off the
	// right wall late in the 1.5s window does not mask strong forward momentum transfer.
	j->setDriveTarget(PxArticulationAxis::eTWIST, 0.65f);
	float peakAvgX = stBefore.avgX;
	for (int s = 1; s <= 90; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
		if (s % 15 == 0)
		{
			std::vector<PxVec4> pTmp, vTmp;
			if (readBackParticles(rt, h, pTmp, vTmp))
			{
				const ParticleStats tmpSt = analyzeParticles(pTmp, vTmp, 0.0);
				if (tmpSt.avgX > peakAvgX)
					peakAvgX = tmpSt.avgX;
			}
		}
	}

	const PxTransform armPose = arm->getGlobalPose();
	const float jointAngle = j->getJointPosition(PxArticulationAxis::eTWIST);
	std::vector<PxVec4> posAfter, velAfter;
	const bool readOk = readBackParticles(rt, h, posAfter, velAfter);
	ParticleStats stAfter = analyzeParticles(posAfter, velAfter, 0.0);
	if (stAfter.avgX > peakAvgX)
		peakAvgX = stAfter.avgX;

	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	scene->removeArticulation(*arti);
	arti->release();
	h.material->release();
	mat->release();
	scene->release();

	const bool noErrors = (rt.err.errorCount == errBefore);
	const float shiftX = peakAvgX - stBefore.avgX;
	const bool pass = readOk && noErrors && armPose.isFinite() && stAfter.allFinite &&
		stAfter.minY >= -0.05f && jointAngle > 0.35f && shiftX > 0.25f && stAfter.maxSpeed < 20.0f;

	std::printf("[AVBD_PBF] rc_articulation_paddle pass=%d angle=%.3f shiftX=%.3f avgX=%.3f minY=%.4f maxV=%.3f errs=%d\n",
		int(pass), jointAngle, shiftX, stAfter.avgX, stAfter.minY, stAfter.maxSpeed, rt.err.errorCount - errBefore);
	return pass;
}

static bool testClothWaterHammock(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, PxSolverType::eAVBD);
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);
	// Safety floor below the hammock to catch any leaked particles cleanly.
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(4.0f, 0.5f, 4.0f));

	// Build a 17x17 horizontal cloth mesh (2.4m x 2.4m) pinned on all 4 boundary edges at y = 1.6m.
	const PxU32 N = 16u;
	const float size = 2.4f;
	const float clothY = 1.6f;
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

	const float thickness = 0.02f;
	PxDeformableSurfaceMaterial* sMat = rt.physics->createDeformableSurfaceMaterial(5.0e5f, 0.3f, 0.1f, thickness, 5.0e-3f, 0.0f, 0.0f);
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
	const PxTransform xform(PxVec3(0.0f, clothY, 0.0f));
	for (PxU32 k = 0; k < nbVerts; ++k)
	{
		cPos[k] = PxVec4(xform.transform(cv[k]), 1.0f);
		cVel[k] = PxVec4(0.0f);
		cRest[k] = PxVec4(cv[k], 0.0f);
	}
	PxDeformableSurfaceExt::distributeDensityToVertices(*surf, 800.0f, thickness, cPos);
	const float halfS = 0.5f * size - 1.0e-3f;
	for (PxU32 k = 0; k < nbVerts; ++k)
		if (PxAbs(cv[k].x) >= halfS || PxAbs(cv[k].z) >= halfS)
			cPos[k].w = 0.0f;

	surf->setSelfCollisionFilterDistance(thickness * 2.5f);
	surf->setSolverIterationCounts(4, 1);
	surf->setLinearDamping(0.2f);
	surf->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	surf->setMaxLinearVelocity(100.0f);
	surf->setNbCollisionPairUpdatesPerTimestep(1);
	surf->setNbCollisionSubsteps(1);
	scene->addActor(*surf);
	PxDeformableSurfaceExt::copyToDevice(*surf, PxDeformableSurfaceDataFlag::eALL, nbVerts, cPos, cVel, cRest);

	// Drop a 10x6x10 = 600 particle water block onto the center of the cloth hammock.
	ParticleHandles h = createFluidBlock(rt, scene, 10, 6, 10, PxVec3(-0.45f, clothY + 0.16f, -0.45f), 0.10f, 1000.0f, 4u, 0.05f, 0.02f);

	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < 120; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	// Read back cloth vertices & particle positions.
	{
		PxScopedCudaLock lock(*rt.cuda);
		PxCudaContext* ctx = rt.cuda->getCudaContext();
		ctx->streamSynchronize(nullptr);
		ctx->memcpyDtoH(cPos, reinterpret_cast<CUdeviceptr>(surf->getPositionInvMassBufferD()), sizeof(PxVec4) * nbVerts);
	}
	float minClothY = 1e9f, centerClothY = clothY;
	bool clothFinite = true;
	for (PxU32 k = 0; k < nbVerts; ++k)
	{
		if (!std::isfinite(cPos[k].x) || !std::isfinite(cPos[k].y) || !std::isfinite(cPos[k].z))
			clothFinite = false;
		if (cPos[k].y < minClothY)
			minClothY = cPos[k].y;
		if (PxAbs(cv[k].x) < 0.01f && PxAbs(cv[k].z) < 0.01f)
			centerClothY = cPos[k].y;
	}
	const float sag = clothY - centerClothY;

	std::vector<PxVec4> pPos, pVel;
	const bool readOk = readBackParticles(rt, h, pPos, pVel);
	ParticleStats st = analyzeParticles(pPos, pVel, 0.0);
	int tunneled = 0;
	int spilled = 0;
	for (const PxVec4& p : pPos)
	{
		if (p.y < 0.5f)
		{
			if (PxAbs(p.x) < 0.95f && PxAbs(p.z) < 0.95f)
				++tunneled;
			else
				++spilled;
		}
	}
	const float tunnelRatio = pPos.empty() ? 1.0f : float(tunneled) / float(pPos.size());
	const float spillRatio = pPos.empty() ? 1.0f : float(spilled) / float(pPos.size());

	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, cPos);
	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	scene->removeActor(*surf);
	surf->release();
	sMat->release();
	mesh->release();
	h.material->release();
	mat->release();
	scene->release();

	const bool noErrors = (rt.err.errorCount == errBefore);
	const bool pass = readOk && noErrors && clothFinite && st.allFinite &&
		sag > 0.05f && sag < 1.10f && tunnelRatio < 0.01f && spillRatio < 0.15f &&
		st.avgY > 0.90f && st.maxSpeed < 20.0f;

	std::printf("[AVBD_PBF] cloth_water_hammock pass=%d sag=%.3f minClothY=%.3f waterAvgY=%.3f tunnel=%.4f spill=%.4f maxV=%.3f errs=%d\n",
		int(pass), sag, minClothY, st.avgY, tunnelRatio, spillRatio, st.maxSpeed, rt.err.errorCount - errBefore);
	return pass;
}

static bool testSoftBodyFluidRigid3Way(Runtime& rt)
{
	const int errBefore = rt.err.errorCount;
	PxScene* scene = createGpuScene(rt, PxSolverType::eAVBD);
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);

	// Water basin: interior x in [-2.0, 2.0], y >= 0, z in [-1.4, 1.4]
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(3.0f, 0.5f, 2.4f));
	addStaticBox(rt.physics, scene, mat, PxVec3(-2.5f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.4f));
	addStaticBox(rt.physics, scene, mat, PxVec3(2.5f, 2.5f, 0.0f), PxVec3(0.5f, 3.0f, 2.4f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, -1.9f), PxVec3(3.0f, 3.0f, 0.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 2.5f, 1.9f), PxVec3(3.0f, 3.0f, 0.5f));

	ParticleHandles h = createFluidBlock(rt, scene, 26, 12, 18, PxVec3(-1.69f, 0.12f, -1.10f), 0.13f, 1000.0f, 4u, 0.02f, 0.02f);

	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < 40; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	// Build a Neo-Hookean softbody cube (0.55m side, light density 450 kg/m^3 -> should float on water!).
	const float boxSize = 0.55f;
	const float halfB = 0.5f * boxSize;
	std::vector<PxVec3> sVerts;
	std::vector<PxU32> sTris;
	auto addQuad = [&](const PxVec3& o, const PxVec3& u, const PxVec3& v) {
		const PxU32 base = PxU32(sVerts.size());
		sVerts.push_back(o);
		sVerts.push_back(o + u);
		sVerts.push_back(o + u + v);
		sVerts.push_back(o + v);
		sTris.push_back(base); sTris.push_back(base + 1u); sTris.push_back(base + 2u);
		sTris.push_back(base); sTris.push_back(base + 2u); sTris.push_back(base + 3u);
	};
	addQuad(PxVec3(halfB, -halfB, -halfB), PxVec3(0.0f, boxSize, 0.0f), PxVec3(0.0f, 0.0f, boxSize));
	addQuad(PxVec3(-halfB, -halfB, -halfB), PxVec3(0.0f, 0.0f, boxSize), PxVec3(0.0f, boxSize, 0.0f));
	addQuad(PxVec3(-halfB, halfB, -halfB), PxVec3(0.0f, 0.0f, boxSize), PxVec3(boxSize, 0.0f, 0.0f));
	addQuad(PxVec3(-halfB, -halfB, -halfB), PxVec3(boxSize, 0.0f, 0.0f), PxVec3(0.0f, 0.0f, boxSize));
	addQuad(PxVec3(-halfB, -halfB, halfB), PxVec3(boxSize, 0.0f, 0.0f), PxVec3(0.0f, boxSize, 0.0f));
	addQuad(PxVec3(-halfB, -halfB, -halfB), PxVec3(0.0f, boxSize, 0.0f), PxVec3(boxSize, 0.0f, 0.0f));
	PxSimpleTriangleMesh stm;
	stm.points.count = PxU32(sVerts.size());
	stm.points.stride = sizeof(PxVec3);
	stm.points.data = sVerts.data();
	stm.triangles.count = PxU32(sTris.size() / 3u);
	stm.triangles.stride = 3u * sizeof(PxU32);
	stm.triangles.data = sTris.data();
	PxCookingParams cp(rt.physics->getTolerancesScale());
	cp.buildGPUData = true;
	cp.meshWeldTolerance = 0.001f;
	cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
	PxDeformableVolumeMesh* volMesh = PxDeformableVolumeExt::createDeformableVolumeMesh(cp, stm, 3u, rt.physics->getPhysicsInsertionCallback());

	PxDeformableVolumeMaterial* vMat = rt.physics->createDeformableVolumeMaterial(8.0e4f, 0.35f, 0.1f, 0.02f);
	vMat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
	PxDeformableVolume* vol = rt.physics->createDeformableVolume(*rt.cuda);
	PxShape* vShape = rt.physics->createShape(PxTetrahedronMeshGeometry(volMesh->getCollisionMesh()), &vMat, 1u, true,
		PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
	vShape->setContactOffset(0.05f);
	vShape->setRestOffset(0.0f);
	vol->attachShape(*vShape);
	vShape->release();
	vol->attachSimulationMesh(*volMesh->getSimulationMesh(), *volMesh->getDeformableVolumeAuxData());
	vol->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
	vol->setSolverIterationCounts(4u, 1u);
	vol->setLinearDamping(0.3f);
	vol->setMaxLinearVelocity(100.0f);
	scene->addActor(*vol);

	PxVec4 *sp = nullptr, *sv = nullptr, *cpBuf = nullptr, *rp = nullptr;
	PxDeformableVolumeExt::allocateAndInitializeHostMirror(*vol, rt.cuda, sp, sv, cpBuf, rp);
	PxDeformableVolumeExt::transform(*vol, PxTransform(PxVec3(-0.75f, 1.55f, 0.0f)), 1.0f, sp, sv, cpBuf, rp);
	PxDeformableVolumeExt::updateMass(*vol, 450.0f, 50.0f, sp);
	const PxU32 nv = vol->getSimulationMesh()->getNbVertices();
	for (PxU32 i = 0u; i < nv; ++i)
		sv[i] = PxVec4(0.0f);
	PxDeformableVolumeExt::copyToDevice(*vol, PxDeformableVolumeDataFlag::eALL, sp, sv, cpBuf, rp);

	// Alongside the floating softbody, drop a heavy dynamic rigid cube (1500 kg/m^3 -> sinks!).
	PxRigidDynamic* heavyBox = rt.physics->createRigidDynamic(PxTransform(PxVec3(0.75f, 1.55f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*heavyBox, PxBoxGeometry(0.25f, 0.25f, 0.25f), *mat);
	PxRigidBodyExt::updateMassAndInertia(*heavyBox, 1500.0f);
	heavyBox->setLinearDamping(0.2f);
	scene->addActor(*heavyBox);

	for (int s = 0; s < 180; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}

	// Read back softbody sim vertices & heavy rigid pose & water particles.
	{
		PxScopedCudaLock lock(*rt.cuda);
		PxCudaContext* ctx = rt.cuda->getCudaContext();
		ctx->streamSynchronize(nullptr);
		ctx->memcpyDtoH(sp, reinterpret_cast<CUdeviceptr>(vol->getSimPositionInvMassBufferD()), sizeof(PxVec4) * nv);
	}
	double softSumY = 0.0;
	bool softFinite = true;
	for (PxU32 i = 0u; i < nv; ++i)
	{
		if (!std::isfinite(sp[i].x) || !std::isfinite(sp[i].y) || !std::isfinite(sp[i].z))
			softFinite = false;
		softSumY += sp[i].y;
	}
	const float softAvgY = (nv > 0u) ? float(softSumY / double(nv)) : 0.0f;
	const PxTransform heavyPose = heavyBox->getGlobalPose();

	std::vector<PxVec4> pPos, pVel;
	const bool readOk = readBackParticles(rt, h, pPos, pVel);
	ParticleStats st = analyzeParticles(pPos, pVel, 0.0);

	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, sp);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, sv);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, cpBuf);
	PX_EXT_PINNED_MEMORY_FREE(*rt.cuda, rp);
	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	scene->removeActor(*vol);
	vol->release();
	vMat->release();
	volMesh->release();
	h.material->release();
	mat->release();
	scene->release();

	const bool noErrors = (rt.err.errorCount == errBefore);
	const bool pass = readOk && noErrors && softFinite && heavyPose.isFinite() && st.allFinite &&
		st.minY >= -0.05f && softAvgY > 0.75f && heavyPose.p.y < softAvgY - 0.25f;

	std::printf("[AVBD_PBF] softbody_fluid_rigid_3way pass=%d softAvgY=%.3f heavyRigidY=%.3f waterAvgY=%.3f minY=%.4f errs=%d\n",
		int(pass), softAvgY, heavyPose.p.y, st.avgY, st.minY, rt.err.errorCount - errBefore);
	return pass;
}

static double runScaleBench(
	Runtime& rt, PxSolverType::Enum solverType,
	PxU32 nx, PxU32 ny, PxU32 nz, float spacing, bool withRigids,
	int warmupSteps, int timedSteps)
{
	const PxU32 totalP = nx * ny * nz;
	PxScene* scene = createGpuScene(rt, solverType, PxMax(1u << 20, totalP * 4u));
	PxMaterial* mat = rt.physics->createMaterial(0.1f, 0.1f, 0.0f);

	const float spanX = float(nx) * spacing * 1.45f;
	const float spanZ = float(nz) * spacing * 1.15f;
	const float hx = 0.5f * spanX;
	const float hz = 0.5f * spanZ;
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, -0.5f, 0.0f), PxVec3(hx + 1.0f, 0.5f, hz + 1.0f));
	addStaticBox(rt.physics, scene, mat, PxVec3(-hx - 0.5f, 4.0f, 0.0f), PxVec3(0.5f, 4.5f, hz + 1.0f));
	addStaticBox(rt.physics, scene, mat, PxVec3(hx + 0.5f, 4.0f, 0.0f), PxVec3(0.5f, 4.5f, hz + 1.0f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 4.0f, -hz - 0.5f), PxVec3(hx + 1.0f, 4.5f, 0.5f));
	addStaticBox(rt.physics, scene, mat, PxVec3(0.0f, 4.0f, hz + 0.5f), PxVec3(hx + 1.0f, 4.5f, 0.5f));

	ParticleHandles h = createFluidBlock(rt, scene, nx, ny, nz,
		PxVec3(-hx + 0.12f, 0.12f, -0.5f * float(nz) * spacing), spacing, 1000.0f, 4u);

	if (withRigids)
	{
		for (int i = 0; i < 8; ++i)
		{
			const float rx = -0.35f * spanX + float(i % 4) * (0.22f * spanX);
			const float rz = (i < 4 ? -0.22f : 0.22f) * spanZ;
			PxRigidDynamic* box = rt.physics->createRigidDynamic(PxTransform(PxVec3(rx, float(ny) * spacing + 0.45f, rz)));
			PxRigidActorExt::createExclusiveShape(*box, PxBoxGeometry(0.28f, 0.28f, 0.28f), *mat);
			PxRigidBodyExt::updateMassAndInertia(*box, (i % 2 == 0) ? 500.0f : 800.0f);
			scene->addActor(*box);
		}
	}

	const float dt = 1.0f / 60.0f;
	for (int s = 0; s < warmupSteps; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}
	const auto t0 = std::chrono::steady_clock::now();
	for (int s = 0; s < timedSteps; ++s)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
	}
	const auto t1 = std::chrono::steady_clock::now();
	const double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(timedSteps);

	h.system->removeParticleBuffer(h.buffer);
	h.buffer->release();
	scene->removeActor(*h.system);
	h.system->release();
	h.material->release();
	mat->release();
	scene->release();
	return avgMs;
}

} // namespace

int main(int argc, char** argv)
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	bool runBench = false;
	bool benchOnly = false;
	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--bench") == 0)
			runBench = true;
		else if (std::strcmp(argv[i], "--bench-only") == 0)
		{
			runBench = true;
			benchOnly = true;
		}
	}

	Runtime rt;
	if (!rt.init())
	{
		std::fprintf(stderr, "Failed to initialize PhysX GPU runtime.\n");
		return 1;
	}

	int passed = 0;
	int total = 0;

	ParticleStats avbdDam, tgsDam;
	if (!benchOnly)
	{
		++total; if (testDamBreak(rt, PxSolverType::eAVBD, "dam_break_avbd", avbdDam)) ++passed;
		++total; if (testDamBreak(rt, PxSolverType::eTGS, "dam_break_tgs_ref", tgsDam)) ++passed;
		++total; if (testKinematicPaddle(rt)) ++passed;
		++total; if (testStaticTrimeshBowl(rt)) ++passed;
		++total; if (testArchimedesBuoyancy(rt, PxSolverType::eAVBD, "buoyancy_avbd")) ++passed;
		testArchimedesBuoyancy(rt, PxSolverType::eTGS, "buoyancy_tgs_info"); // informational comparison (native TGS sinks light boxes)
		++total; if (testRigidSplashDrag(rt)) ++passed;
		++total; if (testRcArticulationPaddle(rt)) ++passed;
		++total; if (testClothWaterHammock(rt)) ++passed;
		++total; if (testSoftBodyFluidRigid3Way(rt)) ++passed;

		std::printf("[AVBD_PBF_SUMMARY] passed=%d total=%d avbd_ms=%.3f tgs_ms=%.3f speedup=%.2fx\n",
			passed, total, avbdDam.avgStepMs, tgsDam.avgStepMs,
			(avbdDam.avgStepMs > 0.0) ? (tgsDam.avgStepMs / avbdDam.avgStepMs) : 0.0);
	}

	if (runBench)
	{
		struct BenchSpec { const char* name; PxU32 nx, ny, nz; float spacing; bool rigids; };
		const BenchSpec specs[] = {
			{ "dam_20k",           32u, 20u, 32u, 0.10f, false },
			{ "dam_50k_8rigids",   50u, 20u, 50u, 0.10f, true  },
			{ "dam_100k",          64u, 25u, 64u, 0.10f, false },
			{ "dam_200k",          80u, 25u,100u, 0.10f, false },
		};
		for (const BenchSpec& sp : specs)
		{
			const double avbdMs = runScaleBench(rt, PxSolverType::eAVBD, sp.nx, sp.ny, sp.nz, sp.spacing, sp.rigids, 20, 60);
			const double tgsMs  = runScaleBench(rt, PxSolverType::eTGS,  sp.nx, sp.ny, sp.nz, sp.spacing, sp.rigids, 20, 60);
			std::printf("[AVBD_PBF_BENCH] %-16s N=%6u avbd_ms=%6.3f tgs_ms=%6.3f speedup=%.2fx\n",
				sp.name, sp.nx * sp.ny * sp.nz, avbdMs, tgsMs, (avbdMs > 0.0) ? (tgsMs / avbdMs) : 0.0);
		}
	}

	rt.release();
	return (passed == total) ? 0 : 1;
}
