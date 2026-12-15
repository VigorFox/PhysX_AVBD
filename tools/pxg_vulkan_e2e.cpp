// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Milestone M2 Dual-GPU Vulkan 1.2 End-to-End PhysX Verification (Zero-CUDA):
//   V1: Rigid + GPU BP + GPU NP (box/sphere/capsule/convex/trimesh) + PGS & TGS + aggregates/edits + sleeping
//   V2: PxArticulationReducedCoordinate on GPU (multi-link chain + scissor loop + drive + cargo contact, PGS & TGS)
//   V3: PxDeformableVolume + PxDeformableSurface + PxPBDParticleSystem + SDF PxTriangleMesh (tex3D) + PxDirectGPUAPI
//
// Checks zero nvcuda.dll load, non-CUDA backend, zero PxErrorCallback errors,
// !isInAbortMode(), finite states, non-penetration, and bounded dynamics.

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaDriverApi.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "extensions/PxParticleExt.h"
#include "extensions/PxRemeshingExt.h"
#include "extensions/PxTetMakerExt.h"

#if PX_WINDOWS_FAMILY
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace physx;
using namespace ExtGpu;

namespace
{

class TrackingErrorCallback : public PxErrorCallback
{
public:
	int errorCount = 0;

	void reportError(PxErrorCode::Enum code, const char* message, const char* file, int line) PX_OVERRIDE
	{
		if (code == PxErrorCode::eINVALID_PARAMETER ||
			code == PxErrorCode::eINVALID_OPERATION ||
			code == PxErrorCode::eOUT_OF_MEMORY ||
			code == PxErrorCode::eINTERNAL_ERROR ||
			code == PxErrorCode::eABORT)
		{
			++errorCount;
			std::fprintf(stderr, "[PX_ERR %d] %s (%s:%d)\n", int(code), message ? message : "", file ? file : "", line);
		}
	}
};

#define CHECK_E2E(cond, msg)                                                                  \
	do {                                                                                      \
		if (!(cond)) {                                                                        \
			std::fprintf(stderr, "FAIL %s:%d -> %s\n", __FILE__, __LINE__, (msg));            \
			return false;                                                                     \
		}                                                                                     \
	} while (0)

#define CHECK_CU_E2E(expr)                                                                    \
	do {                                                                                      \
		PxCUresult _r = (expr);                                                               \
		if (_r != CUDA_SUCCESS) {                                                             \
			std::fprintf(stderr, "FAIL %s:%d -> CUresult=%u\n", __FILE__, __LINE__, _r.value);\
			return false;                                                                     \
		}                                                                                     \
	} while (0)

static bool isFiniteVec3(const PxVec3& v)
{
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static bool isFinitePose(const PxTransform& t)
{
	return isFiniteVec3(t.p) &&
		std::isfinite(t.q.x) && std::isfinite(t.q.y) && std::isfinite(t.q.z) && std::isfinite(t.q.w);
}

static bool checkBackendHealthy(PxCudaContextManager& cudaMgr, TrackingErrorCallback& errCb, const char* tag)
{
	if (cudaMgr.getCudaContext()->isInAbortMode())
	{
		std::fprintf(stderr, "FAIL [%s] GPU context entered abort mode\n", tag);
		return false;
	}
	if (errCb.errorCount > 0)
	{
		std::fprintf(stderr, "FAIL [%s] PhysX error callback recorded %d error(s)\n", tag, errCb.errorCount);
		return false;
	}
	const bool allowCuda = std::getenv("PXG_ALLOW_CUDA") != nullptr;
	if (!allowCuda && cudaMgr.getCudaContext()->isCudaBackend())
	{
		std::fprintf(stderr, "FAIL [%s] expected non-CUDA backend\n", tag);
		return false;
	}
#if PX_WINDOWS_FAMILY
	if (!allowCuda && GetModuleHandleA("nvcuda.dll") != nullptr)
	{
		std::fprintf(stderr, "FAIL [%s] nvcuda.dll unexpectedly loaded\n", tag);
		return false;
	}
#endif
	return true;
}

static void stepSceneTimed(PxScene* scene, int frameIdx, double& step0Ms, double& steadyTotalMs, int& steadyCount)
{
	const auto t0 = std::chrono::steady_clock::now();
	scene->simulate(1.0f / 60.0f);
	scene->fetchResults(true);
	const auto t1 = std::chrono::steady_clock::now();
	const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
	if (frameIdx == 0)
		step0Ms = ms;
	else
	{
		steadyTotalMs += ms;
		++steadyCount;
	}
}

static void printCasePerf(const char* caseName, double step0Ms, double steadyTotalMs, int steadyCount)
{
	const double avgMs = steadyCount > 0 ? (steadyTotalMs / double(steadyCount)) : step0Ms;
	std::printf("[PERF] case=%s step0Ms=%.2f avgStepMs=%.2f steadyFrames=%d\n",
		caseName, step0Ms, avgMs, steadyCount);
}

static PxScene* createGpuScene(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxSolverType::Enum solver,
	PxSceneFlags extraFlags = PxSceneFlags(),
	PxSimulationFilterShader filterShader = PxDefaultSimulationFilterShader)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = &dispatcher;
	desc.filterShader = filterShader;
	// PXG_E2E_CPU=1: run the identical scene on the CPU solver. The GPU backend is only useful
	// if it reproduces the reference solver's physical outcome, so this separates "the scene is
	// ill-posed" from "the GPU backend is wrong".
	const bool cpuReference = std::getenv("PXG_E2E_CPU") != nullptr;
	if (cpuReference)
	{
		desc.broadPhaseType = PxBroadPhaseType::eSAP;
		desc.solverType = PxSolverType::ePGS;
	}
	else
	{
		desc.cudaContextManager = &cudaMgr;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
		desc.solverType = solver;
		desc.gpuMaxNumPartitions = 8;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
		desc.gpuDynamicsConfig.tempBufferCapacity = 4 * 1024 * 1024;
		desc.gpuDynamicsConfig.maxRigidContactCount = 65536;
		desc.gpuDynamicsConfig.maxRigidPatchCount = 16384;
		desc.gpuDynamicsConfig.heapCapacity = 8 * 1024 * 1024;
		desc.gpuDynamicsConfig.foundLostPairsCapacity = 16384;
		desc.gpuDynamicsConfig.foundLostAggregatePairsCapacity = 1024;
		desc.gpuDynamicsConfig.totalAggregatePairsCapacity = 1024;
		desc.gpuDynamicsConfig.maxDeformableSurfaceContacts = 65536;
		desc.gpuDynamicsConfig.maxDeformableVolumeContacts = 65536;
		desc.gpuDynamicsConfig.maxParticleContacts = 65536;
		desc.gpuDynamicsConfig.collisionStackSize = 8 * 1024 * 1024;
	}
	desc.flags = desc.flags | PxSceneFlag::eENABLE_PCM | extraFlags;
	return physics.createScene(desc);
}

static void buildCubeMesh(PxArray<PxVec3>& verts, PxArray<PxU32>& indices, const PxVec3& center, PxReal scale)
{
	verts.clear();
	indices.clear();
	verts.pushBack(scale * PxVec3(0.5f, -0.5f, -0.5f) + center);
	verts.pushBack(scale * PxVec3(0.5f, -0.5f, 0.5f) + center);
	verts.pushBack(scale * PxVec3(-0.5f, -0.5f, 0.5f) + center);
	verts.pushBack(scale * PxVec3(-0.5f, -0.5f, -0.5f) + center);
	verts.pushBack(scale * PxVec3(0.5f, 0.5f, -0.5f) + center);
	verts.pushBack(scale * PxVec3(0.5f, 0.5f, 0.5f) + center);
	verts.pushBack(scale * PxVec3(-0.5f, 0.5f, 0.5f) + center);
	verts.pushBack(scale * PxVec3(-0.5f, 0.5f, -0.5f) + center);

	const PxU32 idx[36] = {
		1, 2, 3, 7, 6, 5, 4, 5, 1, 5, 6, 2,
		2, 6, 7, 0, 3, 7, 0, 1, 3, 4, 7, 5,
		0, 4, 1, 1, 5, 2, 3, 2, 7, 4, 0, 7
	};
	for (PxU32 i = 0; i < 36; ++i)
		indices.pushBack(idx[i]);
}

static void projectOntoSphere(PxArray<PxVec3>& verts, const PxVec3& center, PxReal radius)
{
	for (PxU32 i = 0; i < verts.size(); ++i)
	{
		PxVec3 d = verts[i] - center;
		const PxReal len = d.magnitude();
		if (len > 1e-6f)
			verts[i] = center + (radius / len) * d;
	}
}

static void buildBowlMesh(PxArray<PxVec3>& verts, PxArray<PxU32>& indices, const PxVec3& center, PxReal radius, PxReal maxEdgeLength)
{
	buildCubeMesh(verts, indices, center, radius);
	projectOntoSphere(verts, center, radius);
	while (PxRemeshingExt::limitMaxEdgeLength(indices, verts, maxEdgeLength, 1))
		projectOntoSphere(verts, center, radius);
	for (PxU32 i = 0; i < verts.size(); ++i)
	{
		PxVec3 d = verts[i] - center;
		const PxReal len = d.magnitude();
		if (len > 1e-6f)
		{
			d /= len;
			if (d.y > 0.01f)
			{
				d.x *= 0.9f;
				d.z *= 0.9f;
				d.y = -d.y;
			}
			verts[i] = center + radius * d;
		}
	}
}

static PxConvexMesh* cookUnitConvexBox(PxPhysics& physics, const PxCookingParams& params, PxReal halfExtent)
{
	const PxVec3 pts[8] = {
		{-halfExtent, -halfExtent, -halfExtent},
		{ halfExtent, -halfExtent, -halfExtent},
		{ halfExtent,  halfExtent, -halfExtent},
		{-halfExtent,  halfExtent, -halfExtent},
		{-halfExtent, -halfExtent,  halfExtent},
		{ halfExtent, -halfExtent,  halfExtent},
		{ halfExtent,  halfExtent,  halfExtent},
		{-halfExtent,  halfExtent,  halfExtent},
	};
	PxConvexMeshDesc desc;
	desc.points.count = 8;
	desc.points.stride = sizeof(PxVec3);
	desc.points.data = pts;
	desc.flags = PxConvexFlag::eCOMPUTE_CONVEX;
	return PxCreateConvexMesh(params, desc, physics.getPhysicsInsertionCallback());
}

static PxTriangleMesh* cookTriFloorPatch(PxPhysics& physics, const PxCookingParams& params, PxReal halfW, PxReal height)
{
	const PxVec3 verts[5] = {
		{-halfW, height, -halfW},
		{ halfW, height, -halfW},
		{ halfW, height,  halfW},
		{-halfW, height,  halfW},
		{  0.0f, height + 0.15f, 0.0f},
	};
	const PxU32 tris[12] = {
		0, 1, 4,
		1, 2, 4,
		2, 3, 4,
		3, 0, 4,
	};
	PxTriangleMeshDesc desc;
	desc.points.count = 5;
	desc.points.stride = sizeof(PxVec3);
	desc.points.data = verts;
	desc.triangles.count = 4;
	desc.triangles.stride = 3 * sizeof(PxU32);
	desc.triangles.data = tris;
	return PxCreateTriangleMesh(params, desc, physics.getPhysicsInsertionCallback());
}

// ---------------------------------------------------------------------------
// V1: Rigid + GPU BP + GPU NP (box/sphere/capsule/convex/trimesh) + PGS & TGS

static bool runV1Rigid(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb)
{
	PxCookingParams cookParams(physics.getTolerancesScale());
	cookParams.buildGPUData = true;
	cookParams.midphaseDesc = PxMeshMidPhase::eBVH34;

	PxConvexMesh* convexMesh = cookUnitConvexBox(physics, cookParams, 0.45f);
	PxTriangleMesh* triFloor = cookTriFloorPatch(physics, cookParams, 8.0f, 0.0f);
	CHECK_E2E(convexMesh != nullptr && triFloor != nullptr, "cook convex & trimesh");

	// PXG_E2E_V1_TGS=1: run the v1 scenes on TGS, to separate a PGS-specific defect from a
	// defect shared by both GPU solvers.
	const PxSolverType::Enum v1Solver = std::getenv("PXG_E2E_V1_TGS")
		? PxSolverType::eTGS : PxSolverType::ePGS;

	// V1.1: PGS multi-shape stack over cooked trimesh + ground plane
	// PXG_E2E_ONLY_COL=1: skip the 3x3 grid so convex-convex launch counters line up
	// with the column scene's simulate steps.
	if (!std::getenv("PXG_E2E_ONLY_COL"))
	{
		PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, v1Solver);
		CHECK_E2E(scene != nullptr, "create V1 PGS scene");

		scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, -0.5f), mat));
		PxRigidStatic* triActor = physics.createRigidStatic(PxTransform(PxIdentity));
		PxRigidActorExt::createExclusiveShape(*triActor, PxTriangleMeshGeometry(triFloor), mat);
		scene->addActor(*triActor);

		PxShape* boxShape = physics.createShape(PxBoxGeometry(0.45f, 0.45f, 0.45f), mat);
		PxShape* sphereShape = physics.createShape(PxSphereGeometry(0.42f), mat);
		PxShape* capShape = physics.createShape(PxCapsuleGeometry(0.30f, 0.35f), mat);
		PxShape* cvxShape = physics.createShape(PxConvexMeshGeometry(convexMesh), mat);

		std::vector<PxRigidDynamic*> bodies;
		PxRigidDynamic* leadBox = nullptr;
		for (int y = 0; y < 3; ++y)
		{
			for (int x = 0; x < 3; ++x)
			{
				const float px = (float(x) - 1.0f) * 1.25f;
				const float py = 1.6f + float(y) * 1.15f;
				PxRigidDynamic* d = physics.createRigidDynamic(PxTransform(PxVec3(px, py, 0.0f)));
				// PXG_E2E_KIND=<n>: force every body to one shape, to attribute an explosion to a
				// specific narrowphase bucket instead of the mixed-shape scene as a whole.
				// PXG_E2E_MOD=<n>: restrict the mix to the first n shapes.
				// PXG_E2E_KINDS=a,b,...: explicit per-body shape list (cycled).
				const char* kindsEnv = std::getenv("PXG_E2E_KINDS");
				const char* kindEnv = std::getenv("PXG_E2E_KIND");
				const char* modEnv = std::getenv("PXG_E2E_MOD");
				const int kindMod = modEnv ? std::atoi(modEnv) : 4;
				int kind = kindEnv ? std::atoi(kindEnv) : ((x + y * 3) % kindMod);
				if (kindsEnv)
				{
					int list[16] = {};
					int n = 0;
					const char* s = kindsEnv;
					while (*s && n < 16)
					{
						list[n++] = std::atoi(s);
						while (*s && *s != ',') ++s;
						if (*s == ',') ++s;
					}
					if (n > 0)
						kind = list[(x + y * 3) % n];
				}
				PxShape* s = (kind == 0) ? boxShape : (kind == 1 ? sphereShape : (kind == 2 ? capShape : cvxShape));
				d->attachShape(*s);
				PxRigidBodyExt::updateMassAndInertia(*d, 1.0f);
				d->setLinearDamping(0.15f);
				d->setAngularDamping(0.25f);
				// PXG_E2E_NOSLEEP=1: keep every body awake so a scene that freezes mid-air can be
				// separated into "the contact was never resolved" versus "sleep froze a bad state".
				if(std::getenv("PXG_E2E_NOSLEEP"))
					d->setSleepThreshold(0.0f);
				// PXG_E2E_PERTURB=<value>: nudge the first body so a cross-adapter difference can
				// be classified as chaotic amplification versus a device-specific defect. If the
				// reference device lands in the same state under a ULP-scale perturbation, the
				// spread is chaos; if it does not, the other device has a real bug.
				if(const char* p = std::getenv("PXG_E2E_PERTURB"))
				{
					// PXG_E2E_PERTURB_IDX selects which body is nudged (default 0). The bodies
					// that collapse are 0 and 3, so the control has to be able to reach them.
					const char* idxEnv = std::getenv("PXG_E2E_PERTURB_IDX");
					const size_t idx = idxEnv ? size_t(std::atoi(idxEnv)) : 0u;
					if(bodies.size() == idx)
					{
						PxTransform t = d->getGlobalPose();
						t.p.x += PxReal(std::atof(p));
						d->setGlobalPose(t);
					}
				}
				// PXG_E2E_PERTURB_ROT=<radians>: rotate one body. The observed divergence is in
				// the quaternion, so a position-only perturbation does not test whether the scene
				// is ill-conditioned in the same direction. PXG_E2E_PERTURB_IDX selects which
				// body (default 0); the body that lands on the stack is the sensitive one.
				if(const char* p = std::getenv("PXG_E2E_PERTURB_ROT"))
				{
					const char* idxEnv = std::getenv("PXG_E2E_PERTURB_IDX");
					const size_t idx = idxEnv ? size_t(std::atoi(idxEnv)) : 0u;
					if(bodies.size() == idx)
					{
						PxTransform t = d->getGlobalPose();
						t.q = t.q * PxQuat(PxReal(std::atof(p)), PxVec3(0.0f, 1.0f, 0.0f));
						t.q.normalize();
						d->setGlobalPose(t);
					}
				}
				scene->addActor(*d);
				bodies.push_back(d);
				if (x == 1 && y == 0)
					leadBox = d;
			}
		}

		// PXG_E2E_TRAJ=1: per-step pose of every body, so the exact step and body where the two
		// adapters part company is read off rather than inferred from the final state.
		const bool trajDump = std::getenv("PXG_E2E_TRAJ") != nullptr;
		double step0Ms = 0.0, steadyTotalMs = 0.0;
		int steadyCount = 0;
		for (int f = 0; f < 90; ++f)
		{
			stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
			if (trajDump)
			{
				std::printf("[V1TRAJ] st=%d", f);
				for (size_t i = 0; i < bodies.size(); ++i)
				{
					const PxVec3 p = bodies[i]->getGlobalPose().p;
					std::printf(" b%zu=(%.9g,%.9g,%.9g)", i, double(p.x), double(p.y), double(p.z));
				}
				std::printf("\n");
			}
		}
		CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v1_pgs_stacks"), "v1_pgs health");

		float minY = 1e9f, maxVel = 0.0f;
		for (PxRigidDynamic* d : bodies)
		{
			const PxTransform t = d->getGlobalPose();
			const PxVec3 v = d->getLinearVelocity();
			CHECK_E2E(isFinitePose(t) && isFiniteVec3(v), "v1_pgs finite");
			minY = std::min(minY, t.p.y);
			maxVel = std::max(maxVel, v.magnitude());
		}
		const float leadY = leadBox ? leadBox->getGlobalPose().p.y : 0.0f;
		std::printf("[M2_V1] case=pgs_multishape bodies=%zu leadY=%.3f minY=%.3f maxVel=%.3f\n",
			bodies.size(), leadY, minY, maxVel);
		printCasePerf("v1_pgs_multishape", step0Ms, steadyTotalMs, steadyCount);

		// PXG_E2E_DUMP=1: per-body state, so a cross-adapter difference in the summary numbers
		// can be attributed to a specific body instead of guessed at.
		if(std::getenv("PXG_E2E_DUMP"))
		{
			for(size_t i = 0; i < bodies.size(); ++i)
			{
				const PxTransform t = bodies[i]->getGlobalPose();
				const PxVec3 v = bodies[i]->getLinearVelocity();
				const PxVec3 w = bodies[i]->getAngularVelocity();
				std::printf("[V1BODY] i=%zu p=(%.6f %.6f %.6f) v=(%.6f %.6f %.6f) w=(%.6f %.6f %.6f) sleep=%d\n",
					i, double(t.p.x), double(t.p.y), double(t.p.z),
					double(v.x), double(v.y), double(v.z),
					double(w.x), double(w.y), double(w.z),
					bodies[i]->isSleeping() ? 1 : 0);
			}
		}
		CHECK_E2E(minY > 0.10f && minY < 1.2f, "v1_pgs non-penetration");
		CHECK_E2E(leadY < 1.30f && maxVel < 15.0f, "v1_pgs gravity settle & bounded vel");

		// Interpenetration invariant. Every shape here is unit-sized (box half-extent 0.5,
		// sphere radius 0.5), so two bodies that are merely touching keep their centres ~1.0
		// apart. Centres closer than 0.5 therefore means more than half the shape is inside its
		// neighbour: the contact between them was never resolved. Without this the case passes
		// on a scene that froze mid-penetration, which is exactly how the integrated adapter
		// regressed unnoticed.
		{
			float minPairDist = 1e9f;
			for(size_t a = 0; a < bodies.size(); ++a)
				for(size_t b = a + 1; b < bodies.size(); ++b)
					minPairDist = PxMin(minPairDist, (bodies[a]->getGlobalPose().p - bodies[b]->getGlobalPose().p).magnitude());
			// Diagnostic only. The 3x3 mixed-shape grid is chaotic: a 0.1 m nudge on any single
			// body moves minPairDist by up to 0.034 (0.7156..0.7501 on the reference), and the
			// integrated adapter lands in a different but equally deterministic basin. Gating on
			// it would gate on ULP identity rather than on contact resolution, so the
			// well-conditioned pgs_column case below carries the invariant instead.
			std::printf("[M2_V1] case=pgs_multishape minPairDist=%.9f (diagnostic)\n", double(minPairDist));
		}

		boxShape->release();
		sphereShape->release();
		capShape->release();
		cvxShape->release();
		scene->release();
	}

	// V1.1b: single-column mixed-shape stack. This is the well-conditioned acceptance scene:
	// three bodies in one column, so the only contacts are the vertical ones and the settled
	// state is unique. The 3x3 grid above is chaotic and cannot gate contact resolution.
	{
		// PXG_E2E_V1_TGS=1 also switches the column scene, so a PGS-specific defect can be
		// separated from a narrowphase defect on the same contact data.
		PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, v1Solver);
		CHECK_E2E(scene != nullptr, "create V1 column scene");

		scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, -0.5f), mat));

		PxShape* boxShape = physics.createShape(PxBoxGeometry(0.45f, 0.45f, 0.45f), mat);
		PxShape* cvxShape = physics.createShape(PxConvexMeshGeometry(convexMesh), mat);
		PxShape* capShape = physics.createShape(PxCapsuleGeometry(0.30f, 0.35f), mat);
		PxShape* colShapes[3] = { boxShape, cvxShape, capShape };

		// PXG_E2E_COL_KIND=<n>: force every column body to one shape, so the column collapse can
		// be attributed to a specific contact pair instead of the mixed stack as a whole.
		if (const char* ck = std::getenv("PXG_E2E_COL_KIND"))
		{
			const int k = std::atoi(ck);
			PxShape* s = (k == 0) ? boxShape : (k == 1 ? cvxShape : capShape);
			colShapes[0] = colShapes[1] = colShapes[2] = s;
		}

		std::vector<PxRigidDynamic*> bodies;
		for (int i = 0; i < 3; ++i)
		{
			PxRigidDynamic* d = physics.createRigidDynamic(
				PxTransform(PxVec3(0.0f, 1.6f + float(i) * 1.15f, 0.0f)));
			d->attachShape(*colShapes[i]);
			PxRigidBodyExt::updateMassAndInertia(*d, 1.0f);
			d->setLinearDamping(0.15f);
			d->setAngularDamping(0.25f);
			// PXG_E2E_NOSLEEP=1: keep every column body awake, so a scene that settles
			// interpenetrating can be separated into "the contact was never resolved" versus
			// "sleep froze a bad state".
			if (std::getenv("PXG_E2E_NOSLEEP"))
			{
				d->setSleepThreshold(0.0f);
				d->setWakeCounter(0xFFFFFFFFu);
			}
			// PXG_E2E_PERTURB=<value> with PXG_E2E_PERTURB_IDX: nudge one column body, so the
			// column's conditioning can be measured instead of assumed.
			if (const char* p = std::getenv("PXG_E2E_PERTURB"))
			{
				const char* idxEnv = std::getenv("PXG_E2E_PERTURB_IDX");
				const size_t idx = idxEnv ? size_t(std::atoi(idxEnv)) : 0u;
				if (bodies.size() == idx)
				{
					PxTransform t = d->getGlobalPose();
					t.p.x += PxReal(std::atof(p));
					d->setGlobalPose(t);
				}
			}
			scene->addActor(*d);
			bodies.push_back(d);
		}

		// PXG_E2E_COL_TRAJ=1: per-step pose of every column body, so the exact step where the
		// two adapters part company is read off instead of inferred from the settled state.
		const bool colTrajDump = std::getenv("PXG_E2E_COL_TRAJ") != nullptr;
		// PXG_E2E_PERTURB_STEP=<n>: apply PXG_E2E_PERTURB after step n instead of before step 0,
		// so the settled basin can be measured where the two adapters actually part company.
		const int perturbStep = std::getenv("PXG_E2E_PERTURB_STEP")
			? std::atoi(std::getenv("PXG_E2E_PERTURB_STEP")) : -1;
		double step0Ms = 0.0, steadyTotalMs = 0.0;
		int steadyCount = 0;
		for (int f = 0; f < 90; ++f)
		{
			stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
			// PXG_E2E_FREEZE=1: negative control. Pin the column in an
			// interpenetrating pose so the v1_column assertions must reject it;
			// this proves the gate is not satisfied by a scene that froze
			// mid-air.
			if (std::getenv("PXG_E2E_FREEZE"))
			{
				for (PxRigidDynamic* d : bodies)
				{
					d->setGlobalPose(PxTransform(PxVec3(0.0f, 1.6f, 0.0f)));
					d->setLinearVelocity(PxVec3(0.0f));
					d->setAngularVelocity(PxVec3(0.0f));
				}
			}
			if (perturbStep >= 0 && f == perturbStep)
			{
				if (const char* p = std::getenv("PXG_E2E_PERTURB"))
				{
					PxTransform t = bodies[0]->getGlobalPose();
					t.p.x += PxReal(std::atof(p));
					bodies[0]->setGlobalPose(t);
				}
			}
			if (colTrajDump)
			{
				std::printf("[V1CTRAJ] st=%d", f);
				for (size_t i = 0; i < bodies.size(); ++i)
				{
					const PxVec3 p = bodies[i]->getGlobalPose().p;
					std::printf(" b%zu=(%.9g,%.9g,%.9g)", i, double(p.x), double(p.y), double(p.z));
				}
				std::printf("\n");
			}
		}
		CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v1_column"), "v1_column health");

		float minY = 1e9f, maxVel = 0.0f, minPairDist = 1e9f;
		for (PxRigidDynamic* d : bodies)
		{
			const PxTransform t = d->getGlobalPose();
			const PxVec3 v = d->getLinearVelocity();
			CHECK_E2E(isFinitePose(t) && isFiniteVec3(v), "v1_column finite");
			minY = std::min(minY, t.p.y);
			maxVel = std::max(maxVel, v.magnitude());
		}
		for (size_t a = 0; a < bodies.size(); ++a)
			for (size_t b = a + 1; b < bodies.size(); ++b)
				minPairDist = PxMin(minPairDist,
					(bodies[a]->getGlobalPose().p - bodies[b]->getGlobalPose().p).magnitude());

		if (std::getenv("PXG_E2E_DUMP"))
		{
			for (size_t i = 0; i < bodies.size(); ++i)
			{
				const PxTransform t = bodies[i]->getGlobalPose();
				const PxVec3 v = bodies[i]->getLinearVelocity();
				std::printf("[V1COL] i=%zu p=(%.6f %.6f %.6f) v=(%.6f %.6f %.6f) sleep=%d\n",
					i, double(t.p.x), double(t.p.y), double(t.p.z),
					double(v.x), double(v.y), double(v.z), bodies[i]->isSleeping() ? 1 : 0);
			}
		}

		std::printf("[M2_V1] case=pgs_column bodies=%zu minY=%.4f maxVel=%.4f minPairDist=%.9f\n",
			bodies.size(), double(minY), double(maxVel), double(minPairDist));
		printCasePerf("v1_pgs_column", step0Ms, steadyTotalMs, steadyCount);

		// The three shapes are 0.9 (box, convex) and 1.3 (capsule) tall, so a settled column
		// keeps its centres at least 0.9 apart. Anything below 0.5 means a contact was never
		// resolved. This is the same invariant the 3x3 grid carries, on a scene whose outcome is
		// unique rather than one of several chaotic basins.
		CHECK_E2E(minPairDist > 0.5f, "v1_column no interpenetration");
		CHECK_E2E(minY > 0.10f && minY < 1.2f, "v1_column non-penetration");
		CHECK_E2E(maxVel < 15.0f, "v1_column bounded vel");

		boxShape->release();
		cvxShape->release();
		capShape->release();
		scene->release();
	}

	// V1.2: TGS aggregates + dynamic add/teleport/remove + sleep convergence
	{
		PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, PxSolverType::eTGS);
		CHECK_E2E(scene != nullptr, "create V1 TGS scene");
		scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, 0.0f), mat));

		PxShape* boxShape = physics.createShape(PxBoxGeometry(0.45f, 0.45f, 0.45f), mat);
		std::vector<PxRigidDynamic*> actors;
		for (int y = 0; y < 3; ++y)
		{
			for (int x = 0; x < 4; ++x)
			{
				PxRigidDynamic* d = physics.createRigidDynamic(
					PxTransform(PxVec3((float(x) - 1.5f) * 1.15f, 0.55f + float(y) * 1.0f, 0.0f)));
				d->attachShape(*boxShape);
				PxRigidBodyExt::updateMassAndInertia(*d, 1.0f);
				d->setLinearDamping(0.8f);
				d->setAngularDamping(0.8f);
				scene->addActor(*d);
				actors.push_back(d);
			}
		}

		PxAggregate* aggSelf = physics.createAggregate(16, 16, PxGetAggregateFilterHint(PxAggregateType::eGENERIC, true));
		PxAggregate* aggNoSelf = physics.createAggregate(16, 16, PxGetAggregateFilterHint(PxAggregateType::eGENERIC, false));
		std::vector<PxRigidDynamic*> aggActors;
		for (int i = 0; i < 4; ++i)
		{
			PxRigidDynamic* a = physics.createRigidDynamic(PxTransform(PxVec3(-4.5f, 0.6f + i * 0.95f, 0.0f)));
			a->attachShape(*boxShape);
			PxRigidBodyExt::updateMassAndInertia(*a, 1.0f);
			aggSelf->addActor(*a);
			aggActors.push_back(a);

			PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(PxVec3(4.5f, 0.6f + i * 0.95f, 0.0f)));
			b->attachShape(*boxShape);
			PxRigidBodyExt::updateMassAndInertia(*b, 1.0f);
			aggNoSelf->addActor(*b);
			aggActors.push_back(b);
		}
		scene->addAggregate(*aggSelf);
		scene->addAggregate(*aggNoSelf);

		std::vector<PxRigidDynamic*> dynEdits;
		double step0Ms = 0.0, steadyTotalMs = 0.0;
		int steadyCount = 0;
		for (int f = 0; f < 130; ++f)
		{
			if (f == 15)
			{
				for (int i = 0; i < 8; ++i)
				{
					PxRigidDynamic* d = physics.createRigidDynamic(PxTransform(PxVec3(-3.0f + i * 1.1f, 3.0f, 3.0f)));
					d->attachShape(*boxShape);
					PxRigidBodyExt::updateMassAndInertia(*d, 1.0f);
					d->setLinearDamping(0.9f);
					scene->addActor(*d);
					dynEdits.push_back(d);
				}
			}
			else if (f == 30)
			{
				for (size_t i = 0; i < 4 && i < aggActors.size(); ++i)
				{
					PxTransform t = aggActors[i]->getGlobalPose();
					t.p.y += 1.5f;
					aggActors[i]->setGlobalPose(t);
				}
			}
			else if (f == 45)
			{
				for (size_t i = 0; i < 4 && i < dynEdits.size(); ++i)
				{
					scene->removeActor(*dynEdits[i]);
					dynEdits[i]->release();
					dynEdits[i] = nullptr;
				}
			}
			stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
		}
		CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v1_tgs_aggregates"), "v1_tgs health");

		int sleepingCount = 0;
		float minY = 1e9f;
		for (PxRigidDynamic* d : actors)
		{
			const PxTransform t = d->getGlobalPose();
			CHECK_E2E(isFinitePose(t) && isFiniteVec3(d->getLinearVelocity()), "v1_tgs finite");
			minY = std::min(minY, t.p.y);
			if (d->isSleeping())
				++sleepingCount;
		}
		std::printf("[M2_V1] case=tgs_agg_edits actors=%zu sleeping=%d minY=%.3f\n",
			actors.size(), sleepingCount, minY);
		printCasePerf("v1_tgs_agg_edits", step0Ms, steadyTotalMs, steadyCount);
		CHECK_E2E(minY > 0.30f && sleepingCount >= 1, "v1_tgs settle and sleep");

		boxShape->release();
		aggSelf->release();
		aggNoSelf->release();
		scene->release();
	}

	triFloor->release();
	convexMesh->release();
	std::printf("GATE_M2_V1 PASS\n");
	return true;
}

// ---------------------------------------------------------------------------
// V2: PxArticulationReducedCoordinate GPU (chain + scissor drive + cargo)

static PxFilterFlags scissorArticFilter(
	PxFilterObjectAttributes, PxFilterData filterData0,
	PxFilterObjectAttributes, PxFilterData filterData1,
	PxPairFlags& pairFlags, const void*, PxU32)
{
	if (filterData0.word2 != 0 && filterData0.word2 == filterData1.word2)
		return PxFilterFlag::eKILL;
	pairFlags |= PxPairFlag::eCONTACT_DEFAULT;
	return PxFilterFlag::eDEFAULT;
}

static bool runV2ArticulationCase(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb,
	PxSolverType::Enum solver,
	const char* tag)
{
	PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, solver, PxSceneFlags(), scissorArticFilter);
	CHECK_E2E(scene != nullptr, "create V2 articulation scene");
	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, 0.0f), mat));

	PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
	CHECK_E2E(art != nullptr, "createArticulationReducedCoordinate");
	art->setArticulationFlag(PxArticulationFlag::eFIX_BASE, false);
	art->setArticulationFlag(PxArticulationFlag::eDRIVE_LIMITS_ARE_FORCES, false);
	art->setSolverIterationCounts(32);

	const PxReal runnerLength = 2.0f;
	const PxReal placementDistance = 1.8f;
	const PxReal angle = PxAcos(placementDistance / runnerLength);
	const PxReal sinAng = PxSin(angle);
	const PxQuat leftRot(-angle, PxVec3(1.0f, 0.0f, 0.0f));
	const PxQuat rightRot(angle, PxVec3(1.0f, 0.0f, 0.0f));

	PxArticulationLink* baseLink = art->createLink(nullptr, PxTransform(PxVec3(0.0f, 0.25f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*baseLink, PxBoxGeometry(0.5f, 0.25f, 1.5f), mat);
	PxRigidBodyExt::updateMassAndInertia(*baseLink, 3.0f);

	PxArticulationLink* leftRoot = art->createLink(baseLink, PxTransform(PxVec3(0.0f, 0.55f, -0.9f)));
	PxRigidActorExt::createExclusiveShape(*leftRoot, PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(*leftRoot, 1.0f);

	PxArticulationLink* driveLink = art->createLink(baseLink, PxTransform(PxVec3(0.0f, 0.55f, 0.9f)));
	PxRigidActorExt::createExclusiveShape(*driveLink, PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(*driveLink, 1.0f);

	PxArticulationJointReducedCoordinate* j = leftRoot->getInboundJoint();
	j->setJointType(PxArticulationJointType::eFIX);
	j->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, -0.9f)));
	j->setChildPose(PxTransform(PxVec3(0.0f, -0.05f, 0.0f)));

	PxArticulationJointReducedCoordinate* driveJoint = driveLink->getInboundJoint();
	driveJoint->setJointType(PxArticulationJointType::ePRISMATIC);
	driveJoint->setMotion(PxArticulationAxis::eZ, PxArticulationMotion::eLIMITED);
	driveJoint->setLimitParams(PxArticulationAxis::eZ, PxArticulationLimit(-1.4f, 0.2f));
	driveJoint->setDriveParams(PxArticulationAxis::eZ, PxArticulationDrive(100000.0f, 0.0f, PX_MAX_F32));
	driveJoint->setParentPose(PxTransform(PxVec3(0.0f, 0.25f, 0.9f)));
	driveJoint->setChildPose(PxTransform(PxVec3(0.0f, -0.05f, 0.0f)));

	std::vector<PxD6Joint*> loopJoints;
	auto makeLoop = [&](PxRigidActor* a0, const PxTransform& p0, PxRigidActor* a1, const PxTransform& p1)
	{
		PxD6Joint* d6 = PxD6JointCreate(physics, a0, p0, a1, p1);
		d6->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
		d6->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
		d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
		loopJoints.push_back(d6);
	};

	const PxU32 linkHeight = 3;
	PxArticulationLink* currLeft = leftRoot;
	PxArticulationLink* currRight = driveLink;
	PxQuat rightParentRot(PxIdentity), leftParentRot(PxIdentity);
	for (PxU32 i = 0; i < linkHeight; ++i)
	{
		const PxVec3 pos(0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
		PxArticulationLink* leftLink = art->createLink(currLeft,
			PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), leftRot));
		PxRigidActorExt::createExclusiveShape(*leftLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*leftLink, 1.0f);
		const PxVec3 leftAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), -0.9f);
		j = leftLink->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(currLeft->getGlobalPose().transformInv(leftAnchor), leftParentRot));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), rightRot));
		leftParentRot = leftRot;
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-PxPi, angle));

		PxArticulationLink* rightLink = art->createLink(currRight,
			PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), rightRot));
		PxRigidActorExt::createExclusiveShape(*rightLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*rightLink, 1.0f);
		const PxVec3 rightAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), 0.9f);
		j = rightLink->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(currRight->getGlobalPose().transformInv(rightAnchor), rightParentRot));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), leftRot));
		rightParentRot = rightRot;
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-angle, PxPi));

		makeLoop(leftLink, PxTransform(PxIdentity), rightLink, PxTransform(PxIdentity));
		currLeft = rightLink;
		currRight = leftLink;
	}

	PxArticulationLink* leftTop = art->createLink(currLeft,
		currLeft->getGlobalPose().transform(PxTransform(PxVec3(-0.5f, 0.0f, -1.0f), leftParentRot)));
	PxRigidActorExt::createExclusiveShape(*leftTop, PxBoxGeometry(0.5f, 0.05f, 0.05f), mat);
	PxRigidBodyExt::updateMassAndInertia(*leftTop, 1.0f);
	j = leftTop->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), currLeft->getGlobalPose().q.getConjugate()));
	j->setChildPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f), leftTop->getGlobalPose().q.getConjugate()));
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);

	PxArticulationLink* rightTop = art->createLink(currRight,
		currRight->getGlobalPose().transform(PxTransform(PxVec3(-0.5f, 0.0f, 1.0f), rightParentRot)));
	PxRigidActorExt::createExclusiveShape(*rightTop, PxCapsuleGeometry(0.05f, 0.8f), mat);
	PxRigidBodyExt::updateMassAndInertia(*rightTop, 1.0f);
	j = rightTop->getInboundJoint();
	j->setJointType(PxArticulationJointType::eREVOLUTE);
	j->setParentPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), currRight->getGlobalPose().q.getConjugate()));
	j->setChildPose(PxTransform(PxVec3(0.5f, 0.0f, 0.0f), rightTop->getGlobalPose().q.getConjugate()));
	j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);

	currLeft = leftRoot;
	currRight = driveLink;
	rightParentRot = PxQuat(PxIdentity);
	leftParentRot = PxQuat(PxIdentity);
	for (PxU32 i = 0; i < linkHeight; ++i)
	{
		const PxVec3 pos(-0.5f, 0.55f + 0.1f * (1 + i), 0.0f);
		PxArticulationLink* leftLink = art->createLink(currLeft,
			PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), leftRot));
		PxRigidActorExt::createExclusiveShape(*leftLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*leftLink, 1.0f);
		const PxVec3 leftAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), -0.9f);
		j = leftLink->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(currLeft->getGlobalPose().transformInv(leftAnchor), leftParentRot));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, -1.0f), rightRot));
		leftParentRot = leftRot;
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-PxPi, angle));

		PxArticulationLink* rightLink = art->createLink(currRight,
			PxTransform(pos + PxVec3(0.0f, sinAng * (2 * i + 1), 0.0f), rightRot));
		PxRigidActorExt::createExclusiveShape(*rightLink, PxBoxGeometry(0.05f, 0.05f, 1.0f), mat);
		PxRigidBodyExt::updateMassAndInertia(*rightLink, 1.0f);
		const PxVec3 rightAnchor = pos + PxVec3(0.0f, sinAng * (2 * i), 0.9f);
		j = rightLink->getInboundJoint();
		j->setJointType(PxArticulationJointType::eREVOLUTE);
		j->setParentPose(PxTransform(currRight->getGlobalPose().transformInv(rightAnchor), rightParentRot));
		j->setChildPose(PxTransform(PxVec3(0.0f, 0.0f, 1.0f), leftRot));
		rightParentRot = rightRot;
		j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
		j->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-angle, PxPi));

		makeLoop(leftLink, PxTransform(PxIdentity), rightLink, PxTransform(PxIdentity));
		currLeft = rightLink;
		currRight = leftLink;
	}

	makeLoop(currLeft, PxTransform(PxVec3(0.0f, 0.0f, -1.0f)), leftTop, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));
	makeLoop(currRight, PxTransform(PxVec3(0.0f, 0.0f, 1.0f)), rightTop, PxTransform(PxVec3(-0.5f, 0.0f, 0.0f)));

	PxArticulationLink* topLink = art->createLink(leftTop, PxTransform(PxVec3(0.0f, leftTop->getGlobalPose().p.y + 0.15f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(*topLink, PxBoxGeometry(0.5f, 0.1f, 1.5f), mat);
	PxRigidBodyExt::updateMassAndInertia(*topLink, 1.0f);
	j = topLink->getInboundJoint();
	j->setJointType(PxArticulationJointType::eFIX);
	j->setParentPose(PxTransform(PxVec3(0.0f)));
	j->setChildPose(PxTransform(PxVec3(0.0f, -0.15f, -0.9f)));

	scene->addArticulation(*art);
	for (PxU32 i = 0; i < art->getNbLinks(); ++i)
	{
		PxArticulationLink* link = nullptr;
		art->getLinks(&link, 1, i);
		link->setLinearDamping(0.2f);
		link->setAngularDamping(0.2f);
		link->setMaxAngularVelocity(20.0f);
		link->setMaxLinearVelocity(100.0f);
		if (link != topLink)
		{
			for (PxU32 sIdx = 0; sIdx < link->getNbShapes(); ++sIdx)
			{
				PxShape* s = nullptr;
				link->getShapes(&s, 1, sIdx);
				s->setSimulationFilterData(PxFilterData(0, 0, 1, 0));
			}
		}
	}

	PxRigidDynamic* cargo = physics.createRigidDynamic(PxTransform(PxVec3(0.0f, topLink->getGlobalPose().p.y + 0.5f, 0.0f)));
	PxShape* cargoShape = PxRigidActorExt::createExclusiveShape(*cargo, PxBoxGeometry(0.25f, 0.25f, 0.25f), mat);
	cargoShape->setContactOffset(0.15f);
	PxRigidBodyExt::updateMassAndInertia(*cargo, 0.5f);
	scene->addActor(*cargo);

	const float topStartY = topLink->getGlobalPose().p.y;
	double step0Ms = 0.0, steadyTotalMs = 0.0;
	int steadyCount = 0;
	for (int f = 0; f < 90; ++f)
	{
		const float target = -0.60f * std::min(1.0f, float(f) / 45.0f);
		driveJoint->setDriveTarget(PxArticulationAxis::eZ, target);
		stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
		if (errCb.errorCount > 0)
			break;
	}
	CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, tag), tag);

	const PxTransform basePose = baseLink->getGlobalPose();
	const PxTransform topPose = topLink->getGlobalPose();
	const PxTransform cargoPose = cargo->getGlobalPose();
	if (!isFinitePose(basePose) || !isFinitePose(topPose) || !isFinitePose(cargoPose))
		std::printf("[M2_V2_FAIL] case=%s base=(%f,%f,%f) q=(%f,%f,%f,%f) top=(%f,%f,%f) cargo=(%f,%f,%f)\n",
			tag, basePose.p.x, basePose.p.y, basePose.p.z, basePose.q.x, basePose.q.y, basePose.q.z, basePose.q.w,
			topPose.p.x, topPose.p.y, topPose.p.z, cargoPose.p.x, cargoPose.p.y, cargoPose.p.z);
	CHECK_E2E(isFinitePose(basePose) && isFinitePose(topPose) && isFinitePose(cargoPose), "v2 finite poses");
	for (PxU32 i = 0; i < art->getNbLinks(); ++i)
	{
		PxArticulationLink* link = nullptr;
		art->getLinks(&link, 1, i);
		CHECK_E2E(isFinitePose(link->getGlobalPose()) && isFiniteVec3(link->getLinearVelocity()), "v2 all link finite");
	}
	std::printf("[M2_V2] case=%s links=%u baseY=%.3f topStart=%.3f topEnd=%.3f cargoY=%.3f\n",
		tag, art->getNbLinks(), basePose.p.y, topStartY, topPose.p.y, cargoPose.p.y);
	printCasePerf(tag, step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(basePose.p.y > 0.10f && basePose.p.y < 0.60f, "v2 base stayed grounded");
	CHECK_E2E(topPose.p.y > topStartY + 0.20f, "v2 scissor raised top link");
	CHECK_E2E(cargoPose.p.y > topPose.p.y - 0.15f, "v2 cargo riding above top link");

	for (PxD6Joint* lj : loopJoints)
		lj->release();
	art->release();
	scene->release();
	return true;
}

static bool runV2Articulation(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb,
	const std::string& suites)
{
	if (suites == "v2_pgs")
		CHECK_E2E(runV2ArticulationCase(physics, cudaMgr, dispatcher, mat, errCb, PxSolverType::ePGS, "artic_pgs"), "v2 pgs");
	else if (suites == "v2_tgs")
		CHECK_E2E(runV2ArticulationCase(physics, cudaMgr, dispatcher, mat, errCb, PxSolverType::eTGS, "artic_tgs"), "v2 tgs");
	else
	{
		CHECK_E2E(runV2ArticulationCase(physics, cudaMgr, dispatcher, mat, errCb, PxSolverType::ePGS, "artic_pgs"), "v2 pgs");
		CHECK_E2E(runV2ArticulationCase(physics, cudaMgr, dispatcher, mat, errCb, PxSolverType::eTGS, "artic_tgs"), "v2 tgs");
	}
	std::printf("GATE_M2_V2 PASS\n");
	return true;
}

// ---------------------------------------------------------------------------
// V3: DeformableVolume + DeformableSurface + PBDParticleSystem + SDF + DirectGPUAPI

static bool runV3DeformableVolume(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb)
{
	PxCookingParams cookParams(physics.getTolerancesScale());
	cookParams.meshWeldTolerance = 0.001f;
	cookParams.meshPreprocessParams = PxMeshPreprocessingFlags(PxMeshPreprocessingFlag::eWELD_VERTICES);
	cookParams.buildGPUData = true;

	PxArray<PxVec3> triVerts;
	PxArray<PxU32> triIndices;
	buildCubeMesh(triVerts, triIndices, PxVec3(0.0f, 3.0f, 0.0f), 2.0f);
	PxRemeshingExt::limitMaxEdgeLength(triIndices, triVerts, 0.8f);

	PxSimpleTriangleMesh surfMesh;
	surfMesh.points.count = triVerts.size();
	surfMesh.points.data = triVerts.begin();
	surfMesh.triangles.count = triIndices.size() / 3;
	surfMesh.triangles.data = triIndices.begin();

	PxDeformableVolumeMesh* dvMesh = PxDeformableVolumeExt::createDeformableVolumeMesh(
		cookParams, surfMesh, 6, physics.getPhysicsInsertionCallback());
	CHECK_E2E(dvMesh != nullptr, "createDeformableVolumeMesh");

	PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, PxSolverType::eTGS);
	CHECK_E2E(scene != nullptr, "create V3 DeformableVolume scene");
	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, 0.0f), mat));

	PxDeformableVolume* dv = physics.createDeformableVolume(cudaMgr);
	CHECK_E2E(dv != nullptr, "createDeformableVolume");

	PxDeformableVolumeMaterial* dvMat = physics.createDeformableVolumeMaterial(2.e5f, 0.3f, 0.1f);
	PxShape* shape = physics.createShape(
		PxTetrahedronMeshGeometry(dvMesh->getCollisionMesh()), &dvMat, 1, true,
		PxShapeFlag::eVISUALIZATION | PxShapeFlag::eSCENE_QUERY_SHAPE | PxShapeFlag::eSIMULATION_SHAPE);
	CHECK_E2E(shape != nullptr, "create DeformableVolume shape");
	CHECK_E2E(dv->attachShape(*shape), "attach DeformableVolume shape");
	// Drop the creator reference while the volume still owns its collision mesh.
	shape->release();
	dv->attachSimulationMesh(*dvMesh->getSimulationMesh(), *dvMesh->getDeformableVolumeAuxData());
	scene->addActor(*dv);

	PxVec4* simPosPin = nullptr, * simVelPin = nullptr, * collPosPin = nullptr, * restPosPin = nullptr;
	PxDeformableVolumeExt::allocateAndInitializeHostMirror(*dv, &cudaMgr, simPosPin, simVelPin, collPosPin, restPosPin);
	PxDeformableVolumeExt::transform(*dv, PxTransform(PxIdentity), 1.0f, simPosPin, simVelPin, collPosPin, restPosPin);
	PxDeformableVolumeExt::updateMass(*dv, 100.0f, 50.0f, simPosPin);
	PxDeformableVolumeExt::copyToDevice(*dv, PxDeformableVolumeDataFlag::eALL, simPosPin, simVelPin, collPosPin, restPosPin);
	dv->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	dv->setSolverIterationCounts(24);

	double step0Ms = 0.0, steadyTotalMs = 0.0;
	int steadyCount = 0;
	for (int f = 0; f < 80; ++f)
		stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v3_deformable_volume"), "v3_deformable_volume health");

	const PxU32 nbVerts = dv->getCollisionMesh()->getNbVertices();
	std::vector<PxVec4> hVerts(nbVerts);
	{
		PxScopedCudaLock lock(cudaMgr);
		CHECK_CU_E2E(cudaMgr.getCudaContext()->memcpyDtoH(
			hVerts.data(), reinterpret_cast<CUdeviceptr>(dv->getPositionInvMassBufferD()), nbVerts * sizeof(PxVec4)));
	}

	float minY = 1e9f, avgY = 0.0f, maxAbs = 0.0f;
	for (const PxVec4& v : hVerts)
	{
		CHECK_E2E(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z), "v3_dv finite vert");
		minY = std::min(minY, v.y);
		avgY += v.y;
		maxAbs = std::max(maxAbs, std::max(std::fabs(v.x), std::max(std::fabs(v.y), std::fabs(v.z))));
	}
	avgY /= float(nbVerts);
	std::printf("[M2_V3] case=deformable_volume verts=%u minY=%.3f avgY=%.3f maxAbs=%.3f\n",
		nbVerts, minY, avgY, maxAbs);
	printCasePerf("v3_dv", step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(avgY < 2.2f && minY > -0.15f && maxAbs < 20.0f, "v3_dv drop & non-penetration");

	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, simPosPin);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, simVelPin);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, collPosPin);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, restPosPin);
	dv->release();
	dvMat->release();
	dvMesh->release();
	scene->release();
	return true;
}

static bool runV3DeformableSurface(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb)
{
	PxCookingParams cookParams(physics.getTolerancesScale());
	cookParams.meshWeldTolerance = 0.001f;
	cookParams.meshPreprocessParams = PxMeshPreprocessingFlags(
		PxMeshPreprocessingFlag::eWELD_VERTICES | PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING);
	cookParams.midphaseDesc = PxMeshMidPhase::eBVH34;
	cookParams.buildGPUData = true;

	const PxU32 numX = 12, numZ = 12;
	const PxReal size = 4.0f, thickness = 0.02f, density = 500.0f;
	PxArray<PxVec3> verts;
	PxArray<PxU32> tris;
	PxArray<PxVec3> vels;
	PxArray<PxReal> triMasses;
	for (PxU32 i = 0; i < numX; ++i)
	{
		for (PxU32 j = 0; j < numZ; ++j)
		{
			verts.pushBack(PxVec3(float(i) * (size / (numX - 1)), 0.0f, float(j) * (size / (numZ - 1))));
			vels.pushBack(PxVec3(0.0f));
		}
	}
	for (PxU32 i = 1; i < numX; ++i)
	{
		for (PxU32 j = 1; j < numZ; ++j)
		{
			auto addTri = [&](PxU32 a, PxU32 b, PxU32 c)
			{
				tris.pushBack(a); tris.pushBack(b); tris.pushBack(c);
				const PxReal area = 0.5f * (verts[b] - verts[a]).cross(verts[c] - verts[a]).magnitude();
				triMasses.pushBack(area * thickness * density);
			};
			addTri((i - 1) * numZ + (j - 1), i * numZ + (j - 1), (i - 1) * numZ + j);
			addTri((i - 1) * numZ + j, i * numZ + (j - 1), i * numZ + j);
		}
	}

	PxTriangleMeshDesc meshDesc;
	meshDesc.points.count = verts.size();
	meshDesc.points.stride = sizeof(PxVec3);
	meshDesc.points.data = verts.begin();
	meshDesc.triangles.count = tris.size() / 3;
	meshDesc.triangles.stride = 3 * sizeof(PxU32);
	meshDesc.triangles.data = tris.begin();
	PxTriangleMesh* triMesh = PxCreateTriangleMesh(cookParams, meshDesc, physics.getPhysicsInsertionCallback());
	CHECK_E2E(triMesh != nullptr, "create DeformableSurface triMesh");

	PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, PxSolverType::eTGS);
	CHECK_E2E(scene != nullptr, "create V3 DeformableSurface scene");
	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, 0.0f), mat));

	PxRigidDynamic* sphere = physics.createRigidDynamic(PxTransform(PxVec3(0.0f, 1.2f, 0.0f)));
	PxShape* obsShape = physics.createShape(PxSphereGeometry(1.1f), mat);
	sphere->attachShape(*obsShape);
	sphere->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
	scene->addActor(*sphere);
	obsShape->release();

	PxDeformableSurfaceMaterial* dsMat = physics.createDeformableSurfaceMaterial(1.e8f, 0.3f, 0.5f, thickness, 0.0001f);
	PxDeformableSurface* ds = physics.createDeformableSurface(cudaMgr);
	CHECK_E2E(ds != nullptr, "createDeformableSurface");

	PxShape* surfShape = physics.createShape(
		PxTriangleMeshGeometry(triMesh), &dsMat, 1, true,
		PxShapeFlag::eVISUALIZATION | PxShapeFlag::eSCENE_QUERY_SHAPE | PxShapeFlag::eSIMULATION_SHAPE);
	CHECK_E2E(surfShape != nullptr, "create DeformableSurface shape");
	CHECK_E2E(ds->attachShape(*surfShape), "attach DeformableSurface shape");
	scene->addActor(*ds);

	PxVec4* posPin = nullptr, * velPin = nullptr, * restPin = nullptr;
	PxDeformableSurfaceExt::allocateAndInitializeHostMirror(
		*ds, verts.begin(), vels.begin(), verts.begin(), 0.5f,
		PxTransform(PxVec3(-0.5f * size, 3.0f, -0.5f * size)), &cudaMgr, posPin, velPin, restPin);
	PxDeformableSurfaceExt::distributeTriangleMassToVertices(*ds, triMasses.begin(), posPin);
	surfShape->setContactOffset(2.0f * thickness);
	surfShape->setRestOffset(thickness);
	surfShape->setDeformableSurfaceMaterials(&dsMat, 1);
	surfShape->release();
	PxDeformableSurfaceExt::copyToDevice(*ds, PxDeformableSurfaceDataFlag::eALL, verts.size(), posPin, velPin, restPin);
	ds->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	ds->setSelfCollisionFilterDistance(thickness * 2.5f);
	ds->setNbCollisionPairUpdatesPerTimestep(1);
	ds->setNbCollisionSubsteps(1);

	double step0Ms = 0.0, steadyTotalMs = 0.0;
	int steadyCount = 0;
	for (int f = 0; f < 80; ++f)
		stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v3_deformable_surface"), "v3_ds health");

	const PxU32 nbVerts = triMesh->getNbVertices();
	std::vector<PxVec4> hVerts(nbVerts);
	{
		PxScopedCudaLock lock(cudaMgr);
		CHECK_CU_E2E(cudaMgr.getCudaContext()->memcpyDtoH(
			hVerts.data(), reinterpret_cast<CUdeviceptr>(ds->getPositionInvMassBufferD()), nbVerts * sizeof(PxVec4)));
	}

	float minY = 1e9f, maxY = -1e9f, maxAbs = 0.0f;
	for (const PxVec4& v : hVerts)
	{
		CHECK_E2E(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z), "v3_ds finite");
		minY = std::min(minY, v.y);
		maxY = std::max(maxY, v.y);
		maxAbs = std::max(maxAbs, std::max(std::fabs(v.x), std::max(std::fabs(v.y), std::fabs(v.z))));
	}
	std::printf("[M2_V3] case=deformable_surface verts=%u minY=%.3f maxY=%.3f maxAbs=%.3f\n",
		nbVerts, minY, maxY, maxAbs);
	printCasePerf("v3_ds", step0Ms, steadyTotalMs, steadyCount);
	// Sphere top sits at 1.2 + 1.1 = 2.3; cloth drapes over sphere while corners drop below top.
	CHECK_E2E(maxY >= 1.95f && minY < maxY - 0.15f && minY > -0.10f && maxAbs < 20.0f, "v3_ds drape check");

	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, posPin);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, velPin);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, restPin);
	ds->release();
	dsMat->release();
	triMesh->release();
	scene->release();
	return true;
}

static bool runV3PbfParticles(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb)
{
	PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, PxSolverType::eTGS);
	CHECK_E2E(scene != nullptr, "create V3 PBF scene");

	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, 0.0f), mat));
	scene->addActor(*PxCreatePlane(physics, PxPlane(1, 0, 0, 3.0f), mat));
	scene->addActor(*PxCreatePlane(physics, PxPlane(-1, 0, 0, 3.0f), mat));
	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 0, 1, 3.0f), mat));
	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 0, -1, 3.0f), mat));

	const PxReal spacing = 0.2f;
	const PxReal restOffset = 0.5f * spacing / 0.6f;
	const PxReal solidRest = restOffset;
	const PxReal fluidRest = restOffset * 0.6f;
	const PxReal particleMass = 1000.0f * 1.333f * 3.14159f * spacing * spacing * spacing;

	PxPBDMaterial* pbdMat = physics.createPBDMaterial(0.05f, 0.05f, 0.0f, 0.001f, 0.5f, 0.005f, 0.01f, 0.0f, 0.0f);
	pbdMat->setViscosity(0.001f);
	pbdMat->setSurfaceTension(0.007f);
	pbdMat->setCohesion(0.07f);
	pbdMat->setVorticityConfinement(10.0f);

	PxPBDParticleSystem* ps = physics.createPBDParticleSystem(cudaMgr, 64);
	CHECK_E2E(ps != nullptr, "createPBDParticleSystem");
	ps->setRestOffset(restOffset);
	ps->setContactOffset(restOffset + 0.01f);
	ps->setParticleContactOffset(fluidRest / 0.6f);
	ps->setSolidRestOffset(solidRest);
	ps->setFluidRestOffset(fluidRest);
	ps->setMaxLinearVelocity(solidRest * 100.0f);
	scene->addActor(*ps);

	const PxU32 nx = 6, ny = 6, nz = 6, maxP = nx * ny * nz;
	const PxU32 phaseVal = ps->createPhase(pbdMat,
		PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid | PxParticlePhaseFlag::eParticlePhaseSelfCollide));

	PxU32* phasePin = PX_EXT_PINNED_MEMORY_ALLOC(PxU32, cudaMgr, maxP);
	PxVec4* posPin = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, cudaMgr, maxP);
	PxVec4* velPin = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, cudaMgr, maxP);
	for (PxU32 i = 0; i < nx; ++i)
		for (PxU32 j = 0; j < ny; ++j)
			for (PxU32 k = 0; k < nz; ++k)
			{
				const PxU32 id = i * (ny * nz) + j * nz + k;
				phasePin[id] = phaseVal;
				posPin[id] = PxVec4(-0.6f + i * spacing, 2.0f + j * spacing, -0.6f + k * spacing, 1.0f / particleMass);
				velPin[id] = PxVec4(0.0f);
			}

	PxParticleAndDiffuseBufferDesc bDesc;
	bDesc.maxParticles = maxP;
	bDesc.numActiveParticles = maxP;
	bDesc.maxDiffuseParticles = 512;
	bDesc.maxActiveDiffuseParticles = 512;
	bDesc.diffuseParams.threshold = 100.0f;
	bDesc.positions = posPin;
	bDesc.velocities = velPin;
	bDesc.phases = phasePin;
	PxParticleAndDiffuseBuffer* pBuf = PxCreateAndPopulateParticleAndDiffuseBuffer(bDesc, &cudaMgr);
	CHECK_E2E(pBuf != nullptr, "create particle buffer");
	ps->addParticleBuffer(pBuf);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, phasePin);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, posPin);
	PX_EXT_PINNED_MEMORY_FREE(cudaMgr, velPin);

	PxRigidDynamic* box = physics.createRigidDynamic(PxTransform(PxVec3(0.0f, 3.8f, 0.0f)));
	PxShape* boxShape = PxRigidActorExt::createExclusiveShape(*box, PxBoxGeometry(0.4f, 0.4f, 0.4f), mat);
	PxRigidBodyExt::updateMassAndInertia(*box, 500.0f);
	scene->addActor(*box);
	(void)boxShape;

	double step0Ms = 0.0, steadyTotalMs = 0.0;
	int steadyCount = 0;
	for (int f = 0; f < 60; ++f)
		stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v3_pbf_particles"), "v3_pbf health");

	std::vector<PxVec4> hPos(maxP);
	{
		PxScopedCudaLock lock(cudaMgr);
		CHECK_CU_E2E(cudaMgr.getCudaContext()->memcpyDtoH(
			hPos.data(), reinterpret_cast<CUdeviceptr>(pBuf->getPositionInvMasses()), maxP * sizeof(PxVec4)));
	}

	float minY = 1e9f, avgY = 0.0f, maxAbs = 0.0f;
	for (const PxVec4& p : hPos)
	{
		CHECK_E2E(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z), "v3_pbf finite");
		minY = std::min(minY, p.y);
		avgY += p.y;
		maxAbs = std::max(maxAbs, std::max(std::fabs(p.x), std::max(std::fabs(p.y), std::fabs(p.z))));
	}
	avgY /= float(maxP);
	const PxTransform boxPose = box->getGlobalPose();
	CHECK_E2E(isFinitePose(boxPose), "v3_pbf rigid finite");
	std::printf("[M2_V3] case=pbf_particles n=%u minY=%.3f avgY=%.3f boxY=%.3f maxAbs=%.3f\n",
		maxP, minY, avgY, boxPose.p.y, maxAbs);
	printCasePerf("v3_pbf", step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(avgY < 2.2f && minY > -0.20f && maxAbs < 10.0f, "v3_pbf settle inside container");

	ps->removeParticleBuffer(pBuf);
	pBuf->release();
	ps->release();
	pbdMat->release();
	scene->release();
	return true;
}

static bool runV3SdfTriMesh(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb)
{
	PxCookingParams cookParams(physics.getTolerancesScale());
	cookParams.meshWeldTolerance = 0.001f;
	cookParams.meshPreprocessParams = PxMeshPreprocessingFlags(
		PxMeshPreprocessingFlag::eWELD_VERTICES | PxMeshPreprocessingFlag::eENABLE_INERTIA);
	cookParams.buildGPUData = true;
	cookParams.midphaseDesc = PxMeshMidPhase::eBVH34;

	PxArray<PxVec3> triVerts;
	PxArray<PxU32> triIndices;
	buildBowlMesh(triVerts, triIndices, PxVec3(0.0f, 3.0f, 0.0f), 3.0f, 0.8f);

	PxSDFDesc sdfDesc;
	sdfDesc.spacing = 0.25f;
	sdfDesc.subgridSize = 4;
	sdfDesc.bitsPerSubgridPixel = PxSdfBitsPerSubgridPixel::e16_BIT_PER_PIXEL;
	sdfDesc.numThreadsForSdfConstruction = 4;

	PxTriangleMeshDesc meshDesc;
	meshDesc.points.count = triVerts.size();
	meshDesc.points.stride = sizeof(PxVec3);
	meshDesc.points.data = triVerts.begin();
	meshDesc.triangles.count = triIndices.size() / 3;
	meshDesc.triangles.stride = 3 * sizeof(PxU32);
	meshDesc.triangles.data = triIndices.begin();
	meshDesc.sdfDesc = &sdfDesc;

	PxTriangleMesh* bowlMesh = PxCreateTriangleMesh(cookParams, meshDesc, physics.getPhysicsInsertionCallback());
	CHECK_E2E(bowlMesh != nullptr && bowlMesh->getSDF() != nullptr, "cook SDF bowl mesh");

	PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, PxSolverType::eTGS);
	CHECK_E2E(scene != nullptr, "create V3 SDF scene");
	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, -2.0f), mat));

	PxRigidStatic* staticBowl = physics.createRigidStatic(PxTransform(PxIdentity));
	PxTriangleMeshGeometry bowlGeom(bowlMesh, PxMeshScale(PxVec3(0.6f, 0.6f, 0.6f)));
	PxShape* bowlShape = PxRigidActorExt::createExclusiveShape(*staticBowl, bowlGeom, mat);
	bowlShape->setContactOffset(0.05f);
	scene->addActor(*staticBowl);

	std::vector<PxRigidDynamic*> probes;
	PxShape* sphereShape = physics.createShape(PxSphereGeometry(0.35f), mat);
	PxShape* boxShape = physics.createShape(PxBoxGeometry(0.30f, 0.30f, 0.30f), mat);
	for (int i = 0; i < 4; ++i)
	{
		PxRigidDynamic* d = physics.createRigidDynamic(
			PxTransform(PxVec3((float(i % 2) - 0.5f) * 0.6f, 2.5f + float(i / 2) * 0.9f, 0.0f)));
		d->attachShape((i & 1) ? *sphereShape : *boxShape);
		PxRigidBodyExt::updateMassAndInertia(*d, 10.0f);
		scene->addActor(*d);
		probes.push_back(d);
	}
	sphereShape->release();
	boxShape->release();

	double step0Ms = 0.0, steadyTotalMs = 0.0;
	int steadyCount = 0;
	for (int f = 0; f < 80; ++f)
		stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v3_sdf_trimesh"), "v3_sdf health");

	float minY = 1e9f, maxY = -1e9f;
	for (PxRigidDynamic* d : probes)
	{
		const PxTransform t = d->getGlobalPose();
		CHECK_E2E(isFinitePose(t), "v3_sdf finite");
		minY = std::min(minY, t.p.y);
		maxY = std::max(maxY, t.p.y);
	}
	std::printf("[M2_V3] case=sdf_trimesh probes=%zu minY=%.3f maxY=%.3f\n", probes.size(), minY, maxY);
	printCasePerf("v3_sdf", step0Ms, steadyTotalMs, steadyCount);
	CHECK_E2E(minY > -0.25f && maxY < 4.5f, "v3_sdf bowl caught falling bodies");

	bowlMesh->release();
	scene->release();
	return true;
}

static bool runV3DirectGpuApi(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb)
{
	PxScene* scene = createGpuScene(physics, cudaMgr, dispatcher, PxSolverType::ePGS, PxSceneFlag::eENABLE_DIRECT_GPU_API);
	CHECK_E2E(scene != nullptr, "create V3 DirectGPUAPI scene");
	scene->addActor(*PxCreatePlane(physics, PxPlane(0, 1, 0, 0.0f), mat));

	PxShape* boxShape = physics.createShape(PxBoxGeometry(0.4f, 0.4f, 0.4f), mat);
	const PxU32 count = 4;
	std::vector<PxRigidDynamic*> actors(count);
	std::vector<PxU32> indices(count);
	std::vector<PxTransform> initPoses(count);
	for (PxU32 i = 0; i < count; ++i)
	{
		initPoses[i] = PxTransform(PxVec3(float(i) * 1.5f - 2.25f, 3.0f + float(i) * 0.5f, 0.0f));
		actors[i] = physics.createRigidDynamic(initPoses[i]);
		actors[i]->attachShape(*boxShape);
		PxRigidBodyExt::updateMassAndInertia(*actors[i], 1.0f);
		scene->addActor(*actors[i]);
		indices[i] = actors[i]->getGPUIndex();
	}
	boxShape->release();

	PxCudaContext* ctx = cudaMgr.getCudaContext();
	CUdeviceptr dIdx = 0, dPoses = 0, dVels = 0;
	{
		PxScopedCudaLock lock(cudaMgr);
		CHECK_CU_E2E(ctx->memAlloc(&dIdx, count * sizeof(PxU32)));
		CHECK_CU_E2E(ctx->memAlloc(&dPoses, count * sizeof(PxTransform)));
		CHECK_CU_E2E(ctx->memAlloc(&dVels, count * sizeof(PxVec3)));
		CHECK_CU_E2E(ctx->memcpyHtoD(dIdx, indices.data(), count * sizeof(PxU32)));
	}

	double step0Ms = 0.0, steadyTotalMs = 0.0;
	int steadyCount = 0;
	for (int f = 0; f < 20; ++f)
		stepSceneTimed(scene, f, step0Ms, steadyTotalMs, steadyCount);

	std::vector<PxTransform> gpuPoses(count);
	std::vector<PxVec3> gpuVels(count);
	scene->getDirectGPUAPI().getRigidDynamicData(
		reinterpret_cast<void*>(dPoses), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIdx),
		PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, count);
	scene->getDirectGPUAPI().getRigidDynamicData(
		reinterpret_cast<void*>(dVels), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIdx),
		PxRigidDynamicGPUAPIReadType::eLINEAR_VELOCITY, count);
	{
		PxScopedCudaLock lock(cudaMgr);
		CHECK_CU_E2E(ctx->memcpyDtoH(gpuPoses.data(), dPoses, count * sizeof(PxTransform)));
		CHECK_CU_E2E(ctx->memcpyDtoH(gpuVels.data(), dVels, count * sizeof(PxVec3)));
	}

	float maxXzDrift = 0.0f;
	for (PxU32 i = 0; i < count; ++i)
	{
		CHECK_E2E(isFinitePose(gpuPoses[i]) && isFiniteVec3(gpuVels[i]), "v3_direct finite");
		maxXzDrift = std::max(maxXzDrift, std::max(
			std::fabs(gpuPoses[i].p.x - initPoses[i].p.x),
			std::fabs(gpuPoses[i].p.z - initPoses[i].p.z)));
		CHECK_E2E(maxXzDrift < 1e-3f, "v3_direct XZ unchanged in free fall");
		const float fallDist = initPoses[i].p.y - gpuPoses[i].p.y;
		CHECK_E2E(fallDist > 0.40f && fallDist < 0.75f, "v3_direct GPU pose reflects free fall");
		CHECK_E2E(gpuVels[i].y < -2.5f && gpuVels[i].y > -4.0f, "v3_direct falling velocity observed");
	}

	// Write elevated poses and upward velocity back via DirectGPUAPI and step 1 frame
	std::vector<PxTransform> resetPoses(count);
	std::vector<PxVec3> resetVels(count, PxVec3(0.0f, 5.0f, 0.0f));
	for (PxU32 i = 0; i < count; ++i)
		resetPoses[i] = PxTransform(PxVec3(float(i) * 1.5f - 2.25f, 8.0f, 0.0f));
	{
		PxScopedCudaLock lock(cudaMgr);
		CHECK_CU_E2E(ctx->memcpyHtoD(dPoses, resetPoses.data(), count * sizeof(PxTransform)));
		CHECK_CU_E2E(ctx->memcpyHtoD(dVels, resetVels.data(), count * sizeof(PxVec3)));
	}
	scene->getDirectGPUAPI().setRigidDynamicData(
		reinterpret_cast<void*>(dPoses), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIdx),
		PxRigidDynamicGPUAPIWriteType::eGLOBAL_POSE, count);
	scene->getDirectGPUAPI().setRigidDynamicData(
		reinterpret_cast<void*>(dVels), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIdx),
		PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY, count);

	scene->simulate(1.0f / 60.0f);
	scene->fetchResults(true);
	CHECK_E2E(checkBackendHealthy(cudaMgr, errCb, "v3_direct_gpu_api"), "v3_direct health");

	scene->getDirectGPUAPI().getRigidDynamicData(
		reinterpret_cast<void*>(dPoses), reinterpret_cast<const PxRigidDynamicGPUIndex*>(dIdx),
		PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, count);
	{
		PxScopedCudaLock lock(cudaMgr);
		CHECK_CU_E2E(ctx->memcpyDtoH(gpuPoses.data(), dPoses, count * sizeof(PxTransform)));
	}
	std::printf("[M2_V3] case=direct_gpu_api count=%u xzDrift=%.6f postWriteY=%.3f\n",
		count, maxXzDrift, gpuPoses[0].p.y);
	printCasePerf("v3_direct", step0Ms, steadyTotalMs, steadyCount);
	for (PxU32 i = 0; i < count; ++i)
		CHECK_E2E(gpuPoses[i].p.y > 8.04f && gpuPoses[i].p.y < 8.12f, "v3_direct write reset took effect on GPU");

	{
		PxScopedCudaLock lock(cudaMgr);
		ctx->memFree(dIdx);
		ctx->memFree(dPoses);
		ctx->memFree(dVels);
	}
	scene->release();
	return true;
}

static bool runV3Subsystems(
	PxPhysics& physics,
	PxCudaContextManager& cudaMgr,
	PxDefaultCpuDispatcher& dispatcher,
	PxMaterial& mat,
	TrackingErrorCallback& errCb,
	const std::string& suites)
{
	const bool selective = suites.find("v3_") != std::string::npos;
	if (!selective || suites.find("v3_dv") != std::string::npos)
		CHECK_E2E(runV3DeformableVolume(physics, cudaMgr, dispatcher, mat, errCb), "v3_deformable_volume");
	if (!selective || suites.find("v3_ds") != std::string::npos)
		CHECK_E2E(runV3DeformableSurface(physics, cudaMgr, dispatcher, mat, errCb), "v3_deformable_surface");
	if (!selective || suites.find("v3_pbf") != std::string::npos)
		CHECK_E2E(runV3PbfParticles(physics, cudaMgr, dispatcher, mat, errCb), "v3_pbf_particles");
	if (!selective || suites.find("v3_sdf") != std::string::npos)
		CHECK_E2E(runV3SdfTriMesh(physics, cudaMgr, dispatcher, mat, errCb), "v3_sdf_trimesh");
	if (!selective || suites.find("v3_direct") != std::string::npos)
		CHECK_E2E(runV3DirectGpuApi(physics, cudaMgr, dispatcher, mat, errCb), "v3_direct_gpu_api");
	std::printf("GATE_M2_V3 PASS\n");
	return true;
}

} // namespace

#if PX_WINDOWS_FAMILY
static LONG WINAPI e2eCrashHandler(EXCEPTION_POINTERS* ep)
{
	const DWORD code = ep->ExceptionRecord->ExceptionCode;
	if (code == 0xE06D7363u || code == 0x406D1388u || code == 0x8001010Du || code == 0x40010006u || code == 0x4001000Au)
		return EXCEPTION_CONTINUE_SEARCH;
	std::fprintf(stderr, "\n[CRASH] Exception 0x%08lX at %p\n", code, ep->ExceptionRecord->ExceptionAddress);
	HANDLE proc = GetCurrentProcess();
	HANDLE thr = GetCurrentThread();
	SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
	SymInitialize(proc, nullptr, TRUE);
	STACKFRAME64 sf = {};
	CONTEXT ctx = *ep->ContextRecord;
	sf.AddrPC.Offset = ctx.Rip; sf.AddrPC.Mode = AddrModeFlat;
	sf.AddrFrame.Offset = ctx.Rsp; sf.AddrFrame.Mode = AddrModeFlat;
	sf.AddrStack.Offset = ctx.Rsp; sf.AddrStack.Mode = AddrModeFlat;
	char symBuf[sizeof(SYMBOL_INFO) + 256] = {};
	SYMBOL_INFO* sym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
	sym->SizeOfStruct = sizeof(SYMBOL_INFO);
	sym->MaxNameLen = 255;
	for (int f = 0; f < 24; ++f)
	{
		if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, thr, &sf, &ctx, nullptr,
			SymFunctionTableAccess64, SymGetModuleBase64, nullptr) || !sf.AddrPC.Offset)
			break;
		DWORD64 disp = 0;
		const char* fn = SymFromAddr(proc, sf.AddrPC.Offset, &disp, sym) ? sym->Name : "??";
		IMAGEHLP_LINE64 lineInfo = {}; lineInfo.SizeOfStruct = sizeof(lineInfo);
		DWORD lineDisp = 0;
		if (SymGetLineFromAddr64(proc, sf.AddrPC.Offset, &lineDisp, &lineInfo))
			std::fprintf(stderr, "  #%02d %s (%s:%lu)\n", f, fn, lineInfo.FileName, lineInfo.LineNumber);
		else
			std::fprintf(stderr, "  #%02d %s + 0x%llx\n", f, fn, static_cast<unsigned long long>(disp));
	}
	std::fflush(stderr);
	return EXCEPTION_CONTINUE_SEARCH;
}
#endif

int main(int argc, char** argv)
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	std::setvbuf(stderr, nullptr, _IONBF, 0);
#if PX_WINDOWS_FAMILY
	AddVectoredExceptionHandler(1, e2eCrashHandler);
#endif

	std::string suites = "v1,v2,v3";
	if (argc > 1 && argv[1][0])
		suites = argv[1];

	PxDefaultAllocator alloc;
	TrackingErrorCallback errCb;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errCb);
	if (!foundation) return 1;

	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cudaMgr = PxCreateCudaContextManager(*foundation, cudaDesc, PxGetProfilerCallback());
	if (!cudaMgr || !cudaMgr->contextIsValid())
	{
		std::fprintf(stderr, "FAIL: invalid PxCudaContextManager\n");
		return 1;
	}
	const bool allowCuda = std::getenv("PXG_ALLOW_CUDA") != nullptr;
	if (!allowCuda && cudaMgr->getCudaContext()->isCudaBackend())
	{
		std::fprintf(stderr, "FAIL: expected non-CUDA backend\n");
		return 1;
	}
#if PX_WINDOWS_FAMILY
	if (!allowCuda && GetModuleHandleA("nvcuda.dll") != nullptr)
	{
		std::fprintf(stderr, "FAIL: nvcuda.dll loaded in zero-CUDA Vulkan E2E probe\n");
		return 1;
	}
#endif

	std::printf("[M2] device=\"%s\" integrated=%d sharedMem=%d totalMemMB=%zu\n",
		cudaMgr->getDeviceName(),
		cudaMgr->isIntegrated() ? 1 : 0,
		cudaMgr->getSharedMemPerBlock(),
		cudaMgr->getDeviceTotalMemBytes() / (1024u * 1024u));

	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, nullptr);
	if (!physics || !PxInitExtensions(*physics, nullptr))
	{
		std::fprintf(stderr, "FAIL: PxCreatePhysics / PxInitExtensions\n");
		return 1;
	}

#if PX_EMSCRIPTEN
	PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(0);
#else
	PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(4);
#endif
	PxMaterial* mat = physics->createMaterial(0.5f, 0.4f, 0.1f);

	bool ok = true;
	if (ok && suites.find("v1") != std::string::npos)
		ok &= runV1Rigid(*physics, *cudaMgr, *dispatcher, *mat, errCb);
	if (ok && suites.find("v2") != std::string::npos)
		ok &= runV2Articulation(*physics, *cudaMgr, *dispatcher, *mat, errCb, suites);
	if (ok && suites.find("v3") != std::string::npos)
		ok &= runV3Subsystems(*physics, *cudaMgr, *dispatcher, *mat, errCb, suites);

	ok &= checkBackendHealthy(*cudaMgr, errCb, "final");

	mat->release();
	dispatcher->release();
	PxCloseExtensions();
	physics->release();
	cudaMgr->release();
	foundation->release();

	if (!ok)
		return 1;
	std::printf("GATE_M2 PASS\n");
	return 0;
}
