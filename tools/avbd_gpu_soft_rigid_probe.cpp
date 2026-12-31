// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxPhysicsAPI.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "extensions/PxD6Joint.h"
#include "cooking/PxCooking.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace physx;

namespace
{
struct Errors : PxDefaultErrorCallback
{
	std::atomic<unsigned> count{ 0 };
	std::atomic<unsigned> invalidOp{ 0 };
	bool suppressExpectedInvalidOp = false;

	void reportError(PxErrorCode::Enum code, const char* text, const char* file, int line) PX_OVERRIDE
	{
		if (code == PxErrorCode::eINVALID_OPERATION)
		{
			++invalidOp;
			if (suppressExpectedInvalidOp)
				return;
		}
		if (code >= PxErrorCode::eINVALID_PARAMETER)
			++count;
		PxDefaultErrorCallback::reportError(code, text, file, line);
	}
};

PxSceneDesc makeSceneDesc(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	PxVec3 gravity = PxVec3(0.0f, -9.81f, 0.0f))
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = gravity;
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = PxSolverType::eAVBD;
	desc.cudaContextManager = cuda;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
	desc.gpuDynamicsConfig.maxRigidContactCount = 512 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 128 * 1024;
	return desc;
}

bool stepScene(PxScene& scene, PxReal dt)
{
	scene.simulate(dt);
	PxU32 err = 0;
	return scene.fetchResults(true, &err) && err == 0u;
}

struct ClothFixture
{
	PxTriangleMesh* mesh = nullptr;
	PxDeformableSurfaceMaterial* mat = nullptr;
	PxDeformableSurface* surface = nullptr;
	PxVec4* pos = nullptr;
	PxVec4* vel = nullptr;
	PxVec4* rest = nullptr;
	PxU32 nbVerts = 0;

	bool init(PxPhysics& physics, PxScene& scene, PxCudaContextManager& cuda,
		PxU32 nx, PxU32 nz, PxReal sizeX, PxReal sizeZ, const PxTransform& xform,
		PxReal youngs, PxReal bending, PxReal friction, PxReal thickness, PxReal density,
		bool pinBorder, bool pinTopEdgeOnly = false, PxU32 iterations = 4)
	{
		PxArray<PxVec3> verts;
		PxArray<PxU32> tris;
		verts.reserve(nx * nz);
		tris.reserve(6 * (nx - 1) * (nz - 1));
		for (PxU32 i = 0; i < nx; ++i)
		{
			for (PxU32 j = 0; j < nz; ++j)
			{
				const PxReal x = (PxReal(i) / PxReal(nx - 1) - 0.5f) * sizeX;
				const PxReal z = (PxReal(j) / PxReal(nz - 1) - 0.5f) * sizeZ;
				verts.pushBack(PxVec3(x, 0.0f, z));
			}
		}
		for (PxU32 i = 1; i < nx; ++i)
		{
			for (PxU32 j = 1; j < nz; ++j)
			{
				const PxU32 v00 = (i - 1) * nz + (j - 1);
				const PxU32 v10 = i * nz + (j - 1);
				const PxU32 v01 = (i - 1) * nz + j;
				const PxU32 v11 = i * nz + j;
				tris.pushBack(v00); tris.pushBack(v10); tris.pushBack(v01);
				tris.pushBack(v01); tris.pushBack(v10); tris.pushBack(v11);
			}
		}

		PxTriangleMeshDesc md;
		md.points.count = verts.size();
		md.points.stride = sizeof(PxVec3);
		md.points.data = verts.begin();
		md.triangles.count = tris.size() / 3;
		md.triangles.stride = 3 * sizeof(PxU32);
		md.triangles.data = tris.begin();

		PxCookingParams cp(physics.getTolerancesScale());
		cp.meshWeldTolerance = 0.001f;
		cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
		cp.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
		cp.midphaseDesc = PxMeshMidPhase::eBVH34;
		cp.buildGPUData = true;
		cp.buildTriangleAdjacencies = false;
		mesh = PxCreateTriangleMesh(cp, md, physics.getPhysicsInsertionCallback());
		if (!mesh || mesh->getNbVertices() != verts.size()) return false;

		mat = physics.createDeformableSurfaceMaterial(youngs, 0.3f, friction, thickness, bending, 0.0f, 0.0f);
		surface = physics.createDeformableSurface(cuda);
		if (!mat || !surface) return false;

		PxDeformableSurfaceMaterial* mats[] = { mat };
		PxShape* shape = physics.createShape(PxTriangleMeshGeometry(mesh), mats, 1, true,
			PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
		if (!shape) return false;
		shape->setContactOffset(2.5f * thickness);
		shape->setRestOffset(thickness);
		const bool att = surface->attachShape(*shape);
		shape->release();
		if (!att) return false;

		nbVerts = mesh->getNbVertices();
		pos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, cuda, nbVerts * 3);
		if (!pos) return false;
		vel = pos + nbVerts;
		rest = pos + 2 * nbVerts;

		const PxVec3* cv = mesh->getVertices();
		for (PxU32 k = 0; k < nbVerts; ++k)
		{
			pos[k] = PxVec4(xform.transform(cv[k]), 1.0f);
			vel[k] = PxVec4(0.0f);
			rest[k] = PxVec4(cv[k], 0.0f);
		}
		PxDeformableSurfaceExt::distributeDensityToVertices(*surface, density, thickness, pos);

		const PxReal halfX = 0.5f * sizeX - 1.0e-3f;
		const PxReal halfZ = 0.5f * sizeZ - 1.0e-3f;
		for (PxU32 k = 0; k < nbVerts; ++k)
		{
			const PxVec3& r = cv[k];
			bool pinned = false;
			if (pinBorder)
				pinned = (PxAbs(r.x) >= halfX || PxAbs(r.z) >= halfZ);
			else if (pinTopEdgeOnly)
				pinned = (r.z <= -halfZ);
			if (pinned)
				pos[k].w = 0.0f;
		}

		surface->setSelfCollisionFilterDistance(thickness * 2.5f);
		surface->setSolverIterationCounts(iterations, 1);
		surface->setLinearDamping(0.0f);
		surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
		surface->setMaxLinearVelocity(1000.0f);
		surface->setNbCollisionPairUpdatesPerTimestep(1);
		surface->setNbCollisionSubsteps(1);

		if (!scene.addActor(*surface)) return false;
		PxDeformableSurfaceExt::copyToDevice(*surface, PxDeformableSurfaceDataFlag::eALL, nbVerts, pos, vel, rest);
		return true;
	}

	bool readback(PxCudaContextManager& cuda)
	{
		PxScopedCudaLock lock(cuda);
		auto* cu = cuda.getCudaContext();
		const size_t bytes = sizeof(PxVec4) * nbVerts;
		return cu->memcpyDtoH(pos, reinterpret_cast<CUdeviceptr>(surface->getPositionInvMassBufferD()), bytes) == 0 &&
			cu->memcpyDtoH(vel, reinterpret_cast<CUdeviceptr>(surface->getVelocityBufferD()), bytes) == 0;
	}

	void release(PxCudaContextManager& cuda)
	{
		if (surface) { surface->release(); surface = nullptr; }
		if (mat) { mat->release(); mat = nullptr; }
		if (mesh) { mesh->release(); mesh = nullptr; }
		if (pos) { PX_EXT_PINNED_MEMORY_FREE(cuda, pos); pos = vel = rest = nullptr; }
	}
};

struct VolumeFixture
{
	PxDeformableVolumeMesh* mesh = nullptr;
	PxDeformableVolumeMaterial* mat = nullptr;
	PxDeformableVolume* volume = nullptr;
	PxVec4* pos = nullptr;
	PxVec4* vel = nullptr;
	PxVec4* collPos = nullptr;
	PxVec4* restPos = nullptr;
	PxU32 nbSimVerts = 0;
	PxU32 nbCollVerts = 0;

	bool init(PxPhysics& physics, PxScene& scene, PxCudaContextManager& cuda,
		PxU32 cells, PxVec3 center, PxReal halfSize, PxReal youngs, PxReal poissons, PxReal friction, PxReal density)
	{
		PxArray<PxVec3> verts;
		PxArray<PxU32> indices;
		const PxU32 side = cells + 1;
		for (PxU32 z = 0; z < side; ++z)
			for (PxU32 y = 0; y < side; ++y)
				for (PxU32 x = 0; x < side; ++x)
					verts.pushBack(center + PxVec3(-halfSize, -halfSize, -halfSize) +
						PxVec3(PxReal(x), PxReal(y), PxReal(z)) * (2.0f * halfSize / PxReal(cells)));
		for (PxU32 z = 0; z < cells; ++z)
			for (PxU32 y = 0; y < cells; ++y)
				for (PxU32 x = 0; x < cells; ++x)
				{
					const PxU32 a = (z * side + y) * side + x;
					const PxU32 end = a + 1 + side + side * side;
					const PxU32 ring[] = { 1, 1 + side, side, side + side * side, side * side, 1 + side * side, 1 };
					for (PxU32 j = 0; j < 6; ++j)
						for (PxU32 id : { a, a + ring[j], a + ring[j + 1], end })
							indices.pushBack(id);
				}

		PxTetrahedronMeshDesc td(verts, indices);
		PxCookingParams params(physics.getTolerancesScale());
		params.buildGPUData = true;
		mesh = PxCreateDeformableVolumeMesh(params, td, td, PxDeformableVolumeSimulationDataDesc(),
			physics.getPhysicsInsertionCallback());
		if (!mesh) return false;

		mat = physics.createDeformableVolumeMaterial(youngs, poissons, friction, 0.0f);
		if (!mat) return false;
		mat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);

		volume = physics.createDeformableVolume(cuda);
		PxShape* shape = physics.createShape(PxTetrahedronMeshGeometry(mesh->getCollisionMesh()), &mat, 1, true,
			PxShapeFlag::eSIMULATION_SHAPE);
		if (!volume || !shape) return false;
		shape->setContactOffset(0.06f);
		shape->setRestOffset(0.0f);
		const bool ok = volume->attachShape(*shape) &&
			volume->attachSimulationMesh(*mesh->getSimulationMesh(), *mesh->getDeformableVolumeAuxData());
		shape->release();
		if (!ok) return false;

		volume->setLinearDamping(0.0f);
		volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
		volume->setSolverIterationCounts(4, 1);

		PxDeformableVolumeExt::allocateAndInitializeHostMirror(*volume, &cuda, pos, vel, collPos, restPos);
		PxDeformableVolumeExt::updateMass(*volume, density, 50.0f, pos);
		nbSimVerts = mesh->getSimulationMesh()->getNbVertices();
		nbCollVerts = mesh->getCollisionMesh()->getNbVertices();

		PxDeformableVolumeExt::updateEmbeddedCollisionMesh(*volume, pos, collPos);
		PxDeformableVolumeExt::copyToDevice(*volume, PxDeformableVolumeDataFlag::eALL, pos, vel, collPos, restPos);
		return scene.addActor(*volume);
	}

	bool readback(PxCudaContextManager& cuda)
	{
		PxScopedCudaLock lock(cuda);
		auto* cu = cuda.getCudaContext();
		return cu->memcpyDtoH(pos, reinterpret_cast<CUdeviceptr>(volume->getSimPositionInvMassBufferD()), nbSimVerts * sizeof(PxVec4)) == 0 &&
			cu->memcpyDtoH(vel, reinterpret_cast<CUdeviceptr>(volume->getSimVelocityBufferD()), nbSimVerts * sizeof(PxVec4)) == 0 &&
			cu->memcpyDtoH(collPos, reinterpret_cast<CUdeviceptr>(volume->getPositionInvMassBufferD()), nbCollVerts * sizeof(PxVec4)) == 0;
	}

	void release(PxCudaContextManager& cuda)
	{
		if (volume) { volume->release(); volume = nullptr; }
		if (mat) { mat->release(); mat = nullptr; }
		if (mesh) { mesh->release(); mesh = nullptr; }
		if (pos) { PX_EXT_PINNED_MEMORY_FREE(cuda, pos); pos = nullptr; }
		if (vel) { PX_EXT_PINNED_MEMORY_FREE(cuda, vel); vel = nullptr; }
		if (collPos) { PX_EXT_PINNED_MEMORY_FREE(cuda, collPos); collPos = nullptr; }
		if (restPos) { PX_EXT_PINNED_MEMORY_FREE(cuda, restPos); restPos = nullptr; }
	}
};

// 1. Dynamic rigid sphere dropping onto pinned GPU cloth trampoline (two-way sag + rebound/catch)
bool testClothDynamicBallDrop(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	if (!scene) return false;

	ClothFixture cloth;
	if (!cloth.init(physics, *scene, *cuda, 21, 21, 4.0f, 4.0f, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)),
		5.0e6f, 1.0e-3f, 0.4f, 0.02f, 500.0f, true))
		return false;

	const PxReal radius = 0.45f;
	const PxReal startY = (frames < 20) ? 3.50f : 4.2f;
	PxRigidDynamic* ball = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, startY, 0.0f)),
		PxSphereGeometry(radius), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*ball, 2.0f);
	PxShape* bShape = nullptr;
	ball->getShapes(&bShape, 1);
	if (bShape) bShape->setContactOffset(0.08f);
	if (frames < 20)
		ball->setLinearVelocity(PxVec3(0.0f, -2.5f, 0.0f));
	scene->addActor(*ball);

	bool ok = true;
	double minBallY = 1e9, maxUpVy = -1e9, minClothY = 1e9;
	double minVySeen = 1e9, afterHitVy = -1e9;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= cloth.readback(*cuda);
		const PxTransform bp = ball->getGlobalPose();
		const PxVec3 bv = ball->getLinearVelocity();
		ok &= bp.isFinite() && bv.isFinite();
		minBallY = std::min(minBallY, double(bp.p.y));
		minVySeen = std::min(minVySeen, double(bv.y));
		if (f >= 2) afterHitVy = std::max(afterHitVy, double(bv.y));
		if (bp.p.y < 3.6f) maxUpVy = std::max(maxUpVy, double(bv.y));
		for (PxU32 k = 0; k < cloth.nbVerts; ++k)
		{
			ok &= cloth.pos[k].isFinite();
			minClothY = std::min(minClothY, double(cloth.pos[k].y));
		}
	}

	const bool sagged = (minClothY < 2.97);
	const bool noTunnel = (minBallY > 2.2);
	const bool slowed = (frames < 20) ? (afterHitVy > minVySeen + 0.1 || minBallY > 3.1) : (maxUpVy > -0.5);
	const bool pass = ok && (errors.count == err0) && sagged && noTunnel && slowed;
	std::printf("[GPU_SOFT_RIGID] case=cloth_dynamic_ball_drop minClothY=%.3f minBallY=%.3f minVy=%.3f maxPostVy=%.3f pass=%u\n",
		minClothY, minBallY, minVySeen, maxUpVy, unsigned(pass));

	ball->release();
	cloth.release(*cuda);
	scene->release();
	return pass;
}

// 2. Dynamic rigid box resting/sliding on a tilted pinned GPU cloth ramp with friction
bool testClothDynamicBoxSlide(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, int frames, PxU32 iterations, PxReal clothFriction)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	if (!scene) return false;

	const PxQuat tilt(0.24f, PxVec3(0.0f, 0.0f, -1.0f)); // slopes down toward +X
	ClothFixture cloth;
	if (!cloth.init(physics, *scene, *cuda, 21, 21, 5.0f, 4.0f, PxTransform(PxVec3(0.0f, 3.0f, 0.0f), tilt),
		8.0e6f, 1.0e-3f, clothFriction, 0.02f, 600.0f, true, false, iterations))
		return false;

	const PxVec3 boxStart(-0.4f, 3.55f, 0.0f);
	PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(boxStart, tilt),
		PxBoxGeometry(0.35f, 0.25f, 0.35f), mat, 1.0f);
	box->setSolverIterationCounts(iterations, 1);
	PxRigidBodyExt::setMassAndUpdateInertia(*box, 1.5f);
	PxShape* sh = nullptr;
	box->getShapes(&sh, 1);
	if (sh) sh->setContactOffset(0.08f);
	scene->addActor(*box);

	bool ok = true;
	double minBoxY = 1e9, maxBoxX = -1e9, minClothY = 1e9;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= cloth.readback(*cuda);
		const PxTransform p = box->getGlobalPose();
		ok &= p.isFinite();
		minBoxY = std::min(minBoxY, double(p.p.y));
		maxBoxX = std::max(maxBoxX, double(p.p.x));
		for (PxU32 k = 0; k < cloth.nbVerts; ++k)
		{
			ok &= cloth.pos[k].isFinite();
			minClothY = std::min(minClothY, double(cloth.pos[k].y));
		}
	}

	const bool supported = (minBoxY > 2.0);
	const bool slid = (frames < 20) ? true : (maxBoxX > boxStart.x + 0.02);
	const bool pass = ok && (errors.count == err0) && supported && slid;
	std::printf("[CLOTH_RAMP] requested=%u rigidFriction=%.6g clothFriction=%.6g supported=%u peakDx=%.7g endDx=%.7g\n",
		iterations, double(mat.getDynamicFriction()), double(clothFriction), unsigned(supported),
		maxBoxX - boxStart.x, double(box->getGlobalPose().p.x - boxStart.x));
	std::printf("[GPU_SOFT_RIGID] case=cloth_dynamic_box_slide minClothY=%.3f minBoxY=%.3f maxBoxX=%.3f pass=%u\n",
		minClothY, minBoxY, maxBoxX, unsigned(pass));

	box->release();
	cloth.release(*cuda);
	scene->release();
	return pass;
}

// 3. Mode C D6 hinge pendulum swinging into a pinned GPU cloth curtain (coexistence + two-way coupling)
bool testClothJointPendulum(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	if (!scene) return false;

	// Vertical cloth curtain at x = 0.0, y in [1.5, 4.5], z in [-1.5, 1.5], all 4 borders pinned
	const PxQuat verticalRot(PxHalfPi, PxVec3(0.0f, 0.0f, 1.0f));
	ClothFixture cloth;
	if (!cloth.init(physics, *scene, *cuda, 17, 17, 3.0f, 3.0f, PxTransform(PxVec3(0.0f, 3.0f, 0.0f), verticalRot),
		4.0e6f, 1.0e-3f, 0.3f, 0.02f, 500.0f, true))
		return false;

	// Rigid pendulum bob hinged at (x=-0.5, y=4.5, z=0), length 1.5 -> swings right into curtain at x=0!
	const PxVec3 pivot(-0.5f, 4.5f, 0.0f);
	const PxVec3 bobPos = (frames < 20) ? PxVec3(-0.42f, 3.0f, 0.0f) : PxVec3(-0.65f, 3.01f, 0.0f);
	PxRigidDynamic* bob = PxCreateDynamic(physics, PxTransform(bobPos), PxSphereGeometry(0.35f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*bob, 2.0f);
	bob->setLinearVelocity(PxVec3(2.8f, 0.0f, 0.0f));
	PxShape* sh = nullptr;
	bob->getShapes(&sh, 1);
	if (sh) sh->setContactOffset(0.08f);
	scene->addActor(*bob);

	PxD6Joint* hinge = PxD6JointCreate(physics, nullptr, PxTransform(pivot),
		bob, PxTransform(bob->getGlobalPose().transformInv(pivot)));
	hinge->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);

	bool ok = true;
	double maxAnchor = 0.0, maxClothX = -1e9, minBobVx = 1e9;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= cloth.readback(*cuda);
		const PxTransform p = bob->getGlobalPose();
		ok &= p.isFinite();
		const PxVec3 worldA = p.transform(hinge->getLocalPose(PxJointActorIndex::eACTOR1).p);
		maxAnchor = std::max(maxAnchor, double((worldA - pivot).magnitude()));
		minBobVx = std::min(minBobVx, double(bob->getLinearVelocity().x));
		for (PxU32 k = 0; k < cloth.nbVerts; ++k)
		{
			ok &= cloth.pos[k].isFinite();
			maxClothX = std::max(maxClothX, double(cloth.pos[k].x));
		}
	}

	const bool deflected = (maxClothX > 0.02);
	const bool slowed = (frames < 20) ? true : (minBobVx < 2.2);
	const bool pass = ok && (errors.count == err0) && maxAnchor < 5.0e-3 && deflected && slowed;
	std::printf("[GPU_SOFT_RIGID] case=cloth_joint_pendulum anchor=%.5f maxClothX=%.3f minBobVx=%.3f pass=%u\n",
		maxAnchor, maxClothX, minBobVx, unsigned(pass));

	hinge->release();
	bob->release();
	cloth.release(*cuda);
	scene->release();
	return pass;
}

// 4. Dynamic rigid box falling onto GPU Neo-Hookean soft cube on a static floor (squish + two-way support)
bool testVolumeDynamicBoxSquish(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	if (!scene) return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	// Soft cube: center (0, 1.05, 0), halfSize 1.0 -> spans y in [0.05, 2.05]
	VolumeFixture vol;
	if (!vol.init(physics, *scene, *cuda, 2, PxVec3(0.0f, 1.05f, 0.0f), 1.0f, 4.0e4f, 0.3f, 0.4f, 100.0f))
		return false;

	// Dynamic rigid box dropping onto the top of the soft cube
	const PxReal boxStartY = (frames < 20) ? 2.40f : 2.85f;
	PxRigidDynamic* box = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, boxStartY, 0.0f)),
		PxBoxGeometry(0.45f, 0.30f, 0.45f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*box, 80.0f);
	if (frames < 20)
		box->setLinearVelocity(PxVec3(0.0f, -2.0f, 0.0f));
	PxShape* sh = nullptr;
	box->getShapes(&sh, 1);
	if (sh) sh->setContactOffset(0.08f);
	scene->addActor(*box);

	bool ok = true;
	double minBoxY = 1e9, minSoftTopY = 1e9, maxSoftTopY = -1e9, maxBoxVyAfterHit = -1e9;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= vol.readback(*cuda);
		const PxTransform bp = box->getGlobalPose();
		const PxVec3 bv = box->getLinearVelocity();
		ok &= bp.isFinite() && bv.isFinite();
		minBoxY = std::min(minBoxY, double(bp.p.y));
		if (f >= 2 && bp.p.y < 2.5f)
			maxBoxVyAfterHit = std::max(maxBoxVyAfterHit, double(bv.y));
		double topY = -1e9;
		for (PxU32 k = 0; k < vol.nbSimVerts; ++k)
		{
			ok &= vol.pos[k].isFinite();
			topY = std::max(topY, double(vol.pos[k].y));
		}
		minSoftTopY = std::min(minSoftTopY, topY);
		maxSoftTopY = std::max(maxSoftTopY, topY);
	}

	const bool squished = (frames < 20) ? (minSoftTopY < 2.049) : (minSoftTopY < 1.98);
	const bool supported = (minBoxY > 1.3);
	const bool cushioned = (frames < 20) ? true : (maxBoxVyAfterHit > -0.5);
	const bool pass = ok && (errors.count == err0) && squished && supported && cushioned;
	std::printf("[GPU_SOFT_RIGID] case=volume_dynamic_box_squish minSoftTopY=%.3f minBoxY=%.3f maxPostVy=%.3f pass=%u\n",
		minSoftTopY, minBoxY, maxBoxVyAfterHit, unsigned(pass));

	box->release();
	vol.release(*cuda);
	floor->release();
	scene->release();
	return pass;
}

// 5. Zero-gravity horizontal collision: dynamic sphere strikes free Neo-Hookean cube -> exact momentum conservation!
bool testVolumeDynamicImpactMomentum(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, int frames)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, PxVec3(0.0f)));
	if (!scene) return false;

	// Free Neo-Hookean cube at origin, halfSize = 0.75 (x in [-0.75, +0.75]), density = 50 -> mass ~ 168.75 kg
	VolumeFixture vol;
	if (!vol.init(physics, *scene, *cuda, 2, PxVec3(0.0f, 3.0f, 0.0f), 0.75f, 3.0e4f, 0.3f, 0.2f, 50.0f))
		return false;

	// Compute exact volume mass
	double volMass = 0.0;
	for (PxU32 k = 0; k < vol.nbSimVerts; ++k)
		volMass += 1.0 / double(vol.pos[k].w);

	const PxReal sphereMass = 60.0f;
	const PxReal initVx = 3.0f;
	const PxReal startX = (frames < 20) ? -1.32f : -1.45f;
	PxRigidDynamic* sphere = PxCreateDynamic(physics, PxTransform(PxVec3(startX, 3.0f, 0.0f)),
		PxSphereGeometry(0.5f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*sphere, sphereMass);
	sphere->setLinearVelocity(PxVec3(initVx, 0.0f, 0.0f));
	PxShape* sh = nullptr;
	sphere->getShapes(&sh, 1);
	if (sh) sh->setContactOffset(0.08f);
	scene->addActor(*sphere);

	const double initPx = double(sphereMass) * double(initVx);
	bool ok = true;
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= vol.readback(*cuda);
	}

	double volPx = 0.0;
	for (PxU32 k = 0; k < vol.nbSimVerts; ++k)
	{
		ok &= vol.pos[k].isFinite() && vol.vel[k].isFinite();
		volPx += double(vol.vel[k].x) / double(vol.pos[k].w);
	}
	const double volVx = volPx / volMass;
	const double sphVx = double(sphere->getLinearVelocity().x);
	const double finalPx = volPx + double(sphereMass) * sphVx;
	const double momErr = std::abs(finalPx - initPx) / std::max(1.0, std::abs(initPx));

	const bool hitOccurred = (frames < 20) ? (volVx > 0.01 && sphVx < initVx - 0.02) : (volVx > 0.25 && sphVx < initVx - 0.5);
	const bool pass = ok && (errors.count == err0) && hitOccurred && momErr < 0.08;
	std::printf("[GPU_SOFT_RIGID] case=volume_dynamic_impact volVx=%.3f sphVx=%.3f momErr=%.4f pass=%u\n",
		volVx, sphVx, momErr, unsigned(pass));

	sphere->release();
	vol.release(*cuda);
	scene->release();
	return pass;
}

// 6. Atomic rejection or bounded dynamic recovery, followed by a hot retry.
bool testVolumeFailClosedDeepOverlap(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	if (!scene) return false;

	VolumeFixture vol;
	if (!vol.init(physics, *scene, *cuda, 1, PxVec3(0.0f, 3.0f, 0.0f), 1.0f, 2.0e4f, 0.3f, 0.2f, 100.0f))
		return false;

	// Either reject atomically, or demonstrate bounded recovery before removing the box.
	PxRigidDynamic* buried = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 3.0f, 0.0f)),
		PxBoxGeometry(0.6f, 0.6f, 0.6f), mat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*buried, 5.0f);
	scene->addActor(*buried);

	std::vector<PxVec4> volStart(vol.pos, vol.pos + vol.nbSimVerts);
	const PxTransform rigStart = buried->getGlobalPose();
	const PxVec3 rigVelStart = buried->getLinearVelocity();

	const PxReal dt = 1.0f / 60.0f;
	const unsigned inv0 = errors.invalidOp;
	errors.suppressExpectedInvalidOp = true;
	bool ok = stepScene(*scene, dt);
	errors.suppressExpectedInvalidOp = false;
	ok &= vol.readback(*cuda);

	const bool reported = (errors.invalidOp > inv0);
	const bool rejectedOnce = errors.invalidOp == inv0 + 1;
	double drift = double(PxMax((buried->getGlobalPose().p - rigStart.p).magnitude(),
		(buried->getLinearVelocity() - rigVelStart).magnitude()));
	for (PxU32 k = 0; k < vol.nbSimVerts; ++k)
	{
		drift = std::max(drift, double((vol.pos[k].getXYZ() - volStart[k].getXYZ()).magnitude()));
		if (reported) ok &= vol.pos[k] == volStart[k] && vol.vel[k].getXYZ().isZero();
	}
	if (reported)
		ok &= rejectedOnce && buried->getGlobalPose().q == rigStart.q && buried->getAngularVelocity().isZero();

	// Same speed limits as gpu_buried_rigid, in the freely falling frame. Disjoint
	// collision bounds certify exit; overlap alone does not certify penetration.
	PxReal peakV = 0, peakW = 0, peakRelativeEnergy = 0;
	int exitFrame = 0;
	for (int f = 1; !reported && ok && f <= 180; ++f)
	{
		if (f > 1) ok = stepScene(*scene, dt) && vol.readback(*cuda);
		if (!ok) break;
		const PxTransform pose = buried->getGlobalPose();
		const PxVec3 fall = scene->getGravity() * (dt * PxReal(f));
		const PxVec3 v = buried->getLinearVelocity() - fall, w = buried->getAngularVelocity();
		ok &= pose.isFinite() && v.isFinite() && w.isFinite();
		peakV = PxMax(peakV, v.magnitude());
		peakW = PxMax(peakW, w.magnitude());
		PxReal energy = .5f * (5.f * v.magnitudeSquared() + 1.2f * w.magnitudeSquared());
		for (PxU32 k = 0; k < vol.nbSimVerts; ++k)
		{
			ok &= vol.pos[k].isFinite() && vol.vel[k].isFinite() && vol.pos[k].w > 0.f;
			energy += .5f * (vol.vel[k].getXYZ() - fall).magnitudeSquared() / vol.pos[k].w;
		}
		peakRelativeEnergy = PxMax(peakRelativeEnergy, energy);
		PxBounds3 bounds = PxBounds3::empty();
		for (PxU32 k = 0; k < vol.nbCollVerts; ++k)
		{
			ok &= vol.collPos[k].isFinite();
			bounds.include(vol.collPos[k].getXYZ());
		}
		const PxBounds3 box = PxBounds3::poseExtent(pose, PxVec3(.6f));
		ok &= PxIsFinite(energy) && peakV < 8.f && peakW < 10.f;
		if (ok && !box.intersects(bounds)) { exitFrame = f; break; }
	}
	std::printf("[DEEP_RECOVERY] exitFrame=%d peakFreeV=%.5g peakW=%.5g peakFreeKineticJ=%.5g\n",
		exitFrame, peakV, peakW, peakRelativeEnergy);

	volStart.assign(vol.pos, vol.pos + vol.nbSimVerts);
	// Measure the retry against the last state, including after a successful exit.
	scene->removeActor(*buried);
	buried->release();
	const unsigned errRetry0 = errors.count;
	ok &= stepScene(*scene, dt);
	ok &= vol.readback(*cuda);
	double moved = 0.0;
	for (PxU32 k = 0; k < vol.nbSimVerts; ++k)
	{
		ok &= vol.pos[k].isFinite() && vol.vel[k].isFinite();
		moved = std::max(moved, double((vol.pos[k].getXYZ() - volStart[k].getXYZ()).magnitude()));
	}
	const bool retryOk = (errors.count == errRetry0) && moved > 1.0e-4;

	const bool pass = ok && (errors.count == err0) && (reported ? drift < 1.0e-6 : exitFrame > 0) && retryOk;
	std::printf("[GPU_SOFT_RIGID] case=volume_fail_closed_deep reported=%u drift=%.2e retryOk=%u pass=%u\n",
		unsigned(reported), drift, unsigned(retryOk), unsigned(pass));

	vol.release(*cuda);
	scene->release();
	return pass;
}

// 7. Unpinned cloth tumbling off-center onto flat ground plane with OGC self-collision & zero damping:
// must settle into a quiet crumpled heap without perpetual squirming, puffing, or floor crawling.
bool testClothGroundCrumpleSettle(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, bool sanitizer)
{
	const unsigned err0 = errors.count;
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	if (!scene) return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	// Low off-center static sphere so the cloth folds and tumbles cleanly onto
	// the flat floor within ~2s, leaving 400+ frames to verify ground settling.
	PxRigidStatic* bump = PxCreateStatic(physics, PxTransform(PxVec3(-0.60f, 0.55f, 0.0f)),
		PxSphereGeometry(0.35f), mat);
	scene->addActor(*bump);

	ClothFixture cloth;
	if (!cloth.init(physics, *scene, *cuda, 13, 13, 2.4f, 2.4f, PxTransform(PxVec3(0.0f, 1.35f, 0.0f)),
		1.0e6f, 0.2f, 0.25f, 0.015f, 100.0f, false))
		return false;

	const int frames = sanitizer ? 4 : 600;
	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	double minYAll = 1e9;
	double maxY360 = 0.0, maxYEnd = 0.0;
	PxVec3 com360(0.0f), comEnd(0.0f);
	double endVMean = 0.0, endVMax = 0.0, tailPeakVMean = 0.0;
	PxU32 endGnd = 0u;

	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		ok &= cloth.readback(*cuda);
		double fMaxY = -1e9, fVSum = 0.0, fVMax = 0.0;
		PxVec3 fCom(0.0f);
		PxU32 fGnd = 0u;
		for (PxU32 k = 0; k < cloth.nbVerts; ++k)
		{
			const PxVec3 p = cloth.pos[k].getXYZ();
			const PxVec3 v = cloth.vel[k].getXYZ();
			ok &= p.isFinite() && v.isFinite();
			minYAll = std::min(minYAll, double(p.y));
			fMaxY = std::max(fMaxY, double(p.y));
			fCom += p;
			const double spd = double(v.magnitude());
			fVSum += spd;
			fVMax = std::max(fVMax, spd);
			if (p.y < 0.15f) ++fGnd;
		}
		fCom /= PxReal(cloth.nbVerts);
		const double fVMean = fVSum / double(cloth.nbVerts);
		if (!sanitizer && ((f % 60) == 0 || f + 1 == frames))
			std::printf("  [CRUMPLE f=%3d] gnd=%u maxY=%.3f com=(%.3f,%.3f,%.3f) vMean=%.4f vMax=%.4f\n",
				f, fGnd, fMaxY, double(fCom.x), double(fCom.y), double(fCom.z), fVMean, fVMax);
		if (f == 420)
		{
			com360 = fCom;
			maxY360 = fMaxY;
		}
		if (f >= 480)
			tailPeakVMean = std::max(tailPeakVMean, fVMean);
		if (f + 1 == frames)
		{
			comEnd = fCom;
			maxYEnd = fMaxY;
			endVMean = fVMean;
			endVMax = fVMax;
			endGnd = fGnd;
		}
	}

	const double comDrift = sanitizer ? 0.0 : double((comEnd - com360).magnitude());
	const bool settled = sanitizer ? true
		: (endGnd >= 60u && minYAll > -0.02 && maxYEnd <= maxY360 + 0.03 &&
			comDrift < 0.05 && endVMean < 0.02 && endVMax < 0.15 && tailPeakVMean < 0.05);
	const bool pass = ok && (errors.count == err0) && settled;
	std::printf("[GPU_SOFT_RIGID] case=cloth_ground_crumple_settle gnd=%u minY=%.3f maxY360=%.3f maxYEnd=%.3f comDrift=%.4f endVMean=%.4f endVMax=%.4f tailPeakVMean=%.4f pass=%u\n",
		endGnd, minYAll, maxY360, maxYEnd, comDrift, endVMean, endVMax, tailPeakVMean, unsigned(pass));

	cloth.release(*cuda);
	bump->release();
	floor->release();
	scene->release();
	return pass;
}

// Case 8: CPU AVBD cloth crumple and settle on flat ground (regression for persistent slow ground creep).
bool testCpuClothGroundCrumpleSettle(PxPhysics& physics, PxMaterial& mat,
	PxDefaultCpuDispatcher* disp, Errors& errors, bool sanitizer)
{
	const PxU32 err0 = errors.count;
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = PxSolverType::eAVBD;
	PxScene* scene = physics.createScene(desc);
	if (!scene) return false;

	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	// Static bump placed off-center to induce asymmetric folding as the cloth lands.
	PxRigidStatic* bump = PxCreateStatic(physics, PxTransform(PxVec3(0.55f, 0.22f, 0.10f)),
		PxSphereGeometry(0.22f), mat);
	scene->addActor(*bump);

	// Coexisting rigid D6 joint keeps CPU AVBD on the mixed solveLocalParticleBlock path.
	PxRigidDynamic* anchorBox = PxCreateDynamic(physics, PxTransform(PxVec3(-6.0f, 1.0f, 0.0f)),
		PxBoxGeometry(0.2f, 0.2f, 0.2f), mat, 1.0f);
	scene->addActor(*anchorBox);
	PxD6Joint* dummyJoint = PxD6JointCreate(physics, nullptr, PxTransform(PxVec3(-6.0f, 1.0f, 0.0f)),
		anchorBox, PxTransform(PxIdentity));

	const PxU32 gridN = 11u;
	const PxReal size = 2.0f;
	const PxReal step = size / PxReal(gridN - 1u);
	std::vector<PxVec3> verts;
	std::vector<PxU32> tris;
	verts.reserve(gridN * gridN);
	for (PxU32 iz = 0; iz < gridN; ++iz)
		for (PxU32 ix = 0; ix < gridN; ++ix)
			verts.push_back(PxVec3(-0.5f * size + step * ix, 0.0f, -0.5f * size + step * iz));
	for (PxU32 iz = 0; iz + 1u < gridN; ++iz)
	{
		for (PxU32 ix = 0; ix + 1u < gridN; ++ix)
		{
			const PxU32 i00 = iz * gridN + ix;
			const PxU32 i10 = i00 + 1u;
			const PxU32 i01 = i00 + gridN;
			const PxU32 i11 = i01 + 1u;
			tris.push_back(i00); tris.push_back(i01); tris.push_back(i10);
			tris.push_back(i10); tris.push_back(i01); tris.push_back(i11);
		}
	}

	PxTriangleMeshDesc md;
	md.points.count = PxU32(verts.size());
	md.points.stride = sizeof(PxVec3);
	md.points.data = verts.data();
	md.triangles.count = PxU32(tris.size() / 3u);
	md.triangles.stride = 3u * sizeof(PxU32);
	md.triangles.data = tris.data();

	PxCookingParams cp(physics.getTolerancesScale());
	cp.meshWeldTolerance = 0.001f;
	cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
	cp.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
	cp.midphaseDesc = PxMeshMidPhase::eBVH34;
	cp.buildGPUData = false;
	cp.buildTriangleAdjacencies = true;
	PxTriangleMesh* mesh = PxCreateTriangleMesh(cp, md, physics.getPhysicsInsertionCallback());

	const PxReal thickness = 0.015f;
	PxDeformableSurfaceMaterial* cMat = physics.createDeformableSurfaceMaterial(
		2.0e4f / thickness, 0.3f, 0.25f, thickness, 0.2f, 0.0f, 0.0f);
	PxDeformableSurface* cloth = physics.createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
	if (!mesh || !cMat || !cloth)
	{
		if (cloth) cloth->release();
		if (cMat) cMat->release();
		if (mesh) mesh->release();
		if (dummyJoint) dummyJoint->release();
		anchorBox->release();
		bump->release();
		floor->release();
		scene->release();
		return false;
	}

	PxDeformableSurfaceMaterial* mats[] = { cMat };
	PxShape* shape = physics.createShape(PxTriangleMeshGeometry(mesh), mats, 1, true,
		PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
	shape->setContactOffset(2.5f * thickness);
	shape->setRestOffset(thickness);
	cloth->attachShape(*shape);
	shape->release();

	// Drop the cloth tilted off-vertical onto the flat ground so it folds into a
	// multi-layer crumpled heap directly on the floor (no bump holding it up).
	const PxU32 nbVerts = mesh->getNbVertices();
	const PxVec3* cv = mesh->getVertices();
	const PxTransform clothPose(PxVec3(0.0f, 1.05f, 0.0f), PxQuat(1.15f, PxVec3(0.0f, 0.0f, 1.0f)));
	PxVec4* posBuf = cloth->getPositionInvMassBufferH();
	PxVec4* velBuf = cloth->getVelocityBufferH();
	PxVec4* restBuf = cloth->getRestPositionBufferH();
	const PxReal invMass = PxReal(nbVerts) / 200.0f;
	for (PxU32 k = 0; k < nbVerts; ++k)
	{
		const PxVec3 wp = clothPose.transform(cv[k]);
		posBuf[k] = PxVec4(wp, invMass);
		velBuf[k] = PxVec4(0.0f);
		restBuf[k] = PxVec4(wp, 0.0f);
	}
	cloth->setLinearDamping(0.2f);
	cloth->setSolverIterationCounts(8, 1);
	cloth->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	cloth->markDirty(PxDeformableSurfaceDataFlag::eALL);
	scene->addActor(*cloth);

	const PxReal dt = 1.0f / 60.0f;
	const int frames = sanitizer ? 6 : 600;
	bool ok = true;
	PxVec3 com420(0.0f), comEnd(0.0f);
	double maxY420 = 0.0, maxYEnd = 0.0, minYAll = 1e9;
	double endVMean = 0.0, endVMax = 0.0, tailPeakVMean = 0.0;
	PxU32 endGnd = 0u;

	for (int f = 0; f < frames; ++f)
	{
		ok &= stepScene(*scene, dt);
		const PxVec4* pCur = cloth->getPositionInvMassBufferH();
		const PxVec4* vCur = cloth->getVelocityBufferH();
		double fMaxY = -1e9, fVSum = 0.0, fVMax = 0.0;
		PxVec3 fCom(0.0f);
		PxU32 fGnd = 0u;
		for (PxU32 k = 0; k < nbVerts; ++k)
		{
			const PxVec3 p = pCur[k].getXYZ();
			const PxVec3 v = vCur[k].getXYZ();
			ok &= p.isFinite() && v.isFinite();
			minYAll = std::min(minYAll, double(p.y));
			fMaxY = std::max(fMaxY, double(p.y));
			fCom += p;
			const double spd = double(v.magnitude());
			fVSum += spd;
			fVMax = std::max(fVMax, spd);
			if (p.y < 0.15f) ++fGnd;
		}
		fCom /= PxReal(nbVerts);
		const double fVMean = fVSum / double(nbVerts);
		if (!sanitizer && ((f % 60) == 0 || f + 1 == frames))
			std::printf("  [CPU_CRUMPLE f=%3d] gnd=%u maxY=%.3f com=(%.4f,%.4f,%.4f) vMean=%.4f vMax=%.4f\n",
				f, fGnd, fMaxY, double(fCom.x), double(fCom.y), double(fCom.z), fVMean, fVMax);
		if (f == 420)
		{
			com420 = fCom;
			maxY420 = fMaxY;
		}
		if (f >= 480)
			tailPeakVMean = std::max(tailPeakVMean, fVMean);
		if (f + 1 == frames)
		{
			comEnd = fCom;
			maxYEnd = fMaxY;
			endVMean = fVMean;
			endVMax = fVMax;
			endGnd = fGnd;
		}
	}

	const double comDrift = sanitizer ? 0.0 : double((comEnd - com420).magnitude());
	const bool settled = sanitizer ? true
		: (endGnd >= 45u && minYAll > -0.02 && maxYEnd <= maxY420 + 0.015 &&
			comDrift < 0.005 && endVMean < 0.005 && endVMax < 0.08 && tailPeakVMean < 0.01);
	const bool pass = ok && (errors.count == err0) && settled;
	std::printf("[GPU_SOFT_RIGID] case=cpu_cloth_ground_crumple_settle gnd=%u minY=%.3f maxY420=%.3f maxYEnd=%.3f comDrift=%.5f endVMean=%.4f endVMax=%.4f tailPeakVMean=%.4f pass=%u\n",
		endGnd, minYAll, maxY420, maxYEnd, comDrift, endVMean, endVMax, tailPeakVMean, unsigned(pass));

	cloth->release();
	cMat->release();
	mesh->release();
	if (dummyJoint) dummyJoint->release();
	anchorBox->release();
	bump->release();
	floor->release();
	scene->release();
	return pass;
}

} // namespace

int main(int argc, char** argv)
{
	const bool sanitizer = (argc > 1 && std::strcmp(argv[1], "--sanitizer") == 0);
	const char* singleCase = (argc > 2 && std::strcmp(argv[1], "--case") == 0) ? argv[2] : nullptr;
	PxU32 rampIterations = 4u;
	PxReal rigidFriction = 0.4f, clothFriction = 0.35f;
	if (argc > 3)
	{
		if (!singleCase || std::strcmp(singleCase, "cloth_dynamic_box_slide") ||
			(argc != 5 && argc != 7) || std::strcmp(argv[3], "--iterations")) return 2;
		char* end = nullptr;
		const unsigned long n = std::strtoul(argv[4], &end, 10);
		if (*argv[4] < '0' || *argv[4] > '9' || *end || !n || n > 128) return 2;
		rampIterations = PxU32(n);
		// Only a standalone ramp may override both materials for a friction control.
		if (argc == 7)
		{
			if (std::strcmp(argv[5], "--friction")) return 2;
			const PxReal mu = std::strtof(argv[6], &end);
			if (end == argv[6] || *end || !PxIsFinite(mu) || mu < 0.f) return 2;
			rigidFriction = clothFriction = mu;
		}
	}

	Errors errors;
	PxDefaultAllocator alloc;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	if (!foundation) return 1;
	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, cudaDesc);
	if (!cuda || !cuda->contextIsValid())
	{
		std::fprintf(stderr, "CUDA context invalid\n");
		foundation->release();
		return 2;
	}
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
	if (!physics || !PxInitExtensions(*physics, nullptr))
		return 3;
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);
	PxMaterial* mat = physics->createMaterial(rigidFriction, rigidFriction, 0.0f);

	int passed = 0, total = 0;
	auto want = [&](const char* name) { return !singleCase || std::strcmp(singleCase, name) == 0; };
	auto runOne = [&](const char* name, bool res)
	{
		++total;
		if (res) ++passed;
		else std::fprintf(stderr, "FAIL: %s\n", name);
	};

	const int fFrames = sanitizer ? 4 : 60;
	if (want("cloth_dynamic_ball_drop"))
		runOne("cloth_dynamic_ball_drop", testClothDynamicBallDrop(*physics, *mat, disp, cuda, errors, fFrames));
	if (want("cloth_dynamic_box_slide"))
		runOne("cloth_dynamic_box_slide", testClothDynamicBoxSlide(*physics, *mat, disp, cuda, errors, fFrames,
			rampIterations, clothFriction));
	if (want("cloth_joint_pendulum"))
		runOne("cloth_joint_pendulum", testClothJointPendulum(*physics, *mat, disp, cuda, errors, fFrames));
	if (want("volume_dynamic_box_squish"))
		runOne("volume_dynamic_box_squish", testVolumeDynamicBoxSquish(*physics, *mat, disp, cuda, errors, fFrames));
	if (want("volume_dynamic_impact"))
		runOne("volume_dynamic_impact", testVolumeDynamicImpactMomentum(*physics, *mat, disp, cuda, errors, fFrames));
	if (want("volume_fail_closed_deep"))
		runOne("volume_fail_closed_deep", testVolumeFailClosedDeepOverlap(*physics, *mat, disp, cuda, errors));
	if (want("cloth_ground_crumple_settle"))
		runOne("cloth_ground_crumple_settle", testClothGroundCrumpleSettle(*physics, *mat, disp, cuda, errors, sanitizer));
	if (want("cpu_cloth_ground_crumple_settle"))
		runOne("cpu_cloth_ground_crumple_settle", testCpuClothGroundCrumpleSettle(*physics, *mat, disp, errors, sanitizer));

	std::printf("[GPU_SOFT_RIGID_SUMMARY] passed=%d total=%d\n", passed, total);

	mat->release();
	disp->release();
	PxCloseExtensions();
	physics->release();
	cuda->release();
	foundation->release();
	return (passed == total && errors.count == 0u) ? 0 : 1;
}
