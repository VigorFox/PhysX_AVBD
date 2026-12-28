// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#include "PxPhysicsAPI.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "cooking/PxCooking.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace physx;

namespace
{
struct Errors : PxDefaultErrorCallback
{
	std::atomic<unsigned> count{ 0 };
	void reportError(PxErrorCode::Enum code, const char* text, const char* file, int line) PX_OVERRIDE
	{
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
	desc.gpuDynamicsConfig.maxRigidContactCount = 256 * 1024;
	desc.gpuDynamicsConfig.maxRigidPatchCount = 64 * 1024;
	return desc;
}

bool stepScene(PxScene& scene, PxReal dt)
{
	scene.simulate(dt);
	PxU32 err = 0;
	return scene.fetchResults(true, &err) && err == 0u;
}

struct CurvedCloth
{
	PxTriangleMesh* mesh = NULL;
	PxDeformableSurfaceMaterial* mat = NULL;
	PxDeformableSurface* surface = NULL;
	PxVec4* pos = NULL;
	PxVec4* vel = NULL;
	PxVec4* rest = NULL;
	PxU32 nbVerts = 0;

	bool initCylinder(PxPhysics& physics, PxScene& scene, PxCudaContextManager& cuda,
		PxU32 nCirc, PxU32 nRows, PxReal radius, PxReal height, const PxTransform& xform,
		PxReal youngs, PxReal bending, PxReal elasticDamp, PxReal bendDamp, bool pinTopRing)
	{
		PxArray<PxVec3> verts;
		PxArray<PxU32> tris;
		verts.reserve(nCirc * nRows);
		tris.reserve(6u * nCirc * (nRows - 1u));
		for (PxU32 r = 0; r < nRows; ++r)
		{
			const PxReal y = (PxReal(r) / PxReal(nRows - 1u)) * height;
			for (PxU32 c = 0; c < nCirc; ++c)
			{
				const PxReal ang = (2.0f * PxPi * PxReal(c)) / PxReal(nCirc);
				verts.pushBack(PxVec3(radius * PxCos(ang), y, radius * PxSin(ang)));
			}
		}
		for (PxU32 r = 0; r + 1u < nRows; ++r)
		{
			for (PxU32 c = 0; c < nCirc; ++c)
			{
				const PxU32 c1 = (c + 1u) % nCirc;
				const PxU32 v00 = r * nCirc + c;
				const PxU32 v01 = r * nCirc + c1;
				const PxU32 v10 = (r + 1u) * nCirc + c;
				const PxU32 v11 = (r + 1u) * nCirc + c1;
				tris.pushBack(v00); tris.pushBack(v01); tris.pushBack(v10);
				tris.pushBack(v01); tris.pushBack(v11); tris.pushBack(v10);
			}
		}
		return buildMesh(physics, scene, cuda, verts, tris, xform, youngs, bending, elasticDamp, bendDamp,
			pinTopRing ? (nRows - 1u) * nCirc : PX_MAX_U32, nCirc * nRows);
	}

	bool initDome(PxPhysics& physics, PxScene& scene, PxCudaContextManager& cuda,
		PxU32 nGrid, PxReal span, PxReal bulge, const PxTransform& xform,
		PxReal youngs, PxReal bending, PxReal elasticDamp, PxReal bendDamp, bool pinCorners)
	{
		PxArray<PxVec3> verts;
		PxArray<PxU32> tris;
		verts.reserve(nGrid * nGrid);
		tris.reserve(6u * (nGrid - 1u) * (nGrid - 1u));
		for (PxU32 i = 0; i < nGrid; ++i)
		{
			const PxReal u = (PxReal(i) / PxReal(nGrid - 1u) - 0.5f) * 2.0f;
			for (PxU32 j = 0; j < nGrid; ++j)
			{
				const PxReal v = (PxReal(j) / PxReal(nGrid - 1u) - 0.5f) * 2.0f;
				const PxReal r2 = u * u + v * v;
				const PxReal y = bulge * PxMax(0.0f, 1.0f - 0.5f * r2);
				verts.pushBack(PxVec3(u * 0.5f * span, y, v * 0.5f * span));
			}
		}
		for (PxU32 i = 1u; i < nGrid; ++i)
		{
			for (PxU32 j = 1u; j < nGrid; ++j)
			{
				const PxU32 v00 = (i - 1u) * nGrid + (j - 1u);
				const PxU32 v10 = i * nGrid + (j - 1u);
				const PxU32 v01 = (i - 1u) * nGrid + j;
				const PxU32 v11 = i * nGrid + j;
				tris.pushBack(v00); tris.pushBack(v10); tris.pushBack(v01);
				tris.pushBack(v01); tris.pushBack(v10); tris.pushBack(v11);
			}
		}
		if (!buildMesh(physics, scene, cuda, verts, tris, xform, youngs, bending, elasticDamp, bendDamp, PX_MAX_U32, PX_MAX_U32))
			return false;
		if (pinCorners)
		{
			const PxU32 corners[4] = { 0u, nGrid - 1u, (nGrid - 1u) * nGrid, nGrid * nGrid - 1u };
			for (PxU32 k = 0; k < 4; ++k)
				pos[corners[k]].w = 0.0f;
			PxDeformableSurfaceExt::copyToDevice(*surface, PxDeformableSurfaceDataFlag::ePOSITION_INVMASS, nbVerts, pos, vel, rest);
		}
		return true;
	}

	bool buildMesh(PxPhysics& physics, PxScene& scene, PxCudaContextManager& cuda,
		const PxArray<PxVec3>& verts, const PxArray<PxU32>& tris, const PxTransform& xform,
		PxReal youngs, PxReal bending, PxReal elasticDamp, PxReal bendDamp,
		PxU32 pinStart, PxU32 pinEnd)
	{
		PxTriangleMeshDesc md;
		md.points.count = verts.size();
		md.points.stride = sizeof(PxVec3);
		md.points.data = verts.begin();
		md.triangles.count = tris.size() / 3u;
		md.triangles.stride = 3u * sizeof(PxU32);
		md.triangles.data = tris.begin();
		PxCookingParams cp(physics.getTolerancesScale());
		cp.meshWeldTolerance = 0.001f;
		cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
		cp.buildTriangleAdjacencies = false;
		cp.buildGPUData = true;
		mesh = PxCreateTriangleMesh(cp, md, physics.getPhysicsInsertionCallback());
		if (!mesh) return false;

		mat = physics.createDeformableSurfaceMaterial(youngs, 0.25f, 0.4f, 0.01f, bending, elasticDamp, bendDamp);
		if (!mat) return false;
		surface = physics.createDeformableSurface(cuda);
		if (!surface) return false;
		PxShape* shape = physics.createShape(PxTriangleMeshGeometry(mesh), &mat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
		if (!shape) return false;
		shape->setContactOffset(0.03f);
		shape->setRestOffset(0.01f);
		surface->attachShape(*shape);
		shape->release();

		surface->setSolverIterationCounts(4, 1);
		surface->setNbCollisionPairUpdatesPerTimestep(1);
		surface->setNbCollisionSubsteps(1);
		surface->setLinearDamping(0.0f);
		surface->setSelfCollisionFilterDistance(0.02f);
		surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);

		nbVerts = mesh->getNbVertices();
		pos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, cuda, nbVerts * 3u);
		if (!pos) return false;
		vel = pos + nbVerts;
		rest = pos + 2u * nbVerts;
		const PxVec3* cv = mesh->getVertices();
		for (PxU32 i = 0; i < nbVerts; ++i)
		{
			pos[i] = PxVec4(xform.transform(cv[i]), 1.0f);
			vel[i] = PxVec4(0.0f);
			rest[i] = PxVec4(cv[i], 0.0f);
		}
		PxDeformableSurfaceExt::distributeDensityToVertices(*surface, 100.0f, 0.01f, pos);
		if (pinStart < nbVerts)
		{
			for (PxU32 i = pinStart; i < PxMin(pinEnd, nbVerts); ++i)
				pos[i].w = 0.0f;
		}
		scene.addActor(*surface);
		PxDeformableSurfaceExt::copyToDevice(*surface, PxDeformableSurfaceDataFlag::eALL, nbVerts, pos, vel, rest);
		return true;
	}

	bool readback(PxCudaContextManager& cuda)
	{
		PxScopedCudaLock lock(cuda);
		PxCudaContext* ctx = cuda.getCudaContext();
		ctx->memcpyDtoH(pos, reinterpret_cast<CUdeviceptr>(surface->getPositionInvMassBufferD()), nbVerts * sizeof(PxVec4));
		ctx->memcpyDtoH(vel, reinterpret_cast<CUdeviceptr>(surface->getVelocityBufferD()), nbVerts * sizeof(PxVec4));
		ctx->streamSynchronize(0);
		return true;
	}

	void release(PxCudaContextManager& cuda)
	{
		if (surface) surface->release();
		if (mat) mat->release();
		if (mesh) mesh->release();
		if (pos) PX_EXT_PINNED_MEMORY_FREE(cuda, pos);
		surface = NULL; mat = NULL; mesh = NULL; pos = vel = rest = NULL;
	}
};

struct CubeVolume
{
	PxDeformableVolumeMesh* mesh = NULL;
	PxDeformableVolumeMaterial* mat = NULL;
	PxDeformableVolume* vol = NULL;
	PxVec4* pos = NULL;
	PxVec4* vel = NULL;
	PxVec4* col = NULL;
	PxVec4* rest = NULL;
	PxU32 nbVerts = 0;

	bool init(PxPhysics& physics, PxScene& scene, PxCudaContextManager& cuda,
		PxVec3 center, PxReal halfSide, PxReal youngs, PxReal elasticDamp, PxReal linDamp,
		PxReal initialStretchX, PxVec3 initVel)
	{
		PxArray<PxVec3> verts;
		PxArray<PxU32> tets;
		for (PxU32 ix = 0; ix < 2; ++ix)
			for (PxU32 iy = 0; iy < 2; ++iy)
				for (PxU32 iz = 0; iz < 2; ++iz)
					verts.pushBack(PxVec3(ix ? halfSide : -halfSide, iy ? halfSide : -halfSide, iz ? halfSide : -halfSide));
		const PxU32 t5[5][4] = { {0,6,3,5}, {0,1,3,5}, {0,2,6,3}, {0,4,5,6}, {7,5,3,6} };
		for (PxU32 t = 0; t < 5; ++t)
			for (PxU32 k = 0; k < 4; ++k) tets.pushBack(t5[t][k]);

		PxTetrahedronMeshDesc td;
		td.points.count = verts.size(); td.points.stride = sizeof(PxVec3); td.points.data = verts.begin();
		td.tetrahedrons.count = tets.size() / 4u; td.tetrahedrons.stride = 4u * sizeof(PxU32); td.tetrahedrons.data = tets.begin();
		PxCookingParams cp(physics.getTolerancesScale());
		cp.buildGPUData = true;
		mesh = PxCreateDeformableVolumeMesh(cp, td, td, PxDeformableVolumeSimulationDataDesc(), physics.getPhysicsInsertionCallback());
		if (!mesh) return false;

		mat = physics.createDeformableVolumeMaterial(youngs, 0.3f, 0.2f, elasticDamp);
		if (!mat) return false;
		mat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
		vol = physics.createDeformableVolume(cuda);
		if (!vol) return false;
		PxShape* shape = physics.createShape(PxTetrahedronMeshGeometry(mesh->getCollisionMesh()), &mat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
		if (!shape) return false;
		vol->attachShape(*shape);
		vol->attachSimulationMesh(*mesh->getSimulationMesh(), *mesh->getDeformableVolumeAuxData());
		shape->release();
		vol->setSolverIterationCounts(4, 1);
		vol->setLinearDamping(linDamp);
		vol->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);

		nbVerts = mesh->getSimulationMesh()->getNbVertices();
		PxDeformableVolumeExt::allocateAndInitializeHostMirror(*vol, &cuda, pos, vel, col, rest);
		PxDeformableVolumeExt::updateMass(*vol, 100.0f, 50.0f, pos);
		for (PxU32 i = 0; i < nbVerts; ++i)
		{
			PxVec3 p = pos[i].getXYZ();
			p.x *= initialStretchX;
			pos[i] = PxVec4(p + center, pos[i].w);
			vel[i] = PxVec4(initVel, pos[i].w);
		}
		PxDeformableVolumeExt::updateEmbeddedCollisionMesh(*vol, pos, col);
		PxDeformableVolumeExt::copyToDevice(*vol, PxDeformableVolumeDataFlag::eALL, pos, vel, col, rest);
		scene.addActor(*vol);
		return true;
	}

	bool readback(PxCudaContextManager& cuda)
	{
		PxScopedCudaLock lock(cuda);
		PxCudaContext* ctx = cuda.getCudaContext();
		ctx->memcpyDtoH(pos, reinterpret_cast<CUdeviceptr>(vol->getSimPositionInvMassBufferD()), nbVerts * sizeof(PxVec4));
		ctx->memcpyDtoH(vel, reinterpret_cast<CUdeviceptr>(vol->getSimVelocityBufferD()), nbVerts * sizeof(PxVec4));
		ctx->streamSynchronize(0);
		return true;
	}

	void release(PxCudaContextManager& cuda)
	{
		if (vol) vol->release();
		if (mat) mat->release();
		if (mesh) mesh->release();
		if (pos) PX_EXT_PINNED_MEMORY_FREE(cuda, pos);
		if (vel) PX_EXT_PINNED_MEMORY_FREE(cuda, vel);
		if (col) PX_EXT_PINNED_MEMORY_FREE(cuda, col);
		if (rest) PX_EXT_PINNED_MEMORY_FREE(cuda, rest);
		vol = NULL; mat = NULL; mesh = NULL; pos = vel = col = rest = NULL;
	}
};

// 1. 3D non-flat cylindrical garment sleeve draped onto a sphere + floor
bool test3DCylindricalCloth(PxPhysics& physics, PxMaterial& rmat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), rmat);
	PxRigidStatic* sphere = PxCreateStatic(physics, PxTransform(PxVec3(0.0f, 1.2f, 0.0f)), PxSphereGeometry(0.45f), rmat);
	scene->addActor(*floor);
	scene->addActor(*sphere);

	CurvedCloth cloth;
	bool ok = cloth.initCylinder(physics, *scene, *cuda, 20, 12, 0.55f, 1.2f,
		PxTransform(PxVec3(0.0f, 1.0f, 0.0f)), 5.0e4f, 0.05f, 0.02f, 0.01f, true);
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 90; ++f)
		ok &= stepScene(*scene, dt);
	ok &= cloth.readback(*cuda);

	bool finite = true;
	PxReal minY = 1e9f, maxR = 0.0f;
	for (PxU32 i = 0; i < cloth.nbVerts; ++i)
	{
		finite &= cloth.pos[i].isFinite() && cloth.vel[i].isFinite();
		minY = PxMin(minY, cloth.pos[i].y);
		maxR = PxMax(maxR, PxSqrt(cloth.pos[i].x * cloth.pos[i].x + cloth.pos[i].z * cloth.pos[i].z));
	}
	const bool pass = ok && finite && (errors.count.load() == err0) && (minY > 0.3f) && (maxR < 1.2f);
	std::printf("[P1_1A] case=3d_cylinder_cloth     minY=%.3f maxR=%.3f errs=%u pass=%u\n",
		minY, maxR, errors.count.load() - err0, unsigned(pass));

	cloth.release(*cuda);
	sphere->release();
	floor->release();
	scene->release();
	return pass;
}

// 2. 3D dome cloth: damped vs undamped energy dissipation & rigid-motion invariance
bool testClothMaterialDamping(PxPhysics& physics, PxMaterial& /*rmat*/, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	auto runDome = [&](PxReal eDamp, PxReal bDamp, double& endSpeedOut) -> bool
	{
		PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
		CurvedCloth cloth;
		bool ok = cloth.initDome(physics, *scene, *cuda, 11, 1.4f, 0.35f,
			PxTransform(PxVec3(0.0f, 3.0f, 0.0f)), 4.0e4f, 0.05f, eDamp, bDamp, true);
		const PxReal dt = 1.0f / 60.0f;
		for (int f = 0; ok && f < 120; ++f)
			ok &= stepScene(*scene, dt);
		ok &= cloth.readback(*cuda);
		double sumSq = 0.0;
		PxU32 freeN = 0;
		for (PxU32 i = 0; i < cloth.nbVerts; ++i)
		{
			ok &= cloth.pos[i].isFinite() && cloth.vel[i].isFinite();
			if (cloth.pos[i].w > 0.0f) { sumSq += cloth.vel[i].getXYZ().magnitudeSquared(); ++freeN; }
		}
		endSpeedOut = freeN ? std::sqrt(sumSq / double(freeN)) : 0.0;
		cloth.release(*cuda);
		scene->release();
		return ok;
	};

	double vUndamped = 0.0, vDamped = 0.0;
	bool ok = runDome(0.0f, 0.0f, vUndamped);
	ok &= runDome(0.15f, 0.05f, vDamped);

	// Zero-G rigid-flight check with damping: COM must drift at exact constant velocity
	PxScene* sceneG = physics.createScene(makeSceneDesc(physics, disp, cuda, PxVec3(0.0f)));
	CurvedCloth fly;
	ok &= fly.initDome(physics, *sceneG, *cuda, 7, 1.0f, 0.25f,
		PxTransform(PxVec3(0.0f, 3.0f, 0.0f)), 4.0e4f, 0.05f, 0.2f, 0.1f, false);
	const PxVec3 v0(1.5f, -0.5f, 0.8f);
	for (PxU32 i = 0; i < fly.nbVerts; ++i)
		fly.vel[i] = PxVec4(v0, fly.pos[i].w);
	PxDeformableSurfaceExt::copyToDevice(*fly.surface, PxDeformableSurfaceDataFlag::eVELOCITY, fly.nbVerts, fly.pos, fly.vel, fly.rest);
	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 60; ++f)
		ok &= stepScene(*sceneG, dt);
	ok &= fly.readback(*cuda);
	PxVec3 vAvg(0.0f);
	for (PxU32 i = 0; i < fly.nbVerts; ++i) vAvg += fly.vel[i].getXYZ();
	vAvg /= PxReal(fly.nbVerts);
	const PxReal rigidErr = (vAvg - v0).magnitude();
	fly.release(*cuda);
	sceneG->release();

	const bool pass = ok && (errors.count.load() == err0) && (vDamped < vUndamped * 0.75) && (rigidErr < 1.0e-3f);
	std::printf("[P1_1A] case=cloth_damping_3d      vUndamp=%.4f vDamp=%.4f rigidErr=%.2e errs=%u pass=%u\n",
		vUndamped, vDamped, rigidErr, errors.count.load() - err0, unsigned(pass));
	return pass;
}

// 3. GPU Volume elasticityDamping (rotation-invariant) + linearDamping
bool testVolumeDamping(PxPhysics& physics, PxMaterial& /*rmat*/, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	auto runVol = [&](PxReal eDamp, PxReal lDamp, PxReal stretchX, PxVec3 initV, int frames, double& vibRMS, double& comSpeed) -> bool
	{
		PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, PxVec3(0.0f)));
		CubeVolume vol;
		bool ok = vol.init(physics, *scene, *cuda, PxVec3(0.0f, 3.0f, 0.0f), 0.4f, 2.0e4f, eDamp, lDamp, stretchX, initV);
		const PxReal dt = 1.0f / 60.0f;
		for (int f = 0; ok && f < frames; ++f)
			ok &= stepScene(*scene, dt);
		ok &= vol.readback(*cuda);
		PxVec3 avgV(0.0f);
		for (PxU32 i = 0; i < vol.nbVerts; ++i)
		{
			ok &= vol.pos[i].isFinite() && vol.vel[i].isFinite();
			avgV += vol.vel[i].getXYZ();
		}
		avgV /= PxReal(vol.nbVerts);
		comSpeed = double(avgV.magnitude());
		double sq = 0.0;
		for (PxU32 i = 0; i < vol.nbVerts; ++i)
			sq += (vol.vel[i].getXYZ() - avgV).magnitudeSquared();
		vibRMS = std::sqrt(sq / double(vol.nbVerts));
		vol.release(*cuda);
		scene->release();
		return ok;
	};

	double vib0 = 0.0, com0 = 0.0, vibD = 0.0, comD = 0.0, vibL = 0.0, comL = 0.0;
	const PxVec3 vFly(2.0f, 0.0f, 0.0f);
	bool ok = runVol(0.0f, 0.0f, 1.25f, vFly, 15, vib0, com0);
	ok &= runVol(0.05f, 0.0f, 1.25f, vFly, 15, vibD, comD);
	ok &= runVol(0.0f, 1.0f, 1.0f, vFly, 90, vibL, comL);

	const bool pass = ok && (errors.count.load() == err0) &&
		(vibD < vib0 * 0.5) && (std::fabs(comD - 2.0) < 1.0e-3) &&
		(comL < 0.7 && comL > 0.2);
	std::printf("[P1_1A] case=volume_damping        vib0=%.4f vibD=%.4f comD=%.4f comL=%.4f errs=%u pass=%u\n",
		vib0, vibD, comD, comL, errors.count.load() - err0, unsigned(pass));
	return pass;
}

} // anonymous namespace

int main()
{
	PxDefaultAllocator alloc;
	Errors errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	if (!foundation) return 1;
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false, NULL);
	if (!physics) return 1;
	PxInitExtensions(*physics, NULL);

	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* cuda = PxCreateCudaContextManager(*foundation, cudaDesc);
	if (!cuda || !cuda->contextIsValid()) return 1;
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(2);
	PxMaterial* rmat = physics->createMaterial(0.5f, 0.5f, 0.0f);

	int passed = 0, total = 0;
	auto run = [&](bool r) { ++total; if (r) ++passed; };
	run(test3DCylindricalCloth(*physics, *rmat, disp, cuda, errors));
	run(testClothMaterialDamping(*physics, *rmat, disp, cuda, errors));
	run(testVolumeDamping(*physics, *rmat, disp, cuda, errors));

	std::printf("[P1_1_SUMMARY] passed=%d total=%d errors=%u\n", passed, total, errors.count.load());

	rmat->release();
	disp->release();
	cuda->release();
	PxCloseExtensions();
	physics->release();
	foundation->release();
	return (passed == total && errors.count.load() == 0u) ? 0 : 1;
}
