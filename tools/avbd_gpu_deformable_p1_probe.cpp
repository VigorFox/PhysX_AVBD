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

PxFilterFlags weldFilterShader(
	PxFilterObjectAttributes attributes0, PxFilterData filterData0,
	PxFilterObjectAttributes attributes1, PxFilterData filterData1,
	PxPairFlags& pairFlags, const void* constantBlock, PxU32 constantBlockSize)
{
	if (filterData0.word0 != 0u && filterData0.word0 == filterData1.word0)
		return PxFilterFlag::eSUPPRESS;
	return PxDefaultSimulationFilterShader(attributes0, filterData0, attributes1, filterData1, pairFlags, constantBlock, constantBlockSize);
}

PxSceneDesc makeSceneDesc(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	PxVec3 gravity = PxVec3(0.0f, -9.81f, 0.0f))
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = gravity;
	desc.cpuDispatcher = disp;
	desc.filterShader = weldFilterShader;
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
		PxReal initialStretchX, PxVec3 initVel, PxU32 div = 1)
	{
		PxArray<PxVec3> verts;
		PxArray<PxU32> tets;
		const PxU32 n = div + 1u;
		for (PxU32 z = 0; z < n; ++z)
			for (PxU32 y = 0; y < n; ++y)
				for (PxU32 x = 0; x < n; ++x)
					verts.pushBack(center + PxVec3(-halfSide, -halfSide, -halfSide) +
						PxVec3(PxReal(x), PxReal(y), PxReal(z)) * (2.0f * halfSide / PxReal(div)));
		for (PxU32 z = 0; z < div; ++z)
			for (PxU32 y = 0; y < div; ++y)
				for (PxU32 x = 0; x < div; ++x)
				{
					const PxU32 a = (z * n + y) * n + x;
					const PxU32 end = a + 1u + n + n * n;
					const PxU32 ring[7] = { 1u, 1u + n, n, n + n * n, n * n, 1u + n * n, 1u };
					for (PxU32 j = 0; j < 6u; ++j)
					{
						tets.pushBack(a);
						tets.pushBack(a + ring[j]);
						tets.pushBack(a + ring[j + 1u]);
						tets.pushBack(end);
					}
				}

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
		shape->setContactOffset(0.06f);
		shape->setRestOffset(0.0f);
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
			PxVec3 p = pos[i].getXYZ() - center;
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

// 4. Multiple simultaneous GPU cloths (flat + 3D cylinder + 3D dome) + dynamic spheres
bool testMultiClothCoexistence(PxPhysics& physics, PxMaterial& rmat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), rmat);
	scene->addActor(*floor);

	CurvedCloth dome0, dome1, cyl;
	bool ok = dome0.initDome(physics, *scene, *cuda, 9, 1.4f, 0.0f,
		PxTransform(PxVec3(-2.5f, 2.0f, 0.0f)), 4.0e4f, 0.04f, 0.02f, 0.01f, true);
	ok &= dome1.initDome(physics, *scene, *cuda, 9, 1.4f, 0.25f,
		PxTransform(PxVec3(0.0f, 2.0f, 0.0f)), 6.0e4f, 0.06f, 0.03f, 0.01f, true);
	ok &= cyl.initCylinder(physics, *scene, *cuda, 16, 10, 0.45f, 1.0f,
		PxTransform(PxVec3(2.5f, 1.2f, 0.0f)), 5.0e4f, 0.05f, 0.02f, 0.01f, true);

	PxRigidDynamic* ball0 = PxCreateDynamic(physics, PxTransform(PxVec3(-2.5f, 2.7f, 0.0f)), PxSphereGeometry(0.25f), rmat, 1.0f);
	PxRigidDynamic* ball1 = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 2.9f, 0.0f)), PxSphereGeometry(0.25f), rmat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*ball0, 2.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*ball1, 2.0f);
	scene->addActor(*ball0);
	scene->addActor(*ball1);

	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 90; ++f)
		ok &= stepScene(*scene, dt);
	ok &= dome0.readback(*cuda) && dome1.readback(*cuda) && cyl.readback(*cuda);

	const PxReal y0 = ball0->getGlobalPose().p.y;
	const PxReal y1 = ball1->getGlobalPose().p.y;
	bool finite = ball0->getGlobalPose().isFinite() && ball1->getGlobalPose().isFinite();
	for (PxU32 i = 0; i < dome0.nbVerts; ++i) finite &= dome0.pos[i].isFinite();
	for (PxU32 i = 0; i < dome1.nbVerts; ++i) finite &= dome1.pos[i].isFinite();
	for (PxU32 i = 0; i < cyl.nbVerts; ++i) finite &= cyl.pos[i].isFinite();

	// Both spheres must be caught above the floor by their respective cloth trampolines
	const bool pass = ok && finite && (errors.count.load() == err0) && (y0 > 0.8f && y0 < 2.5f) && (y1 > 0.8f && y1 < 2.6f);
	std::printf("[P1_1B] case=multi_cloth_coexist   y0=%.3f y1=%.3f errs=%u pass=%u\n",
		y0, y1, errors.count.load() - err0, unsigned(pass));

	ball0->release(); ball1->release();
	dome0.release(*cuda); dome1.release(*cuda); cyl.release(*cuda);
	floor->release();
	scene->release();
	return pass;
}

// 5. Multiple simultaneous GPU Neo-Hookean volumes + dynamic boxes
bool testMultiVolumeCoexistence(PxPhysics& physics, PxMaterial& rmat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), rmat);
	scene->addActor(*floor);

	CubeVolume v0, v1, v2;
	bool ok = v0.init(physics, *scene, *cuda, PxVec3(-3.0f, 0.50f, 0.0f), 0.5f, 2.5e4f, 0.03f, 0.0f, 1.0f, PxVec3(0.0f), 2);
	ok &= v1.init(physics, *scene, *cuda, PxVec3(0.0f, 0.50f, 0.0f), 0.5f, 6.0e4f, 0.05f, 0.1f, 1.0f, PxVec3(0.0f), 2);
	ok &= v2.init(physics, *scene, *cuda, PxVec3(3.0f, 0.50f, 0.0f), 0.5f, 2.0e4f, 0.02f, 0.0f, 1.0f, PxVec3(0.0f), 2);

	PxRigidDynamic* box0 = PxCreateDynamic(physics, PxTransform(PxVec3(-3.0f, 1.25f, 0.0f)), PxBoxGeometry(0.4f, 0.2f, 0.4f), rmat, 1.0f);
	PxRigidDynamic* box1 = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 1.25f, 0.0f)), PxBoxGeometry(0.4f, 0.2f, 0.4f), rmat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*box0, 40.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*box1, 40.0f);
	scene->addActor(*box0);
	scene->addActor(*box1);

	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 90; ++f)
		ok &= stepScene(*scene, dt);
	ok &= v0.readback(*cuda) && v1.readback(*cuda) && v2.readback(*cuda);

	const PxVec3 p0 = box0->getGlobalPose().p;
	const PxVec3 p1 = box1->getGlobalPose().p;
	const PxReal by0 = p0.y;
	const PxReal by1 = p1.y;
	PxReal v0MaxY = -1e9f, v1MaxY = -1e9f;
	bool finite = box0->getGlobalPose().isFinite() && box1->getGlobalPose().isFinite();
	for (PxU32 i = 0; i < v0.nbVerts; ++i)
	{
		finite &= v0.pos[i].isFinite() && v1.pos[i].isFinite() && v2.pos[i].isFinite();
		v0MaxY = PxMax(v0MaxY, v0.pos[i].y);
		v1MaxY = PxMax(v1MaxY, v1.pos[i].y);
	}
	// Stiffer volume v1 (6e4) should hold box1 higher than softer v0 (2.5e4), both clearly above floor!
	const bool pass = ok && finite && (errors.count.load() == err0) && (by0 > 0.7f && by0 < 1.35f) && (by1 > by0 && by1 < 1.35f);
	std::printf("[P1_1B] case=multi_volume_coexist  by0=%.3f by1=%.3f vMaxY=(%.3f,%.3f) errs=%u pass=%u\n",
		by0, by1, v0MaxY, v1MaxY, errors.count.load() - err0, unsigned(pass));

	box0->release(); box1->release();
	v0.release(*cuda); v1.release(*cuda); v2.release(*cuda);
	floor->release();
	scene->release();
	return pass;
}

// 6. Mixed Cloth + Volume coexistence in the SAME scene + mid-sim actor remove/add lifecycle
bool testMixedClothVolumeAndLifecycle(PxPhysics& physics, PxMaterial& rmat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), rmat);
	scene->addActor(*floor);

	CurvedCloth clothA, clothB;
	CubeVolume volA, volB;
	bool ok = clothA.initDome(physics, *scene, *cuda, 9, 1.4f, 0.15f,
		PxTransform(PxVec3(-2.0f, 1.8f, 0.0f)), 4.0e4f, 0.04f, 0.02f, 0.01f, true);
	ok &= volA.init(physics, *scene, *cuda, PxVec3(2.0f, 0.6f, 0.0f), 0.45f, 2.5e4f, 0.02f, 0.0f, 1.0f, PxVec3(0.0f));

	PxRigidDynamic* ball = PxCreateDynamic(physics, PxTransform(PxVec3(-2.0f, 2.5f, 0.0f)), PxSphereGeometry(0.22f), rmat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*ball, 2.0f);
	scene->addActor(*ball);

	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 40; ++f)
		ok &= stepScene(*scene, dt);

	// Mid-simulation: add a second cloth and a second volume, then remove the first volume!
	ok &= clothB.initCylinder(physics, *scene, *cuda, 14, 8, 0.4f, 0.9f,
		PxTransform(PxVec3(0.0f, 1.4f, 2.5f)), 5.0e4f, 0.04f, 0.02f, 0.01f, true);
	ok &= volB.init(physics, *scene, *cuda, PxVec3(4.5f, 0.6f, 0.0f), 0.45f, 3.0e4f, 0.02f, 0.0f, 1.0f, PxVec3(0.0f));
	for (int f = 0; ok && f < 25; ++f)
		ok &= stepScene(*scene, dt);

	// Remove volA mid-sim and verify remaining actors step cleanly without leaks or crashes
	scene->removeActor(*volA.vol);
	volA.release(*cuda);
	for (int f = 0; ok && f < 25; ++f)
		ok &= stepScene(*scene, dt);

	ok &= clothA.readback(*cuda) && clothB.readback(*cuda) && volB.readback(*cuda);
	bool finite = ball->getGlobalPose().isFinite();
	for (PxU32 i = 0; i < clothA.nbVerts; ++i) finite &= clothA.pos[i].isFinite();
	for (PxU32 i = 0; i < clothB.nbVerts; ++i) finite &= clothB.pos[i].isFinite();
	for (PxU32 i = 0; i < volB.nbVerts; ++i) finite &= volB.pos[i].isFinite();
	const PxReal by = ball->getGlobalPose().p.y;
	const bool pass = ok && finite && (errors.count.load() == err0) && (by > 0.7f && by < 2.3f);
	std::printf("[P1_1B] case=mixed_cloth_vol_life  ballY=%.3f errs=%u pass=%u\n",
		by, errors.count.load() - err0, unsigned(pass));

	ball->release();
	clothA.release(*cuda); clothB.release(*cuda); volB.release(*cuda);
	floor->release();
	scene->release();
	return pass;
}

// 7. Rigid-Cloth two-way PxDeformableAttachment (dynamic rigid body dragging & coupled with cloth)
bool testAttachRigidCloth(PxPhysics& physics, PxMaterial& rmat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, PxVec3(0.0f, -9.81f, 0.0f)));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), rmat);
	scene->addActor(*floor);

	// Dynamic bar suspended by a D6 spherical/hinge joint on the left, swinging under gravity + cloth weight
	PxRigidDynamic* bar = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 2.5f, 0.0f)),
		PxBoxGeometry(0.6f, 0.08f, 0.08f), rmat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*bar, 4.0f);
	bar->setLinearVelocity(PxVec3(0.0f, 0.0f, 2.0f));
	scene->addActor(*bar);
	PxD6Joint* hinge = PxD6JointCreate(physics, NULL, PxTransform(PxVec3(0.0f, 3.3f, 0.0f)),
		bar, PxTransform(PxVec3(0.0f, 0.8f, 0.0f)));
	hinge->setMotion(PxD6Axis::eTWIST, PxD6Motion::eFREE);
	hinge->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
	hinge->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);

	// Hanging flat cloth (unpinned: held ONLY by PxDeformableAttachment to the dynamic bar!)
	CurvedCloth cape;
	bool ok = cape.initDome(physics, *scene, *cuda, 9, 1.0f, 0.0f,
		PxTransform(PxVec3(0.0f, 2.5f, 0.5f)), 5.0e4f, 0.05f, 0.02f, 0.01f, false);
	// Suppress rigid-cloth contact between the welded bar and cape (standard PhysX pattern)
	{
		PxShape* barShape = NULL;
		bar->getShapes(&barShape, 1);
		if (barShape) barShape->setSimulationFilterData(PxFilterData(1u, 0u, 0u, 0u));
		if (cape.surface->getShape()) cape.surface->getShape()->setSimulationFilterData(PxFilterData(1u, 0u, 0u, 0u));
	}

	// Attach the row of vertices along z = 0 (iz == 0, ix = 0..8) to the dynamic bar
	PxArray<PxU32> clothVerts;
	PxArray<PxVec4> rigidCoords;
	const PxU32 N = 9u;
	for (PxU32 i = 0; i < cape.nbVerts; ++i)
	{
		if (PxAbs(cape.pos[i].z - 0.0f) < 0.02f)
		{
			clothVerts.pushBack(i);
			const PxVec3 localP = bar->getGlobalPose().transformInv(cape.pos[i].getXYZ());
			rigidCoords.pushBack(PxVec4(localP, 0.0f));
		}
	}
	PxDeformableAttachmentData attData;
	attData.actor[0] = bar;
	attData.type[0] = PxDeformableAttachmentTargetType::eRIGID;
	attData.coords[0].data = rigidCoords.begin();
	attData.coords[0].count = rigidCoords.size();
	attData.actor[1] = cape.surface;
	attData.type[1] = PxDeformableAttachmentTargetType::eVERTEX;
	attData.indices[1].data = clothVerts.begin();
	attData.indices[1].count = clothVerts.size();
	PxDeformableAttachment* att = physics.createDeformableAttachment(attData);
	ok &= (att != NULL && clothVerts.size() == N);

	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 90; ++f)
		ok &= stepScene(*scene, dt);
	ok &= cape.readback(*cuda);

	PxReal maxAttachErr = 0.0f, minClothY = 1e9f;
	const PxTransform barPose = bar->getGlobalPose();
	bool finite = barPose.isFinite();
	for (PxU32 i = 0; i < cape.nbVerts; ++i)
	{
		finite &= cape.pos[i].isFinite();
		minClothY = PxMin(minClothY, cape.pos[i].y);
	}
	for (PxU32 k = 0; k < clothVerts.size(); ++k)
	{
		const PxVec3 targetW = barPose.transform(rigidCoords[k].getXYZ());
		const PxVec3 actualW = cape.pos[clothVerts[k]].getXYZ();
		maxAttachErr = PxMax(maxAttachErr, (actualW - targetW).magnitude());
	}
	const bool pass = ok && finite && (errors.count.load() == err0) && (maxAttachErr < 0.02f) && (minClothY > 1.0f);
	std::printf("[P1_1C] case=attach_rigid_cloth    attErr=%.4f minY=%.3f barZ=%.3f errs=%u pass=%u\n",
		maxAttachErr, minClothY, barPose.p.z, errors.count.load() - err0, unsigned(pass));

	if (att) att->release();
	hinge->release();
	bar->release();
	cape.release(*cuda);
	floor->release();
	scene->release();
	return pass;
}

// 8. Rigid-Volume two-way PxDeformableAttachment (zero-G momentum conservation + tight weld)
bool testAttachRigidVolume(PxPhysics& physics, PxMaterial& rmat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	// Zero-G two-body test: dynamic rigid block (20 kg, vx=+2.0) attached to Neo-Hookean cube (~12.5 kg, vx=0)
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda, PxVec3(0.0f)));

	CubeVolume vol;
	bool ok = vol.init(physics, *scene, *cuda, PxVec3(0.0f, 2.0f, 0.0f), 0.25f, 4.0e4f, 0.03f, 0.0f, 1.0f, PxVec3(0.0f), 1);

	PxRigidDynamic* block = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 2.45f, 0.0f)),
		PxBoxGeometry(0.25f, 0.2f, 0.25f), rmat, 1.0f);
	PxRigidBodyExt::setMassAndUpdateInertia(*block, 20.0f);
	block->setLinearVelocity(PxVec3(2.0f, 0.0f, 0.0f));
	scene->addActor(*block);

	// Attach all 4 top vertices of the soft cube to the bottom face of the dynamic rigid block
	PxArray<PxU32> volVerts;
	PxArray<PxVec4> rigidCoords;
	PxReal volMass = 0.0f;
	for (PxU32 i = 0; i < vol.nbVerts; ++i)
	{
		if (vol.pos[i].w > 0.0f) volMass += 1.0f / vol.pos[i].w;
		if (vol.pos[i].y > 2.2f)
		{
			volVerts.pushBack(i);
			const PxVec3 lp = block->getGlobalPose().transformInv(vol.pos[i].getXYZ());
			rigidCoords.pushBack(PxVec4(lp, 0.0f));
		}
	}
	PxDeformableAttachmentData attData;
	attData.actor[0] = block;
	attData.type[0] = PxDeformableAttachmentTargetType::eRIGID;
	attData.coords[0].data = rigidCoords.begin();
	attData.coords[0].count = rigidCoords.size();
	attData.actor[1] = vol.vol;
	attData.type[1] = PxDeformableAttachmentTargetType::eVERTEX;
	attData.indices[1].data = volVerts.begin();
	attData.indices[1].count = volVerts.size();
	PxDeformableAttachment* att = physics.createDeformableAttachment(attData);
	ok &= (att != NULL && volVerts.size() == 4u);

	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 60; ++f)
		ok &= stepScene(*scene, dt);
	ok &= vol.readback(*cuda);

	const PxTransform bp = block->getGlobalPose();
	const PxVec3 bv = block->getLinearVelocity();
	bool finite = bp.isFinite() && bv.isFinite();
	PxReal maxAttachErr = 0.0f;
	PxReal volAvgVx = 0.0f;
	for (PxU32 i = 0; i < vol.nbVerts; ++i)
	{
		finite &= vol.pos[i].isFinite() && vol.vel[i].isFinite();
		volAvgVx += vol.vel[i].x;
	}
	volAvgVx /= PxReal(vol.nbVerts);
	for (PxU32 k = 0; k < volVerts.size(); ++k)
	{
		const PxVec3 targetW = bp.transform(rigidCoords[k].getXYZ());
		maxAttachErr = PxMax(maxAttachErr, (vol.pos[volVerts[k]].getXYZ() - targetW).magnitude());
	}
	// Expected shared COM vx = (20 * 2.0) / (20 + volMass)
	const PxReal expectedVx = (20.0f * 2.0f) / (20.0f + volMass);
	// Block must decelerate from 2.0 toward expectedVx and drag volume along!
	const bool pass = ok && finite && (errors.count.load() == err0) &&
		(maxAttachErr < 0.015f) && (bv.x < 1.85f && bv.x > 0.8f) && (volAvgVx > 0.8f) &&
		(PxAbs(bv.x - expectedVx) < 0.25f);
	std::printf("[P1_1C] case=attach_rigid_volume   attErr=%.4f bVx=%.3f vVx=%.3f expVx=%.3f errs=%u pass=%u\n",
		maxAttachErr, bv.x, volAvgVx, expectedVx, errors.count.load() - err0, unsigned(pass));

	if (att) att->release();
	block->release();
	vol.release(*cuda);
	scene->release();
	return pass;
}

// 9. FEM-FEM PxDeformableAttachment: Cloth-Cloth, Cloth-Volume, and Volume-Volume + World-Volume
bool testAttachFemFem(PxPhysics& physics, PxMaterial& rmat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors)
{
	const unsigned err0 = errors.count.load();
	PxScene* scene = physics.createScene(makeSceneDesc(physics, disp, cuda));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), rmat);
	scene->addActor(*floor);

	// Part A: Cloth-Cloth stitch (panelA pinned at 4 corners? No: left edge pinned; panelB unpinned, stitched to panelA's right edge!)
	CurvedCloth panelA, panelB;
	bool ok = panelA.initDome(physics, *scene, *cuda, 7, 1.0f, 0.0f,
		PxTransform(PxVec3(-3.0f, 3.0f, 0.0f)), 5.0e4f, 0.05f, 0.03f, 0.01f, true);
	ok &= panelB.initDome(physics, *scene, *cuda, 7, 1.0f, 0.0f,
		PxTransform(PxVec3(-2.0f, 3.0f, 0.0f)), 5.0e4f, 0.05f, 0.03f, 0.01f, false);

	// Helper: find triangle + barycentric containing a vertex index on a triangle mesh
	auto findTriForVert = [](const PxTriangleMesh& tm, PxU32 vIdx, PxU32& outTri, PxVec4& outBary) -> bool
	{
		const PxU32 nTri = tm.getNbTriangles();
		const bool is16 = tm.getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
		const PxU16* t16 = reinterpret_cast<const PxU16*>(tm.getTriangles());
		const PxU32* t32 = reinterpret_cast<const PxU32*>(tm.getTriangles());
		for (PxU32 t = 0; t < nTri; ++t)
		{
			const PxU32 v[3] = {
				is16 ? t16[3 * t] : t32[3 * t],
				is16 ? t16[3 * t + 1] : t32[3 * t + 1],
				is16 ? t16[3 * t + 2] : t32[3 * t + 2]
			};
			for (PxU32 k = 0; k < 3; ++k)
			{
				if (v[k] == vIdx)
				{
					outTri = t;
					outBary = PxVec4(k == 0 ? 1.f : 0.f, k == 1 ? 1.f : 0.f, k == 2 ? 1.f : 0.f, 0.f);
					return true;
				}
			}
		}
		return false;
	};
	auto findTetForVert = [](const PxTetrahedronMesh& tm, PxU32 vIdx, PxU32& outTet, PxVec4& outBary) -> bool
	{
		const PxU32 nTet = tm.getNbTetrahedrons();
		const bool is16 = tm.getTetrahedronMeshFlags().isSet(PxTetrahedronMeshFlag::e16_BIT_INDICES);
		const PxU16* t16 = reinterpret_cast<const PxU16*>(tm.getTetrahedrons());
		const PxU32* t32 = reinterpret_cast<const PxU32*>(tm.getTetrahedrons());
		for (PxU32 t = 0; t < nTet; ++t)
		{
			const PxU32 v[4] = {
				is16 ? t16[4 * t] : t32[4 * t],
				is16 ? t16[4 * t + 1] : t32[4 * t + 1],
				is16 ? t16[4 * t + 2] : t32[4 * t + 2],
				is16 ? t16[4 * t + 3] : t32[4 * t + 3]
			};
			for (PxU32 k = 0; k < 4; ++k)
			{
				if (v[k] == vIdx)
				{
					outTet = t;
					outBary = PxVec4(k == 0 ? 1.f : 0.f, k == 1 ? 1.f : 0.f, k == 2 ? 1.f : 0.f, k == 3 ? 1.f : 0.f);
					return true;
				}
			}
		}
		return false;
	};

	PxArray<PxU32> ccTriA, ccTriB, ccVertA, ccVertB;
	PxArray<PxVec4> ccBaryA, ccBaryB;
	for (PxU32 i = 0; i < panelA.nbVerts; ++i)
	{
		if (PxAbs(panelA.pos[i].x - (-2.5f)) < 0.02f)
		{
			for (PxU32 j = 0; j < panelB.nbVerts; ++j)
			{
				if ((panelA.pos[i].getXYZ() - panelB.pos[j].getXYZ()).magnitude() < 0.02f)
				{
					PxU32 tA = 0, tB = 0; PxVec4 bA, bB;
					if (findTriForVert(*panelA.mesh, i, tA, bA) && findTriForVert(*panelB.mesh, j, tB, bB))
					{
						ccTriA.pushBack(tA); ccBaryA.pushBack(bA); ccVertA.pushBack(i);
						ccTriB.pushBack(tB); ccBaryB.pushBack(bB); ccVertB.pushBack(j);
					}
				}
			}
		}
	}
	PxDeformableAttachmentData ccData;
	ccData.actor[0] = panelA.surface; ccData.type[0] = PxDeformableAttachmentTargetType::eTRIANGLE;
	ccData.indices[0].data = ccTriA.begin(); ccData.indices[0].count = ccTriA.size();
	ccData.coords[0].data = ccBaryA.begin(); ccData.coords[0].count = ccBaryA.size();
	ccData.actor[1] = panelB.surface; ccData.type[1] = PxDeformableAttachmentTargetType::eTRIANGLE;
	ccData.indices[1].data = ccTriB.begin(); ccData.indices[1].count = ccTriB.size();
	ccData.coords[1].data = ccBaryB.begin(); ccData.coords[1].count = ccBaryB.size();
	PxDeformableAttachment* attCC = physics.createDeformableAttachment(ccData);
	ok &= (attCC != NULL && ccTriA.size() == 7u);

	// Part B: Cloth-Volume stitch (pinned 9x9 cloth canopy -> dx=0.125 hits +/-0.25 exactly + soft cube hanging underneath!)
	CurvedCloth canopy;
	CubeVolume hangVol;
	ok &= canopy.initDome(physics, *scene, *cuda, 9, 1.0f, 0.0f,
		PxTransform(PxVec3(0.0f, 3.0f, 0.0f)), 6.0e4f, 0.05f, 0.03f, 0.01f, true);
	ok &= hangVol.init(physics, *scene, *cuda, PxVec3(0.0f, 2.75f, 0.0f), 0.25f, 4.0e4f, 0.03f, 0.0f, 1.0f, PxVec3(0.0f), 1);
	if (canopy.surface->getShape()) canopy.surface->getShape()->setSimulationFilterData(PxFilterData(2u, 0u, 0u, 0u));
	if (hangVol.vol->getShape()) hangVol.vol->getShape()->setSimulationFilterData(PxFilterData(2u, 0u, 0u, 0u));

	PxArray<PxU32> cvTri, cvTet, cvVertC, cvVertV;
	PxArray<PxVec4> cvBaryC, cvBaryV;
	for (PxU32 j = 0; j < hangVol.nbVerts; ++j)
	{
		if (hangVol.pos[j].y > 2.95f)
		{
			PxU32 bestC = 0; PxReal bestD = 1e9f;
			for (PxU32 i = 0; i < canopy.nbVerts; ++i)
			{
				const PxReal d = (canopy.pos[i].getXYZ() - hangVol.pos[j].getXYZ()).magnitude();
				if (d < bestD) { bestD = d; bestC = i; }
			}
			PxU32 tC = 0, tV = 0; PxVec4 bC, bV;
			if (findTriForVert(*canopy.mesh, bestC, tC, bC) && findTetForVert(*hangVol.mesh->getSimulationMesh(), j, tV, bV))
			{
				cvTri.pushBack(tC); cvBaryC.pushBack(bC); cvVertC.pushBack(bestC);
				cvTet.pushBack(tV); cvBaryV.pushBack(bV); cvVertV.pushBack(j);
			}
		}
	}
	PxDeformableAttachmentData cvData;
	cvData.actor[0] = canopy.surface; cvData.type[0] = PxDeformableAttachmentTargetType::eTRIANGLE;
	cvData.indices[0].data = cvTri.begin(); cvData.indices[0].count = cvTri.size();
	cvData.coords[0].data = cvBaryC.begin(); cvData.coords[0].count = cvBaryC.size();
	cvData.actor[1] = hangVol.vol; cvData.type[1] = PxDeformableAttachmentTargetType::eTETRAHEDRON;
	cvData.indices[1].data = cvTet.begin(); cvData.indices[1].count = cvTet.size();
	cvData.coords[1].data = cvBaryV.begin(); cvData.coords[1].count = cvBaryV.size();
	PxDeformableAttachment* attCV = physics.createDeformableAttachment(cvData);
	ok &= (attCV != NULL && cvTri.size() == 4u);

	// Part C: World-Volume + Volume-Volume weld (top cube anchored to world, bottom cube hanging from top cube!)
	CubeVolume volTop, volBot;
	ok &= volTop.init(physics, *scene, *cuda, PxVec3(3.0f, 3.0f, 0.0f), 0.25f, 4.0e4f, 0.03f, 0.0f, 1.0f, PxVec3(0.0f), 1);
	ok &= volBot.init(physics, *scene, *cuda, PxVec3(3.0f, 2.5f, 0.0f), 0.25f, 4.0e4f, 0.03f, 0.0f, 1.0f, PxVec3(0.0f), 1);
	if (volTop.vol->getShape()) volTop.vol->getShape()->setSimulationFilterData(PxFilterData(3u, 0u, 0u, 0u));
	if (volBot.vol->getShape()) volBot.vol->getShape()->setSimulationFilterData(PxFilterData(3u, 0u, 0u, 0u));

	PxArray<PxU32> wvVerts;
	PxArray<PxVec4> wvCoords;
	for (PxU32 i = 0; i < volTop.nbVerts; ++i)
	{
		if (volTop.pos[i].y > 3.2f)
		{
			wvVerts.pushBack(i);
			wvCoords.pushBack(PxVec4(volTop.pos[i].getXYZ(), 0.0f));
		}
	}
	PxDeformableAttachmentData wvData;
	wvData.actor[0] = NULL; wvData.type[0] = PxDeformableAttachmentTargetType::eWORLD;
	wvData.coords[0].data = wvCoords.begin(); wvData.coords[0].count = wvCoords.size();
	wvData.actor[1] = volTop.vol; wvData.type[1] = PxDeformableAttachmentTargetType::eVERTEX;
	wvData.indices[1].data = wvVerts.begin(); wvData.indices[1].count = wvVerts.size();
	PxDeformableAttachment* attWV = physics.createDeformableAttachment(wvData);
	ok &= (attWV != NULL && wvVerts.size() == 4u);

	PxArray<PxU32> vvTet0, vvTet1, vvV0, vvV1;
	PxArray<PxVec4> vvB0, vvB1;
	for (PxU32 i = 0; i < volTop.nbVerts; ++i)
	{
		if (volTop.pos[i].y < 2.8f)
		{
			for (PxU32 j = 0; j < volBot.nbVerts; ++j)
			{
				if ((volTop.pos[i].getXYZ() - volBot.pos[j].getXYZ()).magnitude() < 0.02f)
				{
					PxU32 t0 = 0, t1 = 0; PxVec4 b0, b1;
					if (findTetForVert(*volTop.mesh->getSimulationMesh(), i, t0, b0) &&
						findTetForVert(*volBot.mesh->getSimulationMesh(), j, t1, b1))
					{
						vvTet0.pushBack(t0); vvB0.pushBack(b0); vvV0.pushBack(i);
						vvTet1.pushBack(t1); vvB1.pushBack(b1); vvV1.pushBack(j);
					}
				}
			}
		}
	}
	PxDeformableAttachmentData vvData;
	vvData.actor[0] = volTop.vol; vvData.type[0] = PxDeformableAttachmentTargetType::eTETRAHEDRON;
	vvData.indices[0].data = vvTet0.begin(); vvData.indices[0].count = vvTet0.size();
	vvData.coords[0].data = vvB0.begin(); vvData.coords[0].count = vvB0.size();
	vvData.actor[1] = volBot.vol; vvData.type[1] = PxDeformableAttachmentTargetType::eTETRAHEDRON;
	vvData.indices[1].data = vvTet1.begin(); vvData.indices[1].count = vvTet1.size();
	vvData.coords[1].data = vvB1.begin(); vvData.coords[1].count = vvB1.size();
	PxDeformableAttachment* attVV = physics.createDeformableAttachment(vvData);
	ok &= (attVV != NULL && vvTet0.size() == 4u);

	const PxReal dt = 1.0f / 60.0f;
	for (int f = 0; ok && f < 90; ++f)
		ok &= stepScene(*scene, dt);
	ok &= panelA.readback(*cuda) && panelB.readback(*cuda) && canopy.readback(*cuda) &&
		hangVol.readback(*cuda) && volTop.readback(*cuda) && volBot.readback(*cuda);

	PxReal errCC = 0.0f, errCV = 0.0f, errVV = 0.0f;
	for (PxU32 k = 0; k < ccVertA.size(); ++k)
		errCC = PxMax(errCC, (panelA.pos[ccVertA[k]].getXYZ() - panelB.pos[ccVertB[k]].getXYZ()).magnitude());
	for (PxU32 k = 0; k < cvVertC.size(); ++k)
		errCV = PxMax(errCV, (canopy.pos[cvVertC[k]].getXYZ() - hangVol.pos[cvVertV[k]].getXYZ()).magnitude());
	for (PxU32 k = 0; k < vvV0.size(); ++k)
		errVV = PxMax(errVV, (volTop.pos[vvV0[k]].getXYZ() - volBot.pos[vvV1[k]].getXYZ()).magnitude());

	PxReal minPanelBY = 1e9f, minHangVolY = 1e9f, minVolBotY = 1e9f;
	bool finite = true;
	for (PxU32 i = 0; i < panelB.nbVerts; ++i) { finite &= panelB.pos[i].isFinite(); minPanelBY = PxMin(minPanelBY, panelB.pos[i].y); }
	for (PxU32 i = 0; i < hangVol.nbVerts; ++i) { finite &= hangVol.pos[i].isFinite(); minHangVolY = PxMin(minHangVolY, hangVol.pos[i].y); }
	for (PxU32 i = 0; i < volBot.nbVerts; ++i) { finite &= volBot.pos[i].isFinite(); minVolBotY = PxMin(minVolBotY, volBot.pos[i].y); }

	// All 3 suspended bodies must stay well above the floor (y > 1.2) with tight weld error (< 1 cm)!
	const bool pass = ok && finite && (errors.count.load() == err0) &&
		(errCC < 0.01f) && (errCV < 0.01f) && (errVV < 0.01f) &&
		(minPanelBY > 1.2f) && (minHangVolY > 1.5f) && (minVolBotY > 1.8f);
	std::printf("[P1_1C] case=attach_fem_fem        errCC=%.4f errCV=%.4f errVV=%.4f minY=(%.2f,%.2f,%.2f) errs=%u pass=%u\n",
		errCC, errCV, errVV, minPanelBY, minHangVolY, minVolBotY, errors.count.load() - err0, unsigned(pass));

	if (attCC) attCC->release();
	if (attCV) attCV->release();
	if (attWV) attWV->release();
	if (attVV) attVV->release();
	panelA.release(*cuda); panelB.release(*cuda);
	canopy.release(*cuda); hangVol.release(*cuda);
	volTop.release(*cuda); volBot.release(*cuda);
	floor->release();
	scene->release();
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
	run(testMultiClothCoexistence(*physics, *rmat, disp, cuda, errors));
	run(testMultiVolumeCoexistence(*physics, *rmat, disp, cuda, errors));
	run(testMixedClothVolumeAndLifecycle(*physics, *rmat, disp, cuda, errors));
	run(testAttachRigidCloth(*physics, *rmat, disp, cuda, errors));
	run(testAttachRigidVolume(*physics, *rmat, disp, cuda, errors));
	run(testAttachFemFem(*physics, *rmat, disp, cuda, errors));

	std::printf("[P1_1_SUMMARY] passed=%d total=%d errors=%u\n", passed, total, errors.count.load());

	rmat->release();
	disp->release();
	cuda->release();
	PxCloseExtensions();
	physics->release();
	foundation->release();
	return (passed == total && errors.count.load() == 0u) ? 0 : 1;
}
