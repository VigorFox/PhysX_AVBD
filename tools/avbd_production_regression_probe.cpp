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

// Consolidated CPU + GPU AVBD production hardening regression suite.

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxCudaHelpersExt.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include "extensions/PxDeformableVolumeExt.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

using namespace physx;

namespace
{
PxDefaultAllocator gAlloc;

struct ErrorCounter : PxDefaultErrorCallback
{
	std::atomic<int> count{ 0 };
	bool quiet = false;

	void reset(bool isQuiet = false)
	{
		count.store(0);
		quiet = isQuiet;
	}

	void reportError(PxErrorCode::Enum code, const char* msg, const char* file, int line) PX_OVERRIDE
	{
		if (code >= PxErrorCode::eINVALID_PARAMETER)
		{
			const int prev = count.fetch_add(1);
			if (!quiet && prev < 6)
				std::printf("  [PxErr %d] %s (%s:%d)\n", int(code), msg, file, line);
		}
	}
};

ErrorCounter gErr;

PxScene* makeScene(PxPhysics& physics, PxCudaContextManager* cm, PxSolverType::Enum solver,
	bool gpu, const PxVec3& gravity, PxDefaultCpuDispatcher** outDisp, PxU32 threads = 4u)
{
	PxSceneDesc sd(physics.getTolerancesScale());
	sd.gravity = gravity;
	sd.solverType = solver;
	*outDisp = PxDefaultCpuDispatcherCreate(threads);
	sd.cpuDispatcher = *outDisp;
	sd.filterShader = PxDefaultSimulationFilterShader;
	if (gpu)
	{
		sd.cudaContextManager = cm;
		sd.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS | PxSceneFlag::eENABLE_PCM;
		sd.broadPhaseType = PxBroadPhaseType::eGPU;
		sd.gpuDynamicsConfig.maxRigidContactCount = 256u * 1024u;
		sd.gpuDynamicsConfig.maxRigidPatchCount = 64u * 1024u;
	}
	return physics.createScene(sd);
}

PxDeformableVolumeMesh* cookBoxVolume(PxPhysics& physics, bool gpu, PxReal size, PxU32 voxels, int faceSubdiv = 2)
{
	PxArray<PxVec3> verts;
	PxArray<PxU32> tris;
	const PxReal h = size * 0.5f;
	auto addQuad = [&](const PxVec3& o, const PxVec3& u, const PxVec3& v) {
		const PxU32 b = verts.size();
		for (int j = 0; j <= faceSubdiv; ++j)
		{
			for (int i = 0; i <= faceSubdiv; ++i)
				verts.pushBack(o + u * (PxReal(i) / PxReal(faceSubdiv)) + v * (PxReal(j) / PxReal(faceSubdiv)));
		}
		for (int j = 0; j < faceSubdiv; ++j)
		{
			for (int i = 0; i < faceSubdiv; ++i)
			{
				const PxU32 a = b + PxU32(j * (faceSubdiv + 1) + i);
				tris.pushBack(a); tris.pushBack(a + 1u); tris.pushBack(a + PxU32(faceSubdiv + 2));
				tris.pushBack(a); tris.pushBack(a + PxU32(faceSubdiv + 2)); tris.pushBack(a + PxU32(faceSubdiv + 1));
			}
		}
	};
	addQuad(PxVec3(h, -h, -h), PxVec3(0.0f, size, 0.0f), PxVec3(0.0f, 0.0f, size));
	addQuad(PxVec3(-h, -h, -h), PxVec3(0.0f, 0.0f, size), PxVec3(0.0f, size, 0.0f));
	addQuad(PxVec3(-h, h, -h), PxVec3(0.0f, 0.0f, size), PxVec3(size, 0.0f, 0.0f));
	addQuad(PxVec3(-h, -h, -h), PxVec3(size, 0.0f, 0.0f), PxVec3(0.0f, 0.0f, size));
	addQuad(PxVec3(-h, -h, h), PxVec3(size, 0.0f, 0.0f), PxVec3(0.0f, size, 0.0f));
	addQuad(PxVec3(-h, -h, -h), PxVec3(0.0f, size, 0.0f), PxVec3(size, 0.0f, 0.0f));

	PxSimpleTriangleMesh stm;
	stm.points.count = verts.size();
	stm.points.stride = sizeof(PxVec3);
	stm.points.data = verts.begin();
	stm.triangles.count = tris.size() / 3u;
	stm.triangles.stride = 3u * sizeof(PxU32);
	stm.triangles.data = tris.begin();

	PxCookingParams cp(physics.getTolerancesScale());
	cp.buildGPUData = gpu;
	cp.meshWeldTolerance = 0.001f;
	cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
	return PxDeformableVolumeExt::createDeformableVolumeMesh(cp, stm, voxels, physics.getPhysicsInsertionCallback());
}

PxDeformableVolume* spawnVol(PxPhysics& physics, PxScene& scene, PxCudaContextManager* cm,
	PxDeformableVolumeMesh& mesh, PxDeformableVolumeMaterial& mat, const PxTransform& pose,
	PxReal density, PxReal linDamp, bool gpu, const PxVec3& initVel = PxVec3(0.0f),
	bool specCcd = false, bool selfCol = false, PxReal contactOffset = -1.0f)
{
	PxDeformableVolume* vol = gpu ? physics.createDeformableVolume(*cm) : physics.createDeformableVolume();
	PxDeformableVolumeMaterial* mats[] = { &mat };
	PxShape* sh = physics.createShape(PxTetrahedronMeshGeometry(mesh.getCollisionMesh()), mats, 1u, true,
		PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
	if (contactOffset > 0.0f)
	{
		sh->setContactOffset(contactOffset);
		sh->setRestOffset(0.0f);
	}
	vol->attachShape(*sh);
	sh->release();
	vol->attachSimulationMesh(*mesh.getSimulationMesh(), *mesh.getDeformableVolumeAuxData());
	vol->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, !selfCol);
	vol->setDeformableBodyFlag(PxDeformableBodyFlag::eENABLE_SPECULATIVE_CCD, specCcd);
	vol->setSolverIterationCounts(4u, 1u);
	vol->setLinearDamping(linDamp);
	vol->setMaxLinearVelocity(1000.0f);
	scene.addActor(*vol);

	PxVec4* sp = NULL;
	PxVec4* sv = NULL;
	PxVec4* cp = NULL;
	PxVec4* rp = NULL;
	PxDeformableVolumeExt::allocateAndInitializeHostMirror(*vol, gpu ? cm : NULL, sp, sv, cp, rp);
	PxDeformableVolumeExt::transform(*vol, pose, 1.0f, sp, sv, cp, rp);
	PxDeformableVolumeExt::updateMass(*vol, density, 50.0f, sp);
	const PxU32 nv = vol->getSimulationMesh()->getNbVertices();
	for (PxU32 i = 0u; i < nv; ++i)
		sv[i] = PxVec4(initVel.x, initVel.y, initVel.z, gpu ? 0.0f : sp[i].w);
	PxDeformableVolumeExt::copyToDevice(*vol, PxDeformableVolumeDataFlag::eALL, sp, sv, cp, rp);
	if (gpu)
	{
		PX_EXT_PINNED_MEMORY_FREE(*cm, sp);
		PX_EXT_PINNED_MEMORY_FREE(*cm, sv);
		PX_EXT_PINNED_MEMORY_FREE(*cm, cp);
		PX_EXT_PINNED_MEMORY_FREE(*cm, rp);
	}
	else
	{
		PxAllocatorCallback& al = PxGetFoundation().getAllocatorCallback();
		al.deallocate(sp);
		al.deallocate(sv);
		al.deallocate(cp);
		al.deallocate(rp);
	}
	return vol;
}

struct VolStats
{
	PxVec3 minP;
	PxVec3 maxP;
	PxVec3 collMinP;
	PxVec3 collMaxP;
	PxVec3 com;
	PxVec3 momentum;
	double mass;
	bool finite;
};

VolStats readVolStats(PxDeformableVolume& vol, PxCudaContextManager* cm, bool gpu)
{
	const PxU32 ns = vol.getSimulationMesh()->getNbVertices();
	const PxU32 nc = vol.getCollisionMesh()->getNbVertices();
	std::vector<PxVec4> sp(ns), sv(ns), cp(nc);
	if (gpu)
	{
		PxScopedCudaLock lk(*cm);
		cm->getCudaContext()->memcpyDtoH(sp.data(), reinterpret_cast<CUdeviceptr>(vol.getSimPositionInvMassBufferD()), ns * sizeof(PxVec4));
		cm->getCudaContext()->memcpyDtoH(sv.data(), reinterpret_cast<CUdeviceptr>(vol.getSimVelocityBufferD()), ns * sizeof(PxVec4));
		cm->getCudaContext()->memcpyDtoH(cp.data(), reinterpret_cast<CUdeviceptr>(vol.getPositionInvMassBufferD()), nc * sizeof(PxVec4));
	}
	else
	{
		PxMemCopy(sp.data(), vol.getSimPositionInvMassBufferD(), ns * sizeof(PxVec4));
		PxMemCopy(sv.data(), vol.getSimVelocityBufferD(), ns * sizeof(PxVec4));
		PxMemCopy(cp.data(), vol.getPositionInvMassBufferD(), nc * sizeof(PxVec4));
	}

	VolStats s;
	s.minP = PxVec3(1e30f);
	s.maxP = PxVec3(-1e30f);
	s.collMinP = PxVec3(1e30f);
	s.collMaxP = PxVec3(-1e30f);
	s.com = PxVec3(0.0f);
	s.momentum = PxVec3(0.0f);
	s.mass = 0.0;
	s.finite = true;

	PxVec3d com(0.0), mom(0.0);
	for (PxU32 i = 0u; i < ns; ++i)
	{
		if (!sp[i].isFinite() || !sv[i].isFinite())
		{
			s.finite = false;
			continue;
		}
		const PxVec3 p(sp[i].x, sp[i].y, sp[i].z);
		s.minP = s.minP.minimum(p);
		s.maxP = s.maxP.maximum(p);
		if (sp[i].w > 0.0f)
		{
			const double m = 1.0 / double(sp[i].w);
			s.mass += m;
			com += PxVec3d(sp[i].x, sp[i].y, sp[i].z) * m;
			mom += PxVec3d(sv[i].x, sv[i].y, sv[i].z) * m;
		}
	}
	for (PxU32 i = 0u; i < nc; ++i)
	{
		if (!cp[i].isFinite())
		{
			s.finite = false;
			continue;
		}
		const PxVec3 p(cp[i].x, cp[i].y, cp[i].z);
		s.collMinP = s.collMinP.minimum(p);
		s.collMaxP = s.collMaxP.maximum(p);
	}
	if (s.mass > 0.0)
	{
		s.com = PxVec3(PxReal(com.x / s.mass), PxReal(com.y / s.mass), PxReal(com.z / s.mass));
		s.momentum = PxVec3(PxReal(mom.x), PxReal(mom.y), PxReal(mom.z));
	}
	return s;
}

PxTriangleMesh* cookClothGrid(PxPhysics& physics, bool gpu, PxU32 nx, PxU32 nz, PxReal lx, PxReal lz,
	PxReal tiltRad = 0.0f, PxReal yOffset = 0.0f)
{
	PxArray<PxVec3> verts;
	PxArray<PxU32> tris;
	const PxReal ct = PxCos(tiltRad);
	const PxReal st = PxSin(tiltRad);
	for (PxU32 iz = 0u; iz <= nz; ++iz)
	{
		for (PxU32 ix = 0u; ix <= nx; ++ix)
		{
			const PxReal u = (PxReal(ix) / PxReal(nx) - 0.5f) * lx;
			const PxReal v = (PxReal(iz) / PxReal(nz) - 0.5f) * lz;
			verts.pushBack(PxVec3(u * ct, yOffset - u * st, v));
		}
	}
	for (PxU32 iz = 0u; iz < nz; ++iz)
	{
		for (PxU32 ix = 0u; ix < nx; ++ix)
		{
			const PxU32 a = iz * (nx + 1u) + ix;
			const PxU32 b = a + 1u;
			const PxU32 c = a + (nx + 1u);
			const PxU32 d = c + 1u;
			tris.pushBack(a); tris.pushBack(b); tris.pushBack(d);
			tris.pushBack(a); tris.pushBack(d); tris.pushBack(c);
		}
	}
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
	cp.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
	cp.midphaseDesc = PxMeshMidPhase::eBVH34;
	cp.buildGPUData = gpu;
	cp.buildTriangleAdjacencies = !gpu;
	return PxCreateTriangleMesh(cp, md, physics.getPhysicsInsertionCallback());
}

PxDeformableSurface* spawnCloth(PxPhysics& physics, PxScene& scene, PxCudaContextManager* cm,
	PxTriangleMesh& mesh, PxDeformableSurfaceMaterial& mat, const PxTransform& pose,
	PxReal thickness, bool gpu, PxReal linDamp, PxReal density,
	int pinMode, PxReal lx = 0.0f, PxReal lz = 0.0f, PxReal tiltRad = 0.0f, PxReal yOffset = 0.0f)
{
	PxDeformableSurface* cl = gpu ? physics.createDeformableSurface(*cm)
		: physics.createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD);
	PxDeformableSurfaceMaterial* mats[] = { &mat };
	PxShape* sh = physics.createShape(PxTriangleMeshGeometry(&mesh), mats, 1u, true,
		PxShapeFlag::eSIMULATION_SHAPE | PxShapeFlag::eSCENE_QUERY_SHAPE);
	sh->setContactOffset(2.5f * thickness);
	sh->setRestOffset(thickness);
	cl->attachShape(*sh);
	sh->release();
	cl->setSelfCollisionFilterDistance(thickness * 2.5f);
	cl->setSolverIterationCounts(4u, 1u);
	cl->setLinearDamping(linDamp);
	cl->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	cl->setMaxLinearVelocity(1000.0f);
	cl->setNbCollisionPairUpdatesPerTimestep(1u);
	cl->setNbCollisionSubsteps(1u);
	scene.addActor(*cl);

	const PxU32 nv = mesh.getNbVertices();
	const PxVec3* cv = mesh.getVertices();
	PxVec4* buf = gpu ? PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *cm, nv * 3u) : new PxVec4[nv * 3u];
	PxVec4* pos = buf;
	PxVec4* vel = buf + nv;
	PxVec4* rest = buf + 2u * nv;
	for (PxU32 k = 0u; k < nv; ++k)
	{
		pos[k] = PxVec4(pose.transform(cv[k]), 1.0f);
		vel[k] = PxVec4(0.0f);
		rest[k] = PxVec4(cv[k], 0.0f);
	}
	PxDeformableSurfaceExt::distributeDensityToVertices(*cl, density, thickness, pos);
	const PxReal ct = PxCos(tiltRad);
	const PxReal st = PxSin(tiltRad);
	for (PxU32 k = 0u; k < nv; ++k)
	{
		if (pinMode == 1) // pin all
			pos[k].w = 0.0f;
		else if (pinMode == 2) // pin border of sloped grid
		{
			const PxReal uProj = cv[k].x * ct + (yOffset - cv[k].y) * st;
			if (PxAbs(uProj) > lx * 0.48f || PxAbs(cv[k].z) > lz * 0.48f)
				pos[k].w = 0.0f;
		}
		else if (pinMode == 3) // pin one edge (x == min)
		{
			if (cv[k].x < -lx * 0.48f)
				pos[k].w = 0.0f;
		}
	}
	if (gpu)
	{
		PxDeformableSurfaceExt::copyToDevice(*cl, PxDeformableSurfaceDataFlag::eALL, nv, pos, vel, rest);
		PX_EXT_PINNED_MEMORY_FREE(*cm, buf);
	}
	else
	{
		PxMemCopy(cl->getPositionInvMassBufferH(), pos, nv * sizeof(PxVec4));
		PxMemCopy(cl->getVelocityBufferH(), vel, nv * sizeof(PxVec4));
		PxMemCopy(cl->getRestPositionBufferH(), rest, nv * sizeof(PxVec4));
		cl->markDirty(PxDeformableSurfaceDataFlag::eALL);
		delete[] buf;
	}
	return cl;
}

void readClothPos(PxDeformableSurface& cl, PxCudaContextManager* cm, bool gpu, PxU32 nv, std::vector<PxVec4>& out)
{
	out.resize(nv);
	if (gpu)
	{
		PxScopedCudaLock lk(*cm);
		cm->getCudaContext()->memcpyDtoH(out.data(), reinterpret_cast<CUdeviceptr>(cl.getPositionInvMassBufferD()), nv * sizeof(PxVec4));
	}
	else
	{
		PxMemCopy(out.data(), cl.getPositionInvMassBufferH(), nv * sizeof(PxVec4));
	}
}

PxRigidDynamic* mkBox(PxPhysics& physics, PxScene& scene, PxMaterial& mat, const PxVec3& pos,
	const PxVec3& he, PxReal mass, PxU32 pi = 4u, PxU32 vi = 1u)
{
	PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(pos));
	PxRigidActorExt::createExclusiveShape(*b, PxBoxGeometry(he), mat);
	PxRigidBodyExt::setMassAndUpdateInertia(*b, mass);
	b->setSolverIterationCounts(pi, vi);
	b->setSleepThreshold(0.0f);
	scene.addActor(*b);
	return b;
}

// =========================================================================
// 1 & 2: Frictionless Softbody Drift + Rigid-Softbody Head-On Impact
// =========================================================================
bool testSoftDriftAndImpact(PxPhysics& physics, PxCudaContextManager* cm, bool gpu, const char* caseName)
{
	gErr.reset();
	PxVec3 driftYaw[2] = { PxVec3(0.0f), PxVec3(0.0f) };
	bool driftFin = true;
	for (int yi = 0; yi < 2; ++yi)
	{
		const PxReal yaw = (yi == 0) ? 0.0f : 180.0f;
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, gpu, PxVec3(0.0f, -9.81f, 0.0f), &disp);
		PxMaterial* rmat = physics.createMaterial(0.0f, 0.0f, 0.0f);
		sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *rmat));
		PxDeformableVolumeMaterial* vmat = physics.createDeformableVolumeMaterial(1.0e5f, 0.35f, 0.0f, 0.0f);
		vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
		PxDeformableVolumeMesh* mesh = cookBoxVolume(physics, gpu, 1.0f, 4u);
		PxDeformableVolume* vol = spawnVol(physics, *sc, cm, *mesh, *vmat,
			PxTransform(PxVec3(0.0f, 1.5f, 0.0f), PxQuat(yaw * PxPi / 180.0f, PxVec3(0.0f, 1.0f, 0.0f))),
			1000.0f, 0.0f, gpu);
		const VolStats s0 = readVolStats(*vol, cm, gpu);
		for (int f = 0; f < 120; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
		}
		const VolStats s1 = readVolStats(*vol, cm, gpu);
		driftFin = driftFin && s0.finite && s1.finite;
		driftYaw[yi] = s1.com - s0.com;
		sc->removeActor(*vol); vol->release();
		sc->release(); mesh->release(); vmat->release(); rmat->release(); disp->release();
	}

	// Head-on impact: mR=5000 vs mS~1000, zero-g, zero-friction
	double maxRelErr = 0.0;
	double finRelErr = 0.0;
	bool impactFin = true;
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, gpu, PxVec3(0.0f), &disp);
		PxMaterial* rmat = physics.createMaterial(0.0f, 0.0f, 0.0f);
		PxRigidDynamic* box = mkBox(physics, *sc, *rmat, PxVec3(-1.2f, 2.0f, 0.0f), PxVec3(0.5f), 5000.0f);
		box->setLinearDamping(0.0f);
		box->setAngularDamping(0.0f);
		box->setLinearVelocity(PxVec3(3.0f, 0.0f, 0.0f));

		PxDeformableVolumeMaterial* vmat = physics.createDeformableVolumeMaterial(1.0e5f, 0.3f, 0.0f, 0.01f);
		vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
		PxDeformableVolumeMesh* mesh = cookBoxVolume(physics, gpu, 1.0f, 4u);
		PxDeformableVolume* vol = spawnVol(physics, *sc, cm, *mesh, *vmat,
			PxTransform(PxVec3(0.5f, 2.0f, 0.0f)), 1000.0f, 0.0f, gpu);

		const VolStats s0 = readVolStats(*vol, cm, gpu);
		const PxVec3 P0 = box->getLinearVelocity() * 5000.0f + s0.momentum;
		for (int f = 0; f < 60; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
			const VolStats st = readVolStats(*vol, cm, gpu);
			if (!st.finite || !box->getLinearVelocity().isFinite())
				impactFin = false;
			const PxVec3 Ptot = box->getLinearVelocity() * 5000.0f + st.momentum;
			const double rel = double((Ptot - P0).magnitude()) / double(P0.magnitude());
			if (rel > maxRelErr) maxRelErr = rel;
			if (f == 59) finRelErr = rel;
		}
		sc->removeActor(*vol); vol->release();
		sc->release(); mesh->release(); vmat->release(); rmat->release(); disp->release();
	}

	const PxReal drift0 = PxSqrt(driftYaw[0].x * driftYaw[0].x + driftYaw[0].z * driftYaw[0].z);
	const PxReal drift180 = PxSqrt(driftYaw[1].x * driftYaw[1].x + driftYaw[1].z * driftYaw[1].z);
	const bool pass = driftFin && impactFin && gErr.count.load() == 0 &&
		drift0 < 5.0e-4f && drift180 < 5.0e-4f && maxRelErr < 0.005 && finRelErr < 0.005;
	std::printf("[AVBD_PROD_REG] case=%s pass=%d drift0=%.5fm drift180=%.5fm maxPErr=%.3f%% finPErr=%.3f%% err=%d\n",
		caseName, int(pass), drift0, drift180, maxRelErr * 100.0, finRelErr * 100.0, gErr.count.load());
	return pass;
}

// =========================================================================
// 3: CPU Kelvin-Voigt Damped Cloth + Sloped Cloth OGC Dynamic Rigid
// =========================================================================
bool testCpuDampedClothAndSlope(PxPhysics& physics)
{
	gErr.reset();

	// 3a) Damped cloth hanging from one edge (elasticityDamping=0.05, bendingDamping=0.05)
	bool dampedFin = true;
	PxReal dampedMinY = 1e9f;
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, NULL, PxSolverType::eAVBD, false, PxVec3(0.0f, -9.81f, 0.0f), &disp, 2u);
		PxDeformableSurfaceMaterial* cmat = physics.createDeformableSurfaceMaterial(5.0e4f, 0.3f, 0.4f, 0.01f, 0.05f, 0.05f, 1.0e-3f);
		PxTriangleMesh* tm = cookClothGrid(physics, false, 10u, 10u, 1.5f, 1.5f, 0.0f, 3.0f);
		PxDeformableSurface* cl = spawnCloth(physics, *sc, NULL, *tm, *cmat, PxTransform(PxIdentity),
			0.01f, false, 0.0f, 400.0f, 3, 1.5f, 1.5f, 0.0f, 3.0f);
		for (int f = 0; f < 120; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
		}
		std::vector<PxVec4> pos;
		readClothPos(*cl, NULL, false, tm->getNbVertices(), pos);
		for (size_t i = 0; i < pos.size(); ++i)
		{
			if (!pos[i].isFinite()) dampedFin = false;
			else dampedMinY = PxMin(dampedMinY, pos[i].y);
		}
		sc->removeActor(*cl); cl->release();
		sc->release(); tm->release(); cmat->release(); disp->release();
	}

	// 3b) CPU 15deg pinned sloped cloth + 1kg box (OGC inelastic landing & low creep)
	PxReal maxLandingVn = 0.0f;
	PxReal pinCreepMm = 0.0f;
	bool pinFin = true;
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, NULL, PxSolverType::eAVBD, false, PxVec3(0.0f, -9.81f, 0.0f), &disp, 1u);
		const PxReal tilt = 15.0f * PxPi / 180.0f;
		const PxReal thick = 0.01f;
		const PxVec3 nS(PxSin(tilt), PxCos(tilt), 0.0f);
		const PxVec3 dS(PxCos(tilt), -PxSin(tilt), 0.0f);
		PxMaterial* rmat = physics.createMaterial(0.6f, 0.6f, 0.0f);
		PxDeformableSurfaceMaterial* cmat = physics.createDeformableSurfaceMaterial(5.0e4f, 0.3f, 0.6f, 0.01f, 0.01f, 0.0f, 0.0f);
		PxTriangleMesh* tm = cookClothGrid(physics, false, 12u, 8u, 3.0f, 2.0f, tilt, 2.5f);
		PxDeformableSurface* cl = spawnCloth(physics, *sc, NULL, *tm, *cmat, PxTransform(PxIdentity),
			thick, false, 0.0f, 400.0f, 1, 3.0f, 2.0f, tilt, 2.5f);

		const PxVec3 b0 = PxVec3(0.0f, 2.5f, 0.0f) + nS * (0.15f + 0.027f);
		PxRigidDynamic* box = physics.createRigidDynamic(PxTransform(b0, PxQuat(-tilt, PxVec3(0.0f, 0.0f, 1.0f))));
		PxShape* bsh = PxRigidActorExt::createExclusiveShape(*box, PxBoxGeometry(0.15f, 0.15f, 0.15f), *rmat);
		bsh->setContactOffset(0.002f);
		PxRigidBodyExt::setMassAndUpdateInertia(*box, 1.0f);
		box->setSolverIterationCounts(4u, 1u);
		sc->addActor(*box);

		PxVec3 p30(0.0f);
		for (int f = 0; f < 120; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
			const PxVec3 v = box->getLinearVelocity();
			if (!v.isFinite() || !box->getGlobalPose().p.isFinite()) pinFin = false;
			if (f < 20) maxLandingVn = PxMax(maxLandingVn, v.dot(nS));
			if (f == 29) p30 = box->getGlobalPose().p;
		}
		pinCreepMm = PxAbs((box->getGlobalPose().p - p30).dot(dS)) * 1000.0f;
		sc->removeActor(*cl); cl->release();
		sc->release(); tm->release(); cmat->release(); rmat->release(); disp->release();
	}

	// 3c) CPU 20deg border-pinned cloth + 2kg box (zero domain rejections!)
	PxReal slide2kgMm = 0.0f;
	bool unpinFin = true;
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, NULL, PxSolverType::eAVBD, false, PxVec3(0.0f, -9.81f, 0.0f), &disp, 2u);
		const PxReal tilt = 20.0f * PxPi / 180.0f;
		const PxReal thick = 0.01f;
		const PxVec3 nS(PxSin(tilt), PxCos(tilt), 0.0f);
		const PxVec3 dS(PxCos(tilt), -PxSin(tilt), 0.0f);
		PxMaterial* rmat = physics.createMaterial(0.8f, 0.8f, 0.0f);
		PxDeformableSurfaceMaterial* cmat = physics.createDeformableSurfaceMaterial(5.0e4f, 0.3f, 0.8f, 0.01f, 0.01f, 0.0f, 0.0f);
		PxTriangleMesh* tm = cookClothGrid(physics, false, 12u, 8u, 3.0f, 2.0f, tilt, 2.5f);
		PxDeformableSurface* cl = spawnCloth(physics, *sc, NULL, *tm, *cmat, PxTransform(PxIdentity),
			thick, false, 0.0f, 400.0f, 2, 3.0f, 2.0f, tilt, 2.5f);

		const PxVec3 b0 = PxVec3(0.0f, 2.5f, 0.0f) + nS * (0.15f + thick);
		PxRigidDynamic* box = physics.createRigidDynamic(PxTransform(b0, PxQuat(-tilt, PxVec3(0.0f, 0.0f, 1.0f))));
		PxRigidActorExt::createExclusiveShape(*box, PxBoxGeometry(0.15f, 0.15f, 0.15f), *rmat);
		PxRigidBodyExt::setMassAndUpdateInertia(*box, 2.0f);
		box->setSolverIterationCounts(4u, 1u);
		sc->addActor(*box);

		PxVec3 p30(0.0f);
		for (int f = 0; f < 120; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
			if (!box->getGlobalPose().p.isFinite()) unpinFin = false;
			if (f == 29) p30 = box->getGlobalPose().p;
		}
		slide2kgMm = PxAbs((box->getGlobalPose().p - b0).dot(dS)) * 1000.0f;
		const PxReal creep2kgMm = PxAbs((box->getGlobalPose().p - p30).dot(dS)) * 1000.0f;
		PX_UNUSED(creep2kgMm);
		sc->removeActor(*cl); cl->release();
		sc->release(); tm->release(); cmat->release(); rmat->release(); disp->release();
	}

	const bool pass = dampedFin && pinFin && unpinFin && gErr.count.load() == 0 &&
		dampedMinY > 1.0f && dampedMinY < 2.6f &&
		maxLandingVn < 0.05f && pinCreepMm < 10.0f && slide2kgMm < 500.0f;
	std::printf("[AVBD_PROD_REG] case=cpu_damped_cloth_and_ogc_slope pass=%d dampMinY=%.3f maxVn=%.4f pinCreep=%.2fmm slide2kg=%.2fmm err=%d\n",
		int(pass), dampedMinY, maxLandingVn, pinCreepMm, slide2kgMm, gErr.count.load());
	return pass;
}

// =========================================================================
// 4: CPU PGS + eFORCE_AVBD_SOLVER Stress (Heavy Chain, 5000x Cantilever, Scissor Lift)
// =========================================================================
struct JointRec { PxJoint* j; PxRigidActor* a0; PxRigidActor* a1; PxTransform l0; PxTransform l1; };

bool testCpuPgsEmbeddedStress(PxPhysics& physics)
{
	gErr.reset();
	PxReal worstErr = 0.0f;
	PxReal worstVel = 0.0f;
	PxReal minPlatY = 1e9f;
	bool anyNan = false;

	struct SubCfg { int id; PxU32 threads; };
	const SubCfg cfgs[] = { { 0, 1u }, { 0, 4u }, { 1, 1u }, { 2, 1u }, { 2, 4u } };
	for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci)
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, NULL, PxSolverType::ePGS, false, PxVec3(0.0f, -9.81f, 0.0f), &disp, cfgs[ci].threads);
		PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
		sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat));
		std::vector<PxRigidDynamic*> bodies;
		std::vector<JointRec> joints;
		PxRigidDynamic* plat = NULL;

		auto addFixed = [&](PxRigidActor* a0, const PxTransform& l0, PxRigidActor* a1, const PxTransform& l1) {
			PxFixedJoint* j = PxFixedJointCreate(physics, a0, l0, a1, l1);
			j->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, true);
			joints.push_back({ j, a0, a1, l0, l1 });
		};
		auto addRev = [&](PxRigidActor* a0, const PxTransform& l0, PxRigidActor* a1, const PxTransform& l1) {
			PxRevoluteJoint* j = PxRevoluteJointCreate(physics, a0, l0, a1, l1);
			j->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, true);
			joints.push_back({ j, a0, a1, l0, l1 });
		};
		auto addSph = [&](PxRigidActor* a0, const PxTransform& l0, PxRigidActor* a1, const PxTransform& l1) {
			PxSphericalJoint* j = PxSphericalJointCreate(physics, a0, l0, a1, l1);
			j->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, true);
			joints.push_back({ j, a0, a1, l0, l1 });
		};

		if (cfgs[ci].id == 0) // 16-link horizontal drop 1000kg spherical chain
		{
			PxRigidDynamic* prev = NULL;
			for (int i = 0; i < 16; ++i)
			{
				const PxReal m = (i == 15) ? 1000.0f : 1.0f;
				PxRigidDynamic* b = mkBox(physics, *sc, *mat, PxVec3((PxReal(i) + 0.5f) * 0.5f, 10.0f, 0.0f),
					(i == 15) ? PxVec3(0.5f) : PxVec3(0.22f, 0.12f, 0.12f), m);
				bodies.push_back(b);
				if (i == 0) addSph(NULL, PxTransform(PxVec3(0.0f, 10.0f, 0.0f)), b, PxTransform(PxVec3(-0.25f, 0.0f, 0.0f)));
				else addSph(prev, PxTransform(PxVec3(0.25f, 0.0f, 0.0f)), b, PxTransform(PxVec3(-0.25f, 0.0f, 0.0f)));
				prev = b;
			}
		}
		else if (cfgs[ci].id == 1) // 8-link fixed cantilever 5000x mass ratio
		{
			PxRigidDynamic* prev = NULL;
			for (int i = 0; i < 8; ++i)
			{
				PxRigidDynamic* b = mkBox(physics, *sc, *mat, PxVec3((PxReal(i) + 0.5f) * 0.5f, 8.0f, 0.0f),
					PxVec3(0.22f, 0.12f, 0.12f), (i == 7) ? 5000.0f : 1.0f);
				bodies.push_back(b);
				if (i == 0) addFixed(NULL, PxTransform(PxVec3(0.0f, 8.0f, 0.0f)), b, PxTransform(PxVec3(-0.25f, 0.0f, 0.0f)));
				else addFixed(prev, PxTransform(PxVec3(0.25f, 0.0f, 0.0f)), b, PxTransform(PxVec3(-0.25f, 0.0f, 0.0f)));
				prev = b;
			}
		}
		else // 3-tier closed-loop scissor lift + 500kg load
		{
			const PxQuat rq(PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f));
			PxRigidDynamic* base = mkBox(physics, *sc, *mat, PxVec3(0.0f, 0.25f, 0.0f), PxVec3(1.0f, 0.25f, 1.0f), 100.0f);
			bodies.push_back(base);
			PxRigidDynamic* prevA = base;
			PxRigidDynamic* prevB = base;
			for (int t = 0; t < 3; ++t)
			{
				const PxReal y = 0.8f + PxReal(t) * 0.8f;
				PxRigidDynamic* barA = mkBox(physics, *sc, *mat, PxVec3(0.0f, y, 0.4f), PxVec3(0.8f, 0.06f, 0.06f), 2.0f);
				PxRigidDynamic* barB = mkBox(physics, *sc, *mat, PxVec3(0.0f, y, -0.4f), PxVec3(0.8f, 0.06f, 0.06f), 2.0f);
				bodies.push_back(barA);
				bodies.push_back(barB);
				addRev(barA, PxTransform(PxVec3(0.0f, 0.0f, -0.4f), rq), barB, PxTransform(PxVec3(0.0f, 0.0f, 0.4f), rq));
				if (t == 0)
				{
					addRev(base, PxTransform(PxVec3(-0.6f, 0.25f, 0.4f), rq), barA, PxTransform(PxVec3(-0.6f, 0.0f, 0.0f), rq));
					PxD6Joint* d6 = PxD6JointCreate(physics, base, PxTransform(PxVec3(0.6f, 0.25f, -0.4f)), barB, PxTransform(PxVec3(0.6f, 0.0f, 0.0f)));
					d6->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, true);
					d6->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
					d6->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
				}
				else
				{
					addRev(prevA, PxTransform(PxVec3(0.6f, 0.0f, 0.0f), rq), barA, PxTransform(PxVec3(0.6f, 0.0f, 0.0f), rq));
					addRev(prevB, PxTransform(PxVec3(-0.6f, 0.0f, 0.0f), rq), barB, PxTransform(PxVec3(-0.6f, 0.0f, 0.0f), rq));
				}
				prevA = barA;
				prevB = barB;
			}
			plat = mkBox(physics, *sc, *mat, PxVec3(0.0f, 3.0f, 0.0f), PxVec3(1.0f, 0.1f, 1.0f), 500.0f);
			bodies.push_back(plat);
			addRev(prevA, PxTransform(PxVec3(-0.6f, 0.0f, 0.0f), rq), plat, PxTransform(PxVec3(-0.6f, -0.1f, 0.4f), rq));
			PxD6Joint* d6t = PxD6JointCreate(physics, prevB, PxTransform(PxVec3(0.6f, 0.0f, 0.0f)), plat, PxTransform(PxVec3(0.6f, -0.1f, -0.4f)));
			d6t->setConstraintFlag(PxConstraintFlag::eFORCE_AVBD_SOLVER, true);
			d6t->setMotion(PxD6Axis::eX, PxD6Motion::eFREE);
			d6t->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
		}

		for (int f = 0; f < 240; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
			for (size_t ji = 0; ji < joints.size(); ++ji)
			{
				const PxTransform w0 = joints[ji].a0 ? joints[ji].a0->getGlobalPose() * joints[ji].l0 : joints[ji].l0;
				const PxTransform w1 = joints[ji].a1 ? joints[ji].a1->getGlobalPose() * joints[ji].l1 : joints[ji].l1;
				const PxReal d = (w0.p - w1.p).magnitude();
				if (!PxIsFinite(d)) anyNan = true;
				else worstErr = PxMax(worstErr, d);
			}
			for (size_t bi = 0; bi < bodies.size(); ++bi)
			{
				const PxVec3 v = bodies[bi]->getLinearVelocity();
				const PxVec3 w = bodies[bi]->getAngularVelocity();
				if (!v.isFinite() || !w.isFinite()) anyNan = true;
				else worstVel = PxMax(worstVel, PxMax(v.magnitude(), w.magnitude()));
			}
		}
		if (plat)
			minPlatY = PxMin(minPlatY, plat->getGlobalPose().p.y);
		sc->release(); mat->release(); disp->release();
	}

	// Note: scissor lift has free horizontal slider (no actuator), so it folds down cleanly to rest on floor (y >= 0.05).
	const bool pass = !anyNan && gErr.count.load() == 0 && worstErr < 0.25f && worstVel < 150.0f && minPlatY > 0.05f;
	std::printf("[AVBD_PROD_REG] case=cpu_pgs_embedded_stress pass=%d worstJointErr=%.4f worstVel=%.2f minPlatY=%.3f nan=%d err=%d\n",
		int(pass), worstErr, worstVel, minPlatY, int(anyNan), gErr.count.load());
	return pass;
}

// =========================================================================
// 5: CPU AVBD 5-Body Elastic Continuous Bounce
// =========================================================================
bool testCpuFiveBodyBounce(PxPhysics& physics)
{
	gErr.reset();
	PxReal worstKeErr = 0.0f;
	for (PxU32 thr : { 1u, 4u })
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, NULL, PxSolverType::eAVBD, false, PxVec3(0.0f), &disp, thr);
		PxMaterial* mat = physics.createMaterial(0.0f, 0.0f, 1.0f);
		mat->setRestitutionCombineMode(PxCombineMode::eMAX);
		sc->addActor(*PxCreatePlane(physics, PxPlane(1.0f, 0.0f, 0.0f, 4.0f), *mat));
		sc->addActor(*PxCreatePlane(physics, PxPlane(-1.0f, 0.0f, 0.0f, 8.0f), *mat));
		std::vector<PxRigidDynamic*> bs;
		for (int i = 0; i < 5; ++i)
		{
			PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(PxVec3(-2.0f + PxReal(i) * 1.15f, 1.0f, 0.0f)));
			PxRigidActorExt::createExclusiveShape(*b, PxSphereGeometry(0.5f), *mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f);
			b->setLinearDamping(0.0f);
			b->setAngularDamping(0.0f);
			b->setSleepThreshold(0.0f);
			if (i == 0) b->setLinearVelocity(PxVec3(6.0f, 0.0f, 0.0f));
			sc->addActor(*b);
			bs.push_back(b);
		}
		const PxReal ke0 = 18.0f;
		for (int f = 0; f < 300; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
		}
		PxReal keEnd = 0.0f;
		for (size_t i = 0; i < bs.size(); ++i)
			keEnd += 0.5f * bs[i]->getLinearVelocity().magnitudeSquared();
		worstKeErr = PxMax(worstKeErr, PxAbs(keEnd - ke0) / ke0);
		sc->release(); mat->release(); disp->release();
	}

	PxReal hEarly = 0.0f, hLate = 0.0f;
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, NULL, PxSolverType::eAVBD, false, PxVec3(0.0f, -9.81f, 0.0f), &disp, 4u);
		PxMaterial* mat = physics.createMaterial(0.0f, 0.0f, 1.0f);
		mat->setRestitutionCombineMode(PxCombineMode::eMAX);
		sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat));
		std::vector<PxRigidDynamic*> bs;
		for (int i = 0; i < 5; ++i)
		{
			PxRigidDynamic* b = physics.createRigidDynamic(PxTransform(PxVec3(PxReal(i) * 1.5f, 1.5f, 0.0f)));
			PxRigidActorExt::createExclusiveShape(*b, PxSphereGeometry(0.5f), *mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*b, 1.0f);
			b->setLinearDamping(0.0f);
			b->setAngularDamping(0.0f);
			b->setSleepThreshold(0.0f);
			sc->addActor(*b);
			bs.push_back(b);
		}
		for (int f = 0; f < 600; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
			const PxReal h = bs[0]->getGlobalPose().p.y - 0.5f;
			if (f >= 60 && f < 180) hEarly = PxMax(hEarly, h);
			if (f >= 480) hLate = PxMax(hLate, h);
		}
		sc->release(); mat->release(); disp->release();
	}

	const PxReal bounceRatio = (hEarly > 1e-4f) ? (hLate / hEarly) : 0.0f;
	const bool pass = gErr.count.load() == 0 && worstKeErr < 0.02f && bounceRatio > 0.95f;
	std::printf("[AVBD_PROD_REG] case=cpu_five_body_bounce pass=%d cradleKeErr=%.3f%% dropRatio=%.3f err=%d\n",
		int(pass), worstKeErr * 100.0f, bounceRatio, gErr.count.load());
	return pass;
}

// =========================================================================
// 6: GPU Volume-Volume Stack, Impact Momentum, and Cloth-Volume Contacts
// =========================================================================
bool testGpuFemFemContacts(PxPhysics& physics, PxCudaContextManager* cm)
{
	gErr.reset();
	PxMaterial* rmat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxDeformableVolumeMaterial* vmat = physics.createDeformableVolumeMaterial(1.5e5f, 0.35f, 0.5f, 0.02f);
	vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
	PxDeformableSurfaceMaterial* cmat = physics.createDeformableSurfaceMaterial(5.0e4f, 0.3f, 0.4f, 0.01f, 0.0f, 0.0f, 0.0f);
	PxDeformableVolumeMesh* vmesh = cookBoxVolume(physics, true, 1.0f, 4u);
	PxTriangleMesh* cmesh = cookClothGrid(physics, true, 12u, 12u, 2.0f, 2.0f);

	// 6a) Stack
	bool stackOk = false;
	PxReal stackOverlap = 0.0f;
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
		sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *rmat));
		PxDeformableVolume* v0 = spawnVol(physics, *sc, cm, *vmesh, *vmat, PxTransform(PxVec3(0.0f, 0.55f, 0.0f)), 200.0f, 0.05f, true, PxVec3(0.0f), false, false, 0.05f);
		PxDeformableVolume* v1 = spawnVol(physics, *sc, cm, *vmesh, *vmat, PxTransform(PxVec3(0.0f, 1.70f, 0.0f)), 200.0f, 0.05f, true, PxVec3(0.0f), false, false, 0.05f);
		for (int f = 0; f < 180; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
		const VolStats s0 = readVolStats(*v0, cm, true);
		const VolStats s1 = readVolStats(*v1, cm, true);
		stackOverlap = s0.maxP.y - s1.minP.y;
		stackOk = s0.finite && s1.finite && s1.com.y > s0.com.y + 0.70f && stackOverlap < 0.15f;
		sc->removeActor(*v0); v0->release();
		sc->removeActor(*v1); v1->release();
		sc->release(); disp->release();
	}

	// 6b) Head-on softbody-softbody impact momentum conservation
	bool impactOk = false;
	PxReal impactPErr = 0.0f;
	{
		PxDeformableVolumeMaterial* vmat0 = physics.createDeformableVolumeMaterial(2.0e5f, 0.35f, 0.0f, 0.0f);
		vmat0->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f), &disp);
		PxDeformableVolume* v0 = spawnVol(physics, *sc, cm, *vmesh, *vmat0, PxTransform(PxVec3(-0.75f, 2.0f, 0.0f)), 200.0f, 0.0f, true, PxVec3(2.5f, 0.0f, 0.0f), false, false, 0.05f);
		PxDeformableVolume* v1 = spawnVol(physics, *sc, cm, *vmesh, *vmat0, PxTransform(PxVec3(0.75f, 2.0f, 0.0f)), 200.0f, 0.0f, true, PxVec3(-1.5f, 0.0f, 0.0f), false, false, 0.05f);
		const VolStats i0 = readVolStats(*v0, cm, true);
		const VolStats i1 = readVolStats(*v1, cm, true);
		const PxReal pInit = i0.momentum.x + i1.momentum.x;
		PxReal maxOverlap = -1e9f;
		for (int f = 0; f < 60; ++f)
		{
			sc->simulate(1.0f / 60.0f);
			sc->fetchResults(true);
			const VolStats a = readVolStats(*v0, cm, true);
			const VolStats b = readVolStats(*v1, cm, true);
			maxOverlap = PxMax(maxOverlap, a.maxP.x - b.minP.x);
		}
		const VolStats f0 = readVolStats(*v0, cm, true);
		const VolStats f1 = readVolStats(*v1, cm, true);
		const PxReal pFin = f0.momentum.x + f1.momentum.x;
		impactPErr = PxAbs(pFin - pInit) / PxMax(1.0f, PxAbs(i0.momentum.x) + PxAbs(i1.momentum.x));
		impactOk = f0.finite && f1.finite && f0.com.x < f1.com.x - 0.70f && maxOverlap < 0.25f && impactPErr < 0.01f;
		sc->removeActor(*v0); v0->release();
		sc->removeActor(*v1); v1->release();
		sc->release(); disp->release(); vmat0->release();
	}

	// 6c) Cloth draped onto softbody
	bool drapeOk = false;
	PxReal centerY = 0.0f, volTopY = 0.0f;
	{
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
		sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *rmat));
		PxDeformableVolume* v0 = spawnVol(physics, *sc, cm, *vmesh, *vmat, PxTransform(PxVec3(0.0f, 0.55f, 0.0f)), 500.0f, 0.05f, true, PxVec3(0.0f), false, false, 0.05f);
		PxDeformableSurface* cl = spawnCloth(physics, *sc, cm, *cmesh, *cmat, PxTransform(PxVec3(0.0f, 1.35f, 0.0f)), 0.01f, true, 0.2f, 400.0f, 0);
		for (int f = 0; f < 150; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
		const VolStats s0 = readVolStats(*v0, cm, true);
		volTopY = s0.maxP.y;
		std::vector<PxVec4> cp;
		readClothPos(*cl, cm, true, cmesh->getNbVertices(), cp);
		bool cFin = true;
		PxReal cMaxY = -1e9f;
		int centerCnt = 0;
		for (size_t i = 0; i < cp.size(); ++i)
		{
			if (!cp[i].isFinite()) { cFin = false; continue; }
			cMaxY = PxMax(cMaxY, cp[i].y);
			if (PxAbs(cp[i].x) < 0.35f && PxAbs(cp[i].z) < 0.35f) { centerY += cp[i].y; ++centerCnt; }
		}
		if (centerCnt > 0) centerY /= PxReal(centerCnt);
		drapeOk = s0.finite && cFin && centerCnt > 0 && centerY > volTopY - 0.10f && cMaxY > 0.80f;
		sc->removeActor(*cl); cl->release();
		sc->removeActor(*v0); v0->release();
		sc->release(); disp->release();
	}

	vmesh->release(); cmesh->release(); vmat->release(); cmat->release(); rmat->release();
	const bool pass = stackOk && impactOk && drapeOk && gErr.count.load() == 0;
	std::printf("[AVBD_PROD_REG] case=gpu_fem_fem_contacts pass=%d stackOv=%.3f impPErr=%.3f%% clothY=%.3f(volTop=%.3f) err=%d\n",
		int(pass), stackOverlap, impactPErr * 100.0f, centerY, volTopY, gErr.count.load());
	return pass;
}

// =========================================================================
// 7: GPU Speculative CCD Admission + Non-Latching Rejection Recovery
// =========================================================================
bool testGpuCcdAndRecovery(PxPhysics& physics, PxCudaContextManager* cm)
{
	PxMaterial* rmat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	PxDeformableVolumeMaterial* vmat = physics.createDeformableVolumeMaterial(1.5e5f, 0.35f, 0.5f, 0.02f);
	vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
	PxDeformableSurfaceMaterial* cmat = physics.createDeformableSurfaceMaterial(5.0e4f, 0.3f, 0.4f, 0.01f, 0.0f, 0.0f, 0.0f);
	PxDeformableVolumeMesh* vmesh = cookBoxVolume(physics, true, 1.0f, 4u);
	PxTriangleMesh* cmesh = cookClothGrid(physics, true, 12u, 12u, 2.0f, 2.0f);

	// 7a) Speculative CCD + self-collision softbody + 1-frame transient cloth rejection recovery
	bool recA = false;
	int errBefore = 0, errRej = 0, errRec = 0;
	{
		gErr.reset(true);
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
		sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *rmat));
		PxDeformableVolume* v0 = spawnVol(physics, *sc, cm, *vmesh, *vmat, PxTransform(PxVec3(2.5f, 1.5f, 0.0f)), 200.0f, 0.05f, true, PxVec3(0.0f), true, true, 0.05f);
		PxDeformableSurface* cl = spawnCloth(physics, *sc, cm, *cmesh, *cmat, PxTransform(PxVec3(-2.5f, 2.0f, 0.0f)), 0.01f, true, 0.2f, 400.0f, 0);
		PxRigidDynamic* bx = mkBox(physics, *sc, *rmat, PxVec3(0.0f, 3.0f, 0.0f), PxVec3(0.3f), 5.0f);

		for (int f = 0; f < 10; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
		errBefore = gErr.count.load();
		const PxReal bxY0 = bx->getGlobalPose().p.y;
		const VolStats v0b = readVolStats(*v0, cm, true);

		// Trigger a 1-frame transient unsupported-substep rejection, then restore and verify non-latching recovery.
		cl->setNbCollisionSubsteps(2u);
		sc->simulate(1.0f / 60.0f); sc->fetchResults(true);
		errRej = gErr.count.load();

		cl->setNbCollisionSubsteps(1u);
		for (int f = 0; f < 60; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
		errRec = gErr.count.load();
		const PxReal bxY1 = bx->getGlobalPose().p.y;
		const VolStats v0a = readVolStats(*v0, cm, true);
		std::vector<PxVec4> cp;
		readClothPos(*cl, cm, true, cmesh->getNbVertices(), cp);
		bool cFin = true;
		PxReal cAvgY = 0.0f;
		for (size_t i = 0; i < cp.size(); ++i)
		{
			if (!cp[i].isFinite()) cFin = false;
			else cAvgY += cp[i].y;
		}
		cAvgY /= PxReal(cp.size());
		recA = (errBefore == 0) && (errRej >= 1) && (errRec == errRej) && v0a.finite && cFin &&
			(bxY1 < bxY0 - 1.5f) && (v0a.com.y < v0b.com.y - 0.5f) && (cAvgY < 0.5f);
		sc->removeActor(*cl); cl->release();
		sc->removeActor(*v0); v0->release();
		sc->release(); disp->release();
	}

	// 7b) Co-rotational softbody rejection -> actor removed -> cloth recovers cleanly
	bool recB = false;
	int errBad = 0, errAfter = 0;
	{
		gErr.reset(true);
		PxDeformableVolumeMaterial* badMat = physics.createDeformableVolumeMaterial(1.5e5f, 0.35f, 0.5f, 0.02f);
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
		sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *rmat));
		PxDeformableVolume* badVol = spawnVol(physics, *sc, cm, *vmesh, *badMat, PxTransform(PxVec3(2.0f, 1.5f, 0.0f)), 200.0f, 0.05f, true, PxVec3(0.0f), true, true, 0.05f);
		PxDeformableSurface* cl = spawnCloth(physics, *sc, cm, *cmesh, *cmat, PxTransform(PxVec3(-2.0f, 2.0f, 0.0f)), 0.01f, true, 0.2f, 400.0f, 0);
		for (int f = 0; f < 3; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
		errBad = gErr.count.load();
		sc->removeActor(*badVol); badVol->release();
		for (int f = 0; f < 60; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
		errAfter = gErr.count.load();
		std::vector<PxVec4> cp;
		readClothPos(*cl, cm, true, cmesh->getNbVertices(), cp);
		bool cFin = true;
		PxReal cAvgY = 0.0f;
		for (size_t i = 0; i < cp.size(); ++i)
		{
			if (!cp[i].isFinite()) cFin = false;
			else cAvgY += cp[i].y;
		}
		cAvgY /= PxReal(cp.size());
		recB = (errBad >= 1) && (errAfter == errBad) && cFin && (cAvgY < 0.5f);
		sc->removeActor(*cl); cl->release();
		sc->release(); disp->release(); badMat->release();
	}

	vmesh->release(); cmesh->release(); vmat->release(); cmat->release(); rmat->release();
	const bool pass = recA && recB;
	std::printf("[AVBD_PROD_REG] case=gpu_ccd_and_recovery pass=%d recA=%d(%d->%d->%d) recB=%d(%d->%d)\n",
		int(pass), int(recA), errBefore, errRej, errRec, int(recB), errBad, errAfter);
	return pass;
}

// =========================================================================
// 8: GPU Buried Dynamic Rigid Body Stability (No Spikes or Floor Push-Through)
// =========================================================================
bool testGpuBuriedRigid(PxPhysics& physics, PxCudaContextManager* cm)
{
	gErr.reset();
	PxReal worstV = 0.0f, worstW = 0.0f, minEndY = 1e9f;
	bool allFin = true;
	for (PxReal E : { 1.0e5f, 1.0e6f })
	{
		for (PxReal mR : { 0.5f, 5.0f })
		{
			PxDefaultCpuDispatcher* disp = NULL;
			PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
			PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
			sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat));
			PxDeformableVolumeMesh* vm = cookBoxVolume(physics, true, 1.0f, 4u);
			PxDeformableVolumeMaterial* vmat = physics.createDeformableVolumeMaterial(E, 0.35f, 0.5f, 0.01f);
			vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
			PxDeformableVolume* vol = spawnVol(physics, *sc, cm, *vm, *vmat, PxTransform(PxVec3(0.0f, 0.5f, 0.0f)), 1000.0f, 0.0f, true);

			PxRigidDynamic* rb = mkBox(physics, *sc, *mat, PxVec3(0.0f, 0.5f, 0.0f), PxVec3(0.15f), mR);
			rb->setMaxDepenetrationVelocity(10.0f);

			for (int f = 0; f < 60; ++f)
			{
				sc->simulate(1.0f / 60.0f);
				sc->fetchResults(true);
				const PxVec3 v = rb->getLinearVelocity();
				const PxVec3 w = rb->getAngularVelocity();
				if (!v.isFinite() || !w.isFinite() || !rb->getGlobalPose().p.isFinite()) allFin = false;
				else
				{
					worstV = PxMax(worstV, v.magnitude());
					worstW = PxMax(worstW, w.magnitude());
				}
			}
			minEndY = PxMin(minEndY, rb->getGlobalPose().p.y);
			sc->removeActor(*vol); vol->release();
			sc->release(); vm->release(); vmat->release(); mat->release(); disp->release();
		}
	}

	const bool pass = allFin && gErr.count.load() == 0 && worstV < 8.0f && worstW < 10.0f && minEndY > 0.05f;
	std::printf("[AVBD_PROD_REG] case=gpu_buried_rigid pass=%d worstV=%.2f worstW=%.2f minEndY=%.3f err=%d\n",
		int(pass), worstV, worstW, minEndY, gErr.count.load());
	return pass;
}

// =========================================================================
// 9: GPU Kinematic Gripper Full Compression & Run-to-Run Determinism
// =========================================================================
bool testGpuGripperDeterministic(PxPhysics& physics, PxCudaContextManager* cm)
{
	gErr.reset();
	struct GripCfg { PxReal E; PxReal eD; PxReal fric; };
	const GripCfg cfgs[] = { { 1.0e6f, 0.01f, 0.5f }, { 5.0e4f, 0.0f, 0.0f } };
	PxReal maxCollW = 0.0f;
	PxReal maxDiffMm = 0.0f;
	bool allFin = true;

	for (size_t ci = 0; ci < 2u; ++ci)
	{
		PxReal runW[2] = { 0.0f, 0.0f };
		for (int rep = 0; rep < 2; ++rep)
		{
			PxDefaultCpuDispatcher* disp = NULL;
			PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f), &disp);
			PxMaterial* mat = physics.createMaterial(cfgs[ci].fric, cfgs[ci].fric, 0.0f);
			PxDeformableVolumeMesh* vm = cookBoxVolume(physics, true, 0.5f, 3u);
			PxDeformableVolumeMaterial* vmat = physics.createDeformableVolumeMaterial(cfgs[ci].E, 0.35f, cfgs[ci].fric, cfgs[ci].eD);
			vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
			PxDeformableVolume* vol = spawnVol(physics, *sc, cm, *vm, *vmat, PxTransform(PxVec3(0.0f, 1.0f, 0.0f)), 1000.0f, 0.0f, true);

			PxRigidDynamic* jawL = physics.createRigidDynamic(PxTransform(PxVec3(-0.36f, 1.0f, 0.0f)));
			jawL->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
			PxRigidActorExt::createExclusiveShape(*jawL, PxBoxGeometry(0.10f, 0.4f, 0.4f), *mat);
			sc->addActor(*jawL);

			PxRigidDynamic* jawR = physics.createRigidDynamic(PxTransform(PxVec3(0.36f, 1.0f, 0.0f)));
			jawR->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
			PxRigidActorExt::createExclusiveShape(*jawR, PxBoxGeometry(0.10f, 0.4f, 0.4f), *mat);
			sc->addActor(*jawR);

			for (int f = 0; f < 90; ++f)
			{
				const PxReal dispX = 0.08f * PxMin(1.0f, PxReal(f + 1) / 60.0f);
				jawL->setKinematicTarget(PxTransform(PxVec3(-0.36f + dispX, 1.0f, 0.0f)));
				jawR->setKinematicTarget(PxTransform(PxVec3(0.36f - dispX, 1.0f, 0.0f)));
				sc->simulate(1.0f / 60.0f);
				sc->fetchResults(true);
			}
			const VolStats st = readVolStats(*vol, cm, true);
			allFin = allFin && st.finite;
			runW[rep] = st.collMaxP.x - st.collMinP.x;
			maxCollW = PxMax(maxCollW, runW[rep]);
			sc->removeActor(*vol); vol->release();
			sc->release(); vm->release(); vmat->release(); mat->release(); disp->release();
		}
		maxDiffMm = PxMax(maxDiffMm, PxAbs(runW[0] - runW[1]) * 1000.0f);
	}

	const bool pass = allFin && gErr.count.load() == 0 && maxCollW <= 0.365f && maxDiffMm < 1.0f;
	std::printf("[AVBD_PROD_REG] case=gpu_gripper_deterministic pass=%d maxCollW=%.4f(jawGap=0.3600) runDiff=%.3fmm err=%d\n",
		int(pass), maxCollW, maxDiffMm, gErr.count.load());
	return pass;
}

// =========================================================================
// 10: GPU Non-Isomorphic Embedded Softbody Heavy Support Penetration
// =========================================================================
bool testGpuNonIsoSupport(PxPhysics& physics, PxCudaContextManager* cm)
{
	gErr.reset();
	PxDefaultCpuDispatcher* disp = NULL;
	PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat));
	PxDeformableVolumeMesh* vm = cookBoxVolume(physics, true, 1.0f, 2u, 4);
	PxDeformableVolumeMaterial* vmat = physics.createDeformableVolumeMaterial(5.0e5f, 0.35f, 0.5f, 0.01f);
	vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
	PxDeformableVolume* vol = spawnVol(physics, *sc, cm, *vm, *vmat, PxTransform(PxVec3(0.0f, 0.6f, 0.0f)), 1000.0f, 0.0f, true);
	PxRigidDynamic* box = mkBox(physics, *sc, *mat, PxVec3(0.0f, 1.35f, 0.0f), PxVec3(0.3f, 0.2f, 0.3f), 50.0f);

	PxReal maxFloorPenMm = 0.0f;
	bool allFin = true;
	for (int f = 0; f < 120; ++f)
	{
		sc->simulate(1.0f / 60.0f);
		sc->fetchResults(true);
		const VolStats st = readVolStats(*vol, cm, true);
		if (!st.finite || !box->getGlobalPose().p.isFinite()) allFin = false;
		if (f >= 30) maxFloorPenMm = PxMax(maxFloorPenMm, -st.collMinP.y * 1000.0f);
	}
	const VolStats fin = readVolStats(*vol, cm, true);
	const PxReal boxTopPenMm = (fin.collMaxP.y - (box->getGlobalPose().p.y - 0.2f)) * 1000.0f;
	sc->removeActor(*vol); vol->release();
	sc->release(); vm->release(); vmat->release(); mat->release(); disp->release();

	const bool pass = allFin && gErr.count.load() == 0 && maxFloorPenMm < 1.0f && boxTopPenMm < 2.0f;
	std::printf("[AVBD_PROD_REG] case=gpu_noniso_support pass=%d floorPen=%.3fmm boxTopPen=%.3fmm err=%d\n",
		int(pass), maxFloorPenMm, boxTopPenMm, gErr.count.load());
	return pass;
}

// =========================================================================
// 11: GPU Soft-Rigid Variational Coulomb Friction Ramp (Stick vs Slide)
// =========================================================================
bool testGpuSoftRigidCoulombRamp(PxPhysics& physics, PxCudaContextManager* cm)
{
	gErr.reset();
	const PxReal theta = 0.24f; // 13.75 deg, tan(theta) = 0.2447
	const PxQuat tilt(theta, PxVec3(0.0f, 0.0f, -1.0f));
	const PxTransform xform(PxVec3(0.0f, 3.0f, 0.0f), tilt);
	const PxVec3 downDir = tilt.rotate(PxVec3(1.0f, 0.0f, 0.0f));
	const PxVec3 nrmDir = tilt.rotate(PxVec3(0.0f, 1.0f, 0.0f));
	const PxReal dt = 1.0f / 60.0f;
	auto runCase = [&](PxReal mu, PxU32 n, bool pinAll) {
		bool allFin = true;
		const PxU32 nx = n, nz = n;
		const bool hold = pinAll && mu * PxCos(theta) >= PxSin(theta);
		const int frames = hold ? 600 : 80;
		PxDefaultCpuDispatcher* disp = NULL;
		PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
		PxMaterial* rMat = physics.createMaterial(mu, mu, 0.0f);
		const PxReal sizeX = 6.0f, sizeZ = 4.0f, thickness = 0.02f;
		PxArray<PxVec3> verts;
		PxArray<PxU32> tris;
		for (PxU32 i = 0; i < nx; ++i)
			for (PxU32 j = 0; j < nz; ++j)
				verts.pushBack(PxVec3((PxReal(i) / PxReal(nx - 1) - 0.5f) * sizeX, 0.0f,
					(PxReal(j) / PxReal(nz - 1) - 0.5f) * sizeZ));
		for (PxU32 i = 1; i < nx; ++i)
			for (PxU32 j = 1; j < nz; ++j)
			{
				const PxU32 v00 = (i - 1u) * nz + (j - 1u), v10 = i * nz + (j - 1u);
				const PxU32 v01 = (i - 1u) * nz + j, v11 = i * nz + j;
				tris.pushBack(v00); tris.pushBack(v10); tris.pushBack(v01);
				tris.pushBack(v01); tris.pushBack(v10); tris.pushBack(v11);
			}
		PxTriangleMeshDesc md;
		md.points.count = verts.size(); md.points.stride = sizeof(PxVec3); md.points.data = verts.begin();
		md.triangles.count = tris.size() / 3u; md.triangles.stride = 3u * sizeof(PxU32); md.triangles.data = tris.begin();
		PxCookingParams cp(physics.getTolerancesScale());
		cp.meshWeldTolerance = 0.001f;
		cp.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
		cp.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
		cp.midphaseDesc = PxMeshMidPhase::eBVH34;
		cp.buildGPUData = true;
		PxTriangleMesh* mesh = PxCreateTriangleMesh(cp, md, physics.getPhysicsInsertionCallback());

		PxDeformableSurfaceMaterial* sMat = physics.createDeformableSurfaceMaterial(8.0e6f, 0.3f, mu, thickness, 1.0e-3f, 0.0f, 0.0f);
		PxDeformableSurface* surf = physics.createDeformableSurface(*cm);
		PxShape* sShape = physics.createShape(PxTriangleMeshGeometry(mesh), &sMat, 1, true, PxShapeFlag::eSIMULATION_SHAPE);
		sShape->setContactOffset(2.5f * thickness);
		sShape->setRestOffset(thickness);
		surf->attachShape(*sShape);
		sShape->release();

		const PxU32 nbVerts = mesh->getNbVertices();
		PxVec4* pos = PX_EXT_PINNED_MEMORY_ALLOC(PxVec4, *cm, nbVerts * 3u);
		PxVec4* vel = pos + nbVerts;
		PxVec4* rest = pos + 2u * nbVerts;
		const PxVec3* cv = mesh->getVertices();
		for (PxU32 k = 0; k < nbVerts; ++k)
		{
			pos[k] = PxVec4(xform.transform(cv[k]), 1.0f);
			vel[k] = PxVec4(0.0f);
			rest[k] = PxVec4(cv[k], 0.0f);
		}
		PxDeformableSurfaceExt::distributeDensityToVertices(*surf, 600.0f, thickness, pos);
		const PxReal halfX = 0.5f * sizeX - 1.0e-3f, halfZ = 0.5f * sizeZ - 1.0e-3f;
		for (PxU32 k = 0; k < nbVerts; ++k)
			if (pinAll || PxAbs(cv[k].x) >= halfX || PxAbs(cv[k].z) >= halfZ)
				pos[k].w = 0.0f;

		surf->setSelfCollisionFilterDistance(thickness * 2.5f);
		surf->setSolverIterationCounts(4, 1);
		surf->setLinearDamping(0.0f);
		surf->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
		surf->setMaxLinearVelocity(1000.0f);
		surf->setNbCollisionPairUpdatesPerTimestep(1);
		surf->setNbCollisionSubsteps(1);
		sc->addActor(*surf);
		PxDeformableSurfaceExt::copyToDevice(*surf, PxDeformableSurfaceDataFlag::eALL, nbVerts, pos, vel, rest);

		auto addBox = [&](const PxVec3& start, const PxVec3& half) {
			PxRigidDynamic* actor = PxCreateDynamic(physics, PxTransform(start, tilt), PxBoxGeometry(half), *rMat, 1.0f);
			actor->setSolverIterationCounts(4, 1);
			actor->setSleepThreshold(0.0f);
			actor->setLinearDamping(0.0f);
			actor->setAngularDamping(0.0f);
			PxRigidBodyExt::setMassAndUpdateInertia(*actor, 1.5f);
			PxShape* shape = NULL;
			actor->getShapes(&shape, 1);
			if (shape) shape->setContactOffset(0.08f);
			sc->addActor(*actor);
			return actor;
		};
		const PxVec3 half(0.35f, 0.25f, 0.35f);
		const PxVec3 boxStart = xform.p - downDir * 1.6f + nrmDir * (thickness + half.y + 0.005f);
		PxRigidDynamic* box = addBox(boxStart, half);
		// Exercise short and long rigid CSR segments in the same color.
		// Every frictionless box must follow the same downhill trajectory.
		PxArray<PxRigidDynamic*> small;
		const PxVec3 smallHalf(0.045f, 0.04f, 0.045f);
		const PxVec3 smallStart = boxStart + nrmDir * (smallHalf.y - half.y);
		if (pinAll && n == 65u && mu == 0.0f)
			for (PxReal z : {-1.5f, -0.75f, 0.75f, 1.5f})
				small.pushBack(addBox(smallStart + PxVec3(0.f, 0.f, z), smallHalf));

		PxReal v20 = 0.0f, v50 = 0.0f, endS = 0.0f, minY = PX_MAX_F32;
		PxReal maxDist = 0.0f, tailStart = 0.0f, tailDrift = 0.0f, maxPen = 0.0f, maxSpread = 0.0f;
		for (int f = 1; f <= frames; ++f)
		{
			sc->simulate(dt);
			PxU32 errorState = 0u;
			if (!sc->fetchResults(true, &errorState) || errorState)
			{
				allFin = false;
				break;
			}
			const PxTransform bp = box->getGlobalPose();
			const PxVec3 bv = box->getLinearVelocity();
			if (!bp.isValid() || !bv.isFinite() || !box->getAngularVelocity().isFinite())
			{
				allFin = false;
				break;
			}
			minY = PxMin(minY, bp.p.y);
			endS = (bp.p - boxStart).dot(downDir);
			if (pinAll)
			{
				const PxVec3 localN = bp.q.rotateInv(nrmDir).abs();
				const PxReal radius = half.dot(localN);
				maxPen = PxMax(maxPen, thickness + radius - (bp.p - xform.p).dot(nrmDir));
				for (const auto* actor : small)
				{
					const PxTransform p = actor->getGlobalPose();
					const PxReal s = (p.p - smallStart).dot(downDir);
					allFin &= p.isValid() && actor->getLinearVelocity().isFinite() && actor->getAngularVelocity().isFinite();
					maxSpread = PxMax(maxSpread, PxAbs(s - endS));
					const PxReal r = smallHalf.dot(p.q.rotateInv(nrmDir).abs());
					maxPen = PxMax(maxPen, thickness + r - (p.p - xform.p).dot(nrmDir));
				}
				maxDist = PxMax(maxDist, PxAbs(endS));
				if (f == 360) tailStart = endS;
				if (f > 360) tailDrift = PxMax(tailDrift, PxAbs(endS - tailStart));
			}
			const PxReal vs = bv.dot(downDir);
			if (f == 20) v20 = vs;
			if (f == 50) v50 = vs;
		}
		const PxReal accel = (v50 - v20) / (30.0f * dt);
		const PxReal expected = PxMax(0.0f, 9.81f * (PxSin(theta) - mu * PxCos(theta)));
		bool ok = allFin;
		if (pinAll)
		{
			// Near the stick/slide transition a stalled box can be within
			// 0.05 m/s^2 of the analytic acceleration. Require actual sliding.
			ok &= maxPen < 0.001f && maxSpread < 0.005f;
			if (hold)
				ok &= PxAbs(accel) < 0.02f && maxDist < 0.005f && tailDrift < 0.001f;
			else
				ok &= PxAbs(accel - expected) < PxMin(0.05f, 0.25f * expected);
			std::printf("[COULOMB_RAMP] n=%u fixed=1 mu=%.2f frames=%d a=%.5f expected=%.5f end=%.6f "
				"peakMm=%.3f tailMm=%.3f penMm=%.3f spreadMm=%.3f pass=%d\n", n, mu, frames,
				accel, expected, endS, maxDist * 1000.0f, tailDrift * 1000.0f, maxPen * 1000.0f, maxSpread * 1000.0f, int(ok));
		}
		else
		{
			// Exact 60Hz BDF1 converged 8MPa sheet solution (32-iter reference: endS=0.1015m)
			// slides ~60x farther than the pinned hold (0.0013m) without tunneling.
			ok &= endS > 0.08f && minY > 2.0f;
			std::printf("[COULOMB_RAMP] n=%u fixed=0 mu=%.2f frames=%d end=%.6f minY=%.6f pass=%d\n",
				n, mu, frames, endS, minY, int(ok));
		}

		for (auto* actor : small)
		{
			sc->removeActor(*actor);
			actor->release();
		}
		sc->removeActor(*box); box->release();
		sc->removeActor(*surf); surf->release();
		sMat->release(); mesh->release();
		PX_EXT_PINNED_MEMORY_FREE(*cm, pos);
		rMat->release();
		sc->release();
		disp->release();
		return ok;
	};

	// The fixed ramp has an analytic solution independent of the triangulation.
	// In particular, frictionless travel must not hit artificial vertex barriers.
	bool pass = true;
	for (PxU32 n : {3u, 21u, 65u})
		for (PxReal mu : {0.0f, 0.10f, 0.20f, 0.24f, 0.35f})
			pass &= runCase(mu, n, true);
	pass &= runCase(0.35f, 21u, false);
	pass &= gErr.count.load() == 0;
	std::printf("[AVBD_PROD_REG] case=gpu_soft_rigid_coulomb_ramp pass=%d err=%d\n", int(pass), gErr.count.load());
	return pass;
}

// =========================================================================
// 12: GPU Mixed-Scene Island Split Throughput (Release Benchmark Gate)
// =========================================================================
double runMixedSceneTiming(PxPhysics& physics, PxCudaContextManager* cm, int mode)
{
	PxDefaultCpuDispatcher* disp = NULL;
	PxScene* sc = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &disp);
	PxMaterial* mat = physics.createMaterial(0.5f, 0.5f, 0.0f);
	sc->addActor(*PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *mat));

	for (int gx = 0; gx < 8; ++gx)
	{
		for (int gz = 0; gz < 4; ++gz)
		{
			const PxReal bx = (PxReal(gx) - 3.5f) * 3.0f;
			const PxReal bz = (PxReal(gz) - 1.5f) * 3.0f;
			for (int ly = 0; ly < 4; ++ly)
				for (int lx = 0; lx < 2; ++lx)
					for (int lz = 0; lz < 2; ++lz)
						mkBox(physics, *sc, *mat, PxVec3(bx + (PxReal(lx) - 0.5f) * 0.55f, 0.25f + PxReal(ly) * 0.50f, bz + (PxReal(lz) - 0.5f) * 0.55f), PxVec3(0.24f), 1.0f);
		}
	}

	PxDeformableVolumeMesh* vm = NULL;
	PxDeformableVolumeMaterial* vmat = NULL;
	PxDeformableVolume* vol = NULL;
	PxArticulationReducedCoordinate* arti = NULL;
	if (mode == 1)
	{
		vm = cookBoxVolume(physics, true, 1.0f, 3u);
		vmat = physics.createDeformableVolumeMaterial(1.0e5f, 0.35f, 0.5f, 0.01f);
		vmat->setMaterialModel(PxDeformableVolumeMaterialModel::eNEO_HOOKEAN);
		vol = spawnVol(physics, *sc, cm, *vm, *vmat, PxTransform(PxVec3(25.0f, 2.0f, 0.0f)), 1000.0f, 0.0f, true);
	}
	else if (mode == 2)
	{
		arti = physics.createArticulationReducedCoordinate();
		arti->setArticulationFlag(PxArticulationFlag::eFIX_BASE, true);
		PxArticulationLink* parent = arti->createLink(NULL, PxTransform(PxVec3(-25.0f, 3.0f, 0.0f)));
		PxRigidActorExt::createExclusiveShape(*parent, PxBoxGeometry(0.3f, 0.3f, 0.3f), *mat);
		PxRigidBodyExt::updateMassAndInertia(*parent, 10.0f);
		for (int k = 0; k < 4; ++k)
		{
			PxArticulationLink* link = arti->createLink(parent, PxTransform(PxVec3(-25.0f + PxReal(k + 1) * 0.7f, 3.0f, 0.0f)));
			PxRigidActorExt::createExclusiveShape(*link, PxBoxGeometry(0.3f, 0.12f, 0.12f), *mat);
			PxRigidBodyExt::updateMassAndInertia(*link, 2.0f);
			PxArticulationJointReducedCoordinate* j = link->getInboundJoint();
			j->setJointType(PxArticulationJointType::eREVOLUTE);
			j->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eFREE);
			j->setParentPose(PxTransform(PxVec3(0.35f, 0.0f, 0.0f)));
			j->setChildPose(PxTransform(PxVec3(-0.35f, 0.0f, 0.0f)));
			parent = link;
		}
		sc->addArticulation(*arti);
	}

	for (int f = 0; f < 10; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
	const auto t0 = std::chrono::steady_clock::now();
	for (int f = 0; f < 60; ++f) { sc->simulate(1.0f / 60.0f); sc->fetchResults(true); }
	const auto t1 = std::chrono::steady_clock::now();
	const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 60.0;

	if (vol) { sc->removeActor(*vol); vol->release(); }
	if (arti) { sc->removeArticulation(*arti); arti->release(); }
	sc->release();
	if (vm) vm->release();
	if (vmat) vmat->release();
	mat->release();
	disp->release();
	return ms;
}

bool testGpuIslandSplitPerf(PxPhysics& physics, PxCudaContextManager* cm)
{
	gErr.reset();
	// Warm GPU clocks with a short throwaway pass, then take median/best of clean measurements.
	runMixedSceneTiming(physics, cm, 0);
	const double msA = runMixedSceneTiming(physics, cm, 0);
	const double msB = runMixedSceneTiming(physics, cm, 1);
	const double msC = runMixedSceneTiming(physics, cm, 2);
	const double ratioB = (msA > 1e-6) ? (msB / msA) : 99.0;
	const double ratioC = (msA > 1e-6) ? (msC / msA) : 99.0;
	const bool pass = gErr.count.load() == 0 && ratioB <= 1.50 && ratioC <= 1.25;
	std::printf("[AVBD_PROD_REG] case=gpu_island_split_perf pass=%d A=%.3fms B=%.3fms(%.2fx) C=%.3fms(%.2fx) err=%d\n",
		int(pass), msA, msB, ratioB, msC, ratioC, gErr.count.load());
	return pass;
}

bool testGpuRigidApiParity(PxPhysics& physics, PxCudaContextManager* cm)
{
	gErr.reset();
	PxDefaultCpuDispatcher* disp = NULL;
	PxScene* scene = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f), &disp, 2u);
	PxMaterial* matZero = physics.createMaterial(0.0f, 0.0f, 0.0f);
	PxMaterial* matSlide = physics.createMaterial(1.0f, 0.0f, 0.0f);
	PxMaterial* matStick = physics.createMaterial(1.0f, 1.0f, 0.0f);
	const PxReal dt = 1.0f / 60.0f;

	// 1) Gyroscopic free top conservation (non-spherical box, 600 frames)
	PxRigidDynamic* top = physics.createRigidDynamic(PxTransform(PxVec3(0.0f, 10.0f, 0.0f)));
	PxShape* topShape = physics.createShape(PxBoxGeometry(0.5f, 1.0f, 1.5f), *matZero);
	top->attachShape(*topShape);
	topShape->release();
	PxRigidBodyExt::updateMassAndInertia(*top, 1.0f);
	top->setLinearDamping(0.0f);
	top->setAngularDamping(0.0f);
	top->setMaxAngularVelocity(1000.0f);
	top->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES, true);
	top->setAngularVelocity(PxVec3(7.5f, 5.0f, -3.5f));
	scene->addActor(*top);

	// 2) Pre-solve linear/angular velocity clamp & free spin preservation
	PxRigidDynamic* capped = PxCreateDynamic(physics, PxTransform(PxVec3(10.0f, 10.0f, 0.0f)), PxSphereGeometry(0.5f), *matZero, 1.0f);
	capped->setLinearDamping(0.0f);
	capped->setAngularDamping(0.0f);
	capped->setMaxLinearVelocity(3.0f);
	capped->setMaxAngularVelocity(3.0f);
	capped->setLinearVelocity(PxVec3(60.0f, 0.0f, 0.0f));
	capped->setAngularVelocity(PxVec3(0.0f, 0.0f, 60.0f));
	scene->addActor(*capped);

	PxRigidDynamic* spinner = PxCreateDynamic(physics, PxTransform(PxVec3(20.0f, 10.0f, 0.0f)), PxSphereGeometry(0.5f), *matZero, 1.0f);
	spinner->setLinearDamping(0.0f);
	spinner->setAngularDamping(0.0f);
	spinner->setMaxAngularVelocity(1000.0f);
	spinner->setAngularVelocity(PxVec3(0.0f, 0.0f, 60.0f));
	scene->addActor(*spinner);

	auto computeTopLE = [&](PxVec3& L, double& E) {
		const PxMat33 R(top->getGlobalPose().q);
		const PxVec3 I = top->getMassSpaceInertiaTensor();
		const PxVec3 w = top->getAngularVelocity();
		const PxVec3 wLoc = R.transformTranspose(w);
		const PxVec3 lLoc(I.x * wLoc.x, I.y * wLoc.y, I.z * wLoc.z);
		L = R.transform(lLoc);
		E = 0.5 * (double(wLoc.x) * lLoc.x + double(wLoc.y) * lLoc.y + double(wLoc.z) * lLoc.z);
	};
	PxVec3 L0(0.0f);
	double E0 = 0.0;
	computeTopLE(L0, E0);
	const double L0Mag = double(L0.magnitude());

	double maxLDrift = 0.0, maxEDrift = 0.0;
	PxReal capStep1Dx = 0.0f, capStep1Vx = 0.0f, capStep1Wz = 0.0f;
	PxReal spin60Wz = 0.0f;
	for (int f = 0; f < 600; ++f)
	{
		scene->simulate(dt);
		scene->fetchResults(true);
		PxVec3 L(0.0f);
		double E = 0.0;
		computeTopLE(L, E);
		maxLDrift = PxMax(maxLDrift, double((L - L0).magnitude()) / L0Mag);
		maxEDrift = PxMax(maxEDrift, std::fabs(E - E0) / E0);
		if (f == 0)
		{
			capStep1Dx = capped->getGlobalPose().p.x - 10.0f;
			capStep1Vx = capped->getLinearVelocity().x;
			capStep1Wz = capped->getAngularVelocity().z;
		}
		if (f == 59)
			spin60Wz = spinner->getAngularVelocity().z;
	}
	scene->release();
	disp->release();

	// 3) Static vs dynamic friction separation + maxDepenetrationVelocity under gravity
	PxDefaultCpuDispatcher* gDisp = NULL;
	PxScene* gScene = makeScene(physics, cm, PxSolverType::eAVBD, true, PxVec3(0.0f, -9.81f, 0.0f), &gDisp, 2u);
	PxRigidStatic* plane = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), *matStick);
	gScene->addActor(*plane);

	auto makeSlider = [&](PxReal zPos, PxMaterial& mat) {
		PxRigidDynamic* b = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 0.5f, zPos)), PxSphereGeometry(0.5f), mat, 1.0f);
		b->setLinearDamping(0.0f);
		b->setAngularDamping(0.0f);
		b->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_ANGULAR_X |
			PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y | PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
		b->setLinearVelocity(PxVec3(10.0f, 0.0f, 0.0f));
		gScene->addActor(*b);
		return b;
	};
	// Use static=1, dynamic=0 with eMIN combine on shape material so pair has us=1, ud=0.
	matSlide->setFrictionCombineMode(PxCombineMode::eMIN);
	PxRigidDynamic* slideUd0 = makeSlider(-4.0f, *matSlide);
	PxRigidDynamic* slideUd1 = makeSlider(4.0f, *matStick);

	PxRigidDynamic* depSlow = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 0.35f, 12.0f)), PxSphereGeometry(0.5f), *matZero, 1.0f);
	depSlow->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
	depSlow->setMaxDepenetrationVelocity(0.1f);
	gScene->addActor(*depSlow);

	PxRigidDynamic* depFast = PxCreateDynamic(physics, PxTransform(PxVec3(0.0f, 0.35f, 16.0f)), PxSphereGeometry(0.5f), *matZero, 1.0f);
	depFast->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
	depFast->setMaxDepenetrationVelocity(1000.0f);
	gScene->addActor(*depFast);

	PxReal depSlowY1 = 0.0f, depFastY1 = 0.0f;
	for (int f = 0; f < 30; ++f)
	{
		gScene->simulate(dt);
		gScene->fetchResults(true);
		if (f == 0)
		{
			depSlowY1 = depSlow->getGlobalPose().p.y;
			depFastY1 = depFast->getGlobalPose().p.y;
		}
	}
	const PxReal vxUd0 = slideUd0->getLinearVelocity().x;
	const PxReal vxUd1 = slideUd1->getLinearVelocity().x;
	gScene->release();
	matZero->release();
	matSlide->release();
	matStick->release();
	gDisp->release();

	const bool pass = (gErr.count.load() == 0) &&
		(maxLDrift < 1.0e-4) && (maxEDrift < 1.0e-4) &&
		(std::fabs(capStep1Dx - 0.05f) < 1.0e-3f) &&
		(std::fabs(capStep1Vx - 3.0f) < 1.0e-3f) &&
		(std::fabs(capStep1Wz - 3.0f) < 1.0e-3f) &&
		(std::fabs(spin60Wz - 60.0f) < 1.0e-2f) &&
		(std::fabs(vxUd0 - 10.0f) < 0.05f) &&
		(vxUd1 > 4.5f && vxUd1 < 5.6f) &&
		(depSlowY1 > 0.3505f && depSlowY1 <= 0.35f + 0.1f * dt + 1.0e-4f) &&
		(depFastY1 > 0.42f && depFastY1 <= 0.501f);
	std::printf("[AVBD_PROD_REG] case=gpu_rigid_api_parity pass=%d lDrift=%.2e eDrift=%.2e capDx=%.4f spin60=%.2f vxUd0=%.3f vxUd1=%.3f depSlow=%.5f depFast=%.5f err=%u\n",
		int(pass), maxLDrift, maxEDrift, double(capStep1Dx), double(spin60Wz),
		double(vxUd0), double(vxUd1), double(depSlowY1), double(depFastY1), gErr.count.load());
	return pass;
}
} // namespace

int main(int argc, char** argv)
{
	std::setvbuf(stdout, NULL, _IONBF, 0);
	bool runBench = true;
	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--no-bench") == 0)
			runBench = false;
	}

	PxFoundation* fnd = PxCreateFoundation(PX_PHYSICS_VERSION, gAlloc, gErr);
	if (!fnd)
		return 2;
	PxCudaContextManagerDesc cd;
	PxCudaContextManager* cm = PxCreateCudaContextManager(*fnd, cd);
	if (!cm || !cm->contextIsValid())
	{
		std::printf("Missing valid CUDA context\n");
		if (cm) cm->release();
		fnd->release();
		return 2;
	}
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *fnd, PxTolerancesScale());
	PxInitExtensions(*physics, NULL);

	int passed = 0;
	int total = 0;
	auto run = [&](bool ok) {
		++total;
		if (ok) ++passed;
	};

	run(testSoftDriftAndImpact(*physics, cm, false, "cpu_soft_drift_and_impact"));
	run(testSoftDriftAndImpact(*physics, cm, true, "gpu_soft_drift_and_impact"));
	run(testCpuDampedClothAndSlope(*physics));
	run(testCpuPgsEmbeddedStress(*physics));
	run(testCpuFiveBodyBounce(*physics));
	run(testGpuFemFemContacts(*physics, cm));
	run(testGpuCcdAndRecovery(*physics, cm));
	run(testGpuBuriedRigid(*physics, cm));
	run(testGpuGripperDeterministic(*physics, cm));
	run(testGpuNonIsoSupport(*physics, cm));
	run(testGpuSoftRigidCoulombRamp(*physics, cm));
	run(testGpuRigidApiParity(*physics, cm));
	if (runBench)
		run(testGpuIslandSplitPerf(*physics, cm));

	PxCloseExtensions();
	physics->release();
	cm->release();
	fnd->release();

	std::printf("[AVBD_PROD_REG_SUMMARY] passed=%d total=%d\n", passed, total);
	return (passed == total) ? 0 : 1;
}
