// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// High-throughput batched multi-environment GPU benchmark (Isaac Lab / Newton scale):
// Compares GPU AVBD vs GPU TGS across 256 / 512 / 1024 parallel independent environments
// using PhysX Direct GPU API:
//   1) mc_4bar_N       : N parallel 4-bar closed-loop D6 mechanisms + ground contact
//   2) mc_arm_cargo_N  : N parallel 6-link MC revolute/spherical arms + dynamic cargo
//   3) rc_walker_N     : N parallel 9-link Featherstone RC quadrupeds with PD drives on floor
//   4) rc_coupled_N    : N parallel 4-link Featherstone RC arms + dynamic box + D6 payload

#include "PxPhysicsAPI.h"
#include "PxDirectGPUAPI.h"
#include "gpu/PxGpu.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "extensions/PxD6Joint.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

struct BenchConfig
{
	std::string filter = "all";
	int warmup = 15;
	int steps = 60;
	bool compareTgs = true;
	bool directGpu = true;
	bool sanitizerMode = false;
};

struct BenchResult
{
	std::string name;
	std::string solver;
	PxU32 numEnvs = 0;
	double p50Ms = 0.0;
	double p95Ms = 0.0;
	double meanMs = 0.0;
	double envsPerSec = 0.0;
	double maxErr = 0.0;
	unsigned errors = 0;
	bool pass = false;
};

PxSceneDesc makeBenchSceneDesc(PxPhysics& physics, PxCpuDispatcher* disp, PxCudaContextManager* cuda,
	PxSolverType::Enum solverType, bool directGpu, PxU32 numEnvs)
{
	PxSceneDesc desc(physics.getTolerancesScale());
	desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	desc.cpuDispatcher = disp;
	desc.filterShader = PxDefaultSimulationFilterShader;
	desc.solverType = solverType;
	desc.cudaContextManager = cuda;
	desc.broadPhaseType = PxBroadPhaseType::eGPU;
	desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS;
	desc.flags |= PxSceneFlag::eDISABLE_SLEEPING;
	if (directGpu)
		desc.flags |= PxSceneFlag::eENABLE_DIRECT_GPU_API;
	desc.gpuDynamicsConfig.maxRigidContactCount = PxMax<PxU32>(512u * 1024u, numEnvs * 256u);
	desc.gpuDynamicsConfig.maxRigidPatchCount = PxMax<PxU32>(128u * 1024u, numEnvs * 64u);
	desc.gpuDynamicsConfig.foundLostPairsCapacity = PxMax<PxU32>(256u * 1024u, numEnvs * 128u);
	desc.gpuDynamicsConfig.heapCapacity = 256u * 1024u * 1024u;
	desc.gpuDynamicsConfig.tempBufferCapacity = 64u * 1024u * 1024u;
	desc.gpuMaxNumPartitions = 8;
	return desc;
}

double percentile(std::vector<double> v, double p)
{
	if (v.empty()) return 0.0;
	std::sort(v.begin(), v.end());
	const size_t idx = std::min(v.size() - 1u, size_t(std::floor(p * double(v.size() - 1u))));
	return v[idx];
}

// Compute grid origin for env e (well-separated so environments are strictly independent!)
PxVec3 envOrigin(PxU32 e, PxReal spacing)
{
	const PxU32 cols = 32u;
	const PxU32 ix = e % cols;
	const PxU32 iz = e / cols;
	return PxVec3(PxReal(ix) * spacing, 0.0f, PxReal(iz) * spacing);
}

bool readbackActorPoses(PxScene& scene, PxCudaContextManager& cuda, bool directGpu,
	const std::vector<PxRigidDynamic*>& actors, std::vector<PxTransform>& outPoses)
{
	outPoses.resize(actors.size());
	if (!directGpu)
	{
		for (size_t i = 0; i < actors.size(); ++i)
			outPoses[i] = actors[i]->getGlobalPose();
		return true;
	}
	const PxU32 n = PxU32(actors.size());
	if (n == 0u) return true;
	std::vector<PxRigidDynamicGPUIndex> gpuIdx(n);
	for (PxU32 i = 0; i < n; ++i)
		gpuIdx[i] = actors[i]->getGPUIndex();

	PxScopedCudaLock lock(cuda);
	PxCudaContext* ctx = cuda.getCudaContext();
	CUdeviceptr idxD = 0, dataD = 0;
	if (ctx->memAlloc(&idxD, size_t(n) * sizeof(PxRigidDynamicGPUIndex)) != 0 ||
		ctx->memAlloc(&dataD, size_t(n) * sizeof(PxTransform)) != 0)
	{
		if (idxD) ctx->memFree(idxD);
		if (dataD) ctx->memFree(dataD);
		return false;
	}
	ctx->memcpyHtoD(idxD, gpuIdx.data(), size_t(n) * sizeof(PxRigidDynamicGPUIndex));
	ctx->streamSynchronize(NULL);
	CUevent doneEv = NULL;
	ctx->eventCreate(&doneEv, 0x2u);
	const bool ok = scene.getDirectGPUAPI().getRigidDynamicData(
		reinterpret_cast<void*>(dataD),
		reinterpret_cast<const PxRigidDynamicGPUIndex*>(idxD),
		PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE, n, NULL, doneEv);
	ctx->eventSynchronize(doneEv);
	ctx->memcpyDtoH(outPoses.data(), dataD, size_t(n) * sizeof(PxTransform));
	ctx->eventDestroy(doneEv);
	ctx->memFree(idxD);
	ctx->memFree(dataD);
	return ok;
}

bool readbackArtiRootPoses(PxScene& scene, PxCudaContextManager& cuda, bool directGpu,
	const std::vector<PxArticulationReducedCoordinate*>& artis, std::vector<PxTransform>& outPoses)
{
	outPoses.resize(artis.size());
	if (!directGpu)
	{
		for (size_t i = 0; i < artis.size(); ++i)
			outPoses[i] = artis[i]->getRootGlobalPose();
		return true;
	}
	const PxU32 n = PxU32(artis.size());
	if (n == 0u) return true;
	std::vector<PxArticulationGPUIndex> gpuIdx(n);
	for (PxU32 i = 0; i < n; ++i)
		gpuIdx[i] = artis[i]->getGPUIndex();

	PxScopedCudaLock lock(cuda);
	PxCudaContext* ctx = cuda.getCudaContext();
	CUdeviceptr idxD = 0, dataD = 0;
	if (ctx->memAlloc(&idxD, size_t(n) * sizeof(PxArticulationGPUIndex)) != 0 ||
		ctx->memAlloc(&dataD, size_t(n) * sizeof(PxTransform)) != 0)
	{
		if (idxD) ctx->memFree(idxD);
		if (dataD) ctx->memFree(dataD);
		return false;
	}
	ctx->memcpyHtoD(idxD, gpuIdx.data(), size_t(n) * sizeof(PxArticulationGPUIndex));
	ctx->streamSynchronize(NULL);
	CUevent doneEv = NULL;
	ctx->eventCreate(&doneEv, 0x2u);
	const bool ok = scene.getDirectGPUAPI().getArticulationData(
		reinterpret_cast<void*>(dataD),
		reinterpret_cast<const PxArticulationGPUIndex*>(idxD),
		PxArticulationGPUAPIReadType::eROOT_GLOBAL_POSE, n, NULL, doneEv);
	ctx->eventSynchronize(doneEv);
	ctx->memcpyDtoH(outPoses.data(), dataD, size_t(n) * sizeof(PxTransform));
	ctx->eventDestroy(doneEv);
	ctx->memFree(idxD);
	ctx->memFree(dataD);
	return ok;
}

// 1. N parallel 4-bar closed-loop D6 mechanisms (4 bodies + 4 revolute D6 joints + 1 floor contact cube = 5 bodies/env)
BenchResult runMc4BarBench(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, PxSolverType::Enum solverType,
	PxU32 numEnvs, const BenchConfig& cfg)
{
	BenchResult res;
	res.name = "mc_4bar_" + std::to_string(numEnvs);
	res.solver = (solverType == PxSolverType::eAVBD) ? "GPU_AVBD" : "GPU_TGS";
	res.numEnvs = numEnvs;
	const unsigned err0 = errors.count.load();

	PxScene* scene = physics.createScene(makeBenchSceneDesc(physics, disp, cuda, solverType, cfg.directGpu, numEnvs));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	std::vector<PxRigidDynamic*> allBodies;
	std::vector<PxD6Joint*> allJoints;
	allBodies.reserve(size_t(numEnvs) * 4u);
	allJoints.reserve(size_t(numEnvs) * 4u);

	struct LoopRef { PxU32 idxA, idxB; PxVec3 locA, locB; };
	std::vector<LoopRef> loopChecks;
	loopChecks.reserve(numEnvs);

	const PxReal L = 0.6f;
	for (PxU32 e = 0; e < numEnvs; ++e)
	{
		const PxVec3 o = envOrigin(e, 4.0f) + PxVec3(0.0f, 1.5f, 0.0f);
		// Closed 4-bar: left crank (A), top coupler (B), right rocker (C), plus hanging pendulum (D)
		PxRigidDynamic* bA = PxCreateDynamic(physics, PxTransform(o + PxVec3(-L * 0.5f, L * 0.5f, 0.0f)), PxBoxGeometry(0.06f, L * 0.5f, 0.06f), mat, 1.0f);
		PxRigidDynamic* bB = PxCreateDynamic(physics, PxTransform(o + PxVec3(0.0f, L, 0.0f)), PxBoxGeometry(L * 0.5f, 0.06f, 0.06f), mat, 1.0f);
		PxRigidDynamic* bC = PxCreateDynamic(physics, PxTransform(o + PxVec3(L * 0.5f, L * 0.5f, 0.0f)), PxBoxGeometry(0.06f, L * 0.5f, 0.06f), mat, 1.0f);
		PxRigidDynamic* bD = PxCreateDynamic(physics, PxTransform(o + PxVec3(0.0f, 0.25f, 0.0f)), PxBoxGeometry(0.18f, 0.18f, 0.18f), mat, 1.0f);
		bA->setSolverIterationCounts(8, 1); bB->setSolverIterationCounts(8, 1);
		bC->setSolverIterationCounts(8, 1); bD->setSolverIterationCounts(8, 1);
		PxRigidBodyExt::setMassAndUpdateInertia(*bA, 1.5f);
		PxRigidBodyExt::setMassAndUpdateInertia(*bB, 1.5f);
		PxRigidBodyExt::setMassAndUpdateInertia(*bC, 1.5f);
		PxRigidBodyExt::setMassAndUpdateInertia(*bD, 2.0f);
		bB->setLinearVelocity(PxVec3(1.5f * ((e & 1u) ? 1.0f : -1.0f), 0.0f, 0.0f));
		scene->addActor(*bA); scene->addActor(*bB); scene->addActor(*bC); scene->addActor(*bD);

		const PxU32 baseIdx = PxU32(allBodies.size());
		allBodies.push_back(bA); allBodies.push_back(bB); allBodies.push_back(bC); allBodies.push_back(bD);

		auto makeRevoluteZ = [&](PxRigidActor* a0, const PxTransform& t0, PxRigidActor* a1, const PxTransform& t1) {
			PxD6Joint* j = PxD6JointCreate(physics, a0, t0, a1, t1);
			j->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE); // free rotation around Z
			allJoints.push_back(j);
			return j;
		};
		makeRevoluteZ(NULL, PxTransform(o + PxVec3(-L * 0.5f, 0.0f, 0.0f)), bA, PxTransform(PxVec3(0.0f, -L * 0.5f, 0.0f)));
		makeRevoluteZ(bA, PxTransform(PxVec3(0.0f, L * 0.5f, 0.0f)), bB, PxTransform(PxVec3(-L * 0.5f, 0.0f, 0.0f)));
		makeRevoluteZ(bB, PxTransform(PxVec3(L * 0.5f, 0.0f, 0.0f)), bC, PxTransform(PxVec3(0.0f, L * 0.5f, 0.0f)));
		makeRevoluteZ(NULL, PxTransform(o + PxVec3(L * 0.5f, 0.0f, 0.0f)), bC, PxTransform(PxVec3(0.0f, -L * 0.5f, 0.0f)));
		loopChecks.push_back({ baseIdx + 1u, baseIdx + 2u, PxVec3(L * 0.5f, 0.0f, 0.0f), PxVec3(0.0f, L * 0.5f, 0.0f) });
	}

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	for (int f = 0; f < cfg.warmup && ok; ++f)
	{
		scene->simulate(dt);
		PxU32 err = 0;
		ok &= scene->fetchResults(true, &err) && err == 0u;
	}
	std::vector<double> times;
	times.reserve(size_t(cfg.steps));
	for (int f = 0; f < cfg.steps && ok; ++f)
	{
		const auto t0 = std::chrono::steady_clock::now();
		scene->simulate(dt);
		PxU32 err = 0;
		ok &= scene->fetchResults(true, &err) && err == 0u;
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		times.push_back(ms);
	}

	std::vector<PxTransform> poses;
	ok &= readbackActorPoses(*scene, *cuda, cfg.directGpu, allBodies, poses);
	bool finite = true;
	double maxErr = 0.0;
	for (const auto& tr : poses) finite &= tr.isFinite();
	for (const auto& lc : loopChecks)
	{
		const PxVec3 pA = poses[lc.idxA].transform(lc.locA);
		const PxVec3 pB = poses[lc.idxB].transform(lc.locB);
		maxErr = std::max(maxErr, double((pA - pB).magnitude()));
	}

	double sum = 0.0;
	for (double t : times) sum += t;
	res.p50Ms = percentile(times, 0.50);
	res.p95Ms = percentile(times, 0.95);
	res.meanMs = times.empty() ? 0.0 : sum / double(times.size());
	res.envsPerSec = (res.p50Ms > 0.0) ? (double(numEnvs) * 1000.0 / res.p50Ms) : 0.0;
	res.maxErr = maxErr;
	res.errors = errors.count.load() - err0;
	res.pass = ok && finite && res.errors == 0u && maxErr < 0.02;

	for (auto* j : allJoints) j->release();
	for (auto* b : allBodies) b->release();
	floor->release();
	scene->release();
	return res;
}

// 2. N parallel 6-link MC articulated arms + dynamic box contact on floor (7 bodies + 6 joints / env)
BenchResult runMcArmCargoBench(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, PxSolverType::Enum solverType,
	PxU32 numEnvs, const BenchConfig& cfg)
{
	BenchResult res;
	res.name = "mc_arm6_" + std::to_string(numEnvs);
	res.solver = (solverType == PxSolverType::eAVBD) ? "GPU_AVBD" : "GPU_TGS";
	res.numEnvs = numEnvs;
	const unsigned err0 = errors.count.load();

	PxScene* scene = physics.createScene(makeBenchSceneDesc(physics, disp, cuda, solverType, cfg.directGpu, numEnvs));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	std::vector<PxRigidDynamic*> allBodies;
	std::vector<PxD6Joint*> allJoints;
	allBodies.reserve(size_t(numEnvs) * 7u);
	allJoints.reserve(size_t(numEnvs) * 6u);

	struct LinkRef { PxU32 idxA, idxB; PxVec3 locA, locB; };
	std::vector<LinkRef> linkChecks;
	linkChecks.reserve(numEnvs);

	const PxReal seg = 0.35f;
	for (PxU32 e = 0; e < numEnvs; ++e)
	{
		const PxVec3 o = envOrigin(e, 4.5f) + PxVec3(0.0f, 2.4f, 0.0f);
		PxRigidDynamic* prev = NULL;
		PxU32 prevIdx = 0u;
		for (PxU32 k = 0; k < 6u; ++k)
		{
			PxRigidDynamic* link = PxCreateDynamic(physics,
				PxTransform(o + PxVec3(PxReal(k) * seg + seg * 0.5f, 0.0f, 0.0f)),
				PxBoxGeometry(seg * 0.45f, 0.045f, 0.045f), mat, 1.0f);
			link->setSolverIterationCounts(8, 1);
			PxRigidBodyExt::setMassAndUpdateInertia(*link, 0.8f);
			scene->addActor(*link);
			const PxU32 curIdx = PxU32(allBodies.size());
			allBodies.push_back(link);

			PxD6Joint* j = PxD6JointCreate(physics,
				prev, prev ? PxTransform(PxVec3(seg * 0.5f, 0.0f, 0.0f)) : PxTransform(o),
				link, PxTransform(PxVec3(-seg * 0.5f, 0.0f, 0.0f)));
			j->setMotion(PxD6Axis::eSWING1, PxD6Motion::eFREE);
			j->setMotion(PxD6Axis::eSWING2, PxD6Motion::eFREE);
			if (k == 0u)
			{
				j->setDrive(PxD6Drive::eSWING1, PxD6JointDrive(20.0f, 4.0f, 200.0f, true));
				j->setDrive(PxD6Drive::eSWING2, PxD6JointDrive(20.0f, 4.0f, 200.0f, true));
				j->setDrivePosition(PxTransform(PxQuat(0.35f * ((e & 1u) ? 1.0f : -1.0f), PxVec3(0, 0, 1))));
			}
			allJoints.push_back(j);
			if (k == 5u)
				linkChecks.push_back({ prevIdx, curIdx, PxVec3(seg * 0.5f, 0.0f, 0.0f), PxVec3(-seg * 0.5f, 0.0f, 0.0f) });
			prev = link;
			prevIdx = curIdx;
		}
		// Dynamic cargo cube dropping onto the floor beneath the arm
		PxRigidDynamic* cargo = PxCreateDynamic(physics,
			PxTransform(envOrigin(e, 4.5f) + PxVec3(0.4f, 0.4f, 0.0f)),
			PxBoxGeometry(0.18f, 0.18f, 0.18f), mat, 1.0f);
		cargo->setSolverIterationCounts(8, 1);
		PxRigidBodyExt::setMassAndUpdateInertia(*cargo, 1.5f);
		scene->addActor(*cargo);
		allBodies.push_back(cargo);
	}

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	for (int f = 0; f < cfg.warmup && ok; ++f)
	{
		scene->simulate(dt);
		PxU32 err = 0;
		ok &= scene->fetchResults(true, &err) && err == 0u;
	}
	std::vector<double> times;
	times.reserve(size_t(cfg.steps));
	for (int f = 0; f < cfg.steps && ok; ++f)
	{
		const auto t0 = std::chrono::steady_clock::now();
		scene->simulate(dt);
		PxU32 err = 0;
		ok &= scene->fetchResults(true, &err) && err == 0u;
		times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
	}

	std::vector<PxTransform> poses;
	ok &= readbackActorPoses(*scene, *cuda, cfg.directGpu, allBodies, poses);
	bool finite = true;
	double maxErr = 0.0;
	for (const auto& tr : poses) finite &= tr.isFinite();
	for (const auto& lc : linkChecks)
		maxErr = std::max(maxErr, double((poses[lc.idxA].transform(lc.locA) - poses[lc.idxB].transform(lc.locB)).magnitude()));

	double sum = 0.0;
	for (double t : times) sum += t;
	res.p50Ms = percentile(times, 0.50);
	res.p95Ms = percentile(times, 0.95);
	res.meanMs = times.empty() ? 0.0 : sum / double(times.size());
	res.envsPerSec = (res.p50Ms > 0.0) ? (double(numEnvs) * 1000.0 / res.p50Ms) : 0.0;
	res.maxErr = maxErr;
	res.errors = errors.count.load() - err0;
	res.pass = ok && finite && res.errors == 0u && maxErr < 0.03;

	for (auto* j : allJoints) j->release();
	for (auto* b : allBodies) b->release();
	floor->release();
	scene->release();
	return res;
}

// 3. N parallel 9-link Featherstone RC quadrupeds standing on a floor with PD drives (Isaac Lab Ant/ANYmal-style)
BenchResult runRcQuadrupedBench(PxPhysics& physics, PxMaterial& mat, PxCpuDispatcher* disp,
	PxCudaContextManager* cuda, Errors& errors, PxSolverType::Enum solverType,
	PxU32 numEnvs, const BenchConfig& cfg)
{
	BenchResult res;
	res.name = "rc_quad9_" + std::to_string(numEnvs);
	res.solver = (solverType == PxSolverType::eAVBD) ? "GPU_AVBD" : "GPU_TGS";
	res.numEnvs = numEnvs;
	const unsigned err0 = errors.count.load();

	PxScene* scene = physics.createScene(makeBenchSceneDesc(physics, disp, cuda, solverType, cfg.directGpu, numEnvs));
	PxRigidStatic* floor = PxCreatePlane(physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f), mat);
	scene->addActor(*floor);

	std::vector<PxArticulationReducedCoordinate*> artis;
	artis.reserve(numEnvs);

	const PxVec3 hipOffsets[4] = {
		PxVec3( 0.25f, 0.0f,  0.18f),
		PxVec3( 0.25f, 0.0f, -0.18f),
		PxVec3(-0.25f, 0.0f,  0.18f),
		PxVec3(-0.25f, 0.0f, -0.18f)
	};

	for (PxU32 e = 0; e < numEnvs; ++e)
	{
		const PxVec3 o = envOrigin(e, 3.0f) + PxVec3(0.0f, 0.62f, 0.0f);
		PxArticulationReducedCoordinate* art = physics.createArticulationReducedCoordinate();
		art->setSolverIterationCounts(4, 1);

		PxArticulationLink* torso = art->createLink(NULL, PxTransform(o));
		PxRigidActorExt::createExclusiveShape(*torso, PxBoxGeometry(0.28f, 0.08f, 0.16f), mat);
		PxRigidBodyExt::setMassAndUpdateInertia(*torso, 6.0f);

		for (PxU32 leg = 0; leg < 4u; ++leg)
		{
			const PxVec3 hipW = o + hipOffsets[leg];
			PxArticulationLink* upper = art->createLink(torso, PxTransform(hipW + PxVec3(0.0f, -0.14f, 0.0f)));
			PxRigidActorExt::createExclusiveShape(*upper, PxBoxGeometry(0.04f, 0.14f, 0.04f), mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*upper, 0.8f);
			PxArticulationJointReducedCoordinate* jHip = upper->getInboundJoint();
			jHip->setJointType(PxArticulationJointType::eREVOLUTE);
			jHip->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
			jHip->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-0.8f, 0.8f));
			jHip->setParentPose(PxTransform(hipOffsets[leg], PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
			jHip->setChildPose(PxTransform(PxVec3(0.0f, 0.14f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
			jHip->setDriveParams(PxArticulationAxis::eTWIST, PxArticulationDrive(120.0f, 12.0f, 500.0f, PxArticulationDriveType::eFORCE));
			jHip->setDriveTarget(PxArticulationAxis::eTWIST, 0.25f * ((leg & 2u) ? -1.0f : 1.0f));

			PxArticulationLink* lower = art->createLink(upper, PxTransform(hipW + PxVec3(0.0f, -0.42f, 0.0f)));
			PxRigidActorExt::createExclusiveShape(*lower, PxCapsuleGeometry(0.045f, 0.12f), mat);
			PxRigidBodyExt::setMassAndUpdateInertia(*lower, 0.6f);
			PxArticulationJointReducedCoordinate* jKnee = lower->getInboundJoint();
			jKnee->setJointType(PxArticulationJointType::eREVOLUTE);
			jKnee->setMotion(PxArticulationAxis::eTWIST, PxArticulationMotion::eLIMITED);
			jKnee->setLimitParams(PxArticulationAxis::eTWIST, PxArticulationLimit(-1.2f, 1.2f));
			jKnee->setParentPose(PxTransform(PxVec3(0.0f, -0.14f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
			jKnee->setChildPose(PxTransform(PxVec3(0.0f, 0.14f, 0.0f), PxQuat(PxHalfPi, PxVec3(0, 1, 0))));
			jKnee->setDriveParams(PxArticulationAxis::eTWIST, PxArticulationDrive(120.0f, 12.0f, 500.0f, PxArticulationDriveType::eFORCE));
			jKnee->setDriveTarget(PxArticulationAxis::eTWIST, -0.45f * ((leg & 2u) ? -1.0f : 1.0f));
		}

		scene->addArticulation(*art);
		artis.push_back(art);
	}

	const PxReal dt = 1.0f / 60.0f;
	bool ok = true;
	for (int f = 0; f < cfg.warmup && ok; ++f)
	{
		scene->simulate(dt);
		PxU32 err = 0;
		ok &= scene->fetchResults(true, &err) && err == 0u;
	}
	std::vector<double> times;
	times.reserve(size_t(cfg.steps));
	for (int f = 0; f < cfg.steps && ok; ++f)
	{
		const auto t0 = std::chrono::steady_clock::now();
		scene->simulate(dt);
		PxU32 err = 0;
		ok &= scene->fetchResults(true, &err) && err == 0u;
		times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
	}

	std::vector<PxTransform> roots;
	ok &= readbackArtiRootPoses(*scene, *cuda, cfg.directGpu, artis, roots);
	bool finite = true;
	double minY = 1e9, maxY = -1e9;
	for (const auto& tr : roots)
	{
		finite &= tr.isFinite();
		minY = std::min(minY, double(tr.p.y));
		maxY = std::max(maxY, double(tr.p.y));
	}

	double sum = 0.0;
	for (double t : times) sum += t;
	res.p50Ms = percentile(times, 0.50);
	res.p95Ms = percentile(times, 0.95);
	res.meanMs = times.empty() ? 0.0 : sum / double(times.size());
	res.envsPerSec = (res.p50Ms > 0.0) ? (double(numEnvs) * 1000.0 / res.p50Ms) : 0.0;
	res.maxErr = std::max(0.0, 0.15 - minY); // penetration/collapse check
	res.errors = errors.count.load() - err0;
	res.pass = ok && finite && res.errors == 0u && minY > 0.15 && maxY < 1.5;

	for (auto* a : artis) a->release();
	floor->release();
	scene->release();
	return res;
}

void printResult(const BenchResult& r)
{
	std::printf("[MULTI_ENV] case=%-14s solver=%-8s envs=%4u p50=%.3fms p95=%.3fms mean=%.3fms envs/s=%8.0f err=%.4f errs=%u pass=%u\n",
		r.name.c_str(), r.solver.c_str(), r.numEnvs, r.p50Ms, r.p95Ms, r.meanMs,
		r.envsPerSec, r.maxErr, r.errors, unsigned(r.pass));
	std::fflush(stdout);
}

} // anonymous namespace

int main(int argc, char** argv)
{
	BenchConfig cfg;
	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) cfg.filter = argv[++i];
		else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) cfg.warmup = std::atoi(argv[++i]);
		else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) cfg.steps = std::atoi(argv[++i]);
		else if (std::strcmp(argv[i], "--avbd-only") == 0) cfg.compareTgs = false;
		else if (std::strcmp(argv[i], "--no-direct-gpu") == 0) cfg.directGpu = false;
		else if (std::strcmp(argv[i], "--sanitizer") == 0)
		{
			cfg.sanitizerMode = true;
			cfg.warmup = 3;
			cfg.steps = 5;
			cfg.compareTgs = false;
		}
	}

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
	PxDefaultCpuDispatcher* disp = PxDefaultCpuDispatcherCreate(4);
	PxMaterial* mat = physics->createMaterial(0.6f, 0.5f, 0.0f);

	int passed = 0, total = 0;
	auto match = [&](const char* tag) {
		return cfg.filter == "all" || std::string(tag).find(cfg.filter) != std::string::npos;
	};
	auto runPair = [&](const char* tag, auto fn, PxU32 numEnvs) {
		if (!match(tag)) return;
		BenchResult rAvbd = fn(*physics, *mat, disp, cuda, errors, PxSolverType::eAVBD, numEnvs, cfg);
		printResult(rAvbd);
		++total; if (rAvbd.pass) ++passed;
		if (cfg.compareTgs)
		{
			BenchResult rTgs = fn(*physics, *mat, disp, cuda, errors, PxSolverType::eTGS, numEnvs, cfg);
			printResult(rTgs);
			const double ratio = (rTgs.p50Ms > 0.0) ? (rAvbd.p50Ms / rTgs.p50Ms) : 0.0;
			std::printf("[MULTI_ENV_RATIO] case=%-14s avbd/tgs=%.2fx (avbd=%.3fms tgs=%.3fms)\n",
				rAvbd.name.c_str(), ratio, rAvbd.p50Ms, rTgs.p50Ms);
			std::fflush(stdout);
		}
	};

	if (cfg.sanitizerMode)
	{
		runPair("mc_4bar_64", runMc4BarBench, 64u);
		runPair("mc_arm6_64", runMcArmCargoBench, 64u);
		runPair("rc_quad9_64", runRcQuadrupedBench, 64u);
	}
	else
	{
		runPair("mc_4bar_256", runMc4BarBench, 256u);
		runPair("mc_4bar_1024", runMc4BarBench, 1024u);
		runPair("mc_4bar_2048", runMc4BarBench, 2048u);
		runPair("mc_arm6_256", runMcArmCargoBench, 256u);
		runPair("mc_arm6_512", runMcArmCargoBench, 512u);
		runPair("rc_quad9_256", runRcQuadrupedBench, 256u);
		runPair("rc_quad9_512", runRcQuadrupedBench, 512u);
	}

	std::printf("[MULTI_ENV_SUMMARY] passed=%d total=%d errors=%u\n", passed, total, errors.count.load());
	mat->release();
	disp->release();
	cuda->release();
	PxCloseExtensions();
	physics->release();
	foundation->release();
	return (passed == total && errors.count.load() == 0u) ? 0 : 1;
}
