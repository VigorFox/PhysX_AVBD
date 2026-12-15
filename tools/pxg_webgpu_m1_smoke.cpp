// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Gate W-M1: WebGpuCudaContext mega-arena memory path with zero nvcuda.dll.

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaDriverApi.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"

#if PX_WINDOWS_FAMILY
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;

#define CHECK_CU(expr)                                                                         \
	do {                                                                                       \
		PxCUresult _r = (expr);                                                                \
		if(_r != CUDA_SUCCESS) {                                                               \
			std::fprintf(stderr, "FAIL %s:%d -> CUresult=%u\n", __FILE__, __LINE__, _r.value); \
			return 1;                                                                          \
		}                                                                                      \
	} while(0)

#define CHECK_COND(cond, msg)                                                                  \
	do {                                                                                       \
		if(!(cond)) {                                                                          \
			std::fprintf(stderr, "FAIL %s:%d -> %s\n", __FILE__, __LINE__, (msg));             \
			return 1;                                                                          \
		}                                                                                      \
	} while(0)

int main()
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	std::setvbuf(stderr, nullptr, _IONBF, 0);
#if PX_WINDOWS_FAMILY
	CHECK_COND(GetModuleHandleA("nvcuda.dll") == nullptr, "nvcuda.dll must NOT be loaded in WebGPU M1 path");
#endif

	PxDefaultAllocator alloc;
	PxDefaultErrorCallback err;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, err);
	CHECK_COND(foundation != nullptr, "PxCreateFoundation");

	PxCudaContextManagerDesc desc;
	PxCudaContextManager* mgr = PxCreateCudaContextManager(*foundation, desc, nullptr);
	CHECK_COND(mgr != nullptr && mgr->contextIsValid(), "create WebGPU PxCudaContextManager");
	PxCudaContext* ctx = mgr->getCudaContext();
	CHECK_COND(ctx != nullptr && !ctx->isCudaBackend(), "expected non-CUDA (WebGPU) PxCudaContext");
	std::printf("[W_M1] device=\"%s\"\n", mgr->getDeviceName());

	CUdeviceptr dptr = 0;
	CHECK_CU(ctx->memAlloc(&dptr, 256));
	CHECK_COND(dptr != 0, "memAlloc returned a device pointer");

	unsigned int hostIn[16];
	unsigned int hostOut[16];
	for(int i = 0; i < 16; ++i) hostIn[i] = 0xA5A50000u + static_cast<unsigned int>(i);
	std::memset(hostOut, 0, sizeof(hostOut));
	CHECK_CU(ctx->memcpyHtoD(dptr, hostIn, sizeof(hostIn)));
	CHECK_CU(ctx->memcpyDtoH(hostOut, dptr, sizeof(hostOut)));
	CHECK_COND(std::memcmp(hostIn, hostOut, sizeof(hostIn)) == 0, "HtoD/DtoH round-trip");

	CHECK_CU(ctx->memsetD32(dptr, 0x11223344u, 16));
	CHECK_CU(ctx->memcpyDtoH(hostOut, dptr, sizeof(hostOut)));
	for(int i = 0; i < 16; ++i)
		CHECK_COND(hostOut[i] == 0x11223344u, "memsetD32 filled the arena slice");

	CUdeviceptr dptr2 = 0;
	CHECK_CU(ctx->memAlloc(&dptr2, 256));
	CHECK_CU(ctx->memcpyDtoD(dptr2, dptr, sizeof(hostOut)));
	unsigned int hostCopy[16];
	std::memset(hostCopy, 0, sizeof(hostCopy));
	CHECK_CU(ctx->memcpyDtoH(hostCopy, dptr2, sizeof(hostCopy)));
	CHECK_COND(std::memcmp(hostOut, hostCopy, sizeof(hostCopy)) == 0, "DtoD copy");

	CHECK_CU(ctx->memFree(dptr2));
	CHECK_CU(ctx->memFree(dptr));

	// --- Sub-word memset & unaligned HtoD/DtoH RMW preservation --------------
	{
		CUdeviceptr dSub = 0;
		CHECK_CU(ctx->memAlloc(&dSub, 1024));
		CHECK_CU(ctx->memsetD32(dSub, 0x12345678u, 256));

		CHECK_CU(ctx->memsetD16(dSub, 0xABCDu, 256));
		std::vector<unsigned int> subOut(256, 0u);
		CHECK_CU(ctx->memcpyDtoH(subOut.data(), dSub, 1024));
		for(size_t i = 0; i < 128; ++i)
			CHECK_COND(subOut[i] == 0xABCDABCDu, "memsetD16 fill");
		CHECK_COND(subOut[128] == 0x12345678u, "memsetD16 trailing preservation");

		CHECK_CU(ctx->memsetD8(dSub, 0x5Au, 64));
		CHECK_CU(ctx->memcpyDtoH(subOut.data(), dSub, 1024));
		for(size_t i = 0; i < 16; ++i)
			CHECK_COND(subOut[i] == 0x5A5A5A5Au, "memsetD8 fill");
		CHECK_COND(subOut[16] == 0xABCDABCDu, "memsetD8 trailing preservation");

		const unsigned char unalignedIn[5] = {0xDEu, 0xADu, 0xBEu, 0xEFu, 0x77u};
		unsigned char unalignedOut[5] = {};
		unsigned char boundaryWord[4] = {};
		CHECK_CU(ctx->memcpyHtoD(dSub + 2, unalignedIn, sizeof(unalignedIn)));
		CHECK_CU(ctx->memcpyDtoH(unalignedOut, dSub + 2, sizeof(unalignedOut)));
		CHECK_COND(std::memcmp(unalignedIn, unalignedOut, sizeof(unalignedIn)) == 0,
			"unaligned HtoD/DtoH round-trip");
		CHECK_CU(ctx->memcpyDtoH(boundaryWord, dSub, sizeof(boundaryWord)));
		CHECK_COND(boundaryWord[0] == 0x5Au && boundaryWord[1] == 0x5Au &&
			boundaryWord[2] == 0xDEu && boundaryWord[3] == 0xADu,
			"unaligned HtoD preserved prefix bytes");
		CHECK_CU(ctx->memFree(dSub));
	}

	// --- Free-list Arena reuse check -----------------------------------------
	{
		size_t freeBefore = 0, totalMem = 0;
		mgr->getDeviceMemoryInfo(freeBefore, totalMem);
		for(int iter = 0; iter < 16; ++iter)
		{
			CUdeviceptr tmpPtr = 0;
			CHECK_CU(ctx->memAlloc(&tmpPtr, 1024u * 1024u));
			CHECK_CU(ctx->memFree(tmpPtr));
		}
		size_t freeAfter = 0;
		mgr->getDeviceMemoryInfo(freeAfter, totalMem);
		CHECK_COND(freeAfter == freeBefore, "free-list reused 1 MB slices without leaking arena");
	}

	// --- MemCopyBalanced: copy a 4 KiB pattern through the arena -------------
	const char* pakDir = std::getenv("PXG_WGSL_PAK_DIR");
#if PX_EMSCRIPTEN
	if(!pakDir || !pakDir[0])
		pakDir = "/pxg_wgsl";
#endif
	CHECK_COND(pakDir != nullptr, "PXG_WGSL_PAK_DIR must point at the WGSL pak");
	CUmodule mod = nullptr;
	CHECK_CU(ctx->moduleLoadDataEx(&mod, pakDir, 0, nullptr, nullptr));

	CUfunction copyFn = nullptr;
	CHECK_CU(ctx->moduleGetFunction(&copyFn, mod, "MemCopyBalanced"));
	CHECK_COND(copyFn != nullptr, "MemCopyBalanced resolved to a real function");

	const size_t kCopyBytes = 4096;
	CUdeviceptr src = 0, dst = 0, descPtr = 0;
	CHECK_CU(ctx->memAlloc(&src, kCopyBytes));
	CHECK_CU(ctx->memAlloc(&dst, kCopyBytes));
	CHECK_CU(ctx->memAlloc(&descPtr, 32));

	std::vector<unsigned int> pattern(kCopyBytes / 4);
	for(size_t i = 0; i < pattern.size(); ++i)
		pattern[i] = 0x5A5A0000u ^ static_cast<unsigned int>(i * 2654435761u);
	CHECK_CU(ctx->memcpyHtoD(src, pattern.data(), kCopyBytes));
	CHECK_CU(ctx->memsetD32(dst, 0xDEADBEEFu, kCopyBytes / 4));

	// PxgCopyDesc { uint64 dest, source, bytes, pad } lives in the arena.
	unsigned long long descWords[4] = {
		static_cast<unsigned long long>(dst), static_cast<unsigned long long>(src),
		static_cast<unsigned long long>(kCopyBytes), 0ull};
	CHECK_CU(ctx->memcpyHtoD(descPtr, descWords, sizeof(descWords)));

	unsigned int gridDimX = 1, count = 1;
	PxCudaKernelParam copyParams[2] = {
		{(void*)&descPtr, sizeof(descPtr)},
		{(void*)&count, sizeof(count)},
	};
	CHECK_CU(ctx->launchKernel(copyFn, gridDimX, 1, 1, 32, 4, 1, 0, nullptr,
		copyParams, sizeof(copyParams), nullptr, __FILE__, __LINE__));

	std::vector<unsigned int> copied(kCopyBytes / 4, 0);
	CHECK_CU(ctx->memcpyDtoH(copied.data(), dst, kCopyBytes));
	CHECK_COND(std::memcmp(pattern.data(), copied.data(), kCopyBytes) == 0,
		"MemCopyBalanced copied the 4 KiB pattern byte-for-byte");

	// --- Coherent pinned host memory + sub-pointer getMappedDevicePointer -----
	{
		void* hPin = nullptr;
		CHECK_CU(ctx->memHostAlloc(&hPin, 4096, CU_MEMHOSTALLOC_DEVICEMAP));
		CHECK_COND(hPin != nullptr, "memHostAlloc non-null");
		unsigned char* pinBytes = static_cast<unsigned char*>(hPin);
		CUdeviceptr dPinBase = 0, dPinSub = 0, dPinSrc = 0;
		CHECK_CU(ctx->memHostGetDevicePointer(&dPinBase, pinBytes, 0));
		CHECK_CU(ctx->memHostGetDevicePointer(&dPinSub, pinBytes + 256, 0));
		CHECK_CU(ctx->memHostGetDevicePointer(&dPinSrc, pinBytes + 2048, 0));
		CHECK_COND(dPinSub == dPinBase + 256 && dPinSrc == dPinBase + 2048,
			"sub-pointer memHostGetDevicePointer preserves offset");

		for(size_t i = 0; i < 256; ++i)
			reinterpret_cast<unsigned int*>(pinBytes + 2048)[i] = 0x99880000u + static_cast<unsigned int>(i);
		std::memset(pinBytes + 256, 0xAA, 1024);

		unsigned long long pinCopyDesc[4] = {
			static_cast<unsigned long long>(dPinSub),
			static_cast<unsigned long long>(dPinSrc),
			1024ull,
			0ull};
		std::memcpy(pinBytes, pinCopyDesc, sizeof(pinCopyDesc));

		CUstream stream = nullptr;
		CHECK_CU(ctx->streamCreate(&stream, 0));
		unsigned int one = 1u;
		PxCudaKernelParam pinParams[2] = {
			{(void*)&dPinBase, sizeof(dPinBase)},
			{(void*)&one, sizeof(one)},
		};
		// Direct CPU write -> GPU read, then GPU write -> streamSynchronize -> direct CPU read!
		CHECK_CU(ctx->launchKernel(copyFn, 1, 1, 1, 32, 4, 1, 0, stream,
			pinParams, sizeof(pinParams), nullptr, __FILE__, __LINE__));
		CHECK_CU(ctx->streamSynchronize(stream));
		CHECK_COND(std::memcmp(pinBytes + 256, pinBytes + 2048, 1024) == 0,
			"coherent pinned sub-pointer GPU copy visible on CPU after streamSynchronize");
		CHECK_COND(std::memcmp(pinBytes, pinCopyDesc, sizeof(pinCopyDesc)) == 0,
			"coherent pinned CPU-written descriptor preserved alongside GPU write");

		// A dense GPU write exceeds the sparse diff prefix. An explicit DtoH
		// read shares the staging buffer ahead of the changed-word records.
		descWords[0] = static_cast<unsigned long long>(dPinBase);
		CHECK_CU(ctx->memcpyHtoD(descPtr, descWords, sizeof(descWords)));
		CHECK_CU(ctx->launchKernel(copyFn, 1, 1, 1, 32, 4, 1, 0, stream,
			copyParams, sizeof(copyParams), nullptr, __FILE__, __LINE__));
		unsigned int firstWord = 0;
		CHECK_CU(ctx->memcpyDtoHAsync(&firstWord, src, sizeof(firstWord), stream));
		CHECK_CU(ctx->streamSynchronize(stream));
		CHECK_COND(firstWord == pattern.front() && std::memcmp(pinBytes, pattern.data(), kCopyBytes) == 0,
			"dense pinned diff and queued DtoH both visible after synchronization");
		CHECK_CU(ctx->streamDestroy(stream));
		CHECK_CU(ctx->memFreeHost(hPin));
	}

	// --- Multi-axis 2D grid (32, 3, 1) radixSort via raw void** params -------
	{
		struct HostRadixDesc
		{
			unsigned long long inputKeys;
			unsigned long long inputRanks;
			unsigned long long outputKeys;
			unsigned long long outputRanks;
			unsigned long long radixBlockCounts;
			unsigned int count;
			unsigned int pad;
		};
		static_assert(sizeof(HostRadixDesc) == 48, "HostRadixDesc must match x64 PxgRadixSortDesc");
		CUfunction fnRSBlock = nullptr, fnRSRanks = nullptr;
		CHECK_CU(ctx->moduleGetFunction(&fnRSBlock, mod, "radixSortMultiBlockLaunchWithCount"));
		CHECK_CU(ctx->moduleGetFunction(&fnRSRanks, mod, "radixSortMultiCalculateRanksLaunchWithCount"));
		CHECK_COND(fnRSBlock != nullptr && fnRSRanks != nullptr, "radixSort kernels resolved");

		CUdeviceptr sDesc = 0, sK = 0, sR = 0, sOK = 0, sOR = 0, sRC = 0;
		CHECK_CU(ctx->memAlloc(&sDesc, 512));
		CHECK_CU(ctx->memAlloc(&sK, 512));
		CHECK_CU(ctx->memAlloc(&sR, 512));
		CHECK_CU(ctx->memAlloc(&sOK, 512));
		CHECK_CU(ctx->memAlloc(&sOR, 512));
		CHECK_CU(ctx->memAlloc(&sRC, 8192));
		CHECK_CU(ctx->memsetD32(sRC, 0x77777777u, 8192 / 4));

		const unsigned int k0[8] = {50u, 10u, 40u, 20u, 60u, 30u, 0u, 0u};
		const unsigned int k1[8] = {0xffffffffu, 0u, 0x12345678u, 0x87654321u, 0xf0f0f0f0u, 0x0f0f0f0fu, 0u, 0u};
		const unsigned int k2[8] = {};
		const unsigned int rv[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};

		HostRadixDesc sH[6] = {};
		for(unsigned int y = 0; y < 3u; ++y)
		{
			sH[y].inputKeys = static_cast<unsigned long long>(sK + y * 64u);
			sH[y].inputRanks = static_cast<unsigned long long>(sR + y * 64u);
			sH[y].outputKeys = static_cast<unsigned long long>(sOK + y * 64u);
			sH[y].outputRanks = static_cast<unsigned long long>(sOR + y * 64u);
			sH[y].radixBlockCounts = static_cast<unsigned long long>(sRC + y * 2048u);
			sH[y].count = 0u;
			sH[3u + y] = sH[y];
			sH[3u + y].inputKeys = sH[y].outputKeys;
			sH[3u + y].inputRanks = sH[y].outputRanks;
			sH[3u + y].outputKeys = sH[y].inputKeys;
			sH[3u + y].outputRanks = sH[y].inputRanks;
			CHECK_CU(ctx->memcpyHtoD(sR + y * 64u, rv, sizeof(rv)));
		}
		CHECK_CU(ctx->memcpyHtoD(sK + 0u, k0, sizeof(k0)));
		CHECK_CU(ctx->memcpyHtoD(sK + 64u, k1, sizeof(k1)));
		CHECK_CU(ctx->memcpyHtoD(sK + 128u, k2, sizeof(k2)));
		CHECK_CU(ctx->memcpyHtoD(sDesc, sH, sizeof(sH)));

		unsigned int nkM = 8u, sb0 = 0u, sb1 = 4u;
		void* sParams0[3] = {&sDesc, &nkM, &sb0};
		CHECK_CU(ctx->launchKernel(fnRSBlock, 32, 3, 1, 1024, 1, 1, 0, nullptr, sParams0, nullptr, __FILE__, __LINE__));
		CHECK_CU(ctx->launchKernel(fnRSRanks, 32, 3, 1, 1024, 1, 1, 0, nullptr, sParams0, nullptr, __FILE__, __LINE__));

		unsigned int c0 = 0, c1 = 0, c2 = 0;
		CHECK_CU(ctx->memcpyDtoH(&c0, sRC + 0u, 4u));
		CHECK_CU(ctx->memcpyDtoH(&c1, sRC + 2048u, 4u));
		CHECK_CU(ctx->memcpyDtoH(&c2, sRC + 4096u, 4u));
		CHECK_COND(c0 == 2u && c1 == 4u && c2 == 8u, "2D grid=(32,3,1) radixBlockCounts matches all 3 axes");

		CUdeviceptr sDesc1 = sDesc + 3u * sizeof(HostRadixDesc);
		void* sParams1[3] = {&sDesc1, &nkM, &sb1};
		CHECK_CU(ctx->launchKernel(fnRSBlock, 32, 3, 1, 1024, 1, 1, 0, nullptr, sParams1, nullptr, __FILE__, __LINE__));
		CHECK_CU(ctx->launchKernel(fnRSRanks, 32, 3, 1, 1024, 1, 1, 0, nullptr, sParams1, nullptr, __FILE__, __LINE__));

		unsigned int outK0[8] = {}, outR0[8] = {};
		CHECK_CU(ctx->memcpyDtoH(outK0, sK, sizeof(outK0)));
		CHECK_CU(ctx->memcpyDtoH(outR0, sR, sizeof(outR0)));
		const unsigned int expK0[8] = {0u, 0u, 10u, 20u, 30u, 40u, 50u, 60u};
		const unsigned int expR0[8] = {6u, 7u, 1u, 3u, 5u, 2u, 0u, 4u};
		for(int k = 0; k < 8; ++k)
			CHECK_COND(outK0[k] == expK0[k] && outR0[k] == expR0[k], "2D grid radixSort 2-pass key/rank order");

		CHECK_CU(ctx->memFree(sRC));
		CHECK_CU(ctx->memFree(sOR));
		CHECK_CU(ctx->memFree(sOK));
		CHECK_CU(ctx->memFree(sR));
		CHECK_CU(ctx->memFree(sK));
		CHECK_CU(ctx->memFree(sDesc));
	}

	// --- clampMaxValue & normalVectorsAreaWeighted (single-binding atomic float CAS) ---
	CUfunction clampFn = nullptr, normFn = nullptr;
	CHECK_CU(ctx->moduleGetFunction(&clampFn, mod, "clampMaxValue"));
	CHECK_CU(ctx->moduleGetFunction(&normFn, mod, "normalVectorsAreaWeighted"));
	CHECK_COND(clampFn != nullptr, "clampMaxValue resolved to a real function");
	CHECK_COND(normFn != nullptr, "normalVectorsAreaWeighted resolved to a real function");

	CUdeviceptr word = 0;
	CHECK_CU(ctx->memAlloc(&word, 256));
	unsigned int over = 0xFFFFFFFFu, maxValue = 7u;
	CHECK_CU(ctx->memcpyHtoD(word, &over, sizeof(over)));
	PxCudaKernelParam clampParams[2] = {
		{(void*)&word, sizeof(word)},
		{(void*)&maxValue, sizeof(maxValue)},
	};
	CHECK_CU(ctx->launchKernel(clampFn, 1, 1, 1, 1, 1, 1, 0, nullptr,
		clampParams, sizeof(clampParams), nullptr, __FILE__, __LINE__));
	unsigned int clamped = 0;
	CHECK_CU(ctx->memcpyDtoH(&clamped, word, sizeof(clamped)));
	CHECK_COND(clamped == maxValue, "clampMaxValue clamped the over-range word");

	// normalVectorsAreaWeighted tests pxgArenaAtomicAddF3 (single-binding Atomic<uint> float CAS).
	{
		struct HostSkinBounded
		{
			unsigned long long data;
			unsigned int stride;
			unsigned int count;
		};
		struct HostTrimeshSkinData
		{
			HostSkinBounded guideVerticesD;
			HostSkinBounded guideNormalsD;
			unsigned long long guideTrianglesD;
			unsigned long long skinningInfoPerVertexD;
			HostSkinBounded skinnedVerticesD;
			float halfSurfaceThickness;
			unsigned int nbGuideTriangles;
		};
		static_assert(sizeof(HostTrimeshSkinData) == 72, "HostTrimeshSkinData must match 72B x64 ABI");

		CUdeviceptr dVerts = 0, dNorms = 0, dTris = 0, dSkin = 0;
		CHECK_CU(ctx->memAlloc(&dVerts, 64));
		CHECK_CU(ctx->memAlloc(&dNorms, 64));
		CHECK_CU(ctx->memAlloc(&dTris, 64));
		CHECK_CU(ctx->memAlloc(&dSkin, 128));
		const float verts[9] = {0.f, 0.f, 0.f, 2.f, 0.f, 0.f, 0.f, 3.f, 0.f};
		const float zeros[9] = {};
		const unsigned int tris[3] = {0u, 1u, 2u};
		CHECK_CU(ctx->memcpyHtoD(dVerts, verts, sizeof(verts)));
		CHECK_CU(ctx->memcpyHtoD(dNorms, zeros, sizeof(zeros)));
		CHECK_CU(ctx->memcpyHtoD(dTris, tris, sizeof(tris)));
		HostTrimeshSkinData hSkin = {};
		hSkin.guideVerticesD = {static_cast<unsigned long long>(dVerts), 12u, 3u};
		hSkin.guideNormalsD = {static_cast<unsigned long long>(dNorms), 12u, 3u};
		hSkin.guideTrianglesD = static_cast<unsigned long long>(dTris);
		hSkin.nbGuideTriangles = 1u;
		CHECK_CU(ctx->memcpyHtoD(dSkin, &hSkin, sizeof(hSkin)));

		PxCudaKernelParam normParams[1] = {{(void*)&dSkin, sizeof(dSkin)}};
		CHECK_CU(ctx->launchKernel(normFn, 1, 1, 1, 256, 1, 1, 0, nullptr,
			normParams, sizeof(normParams), nullptr, __FILE__, __LINE__));
		float outNorms[9] = {};
		CHECK_CU(ctx->memcpyDtoH(outNorms, dNorms, sizeof(outNorms)));
		for(int v = 0; v < 3; ++v)
			CHECK_COND(outNorms[v * 3 + 0] == 0.f && outNorms[v * 3 + 1] == 0.f && outNorms[v * 3 + 2] == 6.f,
				"normalVectorsAreaWeighted atomicAddF3 produced exact area-weighted normal");

		CHECK_CU(ctx->memFree(dSkin));
		CHECK_CU(ctx->memFree(dTris));
		CHECK_CU(ctx->memFree(dNorms));
		CHECK_CU(ctx->memFree(dVerts));
	}

	CHECK_CU(ctx->memFree(word));
	CHECK_CU(ctx->memFree(descPtr));
	CHECK_CU(ctx->memFree(dst));
	CHECK_CU(ctx->memFree(src));

#if PX_WINDOWS_FAMILY
	CHECK_COND(GetModuleHandleA("nvcuda.dll") == nullptr, "nvcuda.dll remained unloaded during WebGPU step");
#endif

	std::printf("[W_M1] Part 1 (WebGPU mega-arena + WGSL compute dispatch) PASS\n");

	// Part 2: Full PhysXGpu DLL + GPU PxScene 50-step stacked boxes on WebGPU
	{
		PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
		CHECK_COND(physics != nullptr, "PxCreatePhysics");
#if PX_EMSCRIPTEN
		PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(0);
#else
		PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(2);
#endif
		PxMaterial* mat = physics->createMaterial(0.5f, 0.5f, 0.0f);

		PxSceneDesc sceneDesc(physics->getTolerancesScale());
		sceneDesc.gravity = PxVec3(0.f, -9.81f, 0.f);
		sceneDesc.cpuDispatcher = dispatcher;
		sceneDesc.filterShader = PxDefaultSimulationFilterShader;
		sceneDesc.cudaContextManager = mgr;
		sceneDesc.broadPhaseType = PxBroadPhaseType::eGPU;
		sceneDesc.gpuMaxNumPartitions = 8;
		sceneDesc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS | PxSceneFlag::eENABLE_PCM;

		std::printf("[W_M1] Part 2 creating scene...\n");
		PxScene* scene = physics->createScene(sceneDesc);
		CHECK_COND(scene != nullptr, "createScene(eENABLE_GPU_DYNAMICS)");
		std::printf("[W_M1] Part 2 scene created, adding actors...\n");

		PxRigidStatic* plane = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *mat);
		PxRigidDynamic* box0 = PxCreateDynamic(*physics, PxTransform(PxVec3(0.f, 1.0f, 0.f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.f);
		PxRigidDynamic* box1 = PxCreateDynamic(*physics, PxTransform(PxVec3(0.f, 2.2f, 0.f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.f);
		scene->addActor(*plane);
		scene->addActor(*box0);
		scene->addActor(*box1);

		for(int s = 0; s < 50; ++s)
		{
			if(s < 3) std::printf("[W_M1] Part 2 step %d...\n", s);
			scene->simulate(1.0f / 60.0f);
			scene->fetchResults(true);
			CHECK_COND(!mgr->getCudaContext()->isInAbortMode(), "no GPU abort during simulation");
		}

		const PxVec3 p0 = box0->getGlobalPose().p;
		const PxVec3 p1 = box1->getGlobalPose().p;
		std::printf("[W_M1] Part 2 GPU scene 50 steps: box0.y=%.4f box1.y=%.4f\n", p0.y, p1.y);
		CHECK_COND(PxIsFinite(p0.y) && PxIsFinite(p1.y), "positions finite");
		CHECK_COND(p0.y > 0.35f && p0.y < 0.7f, "box0 settled on ground without tunneling");
		CHECK_COND(p1.y > 1.3f && p1.y < 1.7f, "box1 settled on box0 without tunneling");

#if PX_WINDOWS_FAMILY
		CHECK_COND(GetModuleHandleA("nvcuda.dll") == nullptr, "nvcuda.dll remained unloaded during full GPU step");
#endif
		scene->release();
		dispatcher->release();
		physics->release();
	}

	mgr->release();
	foundation->release();
	std::printf("GATE_W_M1 PASS\n");
	return 0;
}
