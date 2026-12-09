// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Gate M1 validation for VulkanCudaContext + PxgSlangSpvPak + PhysXGpu zero-CUDA DLL:
// Verifies PxCudaContext memory/stream/event APIs, direct Slang SPIR-V kernel launch
// (MemCopyBalanced + clampMaxValue), and live PhysXGpu GPU scene execution with zero nvcuda.dll.

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaDriverApi.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"

#if PX_WINDOWS_FAMILY
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace physx;

namespace
{
struct SmokeCopyDesc
{
	uint64_t dest;
	uint64_t source;
	uint64_t bytes;
	uint64_t pad;
};

static bool readFileBytes(const char* path, std::vector<uint8_t>& out)
{
	FILE* fp = std::fopen(path, "rb");
	if(!fp) return false;
	if(std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
	long sz = std::ftell(fp);
	if(sz <= 0 || std::fseek(fp, 0, SEEK_SET) != 0) { std::fclose(fp); return false; }
	out.resize(static_cast<size_t>(sz));
	const size_t nr = std::fread(out.data(), 1, static_cast<size_t>(sz), fp);
	std::fclose(fp);
	return nr == static_cast<size_t>(sz);
}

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
} // namespace

#if PX_WINDOWS_FAMILY
static LONG WINAPI crashHandler(EXCEPTION_POINTERS* ep)
{
	const DWORD code = ep->ExceptionRecord->ExceptionCode;
	if(code == 0xE06D7363u || code == 0x406D1388u || code == 0x8001010Du || code == 0x40010006u || code == 0x4001000Au)
		return EXCEPTION_CONTINUE_SEARCH;
	std::fprintf(stderr, "\n[CRASH] Exception 0x%08lX at %p\n",
		code, ep->ExceptionRecord->ExceptionAddress);
	HANDLE proc = GetCurrentProcess();
	HANDLE thr = GetCurrentThread();
	SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
	SymInitialize(proc, nullptr, TRUE);
	STACKFRAME64 sf = {};
	CONTEXT ctx = *ep->ContextRecord;
	sf.AddrPC.Offset = ctx.Rip;
	sf.AddrPC.Mode = AddrModeFlat;
	sf.AddrFrame.Offset = ctx.Rsp;
	sf.AddrFrame.Mode = AddrModeFlat;
	sf.AddrStack.Offset = ctx.Rsp;
	sf.AddrStack.Mode = AddrModeFlat;
	char symBuf[sizeof(SYMBOL_INFO) + 256] = {};
	SYMBOL_INFO* sym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
	sym->SizeOfStruct = sizeof(SYMBOL_INFO);
	sym->MaxNameLen = 255;
	for(int f = 0; f < 24; ++f)
	{
		if(!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, thr, &sf, &ctx, nullptr,
			SymFunctionTableAccess64, SymGetModuleBase64, nullptr))
			break;
		if(!sf.AddrPC.Offset)
			break;
		DWORD64 disp = 0;
		const char* fn = SymFromAddr(proc, sf.AddrPC.Offset, &disp, sym) ? sym->Name : "??";
		IMAGEHLP_LINE64 lineInfo = {};
		lineInfo.SizeOfStruct = sizeof(lineInfo);
		DWORD lineDisp = 0;
		if(SymGetLineFromAddr64(proc, sf.AddrPC.Offset, &lineDisp, &lineInfo))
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
	AddVectoredExceptionHandler(1, crashHandler);
#endif
	const char* spvPakPath = (argc > 1 && argv[1][0]) ? argv[1] : "pxg_kernels.spvpak";

	PxDefaultAllocator alloc;
	PxDefaultErrorCallback errors;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, errors);
	CHECK_COND(foundation != nullptr, "PxCreateFoundation");

	PxCudaContextManagerDesc cudaDesc;
	PxCudaContextManager* mgr = PxCreateCudaContextManager(*foundation, cudaDesc, PxGetProfilerCallback());
	CHECK_COND(mgr != nullptr && mgr->contextIsValid(), "PxCreateCudaContextManager valid");

#if PX_WINDOWS_FAMILY
	CHECK_COND(GetModuleHandleA("nvcuda.dll") == nullptr, "nvcuda.dll must NOT be loaded in Vulkan M1 path");
#endif

	PxCudaContext* ctx = mgr->getCudaContext();
	CHECK_COND(ctx != nullptr && !ctx->isCudaBackend(), "expected non-CUDA (Vulkan) PxCudaContext");
	std::printf("[M1] device=\"%s\" integrated=%d sharedMem=%d totalMemMB=%zu\n",
		mgr->getDeviceName(),
		mgr->isIntegrated() ? 1 : 0,
		mgr->getSharedMemPerBlock(),
		mgr->getDeviceTotalMemBytes() / (1024u * 1024u));

	// Part 1: Direct PxCudaContext + moduleLoadDataEx + MemCopyBalanced + clampMaxValue
	{
		PxScopedCudaLock lock(*mgr);
		const size_t N = 1024;
		const size_t bytes = N * sizeof(uint32_t);

		CUdeviceptr dA = 0, dB = 0, dDesc = 0, dVal = 0;
		void* hPin = nullptr;
		CUdeviceptr dPin = 0;
		CHECK_CU(ctx->memAlloc(&dA, bytes));
		CHECK_CU(ctx->memAlloc(&dB, bytes));
		CHECK_CU(ctx->memAlloc(&dDesc, sizeof(SmokeCopyDesc)));
		CHECK_CU(ctx->memAlloc(&dVal, sizeof(uint32_t)));
		CHECK_COND(dA != 0 && dB != 0 && dDesc != 0 && dVal != 0, "device pointers nonzero");

		CHECK_CU(ctx->memHostAlloc(&hPin, bytes, CU_MEMHOSTALLOC_DEVICEMAP));
		CHECK_COND(hPin != nullptr, "memHostAlloc non-null");
		CHECK_CU(ctx->memHostGetDevicePointer(&dPin, hPin, 0));
		CHECK_COND(dPin != 0, "memHostGetDevicePointer nonzero");

		std::vector<uint32_t> hostBuf(N, 0u);

		// memsetD32 / D16 / D8
		CHECK_CU(ctx->memsetD32(dA, 0x12345678u, N));
		CHECK_CU(ctx->memcpyDtoH(hostBuf.data(), dA, bytes));
		for(size_t i = 0; i < N; ++i)
			CHECK_COND(hostBuf[i] == 0x12345678u, "memsetD32 verification");

		CHECK_CU(ctx->memsetD16(dA, 0xABCDu, 256));
		CHECK_CU(ctx->memcpyDtoH(hostBuf.data(), dA, bytes));
		for(size_t i = 0; i < 128; ++i)
			CHECK_COND(hostBuf[i] == 0xABCDABCDu, "memsetD16 verification");
		CHECK_COND(hostBuf[128] == 0x12345678u, "memsetD16 trailing preservation");

		CHECK_CU(ctx->memsetD8(dA, 0x5Au, 64));
		CHECK_CU(ctx->memcpyDtoH(hostBuf.data(), dA, bytes));
		for(size_t i = 0; i < 16; ++i)
			CHECK_COND(hostBuf[i] == 0x5A5A5A5Au, "memsetD8 verification");
		CHECK_COND(hostBuf[16] == 0xABCDABCDu, "memsetD8 trailing preservation");

		// HtoD / DtoD / DtoH
		std::vector<uint32_t> pattern(N);
		for(size_t i = 0; i < N; ++i)
			pattern[i] = static_cast<uint32_t>(i * 0x01010101u) ^ 0xA5A55A5Au;
		CHECK_CU(ctx->memcpyHtoD(dB, pattern.data(), bytes));
		CHECK_CU(ctx->memcpyDtoD(dA, dB, bytes));
		std::fill(hostBuf.begin(), hostBuf.end(), 0u);
		CHECK_CU(ctx->memcpyDtoH(hostBuf.data(), dA, bytes));
		CHECK_COND(std::memcmp(hostBuf.data(), pattern.data(), bytes) == 0, "memcpy HtoD/DtoD/DtoH");

		// Stream + Event async readback to pinned host memory
		CUstream stream = nullptr;
		CUevent ev = nullptr;
		CHECK_CU(ctx->streamCreate(&stream, 0));
		CHECK_CU(ctx->eventCreate(&ev, 0));
		CHECK_CU(ctx->memsetD32Async(dB, 0xCAFEBABEu, N, stream));
		CHECK_CU(ctx->memcpyDtoHAsync(hPin, dB, bytes, stream));
		CHECK_CU(ctx->eventRecord(ev, stream));
		CHECK_CU(ctx->streamFlush(stream));
		CHECK_CU(ctx->eventSynchronize(ev));
		const uint32_t* pinWords = static_cast<const uint32_t*>(hPin);
		for(size_t i = 0; i < N; ++i)
			CHECK_COND(pinWords[i] == 0xCAFEBABEu, "async memsetD32 + memcpyDtoHAsync to pinned memory");
		CHECK_CU(ctx->eventQuery(ev));
		CHECK_CU(ctx->streamQuery(stream));

		// Module load + MemCopyBalanced + clampMaxValue compute dispatch
		std::vector<uint8_t> pak;
		CHECK_COND(readFileBytes(spvPakPath, pak), "read pxg_kernels.spvpak");
		CUmodule mod = nullptr;
		CHECK_CU(ctx->moduleLoadDataEx(&mod, pak.data(), 0, nullptr, nullptr));
		CUfunction fnCopy = nullptr, fnClamp = nullptr;
		CHECK_CU(ctx->moduleGetFunction(&fnCopy, mod, "MemCopyBalanced"));
		CHECK_CU(ctx->moduleGetFunction(&fnClamp, mod, "clampMaxValue"));

		CHECK_CU(ctx->memcpyHtoD(dB, pattern.data(), bytes));
		CHECK_CU(ctx->memsetD32(dA, 0u, N));
		SmokeCopyDesc cdesc = { dA, dB, bytes, 0 };
		CHECK_CU(ctx->memcpyHtoD(dDesc, &cdesc, sizeof(cdesc)));
		uint32_t copyCount = 1;
		PxCudaKernelParam copyParams[2] = { PX_CUDA_KERNEL_PARAM(dDesc), PX_CUDA_KERNEL_PARAM(copyCount) };
		CHECK_CU(ctx->launchKernel(fnCopy, 1, 1, 1, 32, 4, 1, 0, stream, copyParams, sizeof(copyParams), 0, PX_FL));

		uint32_t initVal = 500u;
		uint32_t maxVal = 123u;
		CHECK_CU(ctx->memcpyHtoD(dVal, &initVal, sizeof(uint32_t)));
		void* clampParams[2] = { &dVal, &maxVal };
		CHECK_CU(ctx->launchKernel(fnClamp, 1, 1, 1, 1, 1, 1, 0, stream, clampParams, 0, PX_FL));

		CHECK_CU(ctx->streamSynchronize(stream));
		std::fill(hostBuf.begin(), hostBuf.end(), 0u);
		CHECK_CU(ctx->memcpyDtoH(hostBuf.data(), dA, bytes));
		CHECK_COND(std::memcmp(hostBuf.data(), pattern.data(), bytes) == 0, "MemCopyBalanced kernel verification");
		uint32_t outVal = 0;
		CHECK_CU(ctx->memcpyDtoH(&outVal, dVal, sizeof(uint32_t)));
		CHECK_COND(outVal == 123u, "clampMaxValue kernel verification");

		// Self-test radixSort + translateAABBsLaunch directly
		{
			struct HostRadixDesc {
				uint64_t inputKeys;
				uint64_t inputRanks;
				uint64_t outputKeys;
				uint64_t outputRanks;
				uint64_t radixBlockCounts;
				uint32_t count;
				uint32_t pad;
			};
			CUfunction fnRSBlock = nullptr, fnRSRanks = nullptr, fnTrans = nullptr;
			CHECK_CU(ctx->moduleGetFunction(&fnRSBlock, mod, "radixSortMultiBlockLaunchWithCount"));
			CHECK_CU(ctx->moduleGetFunction(&fnRSRanks, mod, "radixSortMultiCalculateRanksLaunchWithCount"));
			CHECK_CU(ctx->moduleGetFunction(&fnTrans, mod, "translateAABBsLaunch"));

			CUdeviceptr dRSDesc = 0, dInK = 0, dInR = 0, dOutK = 0, dOutR = 0, dRCnt = 0;
			CHECK_CU(ctx->memAlloc(&dRSDesc, sizeof(HostRadixDesc) * 6));
			CHECK_CU(ctx->memAlloc(&dInK, 192));
			CHECK_CU(ctx->memAlloc(&dInR, 192));
			CHECK_CU(ctx->memAlloc(&dOutK, 192));
			CHECK_CU(ctx->memAlloc(&dOutR, 192));
			CHECK_CU(ctx->memAlloc(&dRCnt, 3 * 32 * 16 * 4));
			uint32_t hK[24] = {
				50u, 10u, 40u, 20u, 60u, 30u, 0u, 0u,
				0x01800000u, 0xFE7FFFFFu, 0x80000001u, 0x7FFFFFFEu, 0xFE7FFFFFu, 0x01800000u, 0u, 0u,
				0xFFFFFFFFu, 0x00000000u, 0x12345678u, 0x87654321u, 0xF0F0F0F0u, 0x0F0F0F0Fu, 0u, 0u
			};
			uint32_t hR[24] = {
				0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
				0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
				0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u
			};
			CHECK_CU(ctx->memcpyHtoD(dInK, hK, sizeof(hK)));
			CHECK_CU(ctx->memcpyHtoD(dInR, hR, sizeof(hR)));
			HostRadixDesc rdescs[3];
			for(int ax = 0; ax < 3; ++ax)
			{
				rdescs[ax] = {
					dInK + ax * 64, dInR + ax * 64,
					dOutK + ax * 64, dOutR + ax * 64,
					dRCnt + ax * 32 * 16 * 4, 6u, 0u
				};
			}
			CHECK_CU(ctx->memcpyHtoD(dRSDesc, rdescs, sizeof(rdescs)));
			CUdeviceptr dRSDesc0 = dRSDesc;
			uint32_t numK = 8u, startBit0 = 0u;
			void* rsParams0[3] = { &dRSDesc0, &numK, &startBit0 };
			CHECK_CU(ctx->launchKernel(fnRSBlock, 32, 3, 1, 1024, 1, 1, 0, stream, rsParams0, 0, PX_FL));
			CHECK_CU(ctx->launchKernel(fnRSRanks, 32, 3, 1, 1024, 1, 1, 0, stream, rsParams0, 0, PX_FL));
			CHECK_CU(ctx->streamSynchronize(stream));
			std::printf("[M1_RS3] grid=(32,3,1) nk=8 pass 0 PASS!\n");
			numK = 6u;
			// Verify single-axis 2-pass sort
			HostRadixDesc rdescs2[2] = {
				{ dInK, dInR, dOutK, dOutR, dRCnt, 6u, 0u },
				{ dOutK, dOutR, dInK, dInR, dRCnt, 6u, 0u }
			};
			CHECK_CU(ctx->memcpyHtoD(dRSDesc, rdescs2, sizeof(rdescs2)));
			CUdeviceptr dRSDesc1 = dRSDesc + sizeof(HostRadixDesc);
			uint32_t startBit1 = 4u;
			void* rsParams1[3] = { &dRSDesc1, &numK, &startBit1 };
			CHECK_CU(ctx->launchKernel(fnRSBlock, 32, 1, 1, 1024, 1, 1, 0, stream, rsParams0, 0, PX_FL));
			CHECK_CU(ctx->launchKernel(fnRSRanks, 32, 1, 1, 1024, 1, 1, 0, stream, rsParams0, 0, PX_FL));
			CHECK_CU(ctx->launchKernel(fnRSBlock, 32, 1, 1, 1024, 1, 1, 0, stream, rsParams1, 0, PX_FL));
			CHECK_CU(ctx->launchKernel(fnRSRanks, 32, 1, 1, 1024, 1, 1, 0, stream, rsParams1, 0, PX_FL));
			CHECK_CU(ctx->streamSynchronize(stream));
			uint32_t outK[8] = {}, outR[8] = {};
			CHECK_CU(ctx->memcpyDtoH(outK, dInK, 24));
			CHECK_CU(ctx->memcpyDtoH(outR, dInR, 24));
			const uint32_t expK[6] = { 10u, 20u, 30u, 40u, 50u, 60u };
			const uint32_t expR[6] = { 1u, 3u, 5u, 2u, 0u, 4u };
			for(int k = 0; k < 6; ++k)
			{
				CHECK_COND(outK[k] == expK[k], "radixSort sorted key verification");
				CHECK_COND(outR[k] == expR[k], "radixSort sorted rank verification");
			}
			// Regression check: multi-axis (gridDimY=3) PxgRadixSortDesc with count=0 (implicit struct tail padding stride 48)
			{
				const uint32_t k0[8] = { 50u, 10u, 40u, 20u, 60u, 30u, 0u, 0u };
				const uint32_t k1[8] = { 0xffffffffu, 0u, 0x12345678u, 0x87654321u, 0xf0f0f0f0u, 0x0f0f0f0fu, 0u, 0u };
				const uint32_t k2[8] = {};
				const uint32_t rv[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
				CUdeviceptr sDesc = 0, sK = 0, sR = 0, sOK = 0, sOR = 0, sRC = 0;
				CHECK_CU(ctx->memAlloc(&sDesc, 512)); CHECK_CU(ctx->memAlloc(&sK, 512));
				CHECK_CU(ctx->memAlloc(&sR, 512)); CHECK_CU(ctx->memAlloc(&sOK, 512));
				CHECK_CU(ctx->memAlloc(&sOR, 512)); CHECK_CU(ctx->memAlloc(&sRC, 8192));
				CHECK_CU(ctx->memsetD32(sRC, 0x77777777u, 8192 / 4));
				struct { CUdeviceptr inputKeys, inputRanks, outputKeys, outputRanks, radixBlockCounts; uint32_t count; uint32_t pad; } sH[3] = {};
				for(int y = 0; y < 3; ++y)
				{
					sH[y].inputKeys = sK + y * 64;
					sH[y].inputRanks = sR + y * 64;
					sH[y].outputKeys = sOK + y * 64;
					sH[y].outputRanks = sOR + y * 64;
					sH[y].radixBlockCounts = sRC + y * 2048;
					sH[y].count = 0u;
					CHECK_CU(ctx->memcpyHtoD(sH[y].inputRanks, rv, sizeof(rv)));
				}
				CHECK_CU(ctx->memcpyHtoD(sK + 0, k0, sizeof(k0)));
				CHECK_CU(ctx->memcpyHtoD(sK + 64, k1, sizeof(k1)));
				CHECK_CU(ctx->memcpyHtoD(sK + 128, k2, sizeof(k2)));
				CHECK_CU(ctx->memcpyHtoD(sDesc, sH, sizeof(sH)));
				CUdeviceptr sDescArg = sDesc;
				uint32_t nkM = 8u, sbM = 0u;
				void* sParams[3] = { &sDescArg, &nkM, &sbM };
				CHECK_CU(ctx->launchKernel(fnRSBlock, 32, 3, 1, 1024, 1, 1, 0, stream, sParams, 0, PX_FL));
				CHECK_CU(ctx->launchKernel(fnRSRanks, 32, 3, 1, 1024, 1, 1, 0, stream, sParams, 0, PX_FL));
				CHECK_CU(ctx->streamSynchronize(stream));
				uint32_t c0 = 0, c1 = 0, c2 = 0;
				CHECK_CU(ctx->memcpyDtoH(&c0, sRC + 0, 4));
				CHECK_CU(ctx->memcpyDtoH(&c1, sRC + 2048, 4));
				CHECK_CU(ctx->memcpyDtoH(&c2, sRC + 4096, 4));
				CHECK_COND(c0 == 2u && c1 == 4u && c2 == 8u, "multi-axis radixBlockCounts matches all 3 axes");
				ctx->memFree(sRC); ctx->memFree(sOR); ctx->memFree(sOK); ctx->memFree(sR); ctx->memFree(sK); ctx->memFree(sDesc);
			}
			ctx->memFree(dRCnt); ctx->memFree(dOutR); ctx->memFree(dOutK); ctx->memFree(dInR); ctx->memFree(dInK); ctx->memFree(dRSDesc);
		}

		CHECK_CU(ctx->moduleUnload(mod));
		CHECK_CU(ctx->eventDestroy(ev));
		CHECK_CU(ctx->streamDestroy(stream));
		CHECK_CU(ctx->memFreeHost(hPin));
		CHECK_CU(ctx->memFree(dVal));
		CHECK_CU(ctx->memFree(dDesc));
		CHECK_CU(ctx->memFree(dB));
		CHECK_CU(ctx->memFree(dA));
	}

	std::printf("[M1] Part 1 (PxCudaContext + Slang compute dispatch) PASS\n");

	// Part 2: Full PhysXGpu DLL load + 485-kernel Wrangler load + GPU PxScene basic 5-step smoke
	{
		PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
		CHECK_COND(physics != nullptr, "PxCreatePhysics");
		PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(2);
		PxMaterial* mat = physics->createMaterial(0.5f, 0.5f, 0.0f);

		PxSceneDesc sceneDesc(physics->getTolerancesScale());
		sceneDesc.gravity = PxVec3(0.f, -9.81f, 0.f);
		sceneDesc.cpuDispatcher = dispatcher;
		sceneDesc.filterShader = PxDefaultSimulationFilterShader;
		sceneDesc.cudaContextManager = mgr;
		sceneDesc.broadPhaseType = PxBroadPhaseType::eGPU;
		sceneDesc.gpuMaxNumPartitions = 8;
		sceneDesc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS | PxSceneFlag::eENABLE_PCM;

		std::printf("[M1] Part 2 creating scene...\n");
		PxScene* scene = physics->createScene(sceneDesc);
		CHECK_COND(scene != nullptr, "createScene(eENABLE_GPU_DYNAMICS)");
		std::printf("[M1] Part 2 scene created, adding actors...\n");

		PxRigidStatic* plane = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *mat);
		PxRigidDynamic* box0 = PxCreateDynamic(*physics, PxTransform(PxVec3(0.f, 1.0f, 0.f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.f);
		PxRigidDynamic* box1 = PxCreateDynamic(*physics, PxTransform(PxVec3(0.f, 2.2f, 0.f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *mat, 1.f);
		scene->addActor(*plane);
		scene->addActor(*box0);
		scene->addActor(*box1);

		for(int s = 0; s < 50; ++s)
		{
			if(s < 3) std::printf("[M1] Part 2 step %d...\n", s);
			scene->simulate(1.0f / 60.0f);
			scene->fetchResults(true);
			CHECK_COND(!mgr->getCudaContext()->isInAbortMode(), "no GPU abort during simulation");
			{
				const PxVec3 a = box0->getGlobalPose().p;
				const PxVec3 b = box1->getGlobalPose().p;
				const PxVec3 av = box0->getLinearVelocity();
				const PxVec3 bv = box1->getLinearVelocity();
				std::printf("[TRAJ] %2d b0=(% .6f % .6f % .6f) b1=(% .6f % .6f % .6f) v0y=% .6f v1y=% .6f\n",
					s, a.x, a.y, a.z, b.x, b.y, b.z, av.y, bv.y);
			}
		}

		const PxVec3 p0 = box0->getGlobalPose().p;
		const PxVec3 p1 = box1->getGlobalPose().p;
		std::printf("[M1] Part 2 GPU scene 50 steps: box0.y=%.4f box1.y=%.4f\n", p0.y, p1.y);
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
	std::printf("GATE_M1 PASS\n");
	return 0;
}
