// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Gate W0: validate every emitted WGSL entry through wgpu-native.
//
// `slangc -target wgsl` exits 0 for kernels it lowers to `ptr<, T>`, which is
// not valid WGSL. Checking only the compiler's exit code therefore reports
// false greens, so the inventory runs each entry through
// `wgpuDeviceCreateShaderModule` + `wgpuDeviceCreateComputePipeline` here.

#include "PxPhysicsAPI.h"
#include "cudamanager/PxCudaDriverApi.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace physx;

int main(int argc, char** argv)
{
	if(argc < 3)
	{
		std::fprintf(stderr, "usage: %s <wgsl-pak-dir> <entry> [entry ...]\n", argv[0]);
		return 2;
	}
	const char* pakDir = argv[1];

	PxDefaultAllocator alloc;
	PxDefaultErrorCallback err;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, alloc, err);
	if(!foundation)
	{
		std::fprintf(stderr, "PxCreateFoundation failed\n");
		return 2;
	}

	PxCudaContextManagerDesc desc;
	PxCudaContextManager* mgr = PxCreateCudaContextManager(*foundation, desc, nullptr);
	if(!mgr || !mgr->contextIsValid())
	{
		std::fprintf(stderr, "WebGPU context creation failed\n");
		foundation->release();
		return 2;
	}
	PxCudaContext* ctx = mgr->getCudaContext();
	std::printf("[W0] device=\"%s\"\n", mgr->getDeviceName());

	CUmodule mod = nullptr;
	if(ctx->moduleLoadDataEx(&mod, pakDir, 0, nullptr, nullptr) != CUDA_SUCCESS)
	{
		std::fprintf(stderr, "moduleLoadDataEx failed\n");
		mgr->release();
		foundation->release();
		return 2;
	}

	PxU32 ok = 0, bad = 0;
	for(int i = 2; i < argc; ++i)
	{
		CUfunction fn = nullptr;
		const PxCUresult r = ctx->moduleGetFunction(&fn, mod, argv[i]);
		if(r == CUDA_SUCCESS && fn)
		{
			++ok;
			std::printf("PIPELINE_OK %s\n", argv[i]);
		}
		else
		{
			++bad;
			std::printf("PIPELINE_FAIL %s\n", argv[i]);
		}
	}

	std::printf("[W0] RESULT %u/%u pipelines\n", ok, ok + bad);
	mgr->release();
	foundation->release();
	return bad == 0 ? 0 : 1;
}
