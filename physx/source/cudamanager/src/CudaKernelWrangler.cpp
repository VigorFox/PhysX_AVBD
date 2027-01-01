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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "foundation/PxPreprocessor.h"
#include "foundation/PxAssert.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxString.h"

// from the point of view of this source file the GPU library is linked statically
#ifndef PX_PHYSX_GPU_STATIC
	#define PX_PHYSX_GPU_STATIC
#endif
#include "PxPhysXGpu.h"

#if (PX_LINUX || PX_OSX) && PX_CLANG
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdocumentation"
#pragma clang diagnostic ignored "-Wdisabled-macro-expansion"
#endif
#include "cudamanager/PxCudaDriverApi.h"
#if (PX_LINUX || PX_OSX) && PX_CLANG
#pragma clang diagnostic pop
#endif

#include <texture_types.h>
#include <vector_types.h>

#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgSlangSpvPak.h"
#include "PxgSlangMetalPak.h"

#if PX_WINDOWS_FAMILY
#include "foundation/windows/PxWindowsInclude.h"
#elif PX_OSX
#include <dlfcn.h>
#include <mach-o/dyld.h>
#endif

#include "CudaKernelWrangler.h"

using namespace physx;

const char* KernelWrangler::getCuFunctionName(uint16_t funcIndex) const
{
	// PT: this is wrong, functions there are not listed in the same order as mCuFunctions
	//return gFunctionTable[funcIndex].functionName;
	return mKernelNames[funcIndex];
}

static bool slangModuleEnabled(const char* env, const char* moduleName)
{
	if (!env || !env[0] || !moduleName || !moduleName[0])
		return false;
	const size_t targetLen = strlen(moduleName);
	const char* p = env;
	while (*p)
	{
		while (*p == ' ' || *p == ',' || *p == ';') ++p;
		const char* start = p;
		while (*p && *p != ',' && *p != ';' && *p != ' ') ++p;
		const size_t len = static_cast<size_t>(p - start);
		if (len == 3 && !strncmp(start, "all", 3))
			return true;
		if (len == 1 && start[0] == '1' && !strcmp(moduleName, "gpucommon"))
			return true;
		if (len == targetLen && !strncmp(start, moduleName, targetLen))
			return true;
	}
	return false;
}

static bool tryReadSpvPakFile(const char* path, PxArray<PxU8>& storage)
{
	if (!path || !path[0])
		return false;
	FILE* fp = fopen(path, "rb");
	if (!fp)
		return false;
	if (fseek(fp, 0, SEEK_END) != 0)
	{
		fclose(fp);
		return false;
	}
	long fsz = ftell(fp);
	if (fsz <= static_cast<long>(sizeof(PxgSpvPakHeader)) || fseek(fp, 0, SEEK_SET) != 0)
	{
		fclose(fp);
		return false;
	}
	storage.resize(static_cast<PxU32>(fsz));
	const size_t nread = fread(storage.begin(), 1, static_cast<size_t>(fsz), fp);
	fclose(fp);
	if (nread != static_cast<size_t>(fsz))
	{
		storage.clear();
		return false;
	}
	const PxgSpvPakHeader* hdr = reinterpret_cast<const PxgSpvPakHeader*>(storage.begin());
	if (hdr->magic != PXG_SPV_PAK_MAGIC || hdr->version != PXG_SPV_PAK_VERSION)
	{
		storage.clear();
		return false;
	}
	return true;
}

static const void* locatePxgSpvPak(PxArray<PxU8>& tempStorage)
{
	const char* envPath = getenv("PXG_SPVPAK_PATH");
	if (envPath && tryReadSpvPakFile(envPath, tempStorage))
		return tempStorage.begin();

#if PX_WINDOWS_FAMILY
	HMODULE selfMod = NULL;
	if (GetModuleHandleExA(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		reinterpret_cast<LPCSTR>(&locatePxgSpvPak),
		&selfMod) && selfMod)
	{
		HRSRC res = FindResourceA(
			selfMod,
			reinterpret_cast<LPCSTR>(static_cast<uintptr_t>(101)),
			reinterpret_cast<LPCSTR>(static_cast<uintptr_t>(10))); // RT_RCDATA == 10
		if (res)
		{
			HGLOBAL hglob = LoadResource(selfMod, res);
			const DWORD sz = SizeofResource(selfMod, res);
			const void* ptr = hglob ? LockResource(hglob) : NULL;
			if (ptr && sz >= sizeof(PxgSpvPakHeader))
			{
				const PxgSpvPakHeader* hdr = reinterpret_cast<const PxgSpvPakHeader*>(ptr);
				if (hdr->magic == PXG_SPV_PAK_MAGIC && hdr->version == PXG_SPV_PAK_VERSION)
					return ptr;
			}
		}

		char dirBuf[1024] = {};
		const DWORD n = GetModuleFileNameA(selfMod, dirBuf, sizeof(dirBuf) - 32);
		if (n > 0 && n < sizeof(dirBuf) - 32)
		{
			char* slash = strrchr(dirBuf, '\\');
			char* fslash = strrchr(dirBuf, '/');
			char* sep = (slash && (!fslash || slash > fslash)) ? slash : fslash;
			if (sep)
			{
				strcpy(sep + 1, "pxg_kernels.spvpak");
				if (tryReadSpvPakFile(dirBuf, tempStorage))
					return tempStorage.begin();
			}
		}
	}

	{
		char exeBuf[1024] = {};
		const DWORD n = GetModuleFileNameA(NULL, exeBuf, sizeof(exeBuf) - 32);
		if (n > 0 && n < sizeof(exeBuf) - 32)
		{
			char* slash = strrchr(exeBuf, '\\');
			char* fslash = strrchr(exeBuf, '/');
			char* sep = (slash && (!fslash || slash > fslash)) ? slash : fslash;
			if (sep)
			{
				strcpy(sep + 1, "pxg_kernels.spvpak");
				if (tryReadSpvPakFile(exeBuf, tempStorage))
					return tempStorage.begin();
			}
		}
	}
#endif

	const char* candidates[] = {
		"pxg_kernels.spvpak",
		"sdk_gpu_source_bin/pxg_slang_spv/pxg_kernels.spvpak",
		"physx/compiler/vc17win64-slang-gpu/sdk_gpu_source_bin/pxg_slang_spv/pxg_kernels.spvpak"
	};
	for (uint32_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i)
	{
		if (tryReadSpvPakFile(candidates[i], tempStorage))
			return tempStorage.begin();
	}
	return NULL;
}

static bool tryReadMetalPakFile(const char* path, PxArray<PxU8>& storage)
{
	if (!path || !path[0])
		return false;
	FILE* fp = fopen(path, "rb");
	if (!fp)
		return false;
	if (fseek(fp, 0, SEEK_END) != 0)
	{
		fclose(fp);
		return false;
	}
	long fsz = ftell(fp);
	if (fsz <= static_cast<long>(sizeof(PxgMetalPakHeader)) || fseek(fp, 0, SEEK_SET) != 0)
	{
		fclose(fp);
		return false;
	}
	storage.resize(static_cast<PxU32>(fsz));
	const size_t nread = fread(storage.begin(), 1, static_cast<size_t>(fsz), fp);
	fclose(fp);
	if (nread != static_cast<size_t>(fsz))
	{
		storage.clear();
		return false;
	}
	const PxgMetalPakHeader* hdr = reinterpret_cast<const PxgMetalPakHeader*>(storage.begin());
	if (hdr->magic != PXG_METAL_PAK_MAGIC || hdr->version != PXG_METAL_PAK_VERSION)
	{
		storage.clear();
		return false;
	}
	return true;
}

static const void* locatePxgMetalPak(PxArray<PxU8>& tempStorage)
{
	if (const char* envPath = getenv("PXG_METAL_PAK"))
	{
		if (tryReadMetalPakFile(envPath, tempStorage))
			return tempStorage.begin();
	}
	if (const char* envPath2 = getenv("PXG_METALPAK_PATH"))
	{
		if (tryReadMetalPakFile(envPath2, tempStorage))
			return tempStorage.begin();
	}

#if PX_OSX
	Dl_info dlInfo;
	if (dladdr(reinterpret_cast<const void*>(&locatePxgMetalPak), &dlInfo) != 0 && dlInfo.dli_fname)
	{
		char dirBuf[1024] = {};
		Pxsnprintf(dirBuf, sizeof(dirBuf) - 32, "%s", dlInfo.dli_fname);
		char* sep = strrchr(dirBuf, '/');
		if (sep)
		{
			strcpy(sep + 1, "pxg_kernels.metalpak");
			if (tryReadMetalPakFile(dirBuf, tempStorage))
				return tempStorage.begin();
		}
	}

	{
		char exeBuf[1024] = {};
		uint32_t exeSize = sizeof(exeBuf) - 32;
		if (_NSGetExecutablePath(exeBuf, &exeSize) == 0)
		{
			char* sep = strrchr(exeBuf, '/');
			if (sep)
			{
				strcpy(sep + 1, "pxg_kernels.metalpak");
				if (tryReadMetalPakFile(exeBuf, tempStorage))
					return tempStorage.begin();
			}
		}
	}
#endif

	const char* candidates[] = {
		"pxg_kernels.metalpak",
		"sdk_gpu_source_bin/pxg_slang_metal/pxg_kernels.metalpak",
		"physx/compiler/mac-aarch64-slang-metal/sdk_gpu_source_bin/pxg_slang_metal/pxg_kernels.metalpak"
	};
	for (uint32_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i)
	{
		if (tryReadMetalPakFile(candidates[i], tempStorage))
			return tempStorage.begin();
	}
	return NULL;
}

static bool isWgslPakDir(const char* dir)
{
	if (!dir || !dir[0])
		return false;
	const char* probes[] = { "manifest.json", "gpucommon_MemCopyBalanced.wgsl" };
	for (uint32_t i = 0; i < sizeof(probes) / sizeof(probes[0]); ++i)
	{
		char buf[1024];
		Pxsnprintf(buf, sizeof(buf), "%s/%s", dir, probes[i]);
		if (FILE* fp = fopen(buf, "rb"))
		{
			fclose(fp);
			return true;
		}
	}
	return false;
}

static bool locatePxgWgslPakDir(char* outBuf, size_t outBytes)
{
	if (!outBuf || outBytes == 0)
		return false;
	outBuf[0] = '\0';

	if (const char* envDir = getenv("PXG_WGSL_PAK_DIR"))
	{
		if (isWgslPakDir(envDir))
		{
			Pxsnprintf(outBuf, outBytes, "%s", envDir);
			return true;
		}
	}

#if PX_WINDOWS_FAMILY
	HMODULE selfMod = NULL;
	if (GetModuleHandleExA(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		reinterpret_cast<LPCSTR>(&locatePxgWgslPakDir),
		&selfMod) && selfMod)
	{
		char dirBuf[1024] = {};
		const DWORD n = GetModuleFileNameA(selfMod, dirBuf, sizeof(dirBuf) - 32);
		if (n > 0 && n < sizeof(dirBuf) - 32)
		{
			char* slash = strrchr(dirBuf, '\\');
			char* fslash = strrchr(dirBuf, '/');
			char* sep = (slash && (!fslash || slash > fslash)) ? slash : fslash;
			if (sep)
			{
				strcpy(sep + 1, "pxg_wgsl");
				if (isWgslPakDir(dirBuf))
				{
					Pxsnprintf(outBuf, outBytes, "%s", dirBuf);
					return true;
				}
			}
		}
	}

	{
		char exeBuf[1024] = {};
		const DWORD n = GetModuleFileNameA(NULL, exeBuf, sizeof(exeBuf) - 32);
		if (n > 0 && n < sizeof(exeBuf) - 32)
		{
			char* slash = strrchr(exeBuf, '\\');
			char* fslash = strrchr(exeBuf, '/');
			char* sep = (slash && (!fslash || slash > fslash)) ? slash : fslash;
			if (sep)
			{
				strcpy(sep + 1, "pxg_wgsl");
				if (isWgslPakDir(exeBuf))
				{
					Pxsnprintf(outBuf, outBytes, "%s", exeBuf);
					return true;
				}
			}
		}
	}
#endif

	const char* candidates[] = {
		"/pxg_wgsl",
		"pxg_wgsl",
		"physx/compiler/vc17win64-slang-gpu/out/bin/win.x86_64.vc143.md/checked/pxg_wgsl"
	};
	for (uint32_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i)
	{
		if (isWgslPakDir(candidates[i]))
		{
			Pxsnprintf(outBuf, outBytes, "%s", candidates[i]);
			return true;
		}
	}
	return false;
}

KernelWrangler::~KernelWrangler()
{
	// PxgPhysXGpu caches one KernelWrangler per PxCudaContextManager* and may
	// destroy it after the user has already released PxCudaContextManager.
	// Do not dereference mCudaContextManager here; CUDA unloads modules when
	// the context is destroyed.
}

KernelWrangler::KernelWrangler(PxCudaContextManager& cudaContextManager, PxErrorCallback& errorCallback, const char** funcNames, uint16_t numFuncs,
	const SlangModuleOverride* slangOverrides, uint32_t numSlangOverrides)
	: mError(false)
	, mAllowUnresolvedFuncs(false)
	, mKernelNames(NULL)
	, mCuFunctions("CuFunctions")
	, mSlangModules("SlangModules")
	, mCudaContextManager(cudaContextManager)
	, mCudaContext(cudaContextManager.getCudaContext())
	, mErrorCallback(errorCallback)
{
	// PT: TODO: consider revisiting this code so that the function order is kept the same between mCuFunctions and gFunctionTable.
	// That way the initial getCuFunctionName implementation could be kept and we could decouple the code from the external funcNames array again.

	// PT: proper names defined in PxgKernelWrangler.cpp. We assume the data there remains valid for the lifetime of the app and we don't need to do a copy.
	PX_ASSERT(funcNames);
	mKernelNames = funcNames;

	// matchup funcNames to CUDA modules, get CUfunction handles
	CUmodule* cuModules = cudaContextManager.getCuModules();
	PxKernelIndex* cuFunctionTable = PxGpuGetCudaFunctionTable();
	const PxU32 cuFunctionTableSize = PxGpuGetCudaFunctionTableSize();

	mCuFunctions.resize(numFuncs, NULL);

	if (mCudaContextManager.tryAcquireContext())
	{
		if (mCudaContext && !mCudaContext->isCudaBackend())
		{
			if (mCudaContext->usesMetalBackend())
			{
				PxArray<PxU8> pakStorage;
				const void* pakPtr = locatePxgMetalPak(pakStorage);
				if (!pakPtr)
				{
					mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, "Failed to locate Slang Metal bundle (pxg_kernels.metalpak).", PX_FL);
					mError = true;
				}
				else
				{
					CUmodule metalMod = NULL;
					PxCUresult loadRes = mCudaContext->moduleLoadDataEx(&metalMod, pakPtr, 0, NULL, NULL);
					if (loadRes != CUDA_SUCCESS || !metalMod)
					{
						char buffer[256];
						Pxsnprintf(buffer, 256, "Failed to load Slang Metal bundle into Metal backend (error %u).", loadRes.value);
						mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
						mError = true;
					}
					else
					{
						mSlangModules.pushBack(metalMod);
						for (uint32_t i = 0; i < numFuncs; ++i)
						{
							if (!funcNames[i])
								continue;
							PxCUresult fnRes = mCudaContext->moduleGetFunction(&mCuFunctions[i], metalMod, funcNames[i]);
							if (fnRes != CUDA_SUCCESS || !mCuFunctions[i])
							{
								char buffer[256];
								Pxsnprintf(buffer, 256, "Missing Slang Metal kernel '%s' (error %u).", funcNames[i], fnRes.value);
								mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
								mError = true;
							}
						}
					}
				}

				mCudaContextManager.releaseContext();
				return;
			}

			if (mCudaContext->usesWgslLayout())
			{
				mAllowUnresolvedFuncs = true;
				char wgslDir[1024] = {};
				if (!locatePxgWgslPakDir(wgslDir, sizeof(wgslDir)))
				{
					mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, "Failed to locate Slang WGSL bundle directory (pxg_wgsl).", PX_FL);
					mError = true;
				}
				else
				{
					CUmodule wgslMod = NULL;
					PxCUresult loadRes = mCudaContext->moduleLoadDataEx(&wgslMod, wgslDir, 1u, NULL, NULL);
					if (loadRes != CUDA_SUCCESS || !wgslMod)
					{
						char buffer[256];
						Pxsnprintf(buffer, 256, "Failed to load Slang WGSL bundle directory into WebGPU backend (error %u).", loadRes.value);
						mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
						mError = true;
					}
					else
					{
						mSlangModules.pushBack(wgslMod);
						uint32_t loadedCount = 0;
						for (uint32_t i = 0; i < numFuncs; ++i)
						{
							if (!funcNames[i])
								continue;
							PxCUresult fnRes = mCudaContext->moduleGetFunction(&mCuFunctions[i], wgslMod, funcNames[i]);
							if (fnRes == CUDA_SUCCESS && mCuFunctions[i])
								++loadedCount;
						}
						if (loadedCount == 0u)
						{
							mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, "No Slang WGSL kernels loaded from pxg_wgsl directory.", PX_FL);
							mError = true;
						}
					}
				}

				mCudaContextManager.releaseContext();
				return;
			}

			PxArray<PxU8> pakStorage;
			const void* pakPtr = locatePxgSpvPak(pakStorage);
			if (!pakPtr)
			{
				mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, "Failed to locate Slang SPIR-V bundle (pxg_kernels.spvpak).", PX_FL);
				mError = true;
			}
			else
			{
				CUmodule spvMod = NULL;
				PxCUresult loadRes = mCudaContext->moduleLoadDataEx(&spvMod, pakPtr, 0, NULL, NULL);
				if (loadRes != CUDA_SUCCESS || !spvMod)
				{
					char buffer[256];
					Pxsnprintf(buffer, 256, "Failed to load Slang SPIR-V bundle into non-CUDA backend (error %u).", loadRes.value);
					mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
					mError = true;
				}
				else
				{
					mSlangModules.pushBack(spvMod);
					for (uint32_t i = 0; i < numFuncs; ++i)
					{
						if (!funcNames[i])
							continue;
						PxCUresult fnRes = mCudaContext->moduleGetFunction(&mCuFunctions[i], spvMod, funcNames[i]);
						if (fnRes != CUDA_SUCCESS || !mCuFunctions[i])
						{
							char buffer[256];
							Pxsnprintf(buffer, 256, "Missing Slang SPIR-V kernel '%s' (error %u).", funcNames[i], fnRes.value);
							mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
							mError = true;
						}
					}
				}
			}

			mCudaContextManager.releaseContext();
			return;
		}

		for (uint32_t i = 0; i < numFuncs; ++i)
		{
			if (!funcNames[i])
				continue;
			// search through all known functions
			for (uint32_t j = 0; ; ++j)
			{
				if (j == cuFunctionTableSize)
				{
					// printf("Could not find registered CUDA function '%s'.\n", funcNames[i]);

					char buffer[256];
					Pxsnprintf(buffer, 256, "Could not find registered CUDA function '%s'.", funcNames[i]);
					mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
					mError = true;
					break;
				}


				if (!Pxstrcmp(cuFunctionTable[j].functionName, funcNames[i]))
				{
					PxCUresult ret = mCudaContext->moduleGetFunction(&mCuFunctions[i], cuModules[cuFunctionTable[j].moduleIndex], funcNames[i]);
					if (ret != CUDA_SUCCESS)
					{
						char buffer[256];
						Pxsnprintf(buffer, 256, "Could not find CUDA module containing function '%s'.", funcNames[i]);
						mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
						mError = true;
						// return;
					}
					break;
				}
			}
		}

		// Controlled Slang PTX module overrides (PHYSX_GPU_SLANG_MODULES=gpucommon[,gpubroadphase|all]).
		const char* slangEnv = getenv("PHYSX_GPU_SLANG_MODULES");
		if (slangEnv && slangOverrides && numSlangOverrides)
		{
			for (uint32_t m = 0; m < numSlangOverrides; ++m)
			{
				const SlangModuleOverride& ov = slangOverrides[m];
				if (!ov.ptx || !slangModuleEnabled(slangEnv, ov.name))
					continue;
				CUmodule slangMod = NULL;
				PxCUresult loadRes = mCudaContext->moduleLoadDataEx(&slangMod, ov.ptx, 0, NULL, NULL);
				if (loadRes != CUDA_SUCCESS || !slangMod)
				{
					char buffer[256];
					Pxsnprintf(buffer, 256, "Failed to load Slang PTX module '%s' (CUDA error %u).", ov.name, loadRes.value);
					mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
					mError = true;
					continue;
				}
				mSlangModules.pushBack(slangMod);
				uint32_t overridden = 0;
				for (uint32_t e = 0; e < ov.entryCount; ++e)
				{
					const char* entryName = ov.entries[e];
					CUfunction slangFn = NULL;
					PxCUresult fnRes = mCudaContext->moduleGetFunction(&slangFn, slangMod, entryName);
					if (fnRes != CUDA_SUCCESS || !slangFn)
					{
						char buffer[256];
						Pxsnprintf(buffer, 256, "Slang module '%s' missing entry '%s' (CUDA error %u).", ov.name, entryName, fnRes.value);
						mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
						mError = true;
						continue;
					}
					for (uint32_t i = 0; i < numFuncs; ++i)
					{
						if (!funcNames[i])
							continue;
						if (!Pxstrcmp(funcNames[i], entryName))
						{
							mCuFunctions[i] = slangFn;
							++overridden;
						}
					}
				}
				fprintf(stderr, "[PXG_SLANG_WRANGLER] module=%s overridden=%u/%u\n", ov.name, overridden, ov.entryCount);
			}
		}

		mCudaContextManager.releaseContext();
	}
	else 
	{
		char buffer[256];
		Pxsnprintf(buffer, 256, "Failed to acquire the cuda context.");
		mErrorCallback.reportError(PxErrorCode::eINTERNAL_ERROR, buffer, PX_FL);
		mError = true;
	}
}

/*
 * Workaround hacks for using nvcc --compiler output object files
 * without linking with CUDART.  We must implement our own versions
 * of these functions that the object files are hard-coded to call into.
 * These calls are all made _before_ main() during static initialization
 * of this DLL.
 */

#include <driver_types.h>

#if PX_WINDOWS_FAMILY
#define CUDARTAPI __stdcall
#endif

struct uint3;
struct dim3;

extern "C"
void** CUDARTAPI __cudaRegisterFatBinary(void* fatBin)
{
	return PxGpuCudaRegisterFatBinary(fatBin);
}

extern "C"
void CUDARTAPI __cudaRegisterFatBinaryEnd(void ** /*fatCubinHandle*/)
{
}

extern "C"
void CUDARTAPI __cudaUnregisterFatBinary(void** fatCubinHandle)
{
	// jcarius: not ideal because the module may still be loaded
	PxGpuGetCudaModuleTable()[(int)(size_t) fatCubinHandle] = 0;
}

extern "C"
void CUDARTAPI __cudaRegisterTexture(void**, const struct textureReference*, const void**, const char*, int, int, int)
{
}

extern "C" void CUDARTAPI __cudaRegisterVar(void**, char*, char*, const char*, int, int, int, int)
{
}


extern "C" void CUDARTAPI __cudaRegisterShared(void**, void**)
{
}

extern "C"
void CUDARTAPI __cudaRegisterFunction(void** fatCubinHandle, const char*, 
	char*, const char* deviceName, int, uint3*, uint3*, dim3*, dim3*, int*)
{
	PxGpuCudaRegisterFunction((int)(size_t) fatCubinHandle, deviceName);
}

/* These functions are implemented just to resolve link dependencies */

extern "C"
cudaError_t CUDARTAPI cudaLaunch(const char* entry)
{
	PX_UNUSED(entry);
	return cudaSuccess;
}

extern "C"
cudaError_t CUDARTAPI cudaLaunchKernel( const void* , dim3 , dim3 , void** , size_t , cudaStream_t  ) 
{
	return cudaSuccess;
}

extern "C"
cudaError_t CUDARTAPI cudaSetupArgument(const void*, size_t, size_t)
{
	return cudaSuccess;
}

extern "C"
struct cudaChannelFormatDesc CUDARTAPI cudaCreateChannelDesc(
    int x, int y, int z, int w, enum cudaChannelFormatKind f)
{
	struct cudaChannelFormatDesc desc;
	desc.x = x;
	desc.y = y;
	desc.z = z;
	desc.w = w;
	desc.f = f;
	return desc;
}

extern "C" 
cudaError_t CUDARTAPI __cudaPopCallConfiguration(
  dim3         *,
  dim3         *,
  size_t       *,
  void         *)
{
	return cudaSuccess;
}