// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// WebGPU PxCudaContext: one mega-arena storage buffer, CUdeviceptr = tag|offset.

#include "foundation/PxPreprocessor.h"

#if PX_SUPPORT_GPU_PHYSX

#include "WebGpuCudaContext.h"
#include "PxWebGpuCompute.h"

#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaDriverApi.h"

#include "foundation/PxAssert.h"
#include "foundation/PxAtomic.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxMath.h"
#include "foundation/PxString.h"
#include "foundation/PxUserAllocated.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if PX_WINDOWS_FAMILY
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "foundation/windows/PxWindowsInclude.h"
#endif

#if PX_EMSCRIPTEN
#include <emscripten.h>
#endif

namespace physx
{

#if PX_EMSCRIPTEN
EM_JS(int, pxWebGpuJsTakePrewarmChunk, (char* outBuf, int maxBytes), {
	const st = globalThis.__pxWebGpuState;
	if (!st || !Array.isArray(st.prewarmQueue) || st.prewarmQueue.length === 0) return 0;
	let out = '';
	while (st.prewarmQueue.length > 0) {
		const item = String(st.prewarmQueue[0] || '');
		const addLen = lengthBytesUTF8(item) + (out.length > 0 ? 1 : 0);
		if (out.length > 0 && lengthBytesUTF8(out) + addLen + 1 > maxBytes) break;
		st.prewarmQueue.shift();
		if (item.length === 0) continue;
		out += (out.length > 0 ? '\n' : '') + item;
	}
	if (out.length === 0) return 0;
	stringToUTF8(out, Number(outBuf), maxBytes);
	return 1;
});
#endif

#ifndef CUDA_ERROR_NOT_FOUND
#define CUDA_ERROR_NOT_FOUND 500
#endif

static const CUdeviceptr kWebGpuPtrTag = 0x5700000000000000ull;
static const size_t kArenaAlign = 256u;
#if PX_EMSCRIPTEN
static const size_t kDefaultArenaBytes = 768ull * 1024ull * 1024ull;
#else
static const size_t kDefaultArenaBytes = 1536ull * 1024ull * 1024ull;
#endif

static size_t alignUp(size_t v, size_t a)
{
	return (v + a - 1u) & ~(a - 1u);
}

static size_t alignDown(size_t v, size_t a)
{
	return v & ~(a - 1u);
}

static bool isWebGpuPtr(CUdeviceptr p)
{
	return (p & 0xFF00000000000000ull) == kWebGpuPtrTag;
}

static size_t ptrOffset(CUdeviceptr p)
{
	return static_cast<size_t>(p & 0xFFFFFFFFull);
}

static CUdeviceptr makePtr(size_t off)
{
	return kWebGpuPtrTag | static_cast<CUdeviceptr>(off);
}

#if PX_WINDOWS_FAMILY
static bool probeWgpuDll()
{
	HMODULE h = LoadLibraryA("wgpu_native.dll");
	if(!h)
		return false;
	FreeLibrary(h);
	return true;
}
#elif PX_EMSCRIPTEN
static bool probeWgpuDll() { return true; }
#else
static bool probeWgpuDll() { return false; }
#endif

// Parameter packing classification aligned with build_pxg_wgsl_pak.py manifest.
enum class WebGpuParamKind : uint8_t
{
	eUser = 0,
	eBlockDimX = 1,
	eBlockDimY = 2,
	eGridDimX = 3,
	eGroupDim3 = 4
};

struct WebGpuParamDesc
{
	uint32_t offset = 0;
	uint32_t size = 4;
	WebGpuParamKind kind = WebGpuParamKind::eUser;
	bool isBool = false;
	uint32_t userIndex = 0;
};

struct WebGpuManifestEntry
{
	std::string wgslFile;
	gpudevice::WebGpuBindingSlot slots[4] = {};
	uint32_t slotCount = 0;
	uint32_t uniformSize = 0;
	uint32_t workgroup[3] = {1, 1, 1};
	std::vector<WebGpuParamDesc> params;
	int32_t arenaBinding = -1;
	int32_t atomicBinding = -1;
	int32_t uniformBinding = -1;
	int32_t globalBinding = -1;
	int32_t arenaSlot = -1;
	int32_t atomicSlot = -1;
	uint32_t storageSlotCount = 0;
};

// One compiled WGSL entry: the shader module, its pipeline, and the binding /
// uniform layout the emitted source declares. The layout comes from manifest.json
// or parsed WGSL so the host never guesses a binding index or field offset.
struct WebGpuKernelEntry
{
	std::string name;
	std::string wgslPath;
	std::string wgsl;
	gpudevice::WebGpuPipelineSet pipes;
	bool wgslPrepared = false;
	bool pipelineReady = false;
	bool pipelineFailed = false;
	bool bindGroupsReady = false;
	gpudevice::WebGpuBindingSlot slots[4] = {};
	uint32_t slotCount = 0;
	uint32_t uniformSize = 0;
	uint32_t workgroup[3] = {1, 1, 1};
	std::vector<WebGpuParamDesc> params;
	int32_t arenaBinding = -1;
	int32_t atomicBinding = -1;
	int32_t uniformBinding = -1;
	int32_t globalBinding = -1;
	int32_t arenaSlot = -1;
	int32_t atomicSlot = -1;
	uint32_t storageSlotCount = 0;
	uint32_t globalUniformSize = 16;
};

static bool readTextFile(const std::string& path, std::string& out)
{
	std::ifstream f(path, std::ios::binary);
	if(!f)
		return false;
	std::ostringstream ss;
	ss << f.rdbuf();
	out = ss.str();
	return !out.empty();
}

// Slang lowers WaveGetLaneIndex() to @builtin(subgroup_invocation_id), which
static bool isWgslTokenChar(char c)
{
	const unsigned char u = static_cast<unsigned char>(c);
	return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9') || c == '_';
}

static size_t findMatchingDelim(const std::string& s, size_t openPos, size_t limit, char openCh, char closeCh)
{
	int depth = 0;
	for(size_t i = openPos; i < limit; ++i)
	{
		if(s[i] == openCh) ++depth;
		else if(s[i] == closeCh)
		{
			if(--depth == 0) return i;
		}
	}
	return std::string::npos;
}

static bool hasWgslKeyword(const std::string& s, size_t start, size_t end, const char* kw, size_t kwLen)
{
	size_t pos = start;
	while(pos + kwLen <= end)
	{
		pos = s.find(kw, pos);
		if(pos == std::string::npos || pos + kwLen > end)
			return false;
		const bool leftOk = (pos == start) || !isWgslTokenChar(s[pos - 1u]);
		const bool rightOk = (pos + kwLen >= end) || !isWgslTokenChar(s[pos + kwLen]);
		if(leftOk && rightOk)
			return true;
		pos += kwLen;
	}
	return false;
}

static bool hasUnescapedLoopJump(const std::string& s, size_t start, size_t end)
{
	size_t i = start;
	while(i < end)
	{
		if(!isWgslTokenChar(s[i]))
		{
			++i;
			continue;
		}
		const size_t tokStart = i;
		while(i < end && isWgslTokenChar(s[i])) ++i;
		const size_t len = i - tokStart;
		if((len == 5u && s.compare(tokStart, 5u, "break") == 0) ||
		   (len == 8u && s.compare(tokStart, 8u, "continue") == 0))
			return true;
		const bool isLoop = (len == 4u && s.compare(tokStart, 4u, "loop") == 0);
		const bool isCondBlock =
			(len == 5u && s.compare(tokStart, 5u, "while") == 0) ||
			(len == 3u && s.compare(tokStart, 3u, "for") == 0) ||
			(len == 6u && s.compare(tokStart, 6u, "switch") == 0);
		if(isLoop || isCondBlock)
		{
			size_t p = i;
			if(isCondBlock)
			{
				const size_t po = s.find('(', p);
				if(po == std::string::npos || po >= end) return false;
				const size_t pc = findMatchingDelim(s, po, end, '(', ')');
				if(pc == std::string::npos) return false;
				p = pc + 1u;
			}
			const size_t bo = s.find('{', p);
			if(bo == std::string::npos || bo >= end) return false;
			const size_t bc = findMatchingDelim(s, bo, end, '{', '}');
			if(bc == std::string::npos) return false;
			i = bc + 1u;
		}
	}
	return false;
}

// When native subgroups are unavailable (e.g. iOS Safari 26), warp shuffle/ballot
// are emulated via workgroup shared memory + workgroupBarrier(). WGSL strictly
// rejects workgroupBarrier() inside any branch/loop whose condition depends on
// read-write storage (gPxgArena_0) or workgroup memory, even when all threads
// agree on the value. Wrap branch/loop conditions that gate barrier-reaching
// control flow with _pxgUniBool(...) backed by workgroupUniformLoad().
static void uniformizeNonSubgroupBarriers(std::string& wgsl, const std::string& linTidExpr)
{
	if(wgsl.find("pxgWarpScratch_0") == std::string::npos)
		return;
	if(wgsl.find("_pxgUniLinTid") != std::string::npos)
		return;

	struct FnSpan
	{
		std::string name;
		size_t start = 0;
		size_t braceOpen = 0;
		size_t braceClose = 0;
	};
	std::vector<FnSpan> fns;
	const size_t N = wgsl.size();
	for(size_t i = 0; i < N; )
	{
		if(!isWgslTokenChar(wgsl[i])) { ++i; continue; }
		const size_t tokStart = i;
		while(i < N && isWgslTokenChar(wgsl[i])) ++i;
		if(i - tokStart == 2u && wgsl.compare(tokStart, 2u, "fn") == 0)
		{
			size_t p = i;
			while(p < N && (wgsl[p] == ' ' || wgsl[p] == '\t' || wgsl[p] == '\r' || wgsl[p] == '\n')) ++p;
			const size_t nameStart = p;
			while(p < N && isWgslTokenChar(wgsl[p])) ++p;
			if(p > nameStart)
			{
				size_t po = p;
				while(po < N && (wgsl[po] == ' ' || wgsl[po] == '\t' || wgsl[po] == '\r' || wgsl[po] == '\n')) ++po;
				if(po < N && wgsl[po] == '(')
				{
					const size_t pc = findMatchingDelim(wgsl, po, N, '(', ')');
					if(pc != std::string::npos)
					{
						const size_t bo = wgsl.find('{', pc + 1u);
						if(bo != std::string::npos)
						{
							const size_t bc = findMatchingDelim(wgsl, bo, N, '{', '}');
							if(bc != std::string::npos)
							{
								FnSpan fs;
								fs.name = wgsl.substr(nameStart, p - nameStart);
								fs.start = tokStart;
								fs.braceOpen = bo;
								fs.braceClose = bc;
								fns.push_back(fs);
								i = bc + 1u;
								continue;
							}
						}
					}
				}
			}
		}
	}

	auto collectCalls = [&](size_t start, size_t end, std::unordered_set<std::string>& out) {
		size_t i = start;
		while(i < end)
		{
			if(!isWgslTokenChar(wgsl[i])) { ++i; continue; }
			const size_t ts = i;
			while(i < end && isWgslTokenChar(wgsl[i])) ++i;
			size_t p = i;
			while(p < end && (wgsl[p] == ' ' || wgsl[p] == '\t' || wgsl[p] == '\r' || wgsl[p] == '\n')) ++p;
			if(p < end && wgsl[p] == '(')
				out.insert(wgsl.substr(ts, i - ts));
		}
	};

	std::unordered_set<std::string> barrierFns;
	barrierFns.insert("workgroupBarrier");
	barrierFns.insert("storageBarrier");
	barrierFns.insert("workgroupUniformLoad");
	std::vector<std::unordered_set<std::string>> fnCalls(fns.size());
	for(size_t fi = 0; fi < fns.size(); ++fi)
		collectCalls(fns[fi].braceOpen + 1u, fns[fi].braceClose, fnCalls[fi]);
	bool changed = true;
	while(changed)
	{
		changed = false;
		for(size_t fi = 0; fi < fns.size(); ++fi)
		{
			if(barrierFns.find(fns[fi].name) != barrierFns.end())
				continue;
			for(const auto& callee : fnCalls[fi])
			{
				if(barrierFns.find(callee) != barrierFns.end())
				{
					barrierFns.insert(fns[fi].name);
					changed = true;
					break;
				}
			}
		}
	}

	const size_t compPos = wgsl.find("@compute");
	if(compPos == std::string::npos)
		return;
	const FnSpan* entryFn = nullptr;
	for(const auto& fn : fns)
	{
		if(fn.start > compPos)
		{
			entryFn = &fn;
			break;
		}
	}
	if(!entryFn || barrierFns.find(entryFn->name) == barrierFns.end())
		return;

	auto hasBarrierCall = [&](size_t start, size_t end) -> bool {
		size_t i = start;
		while(i < end)
		{
			if(!isWgslTokenChar(wgsl[i])) { ++i; continue; }
			const size_t ts = i;
			while(i < end && isWgslTokenChar(wgsl[i])) ++i;
			size_t p = i;
			while(p < end && (wgsl[p] == ' ' || wgsl[p] == '\t' || wgsl[p] == '\r' || wgsl[p] == '\n')) ++p;
			if(p < end && wgsl[p] == '(')
			{
				if(barrierFns.find(wgsl.substr(ts, i - ts)) != barrierFns.end())
					return true;
			}
		}
		return false;
	};

	struct TextEdit
	{
		size_t start;
		size_t end;
		std::string rep;
	};
	std::vector<TextEdit> edits;
	bool usedUniBool = false;

	std::function<void(size_t, size_t, bool, bool)> scanBlock =
		[&](size_t start, size_t end, bool inBarrierLoop, bool fnTailHasBarrier) {
			size_t i = start;
			while(i < end)
			{
				if(!isWgslTokenChar(wgsl[i])) { ++i; continue; }
				const size_t kwStart = i;
				while(i < end && isWgslTokenChar(wgsl[i])) ++i;
				const size_t kwLen = i - kwStart;

				if(kwLen == 4u && wgsl.compare(kwStart, 4u, "loop") == 0)
				{
					const size_t bo = wgsl.find('{', i);
					if(bo == std::string::npos || bo >= end) break;
					const size_t bc = findMatchingDelim(wgsl, bo, end, '{', '}');
					if(bc == std::string::npos) break;
					if(hasBarrierCall(bo + 1u, bc))
					{
						const bool tailB = fnTailHasBarrier || hasBarrierCall(bc + 1u, end);
						scanBlock(bo + 1u, bc, true, tailB);
					}
					i = bc + 1u;
					continue;
				}
				const bool isWhile = (kwLen == 5u && wgsl.compare(kwStart, 5u, "while") == 0);
				const bool isFor = (kwLen == 3u && wgsl.compare(kwStart, 3u, "for") == 0);
				const bool isSwitch = (kwLen == 6u && wgsl.compare(kwStart, 6u, "switch") == 0);
				if(isWhile || isFor || isSwitch)
				{
					const size_t po = wgsl.find('(', i);
					if(po == std::string::npos || po >= end) break;
					const size_t pc = findMatchingDelim(wgsl, po, end, '(', ')');
					if(pc == std::string::npos) break;
					const size_t bo = wgsl.find('{', pc + 1u);
					if(bo == std::string::npos || bo >= end) break;
					const size_t bc = findMatchingDelim(wgsl, bo, end, '{', '}');
					if(bc == std::string::npos) break;
					if(hasBarrierCall(bo + 1u, bc))
					{
						if(isWhile)
						{
							size_t cs = po + 1u, ce = pc;
							while(cs < ce && std::isspace(static_cast<unsigned char>(wgsl[cs]))) ++cs;
							while(ce > cs && std::isspace(static_cast<unsigned char>(wgsl[ce - 1u]))) --ce;
							const std::string cond = wgsl.substr(cs, ce - cs);
							if(cond != "true" && cond != "false")
							{
								edits.push_back({ po + 1u, pc, "_pxgUniBool(" + cond + ")" });
								usedUniBool = true;
							}
						}
						const bool tailB = fnTailHasBarrier || hasBarrierCall(bc + 1u, end);
						scanBlock(bo + 1u, bc, isWhile || isFor, tailB);
					}
					i = bc + 1u;
					continue;
				}
				if(kwLen == 2u && wgsl.compare(kwStart, 2u, "if") == 0)
				{
					const size_t co = wgsl.find('(', i);
					if(co == std::string::npos || co >= end) break;
					const size_t cc = findMatchingDelim(wgsl, co, end, '(', ')');
					if(cc == std::string::npos) break;
					const size_t to = wgsl.find('{', cc + 1u);
					if(to == std::string::npos || to >= end) break;
					const size_t tc = findMatchingDelim(wgsl, to, end, '{', '}');
					if(tc == std::string::npos) break;
					size_t after = tc + 1u;
					size_t eo = std::string::npos, ec = std::string::npos;
					size_t ws = after;
					while(ws < end && std::isspace(static_cast<unsigned char>(wgsl[ws]))) ++ws;
					if(ws + 4u <= end && wgsl.compare(ws, 4u, "else") == 0 &&
					   (ws + 4u == end || !isWgslTokenChar(wgsl[ws + 4u])))
					{
						size_t ws2 = ws + 4u;
						while(ws2 < end && std::isspace(static_cast<unsigned char>(wgsl[ws2]))) ++ws2;
						if(ws2 < end && wgsl[ws2] == '{')
						{
							eo = ws2;
							ec = findMatchingDelim(wgsl, eo, end, '{', '}');
							if(ec != std::string::npos)
								after = ec + 1u;
							else
								eo = std::string::npos;
						}
					}

					const bool thenHasB = hasBarrierCall(to + 1u, tc);
					const bool elseHasB = (eo != std::string::npos) && hasBarrierCall(eo + 1u, ec);
					const bool thenHasJump = hasUnescapedLoopJump(wgsl, to + 1u, tc);
					const bool elseHasJump = (eo != std::string::npos) && hasUnescapedLoopJump(wgsl, eo + 1u, ec);
					const bool thenHasRet = hasWgslKeyword(wgsl, to + 1u, tc, "return", 6u);
					const bool elseHasRet = (eo != std::string::npos) && hasWgslKeyword(wgsl, eo + 1u, ec, "return", 6u);
					const bool restHasB = fnTailHasBarrier || hasBarrierCall(after, end);

					const bool affectsLoop = inBarrierLoop && (thenHasJump || elseHasJump || thenHasRet || elseHasRet);
					const bool affectsTail = restHasB && (thenHasRet || elseHasRet);

					if(thenHasB || elseHasB || affectsLoop || affectsTail)
					{
						size_t cs = co + 1u, ce = cc;
						while(cs < ce && std::isspace(static_cast<unsigned char>(wgsl[cs]))) ++cs;
						while(ce > cs && std::isspace(static_cast<unsigned char>(wgsl[ce - 1u]))) --ce;
						const std::string cond = wgsl.substr(cs, ce - cs);
						if(cond != "true" && cond != "false")
						{
							edits.push_back({ co + 1u, cc, "_pxgUniBool(" + cond + ")" });
							usedUniBool = true;
						}
						if(thenHasB || (inBarrierLoop && (thenHasJump || thenHasRet)) || (restHasB && thenHasRet))
							scanBlock(to + 1u, tc, inBarrierLoop, restHasB);
						if(eo != std::string::npos &&
						   (elseHasB || (inBarrierLoop && (elseHasJump || elseHasRet)) || (restHasB && elseHasRet)))
							scanBlock(eo + 1u, ec, inBarrierLoop, restHasB);
					}
					i = after;
					continue;
				}
			}
		};

	for(const auto& fn : fns)
	{
		if(barrierFns.find(fn.name) == barrierFns.end())
			continue;
		if(fn.name == "pxgShfl_0" || fn.name == "pxgShfl_1" ||
		   fn.name == "pxgBallot_0" || fn.name == "pxgBallot_1")
			continue;
		scanBlock(fn.braceOpen + 1u, fn.braceClose, false, false);
	}

	if(!usedUniBool)
		return;

	if(linTidExpr.empty())
	{
		const size_t epOpen = wgsl.find('(', entryFn->start);
		const size_t epClose = (epOpen != std::string::npos) ? findMatchingDelim(wgsl, epOpen, N, '(', ')') : std::string::npos;
		if(epClose == std::string::npos)
			return;
		bool hasParams = false;
		for(size_t k = epOpen + 1u; k < epClose; ++k)
		{
			if(!std::isspace(static_cast<unsigned char>(wgsl[k]))) { hasParams = true; break; }
		}
		const std::string prefix = hasParams ? ", " : "";
		edits.push_back({ epClose, epClose, prefix + "@builtin(local_invocation_index) _pxgUniLinIn : u32" });
		edits.push_back({ entryFn->braceOpen + 1u, entryFn->braceOpen + 1u, "\n    _pxgUniLinTid = _pxgUniLinIn;\n" });
	}
	else
	{
		edits.push_back({ entryFn->braceOpen + 1u, entryFn->braceOpen + 1u, "\n    _pxgUniLinTid = " + linTidExpr + ";\n" });
	}

	std::sort(edits.begin(), edits.end(), [](const TextEdit& a, const TextEdit& b) {
		return a.start > b.start;
	});
	for(const auto& ed : edits)
		wgsl.replace(ed.start, ed.end - ed.start, ed.rep);

	static const char* const kUniHelper =
		"var<private> _pxgUniLinTid : u32;\n"
		"var<workgroup> _pxgUniFlag : u32;\n"
		"fn _pxgUniBool(c : bool) -> bool {\n"
		"    workgroupBarrier();\n"
		"    if (_pxgUniLinTid == u32(0)) { _pxgUniFlag = select(u32(0), u32(1), c); }\n"
		"    let _r : bool = workgroupUniformLoad(&_pxgUniFlag) != u32(0);\n"
		"    workgroupBarrier();\n"
		"    return _r;\n"
		"}\n";
	wgsl.insert(0u, kUniHelper);
}

// CUDA __syncthreads() synchronizes both shared (workgroup) and global (device)
// memory. D3D12/NVIDIA GroupMemoryBarrierWithGroupSync also makes UAV writes
// visible across warps, but Metal's threadgroup_barrier(mem_threadgroup) for
// bare WGSL workgroupBarrier() does NOT flush device memory (gPxgArena_0).
// On non-subgroup WebGPU devices (e.g. Apple Metal Safari), upgrade bare
// workgroupBarrier() outside pure-shared helpers to storageBarrier(); workgroupBarrier();
// whenever the shader writes to gPxgArena_0.
static void upgradeWorkgroupBarriersForDeviceCoherence(std::string& wgsl)
{
	if(wgsl.find("workgroupBarrier()") == std::string::npos)
		return;
	if(wgsl.find("atomicStore(&(gPxgArena_0") == std::string::npos &&
	   wgsl.find("atomicAdd(&(gPxgArena_0") == std::string::npos &&
	   wgsl.find("atomicOr(&(gPxgArena_0") == std::string::npos &&
	   wgsl.find("atomicExchange(&(gPxgArena_0") == std::string::npos &&
	   wgsl.find("atomicMax(&(gPxgArena_0") == std::string::npos &&
	   wgsl.find("atomicMin(&(gPxgArena_0") == std::string::npos &&
	   wgsl.find("atomicAnd(&(gPxgArena_0") == std::string::npos)
		return;

	struct Span { size_t start; size_t end; };
	std::vector<Span> skipSpans;
	const size_t N = wgsl.size();
	for(size_t i = 0; i < N; )
	{
		if(!isWgslTokenChar(wgsl[i])) { ++i; continue; }
		const size_t ts = i;
		while(i < N && isWgslTokenChar(wgsl[i])) ++i;
		if(i - ts == 2u && wgsl.compare(ts, 2u, "fn") == 0)
		{
			size_t p = i;
			while(p < N && std::isspace(static_cast<unsigned char>(wgsl[p]))) ++p;
			const size_t ns = p;
			while(p < N && isWgslTokenChar(wgsl[p])) ++p;
			const std::string fname = wgsl.substr(ns, p - ns);
			if(fname == "pxgShfl_0" || fname == "pxgShfl_1" ||
			   fname == "pxgBallot_0" || fname == "pxgBallot_1" ||
			   fname == "pxgWgUniform_0" || fname == "_pxgUniBool")
			{
				const size_t po = wgsl.find('(', p);
				if(po != std::string::npos)
				{
					const size_t pc = findMatchingDelim(wgsl, po, N, '(', ')');
					if(pc != std::string::npos)
					{
						const size_t bo = wgsl.find('{', pc + 1u);
						if(bo != std::string::npos)
						{
							const size_t bc = findMatchingDelim(wgsl, bo, N, '{', '}');
							if(bc != std::string::npos)
							{
								skipSpans.push_back({ bo, bc + 1u });
								i = bc + 1u;
								continue;
							}
						}
					}
				}
			}
		}
	}

	auto inSkip = [&](size_t pos) -> bool {
		for(const auto& sp : skipSpans)
			if(pos >= sp.start && pos < sp.end) return true;
		return false;
	};

	static const std::string kWb = "workgroupBarrier();";
	static const std::string kSbWb = "storageBarrier(); workgroupBarrier();";
	std::string out;
	out.reserve(wgsl.size() + 256u);
	size_t cur = 0;
	while(cur < N)
	{
		const size_t pos = wgsl.find(kWb, cur);
		if(pos == std::string::npos)
		{
			out.append(wgsl, cur, N - cur);
			break;
		}
		bool alreadyHasSb = false;
		if(pos > 0u)
		{
			size_t back = pos;
			while(back > 0u && std::isspace(static_cast<unsigned char>(wgsl[back - 1u])))
				--back;
			static const char kSb[] = "storageBarrier();";
			static constexpr size_t kSbLen = sizeof(kSb) - 1u;
			if(back >= kSbLen && wgsl.compare(back - kSbLen, kSbLen, kSb) == 0)
				alreadyHasSb = true;
		}
		out.append(wgsl, cur, pos - cur);
		if(!alreadyHasSb && !inSkip(pos))
			out.append(kSbWb);
		else
			out.append(kWb);
		cur = pos + kWb.size();
	}
	wgsl = std::move(out);
}

// Slang lowers WaveGetLaneIndex() to @builtin(subgroup_invocation_id), which
// Naga rejects even with the subgroup feature enabled. Every PhysX kernel's
// workgroup is a multiple of the wave width and x-major, so the lane index is
// the linearised local invocation id. Rewrite the builtin into that
// expression before the shader module is created.
static void stripSubgroupBuiltin(std::string& wgsl, const uint32_t wg[3])
{
	static const std::regex subgroupCommaRe(
		R"(,\s*@builtin\(subgroup_invocation_id\)\s*(\w+)\s*:\s*u32)");
	static const std::regex subgroupStandaloneRe(
		R"(@builtin\(subgroup_invocation_id\)\s*(\w+)\s*:\s*u32)");
	static const std::regex liidRe(
		R"(@builtin\(local_invocation_id\)\s*(\w+)\s*:\s*vec3<u32>)");
	// Naga rejects `enable subgroups;` even though it accepts the subgroup
	// intrinsics themselves, so drop the directive.
	wgsl = std::regex_replace(wgsl, std::regex(R"(enable\s+subgroups\s*;\s*)"), "");

	std::string expr;
	std::smatch m;
	bool hasCommaMatch = std::regex_search(wgsl, m, subgroupCommaRe);
	if(hasCommaMatch || std::regex_search(wgsl, m, subgroupStandaloneRe))
	{
		const std::string name = m[1].str();
		std::string liid;
		std::smatch lm;
		if(std::regex_search(wgsl, lm, liidRe))
		{
			liid = lm[1].str();
			wgsl = std::regex_replace(wgsl, hasCommaMatch ? subgroupCommaRe : subgroupStandaloneRe, "");
		}
		else
		{
			liid = "_pxg_liid";
			wgsl = std::regex_replace(wgsl, subgroupStandaloneRe,
				"@builtin(local_invocation_id) _pxg_liid : vec3<u32>");
		}

		// The runtime emulates warp communication through workgroup shared memory,
		// so it needs the *linearised* local invocation id, not the lane.
		if(wg[1] == 1u && wg[2] == 1u)
			expr = "(" + liid + ".x)";
		else
			expr = "(" + liid + ".x + " + liid + ".y * " + std::to_string(wg[0]) +
				"u + " + liid + ".z * " + std::to_string(wg[0] * wg[1]) + "u)";

		wgsl = std::regex_replace(wgsl, std::regex("\\b" + name + "\\b"), expr);
	}
	else
	{
		std::smatch lm;
		if(std::regex_search(wgsl, lm, liidRe))
		{
			const std::string liid = lm[1].str();
			if(wg[1] == 1u && wg[2] == 1u)
				expr = "(" + liid + ".x)";
			else
				expr = "(" + liid + ".x + " + liid + ".y * " + std::to_string(wg[0]) +
					"u + " + liid + ".z * " + std::to_string(wg[0] * wg[1]) + "u)";
		}
	}

	uniformizeNonSubgroupBarriers(wgsl, expr);
}

static void replaceWgslFnBody(std::string& src, const std::regex& sigRe,
	const std::function<std::string(const std::smatch&)>& bodyFn)
{
	std::smatch m;
	if(!std::regex_search(src, m, sigRe))
		return;
	const size_t brace = static_cast<size_t>(m.position() + m.length() - 1);
	if(brace >= src.size() || src[brace] != '{')
		return;
	int depth = 0;
	size_t end = std::string::npos;
	for(size_t i = brace; i < src.size(); ++i)
	{
		if(src[i] == '{') ++depth;
		else if(src[i] == '}')
		{
			if(--depth == 0) { end = i; break; }
		}
	}
	if(end == std::string::npos)
		return;
	src = src.substr(0, brace + 1) + "\n    " + bodyFn(m) + "\n" + src.substr(end);
}

static void upgradeWgslForSubgroups(std::string& wgsl)
{
	auto eraseAll = [&](const std::string& pat) {
		size_t pos = 0;
		while((pos = wgsl.find(pat, pos)) != std::string::npos)
			wgsl.erase(pos, pat.size());
	};
	eraseAll("enable subgroups;\r\n");
	eraseAll("enable subgroups;\n");
	wgsl = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" + wgsl;

	const std::string oldBuiltin = "@builtin(subgroup_invocation_id)";
	const std::string newBuiltin = "@builtin(local_invocation_index)";
	for(size_t pos = 0; (pos = wgsl.find(oldBuiltin, pos)) != std::string::npos; pos += newBuiltin.size())
		wgsl.replace(pos, oldBuiltin.size(), newBuiltin);

	static const std::regex shfl0SigRe(R"(fn pxgShfl_0\(\s*(\w+)\s*:\s*(?:u32|f32)\s*,\s*(\w+)\s*:\s*u32\s*\)\s*->\s*(?:u32|f32)\s*\{)");
	static const std::regex shfl1SigRe(R"(fn pxgShfl_1\(\s*(\w+)\s*:\s*(?:u32|f32)\s*,\s*(\w+)\s*:\s*u32\s*\)\s*->\s*(?:u32|f32)\s*\{)");
	static const std::regex ballotSigRe(R"(fn pxgBallot_0\(\s*(\w+)\s*:\s*bool\s*\)\s*->\s*u32\s*\{)");
	// Force warp-wide reconvergence before subgroupShuffle: on Dawn/D3D12
	// (DXC) targeting NVIDIA Independent Thread Scheduling GPUs, a bare
	// WaveReadLaneAt after a divergent lane-0 atomic branch can execute
	// before lane 0 rejoins (returning 0 to lanes 1..31). Checking
	// subgroupBallot(true).x != 0u prevents constant folding while staying
	// legal inside non-uniform control flow (unlike workgroupBarrier()).
	replaceWgslFnBody(wgsl, shfl0SigRe, [](const std::smatch& m) {
		return "let _sync = subgroupBallot(true).x;\n    return select(" + m[1].str() +
			", subgroupShuffle(" + m[1].str() + ", (" + m[2].str() + " & u32(31))), _sync != u32(0));";
	});
	replaceWgslFnBody(wgsl, shfl1SigRe, [](const std::smatch& m) {
		return "let _sync = subgroupBallot(true).x;\n    return select(" + m[1].str() +
			", subgroupShuffle(" + m[1].str() + ", (" + m[2].str() + " & u32(31))), _sync != u32(0));";
	});
	replaceWgslFnBody(wgsl, ballotSigRe, [](const std::smatch& m) {
		return "return subgroupBallot(" + m[1].str() + ").x;";
	});
}

// On WebGPU backends whose WGSL->MSL compiler fails on atomicCompareExchangeWeak
// (e.g. iOS Safari 27.2.1 WebKit instantiating __atomic_compare_exchange_result
// with `thread unsigned int`), lower the two Slang arena CAS helpers and the
// non-negative float atomicMax wrappers to lockstep-SIMT-safe atomicExchange /
// atomicMax so zero atomicCompareExchangeWeak calls remain in the shader.
static void lowerAtomicCasFallback(std::string& wgsl)
{
	if(wgsl.find("atomicCompareExchangeWeak") == std::string::npos)
		return;

	static const std::regex maxFloatSigRe(
		R"(fn\s+(?:pxgFcAtomicMaxFloatWgsl|pxgSbAtomicMaxFloatWgsl)_\d+\(\s*(\w+)\s*:\s*u32\s*,\s*(\w+)\s*:\s*f32\s*\)\s*\{)");
	replaceWgslFnBody(wgsl, maxFloatSigRe, [](const std::smatch& m) {
		const std::string a = m[1].str();
		const std::string v = m[2].str();
		return "if ((" + v + " > 0.0f)) {\n"
			"        var _pxgPrevMax : u32 = atomicMax(&(gPxgArena_0[(" + a + " >> u32(2))]), bitcast<u32>(" + v + "));\n"
			"    }\n"
			"    return;";
	});

	static const std::regex addFSigRe(
		R"(fn\s+pxgArenaAtomicAddF_\d+\(\s*(\w+)\s*:\s*u32\s*,\s*(\w+)\s*:\s*f32\s*\)\s*->\s*f32\s*\{)");
	replaceWgslFnBody(wgsl, addFSigRe, [](const std::smatch& m) {
		const std::string w = m[1].str();
		const std::string v = m[2].str();
		return "var _word : u32 = (" + w + " >> u32(2));\n"
			"    var _done : bool = false;\n"
			"    var _res : f32 = 0.0f;\n"
			"    loop {\n"
			"        if (!_done) {\n"
			"            var _old : u32 = atomicExchange(&(gPxgArena_0[_word]), u32(2143338223));\n"
			"            if (_old != u32(2143338223)) {\n"
			"                var _nf : f32 = bitcast<f32>(_old) + " + v + ";\n"
			"                var _nb : u32 = bitcast<u32>(_nf);\n"
			"                if (_nb == u32(2143338223)) { _nb = u32(2143289344); }\n"
			"                atomicStore(&(gPxgArena_0[_word]), _nb);\n"
			"                _res = _nf;\n"
			"                _done = true;\n"
			"            }\n"
			"        }\n"
			"        if (_done) { break; }\n"
			"    }\n"
			"    return _res;";
	});

	static const std::regex casUSigRe(
		R"(fn\s+pxgArenaAtomicCompareExchangeU_\d+\(\s*(\w+)\s*:\s*u32\s*,\s*(\w+)\s*:\s*u32\s*,\s*(\w+)\s*:\s*u32\s*\)\s*->\s*u32\s*\{)");
	replaceWgslFnBody(wgsl, casUSigRe, [](const std::smatch& m) {
		const std::string w = m[1].str();
		const std::string cmp = m[2].str();
		const std::string v = m[3].str();
		return "var _word : u32 = (" + w + " >> u32(2));\n"
			"    if (" + cmp + " == u32(0)) {\n"
			"        return atomicMax(&(gPxgArena_0[_word]), " + v + ");\n"
			"    }\n"
			"    var _done : bool = false;\n"
			"    var _prev : u32 = u32(0);\n"
			"    loop {\n"
			"        if (!_done) {\n"
			"            var _cur : u32 = atomicExchange(&(gPxgArena_0[_word]), u32(4294967295));\n"
			"            if (_cur != u32(4294967295)) {\n"
			"                var _next : u32 = select(_cur, " + v + ", _cur == " + cmp + ");\n"
			"                atomicStore(&(gPxgArena_0[_word]), _next);\n"
			"                _prev = _cur;\n"
			"                _done = true;\n"
			"            }\n"
			"        }\n"
			"        if (_done) { break; }\n"
			"    }\n"
			"    return _prev;";
	});
}

static bool isWgslIdentChar(char c)
{
	const unsigned char u = static_cast<unsigned char>(c);
	return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9') || c == '_';
}

static bool callTargetsNonArenaOnly(const std::string& fullWgsl, const std::string& scanStr, size_t fnEndPos)
{
	size_t p = fnEndPos;
	const size_t n = scanStr.size();
	while(p < n && (scanStr[p] == ' ' || scanStr[p] == '\t' || scanStr[p] == '\r' || scanStr[p] == '\n'))
		++p;
	if(p >= n || scanStr[p] != '(')
		return false;
	const size_t openPos = p;
	int depth = 0;
	while(p < n)
	{
		if(scanStr[p] == '(') ++depth;
		else if(scanStr[p] == ')')
		{
			if(--depth == 0) { ++p; break; }
		}
		++p;
	}
	if(depth != 0)
		return false;
	const std::string arg = scanStr.substr(openPos, p - openPos);
	if(arg.find("gPxgArena_0") != std::string::npos)
		return false;
	if(arg.find("gPxgArenaAtomic_0") != std::string::npos)
		return true;
	size_t ap = 0;
	while(ap < arg.size() && (arg[ap] == '(' || arg[ap] == '&' || arg[ap] == ' ' || arg[ap] == '\t' || arg[ap] == '\r' || arg[ap] == '\n'))
		++ap;
	size_t ae = ap;
	while(ae < arg.size() && isWgslIdentChar(arg[ae]))
		++ae;
	if(ae <= ap)
		return false;
	const std::string ident = arg.substr(ap, ae - ap);
	const std::string decl = "var<workgroup> " + ident + " :";
	const size_t dpos = fullWgsl.find(decl);
	if(dpos == std::string::npos)
		return false;
	const size_t semi = fullWgsl.find(';', dpos);
	const size_t apos = fullWgsl.find("atomic<", dpos);
	return semi != std::string::npos && apos != std::string::npos && apos < semi;
}

static bool hasWgslRmwAtomics(const std::string& s)
{
	static const char* const kRmwTokens[] = {
		"atomicAdd",
		"atomicSub",
		"atomicMax",
		"atomicMin",
		"atomicAnd",
		"atomicOr",
		"atomicXor",
		"atomicExchange",
		"atomicCompareExchangeWeak"
	};
	for(const char* tok : kRmwTokens)
	{
		const size_t tokLen = std::strlen(tok);
		size_t pos = 0;
		while((pos = s.find(tok, pos)) != std::string::npos)
		{
			const bool leftOk = (pos == 0u) || !isWgslIdentChar(s[pos - 1u]);
			const bool rightOk = (pos + tokLen >= s.size()) || !isWgslIdentChar(s[pos + tokLen]);
			if(leftOk && rightOk && !callTargetsNonArenaOnly(s, s, pos + tokLen))
				return true;
			pos += tokLen;
		}
	}
	return false;
}

static bool tryDemoteNonAtomicArena(std::string& wgsl)
{
	if(wgsl.find("ptr<storage") != std::string::npos)
		return false;
	static const std::string kAtomicDecl = "gPxgArena_0 : array<atomic<u32>>;";
	static const std::string kPlainDecl = "gPxgArena_0 : array<u32>;";
	const size_t declPos = wgsl.find(kAtomicDecl);
	if(declPos == std::string::npos)
		return false;

	std::string cand;
	cand.reserve(wgsl.size());
	cand.append(wgsl, 0u, declPos);
	cand.append(kPlainDecl);

	const std::string rest = wgsl.substr(declPos + kAtomicDecl.size());
	const size_t n = rest.size();
	size_t cur = 0;
	auto skipWs = [&](size_t& p) {
		while(p < n && (rest[p] == ' ' || rest[p] == '\t' || rest[p] == '\r' || rest[p] == '\n'))
			++p;
	};
	auto parseArenaPtrPrefix = [&](size_t callEnd, size_t& idxStart, size_t& idxEnd, size_t& afterPtr) -> bool {
		size_t p = callEnd;
		skipWs(p);
		if(p >= n || rest[p] != '(') return false;
		++p;
		skipWs(p);
		if(p >= n || rest[p] != '&') return false;
		++p;
		skipWs(p);
		bool hasWrap = false;
		if(p < n && rest[p] == '(')
		{
			hasWrap = true;
			++p;
			skipWs(p);
		}
		static const char kArenaIdx[] = "gPxgArena_0[";
		static constexpr size_t kArenaIdxLen = sizeof(kArenaIdx) - 1u;
		if(p + kArenaIdxLen > n || rest.compare(p, kArenaIdxLen, kArenaIdx) != 0)
			return false;
		p += kArenaIdxLen;
		idxStart = p;
		int bdepth = 1;
		while(p < n && bdepth > 0)
		{
			if(rest[p] == '[') ++bdepth;
			else if(rest[p] == ']')
			{
				if(--bdepth == 0) break;
			}
			++p;
		}
		if(bdepth != 0) return false;
		idxEnd = p;
		++p; // consume ']'
		skipWs(p);
		if(hasWrap)
		{
			if(p >= n || rest[p] != ')') return false;
			++p;
			skipWs(p);
		}
		afterPtr = p;
		return true;
	};

	while(cur < n)
	{
		const size_t pLoad = rest.find("atomicLoad", cur);
		const size_t pStore = rest.find("atomicStore", cur);
		const size_t nextPos = (pLoad < pStore) ? pLoad : pStore;
		if(nextPos == std::string::npos)
		{
			cand.append(rest, cur, n - cur);
			break;
		}
		const bool isLoad = (nextPos == pLoad);
		const size_t kwLen = isLoad ? 10u : 11u;
		const bool leftOk = (nextPos == 0u) || !isWgslIdentChar(rest[nextPos - 1u]);
		const bool rightOk = (nextPos + kwLen >= n) || !isWgslIdentChar(rest[nextPos + kwLen]);
		if(!leftOk || !rightOk)
		{
			cand.append(rest, cur, nextPos + kwLen - cur);
			cur = nextPos + kwLen;
			continue;
		}
		size_t idxStart = 0, idxEnd = 0, p = 0;
		if(!parseArenaPtrPrefix(nextPos + kwLen, idxStart, idxEnd, p))
		{
			if(callTargetsNonArenaOnly(wgsl, rest, nextPos + kwLen))
			{
				cand.append(rest, cur, nextPos + kwLen - cur);
				cur = nextPos + kwLen;
				continue;
			}
			return false;
		}
		if(isLoad)
		{
			if(p >= n || rest[p] != ')')
				return false;
			cand.append(rest, cur, nextPos - cur);
			cand.append("gPxgArena_0[");
			cand.append(rest, idxStart, idxEnd - idxStart);
			cand.push_back(']');
			cur = p + 1u;
		}
		else
		{
			if(p >= n || rest[p] != ',')
				return false;
			++p;
			skipWs(p);
			const size_t valStart = p;
			int pdepth = 1;
			while(p < n && pdepth > 0)
			{
				if(rest[p] == '(') ++pdepth;
				else if(rest[p] == ')')
				{
					if(--pdepth == 0) break;
				}
				++p;
			}
			if(pdepth != 0)
				return false;
			const size_t valEnd = p;
			cand.append(rest, cur, nextPos - cur);
			cand.append("gPxgArena_0[");
			cand.append(rest, idxStart, idxEnd - idxStart);
			cand.append("] = (");
			cand.append(rest, valStart, valEnd - valStart);
			cand.push_back(')');
			cur = p + 1u;
		}
	}

	if(cand.find("gPxgArena_0 : array<atomic<u32>>") != std::string::npos)
		return false;
	if(hasWgslRmwAtomics(cand))
		return false;
	for(const char* rwTok : { "atomicLoad", "atomicStore" })
	{
		const size_t tokLen = std::strlen(rwTok);
		size_t pos = declPos;
		while((pos = cand.find(rwTok, pos)) != std::string::npos)
		{
			const bool leftOk = (pos == 0u) || !isWgslIdentChar(cand[pos - 1u]);
			const bool rightOk = (pos + tokLen >= cand.size()) || !isWgslIdentChar(cand[pos + tokLen]);
			if(leftOk && rightOk && !callTargetsNonArenaOnly(cand, cand, pos + tokLen))
				return false;
			pos += tokLen;
		}
	}
	wgsl = std::move(cand);
	return true;
}

static size_t replaceWordCallInSlice(std::string& s, size_t begin, size_t end,
	const char* from, const char* to)
{
	const size_t fromLen = std::strlen(from);
	const size_t toLen = std::strlen(to);
	size_t count = 0;
	size_t pos = begin;
	while(pos < end)
	{
		pos = s.find(from, pos);
		if(pos == std::string::npos || pos >= end)
			break;
		const bool leftOk = (pos == 0u) || !isWgslIdentChar(s[pos - 1u]);
		if(leftOk)
		{
			s.replace(pos, fromLen, to);
			const ptrdiff_t diff = static_cast<ptrdiff_t>(toLen) - static_cast<ptrdiff_t>(fromLen);
			end = static_cast<size_t>(static_cast<ptrdiff_t>(end) + diff);
			pos += toLen;
			++count;
		}
		else
		{
			pos += fromLen;
		}
	}
	return count;
}

static void optimizeWgslArenaAccess(std::string& wgsl, bool supportsSubgroups)
{
	const char* noDemoteEnv = std::getenv("PXG_WEBGPU_NO_DEMOTE");
	const bool allowDemote = !(noDemoteEnv && noDemoteEnv[0] == '1');
	if(allowDemote && !hasWgslRmwAtomics(wgsl))
	{
		if(tryDemoteNonAtomicArena(wgsl))
			return;
	}
	if(!supportsSubgroups)
		return;

	static const std::regex descFnRe(
		R"(fn\s+pxg\w*Ld\w*(?:Desc|IterativeSolveData|IslandContext|ParticleSystem|DiffuseParticleParams|FEMCloth|SoftBody)\w*\s*\([^)]*\)\s*->\s*\w+\s*\{)");
	struct Range { size_t start; size_t end; };
	std::vector<Range> ranges;
	for(std::sregex_iterator it(wgsl.begin(), wgsl.end(), descFnRe), endIt; it != endIt; ++it)
	{
		const size_t brace = static_cast<size_t>(it->position() + it->length() - 1);
		if(brace >= wgsl.size() || wgsl[brace] != '{')
			continue;
		int depth = 0;
		size_t fnEnd = std::string::npos;
		for(size_t i = brace; i < wgsl.size(); ++i)
		{
			if(wgsl[i] == '{') ++depth;
			else if(wgsl[i] == '}')
			{
				if(--depth == 0) { fnEnd = i + 1u; break; }
			}
		}
		if(fnEnd != std::string::npos)
			ranges.push_back({brace + 1u, fnEnd});
	}
	if(ranges.empty())
		return;

	std::string cand = wgsl;
	size_t totalReplacements = 0;
	for(size_t ri = ranges.size(); ri > 0u; --ri)
	{
		const size_t b = ranges[ri - 1u].start;
		size_t e = ranges[ri - 1u].end;
		auto applyRepl = [&](const char* from, const char* to) {
			const size_t beforeLen = cand.size();
			totalReplacements += replaceWordCallInSlice(cand, b, e, from, to);
			const ptrdiff_t diff = static_cast<ptrdiff_t>(cand.size()) - static_cast<ptrdiff_t>(beforeLen);
			e = static_cast<size_t>(static_cast<ptrdiff_t>(e) + diff);
		};
		applyRepl("pxgArenaU_0(", "_pxgArenaUCoalesced(");
		applyRepl("pxgArenaI_0(", "_pxgArenaICoalesced(");
		applyRepl("pxgArenaF_0(", "_pxgArenaFCoalesced(");
		applyRepl("pxgArenaLdU8_0(", "_pxgArenaU8Coalesced(");
		applyRepl("pxgArenaLdU16_0(", "_pxgArenaU16Coalesced(");
	}
	if(totalReplacements == 0u)
		return;

	static const std::string kArenaDecl = "gPxgArena_0 : array<atomic<u32>>;";
	const size_t declPos = cand.find(kArenaDecl);
	if(declPos == std::string::npos)
		return;

	static const char* const kHelpers =
		"\n"
		"fn _pxgLoadWordCoalesced(wordIdx : u32) -> u32\n"
		"{\n"
		"    let firstIdx : u32 = subgroupBroadcastFirst(wordIdx);\n"
		"    if (subgroupAll(wordIdx == firstIdx))\n"
		"    {\n"
		"        var val : u32 = 0u;\n"
		"        if (subgroupElect())\n"
		"        {\n"
		"            val = atomicLoad(&(gPxgArena_0[firstIdx]));\n"
		"        }\n"
		"        return subgroupBroadcastFirst(val);\n"
		"    }\n"
		"    return atomicLoad(&(gPxgArena_0[wordIdx]));\n"
		"}\n"
		"fn _pxgArenaUCoalesced(w : u32) -> u32\n"
		"{\n"
		"    return _pxgLoadWordCoalesced(w >> u32(2));\n"
		"}\n"
		"fn _pxgArenaICoalesced(w : u32) -> i32\n"
		"{\n"
		"    return bitcast<i32>(_pxgLoadWordCoalesced(w >> u32(2)));\n"
		"}\n"
		"fn _pxgArenaFCoalesced(w : u32) -> f32\n"
		"{\n"
		"    return bitcast<f32>(_pxgLoadWordCoalesced(w >> u32(2)));\n"
		"}\n"
		"fn _pxgArenaU8Coalesced(byteAddr : u32) -> u32\n"
		"{\n"
		"    let word : u32 = _pxgLoadWordCoalesced(byteAddr >> u32(2));\n"
		"    return (word >> ((byteAddr & u32(3)) * u32(8))) & u32(255);\n"
		"}\n"
		"fn _pxgArenaU16Coalesced(byteAddr : u32) -> u32\n"
		"{\n"
		"    let word : u32 = _pxgLoadWordCoalesced(byteAddr >> u32(2));\n"
		"    return (word >> ((byteAddr & u32(2)) * u32(8))) & u32(65535);\n"
		"}\n";
	cand.insert(declPos + kArenaDecl.size(), kHelpers);

	auto eraseAll = [&](const std::string& pat) {
		size_t pos = 0;
		while((pos = cand.find(pat, pos)) != std::string::npos)
			cand.erase(pos, pat.size());
	};
	eraseAll("enable subgroups;\r\n");
	eraseAll("enable subgroups;\n");
	eraseAll("diagnostic(off, subgroup_uniformity);\r\n");
	eraseAll("diagnostic(off, subgroup_uniformity);\n");
	wgsl = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" + cand;
}

static uint32_t wgslTypeSize(const std::string& ftype, const std::unordered_map<std::string, uint32_t>& structSizes)
{
	auto it = structSizes.find(ftype);
	if(it != structSizes.end())
		return it->second;
	if(ftype.rfind("vec2", 0) == 0)
		return 8u;
	if(ftype.rfind("vec3", 0) == 0)
		return 12u;
	if(ftype.rfind("vec4", 0) == 0)
		return 16u;
	return 4u;
}

static WebGpuParamKind classifyParamName(const std::string& rawName, const std::string& ftype)
{
	if(rawName == "blockDimX") return WebGpuParamKind::eBlockDimX;
	if(rawName == "blockDimY") return WebGpuParamKind::eBlockDimY;
	if(rawName == "gridDimX" || rawName == "gridBlocks") return WebGpuParamKind::eGridDimX;
	if(rawName == "groupDim" && ftype.rfind("vec3", 0) == 0) return WebGpuParamKind::eGroupDim3;
	return WebGpuParamKind::eUser;
}

static bool parseWgslLayout(const std::string& wgsl, WebGpuKernelEntry& e)
{
	static const std::regex bindingRe(
		R"(@binding\((\d+)\)\s*@group\(0\)\s*var<(?:storage,\s*(\w+)|(uniform))>\s*(\w+)\s*:)");
	static const std::regex allStructRe(R"(struct\s+(\w+)\s*\{([^}]*)\};)");
	static const std::regex uniformStructRe(
		R"(struct\s+EntryPointParams_std140_0\s*\{([^}]*)\};)");
	static const std::regex fieldRe(R"(@align\((\d+)\)\s*(\w+)\s*:\s*([\w<>]+))");
	static const std::regex workgroupRe(R"(@workgroup_size\(([^)]*)\))");

	e.slotCount = 0;
	e.storageSlotCount = 0;
	e.arenaBinding = -1;
	e.atomicBinding = -1;
	e.uniformBinding = -1;
	e.globalBinding = -1;
	e.arenaSlot = -1;
	e.atomicSlot = -1;
	e.params.clear();
	e.uniformSize = 0;

	for(std::sregex_iterator it(wgsl.begin(), wgsl.end(), bindingRe), end; it != end; ++it)
	{
		const int idx = std::stoi((*it)[1].str());
		const bool isUniform = (*it)[3].matched;
		const std::string var = (*it)[4].str();
		if(e.slotCount >= 4u)
			return false;
		auto& s = e.slots[e.slotCount];
		s.group = 0;
		s.binding = static_cast<uint32_t>(idx);
		s.isUniform = isUniform;
		s.uniformSlot = 0;
		if(isUniform)
		{
			s.slot = 0u;
			// Slang emits a second uniform block for pxgGridDimX()/pxgBlockDimX().
			if(var == "globalParams_0")
			{
				s.uniformSlot = 1u;
				e.globalBinding = idx;
			}
			else
			{
				e.uniformBinding = idx;
			}
		}
		else
		{
			s.slot = e.storageSlotCount;
			if(var == "gPxgArena_0")
			{
				e.arenaBinding = idx;
				e.arenaSlot = static_cast<int32_t>(e.storageSlotCount);
			}
			else if(var == "gPxgArenaAtomic_0")
			{
				e.atomicBinding = idx;
				e.atomicSlot = static_cast<int32_t>(e.storageSlotCount);
			}
			e.storageSlotCount++;
		}
		e.slotCount++;
	}

	std::unordered_map<std::string, uint32_t> structSizes;
	std::unordered_map<std::string, uint32_t> rawStructSizes;
	for(std::sregex_iterator it(wgsl.begin(), wgsl.end(), allStructRe), end; it != end; ++it)
	{
		const std::string sname = (*it)[1].str();
		if(sname == "EntryPointParams_std140_0")
			continue;
		const std::string sbody = (*it)[2].str();
		uint32_t off = 0u;
		uint32_t maxAlign = 4u;
		for(std::sregex_iterator fit(sbody.begin(), sbody.end(), fieldRe), fend; fit != fend; ++fit)
		{
			const uint32_t align = static_cast<uint32_t>(std::stoul((*fit)[1].str()));
			const std::string ftype = (*fit)[3].str();
			maxAlign = std::max(maxAlign, align);
			off = (off + align - 1u) / align * align + wgslTypeSize(ftype, structSizes);
		}
		rawStructSizes[sname] = off;
		if(sname.size() >= 9u && sname.compare(sname.size() - 9u, 9u, "_std140_0") == 0)
			maxAlign = std::max(maxAlign, 16u);
		structSizes[sname] = (off + maxAlign - 1u) / maxAlign * maxAlign;
	}

	std::smatch m;
	if(std::regex_search(wgsl, m, uniformStructRe))
	{
		const std::string body = m[1].str();
		uint32_t offset = 0u;
		uint32_t userIdx = 0u;
		for(std::sregex_iterator it(body.begin(), body.end(), fieldRe), end; it != end; ++it)
		{
			const uint32_t align = static_cast<uint32_t>(std::stoul((*it)[1].str()));
			const std::string fname = (*it)[2].str();
			const std::string ftype = (*it)[3].str();
			offset = (offset + align - 1u) / align * align;
			const size_t us = fname.rfind('_');
			const std::string rawName = (us != std::string::npos) ? fname.substr(0, us) : fname;
			WebGpuParamDesc pd;
			pd.offset = offset;
			pd.size = wgslTypeSize(ftype, rawStructSizes);
			const uint32_t slotAdvance = wgslTypeSize(ftype, structSizes);
			pd.kind = classifyParamName(rawName, ftype);
			pd.isBool = false;
			if(pd.kind == WebGpuParamKind::eUser)
				pd.userIndex = userIdx++;
			e.params.push_back(pd);
			offset += slotAdvance;
		}
		e.uniformSize = offset ? ((offset + 15u) & ~15u) : 0u;
	}

	if(std::regex_search(wgsl, m, workgroupRe))
	{
		std::stringstream ss(m[1].str());
		std::string tok;
		int i = 0;
		while(std::getline(ss, tok, ',') && i < 3)
			e.workgroup[i++] = static_cast<uint32_t>(std::stoul(tok));
	}
	return true;
}

// Minimal recursive-descent JSON reader used once during moduleLoadDataEx for manifest.json.
namespace
{
struct JsonCursor
{
	const char* p;
	const char* end;

	void skipWs()
	{
		while(p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'))
			++p;
	}
	bool consume(char c)
	{
		skipWs();
		if(p < end && *p == c) { ++p; return true; }
		return false;
	}
	bool peek(char c)
	{
		skipWs();
		return p < end && *p == c;
	}
	bool parseString(std::string& out)
	{
		skipWs();
		if(p >= end || *p != '"') return false;
		++p;
		out.clear();
		while(p < end)
		{
			char ch = *p++;
			if(ch == '"') return true;
			if(ch == '\\' && p < end)
			{
				char esc = *p++;
				if(esc == '"' || esc == '\\' || esc == '/') out.push_back(esc);
				else if(esc == 'n') out.push_back('\n');
				else if(esc == 'r') out.push_back('\r');
				else if(esc == 't') out.push_back('\t');
				else out.push_back(esc);
			}
			else
			{
				out.push_back(ch);
			}
		}
		return false;
	}
	bool parseInt64(int64_t& out)
	{
		skipWs();
		if(p >= end) return false;
		char* nextP = nullptr;
		out = std::strtoll(p, &nextP, 10);
		if(nextP == p) return false;
		p = nextP;
		return true;
	}
	bool parseBool(bool& out)
	{
		skipWs();
		if(p + 4 <= end && std::memcmp(p, "true", 4) == 0) { p += 4; out = true; return true; }
		if(p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; out = false; return true; }
		return false;
	}
	bool skipValue()
	{
		skipWs();
		if(p >= end) return false;
		if(*p == '"') { std::string dummy; return parseString(dummy); }
		if(*p == '{')
		{
			++p;
			if(consume('}')) return true;
			while(true)
			{
				std::string k;
				if(!parseString(k) || !consume(':') || !skipValue()) return false;
				if(consume('}')) return true;
				if(!consume(',')) return false;
			}
		}
		if(*p == '[')
		{
			++p;
			if(consume(']')) return true;
			while(true)
			{
				if(!skipValue()) return false;
				if(consume(']')) return true;
				if(!consume(',')) return false;
			}
		}
		if(*p == 't' || *p == 'f') { bool b = false; return parseBool(b); }
		if(p + 4 <= end && std::memcmp(p, "null", 4) == 0) { p += 4; return true; }
		char* nextP = nullptr;
		std::strtod(p, &nextP);
		if(nextP == p) return false;
		p = nextP;
		return true;
	}
};

static bool parseManifestBindings(JsonCursor& cur, WebGpuManifestEntry& me)
{
	if(!cur.consume('{')) return false;
	if(cur.consume('}')) return true;
	while(true)
	{
		std::string var;
		if(!cur.parseString(var) || !cur.consume(':') || !cur.consume('{')) return false;
		int bindingIdx = -1;
		bool isUniform = false;
		if(!cur.consume('}'))
		{
			while(true)
			{
				std::string fk;
				if(!cur.parseString(fk) || !cur.consume(':')) return false;
				if(fk == "binding") { int64_t v = 0; if(!cur.parseInt64(v)) return false; bindingIdx = int(v); }
				else if(fk == "kind") { std::string kv; if(!cur.parseString(kv)) return false; isUniform = (kv == "uniform"); }
				else { if(!cur.skipValue()) return false; }
				if(cur.consume('}')) break;
				if(!cur.consume(',')) return false;
			}
		}
		if(bindingIdx >= 0 && me.slotCount < 4u)
		{
			auto& s = me.slots[me.slotCount++];
			s.group = 0;
			s.binding = static_cast<uint32_t>(bindingIdx);
			s.isUniform = isUniform;
			s.uniformSlot = (var == "globalParams_0") ? 1u : 0u;
			if(isUniform)
			{
				s.slot = 0u;
				if(var == "globalParams_0") me.globalBinding = bindingIdx;
				else me.uniformBinding = bindingIdx;
			}
			else
			{
				s.slot = me.storageSlotCount;
				if(var == "gPxgArena_0")
				{
					me.arenaBinding = bindingIdx;
					me.arenaSlot = static_cast<int32_t>(me.storageSlotCount);
				}
				else if(var == "gPxgArenaAtomic_0")
				{
					me.atomicBinding = bindingIdx;
					me.atomicSlot = static_cast<int32_t>(me.storageSlotCount);
				}
				me.storageSlotCount++;
			}
		}
		if(cur.consume('}')) break;
		if(!cur.consume(',')) return false;
	}
	return true;
}

static bool parseManifestFields(JsonCursor& cur, std::vector<WebGpuParamDesc>& outParams)
{
	if(!cur.consume('[')) return false;
	if(cur.consume(']')) return true;
	uint32_t userIdx = 0u;
	while(true)
	{
		if(!cur.consume('{')) return false;
		std::string fname, ftype, kindStr = "user";
		uint32_t offset = 0u, size = 4u;
		bool isBool = false;
		bool hasKind = false;
		if(!cur.consume('}'))
		{
			while(true)
			{
				std::string k;
				if(!cur.parseString(k) || !cur.consume(':')) return false;
				if(k == "name") { if(!cur.parseString(fname)) return false; }
				else if(k == "type") { if(!cur.parseString(ftype)) return false; }
				else if(k == "kind") { if(!cur.parseString(kindStr)) return false; hasKind = true; }
				else if(k == "offset") { int64_t v = 0; if(!cur.parseInt64(v)) return false; offset = uint32_t(v); }
				else if(k == "size") { int64_t v = 0; if(!cur.parseInt64(v)) return false; size = uint32_t(v); }
				else if(k == "isBool") { if(!cur.parseBool(isBool)) return false; }
				else { if(!cur.skipValue()) return false; }
				if(cur.consume('}')) break;
				if(!cur.consume(',')) return false;
			}
		}
		WebGpuParamDesc pd;
		pd.offset = offset;
		pd.size = size;
		pd.isBool = isBool;
		if(hasKind)
		{
			if(kindStr == "blockDimX") pd.kind = WebGpuParamKind::eBlockDimX;
			else if(kindStr == "blockDimY") pd.kind = WebGpuParamKind::eBlockDimY;
			else if(kindStr == "gridDimX") pd.kind = WebGpuParamKind::eGridDimX;
			else if(kindStr == "groupDim") pd.kind = WebGpuParamKind::eGroupDim3;
			else pd.kind = WebGpuParamKind::eUser;
		}
		else
		{
			const size_t us = fname.rfind('_');
			const std::string rawName = (us != std::string::npos) ? fname.substr(0, us) : fname;
			pd.kind = classifyParamName(rawName, ftype);
		}
		if(pd.kind == WebGpuParamKind::eUser)
			pd.userIndex = userIdx++;
		outParams.push_back(pd);
		if(cur.consume(']')) break;
		if(!cur.consume(',')) return false;
	}
	return true;
}

static bool loadManifestJson(const std::string& jsonText,
	std::unordered_map<std::string, WebGpuManifestEntry>& outMap)
{
	JsonCursor cur{jsonText.data(), jsonText.data() + jsonText.size()};
	if(!cur.consume('{')) return false;
	if(cur.consume('}')) return true;
	while(true)
	{
		std::string key;
		if(!cur.parseString(key) || !cur.consume(':')) return false;
		if(key == "entries")
		{
			if(!cur.consume('[')) return false;
			if(!cur.consume(']'))
			{
				while(true)
				{
					if(!cur.consume('{')) return false;
					WebGpuManifestEntry me;
					std::string entryName;
					if(!cur.consume('}'))
					{
						while(true)
						{
							std::string ek;
							if(!cur.parseString(ek) || !cur.consume(':')) return false;
							if(ek == "entry") { if(!cur.parseString(entryName)) return false; }
							else if(ek == "wgsl") { if(!cur.parseString(me.wgslFile)) return false; }
							else if(ek == "uniformSize") { int64_t v = 0; if(!cur.parseInt64(v)) return false; me.uniformSize = uint32_t(v); }
							else if(ek == "workgroup")
							{
								if(!cur.consume('[')) return false;
								int wi = 0;
								if(!cur.consume(']'))
								{
									while(true)
									{
										int64_t v = 1;
										if(!cur.parseInt64(v)) return false;
										if(wi < 3) me.workgroup[wi++] = uint32_t(v);
										if(cur.consume(']')) break;
										if(!cur.consume(',')) return false;
									}
								}
							}
							else if(ek == "bindings") { if(!parseManifestBindings(cur, me)) return false; }
							else if(ek == "fields") { if(!parseManifestFields(cur, me.params)) return false; }
							else { if(!cur.skipValue()) return false; }
							if(cur.consume('}')) break;
							if(!cur.consume(',')) return false;
						}
					}
					if(!entryName.empty())
						outMap[entryName] = std::move(me);
					if(cur.consume(']')) break;
					if(!cur.consume(',')) return false;
				}
			}
		}
		else
		{
			if(!cur.skipValue()) return false;
		}
		if(cur.consume('}')) break;
		if(!cur.consume(',')) return false;
	}
	return true;
}
} // namespace

struct PinnedRegion
{
	uint8_t* hostPtr = nullptr;
	uint8_t* shadowPtr = nullptr;
	size_t arenaOff = 0;
	size_t shadowOff = 0;
	size_t bytes = 0;
	size_t alignedBytes = 0;
	size_t pageAlignedBytes = 0;
	size_t activeBytes = 0;
	bool useWriteWatch = false;
	bool deviceMapped = false;
	bool hasActiveHint = false;
	bool gpuToCpuOnly = false;
	bool cpuToGpuOnly = false;
	bool hostDirty = true;
};

struct PendingDtoHCopy
{
	size_t srcOff = 0;
	uint8_t* dstHostPtr = nullptr;
	PinnedRegion* region = nullptr;
	size_t delta = 0;
	size_t bytes = 0;
	size_t headPad = 0;
};

struct PinnedRegionMetaGpu
{
	uint32_t prefixStart = 0;
	uint32_t wordCount = 0;
	uint32_t arenaWordOff = 0;
	uint32_t shadowWordOff = 0;
};

struct PinnedDiffParamsGpu
{
	uint32_t totalWords = 0;
	uint32_t regionCount = 0;
	uint32_t maxRecords = 0;
	uint32_t gridX = 1;
};

class WebGpuCudaCtx : public PxCudaContext, public PxUserAllocated
{
public:
	gpudevice::WebGpuComputeDevice device;
	gpudevice::WebGpuBuffer arena;
	gpudevice::WebGpuBuffer atomicScratch;
	gpudevice::WebGpuBuffer indirectStageBuf;
	gpudevice::WebGpuBuffer staging;
	gpudevice::WebGpuBuffer pipeStaging[2];
	gpudevice::WebGpuBuffer pinnedShadowBuf;
	gpudevice::WebGpuBuffer pinnedMetaBuf;
	gpudevice::WebGpuBuffer pinnedDiffBuf[2];
	gpudevice::WebGpuBuffer diffUniformBuf;
	gpudevice::WebGpuBuffer copyScratchBuf;
	gpudevice::WebGpuBuffer uploadRingBuf;
	gpudevice::WebGpuBuffer pendingDtoHBuf;
	size_t arenaBytes = 0;
	size_t stagingBytes = 0;
	size_t pipeStagingBytes[2] = {0, 0};
	size_t shadowBufBytes = 0;
	size_t pinnedMetaBufBytes = 0;
	size_t copyScratchBytes = 0;
	size_t uploadRingCursor = 0;
	size_t pendingDtoHCursor = 0;
	size_t pendingDtoHBufBytes = 0;
	size_t bump = 0;
	size_t shadowBump = 0;
	size_t allocatedBytes = 0;
	std::map<size_t, size_t> live; // offset -> size
	std::map<size_t, size_t> freeBlocks; // offset -> size
	std::map<size_t, size_t> shadowLive; // shadow offset -> size
	std::map<size_t, size_t> shadowFreeBlocks; // shadow offset -> size
	std::map<uintptr_t, PinnedRegion> pinnedByHost; // uintptr(hostPtr) -> region
	std::vector<PinnedRegionMetaGpu> metaRegions;
	std::vector<PinnedRegion*> metaRegionPtrs;
	std::vector<PendingDtoHCopy> pendingDtoHList;
	uint32_t totalPinnedWords = 0;
	bool pinnedMetaDirty = false;
	bool diffBindDirty = true;
	bool diffPipeAttempted = false;
	bool diffPipeReady = false;
	gpudevice::WebGpuPipelineSet diffPipes[2];
	bool rmwPipeAttempted = false;
	bool rmwPipeReady = false;
	gpudevice::WebGpuPipelineSet rmwPipes;
	bool fillPipeAttempted = false;
	bool fillPipeReady = false;
	gpudevice::WebGpuPipelineSet fillPipes;
	size_t winPageSize = 4096u;
	std::vector<void*> watchAddrs;
	std::vector<uint8_t> syncReadScratch;
	std::vector<uint8_t> diffReadScratch;
	size_t diffReadPrefixBytes = 256u * 1024u;
	struct PipelinedReadbackSlot
	{
		bool inFlight = false;
		uint32_t readHandle = 0;
		uint64_t syncTarget = 0;
		size_t pendingReadBytes = 0;
		size_t initialDiffBytes = 0;
		size_t totalStageRead = 0;
		size_t maxRecords = 0;
		bool hasDiff = false;
		std::vector<PendingDtoHCopy> pendingDtoHList;
		std::vector<PinnedRegionMetaGpu> metaRegions;
		std::vector<PinnedRegion*> metaRegionPtrs;
	};
	PipelinedReadbackSlot pipeSlots[2];
	uint32_t pipeCurSlot = 0;
	uint32_t solverSyncCount = 0;
	uint64_t completedReadbackGen = 1;
	bool pipelinedReadback = false;
	struct CpuWrittenWordKey
	{
		PinnedRegion* reg = nullptr;
		uint32_t wordIdx = 0;
	};
	std::vector<CpuWrittenWordKey> cpuWrittenWhilePipelined;
	std::vector<uint8_t> fillScratch;
	std::vector<uint8_t> uniformHostStaging;
	std::vector<uint8_t> globalDimsHostStaging;
	std::vector<uint8_t> uploadRingHostStaging;
	bool gpuWroteSinceSync = false;
	bool batchRecording = false;
	bool hostPinnedMayBeDirty = true;
	uint32_t contextAcquireDepth = 0;
	uint32_t batchSlot = 0;
	uint32_t globalBatchSlot = 0;
	uint32_t currentGlobalDynOff = 0;
	uint32_t cachedGlobalDims[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
	uint64_t nextSeq = 1;
	uint64_t completedSeq = 0;
	uint64_t lastDefaultStreamSeq = 0;
	std::unordered_map<uintptr_t, uint64_t> streamLastSeq;
	std::unordered_map<uintptr_t, uint64_t> eventSeq;
	static constexpr uint32_t kUniformSlotStride = 512u;
	static constexpr uint32_t kUniformRingSlots = 8192u;
	static constexpr uint32_t kMaxDispatchesPerBatch = 2048u;
	static constexpr uint32_t kGlobalSlotStride = 256u;
	static constexpr size_t kActiveGranularity = 16384u;
#if PX_EMSCRIPTEN
	static constexpr size_t kUploadRingBytes = 4ull * 1024ull * 1024ull;
#else
	static constexpr size_t kUploadRingBytes = 8ull * 1024ull * 1024ull;
#endif
	static constexpr size_t kAtomicScratchBytes = 16ull * 1024ull * 1024ull;
	static constexpr size_t kIndirectStageBytes = 64ull * 1024ull;
	size_t indirectStageCursor = 0;
	size_t stagedIndirectArenaOff = 0;
	size_t stagedIndirectBytes = 0;
	size_t stagedIndirectDstOff = 0;
	static constexpr size_t kPendingDtoHBufBytes = 2ull * 1024ull * 1024ull;
	static constexpr size_t kMaxPendingDtoHBufBytes = 64ull * 1024ull * 1024ull;
	static constexpr uint32_t kMaxDiffRecords = 524287u;
	static constexpr size_t kDiffBufBytes = 4194560u; // alignUp((1 + 524287 * 2) * 4, 256)
	static constexpr size_t kInitialStagingBytes = 4ull * 1024ull * 1024ull + kDiffBufBytes;
#if PX_EMSCRIPTEN
	static constexpr size_t kInitialShadowBytes = 8ull * 1024ull * 1024ull;
#else
	static constexpr size_t kInitialShadowBytes = 16ull * 1024ull * 1024ull;
#endif
	std::string wgslDir;
	bool lazyPipelines = false;
	std::unordered_map<std::string, WebGpuManifestEntry> manifestMap;
	std::map<std::string, WebGpuKernelEntry*> kernels;
	gpudevice::WebGpuBuffer uniformBuf;
	gpudevice::WebGpuBuffer globalDimsBuf;
	std::recursive_mutex mutex;
	PxCUresult last = CUDA_SUCCESS;
	bool launchSync = false;
	bool deferMidFrameSync = false;
	bool abortMode = false;
	bool valid = false;
	uint32_t nextStream = 1;
	uint32_t nextEvent = 1;

	WebGpuCudaCtx(PxDeviceAllocatorCallback* deviceCb, PxPinnedHostAllocatorCallback* hostCb, bool launchSynchronous)
		: launchSync(launchSynchronous)
	{
		mDeviceAllocatorCallback = deviceCb;
		mPinnedHostAllocatorCallback = hostCb;
	}

	static void freePinnedHostPtr(const PinnedRegion& r)
	{
#if PX_WINDOWS_FAMILY
		if(r.useWriteWatch && r.hostPtr)
		{
			VirtualFree(r.hostPtr, 0, MEM_RELEASE);
			return;
		}
#endif
		std::free(r.hostPtr);
	}

	~WebGpuCudaCtx()
	{
		drainPipelinedReadback(false);
		flushBatchAsync();
		device.waitIdle();
		for(auto& kv : kernels)
		{
			if(kv.second->pipelineReady)
				device.destroyPipelineSet(kv.second->pipes);
			delete kv.second;
		}
		if(diffPipeReady)
		{
			device.destroyPipelineSet(diffPipes[0]);
			device.destroyPipelineSet(diffPipes[1]);
		}
		if(rmwPipeReady)
			device.destroyPipelineSet(rmwPipes);
		if(fillPipeReady)
			device.destroyPipelineSet(fillPipes);
		if(uniformBuf.handle)
			device.destroyBuffer(uniformBuf);
		if(globalDimsBuf.handle)
			device.destroyBuffer(globalDimsBuf);
		if(diffUniformBuf.handle)
			device.destroyBuffer(diffUniformBuf);
		if(pinnedMetaBuf.handle)
			device.destroyBuffer(pinnedMetaBuf);
		for(uint32_t i = 0; i < 2u; ++i)
		{
			if(pinnedDiffBuf[i].handle)
				device.destroyBuffer(pinnedDiffBuf[i]);
		}
		if(pinnedShadowBuf.handle)
			device.destroyBuffer(pinnedShadowBuf);
		if(copyScratchBuf.handle)
			device.destroyBuffer(copyScratchBuf);
		if(uploadRingBuf.handle)
			device.destroyBuffer(uploadRingBuf);
		if(pendingDtoHBuf.handle)
			device.destroyBuffer(pendingDtoHBuf);
		if(arena.handle)
			device.destroyBuffer(arena);
		if(atomicScratch.handle)
			device.destroyBuffer(atomicScratch);
		if(indirectStageBuf.handle)
			device.destroyBuffer(indirectStageBuf);
		if(staging.handle)
			device.destroyBuffer(staging);
		for(int s = 0; s < 2; ++s)
		{
			if(pipeStaging[s].handle)
				device.destroyBuffer(pipeStaging[s]);
		}
		device.release();
		for(auto& kv : pinnedByHost)
		{
			freePinnedHostPtr(kv.second);
			std::free(kv.second.shadowPtr);
		}
		pinnedByHost.clear();
	}

	bool initialize(int ordinal, PxErrorCallback& errorCallback)
	{
		if(ordinal > 0 && !std::getenv("PXG_WEBGPU_DEVICE") && !std::getenv("PHYSX_GPU_DEVICE") &&
			!std::getenv("PHYSX_AVBD_GPU_ADAPTER"))
		{
			char idx[16];
			std::snprintf(idx, sizeof(idx), "%d", ordinal);
#if PX_WINDOWS_FAMILY
			_putenv_s("PXG_WEBGPU_DEVICE", idx);
#else
			setenv("PXG_WEBGPU_DEVICE", idx, 1);
#endif
		}
		if(!device.initialize())
		{
			errorCallback.reportError(PxErrorCode::eDEBUG_WARNING,
				"WebGpuCudaContext: failed to initialize wgpu-native", PX_FL);
			return false;
		}
		if(device.maxStorageBuffersPerShaderStage() == 0)
			return false;

		size_t maxBind = alignDown(device.maxStorageBufferBindingSize(), kArenaAlign);
		if(maxBind < 128u * 1024u * 1024u)
			maxBind = device.maxStorageBufferBindingSize() > 0u
				? alignDown(device.maxStorageBufferBindingSize(), kArenaAlign)
				: (128u * 1024u * 1024u);
		size_t targetArena = PxMin<size_t>(kDefaultArenaBytes, maxBind);
		if(const char* envMb = std::getenv("PXG_WEBGPU_ARENA_MB"))
		{
			const size_t mb = static_cast<size_t>(std::strtoull(envMb, nullptr, 10));
			if(mb >= 64u)
				targetArena = PxMin<size_t>(mb * 1024ull * 1024ull, maxBind);
		}
		const uint32_t usage = gpudevice::WebGpuComputeDevice::eStorage
			| gpudevice::WebGpuComputeDevice::eCopySrc
			| gpudevice::WebGpuComputeDevice::eCopyDst;
		const size_t candidates[8] = {
			alignDown(targetArena, kArenaAlign),
			alignDown(PxMin<size_t>(targetArena, 1536ull * 1024ull * 1024ull), kArenaAlign),
			alignDown(PxMin<size_t>(targetArena, 1024ull * 1024ull * 1024ull), kArenaAlign),
			alignDown(PxMin<size_t>(targetArena, 768ull * 1024ull * 1024ull), kArenaAlign),
			alignDown(PxMin<size_t>(targetArena, 512ull * 1024ull * 1024ull), kArenaAlign),
			alignDown(PxMin<size_t>(targetArena, 384ull * 1024ull * 1024ull), kArenaAlign),
			alignDown(PxMin<size_t>(targetArena, 256ull * 1024ull * 1024ull), kArenaAlign),
			alignDown(PxMin<size_t>(maxBind, 128ull * 1024ull * 1024ull), kArenaAlign)
		};
		bool createdArena = false;
		size_t prevCand = 0u;
		for(size_t cand : candidates)
		{
			if(cand < kArenaAlign || cand == prevCand)
				continue;
			prevCand = cand;
			if(device.createBuffer(arena, cand, usage))
			{
				arenaBytes = arena.size;
				device.exportArenaBuffer(arena);
				createdArena = true;
				break;
			}
		}
		if(!createdArena)
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: mega-arena allocation failed", PX_FL);
			return false;
		}
		// atomicScratch, copyScratchBuf, and pendingDtoHBuf are allocated lazily on first demand.
		const uint32_t indirectUsage = gpudevice::WebGpuComputeDevice::eCopyDst
			| gpudevice::WebGpuComputeDevice::eIndirect;
		if(!device.createBuffer(indirectStageBuf, kIndirectStageBytes, indirectUsage))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: indirect stage buffer allocation failed", PX_FL);
			return false;
		}
		const uint32_t stageUsage = gpudevice::WebGpuComputeDevice::eCopyDst
			| gpudevice::WebGpuComputeDevice::eMapRead;
		stagingBytes = kInitialStagingBytes;
		if(!device.createBuffer(staging, stagingBytes, stageUsage))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: staging buffer allocation failed", PX_FL);
			return false;
		}
		const uint32_t uniformUsage = gpudevice::WebGpuComputeDevice::eUniform
			| gpudevice::WebGpuComputeDevice::eCopyDst;
		if(!device.createBuffer(uniformBuf, kUniformSlotStride * kUniformRingSlots, uniformUsage))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: uniform block allocation failed", PX_FL);
			return false;
		}
		uniformHostStaging.assign(size_t(kUniformSlotStride) * kUniformRingSlots, 0u);
		if(!device.createBuffer(globalDimsBuf, kGlobalSlotStride * kUniformRingSlots, uniformUsage))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: grid-dimension block allocation failed", PX_FL);
			return false;
		}
		globalDimsHostStaging.assign(size_t(kGlobalSlotStride) * kUniformRingSlots, 0u);
		const uint32_t xferUsage = gpudevice::WebGpuComputeDevice::eCopySrc
			| gpudevice::WebGpuComputeDevice::eCopyDst;
		if(!device.createBuffer(uploadRingBuf, kUploadRingBytes, xferUsage))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: upload ring buffer allocation failed", PX_FL);
			return false;
		}
		copyScratchBytes = 0;
		pendingDtoHBufBytes = 0;
		shadowBufBytes = alignDown(PxMin<size_t>(kInitialShadowBytes, arenaBytes), kArenaAlign);
		if(shadowBufBytes < kArenaAlign)
			shadowBufBytes = kArenaAlign;
		if(!device.createBuffer(pinnedShadowBuf, shadowBufBytes, usage))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: pinned shadow buffer allocation failed", PX_FL);
			return false;
		}
		pinnedMetaBufBytes = 64u * 1024u;
		if(!device.createBuffer(pinnedMetaBuf, pinnedMetaBufBytes,
			gpudevice::WebGpuComputeDevice::eStorage | gpudevice::WebGpuComputeDevice::eCopyDst))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: pinned meta buffer allocation failed", PX_FL);
			return false;
		}
		for(uint32_t i = 0; i < 2u; ++i)
		{
			if(!device.createBuffer(pinnedDiffBuf[i], kDiffBufBytes,
				gpudevice::WebGpuComputeDevice::eStorage | gpudevice::WebGpuComputeDevice::eCopySrc))
			{
				errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
					"WebGpuCudaContext: pinned diff buffer allocation failed", PX_FL);
				return false;
			}
		}
		if(!device.createBuffer(diffUniformBuf, 256u, uniformUsage))
		{
			errorCallback.reportError(PxErrorCode::eOUT_OF_MEMORY,
				"WebGpuCudaContext: diff uniform buffer allocation failed", PX_FL);
			return false;
		}
#if PX_WINDOWS_FAMILY
		{
			SYSTEM_INFO si = {};
			GetSystemInfo(&si);
			if(si.dwPageSize >= 512u && (si.dwPageSize & (si.dwPageSize - 1u)) == 0u)
				winPageSize = static_cast<size_t>(si.dwPageSize);
		}
#endif
		shadowBump = kArenaAlign;
		bump = kArenaAlign;
#if PX_EMSCRIPTEN
		deferMidFrameSync = (EM_ASM_INT({
			try {
				if (typeof Module !== 'undefined' && Module.webgpuDeferMidFrameSync === false) return 0;
				if (typeof location !== 'undefined' && location.search &&
					new URLSearchParams(location.search).get('deferSync') === '0') return 0;
			} catch (e) {}
			return 1;
		}) != 0);
		pipelinedReadback = (EM_ASM_INT({
			try {
				if (typeof Module !== 'undefined' && Module.webgpuPipelinedReadback === false) return 0;
				if (typeof location !== 'undefined' && location.search &&
					new URLSearchParams(location.search).get('pipelined') === '0') return 0;
			} catch (e) {}
			return 1;
		}) != 0);
#else
		deferMidFrameSync = false;
		pipelinedReadback = false;
#endif
		if(const char* envDefer = std::getenv("PXG_WEBGPU_DEFER_MIDFRAME_SYNC"))
			deferMidFrameSync = (std::atoi(envDefer) != 0);
		if(const char* envPipe = std::getenv("PXG_WEBGPU_PIPELINED_READBACK"))
			pipelinedReadback = (std::atoi(envPipe) != 0);
		if(!deferMidFrameSync)
			pipelinedReadback = false;
		valid = true;
		std::fprintf(stderr, "[PXG_WEBGPU] device=\"%s\" backend=%s arena=%zuMB storageBufs=%u sharedMem=%u atomicCas=%u deferSync=%u pipelined=%u\n",
			device.deviceName(), device.backendName(), arenaBytes / (1024u * 1024u),
			device.maxStorageBuffersPerShaderStage(), device.maxComputeSharedMemorySize(),
			device.supportsAtomicCas() ? 1u : 0u, deferMidFrameSync ? 1u : 0u, pipelinedReadback ? 1u : 0u);
		std::fflush(stderr);
		return true;
	}

	void release() PX_OVERRIDE PX_FINAL { PX_DELETE_THIS; }
	bool supportsHardwareTex3D() const PX_OVERRIDE PX_FINAL { return false; }
	bool isCudaBackend() const PX_OVERRIDE PX_FINAL { return false; }
	bool usesWgslLayout() const PX_OVERRIDE PX_FINAL { return true; }
	bool usesCoherentPinnedEvent() const PX_OVERRIDE PX_FINAL { return false; }
	bool usesDeferredMidFrameSync() const PX_OVERRIDE PX_FINAL { return deferMidFrameSync && !launchSync; }
	bool usesPipelinedReadback() const PX_OVERRIDE PX_FINAL { return pipelinedReadback && !launchSync; }
	PxU64 getCompletedReadbackGeneration() const PX_OVERRIDE PX_FINAL { return completedReadbackGen; }
	void flushPipelinedReadback() PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(hasAnyPipelinedInFlight())
			drainPipelinedReadback(true, "flushAPI");
	}

	bool allocSlice(size_t bytes, size_t& outOff)
	{
		const size_t need = alignUp(PxMax<size_t>(bytes, 1u), kArenaAlign);
		for(auto it = freeBlocks.begin(); it != freeBlocks.end(); ++it)
		{
			if(it->second >= need)
			{
				outOff = it->first;
				const size_t rem = it->second - need;
				freeBlocks.erase(it);
				if(rem >= kArenaAlign)
					freeBlocks[outOff + need] = rem;
				const size_t sliceBytes = (rem < kArenaAlign) ? (need + rem) : need;
				live[outOff] = sliceBytes;
				allocatedBytes += sliceBytes;
				return true;
			}
		}
		if(bump + need > arenaBytes)
		{
			size_t maxFree = 0, totalFree = 0;
			for(const auto& kv : freeBlocks)
			{
				totalFree += kv.second;
				if(kv.second > maxFree) maxFree = kv.second;
			}
			std::fprintf(stderr,
				"[PXG_WEBGPU_OOM] need=%zu alloc=%zu bump=%zu cap=%zu maxFree=%zu totalFree=%zu nFree=%zu nLive=%zu\n",
				need, allocatedBytes, bump, arenaBytes, maxFree, totalFree, freeBlocks.size(), live.size());
			std::fflush(stderr);
			return false;
		}
		outOff = bump;
		bump += need;
		live[outOff] = need;
		allocatedBytes += need;
		return true;
	}

	bool freeSlice(size_t off)
	{
		auto it = live.find(off);
		if(it == live.end())
			return false;
		const size_t sz = it->second;
		allocatedBytes -= PxMin(allocatedBytes, sz);
		live.erase(it);

		size_t newOff = off;
		size_t newSz = sz;
		auto next = freeBlocks.lower_bound(newOff);
		if(next != freeBlocks.begin())
		{
			auto prev = std::prev(next);
			if(prev->first + prev->second == newOff)
			{
				newOff = prev->first;
				newSz += prev->second;
				freeBlocks.erase(prev);
			}
		}
		if(next != freeBlocks.end() && newOff + newSz == next->first)
		{
			newSz += next->second;
			freeBlocks.erase(next);
		}
		freeBlocks[newOff] = newSz;
		return true;
	}

	bool resolvePinnedHost(const void* p, PinnedRegion*& outReg, size_t& outDelta)
	{
		if(!p || pinnedByHost.empty())
			return false;
		const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
		auto it = pinnedByHost.upper_bound(addr);
		if(it == pinnedByHost.begin())
			return false;
		--it;
		const uintptr_t base = it->first;
		const size_t delta = static_cast<size_t>(addr - base);
		if(delta >= it->second.bytes)
			return false;
		outReg = &it->second;
		outDelta = delta;
		return true;
	}

	bool overlapsPinned(size_t off, size_t bytes) const
	{
		if(!bytes)
			return false;
		const size_t endOff = off + bytes;
		for(const auto& kv : pinnedByHost)
		{
			const PinnedRegion& r = kv.second;
			if(!r.deviceMapped)
				continue;
			if(off < r.arenaOff + r.alignedBytes && endOff > r.arenaOff)
				return true;
		}
		return false;
	}

	bool overlapsNonGpuToCpuPinned(size_t off, size_t bytes) const
	{
		if(!bytes)
			return false;
		const size_t endOff = off + bytes;
		for(const auto& kv : pinnedByHost)
		{
			const PinnedRegion& r = kv.second;
			if(!r.deviceMapped || r.gpuToCpuOnly)
				continue;
			if(off < r.arenaOff + r.alignedBytes && endOff > r.arenaOff)
				return true;
		}
		return false;
	}

	void setMappedHostActiveBytes(void* hostBase, size_t activeBytes) PX_OVERRIDE PX_FINAL
	{
		if(!hostBase)
			return;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		auto it = pinnedByHost.find(reinterpret_cast<uintptr_t>(hostBase));
		if(it == pinnedByHost.end())
			return;
		PinnedRegion& r = it->second;
		const size_t rounded = activeBytes
			? PxMin<size_t>(r.bytes, alignUp(activeBytes, kActiveGranularity))
			: 0u;
		if(!r.hasActiveHint || activeBytes == 0u)
		{
			if(!r.hasActiveHint || r.activeBytes != rounded)
			{
				r.hasActiveHint = true;
				r.activeBytes = rounded;
				if(r.deviceMapped && !r.cpuToGpuOnly)
					pinnedMetaDirty = true;
			}
		}
		else if(rounded > r.activeBytes)
		{
			r.activeBytes = rounded;
			if(r.deviceMapped && !r.cpuToGpuOnly)
				pinnedMetaDirty = true;
		}
		if(!r.gpuToCpuOnly && activeBytes > 0u)
		{
			r.hostDirty = true;
			if(r.deviceMapped)
				hostPinnedMayBeDirty = true;
		}
	}

	void setMappedHostGpuToCpuOnly(void* hostBase, bool gpuToCpuOnly) PX_OVERRIDE PX_FINAL
	{
		if(!hostBase)
			return;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		auto it = pinnedByHost.find(reinterpret_cast<uintptr_t>(hostBase));
		if(it != pinnedByHost.end())
		{
			PinnedRegion& r = it->second;
			r.gpuToCpuOnly = gpuToCpuOnly;
			if(gpuToCpuOnly && r.hostPtr && r.shadowPtr)
			{
				std::memcpy(r.hostPtr, r.shadowPtr, r.bytes);
#if PX_WINDOWS_FAMILY
				if(r.useWriteWatch)
					ResetWriteWatch(r.hostPtr, r.pageAlignedBytes);
#endif
			}
		}
	}

	void setMappedHostCpuToGpuOnly(void* hostBase, bool cpuToGpuOnly) PX_OVERRIDE PX_FINAL
	{
		if(!hostBase)
			return;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		PinnedRegion* reg = nullptr;
		size_t delta = 0;
		if(!resolvePinnedHost(hostBase, reg, delta))
			return;
		if(reg->cpuToGpuOnly != cpuToGpuOnly)
		{
			reg->cpuToGpuOnly = cpuToGpuOnly;
			if(reg->deviceMapped)
				pinnedMetaDirty = true;
			if(cpuToGpuOnly)
			{
				reg->hostDirty = true;
				hostPinnedMayBeDirty = true;
			}
		}
	}

	void markMappedHostDirty(void* hostBase) PX_OVERRIDE PX_FINAL
	{
		if(!hostBase)
			return;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		PinnedRegion* reg = nullptr;
		size_t delta = 0;
		if(!resolvePinnedHost(hostBase, reg, delta))
			return;
		reg->hostDirty = true;
		if(reg->deviceMapped && !reg->gpuToCpuOnly)
			hostPinnedMayBeDirty = true;
	}

	void onAcquireContext()
	{
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(contextAcquireDepth++ == 0u)
			hostPinnedMayBeDirty = true;
	}

	void onReleaseContext()
	{
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(contextAcquireDepth > 0u && --contextAcquireDepth == 0u)
			hostPinnedMayBeDirty = true;
	}

	bool growShadowBuffer(size_t minBytes)
	{
		size_t maxBind = alignDown(device.maxStorageBufferBindingSize(), kArenaAlign);
		if(maxBind == 0u)
			maxBind = 128u * 1024u * 1024u;
		const size_t limit = PxMin<size_t>(PxMax<size_t>(arenaBytes, maxBind), maxBind);
		size_t newCap = alignUp(PxMax<size_t>(shadowBufBytes * 2u, minBytes), kArenaAlign);
		if(newCap > limit)
			newCap = alignDown(limit, kArenaAlign);
		if(newCap < minBytes)
			return false;
		if(!flushBatchAsync() || !device.waitIdle())
			return false;
		gpudevice::WebGpuBuffer newBuf;
		const uint32_t usage = gpudevice::WebGpuComputeDevice::eStorage
			| gpudevice::WebGpuComputeDevice::eCopySrc
			| gpudevice::WebGpuComputeDevice::eCopyDst;
		if(!device.createBuffer(newBuf, newCap, usage))
			return false;
		const size_t copyBytes = alignUp(shadowBump, 4u);
		if(copyBytes > 0u && pinnedShadowBuf.handle)
		{
			if(!device.beginCommands())
			{
				device.destroyBuffer(newBuf);
				return false;
			}
			device.cmdCopyBuffer(pinnedShadowBuf, 0, newBuf, 0, copyBytes);
			if(!device.submitAndWait())
			{
				device.destroyBuffer(newBuf);
				return false;
			}
		}
		if(pinnedShadowBuf.handle)
			device.destroyBuffer(pinnedShadowBuf);
		pinnedShadowBuf = newBuf;
		shadowBufBytes = pinnedShadowBuf.size;
		diffBindDirty = true;
		return true;
	}

	bool allocShadowSlice(size_t bytes, size_t& outOff)
	{
		const size_t need = alignUp(PxMax<size_t>(bytes, 1u), kArenaAlign);
		for(auto it = shadowFreeBlocks.begin(); it != shadowFreeBlocks.end(); ++it)
		{
			if(it->second >= need)
			{
				outOff = it->first;
				const size_t rem = it->second - need;
				shadowFreeBlocks.erase(it);
				if(rem >= kArenaAlign)
					shadowFreeBlocks[outOff + need] = rem;
				const size_t sliceBytes = (rem < kArenaAlign) ? (need + rem) : need;
				shadowLive[outOff] = sliceBytes;
				return true;
			}
		}
		if(shadowBump + need > shadowBufBytes)
		{
			if(!growShadowBuffer(shadowBump + need))
				return false;
		}
		outOff = shadowBump;
		shadowBump += need;
		shadowLive[outOff] = need;
		return true;
	}

	bool freeShadowSlice(size_t off)
	{
		auto it = shadowLive.find(off);
		if(it == shadowLive.end())
			return false;
		const size_t sz = it->second;
		shadowLive.erase(it);

		size_t newOff = off;
		size_t newSz = sz;
		auto next = shadowFreeBlocks.lower_bound(newOff);
		if(next != shadowFreeBlocks.begin())
		{
			auto prev = std::prev(next);
			if(prev->first + prev->second == newOff)
			{
				newOff = prev->first;
				newSz += prev->second;
				shadowFreeBlocks.erase(prev);
			}
		}
		if(next != shadowFreeBlocks.end() && newOff + newSz == next->first)
		{
			newSz += next->second;
			shadowFreeBlocks.erase(next);
		}
		shadowFreeBlocks[newOff] = newSz;
		return true;
	}

	bool ensureBatchRecording()
	{
		if(batchRecording)
			return true;
		if(!device.beginCommands())
			return false;
		batchRecording = true;
		return true;
	}

	void resetBatchState()
	{
		batchRecording = false;
		batchSlot = 0;
		globalBatchSlot = 0;
		uploadRingCursor = 0;
		currentGlobalDynOff = 0;
		cachedGlobalDims[0] = 0xFFFFFFFFu;
		cachedGlobalDims[1] = 0xFFFFFFFFu;
		indirectStageCursor = 0;
		stagedIndirectArenaOff = 0;
		stagedIndirectBytes = 0;
		stagedIndirectDstOff = 0;
	}

	bool uploadPendingBatchUniforms()
	{
		if(batchSlot > 0u)
		{
			if(!device.writeBuffer(uniformBuf, 0u, uniformHostStaging.data(),
				static_cast<size_t>(batchSlot) * kUniformSlotStride))
				return false;
		}
		if(globalBatchSlot > 0u)
		{
			if(!device.writeBuffer(globalDimsBuf, 0u, globalDimsHostStaging.data(),
				static_cast<size_t>(globalBatchSlot) * kGlobalSlotStride))
				return false;
		}
		if(uploadRingCursor > 0u)
		{
			if(!device.writeBuffer(uploadRingBuf, 0u, uploadRingHostStaging.data(), uploadRingCursor))
				return false;
		}
		return true;
	}

	uint64_t recordStreamSeq(CUstream hStream)
	{
		const uint64_t seq = nextSeq++;
		if(hStream)
			streamLastSeq[reinterpret_cast<uintptr_t>(hStream)] = seq;
		else
			lastDefaultStreamSeq = seq;
		return seq;
	}

	bool flushBatchAsync()
	{
		if(!batchRecording)
			return true;
		if(!uploadPendingBatchUniforms())
		{
			resetBatchState();
			abortMode = true;
			return false;
		}
		resetBatchState();
		if(!device.submitAsync())
		{
			std::fprintf(stderr, "[PXG_WEBGPU_ERR] submitAsync failed\n");
			std::fflush(stderr);
			abortMode = true;
			return false;
		}
		return true;
	}

	bool submitForReadback()
	{
		return device.submitAsync();
	}

	bool enqueueUploadCopy(const gpudevice::WebGpuBuffer& dstBuf, size_t dstOff, const void* src, size_t bytes)
	{
		if(!bytes)
			return true;
		if(!batchRecording)
			return device.writeBuffer(dstBuf, dstOff, src, bytes);
		const size_t aligned = alignUp(bytes, 4u);
		if(aligned > uploadRingBuf.size || uploadRingCursor + aligned > uploadRingBuf.size)
		{
			if(!flushBatchAsync())
				return false;
			return device.writeBuffer(dstBuf, dstOff, src, bytes);
		}
		const size_t uOff = uploadRingCursor;
		if(uploadRingHostStaging.size() < uOff + aligned)
			uploadRingHostStaging.resize(PxMin<size_t>(uploadRingBuf.size, PxMax<size_t>(uOff + aligned, uploadRingHostStaging.size() * 2u + 65536u)));
		std::memcpy(uploadRingHostStaging.data() + uOff, src, bytes);
		if(aligned > bytes)
			std::memset(uploadRingHostStaging.data() + uOff + bytes, 0, aligned - bytes);
		uploadRingCursor += aligned;
		if(!ensureBatchRecording())
			return false;
		device.cmdCopyBuffer(uploadRingBuf, uOff, dstBuf, dstOff, aligned);
		return true;
	}

	bool initInternalArenaPipe(const char* entryName, const char* wgslCode,
		gpudevice::WebGpuPipelineSet& outPipes)
	{
		gpudevice::WebGpuBindingSlot slots[2] = {};
		slots[0] = {0u, 0u, 0u, true, 0u};
		slots[1] = {0u, 1u, 0u, false, 0u};
		gpudevice::WebGpuKernelDesc desc = {};
		desc.entryName = entryName;
		desc.wgslCode = wgslCode;
		desc.bindings = slots;
		desc.bindingCount = 2u;
		if(!device.createPipelineSet(&desc, 1u, kUniformSlotStride, outPipes))
			return false;
		gpudevice::WebGpuBufferBinding slot0 = {&arena, 0u, arena.size};
		if(!device.updateBindGroups(outPipes, uniformBuf, &slot0, 1u, nullptr, 0u, 0u))
		{
			device.destroyPipelineSet(outPipes);
			return false;
		}
		return true;
	}

	bool ensureRmwPipeline()
	{
		if(!rmwPipeAttempted)
		{
			rmwPipeAttempted = true;
			static const char* sRmwWgsl =
				"struct RmwParams {\n"
				"    wordIdx: u32,\n"
				"    keepMask: u32,\n"
				"    setBits: u32,\n"
				"    pad: u32,\n"
				"};\n"
				"@group(0) @binding(0) var<uniform> uRmw: RmwParams;\n"
				"@group(0) @binding(1) var<storage, read_write> gArena: array<u32>;\n"
				"@compute @workgroup_size(1, 1, 1)\n"
				"fn pxgRmwArena() {\n"
				"    gArena[uRmw.wordIdx] = (gArena[uRmw.wordIdx] & uRmw.keepMask) | uRmw.setBits;\n"
				"}\n";
			rmwPipeReady = initInternalArenaPipe("pxgRmwArena", sRmwWgsl, rmwPipes);
		}
		return rmwPipeReady;
	}

	bool ensureFillPipeline()
	{
		if(!fillPipeAttempted)
		{
			fillPipeAttempted = true;
			static const char* sFillWgsl =
				"struct FillParams {\n"
				"    wordOff: u32,\n"
				"    wordCount: u32,\n"
				"    fillVal: u32,\n"
				"    totalThreads: u32,\n"
				"};\n"
				"@group(0) @binding(0) var<uniform> uFill: FillParams;\n"
				"@group(0) @binding(1) var<storage, read_write> gArena: array<u32>;\n"
				"@compute @workgroup_size(256, 1, 1)\n"
				"fn pxgFillArena(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
				"    var i: u32 = gid.x;\n"
				"    while (i < uFill.wordCount) {\n"
				"        gArena[uFill.wordOff + i] = uFill.fillVal;\n"
				"        i = i + uFill.totalThreads;\n"
				"    }\n"
				"}\n";
			fillPipeReady = initInternalArenaPipe("pxgFillArena", sFillWgsl, fillPipes);
		}
		return fillPipeReady;
	}

	bool tryFastFillU32(CUdeviceptr dstDevice, uint32_t ui, size_t N, CUstream hStream)
	{
		if(N < 16384u || !isWebGpuPtr(dstDevice))
			return false;
		const size_t off = ptrOffset(dstDevice);
		const size_t bytes = N * 4u;
		if(off + bytes > arenaBytes || (off & 3u) != 0u || overlapsNonGpuToCpuPinned(off, bytes))
			return false;
		if(!ensureFillPipeline())
			return false;
		const uint32_t maxDispatchesPerBatch =
			device.isIntegrated() ? kMaxDispatchesPerBatch : kUniformRingSlots;
		if(batchRecording && (batchSlot >= maxDispatchesPerBatch || batchSlot >= kUniformRingSlots))
		{
			if(!flushBatchAsync() || !device.waitIdle())
				return false;
		}
		const uint32_t gridX = PxMax<uint32_t>(1u, PxMin<uint32_t>(uint32_t((N + 255u) / 256u), 4096u));
		const uint32_t dynOff = batchSlot * kUniformSlotStride;
		const uint32_t params[4] = {
			static_cast<uint32_t>(off >> 2),
			static_cast<uint32_t>(N),
			ui,
			gridX * 256u
		};
		std::memcpy(uniformHostStaging.data() + dynOff, params, sizeof(params));
		if(!ensureBatchRecording() || !device.beginComputePass())
			return false;
		device.cmdDispatch(fillPipes, 0u, gridX, 1u, 1u, dynOff, 0u);
		++batchSlot;
		gpuWroteSinceSync = true;
		recordStreamSeq(hStream);
		return true;
	}

	bool dispatchRmwWord(size_t wordByteOff, uint32_t keepMask, uint32_t setBits)
	{
		if(!ensureRmwPipeline())
			return false;
		const uint32_t maxDispatchesPerBatch =
			device.isIntegrated() ? kMaxDispatchesPerBatch : kUniformRingSlots;
		if(batchRecording && (batchSlot >= maxDispatchesPerBatch || batchSlot >= kUniformRingSlots))
		{
			if(!flushBatchAsync() || !device.waitIdle())
				return false;
		}
		const uint32_t dynOff = batchSlot * kUniformSlotStride;
		const uint32_t params[4] = {
			static_cast<uint32_t>(wordByteOff >> 2),
			keepMask,
			setBits,
			0u
		};
		std::memcpy(uniformHostStaging.data() + dynOff, params, sizeof(params));
		if(!ensureBatchRecording() || !device.beginComputePass())
			return false;
		device.cmdDispatch(rmwPipes, 0u, 1u, 1u, 1u, dynOff, 0u);
		++batchSlot;
		gpuWroteSinceSync = true;
		return true;
	}

	bool rawReadArena(size_t off, void* dst, size_t bytes)
	{
		if(!dst || off + bytes > arenaBytes)
			return false;
		if(!bytes)
			return true;
		if(hasAnyPipelinedInFlight() && !drainPipelinedReadback(true, "rawReadArena"))
			return false;
		const size_t alignedOff = alignDown(off, 4u);
		const size_t shift = off - alignedOff;
		const size_t alignedBytes = alignUp(bytes + shift, 4u);
		if(alignedOff + alignedBytes > arenaBytes)
			return false;
		if(!ensureStaging(alignedBytes))
			return false;
		if(!ensureBatchRecording())
			return false;
		device.endComputePass();
		device.cmdCopyBuffer(arena, alignedOff, staging, 0, alignedBytes);
		if(!uploadPendingBatchUniforms())
		{
			resetBatchState();
			abortMode = true;
			return false;
		}
		resetBatchState();
		if(!submitForReadback())
			return false;
		return device.readBuffer(staging, shift, dst, bytes);
	}

	bool rawWriteArena(size_t off, const void* src, size_t bytes)
	{
		if(!src || off + bytes > arenaBytes)
			return false;
		if(!bytes)
			return true;
		if((off & 3u) == 0u && (bytes & 3u) == 0u)
			return enqueueUploadCopy(arena, off, src, bytes);

		const size_t alignedOff = alignDown(off, 4u);
		const size_t shift = off - alignedOff;
		const size_t alignedBytes = alignUp(bytes + shift, 4u);
		if(alignedOff + alignedBytes > arenaBytes)
			return false;

		const uint8_t* srcBytes = static_cast<const uint8_t*>(src);
		if(!overlapsPinned(off, bytes) && ensureRmwPipeline())
		{
			if(shift != 0u)
			{
				const size_t headCopy = PxMin<size_t>(bytes, 4u - shift);
				uint32_t keepMask = 0xFFFFFFFFu;
				uint32_t setBits = 0u;
				for(size_t i = 0; i < headCopy; ++i)
				{
					const uint32_t bShift = static_cast<uint32_t>((shift + i) * 8u);
					keepMask &= ~(0xFFu << bShift);
					setBits |= (static_cast<uint32_t>(srcBytes[i]) << bShift);
				}
				if(!dispatchRmwWord(alignedOff, keepMask, setBits))
					return false;
			}
			const size_t midStart = (shift != 0u) ? (alignedOff + 4u) : alignedOff;
			const size_t midSrcOff = (shift != 0u) ? (4u - shift) : 0u;
			const size_t remain = bytes - midSrcOff;
			const size_t midAligned = alignDown(remain, 4u);
			if(midAligned > 0u)
			{
				if(!enqueueUploadCopy(arena, midStart, srcBytes + midSrcOff, midAligned))
					return false;
			}
			const size_t tailBytes = remain - midAligned;
			if(tailBytes > 0u)
			{
				const size_t tailOff = midStart + midAligned;
				uint32_t keepMask = 0xFFFFFFFFu;
				uint32_t setBits = 0u;
				for(size_t i = 0; i < tailBytes; ++i)
				{
					const uint32_t bShift = static_cast<uint32_t>(i * 8u);
					keepMask &= ~(0xFFu << bShift);
					setBits |= (static_cast<uint32_t>(srcBytes[midSrcOff + midAligned + i]) << bShift);
				}
				if(!dispatchRmwWord(tailOff, keepMask, setBits))
					return false;
			}
			return true;
		}

		if(!flushBatchAsync())
			return false;
		if(alignedBytes <= 64u)
		{
			uint8_t rmw[64] = {};
			if(!rawReadArena(alignedOff, rmw, alignedBytes))
				return false;
			std::memcpy(rmw + shift, src, bytes);
			return device.writeBuffer(arena, alignedOff, rmw, alignedBytes);
		}

		// Preserve head and tail 4-byte boundary words around unaligned interior writes.
		if(shift != 0u)
		{
			uint8_t headWord[4] = {};
			if(!rawReadArena(alignedOff, headWord, 4u))
				return false;
			const size_t headCopy = PxMin<size_t>(bytes, 4u - shift);
			std::memcpy(headWord + shift, srcBytes, headCopy);
			if(!device.writeBuffer(arena, alignedOff, headWord, 4u))
				return false;
		}
		const size_t midStart = (shift != 0u) ? (alignedOff + 4u) : alignedOff;
		const size_t midSrcOff = (shift != 0u) ? (4u - shift) : 0u;
		const size_t remain = bytes - midSrcOff;
		const size_t midAligned = alignDown(remain, 4u);
		if(midAligned > 0u)
		{
			if(!device.writeBuffer(arena, midStart, srcBytes + midSrcOff, midAligned))
				return false;
		}
		const size_t tailBytes = remain - midAligned;
		if(tailBytes > 0u)
		{
			const size_t tailOff = midStart + midAligned;
			uint8_t tailWord[4] = {};
			if(!rawReadArena(tailOff, tailWord, 4u))
				return false;
			std::memcpy(tailWord, srcBytes + midSrcOff + midAligned, tailBytes);
			if(!device.writeBuffer(arena, tailOff, tailWord, 4u))
				return false;
		}
		return true;
	}

	bool flushWordRangeToArenaAndShadow(PinnedRegion& r, size_t startWord, size_t endWord)
	{
		const uint32_t* hostW = reinterpret_cast<const uint32_t*>(r.hostPtr);
		uint32_t* shadowW = reinterpret_cast<uint32_t*>(r.shadowPtr);
		size_t w = startWord;
		while(w < endWord)
		{
			if(hostW[w] == shadowW[w])
			{
				++w;
				continue;
			}
			const size_t start = w;
			while(w < endWord && hostW[w] != shadowW[w])
				++w;
			const size_t byteOff = start << 2;
			const size_t spanBytes = (w - start) << 2;
			if(batchRecording && spanBytes <= uploadRingBuf.size &&
				uploadRingCursor + spanBytes <= uploadRingBuf.size)
			{
				const size_t uOff = uploadRingCursor;
				if(uploadRingHostStaging.size() < uOff + spanBytes)
					uploadRingHostStaging.resize(PxMin<size_t>(uploadRingBuf.size, PxMax<size_t>(uOff + spanBytes, uploadRingHostStaging.size() * 2u + 65536u)));
				std::memcpy(uploadRingHostStaging.data() + uOff, r.hostPtr + byteOff, spanBytes);
				uploadRingCursor += spanBytes;
				device.cmdCopyBuffer(uploadRingBuf, uOff, arena, r.arenaOff + byteOff, spanBytes);
				if(pinnedShadowBuf.handle)
					device.cmdCopyBuffer(uploadRingBuf, uOff, pinnedShadowBuf, r.shadowOff + byteOff, spanBytes);
			}
			else
			{
				if(!enqueueUploadCopy(arena, r.arenaOff + byteOff, r.hostPtr + byteOff, spanBytes))
					return false;
				if(pinnedShadowBuf.handle &&
					!enqueueUploadCopy(pinnedShadowBuf, r.shadowOff + byteOff, r.hostPtr + byteOff, spanBytes))
					return false;
			}
			std::memcpy(r.shadowPtr + byteOff, r.hostPtr + byteOff, spanBytes);
			if(hasAnyPipelinedInFlight())
			{
				for(size_t k = start; k < w; ++k)
					cpuWrittenWhilePipelined.push_back({&r, static_cast<uint32_t>(k)});
			}
		}
		return true;
	}

	bool syncPinnedHostToArena()
	{
		if(!hostPinnedMayBeDirty)
			return true;
		static constexpr size_t kChunkWords = 1024u; // 4 KB pages
		for(auto& kv : pinnedByHost)
		{
			PinnedRegion& r = kv.second;
			if(!r.deviceMapped || !r.shadowPtr || r.gpuToCpuOnly)
				continue;
			if(r.cpuToGpuOnly && !r.hostDirty)
				continue;
			const size_t effBytes = r.hasActiveHint ? PxMin<size_t>(r.activeBytes, r.bytes) : r.bytes;
			const size_t effAligned = alignUp(effBytes, 4u);
			const size_t nWords = effAligned >> 2;
			if(!nWords)
			{
				r.hostDirty = false;
				continue;
			}
#if PX_WINDOWS_FAMILY
			if(r.useWriteWatch)
			{
				const size_t needPages = (r.pageAlignedBytes / winPageSize) + 16u;
				if(watchAddrs.size() < needPages)
					watchAddrs.resize(needPages);
				ULONG_PTR count = static_cast<ULONG_PTR>(watchAddrs.size());
				DWORD gran = 0;
				const UINT rc = GetWriteWatch(WRITE_WATCH_FLAG_RESET, r.hostPtr, r.pageAlignedBytes,
					watchAddrs.data(), &count, &gran);
				if(rc == 0)
				{
					const size_t pageStep = gran ? static_cast<size_t>(gran) : winPageSize;
					for(ULONG_PTR pi = 0; pi < count; ++pi)
					{
						const uintptr_t pAddr = reinterpret_cast<uintptr_t>(watchAddrs[pi]);
						const uintptr_t hBase = reinterpret_cast<uintptr_t>(r.hostPtr);
						if(pAddr < hBase)
							continue;
						const size_t pOff = static_cast<size_t>(pAddr - hBase);
						if(pOff >= effAligned)
							continue;
						const size_t pEnd = PxMin<size_t>(pOff + pageStep, effAligned);
						const size_t pBytes = pEnd - pOff;
						if(std::memcmp(r.hostPtr + pOff, r.shadowPtr + pOff, pBytes) == 0)
							continue;
						if(!flushWordRangeToArenaAndShadow(r, pOff >> 2, pEnd >> 2))
							return false;
					}
					r.hostDirty = false;
					continue;
				}
			}
#endif
			for(size_t chunkStart = 0; chunkStart < nWords; chunkStart += kChunkWords)
			{
				const size_t chunkEnd = PxMin<size_t>(chunkStart + kChunkWords, nWords);
				const size_t chunkByteOff = chunkStart << 2;
				const size_t chunkBytes = (chunkEnd - chunkStart) << 2;
				if(std::memcmp(r.hostPtr + chunkByteOff, r.shadowPtr + chunkByteOff, chunkBytes) == 0)
					continue;
				if(!flushWordRangeToArenaAndShadow(r, chunkStart, chunkEnd))
					return false;
			}
			r.hostDirty = false;
		}
		if(contextAcquireDepth > 0u)
			hostPinnedMayBeDirty = false;
		return true;
	}

	bool ensureDiffPipeline()
	{
		if(!diffPipeAttempted)
		{
			diffPipeAttempted = true;
			static const char* sDiffWgsl =
				"struct DiffParams {\n"
				"    totalWords: u32,\n"
				"    regionCount: u32,\n"
				"    maxRecords: u32,\n"
				"    gridX: u32,\n"
				"};\n"
				"struct RegionMeta {\n"
				"    prefixStart: u32,\n"
				"    wordCount: u32,\n"
				"    arenaWordOff: u32,\n"
				"    shadowWordOff: u32,\n"
				"};\n"
				"@group(0) @binding(0) var<uniform> uParams: DiffParams;\n"
				"@group(0) @binding(1) var<storage, read_write> gArena: array<u32>;\n"
				"@group(0) @binding(2) var<storage, read_write> gShadow: array<u32>;\n"
				"@group(0) @binding(3) var<storage, read_write> gRegions: array<RegionMeta>;\n"
				"@group(0) @binding(4) var<storage, read_write> gDiffOut: array<atomic<u32>>;\n"
				"@compute @workgroup_size(1, 1, 1)\n"
				"fn pxgClearDiffCount() {\n"
				"    if (uParams.maxRecords == 0u) {\n"
				"        gShadow[0] = gArena[0] + gRegions[0].prefixStart;\n"
				"    }\n"
				"    atomicStore(&gDiffOut[0], 0u);\n"
				"}\n"
				"var<workgroup> wgDiffCount: atomic<u32>;\n"
				"var<workgroup> wgDiffBase: u32;\n"
				"var<workgroup> wgLo0: u32;\n"
				"var<workgroup> wgHi0: u32;\n"
				"fn findRegion(g: u32, loInit: u32, hiInit: u32) -> u32 {\n"
				"    var lo: u32 = loInit;\n"
				"    var hi: u32 = hiInit;\n"
				"    while (lo + 1u < hi) {\n"
				"        let mid = (lo + hi) >> 1u;\n"
				"        if (g >= gRegions[mid].prefixStart) {\n"
				"            lo = mid;\n"
				"        } else {\n"
				"            hi = mid;\n"
				"        }\n"
				"    }\n"
				"    return lo;\n"
				"}\n"
				"@compute @workgroup_size(256, 1, 1)\n"
				"fn pxgDiffPinned(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) tid: vec3<u32>) {\n"
				"    let stride = uParams.gridX * 256u;\n"
				"    var blockBase = wid.x * 256u;\n"
				"    while (blockBase < uParams.totalWords) {\n"
				"        if (tid.x == 0u) {\n"
				"            atomicStore(&wgDiffCount, 0u);\n"
				"            let lastG = min(blockBase + 255u, uParams.totalWords - 1u);\n"
				"            let r0 = findRegion(blockBase, 0u, uParams.regionCount);\n"
				"            wgLo0 = r0;\n"
				"            wgHi0 = findRegion(lastG, r0, uParams.regionCount);\n"
				"        }\n"
				"        workgroupBarrier();\n"
				"        let gid = blockBase + tid.x;\n"
				"        var changed = false;\n"
				"        var aVal: u32 = 0u;\n"
				"        var localSlot: u32 = 0u;\n"
				"        if (gid < uParams.totalWords) {\n"
				"            var rIdx = wgLo0;\n"
				"            if (rIdx != wgHi0) {\n"
				"                rIdx = findRegion(gid, wgLo0, wgHi0 + 1u);\n"
				"            }\n"
				"            let reg = gRegions[rIdx];\n"
				"            let localW = gid - reg.prefixStart;\n"
				"            aVal = gArena[reg.arenaWordOff + localW];\n"
				"            let sIdx = reg.shadowWordOff + localW;\n"
				"            let sVal = gShadow[sIdx];\n"
				"            if (aVal != sVal) {\n"
				"                gShadow[sIdx] = aVal;\n"
				"                changed = true;\n"
				"                localSlot = atomicAdd(&wgDiffCount, 1u);\n"
				"            }\n"
				"        }\n"
				"        workgroupBarrier();\n"
				"        if (tid.x == 0u) {\n"
				"            let cnt = atomicLoad(&wgDiffCount);\n"
				"            if (cnt > 0u) {\n"
				"                wgDiffBase = atomicAdd(&gDiffOut[0], cnt);\n"
				"            }\n"
				"        }\n"
				"        workgroupBarrier();\n"
				"        if (changed) {\n"
				"            let rec = wgDiffBase + localSlot;\n"
				"            if (rec < uParams.maxRecords) {\n"
				"                atomicStore(&gDiffOut[1u + rec * 2u], gid);\n"
				"                atomicStore(&gDiffOut[2u + rec * 2u], aVal);\n"
				"            }\n"
				"        }\n"
				"        workgroupBarrier();\n"
				"        blockBase = blockBase + stride;\n"
				"    }\n"
				"}\n";

			gpudevice::WebGpuBindingSlot slots[5] = {};
			slots[0] = {0u, 0u, 0u, true, 0u};
			slots[1] = {0u, 1u, 0u, false, 0u};
			slots[2] = {0u, 2u, 1u, false, 0u};
			slots[3] = {0u, 3u, 2u, false, 0u};
			slots[4] = {0u, 4u, 3u, false, 0u};

			gpudevice::WebGpuKernelDesc descs[2] = {};
			descs[0].entryName = "pxgClearDiffCount";
			descs[0].wgslCode = sDiffWgsl;
			descs[0].bindings = slots;
			descs[0].bindingCount = 5u;
			descs[1].entryName = "pxgDiffPinned";
			descs[1].wgslCode = sDiffWgsl;
			descs[1].bindings = slots;
			descs[1].bindingCount = 5u;

			diffPipeReady = device.createPipelineSet(descs, 2u, 256u, diffPipes[0])
				&& device.createPipelineSet(descs, 2u, 256u, diffPipes[1]);
			diffBindDirty = true;
			if(!diffPipeReady)
			{
				device.destroyPipelineSet(diffPipes[0]);
				device.destroyPipelineSet(diffPipes[1]);
				std::fprintf(stderr, "[PXG_WEBGPU_WARN] failed to create GPU pinned-diff pipeline; falling back to staging readback\n");
				std::fflush(stderr);
			}
		}
		if(!diffPipeReady)
			return false;
		if(diffBindDirty)
		{
			if(!flushBatchAsync())
				return false;
			for(uint32_t slotIdx = 0; slotIdx < 2u; ++slotIdx)
			{
				gpudevice::WebGpuBufferBinding diffSlots[4];
				diffSlots[0] = {&arena, 0u, arena.size};
				diffSlots[1] = {&pinnedShadowBuf, 0u, pinnedShadowBuf.size};
				diffSlots[2] = {&pinnedMetaBuf, 0u, pinnedMetaBuf.size};
				diffSlots[3] = {&pinnedDiffBuf[slotIdx], 0u, pinnedDiffBuf[slotIdx].size};
				if(!device.updateBindGroups(diffPipes[slotIdx], diffUniformBuf, diffSlots, 4u, nullptr, 0u, 0u))
				{
					device.destroyPipelineSet(diffPipes[0]);
					device.destroyPipelineSet(diffPipes[1]);
					diffPipeReady = false;
					return false;
				}
			}
			diffBindDirty = false;
		}
		return true;
	}

	bool rebuildPinnedMeta()
	{
		if(!pinnedMetaDirty)
			return true;
		metaRegions.clear();
		metaRegionPtrs.clear();
		uint32_t prefix = 0u;
		for(auto& kv : pinnedByHost)
		{
			PinnedRegion& r = kv.second;
			if(!r.deviceMapped || r.cpuToGpuOnly)
				continue;
			const size_t effBytes = r.hasActiveHint ? PxMin<size_t>(r.activeBytes, r.bytes) : r.bytes;
			const uint32_t words = static_cast<uint32_t>(alignUp(effBytes, 4u) >> 2);
			if(!words)
				continue;
			PinnedRegionMetaGpu m;
			m.prefixStart = prefix;
			m.wordCount = words;
			m.arenaWordOff = static_cast<uint32_t>(r.arenaOff >> 2);
			m.shadowWordOff = static_cast<uint32_t>(r.shadowOff >> 2);
			metaRegions.push_back(m);
			metaRegionPtrs.push_back(&r);
			prefix += words;
		}
		totalPinnedWords = prefix;
		if(!metaRegions.empty())
		{
			const size_t needBytes = metaRegions.size() * sizeof(PinnedRegionMetaGpu);
			if(needBytes > pinnedMetaBufBytes)
			{
				if(hasAnyPipelinedInFlight() && !drainPipelinedReadback(true, "pinnedMetaRealloc"))
					return false;
				if(!flushBatchAsync() || !device.waitIdle())
					return false;
				device.destroyBuffer(pinnedMetaBuf);
				const size_t newCap = alignUp(needBytes * 2u, 4096u);
				if(!device.createBuffer(pinnedMetaBuf, newCap,
					gpudevice::WebGpuComputeDevice::eStorage | gpudevice::WebGpuComputeDevice::eCopyDst))
					return false;
				pinnedMetaBufBytes = pinnedMetaBuf.size;
				diffBindDirty = true;
				if(!ensureDiffPipeline())
					return false;
			}
			if(!enqueueUploadCopy(pinnedMetaBuf, 0u, metaRegions.data(), needBytes))
				return false;
		}
		pinnedMetaDirty = false;
		return true;
	}

	bool applyPendingDtoH(const uint8_t* rbBase)
	{
		for(const PendingDtoHCopy& c : pendingDtoHList)
		{
			const uint8_t* srcPtr = rbBase + c.srcOff + c.headPad;
			std::memcpy(c.dstHostPtr + c.delta, srcPtr, c.bytes);
			if(c.region && c.region->deviceMapped && c.region->shadowPtr)
			{
				std::memcpy(c.region->shadowPtr + c.delta, srcPtr, c.bytes);
				if(c.region->hasActiveHint && c.delta + c.bytes > c.region->activeBytes)
				{
					c.region->activeBytes = PxMin<size_t>(
						c.region->bytes, alignUp(c.delta + c.bytes, kActiveGranularity));
					pinnedMetaDirty = true;
				}
				const size_t wLo = alignDown(c.delta, 4u);
				const size_t wHi = alignUp(c.delta + c.bytes, 4u);
				if(pinnedShadowBuf.handle &&
					!device.writeBuffer(pinnedShadowBuf, c.region->shadowOff + wLo,
						c.region->shadowPtr + wLo, wHi - wLo))
					return false;
				if(!device.writeBuffer(arena, c.region->arenaOff + wLo,
					c.region->shadowPtr + wLo, wHi - wLo))
					return false;
			}
		}
		pendingDtoHList.clear();
		pendingDtoHCursor = 0;
		return true;
	}

	bool hasAnyPipelinedInFlight() const
	{
		return pipeSlots[0].inFlight || pipeSlots[1].inFlight;
	}

	bool ensurePipeStaging(uint32_t slotIdx, size_t bytes)
	{
		if(pipeStaging[slotIdx].handle && pipeStagingBytes[slotIdx] >= bytes)
			return true;
		const size_t newCap = alignUp(PxMax<size_t>(bytes, PxMax<size_t>(pipeStagingBytes[slotIdx] * 2u, 256u * 1024u)), 4096u);
		if(pipeStaging[slotIdx].handle)
		{
			device.destroyBuffer(pipeStaging[slotIdx]);
			pipeStagingBytes[slotIdx] = 0;
		}
		const uint32_t stageUsage = gpudevice::WebGpuComputeDevice::eCopyDst
			| gpudevice::WebGpuComputeDevice::eMapRead;
		if(!device.createBuffer(pipeStaging[slotIdx], newCap, stageUsage))
			return false;
		pipeStagingBytes[slotIdx] = pipeStaging[slotIdx].size;
		return true;
	}

	bool completePipelinedSlot(uint32_t slotIdx, bool applyToHost,
		const std::vector<CpuWrittenWordKey>& cpuWritten, bool& outNeedsFullResync)
	{
		outNeedsFullResync = false;
		PipelinedReadbackSlot& sl = pipeSlots[slotIdx];
		if(!sl.inFlight)
			return true;
		const uint32_t handle = sl.readHandle;
		sl.inFlight = false;
		sl.readHandle = 0;
		if(applyToHost && sl.totalStageRead > 0u && diffReadScratch.size() < sl.totalStageRead)
			diffReadScratch.resize(sl.totalStageRead);
		const bool ok = device.finishReadBuffer(handle, (applyToHost && sl.totalStageRead > 0u) ? diffReadScratch.data() : nullptr);
		if(!ok)
		{
			sl.pendingDtoHList.clear();
			sl.metaRegions.clear();
			sl.metaRegionPtrs.clear();
			abortMode = true;
			return false;
		}
		if(!applyToHost)
		{
			sl.pendingDtoHList.clear();
			sl.metaRegions.clear();
			sl.metaRegionPtrs.clear();
			return true;
		}
		for(const PendingDtoHCopy& c : sl.pendingDtoHList)
		{
			const uint8_t* srcPtr = diffReadScratch.data() + c.srcOff + c.headPad;
			std::memcpy(c.dstHostPtr + c.delta, srcPtr, c.bytes);
		}
		sl.pendingDtoHList.clear();

		if(sl.hasDiff && sl.initialDiffBytes >= 4u)
		{
			const uint32_t* diffW = reinterpret_cast<const uint32_t*>(diffReadScratch.data() + sl.pendingReadBytes);
			const uint32_t diffCount = diffW[0];
			const size_t needTotal = (1ull + static_cast<size_t>(diffCount) * 2ull) * 4ull;
			if(diffCount > sl.maxRecords)
			{
				diffReadPrefixBytes = alignUp(PxMin<size_t>(PxMax<size_t>(needTotal * 2u, diffReadPrefixBytes * 2u), kDiffBufBytes), 65536u);
				outNeedsFullResync = true;
			}
			else
			{
				if(needTotal > sl.initialDiffBytes)
				{
					// pinnedDiffBuf[slotIdx] is double-buffered per pipelined slot, so the
					// remaining diff words for this completed slot are still intact on GPU.
					const size_t remBytes = alignUp(needTotal - sl.initialDiffBytes, 8u);
					const size_t needScratch = sl.pendingReadBytes + sl.initialDiffBytes + remBytes;
					if(diffReadScratch.size() < needScratch)
						diffReadScratch.resize(needScratch);
					if(!flushBatchAsync() || !ensureStaging(remBytes) || !device.beginCommands())
					{
						outNeedsFullResync = true;
					}
					else
					{
						device.cmdCopyBuffer(pinnedDiffBuf[slotIdx], sl.initialDiffBytes, staging, 0u, remBytes);
						if(!submitForReadback() ||
							!device.readBuffer(staging, 0u, diffReadScratch.data() + sl.pendingReadBytes + sl.initialDiffBytes, remBytes))
						{
							outNeedsFullResync = true;
						}
						else
						{
							diffReadPrefixBytes = alignUp(PxMin<size_t>(PxMax<size_t>(needTotal * 2u, diffReadPrefixBytes * 2u), kDiffBufBytes), 65536u);
							diffW = reinterpret_cast<const uint32_t*>(diffReadScratch.data() + sl.pendingReadBytes);
						}
					}
				}
				if(!outNeedsFullResync)
				{
					const bool checkCpuOverwrite = !cpuWritten.empty();
					size_t curIdx = 0u;
					for(uint32_t i = 0; i < diffCount; ++i)
					{
						const uint32_t gid = diffW[1u + i * 2u];
						const uint32_t val = diffW[2u + i * 2u];
						if(curIdx >= sl.metaRegions.size() ||
							gid < sl.metaRegions[curIdx].prefixStart ||
							gid >= sl.metaRegions[curIdx].prefixStart + sl.metaRegions[curIdx].wordCount)
						{
							auto it = std::upper_bound(sl.metaRegions.begin(), sl.metaRegions.end(), gid,
								[](uint32_t g, const PinnedRegionMetaGpu& m) { return g < m.prefixStart; });
							if(it == sl.metaRegions.begin())
								continue;
							--it;
							curIdx = static_cast<size_t>(it - sl.metaRegions.begin());
						}
						const PinnedRegionMetaGpu& m = sl.metaRegions[curIdx];
						if(gid < m.prefixStart || gid >= m.prefixStart + m.wordCount)
							continue;
						PinnedRegion& r = *sl.metaRegionPtrs[curIdx];
						const size_t localW = static_cast<size_t>(gid - m.prefixStart);
						if(checkCpuOverwrite)
						{
							bool overwrittenByCpu = false;
							for(const CpuWrittenWordKey& ck : cpuWritten)
							{
								if(ck.reg == &r && ck.wordIdx == static_cast<uint32_t>(localW))
								{
									overwrittenByCpu = true;
									break;
								}
							}
							if(overwrittenByCpu)
								continue;
						}
						const size_t byteOff = localW << 2;
						if(byteOff + 4u <= r.alignedBytes)
						{
							uint32_t* shadowW = reinterpret_cast<uint32_t*>(r.shadowPtr);
							shadowW[localW] = val;
							if(byteOff < r.bytes)
							{
								const size_t n = PxMin<size_t>(4u, r.bytes - byteOff);
								std::memcpy(r.hostPtr + byteOff, &val, n);
							}
						}
					}
				}
			}
		}
		sl.metaRegions.clear();
		sl.metaRegionPtrs.clear();
		completedReadbackGen++;
		return true;
	}

	bool drainPipelinedReadback(bool applyToHost, const char* /*reason*/ = "unknown")
	{
		if(!hasAnyPipelinedInFlight())
		{
			cpuWrittenWhilePipelined.clear();
			return true;
		}
		std::vector<CpuWrittenWordKey> cpuWritten;
		cpuWritten.swap(cpuWrittenWhilePipelined);
		// Complete oldest slot first (pipeCurSlot is next to write -> 1 - pipeCurSlot is oldest).
		const uint32_t order[2] = { 1u - pipeCurSlot, pipeCurSlot };
		bool anyResync = false;
		for(uint32_t idx : order)
		{
			if(pipeSlots[idx].inFlight)
			{
				bool needsResync = false;
				if(!completePipelinedSlot(idx, applyToHost, cpuWritten, needsResync))
					return false;
				anyResync |= needsResync;
			}
		}
		if(applyToHost && anyResync)
		{
			gpuWroteSinceSync = true;
			return syncArenaToPinnedHost();
		}
		return true;
	}

	bool syncArenaToPinnedHostPipelined()
	{
		if(!syncPinnedHostToArena())
			return false;
		const uint64_t syncTarget = nextSeq - 1u;
		const size_t pendingReadBytes = alignUp(pendingDtoHCursor, 8u);
		if(!gpuWroteSinceSync && pendingReadBytes == 0u && !batchRecording)
		{
			// Nothing new was queued since the previous solver end sync (e.g. PxgSimulationCore::syncDmaback).
			return true;
		}

		bool canPipeline = pipelinedReadback && !launchSync && (solverSyncCount >= 2u);
		if(canPipeline)
		{
			for(const PendingDtoHCopy& c : pendingDtoHList)
			{
				if(c.region && c.region->deviceMapped)
				{
					canPipeline = false;
					break;
				}
			}
		}
		if(!canPipeline || !ensureDiffPipeline() || !rebuildPinnedMeta())
		{
			solverSyncCount++;
			return syncArenaToPinnedHost();
		}

		const bool hasDiff = (gpuWroteSinceSync && totalPinnedWords > 0u);
		const size_t maxRecords = hasDiff ? PxMin<size_t>(totalPinnedWords, kMaxDiffRecords) : 0u;
		const size_t maxDiffBytes = hasDiff ? alignUp(sizeof(uint32_t) * (1u + 2u * maxRecords), 8u) : 0u;
		const size_t initialDiffBytes = hasDiff ? PxMin<size_t>(diffReadPrefixBytes, maxDiffBytes) : 0u;
		const size_t totalStageRead = pendingReadBytes + initialDiffBytes;
		if(totalStageRead == 0u)
		{
			solverSyncCount++;
			return syncArenaToPinnedHost();
		}

		const uint32_t cur = pipeCurSlot;
		const uint32_t prev = 1u - cur;
		if(pipeSlots[cur].inFlight)
		{
			std::vector<CpuWrittenWordKey> cpuWritten;
			cpuWritten.swap(cpuWrittenWhilePipelined);
			bool needsResync = false;
			if(!completePipelinedSlot(cur, true, cpuWritten, needsResync))
				return false;
		}
		if(!ensurePipeStaging(cur, totalStageRead))
		{
			solverSyncCount++;
			return syncArenaToPinnedHost();
		}

		if(hasDiff)
		{
			const uint32_t gridX = PxMax<uint32_t>(1u, PxMin<uint32_t>((totalPinnedWords + 255u) / 256u, 4096u));
			PinnedDiffParamsGpu params = {
				totalPinnedWords,
				static_cast<uint32_t>(metaRegions.size()),
				kMaxDiffRecords,
				gridX
			};
			if(!device.writeBuffer(diffUniformBuf, 0, &params, sizeof(params)))
				return false;
			if(!ensureBatchRecording() || !device.beginComputePass())
				return false;
			device.cmdDispatch(diffPipes[cur], 0u, 1u, 1u, 1u, 0u);
			device.cmdDispatch(diffPipes[cur], 1u, gridX, 1u, 1u, 0u);
			device.endComputePass();
		}
		else if(!ensureBatchRecording())
		{
			return false;
		}
		else
		{
			device.endComputePass();
		}

		if(pendingReadBytes > 0u)
			device.cmdCopyBuffer(pendingDtoHBuf, 0u, pipeStaging[cur], 0u, pendingReadBytes);
		if(initialDiffBytes > 0u)
			device.cmdCopyBuffer(pinnedDiffBuf[cur], 0u, pipeStaging[cur], pendingReadBytes, initialDiffBytes);

		if(!uploadPendingBatchUniforms())
		{
			resetBatchState();
			abortMode = true;
			return false;
		}
		resetBatchState();
		if(!submitForReadback())
		{
			abortMode = true;
			return false;
		}

		const uint32_t readHandle = device.beginReadBuffer(pipeStaging[cur], 0u, totalStageRead);
		if(!readHandle)
		{
			abortMode = true;
			return false;
		}

		PipelinedReadbackSlot& curSlot = pipeSlots[cur];
		curSlot.inFlight = true;
		curSlot.readHandle = readHandle;
		curSlot.syncTarget = syncTarget;
		curSlot.pendingReadBytes = pendingReadBytes;
		curSlot.initialDiffBytes = initialDiffBytes;
		curSlot.totalStageRead = totalStageRead;
		curSlot.maxRecords = maxRecords;
		curSlot.hasDiff = hasDiff;
		curSlot.pendingDtoHList.swap(pendingDtoHList);
		pendingDtoHList.clear();
		pendingDtoHCursor = 0;
		curSlot.metaRegions = metaRegions;
		curSlot.metaRegionPtrs = metaRegionPtrs;

		gpuWroteSinceSync = false;
		completedSeq = PxMax(completedSeq, syncTarget);
		hostPinnedMayBeDirty = true;
		pipeCurSlot = prev;
		solverSyncCount++;

		// Now await & unpack Frame N-1's already-in-flight readback slot!
		std::vector<CpuWrittenWordKey> cpuWritten;
		cpuWritten.swap(cpuWrittenWhilePipelined);
		if(pipeSlots[prev].inFlight)
		{
			bool needsResync = false;
			if(!completePipelinedSlot(prev, true, cpuWritten, needsResync))
				return false;
			if(needsResync)
			{
				// Diff buffer exceeded prefix budget: drain cur and run one synchronous
				// readback now that diffReadPrefixBytes has been grown for future frames.
				if(!drainPipelinedReadback(true))
					return false;
				gpuWroteSinceSync = true;
				return syncArenaToPinnedHost();
			}
		}
		return true;
	}

	bool syncArenaToPinnedHost()
	{
		if(hasAnyPipelinedInFlight() && !drainPipelinedReadback(true, "syncArena"))
			return false;
		if(!syncPinnedHostToArena())
			return false;
		const uint64_t syncTarget = nextSeq - 1u;
		const size_t pendingReadBytes = alignUp(pendingDtoHCursor, 8u);
		bool hasMappedRegions = false;
		if(gpuWroteSinceSync)
		{
			for(const auto& kv : pinnedByHost)
			{
				if(kv.second.deviceMapped && !kv.second.cpuToGpuOnly)
				{
					hasMappedRegions = true;
					break;
				}
			}
		}
		if((!gpuWroteSinceSync || !hasMappedRegions) && pendingReadBytes == 0u)
		{
			if(!flushBatchAsync() || !device.waitIdle())
				return false;
			gpuWroteSinceSync = false;
			completedSeq = PxMax(completedSeq, syncTarget);
			completedReadbackGen++;
			hostPinnedMayBeDirty = true;
			return true;
		}

		if(!gpuWroteSinceSync || !hasMappedRegions)
		{
			if(!ensureStaging(pendingReadBytes))
				return false;
			if(syncReadScratch.size() < pendingReadBytes)
				syncReadScratch.resize(pendingReadBytes);
			if(!ensureBatchRecording())
				return false;
			device.cmdCopyBuffer(pendingDtoHBuf, 0u, staging, 0u, pendingReadBytes);
			if(!uploadPendingBatchUniforms())
			{
				resetBatchState();
				abortMode = true;
				return false;
			}
			resetBatchState();
			if(!submitForReadback())
				return false;
			if(!device.readBuffer(staging, 0u, syncReadScratch.data(), pendingReadBytes))
				return false;
			if(!applyPendingDtoH(syncReadScratch.data()))
				return false;
			gpuWroteSinceSync = false;
			completedSeq = PxMax(completedSeq, syncTarget);
			completedReadbackGen++;
			hostPinnedMayBeDirty = true;
			return true;
		}

		bool usedGpuDiff = false;
		bool appliedPendingInDiff = false;
		if(ensureDiffPipeline() && rebuildPinnedMeta())
		{
			if(totalPinnedWords == 0u)
			{
				if(pendingReadBytes > 0u)
				{
					if(!ensureStaging(pendingReadBytes))
						return false;
					if(syncReadScratch.size() < pendingReadBytes)
						syncReadScratch.resize(pendingReadBytes);
					if(!ensureBatchRecording())
						return false;
					device.cmdCopyBuffer(pendingDtoHBuf, 0u, staging, 0u, pendingReadBytes);
					if(!uploadPendingBatchUniforms())
					{
						resetBatchState();
						abortMode = true;
						return false;
					}
					resetBatchState();
					if(!submitForReadback())
						return false;
					if(!device.readBuffer(staging, 0u, syncReadScratch.data(), pendingReadBytes))
						return false;
					if(!applyPendingDtoH(syncReadScratch.data()))
						return false;
				}
				else
				{
					if(!flushBatchAsync() || !device.waitIdle())
						return false;
				}
				gpuWroteSinceSync = false;
				completedSeq = PxMax(completedSeq, syncTarget);
				completedReadbackGen++;
				hostPinnedMayBeDirty = true;
				return true;
			}

			// Each mapped word can emit at most one (index, value) record.
			// The extra word holds the count, including the overflow case.
			const size_t maxRecords = PxMin(totalPinnedWords, kMaxDiffRecords);
			const size_t maxDiffBytes = alignUp(sizeof(uint32_t) * (1u + 2u * maxRecords), 8u);
			const size_t initialDiffBytes = PxMin(diffReadPrefixBytes, maxDiffBytes);
			const size_t totalStageRead = pendingReadBytes + initialDiffBytes;
			if(ensureStaging(pendingReadBytes + maxDiffBytes))
			{
				const uint32_t gridX = PxMax<uint32_t>(1u, PxMin<uint32_t>((totalPinnedWords + 255u) / 256u, 4096u));
				PinnedDiffParamsGpu params = {
					totalPinnedWords,
					static_cast<uint32_t>(metaRegions.size()),
					kMaxDiffRecords,
					gridX
				};
				if(!device.writeBuffer(diffUniformBuf, 0, &params, sizeof(params)))
					return false;
				if(!ensureBatchRecording() || !device.beginComputePass())
					return false;
				device.cmdDispatch(diffPipes[0], 0u, 1u, 1u, 1u, 0u);
				device.cmdDispatch(diffPipes[0], 1u, gridX, 1u, 1u, 0u);
				device.endComputePass();
				if(pendingReadBytes > 0u)
					device.cmdCopyBuffer(pendingDtoHBuf, 0u, staging, 0u, pendingReadBytes);
				device.cmdCopyBuffer(pinnedDiffBuf[0], 0u, staging, pendingReadBytes, initialDiffBytes);
				if(!uploadPendingBatchUniforms())
				{
					resetBatchState();
					abortMode = true;
					return false;
				}
				resetBatchState();
				if(!submitForReadback())
				{
					std::fprintf(stderr, "[PXG_WEBGPU_ERR] diffPinned submitForReadback failed\n");
					std::fflush(stderr);
					abortMode = true;
					return false;
				}
				if(diffReadScratch.size() < pendingReadBytes + maxDiffBytes)
					diffReadScratch.resize(pendingReadBytes + maxDiffBytes);
				if(!device.readBuffer(staging, 0u, diffReadScratch.data(), totalStageRead))
					return false;
				if(pendingReadBytes > 0u)
				{
					if(!applyPendingDtoH(diffReadScratch.data()))
						return false;
					appliedPendingInDiff = true;
				}

				const uint32_t* diffW = reinterpret_cast<const uint32_t*>(diffReadScratch.data() + pendingReadBytes);
				const uint32_t diffCount = diffW[0];
				if(diffCount <= maxRecords)
				{
					const size_t needTotal = (1ull + static_cast<size_t>(diffCount) * 2ull) * 4ull;
					if(needTotal > initialDiffBytes)
					{
						const size_t remBytes = alignUp(needTotal - initialDiffBytes, 8u);
						if(!device.beginCommands())
							return false;
						device.cmdCopyBuffer(pinnedDiffBuf[0], initialDiffBytes, staging, 0, remBytes);
						if(!submitForReadback())
							return false;
						if(!device.readBuffer(staging, 0, diffReadScratch.data() + pendingReadBytes + initialDiffBytes, remBytes))
							return false;
						// Reuse enough space with 2x headroom for subsequent batches of this density.
						diffReadPrefixBytes = alignUp(PxMin<size_t>(PxMax<size_t>(needTotal * 2u, diffReadPrefixBytes), kDiffBufBytes), 65536u);
					}
					size_t curIdx = 0u;
					for(uint32_t i = 0; i < diffCount; ++i)
					{
						const uint32_t gid = diffW[1u + i * 2u];
						const uint32_t val = diffW[2u + i * 2u];
						if(curIdx >= metaRegions.size() ||
							gid < metaRegions[curIdx].prefixStart ||
							gid >= metaRegions[curIdx].prefixStart + metaRegions[curIdx].wordCount)
						{
							auto it = std::upper_bound(metaRegions.begin(), metaRegions.end(), gid,
								[](uint32_t g, const PinnedRegionMetaGpu& m) { return g < m.prefixStart; });
							if(it == metaRegions.begin())
								continue;
							--it;
							curIdx = static_cast<size_t>(it - metaRegions.begin());
						}
						const PinnedRegionMetaGpu& m = metaRegions[curIdx];
						if(gid < m.prefixStart || gid >= m.prefixStart + m.wordCount)
							continue;
						PinnedRegion& r = *metaRegionPtrs[curIdx];
						const size_t localW = static_cast<size_t>(gid - m.prefixStart);
						const size_t byteOff = localW << 2;
						if(byteOff + 4u <= r.alignedBytes)
						{
							uint32_t* shadowW = reinterpret_cast<uint32_t*>(r.shadowPtr);
							shadowW[localW] = val;
							if(byteOff < r.bytes)
							{
								const size_t n = PxMin<size_t>(4u, r.bytes - byteOff);
								std::memcpy(r.hostPtr + byteOff, &val, n);
							}
						}
					}
					usedGpuDiff = true;
				}
			}
		}

		if(usedGpuDiff)
		{
			gpuWroteSinceSync = false;
			completedSeq = PxMax(completedSeq, syncTarget);
			completedReadbackGen++;
			hostPinnedMayBeDirty = true;
			return true;
		}

		if(!flushBatchAsync())
			return false;

		if(!appliedPendingInDiff && pendingReadBytes > 0u)
		{
			if(!ensureStaging(pendingReadBytes))
				return false;
			if(syncReadScratch.size() < pendingReadBytes)
				syncReadScratch.resize(pendingReadBytes);
			if(!device.beginCommands())
				return false;
			device.cmdCopyBuffer(pendingDtoHBuf, 0u, staging, 0u, pendingReadBytes);
			if(!submitForReadback())
				return false;
			if(!device.readBuffer(staging, 0u, syncReadScratch.data(), pendingReadBytes))
				return false;
			if(!applyPendingDtoH(syncReadScratch.data()))
				return false;
		}

		static constexpr size_t kMaxSyncBatchBytes = 32u * 1024u * 1024u;
		static constexpr size_t kChunkWords = 1024u; // 4 KB pages
		auto it = pinnedByHost.begin();
		while(it != pinnedByHost.end())
		{
			auto chunkBegin = it;
			size_t batchBytes = 0;
			while(it != pinnedByHost.end())
			{
				const PinnedRegion& r = it->second;
				if(!r.deviceMapped || r.cpuToGpuOnly)
				{
					++it;
					continue;
				}
				const size_t effBytes = r.hasActiveHint ? PxMin<size_t>(r.activeBytes, r.bytes) : r.bytes;
				const size_t effAligned = alignUp(effBytes, 4u);
				if(!effAligned)
				{
					++it;
					continue;
				}
				if(r.arenaOff + effAligned > arenaBytes)
					return false;
				const size_t aligned8 = alignUp(effAligned, 8u);
				if(batchBytes > 0u && batchBytes + aligned8 > kMaxSyncBatchBytes)
					break;
				batchBytes += aligned8;
				++it;
			}
			if(batchBytes == 0u)
				continue;
			if(!ensureStaging(batchBytes))
				return false;
			if(syncReadScratch.size() < batchBytes)
				syncReadScratch.resize(batchBytes);
			if(!device.beginCommands())
				return false;
			size_t stageOff = 0;
			for(auto cur = chunkBegin; cur != it; ++cur)
			{
				const PinnedRegion& r = cur->second;
				if(!r.deviceMapped || r.cpuToGpuOnly)
					continue;
				const size_t effBytes = r.hasActiveHint ? PxMin<size_t>(r.activeBytes, r.bytes) : r.bytes;
				const size_t effAligned = alignUp(effBytes, 4u);
				if(!effAligned)
					continue;
				device.cmdCopyBuffer(arena, r.arenaOff, staging, stageOff, effAligned);
				if(pinnedShadowBuf.handle)
					device.cmdCopyBuffer(arena, r.arenaOff, pinnedShadowBuf, r.shadowOff, effAligned);
				stageOff += alignUp(effAligned, 8u);
			}
			if(!submitForReadback())
				return false;
			if(!device.readBuffer(staging, 0, syncReadScratch.data(), batchBytes))
				return false;

			stageOff = 0;
			for(auto cur = chunkBegin; cur != it; ++cur)
			{
				PinnedRegion& r = cur->second;
				if(!r.deviceMapped || r.cpuToGpuOnly)
					continue;
				const size_t effBytes = r.hasActiveHint ? PxMin<size_t>(r.activeBytes, r.bytes) : r.bytes;
				const size_t effAligned = alignUp(effBytes, 4u);
				if(!effAligned)
					continue;
				const size_t nWords = effAligned >> 2;
				const uint32_t* gpuW = reinterpret_cast<const uint32_t*>(syncReadScratch.data() + stageOff);
				uint32_t* shadowW = reinterpret_cast<uint32_t*>(r.shadowPtr);
				for(size_t chunkStart = 0; chunkStart < nWords; chunkStart += kChunkWords)
				{
					const size_t chunkEnd = PxMin<size_t>(chunkStart + kChunkWords, nWords);
					const size_t chunkByteOff = chunkStart << 2;
					const size_t chunkBytes = (chunkEnd - chunkStart) << 2;
					if(std::memcmp(syncReadScratch.data() + stageOff + chunkByteOff,
						r.shadowPtr + chunkByteOff, chunkBytes) == 0)
						continue;

					for(size_t w = chunkStart; w < chunkEnd; ++w)
					{
						if(gpuW[w] != shadowW[w])
						{
							shadowW[w] = gpuW[w];
							const size_t byteOff = w << 2;
							if(byteOff < effBytes)
							{
								const size_t n = PxMin<size_t>(4u, effBytes - byteOff);
								std::memcpy(r.hostPtr + byteOff, syncReadScratch.data() + stageOff + byteOff, n);
							}
						}
					}
				}
				stageOff += alignUp(effAligned, 8u);
			}
		}
		gpuWroteSinceSync = false;
		completedSeq = PxMax(completedSeq, syncTarget);
		completedReadbackGen++;
		hostPinnedMayBeDirty = true;
		return true;
	}

	PxCUresult memAlloc(CUdeviceptr* dptr, size_t bytesize) PX_OVERRIDE PX_FINAL
	{
		if(!dptr) return last = CUDA_ERROR_INVALID_VALUE;
		*dptr = 0;
		if(abortMode) return last;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		size_t off = 0;
		if(!allocSlice(bytesize, off))
			return last = CUDA_ERROR_OUT_OF_MEMORY;
		*dptr = makePtr(off);
		return last = CUDA_SUCCESS;
	}

	PxCUresult memFree(CUdeviceptr dptr) PX_OVERRIDE PX_FINAL
	{
		if(!dptr) return CUDA_SUCCESS;
		if(!isWebGpuPtr(dptr)) return CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!flushBatchAsync())
			return last = CUDA_ERROR_UNKNOWN;
		if(!freeSlice(ptrOffset(dptr)))
			return CUDA_ERROR_INVALID_VALUE;
		return CUDA_SUCCESS;
	}

	bool ensureRegionDeviceMapped(PinnedRegion& reg)
	{
		if(reg.deviceMapped)
			return true;
		uint8_t* sh = static_cast<uint8_t*>(std::malloc(reg.alignedBytes));
		if(!sh)
			return false;
		std::memcpy(sh, reg.hostPtr, reg.bytes);
		if(reg.alignedBytes > reg.bytes)
			std::memset(sh + reg.bytes, 0, reg.alignedBytes - reg.bytes);
		size_t off = 0;
		size_t shOff = 0;
		if(!allocSlice(reg.alignedBytes, off) ||
			!allocShadowSlice(reg.alignedBytes, shOff) ||
			!enqueueUploadCopy(arena, off, sh, reg.alignedBytes) ||
			!enqueueUploadCopy(pinnedShadowBuf, shOff, sh, reg.alignedBytes))
		{
			if(off)
				freeSlice(off);
			if(shOff)
				freeShadowSlice(shOff);
			std::free(sh);
			return false;
		}
#if PX_WINDOWS_FAMILY
		if(reg.useWriteWatch && reg.hostPtr)
			ResetWriteWatch(reg.hostPtr, reg.pageAlignedBytes);
#endif
		reg.shadowPtr = sh;
		reg.arenaOff = off;
		solverSyncCount = 0;
		reg.shadowOff = shOff;
		reg.activeBytes = reg.bytes;
		reg.hasActiveHint = false;
		reg.deviceMapped = true;
		pinnedMetaDirty = true;
		return true;
	}

	PxCUresult memHostAlloc(void** pp, size_t bytesize, unsigned int Flags) PX_OVERRIDE PX_FINAL
	{
		if(!pp) return last = CUDA_ERROR_INVALID_VALUE;
		*pp = nullptr;
		if(abortMode) return last;
		const size_t exactBytes = PxMax<size_t>(bytesize, 1u);
		const size_t alignedBytes = alignUp(exactBytes, 4u);
		const bool wantMapped = (Flags & CU_MEMHOSTALLOC_DEVICEMAP) != 0u;
		std::lock_guard<std::recursive_mutex> lock(mutex);

		size_t pageAlignedBytes = alignedBytes;
		uint8_t* h = nullptr;
		bool useWatch = false;
#if PX_WINDOWS_FAMILY
		pageAlignedBytes = alignUp(alignedBytes, winPageSize);
		h = static_cast<uint8_t*>(VirtualAlloc(nullptr, pageAlignedBytes,
			MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE));
		if(h)
		{
			useWatch = true;
			ResetWriteWatch(h, pageAlignedBytes);
		}
#endif
		if(!h)
		{
			h = static_cast<uint8_t*>(std::malloc(alignedBytes));
			if(h)
				std::memset(h, 0, alignedBytes);
		}
		if(!h)
			return last = CUDA_ERROR_OUT_OF_MEMORY;

		PinnedRegion reg;
		reg.hostPtr = h;
		reg.bytes = exactBytes;
		reg.alignedBytes = alignedBytes;
		reg.pageAlignedBytes = pageAlignedBytes;
		reg.activeBytes = exactBytes;
		reg.useWriteWatch = useWatch;
		reg.deviceMapped = wantMapped;
		reg.hasActiveHint = false;

		if(wantMapped)
		{
			uint8_t* sh = static_cast<uint8_t*>(std::malloc(alignedBytes));
			if(!sh)
			{
				freePinnedHostPtr(reg);
				return last = CUDA_ERROR_OUT_OF_MEMORY;
			}
			std::memset(sh, 0, alignedBytes);

			size_t off = 0;
			size_t shOff = 0;
			if(!allocSlice(alignedBytes, off) || !allocShadowSlice(alignedBytes, shOff))
			{
				if(off)
					freeSlice(off);
				if(shOff)
					freeShadowSlice(shOff);
				freePinnedHostPtr(reg);
				std::free(sh);
				return last = CUDA_ERROR_OUT_OF_MEMORY;
			}
			if(batchRecording)
			{
				device.endComputePass();
				device.cmdClearBuffer(arena, off, alignedBytes);
				if(pinnedShadowBuf.handle)
					device.cmdClearBuffer(pinnedShadowBuf, shOff, alignedBytes);
			}
			else
			{
				if(!device.writeBuffer(arena, off, sh, alignedBytes) ||
					(pinnedShadowBuf.handle && !device.writeBuffer(pinnedShadowBuf, shOff, sh, alignedBytes)))
				{
					freeSlice(off);
					freeShadowSlice(shOff);
					freePinnedHostPtr(reg);
					std::free(sh);
					return last = CUDA_ERROR_OUT_OF_MEMORY;
				}
			}
			reg.shadowPtr = sh;
			reg.arenaOff = off;
			reg.shadowOff = shOff;
			pinnedMetaDirty = true;
			hostPinnedMayBeDirty = true;
		}

		pinnedByHost[reinterpret_cast<uintptr_t>(h)] = reg;
		*pp = h;
		return last = CUDA_SUCCESS;
	}

	bool pipelinedReferencesHost(void* p, const PinnedRegion* reg) const
	{
		for(int s = 0; s < 2; ++s)
		{
			const PipelinedReadbackSlot& sl = pipeSlots[s];
			if(!sl.inFlight)
				continue;
			for(const PendingDtoHCopy& c : sl.pendingDtoHList)
			{
				if(c.dstHostPtr == p || c.region == reg)
					return true;
			}
			for(const PinnedRegion* mr : sl.metaRegionPtrs)
			{
				if(mr == reg)
					return true;
			}
		}
		return false;
	}

	PxCUresult memFreeHost(void* p) PX_OVERRIDE PX_FINAL
	{
		if(!p) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		auto it = pinnedByHost.find(reinterpret_cast<uintptr_t>(p));
		if(it == pinnedByHost.end())
			return CUDA_ERROR_INVALID_VALUE;
		const bool wasMapped = it->second.deviceMapped;
		if(hasAnyPipelinedInFlight() && pipelinedReferencesHost(p, &it->second))
		{
			if(!drainPipelinedReadback(true, "memFreeHost"))
				return last = CUDA_ERROR_UNKNOWN;
			it = pinnedByHost.find(reinterpret_cast<uintptr_t>(p));
			if(it == pinnedByHost.end())
				return CUDA_SUCCESS;
		}
		bool pendingUses = false;
		for(const PendingDtoHCopy& c : pendingDtoHList)
		{
			if(c.dstHostPtr == p || c.region == &it->second)
			{
				pendingUses = true;
				break;
			}
		}
		if(pendingUses && !syncArenaToPinnedHost())
			return last = CUDA_ERROR_UNKNOWN;
		it = pinnedByHost.find(reinterpret_cast<uintptr_t>(p));
		if(it == pinnedByHost.end())
			return CUDA_SUCCESS;
		if(it->second.deviceMapped)
		{
			if(!flushBatchAsync())
				return last = CUDA_ERROR_UNKNOWN;
			freeSlice(it->second.arenaOff);
			freeShadowSlice(it->second.shadowOff);
			std::free(it->second.shadowPtr);
			pinnedMetaDirty = true;
		}
		freePinnedHostPtr(it->second);
		pinnedByHost.erase(it);
		if(wasMapped)
			solverSyncCount = 0;
		return CUDA_SUCCESS;
	}

	PxCUresult memHostGetDevicePointer(CUdeviceptr* pdptr, void* p, unsigned int /*Flags*/) PX_OVERRIDE PX_FINAL
	{
		if(!pdptr || !p) return last = CUDA_ERROR_INVALID_VALUE;
		*pdptr = 0;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		PinnedRegion* reg = nullptr;
		size_t delta = 0;
		if(!resolvePinnedHost(p, reg, delta))
			return last = CUDA_ERROR_INVALID_VALUE;
		if(!reg->deviceMapped && !ensureRegionDeviceMapped(*reg))
			return last = CUDA_ERROR_OUT_OF_MEMORY;
		hostPinnedMayBeDirty = true;
		*pdptr = makePtr(reg->arenaOff + delta);
		return last = CUDA_SUCCESS;
	}

	PxCUresult moduleLoadDataEx(CUmodule* module, const void* image, unsigned int numOptions, PxCUjit_option*, void**) PX_OVERRIDE PX_FINAL
	{
		if(!module) return last = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		lazyPipelines = (numOptions > 0u);
		manifestMap.clear();
		if(image)
		{
			wgslDir = static_cast<const char*>(image);
			std::string mtext;
			if(readTextFile(wgslDir + "/manifest.json", mtext))
				loadManifestJson(mtext, manifestMap);
		}
		*module = reinterpret_cast<CUmodule>(this);
		drainPrewarmEnvAndJs();
		return last = CUDA_SUCCESS;
	}

	bool preparePipelineSource(WebGpuKernelEntry& e)
	{
		if(e.pipelineReady)
			return true;
		if(e.pipelineFailed)
			return false;
		if(e.wgslPrepared)
			return true;
		if(e.wgsl.empty() && (e.wgslPath.empty() || !readTextFile(e.wgslPath, e.wgsl)))
		{
			e.pipelineFailed = true;
			return false;
		}
		if(e.slotCount == 0u && !parseWgslLayout(e.wgsl, e))
		{
			e.pipelineFailed = true;
			return false;
		}
		if(!device.supportsAtomicCas())
			lowerAtomicCasFallback(e.wgsl);
		const bool is1dFullWaves =
			(e.workgroup[0] >= 32u) && ((e.workgroup[0] % 32u) == 0u) &&
			(e.workgroup[1] == 1u) && (e.workgroup[2] == 1u);
		if(device.supportsNativeSubgroups() && is1dFullWaves)
			upgradeWgslForSubgroups(e.wgsl);
		else
		{
			stripSubgroupBuiltin(e.wgsl, e.workgroup);
			upgradeWorkgroupBarriersForDeviceCoherence(e.wgsl);
		}
		optimizeWgslArenaAccess(e.wgsl, device.supportsNativeSubgroups());
		e.wgslPrepared = true;
		if(const char* dumpDir = std::getenv("PXG_WGSL_DUMP"))
		{
			std::ofstream o(std::string(dumpDir) + "\\" + e.name + ".wgsl", std::ios::binary);
			o << e.wgsl;
		}
		return true;
	}

	bool ensureAtomicScratch()
	{
		if(atomicScratch.handle)
			return true;
		const uint32_t usage = gpudevice::WebGpuComputeDevice::eStorage
			| gpudevice::WebGpuComputeDevice::eCopySrc
			| gpudevice::WebGpuComputeDevice::eCopyDst;
		return device.createBuffer(atomicScratch, kAtomicScratchBytes, usage);
	}

	bool fillStorageSlots(const WebGpuKernelEntry& entry, gpudevice::WebGpuBufferBinding (&slots)[2])
	{
		for(uint32_t i = 0; i < 2u; ++i)
		{
			slots[i].buffer = &arena;
			slots[i].offset = 0;
			slots[i].range = arena.size;
		}
		if(entry.atomicSlot >= 0 && entry.atomicSlot < 2)
		{
			if(!ensureAtomicScratch())
				return false;
			slots[entry.atomicSlot].buffer = &atomicScratch;
			slots[entry.atomicSlot].offset = 0;
			slots[entry.atomicSlot].range = atomicScratch.size;
		}
		return true;
	}

	bool ensurePipeline(WebGpuKernelEntry& e)
	{
		if(e.pipelineReady)
			return true;
		if(!preparePipelineSource(e))
			return false;

		gpudevice::WebGpuKernelDesc desc;
		desc.entryName = e.name.c_str();
		desc.wgslCode = e.wgsl.c_str();
		desc.bindings = e.slots;
		desc.bindingCount = e.slotCount;
		const uint32_t uniformSize = e.uniformSize < 16u ? 16u : e.uniformSize;
		if(!device.createPipelineSet(&desc, 1, uniformSize, e.pipes))
		{
			e.pipelineFailed = true;
			return false;
		}
		gpudevice::WebGpuBufferBinding slots[2];
		if(!fillStorageSlots(e, slots))
		{
			device.destroyPipelineSet(e.pipes);
			e.pipelineFailed = true;
			return false;
		}
		const uint32_t slotCount = e.storageSlotCount <= 2u ? e.storageSlotCount : 2u;
		if(!device.updateBindGroups(e.pipes, uniformBuf, globalDimsBuf, slots, slotCount, nullptr, 0, 0))
		{
			device.destroyPipelineSet(e.pipes);
			e.pipelineFailed = true;
			return false;
		}
		e.bindGroupsReady = true;
		e.pipelineReady = true;
		e.wgsl.clear();
		return true;
	}

	WebGpuKernelEntry* loadKernel(const std::string& name, bool allowCompile = true)
	{
		auto it = kernels.find(name);
		if(it != kernels.end())
			return it->second;
		if(wgslDir.empty())
			return nullptr;

		// A native 32-lane subgroup can run a logical traversal independently.
		// Devices emulating shuffle and ballot retain the one-warp workgroup.
		if (!device.supportsNativeSubgroups() &&
			(name == "cloth_ogcMidphaseVTLaunchSubgroups" || name == "cloth_ogcMidphaseEELaunchSubgroups"))
			return nullptr;
		if (device.supportsNativeSubgroups() &&
			(name == "cloth_ogcMidphaseVTLaunch" || name == "cloth_ogcMidphaseEELaunch"))
		{
			const std::string variant = name + "Subgroups";
			if (manifestMap.find(variant) != manifestMap.end())
				return loadKernel(variant, allowCompile);
		}
		WebGpuKernelEntry* e = new WebGpuKernelEntry();
		e->name = name;

		auto mit = manifestMap.find(name);
		if(mit != manifestMap.end())
		{
			const WebGpuManifestEntry& me = mit->second;
			e->wgslPath = wgslDir + "/" + me.wgslFile;
			e->slotCount = me.slotCount;
			for(uint32_t i = 0; i < me.slotCount && i < 4u; ++i)
				e->slots[i] = me.slots[i];
			e->uniformSize = me.uniformSize;
			for(int i = 0; i < 3; ++i)
				e->workgroup[i] = me.workgroup[i];
			e->params = me.params;
			e->arenaBinding = me.arenaBinding;
			e->atomicBinding = me.atomicBinding;
			e->uniformBinding = me.uniformBinding;
			e->globalBinding = me.globalBinding;
			e->arenaSlot = me.arenaSlot;
			e->atomicSlot = me.atomicSlot;
			e->storageSlotCount = me.storageSlotCount;
			if(allowCompile && !lazyPipelines && !ensurePipeline(*e))
			{
				delete e;
				return nullptr;
			}
			kernels[name] = e;
			return e;
		}

		// Fallback discovery when manifest.json is absent or lacks the entry.
#if PX_WINDOWS_FAMILY
		std::string pattern = wgslDir + "\\*_" + name + ".wgsl";
		WIN32_FIND_DATAA fd;
		HANDLE h = FindFirstFileA(pattern.c_str(), &fd);
		if(h != INVALID_HANDLE_VALUE)
		{
			e->wgslPath = wgslDir + "\\" + fd.cFileName;
			FindClose(h);
		}
#endif
		if(e->wgslPath.empty() || !readTextFile(e->wgslPath, e->wgsl) || !parseWgslLayout(e->wgsl, *e))
		{
			delete e;
			return nullptr;
		}
		if(allowCompile && !lazyPipelines && !ensurePipeline(*e))
		{
			delete e;
			return nullptr;
		}
		kernels[name] = e;
		return e;
	}

	size_t prewarmKernels(const std::vector<std::string>& requestedNames)
	{
		if(requestedNames.empty() || wgslDir.empty())
			return 0;
		bool wantAll = false;
		for(const std::string& n : requestedNames)
		{
			if(n == "*" || n == "all")
			{
				wantAll = true;
				break;
			}
		}
		std::vector<std::string> resolvedNames;
		if(wantAll)
		{
			resolvedNames.reserve(manifestMap.size());
			for(const auto& kv : manifestMap)
				resolvedNames.push_back(kv.first);
		}
		else
		{
			resolvedNames = requestedNames;
		}

		std::vector<WebGpuKernelEntry*> batch;
		batch.reserve(resolvedNames.size());
		for(const std::string& name : resolvedNames)
		{
			if(name.empty())
				continue;
			WebGpuKernelEntry* e = loadKernel(name, false);
			if(!e || e->pipelineReady || e->pipelineFailed)
				continue;
			if(std::find(batch.begin(), batch.end(), e) != batch.end())
				continue;
			if(!preparePipelineSource(*e))
				continue;
			batch.push_back(e);
		}
		if(batch.empty())
			return 0;

		size_t compiled = 0;
		static constexpr size_t kPrewarmChunk = 64u;
		gpudevice::WebGpuBufferBinding slots[2];
		for(size_t base = 0; base < batch.size(); base += kPrewarmChunk)
		{
			const size_t n = PxMin<size_t>(kPrewarmChunk, batch.size() - base);
			std::vector<gpudevice::WebGpuKernelDesc> descs(n);
			std::vector<uint32_t> uniformSizes(n);
			std::vector<gpudevice::WebGpuPipelineSet> pipeOuts(n);
			for(size_t i = 0; i < n; ++i)
			{
				WebGpuKernelEntry* e = batch[base + i];
				descs[i].entryName = e->name.c_str();
				descs[i].wgslCode = e->wgsl.c_str();
				descs[i].bindings = e->slots;
				descs[i].bindingCount = e->slotCount;
				uniformSizes[i] = e->uniformSize < 16u ? 16u : e->uniformSize;
			}
			if(device.createPipelineSetsBatch(descs.data(), uniformSizes.data(), pipeOuts.data(), static_cast<uint32_t>(n)))
			{
				for(size_t i = 0; i < n; ++i)
				{
					WebGpuKernelEntry* e = batch[base + i];
					e->pipes = pipeOuts[i];
					if(!fillStorageSlots(*e, slots))
					{
						device.destroyPipelineSet(e->pipes);
						e->pipelineFailed = true;
						continue;
					}
					const uint32_t slotCount = e->storageSlotCount <= 2u ? e->storageSlotCount : 2u;
					if(!device.updateBindGroups(e->pipes, uniformBuf, globalDimsBuf, slots, slotCount, nullptr, 0, 0))
					{
						device.destroyPipelineSet(e->pipes);
						e->pipelineFailed = true;
						continue;
					}
					e->bindGroupsReady = true;
					e->pipelineReady = true;
					e->wgsl.clear();
					++compiled;
				}
			}
			else
			{
				for(size_t i = 0; i < n; ++i)
				{
					if(ensurePipeline(*batch[base + i]))
						++compiled;
				}
			}
		}
		return compiled;
	}

	void drainJsPrewarmQueue()
	{
#if PX_EMSCRIPTEN
		if(wgslDir.empty())
			return;
		std::vector<std::string> names;
		char buf[8192];
		while(pxWebGpuJsTakePrewarmChunk(buf, static_cast<int>(sizeof(buf))))
		{
			std::string cur;
			for(const char* p = buf; *p; ++p)
			{
				if(*p == '\n' || *p == '\r' || *p == ',')
				{
					if(!cur.empty())
					{
						names.push_back(cur);
						cur.clear();
					}
				}
				else if(!std::isspace(static_cast<unsigned char>(*p)))
				{
					cur.push_back(*p);
				}
			}
			if(!cur.empty())
				names.push_back(cur);
		}
		if(!names.empty())
			prewarmKernels(names);
#endif
	}

	void drainPrewarmEnvAndJs()
	{
		if(const char* envPrewarm = std::getenv("PXG_WEBGPU_PREWARM"))
		{
			if(envPrewarm[0] != '\0' && std::strcmp(envPrewarm, "0") != 0)
			{
				std::vector<std::string> names;
				if(std::strcmp(envPrewarm, "1") == 0 ||
					std::strcmp(envPrewarm, "all") == 0 ||
					std::strcmp(envPrewarm, "*") == 0)
				{
					names.push_back("*");
				}
				else
				{
					std::string cur;
					for(const char* p = envPrewarm; *p; ++p)
					{
						if(*p == ',' || *p == ';' || std::isspace(static_cast<unsigned char>(*p)))
						{
							if(!cur.empty())
							{
								names.push_back(cur);
								cur.clear();
							}
						}
						else
						{
							cur.push_back(*p);
						}
					}
					if(!cur.empty())
						names.push_back(cur);
				}
				prewarmKernels(names);
			}
		}
		drainJsPrewarmQueue();
	}

	PxCUresult moduleGetFunction(CUfunction* hfunc, CUmodule, const char* name) PX_OVERRIDE PX_FINAL
	{
		if(!hfunc || !name) return last = CUDA_ERROR_INVALID_VALUE;
		*hfunc = nullptr;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		WebGpuKernelEntry* e = loadKernel(name);
		if(!e)
			return last = CUDA_ERROR_NOT_FOUND;
		*hfunc = reinterpret_cast<CUfunction>(e);
		return last = CUDA_SUCCESS;
	}
	PxCUresult moduleGetGlobal(CUdeviceptr*, size_t*, CUmodule, const char*) PX_OVERRIDE PX_FINAL
	{
		return last = CUDA_ERROR_NOT_FOUND;
	}
	PxCUresult moduleUnload(CUmodule) PX_OVERRIDE PX_FINAL { return CUDA_SUCCESS; }

	PxCUresult streamCreate(CUstream* phStream, unsigned int) PX_OVERRIDE PX_FINAL
	{
		if(!phStream) return last = CUDA_ERROR_INVALID_VALUE;
		*phStream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(nextStream++));
		return last = CUDA_SUCCESS;
	}
	PxCUresult streamCreateWithPriority(CUstream* phStream, unsigned int flags, int) PX_OVERRIDE PX_FINAL
	{
		return streamCreate(phStream, flags);
	}
	bool syncUpToSeq(uint64_t targetSeq, bool fullContextSync)
	{
		if(!fullContextSync)
		{
			if(targetSeq <= completedSeq)
				return true;
			return syncArenaToPinnedHost();
		}
		if(!syncPinnedHostToArena())
			return false;
		if(targetSeq <= completedSeq && pendingDtoHList.empty() && !batchRecording && !gpuWroteSinceSync)
			return true;
		return syncArenaToPinnedHost();
	}

	PxCUresult streamFlush(CUstream) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		if(!launchSync)
			return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!syncPinnedHostToArena() || !flushBatchAsync())
			return last = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}
	PxCUresult streamQuery(CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		return streamSynchronize(hStream);
	}
	PxCUresult streamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent)
			return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		auto it = eventSeq.find(reinterpret_cast<uintptr_t>(hEvent));
		if(it != eventSeq.end())
		{
			if(hStream)
			{
				uint64_t& s = streamLastSeq[reinterpret_cast<uintptr_t>(hStream)];
				s = PxMax(s, it->second);
			}
			else
			{
				lastDefaultStreamSeq = PxMax(lastDefaultStreamSeq, it->second);
			}
		}
		return CUDA_SUCCESS;
	}
	PxCUresult streamWaitEvent(CUstream hStream, CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		return streamWaitEvent(hStream, hEvent, 0);
	}
	PxCUresult streamDestroy(CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		std::lock_guard<std::recursive_mutex> lock(mutex);
		streamLastSeq.erase(reinterpret_cast<uintptr_t>(hStream));
		return CUDA_SUCCESS;
	}
	PxCUresult streamSynchronize(CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(hasAnyPipelinedInFlight() && !drainPipelinedReadback(true, "streamSync"))
			return last = CUDA_ERROR_UNKNOWN;
		if(hStream)
		{
			auto it = streamLastSeq.find(reinterpret_cast<uintptr_t>(hStream));
			const uint64_t target = (it != streamLastSeq.end()) ? it->second : 0ull;
			if(!syncUpToSeq(target, false))
				return last = CUDA_ERROR_UNKNOWN;
			return CUDA_SUCCESS;
		}
		if(!syncUpToSeq(nextSeq - 1u, true))
			return last = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult streamSynchronizeSolverEnd(CUstream /*hStream*/) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!syncArenaToPinnedHostPipelined())
			return last = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult eventCreate(CUevent* phEvent, unsigned int) PX_OVERRIDE PX_FINAL
	{
		if(!phEvent) return last = CUDA_ERROR_INVALID_VALUE;
		*phEvent = reinterpret_cast<CUevent>(static_cast<uintptr_t>(nextEvent++));
		return last = CUDA_SUCCESS;
	}
	PxCUresult eventRecord(CUevent hEvent, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		uint64_t seq = 0;
		if(hStream)
		{
			auto it = streamLastSeq.find(reinterpret_cast<uintptr_t>(hStream));
			seq = (it != streamLastSeq.end()) ? it->second : 0ull;
		}
		else
		{
			seq = nextSeq - 1u;
		}
		eventSeq[reinterpret_cast<uintptr_t>(hEvent)] = seq;
		return CUDA_SUCCESS;
	}
	PxCUresult eventQuery(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		return eventSynchronize(hEvent);
	}
	PxCUresult eventSynchronize(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(hasAnyPipelinedInFlight() && !drainPipelinedReadback(true, "eventSync"))
			return last = CUDA_ERROR_UNKNOWN;
		auto it = eventSeq.find(reinterpret_cast<uintptr_t>(hEvent));
		const uint64_t target = (it != eventSeq.end()) ? it->second : 0ull;
		if(!syncUpToSeq(target, false))
			return last = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}
	PxCUresult eventDestroy(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		std::lock_guard<std::recursive_mutex> lock(mutex);
		eventSeq.erase(reinterpret_cast<uintptr_t>(hEvent));
		return CUDA_SUCCESS;
	}

	bool ensureStaging(size_t bytes)
	{
		const size_t need = alignUp(PxMax<size_t>(bytes, 4u), 256u);
		if(need <= stagingBytes && staging.handle)
			return true;
		if(!flushBatchAsync() || !device.waitIdle())
			return false;
		if(staging.handle)
			device.destroyBuffer(staging);
		const uint32_t stageUsage = gpudevice::WebGpuComputeDevice::eCopyDst
			| gpudevice::WebGpuComputeDevice::eMapRead;
		if(!device.createBuffer(staging, need, stageUsage))
			return false;
		stagingBytes = staging.size;
		return true;
	}

	bool ensureCopyScratch(size_t bytes)
	{
		const size_t need = alignUp(PxMax<size_t>(bytes, 4u), 256u);
		if(need <= copyScratchBytes && copyScratchBuf.handle)
			return true;
		if(!flushBatchAsync() || !device.waitIdle())
			return false;
		if(copyScratchBuf.handle)
			device.destroyBuffer(copyScratchBuf);
		const uint32_t copyUsage = gpudevice::WebGpuComputeDevice::eCopySrc
			| gpudevice::WebGpuComputeDevice::eCopyDst;
		if(!device.createBuffer(copyScratchBuf, need, copyUsage))
			return false;
		copyScratchBytes = copyScratchBuf.size;
		return true;
	}

	bool ensurePendingDtoHBuf(size_t bytes)
	{
		const size_t alignedNeed = alignUp(PxMax<size_t>(bytes, 4u), 256u);
		if(alignedNeed <= pendingDtoHBufBytes && pendingDtoHBuf.handle)
			return true;
		if(alignedNeed > kMaxPendingDtoHBufBytes)
			return false;
		if(pendingDtoHCursor > 0u)
		{
			if(!syncArenaToPinnedHost())
				return false;
		}
		else if(!flushBatchAsync() || !device.waitIdle())
		{
			return false;
		}
		if(pendingDtoHBuf.handle)
			device.destroyBuffer(pendingDtoHBuf);
		const size_t targetSize = PxMin<size_t>(
			kMaxPendingDtoHBufBytes,
			PxMax<size_t>(alignedNeed, pendingDtoHBufBytes ? pendingDtoHBufBytes * 2u : kPendingDtoHBufBytes));
		const uint32_t xferUsage = gpudevice::WebGpuComputeDevice::eCopySrc
			| gpudevice::WebGpuComputeDevice::eCopyDst;
		if(!device.createBuffer(pendingDtoHBuf, targetSize, xferUsage))
		{
			pendingDtoHBufBytes = 0;
			return false;
		}
		pendingDtoHBufBytes = pendingDtoHBuf.size;
		return true;
	}

	bool mirrorCpuWriteToPinned(size_t off, const void* src, size_t bytes)
	{
		const size_t endOff = off + bytes;
		const uint8_t* srcBytes = static_cast<const uint8_t*>(src);
		for(auto& kv : pinnedByHost)
		{
			PinnedRegion& r = kv.second;
			if(!r.deviceMapped)
				continue;
			const size_t regEnd = r.arenaOff + r.bytes;
			if(off >= regEnd || endOff <= r.arenaOff)
				continue;
			const size_t lo = PxMax(off, r.arenaOff);
			const size_t hi = PxMin(endOff, regEnd);
			const size_t delta = lo - r.arenaOff;
			const size_t len = hi - lo;
			if(r.hasActiveHint && delta + len > r.activeBytes)
			{
				r.activeBytes = PxMin<size_t>(r.bytes, alignUp(delta + len, kActiveGranularity));
				pinnedMetaDirty = true;
			}
			if(r.gpuToCpuOnly)
			{
				// GPU-timeline write to a gpuToCpuOnly mapped region: leave hostPtr and
				// pinnedShadowBuf untouched so pxgDiffPinned delivers this write to host
				// in strict frame order without desyncing an in-flight pipelined slot.
				gpuWroteSinceSync = true;
				continue;
			}
			std::memcpy(r.hostPtr + delta, srcBytes + (lo - off), len);
			std::memcpy(r.shadowPtr + delta, srcBytes + (lo - off), len);
			const size_t wLo = alignDown(delta, 4u);
			const size_t wHi = alignUp(delta + len, 4u);
			if(pinnedShadowBuf.handle &&
				!enqueueUploadCopy(pinnedShadowBuf, r.shadowOff + wLo, r.shadowPtr + wLo, wHi - wLo))
				return false;
			if(hasAnyPipelinedInFlight())
			{
				for(size_t w = (wLo >> 2); w < (wHi >> 2); ++w)
					cpuWrittenWhilePipelined.push_back({&r, static_cast<uint32_t>(w)});
			}
		}
		return true;
	}

	bool copyHtoD(CUdeviceptr dst, const void* src, size_t bytes)
	{
		if(!isWebGpuPtr(dst) || !src) return false;
		if(!bytes) return true;
		const size_t off = ptrOffset(dst);
		const bool ov = overlapsPinned(off, bytes);
		if(ov && ((off & 3u) != 0u || (bytes & 3u) != 0u) && gpuWroteSinceSync)
		{
			if(!syncArenaToPinnedHost())
				return false;
		}
		if(!rawWriteArena(off, src, bytes))
			return false;
		if(ov && !mirrorCpuWriteToPinned(off, src, bytes))
			return false;
		return true;
	}
	bool copyDtoH(void* dst, CUdeviceptr src, size_t bytes)
	{
		if(!isWebGpuPtr(src) || !dst) return false;
		if(!bytes) return true;
		if(!syncPinnedHostToArena())
			return false;
		if(!pendingDtoHList.empty() && !syncArenaToPinnedHost())
			return false;
		if(!rawReadArena(ptrOffset(src), dst, bytes))
			return false;
		PinnedRegion* dstReg = nullptr;
		size_t delta = 0;
		if(resolvePinnedHost(dst, dstReg, delta) && dstReg->deviceMapped && dstReg->shadowPtr)
		{
			if(!rawWriteArena(dstReg->arenaOff + delta, dst, bytes))
				return false;
			std::memcpy(dstReg->shadowPtr + delta, dst, bytes);
			if(dstReg->hasActiveHint && delta + bytes > dstReg->activeBytes)
			{
				dstReg->activeBytes = PxMin<size_t>(dstReg->bytes, alignUp(delta + bytes, kActiveGranularity));
				pinnedMetaDirty = true;
			}
			const size_t wLo = alignDown(delta, 4u);
			const size_t wHi = alignUp(delta + bytes, 4u);
			if(pinnedShadowBuf.handle &&
				!enqueueUploadCopy(pinnedShadowBuf, dstReg->shadowOff + wLo, dstReg->shadowPtr + wLo, wHi - wLo))
				return false;
		}
		return true;
	}

	PxCUresult memcpyHtoD(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		if(ByteCount == 0) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!copyHtoD(dstDevice, srcHost, ByteCount))
			return last = CUDA_ERROR_INVALID_VALUE;
		recordStreamSeq(nullptr);
		return last = CUDA_SUCCESS;
	}
	PxCUresult memcpyHtoDAsync(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		if(ByteCount == 0) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!copyHtoD(dstDevice, srcHost, ByteCount))
			return last = CUDA_ERROR_INVALID_VALUE;
		recordStreamSeq(hStream);
		return last = CUDA_SUCCESS;
	}
	PxCUresult memcpyDtoH(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		if(ByteCount == 0) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!copyDtoH(dstHost, srcDevice, ByteCount))
			return last = CUDA_ERROR_INVALID_VALUE;
		return last = CUDA_SUCCESS;
	}
	PxCUresult memcpyDtoHAsync(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		if(ByteCount == 0) return CUDA_SUCCESS;
		if(!isWebGpuPtr(srcDevice) || !dstHost)
			return last = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!syncPinnedHostToArena())
			return last = CUDA_ERROR_UNKNOWN;

		const size_t srcOff = ptrOffset(srcDevice);
		if(srcOff + ByteCount > arenaBytes)
			return last = CUDA_ERROR_INVALID_VALUE;

		PinnedRegion* dstReg = nullptr;
		size_t delta = 0;
		if(resolvePinnedHost(dstHost, dstReg, delta) && delta + ByteCount <= dstReg->bytes)
		{
			if(dstReg->deviceMapped &&
				((srcOff | (dstReg->arenaOff + delta) | ByteCount) & 3u) == 0u &&
				ensureCopyScratch(ByteCount))
			{
				if(!ensureBatchRecording())
					return last = CUDA_ERROR_UNKNOWN;
				device.endComputePass();
				device.cmdCopyBuffer(arena, srcOff, copyScratchBuf, 0, ByteCount);
				device.cmdCopyBuffer(copyScratchBuf, 0, arena, dstReg->arenaOff + delta, ByteCount);
				if(dstReg->hasActiveHint && delta + ByteCount > dstReg->activeBytes)
				{
					dstReg->activeBytes = PxMin<size_t>(
						dstReg->bytes, alignUp(delta + ByteCount, kActiveGranularity));
					pinnedMetaDirty = true;
				}
				gpuWroteSinceSync = true;
				recordStreamSeq(hStream);
				return last = CUDA_SUCCESS;
			}

			const size_t srcAligned = alignDown(srcOff, 4u);
			const size_t headPad = srcOff - srcAligned;
			const size_t copyBytes = alignUp(headPad + ByteCount, 4u);
			if(copyBytes <= kMaxPendingDtoHBufBytes && srcAligned + copyBytes <= arenaBytes)
			{
				size_t dstBufOff = alignUp(pendingDtoHCursor, 4u);
				if(dstBufOff + copyBytes > pendingDtoHBufBytes)
				{
					if(!pendingDtoHList.empty())
					{
						if(!syncArenaToPinnedHost())
							return last = CUDA_ERROR_UNKNOWN;
						dstBufOff = alignUp(pendingDtoHCursor, 4u);
					}
					if(dstBufOff + copyBytes > pendingDtoHBufBytes)
						ensurePendingDtoHBuf(dstBufOff + copyBytes);
				}
				if(dstBufOff + copyBytes <= pendingDtoHBufBytes)
				{
					if(!ensureBatchRecording())
						return last = CUDA_ERROR_UNKNOWN;
					device.endComputePass();
					device.cmdCopyBuffer(arena, srcAligned, pendingDtoHBuf, dstBufOff, copyBytes);
					PendingDtoHCopy item;
					item.srcOff = dstBufOff;
					item.dstHostPtr = dstReg->hostPtr;
					item.region = dstReg;
					item.delta = delta;
					item.bytes = ByteCount;
					item.headPad = headPad;
					pendingDtoHList.push_back(item);
					pendingDtoHCursor = dstBufOff + copyBytes;
					recordStreamSeq(hStream);
					return last = CUDA_SUCCESS;
				}
			}
		}

		if(!copyDtoH(dstHost, srcDevice, ByteCount))
			return last = CUDA_ERROR_INVALID_VALUE;
		return last = CUDA_SUCCESS;
	}
	PxCUresult memcpyDtoDImpl(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream)
	{
		if(abortMode) return last;
		if(ByteCount == 0) return CUDA_SUCCESS;
		if(!isWebGpuPtr(dstDevice) || !isWebGpuPtr(srcDevice))
			return last = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!syncPinnedHostToArena())
			return last = CUDA_ERROR_UNKNOWN;
		const size_t srcOff = ptrOffset(srcDevice);
		const size_t dstOff = ptrOffset(dstDevice);
		if((srcOff & 3u) == 0u && (dstOff & 3u) == 0u && (ByteCount & 3u) == 0u &&
			!overlapsNonGpuToCpuPinned(dstOff, ByteCount) && ensureCopyScratch(ByteCount))
		{
			if(!ensureBatchRecording())
				return last = CUDA_ERROR_UNKNOWN;
			device.endComputePass();
			device.cmdCopyBuffer(arena, srcOff, copyScratchBuf, 0, ByteCount);
			device.cmdCopyBuffer(copyScratchBuf, 0, arena, dstOff, ByteCount);
			gpuWroteSinceSync = true;
			recordStreamSeq(hStream);
			return last = CUDA_SUCCESS;
		}
		std::vector<uint8_t> tmp(ByteCount);
		if(!rawReadArena(srcOff, tmp.data(), ByteCount) || !rawWriteArena(dstOff, tmp.data(), ByteCount))
			return last = CUDA_ERROR_UNKNOWN;
		if(overlapsPinned(dstOff, ByteCount))
		{
			if(!mirrorCpuWriteToPinned(dstOff, tmp.data(), ByteCount))
				return last = CUDA_ERROR_UNKNOWN;
		}
		recordStreamSeq(hStream);
		return last = CUDA_SUCCESS;
	}
	PxCUresult memcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		return memcpyDtoDImpl(dstDevice, srcDevice, ByteCount, nullptr);
	}
	PxCUresult memcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		return memcpyDtoDImpl(dstDevice, srcDevice, ByteCount, hStream);
	}
	PxCUresult memcpyPeerAsync(CUdeviceptr dstDevice, CUcontext, CUdeviceptr srcDevice, CUcontext, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		return memcpyDtoDAsync(dstDevice, srcDevice, ByteCount, hStream);
	}

	bool tryFastZeroClear(CUdeviceptr dstDevice, size_t bytes, CUstream hStream)
	{
		if(!isWebGpuPtr(dstDevice) || bytes == 0)
			return false;
		const size_t off = ptrOffset(dstDevice);
		if(off + bytes > arenaBytes || ((off | bytes) & 3u) != 0u || overlapsNonGpuToCpuPinned(off, bytes))
			return false;
		if(!syncPinnedHostToArena() || !ensureBatchRecording())
			return false;
		device.endComputePass();
		device.cmdClearBuffer(arena, off, bytes);
		gpuWroteSinceSync = true;
		recordStreamSeq(hStream);
		return true;
	}

	PxCUresult memsetD8Impl(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream)
	{
		if(abortMode) return last;
		if(N == 0) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(uc == 0u && tryFastZeroClear(dstDevice, N, hStream))
			return last = CUDA_SUCCESS;
		if(fillScratch.size() < N)
			fillScratch.resize(N);
		std::memset(fillScratch.data(), uc, N);
		if(!copyHtoD(dstDevice, fillScratch.data(), N))
			return last = CUDA_ERROR_INVALID_VALUE;
		recordStreamSeq(hStream);
		return last = CUDA_SUCCESS;
	}
	PxCUresult memsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) PX_OVERRIDE PX_FINAL
	{
		return memsetD8Impl(dstDevice, uc, N, nullptr);
	}
	PxCUresult memsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		return memsetD8Impl(dstDevice, uc, N, hStream);
	}
	PxCUresult memsetD32Impl(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream)
	{
		if(abortMode) return last;
		if(N == 0) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		const size_t bytes = N * 4u;
		if(ui == 0u && tryFastZeroClear(dstDevice, bytes, hStream))
			return last = CUDA_SUCCESS;
		if(ui != 0u && tryFastFillU32(dstDevice, ui, N, hStream))
			return last = CUDA_SUCCESS;
		if(fillScratch.size() < bytes)
			fillScratch.resize(bytes);
		uint32_t* p = reinterpret_cast<uint32_t*>(fillScratch.data());
		for(size_t i = 0; i < N; ++i)
			p[i] = ui;
		if(!copyHtoD(dstDevice, fillScratch.data(), bytes))
			return last = CUDA_ERROR_INVALID_VALUE;
		recordStreamSeq(hStream);
		return last = CUDA_SUCCESS;
	}
	PxCUresult memsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) PX_OVERRIDE PX_FINAL
	{
		return memsetD32Impl(dstDevice, ui, N, nullptr);
	}
	PxCUresult memsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		return memsetD32Impl(dstDevice, ui, N, hStream);
	}
	PxCUresult memsetD16(CUdeviceptr dstDevice, unsigned short uh, size_t N) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		if(N == 0) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		const size_t bytes = N * 2u;
		if(uh == 0u && tryFastZeroClear(dstDevice, bytes, nullptr))
			return last = CUDA_SUCCESS;
		if(fillScratch.size() < bytes)
			fillScratch.resize(bytes);
		uint16_t* p = reinterpret_cast<uint16_t*>(fillScratch.data());
		for(size_t i = 0; i < N; ++i)
			p[i] = uh;
		if(!copyHtoD(dstDevice, fillScratch.data(), bytes))
			return last = CUDA_ERROR_INVALID_VALUE;
		recordStreamSeq(nullptr);
		return last = CUDA_SUCCESS;
	}

	// Pack the host parameters into the std140 uniform block, bind the arena, and
	// dispatch. Parameter order and byte offsets come from manifest.json / WGSL.
	PxCUresult dispatch(WebGpuKernelEntry* e, uint32_t gridDimX, uint32_t gridDimY,
		uint32_t gridDimZ, uint32_t blockDimX, uint32_t blockDimY, uint32_t blockDimZ,
		CUstream hStream, const PxCudaKernelParam* typedParams, size_t typedCount, void** rawParams,
		const char* file, int line, CUdeviceptr indirectArgsPtr = 0)
	{
		const bool isIndirect = (indirectArgsPtr != 0);
		if(!isIndirect && (!gridDimX || !gridDimY || !gridDimZ))
			return CUDA_SUCCESS;
		if(!e)
		{
			std::fprintf(stderr, "[PXG_WEBGPU_ERR] launchKernel(NULL) at %s:%d grid=(%u,%u,%u)\n",
				file ? file : "?", line, gridDimX, gridDimY, gridDimZ);
			std::fflush(stderr);
			abortMode = true;
			return last = CUDA_ERROR_NOT_FOUND;
		}
		std::lock_guard<std::recursive_mutex> lock(mutex);
		size_t indArenaOff = 0u;
		if(isIndirect)
		{
			if(!isWebGpuPtr(indirectArgsPtr))
				return last = CUDA_ERROR_INVALID_VALUE;
			indArenaOff = ptrOffset(indirectArgsPtr);
			if((indArenaOff & 3u) != 0u || indArenaOff + 12u > arenaBytes)
				return last = CUDA_ERROR_INVALID_VALUE;
		}
		drainJsPrewarmQueue();
		if(!ensurePipeline(*e))
		{
			std::fprintf(stderr, "[PXG_WEBGPU_ERR] pipeline creation failed for '%s' at %s:%d\n",
				e->name.c_str(), file ? file : "?", line);
			std::fflush(stderr);
			abortMode = true;
			return last = CUDA_ERROR_UNKNOWN;
		}
		if(!syncPinnedHostToArena())
			return last = CUDA_ERROR_UNKNOWN;

		uint8_t packed[512] = {};
		const size_t uniformBytes = e->uniformSize < sizeof(packed) ? e->uniformSize : sizeof(packed);
		const uint32_t effBx = blockDimX ? blockDimX : e->workgroup[0];
		const uint32_t effBy = blockDimY ? blockDimY : e->workgroup[1];
		const uint32_t effBz = blockDimZ ? blockDimZ : e->workgroup[2];

		for(const WebGpuParamDesc& p : e->params)
		{
			if(p.offset >= uniformBytes)
				continue;
			switch(p.kind)
			{
			case WebGpuParamKind::eBlockDimX:
			{
				if(p.offset + 4u <= uniformBytes)
					std::memcpy(packed + p.offset, &effBx, 4u);
				break;
			}
			case WebGpuParamKind::eBlockDimY:
			{
				if(p.offset + 4u <= uniformBytes)
					std::memcpy(packed + p.offset, &effBy, 4u);
				break;
			}
			case WebGpuParamKind::eGridDimX:
			{
				if(p.offset + 4u <= uniformBytes)
					std::memcpy(packed + p.offset, &gridDimX, 4u);
				break;
			}
			case WebGpuParamKind::eGroupDim3:
			{
				if(p.offset + 12u <= uniformBytes)
				{
					const uint32_t v[3] = {effBx, effBy, effBz};
					std::memcpy(packed + p.offset, v, 12u);
				}
				break;
			}
			case WebGpuParamKind::eUser:
			default:
			{
				if(typedParams && p.userIndex >= typedCount)
					return last = CUDA_ERROR_INVALID_VALUE;
				const void* src = typedParams
					? typedParams[p.userIndex].data
					: (rawParams ? rawParams[p.userIndex] : nullptr);
				if(!src)
					return last = CUDA_ERROR_INVALID_VALUE;
				if(p.isBool)
				{
					const size_t hsz = typedParams ? typedParams[p.userIndex].size : 1u;
					uint32_t bval = 0u;
					if(hsz >= 4u)
						bval = (*static_cast<const uint32_t*>(src) != 0u) ? 1u : 0u;
					else
						bval = (*static_cast<const uint8_t*>(src) != 0u) ? 1u : 0u;
					if(p.offset + 4u <= uniformBytes)
						std::memcpy(packed + p.offset, &bval, 4u);
				}
				else
				{
					const size_t maxCopy = (p.offset < uniformBytes) ? (uniformBytes - p.offset) : 0u;
					size_t csz = typedParams
						? PxMin<size_t>(typedParams[p.userIndex].size, p.size)
						: static_cast<size_t>(p.size);
					csz = PxMin<size_t>(csz, maxCopy);
					if(csz)
						std::memcpy(packed + p.offset, src, csz);
				}
				break;
			}
			}
		}

		// pxgGridDimX()/pxgBlockDimX() read this block; the host is the only
		// source of the launch geometry on WebGPU.
		const bool globalChanged = (e->globalBinding >= 0 &&
			(gridDimX != cachedGlobalDims[0] || effBx != cachedGlobalDims[1]));
		const uint32_t maxDispatchesPerBatch =
			device.isIntegrated() ? kMaxDispatchesPerBatch : kUniformRingSlots;
		if(batchRecording &&
			(batchSlot >= maxDispatchesPerBatch || batchSlot >= kUniformRingSlots ||
				(globalChanged && globalBatchSlot >= kUniformRingSlots)))
		{
			if(!flushBatchAsync() || !device.waitIdle())
			{
				abortMode = true;
				return last = CUDA_ERROR_UNKNOWN;
			}
		}
		const bool needNewGlobal = (e->globalBinding >= 0 &&
			(gridDimX != cachedGlobalDims[0] || effBx != cachedGlobalDims[1]));
		if(needNewGlobal)
		{
			currentGlobalDynOff = globalBatchSlot * kGlobalSlotStride;
			++globalBatchSlot;
			uint32_t dims[4] = {gridDimX, effBx, 0u, 0u};
			std::memcpy(globalDimsHostStaging.data() + currentGlobalDynOff, dims, sizeof(dims));
			cachedGlobalDims[0] = gridDimX;
			cachedGlobalDims[1] = effBx;
		}

		if(!e->bindGroupsReady)
		{
			gpudevice::WebGpuBufferBinding slots[2];
			if(!fillStorageSlots(*e, slots))
				return last = CUDA_ERROR_OUT_OF_MEMORY;
			const uint32_t slotCount = e->storageSlotCount <= 2u ? e->storageSlotCount : 2u;
			if(!device.updateBindGroups(e->pipes, uniformBuf, globalDimsBuf, slots, slotCount,
				nullptr, 0, 0))
				return last = CUDA_ERROR_UNKNOWN;
			e->bindGroupsReady = true;
		}

		struct AtomicMirrorPair { uint32_t slot; uint32_t arenaOff; uint32_t bytes; };
		AtomicMirrorPair atomicMirrors[4] = {};
		uint32_t atomicMirrorCount = 0u;
		if(e->atomicSlot >= 0)
		{
			auto readUserParamU32 = [&](uint32_t userIdx, uint32_t byteOff, uint32_t& outVal) -> bool {
				if(typedParams && userIdx >= typedCount)
					return false;
				const void* src = typedParams
					? typedParams[userIdx].data
					: (rawParams ? rawParams[userIdx] : nullptr);
				if(!src)
					return false;
				if(typedParams && byteOff + 4u > typedParams[userIdx].size)
					return false;
				std::memcpy(&outVal, static_cast<const uint8_t*>(src) + byteOff, 4u);
				return true;
			};
			auto addSpanMirror = [&](uint32_t slot, uint32_t userIdx, uint32_t byteOff, uint32_t arenaAdd, uint32_t copyBytes) -> bool {
				uint32_t off = 0u;
				if(!readUserParamU32(userIdx, byteOff, off))
					return false;
				const uint64_t dstOff = uint64_t(off) + uint64_t(arenaAdd);
				if((dstOff & 3u) != 0u || dstOff + copyBytes > arena.size)
					return false;
				atomicMirrors[atomicMirrorCount++] = {slot, static_cast<uint32_t>(dstOff), copyBytes};
				return true;
			};
			auto addMirror = [&](uint32_t slot, uint32_t userIdx, uint32_t byteOff) -> bool {
				return addSpanMirror(slot, userIdx, byteOff, 0u, 4u);
			};
			bool okMirrors = false;
			if(e->name == "cloth_selfCollisionMidphaseVTLaunch" || e->name == "cloth_selfCollisionMidphaseEELaunch")
				okMirrors = addMirror(0u, 8u, 0u);
			else if(e->name == "cloth_differentClothCollisionVTLaunch" || e->name == "cloth_differentClothCollisionEELaunch")
				okMirrors = addMirror(0u, 11u, 0u);
			else if(e->name == "cloth_midphaseGeneratePairsLaunch")
				okMirrors = addMirror(0u, 9u, 0u);
			else if(e->name == "cloth_SphereContactGenLaunch")
				okMirrors = addMirror(0u, 14u, 32u) && addMirror(1u, 13u, 0u);
			else if(e->name == "cloth_planeVertContactGenLaunch" ||
				e->name == "cloth_SphereVertexContactGenLaunch")
				okMirrors = addMirror(0u, 10u, 32u);
			else if(e->name == "sb_sbMidphaseGeneratePairsLaunch")
				okMirrors = addMirror(0u, 7u, 40u);
			else if(e->name == "sb_selfCollisionMidphaseGeneratePairsLaunch")
				okMirrors = addMirror(0u, 3u, 40u);
			else if(e->name == "ps_primitivesCollisionLaunch")
				okMirrors = addMirror(0u, 14u, 8u);
			else if(e->name == "boxBoxNphase_Kernel")
				okMirrors = addSpanMirror(0u, 9u, 0u, 0u, 16u);
			else if(e->name == "convexPlaneNphase_Kernel")
				okMirrors = addSpanMirror(0u, 10u, 0u, 0u, 16u);
			else if(e->name == "constraintContactBlockPrePrepLaunch")
				okMirrors = addSpanMirror(0u, 0u, 0u, 260u, 12u);
			else if(e->name == "cloth_ogcCompilePairsLaunch")
				okMirrors = addSpanMirror(0u, 6u, 0u, 0u, 8u);
			else if(e->name == "cloth_ogcCheckDirtyLaunch")
				okMirrors = addSpanMirror(0u, 6u, 0u, 0u, 8u);
			else if(e->name == "cloth_ogcInvalidateDirtyPairsLaunch")
				okMirrors = addSpanMirror(0u, 0u, 0u, 24u, 4u);
			else if(e->name == "cloth_ogcCollectDirtyTrisLaunch")
				okMirrors = addSpanMirror(0u, 4u, 0u, 16u, 4u);
			else if(e->name == "cloth_ogcDirtyMidphaseVTLaunch")
				okMirrors = addMirror(0u, 9u, 0u);
			else if(e->name == "cloth_ogcDirtyMidphaseTriLaunch")
				okMirrors = addMirror(0u, 10u, 0u) && addMirror(1u, 12u, 0u);
			else if(e->name == "cloth_ogcFilterActivePairsLaunch")
				okMirrors = true; // Publishes its own counts from scratch slots 8 and 9.
			else if(e->name == "cloth_ogcFindEscapedLeavesLaunch")
				okMirrors = addMirror(0u, 7u, 0u);
			else if(e->name == "cloth_ogcSelfMidphaseLeafLaunch")
				okMirrors = addSpanMirror(0u, 4u, 0u, 0u, 8u);
			else if(e->name == "cloth_ogcMidphaseVTLaunch" || e->name == "cloth_ogcMidphaseEELaunch" ||
				e->name == "cloth_ogcMidphaseVTLaunchSubgroups" || e->name == "cloth_ogcMidphaseEELaunchSubgroups")
				okMirrors = addMirror(0u, 3u, 0u);
			else if(e->name == "ps_diffuseParticleCompact" ||
				e->name == "ps_diffuseParticleCreate" ||
				e->name == "ps_diffuseParticleCopy" ||
				e->name == "ps_preDiffuseIntegrateLaunch" ||
				e->name == "ps_primitivesDiffuseCollisionLaunch" ||
				e->name == "ps_convexDiffuseCollisionLaunch" ||
				e->name == "ps_meshCollisonLaunch" ||
				e->name == "ps_sdfMeshCollisonLaunch" ||
				e->name == "ps_heightfieldCollisonLaunch" ||
				e->name == "ps_diffuseParticleOneWayCollision")
				okMirrors = true;
			else
			{
				std::fprintf(stderr, "[PXG_WEBGPU_ERR] unregistered gPxgArenaAtomic kernel '%s'\n", e->name.c_str());
				std::fflush(stderr);
				abortMode = true;
				return last = CUDA_ERROR_INVALID_VALUE;
			}
			if(!okMirrors)
			{
				std::fprintf(stderr, "[PXG_WEBGPU_ERR] invalid gPxgArenaAtomic param for '%s'\n", e->name.c_str());
				std::fflush(stderr);
				abortMode = true;
				return last = CUDA_ERROR_INVALID_VALUE;
			}
		}

		const uint32_t dynOff = batchSlot * kUniformSlotStride;
		const size_t copyUniBytes = uniformBytes ? uniformBytes : 4u;
		std::memcpy(uniformHostStaging.data() + dynOff, packed, copyUniBytes);

		if(std::getenv("PHYSX_AVBD_WEBGPU_TRACE"))
		{
			std::fprintf(stderr, "[AVBD_WEBGPU_DISPATCH] %s grid=(%u,%u,%u) block=(%u,%u,%u)\n",
				e->name.c_str(), gridDimX, gridDimY, gridDimZ, effBx, effBy, effBz);
			std::fflush(stderr);
		}

		if(!ensureBatchRecording())
			return last = CUDA_ERROR_UNKNOWN;
		size_t indBufOff = 0u;
		if(isIndirect)
		{
			if(stagedIndirectBytes >= 12u &&
				indArenaOff >= stagedIndirectArenaOff &&
				indArenaOff + 12u <= stagedIndirectArenaOff + stagedIndirectBytes)
			{
				indBufOff = stagedIndirectDstOff + (indArenaOff - stagedIndirectArenaOff);
			}
			else
			{
				if(indirectStageCursor + 16u > kIndirectStageBytes)
				{
					if(!flushBatchAsync() || !device.waitIdle() || !ensureBatchRecording())
					{
						abortMode = true;
						return last = CUDA_ERROR_UNKNOWN;
					}
				}
				indBufOff = indirectStageCursor;
				indirectStageCursor += 16u;
				device.cmdCopyBuffer(arena, indArenaOff, indirectStageBuf, indBufOff, 12u);
			}
		}
		if(atomicMirrorCount > 0u && !ensureAtomicScratch())
			return last = CUDA_ERROR_OUT_OF_MEMORY;
		for(uint32_t mi = 0; mi < atomicMirrorCount; ++mi)
			device.cmdCopyBuffer(arena, atomicMirrors[mi].arenaOff, atomicScratch, size_t(atomicMirrors[mi].slot) * 4u, atomicMirrors[mi].bytes);
		if(!device.beginComputePass())
			return last = CUDA_ERROR_UNKNOWN;
		if(isIndirect)
			device.cmdDispatchIndirect(e->pipes, 0, indirectStageBuf, static_cast<uint64_t>(indBufOff), dynOff, currentGlobalDynOff);
		else
			device.cmdDispatch(e->pipes, 0, gridDimX, gridDimY, gridDimZ, dynOff, currentGlobalDynOff);
		for(uint32_t mi = 0; mi < atomicMirrorCount; ++mi)
			device.cmdCopyBuffer(atomicScratch, size_t(atomicMirrors[mi].slot) * 4u, arena, atomicMirrors[mi].arenaOff, atomicMirrors[mi].bytes);
		++batchSlot;
		gpuWroteSinceSync = true;
		recordStreamSeq(hStream);

		if(launchSync || std::getenv("PHYSX_AVBD_WEBGPU_TRACE"))
		{
			if(!flushBatchAsync() || !device.waitIdle())
			{
				std::fprintf(stderr,
					"[PXG_WEBGPU_ERR] submitAndWait failed for '%s' grid=(%u,%u,%u) block=(%u,%u,%u) at %s:%d\n",
					e->name.c_str(), gridDimX, gridDimY, gridDimZ, effBx, effBy, effBz,
					file ? file : "?", line);
				std::fflush(stderr);
				abortMode = true;
				return last = CUDA_ERROR_UNKNOWN;
			}
		}
		return last = CUDA_SUCCESS;
	}

	PxCUresult launchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
		unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
		unsigned int, CUstream hStream, PxCudaKernelParam* kernelParams, size_t kernelParamsSizeInBytes,
		void**, const char* file, int line) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		const size_t count = kernelParamsSizeInBytes / sizeof(PxCudaKernelParam);
		return dispatch(reinterpret_cast<WebGpuKernelEntry*>(f), gridDimX, gridDimY, gridDimZ,
			blockDimX, blockDimY, blockDimZ, hStream, kernelParams, count, nullptr, file, line);
	}

	PxCUresult launchKernel(CUfunction f, PxU32 gridDimX, PxU32 gridDimY, PxU32 gridDimZ,
		PxU32 blockDimX, PxU32 blockDimY, PxU32 blockDimZ, PxU32, CUstream hStream, void** kernelParams,
		void**, const char* file, int line) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		return dispatch(reinterpret_cast<WebGpuKernelEntry*>(f), gridDimX, gridDimY, gridDimZ,
			blockDimX, blockDimY, blockDimZ, hStream, nullptr, 0, kernelParams, file, line);
	}

	bool supportsIndirectDispatch() const PX_OVERRIDE PX_FINAL { return indirectStageBuf.handle != 0; }

	PxCUresult stageIndirectDispatchArgs(CUdeviceptr argsDevicePtr, size_t bytes, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		if(!argsDevicePtr || bytes == 0u) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mutex);
		if(!isWebGpuPtr(argsDevicePtr))
			return last = CUDA_ERROR_INVALID_VALUE;
		const size_t arenaOff = ptrOffset(argsDevicePtr);
		const size_t alignedBytes = (bytes + 15u) & ~size_t(15u);
		if((arenaOff & 3u) != 0u || arenaOff + bytes > arenaBytes || alignedBytes > kIndirectStageBytes)
			return last = CUDA_ERROR_INVALID_VALUE;
		if(!syncPinnedHostToArena())
			return last = CUDA_ERROR_UNKNOWN;
		if(batchRecording && indirectStageCursor + alignedBytes > kIndirectStageBytes)
		{
			if(!flushBatchAsync() || !device.waitIdle())
			{
				abortMode = true;
				return last = CUDA_ERROR_UNKNOWN;
			}
		}
		if(!ensureBatchRecording())
			return last = CUDA_ERROR_UNKNOWN;
		const size_t copyBytes = (bytes + 3u) & ~size_t(3u);
		const size_t dstOff = indirectStageCursor;
		device.cmdCopyBuffer(arena, arenaOff, indirectStageBuf, dstOff, copyBytes);
		stagedIndirectArenaOff = arenaOff;
		stagedIndirectBytes = copyBytes;
		stagedIndirectDstOff = dstOff;
		indirectStageCursor += alignedBytes;
		recordStreamSeq(hStream);
		return last = CUDA_SUCCESS;
	}

	PxCUresult launchKernelIndirect(CUfunction f, CUdeviceptr indirectArgsPtr,
		PxU32 blockDimX, PxU32 blockDimY, PxU32 blockDimZ, PxU32, CUstream hStream,
		void** kernelParams, const char* file, int line) PX_OVERRIDE PX_FINAL
	{
		if(abortMode) return last;
		return dispatch(reinterpret_cast<WebGpuKernelEntry*>(f), 0u, 1u, 1u,
			blockDimX, blockDimY, blockDimZ, hStream, nullptr, 0, kernelParams, file, line, indirectArgsPtr);
	}

	PxCUresult getLastError() PX_OVERRIDE PX_FINAL { return last; }
	void setAbortMode(bool abort) PX_OVERRIDE PX_FINAL { abortMode = abort; }
	bool isInAbortMode() PX_OVERRIDE PX_FINAL { return abortMode; }
};

class WebGpuCudaCtxMgr : public PxCudaContextManager, public PxUserAllocated
{
public:
	WebGpuCudaCtx* mCtx;
	bool mIsValid;
	bool mUsingConcurrentStreams;
	volatile PxI32 mRefCount;
	char mDeviceName[128];
	size_t mTotalMem;

	WebGpuCudaCtxMgr(const PxCudaContextManagerDesc& desc, PxErrorCallback& errorCallback, bool launchSynchronous)
		: mCtx(nullptr)
		, mIsValid(false)
		, mUsingConcurrentStreams(true)
		, mRefCount(1)
		, mTotalMem(kDefaultArenaBytes)
	{
		std::memset(mDeviceName, 0, sizeof(mDeviceName));
		int ordinal = desc.deviceOrdinal;
		if(ordinal < 0)
		{
			const char* envOrd = std::getenv("PXG_WEBGPU_DEVICE");
			if(!envOrd || !envOrd[0]) envOrd = std::getenv("PHYSX_GPU_DEVICE");
			if(!envOrd || !envOrd[0]) envOrd = std::getenv("PXG_VULKAN_DEVICE");
			ordinal = envOrd && envOrd[0] ? std::atoi(envOrd) : 0;
		}
		mCtx = PX_NEW(WebGpuCudaCtx)(desc.deviceAllocator, desc.pinnedHostAllocator, launchSynchronous);
		if(!mCtx->initialize(ordinal, errorCallback))
		{
			mCtx->release();
			mCtx = nullptr;
			return;
		}
		std::strncpy(mDeviceName, mCtx->device.deviceName(), sizeof(mDeviceName) - 1);
		mTotalMem = mCtx->arenaBytes;
		mIsValid = true;
	}

	~WebGpuCudaCtxMgr()
	{
		PX_ASSERT(mRefCount == 0);
		if(mCtx)
		{
			mCtx->release();
			mCtx = nullptr;
		}
	}

	void acquireContext() PX_OVERRIDE { if(mCtx) mCtx->onAcquireContext(); }
	bool tryAcquireContext() PX_OVERRIDE
	{
		if(!mIsValid) return false;
		if(mCtx) mCtx->onAcquireContext();
		return true;
	}
	void releaseContext() PX_OVERRIDE { if(mCtx) mCtx->onReleaseContext(); }
	CUcontext getContext() PX_OVERRIDE { return nullptr; }
	PxCudaContext* getCudaContext() PX_OVERRIDE { return mCtx; }
	bool contextIsValid() const PX_OVERRIDE { return mIsValid; }

	bool supportsArchSM10() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM11() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM12() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM13() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM20() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM30() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM35() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM50() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM52() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM60() const PX_OVERRIDE { return mIsValid; }
	bool isIntegrated() const PX_OVERRIDE { return mCtx ? mCtx->device.isIntegrated() : false; }
	bool canMapHostMemory() const PX_OVERRIDE { return mIsValid; }
	int getDriverVersion() const PX_OVERRIDE { return 12000; }
	size_t getDeviceTotalMemBytes() const PX_OVERRIDE { return mTotalMem; }
	int getMultiprocessorCount() const PX_OVERRIDE { return 8; }
	unsigned int getClockRate() const PX_OVERRIDE { return 1000000u; }
	int getSharedMemPerBlock() const PX_OVERRIDE
	{
		return mCtx ? static_cast<int>(mCtx->device.maxComputeSharedMemorySize()) : 16384;
	}
	int getSharedMemPerMultiprocessor() const PX_OVERRIDE { return getSharedMemPerBlock(); }
	unsigned int getMaxThreadsPerBlock() const PX_OVERRIDE
	{
		return mCtx ? mCtx->device.maxComputeWorkGroupInvocations() : 256u;
	}
	const char* getDeviceName() const PX_OVERRIDE { return mIsValid ? mDeviceName : "Invalid"; }
	CUdevice getDevice() const PX_OVERRIDE { return mIsValid ? 0 : -1; }
	void setUsingConcurrentStreams(bool v) PX_OVERRIDE { mUsingConcurrentStreams = v; }
	bool getUsingConcurrentStreams() const PX_OVERRIDE { return mUsingConcurrentStreams; }
	void getDeviceMemoryInfo(size_t& freeMem, size_t& total) const PX_OVERRIDE
	{
		total = mTotalMem;
		const size_t used = mCtx ? mCtx->allocatedBytes : 0;
		freeMem = (total > used) ? (total - used) : 0;
	}
	CUmodule* getCuModules() PX_OVERRIDE { return nullptr; }
	CUdeviceptr getMappedDevicePtr(void* pinnedHostBuffer) PX_OVERRIDE
	{
		CUdeviceptr dptr = 0;
		if(mCtx) mCtx->memHostGetDevicePointer(&dptr, pinnedHostBuffer, 0);
		return dptr;
	}
	void release() PX_OVERRIDE
	{
		if(PxAtomicDecrement(&mRefCount) == 0)
			PX_DELETE_THIS;
	}

protected:
	void* allocDeviceBufferInternal(PxU64 numBytes, const char*, PxI32) PX_OVERRIDE
	{
		if(!mCtx) return nullptr;
		CUdeviceptr ptr = 0;
		if(mCtx->memAlloc(&ptr, PxMax<PxU64>(1u, numBytes)) != CUDA_SUCCESS)
			return nullptr;
		return reinterpret_cast<void*>(ptr);
	}
	void* allocPinnedHostBufferInternal(PxU64 numBytes, const char*, PxI32) PX_OVERRIDE
	{
		if(!mCtx) return nullptr;
		void* p = nullptr;
		mCtx->memHostAlloc(&p, PxMax<PxU64>(1u, numBytes), CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE);
		return p;
	}
	void freeDeviceBufferInternal(void* deviceBuffer) PX_OVERRIDE
	{
		if(mCtx && deviceBuffer) mCtx->memFree(reinterpret_cast<CUdeviceptr>(deviceBuffer));
	}
	void freePinnedHostBufferInternal(void* pinnedHostBuffer) PX_OVERRIDE
	{
		if(mCtx && pinnedHostBuffer) mCtx->memFreeHost(pinnedHostBuffer);
	}
	void clearDeviceBufferAsyncInternal(void* deviceBuffer, PxU32 numBytes, CUstream stream, PxI32 value) PX_OVERRIDE
	{
		if(!mCtx || !deviceBuffer) return;
		if((numBytes & 3u) == 0)
			mCtx->memsetD32Async(reinterpret_cast<CUdeviceptr>(deviceBuffer), static_cast<unsigned int>(value), numBytes / 4u, stream);
		else
			mCtx->memsetD8Async(reinterpret_cast<CUdeviceptr>(deviceBuffer), static_cast<unsigned char>(value & 0xFF), numBytes, stream);
	}
	void copyDToHAsyncInternal(void* hostBuffer, const void* deviceBuffer, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyDtoHAsync(hostBuffer, reinterpret_cast<CUdeviceptr>(deviceBuffer), numBytes, stream);
	}
	void copyHToDAsyncInternal(void* deviceBuffer, const void* hostBuffer, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(deviceBuffer), hostBuffer, numBytes, stream);
	}
	void copyDToDAsyncInternal(void* dstDeviceBuffer, const void* srcDeviceBuffer, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(dstDeviceBuffer),
			reinterpret_cast<CUdeviceptr>(srcDeviceBuffer), numBytes, stream);
	}
	void copyDToHInternal(void* hostBuffer, const void* deviceBuffer, PxU32 numBytes) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyDtoH(hostBuffer, reinterpret_cast<CUdeviceptr>(deviceBuffer), numBytes);
	}
	void copyHToDInternal(void* deviceBuffer, const void* hostBuffer, PxU32 numBytes) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyHtoD(reinterpret_cast<CUdeviceptr>(deviceBuffer), hostBuffer, numBytes);
	}
	void memsetD8AsyncInternal(void* dstDeviceBuffer, const PxU8& value, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memsetD8Async(reinterpret_cast<CUdeviceptr>(dstDeviceBuffer), value, numBytes, stream);
	}
	void memsetD32AsyncInternal(void* dstDeviceBuffer, const PxU32& value, PxU32 numIntegers, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memsetD32Async(reinterpret_cast<CUdeviceptr>(dstDeviceBuffer), value, numIntegers, stream);
	}
};

bool isWebGpuBackendAvailable()
{
	return probeWgpuDll();
}

PxCudaContextManager* createWebGpuCudaContextManager(
	const PxCudaContextManagerDesc& desc,
	PxErrorCallback& errorCallback,
	bool launchSynchronous)
{
	return PX_NEW(WebGpuCudaCtxMgr)(desc, errorCallback, launchSynchronous);
}

void addWebGpuBackendRef(PxCudaContextManager* mgr)
{
	if(mgr)
		PxAtomicIncrement(&static_cast<WebGpuCudaCtxMgr*>(mgr)->mRefCount);
}

} // namespace physx

#endif // PX_SUPPORT_GPU_PHYSX
