// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxWebGpuCompute.h"

#if defined(PX_AVBD_SLANG_WEBGPU) || defined(PX_PHYSX_WEBGPU)

#if defined(__EMSCRIPTEN__)

#include <emscripten.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace physx { namespace gpudevice {

struct WebGpuComputeDevice::Impl
{
	uint32_t jsDevId = 0;
	bool recording = false;
	bool inComputePass = false;
	bool hasPendingSubmission = false;
	std::vector<uint32_t> tapeU32;
	std::vector<double> tapeF64;
};

namespace {

EM_ASYNC_JS(uint32_t, pxWebGpuJsInit, (char* devNameOut, int devNameMax, char* backendOut, int backendMax, double* outLimitsF64, uint32_t* outFlagsU32), {
	const st = (globalThis.__pxWebGpuState = globalThis.__pxWebGpuState || {
		nextDevId: 1,
		devs: new Map(),
		deviceRecs: new WeakMap(),
		activeDevId: 0,
		prewarmQueue: []
	});
	if (!Array.isArray(st.prewarmQueue)) st.prewarmQueue = [];
	if (typeof Module !== 'undefined' && Module.prewarmWebGPUKernels) {
		const pw = Module.prewarmWebGPUKernels;
		if (pw === 'all' || pw === '*') st.prewarmQueue.push('*');
		else if (Array.isArray(pw)) {
			for (const n of pw) {
				if (typeof n === 'string' && n.length > 0) st.prewarmQueue.push(n);
			}
		}
	}
	let device = (typeof Module !== 'undefined' && Module.preinitializedWebGPUDevice) ? Module.preinitializedWebGPUDevice : null;
	let ownsDevice = false;
	let adapter = null;
	let info = (device && device.adapterInfo) ? device.adapterInfo :
		((typeof Module !== 'undefined' && Module.preinitializedWebGPUAdapterInfo) ? Module.preinitializedWebGPUAdapterInfo : null);
	if (!device) {
		if (typeof navigator === 'undefined' || !navigator.gpu) return 0;
		adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
		if (!adapter) adapter = await navigator.gpu.requestAdapter();
		if (!adapter) return 0;
		info = adapter.info || {};
		const wantSg = !!(adapter.features && adapter.features.has('subgroups') &&
			info.subgroupMinSize === 32 && info.subgroupMaxSize === 32);
		const reqFeatures = wantSg ? ['subgroups'] : [];
		const al = adapter.limits;
		const reqLimits = {
			maxStorageBuffersPerShaderStage: Math.min(al.maxStorageBuffersPerShaderStage || 8, 16),
			maxStorageBufferBindingSize: al.maxStorageBufferBindingSize,
			maxBufferSize: al.maxBufferSize,
			maxComputeWorkgroupStorageSize: al.maxComputeWorkgroupStorageSize,
			maxComputeInvocationsPerWorkgroup: al.maxComputeInvocationsPerWorkgroup,
			maxComputeWorkgroupSizeX: al.maxComputeWorkgroupSizeX,
			maxComputeWorkgroupSizeY: al.maxComputeWorkgroupSizeY,
			maxComputeWorkgroupSizeZ: al.maxComputeWorkgroupSizeZ,
		};
		device = await adapter.requestDevice({ requiredFeatures: reqFeatures, requiredLimits: reqLimits });
		if (!device) return 0;
		ownsDevice = true;
	} else if (!info && typeof navigator !== 'undefined' && navigator.gpu) {
		try {
			adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
			if (adapter && adapter.info) info = adapter.info;
		} catch (_e) {}
	}

	const dl = device.limits;
	if ((dl.maxStorageBuffersPerShaderStage || 0) < 4 ||
		(dl.maxComputeInvocationsPerWorkgroup || 0) < 256 ||
		(dl.maxComputeWorkgroupStorageSize || 0) < 16384) {
		console.error('[PXG_WEBGPU_INIT_FAIL] insufficient device limits:',
			'storageBufs=' + dl.maxStorageBuffersPerShaderStage,
			'wgInvoc=' + dl.maxComputeInvocationsPerWorkgroup,
			'wgShmem=' + dl.maxComputeWorkgroupStorageSize);
		if (ownsDevice) try { device.destroy(); } catch (_e) {}
		return 0;
	}

	const sg32 = !!(device.features && device.features.has('subgroups') &&
		info && info.subgroupMinSize === 32 && info.subgroupMaxSize === 32);

	// Probe whether atomicCompareExchangeWeak compiles cleanly on this WebGPU
	// backend. iOS Safari 27.2.1 WebKit emits invalid MSL
	// (__atomic_compare_exchange_result<thread unsigned int>) for any WGSL
	// atomicCompareExchangeWeak call; detect this once at init so the runtime
	// can automatically switch to a lockstep-safe atomicExchange/atomicMax path.
	let supportsAtomicCas = !(typeof Module !== 'undefined' && Module.forceDisableAtomicCas);
	if (supportsAtomicCas) {
		const hasErrScope = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
		try {
			if (hasErrScope) {
				device.pushErrorScope('validation');
				device.pushErrorScope('internal');
			}
			const probeWgsl =
				'@group(0) @binding(0) var<storage, read_write> b : array<atomic<u32>>;\n' +
				'@compute @workgroup_size(1, 1, 1)\n' +
				'fn main() {\n' +
				'    let p = &(b[0]);\n' +
				'    var c : u32 = atomicLoad(p);\n' +
				'    let cmp = c;\n' +
				'    let val = c + u32(1);\n' +
				'    var r = atomicCompareExchangeWeak(p, cmp, val);\n' +
				'    if (r.exchanged) { atomicStore(p, r.old_value); }\n' +
				'}\n';
			const psm = device.createShaderModule({ code: probeWgsl });
			await device.createComputePipelineAsync({
				layout: 'auto',
				compute: { module: psm, entryPoint: 'main' }
			});
			if (hasErrScope) {
				const eInt = await device.popErrorScope();
				const eVal = await device.popErrorScope();
				if (eInt || eVal) supportsAtomicCas = false;
			}
		} catch (_casProbeErr) {
			supportsAtomicCas = false;
			if (hasErrScope) {
				try { await device.popErrorScope(); } catch (_e1) {}
				try { await device.popErrorScope(); } catch (_e2) {}
			}
		}
	}

	const devId = st.nextDevId++;
	const rawLabel = (info && (info.description || info.device || info.vendor || info.architecture)) || 'Browser WebGPU';
	const rec = {
		id: devId,
		device: device,
		queue: device.queue,
		ownsDevice: ownsDevice,
		subgroups32: sg32,
		supportsAtomicCas: supportsAtomicCas,
		subgroupMinSize: (info && info.subgroupMinSize) || 0,
		subgroupMaxSize: (info && info.subgroupMaxSize) || 0,
		adapterLabel: String(rawLabel),
		nextObjId: 1,
		objs: [null],
		nextMapId: 1,
		pendingMaps: new Map(),
		dynBuf: new Uint32Array(2),
		arenaBufId: 0,
		arenaSize: 0,
		uncapturedErrors: 0,
		lastErrors: [],
		pipelinesCompiled: 0,
		dispatches: 0,
		submissions: 0,
		compiledNames: [],
	};
	st.devs.set(devId, rec);
	st.activeDevId = devId;

	let recSet = st.deviceRecs.get(device);
	if (!recSet) {
		recSet = new Set();
		st.deviceRecs.set(device, recSet);
		device.addEventListener('uncapturederror', (ev) => {
			const msg = ev && ev.error ? (ev.error.message || String(ev.error)) : 'unknown';
			const ename = (ev && ev.error && ev.error.constructor) ? ev.error.constructor.name : 'Error';
			for (const r of recSet) {
				r.uncapturedErrors++;
				if (r.lastErrors.length < 24) r.lastErrors.push('[uncaptured:' + ename + '] ' + msg);
				if (r.uncapturedErrors <= 8) {
					console.error('[AVBD_WEBGPU_ERROR] type=' + ename + ' msg=' + msg);
				}
			}
		});
		if (device.lost && typeof device.lost.then === 'function') {
			device.lost.then((lostInfo) => {
				if (lostInfo && lostInfo.reason === 'destroyed') return;
				for (const r of recSet) {
					r.uncapturedErrors++;
					const lmsg = '[device.lost] reason=' + (lostInfo ? lostInfo.reason : '?') + ' msg=' + (lostInfo ? lostInfo.message : '');
					if (r.lastErrors.length < 24) r.lastErrors.push(lmsg);
					console.error('[AVBD_WEBGPU_DEVICE_LOST]', lmsg);
				}
			});
		}
	}
	recSet.add(rec);

	const active = () => st.devs.get(st.activeDevId) || rec;
	globalThis.__pxWebGpu = {
		getDevice: () => { const r = active(); return r ? r.device : null; },
		getQueue: () => { const r = active(); return r ? r.queue : null; },
		getArenaBuffer: () => { const r = active(); return (r && r.arenaBufId) ? (r.objs[r.arenaBufId] || null) : null; },
		getArenaSize: () => { const r = active(); return r ? r.arenaSize : 0; },
		resolveArenaOffset: (cuPtr) => Number(BigInt(cuPtr) & 0xFFFFFFFFn),
		getCompiledKernels: () => {
			const r = active();
			return r ? r.compiledNames.slice() : [];
		},
		prewarmKernels: async (names) => {
			if (names === 'all' || names === '*') st.prewarmQueue.push('*');
			else if (Array.isArray(names)) {
				for (const n of names) {
					if (typeof n === 'string' && n.length > 0) st.prewarmQueue.push(n);
				}
			}
			if (typeof globalThis.__pxWebGpuPrewarmFn === 'function')
				return await globalThis.__pxWebGpuPrewarmFn(names);
			return st.prewarmQueue.length;
		},
		getStats: () => {
			const r = active();
			return r ? {
				adapter: r.adapterLabel,
				subgroups: r.subgroups32,
				atomicCas: r.supportsAtomicCas,
				subgroupMinSize: r.subgroupMinSize,
				subgroupMaxSize: r.subgroupMaxSize,
				arenaBytes: r.arenaSize,
				pipelinesCompiled: r.pipelinesCompiled,
				dispatches: r.dispatches,
				submissions: r.submissions,
				uncapturedErrors: r.uncapturedErrors,
				lastErrors: r.lastErrors.slice(),
			} : null;
		},
	};

	stringToUTF8(rec.adapterLabel, Number(devNameOut), devNameMax);
	stringToUTF8('webgpu-browser', Number(backendOut), backendMax);
	const limBase = Number(outLimitsF64) >>> 3;
	HEAPF64[limBase + 0] = dl.minStorageBufferOffsetAlignment || 256;
	HEAPF64[limBase + 1] = dl.minUniformBufferOffsetAlignment || 256;
	HEAPF64[limBase + 2] = Math.min(dl.maxStorageBufferBindingSize || 134217728, dl.maxBufferSize || 268435456);
	HEAPF64[limBase + 3] = dl.maxComputeInvocationsPerWorkgroup || 256;
	HEAPF64[limBase + 4] = dl.maxComputeWorkgroupStorageSize || 16384;
	HEAPF64[limBase + 5] = dl.maxStorageBuffersPerShaderStage || 8;
	const flBase = Number(outFlagsU32) >>> 2;
	HEAPU32[flBase + 0] = sg32 ? 1 : 0;
	HEAPU32[flBase + 1] = (info && info.type === 'integrated-gpu') ? 1 : 0;
	HEAPU32[flBase + 2] = supportsAtomicCas ? 1 : 0;
	return devId;
});

EM_JS(void, pxWebGpuJsRelease, (uint32_t devId), {
	const st = globalThis.__pxWebGpuState;
	if (!st) return;
	const rec = st.devs.get(devId);
	if (!rec) return;
	for (let i = 1; i < rec.objs.length; i++) {
		const obj = rec.objs[i];
		if (obj && typeof obj.destroy === 'function') {
			try { obj.destroy(); } catch (_e) {}
		}
		rec.objs[i] = null;
	}
	rec.objs.length = 1;
	const recSet = st.deviceRecs ? st.deviceRecs.get(rec.device) : null;
	if (recSet) recSet.delete(rec);
	if (rec.ownsDevice && rec.device && typeof rec.device.destroy === 'function') {
		try { rec.device.destroy(); } catch (_e) {}
	}
	st.devs.delete(devId);
	if (st.activeDevId === devId) {
		const next = st.devs.keys().next();
		st.activeDevId = next.done ? 0 : next.value;
	}
});

EM_JS(uint32_t, pxWebGpuJsGetErrorCount, (uint32_t devId), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	return rec ? (rec.uncapturedErrors >>> 0) : 0;
});

EM_JS(uint32_t, pxWebGpuJsCreateBuffer, (uint32_t devId, double sizeBytes, uint32_t usage), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	try {
		const buf = rec.device.createBuffer({ size: sizeBytes, usage: usage >>> 0 });
		const id = rec.nextObjId++;
		rec.objs[id] = buf;
		return id;
	} catch (e) {
		rec.uncapturedErrors++;
		console.error('[AVBD_WEBGPU_ERROR] createBuffer failed:', e);
		return 0;
	}
});

EM_JS(void, pxWebGpuJsDestroyObj, (uint32_t devId, uint32_t objId, uint32_t destroyBuf), {
	if (!objId) return;
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return;
	const idx = objId >>> 0;
	const obj = idx < rec.objs.length ? rec.objs[idx] : null;
	if (idx < rec.objs.length) rec.objs[idx] = null;
	if (rec.arenaBufId === objId) {
		rec.arenaBufId = 0;
		rec.arenaSize = 0;
	}
	if (destroyBuf && obj && typeof obj.destroy === 'function') {
		try { obj.destroy(); } catch (_e) {}
	}
});

EM_JS(void, pxWebGpuJsExportArenaBuffer, (uint32_t devId, uint32_t bufId, double bytes), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return;
	rec.arenaBufId = bufId >>> 0;
	rec.arenaSize = bytes;
});

EM_JS(uint32_t, pxWebGpuJsCreatePipelineEntry, (uint32_t devId, const char* entryNamePtr, const char* wgslPtr,
	uint32_t slotCount, const uint32_t* flatSlotsPtr, uint32_t* outObjIdsPtr, uint32_t* outDynInfoPtr), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	const entryName = UTF8ToString(Number(entryNamePtr));
	const wgslCode = UTF8ToString(Number(wgslPtr));
	const slotsBase = Number(flatSlotsPtr) >>> 2;
	const bgl0Entries = [];
	const bgl1Entries = [];
	const dynEntries = [];
	for (let s = 0; s < slotCount; s++) {
		const off = slotsBase + s * 5;
		const group = HEAPU32[off + 0];
		const binding = HEAPU32[off + 1];
		const isUniform = HEAPU32[off + 3] !== 0;
		const uniformSlot = HEAPU32[off + 4];
		const isDyn = isUniform && group === 0 && (uniformSlot === 0 || uniformSlot === 1);
		if (isDyn) dynEntries.push({ binding: binding, uniformSlot: uniformSlot });
		const desc = {
			binding: binding,
			visibility: GPUShaderStage.COMPUTE,
			buffer: {
				type: isUniform ? 'uniform' : 'storage',
				hasDynamicOffset: isDyn,
				minBindingSize: 0
			}
		};
		if (group === 0) bgl0Entries.push(desc);
		else bgl1Entries.push(desc);
	}
	if (dynEntries.length > 2) return 0;
	if (dynEntries.length === 2 && dynEntries[0].binding > dynEntries[1].binding) {
		const tmp = dynEntries[0];
		dynEntries[0] = dynEntries[1];
		dynEntries[1] = tmp;
	}
	try {
		const sm = rec.device.createShaderModule({ code: wgslCode });
		const bgl0 = rec.device.createBindGroupLayout({ entries: bgl0Entries });
		const hasG1 = bgl1Entries.length > 0;
		const bgl1 = hasG1 ? rec.device.createBindGroupLayout({ entries: bgl1Entries }) : null;
		const pl = rec.device.createPipelineLayout({ bindGroupLayouts: hasG1 ? [bgl0, bgl1] : [bgl0] });
		const pipe = rec.device.createComputePipeline({
			layout: pl,
			compute: { module: sm, entryPoint: entryName }
		});
		const smId = rec.nextObjId++; rec.objs[smId] = sm;
		const bgl0Id = rec.nextObjId++; rec.objs[bgl0Id] = bgl0;
		const bgl1Id = hasG1 ? (rec.nextObjId++) : 0;
		if (hasG1) rec.objs[bgl1Id] = bgl1;
		const plId = rec.nextObjId++; rec.objs[plId] = pl;
		const pipeId = rec.nextObjId++; rec.objs[pipeId] = pipe;
		rec.pipelinesCompiled++;
		rec.compiledNames.push(entryName);
		const outBase = Number(outObjIdsPtr) >>> 2;
		HEAPU32[outBase + 0] = smId;
		HEAPU32[outBase + 1] = bgl0Id;
		HEAPU32[outBase + 2] = bgl1Id;
		HEAPU32[outBase + 3] = plId;
		HEAPU32[outBase + 4] = pipeId;
		const dynBase = Number(outDynInfoPtr) >>> 2;
		HEAPU32[dynBase + 0] = dynEntries.length;
		HEAPU32[dynBase + 1] = dynEntries.length > 0 ? dynEntries[0].uniformSlot : 0;
		HEAPU32[dynBase + 2] = dynEntries.length > 1 ? dynEntries[1].uniformSlot : 0;
		return 1;
	} catch (e) {
		rec.uncapturedErrors++;
		const emsg = '[createComputePipeline:' + entryName + '] ' + (e && e.message ? e.message : String(e));
		if (rec.lastErrors.length < 24) rec.lastErrors.push(emsg);
		console.error('[AVBD_WEBGPU_ERROR]', emsg);
		return 0;
	}
});

EM_ASYNC_JS(uint32_t, pxWebGpuJsCreatePipelinesBatch, (uint32_t devId, uint32_t count,
	const char* entryBlob, const uint32_t* entryOffsPtr,
	const char* wgslBlob, const uint32_t* wgslOffsPtr,
	const uint32_t* slotCountsPtr, const uint32_t* slotBaseOffsPtr, const uint32_t* flatSlotsPtr,
	uint32_t* outObjIdsPtr, uint32_t* outDynInfosPtr), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec || !count) return count ? 0 : 1;
	const entryBase = Number(entryBlob);
	const wgslBase = Number(wgslBlob);
	const eOffIdx = Number(entryOffsPtr) >>> 2;
	const wOffIdx = Number(wgslOffsPtr) >>> 2;
	const scIdx = Number(slotCountsPtr) >>> 2;
	const sbIdx = Number(slotBaseOffsPtr) >>> 2;
	const fsIdx = Number(flatSlotsPtr) >>> 2;
	const outIdsIdx = Number(outObjIdsPtr) >>> 2;
	const outDynIdx = Number(outDynInfosPtr) >>> 2;

	const CHUNK = 32;
	for (let start = 0; start < count; start += CHUNK) {
		const end = Math.min(count, start + CHUNK);
		const promises = [];
		for (let i = start; i < end; i++) {
			const entryName = UTF8ToString(entryBase + HEAPU32[eOffIdx + i]);
			const wgslCode = UTF8ToString(wgslBase + HEAPU32[wOffIdx + i]);
			const sc = HEAPU32[scIdx + i];
			const slotStart = HEAPU32[sbIdx + i];
			const bgl0Entries = [];
			const bgl1Entries = [];
			const dynEntries = [];
			for (let s = 0; s < sc; s++) {
				const off = fsIdx + (slotStart + s) * 5;
				const group = HEAPU32[off + 0];
				const binding = HEAPU32[off + 1];
				const isUniform = HEAPU32[off + 3] !== 0;
				const uniformSlot = HEAPU32[off + 4];
				const isDyn = isUniform && group === 0 && (uniformSlot === 0 || uniformSlot === 1);
				if (isDyn) dynEntries.push({ binding: binding, uniformSlot: uniformSlot });
				const desc = {
					binding: binding,
					visibility: GPUShaderStage.COMPUTE,
					buffer: {
						type: isUniform ? 'uniform' : 'storage',
						hasDynamicOffset: isDyn,
						minBindingSize: 0
					}
				};
				if (group === 0) bgl0Entries.push(desc);
				else bgl1Entries.push(desc);
			}
			if (dynEntries.length > 2) return 0;
			if (dynEntries.length === 2 && dynEntries[0].binding > dynEntries[1].binding) {
				const tmp = dynEntries[0];
				dynEntries[0] = dynEntries[1];
				dynEntries[1] = tmp;
			}
			promises.push((async () => {
				const sm = rec.device.createShaderModule({ code: wgslCode });
				const bgl0 = rec.device.createBindGroupLayout({ entries: bgl0Entries });
				const hasG1 = bgl1Entries.length > 0;
				const bgl1 = hasG1 ? rec.device.createBindGroupLayout({ entries: bgl1Entries }) : null;
				const pl = rec.device.createPipelineLayout({ bindGroupLayouts: hasG1 ? [bgl0, bgl1] : [bgl0] });
				let pipe;
				try {
					pipe = await rec.device.createComputePipelineAsync({
						layout: pl,
						compute: { module: sm, entryPoint: entryName }
					});
				} catch (pe) {
					let detail = pe && pe.message ? pe.message : String(pe);
					try {
						if (typeof sm.getCompilationInfo === 'function') {
							const ci = await sm.getCompilationInfo();
							if (ci && ci.messages && ci.messages.length) {
								detail += ' | WGSL: ' + ci.messages.slice(0, 3).map(m => m.type + '@' + m.lineNum + ':' + m.message).join('; ');
							}
						}
					} catch (_ciErr) {}
					const emsg = '[createComputePipelineAsync:' + entryName + '] ' + detail;
					if (rec.lastErrors.length < 24) rec.lastErrors.push(emsg);
					console.error('[AVBD_WEBGPU_ERROR]', emsg);
					throw pe;
				}
				const smId = rec.nextObjId++; rec.objs[smId] = sm;
				const bgl0Id = rec.nextObjId++; rec.objs[bgl0Id] = bgl0;
				const bgl1Id = hasG1 ? (rec.nextObjId++) : 0;
				if (hasG1) rec.objs[bgl1Id] = bgl1;
				const plId = rec.nextObjId++; rec.objs[plId] = pl;
				const pipeId = rec.nextObjId++; rec.objs[pipeId] = pipe;
				rec.pipelinesCompiled++;
				rec.compiledNames.push(entryName);
				HEAPU32[outIdsIdx + i * 5 + 0] = smId;
				HEAPU32[outIdsIdx + i * 5 + 1] = bgl0Id;
				HEAPU32[outIdsIdx + i * 5 + 2] = bgl1Id;
				HEAPU32[outIdsIdx + i * 5 + 3] = plId;
				HEAPU32[outIdsIdx + i * 5 + 4] = pipeId;
				HEAPU32[outDynIdx + i * 3 + 0] = dynEntries.length;
				HEAPU32[outDynIdx + i * 3 + 1] = dynEntries.length > 0 ? dynEntries[0].uniformSlot : 0;
				HEAPU32[outDynIdx + i * 3 + 2] = dynEntries.length > 1 ? dynEntries[1].uniformSlot : 0;
			})());
		}
		try {
			await Promise.all(promises);
		} catch (e) {
			rec.uncapturedErrors++;
			console.error('[AVBD_WEBGPU_ERROR] createPipelinesBatch failed:', e);
			return 0;
		}
	}
	return 1;
});

EM_JS(uint32_t, pxWebGpuJsCreateBindGroups, (uint32_t devId, uint32_t bgl0Id, uint32_t bgl1Id,
	uint32_t entryCount, const uint32_t* bgU32Ptr, const double* bgF64Ptr, uint32_t* outBgIdsPtr), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	const bgl0 = rec.objs[bgl0Id >>> 0];
	const bgl1 = bgl1Id ? rec.objs[bgl1Id >>> 0] : null;
	if (!bgl0 || (bgl1Id && !bgl1)) return 0;
	const uBase = Number(bgU32Ptr) >>> 2;
	const fBase = Number(bgF64Ptr) >>> 3;
	const g0 = [];
	const g1 = [];
	for (let i = 0; i < entryCount; i++) {
		const group = HEAPU32[uBase + i * 3 + 0];
		const binding = HEAPU32[uBase + i * 3 + 1];
		const bufId = HEAPU32[uBase + i * 3 + 2];
		const buf = rec.objs[bufId >>> 0];
		if (!buf) return 0;
		const offset = HEAPF64[fBase + i * 2 + 0];
		const size = HEAPF64[fBase + i * 2 + 1];
		const ent = { binding: binding, resource: { buffer: buf, offset: offset, size: size } };
		if (group === 0) g0.push(ent);
		else g1.push(ent);
	}
	try {
		const bg0 = rec.device.createBindGroup({ layout: bgl0, entries: g0 });
		const bg0Id = rec.nextObjId++; rec.objs[bg0Id] = bg0;
		let bg1Id = 0;
		if (bgl1) {
			const bg1 = rec.device.createBindGroup({ layout: bgl1, entries: g1 });
			bg1Id = rec.nextObjId++; rec.objs[bg1Id] = bg1;
		}
		const outBase = Number(outBgIdsPtr) >>> 2;
		HEAPU32[outBase + 0] = bg0Id;
		HEAPU32[outBase + 1] = bg1Id;
		return 1;
	} catch (e) {
		rec.uncapturedErrors++;
		const emsg = '[createBindGroup] ' + (e && e.message ? e.message : String(e));
		if (rec.lastErrors.length < 24) rec.lastErrors.push(emsg);
		console.error('[AVBD_WEBGPU_ERROR]', emsg);
		return 0;
	}
});

EM_JS(void, pxWebGpuJsWriteBuffer, (uint32_t devId, uint32_t bufId, double dstOffset, const void* dataPtr, double bytes), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return;
	const buf = rec.objs[bufId >>> 0];
	if (!buf) return;
	rec.queue.writeBuffer(buf, dstOffset, HEAPU8, Number(dataPtr), bytes);
});

EM_JS(uint32_t, pxWebGpuJsSubmitTape, (uint32_t devId, const uint32_t* tapeU32Ptr, uint32_t u32Count, const double* tapeF64Ptr), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	const objs = rec.objs;
	const dynBuf = rec.dynBuf;
	const uBase = Number(tapeU32Ptr) >>> 2;
	const fBase = Number(tapeF64Ptr) >>> 3;
	const enc = rec.device.createCommandEncoder();
	const splitPasses = !!(typeof Module !== 'undefined' && Module.forceSplitComputePasses);
	let pass = null;
	let lastPipeId = 0;
	let lastBg1Id = 0;
	let ui = 0;
	let fi = 0;
	while (ui < u32Count) {
		const op = HEAPU32[uBase + ui++];
		if (op === 3) {
			const pipeId = HEAPU32[uBase + ui++];
			const bg0Id = HEAPU32[uBase + ui++];
			const bg1Id = HEAPU32[uBase + ui++];
			const gx = HEAPU32[uBase + ui++];
			const gy = HEAPU32[uBase + ui++];
			const gz = HEAPU32[uBase + ui++];
			const dynCount = HEAPU32[uBase + ui++];
			const dyn0 = HEAPU32[uBase + ui++];
			const dyn1 = HEAPU32[uBase + ui++];
			if (!pass) {
				pass = enc.beginComputePass();
				lastPipeId = 0;
				lastBg1Id = 0;
			}
			const pipe = objs[pipeId];
			const bg0 = objs[bg0Id];
			const bg1 = bg1Id ? objs[bg1Id] : null;
			if (!pipe || !bg0 || (bg1Id && !bg1)) continue;
			if (pipeId !== lastPipeId) {
				pass.setPipeline(pipe);
				lastPipeId = pipeId;
			}
			if (dynCount === 0) pass.setBindGroup(0, bg0);
			else if (dynCount === 1) {
				dynBuf[0] = dyn0;
				pass.setBindGroup(0, bg0, dynBuf, 0, 1);
			} else {
				dynBuf[0] = dyn0;
				dynBuf[1] = dyn1;
				pass.setBindGroup(0, bg0, dynBuf, 0, 2);
			}
			if (bg1 && bg1Id !== lastBg1Id) {
				pass.setBindGroup(1, bg1);
				lastBg1Id = bg1Id;
			}
			pass.dispatchWorkgroups(gx, gy, gz);
			rec.dispatches++;
			if (splitPasses) { pass.end(); pass = null; }
		} else if (op === 4) {
			const pipeId = HEAPU32[uBase + ui++];
			const bg0Id = HEAPU32[uBase + ui++];
			const bg1Id = HEAPU32[uBase + ui++];
			const indBufId = HEAPU32[uBase + ui++];
			const dynCount = HEAPU32[uBase + ui++];
			const dyn0 = HEAPU32[uBase + ui++];
			const dyn1 = HEAPU32[uBase + ui++];
			const indOff = HEAPF64[fBase + fi++];
			if (!pass) {
				pass = enc.beginComputePass();
				lastPipeId = 0;
				lastBg1Id = 0;
			}
			const pipe = objs[pipeId];
			const bg0 = objs[bg0Id];
			const bg1 = bg1Id ? objs[bg1Id] : null;
			const indBuf = objs[indBufId];
			if (!pipe || !bg0 || (bg1Id && !bg1) || !indBuf) continue;
			if (pipeId !== lastPipeId) {
				pass.setPipeline(pipe);
				lastPipeId = pipeId;
			}
			if (dynCount === 0) pass.setBindGroup(0, bg0);
			else if (dynCount === 1) {
				dynBuf[0] = dyn0;
				pass.setBindGroup(0, bg0, dynBuf, 0, 1);
			} else {
				dynBuf[0] = dyn0;
				dynBuf[1] = dyn1;
				pass.setBindGroup(0, bg0, dynBuf, 0, 2);
			}
			if (bg1 && bg1Id !== lastBg1Id) {
				pass.setBindGroup(1, bg1);
				lastBg1Id = bg1Id;
			}
			pass.dispatchWorkgroupsIndirect(indBuf, indOff);
			rec.dispatches++;
			if (splitPasses) { pass.end(); pass = null; }
		} else if (op === 1) {
			if (pass) { pass.end(); pass = null; }
			const src = objs[HEAPU32[uBase + ui++]];
			const dst = objs[HEAPU32[uBase + ui++]];
			const srcOff = HEAPF64[fBase + fi++];
			const dstOff = HEAPF64[fBase + fi++];
			const bytes = HEAPF64[fBase + fi++];
			if (src && dst) enc.copyBufferToBuffer(src, srcOff, dst, dstOff, bytes);
		} else if (op === 2) {
			if (pass) { pass.end(); pass = null; }
			const dst = objs[HEAPU32[uBase + ui++]];
			const dstOff = HEAPF64[fBase + fi++];
			const bytes = HEAPF64[fBase + fi++];
			if (dst) enc.clearBuffer(dst, dstOff, bytes);
		}
	}
	if (pass) { pass.end(); pass = null; }
	const cmd = enc.finish();
	rec.queue.submit([cmd]);
	rec.submissions++;
	return 1;
});

EM_ASYNC_JS(uint32_t, pxWebGpuJsWaitIdle, (uint32_t devId), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	await rec.queue.onSubmittedWorkDone();
	return 1;
});

EM_ASYNC_JS(uint32_t, pxWebGpuJsReadBuffer, (uint32_t devId, uint32_t bufId,
	double alignedOffset, double alignedSize, uint32_t shift, double bytes, void* dstHost), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	const buf = rec.objs[bufId >>> 0];
	if (!buf) return 0;
	try {
		await buf.mapAsync(GPUMapMode.READ, alignedOffset, alignedSize);
		const range = buf.getMappedRange(alignedOffset, alignedSize);
		const view = new Uint8Array(range, shift >>> 0, bytes);
		HEAPU8.set(view, Number(dstHost));
		buf.unmap();
		return 1;
	} catch (e) {
		rec.uncapturedErrors++;
		try { buf.unmap(); } catch (_e) {}
		console.error('[AVBD_WEBGPU_ERROR] readBuffer failed:', e);
		return 0;
	}
});

EM_JS(uint32_t, pxWebGpuJsBeginReadBuffer, (uint32_t devId, uint32_t bufId,
	double alignedOffset, double alignedSize, uint32_t shift, double bytes), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	const buf = rec.objs[bufId >>> 0];
	if (!buf) return 0;
	try {
		const id = rec.nextMapId++;
		const promise = buf.mapAsync(GPUMapMode.READ, alignedOffset, alignedSize);
		promise.catch(() => {});
		rec.pendingMaps.set(id, {
			buf: buf,
			promise: promise,
			alignedOffset: alignedOffset,
			alignedSize: alignedSize,
			shift: shift >>> 0,
			bytes: bytes
		});
		return id;
	} catch (e) {
		rec.uncapturedErrors++;
		console.error('[AVBD_WEBGPU_ERROR] beginReadBuffer failed:', e);
		return 0;
	}
});

EM_ASYNC_JS(uint32_t, pxWebGpuJsFinishReadBuffer, (uint32_t devId, uint32_t mapId, void* dstHost), {
	const st = globalThis.__pxWebGpuState;
	const rec = st ? st.devs.get(devId) : null;
	if (!rec) return 0;
	const id = mapId >>> 0;
	const entry = rec.pendingMaps.get(id);
	if (!entry) return 0;
	rec.pendingMaps.delete(id);
	try {
		await entry.promise;
		const dstAddr = Number(dstHost);
		if (dstAddr && entry.bytes > 0) {
			const range = entry.buf.getMappedRange(entry.alignedOffset, entry.alignedSize);
			const view = new Uint8Array(range, entry.shift, entry.bytes);
			HEAPU8.set(view, dstAddr);
		}
		entry.buf.unmap();
		return 1;
	} catch (e) {
		rec.uncapturedErrors++;
		try { entry.buf.unmap(); } catch (_e) {}
		console.error('[AVBD_WEBGPU_ERROR] finishReadBuffer failed:', e);
		return 0;
	}
});

} // namespace

WebGpuComputeDevice::WebGpuComputeDevice() = default;

WebGpuComputeDevice::~WebGpuComputeDevice()
{
	release();
}

bool WebGpuComputeDevice::initialize()
{
	if(mImpl && mImpl->jsDevId) return true;
	release();

	double limits[6] = {};
	uint32_t flags[3] = { 0u, 0u, 1u };
	const uint32_t devId = pxWebGpuJsInit(
		mDeviceName, static_cast<int>(sizeof(mDeviceName)),
		mBackendName, static_cast<int>(sizeof(mBackendName)),
		limits, flags);
	if(!devId)
		return false;

	mImpl = new Impl();
	mImpl->jsDevId = devId;
	mImpl->tapeU32.reserve(4096u);
	mImpl->tapeF64.reserve(256u);
	mDevice = static_cast<uint64_t>(devId);
	mMinStorageOffsetAlign = limits[0] > 0.0 ? static_cast<size_t>(limits[0]) : 256u;
	mMinUniformOffsetAlign = limits[1] > 0.0 ? static_cast<size_t>(limits[1]) : 256u;
	mMaxStorageBindingSize = limits[2] > 0.0 ? static_cast<size_t>(limits[2]) : 134217728u;
	mMaxWorkGroupInvocations = static_cast<uint32_t>(limits[3]);
	mMaxSharedMemorySize = static_cast<uint32_t>(limits[4]);
	mMaxStorageBuffers = static_cast<uint32_t>(limits[5]);
	mSupportsNativeSubgroups = (flags[0] != 0u);
	mIsIntegrated = (flags[1] != 0u);
	mSupportsAtomicCas = (flags[2] != 0u);
	mErrorCount = pxWebGpuJsGetErrorCount(devId);
	return true;
}

void WebGpuComputeDevice::release()
{
	if(!mImpl) return;
	if(mImpl->jsDevId)
		pxWebGpuJsRelease(mImpl->jsDevId);
	delete mImpl;
	mImpl = nullptr;
	mDevice = 0;
	mSupportsNativeSubgroups = false;
	mSupportsAtomicCas = true;
}

bool WebGpuComputeDevice::createBuffer(WebGpuBuffer& out, size_t bytes, uint32_t usageFlags)
{
	if(!mImpl || !mImpl->jsDevId) return false;
	const size_t allocSize = bytes < 256 ? 256 : ((bytes + 15u) & ~size_t(15u));
	uint32_t jsUsage = 0u;
	if(usageFlags & eStorage) jsUsage |= 0x0080u; // GPUBufferUsage.STORAGE
	if(usageFlags & eUniform) jsUsage |= 0x0040u; // GPUBufferUsage.UNIFORM
	if(usageFlags & eCopySrc) jsUsage |= 0x0004u; // GPUBufferUsage.COPY_SRC
	if(usageFlags & eCopyDst) jsUsage |= 0x0008u; // GPUBufferUsage.COPY_DST
	if(usageFlags & eMapRead) jsUsage |= 0x0001u; // GPUBufferUsage.MAP_READ
	if(usageFlags & eIndirect) jsUsage |= 0x0100u; // GPUBufferUsage.INDIRECT
	const uint32_t id = pxWebGpuJsCreateBuffer(mImpl->jsDevId, static_cast<double>(allocSize), jsUsage);
	mErrorCount = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	if(!id) return false;
	out.handle = static_cast<uint64_t>(id);
	out.size = allocSize;
	return true;
}

void WebGpuComputeDevice::destroyBuffer(WebGpuBuffer& buf)
{
	if(mImpl && mImpl->jsDevId && buf.handle)
		pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(buf.handle), 1u);
	buf = WebGpuBuffer();
}

void WebGpuComputeDevice::exportArenaBuffer(const WebGpuBuffer& buf)
{
	if(!mImpl || !mImpl->jsDevId || !buf.handle) return;
	pxWebGpuJsExportArenaBuffer(mImpl->jsDevId, static_cast<uint32_t>(buf.handle), static_cast<double>(buf.size));
}

bool WebGpuComputeDevice::createPipelineSet(const WebGpuKernelDesc* kernels, uint32_t entryCount,
	uint32_t uniformBindingSize, WebGpuPipelineSet& out)
{
	if(!mImpl || !mImpl->jsDevId || !kernels || entryCount > WebGpuPipelineSet::kMaxEntries)
		return false;
	out = WebGpuPipelineSet();
	out.entryCount = entryCount;
	out.uniformBindingSize = (uniformBindingSize + 255u) & ~255u;

	const uint32_t prevErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	for(uint32_t e = 0; e < entryCount; ++e)
	{
		const auto& k = kernels[e];
		if(!k.wgslCode || !k.entryName) continue;
		if(k.bindingCount > WebGpuPipelineSet::kMaxSlotsPerKernel)
		{
			destroyPipelineSet(out);
			return false;
		}
		uint32_t flatSlots[WebGpuPipelineSet::kMaxSlotsPerKernel * 5] = {};
		for(uint32_t s = 0; s < k.bindingCount; ++s)
		{
			out.slots[e][s] = k.bindings[s];
			flatSlots[s * 5 + 0] = k.bindings[s].group;
			flatSlots[s * 5 + 1] = k.bindings[s].binding;
			flatSlots[s * 5 + 2] = k.bindings[s].slot;
			flatSlots[s * 5 + 3] = k.bindings[s].isUniform ? 1u : 0u;
			flatSlots[s * 5 + 4] = k.bindings[s].uniformSlot;
		}
		out.slotCounts[e] = k.bindingCount;
		uint32_t outIds[5] = {};
		uint32_t dynInfo[3] = {};
		if(!pxWebGpuJsCreatePipelineEntry(mImpl->jsDevId, k.entryName, k.wgslCode,
			k.bindingCount, flatSlots, outIds, dynInfo))
		{
			destroyPipelineSet(out);
			return false;
		}
		out.shaderModules[e] = outIds[0];
		out.bgl0[e] = outIds[1];
		out.bgl1[e] = outIds[2];
		out.pipeLayouts[e] = outIds[3];
		out.pipelines[e] = outIds[4];
		out.bgl0DynamicCount[e] = dynInfo[0];
		out.bgl0DynSlotOrder[e][0] = static_cast<uint8_t>(dynInfo[1]);
		out.bgl0DynSlotOrder[e][1] = static_cast<uint8_t>(dynInfo[2]);
	}
	const uint32_t curErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	mErrorCount = curErrs;
	if(curErrs != prevErrs)
	{
		destroyPipelineSet(out);
		return false;
	}
	return true;
}

bool WebGpuComputeDevice::createPipelineSetsBatch(const WebGpuKernelDesc* kernels, const uint32_t* uniformBindingSizes,
	WebGpuPipelineSet* outs, uint32_t count)
{
	if(!mImpl || !mImpl->jsDevId) return false;
	if(!count) return true;
	if(!kernels || !uniformBindingSizes || !outs) return false;

	std::string entryBlob;
	std::string wgslBlob;
	std::vector<uint32_t> entryOffs(count, 0u);
	std::vector<uint32_t> wgslOffs(count, 0u);
	std::vector<uint32_t> slotCounts(count, 0u);
	std::vector<uint32_t> slotBaseOffs(count, 0u);
	std::vector<uint32_t> flatSlots;
	flatSlots.reserve(count * 20u);

	for(uint32_t i = 0; i < count; ++i)
	{
		outs[i] = WebGpuPipelineSet();
		outs[i].entryCount = 1u;
		outs[i].uniformBindingSize = (uniformBindingSizes[i] + 255u) & ~255u;
		const auto& k = kernels[i];
		if(!k.entryName || !k.wgslCode || k.bindingCount > WebGpuPipelineSet::kMaxSlotsPerKernel)
			return false;
		entryOffs[i] = static_cast<uint32_t>(entryBlob.size());
		entryBlob.append(k.entryName);
		entryBlob.push_back('\0');
		wgslOffs[i] = static_cast<uint32_t>(wgslBlob.size());
		wgslBlob.append(k.wgslCode);
		wgslBlob.push_back('\0');
		slotCounts[i] = k.bindingCount;
		slotBaseOffs[i] = static_cast<uint32_t>(flatSlots.size() / 5u);
		outs[i].slotCounts[0] = k.bindingCount;
		for(uint32_t s = 0; s < k.bindingCount; ++s)
		{
			outs[i].slots[0][s] = k.bindings[s];
			flatSlots.push_back(k.bindings[s].group);
			flatSlots.push_back(k.bindings[s].binding);
			flatSlots.push_back(k.bindings[s].slot);
			flatSlots.push_back(k.bindings[s].isUniform ? 1u : 0u);
			flatSlots.push_back(k.bindings[s].uniformSlot);
		}
	}

	std::vector<uint32_t> outIds(count * 5u, 0u);
	std::vector<uint32_t> outDynInfos(count * 3u, 0u);
	const uint32_t prevErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	const bool ok = pxWebGpuJsCreatePipelinesBatch(
		mImpl->jsDevId, count,
		entryBlob.data(), entryOffs.data(),
		wgslBlob.data(), wgslOffs.data(),
		slotCounts.data(), slotBaseOffs.data(),
		flatSlots.empty() ? nullptr : flatSlots.data(),
		outIds.data(), outDynInfos.data()) != 0u;
	const uint32_t curErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	mErrorCount = curErrs;
	if(!ok || curErrs != prevErrs)
	{
		for(uint32_t i = 0; i < count; ++i)
		{
			outs[i].shaderModules[0] = outIds[i * 5u + 0u];
			outs[i].bgl0[0] = outIds[i * 5u + 1u];
			outs[i].bgl1[0] = outIds[i * 5u + 2u];
			outs[i].pipeLayouts[0] = outIds[i * 5u + 3u];
			outs[i].pipelines[0] = outIds[i * 5u + 4u];
			destroyPipelineSet(outs[i]);
		}
		return false;
	}
	for(uint32_t i = 0; i < count; ++i)
	{
		outs[i].shaderModules[0] = outIds[i * 5u + 0u];
		outs[i].bgl0[0] = outIds[i * 5u + 1u];
		outs[i].bgl1[0] = outIds[i * 5u + 2u];
		outs[i].pipeLayouts[0] = outIds[i * 5u + 3u];
		outs[i].pipelines[0] = outIds[i * 5u + 4u];
		outs[i].bgl0DynamicCount[0] = outDynInfos[i * 3u + 0u];
		outs[i].bgl0DynSlotOrder[0][0] = static_cast<uint8_t>(outDynInfos[i * 3u + 1u]);
		outs[i].bgl0DynSlotOrder[0][1] = static_cast<uint8_t>(outDynInfos[i * 3u + 2u]);
	}
	return true;
}

void WebGpuComputeDevice::destroyPipelineSet(WebGpuPipelineSet& set)
{
	if(!mImpl || !mImpl->jsDevId)
	{
		set = WebGpuPipelineSet();
		return;
	}
	for(uint32_t e = 0; e < WebGpuPipelineSet::kMaxEntries; ++e)
	{
		if(set.bg0[e]) pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.bg0[e]), 0u);
		if(set.bg1[e]) pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.bg1[e]), 0u);
		if(set.pipelines[e]) pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.pipelines[e]), 0u);
		if(set.pipeLayouts[e]) pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.pipeLayouts[e]), 0u);
		if(set.bgl0[e]) pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.bgl0[e]), 0u);
		if(set.bgl1[e]) pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.bgl1[e]), 0u);
		if(set.shaderModules[e]) pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.shaderModules[e]), 0u);
	}
	set = WebGpuPipelineSet();
}

bool WebGpuComputeDevice::updateBindGroups(WebGpuPipelineSet& set, const WebGpuBuffer& uniformBuf,
	const WebGpuBufferBinding* storageSlots, uint32_t storageSlotCount,
	const WebGpuBufferBinding* extraGroup0Slots, uint32_t extraGroup0Base, uint32_t extraGroup0Count)
{
	const WebGpuBuffer noGlobal;
	return updateBindGroups(set, uniformBuf, noGlobal, storageSlots, storageSlotCount,
		extraGroup0Slots, extraGroup0Base, extraGroup0Count);
}

bool WebGpuComputeDevice::updateBindGroups(WebGpuPipelineSet& set, const WebGpuBuffer& uniformBuf,
	const WebGpuBuffer& globalUniformBuf,
	const WebGpuBufferBinding* storageSlots, uint32_t storageSlotCount,
	const WebGpuBufferBinding* extraGroup0Slots, uint32_t extraGroup0Base, uint32_t extraGroup0Count)
{
	if(!mImpl || !mImpl->jsDevId || !uniformBuf.handle) return false;
	for(uint32_t e = 0; e < set.entryCount; ++e)
	{
		if(!set.pipelines[e]) continue;
		if(set.bg0[e]) { pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.bg0[e]), 0u); set.bg0[e] = 0; }
		if(set.bg1[e]) { pxWebGpuJsDestroyObj(mImpl->jsDevId, static_cast<uint32_t>(set.bg1[e]), 0u); set.bg1[e] = 0; }

		uint32_t bgU32[WebGpuPipelineSet::kMaxSlotsPerKernel * 3] = {};
		double bgF64[WebGpuPipelineSet::kMaxSlotsPerKernel * 2] = {};
		const uint32_t sc = set.slotCounts[e];
		for(uint32_t s = 0; s < sc; ++s)
		{
			const auto& slot = set.slots[e][s];
			bgU32[s * 3 + 0] = slot.group;
			bgU32[s * 3 + 1] = slot.binding;
			if(slot.isUniform)
			{
				const WebGpuBuffer& ub = (slot.uniformSlot == 1u && globalUniformBuf.handle)
					? globalUniformBuf : uniformBuf;
				const double targetBindSize = (slot.uniformSlot == 1u)
					? 256.0
					: static_cast<double>(set.uniformBindingSize);
				bgU32[s * 3 + 2] = static_cast<uint32_t>(ub.handle);
				bgF64[s * 2 + 0] = 0.0;
				bgF64[s * 2 + 1] = (ub.size > 0u && static_cast<double>(ub.size) < targetBindSize)
					? static_cast<double>(ub.size) : targetBindSize;
			}
			else
			{
				const WebGpuBufferBinding* b = nullptr;
				if(slot.slot < storageSlotCount) b = &storageSlots[slot.slot];
				else if(slot.slot >= extraGroup0Base && slot.slot < extraGroup0Base + extraGroup0Count)
					b = &extraGroup0Slots[slot.slot - extraGroup0Base];
				if(!b || !b->buffer || !b->buffer->handle || b->offset >= b->buffer->size) return false;
				const size_t avail = b->buffer->size - b->offset;
				const size_t r = b->range ? (b->range < avail ? b->range : avail) : avail;
				bgU32[s * 3 + 2] = static_cast<uint32_t>(b->buffer->handle);
				bgF64[s * 2 + 0] = static_cast<double>(b->offset);
				bgF64[s * 2 + 1] = static_cast<double>((r + 3u) & ~size_t(3u));
			}
		}
		uint32_t outBg[2] = {};
		if(!pxWebGpuJsCreateBindGroups(mImpl->jsDevId,
			static_cast<uint32_t>(set.bgl0[e]), static_cast<uint32_t>(set.bgl1[e]),
			sc, bgU32, bgF64, outBg))
			return false;
		set.bg0[e] = outBg[0];
		set.bg1[e] = outBg[1];
	}
	return true;
}

bool WebGpuComputeDevice::writeBuffer(const WebGpuBuffer& dst, size_t offset, const void* data, size_t bytes)
{
	if(!mImpl || !mImpl->jsDevId || !dst.handle) return false;
	if(!bytes) return true;
	if(!data || offset + bytes > dst.size) return false;
	const uint32_t id = static_cast<uint32_t>(dst.handle);
	const size_t full = bytes & ~size_t(3u);
	if(full)
		pxWebGpuJsWriteBuffer(mImpl->jsDevId, id, static_cast<double>(offset), data, static_cast<double>(full));
	if(full < bytes)
	{
		if(offset + full + 4u > dst.size) return false;
		uint8_t tail[4] = {};
		std::memcpy(tail, static_cast<const uint8_t*>(data) + full, bytes - full);
		pxWebGpuJsWriteBuffer(mImpl->jsDevId, id, static_cast<double>(offset + full), tail, 4.0);
	}
	return true;
}

bool WebGpuComputeDevice::beginCommands()
{
	if(!mImpl || !mImpl->jsDevId) return false;
	mImpl->recording = true;
	mImpl->inComputePass = false;
	mImpl->tapeU32.clear();
	mImpl->tapeF64.clear();
	return true;
}

void WebGpuComputeDevice::cmdCopyBuffer(const WebGpuBuffer& src, size_t srcOffset,
	const WebGpuBuffer& dst, size_t dstOffset, size_t bytes)
{
	if(!mImpl || !mImpl->recording || !bytes) return;
	const size_t aligned = (bytes + 3u) & ~size_t(3u);
	mImpl->inComputePass = false;
	mImpl->tapeU32.push_back(1u);
	mImpl->tapeU32.push_back(static_cast<uint32_t>(src.handle));
	mImpl->tapeU32.push_back(static_cast<uint32_t>(dst.handle));
	mImpl->tapeF64.push_back(static_cast<double>(srcOffset));
	mImpl->tapeF64.push_back(static_cast<double>(dstOffset));
	mImpl->tapeF64.push_back(static_cast<double>(aligned));
}

void WebGpuComputeDevice::cmdClearBuffer(const WebGpuBuffer& dst, size_t dstOffset, size_t bytes)
{
	if(!mImpl || !mImpl->recording || !dst.handle || !bytes) return;
	if((dstOffset & 3u) != 0u || (bytes & 3u) != 0u) return;
	mImpl->inComputePass = false;
	mImpl->tapeU32.push_back(2u);
	mImpl->tapeU32.push_back(static_cast<uint32_t>(dst.handle));
	mImpl->tapeF64.push_back(static_cast<double>(dstOffset));
	mImpl->tapeF64.push_back(static_cast<double>(bytes));
}

bool WebGpuComputeDevice::beginComputePass()
{
	if(!mImpl || !mImpl->recording) return false;
	mImpl->inComputePass = true;
	return true;
}

void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
	uint32_t groupCountX, uint32_t uniformDynamicOffset)
{
	cmdDispatch(set, entryIndex, groupCountX, 1u, 1u, uniformDynamicOffset);
}

void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
	uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
	uint32_t uniformDynamicOffset)
{
	cmdDispatch(set, entryIndex, groupCountX, groupCountY, groupCountZ, uniformDynamicOffset, 0u);
}

void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
	uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
	uint32_t uniformDynamicOffset, uint32_t globalDynamicOffset)
{
	if(!mImpl || !mImpl->recording || !groupCountX || !groupCountY || !groupCountZ ||
		entryIndex >= set.entryCount || !set.pipelines[entryIndex])
		return;
	uint32_t dynOffsets[2] = {};
	const uint32_t dynCount = set.bgl0DynamicCount[entryIndex];
	for(uint32_t d = 0; d < dynCount && d < 2u; ++d)
		dynOffsets[d] = (set.bgl0DynSlotOrder[entryIndex][d] == 1u) ? globalDynamicOffset : uniformDynamicOffset;
	mImpl->tapeU32.push_back(3u);
	mImpl->tapeU32.push_back(static_cast<uint32_t>(set.pipelines[entryIndex]));
	mImpl->tapeU32.push_back(static_cast<uint32_t>(set.bg0[entryIndex]));
	mImpl->tapeU32.push_back(static_cast<uint32_t>(set.bg1[entryIndex]));
	mImpl->tapeU32.push_back(groupCountX);
	mImpl->tapeU32.push_back(groupCountY);
	mImpl->tapeU32.push_back(groupCountZ);
	mImpl->tapeU32.push_back(dynCount);
	mImpl->tapeU32.push_back(dynOffsets[0]);
	mImpl->tapeU32.push_back(dynOffsets[1]);
}

void WebGpuComputeDevice::cmdDispatchIndirect(const WebGpuPipelineSet& set, uint32_t entryIndex,
	const WebGpuBuffer& indirectBuf, uint64_t indirectOffset,
	uint32_t uniformDynamicOffset, uint32_t globalDynamicOffset)
{
	if(!mImpl || !mImpl->recording || !indirectBuf.handle ||
		entryIndex >= set.entryCount || !set.pipelines[entryIndex])
		return;
	uint32_t dynOffsets[2] = {};
	const uint32_t dynCount = set.bgl0DynamicCount[entryIndex];
	for(uint32_t d = 0; d < dynCount && d < 2u; ++d)
		dynOffsets[d] = (set.bgl0DynSlotOrder[entryIndex][d] == 1u) ? globalDynamicOffset : uniformDynamicOffset;
	mImpl->tapeU32.push_back(4u);
	mImpl->tapeU32.push_back(static_cast<uint32_t>(set.pipelines[entryIndex]));
	mImpl->tapeU32.push_back(static_cast<uint32_t>(set.bg0[entryIndex]));
	mImpl->tapeU32.push_back(static_cast<uint32_t>(set.bg1[entryIndex]));
	mImpl->tapeU32.push_back(static_cast<uint32_t>(indirectBuf.handle));
	mImpl->tapeU32.push_back(dynCount);
	mImpl->tapeU32.push_back(dynOffsets[0]);
	mImpl->tapeU32.push_back(dynOffsets[1]);
	mImpl->tapeF64.push_back(static_cast<double>(indirectOffset));
}

void WebGpuComputeDevice::endComputePass()
{
	if(!mImpl) return;
	mImpl->inComputePass = false;
}

bool WebGpuComputeDevice::hasPendingWork() const
{
	if(!mImpl || !mImpl->jsDevId) return false;
	return mImpl->recording || mImpl->hasPendingSubmission;
}

bool WebGpuComputeDevice::submitAsync()
{
	if(!mImpl || !mImpl->jsDevId || !mImpl->recording) return false;
	const uint32_t prevErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	const bool ok = pxWebGpuJsSubmitTape(
		mImpl->jsDevId,
		mImpl->tapeU32.data(),
		static_cast<uint32_t>(mImpl->tapeU32.size()),
		mImpl->tapeF64.data()) != 0u;
	mImpl->recording = false;
	mImpl->inComputePass = false;
	mImpl->tapeU32.clear();
	mImpl->tapeF64.clear();
	if(!ok)
	{
		mErrorCount = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
		return false;
	}
	mImpl->hasPendingSubmission = true;
	const uint32_t curErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	mErrorCount = curErrs;
	return curErrs == prevErrs;
}

bool WebGpuComputeDevice::waitIdle()
{
	if(!mImpl || !mImpl->jsDevId) return false;
	if(mImpl->recording && !submitAsync())
		return false;
	if(mImpl->hasPendingSubmission)
	{
		const uint32_t prevErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
		if(!pxWebGpuJsWaitIdle(mImpl->jsDevId))
			return false;
		mImpl->hasPendingSubmission = false;
		const uint32_t curErrs = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
		mErrorCount = curErrs;
		return curErrs == prevErrs;
	}
	return true;
}

bool WebGpuComputeDevice::submitAndWait()
{
	return submitAsync() && waitIdle();
}

bool WebGpuComputeDevice::readBuffer(const WebGpuBuffer& readbackSrc, size_t offset, void* dstHost, size_t bytes)
{
	if(!mImpl || !mImpl->jsDevId || !readbackSrc.handle) return false;
	if(!bytes) return true;
	if(!dstHost || offset + bytes > readbackSrc.size) return false;
	if(mImpl->recording && !submitAsync())
		return false;
	mImpl->hasPendingSubmission = false;

	const size_t alignedOffset = offset & ~size_t(7u);
	const uint32_t shift = static_cast<uint32_t>(offset - alignedOffset);
	const size_t alignedSize = ((bytes + shift + 3u) & ~size_t(3u));
	if(alignedOffset + alignedSize > readbackSrc.size) return false;

	const bool ok = pxWebGpuJsReadBuffer(mImpl->jsDevId,
		static_cast<uint32_t>(readbackSrc.handle),
		static_cast<double>(alignedOffset),
		static_cast<double>(alignedSize),
		shift,
		static_cast<double>(bytes),
		dstHost) != 0u;
	mErrorCount = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	return ok;
}

uint32_t WebGpuComputeDevice::beginReadBuffer(const WebGpuBuffer& readbackSrc, size_t offset, size_t bytes)
{
	if(!mImpl || !mImpl->jsDevId || !readbackSrc.handle || !bytes) return 0u;
	if(offset + bytes > readbackSrc.size) return 0u;
	if(mImpl->recording && !submitAsync())
		return 0u;
	const size_t alignedOffset = offset & ~size_t(7u);
	const uint32_t shift = static_cast<uint32_t>(offset - alignedOffset);
	const size_t alignedSize = ((bytes + shift + 3u) & ~size_t(3u));
	if(alignedOffset + alignedSize > readbackSrc.size) return 0u;

	const uint32_t id = pxWebGpuJsBeginReadBuffer(mImpl->jsDevId,
		static_cast<uint32_t>(readbackSrc.handle),
		static_cast<double>(alignedOffset),
		static_cast<double>(alignedSize),
		shift,
		static_cast<double>(bytes));
	mErrorCount = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	return id;
}

bool WebGpuComputeDevice::finishReadBuffer(uint32_t pendingHandle, void* dstHost)
{
	if(!mImpl || !mImpl->jsDevId || !pendingHandle) return false;
	const bool ok = pxWebGpuJsFinishReadBuffer(mImpl->jsDevId, pendingHandle, dstHost) != 0u;
	mImpl->hasPendingSubmission = false;
	mErrorCount = pxWebGpuJsGetErrorCount(mImpl->jsDevId);
	return ok;
}

} } // namespace physx::gpudevice

#else // !defined(__EMSCRIPTEN__)

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define WGPU_SKIP_DECLARATIONS
#include <webgpu/wgpu.h>

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace physx { namespace gpudevice {

namespace {
template <typename T>
uint64_t toU64(T h)
{
	return reinterpret_cast<uint64_t>(h);
}

template <typename T>
T fromU64(uint64_t v)
{
	return reinterpret_cast<T>(v);
}

void copyStringView(char* dst, size_t dstBytes, WGPUStringView sv)
{
	if(!dst || !dstBytes) return;
	dst[0] = '\0';
	if(!sv.data) return;
	const size_t rawLen = (sv.length == WGPU_STRLEN) ? std::strlen(sv.data) : sv.length;
	const size_t n = rawLen < (dstBytes - 1) ? rawLen : (dstBytes - 1);
	if(n) std::memcpy(dst, sv.data, n);
	dst[n] = '\0';
}

bool eqInsensitive(const char* a, const char* b)
{
	if(!a || !b) return false;
	while(*a && *b)
	{
		if(std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b)))
			return false;
		++a;
		++b;
	}
	return *a == '\0' && *b == '\0';
}

bool containsInsensitive(const char* haystack, const char* needle)
{
	if(!needle || !needle[0]) return true;
	if(!haystack) return false;
	const size_t nlen = std::strlen(needle);
	for(const char* p = haystack; *p; ++p)
	{
		size_t k = 0;
		while(k < nlen && p[k] &&
			std::tolower(static_cast<unsigned char>(p[k])) == std::tolower(static_cast<unsigned char>(needle[k])))
			++k;
		if(k == nlen) return true;
	}
	return false;
}

const char* backendTypeName(WGPUBackendType t)
{
	switch(t)
	{
	case WGPUBackendType_D3D12: return "dx12";
	case WGPUBackendType_Vulkan: return "vulkan";
	case WGPUBackendType_Metal: return "metal";
	case WGPUBackendType_D3D11: return "d3d11";
	case WGPUBackendType_OpenGL: return "gl";
	case WGPUBackendType_OpenGLES: return "gles";
	default: return "unknown";
	}
}

#if defined(_WIN32)
using LibHandle = HMODULE;

static void pxWebGpuModuleAnchor() {}

LibHandle openWebGpuLoader()
{
	const char* overridePath = std::getenv("PHYSX_WEBGPU_DLL");
	if(overridePath && overridePath[0])
	{
		if(LibHandle h = LoadLibraryA(overridePath)) return h;
	}
	HMODULE selfMod = nullptr;
	if(GetModuleHandleExA(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		reinterpret_cast<LPCSTR>(&pxWebGpuModuleAnchor), &selfMod) && selfMod)
	{
		char modPath[MAX_PATH] = {};
		const DWORD len = GetModuleFileNameA(selfMod, modPath, MAX_PATH);
		if(len > 0 && len < MAX_PATH)
		{
			char* slash = std::strrchr(modPath, '\\');
			if(!slash) slash = std::strrchr(modPath, '/');
			if(slash && size_t(slash - modPath) + 20 < MAX_PATH)
			{
				std::strcpy(slash + 1, "wgpu_native.dll");
				if(LibHandle h = LoadLibraryA(modPath)) return h;
			}
		}
	}
	return LoadLibraryA("wgpu_native.dll");
}

void closeWebGpuLoader(LibHandle h) { if(h) FreeLibrary(h); }
void* loadSymbol(LibHandle h, const char* name) { return reinterpret_cast<void*>(GetProcAddress(h, name)); }
#else
using LibHandle = void*;

LibHandle openWebGpuLoader()
{
	const char* overridePath = std::getenv("PHYSX_WEBGPU_DLL");
	if(overridePath && overridePath[0])
	{
		if(void* h = dlopen(overridePath, RTLD_NOW | RTLD_LOCAL)) return h;
	}
	void* h = dlopen("libwgpu_native.so", RTLD_NOW | RTLD_LOCAL);
	if(!h) h = dlopen("libwgpu_native.dylib", RTLD_NOW | RTLD_LOCAL);
	return h;
}

void closeWebGpuLoader(LibHandle h) { if(h) dlclose(h); }
void* loadSymbol(LibHandle h, const char* name) { return dlsym(h, name); }
#endif

typedef size_t (*PFN_wgpuInstanceEnumerateAdapters)(WGPUInstance instance, WGPUInstanceEnumerateAdapterOptions const* options, WGPUAdapter* adapters);
typedef WGPUSubmissionIndex (*PFN_wgpuQueueSubmitForIndex)(WGPUQueue queue, size_t commandCount, WGPUCommandBuffer const* commands);
typedef WGPUBool (*PFN_wgpuDevicePoll)(WGPUDevice device, WGPUBool wait, WGPUSubmissionIndex const* submissionIndex);

struct RequestDeviceResult
{
	bool done = false;
	WGPURequestDeviceStatus status = WGPURequestDeviceStatus_Error;
	WGPUDevice device = nullptr;
};

void WGPU_FUNCTION_ATTRIBUTE onRequestDevice(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView, void* userdata1, void*)
{
	auto* out = static_cast<RequestDeviceResult*>(userdata1);
	if(!out) return;
	out->status = status;
	out->device = device;
	out->done = true;
}

struct MapAsyncResult
{
	bool done = false;
	WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
};

void WGPU_FUNCTION_ATTRIBUTE onMapAsync(WGPUMapAsyncStatus status, WGPUStringView, void* userdata1, void*)
{
	auto* out = static_cast<MapAsyncResult*>(userdata1);
	if(!out) return;
	out->status = status;
	out->done = true;
}

void WGPU_FUNCTION_ATTRIBUTE onUncapturedError(WGPUDevice const*, WGPUErrorType type, WGPUStringView message, void* userdata1, void*)
{
	auto* counter = static_cast<std::atomic<uint32_t>*>(userdata1);
	if(!counter) return;
	const uint32_t count = ++(*counter);
	if(count <= 8)
	{
		char buf[512] = {};
		copyStringView(buf, sizeof(buf), message);
		std::fprintf(stderr, "[AVBD_WEBGPU_ERROR] type=%d msg=%s\n", static_cast<int>(type), buf);
	}
}

void WGPU_FUNCTION_ATTRIBUTE onDeviceLost(WGPUDevice const*, WGPUDeviceLostReason reason, WGPUStringView message, void* userdata1, void*)
{
	if(reason == WGPUDeviceLostReason_Destroyed || reason == WGPUDeviceLostReason_CallbackCancelled)
		return;
	auto* counter = static_cast<std::atomic<uint32_t>*>(userdata1);
	if(counter)
		++(*counter);
	char buf[512] = {};
	copyStringView(buf, sizeof(buf), message);
	std::fprintf(stderr, "[AVBD_WEBGPU_DEVICE_LOST] reason=%d msg=%s\n", static_cast<int>(reason), buf);
	std::fflush(stderr);
}
} // namespace

struct WebGpuComputeDevice::Impl
{
	LibHandle loader = nullptr;
	WGPUInstance instance = nullptr;
	WGPUAdapter adapter = nullptr;
	WGPUDevice device = nullptr;
	WGPUQueue queue = nullptr;
	WGPUCommandEncoder cmdEncoder = nullptr;
	WGPUComputePassEncoder computePass = nullptr;
	WGPUSubmissionIndex lastSubmissionIndex{};
	bool hasPendingSubmission = false;
	std::atomic<uint32_t> uncapturedErrors{0};

	WGPUProcCreateInstance pCreateInstance = nullptr;
	WGPUProcInstanceRelease pInstanceRelease = nullptr;
	WGPUProcInstanceProcessEvents pInstanceProcessEvents = nullptr;
	PFN_wgpuInstanceEnumerateAdapters pInstanceEnumerateAdapters = nullptr;
	WGPUProcAdapterRelease pAdapterRelease = nullptr;
	WGPUProcAdapterGetInfo pAdapterGetInfo = nullptr;
	WGPUProcAdapterGetLimits pAdapterGetLimits = nullptr;
	WGPUProcAdapterInfoFreeMembers pAdapterInfoFreeMembers = nullptr;
	WGPUProcAdapterRequestDevice pAdapterRequestDevice = nullptr;
	WGPUProcDeviceRelease pDeviceRelease = nullptr;
	WGPUProcDeviceGetQueue pDeviceGetQueue = nullptr;
	WGPUProcDeviceGetLimits pDeviceGetLimits = nullptr;
	WGPUProcDeviceCreateBuffer pDeviceCreateBuffer = nullptr;
	WGPUProcBufferDestroy pBufferDestroy = nullptr;
	WGPUProcBufferRelease pBufferRelease = nullptr;
	WGPUProcBufferMapAsync pBufferMapAsync = nullptr;
	WGPUProcBufferGetConstMappedRange pBufferGetConstMappedRange = nullptr;
	WGPUProcBufferUnmap pBufferUnmap = nullptr;
	WGPUProcDeviceCreateShaderModule pDeviceCreateShaderModule = nullptr;
	WGPUProcShaderModuleRelease pShaderModuleRelease = nullptr;
	WGPUProcDeviceCreateBindGroupLayout pDeviceCreateBindGroupLayout = nullptr;
	WGPUProcBindGroupLayoutRelease pBindGroupLayoutRelease = nullptr;
	WGPUProcDeviceCreatePipelineLayout pDeviceCreatePipelineLayout = nullptr;
	WGPUProcPipelineLayoutRelease pPipelineLayoutRelease = nullptr;
	WGPUProcDeviceCreateComputePipeline pDeviceCreateComputePipeline = nullptr;
	WGPUProcComputePipelineRelease pComputePipelineRelease = nullptr;
	WGPUProcDeviceCreateBindGroup pDeviceCreateBindGroup = nullptr;
	WGPUProcBindGroupRelease pBindGroupRelease = nullptr;
	WGPUProcDeviceCreateCommandEncoder pDeviceCreateCommandEncoder = nullptr;
	WGPUProcCommandEncoderRelease pCommandEncoderRelease = nullptr;
	WGPUProcCommandEncoderCopyBufferToBuffer pCommandEncoderCopyBufferToBuffer = nullptr;
	WGPUProcCommandEncoderClearBuffer pCommandEncoderClearBuffer = nullptr;
	WGPUProcCommandEncoderBeginComputePass pCommandEncoderBeginComputePass = nullptr;
	WGPUProcCommandEncoderFinish pCommandEncoderFinish = nullptr;
	WGPUProcComputePassEncoderSetPipeline pComputePassEncoderSetPipeline = nullptr;
	WGPUProcComputePassEncoderSetBindGroup pComputePassEncoderSetBindGroup = nullptr;
	WGPUProcComputePassEncoderDispatchWorkgroups pComputePassEncoderDispatchWorkgroups = nullptr;
	WGPUProcComputePassEncoderDispatchWorkgroupsIndirect pComputePassEncoderDispatchWorkgroupsIndirect = nullptr;
	WGPUProcComputePassEncoderEnd pComputePassEncoderEnd = nullptr;
	WGPUProcComputePassEncoderRelease pComputePassEncoderRelease = nullptr;
	WGPUProcCommandBufferRelease pCommandBufferRelease = nullptr;
	WGPUProcQueueWriteBuffer pQueueWriteBuffer = nullptr;
	WGPUProcQueueSubmit pQueueSubmit = nullptr;
	WGPUProcQueueRelease pQueueRelease = nullptr;
	PFN_wgpuQueueSubmitForIndex pQueueSubmitForIndex = nullptr;
	PFN_wgpuDevicePoll pDevicePoll = nullptr;
};

WebGpuComputeDevice::WebGpuComputeDevice() = default;

WebGpuComputeDevice::~WebGpuComputeDevice()
{
	release();
}

bool WebGpuComputeDevice::initialize()
{
	if(mImpl && mImpl->device) return true;
	release();

	mImpl = new Impl();
	mImpl->loader = openWebGpuLoader();
	if(!mImpl->loader)
	{
		release();
		return false;
	}

#define LOAD_WGPU(field, type, symbol) \
	mImpl->field = reinterpret_cast<type>(loadSymbol(mImpl->loader, symbol)); \
	if(!mImpl->field) { release(); return false; }

	LOAD_WGPU(pCreateInstance, WGPUProcCreateInstance, "wgpuCreateInstance")
	LOAD_WGPU(pInstanceRelease, WGPUProcInstanceRelease, "wgpuInstanceRelease")
	LOAD_WGPU(pInstanceProcessEvents, WGPUProcInstanceProcessEvents, "wgpuInstanceProcessEvents")
	LOAD_WGPU(pInstanceEnumerateAdapters, PFN_wgpuInstanceEnumerateAdapters, "wgpuInstanceEnumerateAdapters")
	LOAD_WGPU(pAdapterRelease, WGPUProcAdapterRelease, "wgpuAdapterRelease")
	LOAD_WGPU(pAdapterGetInfo, WGPUProcAdapterGetInfo, "wgpuAdapterGetInfo")
	LOAD_WGPU(pAdapterGetLimits, WGPUProcAdapterGetLimits, "wgpuAdapterGetLimits")
	LOAD_WGPU(pAdapterInfoFreeMembers, WGPUProcAdapterInfoFreeMembers, "wgpuAdapterInfoFreeMembers")
	LOAD_WGPU(pAdapterRequestDevice, WGPUProcAdapterRequestDevice, "wgpuAdapterRequestDevice")
	LOAD_WGPU(pDeviceRelease, WGPUProcDeviceRelease, "wgpuDeviceRelease")
	LOAD_WGPU(pDeviceGetQueue, WGPUProcDeviceGetQueue, "wgpuDeviceGetQueue")
	LOAD_WGPU(pDeviceGetLimits, WGPUProcDeviceGetLimits, "wgpuDeviceGetLimits")
	LOAD_WGPU(pDeviceCreateBuffer, WGPUProcDeviceCreateBuffer, "wgpuDeviceCreateBuffer")
	LOAD_WGPU(pBufferDestroy, WGPUProcBufferDestroy, "wgpuBufferDestroy")
	LOAD_WGPU(pBufferRelease, WGPUProcBufferRelease, "wgpuBufferRelease")
	LOAD_WGPU(pBufferMapAsync, WGPUProcBufferMapAsync, "wgpuBufferMapAsync")
	LOAD_WGPU(pBufferGetConstMappedRange, WGPUProcBufferGetConstMappedRange, "wgpuBufferGetConstMappedRange")
	LOAD_WGPU(pBufferUnmap, WGPUProcBufferUnmap, "wgpuBufferUnmap")
	LOAD_WGPU(pDeviceCreateShaderModule, WGPUProcDeviceCreateShaderModule, "wgpuDeviceCreateShaderModule")
	LOAD_WGPU(pShaderModuleRelease, WGPUProcShaderModuleRelease, "wgpuShaderModuleRelease")
	LOAD_WGPU(pDeviceCreateBindGroupLayout, WGPUProcDeviceCreateBindGroupLayout, "wgpuDeviceCreateBindGroupLayout")
	LOAD_WGPU(pBindGroupLayoutRelease, WGPUProcBindGroupLayoutRelease, "wgpuBindGroupLayoutRelease")
	LOAD_WGPU(pDeviceCreatePipelineLayout, WGPUProcDeviceCreatePipelineLayout, "wgpuDeviceCreatePipelineLayout")
	LOAD_WGPU(pPipelineLayoutRelease, WGPUProcPipelineLayoutRelease, "wgpuPipelineLayoutRelease")
	LOAD_WGPU(pDeviceCreateComputePipeline, WGPUProcDeviceCreateComputePipeline, "wgpuDeviceCreateComputePipeline")
	LOAD_WGPU(pComputePipelineRelease, WGPUProcComputePipelineRelease, "wgpuComputePipelineRelease")
	LOAD_WGPU(pDeviceCreateBindGroup, WGPUProcDeviceCreateBindGroup, "wgpuDeviceCreateBindGroup")
	LOAD_WGPU(pBindGroupRelease, WGPUProcBindGroupRelease, "wgpuBindGroupRelease")
	LOAD_WGPU(pDeviceCreateCommandEncoder, WGPUProcDeviceCreateCommandEncoder, "wgpuDeviceCreateCommandEncoder")
	LOAD_WGPU(pCommandEncoderRelease, WGPUProcCommandEncoderRelease, "wgpuCommandEncoderRelease")
	LOAD_WGPU(pCommandEncoderCopyBufferToBuffer, WGPUProcCommandEncoderCopyBufferToBuffer, "wgpuCommandEncoderCopyBufferToBuffer")
	LOAD_WGPU(pCommandEncoderClearBuffer, WGPUProcCommandEncoderClearBuffer, "wgpuCommandEncoderClearBuffer")
	LOAD_WGPU(pCommandEncoderBeginComputePass, WGPUProcCommandEncoderBeginComputePass, "wgpuCommandEncoderBeginComputePass")
	LOAD_WGPU(pCommandEncoderFinish, WGPUProcCommandEncoderFinish, "wgpuCommandEncoderFinish")
	LOAD_WGPU(pComputePassEncoderSetPipeline, WGPUProcComputePassEncoderSetPipeline, "wgpuComputePassEncoderSetPipeline")
	LOAD_WGPU(pComputePassEncoderSetBindGroup, WGPUProcComputePassEncoderSetBindGroup, "wgpuComputePassEncoderSetBindGroup")
	LOAD_WGPU(pComputePassEncoderDispatchWorkgroups, WGPUProcComputePassEncoderDispatchWorkgroups, "wgpuComputePassEncoderDispatchWorkgroups")
	LOAD_WGPU(pComputePassEncoderDispatchWorkgroupsIndirect, WGPUProcComputePassEncoderDispatchWorkgroupsIndirect, "wgpuComputePassEncoderDispatchWorkgroupsIndirect")
	LOAD_WGPU(pComputePassEncoderEnd, WGPUProcComputePassEncoderEnd, "wgpuComputePassEncoderEnd")
	LOAD_WGPU(pComputePassEncoderRelease, WGPUProcComputePassEncoderRelease, "wgpuComputePassEncoderRelease")
	LOAD_WGPU(pCommandBufferRelease, WGPUProcCommandBufferRelease, "wgpuCommandBufferRelease")
	LOAD_WGPU(pQueueWriteBuffer, WGPUProcQueueWriteBuffer, "wgpuQueueWriteBuffer")
	LOAD_WGPU(pQueueSubmit, WGPUProcQueueSubmit, "wgpuQueueSubmit")
	LOAD_WGPU(pQueueRelease, WGPUProcQueueRelease, "wgpuQueueRelease")
	LOAD_WGPU(pQueueSubmitForIndex, PFN_wgpuQueueSubmitForIndex, "wgpuQueueSubmitForIndex")
	LOAD_WGPU(pDevicePoll, PFN_wgpuDevicePoll, "wgpuDevicePoll")
#undef LOAD_WGPU

	WGPUInstanceBackend backends = WGPUInstanceBackend_All;
#if defined(_WIN32)
	backends = WGPUInstanceBackend_DX12;
#else
	backends = WGPUInstanceBackend_Vulkan;
#endif
	const char* envBackend = std::getenv("PHYSX_AVBD_WEBGPU_BACKEND");
	if(envBackend && envBackend[0])
	{
		if(eqInsensitive(envBackend, "vulkan") || eqInsensitive(envBackend, "vk")) backends = WGPUInstanceBackend_Vulkan;
		else if(eqInsensitive(envBackend, "dx12") || eqInsensitive(envBackend, "d3d12")) backends = WGPUInstanceBackend_DX12;
		else if(eqInsensitive(envBackend, "all")) backends = WGPUInstanceBackend_All;
	}

	auto fileExists = [](const char* path) -> bool {
		if(!path || !path[0]) return false;
#if defined(_WIN32)
		const DWORD attrs = GetFileAttributesA(path);
		return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
#else
		return false;
#endif
	};

	char dxcPathBuf[MAX_PATH] = {};
	bool useDxc = false;
	const char* envCompiler = std::getenv("PHYSX_AVBD_WEBGPU_DX12_COMPILER");
	const bool forceFxc = envCompiler && eqInsensitive(envCompiler, "fxc");
	if(!forceFxc)
	{
		if(const char* envDxc = std::getenv("PHYSX_WEBGPU_DXC_PATH"))
		{
			if(fileExists(envDxc)) { std::strncpy(dxcPathBuf, envDxc, sizeof(dxcPathBuf) - 1); useDxc = true; }
		}
#if defined(_WIN32)
		if(!useDxc)
		{
			HMODULE selfMod = nullptr;
			if(GetModuleHandleExA(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCSTR>(&pxWebGpuModuleAnchor), &selfMod) && selfMod)
			{
				char modPath[MAX_PATH] = {};
				const DWORD len = GetModuleFileNameA(selfMod, modPath, MAX_PATH);
				if(len > 0 && len < MAX_PATH)
				{
					char* slash = std::strrchr(modPath, '\\');
					if(!slash) slash = std::strrchr(modPath, '/');
					if(slash && size_t(slash - modPath) + 20 < MAX_PATH)
					{
						std::strcpy(slash + 1, "dxcompiler.dll");
						if(fileExists(modPath)) { std::strncpy(dxcPathBuf, modPath, sizeof(dxcPathBuf) - 1); useDxc = true; }
					}
				}
			}
		}
		if(!useDxc)
		{
			const char* fallback = "C:\\Program Files (x86)\\Windows Kits\\10\\bin\\10.0.26100.0\\x64\\dxcompiler.dll";
			if(fileExists(fallback)) { std::strncpy(dxcPathBuf, fallback, sizeof(dxcPathBuf) - 1); useDxc = true; }
		}
#endif
	}

	auto createInst = [&](WGPUInstanceBackend mask) -> WGPUInstance {
		WGPUInstanceExtras extras = {};
		extras.chain.sType = static_cast<WGPUSType>(WGPUSType_InstanceExtras);
		extras.backends = mask;
		if(useDxc)
		{
			extras.dx12ShaderCompiler = WGPUDx12Compiler_Dxc;
			extras.dxcPath = {dxcPathBuf, WGPU_STRLEN};
			extras.dxcMaxShaderModel = WGPUDxcMaxShaderModel_V6_6;
		}
		else
		{
			extras.dx12ShaderCompiler = WGPUDx12Compiler_Fxc;
		}
		WGPUInstanceDescriptor desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
		desc.nextInChain = &extras.chain;
		return mImpl->pCreateInstance(&desc);
	};

	mImpl->instance = createInst(backends);
	if(!mImpl->instance && (!envBackend || !envBackend[0]))
		mImpl->instance = createInst(WGPUInstanceBackend_All);
	if(!mImpl->instance)
	{
		release();
		return false;
	}

	size_t adapterCount = mImpl->pInstanceEnumerateAdapters(mImpl->instance, nullptr, nullptr);
	if(!adapterCount && (!envBackend || !envBackend[0]) && backends != WGPUInstanceBackend_All)
	{
		mImpl->pInstanceRelease(mImpl->instance);
		mImpl->instance = createInst(WGPUInstanceBackend_All);
		if(mImpl->instance)
			adapterCount = mImpl->pInstanceEnumerateAdapters(mImpl->instance, nullptr, nullptr);
	}
	if(!adapterCount)
	{
		release();
		return false;
	}

	static constexpr size_t kMaxAdapters = 64;
	WGPUAdapter adapters[kMaxAdapters] = {};
	const size_t enumCount = adapterCount < kMaxAdapters ? adapterCount : kMaxAdapters;
	mImpl->pInstanceEnumerateAdapters(mImpl->instance, nullptr, adapters);

	const char* adapterFilter = std::getenv("PHYSX_AVBD_GPU_ADAPTER");
	const char* deviceOrdEnv = std::getenv("PXG_WEBGPU_DEVICE");
	if(!deviceOrdEnv || !deviceOrdEnv[0])
		deviceOrdEnv = std::getenv("PHYSX_GPU_DEVICE");
	int deviceOrdinal = -1;
	if(deviceOrdEnv && deviceOrdEnv[0] && (deviceOrdEnv[0] >= '0' && deviceOrdEnv[0] <= '9') && !adapterFilter)
		deviceOrdinal = std::atoi(deviceOrdEnv);

	int bestScore = -1;
	size_t bestIdx = enumCount;
	WGPULimits bestLimits = WGPU_LIMITS_INIT;

	for(size_t i = 0; i < enumCount; ++i)
	{
		if(!adapters[i]) continue;
		WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
		WGPULimits limits = WGPU_LIMITS_INIT;
		if(mImpl->pAdapterGetInfo(adapters[i], &info) != WGPUStatus_Success ||
			mImpl->pAdapterGetLimits(adapters[i], &limits) != WGPUStatus_Success)
		{
			mImpl->pAdapterInfoFreeMembers(info);
			continue;
		}
		char descStr[256] = {}, devStr[128] = {}, vendStr[128] = {}, combined[520] = {};
		copyStringView(descStr, sizeof(descStr), info.description);
		copyStringView(devStr, sizeof(devStr), info.device);
		copyStringView(vendStr, sizeof(vendStr), info.vendor);
		std::snprintf(combined, sizeof(combined), "%s %s %s", descStr, devStr, vendStr);

		bool match = containsInsensitive(combined, adapterFilter);
		if(deviceOrdinal >= 0)
			match = (static_cast<int>(i) == deviceOrdinal);
		if(limits.maxStorageBuffersPerShaderStage < 4u ||
			limits.maxComputeInvocationsPerWorkgroup < 256u ||
			limits.maxComputeWorkgroupStorageSize < 16384u)
			match = false;

		int score = -1;
		if(match)
		{
			const bool discreteVendor = containsInsensitive(combined, "nvidia") ||
				containsInsensitive(combined, "geforce") ||
				containsInsensitive(combined, "rtx") ||
				containsInsensitive(combined, "radeon");
			if(deviceOrdinal >= 0) score = 1000 - static_cast<int>(i);
			else if(discreteVendor) score = (info.adapterType == WGPUAdapterType_DiscreteGPU) ? 140 : 120;
			else if(info.adapterType == WGPUAdapterType_DiscreteGPU) score = 100;
			else if(info.adapterType == WGPUAdapterType_IntegratedGPU) score = 50;
			else if(info.adapterType == WGPUAdapterType_Unknown) score = 20;
			else if(adapterFilter && adapterFilter[0]) score = 5;
			if(score > 0)
			{
				if(info.backendType == WGPUBackendType_D3D12) score += 2;
				else if(info.backendType == WGPUBackendType_Vulkan) score += 1;
			}
		}

		if(score > bestScore)
		{
			bestScore = score;
			bestIdx = i;
			bestLimits = limits;
			mIsIntegrated = (info.adapterType == WGPUAdapterType_IntegratedGPU);
			const char* label = descStr[0] ? descStr : (devStr[0] ? devStr : vendStr);
			std::strncpy(mDeviceName, label, sizeof(mDeviceName) - 1);
			mDeviceName[sizeof(mDeviceName) - 1] = '\0';
			std::strncpy(mBackendName, backendTypeName(info.backendType), sizeof(mBackendName) - 1);
			mBackendName[sizeof(mBackendName) - 1] = '\0';
		}
		mImpl->pAdapterInfoFreeMembers(info);
	}

	if(bestIdx < enumCount) mImpl->adapter = adapters[bestIdx];
	for(size_t i = 0; i < enumCount; ++i)
	{
		if(i != bestIdx && adapters[i]) mImpl->pAdapterRelease(adapters[i]);
	}
	if(!mImpl->adapter)
	{
		release();
		return false;
	}

	WGPULimits reqLimits = WGPU_LIMITS_INIT;
	reqLimits.maxStorageBuffersPerShaderStage = bestLimits.maxStorageBuffersPerShaderStage < 16u
		? bestLimits.maxStorageBuffersPerShaderStage : 16u;
	reqLimits.maxStorageBufferBindingSize = bestLimits.maxStorageBufferBindingSize;
	reqLimits.maxBufferSize = bestLimits.maxBufferSize;
	reqLimits.maxComputeWorkgroupStorageSize = bestLimits.maxComputeWorkgroupStorageSize;
	reqLimits.maxComputeInvocationsPerWorkgroup = bestLimits.maxComputeInvocationsPerWorkgroup;
	reqLimits.maxComputeWorkgroupSizeX = bestLimits.maxComputeWorkgroupSizeX;
	reqLimits.maxComputeWorkgroupSizeY = bestLimits.maxComputeWorkgroupSizeY;
	reqLimits.maxComputeWorkgroupSizeZ = bestLimits.maxComputeWorkgroupSizeZ;

	RequestDeviceResult devRes = {};
	WGPUDeviceDescriptor devDesc = WGPU_DEVICE_DESCRIPTOR_INIT;
	devDesc.requiredLimits = &reqLimits;
	// Slang lowers WaveGetLaneIndex() to @builtin(subgroup_invocation_id), which
	// Naga rejects unless the device opts into the subgroup feature.
	static WGPUFeatureName sRequiredFeatures[] = {
		static_cast<WGPUFeatureName>(WGPUNativeFeature_Subgroup) };
	devDesc.requiredFeatureCount = 1;
	devDesc.requiredFeatures = sRequiredFeatures;
	devDesc.uncapturedErrorCallbackInfo.callback = onUncapturedError;
	devDesc.uncapturedErrorCallbackInfo.userdata1 = &mImpl->uncapturedErrors;
	devDesc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowProcessEvents;
	devDesc.deviceLostCallbackInfo.callback = onDeviceLost;
	devDesc.deviceLostCallbackInfo.userdata1 = &mImpl->uncapturedErrors;

	WGPURequestDeviceCallbackInfo cbInfo = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
	cbInfo.mode = WGPUCallbackMode_AllowProcessEvents;
	cbInfo.callback = onRequestDevice;
	cbInfo.userdata1 = &devRes;
	mImpl->pAdapterRequestDevice(mImpl->adapter, &devDesc, cbInfo);
	for(int spin = 0; !devRes.done && spin < 1000; ++spin)
		mImpl->pInstanceProcessEvents(mImpl->instance);

	if(!devRes.done || devRes.status != WGPURequestDeviceStatus_Success || !devRes.device)
	{
		release();
		return false;
	}

	mImpl->device = devRes.device;
	mImpl->queue = mImpl->pDeviceGetQueue(mImpl->device);
	if(!mImpl->queue)
	{
		release();
		return false;
	}
	mDevice = toU64(mImpl->device);

	WGPULimits devLimits = WGPU_LIMITS_INIT;
	if(mImpl->pDeviceGetLimits(mImpl->device, &devLimits) == WGPUStatus_Success)
	{
		mMinStorageOffsetAlign = devLimits.minStorageBufferOffsetAlignment > 0
			? static_cast<size_t>(devLimits.minStorageBufferOffsetAlignment) : 256;
		mMinUniformOffsetAlign = devLimits.minUniformBufferOffsetAlignment > 0
			? static_cast<size_t>(devLimits.minUniformBufferOffsetAlignment) : 256;
		mMaxStorageBindingSize = devLimits.maxStorageBufferBindingSize > 0
			? static_cast<size_t>(devLimits.maxStorageBufferBindingSize) : 134217728;
		mMaxWorkGroupInvocations = devLimits.maxComputeInvocationsPerWorkgroup;
		mMaxSharedMemorySize = devLimits.maxComputeWorkgroupStorageSize;
		mMaxStorageBuffers = devLimits.maxStorageBuffersPerShaderStage;
	}

	return true;
}

void WebGpuComputeDevice::release()
{
	if(!mImpl) return;
	if(mImpl->computePass && mImpl->pComputePassEncoderRelease)
		mImpl->pComputePassEncoderRelease(mImpl->computePass);
	if(mImpl->cmdEncoder && mImpl->pCommandEncoderRelease)
		mImpl->pCommandEncoderRelease(mImpl->cmdEncoder);
	if(mImpl->device && mImpl->pDevicePoll)
		mImpl->pDevicePoll(mImpl->device, 1, nullptr);
	if(mImpl->queue && mImpl->pQueueRelease)
		mImpl->pQueueRelease(mImpl->queue);
	if(mImpl->device && mImpl->pDeviceRelease)
		mImpl->pDeviceRelease(mImpl->device);
	if(mImpl->adapter && mImpl->pAdapterRelease)
		mImpl->pAdapterRelease(mImpl->adapter);
	if(mImpl->instance && mImpl->pInstanceRelease)
		mImpl->pInstanceRelease(mImpl->instance);
	if(mImpl->loader)
		closeWebGpuLoader(mImpl->loader);
	delete mImpl;
	mImpl = nullptr;
	mDevice = 0;
}

bool WebGpuComputeDevice::createBuffer(WebGpuBuffer& out, size_t bytes, uint32_t usageFlags)
{
	if(!mImpl || !mImpl->device) return false;
	const size_t allocSize = bytes < 256 ? 256 : ((bytes + 15u) & ~size_t(15u));
	WGPUBufferUsage usage = WGPUBufferUsage_None;
	if(usageFlags & eStorage) usage |= WGPUBufferUsage_Storage;
	if(usageFlags & eUniform) usage |= WGPUBufferUsage_Uniform;
	if(usageFlags & eCopySrc) usage |= WGPUBufferUsage_CopySrc;
	if(usageFlags & eCopyDst) usage |= WGPUBufferUsage_CopyDst;
	if(usageFlags & eMapRead) usage |= WGPUBufferUsage_MapRead;
	if(usageFlags & eIndirect) usage |= WGPUBufferUsage_Indirect;

	WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
	desc.size = static_cast<uint64_t>(allocSize);
	desc.usage = usage;
	WGPUBuffer buf = mImpl->pDeviceCreateBuffer(mImpl->device, &desc);
	if(!buf) return false;

	out.handle = toU64(buf);
	out.size = allocSize;
	return true;
}

void WebGpuComputeDevice::exportArenaBuffer(const WebGpuBuffer&) {}

void WebGpuComputeDevice::destroyBuffer(WebGpuBuffer& buf)
{
	if(!mImpl || !mImpl->device || !buf.handle)
	{
		buf = WebGpuBuffer();
		return;
	}
	WGPUBuffer h = fromU64<WGPUBuffer>(buf.handle);
	if(mImpl->pBufferDestroy) mImpl->pBufferDestroy(h);
	if(mImpl->pBufferRelease) mImpl->pBufferRelease(h);
	buf = WebGpuBuffer();
}

bool WebGpuComputeDevice::createPipelineSet(const WebGpuKernelDesc* kernels, uint32_t entryCount,
	uint32_t uniformBindingSize, WebGpuPipelineSet& out)
{
	if(!mImpl || !mImpl->device || !kernels || entryCount > WebGpuPipelineSet::kMaxEntries)
		return false;
	out = WebGpuPipelineSet();
	out.entryCount = entryCount;
	out.uniformBindingSize = (uniformBindingSize + 255u) & ~255u;

	const uint32_t prevErrs = mImpl->uncapturedErrors.load();

	for(uint32_t e = 0; e < entryCount; ++e)
	{
		const auto& k = kernels[e];
		if(!k.wgslCode || !k.entryName) continue;
		if(k.bindingCount > WebGpuPipelineSet::kMaxSlotsPerKernel)
		{
			destroyPipelineSet(out);
			return false;
		}

		WGPUShaderSourceWGSL wgslSource = WGPU_SHADER_SOURCE_WGSL_INIT;
		wgslSource.code = {k.wgslCode, WGPU_STRLEN};
		WGPUShaderModuleDescriptor smDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
		smDesc.nextInChain = &wgslSource.chain;
		WGPUShaderModule sm = mImpl->pDeviceCreateShaderModule(mImpl->device, &smDesc);
		if(!sm)
		{
			destroyPipelineSet(out);
			return false;
		}
		out.shaderModules[e] = toU64(sm);

		WGPUBindGroupLayoutEntry bgl0Entries[WebGpuPipelineSet::kMaxSlotsPerKernel] = {};
		WGPUBindGroupLayoutEntry bgl1Entries[WebGpuPipelineSet::kMaxSlotsPerKernel] = {};
		uint32_t bgl0Count = 0, bgl1Count = 0;
		uint32_t dynCount = 0;
		struct DynEntry { uint32_t binding; uint8_t uniformSlot; };
		DynEntry dynEntries[2] = {};

		out.slotCounts[e] = k.bindingCount;
		for(uint32_t s = 0; s < k.bindingCount; ++s)
		{
			out.slots[e][s] = k.bindings[s];
			WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
			entry.binding = k.bindings[s].binding;
			entry.visibility = WGPUShaderStage_Compute;
			entry.buffer.type = k.bindings[s].isUniform ? WGPUBufferBindingType_Uniform : WGPUBufferBindingType_Storage;
			const bool isDyn = (k.bindings[s].isUniform && k.bindings[s].group == 0u &&
				(k.bindings[s].uniformSlot == 0u || k.bindings[s].uniformSlot == 1u));
			entry.buffer.hasDynamicOffset = isDyn ? 1u : 0u;
			if(isDyn)
			{
				if(dynCount < 2u)
					dynEntries[dynCount] = {k.bindings[s].binding, static_cast<uint8_t>(k.bindings[s].uniformSlot)};
				++dynCount;
			}
			entry.buffer.minBindingSize = 0;
			if(k.bindings[s].group == 0) bgl0Entries[bgl0Count++] = entry;
			else bgl1Entries[bgl1Count++] = entry;
		}
		if(dynCount > 2u)
		{
			destroyPipelineSet(out);
			return false;
		}
		if(dynCount == 2u && dynEntries[0].binding > dynEntries[1].binding)
		{
			DynEntry tmp = dynEntries[0];
			dynEntries[0] = dynEntries[1];
			dynEntries[1] = tmp;
		}
		out.bgl0DynamicCount[e] = dynCount;
		for(uint32_t d = 0; d < dynCount; ++d)
			out.bgl0DynSlotOrder[e][d] = dynEntries[d].uniformSlot;

		WGPUBindGroupLayoutDescriptor bgl0Desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		bgl0Desc.entryCount = bgl0Count;
		bgl0Desc.entries = bgl0Count ? bgl0Entries : nullptr;
		WGPUBindGroupLayout bgl0 = mImpl->pDeviceCreateBindGroupLayout(mImpl->device, &bgl0Desc);

		WGPUBindGroupLayoutDescriptor bgl1Desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		bgl1Desc.entryCount = bgl1Count;
		bgl1Desc.entries = bgl1Count ? bgl1Entries : nullptr;
		WGPUBindGroupLayout bgl1 = mImpl->pDeviceCreateBindGroupLayout(mImpl->device, &bgl1Desc);

		out.bgl0[e] = toU64(bgl0);
		out.bgl1[e] = toU64(bgl1);
		if(!bgl0 || !bgl1)
		{
			destroyPipelineSet(out);
			return false;
		}

		WGPUBindGroupLayout bgls[2] = {bgl0, bgl1};
		WGPUPipelineLayoutDescriptor plDesc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		plDesc.bindGroupLayoutCount = 2;
		plDesc.bindGroupLayouts = bgls;
		WGPUPipelineLayout pl = mImpl->pDeviceCreatePipelineLayout(mImpl->device, &plDesc);
		out.pipeLayouts[e] = toU64(pl);
		if(!pl)
		{
			destroyPipelineSet(out);
			return false;
		}

		if(std::getenv("PHYSX_AVBD_WEBGPU_TRACE"))
			std::fprintf(stderr, "[AVBD_WEBGPU_TRACE] compiling entry=%u (%s)\n", e, k.entryName);
		WGPUComputePipelineDescriptor cpDesc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
		cpDesc.layout = pl;
		cpDesc.compute.module = sm;
		cpDesc.compute.entryPoint = {k.entryName, WGPU_STRLEN};
		WGPUComputePipeline pipe = mImpl->pDeviceCreateComputePipeline(mImpl->device, &cpDesc);
		out.pipelines[e] = toU64(pipe);
		if(!pipe)
		{
			destroyPipelineSet(out);
			return false;
		}
	}

	const uint32_t curErrs = mImpl->uncapturedErrors.load();
	mErrorCount = curErrs;
	if(curErrs != prevErrs)
	{
		destroyPipelineSet(out);
		return false;
	}
	if(std::getenv("PHYSX_AVBD_CUDA_STATS"))
		std::fprintf(stderr, "[AVBD_WEBGPU_DEVICE] backend=%s adapter=\"%s\" maxStorage=%u maxInvocations=%u maxShared=%u\n",
			mBackendName, mDeviceName, mMaxStorageBuffers, mMaxWorkGroupInvocations, mMaxSharedMemorySize);
	return true;
}

bool WebGpuComputeDevice::createPipelineSetsBatch(const WebGpuKernelDesc* kernels, const uint32_t* uniformBindingSizes,
	WebGpuPipelineSet* outs, uint32_t count)
{
	if(!mImpl || !mImpl->device) return false;
	if(!count) return true;
	if(!kernels || !uniformBindingSizes || !outs) return false;
	for(uint32_t i = 0; i < count; ++i)
	{
		if(!createPipelineSet(&kernels[i], 1u, uniformBindingSizes[i], outs[i]))
			return false;
	}
	return true;
}

void WebGpuComputeDevice::destroyPipelineSet(WebGpuPipelineSet& set)
{
	if(!mImpl || !mImpl->device)
	{
		set = WebGpuPipelineSet();
		return;
	}
	for(uint32_t e = 0; e < WebGpuPipelineSet::kMaxEntries; ++e)
	{
		if(set.bg0[e] && mImpl->pBindGroupRelease) mImpl->pBindGroupRelease(fromU64<WGPUBindGroup>(set.bg0[e]));
		if(set.bg1[e] && mImpl->pBindGroupRelease) mImpl->pBindGroupRelease(fromU64<WGPUBindGroup>(set.bg1[e]));
		if(set.pipelines[e] && mImpl->pComputePipelineRelease) mImpl->pComputePipelineRelease(fromU64<WGPUComputePipeline>(set.pipelines[e]));
		if(set.pipeLayouts[e] && mImpl->pPipelineLayoutRelease) mImpl->pPipelineLayoutRelease(fromU64<WGPUPipelineLayout>(set.pipeLayouts[e]));
		if(set.bgl0[e] && mImpl->pBindGroupLayoutRelease) mImpl->pBindGroupLayoutRelease(fromU64<WGPUBindGroupLayout>(set.bgl0[e]));
		if(set.bgl1[e] && mImpl->pBindGroupLayoutRelease) mImpl->pBindGroupLayoutRelease(fromU64<WGPUBindGroupLayout>(set.bgl1[e]));
		if(set.shaderModules[e] && mImpl->pShaderModuleRelease) mImpl->pShaderModuleRelease(fromU64<WGPUShaderModule>(set.shaderModules[e]));
	}
	set = WebGpuPipelineSet();
}

bool WebGpuComputeDevice::updateBindGroups(WebGpuPipelineSet& set, const WebGpuBuffer& uniformBuf,
	const WebGpuBufferBinding* storageSlots, uint32_t storageSlotCount,
	const WebGpuBufferBinding* extraGroup0Slots, uint32_t extraGroup0Base, uint32_t extraGroup0Count)
{
	const WebGpuBuffer noGlobal;
	return updateBindGroups(set, uniformBuf, noGlobal, storageSlots, storageSlotCount,
		extraGroup0Slots, extraGroup0Base, extraGroup0Count);
}

bool WebGpuComputeDevice::updateBindGroups(WebGpuPipelineSet& set, const WebGpuBuffer& uniformBuf,
	const WebGpuBuffer& globalUniformBuf,
	const WebGpuBufferBinding* storageSlots, uint32_t storageSlotCount,
	const WebGpuBufferBinding* extraGroup0Slots, uint32_t extraGroup0Base, uint32_t extraGroup0Count)
{
	if(!mImpl || !mImpl->device || !uniformBuf.handle) return false;

	for(uint32_t e = 0; e < set.entryCount; ++e)
	{
		if(!set.pipelines[e]) continue;
		if(set.bg0[e]) { mImpl->pBindGroupRelease(fromU64<WGPUBindGroup>(set.bg0[e])); set.bg0[e] = 0; }
		if(set.bg1[e]) { mImpl->pBindGroupRelease(fromU64<WGPUBindGroup>(set.bg1[e])); set.bg1[e] = 0; }

		WGPUBindGroupEntry g0Entries[WebGpuPipelineSet::kMaxSlotsPerKernel] = {};
		WGPUBindGroupEntry g1Entries[WebGpuPipelineSet::kMaxSlotsPerKernel] = {};
		uint32_t g0Count = 0, g1Count = 0;

		for(uint32_t s = 0; s < set.slotCounts[e]; ++s)
		{
			const auto& slot = set.slots[e][s];
			WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
			entry.binding = slot.binding;
			if(slot.isUniform)
			{
				const WebGpuBuffer& ub = (slot.uniformSlot == 1u && globalUniformBuf.handle)
					? globalUniformBuf : uniformBuf;
				const uint64_t targetBindSize = (slot.uniformSlot == 1u)
					? 256ull
					: static_cast<uint64_t>(set.uniformBindingSize);
				entry.buffer = fromU64<WGPUBuffer>(ub.handle);
				entry.offset = 0;
				entry.size = (ub.size > 0u && ub.size < targetBindSize)
					? static_cast<uint64_t>(ub.size)
					: targetBindSize;
			}
			else
			{
				const WebGpuBufferBinding* b = nullptr;
				if(slot.slot < storageSlotCount) b = &storageSlots[slot.slot];
				else if(slot.slot >= extraGroup0Base && slot.slot < extraGroup0Base + extraGroup0Count)
					b = &extraGroup0Slots[slot.slot - extraGroup0Base];
				if(!b || !b->buffer || !b->buffer->handle || b->offset >= b->buffer->size) return false;
				const size_t avail = b->buffer->size - b->offset;
				const size_t r = b->range ? (b->range < avail ? b->range : avail) : avail;
				entry.buffer = fromU64<WGPUBuffer>(b->buffer->handle);
				entry.offset = static_cast<uint64_t>(b->offset);
				entry.size = static_cast<uint64_t>((r + 3u) & ~size_t(3u));
			}
			if(slot.group == 0) g0Entries[g0Count++] = entry;
			else g1Entries[g1Count++] = entry;
		}

		WGPUBindGroupDescriptor bg0Desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		bg0Desc.layout = fromU64<WGPUBindGroupLayout>(set.bgl0[e]);
		bg0Desc.entryCount = g0Count;
		bg0Desc.entries = g0Count ? g0Entries : nullptr;
		WGPUBindGroup bg0 = mImpl->pDeviceCreateBindGroup(mImpl->device, &bg0Desc);

		WGPUBindGroupDescriptor bg1Desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		bg1Desc.layout = fromU64<WGPUBindGroupLayout>(set.bgl1[e]);
		bg1Desc.entryCount = g1Count;
		bg1Desc.entries = g1Count ? g1Entries : nullptr;
		WGPUBindGroup bg1 = mImpl->pDeviceCreateBindGroup(mImpl->device, &bg1Desc);

		set.bg0[e] = toU64(bg0);
		set.bg1[e] = toU64(bg1);
		if(!bg0 || !bg1) return false;
	}
	return true;
}

bool WebGpuComputeDevice::writeBuffer(const WebGpuBuffer& dst, size_t offset, const void* data, size_t bytes)
{
	if(!mImpl || !mImpl->queue || !dst.handle) return false;
	if(!bytes) return true;
	if(!data || offset + bytes > dst.size) return false;
	const size_t full = bytes & ~size_t(3u);
	if(full)
	{
		mImpl->pQueueWriteBuffer(mImpl->queue, fromU64<WGPUBuffer>(dst.handle),
			static_cast<uint64_t>(offset), data, full);
	}
	if(full < bytes)
	{
		if(offset + full + 4u > dst.size) return false;
		uint8_t tail[4] = {};
		std::memcpy(tail, static_cast<const uint8_t*>(data) + full, bytes - full);
		mImpl->pQueueWriteBuffer(mImpl->queue, fromU64<WGPUBuffer>(dst.handle),
			static_cast<uint64_t>(offset + full), tail, 4u);
	}
	return true;
}

bool WebGpuComputeDevice::beginCommands()
{
	if(!mImpl || !mImpl->device) return false;
	if(mImpl->computePass)
	{
		mImpl->pComputePassEncoderEnd(mImpl->computePass);
		mImpl->pComputePassEncoderRelease(mImpl->computePass);
		mImpl->computePass = nullptr;
	}
	if(mImpl->cmdEncoder)
	{
		mImpl->pCommandEncoderRelease(mImpl->cmdEncoder);
		mImpl->cmdEncoder = nullptr;
	}
	WGPUCommandEncoderDescriptor desc = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
	mImpl->cmdEncoder = mImpl->pDeviceCreateCommandEncoder(mImpl->device, &desc);
	return mImpl->cmdEncoder != nullptr;
}

void WebGpuComputeDevice::cmdCopyBuffer(const WebGpuBuffer& src, size_t srcOffset,
	const WebGpuBuffer& dst, size_t dstOffset, size_t bytes)
{
	if(!mImpl || !mImpl->cmdEncoder || !bytes) return;
	if(mImpl->computePass) endComputePass();
	const size_t aligned = (bytes + 3u) & ~size_t(3u);
	mImpl->pCommandEncoderCopyBufferToBuffer(
		mImpl->cmdEncoder,
		fromU64<WGPUBuffer>(src.handle), static_cast<uint64_t>(srcOffset),
		fromU64<WGPUBuffer>(dst.handle), static_cast<uint64_t>(dstOffset),
		static_cast<uint64_t>(aligned));
}

void WebGpuComputeDevice::cmdClearBuffer(const WebGpuBuffer& dst, size_t dstOffset, size_t bytes)
{
	if(!mImpl || !mImpl->cmdEncoder || !dst.handle || !bytes) return;
	if((dstOffset & 3u) != 0u || (bytes & 3u) != 0u) return;
	if(mImpl->computePass) endComputePass();
	mImpl->pCommandEncoderClearBuffer(
		mImpl->cmdEncoder,
		fromU64<WGPUBuffer>(dst.handle),
		static_cast<uint64_t>(dstOffset),
		static_cast<uint64_t>(bytes));
}

bool WebGpuComputeDevice::beginComputePass()
{
	if(!mImpl || !mImpl->cmdEncoder) return false;
	if(mImpl->computePass) return true;
	WGPUComputePassDescriptor desc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
	mImpl->computePass = mImpl->pCommandEncoderBeginComputePass(mImpl->cmdEncoder, &desc);
	return mImpl->computePass != nullptr;
}

void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
	uint32_t groupCountX, uint32_t uniformDynamicOffset)
{
	cmdDispatch(set, entryIndex, groupCountX, 1u, 1u, uniformDynamicOffset);
}

void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
	uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
	uint32_t uniformDynamicOffset)
{
	cmdDispatch(set, entryIndex, groupCountX, groupCountY, groupCountZ, uniformDynamicOffset, 0u);
}

void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
	uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
	uint32_t uniformDynamicOffset, uint32_t globalDynamicOffset)
{
	if(!mImpl || !mImpl->computePass || !groupCountX || !groupCountY || !groupCountZ ||
		entryIndex >= set.entryCount || !set.pipelines[entryIndex])
		return;
	mImpl->pComputePassEncoderSetPipeline(mImpl->computePass, fromU64<WGPUComputePipeline>(set.pipelines[entryIndex]));
	uint32_t dynOffsets[2] = {};
	const uint32_t dynCount = set.bgl0DynamicCount[entryIndex];
	for(uint32_t d = 0; d < dynCount && d < 2u; ++d)
		dynOffsets[d] = (set.bgl0DynSlotOrder[entryIndex][d] == 1u) ? globalDynamicOffset : uniformDynamicOffset;
	mImpl->pComputePassEncoderSetBindGroup(mImpl->computePass, 0,
		fromU64<WGPUBindGroup>(set.bg0[entryIndex]),
		dynCount, dynCount ? dynOffsets : nullptr);
	mImpl->pComputePassEncoderSetBindGroup(mImpl->computePass, 1, fromU64<WGPUBindGroup>(set.bg1[entryIndex]), 0, nullptr);
	mImpl->pComputePassEncoderDispatchWorkgroups(mImpl->computePass, groupCountX, groupCountY, groupCountZ);
}

void WebGpuComputeDevice::cmdDispatchIndirect(const WebGpuPipelineSet& set, uint32_t entryIndex,
	const WebGpuBuffer& indirectBuf, uint64_t indirectOffset,
	uint32_t uniformDynamicOffset, uint32_t globalDynamicOffset)
{
	if(!mImpl || !mImpl->computePass || !indirectBuf.handle ||
		!mImpl->pComputePassEncoderDispatchWorkgroupsIndirect ||
		entryIndex >= set.entryCount || !set.pipelines[entryIndex])
		return;
	mImpl->pComputePassEncoderSetPipeline(mImpl->computePass, fromU64<WGPUComputePipeline>(set.pipelines[entryIndex]));
	uint32_t dynOffsets[2] = {};
	const uint32_t dynCount = set.bgl0DynamicCount[entryIndex];
	for(uint32_t d = 0; d < dynCount && d < 2u; ++d)
		dynOffsets[d] = (set.bgl0DynSlotOrder[entryIndex][d] == 1u) ? globalDynamicOffset : uniformDynamicOffset;
	mImpl->pComputePassEncoderSetBindGroup(mImpl->computePass, 0,
		fromU64<WGPUBindGroup>(set.bg0[entryIndex]),
		dynCount, dynCount ? dynOffsets : nullptr);
	mImpl->pComputePassEncoderSetBindGroup(mImpl->computePass, 1, fromU64<WGPUBindGroup>(set.bg1[entryIndex]), 0, nullptr);
	mImpl->pComputePassEncoderDispatchWorkgroupsIndirect(
		mImpl->computePass, fromU64<WGPUBuffer>(indirectBuf.handle), indirectOffset);
}

void WebGpuComputeDevice::endComputePass()
{
	if(!mImpl || !mImpl->computePass) return;
	mImpl->pComputePassEncoderEnd(mImpl->computePass);
	mImpl->pComputePassEncoderRelease(mImpl->computePass);
	mImpl->computePass = nullptr;
}

bool WebGpuComputeDevice::hasPendingWork() const
{
	return mImpl && (mImpl->cmdEncoder != nullptr || mImpl->hasPendingSubmission);
}

bool WebGpuComputeDevice::submitAsync()
{
	if(!mImpl || !mImpl->device || !mImpl->cmdEncoder) return false;
	if(mImpl->computePass) endComputePass();

	const uint32_t prevErrs = mImpl->uncapturedErrors.load();
	WGPUCommandBufferDescriptor desc = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
	WGPUCommandBuffer cmd = mImpl->pCommandEncoderFinish(mImpl->cmdEncoder, &desc);
	mImpl->pCommandEncoderRelease(mImpl->cmdEncoder);
	mImpl->cmdEncoder = nullptr;
	if(!cmd)
	{
		mErrorCount = mImpl->uncapturedErrors.load();
		return false;
	}

	const WGPUSubmissionIndex idx = mImpl->pQueueSubmitForIndex(mImpl->queue, 1, &cmd);
	mImpl->pCommandBufferRelease(cmd);
	mImpl->lastSubmissionIndex = idx;
	mImpl->hasPendingSubmission = true;
	mImpl->pDevicePoll(mImpl->device, 0, nullptr);

	const uint32_t curErrs = mImpl->uncapturedErrors.load();
	mErrorCount = curErrs;
	return curErrs == prevErrs;
}

bool WebGpuComputeDevice::waitIdle()
{
	if(!mImpl || !mImpl->device) return false;
	if(mImpl->cmdEncoder && !submitAsync()) return false;
	if(mImpl->hasPendingSubmission)
	{
		const uint32_t prevErrs = mImpl->uncapturedErrors.load();
		mImpl->pDevicePoll(mImpl->device, 1, &mImpl->lastSubmissionIndex);
		mImpl->pInstanceProcessEvents(mImpl->instance);
		mImpl->hasPendingSubmission = false;
		const uint32_t curErrs = mImpl->uncapturedErrors.load();
		mErrorCount = curErrs;
		return curErrs == prevErrs;
	}
	mImpl->pInstanceProcessEvents(mImpl->instance);
	return true;
}

bool WebGpuComputeDevice::submitAndWait()
{
	return submitAsync() && waitIdle();
}

bool WebGpuComputeDevice::readBuffer(const WebGpuBuffer& readbackSrc, size_t offset, void* dstHost, size_t bytes)
{
	if(!mImpl || !mImpl->device || !readbackSrc.handle) return false;
	if(!bytes) return true;
	if(!dstHost || offset + bytes > readbackSrc.size) return false;

	const size_t alignedOffset = offset & ~size_t(7u);
	const size_t shift = offset - alignedOffset;
	const size_t alignedSize = ((bytes + shift + 3u) & ~size_t(3u));
	if(alignedOffset + alignedSize > readbackSrc.size) return false;

	MapAsyncResult mapRes = {};
	WGPUBufferMapCallbackInfo cbInfo = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
	cbInfo.mode = WGPUCallbackMode_AllowProcessEvents;
	cbInfo.callback = onMapAsync;
	cbInfo.userdata1 = &mapRes;

	const uint32_t prevErrs = mImpl->uncapturedErrors.load();
	WGPUBuffer buf = fromU64<WGPUBuffer>(readbackSrc.handle);
	mImpl->pBufferMapAsync(buf, WGPUMapMode_Read, alignedOffset, alignedSize, cbInfo);
	while(!mapRes.done)
	{
		mImpl->pDevicePoll(mImpl->device, 1, nullptr);
		mImpl->pInstanceProcessEvents(mImpl->instance);
	}
	mImpl->hasPendingSubmission = false;
	const uint32_t curErrs = mImpl->uncapturedErrors.load();
	mErrorCount = curErrs;
	if(curErrs != prevErrs)
	{
		if(mapRes.status == WGPUMapAsyncStatus_Success)
			mImpl->pBufferUnmap(buf);
		return false;
	}
	if(mapRes.status != WGPUMapAsyncStatus_Success) return false;

	const void* mapped = mImpl->pBufferGetConstMappedRange(buf, alignedOffset, alignedSize);
	if(!mapped)
	{
		mImpl->pBufferUnmap(buf);
		return false;
	}
	std::memcpy(dstHost, static_cast<const uint8_t*>(mapped) + shift, bytes);
	mImpl->pBufferUnmap(buf);
	return true;
}

uint32_t WebGpuComputeDevice::beginReadBuffer(const WebGpuBuffer&, size_t, size_t) { return 0u; }
bool WebGpuComputeDevice::finishReadBuffer(uint32_t, void*) { return false; }

} } // namespace physx::gpudevice

#endif // defined(__EMSCRIPTEN__)

#else

namespace physx { namespace gpudevice {
struct WebGpuComputeDevice::Impl {};
WebGpuComputeDevice::WebGpuComputeDevice() = default;
WebGpuComputeDevice::~WebGpuComputeDevice() = default;
bool WebGpuComputeDevice::initialize() { return false; }
void WebGpuComputeDevice::release() {}
bool WebGpuComputeDevice::createBuffer(WebGpuBuffer&, size_t, uint32_t) { return false; }
void WebGpuComputeDevice::destroyBuffer(WebGpuBuffer&) {}
void WebGpuComputeDevice::exportArenaBuffer(const WebGpuBuffer&) {}
bool WebGpuComputeDevice::createPipelineSet(const WebGpuKernelDesc*, uint32_t, uint32_t, WebGpuPipelineSet&) { return false; }
bool WebGpuComputeDevice::createPipelineSetsBatch(const WebGpuKernelDesc*, const uint32_t*, WebGpuPipelineSet*, uint32_t) { return false; }
void WebGpuComputeDevice::destroyPipelineSet(WebGpuPipelineSet&) {}
bool WebGpuComputeDevice::updateBindGroups(WebGpuPipelineSet&, const WebGpuBuffer&, const WebGpuBufferBinding*, uint32_t, const WebGpuBufferBinding*, uint32_t, uint32_t) { return false; }
bool WebGpuComputeDevice::updateBindGroups(WebGpuPipelineSet&, const WebGpuBuffer&, const WebGpuBuffer&, const WebGpuBufferBinding*, uint32_t, const WebGpuBufferBinding*, uint32_t, uint32_t) { return false; }
bool WebGpuComputeDevice::writeBuffer(const WebGpuBuffer&, size_t, const void*, size_t) { return false; }
bool WebGpuComputeDevice::beginCommands() { return false; }
void WebGpuComputeDevice::cmdCopyBuffer(const WebGpuBuffer&, size_t, const WebGpuBuffer&, size_t, size_t) {}
void WebGpuComputeDevice::cmdClearBuffer(const WebGpuBuffer&, size_t, size_t) {}
bool WebGpuComputeDevice::beginComputePass() { return false; }
void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet&, uint32_t, uint32_t, uint32_t) {}
void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
void WebGpuComputeDevice::cmdDispatch(const WebGpuPipelineSet&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
void WebGpuComputeDevice::cmdDispatchIndirect(const WebGpuPipelineSet&, uint32_t, const WebGpuBuffer&, uint64_t, uint32_t, uint32_t) {}
void WebGpuComputeDevice::endComputePass() {}
bool WebGpuComputeDevice::hasPendingWork() const { return false; }
bool WebGpuComputeDevice::submitAsync() { return false; }
bool WebGpuComputeDevice::waitIdle() { return false; }
bool WebGpuComputeDevice::submitAndWait() { return false; }
bool WebGpuComputeDevice::readBuffer(const WebGpuBuffer&, size_t, void*, size_t) { return false; }
uint32_t WebGpuComputeDevice::beginReadBuffer(const WebGpuBuffer&, size_t, size_t) { return 0u; }
bool WebGpuComputeDevice::finishReadBuffer(uint32_t, void*) { return false; }
} } // namespace physx::gpudevice

#endif // PX_AVBD_SLANG_WEBGPU || PX_PHYSX_WEBGPU
