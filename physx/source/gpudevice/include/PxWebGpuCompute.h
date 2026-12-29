// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Minimal WebGPU compute backend for Slang WGSL kernels (gpudevice).
// Loads wgpu_native.dll / libwgpu_native.so dynamically at runtime so PhysX
// carries zero link-time dependency on the WebGPU implementation.

#ifndef PXG_WEBGPU_COMPUTE_H
#define PXG_WEBGPU_COMPUTE_H

#include <cstddef>
#include <cstdint>

namespace physx { namespace gpudevice {

struct WebGpuBuffer
{
	uint64_t handle = 0;
	size_t size = 0;
};

struct WebGpuBufferBinding
{
	const WebGpuBuffer* buffer = nullptr;
	size_t offset = 0;
	size_t range = 0;
};

struct WebGpuBindingSlot
{
	uint32_t group = 0;
	uint32_t binding = 0;
	uint32_t slot = 0;
	bool isUniform = false;
	// 0 = per-entry parameter block, 1 = the shared grid/block dimension block
	// Slang emits when a kernel calls pxgGridDimX()/pxgBlockDimX().
	uint32_t uniformSlot = 0;
};

struct WebGpuKernelDesc
{
	const char* entryName = nullptr;
	const char* wgslCode = nullptr;
	const WebGpuBindingSlot* bindings = nullptr;
	uint32_t bindingCount = 0;
};

struct WebGpuPipelineSet
{
	static constexpr uint32_t kMaxEntries = 16;
	static constexpr uint32_t kMaxSlotsPerKernel = 32;
	uint64_t shaderModules[kMaxEntries] = {};
	uint64_t bgl0[kMaxEntries] = {};
	uint64_t bgl1[kMaxEntries] = {};
	uint64_t pipeLayouts[kMaxEntries] = {};
	uint64_t pipelines[kMaxEntries] = {};
	uint64_t bg0[kMaxEntries] = {};
	uint64_t bg1[kMaxEntries] = {};
	WebGpuBindingSlot slots[kMaxEntries][kMaxSlotsPerKernel] = {};
	uint32_t slotCounts[kMaxEntries] = {};
	uint32_t bgl0DynamicCount[kMaxEntries] = {};
	uint8_t bgl0DynSlotOrder[kMaxEntries][2] = {};
	uint32_t entryCount = 0;
	uint32_t uniformBindingSize = 256;
};

class WebGpuComputeDevice
{
public:
	WebGpuComputeDevice();
	~WebGpuComputeDevice();

	WebGpuComputeDevice(const WebGpuComputeDevice&) = delete;
	WebGpuComputeDevice& operator=(const WebGpuComputeDevice&) = delete;

	bool initialize();
	void release();
	bool isInitialized() const { return mDevice != 0; }

	const char* deviceName() const { return mDeviceName; }
	const char* backendName() const { return mBackendName; }
	bool isIntegrated() const { return mIsIntegrated; }
	bool supportsNativeSubgroups() const { return mSupportsNativeSubgroups; }
	bool supportsAtomicCas() const { return mSupportsAtomicCas; }
	void exportArenaBuffer(const WebGpuBuffer& buf);
	size_t minStorageBufferOffsetAlignment() const { return mMinStorageOffsetAlign; }
	size_t minUniformBufferOffsetAlignment() const { return mMinUniformOffsetAlign; }
	size_t maxStorageBufferBindingSize() const { return mMaxStorageBindingSize; }
	uint32_t maxComputeWorkGroupInvocations() const { return mMaxWorkGroupInvocations; }
	uint32_t maxComputeSharedMemorySize() const { return mMaxSharedMemorySize; }
	uint32_t maxStorageBuffersPerShaderStage() const { return mMaxStorageBuffers; }
	uint32_t lastErrorCount() const { return mErrorCount; }

	bool createBuffer(WebGpuBuffer& out, size_t bytes, uint32_t usageFlags);
	void destroyBuffer(WebGpuBuffer& buf);

	enum BufferUsageFlag : uint32_t
	{
		eStorage = 1u << 0,
		eUniform = 1u << 1,
		eCopySrc = 1u << 2,
		eCopyDst = 1u << 3,
		eMapRead = 1u << 4,
		eIndirect = 1u << 5
	};

	bool createPipelineSet(const WebGpuKernelDesc* kernels, uint32_t entryCount,
		uint32_t uniformBindingSize, WebGpuPipelineSet& out);
	bool createPipelineSetsBatch(const WebGpuKernelDesc* kernels, const uint32_t* uniformBindingSizes,
		WebGpuPipelineSet* outs, uint32_t count);
	void destroyPipelineSet(WebGpuPipelineSet& set);

	// Rebuild bind groups for every pipeline from logical storage slot table
	// (slot 0..maxSlot-1 -> buffer slice) plus the dynamic uniform buffer.
	bool updateBindGroups(WebGpuPipelineSet& set, const WebGpuBuffer& uniformBuf,
		const WebGpuBufferBinding* storageSlots, uint32_t storageSlotCount,
		const WebGpuBufferBinding* extraGroup0Slots, uint32_t extraGroup0Base, uint32_t extraGroup0Count);
	bool updateBindGroups(WebGpuPipelineSet& set, const WebGpuBuffer& uniformBuf,
		const WebGpuBuffer& globalUniformBuf,
		const WebGpuBufferBinding* storageSlots, uint32_t storageSlotCount,
		const WebGpuBufferBinding* extraGroup0Slots, uint32_t extraGroup0Base, uint32_t extraGroup0Count);

	bool writeBuffer(const WebGpuBuffer& dst, size_t offset, const void* data, size_t bytes);
	bool beginCommands();
	void cmdCopyBuffer(const WebGpuBuffer& src, size_t srcOffset,
		const WebGpuBuffer& dst, size_t dstOffset, size_t bytes);
	void cmdClearBuffer(const WebGpuBuffer& dst, size_t dstOffset, size_t bytes);
	bool beginComputePass();
	void cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
		uint32_t groupCountX, uint32_t uniformDynamicOffset);
	void cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
		uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
		uint32_t uniformDynamicOffset);
	void cmdDispatch(const WebGpuPipelineSet& set, uint32_t entryIndex,
		uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
		uint32_t uniformDynamicOffset, uint32_t globalDynamicOffset);
	void cmdDispatchIndirect(const WebGpuPipelineSet& set, uint32_t entryIndex,
		const WebGpuBuffer& indirectBuf, uint64_t indirectOffset,
		uint32_t uniformDynamicOffset, uint32_t globalDynamicOffset);
	void endComputePass();
	bool hasPendingWork() const;
	bool submitAsync();
	bool waitIdle();
	bool submitAndWait();
	bool readBuffer(const WebGpuBuffer& readbackSrc, size_t offset, void* dstHost, size_t bytes);
	uint32_t beginReadBuffer(const WebGpuBuffer& readbackSrc, size_t offset, size_t bytes);
	bool finishReadBuffer(uint32_t pendingHandle, void* dstHost);

private:
	struct Impl;
	Impl* mImpl = nullptr;
	uint64_t mDevice = 0;
	char mDeviceName[256] = {};
	char mBackendName[64] = {};
	size_t mMinStorageOffsetAlign = 256;
	size_t mMinUniformOffsetAlign = 256;
	size_t mMaxStorageBindingSize = 134217728;
	uint32_t mMaxWorkGroupInvocations = 256;
	uint32_t mMaxSharedMemorySize = 16384;
	uint32_t mMaxStorageBuffers = 8;
	uint32_t mErrorCount = 0;
	bool mIsIntegrated = false;
	bool mSupportsNativeSubgroups = false;
	bool mSupportsAtomicCas = true;
};

} } // namespace physx::gpudevice

#endif // PXG_WEBGPU_COMPUTE_H
