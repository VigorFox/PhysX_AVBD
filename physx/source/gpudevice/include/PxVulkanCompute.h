// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Minimal Vulkan compute backend for Slang SPIR-V kernels (gpudevice).
// Loads vulkan-1.dll / libvulkan.so.1 dynamically at runtime (VK_NO_PROTOTYPES)
// so PhysX carries no link-time dependency on the Vulkan loader.

#ifndef PXG_VULKAN_COMPUTE_H
#define PXG_VULKAN_COMPUTE_H

#include <cstddef>
#include <cstdint>

namespace physx { namespace gpudevice {

struct VulkanBuffer
{
	uint64_t handle = 0;
	uint64_t memory = 0;
	void* mapped = nullptr;
	size_t size = 0;
	bool hostVisible = false;
};

struct VulkanBufferBinding
{
	const VulkanBuffer* buffer = nullptr;
	size_t offset = 0;
	size_t range = 0;
};

struct VulkanPipelineSet
{
	static constexpr uint32_t kMaxEntries = 16;
	uint64_t shaderModule = 0;
	uint64_t extraModules[kMaxEntries] = {};
	uint64_t setLayout0 = 0;
	uint64_t setLayout1 = 0;
	uint64_t pipelineLayout = 0;
	uint64_t descriptorPool = 0;
	uint64_t descriptorSet0 = 0;
	uint64_t descriptorSet1 = 0;
	uint64_t pipelines[kMaxEntries] = {};
	uint32_t entryCount = 0;
	uint32_t set0Bindings = 0;
	uint32_t set1Bindings = 0;
};

class VulkanComputeDevice
{
public:
	VulkanComputeDevice();
	~VulkanComputeDevice();

	VulkanComputeDevice(const VulkanComputeDevice&) = delete;
	VulkanComputeDevice& operator=(const VulkanComputeDevice&) = delete;

	bool initialize(bool requireFloat64 = true);
	void release();
	bool isInitialized() const { return mDevice != 0; }

	const char* deviceName() const { return mDeviceName; }
	size_t minStorageBufferOffsetAlignment() const { return mMinStorageOffsetAlign; }
	uint32_t maxComputeWorkGroupInvocations() const { return mMaxWorkGroupInvocations; }
	uint32_t maxComputeSharedMemorySize() const { return mMaxSharedMemorySize; }
	bool supportsFloat64() const { return mSupportsFloat64; }
	int32_t lastVkResult() const { return mLastResult; }

	bool createBuffer(VulkanBuffer& out, size_t bytes, bool hostVisible);
	void destroyBuffer(VulkanBuffer& buf);

	bool createPipelineSet(const unsigned char* spvBytes, size_t spvSize,
		const char* const* entryNames, uint32_t entryCount,
		uint32_t set0Bindings, uint32_t set1Bindings, uint32_t pushConstantBytes,
		VulkanPipelineSet& out);
	bool replacePipelineEntry(VulkanPipelineSet& set, uint32_t entryIndex,
		const unsigned char* spvBytes, size_t spvSize, const char* entryName);
	void destroyPipelineSet(VulkanPipelineSet& set);

	void updateStorageDescriptors(const VulkanPipelineSet& set, uint32_t setIndex,
		const VulkanBufferBinding* bindings, uint32_t count);

	bool beginCommands();
	void cmdCopyBuffer(const VulkanBuffer& src, size_t srcOffset,
		const VulkanBuffer& dst, size_t dstOffset, size_t bytes);
	void cmdTransferToComputeBarrier();
	void cmdComputeToComputeBarrier();
	void cmdComputeToTransferBarrier();
	void cmdBindDescriptors(const VulkanPipelineSet& set);
	void cmdDispatch(const VulkanPipelineSet& set, uint32_t entryIndex,
		uint32_t groupCountX, const void* pushData, uint32_t pushBytes);
	bool submitAndWait();

private:
	struct Impl;
	Impl* mImpl = nullptr;
	uint64_t mDevice = 0;
	char mDeviceName[256] = {};
	size_t mMinStorageOffsetAlign = 256;
	uint32_t mMaxWorkGroupInvocations = 256;
	uint32_t mMaxSharedMemorySize = 16384;
	bool mSupportsFloat64 = false;
	int32_t mLastResult = 0;
};

} } // namespace physx::gpudevice

#endif // PXG_VULKAN_COMPUTE_H
