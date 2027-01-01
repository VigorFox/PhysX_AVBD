// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef SNIPPET_WEBGPU_CONFIG_H
#define SNIPPET_WEBGPU_CONFIG_H

#include "PxPhysicsAPI.h"

namespace physx
{
namespace SnippetUtils
{

enum SnippetWebGpuProfile
{
	eWEBGPU_PROFILE_RIGID = 0,
	eWEBGPU_PROFILE_CLOTH = 1,
	eWEBGPU_PROFILE_VOLUME = 2,
	eWEBGPU_PROFILE_PARTICLE = 3
};

// Arena-adaptive GPU dynamics sizing for bounded-arena WebGPU / Emscripten snippets.
// Scales buffer capacities smoothly from the actual device arena size instead of
// duplicating hardcoded constants across every snippet.
inline void applyWebGpuDynamicsConfig(
	physx::PxSceneDesc& sceneDesc,
	physx::PxCudaContextManager* cudaContextManager,
	SnippetWebGpuProfile profile)
{
	using namespace physx;
	const size_t totalArenaBytes = cudaContextManager ? cudaContextManager->getDeviceTotalMemBytes() : 0u;
	const bool compactArena = (totalArenaBytes > 0u && totalArenaBytes <= 384ull * 1024ull * 1024ull);
	const bool isAvbd = (sceneDesc.solverType == PxSolverType::eAVBD);
	PxGpuDynamicsMemoryConfig& cfg = sceneDesc.gpuDynamicsConfig;

	// Compact baseline shared across all profiles.
	cfg.foundLostAggregatePairsCapacity = 1024u;
	cfg.totalAggregatePairsCapacity = 1024u;
	cfg.maxDeformableSurfaceContacts = 1024u;
	cfg.maxDeformableVolumeContacts = 1024u;
	cfg.maxParticleContacts = 1024u;

	switch (profile)
	{
	case eWEBGPU_PROFILE_CLOTH:
		cfg.tempBufferCapacity = (compactArena ? 8u : 16u) * 1024u * 1024u;
		cfg.maxRigidContactCount = 65536u;
		cfg.maxRigidPatchCount = 16384u;
		cfg.heapCapacity = (compactArena ? 8u : 16u) * 1024u * 1024u;
		cfg.foundLostPairsCapacity = 32768u;
		cfg.maxDeformableSurfaceContacts = isAvbd
			? (compactArena ? 65536u : 131072u)
			: (compactArena ? 262144u : 655360u);
		cfg.maxDeformableVolumeContacts = 65536u;
		cfg.maxParticleContacts = 65536u;
		cfg.collisionStackSize = (compactArena ? 16u : 32u) * 1024u * 1024u;
		break;

	case eWEBGPU_PROFILE_VOLUME:
		cfg.tempBufferCapacity = 4u * 1024u * 1024u;
		cfg.maxRigidContactCount = 65536u;
		cfg.maxRigidPatchCount = 16384u;
		cfg.heapCapacity = 8u * 1024u * 1024u;
		cfg.foundLostPairsCapacity = 32768u;
		cfg.maxDeformableSurfaceContacts = 65536u;
		cfg.maxDeformableVolumeContacts = 65536u;
		cfg.maxParticleContacts = 65536u;
		cfg.collisionStackSize = 8u * 1024u * 1024u;
		break;

	case eWEBGPU_PROFILE_PARTICLE:
		cfg.tempBufferCapacity = (compactArena ? 4u : 8u) * 1024u * 1024u;
		cfg.maxRigidContactCount = 32768u;
		cfg.maxRigidPatchCount = 8192u;
		cfg.heapCapacity = (compactArena ? 8u : 16u) * 1024u * 1024u;
		cfg.foundLostPairsCapacity = 16384u;
		cfg.maxParticleContacts = compactArena ? (isAvbd ? 131072u : 65536u) : 524288u;
		cfg.collisionStackSize = (compactArena ? 12u : 32u) * 1024u * 1024u;
		break;

	case eWEBGPU_PROFILE_RIGID:
	default:
		cfg.tempBufferCapacity = (compactArena ? 4u : 8u) * 1024u * 1024u;
		cfg.maxRigidContactCount = 65536u;
		cfg.maxRigidPatchCount = 16384u;
		cfg.heapCapacity = (compactArena ? 8u : 16u) * 1024u * 1024u;
		cfg.foundLostPairsCapacity = 16384u;
		cfg.collisionStackSize = (compactArena ? 8u : 16u) * 1024u * 1024u;
		break;
	}
}

} // namespace SnippetUtils
} // namespace physx

#endif // SNIPPET_WEBGPU_CONFIG_H
