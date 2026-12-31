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

// Smoke/host diagnostics. Deformables are created and attached through the
// public Host actor path; this file intentionally exposes no simulation sidecar.

#include "NpScene.h"
#include "ScScene.h"
#include "DyAvbdCpuSoftAccess.h"
#include "common/PxPhysXCommonConfig.h"
#include "PxsSimpleIslandManager.h"

using namespace physx;
using namespace Dy;

namespace
{
Context* tryDynamicsContext(PxScene* scene)
{
	if(!scene)
		return NULL;
	return static_cast<NpScene*>(scene)->getScScene().getDynamicsContext();
}
} // namespace

extern "C"
{

// P4a: count active IG eDEFORMABLE_VOLUME nodes whose object is Dy::DeformableVolume*.
PX_PHYSX_CORE_API PxU32 avbdHostActiveDeformableVolumeNodeCount(PxScene* scene)
{
	if(!scene)
		return 0;
	Sc::Scene& sc = static_cast<NpScene*>(scene)->getScScene();
	const IG::IslandSim& islandSim = sc.getSimpleIslandManager()->getAccurateIslandSim();
	const PxU32 nb = islandSim.getNbActiveNodes(IG::Node::eDEFORMABLE_VOLUME_TYPE);
	const PxNodeIndex* nodes = islandSim.getActiveNodes(IG::Node::eDEFORMABLE_VOLUME_TYPE);
	PxU32 count = 0;
	for(PxU32 i = 0; i < nb; ++i)
	{
		const IG::Node& node = islandSim.getNode(nodes[i]);
		if(node.mObject)
			++count;
	}
	return count;
}

PX_PHYSX_CORE_API bool avbdHostKernelTableInfo(PxScene* scene, PxU32* deviceKind,
	bool* ldlt6Bound, bool* ldlt3Bound)
{
	PxU32 device = PX_MAX_U32;
	bool a = false;
	bool b = false;
	if(!avbdKernelTableInfo(tryDynamicsContext(scene), device, a, b))
		return false;
	if(deviceKind)
		*deviceKind = device;
	if(ldlt6Bound)
		*ldlt6Bound = a;
	if(ldlt3Bound)
		*ldlt3Bound = b;
	return true;
}

PX_PHYSX_CORE_API bool avbdHostKernelLdltSelfCheck()
{
	return avbdKernelLdltSelfCheck();
}

}
