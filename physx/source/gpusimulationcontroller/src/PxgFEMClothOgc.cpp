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
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.

#include "PxgFEMClothCore.h"
#include <cstdlib>
#include <cstdio>
#include "CudaKernelWrangler.h"
#include "DyDeformableSurface.h"
#include "GuTriangleMesh.h"
#include "PxgArticulationCore.h"
#include "PxgContext.h"
#include "PxgCudaBroadPhaseSap.h"
#include "PxgSimulationCore.h"
#include "PxgCudaSolverCore.h"
#include "PxgCudaUtils.h"
#include "PxgCudaHelpers.h"
#include "PxgFEMCloth.h"
#include "PxgFEMClothCoreKernelIndices.h"
#include "PxgKernelIndices.h"
#include "PxgKernelWrangler.h"
#include "PxgNarrowphaseCore.h"
#include "PxgNpKernelIndices.h"
#include "PxgNphaseImplementationContext.h"
#include "PxgPBDParticleSystemCore.h"
#include "PxgRadixSortKernelIndices.h"
#include "PxgSimulationController.h"
#include "PxgSoftBodyCoreKernelIndices.h"
#include "PxsContext.h"
#include "common/PxProfileZone.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "foundation/PxAssert.h"

#include "PxDeformableSurfaceFlag.h"
#include "PxsRigidBody.h"
#include "PxsTransformCache.h"
#include "PxvGeometry.h"
#include "PxgShapeSimManager.h"
#include "PxShape.h"
#include "geometry/PxSphereGeometry.h"
#include "geometry/PxPlaneGeometry.h"
#include "geometry/PxCapsuleGeometry.h"
#include "geometry/PxBoxGeometry.h"
#include "foundation/PxHashSet.h"
#include <algorithm>
#include "avbd/surface/SurfaceBasisCook.h"

#define CLOTH_GPU_DEBUG 0

namespace physx
{
	namespace
	{
		static PX_FORCE_INLINE PxU32 packOgcBitFloat(PxReal v)
		{
			PxU32 u;
			PxMemCopy(&u, &v, sizeof(u));
			return u;
		}
	}

	void PxgFEMClothCore::releaseOgcClothCache()
	{
		mOgcVertBaseBuf.deallocate();
		mOgcClothInfoBuf.deallocate();
		mOgcLeafListBuf.deallocate();
		mOgcVertBoundBitsBuf.deallocate();
		mOgcPairVertsBuf.deallocate();
		mOgcPairWeightsBuf.deallocate();
		mOgcActiveVertsBuf.deallocate();
		mOgcActiveRhsActWBuf.deallocate();
		mOgcActiveInvMassBuf.deallocate();
		mOgcPairNormalRadiusBuf.deallocate();
		mOgcPairCountBuf.deallocate();
		mOgcRefitPosBuf.deallocate();
		mOgcCheckedPosBuf.deallocate();
		mOgcShellMotionBuf.deallocate();
		mOgcMembraneStencilBuf.deallocate();
		mOgcMembranePredictBuf.deallocate();
		mOgcStencilVerts = 0;
		mOgcStencilMesh = NULL;
		mOgcHingeBoundsBuf.deallocate();
		mOgcDirtyMetaBuf.deallocate();
		mOgcDirtyVertsBuf.deallocate();
		mOgcEscapedLeavesBuf.deallocate();
		mOgcWarmIndicesBuf.deallocate();
		mOgcHostSurfaces.clear();
		mOgcHostVertCounts.clear();
		mOgcHostTriCounts.clear();
		mOgcHostActiveIds.clear();
		mOgcCacheValid = false;
		mOgcHasValidEpoch = false;
		mOgcTotalVerts = 0u;
		mOgcMaxTris = 0u;
		mOgcCachedTotalCloths = 0u;
		mOgcPairCapacity = 0u;
		mOgcActiveSlot = 0u;
		mOgcDirtyStamp = 0u;
		mOgcNbLeaves = 0u;
		mOgcMaxDirtyVerts = 0u;
		mOgcMaxDirtyTris = 0u;
	}

	// Form straight chains of actual mesh edges. A chord can only be in
	// tension if its fine path is stretched. Never bridge a cut or a seam.
	static void cookMembraneStencil(const Gu::TriangleMesh& mesh, PxArray<uint2>& table)
	{
		const PxU32 n = mesh.getNbVerticesFast();
		const PxVec3* p = mesh.getVerticesFast();
		const bool small = mesh.getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
		const void* indices = mesh.getTrianglesFast();
		auto vertex = [&](PxU32 i) { return small ? PxU32(static_cast<const PxU16*>(indices)[i]) : static_cast<const PxU32*>(indices)[i]; };
		PxArray<PxU32> offsets(n+1, 0u);
		const PxU32 count = mesh.getNbTrianglesFast()*3u;
		for (PxU32 i = 0; i < count; ++i) offsets[vertex(i)+1] += 2;
		for (PxU32 i = 1; i <= n; ++i) offsets[i] += offsets[i-1];
		auto cursor = offsets;
		PxArray<PxU32> adj(offsets.back(), 0u);
		for (PxU32 i = 0; i < count; ++i)
		{
			const PxU32 a = vertex(i), b = vertex(i%3==2 ? i-2 : i+1);
			adj[cursor[a]++] = b;
			adj[cursor[b]++] = a;
		}
		for (PxU32 v = 0; v < n; ++v)
		{
			PxU32* first = adj.begin()+offsets[v];
			PxU32* last = adj.begin()+offsets[v+1];
			std::sort(first, last);
			cursor[v] = PxU32(std::unique(first,last)-adj.begin());
		}
		table.resize(3u*n);
		PxArray<uint2> rows[3];
		for (PxU32 v = 0; v < n; ++v)
		{
			for (auto& row : rows) row.clear();
			for (PxU32 j = offsets[v]; j < cursor[v]; ++j)
			{
				PxU32 u = adj[j];
				const PxVec3 edge = p[u]-p[v];
				const PxReal lengthSq = edge.magnitudeSquared();
				if (lengthSq == 0) continue;
				for (PxU32 hop = 2; hop <= 8; ++hop)
				{
					PxU32 next = PX_MAX_U32;
					for (PxU32 k = offsets[u]; k < cursor[u]; ++k)
					{
						const PxU32 w = adj[k];
						if ((p[w]-p[u]-edge).magnitudeSquared() <= 1.e-8f*lengthSq)
						{
							if (next != PX_MAX_U32) { next = PX_MAX_U32; break; }
							next = w;
						}
					}
					if (next == PX_MAX_U32) break;
					u = next;
					if (hop == 2 || hop == 4 || hop == 8)
						rows[hop == 2 ? 0 : hop == 4 ? 1 : 2].pushBack(uint2{u,0u});
				}
			}
			for (PxU32 l = 0; l < 3; ++l)
			{
				table[l*n+v] = uint2{table.size(), rows[l].size()};
				for (const auto& item : rows[l]) table.pushBack(item);
			}
		}
		for (PxU32 l = 0; l < 3; ++l)
			for (PxU32 v = 0; v < n; ++v)
			{
				const uint2 row = table[l*n+v];
				for (PxU32 j = row.x; j < row.x+row.y; ++j)
				{
					const uint2 other = table[l*n+table[j].x];
					for (PxU32 k = other.x; k < other.x+other.y; ++k)
						if (table[k].x == v)
						{
							// A sliding strip of span s shares each fine edge with s
							// translated strips. Partition their contribution before
							// taking the symmetric endpoint average.
							const PxReal span = PxReal(2u << l);
							table[j].y = packOgcBitFloat(1.f/(span*PxMax(row.y, other.y)));
							break;
						}
				}
			}
	}

	bool PxgFEMClothCore::ensureOgcClothCache(CUstream stream)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgBodySimManager& bodySim = mSimController->getBodySimManager();
		const PxU32 nbActive = mSimController->getNbActiveFEMCloths();
		const PxU32 totalCloths = PxMax<PxU32>(1u, core->getNumTotalFEMCloths());
		if (!nbActive)
			return false;

		const PxU32* activeCloths = mSimController->getActiveFEMCloths();
		PxgFEMCloth* femCloths = mSimController->getFEMCloths();

		bool needsRebuild = !mOgcCacheValid || (mOgcCachedTotalCloths != totalCloths) || (mOgcHostActiveIds.size() != nbActive);
		if (!needsRebuild)
		{
			for (PxU32 c = 0u; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh || mOgcHostActiveIds[c] != remapId || remapId >= mOgcHostSurfaces.size() ||
					mOgcHostSurfaces[remapId] != surf || mOgcHostVertCounts[remapId] != mesh->getNbVerticesFast() ||
					mOgcHostTriCounts[remapId] != mesh->getNbTrianglesFast() ||
					(mOgcStencilMesh && (mesh != mOgcStencilMesh || surf->getCore().materialHandles.size() != 1)))
				{
					needsRebuild = true;
					break;
				}
			}
		}

		if (needsRebuild)
		{
			mOgcStencilVerts = 0;
			mOgcStencilMesh = NULL;
			PxArray<uint2> membraneStencil;
			mOgcHostSurfaces.resize(totalCloths);
			mOgcHostVertCounts.resize(totalCloths);
			mOgcHostTriCounts.resize(totalCloths);
			mOgcHostActiveIds.resize(nbActive);

			PxArray<PxU32> vertBaseHost(totalCloths, 0u);
			PxArray<float4> clothInfoHost(totalCloths);
			PxArray<uint2> ogcLeavesHost;
			PxArray<PxU32> hingeOffsets(totalCloths, 0u);
			size_t shellWords = totalCloths;
			for (PxU32 i = 0u; i < totalCloths; ++i)
			{
				mOgcHostSurfaces[i] = NULL;
				mOgcHostVertCounts[i] = 0u;
				mOgcHostTriCounts[i] = 0u;
				clothInfoHost[i] = float4{ 0.01f, 0.05f, 0.04f, 0.016f };
			}

			mOgcTotalVerts = 0u;
			mOgcMaxTris = 0u;
			PxU32 totalTris = 0u;
			for (PxU32 c = 0u; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				mOgcHostActiveIds[c] = remapId;
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh || remapId >= totalCloths)
					return false;

				const PxU32 nbVerts = mesh->getNbVerticesFast();
				const PxU32 nbTris = mesh->getNbTrianglesFast();
				const PxVec3* restVerts = mesh->getVerticesFast();
				const bool has16Bit = mesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
				const PxU16* tris16 = has16Bit ? static_cast<const PxU16*>(mesh->getTrianglesFast()) : NULL;
				const PxU32* tris32 = !has16Bit ? static_cast<const PxU32*>(mesh->getTrianglesFast()) : NULL;

				PxReal totalRestArea = 0.0f;
				for (PxU32 t = 0u; t < nbTris; ++t)
				{
					const PxU32 i0 = has16Bit ? PxU32(tris16[3 * t + 0]) : tris32[3 * t + 0];
					const PxU32 i1 = has16Bit ? PxU32(tris16[3 * t + 1]) : tris32[3 * t + 1];
					const PxU32 i2 = has16Bit ? PxU32(tris16[3 * t + 2]) : tris32[3 * t + 2];
					const PxVec3 e = restVerts[i1] - restVerts[i0];
					const PxVec3 f = restVerts[i2] - restVerts[i0];
					totalRestArea += 0.5f * e.cross(f).magnitude();
				}

				const PxReal hChar = (nbTris > 0u && totalRestArea > 1.0e-12f) ? PxSqrt(2.0f * totalRestArea / PxReal(nbTris)) : 0.05f;
				const PxReal restOff = PxMax(1.0e-4f, femCloths[remapId].mRestDistance);
				const PxReal rOgc = PxMax(restOff, PxMin(0.12f * hChar, 3.0f * restOff));

				if (mIsTGS && nbActive == 1 && nbTris && femCloths[remapId].mRestPosition && surf->getCore().materialHandles.size() == 1)
				{
					mOgcStencilMesh = mesh;
					cookMembraneStencil(*mesh, membraneStencil);
					if (membraneStencil.size() > 3u*nbVerts)
						mOgcStencilVerts = nbVerts;
				}
				mOgcHostSurfaces[remapId] = surf;
				mOgcHostVertCounts[remapId] = nbVerts;
				mOgcHostTriCounts[remapId] = nbTris;
				vertBaseHost[remapId] = mOgcTotalVerts;
				hingeOffsets[remapId] = PxU32(shellWords);
				const size_t hinges = femCloths[remapId].mNbTrianglePairs;
				shellWords += hinges + (hinges + 31u) / 32u;
				if (shellWords > PX_MAX_U32 / sizeof(PxU32))
					return false;
				clothInfoHost[remapId] = float4{ rOgc, hChar, PxMax(2.6f * rOgc, 2.0f * femCloths[remapId].mOriginalContactOffset), 0.40f * PxMax(2.6f * rOgc, 2.0f * femCloths[remapId].mOriginalContactOffset) };
				mOgcTotalVerts += nbVerts;
				totalTris += nbTris;
				mOgcMaxTris = PxMax(mOgcMaxTris, nbTris);

				Gu::BV32Tree* bv32Tree = mesh->mGRB_BV32Tree;
				if (bv32Tree && bv32Tree->mPackedNodes)
				{
					for (PxU32 n = 0u; n < bv32Tree->mNbPackedNodes; ++n)
					{
						const Gu::BV32DataPacked& pn = bv32Tree->mPackedNodes[n];
						for (PxU32 s = 0u; s < pn.mNbNodes; ++s)
						{
							if (pn.isLeaf(s))
								ogcLeavesHost.pushBack(uint2{ remapId, (n << 5u) | s });
						}
					}
				}
			}

			const PxU32 vCap = PxMax<PxU32>(1u, mOgcTotalVerts);
			const PxU32 pairCapFloor = PxMax<PxU32>(65536u, mMaxContacts);
			mOgcPairCapacity = PxClamp<PxU32>(vCap * 16u, 65536u, pairCapFloor);
			mOgcNbLeaves = ogcLeavesHost.size();
			mOgcMaxDirtyVerts = 0u;
			mOgcMaxDirtyTris = 0u;

			if (mOgcStencilVerts)
			{
				mOgcMembraneStencilBuf.allocate(membraneStencil.size()*sizeof(uint2), PX_FL);
				mOgcMembranePredictBuf.allocate(mOgcStencilVerts*sizeof(float4), PX_FL);
				mCudaContext->memcpyHtoDAsync(mOgcMembraneStencilBuf.getDevicePtr(), membraneStencil.begin(),
					membraneStencil.size()*sizeof(uint2), stream);
			}
			mOgcVertBaseBuf.allocate(totalCloths * sizeof(PxU32), PX_FL);
			mOgcClothInfoBuf.allocate(totalCloths * sizeof(float4), PX_FL);
			// Ordinary and midpoint refresh modes, then the escaped leaf count and (leaf, mask) entries.
			mOgcEscapedLeavesBuf.allocate((2u * size_t(mOgcNbLeaves) + 3u) * sizeof(PxU32), PX_FL);
			mOgcLeafListBuf.allocate(PxMax<PxU32>(1u, mOgcNbLeaves) * sizeof(uint2), PX_FL);
			mOgcVertBoundBitsBuf.allocate(size_t(vCap) * sizeof(float4), PX_FL);
			mOgcRefitPosBuf.allocate(vCap * sizeof(float4), PX_FL);
			mOgcShellMotionBuf.allocate(size_t(vCap) * shellMotionStride() * sizeof(PxU32), PX_FL);
			mOgcHingeBoundsBuf.allocate(shellWords * sizeof(PxU32), PX_FL);
			mCudaContext->memcpyHtoDAsync(mOgcHingeBoundsBuf.getDevicePtr(), hingeOffsets.begin(), totalCloths * sizeof(PxU32), stream);
			mOgcPairVertsBuf.allocate(mOgcPairCapacity * sizeof(uint4), PX_FL);
			mOgcPairWeightsBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcActiveVertsBuf.allocate(mOgcPairCapacity * sizeof(uint4), PX_FL);
			mOgcActiveRhsActWBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcActiveInvMassBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcPairNormalRadiusBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcPairCountBuf.allocate(8u * sizeof(PxU32), PX_FL);
			mOgcWarmIndicesBuf.allocate(2u * mOgcPairCapacity * sizeof(PxU32), PX_FL);

			mCudaContext->memsetD32Async(mOgcVertBoundBitsBuf.getDevicePtr(), 0u, size_t(vCap) * 4u, stream);
			mCudaContext->memsetD32Async(mOgcPairCountBuf.getDevicePtr(), 0u, 8u, stream);
			mCudaContext->memsetD32Async(mOgcShellMotionBuf.getDevicePtr(),
				shellMotionStride() == 1u ? 0x7f7fffffu : 0xffffffffu, size_t(vCap) * shellMotionStride(), stream);

			if (mOgcNbLeaves > 0u)
				mCudaContext->memcpyHtoDAsync(mOgcLeafListBuf.getDevicePtr(), ogcLeavesHost.begin(), mOgcNbLeaves * sizeof(uint2), stream);
			mCudaContext->memcpyHtoDAsync(mOgcVertBaseBuf.getDevicePtr(), vertBaseHost.begin(), totalCloths * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mOgcClothInfoBuf.getDevicePtr(), clothInfoHost.begin(), totalCloths * sizeof(float4), stream);
			mOgcCachedTotalCloths = totalCloths;
			mOgcCacheValid = true;
			mOgcHasValidEpoch = false;
			mOgcActiveSlot = 0u;
			mOgcDirtyStamp = 0u;
		}
		return mOgcTotalVerts > 0u;
	}

	void PxgFEMClothCore::prepareOgcClothRigidDistances(CUstream stream)
	{
		if (mIsAVBD || mCudaContext->isCudaBackend())
			return;
		const PxU32 nbActive = mSimController->getNbActiveFEMCloths();
		if (!nbActive || mSpeculativeCCDContactOffset.getSize() == 0)
			return;
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		const PxU32 npElems = npCore ? PxU32(npCore->mGpuContactDistance.getSize() / sizeof(PxReal)) : 0u;
		if (!npElems)
			return;

		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcInfod = 0;
		CUdeviceptr specOffd = mSpeculativeCCDContactOffset.getDevicePtr();
		CUdeviceptr bpOutd = 0;
		const PxU32 bpElems = 0u;
		CUdeviceptr npOutd = npCore->mGpuContactDistance.getDevicePtr();
		const PxU32 mode = 0u;
		CUdeviceptr updatePairsd = 0;

		CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_PREPARE_DISTANCES);
		PxCudaKernelParam params[] = {
			PX_CUDA_KERNEL_PARAM(femClothsd),
			PX_CUDA_KERNEL_PARAM(activeClothsd),
			PX_CUDA_KERNEL_PARAM(nbActive),
			PX_CUDA_KERNEL_PARAM(ogcInfod),
			PX_CUDA_KERNEL_PARAM(specOffd),
			PX_CUDA_KERNEL_PARAM(bpOutd),
			PX_CUDA_KERNEL_PARAM(bpElems),
			PX_CUDA_KERNEL_PARAM(npOutd),
			PX_CUDA_KERNEL_PARAM(npElems),
			PX_CUDA_KERNEL_PARAM(mode),
			PX_CUDA_KERNEL_PARAM(updatePairsd)
		};
		const PxU32 numBlocks = PxMax(1u, (nbActive + 63u) / 64u);
		CUresult res = mCudaContext->launchKernel(fn, numBlocks, 1, 1, 64u, 1, 1, 0, stream, params, sizeof(params), 0, PX_FL);
		PX_ASSERT(res == CUDA_SUCCESS);
		PX_UNUSED(res);
	}

	void PxgFEMClothCore::prepareOgcClothCollision(PxU32 nbActiveFEMCloths, PxReal subDt, PxU32 iter, PxU32 maxIter, bool forceRefresh)
	{
		if (!nbActiveFEMCloths || !ensureOgcClothCache(mStream))
			return;

		forceRefresh = forceRefresh || !mOgcHasValidEpoch;
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		const PxU32 numDiffClothTests = npCore ? npCore->getExistingContactManagers(GPU_BUCKET_ID::eFemCloths).mCpuContactManagerMapping.size() : 0u;
		const PxU32 nbEpochs = mIsTGS ? PxMin<PxU32>(2u, PxMax<PxU32>(1u, maxIter)) : 1u;
		const PxU32 refreshStride = mIsTGS ? PxMax<PxU32>(1u, maxIter / nbEpochs) : PxMax<PxU32>(1u, maxIter);
		const bool multiClothSubstepGate = (numDiffClothTests > 0u && !forceRefresh && ((iter % refreshStride) != 0u));

		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcVertBased = mOgcVertBaseBuf.getDevicePtr();
		CUdeviceptr ogcInfod = mOgcClothInfoBuf.getDevicePtr();
		CUdeviceptr ogcLeafListd = mOgcLeafListBuf.getDevicePtr();
		CUdeviceptr epochBounds = mOgcRefitPosBuf.getDevicePtr();
		CUdeviceptr ogcBoundBitsd = mOgcVertBoundBitsBuf.getDevicePtr();
		CUdeviceptr ogcPairCountd = mOgcPairCountBuf.getDevicePtr();
		CUdeviceptr ogcPairVertsd = mOgcPairVertsBuf.getDevicePtr();
		CUdeviceptr ogcPairNRd = mOgcPairNormalRadiusBuf.getDevicePtr();
		CUdeviceptr specOffd = mSpeculativeCCDContactOffset.getDevicePtr();
		CUdeviceptr updatePairsd = mUpdateClothContactPairs.getDevicePtr();
		CUdeviceptr vtInfosd = mVolumeContactOrVTContactInfoBuffer.getDevicePtr();
		CUdeviceptr vtCountd = mVolumeContactOrVTContactCountBuffer.getDevicePtr();
		CUdeviceptr eeInfosd = mEEContactInfoBuffer.getDevicePtr();
		CUdeviceptr eeCountd = mEEContactCountBuffer.getDevicePtr();
		CUdeviceptr bpOutd = mGpuContext->mGpuBp ? mGpuContext->mGpuBp->getContactDistBuffer().getDevicePtr() : 0;
		const PxU32 bpElems = mGpuContext->mGpuBp ? PxU32(mGpuContext->mGpuBp->getContactDistBuffer().getSize() / sizeof(PxReal)) : 0u;
		CUdeviceptr npOutd = (numDiffClothTests > 0u && npCore) ? npCore->mGpuContactDistance.getDevicePtr() : 0;
		const PxU32 npElems = (numDiffClothTests > 0u && npCore) ? PxU32(npCore->mGpuContactDistance.getSize() / sizeof(PxReal)) : 0u;
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 vertBlocks = PxMax(1u, (maxVerts + 255u) / 256u);
		const PxReal subDtSafe = PxMax(subDt, 1.0e-5f);
		const PxReal epochDtSafe = (numDiffClothTests > 0u)
			? PxMax(subDtSafe * PxReal(mIsTGS ? PxMin<PxU32>(refreshStride, maxIter - iter) : 1u), 1.0e-5f)
			: (subDtSafe * PxReal(PxMax<PxU32>(1u, maxIter)));
		const PxU32 compileBlocks = PxClamp<PxU32>((mMaxContacts / 4u + 255u) / 256u, 64u, 256u);
		CUdeviceptr nullPtr = 0;

		CUdeviceptr refreshModes = mOgcEscapedLeavesBuf.getDevicePtr();
		// The speculative offset is fixed by preIntegrate for the entire frame.
		if (iter > 0u && !forceRefresh && numDiffClothTests == 0u)
		{
			const bool midpoint = iter == PxMax(1u, maxIter / 2u);
			CUdeviceptr substepMode = refreshModes + (midpoint ? sizeof(PxU32) : 0u);

			{
				CUfunction initFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_INIT_EPOCH);
				const PxReal zeroPredDt = 0.0f;
				const PxU32 predModeOff = 0u;
				PxCudaKernelParam iParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(activeClothsd),
					PX_CUDA_KERNEL_PARAM(ogcVertBased),
					PX_CUDA_KERNEL_PARAM(ogcInfod),
					PX_CUDA_KERNEL_PARAM(epochBounds),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(substepMode),
					PX_CUDA_KERNEL_PARAM(vtCountd),
					PX_CUDA_KERNEL_PARAM(eeCountd),
					PX_CUDA_KERNEL_PARAM(zeroPredDt),
					PX_CUDA_KERNEL_PARAM(predModeOff)
				};
				CUresult res = mCudaContext->launchKernel(initFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, mStream, iParams, sizeof(iParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}

			if (mOgcNbLeaves > 0u)
			{
				CUfunction leafFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_SELF_MIDPHASE_LEAF);
				const PxReal leafEpochDt = subDtSafe * 2.0f;
				const PxReal bv32PadScale = 1.25f * PxReal(iter) / PxReal(PxMax<PxU32>(1u, maxIter));
				const PxU32 leafBlocks = PxClamp<PxU32>(mOgcNbLeaves, 1u, 65535u);
				CUdeviceptr escaped = refreshModes + 2u * sizeof(PxU32);
				if (midpoint)
				{
					CUfunction findFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_FIND_ESCAPED_LEAVES);
					PxCudaKernelParam params[] = { PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(ogcLeafListd),
						PX_CUDA_KERNEL_PARAM(mOgcNbLeaves), PX_CUDA_KERNEL_PARAM(ogcVertBased), PX_CUDA_KERNEL_PARAM(epochBounds),
						PX_CUDA_KERNEL_PARAM(leafEpochDt), PX_CUDA_KERNEL_PARAM(substepMode), PX_CUDA_KERNEL_PARAM(escaped) };
					CUresult res = mCudaContext->launchKernel(findFn, leafBlocks, 1, 1, 32, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
					PX_ASSERT(res == CUDA_SUCCESS);
					PX_UNUSED(res);
				}
				PxCudaKernelParam lParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(ogcLeafListd),
					PX_CUDA_KERNEL_PARAM(mOgcNbLeaves),
					PX_CUDA_KERNEL_PARAM(ogcInfod),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcPairVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairNRd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(leafEpochDt),
					PX_CUDA_KERNEL_PARAM(substepMode),
					PX_CUDA_KERNEL_PARAM(bv32PadScale),
					PX_CUDA_KERNEL_PARAM(escaped)
				};
				CUresult res = mCudaContext->launchKernel(leafFn, PxMin(512u, leafBlocks), 1u, 1u, 32u, 1, 1, 0, mStream, lParams, sizeof(lParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}
			return;
		}

		// 2. Update adaptive query distances at frame/epoch start
		if (forceRefresh || iter == 0u)
		{
			CUfunction prepDistFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_PREPARE_DISTANCES);
			const PxU32 mode = (numDiffClothTests > 0u) ? PxMax<PxU32>(1u, nbEpochs) : 1u;
			PxCudaKernelParam dParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(nbActiveFEMCloths),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(specOffd),
				PX_CUDA_KERNEL_PARAM(bpOutd),
				PX_CUDA_KERNEL_PARAM(bpElems),
				PX_CUDA_KERNEL_PARAM(npOutd),
				PX_CUDA_KERNEL_PARAM(npElems),
				PX_CUDA_KERNEL_PARAM(mode),
				PX_CUDA_KERNEL_PARAM(refreshModes)
			};
			CUresult res = mCudaContext->launchKernel(prepDistFn, 1u, 1, 1, 64u, 1, 1, 0, mStream, dParams, sizeof(dParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
		}

		// 3. Full warp-per-primitive pass (iter == 0 with predicted-midpoint BV32, or multi-cloth mid-frame refit)
		if (multiClothSubstepGate)
		{
			mCudaContext->memcpyDtoDAsync(updatePairsd, refreshModes, sizeof(PxU32), mStream);
		}
		const bool usePredMidphase = (iter == 0u && numDiffClothTests == 0u && mOgcNbLeaves > 0u);
		const PxReal predDt = usePredMidphase ? (0.50f * epochDtSafe) : 0.0f;
		const PxU32 predModeInit = multiClothSubstepGate ? 0u : ((usePredMidphase ? 1u : 0u) | 4u);
		CUfunction initFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_INIT_EPOCH);
		{
			PxCudaKernelParam iParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(ogcVertBased),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(epochBounds),
				PX_CUDA_KERNEL_PARAM(ogcPairCountd),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(vtCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(predDt),
				PX_CUDA_KERNEL_PARAM(predModeInit)
			};
			CUresult res = mCudaContext->launchKernel(initFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, mStream, iParams, sizeof(iParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
		}
		auto compilePairs = [&](PxU32 predictedMidphase)
		{
			CUfunction compileFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_COMPILE_PAIRS);
			for (PxU32 isEE = 0u; isEE <= 1u; ++isEE)
			{
				CUdeviceptr infosd = (isEE == 0u) ? vtInfosd : eeInfosd;
				CUdeviceptr cntd = (isEE == 0u) ? vtCountd : eeCountd;
				PxCudaKernelParam cParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(infosd),
					PX_CUDA_KERNEL_PARAM(cntd),
					PX_CUDA_KERNEL_PARAM(ogcVertBased),
					PX_CUDA_KERNEL_PARAM(ogcInfod),
					PX_CUDA_KERNEL_PARAM(ogcBoundBitsd),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcPairVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairNRd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(isEE),
					PX_CUDA_KERNEL_PARAM(predictedMidphase),
					PX_CUDA_KERNEL_PARAM(mMaxContacts),
					PX_CUDA_KERNEL_PARAM(epochDtSafe),
					PX_CUDA_KERNEL_PARAM(updatePairsd)
				};
				CUresult res = mCudaContext->launchKernel(compileFn, compileBlocks, 1u, 1u, 256u, 1, 1, 0, mStream, cParams, sizeof(cParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}
		};
		if (usePredMidphase)
		{
			const PxU32 refitModePred = 0u;
			const PxReal zeroF = 0.0f;
			CUfunction refitLeavesFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_REFIT_LEAVES);
			const PxU32 leafBlocks = PxClamp<PxU32>(mOgcNbLeaves, 1u, 65535u);
			PxCudaKernelParam rlParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(ogcLeafListd),
				PX_CUDA_KERNEL_PARAM(mOgcNbLeaves),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(refitModePred)
			};
			CUresult res = mCudaContext->launchKernel(refitLeavesFn, leafBlocks, 1u, 1u, 32u, 1, 1, 0, mStream, rlParams, sizeof(rlParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);

			CUfunction refitIntFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_REFIT_INTERNAL);
			PxCudaKernelParam riParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(nullPtr),
				PX_CUDA_KERNEL_PARAM(nullPtr),
				PX_CUDA_KERNEL_PARAM(nullPtr),
				PX_CUDA_KERNEL_PARAM(zeroF),
				PX_CUDA_KERNEL_PARAM(refitModePred)
			};
			res = mCudaContext->launchKernel(refitIntFn, nbActiveFEMCloths, 1u, 1u, 512u, 1, 1, 0, mStream, riParams, sizeof(riParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);

			{
				const PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;
				const PxU32 maxClothVerts = core->getMaxClothVerts();
				const PxU32 maxClothActiveEdgeTris = core->getMaxClothTrianglesWithActiveEdges();
				const PxU32 vtBlocks = PxMax(1u, (maxClothVerts + numWarpsPerBlock - 1u) / numWarpsPerBlock);
				const PxU32 eeBlocks = PxMax(1u, (maxClothActiveEdgeTris + numWarpsPerBlock - 1u) / numWarpsPerBlock);

				for (PxU32 isEE = 0u; isEE <= 1u; ++isEE)
				{
					CUdeviceptr count = isEE ? eeCountd : vtCountd;
					CUdeviceptr infos = isEE ? eeInfosd : vtInfosd;
					PxCudaKernelParam params[] = {
						PX_CUDA_KERNEL_PARAM(activeClothsd),
						PX_CUDA_KERNEL_PARAM(femClothsd),
						PX_CUDA_KERNEL_PARAM(ogcInfod),
						PX_CUDA_KERNEL_PARAM(count),
						PX_CUDA_KERNEL_PARAM(infos),
						PX_CUDA_KERNEL_PARAM(mMaxContacts),
						PX_CUDA_KERNEL_PARAM(updatePairsd)
					};
					CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
						PxU16(isEE ? PxgKernelIds::CLOTH_OGC_MIDPHASE_EE : PxgKernelIds::CLOTH_OGC_MIDPHASE_VT));
					res = mCudaContext->launchKernel(fn, isEE ? eeBlocks : vtBlocks, nbActiveFEMCloths, 1u,
						WARP_SIZE, numWarpsPerBlock, 1u, 0, mStream, params, sizeof(params), 0, PX_FL);
					PX_ASSERT(res == CUDA_SUCCESS);
					PX_UNUSED(res);
				}
				compilePairs(1u);
			}

			const PxReal zeroPredDt = 0.0f;
			const PxU32 predModeRestore = 2u;
			PxCudaKernelParam rParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(ogcVertBased),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(epochBounds),
				PX_CUDA_KERNEL_PARAM(ogcPairCountd),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(vtCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(zeroPredDt),
				PX_CUDA_KERNEL_PARAM(predModeRestore)
			};
			res = mCudaContext->launchKernel(initFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, mStream, rParams, sizeof(rParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
			return;
		}
		else if (iter > 0u)
		{
			refitBound(nbActiveFEMCloths, mStream);
		}

		selfCollision(true);
		selfCollision(false);
		if (numDiffClothTests > 0u)
		{
			differentClothCollision(true);
			differentClothCollision(false);
		}
		clampContactCounts();
		{
			CUfunction clampFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLAMP_MAX_VALUES);
			PxCudaKernelParam clParams[] = {
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(mMaxContacts)
			};
			CUresult res = mCudaContext->launchKernel(clampFn, 1, 1, 1, 1, 1, 1, 0, mStream, clParams, sizeof(clParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
		}

		compilePairs(0u);
	}

	bool PxgFEMClothCore::hasOgcSelfCollisionEnabled() const
	{
		if (mCudaContext->isCudaBackend())
			return false;
		PxgBodySimManager& bodySim = mSimController->getBodySimManager();
		const Cm::PinnableArray<PxU32>& activeCloths = bodySim.mActiveFEMCloths;
		const PxArray<Dy::DeformableSurface*>& surfaces = bodySim.mDeformableSurfaces;
		for (PxU32 i = 0u; i < activeCloths.size(); ++i)
		{
			const PxU32 idx = activeCloths[i];
			if (idx < surfaces.size() && surfaces[idx] &&
				surfaces[idx]->getCore().surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_OGC_SELF_COLLISION))
			{
				return true;
			}
		}
		return false;
	}

	void PxgFEMClothCore::solveOgcClothCollision(PxU32 nbActiveFEMCloths, PxReal dt, PxU32 numPasses, PxU32 warmStartMode, bool clearWarmAtEnd)
	{
		if (!nbActiveFEMCloths || !mOgcCacheValid)
			return;

		PxgSimulationCore* core = mSimController->getSimulationCore();
		const PxU32 nbPasses = (warmStartMode == 3u) ? numPasses : PxMax(numPasses, core->getMaxNbCollisionSubsteps());
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcPairCountd = mOgcPairCountBuf.getDevicePtr();
		CUdeviceptr ogcPairVertsd = mOgcPairVertsBuf.getDevicePtr();
		CUdeviceptr ogcPairWeightsd = mOgcPairWeightsBuf.getDevicePtr();
		CUdeviceptr ogcActiveVertsd = mOgcActiveVertsBuf.getDevicePtr();
		CUdeviceptr ogcActiveRhsActWd = mOgcActiveRhsActWBuf.getDevicePtr();
		CUdeviceptr ogcActiveInvMassd = mOgcActiveInvMassBuf.getDevicePtr();
		CUdeviceptr ogcPairNRd = mOgcPairNormalRadiusBuf.getDevicePtr();
		CUdeviceptr ogcVertBased = mOgcVertBaseBuf.getDevicePtr();
		CUdeviceptr ogcBoundBitsd = mOgcVertBoundBitsBuf.getDevicePtr();
		CUdeviceptr ogcWarmIndicesd = mOgcWarmIndicesBuf.getDevicePtr();
		CUfunction filterFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_FILTER_ACTIVE_PAIRS);
		CUfunction solveFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_SOLVE_CONTACTS);
		const PxU32 filterBlocks = PxClamp<PxU32>((mOgcPairCapacity / 4u + 255u) / 256u, 32u, 64u);

		for (PxU32 subIt = 0u; subIt < nbPasses; ++subIt)
		{
			const PxU32 warmMode = (subIt == 0u) ? warmStartMode : ((warmStartMode == 0u) ? 1u : 3u);
			const PxU32 clearWarm = (clearWarmAtEnd && (subIt + 1u == nbPasses)) ? 1u : 0u;
			// The first warm list can contain almost as many candidates as the raw list.
			const PxU32 curFilterBlocks = warmMode == 3u ? PxMin<PxU32>(filterBlocks, 48u) : filterBlocks;
			const PxU32 curSolveBlocks = 24u;
			{
				PxCudaKernelParam fParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcPairVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairNRd),
					PX_CUDA_KERNEL_PARAM(ogcVertBased),
					PX_CUDA_KERNEL_PARAM(ogcBoundBitsd),
					PX_CUDA_KERNEL_PARAM(ogcActiveVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairWeightsd),
					PX_CUDA_KERNEL_PARAM(ogcActiveRhsActWd),
					PX_CUDA_KERNEL_PARAM(ogcActiveInvMassd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(ogcWarmIndicesd),
					PX_CUDA_KERNEL_PARAM(mOgcActiveSlot),
					PX_CUDA_KERNEL_PARAM(warmMode),
					PX_CUDA_KERNEL_PARAM(dt)
				};
				CUresult res = mCudaContext->launchKernel(filterFn, curFilterBlocks, 1, 1, 256u, 1, 1, 0, mStream, fParams, sizeof(fParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}

			{
				const PxU32 passMode = 1u;
				PxCudaKernelParam sParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcActiveVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairWeightsd),
					PX_CUDA_KERNEL_PARAM(ogcActiveRhsActWd),
					PX_CUDA_KERNEL_PARAM(ogcActiveInvMassd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(passMode),
					PX_CUDA_KERNEL_PARAM(mOgcActiveSlot),
					PX_CUDA_KERNEL_PARAM(clearWarm)
				};
				CUresult res = mCudaContext->launchKernel(solveFn, curSolveBlocks, 1, 1, 256u, 1, 1, 0, mStream, sParams, sizeof(sParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}
			applyExternalDelta(nbActiveFEMCloths, dt, mStream);
			mOgcActiveSlot ^= 1u;
		}
	}

	void PxgFEMClothCore::clampOgcClothBounds(PxU32 nbActiveFEMCloths, PxReal invDt, PxReal dt, CUstream stream)
	{
		if (!nbActiveFEMCloths || !mOgcCacheValid)
			return;

		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcVertBased = mOgcVertBaseBuf.getDevicePtr();
		CUdeviceptr ogcBoundBitsd = mOgcVertBoundBitsBuf.getDevicePtr();
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 vertBlocks = PxMax(1u, (maxVerts + 255u) / 256u);

		CUfunction clampFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_CLAMP_BOUNDS);
		PxCudaKernelParam cParams[] = {
			PX_CUDA_KERNEL_PARAM(femClothsd),
			PX_CUDA_KERNEL_PARAM(activeClothsd),
			PX_CUDA_KERNEL_PARAM(ogcVertBased),
			PX_CUDA_KERNEL_PARAM(ogcBoundBitsd),
			PX_CUDA_KERNEL_PARAM(invDt),
			PX_CUDA_KERNEL_PARAM(dt)
		};
		CUresult res = mCudaContext->launchKernel(clampFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, stream, cParams, sizeof(cParams), 0, PX_FL);
		PX_ASSERT(res == CUDA_SUCCESS);
		PX_UNUSED(res);
	}

} // namespace physx
