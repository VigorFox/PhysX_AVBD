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
		struct PxgAvbdClothMeta
		{
			PxU64 mPositionInvMassPtr;
			PxU64 mVelocityInvMassPtr;
			PxU64 mAccumulatedDeltaPosPtr;
			PxU64 mDeltaPosPtr;
			PxU64 mRestPositionPtr;
			PxU64 mTriangleVertexIndicesPtr;
			PxU32 mVertBase;
			PxU32 mNbVerts;
			PxU32 mTriBase;
			PxU32 mNbTris;
			PxU32 mHingeBase;
			PxU32 mNbHinges;
			PxU32 mElementIndex;
			PxU32 mGpuRemapIndex;
			PxReal mRestOffset;
			PxReal mContactOffset;
			PxReal mSelfFilterDist;
			PxReal mLinearDamping;
			PxReal mMaxLinearVelocity;
			PxReal mDynamicFriction;
			PxReal mOgcRadius;
			PxReal mCharEdgeLen;
			PxReal mSelfQueryDist;
			PxReal mInterHalfRadius;
			PxReal mArealStiff;
			PxReal mMaxSubDisp;
		};
		PX_COMPILE_TIME_ASSERT(sizeof(PxgAvbdClothMeta) == 128);
		PX_COMPILE_TIME_ASSERT(sizeof(PxgFEMCloth) == 400 && PX_OFFSET_OF(PxgFEMCloth, mIsActive) == 380);

		struct PxgAvbdAnalyticObstacle
		{
			float4 mPosType;
			float4 mQuat;
			float4 mGeomFriction;
			float4 mLinVelRest;
			float4 mAngVelFlags;
			float4 mComPad;
		};
		PX_COMPILE_TIME_ASSERT(sizeof(PxgAvbdAnalyticObstacle) == 96);

		struct PxgAvbdGlobalDesc
		{
			PxU64 mClothMetas;
			PxU64 mClothIdToSlot;
			PxU64 mXStart;
			PxU64 mXHat;
			PxU64 mXDcd;
			PxU64 mXColorSnap;
			PxU64 mMinBoundBits;
			PxU64 mVertColors;
			PxU64 mColorVertOrder;
			PxU64 mTriVerts;
			PxU64 mTriDmInv;
			PxU64 mTriMat;
			PxU64 mVertTriOffsets;
			PxU64 mVertTriRefs;
			PxU64 mHingeVerts;
			PxU64 mHingeRest;
			PxU64 mVertHingeOffsets;
			PxU64 mVertHingeRefs;
			PxU64 mVertContactCounts;
			PxU64 mVertContactRefs;
			PxU64 mOgcCounts;
			PxU64 mOgcVerts;
			PxU64 mOgcWeights;
			PxU64 mOgcNormalC0;
			PxU64 mOgcTan0Mu;
			PxU64 mOgcTan1Radius;
			PxU64 mOgcRigidSlipStiff;
			PxU64 mOgcDualState;
			PxU64 mOgcRigidMeta;
			PxU64 mObstacles;
			PxU64 mObstacleDualState;
			PxU32 mNbActiveCloths;
			PxU32 mTotalVerts;
			PxU32 mTotalTris;
			PxU32 mTotalHinges;
			PxU32 mMaxOgcContacts;
			PxU32 mNbObstacles;
			PxU32 mMaxContactsPerVert;
			PxU32 mMaxObsPerVert;
			PxReal mGravityX;
			PxReal mGravityY;
			PxReal mGravityZ;
			PxReal mDt;
			PxReal mGamma;
			PxReal mSheetRadius;
			PxReal mPenBeta;
			PxReal mPenMax;
			PxU64  mHandledObsNodes;
			PxU32  mNbHandledObsNodes;
			PxU32  mAvbdFlags;
			PxReal mMaxSubEpochDisp;
			PxU32  mRigidMaterialCount;
			PxU64  mVertTetherOffsets;
			PxU64  mTetherData;
			PxU64  mBasisData;
			PxU64  mBasisScratch;
			PxU64  mDynRigidRows;
			PxU32  mMaxDynRigidRows;
			PxU32  mPadDyn;
		};
		PX_COMPILE_TIME_ASSERT(sizeof(PxgAvbdGlobalDesc) == 384);

		static PX_FORCE_INLINE PxU32 packAvbdBitFloat(PxReal v)
		{
			PxU32 u;
			PxMemCopy(&u, &v, sizeof(u));
			return u;
		}

		// All offsets are in uint4 records. Each level has a header, per-support
		// ranges/stiffness, the transpose stencil, and two records per vertex.
		static void packAvbdLevel(PxArray<uint4>& data, const SurfaceBasisCook& level, PxU32 index)
		{
			uint4 header = {};
			header.x = data.size();
			header.w = level.stiffness.size();
			for (PxU32 i = 0; i < header.w; ++i)
				data.pushBack(uint4{level.offsets[i], level.offsets[i+1], packAvbdBitFloat(level.stiffness[i]), packAvbdBitFloat(level.diagonal[i])});
			header.y = data.size();
			for (const auto& t : level.terms)
				data.pushBack(uint4{t.vertex, packAvbdBitFloat(t.weight), 0u, 0u});
			header.z = data.size();
			for (const auto& p : level.interpolation)
			{
				data.pushBack(uint4{p.id[0], p.id[1], p.id[2], p.id[3]});
				data.pushBack(uint4{packAvbdBitFloat(p.w[0]), packAvbdBitFloat(p.w[1]),
					packAvbdBitFloat(p.w[2]), packAvbdBitFloat(p.w[3])});
			}
			data[index] = header;
		}

		struct AvbdEdgeKey
		{
			PxU32 vMin;
			PxU32 vMax;
			PxU32 triIdx;
			PxU32 oppVert;
			PxU8  sameOrder; // 1 if tri edge runs vMin -> vMax, 0 if vMax -> vMin
		};
	}

	void PxgFEMClothCore::releaseAvbdClothCache()
	{
		mAvbdGlobalDescBuf.deallocate();
		mAvbdClothMetasBuf.deallocate();
		mAvbdClothIdToSlotBuf.deallocate();
		mAvbdXStartBuf.deallocate();
		mAvbdXHatBuf.deallocate();
		mAvbdXDcdBuf.deallocate();
		mAvbdXColorSnapBuf.deallocate();
		mAvbdMinBoundBitsBuf.deallocate();
		mAvbdVertColorsBuf.deallocate();
		mAvbdColorVertOrderBuf.deallocate();
		mAvbdTriVertsBuf.deallocate();
		mAvbdTriDmInvBuf.deallocate();
		mAvbdTriMatBuf.deallocate();
		mAvbdVertTriOffsetsBuf.deallocate();
		mAvbdVertTriRefsBuf.deallocate();
		mAvbdHingeVertsBuf.deallocate();
		mAvbdHingeRestBuf.deallocate();
		mAvbdVertHingeOffsetsBuf.deallocate();
		mAvbdVertHingeRefsBuf.deallocate();
		mAvbdVertTetherOffsetsBuf.deallocate();
		mAvbdTetherDataBuf.deallocate();
		mAvbdBasisDataBuf.deallocate();
		mAvbdBasisScratchBuf.deallocate();
		mAvbdSweepBuf.deallocate();
		mAvbdLeaves = 0;
		PxMemZero(mAvbdBasisCount, sizeof(mAvbdBasisCount));
		mAvbdVertContactCountsBuf.deallocate();
		mAvbdVertContactRefsBuf.deallocate();
		mAvbdOgcCountsBuf.deallocate();
		mAvbdOgcVertsBuf.deallocate();
		mAvbdOgcWeightsBuf.deallocate();
		mAvbdOgcNormalC0Buf.deallocate();
		mAvbdOgcTan0MuBuf.deallocate();
		mAvbdOgcTan1RadiusBuf.deallocate();
		mAvbdOgcRigidSlipStiffBuf.deallocate();
		mAvbdOgcDualStateBuf.deallocate();
		mAvbdOgcRigidMetaBuf.deallocate();
		mAvbdObstaclesBuf.deallocate();
		mAvbdObstacleDualStateBuf.deallocate();
		mAvbdHandledObsNodesBuf.deallocate();
		mAvbdDynRigidRowsBuf.deallocate();
		mAvbdSoftRigidAccumBuf.deallocate();
		mAvbdBpContactDistBuf.deallocate();
		mAvbdNpContactDistBuf.deallocate();
		mAvbdClothsMetaHost.clear();
		mAvbdColorOffsets.clear();
		mAvbdHandledObsNodesHost.clear();
		mAvbdCacheValid = false;
		mAvbdHasPrevStep = false;
		mAvbdHasDynamicRigids = false;
		mOgcCacheValid = false;
		mAvbdTotalVerts = 0;
		mAvbdTotalTris = 0;
		mAvbdTotalHinges = 0;
		mAvbdMaxColors = 0;
		mAvbdOgcCapacity = 0;
		mAvbdMaxDynRigidRows = 0;
		mAvbdMaxContactsPerVert = 64;
		mAvbdMaxObsPerVert = 8;
		mAvbdObstacleCapacity = 0;
		mAvbdNbObstacles = 0;
	}

	bool PxgFEMClothCore::ensureAvbdClothCache(const PxVec3& gravity, PxReal dt, bool uploadStaticData)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgBodySimManager& bodySim = mSimController->getBodySimManager();
		const PxU32 nbActive = mSimController->getNbActiveFEMCloths();
		if (!nbActive)
			return false;

		const PxU32* activeCloths = mSimController->getActiveFEMCloths();
		PxgFEMCloth* femCloths = mSimController->getFEMCloths();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxsDeformableSurfaceMaterialData* materials = npCore->mGpuFEMClothMaterialManager.getCPUMaterialData();

		bool needsRebuild = !mAvbdCacheValid || (mAvbdClothsMetaHost.size() != nbActive);
		const PxsDeformableSurfaceMaterialData* sheetMaterial = NULL;
		SheetMaterialKey cookMaterial = {};
		if (nbActive == 1 && activeCloths[0] < bodySim.mDeformableSurfaces.size())
		{
			auto* surface = bodySim.mDeformableSurfaces[activeCloths[0]];
			if (surface && surface->getCore().materialHandles.size() == 1)
			{
				const auto& mat = materials[surface->getCore().materialHandles[0]];
				cookMaterial = SheetMaterialKey{mat.youngs, mat.poissons, mat.thickness, mat.bendingStiffness,
					mat.dynamicFriction, surface->getCore().surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING),
					mat.elasticityDamping == 0 && mat.bendingDamping == 0};
				if (cookMaterial.undamped)
					sheetMaterial = &mat;
			}
			needsRebuild |= !(mAvbdCookMaterial == cookMaterial);
		}
		if (!needsRebuild)
		{
			for (PxU32 c = 0; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh || mAvbdClothsMetaHost[c].gpuRemapIndex != remapId || mAvbdClothsMetaHost[c].surface != surf ||
					mAvbdClothsMetaHost[c].mesh != mesh || mAvbdClothsMetaHost[c].nbVerts != mesh->getNbVerticesFast() ||
					mAvbdClothsMetaHost[c].nbTris != mesh->getNbTrianglesFast())
				{
					needsRebuild = true;
					break;
				}
			}
		}

		CUstream stream = uploadStaticData ? mStream : mGpuContext->mGpuBp->getBpStream();
		const PxU32 targetMaxObsPerVert = PxClamp<PxU32>(PxMax<PxU32>(2u, mAvbdNbObstacles), 2u, 32u);

		if (needsRebuild)
		{
			mAvbdHasPrevStep = false;
			mAvbdClothsMetaHost.resize(nbActive);
			mAvbdTotalVerts = 0;
			mAvbdTotalTris = 0;
			mAvbdTotalHinges = 0;

			mAvbdCookMaterial = cookMaterial;
			PxMemZero(mAvbdBasisCount, sizeof(mAvbdBasisCount));
			PxArray<uint4> basisData;
			SurfaceCook sheet;
			PxArray<uint4> triVertsHost;
			PxArray<float4> triDmInvHost;
			PxArray<float4> triMatHost;
			PxArray<uint4> hingeVertsHost;
			PxArray<float4> hingeRestHost;

			for (PxU32 c = 0; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh)
					return false;

				// The donor chart is defined on one planar rest mesh. Other meshes
				// retain the existing Slang discretization and coloring.
				if (sheetMaterial && mesh->getNbVerticesFast() && sheet.build(*mesh, *sheetMaterial))
				{
					basisData.resize(3);
					for (PxU32 i = 0; i < 3; ++i)
					{
						SurfaceBasisCook level;
						if (!level.build(*mesh, sheet, 2u << i))
						{
							basisData.clear();
							PxMemZero(mAvbdBasisCount, sizeof(mAvbdBasisCount));
							break;
						}
						packAvbdLevel(basisData, level, i);
						mAvbdBasisCount[i] = level.stiffness.size();
					}
				}

				const PxgFEMCloth& fc = femCloths[remapId];
				const Dy::DeformableSurfaceCore& dyCore = surf->getCore();
				const PxU16* matHandles = dyCore.materialHandles.begin();
				const PxU32 nbMatHandles = dyCore.materialHandles.size();
				const bool flatten = dyCore.surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING);

				const PxU32 nbVerts = mesh->getNbVerticesFast();
				const PxU32 nbTris = mesh->getNbTrianglesFast();
				const PxVec3* restVerts = mesh->getVerticesFast();
				const bool has16Bit = mesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
				const PxU16* tris16 = has16Bit ? static_cast<const PxU16*>(mesh->getTrianglesFast()) : NULL;
				const PxU32* tris32 = !has16Bit ? static_cast<const PxU32*>(mesh->getTrianglesFast()) : NULL;
				const bool perTriMat = mesh->hasPerTriangleMaterials();

				AvbdClothHostMeta& hm = mAvbdClothsMetaHost[c];
				hm.surface = surf;
				hm.mesh = mesh;
				hm.nbVerts = nbVerts;
				hm.nbTris = nbTris;
				hm.elementIndex = fc.mElementIndex;
				hm.gpuRemapIndex = remapId;
				hm.vertBase = mAvbdTotalVerts;
				hm.triBase = mAvbdTotalTris;
				hm.hingeBase = mAvbdTotalHinges;
				hm.nbHinges = 0;
				hm.charEdgeLen = 0.05f;
				hm.arealStiff = 1.0e4f;

				if (mAvbdBasisCount[0])
				{
					// SurfaceCook emits triangles first, then four-corner hinges.
					// Convert the shared rest data to the existing Slang CSR layout.
					PxReal area = 0;
					for (const auto& e : sheet.elements)
					{
						if (e.rest.kind == Dy::AvbdNodalShellRest::Membrane)
						{
							triVertsHost.pushBack(uint4{e.node[0], e.node[1], e.node[2], c});
							triDmInvHost.pushBack(float4{e.rest.shape[1].x, e.rest.shape[1].y,
								e.rest.shape[2].x, e.rest.shape[2].y});
							triMatHost.pushBack(float4{e.rest.area, e.mu, e.lambda, sheetMaterial->dynamicFriction});
							area += e.rest.area;
						}
						else
						{
							hingeVertsHost.pushBack(uint4{e.node[0], e.node[1], e.node[2], e.node[3]});
							hingeRestHost.pushBack(float4{e.rest.length, flatten ? 1.f : e.rest.restCos,
								flatten ? 0.f : e.rest.restSin, e.bend*e.rest.length});
							++hm.nbHinges;
						}
					}
					hm.charEdgeLen = PxSqrt(2.f*area/PxReal(nbTris));
					hm.arealStiff = sheetMaterial->youngs*sheetMaterial->thickness;
					mAvbdTotalVerts += nbVerts;
					mAvbdTotalTris += nbTris;
					mAvbdTotalHinges += hm.nbHinges;
					continue;
				}

				PxArray<AvbdEdgeKey> edges;
				edges.reserve(nbTris * 3u);
				PxArray<PxReal> triAreas(nbTris, 0.0f);
				PxArray<PxsDeformableSurfaceMaterialData> triMatsCopy(nbTris);
				PxReal totalRestArea = 0.0f;
				PxReal areaWeightedEt = 0.0f;

				for (PxU32 t = 0; t < nbTris; ++t)
				{
					const PxU32 lv0 = has16Bit ? PxU32(tris16[3 * t + 0]) : tris32[3 * t + 0];
					const PxU32 lv1 = has16Bit ? PxU32(tris16[3 * t + 1]) : tris32[3 * t + 1];
					const PxU32 lv2 = has16Bit ? PxU32(tris16[3 * t + 2]) : tris32[3 * t + 2];

					const PxU32 gv0 = hm.vertBase + lv0;
					const PxU32 gv1 = hm.vertBase + lv1;
					const PxU32 gv2 = hm.vertBase + lv2;

					const PxU16 localMatIdx = perTriMat ? mesh->getTriangleMaterialIndex(t) : 0u;
					const PxU16 globalMatIdx = (nbMatHandles > 0)
						? matHandles[PxMin<PxU32>(localMatIdx, nbMatHandles - 1u)]
						: 0u;
					const PxsDeformableSurfaceMaterialData& mat = materials[globalMatIdx];
					triMatsCopy[t] = mat;

					const PxVec3& r0 = restVerts[lv0];
					const PxVec3& r1 = restVerts[lv1];
					const PxVec3& r2 = restVerts[lv2];
					const PxVec3 e = r1 - r0;
					const PxVec3 f = r2 - r0;
					const PxReal eLen = e.magnitude();
					const PxVec3 crossEF = e.cross(f);
					const PxReal det = crossEF.magnitude();
					const PxReal restArea = 0.5f * det;
					triAreas[t] = restArea;

					PxReal dmInv00 = 0.f, dmInv01 = 0.f, dmInv10 = 0.f, dmInv11 = 0.f;
					if (eLen > 1e-8f && det > 1e-12f)
					{
						const PxVec3 u0 = e / eLen;
						const PxVec3 n = crossEF / det;
						const PxVec3 u1 = n.cross(u0);
						const PxReal fx = f.dot(u0);
						const PxReal fy = f.dot(u1);
						const PxReal det2 = eLen * fy;
						if (PxAbs(det2) > 1e-12f)
						{
							dmInv00 = 1.0f / eLen;
							dmInv01 = -fx / det2;
							dmInv10 = 0.0f;
							dmInv11 = eLen / det2;
						}
					}

					const PxReal nu = PxClamp(mat.poissons, -0.95f, 0.495f);
					const PxReal Et = PxMax(mat.youngs, 0.0f) * PxMax(mat.thickness, 1e-5f);
					const PxReal mu = Et / (2.0f * (1.0f + nu));
					const PxReal lambda = Et * nu / (1.0f - nu * nu);
					totalRestArea += restArea;
					areaWeightedEt += restArea * Et;

					uint4 tv; tv.x = gv0; tv.y = gv1; tv.z = gv2; tv.w = c;
					triVertsHost.pushBack(tv);
					float4 dm; dm.x = dmInv00; dm.y = dmInv01; dm.z = dmInv10; dm.w = dmInv11;
					triDmInvHost.pushBack(dm);
					float4 tm; tm.x = restArea; tm.y = mu; tm.z = lambda; tm.w = mat.dynamicFriction;
					triMatHost.pushBack(tm);

					const PxU32 lverts[3] = { lv0, lv1, lv2 };
					for (PxU32 k = 0; k < 3; ++k)
					{
						const PxU32 a = lverts[k];
						const PxU32 b = lverts[(k + 1) % 3];
						const PxU32 opp = lverts[(k + 2) % 3];
						AvbdEdgeKey ek;
						ek.sameOrder = (a < b) ? 1u : 0u;
						ek.vMin = PxMin(a, b);
						ek.vMax = PxMax(a, b);
						ek.triIdx = t;
						ek.oppVert = opp;
						edges.pushBack(ek);
					}
				}

				std::sort(edges.begin(), edges.end(), [](const AvbdEdgeKey& a, const AvbdEdgeKey& b) {
					if (a.vMin != b.vMin) return a.vMin < b.vMin;
					if (a.vMax != b.vMax) return a.vMax < b.vMax;
					return a.triIdx < b.triIdx;
				});

				for (PxU32 idx = 0; idx + 1 < edges.size(); )
				{
					if (edges[idx].vMin == edges[idx + 1].vMin && edges[idx].vMax == edges[idx + 1].vMax)
					{
						const AvbdEdgeKey& k0 = edges[idx];
						const AvbdEdgeKey& k1 = edges[idx + 1];
						const PxU32 e0 = k0.sameOrder ? k0.vMin : k0.vMax;
						const PxU32 e1 = k0.sameOrder ? k0.vMax : k0.vMin;
						const PxU32 opp0 = k0.oppVert;
						const PxU32 opp1 = k1.oppVert;

						const PxVec3& rE0 = restVerts[e0];
						const PxVec3& rE1 = restVerts[e1];
						const PxVec3& rO0 = restVerts[opp0];
						const PxVec3& rO1 = restVerts[opp1];
						const PxVec3 h = rE1 - rE0;
						const PxReal hLen = h.magnitude();
						if (hLen > 1e-7f)
						{
							const PxVec3 axis = h / hLen;
							const PxVec3 n0 = h.cross(rO0 - rE0);
							const PxVec3 n1 = (rO1 - rE0).cross(h);
							const PxReal n0Len = n0.magnitude();
							const PxReal n1Len = n1.magnitude();
							if (n0Len > 1e-8f && n1Len > 1e-8f)
							{
								const PxVec3 un0 = n0 / n0Len;
								const PxVec3 un1 = n1 / n1Len;
								const PxReal restCos = flatten ? 1.0f : PxClamp(un0.dot(un1), -1.0f, 1.0f);
								const PxReal restSin = flatten ? 0.0f : axis.dot(un0.cross(un1));

								const PxsDeformableSurfaceMaterialData& m0 = triMatsCopy[k0.triIdx];
								const PxsDeformableSurfaceMaterialData& m1 = triMatsCopy[k1.triIdx];
								const PxReal inBend = 0.5f * (m0.bendingStiffness + m1.bendingStiffness);
								const PxReal thick = 0.5f * (m0.thickness + m1.thickness);
								const PxReal dualLen = 2.0f * (triAreas[k0.triIdx] + triAreas[k1.triIdx]) / (3.0f * hLen);
								const PxReal kFlex = (inBend > 0.0f && dualLen > 1e-8f)
									? (inBend * thick * thick * thick) * (hLen / dualLen)
									: 0.0f;

								uint4 hv;
								hv.x = hm.vertBase + opp0;
								hv.y = hm.vertBase + opp1;
								hv.z = hm.vertBase + e0;
								hv.w = hm.vertBase + e1;
								hingeVertsHost.pushBack(hv);

								float4 hr;
								hr.x = hLen;
								hr.y = restCos;
								hr.z = restSin;
								hr.w = kFlex;
								hingeRestHost.pushBack(hr);
								++hm.nbHinges;
							}
						}
						idx += 2;
					}
					else
					{
						++idx;
					}
				}

				hm.charEdgeLen = (nbTris > 0u && totalRestArea > 1.0e-12f) ? PxSqrt(2.0f * totalRestArea / PxReal(nbTris)) : 0.05f;
				hm.arealStiff = (totalRestArea > 1.0e-12f) ? (areaWeightedEt / totalRestArea) : 1.0e4f;
				mAvbdTotalVerts += nbVerts;
				mAvbdTotalTris += nbTris;
				mAvbdTotalHinges += hm.nbHinges;
			}

			// Build vertex-to-tri and vertex-to-hinge CSR + vertex graph coloring
			PxArray<PxU32> triCounts(mAvbdTotalVerts, 0u);
			for (PxU32 t = 0; t < mAvbdTotalTris; ++t)
			{
				const uint4& tv = triVertsHost[t];
				++triCounts[tv.x];
				++triCounts[tv.y];
				++triCounts[tv.z];
			}
			PxArray<PxU32> vertTriOffsets(mAvbdTotalVerts + 1u, 0u);
			for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				vertTriOffsets[v + 1u] = vertTriOffsets[v] + triCounts[v];

			PxArray<PxU32> triWriteCursor = vertTriOffsets;
			PxArray<PxU32> vertTriRefs(vertTriOffsets[mAvbdTotalVerts]);
			for (PxU32 t = 0; t < mAvbdTotalTris; ++t)
			{
				const uint4& tv = triVertsHost[t];
				vertTriRefs[triWriteCursor[tv.x]++] = (t << 2u) | 0u;
				vertTriRefs[triWriteCursor[tv.y]++] = (t << 2u) | 1u;
				vertTriRefs[triWriteCursor[tv.z]++] = (t << 2u) | 2u;
			}

			PxArray<PxU32> hingeCounts(mAvbdTotalVerts, 0u);
			for (PxU32 h = 0; h < mAvbdTotalHinges; ++h)
			{
				const uint4& hv = hingeVertsHost[h];
				++hingeCounts[hv.x];
				++hingeCounts[hv.y];
				++hingeCounts[hv.z];
				++hingeCounts[hv.w];
			}
			PxArray<PxU32> vertHingeOffsets(mAvbdTotalVerts + 1u, 0u);
			for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				vertHingeOffsets[v + 1u] = vertHingeOffsets[v] + hingeCounts[v];

			PxArray<PxU32> hingeWriteCursor = vertHingeOffsets;
			PxArray<PxU32> vertHingeRefs(PxMax<PxU32>(1u, vertHingeOffsets[mAvbdTotalVerts]), 0u);
			for (PxU32 h = 0; h < mAvbdTotalHinges; ++h)
			{
				const uint4& hv = hingeVertsHost[h];
				vertHingeRefs[hingeWriteCursor[hv.x]++] = (h << 2u) | 0u;
				vertHingeRefs[hingeWriteCursor[hv.y]++] = (h << 2u) | 1u;
				vertHingeRefs[hingeWriteCursor[hv.z]++] = (h << 2u) | 2u;
				vertHingeRefs[hingeWriteCursor[hv.w]++] = (h << 2u) | 3u;
			}

			// Cooked multi-hop unilateral tension tethers (4-hop & 12-hop along rest-space rays)
			// evaluated against color-synchronized xColorSnap so 4 outer iterations cover the drape radius.
			PxArray<PxU32> vertTetherOffsets(mAvbdTotalVerts + 1u, 0u);
			PxArray<float4> tetherDataHost;
			if (!mAvbdBasisCount[0])
			{
				PxArray<PxU32> adjOffsets(mAvbdTotalVerts + 1u, 0u);
				PxArray<PxU32> adjNeighbors;
				adjNeighbors.reserve(mAvbdTotalVerts * 6u);
				PxArray<PxVec3> allRestVerts(mAvbdTotalVerts, PxVec3(0.0f));
				PxArray<PxReal> vertArealStiff(mAvbdTotalVerts, 0.0f);
				PxArray<PxU32> vertClothNb(mAvbdTotalVerts, 0u);

				for (PxU32 c = 0; c < nbActive; ++c)
				{
					const PxU32 vBeg = mAvbdClothsMetaHost[c].vertBase;
					const PxU32 nbV = mAvbdClothsMetaHost[c].nbVerts;
					const PxReal aStiff = mAvbdClothsMetaHost[c].arealStiff;
					const PxVec3* meshVerts = mAvbdClothsMetaHost[c].mesh ? mAvbdClothsMetaHost[c].mesh->getVerticesFast() : NULL;
					for (PxU32 lv = 0; lv < nbV; ++lv)
					{
						allRestVerts[vBeg + lv] = meshVerts ? meshVerts[lv] : PxVec3(0.0f);
						vertArealStiff[vBeg + lv] = aStiff;
						vertClothNb[vBeg + lv] = nbV;
					}
				}

				PxArray<PxU32> localNbs;
				localNbs.reserve(16u);
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				{
					adjOffsets[v] = adjNeighbors.size();
					localNbs.forceSize_Unsafe(0);
					for (PxU32 it = vertTriOffsets[v]; it < vertTriOffsets[v + 1u]; ++it)
					{
						const uint4& tv = triVertsHost[vertTriRefs[it] >> 2u];
						const PxU32 vs[3] = { tv.x, tv.y, tv.z };
						for (PxU32 k = 0; k < 3u; ++k)
						{
							const PxU32 nb = vs[k];
							if (nb == v) continue;
							bool seen = false;
							for (PxU32 j = 0; j < localNbs.size(); ++j)
							{
								if (localNbs[j] == nb) { seen = true; break; }
							}
							if (!seen) localNbs.pushBack(nb);
						}
					}
					for (PxU32 j = 0; j < localNbs.size(); ++j)
						adjNeighbors.pushBack(localNbs[j]);
				}
				adjOffsets[mAvbdTotalVerts] = adjNeighbors.size();

				tetherDataHost.reserve(mAvbdTotalVerts * 12u);
				PxU32 addedTargets[12];
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				{
					vertTetherOffsets[v] = tetherDataHost.size();
					const PxReal aStiff = vertArealStiff[v];
					if (vertClothNb[v] < 256u || aStiff <= 0.0f)
						continue;

					const PxU32 nBeg = adjOffsets[v];
					const PxU32 nEnd = adjOffsets[v + 1u];
					const PxU32 rayLim = PxMin<PxU32>(6u, nEnd - nBeg);
					PxU32 nbAdded = 0u;
					const PxVec3 pStart = allRestVerts[v];

					for (PxU32 r = 0; r < rayLim; ++r)
					{
						const PxU32 firstNb = adjNeighbors[nBeg + r];
						const PxVec3 d0 = allRestVerts[firstNb] - pStart;
						const PxReal len0 = d0.magnitude();
						if (len0 <= 1.0e-6f) continue;

						PxU32 prev = v;
						PxU32 cur = firstNb;
						PxVec3 dir = d0 / len0;
						PxReal arcLen = len0;

						for (PxU32 hop = 2u; hop <= 12u; ++hop)
						{
							const PxU32 cBeg = adjOffsets[cur];
							const PxU32 cEnd = adjOffsets[cur + 1u];
							PxU32 bestNb = 0xffffffffu;
							PxReal bestDot = 0.25f;
							PxReal bestLen = 0.0f;
							PxVec3 bestDir(0.0f);
							const PxVec3 pCur = allRestVerts[cur];
							for (PxU32 j = cBeg; j < cEnd; ++j)
							{
								const PxU32 candNb = adjNeighbors[j];
								if (candNb == prev || candNb == v) continue;
								const PxVec3 seg = allRestVerts[candNb] - pCur;
								const PxReal segL = seg.magnitude();
								if (segL <= 1.0e-6f) continue;
								const PxVec3 segDir = seg / segL;
								const PxReal align = segDir.dot(dir);
								if (align > bestDot)
								{
									bestDot = align;
									bestNb = candNb;
									bestLen = segL;
									bestDir = segDir;
								}
							}
							if (bestNb == 0xffffffffu) break;
							arcLen += bestLen;
							dir = bestDir;
							prev = cur;
							cur = bestNb;

							if (hop == 4u || hop == 12u)
							{
								bool dup = false;
								for (PxU32 a = 0; a < nbAdded; ++a)
								{
									if (addedTargets[a] == cur) { dup = true; break; }
								}
								if (!dup && nbAdded < 12u)
								{
									addedTargets[nbAdded++] = cur;
									const PxReal maxLen = 1.004f * arcLen;
									const PxReal kStiff = (hop == 4u) ? (0.28f * aStiff / 4.0f) : (0.22f * aStiff / 12.0f);
									const PxU32 packedTarget = cur;
									float targetBits = 0.0f;
									PxMemCopy(&targetBits, &packedTarget, sizeof(targetBits));
									tetherDataHost.pushBack(make_float4(targetBits, maxLen, kStiff, 0.0f));
								}
							}
						}
					}
				}
				vertTetherOffsets[mAvbdTotalVerts] = tetherDataHost.size();
			}

			PxArray<PxU32> colorVertOrder, vertColors;
			if (mAvbdBasisCount[0])
			{
				mAvbdColorOffsets = sheet.colorEnds;
				mAvbdMaxColors = sheet.colorEnds.size() - 1;
				colorVertOrder = sheet.order;
				vertColors = sheet.colors;
			}
			else
			{
				// Greedy vertex coloring across 1-ring (triangles) so every color is 1-ring GS-independent;
				// 2-ring opposite hinge wings and OGC contacts read mAvbdXColorSnapBuf.
				vertColors.resize(mAvbdTotalVerts, 0xffffffffu);
				PxArray<PxU32> usedMark(64u, 0xffffffffu);
				mAvbdMaxColors = 0u;

				for (PxU32 c = 0; c < nbActive; ++c)
				{
					const PxU32 vBeg = mAvbdClothsMetaHost[c].vertBase;
					const PxU32 vEnd = vBeg + mAvbdClothsMetaHost[c].nbVerts;
					for (PxU32 v = vBeg; v < vEnd; ++v)
					{
						for (PxU32 it = vertTriOffsets[v]; it < vertTriOffsets[v + 1u]; ++it)
						{
							const uint4& tv = triVertsHost[vertTriRefs[it] >> 2u];
							const PxU32 vs[3] = { tv.x, tv.y, tv.z };
							for (PxU32 k = 0; k < 3; ++k)
							{
								if (vs[k] != v && vertColors[vs[k]] != 0xffffffffu)
								{
									const PxU32 cIdx = vertColors[vs[k]];
									if (cIdx >= usedMark.size())
										usedMark.resize(cIdx + 16u, 0xffffffffu);
									usedMark[cIdx] = v;
								}
							}
						}
						PxU32 chosen = 0u;
						while (chosen < usedMark.size() && usedMark[chosen] == v)
							++chosen;
						vertColors[v] = chosen;
						if (chosen + 1u > mAvbdMaxColors)
							mAvbdMaxColors = chosen + 1u;
					}
				}
				mAvbdMaxColors = PxMax<PxU32>(1u, mAvbdMaxColors);

				PxArray<PxU32> colorCounts(mAvbdMaxColors, 0u);
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
					++colorCounts[vertColors[v]];

				mAvbdColorOffsets.resize(mAvbdMaxColors + 1u);
				mAvbdColorOffsets[0] = 0u;
				for (PxU32 c = 0; c < mAvbdMaxColors; ++c)
					mAvbdColorOffsets[c + 1u] = mAvbdColorOffsets[c] + colorCounts[c];

				PxArray<PxU32> colorCursor = mAvbdColorOffsets;
				colorVertOrder.resize(mAvbdTotalVerts);
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
					colorVertOrder[colorCursor[vertColors[v]]++] = v;
			}

			// Allocate and upload GPU static & dynamic buffers
			const PxU32 nbTotalCloths = PxMax<PxU32>(1u, core->getNumTotalFEMCloths());
			PxArray<PxU32> clothIdToSlot(nbTotalCloths, 0xffffffffu);
			for (PxU32 c = 0; c < nbActive; ++c)
			{
				const PxU32 rid = mAvbdClothsMetaHost[c].gpuRemapIndex;
				if (rid < nbTotalCloths)
					clothIdToSlot[rid] = c;
			}

			if (mAvbdBasisCount[0])
			{
				mAvbdBasisDataBuf.allocate(basisData.size() * sizeof(uint4), PX_FL);
				mAvbdBasisScratchBuf.allocate((2u * mAvbdTotalVerts + 3u * mAvbdBasisCount[0]) * sizeof(float4), PX_FL);
				mCudaContext->memcpyHtoDAsync(mAvbdBasisDataBuf.getDevicePtr(), basisData.begin(), basisData.size() * sizeof(uint4), stream);
			}
			mAvbdGlobalDescBuf.allocate(sizeof(PxgAvbdGlobalDesc), PX_FL);
			mAvbdClothMetasBuf.allocate(PxMax<PxU32>(1u, nbActive) * sizeof(PxgAvbdClothMeta), PX_FL);
			mAvbdClothIdToSlotBuf.allocate(nbTotalCloths * sizeof(PxU32), PX_FL);

			const PxU32 vCap = PxMax<PxU32>(1u, mAvbdTotalVerts);
			const PxU32 tCap = PxMax<PxU32>(1u, mAvbdTotalTris);
			const PxU32 hCap = PxMax<PxU32>(1u, mAvbdTotalHinges);

			mAvbdXStartBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdXHatBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdXDcdBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdXColorSnapBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdVertColorsBuf.allocate(vCap * sizeof(PxU32), PX_FL);
			mAvbdColorVertOrderBuf.allocate(vCap * sizeof(PxU32), PX_FL);
			mAvbdTriVertsBuf.allocate(tCap * sizeof(uint4), PX_FL);
			mAvbdTriDmInvBuf.allocate(tCap * sizeof(float4), PX_FL);
			mAvbdTriMatBuf.allocate(tCap * sizeof(float4), PX_FL);
			mAvbdVertTriOffsetsBuf.allocate((mAvbdTotalVerts + 1u) * sizeof(PxU32), PX_FL);
			mAvbdVertTriRefsBuf.allocate(PxMax<PxU32>(1u, vertTriRefs.size()) * sizeof(PxU32), PX_FL);
			mAvbdHingeVertsBuf.allocate(hCap * sizeof(uint4), PX_FL);
			mAvbdHingeRestBuf.allocate(hCap * sizeof(float4), PX_FL);
			mAvbdVertHingeOffsetsBuf.allocate((mAvbdTotalVerts + 1u) * sizeof(PxU32), PX_FL);
			mAvbdVertHingeRefsBuf.allocate(PxMax<PxU32>(1u, vertHingeRefs.size()) * sizeof(PxU32), PX_FL);
			mAvbdVertTetherOffsetsBuf.allocate((mAvbdTotalVerts + 1u) * sizeof(PxU32), PX_FL);
			mAvbdTetherDataBuf.allocate(PxMax<PxU32>(1u, tetherDataHost.size()) * sizeof(float4), PX_FL);
			mAvbdVertContactCountsBuf.allocate(vCap * sizeof(PxU32), PX_FL);
			mAvbdMaxObsPerVert = targetMaxObsPerVert;
			mAvbdMaxContactsPerVert = mAvbdBasisCount[0] ? 32u : ((vCap <= 65536u) ? 128u : 64u);
			mAvbdObstacleDualStateBuf.allocate(vCap * mAvbdMaxObsPerVert * sizeof(float4), PX_FL);

			// The sheet compiler also emits three vertex/opposite-edge tests
			// per face, independently of the NP and swept-pair contact pool.
			// Budget their rows before applying the chart's per-vertex limit.
			const PxU64 sheetRows = PxU64(mMaxContacts) + 3ull*tCap;
			mAvbdOgcCapacity = mAvbdBasisCount[0] ? PxU32(PxMin<PxU64>(sheetRows, 32ull*vCap)) :
				PxMin<PxU32>(PxMax<PxU32>(65536u, mMaxContacts), PxClamp<PxU32>(vCap * 32u, 131072u, 262144u));
			const PxU64 rigidBytes = PxU64(vCap)*mAvbdMaxContactsPerVert*sizeof(PxU32);
			bool sharedRefs = false;
			if (mAvbdBasisCount[0])
			{
				mAvbdLeaves = 1;
				while (8u*mAvbdLeaves < tCap) mAvbdLeaves *= 2;
				// One swept box per face and heap node, six compact pairs per row.
				const PxU64 boxes = tCap + 2u*mAvbdLeaves;
				// Particle sorting has finished on mStream. Keep the rigid
				// references in the prefix. The tail holds boxes and pairs
				// until SheetCompile returns, then SheetPack overwrites it
				// with at most six uint references per row. The live link
				// lists stay in mAvbdMinBoundBitsBuf throughout the pack.
				const PxU64 bytes = 32u*boxes + 8ull*6u*mAvbdOgcCapacity;
				sharedRefs = rigidBytes + bytes <= mTempCellsHistogramBuf.getSize();
				if (bytes > mTempCellsHistogramBuf.getSize() && bytes > mAvbdSweepBuf.getSize())
					mAvbdSweepBuf.allocate(bytes, PX_FL);
			}
			const PxU32 corners = mAvbdBasisCount[0] ? 6u*mAvbdOgcCapacity : 0u;
			mAvbdMinBoundBitsBuf.allocate(((mAvbdBasisCount[0] ? 3u : 1u)*vCap + corners)*sizeof(PxU32), PX_FL);
			if (sharedRefs)
				mAvbdVertContactRefsBuf.deallocate();
			else
				mAvbdVertContactRefsBuf.allocate(rigidBytes + PxU64(corners)*sizeof(PxU32), PX_FL);
			mAvbdOgcCountsBuf.allocate(8u * sizeof(PxU32), PX_FL);
			mAvbdOgcVertsBuf.allocate(mAvbdOgcCapacity * sizeof(uint4), PX_FL);
			mAvbdOgcWeightsBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcNormalC0Buf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcTan0MuBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcTan1RadiusBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcRigidSlipStiffBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcDualStateBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcRigidMetaBuf.allocate(mAvbdOgcCapacity * sizeof(uint4), PX_FL);
			mAvbdMaxDynRigidRows = 0u;

			mCudaContext->memcpyHtoDAsync(mAvbdClothIdToSlotBuf.getDevicePtr(), clothIdToSlot.begin(), clothIdToSlot.size() * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mAvbdVertColorsBuf.getDevicePtr(), vertColors.begin(), vertColors.size() * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mAvbdColorVertOrderBuf.getDevicePtr(), colorVertOrder.begin(), colorVertOrder.size() * sizeof(PxU32), stream);
			if (mAvbdTotalTris > 0)
			{
				mCudaContext->memcpyHtoDAsync(mAvbdTriVertsBuf.getDevicePtr(), triVertsHost.begin(), mAvbdTotalTris * sizeof(uint4), stream);
				mCudaContext->memcpyHtoDAsync(mAvbdTriDmInvBuf.getDevicePtr(), triDmInvHost.begin(), mAvbdTotalTris * sizeof(float4), stream);
				mCudaContext->memcpyHtoDAsync(mAvbdTriMatBuf.getDevicePtr(), triMatHost.begin(), mAvbdTotalTris * sizeof(float4), stream);
			}
			mCudaContext->memcpyHtoDAsync(mAvbdVertTriOffsetsBuf.getDevicePtr(), vertTriOffsets.begin(), vertTriOffsets.size() * sizeof(PxU32), stream);
			if (!vertTriRefs.empty())
				mCudaContext->memcpyHtoDAsync(mAvbdVertTriRefsBuf.getDevicePtr(), vertTriRefs.begin(), vertTriRefs.size() * sizeof(PxU32), stream);
			if (mAvbdTotalHinges > 0)
			{
				mCudaContext->memcpyHtoDAsync(mAvbdHingeVertsBuf.getDevicePtr(), hingeVertsHost.begin(), mAvbdTotalHinges * sizeof(uint4), stream);
				mCudaContext->memcpyHtoDAsync(mAvbdHingeRestBuf.getDevicePtr(), hingeRestHost.begin(), mAvbdTotalHinges * sizeof(float4), stream);
			}
			mCudaContext->memcpyHtoDAsync(mAvbdVertHingeOffsetsBuf.getDevicePtr(), vertHingeOffsets.begin(), vertHingeOffsets.size() * sizeof(PxU32), stream);
			if (!vertHingeRefs.empty())
				mCudaContext->memcpyHtoDAsync(mAvbdVertHingeRefsBuf.getDevicePtr(), vertHingeRefs.begin(), vertHingeRefs.size() * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mAvbdVertTetherOffsetsBuf.getDevicePtr(), vertTetherOffsets.begin(), vertTetherOffsets.size() * sizeof(PxU32), stream);
			if (!tetherDataHost.empty())
				mCudaContext->memcpyHtoDAsync(mAvbdTetherDataBuf.getDevicePtr(), tetherDataHost.begin(), tetherDataHost.size() * sizeof(float4), stream);

			mCudaContext->memsetD32Async(mAvbdOgcCountsBuf.getDevicePtr(), 0, 8u, stream);
			mCudaContext->memsetD32Async(mAvbdObstacleDualStateBuf.getDevicePtr(), 0, (vCap * mAvbdMaxObsPerVert * sizeof(float4)) / sizeof(PxU32), stream);
			mAvbdCacheValid = true;
		}

		// Upload analytic/prescribed obstacle descriptors after mAvbdBasisCount is finalized so
		// frame 0 uses the exact sheet-mode obstacle policy before writing gdesc.
		const PxReal dtSafe = (dt > 0.0f) ? dt : (1.0f / 60.0f);
		if (uploadStaticData)
		{
			const PxU32 prevNbObs = mAvbdNbObstacles;
			uploadAvbdAnalyticObstacles(stream, dtSafe);
			const PxU32 curMaxObsPerVert = PxClamp<PxU32>(PxMax<PxU32>(2u, mAvbdNbObstacles), 2u, 32u);
			const PxU32 vCap = PxMax<PxU32>(1u, mAvbdTotalVerts);
			const PxU64 reqObsBytes = PxU64(vCap) * curMaxObsPerVert * sizeof(float4);
			if (curMaxObsPerVert > mAvbdMaxObsPerVert || mAvbdObstacleDualStateBuf.getSize() < reqObsBytes)
			{
				mAvbdMaxObsPerVert = curMaxObsPerVert;
				mAvbdObstacleDualStateBuf.allocate(reqObsBytes, PX_FL);
				mCudaContext->memsetD32Async(mAvbdObstacleDualStateBuf.getDevicePtr(), 0, PxU32(reqObsBytes / sizeof(PxU32)), stream);
			}
			else if (!mAvbdHasPrevStep || mAvbdNbObstacles != prevNbObs)
			{
				mCudaContext->memsetD32Async(mAvbdObstacleDualStateBuf.getDevicePtr(), 0,
					PxU32((PxU64(vCap) * mAvbdMaxObsPerVert * sizeof(float4)) / sizeof(PxU32)), stream);
			}
		}
		else if (!needsRebuild)
		{
			const PxU32 vCap = PxMax<PxU32>(1u, mAvbdTotalVerts);
			const PxU64 reqObsBytes = PxU64(vCap) * targetMaxObsPerVert * sizeof(float4);
			if (targetMaxObsPerVert > mAvbdMaxObsPerVert || mAvbdObstacleDualStateBuf.getSize() < reqObsBytes)
			{
				mAvbdMaxObsPerVert = targetMaxObsPerVert;
				mAvbdObstacleDualStateBuf.allocate(reqObsBytes, PX_FL);
				mCudaContext->memsetD32Async(mAvbdObstacleDualStateBuf.getDevicePtr(), 0, PxU32(reqObsBytes / sizeof(PxU32)), stream);
			}
		}

		// Refresh per-cloth metadata every call so runtime material/damping/buffer updates take effect
		const PxReal gravMag = gravity.magnitude();
		const PxReal maxSubEpochDisp = PxMax(0.02f, 30.0f * dtSafe + 0.5f * gravMag * dtSafe * dtSafe);
		PxArray<PxgAvbdClothMeta> metasGpu(nbActive);
		for (PxU32 c = 0; c < nbActive; ++c)
		{
			const AvbdClothHostMeta& hm = mAvbdClothsMetaHost[c];
			const PxgFEMCloth& fc = femCloths[hm.gpuRemapIndex];
			const Dy::DeformableSurfaceCore& dyCore = hm.surface->getCore();
			const PxU16* matHandles = dyCore.materialHandles.begin();
			const PxU32 nbMatHandles = dyCore.materialHandles.size();
			const PxReal matFric = (nbMatHandles > 0) ? materials[matHandles[0]].dynamicFriction : 0.25f;
			const PxReal hChar = PxMax(hm.charEdgeLen, 1.0e-4f);

			PxgAvbdClothMeta& gm = metasGpu[c];
			gm.mPositionInvMassPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mPosition_InvMass));
			gm.mVelocityInvMassPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mVelocity_InvMass));
			gm.mAccumulatedDeltaPosPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mAccumulatedDeltaPos));
			gm.mDeltaPosPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mDeltaPos));
			gm.mRestPositionPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mRestPosition));
			gm.mTriangleVertexIndicesPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mTriangleVertexIndices));
			gm.mVertBase = hm.vertBase;
			gm.mNbVerts = hm.nbVerts;
			gm.mTriBase = hm.triBase;
			gm.mNbTris = hm.nbTris;
			gm.mHingeBase = hm.hingeBase;
			gm.mNbHinges = hm.nbHinges;
			gm.mElementIndex = fc.mElementIndex;
			gm.mGpuRemapIndex = hm.gpuRemapIndex;
			gm.mRestOffset = PxMax(fc.mRestDistance, 1.0e-4f);
			gm.mContactOffset = PxMax(fc.mOriginalContactOffset, gm.mRestOffset * 1.5f);
			gm.mSelfFilterDist = fc.mSelfCollisionFilterDistance;
			gm.mLinearDamping = dyCore.linearDamping;
			gm.mMaxLinearVelocity = dyCore.maxLinearVelocity;
			gm.mDynamicFriction = matFric;
			gm.mOgcRadius = PxMax(gm.mRestOffset, PxMin(0.12f * hChar, 3.0f * gm.mRestOffset));
			gm.mCharEdgeLen = hChar;
			const PxReal relCap = PxClamp(PxMax(1.60f * gm.mOgcRadius, 0.72f * hChar), 1.0e-3f, maxSubEpochDisp);
			gm.mSelfQueryDist = PxMax(2.4f * gm.mOgcRadius, PxMax(gm.mContactOffset * 2.0f, 2.85f * relCap));
			gm.mInterHalfRadius = PxMax(gm.mContactOffset, 1.35f * gm.mOgcRadius + 1.15f * relCap);
			gm.mArealStiff = hm.arealStiff;
			gm.mMaxSubDisp = relCap;
		}
		mCudaContext->memcpyHtoDAsync(mAvbdClothMetasBuf.getDevicePtr(), metasGpu.begin(), nbActive * sizeof(PxgAvbdClothMeta), stream);

		PxgAvbdGlobalDesc gdesc;
		PxMemZero(&gdesc, sizeof(gdesc));
		gdesc.mClothMetas = static_cast<PxU64>(mAvbdClothMetasBuf.getDevicePtr());
		gdesc.mClothIdToSlot = static_cast<PxU64>(mAvbdClothIdToSlotBuf.getDevicePtr());
		gdesc.mXStart = static_cast<PxU64>(mAvbdXStartBuf.getDevicePtr());
		gdesc.mXHat = static_cast<PxU64>(mAvbdXHatBuf.getDevicePtr());
		gdesc.mXDcd = static_cast<PxU64>(mAvbdXDcdBuf.getDevicePtr());
		gdesc.mXColorSnap = static_cast<PxU64>(mAvbdXColorSnapBuf.getDevicePtr());
		gdesc.mMinBoundBits = static_cast<PxU64>(mAvbdMinBoundBitsBuf.getDevicePtr());
		gdesc.mVertColors = static_cast<PxU64>(mAvbdVertColorsBuf.getDevicePtr());
		gdesc.mColorVertOrder = static_cast<PxU64>(mAvbdColorVertOrderBuf.getDevicePtr());
		gdesc.mTriVerts = static_cast<PxU64>(mAvbdTriVertsBuf.getDevicePtr());
		gdesc.mTriDmInv = static_cast<PxU64>(mAvbdTriDmInvBuf.getDevicePtr());
		gdesc.mTriMat = static_cast<PxU64>(mAvbdTriMatBuf.getDevicePtr());
		gdesc.mVertTriOffsets = static_cast<PxU64>(mAvbdVertTriOffsetsBuf.getDevicePtr());
		gdesc.mVertTriRefs = static_cast<PxU64>(mAvbdVertTriRefsBuf.getDevicePtr());
		gdesc.mHingeVerts = static_cast<PxU64>(mAvbdHingeVertsBuf.getDevicePtr());
		gdesc.mHingeRest = static_cast<PxU64>(mAvbdHingeRestBuf.getDevicePtr());
		gdesc.mVertHingeOffsets = static_cast<PxU64>(mAvbdVertHingeOffsetsBuf.getDevicePtr());
		gdesc.mVertHingeRefs = static_cast<PxU64>(mAvbdVertHingeRefsBuf.getDevicePtr());
		gdesc.mVertContactCounts = static_cast<PxU64>(mAvbdVertContactCountsBuf.getDevicePtr());
		gdesc.mVertContactRefs = static_cast<PxU64>(mAvbdVertContactRefsBuf.getSize() ?
			mAvbdVertContactRefsBuf.getDevicePtr() : mTempCellsHistogramBuf.getDevicePtr());
		gdesc.mOgcCounts = static_cast<PxU64>(mAvbdOgcCountsBuf.getDevicePtr());
		gdesc.mOgcVerts = static_cast<PxU64>(mAvbdOgcVertsBuf.getDevicePtr());
		gdesc.mOgcWeights = static_cast<PxU64>(mAvbdOgcWeightsBuf.getDevicePtr());
		gdesc.mOgcNormalC0 = static_cast<PxU64>(mAvbdOgcNormalC0Buf.getDevicePtr());
		gdesc.mOgcTan0Mu = static_cast<PxU64>(mAvbdOgcTan0MuBuf.getDevicePtr());
		gdesc.mOgcTan1Radius = static_cast<PxU64>(mAvbdOgcTan1RadiusBuf.getDevicePtr());
		gdesc.mOgcRigidSlipStiff = static_cast<PxU64>(mAvbdOgcRigidSlipStiffBuf.getDevicePtr());
		gdesc.mOgcDualState = static_cast<PxU64>(mAvbdOgcDualStateBuf.getDevicePtr());
		gdesc.mOgcRigidMeta = static_cast<PxU64>(mAvbdOgcRigidMetaBuf.getDevicePtr());
		gdesc.mObstacles = static_cast<PxU64>(mAvbdObstaclesBuf.getDevicePtr());
		gdesc.mObstacleDualState = static_cast<PxU64>(mAvbdObstacleDualStateBuf.getDevicePtr());
		gdesc.mNbActiveCloths = nbActive;
		gdesc.mTotalVerts = mAvbdTotalVerts;
		gdesc.mTotalTris = mAvbdTotalTris;
		gdesc.mTotalHinges = mAvbdTotalHinges;
		gdesc.mMaxOgcContacts = mAvbdOgcCapacity;
		gdesc.mNbObstacles = mAvbdNbObstacles;
		gdesc.mMaxContactsPerVert = mAvbdMaxContactsPerVert;
		gdesc.mMaxObsPerVert = mAvbdMaxObsPerVert;
		gdesc.mGravityX = gravity.x;
		gdesc.mGravityY = gravity.y;
		gdesc.mGravityZ = gravity.z;
		gdesc.mDt = dtSafe;
		gdesc.mGamma = 0.42f;
		gdesc.mSheetRadius = mAvbdBasisCount[0] ? mAvbdCookMaterial.thickness : 0.f;
		gdesc.mPenBeta = 4.0f;
		gdesc.mPenMax = 1.5e8f;
		gdesc.mHandledObsNodes = static_cast<PxU64>(mAvbdHandledObsNodesBuf.getDevicePtr());
		gdesc.mNbHandledObsNodes = mAvbdHandledObsNodesHost.size();
		gdesc.mRigidMaterialCount = PxU32(npCore->mGpuMaterialManager.mGpuMaterialBuffer.getSize() / sizeof(PxsMaterialData));
		gdesc.mAvbdFlags = mAvbdHasPrevStep ? 1u : 0u;
		gdesc.mMaxSubEpochDisp = maxSubEpochDisp;
		gdesc.mVertTetherOffsets = static_cast<PxU64>(mAvbdVertTetherOffsetsBuf.getDevicePtr());
		gdesc.mTetherData = static_cast<PxU64>(mAvbdTetherDataBuf.getDevicePtr());
		gdesc.mBasisData = mAvbdBasisCount[0] ? static_cast<PxU64>(mAvbdBasisDataBuf.getDevicePtr()) : 0;
		gdesc.mBasisScratch = mAvbdBasisCount[0] ? static_cast<PxU64>(mAvbdBasisScratchBuf.getDevicePtr()) : 0;
		// Allocate dynamic rigid-cloth coupling rows lazily only when dynamic bodies/articulations exist.
		if (mAvbdHasDynamicRigids && mAvbdMaxDynRigidRows == 0u)
		{
			mAvbdMaxDynRigidRows = PxMin<PxU32>(mAvbdOgcCapacity, 65536u);
			mAvbdDynRigidRowsBuf.allocate(PxU64(PxMax<PxU32>(1u, mAvbdMaxDynRigidRows)) * 80ull, PX_FL);
		}
		gdesc.mDynRigidRows = (mAvbdMaxDynRigidRows > 0u) ? static_cast<PxU64>(mAvbdDynRigidRowsBuf.getDevicePtr()) : 0ull;
		gdesc.mMaxDynRigidRows = mAvbdMaxDynRigidRows;
		gdesc.mPadDyn = 0u;


		mCudaContext->memcpyHtoDAsync(mAvbdGlobalDescBuf.getDevicePtr(), &gdesc, sizeof(gdesc), stream);
		return true;
	}

	void PxgFEMClothCore::uploadAvbdAnalyticObstacles(CUstream stream, PxReal dt)
	{
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxgShapeManager& sm = npCore->mGpuShapesManager;
		PxsTransformCache& tcCache = npCore->mNphaseImplContext->getContext().getTransformCache();
		PxgSimulationCore* simCore = mSimController->getSimulationCore();
		PxgShapeSimManager& shapeSimMgr = simCore->mPxgShapeSimManager;
		PxgBodySimManager& bodySimMgr = mSimController->getBodySimManager();
		const PxsMaterialData* matDataBase = reinterpret_cast<const PxsMaterialData*>(npCore->mGpuMaterialManager.getCPUMaterialDataRaw());
		const PxU32 nbMats = npCore->mGpuMaterialManager.getCPUMaterialByteSize() / PxU32(sizeof(PxsMaterialData));

		struct AvbdNodeStatus
		{
			PxNodeIndex node;
			bool allAnalytic;
		};
		struct AvbdCandObs
		{
			PxU32 nodeSlot;
			PxgAvbdAnalyticObstacle ao;
		};

		// Single-sheet cooked cloth consumes PhysX GPU NP witnesses for every
		// static and kinematic rigid shape (plane, sphere, capsule, box, convex,
		// mesh, heightfield). All shapes of a node share one rigid motion.
		// Analytic obstacles are only used by the non-sheet multi-cloth fallback.
		const bool prescribed = (mAvbdBasisCount[0] != 0);
		PxArray<AvbdNodeStatus> nodeStatuses;
		PxArray<AvbdCandObs> candidates;
		PxArray<PxgAvbdAnalyticObstacle> obs;
		mAvbdHandledObsNodesHost.forceSize_Unsafe(0);
		mAvbdHasDynamicRigids = false;

		const PxI32 maxTcId = sm.mMaxTransformCacheID;
		const PxI32 tcCapacity = PxI32(sm.mHostTransformCacheIdToActorTableMapped.capacity());
		const PxI32 remapCap = PxI32(sm.mHostShapesRemapTableMapped.capacity());
		const PxI32 simCap = PxI32(shapeSimMgr.getTotalNbShapes());
		const PxI32 limit = PxMin(PxMin(maxTcId, tcCapacity - 1), PxMin(remapCap - 1, simCap - 1));
		const PxgShapeSimData* shapeSims = shapeSimMgr.getShapeSimData();

		for (PxI32 tc = 0; tc <= limit; ++tc)
		{
			if (!sm.mHostTransformCacheIdToActorTableMapped[tc])
				continue;

			const PxgShapeSimData& simData = shapeSims[tc];
			const PxsShapeCore* shapeCore = simData.mShapeCore;
			if (!shapeCore || simData.mElementIndex_GPU == PX_INVALID_U32)
				continue;
			if (shapeCore->mShapeCoreFlags.isSet(PxShapeCoreFlag::eDEFORMABLE_SURFACE_SHAPE) ||
				shapeCore->mShapeCoreFlags.isSet(PxShapeCoreFlag::eDEFORMABLE_VOLUME_SHAPE))
				continue;
			if (!(shapeCore->mShapeFlags & PxShapeFlag::eSIMULATION_SHAPE))
				continue;

			const PxNodeIndex nodeIdx = sm.mHostShapesRemapTableMapped[tc];
			if (!nodeIdx.isStaticBody() && nodeIdx.isArticulation())
			{
				mAvbdHasDynamicRigids = true;
				continue;
			}

			bool isKinematic = false;
			PxVec3 linVel(0.0f), angVel(0.0f), comPos(0.0f);
			PxTransform wp(PxIdentity);

			if (nodeIdx.isStaticBody())
			{
				if (PxU32(tc) >= tcCache.getTotalSize())
					continue;
				wp = tcCache.getTransformCache(PxU32(tc)).transform;
				comPos = prescribed ? PxVec3(0.0f) : wp.p;
			}
			else
			{
				if (nodeIdx.index() >= bodySimMgr.mBodies.size())
					continue;
				const PxsRigidBody* rb = reinterpret_cast<const PxsRigidBody*>(bodySimMgr.mBodies[nodeIdx.index()]);
				if (!rb || !rb->isKinematic())
				{
					if (rb)
						mAvbdHasDynamicRigids = true;
					continue;
				}

				const PxsBodyCore& bc = rb->getCore();
				isKinematic = true;
				linVel = bc.linearVelocity;
				angVel = bc.angularVelocity;

				PxTransform bodyEnd = bc.body2World;
				bodyEnd.p += linVel * dt;
				const PxReal w2 = angVel.magnitudeSquared();
				if (w2 > 1.0e-12f)
				{
					const PxReal wLen = PxSqrt(w2);
					bodyEnd.q = (PxQuat(wLen * dt, angVel / wLen) * bodyEnd.q).getNormalized();
				}
				comPos = bodyEnd.p;
				const PxTransform actorEnd = bc.hasIdtBody2Actor()
					? bodyEnd
					: (bodyEnd * bc.getBody2Actor().getInverse());
				wp = actorEnd * shapeCore->getTransform();
			}

			PxU32 nodeSlot = 0xffffffffu;
			for (PxU32 n = 0; n < nodeStatuses.size(); ++n)
			{
				if (nodeStatuses[n].node == nodeIdx)
				{
					nodeSlot = n;
					break;
				}
			}
			if (nodeSlot == 0xffffffffu)
			{
				nodeSlot = nodeStatuses.size();
				AvbdNodeStatus ns;
				ns.node = nodeIdx;
				ns.allAnalytic = true;
				nodeStatuses.pushBack(ns);
			}
			else if (prescribed)
			{
				// All shapes of a static/kinematic node share one rigid motion;
				// NP supplies per-shape geometry and material witnesses.
				continue;
			}

			if (prescribed)
			{
				const PxReal speed = angVel.magnitude();
				const PxQuat dq = speed > 0.f ? PxQuat(speed * dt, angVel / speed) : PxQuat(PxIdentity);
				PxgAvbdAnalyticObstacle ao;
				PxMemZero(&ao, sizeof(ao));
				ao.mQuat = float4{ dq.x, dq.y, dq.z, dq.w };
				ao.mLinVelRest = float4{ linVel.x, linVel.y, linVel.z, 0.0f };
				const PxU32 flagBits = isKinematic ? 1u : 0u;
				PxReal flagAsFloat = 0.0f;
				PxMemCopy(&flagAsFloat, &flagBits, sizeof(flagAsFloat));
				ao.mAngVelFlags = float4{ angVel.x, angVel.y, angVel.z, flagAsFloat };
				ao.mComPad = float4{ comPos.x, comPos.y, comPos.z, 0.0f };
				obs.pushBack(ao);
				mAvbdHandledObsNodesHost.pushBack(nodeIdx);
				continue;
			}

			const PxGeometry& geom = shapeCore->mGeometry.getGeometry();
			const PxGeometryType::Enum gt = geom.getType();
			PxU32 typeCode = 0xffffffffu;
			float p0 = 0.f, p1 = 0.f, p2 = 0.f;
			if (gt == PxGeometryType::ePLANE)
				typeCode = 0u;
			else if (gt == PxGeometryType::eSPHERE)
			{
				typeCode = 1u;
				p0 = static_cast<const PxSphereGeometry&>(geom).radius;
			}
			else if (gt == PxGeometryType::eCAPSULE)
			{
				typeCode = 2u;
				const PxCapsuleGeometry& cg = static_cast<const PxCapsuleGeometry&>(geom);
				p0 = cg.radius;
				p1 = cg.halfHeight;
			}
			else if (gt == PxGeometryType::eBOX)
			{
				typeCode = 3u;
				const PxBoxGeometry& bg = static_cast<const PxBoxGeometry&>(geom);
				p0 = bg.halfExtents.x;
				p1 = bg.halfExtents.y;
				p2 = bg.halfExtents.z;
			}
			else
			{
				nodeStatuses[nodeSlot].allAnalytic = false;
				continue;
			}

			PxReal friction = 0.5f;
			const PxU32 gpuShapeId = npCore->getShapeIndex(*shapeCore);
			if (gpuShapeId < sm.mHostShapesMapped.capacity() && matDataBase)
			{
				const PxU32 matIdx = sm.mHostShapesMapped[gpuShapeId].materialIndex;
				if (matIdx < nbMats)
					friction = matDataBase[matIdx].dynamicFriction;
			}

			PxgAvbdAnalyticObstacle ao;
			PxReal typeAsFloat = 0.0f;
			PxMemCopy(&typeAsFloat, &typeCode, sizeof(typeAsFloat));
			ao.mPosType = float4{ wp.p.x, wp.p.y, wp.p.z, typeAsFloat };
			ao.mQuat = float4{ wp.q.x, wp.q.y, wp.q.z, wp.q.w };
			ao.mGeomFriction = float4{ p0, p1, p2, friction };
			ao.mLinVelRest = float4{ linVel.x, linVel.y, linVel.z, shapeCore->mRestOffset };
			const PxU32 flagBits = isKinematic ? 1u : 0u;
			PxReal flagAsFloat = 0.0f;
			PxMemCopy(&flagAsFloat, &flagBits, sizeof(flagAsFloat));
			ao.mAngVelFlags = float4{ angVel.x, angVel.y, angVel.z, flagAsFloat };
			ao.mComPad = float4{ comPos.x, comPos.y, comPos.z, 0.0f };

			AvbdCandObs cand;
			cand.nodeSlot = nodeSlot;
			cand.ao = ao;
			candidates.pushBack(cand);
		}

		if (!prescribed)
		{
			for (PxU32 n = 0; n < nodeStatuses.size(); ++n)
			{
				if (!nodeStatuses[n].allAnalytic)
					continue;
				PxU32 countForNode = 0u;
				for (PxU32 k = 0; k < candidates.size(); ++k)
				{
					if (candidates[k].nodeSlot == n)
						++countForNode;
				}
				if (countForNode == 0u || obs.size() + countForNode > 32u)
					continue;
				for (PxU32 k = 0; k < candidates.size(); ++k)
				{
					if (candidates[k].nodeSlot != n)
						continue;
					obs.pushBack(candidates[k].ao);
				}
				mAvbdHandledObsNodesHost.pushBack(nodeStatuses[n].node);
			}
		}

		// With NP supports there are no per-vertex analytic forces or duals.
		mAvbdNbObstacles = prescribed ? 0u : obs.size();
		if (obs.size() > mAvbdObstacleCapacity)
		{
			mAvbdObstacleCapacity = PxMax<PxU32>(16u, obs.size());
			mAvbdObstaclesBuf.allocate(mAvbdObstacleCapacity * sizeof(PxgAvbdAnalyticObstacle), PX_FL);
		}
		else if (mAvbdObstacleCapacity == 0u)
		{
			mAvbdObstacleCapacity = 16u;
			mAvbdObstaclesBuf.allocate(mAvbdObstacleCapacity * sizeof(PxgAvbdAnalyticObstacle), PX_FL);
		}
		if (!obs.empty())
			mCudaContext->memcpyHtoDAsync(mAvbdObstaclesBuf.getDevicePtr(), obs.begin(), obs.size() * sizeof(PxgAvbdAnalyticObstacle), stream);

		const PxU32 handledCap = PxMax<PxU32>(16u, mAvbdHandledObsNodesHost.size());
		if (mAvbdHandledObsNodesBuf.getSize() < handledCap * sizeof(PxU64))
			mAvbdHandledObsNodesBuf.allocate(handledCap * sizeof(PxU64), PX_FL);
		if (!mAvbdHandledObsNodesHost.empty())
		{
			PxArray<PxU64> rawIds(mAvbdHandledObsNodesHost.size());
			for (PxU32 i = 0; i < mAvbdHandledObsNodesHost.size(); ++i)
				rawIds[i] = mAvbdHandledObsNodesHost[i].getInd();
			mCudaContext->memcpyHtoDAsync(mAvbdHandledObsNodesBuf.getDevicePtr(), rawIds.begin(), rawIds.size() * sizeof(PxU64), stream);
		}
	}

	// The rigid NP passes run on the same cloth stream, before the VT/EE
	// query reuses this scratch. Leave the Scene contact distances untouched.
	CUdeviceptr PxgFEMClothCore::surfaceQueryDistances(CUdeviceptr distances, size_t bytes, CUstream stream)
	{
		if (!needsSweptSurfaceWitnesses() || !mSimController->getNbActiveFEMCloths() || !bytes)
			return distances;
		if (mAvbdNpContactDistBuf.getSize() < bytes)
			mAvbdNpContactDistBuf.allocate(bytes, PX_FL);
		CUdeviceptr dst = mAvbdNpContactDistBuf.getDevicePtr();
		CUdeviceptr desc = mAvbdGlobalDescBuf.getDevicePtr();
		CUdeviceptr travel = mSpeculativeCCDContactOffset.getDevicePtr();
		const PxU32 count = PxU32(bytes / sizeof(PxReal));
		const PxU32 noBp = 0;
		PxCudaKernelParam args[] = { PX_CUDA_KERNEL_PARAM(desc), PX_CUDA_KERNEL_PARAM(dst),
			PX_CUDA_KERNEL_PARAM(noBp), PX_CUDA_KERNEL_PARAM(dst), PX_CUDA_KERNEL_PARAM(count), PX_CUDA_KERNEL_PARAM(travel) };
		CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_INFLATE_CONTACT_DIST);
		if (mCudaContext->memcpyDtoDAsync(dst, distances, bytes, stream) != CUDA_SUCCESS ||
			mCudaContext->launchKernel(fn, 1, 1, 1, 256, 1, 1, 0, stream, args, sizeof(args), 0, PX_FL) != CUDA_SUCCESS)
		{
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "Slang AVBD surface query failed");
			return 0;
		}
		return dst;
	}

	void PxgFEMClothCore::prepareAvbdCollisionDistances(CUstream stream)
	{
		PxgCudaBuffer& bpDistSrc = mGpuContext->mGpuBp->getContactDistBuffer();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxgCudaBuffer& npDistSrc = npCore->mGpuContactDistance;

		const PxU64 bpBytes = bpDistSrc.getSize();
		const PxU64 npBytes = npDistSrc.getSize();
		if (bpBytes > 0)
		{
			if (mAvbdBpContactDistBuf.getSize() < bpBytes)
				mAvbdBpContactDistBuf.allocate(bpBytes, PX_FL);
			mCudaContext->memcpyDtoDAsync(mAvbdBpContactDistBuf.getDevicePtr(), bpDistSrc.getDevicePtr(), bpBytes, stream);
		}
		if (npBytes > 0)
		{
			if (mAvbdNpContactDistBuf.getSize() < npBytes)
				mAvbdNpContactDistBuf.allocate(npBytes, PX_FL);
			mCudaContext->memcpyDtoDAsync(mAvbdNpContactDistBuf.getDevicePtr(), npDistSrc.getDevicePtr(), npBytes, stream);
		}

		const PxU32 nbActive = mAvbdClothsMetaHost.size();
		const PxU32 bpElems = PxU32(bpBytes / sizeof(PxReal));
		const PxU32 npElems = PxU32(npBytes / sizeof(PxReal));
		if (nbActive > 0 && (bpElems > 0 || npElems > 0))
		{
			CUfunction inflateFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_INFLATE_CONTACT_DIST);
			CUdeviceptr avbdDescd = mAvbdGlobalDescBuf.getDevicePtr();
			CUdeviceptr bpOutd = mAvbdBpContactDistBuf.getDevicePtr();
			CUdeviceptr npOutd = mAvbdNpContactDistBuf.getDevicePtr();
			CUdeviceptr specOffd = mSpeculativeCCDContactOffset.getDevicePtr();
			PxCudaKernelParam params[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(bpOutd),
				PX_CUDA_KERNEL_PARAM(bpElems),
				PX_CUDA_KERNEL_PARAM(npOutd),
				PX_CUDA_KERNEL_PARAM(npElems),
				PX_CUDA_KERNEL_PARAM(specOffd)
			};
			const PxU32 numBlocks = PxMax(1u, (nbActive + 255u) / 256u);
			CUresult result = mCudaContext->launchKernel(inflateFn, numBlocks, 1, 1, 256u, 1, 1, 0, stream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}
	}

	void PxgFEMClothCore::selfCollisionAVBD(bool isVT)
	{
		const PxU32 nbActiveClothes = mSimController->getNbActiveFEMCloths();
		if (!nbActiveClothes || mAvbdBpContactDistBuf.getSize() == 0)
		{
			selfCollision(isVT);
			return;
		}

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());
		PxReal* contactDistd = reinterpret_cast<PxReal*>(mAvbdBpContactDistBuf.getDevicePtr());
		PxU32* activeClothesd = reinterpret_cast<PxU32*>(core->getActiveFEMClothBuffer().getDevicePtr());

		PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
			isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> totalNumContactsd =
			isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();

		PxgDevicePointer<PxgNonRigidFilterPair> pairs = core->getClothClothVertTriFilters();
		const PxU32 nbPairs = core->getNbClothClothVertTriFilters();
		const PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;
		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

		PxCudaKernelParam params[] = {
			PX_CUDA_KERNEL_PARAM(mMaxContacts),
			PX_CUDA_KERNEL_PARAM(activeClothesd),
			PX_CUDA_KERNEL_PARAM(contactDistd),
			PX_CUDA_KERNEL_PARAM(clothesd),
			PX_CUDA_KERNEL_PARAM(pairs),
			PX_CUDA_KERNEL_PARAM(nbPairs),
			PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
			PX_CUDA_KERNEL_PARAM(contactInfosd),
			PX_CUDA_KERNEL_PARAM(totalNumContactsd)
		};

		CUfunction fn = isVT
			? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SELFCOLLISION_MIDPHASE_VT)
			: mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SELFCOLLISION_MIDPHASE_EE);
		const PxU32 maxTris = core->getMaxClothTrianglesWithActiveEdges();
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 numBlocks = isVT ? (maxVerts + numWarpsPerBlock - 1) / numWarpsPerBlock
									 : (maxTris + numWarpsPerBlock - 1) / numWarpsPerBlock;
		if (numBlocks > 0)
		{
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, nbActiveClothes, 1, WARP_SIZE, numWarpsPerBlock, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}
	}

	void PxgFEMClothCore::differentClothCollisionAVBD(bool isVT)
	{
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxgContactManagers& managers = npCore->getExistingContactManagers(GPU_BUCKET_ID::eFemCloths);
		PxgGpuContactManagers& gpuManagers = npCore->getExistingGpuContactManagers(GPU_BUCKET_ID::eFemCloths);
		const PxU32 numTests = managers.mCpuContactManagerMapping.size();
		if (!numTests)
			return;

		if (mAvbdNpContactDistBuf.getSize() == 0)
		{
			differentClothCollision(isVT);
			return;
		}

		const PxReal toleranceLength = npCore->mNphaseImplContext->getToleranceLength();
		const PxgContactManagerInput* cmInputs = reinterpret_cast<const PxgContactManagerInput*>(gpuManagers.mContactManagerInputData.getDevicePtr());
		const PxsCachedTransform* transformCached = reinterpret_cast<PxsCachedTransform*>(npCore->mGpuTransformCache.getDevicePtr());
		const PxReal* contactDistanced = reinterpret_cast<const PxReal*>(mAvbdNpContactDistBuf.getDevicePtr());
		PxgShape* gpuShapes = reinterpret_cast<PxgShape*>(npCore->mGpuShapesManager.mGpuShapesBuffer.getDevicePtr());

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgDevicePointer<PxgFEMCloth> femClothesd = core->getFEMClothBuffer().getTypedDevicePtr();
		PxgDevicePointer<PxgNonRigidFilterPair> filterVertTriPairs = core->getClothClothVertTriFilters();
		const PxU32 nbFilterVertTriPairs = core->getNbClothClothVertTriFilters();
		PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
			isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> totalNumCountsd =
			isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

		PxCudaKernelParam params[] = {
			PX_CUDA_KERNEL_PARAM(mMaxContacts),
			PX_CUDA_KERNEL_PARAM(toleranceLength),
			PX_CUDA_KERNEL_PARAM(cmInputs),
			PX_CUDA_KERNEL_PARAM(transformCached),
			PX_CUDA_KERNEL_PARAM(contactDistanced),
			PX_CUDA_KERNEL_PARAM(gpuShapes),
			PX_CUDA_KERNEL_PARAM(femClothesd),
			PX_CUDA_KERNEL_PARAM(filterVertTriPairs),
			PX_CUDA_KERNEL_PARAM(nbFilterVertTriPairs),
			PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
			PX_CUDA_KERNEL_PARAM(contactInfosd),
			PX_CUDA_KERNEL_PARAM(totalNumCountsd)
		};

		CUfunction fn = isVT
			? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_DIFFERENTCLOTHCOLLISION_MIDPHASE_VT)
			: mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_DIFFERENTCLOTHCOLLISION_MIDPHASE_EE);
		const PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;
		const PxU32 maxTris = core->getMaxClothTrianglesWithActiveEdges();
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 numBlocks = isVT ? (2 * maxVerts + numWarpsPerBlock - 1) / numWarpsPerBlock
									 : (maxTris + numWarpsPerBlock - 1) / numWarpsPerBlock;
		if (numBlocks > 0)
		{
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, numTests, 1, WARP_SIZE, numWarpsPerBlock, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}
	}

	void PxgFEMClothCore::solveAVBD(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
									PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd,
									PxReal dt, CUstream solverStream, const PxVec3& gravity, PxU32 numSolverBodies, bool hasJoints)
	{
		const PxU32 nbActiveFEMCloths = mSimController->getBodySimManager().mActiveFEMCloths.size();
		if (nbActiveFEMCloths == 0)
			return;

		const PxReal dtSafe = (dt > 0.0f) ? dt : (1.0f / 60.0f);
		synchronizeStreams(mCudaContext, mStream, solverStream);

		if (!ensureAvbdClothCache(gravity, dtSafe, true) || mAvbdTotalVerts == 0u)
		{
			synchronizeStreams(mCudaContext, solverStream, mStream);
			return;
		}

		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr avbdDescd = mAvbdGlobalDescBuf.getDevicePtr();
		CUdeviceptr vtInfosd = mVolumeContactOrVTContactInfoBuffer.getDevicePtr();
		CUdeviceptr eeInfosd = mEEContactInfoBuffer.getDevicePtr();
		CUdeviceptr vtCountsd = mVolumeContactOrVTContactCountBuffer.getDevicePtr();
		CUdeviceptr eeCountsd = mEEContactCountBuffer.getDevicePtr();

		// Set per-cloth self-collision & inter-cloth query distances from adaptive mesh/step geometry
		if (!mAvbdBasisCount[0])
			prepareAvbdCollisionDistances(mStream);

		const PxU32 compileBlocks = PxClamp<PxU32>((mMaxContacts / 4u + 255u) / 256u, 32u, 1024u);
		const PxU32 rigidCompileBlocks = PxClamp<PxU32>((mMaxContacts / 8u + 255u) / 256u, 16u, 512u);
		const PxU32 dualBlocks = PxClamp<PxU32>((PxMax<PxU32>(mAvbdTotalVerts, mAvbdOgcCapacity / 2u) + 255u) / 256u, 16u, 1024u);

		auto launchInitBounds = [&](PxU32 subEpoch)
		{
			CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_INIT_BOUNDS);
			const PxU32 numBlocks = PxMax(1u, (mAvbdTotalVerts + 255u) / 256u);
			PxCudaKernelParam params[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(subEpoch) };
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		};

		auto launchCompileClothContacts = [&](CUdeviceptr infos, CUdeviceptr cntPtr, PxU32 isEE, PxU32 refreshOnly)
		{
			CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_COMPILE_CLOTH_CONTACTS);
			PxCudaKernelParam params[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(infos),
				PX_CUDA_KERNEL_PARAM(cntPtr),
				PX_CUDA_KERNEL_PARAM(isEE),
				PX_CUDA_KERNEL_PARAM(refreshOnly)
			};
			CUresult result = mCudaContext->launchKernel(fn, compileBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		};

		auto launchWarmPredict = [&](PxU32 refreshOnly)
		{
			CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_WARM_PREDICT);
			const PxU32 numBlocks = PxMax(1u, (mAvbdTotalVerts + 255u) / 256u);
			PxCudaKernelParam params[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(refreshOnly) };
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		};

		const bool supports = !mAvbdNbObstacles && !mAvbdHandledObsNodesHost.empty();
		const bool hasRigidPartners = supports || mSimController->getBodySimManager().mTotalNumBodies > 0u ||
			mSimController->getBodySimManager().mTotalNumArticulations > 0u;
		const bool canCoupleRigids = hasRigidPartners && numSolverBodies > 0u && sharedDescd.mPtr != 0ull;
		if (canCoupleRigids)
		{
			const PxU64 reqAccumBytes = PxU64(numSolverBodies) * 304ull;
			if (mAvbdSoftRigidAccumBuf.getSize() < reqAccumBytes)
				mAvbdSoftRigidAccumBuf.allocate(reqAccumBytes, PX_FL);
		}

		// Sub-epoch 0: DCD at x^t
		{
			if (!mAvbdBasisCount[0])
			{
				mCudaContext->memsetD32Async(vtCountsd, 0, 1u, mStream);
				mCudaContext->memsetD32Async(eeCountsd, 0, 1u, mStream);
				updateClothContactPairValidity(true, false, dtSafe);
				refitBound(nbActiveFEMCloths, mStream);
				selfCollisionAVBD(true);
				differentClothCollisionAVBD(true);
				selfCollisionAVBD(false);
				differentClothCollisionAVBD(false);
				prepClothContactConstraint(true);
				prepClothContactConstraint(false);
				clampContactCounts();
			}
			launchInitBounds(0u);
			if (mAvbdBasisCount[2] && hasRigidPartners)
			{
				CUfunction restrictFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_RESTRICT);
				const PxU32 elasticMode = 2u | (1u << 8u);
				PxCudaKernelParam eParams[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(elasticMode) };
				CUresult eRes = mCudaContext->launchKernel(restrictFn, mAvbdBasisCount[2], 1, 1, 32u, 1, 1, 0, mStream, eParams, sizeof(eParams), 0, PX_FL);
				PX_ASSERT(eRes == CUDA_SUCCESS);
				PX_UNUSED(eRes);
			}
			if (hasRigidPartners)
			{
				CUfunction compRigidFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_COMPILE_RIGID_CONTACTS);
				CUdeviceptr rigidPts = mRigidContactPointBuf.getDevicePtr();
				CUdeviceptr rigidNPs = mRigidContactNormalPenBuf.getDevicePtr();
				CUdeviceptr rigidBarys = mRigidContactBarycentricBuf.getDevicePtr();
				CUdeviceptr rigidInfos = mRigidContactInfoBuf.getDevicePtr();
				CUdeviceptr rigidCnt = mRigidTotalContactCountBuf.getDevicePtr();
				PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
				CUdeviceptr rigidMats = npCore->mGpuMaterialManager.mGpuMaterialBuffer.getDevicePtr();
				PxCudaKernelParam rParams[] = {
					PX_CUDA_KERNEL_PARAM(avbdDescd),
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(rigidPts),
					PX_CUDA_KERNEL_PARAM(rigidNPs),
					PX_CUDA_KERNEL_PARAM(rigidBarys),
					PX_CUDA_KERNEL_PARAM(rigidInfos),
					PX_CUDA_KERNEL_PARAM(rigidCnt),
					PX_CUDA_KERNEL_PARAM(prePrepDescd),
					PX_CUDA_KERNEL_PARAM(solverCoreDescd),
					PX_CUDA_KERNEL_PARAM(artiCoreDescd),
					PX_CUDA_KERNEL_PARAM(sharedDescd),
					PX_CUDA_KERNEL_PARAM(rigidMats)
				};
				CUresult result = mCudaContext->launchKernel(compRigidFn, rigidCompileBlocks, 1, 1, 256u, 1, 1, 0, mStream, rParams, sizeof(rParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);
			}

			if (mAvbdBasisCount[0])
			{
				auto* kernels = mGpuKernelWranglerManager->getKernelWrangler();
				CUdeviceptr scratch = mAvbdSweepBuf.getSize() ? mAvbdSweepBuf.getDevicePtr() : mTempCellsHistogramBuf.getDevicePtr();
				if (!mAvbdVertContactRefsBuf.getSize())
					scratch = mTempCellsHistogramBuf.getDevicePtr() + PxU64(mAvbdTotalVerts)*mAvbdMaxContactsPerVert*sizeof(PxU32);
				PxU32 leaves = mAvbdLeaves;
				const PxU32 pairCapacity = 6u*mAvbdOgcCapacity;
				auto sweep = [&](CUfunction fn, PxU32 items, PxU32 arg)
				{
					PxCudaKernelParam args[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(scratch),
						PX_CUDA_KERNEL_PARAM(leaves), PX_CUDA_KERNEL_PARAM(arg) };
					CUresult result = mCudaContext->launchKernel(fn, (items+255u)/256u, 1, 1, 256u, 1, 1, 0,
						mStream, args, sizeof(args), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
				};
				launchWarmPredict(0u); // freeze support prefix and compute nodal slip seed
				{
					CUfunction restrictFn = kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_RESTRICT);
					const PxU32 slipMode = 0u | (2u << 8u);
					PxCudaKernelParam sParams[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(slipMode) };
					CUresult sRes = mCudaContext->launchKernel(restrictFn, mAvbdBasisCount[0], 1, 1, 32u, 1, 1, 0, mStream, sParams, sizeof(sParams), 0, PX_FL);
					PX_ASSERT(sRes == CUDA_SUCCESS);
					PX_UNUSED(sRes);
				}
				launchWarmPredict(3u); // prolong smoothed finest-basis slip into support-projected seed
				CUfunction bounds = kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_BOUNDS);
				sweep(bounds, mAvbdTotalTris, 0u);
				for (PxU32 base = leaves; base; base /= 2u)
				{
					sweep(bounds, base, base);
					if (base <= 128u && base < leaves)
						break;
				}
				sweep(kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_PAIRS), mAvbdTotalTris, pairCapacity);
				sweep(kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_COMPILE), compileBlocks*256u, pairCapacity);
				CUfunction pack = kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_PACK);
				PxCudaKernelParam packArgs[] = { PX_CUDA_KERNEL_PARAM(avbdDescd) };
				CUresult packed = mCudaContext->launchKernel(pack, (mAvbdTotalVerts+255u)/256u, 1, 1, 256u, 1, 1, 0,
					mStream, packArgs, sizeof(packArgs), 0, PX_FL);
				PX_ASSERT(packed == CUDA_SUCCESS);
				PX_UNUSED(packed);
				CUfunction recenter = kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_RECENTER);
				for (PxU32 phase=1u; phase<=2u; ++phase)
				{
					launchWarmPredict(phase);
					PxCudaKernelParam args[] = { PX_CUDA_KERNEL_PARAM(avbdDescd) };
					CUresult result = mCudaContext->launchKernel(recenter, dualBlocks, 1, 1, 256u, 1, 1, 0,
						mStream, args, sizeof(args), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
				}
			}
			else
			{
				launchInitBounds(1u);
				launchCompileClothContacts(vtInfosd, vtCountsd, 0u, 0u);
				launchCompileClothContacts(eeInfosd, eeCountsd, 1u, 0u);
				launchWarmPredict(0u);
			}
		}

		// Fixed 4-iteration colored GS primal + shared OGC dual update from step-start DCD(x^t)
		static const PxU32 kAvbdIterations = 4u;
		const bool useLeanSheet = (mAvbdBasisCount[0] != 0u && mAvbdNbObstacles == 0u);
		CUfunction snapFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_COLOR_SNAPSHOT);
		CUfunction primalFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
			PxU16(useLeanSheet ? PxgKernelIds::AVBD_CLOTH_SHEET_PRIMAL : PxgKernelIds::AVBD_CLOTH_COLOR_PRIMAL));
		const PxU32 primalBlockDim = useLeanSheet ? 128u : 256u;
		CUfunction dualFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_DUAL_UPDATE);
		CUdeviceptr rigidDeltaVd = mRigidDeltaVelBuf.getDevicePtr();

		if (!mAvbdBasisCount[0])
		{
			const PxU32 initSnapBeg = 0u;
			const PxU32 initSnapCount = mAvbdTotalVerts;
			const PxU32 initSnapOrder = 0u;
			const PxU32 initSnapBlocks = PxMax(1u, (initSnapCount + 255u) / 256u);
			PxCudaKernelParam initSnapParams[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(initSnapBeg),
				PX_CUDA_KERNEL_PARAM(initSnapCount),
				PX_CUDA_KERNEL_PARAM(initSnapOrder)
			};
			CUresult initSRes = mCudaContext->launchKernel(snapFn, initSnapBlocks, 1, 1, 256u, 1, 1, 0, mStream, initSnapParams, sizeof(initSnapParams), 0, PX_FL);
			PX_ASSERT(initSRes == CUDA_SUCCESS);
			PX_UNUSED(initSRes);
		}

		PxU32 lastActiveColor = 0u;
		for (PxU32 c = 0u; c < mAvbdMaxColors; ++c)
		{
			if (mAvbdColorOffsets[c + 1u] > mAvbdColorOffsets[c])
				lastActiveColor = c;
		}

		auto* wrangler = mGpuKernelWranglerManager->getKernelWrangler();
		CUfunction coupledRigidSolveFn = canCoupleRigids
			? wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_COUPLED_RIGID_SOLVE) : NULL;
		CUfunction coupledRigidCommitFn = canCoupleRigids
			? wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_COUPLED_RIGID_COMMIT) : NULL;
		CUfunction softRigidZeroAccumFn = canCoupleRigids
			? wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_RIGID_ZERO_ACCUM) : NULL;
		CUfunction clothCoupledAccumFn = canCoupleRigids
			? wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_COUPLED_ACCUM) : NULL;
		CUfunction softRigidSolveFn = canCoupleRigids
			? wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_RIGID_SOLVE) : NULL;
		CUfunction clothCoupledRefreshFn = canCoupleRigids
			? wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_COUPLED_REFRESH) : NULL;
		CUfunction softRigidMarkRowsFn = canCoupleRigids
			? wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_RIGID_MARK_ROWS) : NULL;
		CUdeviceptr softRigidAccumd = canCoupleRigids ? mAvbdSoftRigidAccumBuf.getDevicePtr() : 0ull;
		CUdeviceptr ogcCountsBufd = mAvbdOgcCountsBuf.getDevicePtr();
		static const bool forceMultiWgClothCouple = (std::getenv("PHYSX_AVBD_FORCE_MULTI_WG") != NULL);
		const bool useMultiWgClothCouple = canCoupleRigids && softRigidZeroAccumFn && clothCoupledAccumFn &&
			softRigidSolveFn && clothCoupledRefreshFn &&
			(forceMultiWgClothCouple || numSolverBodies > 128u || mAvbdTotalVerts > 512u);

		auto launchSheetRecenter = [&]()
		{
			CUfunction recenterFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_RECENTER);
			PxCudaKernelParam rArgs[] = { PX_CUDA_KERNEL_PARAM(avbdDescd) };
			CUresult rRes = mCudaContext->launchKernel(recenterFn, dualBlocks, 1, 1, 256u, 1, 1, 0, mStream, rArgs, sizeof(rArgs), 0, PX_FL);
			PX_ASSERT(rRes == CUDA_SUCCESS);
			PX_UNUSED(rRes);
		};

		auto launchBasisLevel = [&](PxU32 level)
		{
			auto* wrangler = mGpuKernelWranglerManager->getKernelWrangler();
			const PxU32 blocks256 = (mAvbdTotalVerts + 255u) / 256u;
			const PxU32 resThreads = useLeanSheet ? 128u : 256u;
			const PxU32 resBlocks = (mAvbdTotalVerts + resThreads - 1u) / resThreads;
			auto launchBasis = [&](CUfunction fn, PxU32 numBlk, PxU32 threads)
			{
				PxCudaKernelParam args[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(level) };
				CUresult result = mCudaContext->launchKernel(fn, numBlk, 1, 1, threads, 1, 1, 0, mStream, args, sizeof(args), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);
			};
			launchBasis(wrangler->getCuFunction(PxU16(useLeanSheet ? PxgKernelIds::AVBD_CLOTH_SHEET_RESIDUAL : PxgKernelIds::AVBD_CLOTH_RESIDUAL)), resBlocks, resThreads);
			launchBasis(wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_RESTRICT), mAvbdBasisCount[level], 32u);
			launchBasis(wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_PROLONG), blocks256, 256u);
		};

		for (PxU32 iter = 0u; iter < kAvbdIterations; ++iter)
		{
			const bool finalIter = (iter + 1u == kAvbdIterations);
			if (mAvbdBasisCount[0] && finalIter)
			{
				// Run coarse level 0 BEFORE the final colored GS sweep so BDF velocity
				// publication follows a converged local contact/friction polish sweep.
				// Previous iteration's dual update already recentered planes for current xColorSnap.
				launchBasisLevel(0u);
				launchSheetRecenter();
			}

			for (PxU32 c = 0u; c < mAvbdMaxColors; ++c)
			{
				const PxU32 cBeg = mAvbdColorOffsets[c];
				const PxU32 cEnd = mAvbdColorOffsets[c + 1u];
				const PxU32 cCount = cEnd - cBeg;
				if (!cCount)
					continue;

				const PxU32 primalBlocks = PxMax(1u, (cCount + primalBlockDim - 1u) / primalBlockDim);
				PxCudaKernelParam pParams[] = {
					PX_CUDA_KERNEL_PARAM(avbdDescd),
					PX_CUDA_KERNEL_PARAM(cBeg),
					PX_CUDA_KERNEL_PARAM(cCount),
					PX_CUDA_KERNEL_PARAM(iter)
				};
				CUresult pRes = mCudaContext->launchKernel(primalFn, primalBlocks, 1, 1, primalBlockDim, 1, 1, 0, mStream, pParams, sizeof(pParams), 0, PX_FL);
				PX_ASSERT(pRes == CUDA_SUCCESS);
				PX_UNUSED(pRes);

				if (mAvbdBasisCount[0] || !(finalIter && c == lastActiveColor))
				{
					const PxU32 snapBlocks = PxMax(1u, (cCount + 255u) / 256u);
					const PxU32 snapOrder = 1u;
					PxCudaKernelParam snapParams[] = {
						PX_CUDA_KERNEL_PARAM(avbdDescd),
						PX_CUDA_KERNEL_PARAM(cBeg),
						PX_CUDA_KERNEL_PARAM(cCount),
						PX_CUDA_KERNEL_PARAM(snapOrder)
					};
					CUresult sRes = mCudaContext->launchKernel(snapFn, snapBlocks, 1, 1, 256u, 1, 1, 0, mStream, snapParams, sizeof(snapParams), 0, PX_FL);
					PX_ASSERT(sRes == CUDA_SUCCESS);
					PX_UNUSED(sRes);
				}
			}

			if (mAvbdBasisCount[0] && !finalIter)
			{
				launchSheetRecenter();
				launchBasisLevel(iter % 3u);
			}

			if (canCoupleRigids && useMultiWgClothCouple)
			{
				const PxU32 rigidBlocks = PxMax(1u, (numSolverBodies + 127u) / 128u);
				const PxU32 dynBlocks = PxClamp((PxMax(1u, mAvbdMaxDynRigidRows) + 127u) / 128u, 1u, 64u);
				const PxU32 dynThreads = dynBlocks * 128u;
				const PxU32 clearTouched = (iter == 0u) ? 1u : 0u;
				const PxU32 gateWord5 = 5u;
				PxCudaKernelParam zaParams[] = {
					PX_CUDA_KERNEL_PARAM(softRigidAccumd),
					PX_CUDA_KERNEL_PARAM(numSolverBodies),
					PX_CUDA_KERNEL_PARAM(clearTouched),
					PX_CUDA_KERNEL_PARAM(ogcCountsBufd),
					PX_CUDA_KERNEL_PARAM(gateWord5)
				};
				CUresult cRes = mCudaContext->launchKernel(softRigidZeroAccumFn, rigidBlocks, 1, 1, 128u, 1, 1, 0, mStream, zaParams, sizeof(zaParams), 0, PX_FL);
				PX_ASSERT(cRes == CUDA_SUCCESS);
				PxCudaKernelParam acParams[] = {
					PX_CUDA_KERNEL_PARAM(avbdDescd),
					PX_CUDA_KERNEL_PARAM(sharedDescd),
					PX_CUDA_KERNEL_PARAM(softRigidAccumd),
					PX_CUDA_KERNEL_PARAM(numSolverBodies),
					PX_CUDA_KERNEL_PARAM(dynThreads)
				};
				cRes = mCudaContext->launchKernel(clothCoupledAccumFn, dynBlocks, 1, 1, 128u, 1, 1, 0, mStream, acParams, sizeof(acParams), 0, PX_FL);
				PX_ASSERT(cRes == CUDA_SUCCESS);
				PxCudaKernelParam srParams[] = {
					PX_CUDA_KERNEL_PARAM(solverCoreDescd),
					PX_CUDA_KERNEL_PARAM(sharedDescd),
					PX_CUDA_KERNEL_PARAM(softRigidAccumd),
					PX_CUDA_KERNEL_PARAM(numSolverBodies),
					PX_CUDA_KERNEL_PARAM(ogcCountsBufd),
					PX_CUDA_KERNEL_PARAM(gateWord5)
				};
				cRes = mCudaContext->launchKernel(softRigidSolveFn, rigidBlocks, 1, 1, 128u, 1, 1, 0, mStream, srParams, sizeof(srParams), 0, PX_FL);
				PX_ASSERT(cRes == CUDA_SUCCESS);
				PxCudaKernelParam rfParams[] = {
					PX_CUDA_KERNEL_PARAM(avbdDescd),
					PX_CUDA_KERNEL_PARAM(sharedDescd),
					PX_CUDA_KERNEL_PARAM(numSolverBodies),
					PX_CUDA_KERNEL_PARAM(dynThreads)
				};
				cRes = mCudaContext->launchKernel(clothCoupledRefreshFn, dynBlocks, 1, 1, 128u, 1, 1, 0, mStream, rfParams, sizeof(rfParams), 0, PX_FL);
				PX_ASSERT(cRes == CUDA_SUCCESS);
				PX_UNUSED(cRes);
			}
			else if (canCoupleRigids && coupledRigidSolveFn)
			{
				PxCudaKernelParam cParams[] = {
					PX_CUDA_KERNEL_PARAM(avbdDescd),
					PX_CUDA_KERNEL_PARAM(solverCoreDescd),
					PX_CUDA_KERNEL_PARAM(sharedDescd),
					PX_CUDA_KERNEL_PARAM(softRigidAccumd),
					PX_CUDA_KERNEL_PARAM(numSolverBodies),
					PX_CUDA_KERNEL_PARAM(iter)
				};
				CUresult cRes = mCudaContext->launchKernel(coupledRigidSolveFn, 1u, 1, 1, 128u, 1, 1, 0, mStream, cParams, sizeof(cParams), 0, PX_FL);
				PX_ASSERT(cRes == CUDA_SUCCESS);
				PX_UNUSED(cRes);
			}

			const PxU32 dualBlocksLaunch = dualBlocks;
			PxCudaKernelParam dParams[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(prePrepDescd),
				PX_CUDA_KERNEL_PARAM(solverCoreDescd),
				PX_CUDA_KERNEL_PARAM(sharedDescd),
				PX_CUDA_KERNEL_PARAM(artiCoreDescd),
				PX_CUDA_KERNEL_PARAM(rigidDeltaVd),
				PX_CUDA_KERNEL_PARAM(iter)
			};
			CUresult dRes = mCudaContext->launchKernel(dualFn, dualBlocksLaunch, 1, 1, 256u, 1, 1, 0, mStream, dParams, sizeof(dParams), 0, PX_FL);
			PX_ASSERT(dRes == CUDA_SUCCESS);
			PX_UNUSED(dRes);
		}

		if (canCoupleRigids && coupledRigidCommitFn)
		{
			const PxU32 rigidBlocks = PxMax(1u, (numSolverBodies + 127u) / 128u);
			const PxU32 hasJointsU32 = hasJoints ? 1u : 0u;
			PxCudaKernelParam commitParams[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(solverCoreDescd),
				PX_CUDA_KERNEL_PARAM(sharedDescd),
				PX_CUDA_KERNEL_PARAM(softRigidAccumd),
				PX_CUDA_KERNEL_PARAM(numSolverBodies),
				PX_CUDA_KERNEL_PARAM(hasJointsU32)
			};
			CUresult cmRes = mCudaContext->launchKernel(coupledRigidCommitFn, rigidBlocks, 1, 1, 128u, 1, 1, 0, mStream, commitParams, sizeof(commitParams), 0, PX_FL);
			PX_ASSERT(cmRes == CUDA_SUCCESS);
			if (!hasJoints && softRigidMarkRowsFn)
			{
				const PxU32 mrBlocks = PxClamp((PxMax(numSolverBodies * 4u, 256u) + 127u) / 128u, 1u, 64u);
				const PxU32 mrThreads = mrBlocks * 128u;
				const PxU32 gateWord5 = 5u;
				PxCudaKernelParam mrParams[] = {
					PX_CUDA_KERNEL_PARAM(sharedDescd),
					PX_CUDA_KERNEL_PARAM(ogcCountsBufd),
					PX_CUDA_KERNEL_PARAM(gateWord5),
					PX_CUDA_KERNEL_PARAM(mrThreads)
				};
				cmRes = mCudaContext->launchKernel(softRigidMarkRowsFn, mrBlocks, 1, 1, 128u, 1, 1, 0, mStream, mrParams, sizeof(mrParams), 0, PX_FL);
				PX_ASSERT(cmRes == CUDA_SUCCESS);
			}
			PX_UNUSED(cmRes);
		}

		// Publish errors from both compilation and nodal factorization.
		PxgCudaHelpers::copyDToHAsync(*mCudaContext, &mContactCountsPrevTimestep[ContactCounts::eCOUNT],
			reinterpret_cast<PxU32*>(mAvbdOgcCountsBuf.getDevicePtr()), 4u, mStream);

		synchronizeStreams(mCudaContext, solverStream, mStream);
		mAvbdHasPrevStep = true;
	}


	void PxgFEMClothCore::finalizeVelocitiesAVBD(PxReal dt)
	{
		const PxU32 nbActiveFEMCloths = mSimController->getBodySimManager().mActiveFEMCloths.size();
		if (nbActiveFEMCloths == 0)
			return;

		const PxReal dtSafe = (dt > 0.0f) ? dt : (1.0f / 60.0f);
		const PxU32 totalCloths = mSimController->getBodySimManager().mTotalNumFEMCloths;
		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeFEMClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr avbdDescd = mAvbdGlobalDescBuf.getDevicePtr();

		if (mAvbdTotalVerts > 0u)
		{
			CUfunction bdfFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_BDF_FINALIZE);
			const PxU32 numBlocks = PxMax(1u, (mAvbdTotalVerts + 255u) / 256u);
			PxCudaKernelParam params[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(dtSafe)
			};
			CUresult result = mCudaContext->launchKernel(bdfFn, numBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}

		if (!mGpuContext->isSleepingDisabled())
		{
			PxU32* stateChangedHost = core->getActiveClothStateChangedMap().getWords();
			void* stateChanged = stateChangedHost ? getMappedDevicePtr(mCudaContext, stateChangedHost) : NULL;
			PxgDevicePointer<PxReal> wakeCountersGPU = core->getActiveClothWakeCountsGPU();
			PxReal* wakeCountersCPU = core->getActiveClothWakeCountsCPU();

			CUfunction sleepKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SLEEPING);
			const PxU32 numBlocks = (nbActiveFEMCloths + PxgFEMClothKernelBlockDim::CLOTH_STEP - 1) / PxgFEMClothKernelBlockDim::CLOTH_STEP;
			const PxReal resetCounter = 0.4f;
			PxCudaKernelParam kernelParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),       PX_CUDA_KERNEL_PARAM(nbActiveFEMCloths),
				PX_CUDA_KERNEL_PARAM(activeFEMClothsd), PX_CUDA_KERNEL_PARAM(dtSafe),
				PX_CUDA_KERNEL_PARAM(resetCounter),     PX_CUDA_KERNEL_PARAM(wakeCountersGPU),
				PX_CUDA_KERNEL_PARAM(stateChanged)
			};
			CUresult result = mCudaContext->launchKernel(sleepKernelFunction, numBlocks, 1, 1, PxgFEMClothKernelBlockDim::CLOTH_STEP,
				1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

			mCudaContext->memcpyDtoHAsync(wakeCountersCPU, wakeCountersGPU.mPtr, totalCloths * sizeof(PxReal), mStream);
		}

		mCudaContext->eventRecord(mFinalizeEvent, mStream);

		if (mPostSolveCallback)
			mPostSolveCallback->onPostSolve(mFinalizeEvent);
	}

} // namespace physx
