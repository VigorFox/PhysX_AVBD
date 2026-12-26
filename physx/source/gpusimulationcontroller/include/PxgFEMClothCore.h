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

#ifndef PXG_FEMCLOTH_CORE_H
#define PXG_FEMCLOTH_CORE_H

#include "PxgFEMCore.h"

namespace physx
{

#define FEMCLOTH_MAX_NUM_PARTITIONS 32
	
	// this is needed to force PhysXSimulationControllerGpu linkage as Static Library!
	void createPxgFEMCloth();

	namespace Dy
	{
		class DeformableSurface;
	}
	namespace Gu
	{
		class TriangleMesh;
	}

	class PxRenderOutput;
	class PxPostSolveCallback;

	class PxgFEMCloth;
	struct PxgFEMClothData;
	struct PxgSolverCoreDesc;
	struct PxgArticulationCoreDesc;
	struct PxgPrePrepDesc;
	struct PxgConstraintPrepareDesc;
	struct PxgSolverSharedDescBase;

	class PxgFEMClothCore : public PxgFEMCore
	{
	  public:
		PxgFEMClothCore(PxgCudaKernelWranglerManager* gpuKernelWrangler, PxCudaContextManager* cudaContextManager,
						PxgAllocatorDesc& allocDesc, PxgSimulationController* simController, PxgGpuContext* context,
						PxU32 maxContacts, const PxU32 collisionStackSize, bool isTGS);

		~PxgFEMClothCore();

		void preIteration();

		// Integrate verts position based on gravity
		void preIntegrateSystems(PxU32 nbActiveFEMCloths, const PxVec3& gravity, PxReal dt);

		// Calculate femCloth's world bound
		void refitBound(PxU32 nbActiveFEMCloths, CUstream stream);

		void resetClothVsNonclothContactCounts();
		void checkBufferOverflows();

		void updateClothContactPairValidity(bool forceUpdateClothContactPairs, bool adaptiveCollisionPairUpdate, PxReal dt);

		void selfCollision(bool isVT);

		void differentClothCollision(bool isVT);

		void clampContactCounts();

		void sortContacts(PxU32 nbActiveFemCloths);

		bool needsSweptSurfaceWitnesses() const { return mAvbdCacheValid && mAvbdBasisCount[0] != 0; }
		CUdeviceptr surfaceQueryDistances(CUdeviceptr distances, size_t bytes, CUstream stream);

		void solveAVBD(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
					   PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd,
					   PxReal dt, CUstream solverStream, const PxVec3& gravity, PxU32 numSolverBodies = 0u, bool hasJoints = false);

		void finalizeVelocitiesAVBD(PxReal dt);

		void solve(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
				   PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd,
				   PxReal dt, CUstream solverStream, PxU32 iter, PxU32 maxIter, bool isVelocityIteration, const PxVec3& gravity,
				   PxReal particleCollisionBiasCoefficient, PxReal rigidAttachmentBiasCoefficient);

		void solve_position(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
							PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd,
							PxReal dt, CUstream solverStream, PxU32 iter, PxU32 maxIter, const PxVec3& gravity,
							PxReal particleCollisionBiasCoefficient, PxReal rigidAttachmentBiasCoefficient);

		void solve_velocity(PxU32 iter, PxU32 maxIter, PxReal dt);

		void step(PxReal dt, CUstream stream, PxU32 nbFEMCloths, const PxVec3& gravity, bool adaptiveCollisionPairUpdate, bool forceUpdateClothContactPairs, bool ogc = false);

		void finalizeVelocities(PxReal dt);

		void constraintPrep(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgConstraintPrepareDesc> prepDescd,
							PxReal invDt, PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, CUstream solverStream,
							PxU32 nbSolverBodies, PxU32 nbArticulations);

		bool updateUserData(Cm::PinnableArray<PxgFEMCloth>& femClothPool, PxArray<PxU32>& femClothNodeIndexPool, const PxU32* activeFEMCloths,
							PxU32 nbActiveFEMCloths, void** bodySimsLL);

		CUstream getStream() { return mStream; }

		void partitionTriangleSimData(PxgFEMCloth& femCloth, PxgFEMClothData& clothData, PxArray<PxU32>& orderedTriangles,
									  const PxArray<PxU32>& activeTriangles);

		void partitionTrianglePairSimData(PxgFEMCloth& femCloth, PxgFEMClothData& clothData, PxU32 maximumPartitions,
										  PxArray<PxU32>& orderedTrianglePairs, const PxArray<PxU32>& activeTrianglePairs,
										  const PxArray<uint4>& trianglePairVertexIndices, bool isSharedTrianglePair);

		PxgCudaPagedLinearAllocator& getStackAllocator() { return mIntermStackAlloc; }

		PX_FORCE_INLINE PxU32 getMaxContacts() { return mMaxContacts; }

		void applyDamping(PxU32 nbActiveFemCloths, PxReal dt, CUstream stream);

		// Apply position delta change original triangle mesh
		void applyExternalDelta(PxU32 nbActiveFemCloths, PxReal dt, CUstream stream);

		void drawContacts(PxRenderOutput& out);

		void syncCloths();

		void createActivatedDeactivatedLists();

		void onClothRemoved();

		void prepareOgcClothRigidDistances(CUstream stream);

	  private:
		void preIntegrateSystem(PxgFEMCloth* femClothsd, PxU32* activeFemCloths, PxU32 nbActiveFemCloths, PxU32 maxVertices,
								const PxVec3& gravity, PxReal dt, CUstream bpStream);

		void prepRigidContactConstraint(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgConstraintPrepareDesc> prepDescd,
										PxReal invDt, PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, CUstream solverStream,
										PxU32 numSolverBodies, PxU32 numArticulations);

		void prepRigidAttachmentConstraints(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd,
											PxgDevicePointer<PxgConstraintPrepareDesc> prepDescd, PxReal /*invDt*/,
											PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, CUstream stream);

		void prepClothAttachmentConstraints(CUstream stream);

		void prepClothParticleConstraint();

		// These method are running at the cloth stream
		void prepClothContactConstraint(bool isVT);

		void solveShellEnergy(PxgFEMCloth* femClothsd, PxgDevicePointer<PxU32> activeFEMClothsd, PxU32 nbActiveFEMCloths, PxReal dt, bool ogc, PxU32 iteration);
		void solveNonSharedTriangles(PxgFEMCloth* femClothsd, PxgDevicePointer<PxU32> activeFEMClothsd, PxU32 nbActiveFEMCloths, PxReal dt);
		void solveTrianglePairs(PxgFEMCloth* femClothsd, PxgDevicePointer<PxU32> activeFEMClothsd, PxU32 nbActiveFEMCloths, PxReal dt,
								bool isSharedTrianglePair, bool ogc, PxU32 iteration, PxU32 resetBoundsMode = 0u);

		void queryRigidContactReferenceCount(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd,
											 PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
											 PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
											 PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, CUstream solverStream, PxReal dt);

		// Pre-count per-vertex refCount for rigid-cloth attachments. Bumps
		// cloth.mDeltaPos[v].w; the attach + contact solves both read .w as the
		// per-vertex Jacobi mass-splitting factor, for both PGS and TGS. Must
		// run after the FEM finalize (so .w starts from 0) and before both
		// attach + contact solves.
		void queryRigidAttachmentReferenceCount(CUstream solverStream);

		// Solve cloth vs rigid body contact
		void solveClothRigidContacts(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
									 PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
									 PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, CUstream solverStream, PxReal dt);

		// Solve cloth vs rigid body attachment
		void solveClothRigidAttachment(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
									   PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
									   PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, CUstream solverStream, PxReal dt,
									   PxReal biasCoefficient);

		void solveClothAttachmentDelta();

		void prepareClothClothCollision(bool forceUpdateClothContactPairs, bool adaptiveCollisionPairUpdate, PxReal dt);

		void solveClothClothCollision(PxU32 nbActiveFEMCloths, PxReal dt);

		// Solve cloth vs cloth contact and output to cloth delta buffer
		void solveClothContactsOutputClothDelta(PxReal dt, bool isVT);

		bool ensureAvbdClothCache(const PxVec3& gravity, PxReal dt, bool uploadStaticData);
		void releaseAvbdClothCache();
		void uploadAvbdAnalyticObstacles(CUstream stream, PxReal dt);
		void prepareAvbdCollisionDistances(CUstream stream);
		void selfCollisionAVBD(bool isVT);
		void differentClothCollisionAVBD(bool isVT);

		bool hasOgcSelfCollisionEnabled() const;
		bool ensureOgcClothCache(CUstream stream);
		void releaseOgcClothCache();
		void prepareOgcClothCollision(PxU32 nbActiveFEMCloths, PxReal subDt, PxU32 iter, PxU32 maxIter, bool forceRefresh);
		void solveOgcClothCollision(PxU32 nbActiveFEMCloths, PxReal dt, PxU32 numPasses = 1u, PxU32 warmStartMode = 0u, bool clearWarmAtEnd = true);
		void clampOgcClothBounds(PxU32 nbActiveFEMCloths, PxReal invDt, PxReal dt, CUstream stream);

		// Solve cloth vs particle contact and output to cloth delta buffer
		void solveParticleContactsOutputClothDelta(CUstream particleStream, PxReal biasCoefficient);

		// Solve cloth vs particle contact and output to particle delta buffer
		void solveParticleContactsOutputParticleDelta(CUstream particleStream, PxReal biasCoefficient);

		//--------------------------------------------------------------------------------------

		PxgTypedCudaBuffer<PxU8> mUpdateClothContactPairs; // When set to 1, updates the cloth-cloth contact pairs.

		CUevent mSolveRigidEvent;			  // This event is recorded at the solver stream and the cloth stream need to wait for
											  // that event finish before it processes
		CUevent mConstraintPrepParticleEvent; // This event is used to synchronize constraint prep(cloth stream) and
											  // solve cloth vs particle system contacts (particle stream)
		CUevent mSolveParticleEvent;		  // This event is used to synchronize particle system contacts (particle stream)
											  // before we call applyExternalTetraDelta

		bool mIsAVBD;

		struct AvbdClothHostMeta
		{
			Dy::DeformableSurface* surface;
			Gu::TriangleMesh* mesh;
			PxU32 nbVerts;
			PxU32 nbTris;
			PxU32 elementIndex;
			PxU32 gpuRemapIndex;
			PxU32 vertBase;
			PxU32 triBase;
			PxU32 hingeBase;
			PxU32 nbHinges;
			PxReal charEdgeLen;
			PxReal arealStiff;
		};

		bool mAvbdCacheValid;
		bool mAvbdHasPrevStep;
		bool mAvbdHasDynamicRigids;
		PxU32 mAvbdTotalVerts;
		PxU32 mAvbdTotalTris;
		PxU32 mAvbdTotalHinges;
		PxU32 mAvbdMaxColors;
		PxArray<AvbdClothHostMeta> mAvbdClothsMetaHost;
		PxArray<PxU32> mAvbdColorOffsets;
		PxArray<PxNodeIndex> mAvbdHandledObsNodesHost;

		PxgCudaBuffer mAvbdGlobalDescBuf;
		PxgCudaBuffer mAvbdClothMetasBuf;
		PxgCudaBuffer mAvbdClothIdToSlotBuf;
		PxgCudaBuffer mAvbdXStartBuf;
		PxgCudaBuffer mAvbdXHatBuf;
		PxgCudaBuffer mAvbdXDcdBuf;
		PxgCudaBuffer mAvbdXColorSnapBuf;
		PxgCudaBuffer mAvbdMinBoundBitsBuf;
		PxgCudaBuffer mAvbdVertColorsBuf;
		PxgCudaBuffer mAvbdColorVertOrderBuf;
		PxgCudaBuffer mAvbdTriVertsBuf;
		PxgCudaBuffer mAvbdTriDmInvBuf;
		PxgCudaBuffer mAvbdTriMatBuf;
		PxgCudaBuffer mAvbdVertTriOffsetsBuf;
		PxgCudaBuffer mAvbdVertTriRefsBuf;
		PxgCudaBuffer mAvbdHingeVertsBuf;
		PxgCudaBuffer mAvbdHingeRestBuf;
		PxgCudaBuffer mAvbdVertHingeOffsetsBuf;
		PxgCudaBuffer mAvbdVertHingeRefsBuf;
		PxgCudaBuffer mAvbdVertTetherOffsetsBuf;
		PxgCudaBuffer mAvbdTetherDataBuf;
		PxgCudaBuffer mAvbdBasisDataBuf;
		PxgCudaBuffer mAvbdBasisScratchBuf;
		PxgCudaBuffer mAvbdSweepBuf;
		PxU32 mAvbdLeaves = 0;
		PxU32 mAvbdBasisCount[3] = {};
		// Constitutive coefficients and eligibility of the single-sheet chart.
		struct SheetMaterialKey
		{
			PxReal youngs, poissons, thickness, bending, friction;
			bool flatten, undamped;
			bool operator==(const SheetMaterialKey& rhs) const
			{
				return youngs == rhs.youngs && poissons == rhs.poissons && thickness == rhs.thickness &&
					bending == rhs.bending && friction == rhs.friction && flatten == rhs.flatten && undamped == rhs.undamped;
			}
		};
		SheetMaterialKey mAvbdCookMaterial = {};

		PxgCudaBuffer mAvbdVertContactCountsBuf;
		PxgCudaBuffer mAvbdVertContactRefsBuf;
		PxgCudaBuffer mAvbdOgcCountsBuf;
		PxgCudaBuffer mAvbdOgcVertsBuf;
		PxgCudaBuffer mAvbdOgcWeightsBuf;
		PxgCudaBuffer mAvbdOgcNormalC0Buf;
		PxgCudaBuffer mAvbdOgcTan0MuBuf;
		PxgCudaBuffer mAvbdOgcTan1RadiusBuf;
		PxgCudaBuffer mAvbdOgcRigidSlipStiffBuf;
		PxgCudaBuffer mAvbdOgcDualStateBuf;
		PxgCudaBuffer mAvbdOgcRigidMetaBuf;
		PxgCudaBuffer mAvbdObstaclesBuf;
		PxgCudaBuffer mAvbdObstacleDualStateBuf;
		PxgCudaBuffer mAvbdHandledObsNodesBuf;
		PxgCudaBuffer mAvbdDynRigidRowsBuf;
		PxgCudaBuffer mAvbdSoftRigidAccumBuf;
		PxgCudaBuffer mAvbdBpContactDistBuf;
		PxgCudaBuffer mAvbdNpContactDistBuf;
		PxU32 mAvbdOgcCapacity;
		PxU32 mAvbdMaxDynRigidRows;
		PxU32 mAvbdMaxContactsPerVert;
		PxU32 mAvbdMaxObsPerVert;
		PxU32 mAvbdObstacleCapacity;
		PxU32 mAvbdNbObstacles;

		bool mOgcCacheValid;
		bool mOgcHasValidEpoch;
		PxU32 mOgcTotalVerts;
		PxU32 mOgcMaxTris;
		PxU32 mOgcCachedTotalCloths;
		PxU32 mOgcPairCapacity;
		PxU32 mOgcActiveSlot;
		PxU32 mOgcDirtyStamp;
		PxU32 mOgcNbLeaves;
		PxU32 mOgcMaxDirtyVerts;
		PxU32 mOgcMaxDirtyTris;
		PxArray<Dy::DeformableSurface*> mOgcHostSurfaces;
		PxArray<PxU32> mOgcHostVertCounts;
		PxArray<PxU32> mOgcHostTriCounts;
		PxArray<PxU32> mOgcHostActiveIds;
		PxgCudaBuffer mOgcVertBaseBuf;
		PxgCudaBuffer mOgcClothInfoBuf;
		PxgCudaBuffer mOgcLeafListBuf;
		PxgCudaBuffer mOgcVertBoundBitsBuf;
		PxgCudaBuffer mOgcPairVertsBuf;
		PxgCudaBuffer mOgcPairWeightsBuf;
		PxgCudaBuffer mOgcActiveVertsBuf;
		PxgCudaBuffer mOgcActiveRhsActWBuf;
		PxgCudaBuffer mOgcActiveInvMassBuf;
		PxgCudaBuffer mOgcPairNormalRadiusBuf;
		PxgCudaBuffer mOgcPairCountBuf;
		PxgCudaBuffer mOgcRefitPosBuf;
		PxgCudaBuffer mOgcCheckedPosBuf;
		// Only the single-sheet tensile stencil uses a moving frame. All
		// other shells retain one squared displacement radius per vertex.
		PxU32 shellMotionStride() const { return mOgcStencilVerts ? 6u : 1u; }
		PxgCudaBuffer mOgcShellMotionBuf;
		PxgCudaBuffer mOgcMembraneStencilBuf;
		PxgCudaBuffer mOgcMembranePredictBuf;
		PxU32 mOgcStencilVerts = 0;
		const Gu::TriangleMesh* mOgcStencilMesh = NULL;
		PxgCudaBuffer mOgcHingeBoundsBuf;
		PxgCudaBuffer mOgcDirtyMetaBuf;
		PxgCudaBuffer mOgcDirtyVertsBuf;
		PxgCudaBuffer mOgcEscapedLeavesBuf;
		PxgCudaBuffer mOgcWarmIndicesBuf;

	  public:
		PxArray<Dy::DeformableSurface*> mActivatingDeformableSurfaces;
		PxArray<Dy::DeformableSurface*> mDeactivatingDeformableSurfaces;
		PxPostSolveCallback* mPostSolveCallback;
	};
}

#endif
