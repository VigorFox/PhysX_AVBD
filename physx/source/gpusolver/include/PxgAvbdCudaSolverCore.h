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

#ifndef PXG_AVBD_CUDA_SOLVER_CORE_H
#define PXG_AVBD_CUDA_SOLVER_CORE_H

#include "PxgSolverCore.h"
#include "../src/CUDA/avbdSolver.cuh"
#include "avbd/AvbdNativeJoint.h"

namespace physx
{
	class PxgBodySimManager;
	struct PxgAllocatorDesc;
	template <typename IterData> struct PxgSolverSharedDesc;

	class PxgAvbdCudaSolverCore : public PxgSolverCore
	{
		PX_NOCOPY(PxgAvbdCudaSolverCore)
	private:
		struct SurfaceProgram;
		SurfaceProgram* mSurface;
		PxU32 mMaxRigidContactCount;
		PxU32 mMaxForceBufferElems;
		PxU32 mMaxAvbdRows;
		PxU32 mMaxPatchMeta;
		PxU32 mEdgeWarmCapacity;
		PxU32 mNbTruePartitions;
		PxU32 mTotalManagers;
		PxU32 mTotalContactBatches;
		PxU32 mMaxPositionIterations;
		PxU32 mMaxVelocityIterations;
		PxU32 mSmCount;
		PxU32 mMaxCoopBlocks;
		PxU32 mAvbdRowsHighWater;
		PxU32 mSoftCouplingHighWater;
		PxU32 mSoftFemAttachHighWater;
		PxU32 mNumRigidBodies;
		PxU32 mTotalBodies;
		PxU32 mNbActiveArticulations;
		PxU32 mTotalArtiLinks;
		PxU32 mTotalArticulationCapacity;
		PxU32 mGraphResidentBlocks;
		PxU32 mPrimalResidentBlocks;
		PxU32 mVelResidentBlocks;
		PxU32 mJointSetupResidentBlocks;
		PxU32 mPairResidentBlocks;
		PxU32 mCoupledJointResidentBlocks;
		PxU32 mGeneralJointResidentBlocks;
		PxU32 mEmbedPrepareResidentBlocks;
		PxU32 mEmbedStepResidentBlocks;
		PxU32 mEmbedVelResidentBlocks;
		PxU32 mFsInitResidentBlocks;
		PxU32 mFsStepResidentBlocks;
		PxU32 mVelMaxDynamicSharedBytes;
		PxU32 mVelMaxSharedBodies;
		PxAvbdConfig mAvbdConfig;
		bool mUnsupportedFeaturesErrorReported;
		bool mArtiPreIntegrated;
		bool mUseFeatherstoneCoupling;
		bool mIsEmbedded;
		bool mEmbeddedActive;
		bool mEmbeddedUsedMultiWg;
		bool mRigidGraphUsedMultiWg;

		PxArray<PxU32> mTruePartitionContactBatchOffsets;
		PxArray<PxU32> mHostArtiActiveLinkOffsets;
		PxArray<PxU32> mHostArtiLinkOwner;

		PxgTypedCudaBuffer<Dy::ThresholdStreamElement> mForceThresholdStream;
		PxgTypedCudaBuffer<Dy::ThresholdStreamElement> mTmpForceThresholdStream;

		PxgTypedCudaBuffer<PxU32> mConstraint1DBatchIndices;
		PxgTypedCudaBuffer<PxU32> mContactBatchIndices;
		PxgTypedCudaBuffer<PxU32> mArtiContactBatchIndices;
		PxgTypedCudaBuffer<PxU32> mArtiConstraint1dBatchIndices;

		PxgTypedCudaBuffer<PxReal> mAccumulatedForceObjectPairs;
		PxgCudaBufferN<2> mExceededForceElements;
		PxgTypedCudaBuffer<Dy::ThresholdStreamElement> mForceChangeThresholdElements;

		PxgTypedCudaBuffer<PxReal> mThresholdStreamAccumulatedForce;
		PxgTypedCudaBuffer<PxReal> mBlocksThresholdStreamAccumulatedForce;

		PxgTypedCudaBuffer<PxU32> mThresholdStreamWriteIndex;
		PxgTypedCudaBuffer<PxU32> mBlocksThresholdStreamWriteIndex;
		PxgTypedCudaBuffer<bool> mThresholdStreamWriteable;

		PxgTypedCudaBuffer<PxU32> mIslandIds;
		PxgTypedCudaBuffer<PxU32> mIslandStaticTouchCount;

		// Full-pipeline GPU AVBD split hot/cold state buffers.
		PxgTypedCudaBuffer<AvbdGpuLivePose> mAvbdLivePoses;
		PxgTypedCudaBuffer<AvbdGpuBodyPrimal> mAvbdBodiesPrimal;
		PxgTypedCudaBuffer<AvbdGpuBodyCold> mAvbdBodiesCold;
		// Shared lifetime-aliased row arena: holds (rowsPrimal + duals) through VelocityPrepare,
		// then aliases (velPackedNormalCoreRO + velPackedNormalAngRO + velPackedTangentRO + velPackedStateRW)
		// inside VelocitySolve, eliminating 176 B/row of redundant VRAM.
		PxgTypedCudaBuffer<PxU8> mAvbdRowPrimalVelArena;
		PxgTypedCudaBuffer<AvbdGpuRowCold> mAvbdRowsCold;
		PxgTypedCudaBuffer<AvbdGpuVelNormalCoreRO> mAvbdVelNormalCoreRO;
		PxgTypedCudaBuffer<AvbdGpuVelNormalAngRO> mAvbdVelNormalAngRO;
		PxgTypedCudaBuffer<AvbdGpuVelTangentRO> mAvbdVelTangentRO;
		PxgTypedCudaBuffer<AvbdGpuVelStateRW> mAvbdVelStateRW;
		PxgTypedCudaBuffer<Dy::AvbdVelocityPair> mAvbdVelocities;
		PxgTypedCudaBuffer<AvbdGpuPatchMeta> mAvbdPatchMeta;
		PxgTypedCudaBuffer<PxU32> mAvbdBodyRowCounts;
		PxgTypedCudaBuffer<PxU32> mAvbdBodyOffsets;
		PxgTypedCudaBuffer<PxU32> mAvbdBodyWriteCursors;
		PxgTypedCudaBuffer<PxU32> mAvbdBodyRowIndices;
		PxgTypedCudaBuffer<PxU32> mAvbdBodyColors;

		// Device prefix scan, compaction, color bucket, velocity compaction, and cooperative dispatch buffers.
		PxgTypedCudaBuffer<PxU32> mAvbdBlockSums;
		PxgTypedCudaBuffer<PxU32> mAvbdBlockContactCounts;
		PxgTypedCudaBuffer<PxU32> mAvbdContactBodies;
		PxgTypedCudaBuffer<PxU32> mAvbdColorCounts;
		PxgTypedCudaBuffer<PxU32> mAvbdColorRoundCounts;
		PxgTypedCudaBuffer<PxU32> mAvbdColorOffsets;
		PxgTypedCudaBuffer<PxU32> mAvbdColorCursors;
		PxgTypedCudaBuffer<PxU32> mAvbdColorBodies;
		PxgTypedCudaBuffer<PxU32> mAvbdOverflowBodies;
		PxgTypedCudaBuffer<PxU32> mAvbdVelBodyHasStatic;
		PxgTypedCudaBuffer<PxU32> mAvbdVelStaticBodies;
		PxgTypedCudaBuffer<AvbdGpuSpan> mAvbdVelStaticBodySpans;
		PxgTypedCudaBuffer<PxU32> mAvbdVelBodyEpoch;
		PxgTypedCudaBuffer<PxU32> mAvbdVelPartPatchCounts;
		PxgTypedCudaBuffer<PxU32> mAvbdVelPartRowCounts;
		PxgTypedCudaBuffer<PxU32> mAvbdVelPartPatchOffsets;
		PxgTypedCudaBuffer<PxU32> mAvbdVelPartSingleRowBases;
		PxgTypedCudaBuffer<AvbdGpuSpan> mAvbdVelPartBases;
		PxgTypedCudaBuffer<PxU32> mAvbdVelPartPatchCursors;
		PxgTypedCudaBuffer<PxU32> mAvbdVelPartRowCursors;
		PxgTypedCudaBuffer<AvbdGpuSpan> mAvbdVelPackedPatchSpans;
		PxgTypedCudaBuffer<PxU32> mAvbdPartitionBatchOffsets;
		PxgTypedCudaBuffer<AvbdGpuCounters> mAvbdCounters;
		PxgTypedCudaBuffer<PxU32> mAvbdIndirectArgs;

		// Unified soft-rigid coupling CSR buffers (Route B).
		PxgTypedCudaBuffer<AvbdGpuCouplingRow> mSoftCouplingRows;
		PxgTypedCudaBuffer<AvbdGpuFemAttachRow> mSoftFemAttachRows;
		PxgTypedCudaBuffer<AvbdCouplingCounters> mSoftCouplingCounters;
		PxgTypedCudaBuffer<PxU32> mSoftCouplingCounts;
		PxgTypedCudaBuffer<PxU32> mSoftCouplingOffsets;
		PxgTypedCudaBuffer<PxU32> mSoftCouplingCursors;
		PxgTypedCudaBuffer<PxU32> mSoftCouplingRowIds;
		PxU32 mSoftCouplingCapacity;
		PxU32 mSoftFemAttachCapacity;

		// Unified GPU AVBD particle-rigid coupling buffers & stream sync events.
		PxgTypedCudaBuffer<AvbdGpuParticleContactRow> mParticleContactRows;
		PxgTypedCudaBuffer<AvbdGpuParticleRigidWrench> mParticleRigidWrenches;
		PxgTypedCudaBuffer<PxU32> mParticleDynContactCounter;
		PxU32 mParticleContactCapacity;
		CUevent mParticleStartEvent;
		CUevent mParticleDoneEvent;

		// Native GPU joint buffers (Mode A disjoint pairs + Mode B coupled Schur networks).
		PxgTypedCudaBuffer<nativeJoint::Work> mPairWork;
		PxgTypedCudaBuffer<nativeJoint::History> mPairHistory;
		PxgTypedCudaBuffer<nativeJoint::DeviceState> mPairState;
		PxgTypedCudaBuffer<PxU32> mPairBodyJointCount;
		PxgTypedCudaBuffer<PxU32> mPairBodyJointIds;
		PxgTypedCudaBuffer<PxU32> mPairBodyGroupId;
		PxgTypedCudaBuffer<nativeJoint::CoupledGroup> mPairGroups;
		PxgTypedCudaBuffer<nativeJoint::CoupledJointRows> mPairJointRows;
		PxgTypedCudaBuffer<Dy::jointLane::PortResponse<4>> mPairPorts;
		PxgTypedCudaBuffer<nativeJoint::CoupledNet<32>> mPairNets32;
		PxgTypedCudaBuffer<nativeJoint::CoupledNet<128>> mPairNets128;
		// Mode C general colored joint + contact buffers.
		PxgTypedCudaBuffer<nativeJoint::GeneralJointRows> mGenJointRows;
		PxgTypedCudaBuffer<Px1DConstraint> mGenScratch1d;
		PxgTypedCudaBuffer<PxU32> mGenBodyJointOffsets;
		PxgTypedCudaBuffer<PxU32> mGenBodyJointCursors;
		PxgTypedCudaBuffer<PxU32> mGenBodyJointIds;
		PxgTypedCudaBuffer<PxU32> mGenActiveBodies;
		PxgTypedCudaBuffer<PxU32> mGenBodyColors;
		PxgTypedCudaBuffer<PxU32> mGenColorCounts;
		PxgTypedCudaBuffer<PxU32> mGenColorRoundCounts;
		PxgTypedCudaBuffer<PxU32> mGenColorOffsets;
		PxgTypedCudaBuffer<PxU32> mGenColorCursors;
		PxgTypedCudaBuffer<PxU32> mGenColorBodies;
		PxgTypedCudaBuffer<PxU32> mGenOverflowBodies;
		PxgTypedCudaBuffer<PxVec3> mGenChebyPrevP;
		PxgTypedCudaBuffer<PxVec3> mGenChebyPrevPrevP;
		PxgTypedCudaBuffer<PxQuat> mGenChebyPrevQ;
		PxgTypedCudaBuffer<PxQuat> mGenChebyPrevPrevQ;
		// Native GPU articulation unified body-table & warm-start history buffers.
		PxgTypedCudaBuffer<PxU32> mArtiLinkBase;
		PxgTypedCudaBuffer<PxU32> mArtiActiveLinkOffsets;
		PxgTypedCudaBuffer<PxU32> mArtiLinkOwner;
		PxgTypedCudaBuffer<AvbdGpuArtiProxy> mArtiProxies;
		PxgTypedCudaBuffer<PxU32> mArtiAnyScaleBoosted;
		nativeJoint::Program mPairs = {};
		PxU32 mHistorySlots;
		PxU32 mPublishedSlots;

		PxgTypedCudaBuffer<PxU32> mEdgeWarmCount[2];
		PxgTypedCudaBuffer<PxU32> mEdgeWarmClaimed;
		PxgTypedCudaBuffer<AvbdGpuWarmEntry> mEdgeWarmData[2];

		PxgTypedCudaBuffer<nativeJoint::EmbeddedBody> mEmbedBodies;
		PxgTypedCudaBuffer<nativeJoint::EmbeddedJointExtra> mEmbedJointExtra;
		PxgTypedCudaBuffer<nativeJoint::Program> mPairProgramDev;
		nativeJoint::Program* mPairProgramHost;
		PxgTypedCudaBuffer<nativeJoint::Program> mStepPairProgramDev;
		nativeJoint::Program* mStepPairProgramHost;
		PxgTypedCudaBuffer<AvbdGpuPreIntDesc> mPreIntDescDev;
		AvbdGpuPreIntDesc* mPreIntDescHost;
		PxgTypedCudaBuffer<PxgSolverSharedDesc<IterativeSolveDataAvbd>> mEmbeddedSharedDescDev;
		PxgSolverSharedDesc<IterativeSolveDataAvbd>* mEmbeddedSharedDescHost;

		// Fixed-address device descriptor buffers so CUDA Graph captures stay valid across contact-count changes.
		PxgTypedCudaBuffer<PxgSolverCoreDesc> mFixedSolverCoreDescDev;
		PxgTypedCudaBuffer<PxgSolverSharedDesc<IterativeSolveDataAvbd>> mFixedSharedDescDev;
		PxgTypedCudaBuffer<PxgPrePrepDesc> mFixedPrePrepDescDev;

		struct FsLoopGraphKey
		{
			CUdeviceptr solverCoreDescd;
			CUdeviceptr sharedDescd;
			CUdeviceptr artiCoreDescd;
			nativeJoint::Program stepPairs;
			PxU32 generalBlocks;
			PxU32 artiBlocks;
			PxU32 linkBlocks;
			PxU32 nbActiveArticulations;
			PxU32 outerIters;
			PxU32 innerSweeps;
			PxU32 hasJoints;
			PxU32 hasSelfJoints;
			PxU32 pureStaticArti;
			PxU32 hasTendonsOrMimics;
			PxReal artiBias;
		};
		FsLoopGraphKey mFsLoopGraphKey;
		void* mFsLoopGraphExec;
		bool mFsLoopGraphValid;

		struct UnifiedNodalGraphKey
		{
			CUdeviceptr sharedDescd;
			CUdeviceptr artiCoreDescd;
			CUdeviceptr activeClothTablesPtr;
			CUdeviceptr compactClothIdsPtr;
			CUdeviceptr clothBufferPtr;
			CUdeviceptr volPoolDevPtr;
			CUdeviceptr volPosCurrPtr;
			PxU64 volTopologyHash;
			nativeJoint::Program stepPairs;
			PxU32 nbCompactCloths;
			PxU32 numClothSlots;
			PxU32 volTotalVerts;
			PxU32 volNbColors;
			PxU32 couplingBlocks;
			PxU32 generalBlocks;
			PxU32 artiBlocks;
			PxU32 linkBlocks;
			PxU32 nbActiveArticulations;
			PxU32 outerIters;
			PxU32 innerSweeps;
			PxU32 hasDynRigids;
			PxU32 hasArti;
			PxU32 hasJoints;
			PxU32 hasFemAtt;
			PxU32 hasTendonsOrMimics;
			PxU32 hasPreparedNodal;
			PxU32 hasActiveParticles;
			CUdeviceptr particleSystemsPtr;
			CUdeviceptr activeParticleSystemsPtr;
			PxU32 nbActiveParticleSystems;
			PxU32 particleBlocks;
			PxU32 particleContactBlocks;
			CUdeviceptr particleFemDescPtr;
			PxU32 particleFemRowBlocks;
			PxU32 particleFemVertBlocks;
			PxReal artiBias;
			PxVec3 gravity;
		};
		UnifiedNodalGraphKey mUnifiedNodalGraphKey;
		void* mUnifiedNodalGraphExec;
		bool mUnifiedNodalGraphValid;
		PxU32 mUnifiedNodalGraphCaptures;

		PxgSolverSharedDesc<IterativeSolveDataAvbd>* mSharedDesc;

		enum GpuRoute : PxU8
		{
			eGPU_ROUTE_RIGID_ONLY = 0,
			eGPU_ROUTE_NATIVE_JOINTS_ABC = 1,
			eGPU_ROUTE_FEATHERSTONE_RC = 2
		};

		struct GpuStepPlan
		{
			GpuRoute route;
			PxU32 nbDynamicBodies;
			PxU32 numSolverBodies;
			PxU32 totalManagers;
			PxU32 jointCount;
			PxU32 nbActiveArticulations;
			PxU32 maxPositionIterations;
			PxU32 maxVelocityIterations;
			bool hasDenseJointInput;
			bool hasUnsupportedConstraints;
			bool hasSelfArtiJoints;
			bool hasPreparedNodal;
			bool hasActiveParticles;
		};

		void radixSort(const PxU32 nbPasses);
		void ensureEdgeWarmCapacity(PxU32 totalEdges);
		PxU32 scaleSmBlocks(PxU32 smMult, PxU32 scanMax = AVBD_GPU_MAX_COOP_BLOCKS) const;
		void preIntegrateArticulationsIfNeeded();
		void releaseFsLoopGraph();
		CUdeviceptr uploadPairProgramAsync(const nativeJoint::Program& prog);
		CUdeviceptr uploadStepPairProgramAsync(const nativeJoint::Program& prog);
		bool launchJointSetupMultiWg(CUdeviceptr pairProgramd, PxU32 numSolverBodies);
		bool launchGenGraphColorMultiWg(CUdeviceptr pairProgramd, PxU32 numSolverBodies, PxU32 resetExtraFlags);
		bool launchGenPrimalPassMultiWg(CUdeviceptr progPtr, PxU32 isFsArg, PxU32 itArg);
		bool launchCoop1D(CUfunction fn, PxU32 blockDim, PxU32 wantedBlocks, PxU32& cachedResidentBlocks, void** args, const char* name, PxU32 sharedMemBytes = 0u);
		void prepareArticulationBinding(const PxgBodySimManager& bodySimManager, PxU32 numSolverBodies, PxU32 nbArticulations);
		void bindGeneralJointDeviceBuffers(PxU32 safeJoints, PxU32 safeBodies, PxU32 maxGenRefs);
		void ensureNativeJointDeviceBuffers(const PxgConstraintPrePrepData& data, const PxgPartitionData& pData,
			PxU32 nbArticulations, bool hasUnsupportedConstraints, bool hasActiveDeformables);
		void bindSoftCouplingBuffers(PxU32 rowCapacity, PxU32 femAttachCapacity);
		void bindParticleCouplingBuffers(PxU32 contactCapacity, CUdeviceptr contactCountDevPtr);
		void uploadTruePartitionBatchOffsets(PxU32 numDynamicContactBatches);
		GpuStepPlan buildStepPlan() const;
		nativeJoint::Program makeFeatherstoneStepProgram() const;
		void dispatchGraphAndColorStage();
		bool dispatchUnifiedNodalCoupledStage(const GpuStepPlan& plan, const PxVec3& gravity, PxReal artiBias);
		bool dispatchFeatherstoneCoupledStage(const GpuStepPlan& plan, PxReal artiBias);
		bool dispatchNativeJointsStage(const GpuStepPlan& plan);
		void dispatchRigidPrimalDualStage(const GpuStepPlan& plan);
		void ensureVelocitySharedMemoryBudget(CUfunction velSolveFn);
		void dispatchVelocitySolveStage(const GpuStepPlan& plan);
		void constructSolverSharedDesc(PxgSolverSharedDesc<IterativeSolveDataAvbd>& desc, const PxgConstantData& cData,
			const PxReal lengthScale, Cm::UnAlignedSpatialVector* deferredZ, PxU32* articulationDirty,
			uint4* articulationSlabMask);
		void constructConstraitPrepareDesc(PxgConstraintPrepareDesc& desc, const PxU32 numDynamicConstraintBatchHeader,
			const PxU32 numStaticConstraintBatchHeaders, const PxU32 numDynamic1dConstraintBatches, const PxU32 numStatic1dConstraintBatches,
			const PxU32 numDynamicContactBatches, const PxU32 numStaticContactBatches,
			const PxU32 numArti1dConstraintBatches, const PxU32 numArtiContactBatches,
			const PxU32 numArtiStatic1dConstraintBatches, const PxU32 numArtiStaticContactBatches,
			const PxU32 numArtiSelf1dConstraintBatches, const PxU32 numArtiSelfContactBatches,
			const PxgConstantData& cData, PxU32 totalCurrentEdges, PxU32 totalPreviousEdges, PxU32 totalBodies);
		void constructSolverDesc(PxgSolverCoreDesc& desc, PxU32 numIslands, PxU32 numSolverBodies, PxU32 numConstraintBatchHeader,
			PxU32 numArticConstraints, PxU32 numSlabs, bool enableStabilization);

	public:
		PxgAvbdCudaSolverCore(PxgCudaKernelWranglerManager* gpuKernelWrangler, PxCudaContextManager* cudaContextManager,
			PxgGpuContext* dynamicContext, PxgAllocatorDesc& allocDesc, const PxGpuDynamicsMemoryConfig& init,
			bool isEmbedded = false);
		~PxgAvbdCudaSolverCore();

		void applyAvbdConfig(const PxAvbdConfig& config);
		const PxAvbdConfig& getAvbdConfig() const { return mAvbdConfig; }

		virtual CUdeviceptr getIslandIdsDevicePtr() const PX_OVERRIDE { return mIslandIds.getDevicePtr(); }
		virtual CUdeviceptr getIslandStaticTouchCountDevicePtr() const PX_OVERRIDE { return mIslandStaticTouchCount.getDevicePtr(); }

		void prepareEmbeddedFrame(PxgSolverCore& primaryCore, bool isTGS, PxU32 bodyOffset, PxU32 nbSolverBodies,
			PxReal stepDt, PxReal totalDt, PxReal lengthScale);
		void solveEmbeddedStep(PxgSolverCore& primaryCore, CUdeviceptr primaryVelPool, bool isTGS, PxU32 iterIdx, PxU32 posIters);
		void solveEmbeddedVelIter(PxgSolverCore& primaryCore, CUdeviceptr primaryVelPool, bool isTGS);
		void writebackEmbeddedAndSaveHistory(PxgSolverCore& primaryCore);

		virtual CUdeviceptr surfaceContactDistances(CUdeviceptr distances, size_t bytes, CUstream stream) PX_OVERRIDE;
		virtual bool usesSweptStartPoseSurfaceStep() const PX_OVERRIDE { return true; }
		virtual bool usesNodalVolumeStep() const PX_OVERRIDE { return true; }
		virtual bool usesNativeArticulationSolver() const PX_OVERRIDE { return !mUseFeatherstoneCoupling; }
		virtual void syncSimulationController() PX_OVERRIDE;
		virtual void createStreams() PX_OVERRIDE;
		virtual void releaseStreams() PX_OVERRIDE;
		virtual void acquireContext() PX_OVERRIDE;
		virtual void releaseContext() PX_OVERRIDE;

		virtual void gpuMemDMAUpContactData(PxgPinnedHostLinearMemoryAllocator* compressedContactsHostMemoryAllocator,
			PxU32 compressedContactStreamUpperPartSize,
			PxU32 compressedContactStreamLowerPartSize,
			PxgPinnedHostLinearMemoryAllocator* compressedPatchesHostMemoryAllocator,
			PxU32 compressedPatchStreamUpperPartSize,
			PxU32 compressedPatchStreamLowerPartSize,
			PxU32 totalContactManagers,
			const PartitionIndexData* partitionIndexData,
			const PartitionNodeData* partitionNodeData,
			const PxgSolverConstraintManagerConstants* constantData,
			PxU32 constantDataCount,
			PxU32 partitionIndexDataCount,
			const PxU32* partitionConstraintBatchStartIndices,
			const PxU32* partitionArticConstraintBatchStartIndices,
			const PxU32* partitionJointBatchCounts,
			const PxU32* partitionArtiJointBatchCounts,
			PxU32 nbPartitions,
			const PxU32* destroyedEdges,
			PxU32 nbDestroyedEdges,
			const PxU32* npIndexArray, PxU32 npIndexArraySize,
			PxU32 totalNumJoints,
			const PxU32* islandIds, const PxU32* nodeInteractionCounts, PxU32 nbNodes, const PxU32* islandStaticTouchCount, PxU32 nbIslands) PX_OVERRIDE;

		virtual void gpuMemDmaUpBodyData(Cm::PinnableArray<PxgSolverBodyData>& solverBodyDataPool,
			Cm::PinnableArray<PxgSolverTxIData>& solverTxIDataPool,
			const PxU32 numSolverBodies,
			const PxU32 totalNumRigidBatches, const PxU32 totalNumArticBatches,
			const PxU32 nbSlabs, const PxU32 nbStaticSlabs, const PxU32 maxNumStaticPartitions) PX_OVERRIDE;

		virtual void allocateSolverBodyBuffers(const PxU32 numSolverBodies,
			Cm::PinnableArray<PxNodeIndex>& islandNodeIndices,
			const PxU32 numActiveActiculations, const PxU32 maxArticulationLinks) PX_OVERRIDE;

		virtual bool usesLegacyFrictionPatchStreams() const PX_OVERRIDE { return false; }
		virtual PxU32 getDescriptorsAllocationSize() PX_OVERRIDE;
		virtual void allocatePinnedDescriptors(PxgPinnedHostLinearMemoryAllocator& hostAllocator) PX_OVERRIDE;

		virtual void gpuMemDMAUp(PxgPinnedHostLinearMemoryAllocator& hostAllocator, const PxgConstraintPrePrepData& data,
			const PxU32 numSolverBodies, PxgConstraintBatchHeader* constraintBatchHeaders,
			PxgIslandContext* islandContextPool, const PxU32 numIslands, const PxgPartitionData& partitionData,
			const PxU32 numConstraintBatchHeader, const PxU32 numStaticConstraintBatchHeader,
			const PxU32 numArticConstraintBatchHeader, const PxU32 numArticStaticConstraintBatchHeader,
			const PxU32 numArtiSelfConstraintBatchHeader, const PxgConstantData& cData,
			const PxU32 numContactBlockes, const PxU32 numFrictionBlockes,
			const PxU32 numArtiContacts, const PxU32 numArtiFrictions,
			const PxU32 totalCurrentEdges, const PxU32 totalPreviousEdges, const PxU32 numSlabs, const PxU32 maxNbPartitions,
			const bool enableStabilization, PxU8* cpuContactPatchStreamBase, PxU8* cpuContactStreamBase, PxU8* cpuForceStreamBase, PxsContactManagerOutputIterator& outputIterator,
			const PxU32 totalActiveBodyCount, const PxU32 activeBodyStartIndex, const PxU32 nbArticulations, Cm::UnAlignedSpatialVector* deferredZ,
			PxU32* articulationDirty, uint4* articulationSlabMask, Sc::ShapeInteraction** shapeInteractions, PxReal* restDistances,
			PxsTorsionalFrictionData* torsionalData,
			PxU32* artiStaticContactIndices, const PxU32 artiContactIndSize, PxU32* artiStaticJointIndices, PxU32 artiStaticJointSize,
			PxU32* artiStaticContactCounts, PxU32* artiStaticJointCounts,
			PxU32* artiSelfContactIndices, const PxU32 artiSelfContactIndSize, PxU32* artiSelfJointIndices, PxU32 artiSelfJointSize,
			PxU32* artiSelfContactCounts, PxU32* artiSelfJointCounts,
			PxU32* rigidStaticContactIndices, const PxU32 rigidContactIndSize, PxU32* rigidStaticJointIndices, const PxU32 rigidStaticJointSize,
			PxU32* rigidStaticContactCounts, PxU32* rigidSaticJointCounts, const PxReal lengthScale, bool hasForceThresholds) PX_OVERRIDE;

		virtual void gpuMemDMAbackSolverData(PxU8* forceBufferPool, PxU32 forceBufferOffset, PxU32 forceBufferUpperPartSize,
			PxU32 forceBufferLowerPartSize, Dy::ThresholdStreamElement* changedElems, bool hasForceThresholds, Dy::ConstraintWriteback* constraintWriteBack,
			const PxU32 writeBackSize, bool copyAllToHost) PX_OVERRIDE;

		virtual void syncDmaBack(PxU32& nbChangedThresholdElements) PX_OVERRIDE;

		virtual void resetVelocities(bool isTGS) PX_OVERRIDE;
		virtual void preIntegration(const PxU32 offset, const PxU32 nbSolverBodies, const PxReal dt, const PxVec3& gravity) PX_OVERRIDE;
		virtual void constraintPrePrepParallel(PxU32 nbConstraintBatches, PxU32 nbD6Joints, PxU32 numBodies) PX_OVERRIDE;
		virtual void jointConstraintBlockPrePrepParallel(PxU32 nbConstraintBatches) PX_OVERRIDE;
		virtual void jointConstraintPrepareParallel(PxU32 nbJointBatches) PX_OVERRIDE;
		virtual void contactConstraintPrepareParallel(PxU32 nbContactBatches) PX_OVERRIDE;
		virtual void artiJointConstraintPrepare(PxU32 nbArtiJointBatches) PX_OVERRIDE;
		virtual void artiContactConstraintPrepare(PxU32 nbArtiContactBatches) PX_OVERRIDE;
		virtual void nonRigidConstraintPrepare(PxU32 nbArticulations) PX_OVERRIDE;

		virtual void solveContactMultiBlockParallel(PxgIslandContext* islandContexts, const PxU32 numIslands, const PxU32 maxPartitions,
			Cm::PinnableArray<PxU32>& constraintsPerPartition, Cm::PinnableArray<PxU32>& artiConstraintsPerPartition, const PxVec3& gravity,
			const bool solveArticulationContactLast) PX_OVERRIDE;

		virtual void accumulatedForceThresholdStream(PxU32 maxNodes) PX_OVERRIDE;
		virtual void integrateCoreParallel(const PxU32 offset, const PxU32 nbSolverBodies) PX_OVERRIDE;
		virtual void getDataStreamBase(void*& contactStreamBase, void*& patchStreamBase, void*& forceAndIndexStreamBase) PX_OVERRIDE;
	};
}

#endif
