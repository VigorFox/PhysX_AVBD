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

#ifndef DY_AVBD_EMBEDDED_BLOCK_H
#define DY_AVBD_EMBEDDED_BLOCK_H

#include "foundation/PxArray.h"
#include "foundation/PxHash.h"
#include "foundation/PxHashMap.h"
#include "foundation/PxMat33.h"
#include "foundation/PxMutex.h"
#include "foundation/PxQuat.h"
#include "foundation/PxSimpleTypes.h"
#include "foundation/PxTransform.h"
#include "foundation/PxUserAllocated.h"
#include "foundation/PxVec3.h"
#include "CmPinnableArray.h"
#include "DyConstraintWriteBack.h"

namespace physx
{
struct PxsBodyCore;
struct PxSolverBody;
struct PxSolverBodyData;
struct PxTGSSolverBodyVel;
struct PxTGSSolverBodyTxInertia;
struct PxTGSSolverBodyData;

namespace Dy
{

bool avbdCpuSupportsAvx2Fma();
#if defined(PX_AVBD_AVX2_FMA)
void avbdEmbedBilateralRowsAvx2Fma(
	const void* rowsBase,
	PxU32 rowStrideBytes,
	PxU32 nbRows,
	bool isA,
	bool hasA,
	bool hasB,
	bool linId,
	PxReal qw,
	const PxVec3& qv,
	const PxVec3& dpLinA,
	const PxVec3& dAngLinA,
	const PxVec3& dpLinB,
	const PxVec3& dAngLinB,
	PxReal invH2,
	double H[6][6],
	double g[6]);
#endif

struct Constraint;

static const PxU32 AVBD_EMBED_MAX_ROWS = 20u;

struct AvbdEmbeddedJointHistory
{
	const PxsBodyCore* bodyCore0;
	const PxsBodyCore* bodyCore1;
	PxU32 nbRows;
	PxVec3 pointLocalA;
	PxVec3 pointLocalB;
	PxU8 pointLock;
	PxU8 pointInitialized;
	PxReal lambda[AVBD_EMBED_MAX_ROWS];
	PxReal rho[AVBD_EMBED_MAX_ROWS];
};

// Sharded thread-safe frame-to-frame warm-start history cache owned by DynamicsContextBase.
class AvbdEmbeddedHistoryCache : public PxUserAllocated
{
	PX_NOCOPY(AvbdEmbeddedHistoryCache)
public:
	static const PxU32 NB_SHARDS = 64u;

	AvbdEmbeddedHistoryCache();
	~AvbdEmbeddedHistoryCache();

	void invalidateConstraint(const Constraint* constraint);
	void clear();

	bool find(const Constraint* constraint, AvbdEmbeddedJointHistory& outHist);
	void store(const Constraint* constraint, const AvbdEmbeddedJointHistory& hist);

private:
	struct Shard
	{
		PxMutex mutex;
		PxHashMap<const Constraint*, AvbdEmbeddedJointHistory> entries;
	};

	static PX_FORCE_INLINE PxU32 shardOf(const Constraint* c)
	{
		return PxU32(PxComputeHash(c)) & (NB_SHARDS - 1u);
	}

	Shard mShards[NB_SHARDS];
};

// Per-island AVBD Block-GS solver embedded directly inside PhysX TGS / PGS iterations.
// Reads and writes the shared TGS/PGS solver velocity buffers so contacts, RC Featherstone
// articulations, and ordinary joints couple bidirectionally within the same island and substep.
class AvbdEmbeddedIslandBlock : public PxUserAllocated
{
	PX_NOCOPY(AvbdEmbeddedIslandBlock)
public:
	AvbdEmbeddedIslandBlock();
	~AvbdEmbeddedIslandBlock();

	void reset();

	void addPendingJoint(const Constraint* constraint, PxU32 solverIdxA, PxU32 solverIdxB);

	PX_FORCE_INLINE bool hasPendingJoints() const { return !mPendingJoints.empty(); }
	PX_FORCE_INLINE bool hasJoints() const { return !mJoints.empty(); }
	PX_FORCE_INLINE bool canSolveParallel() const { return mParallelWorkerSuggestion >= 2u && mColorOffsets.size() >= 2u; }
	PX_FORCE_INLINE PxU32 getParallelWorkerSuggestion() const { return mParallelWorkerSuggestion; }

	// --- TGS Substep Interface ---
	void prepareFrameTGS(
		const PxTGSSolverBodyVel* solverVels,
		const PxTGSSolverBodyTxInertia* solverTxInertias,
		const PxTGSSolverBodyData* solverBodyDatas,
		PxReal stepDt,
		PxReal totalDt,
		PxU32 posIters,
		PxU32 velIters,
		bool externalForcesEverySubstep,
		PxReal lengthScale,
		AvbdEmbeddedHistoryCache* historyCache);

	void solveSubstepTGS(
		PxTGSSolverBodyVel* solverVels,
		const PxTGSSolverBodyTxInertia* solverTxInertias,
		PxReal stepDt,
		PxReal totalDt,
		PxU32 substepIdx,
		PxU32 posIters,
		bool externalForcesEverySubstep,
		PxReal lengthScale);

	void solveSubstepTGSParallel(
		PxTGSSolverBodyVel* solverVels,
		const PxTGSSolverBodyTxInertia* solverTxInertias,
		PxReal stepDt,
		PxReal totalDt,
		PxU32 substepIdx,
		PxU32 posIters,
		bool externalForcesEverySubstep,
		PxReal lengthScale,
		PxU32& ioSlotCursor);

	void solveVelIterTGS(
		PxTGSSolverBodyVel* solverVels,
		const PxTGSSolverBodyTxInertia* solverTxInertias,
		PxReal stepDt);

	void solveVelIterTGSParallel(
		PxTGSSolverBodyVel* solverVels,
		const PxTGSSolverBodyTxInertia* solverTxInertias,
		PxReal stepDt,
		PxU32& ioSlotCursor);

	// --- PGS Iteration Interface ---
	void prepareFramePGS(
		const PxSolverBody* solverBodyPoolBase,
		const PxSolverBodyData* solverBodyDataPool,
		PxReal dt,
		PxU32 posIters,
		PxU32 velIters,
		PxReal lengthScale,
		AvbdEmbeddedHistoryCache* historyCache);

	void solvePositionIterPGS(
		PxSolverBody* solverBodyPoolBase,
		const PxSolverBodyData* solverBodyDataPool,
		PxReal dt,
		PxU32 iterIdx,
		PxU32 posIters,
		PxReal lengthScale);

	void solvePositionIterPGSParallel(
		PxSolverBody* solverBodyPoolBase,
		const PxSolverBodyData* solverBodyDataPool,
		PxReal dt,
		PxU32 iterIdx,
		PxU32 posIters,
		PxReal lengthScale,
		PxU32& ioSlotCursor);

	void snapshotPostPosVelPGS(
		const PxSolverBody* solverBodyPoolBase,
		const PxSolverBodyData* solverBodyDataPool);

	void solveVelIterPGS(
		PxSolverBody* solverBodyPoolBase,
		const PxSolverBodyData* solverBodyDataPool,
		PxReal dt);

	void solveVelIterPGSParallel(
		PxSolverBody* solverBodyPoolBase,
		const PxSolverBodyData* solverBodyDataPool,
		PxReal dt,
		PxU32& ioSlotCursor);

	// --- Shared Writeback & History Persistence ---
	void writebackAndSaveHistory(
		Cm::PinnableArray<ConstraintWriteback>& writebackPool,
		PxReal totalDt,
		AvbdEmbeddedHistoryCache* historyCache);

private:
	enum RowFlags : PxU8
	{
		eROW_INACTIVE = 1u << 0,
		eROW_UNILATERAL = 1u << 1,
		eROW_DRIVE = 1u << 2,
		eROW_POINT_LOCK = 1u << 3,
		eROW_OUTPUT_FORCE = 1u << 4,
		eROW_ACCEL_DRIVE = 1u << 5,
		eROW_FINITE_SPRING = 1u << 6,
		eROW_UNILATERAL_UPPER = 1u << 7
	};

	struct PendingJoint
	{
		const Constraint* constraint;
		PxU32 solverIdxA;
		PxU32 solverIdxB;
	};

	struct EmbedBody
	{
		PxU32 solverIdx;
		const PxsBodyCore* core;
		PxReal invMass;
		PxVec3 invInertia;
		PxVec3 bodyInertia;
		PxU16 lockFlags;
		PxU8 isDynamic;
		PxU8 isKinematic;
		PxTransform frameStartPose;
		PxVec3 kinLinVel;
		PxVec3 kinAngVel;
		PxMat33 sqrtInertia0;
		PxMat33 worldInertia0;
		// Live substep/iteration state
		PxVec3 pStart;
		PxQuat qStart;
		PxVec3 pHat;
		PxQuat qHat;
		PxVec3 p;
		PxQuat q;
		PxVec3 pLin;
		PxQuat qLin;
		// Cached deltas updated whenever (p,q) or (pLin,qLin)/(pStart,qStart) change.
		PxVec3 dpLin;
		PxVec3 dAngLin;
		PxVec3 dpStart;
		PxVec3 dAngStart;
		PxQuat qErrLin;
		PxU8 linIdentical;
		PxReal massInvH2;
		PxMat33 inertiaWorldInvH2;
		// PGS incremental tracking
		PxVec3 prevAvbdDv;
		PxVec3 prevAvbdDw;
		PxVec3 postPosLinVel;
		PxVec3 postPosAngVel;
	};

	struct EmbedRow
	{
		// First 64 bytes: hot bilateral primal + dual working set (1 cache line).
		PxVec3 jLinA;
		PxReal CLin;
		PxVec3 jAngA;
		PxReal lambda;
		PxVec3 jLinB;
		PxReal rho;
		PxVec3 jAngB;
		PxReal cachedInvMobility;
		// Cold / bounded / drive / writeback fields.
		PxReal C0;
		PxReal minLambda;
		PxReal maxLambda;
		PxReal origMinLambda;
		PxReal origMaxLambda;
		PxReal driveBaseForce;
		PxReal driveStiffness;
		PxReal driveDampingOverDt;
		PxReal driveVelocityTarget;
		PxReal startC0;
		PxReal accumLambda;
		PxReal prevDriveForce;
		PxReal substep0Lambda;
		PxU8 flags;
		PxU8 startC0Valid;
	};

	struct EmbedJoint
	{
		const Constraint* constraint;
		PxU32 bodyA; // index in mBodies or PX_MAX_U32 for static world
		PxU32 bodyB; // index in mBodies or PX_MAX_U32 for static world
		PxTransform staticPoseA;
		PxTransform staticPoseB;
		PxReal invMassScale[4]; // lin0, ang0, lin1, ang1
		PxVec3 body0WorldOffset;
		PxVec3 armWorldA;
		PxVec3 armWorldB;
		PxVec3 pointLocalA;
		PxVec3 pointLocalB;
		PxU8 pointLock;
		PxU8 isPureSpherical;
		PxU8 pointInitialized;
		PxU8 pointOutputForce;
		PxU8 allBilateralUnit;
		PxReal pointMinLambda[3];
		PxReal pointMaxLambda[3];
		PxU32 rowStart;
		PxU32 rowCapacity;
		PxU32 nbRows;
		PxU32 substep0NbRows;
		PxVec3 accumLinImpulse;
		PxVec3 accumAngImpulse;
		bool isPgsMode;
	};

	// Cache-line-isolated work-completion progress slot for deadlock-free
	// cooperative parallel execution across already-awake TGS/PGS workers.
	struct CoopSlot
	{
		PxI32 cursor;
		PxI32 done;
		PxI32 flag;
		PxI32 maxBits;
		PxI32 pad[12];
	};

	struct SavedRowState
	{
		PxReal C0, CLin, lambda, rho, minLambda, maxLambda, driveK, driveBaseForce, cachedInvMobility;
		PxU8 flags;
	};

	static void syncBodyCachedDeltas(EmbedBody& b);
	static void atomicMaxFloat(PxI32* dstBits, PxReal val);
	static PxReal loadAtomicMaxFloat(const PxI32* srcBits);

	PxU32 findOrAddBody(PxU32 solverIdx, const PxsBodyCore* core, const PxTransform& frameStartPose,
		PxReal invMass, const PxVec3& invInertia, PxU16 lockFlags, bool isDynamic, bool isKinematic,
		const PxVec3& kinLinVel, const PxVec3& kinAngVel);
	void buildIncidenceAndColoring(PxU32 posIters, PxU32 velIters, bool isPgs);
	void loadHistory(AvbdEmbeddedHistoryCache* historyCache);
	PxTransform getJointBodyPose(PxU32 bodyIdx, const PxTransform& staticPose) const;
	void refreshJoint(PxU32 jointIdx, PxReal h, PxReal totalDt, bool beginSubstep,
		bool bodyADirty = true, bool bodyBDirty = true);
	PxReal evalRowC(const EmbedJoint& jnt, PxU32 r, const PxVec3* candPos, const PxQuat* candQuat, PxU32 candBody) const;
	PxReal evalRowCFastCand(const EmbedJoint& jnt, PxU32 r, PxU32 candBody,
		const PxVec3& candP, const PxQuat& candQ,
		const PxVec3& candDpLin, const PxVec3& candDAngLin,
		const PxVec3& candDpStart, const PxVec3& candDAngStart) const;
	PxReal computeHardRowPenalty(const EmbedRow& row, PxReal invH2, PxReal* dualStepOut) const;
	PxReal computeDriveRowPenalty(const EmbedRow& row) const;
	double evalBodyEnergy(PxU32 bi, const PxVec3& candP, const PxQuat& candQ, PxReal invH2) const;
	PxReal solveBodyPrimal(PxU32 bi, PxReal invH2, PxReal lengthScaleSq);
	PxReal updateJointDual(PxU32 jointIdx, PxReal invH2, PxReal beta);
	PxReal updateDuals(PxReal h, PxReal totalDt, PxReal lengthScale);
	bool runVelProjectionSweeps(PxReal h, PxU32 nbSweeps);
	void runVelProjectionSweepsParallel(PxReal h, PxU32 nbSweeps, PxU32& ioSlotCursor, bool& outModified);

	PxReal maxJointResidual() const;

	PxArray<PendingJoint> mPendingJoints;
	PxArray<EmbedBody> mBodies;
	PxArray<EmbedJoint> mJoints;
	PxArray<EmbedRow> mRows;
	PxArray<PxU32> mBodyJointOffsets;
	PxArray<PxU32> mBodyJointIndices;
	PxArray<PxU32> mIncidenceCursor;
	PxArray<PxU32> mCompParent;
	PxArray<PxU32> mCompBodies;
	PxArray<PxU32> mCompJoints;
	PxArray<PxU8> mCompMultiDof;
	PxArray<PxU32> mColorOffsets;
	PxArray<PxU32> mColoredBodies;
	PxArray<PxU32> mColorTmp;
	PxArray<PxU32> mColorCounts;
	PxArray<PxU8> mBodyDirty;
	PxArray<CoopSlot> mCoopSlots;
	PxArray<SavedRowState> mSavedRowsScratch;
	PxArray<PxVec3> mSavedPScratch;
	PxArray<PxQuat> mSavedQScratch;
	PxHashMap<PxU32, PxU32> mSolverIdxToLocal;
	PxU32 mSweepsPerSubstep;
	PxU32 mSweepsSubstep0;
	PxU32 mDynBodyCount;
	PxU32 mParallelWorkerSuggestion;
	bool mAllPointLock;
	bool mSubstep0Captured;
	bool mHasFiniteSpring;
	bool mHasClosedLoopMultiDofComp;
};

} // namespace Dy
} // namespace physx

#endif
