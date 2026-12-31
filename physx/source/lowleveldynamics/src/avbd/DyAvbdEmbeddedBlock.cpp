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

#include "avbd/DyAvbdEmbeddedBlock.h"
#include "avbd/DyAvbdRigidMetric.h"
#include "avbd/DyAvbdJointMath.h"
#include "DyConstraint.h"
#include "DyConstraintPrep.h"
#include "DyTGS.h"
#include "PxsRigidBody.h"
#include "CmUtils.h"
#include "solver/PxSolverDefs.h"
#include "PxConstraint.h"
#include "PxConstraintDesc.h"
#include "foundation/PxAtomic.h"
#include "foundation/PxBitUtils.h"
#include "foundation/PxMath.h"
#include "foundation/PxMemory.h"
#include "foundation/PxThread.h"
#include "foundation/PxUnionCast.h"
#include <cmath>
#if PX_X64
#include <emmintrin.h>
#endif

namespace physx
{
namespace Dy
{

namespace
{
static const PxReal AVBD_EMBED_RHO_INIT = 1.0e3f;
static const PxReal AVBD_EMBED_RHO_MAX = 1.0e10f;
static const PxReal AVBD_EMBED_GAMMA = 0.99f;
static const PxReal AVBD_EMBED_BETA = 10000.0f;
static const PxReal AVBD_EMBED_BETA_PGS = 3500.0f;
static const PxReal AVBD_EMBED_BETA_ANG_SCALE = 0.1f;
static const PxReal AVBD_EMBED_BETA_ANG_SCALE_PGS = 0.25f;
static const PxReal AVBD_EMBED_MAX_ROT_STEP = 0.5f;
static const PxReal AVBD_EMBED_MAX_LIN_STEP = 0.5f;
static const double AVBD_EMBED_LDLT_REG = 1.0e-9;

PX_FORCE_INLINE void embedCpuPause()
{
#if PX_X64
	_mm_pause();
#elif PX_A64 && (PX_GCC_FAMILY || PX_CLANG)
	__asm__ __volatile__("yield");
#endif
}

PX_FORCE_INLINE void waitForCoopDone(volatile PxI32* donePtr, PxI32 target)
{
	if (*donePtr >= target)
		return;
	PxU32 count = 30000u;
	for (;;)
	{
		while (*donePtr < target)
		{
			if (--count == 0u)
				break;
			embedCpuPause();
		}
		if (*donePtr >= target)
			return;
		PxThread::yield();
		count = 10000u;
	}
}

PX_FORCE_INLINE PxQuat integrateQuatExact(const PxQuat& q0, const PxVec3& omega, PxReal dt)
{
	const PxReal w2 = omega.magnitudeSquared();
	if (w2 <= 0.0f || dt == 0.0f)
		return q0;
	const PxReal w = PxSqrt(w2);
	const PxReal halfAngle = 0.5f * dt * w;
	PxReal s, c;
	PxSinCos(halfAngle, s, c);
	const PxVec3 pqr = omega * (s / w);
	const PxQuat qv(pqr.x, pqr.y, pqr.z, 0.0f);
	PxQuat out = qv * q0 + q0 * c;
	out.normalize();
	return out;
}

PX_FORCE_INLINE PxMat33 computeWorldInertiaFromBody(const PxVec3& bodyI, const PxQuat& q)
{
	const PxMat33 rot(q);
	PxMat33 worldI;
	Cm::transformInertiaTensor(bodyI, rot, worldI);
	return worldI;
}

PX_FORCE_INLINE PxMat33 computeWorldInertiaFromInv(const PxVec3& invInertia, const PxQuat& q)
{
	const PxVec3 bodyI(
		invInertia.x > 0.0f ? (1.0f / invInertia.x) : 0.0f,
		invInertia.y > 0.0f ? (1.0f / invInertia.y) : 0.0f,
		invInertia.z > 0.0f ? (1.0f / invInertia.z) : 0.0f);
	return computeWorldInertiaFromBody(bodyI, q);
}

PX_FORCE_INLINE PxMat33 computeWorldSqrtInertiaFromInv(const PxVec3& invInertia, const PxQuat& q)
{
	const PxVec3 sqrtInv(
		invInertia.x > 0.0f ? PxSqrt(invInertia.x) : 0.0f,
		invInertia.y > 0.0f ? PxSqrt(invInertia.y) : 0.0f,
		invInertia.z > 0.0f ? PxSqrt(invInertia.z) : 0.0f);
	const PxVec3 sqrtBodyI(
		sqrtInv.x > 0.0f ? (1.0f / sqrtInv.x) : 0.0f,
		sqrtInv.y > 0.0f ? (1.0f / sqrtInv.y) : 0.0f,
		sqrtInv.z > 0.0f ? (1.0f / sqrtInv.z) : 0.0f);
	const PxMat33 rot(q);
	PxMat33 sqrtI;
	Cm::transformInertiaTensor(sqrtBodyI, rot, sqrtI);
	return sqrtI;
}

static_assert(PxRigidDynamicLockFlag::eLOCK_LINEAR_X == (1u << 0) &&
	PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z == (1u << 5),
	"avbdApplyLockFlagsToVel bit layout must match PxRigidDynamicLockFlag");

PX_FORCE_INLINE double boundedRowEnergyDouble(double C, double penalty, double lambda, double lower, double upper)
{
	return avbdBoundedRowEnergyT<double>(C, penalty, lambda, lower, upper);
}

PX_FORCE_INLINE bool solveCholesky6Double(double H[6][6], const double rhsIn[6], PxU16 lockFlags, double xOut[6])
{
	return avbdSolveCholesky6Double(H, rhsIn, lockFlags, AVBD_EMBED_LDLT_REG, xOut);
}

PX_FORCE_INLINE void applyLockFlagsToVel(PxU16 lockFlags, PxVec3& lin, PxVec3& ang)
{
	avbdApplyLockFlagsToVel(lockFlags, lin, ang);
}

PX_FORCE_INLINE void addOuterUpper6Double(
	double H[6][6],
	double j0, double j1, double j2, double j3, double j4, double j5,
	double s0, double s1, double s2, double s3, double s4, double s5)
{
#if PX_X64
	const __m128d vj01 = _mm_set_pd(j1, j0);
	const __m128d vj23 = _mm_set_pd(j3, j2);
	const __m128d vj45 = _mm_set_pd(j5, j4);
	const __m128d vs0 = _mm_set1_pd(s0);
	_mm_storeu_pd(&H[0][0], _mm_add_pd(_mm_loadu_pd(&H[0][0]), _mm_mul_pd(vs0, vj01)));
	_mm_storeu_pd(&H[0][2], _mm_add_pd(_mm_loadu_pd(&H[0][2]), _mm_mul_pd(vs0, vj23)));
	_mm_storeu_pd(&H[0][4], _mm_add_pd(_mm_loadu_pd(&H[0][4]), _mm_mul_pd(vs0, vj45)));
	const __m128d vs1 = _mm_set1_pd(s1);
	H[1][1] += s1 * j1;
	_mm_storeu_pd(&H[1][2], _mm_add_pd(_mm_loadu_pd(&H[1][2]), _mm_mul_pd(vs1, vj23)));
	_mm_storeu_pd(&H[1][4], _mm_add_pd(_mm_loadu_pd(&H[1][4]), _mm_mul_pd(vs1, vj45)));
	const __m128d vs2 = _mm_set1_pd(s2);
	_mm_storeu_pd(&H[2][2], _mm_add_pd(_mm_loadu_pd(&H[2][2]), _mm_mul_pd(vs2, vj23)));
	_mm_storeu_pd(&H[2][4], _mm_add_pd(_mm_loadu_pd(&H[2][4]), _mm_mul_pd(vs2, vj45)));
	const __m128d vs3 = _mm_set1_pd(s3);
	H[3][3] += s3 * j3;
	_mm_storeu_pd(&H[3][4], _mm_add_pd(_mm_loadu_pd(&H[3][4]), _mm_mul_pd(vs3, vj45)));
	const __m128d vs4 = _mm_set1_pd(s4);
	_mm_storeu_pd(&H[4][4], _mm_add_pd(_mm_loadu_pd(&H[4][4]), _mm_mul_pd(vs4, vj45)));
	H[5][5] += s5 * j5;
#else
	H[0][0] += s0 * j0; H[0][1] += s0 * j1; H[0][2] += s0 * j2; H[0][3] += s0 * j3; H[0][4] += s0 * j4; H[0][5] += s0 * j5;
	H[1][1] += s1 * j1; H[1][2] += s1 * j2; H[1][3] += s1 * j3; H[1][4] += s1 * j4; H[1][5] += s1 * j5;
	H[2][2] += s2 * j2; H[2][3] += s2 * j3; H[2][4] += s2 * j4; H[2][5] += s2 * j5;
	H[3][3] += s3 * j3; H[3][4] += s3 * j4; H[3][5] += s3 * j5;
	H[4][4] += s4 * j4; H[4][5] += s4 * j5;
	H[5][5] += s5 * j5;
#endif
}

} // anonymous namespace

AvbdEmbeddedHistoryCache::AvbdEmbeddedHistoryCache()
{
}

AvbdEmbeddedHistoryCache::~AvbdEmbeddedHistoryCache()
{
}

void AvbdEmbeddedHistoryCache::invalidateConstraint(const Constraint* constraint)
{
	if (!constraint)
		return;
	Shard& shard = mShards[shardOf(constraint)];
	PxMutex::ScopedLock lock(shard.mutex);
	shard.entries.erase(constraint);
}

void AvbdEmbeddedHistoryCache::clear()
{
	for (PxU32 i = 0; i < NB_SHARDS; ++i)
	{
		PxMutex::ScopedLock lock(mShards[i].mutex);
		mShards[i].entries.clear();
	}
}

bool AvbdEmbeddedHistoryCache::find(const Constraint* constraint, AvbdEmbeddedJointHistory& outHist)
{
	if (!constraint)
		return false;
	Shard& shard = mShards[shardOf(constraint)];
	PxMutex::ScopedLock lock(shard.mutex);
	const auto* found = shard.entries.find(constraint);
	if (!found)
		return false;
	outHist = found->second;
	return true;
}

void AvbdEmbeddedHistoryCache::store(const Constraint* constraint, const AvbdEmbeddedJointHistory& hist)
{
	if (!constraint)
		return;
	Shard& shard = mShards[shardOf(constraint)];
	PxMutex::ScopedLock lock(shard.mutex);
	shard.entries[constraint] = hist;
}

AvbdEmbeddedIslandBlock::AvbdEmbeddedIslandBlock() :
	mSweepsPerSubstep(16u),
	mSweepsSubstep0(24u),
	mDynBodyCount(0u),
	mParallelWorkerSuggestion(1u),
	mAllPointLock(false),
	mSubstep0Captured(false),
	mHasFiniteSpring(false),
	mHasClosedLoopMultiDofComp(false)
{
}

AvbdEmbeddedIslandBlock::~AvbdEmbeddedIslandBlock()
{
}

void AvbdEmbeddedIslandBlock::reset()
{
	mPendingJoints.forceSize_Unsafe(0);
	mBodies.forceSize_Unsafe(0);
	mJoints.forceSize_Unsafe(0);
	mRows.forceSize_Unsafe(0);
	mBodyJointOffsets.forceSize_Unsafe(0);
	mBodyJointIndices.forceSize_Unsafe(0);
	mColorOffsets.forceSize_Unsafe(0);
	mColoredBodies.forceSize_Unsafe(0);
	mSolverIdxToLocal.clear();
	mSweepsPerSubstep = 16u;
	mSweepsSubstep0 = 24u;
	mDynBodyCount = 0u;
	mParallelWorkerSuggestion = 1u;
	mAllPointLock = false;
	mSubstep0Captured = false;
	mHasFiniteSpring = false;
	mHasClosedLoopMultiDofComp = false;
}

void AvbdEmbeddedIslandBlock::addPendingJoint(const Constraint* constraint, PxU32 solverIdxA, PxU32 solverIdxB)
{
	PendingJoint pj;
	pj.constraint = constraint;
	pj.solverIdxA = solverIdxA;
	pj.solverIdxB = solverIdxB;
	mPendingJoints.pushBack(pj);
}

void AvbdEmbeddedIslandBlock::atomicMaxFloat(PxI32* dstBits, PxReal val)
{
	if (!(val > 0.0f))
		return;
	const PxI32 newBits = PxUnionCast<PxI32, PxReal>(val);
	PxI32 cur = *dstBits;
	while (newBits > cur)
	{
		const PxI32 prev = PxAtomicCompareExchange(dstBits, newBits, cur);
		if (prev == cur)
			return;
		cur = prev;
	}
}

PxReal AvbdEmbeddedIslandBlock::loadAtomicMaxFloat(const PxI32* srcBits)
{
	return PxUnionCast<PxReal, PxI32>(*srcBits);
}

PxU32 AvbdEmbeddedIslandBlock::findOrAddBody(
	PxU32 solverIdx, const PxsBodyCore* core, const PxTransform& frameStartPose,
	PxReal invMass, const PxVec3& invInertia, PxU16 lockFlags, bool isDynamic, bool isKinematic,
	const PxVec3& kinLinVel, const PxVec3& kinAngVel)
{
	if (solverIdx == 0u || !core)
		return PX_MAX_U32;
	if (const auto* found = mSolverIdxToLocal.find(solverIdx))
		return found->second;

	const PxU32 idx = mBodies.size();
	EmbedBody& b = *mBodies.insert();
	PxMemZero(&b, sizeof(b));
	b.solverIdx = solverIdx;
	b.core = core;
	b.invMass = isDynamic ? invMass : 0.0f;
	b.invInertia = isDynamic ? invInertia : PxVec3(0.0f);
	b.bodyInertia = isDynamic ? PxVec3(
		invInertia.x > 0.0f ? (1.0f / invInertia.x) : 0.0f,
		invInertia.y > 0.0f ? (1.0f / invInertia.y) : 0.0f,
		invInertia.z > 0.0f ? (1.0f / invInertia.z) : 0.0f) : PxVec3(0.0f);
	b.lockFlags = lockFlags;
	b.isDynamic = PxU8(isDynamic ? 1u : 0u);
	b.isKinematic = PxU8(isKinematic ? 1u : 0u);
	b.frameStartPose = frameStartPose;
	b.kinLinVel = kinLinVel;
	b.kinAngVel = kinAngVel;
	b.sqrtInertia0 = isDynamic ? computeWorldSqrtInertiaFromInv(invInertia, frameStartPose.q) : PxMat33(PxZero);
	b.worldInertia0 = isDynamic ? computeWorldInertiaFromInv(invInertia, frameStartPose.q) : PxMat33(PxZero);
	b.pStart = frameStartPose.p;
	b.qStart = frameStartPose.q;
	b.pHat = frameStartPose.p;
	b.qHat = frameStartPose.q;
	b.p = frameStartPose.p;
	b.q = frameStartPose.q;
	b.pLin = frameStartPose.p;
	b.qLin = frameStartPose.q;
	syncBodyCachedDeltas(b);
	mSolverIdxToLocal.insert(solverIdx, idx);
	return idx;
}

void AvbdEmbeddedIslandBlock::syncBodyCachedDeltas(EmbedBody& b)
{
	b.dpLin = b.p - b.pLin;
	b.dpStart = b.p - b.pStart;
	if (b.q == b.qLin || b.q == -b.qLin)
	{
		b.linIdentical = 1u;
		b.qErrLin = PxQuat(0.0f, 0.0f, 0.0f, 1.0f);
		b.dAngLin = PxVec3(0.0f);
	}
	else
	{
		b.linIdentical = 0u;
		PxQuat err = b.q * b.qLin.getConjugate();
		if (err.w < 0.0f)
			err = -err;
		b.qErrLin = err;
		b.dAngLin = PxVec3(err.x * 2.0f, err.y * 2.0f, err.z * 2.0f);
	}
	b.dAngStart = (b.q == b.qStart || b.q == -b.qStart)
		? PxVec3(0.0f)
		: avbdQuatDeltaApply(b.qStart, b.q);
}

void AvbdEmbeddedIslandBlock::buildIncidenceAndColoring(PxU32 posIters, PxU32 velIters, bool isPgs)
{
	const PxU32 nbBodies = mBodies.size();
	const PxU32 nbJoints = mJoints.size();
	mBodyJointOffsets.resizeUninitialized(nbBodies + 1u);
	PxMemZero(mBodyJointOffsets.begin(), (nbBodies + 1u) * sizeof(PxU32));
	mDynBodyCount = 0u;
	for (PxU32 i = 0; i < nbBodies; ++i)
		if (mBodies[i].isDynamic)
			++mDynBodyCount;

	for (PxU32 j = 0; j < nbJoints; ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		if (jnt.bodyA < nbBodies && mBodies[jnt.bodyA].isDynamic)
			mBodyJointOffsets[jnt.bodyA + 1u]++;
		if (jnt.bodyB < nbBodies && mBodies[jnt.bodyB].isDynamic && jnt.bodyB != jnt.bodyA)
			mBodyJointOffsets[jnt.bodyB + 1u]++;
	}
	for (PxU32 i = 0; i < nbBodies; ++i)
		mBodyJointOffsets[i + 1u] += mBodyJointOffsets[i];

	mBodyJointIndices.resizeUninitialized(mBodyJointOffsets[nbBodies]);
	mIncidenceCursor.resizeUninitialized(nbBodies);
	for (PxU32 i = 0; i < nbBodies; ++i)
		mIncidenceCursor[i] = mBodyJointOffsets[i];

	for (PxU32 j = 0; j < nbJoints; ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		if (jnt.bodyA < nbBodies && mBodies[jnt.bodyA].isDynamic)
			mBodyJointIndices[mIncidenceCursor[jnt.bodyA]++] = j;
		if (jnt.bodyB < nbBodies && mBodies[jnt.bodyB].isDynamic && jnt.bodyB != jnt.bodyA)
			mBodyJointIndices[mIncidenceCursor[jnt.bodyB]++] = j;
	}

	mBodyDirty.resizeUninitialized(nbBodies);
	if (nbBodies)
		PxMemZero(mBodyDirty.begin(), nbBodies);

	// Build connected components across dynamic bodies so per-component sweep
	// budgets distinguish true giant closed-loop mechanisms from batched small vehicles.
	mCompParent.resizeUninitialized(nbBodies);
	for (PxU32 i = 0; i < nbBodies; ++i)
		mCompParent[i] = i;
	const auto findRoot = [&](PxU32 x) -> PxU32
	{
		while (mCompParent[x] != x)
		{
			mCompParent[x] = mCompParent[mCompParent[x]];
			x = mCompParent[x];
		}
		return x;
	};
	for (PxU32 j = 0; j < nbJoints; ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		if (jnt.bodyA < nbBodies && jnt.bodyB < nbBodies &&
			mBodies[jnt.bodyA].isDynamic && mBodies[jnt.bodyB].isDynamic)
		{
			const PxU32 ra = findRoot(jnt.bodyA);
			const PxU32 rb = findRoot(jnt.bodyB);
			if (ra != rb)
			{
				if (ra < rb) mCompParent[rb] = ra;
				else mCompParent[ra] = rb;
			}
		}
	}
	for (PxU32 i = 0; i < nbBodies; ++i)
		if (mBodies[i].isDynamic)
			mCompParent[i] = findRoot(i);

	// Measure largest single connected dynamic component. Only genuinely large single
	// connected contraptions (>= 24 dynamic bodies) benefit from intra-island worker
	// coloring; batched small vehicles/chains already saturate cores via inter-island tasks.
	mCompBodies.resizeUninitialized(nbBodies);
	if (nbBodies)
		PxMemZero(mCompBodies.begin(), nbBodies * sizeof(PxU32));
	PxU32 maxCompBodies = 0u;
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		if (mBodies[i].isDynamic)
		{
			const PxU32 sz = ++mCompBodies[mCompParent[i]];
			if (sz > maxCompBodies)
				maxCompBodies = sz;
		}
	}

	// Build greedy graph coloring for cooperative intra-island parallelism ONLY when
	// a single connected component is large enough to need intra-island scaling.
	mColorOffsets.forceSize_Unsafe(0);
	mColoredBodies.forceSize_Unsafe(0);
	mParallelWorkerSuggestion = 1u;
	if (maxCompBodies >= 24u)
	{
		mColorTmp.resizeUninitialized(nbBodies);
		PxMemSet(mColorTmp.begin(), 0xff, nbBodies * sizeof(PxU32));
		PxU32 nbColors = 0u;
		for (PxU32 i = 0; i < nbBodies; ++i)
		{
			if (!mBodies[i].isDynamic)
				continue;
			PxU64 usedMask = 0ull;
			const PxU32 jStart = mBodyJointOffsets[i];
			const PxU32 jEnd = mBodyJointOffsets[i + 1u];
			for (PxU32 s = jStart; s < jEnd; ++s)
			{
				const EmbedJoint& jnt = mJoints[mBodyJointIndices[s]];
				const PxU32 other = (jnt.bodyA == i) ? jnt.bodyB : jnt.bodyA;
				if (other < nbBodies && mColorTmp[other] < 64u)
					usedMask |= (1ull << mColorTmp[other]);
			}
			PxU32 c = 0u;
			if (~usedMask != 0ull)
			{
				const PxU32 lo = PxU32(usedMask);
				c = (~lo != 0u) ? PxLowestSetBit(~lo) : (32u + PxLowestSetBit(~PxU32(usedMask >> 32)));
			}
			else
			{
				c = 64u;
				for (bool conflict = true; conflict; ++c)
				{
					conflict = false;
					for (PxU32 s = jStart; s < jEnd; ++s)
					{
						const EmbedJoint& jnt = mJoints[mBodyJointIndices[s]];
						const PxU32 other = (jnt.bodyA == i) ? jnt.bodyB : jnt.bodyA;
						if (other < nbBodies && mColorTmp[other] == c)
						{
							conflict = true;
							break;
						}
					}
					if (!conflict)
						break;
				}
			}
			mColorTmp[i] = c;
			if (c + 1u > nbColors)
				nbColors = c + 1u;
		}
		if (nbColors > 0u)
		{
			mColorOffsets.resizeUninitialized(nbColors + 1u);
			PxMemZero(mColorOffsets.begin(), (nbColors + 1u) * sizeof(PxU32));
			for (PxU32 i = 0; i < nbBodies; ++i)
				if (mBodies[i].isDynamic)
					mColorOffsets[mColorTmp[i] + 1u]++;
			PxU32 maxWidth = 0u;
			for (PxU32 c = 0; c < nbColors; ++c)
			{
				maxWidth = PxMax(maxWidth, mColorOffsets[c + 1u]);
				mColorOffsets[c + 1u] += mColorOffsets[c];
			}
			mColorCounts.resizeUninitialized(nbColors);
			for (PxU32 c = 0; c < nbColors; ++c)
				mColorCounts[c] = mColorOffsets[c];
			mColoredBodies.resizeUninitialized(mDynBodyCount);
			for (PxU32 i = 0; i < nbBodies; ++i)
				if (mBodies[i].isDynamic)
					mColoredBodies[mColorCounts[mColorTmp[i]]++] = i;

			if (maxWidth >= 8u)
			{
				mParallelWorkerSuggestion = PxClamp(maxWidth / 4u, 2u, 8u);
				// Pre-size monotonic cooperative work slots for the entire frame so
				// parallel execution never resets slots or reallocates under concurrency.
				const PxU32 maxSweeps = isPgs ? 48u : 24u;
				const PxU32 perPos = 8u + maxSweeps * (2u * nbColors + 4u);
				const PxU32 perVel = 6u + 4u * (nbColors + 2u);
				const PxU32 totalSlots = PxMax(posIters, 1u) * perPos + PxMax(velIters, 1u) * perVel + 32u;
				mCoopSlots.resizeUninitialized(totalSlots);
				PxMemZero(mCoopSlots.begin(), size_t(totalSlots) * sizeof(CoopSlot));
			}
		}
	}
}

void AvbdEmbeddedIslandBlock::loadHistory(AvbdEmbeddedHistoryCache* historyCache)
{
	if (!historyCache || mJoints.empty())
		return;
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		AvbdEmbeddedJointHistory hist;
		if (!historyCache->find(jnt.constraint, hist))
			continue;
		if (hist.bodyCore0 != jnt.constraint->bodyCore0 || hist.bodyCore1 != jnt.constraint->bodyCore1)
			continue;
		const PxU32 nb = PxMin(hist.nbRows, jnt.rowCapacity);
		jnt.nbRows = nb;
		jnt.pointLocalA = hist.pointLocalA;
		jnt.pointLocalB = hist.pointLocalB;
		jnt.pointLock = hist.pointLock;
		jnt.pointInitialized = hist.pointInitialized;
		EmbedRow* rows = mRows.begin() + jnt.rowStart;
		// Do not warm-start hard-row lambda across frames without C0 stabilization
		// (avoids integral-windup energy pumping under high mass ratios in both TGS and PGS);
		// keep rho warm-started with gamma decay.
		for (PxU32 r = 0; r < nb; ++r)
		{
			rows[r].lambda = 0.0f;
			rows[r].rho = PxClamp(hist.rho[r] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
		}
	}
}

PxTransform AvbdEmbeddedIslandBlock::getJointBodyPose(PxU32 bodyIdx, const PxTransform& staticPose) const
{
	if (bodyIdx < mBodies.size())
		return PxTransform(mBodies[bodyIdx].p, mBodies[bodyIdx].q);
	return staticPose;
}

void AvbdEmbeddedIslandBlock::refreshJoint(PxU32 jointIdx, PxReal h, PxReal totalDt, bool beginSubstep,
	bool bodyADirty, bool bodyBDirty)
{
	EmbedJoint& jnt = mJoints[jointIdx];
	const Constraint& c = *jnt.constraint;
	if (!c.solverPrep)
	{
		jnt.nbRows = 0u;
		return;
	}

	const PxU32 nbBodies = mBodies.size();
	EmbedRow* jointRows = mRows.begin() + jnt.rowStart;

	// Zero-solverPrep fast refresh for pure 3-axis point locks (pure spherical / ball-socket networks).
	if (!beginSubstep && jnt.pointLock && jnt.pointInitialized && jnt.nbRows == 3u)
	{
		PxVec3 rWA(0.0f), rWB(0.0f);
		PxVec3 anchorAWorld = jnt.pointLocalA;
		PxVec3 anchorBWorld = jnt.pointLocalB;
		const bool hasA = jnt.bodyA < nbBodies;
		const bool hasB = jnt.bodyB < nbBodies;
		if (hasA)
		{
			rWA = mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
			anchorAWorld = mBodies[jnt.bodyA].p + rWA;
		}
		if (hasB)
		{
			rWB = mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
			anchorBWorld = mBodies[jnt.bodyB].p + rWB;
		}
		jnt.armWorldA = rWA;
		jnt.armWorldB = rWB;
		const PxVec3 diff = anchorAWorld - anchorBWorld;
		for (PxU32 r = 0; r < 3u; ++r)
		{
			EmbedRow& dst = jointRows[r];
			const PxVec3 axis = (r == 0u) ? PxVec3(1.0f, 0.0f, 0.0f)
				: ((r == 1u) ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
			dst.jAngA = hasA ? rWA.cross(axis) : PxVec3(0.0f);
			dst.jAngB = hasB ? rWB.cross(-axis) : PxVec3(0.0f);
			dst.C0 = diff[r];
			PxReal adjCLin = diff[r];
			if (hasA && !bodyADirty)
			{
				const EmbedBody& a = mBodies[jnt.bodyA];
				adjCLin -= dst.jLinA.dot(a.dpLin) + dst.jAngA.dot(a.dAngLin);
			}
			if (hasB && !bodyBDirty)
			{
				const EmbedBody& b = mBodies[jnt.bodyB];
				adjCLin -= dst.jLinB.dot(b.dpLin) + dst.jAngB.dot(b.dAngLin);
			}
			dst.CLin = adjCLin;
			PxReal mobility = 0.0f;
			if (hasA && mBodies[jnt.bodyA].isDynamic)
			{
				const EmbedBody& b = mBodies[jnt.bodyA];
				mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
					dst.jLinA, dst.jAngA, jnt.invMassScale[0], jnt.invMassScale[1]);
			}
			if (hasB && mBodies[jnt.bodyB].isDynamic)
			{
				const EmbedBody& b = mBodies[jnt.bodyB];
				mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
					dst.jLinB, dst.jAngB, jnt.invMassScale[2], jnt.invMassScale[3]);
			}
			dst.cachedInvMobility = (PxIsFinite(mobility) && mobility > 1.0e-12f) ? (1.0f / mobility) : 0.0f;
		}
		return;
	}

	const PxU32 oldNbRows = jnt.nbRows;
	EmbedRow oldRows[AVBD_EMBED_MAX_ROWS];
	PxReal oldSubstep0[AVBD_EMBED_MAX_ROWS];
	PxU8 oldUsed[AVBD_EMBED_MAX_ROWS];
	const PxU32 preserveSub0 = PxMin(jnt.substep0NbRows, jnt.rowCapacity);
	for (PxU32 r = 0; r < preserveSub0; ++r)
		oldSubstep0[r] = jointRows[r].substep0Lambda;
	for (PxU32 r = 0; r < oldNbRows; ++r)
	{
		oldRows[r] = jointRows[r];
		oldUsed[r] = 0u;
	}

	Px1DConstraint rows1d[MAX_CONSTRAINT_ROWS];
	setupConstraintRows(rows1d, MAX_CONSTRAINT_ROWS);
	PxConstraintInvMassScale massScale(1.0f, 1.0f, 1.0f, 1.0f);
	PxVec3p bodyAWorldOffset(0.0f);
	PxVec3p cAtW(0.0f), cBtW(0.0f);

	const PxTransform frameA = getJointBodyPose(jnt.bodyA, jnt.staticPoseA);
	const PxTransform frameB = getJointBodyPose(jnt.bodyB, jnt.staticPoseB);
	const bool extended = (c.flags & PxConstraintFlag::eENABLE_EXTENDED_LIMITS) != 0;
	const PxU32 rawRows = (*c.solverPrep)(rows1d, bodyAWorldOffset, MAX_CONSTRAINT_ROWS,
		massScale, c.constantBlock, frameA, frameB, extended, cAtW, cBtW);
	const PxU32 newNbRows = PxMin(rawRows, AVBD_EMBED_MAX_ROWS);

	// Grow row span only on serial path if a dynamic limit activates beyond initial capacity.
	if (newNbRows > jnt.rowCapacity)
	{
		PX_ASSERT(!canSolveParallel());
		const PxU32 newStart = mRows.size();
		mRows.resizeUninitialized(newStart + AVBD_EMBED_MAX_ROWS);
		jnt.rowStart = newStart;
		jnt.rowCapacity = AVBD_EMBED_MAX_ROWS;
		jointRows = mRows.begin() + newStart;
	}

	jnt.invMassScale[0] = massScale.linear0;
	jnt.invMassScale[1] = massScale.angular0;
	jnt.invMassScale[2] = massScale.linear1;
	jnt.invMassScale[3] = massScale.angular1;
	jnt.body0WorldOffset = bodyAWorldOffset;
	jnt.armWorldA = (jnt.bodyA < nbBodies) ? (PxVec3(cAtW) - frameA.p) : PxVec3(0.0f);
	jnt.armWorldB = (jnt.bodyB < nbBodies) ? (PxVec3(cBtW) - frameB.p) : PxVec3(0.0f);
	jnt.nbRows = newNbRows;

	bool finiteSprings = newNbRows > 0u;
	for (PxU32 r = 0; r < newNbRows; ++r)
	{
		finiteSprings &= (rows1d[r].flags & Px1DConstraintFlag::eSPRING) != 0 &&
			rows1d[r].mods.spring.stiffness > 0.0f &&
			rows1d[r].minImpulse < 0.0f && rows1d[r].maxImpulse > 0.0f;
	}
	if (beginSubstep && finiteSprings && !mHasFiniteSpring)
		mHasFiniteSpring = true;

	const bool candidatePointLock = avbdIsPointLock1DRows(rows1d, newNbRows);
	const bool pointLock = candidatePointLock && mAllPointLock;
	jnt.isPureSpherical = PxU8(candidatePointLock ? 1u : 0u);
	if (pointLock && !jnt.pointInitialized)
	{
		const PxVec3 errVec = rows1d[0].linear0 * rows1d[0].geometricError
			+ rows1d[1].linear0 * rows1d[1].geometricError
			+ rows1d[2].linear0 * rows1d[2].geometricError;
		const PxVec3 anchorAWorld = PxVec3(cAtW) - errVec;
		const PxVec3 anchorBWorld = PxVec3(cBtW);
		jnt.pointLocalA = jnt.bodyA < nbBodies
			? mBodies[jnt.bodyA].q.rotateInv(anchorAWorld - mBodies[jnt.bodyA].p)
			: anchorAWorld;
		jnt.pointLocalB = jnt.bodyB < nbBodies
			? mBodies[jnt.bodyB].q.rotateInv(anchorBWorld - mBodies[jnt.bodyB].p)
			: anchorBWorld;
		jnt.pointInitialized = 1u;
	}
	jnt.pointLock = PxU8(pointLock ? 1u : 0u);

	PxVec3 anchorAWorld = jnt.pointLocalA;
	PxVec3 anchorBWorld = jnt.pointLocalB;
	PxVec3 sphRWA(0.0f), sphRWB(0.0f);
	if (pointLock)
	{
		if (jnt.bodyA < nbBodies)
		{
			sphRWA = mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
			anchorAWorld = mBodies[jnt.bodyA].p + sphRWA;
		}
		if (jnt.bodyB < nbBodies)
		{
			sphRWB = mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
			anchorBWorld = mBodies[jnt.bodyB].p + sphRWB;
		}
	}

	const bool exactCountMatch = (newNbRows == oldNbRows);
	const bool hasA = jnt.bodyA < nbBodies;
	const bool hasB = jnt.bodyB < nbBodies;

	for (PxU32 r = 0; r < newNbRows; ++r)
	{
		const Px1DConstraint& row1d = rows1d[r];
		EmbedRow& dst = jointRows[r];
		PxMemZero(&dst, sizeof(dst));
		if (pointLock)
		{
			const PxVec3 axis = (r == 0u) ? PxVec3(1.0f, 0.0f, 0.0f)
				: ((r == 1u) ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
			dst.jLinA = axis;
			dst.jLinB = -axis;
			dst.jAngA = hasA ? sphRWA.cross(axis) : PxVec3(0.0f);
			dst.jAngB = hasB ? sphRWB.cross(-axis) : PxVec3(0.0f);
			dst.C0 = axis.dot(anchorAWorld - anchorBWorld);
			dst.CLin = dst.C0;
			dst.flags = eROW_POINT_LOCK;
		}
		else
		{
			dst.jLinA = row1d.linear0;
			dst.jAngA = row1d.angular0;
			dst.jLinB = -row1d.linear1;
			dst.jAngB = -row1d.angular1;
			dst.C0 = row1d.geometricError;
			dst.CLin = row1d.geometricError;
		}

		// Compensate CLin for any non-dirty endpoint so evalRowC stays exact at current poses.
		if (!pointLock)
		{
			if (hasA && !bodyADirty)
			{
				const EmbedBody& a = mBodies[jnt.bodyA];
				dst.CLin -= dst.jLinA.dot(a.dpLin) + dst.jAngA.dot(a.dAngLin);
			}
			if (hasB && !bodyBDirty)
			{
				const EmbedBody& b = mBodies[jnt.bodyB];
				dst.CLin -= dst.jLinB.dot(b.dpLin) + dst.jAngB.dot(b.dAngLin);
			}
		}

		dst.minLambda = -row1d.maxImpulse;
		dst.maxLambda = -row1d.minImpulse;
		const bool isDrive = (row1d.flags & Px1DConstraintFlag::eSPRING) != 0;
		bool isUnilateral = (row1d.minImpulse >= 0.0f && row1d.maxImpulse > 0.0f);
		bool isUpperUnilateral = (!isDrive && !isUnilateral && row1d.minImpulse < 0.0f && row1d.maxImpulse <= 0.0f);
		if (isUpperUnilateral)
			isUnilateral = true;
		if (isDrive && !(row1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT))
		{
			dst.maxLambda = PxMin(dst.maxLambda, 0.0f);
			isUnilateral = true;
			isUpperUnilateral = false;
		}
		dst.origMinLambda = dst.minLambda;
		dst.origMaxLambda = dst.maxLambda;
		if (isUnilateral)
			dst.flags |= eROW_UNILATERAL;
		if (isUpperUnilateral)
			dst.flags |= eROW_UNILATERAL_UPPER;
		if (row1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE)
			dst.flags |= eROW_OUTPUT_FORCE;

		PxU32 matchIdx = PX_MAX_U32;
		const PxU8 kindMask = PxU8(eROW_DRIVE | eROW_UNILATERAL | eROW_UNILATERAL_UPPER);
		const PxU8 newKind = PxU8((isDrive ? eROW_DRIVE : 0u) | (isUnilateral ? eROW_UNILATERAL : 0u) |
			(isUpperUnilateral ? eROW_UNILATERAL_UPPER : 0u));
		if (exactCountMatch && !oldUsed[r] && ((oldRows[r].flags & kindMask) == newKind))
		{
			matchIdx = r;
		}
		else if (oldNbRows > 0u)
		{
			const PxReal newNormSq = dst.jLinA.magnitudeSquared() + dst.jAngA.magnitudeSquared();
			PxReal bestScore = 0.85f;
			for (PxU32 k = 0; k < oldNbRows; ++k)
			{
				if (oldUsed[k] || ((oldRows[k].flags & kindMask) != newKind))
					continue;
				const PxReal oldNormSq = oldRows[k].jLinA.magnitudeSquared() + oldRows[k].jAngA.magnitudeSquared();
				if (newNormSq > 1.0e-12f && oldNormSq > 1.0e-12f)
				{
					const PxReal cosSim = (dst.jLinA.dot(oldRows[k].jLinA) + dst.jAngA.dot(oldRows[k].jAngA)) / PxSqrt(newNormSq * oldNormSq);
					if (cosSim > bestScore)
					{
						bestScore = cosSim;
						matchIdx = k;
					}
				}
			}
		}
		if (matchIdx != PX_MAX_U32)
			oldUsed[matchIdx] = 1u;

		if (candidatePointLock && r < 3u)
		{
			jnt.pointOutputForce = PxU8((row1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE) != 0 ? 1u : 0u);
			jnt.pointMinLambda[r] = dst.minLambda;
			jnt.pointMaxLambda[r] = dst.maxLambda;
		}

		if (isDrive)
		{
			dst.flags |= eROW_DRIVE;
			const PxReal k = PxMax(row1d.mods.spring.stiffness, 0.0f);
			const PxReal d = PxMax(row1d.mods.spring.damping, 0.0f);
			dst.driveStiffness = k;
			dst.driveDampingOverDt = (h > 0.0f) ? (d / h) : 0.0f;
			dst.driveVelocityTarget = row1d.velocityTarget * h;
			if (row1d.flags & Px1DConstraintFlag::eACCELERATION_SPRING)
				dst.flags |= eROW_ACCEL_DRIVE;
			if (finiteSprings)
			{
				dst.flags |= eROW_FINITE_SPRING;
				if (beginSubstep || matchIdx == PX_MAX_U32 || !oldRows[matchIdx].startC0Valid)
				{
					dst.startC0 = row1d.geometricError;
					dst.startC0Valid = 1u;
				}
				else
				{
					dst.startC0 = oldRows[matchIdx].startC0;
					dst.startC0Valid = 1u;
				}
			}
			dst.lambda = 0.0f;
			dst.rho = k + dst.driveDampingOverDt;
			dst.driveBaseForce = (matchIdx != PX_MAX_U32) ? oldRows[matchIdx].driveBaseForce : 0.0f;
			dst.prevDriveForce = (matchIdx != PX_MAX_U32) ? oldRows[matchIdx].prevDriveForce : 0.0f;
			if ((row1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT) &&
				(c.flags & PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES) == 0 &&
				totalDt > 0.0f)
			{
				dst.minLambda /= totalDt;
				dst.maxLambda /= totalDt;
				dst.origMinLambda = dst.minLambda;
				dst.origMaxLambda = dst.maxLambda;
			}
			if (dst.rho <= 0.0f)
				dst.flags |= eROW_INACTIVE;
		}
		else
		{
			if (matchIdx == PX_MAX_U32)
			{
				dst.lambda = 0.0f;
				dst.rho = AVBD_EMBED_RHO_INIT;
				dst.accumLambda = 0.0f;
			}
			else
			{
				dst.accumLambda = oldRows[matchIdx].accumLambda;
				if (jnt.isPgsMode)
				{
					dst.minLambda = (dst.origMinLambda <= -PX_MAX_F32 * 0.5f) ? dst.origMinLambda : (dst.origMinLambda - dst.accumLambda);
					dst.maxLambda = (dst.origMaxLambda >= PX_MAX_F32 * 0.5f) ? dst.origMaxLambda : (dst.origMaxLambda - dst.accumLambda);
				}
				dst.lambda = PxClamp(oldRows[matchIdx].lambda, dst.minLambda, dst.maxLambda);
				dst.rho = PxClamp(oldRows[matchIdx].rho, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
			}
		}

		PxReal mobility = 0.0f;
		if (hasA && mBodies[jnt.bodyA].isDynamic)
		{
			const EmbedBody& b = mBodies[jnt.bodyA];
			mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
				dst.jLinA, dst.jAngA, jnt.invMassScale[0], jnt.invMassScale[1]);
		}
		if (hasB && mBodies[jnt.bodyB].isDynamic)
		{
			const EmbedBody& b = mBodies[jnt.bodyB];
			mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
				dst.jLinB, dst.jAngB, jnt.invMassScale[2], jnt.invMassScale[3]);
		}
		dst.cachedInvMobility = (PxIsFinite(mobility) && mobility > 1.0e-12f) ? (1.0f / mobility) : 0.0f;
	}

	for (PxU32 r = 0; r < preserveSub0; ++r)
		jointRows[r].substep0Lambda = oldSubstep0[r];

	bool allBilat = (!pointLock && newNbRows > 0u &&
		jnt.invMassScale[0] == 1.0f && jnt.invMassScale[1] == 1.0f &&
		jnt.invMassScale[2] == 1.0f && jnt.invMassScale[3] == 1.0f);
	if (allBilat)
	{
		const PxU8 specialMask = PxU8(eROW_INACTIVE | eROW_UNILATERAL | eROW_DRIVE | eROW_POINT_LOCK);
		for (PxU32 r = 0; r < newNbRows; ++r)
		{
			const EmbedRow& row = jointRows[r];
			if ((row.flags & specialMask) != 0u || row.minLambda > -1.0e20f || row.maxLambda < 1.0e20f)
			{
				allBilat = false;
				break;
			}
		}
	}
	jnt.allBilateralUnit = PxU8(allBilat ? 1u : 0u);
}

PxReal AvbdEmbeddedIslandBlock::maxJointResidual() const
{
	PxReal maxErr = 0.0f;
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		const EmbedRow* rows = mRows.begin() + jnt.rowStart;
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = rows[r];
			if (row.flags & (eROW_INACTIVE | eROW_DRIVE))
				continue;
			const PxReal C = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
			if (row.flags & eROW_UNILATERAL)
			{
				const PxReal uErr = (row.flags & eROW_UNILATERAL_UPPER) ? C : -C;
				if (uErr > 0.0f)
					maxErr = PxMax(maxErr, uErr);
			}
			else
			{
				maxErr = PxMax(maxErr, PxAbs(C));
			}
		}
	}
	return maxErr;
}

PxReal AvbdEmbeddedIslandBlock::evalRowC(
	const EmbedJoint& jnt, PxU32 r, const PxVec3* candPos, const PxQuat* candQuat, PxU32 candBody) const
{
	const EmbedRow& row = mRows[jnt.rowStart + r];
	if (row.flags & eROW_INACTIVE)
		return 0.0f;

	const PxU32 nbBodies = mBodies.size();
	if (!candPos)
	{
		if (row.flags & eROW_POINT_LOCK)
		{
			PxVec3 anchorA = jnt.pointLocalA;
			PxVec3 anchorB = jnt.pointLocalB;
			if (jnt.bodyA < nbBodies)
				anchorA = mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
			if (jnt.bodyB < nbBodies)
				anchorB = mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
			return row.jLinA.dot(anchorA - anchorB);
		}
		PxReal posC = row.CLin;
		if (jnt.bodyA < nbBodies)
		{
			const EmbedBody& a = mBodies[jnt.bodyA];
			posC += row.jLinA.dot(a.dpLin) + row.jAngA.dot(a.dAngLin);
		}
		if (jnt.bodyB < nbBodies)
		{
			const EmbedBody& b = mBodies[jnt.bodyB];
			posC += row.jLinB.dot(b.dpLin) + row.jAngB.dot(b.dAngLin);
		}
		if (row.flags & eROW_DRIVE)
		{
			const PxReal total = row.driveStiffness + row.driveDampingOverDt;
			if (!(total > 0.0f))
				return 0.0f;
			if (row.flags & eROW_FINITE_SPRING)
				return avbdFiniteSpringResidual(row.driveStiffness, row.driveDampingOverDt,
					posC, row.startC0, row.driveVelocityTarget);
			PxReal velC = -row.driveVelocityTarget;
			if (jnt.bodyA < nbBodies)
			{
				const EmbedBody& a = mBodies[jnt.bodyA];
				velC += row.jLinA.dot(a.dpStart) + row.jAngA.dot(a.dAngStart);
			}
			if (jnt.bodyB < nbBodies)
			{
				const EmbedBody& b = mBodies[jnt.bodyB];
				velC += row.jLinB.dot(b.dpStart) + row.jAngB.dot(b.dAngStart);
			}
			return (row.driveStiffness * posC + row.driveDampingOverDt * velC) / total;
		}
		return posC;
	}

	const auto posOf = [&](PxU32 b) -> const PxVec3& {
		return (b == candBody) ? *candPos : mBodies[b].p;
	};
	const auto quatOf = [&](PxU32 b) -> const PxQuat& {
		return (b == candBody) ? *candQuat : mBodies[b].q;
	};

	if (row.flags & eROW_POINT_LOCK)
	{
		PxVec3 anchorA = jnt.pointLocalA;
		PxVec3 anchorB = jnt.pointLocalB;
		if (jnt.bodyA < nbBodies)
			anchorA = posOf(jnt.bodyA) + quatOf(jnt.bodyA).rotate(jnt.pointLocalA);
		if (jnt.bodyB < nbBodies)
			anchorB = posOf(jnt.bodyB) + quatOf(jnt.bodyB).rotate(jnt.pointLocalB);
		return row.jLinA.dot(anchorA - anchorB);
	}

	PxReal posC = row.CLin;
	if (jnt.bodyA < nbBodies)
	{
		const EmbedBody& a = mBodies[jnt.bodyA];
		posC += (jnt.bodyA == candBody)
			? (row.jLinA.dot(*candPos - a.pLin) + row.jAngA.dot(avbdQuatDeltaApply(a.qLin, *candQuat)))
			: (row.jLinA.dot(a.dpLin) + row.jAngA.dot(a.dAngLin));
	}
	if (jnt.bodyB < nbBodies)
	{
		const EmbedBody& b = mBodies[jnt.bodyB];
		posC += (jnt.bodyB == candBody)
			? (row.jLinB.dot(*candPos - b.pLin) + row.jAngB.dot(avbdQuatDeltaApply(b.qLin, *candQuat)))
			: (row.jLinB.dot(b.dpLin) + row.jAngB.dot(b.dAngLin));
	}

	if (row.flags & eROW_DRIVE)
	{
		const PxReal total = row.driveStiffness + row.driveDampingOverDt;
		if (!(total > 0.0f))
			return 0.0f;
		if (row.flags & eROW_FINITE_SPRING)
		{
			return avbdFiniteSpringResidual(row.driveStiffness, row.driveDampingOverDt,
				posC, row.startC0, row.driveVelocityTarget);
		}
		PxReal velC = -row.driveVelocityTarget;
		if (jnt.bodyA < nbBodies)
		{
			const EmbedBody& a = mBodies[jnt.bodyA];
			velC += (jnt.bodyA == candBody)
				? (row.jLinA.dot(*candPos - a.pStart) + row.jAngA.dot(avbdQuatDeltaApply(a.qStart, *candQuat)))
				: (row.jLinA.dot(a.dpStart) + row.jAngA.dot(a.dAngStart));
		}
		if (jnt.bodyB < nbBodies)
		{
			const EmbedBody& b = mBodies[jnt.bodyB];
			velC += (jnt.bodyB == candBody)
				? (row.jLinB.dot(*candPos - b.pStart) + row.jAngB.dot(avbdQuatDeltaApply(b.qStart, *candQuat)))
				: (row.jLinB.dot(b.dpStart) + row.jAngB.dot(b.dAngStart));
		}
		return (row.driveStiffness * posC + row.driveDampingOverDt * velC) / total;
	}

	return posC;
}

PxReal AvbdEmbeddedIslandBlock::evalRowCFastCand(
	const EmbedJoint& jnt, PxU32 r, PxU32 candBody,
	const PxVec3& candP, const PxQuat& candQ,
	const PxVec3& candDpLin, const PxVec3& candDAngLin,
	const PxVec3& candDpStart, const PxVec3& candDAngStart) const
{
	const EmbedRow& row = mRows[jnt.rowStart + r];
	if (row.flags & eROW_INACTIVE)
		return 0.0f;
	const PxU32 nbBodies = mBodies.size();
	if (row.flags & eROW_POINT_LOCK)
	{
		PxVec3 anchorA = jnt.pointLocalA;
		PxVec3 anchorB = jnt.pointLocalB;
		if (jnt.bodyA < nbBodies)
			anchorA = (jnt.bodyA == candBody) ? (candP + candQ.rotate(jnt.pointLocalA)) : (mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA));
		if (jnt.bodyB < nbBodies)
			anchorB = (jnt.bodyB == candBody) ? (candP + candQ.rotate(jnt.pointLocalB)) : (mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB));
		return row.jLinA.dot(anchorA - anchorB);
	}
	PxReal posC = row.CLin;
	if (jnt.bodyA < nbBodies)
	{
		const EmbedBody& a = mBodies[jnt.bodyA];
		posC += (jnt.bodyA == candBody)
			? (row.jLinA.dot(candDpLin) + row.jAngA.dot(candDAngLin))
			: (row.jLinA.dot(a.dpLin) + row.jAngA.dot(a.dAngLin));
	}
	if (jnt.bodyB < nbBodies)
	{
		const EmbedBody& b = mBodies[jnt.bodyB];
		posC += (jnt.bodyB == candBody)
			? (row.jLinB.dot(candDpLin) + row.jAngB.dot(candDAngLin))
			: (row.jLinB.dot(b.dpLin) + row.jAngB.dot(b.dAngLin));
	}
	if (row.flags & eROW_DRIVE)
	{
		const PxReal total = row.driveStiffness + row.driveDampingOverDt;
		if (!(total > 0.0f))
			return 0.0f;
		if (row.flags & eROW_FINITE_SPRING)
			return avbdFiniteSpringResidual(row.driveStiffness, row.driveDampingOverDt,
				posC, row.startC0, row.driveVelocityTarget);
		PxReal velC = -row.driveVelocityTarget;
		if (jnt.bodyA < nbBodies)
		{
			const EmbedBody& a = mBodies[jnt.bodyA];
			velC += (jnt.bodyA == candBody)
				? (row.jLinA.dot(candDpStart) + row.jAngA.dot(candDAngStart))
				: (row.jLinA.dot(a.dpStart) + row.jAngA.dot(a.dAngStart));
		}
		if (jnt.bodyB < nbBodies)
		{
			const EmbedBody& b = mBodies[jnt.bodyB];
			velC += (jnt.bodyB == candBody)
				? (row.jLinB.dot(candDpStart) + row.jAngB.dot(candDAngStart))
				: (row.jLinB.dot(b.dpStart) + row.jAngB.dot(b.dAngStart));
		}
		return (row.driveStiffness * posC + row.driveDampingOverDt * velC) / total;
	}
	return posC;
}

PxReal AvbdEmbeddedIslandBlock::computeHardRowPenalty(
	const EmbedRow& row, PxReal invH2, PxReal* dualStepOut) const
{
	if (dualStepOut)
		*dualStepOut = row.rho;
	if (row.flags & (eROW_DRIVE | eROW_INACTIVE))
		return row.rho;

	PxReal penalty = row.rho;
	if (row.cachedInvMobility > 0.0f)
	{
		const PxReal massH2 = invH2 * row.cachedInvMobility;
		if (PxIsFinite(massH2) && massH2 > 0.0f)
			penalty = PxMax(row.rho, massH2);
	}
	if (dualStepOut)
		*dualStepOut = penalty;
	return penalty;
}

PxReal AvbdEmbeddedIslandBlock::computeDriveRowPenalty(const EmbedRow& row) const
{
	PxReal pen = row.driveStiffness + row.driveDampingOverDt;
	if (!(pen > 0.0f))
		return 0.0f;
	if ((row.flags & eROW_ACCEL_DRIVE) && row.cachedInvMobility > 0.0f)
		pen *= row.cachedInvMobility;
	return pen;
}

double AvbdEmbeddedIslandBlock::evalBodyEnergy(PxU32 bi, const PxVec3& candP, const PxQuat& candQ, PxReal invH2) const
{
	const EmbedBody& b = mBodies[bi];
	const PxVec3 dp = candP - b.pHat;
	double energy = 0.5 * double(b.massInvH2) * double(dp.magnitudeSquared());

	PxQuatd err(
		double(candQ.w) * double(-b.qHat.x) + double(candQ.x) * double(b.qHat.w) + double(candQ.y) * double(-b.qHat.z) - double(candQ.z) * double(-b.qHat.y),
		double(candQ.w) * double(-b.qHat.y) - double(candQ.x) * double(-b.qHat.z) + double(candQ.y) * double(b.qHat.w) + double(candQ.z) * double(-b.qHat.x),
		double(candQ.w) * double(-b.qHat.z) + double(candQ.x) * double(-b.qHat.y) - double(candQ.y) * double(-b.qHat.x) + double(candQ.z) * double(b.qHat.w),
		double(candQ.w) * double(b.qHat.w) - double(candQ.x) * double(-b.qHat.x) - double(candQ.y) * double(-b.qHat.y) - double(candQ.z) * double(-b.qHat.z));
	if (err.w < 0.0)
	{
		err.x = -err.x;
		err.y = -err.y;
		err.z = -err.z;
	}
	const double rx = 2.0 * err.x;
	const double ry = 2.0 * err.y;
	const double rz = 2.0 * err.z;
	const PxMat33& I = b.inertiaWorldInvH2;
	const double i00 = double(I.column0.x);
	const double i11 = double(I.column1.y);
	const double i22 = double(I.column2.z);
	const double i01 = 0.5 * (double(I.column1.x) + double(I.column0.y));
	const double i02 = 0.5 * (double(I.column2.x) + double(I.column0.z));
	const double i12 = 0.5 * (double(I.column2.y) + double(I.column1.z));
	energy += 0.5 * (rx * (i00 * rx + i01 * ry + i02 * rz) +
		ry * (i01 * rx + i11 * ry + i12 * rz) +
		rz * (i02 * rx + i12 * ry + i22 * rz));

	const PxVec3 candDpLin = candP - b.pLin;
	const PxVec3 candDAngLin = (candQ == b.qLin || candQ == -b.qLin) ? PxVec3(0.0f) : avbdQuatDeltaApply(b.qLin, candQ);
	const PxVec3 candDpStart = candP - b.pStart;
	const PxVec3 candDAngStart = (candQ == b.qStart || candQ == -b.qStart) ? PxVec3(0.0f) : avbdQuatDeltaApply(b.qStart, candQ);

	const PxU32 nbBodies = mBodies.size();
	const PxU32 jStart = mBodyJointOffsets[bi];
	const PxU32 jEnd = mBodyJointOffsets[bi + 1u];
	for (PxU32 slot = jStart; slot < jEnd; ++slot)
	{
		const EmbedJoint& jnt = mJoints[mBodyJointIndices[slot]];
		if (jnt.bodyA == jnt.bodyB)
			continue;
		const EmbedRow* rows = mRows.begin() + jnt.rowStart;
		const bool hasA = jnt.bodyA < nbBodies;
		const bool hasB = jnt.bodyB < nbBodies;
		PxVec3 pointDiff(0.0f);
		if (jnt.pointLock)
		{
			PxVec3 anchorA = jnt.pointLocalA;
			PxVec3 anchorB = jnt.pointLocalB;
			if (hasA)
				anchorA = (jnt.bodyA == bi) ? (candP + candQ.rotate(jnt.pointLocalA)) : (mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA));
			if (hasB)
				anchorB = (jnt.bodyB == bi) ? (candP + candQ.rotate(jnt.pointLocalB)) : (mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB));
			pointDiff = anchorA - anchorB;
		}
		const PxVec3 dpLinA = hasA ? ((jnt.bodyA == bi) ? candDpLin : mBodies[jnt.bodyA].dpLin) : PxVec3(0.0f);
		const PxVec3 dAngLinA = hasA ? ((jnt.bodyA == bi) ? candDAngLin : mBodies[jnt.bodyA].dAngLin) : PxVec3(0.0f);
		const PxVec3 dpLinB = hasB ? ((jnt.bodyB == bi) ? candDpLin : mBodies[jnt.bodyB].dpLin) : PxVec3(0.0f);
		const PxVec3 dAngLinB = hasB ? ((jnt.bodyB == bi) ? candDAngLin : mBodies[jnt.bodyB].dAngLin) : PxVec3(0.0f);

		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;
			double C;
			if (row.flags & eROW_POINT_LOCK)
			{
				C = double(row.jLinA.dot(pointDiff));
			}
			else if (!(row.flags & eROW_DRIVE))
			{
				PxReal posC = row.CLin;
				if (hasA) posC += row.jLinA.dot(dpLinA) + row.jAngA.dot(dAngLinA);
				if (hasB) posC += row.jLinB.dot(dpLinB) + row.jAngB.dot(dAngLinB);
				C = double(posC);
			}
			else
			{
				C = double(evalRowCFastCand(jnt, r, bi, candP, candQ,
					candDpLin, candDAngLin, candDpStart, candDAngStart));
			}
			if (row.flags & eROW_DRIVE)
			{
				const double pen = double(computeDriveRowPenalty(row));
				energy += boundedRowEnergyDouble(C, pen, 0.0, double(row.minLambda), double(row.maxLambda))
					- double(row.driveBaseForce) * C;
			}
			else
			{
				const double pen = double(computeHardRowPenalty(row, invH2, NULL));
				energy += boundedRowEnergyDouble(C, pen, double(row.lambda), double(row.minLambda), double(row.maxLambda));
			}
		}
	}
	return energy;
}

PxReal AvbdEmbeddedIslandBlock::solveBodyPrimal(PxU32 bi, PxReal invH2, PxReal lengthScaleSq)
{
	EmbedBody& b = mBodies[bi];
	if (!b.isDynamic)
		return 0.0f;

	double H[6][6];
	H[0][0] = double(b.massInvH2); H[0][1] = 0.0; H[0][2] = 0.0; H[0][3] = 0.0; H[0][4] = 0.0; H[0][5] = 0.0;
	H[1][1] = double(b.massInvH2); H[1][2] = 0.0; H[1][3] = 0.0; H[1][4] = 0.0; H[1][5] = 0.0;
	H[2][2] = double(b.massInvH2); H[2][3] = 0.0; H[2][4] = 0.0; H[2][5] = 0.0;

	const PxVec3 dpHat = b.p - b.pHat;
	double g[6];
	g[0] = double(b.massInvH2) * double(dpHat.x);
	g[1] = double(b.massInvH2) * double(dpHat.y);
	g[2] = double(b.massInvH2) * double(dpHat.z);

	const PxQuatd qHatD(b.qHat.x, b.qHat.y, b.qHat.z, b.qHat.w);
	const PxQuatd qCurD(b.q.x, b.q.y, b.q.z, b.q.w);
	const double rotErrW = std::abs(qHatD.dot(qCurD));
	const PxMat33d inertiaD(
		PxVec3d(b.inertiaWorldInvH2.column0.x, b.inertiaWorldInvH2.column0.y, b.inertiaWorldInvH2.column0.z),
		PxVec3d(b.inertiaWorldInvH2.column1.x, b.inertiaWorldInvH2.column1.y, b.inertiaWorldInvH2.column1.z),
		PxVec3d(b.inertiaWorldInvH2.column2.x, b.inertiaWorldInvH2.column2.y, b.inertiaWorldInvH2.column2.z));
	const AvbdRotationPotentialT<double> rotPot = avbdRotationInertialPotential<double>(qHatD, qCurD, inertiaD);
	H[3][3] = rotPot.gaussNewton[0][0]; H[3][4] = rotPot.gaussNewton[0][1]; H[3][5] = rotPot.gaussNewton[0][2];
	H[4][4] = rotPot.gaussNewton[1][1]; H[4][5] = rotPot.gaussNewton[1][2];
	H[5][5] = rotPot.gaussNewton[2][2];
	g[3] = rotPot.gradient.x;
	g[4] = rotPot.gradient.y;
	g[5] = rotPot.gradient.z;

	const bool linId = (b.linIdentical != 0u);
	const PxReal qw = b.qErrLin.w;
	const PxVec3 qv(b.qErrLin.x, b.qErrLin.y, b.qErrLin.z);
	bool hasPointLock = false;
	struct BoundedRowCheck
	{
		double fRaw, pen, lo, hi;
		PxVec3 jLin, jAng;
	};
	BoundedRowCheck boundedChecks[16];
	PxU32 nbBoundedChecks = 0u;
	bool boundedOverflow = false;

	const PxU32 nbBodies = mBodies.size();
	const PxU32 jStart = mBodyJointOffsets[bi];
	const PxU32 jEnd = mBodyJointOffsets[bi + 1u];
	for (PxU32 slot = jStart; slot < jEnd; ++slot)
	{
		const EmbedJoint& jnt = mJoints[mBodyJointIndices[slot]];
		if (jnt.bodyA == jnt.bodyB)
			continue;
		const double gPrev0 = g[0], gPrev1 = g[1], gPrev2 = g[2];
		const bool isA = (jnt.bodyA == bi);
		const bool hasA = jnt.bodyA < nbBodies;
		const bool hasB = jnt.bodyB < nbBodies;
		const EmbedBody* bodyAPtr = hasA ? &mBodies[jnt.bodyA] : NULL;
		const EmbedBody* bodyBPtr = hasB ? &mBodies[jnt.bodyB] : NULL;
		const PxVec3 dpLinA = bodyAPtr ? bodyAPtr->dpLin : PxVec3(0.0f);
		const PxVec3 dAngLinA = bodyAPtr ? bodyAPtr->dAngLin : PxVec3(0.0f);
		const PxVec3 dpLinB = bodyBPtr ? bodyBPtr->dpLin : PxVec3(0.0f);
		const PxVec3 dAngLinB = bodyBPtr ? bodyBPtr->dAngLin : PxVec3(0.0f);
		const EmbedRow* rows = mRows.begin() + jnt.rowStart;
		const PxU32 nbRows = jnt.nbRows;

		// Hot fast path for pure bilateral unit-scale joints (fixed, revolute, spherical
		// without limits/drives): reads ONLY the first 64-byte cache line per row, zero branches.
		if (jnt.allBilateralUnit)
		{
#if defined(PX_AVBD_AVX2_FMA)
			static const bool sUseAvx2Fma = avbdCpuSupportsAvx2Fma();
			if (sUseAvx2Fma && nbRows >= 3u)
			{
				avbdEmbedBilateralRowsAvx2Fma(
					rows, PxU32(sizeof(EmbedRow)), nbRows,
					isA, hasA, hasB, linId, qw, qv,
					dpLinA, dAngLinA, dpLinB, dAngLinB, invH2, H, g);
				const PxVec3& armW = isA ? jnt.armWorldA : jnt.armWorldB;
				avbdAddGeometricStiffness3x3<double>(
					g[0] - gPrev0, g[1] - gPrev1, g[2] - gPrev2,
					double(armW.x), double(armW.y), double(armW.z),
					H[3][3], H[3][4], H[3][5], H[4][4], H[4][5], H[5][5]);
				continue;
			}
#endif
			for (PxU32 r = 0; r < nbRows; ++r)
			{
				const EmbedRow& row = rows[r];
				const PxVec3 jLin = isA ? row.jLinA : row.jLinB;
				const PxVec3 rawJAng = isA ? row.jAngA : row.jAngB;
				const PxVec3 jAng = linId ? rawJAng : (rawJAng * qw + qv.cross(rawJAng));
				PxReal posC = row.CLin;
				if (hasA) posC += row.jLinA.dot(dpLinA) + row.jAngA.dot(dAngLinA);
				if (hasB) posC += row.jLinB.dot(dpLinB) + row.jAngB.dot(dAngLinB);
				const PxReal massH2 = invH2 * row.cachedInvMobility;
				const double pen = double((massH2 > row.rho) ? massH2 : row.rho);
				const double f = double(row.lambda) + pen * double(posC);
				const double j0 = double(jLin.x), j1 = double(jLin.y), j2 = double(jLin.z);
				const double j3 = double(jAng.x), j4 = double(jAng.y), j5 = double(jAng.z);
				g[0] += f * j0; g[1] += f * j1; g[2] += f * j2;
				g[3] += f * j3; g[4] += f * j4; g[5] += f * j5;
				addOuterUpper6Double(H, j0, j1, j2, j3, j4, j5,
					pen * j0, pen * j1, pen * j2, pen * j3, pen * j4, pen * j5);
			}
			const PxVec3& armW = isA ? jnt.armWorldA : jnt.armWorldB;
			avbdAddGeometricStiffness3x3<double>(
				g[0] - gPrev0, g[1] - gPrev1, g[2] - gPrev2,
				double(armW.x), double(armW.y), double(armW.z),
				H[3][3], H[3][4], H[3][5], H[4][4], H[4][5], H[5][5]);
			continue;
		}

		const double linScale = double(isA ? jnt.invMassScale[0] : jnt.invMassScale[2]);
		const double angScale = double(isA ? jnt.invMassScale[1] : jnt.invMassScale[3]);
		const bool unitScale = (linScale == 1.0 && angScale == 1.0);

		PxVec3 pointArmWorld(0.0f);
		PxVec3 pointDiff(0.0f);
		if (jnt.pointLock)
		{
			hasPointLock = true;
			PxVec3 rWA(0.0f), rWB(0.0f);
			PxVec3 anchorA = jnt.pointLocalA;
			PxVec3 anchorB = jnt.pointLocalB;
			if (bodyAPtr)
			{
				rWA = bodyAPtr->q.rotate(jnt.pointLocalA);
				anchorA = bodyAPtr->p + rWA;
			}
			if (bodyBPtr)
			{
				rWB = bodyBPtr->q.rotate(jnt.pointLocalB);
				anchorB = bodyBPtr->p + rWB;
			}
			pointArmWorld = isA ? rWA : rWB;
			pointDiff = anchorA - anchorB;
		}

		PxU32 activeLinRows = 0u;
		PxVec3 rank1LinAxis(0.0f);
		bool isRank1Linear = true;
		for (PxU32 r = 0; r < nbRows; ++r)
		{
			const EmbedRow& row = rows[r];
			const PxU8 flags = row.flags;
			if (flags & eROW_INACTIVE)
				continue;

			PxVec3 jLin;
			PxVec3 jAng;
			double C;
			const bool isDrive = (flags & eROW_DRIVE) != 0;
			if (flags & eROW_POINT_LOCK)
			{
				hasPointLock = true;
				isRank1Linear = false;
				jLin = isA ? row.jLinA : row.jLinB;
				jAng = pointArmWorld.cross(jLin);
				C = double(row.jLinA.dot(pointDiff));
			}
			else
			{
				jLin = isA ? row.jLinA : row.jLinB;
				const PxVec3 rawJAng = isA ? row.jAngA : row.jAngB;
				jAng = linId ? rawJAng : (rawJAng * qw + qv.cross(rawJAng));
				PxReal posC = row.CLin;
				if (hasA) posC += row.jLinA.dot(dpLinA) + row.jAngA.dot(dAngLinA);
				if (hasB) posC += row.jLinB.dot(dpLinB) + row.jAngB.dot(dAngLinB);
				if (!isDrive)
				{
					C = double(posC);
				}
				else
				{
					const PxReal total = row.driveStiffness + row.driveDampingOverDt;
					if (!(total > 0.0f))
						C = 0.0;
					else if (flags & eROW_FINITE_SPRING)
						C = double(avbdFiniteSpringResidual(row.driveStiffness, row.driveDampingOverDt,
							posC, row.startC0, row.driveVelocityTarget));
					else
					{
						PxReal velC = -row.driveVelocityTarget;
						if (bodyAPtr) velC += row.jLinA.dot(bodyAPtr->dpStart) + row.jAngA.dot(bodyAPtr->dAngStart);
						if (bodyBPtr) velC += row.jLinB.dot(bodyBPtr->dpStart) + row.jAngB.dot(bodyBPtr->dAngStart);
						C = double((row.driveStiffness * posC + row.driveDampingOverDt * velC) / total);
					}
				}
				const PxReal jLinSq = jLin.magnitudeSquared();
				if (jLinSq > 1.0e-6f)
				{
					if (activeLinRows == 0u)
						rank1LinAxis = jLin * PxRecipSqrt(jLinSq);
					else if (isRank1Linear)
					{
						const PxReal cosA = PxAbs(rank1LinAxis.dot(jLin)) * PxRecipSqrt(jLinSq);
						if (cosA < 0.999f)
							isRank1Linear = false;
					}
					++activeLinRows;
				}
			}

			double f = 0.0;
			double kEff = 0.0;
			const double lo = double(row.minLambda);
			const double hi = double(row.maxLambda);
			const bool isBounded = isDrive || (flags & eROW_UNILATERAL) != 0 || lo > -1.0e20 || hi < 1.0e20;
			if (!isBounded)
			{
				const PxReal massH2 = (row.cachedInvMobility > 0.0f) ? (invH2 * row.cachedInvMobility) : 0.0f;
				const double pen = double((massH2 > row.rho) ? massH2 : row.rho);
				f = double(row.lambda) + pen * C;
				kEff = pen;
			}
			else
			{
				double pen = 0.0;
				double fRaw = 0.0;
				if (isDrive)
				{
					pen = double(computeDriveRowPenalty(row));
					fRaw = pen * C;
				}
				else
				{
					pen = double(computeHardRowPenalty(row, invH2, NULL));
					fRaw = double(row.lambda) + pen * C;
				}
				if (nbBoundedChecks < 16u)
					boundedChecks[nbBoundedChecks++] = { fRaw, pen, lo, hi, jLin, jAng };
				else
					boundedOverflow = true;
				avbdBoundedRowForceAndStiffness<double>(fRaw, pen, lo, hi, f, kEff);
				if (isDrive)
					f -= double(row.driveBaseForce);
			}

			const double j0 = double(jLin.x), j1 = double(jLin.y), j2 = double(jLin.z);
			const double j3 = double(jAng.x), j4 = double(jAng.y), j5 = double(jAng.z);
			if (unitScale)
			{
				g[0] += f * j0; g[1] += f * j1; g[2] += f * j2;
				g[3] += f * j3; g[4] += f * j4; g[5] += f * j5;
				if (kEff > 0.0)
				{
					addOuterUpper6Double(H, j0, j1, j2, j3, j4, j5,
						kEff * j0, kEff * j1, kEff * j2, kEff * j3, kEff * j4, kEff * j5);
				}
			}
			else
			{
				const double jw0 = j0 * linScale, jw1 = j1 * linScale, jw2 = j2 * linScale;
				const double jw3 = j3 * angScale, jw4 = j4 * angScale, jw5 = j5 * angScale;
				g[0] += f * jw0; g[1] += f * jw1; g[2] += f * jw2;
				g[3] += f * jw3; g[4] += f * jw4; g[5] += f * jw5;
				if (kEff > 0.0)
				{
					addOuterUpper6Double(H, j0, j1, j2, j3, j4, j5,
						kEff * jw0, kEff * jw1, kEff * jw2, kEff * jw3, kEff * jw4, kEff * jw5);
				}
			}
		}

		// Exact PSD transverse geometric stiffness (|f|/L_eff)*(I - n*n^T) for rank-1
		// linear joints (e.g. PxDistanceJoint): prevents near-collinear hyperplane
		// intersection singularity shooting a body laterally before re-linearization.
		if (isRank1Linear && activeLinRows > 0u && linScale > 0.0)
		{
			const double df0 = g[0] - gPrev0;
			const double df1 = g[1] - gPrev1;
			const double df2 = g[2] - gPrev2;
			const double fMag = sqrt(df0 * df0 + df1 * df1 + df2 * df2);
			if (fMag > 1.0e-9)
			{
				const double nx = double(rank1LinAxis.x);
				const double ny = double(rank1LinAxis.y);
				const double nz = double(rank1LinAxis.z);
				const double safeL = PxMax(sqrt(double(lengthScaleSq)) * 0.25, 0.1);
				const double kPerp = fMag / safeL;
				H[0][0] += kPerp * (1.0 - nx * nx);
				H[0][1] -= kPerp * (nx * ny);
				H[0][2] -= kPerp * (nx * nz);
				H[1][1] += kPerp * (1.0 - ny * ny);
				H[1][2] -= kPerp * (ny * nz);
				H[2][2] += kPerp * (1.0 - nz * nz);
			}
		}

		if (angScale > 0.0 && linScale > 0.0)
		{
			const double fScale = unitScale ? 1.0 : (angScale / linScale);
			const PxVec3& armW = jnt.pointLock ? pointArmWorld : (isA ? jnt.armWorldA : jnt.armWorldB);
			avbdAddGeometricStiffness3x3<double>(
				(g[0] - gPrev0) * fScale,
				(g[1] - gPrev1) * fScale,
				(g[2] - gPrev2) * fScale,
				double(armW.x), double(armW.y), double(armW.z),
				H[3][3], H[3][4], H[3][5], H[4][4], H[4][5], H[5][5]);
		}
	}

	const double rhs[6] = { -g[0], -g[1], -g[2], -g[3], -g[4], -g[5] };
	double dx[6] = {};
	if (!solveCholesky6Double(H, rhs, b.lockFlags, dx))
		return 0.0f;

	PxVec3 dp(static_cast<PxReal>(dx[0]), static_cast<PxReal>(dx[1]), static_cast<PxReal>(dx[2]));
	PxVec3 dth(static_cast<PxReal>(dx[3]), static_cast<PxReal>(dx[4]), static_cast<PxReal>(dx[5]));
	const PxReal dpSq = dp.magnitudeSquared();
	const PxReal rotMagSq = dth.magnitudeSquared();
	if (dpSq + rotMagSq <= 1.0e-18f)
		return 0.0f;
	PxReal stepScale = 1.0f;
	if (rotMagSq > AVBD_EMBED_MAX_ROT_STEP * AVBD_EMBED_MAX_ROT_STEP)
		stepScale = PxMin(stepScale, AVBD_EMBED_MAX_ROT_STEP / PxSqrt(rotMagSq));
	const PxReal maxLin = AVBD_EMBED_MAX_LIN_STEP * PxMax(PxSqrt(lengthScaleSq), 1.0e-3f);
	if (dpSq > maxLin * maxLin)
		stepScale = PxMin(stepScale, maxLin / PxSqrt(dpSq));
	if (stepScale < 1.0f)
	{
		dp *= stepScale;
		dth *= stepScale;
	}

	const PxVec3 origP = b.p;
	const PxQuat origQ = b.q;

	// Fast direct accept for linear quadratic subproblems with small rotation step
	// and unchanged active-set regime on any bounded/drive rows.
	if (!hasPointLock && !boundedOverflow && rotMagSq <= 9.0e-4f && rotErrW > 0.985)
	{
		bool regimeUnchanged = true;
		for (PxU32 k = 0; k < nbBoundedChecks; ++k)
		{
			const BoundedRowCheck& bc = boundedChecks[k];
			const double fPred = bc.fRaw + bc.pen * double(bc.jLin.dot(dp) + bc.jAng.dot(dth));
			const bool oldLo = (bc.fRaw <= bc.lo), newLo = (fPred <= bc.lo);
			const bool oldHi = (bc.fRaw >= bc.hi), newHi = (fPred >= bc.hi);
			if (oldLo != newLo || oldHi != newHi)
			{
				regimeUnchanged = false;
				break;
			}
		}
		if (regimeUnchanged)
		{
			PxTransform cand(origP, origQ);
			avbdApplyDelta(cand, dp, dth);
			if (cand.p.isFinite() && cand.q.isFinite())
			{
				b.p = cand.p;
				b.q = cand.q;
				syncBodyCachedDeltas(b);
				return PxMax(dpSq, rotMagSq * lengthScaleSq);
			}
		}
	}

	const double e0 = evalBodyEnergy(bi, origP, origQ, invH2);
	const PxVec3 gradLin(static_cast<PxReal>(g[0]), static_cast<PxReal>(g[1]), static_cast<PxReal>(g[2]));
	const PxVec3 gradAng(static_cast<PxReal>(g[3]), static_cast<PxReal>(g[4]), static_cast<PxReal>(g[5]));

	PxReal alpha = 1.0f;
	for (PxU32 ls = 0; ls < 8u; ++ls)
	{
		PxTransform cand(origP, origQ);
		avbdApplyDelta(cand, dp * alpha, dth * alpha);
		const PxVec3 accDp = cand.p - origP;
		const PxVec3 accDth = avbdAcceptedRotationDisplacement(origQ, cand.q);
		const double slope = double(gradLin.dot(accDp) + gradAng.dot(accDth));
		const double eCand = evalBodyEnergy(bi, cand.p, cand.q, invH2);
		if (PxIsFinite(PxReal(eCand)) && (eCand <= e0 + 1.0e-4 * slope || eCand <= e0))
		{
			b.p = cand.p;
			b.q = cand.q;
			syncBodyCachedDeltas(b);
			return PxMax(accDp.magnitudeSquared(), accDth.magnitudeSquared() * lengthScaleSq);
		}
		alpha *= 0.5f;
	}
	return 0.0f;
}

PxReal AvbdEmbeddedIslandBlock::updateJointDual(PxU32 jointIdx, PxReal invH2, PxReal beta)
{
	EmbedJoint& jnt = mJoints[jointIdx];
	const PxU32 nbBodies = mBodies.size();
	const bool hasA = jnt.bodyA < nbBodies;
	const bool hasB = jnt.bodyB < nbBodies;
	PxVec3 pointDiff(0.0f);
	if (jnt.pointLock)
	{
		PxVec3 anchorA = jnt.pointLocalA;
		PxVec3 anchorB = jnt.pointLocalB;
		if (hasA) anchorA = mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
		if (hasB) anchorB = mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
		pointDiff = anchorA - anchorB;
	}
	const PxVec3 dpLinA = hasA ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
	const PxVec3 dAngLinA = hasA ? mBodies[jnt.bodyA].dAngLin : PxVec3(0.0f);
	const PxVec3 dpLinB = hasB ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
	const PxVec3 dAngLinB = hasB ? mBodies[jnt.bodyB].dAngLin : PxVec3(0.0f);

	PxReal maxErr = 0.0f;
	EmbedRow* rows = mRows.begin() + jnt.rowStart;
	const PxU32 nbRows = jnt.nbRows;
	if (jnt.allBilateralUnit)
	{
		for (PxU32 r = 0; r < nbRows; ++r)
		{
			EmbedRow& row = rows[r];
			PxReal C = row.CLin;
			if (hasA) C += row.jLinA.dot(dpLinA) + row.jAngA.dot(dAngLinA);
			if (hasB) C += row.jLinB.dot(dpLinB) + row.jAngB.dot(dAngLinB);
			const PxReal absC = PxAbs(C);
			if (absC > maxErr) maxErr = absC;
			const PxReal massH2 = invH2 * row.cachedInvMobility;
			const PxReal dualStep = (massH2 > row.rho) ? massH2 : row.rho;
			row.lambda += dualStep * C;
			const bool angularRow = (row.jLinA.magnitudeSquared() < 1.0e-12f && row.jLinB.magnitudeSquared() < 1.0e-12f);
			const PxReal angScale = jnt.isPgsMode ? AVBD_EMBED_BETA_ANG_SCALE_PGS : AVBD_EMBED_BETA_ANG_SCALE;
			const PxReal rowBeta = angularRow ? (beta * angScale) : beta;
			row.rho = PxMin(row.rho + rowBeta * absC, AVBD_EMBED_RHO_MAX);
		}
		return maxErr;
	}
	for (PxU32 r = 0; r < nbRows; ++r)
	{
		EmbedRow& row = rows[r];
		const PxU8 flags = row.flags;
		if (flags & eROW_INACTIVE)
			continue;
		if (flags & eROW_DRIVE)
		{
			row.lambda = 0.0f;
			continue;
		}
		PxReal C;
		if (flags & eROW_POINT_LOCK)
			C = row.jLinA.dot(pointDiff);
		else
		{
			C = row.CLin;
			if (hasA) C += row.jLinA.dot(dpLinA) + row.jAngA.dot(dAngLinA);
			if (hasB) C += row.jLinB.dot(dpLinB) + row.jAngB.dot(dAngLinB);
		}
		if (flags & eROW_UNILATERAL)
		{
			const PxReal uErr = (flags & eROW_UNILATERAL_UPPER) ? C : -C;
			if (uErr > 0.0f)
				maxErr = PxMax(maxErr, uErr);
		}
		else
		{
			maxErr = PxMax(maxErr, PxAbs(C));
		}
		PxReal dualStep = row.rho;
		(void)computeHardRowPenalty(row, invH2, &dualStep);

		const bool angularRow = (row.jLinA.magnitudeSquared() < 1.0e-12f && row.jLinB.magnitudeSquared() < 1.0e-12f);
		const PxReal angScale = jnt.isPgsMode ? AVBD_EMBED_BETA_ANG_SCALE_PGS : AVBD_EMBED_BETA_ANG_SCALE;
		const PxReal rowBeta = angularRow ? (beta * angScale) : beta;
		avbdUpdateHardRowDual(C, dualStep, row.minLambda, row.maxLambda, rowBeta, AVBD_EMBED_RHO_MAX, row.lambda, row.rho);
	}
	return maxErr;
}

PxReal AvbdEmbeddedIslandBlock::updateDuals(PxReal h, PxReal totalDt, PxReal lengthScale)
{
	const PxReal invH2 = (h > 0.0f) ? (1.0f / (h * h)) : 0.0f;
	const PxReal stepScale = (h > 0.0f && totalDt > h) ? (totalDt / h) : 1.0f;
	const PxReal beta = (AVBD_EMBED_BETA / PxMax(lengthScale, 1.0e-6f)) * stepScale;
	PxReal maxErr = 0.0f;
	for (PxU32 j = 0; j < mJoints.size(); ++j)
		maxErr = PxMax(maxErr, updateJointDual(j, invH2, beta));
	return maxErr;
}

void AvbdEmbeddedIslandBlock::prepareFrameTGS(
	const PxTGSSolverBodyVel* solverVels,
	const PxTGSSolverBodyTxInertia* solverTxInertias,
	const PxTGSSolverBodyData* solverBodyDatas,
	PxReal stepDt,
	PxReal totalDt,
	PxU32 posIters,
	PxU32 velIters,
	bool externalForcesEverySubstep,
	PxReal lengthScale,
	AvbdEmbeddedHistoryCache* historyCache)
{
	PX_UNUSED(solverTxInertias);
	PX_UNUSED(externalForcesEverySubstep);
	PX_UNUSED(lengthScale);

	mBodies.forceSize_Unsafe(0);
	mJoints.forceSize_Unsafe(0);
	mRows.forceSize_Unsafe(0);
	mSolverIdxToLocal.clear();
	mAllPointLock = false;
	mSubstep0Captured = false;
	mHasFiniteSpring = false;
	mHasClosedLoopMultiDofComp = false;
	mParallelWorkerSuggestion = 1u;

	if (mPendingJoints.empty() || stepDt <= 0.0f)
		return;

	const PxU32 safePos = PxMax(posIters, 1u);
	mSweepsSubstep0 = PxClamp(64u / safePos, 8u, 14u);
	mSweepsPerSubstep = PxClamp(40u / safePos, 5u, 8u);

	mJoints.reserve(mPendingJoints.size());
	const PxTransform idt(PxIdentity);

	for (PxU32 p = 0; p < mPendingJoints.size(); ++p)
	{
		const PendingJoint& pj = mPendingJoints[p];
		const Constraint* c = pj.constraint;
		if (!c || !c->solverPrep)
			continue;

		const auto registerEndpoint = [&](PxU32 solverIdx, const PxsBodyCore* core, const PxsRigidBody* rigid, PxTransform& outStaticPose) -> PxU32
		{
			if (solverIdx == 0u || !core)
			{
				outStaticPose = rigid ? rigid->getPose() : idt;
				return PX_MAX_U32;
			}
			outStaticPose = idt;
			const PxTGSSolverBodyVel& sv = solverVels[solverIdx];
			const PxTGSSolverBodyData& sd = solverBodyDatas[solverIdx];
			const bool isKin = (sv.isKinematic != 0) || core->isKinematic() || (core->fixedBaseLink != 0);
			const bool isDyn = !isKin && (sd.invMass > 0.0f);
			return findOrAddBody(solverIdx, core, core->body2World, sd.invMass, core->inverseInertia,
				core->lockFlags, isDyn, isKin, sd.originalLinearVelocity, sd.originalAngularVelocity);
		};

		EmbedJoint& jnt = *mJoints.insert();
		PxMemZero(&jnt, sizeof(jnt));
		jnt.constraint = c;
		jnt.bodyA = registerEndpoint(pj.solverIdxA, c->bodyCore0, c->body0, jnt.staticPoseA);
		jnt.bodyB = registerEndpoint(pj.solverIdxB, c->bodyCore1, c->body1, jnt.staticPoseB);
		jnt.invMassScale[0] = jnt.invMassScale[1] = jnt.invMassScale[2] = jnt.invMassScale[3] = 1.0f;
		jnt.isPgsMode = false;
	}

	if (mJoints.empty())
		return;

	buildIncidenceAndColoring(posIters, velIters, false);

	const PxReal invH2 = 1.0f / (stepDt * stepDt);
	const PxU32 nbBodies = mBodies.size();
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		b.massInvH2 = (b.isDynamic && b.invMass > 0.0f) ? (invH2 / b.invMass) : 0.0f;
		b.inertiaWorldInvH2 = b.isDynamic ? (b.worldInertia0 * invH2) : PxMat33(PxZero);
	}

	// Allocate flat row pool per joint, seed warm-start history, and perform initial joint prep.
	const bool parallelMode = canSolveParallel();
	mRows.reserve(mJoints.size() * (parallelMode ? AVBD_EMBED_MAX_ROWS : 8u));
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		AvbdEmbeddedJointHistory hist;
		const bool hasHist = historyCache && historyCache->find(jnt.constraint, hist) &&
			hist.bodyCore0 == jnt.constraint->bodyCore0 && hist.bodyCore1 == jnt.constraint->bodyCore1;
		const PxU32 cap = parallelMode ? AVBD_EMBED_MAX_ROWS
			: (hasHist ? PxClamp(hist.nbRows + 2u, 6u, AVBD_EMBED_MAX_ROWS) : 10u);
		const PxU32 start = mRows.size();
		mRows.resizeUninitialized(start + cap);
		jnt.rowStart = start;
		jnt.rowCapacity = cap;
		if (hasHist)
		{
			const PxU32 nb = PxMin(hist.nbRows, cap);
			jnt.nbRows = nb;
			jnt.pointLocalA = hist.pointLocalA;
			jnt.pointLocalB = hist.pointLocalB;
			jnt.pointLock = hist.pointLock;
			jnt.pointInitialized = hist.pointInitialized;
			EmbedRow* rows = mRows.begin() + start;
			// Do not warm-start TGS hard-row lambda across frames without C0 stabilization
			// (avoids integral-windup energy pumping under high mass ratios); keep rho warm.
			for (PxU32 r = 0; r < nb; ++r)
			{
				PxMemZero(&rows[r], sizeof(EmbedRow));
				rows[r].lambda = 0.0f;
				rows[r].rho = PxClamp(hist.rho[r] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
			}
		}
		refreshJoint(j, stepDt, totalDt, true, true, true);
	}

	// Retain full sweep margin ONLY when an individual connected component is a large
	// closed-loop multi-DOF mechanism (e.g. scissor lifts or mega suspension bridges),
	// not when PhysX batches multiple independent small vehicles into one island context.
	mCompJoints.resizeUninitialized(nbBodies);
	mCompMultiDof.resizeUninitialized(nbBodies);
	if (nbBodies)
	{
		PxMemZero(mCompJoints.begin(), nbBodies * sizeof(PxU32));
		PxMemZero(mCompMultiDof.begin(), nbBodies);
	}
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		const PxU32 dynB = (jnt.bodyA < nbBodies && mBodies[jnt.bodyA].isDynamic) ? jnt.bodyA
			: ((jnt.bodyB < nbBodies && mBodies[jnt.bodyB].isDynamic) ? jnt.bodyB : PX_MAX_U32);
		if (dynB == PX_MAX_U32)
			continue;
		const PxU32 comp = mCompParent[dynB];
		mCompJoints[comp]++;
		if (jnt.nbRows > 3u)
			mCompMultiDof[comp] = 1u;
	}
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		if (mCompMultiDof[i] && mCompJoints[i] >= 16u && mCompJoints[i] >= mCompBodies[i])
		{
			mHasClosedLoopMultiDofComp = true;
			mSweepsSubstep0 = PxClamp(96u / safePos, 10u, 24u);
			mSweepsPerSubstep = PxClamp(64u / safePos, 6u, 16u);
			break;
		}
	}
}

void AvbdEmbeddedIslandBlock::solveSubstepTGS(
	PxTGSSolverBodyVel* solverVels,
	const PxTGSSolverBodyTxInertia* solverTxInertias,
	PxReal stepDt,
	PxReal totalDt,
	PxU32 substepIdx,
	PxU32 posIters,
	bool externalForcesEverySubstep,
	PxReal lengthScale)
{
	PX_UNUSED(posIters);
	PX_UNUSED(externalForcesEverySubstep);
	if (mJoints.empty() || stepDt <= 0.0f)
		return;

	const PxReal invH = 1.0f / stepDt;
	const PxReal invH2 = invH * invH;
	const PxReal tStart = PxReal(substepIdx) * stepDt;
	const PxReal tEnd = PxReal(substepIdx + 1u) * stepDt;
	const PxU32 nbBodies = mBodies.size();
	const PxU32 nbJoints = mJoints.size();
	const PxReal safeScale = PxMax(lengthScale, 1.0e-3f);
	const PxReal lengthScaleSq = lengthScale * lengthScale;
	const PxReal tol = 1.0e-4f * safeScale;
	const PxReal tolSq = tol * tol;
	const PxReal relLinRefThreshSq = (5.0e-3f * safeScale) * (5.0e-3f * safeScale);
	const PxReal rotRefThreshSq = 0.015f * 0.015f;

	// 1) Pull current TGS substep pose & TGS velocity and mark ONLY bodies that drifted.
	PxU8* dirty = mBodyDirty.begin();
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (b.isDynamic)
		{
			const PxTGSSolverBodyVel& sv = solverVels[b.solverIdx];
			const PxTGSSolverBodyTxInertia& txI = solverTxInertias[b.solverIdx];
			const PxQuat newQStart = (txI.deltaBody2WorldQ * b.frameStartPose.q).getNormalized();
			if (!(newQStart == b.qStart))
			{
				b.qStart = newQStart;
				b.worldInertia0 = computeWorldInertiaFromInv(b.invInertia, b.qStart);
				b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
			}
			b.pStart = txI.body2WorldP;
			const PxVec3 vTgs = sv.linearVelocity;
			const PxVec3 wTgs = txI.sqrtInvInertia * sv.angularVelocity;
			b.pHat = b.pStart + vTgs * stepDt;
			b.qHat = integrateQuatExact(b.qStart, wTgs, stepDt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
			const bool rotDirty = b.dAngLin.magnitudeSquared() > rotRefThreshSq;
			dirty[i] = PxU8(rotDirty ? 1u : 0u);
			if (rotDirty)
			{
				b.pLin = b.p;
				b.qLin = b.q;
				syncBodyCachedDeltas(b);
			}
		}
		else if (b.isKinematic)
		{
			b.pStart = b.frameStartPose.p + b.kinLinVel * tStart;
			b.qStart = integrateQuatExact(b.frameStartPose.q, b.kinAngVel, tStart);
			b.pHat = b.frameStartPose.p + b.kinLinVel * tEnd;
			b.qHat = integrateQuatExact(b.frameStartPose.q, b.kinAngVel, tEnd);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
			const bool rotDirty = b.dAngLin.magnitudeSquared() > rotRefThreshSq;
			dirty[i] = PxU8(rotDirty ? 1u : 0u);
			if (rotDirty)
			{
				b.pLin = b.p;
				b.qLin = b.q;
				syncBodyCachedDeltas(b);
			}
		}
		else
		{
			dirty[i] = 0u;
		}
	}

	// 2) Substep lambda reset & selective per-joint entry refresh.
	if (substepIdx > 0u)
	{
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			EmbedRow* rows = mRows.begin() + mJoints[j].rowStart;
			const PxU32 nbR = mJoints[j].nbRows;
			for (PxU32 r = 0; r < nbR; ++r)
			{
				if (!(rows[r].flags & eROW_DRIVE))
					rows[r].lambda = 0.0f;
			}
		}
	}

	if (substepIdx > 0u && mHasFiniteSpring)
	{
		for (PxU32 i = 0; i < nbBodies; ++i)
		{
			mBodies[i].p = mBodies[i].pStart;
			mBodies[i].q = mBodies[i].qStart;
			mBodies[i].pLin = mBodies[i].pStart;
			mBodies[i].qLin = mBodies[i].qStart;
			syncBodyCachedDeltas(mBodies[i]);
		}
		for (PxU32 j = 0; j < nbJoints; ++j)
			refreshJoint(j, stepDt, totalDt, true, true, true);
		for (PxU32 i = 0; i < nbBodies; ++i)
		{
			if (mBodies[i].isDynamic || mBodies[i].isKinematic)
			{
				mBodies[i].p = mBodies[i].pHat;
				mBodies[i].q = mBodies[i].qHat;
				mBodies[i].pLin = mBodies[i].p;
				mBodies[i].qLin = mBodies[i].q;
				syncBodyCachedDeltas(mBodies[i]);
			}
			dirty[i] = 1u;
		}
		for (PxU32 j = 0; j < nbJoints; ++j)
			refreshJoint(j, stepDt, totalDt, false, true, true);
	}
	else
	{
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			const EmbedJoint& jnt = mJoints[j];
			const bool dA = (jnt.bodyA < nbBodies) ? (dirty[jnt.bodyA] != 0u) : false;
			const bool dB = (jnt.bodyB < nbBodies) ? (dirty[jnt.bodyB] != 0u) : false;
			bool needJ = dA || dB;
			if (!needJ && !jnt.pointLock)
			{
				const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
				const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
				if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
					needJ = true;
			}
			if (needJ)
				refreshJoint(j, stepDt, totalDt, false, dA, dB);
		}
	}

	// 3) Run adaptive AVBD primal-dual Gauss-Seidel sweeps with per-body dirty refresh.
	// Use graph-colored (or symmetric alternating) traversal so single-threaded execution
	// matches the multi-threaded red-black sweep conditioning on long high-mass-ratio chains.
	const PxReal stepScale = (stepDt > 0.0f && totalDt > stepDt) ? (totalDt / stepDt) : 1.0f;
	const PxReal beta = (AVBD_EMBED_BETA / PxMax(lengthScale, 1.0e-6f)) * stepScale;
	const PxU32 nbSweeps = (substepIdx == 0u) ? mSweepsSubstep0 : mSweepsPerSubstep;
	const bool useColored = (mColorOffsets.size() > 1u && mColoredBodies.size() == mDynBodyCount);
	const PxU32* coloredBodies = useColored ? mColoredBodies.begin() : NULL;
	for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
	{
		PxReal maxStep = 0.0f;
		bool anyDirty = false;
		if (useColored)
		{
			PxMemZero(dirty, nbBodies);
			const bool rev = (sweep & 1u) != 0u;
			for (PxU32 k = 0; k < mDynBodyCount; ++k)
			{
				const PxU32 bi = coloredBodies[rev ? (mDynBodyCount - 1u - k) : k];
				EmbedBody& b = mBodies[bi];
				const PxReal stepErrSq = solveBodyPrimal(bi, invH2, lengthScaleSq);
				maxStep = PxMax(maxStep, stepErrSq);
				const bool rotDirty = b.dAngLin.magnitudeSquared() > rotRefThreshSq;
				dirty[bi] = PxU8(rotDirty ? 1u : 0u);
				if (rotDirty)
					anyDirty = true;
			}
		}
		else
		{
			const bool rev = (sweep & 1u) != 0u;
			for (PxU32 k = 0; k < nbBodies; ++k)
			{
				const PxU32 bi = rev ? (nbBodies - 1u - k) : k;
				EmbedBody& b = mBodies[bi];
				if (b.isDynamic)
				{
					const PxReal stepErrSq = solveBodyPrimal(bi, invH2, lengthScaleSq);
					maxStep = PxMax(maxStep, stepErrSq);
					const bool rotDirty = b.dAngLin.magnitudeSquared() > rotRefThreshSq;
					dirty[bi] = PxU8(rotDirty ? 1u : 0u);
					if (rotDirty)
						anyDirty = true;
				}
				else
				{
					dirty[bi] = 0u;
				}
			}
		}
		if (anyDirty)
		{
			for (PxU32 bi = 0; bi < nbBodies; ++bi)
			{
				if (dirty[bi])
				{
					EmbedBody& b = mBodies[bi];
					b.pLin = b.p;
					b.qLin = b.q;
					syncBodyCachedDeltas(b);
				}
			}
		}
		PxReal maxErr = 0.0f;
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			const EmbedJoint& jnt = mJoints[j];
			const bool dA = (jnt.bodyA < nbBodies) ? (dirty[jnt.bodyA] != 0u) : false;
			const bool dB = (jnt.bodyB < nbBodies) ? (dirty[jnt.bodyB] != 0u) : false;
			bool needJ = dA || dB;
			if (!needJ && !jnt.pointLock)
			{
				const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
				const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
				if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
					needJ = true;
			}
			if (needJ)
				refreshJoint(j, stepDt, totalDt, false, dA, dB);
			maxErr = PxMax(maxErr, updateJointDual(j, invH2, beta));
		}
		if ((sweep >= 1u || substepIdx > 0u) && maxErr <= tol && maxStep <= tolSq)
			break;
	}

	// 4) Write substep-consistent velocities straight back into TGS solverVels.
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (!b.isDynamic)
			continue;
		PxVec3 vNew = (b.p - b.pStart) * invH;
		PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
		applyLockFlagsToVel(b.lockFlags, vNew, wNew);
		if (vNew.isFinite() && wNew.isFinite())
		{
			solverVels[b.solverIdx].linearVelocity = vNew;
			solverVels[b.solverIdx].angularVelocity = b.sqrtInertia0 * wNew;
		}
	}

	// 5) Accumulate substep reaction impulses for writeback and capture substep 0 warm-start.
	for (PxU32 j = 0; j < nbJoints; ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		EmbedRow* rows = mRows.begin() + jnt.rowStart;
		PxVec3 subLin(0.0f);
		PxVec3 subAng(0.0f);
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;
			if (row.flags & eROW_OUTPUT_FORCE)
			{
				PxReal force = row.lambda;
				if (row.flags & eROW_DRIVE)
				{
					const PxReal pen = computeDriveRowPenalty(row);
					force = PxClamp(pen * evalRowC(jnt, r, NULL, NULL, PX_MAX_U32), row.minLambda, row.maxLambda);
				}
				const PxReal imp = -force * stepDt;
				subLin += row.jLinA * imp;
				subAng += row.jAngA * imp;
			}
		}
		subAng -= jnt.body0WorldOffset.cross(subLin);
		jnt.accumLinImpulse += subLin;
		jnt.accumAngImpulse += subAng;

		if (substepIdx == 0u)
		{
			jnt.substep0NbRows = jnt.nbRows;
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
				rows[r].substep0Lambda = rows[r].lambda;
			mSubstep0Captured = true;
		}
	}
}

void AvbdEmbeddedIslandBlock::solveSubstepTGSParallel(
	PxTGSSolverBodyVel* solverVels,
	const PxTGSSolverBodyTxInertia* solverTxInertias,
	PxReal stepDt,
	PxReal totalDt,
	PxU32 substepIdx,
	PxU32 posIters,
	bool externalForcesEverySubstep,
	PxReal lengthScale,
	PxU32& ioSlotCursor)
{
	PX_UNUSED(posIters);
	PX_UNUSED(externalForcesEverySubstep);
	if (mJoints.empty() || stepDt <= 0.0f)
		return;

	const PxReal invH = 1.0f / stepDt;
	const PxReal invH2 = invH * invH;
	const PxReal tStart = PxReal(substepIdx) * stepDt;
	const PxReal tEnd = PxReal(substepIdx + 1u) * stepDt;
	const PxU32 nbBodies = mBodies.size();
	const PxU32 nbJoints = mJoints.size();
	const PxU32 nbColors = mColorOffsets.size() - 1u;
	const PxReal safeScale = PxMax(lengthScale, 1.0e-3f);
	const PxReal lengthScaleSq = lengthScale * lengthScale;
	const PxReal tol = 1.0e-4f * safeScale;
	const PxReal tolSq = tol * tol;
	const PxReal relLinRefThreshSq = (5.0e-3f * safeScale) * (5.0e-3f * safeScale);
	const PxReal rotRefThreshSq = 0.015f * 0.015f;
	const PxReal stepScale = (stepDt > 0.0f && totalDt > stepDt) ? (totalDt / stepDt) : 1.0f;
	const PxReal beta = (AVBD_EMBED_BETA / PxMax(lengthScale, 1.0e-6f)) * stepScale;
	const PxU32 nbSweeps = (substepIdx == 0u) ? mSweepsSubstep0 : mSweepsPerSubstep;
	const PxU32 primalPasses = 1u;
	const PxU32* colorOffs = mColorOffsets.begin();
	const PxU32* coloredBodies = mColoredBodies.begin();
	PxU8* dirty = mBodyDirty.begin();

	auto runPhase = [&](PxU32 totalWork, PxU32 chunk, auto&& fn) -> CoopSlot&
	{
		PX_ASSERT(ioSlotCursor < mCoopSlots.size());
		CoopSlot& s = mCoopSlots[ioSlotCursor++];
		if (totalWork > 0u)
		{
			for (;;)
			{
				const PxI32 start = PxAtomicAdd(&s.cursor, PxI32(chunk)) - PxI32(chunk);
				if (start >= PxI32(totalWork))
					break;
				const PxU32 lo = PxU32(start);
				const PxU32 hi = PxMin(lo + chunk, totalWork);
				fn(lo, hi, s);
				PxMemoryBarrier();
				PxAtomicAdd(&s.done, PxI32(hi - lo));
			}
			waitForCoopDone(&s.done, PxI32(totalWork));
		}
		return s;
	};

	// Phase 1: Pull TGS substep poses + selective body dirty sync.
	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			if (b.isDynamic)
			{
				const PxTGSSolverBodyVel& sv = solverVels[b.solverIdx];
				const PxTGSSolverBodyTxInertia& txI = solverTxInertias[b.solverIdx];
				const PxQuat newQStart = (txI.deltaBody2WorldQ * b.frameStartPose.q).getNormalized();
				if (!(newQStart == b.qStart))
				{
					b.qStart = newQStart;
					b.worldInertia0 = computeWorldInertiaFromBody(b.bodyInertia, b.qStart);
					b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
				}
				b.pStart = txI.body2WorldP;
				const PxVec3 vTgs = sv.linearVelocity;
				const PxVec3 wTgs = txI.sqrtInvInertia * sv.angularVelocity;
				b.pHat = b.pStart + vTgs * stepDt;
				b.qHat = integrateQuatExact(b.qStart, wTgs, stepDt);
				b.p = b.pHat;
				b.q = b.qHat;
				syncBodyCachedDeltas(b);
				const bool rotDirty = b.dAngLin.magnitudeSquared() > rotRefThreshSq;
				dirty[i] = PxU8(rotDirty ? 1u : 0u);
				if (rotDirty)
				{
					b.pLin = b.p;
					b.qLin = b.q;
					syncBodyCachedDeltas(b);
				}
			}
			else if (b.isKinematic)
			{
				b.pStart = b.frameStartPose.p + b.kinLinVel * tStart;
				b.qStart = integrateQuatExact(b.frameStartPose.q, b.kinAngVel, tStart);
				b.pHat = b.frameStartPose.p + b.kinLinVel * tEnd;
				b.qHat = integrateQuatExact(b.frameStartPose.q, b.kinAngVel, tEnd);
				b.p = b.pHat;
				b.q = b.qHat;
				syncBodyCachedDeltas(b);
				const bool rotDirty = b.dAngLin.magnitudeSquared() > rotRefThreshSq;
				dirty[i] = PxU8(rotDirty ? 1u : 0u);
				if (rotDirty)
				{
					b.pLin = b.p;
					b.qLin = b.q;
					syncBodyCachedDeltas(b);
				}
			}
			else
			{
				dirty[i] = 0u;
			}
		}
	});

	// Phase 2: Substep lambda reset & entry refresh.
	if (substepIdx > 0u && mHasFiniteSpring)
	{
		runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
		{
			for (PxU32 i = lo; i < hi; ++i)
			{
				mBodies[i].p = mBodies[i].pStart;
				mBodies[i].q = mBodies[i].qStart;
				mBodies[i].pLin = mBodies[i].pStart;
				mBodies[i].qLin = mBodies[i].qStart;
				syncBodyCachedDeltas(mBodies[i]);
			}
		});
		runPhase(nbJoints, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
		{
			for (PxU32 j = lo; j < hi; ++j)
			{
				EmbedRow* rows = mRows.begin() + mJoints[j].rowStart;
				for (PxU32 r = 0; r < mJoints[j].nbRows; ++r)
					if (!(rows[r].flags & eROW_DRIVE))
						rows[r].lambda = 0.0f;
				refreshJoint(j, stepDt, totalDt, true, true, true);
			}
		});
		runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
		{
			for (PxU32 i = lo; i < hi; ++i)
			{
				if (mBodies[i].isDynamic || mBodies[i].isKinematic)
				{
					mBodies[i].p = mBodies[i].pHat;
					mBodies[i].q = mBodies[i].qHat;
					mBodies[i].pLin = mBodies[i].p;
					mBodies[i].qLin = mBodies[i].q;
					syncBodyCachedDeltas(mBodies[i]);
				}
				dirty[i] = 1u;
			}
		});
		runPhase(nbJoints, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
		{
			for (PxU32 j = lo; j < hi; ++j)
				refreshJoint(j, stepDt, totalDt, false, true, true);
		});
	}
	else
	{
		runPhase(nbJoints, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
		{
			for (PxU32 j = lo; j < hi; ++j)
			{
				EmbedJoint& jnt = mJoints[j];
				if (substepIdx > 0u)
				{
					EmbedRow* rows = mRows.begin() + jnt.rowStart;
					for (PxU32 r = 0; r < jnt.nbRows; ++r)
						if (!(rows[r].flags & eROW_DRIVE))
							rows[r].lambda = 0.0f;
				}
				const bool dA = (jnt.bodyA < nbBodies) ? (dirty[jnt.bodyA] != 0u) : false;
				const bool dB = (jnt.bodyB < nbBodies) ? (dirty[jnt.bodyB] != 0u) : false;
				bool needJ = dA || dB;
				if (!needJ && !jnt.pointLock)
				{
					const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
					const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
					if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
						needJ = true;
				}
				if (needJ)
					refreshJoint(j, stepDt, totalDt, false, dA, dB);
			}
		});
	}

	// Phase 3: Graph-colored cooperative primal-dual sweeps.
	const PxU32 sweepBaseSlot = ioSlotCursor;
	const PxU32 colorSlotsPerSweep = primalPasses * nbColors;
	const PxU32 slotsPerSweep = colorSlotsPerSweep + 2u;
	for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
	{
		ioSlotCursor = sweepBaseSlot + sweep * slotsPerSweep;
		// Record maxStep across all colors into the sweep's dual slot flag inside each
		// color phase (before PxAtomicAdd(&s.done)) so every worker observes the final max.
		CoopSlot& syncSlotRef = mCoopSlots[ioSlotCursor + colorSlotsPerSweep];
		CoopSlot& dualSlotRef = mCoopSlots[ioSlotCursor + colorSlotsPerSweep + 1u];
		for (PxU32 pass = 0; pass < primalPasses; ++pass)
		{
			const bool reverseColors = (((sweep + pass) & 1u) != 0u);
			const bool isLastPass = (pass + 1u == primalPasses);
			for (PxU32 ci = 0; ci < nbColors; ++ci)
			{
				const PxU32 c = reverseColors ? (nbColors - 1u - ci) : ci;
				const PxU32 cStart = colorOffs[c];
				const PxU32 cCount = colorOffs[c + 1u] - cStart;
				runPhase(cCount, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
				{
					PxReal chunkMax = 0.0f;
					bool chunkDirty = false;
					for (PxU32 k = lo; k < hi; ++k)
					{
						const PxU32 bi = coloredBodies[cStart + k];
						const PxReal stepErrSq = solveBodyPrimal(bi, invH2, lengthScaleSq);
						chunkMax = PxMax(chunkMax, stepErrSq);
						if (isLastPass)
						{
							const bool rotDirty = mBodies[bi].dAngLin.magnitudeSquared() > rotRefThreshSq;
							dirty[bi] = PxU8(rotDirty ? 1u : 0u);
							if (rotDirty)
								chunkDirty = true;
						}
					}
					if (isLastPass && chunkDirty && syncSlotRef.flag == 0)
						PxAtomicExchange(&syncSlotRef.flag, 1);
					if (chunkMax > 0.0f)
						atomicMaxFloat(&dualSlotRef.flag, chunkMax);
				});
			}
		}
		// Sync linearization points ONLY if at least one dynamic body rotated past threshold.
		if (syncSlotRef.flag != 0)
		{
			runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
			{
				for (PxU32 i = lo; i < hi; ++i)
				{
					if (!mBodies[i].isDynamic)
						dirty[i] = 0u;
					else if (dirty[i])
					{
						EmbedBody& b = mBodies[i];
						b.pLin = b.p;
						b.qLin = b.q;
						syncBodyCachedDeltas(b);
					}
				}
			});
		}
		else
		{
			ioSlotCursor++;
		}

		CoopSlot& dualSlot = runPhase(nbJoints, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot& slot)
		{
			PxReal chunkMaxErr = 0.0f;
			for (PxU32 j = lo; j < hi; ++j)
			{
				const EmbedJoint& jnt = mJoints[j];
				const bool dA = (jnt.bodyA < nbBodies && mBodies[jnt.bodyA].isDynamic) ? (dirty[jnt.bodyA] != 0u) : false;
				const bool dB = (jnt.bodyB < nbBodies && mBodies[jnt.bodyB].isDynamic) ? (dirty[jnt.bodyB] != 0u) : false;
				bool needJ = dA || dB;
				if (!needJ && !jnt.pointLock)
				{
					const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
					const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
					if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
						needJ = true;
				}
				if (needJ)
					refreshJoint(j, stepDt, totalDt, false, dA, dB);
				const PxReal err = updateJointDual(j, invH2, beta);
				chunkMaxErr = PxMax(chunkMaxErr, err);
			}
			if (chunkMaxErr > 0.0f)
				atomicMaxFloat(&slot.maxBits, chunkMaxErr);
		});

		const PxReal maxErr = loadAtomicMaxFloat(&dualSlot.maxBits);
		const PxReal maxStepSq = loadAtomicMaxFloat(&dualSlot.flag);
		if ((sweep >= 1u || substepIdx > 0u) && maxErr <= tol && maxStepSq <= tolSq)
			break;
	}
	ioSlotCursor = sweepBaseSlot + nbSweeps * slotsPerSweep;

	// Phase 4: Writeback solver velocities in parallel.
	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			if (!b.isDynamic)
				continue;
			PxVec3 vNew = (b.p - b.pStart) * invH;
			PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
			applyLockFlagsToVel(b.lockFlags, vNew, wNew);
			if (vNew.isFinite() && wNew.isFinite())
			{
				solverVels[b.solverIdx].linearVelocity = vNew;
				solverVels[b.solverIdx].angularVelocity = b.sqrtInertia0 * wNew;
			}
		}
	});

	// Phase 5: Accumulate substep reaction impulses and capture substep 0 warm-start in parallel.
	runPhase(nbJoints, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
	{
		for (PxU32 j = lo; j < hi; ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			PxVec3 subLin(0.0f);
			PxVec3 subAng(0.0f);
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				const EmbedRow& row = rows[r];
				if (row.flags & eROW_INACTIVE)
					continue;
				if (row.flags & eROW_OUTPUT_FORCE)
				{
					PxReal force = row.lambda;
					if (row.flags & eROW_DRIVE)
					{
						const PxReal pen = computeDriveRowPenalty(row);
						force = PxClamp(pen * evalRowC(jnt, r, NULL, NULL, PX_MAX_U32), row.minLambda, row.maxLambda);
					}
					const PxReal imp = -force * stepDt;
					subLin += row.jLinA * imp;
					subAng += row.jAngA * imp;
				}
			}
			subAng -= jnt.body0WorldOffset.cross(subLin);
			jnt.accumLinImpulse += subLin;
			jnt.accumAngImpulse += subAng;

			if (substepIdx == 0u)
			{
				jnt.substep0NbRows = jnt.nbRows;
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
					rows[r].substep0Lambda = rows[r].lambda;
			}
		}
		if (substepIdx == 0u && lo == 0u)
			mSubstep0Captured = true;
	});
}

bool AvbdEmbeddedIslandBlock::runVelProjectionSweeps(PxReal h, PxU32 nbSweeps)
{
	if (mJoints.empty() || h <= 0.0f)
		return false;
	const PxReal invH2 = 1.0f / (h * h);
	const PxU32 nbBodies = mBodies.size();
	const PxU32 nbJoints = mJoints.size();

	PxU32 totalRows = 0u;
	for (PxU32 j = 0; j < nbJoints; ++j)
		totalRows += mJoints[j].nbRows;
	mSavedRowsScratch.resizeUninitialized(totalRows);
	SavedRowState* saved = mSavedRowsScratch.begin();

	PxU32 rowCursor = 0u;
	PxReal initMaxVelC = 0.0f;
	for (PxU32 j = 0; j < nbJoints; ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		EmbedRow* rows = mRows.begin() + jnt.rowStart;
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			EmbedRow& row = rows[r];
			SavedRowState& sv = saved[rowCursor++];
			sv.C0 = row.C0;
			sv.CLin = row.CLin;
			sv.lambda = row.lambda;
			sv.rho = row.rho;
			sv.minLambda = row.minLambda;
			sv.maxLambda = row.maxLambda;
			sv.driveK = row.driveStiffness;
			sv.driveBaseForce = row.driveBaseForce;
			sv.cachedInvMobility = row.cachedInvMobility;
			sv.flags = row.flags;

			if (row.flags & eROW_INACTIVE)
				continue;

			if (row.flags & eROW_DRIVE)
			{
				row.driveStiffness = 0.0f;
				row.driveBaseForce = 0.0f;
				row.flags &= ~PxU8(eROW_FINITE_SPRING);
				if (!(row.driveDampingOverDt > 0.0f))
					row.flags |= eROW_INACTIVE;
				else
					initMaxVelC = PxMax(initMaxVelC, PxAbs(evalRowC(jnt, r, NULL, NULL, PX_MAX_U32)));
			}
			else if (row.flags & eROW_UNILATERAL)
			{
				const PxReal activeLoad = jnt.isPgsMode ? row.accumLambda : row.lambda;
				if (PxAbs(activeLoad) <= 1.0e-6f)
					row.flags |= eROW_INACTIVE;
				row.C0 = 0.0f;
				row.CLin = 0.0f;
				row.lambda = 0.0f;
				row.rho = 0.0f;
				row.minLambda = row.origMinLambda;
				row.maxLambda = row.origMaxLambda;
				if (!(row.flags & eROW_INACTIVE))
				{
					const PxReal velC = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
					initMaxVelC = PxMax(initMaxVelC, (row.flags & eROW_UNILATERAL_UPPER) ? PxMax(0.0f, velC) : PxMax(0.0f, -velC));
				}
			}
			else
			{
				row.flags &= ~PxU8(eROW_POINT_LOCK);
				row.C0 = 0.0f;
				row.CLin = 0.0f;
				row.lambda = 0.0f;
				row.rho = 0.0f;
				row.minLambda = row.origMinLambda;
				row.maxLambda = row.origMaxLambda;
				initMaxVelC = PxMax(initMaxVelC, PxAbs(evalRowC(jnt, r, NULL, NULL, PX_MAX_U32)));
			}
		}
	}

	const bool modified = (initMaxVelC > 1.0e-5f);
	if (modified)
	{
		for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
		{
			PxReal maxStep = 0.0f;
			for (PxU32 bi = 0; bi < nbBodies; ++bi)
			{
				if (mBodies[bi].isDynamic)
				{
					const PxReal stepErr = solveBodyPrimal(bi, invH2, 1.0f);
					maxStep = PxMax(maxStep, stepErr);
				}
			}
			PxReal maxVelC = 0.0f;
			for (PxU32 j = 0; j < nbJoints; ++j)
			{
				EmbedJoint& jnt = mJoints[j];
				EmbedRow* rows = mRows.begin() + jnt.rowStart;
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					EmbedRow& row = rows[r];
					if (row.flags & (eROW_INACTIVE | eROW_DRIVE))
						continue;
					const PxReal C = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
					const PxReal errC = (row.flags & eROW_UNILATERAL)
						? ((row.flags & eROW_UNILATERAL_UPPER) ? PxMax(0.0f, C) : PxMax(0.0f, -C))
						: PxAbs(C);
					maxVelC = PxMax(maxVelC, errC);
					PxReal dualStep = row.rho;
					(void)computeHardRowPenalty(row, invH2, &dualStep);
					row.lambda = PxClamp(row.lambda + dualStep * C, row.minLambda, row.maxLambda);
				}
			}
			if (maxVelC <= 1.0e-5f && maxStep <= 1.0e-10f)
				break;
		}
	}

	rowCursor = 0u;
	for (PxU32 j = 0; j < nbJoints; ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		EmbedRow* rows = mRows.begin() + jnt.rowStart;
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			EmbedRow& row = rows[r];
			const SavedRowState& sv = saved[rowCursor++];
			row.C0 = sv.C0;
			row.CLin = sv.CLin;
			row.lambda = sv.lambda;
			row.rho = sv.rho;
			row.minLambda = sv.minLambda;
			row.maxLambda = sv.maxLambda;
			row.driveStiffness = sv.driveK;
			row.driveBaseForce = sv.driveBaseForce;
			row.cachedInvMobility = sv.cachedInvMobility;
			row.flags = sv.flags;
		}
	}
	return modified;
}

void AvbdEmbeddedIslandBlock::runVelProjectionSweepsParallel(PxReal h, PxU32 nbSweeps, PxU32& ioSlotCursor, bool& outModified)
{
	outModified = false;
	if (mJoints.empty() || h <= 0.0f)
		return;
	const PxReal invH2 = 1.0f / (h * h);
	const PxU32 nbJoints = mJoints.size();
	const PxU32 nbColors = mColorOffsets.size() - 1u;
	const PxU32* colorOffs = mColorOffsets.begin();
	const PxU32* coloredBodies = mColoredBodies.begin();

	auto runPhase = [&](PxU32 totalWork, PxU32 chunk, auto&& fn) -> CoopSlot&
	{
		PX_ASSERT(ioSlotCursor < mCoopSlots.size());
		CoopSlot& s = mCoopSlots[ioSlotCursor++];
		if (totalWork > 0u)
		{
			for (;;)
			{
				const PxI32 start = PxAtomicAdd(&s.cursor, PxI32(chunk)) - PxI32(chunk);
				if (start >= PxI32(totalWork))
					break;
				const PxU32 lo = PxU32(start);
				const PxU32 hi = PxMin(lo + chunk, totalWork);
				fn(lo, hi, s);
				PxMemoryBarrier();
				PxAtomicAdd(&s.done, PxI32(hi - lo));
			}
			waitForCoopDone(&s.done, PxI32(totalWork));
		}
		return s;
	};

	// Save rows once via 1-item slot (only a few hundred rows, < 2 us).
	CoopSlot& prepSlot = runPhase(1u, 1u, [&](PxU32, PxU32, CoopSlot& slot)
	{
		PxU32 totalRows = 0u;
		for (PxU32 j = 0; j < nbJoints; ++j)
			totalRows += mJoints[j].nbRows;
		mSavedRowsScratch.resizeUninitialized(totalRows);
		SavedRowState* saved = mSavedRowsScratch.begin();
		PxU32 rowCursor = 0u;
		PxReal initMaxVelC = 0.0f;
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				EmbedRow& row = rows[r];
				SavedRowState& sv = saved[rowCursor++];
				sv.C0 = row.C0; sv.CLin = row.CLin; sv.lambda = row.lambda; sv.rho = row.rho;
				sv.minLambda = row.minLambda; sv.maxLambda = row.maxLambda;
				sv.driveK = row.driveStiffness; sv.driveBaseForce = row.driveBaseForce;
				sv.cachedInvMobility = row.cachedInvMobility; sv.flags = row.flags;
				if (row.flags & eROW_INACTIVE)
					continue;
				if (row.flags & eROW_DRIVE)
				{
					row.driveStiffness = 0.0f;
					row.driveBaseForce = 0.0f;
					row.flags &= ~PxU8(eROW_FINITE_SPRING);
					if (!(row.driveDampingOverDt > 0.0f))
						row.flags |= eROW_INACTIVE;
					else
						initMaxVelC = PxMax(initMaxVelC, PxAbs(evalRowC(jnt, r, NULL, NULL, PX_MAX_U32)));
				}
				else if (row.flags & eROW_UNILATERAL)
				{
					const PxReal activeLoad = jnt.isPgsMode ? row.accumLambda : row.lambda;
					if (PxAbs(activeLoad) <= 1.0e-6f)
						row.flags |= eROW_INACTIVE;
					row.C0 = 0.0f; row.CLin = 0.0f; row.lambda = 0.0f; row.rho = 0.0f;
					row.minLambda = row.origMinLambda; row.maxLambda = row.origMaxLambda;
					if (!(row.flags & eROW_INACTIVE))
					{
						const PxReal velC = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
						initMaxVelC = PxMax(initMaxVelC, (row.flags & eROW_UNILATERAL_UPPER) ? PxMax(0.0f, velC) : PxMax(0.0f, -velC));
					}
				}
				else
				{
					row.flags &= ~PxU8(eROW_POINT_LOCK);
					row.C0 = 0.0f; row.CLin = 0.0f; row.lambda = 0.0f; row.rho = 0.0f;
					row.minLambda = row.origMinLambda; row.maxLambda = row.origMaxLambda;
					initMaxVelC = PxMax(initMaxVelC, PxAbs(evalRowC(jnt, r, NULL, NULL, PX_MAX_U32)));
				}
			}
		}
		slot.flag = (initMaxVelC > 1.0e-5f) ? 1 : 0;
	});

	outModified = (prepSlot.flag != 0);
	const PxU32 sweepBaseSlot = ioSlotCursor;
	const PxU32 slotsPerSweep = nbColors + 1u;
	if (outModified)
	{
		for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
		{
			ioSlotCursor = sweepBaseSlot + sweep * slotsPerSweep;
			CoopSlot& dualSlotRef = mCoopSlots[ioSlotCursor + nbColors];
			for (PxU32 c = 0; c < nbColors; ++c)
			{
				const PxU32 cStart = colorOffs[c];
				const PxU32 cCount = colorOffs[c + 1u] - cStart;
				runPhase(cCount, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
				{
					PxReal chunkMax = 0.0f;
					for (PxU32 k = lo; k < hi; ++k)
						chunkMax = PxMax(chunkMax, solveBodyPrimal(coloredBodies[cStart + k], invH2, 1.0f));
					if (chunkMax > 0.0f)
						atomicMaxFloat(&dualSlotRef.flag, chunkMax);
				});
			}
			CoopSlot& dualSlot = runPhase(nbJoints, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot& slot)
			{
				PxReal chunkMaxVel = 0.0f;
				for (PxU32 j = lo; j < hi; ++j)
				{
					EmbedJoint& jnt = mJoints[j];
					EmbedRow* rows = mRows.begin() + jnt.rowStart;
					for (PxU32 r = 0; r < jnt.nbRows; ++r)
					{
						EmbedRow& row = rows[r];
						if (row.flags & (eROW_INACTIVE | eROW_DRIVE))
							continue;
						const PxReal C = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
						const PxReal errC = (row.flags & eROW_UNILATERAL)
							? ((row.flags & eROW_UNILATERAL_UPPER) ? PxMax(0.0f, C) : PxMax(0.0f, -C))
							: PxAbs(C);
						chunkMaxVel = PxMax(chunkMaxVel, errC);
						PxReal dualStep = row.rho;
						(void)computeHardRowPenalty(row, invH2, &dualStep);
						row.lambda = PxClamp(row.lambda + dualStep * C, row.minLambda, row.maxLambda);
					}
				}
				if (chunkMaxVel > 0.0f)
					atomicMaxFloat(&slot.maxBits, chunkMaxVel);
			});
			if (loadAtomicMaxFloat(&dualSlot.maxBits) <= 1.0e-5f && loadAtomicMaxFloat(&dualSlot.flag) <= 1.0e-10f)
				break;
		}
	}
	ioSlotCursor = sweepBaseSlot + nbSweeps * slotsPerSweep;

	runPhase(1u, 1u, [&](PxU32, PxU32, CoopSlot&)
	{
		const SavedRowState* saved = mSavedRowsScratch.begin();
		PxU32 rowCursor = 0u;
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				EmbedRow& row = rows[r];
				const SavedRowState& sv = saved[rowCursor++];
				row.C0 = sv.C0; row.CLin = sv.CLin; row.lambda = sv.lambda; row.rho = sv.rho;
				row.minLambda = sv.minLambda; row.maxLambda = sv.maxLambda;
				row.driveStiffness = sv.driveK; row.driveBaseForce = sv.driveBaseForce;
				row.cachedInvMobility = sv.cachedInvMobility; row.flags = sv.flags;
			}
		}
	});
}

void AvbdEmbeddedIslandBlock::solveVelIterTGS(
	PxTGSSolverBodyVel* solverVels,
	const PxTGSSolverBodyTxInertia* solverTxInertias,
	PxReal stepDt)
{
	if (mJoints.empty() || stepDt <= 0.0f)
		return;

	const PxReal invH = 1.0f / stepDt;
	const PxReal invH2 = invH * invH;
	const PxU32 nbBodies = mBodies.size();

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (b.isDynamic)
		{
			const PxTGSSolverBodyVel& sv = solverVels[b.solverIdx];
			const PxTGSSolverBodyTxInertia& txI = solverTxInertias[b.solverIdx];
			const PxQuat newQStart = (txI.deltaBody2WorldQ * b.frameStartPose.q).getNormalized();
			if (!(newQStart == b.qStart))
			{
				b.qStart = newQStart;
				b.worldInertia0 = computeWorldInertiaFromInv(b.invInertia, b.qStart);
				b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
			}
			b.pStart = txI.body2WorldP;
			b.pLin = b.pStart;
			b.qLin = b.qStart;
			const PxVec3 vTgs = sv.linearVelocity;
			const PxVec3 wTgs = txI.sqrtInvInertia * sv.angularVelocity;
			b.pHat = b.pStart + vTgs * stepDt;
			b.qHat = integrateQuatExact(b.qStart, wTgs, stepDt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
		}
		else if (b.isKinematic)
		{
			b.pStart = b.p;
			b.qStart = b.q;
			b.pLin = b.p;
			b.qLin = b.q;
			b.pHat = b.p + b.kinLinVel * stepDt;
			b.qHat = integrateQuatExact(b.q, b.kinAngVel, stepDt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
		}
	}

	const bool modified = runVelProjectionSweeps(stepDt, 4u);

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (b.isDynamic)
		{
			if (modified)
			{
				PxVec3 vNew = (b.p - b.pStart) * invH;
				PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
				applyLockFlagsToVel(b.lockFlags, vNew, wNew);
				if (vNew.isFinite() && wNew.isFinite())
				{
					solverVels[b.solverIdx].linearVelocity = vNew;
					solverVels[b.solverIdx].angularVelocity = b.sqrtInertia0 * wNew;
				}
			}
			b.p = b.pStart;
			b.q = b.qStart;
			syncBodyCachedDeltas(b);
		}
		else if (b.isKinematic)
		{
			b.p = b.pStart;
			b.q = b.qStart;
			syncBodyCachedDeltas(b);
		}
	}
}

void AvbdEmbeddedIslandBlock::solveVelIterTGSParallel(
	PxTGSSolverBodyVel* solverVels,
	const PxTGSSolverBodyTxInertia* solverTxInertias,
	PxReal stepDt,
	PxU32& ioSlotCursor)
{
	if (mJoints.empty() || stepDt <= 0.0f)
		return;

	const PxReal invH = 1.0f / stepDt;
	const PxReal invH2 = invH * invH;
	const PxU32 nbBodies = mBodies.size();

	auto runPhase = [&](PxU32 totalWork, PxU32 chunk, auto&& fn)
	{
		PX_ASSERT(ioSlotCursor < mCoopSlots.size());
		CoopSlot& s = mCoopSlots[ioSlotCursor++];
		if (totalWork > 0u)
		{
			for (;;)
			{
				const PxI32 start = PxAtomicAdd(&s.cursor, PxI32(chunk)) - PxI32(chunk);
				if (start >= PxI32(totalWork))
					break;
				const PxU32 lo = PxU32(start);
				const PxU32 hi = PxMin(lo + chunk, totalWork);
				fn(lo, hi);
				PxMemoryBarrier();
				PxAtomicAdd(&s.done, PxI32(hi - lo));
			}
			waitForCoopDone(&s.done, PxI32(totalWork));
		}
	};

	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			if (b.isDynamic)
			{
				const PxTGSSolverBodyVel& sv = solverVels[b.solverIdx];
				const PxTGSSolverBodyTxInertia& txI = solverTxInertias[b.solverIdx];
				const PxQuat newQStart = (txI.deltaBody2WorldQ * b.frameStartPose.q).getNormalized();
				if (!(newQStart == b.qStart))
				{
					b.qStart = newQStart;
					b.worldInertia0 = computeWorldInertiaFromBody(b.bodyInertia, b.qStart);
					b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
				}
				b.pStart = txI.body2WorldP;
				b.pLin = b.pStart;
				b.qLin = b.qStart;
				const PxVec3 vTgs = sv.linearVelocity;
				const PxVec3 wTgs = txI.sqrtInvInertia * sv.angularVelocity;
				b.pHat = b.pStart + vTgs * stepDt;
				b.qHat = integrateQuatExact(b.qStart, wTgs, stepDt);
				b.p = b.pHat;
				b.q = b.qHat;
				syncBodyCachedDeltas(b);
			}
			else if (b.isKinematic)
			{
				b.pStart = b.p;
				b.qStart = b.q;
				b.pLin = b.p;
				b.qLin = b.q;
				b.pHat = b.p + b.kinLinVel * stepDt;
				b.qHat = integrateQuatExact(b.q, b.kinAngVel, stepDt);
				b.p = b.pHat;
				b.q = b.qHat;
				syncBodyCachedDeltas(b);
			}
		}
	});

	bool modified = false;
	runVelProjectionSweepsParallel(stepDt, 4u, ioSlotCursor, modified);

	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			if (b.isDynamic)
			{
				if (modified)
				{
					PxVec3 vNew = (b.p - b.pStart) * invH;
					PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
					applyLockFlagsToVel(b.lockFlags, vNew, wNew);
					if (vNew.isFinite() && wNew.isFinite())
					{
						solverVels[b.solverIdx].linearVelocity = vNew;
						solverVels[b.solverIdx].angularVelocity = b.sqrtInertia0 * wNew;
					}
				}
				b.p = b.pStart;
				b.q = b.qStart;
				syncBodyCachedDeltas(b);
			}
			else if (b.isKinematic)
			{
				b.p = b.pStart;
				b.q = b.qStart;
				syncBodyCachedDeltas(b);
			}
		}
	});
}

void AvbdEmbeddedIslandBlock::prepareFramePGS(
	const PxSolverBody* solverBodyPoolBase,
	const PxSolverBodyData* solverBodyDataPool,
	PxReal dt,
	PxU32 posIters,
	PxU32 velIters,
	PxReal lengthScale,
	AvbdEmbeddedHistoryCache* historyCache)
{
	PX_UNUSED(solverBodyPoolBase);
	PX_UNUSED(lengthScale);

	mBodies.forceSize_Unsafe(0);
	mJoints.forceSize_Unsafe(0);
	mRows.forceSize_Unsafe(0);
	mSolverIdxToLocal.clear();
	mAllPointLock = false;
	mSubstep0Captured = false;
	mHasFiniteSpring = false;
	mHasClosedLoopMultiDofComp = false;
	mParallelWorkerSuggestion = 1u;

	if (mPendingJoints.empty() || dt <= 0.0f)
		return;

	const PxU32 safePos = PxMax(posIters, 1u);
	mSweepsSubstep0 = PxClamp(64u / PxMax(safePos >> 1, 1u), 10u, 20u);
	mSweepsPerSubstep = PxClamp(24u / PxMax(safePos >> 1, 1u), 3u, 6u);

	mJoints.reserve(mPendingJoints.size());
	const PxTransform idt(PxIdentity);

	for (PxU32 p = 0; p < mPendingJoints.size(); ++p)
	{
		const PendingJoint& pj = mPendingJoints[p];
		const Constraint* c = pj.constraint;
		if (!c || !c->solverPrep)
			continue;

		const auto registerEndpoint = [&](PxU32 solverIdx, const PxsBodyCore* core, const PxsRigidBody* rigid, PxTransform& outStaticPose) -> PxU32
		{
			if (solverIdx == 0u || !core)
			{
				outStaticPose = rigid ? rigid->getPose() : idt;
				return PX_MAX_U32;
			}
			outStaticPose = idt;
			const PxSolverBodyData& sd = solverBodyDataPool[solverIdx];
			const bool isKin = core->isKinematic() || (core->fixedBaseLink != 0);
			const bool isDyn = !isKin && (sd.invMass > 0.0f);
			return findOrAddBody(solverIdx, core, sd.body2World, sd.invMass, core->inverseInertia,
				core->lockFlags, isDyn, isKin, sd.linearVelocity, sd.angularVelocity);
		};

		EmbedJoint& jnt = *mJoints.insert();
		PxMemZero(&jnt, sizeof(jnt));
		jnt.constraint = c;
		jnt.bodyA = registerEndpoint(pj.solverIdxA, c->bodyCore0, c->body0, jnt.staticPoseA);
		jnt.bodyB = registerEndpoint(pj.solverIdxB, c->bodyCore1, c->body1, jnt.staticPoseB);
		jnt.invMassScale[0] = jnt.invMassScale[1] = jnt.invMassScale[2] = jnt.invMassScale[3] = 1.0f;
		jnt.isPgsMode = true;
	}

	if (mJoints.empty())
		return;

	buildIncidenceAndColoring(posIters, velIters, true);

	const PxReal invH2 = 1.0f / (dt * dt);
	const PxU32 nbBodies = mBodies.size();
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		b.massInvH2 = (b.isDynamic && b.invMass > 0.0f) ? (invH2 / b.invMass) : 0.0f;
		b.inertiaWorldInvH2 = b.isDynamic ? (b.worldInertia0 * invH2) : PxMat33(PxZero);
		b.prevAvbdDv = PxVec3(0.0f);
		b.prevAvbdDw = PxVec3(0.0f);
		if (b.isKinematic)
		{
			b.pStart = b.frameStartPose.p;
			b.qStart = b.frameStartPose.q;
			b.pHat = b.pStart + b.kinLinVel * dt;
			b.qHat = integrateQuatExact(b.qStart, b.kinAngVel, dt);
			b.p = b.pStart;
			b.q = b.qStart;
			b.pLin = b.pStart;
			b.qLin = b.qStart;
		}
	}

	const bool parallelMode = canSolveParallel();
	mRows.reserve(mJoints.size() * (parallelMode ? AVBD_EMBED_MAX_ROWS : 8u));
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		AvbdEmbeddedJointHistory hist;
		const bool hasHist = historyCache && historyCache->find(jnt.constraint, hist) &&
			hist.bodyCore0 == jnt.constraint->bodyCore0 && hist.bodyCore1 == jnt.constraint->bodyCore1;
		const PxU32 cap = parallelMode ? AVBD_EMBED_MAX_ROWS
			: (hasHist ? PxClamp(hist.nbRows + 2u, 6u, AVBD_EMBED_MAX_ROWS) : 10u);
		const PxU32 start = mRows.size();
		mRows.resizeUninitialized(start + cap);
		jnt.rowStart = start;
		jnt.rowCapacity = cap;
		if (hasHist)
		{
			const PxU32 nb = PxMin(hist.nbRows, cap);
			jnt.nbRows = nb;
			jnt.pointLocalA = hist.pointLocalA;
			jnt.pointLocalB = hist.pointLocalB;
			jnt.pointLock = hist.pointLock;
			jnt.pointInitialized = hist.pointInitialized;
			EmbedRow* rows = mRows.begin() + start;
			for (PxU32 r = 0; r < nb; ++r)
			{
				PxMemZero(&rows[r], sizeof(EmbedRow));
				rows[r].lambda = 0.0f;
				rows[r].rho = PxClamp(hist.rho[r] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
			}
		}
		refreshJoint(j, dt, dt, true, true, true);
	}

	// Detect closed-loop multi-DOF mechanisms (e.g. scissor lifts, dense trusses) in PGS
	// so full-dt single-step PGS retains adequate convergence sweeps under heavy loads.
	mCompJoints.resizeUninitialized(nbBodies);
	mCompMultiDof.resizeUninitialized(nbBodies);
	if (nbBodies)
	{
		PxMemZero(mCompJoints.begin(), nbBodies * sizeof(PxU32));
		PxMemZero(mCompMultiDof.begin(), nbBodies);
	}
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		const PxU32 dynB = (jnt.bodyA < nbBodies && mBodies[jnt.bodyA].isDynamic) ? jnt.bodyA
			: ((jnt.bodyB < nbBodies && mBodies[jnt.bodyB].isDynamic) ? jnt.bodyB : PX_MAX_U32);
		if (dynB == PX_MAX_U32)
			continue;
		const PxU32 comp = mCompParent[dynB];
		mCompJoints[comp]++;
		if (jnt.nbRows > 3u)
			mCompMultiDof[comp] = 1u;
	}
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		if (mCompMultiDof[i] && mCompJoints[i] >= 12u && mCompJoints[i] >= mCompBodies[i])
		{
			mHasClosedLoopMultiDofComp = true;
			mSweepsSubstep0 = PxClamp(96u / PxMax(safePos >> 1, 1u), 24u, 36u);
			mSweepsPerSubstep = PxClamp(36u / PxMax(safePos >> 1, 1u), 8u, 12u);
			break;
		}
	}

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		if (mBodies[i].isKinematic)
		{
			mBodies[i].p = mBodies[i].pHat;
			mBodies[i].q = mBodies[i].qHat;
			mBodies[i].pLin = mBodies[i].p;
			mBodies[i].qLin = mBodies[i].q;
			syncBodyCachedDeltas(mBodies[i]);
		}
	}
}

void AvbdEmbeddedIslandBlock::solvePositionIterPGS(
	PxSolverBody* solverBodyPoolBase,
	const PxSolverBodyData* solverBodyDataPool,
	PxReal dt,
	PxU32 iterIdx,
	PxU32 posIters,
	PxReal lengthScale)
{
	if (mJoints.empty() || dt <= 0.0f)
		return;

	const PxReal invH = 1.0f / dt;
	const PxReal invH2 = invH * invH;
	const PxU32 nbBodies = mBodies.size();
	const PxU32 nbJoints = mJoints.size();

	const PxReal safeScale = PxMax(lengthScale, 1.0e-3f);
	const PxReal lengthScaleSq = lengthScale * lengthScale;
	const PxReal tol = 1.0e-4f * safeScale;
	const PxReal tolSq = tol * tol;
	const PxReal relLinRefThreshSq = (5.0e-3f * safeScale) * (5.0e-3f * safeScale);
	const PxReal rotRefThreshSq = 0.015f * 0.015f;
	const PxReal idleDispThreshSq = (1.0e-6f * safeScale) * (1.0e-6f * safeScale);
	const PxReal idleRotThreshSq = 1.0e-6f * 1.0e-6f;

	bool anyExternalChange = (iterIdx == 0u);
	PxU8* dirty = mBodyDirty.begin();
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (!b.isDynamic)
		{
			dirty[i] = PxU8(iterIdx == 0u ? 1u : 0u);
			continue;
		}
		const PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
		const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
		const PxVec3 vPgs = sd.linearVelocity + sb.linearVelocity;
		const PxVec3 wPgs = sd.angularVelocity + sd.sqrtInvInertia * sb.angularState;
		if (!anyExternalChange)
		{
			const PxReal dvSq = (vPgs - b.prevAvbdDv).magnitudeSquared() * (dt * dt);
			const PxReal dwSq = (wPgs - b.prevAvbdDw).magnitudeSquared() * (dt * dt);
			if (dvSq > idleDispThreshSq || dwSq > idleRotThreshSq)
				anyExternalChange = true;
		}
		b.pHat = b.pStart + vPgs * dt;
		b.qHat = integrateQuatExact(b.qStart, wPgs, dt);
		b.p = b.pHat;
		b.q = b.qHat;
		syncBodyCachedDeltas(b);
		const bool rotDirty = (iterIdx == 0u) || (b.dAngLin.magnitudeSquared() > rotRefThreshSq);
		dirty[i] = PxU8(rotDirty ? 1u : 0u);
	}

	if (iterIdx > 0u && !anyExternalChange && maxJointResidual() <= tol)
	{
		if (iterIdx + 1u == posIters)
		{
			for (PxU32 j = 0; j < nbJoints; ++j)
			{
				EmbedJoint& jnt = mJoints[j];
				EmbedRow* rows = mRows.begin() + jnt.rowStart;
				PxVec3 lin(0.0f);
				PxVec3 ang(0.0f);
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					const EmbedRow& row = rows[r];
					if (row.flags & eROW_INACTIVE)
						continue;
					if (row.flags & eROW_OUTPUT_FORCE)
					{
						const PxReal force = (row.flags & eROW_DRIVE) ? row.prevDriveForce : row.accumLambda;
						const PxReal imp = -force * dt;
						lin += row.jLinA * imp;
						ang += row.jAngA * imp;
					}
				}
				ang -= jnt.body0WorldOffset.cross(lin);
				jnt.accumLinImpulse = lin;
				jnt.accumAngImpulse = ang;
				jnt.substep0NbRows = jnt.nbRows;
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
					rows[r].substep0Lambda = rows[r].accumLambda;
				mSubstep0Captured = true;
			}
		}
		return;
	}

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		if (mBodies[i].isDynamic && dirty[i])
		{
			mBodies[i].pLin = mBodies[i].p;
			mBodies[i].qLin = mBodies[i].q;
			syncBodyCachedDeltas(mBodies[i]);
		}
	}

	if (iterIdx > 0u)
	{
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				EmbedRow& row = rows[r];
				if (row.flags & eROW_DRIVE)
				{
					row.driveBaseForce = row.prevDriveForce;
					row.lambda = 0.0f;
				}
				else
				{
					row.lambda = 0.0f;
					row.minLambda = (row.origMinLambda <= -PX_MAX_F32 * 0.5f) ? row.origMinLambda : (row.origMinLambda - row.accumLambda);
					row.maxLambda = (row.origMaxLambda >= PX_MAX_F32 * 0.5f) ? row.origMaxLambda : (row.origMaxLambda - row.accumLambda);
				}
			}
			const bool dA = (jnt.bodyA < nbBodies) ? (dirty[jnt.bodyA] != 0u) : false;
			const bool dB = (jnt.bodyB < nbBodies) ? (dirty[jnt.bodyB] != 0u) : false;
			bool needJ = dA || dB;
			if (!needJ && !jnt.pointLock)
			{
				const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
				const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
				if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
					needJ = true;
			}
			if (needJ)
				refreshJoint(j, dt, dt, false, dA, dB);
		}
	}
	else
	{
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			refreshJoint(j, dt, dt, false, true, true);
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				EmbedRow& row = rows[r];
				if ((row.flags & (eROW_DRIVE | eROW_INACTIVE)) == 0 && (row.lambda * row.C0 < 0.0f))
					row.lambda = 0.0f;
			}
		}
	}

	const PxReal beta = AVBD_EMBED_BETA_PGS / PxMax(lengthScale, 1.0e-6f);
	const PxU32 nbSweeps = (iterIdx == 0u) ? mSweepsSubstep0 : mSweepsPerSubstep;
	const bool useColored = (mColorOffsets.size() > 1u && mColoredBodies.size() == mDynBodyCount);
	const PxU32* coloredBodies = useColored ? mColoredBodies.begin() : NULL;
	for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
	{
		PxReal maxStep = 0.0f;
		const bool forceRefreshAll = (iterIdx == 0u && sweep == 0u);
		bool anyDirty = forceRefreshAll;
		if (useColored)
		{
			PxMemSet(dirty, forceRefreshAll ? 1 : 0, nbBodies);
			const bool rev = (sweep & 1u) != 0u;
			for (PxU32 k = 0; k < mDynBodyCount; ++k)
			{
				const PxU32 bi = coloredBodies[rev ? (mDynBodyCount - 1u - k) : k];
				EmbedBody& b = mBodies[bi];
				const PxReal stepErrSq = solveBodyPrimal(bi, invH2, lengthScaleSq);
				maxStep = PxMax(maxStep, stepErrSq);
				const bool rotDirty = forceRefreshAll || (b.dAngLin.magnitudeSquared() > rotRefThreshSq);
				dirty[bi] = PxU8(rotDirty ? 1u : 0u);
				if (rotDirty)
					anyDirty = true;
			}
		}
		else
		{
			const bool rev = (sweep & 1u) != 0u;
			for (PxU32 k = 0; k < nbBodies; ++k)
			{
				const PxU32 bi = rev ? (nbBodies - 1u - k) : k;
				EmbedBody& b = mBodies[bi];
				if (b.isDynamic)
				{
					const PxReal stepErrSq = solveBodyPrimal(bi, invH2, lengthScaleSq);
					maxStep = PxMax(maxStep, stepErrSq);
					const bool rotDirty = forceRefreshAll || (b.dAngLin.magnitudeSquared() > rotRefThreshSq);
					dirty[bi] = PxU8(rotDirty ? 1u : 0u);
					if (rotDirty)
						anyDirty = true;
				}
				else
				{
					dirty[bi] = PxU8(forceRefreshAll ? 1u : 0u);
				}
			}
		}
		if (anyDirty)
		{
			for (PxU32 bi = 0; bi < nbBodies; ++bi)
			{
				if (mBodies[bi].isDynamic && dirty[bi])
				{
					EmbedBody& b = mBodies[bi];
					b.pLin = b.p;
					b.qLin = b.q;
					syncBodyCachedDeltas(b);
				}
			}
		}
		PxReal maxErr = 0.0f;
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			const EmbedJoint& jnt = mJoints[j];
			const bool dA = forceRefreshAll || ((jnt.bodyA < nbBodies) ? (dirty[jnt.bodyA] != 0u) : false);
			const bool dB = forceRefreshAll || ((jnt.bodyB < nbBodies) ? (dirty[jnt.bodyB] != 0u) : false);
			bool needJ = dA || dB;
			if (!needJ && !jnt.pointLock)
			{
				const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
				const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
				if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
					needJ = true;
			}
			if (needJ)
				refreshJoint(j, dt, dt, false, dA, dB);
			maxErr = PxMax(maxErr, updateJointDual(j, invH2, beta));
		}
		if ((sweep >= 1u || iterIdx > 0u) && maxErr <= tol && maxStep <= tolSq)
			break;
	}

	for (PxU32 j = 0; j < nbJoints; ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		EmbedRow* rows = mRows.begin() + jnt.rowStart;
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			EmbedRow& row = rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;
			if (row.flags & eROW_DRIVE)
			{
				const PxReal pen = computeDriveRowPenalty(row);
				row.prevDriveForce = PxClamp(pen * evalRowC(jnt, r, NULL, NULL, PX_MAX_U32), row.origMinLambda, row.origMaxLambda);
			}
			else
			{
				const PxReal nextAccum = (iterIdx == 0u) ? row.lambda : (row.accumLambda + row.lambda);
				row.accumLambda = PxClamp(nextAccum, row.origMinLambda, row.origMaxLambda);
			}
		}
	}

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (!b.isDynamic)
			continue;
		const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
		PxVec3 vNew = (b.p - b.pStart) * invH;
		PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
		applyLockFlagsToVel(b.lockFlags, vNew, wNew);
		if (vNew.isFinite() && wNew.isFinite())
		{
			PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
			sb.linearVelocity = vNew - sd.linearVelocity;
			sb.angularState = b.sqrtInertia0 * (wNew - sd.angularVelocity);
			b.prevAvbdDv = vNew;
			b.prevAvbdDw = wNew;
		}
	}

	if (iterIdx + 1u == posIters)
	{
		for (PxU32 j = 0; j < nbJoints; ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			PxVec3 lin(0.0f);
			PxVec3 ang(0.0f);
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				const EmbedRow& row = rows[r];
				if (row.flags & eROW_INACTIVE)
					continue;
				if (row.flags & eROW_OUTPUT_FORCE)
				{
					const PxReal force = (row.flags & eROW_DRIVE) ? row.prevDriveForce : row.accumLambda;
					const PxReal imp = -force * dt;
					lin += row.jLinA * imp;
					ang += row.jAngA * imp;
				}
			}
			ang -= jnt.body0WorldOffset.cross(lin);
			jnt.accumLinImpulse = lin;
			jnt.accumAngImpulse = ang;
			jnt.substep0NbRows = jnt.nbRows;
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
				rows[r].substep0Lambda = rows[r].accumLambda;
			mSubstep0Captured = true;
		}
	}
}

void AvbdEmbeddedIslandBlock::solvePositionIterPGSParallel(
	PxSolverBody* solverBodyPoolBase,
	const PxSolverBodyData* solverBodyDataPool,
	PxReal dt,
	PxU32 iterIdx,
	PxU32 posIters,
	PxReal lengthScale,
	PxU32& ioSlotCursor)
{
	if (mJoints.empty() || dt <= 0.0f)
		return;

	const PxReal invH = 1.0f / dt;
	const PxReal invH2 = invH * invH;
	const PxU32 nbBodies = mBodies.size();
	const PxU32 nbJoints = mJoints.size();
	const PxU32 nbColors = mColorOffsets.size() - 1u;
	const PxReal safeScale = PxMax(lengthScale, 1.0e-3f);
	const PxReal lengthScaleSq = lengthScale * lengthScale;
	const PxReal tol = 1.0e-4f * safeScale;
	const PxReal tolSq = tol * tol;
	const PxReal relLinRefThreshSq = (5.0e-3f * safeScale) * (5.0e-3f * safeScale);
	const PxReal rotRefThreshSq = 0.015f * 0.015f;
	const PxReal idleDispThreshSq = (1.0e-6f * safeScale) * (1.0e-6f * safeScale);
	const PxReal idleRotThreshSq = 1.0e-6f * 1.0e-6f;
	const PxReal beta = AVBD_EMBED_BETA_PGS / PxMax(lengthScale, 1.0e-6f);
	const PxU32 nbSweeps = (iterIdx == 0u) ? mSweepsSubstep0 : mSweepsPerSubstep;
	const PxU32* colorOffs = mColorOffsets.begin();
	const PxU32* coloredBodies = mColoredBodies.begin();
	PxU8* dirty = mBodyDirty.begin();

	auto runPhase = [&](PxU32 totalWork, PxU32 chunk, auto&& fn) -> CoopSlot&
	{
		PX_ASSERT(ioSlotCursor < mCoopSlots.size());
		CoopSlot& s = mCoopSlots[ioSlotCursor++];
		if (totalWork > 0u)
		{
			for (;;)
			{
				const PxI32 start = PxAtomicAdd(&s.cursor, PxI32(chunk)) - PxI32(chunk);
				if (start >= PxI32(totalWork))
					break;
				const PxU32 lo = PxU32(start);
				const PxU32 hi = PxMin(lo + chunk, totalWork);
				fn(lo, hi, s);
				PxMemoryBarrier();
				PxAtomicAdd(&s.done, PxI32(hi - lo));
			}
			waitForCoopDone(&s.done, PxI32(totalWork));
		}
		return s;
	};

	const PxU32 iterBaseSlot = ioSlotCursor;
	const PxU32 slotsPerSweep = nbColors + 2u;
	const PxU32 iterTotalSlots = 5u + nbSweeps * slotsPerSweep + 2u;

	CoopSlot& pullSlot = runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot& slot)
	{
		bool extChg = (iterIdx == 0u);
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			if (!b.isDynamic)
			{
				dirty[i] = PxU8(iterIdx == 0u ? 1u : 0u);
				continue;
			}
			const PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
			const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
			const PxVec3 vPgs = sd.linearVelocity + sb.linearVelocity;
			const PxVec3 wPgs = sd.angularVelocity + sd.sqrtInvInertia * sb.angularState;
			if (!extChg)
			{
				const PxReal dvSq = (vPgs - b.prevAvbdDv).magnitudeSquared() * (dt * dt);
				const PxReal dwSq = (wPgs - b.prevAvbdDw).magnitudeSquared() * (dt * dt);
				if (dvSq > idleDispThreshSq || dwSq > idleRotThreshSq)
					extChg = true;
			}
			b.pHat = b.pStart + vPgs * dt;
			b.qHat = integrateQuatExact(b.qStart, wPgs, dt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
			const bool rotDirty = (iterIdx == 0u) || (b.dAngLin.magnitudeSquared() > rotRefThreshSq);
			dirty[i] = PxU8(rotDirty ? 1u : 0u);
		}
		if (extChg)
			PxAtomicExchange(&slot.flag, 1);
	});

	if (iterIdx > 0u && pullSlot.flag == 0)
	{
		CoopSlot& resSlot = runPhase(nbJoints, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot& slot)
		{
			PxReal localErr = 0.0f;
			for (PxU32 j = lo; j < hi; ++j)
			{
				const EmbedJoint& jnt = mJoints[j];
				const EmbedRow* rows = mRows.begin() + jnt.rowStart;
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					const EmbedRow& row = rows[r];
					if (row.flags & (eROW_INACTIVE | eROW_DRIVE))
						continue;
					const PxReal C = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
					const PxReal errC = (row.flags & eROW_UNILATERAL)
						? ((row.flags & eROW_UNILATERAL_UPPER) ? PxMax(0.0f, C) : PxMax(0.0f, -C))
						: PxAbs(C);
					localErr = PxMax(localErr, errC);
				}
			}
			if (localErr > 0.0f)
				atomicMaxFloat(&slot.maxBits, localErr);
		});
		if (loadAtomicMaxFloat(&resSlot.maxBits) <= tol)
		{
			if (iterIdx + 1u == posIters)
			{
				runPhase(nbJoints, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
				{
					for (PxU32 j = lo; j < hi; ++j)
					{
						EmbedJoint& jnt = mJoints[j];
						EmbedRow* rows = mRows.begin() + jnt.rowStart;
						PxVec3 lin(0.0f), ang(0.0f);
						for (PxU32 r = 0; r < jnt.nbRows; ++r)
						{
							const EmbedRow& row = rows[r];
							if (row.flags & eROW_INACTIVE) continue;
							if (row.flags & eROW_OUTPUT_FORCE)
							{
								const PxReal force = (row.flags & eROW_DRIVE) ? row.prevDriveForce : row.accumLambda;
								const PxReal imp = -force * dt;
								lin += row.jLinA * imp;
								ang += row.jAngA * imp;
							}
						}
						ang -= jnt.body0WorldOffset.cross(lin);
						jnt.accumLinImpulse = lin;
						jnt.accumAngImpulse = ang;
						jnt.substep0NbRows = jnt.nbRows;
						for (PxU32 r = 0; r < jnt.nbRows; ++r)
							rows[r].substep0Lambda = rows[r].accumLambda;
					}
					if (lo == 0u)
						mSubstep0Captured = true;
				});
			}
			ioSlotCursor = iterBaseSlot + iterTotalSlots;
			return;
		}
	}

	ioSlotCursor = iterBaseSlot + 3u;
	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			if (mBodies[i].isDynamic && dirty[i])
			{
				EmbedBody& b = mBodies[i];
				b.pLin = b.p;
				b.qLin = b.q;
				syncBodyCachedDeltas(b);
			}
		}
	});
	runPhase(nbJoints, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
	{
		for (PxU32 j = lo; j < hi; ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			if (iterIdx > 0u)
			{
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					EmbedRow& row = rows[r];
					if (row.flags & eROW_DRIVE)
					{
						row.driveBaseForce = row.prevDriveForce;
						row.lambda = 0.0f;
					}
					else
					{
						row.lambda = 0.0f;
						row.minLambda = (row.origMinLambda <= -PX_MAX_F32 * 0.5f) ? row.origMinLambda : (row.origMinLambda - row.accumLambda);
						row.maxLambda = (row.origMaxLambda >= PX_MAX_F32 * 0.5f) ? row.origMaxLambda : (row.origMaxLambda - row.accumLambda);
					}
				}
				const bool dA = (jnt.bodyA < nbBodies) ? (dirty[jnt.bodyA] != 0u) : false;
				const bool dB = (jnt.bodyB < nbBodies) ? (dirty[jnt.bodyB] != 0u) : false;
				bool needJ = dA || dB;
				if (!needJ && !jnt.pointLock)
				{
					const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
					const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
					if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
						needJ = true;
				}
				if (needJ)
					refreshJoint(j, dt, dt, false, dA, dB);
			}
			else
			{
				refreshJoint(j, dt, dt, false, true, true);
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					EmbedRow& row = rows[r];
					if ((row.flags & (eROW_DRIVE | eROW_INACTIVE)) == 0 && (row.lambda * row.C0 < 0.0f))
						row.lambda = 0.0f;
				}
			}
		}
	});

	const PxU32 sweepBaseSlot = iterBaseSlot + 5u;
	for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
	{
		ioSlotCursor = sweepBaseSlot + sweep * slotsPerSweep;
		const bool forceRefreshAll = (iterIdx == 0u && sweep == 0u);
		CoopSlot& dualSlotRef = mCoopSlots[ioSlotCursor + nbColors + 1u];
		const bool revColors = (sweep & 1u) != 0u;
		for (PxU32 ci = 0; ci < nbColors; ++ci)
		{
			const PxU32 c = revColors ? (nbColors - 1u - ci) : ci;
			const PxU32 cStart = colorOffs[c];
			const PxU32 cCount = colorOffs[c + 1u] - cStart;
			runPhase(cCount, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
			{
				PxReal chunkMax = 0.0f;
				for (PxU32 k = lo; k < hi; ++k)
				{
					const PxU32 bi = coloredBodies[cStart + k];
					chunkMax = PxMax(chunkMax, solveBodyPrimal(bi, invH2, lengthScaleSq));
					const bool rotDirty = forceRefreshAll || (mBodies[bi].dAngLin.magnitudeSquared() > rotRefThreshSq);
					dirty[bi] = PxU8(rotDirty ? 1u : 0u);
				}
				if (chunkMax > 0.0f)
					atomicMaxFloat(&dualSlotRef.flag, chunkMax);
			});
		}
		runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
		{
			for (PxU32 i = lo; i < hi; ++i)
			{
				if (!mBodies[i].isDynamic)
				{
					dirty[i] = 0u;
				}
				else if (dirty[i])
				{
					EmbedBody& b = mBodies[i];
					b.pLin = b.p;
					b.qLin = b.q;
					syncBodyCachedDeltas(b);
				}
			}
		});
		CoopSlot& dualSlot = runPhase(nbJoints, 4u, [&](PxU32 lo, PxU32 hi, CoopSlot& slot)
		{
			PxReal chunkMaxErr = 0.0f;
			for (PxU32 j = lo; j < hi; ++j)
			{
				const EmbedJoint& jnt = mJoints[j];
				const bool dA = forceRefreshAll || ((jnt.bodyA < nbBodies && mBodies[jnt.bodyA].isDynamic) ? (dirty[jnt.bodyA] != 0u) : false);
				const bool dB = forceRefreshAll || ((jnt.bodyB < nbBodies && mBodies[jnt.bodyB].isDynamic) ? (dirty[jnt.bodyB] != 0u) : false);
				bool needJ = dA || dB;
				if (!needJ && !jnt.pointLock)
				{
					const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
					const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
					if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
						needJ = true;
				}
				if (needJ)
					refreshJoint(j, dt, dt, false, dA, dB);
				chunkMaxErr = PxMax(chunkMaxErr, updateJointDual(j, invH2, beta));
			}
			if (chunkMaxErr > 0.0f)
				atomicMaxFloat(&slot.maxBits, chunkMaxErr);
		});
		if ((sweep >= 1u || iterIdx > 0u) && loadAtomicMaxFloat(&dualSlot.maxBits) <= tol && loadAtomicMaxFloat(&dualSlot.flag) <= tolSq)
			break;
	}

	ioSlotCursor = sweepBaseSlot + nbSweeps * slotsPerSweep;
	runPhase(nbJoints, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
	{
		for (PxU32 j = lo; j < hi; ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			EmbedRow* rows = mRows.begin() + jnt.rowStart;
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				EmbedRow& row = rows[r];
				if (row.flags & eROW_INACTIVE) continue;
				if (row.flags & eROW_DRIVE)
				{
					const PxReal pen = computeDriveRowPenalty(row);
					row.prevDriveForce = PxClamp(pen * evalRowC(jnt, r, NULL, NULL, PX_MAX_U32), row.origMinLambda, row.origMaxLambda);
				}
				else
				{
					const PxReal nextAccum = (iterIdx == 0u) ? row.lambda : (row.accumLambda + row.lambda);
					row.accumLambda = PxClamp(nextAccum, row.origMinLambda, row.origMaxLambda);
				}
			}
			if (iterIdx + 1u == posIters)
			{
				PxVec3 lin(0.0f), ang(0.0f);
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					const EmbedRow& row = rows[r];
					if (row.flags & eROW_INACTIVE) continue;
					if (row.flags & eROW_OUTPUT_FORCE)
					{
						const PxReal force = (row.flags & eROW_DRIVE) ? row.prevDriveForce : row.accumLambda;
						const PxReal imp = -force * dt;
						lin += row.jLinA * imp;
						ang += row.jAngA * imp;
					}
				}
				ang -= jnt.body0WorldOffset.cross(lin);
				jnt.accumLinImpulse = lin;
				jnt.accumAngImpulse = ang;
				jnt.substep0NbRows = jnt.nbRows;
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
					rows[r].substep0Lambda = rows[r].accumLambda;
			}
		}
		if (iterIdx + 1u == posIters && lo == 0u)
			mSubstep0Captured = true;
	});

	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi, CoopSlot&)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			if (!b.isDynamic) continue;
			const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
			PxVec3 vNew = (b.p - b.pStart) * invH;
			PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
			applyLockFlagsToVel(b.lockFlags, vNew, wNew);
			if (vNew.isFinite() && wNew.isFinite())
			{
				PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
				sb.linearVelocity = vNew - sd.linearVelocity;
				sb.angularState = b.sqrtInertia0 * (wNew - sd.angularVelocity);
				b.prevAvbdDv = vNew;
				b.prevAvbdDw = wNew;
			}
		}
	});

	ioSlotCursor = iterBaseSlot + iterTotalSlots;
}

void AvbdEmbeddedIslandBlock::snapshotPostPosVelPGS(
	const PxSolverBody* solverBodyPoolBase,
	const PxSolverBodyData* solverBodyDataPool)
{
	for (PxU32 i = 0; i < mBodies.size(); ++i)
	{
		EmbedBody& b = mBodies[i];
		if (!b.isDynamic)
			continue;
		const PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
		const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
		b.postPosLinVel = sd.linearVelocity + sb.linearVelocity;
		b.postPosAngVel = sd.angularVelocity + sd.sqrtInvInertia * sb.angularState;
	}
}

void AvbdEmbeddedIslandBlock::solveVelIterPGS(
	PxSolverBody* solverBodyPoolBase,
	const PxSolverBodyData* solverBodyDataPool,
	PxReal dt)
{
	if (mJoints.empty() || dt <= 0.0f)
		return;

	const PxReal invH = 1.0f / dt;
	const PxReal invH2 = invH * invH;
	const PxU32 nbBodies = mBodies.size();

	mSavedPScratch.resizeUninitialized(nbBodies);
	mSavedQScratch.resizeUninitialized(nbBodies);
	PxVec3* savedP = mSavedPScratch.begin();
	PxQuat* savedQ = mSavedQScratch.begin();
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		savedP[i] = b.p;
		savedQ[i] = b.q;
		if (b.isDynamic)
		{
			const PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
			const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
			const PxVec3 vPgs = sd.linearVelocity + sb.linearVelocity;
			const PxVec3 wPgs = sd.angularVelocity + sd.sqrtInvInertia * sb.angularState;
			b.pStart = savedP[i];
			if (!(savedQ[i] == b.qStart))
			{
				b.qStart = savedQ[i];
				b.worldInertia0 = computeWorldInertiaFromInv(b.invInertia, b.qStart);
				b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
			}
			b.pLin = savedP[i];
			b.qLin = savedQ[i];
			b.pHat = b.pStart + vPgs * dt;
			b.qHat = integrateQuatExact(b.qStart, wPgs, dt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
		}
		else if (b.isKinematic)
		{
			b.pStart = savedP[i];
			b.qStart = savedQ[i];
			b.pLin = savedP[i];
			b.qLin = savedQ[i];
			b.pHat = b.pStart + b.kinLinVel * dt;
			b.qHat = integrateQuatExact(b.qStart, b.kinAngVel, dt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
		}
	}

	const bool modified = runVelProjectionSweeps(dt, 2u);

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (b.isDynamic && modified)
		{
			const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
			PxVec3 vNew = (b.p - b.pStart) * invH;
			PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
			applyLockFlagsToVel(b.lockFlags, vNew, wNew);
			if (vNew.isFinite() && wNew.isFinite())
			{
				PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
				sb.linearVelocity = vNew - sd.linearVelocity;
				sb.angularState = b.sqrtInertia0 * (wNew - sd.angularVelocity);
			}
		}
		b.p = savedP[i];
		b.q = savedQ[i];
		b.pLin = savedP[i];
		b.qLin = savedQ[i];
		syncBodyCachedDeltas(b);
	}
}

void AvbdEmbeddedIslandBlock::solveVelIterPGSParallel(
	PxSolverBody* solverBodyPoolBase,
	const PxSolverBodyData* solverBodyDataPool,
	PxReal dt,
	PxU32& ioSlotCursor)
{
	if (mJoints.empty() || dt <= 0.0f)
		return;

	const PxReal invH = 1.0f / dt;
	const PxReal invH2 = invH * invH;
	const PxU32 nbBodies = mBodies.size();

	auto runPhase = [&](PxU32 totalWork, PxU32 chunk, auto&& fn)
	{
		PX_ASSERT(ioSlotCursor < mCoopSlots.size());
		CoopSlot& s = mCoopSlots[ioSlotCursor++];
		if (totalWork > 0u)
		{
			for (;;)
			{
				const PxI32 start = PxAtomicAdd(&s.cursor, PxI32(chunk)) - PxI32(chunk);
				if (start >= PxI32(totalWork))
					break;
				const PxU32 lo = PxU32(start);
				const PxU32 hi = PxMin(lo + chunk, totalWork);
				fn(lo, hi);
				PxMemoryBarrier();
				PxAtomicAdd(&s.done, PxI32(hi - lo));
			}
			waitForCoopDone(&s.done, PxI32(totalWork));
		}
	};

	runPhase(1u, 1u, [&](PxU32, PxU32)
	{
		mSavedPScratch.resizeUninitialized(nbBodies);
		mSavedQScratch.resizeUninitialized(nbBodies);
	});
	PxVec3* savedP = mSavedPScratch.begin();
	PxQuat* savedQ = mSavedQScratch.begin();

	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			savedP[i] = b.p;
			savedQ[i] = b.q;
			if (b.isDynamic)
			{
				const PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
				const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
				const PxVec3 vPgs = sd.linearVelocity + sb.linearVelocity;
				const PxVec3 wPgs = sd.angularVelocity + sd.sqrtInvInertia * sb.angularState;
				b.pStart = savedP[i];
				if (!(savedQ[i] == b.qStart))
				{
					b.qStart = savedQ[i];
					b.worldInertia0 = computeWorldInertiaFromBody(b.bodyInertia, b.qStart);
					b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
				}
				b.pLin = savedP[i];
				b.qLin = savedQ[i];
				b.pHat = b.pStart + vPgs * dt;
				b.qHat = integrateQuatExact(b.qStart, wPgs, dt);
				b.p = b.pHat;
				b.q = b.qHat;
				syncBodyCachedDeltas(b);
			}
			else if (b.isKinematic)
			{
				b.pStart = savedP[i];
				b.qStart = savedQ[i];
				b.pLin = savedP[i];
				b.qLin = savedQ[i];
				b.pHat = b.pStart + b.kinLinVel * dt;
				b.qHat = integrateQuatExact(b.qStart, b.kinAngVel, dt);
				b.p = b.pHat;
				b.q = b.qHat;
				syncBodyCachedDeltas(b);
			}
		}
	});

	bool modified = false;
	runVelProjectionSweepsParallel(dt, 2u, ioSlotCursor, modified);

	runPhase(nbBodies, 8u, [&](PxU32 lo, PxU32 hi)
	{
		for (PxU32 i = lo; i < hi; ++i)
		{
			EmbedBody& b = mBodies[i];
			if (b.isDynamic && modified)
			{
				const PxSolverBodyData& sd = solverBodyDataPool[b.solverIdx];
				PxVec3 vNew = (b.p - b.pStart) * invH;
				PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
				applyLockFlagsToVel(b.lockFlags, vNew, wNew);
				if (vNew.isFinite() && wNew.isFinite())
				{
					PxSolverBody& sb = solverBodyPoolBase[b.solverIdx - 1u];
					sb.linearVelocity = vNew - sd.linearVelocity;
					sb.angularState = b.sqrtInertia0 * (wNew - sd.angularVelocity);
				}
			}
			b.p = savedP[i];
			b.q = savedQ[i];
			b.pLin = savedP[i];
			b.qLin = savedQ[i];
			syncBodyCachedDeltas(b);
		}
	});
}

void AvbdEmbeddedIslandBlock::writebackAndSaveHistory(
	Cm::PinnableArray<ConstraintWriteback>& writebackPool,
	PxReal totalDt,
	AvbdEmbeddedHistoryCache* historyCache)
{
	if (mJoints.empty())
		return;

	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		const Constraint* c = jnt.constraint;
		if (!c || c->index >= writebackPool.size())
			continue;
		ConstraintWriteback& wb = writebackPool[c->index];
		wb.linearImpulse = jnt.accumLinImpulse;
		wb.angularImpulse = jnt.accumAngImpulse;
		const bool linBreakable = c->linBreakForce < PX_MAX_F32;
		const bool angBreakable = c->angBreakForce < PX_MAX_F32;
		wb.broken =
			((linBreakable && jnt.accumLinImpulse.magnitude() > c->linBreakForce * totalDt) ||
			 (angBreakable && jnt.accumAngImpulse.magnitude() > c->angBreakForce * totalDt))
				? 1u : 0u;
	}

	if (!historyCache)
		return;

	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		if (!jnt.constraint)
			continue;
		const EmbedRow* rows = mRows.begin() + jnt.rowStart;
		AvbdEmbeddedJointHistory hist;
		PxMemZero(&hist, sizeof(hist));
		hist.bodyCore0 = jnt.constraint->bodyCore0;
		hist.bodyCore1 = jnt.constraint->bodyCore1;
		hist.nbRows = mSubstep0Captured ? jnt.substep0NbRows : jnt.nbRows;
		hist.pointLocalA = jnt.pointLocalA;
		hist.pointLocalB = jnt.pointLocalB;
		hist.pointLock = jnt.pointLock;
		hist.pointInitialized = jnt.pointInitialized;
		for (PxU32 r = 0; r < hist.nbRows; ++r)
		{
			hist.lambda[r] = mSubstep0Captured ? rows[r].substep0Lambda : rows[r].lambda;
			hist.rho[r] = (r < jnt.nbRows) ? rows[r].rho : AVBD_EMBED_RHO_INIT;
		}
		historyCache->store(jnt.constraint, hist);
	}
}

} // namespace Dy
} // namespace physx
