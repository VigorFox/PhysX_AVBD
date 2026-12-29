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
#include "foundation/PxMath.h"
#include "foundation/PxMemory.h"
#include <cmath>

namespace physx
{
namespace Dy
{

namespace
{
static const PxReal AVBD_EMBED_RHO_INIT = 1.0e3f;
static const PxReal AVBD_EMBED_RHO_MAX = 1.0e10f;
static const PxReal AVBD_EMBED_ALPHA = 0.99f;
static const PxReal AVBD_EMBED_GAMMA = 0.99f;
static const PxReal AVBD_EMBED_BETA = 1000.0f;
static const PxReal AVBD_EMBED_BETA_ANG_SCALE = 0.01f;
static const PxReal AVBD_EMBED_MAX_ROT_STEP = 0.5f;
static const double AVBD_EMBED_LDLT_REG = 1.0e-9;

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

PX_FORCE_INLINE PxMat33 computeWorldInertiaFromInv(const PxVec3& invInertia, const PxQuat& q)
{
	const PxVec3 bodyI(
		invInertia.x > 0.0f ? (1.0f / invInertia.x) : 0.0f,
		invInertia.y > 0.0f ? (1.0f / invInertia.y) : 0.0f,
		invInertia.z > 0.0f ? (1.0f / invInertia.z) : 0.0f);
	const PxMat33 rot(q);
	PxMat33 worldI;
	Cm::transformInertiaTensor(bodyI, rot, worldI);
	return worldI;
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
	PxMutex::ScopedLock lock(mMutex);
	mEntries.erase(constraint);
}

void AvbdEmbeddedHistoryCache::clear()
{
	PxMutex::ScopedLock lock(mMutex);
	mEntries.clear();
}

AvbdEmbeddedIslandBlock::AvbdEmbeddedIslandBlock() :
	mSweepsPerSubstep(16u),
	mSweepsSubstep0(24u),
	mAllPointLock(false),
	mSubstep0Captured(false)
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
	mBodyJointOffsets.forceSize_Unsafe(0);
	mBodyJointIndices.forceSize_Unsafe(0);
	mSolverIdxToLocal.clear();
	mSweepsPerSubstep = 16u;
	mSweepsSubstep0 = 24u;
	mAllPointLock = false;
	mSubstep0Captured = false;
}

void AvbdEmbeddedIslandBlock::addPendingJoint(const Constraint* constraint, PxU32 solverIdxA, PxU32 solverIdxB)
{
	PendingJoint pj;
	pj.constraint = constraint;
	pj.solverIdxA = solverIdxA;
	pj.solverIdxB = solverIdxB;
	mPendingJoints.pushBack(pj);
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

void AvbdEmbeddedIslandBlock::buildIncidence()
{
	const PxU32 nbBodies = mBodies.size();
	const PxU32 nbJoints = mJoints.size();
	mBodyJointOffsets.resize(nbBodies + 1u);
	PxMemZero(mBodyJointOffsets.begin(), (nbBodies + 1u) * sizeof(PxU32));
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
}

void AvbdEmbeddedIslandBlock::loadHistory(AvbdEmbeddedHistoryCache* historyCache)
{
	if (!historyCache || mJoints.empty())
		return;
	PxMutex::ScopedLock lock(historyCache->getMutex());
	const auto& entries = historyCache->getEntries();
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		const auto* found = entries.find(jnt.constraint);
		if (!found)
			continue;
		const AvbdEmbeddedJointHistory& hist = found->second;
		if (hist.bodyCore0 != jnt.constraint->bodyCore0 || hist.bodyCore1 != jnt.constraint->bodyCore1)
			continue;
		jnt.nbRows = PxMin(hist.nbRows, AVBD_EMBED_MAX_ROWS);
		jnt.pointLocalA = hist.pointLocalA;
		jnt.pointLocalB = hist.pointLocalB;
		jnt.pointLock = hist.pointLock;
		jnt.pointInitialized = hist.pointInitialized;
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const PxReal lamWarm = jnt.isPgsMode ? 0.5f : (AVBD_EMBED_ALPHA * AVBD_EMBED_GAMMA);
			jnt.rows[r].lambda = hist.lambda[r] * lamWarm;
			jnt.rows[r].rho = PxClamp(hist.rho[r] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
		}
	}
}

PxTransform AvbdEmbeddedIslandBlock::getJointBodyPose(PxU32 bodyIdx, const PxTransform& staticPose) const
{
	if (bodyIdx < mBodies.size())
		return PxTransform(mBodies[bodyIdx].p, mBodies[bodyIdx].q);
	return staticPose;
}

void AvbdEmbeddedIslandBlock::refreshJoint(PxU32 jointIdx, PxReal h, PxReal totalDt, bool beginSubstep)
{
	EmbedJoint& jnt = mJoints[jointIdx];
	const Constraint& c = *jnt.constraint;
	if (!c.solverPrep)
	{
		jnt.nbRows = 0u;
		return;
	}

	// Zero-solverPrep fast refresh for pure 3-axis point locks (spherical / ball-socket networks).
	if (!beginSubstep && jnt.pointLock && jnt.pointInitialized && jnt.nbRows == 3u)
	{
		PxVec3 rWA(0.0f), rWB(0.0f);
		PxVec3 anchorAWorld = jnt.pointLocalA;
		PxVec3 anchorBWorld = jnt.pointLocalB;
		if (jnt.bodyA < mBodies.size())
		{
			rWA = mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
			anchorAWorld = mBodies[jnt.bodyA].p + rWA;
		}
		if (jnt.bodyB < mBodies.size())
		{
			rWB = mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
			anchorBWorld = mBodies[jnt.bodyB].p + rWB;
		}
		const PxVec3 diff = anchorAWorld - anchorBWorld;
		for (PxU32 r = 0; r < 3u; ++r)
		{
			EmbedRow& dst = jnt.rows[r];
			const PxVec3 axis = (r == 0u) ? PxVec3(1.0f, 0.0f, 0.0f)
				: ((r == 1u) ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
			dst.jAngA = (jnt.bodyA < mBodies.size()) ? rWA.cross(axis) : PxVec3(0.0f);
			dst.jAngB = (jnt.bodyB < mBodies.size()) ? rWB.cross(-axis) : PxVec3(0.0f);
			dst.C0 = diff[r];
			dst.CLin = diff[r];
			PxReal mobility = 0.0f;
			if (jnt.bodyA < mBodies.size() && mBodies[jnt.bodyA].isDynamic)
			{
				const EmbedBody& b = mBodies[jnt.bodyA];
				mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
					dst.jLinA, dst.jAngA, jnt.invMassScale[0], jnt.invMassScale[1]);
			}
			if (jnt.bodyB < mBodies.size() && mBodies[jnt.bodyB].isDynamic)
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
	PxReal oldAccum[AVBD_EMBED_MAX_ROWS];
	PxReal oldDriveBase[AVBD_EMBED_MAX_ROWS];
	PxU8 oldUsed[AVBD_EMBED_MAX_ROWS];
	for (PxU32 r = 0; r < oldNbRows; ++r)
	{
		oldRows[r] = jnt.rows[r];
		oldAccum[r] = jnt.accumLambda[r];
		oldDriveBase[r] = jnt.prevDriveForce[r];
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

	jnt.invMassScale[0] = massScale.linear0;
	jnt.invMassScale[1] = massScale.angular0;
	jnt.invMassScale[2] = massScale.linear1;
	jnt.invMassScale[3] = massScale.angular1;
	jnt.body0WorldOffset = bodyAWorldOffset;
	jnt.nbRows = newNbRows;

	bool finiteSprings = newNbRows > 0u;
	for (PxU32 r = 0; r < newNbRows; ++r)
	{
		finiteSprings &= (rows1d[r].flags & Px1DConstraintFlag::eSPRING) != 0 &&
			rows1d[r].mods.spring.stiffness > 0.0f &&
			rows1d[r].minImpulse < 0.0f && rows1d[r].maxImpulse > 0.0f;
	}

	const bool candidatePointLock = avbdIsPointLock1DRows(rows1d, newNbRows);
	// Match avbdGeneralJoint.cuh:830: only use fixed 1e6 point-lock penalty when ALL joints in the
	// embedded block are point locks (pure ball-socket / chainmail networks). Mixed mechanisms
	// (e.g. scissor lifts with revolute + prismatic + spherical loops) use adaptive AVBD_RHO so
	// light links do not stall Gauss-Seidel.
	const bool pointLock = candidatePointLock && mAllPointLock;
	if (pointLock && !jnt.pointInitialized)
	{
		const PxVec3 anchorAWorld = PxVec3(cAtW);
		const PxVec3 anchorBWorld = PxVec3(cBtW);
		jnt.pointLocalA = jnt.bodyA < mBodies.size()
			? mBodies[jnt.bodyA].q.rotateInv(anchorAWorld - mBodies[jnt.bodyA].p)
			: anchorAWorld;
		jnt.pointLocalB = jnt.bodyB < mBodies.size()
			? mBodies[jnt.bodyB].q.rotateInv(anchorBWorld - mBodies[jnt.bodyB].p)
			: anchorBWorld;
		jnt.pointInitialized = 1u;
	}
	jnt.pointLock = PxU8(pointLock ? 1u : 0u);

	PxVec3 anchorAWorld = jnt.pointLocalA;
	PxVec3 anchorBWorld = jnt.pointLocalB;
	if (pointLock)
	{
		if (jnt.bodyA < mBodies.size())
			anchorAWorld = mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
		if (jnt.bodyB < mBodies.size())
			anchorBWorld = mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
	}

	PxReal newAccum[AVBD_EMBED_MAX_ROWS];
	PxReal newDriveBase[AVBD_EMBED_MAX_ROWS];
	for (PxU32 r = 0; r < AVBD_EMBED_MAX_ROWS; ++r)
	{
		newAccum[r] = 0.0f;
		newDriveBase[r] = 0.0f;
	}

	const bool exactCountMatch = (newNbRows == oldNbRows);

	for (PxU32 r = 0; r < newNbRows; ++r)
	{
		const Px1DConstraint& row1d = rows1d[r];
		EmbedRow& dst = jnt.rows[r];
		PxMemZero(&dst, sizeof(dst));
		if (pointLock)
		{
			const PxVec3 axis = (r == 0u) ? PxVec3(1.0f, 0.0f, 0.0f)
				: ((r == 1u) ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
			dst.jLinA = axis;
			dst.jLinB = -axis;
			dst.jAngA = jnt.bodyA < mBodies.size() ? mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA).cross(axis) : PxVec3(0.0f);
			dst.jAngB = jnt.bodyB < mBodies.size() ? mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB).cross(-axis) : PxVec3(0.0f);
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

		dst.minLambda = -row1d.maxImpulse;
		dst.maxLambda = -row1d.minImpulse;
		const bool isDrive = (row1d.flags & Px1DConstraintFlag::eSPRING) != 0;
		bool isUnilateral = (row1d.minImpulse >= 0.0f && row1d.maxImpulse > 0.0f);
		if (isDrive && !(row1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT))
		{
			dst.maxLambda = PxMin(dst.maxLambda, 0.0f);
			isUnilateral = true;
		}
		dst.origMinLambda = dst.minLambda;
		dst.origMaxLambda = dst.maxLambda;
		if (isUnilateral)
			dst.flags |= eROW_UNILATERAL;
		if (row1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE)
			dst.flags |= eROW_OUTPUT_FORCE;

		// Match previous row state by index (if count unchanged and kind matches) or by Jacobian signature
		// so activating/deactivating a limit never wipes locked hinge or drive warm-start state.
		PxU32 matchIdx = PX_MAX_U32;
		const PxU8 kindMask = PxU8(eROW_DRIVE | eROW_UNILATERAL);
		const PxU8 newKind = PxU8((isDrive ? eROW_DRIVE : 0u) | (isUnilateral ? eROW_UNILATERAL : 0u));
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

		if (pointLock && r < 3u)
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
			newDriveBase[r] = (matchIdx != PX_MAX_U32) ? oldDriveBase[matchIdx] : 0.0f;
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
				newAccum[r] = 0.0f;
			}
			else
			{
				newAccum[r] = oldAccum[matchIdx];
				if (jnt.isPgsMode)
				{
					dst.minLambda = (dst.origMinLambda <= -PX_MAX_F32 * 0.5f) ? dst.origMinLambda : (dst.origMinLambda - newAccum[r]);
					dst.maxLambda = (dst.origMaxLambda >= PX_MAX_F32 * 0.5f) ? dst.origMaxLambda : (dst.origMaxLambda - newAccum[r]);
				}
				dst.lambda = PxClamp(oldRows[matchIdx].lambda, dst.minLambda, dst.maxLambda);
				dst.rho = PxClamp(oldRows[matchIdx].rho, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
			}
		}

		// Precompute inverse mobility once per joint refresh (qStart/invMass/invInertia are fixed during sweeps).
		PxReal mobility = 0.0f;
		if (jnt.bodyA < mBodies.size() && mBodies[jnt.bodyA].isDynamic)
		{
			const EmbedBody& b = mBodies[jnt.bodyA];
			mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
				dst.jLinA, dst.jAngA, jnt.invMassScale[0], jnt.invMassScale[1]);
		}
		if (jnt.bodyB < mBodies.size() && mBodies[jnt.bodyB].isDynamic)
		{
			const EmbedBody& b = mBodies[jnt.bodyB];
			mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
				dst.jLinB, dst.jAngB, jnt.invMassScale[2], jnt.invMassScale[3]);
		}
		dst.cachedInvMobility = (PxIsFinite(mobility) && mobility > 1.0e-12f) ? (1.0f / mobility) : 0.0f;
	}

	for (PxU32 r = 0; r < newNbRows; ++r)
	{
		jnt.accumLambda[r] = newAccum[r];
		jnt.prevDriveForce[r] = newDriveBase[r];
	}
}

PxReal AvbdEmbeddedIslandBlock::maxJointResidual() const
{
	PxReal maxErr = 0.0f;
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = jnt.rows[r];
			if (row.flags & (eROW_INACTIVE | eROW_DRIVE))
				continue;
			const PxReal C = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
			if (row.flags & eROW_UNILATERAL)
			{
				if (C < 0.0f)
					maxErr = PxMax(maxErr, -C);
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
	const EmbedRow& row = jnt.rows[r];
	if (row.flags & eROW_INACTIVE)
		return 0.0f;

	if (!candPos)
	{
		if (row.flags & eROW_POINT_LOCK)
		{
			PxVec3 anchorA = jnt.pointLocalA;
			PxVec3 anchorB = jnt.pointLocalB;
			if (jnt.bodyA < mBodies.size())
				anchorA = mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
			if (jnt.bodyB < mBodies.size())
				anchorB = mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
			return row.jLinA.dot(anchorA - anchorB);
		}
		PxReal posC = row.CLin;
		if (jnt.bodyA < mBodies.size())
		{
			const EmbedBody& a = mBodies[jnt.bodyA];
			posC += row.jLinA.dot(a.dpLin) + row.jAngA.dot(a.dAngLin);
		}
		if (jnt.bodyB < mBodies.size())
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
			if (jnt.bodyA < mBodies.size())
			{
				const EmbedBody& a = mBodies[jnt.bodyA];
				velC += row.jLinA.dot(a.dpStart) + row.jAngA.dot(a.dAngStart);
			}
			if (jnt.bodyB < mBodies.size())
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
		if (jnt.bodyA < mBodies.size())
			anchorA = posOf(jnt.bodyA) + quatOf(jnt.bodyA).rotate(jnt.pointLocalA);
		if (jnt.bodyB < mBodies.size())
			anchorB = posOf(jnt.bodyB) + quatOf(jnt.bodyB).rotate(jnt.pointLocalB);
		return row.jLinA.dot(anchorA - anchorB);
	}

	PxReal posC = row.CLin;
	if (jnt.bodyA < mBodies.size())
	{
		const EmbedBody& a = mBodies[jnt.bodyA];
		posC += (jnt.bodyA == candBody)
			? (row.jLinA.dot(*candPos - a.pLin) + row.jAngA.dot(avbdQuatDeltaApply(a.qLin, *candQuat)))
			: (row.jLinA.dot(a.dpLin) + row.jAngA.dot(a.dAngLin));
	}
	if (jnt.bodyB < mBodies.size())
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
		if (jnt.bodyA < mBodies.size())
		{
			const EmbedBody& a = mBodies[jnt.bodyA];
			velC += (jnt.bodyA == candBody)
				? (row.jLinA.dot(*candPos - a.pStart) + row.jAngA.dot(avbdQuatDeltaApply(a.qStart, *candQuat)))
				: (row.jLinA.dot(a.dpStart) + row.jAngA.dot(a.dAngStart));
		}
		if (jnt.bodyB < mBodies.size())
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
	const EmbedRow& row = jnt.rows[r];
	if (row.flags & eROW_INACTIVE)
		return 0.0f;
	if (row.flags & eROW_POINT_LOCK)
	{
		PxVec3 anchorA = jnt.pointLocalA;
		PxVec3 anchorB = jnt.pointLocalB;
		if (jnt.bodyA < mBodies.size())
			anchorA = (jnt.bodyA == candBody) ? (candP + candQ.rotate(jnt.pointLocalA)) : (mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA));
		if (jnt.bodyB < mBodies.size())
			anchorB = (jnt.bodyB == candBody) ? (candP + candQ.rotate(jnt.pointLocalB)) : (mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB));
		return row.jLinA.dot(anchorA - anchorB);
	}
	PxReal posC = row.CLin;
	if (jnt.bodyA < mBodies.size())
	{
		const EmbedBody& a = mBodies[jnt.bodyA];
		posC += (jnt.bodyA == candBody)
			? (row.jLinA.dot(candDpLin) + row.jAngA.dot(candDAngLin))
			: (row.jLinA.dot(a.dpLin) + row.jAngA.dot(a.dAngLin));
	}
	if (jnt.bodyB < mBodies.size())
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
		if (jnt.bodyA < mBodies.size())
		{
			const EmbedBody& a = mBodies[jnt.bodyA];
			velC += (jnt.bodyA == candBody)
				? (row.jLinA.dot(candDpStart) + row.jAngA.dot(candDAngStart))
				: (row.jLinA.dot(a.dpStart) + row.jAngA.dot(a.dAngStart));
		}
		if (jnt.bodyB < mBodies.size())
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
	const EmbedJoint& jnt, PxU32 r, PxReal invH2, PxReal* dualStepOut) const
{
	const EmbedRow& row = jnt.rows[r];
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

PxReal AvbdEmbeddedIslandBlock::computeDriveRowPenalty(const EmbedJoint& jnt, PxU32 r) const
{
	const EmbedRow& row = jnt.rows[r];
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

	// Direct rotational inertial energy 0.5 * r^T * sym(I) * r without computing unused 3x3 Jacobian/Hessian.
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

	const PxU32 jStart = mBodyJointOffsets[bi];
	const PxU32 jEnd = mBodyJointOffsets[bi + 1u];
	for (PxU32 slot = jStart; slot < jEnd; ++slot)
	{
		const EmbedJoint& jnt = mJoints[mBodyJointIndices[slot]];
		if (jnt.bodyA == jnt.bodyB)
			continue;
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = jnt.rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;
			const double C = double(evalRowCFastCand(jnt, r, bi, candP, candQ,
				candDpLin, candDAngLin, candDpStart, candDAngStart));
			if (row.flags & eROW_DRIVE)
			{
				const double pen = double(computeDriveRowPenalty(jnt, r));
				energy += boundedRowEnergyDouble(C, pen, 0.0, double(row.minLambda), double(row.maxLambda))
					- double(row.driveBaseForce) * C;
			}
			else
			{
				const double pen = double(computeHardRowPenalty(jnt, r, invH2, NULL));
				energy += boundedRowEnergyDouble(C, pen, double(row.lambda), double(row.minLambda), double(row.maxLambda));
			}
		}
	}
	return energy;
}

void AvbdEmbeddedIslandBlock::solveBodyPrimal(PxU32 bi, PxReal invH2)
{
	EmbedBody& b = mBodies[bi];
	if (!b.isDynamic)
		return;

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

	const PxU32 jStart = mBodyJointOffsets[bi];
	const PxU32 jEnd = mBodyJointOffsets[bi + 1u];
	for (PxU32 slot = jStart; slot < jEnd; ++slot)
	{
		const EmbedJoint& jnt = mJoints[mBodyJointIndices[slot]];
		if (jnt.bodyA == jnt.bodyB)
			continue;
		const bool isA = (jnt.bodyA == bi);
		const double linScale = double(isA ? jnt.invMassScale[0] : jnt.invMassScale[2]);
		const double angScale = double(isA ? jnt.invMassScale[1] : jnt.invMassScale[3]);

		// Hoist point-lock world anchor rotation once per joint instead of per row.
		PxVec3 pointArmWorld(0.0f);
		PxVec3 pointDiff(0.0f);
		const bool isPointLock = (jnt.pointLock != 0u);
		if (isPointLock)
		{
			hasPointLock = true;
			PxVec3 rWA(0.0f), rWB(0.0f);
			PxVec3 anchorA = jnt.pointLocalA;
			PxVec3 anchorB = jnt.pointLocalB;
			if (jnt.bodyA < mBodies.size())
			{
				rWA = mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
				anchorA = mBodies[jnt.bodyA].p + rWA;
			}
			if (jnt.bodyB < mBodies.size())
			{
				rWB = mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
				anchorB = mBodies[jnt.bodyB].p + rWB;
			}
			pointArmWorld = isA ? rWA : rWB;
			pointDiff = anchorA - anchorB;
		}

		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = jnt.rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;

			PxVec3 jLin;
			PxVec3 jAng;
			double C;
			if (row.flags & eROW_POINT_LOCK)
			{
				hasPointLock = true;
				jLin = isA ? row.jLinA : row.jLinB;
				jAng = pointArmWorld.cross(jLin);
				C = double(row.jLinA.dot(pointDiff));
			}
			else
			{
				jLin = isA ? row.jLinA : row.jLinB;
				const PxVec3 rawJAng = isA ? row.jAngA : row.jAngB;
				jAng = linId ? rawJAng : (rawJAng * qw + qv.cross(rawJAng));
				C = double(evalRowC(jnt, r, NULL, NULL, PX_MAX_U32));
			}

			double fRaw = 0.0;
			double pen = 0.0;
			const double lo = double(row.minLambda);
			const double hi = double(row.maxLambda);
			const bool isBounded = (row.flags & (eROW_DRIVE | eROW_UNILATERAL)) != 0 || lo > -1.0e20 || hi < 1.0e20;
			if (row.flags & eROW_DRIVE)
			{
				pen = double(computeDriveRowPenalty(jnt, r));
				fRaw = pen * C;
			}
			else
			{
				pen = double(computeHardRowPenalty(jnt, r, invH2, NULL));
				fRaw = double(row.lambda) + pen * C;
			}
			if (isBounded)
			{
				if (nbBoundedChecks < 16u)
					boundedChecks[nbBoundedChecks++] = { fRaw, pen, lo, hi, jLin, jAng };
				else
					boundedOverflow = true;
			}

			double f = 0.0, kEff = 0.0;
			avbdBoundedRowForceAndStiffness<double>(fRaw, pen, lo, hi, f, kEff);
			if (row.flags & eROW_DRIVE)
				f -= double(row.driveBaseForce);

			const double j0 = double(jLin.x), j1 = double(jLin.y), j2 = double(jLin.z);
			const double j3 = double(jAng.x), j4 = double(jAng.y), j5 = double(jAng.z);
			const double jw0 = j0 * linScale, jw1 = j1 * linScale, jw2 = j2 * linScale;
			const double jw3 = j3 * angScale, jw4 = j4 * angScale, jw5 = j5 * angScale;

			g[0] += f * jw0; g[1] += f * jw1; g[2] += f * jw2;
			g[3] += f * jw3; g[4] += f * jw4; g[5] += f * jw5;

			if (kEff > 0.0)
			{
				const double s0 = kEff * jw0;
				H[0][0] += s0 * j0; H[0][1] += s0 * j1; H[0][2] += s0 * j2; H[0][3] += s0 * j3; H[0][4] += s0 * j4; H[0][5] += s0 * j5;
				const double s1 = kEff * jw1;
				H[1][1] += s1 * j1; H[1][2] += s1 * j2; H[1][3] += s1 * j3; H[1][4] += s1 * j4; H[1][5] += s1 * j5;
				const double s2 = kEff * jw2;
				H[2][2] += s2 * j2; H[2][3] += s2 * j3; H[2][4] += s2 * j4; H[2][5] += s2 * j5;
				const double s3 = kEff * jw3;
				H[3][3] += s3 * j3; H[3][4] += s3 * j4; H[3][5] += s3 * j5;
				const double s4 = kEff * jw4;
				H[4][4] += s4 * j4; H[4][5] += s4 * j5;
				H[5][5] += (kEff * jw5) * j5;
			}
		}
	}

	const double rhs[6] = { -g[0], -g[1], -g[2], -g[3], -g[4], -g[5] };
	double dx[6] = {};
	if (!solveCholesky6Double(H, rhs, b.lockFlags, dx))
		return;

	PxVec3 dp(static_cast<PxReal>(dx[0]), static_cast<PxReal>(dx[1]), static_cast<PxReal>(dx[2]));
	PxVec3 dth(static_cast<PxReal>(dx[3]), static_cast<PxReal>(dx[4]), static_cast<PxReal>(dx[5]));
	const PxReal stepSq = dp.magnitudeSquared() + dth.magnitudeSquared();
	if (stepSq <= 1.0e-18f)
		return;
	const PxReal rotMagSq = dth.magnitudeSquared();
	PxReal rotMag = 0.0f;
	if (rotMagSq > AVBD_EMBED_MAX_ROT_STEP * AVBD_EMBED_MAX_ROT_STEP)
	{
		rotMag = PxSqrt(rotMagSq);
		const PxReal s = AVBD_EMBED_MAX_ROT_STEP / rotMag;
		dp *= s;
		dth *= s;
		rotMag = AVBD_EMBED_MAX_ROT_STEP;
	}
	else if (rotMagSq > 4.0e-4f)
	{
		rotMag = PxSqrt(rotMagSq);
	}

	const PxVec3 origP = b.p;
	const PxQuat origQ = b.q;

	// Fast direct accept for linear quadratic subproblems with small rotation step
	// and unchanged active-set regime on any bounded/drive rows.
	if (!hasPointLock && !boundedOverflow && rotMagSq <= 4.0e-4f && rotErrW > 0.995)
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
				return;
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
			return;
		}
		alpha *= 0.5f;
	}
}

PxReal AvbdEmbeddedIslandBlock::updateDuals(PxReal h, PxReal totalDt, PxReal lengthScale)
{
	const PxReal invH2 = (h > 0.0f) ? (1.0f / (h * h)) : 0.0f;
	const PxReal stepScale = (h > 0.0f && totalDt > h) ? (totalDt / h) : 1.0f;
	const PxReal beta = (AVBD_EMBED_BETA / PxMax(lengthScale, 1.0e-6f)) * stepScale;
	PxReal maxErr = 0.0f;

	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		PxVec3 pointDiff(0.0f);
		const bool isPointLock = (jnt.pointLock != 0u);
		if (isPointLock)
		{
			PxVec3 anchorA = jnt.pointLocalA;
			PxVec3 anchorB = jnt.pointLocalB;
			if (jnt.bodyA < mBodies.size())
				anchorA = mBodies[jnt.bodyA].p + mBodies[jnt.bodyA].q.rotate(jnt.pointLocalA);
			if (jnt.bodyB < mBodies.size())
				anchorB = mBodies[jnt.bodyB].p + mBodies[jnt.bodyB].q.rotate(jnt.pointLocalB);
			pointDiff = anchorA - anchorB;
		}
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			EmbedRow& row = jnt.rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;
			if (row.flags & eROW_DRIVE)
			{
				row.lambda = 0.0f;
				continue;
			}

			const PxReal C = (row.flags & eROW_POINT_LOCK) ? row.jLinA.dot(pointDiff) : evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
			if (row.flags & eROW_UNILATERAL)
			{
				if (C < 0.0f)
					maxErr = PxMax(maxErr, -C);
			}
			else
			{
				maxErr = PxMax(maxErr, PxAbs(C));
			}
			PxReal dualStep = row.rho;
			(void)computeHardRowPenalty(jnt, r, invH2, &dualStep);

			const bool angularRow = (row.jLinA.magnitudeSquared() < 1.0e-12f && row.jLinB.magnitudeSquared() < 1.0e-12f);
			const PxReal rowBeta = angularRow ? (beta * AVBD_EMBED_BETA_ANG_SCALE) : beta;
			avbdUpdateHardRowDual(C, dualStep, row.minLambda, row.maxLambda, rowBeta, AVBD_EMBED_RHO_MAX, row.lambda, row.rho);
		}
	}
	return maxErr;
}

void AvbdEmbeddedIslandBlock::prepareFrameTGS(
	const PxTGSSolverBodyVel* solverVels,
	const PxTGSSolverBodyTxInertia* solverTxInertias,
	const PxTGSSolverBodyData* solverBodyDatas,
	PxReal stepDt,
	PxReal totalDt,
	PxU32 posIters,
	bool externalForcesEverySubstep,
	PxReal lengthScale,
	AvbdEmbeddedHistoryCache* historyCache)
{
	PX_UNUSED(solverTxInertias);
	PX_UNUSED(externalForcesEverySubstep);
	PX_UNUSED(lengthScale);

	mBodies.forceSize_Unsafe(0);
	mJoints.forceSize_Unsafe(0);
	mSolverIdxToLocal.clear();
	mAllPointLock = false;
	mSubstep0Captured = false;

	if (mPendingJoints.empty() || stepDt <= 0.0f)
		return;

	const PxU32 safePos = PxMax(posIters, 1u);
	mSweepsSubstep0 = PxClamp(48u / safePos, 6u, 14u);
	mSweepsPerSubstep = PxClamp(32u / safePos, 4u, 8u);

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
		for (PxU32 r = 0; r < AVBD_EMBED_MAX_ROWS; ++r)
			jnt.rows[r].rho = AVBD_EMBED_RHO_INIT;
	}

	if (mJoints.empty())
		return;

	buildIncidence();
	loadHistory(historyCache);

	const PxReal invH2 = 1.0f / (stepDt * stepDt);
	for (PxU32 i = 0; i < mBodies.size(); ++i)
	{
		EmbedBody& b = mBodies[i];
		b.massInvH2 = (b.isDynamic && b.invMass > 0.0f) ? (invH2 / b.invMass) : 0.0f;
		b.inertiaWorldInvH2 = b.isDynamic ? (b.worldInertia0 * invH2) : PxMat33(PxZero);
	}

	// Perform initial joint prep at frame-start pose so warm-start point locks and row counts align.
	for (PxU32 j = 0; j < mJoints.size(); ++j)
		refreshJoint(j, stepDt, totalDt, true);

	// Retain full sweep margin on large closed-loop mechanisms with multi-DOF/hinge joints (e.g. scissor lifts).
	if (mJoints.size() >= mBodies.size() && mJoints.size() >= 16u)
	{
		bool anyMultiDof = false;
		for (PxU32 j = 0; j < mJoints.size(); ++j)
		{
			if (mJoints[j].nbRows > 3u)
			{
				anyMultiDof = true;
				break;
			}
		}
		if (anyMultiDof)
		{
			mSweepsSubstep0 = PxClamp(96u / safePos, 10u, 24u);
			mSweepsPerSubstep = PxClamp(64u / safePos, 6u, 16u);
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
	const PxReal safeScale = PxMax(lengthScale, 1.0e-3f);
	const PxReal tol = 1.0e-4f * safeScale;
	const PxReal relLinRefThreshSq = (5.0e-3f * safeScale) * (5.0e-3f * safeScale);
	const PxReal rotRefThreshSq = 0.015f * 0.015f;

	// 1) Pull current TGS substep pose & TGS velocity (which already includes all contacts & RC impulses!).
	//    Keep pLin/qLin from the last joint linearization so we skip redundant D6JointSolverPrep calls
	//    when the substep drift stays well within the linear chart regime.
	bool entryNeedRefresh = false;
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
			if (!entryNeedRefresh && b.dAngLin.magnitudeSquared() > rotRefThreshSq)
				entryNeedRefresh = true;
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
			if (!entryNeedRefresh && b.dAngLin.magnitudeSquared() > rotRefThreshSq)
				entryNeedRefresh = true;
		}
	}
	if (!entryNeedRefresh)
	{
		for (PxU32 j = 0; j < mJoints.size(); ++j)
		{
			const EmbedJoint& jnt = mJoints[j];
			if (jnt.pointLock)
				continue;
			const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
			const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
			if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
			{
				entryNeedRefresh = true;
				break;
			}
		}
	}

	// 2) Substep lambda policy:
	//    Always reset hard-row lambda = 0 at the start of every substep s > 0 (since vTgs already
	//    carries the post-constraint velocity of substep s-1; carrying lambda across substeps would
	//    double-apply transient impact/contact impulses). Keep adaptive rho warm across substeps.
	if (substepIdx > 0u)
	{
		for (PxU32 j = 0; j < mJoints.size(); ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				if (!(jnt.rows[r].flags & eROW_DRIVE))
					jnt.rows[r].lambda = 0.0f;
			}
		}
	}

	// Refresh joints at start pose only when needed to capture finite-spring startC0 on substeps > 0.
	bool anyFiniteSpring = false;
	for (PxU32 j = 0; j < mJoints.size() && !anyFiniteSpring; ++j)
		for (PxU32 r = 0; r < mJoints[j].nbRows; ++r)
			if (mJoints[j].rows[r].flags & eROW_FINITE_SPRING)
				anyFiniteSpring = true;

	if (substepIdx > 0u && anyFiniteSpring)
	{
		for (PxU32 i = 0; i < nbBodies; ++i)
		{
			mBodies[i].p = mBodies[i].pStart;
			mBodies[i].q = mBodies[i].qStart;
			mBodies[i].pLin = mBodies[i].pStart;
			mBodies[i].qLin = mBodies[i].qStart;
			syncBodyCachedDeltas(mBodies[i]);
		}
		for (PxU32 j = 0; j < mJoints.size(); ++j)
			refreshJoint(j, stepDt, totalDt, true);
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
		}
		entryNeedRefresh = true;
	}

	if (entryNeedRefresh)
	{
		for (PxU32 i = 0; i < nbBodies; ++i)
		{
			if (mBodies[i].isDynamic || mBodies[i].isKinematic)
			{
				mBodies[i].pLin = mBodies[i].p;
				mBodies[i].qLin = mBodies[i].q;
				syncBodyCachedDeltas(mBodies[i]);
			}
		}
		for (PxU32 j = 0; j < mJoints.size(); ++j)
			refreshJoint(j, stepDt, totalDt, false);
	}

	// 3) Run adaptive AVBD primal-dual Gauss-Seidel sweeps for this substep (early exit only when
	//    BOTH constraint residuals and primal steps are within tolerance).
	const PxU32 nbSweeps = (substepIdx == 0u) ? mSweepsSubstep0 : mSweepsPerSubstep;
	for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
	{
		PxReal maxStep = 0.0f;
		bool needRefresh = false;
		for (PxU32 bi = 0; bi < nbBodies; ++bi)
		{
			if (mBodies[bi].isDynamic)
			{
				const PxVec3 prevP = mBodies[bi].p;
				const PxQuat prevQ = mBodies[bi].q;
				solveBodyPrimal(bi, invH2);
				maxStep = PxMax(maxStep, (mBodies[bi].p - prevP).magnitude());
				if (!(prevQ == mBodies[bi].q || prevQ == -mBodies[bi].q))
					maxStep = PxMax(maxStep, avbdQuatDeltaApply(prevQ, mBodies[bi].q).magnitude() * lengthScale);
				if (!needRefresh && mBodies[bi].dAngLin.magnitudeSquared() > rotRefThreshSq)
					needRefresh = true;
			}
		}
		if (!needRefresh)
		{
			for (PxU32 j = 0; j < mJoints.size(); ++j)
			{
				const EmbedJoint& jnt = mJoints[j];
				if (jnt.pointLock)
					continue;
				const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
				const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
				if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
				{
					needRefresh = true;
					break;
				}
			}
		}
		if (needRefresh)
		{
			for (PxU32 bi = 0; bi < nbBodies; ++bi)
			{
				mBodies[bi].pLin = mBodies[bi].p;
				mBodies[bi].qLin = mBodies[bi].q;
				syncBodyCachedDeltas(mBodies[bi]);
			}
			for (PxU32 j = 0; j < mJoints.size(); ++j)
				refreshJoint(j, stepDt, totalDt, false);
		}
		const PxReal maxErr = updateDuals(stepDt, totalDt, lengthScale);
		if ((sweep >= 1u || substepIdx > 0u) && maxErr <= tol && maxStep <= tol)
			break;
	}

	// 4) Write substep-consistent velocities straight back into TGS solverVels.
	//    TGS's integrateBodies(stepDt) runs right after and advances txI to (p, q).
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
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		PxVec3 subLin(0.0f);
		PxVec3 subAng(0.0f);
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = jnt.rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;
			if (row.flags & eROW_OUTPUT_FORCE)
			{
				PxReal force = row.lambda;
				if (row.flags & eROW_DRIVE)
				{
					const PxReal pen = computeDriveRowPenalty(jnt, r);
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
				jnt.substep0Lambda[r] = jnt.rows[r].lambda;
			mSubstep0Captured = true;
		}
	}
}

void AvbdEmbeddedIslandBlock::runVelProjectionSweeps(PxReal h, PxU32 nbSweeps)
{
	if (mJoints.empty() || h <= 0.0f)
		return;
	const PxReal invH2 = 1.0f / (h * h);
	const PxU32 nbBodies = mBodies.size();

	// Save position-step row state compactly (only active nbRows per joint) and check if
	// velocities are already constraint-consistent before running projection sweeps.
	PxU32 totalRows = 0u;
	for (PxU32 j = 0; j < mJoints.size(); ++j)
		totalRows += mJoints[j].nbRows;
	mSavedRowsScratch.resizeUninitialized(totalRows);
	SavedRowState* saved = mSavedRowsScratch.begin();

	PxU32 rowCursor = 0u;
	PxReal initMaxVelC = 0.0f;
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			EmbedRow& row = jnt.rows[r];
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
				// Keep only damping/velocity target during velocity projection;
				// do not subtract position-step driveBaseForce when stiffness is zeroed.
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
				// Only keep unilateral limits that were active (load-bearing) in position step.
				const PxReal activeLoad = jnt.isPgsMode ? jnt.accumLambda[r] : row.lambda;
				if (PxAbs(activeLoad) <= 1.0e-6f)
					row.flags |= eROW_INACTIVE;
				row.C0 = 0.0f;
				row.CLin = 0.0f;
				row.lambda = 0.0f;
				row.rho = 0.0f;
				row.minLambda = row.origMinLambda;
				row.maxLambda = row.origMaxLambda;
				if (!(row.flags & eROW_INACTIVE))
					initMaxVelC = PxMax(initMaxVelC, PxMax(0.0f, -evalRowC(jnt, r, NULL, NULL, PX_MAX_U32)));
			}
			else
			{
				// Bilateral equality: enforce J * v = 0 at current final pose with exact inertial penalty.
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

	if (initMaxVelC > 1.0e-5f)
	{
		for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
		{
			PxReal maxStep = 0.0f;
			for (PxU32 bi = 0; bi < nbBodies; ++bi)
			{
				if (mBodies[bi].isDynamic)
				{
					const PxVec3 prevP = mBodies[bi].p;
					const PxQuat prevQ = mBodies[bi].q;
					solveBodyPrimal(bi, invH2);
					maxStep = PxMax(maxStep, (mBodies[bi].p - prevP).magnitude());
					if (!(prevQ == mBodies[bi].q || prevQ == -mBodies[bi].q))
						maxStep = PxMax(maxStep, avbdQuatDeltaApply(prevQ, mBodies[bi].q).magnitude());
				}
			}
			PxReal maxVelC = 0.0f;
			for (PxU32 j = 0; j < mJoints.size(); ++j)
			{
				EmbedJoint& jnt = mJoints[j];
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					EmbedRow& row = jnt.rows[r];
					if (row.flags & (eROW_INACTIVE | eROW_DRIVE))
						continue;
					const PxReal C = evalRowC(jnt, r, NULL, NULL, PX_MAX_U32);
					maxVelC = PxMax(maxVelC, (row.flags & eROW_UNILATERAL) ? PxMax(0.0f, -C) : PxAbs(C));
					PxReal dualStep = row.rho;
					(void)computeHardRowPenalty(jnt, r, invH2, &dualStep);
					row.lambda = PxClamp(row.lambda + dualStep * C, row.minLambda, row.maxLambda);
				}
			}
			if (maxVelC <= 1.0e-5f && maxStep <= 1.0e-5f)
				break;
		}
	}

	// Restore saved position-step row state.
	rowCursor = 0u;
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			EmbedRow& row = jnt.rows[r];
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
			b.pStart = txI.body2WorldP;
			b.qStart = (txI.deltaBody2WorldQ * b.frameStartPose.q).getNormalized();
			b.pLin = b.pStart;
			b.qLin = b.qStart;
			const PxVec3 vTgs = sv.linearVelocity;
			const PxVec3 wTgs = txI.sqrtInvInertia * sv.angularVelocity;
			b.pHat = b.pStart + vTgs * stepDt;
			b.qHat = integrateQuatExact(b.qStart, wTgs, stepDt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
			b.worldInertia0 = computeWorldInertiaFromInv(b.invInertia, b.qStart);
			b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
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

	runVelProjectionSweeps(stepDt, 4u);

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (b.isDynamic)
		{
			PxVec3 vNew = (b.p - b.pStart) * invH;
			PxVec3 wNew = avbdAcceptedRotationDisplacement(b.qStart, b.q) * invH;
			applyLockFlagsToVel(b.lockFlags, vNew, wNew);
			if (vNew.isFinite() && wNew.isFinite())
			{
				solverVels[b.solverIdx].linearVelocity = vNew;
				solverVels[b.solverIdx].angularVelocity = b.sqrtInertia0 * wNew;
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

void AvbdEmbeddedIslandBlock::prepareFramePGS(
	const PxSolverBody* solverBodyPoolBase,
	const PxSolverBodyData* solverBodyDataPool,
	PxReal dt,
	PxU32 posIters,
	PxReal lengthScale,
	AvbdEmbeddedHistoryCache* historyCache)
{
	PX_UNUSED(solverBodyPoolBase);
	PX_UNUSED(lengthScale);

	mBodies.forceSize_Unsafe(0);
	mJoints.forceSize_Unsafe(0);
	mSolverIdxToLocal.clear();
	mAllPointLock = false;
	mSubstep0Captured = false;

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
		for (PxU32 r = 0; r < AVBD_EMBED_MAX_ROWS; ++r)
			jnt.rows[r].rho = AVBD_EMBED_RHO_INIT;
	}

	if (mJoints.empty())
		return;

	buildIncidence();
	loadHistory(historyCache);

	const PxReal invH2 = 1.0f / (dt * dt);
	for (PxU32 i = 0; i < mBodies.size(); ++i)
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

	// Initial joint prep at frame-start pose.
	for (PxU32 j = 0; j < mJoints.size(); ++j)
		refreshJoint(j, dt, dt, true);

	// Advance kinematic endpoints to prescribed end-of-frame pose after row prep.
	for (PxU32 i = 0; i < mBodies.size(); ++i)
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

	const PxReal safeScale = PxMax(lengthScale, 1.0e-3f);
	const PxReal tol = 1.0e-4f * safeScale;
	const PxReal relLinRefThreshSq = (5.0e-3f * safeScale) * (5.0e-3f * safeScale);
	const PxReal rotRefThreshSq = 0.015f * 0.015f;
	const PxReal idleDispThreshSq = (1.0e-6f * safeScale) * (1.0e-6f * safeScale);
	const PxReal idleRotThreshSq = 1.0e-6f * 1.0e-6f;

	// Havok-style incremental Block-GS projection inside PGS:
	// On iterIdx == 0, vPgs contains pre-solver velocity + iter 0 contacts/RC (zero AVBD impulses so far),
	// so AVBD solves the full-step problem with warm-started lambda.
	// On iterIdx > 0, vPgs already carries all previous AVBD impulses (accumLambda + prevDriveForce) plus
	// the new incremental contact/RC impulses; AVBD solves ONLY the incremental residual (deltaLambda
	// starting at 0, cumulative bounds [lo - accum, hi - accum], drive baseline = prevDriveForce).
	// This is an M-norm non-expansive projection with spectral radius <= 1 for any mass ratio.
	bool anyExternalChange = (iterIdx == 0u);
	bool entryNeedRefresh = (iterIdx == 0u);
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (!b.isDynamic)
			continue;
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
		if (!entryNeedRefresh && b.dAngLin.magnitudeSquared() > rotRefThreshSq)
			entryNeedRefresh = true;
	}
	if (!entryNeedRefresh)
	{
		for (PxU32 j = 0; j < mJoints.size(); ++j)
		{
			const EmbedJoint& jnt = mJoints[j];
			if (jnt.pointLock)
				continue;
			const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
			const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
			if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
			{
				entryNeedRefresh = true;
				break;
			}
		}
	}

	if (iterIdx > 0u && !anyExternalChange && maxJointResidual() <= tol)
	{
		if (iterIdx + 1u == posIters)
		{
			for (PxU32 j = 0; j < mJoints.size(); ++j)
			{
				EmbedJoint& jnt = mJoints[j];
				PxVec3 lin(0.0f);
				PxVec3 ang(0.0f);
				for (PxU32 r = 0; r < jnt.nbRows; ++r)
				{
					const EmbedRow& row = jnt.rows[r];
					if (row.flags & eROW_INACTIVE)
						continue;
					if (row.flags & eROW_OUTPUT_FORCE)
					{
						const PxReal force = (row.flags & eROW_DRIVE) ? jnt.prevDriveForce[r] : jnt.accumLambda[r];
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
					jnt.substep0Lambda[r] = jnt.accumLambda[r];
				mSubstep0Captured = true;
			}
		}
		return;
	}

	if (entryNeedRefresh)
	{
		for (PxU32 i = 0; i < nbBodies; ++i)
		{
			if (mBodies[i].isDynamic)
			{
				mBodies[i].pLin = mBodies[i].p;
				mBodies[i].qLin = mBodies[i].q;
				syncBodyCachedDeltas(mBodies[i]);
			}
		}
	}

	if (iterIdx > 0u)
	{
		for (PxU32 j = 0; j < mJoints.size(); ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				EmbedRow& row = jnt.rows[r];
				if (row.flags & eROW_DRIVE)
				{
					row.driveBaseForce = jnt.prevDriveForce[r];
					row.lambda = 0.0f;
				}
				else
				{
					row.lambda = 0.0f;
					row.minLambda = (row.origMinLambda <= -PX_MAX_F32 * 0.5f) ? row.origMinLambda : (row.origMinLambda - jnt.accumLambda[r]);
					row.maxLambda = (row.origMaxLambda >= PX_MAX_F32 * 0.5f) ? row.origMaxLambda : (row.origMaxLambda - jnt.accumLambda[r]);
				}
			}
			if (entryNeedRefresh)
				refreshJoint(j, dt, dt, false);
		}
	}
	else
	{
		for (PxU32 j = 0; j < mJoints.size(); ++j)
			refreshJoint(j, dt, dt, false);
	}

	const PxU32 nbSweeps = (iterIdx == 0u) ? mSweepsSubstep0 : mSweepsPerSubstep;
	for (PxU32 sweep = 0; sweep < nbSweeps; ++sweep)
	{
		PxReal maxStep = 0.0f;
		bool needRefresh = (iterIdx == 0u && sweep == 0u);
		for (PxU32 bi = 0; bi < nbBodies; ++bi)
		{
			if (mBodies[bi].isDynamic)
			{
				const PxVec3 prevP = mBodies[bi].p;
				const PxQuat prevQ = mBodies[bi].q;
				solveBodyPrimal(bi, invH2);
				maxStep = PxMax(maxStep, (mBodies[bi].p - prevP).magnitude());
				if (!(prevQ == mBodies[bi].q || prevQ == -mBodies[bi].q))
					maxStep = PxMax(maxStep, avbdQuatDeltaApply(prevQ, mBodies[bi].q).magnitude() * lengthScale);
				if (!needRefresh && mBodies[bi].dAngLin.magnitudeSquared() > rotRefThreshSq)
					needRefresh = true;
			}
		}
		if (!needRefresh)
		{
			for (PxU32 j = 0; j < mJoints.size(); ++j)
			{
				const EmbedJoint& jnt = mJoints[j];
				if (jnt.pointLock)
					continue;
				const PxVec3 dpA = (jnt.bodyA < nbBodies) ? mBodies[jnt.bodyA].dpLin : PxVec3(0.0f);
				const PxVec3 dpB = (jnt.bodyB < nbBodies) ? mBodies[jnt.bodyB].dpLin : PxVec3(0.0f);
				if ((dpA - dpB).magnitudeSquared() > relLinRefThreshSq)
				{
					needRefresh = true;
					break;
				}
			}
		}
		if (needRefresh)
		{
			for (PxU32 bi = 0; bi < nbBodies; ++bi)
			{
				mBodies[bi].pLin = mBodies[bi].p;
				mBodies[bi].qLin = mBodies[bi].q;
				syncBodyCachedDeltas(mBodies[bi]);
			}
			for (PxU32 j = 0; j < mJoints.size(); ++j)
				refreshJoint(j, dt, dt, false);
		}
		const PxReal maxErr = updateDuals(dt, dt, lengthScale);
		if ((sweep >= 1u || iterIdx > 0u) && maxErr <= tol && maxStep <= tol)
			break;
	}

	// Accumulate applied multipliers / drive baseline for subsequent PGS iterations & writeback.
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		EmbedJoint& jnt = mJoints[j];
		for (PxU32 r = 0; r < jnt.nbRows; ++r)
		{
			const EmbedRow& row = jnt.rows[r];
			if (row.flags & eROW_INACTIVE)
				continue;
			if (row.flags & eROW_DRIVE)
			{
				const PxReal pen = computeDriveRowPenalty(jnt, r);
				jnt.prevDriveForce[r] = PxClamp(pen * evalRowC(jnt, r, NULL, NULL, PX_MAX_U32), row.origMinLambda, row.origMaxLambda);
			}
			else
			{
				const PxReal nextAccum = (iterIdx == 0u) ? row.lambda : (jnt.accumLambda[r] + row.lambda);
				jnt.accumLambda[r] = PxClamp(nextAccum, row.origMinLambda, row.origMaxLambda);
			}
		}
	}

	// Write updated total delta-velocity back into PGS PxSolverBody.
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

	// On the final PGS position iteration, record frame writeback impulse from total accumulated force.
	if (iterIdx + 1u == posIters)
	{
		for (PxU32 j = 0; j < mJoints.size(); ++j)
		{
			EmbedJoint& jnt = mJoints[j];
			PxVec3 lin(0.0f);
			PxVec3 ang(0.0f);
			for (PxU32 r = 0; r < jnt.nbRows; ++r)
			{
				const EmbedRow& row = jnt.rows[r];
				if (row.flags & eROW_INACTIVE)
					continue;
				if (row.flags & eROW_OUTPUT_FORCE)
				{
					const PxReal force = (row.flags & eROW_DRIVE) ? jnt.prevDriveForce[r] : jnt.accumLambda[r];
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
				jnt.substep0Lambda[r] = jnt.accumLambda[r];
			mSubstep0Captured = true;
		}
	}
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

	// Save full-step poses, project current PGS velocities around the converged pose with C0 = 0.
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
			b.qStart = savedQ[i];
			b.pLin = savedP[i];
			b.qLin = savedQ[i];
			b.pHat = b.pStart + vPgs * dt;
			b.qHat = integrateQuatExact(b.qStart, wPgs, dt);
			b.p = b.pHat;
			b.q = b.qHat;
			syncBodyCachedDeltas(b);
			b.worldInertia0 = computeWorldInertiaFromInv(b.invInertia, b.qStart);
			b.inertiaWorldInvH2 = b.worldInertia0 * invH2;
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

	runVelProjectionSweeps(dt, 2u);

	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		EmbedBody& b = mBodies[i];
		if (b.isDynamic)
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

	PxMutex::ScopedLock lock(historyCache->getMutex());
	auto& entries = historyCache->getEntries();
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const EmbedJoint& jnt = mJoints[j];
		if (!jnt.constraint)
			continue;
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
			hist.lambda[r] = mSubstep0Captured ? jnt.substep0Lambda[r] : jnt.rows[r].lambda;
			hist.rho[r] = (r < jnt.nbRows) ? jnt.rows[r].rho : AVBD_EMBED_RHO_INIT;
		}
		entries[jnt.constraint] = hist;
	}
}

} // namespace Dy
} // namespace physx
