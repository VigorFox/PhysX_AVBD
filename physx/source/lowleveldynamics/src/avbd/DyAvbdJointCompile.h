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

#ifndef DY_AVBD_JOINT_COMPILE_H
#define DY_AVBD_JOINT_COMPILE_H

#include "avbd/DyAvbdInternal.h"
#include "avbd/DyAvbdJointMath.h"
#include "DyConstraint.h"
#include "DyConstraintPrep.h"
#include "DyCpuGpu1dConstraint.h"
#include "PxConstraintDesc.h"

namespace physx
{
namespace Dy
{

enum class AvbdJointCompileStatus : PxU8
{
	Ok = 0,
	NeedsRecompile = 1,
	Unsupported = 2,
	Invalid = 3
};

struct AvbdJointCompilePolicy
{
	PxReal dt;
	bool beginStep;
	bool requireFixedRowCount;
	bool allowRetiredPointFastPath;
	bool featherstoneCoupling;
};

struct AvbdJointCompileInput
{
	const Constraint* constraint;
	PxU32 bodyA;
	PxU32 bodyB;
	PxU32 oldNbRows;
	PxTransform frameA;
	PxTransform frameB;
	const AvbdSolverBody* bodies;
	PxU32 bodyCount;
	AvbdJointCompilePolicy policy;
};

struct AvbdJointCompileResult
{
	AvbdJointCompileStatus status;
	PxU32 nbRows;
	bool topologyChanged;
	bool groundedCandidate;
	bool pointLock;
	bool finiteSprings;
	bool usedRetiredPointFastPath;
};

struct AvbdSerialJointRowWriter
{
	AvbdRows& rows;
	AvbdRowBuilder current;

	PX_FORCE_INLINE explicit AvbdSerialJointRowWriter(AvbdRows& targetRows) : rows(targetRows) {}

	PX_FORCE_INLINE void beginRow(PxU32 /*r*/, AvbdRow*& outHeader, AvbdScalarRowPayload*& outScalar)
	{
		PxMemZero(&current, sizeof(current));
		outHeader = &current.header();
		outScalar = &current.scalar();
	}

	PX_FORCE_INLINE void endRow(PxU32 /*r*/)
	{
		rows.pushBack(current);
	}
};

struct AvbdInPlaceJointRowWriter
{
	AvbdRows& rows;
	PxU32 rowOffset;

	PX_FORCE_INLINE AvbdInPlaceJointRowWriter(AvbdRows& targetRows, PxU32 offset)
		: rows(targetRows), rowOffset(offset)
	{
	}

	PX_FORCE_INLINE void beginRow(PxU32 r, AvbdRow*& outHeader, AvbdScalarRowPayload*& outScalar)
	{
		AvbdRowRef dst = rows[rowOffset + r];
		const PxU32 sIdx = dst.header().scalarIndex;
		PxMemZero(&dst.header(), sizeof(AvbdRow));
		dst.header().scalarIndex = sIdx;
		PxMemZero(&dst.scalar(), sizeof(AvbdScalarRowPayload));
		outHeader = &dst.header();
		outScalar = &dst.scalar();
	}

	PX_FORCE_INLINE void endRow(PxU32 /*r*/) {}
};

// Synchronize solved primal/dual row state (lambda, rho) back into persistent per-joint state.
PX_FORCE_INLINE void avbdSyncJointDualState(
	const AvbdRows& rows, PxU32 rowStart, PxU32 nbRows, AvbdJointState& state)
{
	const PxU32 totalRows = rows.size();
	for(PxU32 r = 0; r < nbRows && rowStart + r < totalRows; ++r)
	{
		const AvbdRowConstRef row = rows[rowStart + r];
		state.lambda[r] = row.scalar().lambda;
		state.rho[r] = row.scalar().rho;
	}
}

// Pre-cache step-invariant joint row mobility (1 / (J M^-1 J^T)) and point-lock
// endpoint mass bounds so primal/dual/energy hot loops avoid repeated qStart.rotateInv + div.
PX_FORCE_INLINE void avbdCacheJointRowMobility(
	const AvbdRow& hdr, AvbdScalarRowPayload& scl,
	const AvbdSolverBody* bodies, PxU32 bodyCount)
{
	if(hdr.flags & (eAVBD_ROW_INACTIVE | eAVBD_ROW_CONTACT | eAVBD_ROW_SOFT_PAIR))
	{
		scl.cachedMobilityValid = 0u;
		return;
	}
	if((hdr.flags & eAVBD_ROW_DRIVE) && !scl.j.accelerationDrive)
	{
		scl.j.cachedInvMobility = 0.0f;
		scl.j.cachedPointMinMass = 0.0f;
		scl.j.cachedPointMaxMass = 0.0f;
		scl.cachedMobilityValid = 1u;
		return;
	}
	PxReal mobility = 0.0f;
	PxReal minMass = PX_MAX_F32;
	PxReal maxMass = 0.0f;
	if(hdr.bodyA < bodyCount && avbdBodyResponds(bodies[hdr.bodyA]))
	{
		const AvbdSolverBody& bA = bodies[hdr.bodyA];
		mobility += avbdEndpointRowMobility(bA.invMass, bA.invInertia, bA.qStart, scl.j.jLinA, scl.j.jAngA);
		if(hdr.flags & eAVBD_ROW_POINT_LOCK)
		{
			const PxReal mA = 1.0f / bA.invMass;
			minMass = PxMin(minMass, mA);
			maxMass = PxMax(maxMass, mA);
		}
	}
	if(hdr.bodyB < bodyCount && avbdBodyResponds(bodies[hdr.bodyB]))
	{
		const AvbdSolverBody& bB = bodies[hdr.bodyB];
		mobility += avbdEndpointRowMobility(bB.invMass, bB.invInertia, bB.qStart, scl.j.jLinB, scl.j.jAngB);
		if(hdr.flags & eAVBD_ROW_POINT_LOCK)
		{
			const PxReal mB = 1.0f / bB.invMass;
			minMass = PxMin(minMass, mB);
			maxMass = PxMax(maxMass, mB);
		}
	}
	scl.j.cachedInvMobility = (PxIsFinite(mobility) && mobility > 1.0e-12f) ? (1.0f / mobility) : 0.0f;
	scl.j.cachedPointMinMass = (maxMass > 0.0f) ? minMass : 0.0f;
	scl.j.cachedPointMaxMass = maxMass;
	scl.cachedMobilityValid = 1u;
}

// Single authoritative per-joint row compiler shared across serial rebuild
// (refreshJointRows), parallel range refresh (refreshJointRange), and
// small-island in-place refresh (refreshSingleJointInPlace).
// Zero heap allocation, zero virtual dispatch, and explicit NeedsRecompile on
// fixed-slot row-count changes without touching caller-owned output rows.
template <typename RowWriter>
inline AvbdJointCompileResult avbdCompileStandardJointRows(
	const AvbdJointCompileInput& in,
	AvbdJointState& state,
	RowWriter& writer)
{
	AvbdJointCompileResult result = {
		AvbdJointCompileStatus::Invalid, 0u, false, false, false, false, false
	};

	if(!in.constraint)
		return result;

	const Constraint& c = *in.constraint;
	if(!c.solverPrep)
		return result;

	const AvbdJointCompilePolicy& policy = in.policy;
	const PxU32 bodyA = in.bodyA;
	const PxU32 bodyB = in.bodyB;
	const AvbdSolverBody* bodies = in.bodies;
	const PxU32 bodyCount = in.bodyCount;

	if(policy.allowRetiredPointFastPath && !policy.beginStep &&
		state.pointLock && state.pointInitialized && in.oldNbRows == 3u)
	{
		PxVec3 anchorAWorld = state.pointLocalA;
		PxVec3 anchorBWorld = state.pointLocalB;
		PxVec3 startAnchorA = state.pointLocalA;
		PxVec3 startAnchorB = state.pointLocalB;
		if(bodyA < bodyCount)
		{
			anchorAWorld = avbdWorldPoint(bodies[bodyA], state.pointLocalA);
			startAnchorA = bodies[bodyA].pStart + bodies[bodyA].qStart.rotate(state.pointLocalA);
		}
		if(bodyB < bodyCount)
		{
			anchorBWorld = avbdWorldPoint(bodies[bodyB], state.pointLocalB);
			startAnchorB = bodies[bodyB].pStart + bodies[bodyB].qStart.rotate(state.pointLocalB);
		}
		for(PxU32 r = 0; r < 3u; ++r)
		{
			const PxVec3 axis = r == 0u ? PxVec3(1.0f, 0.0f, 0.0f) :
				(r == 1u ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
			AvbdRow* hdr = NULL;
			AvbdScalarRowPayload* scl = NULL;
			writer.beginRow(r, hdr, scl);
			hdr->bodyA = bodyA;
			hdr->bodyB = bodyB;
			hdr->flags = eAVBD_ROW_POINT_LOCK |
				(state.pointOutputForce ? eAVBD_ROW_OUTPUT_FORCE : 0u);
			scl->n = axis;
			scl->rA = state.pointLocalA;
			scl->rB = state.pointLocalB;
			scl->j.jLinA = axis;
			scl->j.jLinB = -axis;
			scl->j.jAngA = bodyA < bodyCount ?
				bodies[bodyA].q.rotate(state.pointLocalA).cross(axis) : PxVec3(0.0f);
			scl->j.jAngB = bodyB < bodyCount ?
				bodies[bodyB].q.rotate(state.pointLocalB).cross(-axis) : PxVec3(0.0f);
			scl->C0 = axis.dot(startAnchorA - startAnchorB);
			scl->j.CLin = axis.dot(anchorAWorld - anchorBWorld);
			scl->lambda = state.lambda[r];
			scl->minLambda = state.pointMinLambda[r];
			scl->maxLambda = state.pointMaxLambda[r];
			scl->rho = policy.featherstoneCoupling ? state.rho[r] : AVBD_POINT_LOCK_PENALTY;
			avbdCacheJointRowMobility(*hdr, *scl, bodies, bodyCount);
			writer.endRow(r);
		}
		result.status = AvbdJointCompileStatus::Ok;
		result.nbRows = 3u;
		result.pointLock = true;
		result.usedRetiredPointFastPath = true;
		return result;
	}

	Px1DConstraint rows[MAX_CONSTRAINT_ROWS];
	setupConstraintRows(rows, MAX_CONSTRAINT_ROWS);
	// Identity: contact/joint mass-inertia scale is unsupported on AVBD.
	PxConstraintInvMassScale massScale(1.0f, 1.0f, 1.0f, 1.0f);
	PxVec3p bodyAWorldOffset(0.0f);
	PxVec3p cAtW(0.0f), cBtW(0.0f);
	const bool extended = (c.flags & PxConstraintFlag::eENABLE_EXTENDED_LIMITS) != 0;
	// A single translational row can change direction discontinuously when
	// an attachment passes through its guide. Keep the step-start tangent
	// and impulse bounds together throughout the nonlinear iterations.
	const bool freeze = !policy.beginStep && state.linearStep;
	const PxTransform frameA = freeze ? PxTransform(bodies[bodyA].pStart, bodies[bodyA].qStart) : in.frameA;
	const PxTransform frameB = freeze ? PxTransform(bodies[bodyB].pStart, bodies[bodyB].qStart) : in.frameB;
	const PxU32 rawNbRows = (*c.solverPrep)(rows, bodyAWorldOffset,
		MAX_CONSTRAINT_ROWS, massScale, c.constantBlock, frameA, frameB,
		extended, cAtW, cBtW);
	const PxU32 newNbRows = PxMin(rawNbRows, AVBD_MAX_JOINT_ROWS);

	if(policy.requireFixedRowCount && newNbRows != in.oldNbRows)
	{
		result.status = AvbdJointCompileStatus::NeedsRecompile;
		result.nbRows = newNbRows;
		result.topologyChanged = true;
		return result;
	}

	if(policy.beginStep)
	{
		state.linearStep = newNbRows == 1 && bodyA < bodyCount && bodyB < bodyCount &&
			rows[0].velocityTarget == 0 && rows[0].solveHint == PxConstraintSolveHint::eNONE &&
			!(rows[0].flags & PxU16(Px1DConstraintFlag::eSPRING | Px1DConstraintFlag::eRESTITUTION |
				Px1DConstraintFlag::eHAS_DRIVE_LIMIT)) && rows[0].angular0.isZero() && rows[0].angular1.isZero() &&
			!rows[0].linear0.isZero() && !rows[0].linear1.isZero();
		state.passiveLock = PxU8(newNbRows == 6u);
		for(PxU32 r = 0; r < newNbRows && state.passiveLock; ++r)
			state.passiveLock = PxU8(rows[r].solveHint == PxConstraintSolveHint::eEQUALITY &&
				rows[r].velocityTarget == 0.0f && !(rows[r].flags & Px1DConstraintFlag::eSPRING));
		state.axialCandidate = PxU8(newNbRows == 5u || newNbRows == 7u);
		for(PxU32 r = 0; r < newNbRows && state.axialCandidate; ++r)
			state.axialCandidate = PxU8((r >= 5 || rows[r].solveHint == PxConstraintSolveHint::eEQUALITY) &&
				rows[r].velocityTarget == 0.0f && !(rows[r].flags & Px1DConstraintFlag::eSPRING) &&
				!(rows[r].flags & Px1DConstraintFlag::eRESTITUTION) && !(rows[r].flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT));
		if(!c.bodyCore0 || !c.bodyCore1)
			result.groundedCandidate = state.passiveLock || state.axialCandidate;
	}

	state.body0WorldOffset = bodyAWorldOffset;

	// Finite material coordinates require a stable bilateral spring program.
	// A limit can insert/reorder rows after prediction; never reuse a C0 by
	// slot across that change. Such programs retain their velocity contract.
	bool finiteSprings = newNbRows > 0u;
	for(PxU32 r = 0; r < newNbRows; ++r)
		finiteSprings &= (rows[r].flags & Px1DConstraintFlag::eSPRING) != 0 &&
			rows[r].mods.spring.stiffness > 0.0f &&
			rows[r].minImpulse < 0.0f && rows[r].maxImpulse > 0.0f;
	if(!finiteSprings || (!policy.beginStep && newNbRows != in.oldNbRows))
		for(PxU32 r = 0; r < AVBD_MAX_JOINT_ROWS; ++r)
			if(state.integratedInitialized[r] == 2u || newNbRows != in.oldNbRows)
				state.integratedInitialized[r] = 0u;
	if(policy.beginStep && finiteSprings)
		for(PxU32 r = 0; r < newNbRows; ++r)
		{
			state.integratedC0[r] = rows[r].geometricError;
			state.integratedInitialized[r] = 2u;
		}
	for(PxU32 r = 0; r < newNbRows; ++r)
		finiteSprings &= state.integratedInitialized[r] == 2u;

	// A pure point joint is emitted as exactly three bilateral translation rows.
	// Compile the three-dimensional row space in a fixed world basis so its
	// scalar multipliers do not rotate with solverPrep's local basis across sweeps.
	const bool pointLock = avbdIsPointLock1DRows(rows, newNbRows);
	// Spherical limits and D6 angular drives precede the three point
	// equalities. Keep their translation basis fixed as well, without
	// classifying the complete joint as a point-only network.
	const PxU32 pointFirst = newNbRows > 3 ? newNbRows-3 : 0;
	bool mixedPoint = newNbRows > 3 && avbdIsPointLock1DRows(rows + pointFirst, 3);
	for(PxU32 r = 0; mixedPoint && r < newNbRows; ++r)
		mixedPoint = r < pointFirst ? rows[r].linear0.isZero() && rows[r].linear1.isZero() :
			rows[r].solveHint == PxConstraintSolveHint::eEQUALITY && rows[r].velocityTarget == 0 &&
			rows[r].minImpulse == -PX_MAX_REAL && rows[r].maxImpulse == PX_MAX_REAL;
	const bool hasPoint = pointLock || mixedPoint;
	const bool hadPoint = state.pointInitialized != 0u && in.oldNbRows >= 3u;
	if(hasPoint && !state.pointInitialized)
	{
		// The first compile occurs at the authored joint pose. Persist these
		// local anchors; later solverPrep calls move cAtW's stabilized arm as
		// the violation changes.
		const PxVec3 anchorAWorld = PxVec3(cAtW);
		const PxVec3 anchorBWorld = PxVec3(cBtW);
		state.pointLocalA = bodyA < bodyCount ?
			bodies[bodyA].q.rotateInv(anchorAWorld - bodies[bodyA].p) : anchorAWorld;
		state.pointLocalB = bodyB < bodyCount ?
			bodies[bodyB].q.rotateInv(anchorBWorld - bodies[bodyB].p) : anchorBWorld;
	}
	if(newNbRows != in.oldNbRows)
	{
		// Spherical limits prepend angular stop rows before the three point-lock
		// equalities. When row count changes, keep the three tail point multipliers
		// aligned to their world axes and clear shifted prefix rows so linear anchor
		// forces never leak into angular limit torques (or vice versa).
		if(hasPoint && hadPoint)
		{
			const PxU32 oldPointFirst = in.oldNbRows - 3u;
			PxReal ptLam[3], ptRho[3];
			for(PxU32 k = 0; k < 3u; ++k)
			{
				ptLam[k] = state.lambda[oldPointFirst + k];
				ptRho[k] = state.rho[oldPointFirst + k];
			}
			for(PxU32 r = 0; r < pointFirst; ++r)
			{
				state.lambda[r] = 0.0f;
				state.rho[r] = AVBD_RHO;
			}
			for(PxU32 k = 0; k < 3u; ++k)
			{
				state.lambda[pointFirst + k] = ptLam[k];
				state.rho[pointFirst + k] = ptRho[k];
			}
		}
		else
		{
			for(PxU32 r = in.oldNbRows; r < newNbRows; ++r)
			{
				state.lambda[r] = 0.0f;
				state.rho[r] = AVBD_RHO;
			}
		}
	}
	state.pointLock = PxU8(pointLock);
	state.pointInitialized = PxU8(hasPoint);

	PxVec3 anchorAWorld = state.pointLocalA;
	PxVec3 anchorBWorld = state.pointLocalB;
	if(hasPoint && bodyA < bodyCount)
		anchorAWorld = avbdWorldPoint(bodies[bodyA], state.pointLocalA);
	if(hasPoint && bodyB < bodyCount)
		anchorBWorld = avbdWorldPoint(bodies[bodyB], state.pointLocalB);

	PxVec3 startAnchorA = state.pointLocalA;
	PxVec3 startAnchorB = state.pointLocalB;
	if(hasPoint && bodyA < bodyCount)
		startAnchorA = bodies[bodyA].pStart + bodies[bodyA].qStart.rotate(state.pointLocalA);
	if(hasPoint && bodyB < bodyCount)
		startAnchorB = bodies[bodyB].pStart + bodies[bodyB].qStart.rotate(state.pointLocalB);

	const PxReal dt = policy.dt;
	PxReal pointPenalty = AVBD_POINT_LOCK_PENALTY;
	// Balance the anchor and hard angular stop at the inertial scale of
	// the relative coordinate. A drive already has authored stiffness.
	if(mixedPoint && !policy.featherstoneCoupling && dt > 0)
	{
		const PxReal invMass = (bodyA < bodyCount ? bodies[bodyA].invMass : 0.f) +
			(bodyB < bodyCount ? bodies[bodyB].invMass : 0.f);
		for(PxU32 r = 0; r < pointFirst && invMass > 0; ++r)
			if(rows[r].minImpulse == 0 && !(rows[r].flags & Px1DConstraintFlag::eSPRING))
			{
				pointPenalty = PxMin(pointPenalty, PxSqrt(pointPenalty / invMass) / dt);
				break;
			}
	}
	state.passiveWorldStops = !hasPoint && newNbRows > 0 && !policy.featherstoneCoupling;
	for(PxU32 r = 0; r < newNbRows; ++r)
	{
		const Px1DConstraint& row1d = rows[r];
		AvbdRow* hdr = NULL;
		AvbdScalarRowPayload* scl = NULL;
		writer.beginRow(r, hdr, scl);
		hdr->bodyA = bodyA;
		hdr->bodyB = bodyB;
		hdr->flags = 0u;

		scl->mixedPoint = PxU8(mixedPoint);
		const bool pointRow = hasPoint && r >= pointFirst;
		if(pointRow)
		{
			const PxU32 dim = r - pointFirst;
			const PxVec3 axis = dim == 0u ? PxVec3(1.0f, 0.0f, 0.0f) :
				(dim == 1u ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
			scl->n = axis;
			scl->rA = state.pointLocalA;
			scl->rB = state.pointLocalB;
			scl->j.jLinA = axis;
			scl->j.jLinB = -axis;
			scl->j.jAngA = bodyA < bodyCount ?
				bodies[bodyA].q.rotate(state.pointLocalA).cross(axis) : PxVec3(0.0f);
			scl->j.jAngB = bodyB < bodyCount ?
				bodies[bodyB].q.rotate(state.pointLocalB).cross(-axis) : PxVec3(0.0f);
			scl->C0 = axis.dot(startAnchorA - startAnchorB);
			scl->j.CLin = axis.dot(anchorAWorld - anchorBWorld);
			hdr->flags = eAVBD_ROW_POINT_LOCK;
		}
		else
		{
			// PhysX J = {linear0, angular0, -linear1, -angular1}.
			scl->j.jLinA = row1d.linear0;
			scl->j.jAngA = row1d.angular0;
			scl->j.jLinB = -row1d.linear1;
			scl->j.jAngB = -row1d.angular1;
			const bool angularOnly = row1d.linear0.magnitudeSquared() < 1.0e-12f &&
				row1d.linear1.magnitudeSquared() < 1.0e-12f &&
				(row1d.angular0.magnitudeSquared() +
				 row1d.angular1.magnitudeSquared()) > 1.0e-12f;
			// A transmission reports a step-start error. It can couple two
			// angles or one angle and one translation (rack and pinion).
			// Refreshing solverPrep does not advance the reported coordinates.
			const bool angularPair = angularOnly && row1d.angular0.magnitudeSquared() > 1.0e-12f &&
				row1d.angular1.magnitudeSquared() > 1.0e-12f;
			const bool angularLinear = (row1d.flags & Px1DConstraintFlag::eANGULAR_CONSTRAINT) &&
				((row1d.linear0.isZero() && !row1d.angular0.isZero() &&
				  row1d.angular1.isZero() && !row1d.linear1.isZero()) ||
				 (row1d.linear1.isZero() && !row1d.angular1.isZero() &&
				  row1d.angular0.isZero() && !row1d.linear0.isZero()));
			const bool angularCoupling = newNbRows == 1u && (angularPair || angularLinear) &&
				row1d.minImpulse < 0.0f && row1d.maxImpulse > 0.0f &&
				(row1d.flags & Px1DConstraintFlag::eSPRING) == 0;
			// A hard angular motor is a per-step displacement target, even
			// when solverPrep emits it alongside the hinge's five lock rows.
			const bool angularMotor = angularOnly &&
				(row1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT) &&
				!(row1d.flags & Px1DConstraintFlag::eSPRING);
			// A world-space stop with fixed arms (e.g. suspension compression)
			// supplies the gap once, independent of the poses passed to solverPrep.
			const bool fixedStop = (row1d.flags & Px1DConstraintFlag::eANGULAR_CONSTRAINT) &&
				!(row1d.flags & Px1DConstraintFlag::eSPRING) &&
				row1d.solveHint == PxConstraintSolveHint::eINEQUALITY && row1d.minImpulse == 0.0f &&
				((bodyB >= bodyCount && !row1d.linear0.isZero() && row1d.linear1.isZero() && row1d.angular1.isZero()) ||
				 (bodyA >= bodyCount && !row1d.linear1.isZero() && row1d.linear0.isZero() && row1d.angular0.isZero()));
			const bool restitution = (row1d.flags & Px1DConstraintFlag::eRESTITUTION) != 0;
			state.passiveWorldStops &= fixedStop && !restitution && row1d.velocityTarget == 0 &&
				row1d.geometricError <= 0 && row1d.maxImpulse == PX_MAX_REAL;
			const bool integrated = angularCoupling || angularMotor || fixedStop || state.linearStep;
			if((integrated || restitution) && !state.integratedInitialized[r])
			{
				// A bounce replaces the bias and velocity target. Freeze the
				// incoming speed before a refresh can move the row off its stop.
				PxReal bounce = 0.0f;
				if(restitution && policy.beginStep)
				{
					PxReal speed = 0.0f;
					if(bodyA < bodyCount)
						speed += scl->j.jLinA.dot(bodies[bodyA].linVel) + scl->j.jAngA.dot(bodies[bodyA].angVel);
					if(bodyB < bodyCount)
						speed += scl->j.jLinB.dot(bodies[bodyB].linVel) + scl->j.jAngB.dot(bodies[bodyB].angVel);
					bounce = computeBounceVelocity(row1d.flags, speed, row1d.mods.bounce.velocityThreshold,
						row1d.mods.bounce.restitution, row1d.geometricError);
				}
				if(bounce != 0.0f || integrated || (row1d.minImpulse < 0 && row1d.maxImpulse > 0))
				{
					state.integratedC0[r] = bounce != 0.0f ? -bounce * dt :
						row1d.geometricError - row1d.velocityTarget * dt;
					state.integratedInitialized[r] = 1u;
				}
			}
			scl->integratedMotion = PxU8((integrated || restitution) && state.integratedInitialized[r] == 1u);
			scl->C0 = scl->integratedMotion ? state.integratedC0[r] : row1d.geometricError;
			scl->j.CLin = scl->C0;
		}

		scl->lambda = state.lambda[r];
		// A PhysX impulse acts along +J on body A; the AL coefficient is the
		// energy gradient, so the physical force is -J*coeff and row bounds flip sign.
		scl->minLambda = -row1d.maxImpulse;
		scl->maxLambda = -row1d.minImpulse;
		if((row1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT) &&
			!(c.flags & PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES) && dt > 0.0f)
		{
			// Solver multipliers are forces. Keep unbounded drives finite.
			const PxReal threshold = PX_MAX_REAL * PxMin(dt, 1.0f);
			scl->minLambda = scl->minLambda <= -threshold ? -PX_MAX_REAL : scl->minLambda / dt;
			scl->maxLambda = scl->maxLambda >= threshold ? PX_MAX_REAL : scl->maxLambda / dt;
		}
		if(row1d.minImpulse >= 0.0f && row1d.maxImpulse > 0.0f)
			hdr->flags |= eAVBD_ROW_UNILATERAL;
		if(row1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE)
			hdr->flags |= eAVBD_ROW_OUTPUT_FORCE;
		if(pointLock && r < 3u)
		{
			state.pointOutputForce = PxU8((row1d.flags & Px1DConstraintFlag::eOUTPUT_FORCE) != 0);
			state.pointMinLambda[r] = scl->minLambda;
			state.pointMaxLambda[r] = scl->maxLambda;
		}
		if(row1d.flags & Px1DConstraintFlag::eSPRING)
		{
			hdr->flags |= eAVBD_ROW_DRIVE;
			const PxReal k = PxMax(row1d.mods.spring.stiffness, 0.0f);
			const PxReal d = PxMax(row1d.mods.spring.damping, 0.0f);
			scl->j.driveStiffness = k;
			scl->j.driveDampingOverDt = dt > 0.0f ? d / dt : 0.0f;
			scl->j.driveVelocityTarget = row1d.velocityTarget * dt;
			if(finiteSprings)
			{
				hdr->kernelId = eAVBD_ROW_KERNEL_FINITE_SPRING;
				scl->C0 = state.integratedC0[r];
			}
			scl->j.accelerationDrive = PxU8(
				(row1d.flags & Px1DConstraintFlag::eACCELERATION_SPRING) != 0);
			state.rho[r] = k + scl->j.driveDampingOverDt;
			scl->lambda = 0.0f;
			if(state.rho[r] <= 0.0f)
				hdr->flags |= eAVBD_ROW_INACTIVE;
		}
		scl->rho = (pointRow && !policy.featherstoneCoupling) ? pointPenalty : state.rho[r];
		if(mixedPoint && !pointRow && (hdr->flags & eAVBD_ROW_UNILATERAL) &&
			!(hdr->flags & eAVBD_ROW_DRIVE) && !policy.featherstoneCoupling)
		{
			const PxReal leverA = bodyA < bodyCount ? (anchorAWorld - bodies[bodyA].p).cross(scl->j.jAngA).magnitudeSquared() : 0;
			const PxReal leverB = bodyB < bodyCount ? (anchorBWorld - bodies[bodyB].p).cross(scl->j.jAngB).magnitudeSquared() : 0;
			// Convert force per length to torque per radian via the lever arm.
			scl->rho = PxMax(scl->rho, PxMin(AVBD_RHO_MAX, pointPenalty * PxMax(leverA, leverB)));
		}
		scl->reactionOutput = NULL;
		avbdCacheJointRowMobility(*hdr, *scl, bodies, bodyCount);
		writer.endRow(r);
	}

	result.status = AvbdJointCompileStatus::Ok;
	result.nbRows = newNbRows;
	result.topologyChanged = (newNbRows != in.oldNbRows);
	result.pointLock = pointLock;
	result.finiteSprings = finiteSprings;
	return result;
}

struct AvbdJointWritebackResult
{
	PxVec3 linearImpulse;
	PxVec3 angularImpulse;
	bool broken;
};

// Shared constraint writeback and breakage evaluation used by both serial
// writeJointConstraintWriteback() and parallel finishJointRange().
inline AvbdJointWritebackResult avbdComputeAndApplyJointWriteback(
	AvbdRows& rows,
	PxArray<AvbdSolverBody>& bodies,
	const AvbdRowProgram& program,
	const AvbdJointSrc& src,
	const AvbdJointState* stateOrNull,
	PxU32 rowStart,
	PxReal dt,
	Cm::PinnableArray<ConstraintWriteback>& pool)
{
	AvbdJointWritebackResult out = { PxVec3(0.0f), PxVec3(0.0f), false };
	const PxU32 nbRows = src.nbRows;
	const PxU32 totalRows = rows.size();
	const PxU32 bodyCount = bodies.size();
	PxVec3 lin(0.0f);
	PxVec3 ang(0.0f);

	// A fixed-arm stop supplies geometric compression at step start. Solve
	// its velocity complementarity without that bias, keeping the position
	// correction in the pose. Only a single writer may own this body's rows.
	if(stateOrNull && stateOrNull->passiveWorldStops && nbRows && rowStart + nbRows <= totalRows && dt > 0)
	{
		const bool sideA = src.bodyA < bodyCount;
		const PxU32 i = sideA ? src.bodyA : src.bodyB;
		if(i < bodyCount && i + 1 < program.blockOffsets.size())
		{
			auto& body = bodies[i];
			const PxU32 first = program.blockOffsets[i];
			if(program.blockOffsets[i+1] == first + nbRows && program.blockRows[first] == rowStart &&
				body.core && avbdBodyResponds(body) && !body.artic && !body.motion.kind && !body.core->lockFlags)
			{
				PxVec3 v = body.linVel, w = body.angVel;
				PxReal impulses[AVBD_MAX_JOINT_ROWS] = {};
				for(PxU32 sweep = 0; sweep < 12; ++sweep)
				{
					PxReal changed = 0;
					for(PxU32 r = 0; r < nbRows; ++r)
					{
						const auto& s = rows[rowStart+r].scalar();
						const PxVec3 n = sideA ? s.j.jLinA.vec() : s.j.jLinB.vec();
						const PxVec3 t = sideA ? s.j.jAngA.vec() : s.j.jAngB.vec();
						const PxReal speed = n.dot(v) + t.dot(w);
						const PxReal next = PxMax(0.f, impulses[r] - speed * s.j.cachedInvMobility);
						const PxReal delta = next - impulses[r];
						if(delta == 0) continue;
						changed = PxMax(changed, PxAbs(speed));
						impulses[r] = next;
						v += n * (body.invMass * delta);
						w += (body.invInertiaWorld * t) * delta;
					}
					if(changed < 1.e-6f) break;
				}
				for(PxU32 r = 0; r < nbRows; ++r) rows[rowStart+r].scalar().lambda = -impulses[r] / dt;
				body.outputLinVel = v;
				body.outputAngVel = w;
				body.hasVelocityProjection = true;
			}
		}
	}

	// Position recovery has no kinetic impulse. For a two-body component
	// with just one passive translation row, J M^-1 J^T is scalar and the
	// impulse, including the force reported for breakage, is exact. Both
	// endpoints must be exclusive so parallel joint writers never overlap.
	if(stateOrNull && stateOrNull->linearStep && nbRows == 1 && rowStart < totalRows)
	{
		const auto exclusive = [&](PxU32 i)
		{
			if(i >= bodyCount || i + 1 >= program.blockOffsets.size()) return false;
			const PxU32 start = program.blockOffsets[i];
			const auto& b = bodies[i];
			return program.blockOffsets[i+1] == start+1 && program.blockRows[start] == rowStart &&
				b.core && avbdBodyResponds(b) && !b.artic && !b.motion.kind && !b.core->lockFlags;
		};
		auto& s = rows[rowStart].scalar();
		if(exclusive(src.bodyA) && exclusive(src.bodyB) && s.j.cachedInvMobility > 0.0f)
		{
			auto& a = bodies[src.bodyA];
			auto& b = bodies[src.bodyB];
			const PxReal speed = s.j.jLinA.dot(a.linVel) + s.j.jLinB.dot(b.linVel);
			s.lambda = PxClamp(speed * s.j.cachedInvMobility / dt, s.minLambda, s.maxLambda);
			const PxReal impulse = -s.lambda * dt;
			a.outputLinVel = a.linVel + s.j.jLinA * (impulse * a.invMass);
			b.outputLinVel = b.linVel + s.j.jLinB * (impulse * b.invMass);
			a.outputAngVel = a.angVel;
			b.outputAngVel = b.angVel;
			a.hasVelocityProjection = b.hasVelocityProjection = true;
		}
	}

	for(PxU32 r = 0; r < nbRows && rowStart + r < totalRows; ++r)
	{
		const AvbdRowConstRef row = rows[rowStart + r];
		if(row.header().flags & eAVBD_ROW_OUTPUT_FORCE)
		{
			PxReal force = row.scalar().lambda;
			if(row.header().flags & eAVBD_ROW_DRIVE)
			{
				PxReal penalty = row.scalar().rho;
				if(row.scalar().j.accelerationDrive)
				{
					PxReal mobility = 0.0f;
					if(row.header().bodyA < bodyCount)
					{
						const AvbdSolverBody& b = bodies[row.header().bodyA];
						mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
							row.scalar().j.jLinA, row.scalar().j.jAngA);
					}
					if(row.header().bodyB < bodyCount)
					{
						const AvbdSolverBody& b = bodies[row.header().bodyB];
						mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
							row.scalar().j.jLinB, row.scalar().j.jAngB);
					}
					if(mobility > 1.0e-12f && PxIsFinite(mobility))
						penalty /= mobility;
				}
				force = PxMin(row.scalar().maxLambda, PxMax(row.scalar().minLambda,
					penalty * avbdEvalC(row, bodies)));
			}
			// PGS writeBack1D reports the impulse along +J; the AL coefficient
			// is the gradient, so negate.
			const PxReal impulse = -force * dt;
			lin += row.scalar().j.jLinA * impulse;
			ang += row.scalar().j.jAngA * impulse;
		}
	}

	if(stateOrNull)
		ang -= stateOrNull->body0WorldOffset.cross(lin);

	out.linearImpulse = lin;
	out.angularImpulse = ang;
	if(!src.constraint)
		return out;

	const PxU32 id = src.constraint->index;
	if(id >= pool.size())
		return out;

	ConstraintWriteback& writeback = pool[id];
	writeback.linearImpulse = lin;
	writeback.angularImpulse = ang;
	const bool linBreakable = src.constraint->linBreakForce < PX_MAX_F32;
	const bool angBreakable = src.constraint->angBreakForce < PX_MAX_F32;
	writeback.broken =
		((linBreakable && lin.magnitude() > src.constraint->linBreakForce * dt) ||
		 (angBreakable && ang.magnitude() > src.constraint->angBreakForce * dt))
			? 1u : 0u;
	if(writeback.broken)
	{
		out.broken = true;
		for(PxU32 r = 0; r < nbRows && rowStart + r < totalRows; ++r)
			rows[rowStart + r].header().flags |= eAVBD_ROW_INACTIVE;
	}
	return out;
}

} // namespace Dy
} // namespace physx

#endif
