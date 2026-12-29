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
	bool groundedPassiveLock;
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
	if((hdr.flags & eAVBD_ROW_DRIVE) && !scl.accelerationDrive)
	{
		scl.cachedInvMobility = 0.0f;
		scl.cachedPointMinMass = 0.0f;
		scl.cachedPointMaxMass = 0.0f;
		scl.cachedMobilityValid = 1u;
		return;
	}
	PxReal mobility = 0.0f;
	PxReal minMass = PX_MAX_F32;
	PxReal maxMass = 0.0f;
	if(hdr.bodyA < bodyCount && avbdBodyResponds(bodies[hdr.bodyA]))
	{
		const AvbdSolverBody& bA = bodies[hdr.bodyA];
		mobility += avbdEndpointRowMobility(bA.invMass, bA.invInertia, bA.qStart, scl.jLinA, scl.jAngA);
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
		mobility += avbdEndpointRowMobility(bB.invMass, bB.invInertia, bB.qStart, scl.jLinB, scl.jAngB);
		if(hdr.flags & eAVBD_ROW_POINT_LOCK)
		{
			const PxReal mB = 1.0f / bB.invMass;
			minMass = PxMin(minMass, mB);
			maxMass = PxMax(maxMass, mB);
		}
	}
	scl.cachedInvMobility = (PxIsFinite(mobility) && mobility > 1.0e-12f) ? (1.0f / mobility) : 0.0f;
	scl.cachedPointMinMass = (maxMass > 0.0f) ? minMass : 0.0f;
	scl.cachedPointMaxMass = maxMass;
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
		if(bodyA < bodyCount)
			anchorAWorld = avbdWorldPoint(bodies[bodyA], state.pointLocalA);
		if(bodyB < bodyCount)
			anchorBWorld = avbdWorldPoint(bodies[bodyB], state.pointLocalB);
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
			scl->jLinA = axis;
			scl->jLinB = -axis;
			scl->jAngA = bodyA < bodyCount ?
				bodies[bodyA].q.rotate(state.pointLocalA).cross(axis) : PxVec3(0.0f);
			scl->jAngB = bodyB < bodyCount ?
				bodies[bodyB].q.rotate(state.pointLocalB).cross(-axis) : PxVec3(0.0f);
			scl->C0 = axis.dot(anchorAWorld - anchorBWorld);
			scl->CLin = scl->C0;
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
	const PxU32 rawNbRows = (*c.solverPrep)(rows, bodyAWorldOffset,
		MAX_CONSTRAINT_ROWS, massScale, c.constantBlock, in.frameA, in.frameB,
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
		state.passiveLock = PxU8(newNbRows == 6u);
		for(PxU32 r = 0; r < newNbRows && state.passiveLock; ++r)
			state.passiveLock = PxU8(rows[r].solveHint == PxConstraintSolveHint::eEQUALITY &&
				rows[r].velocityTarget == 0.0f && !(rows[r].flags & Px1DConstraintFlag::eSPRING));
		if(state.passiveLock && (!c.bodyCore0 || !c.bodyCore1))
			result.groundedPassiveLock = true;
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
			if(state.integratedInitialized[r] == 2u)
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
	if(pointLock && !state.pointInitialized)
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
	state.pointLock = PxU8(pointLock);
	state.pointInitialized = 1u;

	PxVec3 anchorAWorld = state.pointLocalA;
	PxVec3 anchorBWorld = state.pointLocalB;
	if(pointLock && bodyA < bodyCount)
		anchorAWorld = avbdWorldPoint(bodies[bodyA], state.pointLocalA);
	if(pointLock && bodyB < bodyCount)
		anchorBWorld = avbdWorldPoint(bodies[bodyB], state.pointLocalB);

	const PxReal dt = policy.dt;
	for(PxU32 r = 0; r < newNbRows; ++r)
	{
		const Px1DConstraint& row1d = rows[r];
		AvbdRow* hdr = NULL;
		AvbdScalarRowPayload* scl = NULL;
		writer.beginRow(r, hdr, scl);
		hdr->bodyA = bodyA;
		hdr->bodyB = bodyB;
		hdr->flags = 0u;

		if(pointLock)
		{
			const PxVec3 axis = r == 0u ? PxVec3(1.0f, 0.0f, 0.0f) :
				(r == 1u ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
			scl->n = axis;
			scl->rA = state.pointLocalA;
			scl->rB = state.pointLocalB;
			scl->jLinA = axis;
			scl->jLinB = -axis;
			scl->jAngA = bodyA < bodyCount ?
				bodies[bodyA].q.rotate(state.pointLocalA).cross(axis) : PxVec3(0.0f);
			scl->jAngB = bodyB < bodyCount ?
				bodies[bodyB].q.rotate(state.pointLocalB).cross(-axis) : PxVec3(0.0f);
			scl->C0 = axis.dot(anchorAWorld - anchorBWorld);
			scl->CLin = scl->C0;
			hdr->flags = eAVBD_ROW_POINT_LOCK;
		}
		else
		{
			// PhysX J = {linear0, angular0, -linear1, -angular1}.
			scl->jLinA = row1d.linear0;
			scl->jAngA = row1d.angular0;
			scl->jLinB = -row1d.linear1;
			scl->jAngB = -row1d.angular1;
			const bool angularOnly = row1d.linear0.magnitudeSquared() < 1.0e-12f &&
				row1d.linear1.magnitudeSquared() < 1.0e-12f &&
				(row1d.angular0.magnitudeSquared() +
				 row1d.angular1.magnitudeSquared()) > 1.0e-12f;
			const bool angularCoupling = angularOnly && newNbRows == 1u &&
				row1d.angular0.magnitudeSquared() > 1.0e-12f &&
				row1d.angular1.magnitudeSquared() > 1.0e-12f &&
				row1d.minImpulse < 0.0f && row1d.maxImpulse > 0.0f &&
				(row1d.flags & Px1DConstraintFlag::eSPRING) == 0;
			scl->integratedAngular = PxU8(angularCoupling);
			if(scl->integratedAngular)
			{
				if(!state.integratedInitialized[r])
				{
					state.integratedC0[r] = row1d.geometricError - row1d.velocityTarget * dt;
					state.integratedInitialized[r] = 1u;
				}
				scl->C0 = state.integratedC0[r];
				scl->CLin = scl->C0;
			}
			else
			{
				scl->C0 = row1d.geometricError;
				scl->CLin = row1d.geometricError;
			}
		}

		scl->lambda = state.lambda[r];
		scl->mu = 0.0f;
		// A PhysX impulse acts along +J on body A; the AL coefficient is the
		// energy gradient, so the physical force is -J*coeff and row bounds flip sign.
		scl->minLambda = -row1d.maxImpulse;
		scl->maxLambda = -row1d.minImpulse;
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
			scl->driveStiffness = k;
			scl->driveDampingOverDt = dt > 0.0f ? d / dt : 0.0f;
			scl->driveVelocityTarget = row1d.velocityTarget * dt;
			if(finiteSprings)
			{
				hdr->kernelId = eAVBD_ROW_KERNEL_FINITE_SPRING;
				scl->C0 = state.integratedC0[r];
			}
			scl->accelerationDrive = PxU8(
				(row1d.flags & Px1DConstraintFlag::eACCELERATION_SPRING) != 0);
			state.rho[r] = k + scl->driveDampingOverDt;
			scl->lambda = 0.0f;
			if((row1d.flags & Px1DConstraintFlag::eHAS_DRIVE_LIMIT) &&
				(c.flags & PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES) == 0 &&
				dt > 0.0f)
			{
				scl->minLambda /= dt;
				scl->maxLambda /= dt;
			}
			if(state.rho[r] <= 0.0f)
				hdr->flags |= eAVBD_ROW_INACTIVE;
		}
		scl->rho = (pointLock && !policy.featherstoneCoupling) ? AVBD_POINT_LOCK_PENALTY : state.rho[r];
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
	const PxArray<AvbdSolverBody>& bodies,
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

	for(PxU32 r = 0; r < nbRows && rowStart + r < totalRows; ++r)
	{
		const AvbdRowConstRef row = rows[rowStart + r];
		if(row.header().flags & eAVBD_ROW_OUTPUT_FORCE)
		{
			PxReal force = row.scalar().lambda;
			if(row.header().flags & eAVBD_ROW_DRIVE)
			{
				PxReal penalty = row.scalar().rho;
				if(row.scalar().accelerationDrive)
				{
					PxReal mobility = 0.0f;
					if(row.header().bodyA < bodyCount)
					{
						const AvbdSolverBody& b = bodies[row.header().bodyA];
						mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
							row.scalar().jLinA, row.scalar().jAngA);
					}
					if(row.header().bodyB < bodyCount)
					{
						const AvbdSolverBody& b = bodies[row.header().bodyB];
						mobility += avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart,
							row.scalar().jLinB, row.scalar().jAngB);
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
			lin += row.scalar().jLinA * impulse;
			ang += row.scalar().jAngA * impulse;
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
