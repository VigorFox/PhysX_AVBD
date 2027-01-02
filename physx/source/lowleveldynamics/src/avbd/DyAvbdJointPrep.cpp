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

#include "avbd/DyAvbdInternal.h"
#include "avbd/DyAvbdJointCompile.h"

#include "DyConstraint.h"
#include "DyConstraintPrep.h"
#include "DyFeatherstoneArticulation.h"
#include "DyIslandManager.h"
#include "PxsIslandSim.h"
#include "PxsSimpleIslandManager.h"
#include "PxConstraint.h"
#include "PxConstraintDesc.h"
#include "foundation/PxHashMap.h"
#include "foundation/PxHashSet.h"


using namespace physx;
using namespace Dy;

void AvbdDynamicsContext::invalidateConstraint(const Constraint* constraint)
{
    // A pool address can be reused by a different constraint before the next
    // DCD epoch. Host invalidation removes its history before that reuse.
    if(constraint) mInvalidatedConstraints.insert(constraint);
    // Deferred O(1) invalidation consumed and cleared in buildJointSources().
    // See mInvalidatedConstraints check during warm-history lookup below.
}

void AvbdDynamicsContext::buildJointSources(PxU32 nbIslands,
	const IG::IslandId* islandIds)
{
    const IG::IslandSim& islandSim = mIslandManager.getAccurateIslandSim();
    if(!islandSim.getNbActiveEdges(IG::Edge::eCONSTRAINT))
    {
        mJoints.clear();
        mJointStates.clear();
        mInvalidatedConstraints.clear();
        mFeatherstoneSelfLoopSources.clear();
        mFeatherstoneSelfLoopRows.clear();
        return;
    }
	mPrevJoints.swap(mJoints); mJoints.clear(); const PxArray<AvbdJointSrc>& prev = mPrevJoints;
	mFeatherstoneSelfLoopSources.clear();
	mFeatherstoneSelfLoopRows.clear();
	mJoints.reserve(PxMax(prev.size(), islandSim.getNbActiveEdges(IG::Edge::eCONSTRAINT)));
	mPrevJointStates.swap(mJointStates); mJointStates.clear(); const PxArray<AvbdJointState>& previousStates = mPrevJointStates;
	mJointStates.reserve(PxMax(previousStates.size(), islandSim.getNbActiveEdges(IG::Edge::eCONSTRAINT)));
	// Lookup only: preserve island/row order and the first matching old source.
	// These indices live for this packing call, so removals, sleeping islands
	// and endpoint remapping cannot leave a persistent stale identity cache.
	PxHashMap<const Constraint*, PxU32> previousSources; bool previousMapBuilt = false;
	AvbdBodyIndex bodyIndices; bool bodyIndexBuilt = false;
	const auto findBodyIdx = [&](const PxsBodyCore* core, PxU32 hint) -> PxU32
	{
		if(!core) return PX_MAX_U32;
		if(hint < mBodies.size() && mBodies[hint].core == core) return hint;
		if(!bodyIndexBuilt) { bodyIndices.build(mBodies); bodyIndexBuilt = true; }
		return bodyIndices.find(core);
	};
	struct ClearInvalidated { PxHashSet<const Constraint*>& set; ~ClearInvalidated() { set.clear(); } } clearInvalidated{mInvalidatedConstraints};
	for(PxU32 i = 0; i < nbIslands; ++i)
	{
		const IG::Island& island = islandSim.getIsland(islandIds[i]);
		START_ENUMERATING_ISLAND_EDGES(IG::Edge::eCONSTRAINT)
		{
			GET_CURRENT_ISLAND_EDGE
			Constraint* constraint = mIslandManager.getConstraint(edgeId);
			if(!constraint || !constraint->solverPrep)
				continue;
			if(constraint->flags & PxConstraintFlag::eDISABLE_CONSTRAINT)
				continue;
			if(constraint->flags & PxConstraintFlag::eBROKEN)
				continue;
			AvbdJointSrc& src = *mJoints.insert();
			PxMemZero(&src, sizeof(src));
			src.constraint = constraint;
			const bool hasInvalidated = mInvalidatedConstraints.size() != 0;
			PxU32 prevIdx = PX_MAX_U32;
			const PxU32 slotHint = mJoints.size() - 1;
			if(slotHint < prev.size() && prev[slotHint].constraint == constraint &&
				(!hasInvalidated || !mInvalidatedConstraints.contains(constraint)))
				prevIdx = slotHint;
			else if(!prev.empty())
			{
				if(!previousMapBuilt)
				{
					previousSources.reserve(prev.size());
					for(PxU32 p = 0; p < prev.size(); ++p)
						if(!hasInvalidated || !mInvalidatedConstraints.contains(prev[p].constraint))
							previousSources.insert(prev[p].constraint, p);
					previousMapBuilt = true;
				}
				const auto* found = previousSources.find(constraint);
				if(found) prevIdx = found->second;
			}
			const PxU32 candidateBodyA = findBodyIdx(constraint->bodyCore0, prevIdx != PX_MAX_U32 ? prev[prevIdx].bodyA : PX_MAX_U32);
			const PxU32 candidateBodyB = findBodyIdx(constraint->bodyCore1, prevIdx != PX_MAX_U32 ? prev[prevIdx].bodyB : PX_MAX_U32);
			if(mStep.featherstoneCoupling &&
				candidateBodyA < mBodies.size() && candidateBodyB < mBodies.size() &&
				mBodies[candidateBodyA].artic && mBodies[candidateBodyA].artic == mBodies[candidateBodyB].artic)
			{
				mJoints.popBack();
				AvbdFeatherstoneSelfLoopSource sl;
				sl.constraint = constraint;
				sl.bodyA = candidateBodyA;
				sl.bodyB = candidateBodyB;
				mFeatherstoneSelfLoopSources.pushBack(sl);
				GET_NEXT_ISLAND_EDGE
				continue;
			}
			src.bodyA = candidateBodyA;
			src.bodyB = candidateBodyB;
			src.nbRows = 0;
            {
                const PxReal invH2 = (mDt > 0.0f) ? (1.0f / (mDt * mDt)) : 3600.0f;
                const PxReal penScale = (mAvbdConfig.penaltyScale > 0.0f) ? mAvbdConfig.penaltyScale : 1.0f;
                const bool dimPen = mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eENABLE_DIMENSIONLESS_PENALTY);
                PxReal invMobLin = 0.0f;
                if(dimPen)
                {
                    PxReal wLin = 0.0f;
                    if(src.bodyA < mBodies.size() && avbdBodyResponds(mBodies[src.bodyA])) wLin += mBodies[src.bodyA].invMass;
                    if(src.bodyB < mBodies.size() && avbdBodyResponds(mBodies[src.bodyB])) wLin += mBodies[src.bodyB].invMass;
                    if(wLin > 1.0e-12f) invMobLin = 1.0f / wLin;
                }
                const PxReal kEff = invMobLin * invH2;
                const PxReal rhoMin = penScale * (dimPen ? PxMax(AVBD_RHO, 2.5f * kEff) : AVBD_RHO);
                const PxReal rhoMax = penScale * (dimPen ? PxClamp(PxMax(AVBD_RHO_MAX, 3.0e4f * kEff), AVBD_RHO_MAX, 1.0e12f) : AVBD_RHO_MAX);

                AvbdJointState& state = *mJointStates.insert();
                PxMemZero(&state,sizeof(state));
                if(prevIdx == PX_MAX_U32) for(PxU32 r=0;r<AVBD_MAX_JOINT_ROWS;++r) state.rho[r]=rhoMin;
                const bool previous = (prevIdx != PX_MAX_U32);
                if(previous)
                {
                    const AvbdJointSrc& old=prev[prevIdx];
                    const AvbdJointState& history=previousStates[old.payloadIndex];
                    src.nbRows=old.nbRows;
                    state.pointLocalA=history.pointLocalA;state.pointLocalB=history.pointLocalB;
                    state.pointLock=history.pointLock;state.pointInitialized=history.pointInitialized;state.pointOutputForce=history.pointOutputForce;for(PxU32 k=0;k<3;++k){state.pointMinLambda[k]=history.pointMinLambda[k];state.pointMaxLambda[k]=history.pointMaxLambda[k];}
                    for(PxU32 r=old.nbRows;r<AVBD_MAX_JOINT_ROWS;++r) state.rho[r]=rhoMin;
                    // A rotating solverPrep basis carries unrelaxed error. As for
                    // Featherstone, damp the previous reaction to avoid feeding an
                    // under-resolved bending mode back into the next prediction.
                    // Keep world-basis point locks and full passive locks unchanged.
                    const bool dampHistory = mStep.featherstoneCoupling || (!history.pointLock && !history.passiveLock);
                    const PxReal lamWarm = dampHistory ? 0.5f : (AVBD_ALPHA * AVBD_GAMMA);
                    for(PxU32 r=0;r<old.nbRows;++r)
                    {
                        state.lambda[r]=history.lambda[r]*lamWarm;
                        state.rho[r]=PxClamp(history.rho[r]*AVBD_GAMMA,rhoMin,rhoMax);
                    }
                }
                src.payloadIndex=mJointStates.size()-1;
            }

			GET_NEXT_ISLAND_EDGE
		}
	}
}

void AvbdDynamicsContext::buildArticJointSources()
{
	PxArray<AvbdArticJointSrc> prev;
	prev.swap(mArticJoints);
	const PxReal h = mDt;
	const PxReal invH2 = (h > 0.0f) ? (1.0f / (h * h)) : 3600.0f;
	AvbdBodyIndex bodyIndices;
	bodyIndices.build(mBodies);
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		const AvbdSolverBody& child = mBodies[i];
		if(!child.artic || child.linkIndex == 0)
			continue;
		ArticulationData& artData = child.artic->getArticulationData();
		if(child.linkIndex >= artData.getLinkCount())
			continue;
		const ArticulationLink& link = artData.getLink(child.linkIndex);
		if(!link.inboundJoint || link.parent == DY_ARTICULATION_LINK_NONE)
			continue;
		const PxU32 parentBody = bodyIndices.find(artData.getLink(link.parent).bodyCore);
		if(parentBody == PX_MAX_U32)
			continue;
		AvbdArticJointSrc src;
		PxMemZero(&src, sizeof(src));
		src.joint = link.inboundJoint;
		src.parentBody = parentBody;
		src.childBody = i;
		src.nbRows = 0;
		const PxReal massA = (mBodies[parentBody].invMass > 0.0f)
			? (1.0f / mBodies[parentBody].invMass) : 100.0f;
		const PxReal massB = (child.invMass > 0.0f) ? (1.0f / child.invMass) : 100.0f;
		// demo3d joint.cpp: a hard row starts at PENALTY_MIN and the multiplier
		// carries the load; avbdHardJointPenalty floors the live penalty at the
		// row's own inertial scale so one GS block step is well conditioned.
		// Fixed floors of 1e5/1e6 (1000x the 20 g links' m/h^2) stalled block GS
		// on the mechanism modes of a light loop chain: after 2048 sweeps body
		// gradients of ~30 N remained and their sum pitched the scissor base.
		const PxReal penScale = (mAvbdConfig.penaltyScale > 0.0f) ? mAvbdConfig.penaltyScale : 1.0f;
		const bool dimPen = mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eENABLE_DIMENSIONLESS_PENALTY);
		const PxReal wLin = ((mBodies[parentBody].invMass > 0.0f) ? mBodies[parentBody].invMass : 0.0f)
			+ ((child.invMass > 0.0f) ? child.invMass : 0.0f);
		const PxReal kEff = (dimPen && wLin > 1.0e-12f) ? (invH2 / wLin) : 0.0f;
		const PxReal articRhoMin = penScale * (dimPen ? PxMax(AVBD_RHO, 2.5f * kEff) : AVBD_RHO);
		const PxReal articRhoMax = penScale * (dimPen ? PxClamp(PxMax(AVBD_RHO_MAX, 3.0e4f * kEff), AVBD_RHO_MAX, 1.0e12f) : AVBD_RHO_MAX);
		PX_UNUSED(massA);
		PX_UNUSED(massB);
		for(PxU32 r = 0; r < PxArticulationAxis::eCOUNT; ++r)
			src.rho[r] = articRhoMin;
		// demo3d joint.cpp / WebPhysics: a finite-stiffness joint is a spring
		// potential whose penalty is the authored stiffness, implicit in the
		// 6x6.  Capping it (AVBD_2 S_vel=100/h) made the scissor drive 17x
		// softer than authored: the near-massless mechanism rang on that soft
		// spring at +-300 N and its inertial reaction pitched the base.
		for(PxU32 axis = 0; axis < PxArticulationAxis::eCOUNT; ++axis)
		{
			const PxArticulationDrive& drive = src.joint->drives[axis];
			if(src.joint->motion[axis] != PxArticulationMotion::eLOCKED &&
				drive.driveType != PxArticulationDriveType::eNONE &&
				drive.stiffness > 0.0f)
			{
				src.rho[PxArticulationAxis::eCOUNT + axis] =
					PxClamp(drive.stiffness, 1.0f, articRhoMax);
			}
			else
				src.rho[PxArticulationAxis::eCOUNT + axis] = 1.0f;
		}
		for(PxU32 p = 0; p < prev.size(); ++p)
		{
			if(prev[p].joint == src.joint)
			{
				for(PxU32 r = 0; r < AVBD_MAX_ARTIC_ROWS; ++r)
					src.lambda[r] = prev[p].lambda[r] *
						AVBD_ALPHA * AVBD_GAMMA;
				// demo3d Joint::initialize: the penalty is persistent AL state,
				// decayed by gamma and floored; drive slots stay at stiffness.
				for(PxU32 r = 0; r < PxArticulationAxis::eCOUNT; ++r)
					src.rho[r] = PxClamp(prev[p].rho[r] * AVBD_GAMMA,
						articRhoMin, articRhoMax);
				break;
			}
		}
        const auto& parent = mBodies[parentBody];
        const PxTransform startA = PxTransform(parent.pStart, parent.qStart) * src.joint->parentPose;
        const PxTransform startB = PxTransform(child.pStart, child.qStart) * src.joint->childPose;
        for (PxU32 axis = 0; axis < PxArticulationAxis::eCOUNT; ++axis)
        {
            if (src.joint->motion[axis] == PxArticulationMotion::eFREE) continue;
            PxVec3 la, aa, lb, ab;
            if (avbdArticFrameAxis(startA, startB, parent.pStart, child.pStart, *src.joint, axis,
                                   la, aa, lb, ab, src.startCoordinate[axis]))
                src.validStartAxes |= 1u << axis;
        }
		mArticJoints.pushBack(src);
	}
}

static void avbdPushArticRow(AvbdRows& rows, const PxArray<AvbdSolverBody>& bodies, AvbdArticJointSrc& src,
	PxU32 parentBody, PxU32 childBody, const PxVec3& jLinA, const PxVec3& jAngA,
	const PxVec3& jLinB, const PxVec3& jAngB, PxReal C, PxReal rho,
	PxReal minL, PxReal maxL, PxU8 flags,
	ArticulationJointCore* joint = NULL, PxU32 axis = 0, PxReal target = 0.0f,
	PxU8 flip = 0)
{
	if(src.nbRows >= AVBD_MAX_ARTIC_ROWS)
		return;
	AvbdRowBuilder row;
	PxMemZero(&row, sizeof(row));
	row.header().bodyA = parentBody;
	row.header().bodyB = childBody;
	row.scalar().j.jLinA = jLinA;
	row.scalar().j.jAngA = jAngA;
	row.scalar().j.jLinB = jLinB;
	row.scalar().j.jAngB = jAngB;
	row.scalar().C0 = C;
	row.scalar().j.CLin = C;
	row.scalar().lambda = src.lambda[src.nbRows];
	row.scalar().rho = rho;
	row.scalar().minLambda = minL;
	row.scalar().maxLambda = maxL;
	row.header().flags = flags;
	row.scalar().j.articJoint = joint;
	row.scalar().articAxis = PxU8(axis);
	row.scalar().articFlip = flip;
	row.scalar().j.articTarget = target;
	row.scalar().reactionOutput = NULL;
	avbdCacheJointRowMobility(row.header(), row.scalar(), bodies.begin(), bodies.size());
	rows.pushBack(row);
	src.nbRows++;
}

static void avbdPushInactiveArticRow(AvbdRows& rows, const PxArray<AvbdSolverBody>& bodies, AvbdArticJointSrc& src,
	PxU32 parentBody, PxU32 childBody)
{
	src.lambda[src.nbRows] = 0.0f;
	const PxReal rho = src.rho[src.nbRows];
	avbdPushArticRow(rows, bodies, src, parentBody, childBody,
		PxVec3(0.0f), PxVec3(0.0f), PxVec3(0.0f), PxVec3(0.0f),
		0.0f, rho, 0.0f, 0.0f, eAVBD_ROW_INACTIVE);
}

void AvbdDynamicsContext::refreshArticJointRows()
{
	mArticRowOffsets.resizeUninitialized(mArticJoints.size());
	for(PxU32 j = 0; j < mArticJoints.size(); ++j)
	{
		AvbdArticJointSrc& src = mArticJoints[j];
		mArticRowOffsets[j] = mRows.size();
		if(!src.joint || src.parentBody >= mBodies.size() || src.childBody >= mBodies.size())
			continue;
		src.nbRows = 0;
		const ArticulationJointCore& joint = *src.joint;
		const AvbdSolverBody& parent = mBodies[src.parentBody];
		const AvbdSolverBody& child = mBodies[src.childBody];
        const PxTransform frameA = PxTransform(parent.p, parent.q) * joint.parentPose;
        const PxTransform frameB = PxTransform(child.p, child.q) * joint.childPose;
		for(PxU32 axis = 0; axis < PxArticulationAxis::eCOUNT; ++axis)
		{
			PxVec3 jLinA, jAngA, jLinB, jAngB;
			PxReal C = 0.0f;
			const bool ok = joint.motion[axis] != PxArticulationMotion::eFREE &&
                avbdArticFrameAxis(frameA, frameB, parent.p, child.p, joint, axis,
				jLinA, jAngA, jLinB, jAngB, C);
			const PxU8 motion = joint.motion[axis];
			if(!ok)
				avbdPushInactiveArticRow(mRows, mBodies, src, src.parentBody, src.childBody);
			else if(motion == PxArticulationMotion::eLOCKED)
			{
				avbdPushArticRow(mRows, mBodies, src, src.parentBody, src.childBody,
					jLinA, jAngA, jLinB, jAngB, C, src.rho[axis],
					-PX_MAX_REAL, PX_MAX_REAL, 0, src.joint, axis, 0.0f, 0);
			}
			else if(motion == PxArticulationMotion::eLIMITED)
			{
				const PxReal low = joint.limits[axis].low;
				const PxReal high = joint.limits[axis].high;
				if(C < low)
					avbdPushArticRow(mRows, mBodies, src, src.parentBody, src.childBody,
						jLinA, jAngA, jLinB, jAngB, C - low, src.rho[axis],
						-PX_MAX_REAL, 0.0f, eAVBD_ROW_UNILATERAL,
						src.joint, axis, low, 0);
				else if(C > high)
					avbdPushArticRow(mRows, mBodies, src, src.parentBody, src.childBody,
						-jLinA, -jAngA, -jLinB, -jAngB, high - C, src.rho[axis],
						-PX_MAX_REAL, 0.0f, eAVBD_ROW_UNILATERAL,
						src.joint, axis, high, 1);
				else
					avbdPushInactiveArticRow(mRows, mBodies, src, src.parentBody, src.childBody);
			}
			else
				avbdPushInactiveArticRow(mRows, mBodies, src, src.parentBody, src.childBody);
			AvbdRowRef compiled = mRows.back();
            if (!(compiled.header().flags & eAVBD_ROW_INACTIVE) && (src.validStartAxes & (1u << axis)))
            {
                const PxReal startC=src.startCoordinate[axis];
                compiled.scalar().C0 = compiled.scalar().articFlip ? compiled.scalar().j.articTarget - startC : startC - compiled.scalar().j.articTarget;
            }
		}
		for(PxU32 axis = 0; axis < PxArticulationAxis::eCOUNT; ++axis)
		{
			PxVec3 jLinA, jAngA, jLinB, jAngB;
			PxReal C = 0.0f;
			const PxArticulationDrive& drive = joint.drives[axis];
			const PxU32 slot = PxArticulationAxis::eCOUNT + axis;
			if(joint.motion[axis] != PxArticulationMotion::eLOCKED &&
				drive.driveType != PxArticulationDriveType::eNONE &&
				drive.stiffness > 0.0f &&
				avbdArticFrameAxis(frameA, frameB, parent.p, child.p, joint, axis, jLinA, jAngA, jLinB, jAngB, C))
			{
				const PxReal err = C - joint.targetP[axis];
				avbdPushArticRow(mRows, mBodies, src, src.parentBody, src.childBody,
					jLinA, jAngA, jLinB, jAngB, err, src.rho[slot],
					-PX_MAX_REAL, PX_MAX_REAL, eAVBD_ROW_DRIVE,
					src.joint, axis, joint.targetP[axis], 0);
			}
			else
				avbdPushInactiveArticRow(mRows, mBodies, src, src.parentBody, src.childBody);
		}
	}
}

bool AvbdDynamicsContext::refreshJointRows(bool beginStep)
{
	if(mStep.fusedDualDirty) writeJointDualState();
	mStep.jointRowTotal = 0;
	bool topologyChanged = false;
	if(mStep.pointNetworkRetired && !beginStep)
	{
		for(PxU32 idx = 0; idx < mActiveBlocks.size(); ++idx)
		{
			const PxU32 i = mActiveBlocks[idx];
			if(i < mBodies.size()) { mBodies[i].pLin = mBodies[i].p; mBodies[i].qLin = mBodies[i].q; }
		}
		mRows.truncate(mStep.retiredRowEnd);
	}
	else
	{
		for(PxU32 i = 0; i < mBodies.size(); ++i)
		{
			mBodies[i].pLin = mBodies[i].p;
			mBodies[i].qLin = mBodies[i].q;
		}
		mRows.truncate(PxMax(mContactRowCount,mNativeMaterialEnd));
	}
	mJointRowOffsets.resizeUninitialized(mJoints.size());
	for(PxU32 j = (mStep.pointNetworkRetired && !beginStep) ? mStep.retiredJointCount : 0; j < mJoints.size(); ++j)
	{
		AvbdJointSrc& src = mJoints[j];
		mJointRowOffsets[j] = mRows.size();
		const PxU32 oldNbRows = src.nbRows;
		Constraint& c = *src.constraint;
		AvbdJointState& state = mJointStates[src.payloadIndex];
		const bool allowRetired = !beginStep && state.pointLock && state.pointInitialized &&
			oldNbRows == 3u && pointRowRetired(src.bodyA, src.bodyB);
		const AvbdJointCompileInput compileIn = {
			&c,
			src.bodyA,
			src.bodyB,
			oldNbRows,
			allowRetired ? PxTransform(PxIdentity) : bodyPose(src.bodyA, c.bodyCore0),
			allowRetired ? PxTransform(PxIdentity) : bodyPose(src.bodyB, c.bodyCore1),
			mBodies.begin(),
			mBodies.size(),
			{ mDt, beginStep, false, allowRetired, mStep.featherstoneCoupling }
		};
		AvbdSerialJointRowWriter writer(mRows);
		const AvbdJointCompileResult compiled = avbdCompileStandardJointRows(compileIn, state, writer);
		src.nbRows = compiled.nbRows;
		topologyChanged |= compiled.topologyChanged;
		if(compiled.groundedCandidate)
			mStep.hasGroundedJoint = true;
	}
	refreshArticJointRows();
	return topologyChanged;
}

// A feasible, fully locked tree rooted in the world has no free modes. Its
// inertial gradient can be balanced exactly at the DCD pose. Seed the ordinary
// scalar duals by spatial wrench balance, so finite GS does not have to learn
// a long cantilever's static load anew from positional drift.
bool AvbdDynamicsContext::beginParallelJointRefresh(bool beginStep, bool fuseDual)
{
	const PxU32 startJoint = (mStep.pointNetworkRetired && !beginStep) ? mStep.retiredJointCount : 0;
	const PxU32 activeJoints = (!beginStep && mStep.smallIslandsActive) ? mStep.largeJointCount :
		(mJoints.size() > startJoint ? mJoints.size() - startJoint : 0u);
	if(!mStep.continuation || mStep.workers <= 1 || mStep.hasParticleBlocks || activeJoints < 128u)
		return false;
	const PxU32 rowBase = (mStep.pointNetworkRetired && !beginStep) ? mStep.retiredRowEnd : PxMax(mContactRowCount, mNativeMaterialEnd);
	const bool hasActiveArtics = !mStep.smallIslandsActive ? !mArticJoints.empty() : mStep.largeHasArtics;
	const bool allowPrefixReuse = mStep.smallIslandsActive && !hasActiveArtics;
	const bool fastReuse = !beginStep && !mStep.pointNetworkRetired && !hasActiveArtics &&
		mStep.jointRowTotal > 0 && mJointRowOffsets.size() == mJoints.size() &&
		mRows.reuseScalarSlots(rowBase, mStep.jointRowTotal, !allowPrefixReuse);
	if(!fastReuse)
	{
		if(mStep.fusedDualDirty)
			writeJointDualState();
		mJointRowOffsets.resizeUninitialized(mJoints.size());
		PxU32 totalRows = 0;
		for(PxU32 j = startJoint; j < mJoints.size(); ++j)
		{
			const AvbdJointSrc& src = mJoints[j];
			if(src.nbRows == 0 || src.nbRows > AVBD_MAX_JOINT_ROWS)
				return false;
			mJointRowOffsets[j] = rowBase + totalRows;
			totalRows += src.nbRows;
		}
		if(!mRows.reuseScalarSlots(rowBase, totalRows, !allowPrefixReuse))
		{
			mRows.truncate(rowBase);
			if(!mRows.appendScalarSlots(totalRows))
				return false;
		}
		mStep.jointRowTotal = (!mStep.pointNetworkRetired && !hasActiveArtics) ? totalRows : 0;
	}
	if(mStep.pointNetworkRetired && !beginStep)
	{
		for(PxU32 idx = 0; idx < mActiveBlocks.size(); ++idx)
		{
			const PxU32 i = mActiveBlocks[idx];
			if(i < mBodies.size()) { mBodies[i].pLin = mBodies[i].p; mBodies[i].qLin = mBodies[i].q; }
		}
	}
	else
	{
		for(PxU32 i = 0; i < mBodies.size(); ++i)
		{
			mBodies[i].pLin = mBodies[i].p;
			mBodies[i].qLin = mBodies[i].q;
		}
	}
	mJointTopologyChanged = 0;
	mJointHasGrounded = 0;
	mStep.jointRefreshCursor = startJoint;
	mStep.jointRefreshRowBase = rowBase;
	mStep.jointRefreshBeginStep = beginStep;
	mStep.jointRefreshFuseDual = fuseDual && !beginStep && !hasActiveArtics;
	mStep.jointRefreshPending = true;
	return true;
}

void AvbdDynamicsContext::refreshJointRange(PxU32 begin, PxU32 end, bool beginStep, bool fuseDual)
{
	const bool syncPrevDual = mStep.fusedDualDirty;
	for(PxU32 j = begin; j < end; ++j)
	{
		if(!beginStep && mStep.smallIslandsActive && j < mSmallIslandJointMask.size() && mSmallIslandJointMask[j])
			continue;
		AvbdJointSrc& src = mJoints[j];
		const PxU32 oldNbRows = src.nbRows;
		const Constraint& c = *src.constraint;
		AvbdJointState& state = mJointStates[src.payloadIndex];
		const PxU32 rowOffset = mJointRowOffsets[j];
		if(syncPrevDual)
			avbdSyncJointDualState(mRows, rowOffset, oldNbRows, state);
		const bool allowRetired = !beginStep && state.pointLock && state.pointInitialized &&
			oldNbRows == 3u && pointRowRetired(src.bodyA, src.bodyB);
		const AvbdJointCompileInput compileIn = {
			&c,
			src.bodyA,
			src.bodyB,
			oldNbRows,
			allowRetired ? PxTransform(PxIdentity) : bodyPose(src.bodyA, c.bodyCore0),
			allowRetired ? PxTransform(PxIdentity) : bodyPose(src.bodyB, c.bodyCore1),
			mBodies.begin(),
			mBodies.size(),
			{ mDt, beginStep, true, allowRetired, mStep.featherstoneCoupling }
		};
		AvbdInPlaceJointRowWriter writer(mRows, rowOffset);
		const AvbdJointCompileResult compiled = avbdCompileStandardJointRows(compileIn, state, writer);
		if(compiled.status != AvbdJointCompileStatus::Ok)
		{
			PxAtomicExchange(&mJointTopologyChanged, 1);
			continue;
		}
		if(compiled.groundedCandidate)
			PxAtomicExchange(&mJointHasGrounded, 1);
		if(fuseDual && !compiled.usedRetiredPointFastPath)
			applyDualRange(rowOffset, rowOffset + compiled.nbRows);
	}
}

bool AvbdDynamicsContext::refreshArticJointRowsInPlace()
{
	if(mJointRowOffsets.size() != mJoints.size() || !mArticJoints.empty() || mStep.fusedDualDirty)
		return false;
	const PxU32 nbBodies = mBodies.size();
	for(PxU32 i = 0; i < nbBodies; ++i)
	{
		if(mBodies[i].hasArticEffMass)
		{
			mBodies[i].pLin = mBodies[i].p;
			mBodies[i].qLin = mBodies[i].q;
		}
	}
	mJointTopologyChanged = 0;
	for(PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const AvbdJointSrc& src = mJoints[j];
		const bool touchesArtic =
			(src.bodyA < nbBodies && mBodies[src.bodyA].hasArticEffMass) ||
			(src.bodyB < nbBodies && mBodies[src.bodyB].hasArticEffMass);
		if(!touchesArtic)
			continue;
		refreshJointRange(j, j + 1, false, false);
		if(mJointTopologyChanged != 0)
			return false;
	}
	return true;
}

bool AvbdDynamicsContext::finishParallelJointRefresh(bool beginStep)
{
	mStep.jointRefreshPending = false;
	const bool fuseDual = mStep.jointRefreshFuseDual;
	mStep.jointRefreshFuseDual = false;
	if(mJointHasGrounded)
		mStep.hasGroundedJoint = true;
	if(mJointTopologyChanged)
	{
		mStep.jointRowTotal = 0;
		mStep.fusedDualDirty = false;
		(void)refreshJointRows(beginStep);
		if(fuseDual)
		{
			applyDualRange(mStep.jointRefreshRowBase, mRows.size());
			writeJointDualState();
		}
		return true;
	}
	if(fuseDual)
		mStep.fusedDualDirty = true;
	if(!mStep.smallIslandsActive || mStep.largeHasArtics)
		refreshArticJointRows();
	return false;
}

bool AvbdDynamicsContext::refreshSingleJointInPlace(PxU32 j)
{
	AvbdJointSrc& src = mJoints[j];
	const Constraint& c = *src.constraint;
	AvbdJointState& state = mJointStates[src.payloadIndex];
	const PxU32 rowOffset = mJointRowOffsets[j];
	const AvbdJointCompileInput compileIn = {
		&c,
		src.bodyA,
		src.bodyB,
		src.nbRows,
		bodyPose(src.bodyA, c.bodyCore0),
		bodyPose(src.bodyB, c.bodyCore1),
		mBodies.begin(),
		mBodies.size(),
		{ mDt, false, true, false, mStep.featherstoneCoupling }
	};
	AvbdInPlaceJointRowWriter writer(mRows, rowOffset);
	const AvbdJointCompileResult compiled = avbdCompileStandardJointRows(compileIn, state, writer);
	return compiled.status == AvbdJointCompileStatus::Ok;
}

void AvbdDynamicsContext::finishJointRange(PxU32 begin, PxU32 end, bool syncDual)
{
	Cm::PinnableArray<ConstraintWriteback>& pool = getConstraintWriteBackPool();
	for(PxU32 j = begin; j < end; ++j)
	{
		const AvbdJointSrc& src = mJoints[j];
		const PxU32 rowStart = mJointRowOffsets[j];
		if(syncDual)
			avbdSyncJointDualState(mRows, rowStart, src.nbRows, mJointStates[src.payloadIndex]);
		const AvbdJointState* statePtr = &mJointStates[src.payloadIndex];
		const AvbdJointWritebackResult wb = avbdComputeAndApplyJointWriteback(
			mRows, mBodies, mRowProgram, src, statePtr, rowStart, mDt, pool);
		if(wb.broken)
			PxAtomicExchange(&mJointBroken, 1);
	}
}

// A rooted tree with five independent lock rows per edge has one free
// coordinate per body. Only condense when each edge annihilates that
// coordinate on BOTH ends. Off-axis hinges, coupled drives and breakable
// constraints must retain the full spatial solve.
static bool axialJoint(const AvbdJointSrc& joint, const AvbdRows& rows, PxU32 begin,
	const AvbdSolverBody& body, AvbdAxialMotion& motion)
{
	if((joint.nbRows != 5 && joint.nbRows != 7) || !avbdBodyResponds(body) ||
		body.artic || body.core->lockFlags || body.invInertia.minElement() <= 0 ||
		joint.constraint->linBreakForce < PX_MAX_REAL ||
		joint.constraint->angBreakForce < PX_MAX_REAL)
		return false;
	PxMat33 linear(PxZero), angular(PxZero);
	PxU32 nl = 0, na = 0;
	const PxReal eps = 32 * PX_EPS_F32;
	for(PxU32 r = 0; r < 5; ++r)
	{
		const auto row = rows[begin + r];
		const auto& s = row.scalar();
		if(row.header().flags != eAVBD_ROW_OUTPUT_FORCE || s.minLambda != -PX_MAX_REAL ||
			s.maxLambda != PX_MAX_REAL || s.integratedMotion ||
			PxAbs(s.C0) > eps * (s.j.jLinA.isZero() ? 1 : 1 + body.pStart.abs().maxElement()))
			return false;
		if(!s.j.jLinA.isZero())
		{
			if(na || nl == 3 || !(s.j.jLinA.vec() + s.j.jLinB.vec()).isZero()) return false;
			linear[nl++] = s.j.jLinA.vec();
		}
		else
		{
			if(na == 3 || !(s.j.jAngA.vec() + s.j.jAngB.vec()).isZero()) return false;
			angular[na++] = s.j.jAngA.vec();
		}
	}
	const bool twist = nl == 3;
	const PxMat33& basis = twist ? angular : linear;
	PxVec3 axis = basis[0].cross(basis[1]);
	if(PxAbs((twist ? linear : angular).getDeterminant()) < eps || axis.normalize() < eps)
		return false;
	if(motion.kind && (motion.kind != (twist ? AvbdAxialMotion::Twist : AvbdAxialMotion::Slide) ||
		motion.axis.cross(axis).magnitudeSquared() > eps*eps)) return false;
	if(twist)
	{
		for(PxU32 r = 0; r < nl; ++r)
		{
			const auto& s = rows[begin + r].scalar();
			if((joint.bodyA != PX_MAX_U32 && PxAbs(s.j.jAngA.dot(axis)) > eps) ||
				(joint.bodyB != PX_MAX_U32 && PxAbs(s.j.jAngB.dot(axis)) > eps))
				return false;
		}
	}
	for(PxU32 r = 5; r < joint.nbRows; ++r)
	{
		const auto row = rows[begin + r];
		const auto& s = row.scalar();
		const PxVec3 direction = twist ? s.j.jAngA.vec() : s.j.jLinA.vec();
		const PxVec3 opposite = twist ? s.j.jAngB.vec() : s.j.jLinB.vec();
		if(!(row.header().flags & eAVBD_ROW_UNILATERAL) || (row.header().flags & eAVBD_ROW_DRIVE) ||
			s.minLambda != -PX_MAX_REAL || s.maxLambda != 0 || !(direction + opposite).isZero() ||
			PxAbs(PxAbs(direction.dot(axis)) - 1) > eps || direction.cross(axis).magnitudeSquared() > eps*eps ||
			(twist && (!s.j.jLinA.isZero() || !s.j.jLinB.isZero())))
			return false;
	}
	motion.kind = twist ? AvbdAxialMotion::Twist : AvbdAxialMotion::Slide;
	motion.axis = axis;
	return true;
}

void AvbdDynamicsContext::seedAnchoredJointReactions()
{
    if(mLocalDomainFailed) return;

    const PxU32 first = PxMax(mContactRowCount, mNativeMaterialEnd);
    PxArray<PxU32> offsets(mJoints.size()), heads(mBodies.size(), PX_MAX_U32);
    PxArray<PxU32> next(2 * mJoints.size(), PX_MAX_U32);
    PxArray<PxU8> external(mBodies.size(), 0);
    PxArray<PxU32> contactHead(mBodies.size(), PX_MAX_U32), degree(mBodies.size(), 0);
    PxArray<PxU32> nextContact(2*mNpContactRowCount);
    for(PxU32 r = 0; r < first; ++r)
    {
        const auto row = mRows[r];
        const PxU32 ends[] = {row.header().bodyA,row.header().bodyB};
        for(PxU32 side = 0; side < 2; ++side)
        {
            const PxU32 b = ends[side];
            if(b >= mBodies.size()) continue;
            if(r < mNpContactRowCount && !mStep.usesCommonStepContract())
            {
                nextContact[2*r+side] = contactHead[b];
                contactHead[b] = 2*r+side;
                ++degree[b];
            }
            else external[b] = 1;
        }
        for(PxU32 i = 0; i < row.header().supportCount; ++i)
        {
            const PxU32 b = mRowSupports[row.header().supportStart+i].block;
            if(b < mBodies.size()) external[b] = 1;
        }
    }
    PxU32 offset = first;
    for(PxU32 j = 0; j < mJoints.size(); ++j)
    {
        const auto& joint = mJoints[j];
        offsets[j] = offset;
        offset += joint.nbRows;
        const PxU32 ends[] = {joint.bodyA, joint.bodyB};
        for(PxU32 s = 0; s < 2; ++s)
            if(ends[s] < heads.size())
            {
                next[2*j+s] = heads[ends[s]];
                heads[ends[s]] = 2*j+s;
            }
    }
    if(!mStep.usesCommonStepContract() && !mStep.featherstoneCoupling)
    {
        for(PxU32 root = 0; root < mJoints.size(); ++root)
        {
            const auto& anchor = mJoints[root];
            if(!mJointStates[anchor.payloadIndex].axialCandidate ||
                (anchor.bodyA == PX_MAX_U32) == (anchor.bodyB == PX_MAX_U32)) continue;
            if(anchor.bodyA == PX_MAX_U32 ? anchor.constraint->bodyCore0 != NULL : anchor.constraint->bodyCore1 != NULL) continue;
            const PxU32 firstLink = mAxialLinks.size();
            PxU32 markedEnd = firstLink;
            mAxialLinks.pushBack({PxMin(anchor.bodyA, anchor.bodyB), root, PxVec3(0), PxVec3(0)});
            AvbdAxialMotion motion = {};
            bool complete = true;
            for(PxU32 i = firstLink; i < mAxialLinks.size() && complete; ++i)
            {
                const AxialLink link = mAxialLinks[i];
                if(link.body >= heads.size() || external[link.body] ||
                    !mJointStates[mJoints[link.joint].payloadIndex].axialCandidate ||
                    !axialJoint(mJoints[link.joint], mRows, offsets[link.joint], mBodies[link.body], motion))
                { complete = false; break; }
                external[link.body] = 1;
                markedEnd = i + 1;
                for(PxU32 e = heads[link.body]; e != PX_MAX_U32; e = next[e])
                {
                    if(e/2 == link.joint) continue;
                    const auto& j = mJoints[e/2];
                    mAxialLinks.pushBack({e%2 ? j.bodyA : j.bodyB, e/2, PxVec3(0), PxVec3(0)});
                }
            }
            if(!complete)
            {
                for(PxU32 k = firstLink; k < markedEnd; ++k)
                    external[mAxialLinks[k].body] = 0;
                mAxialLinks.forceSize_Unsafe(firstLink);
            }
            for(PxU32 i = firstLink; i < mAxialLinks.size(); ++i)
            {
                auto& body = mBodies[mAxialLinks[i].body];
                body.motion = motion;
                body.motion.link = i;
                if(motion.kind == AvbdAxialMotion::Twist)
                    body.motion.inverseInertia = 1 / (mDt*mDt*motion.axis.dot(body.inertiaWorldInvH2*motion.axis));
                body.p = body.pStart;
                body.q = body.qStart;
            }
        }
    }
    // Only complete small patches are condensed. An incomplete patch cannot
    // infer its boundary load. Other programs keep their usual initial guess.
    struct Link
    {
        PxU32 body, joint, ancestors;
        PxVec3 inertialForce, inertialMoment, load, moment;
        PxMat33 linearInverse, angularInverse, lever;
        PxVec3 linearDual, angularDual;
    };
    const PxU32 limit = 16;
    for(PxU32 root = 0; root < mJoints.size(); ++root)
    {
        const auto& anchor = mJoints[root];
        if(anchor.nbRows != 6 || (anchor.bodyA == PX_MAX_U32) == (anchor.bodyB == PX_MAX_U32)) continue;
        if(anchor.bodyA==PX_MAX_U32 ? anchor.constraint->bodyCore0!=NULL : anchor.constraint->bodyCore1!=NULL) continue;
        Link links[limit];
        links[0].body = PxMin(anchor.bodyA, anchor.bodyB);
        links[0].joint = root;
        links[0].ancestors = 1;
        struct Hit { PxU32 row, incident; PxReal sign; PxVec3 normal, witness; };
        Hit hits[limit];
        PxU32 count = 1, hitCount = 0, other = PX_MAX_U32;
        PxVec3 axis(0);
        bool complete = true;
        for(PxU32 i = 0; i < count && complete; ++i)
        {
            auto& link = links[i];
            const auto& joint = mJoints[link.joint];
            const auto& body = mBodies[link.body];
            if(joint.nbRows != 6 || external[link.body] || !avbdBodyResponds(body) ||
               body.artic || body.core->lockFlags ||
               !mJointStates[joint.payloadIndex].passiveLock)
            { complete = false; break; }
            for(PxU32 edge=contactHead[link.body]; edge!=PX_MAX_U32; edge=nextContact[edge])
            {
                const auto row = mRows[edge/2];
                const bool sideA = (edge%2)==0;
                const PxU32 free = sideA ? row.header().bodyB : row.header().bodyA;
                if(hitCount == limit || free >= mBodies.size() || (hitCount && free != other))
                { complete = false; break; }
                other = free;
                const PxReal sign = sideA ? 1.f : -1.f;
                const auto& law = row.scalar();
                const auto& detection = mContactWarm[edge/2];
                const PxVec3 arm = law.sphereSupports ? (sideA ? detection.detectionRA : detection.detectionRB) :
                    (sideA ? law.c.ogcRA.vec() : law.c.ogcRB.vec());
                hits[hitCount++] = {edge/2, i, sign, sign*law.n, body.pStart + body.qStart.rotate(arm)};
                axis += sign*row.scalar().n;
            }
            if(!complete) break;
            PxMat33 linear(PxZero), angular(PxZero);
            const bool sideA = joint.bodyA == link.body;
            for(PxU32 r = 0; r < 6; ++r)
            {
                const auto row = mRows[offsets[link.joint]+r];
                if(row.header().flags != eAVBD_ROW_OUTPUT_FORCE || !row.hasScalar() ||
                   row.scalar().minLambda != -PX_MAX_REAL || row.scalar().maxLambda != PX_MAX_REAL ||
                   PxAbs(row.scalar().C0) > 8*PX_EPS_F32*(r < 3 ? 1+body.pStart.abs().maxElement() : 1)) { complete = false; break; }
                const auto& data = row.scalar();
                if(joint.bodyA<mBodies.size() && joint.bodyB<mBodies.size())
                {
                    const PxVec3 distance=mBodies[joint.bodyB].pStart-mBodies[joint.bodyA].pStart;
                    const PxVec3 torque=data.j.jAngA.vec()+data.j.jAngB.vec()+distance.cross(data.j.jLinB);
                    if(!(data.j.jLinA.vec()+data.j.jLinB.vec()).isZero() || torque.magnitude()>16*PX_EPS_F32*
                        (1+distance.magnitude()+data.j.jAngA.vec().magnitude()+data.j.jAngB.vec().magnitude()))
                    { complete=false; break; }
                }
                const PxVec3 translation = sideA ? data.j.jLinA.vec() : data.j.jLinB.vec();
                const PxVec3 rotation = sideA ? data.j.jAngA.vec() : data.j.jAngB.vec();
                if(r < 3) { linear[r] = translation; link.lever[r] = rotation; }
                else { if(!translation.isZero()) complete = false; angular[r-3] = rotation; }
            }
            if(!complete || PxAbs(linear.getDeterminant()) < 1.e-6f || PxAbs(angular.getDeterminant()) < 1.e-6f)
            { complete = false; break; }
            link.linearInverse = linear.getInverse();
            link.angularInverse = angular.getInverse();
            link.inertialForce = (body.pHat-body.pStart)*body.massInvH2;
            link.inertialMoment = -avbdRotationInertialPotential(body.qHat, body.qStart, body.inertiaWorldInvH2).gradient;
            for(PxU32 edge = heads[link.body]; edge != PX_MAX_U32; edge = next[edge])
            {
                const PxU32 childJoint = edge/2;
                if(childJoint == link.joint) continue;
                const auto& neighbor = mJoints[childJoint];
                const PxU32 child = edge%2 ? neighbor.bodyA : neighbor.bodyB;
                if(child >= mBodies.size() || count == limit) { complete = false; break; }
                for(PxU32 p = 0; p < count; ++p) if(links[p].body == child) complete = false;
                if(!complete) break;
                links[count].body = child;
                links[count].joint = childJoint;
                links[count].ancestors = link.ancestors | (1u << count);
                ++count;
            }
        }
        if(!complete) continue;
        // Each cut sees the external wrenches on its descendant bodies.
        // All cuts read the same immutable data and can reduce independently.
        for(PxU32 k = 0; k < count; ++k)
        {
            auto& link = links[k];
            link.load = link.inertialForce;
            link.moment = link.inertialMoment;
            for(PxU32 j = k+1; j < count; ++j)
            {
                const auto& child = links[j];
                if(!(child.ancestors & (1u << k))) continue;
                link.load += child.inertialForce;
                link.moment += child.inertialMoment +
                    (mBodies[child.body].pStart-mBodies[link.body].pStart).cross(child.inertialForce);
            }
            link.linearDual = link.linearInverse * link.load;
            link.angularDual = link.angularInverse * (link.moment-link.lever*link.linearDual);
            if(!link.linearDual.isFinite() || !link.angularDual.isFinite()) { complete = false; break; }
        }
        if(!complete) continue;
        if(hitCount)
        {
            if(external[other] || heads[other] != PX_MAX_U32 || degree[other] != hitCount ||
               !avbdBodyResponds(mBodies[other]) || mBodies[other].artic || mBodies[other].core->lockFlags ||
               !axis.normalize()) continue;
            const auto& free = mBodies[other];
            const PxReal mass = 1/free.invMass;
            const PxReal twiceEnergy = mass*free.linVel.magnitudeSquared() +
                mDt*mDt*free.angVel.dot(free.inertiaWorldInvH2*free.angVel);
            const PxReal maxNet = mass*free.linVel.magnitude() + PxSqrt(mass*twiceEnergy);
            // For a common separating direction, every Coulomb impulse has
            // d.J >= projection*|J|. Passivity of the free body then bounds
            // the sum of all point-impulse magnitudes, including friction.
            PxReal projection = 1;
            for(PxU32 h=0; hitCount>1 && h<hitCount; ++h)
            {
                const PxReal cosine = axis.dot(hits[h].normal), mu=mRows[hits[h].row].scalar().c.mu;
                projection = PxMin(projection,(cosine-mu*PxSqrt(PxMax(0.f,1-cosine*cosine)))/PxSqrt(1+mu*mu));
            }
            if(!(projection>0)) continue;
            const PxReal maxImpulse = maxNet/projection*(1+16*PX_EPS_F32);
            if(!PxIsFinite(maxImpulse)) continue;
            const PxU32 saved = mFixedReactions.size();
            for(PxU32 k=0; k<count; ++k)
            {
                const auto& link = links[k];
                const auto& joint = mJoints[link.joint];
                const auto& c = *joint.constraint;
                const bool childA = joint.bodyA == link.body;
                const PxVec3 actor0 = joint.bodyA < mBodies.size() ? mBodies[joint.bodyA].pStart :
                    bodyPose(joint.bodyA,c.bodyCore0).p;
                const PxVec3 anchorPoint = actor0 + mJointStates[joint.payloadIndex].body0WorldOffset;
                const PxVec3 staticMoment = link.moment + (mBodies[link.body].pStart-anchorPoint).cross(link.load);
                PxReal length = 0;
                bool incident = false;
                for(PxU32 h=0; h<hitCount; ++h)
                {
                    if(!(links[hits[h].incident].ancestors & (1u << k))) continue;
                    const PxVec3 arm=hits[h].witness-anchorPoint;
                    length=PxMax(length,arm.magnitude());
                    incident=true;
                    mFixedReactions.pushBack({hits[h].row,c.index,(childA?-1.f:1.f)*hits[h].sign,arm});
                }
                if(link.load.magnitude()*mDt + (incident?maxImpulse:0) >= c.linBreakForce*mDt ||
                   staticMoment.magnitude()*mDt + length*maxImpulse >= c.angBreakForce*mDt)
                { complete=false; break; }
            }
            if(!complete) { mFixedReactions.forceSize_Unsafe(saved); continue; }
        }
        for(PxU32 i = 0; i < count; ++i)
        {
            const auto& link = links[i];
            auto& body = mBodies[link.body];
            body.p = body.pStart;
            body.q = body.qStart;
            if(hitCount)
            {
                // An exactly grounded six-axis tree has zero contact mobility.
                // Keep its Host mass and inertial target for force recovery.
                body.invMass = 0;
                body.invInertia = PxVec3(0);
                body.invInertiaWorld = PxMat33(PxZero);
                body.outputLinVel = body.outputAngVel = PxVec3(0);
                body.linVel = body.angVel = PxVec3(0);
            }
            auto& state = mJointStates[mJoints[link.joint].payloadIndex];
            for(PxU32 r = 0; r < 3; ++r)
            {
                mRows[offsets[link.joint]+r].scalar().lambda = state.lambda[r] = link.linearDual[r];
                mRows[offsets[link.joint]+3+r].scalar().lambda = state.lambda[3+r] = link.angularDual[r];
            }
        }
    }
}
void AvbdDynamicsContext::writeJointDualState()
{
	mStep.fusedDualDirty = false;
	PxU32 cursor = mStep.pointNetworkRetired ? mStep.retiredRowEnd : PxMax(mContactRowCount, mNativeMaterialEnd);
	for(PxU32 j = mStep.pointNetworkRetired ? mStep.retiredJointCount : 0; j < mJoints.size(); ++j)
	{
		AvbdJointSrc& src = mJoints[j];
		if(src.nbRows > 0 && cursor >= mRows.size())
			return;
		avbdSyncJointDualState(mRows, cursor, src.nbRows, mJointStates[src.payloadIndex]);
		if(cursor + src.nbRows > mRows.size())
			return;
		cursor += src.nbRows;
	}
	mArticRowOffsets.resizeUninitialized(mArticJoints.size());
	for(PxU32 j = 0; j < mArticJoints.size(); ++j)
	{
		AvbdArticJointSrc& src = mArticJoints[j];
		for(PxU32 r = 0; r < src.nbRows; ++r)
		{
			if(cursor >= mRows.size())
				return;
			const AvbdRowConstRef& row = mRows[cursor++];
			src.lambda[r] = row.scalar().lambda;
			src.rho[r] = row.scalar().rho;
		}
	}
}

void AvbdDynamicsContext::writeJointConstraintWriteback()
{
	// Host Sc::Scene::checkConstraintBreakage reads this pool.  PGS
	// writeBack1D stores impulses (force * dt) and compares magnitude to
	// linBreakForce * dt.  AVBD lambda is force, so impulse = lambda * dt.
	// Same row program: OUTPUT_FORCE 1D rows + body0WorldOffset, not a
	// second IR or owner enum.
	Cm::PinnableArray<ConstraintWriteback>& pool = getConstraintWriteBackPool();
	PxU32 cursor = PxMax(mContactRowCount, mNativeMaterialEnd);
	for(PxU32 j = 0; j < mJoints.size(); ++j)
	{
		const AvbdJointSrc& src = mJoints[j];
		if(src.nbRows > 0 && cursor + src.nbRows > mRows.size())
			return;
		const AvbdJointState* statePtr = &mJointStates[src.payloadIndex];
		const AvbdJointWritebackResult wb = avbdComputeAndApplyJointWriteback(
			mRows, mBodies, mRowProgram, src, statePtr, cursor, mDt, pool);
		cursor += src.nbRows;
		if(wb.broken)
		{
			if(src.bodyA < mBodies.size()) mReleasedRigidBodies.pushBack(src.bodyA);
			if(src.bodyB < mBodies.size()) mReleasedRigidBodies.pushBack(src.bodyB);
		}
	}
}
