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
#include "foundation/PxHash.h"
#include "foundation/PxSort.h"
#include "avbd/DyAvbdOgc.h"
#include "avbd/DyAvbdContactWarmIndex.h"

#include "DyIslandManager.h"
#include "DyDeformableSurface.h"
#include "PxcNpWorkUnit.h"
#include "PxsContactManager.h"
#include "PxsContactManagerState.h"
#include "PxsContactGeometry.h"
#include "PxsIslandSim.h"
#include "PxsSimpleIslandManager.h"
#include "PxContact.h"
#include "geometry/PxTetrahedronMesh.h"
#include "foundation/PxTime.h"
#include <cstdlib>
#include <cstdio>

using namespace physx;
using namespace Dy;

static bool avbdCompileNpShape(AvbdNpDomain& domain,PxU32 side,
    const PxsContactShapeGeometry& shape,PxU32 body)
{
    if(shape.kind==PxsContactShapeGeometry::eNONE ||
        (shape.kind==PxsContactShapeGeometry::ePLANE && body!=PX_MAX_U32)) return false;
    domain.radius[side]=shape.radius;
    domain.fixedAxis=domain.fixedAxis || shape.kind==PxsContactShapeGeometry::ePLANE;
    domain.fixedPose[side]=shape.shapeToWorld;
    const PxTransform& local=shape.shapeToBody;
    const PxQuatd q=avbdNpRotation(local.q);
    const PxVec3d p=avbdOgcDouble(local.p);
    const PxU32 count=shape.kind==PxsContactShapeGeometry::ePLANE?1:shape.count;
    for(PxU32 i=0;i<count;++i)
    {
        PxVec3d v(0);
        if(shape.kind==PxsContactShapeGeometry::eVERTICES)
        {
            const PxVec3d vertex=avbdOgcDouble(shape.vertices[i]);
            v=avbdOgcDouble(shape.vertexToShape.column0)*vertex.x+
                avbdOgcDouble(shape.vertexToShape.column1)*vertex.y+
                avbdOgcDouble(shape.vertexToShape.column2)*vertex.z;
        }
        else if(shape.kind==PxsContactShapeGeometry::eBOX)
            v=PxVec3d((i&1)?shape.halfExtents.x:-shape.halfExtents.x,
                (i&2)?shape.halfExtents.y:-shape.halfExtents.y,
                (i&4)?shape.halfExtents.z:-shape.halfExtents.z);
        else if(shape.kind==PxsContactShapeGeometry::eCAPSULE)
            v.x=i?shape.halfExtents.x:-shape.halfExtents.x;
        domain.points[side].pushBack(body==PX_MAX_U32?v:p+q.rotate(v));
    }
    return count!=0;
}

PX_FORCE_INLINE void AvbdDynamicsContext::writeContactPoint(const NpPoint& in, const PxArray<AvbdContactWarm>& prev,
    const AvbdContactWarmIndex& warmIndex, PxArray<PxU8>& prevUsed, PxU64& candidates)
{
    const PxU32 ia = in.a, ib = in.b, materialKey = in.material;
    const PxVec3& n = in.n;
    const PxReal maxImp=in.maxImpulse, mu=in.friction, rest=in.restitution;
	const PxU32 slot = in.slot;
	auto row = mRows[slot];
	auto& scalar = row.scalar();
	scalar.sphereSupports = 0;
	row.header().bodyA = ia;
	row.header().bodyB = ib;
	scalar.n = n;
	{
		PxVec3 t0, t1;
		avbdOrthonormalBasis(n, t0, t1);
		scalar.c.t0 = t0;
	}
	// The contact AL Hessian starts at the dimensionless floor; a stiff
	// initial penalty made a contact row one hundred times stiffer than
	// the reference hard-joint block and allowed a heavy projectile to
	// stretch a spherical-joint graph.
	scalar.rho = AVBD_CONTACT_PENALTY_MIN;
	scalar.c.rhoT0 = AVBD_CONTACT_PENALTY_MIN;
	scalar.c.rhoT1 = AVBD_CONTACT_PENALTY_MIN;
	scalar.lambda = 0.0f;
	scalar.c.lambdaT0 = 0.0f;
	scalar.c.lambdaT1 = 0.0f;
	scalar.c.mu = mu;
	// Passive Coulomb tangents remain Position-AL coordinates even when
	// an endpoint belongs to a hard-joint/articulation program.  Endpoint
	// velocity ownership is compiled later; it must not erase geometry's
	// two tangential coordinates.
	scalar.positionTangent = 1;
	scalar.c.restitution = rest;
	scalar.minLambda = -PX_MAX_REAL;
	if(maxImp < 1.0e15f && mDt > 0.0f)
		scalar.minLambda = -maxImp / mDt;
	scalar.maxLambda = 0.0f;
	row.header().flags = PxU8(eAVBD_ROW_UNILATERAL | eAVBD_ROW_CONTACT);
	scalar.reactionOutput = in.report;
	mNpResponses[slot] = in.response;

	const PxVec3& point = in.point;
	if(ia != PX_MAX_U32)
		scalar.rA = mBodies[ia].q.rotateInv(point - mBodies[ia].p);
	else
		scalar.rA = point;

	if(ib != PX_MAX_U32)
		scalar.rB = mBodies[ib].q.rotateInv(point - mBodies[ib].p);
	else
		scalar.rB = point;
	scalar.c.ogcRA = scalar.rA;
	scalar.c.ogcRB = scalar.rB;

	// Default rigid NP rows rest at the authored rest distance.
	// The explicit complete-domain trial may compile an offset law
	// below after checking the entire pair's response policy.
	const PxReal rawInitialC0 = in.separation - in.restDistance;
	scalar.c.contactOffset = rawInitialC0;
	PxVec3 normalPoints[2];
	if(PxsContactGeometry::normalWitnesses(in.pointShape,point,n,in.separation,normalPoints))
	{
		// Separate surface witnesses have the same initial gap and
		// normal Jacobian as the common point, but rotate correctly.
		scalar.c.ogcRA=ia!=PX_MAX_U32?mBodies[ia].q.rotateInv(normalPoints[0]-mBodies[ia].p):normalPoints[0];
		scalar.c.ogcRB=ib!=PX_MAX_U32?mBodies[ib].q.rotateInv(normalPoints[1]-mBodies[ib].p):normalPoints[1];
		scalar.c.contactOffset=-in.restDistance;
	}
	scalar.c.contactRadius = 0.0f;
	if(in.spheres)
	{
		const PxU32 ids[2] = {ia, ib};
		for(PxU32 side=0; side<2; ++side)
		{
			if(!(in.spheres & (1u << side)))
				continue;
			// Keep the measured DCD separation. Only the offset of the
			// sphere center from the COM can give a normal force a torque.
			AvbdRowVec3& arm = side ? scalar.c.ogcRB : scalar.c.ogcRA;
			const PxVec3 center = in.centers[side];
			const PxReal radial = n.dot(mBodies[ids[side]].q.rotate(arm.vec()-center));
			scalar.c.contactOffset += side ? -radial : radial;
			arm = center;
			scalar.sphereSupports |= PxU8(1u << side);
		}
	}
	scalar.c.contactStiffness = 0.0f;
	if(ia == PX_MAX_U32 || ib == PX_MAX_U32)
	{
		scalar.rho *= AVBD_PEN_SCALE_BODY_VS_STATIC;
		scalar.c.rhoT0 *= AVBD_PEN_SCALE_BODY_VS_STATIC;
		scalar.c.rhoT1 *= AVBD_PEN_SCALE_BODY_VS_STATIC;
	}
	const PxVec3 detectionRA = scalar.rA, detectionRB = scalar.rB;
	bool persistentPointMatched = false;
	PxU32 matchedWarm = PX_MAX_U32;
	PxReal matchedScore = PX_MAX_F32;

	for(PxU32 w=warmIndex.first(in.manager, slot);w!=PX_MAX_U32;w=warmIndex.next[w])
	{
		++candidates;
		if(prevUsed[w] || prev[w].cm != in.manager ||
			prev[w].materialKey != materialKey)
			continue;
		// AVBD_2 persistence gate (matchAvbdPersistentManifold):
		// dual state only survives an exact geometric match of the
		// preceding frame's point. Cached anchors are body-local,
		// re-expressed at the current pose, so persistent contacts
		// on moving bodies still match while a reshuffled manifold
		// does not. Stream-index identity alone re-applies an
		// impact-scale lambda to a different point: a stale 1e6 N
		// force ejects a resting pair at lambda*h/M tens of m/s
		// and the impulse cascades through the pile.
		const PxVec3 oldWorldA = (ia != PX_MAX_U32)
			? mBodies[ia].p + mBodies[ia].q.rotate(prev[w].detectionRA)
			: prev[w].detectionRA;
		const PxVec3 oldWorldB = (ib != PX_MAX_U32)
			? mBodies[ib].p + mBodies[ib].q.rotate(prev[w].detectionRB)
			: prev[w].detectionRB;
		const PxReal score = 0.5f *
			((oldWorldA - point).magnitudeSquared() +
			 (oldWorldB - point).magnitudeSquared());
		const PxReal corr =
			0.025f * PxMax(getLengthScale(), 1.0e-6f);
		const PxReal normalGate = 0.9659258f; // cos(15 deg)
		if(prev[w].n.dot(scalar.n) < normalGate ||
			!PxIsFinite(score) || score > corr * corr ||
			score >= matchedScore)
			continue;
		matchedScore = score;
		matchedWarm = w;
	}
	if(matchedWarm != PX_MAX_U32)
	{
		const PxU32 w = matchedWarm;
		prevUsed[w] = 1;
		// A sticking material point owns one inseparable tuple: both local
		// anchors and their normal offset.  Matching uses the fresh detection
		// anchors above; retaining only the dual while rebasing this tuple at
		// every NP refresh erases the elastic displacement stored by Position-AL.
		if(prev[w].stick && mu > 0.0f)
		{
			const PxVec3 oldA = ia != PX_MAX_U32 ?
				mBodies[ia].p + mBodies[ia].q.rotate(prev[w].rA) : prev[w].rA;
			const PxVec3 oldB = ib != PX_MAX_U32 ?
				mBodies[ib].p + mBodies[ib].q.rotate(prev[w].rB) : prev[w].rB;
			const PxVec3 oldDelta = oldA - oldB;
			const PxVec3 tangentDrift = oldDelta - scalar.n * oldDelta.dot(scalar.n);
			const PxReal corr = 0.025f * PxMax(getLengthScale(), 1.0e-6f);
			if(prev[w].n.dot(scalar.n) >= 0.999f &&
				tangentDrift.magnitudeSquared() <= corr * corr)
			{
				scalar.rA = prev[w].rA;
				scalar.rB = prev[w].rB;
			}
		}
		// demo3d Eq. 19: lambda <- alpha*gamma*lambda through the
		// geometric persistence gate only.
		avbdRestoreHostContactDual(row.scalar(), prev[w]);
		persistentPointMatched = true;
	}
	if(!persistentPointMatched)
	    row.header().flags = PxU8(row.header().flags | eAVBD_ROW_FRESH);
	// C0 is the signed solve-start continuation.  Clamping a negative
	// value to zero reclassifies every persistent overlap as displacement
	// created by this step; the pose solve then repeats full depenetration
	// and writes that geometric recovery back as impact velocity.  Match
	// the reference contract: retain signed C0, with only a continuous
	// attenuation for a fresh, pathologically deep point.
	PxReal conditionedC0 = rawInitialC0;
	if(!persistentPointMatched)
	{
		const PxReal lengthScale = PxMax(getLengthScale(), 1.0e-6f);
		const PxReal threshold = 0.05f * lengthScale;
		const PxReal maxDepth = 0.20f * lengthScale;
		if(conditionedC0 < -threshold)
		{
			const PxReal t = PxClamp((maxDepth + conditionedC0) /
				(maxDepth - threshold), 0.0f, 1.0f);
			conditionedC0 *= t;
		}
	}
	if(rest < 0.0f)
	{
		// Backward Euler, compression only. The dashpot sees motion after
		// contact onset, never the free flight through a positive gap.
		// The normal evaluation subtracts alpha*C0 in every rigid kernel.
		const PxReal damping = in.damping / mDt;
		const PxReal stiffness = -rest + damping;
		conditionedC0 = PxMin(rawInitialC0, 0.0f) * (damping / stiffness) / AVBD_ALPHA;
		scalar.c.contactStiffness = stiffness;
		if(in.accelerationSpring)
		{
			const PxReal mobility = avbdContactAxisResponse(row, mBodies, n);
			scalar.c.contactStiffness = mobility > 0.0f ? stiffness / mobility : 0.0f;
		}
		scalar.lambda = 0.0f;
	}
	else if(rawInitialC0 < 0.0f)
	{
		// PhysX stores the negative speed. Limit only recovery of the
		// pre-existing depth, never incoming travel or bounce velocity.
		const auto bias = [&](PxU32 i)
		{
			return i < mBodies.size() && mBodies[i].core && avbdBodyResponds(mBodies[i]) ?
				mBodies[i].core->maxPenBias : -PX_MAX_REAL;
		};
		const PxReal limit = PxMax(bias(ia), bias(ib));
		conditionedC0 = PxMin(conditionedC0, (rawInitialC0 - limit * mDt) / AVBD_ALPHA);
	}
	scalar.C0 = conditionedC0;
	PxVec3 initialA = scalar.rA;
	PxVec3 initialB = scalar.rB;
	if(ia != PX_MAX_U32)
		initialA = mBodies[ia].pStart + mBodies[ia].qStart.rotate(scalar.rA);
	if(ib != PX_MAX_U32)
		initialB = mBodies[ib].pStart + mBodies[ib].qStart.rotate(scalar.rB);
	const PxVec3 initialDelta = initialA - initialB;
	scalar.c.tangentC0 = initialDelta.dot(scalar.c.t0);
	scalar.c.tangentC1 = initialDelta.dot(scalar.tangent1());
	const PxVec3 dynStartA = (ia != PX_MAX_U32) ? initialA : PxVec3(0.0f);
	const PxVec3 dynStartB = (ib != PX_MAX_U32) ? initialB : PxVec3(0.0f);
	scalar.c.startRelAnchor = dynStartA - dynStartB;
	const bool sameAnchors = (scalar.rA == scalar.c.ogcRA.vec()) && (scalar.rB == scalar.c.ogcRB.vec());
	scalar.startRelAnchorValid = PxU8(1u | (sameAnchors ? 2u : 0u));
	auto& warm = mContactWarm[slot];
	warm.proofAxis = PxVec3d(0);
	warm.cm = in.manager;
	warm.materialKey = materialKey;
	warm.n = scalar.n;
	warm.detectionRA = detectionRA;
	warm.detectionRB = detectionRB;
	warm.rA = scalar.rA;
	warm.rB = scalar.rB;
	warm.t0 = scalar.c.t0.vec();
	warm.lambda = scalar.lambda;
	warm.lambdaT0 = scalar.c.lambdaT0;
	warm.lambdaT1 = scalar.c.lambdaT1;
	warm.rho = scalar.rho;
	warm.rhoT0 = scalar.c.rhoT0;
	warm.rhoT1 = scalar.c.rhoT1;
	warm.contactOffset = scalar.c.contactOffset;
	warm.stick = 0;
}

void AvbdDynamicsContext::packContactRange(PxU32 id)
{
    auto& range = mNpPackRanges[id];
    PxU64 candidates = 0;
    for(PxU32 i=range.begin; i<range.end; ++i)
    {
        auto& point = range.gathered ? range.gathered[i] : mNpPackPoints[i];
        if(range.gathered) point.slot=range.base+i;
        writeContactPoint(point,mPreviousContactWarm,mContactWarmIndex,mNpPackUsed,candidates);
    }
}

template<class CoreAt>
static PX_FORCE_INLINE bool indexedRigidEndpoints(const PxsIndexedContactManager& cm, const PxcNpWorkUnit& unit,
    CoreAt coreAt, PxU32 bodyCount, PxU32& ia, PxU32& ib)
{
    if(cm.indexType0 == PxsIndexedInteraction::eBODY &&
        (cm.indexType1 == PxsIndexedInteraction::eBODY || cm.indexType1 == PxsIndexedInteraction::eWORLD))
    {
        const auto a = cm.solverBody0;
        const bool world = cm.indexType1 == PxsIndexedInteraction::eWORLD;
        const auto b = world ? PxsNodeType(PX_MAX_U32) : cm.solverBody1;
        if(a < bodyCount && (world || b < bodyCount))
        {
            const PxU32 first = PxU32(a), second = PxU32(b);
            const auto* firstCore=coreAt(first);
            const auto* secondCore=world ? NULL : coreAt(second);
            if(firstCore == unit.mRigidCore0 && (world || secondCore == unit.mRigidCore1))
            {
                ia = first; ib = second; return true;
            }
            else if(firstCore == unit.mRigidCore1 && (world || secondCore == unit.mRigidCore0))
            {
                ia = second; ib = first; return true;
            }
        }
    }
    return false;
}

template<class Point, class Emit>
static PX_FORCE_INLINE bool readNpManifold(const PxsIndexedContactManager& cm, const PxcNpWorkUnit& unit,
    const PxsContactManagerOutput& output, PxU32 ia, PxU32 ib, PxReal cap, Point& facts, Emit emit)
{
	// Modifiable/extended streams use a different contact stride. The
	// iterator also supplies a zero target for ordinary contact streams.
	PxContactStreamIterator iter(output.contactPatches, output.contactPoints,
		output.getInternalFaceIndice(), output.nbPatches, output.nbContacts);
	PxU32 streamIndex = 0;
	// Freeze pair facts once while the Host owns the NP stream. A
	// modifier can still restrict or suppress each individual point.
    facts.slot = 0; facts.a = ia; facts.b = ib; facts.manager = cm.contactManager;
    facts.restDistance = unit.mRestDistance;
	const auto* geometry = output.geometry;
	const bool modified = (unit.mFlags & PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT) &&
		(!geometry || !geometry->originalManifold);
	facts.pointShape = geometry && !modified ? geometry->manifoldPointShape : PX_MAX_U32;
	const PxU32 liveSides = PxU32(ia != PX_MAX_U32) | (PxU32(ib != PX_MAX_U32) << 1);
	facts.spheres = geometry && !modified
		? geometry->sphereMask & liveSides : 0;
	facts.centers[0] = facts.spheres & 1 ? geometry->sphereCenter[0] : PxVec3(0);
	facts.centers[1] = facts.spheres & 2 ? geometry->sphereCenter[1] : PxVec3(0);
	bool domainPolicy=!modified && !(unit.mFlags & PxcNpWorkUnitFlag::eDISABLE_RESPONSE);
	PxFrictionPatch* patches = reinterpret_cast<PxFrictionPatch*>(output.frictionPatches);
	while(iter.hasNextPatch())
	{
		iter.nextPatch();
		facts.response.frictionReport = patches;
		facts.response.coupledDomain = false;
		if(patches)
			(patches++)->anchorCount = 0;
		if(iter.patch && (iter.patch->internalFlags & PxContactPatch::eFORCE_NO_RESPONSE))
		{
			domainPolicy=false;
			while(iter.hasNextContact())
			{
				iter.nextContact();
				++streamIndex;
			}
			continue;
		}
		PxVec3 n = iter.getContactNormal();
		if(n.normalize() < 1.0e-8f)
		{
			while(iter.hasNextContact())
			{
				iter.nextContact();
				++streamIndex;
			}
			continue;
		}
		const PxReal mu = PxMax(iter.getStaticFriction(), iter.getDynamicFriction());
		const PxReal rest = PxMin(iter.getRestitution(), 1.0f);
		facts.damping = iter.getDamping();
		facts.accelerationSpring = (iter.getMaterialFlags() & PxMaterialFlag::eCOMPLIANT_ACCELERATION_SPRING) != 0;
		const PxU32 materialKey = PxU32(iter.patch->materialIndex0) |
			(PxU32(iter.patch->materialIndex1) << 16);

		facts.n = n; facts.material = materialKey;
		facts.friction = mu; facts.restitution = rest;
		facts.response.slidingFriction = iter.getDynamicFriction();
		facts.response.scale = iter.patch->mMassModification;
		while(iter.hasNextContact())
		{
			iter.nextContact();
			const PxU32 idx = streamIndex++;
			const PxReal maxImp = PxMin(iter.getMaxImpulse(),cap);
			if(maxImp<1.0e15f || rest<0) domainPolicy=false;
			if(maxImp <= 0.0f)
				continue;
			// C = separation - restDistance (AVBD_2 processedSeparation).
			const PxReal d = iter.getSeparation();

            facts.maxImpulse = maxImp;
            facts.response.target = iter.getTargetVel();
            facts.report = output.contactForces ? output.contactForces + idx : NULL;
            facts.point = iter.getContactPoint(); facts.separation = d;
            emit(facts);
		}
	}
    return domainPolicy;
}

void AvbdDynamicsContext::captureManagers(HostCollectRange& r,PxU32 begin,PxU32 end)
{
    r.points.clear(); r.reports.clear(); r.touches.clear(); r.splits.clear();
    r.capturedEnd=begin;
    PxU32 rangeStart=0;
    // Bound reads and allocation even when most patch points are suppressed.
    const auto& sim=mIslandManager.getAccurateIslandSim();
    const auto* active=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
    const auto coreAt=[&](PxU32 i) -> const PxsBodyCore* {
        // A peer range may still be filling the body array. IG remains read-only.
        return mIslandEdgeEnds.empty() ? mBodyCoreArray[i] : &getRigidBodyFromIG(sim,active[i])->getCore();
    };
    PxU32 examined=0;
    for(PxU32 i=begin; i<end; ++i)
    {
        const auto& cm=mContactList[i];
        if(cm.contactManager)
        {
            const auto& u=cm.contactManager->getWorkUnit();
            if(!(u.mFlags & PxcNpWorkUnitFlag::eSOFT_BODY) && u.mRigidCore0 && u.mRigidCore1)
            {
                const auto& out=mOutputIterator.getContactManagerOutput(u.mNpIndex);
                if(out.contactPatches && out.contactPoints && out.nbContacts)
                {
                    PxU32 a=PX_MAX_U32,b=PX_MAX_U32;
                    if(out.nbContacts>NpPointsPerRange || examined+out.nbContacts>4*NpPointsPerRange ||
                        !indexedRigidEndpoints(cm,u,coreAt,mBodies.size(),a,b)) break;
                    examined+=out.nbContacts;
                    if(r.points.size()-rangeStart+out.nbContacts>NpPointsPerRange)
                    {
                        r.splits.pushBack(r.points.size());
                        rangeStart=r.points.size();
                    }
                    const PxReal cap=PxMin(a==PX_MAX_U32?PX_MAX_REAL:static_cast<const PxsBodyCore*>(u.mRigidCore0)->maxContactImpulse,
                                          b==PX_MAX_U32?PX_MAX_REAL:static_cast<const PxsBodyCore*>(u.mRigidCore1)->maxContactImpulse);
                    NpPoint facts;
                    const PxU32 first=r.points.size();
                    readNpManifold(cm,u,out,a,b,cap,facts,[&](const NpPoint& p){r.points.pushBack(p);});
                    if(r.points.size()>first) r.touches.pushBack({a,b});
                }
                if(out.contactForces) r.reports.pushBack({out.contactForces,out.nbContacts});
            }
        }
        r.capturedEnd=i+1;
    }
    if(rangeStart<r.points.size()) r.splits.pushBack(r.points.size());
}

void AvbdDynamicsContext::recordBodyTouch(PxU32 ia,PxU32 ib)
{
    if(ia!=PX_MAX_U32)
    {
        mBodies[ia].hasContact=1;
        if(ib==PX_MAX_U32) mBodies[ia].hasStaticTouch=1;
    }
    if(ib!=PX_MAX_U32)
    {
        mBodies[ib].hasContact=1;
        if(ia==PX_MAX_U32) mBodies[ib].hasStaticTouch=1;
    }
}

void AvbdDynamicsContext::buildContactRows()
{
	AvbdBodyIndex bodyIndices;
    bool haveBodyIndex = false;
	PxArray<AvbdContactWarm> prev;
	prev.swap(mContactWarm);
	mContactWarm.swap(mPreviousContactWarm);
    auto& warmIndex = mContactWarmIndex;
    warmIndex.update(prev);
    PxU64 warmCandidates=0,warmGlobalCandidates=0;
    auto& prevUsed = mNpPackUsed;
    prevUsed.resizeUninitialized(prev.size());
    if(!prevUsed.empty()) PxMemZero(prevUsed.begin(),prevUsed.size());
    mNpImpulseOutputs.clear();
    mNpResponses.clear();
	mContactPlaneGeometry.clear();
	mContactFrameGeometry.clear();
	mNpDomains.clear();
	mNpDomainUnsupported=mNpDomainPolicyExcluded=mNpDomainUnseparated=0;
	mNpDomainAxisRecovered=0;
	const char* domainMode = NULL;
	PX_UNUSED(domainMode);
	const PxU32 certMode = mAvbdConfig.npGeometryCertificateMode;
	// Hybrid Featherstone + deformable scenes couple RC links through native
	// Featherstone impulses without rigid-rigid OGC line-search clipping, so
	// rigid-rigid NP contacts use standard Position-AL unless OGC mode=2 is
	// explicitly requested; nodal cloth/volume contacts remain OGC-validated.
	const bool explicitDomain2 = (certMode == 2u);
	mNpDomainMode=((mStep.hasParticleBlocks && !mStep.featherstoneCoupling) || explicitDomain2)?2u:(certMode == 1u ? 1u : 0u);
	mRows.truncate(0);
	// Each island edge occurs once. Keep a manager's points together so only
    // one task consumes its previous witnesses. Oversized manifolds use the
    // same scalar writer inline. Row tasks only read the captured facts.
    mNpPackPoints.clear();
    mNpPackRanges.clear();
	const PxU32 nb = mContactList.size();
    const bool parallel = !mNpDomainMode && mStep.workers > 1 && nb >= 2*NpPointsPerRange &&
        mStep.continuation && !mStep.hasParticleBlocks;
    if(parallel)
    {
        const PxU32 packNeed = nb * 2u + 16u;
        if(packNeed > mNpPackPoints.capacity())
            mNpPackPoints.reserve(PxMax(packNeed, mNpPackPoints.capacity() * 2u));
        mContactWarm.clear();
    }
    else
        mContactWarm.clear();
    PxU32 captured = 0;
    PxU32 rangeStart = 0;
	const PxU32 jointRows = mJoints.size() * AVBD_MAX_JOINT_ROWS;
	mRows.reserve(nb * 4 + jointRows
		+ mArticJoints.size() * AVBD_MAX_ARTIC_ROWS + 64);
	mContactWarm.reserve(nb * 4 + 16);
	mNpResponses.reserve(nb * 4 + 16);

	for(PxU32 i = 0; i < nb; ++i)
	{
        if(parallel && mStep.hostRangeCount && i%HostManagersPerRange==0)
        {
            auto& part=mHostRanges[i/HostManagersPerRange];
            if(part.capturedEnd>i)
            {
                for(const auto& report:part.reports) mNpImpulseOutputs.pushBack(report);
                for(const auto& touch:part.touches) recordBodyTouch(touch.a,touch.b);
                PxU32 first=0;
                for(PxU32 stop:part.splits)
                {
                    NpPackRange range={first,stop};
                    range.gathered=part.points.begin(); range.base=captured;
                    mNpPackRanges.pushBack(range);
                    first=stop;
                }
                captured+=first;
                if(mContactWarm.size()<captured) mContactWarm.resize(captured);
                mNpResponses.resizeUninitialized(captured);
                while(mRows.size()<captured) mRows.appendScalar();
                i=part.capturedEnd-1;
                continue;
            }
        }
        // Overlap the dependent Host manager, output and NP stream loads.
        if(parallel && nb-i>24)
        {
            const auto* farManager = mContactList[i+24].contactManager;
            if(farManager) PxPrefetchLine(&farManager->getWorkUnit());
            const auto* nearManager = mContactList[i+8].contactManager;
            if(nearManager)
            {
                const auto& u = nearManager->getWorkUnit();
                if(!(u.mFlags & PxcNpWorkUnitFlag::eSOFT_BODY) && u.mRigidCore0 && u.mRigidCore1)
                {
                    const auto& next = mOutputIterator.getContactManagerOutput(u.mNpIndex);
                    if(next.contactPatches) PxPrefetchLine(next.contactPatches);
                    if(next.contactPoints) PxPrefetchLine(next.contactPoints);
                    if(next.geometry) PxPrefetchLine(next.geometry);
                }
            }
        }
		const PxsIndexedContactManager& cm = mContactList[i];
		if(!cm.contactManager)
			continue;

		PxcNpWorkUnit& unit = cm.contactManager->getWorkUnit();
		if((unit.mFlags & PxcNpWorkUnitFlag::eSOFT_BODY) || !unit.mRigidCore0 || !unit.mRigidCore1)
			continue;
		PxsContactManagerOutput& output =
			mOutputIterator.getContactManagerOutput(unit.mNpIndex);
        // Bind the host report for the final accepted step.
        if(output.contactForces)
            mNpImpulseOutputs.pushBack({output.contactForces,output.nbContacts});
		if(!output.contactPatches || !output.contactPoints || output.nbContacts == 0)
			continue;
		// NP reports every proximity point inside the inertial query distance
		// (contact offset + one-step reach).  Each point is a speculative
		// unilateral Position-AL row, the same contract PhysX uses for
		// speculative contacts: it carries no force while C > 0 and stops the
		// pair on the linearized plane when the step would cross it.

		// IG already mapped dynamic endpoints into this step's body array.
        // NP may order the pair differently. Verify the two endpoint cores
        // before using the remap; other programs retain the general lookup.
        PxU32 ia = PX_MAX_U32, ib = PX_MAX_U32;
        const bool resolved = indexedRigidEndpoints(cm,unit,[&](PxU32 j){return mBodyCoreArray[j];},PxMin(mBodies.size(),mBodyCoreArray.size()),ia,ib);
        if(!resolved)
        {
            if(!haveBodyIndex) { bodyIndices.build(mBodies); haveBodyIndex = true; }
            ia = contactBody(cm,0,bodyIndices);
            ib = contactBody(cm,1,bodyIndices);
        }
		if(ia == PX_MAX_U32 && ib == PX_MAX_U32)
			continue;

		const PxU32 firstRow=parallel ? captured : mContactWarm.size();
        const bool deferManager = parallel && output.nbContacts <= NpPointsPerRange;
        if(deferManager && mNpPackPoints.size()-rangeStart+output.nbContacts > NpPointsPerRange)
        {
            mNpPackRanges.pushBack({rangeStart,mNpPackPoints.size()});
            rangeStart = mNpPackPoints.size();
        }
        NpPoint facts;
        const PxReal cap = PxMin(ia < mBodies.size() && mBodies[ia].core ? mBodies[ia].maxContactImpulse : PX_MAX_REAL,
            ib < mBodies.size() && mBodies[ib].core ? mBodies[ib].maxContactImpulse : PX_MAX_REAL);
        const bool domainPolicy = readNpManifold(cm,unit,output,ia,ib,cap,facts,[&](NpPoint& point)
        {
            const PxU32 slot = parallel ? captured++ : mContactWarm.size();
            if(slot == mContactWarm.size()) mContactWarm.insert();
            mNpResponses.resizeUninitialized(slot + 1);
            if(slot == mRows.size()) mRows.appendScalar();
            point.slot=slot;
            if(deferManager) mNpPackPoints.pushBack(point);
            warmGlobalCandidates += prev.size();
            if(!deferManager)
                writeContactPoint(point,prev,warmIndex,prevUsed,warmCandidates);
        });
        if((parallel ? captured : mContactWarm.size()) > firstRow) recordBodyTouch(ia,ib);
        if(mNpDomainMode && firstRow < mRows.size())
            mNpManifolds.pushBack({i,firstRow,mRows.size(),domainPolicy});
	}
    if(parallel) mContactWarm.resize(captured);
    if(rangeStart < mNpPackPoints.size())
        mNpPackRanges.pushBack({rangeStart,mNpPackPoints.size()});
	mRows.truncate(mContactWarm.size());
	mContactRowCount = mRows.size();
    if(mStep.usesCommonStepContract() && mStep.config.commonStats)
    {
        std::fprintf(stderr,"[AVBD_CONTACT_HISTORY] previous=%u indexedCandidates=%llu globalScanCandidates=%llu indexBytes=%llu\n",
            prev.size(),static_cast<unsigned long long>(warmCandidates),static_cast<unsigned long long>(warmGlobalCandidates),
            static_cast<unsigned long long>(PxU64(warmIndex.next.size())*sizeof(PxU32)));
    }

    mPreviousContactWarm.swap(prev);
    if(!mStep.hasParticleBlocks || mStep.featherstoneCoupling)
        compileNpDomains();
}

// Only writable rigid endpoints can connect two contact pairs. A joint source
// can gain rows on a later solverPrep, so include it even when currently idle.
// The particle programs are already packed separately. We only need their
// rigid boundary, never another scan of all cloth/tet material rows.
void AvbdDynamicsContext::partitionRigidContacts()
{
    if(mNpManifolds.empty() || mStep.researchEnvRequested || mStep.config.npGeometryCertActive)
        return;

    const PxU32 n=mBodies.size();
    const auto responds=[&](PxU32 i){return i<n && avbdBodyResponds(mBodies[i]);};
    mIndependentRigid.resize(n,1);
    if(mNodalContacts.empty() && mAttachmentRows.empty())
    {
        for(PxU32 i=0;i<n;++i) mIndependentRigid[i]=PxU8(responds(i));
        return;
    }
    auto& parent=mBalanceParent; // Reinitialized by balanceLocalMomentum after packing.
    parent.resizeUninitialized(n);
    for(PxU32 i=0;i<n;++i) parent[i]=i;
    const auto root=[&](PxU32 i)
    {
        while(parent[i]!=i)
        {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    };
    const auto join=[&](PxU32 a,PxU32 b)
    {
        if(responds(a) && responds(b)) parent[root(b)]=root(a);
    };
    for(const auto& pair:mNpManifolds)
    {
        const auto& h=mRows[pair.begin].header();
        join(h.bodyA,h.bodyB);
    }
    for(const auto& joint:mJoints) join(joint.bodyA,joint.bodyB);

    const auto markCoupled=[&](PxU32 i){if(responds(i)) mIndependentRigid[root(i)]=0;};
    for(const auto& contact:mNodalContacts)
        for(PxU32 s=0;s<2;++s)
            if(!contact.geometry->deformable[s]) markCoupled(contact.first[s]);
    for(PxU32 row:mAttachmentRows) markCoupled(mRows[row].header().bodyA);
    bool any=false;
    for(PxU32 i=0;i<n;++i)
    {
        mIndependentRigid[i]=PxU8(responds(i) && mIndependentRigid[root(i)]);
        any |= mIndependentRigid[i]!=0;
    }
    if(!any) mIndependentRigid.clear();
}

void AvbdDynamicsContext::compileNpDomains()
{
    const auto& prev=mPreviousContactWarm;
    const auto& warmIndex=mContactWarmIndex;
    for(const auto& pair:mNpManifolds)
    {
        const PxU32 firstRow=pair.begin;
        const auto& h=mRows[firstRow].header();
        if(independentPair(h)) continue;
        const PxU32 ia=h.bodyA, ib=h.bodyB;
        const auto& cm=mContactList[pair.manager];
        const auto& unit=cm.contactManager->getWorkUnit();
        const auto& output=mOutputIterator.getContactManagerOutput(unit.mNpIndex);
        // A hard support envelope would override impulse limits, compliance
        // and contact modification. Keep these NP rows in the coupled primal
        // with their original law and solve the residual velocity impulse.
        if(!pair.domainPolicy) { ++mNpDomainPolicyExcluded;continue; }
		AvbdNpDomain domain;domain.restDistance=unit.mRestDistance;
		if(!output.geometry ||
			!avbdCompileNpShape(domain,0,output.geometry->shapes[0],ia) ||
			!avbdCompileNpShape(domain,1,output.geometry->shapes[1],ib) ||
            domain.points[0].size()>AvbdNpQuery::PointLimit || domain.points[1].size()>AvbdNpQuery::PointLimit)
		{ ++mNpDomainUnsupported;continue; }
		const PxTransform poses[2]={ia<mBodies.size()?PxTransform(mBodies[ia].p,mBodies[ia].q):domain.fixedPose[0],
			ib<mBodies.size()?PxTransform(mBodies[ib].p,mBodies[ib].q):domain.fixedPose[1]};
		double best=-DBL_MAX;PxVec3d axis(0);
		for(PxU32 r=firstRow;r<pair.end;++r)
		{
			domain.normal=avbdOgcDouble(mRows[r].scalar().n).getNormalized();
			for(PxU32 s=0;s<2;++s) if(output.geometry->shapes[s].kind==PxsContactShapeGeometry::ePLANE)
				domain.normal=avbdNpRotation(domain.fixedPose[s].q).rotate(PxVec3d(s?1.0:-1.0,0,0));
			const double gap=avbdNpGap(domain,poses);
			if(gap>best) { best=gap;axis=domain.normal; }
		}
		const bool witnessDirectionSeparated=best>=0;
		if(output.geometry->axisValid && output.geometry->separatingAxis.magnitudeSquared()>0)
		{
			domain.normal=output.geometry->separatingAxis.getNormalized();
			const double gap=avbdNpGap(domain,poses);
			if(gap>best) { best=gap;axis=domain.normal; }
		}
		// Float GJK may lose a separating direction at a nearly touching
		// convex pair. The last publication's double proof axis is only a
		// candidate: test every current support again, without a gap tolerance.
		if(mStep.localBudget && !domain.fixedAxis)
			for(PxU32 w=warmIndex.first(cm.contactManager);w!=PX_MAX_U32;w=warmIndex.next[w])
				if(prev[w].proofAxis.isFinite() && prev[w].proofAxis.magnitudeSquared()>0)
				{
					domain.normal=prev[w].proofAxis;
					const double gap=avbdNpGap(domain,poses);
					if(gap>best){best=gap;axis=domain.normal;}
				}
		domain.normal=axis;
        bool separated=avbdNpDomainPath(domain,poses,poses);
        if(!separated && mStep.localBudget && avbdNpRecoverInitialAxis(domain,poses))
        {
            separated=true;
            best=avbdNpGap(domain,poses);
        }
        // The initial support scan measures physical separation. The path
        // query uses the signed rest offset as well. A positive offset can
        // already be violated before the actual shapes touch.
        if(mStep.localBudget && domain.restDistance!=0)
            separated=avbdNpAxisQuery(domain,poses,poses,PX_MAX_U32).accepted;
        if(!separated && mStep.localBudget && best<domain.restDistance && best>-DBL_MAX &&
            domain.normal.isFinite() && domain.normal.magnitudeSquared()>0)
        {
            // Bound the path by the initial gap, retaining the authored
            // offset and force law in mRows.
            const double depth=domain.restDistance-best;
            domain.fixedAxis=true;
            domain.restDistance=best;
            separated=avbdNpAxisQuery(domain,poses,poses,PX_MAX_U32).accepted;
            if(separated)
            {
                requestStepRecovery();
                if(mStep.config.commonStats && !mStep.config.strictStep)
                    std::fprintf(stderr,"[AVBD_STEP_RECOVERY] initialRigidDepth=%.9g\n",depth);
            }
        }
		if(!separated)
		{
			++mNpDomainUnseparated;
			if(const char* path=mAvbdConfig.failedNpDumpPath)
			if(FILE* file=std::fopen(path,"wb"))
			{
				std::fprintf(file,"{\"reason\":\"initial_axis_unseparated\",\"gap\":%.17g,\"axis\":[%.17g,%.17g,%.17g],\"sides\":[",best,axis.x,axis.y,axis.z);
				for(PxU32 s=0;s<2;++s)
				{
					std::fprintf(file,"%s{\"kind\":%u,\"radius\":%.17g,\"points\":[",s?",":"",PxU32(output.geometry->shapes[s].kind),domain.radius[s]);
					for(PxU32 vertex=0;vertex<domain.points[s].size();++vertex)
					{
						const PxVec3d v=avbdOgcDouble(poses[s].p)+avbdNpRotation(poses[s].q).rotate(domain.points[s][vertex]);
						std::fprintf(file,"%s[%.17g,%.17g,%.17g]",vertex?",":"",v.x,v.y,v.z);
					}
					std::fprintf(file,"]}");
				}
				std::fprintf(file,"]}");std::fclose(file);
			}
			continue;
		}
		if(!witnessDirectionSeparated && best>=0) ++mNpDomainAxisRecovered;
		mNpDomains.pushBack(domain);
		mRows[firstRow].header().kernelId=eAVBD_ROW_KERNEL_NP_CONTACT;
		mRows[firstRow].header().geometryIndex=mNpDomains.size();
		if(mNpDomainMode==2)
			for(PxU32 r=firstRow;r<pair.end;++r)
			{
				// Replace, never add to, the same NP normal's Position-AL law.
				// Use the authored shell, not NP's velocity-inflated query reach.
				mNpResponses[r].coupledDomain=true;
				mRows[r].scalar().c.contactRadius=PxMax(0.0f,output.geometry->contactDistance-unit.mRestDistance);
				mRows[r].scalar().c.contactStiffness=mOgc.contactStiffness;
			}
    }
    if(mStep.config.commonStats && mStep.usesCommonStepContract())
    {
        PxU64 pairs=0,largest=0;PxU32 side0=0,side1=0;
        for(const auto& domain:mNpDomains)if(domain.rowStart!=PX_MAX_U32)
        {const PxU64 count=PxU64(domain.count[0])*domain.count[1];pairs+=count;
            if(count>largest){largest=count;side0=domain.count[0];side1=domain.count[1];}}
        std::fprintf(stderr,"[AVBD_NP_CARDINALITY] domains=%u pairs=%llu largest=%llu side0=%u side1=%u rows=%u\n",
            mNpDomains.size(),static_cast<unsigned long long>(pairs),static_cast<unsigned long long>(largest),side0,side1,mContactRowCount);
    }
}

void AvbdDynamicsContext::compileNodalContactRows()
{
    mNodalImpactVotes.clear();
    PxArray<const PxsContactManager*> managers;
    PxArray<const PxsDeformableGeometry*> views;
    PxArray<PxU32> starts;
    PxArray<bool*> touching;
    const auto collect=[&](const PxsDeformableNpState* state,PxU32 first,bool& hasContact)
    {
        hasContact=false;touching.pushBack(&hasContact);
        if(!state){PxAtomicExchange(&mLocalDomainFailed,1);return;}
        views.pushBack(&state->view);starts.pushBack(first);
        for(const auto* cm:state->managers)managers.pushBack(cm);
    };
    for(auto& c:mIslandSurfaceCache)if(c.liveStamp==mIslandSurfaceLiveStamp && c.surface && !c.sheetAdmitted)collect(PxsDeformableNpState::get(c.surface->getSim()),c.blockStart,c.hasContact);
    for(auto& c:mIslandSoftCache)if(c.coupled && c.liveStamp==mIslandSoftLiveStamp && c.volume)collect(PxsDeformableNpState::get(c.volume->getSim()),c.blockStart,c.hasContact);
    if(mLocalDomainFailed)return;
    struct ContactManagerPtrLess
    {
        bool operator()(const PxsContactManager* a,const PxsContactManager* b) const
        {
            return reinterpret_cast<size_t>(a)<reinterpret_cast<size_t>(b);
        }
    };
    PxSort(managers.begin(),managers.size(),ContactManagerPtrLess());
    struct Source { const PxsContactManagerOutput* output; const PxcNpWorkUnit* unit; };
    PxArray<Source> sources;
    const PxU32 previousCapacity=mNodalFriction.size() ? mNodalFrictionCapacity : 0;
    PxU32 frictionCount=0;
    const auto collectSource=[&](const PxsContactManagerOutput& output,const PxcNpWorkUnit* unit)
    {
        sources.pushBack({&output,unit});
        const auto* contacts=output.geometry?output.geometry->deformableOutput:NULL;
        if(contacts && contacts->valid && contacts->friction>0)frictionCount+=contacts->count;
    };
    const auto pack=[&](const PxsContactManagerOutput& output,const PxcNpWorkUnit* unit)
    {
        const auto* facts=output.geometry;
        if(!facts || !facts->deformableOutput || !facts->deformableOutput->valid)
        {PxAtomicExchange(&mLocalDomainFailed,1);return;}
        if(unit && (unit->mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE))return;
        const auto& contacts=*facts->deformableOutput;
        // An empty, valid NP result has no Jacobian endpoints. An overlapping
        // rigid may already be asleep or belong to another active island.
        if(!contacts.count)return;
        if(contacts.restitution!=0 || contacts.damping!=0 || (unit &&
            (unit->mFlags&(PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT|PxcNpWorkUnitFlag::eDOMINANCE_0|PxcNpWorkUnitFlag::eDOMINANCE_1))))
        {
            if(mStep.config.strictStep){requestStepRecovery();return;}
            PX_WARN_ONCE("AVBD nodal contacts use passive friction. Restitution, damping, dominance and contact modification are unsupported on these rows.");
        }
        // A zero-thickness triangle has no interior layer for a negative
        // rest offset. Preserve the geometric barrier at its physical skin.
        AvbdNodalContact domain={facts,NULL,{PX_MAX_U32,PX_MAX_U32},unit?PxMax(0.f,unit->mRestDistance):0.f};
        PxReal minLambda=-PX_MAX_F32;
        for(PxU32 s=0;s<2;++s)
        {
            if(facts->deformable[s])
            {
                for(PxU32 v=0;v<views.size();++v)if(views[v]==facts->deformable[s])
                {domain.first[s]=starts[v];*touching[v]=true;break;}
                if(domain.first[s]==PX_MAX_U32){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            }
            else if(unit)
            {
                const auto* core=s?unit->mRigidCore1:unit->mRigidCore0;
                domain.first[s]=findBody(static_cast<const PxsBodyCore*>(core));
                // A non-static endpoint may not silently become an immovable wall.
                const PxU32 flag=s?(PxcNpWorkUnitFlag::eDYNAMIC_BODY1|PxcNpWorkUnitFlag::eARTICULATION_BODY1):
                    (PxcNpWorkUnitFlag::eDYNAMIC_BODY0|PxcNpWorkUnitFlag::eARTICULATION_BODY0);
                if((unit->mFlags&flag) && domain.first[s]==PX_MAX_U32)
                {PxAtomicExchange(&mLocalDomainFailed,1);return;}
                if(domain.first[s]!=PX_MAX_U32 && mBodies[domain.first[s]].core)
                {
                    const PxReal cap=mBodies[domain.first[s]].maxContactImpulse;
                    if(cap<=0.f)return;
                    if(cap<1.e15f && mDt>0.f)minLambda=-cap/mDt;
                }
                if(facts->shapes[s].kind==PxsContactShapeGeometry::ePLANE && domain.first[s]!=PX_MAX_U32)
                {PxAtomicExchange(&mLocalDomainFailed,1);return;}
            }
        }
        const bool volume[2]={facts->deformable[0] && facts->deformable[0]->simulation.arity==4,
                              facts->deformable[1] && facts->deformable[1]->simulation.arity==4};
        // A coherent normal coordinate exists only for stationary parallel supports.
        // Enter at the actor's authored settling speed. Sweeping beyond the NP
        // skin in one step, or contact with a moving partner, invalidates it.
        AvbdIslandSoftCache* planeVolume=NULL;
        for(PxU32 s=0;s<2;++s)if(volume[s])
        {
            auto& cache=mIslandSoftCache[mBlocks[domain.first[s]].objectIndex];
            const auto& other=facts->shapes[1-s];
            if(cache.unforced)
            {
                // Reuse an acceleration estimate only on the same stationary
                // boundary. A second load changes the response subspace.
                if(other.kind!=PxsContactShapeGeometry::ePLANE || !cache.supportNormal.isZero())
                    cache.multipleSupports=true;
                if(cache.multipleSupports)
                {
                    cache.supportPair=NULL;
                    cache.carryPlaneResponse=false;
                }
                else
                {
                    const PxVec3 axis=other.shapeToWorld.q.getBasisVector0();
                    const PxReal offset=axis.dot(other.shapeToWorld.p)+domain.restDistance;
                    const PxU64 epoch=facts->deformable[s]->state->epoch;
                    cache.carryPlaneResponse=cache.supportPair==facts && cache.supportBirth==contacts.birthEpoch &&
                        epoch>cache.supportEpoch && epoch-cache.supportEpoch==1 &&
                        cache.planeAxis==axis && cache.planeOffset==offset;
                    cache.supportPair=facts;
                    cache.supportBirth=contacts.birthEpoch;
                    cache.supportEpoch=epoch;
                    cache.planeAxis=axis;
                    cache.planeOffset=offset;
                }
            }
            if(other.kind!=PxsContactShapeGeometry::ePLANE){cache.planarSupport=false;continue;}
            planeVolume=&cache;
            const PxReal band=PxMax(0.f,facts->contactDistance-domain.restDistance);
            const PxReal settlingSpeed=cache.volume->getCore().settlingThreshold;
            const PxVec3 n=other.shapeToWorld.q.getBasisVector0();
            if(cache.maximumSpeedSquared*mDt*mDt>band*band ||
                (cache.previousSupportNormal!=n && cache.maximumSpeedSquared>settlingSpeed*settlingSpeed) ||
                (!cache.supportNormal.isZero() && cache.supportNormal!=n))
                cache.planarSupport=false;
            cache.supportNormal=n;
            cache.supportFriction=PxMin(cache.supportFriction,contacts.friction);
        }
        const bool volumePair=volume[0] && volume[1] && facts->deformable[0]!=facts->deformable[1];
        const auto fixedSupport=[&](PxU32 s)
        {
            const auto kind=facts->shapes[s].kind;
            return domain.first[s]==PX_MAX_U32 && (kind==PxsContactShapeGeometry::ePLANE || kind==PxsContactShapeGeometry::eBOX);
        };
        const bool project[2]={volumePair || (volume[0] && fixedSupport(1)),volumePair || (volume[1] && fixedSupport(0))};
        if((project[0] || project[1]) && mNodalImpactVotes.empty())
            mNodalImpactVotes.resize(mBlocks.size(),PxI64(0));
        for(PxU32 i=0;i<contacts.count;++i)
        {
            domain.feature=&contacts.contacts[i];const auto& feature=*domain.feature;
            domain.rigidFrame=PX_MAX_U32;
            for(PxU32 s=0;s<2;++s)if(volume[1-s] && domain.first[s]!=PX_MAX_U32 &&
                facts->shapes[s].kind==PxsContactShapeGeometry::eBOX)
            {
                domain.volumeBoxSide=PxU8(s);
                // Only a box face owns a normal that follows its rotation.
                // An edge-edge or tet-face witness retains the shared NP axis.
                const auto axis=facts->shapes[s].shapeToWorld.q.rotateInv(feature.normal);
                if((feature.vertexMask&(1u<<(1-s))) || axis.abs().maxElement()>=1.f-4*PX_EPS_F32)
                    domain.rigidFrame=domain.first[s];
            }
            domain.recoverOverlap=(volumePair || domain.volumeBoxSide<2) && feature.separation<domain.restDistance;
            bool fixedSphereCenter=false;
            for(PxU32 s=0;s<2;++s)
                if(!facts->deformable[s] && facts->shapes[s].kind==PxsContactShapeGeometry::eSPHERE &&
                    domain.first[s]!=PX_MAX_U32)
                {
                    const auto& b=mBodies[domain.first[s]];
                    if(b.isKinematic)
                    {
                        const PxVec3 endCenter=b.pHat+b.qHat.rotate(facts->shapes[s].shapeToBody.p);
                        fixedSphereCenter=(endCenter-facts->shapes[s].shapeToWorld.p).magnitudeSquared()==0.f;
                    }
                }
            avbdPrepareNodalProjection(domain,fixedSphereCenter);
            if(volumePair && !feature.vertexMask &&
                facts->deformable[0]->state->mesh.arity==4 && facts->deformable[1]->state->mesh.arity==4 &&
                avbdPrepareTetSeparation(domain))
            {
                domain.projection=AvbdNodalContact::SeparatedTets;
                domain.motion={};
            }
            AvbdRowBuilder row={};row.bodyA=row.bodyB=PX_MAX_U32;
            row.kernelId=eAVBD_ROW_KERNEL_NODAL_CONTACT;
            row.flags=eAVBD_ROW_CONTACT|eAVBD_ROW_UNILATERAL|eAVBD_ROW_HETEROGENEOUS;
            row.supportStart=mRowSupports.size();row.scalar().n=feature.normal;
            row.scalar().c.contactOffset=-domain.restDistance;
            row.scalar().minLambda=minLambda;row.scalar().maxLambda=0;
            row.scalar().c.mu=contacts.friction;row.scalar().positionTangent=1;
            {
                PxVec3 t0, t1;
                avbdOrthonormalBasis(feature.normal, t0, t1);
                row.scalar().c.t0 = t0;
            }
            const auto append=[&](PxU32 block,PxReal weight,const PxVec3& local)
            {
                for(PxU32 k=row.supportStart;k<mRowSupports.size();++k)if(mRowSupports[k].block==block)
                {mRowSupports[k].weight+=weight;return;}
                mRowSupports.pushBack({block,weight,local});
            };
            for(PxU32 s=0;s<2;++s)
            {
                const PxReal sign=s?-1.f:1.f;
                if(facts->deformable[s])
                {
                    const auto& mesh=facts->deformable[s]->state->mesh;
                    const bool vertex=(feature.vertexMask&(1u<<s))!=0;
                    const PxU32 count=vertex?1:mesh.arity;
                    for(PxU32 v=0;v<count;++v)
                    {
                        const PxU32 id=vertex?feature.feature[s]:mesh.vertices[count*feature.feature[s]+v];
                        const auto& support=mesh.supports[id];
                        const PxReal weight=sign*(vertex?1.f:feature.weights[s][v]);
                        // All geometry supports are in the CSR, even when this
                        // witness assigns zero force. Coloring sees every read.
                        for(PxU32 k=0;k<support.count;++k)
                            append(domain.first[s]+support.nodes[k],weight*PxReal(support.weights[k]),PxVec3(0));
                    }
                }
                else if(domain.first[s]!=PX_MAX_U32)
                {
                    const auto& shape=facts->shapes[s];
                    const auto local=shape.shapeToBody.transform(shape.shapeToWorld.transformInv(feature.point[s]));
                    PxVec3 normalLocal=local;
                    if(shape.kind==PxsContactShapeGeometry::eSPHERE || shape.kind==PxsContactShapeGeometry::eCAPSULE)
                    {
                        normalLocal=shape.shapeToBody.p;
                        if(shape.kind==PxsContactShapeGeometry::eCAPSULE)
                        {
                            const PxReal x=shape.shapeToWorld.transformInv(feature.point[1-s]).x;
                            normalLocal+=shape.shapeToBody.q.getBasisVector0()*PxClamp(x,-shape.halfExtents.x,shape.halfExtents.x);
                        }
                        row.scalar().c.contactOffset+=sign*feature.normal.dot(mBodies[domain.first[s]].qStart.rotate(local-normalLocal));
                    }
                    append(domain.first[s],sign,normalLocal);
                    // Friction samples both velocities at the same DCD world
                    // point. Distinct finite-gap witnesses have different
                    // velocities even under a common rigid rotation.
                    const auto tangent=volume[1-s] ? shape.shapeToBody.transform(
                        shape.shapeToWorld.transformInv(feature.point[1-s])) : local;
                    if(s){row.bodyB=domain.first[s];row.scalar().rB=tangent;row.scalar().c.ogcRB=normalLocal;}
                    else {row.bodyA=domain.first[s];row.scalar().rA=tangent;row.scalar().c.ogcRA=normalLocal;}
                }
                else row.scalar().c.contactOffset+=sign*feature.normal.dot(feature.point[s]);
            }
            row.supportCount=PxU16(mRowSupports.size()-row.supportStart);
            row.scalar().C0=domain.rigidFrame!=PX_MAX_U32 ? feature.separation-domain.restDistance :
                avbdHeterogeneousRowC(row,mRowSupports,mBlocks,mBodies,contactGeometry());
            PxReal mobility=0,tangentMobility=0,predictedGap=row.scalar().C0;
            PxVec3 relativeTravel(0);
            PxReal maxWeight[2]={};
            domain.loadNodes[0]=domain.loadNodes[1]=PX_MAX_U32;
            for(PxU32 k=row.supportStart;k<mRowSupports.size();++k)
            {
                const auto& support=mRowSupports[k];const auto& block=mBlocks[support.block];
                PxVec3 travel;
                if(block.particle)
                {
                    const PxReal response=support.weight*support.weight*block.particle->invMass;
                    mobility+=response;
                    tangentMobility+=response;
                    travel=block.particle->pHat-block.particle->pStart;
                    if(facts->deformable[0] && facts->deformable[1] &&
                        facts->deformable[0]!=facts->deformable[1] && block.particle->invMass>0)
                    {
                        const PxU32 side=avbdNodalPairSide(domain,support.block);
                        const PxReal scale=PxAbs(support.weight)*PxSqrt(block.particle->invMass);
                        if(scale>maxWeight[side])
                        {maxWeight[side]=scale;domain.loadNodes[side]=support.block;}
                    }
                }
                else
                {
                    const auto& body=mBodies[block.objectIndex];
                    const auto arm=support.block==row.bodyA?row.scalar().rA:row.scalar().rB;
                    const auto normalArm=domain.rigidFrame!=PX_MAX_U32?arm:support.localPoint;
                    mobility+=support.weight*support.weight*avbdEndpointAxisResponse(body,feature.normal,normalArm);
                    if(contacts.friction>0)
                    {
                        tangentMobility+=.5f*support.weight*support.weight*(
                            avbdEndpointAxisResponse(body,row.scalar().c.t0,arm)+
                            avbdEndpointAxisResponse(body,row.scalar().tangent1(),arm));
                    }
                    const PxQuat rotation=body.qHat*body.qStart.getConjugate();
                    const PxVec3 spin(rotation.x,rotation.y,rotation.z);
                    const PxVec3 startArm=body.qStart.rotate(normalArm);
                    // R(delta)*a-a without subtracting two nearly equal endpoints.
                    travel=(body.pHat-body.pStart)+2.f*spin.cross(spin.cross(startArm)+rotation.w*startArm);
                }
                const PxReal normalStep=feature.normal.dot(travel);
                if(domain.rigidFrame!=PX_MAX_U32)relativeTravel+=travel*support.weight;
                else predictedGap+=support.weight*normalStep;

            }
            if(domain.rigidFrame!=PX_MAX_U32)
            {
                const auto& b=mBodies[domain.rigidFrame];
                predictedGap+=feature.normal.dot(avbdNodalMaterialVector(b.qStart,b.qHat,relativeTravel));
            }
            if(!(mobility>0)){mRowSupports.forceSize_Unsafe(row.supportStart);continue;}
            // Seed the normal from the relative inertial target and its
            // effective mass, keeping the rigid unilateral metric at r=0.
            row.scalar().rho=PxMax(AVBD_CONTACT_PENALTY_MIN,2.f/(mobility*mDt*mDt));
            // A relative tangential displacement of h*v demands an impulse
            // of -v/W. Use the trace on the tangent plane for an isotropic disk.
            row.scalar().c.rhoT0=row.scalar().c.rhoT1=tangentMobility>0 ? 1.f/(tangentMobility*mDt*mDt) : 0.f;
            const bool isSurfaceDynamicRigid = !volumePair &&
                ((facts->deformable[0] && facts->deformable[0]->simulation.arity==3 && !facts->deformable[1] &&
                  domain.first[1]!=PX_MAX_U32 && avbdBodyResponds(mBodies[domain.first[1]]) && !mBodies[domain.first[1]].artic) ||
                 (facts->deformable[1] && facts->deformable[1]->simulation.arity==3 && !facts->deformable[0] &&
                  domain.first[0]!=PX_MAX_U32 && avbdBodyResponds(mBodies[domain.first[0]]) && !mBodies[domain.first[0]].artic));
            const PxReal rawContactRadius=PxMax(0.f,facts->contactDistance-domain.restDistance);
            const PxReal baseDynamicRadius=PxMin(rawContactRadius, PxMax(0.003f*getLengthScale(), 0.3f*domain.restDistance));
            const PxReal dynamicRadius=(predictedGap < 0.f && row.scalar().C0 > baseDynamicRadius) ?
                PxMin(rawContactRadius, PxMin(row.scalar().C0, PxMax(baseDynamicRadius, -predictedGap))) :
                baseDynamicRadius;
            row.scalar().c.contactRadius=isSurfaceDynamicRigid ? dynamicRadius : rawContactRadius;
            row.scalar().c.contactStiffness=mOgc.contactStiffness;
            // Initialize the single shared dual at the inertially loaded
            // contact. For an isolated row d = dHat + h^2 W f; eliminating
            // d gives this scalar resolvent. No pose is changed here.
            // Dynamic rigid bodies contacting cloth meshes generate many simultaneous
            // triangle rows; seeding each row with the full single-contact stopping
            // impulse injects N*F_stop on frame 0 and causes super-elastic rebound.
            const PxReal inverseResponse=1.f/(mobility*mDt*mDt);
            row.scalar().lambda=isSurfaceDynamicRigid ? 0.f :
                -avbdOGCNormalResolvent(-inverseResponse*predictedGap,
                inverseResponse,row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
            row.scalar().lambda=PxMax(minLambda,row.scalar().lambda);
            if(planeVolume && planeVolume->planarSupport && predictedGap<row.scalar().C0)
            {
                // Every embedded witness sees the same normal interpolation of
                // its signed barycentric supports. Intersect their scalar ranges.
                const PxReal loadedGap=avbdOGCLoadedGap(-row.scalar().lambda,row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
                const PxReal inward=row.scalar().C0-predictedGap;
                const PxReal fraction=PxClamp((row.scalar().C0-loadedGap)/inward,0.f,1.f);
                planeVolume->supportFraction=PxMin(planeVolume->supportFraction,fraction);
            }
            if(row.scalar().c.contactRadius>0)
                row.scalar().rho=avbdOGCLoadedNormalMetric(mobility*mDt*mDt,-row.scalar().lambda,
                    row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
            // The offset potential already carries pressure at a positive
            // gap. A moving finite patch can cross its plane at another
            // corner while the GJK witness still has clearance.
            const bool finitePatch=volumePair || (project[0] && facts->shapes[1].kind==PxsContactShapeGeometry::eBOX) ||
                (project[1] && facts->shapes[0].kind==PxsContactShapeGeometry::eBOX);
            const bool loaded=finitePatch ? row.scalar().lambda<0 : predictedGap<0;
            if(loaded && (project[0] || project[1]))
                mNodalImpactRows.pushBack(mNodalContacts.size());
            domain.frictionSlot=PX_MAX_U32;
            if(contacts.friction>0)
            {
                const auto* view=facts->deformable[facts->deformable[0]?0:1];
                const PxU64 epoch=view->state->epoch;
                const PxU32 hash=PxComputeHash(facts)^PxComputeHash(feature.feature[0])^
                    PxComputeHash(feature.feature[1]+0x9e3779b9u*feature.vertexMask);
                AvbdNodalFriction next={};
                next.pair=facts;next.epoch=epoch;next.vertexMask=feature.vertexMask;
                next.birthEpoch=contacts.birthEpoch;
                next.feature[0]=feature.feature[0];next.feature[1]=feature.feature[1];
                next.normal=feature.normal;next.traction=PxVec3(0);
                PxU32 prior=PX_MAX_U32;
                for(PxU32 probe=0;probe<8 && previousCapacity;++probe)
                {
                    const PxU32 slot=(hash+probe)&(previousCapacity-1);
                    const auto& entry=mPreviousNodalFriction[slot];
                    if(!entry.pair)break;
                    if(entry.pair==facts && entry.vertexMask==feature.vertexMask &&
                        entry.feature[0]==feature.feature[0] && entry.feature[1]==feature.feature[1])
                    {prior=slot;break;}
                }
                if(prior==PX_MAX_U32)prior=mNodalFrictionOverflow.find(mPreviousNodalFriction,next);
                const bool isSurfaceContact=(facts->deformable[0] && facts->deformable[0]->simulation.arity==3) ||
                    (facts->deformable[1] && facts->deformable[1]->simulation.arity==3);
                const bool isSurfacePlane=isSurfaceContact &&
                    ((facts->deformable[0] && !facts->deformable[1] && facts->shapes[1].kind==PxsContactShapeGeometry::ePLANE) ||
                     (facts->deformable[1] && !facts->deformable[0] && facts->shapes[0].kind==PxsContactShapeGeometry::ePLANE));
                if(prior!=PX_MAX_U32 && avbdReadNodalFriction(mPreviousNodalFriction[prior],next,planeVolume!=NULL || isSurfacePlane || isSurfaceDynamicRigid,row.scalar()))
                {
                    const PxReal oldNormal=mPreviousNodalFriction[prior].normalLambda;
                    if(isSurfaceDynamicRigid && oldNormal<0.f)
                    {
                        row.scalar().lambda=PxMax(minLambda,oldNormal*(AVBD_ALPHA*AVBD_GAMMA));
                        if(row.scalar().c.contactRadius>0.f)
                            row.scalar().rho=avbdOGCLoadedNormalMetric(mobility*mDt*mDt,-row.scalar().lambda,
                                row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
                    }
                    else if(isSurfacePlane && oldNormal<0.f && row.scalar().c.contactRadius>0.f)
                    {
                        const PxReal warmN=oldNormal*AVBD_GAMMA;
                        const PxReal warmGap=PxMax(row.scalar().C0,predictedGap);
                        const PxReal warmResolved=-avbdOGCNormalResolvent(-warmN-inverseResponse*warmGap,
                            inverseResponse,row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
                        if(warmResolved<row.scalar().lambda)
                        {
                            row.scalar().lambda=warmResolved;
                            row.scalar().rho=avbdOGCLoadedNormalMetric(mobility*mDt*mDt,-row.scalar().lambda,
                                row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
                        }
                    }
                    avbdProjectCoulomb(row.scalar().lambda,contacts.friction,row.scalar().c.lambdaT0,row.scalar().c.lambdaT1);
                }
                for(PxU32 probe=0;probe<8;++probe)
                {
                    const PxU32 slot=(hash+probe)&(mNodalFrictionCapacity-1);
                    if(mNodalFriction[slot].pair)continue;
                    mNodalFriction[slot]=next;domain.frictionSlot=slot;break;
                }
                if(domain.frictionSlot==PX_MAX_U32)
                {
                    domain.frictionSlot=mNodalFriction.size();
                    mNodalFriction.pushBack(next);
                }
            }
            domain.loadWeights[0]=maxWeight[0];domain.loadWeights[1]=maxWeight[1];
            mStep.matchNodal |= maxWeight[0]>0 && maxWeight[1]>0 && row.scalar().lambda<0;
            mNodalContacts.pushBack(domain);row.geometryIndex=mNodalContacts.size();mRows.pushBack(row);
        }
    };
    const PxsContactManager* previous=NULL;
    for(const auto* cm:managers)
    {
        if(!cm){std::fprintf(stderr,"[AVBD_PARTICLE3] status=UNSUPPORTED reason=np_manager_missing\n");PxAtomicExchange(&mLocalDomainFailed,1);continue;}
        if(cm==previous)continue;
        previous=cm;const auto& unit=cm->getWorkUnit();
        if(unit.mNpIndex&PxsContactManagerBase::NEW_CONTACT_MANAGER_MASK){PxAtomicExchange(&mLocalDomainFailed,1);continue;}
        collectSource(mOutputIterator.getContactManagerOutput(unit.mNpIndex),&unit);
    }
    for(const auto* view:views)if(view->selfCollision())
    {if(view->state)collectSource(view->state->selfOutput,NULL);else PxAtomicExchange(&mLocalDomainFailed,1);}
    mPreviousNodalFriction.swap(mNodalFriction);
    mNodalFriction.clear();
    mNodalFrictionOverflow.build(mPreviousNodalFriction,previousCapacity);
    mNodalFrictionCapacity=0;
    if(frictionCount)
    {
        PxU32 capacity=8;
        while(capacity/2<frictionCount && capacity<(1u<<30))capacity*=2;
        mNodalFriction.resize(capacity);
        mNodalFrictionCapacity=capacity;
    }
    for(const auto& source:sources)pack(*source.output,source.unit);
    mNativeMaterialEnd=mRows.size();
}
