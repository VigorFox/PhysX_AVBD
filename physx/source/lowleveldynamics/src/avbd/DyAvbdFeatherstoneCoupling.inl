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

// Included inside physx::Dy (DyAvbdDynamics.cpp).
//
// Embedded Havok/Newton-style ADMM / Block-GS coupling between CPU AVBD and
// PhysX native Dy::FeatherstoneArticulation (enabled by default; set
// PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE=0 to exercise legacy RC rejection).
//
// Ownership contract:
//   - Native Featherstone owns all RC internal constraints (drives, limits,
//     armature, fixed/spatial tendons, mimic joints) and generalized-coordinate
//     integration (updateBodies -> exact zero-drift FK poses).
//   - AVBD owns rigid contacts, MC joints, deformables (cloth/softbody), and
//     cross-domain interface rows, treating each movable RC link as an
//     articulated proxy body whose 6x6 inertial metric is derived from
//     Featherstone's exact articulated impulse response matrix W_i with
//     adaptive secant conditioning and zero-double-counting ADMM targets.

namespace
{
static void avbdJacobiEigen6x6(const double A[6][6], double evals[6], double Q[6][6])
{
	double D[6][6];
	for(PxU32 r = 0; r < 6; ++r)
	{
		for(PxU32 c = 0; c < 6; ++c)
		{
			D[r][c] = 0.5 * (A[r][c] + A[c][r]);
			Q[r][c] = (r == c) ? 1.0 : 0.0;
		}
	}
	for(PxU32 sweep = 0; sweep < 32; ++sweep)
	{
		double maxOff = 0.0;
		PxU32 p = 0, q = 1;
		for(PxU32 r = 0; r < 6; ++r)
		{
			for(PxU32 c = r + 1; c < 6; ++c)
			{
				const double v = PxAbs(D[r][c]);
				if(v > maxOff) { maxOff = v; p = r; q = c; }
			}
		}
		if(maxOff <= 1.0e-14)
			break;
		const double app = D[p][p], aqq = D[q][q], apq = D[p][q];
		const double tau = (aqq - app) / (2.0 * apq);
		const double t = (tau >= 0.0) ? (1.0 / (tau + PxSqrt(1.0 + tau * tau)))
		                              : (-1.0 / (-tau + PxSqrt(1.0 + tau * tau)));
		const double cs = 1.0 / PxSqrt(1.0 + t * t);
		const double sn = t * cs;
		D[p][p] = app - t * apq;
		D[q][q] = aqq + t * apq;
		D[p][q] = D[q][p] = 0.0;
		for(PxU32 k = 0; k < 6; ++k)
		{
			if(k == p || k == q) continue;
			const double dkp = D[k][p], dkq = D[k][q];
			D[k][p] = D[p][k] = cs * dkp - sn * dkq;
			D[k][q] = D[q][k] = sn * dkp + cs * dkq;
		}
		for(PxU32 k = 0; k < 6; ++k)
		{
			const double qkp = Q[k][p], qkq = Q[k][q];
			Q[k][p] = cs * qkp - sn * qkq;
			Q[k][q] = sn * qkp + cs * qkq;
		}
	}
	for(PxU32 i = 0; i < 6; ++i)
		evals[i] = D[i][i];
}

static PX_FORCE_INLINE PxQuat avbdExpWorldQuat(const PxVec3& dth)
{
	const PxReal angle = dth.magnitude();
	if(angle <= 1.0e-8f)
	{
		PxQuat q(0.5f * dth.x, 0.5f * dth.y, 0.5f * dth.z, 1.0f);
		return q.getNormalized();
	}
	const PxReal half = 0.5f * angle;
	const PxReal s = PxSin(half) / angle;
	return PxQuat(dth.x * s, dth.y * s, dth.z * s, PxCos(half)).getNormalized();
}

static PX_FORCE_INLINE void avbdRefreshArticMetric(AvbdSolverBody& b, PxReal invDt2)
{
	AvbdArticProxy& px = *b.articProxy;
	const PxReal scaleInvH2 = px.effScale * invDt2;
	for(PxU32 i = 0; i < 21; ++i)
		px.effMassInvH2.v[i] = px.baseEffMass.v[i] * scaleInvH2;
	b.massInvH2 = (px.effMassInvH2(0, 0) + px.effMassInvH2(1, 1) + px.effMassInvH2(2, 2)) * (1.0f / 3.0f);
	b.inertiaWorldInvH2 = PxMat33(
		PxVec3(px.effMassInvH2(3, 3), px.effMassInvH2(4, 3), px.effMassInvH2(5, 3)),
		PxVec3(px.effMassInvH2(3, 4), px.effMassInvH2(4, 4), px.effMassInvH2(5, 4)),
		PxVec3(px.effMassInvH2(3, 5), px.effMassInvH2(4, 5), px.effMassInvH2(5, 5)));
	const PxReal invScale = 1.0f / PxMax(px.effScale, 1.0e-3f);
	b.invMass = px.baseInvMass * invScale;
	b.invInertia = px.baseInvInertia * invScale;
}

static PX_FORCE_INLINE void avbdReadFsVelocity(const FeatherstoneArticulation& artic, PxU32 linkIndex,
	PxVec3& linVel, PxVec3& angVel)
{
	const Cm::SpatialVectorV vfs = artic.pxcFsGetVelocity(linkIndex);
	aos::V3StoreU(vfs.linear, linVel);
	aos::V3StoreU(vfs.angular, angVel);
	if(!linVel.isFinite()) linVel = PxVec3(0.0f);
	if(!angVel.isFinite()) angVel = PxVec3(0.0f);
}
} // namespace

// A full-step solve keeps the joint coordinates fixed during the sweeps.
// Evaluate tendon stops at the predicted end length, then close mimic
// velocities after the drive has changed them. No temporal substeps.
static PX_FORCE_INLINE void avbdSolveArticulationSweep(FeatherstoneArticulation& articulation,
	PxReal dt, PxReal invDt, bool velocityIteration, PxReal bias)
{
	const auto config = ArticulationConstraintProcessingConfigCPU::getSinglePassConfig(false);
	articulation.solveInternalSpatialTendonConstraints(false, dt);
	articulation.solveInternalFixedTendonConstraints(false, dt);
	articulation.solveInternalJointConstraints(dt, dt, invDt, velocityIteration, false,
		config.mDoFrictionDrivePosLimit, config.mDoVelLimit, config.mDoStaticContactsAnd1dConstraints,
		0.0f, bias, false);
	articulation.solveInternalMimicJointConstraints(dt, invDt, velocityIteration, false, bias);
}

void AvbdDynamicsContext::prepareFeatherstoneCoupling(PxReal dt, const PxVec3& gravity)
{
	const PxU32 nbArtics = mArticulationArray.size();
	if(nbArtics == 0 || dt <= 0.0f)
		return;

	const PxReal invDt = 1.0f / dt;
	const PxReal invDt2 = invDt * invDt;
	const PxReal invLengthScale = 1.0f / PxMax(mLengthScale, 1.0e-6f);

	BiasCoefficientCollection bias;
	bias.set(false, false, 0);
	mStep.featherstoneBiasCoeff = bias.articulation;


	mFeatherstoneTreeOmega.clear(); mFeatherstoneTreeOmega.resize(nbArtics, 0.75f);
	mFeatherstoneScratch.articMap.clear();
	for(PxU32 a = 0; a < nbArtics; ++a)
		if(mArticulationArray[a])
			mFeatherstoneScratch.articMap.insert(mArticulationArray[a], a);

	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		FeatherstoneArticulation* artic = mArticulationArray[a];
		if(!artic) continue;
		FeatherstoneArticulation::computeUnconstrainedVelocities(
			artic, dt, gravity, invLengthScale, false, false);
		// Pre-solve internal constraints (drives, limits, tendons, mimic joints)
		// so AVBD iteration 0 sees the exact post-drive animated velocity target.
		const PxU32 positionIters = PxMax(4u, PxU32(artic->getIterationCounts() & 0xff));
		for(PxU32 it = 0; it < positionIters; ++it)
		{
			avbdSolveArticulationSweep(*artic, dt, invDt, false, mStep.featherstoneBiasCoeff);
		}
	}

	// Pre-size contiguous proxy table once so pointers on AvbdSolverBody stay valid all step.
	PxU32 nbMovableArticLinks = 0u;
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		const AvbdSolverBody& b = mBodies[i];
		if(!b.artic || !b.core)
			continue;
		const ArticulationData& artData = b.artic->getArticulationData();
		const bool fixBase = artData.getArticulationFlags().isSet(PxArticulationFlag::eFIX_BASE);
		if(!((fixBase && b.linkIndex == 0) || b.core->fixedBaseLink))
			++nbMovableArticLinks;
	}
	mArticProxies.resizeUninitialized(nbMovableArticLinks);
	PxU32 proxyCursor = 0u;

	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.artic || !b.core)
			continue;

		const ArticulationData& artData = b.artic->getArticulationData();
		const bool fixBase = artData.getArticulationFlags().isSet(PxArticulationFlag::eFIX_BASE);
		if((fixBase && b.linkIndex == 0) || b.core->fixedBaseLink)
		{
			b.invMass = 0.0f;
			b.invInertia = PxVec3(0.0f);
			b.isKinematic = 1;
			b.hasArticEffMass = 0;
			b.articProxy = NULL;
			b.linVel = PxVec3(0.0f);
			b.angVel = PxVec3(0.0f);
			b.outputLinVel = PxVec3(0.0f);
			b.outputAngVel = PxVec3(0.0f);
			b.pHat = b.pStart;
			b.qHat = b.qStart;
			b.p = b.pStart;
			b.q = b.qStart;
			continue;
		}

		// Probe exact 6x6 world-space articulated impulse response matrix W_i.
		double W[6][6] = {};
		for(PxU32 col = 0; col < 6; ++col)
		{
			Cm::SpatialVector imp(PxVec3(0.0f), PxVec3(0.0f));
			if(col < 3) imp.linear[col] = 1.0f;
			else imp.angular[col - 3] = 1.0f;
			Cm::SpatialVector dv(PxVec3(0.0f), PxVec3(0.0f));
			b.artic->getImpulseResponse(b.linkIndex, imp, dv);
			W[0][col] = double(dv.linear.x);
			W[1][col] = double(dv.linear.y);
			W[2][col] = double(dv.linear.z);
			W[3][col] = double(dv.angular.x);
			W[4][col] = double(dv.angular.y);
			W[5][col] = double(dv.angular.z);
		}
		for(PxU32 r = 0; r < 6; ++r)
		{
			for(PxU32 c = r + 1; c < 6; ++c)
			{
				const double sym = 0.5 * (W[r][c] + W[c][r]);
				W[r][c] = W[c][r] = sym;
			}
		}

		// Exact 6x6 symmetric eigendecomposition W_exact = Q * diag(evals) * Q^T.
		// Using the exact eigenvectors of W_exact guarantees:
		//   1) M_mov = W_exact^+ (exact Moore-Penrose pseudoinverse on range(W_exact),
		//      identically zero on all locked DOFs null(W_exact)).
		//   2) M_0 shares the exact same eigenvectors as W_exact, keeping locked DOFs
		//      1000x stiffer than movable DOFs without contaminating movable modes.
		double evals[6] = {};
		double Q[6][6] = {};
		avbdJacobiEigen6x6(W, evals, Q);
		double maxEval = 0.0;
		for(PxU32 d = 0; d < 6; ++d)
			maxEval = PxMax(maxEval, evals[d]);

		if(maxEval <= 1.0e-10)
		{
			// Zero spatial mobility (e.g. eFIX link rigidly welded to a fixed base):
			// no external impulse can accelerate this link, so treat it as immovable
			// (infinite effective mass) rather than falling back to its raw link mass.
			avbdReadFsVelocity(*b.artic, b.linkIndex, b.linVel, b.angVel);
			b.outputLinVel = b.linVel;
			b.outputAngVel = b.angVel;
			b.invMass = 0.0f;
			b.invInertia = PxVec3(0.0f);
			b.isKinematic = 1;
			b.hasArticEffMass = 0;
			b.articProxy = NULL;
			const PxVec3 fsPos = b.pStart + b.linVel * dt;
			const PxQuat fsRot = (avbdExpWorldQuat(b.angVel * dt) * b.qStart).getNormalized();
			b.pHat = fsPos;
			b.qHat = fsRot;
			b.p = fsPos;
			b.q = fsRot;
			continue;
		}

		const double movableTol = PxMax(maxEval * 1.0e-4, 1.0e-10);
		const double lockedEps = PxMax(maxEval * 1.0e-3, 1.0e-8);

		double Wreg[6][6] = {};
		double M0[6][6] = {};
		double Mmov[6][6] = {};
		for(PxU32 k = 0; k < 6; ++k)
		{
			const bool movable = (evals[k] > movableTol);
			const double lamReg = movable ? evals[k] : lockedEps;
			const double invLam0 = 1.0 / lamReg;
			const double invLamMov = movable ? (1.0 / evals[k]) : 0.0;
			for(PxU32 r = 0; r < 6; ++r)
			{
				for(PxU32 c = 0; c < 6; ++c)
				{
					const double qrk = Q[r][k] * Q[c][k];
					Wreg[r][c] += lamReg * qrk;
					M0[r][c] += invLam0 * qrk;
					Mmov[r][c] += invLamMov * qrk;
				}
			}
		}

		AvbdArticProxy& px = mArticProxies[proxyCursor++];
		b.articProxy = &px;
		for(PxU32 r = 0; r < 6; ++r)
		{
			for(PxU32 c = r; c < 6; ++c)
			{
				px.baseEffMass.at(r, c) = PxReal(M0[r][c]);
				px.movEffMass.at(r, c) = PxReal(Mmov[r][c]);
			}
		}

		// Update scalar mobility proxies so AVBD's contact/joint penalty floor
		// matches the articulated effective mobility.
		px.baseInvMass = PxReal(PxMax(PxMax(Wreg[0][0], PxMax(Wreg[1][1], Wreg[2][2])), lockedEps));
		const PxVec3 basis[3] = {
			b.qStart.getBasisVector0(),
			b.qStart.getBasisVector1(),
			b.qStart.getBasisVector2()
		};
		PxVec3 localInvI(0.0f);
		for(PxU32 a = 0; a < 3; ++a)
		{
			double resp = 0.0;
			for(PxU32 r = 0; r < 3; ++r)
				for(PxU32 c = 0; c < 3; ++c)
					resp += double(basis[a][r]) * Wreg[r + 3][c + 3] * double(basis[a][c]);
			localInvI[a] = PxReal(PxMax(resp, lockedEps));
		}
		px.baseInvInertia = localInvI;
		b.invMass = px.baseInvMass;
		b.invInertia = px.baseInvInertia;
		b.isKinematic = 0;
		b.hasArticEffMass = 1;
		px.effScale = 1.0f;
		avbdRefreshArticMetric(b, invDt2);

		avbdReadFsVelocity(*b.artic, b.linkIndex, b.linVel, b.angVel);
		b.outputLinVel = b.linVel;
		b.outputAngVel = b.angVel;
		px.fsPos = b.pStart + b.linVel * dt;
		px.fsRot = (avbdExpWorldQuat(b.angVel * dt) * b.qStart).getNormalized();
		b.pHat = px.fsPos;
		b.qHat = px.fsRot;
		b.p = b.pStart;
		b.q = b.qStart;
		px.impLin = PxVec3(0.0f);
		px.impAng = PxVec3(0.0f);
		PxMemZero(px.forceBias, sizeof(px.forceBias));
	}

	// Build compact per-articulation CSR index of movable proxy bodies so
	// stepFeatherstoneCoupling avoids scanning mBodies or hashing per iteration.
	AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	sc.articBodyOffsets.resize(nbArtics + 1u);
	PxMemZero(sc.articBodyOffsets.begin(), (nbArtics + 1u) * sizeof(PxU32));
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		const AvbdSolverBody& b = mBodies[i];
		if(!b.hasArticEffMass || !b.artic)
			continue;
		const PxU32 aIdx = findFeatherstoneArticIndex(b.artic);
		if(aIdx < nbArtics)
			sc.articBodyOffsets[aIdx + 1u]++;
	}
	for(PxU32 a = 0; a < nbArtics; ++a)
		sc.articBodyOffsets[a + 1u] += sc.articBodyOffsets[a];
	sc.articBodyIndices.resizeUninitialized(sc.articBodyOffsets[nbArtics]);
	PxArray<PxU32> writeCur(nbArtics);
	for(PxU32 a = 0; a < nbArtics; ++a)
		writeCur[a] = sc.articBodyOffsets[a];
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		const AvbdSolverBody& b = mBodies[i];
		if(!b.hasArticEffMass || !b.artic)
			continue;
		const PxU32 aIdx = findFeatherstoneArticIndex(b.artic);
		if(aIdx < nbArtics)
			sc.articBodyIndices[writeCur[aIdx]++] = i;
	}
}

void AvbdDynamicsContext::prepareFeatherstoneSelfLoops(PxReal dt)
{
	mFeatherstoneSelfLoopRows.clear();
	if(mFeatherstoneSelfLoopSources.empty() || dt <= 0.0f)
		return;

	const PxReal invDt = 1.0f / dt;
	Px1DConstraint rows1d[MAX_CONSTRAINT_ROWS];

	for(PxU32 si = 0; si < mFeatherstoneSelfLoopSources.size(); ++si)
	{
		const AvbdFeatherstoneSelfLoopSource& sl = mFeatherstoneSelfLoopSources[si];
		const Constraint& c = *sl.constraint;
		if(!c.solverPrep || sl.bodyA >= mBodies.size() || sl.bodyB >= mBodies.size())
			continue;
		const AvbdSolverBody& bA = mBodies[sl.bodyA];
		const AvbdSolverBody& bB = mBodies[sl.bodyB];
		FeatherstoneArticulation* artic = bA.artic;
		if(!artic || artic != bB.artic)
			continue;

		PxMemZero(rows1d, sizeof(rows1d));
		for(PxU32 r = 0; r < MAX_CONSTRAINT_ROWS; ++r)
		{
			rows1d[r].minImpulse = -PX_MAX_F32;
			rows1d[r].maxImpulse = PX_MAX_F32;
		}
		PxConstraintInvMassScale massScale(1.0f, 1.0f, 1.0f, 1.0f);
		PxVec3p bodyAWorldOffset(0.0f), cAtW(0.0f), cBtW(0.0f);
		const PxTransform poseA(bA.pStart, bA.qStart);
		const PxTransform poseB(bB.pStart, bB.qStart);
		const bool extended = (c.flags & PxConstraintFlag::eENABLE_EXTENDED_LIMITS) != 0;
		const PxU32 nbRows = (*c.solverPrep)(rows1d, bodyAWorldOffset, MAX_CONSTRAINT_ROWS,
			massScale, c.constantBlock, poseA, poseB, extended, cAtW, cBtW);

		const bool driveLimitsAreForces = (c.flags & PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES) != 0;
		for(PxU32 r = 0; r < nbRows; ++r)
		{
			const Px1DConstraint& r1 = rows1d[r];
			const Cm::SpatialVector impA(r1.linear0, r1.angular0);
			const Cm::SpatialVector impB(-r1.linear1, -r1.angular1);
			Cm::SpatialVector dvA(PxVec3(0.0f), PxVec3(0.0f));
			Cm::SpatialVector dvB(PxVec3(0.0f), PxVec3(0.0f));
			artic->getImpulseSelfResponse(bA.linkIndex, bB.linkIndex, impA, impB, dvA, dvB);
			const PxReal unitResp =
				r1.linear0.dot(dvA.linear) + r1.angular0.dot(dvA.angular) -
				r1.linear1.dot(dvB.linear) - r1.angular1.dot(dvB.angular);
			const ArticulationData& slData = artic->getArticulationData();
			const PxReal cfm = PxMax(PxMax(slData.getLink(bA.linkIndex).cfm, slData.getLink(bB.linkIndex).cfm), 1.0e-6f);
			if(!(unitResp > 1.0e-6f))
				continue;

			AvbdFeatherstoneSelfLoopRow row;
			row.artic = artic;
			row.linkA = bA.linkIndex;
			row.linkB = bB.linkIndex;
			row.linA = r1.linear0;
			row.angA = r1.angular0;
			row.linB = r1.linear1;
			row.angB = r1.angular1;
			row.geometricError = r1.geometricError;
			row.velocityTarget = r1.velocityTarget;
			row.appliedImpulse = 0.0f;
			row.sourceIndex = si;
			row.isSpring = PxU8((r1.flags & Px1DConstraintFlag::eSPRING) != 0);
			row.isAccelSpring = PxU8((r1.flags & Px1DConstraintFlag::eACCELERATION_SPRING) != 0);
			row.outputForce = PxU8((r1.flags & Px1DConstraintFlag::eOUTPUT_FORCE) != 0);
			row.springStiffness = row.isSpring ? PxMax(r1.mods.spring.stiffness, 0.0f) : 0.0f;
			row.springDamping = row.isSpring ? PxMax(r1.mods.spring.damping, 0.0f) : 0.0f;

			const bool scaleLimits = (!row.isSpring || driveLimitsAreForces);
			const PxReal limScale = scaleLimits ? dt : 1.0f;
			row.minImpulse = (r1.minImpulse <= -0.5f * PX_MAX_F32) ? -PX_MAX_F32 : (r1.minImpulse * limScale);
			row.maxImpulse = (r1.maxImpulse >= 0.5f * PX_MAX_F32) ? PX_MAX_F32 : (r1.maxImpulse * limScale);
			if(row.isSpring)
			{
				const PxReal kEff = row.isAccelSpring ? (row.springStiffness / unitResp) : row.springStiffness;
				const PxReal dEff = row.isAccelSpring ? (row.springDamping / unitResp) : row.springDamping;
				const PxReal denom = dt * (dt * kEff + dEff);
				const PxReal softCfm = (denom > 1.0e-12f) ? (1.0f / denom) : 1.0e12f;
				row.recipResponse = (denom > 1.0e-12f) ? (1.0f / (unitResp + softCfm)) : 0.0f;
			}
			else
			{
				row.recipResponse = 1.0f / (unitResp + cfm);
			}
			mFeatherstoneSelfLoopRows.pushBack(row);
		}
	}

	if(mFeatherstoneSelfLoopRows.empty())
		return;

	for(PxU32 sw = 0; sw < 8; ++sw)
	{
		for(PxU32 a = 0; a < mArticulationArray.size(); ++a)
		{
			if(mArticulationArray[a])
				avbdSolveArticulationSweep(*mArticulationArray[a], dt, invDt, false, mStep.featherstoneBiasCoeff);
		}
		solveFeatherstoneSelfLoops(dt, invDt, false);
	}

	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.hasArticEffMass || !b.artic || !b.articProxy)
			continue;
		AvbdArticProxy& px = *b.articProxy;
		avbdReadFsVelocity(*b.artic, b.linkIndex, b.linVel, b.angVel);
		b.outputLinVel = b.linVel;
		b.outputAngVel = b.angVel;
		px.fsPos = b.pStart + b.linVel * dt;
		px.fsRot = (avbdExpWorldQuat(b.angVel * dt) * b.qStart).getNormalized();
		b.pHat = px.fsPos;
		b.qHat = px.fsRot;
		b.p = b.pStart;
		b.q = b.qStart;
	}
}

void AvbdDynamicsContext::extractFeatherstoneSelfContacts(PxReal dt)
{
	mFeatherstoneSelfContactRows.clear();
	if(!mStep.featherstoneCoupling || dt <= 0.0f)
		return;

	for(PxU32 ri = 0; ri < mRows.size(); ++ri)
	{
		AvbdRowRef row = mRows[ri];
		if(row.header().flags & eAVBD_ROW_INACTIVE)
			continue;
		if(!(row.header().flags & eAVBD_ROW_CONTACT))
			continue;
		const PxU32 bodyA = row.header().bodyA;
		const PxU32 bodyB = row.header().bodyB;
		if(bodyA >= mBodies.size() || bodyB >= mBodies.size())
			continue;
		const AvbdSolverBody& bA = mBodies[bodyA];
		const AvbdSolverBody& bB = mBodies[bodyB];
		FeatherstoneArticulation* artic = bA.artic;
		if(!artic || artic != bB.artic || bA.linkIndex == bB.linkIndex)
			continue;

		const PxVec3 n = row.scalar().n;
		const PxVec3 t0 = row.scalar().c.t0.vec();
		const PxVec3 t1 = row.scalar().tangent1();
		const PxVec3 rAw = bA.qStart.rotate(row.scalar().rA);
		const PxVec3 rBw = bB.qStart.rotate(row.scalar().rB);
		const PxVec3 raXn = rAw.cross(n);
		const PxVec3 rbXn = rBw.cross(n);
		const PxVec3 raXt0 = rAw.cross(t0);
		const PxVec3 rbXt0 = rBw.cross(t0);
		const PxVec3 raXt1 = rAw.cross(t1);
		const PxVec3 rbXt1 = rBw.cross(t1);

		const ArticulationData& scData = artic->getArticulationData();
		const PxReal cfm = PxMax(PxMax(scData.getLink(bA.linkIndex).cfm, scData.getLink(bB.linkIndex).cfm), 1.0e-6f);
		auto selfResp = [&](const PxVec3& lin, const PxVec3& angA, const PxVec3& angB) -> PxReal
		{
			Cm::SpatialVector dvA(PxVec3(0.0f), PxVec3(0.0f));
			Cm::SpatialVector dvB(PxVec3(0.0f), PxVec3(0.0f));
			artic->getImpulseSelfResponse(bA.linkIndex, bB.linkIndex,
				Cm::SpatialVector(lin, angA), Cm::SpatialVector(-lin, -angB), dvA, dvB);
			const PxReal r = lin.dot(dvA.linear) + angA.dot(dvA.angular) - lin.dot(dvB.linear) - angB.dot(dvB.angular);
			return (r > 1.0e-6f) ? (1.0f / (r + cfm)) : 0.0f;
		};

		AvbdFeatherstoneSelfContactRow sc;
		sc.artic = artic;
		sc.linkA = bA.linkIndex;
		sc.linkB = bB.linkIndex;
		sc.n = n;
		sc.t0 = t0;
		sc.t1 = t1;
		sc.raXn = raXn;
		sc.rbXn = rbXn;
		sc.raXt0 = raXt0;
		sc.rbXt0 = rbXt0;
		sc.raXt1 = raXt1;
		sc.rbXt1 = rbXt1;
		sc.gap = row.scalar().C0;
		sc.mu = row.scalar().c.mu;
		sc.recipRespN = selfResp(n, raXn, rbXn);
		sc.recipRespT0 = (sc.mu > 0.0f) ? selfResp(t0, raXt0, rbXt0) : 0.0f;
		sc.recipRespT1 = (sc.mu > 0.0f) ? selfResp(t1, raXt1, rbXt1) : 0.0f;
		sc.impN = 0.0f;
		sc.impT0 = 0.0f;
		sc.impT1 = 0.0f;
		mFeatherstoneSelfContactRows.pushBack(sc);

		// Retire from decoupled diagonal AVBD row table while preserving mContactWarm indices.
		row.header().flags = PxU8(row.header().flags | eAVBD_ROW_INACTIVE);
	}
}

void AvbdDynamicsContext::solveFeatherstoneSelfLoops(PxReal dt, PxReal invDt, bool velocityIter)
{
	if(mFeatherstoneSelfLoopRows.empty() && mFeatherstoneSelfContactRows.empty())
		return;
	const PxReal erp = mStep.featherstoneBiasCoeff;
	for(PxU32 ri = 0; ri < mFeatherstoneSelfLoopRows.size(); ++ri)
	{
		AvbdFeatherstoneSelfLoopRow& row = mFeatherstoneSelfLoopRows[ri];
		if(row.recipResponse <= 0.0f)
			continue;
		PxVec3 vLinA, vAngA, vLinB, vAngB;
		avbdReadFsVelocity(*row.artic, row.linkA, vLinA, vAngA);
		avbdReadFsVelocity(*row.artic, row.linkB, vLinB, vAngB);

		const PxReal vn =
			row.linA.dot(vLinA) + row.angA.dot(vAngA) -
			row.linB.dot(vLinB) - row.angB.dot(vAngB);

		PxReal targetVel = row.velocityTarget;
		if(!velocityIter)
		{
			if(row.isSpring)
			{
				const PxReal denom = dt * row.springStiffness + row.springDamping;
				const PxReal posWeight = (denom > 1.0e-12f) ? (row.springStiffness / denom) : 0.0f;
				const PxReal velWeight = (denom > 1.0e-12f) ? (row.springDamping / denom) : 0.0f;
				targetVel = row.velocityTarget * velWeight - row.geometricError * posWeight;
			}
			else
			{
				targetVel -= row.geometricError * erp * invDt;
			}
		}

		const PxReal rawDelta = (targetVel - vn) * row.recipResponse;
		const PxReal newImp = PxClamp(row.appliedImpulse + rawDelta, row.minImpulse, row.maxImpulse);
		const PxReal dJ = newImp - row.appliedImpulse;
		row.appliedImpulse = newImp;
		if(PxAbs(dJ) > 1.0e-12f)
		{
			row.artic->pxcFsApplyImpulses(
				row.linkA, aos::V3LoadU(row.linA * dJ), aos::V3LoadU(row.angA * dJ), NULL,
				row.linkB, aos::V3LoadU(-row.linB * dJ), aos::V3LoadU(-row.angB * dJ), NULL);
		}
	}

	const PxReal maxDepenVel = 2.0f * PxMax(mLengthScale, 0.1f);
	for(PxU32 ci = 0; ci < mFeatherstoneSelfContactRows.size(); ++ci)
	{
		AvbdFeatherstoneSelfContactRow& sc = mFeatherstoneSelfContactRows[ci];
		if(sc.recipRespN <= 0.0f)
			continue;
		PxVec3 vLinA, vAngA, vLinB, vAngB;
		avbdReadFsVelocity(*sc.artic, sc.linkA, vLinA, vAngA);
		avbdReadFsVelocity(*sc.artic, sc.linkB, vLinB, vAngB);

		const PxReal vn = sc.n.dot(vLinA) + sc.raXn.dot(vAngA) - sc.n.dot(vLinB) - sc.rbXn.dot(vAngB);
		PxReal targetVn = 0.0f;
		if(sc.gap < 0.0f)
			targetVn = velocityIter ? 0.0f : PxMin(-sc.gap * erp * invDt, maxDepenVel);
		else
			targetVn = -sc.gap * invDt;

		const PxReal newImpN = PxMax(0.0f, sc.impN + (targetVn - vn) * sc.recipRespN);
		const PxReal dJn = newImpN - sc.impN;
		sc.impN = newImpN;
		if(PxAbs(dJn) > 1.0e-12f)
		{
			sc.artic->pxcFsApplyImpulses(
				sc.linkA, aos::V3LoadU(sc.n * dJn), aos::V3LoadU(sc.raXn * dJn), NULL,
				sc.linkB, aos::V3LoadU(-sc.n * dJn), aos::V3LoadU(-sc.rbXn * dJn), NULL);
		}

		if(sc.mu > 0.0f && sc.impN > 0.0f)
		{
			const PxReal maxFric = sc.mu * sc.impN;
			avbdReadFsVelocity(*sc.artic, sc.linkA, vLinA, vAngA);
			avbdReadFsVelocity(*sc.artic, sc.linkB, vLinB, vAngB);
			if(sc.recipRespT0 > 0.0f)
			{
				const PxReal vt0 = sc.t0.dot(vLinA) + sc.raXt0.dot(vAngA) - sc.t0.dot(vLinB) - sc.rbXt0.dot(vAngB);
				const PxReal newT0 = PxClamp(sc.impT0 - vt0 * sc.recipRespT0, -maxFric, maxFric);
				const PxReal dJt0 = newT0 - sc.impT0;
				sc.impT0 = newT0;
				if(PxAbs(dJt0) > 1.0e-12f)
				{
					sc.artic->pxcFsApplyImpulses(
						sc.linkA, aos::V3LoadU(sc.t0 * dJt0), aos::V3LoadU(sc.raXt0 * dJt0), NULL,
						sc.linkB, aos::V3LoadU(-sc.t0 * dJt0), aos::V3LoadU(-sc.rbXt0 * dJt0), NULL);
				}
			}
			if(sc.recipRespT1 > 0.0f)
			{
				avbdReadFsVelocity(*sc.artic, sc.linkA, vLinA, vAngA);
				avbdReadFsVelocity(*sc.artic, sc.linkB, vLinB, vAngB);
				const PxReal vt1 = sc.t1.dot(vLinA) + sc.raXt1.dot(vAngA) - sc.t1.dot(vLinB) - sc.rbXt1.dot(vAngB);
				const PxReal newT1 = PxClamp(sc.impT1 - vt1 * sc.recipRespT1, -maxFric, maxFric);
				const PxReal dJt1 = newT1 - sc.impT1;
				sc.impT1 = newT1;
				if(PxAbs(dJt1) > 1.0e-12f)
				{
					sc.artic->pxcFsApplyImpulses(
						sc.linkA, aos::V3LoadU(sc.t1 * dJt1), aos::V3LoadU(sc.raXt1 * dJt1), NULL,
						sc.linkB, aos::V3LoadU(-sc.t1 * dJt1), aos::V3LoadU(-sc.rbXt1 * dJt1), NULL);
				}
			}
		}
	}
}

PxU32 AvbdDynamicsContext::findFeatherstoneArticIndex(const FeatherstoneArticulation* artic) const
{
	if(!artic)
		return PX_MAX_U32;
	const PxHashMap<const FeatherstoneArticulation*, PxU32>::Entry* entry =
		mFeatherstoneScratch.articMap.find(artic);
	return entry ? entry->second : PX_MAX_U32;
}

bool AvbdDynamicsContext::gatherAndApplyFeatherstoneLinkImpulses(PxReal invDt, PxU32 nbArtics, bool& outAnyApplied)
{
	outAnyApplied = false;
	AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	sc.records.forceSize_Unsafe(0);
	if(sc.records.capacity() < mBodies.size())
		sc.records.reserve(mBodies.size());
	sc.articApplied.resize(nbArtics);
	sc.articHasSelf.resize(nbArtics);
	sc.articResync.resize(nbArtics);
	PxMemZero(sc.articApplied.begin(), nbArtics * sizeof(PxU8));
	PxMemZero(sc.articHasSelf.begin(), nbArtics * sizeof(PxU8));
	PxMemZero(sc.articResync.begin(), nbArtics * sizeof(PxU8));

	for(PxU32 ri = 0; ri < mFeatherstoneSelfLoopRows.size(); ++ri)
	{
		const FeatherstoneArticulation* artic = mFeatherstoneSelfLoopRows[ri].artic;
		if(!artic) continue;
		const PxU32 aIdx = findFeatherstoneArticIndex(artic);
		if(aIdx >= nbArtics)
		{
			PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
				"AVBD Featherstone coupling: self-loop references unknown articulation.");
			PxAtomicExchange(&mLocalDomainFailed, 1);
			return false;
		}
		sc.articHasSelf[aIdx] = 1u;
	}
	for(PxU32 ri = 0; ri < mFeatherstoneSelfContactRows.size(); ++ri)
	{
		const FeatherstoneArticulation* artic = mFeatherstoneSelfContactRows[ri].artic;
		if(!artic) continue;
		const PxU32 aIdx = findFeatherstoneArticIndex(artic);
		if(aIdx >= nbArtics)
		{
			PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
				"AVBD Featherstone coupling: self-contact references unknown articulation.");
			PxAtomicExchange(&mLocalDomainFailed, 1);
			return false;
		}
		sc.articHasSelf[aIdx] = 1u;
	}

	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.hasArticEffMass || !b.artic)
			continue;

		const PxU32 aIdx = findFeatherstoneArticIndex(b.artic);
		if(aIdx >= nbArtics)
		{
			PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
				"AVBD Featherstone coupling: proxy link references unknown articulation.");
			PxAtomicExchange(&mLocalDomainFailed, 1);
			return false;
		}
		if(mStep.particlesRetired && aIdx < mRetiredArticMask.size() && mRetiredArticMask[aIdx])
			continue;
		const PxReal omega = mFeatherstoneTreeOmega[aIdx];
		AvbdArticProxy& px = *b.articProxy;

		const PxVec3 dp = b.p - px.fsPos;
		const PxVec3 dth = avbdQuatLogWorld(px.fsRot, b.q);
		const PxReal dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

		PxReal dJ[6] = {};
		const PxReal coeff = omega * px.effScale * invDt;
		for(PxU32 r = 0; r < 6; ++r)
		{
			double sum = 0.0;
			for(PxU32 c = 0; c < 6; ++c)
				sum += double(px.movEffMass(r, c)) * double(dx[c]);
			dJ[r] = PxReal(sum * double(coeff));
		}

		const PxVec3 dJLin(dJ[0], dJ[1], dJ[2]);
		const PxVec3 dJAng(dJ[3], dJ[4], dJ[5]);
		const bool finite = dJLin.isFinite() && dJAng.isFinite();
		const bool nonZero = finite && (dJLin.magnitudeSquared() + dJAng.magnitudeSquared() > 1.0e-18f);

		AvbdFeatherstoneLinkRecord rec;
		rec.bodyIndex = i;
		rec.articIndex = aIdx;
		rec.prevFsPos = px.fsPos;
		rec.prevFsRot = px.fsRot;
		rec.reqDp = dp;
		rec.reqDth = dth;
		rec.dJLin = nonZero ? dJLin : PxVec3(0.0f);
		rec.dJAng = nonZero ? dJAng : PxVec3(0.0f);
		rec.reqWork = 0.0;
		rec.actWork = 0.0;
		rec.reqGeomSq = 0.0;
		rec.actGeomSq = 0.0;
		rec.applied = nonZero;
		sc.records.pushBack(rec);

		if(nonZero)
		{
			px.impLin += dJLin;
			px.impAng += dJAng;
			b.artic->pxcFsApplyImpulse(
				b.linkIndex,
				aos::V3LoadU(dJLin),
				aos::V3LoadU(dJAng));
			outAnyApplied = true;
			sc.articApplied[aIdx] = 1u;
		}
	}
	return true;
}

void AvbdDynamicsContext::solveFeatherstoneInternalAndSelfSweeps(
	PxReal dt, PxReal invDt, PxU32 nbArtics, const PxU8* activeMask, bool useAppliedMask)
{
	const PxU8* hasSelf = mFeatherstoneScratch.articHasSelf.begin();
	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		const bool runTree = useAppliedMask ? (activeMask[a] != 0u || hasSelf[a] != 0u) : (activeMask[a] != 0u);
		if(!runTree) continue;
		FeatherstoneArticulation* artic = mArticulationArray[a];
		if(!artic) continue;
		for(PxU32 it = 0; it < 2; ++it)
		{
			avbdSolveArticulationSweep(*artic, dt, invDt, false, mStep.featherstoneBiasCoeff);
		}
	}
	if(!mFeatherstoneSelfLoopRows.empty() || !mFeatherstoneSelfContactRows.empty())
	{
		for(PxU32 it = 0; it < 2; ++it)
			solveFeatherstoneSelfLoops(dt, invDt, false);
	}
}

void AvbdDynamicsContext::evaluateAndAdaptFeatherstoneTrees(
	PxReal dt, PxU32 nbArtics, bool& outNeedResync, bool& outAnyScaleBoosted)
{
	// Adaptive secant conditioning + tree-wide Rayleigh line-search rollback:
	//   - Evaluates exact coupled Featherstone work dJ^T W_tree dJ * dt across
	//     all simultaneously active links of each articulation so closed-loop
	//     multi-link trees (e.g. 18-link 8-loop scissor lift) strictly contract
	//     under uniform pullback without cross-link feedback.
	//   - Preserves exact per-link secant adaptation when only 1 link is active.
	AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	sc.treeStats.resize(nbArtics);
	PxMemZero(sc.treeStats.begin(), nbArtics * sizeof(AvbdFeatherstoneTreeStats));

	outNeedResync = false;
	outAnyScaleBoosted = false;
	const PxReal lenScaleSq = PxMax(mLengthScale * mLengthScale, 1.0e-4f);
	for(PxU32 ri = 0; ri < sc.records.size(); ++ri)
	{
		AvbdFeatherstoneLinkRecord& rec = sc.records[ri];
		if(!rec.applied) continue;
		AvbdSolverBody& b = mBodies[rec.bodyIndex];

		PxVec3 vLin, vAng;
		avbdReadFsVelocity(*b.artic, b.linkIndex, vLin, vAng);
		const PxVec3 newFsPos = b.pStart + vLin * dt;
		const PxQuat newFsRot = (avbdExpWorldQuat(vAng * dt) * b.qStart).getNormalized();
		const PxVec3 actDp = newFsPos - rec.prevFsPos;
		const PxVec3 actDth = avbdQuatLogWorld(rec.prevFsRot, newFsRot);

		const double dj[6] = { rec.dJLin.x, rec.dJLin.y, rec.dJLin.z, rec.dJAng.x, rec.dJAng.y, rec.dJAng.z };
		const double req[6] = { rec.reqDp.x, rec.reqDp.y, rec.reqDp.z, rec.reqDth.x, rec.reqDth.y, rec.reqDth.z };
		const double act[6] = { actDp.x, actDp.y, actDp.z, actDth.x, actDth.y, actDth.z };
		// Exact identity: dJ = omega * scale * invDt * M_mov * dx and W * M_mov = P_mov,
		// so (dJ^T W dJ * dt) / scale == omega * (dJ . dx) without a 6x6 W matvec.
		const double treeOmega = double(mFeatherstoneTreeOmega[rec.articIndex]);
		double reqWork = 0.0;
		double actWork = 0.0;
		for(PxU32 r = 0; r < 6; ++r)
		{
			reqWork += dj[r] * req[r];
			actWork += dj[r] * act[r];
		}
		rec.reqWork = treeOmega * reqWork;
		rec.actWork = actWork;
		rec.reqGeomSq = double(rec.reqDp.magnitudeSquared()) + double(rec.reqDth.magnitudeSquared()) * double(lenScaleSq);
		rec.actGeomSq = double(actDp.magnitudeSquared()) + double(actDth.magnitudeSquared()) * double(lenScaleSq);

		AvbdFeatherstoneTreeStats& ts = sc.treeStats[rec.articIndex];
		ts.activeCount += 1u;
		ts.reqWork += rec.reqWork;
		ts.actWork += rec.actWork;
		ts.reqGeomSq += rec.reqGeomSq;
		ts.actGeomSq += rec.actGeomSq;
	}

	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		const AvbdFeatherstoneTreeStats& ts = sc.treeStats[a];
		if(ts.activeCount == 0u)
			continue;

		const bool multiLink = (ts.activeCount > 1u);
		const double treeRatio = (ts.reqWork > 1.0e-12) ? (ts.actWork / ts.reqWork) : 0.0;
		const bool treeGeomOvershoot = (ts.reqGeomSq > 1.0e-12) && (ts.actGeomSq > 2.25 * ts.reqGeomSq);
		const bool treeOvershoot = (ts.reqWork > 1.0e-12 && treeRatio > 1.25) || treeGeomOvershoot;

		if(multiLink)
		{
			if(treeOvershoot)
			{
				const double geomRatio = treeGeomOvershoot ? PxSqrt(ts.actGeomSq / PxMax(ts.reqGeomSq, 1.0e-12)) : 1.0;
				const double effectiveRatio = PxMax(treeRatio, geomRatio);
				const PxReal keep = PxClamp(PxReal(0.80 / PxMax(effectiveRatio, 1.25)), 0.005f, 0.80f);
				const PxReal beta = 1.0f - keep;
				for(PxU32 ri = 0; ri < sc.records.size(); ++ri)
				{
					const AvbdFeatherstoneLinkRecord& rec = sc.records[ri];
					if(!rec.applied || rec.articIndex != a) continue;
					AvbdSolverBody& b = mBodies[rec.bodyIndex];
					AvbdArticProxy& px = *b.articProxy;
					const PxVec3 undoLin = -rec.dJLin * beta;
					const PxVec3 undoAng = -rec.dJAng * beta;
					px.impLin += undoLin;
					px.impAng += undoAng;
					b.artic->pxcFsApplyImpulse(
						b.linkIndex,
						aos::V3LoadU(undoLin),
						aos::V3LoadU(undoAng));
					if(px.effScale > 1.0f)
						px.effScale = PxMax(1.0f, px.effScale * keep);
				}
				mFeatherstoneTreeOmega[a] = PxClamp(mFeatherstoneTreeOmega[a] * keep, 0.02f, 0.75f);
				outNeedResync = true;
				sc.articResync[a] = 1u;
			}
			else
			{
				if(ts.reqWork > 1.0e-12 && treeRatio > 0.0 && treeRatio < 0.75)
					mFeatherstoneTreeOmega[a] = PxMin(0.75f, mFeatherstoneTreeOmega[a] * 1.10f);
				// Only boost individual link effective stiffness if the whole tree
				// is stiffly resisted (e.g. drive/limit resistance), never due to
				// cross-link opposition inside a closed loop.
				if(ts.reqWork > 1.0e-12 && treeRatio > 0.0 && treeRatio < 0.45)
				{
					for(PxU32 ri = 0; ri < sc.records.size(); ++ri)
					{
						const AvbdFeatherstoneLinkRecord& rec = sc.records[ri];
						if(!rec.applied || rec.articIndex != a || rec.reqWork <= 1.0e-12) continue;
						const double linkRatio = rec.actWork / rec.reqWork;
						if(linkRatio > 0.0 && linkRatio < 0.45)
						{
							AvbdArticProxy& px = *mBodies[rec.bodyIndex].articProxy;
							const double denom = PxMax(PxMax(linkRatio, treeRatio), 0.25);
							const PxReal boost = PxClamp(PxReal(1.0 / denom), 1.0f, 2.5f);
							const PxReal newScale = PxMin(128.0f, px.effScale * boost);
							if(newScale > px.effScale * 1.05f)
								outAnyScaleBoosted = true;
							px.effScale = newScale;
						}
					}
				}
			}
		}
		else
		{
			// Single active link: exact per-link secant conditioning & pullback.
			for(PxU32 ri = 0; ri < sc.records.size(); ++ri)
			{
				const AvbdFeatherstoneLinkRecord& rec = sc.records[ri];
				if(!rec.applied || rec.articIndex != a) continue;
				AvbdSolverBody& b = mBodies[rec.bodyIndex];
				AvbdArticProxy& px = *b.articProxy;
				const bool geomOvershoot = (rec.reqGeomSq > 1.0e-12) && (rec.actGeomSq > 2.25 * rec.reqGeomSq);
				if(rec.reqWork > 1.0e-12 || geomOvershoot)
				{
					const double ratio = (rec.reqWork > 1.0e-12) ? (rec.actWork / rec.reqWork) : 0.0;
					if(ratio > 1.25 || geomOvershoot)
					{
						const double effectiveRatio = PxMax(ratio, geomOvershoot ? PxSqrt(rec.actGeomSq / PxMax(rec.reqGeomSq, 1.0e-12)) : 1.0);
						const PxReal keep = PxClamp(PxReal(0.85 / PxMax(effectiveRatio, 1.25)), 0.02f, 0.80f);
						const PxReal beta = 1.0f - keep;
						const PxVec3 undoLin = -rec.dJLin * beta;
						const PxVec3 undoAng = -rec.dJAng * beta;
						px.impLin += undoLin;
						px.impAng += undoAng;
						b.artic->pxcFsApplyImpulse(
							b.linkIndex,
							aos::V3LoadU(undoLin),
							aos::V3LoadU(undoAng));
						outNeedResync = true;
						sc.articResync[a] = 1u;
						px.effScale = PxMax(0.25f, px.effScale * keep);
					}
					else if(ratio > 0.0 && ratio < 0.45)
					{
						const double denom = PxMax(ratio, 0.25);
						const PxReal boost = PxClamp(PxReal(1.0 / denom), 1.0f, 2.5f);
						const PxReal newScale = PxMin(128.0f, px.effScale * boost);
						if(newScale > px.effScale * 1.05f)
							outAnyScaleBoosted = true;
						px.effScale = newScale;
					}
				}
			}
		}
	}
}

void AvbdDynamicsContext::reFloorBoostedFeatherstoneContacts(PxReal dt, PxReal invDt2)
{
	// Re-floor contact penalties on rows incident to boosted RC links so
	// AVBD contacts remain stiff against high-stiffness animation drives.
	const AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	for(PxU32 ri = 0; ri < sc.records.size(); ++ri)
		if(sc.articApplied[sc.records[ri].articIndex])
			avbdRefreshArticMetric(mBodies[sc.records[ri].bodyIndex], invDt2);
	for(PxU32 rowIdx = 0; rowIdx < mContactRowCount; ++rowIdx)
	{
		const auto& hdr = mRows[rowIdx].header();
		const bool hasArtic =
			(hdr.bodyA < mBodies.size() && mBodies[hdr.bodyA].hasArticEffMass) ||
			(hdr.bodyB < mBodies.size() && mBodies[hdr.bodyB].hasArticEffMass);
		if(hasArtic)
		{
			avbdFloorContactRho(mRows[rowIdx], mBodies, dt);
			if(mRows[rowIdx].scalar().lambda < 0.0f)
				avbdFloorLoadedContactTangentRho(mRows[rowIdx], mBodies, dt);
		}
	}
}

bool AvbdDynamicsContext::syncFeatherstoneConsensusPoses(PxReal dt, PxReal invDt, PxReal invDt2, bool allowPoseSnap)
{
	// Sync consensus poses and update exact linear-term ADMM force bias:
	//   E_proxy(dx) = 0.5 * dx^T (scale * M0 / dt^2) dx + (J_applied / dt)^T dx
	//   pHat == pFs, qHat == qFs (NO quaternion shift -> zero SO(3) wrap-around!).
	// At fixed point p == pFs, q == qFs, g_proxy == +J_applied / dt == -grad E_avbd.
	const AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	bool anyPoseMoved = false;
	for(PxU32 ri = 0; ri < sc.records.size(); ++ri)
	{
		const PxU32 aIdx = sc.records[ri].articIndex;
		if(!sc.articApplied[aIdx] && !sc.articHasSelf[aIdx])
			continue;
		AvbdSolverBody& b = mBodies[sc.records[ri].bodyIndex];
		AvbdArticProxy& px = *b.articProxy;
		avbdRefreshArticMetric(b, invDt2);

		avbdReadFsVelocity(*b.artic, b.linkIndex, b.linVel, b.angVel);
		px.fsPos = b.pStart + b.linVel * dt;
		px.fsRot = (avbdExpWorldQuat(b.angVel * dt) * b.qStart).getNormalized();
		b.pHat = px.fsPos;
		b.qHat = px.fsRot;

		px.forceBias[0] = px.impLin.x * invDt;
		px.forceBias[1] = px.impLin.y * invDt;
		px.forceBias[2] = px.impLin.z * invDt;
		px.forceBias[3] = px.impAng.x * invDt;
		px.forceBias[4] = px.impAng.y * invDt;
		px.forceBias[5] = px.impAng.z * invDt;

		if(allowPoseSnap)
		{
			b.p = px.fsPos;
			b.q = px.fsRot;
			anyPoseMoved = true;
		}
	}
	return anyPoseMoved;
}

void AvbdDynamicsContext::stepSingleFeatherstoneArticulation(PxU32 a, bool allowPoseSnap,
	bool& outApplied, bool& outPoseMoved, bool& outScaleBoosted)
{
	FeatherstoneArticulation* artic = mArticulationArray[a];
	if(!artic)
		return;
	if(mStep.particlesRetired && a < mRetiredArticMask.size() && mRetiredArticMask[a])
		return;

	const AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	const PxU32 bBegin = sc.articBodyOffsets[a];
	const PxU32 bEnd = sc.articBodyOffsets[a + 1u];
	const PxU32 nLinks = bEnd - bBegin;
	if(nLinks == 0u)
		return;

	const PxReal dt = mDt;
	const PxReal invDt = 1.0f / dt;
	const PxReal invDt2 = invDt * invDt;
	const PxReal lenScaleSq = PxMax(mLengthScale * mLengthScale, 1.0e-4f);
	const PxU32* indices = sc.articBodyIndices.begin();

	AvbdFeatherstoneLinkRecord stackRecs[64];
	PxArray<AvbdFeatherstoneLinkRecord> heapRecs;
	AvbdFeatherstoneLinkRecord* recs = stackRecs;
	if(nLinks > 64u)
	{
		heapRecs.resizeUninitialized(nLinks);
		recs = heapRecs.begin();
	}

	const PxReal omega = mFeatherstoneTreeOmega[a];
	bool treeApplied = false;
	for(PxU32 k = 0; k < nLinks; ++k)
	{
		const PxU32 bodyIdx = indices[bBegin + k];
		AvbdSolverBody& b = mBodies[bodyIdx];
		AvbdArticProxy& px = *b.articProxy;
		const PxVec3 dp = b.p - px.fsPos;
		const PxVec3 dth = avbdQuatLogWorld(px.fsRot, b.q);
		const PxReal dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

		PxReal dJ[6];
		const double coeff = double(omega * px.effScale * invDt);
		for(PxU32 r = 0; r < 6; ++r)
		{
			double sum = 0.0;
			for(PxU32 c = 0; c < 6; ++c)
				sum += double(px.movEffMass(r, c)) * double(dx[c]);
			dJ[r] = PxReal(sum * coeff);
		}

		const PxVec3 dJLin(dJ[0], dJ[1], dJ[2]);
		const PxVec3 dJAng(dJ[3], dJ[4], dJ[5]);
		const bool finite = dJLin.isFinite() && dJAng.isFinite();
		const bool nonZero = finite && (dJLin.magnitudeSquared() + dJAng.magnitudeSquared() > 1.0e-18f);

		AvbdFeatherstoneLinkRecord& rec = recs[k];
		rec.bodyIndex = bodyIdx;
		rec.articIndex = a;
		rec.prevFsPos = px.fsPos;
		rec.prevFsRot = px.fsRot;
		rec.reqDp = dp;
		rec.reqDth = dth;
		rec.dJLin = nonZero ? dJLin : PxVec3(0.0f);
		rec.dJAng = nonZero ? dJAng : PxVec3(0.0f);
		rec.reqWork = 0.0;
		rec.actWork = 0.0;
		rec.reqGeomSq = 0.0;
		rec.actGeomSq = 0.0;
		rec.applied = nonZero;

		if(nonZero)
		{
			px.impLin += dJLin;
			px.impAng += dJAng;
			artic->pxcFsApplyImpulse(
				b.linkIndex,
				aos::V3LoadU(dJLin),
				aos::V3LoadU(dJAng));
			treeApplied = true;
		}
	}

	if(!treeApplied)
		return;
	outApplied = true;

	for(PxU32 it = 0; it < 2; ++it)
	{
		avbdSolveArticulationSweep(*artic, dt, invDt, false, mStep.featherstoneBiasCoeff);
	}

	AvbdFeatherstoneTreeStats ts = {};
	const double treeOmega = double(mFeatherstoneTreeOmega[a]);
	for(PxU32 k = 0; k < nLinks; ++k)
	{
		AvbdFeatherstoneLinkRecord& rec = recs[k];
		if(!rec.applied)
			continue;
		AvbdSolverBody& b = mBodies[rec.bodyIndex];

		PxVec3 vLin, vAng;
		avbdReadFsVelocity(*artic, b.linkIndex, vLin, vAng);
		const PxVec3 newFsPos = b.pStart + vLin * dt;
		const PxQuat newFsRot = (avbdExpWorldQuat(vAng * dt) * b.qStart).getNormalized();
		const PxVec3 actDp = newFsPos - rec.prevFsPos;
		const PxVec3 actDth = avbdQuatLogWorld(rec.prevFsRot, newFsRot);

		const double reqWork =
			double(rec.dJLin.x) * double(rec.reqDp.x) + double(rec.dJLin.y) * double(rec.reqDp.y) + double(rec.dJLin.z) * double(rec.reqDp.z) +
			double(rec.dJAng.x) * double(rec.reqDth.x) + double(rec.dJAng.y) * double(rec.reqDth.y) + double(rec.dJAng.z) * double(rec.reqDth.z);
		const double actWork =
			double(rec.dJLin.x) * double(actDp.x) + double(rec.dJLin.y) * double(actDp.y) + double(rec.dJLin.z) * double(actDp.z) +
			double(rec.dJAng.x) * double(actDth.x) + double(rec.dJAng.y) * double(actDth.y) + double(rec.dJAng.z) * double(actDth.z);

		rec.reqWork = treeOmega * reqWork;
		rec.actWork = actWork;
		rec.reqGeomSq = double(rec.reqDp.magnitudeSquared()) + double(rec.reqDth.magnitudeSquared()) * double(lenScaleSq);
		rec.actGeomSq = double(actDp.magnitudeSquared()) + double(actDth.magnitudeSquared()) * double(lenScaleSq);

		ts.activeCount += 1u;
		ts.reqWork += rec.reqWork;
		ts.actWork += rec.actWork;
		ts.reqGeomSq += rec.reqGeomSq;
		ts.actGeomSq += rec.actGeomSq;
	}

	bool treeNeedResync = false;
	if(ts.activeCount > 1u)
	{
		const double treeRatio = (ts.reqWork > 1.0e-12) ? (ts.actWork / ts.reqWork) : 0.0;
		const bool treeGeomOvershoot = (ts.reqGeomSq > 1.0e-12) && (ts.actGeomSq > 2.25 * ts.reqGeomSq);
		const bool treeOvershoot = (ts.reqWork > 1.0e-12 && treeRatio > 1.25) || treeGeomOvershoot;
		if(treeOvershoot)
		{
			const double geomRatio = treeGeomOvershoot ? PxSqrt(ts.actGeomSq / PxMax(ts.reqGeomSq, 1.0e-12)) : 1.0;
			const double effectiveRatio = PxMax(treeRatio, geomRatio);
			const PxReal keep = PxClamp(PxReal(0.80 / PxMax(effectiveRatio, 1.25)), 0.005f, 0.80f);
			const PxReal beta = 1.0f - keep;
			for(PxU32 k = 0; k < nLinks; ++k)
			{
				const AvbdFeatherstoneLinkRecord& rec = recs[k];
				if(!rec.applied) continue;
				AvbdSolverBody& b = mBodies[rec.bodyIndex];
				AvbdArticProxy& px = *b.articProxy;
				const PxVec3 undoLin = -rec.dJLin * beta;
				const PxVec3 undoAng = -rec.dJAng * beta;
				px.impLin += undoLin;
				px.impAng += undoAng;
				artic->pxcFsApplyImpulse(b.linkIndex, aos::V3LoadU(undoLin), aos::V3LoadU(undoAng));
				if(px.effScale > 1.0f)
					px.effScale = PxMax(1.0f, px.effScale * keep);
			}
			mFeatherstoneTreeOmega[a] = PxClamp(mFeatherstoneTreeOmega[a] * keep, 0.02f, 0.75f);
			treeNeedResync = true;
		}
		else
		{
			if(ts.reqWork > 1.0e-12 && treeRatio > 0.0 && treeRatio < 0.75)
				mFeatherstoneTreeOmega[a] = PxMin(0.75f, mFeatherstoneTreeOmega[a] * 1.10f);
			if(ts.reqWork > 1.0e-12 && treeRatio > 0.0 && treeRatio < 0.45)
			{
				for(PxU32 k = 0; k < nLinks; ++k)
				{
					const AvbdFeatherstoneLinkRecord& rec = recs[k];
					if(!rec.applied || rec.reqWork <= 1.0e-12) continue;
					const double linkRatio = rec.actWork / rec.reqWork;
					if(linkRatio > 0.0 && linkRatio < 0.45)
					{
						AvbdArticProxy& px = *mBodies[rec.bodyIndex].articProxy;
						const double denom = PxMax(PxMax(linkRatio, treeRatio), 0.25);
						const PxReal boost = PxClamp(PxReal(1.0 / denom), 1.0f, 2.5f);
						const PxReal newScale = PxMin(128.0f, px.effScale * boost);
						if(newScale > px.effScale * 1.05f)
							outScaleBoosted = true;
						px.effScale = newScale;
					}
				}
			}
		}
	}
	else if(ts.activeCount == 1u)
	{
		for(PxU32 k = 0; k < nLinks; ++k)
		{
			const AvbdFeatherstoneLinkRecord& rec = recs[k];
			if(!rec.applied) continue;
			AvbdSolverBody& b = mBodies[rec.bodyIndex];
			AvbdArticProxy& px = *b.articProxy;
			const bool geomOvershoot = (rec.reqGeomSq > 1.0e-12) && (rec.actGeomSq > 2.25 * rec.reqGeomSq);
			if(rec.reqWork > 1.0e-12 || geomOvershoot)
			{
				const double ratio = (rec.reqWork > 1.0e-12) ? (rec.actWork / rec.reqWork) : 0.0;
				if(ratio > 1.25 || geomOvershoot)
				{
					const double effectiveRatio = PxMax(ratio, geomOvershoot ? PxSqrt(rec.actGeomSq / PxMax(rec.reqGeomSq, 1.0e-12)) : 1.0);
					const PxReal keep = PxClamp(PxReal(0.85 / PxMax(effectiveRatio, 1.25)), 0.02f, 0.80f);
					const PxReal beta = 1.0f - keep;
					const PxVec3 undoLin = -rec.dJLin * beta;
					const PxVec3 undoAng = -rec.dJAng * beta;
					px.impLin += undoLin;
					px.impAng += undoAng;
					artic->pxcFsApplyImpulse(b.linkIndex, aos::V3LoadU(undoLin), aos::V3LoadU(undoAng));
					treeNeedResync = true;
					px.effScale = PxMax(0.25f, px.effScale * keep);
				}
				else if(ratio > 0.0 && ratio < 0.45)
				{
					const double denom = PxMax(ratio, 0.25);
					const PxReal boost = PxClamp(PxReal(1.0 / denom), 1.0f, 2.5f);
					const PxReal newScale = PxMin(128.0f, px.effScale * boost);
					if(newScale > px.effScale * 1.05f)
						outScaleBoosted = true;
					px.effScale = newScale;
				}
			}
			break;
		}
	}

	if(treeNeedResync)
	{
		for(PxU32 it = 0; it < 2; ++it)
		{
			avbdSolveArticulationSweep(*artic, dt, invDt, false, mStep.featherstoneBiasCoeff);
		}
	}

	for(PxU32 k = 0; k < nLinks; ++k)
	{
		AvbdSolverBody& b = mBodies[recs[k].bodyIndex];
		AvbdArticProxy& px = *b.articProxy;
		avbdRefreshArticMetric(b, invDt2);

		avbdReadFsVelocity(*artic, b.linkIndex, b.linVel, b.angVel);
		px.fsPos = b.pStart + b.linVel * dt;
		px.fsRot = (avbdExpWorldQuat(b.angVel * dt) * b.qStart).getNormalized();
		b.pHat = px.fsPos;
		b.qHat = px.fsRot;

		px.forceBias[0] = px.impLin.x * invDt;
		px.forceBias[1] = px.impLin.y * invDt;
		px.forceBias[2] = px.impLin.z * invDt;
		px.forceBias[3] = px.impAng.x * invDt;
		px.forceBias[4] = px.impAng.y * invDt;
		px.forceBias[5] = px.impAng.z * invDt;

		if(allowPoseSnap)
		{
			b.p = px.fsPos;
			b.q = px.fsRot;
			outPoseMoved = true;
		}
	}
}

void AvbdDynamicsContext::stepFeatherstoneArticulationRange(PxU32 begin, PxU32 end, bool allowPoseSnap)
{
	AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	const bool skipSmall = mStep.smallIslandsActive && !mSmallIslandRcArticMask.empty();
	bool localApplied = false;
	bool localPoseMoved = false;
	bool localScaleBoosted = false;
	for(PxU32 a = begin; a < end; ++a)
	{
		if(skipSmall && a < mSmallIslandRcArticMask.size() && mSmallIslandRcArticMask[a])
			continue;
		stepSingleFeatherstoneArticulation(a, allowPoseSnap, localApplied, localPoseMoved, localScaleBoosted);
	}
	if(localApplied)
		PxAtomicExchange(&sc.stepAnyApplied, 1);
	if(localPoseMoved)
		PxAtomicExchange(&sc.stepAnyPoseMoved, 1);
	if(localScaleBoosted)
		PxAtomicExchange(&sc.stepAnyScaleBoosted, 1);
}

bool AvbdDynamicsContext::finishFeatherstoneCouplingStep()
{
	const AvbdFeatherstoneCouplingScratch& sc = mFeatherstoneScratch;
	const bool anyApplied = (sc.stepAnyApplied != 0);
	const bool anyPoseMoved = (sc.stepAnyPoseMoved != 0);
	const bool anyScaleBoosted = (sc.stepAnyScaleBoosted != 0);
	if(anyScaleBoosted && mContactRowCount > 0)
	{
		for(PxU32 rowIdx = 0; rowIdx < mContactRowCount; ++rowIdx)
		{
			const auto& hdr = mRows[rowIdx].header();
			const bool hasArtic =
				(hdr.bodyA < mBodies.size() && mBodies[hdr.bodyA].hasArticEffMass) ||
				(hdr.bodyB < mBodies.size() && mBodies[hdr.bodyB].hasArticEffMass);
			if(hasArtic)
			{
				avbdFloorContactRho(mRows[rowIdx], mBodies, mDt);
				if(mRows[rowIdx].scalar().lambda < 0.0f)
					avbdFloorLoadedContactTangentRho(mRows[rowIdx], mBodies, mDt);
			}
		}
	}
	if(anyApplied || anyPoseMoved)
	{
		for(PxU32 k = 0; k < mPrimalIdleIteration.size(); ++k)
			mPrimalIdleIteration[k] = 0;
		for(PxU32 k = 0; k < mPrimalIdleSkips.size(); ++k)
			mPrimalIdleSkips[k] = 0;
	}
	return anyPoseMoved;
}

bool AvbdDynamicsContext::stepFeatherstoneCoupling(bool allowPoseSnap)
{
	const PxU32 nbArtics = mArticulationArray.size();
	if(nbArtics == 0 || mDt <= 0.0f)
		return false;

	const PxReal dt = mDt;
	const PxReal invDt = 1.0f / dt;
	const PxReal invDt2 = invDt * invDt;
	if(mFeatherstoneTreeOmega.size() < nbArtics)
	{
		mFeatherstoneTreeOmega.clear();
		mFeatherstoneTreeOmega.resize(nbArtics, 0.75f);
	}

	if(mFeatherstoneSelfLoopRows.empty() && mFeatherstoneSelfContactRows.empty() &&
		mFeatherstoneScratch.articBodyOffsets.size() == nbArtics + 1u)
	{
		mFeatherstoneScratch.stepAnyApplied = 0;
		mFeatherstoneScratch.stepAnyPoseMoved = 0;
		mFeatherstoneScratch.stepAnyScaleBoosted = 0;
		stepFeatherstoneArticulationRange(0u, nbArtics, allowPoseSnap);
		return finishFeatherstoneCouplingStep();
	}

	bool anyApplied = false;
	if(!gatherAndApplyFeatherstoneLinkImpulses(invDt, nbArtics, anyApplied))
		return false;

	if(!anyApplied && !allowPoseSnap && mFeatherstoneSelfLoopRows.empty() && mFeatherstoneSelfContactRows.empty())
		return false;

	if(!anyApplied && (!mFeatherstoneSelfLoopRows.empty() || !mFeatherstoneSelfContactRows.empty()))
	{
		solveFeatherstoneInternalAndSelfSweeps(dt, invDt, nbArtics, mFeatherstoneScratch.articHasSelf.begin(), false);
	}

	if(anyApplied)
	{
		solveFeatherstoneInternalAndSelfSweeps(dt, invDt, nbArtics, mFeatherstoneScratch.articApplied.begin(), true);

		bool needResync = false;
		bool anyScaleBoosted = false;
		evaluateAndAdaptFeatherstoneTrees(dt, nbArtics, needResync, anyScaleBoosted);

		if(needResync)
			solveFeatherstoneInternalAndSelfSweeps(dt, invDt, nbArtics, mFeatherstoneScratch.articResync.begin(), false);

		if(anyScaleBoosted && mContactRowCount > 0)
			reFloorBoostedFeatherstoneContacts(dt, invDt2);
	}

	const bool anyPoseMoved = syncFeatherstoneConsensusPoses(dt, invDt, invDt2, allowPoseSnap);
	if(anyApplied || anyPoseMoved)
	{
		// Neighbor rigid bodies must re-evaluate against updated Featherstone poses.
		for(PxU32 k = 0; k < mPrimalIdleIteration.size(); ++k)
			mPrimalIdleIteration[k] = 0;
		for(PxU32 k = 0; k < mPrimalIdleSkips.size(); ++k)
			mPrimalIdleSkips[k] = 0;
	}
	return anyPoseMoved;
}

void AvbdDynamicsContext::finalizeFeatherstoneCoupling()
{
	const PxU32 nbArtics = mArticulationArray.size();
	if(nbArtics == 0 || mDt <= 0.0f)
		return;

	PxU32 maxLinks = 1;
	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		if(mArticulationArray[a])
			maxLinks = PxMax(maxLinks, mArticulationArray[a]->getArticulationData().getLinkCount());
	}
	if(mFeatherstoneDeltaVScratch.size() < maxLinks)
		mFeatherstoneDeltaVScratch.resize(maxLinks);

	const PxReal dt = mDt;
	const PxReal invDt = 1.0f / dt;

	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		FeatherstoneArticulation* artic = mArticulationArray[a];
		if(!artic) continue;
		FeatherstoneArticulation::saveVelocity(artic, mFeatherstoneDeltaVScratch.begin());
		const PxU32 velocityIters = PxU32(artic->getIterationCounts() >> 8);
		for(PxU32 it = 2; it < velocityIters; ++it)
			avbdSolveArticulationSweep(*artic, dt, invDt, true, mStep.featherstoneBiasCoeff);
	}

	for(PxU32 it = 0; it < 2; ++it)
	{
		for(PxU32 a = 0; a < nbArtics; ++a)
		{
			if(mArticulationArray[a])
				avbdSolveArticulationSweep(*mArticulationArray[a], dt, invDt, true, mStep.featherstoneBiasCoeff);
		}
		solveFeatherstoneSelfLoops(dt, invDt, true);
	}

	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		FeatherstoneArticulation* artic = mArticulationArray[a];
		if(!artic) continue;
		artic->writebackInternalConstraints(false);
		FeatherstoneArticulation::updateBodies(artic, mFeatherstoneDeltaVScratch.begin(), dt, true);
	}

	if(!mFeatherstoneSelfLoopSources.empty())
	{
		Cm::PinnableArray<ConstraintWriteback>& pool = getConstraintWriteBackPool();
		const PxU32 nbSources = mFeatherstoneSelfLoopSources.size();
		PxArray<PxVec3>& linImpulses = mFeatherstoneScratch.writebackLinImpulses;
		PxArray<PxVec3>& angImpulses = mFeatherstoneScratch.writebackAngImpulses;
		linImpulses.resize(nbSources);
		angImpulses.resize(nbSources);
		PxMemZero(linImpulses.begin(), nbSources * sizeof(PxVec3));
		PxMemZero(angImpulses.begin(), nbSources * sizeof(PxVec3));
		for(PxU32 ri = 0; ri < mFeatherstoneSelfLoopRows.size(); ++ri)
		{
			const AvbdFeatherstoneSelfLoopRow& row = mFeatherstoneSelfLoopRows[ri];
			if(!row.outputForce || row.sourceIndex >= nbSources)
				continue;
			linImpulses[row.sourceIndex] += row.linA * row.appliedImpulse;
			angImpulses[row.sourceIndex] += row.angA * row.appliedImpulse;
		}
		for(PxU32 si = 0; si < nbSources; ++si)
		{
			Constraint* c = mFeatherstoneSelfLoopSources[si].constraint;
			if(c && c->index < pool.size())
			{
				ConstraintWriteback& wb = pool[c->index];
				wb.linearImpulse = linImpulses[si];
				wb.angularImpulse = angImpulses[si];
				const bool linBreak = c->linBreakForce < PX_MAX_F32 && linImpulses[si].magnitude() > c->linBreakForce * dt;
				const bool angBreak = c->angBreakForce < PX_MAX_F32 && angImpulses[si].magnitude() > c->angBreakForce * dt;
				wb.broken = (linBreak || angBreak) ? 1u : 0u;
			}
		}
	}

	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.artic || !b.core)
			continue;
		b.p = b.core->body2World.p;
		b.q = b.core->body2World.q;
		b.outputLinVel = b.core->linearVelocity;
		b.outputAngVel = b.core->angularVelocity;
		b.linVel = b.core->linearVelocity;
		b.angVel = b.core->angularVelocity;
	}
}
