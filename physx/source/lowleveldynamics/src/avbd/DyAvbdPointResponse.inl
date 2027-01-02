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

namespace
{
bool activePointLock(const AvbdRowConstRef& row)
{
    return (row.header().flags & (eAVBD_ROW_POINT_LOCK | eAVBD_ROW_INACTIVE)) == eAVBD_ROW_POINT_LOCK;
}

void pointJacobian(const AvbdSolverBody& body, const PxVec3& localArm, const PxVec3& axis,
                   AvbdPointResponse::Real (&j)[6])
{
    const PxVec3 angular = body.q.rotate(localArm).cross(axis);
    for (PxU32 d = 0; d < 3; ++d)
    {
        j[d] = axis[d];
        j[d + 3] = angular[d];
    }
}
}

void AvbdDynamicsContext::buildPointContactProgram(const PxArray<PxU8>& jointPrograms, const PxArray<PxU32>* prebuiltComp)
{
    mPointBodyMask.clear();
    mPointInterfaceRows.clear();
    mStep.hasPointNetwork = false;
    mStep.allPointNetwork = false;
    mStep.hasPointChebyshev = false;
    if (mBodies.empty() || mRows.size() <= mContactRowCount)
        return;

    const auto responds = [&](PxU32 b) { return b < mBodies.size() && avbdBodyResponds(mBodies[b]); };
    PxArray<PxU32> localComp;
    if (!prebuiltComp || prebuiltComp->size() < mBodies.size())
    {
        mRowProgram.components(localComp, responds, [&](PxU32 r)
        {
            return r >= mContactRowCount || !(mRows[r].header().flags & eAVBD_ROW_INACTIVE);
        });
        prebuiltComp = &localComp;
    }
    const PxArray<PxU32>& comp = *prebuiltComp;
    if (comp.size() < mBodies.size())
        return;

    PxArray<PxU8> compHasJoint(mBodies.size(), 0);
    PxArray<PxU8> compHasPoint(mBodies.size(), 0);
    PxArray<PxU8> compHasContact(mBodies.size(), 0);
    PxArray<PxU8> compDisqualified(mBodies.size(), 0);

    for (PxU32 id = 0; id < mBodies.size(); ++id)
    {
        if (!responds(id))
            continue;
        const PxU32 root = comp[id];
        if (mBodies[id].artic ||
            (id < mRigidGroupRoots.size() && mRigidGroups[mRigidGroupRoots[id]].count > 1))
        {
            compHasJoint[root] = 1;
            compDisqualified[root] = 1;
        }
    }

    for (PxU32 j = 0; j < mJoints.size(); ++j)
    {
        const auto& src = mJoints[j];
        if (!mJointStates[src.payloadIndex].pointLock)
        {
            if (responds(src.bodyA))
            {
                compHasJoint[comp[src.bodyA]] = 1;
                compDisqualified[comp[src.bodyA]] = 1;
            }
            if (responds(src.bodyB))
            {
                compHasJoint[comp[src.bodyB]] = 1;
                compDisqualified[comp[src.bodyB]] = 1;
            }
        }
    }

    for (PxU32 r = mContactRowCount; r < mRows.size(); ++r)
    {
        PxU32 root = PX_MAX_U32;
        mRowProgram.forEachBlock(r, [&](PxU32 b)
        {
            if (root == PX_MAX_U32 && responds(b))
                root = comp[b];
        });
        if (root == PX_MAX_U32)
            continue;
        compHasJoint[root] = 1;
        if (!activePointLock(mRows[r]))
            compDisqualified[root] = 1;
        else
            compHasPoint[root] = 1;
    }

    for (PxU32 id = 0; id < mBodies.size(); ++id)
    {
        const auto& body = mBodies[id];
        if (!jointPrograms[id] || !responds(id))
            continue;
        const PxU32 root = comp[id];
        if (compDisqualified[root])
            continue;
        const PxU32 begin = mRowProgram.blockOffsets[id], end = mRowProgram.blockOffsets[id + 1];
        if (end - begin > AvbdPointResponse::MaxIncidences || !body.core || body.core->lockFlags ||
            !body.invInertia.x || !body.invInertia.y || !body.invInertia.z)
        {
            compDisqualified[root] = 1;
            continue;
        }
        PxU32 axes = 0;
        for (PxU32 s = begin; s < end; ++s)
            axes += activePointLock(mRows[mRowProgram.blockRows[s]]);
        if (axes > 3 * AvbdPointResponse::MaxLinks)
            compDisqualified[root] = 1;
    }

    for (PxU32 r = 0; r < mContactRowCount; ++r)
    {
        const auto row = mRows[r];
        const auto& h = row.header();
        if (h.flags & eAVBD_ROW_INACTIVE)
            continue;
        const PxU32 root = responds(h.bodyA) ? comp[h.bodyA] : (responds(h.bodyB) ? comp[h.bodyB] : PX_MAX_U32);
        if (root == PX_MAX_U32 || !compHasPoint[root] || compDisqualified[root])
            continue;
        compHasContact[root] = 1;
        if (r >= mNpContactRowCount || !(h.flags & eAVBD_ROW_CONTACT) || h.supportCount ||
            row.scalar().c.contactRadius > 0)
        {
            compDisqualified[root] = 1;
            continue;
        }
        // A contact between two constrained moving endpoints can have a
        // shared first-ring body. Its relative compliance needs both cross terms.
        if (h.bodyA < jointPrograms.size() && h.bodyB < jointPrograms.size() &&
            jointPrograms[h.bodyA] && jointPrograms[h.bodyB] &&
            responds(h.bodyA) && responds(h.bodyB))
        {
            compDisqualified[root] = 1;
        }
    }

    PxU32 eligiblePointComps = 0, generalJointComps = 0;
    for (PxU32 id = 0; id < mBodies.size(); ++id)
    {
        if (!responds(id) || comp[id] != id)
            continue;
        if (compHasPoint[id] && !compDisqualified[id])
            ++eligiblePointComps;
        else if (compHasJoint[id])
            ++generalJointComps;
    }
    if (!eligiblePointComps)
        return;

    mPointBodyMask.resize(mBodies.size(), 0);
    for (PxU32 id = 0; id < mBodies.size(); ++id)
    {
        if (responds(id) && compHasPoint[comp[id]] && !compDisqualified[comp[id]])
        {
            const bool hasContact = compHasContact[comp[id]] != 0;
            mPointBodyMask[id] = hasContact ? 1 : 2;
            if (!hasContact)
                mStep.hasPointChebyshev = true;
        }
    }
    for (PxU32 r = 0; r < mNpContactRowCount; ++r)
    {
        const auto& h = mRows[r].header();
        if (h.flags & eAVBD_ROW_INACTIVE)
            continue;
        const bool touchesPoint =
            (h.bodyA < mPointBodyMask.size() && mPointBodyMask[h.bodyA] != 0) ||
            (h.bodyB < mPointBodyMask.size() && mPointBodyMask[h.bodyB] != 0);
        if (touchesPoint)
            mPointInterfaceRows.pushBack(r);
    }
    mStep.hasPointNetwork = true;
    mStep.allPointNetwork = generalJointComps == 0;
}

void AvbdDynamicsContext::retirePointNetwork()
{
    mTopologyCache.valid = false;
    if (mStep.fusedDualDirty)
        writeJointDualState();
    mStep.jointRowTotal = 0;
    mStep.pointNetworkRetired = true;
    mActiveBlocks.clear();
    for (PxU32 b = 0; b < mBlocks.size(); ++b)
    {
        if (mBlocks[b].type != eAVBD_BLOCK_RIGID6 || !pointBodyRetired(mBlocks[b].objectIndex))
            mActiveBlocks.pushBack(b);
    }
    mActiveContactRows.clear();
    for (PxU32 r = 0; r < mContactRowCount; ++r)
    {
        const auto& h = mRows[r].header();
        if (!(h.flags & eAVBD_ROW_INACTIVE) && !pointRowRetired(h.bodyA, h.bodyB))
            mActiveContactRows.pushBack(r);
    }
    PxArray<AvbdJointSrc> retiredJoints, activeJoints;
    for (PxU32 j = 0; j < mJoints.size(); ++j)
    {
        const auto& src = mJoints[j];
        if (mJointStates[src.payloadIndex].pointLock && pointRowRetired(src.bodyA, src.bodyB))
            retiredJoints.pushBack(src);
        else
            activeJoints.pushBack(src);
    }
    mStep.retiredJointCount = retiredJoints.size();
    mJoints.clear();
    for (PxU32 j = 0; j < retiredJoints.size(); ++j)
        mJoints.pushBack(retiredJoints[j]);
    for (PxU32 j = 0; j < activeJoints.size(); ++j)
        mJoints.pushBack(activeJoints[j]);
    const PxU32 rowBase = PxMax(mContactRowCount, mNativeMaterialEnd);
    mRows.truncate(rowBase);
    for (PxU32 j = 0; j < mStep.retiredJointCount; ++j)
    {
        const auto& src = mJoints[j];
        const auto& state = mJointStates[src.payloadIndex];
        PxVec3 anchorAWorld = state.pointLocalA, anchorBWorld = state.pointLocalB;
        if (src.bodyA < mBodies.size())
            anchorAWorld = avbdWorldPoint(mBodies[src.bodyA], state.pointLocalA);
        if (src.bodyB < mBodies.size())
            anchorBWorld = avbdWorldPoint(mBodies[src.bodyB], state.pointLocalB);
        for (PxU32 r = 0; r < 3; ++r)
        {
            const PxVec3 axis = r == 0 ? PxVec3(1.0f, 0.0f, 0.0f) :
                (r == 1 ? PxVec3(0.0f, 1.0f, 0.0f) : PxVec3(0.0f, 0.0f, 1.0f));
            AvbdRowBuilder row;
            PxMemZero(&row, sizeof(row));
            row.header().bodyA = src.bodyA;
            row.header().bodyB = src.bodyB;
            row.header().flags = eAVBD_ROW_POINT_LOCK |
                (state.pointOutputForce ? eAVBD_ROW_OUTPUT_FORCE : 0);
            row.scalar().n = axis;
            row.scalar().rA = state.pointLocalA;
            row.scalar().rB = state.pointLocalB;
            row.scalar().j.jLinA = axis;
            row.scalar().j.jLinB = -axis;
            row.scalar().j.jAngA = src.bodyA < mBodies.size() ?
                mBodies[src.bodyA].q.rotate(state.pointLocalA).cross(axis) : PxVec3(0.0f);
            row.scalar().j.jAngB = src.bodyB < mBodies.size() ?
                mBodies[src.bodyB].q.rotate(state.pointLocalB).cross(-axis) : PxVec3(0.0f);
            row.scalar().C0 = axis.dot(anchorAWorld - anchorBWorld);
            row.scalar().j.CLin = row.scalar().C0;
            row.scalar().lambda = state.lambda[r];
            row.scalar().minLambda = state.pointMinLambda[r];
            row.scalar().maxLambda = state.pointMaxLambda[r];
            row.scalar().rho = AVBD_POINT_LOCK_PENALTY;
            mRows.pushBack(row);
        }
    }
    mStep.retiredRowEnd = mRows.size();
    (void)refreshJointRows(false);
    mStep.rowProgramValid = false;
    for (PxU32 i = 0; i < mPrimalSteps.size(); ++i)
        mPrimalSteps[i] = 0.0f;
}

bool AvbdDynamicsContext::pointEndpointCompliance(PxU32 center, const PxVec3* arms, const PxVec3* axes,
                                                  PxU32 directions, PxReal* values, bool& coupled)
{
    for (PxU32 d = 0; d < directions; ++d)
        values[d] = 0;
    if (center >= mBodies.size() || !avbdBodyResponds(mBodies[center]))
        return true;
    const auto& offsets = mRowProgram.blockOffsets;
    const auto& body = mBodies[center];
    for (PxU32 d = 0; d < directions; ++d)
        values[d] = mDt * mDt * avbdEndpointAxisResponse(body, axes[d], arms[d]);
    // The program check bounded every joint endpoint. A high-degree free
    // contact body contributes its ordinary spatial mobility in constant time.
    if (offsets[center + 1] - offsets[center] > AvbdPointResponse::MaxIncidences)
        return true;
    PxU32 members[AvbdPointResponse::MaxBodies] = {center}, count = 1;
    bool hasPoint = false;
    const auto slotOf = [&](PxU32 id) {
        PxU32 slot = 0;
        while (slot < count && members[slot] != id)
            ++slot;
        return slot;
    };
    for (PxU32 s = offsets[center]; s < offsets[center + 1]; ++s)
    {
        const auto link = mRows[mRowProgram.blockRows[s]];
        if (!activePointLock(link))
            continue;
        hasPoint = true;
        const PxU32 peer = link.header().bodyA == center ? link.header().bodyB : link.header().bodyA;
        if (peer < mBodies.size() && avbdBodyResponds(mBodies[peer]) && slotOf(peer) == count)
        {
            if (count == AvbdPointResponse::MaxBodies)
                return false;
            members[count++] = peer;
        }
    }
    if (!hasPoint)
        return true;
    // Keep the center and its direct dynamic neighbors mobile. A joint
    // crossing the patch boundary contributes its local diagonal once.
    AvbdPointPatch patch;
    patch.count = count;
    patch.axisCount = 0;
    patch.inverseDt = 1 / mDt;
    for (PxU32 slot = 0; slot < count; ++slot)
    {
        const PxU32 id = members[slot];
        const auto& b = mBodies[id];
        patch.bodies[slot] = {b.massInvH2, b.invInertia, b.qStart};
        for (PxU32 s = offsets[id]; s < offsets[id + 1]; ++s)
        {
            const auto link = mRows[mRowProgram.blockRows[s]];
            if (!activePointLock(link))
                continue;
            const bool first = id == link.header().bodyA;
            const auto peer = first ? link.header().bodyB : link.header().bodyA;
            const PxU32 other = slotOf(peer);
            if (other < slot)
                continue;
            const auto& law = link.scalar();
            PxReal penalty = PxMax(law.rho, b.massInvH2);
            if (peer < mBodies.size() && avbdBodyResponds(mBodies[peer]))
                penalty = PxMax(penalty, mBodies[peer].massInvH2);
            if (patch.axisCount == AvbdPointPatch::MaxAxes)
                return false;
            auto& axis = patch.axes[patch.axisCount++];
            axis.first = slot;
            axis.second = other;
            axis.penalty = penalty;
            axis.normal = law.n;
            axis.angularA = b.q.rotate(first ? law.rA : law.rB).cross(law.n);
            axis.angularB = other == count ? PxVec3(0) :
                mBodies[peer].q.rotate(first ? law.rB : law.rA).cross(law.n);
        }
    }
    AvbdPointResponseArgs args = {&patch, {}, {}, directions, false};
    for (PxU32 d = 0; d < directions; ++d)
        pointJacobian(body, arms[d], axes[d], args.jacobian[d]);
    mKernels.launch(AVBD_POINT_RESPONSE, &args);
    for (PxU32 d = 0; d < directions; ++d)
        values[d] = args.response[d];
    coupled = true;
    return args.solved;
}

void AvbdDynamicsContext::conditionPointInterface(PxU32 index)
{
    auto row = mRows[index];
    if (row.header().flags & eAVBD_ROW_INACTIVE)
        return;
    auto& law = row.scalar();
    const bool tangents = law.c.mu > 0.0f && law.positionTangent &&
        (law.lambda < 0.0f || law.C0 <= 0.0f);
    const PxU32 directions = tangents ? 3u : 1u;
    const PxVec3 armsA[3] = {law.c.ogcRA.vec(), law.rA, law.rA};
    const PxVec3 armsB[3] = {law.c.ogcRB.vec(), law.rB, law.rB};
    const PxVec3 axes[3] = {law.n, law.c.t0.vec(), law.tangent1()};
    bool coupled = false;
    PxReal a[3] = {}, b[3] = {};
    if (!pointEndpointCompliance(row.header().bodyA, armsA, axes, directions, a, coupled) ||
        !pointEndpointCompliance(row.header().bodyB, armsB, axes, directions, b, coupled))
    {
        PxAtomicExchange(&mLocalDomainFailed, 1);
        return;
    }
    // a + b is relative displacement per unit force, in m/N.
    // Condition the unilateral normal and loaded Coulomb tangents together
    // using the same local point-lock Schur complement.
    if (coupled)
    {
        if (a[0] + b[0] > 0)
            law.rho = PxMax(law.rho, PxMin(AVBD_CONTACT_PENALTY_MAX, AVBD_CONTACT_CONDITIONING / (a[0] + b[0])));
        if (tangents)
        {
            if (a[1] + b[1] > 0)
                law.c.rhoT0 = PxMax(law.c.rhoT0, PxMin(AVBD_CONTACT_PENALTY_MAX, AVBD_CONTACT_CONDITIONING / (a[1] + b[1])));
            if (a[2] + b[2] > 0)
                law.c.rhoT1 = PxMax(law.c.rhoT1, PxMin(AVBD_CONTACT_PENALTY_MAX, AVBD_CONTACT_CONDITIONING / (a[2] + b[2])));
        }
    }
}
