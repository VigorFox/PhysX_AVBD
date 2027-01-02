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

// Per-component coarse-grained parallel solver for independent rigid, joint,
// closed-loop, and articulation islands. Small/medium components run concurrently
// in one barrier-free task wave with their own exact iteration budgets, while
// large components keep intra-component colored parallelism.

void AvbdDynamicsContext::buildSmallIslands(
    const PxArray<PxU32>& comp, const PxArray<PxU32>& compSize,
    PxArray<PxU8>& writable, const PxArray<PxU8>& jointPrograms)
{
    mSmallIslands.clear();
    mIslandBodies.clear();
    mIslandOrder.clear();
    mIslandContacts.clear();
    mIslandJoints.clear();
    mIslandArtics.clear();
    mIslandRcArtics.clear();
    mIslandPointIfs.clear();
    mSmallIslandBodyMask.clear();
    mSmallIslandJointMask.clear();
    mSmallIslandContactMask.clear();
    mSmallIslandArticMask.clear();
    mSmallIslandRcArticMask.clear();
    mStep.smallIslandsPending = false;
    mStep.smallIslandsActive = false;
    mStep.smallIslandCursor = 0;
    mStep.largeBodyCount = mBodies.size();
    mStep.largeJointCount = mJoints.size();
    mStep.largeHasArtics = !mArticJoints.empty();
    mIslandTopologyFallback = 0;

    if (mStep.iteration != 0 || mStep.usesCommonStepContract() || mStep.localBudget || mStep.hasParticleBlocks ||
        mBodies.empty() || comp.size() < mBodies.size() || compSize.size() < mBodies.size())
        return;

    if (!mJoints.empty() && mJointRowOffsets.size() != mJoints.size())
        return;
    if (!mArticJoints.empty() && mArticRowOffsets.size() != mArticJoints.size())
        return;

    const PxU32 bodyCount = mBodies.size();
    const auto responds = [&](PxU32 b) { return b < bodyCount && writable[b] != 0; };

    PxU32 totalActiveComps = 0;
    PxArray<PxU8> compSmall(bodyCount, 0);
    PxArray<PxU8> compDisqualified(bodyCount, 0);
    for (PxU32 i = 0; i < bodyCount; ++i)
    {
        if (!responds(i) || comp[i] != i)
            continue;
        ++totalActiveComps;
        if (compSize[i] >= 1u && compSize[i] <= 64u)
            compSmall[i] = 1;
    }
    if (totalActiveComps < 2u)
        return;

    // Allow self-contained Featherstone RC articulations (no self-loops/self-contacts)
    // to solve inside their own small island alongside coupled MC joints and contacts.
    const bool allowIslandRc = mStep.featherstoneCoupling &&
        mFeatherstoneSelfLoopRows.empty() && mFeatherstoneSelfContactRows.empty() &&
        mFeatherstoneScratch.articBodyOffsets.size() == mArticulationArray.size() + 1u;
    if (mStep.featherstoneCoupling && !allowIslandRc)
    {
        for (PxU32 i = 0; i < bodyCount; ++i)
        {
            if (mBodies[i].artic && responds(i))
                compDisqualified[comp[i]] = 1;
        }
    }

    // Disqualify any small component containing unsupported joint prep types or uninitialized row counts.
    for (PxU32 j = 0; j < mJoints.size(); ++j)
    {
        const AvbdJointSrc& src = mJoints[j];
        const bool ok = src.nbRows > 0 && src.nbRows <= AVBD_MAX_JOINT_ROWS;
        if (!ok)
        {
            if (responds(src.bodyA)) compDisqualified[comp[src.bodyA]] = 1;
            if (responds(src.bodyB)) compDisqualified[comp[src.bodyB]] = 1;
        }
    }

    PxArray<PxU32> compToIsland(bodyCount, PX_MAX_U32);
    PxArray<PxU32> compRigidBudget(bodyCount, 1u);
    PxArray<PxU8> compAllPointLock(bodyCount, 1);
    PxArray<PxU8> compHasSpring(bodyCount, 0);
    PxArray<PxU8> compAllLoop(bodyCount, 1);
    PxArray<PxU32> compLoopOwner(bodyCount, PX_MAX_U32);

    PxU32 smallIslandCount = 0;
    for (PxU32 i = 0; i < bodyCount; ++i)
    {
        if (responds(i) && comp[i] == i && compSmall[i] && !compDisqualified[i])
            compToIsland[i] = smallIslandCount++;
    }
    if (!smallIslandCount)
        return;

    // Per-island temporary buckets using linear CSR counting (zero per-island heap allocs).
    PxArray<PxU32> bodyCounts(smallIslandCount, 0);
    PxArray<PxU32> orderCounts(smallIslandCount, 0);
    PxArray<PxU32> contactCounts(smallIslandCount, 0);
    PxArray<PxU32> jointCounts(smallIslandCount, 0);
    PxArray<PxU32> articCounts(smallIslandCount, 0);
    PxArray<PxU32> rcArticCounts(smallIslandCount, 0);
    PxArray<PxU32> pointIfCounts(smallIslandCount, 0);

    const auto rootOf = [&](PxU32 b) { return b < mRigidGroupRoots.size() ? mRigidGroupRoots[b] : b; };
    const auto islandOfBody = [&](PxU32 b) -> PxU32 {
        if (!responds(b)) return PX_MAX_U32;
        return compToIsland[comp[b]];
    };

    PxU32 largeBodies = 0;
    PxU32 largeJoints = 0;
    PxU32 largeRigidBudget = 1;
    bool largeHasJoint = false;
    bool largeHasArtic = false;
    bool largeHasContact = false;
    bool largeHasPoint = false;
    bool largeAllPoint = true;
    bool largeHasCheby = false;
    bool largeAllLoop = true;

    for (PxU32 i = 0; i < bodyCount; ++i)
    {
        if (!responds(i))
            continue;
        const PxU32 root = comp[i];
        const PxU32 isl = compToIsland[root];
        const PxU32 bBudget = mBodies[i].core ? PxU32(mBodies[i].core->solverIterationCounts & 0xff) : 1u;
        if (isl != PX_MAX_U32)
        {
            ++bodyCounts[isl];
            if (rootOf(i) == i)
                ++orderCounts[isl];
            compRigidBudget[root] = PxMax(compRigidBudget[root], bBudget);
            const PxU32 gRoot = rootOf(i);
            const bool inLoop = gRoot < mRigidGroups.size() && mRigidGroups[gRoot].leafCount > 0;
            if (!inLoop)
                compAllLoop[root] = 0;
            else if (compLoopOwner[root] == PX_MAX_U32)
                compLoopOwner[root] = gRoot;
            else if (compLoopOwner[root] != gRoot)
                compAllLoop[root] = 0;
        }
        else
        {
            ++largeBodies;
            largeRigidBudget = PxMax(largeRigidBudget, bBudget);
            const bool isPoint = i < mPointBodyMask.size() && mPointBodyMask[i] != 0;
            if (isPoint)
            {
                largeHasPoint = true;
                if (mPointBodyMask[i] == 2)
                    largeHasCheby = true;
            }
            else if (i < jointPrograms.size() && jointPrograms[i] != 0)
                largeAllPoint = false;
            const PxU32 gRoot = rootOf(i);
            if (!(gRoot < mRigidGroups.size() && mRigidGroups[gRoot].leafCount > 0))
                largeAllLoop = false;
        }
    }

    mSmallIslandContactMask.resize(mContactRowCount, 0);
    for (PxU32 r = 0; r < mContactRowCount; ++r)
    {
        const auto& h = mRows[r].header();
        if (h.flags & eAVBD_ROW_INACTIVE)
            continue;
        const PxU32 islA = islandOfBody(h.bodyA);
        const PxU32 islB = islandOfBody(h.bodyB);
        const PxU32 isl = islA != PX_MAX_U32 ? islA : islB;
        if (isl != PX_MAX_U32)
        {
            ++contactCounts[isl];
            mSmallIslandContactMask[r] = 1;
        }
        else if (responds(h.bodyA) || responds(h.bodyB))
        {
            largeHasContact = true;
        }
    }

    mSmallIslandJointMask.resize(mJoints.size(), 0);
    for (PxU32 j = 0; j < mJoints.size(); ++j)
    {
        const AvbdJointSrc& src = mJoints[j];
        const PxU32 islA = islandOfBody(src.bodyA);
        const PxU32 islB = islandOfBody(src.bodyB);
        const PxU32 isl = islA != PX_MAX_U32 ? islA : islB;
        if (isl != PX_MAX_U32)
        {
            ++jointCounts[isl];
            mSmallIslandJointMask[j] = 1;
            const PxU32 root = responds(src.bodyA) ? comp[src.bodyA] : comp[src.bodyB];
            const PxU32 rowStart = mJointRowOffsets[j];
            for (PxU32 r = 0; r < src.nbRows; ++r)
            {
                const PxU32 flags = mRows[rowStart + r].header().flags;
                if (!(flags & eAVBD_ROW_INACTIVE))
                {
                    if (!(flags & eAVBD_ROW_POINT_LOCK))
                        compAllPointLock[root] = 0;
                    if (flags & eAVBD_ROW_DRIVE)
                        compHasSpring[root] = 1;
                }
            }
        }
        else if (responds(src.bodyA) || responds(src.bodyB))
        {
            largeHasJoint = true;
            ++largeJoints;
        }
    }

    mSmallIslandArticMask.resize(mArticJoints.size(), 0);
    for (PxU32 a = 0; a < mArticJoints.size(); ++a)
    {
        const AvbdArticJointSrc& src = mArticJoints[a];
        const PxU32 islA = islandOfBody(src.parentBody);
        const PxU32 islB = islandOfBody(src.childBody);
        const PxU32 isl = islA != PX_MAX_U32 ? islA : islB;
        if (isl != PX_MAX_U32)
        {
            ++articCounts[isl];
            mSmallIslandArticMask[a] = 1;
            const PxU32 root = responds(src.parentBody) ? comp[src.parentBody] : comp[src.childBody];
            compAllPointLock[root] = 0;
        }
        else if (responds(src.parentBody) || responds(src.childBody))
        {
            largeHasArtic = true;
            largeAllPoint = false;
        }
    }

    if (allowIslandRc)
    {
        const PxU32 nbRc = mArticulationArray.size();
        mSmallIslandRcArticMask.resize(nbRc, 0);
        const PxU32* aOff = mFeatherstoneScratch.articBodyOffsets.begin();
        const PxU32* aIdx = mFeatherstoneScratch.articBodyIndices.begin();
        for (PxU32 a = 0; a < nbRc; ++a)
        {
            if (aOff[a] >= aOff[a + 1u])
                continue;
            const PxU32 isl = islandOfBody(aIdx[aOff[a]]);
            if (isl != PX_MAX_U32)
            {
                ++rcArticCounts[isl];
                mSmallIslandRcArticMask[a] = 1;
            }
        }
    }

    // Partition mPointInterfaceRows between small islands and large components.
    PxArray<PxU32> largePointIfs;
    largePointIfs.reserve(mPointInterfaceRows.size());
    for (PxU32 idx = 0; idx < mPointInterfaceRows.size(); ++idx)
    {
        const PxU32 r = mPointInterfaceRows[idx];
        const auto& h = mRows[r].header();
        const PxU32 islA = islandOfBody(h.bodyA);
        const PxU32 islB = islandOfBody(h.bodyB);
        const PxU32 isl = islA != PX_MAX_U32 ? islA : islB;
        if (isl != PX_MAX_U32)
            ++pointIfCounts[isl];
        else
            largePointIfs.pushBack(r);
    }

    mSmallIslands.resize(smallIslandCount);
    PxU32 bodyOff = 0, orderOff = 0, contactOff = 0, jointOff = 0, articOff = 0, rcArticOff = 0, pointIfOff = 0;
    for (PxU32 isl = 0; isl < smallIslandCount; ++isl)
    {
        AvbdSmallIsland& s = mSmallIslands[isl];
        PxMemZero(&s, sizeof(s));
        s.bodyStart = bodyOff; s.bodyCount = bodyCounts[isl]; bodyOff += bodyCounts[isl];
        s.orderStart = orderOff; s.orderCount = orderCounts[isl]; orderOff += orderCounts[isl];
        s.contactStart = contactOff; s.contactCount = contactCounts[isl]; contactOff += contactCounts[isl];
        s.jointStart = jointOff; s.jointCount = jointCounts[isl]; jointOff += jointCounts[isl];
        s.articStart = articOff; s.articCount = articCounts[isl]; articOff += articCounts[isl];
        s.rcArticStart = rcArticOff; s.rcArticCount = rcArticCounts[isl]; rcArticOff += rcArticCounts[isl];
        s.pointIfStart = pointIfOff; s.pointIfCount = pointIfCounts[isl]; pointIfOff += pointIfCounts[isl];
        s.topologyFailIter = PX_MAX_U32;
    }

    mIslandBodies.resizeUninitialized(bodyOff);
    mIslandOrder.resizeUninitialized(orderOff);
    mIslandContacts.resizeUninitialized(contactOff);
    mIslandJoints.resizeUninitialized(jointOff);
    mIslandArtics.resizeUninitialized(articOff);
    mIslandRcArtics.resizeUninitialized(rcArticOff);
    mIslandPointIfs.resizeUninitialized(pointIfOff);

    PxArray<PxU32> bCur(smallIslandCount), oCur(smallIslandCount), cCur(smallIslandCount);
    PxArray<PxU32> jCur(smallIslandCount), aCur(smallIslandCount), rCur(smallIslandCount), pCur(smallIslandCount);
    for (PxU32 isl = 0; isl < smallIslandCount; ++isl)
    {
        bCur[isl] = mSmallIslands[isl].bodyStart;
        oCur[isl] = mSmallIslands[isl].orderStart;
        cCur[isl] = mSmallIslands[isl].contactStart;
        jCur[isl] = mSmallIslands[isl].jointStart;
        aCur[isl] = mSmallIslands[isl].articStart;
        rCur[isl] = mSmallIslands[isl].rcArticStart;
        pCur[isl] = mSmallIslands[isl].pointIfStart;
    }

    mSmallIslandBodyMask.resize(bodyCount, 0);
    for (PxU32 i = 0; i < bodyCount; ++i)
    {
        if (!responds(i))
            continue;
        const PxU32 root = comp[i];
        const PxU32 isl = compToIsland[root];
        if (isl == PX_MAX_U32)
            continue;
        mIslandBodies[bCur[isl]++] = i;
        if (rootOf(i) == i)
            mIslandOrder[oCur[isl]++] = i;
        if (i < mPointBodyMask.size() && mPointBodyMask[i] != 0)
            mSmallIslands[isl].hasPointNetwork = true;
        mSmallIslandBodyMask[i] = 1;
        writable[i] = 0; // Exclude from global large-component coloring.
    }

    for (PxU32 r = 0; r < mContactRowCount; ++r)
    {
        if (!mSmallIslandContactMask[r]) continue;
        const auto& h = mRows[r].header();
        const PxU32 islA = (h.bodyA < bodyCount && mSmallIslandBodyMask[h.bodyA]) ? compToIsland[comp[h.bodyA]] : PX_MAX_U32;
        const PxU32 isl = islA != PX_MAX_U32 ? islA : compToIsland[comp[h.bodyB]];
        mIslandContacts[cCur[isl]++] = r;
    }
    for (PxU32 j = 0; j < mJoints.size(); ++j)
    {
        if (!mSmallIslandJointMask[j]) continue;
        const AvbdJointSrc& src = mJoints[j];
        const PxU32 islA = (src.bodyA < bodyCount && mSmallIslandBodyMask[src.bodyA]) ? compToIsland[comp[src.bodyA]] : PX_MAX_U32;
        const PxU32 isl = islA != PX_MAX_U32 ? islA : compToIsland[comp[src.bodyB]];
        mIslandJoints[jCur[isl]++] = j;
    }
    for (PxU32 a = 0; a < mArticJoints.size(); ++a)
    {
        if (!mSmallIslandArticMask[a]) continue;
        const AvbdArticJointSrc& src = mArticJoints[a];
        const PxU32 islA = (src.parentBody < bodyCount && mSmallIslandBodyMask[src.parentBody]) ? compToIsland[comp[src.parentBody]] : PX_MAX_U32;
        const PxU32 isl = islA != PX_MAX_U32 ? islA : compToIsland[comp[src.childBody]];
        mIslandArtics[aCur[isl]++] = a;
    }
    if (allowIslandRc)
    {
        const PxU32* aOff = mFeatherstoneScratch.articBodyOffsets.begin();
        const PxU32* aIdx = mFeatherstoneScratch.articBodyIndices.begin();
        for (PxU32 a = 0; a < mArticulationArray.size(); ++a)
        {
            if (!mSmallIslandRcArticMask[a]) continue;
            const PxU32 isl = compToIsland[comp[aIdx[aOff[a]]]];
            mIslandRcArtics[rCur[isl]++] = a;
        }
    }
    for (PxU32 idx = 0; idx < mPointInterfaceRows.size(); ++idx)
    {
        const PxU32 r = mPointInterfaceRows[idx];
        const auto& h = mRows[r].header();
        const PxU32 islA = (h.bodyA < bodyCount && mSmallIslandBodyMask[h.bodyA]) ? compToIsland[comp[h.bodyA]] : PX_MAX_U32;
        const PxU32 islB = (h.bodyB < bodyCount && mSmallIslandBodyMask[h.bodyB]) ? compToIsland[comp[h.bodyB]] : PX_MAX_U32;
        const PxU32 isl = islA != PX_MAX_U32 ? islA : islB;
        if (isl != PX_MAX_U32)
            mIslandPointIfs[pCur[isl]++] = r;
    }
    mPointInterfaceRows.swap(largePointIfs);
    mStep.pointInterfaceCursor = 0;
    mStep.pointInterfaceEnd = mPointInterfaceRows.size();

    // Assign exact per-island budgets matching global solver contracts.
    for (PxU32 isl = 0; isl < smallIslandCount; ++isl)
    {
        AvbdSmallIsland& s = mSmallIslands[isl];
        const PxU32 root = comp[mIslandBodies[s.bodyStart]];
        const PxU32 rBudget = compRigidBudget[root];
        s.hasSpring = compHasSpring[root] != 0;
        if (s.rcArticCount > 0)
        {
            const PxU32 reqJointIters = s.jointCount > 0
                ? ((rBudget > 4u) ? PxClamp(rBudget * 4u, PxU32(AVBD_ITERS_JOINT), PxU32(AVBD_ITERS_ARTIC_MAX)) : AVBD_ITERS_JOINT)
                : PxMax(rBudget, PxU32(16));
            s.minIterations = s.iterationLimit = PxMax(reqJointIters, PxU32(16));
            s.contactJointClosure = false;
            s.useChebyshev = false;
        }
        else if (compAllLoop[root] && (s.jointCount > 0 || s.articCount > 0))
        {
            s.minIterations = s.iterationLimit = 4u;
            s.contactJointClosure = false;
            s.useChebyshev = false;
        }
        else if (s.articCount > 0)
        {
            s.minIterations = AVBD_ITERS_ARTIC_MAX;
            s.iterationLimit = AVBD_ITERS_ARTIC_MAX;
            s.contactJointClosure = s.jointCount > 0 && s.contactCount > 0;
            s.useChebyshev = false;
        }
        else if (s.hasPointNetwork)
        {
            s.minIterations = s.iterationLimit = PxMax(4u, rBudget);
            s.contactJointClosure = false;
            s.useChebyshev = s.contactCount == 0;
        }
        else if (s.jointCount > 0)
        {
            const PxU32 reqJointIters = (rBudget > 4u)
                ? PxClamp(rBudget * 4u, PxU32(AVBD_ITERS_JOINT), PxU32(AVBD_ITERS_ARTIC_MAX))
                : AVBD_ITERS_JOINT;
            s.minIterations = reqJointIters;
            s.contactJointClosure = s.contactCount > 0;
            s.iterationLimit = s.contactJointClosure ? PxMax(reqJointIters, AVBD_ITERS_CONTACT_JOINT_MAX) : reqJointIters;
            s.useChebyshev = s.contactCount == 0 && compAllPointLock[root] != 0;
        }
        else
        {
            s.minIterations = s.iterationLimit = rBudget;
            s.contactJointClosure = false;
            s.useChebyshev = false;
        }
    }

    // LPT order: schedule heaviest islands first so workers drain evenly.
    PxSort(mSmallIslands.begin(), mSmallIslands.size(), [](const AvbdSmallIsland& a, const AvbdSmallIsland& b)
    {
        const PxU64 wa = PxU64(a.iterationLimit) * (a.bodyCount + a.jointCount + (a.articCount + a.rcArticCount) * 4u + a.contactCount + 1u);
        const PxU64 wb = PxU64(b.iterationLimit) * (b.bodyCount + b.jointCount + (b.articCount + b.rcArticCount) * 4u + b.contactCount + 1u);
        return wa > wb;
    });

    mStep.smallIslandsPending = true;
    mStep.smallIslandsActive = true;
    mStep.smallIslandCursor = 0;
    mStep.largeBodyCount = largeBodies;
    mStep.largeJointCount = largeJoints;
    mStep.largeHasArtics = largeHasArtic;

    // Update global loop budget to cover ONLY the remaining large components.
    if (largeBodies == 0)
    {
        mStep.iterationLimit = 0;
        mStep.minimumIterations = 0;
        mStep.minimumJointIterations = 0;
        mStep.contactJointClosure = false;
        mStep.useJointChebyshev = false;
        mStep.pointIterationLimit = 0;
    }
    else
    {
        PxU32 largeIters = largeRigidBudget;
        if (largeAllLoop && (largeHasJoint || largeHasArtic))
            largeIters = 4u;
        else if (largeHasArtic)
            largeIters = AVBD_ITERS_ARTIC_MAX;
        else if (largeHasPoint && largeAllPoint)
            largeIters = PxMax(4u, largeRigidBudget);
        else if (largeHasJoint)
            largeIters = (largeRigidBudget > 4u)
                ? PxClamp(largeRigidBudget * 4u, PxU32(AVBD_ITERS_JOINT), PxU32(AVBD_ITERS_ARTIC_MAX))
                : AVBD_ITERS_JOINT;

        mStep.contactJointClosure = largeHasJoint && largeHasContact && !(largeHasPoint && largeAllPoint);
        mStep.minimumJointIterations = largeIters;
        mStep.minimumIterations = mStep.contactJointClosure ? PxMax(largeIters, AVBD_ITERS_CONTACT_JOINT_MAX) : largeIters;
        mStep.iterationLimit = mStep.minimumIterations;
        mStep.hasPointNetwork = largeHasPoint;
        mStep.allPointNetwork = largeHasPoint && largeAllPoint;
        mStep.pointIterationLimit = largeHasPoint ? PxMax(4u, largeRigidBudget) : 0u;
        mStep.useJointChebyshev = largeHasCheby || (!largeHasContact && !largeHasArtic && largeHasJoint && largeAllPoint && largeHasPoint);
        if (mStep.useJointChebyshev && mChebyPrevPosScratch.size() != bodyCount)
        {
            mChebyPrevPosScratch.resize(bodyCount);
            mChebyPrevPrevPosScratch.resize(bodyCount);
            mChebyPrevRotScratch.resize(bodyCount);
            mChebyPrevPrevRotScratch.resize(bodyCount);
            for (PxU32 bi = 0; bi < bodyCount; ++bi)
            {
                mChebyPrevPosScratch[bi] = mChebyPrevPrevPosScratch[bi] = mBodies[bi].p;
                mChebyPrevRotScratch[bi] = mChebyPrevPrevRotScratch[bi] = mBodies[bi].q;
            }
        }
    }
}

void AvbdDynamicsContext::refreshSingleArticJointInPlace(PxU32 a)
{
    AvbdArticJointSrc& src = mArticJoints[a];
    if (!src.joint || src.parentBody >= mBodies.size() || src.childBody >= mBodies.size())
        return;
    const PxU32 rowBase = mArticRowOffsets[a];
    const ArticulationJointCore& joint = *src.joint;
    const AvbdSolverBody& parent = mBodies[src.parentBody];
    const AvbdSolverBody& child = mBodies[src.childBody];
    const PxTransform frameA = PxTransform(parent.p, parent.q) * joint.parentPose;
    const PxTransform frameB = PxTransform(child.p, child.q) * joint.childPose;

    const auto writeArticSlot = [&](PxU32 slot, const PxVec3& jLinA, const PxVec3& jAngA,
        const PxVec3& jLinB, const PxVec3& jAngB, PxReal C, PxReal rho, PxReal minL, PxReal maxL,
        PxU8 flags, ArticulationJointCore* jPtr, PxU32 axis, PxReal target, PxU8 flip)
    {
        AvbdRowRef dst = mRows[rowBase + slot];
        const PxU32 sIdx = dst.header().scalarIndex;
        PxMemZero(&dst.header(), sizeof(AvbdRow));
        dst.header().scalarIndex = sIdx;
        PxMemZero(&dst.scalar(), sizeof(AvbdScalarRowPayload));
        dst.header().bodyA = src.parentBody;
        dst.header().bodyB = src.childBody;
        dst.header().flags = flags;
        dst.scalar().j.jLinA = jLinA;
        dst.scalar().j.jAngA = jAngA;
        dst.scalar().j.jLinB = jLinB;
        dst.scalar().j.jAngB = jAngB;
        dst.scalar().C0 = C;
        dst.scalar().j.CLin = C;
        dst.scalar().lambda = src.lambda[slot];
        dst.scalar().rho = rho;
        dst.scalar().minLambda = minL;
        dst.scalar().maxLambda = maxL;
        dst.scalar().j.articJoint = jPtr;
        dst.scalar().articAxis = PxU8(axis);
        dst.scalar().articFlip = flip;
        dst.scalar().j.articTarget = target;
        dst.scalar().reactionOutput = NULL;
        avbdCacheJointRowMobility(dst.header(), dst.scalar(), mBodies.begin(), mBodies.size());
    };

    const auto writeInactive = [&](PxU32 slot)
    {
        src.lambda[slot] = 0.0f;
        writeArticSlot(slot, PxVec3(0.0f), PxVec3(0.0f), PxVec3(0.0f), PxVec3(0.0f),
            0.0f, src.rho[slot], 0.0f, 0.0f, eAVBD_ROW_INACTIVE, NULL, 0, 0.0f, 0);
    };

    for (PxU32 axis = 0; axis < PxArticulationAxis::eCOUNT; ++axis)
    {
        PxVec3 jLinA, jAngA, jLinB, jAngB;
        PxReal C = 0.0f;
        const bool ok = joint.motion[axis] != PxArticulationMotion::eFREE &&
            avbdArticFrameAxis(frameA, frameB, parent.p, child.p, joint, axis,
                jLinA, jAngA, jLinB, jAngB, C);
        const PxU8 motion = joint.motion[axis];
        if (!ok)
            writeInactive(axis);
        else if (motion == PxArticulationMotion::eLOCKED)
        {
            writeArticSlot(axis, jLinA, jAngA, jLinB, jAngB, C, src.rho[axis],
                -PX_MAX_REAL, PX_MAX_REAL, 0, src.joint, axis, 0.0f, 0);
        }
        else if (motion == PxArticulationMotion::eLIMITED)
        {
            const PxReal low = joint.limits[axis].low;
            const PxReal high = joint.limits[axis].high;
            if (C < low)
                writeArticSlot(axis, jLinA, jAngA, jLinB, jAngB, C - low, src.rho[axis],
                    -PX_MAX_REAL, 0.0f, eAVBD_ROW_UNILATERAL, src.joint, axis, low, 0);
            else if (C > high)
                writeArticSlot(axis, -jLinA, -jAngA, -jLinB, -jAngB, high - C, src.rho[axis],
                    -PX_MAX_REAL, 0.0f, eAVBD_ROW_UNILATERAL, src.joint, axis, high, 1);
            else
                writeInactive(axis);
        }
        else
            writeInactive(axis);

        AvbdRowRef compiled = mRows[rowBase + axis];
        if (!(compiled.header().flags & eAVBD_ROW_INACTIVE) && (src.validStartAxes & (1u << axis)))
        {
            const PxReal startC = src.startCoordinate[axis];
            compiled.scalar().C0 = compiled.scalar().articFlip ?
                compiled.scalar().j.articTarget - startC : startC - compiled.scalar().j.articTarget;
        }
    }

    for (PxU32 axis = 0; axis < PxArticulationAxis::eCOUNT; ++axis)
    {
        PxVec3 jLinA, jAngA, jLinB, jAngB;
        PxReal C = 0.0f;
        const PxArticulationDrive& drive = joint.drives[axis];
        const PxU32 slot = PxArticulationAxis::eCOUNT + axis;
        if (joint.motion[axis] != PxArticulationMotion::eLOCKED &&
            drive.driveType != PxArticulationDriveType::eNONE &&
            drive.stiffness > 0.0f &&
            avbdArticFrameAxis(frameA, frameB, parent.p, child.p, joint, axis,
                jLinA, jAngA, jLinB, jAngB, C))
        {
            const PxReal err = C - joint.targetP[axis];
            writeArticSlot(slot, jLinA, jAngA, jLinB, jAngB, err, src.rho[slot],
                -PX_MAX_REAL, PX_MAX_REAL, eAVBD_ROW_DRIVE, src.joint, axis, joint.targetP[axis], 0);
        }
        else
            writeInactive(slot);
    }
    src.nbRows = AVBD_MAX_ARTIC_ROWS;
}

PxReal AvbdDynamicsContext::runSmallIslandPrimalSweep(const AvbdSmallIsland& isl)
{
    const PxU32 bStart = isl.bodyStart, bEnd = bStart + isl.bodyCount;
    const PxU32 oStart = isl.orderStart, oEnd = oStart + isl.orderCount;

    // Primal sweep: solve closed loops inline (zero task wakeups) and ordinary bodies in-place.
    for (PxU32 idx = oStart; idx < oEnd; ++idx)
    {
        const PxU32 root = mIslandOrder[idx];
        if (root < mRigidGroups.size() && mRigidGroups[root].leafCount && mRigidGroups[root].count > 1)
        {
            auto& loop = *mLoopScratch[mRigidGroups[root].loopSlot];
            loop.setFailed(false);
            for (unsigned walk = 0; walk < loop.n; ++walk)
            {
                const unsigned pivot = loop.post[walk];
                sampleLoopRows(root, pivot);
                if (loop.isFailed())
                    break;
                AvbdLocalNonlinearGroupArgs args = {NULL, &loop};
                args.pivot = pivot;
                mKernels.launch(AVBD_LOCAL_NONLINEAR_GROUP, &args);
                if (!args.solved)
                {
                    loop.setFailed(true);
                    break;
                }
            }
            if (!loop.isFailed())
            {
                for (unsigned pivot = 0; pivot < loop.n; ++pivot)
                    if (loop.parent[pivot] == AvbdRigidLoop::Bodies)
                        runReadyBack(root, pivot, false);
            }
            solvePrimalBlock(root);
        }
        else
        {
            solvePrimalBlock(root);
        }
    }

    PxReal primalStep = 0.0f;
    for (PxU32 idx = bStart; idx < bEnd; ++idx)
    {
        const PxU32 b = mIslandBodies[idx];
        primalStep = PxMax(primalStep, mPrimalSteps[b]);
        mBodies[b].pLin = mBodies[b].p;
        mBodies[b].qLin = mBodies[b].q;
    }
    return primalStep;
}

void AvbdDynamicsContext::runSmallIslandDualSweep(const AvbdSmallIsland& isl, bool writeWarm)
{
    const PxU32 cStart = isl.contactStart, cEnd = cStart + isl.contactCount;
    const PxU32 jStart = isl.jointStart, jEnd = jStart + isl.jointCount;
    const PxU32 aStart = isl.articStart, aEnd = aStart + isl.articCount;

    if (cStart < cEnd)
    {
        if (!mStep.localBudget && !mStep.hasParticleBlocks && !mStep.pointNetworkRetired &&
            !mStep.particlesRetired && !mStep.hasPointNetwork && mContactRowCount <= mNpContactRowCount)
        {
            applyDualRangeFastRigidIndexed(mIslandContacts.begin() + cStart, cEnd - cStart, writeWarm);
        }
        else
        {
            for (PxU32 idx = cStart; idx < cEnd; ++idx)
            {
                const PxU32 r = mIslandContacts[idx];
                applyDualRange(r, r + 1);
            }
        }
    }
    for (PxU32 idx = jStart; idx < jEnd; ++idx)
    {
        const PxU32 j = mIslandJoints[idx];
        const AvbdJointSrc& src = mJoints[j];
        const PxU32 rowStart = mJointRowOffsets[j];
        applyDualRange(rowStart, rowStart + src.nbRows);
        avbdSyncJointDualState(mRows, rowStart, src.nbRows, mJointStates[src.payloadIndex]);
    }
    for (PxU32 idx = aStart; idx < aEnd; ++idx)
    {
        const PxU32 a = mIslandArtics[idx];
        AvbdArticJointSrc& src = mArticJoints[a];
        const PxU32 rowStart = mArticRowOffsets[a];
        applyDualRange(rowStart, rowStart + src.nbRows);
        for (PxU32 r = 0; r < src.nbRows; ++r)
        {
            const AvbdRowConstRef row = mRows[rowStart + r];
            src.lambda[r] = row.scalar().lambda;
            src.rho[r] = row.scalar().rho;
        }
    }
}

bool AvbdDynamicsContext::checkSmallIslandConvergence(
    const AvbdSmallIsland& isl, PxReal primalStep, PxReal feasibilityTolerance, PxU32& convergedSweeps) const
{
    const PxU32 cStart = isl.contactStart, cEnd = cStart + isl.contactCount;
    AvbdContactClosureAccum closure;
    for (PxU32 idx = cStart; idx < cEnd; ++idx)
    {
        const PxU32 ri = mIslandContacts[idx];
        if (ri >= mNpContactRowCount)
            continue;
        avbdAccumulateNpContactClosure(mRows[ri], mBodies, getLengthScale(), closure);
    }
    if (avbdIsContactJointSweepConverged(closure, isl.hasSpring, primalStep, feasibilityTolerance))
        ++convergedSweeps;
    else
        convergedSweeps = 0;
    return convergedSweeps >= 2u;
}

void AvbdDynamicsContext::solveSmallIsland(PxU32 islandIdx)
{
    AvbdSmallIsland& isl = mSmallIslands[islandIdx];
    const PxU32 bStart = isl.bodyStart;
    const PxU32 jStart = isl.jointStart, jEnd = jStart + isl.jointCount;
    const PxU32 aStart = isl.articStart, aEnd = aStart + isl.articCount;
    const PxU32 pStart = isl.pointIfStart, pEnd = pStart + isl.pointIfCount;

    for (PxU32 idx = pStart; idx < pEnd; ++idx)
        conditionPointInterface(mIslandPointIfs[idx]);

    PxVec3 chebyPrevP[64], chebyPrevPrevP[64];
    PxQuat chebyPrevQ[64], chebyPrevPrevQ[64];
    PxReal chebyOmega = 1.0f;
    if (isl.useChebyshev && isl.bodyCount <= 64u)
    {
        for (PxU32 k = 0; k < isl.bodyCount; ++k)
        {
            const PxU32 b = mIslandBodies[bStart + k];
            chebyPrevP[k] = chebyPrevPrevP[k] = mBodies[b].p;
            chebyPrevQ[k] = chebyPrevPrevQ[k] = mBodies[b].q;
        }
    }

    PxU32 convergedSweeps = 0;
    isl.completedSweeps = 0;
    isl.convergedSweeps = 0;
    isl.topologyFailPrimalStep = 0.0f;
    const PxReal feasibilityTolerance = AVBD_NP_JOINT_CLOSURE_REL_TOL * PxMax(getLengthScale(), 1.0e-6f);

    for (PxU32 iter = 0; iter < isl.iterationLimit && !mLocalDomainFailed; ++iter)
    {
        if (isl.useChebyshev && isl.bodyCount <= 64u)
        {
            for (PxU32 k = 0; k < isl.bodyCount; ++k)
            {
                const PxU32 b = mIslandBodies[bStart + k];
                chebyPrevPrevP[k] = chebyPrevP[k];
                chebyPrevPrevQ[k] = chebyPrevQ[k];
                chebyPrevP[k] = mBodies[b].p;
                chebyPrevQ[k] = mBodies[b].q;
            }
        }

        const PxReal primalStep = runSmallIslandPrimalSweep(isl);

        // Refresh joints and articulations in-place within this island's disjoint row slices.
        bool topoChanged = false;
        for (PxU32 idx = jStart; idx < jEnd; ++idx)
        {
            if (!refreshSingleJointInPlace(mIslandJoints[idx]))
            {
                topoChanged = true;
                break;
            }
        }
        if (topoChanged)
        {
            isl.topologyFailIter = iter;
            isl.topologyFailPrimalStep = primalStep;
            isl.convergedSweeps = convergedSweeps;
            PxAtomicExchange(&mIslandTopologyFallback, 1);
            return;
        }
        for (PxU32 idx = aStart; idx < aEnd; ++idx)
            refreshSingleArticJointInPlace(mIslandArtics[idx]);

        const bool writeWarm = (iter + 1u >= isl.iterationLimit) || isl.contactJointClosure;
        runSmallIslandDualSweep(isl, writeWarm);
        ++isl.completedSweeps;

        if (isl.rcArticCount > 0)
        {
            const bool allowSnap = (iter + 1u < isl.iterationLimit);
            bool anyApplied = false, anyPoseMoved = false, anyScaleBoosted = false;
            for (PxU32 k = isl.rcArticStart; k < isl.rcArticStart + isl.rcArticCount; ++k)
                stepSingleFeatherstoneArticulation(mIslandRcArtics[k], allowSnap, anyApplied, anyPoseMoved, anyScaleBoosted);
            if (anyScaleBoosted && isl.contactCount > 0)
            {
                for (PxU32 idx = isl.contactStart; idx < isl.contactStart + isl.contactCount; ++idx)
                {
                    const PxU32 rowIdx = mIslandContacts[idx];
                    const auto& hdr = mRows[rowIdx].header();
                    const bool hasArtic =
                        (hdr.bodyA < mBodies.size() && mBodies[hdr.bodyA].hasArticEffMass) ||
                        (hdr.bodyB < mBodies.size() && mBodies[hdr.bodyB].hasArticEffMass);
                    if (hasArtic)
                    {
                        avbdFloorContactRho(mRows[rowIdx], mBodies, mDt);
                        if (mRows[rowIdx].scalar().lambda < 0.0f)
                            avbdFloorLoadedContactTangentRho(mRows[rowIdx], mBodies, mDt);
                    }
                }
            }
        }

        if (isl.useChebyshev && isl.bodyCount <= 64u && iter >= 2u)
        {
            const PxReal chebyRho = (mAvbdConfig.chebyshevRho > 0.0f) ? mAvbdConfig.chebyshevRho : AVBD_JOINT_CHEBYSHEV_RHO;
            const bool adaptiveGuard = mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eENABLE_ADAPTIVE_CHEBYSHEV);
            chebyOmega = avbdNextChebyshevOmega(iter, chebyOmega, chebyRho);
            for (PxU32 k = 0; k < isl.bodyCount; ++k)
            {
                const PxU32 bi = mIslandBodies[bStart + k];
                AvbdSolverBody& b = mBodies[bi];
                if (b.invMass <= 0.0f || b.isKinematic)
                    continue;
                avbdApplyChebyshevBodyStep(b, chebyPrevPrevP[k], chebyPrevPrevQ[k], chebyOmega, adaptiveGuard, &chebyPrevP[k]);
            }
        }

        if (isl.contactJointClosure && iter + 1u >= isl.minIterations &&
            checkSmallIslandConvergence(isl, primalStep, feasibilityTolerance, convergedSweeps))
            break;
    }
}

void AvbdDynamicsContext::finishFallbackSmallIslands()
{
    mTopologyCache.valid = false;
    // Rare path: a joint inside a small island changed row count mid-step.
    // Re-enter the exact same per-island iteration protocol sequentially after
    // rebuilding mRows/mRowProgram, avoiding redundant first-iter joint refresh.
    if (mStep.fusedDualDirty)
        writeJointDualState();
    const PxReal feasibilityTolerance = AVBD_NP_JOINT_CLOSURE_REL_TOL * PxMax(getLengthScale(), 1.0e-6f);
    for (PxU32 islIdx = 0; islIdx < mSmallIslands.size() && !mLocalDomainFailed; ++islIdx)
    {
        AvbdSmallIsland& isl = mSmallIslands[islIdx];
        if (isl.topologyFailIter == PX_MAX_U32)
            continue;
        (void)refreshJointRows(false);
        compileRowProgram();
        if (mLocalDomainFailed)
            return;
        mStep.rowProgramValid = true;
        PxU32 convergedSweeps = isl.convergedSweeps;
        for (PxU32 iter = isl.topologyFailIter; iter < isl.iterationLimit && !mLocalDomainFailed; ++iter)
        {
            PxReal primalStep = isl.topologyFailPrimalStep;
            if (iter > isl.topologyFailIter)
            {
                primalStep = runSmallIslandPrimalSweep(isl);
                if (refreshJointRows(false))
                {
                    compileRowProgram();
                    if (mLocalDomainFailed)
                        return;
                    mStep.rowProgramValid = true;
                }
            }
            const bool writeWarm = (iter + 1u >= isl.iterationLimit) || isl.contactJointClosure;
        runSmallIslandDualSweep(isl, writeWarm);
            ++isl.completedSweeps;
            if (isl.rcArticCount > 0)
            {
                const bool allowSnap = (iter + 1u < isl.iterationLimit);
                bool anyApplied = false, anyPoseMoved = false, anyScaleBoosted = false;
                for (PxU32 k = isl.rcArticStart; k < isl.rcArticStart + isl.rcArticCount; ++k)
                    stepSingleFeatherstoneArticulation(mIslandRcArtics[k], allowSnap, anyApplied, anyPoseMoved, anyScaleBoosted);
                if (anyScaleBoosted && isl.contactCount > 0)
                {
                    for (PxU32 idx = isl.contactStart; idx < isl.contactStart + isl.contactCount; ++idx)
                    {
                        const PxU32 rowIdx = mIslandContacts[idx];
                        const auto& hdr = mRows[rowIdx].header();
                        const bool hasArtic =
                            (hdr.bodyA < mBodies.size() && mBodies[hdr.bodyA].hasArticEffMass) ||
                            (hdr.bodyB < mBodies.size() && mBodies[hdr.bodyB].hasArticEffMass);
                        if (hasArtic)
                        {
                            avbdFloorContactRho(mRows[rowIdx], mBodies, mDt);
                            if (mRows[rowIdx].scalar().lambda < 0.0f)
                                avbdFloorLoadedContactTangentRho(mRows[rowIdx], mBodies, mDt);
                        }
                    }
                }
            }
            if (isl.contactJointClosure && iter + 1u >= isl.minIterations &&
                checkSmallIslandConvergence(isl, primalStep, feasibilityTolerance, convergedSweeps))
                break;
        }
    }
}

namespace
{
static PX_FORCE_INLINE PxU32 avbdComputeBodyTopologySig(const AvbdSolverBody& b)
{
    return (avbdBodyResponds(b) ? 1u : 0u) |
        (b.artic ? 2u : 0u) |
        ((b.core && b.core->lockFlags) ? 4u : 0u) |
        ((!b.invInertia.x || !b.invInertia.y || !b.invInertia.z) ? 8u : 0u) |
        (b.motion.kind ? 16u : 0u) |
        ((b.core ? PxU32(b.core->solverIterationCounts & 0xff) : 0u) << 8);
}

static PX_FORCE_INLINE PxU64 avbdComputeRowTopologySig(const AvbdRowConstRef& row)
{
    const PxU32 maskBits = eAVBD_ROW_INACTIVE | eAVBD_ROW_CONTACT | eAVBD_ROW_DRIVE |
        eAVBD_ROW_POINT_LOCK | eAVBD_ROW_UNILATERAL;
    const AvbdRow& h = row.header();
    const PxU64 a = h.bodyA == PX_MAX_U32 ? ((1ull << 22) - 1ull) : PxU64(h.bodyA);
    const PxU64 b = h.bodyB == PX_MAX_U32 ? ((1ull << 22) - 1ull) : PxU64(h.bodyB);
    const PxU64 fl = PxU64(h.flags & maskBits);
    const PxU64 kn = PxU64(h.kernelId & 0xfu);
    const PxU64 eq = (row.hasScalar() && row.scalar().minLambda <= -PX_MAX_F32 && row.scalar().maxLambda >= PX_MAX_F32) ? 1ull : 0ull;
    const PxU64 rad = (row.hasScalar() && (h.flags & eAVBD_ROW_CONTACT) && row.scalar().c.contactRadius > 0.0f) ? 1ull : 0ull;
    return a | (b << 22) | (fl << 44) | (kn << 52) | (eq << 56) | (rad << 57);
}

static PX_FORCE_INLINE PxU64 avbdComputeJointTopologySig(
    const AvbdJointSrc& src, const PxArray<AvbdJointState>& jointStates)
{
    const PxU64 a = src.bodyA == PX_MAX_U32 ? ((1ull << 22) - 1ull) : PxU64(src.bodyA);
    const PxU64 b = src.bodyB == PX_MAX_U32 ? ((1ull << 22) - 1ull) : PxU64(src.bodyB);
    const bool pl = src.payloadIndex < jointStates.size() && jointStates[src.payloadIndex].pointLock != 0;
    return a | (b << 22) | (PxU64(src.nbRows & 0x3fu) << 44) | (PxU64(pl) << 50);
}

static PX_FORCE_INLINE PxU64 avbdComputeArticTopologySig(const AvbdArticJointSrc& src)
{
    const PxU64 pa = src.parentBody == PX_MAX_U32 ? ((1ull << 22) - 1ull) : PxU64(src.parentBody);
    const PxU64 ch = src.childBody == PX_MAX_U32 ? ((1ull << 22) - 1ull) : PxU64(src.childBody);
    return pa | (ch << 22) | (PxU64(src.nbRows & 0x3fu) << 44);
}
} // namespace

bool AvbdDynamicsContext::isTopologyCacheEligible() const
{
    return !mStep.config.disableTopologyCache && mStep.iteration == 0 &&
        !mStep.usesCommonStepContract() && !mStep.localBudget &&
        !mStep.hasParticleBlocks &&
        mRowSupports.empty() && mSurfacePrefix.empty() && mBlocks.size() == mBodies.size() &&
        mBodies.size() < (1u << 22);
}

bool AvbdDynamicsContext::tryReuseCompiledTopology()
{
    if (!mTopologyCache.valid || !isTopologyCacheEligible())
        return false;

    const AvbdTopologyCache& c = mTopologyCache;
    if (c.bodyCount != mBodies.size() || c.blockCount != mBlocks.size() || c.rowCount != mRows.size() ||
        c.contactRowCount != mContactRowCount || c.npContactRowCount != mNpContactRowCount ||
        c.jointCount != mJoints.size() || c.articCount != mArticJoints.size() || c.workers != mStep.workers ||
        c.jointSig.size() != mJoints.size() || c.articSig.size() != mArticJoints.size() ||
        (!mJoints.empty() && mJointRowOffsets.size() != mJoints.size()) ||
        (!mArticJoints.empty() && mArticRowOffsets.size() != mArticJoints.size()) ||
        mRowProgram.rowOffsets.size() != mRows.size() + 1u ||
        mRowProgram.blockOffsets.size() != mBlocks.size() + 1u)
        return false;

    for (PxU32 i = 0; i < mBodies.size(); ++i)
        if (avbdComputeBodyTopologySig(mBodies[i]) != c.bodySig[i])
            return false;

    for (PxU32 r = 0; r < mRows.size(); ++r)
        if (avbdComputeRowTopologySig(mRows[r]) != c.rowSig[r])
            return false;

    for (PxU32 j = 0; j < mJoints.size(); ++j)
        if (avbdComputeJointTopologySig(mJoints[j], mJointStates) != c.jointSig[j])
            return false;

    for (PxU32 aIdx = 0; aIdx < mArticJoints.size(); ++aIdx)
        if (avbdComputeArticTopologySig(mArticJoints[aIdx]) != c.articSig[aIdx])
            return false;

    mStep.rowProgramValid = true;
    mStep.iterationLimit = c.iterationLimit;
    mStep.minimumIterations = c.minimumIterations;
    mStep.minimumJointIterations = c.minimumJointIterations;
    mStep.contactJointClosure = c.contactJointClosure;
    mStep.useJointChebyshev = c.useJointChebyshev;
    mStep.hasPointNetwork = c.hasPointNetwork;
    mStep.allPointNetwork = c.allPointNetwork;
    mStep.hasPointChebyshev = c.hasPointChebyshev;
    mStep.pointIterationLimit = c.pointIterationLimit;
    mStep.pointInterfaceCursor = 0;
    mStep.pointInterfaceEnd = mPointInterfaceRows.size();
    mStep.largeBodyCount = c.largeBodyCount;
    mStep.largeJointCount = c.largeJointCount;
    mStep.largeHasArtics = c.largeHasArtics;
    mStep.smallIslandsPending = !mSmallIslands.empty();
    mStep.smallIslandsActive = !mSmallIslands.empty();
    mStep.smallIslandCursor = 0;
    mIslandTopologyFallback = 0;
    for (PxU32 isl = 0; isl < mSmallIslands.size(); ++isl)
    {
        mSmallIslands[isl].topologyFailIter = PX_MAX_U32;
        mSmallIslands[isl].completedSweeps = 0;
        mSmallIslands[isl].convergedSweeps = 0;
        mSmallIslands[isl].topologyFailPrimalStep = 0.0f;
    }
    mStep.chebyOmega = 1.0f;
    if (mStep.useJointChebyshev)
    {
        mChebyPrevPosScratch.resize(mBodies.size());
        mChebyPrevPrevPosScratch.resize(mBodies.size());
        mChebyPrevRotScratch.resize(mBodies.size());
        mChebyPrevPrevRotScratch.resize(mBodies.size());
        for (PxU32 i = 0; i < mBodies.size(); ++i)
        {
            mChebyPrevPosScratch[i] = mChebyPrevPrevPosScratch[i] = mBodies[i].p;
            mChebyPrevRotScratch[i] = mChebyPrevPrevRotScratch[i] = mBodies[i].q;
        }
    }
    return true;
}

void AvbdDynamicsContext::saveCompiledTopology()
{
    mTopologyCache.valid = false;
    if (mLocalDomainFailed || !isTopologyCacheEligible())
        return;

    AvbdTopologyCache& c = mTopologyCache;
    c.bodyCount = mBodies.size();
    c.blockCount = mBlocks.size();
    c.rowCount = mRows.size();
    c.contactRowCount = mContactRowCount;
    c.npContactRowCount = mNpContactRowCount;
    c.jointCount = mJoints.size();
    c.articCount = mArticJoints.size();
    c.workers = mStep.workers;
    c.iterationLimit = mStep.iterationLimit;
    c.minimumIterations = mStep.minimumIterations;
    c.minimumJointIterations = mStep.minimumJointIterations;
    c.contactJointClosure = mStep.contactJointClosure;
    c.useJointChebyshev = mStep.useJointChebyshev;
    c.hasPointNetwork = mStep.hasPointNetwork;
    c.allPointNetwork = mStep.allPointNetwork;
    c.hasPointChebyshev = mStep.hasPointChebyshev;
    c.pointIterationLimit = mStep.pointIterationLimit;
    c.largeBodyCount = mStep.largeBodyCount;
    c.largeJointCount = mStep.largeJointCount;
    c.largeHasArtics = mStep.largeHasArtics;

    c.bodySig.resizeUninitialized(mBodies.size());
    for (PxU32 i = 0; i < mBodies.size(); ++i)
        c.bodySig[i] = avbdComputeBodyTopologySig(mBodies[i]);

    c.rowSig.resizeUninitialized(mRows.size());
    for (PxU32 r = 0; r < mRows.size(); ++r)
        c.rowSig[r] = avbdComputeRowTopologySig(mRows[r]);

    c.jointSig.resizeUninitialized(mJoints.size());
    for (PxU32 j = 0; j < mJoints.size(); ++j)
        c.jointSig[j] = avbdComputeJointTopologySig(mJoints[j], mJointStates);

    c.articSig.resizeUninitialized(mArticJoints.size());
    for (PxU32 aIdx = 0; aIdx < mArticJoints.size(); ++aIdx)
        c.articSig[aIdx] = avbdComputeArticTopologySig(mArticJoints[aIdx]);
    c.valid = true;
}
