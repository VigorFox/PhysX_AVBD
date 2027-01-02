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

// Included inside physx::Dy, beside the other row-compilation entry points.
// Per-surface prescribed-support fast-path admission: allows one or more
// cloth sheets to coexist with dynamic rigid bodies, joints, Chainmail, and
// articulations in the same PxScene without whole-scene veto.
namespace
{
enum AvbdSheetAdmissionReason : PxU8
{
    eSHEET_ADMITTED = 0,
    eSHEET_NO_REST_MESH = 1,
    eSHEET_NO_NP_STATE = 2,
    eSHEET_UNSUPPORTED_CORE_OR_MATERIAL = 3,
    eSHEET_UNSUPPORTED_CONTACT_MANAGER = 4,
    eSHEET_DYNAMIC_RIGID_COUPLING = 5,
    eSHEET_REST_CHART_MISMATCH = 6,
    eSHEET_BAKE_FAILED = 7
};

struct AvbdSheetContactSource
{
    const PxsDeformableContactOutput* contacts;
    PxU32 side, body;
    PxReal rest;
};

template<typename FindBodyFn>
static AvbdSheetAdmissionReason avbdEvaluateSheetAdmission(
    const AvbdIslandSurfaceCache& cache,
    PxsContactManagerOutputIterator& outputIterator,
    const PxArray<AvbdSolverBody>& bodies,
    const FindBodyFn& findBodyFast,
    PxArray<AvbdSheetContactSource>& outSources)
{
    outSources.clear();
    if (!cache.restMesh)
        return eSHEET_NO_REST_MESH;
    const auto* state = PxsDeformableNpState::get(cache.surface->getSim());
    if (!state)
        return eSHEET_NO_NP_STATE;
    const auto& core = cache.surface->getCore();
    if (core.materialHandles.size() != 1 || core.nbCollisionSubsteps != 1 ||
        core.nbCollisionPairUpdatesPerTimestep != 1 || !state->view.selfCollision() ||
        core.cpuElasticityDamping != 0 || core.cpuBendingDamping != 0 ||
        core.linearDamping != 0 || !(core.cpuThickness > 0))
        return eSHEET_UNSUPPORTED_CORE_OR_MATERIAL;

    for (const auto* cm : state->managers)
    {
        if (!cm)
            return eSHEET_UNSUPPORTED_CONTACT_MANAGER;
        const auto& unit = cm->getWorkUnit();
        if (unit.mNpIndex & PxsContactManagerBase::NEW_CONTACT_MANAGER_MASK)
            return eSHEET_UNSUPPORTED_CONTACT_MANAGER;
        if (unit.mFlags & PxcNpWorkUnitFlag::eDISABLE_RESPONSE)
            continue;
        if (unit.mFlags & (PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT | PxcNpWorkUnitFlag::eDOMINANCE_0 |
            PxcNpWorkUnitFlag::eDOMINANCE_1 | PxcNpWorkUnitFlag::eARTICULATION_BODY0 | PxcNpWorkUnitFlag::eARTICULATION_BODY1))
            return eSHEET_UNSUPPORTED_CONTACT_MANAGER;
        const auto* facts = outputIterator.getContactManagerOutput(unit.mNpIndex).geometry;
        if (!facts || !facts->deformableOutput || !facts->deformableOutput->valid)
            return eSHEET_UNSUPPORTED_CONTACT_MANAGER;
        const PxU32 side = facts->deformable[0] == &state->view ? 0u : 1u;
        if (facts->deformable[side] != &state->view || facts->deformable[1 - side])
            return eSHEET_UNSUPPORTED_CONTACT_MANAGER;
        const auto kind = facts->shapes[1 - side].kind;
        if (kind != PxsContactShapeGeometry::eSPHERE && kind != PxsContactShapeGeometry::ePLANE)
            return eSHEET_UNSUPPORTED_CONTACT_MANAGER;
        const auto& output = *facts->deformableOutput;
        if (output.damping != 0 || output.restitution != 0 || unit.mRestDistance < 0)
            return eSHEET_UNSUPPORTED_CONTACT_MANAGER;
        const auto* rigid = side ? unit.mRigidCore0 : unit.mRigidCore1;
        const PxU32 body = findBodyFast(static_cast<const PxsBodyCore*>(rigid));
        const PxU32 flag = side ? PxcNpWorkUnitFlag::eDYNAMIC_BODY0 : PxcNpWorkUnitFlag::eDYNAMIC_BODY1;
        if (unit.mFlags & flag)
        {
            // Dynamic rigid coupling requires the general heterogeneous solver;
            // kinematic rigid bodies are prescribed boundaries and stay admitted.
            if (body == PX_MAX_U32 || !bodies[body].isKinematic)
                return eSHEET_DYNAMIC_RIGID_COUPLING;
        }
        outSources.pushBack({&output, side, body, unit.mRestDistance});
    }
    return eSHEET_ADMITTED;
}

static AvbdSheetAdmissionReason avbdEnsureBakedSheetProgram(
    AvbdIslandSurfaceCache& cache, const AvbdSurfaceProgram::Material& mat)
{
    if (cache.sheet)
    {
        const auto& old = cache.sheet->material;
        if (old.youngs != mat.youngs || old.poissons != mat.poissons || old.thickness != mat.thickness ||
            old.bendingStiffness != mat.bendingStiffness)
        {
            PX_DELETE(cache.sheet);
            cache.sheet = NULL;
        }
    }
    if (!cache.sheet)
    {
        const auto& core = cache.surface->getCore();
        const PxVec3* chart = cache.restMesh->getVertices();
        for (PxU32 v = 0; v < cache.nbParticles; ++v)
            if (core.restPosition[v].getXYZ() != chart[v])
                return eSHEET_REST_CHART_MISMATCH;
        auto* sheet = PX_NEW(AvbdSurfaceProgram)();
        if (!sheet->bake(*cache.restMesh, mat))
        {
            PX_DELETE(sheet);
            return eSHEET_BAKE_FAILED;
        }
        cache.sheet = sheet;
    }
    return eSHEET_ADMITTED;
}

static bool avbdCompileSheetRigidContacts(
    AvbdSurfaceProgram& sheet,
    const PxArray<AvbdSheetContactSource>& sources,
    const PxArray<AvbdSolverBody>& bodies,
    volatile PxI32& localDomainFailed)
{
    for (const AvbdSheetContactSource& source : sources)
    {
        const PxU32 side = source.side;
        const auto& output = *source.contacts;
        for (PxU32 j = 0; j < output.count; ++j)
        {
            const auto& hit = output.contacts[j];
            SurfaceRigidRow row = {};
            row.normal = side ? -hit.normal : hit.normal;
            row.endPoint = hit.point[1 - side];
            row.gap = hit.separation - source.rest;
            row.restOffset = source.rest;
            row.friction = output.friction;
            row.body = source.body;
            row.rigidTravel = PxVec3(0.f);
            const PxU32 feature = hit.feature[side];
            const bool vertex = (hit.vertexMask & (1u << side)) != 0;
            if (feature >= (vertex ? sheet.table.count : sheet.table.faces) || !row.normal.isNormalized() ||
                !row.endPoint.isFinite() || !PxIsFinite(row.gap))
            {
                localDomainFailed = 1;
                return false;
            }
            row.arity = vertex ? 1u : 3u;
            row.weights = vertex ? PxVec3(1, 0, 0) : hit.weights[side].getXYZ();
            for (PxU32 k = 0; k < row.arity; ++k)
                row.vertices[k] = vertex ? feature : vnode(sheet.triangles[feature], k);
            PxU32 halfSpace = 1u;
            if (row.arity == 3u)
            {
                const PxVec3 anchor = hit.point[side];
                const PxReal tol = 1.e-3f * (1.f + anchor.abs().maxElement());
                for (PxU32 k = 0; k < 3u; ++k)
                    if (row.normal.dot(sheet.positions[row.vertices[k]].getXYZ() - anchor) < -tol)
                        halfSpace = 0u;
            }
            row.isHalfSpace = halfSpace;
            if (source.body != PX_MAX_U32)
            {
                const auto& b = bodies[source.body];
                const PxTransform start(b.pStart, b.qStart), end(b.pHat, b.qHat);
                const PxVec3 anchor = hit.point[side];
                row.rigidTravel = end.transform(start.transformInv(anchor)) - anchor;
                row.endPoint = end.transform(start.transformInv(row.endPoint));
                row.normal = end.q.rotate(start.q.rotateInv(row.normal));
            }
            if (!row.weights.isFinite() || PxAbs(row.weights.x + row.weights.y + row.weights.z - 1.f) > 1.e-4f ||
                !PxIsFinite(row.friction) || row.friction < 0 || !row.rigidTravel.isFinite() ||
                !row.endPoint.isFinite() || !row.normal.isNormalized())
            {
                localDomainFailed = 1;
                return false;
            }
            sheet.contacts.pushBack(row);
        }
    }
    return true;
}
} // namespace

bool AvbdDynamicsContext::compileSheetProgram()
{
    mSheetPrograms.clear();
    mStep.sheetOnly = false;
    mStep.sheetIndex = 0;
    mStep.sheetIteration = 0;
    mStep.sheetSweepPrepared = false;
    for (auto& item : mIslandSurfaceCache)
        item.sheetAdmitted = false;

    if (mStep.localBudget != 4 || !mAttachmentRows.empty())
        return false;

    AvbdBodyIndex bodyIndices;
    bool bodyIndexBuilt = false;
    const auto findBodyFast = [&](const PxsBodyCore* core) -> PxU32
    {
        if (!core) return PX_MAX_U32;
        if (!bodyIndexBuilt) { bodyIndices.build(mBodies); bodyIndexBuilt = true; }
        return bodyIndices.find(core);
    };

    PxArray<AvbdSheetContactSource> sources;
    bool anyGeneralSurface = false;
    for (auto& item : mIslandSurfaceCache)
    {
        if (item.liveStamp != mIslandSurfaceLiveStamp || !item.surface)
            continue;
        if (avbdEvaluateSheetAdmission(item, mOutputIterator, mBodies, findBodyFast, sources) != eSHEET_ADMITTED)
        {
            anyGeneralSurface = true;
            continue;
        }
        const auto& core = item.surface->getCore();
        const AvbdSurfaceProgram::Material mat = {core.cpuYoungs, core.cpuPoissons, core.cpuThickness, core.cpuBendingStiffness};
        if (avbdEnsureBakedSheetProgram(item, mat) != eSHEET_ADMITTED)
        {
            anyGeneralSurface = true;
            continue;
        }
        auto& sheet = *item.sheet;
        // Admitted sheets have no writable rigid neighbours. Each keeps
        // its own budget even if other sheets share the same support.
        sheet.positionIterations = mStep.config.hasLocalIterationOverride ? mStep.localBudget :
            PxMax(4u, PxU32(core.solverIterationCounts & 0xff));
        sheet.begin(item.particles);
        (void)avbdCompileSheetRigidContacts(sheet, sources, mBodies, mLocalDomainFailed);
        item.hasContact = !sheet.contacts.empty();
        item.sheetAdmitted = true;
        mSheetPrograms.pushBack(&sheet);
    }

    if (mSheetPrograms.empty())
        return false;

    bool hasDynamicRigid = false;
    for (const auto& body : mBodies)
        if (!body.isKinematic) { hasDynamicRigid = true; break; }

    const bool hasGeneralDeformable = anyGeneralSurface || anyCoupledDeformableVolume();
    if (!hasGeneralDeformable)
    {
        mNodalShellMaterials.clear();
        mNodalFriction.clear();
        mStep.hasParticleBlocks = false;
        if (!hasDynamicRigid && mContactList.empty() && mJoints.empty() && mArticJoints.empty())
        {
            for (auto& body : mBodies) { body.p = body.pHat; body.q = body.qHat; }
            mRows.clear();
            mContactWarm.clear();
            mNpContactRowCount = 0;
            mContactRowCount = 0;
            mStep.sheetOnly = true;
            mStep.sheet = mSheetPrograms[0];
            return true;
        }
        // Coexisting sheet(s) + dynamic rigids/joints/Chainmail: release the rigid
        // pipeline from forced localBudget unless explicitly requested by env.
        if (!mStep.researchEnvRequested)
        {
            mStep.stepContract = StepState::eCONTRACT_RIGID;
            mStep.localBudget = 0;
        }
    }
    mStep.sheet = mSheetPrograms[0];
    return false;
}

bool AvbdDynamicsContext::dispatchSheetRanges()
{
    while (mStep.sheetIndex < mSheetPrograms.size())
    {
        AvbdSurfaceProgram& sheet = *mSheetPrograms[mStep.sheetIndex];
        mStep.sheet = &sheet;
        const PxU32 sheetBudget = sheet.positionIterations;
        while (mStep.sheetIteration < sheetBudget)
        {
            if (!mStep.sheetSweepPrepared)
            {
                sheet.bakeRanges(mStep.sheetIteration, sheetBudget);
                mStep.sheetSweepPrepared = true;
            }
            for (;;)
            {
                // A completed wave is the only place where a device-style counter
                // can be consumed as the size of the following task range.
                if (sheet.diagnostics[3] || sheet.pairCount > sheet.table.pairCapacity ||
                    sheet.featureCount > sheet.table.featureCapacity)
                {
                    mLocalDomainFailed = 1;
                    return true;
                }
                if (sheet.next == sheet.work.size())
                    break;
                sheet.active = sheet.work[sheet.next++];
                const auto op = sheet.active.op;
                PxU32 size = sheet.active.size;
                if (op == AvbdSurfaceProgram::Certify) size = PxU32(sheet.pairCount);
                if (op == AvbdSurfaceProgram::Recenter) size = sheet.featureCount;
                if (op == AvbdSurfaceProgram::Dual) size = PxMax(sheet.featureCount, sheet.rowCount);
                if (!size) continue;
                const PxU32 workers = mStep.continuation ? PxClamp(mStep.workers, 1u, PxU32(AvbdCpuBatch::TaskLimit)) : 1u;
                mMaterialStep = op == AvbdSurfaceProgram::Restrict ? 16u : 128u;
                const PxU32 lanes = PxMin(workers, 1 + (size - 1) / mMaterialStep);
                PxU32 empty[AvbdCpuBatch::TaskLimit] = {};
                mMaterialCursor = 0;
                mMaterialEnd = size;
                if (!submitLocalWave(SheetRangeStage, lanes, empty, empty))
                    return false;
            }
            ++mStep.sheetIteration;
            mStep.sheetSweepPrepared = false;
        }
        if (mStep.config.commonStats)
            std::fprintf(stderr, "[AVBD_SHEET_SWEEPS] index=%u iterations=%u\n", mStep.sheetIndex, mStep.sheetIteration);
        if (mStep.sheetOnly)
            mStep.iteration = mStep.iterationLimit = PxMax(mStep.iterationLimit, mStep.sheetIteration);
        ++mStep.sheetIndex;
        mStep.sheetIteration = 0;
        mStep.sheetSweepPrepared = false;
    }
    return true;
}
