// SPDX-License-Identifier: BSD-3-Clause
// Included inside physx::Dy, beside the other row-compilation entry points.
bool AvbdDynamicsContext::compileSheetProgram()
{
#if !PX_SUPPORT_GPU_PHYSX
    if(mStep.localBudget!=4 || anyCoupledDeformableVolume() || mNpContactRowCount ||
       !mJoints.empty() || !mArticJoints.empty() || !mAttachmentRows.empty())return false;
    for(const auto& body:mBodies)if(!body.isKinematic)return false;
    AvbdIslandSurfaceCache* cache=NULL;
    for(auto& item:mIslandSurfaceCache)
    {
        if(item.liveStamp!=mIslandSurfaceLiveStamp || !item.surface)continue;
        if(cache)return false;
        cache=&item;
    }
    if(!cache || !cache->restMesh)return false;
    const auto& core=cache->surface->getCore();
    if(core.materialHandles.size()!=1 || core.nbCollisionSubsteps!=1 ||
       core.nbCollisionPairUpdatesPerTimestep!=1 || !core.cpuGeometry.selfCollision() || core.cpuElasticityDamping!=0 ||
       core.cpuBendingDamping!=0 || core.linearDamping!=0 || !(core.cpuThickness>0))return false;

    // Check the complete support set before accepting a prescribed-boundary
    // specialization. Dynamic partners must keep their joint local equation.
    struct Source
    {
        const PxsDeformableContactOutput* contacts;
        PxU32 side,body;
        PxReal rest;
    };
    PxArray<Source> sources;
    for(const auto* cm:core.cpuContactManagers)
    {
        if(!cm)return false;
        const auto& unit=cm->getWorkUnit();
        if(unit.mNpIndex&PxsContactManagerBase::NEW_CONTACT_MANAGER_MASK)return false;
        if(unit.mFlags&PxcNpWorkUnitFlag::eDISABLE_RESPONSE)continue;
        if(unit.mFlags&(PxcNpWorkUnitFlag::eMODIFIABLE_CONTACT|PxcNpWorkUnitFlag::eDOMINANCE_0|
            PxcNpWorkUnitFlag::eDOMINANCE_1|PxcNpWorkUnitFlag::eARTICULATION_BODY0|PxcNpWorkUnitFlag::eARTICULATION_BODY1))return false;
        const auto* facts=mOutputIterator.getContactManagerOutput(unit.mNpIndex).geometry;
        if(!facts || !facts->deformableOutput || !facts->deformableOutput->valid)return false;
        const PxU32 side=facts->deformable[0]==&core.cpuGeometry ? 0u : 1u;
        if(facts->deformable[side]!=&core.cpuGeometry || facts->deformable[1-side])return false;
        const auto kind=facts->shapes[1-side].kind;
        if(kind!=PxsContactShapeGeometry::eSPHERE && kind!=PxsContactShapeGeometry::ePLANE)return false;
        const auto& output=*facts->deformableOutput;
        if(output.damping!=0 || output.restitution!=0 || unit.mRestDistance<0)return false;
        const auto* rigid=side ? unit.mRigidCore0 : unit.mRigidCore1;
        const PxU32 body=findBody(static_cast<const PxsBodyCore*>(rigid));
        const PxU32 flag=side ? PxcNpWorkUnitFlag::eDYNAMIC_BODY0 : PxcNpWorkUnitFlag::eDYNAMIC_BODY1;
        if((unit.mFlags&flag) && body==PX_MAX_U32)return false;
        sources.pushBack({&output,side,body,unit.mRestDistance});
    }
    const AvbdSurfaceProgram::Material mat={core.cpuYoungs,core.cpuPoissons,core.cpuThickness,core.cpuBendingStiffness};
    if(cache->sheet)
    {
        const auto& old=cache->sheet->material;
        if(old.youngs!=mat.youngs || old.poissons!=mat.poissons || old.thickness!=mat.thickness ||
           old.bendingStiffness!=mat.bendingStiffness)
        {
            PX_DELETE(cache->sheet);
            cache->sheet=NULL;
        }
    }
    if(!cache->sheet)
    {
        // A dirty rest buffer invalidates the island cache. This table uses
        // the cooked chart, so a custom rest shape needs the general rows.
        const PxVec3* chart=cache->restMesh->getVertices();
        for(PxU32 v=0;v<cache->nbParticles;++v)
            if(core.restPosition[v].getXYZ()!=chart[v])return false;
        auto* sheet=PX_NEW(AvbdSurfaceProgram)();
        if(!sheet->bake(*cache->restMesh,mat))
        {
            PX_DELETE(sheet);
            return false;
        }
        cache->sheet=sheet;
    }
    auto& sheet=*cache->sheet;
    sheet.begin(cache->particles);
    for(const Source& source:sources)
    {
        const PxU32 side=source.side;
        const auto& output=*source.contacts;
        for(PxU32 j=0;j<output.count;++j)
        {
            const auto& hit=output.contacts[j];
            SurfaceRigidRow row={};
            row.normal=side ? -hit.normal : hit.normal;
            row.endPoint=hit.point[1-side];
            row.gap=hit.separation-source.rest;
            row.restOffset=source.rest;
            row.friction=output.friction;
            row.body=source.body;
            row.rigidTravel=PxVec3(0.f);
            const PxU32 feature=hit.feature[side];
            const bool vertex=(hit.vertexMask&(1u<<side))!=0;
            if(feature>=(vertex?sheet.table.count:sheet.table.faces) || !row.normal.isNormalized() ||
               !row.endPoint.isFinite() || !PxIsFinite(row.gap))
            {
                mLocalDomainFailed=1;
                return true;
            }
            row.arity=vertex ? 1u : 3u;
            row.weights=vertex ? PxVec3(1,0,0) : hit.weights[side].getXYZ();
            for(PxU32 k=0;k<row.arity;++k)
                row.vertices[k]=vertex ? feature : vnode(sheet.triangles[feature],k);
            if(source.body!=PX_MAX_U32)
            {
                const auto& b=mBodies[source.body];
                const PxTransform start(b.pStart,b.qStart), end(b.pHat,b.qHat);
                const PxVec3 anchor=hit.point[side];
                row.rigidTravel=end.transform(start.transformInv(anchor))-anchor;
                row.endPoint=end.transform(start.transformInv(row.endPoint));
                row.normal=end.q.rotate(start.q.rotateInv(row.normal));
            }
            if(!row.weights.isFinite() || PxAbs(row.weights.x+row.weights.y+row.weights.z-1.f)>1.e-4f ||
               !PxIsFinite(row.friction) || row.friction<0 || !row.rigidTravel.isFinite() ||
               !row.endPoint.isFinite() || !row.normal.isNormalized())
            {
                mLocalDomainFailed=1;
                return true;
            }
            sheet.contacts.pushBack(row);
        }
    }
    for(auto& body:mBodies){body.p=body.pHat;body.q=body.qHat;}
    cache->hasContact=!sheet.contacts.empty();
    mContactRowCount=0;
    mNodalShellMaterials.clear();
    mNodalFriction.clear();
    mStep.sheet=&sheet;
    return true;
#else
    return false;
#endif
}

bool AvbdDynamicsContext::dispatchSheetRanges()
{
    auto& sheet=*mStep.sheet;
    if(!mStep.sweepPrepared)
    {
        sheet.bakeRanges(mStep.iteration,mStep.iterationLimit);
        mStep.sweepPrepared=true;
    }
    for(;;)
    {
        // A completed wave is the only place where a device-style counter
        // can be consumed as the size of the following task range.
        if(sheet.diagnostics[3] || sheet.pairCount>sheet.table.pairCapacity ||
           sheet.featureCount>sheet.table.featureCapacity)
        {
            mLocalDomainFailed=1;
            return true;
        }
        if(sheet.next==sheet.work.size())return true;
        sheet.active=sheet.work[sheet.next++];
        const auto op=sheet.active.op;
        PxU32 size=sheet.active.size;
        if(op==AvbdSurfaceProgram::Certify)size=PxU32(sheet.pairCount);
        if(op==AvbdSurfaceProgram::Recenter)size=sheet.featureCount;
        if(op==AvbdSurfaceProgram::Dual)size=PxMax(sheet.featureCount,sheet.rowCount);
        if(!size)continue;
        const PxU32 workers=mStep.continuation?PxClamp(mStep.workers,1u,32u):1u;
        mMaterialStep=op==AvbdSurfaceProgram::Restrict ? 16u : 128u;
        const PxU32 lanes=PxMin(workers,1+(size-1)/mMaterialStep);
        PxU32 empty[32]={};
        mMaterialCursor=0;
        mMaterialEnd=size;
        if(!submitLocalWave(SheetRangeStage,lanes,empty,empty))return false;
    }
}
