// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdlib>
#include "PxgSimulationController.h"
#include "PxgSimulationCore.h"
#include "PxgFEMClothCore.h"
#include "PxgSoftBodyCore.h"
#include "PxgSoftBody.h"
#include "DyDeformableVolume.h"
#include "PxgAvbdVolumeCook.h"
#include "PxgSolverCoreDesc.h"
#include "PxgCudaUtils.h"
#include "PxgNarrowphaseCore.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgFEMCloth.h"
#include "DyDeformableSurface.h"
#include "PxgKernelWrangler.h"
#include "PxgKernelIndices.h"
#include "CudaKernelWrangler.h"
#define PX_AVBD_CUDA_SURFACE
#include "avbd/surface/SurfaceCook.h"
#undef PX_AVBD_CUDA_SURFACE
#include "PxsMaterialCore.h"
#include "PxsDeformableVolumeMaterialCore.h"
#include "PxgDeformableContactInfo.h"
#include "avbd/surface/SurfaceBasisCook.h"

#include <cstdio>

namespace physx {
// Per-context storage and dispatch arguments. The existing solver core owns
// the streams, the step and the only cooperative primal/dual launch.
struct PxgAvbdCudaSolverCore::SurfaceProgram : public PxUserAllocated
{
    PxgAvbdCudaSolverCore& solver;
    PxReal youngs=0, poissons=0, bend=0;
    CUfunction compileRows = NULL, solve = NULL, beginEpoch = NULL, writeRange=NULL;
    PxgTypedCudaBuffer<float> queryDistances;
    SurfaceTable table = {};
    PxgTypedCudaBuffer<SurfaceRigidRow> rows;
    PxgTypedCudaBuffer<PxU32> totals;
    PxgTypedCudaBuffer<AvbdSoftRigidAccum> rigidAccum;
    PxgTypedCudaBuffer<PxU32> dynamicCount;
    PxgTypedCudaBuffer<AvbdVolumeTable> volumeTableDev;
    AvbdVolumeTable* volumeTableHost = NULL;
    PxArray<PxU32> volumeColorOffsets;
    PxU32 volumeCollisionVerts = 0u;
    PxArray<CUdeviceptr> allocations;
    PxU32 epochs = 0, grid = 0, volumeResidentBlocks = 0;
    const PxTriangleMesh* bakedMesh = NULL;
    const PxgFEMCloth* clothBuffer = NULL;
    PxU32* mappedFailure=NULL;
    bool failed=false, prepared=false;

    bool check(CUresult err,const char* op)
    {
        if(err==CUDA_SUCCESS)return true;
        failed=true;
        const char* detail=NULL;
        if(cuGetErrorString) cuGetErrorString(err,&detail);
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,"Native AVBD nodal %s failed (%s)",op,detail?detail:"GPU error");
        return false;
    }
    template<class T> T* allocate(size_t count,const T* src=NULL)
    {
        CUdeviceptr ptr=0;
        if(!check(solver.mCudaContext->memAlloc(&ptr,sizeof(T)*count),"cache allocation"))return NULL;
        allocations.pushBack(ptr);
        if(src && !check(solver.mCudaContext->memcpyHtoD(ptr,src,count*sizeof(T)),"asset upload"))return NULL;
        return reinterpret_cast<T*>(ptr);
    }
    // A fixed cooked volume uses the same storage lifetime, solver stream,
    // launch boundary and completion check as the other nodal material.
    AvbdVolumeTable volume = {};
    PxgSoftBody* softBodies = NULL;

    bool reserveStatus(volatile PxU32*& dst)
    {
        if(!check(solver.mCudaContext->memHostAlloc(reinterpret_cast<void**>(&mappedFailure),sizeof(PxU32),CU_MEMHOSTALLOC_DEVICEMAP),"status allocation"))return false;
        *mappedFailure=0;
        CUdeviceptr deviceStatus=0;
        if(!check(solver.mCudaContext->memHostGetDevicePointer(&deviceStatus,mappedFailure,0),"status mapping"))return false;
        dst=reinterpret_cast<volatile PxU32*>(deviceStatus);
        return true;
    }

    bool bindVolume(PxgSimulationController& controller)
    {
        auto& sim=*controller.getSimulationCore();
        if(bakedMesh || controller.getNbActiveSoftBodies()!=1 || controller.getNbFEMCloths() ||
           sim.getNbRigidSoftBodyAttachments() ||
           sim.getNbSoftBodySoftBodyAttachments() || sim.getNbClothSoftBodyAttachments())return false;
        const PxU32 slot=controller.getActiveSoftBodies()[0];
        auto* body=controller.getBodySimManager().mDeformableVolumes[slot];
        if(!body || !body->getSimulationMesh() || !body->getAuxData())return false;
        const auto& c=body->getCore();
        if(c.materialHandles.size()!=1 || c.cpuMaterialModel!=PxDeformableVolumeMaterialModel::eNEO_HOOKEAN ||
           c.cpuElasticityDamping!=0 || c.linearDamping!=0 || c.kinematicTarget || c.volumeFlags ||
           c.bodyFlags!=PxDeformableBodyFlag::eDISABLE_SELF_COLLISION ||
           (c.solverIterationCounts&255)!=4 || c.maxLinearVelocity!=PX_MAX_REAL)return false;
        const PxReal E=c.cpuYoungs, nu=c.cpuPoissons;
        if(!(E>0 && PxIsFinite(E) && nu>-1 && nu<0.5f))return false;
        volume.mu=E/(2*(1+nu));
        volume.lambda=E*nu/((1+nu)*(1-2*nu));
        auto* np=controller.getSoftBodyCore();
        const PxU32 limit=PxU32(np->getRigidContactInfos().getSize()/sizeof(PxgFemOtherContactInfo));
        if(!volume.count)
        {
            AvbdVolumeCook cook;
            if(!cook.build(*body->getSimulationMesh(),*static_cast<Gu::DeformableVolumeAuxData*>(body->getAuxData())))return false;
            solve=solver.mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_VOLUME_COOP);
            if(!solve || !reserveStatus(volume.failure))return false;
            volume.count=body->getSimulationMesh()->getNbVertices();
            volume.rows=cook.elements.size();
            volume.nbColors=cook.colors.size()-1;
            volumeColorOffsets.assign(cook.colors.begin(), cook.colors.end());
            volumeCollisionVerts=body->getCollisionMesh() ? body->getCollisionMesh()->getNbVertices() : volume.count;
            volume.elements=allocate(volume.rows,cook.elements.begin());
            volume.stress=allocate<PxMat33>(volume.rows);
            volume.colors=allocate(cook.colors.size(),cook.colors.begin());
            volume.motion=allocate<PxVec3>(volume.count);
            volume.invalid=allocate<PxU32>(1);
            volume.activeVertices=allocate<PxU32>(volume.count);
            volume.support=allocate<PxU32>(volume.count);
            volume.np.capacity=PxU32(PxMin(PxU64(limit),PxU64(volume.rows)*AvbdVolumeTable::MaxContactsPerTet));
            if(!volume.np.capacity)return false;
            volume.tetColors=allocate(volume.rows,cook.tetColors.begin());
            volume.tetToSorted=allocate(volume.rows,cook.originalToSorted.begin());
            volume.heads=allocate<PxU32>(volume.rows);
            volume.activeTets=allocate<PxU32>(volume.rows);
            volume.activeCounts=allocate<PxU32>(volume.nbColors+2);
            volume.contacts=allocate<AvbdVolumeContact>(volume.np.capacity);
            if(std::getenv("PHYSX_AVBD_VOLUME_STATS"))
            {
                const PxU32 zero[5]={};
                volume.stats=allocate(5,zero);
            }
            if(failed || !configureGrid(PxMax(volume.rows,volume.count))) return false;
            if(std::getenv("PHYSX_AVBD_VOLUME_STATS"))
                std::printf("[NATIVE_VOLUME_ASSET] vertices=%u tets=%u colors=%u blocks=%u\n",
                    volume.count,volume.rows,volume.nbColors,grid);
        }
        // The parent mesh owns the child meshes and auxiliary data. Never
        // retain their pointers across frames. Reject a new upload even if
        // the allocator recycled the slot and all three host addresses.
        else if(controller.getNbNewSoftBodies() || volume.slot!=slot ||
                volume.count!=body->getSimulationMesh()->getNbVertices() ||
                volume.rows!=body->getSimulationMesh()->getNbTetrahedrons())return false;
        // Rebind the current NP counters and device storage after DMA.
        if(limit<volume.np.capacity)return false;
        auto& in=volume.np;
        in.info=np->getRigidContactInfos().getTypedPtr();
        in.points=np->getRigidContacts().getTypedPtr();
        in.normals=np->getRigidNormalPens().getTypedPtr();
        in.barycentrics=np->getRigidBarycentrics().getTypedPtr();
        auto* materials=solver.mGpuContext->getNarrowphaseCore();
        const auto& rigid=materials->mGpuMaterialManager.mGpuMaterialBuffer;
        const auto& soft=materials->mGpuFEMMaterialManager.mGpuMaterialBuffer;
        in.rigidMaterials=reinterpret_cast<const PxsMaterialData*>(rigid.getDevicePtr());
        in.volumeMaterials=reinterpret_cast<const PxsDeformableVolumeMaterialData*>(soft.getDevicePtr());
        in.rigidMaterialCount=PxU32(rigid.getSize()/sizeof(PxsMaterialData));
        in.volumeMaterialCount=PxU32(soft.getSize()/sizeof(PxsDeformableVolumeMaterialData));
        volume.slot=slot;
        volume.rigidContacts=np->getRigidContactCount().getTypedPtr();
        volume.volumeContacts=np->getVolumeContactOrVTContactCount().getTypedPtr();
        const PxU32 numRigid=PxMax(1u,solver.mTotalBodies);
        rigidAccum.allocate(numRigid*sizeof(AvbdSoftRigidAccum),PX_FL);
        dynamicCount.allocate(sizeof(PxU32),PX_FL);
        volume.solverIndices=reinterpret_cast<const PxU32*>(solver.getSolverBodyIndices().mPtr);
        volume.rigidAccum=reinterpret_cast<AvbdSoftRigidAccum*>(rigidAccum.getDevicePtr());
        volume.dynamicCount=reinterpret_cast<PxU32*>(dynamicCount.getDevicePtr());
        volume.numRigidBodies=numRigid;
        volume.hasJoints=(solver.mPairs.count>0u || solver.mNbActiveArticulations>0u) ? 1u : 0u;
        softBodies=sim.getSoftBodyBuffer().getTypedPtr();
        synchronizeStreams(solver.mCudaContext,np->getStream(),solver.mStream);
        return true;
    }

    bool configureGrid(PxU32 count)
    {
        if(count<=512u || !solver.mCudaContext->isCudaBackend())
        {
            grid=1u;
            return true;
        }
        int blocks=0, sms=0;
        if(!check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,solve,128,0),"cooperative occupancy") ||
           !check(cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,solver.mCudaContextManager->getDevice()),"device query"))return false;
        grid=PxMin(PxU32(sms*blocks),(count+127)/128);
        return grid!=0;
    }

    void checkVolumeResult()
    {
        if(volume.count && mappedFailure && *static_cast<volatile PxU32*>(mappedFailure))
        {
            const PxU32 reason=*mappedFailure;
            *mappedFailure=0;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
                "AVBD device volume step not published (contact 1, material 2, local solve 4, determinant 8, capacity 16, NP 32, status %u).",reason);
        }
    }
    bool resolveKernels()
    {
        if (writeRange) return !failed;
        auto* wrangler = solver.mGpuKernelWranglerManager->getKernelWrangler();
        writeRange = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_QUERY);
        compileRows = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ROWS);
        beginEpoch = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_EPOCH);
        solve = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_COOP);
        if (writeRange && compileRows && beginEpoch && solve) return true;
        failed = true;
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,"AVBD surface kernels are unavailable.");
        return false;
    }
    bool bake(PxgSimulationController* controller)
    {
        if(controller->getNbActiveFEMCloths()!=1)
            return false;
        const auto slot=controller->getActiveFEMCloths()[0];
        auto* surface=controller->getBodySimManager().mDeformableSurfaces[slot];
        const auto* mesh=surface?surface->getTriangleMesh():NULL;
        if(!mesh || surface->getCore().materialHandles.size()!=1)return false;
        auto& material=solver.mGpuContext->getNarrowphaseCore()->mGpuFEMClothMaterialManager.getCPUMaterialData()[surface->getCore().materialHandles[0]];
        const auto& core=surface->getCore();
        if((core.bodyFlags & PxDeformableBodyFlag::eDISABLE_SELF_COLLISION) || core.linearDamping<0.f || !PxIsFinite(core.linearDamping) ||
           core.nbCollisionSubsteps!=1 || core.nbCollisionPairUpdatesPerTimestep!=1 ||
           material.elasticityDamping!=0 || material.bendingDamping!=0)return false;
        // Dynamic friction is reloaded by NP every frame. Topology and the
        // elastic coefficients belong to the baked asset, not to its slot.
        if(bakedMesh)return bakedMesh==mesh && table.slot==slot && youngs==material.youngs &&
            poissons==material.poissons && bend==material.bendingStiffness && table.radius==material.thickness;
        youngs=material.youngs; poissons=material.poissons; bend=material.bendingStiffness;
        SurfaceCook cook;
        if(!cook.build(*mesh,material))return false;
        if(!resolveKernels())return false;
        if(!reserveStatus(table.failure))return false;
        table.slot=slot;
        table.count=mesh->getNbVertices();
        table.elements=allocate(cook.elements.size(),cook.elements.begin());
        table.refs=allocate(cook.refs.size(),cook.refs.begin());
        table.offsets=allocate(cook.offsets.size(),cook.offsets.begin());
        table.order=allocate(cook.order.size(),cook.order.begin());
        table.colorEnds=allocate(cook.colorEnds.size(),cook.colorEnds.begin());
        table.colors=PxU32(cook.colorEnds.size()-1);
        table.radius=material.thickness;
        table.ogcSep=(table.count<=4096u) ? PxMin(material.thickness,0.45f*cook.minEdge) : (0.5f*material.thickness);
        table.faces=mesh->getNbTriangles();
        table.leaves=1;
        while(table.leaves<(table.faces+7)/8)table.leaves*=2;
        table.boxes=allocate<SurfaceBox>(2*table.leaves);
        table.faceBoxes=allocate<SurfaceBox>(table.faces);
        table.selfHeads=allocate<PxU32>(table.count);
        table.featureCount=allocate<PxU32>(1);
        table.featureCapacity=32u*table.count;
        table.features=allocate<SurfaceFeature>(table.featureCapacity);
        table.seeds=allocate<PxVec3>(table.count); table.snapshot=allocate<PxVec3>(table.count);
        table.nodeColor=allocate(cook.colors.size(),cook.colors.begin());
        table.heads=allocate<PxU32>(table.count);
        table.state=allocate<SurfaceState>(table.count);
        table.residual=allocate<PxVec3>(table.count);
        table.supportNormals=allocate<PxVec3>(table.count);
        if(table.featureCapacity>PX_MAX_U32/6)return false;
        table.pairCapacity=6*table.featureCapacity;
        table.pairs=allocate<uint2>(table.pairCapacity);
        table.pairCount=allocate<unsigned long long>(1);
        const size_t maxIncidence=size_t(6)*table.featureCapacity;
        table.planeRanges=allocate<uint4>(table.count);
        table.planes=allocate<float4>(maxIncidence);
        table.planeRows=allocate<PxU32>(maxIncidence);
        table.forceRefs=allocate<PxU32>(maxIncidence);
        table.planeCount=allocate<PxU32>(1);
        table.planeShift=allocate<float>(table.featureCapacity);
        for(PxU32 k=0;k<sizeof(table.levels)/sizeof(table.levels[0]);++k)
        {
            SurfaceBasisCook basis;
            if(!basis.build(*mesh,cook,2u<<k))return false;
            auto& l=table.levels[k];
            l.count=PxU32(basis.stiffness.size());
            l.interpolation=allocate(basis.interpolation.size(),basis.interpolation.begin());
            l.terms=allocate(basis.terms.size(),basis.terms.begin());
            l.offsets=allocate(basis.offsets.size(),basis.offsets.begin());
            l.stiffness=allocate(l.count,basis.stiffness.begin());
            l.diagonal=allocate(l.count,basis.diagonal.begin());
            l.delta=allocate<PxVec3>(l.count);l.centers=allocate<PxVec3>(l.count);l.rotations=allocate<PxVec3>(l.count);
        }
        totals.allocate(8*sizeof(PxU32),PX_FL);
        table.diagnostics=reinterpret_cast<PxU32*>(totals.getDevicePtr());
        if(!check(solver.mCudaContext->memsetD32Async(totals.getDevicePtr(),0,8,solver.mStream),"reset counters"))return false;
        if(!configureGrid(table.count))return false;
        bakedMesh=mesh;
        if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))std::printf("[NATIVE_SURFACE_ASSET] vertices=%u faces=%u materialRows=%u colors=%u cooperativeBlocks=%u\n",
            table.count,mesh->getNbTriangles(),cook.elements.size(),table.colors,grid);
        return !failed && grid>0;
    }
    SurfaceProgram(PxgAvbdCudaSolverCore& owner, PxgAllocatorDesc& alloc)
        : solver(owner), queryDistances(alloc.deviceAlloc,PxsHeapStats::eSOLVER),
          rows(alloc.deviceAlloc,PxsHeapStats::eSOLVER), totals(alloc.deviceAlloc,PxsHeapStats::eSOLVER),
          rigidAccum(alloc.deviceAlloc,PxsHeapStats::eSOLVER), dynamicCount(alloc.deviceAlloc,PxsHeapStats::eSOLVER),
          volumeTableDev(alloc.deviceAlloc,PxsHeapStats::eSOLVER) {}

    CUdeviceptr queryRange(CUdeviceptr base,size_t bytes,CUstream stream)
    {
        if(volume.count)return base;
        if(failed || !resolveKernels())return 0;
        auto* ctrl=solver.mGpuContext->getSimulationController();
        auto* sim=ctrl->getSimulationCore();
        PxU32 n=ctrl->getNbActiveFEMCloths();
        if(!n)return base;
        queryDistances.allocate(bytes,PX_FL);
        CUdeviceptr dst=queryDistances.getDevicePtr(),cloth=sim->getFEMClothBuffer().getDevicePtr(),
            ids=sim->getActiveFEMClothBuffer().getDevicePtr(),elems=sim->getFEMClothElementIndexBuffer().getDevicePtr(),
            travel=ctrl->getFEMClothCore()->getSpeculativeCCDContactOffset().mPtr;
        void* args[]={&cloth,&ids,&elems,&travel,&dst,&n};
        if(!check(solver.mCudaContext->memcpyDtoDAsync(dst,base,bytes,stream),"NP query table") ||
           !check(solver.mCudaContext->launchKernel(writeRange,(n+63)/64,1,1,64,1,1,0,stream,args,NULL,PX_FL),"swept NP range"))return 0;
        return dst;
    }

    void prepare()
    {
        auto* controller = solver.mGpuContext->getSimulationController();
        prepared=false;
        if(failed)return;
        if(controller->getNbActiveSoftBodies())
        {
            prepared=bindVolume(*controller);
            if(!prepared)
            {
                failed=true;
                PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
                    "AVBD device volume requires one fixed-topology Neo-Hookean mesh, four iterations, no damping, attachments, dynamic partners, self collision or speculative CCD.");
            }
            return;
        }
        if(!solver.mCudaContext->isCudaBackend())
            return;
        if(volume.count && controller->getNbActiveFEMCloths())
        {
            failed=true;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Changing the cooked nodal program requires a new scene.");
            return;
        }
        if(mappedFailure && *static_cast<volatile PxU32*>(mappedFailure) && !failed)
        {
            failed=true;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"CUDA surface rejected the previous step; the last valid positions were retained.");
        }
        if (!controller->getNbActiveFEMCloths() || failed) return;
        if(!bake(controller))
        {
            failed=true;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"CUDA AVBD requires one unchanged flat single-material sheet, OGC self contact, zero material damping, one collision update/substep, and prescribed supports.");
            return;
        }
        auto* np=controller->getFEMClothCore();
        CUdeviceptr cloth=controller->getSimulationCore()->getFEMClothBuffer().getDevicePtr();
        clothBuffer=reinterpret_cast<PxgFEMCloth*>(cloth);
        synchronizeStreams(solver.mCudaContext,np->getStream(),solver.mStream);
        PxU32 capacity=np->getMaxContacts();
        rows.allocate(size_t(capacity)*sizeof(SurfaceRigidRow),PX_FL);
        const PxU32 numRigid=PxMax(1u,solver.mTotalBodies);
        rigidAccum.allocate(numRigid*sizeof(AvbdSoftRigidAccum),PX_FL);
        dynamicCount.allocate(sizeof(PxU32),PX_FL);
        if(!check(solver.mCudaContext->memsetD32Async(dynamicCount.getDevicePtr(),0u,1u,solver.mStream),"reset dynamic contact count"))return;
        auto count=np->getRigidContactCount().getDevicePtr();
        table.capacity=capacity;table.nrRows=reinterpret_cast<const PxU32*>(count);
        table.rows=reinterpret_cast<SurfaceRigidRow*>(rows.getDevicePtr());
        table.rigidAccum=reinterpret_cast<AvbdSoftRigidAccum*>(rigidAccum.getDevicePtr());
        table.dynamicCount=reinterpret_cast<PxU32*>(dynamicCount.getDevicePtr());
        table.numRigidBodies=numRigid;
        table.hasJoints=(solver.mPairs.count>0u || solver.mNbActiveArticulations>0u) ? 1u : 0u;
        float dt=solver.mGpuContext->getDt();
        table.epoch=epochs;
        void* init[]={&table,&cloth,&dt};
        if(!check(solver.mCudaContext->launchKernel(beginEpoch,(table.count+127)/128,1,1,128,1,1,0,solver.mStream,init,NULL,PX_FL),"epoch"))return;
        PxU32 slots = controller->getNbFEMCloths();
        CUdeviceptr infos=np->getRigidContactInfos().getDevicePtr(),points=np->getRigidContacts().getDevicePtr();
        CUdeviceptr normals=np->getRigidNormalPens().getDevicePtr(),weights=np->getRigidBarycentrics().getDevicePtr();
        CUdeviceptr map=solver.getSolverBodyIndices().mPtr, out=rows.getDevicePtr(), stats=totals.getDevicePtr();
        PxU32 bodies=solver.mTotalBodies;
        auto* materials=solver.mGpuContext->getNarrowphaseCore();
        const auto& rigidBuffer=materials->mGpuMaterialManager.mGpuMaterialBuffer;
        const auto& clothMaterials=materials->mGpuFEMClothMaterialManager.mGpuMaterialBuffer;
        CUdeviceptr rigidData=rigidBuffer.getDevicePtr(),clothData=clothMaterials.getDevicePtr();
        PxU32 rigidCount=PxU32(rigidBuffer.getSize()/sizeof(PxsMaterialData));
        PxU32 clothCount=PxU32(clothMaterials.getSize()/sizeof(PxsDeformableSurfaceMaterialData));
        void* args[]={&cloth,&slots,&count,&capacity,&infos,&points,&normals,&weights,&map,&bodies,&out,&stats,&table,&solver.mSharedDescd,
            &rigidData,&rigidCount,&clothData,&clothCount};
        prepared=check(solver.mCudaContext->launchKernel(compileRows,128,1,1,128,1,1,0,solver.mStream,args,NULL,PX_FL),"compile contacts");
    }

    void launch(const PxVec3& gravity)
    {
        const PxU32 hasJoints=(solver.mPairs.count>0u || solver.mNbActiveArticulations>0u) ? 1u : 0u;
        if(volume.count)
        {
            volume.hasJoints=hasJoints;
            const auto& sim=solver.mGpuContext->getSimulationController()->getBodySimManager();
            const auto& c=sim.mDeformableVolumes[volume.slot]->getCore();
            volume.gravity=(c.actorFlags & PxActorFlag::eDISABLE_GRAVITY) ? PxVec3(0) : gravity;
            if(!volumeTableHost)
            {
                volumeTableDev.allocate(sizeof(AvbdVolumeTable),PX_FL);
                volumeTableHost=PX_PINNED_MEMORY_ALLOC(AvbdVolumeTable,*solver.mCudaContextManager,1);
            }
            CUdeviceptr volTabled=volumeTableDev.getDevicePtr();
            if(volumeTableHost && volTabled)
            {
                *volumeTableHost=volume;
                solver.mCudaContext->memcpyHtoDAsync(volTabled,volumeTableHost,sizeof(AvbdVolumeTable),solver.mStream);
            }
            static const bool forceMultiWg=(std::getenv("PHYSX_AVBD_FORCE_MULTI_WG")!=NULL);
            const bool useMultiWgVol=!solver.mCudaContext->isCudaBackend() &&
                (forceMultiWg || PxMax(volume.rows,volume.count)>512u);
            if(useMultiWgVol)
            {
                auto* wrangler=solver.mGpuKernelWranglerManager->getKernelWrangler();
                const CUfunction beginInitFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_BEGIN_INIT);
                const CUfunction compP1Fn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_COMPILE_PASS1);
                const CUfunction compP2Fn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_COMPILE_PASS2);
                const CUfunction compDedFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_COMPILE_DEDUPE);
                const CUfunction matColorFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_MATERIAL_COLOR);
                const CUfunction solveTetColFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_SOLVE_TET_COLOR);
                const CUfunction solveTetTailFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_SOLVE_TET_TAIL);
                const CUfunction solveVertFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_SOLVE_VERT_CONTACTS);
                const CUfunction zeroAccumFn=wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_RIGID_ZERO_ACCUM);
                const CUfunction accumDynFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_ACCUM_DYN_RIGIDS);
                const CUfunction solveRigidFn=wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_RIGID_SOLVE);
                const CUfunction refreshDynFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_REFRESH_DYN_ROWS);
                const CUfunction pubCheckFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_PUBLISH_CHECK);
                const CUfunction pubSimFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_PUBLISH_SIM);
                const CUfunction pubSkinFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_PUBLISH_SKIN);
                const CUfunction commitRigFn=wrangler->getCuFunction(PxgKernelIds::AVBD_VOL_COMMIT_RIGIDS);
                const CUfunction markRowsFn=wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_RIGID_MARK_ROWS);

                const PxU32 initWork=PxMax(volume.rows,PxMax(volume.count,volume.numRigidBodies));
                const PxU32 initBlocks=PxClamp((initWork+127u)/128u,1u,64u);
                PxU32 initThreads=initBlocks*128u;
                void* initArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&initThreads};
                bool ok=check(solver.mCudaContext->launchKernel(beginInitFn,initBlocks,1,1,128u,1,1,0,solver.mStream,initArgs,NULL,PX_FL),"vol begin init");

                const PxU32 compBlocks=PxClamp((PxMax(volume.rows,volume.count)+127u)/128u,1u,64u);
                PxU32 compThreads=compBlocks*128u;
                void* compArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&compThreads};
                if(ok) ok=check(solver.mCudaContext->launchKernel(compP1Fn,compBlocks,1,1,128u,1,1,0,solver.mStream,compArgs,NULL,PX_FL),"vol compile pass1");
                if(ok) ok=check(solver.mCudaContext->launchKernel(compP2Fn,compBlocks,1,1,128u,1,1,0,solver.mStream,compArgs,NULL,PX_FL),"vol compile pass2");
                if(ok) ok=check(solver.mCudaContext->launchKernel(compDedFn,compBlocks,1,1,128u,1,1,0,solver.mStream,compArgs,NULL,PX_FL),"vol compile dedupe");

                const PxU32 vertBlocks=PxClamp((volume.count+127u)/128u,1u,64u);
                PxU32 vertThreads=vertBlocks*128u;
                auto launchSolveContacts=[&](PxU32 tetSweeps,PxU32 gateMode,PxU32 requireTetMask)
                {
                    const PxU32 multiSweeps=PxMin(tetSweeps,2u);
                    for(PxU32 pass=0u;pass<multiSweeps && ok;++pass)
                    {
                        PxU32 innerPasses=(pass==0u)?2u:1u;
                        for(PxU32 col=0u;col<volume.nbColors && ok;++col)
                        {
                            const PxU32 cLen=(col+1u<volumeColorOffsets.size())?(volumeColorOffsets[col+1u]-volumeColorOffsets[col]):volume.rows;
                            if(cLen==0u) continue;
                            const PxU32 cBlocks=PxClamp((cLen+127u)/128u,1u,32u);
                            PxU32 cThreads=cBlocks*128u;
                            PxU32 cArg=col;
                            PxU32 gArg=gateMode;
                            void* tcArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&cArg,&innerPasses,&gArg,&cThreads};
                            ok=check(solver.mCudaContext->launchKernel(solveTetColFn,cBlocks,1,1,128u,1,1,0,solver.mStream,tcArgs,NULL,PX_FL),"vol tet contact");
                        }
                    }
                    if(ok && tetSweeps>2u)
                    {
                        PxU32 remSweeps=tetSweeps-2u;
                        PxU32 gArg=gateMode;
                        void* tailArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&remSweeps,&gArg};
                        ok=check(solver.mCudaContext->launchKernel(solveTetTailFn,1u,1,1,128u,1,1,0,solver.mStream,tailArgs,NULL,PX_FL),"vol tet tail");
                    }
                    if(ok)
                    {
                        PxU32 gArg=gateMode;
                        PxU32 reqArg=requireTetMask;
                        void* vcArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&gArg,&reqArg,&vertThreads};
                        ok=check(solver.mCudaContext->launchKernel(solveVertFn,vertBlocks,1,1,128u,1,1,0,solver.mStream,vcArgs,NULL,PX_FL),"vol vert contact");
                    }
                };

                if(ok) launchSolveContacts(2u,0u,1u);

                const bool hasSceneDynRigids=(solver.mGpuContext->mBodyCount+solver.mTotalArtiLinks)>0u;
                const PxU32 rigidBlocks=PxMax(1u,(volume.numRigidBodies+127u)/128u);
                CUdeviceptr accumPtr=rigidAccum.getDevicePtr();
                CUdeviceptr dynGatePtr=dynamicCount.getDevicePtr();
                PxU32 gateWord0=0u;
                PxU32 clearTouched0=0u;

                for(PxU32 it=0u;it<4u && ok;++it)
                {
                    for(PxU32 col=0u;col<volume.nbColors && ok;++col)
                    {
                        const PxU32 cLen=(col+1u<volumeColorOffsets.size())?(volumeColorOffsets[col+1u]-volumeColorOffsets[col]):volume.rows;
                        if(cLen==0u) continue;
                        const PxU32 cBlocks=PxMax(1u,(cLen+127u)/128u);
                        PxU32 cArg=col;
                        PxU32 itArg=it;
                        void* mArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&cArg,&itArg};
                        ok=check(solver.mCudaContext->launchKernel(matColorFn,cBlocks,1,1,128u,1,1,0,solver.mStream,mArgs,NULL,PX_FL),"vol material");
                    }
                    if(!ok) break;

                    if(hasSceneDynRigids)
                    {
                        const PxU32 pairs=(it==3u)?8u:4u;
                        for(PxU32 p=0u;p<pairs && ok;++p)
                        {
                            launchSolveContacts(2u,1u,0u);
                            if(!ok) break;
                            void* zaArgs[]={&accumPtr,&volume.numRigidBodies,&clearTouched0,&dynGatePtr,&gateWord0};
                            ok=check(solver.mCudaContext->launchKernel(zeroAccumFn,rigidBlocks,1,1,128u,1,1,0,solver.mStream,zaArgs,NULL,PX_FL),"vol zero accum");
                            if(ok) ok=check(solver.mCudaContext->launchKernel(accumDynFn,compBlocks,1,1,128u,1,1,0,solver.mStream,compArgs,NULL,PX_FL),"vol accum dyn");
                            void* srArgs[]={&solver.mSolverCoreDescd,&solver.mSharedDescd,&accumPtr,&volume.numRigidBodies,&dynGatePtr,&gateWord0};
                            if(ok) ok=check(solver.mCudaContext->launchKernel(solveRigidFn,rigidBlocks,1,1,128u,1,1,0,solver.mStream,srArgs,NULL,PX_FL),"vol solve rigids");
                            void* rfArgs[]={&solver.mSharedDescd,&volTabled,&compThreads};
                            if(ok) ok=check(solver.mCudaContext->launchKernel(refreshDynFn,compBlocks,1,1,128u,1,1,0,solver.mStream,rfArgs,NULL,PX_FL),"vol refresh dyn");
                        }
                        if(ok) launchSolveContacts(2u,0u,0u);
                        if(ok && it==3u)
                        {
                            PxU32 remSweeps=14u;
                            PxU32 gArg=2u; // only when dynamicCount == 0
                            void* tailArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&remSweeps,&gArg};
                            ok=check(solver.mCudaContext->launchKernel(solveTetTailFn,1u,1,1,128u,1,1,0,solver.mStream,tailArgs,NULL,PX_FL),"vol tet tail static");
                            if(ok)
                            {
                                PxU32 req0=0u;
                                void* vcArgs[]={&solver.mSharedDescd,&volTabled,&softBodies,&gArg,&req0,&vertThreads};
                                ok=check(solver.mCudaContext->launchKernel(solveVertFn,vertBlocks,1,1,128u,1,1,0,solver.mStream,vcArgs,NULL,PX_FL),"vol vert static");
                            }
                        }
                    }
                    else
                    {
                        launchSolveContacts((it==3u)?16u:2u,0u,0u);
                    }
                }

                if(ok)
                {
                    const PxU32 rowBlocks=PxMax(1u,(volume.rows+127u)/128u);
                    void* chkArgs[]={&volTabled,&softBodies};
                    ok=check(solver.mCudaContext->launchKernel(pubCheckFn,rowBlocks,1,1,128u,1,1,0,solver.mStream,chkArgs,NULL,PX_FL),"vol publish check");
                }
                if(ok)
                {
                    const PxU32 simBlocks=PxMax(1u,(volume.count+127u)/128u);
                    void* simArgs[]={&solver.mSharedDescd,&volTabled,&softBodies};
                    ok=check(solver.mCudaContext->launchKernel(pubSimFn,simBlocks,1,1,128u,1,1,0,solver.mStream,simArgs,NULL,PX_FL),"vol publish sim");
                }
                if(ok)
                {
                    const PxU32 skinBlocks=PxClamp((PxMax(volume.count,volumeCollisionVerts)+127u)/128u,1u,64u);
                    PxU32 skinThreads=skinBlocks*128u;
                    void* skinArgs[]={&volTabled,&softBodies,&skinThreads};
                    ok=check(solver.mCudaContext->launchKernel(pubSkinFn,skinBlocks,1,1,128u,1,1,0,solver.mStream,skinArgs,NULL,PX_FL),"vol publish skin");
                }
                if(ok && hasSceneDynRigids)
                {
                    void* cmArgs[]={&solver.mSharedDescd,&volTabled};
                    ok=check(solver.mCudaContext->launchKernel(commitRigFn,rigidBlocks,1,1,128u,1,1,0,solver.mStream,cmArgs,NULL,PX_FL),"vol commit rigids");
                    if(ok && volume.hasJoints==0u)
                    {
                        const PxU32 mrBlocks=PxClamp((PxMax(volume.numRigidBodies*4u,256u)+127u)/128u,1u,64u);
                        PxU32 mrThreads=mrBlocks*128u;
                        void* mrArgs[]={&solver.mSharedDescd,&dynGatePtr,&gateWord0,&mrThreads};
                        ok=check(solver.mCudaContext->launchKernel(markRowsFn,mrBlocks,1,1,128u,1,1,0,solver.mStream,mrArgs,NULL,PX_FL),"vol mark rows");
                    }
                }
                if(ok)
                    ++epochs;
                else
                    failed=true;
            }
            else
            {
                void* args[]={&solver.mSolverCoreDescd,&solver.mSharedDescd,&volTabled,&softBodies};
                if(solver.launchCoop1D(solve,128u,grid,volumeResidentBlocks,args,"avbdGpuVolumeCoopLaunch"))
                    ++epochs;
                else
                    failed=true;
            }
            synchronizeStreams(solver.mCudaContext,solver.mStream,solver.mGpuContext->getSimulationController()->getSoftBodyCore()->getStream());
            return;
        }
        table.hasJoints=hasJoints;
        {
            const auto& sim=solver.mGpuContext->getSimulationController()->getBodySimManager();
            const auto* surf=sim.mDeformableSurfaces[table.slot];
            table.gravity=(surf && (surf->getCore().actorFlags & PxActorFlag::eDISABLE_GRAVITY)) ? PxVec3(0) : gravity;
            table.linearDamping=surf ? PxMax(0.f,surf->getCore().linearDamping) : 0.f;
        }
        PxU32 sharedPose=0;
        void* args[]={&solver.mSolverCoreDescd,&solver.mSharedDescd,&sharedPose,&table,&clothBuffer};
        const CUresult res=(grid==1u)
            ? CUresult(solver.mCudaContext->launchKernel(solve,1u,1u,1u,256u,1u,1u,0u,solver.mStream,args,NULL,PX_FL))
            : CUresult(cuLaunchCooperativeKernel(solve,grid,1,1,128,1,1,0,solver.mStream,args));
        if(check(res,"unified cooperative step"))
            ++epochs;
        synchronizeStreams(solver.mCudaContext,solver.mStream,solver.mGpuContext->getSimulationController()->getFEMClothCore()->getStream());
    }

    void release()
    {
        if (totals.getDevicePtr())
        {
            PxU32 stats[8] = {};
            const CUresult sync=solver.mCudaContext->streamSynchronize(solver.mStream);
            const CUresult read=totals.getDevicePtr()?CUresult(solver.mCudaContext->memcpyDtoH(stats,totals.getDevicePtr(),sizeof(stats))):CUresult(CUDA_ERROR_INVALID_VALUE);
            if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))std::printf("[NATIVE_SURFACE_ROWS] epochs=%u vertex=%u face=%u inactive=%u invalid=%u status=%d read=%d\n",
                epochs,stats[0],stats[1],stats[2],stats[3],int(sync),int(read));
            if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))std::printf("[NATIVE_OGC] maxFeatures=%u activeFrames=%u contact=%u topology=%u\n",
                stats[4],stats[5],stats[6],stats[7]);
            if(stats[3] || sync || read)PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,"CUDA surface diagnostics failed.");
        }
        if(volume.count)
        {
            if(std::getenv("PHYSX_AVBD_VOLUME_STATS"))
                std::printf("[NATIVE_VOLUME] launches=%u vertices=%u rows=%u colors=%u\n",epochs,volume.count,volume.rows,volume.nbColors);
        }
        if(volume.stats && !failed)
        {
            PxU32 counters[5]={};
            if(check(solver.mCudaContext->streamSynchronize(solver.mStream),"volume diagnostic completion") &&
               check(solver.mCudaContext->memcpyDtoH(counters,CUdeviceptr(volume.stats),sizeof(counters)),"volume counters"))
                std::printf("[VOLUME_NP] frames=%u rows=%u groups=%u maxRows=%u nodal=%u\n",
                    counters[0],counters[1],counters[2],counters[3],counters[4]);
        }
        if(volumeTableHost)
        {
            PX_PINNED_MEMORY_FREE(*solver.mCudaContextManager,volumeTableHost);
            volumeTableHost=NULL;
        }
        if(mappedFailure)solver.mCudaContext->memFreeHost(mappedFailure);
        for(auto p:allocations)solver.mCudaContext->memFree(p);
    }
};
}
