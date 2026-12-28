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

#ifndef PXG_AVBD_SURFACE_PROGRAM_H
#define PXG_AVBD_SURFACE_PROGRAM_H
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
#include "PxgHeapMemAllocator.h"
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
    PX_NOCOPY(SurfaceProgram)
public:
    PxgAvbdCudaSolverCore& solver;
    PxgHeapMemoryAllocator& deviceAlloc;
    PxReal youngs=0, poissons=0, bend=0;
    CUfunction compileRows = NULL, solve = NULL, beginEpoch = NULL, writeRange=NULL;
    PxgTypedCudaBuffer<float> queryDistances;
    SurfaceTable table = {};
    PxgTypedCudaBuffer<SurfaceRigidRow> rows;
    PxgTypedCudaBuffer<PxU32> totals;
    PxgTypedCudaBuffer<AvbdSoftRigidAccum> rigidAccum;
    PxgTypedCudaBuffer<PxU32> dynamicCount;
    PxArray<void*> allocations;
    PxU32 epochs = 0, grid = 0;
    const PxTriangleMesh* bakedMesh = NULL;
    const PxgFEMCloth* clothBuffer = NULL;
    PxU32* mappedFailure=NULL;
    bool failed=false, prepared=false, released=false;

    bool check(CUresult err,const char* op)
    {
        if(err==CUDA_SUCCESS)return true;
        failed=true;
        const char* detail=NULL; cuGetErrorString(err,&detail);
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,"Native AVBD nodal %s failed (%s)",op,detail?detail:"CUDA error");
        return false;
    }
    template<class T> T* allocate(size_t count,const T* src=NULL)
    {
        const size_t bytes = sizeof(T) * count;
        if(bytes == 0u)
            return NULL;
        void* mem = deviceAlloc.allocate(bytes, PxsHeapStats::eSOLVER, PX_FL);
        if(!mem)
        {
            failed = true;
            PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY, PX_FL,
                "Native AVBD nodal cache allocation failed (%llu bytes)", static_cast<unsigned long long>(bytes));
            return NULL;
        }
        allocations.pushBack(mem);
        const CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(mem);
        if(src && !check(solver.mCudaContext->memcpyHtoD(ptr, src, bytes), "asset upload"))
            return NULL;
        return reinterpret_cast<T*>(ptr);
    }
    // A fixed cooked volume uses the same storage lifetime, solver stream,
    // launch boundary and completion check as the other nodal material.
    AvbdVolumeTable volume = {};
    PxgSoftBody* softBodies = NULL;

    bool reserveStatus(volatile PxU32*& dst)
    {
        if(mappedFailure)
        {
            PX_PINNED_MEMORY_FREE(*solver.mCudaContextManager, mappedFailure);
            mappedFailure = NULL;
        }
        mappedFailure = PX_PINNED_MEMORY_ALLOC_FLAGS(PxU32, *solver.mCudaContextManager, 1,
            CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
        if(!mappedFailure)
        {
            failed = true;
            PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY, PX_FL, "Native AVBD nodal status allocation failed");
            return false;
        }
        *mappedFailure = 0;
        CUdeviceptr deviceStatus = 0;
        if(!check(solver.mCudaContext->memHostGetDevicePointer(&deviceStatus, mappedFailure, 0), "status mapping"))
            return false;
        dst = reinterpret_cast<volatile PxU32*>(deviceStatus);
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
           !(c.cpuElasticityDamping>=0.f && PxIsFinite(c.cpuElasticityDamping)) ||
           !(c.linearDamping>=0.f && PxIsFinite(c.linearDamping)) || c.kinematicTarget || c.volumeFlags ||
           c.bodyFlags!=PxDeformableBodyFlag::eDISABLE_SELF_COLLISION ||
           (c.solverIterationCounts&255)!=4 || c.maxLinearVelocity!=PX_MAX_REAL)return false;
        const PxReal E=c.cpuYoungs, nu=c.cpuPoissons;
        if(!(E>0 && PxIsFinite(E) && nu>-1 && nu<0.5f))return false;
        volume.mu=E/(2*(1+nu));
        volume.lambda=E*nu/((1+nu)*(1-2*nu));
        volume.linearDamping=c.linearDamping;
        volume.elasticityDamping=c.cpuElasticityDamping;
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
        if(count<=512u)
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
           !(material.elasticityDamping>=0.f && PxIsFinite(material.elasticityDamping)) ||
           !(material.bendingDamping>=0.f && PxIsFinite(material.bendingDamping)))return false;
        // Dynamic friction and damping are reloaded every frame. Topology and the
        // elastic coefficients belong to the baked asset, not to its slot.
        table.elasticDamp=material.elasticityDamping;
        table.bendDamp=material.bendingDamping;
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
        : solver(owner), deviceAlloc(alloc.deviceAlloc), queryDistances(alloc.deviceAlloc,PxsHeapStats::eSOLVER),
          rows(alloc.deviceAlloc,PxsHeapStats::eSOLVER), totals(alloc.deviceAlloc,PxsHeapStats::eSOLVER),
          rigidAccum(alloc.deviceAlloc,PxsHeapStats::eSOLVER), dynamicCount(alloc.deviceAlloc,PxsHeapStats::eSOLVER) {}
    ~SurfaceProgram() { release(); }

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
            void* args[]={&solver.mSolverCoreDescd,&solver.mSharedDescd,&volume,&softBodies};
            const CUresult res=(grid==1u)
                ? CUresult(solver.mCudaContext->launchKernel(solve,1u,1u,1u,128u,1u,1u,0u,solver.mStream,args,NULL,PX_FL))
                : cuLaunchCooperativeKernel(solve,grid,1,1,128,1,1,0,solver.mStream,args);
            if(check(res,"cooperative volume step"))
                ++epochs;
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
            : cuLaunchCooperativeKernel(solve,grid,1,1,128,1,1,0,solver.mStream,args);
        if(check(res,"unified cooperative step"))
            ++epochs;
        synchronizeStreams(solver.mCudaContext,solver.mStream,solver.mGpuContext->getSimulationController()->getFEMClothCore()->getStream());
    }

    void release()
    {
        if(released)
            return;
        released = true;
        if (totals.getDevicePtr() && solver.mStream)
        {
            PxU32 stats[8] = {};
            const CUresult sync=solver.mCudaContext->streamSynchronize(solver.mStream);
            const CUresult read=totals.getDevicePtr()?CUresult(solver.mCudaContext->memcpyDtoH(stats,totals.getDevicePtr(),sizeof(stats))):CUDA_ERROR_INVALID_VALUE;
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
        if(volume.stats && !failed && solver.mStream)
        {
            PxU32 counters[5]={};
            if(check(solver.mCudaContext->streamSynchronize(solver.mStream),"volume diagnostic completion") &&
               check(solver.mCudaContext->memcpyDtoH(counters,CUdeviceptr(volume.stats),sizeof(counters)),"volume counters"))
                std::printf("[VOLUME_NP] frames=%u rows=%u groups=%u maxRows=%u nodal=%u\n",
                    counters[0],counters[1],counters[2],counters[3],counters[4]);
        }
        if(mappedFailure)
        {
            PX_PINNED_MEMORY_FREE(*solver.mCudaContextManager, mappedFailure);
            mappedFailure = NULL;
        }
        for(PxU32 i = 0u; i < allocations.size(); ++i)
            deviceAlloc.deallocate(allocations[i]);
        allocations.clear();
        volume.stats = NULL;
        volume.count = 0u;
        bakedMesh = NULL;
        prepared = false;
    }
};
}

#endif // PXG_AVBD_SURFACE_PROGRAM_H
