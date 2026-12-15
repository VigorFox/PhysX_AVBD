// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdlib>
#include "PxgSimulationController.h"
#include "PxgSimulationCore.h"
#include "PxgFEMClothCore.h"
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
    PxArray<CUdeviceptr> allocations;
    PxU32 epochs = 0, grid = 0;
    const PxTriangleMesh* bakedMesh = NULL;
    const PxgFEMCloth* clothBuffer = NULL;
    PxU32* mappedFailure=NULL;
    bool failed=false, prepared=false;

    bool check(CUresult err,const char* op)
    {
        if(err==CUDA_SUCCESS)return true;
        failed=true;
        const char* detail=NULL; cuGetErrorString(err,&detail);
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,"Native AVBD surface %s failed (%s)",op,detail?detail:"CUDA error");
        return false;
    }
    template<class T> T* allocate(size_t count,const T* src=NULL)
    {
        CUdeviceptr ptr=0;
        if(!check(cuMemAlloc(&ptr,sizeof(T)*count),"cache allocation"))return NULL;
        allocations.pushBack(ptr);
        if(src && !check(cuMemcpyHtoD(ptr,src,count*sizeof(T)),"asset upload"))return NULL;
        return reinterpret_cast<T*>(ptr);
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
        if(controller->getNbActiveFEMCloths()!=1 || solver.mGpuContext->mBodyCount)
            return false;
        const auto slot=controller->getActiveFEMCloths()[0];
        auto* surface=controller->getBodySimManager().mDeformableSurfaces[slot];
        const auto* mesh=surface?surface->getTriangleMesh():NULL;
        if(!mesh || surface->getCore().materialHandles.size()!=1)return false;
        auto& material=solver.mGpuContext->getNarrowphaseCore()->mGpuFEMClothMaterialManager.getCPUMaterialData()[surface->getCore().materialHandles[0]];
        const auto& core=surface->getCore();
        if((core.bodyFlags & PxDeformableBodyFlag::eDISABLE_SELF_COLLISION) || core.linearDamping!=0 ||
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
        if(!check(cuMemHostAlloc(reinterpret_cast<void**>(&mappedFailure),sizeof(PxU32),CU_MEMHOSTALLOC_DEVICEMAP),"status allocation"))return false;
        *mappedFailure=0;
        CUdeviceptr deviceStatus=0;
        if(!check(cuMemHostGetDevicePointer(&deviceStatus,mappedFailure,0),"status mapping"))return false;
        table.failure=reinterpret_cast<volatile PxU32*>(deviceStatus);
        table.slot=slot;
        table.count=mesh->getNbVertices();
        table.elements=allocate(cook.elements.size(),cook.elements.begin());
        table.refs=allocate(cook.refs.size(),cook.refs.begin());
        table.offsets=allocate(cook.offsets.size(),cook.offsets.begin());
        table.order=allocate(cook.order.size(),cook.order.begin());
        table.colorEnds=allocate(cook.colorEnds.size(),cook.colorEnds.begin());
        table.colors=PxU32(cook.colorEnds.size()-1);
        table.radius=material.thickness;
        table.faces=mesh->getNbTriangles();
        table.leaves=1;
        while(table.leaves<(table.faces+7)/8)table.leaves*=2;
        table.boxes=allocate<SurfaceBox>(2*table.leaves);
        table.faceBoxes=allocate<SurfaceBox>(table.faces);
        table.selfHeads=allocate<PxU32>(table.count);
        table.featureCount=allocate<PxU32>(1);
        table.featureCapacity=PxMin(controller->getFEMClothCore()->getMaxContacts(),32u*table.count);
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
            l.delta=allocate<PxVec3>(l.count);l.centers=allocate<PxVec3>(l.count);l.rotations=allocate<PxVec3>(l.count);
        }
        totals.allocate(8*sizeof(PxU32),PX_FL);
        table.diagnostics=reinterpret_cast<PxU32*>(totals.getDevicePtr());
        if(!check(cuMemsetD32Async(totals.getDevicePtr(),0,8,solver.mStream),"reset counters"))return false;
        int blocks=0, sms=0;
        if(!check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,solve,128,0),"cooperative occupancy") ||
           !check(cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,solver.mCudaContextManager->getDevice()),"device query"))return false;
        grid=PxMin(PxU32(sms*blocks),(table.count+127)/128);
        bakedMesh=mesh;
        if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))std::printf("[NATIVE_SURFACE_ASSET] vertices=%u faces=%u materialRows=%u colors=%u cooperativeBlocks=%u\n",
            table.count,mesh->getNbTriangles(),cook.elements.size(),table.colors,grid);
        return !failed && grid>0;
    }
    SurfaceProgram(PxgAvbdCudaSolverCore& owner, PxgAllocatorDesc& alloc)
        : solver(owner), queryDistances(alloc.deviceAlloc,PxsHeapStats::eSOLVER),
          rows(alloc.deviceAlloc,PxsHeapStats::eSOLVER), totals(alloc.deviceAlloc,PxsHeapStats::eSOLVER) {}

    CUdeviceptr queryRange(CUdeviceptr base,size_t bytes,CUstream stream)
    {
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
        if(!check(cuMemcpyDtoDAsync(dst,base,bytes,stream),"NP query table") ||
           !check(cuLaunchKernel(writeRange,(n+63)/64,1,1,64,1,1,0,stream,args,NULL),"swept NP range"))return 0;
        return dst;
    }

    void prepare()
    {
        auto* controller = solver.mGpuContext->getSimulationController();
        prepared=false;
        if(mappedFailure && *static_cast<volatile PxU32*>(mappedFailure) && !failed)
        {
            failed=true;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"CUDA surface rejected the previous step; the last valid positions were retained.");
        }
        if (!controller->getNbActiveFEMCloths() || failed) return;
        if(!bake(controller))
        {
            failed=true;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"CUDA AVBD requires one unchanged flat single-material sheet, OGC self contact, zero damping, one collision update/substep, and prescribed supports.");
            return;
        }
        auto* np=controller->getFEMClothCore();
        CUdeviceptr cloth=controller->getSimulationCore()->getFEMClothBuffer().getDevicePtr();
        clothBuffer=reinterpret_cast<PxgFEMCloth*>(cloth);
        synchronizeStreams(solver.mCudaContext,np->getStream(),solver.mStream);
        PxU32 capacity=np->getMaxContacts();
        rows.allocate(size_t(capacity)*sizeof(SurfaceRigidRow),PX_FL);
        auto count=np->getRigidContactCount().getDevicePtr();
        table.capacity=capacity;table.nrRows=reinterpret_cast<const PxU32*>(count);
        table.rows=reinterpret_cast<SurfaceRigidRow*>(rows.getDevicePtr());
        float dt=solver.mGpuContext->getDt();
        table.epoch=epochs;
        void* init[]={&table,&cloth,&dt};
        if(!check(cuLaunchKernel(beginEpoch,(table.count+127)/128,1,1,128,1,1,0,solver.mStream,init,NULL),"epoch"))return;
        PxU32 slots = controller->getNbFEMCloths();
        CUdeviceptr infos=np->getRigidContactInfos().getDevicePtr(),points=np->getRigidContacts().getDevicePtr();
        CUdeviceptr normals=np->getRigidNormalPens().getDevicePtr(),weights=np->getRigidBarycentrics().getDevicePtr();
        CUdeviceptr map=solver.getSolverBodyIndices().mPtr, out=rows.getDevicePtr(), stats=totals.getDevicePtr();
        PxU32 bodies=solver.mSolverCoreDesc->numSolverBodies;
        auto* materials=solver.mGpuContext->getNarrowphaseCore();
        const auto& rigidBuffer=materials->mGpuMaterialManager.mGpuMaterialBuffer;
        const auto& clothMaterials=materials->mGpuFEMClothMaterialManager.mGpuMaterialBuffer;
        CUdeviceptr rigidData=rigidBuffer.getDevicePtr(),clothData=clothMaterials.getDevicePtr();
        PxU32 rigidCount=PxU32(rigidBuffer.getSize()/sizeof(PxsMaterialData));
        PxU32 clothCount=PxU32(clothMaterials.getSize()/sizeof(PxsDeformableSurfaceMaterialData));
        void* args[]={&cloth,&slots,&count,&capacity,&infos,&points,&normals,&weights,&map,&bodies,&out,&stats,&table,&solver.mSharedDescd,
            &rigidData,&rigidCount,&clothData,&clothCount};
        prepared=check(cuLaunchKernel(compileRows,128,1,1,128,1,1,0,solver.mStream,args,NULL),"compile contacts");
    }

    void launch()
    {
        PxU32 sharedPose=0;
        void* args[]={&solver.mSolverCoreDescd,&solver.mSharedDescd,&sharedPose,&table,&clothBuffer};
        if(check(cuLaunchCooperativeKernel(solve,grid,1,1,128,1,1,0,solver.mStream,args),"unified cooperative step"))
            ++epochs;
        synchronizeStreams(solver.mCudaContext,solver.mStream,solver.mGpuContext->getSimulationController()->getFEMClothCore()->getStream());
    }

    void release()
    {
        if (totals.getDevicePtr())
        {
            PxU32 stats[8] = {};
            const CUresult sync=cuStreamSynchronize(solver.mStream);
            const CUresult read=totals.getDevicePtr()?cuMemcpyDtoH(stats,totals.getDevicePtr(),sizeof(stats)):CUDA_ERROR_INVALID_VALUE;
            if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))std::printf("[NATIVE_SURFACE_ROWS] epochs=%u vertex=%u face=%u inactive=%u invalid=%u status=%d read=%d\n",
                epochs,stats[0],stats[1],stats[2],stats[3],int(sync),int(read));
            if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))std::printf("[NATIVE_OGC] maxFeatures=%u activeFrames=%u contact=%u topology=%u\n",stats[4],stats[5],stats[6],stats[7]);
            if(stats[3] || sync || read)PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR,PX_FL,"CUDA surface diagnostics failed.");
        }
        if(mappedFailure)cuMemFreeHost(mappedFailure);
        for(auto p:allocations)cuMemFree(p);
    }
};
}
