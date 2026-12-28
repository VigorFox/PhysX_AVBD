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

#define PX_AVBD_CUDA_SURFACE 1
#include "PxgAvbdCudaSolverCore.h"
#include "avbd/surface/SurfaceBasisCook.h"
#include "avbd/surface/SurfaceTable.h"
#include "PxgAvbdVolumeCook.h"
#include "PxgSolverCoreDesc.h"
#include "PxgCudaUtils.h"
#include "PxgHeapMemAllocator.h"
#include "PxgNarrowphaseCore.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgFEMCloth.h"
#include "PxgFEMClothCore.h"
#include "PxgSoftBodyCore.h"
#include "PxgSimulationCore.h"
#include "PxgSimulationController.h"
#include "PxgCudaMemoryAllocator.h"
#include "DyDeformableSurface.h"
#include "DyDeformableVolume.h"
#include "foundation/PxArray.h"
#include "foundation/PxUserAllocated.h"
#include <cstdlib>
#include <cstdio>

namespace physx
{
// Multi-actor GPU nodal deformable program (cloths and Neo-Hookean volumes)
// running inside the shared AVBD solver step. All device allocations go through
// PxgHeapMemoryAllocator (PxsHeapStats::eSOLVER) and pinned status memory goes
// through PX_PINNED_MEMORY_ALLOC_FLAGS / PX_PINNED_MEMORY_FREE.
struct PxgAvbdCudaSolverCore::SurfaceProgram : public PxUserAllocated
{
    PX_NOCOPY(SurfaceProgram)
public:
    struct ClothAsset : public PxUserAllocated
    {
        PX_NOCOPY(ClothAsset)
    public:
        SurfaceTable table = {};
        PxArray<void*> allocations;
        PxgTypedCudaBuffer<PxU32> totals;
        PxgTypedCudaBuffer<PxU32> dynamicCount;
        const PxTriangleMesh* bakedMesh = NULL;
        PxReal youngs = 0.f, poissons = 0.f, bend = 0.f;
        PxU32 slot = PX_MAX_U32;
        PxU32 grid = 0u;
        PxU32 epochs = 0u;
        bool seen = false;

        explicit ClothAsset(PxgHeapMemoryAllocator& alloc)
            : totals(alloc, PxsHeapStats::eSOLVER)
            , dynamicCount(alloc, PxsHeapStats::eSOLVER)
        {
        }

        void releaseAllocations(PxgHeapMemoryAllocator& alloc)
        {
            for(PxU32 i = 0u; i < allocations.size(); ++i)
                alloc.deallocate(allocations[i]);
            allocations.clear();
            bakedMesh = NULL;
            grid = 0u;
        }
    };

    struct VolumeAsset : public PxUserAllocated
    {
        PX_NOCOPY(VolumeAsset)
    public:
        AvbdVolumeTable volume = {};
        PxArray<void*> allocations;
        PxgTypedCudaBuffer<PxU32> dynamicCount;
        const PxTetrahedronMesh* simMesh = NULL;
        const void* auxData = NULL;
        PxU32 slot = PX_MAX_U32;
        PxU32 grid = 0u;
        PxU32 epochs = 0u;
        bool seen = false;

        explicit VolumeAsset(PxgHeapMemoryAllocator& alloc)
            : dynamicCount(alloc, PxsHeapStats::eSOLVER)
        {
        }

        void releaseAllocations(PxgHeapMemoryAllocator& alloc)
        {
            for(PxU32 i = 0u; i < allocations.size(); ++i)
                alloc.deallocate(allocations[i]);
            allocations.clear();
            volume.stats = NULL;
            volume.count = 0u;
            simMesh = NULL;
            auxData = NULL;
            grid = 0u;
        }
    };

    PxgAvbdCudaSolverCore& solver;
    PxgHeapMemoryAllocator& deviceAlloc;
    CUfunction compileRows = NULL, solveSurface = NULL, solveVolume = NULL, beginEpoch = NULL, writeRange = NULL, femAttachCouple = NULL;
    PxgTypedCudaBuffer<float> queryDistances;
    PxgTypedCudaBuffer<SurfaceRigidRow> rows;
    PxgTypedCudaBuffer<AvbdSoftRigidAccum> rigidAccum;
    PxgTypedCudaBuffer<SurfaceAttachRow> clothAttachRows;
    PxgTypedCudaBuffer<AvbdVolumeAttach> volumeAttachRows;
    PxArray<ClothAsset*> mCloths;
    PxArray<VolumeAsset*> mVolumes;
    PxArray<PxU32> mActiveClothIndices;
    PxArray<PxU32> mActiveVolumeIndices;
    const PxgFEMCloth* clothBuffer = NULL;
    PxgSoftBody* softBodies = NULL;
    PxU32* mappedFailure = NULL; // [0]: cloth failure, [1]: volume failure
    volatile PxU32* deviceClothFailure = NULL;
    volatile PxU32* deviceVolumeFailure = NULL;
    bool failed = false, prepared = false, released = false;

    bool check(CUresult err, const char* op)
    {
        if(err == CUDA_SUCCESS)
            return true;
        failed = true;
        const char* detail = NULL;
        cuGetErrorString(err, &detail);
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "Native AVBD nodal %s failed (%s)", op, detail ? detail : "CUDA error");
        return false;
    }

    template<class T> T* allocateInto(PxArray<void*>& list, size_t count, const T* src = NULL)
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
        list.pushBack(mem);
        const CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(mem);
        if(src && !check(solver.mCudaContext->memcpyHtoD(ptr, src, bytes), "asset upload"))
            return NULL;
        return reinterpret_cast<T*>(ptr);
    }

    bool ensureMappedStatus()
    {
        if(mappedFailure)
            return true;
        mappedFailure = PX_PINNED_MEMORY_ALLOC_FLAGS(PxU32, *solver.mCudaContextManager, 2,
            CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
        if(!mappedFailure)
        {
            failed = true;
            PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY, PX_FL, "Native AVBD nodal status allocation failed");
            return false;
        }
        mappedFailure[0] = 0u;
        mappedFailure[1] = 0u;
        CUdeviceptr deviceStatus = 0;
        if(!check(solver.mCudaContext->memHostGetDevicePointer(&deviceStatus, mappedFailure, 0), "status mapping"))
            return false;
        deviceClothFailure = reinterpret_cast<volatile PxU32*>(deviceStatus);
        deviceVolumeFailure = reinterpret_cast<volatile PxU32*>(deviceStatus + sizeof(PxU32));
        return true;
    }

    bool configureGrid(CUfunction fn, PxU32 count, PxU32& outGrid)
    {
        if(count <= 512u)
        {
            outGrid = 1u;
            return true;
        }
        int blocks = 0, sms = 0;
        if(!check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 128, 0), "cooperative occupancy") ||
           !check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, solver.mCudaContextManager->getDevice()), "device query"))
            return false;
        outGrid = PxMin(PxU32(sms * blocks), (count + 127u) / 128u);
        return outGrid != 0u;
    }

    bool resolveSurfaceKernels()
    {
        if(writeRange && solveSurface)
            return !failed;
        auto* wrangler = solver.mGpuKernelWranglerManager->getKernelWrangler();
        writeRange = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_QUERY);
        compileRows = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ROWS);
        beginEpoch = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_EPOCH);
        solveSurface = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_COOP);
        if(writeRange && compileRows && beginEpoch && solveSurface)
            return true;
        failed = true;
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD surface kernels are unavailable.");
        return false;
    }

    bool resolveVolumeKernels()
    {
        if(solveVolume)
            return !failed;
        auto* wrangler = solver.mGpuKernelWranglerManager->getKernelWrangler();
        solveVolume = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_COOP);
        if(solveVolume)
            return true;
        failed = true;
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD volume kernel is unavailable.");
        return false;
    }

    bool resolveFemAttachKernel()
    {
        if(femAttachCouple)
            return !failed;
        auto* wrangler = solver.mGpuKernelWranglerManager->getKernelWrangler();
        femAttachCouple = wrangler->getCuFunction(PxgKernelIds::AVBD_FEM_ATTACH_COUPLE);
        if(femAttachCouple)
            return true;
        failed = true;
        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD FEM-FEM attachment kernel is unavailable.");
        return false;
    }

    ClothAsset* findOrCreateCloth(PxU32 slot)
    {
        for(PxU32 i = 0u; i < mCloths.size(); ++i)
        {
            if(mCloths[i]->slot == slot)
                return mCloths[i];
        }
        ClothAsset* asset = PX_NEW(ClothAsset)(deviceAlloc);
        asset->slot = slot;
        mCloths.pushBack(asset);
        return asset;
    }

    VolumeAsset* findOrCreateVolume(PxU32 slot)
    {
        for(PxU32 i = 0u; i < mVolumes.size(); ++i)
        {
            if(mVolumes[i]->slot == slot)
                return mVolumes[i];
        }
        VolumeAsset* asset = PX_NEW(VolumeAsset)(deviceAlloc);
        asset->slot = slot;
        mVolumes.pushBack(asset);
        return asset;
    }

    bool bindClothSlot(PxgSimulationController& controller, PxU32 slot, PxU32& outAssetIndex, const char*& failReason)
    {
        auto* surface = controller.getBodySimManager().mDeformableSurfaces[slot];
        const auto* mesh = surface ? surface->getTriangleMesh() : NULL;
        if(!mesh || surface->getCore().materialHandles.size() != 1)
            { failReason = "mesh_or_mat_count"; return false; }
        PxgGpuNarrowphaseCore* npCore = solver.mGpuContext->getNarrowphaseCore();
        const PxU16 gpuMatIdx = npCore ? npCore->findFEMClothMaterialIndex(surface->getCore().materialHandles[0]) : PX_INVALID_U16;
        if(gpuMatIdx == PX_INVALID_U16)
            { failReason = "mat_index"; return false; }
        auto& material = npCore->mGpuFEMClothMaterialManager.getCPUMaterialData()[gpuMatIdx];
        const auto& core = surface->getCore();
        if((core.bodyFlags & PxDeformableBodyFlag::eDISABLE_SELF_COLLISION) || core.linearDamping < 0.f || !PxIsFinite(core.linearDamping) ||
           core.nbCollisionSubsteps != 1 || core.nbCollisionPairUpdatesPerTimestep != 1 ||
           !(material.elasticityDamping >= 0.f && PxIsFinite(material.elasticityDamping)) ||
           !(material.bendingDamping >= 0.f && PxIsFinite(material.bendingDamping)))
            { failReason = "core_or_damping"; return false; }

        if(!resolveSurfaceKernels() || !ensureMappedStatus())
            { failReason = "kernels_or_status"; return false; }

        ClothAsset* asset = findOrCreateCloth(slot);
        asset->seen = true;
        outAssetIndex = PX_MAX_U32;
        for(PxU32 i = 0u; i < mCloths.size(); ++i)
            if(mCloths[i] == asset) { outAssetIndex = i; break; }

        SurfaceTable& table = asset->table;
        table.elasticDamp = material.elasticityDamping;
        table.bendDamp = material.bendingDamping;

        const bool cacheValid = (asset->bakedMesh == mesh) && (table.slot == slot) &&
            (asset->youngs == material.youngs) && (asset->poissons == material.poissons) &&
            (asset->bend == material.bendingStiffness) && (table.radius == material.thickness);

        if(!cacheValid)
        {
            if(asset->bakedMesh)
                asset->releaseAllocations(deviceAlloc);
            asset->youngs = material.youngs;
            asset->poissons = material.poissons;
            asset->bend = material.bendingStiffness;
            SurfaceCook cook;
            if(!cook.build(*mesh, material))
                { failReason = "surface_cook"; return false; }
            table = {};
            table.elasticDamp = material.elasticityDamping;
            table.bendDamp = material.bendingDamping;
            table.failure = deviceClothFailure;
            table.slot = slot;
            table.count = mesh->getNbVertices();
            table.elements = allocateInto(asset->allocations, cook.elements.size(), cook.elements.begin());
            table.refs = allocateInto(asset->allocations, cook.refs.size(), cook.refs.begin());
            table.offsets = allocateInto(asset->allocations, cook.offsets.size(), cook.offsets.begin());
            table.order = allocateInto(asset->allocations, cook.order.size(), cook.order.begin());
            table.colorEnds = allocateInto(asset->allocations, cook.colorEnds.size(), cook.colorEnds.begin());
            table.colors = PxU32(cook.colorEnds.size() - 1);
            table.radius = material.thickness;
            table.ogcSep = (table.count <= 4096u) ? PxMin(material.thickness, 0.45f * cook.minEdge) : (0.5f * material.thickness);
            table.faces = mesh->getNbTriangles();
            table.leaves = 1u;
            while(table.leaves < (table.faces + 7u) / 8u)
                table.leaves *= 2u;
            table.boxes = allocateInto<SurfaceBox>(asset->allocations, 2u * table.leaves);
            table.faceBoxes = allocateInto<SurfaceBox>(asset->allocations, table.faces);
            table.selfHeads = allocateInto<PxU32>(asset->allocations, table.count);
            table.featureCount = allocateInto<PxU32>(asset->allocations, 1u);
            table.featureCapacity = 32u * table.count;
            table.features = allocateInto<SurfaceFeature>(asset->allocations, table.featureCapacity);
            table.seeds = allocateInto<PxVec3>(asset->allocations, table.count);
            table.snapshot = allocateInto<PxVec3>(asset->allocations, table.count);
            table.nodeColor = allocateInto(asset->allocations, cook.colors.size(), cook.colors.begin());
            table.heads = allocateInto<PxU32>(asset->allocations, table.count);
            table.attachHeads = allocateInto<PxU32>(asset->allocations, table.count);
            table.state = allocateInto<SurfaceState>(asset->allocations, table.count);
            table.residual = allocateInto<PxVec3>(asset->allocations, table.count);
            table.supportNormals = allocateInto<PxVec3>(asset->allocations, table.count);
            if(table.featureCapacity > PX_MAX_U32 / 6u)
                return false;
            table.pairCapacity = 6u * table.featureCapacity;
            table.pairs = allocateInto<uint2>(asset->allocations, table.pairCapacity);
            table.pairCount = allocateInto<unsigned long long>(asset->allocations, 1u);
            const size_t maxIncidence = size_t(6u) * table.featureCapacity;
            table.planeRanges = allocateInto<uint4>(asset->allocations, table.count);
            table.planes = allocateInto<float4>(asset->allocations, maxIncidence);
            table.planeRows = allocateInto<PxU32>(asset->allocations, maxIncidence);
            table.forceRefs = allocateInto<PxU32>(asset->allocations, maxIncidence);
            table.planeCount = allocateInto<PxU32>(asset->allocations, 1u);
            table.planeShift = allocateInto<float>(asset->allocations, table.featureCapacity);
            for(PxU32 k = 0u; k < sizeof(table.levels) / sizeof(table.levels[0]); ++k)
            {
                SurfaceBasisCook basis;
                if(!basis.build(*mesh, cook, 2u << k))
                    { failReason = "basis_cook"; return false; }
                auto& l = table.levels[k];
                l.count = PxU32(basis.stiffness.size());
                l.interpolation = allocateInto(asset->allocations, basis.interpolation.size(), basis.interpolation.begin());
                l.terms = allocateInto(asset->allocations, basis.terms.size(), basis.terms.begin());
                l.offsets = allocateInto(asset->allocations, basis.offsets.size(), basis.offsets.begin());
                l.stiffness = allocateInto(asset->allocations, l.count, basis.stiffness.begin());
                l.diagonal = allocateInto(asset->allocations, l.count, basis.diagonal.begin());
                l.delta = allocateInto<PxVec3>(asset->allocations, l.count);
                l.centers = allocateInto<PxVec3>(asset->allocations, l.count);
                l.rotations = allocateInto<PxVec3>(asset->allocations, l.count);
            }
            asset->totals.allocate(8u * sizeof(PxU32), PX_FL);
            table.diagnostics = reinterpret_cast<PxU32*>(asset->totals.getDevicePtr());
            if(!check(solver.mCudaContext->memsetD32Async(asset->totals.getDevicePtr(), 0u, 8u, solver.mStream), "reset counters"))
                return false;
            if(!configureGrid(solveSurface, table.count, asset->grid))
                return false;
            asset->bakedMesh = mesh;
            if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))
                std::printf("[NATIVE_SURFACE_ASSET] slot=%u vertices=%u faces=%u materialRows=%u colors=%u cooperativeBlocks=%u\n",
                    slot, table.count, mesh->getNbTriangles(), cook.elements.size(), table.colors, asset->grid);
        }
        return !failed && asset->grid > 0u;
    }

    bool bindVolumeSlot(PxgSimulationController& controller, PxU32 slot, PxU32& outAssetIndex)
    {
        auto& sim = *controller.getSimulationCore();
        auto* body = controller.getBodySimManager().mDeformableVolumes[slot];
        if(!body || !body->getSimulationMesh() || !body->getAuxData())
            return false;
        const auto& c = body->getCore();
        if(c.materialHandles.size() != 1 || c.cpuMaterialModel != PxDeformableVolumeMaterialModel::eNEO_HOOKEAN ||
           !(c.cpuElasticityDamping >= 0.f && PxIsFinite(c.cpuElasticityDamping)) ||
           !(c.linearDamping >= 0.f && PxIsFinite(c.linearDamping)) || c.kinematicTarget || c.volumeFlags ||
           c.bodyFlags != PxDeformableBodyFlag::eDISABLE_SELF_COLLISION ||
           (c.solverIterationCounts & 255) != 4 || c.maxLinearVelocity != PX_MAX_REAL)
            return false;
        const PxReal E = c.cpuYoungs, nu = c.cpuPoissons;
        if(!(E > 0.f && PxIsFinite(E) && nu > -1.f && nu < 0.5f))
            return false;

        if(!resolveVolumeKernels() || !ensureMappedStatus())
            return false;

        VolumeAsset* asset = findOrCreateVolume(slot);
        asset->seen = true;
        outAssetIndex = PX_MAX_U32;
        for(PxU32 i = 0u; i < mVolumes.size(); ++i)
            if(mVolumes[i] == asset) { outAssetIndex = i; break; }

        AvbdVolumeTable& volume = asset->volume;
        auto* np = controller.getSoftBodyCore();
        const PxU32 limit = PxU32(np->getRigidContactInfos().getSize() / sizeof(PxgFemOtherContactInfo));
        const PxTetrahedronMesh* simMesh = body->getSimulationMesh();
        const void* auxData = body->getAuxData();

        const bool cacheValid = (volume.count != 0u) && (asset->simMesh == simMesh) && (asset->auxData == auxData) &&
            (volume.slot == slot) && (volume.count == simMesh->getNbVertices()) && (volume.rows == simMesh->getNbTetrahedrons());

        if(!cacheValid)
        {
            if(volume.count)
                asset->releaseAllocations(deviceAlloc);
            AvbdVolumeCook cook;
            if(!cook.build(*simMesh, *static_cast<Gu::DeformableVolumeAuxData*>(body->getAuxData())))
                return false;
            volume = {};
            volume.slot = slot;
            volume.failure = deviceVolumeFailure;
            volume.count = simMesh->getNbVertices();
            volume.rows = cook.elements.size();
            volume.nbColors = cook.colors.size() - 1u;
            volume.elements = allocateInto(asset->allocations, volume.rows, cook.elements.begin());
            volume.stress = allocateInto<PxMat33>(asset->allocations, volume.rows);
            volume.colors = allocateInto(asset->allocations, cook.colors.size(), cook.colors.begin());
            volume.motion = allocateInto<PxVec3>(asset->allocations, volume.count);
            volume.invalid = allocateInto<PxU32>(asset->allocations, 1u);
            volume.activeVertices = allocateInto<PxU32>(asset->allocations, volume.count);
            volume.support = allocateInto<PxU32>(asset->allocations, volume.count);
            volume.np.capacity = PxU32(PxMin(PxU64(limit), PxU64(volume.rows) * AvbdVolumeTable::MaxContactsPerTet));
            if(!volume.np.capacity)
                return false;
            volume.tetColors = allocateInto(asset->allocations, volume.rows, cook.tetColors.begin());
            volume.tetToSorted = allocateInto(asset->allocations, volume.rows, cook.originalToSorted.begin());
            volume.heads = allocateInto<PxU32>(asset->allocations, volume.rows);
            volume.activeTets = allocateInto<PxU32>(asset->allocations, volume.rows);
            volume.activeCounts = allocateInto<PxU32>(asset->allocations, volume.nbColors + 2u);
            volume.contacts = allocateInto<AvbdVolumeContact>(asset->allocations, volume.np.capacity);
            if(std::getenv("PHYSX_AVBD_VOLUME_STATS"))
            {
                const PxU32 zero[5] = {};
                volume.stats = allocateInto(asset->allocations, 5u, zero);
            }
            if(failed || !configureGrid(solveVolume, PxMax(volume.rows, volume.count), asset->grid))
                return false;
            asset->simMesh = simMesh;
            asset->auxData = auxData;
            if(std::getenv("PHYSX_AVBD_VOLUME_STATS"))
                std::printf("[NATIVE_VOLUME_ASSET] slot=%u vertices=%u tets=%u colors=%u blocks=%u\n",
                    slot, volume.count, volume.rows, volume.nbColors, asset->grid);
        }

        if(limit < volume.np.capacity)
            return false;

        volume.mu = E / (2.f * (1.f + nu));
        volume.lambda = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
        volume.linearDamping = c.linearDamping;
        volume.elasticityDamping = c.cpuElasticityDamping;
        auto& in = volume.np;
        in.info = np->getRigidContactInfos().getTypedPtr();
        in.points = np->getRigidContacts().getTypedPtr();
        in.normals = np->getRigidNormalPens().getTypedPtr();
        in.barycentrics = np->getRigidBarycentrics().getTypedPtr();
        auto* materials = solver.mGpuContext->getNarrowphaseCore();
        const auto& rigid = materials->mGpuMaterialManager.mGpuMaterialBuffer;
        const auto& soft = materials->mGpuFEMMaterialManager.mGpuMaterialBuffer;
        in.rigidMaterials = reinterpret_cast<const PxsMaterialData*>(rigid.getDevicePtr());
        in.volumeMaterials = reinterpret_cast<const PxsDeformableVolumeMaterialData*>(soft.getDevicePtr());
        in.rigidMaterialCount = PxU32(rigid.getSize() / sizeof(PxsMaterialData));
        in.volumeMaterialCount = PxU32(soft.getSize() / sizeof(PxsDeformableVolumeMaterialData));
        volume.slot = slot;
        volume.rigidContacts = np->getRigidContactCount().getTypedPtr();
        volume.volumeContacts = np->getVolumeContactOrVTContactCount().getTypedPtr();
        const PxU32 numRigid = PxMax(1u, solver.mTotalBodies);
        asset->dynamicCount.allocate(sizeof(PxU32), PX_FL);
        volume.solverIndices = reinterpret_cast<const PxU32*>(solver.getSolverBodyIndices().mPtr);
        volume.rigidAccum = reinterpret_cast<AvbdSoftRigidAccum*>(rigidAccum.getDevicePtr());
        volume.dynamicCount = reinterpret_cast<PxU32*>(asset->dynamicCount.getDevicePtr());
        volume.numRigidBodies = numRigid;
        volume.hasJoints = (solver.mPairs.count > 0u || solver.mNbActiveArticulations > 0u) ? 1u : 0u;
        const PxU32 nbRigidVolAtt = sim.getNbRigidSoftBodyAttachments();
        const PxU32 nbVvAtt = sim.getNbSoftBodySoftBodyAttachments();
        const PxU32 nbCvAtt = sim.getNbClothSoftBodyAttachments();
        const PxU32 totalVolAtt = nbRigidVolAtt + 2u * nbVvAtt + nbCvAtt;
        if(totalVolAtt > 0u)
        {
            volumeAttachRows.allocate(size_t(totalVolAtt) * sizeof(AvbdVolumeAttach), PX_FL);
            volume.rawAttach = nbRigidVolAtt ? reinterpret_cast<const PxgFEMRigidAttachment*>(sim.getRigidSoftBodyAttachments().mPtr) : NULL;
            volume.activeAttachIds = nbRigidVolAtt ? reinterpret_cast<const PxU32*>(sim.getActiveRigidSoftBodyAttachments().mPtr) : NULL;
            volume.rawVvAttach = nbVvAtt ? reinterpret_cast<const PxgFEMFEMAttachment*>(sim.getSoftBodySoftBodyAttachments().mPtr) : NULL;
            volume.activeVvIds = nbVvAtt ? reinterpret_cast<const PxU32*>(sim.getActiveSoftBodySoftAttachments().mPtr) : NULL;
            volume.rawCvAttach = nbCvAtt ? reinterpret_cast<const PxgFEMFEMAttachment*>(sim.getClothSoftBodyAttachments().mPtr) : NULL;
            volume.activeCvIds = nbCvAtt ? reinterpret_cast<const PxU32*>(sim.getActiveClothSoftBodyAttachments().mPtr) : NULL;
            volume.cloths = reinterpret_cast<const PxgFEMCloth*>(sim.getFEMClothBuffer().getDevicePtr());
            volume.allSoftBodies = reinterpret_cast<const PxgSoftBody*>(sim.getSoftBodyBuffer().getDevicePtr());
            volume.attachments = reinterpret_cast<AvbdVolumeAttach*>(volumeAttachRows.getDevicePtr());
            volume.attachCount = totalVolAtt;
            volume.nbRigidAttach = nbRigidVolAtt;
            volume.nbVvAttach = nbVvAtt;
            volume.nbCvAttach = nbCvAtt;
            volume.numCloths = controller.getNbFEMCloths();
            volume.numSoftBodies = controller.getNbSoftBodies();
        }
        else
        {
            volume.rawAttach = NULL;
            volume.activeAttachIds = NULL;
            volume.rawVvAttach = NULL;
            volume.activeVvIds = NULL;
            volume.rawCvAttach = NULL;
            volume.activeCvIds = NULL;
            volume.cloths = NULL;
            volume.allSoftBodies = NULL;
            volume.attachments = NULL;
            volume.attachCount = 0u;
            volume.nbRigidAttach = 0u;
            volume.nbVvAttach = 0u;
            volume.nbCvAttach = 0u;
            volume.numCloths = 0u;
            volume.numSoftBodies = 0u;
        }
        return !failed && asset->grid > 0u;
    }

    void checkVolumeResult()
    {
        if(!mVolumes.empty() && mappedFailure && *static_cast<volatile PxU32*>(mappedFailure + 1))
        {
            const PxU32 reason = mappedFailure[1];
            mappedFailure[1] = 0u;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
                "AVBD device volume step not published (contact 1, material 2, local solve 4, determinant 8, capacity 16, NP 32, status %u).", reason);
        }
    }

    SurfaceProgram(PxgAvbdCudaSolverCore& owner, PxgAllocatorDesc& alloc)
        : solver(owner)
        , deviceAlloc(alloc.deviceAlloc)
        , queryDistances(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
        , rows(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
        , rigidAccum(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
        , clothAttachRows(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
        , volumeAttachRows(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
    {
    }

    ~SurfaceProgram() { release(); }

    CUdeviceptr queryRange(CUdeviceptr base, size_t bytes, CUstream stream)
    {
        if(failed)
            return 0;
        auto* ctrl = solver.mGpuContext->getSimulationController();
        PxU32 n = ctrl->getNbActiveFEMCloths();
        if(!n)
            return base;
        if(!resolveSurfaceKernels())
            return 0;
        auto* sim = ctrl->getSimulationCore();
        queryDistances.allocate(bytes, PX_FL);
        CUdeviceptr dst = queryDistances.getDevicePtr(), cloth = sim->getFEMClothBuffer().getDevicePtr(),
            ids = sim->getActiveFEMClothBuffer().getDevicePtr(), elems = sim->getFEMClothElementIndexBuffer().getDevicePtr(),
            travel = ctrl->getFEMClothCore()->getSpeculativeCCDContactOffset().mPtr;
        void* args[] = { &cloth, &ids, &elems, &travel, &dst, &n };
        if(!check(solver.mCudaContext->memcpyDtoDAsync(dst, base, bytes, stream), "NP query table") ||
           !check(solver.mCudaContext->launchKernel(writeRange, (n + 63u) / 64u, 1u, 1u, 64u, 1u, 1u, 0u, stream, args, NULL, PX_FL), "swept NP range"))
            return 0;
        return dst;
    }

    void prepare()
    {
        auto* controller = solver.mGpuContext->getSimulationController();
        prepared = false;
        mActiveClothIndices.clear();
        mActiveVolumeIndices.clear();
        if(failed)
            return;

        if(mappedFailure && *static_cast<volatile PxU32*>(mappedFailure) && !failed)
        {
            failed = true;
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
                "CUDA surface rejected the previous step; the last valid positions were retained.");
            return;
        }

        const PxU32 nbCloths = controller->getNbActiveFEMCloths();
        const PxU32 nbVolumes = controller->getNbActiveSoftBodies();
        if(!nbCloths && !nbVolumes)
            return;

        const PxU32 numRigid = PxMax(1u, solver.mTotalBodies);
        rigidAccum.allocate(numRigid * sizeof(AvbdSoftRigidAccum), PX_FL);

        for(PxU32 i = 0u; i < mCloths.size(); ++i) mCloths[i]->seen = false;
        for(PxU32 i = 0u; i < mVolumes.size(); ++i) mVolumes[i]->seen = false;

        if(nbCloths > 0u)
        {
            auto* np = controller->getFEMClothCore();
            auto* simCore = controller->getSimulationCore();
            clothBuffer = reinterpret_cast<const PxgFEMCloth*>(simCore->getFEMClothBuffer().getDevicePtr());
            synchronizeStreams(solver.mCudaContext, np->getStream(), solver.mStream);
            const PxU32 capacity = np->getMaxContacts();
            rows.allocate(size_t(capacity) * sizeof(SurfaceRigidRow), PX_FL);
            const PxU32 nbRigidClothAtt = simCore->getNbActiveRigidClothAttachments();
            const PxU32 nbCCAtt = simCore->getNbActiveClothClothAttachments();
            const PxU32 nbCVAtt = simCore->getNbClothSoftBodyAttachments();
            const PxU32 totalClothAtt = nbRigidClothAtt + 2u * nbCCAtt + nbCVAtt;
            if(totalClothAtt > 0u)
                clothAttachRows.allocate(size_t(totalClothAtt) * sizeof(SurfaceAttachRow), PX_FL);

            const PxU32* activeCloths = controller->getActiveFEMCloths();
            for(PxU32 i = 0u; i < nbCloths; ++i)
            {
                PxU32 assetIdx = PX_MAX_U32;
                const char* reason = "unknown";
                if(!bindClothSlot(*controller, activeCloths[i], assetIdx, reason))
                {
                    failed = true;
                    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
                        "CUDA AVBD cloth rejected (slot=%u reason=%s).", activeCloths[i], reason);
                    return;
                }
                ClothAsset& asset = *mCloths[assetIdx];
                asset.dynamicCount.allocate(sizeof(PxU32), PX_FL);
                asset.table.capacity = capacity;
                asset.table.nrRows = reinterpret_cast<const PxU32*>(np->getRigidContactCount().getDevicePtr());
                asset.table.rows = reinterpret_cast<SurfaceRigidRow*>(rows.getDevicePtr());
                asset.table.rigidAccum = reinterpret_cast<AvbdSoftRigidAccum*>(rigidAccum.getDevicePtr());
                asset.table.dynamicCount = reinterpret_cast<PxU32*>(asset.dynamicCount.getDevicePtr());
                asset.table.numRigidBodies = numRigid;
                asset.table.hasJoints = (solver.mPairs.count > 0u || solver.mNbActiveArticulations > 0u) ? 1u : 0u;
                asset.table.attachRows = totalClothAtt ? reinterpret_cast<SurfaceAttachRow*>(clothAttachRows.getDevicePtr()) : NULL;
                asset.table.attachCount = totalClothAtt;
                mActiveClothIndices.pushBack(assetIdx);
            }
        }

        if(nbVolumes > 0u)
        {
            auto* np = controller->getSoftBodyCore();
            softBodies = controller->getSimulationCore()->getSoftBodyBuffer().getTypedPtr();
            synchronizeStreams(solver.mCudaContext, np->getStream(), solver.mStream);

            const PxU32* activeVols = controller->getActiveSoftBodies();
            for(PxU32 i = 0u; i < nbVolumes; ++i)
            {
                PxU32 assetIdx = PX_MAX_U32;
                if(!bindVolumeSlot(*controller, activeVols[i], assetIdx))
                {
                    failed = true;
                    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
                        "AVBD device volume requires Neo-Hookean mesh, four iterations, nonnegative damping, no speculative CCD, and self-collision disabled.");
                    return;
                }
                mActiveVolumeIndices.pushBack(assetIdx);
            }
        }

        // Retire cached assets whose actors were removed from the scene.
        const auto& simMgr = controller->getBodySimManager();
        for(PxU32 i = mCloths.size(); i-- > 0u;)
        {
            ClothAsset* a = mCloths[i];
            if(!a->seen && (a->slot >= simMgr.mDeformableSurfaces.size() || simMgr.mDeformableSurfaces[a->slot] == NULL))
            {
                a->releaseAllocations(deviceAlloc);
                PX_DELETE(a);
                mCloths.remove(i);
                for(PxU32 k = 0u; k < mActiveClothIndices.size(); ++k)
                    if(mActiveClothIndices[k] > i) --mActiveClothIndices[k];
            }
        }
        for(PxU32 i = mVolumes.size(); i-- > 0u;)
        {
            VolumeAsset* a = mVolumes[i];
            if(!a->seen && (a->slot >= simMgr.mDeformableVolumes.size() || simMgr.mDeformableVolumes[a->slot] == NULL))
            {
                a->releaseAllocations(deviceAlloc);
                PX_DELETE(a);
                mVolumes.remove(i);
                for(PxU32 k = 0u; k < mActiveVolumeIndices.size(); ++k)
                    if(mActiveVolumeIndices[k] > i) --mActiveVolumeIndices[k];
            }
        }

        auto* simCoreCheck = controller->getSimulationCore();
        if(simCoreCheck && (simCoreCheck->getNbActiveClothClothAttachments() ||
            simCoreCheck->getNbSoftBodySoftBodyAttachments() ||
            simCoreCheck->getNbClothSoftBodyAttachments()))
        {
            if(!resolveFemAttachKernel())
                return;
        }

        prepared = (!mActiveClothIndices.empty() || !mActiveVolumeIndices.empty()) && !failed;
    }

    void launch(const PxVec3& gravity)
    {
        auto* controller = solver.mGpuContext->getSimulationController();
        const auto& simMgr = controller->getBodySimManager();
        const PxU32 hasJoints = (solver.mPairs.count > 0u || solver.mNbActiveArticulations > 0u) ? 1u : 0u;

        if(!mActiveClothIndices.empty())
        {
            auto* np = controller->getFEMClothCore();
            CUdeviceptr cloth = controller->getSimulationCore()->getFEMClothBuffer().getDevicePtr();
            const PxU32 slots = controller->getNbFEMCloths();
            const PxU32 capacity = np->getMaxContacts();
            CUdeviceptr count = np->getRigidContactCount().getDevicePtr();
            CUdeviceptr infos = np->getRigidContactInfos().getDevicePtr();
            CUdeviceptr points = np->getRigidContacts().getDevicePtr();
            CUdeviceptr normals = np->getRigidNormalPens().getDevicePtr();
            CUdeviceptr weights = np->getRigidBarycentrics().getDevicePtr();
            CUdeviceptr map = solver.getSolverBodyIndices().mPtr;
            CUdeviceptr out = rows.getDevicePtr();
            PxU32 bodies = solver.mTotalBodies;
            auto* materials = solver.mGpuContext->getNarrowphaseCore();
            const auto& rigidBuffer = materials->mGpuMaterialManager.mGpuMaterialBuffer;
            const auto& clothMaterials = materials->mGpuFEMClothMaterialManager.mGpuMaterialBuffer;
            CUdeviceptr rigidData = rigidBuffer.getDevicePtr();
            CUdeviceptr clothData = clothMaterials.getDevicePtr();
            PxU32 rigidCount = PxU32(rigidBuffer.getSize() / sizeof(PxsMaterialData));
            PxU32 clothCount = PxU32(clothMaterials.getSize() / sizeof(PxsDeformableSurfaceMaterialData));
            float dt = solver.mGpuContext->getDt();

            for(PxU32 idx = 0u; idx < mActiveClothIndices.size() && !failed; ++idx)
            {
                ClothAsset& asset = *mCloths[mActiveClothIndices[idx]];
                SurfaceTable& table = asset.table;
                table.hasJoints = hasJoints;
                table.epoch = asset.epochs;
                const auto* surf = simMgr.mDeformableSurfaces[table.slot];
                table.gravity = (surf && (surf->getCore().actorFlags & PxActorFlag::eDISABLE_GRAVITY)) ? PxVec3(0) : gravity;
                table.linearDamping = surf ? PxMax(0.f, surf->getCore().linearDamping) : 0.f;

                if(!check(solver.mCudaContext->memsetD32Async(asset.dynamicCount.getDevicePtr(), 0u, 1u, solver.mStream), "reset dynamic contact count"))
                    break;
                void* initArgs[] = { &table, &cloth, &dt };
                if(!check(solver.mCudaContext->launchKernel(beginEpoch, (table.count + 127u) / 128u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, initArgs, NULL, PX_FL), "epoch"))
                    break;

                CUdeviceptr stats = asset.totals.getDevicePtr();
                PxU32 capArg = capacity;
                PxU32 slotsArg = slots;
                auto* simCore = controller->getSimulationCore();
                PxU32 nbAttArg = simCore->getNbActiveRigidClothAttachments();
                CUdeviceptr rawAttArg = nbAttArg ? simCore->getRigidClothAttachments().mPtr : 0;
                CUdeviceptr actAttArg = nbAttArg ? simCore->getActiveRigidClothAttachments().mPtr : 0;
                PxU32 nbCCArg = simCore->getNbActiveClothClothAttachments();
                CUdeviceptr rawCCArg = nbCCArg ? simCore->getClothClothAttachments().mPtr : 0;
                CUdeviceptr actCCArg = nbCCArg ? simCore->getActiveClothClothAttachments().mPtr : 0;
                PxU32 nbCVArg = simCore->getNbClothSoftBodyAttachments();
                CUdeviceptr rawCVArg = nbCVArg ? simCore->getClothSoftBodyAttachments().mPtr : 0;
                CUdeviceptr actCVArg = nbCVArg ? simCore->getActiveClothSoftBodyAttachments().mPtr : 0;
                CUdeviceptr sbPtrArg = simCore->getSoftBodyBuffer().getDevicePtr();
                PxU32 numSbArg = controller->getNbSoftBodies();
                void* compileArgs[] = { &cloth, &slotsArg, &count, &capArg, &infos, &points, &normals, &weights, &map, &bodies, &out, &stats, &table, &solver.mSharedDescd,
                    &rigidData, &rigidCount, &clothData, &clothCount,
                    &rawAttArg, &actAttArg, &nbAttArg,
                    &rawCCArg, &actCCArg, &nbCCArg,
                    &rawCVArg, &actCVArg, &nbCVArg,
                    &sbPtrArg, &numSbArg };
                if(!check(solver.mCudaContext->launchKernel(compileRows, 128u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, compileArgs, NULL, PX_FL), "compile contacts"))
                    break;

                PxU32 sharedPose = 0u;
                void* solveArgs[] = { &solver.mSolverCoreDescd, &solver.mSharedDescd, &sharedPose, &table, &clothBuffer };
                const CUresult res = (asset.grid == 1u)
                    ? CUresult(solver.mCudaContext->launchKernel(solveSurface, 1u, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, solveArgs, NULL, PX_FL))
                    : cuLaunchCooperativeKernel(solveSurface, asset.grid, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, solveArgs);
                if(check(res, "unified cooperative step"))
                    ++asset.epochs;
            }
            synchronizeStreams(solver.mCudaContext, solver.mStream, np->getStream());
        }

        if(!mActiveVolumeIndices.empty())
        {
            for(PxU32 idx = 0u; idx < mActiveVolumeIndices.size() && !failed; ++idx)
            {
                VolumeAsset& asset = *mVolumes[mActiveVolumeIndices[idx]];
                AvbdVolumeTable& volume = asset.volume;
                volume.hasJoints = hasJoints;
                const auto& c = simMgr.mDeformableVolumes[volume.slot]->getCore();
                volume.gravity = (c.actorFlags & PxActorFlag::eDISABLE_GRAVITY) ? PxVec3(0) : gravity;
                void* args[] = { &solver.mSolverCoreDescd, &solver.mSharedDescd, &volume, &softBodies };
                const CUresult res = (asset.grid == 1u)
                    ? CUresult(solver.mCudaContext->launchKernel(solveVolume, 1u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL))
                    : cuLaunchCooperativeKernel(solveVolume, asset.grid, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, args);
            if(check(res, "cooperative volume step"))
                ++asset.epochs;
            }
            synchronizeStreams(solver.mCudaContext, solver.mStream, controller->getSoftBodyCore()->getStream());
        }

        auto* simCore = controller->getSimulationCore();
        const PxU32 nbCC = simCore->getNbActiveClothClothAttachments();
        const PxU32 nbVV = simCore->getNbSoftBodySoftBodyAttachments();
        const PxU32 nbCV = simCore->getNbClothSoftBodyAttachments();
        if(!failed && femAttachCouple && (nbCC > 0u || nbVV > 0u || nbCV > 0u))
        {
            CUdeviceptr clothsPtr = simCore->getFEMClothBuffer().getDevicePtr();
            PxU32 numClothsArg = controller->getNbFEMCloths();
            CUdeviceptr sbPtr = simCore->getSoftBodyBuffer().getDevicePtr();
            PxU32 numSbArg = controller->getNbSoftBodies();
            CUdeviceptr ccPtr = nbCC ? simCore->getClothClothAttachments().mPtr : 0;
            CUdeviceptr ccAct = nbCC ? simCore->getActiveClothClothAttachments().mPtr : 0;
            PxU32 nbCCArg = nbCC;
            CUdeviceptr vvPtr = nbVV ? simCore->getSoftBodySoftBodyAttachments().mPtr : 0;
            CUdeviceptr vvAct = nbVV ? simCore->getActiveSoftBodySoftAttachments().mPtr : 0;
            PxU32 nbVVArg = nbVV;
            CUdeviceptr cvPtr = nbCV ? simCore->getClothSoftBodyAttachments().mPtr : 0;
            CUdeviceptr cvAct = nbCV ? simCore->getActiveClothSoftBodyAttachments().mPtr : 0;
            PxU32 nbCVArg = nbCV;
            float dtArg = solver.mGpuContext->getDt();
            PxU32 itersArg = 12u;
            void* femArgs[] = {
                &clothsPtr, &numClothsArg, &sbPtr, &numSbArg,
                &ccPtr, &ccAct, &nbCCArg,
                &vvPtr, &vvAct, &nbVVArg,
                &cvPtr, &cvAct, &nbCVArg,
                &dtArg, &itersArg
            };
            check(solver.mCudaContext->launchKernel(femAttachCouple, 1u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, femArgs, NULL, PX_FL), "FEM-FEM attachment couple");
            if(!mActiveClothIndices.empty())
                synchronizeStreams(solver.mCudaContext, solver.mStream, controller->getFEMClothCore()->getStream());
            if(!mActiveVolumeIndices.empty())
                synchronizeStreams(solver.mCudaContext, solver.mStream, controller->getSoftBodyCore()->getStream());
        }
    }

    void release()
    {
        if(released)
            return;
        released = true;

        if(solver.mStream && (!mCloths.empty() || !mVolumes.empty()))
        {
            const CUresult sync = solver.mCudaContext->streamSynchronize(solver.mStream);
            for(PxU32 i = 0u; i < mCloths.size(); ++i)
            {
                ClothAsset* a = mCloths[i];
                if(a->totals.getDevicePtr())
                {
                    PxU32 stats[8] = {};
                    const CUresult read = CUresult(solver.mCudaContext->memcpyDtoH(stats, a->totals.getDevicePtr(), sizeof(stats)));
                    if(std::getenv("PHYSX_AVBD_SURFACE_STATS"))
                    {
                        std::printf("[NATIVE_SURFACE_ROWS] slot=%u epochs=%u vertex=%u face=%u inactive=%u invalid=%u status=%d read=%d\n",
                            a->slot, a->epochs, stats[0], stats[1], stats[2], stats[3], int(sync), int(read));
                        std::printf("[NATIVE_OGC] slot=%u maxFeatures=%u activeFrames=%u contact=%u topology=%u\n",
                            a->slot, stats[4], stats[5], stats[6], stats[7]);
                    }
                    if(stats[3] || sync || read)
                        PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "CUDA surface diagnostics failed.");
                }
            }
            for(PxU32 i = 0u; i < mVolumes.size(); ++i)
            {
                VolumeAsset* a = mVolumes[i];
                if(a->volume.count && std::getenv("PHYSX_AVBD_VOLUME_STATS"))
                    std::printf("[NATIVE_VOLUME] slot=%u launches=%u vertices=%u rows=%u colors=%u\n",
                        a->slot, a->epochs, a->volume.count, a->volume.rows, a->volume.nbColors);
                if(a->volume.stats && !failed)
                {
                    PxU32 counters[5] = {};
                    if(check(solver.mCudaContext->memcpyDtoH(counters, CUdeviceptr(a->volume.stats), sizeof(counters)), "volume counters"))
                        std::printf("[VOLUME_NP] slot=%u frames=%u rows=%u groups=%u maxRows=%u nodal=%u\n",
                            a->slot, counters[0], counters[1], counters[2], counters[3], counters[4]);
                }
            }
        }

        if(mappedFailure)
        {
            PX_PINNED_MEMORY_FREE(*solver.mCudaContextManager, mappedFailure);
            mappedFailure = NULL;
            deviceClothFailure = NULL;
            deviceVolumeFailure = NULL;
        }
        for(PxU32 i = 0u; i < mCloths.size(); ++i)
        {
            mCloths[i]->releaseAllocations(deviceAlloc);
            PX_DELETE(mCloths[i]);
        }
        mCloths.clear();
        for(PxU32 i = 0u; i < mVolumes.size(); ++i)
        {
            mVolumes[i]->releaseAllocations(deviceAlloc);
            PX_DELETE(mVolumes[i]);
        }
        mVolumes.clear();
        mActiveClothIndices.clear();
        mActiveVolumeIndices.clear();
        prepared = false;
    }
};
}

#endif // PXG_AVBD_SURFACE_PROGRAM_H
