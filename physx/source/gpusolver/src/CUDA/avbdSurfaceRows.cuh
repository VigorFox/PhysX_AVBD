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

#ifndef PXG_AVBD_SURFACE_ROWS_CUH
#define PXG_AVBD_SURFACE_ROWS_CUH
#include "avbd/surface/SurfaceRowSeed.h"
#include "PxgFEMCloth.h"
#include "PxgDeformableContactInfo.h"
#include "PxgSimulationCoreDesc.h"
#include "PxgSolverCoreDesc.h"
#include "PxsMaterialCombiner.h"
#include "PxsDeformableSurfaceMaterialCore.h"
using namespace physx;

extern "C" __global__ void compileNativeSurfaceRows(
    const PxgFEMCloth* cloths, PxU32 clothSlots, const PxU32* count, PxU32 capacity,
    const PxgFemOtherContactInfo* infos, const float4* points, const float4* normals,
    const float4* barycentrics, const PxU32* solverIndices, PxU32 solverBodies,
    SurfaceRigidRow* rows, PxU32* totals, SurfaceTable table,
    const PxgSolverSharedDesc<IterativeSolveDataAvbd>* shared,
    const PxsMaterialData* rigidMaterials, PxU32 rigidMaterialCount,
    const PxsDeformableSurfaceMaterialData* clothMaterials, PxU32 clothMaterialCount)
{
    const PxU32 size = *count;
    if (size > capacity)
    {
        if (!blockIdx.x && !threadIdx.x) atomicAdd(totals + 3, 1u);
        return;
    }
    for (PxU32 i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
    {
        const PxgFemOtherContactInfo info = infos[i];
        const PxU32 slot = PxGetClothId(info.pairInd1);
        const PxU32 element = PxGetClothElementIndex(info.pairInd1);
        const PxNodeIndex& node = reinterpret_cast<const PxNodeIndex&>(info.pairInd0);
        SurfaceRigidRow row = {};
        rows[i].arity = 0;
        if (slot >= clothSlots)
        {
            atomicAdd(totals + 3, 1u);
            continue;
        }
        if (element == PX_MAX_NB_DEFORMABLE_SURFACE_TRI)
        {
            atomicAdd(totals + 2, 1u);
            continue;
        }
        const PxgFEMCloth& cloth = cloths[slot];
        const float4 b = barycentrics[i], n = normals[i], p = points[i];
        if (node.isArticulation())
        {
            const IterativeSolveDataAvbd& iter = shared->iterativeData;
            if (!iter.useFeatherstoneCoupling || !iter.artiCoreDesc || !iter.artiLinkBase)
            {
                atomicAdd(totals + 3, 1u);
                continue;
            }
            const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[node.index()].articulationRemapId;
            if (artiRemapId >= iter.totalArticulationCapacity)
            {
                atomicAdd(totals + 3, 1u);
                continue;
            }
            const PxU32 base = iter.artiLinkBase[artiRemapId];
            if (base == 0xFFFFFFFFu)
            {
                atomicAdd(totals + 3, 1u);
                continue;
            }
            row.body = base + node.articulationLinkId();
        }
        else
        {
            row.body = node.isStaticBody() ? 0 : solverIndices[node.index()];
        }
        row.normal = PxVec3(n.x, n.y, n.z);
        row.endPoint = PxVec3(p.x, p.y, p.z);
        row.gap = n.w - p.w;
        if (row.body >= solverBodies || !row.normal.isNormalized() ||
            !row.endPoint.isFinite() || !PxIsFinite(row.gap))
        {
            atomicAdd(totals + 3, 1u);
            continue;
        }
        if (b.w != 0.f && element < cloth.mNbVerts)
        {
            row.arity = 1;
            row.vertices[0] = element;
            row.weights = PxVec3(1.f, 0.f, 0.f);
        }
        else if (b.w == 0.f && element < cloth.mNbTriangles)
        {
            const uint4 v = cloth.mTriangleVertexIndices[element];
            row.arity = 3;
            row.vertices[0] = v.x; row.vertices[1] = v.y; row.vertices[2] = v.z;
            row.weights = PxVec3(b.x, b.y, b.z);
            if (PxMax(v.x, PxMax(v.y, v.z)) >= cloth.mNbVerts || !row.weights.isFinite() ||
                PxAbs(b.x + b.y + b.z - 1.f) > 1.e-4f)
                row.arity = 0;
        }
        if (row.arity == 0)
        {
            atomicAdd(totals + 3, 1u);
            continue;
        }
        if(slot!=table.slot){atomicAdd(totals+3,1u);continue;}
        const PxU32 rigidMaterialId = info.getRigidMaterialIndex();
        if (rigidMaterialId >= rigidMaterialCount ||
            (row.arity == 3 && cloth.mMaterialIndices[element] >= clothMaterialCount))
        {
            atomicAdd(totals+3,1u);
            continue;
        }
        const auto& material = rigidMaterials[rigidMaterialId];
        const float clothFriction = row.arity == 1 ? cloth.mDynamicFrictions[element]
            : clothMaterials[cloth.mMaterialIndices[element]].dynamicFriction;
        row.friction = combineScalars(material.dynamicFriction, clothFriction, material.fricCombineMode);
        const auto& body = shared->iterativeData.bodiesCold[row.body];
        row.rigidTravel=PxVec3(0);
        row.isDynamic=0u;
        row.rigidMobility=0.f;
        row.localAnchor=PxVec3(0);
        row.startAnchor=PxVec3(0);
        PxVec3 anchor=table.state[row.vertices[0]].start;
        for(PxU32 k=1;k<row.arity;++k)
            anchor+=(table.state[row.vertices[k]].start-table.state[row.vertices[0]].start)*row.weights[k];
        // Reconstruct the exact start-of-step rigid surface point from the cloth
        // contact anchor and signed separation n.w: PhysX GPU convex/box triangle
        // narrowphase writes the cloth point into points[i] instead of rigidP.
        row.endPoint=anchor-row.normal*n.w;
        // A triangle contact plane is a valid half-space for all 3 vertices only
        // when no vertex already overhangs behind the plane (convex smooth support).
        // Overhanging box/corner hits use barycentric contact-point projection.
        PxU32 halfSpace=1u;
        if(row.arity==3)
        {
            const float tol=1.e-3f*(1.f+anchor.abs().maxElement());
            for(PxU32 k=0;k<3;++k)
                if(row.normal.dot(table.state[row.vertices[k]].start-anchor)<-tol)
                    halfSpace=0u;
        }
        row.isHalfSpace=halfSpace;
        if(row.body)
        {
            const auto pose=shared->iterativeData.livePoses[row.body];
            const PxVec3 localA=body.startPose.transformInv(anchor);
            row.rigidTravel=pose.p+pose.q.rotate(localA)-anchor;
            if(body.isDynamic)
            {
                row.isDynamic=1u;
                row.localAnchor=localA;
                row.startAnchor=anchor;
                row.localNormal=body.startPose.q.rotateInv(row.normal);
                const PxVec3 rW=anchor-body.startPose.p;
                const PxVec3 rn=body.startPose.q.rotateInv(rW.cross(row.normal));
                row.normal=pose.q.rotate(row.localNormal);
                row.rigidMobility=body.invMass+rn.x*rn.x*body.invInertia.x+rn.y*rn.y*body.invInertia.y+rn.z*rn.z*body.invInertia.z;
                if(table.dynamicCount) atomicAdd(table.dynamicCount,1u);
            }
            else
            {
                // The geometric plane travels with the prescribed rigid surface.
                row.endPoint=pose.p+pose.q.rotate(body.startPose.transformInv(row.endPoint));
                row.normal=pose.q.rotate(body.startPose.q.rotateInv(row.normal));
            }
        }
        row.restOffset=p.w;
        if(!seedSurfaceRow(table,row,i,shared->dt))continue;
        rows[i] = row;
        atomicAdd(totals + (row.arity == 1 ? 0 : 1), 1u);
    }
}

// Broad phase and primitive NP must cover the same possible endpoint. The
// contact distance is a search radius only; the NP witness keeps its rest gap.
extern "C" __global__ void writeSurfaceQueryDistance(const PxgFEMCloth* cloths, const PxU32* ids,
    const PxU32* elements, const float* travel, float* distances,PxU32 n)
{
    const PxU32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)
    {
        const PxU32 slot=ids[i];
        distances[elements[slot]]=cloths[slot].mOriginalContactOffset+travel[slot];
    }
}

#endif // PXG_AVBD_SURFACE_ROWS_CUH
