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
#include "PxgSoftBody.h"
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
    const PxsDeformableSurfaceMaterialData* clothMaterials, PxU32 clothMaterialCount,
    const PxgFEMRigidAttachment* rawAttachments, const PxU32* activeAttachments, PxU32 numAttachments,
    const PxgFEMFEMAttachment* rawCC, const PxU32* activeCC, PxU32 numCC,
    const PxgFEMFEMAttachment* rawCV, const PxU32* activeCV, PxU32 numCV,
    const PxgSoftBody* softBodies, PxU32 numSoftBodies)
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
        if(slot!=table.slot) continue;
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
    if (table.attachRows && table.attachHeads && rawAttachments && activeAttachments && numAttachments > 0u)
    {
        const float dt = shared->dt;
        const float invDt2 = (dt > 0.f) ? (1.f / (dt * dt)) : 0.f;
        const IterativeSolveDataAvbd& iter = shared->iterativeData;
        for (PxU32 a = blockIdx.x * blockDim.x + threadIdx.x; a < numAttachments; a += gridDim.x * blockDim.x)
        {
            SurfaceAttachRow row = {};
            row.arity = 0u;
            row.next[0] = row.next[1] = row.next[2] = PX_MAX_U32;
            const PxgFEMRigidAttachment att = rawAttachments[activeAttachments[a]];
            const PxU32 elemId = att.index1;
            const PxU32 slot = PxGetClothId(elemId);
            const PxU32 elemIdx = PxGetClothElementIndex(elemId);
            if (slot != table.slot || slot >= clothSlots)
            {
                table.attachRows[a] = row;
                continue;
            }
            const PxgFEMCloth& cloth = cloths[slot];
            const PxNodeIndex& node = reinterpret_cast<const PxNodeIndex&>(att.index0);
            PxU32 rb = 0u;
            if (node.isArticulation())
            {
                if (!iter.useFeatherstoneCoupling || !iter.artiCoreDesc || !iter.artiLinkBase)
                {
                    atomicAdd(totals + 3, 1u);
                    table.attachRows[a] = row;
                    continue;
                }
                const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[node.index()].articulationRemapId;
                const PxU32 base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
                if (base == 0xFFFFFFFFu)
                {
                    atomicAdd(totals + 3, 1u);
                    table.attachRows[a] = row;
                    continue;
                }
                rb = base + node.articulationLinkId();
            }
            else if (!node.isStaticBody())
            {
                rb = solverIndices[node.index()];
            }
            if (rb >= solverBodies)
            {
                atomicAdd(totals + 3, 1u);
                table.attachRows[a] = row;
                continue;
            }
            if (PxGetIsVertexType(att.baryOrType1))
            {
                if (elemIdx >= cloth.mNbVerts)
                {
                    atomicAdd(totals + 3, 1u);
                    table.attachRows[a] = row;
                    continue;
                }
                row.arity = 1u;
                row.vertices[0] = elemIdx;
                row.weights = PxVec3(1.f, 0.f, 0.f);
            }
            else
            {
                if (elemIdx >= cloth.mNbTriangles)
                {
                    atomicAdd(totals + 3, 1u);
                    table.attachRows[a] = row;
                    continue;
                }
                const uint4 tri = cloth.mTriangleVertexIndices[elemIdx];
                if (PxMax(tri.x, PxMax(tri.y, tri.z)) >= cloth.mNbVerts)
                {
                    atomicAdd(totals + 3, 1u);
                    table.attachRows[a] = row;
                    continue;
                }
                row.arity = 3u;
                row.vertices[0] = tri.x; row.vertices[1] = tri.y; row.vertices[2] = tri.z;
                row.weights = PxVec3(att.baryOrType1.x, att.baryOrType1.y, att.baryOrType1.z);
            }
            row.body = rb;
            row.localAnchor = att.localPose0;
            row.isDynamic = 0u;
            row.rigidMobility = 0.f;
            if (rb == 0u)
            {
                row.targetWorld = row.localAnchor;
            }
            else
            {
                const AvbdGpuLivePose lp = iter.livePoses[rb];
                const AvbdGpuBodyCold& bc = iter.bodiesCold[rb];
                row.targetWorld = lp.p + lp.q.rotate(row.localAnchor);
                if (bc.isDynamic)
                {
                    row.isDynamic = 1u;
                    const PxVec3 rArm = lp.q.rotate(row.localAnchor);
                    const float maxInvI = PxMax(bc.invInertia.x, PxMax(bc.invInertia.y, bc.invInertia.z));
                    row.rigidMobility = bc.invMass + rArm.magnitudeSquared() * maxInvI;
                    if (table.dynamicCount) atomicAdd(table.dynamicCount, 1u);
                }
            }
            float wTotal = row.rigidMobility;
            for (PxU32 k = 0u; k < row.arity; ++k)
                wTotal += row.weights[k] * row.weights[k] * table.state[row.vertices[k]].invMass;
            row.rho = (wTotal > 1.e-12f) ? PxMin(32.f * invDt2 / wTotal, AVBD_CONTACT_PENALTY_MAX) : 0.f;
            row.dual = PxVec3(0.f);
            row.pad = 0.f;
            for (PxU32 k = 0u; k < row.arity; ++k)
                row.next[k] = atomicExch(table.attachHeads + row.vertices[k], a * 3u + k);
            table.attachRows[a] = row;
        }
    }
    if (table.attachRows && table.attachHeads && (numCC > 0u || numCV > 0u))
    {
        const float dt = shared->dt;
        const float invDt2 = (dt > 0.f) ? (1.f / (dt * dt)) : 0.f;
        const PxU32 baseCC = numAttachments;
        const PxU32 baseCV = numAttachments + 2u * numCC;

        auto fillClothSide = [&](PxU32 outIdx, PxU32 elemId, const float4& bary, const PxVec3& targetW, float partnerInvW)
        {
            SurfaceAttachRow row = {};
            row.arity = 0u;
            row.next[0] = row.next[1] = row.next[2] = PX_MAX_U32;
            const PxU32 slot = PxGetClothId(elemId);
            const PxU32 elemIdx = PxGetClothElementIndex(elemId);
            if (slot != table.slot || slot >= clothSlots)
            {
                table.attachRows[outIdx] = row;
                return;
            }
            const PxgFEMCloth& cloth = cloths[slot];
            if (PxGetIsVertexType(bary))
            {
                if (elemIdx >= cloth.mNbVerts) { table.attachRows[outIdx] = row; return; }
                row.arity = 1u;
                row.vertices[0] = elemIdx;
                row.weights = PxVec3(1.f, 0.f, 0.f);
            }
            else
            {
                if (elemIdx >= cloth.mNbTriangles) { table.attachRows[outIdx] = row; return; }
                const uint4 tri = cloth.mTriangleVertexIndices[elemIdx];
                if (PxMax(tri.x, PxMax(tri.y, tri.z)) >= cloth.mNbVerts) { table.attachRows[outIdx] = row; return; }
                row.arity = 3u;
                row.vertices[0] = tri.x; row.vertices[1] = tri.y; row.vertices[2] = tri.z;
                row.weights = PxVec3(bary.x, bary.y, bary.z);
            }
            row.body = 0u;
            row.isDynamic = 0u;
            row.localAnchor = targetW;
            row.targetWorld = targetW;
            row.rigidMobility = partnerInvW;
            float wTotal = partnerInvW;
            for (PxU32 k = 0u; k < row.arity; ++k)
                wTotal += row.weights[k] * row.weights[k] * table.state[row.vertices[k]].invMass;
            row.rho = (wTotal > 1.e-12f) ? PxMin(32.f * invDt2 / wTotal, AVBD_CONTACT_PENALTY_MAX) : 0.f;
            row.dual = PxVec3(0.f);
            row.pad = 0.f;
            for (PxU32 k = 0u; k < row.arity; ++k)
                row.next[k] = atomicExch(table.attachHeads + row.vertices[k], outIdx * 3u + k);
            table.attachRows[outIdx] = row;
        };

        auto evalClothWorld = [&](PxU32 elemId, const float4& bary, PxVec3& outP, float& outW) -> bool
        {
            const PxU32 cId = PxGetClothId(elemId), eIdx = PxGetClothElementIndex(elemId);
            if (cId >= clothSlots) return false;
            const PxgFEMCloth& c = cloths[cId];
            if (PxGetIsVertexType(bary))
            {
                if (eIdx >= c.mNbVerts) return false;
                const float4 p = c.mPosition_InvMass[eIdx];
                outP = PxVec3(p.x, p.y, p.z); outW = p.w;
                return true;
            }
            if (eIdx >= c.mNbTriangles) return false;
            const uint4 tri = c.mTriangleVertexIndices[eIdx];
            if (PxMax(tri.x, PxMax(tri.y, tri.z)) >= c.mNbVerts) return false;
            const float4 p0 = c.mPosition_InvMass[tri.x], p1 = c.mPosition_InvMass[tri.y], p2 = c.mPosition_InvMass[tri.z];
            outP = PxVec3(p0.x, p0.y, p0.z) * bary.x + PxVec3(p1.x, p1.y, p1.z) * bary.y + PxVec3(p2.x, p2.y, p2.z) * bary.z;
            outW = bary.x * bary.x * p0.w + bary.y * bary.y * p1.w + bary.z * bary.z * p2.w;
            return true;
        };

        if (rawCC && activeCC && numCC > 0u)
        {
            for (PxU32 i = blockIdx.x * blockDim.x + threadIdx.x; i < numCC; i += gridDim.x * blockDim.x)
            {
                const PxgFEMFEMAttachment a = rawCC[activeCC[i]];
                const PxU32 id0 = PxU32(a.index0), id1 = a.index1;
                PxVec3 p0(0.f), p1(0.f); float w0 = 0.f, w1 = 0.f;
                const bool ok0 = evalClothWorld(id0, a.barycentricCoordinates0, p0, w0);
                const bool ok1 = evalClothWorld(id1, a.barycentricCoordinates1, p1, w1);
                if (ok0 && ok1)
                {
                    fillClothSide(baseCC + 2u * i, id0, a.barycentricCoordinates0, p1, w1);
                    fillClothSide(baseCC + 2u * i + 1u, id1, a.barycentricCoordinates1, p0, w0);
                }
                else
                {
                    table.attachRows[baseCC + 2u * i].arity = 0u;
                    table.attachRows[baseCC + 2u * i + 1u].arity = 0u;
                }
            }
        }
        if (rawCV && activeCV && numCV > 0u && softBodies)
        {
            for (PxU32 i = blockIdx.x * blockDim.x + threadIdx.x; i < numCV; i += gridDim.x * blockDim.x)
            {
                const PxgFEMFEMAttachment a = rawCV[activeCV[i]];
                const PxU32 id0 = PxU32(a.index0), id1 = a.index1;
                const PxU32 sbId = PxGetSoftBodyId(id1), eIdx = PxGetSoftBodyElementIndex(id1);
                PxVec3 p1(0.f); float w1 = 0.f; bool ok1 = false;
                if (sbId < numSoftBodies)
                {
                    const PxgSoftBody& sb = softBodies[sbId];
                    if (PxGetIsVertexType(a.barycentricCoordinates1))
                    {
                        if (eIdx < sb.mNumVertsGM)
                        {
                            const float4 p = sb.mSimPosition_InvMass[eIdx];
                            p1 = PxVec3(p.x, p.y, p.z); w1 = p.w; ok1 = true;
                        }
                    }
                    else if (eIdx < sb.mNumTetsGM)
                    {
                        const uint4 tet = sb.mSimTetIndices[eIdx];
                        if (PxMax(PxMax(tet.x, tet.y), PxMax(tet.z, tet.w)) < sb.mNumVertsGM)
                        {
                            const float4 s0 = sb.mSimPosition_InvMass[tet.x], s1 = sb.mSimPosition_InvMass[tet.y],
                                         s2 = sb.mSimPosition_InvMass[tet.z], s3 = sb.mSimPosition_InvMass[tet.w];
                            const float4 bc = a.barycentricCoordinates1;
                            p1 = PxVec3(s0.x, s0.y, s0.z) * bc.x + PxVec3(s1.x, s1.y, s1.z) * bc.y +
                                 PxVec3(s2.x, s2.y, s2.z) * bc.z + PxVec3(s3.x, s3.y, s3.z) * bc.w;
                            w1 = bc.x * bc.x * s0.w + bc.y * bc.y * s1.w + bc.z * bc.z * s2.w + bc.w * bc.w * s3.w;
                            ok1 = true;
                        }
                    }
                }
                if (ok1)
                    fillClothSide(baseCV + i, id0, a.barycentricCoordinates0, p1, w1);
                else
                    table.attachRows[baseCV + i].arity = 0u;
            }
        }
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
