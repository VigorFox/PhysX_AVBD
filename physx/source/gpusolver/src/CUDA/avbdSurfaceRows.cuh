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
#include "avbd/AvbdVolumeTable.h"
#include "PxgFEMCloth.h"
#include "PxgSoftBody.h"
#include "PxgDeformableContactInfo.h"
#include "PxgSimulationCoreDesc.h"
#include "PxgSolverCoreDesc.h"
#include "PxsMaterialCombiner.h"
#include "PxsDeformableSurfaceMaterialCore.h"
#include "PxsDeformableVolumeMaterialCore.h"

using namespace physx;

// A separated point near a rigid edge can have an oblique closest-point
// normal. On the interior of a flat sheet it is not a supporting normal:
// freezing it for the step turns tangential travel into normal compression.
// Only discard the redundant vertex witness on a closed, coplanar fan.
__device__ inline bool avbdRedundantSurfaceVertex(const SurfaceTable& table, PxU32 v, const PxVec3& n,
	const PxVec3& rigidPoint, const PxVec3& relativeTravel)
{
	const PxU32 begin = table.offsets[v], end = table.offsets[v + 1u];
	if (end - begin > 64u)
		return false;
	const PxVec3 x = table.state[v].start;
	PxU32 faces = 0u, sharedEdges = 0u;
	PxVec3 axis(0.f);
	for (PxU32 j = begin; j < end; ++j)
	{
		const PxU32 ref = table.refs[j], id = ref / 4u, k = ref % 4u;
		if (id >= table.faces)
		{
			// SurfaceCook stores the two edge endpoints in hinge slots 2,3.
			sharedEdges += (k >= 2u);
			continue;
		}
		const SurfaceElement& tri = table.elements[id];
		const PxVec3 a = table.state[tri.node[(k + 1u) % 3u]].start - x;
		const PxVec3 b = table.state[tri.node[(k + 2u) % 3u]].start - x;
		const PxVec3 normal = a.cross(b);
		const PxReal area2 = normal.magnitudeSquared();
		if (!(area2 > 1.e-8f * a.magnitudeSquared() * b.magnitudeSquared()))
			return false;
		if (faces == 0u)
		{
			axis = normal * PxRecipSqrt(area2);
			// Retain aligned normals and potential crossings of the sheet.
			const PxReal side = axis.dot(x - rigidPoint);
			if (PxAbs(axis.dot(n)) >= 0.9999f || side * (side + axis.dot(relativeTravel)) <= 0.f)
				return false;
		}
		else if (axis.dot(normal) < 0.99999f * PxSqrt(area2))
			return false;
		++faces;
	}
	return faces >= 3u && faces == sharedEdges;
}

// Scene-wide single-pass cloth contact & rigid-cloth attachment compiler.
// Static/kinematic contacts populate SurfaceRigidRow (for exact Schur static contact solve);
// dynamic rigid/RC contacts and all rigid-cloth attachments emit directly into unified
// IterativeSolveDataAvbd::softCouplingRows for zero-atomicAdd CSR gather on rigid/RC bodies.
extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuSurfaceCompileAllLaunch(
	const PxgFEMCloth* cloths, PxU32 clothSlots, const PxU32* count, PxU32 capacity,
	const PxgFemOtherContactInfo* infos, const float4* points, const float4* normals,
	const float4* barycentrics, const PxU32* solverIndices, PxU32 solverBodies,
	SurfaceRigidRow* rows, const SurfaceTable* tables, const PxU32* slotToActive, PxU32 nbActiveCloths,
	const PxgSolverSharedDesc<IterativeSolveDataAvbd>* shared,
	const PxsMaterialData* rigidMaterials, PxU32 rigidMaterialCount,
	const PxsDeformableSurfaceMaterialData* clothMaterials, PxU32 clothMaterialCount,
	const PxgFEMRigidAttachment* rawAttachments, const PxU32* activeAttachments, PxU32 numAttachments)
{
	const IterativeSolveDataAvbd& iter = shared->iterativeData;
	const float dt = shared->dt;
	const float invDt2 = (dt > 0.f) ? (1.f / (dt * dt)) : 0.f;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	const PxU32 size = count ? *count : 0u;
	if (size > capacity)
	{
		if (tid == 0u && nbActiveCloths > 0u)
			atomicAdd(tables[0].diagnostics + 3, 1u);
		return;
	}

	for (PxU32 i = tid; i < size; i += stride)
	{
		rows[i].arity = 0u;
		const PxgFemOtherContactInfo info = infos[i];
		const PxU32 slot = PxGetClothId(info.pairInd1);
		const PxU32 element = PxGetClothElementIndex(info.pairInd1);
		const PxNodeIndex& node = reinterpret_cast<const PxNodeIndex&>(info.pairInd0);
		if (slot >= clothSlots)
			continue;
		const PxU32 actIdx = slotToActive[slot];
		if (actIdx >= nbActiveCloths)
			continue;
		const SurfaceTable& table = tables[actIdx];
		PxU32* totals = table.diagnostics;
		if (element == PX_MAX_NB_DEFORMABLE_SURFACE_TRI)
		{
			atomicAdd(totals + 2, 1u);
			continue;
		}
		const PxgFEMCloth& cloth = cloths[slot];
		const float4 b = barycentrics[i], n = normals[i], p = points[i];

		PxU32 rb = 0u;
		if (node.isArticulation())
		{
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
			rb = base + node.articulationLinkId();
		}
		else if (!node.isStaticBody())
		{
			rb = solverIndices[node.index()];
		}

		const PxVec3 worldN(n.x, n.y, n.z);
		const PxVec3 worldP(p.x, p.y, p.z);
		const PxReal gap = n.w - p.w;
		if (rb >= solverBodies || !worldN.isNormalized() || !worldP.isFinite() || !PxIsFinite(gap))
		{
			atomicAdd(totals + 3, 1u);
			continue;
		}

		PxU32 arity = 0u;
		PxU32 verts[3] = { 0u, 0u, 0u };
		PxVec3 wts(0.f);
		if (b.w != 0.f && element < cloth.mNbVerts)
		{
			arity = 1u;
			verts[0] = element;
			wts = PxVec3(1.f, 0.f, 0.f);
		}
		else if (b.w == 0.f && element < cloth.mNbTriangles)
		{
			const uint4 v = cloth.mTriangleVertexIndices[element];
			arity = 3u;
			verts[0] = v.x; verts[1] = v.y; verts[2] = v.z;
			wts = PxVec3(b.x, b.y, b.z);
			if (PxMax(v.x, PxMax(v.y, v.z)) >= cloth.mNbVerts || !wts.isFinite() ||
				PxAbs(b.x + b.y + b.z - 1.f) > 1.e-4f)
				arity = 0u;
		}
		if (arity == 0u)
		{
			atomicAdd(totals + 3, 1u);
			continue;
		}

		const PxU32 rigidMaterialId = info.getRigidMaterialIndex();
		if (rigidMaterialId >= rigidMaterialCount ||
			(arity == 3u && cloth.mMaterialIndices[element] >= clothMaterialCount))
		{
			atomicAdd(totals + 3, 1u);
			continue;
		}
		const PxsMaterialData& material = rigidMaterials[rigidMaterialId];
		const float clothFriction = (arity == 1u) ? cloth.mDynamicFrictions[element]
			: clothMaterials[cloth.mMaterialIndices[element]].dynamicFriction;
		const float friction = combineScalars(material.dynamicFriction, clothFriction, material.fricCombineMode);

		PxVec3 anchor = table.state[verts[0]].start;
		for (PxU32 k = 1u; k < arity; ++k)
			anchor += (table.state[verts[k]].start - table.state[verts[0]].start) * wts[k];

		const AvbdGpuBodyCold& body = iter.bodiesCold[rb];
		const bool isDyn = (rb != 0u) && (body.isDynamic != 0u);

		if (isDyn)
		{
			if (!iter.softCouplingRows || !iter.softCouplingCounters || !table.coupleHeads)
			{
				atomicAdd(totals + 3, 1u);
				continue;
			}
			const AvbdGpuLivePose lp = iter.livePoses[rb];
			if (arity == 1u && gap > 0.f && n.w > 0.f)
			{
				const PxVec3 rigidTravel = (lp.p + lp.q.rotate(body.startPose.transformInv(worldP))) - worldP;
				const PxVec3 relativeTravel = (table.state[element].hat - anchor) - rigidTravel;
				if (avbdRedundantSurfaceVertex(table, element, worldN, worldP, relativeTravel))
					continue;
			}
			const PxVec3 localA = body.startPose.transformInv(anchor);
			const PxVec3 localN = body.startPose.q.rotateInv(worldN);
			const PxVec3 rigidAnchorDisp = (lp.p + lp.q.rotate(localA)) - anchor;
			const PxVec3 rW = anchor - body.startPose.p;
			const PxVec3 rn = body.startPose.q.rotateInv(rW.cross(worldN));
			const PxReal rigidMob = body.invMass +
				rn.x * rn.x * body.invInertia.x +
				rn.y * rn.y * body.invInertia.y +
				rn.z * rn.z * body.invInertia.z;
			PxReal femMob = 0.f;
			PxReal femComp = 0.f;
			PxVec3 femDisp(0.f);
			for (PxU32 k = 0u; k < arity; ++k)
			{
				const SurfaceState& st = table.state[verts[k]];
				const PxReal w2 = wts[k] * wts[k];
				femMob += w2 * st.invMass;
				const PxReal kEl = table.vertStiff ? table.vertStiff[verts[k]] : 0.f;
				const PxReal denom = invDt2 + st.invMass * kEl;
				if (st.invMass > 0.f && denom > 1.e-12f)
					femComp += w2 * (st.invMass / denom);
				femDisp += (st.hat - st.start) * wts[k];
			}
			const bool isClosing = (gap + (femDisp - rigidAnchorDisp).dot(worldN)) <= 0.f;
			const PxReal wTot = femMob + rigidMob;
			if (!(wTot > 1.e-12f))
				continue;
			const PxReal totalComp = femComp + rigidMob * dt * dt;
			const PxReal kEff = (totalComp > 1.e-12f) ? (1.f / totalComp) : (invDt2 / wTot);

			const PxU32 rIdx = atomicAdd(&iter.softCouplingCounters->numRows, 1u);
			if (rIdx >= iter.softCouplingCapacity)
			{
				atomicOr(&iter.softCouplingCounters->overflow, 1u);
				if (iter.overflowReport)
					atomicOr(const_cast<PxU32*>(iter.overflowReport), 2u);
				continue;
			}

			AvbdGpuCouplingRow cRow = {};
			cRow.normal = worldN;
			cRow.gap = gap;
			cRow.localNormal = localN;
			cRow.friction = friction;
			cRow.localAnchor = localA;
			cRow.rho = PxMin(PxMax(4.f * kEff, AVBD_CONTACT_CONDITIONING * invDt2 / wTot), AVBD_CONTACT_PENALTY_MAX);
			cRow.startAnchor = anchor;
			cRow.body = rb;
			cRow.dual = PxVec3(0.f);
			cRow.flags = eAVBD_COUPLE_ACTIVE | eAVBD_COUPLE_CONTACT | eAVBD_COUPLE_DYNAMIC_RB |
				(isClosing ? eAVBD_COUPLE_CLOSING : 0u);
			cRow.femPoint = anchor;
			cRow.actorSlot = slot;
			cRow.femStartPoint = anchor;
			cRow.arity = arity;
			for (PxU32 k = 0u; k < 4u; ++k)
			{
				cRow.nodes[k] = (k < arity) ? verts[k] : 0u;
				cRow.weights[k] = (k < arity) ? wts[k] : 0.f;
				cRow.next[k] = PX_MAX_U32;
			}
			cRow.rigidMobility = rigidMob;
			cRow.femMobility = femMob;
			cRow.srcRowIdx = i;
			cRow.rhoT = PxMin(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);

			iter.softCouplingRows[rIdx] = cRow;
			for (PxU32 k = 0u; k < arity; ++k)
				iter.softCouplingRows[rIdx].next[k] = atomicExch(table.coupleHeads + verts[k], (rIdx << 2) | k);
			atomicAdd(&iter.softCouplingCounts[rb], 1u);
			if (table.dynamicCount)
				atomicAdd(table.dynamicCount, 1u);
			atomicAdd(totals + (arity == 1u ? 0 : 1), 1u);
			continue;
		}

		// Static / kinematic rigid contact: keep on SurfaceRigidRow for exact Schur static contact solve.
		SurfaceRigidRow row = {};
		row.body = rb;
		row.normal = worldN;
		row.endPoint = anchor - worldN * n.w;
		row.gap = gap;
		row.arity = arity;
		row.vertices[0] = verts[0]; row.vertices[1] = verts[1]; row.vertices[2] = verts[2];
		row.weights = wts;
		row.friction = friction;
		row.rigidTravel = PxVec3(0.f);
		row.isDynamic = 0u;
		row.rigidMobility = 0.f;
		row.localAnchor = PxVec3(0.f);
		row.startAnchor = PxVec3(0.f);
		row.slot = slot;

		PxU32 halfSpace = 1u;
		if (arity == 3u)
		{
			const float tol = 1.e-3f * (1.f + anchor.abs().maxElement());
			for (PxU32 k = 0u; k < 3u; ++k)
				if (worldN.dot(table.state[verts[k]].start - anchor) < -tol)
					halfSpace = 0u;
		}
		row.isHalfSpace = halfSpace;
		if (rb != 0u)
		{
			const AvbdGpuLivePose pose = iter.livePoses[rb];
			const PxVec3 localA = body.startPose.transformInv(anchor);
			row.rigidTravel = pose.p + pose.q.rotate(localA) - anchor;
			row.endPoint = pose.p + pose.q.rotate(body.startPose.transformInv(row.endPoint));
			row.normal = pose.q.rotate(body.startPose.q.rotateInv(worldN));
		}
		row.restOffset = p.w;
		if (!seedSurfaceRow(table, row, i, dt))
			continue;
		rows[i] = row;
		atomicAdd(totals + (arity == 1u ? 0 : 1), 1u);
	}

	// Compile all rigid-cloth attachments directly into unified softCouplingRows.
	if (rawAttachments && activeAttachments && numAttachments > 0u && iter.softCouplingRows && iter.softCouplingCounters)
	{
		for (PxU32 a = tid; a < numAttachments; a += stride)
		{
			const PxgFEMRigidAttachment att = rawAttachments[activeAttachments[a]];
			const PxU32 elemId = att.index1;
			const PxU32 slot = PxGetClothId(elemId);
			const PxU32 elemIdx = PxGetClothElementIndex(elemId);
			if (slot >= clothSlots)
				continue;
			const PxU32 actIdx = slotToActive[slot];
			if (actIdx >= nbActiveCloths)
				continue;
			const SurfaceTable& table = tables[actIdx];
			if (!table.coupleHeads)
				continue;
			const PxgFEMCloth& cloth = cloths[slot];
			const PxNodeIndex& node = reinterpret_cast<const PxNodeIndex&>(att.index0);

			PxU32 rb = 0u;
			if (node.isArticulation())
			{
				if (!iter.useFeatherstoneCoupling || !iter.artiCoreDesc || !iter.artiLinkBase)
				{
					atomicAdd(table.diagnostics + 3, 1u);
					continue;
				}
				const PxU32 artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[node.index()].articulationRemapId;
				const PxU32 base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
				if (base == 0xFFFFFFFFu)
				{
					atomicAdd(table.diagnostics + 3, 1u);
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
				atomicAdd(table.diagnostics + 3, 1u);
				continue;
			}

			PxU32 arity = 0u;
			PxU32 verts[3] = { 0u, 0u, 0u };
			PxVec3 wts(0.f);
			if (PxGetIsVertexType(att.baryOrType1))
			{
				if (elemIdx >= cloth.mNbVerts)
				{
					atomicAdd(table.diagnostics + 3, 1u);
					continue;
				}
				arity = 1u;
				verts[0] = elemIdx;
				wts = PxVec3(1.f, 0.f, 0.f);
			}
			else
			{
				if (elemIdx >= cloth.mNbTriangles)
				{
					atomicAdd(table.diagnostics + 3, 1u);
					continue;
				}
				const uint4 tri = cloth.mTriangleVertexIndices[elemIdx];
				if (PxMax(tri.x, PxMax(tri.y, tri.z)) >= cloth.mNbVerts)
				{
					atomicAdd(table.diagnostics + 3, 1u);
					continue;
				}
				arity = 3u;
				verts[0] = tri.x; verts[1] = tri.y; verts[2] = tri.z;
				wts = PxVec3(att.baryOrType1.x, att.baryOrType1.y, att.baryOrType1.z);
			}

			PxReal femMob = 0.f;
			PxVec3 femStart(0.f);
			for (PxU32 k = 0u; k < arity; ++k)
			{
				femMob += wts[k] * wts[k] * table.state[verts[k]].invMass;
				femStart += table.state[verts[k]].start * wts[k];
			}

			bool isDyn = false;
			PxReal rigidMob = 0.f;
			PxVec3 startAnchor = att.localPose0;
			if (rb != 0u)
			{
				const AvbdGpuBodyCold& bc = iter.bodiesCold[rb];
				const AvbdGpuLivePose lp = iter.livePoses[rb];
				startAnchor = bc.startPose.p + bc.startPose.q.rotate(att.localPose0);
				if (bc.isDynamic)
				{
					isDyn = true;
					const PxVec3 rArm = lp.q.rotate(att.localPose0);
					const PxReal maxInvI = PxMax(bc.invInertia.x, PxMax(bc.invInertia.y, bc.invInertia.z));
					rigidMob = bc.invMass + rArm.magnitudeSquared() * maxInvI;
				}
			}

			const PxReal wTot = femMob + rigidMob;
			if (!(wTot > 1.e-12f))
				continue;

			const PxU32 rIdx = atomicAdd(&iter.softCouplingCounters->numRows, 1u);
			if (rIdx >= iter.softCouplingCapacity)
			{
				atomicOr(&iter.softCouplingCounters->overflow, 1u);
				if (iter.overflowReport)
					atomicOr(const_cast<PxU32*>(iter.overflowReport), 2u);
				continue;
			}

			AvbdGpuCouplingRow cRow = {};
			cRow.localAnchor = att.localPose0;
			cRow.startAnchor = startAnchor;
			cRow.body = rb;
			cRow.rho = PxMin(8.f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
			cRow.dual = PxVec3(0.f);
			cRow.flags = eAVBD_COUPLE_ACTIVE | (isDyn ? eAVBD_COUPLE_DYNAMIC_RB : 0u);
			cRow.femPoint = femStart;
			cRow.actorSlot = slot;
			cRow.femStartPoint = femStart;
			cRow.arity = arity;
			for (PxU32 k = 0u; k < 4u; ++k)
			{
				cRow.nodes[k] = (k < arity) ? verts[k] : 0u;
				cRow.weights[k] = (k < arity) ? wts[k] : 0.f;
				cRow.next[k] = PX_MAX_U32;
			}
			cRow.rigidMobility = rigidMob;
			cRow.femMobility = femMob;
			cRow.srcRowIdx = a;

			iter.softCouplingRows[rIdx] = cRow;
			for (PxU32 k = 0u; k < arity; ++k)
				iter.softCouplingRows[rIdx].next[k] = atomicExch(table.coupleHeads + verts[k], (rIdx << 2) | k);
			if (isDyn)
			{
				atomicAdd(&iter.softCouplingCounts[rb], 1u);
				if (table.dynamicCount)
					atomicAdd(table.dynamicCount, 1u);
			}
			else if (table.dynamicCount && rb != 0u)
			{
				// Kinematic rigid attachment also runs in the unified outer loop.
				atomicAdd(table.dynamicCount, 1u);
			}
			else if (table.femAttachCount)
			{
				// Static world attachment forces coupled unified mode so coupleHeads is evaluated.
				atomicAdd(table.femAttachCount, 1u);
			}
		}
	}
}

// Scene-wide single-pass compiler for all FEM-FEM bilateral attachments (cloth-cloth,
// volume-volume, cloth-volume) and unilateral contacts (volume-volume, volume self-collision,
// cloth-volume), emitting shared AvbdGpuFemAttachRow entries linked symmetrically into both endpoints.
extern "C" __global__ __launch_bounds__(128, 4) void avbdGpuCompileFemFemAttachLaunch(
	PxgSolverSharedDesc<IterativeSolveDataAvbd>* PX_RESTRICT shared,
	const PxgFEMCloth* cloths, PxU32 numCloths,
	const SurfaceTable* clothTables, const PxU32* clothSlotToActive, PxU32 nbActiveCloths,
	const PxgSoftBody* softBodies, const AvbdGlobalVolumePool* PX_RESTRICT volPoolPtr,
	const PxgFEMFEMAttachment* ccAtt, const PxU32* ccActive, PxU32 nbCC,
	const PxgFEMFEMAttachment* vvAtt, const PxU32* vvActive, PxU32 nbVV,
	const PxgFEMFEMAttachment* cvAtt, const PxU32* cvActive, PxU32 nbCV,
	const AvbdFemContactNp* PX_RESTRICT femNpPtr)
{
	const AvbdGlobalVolumePool volPool = volPoolPtr ? *volPoolPtr : AvbdGlobalVolumePool{};
	const AvbdFemContactNp femNp = femNpPtr ? *femNpPtr : AvbdFemContactNp{};
	IterativeSolveDataAvbd& iter = shared->iterativeData;
	if (!iter.softFemAttachRows || !iter.softCouplingCounters)
		return;
	const PxReal dt = shared->dt;
	const PxReal invDt2 = (dt > 0.f) ? (1.f / (dt * dt)) : 0.f;
	const PxU32 tid = blockIdx.x * blockDim.x + threadIdx.x;
	const PxU32 stride = gridDim.x * blockDim.x;

	auto decodeCloth = [&](PxU32 elemId, const float4& bary,
		PxU32& outSlot, PxU32& outAct, PxU32& outArity, PxU32 nodes[4], PxReal wts[4], PxVec3& outP, PxReal& outW) -> bool
	{
		outSlot = PxGetClothId(elemId);
		const PxU32 eIdx = PxGetClothElementIndex(elemId);
		if (!cloths || !clothSlotToActive || !clothTables || outSlot >= numCloths)
			return false;
		outAct = clothSlotToActive[outSlot];
		if (outAct >= nbActiveCloths)
			return false;
		const PxgFEMCloth& c = cloths[outSlot];
		outP = PxVec3(0.f);
		outW = 0.f;
		if (PxGetIsVertexType(bary))
		{
			if (eIdx >= c.mNbVerts) return false;
			outArity = 1u;
			nodes[0] = eIdx; wts[0] = 1.f;
			nodes[1] = nodes[2] = nodes[3] = 0u; wts[1] = wts[2] = wts[3] = 0.f;
			const float4 p = c.mPosition_InvMass[eIdx];
			outP = PxVec3(p.x, p.y, p.z);
			outW = p.w;
			return true;
		}
		if (eIdx >= c.mNbTriangles) return false;
		const uint4 tri = c.mTriangleVertexIndices[eIdx];
		if (PxMax(tri.x, PxMax(tri.y, tri.z)) >= c.mNbVerts) return false;
		outArity = 3u;
		nodes[0] = tri.x; nodes[1] = tri.y; nodes[2] = tri.z; nodes[3] = 0u;
		wts[0] = bary.x; wts[1] = bary.y; wts[2] = bary.z; wts[3] = 0.f;
		for (PxU32 k = 0u; k < 3u; ++k)
		{
			const float4 p = c.mPosition_InvMass[nodes[k]];
			outP += PxVec3(p.x, p.y, p.z) * wts[k];
			outW += wts[k] * wts[k] * p.w;
		}
		return true;
	};

	auto decodeVolume = [&](PxU32 elemId, const float4& bary,
		PxU32& outSlot, PxU32& outArity, PxU32 nodes[4], PxReal wts[4], PxVec3& outP, PxReal& outW) -> bool
	{
		outSlot = PxGetSoftBodyId(elemId);
		const PxU32 eIdx = PxGetSoftBodyElementIndex(elemId);
		if (!softBodies || !volPool.slotToActive || outSlot >= volPool.numSoftBodySlots)
			return false;
		const PxU32 actIdx = volPool.slotToActive[outSlot];
		if (actIdx >= volPool.nbActiveActors)
			return false;
		const AvbdVolumeActorDesc& act = volPool.actors[actIdx];
		const PxgSoftBody& sb = softBodies[outSlot];
		outP = PxVec3(0.f);
		outW = 0.f;
		if (PxGetIsVertexType(bary))
		{
			if (eIdx >= act.vertexCount) return false;
			const PxU32 gv = act.vertexBase + eIdx;
			outArity = 1u;
			nodes[0] = gv; wts[0] = 1.f;
			nodes[1] = nodes[2] = nodes[3] = 0u; wts[1] = wts[2] = wts[3] = 0.f;
			outP = volPool.posCurr[gv];
			outW = volPool.invMass[gv];
			return true;
		}
		if (eIdx >= act.tetCount) return false;
		const uint4 tet = sb.mSimTetIndices[eIdx];
		if (PxMax(PxMax(tet.x, tet.y), PxMax(tet.z, tet.w)) >= act.vertexCount) return false;
		const PxU32 rawNodes[4] = { act.vertexBase + tet.x, act.vertexBase + tet.y, act.vertexBase + tet.z, act.vertexBase + tet.w };
		const PxReal rawW[4] = { bary.x, bary.y, bary.z, bary.w };
		outArity = 0u;
		for (PxU32 k = 0u; k < 4u; ++k)
		{
			if (PxAbs(rawW[k]) > 1.e-6f)
			{
				nodes[outArity] = rawNodes[k];
				wts[outArity] = rawW[k];
				outP += volPool.posCurr[rawNodes[k]] * rawW[k];
				outW += rawW[k] * rawW[k] * volPool.invMass[rawNodes[k]];
				++outArity;
			}
		}
		for (PxU32 k = outArity; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.f; }
		return outArity > 0u;
	};

	auto emitFemRow = [&](bool vol0, bool vol1, PxU32 slot0, PxU32 actCloth0, PxU32 ar0, const PxU32 n0[4], const PxReal w0[4], const PxVec3& p0, PxReal invW0,
		PxU32 slot1, PxU32 actCloth1, PxU32 ar1, const PxU32 n1[4], const PxReal w1[4], const PxVec3& p1, PxReal invW1)
	{
		const PxReal wTot = invW0 + invW1;
		if (!(wTot > 1.e-12f))
			return;
		const PxU32 fIdx = atomicAdd(&iter.softCouplingCounters->numFemAttachRows, 1u);
		if (fIdx >= iter.softFemAttachCapacity)
		{
			atomicOr(&iter.softCouplingCounters->overflow, 1u);
			if (iter.overflowReport)
				atomicOr(const_cast<PxU32*>(iter.overflowReport), 4u);
			return;
		}
		AvbdGpuFemAttachRow row = {};
		row.dual = PxVec3(0.f);
		row.rho = PxMin(16.f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
		row.p0 = p0;
		row.actor0 = slot0;
		row.p1 = p1;
		row.actor1 = slot1;
		row.arity0 = ar0;
		row.arity1 = ar1;
		row.flags = eAVBD_FEM_ATT_ACTIVE | (vol0 ? eAVBD_FEM_ATT_VOL0 : 0u) | (vol1 ? eAVBD_FEM_ATT_VOL1 : 0u);
		row.invW = wTot;
		for (PxU32 k = 0u; k < 4u; ++k)
		{
			row.nodes0[k] = n0[k]; row.weights0[k] = w0[k]; row.next0[k] = PX_MAX_U32;
			row.nodes1[k] = n1[k]; row.weights1[k] = w1[k]; row.next1[k] = PX_MAX_U32;
		}
		iter.softFemAttachRows[fIdx] = row;

		PxU32* heads0 = vol0 ? volPool.femAttachHeads : clothTables[actCloth0].femAttachHeads;
		PxU32* heads1 = vol1 ? volPool.femAttachHeads : clothTables[actCloth1].femAttachHeads;
		if (heads0)
		{
			for (PxU32 k = 0u; k < ar0; ++k)
				iter.softFemAttachRows[fIdx].next0[k] = atomicExch(heads0 + n0[k], (fIdx << 3) | k);
		}
		if (heads1)
		{
			for (PxU32 k = 0u; k < ar1; ++k)
				iter.softFemAttachRows[fIdx].next1[k] = atomicExch(heads1 + n1[k], (fIdx << 3) | 4u | k);
		}
		if (!vol0 && clothTables[actCloth0].femAttachCount)
			atomicAdd(clothTables[actCloth0].femAttachCount, 1u);
		if (!vol1 && clothTables[actCloth1].femAttachCount)
			atomicAdd(clothTables[actCloth1].femAttachCount, 1u);
	};

	// 1) Cloth-Cloth attachments
	if (ccAtt && ccActive && nbCC > 0u)
	{
		for (PxU32 i = tid; i < nbCC; i += stride)
		{
			const PxgFEMFEMAttachment a = ccAtt[ccActive[i]];
			PxU32 s0 = 0u, ac0 = 0u, ar0 = 0u, n0[4]; PxReal w0[4], invW0 = 0.f; PxVec3 p0;
			PxU32 s1 = 0u, ac1 = 0u, ar1 = 0u, n1[4]; PxReal w1[4], invW1 = 0.f; PxVec3 p1;
			if (decodeCloth(PxU32(a.index0), a.barycentricCoordinates0, s0, ac0, ar0, n0, w0, p0, invW0) &&
				decodeCloth(a.index1, a.barycentricCoordinates1, s1, ac1, ar1, n1, w1, p1, invW1))
			{
				emitFemRow(false, false, s0, ac0, ar0, n0, w0, p0, invW0, s1, ac1, ar1, n1, w1, p1, invW1);
			}
		}
	}

	// 2) Volume-Volume attachments
	if (vvAtt && vvActive && nbVV > 0u)
	{
		for (PxU32 i = tid; i < nbVV; i += stride)
		{
			const PxgFEMFEMAttachment a = vvAtt[vvActive[i]];
			PxU32 s0 = 0u, ar0 = 0u, n0[4]; PxReal w0[4], invW0 = 0.f; PxVec3 p0;
			PxU32 s1 = 0u, ar1 = 0u, n1[4]; PxReal w1[4], invW1 = 0.f; PxVec3 p1;
			if (decodeVolume(PxU32(a.index0), a.barycentricCoordinates0, s0, ar0, n0, w0, p0, invW0) &&
				decodeVolume(a.index1, a.barycentricCoordinates1, s1, ar1, n1, w1, p1, invW1))
			{
				emitFemRow(true, true, s0, 0u, ar0, n0, w0, p0, invW0, s1, 0u, ar1, n1, w1, p1, invW1);
			}
		}
	}

	// 3) Cloth-Volume attachments (index0 = cloth, index1 = softBody)
	if (cvAtt && cvActive && nbCV > 0u)
	{
		for (PxU32 i = tid; i < nbCV; i += stride)
		{
			const PxgFEMFEMAttachment a = cvAtt[cvActive[i]];
			PxU32 s0 = 0u, ac0 = 0u, ar0 = 0u, n0[4]; PxReal w0[4], invW0 = 0.f; PxVec3 p0;
			PxU32 s1 = 0u, ar1 = 0u, n1[4]; PxReal w1[4], invW1 = 0.f; PxVec3 p1;
			if (decodeCloth(PxU32(a.index0), a.barycentricCoordinates0, s0, ac0, ar0, n0, w0, p0, invW0) &&
				decodeVolume(a.index1, a.barycentricCoordinates1, s1, ar1, n1, w1, p1, invW1))
			{
				emitFemRow(false, true, s0, ac0, ar0, n0, w0, p0, invW0, s1, 0u, ar1, n1, w1, p1, invW1);
			}
		}
	}

	auto emitFemContactRow = [&](bool vol0, bool vol1, PxU32 slot0, PxU32 actCloth0, PxU32 ar0, const PxU32 n0[4], const PxReal w0[4],
		const PxVec3& p0Start, const PxVec3& p0Curr, PxReal invW0, PxReal comp0,
		PxU32 slot1, PxU32 actCloth1, PxU32 ar1, const PxU32 n1[4], const PxReal w1[4],
		const PxVec3& p1Start, const PxVec3& p1Curr, PxReal invW1, PxReal comp1,
		const PxVec3& worldN, PxReal gap, PxReal friction, bool isSelf)
	{
		const PxReal wTot = invW0 + invW1;
		if (!(wTot > 1.e-12f) || !PxIsFinite(gap) || !PxIsFinite(friction))
			return;
		const PxReal totalComp = comp0 + comp1;
		const PxReal kEff = (totalComp > 1.e-12f) ? (1.f / totalComp) : (invDt2 / wTot);
		const PxReal rhoInertial = Dy::AVBD_CONTACT_CONDITIONING * invDt2 / wTot;
		const PxReal rhoInit = PxMin(PxMax(4.f * kEff, rhoInertial), AVBD_CONTACT_PENALTY_MAX);
		if (!(rhoInit > 0.f) || !PxIsFinite(rhoInit))
			return;

		const PxU32 fIdx = atomicAdd(&iter.softCouplingCounters->numFemAttachRows, 1u);
		if (fIdx >= iter.softFemAttachCapacity)
		{
			atomicOr(&iter.softCouplingCounters->overflow, 1u);
			if (iter.overflowReport)
				atomicOr(const_cast<PxU32*>(iter.overflowReport), 4u);
			return;
		}
		AvbdGpuFemAttachRow row = {};
		row.dual = PxVec3(0.f);
		row.rho = rhoInit;
		row.p0 = p0Curr;
		row.actor0 = slot0;
		row.p1 = p1Curr;
		row.actor1 = slot1;
		row.normal = worldN;
		row.gap = gap;
		row.p0Start = p0Start;
		row.friction = PxMax(0.f, friction);
		row.p1Start = p1Start;
		row.rhoT = PxMin(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
		row.arity0 = ar0;
		row.arity1 = ar1;
		row.flags = eAVBD_FEM_ATT_ACTIVE | eAVBD_FEM_ATT_CONTACT |
			(vol0 ? eAVBD_FEM_ATT_VOL0 : 0u) | (vol1 ? eAVBD_FEM_ATT_VOL1 : 0u) |
			(isSelf ? eAVBD_FEM_ATT_SELF : 0u);
		row.invW = wTot;
		for (PxU32 k = 0u; k < 4u; ++k)
		{
			row.nodes0[k] = n0[k]; row.weights0[k] = w0[k]; row.next0[k] = PX_MAX_U32;
			row.nodes1[k] = n1[k]; row.weights1[k] = w1[k]; row.next1[k] = PX_MAX_U32;
		}
		iter.softFemAttachRows[fIdx] = row;

		PxU32* heads0 = vol0 ? volPool.femAttachHeads : clothTables[actCloth0].femAttachHeads;
		PxU32* heads1 = vol1 ? volPool.femAttachHeads : clothTables[actCloth1].femAttachHeads;
		if (heads0)
		{
			for (PxU32 k = 0u; k < ar0; ++k)
				iter.softFemAttachRows[fIdx].next0[k] = atomicExch(heads0 + n0[k], (fIdx << 3) | k);
		}
		if (heads1)
		{
			for (PxU32 k = 0u; k < ar1; ++k)
				iter.softFemAttachRows[fIdx].next1[k] = atomicExch(heads1 + n1[k], (fIdx << 3) | 4u | k);
		}
		if (!vol0 && clothTables[actCloth0].femAttachCount)
			atomicAdd(clothTables[actCloth0].femAttachCount, 1u);
		if (!vol1 && clothTables[actCloth1].femAttachCount)
			atomicAdd(clothTables[actCloth1].femAttachCount, 1u);
	};

	auto decodeVolumeContact = [&](PxU32 elemId, const float4& bary,
		PxU32& outSlot, PxU32& outTet, PxU32& outArity, PxU32 nodes[4], PxReal wts[4],
		PxVec3& outPStart, PxVec3& outPCurr, PxReal& outW, PxReal& outComp) -> bool
	{
		outSlot = PxGetSoftBodyId(elemId);
		outTet = PxGetSoftBodyElementIndex(elemId);
		if (!softBodies || !volPool.slotToActive || outSlot >= volPool.numSoftBodySlots ||
			outTet == PX_MAX_NB_DEFORMABLE_VOLUME_TET)
			return false;
		const PxU32 actIdx = volPool.slotToActive[outSlot];
		if (actIdx >= volPool.nbActiveActors)
			return false;
		const AvbdVolumeActorDesc& act = volPool.actors[actIdx];
		if (outTet >= act.tetCount)
			return false;
		const Dy::AvbdNodalVolumeElement& e = volPool.elements[act.tetBase + outTet];
		const PxReal rawW[4] = { bary.x, bary.y, bary.z, bary.w };
		if (!PxIsFinite(rawW[0]) || !PxIsFinite(rawW[1]) || !PxIsFinite(rawW[2]) || !PxIsFinite(rawW[3]))
			return false;
		outArity = 0u;
		PxReal wSum = 0.f;
		for (PxU32 k = 0u; k < 4u; ++k)
		{
			if (PxAbs(rawW[k]) > 1.e-5f)
			{
				nodes[outArity] = e.nodes[k];
				wts[outArity] = rawW[k];
				wSum += rawW[k];
				++outArity;
			}
		}
		if (outArity == 0u || PxAbs(wSum) < 1.e-4f)
			return false;
		const PxReal invSum = 1.f / wSum;
		outPStart = PxVec3(0.f);
		outPCurr = PxVec3(0.f);
		outW = 0.f;
		outComp = 0.f;
		for (PxU32 k = 0u; k < outArity; ++k)
		{
			wts[k] *= invSum;
			const PxU32 gv = nodes[k];
			const PxReal im = volPool.invMass[gv];
			outPStart += volPool.posStart[gv] * wts[k];
			outPCurr += volPool.posCurr[gv] * wts[k];
			outW += wts[k] * wts[k] * im;
			if (im > 0.f)
			{
				const PxReal kEl = volPool.vertStiff ? volPool.vertStiff[gv] : 0.f;
				outComp += (wts[k] * wts[k]) / (kEl + invDt2 / im);
			}
		}
		for (PxU32 k = outArity; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.f; }
		return true;
	};

	// 4) Volume-Volume (and volume self-collision) unilateral contacts
	if (softBodies && volPool.nbActiveActors > 0u && femNp.vvCount && femNp.vvInfo &&
		femNp.vvNormalPen && femNp.vvBary0 && femNp.vvBary1)
	{
		const PxU32 nbVVContacts = PxMin(*femNp.vvCount, femNp.vvCapacity);
		for (PxU32 i = tid; i < nbVVContacts; i += stride)
		{
			const PxgFemFemContactInfo info = femNp.vvInfo[i];
			PxU32 s0 = 0u, t0 = 0u, ar0 = 0u, n0[4]; PxReal w0[4], invW0 = 0.f, comp0 = 0.f; PxVec3 p0S, p0C;
			PxU32 s1 = 0u, t1 = 0u, ar1 = 0u, n1[4]; PxReal w1[4], invW1 = 0.f, comp1 = 0.f; PxVec3 p1S, p1C;
			if (!decodeVolumeContact(PxU32(info.pairInd0), femNp.vvBary0[i], s0, t0, ar0, n0, w0, p0S, p0C, invW0, comp0) ||
				!decodeVolumeContact(PxU32(info.pairInd1), femNp.vvBary1[i], s1, t1, ar1, n1, w1, p1S, p1C, invW1, comp1))
				continue;
			const bool isSelf = (s0 == s1);
			if (isSelf)
			{
				if (t0 == t1) continue;
				bool sharedVert = false;
				for (PxU32 a = 0u; a < ar0 && !sharedVert; ++a)
					for (PxU32 b = 0u; b < ar1; ++b)
						if (n0[a] == n1[b]) { sharedVert = true; break; }
				if (sharedVert) continue;
			}
			const float4 np4 = femNp.vvNormalPen[i];
			PxVec3 worldN(np4.x, np4.y, np4.z);
			if (!worldN.isFinite() || !(worldN.normalize() > 1.e-6f))
				continue;
			const PxgSoftBody& sb0 = softBodies[s0];
			const PxgSoftBody& sb1 = softBodies[s1];
			const PxReal gap = np4.w - (sb0.mRestDistance + sb1.mRestDistance);
			PxReal fric = 0.f;
			if (femNp.volMaterials && femNp.volMaterialCount > 0u)
			{
				const PxU32 m0 = sb0.mMaterialIndices[t0];
				const PxU32 m1 = sb1.mMaterialIndices[t1];
				if (m0 < femNp.volMaterialCount && m1 < femNp.volMaterialCount)
					fric = 0.5f * (femNp.volMaterials[m0].dynamicFriction + femNp.volMaterials[m1].dynamicFriction);
			}
			emitFemContactRow(true, true, s0, 0u, ar0, n0, w0, p0S, p0C, invW0, comp0,
				s1, 0u, ar1, n1, w1, p1S, p1C, invW1, comp1, worldN, gap, fric, isSelf);
		}
	}

	// 5) Cloth-Volume unilateral contacts (pairInd0 = cloth, pairInd1 = softbody)
	if (cloths && clothTables && clothSlotToActive && nbActiveCloths > 0u &&
		softBodies && volPool.nbActiveActors > 0u && femNp.cvCount && femNp.cvInfo &&
		femNp.cvNormalPen && femNp.cvBary0 && femNp.cvBary1)
	{
		const PxU32 nbCVContacts = PxMin(*femNp.cvCount, femNp.cvCapacity);
		for (PxU32 i = tid; i < nbCVContacts; i += stride)
		{
			const PxgFemFemContactInfo info = femNp.cvInfo[i];
			const PxU32 cElem = PxU32(info.pairInd0);
			const PxU32 cSlot = PxGetClothId(cElem);
			const PxU32 cIdx = PxGetClothElementIndex(cElem);
			if (cSlot >= numCloths) continue;
			const PxU32 cAct = clothSlotToActive[cSlot];
			if (cAct >= nbActiveCloths) continue;
			const PxgFEMCloth& cl = cloths[cSlot];
			const SurfaceTable& ct = clothTables[cAct];
			const float4 cBary = femNp.cvBary0[i];
			PxU32 ar0 = 0u, n0[4] = { 0u, 0u, 0u, 0u };
			PxReal w0[4] = { 0.f, 0.f, 0.f, 0.f };
			PxVec3 p0S(0.f), p0C(0.f);
			PxReal invW0 = 0.f, comp0 = 0.f, clothFric = 0.f;
			if (cBary.w != 0.f)
			{
				if (cIdx >= cl.mNbVerts) continue;
				ar0 = 1u; n0[0] = cIdx; w0[0] = 1.f;
				const float4 p = cl.mPosition_InvMass[cIdx];
				p0S = ct.state[cIdx].start;
				p0C = PxVec3(p.x, p.y, p.z);
				invW0 = p.w;
				if (p.w > 0.f)
				{
					const PxReal kEl = ct.vertStiff ? ct.vertStiff[cIdx] : 0.f;
					comp0 = 1.f / (kEl + invDt2 / p.w);
				}
				clothFric = cl.mDynamicFrictions ? cl.mDynamicFrictions[cIdx] : 0.f;
			}
			else
			{
				if (cIdx >= cl.mNbTriangles) continue;
				const uint4 tri = cl.mTriangleVertexIndices[cIdx];
				if (PxMax(tri.x, PxMax(tri.y, tri.z)) >= cl.mNbVerts) continue;
				const PxReal rawC[3] = { cBary.x, cBary.y, cBary.z };
				PxReal wSum = 0.f;
				const PxU32 tIds[3] = { tri.x, tri.y, tri.z };
				for (PxU32 k = 0u; k < 3u; ++k)
				{
					if (PxAbs(rawC[k]) > 1.e-5f)
					{
						n0[ar0] = tIds[k]; w0[ar0] = rawC[k]; wSum += rawC[k]; ++ar0;
					}
				}
				if (ar0 == 0u || PxAbs(wSum) < 1.e-4f) continue;
				const PxReal invSum = 1.f / wSum;
				for (PxU32 k = 0u; k < ar0; ++k)
				{
					w0[k] *= invSum;
					const PxU32 v = n0[k];
					const float4 p = cl.mPosition_InvMass[v];
					p0S += ct.state[v].start * w0[k];
					p0C += PxVec3(p.x, p.y, p.z) * w0[k];
					invW0 += w0[k] * w0[k] * p.w;
					if (p.w > 0.f)
					{
						const PxReal kEl = ct.vertStiff ? ct.vertStiff[v] : 0.f;
						comp0 += (w0[k] * w0[k]) / (kEl + invDt2 / p.w);
					}
				}
				if (femNp.clothMaterials && femNp.clothMaterialCount > 0u && cl.mMaterialIndices)
				{
					const PxU32 cm = cl.mMaterialIndices[cIdx];
					if (cm < femNp.clothMaterialCount)
						clothFric = femNp.clothMaterials[cm].dynamicFriction;
				}
			}

			PxU32 s1 = 0u, t1 = 0u, ar1 = 0u, n1[4]; PxReal w1[4], invW1 = 0.f, comp1 = 0.f; PxVec3 p1S, p1C;
			if (!decodeVolumeContact(PxU32(info.pairInd1), femNp.cvBary1[i], s1, t1, ar1, n1, w1, p1S, p1C, invW1, comp1))
				continue;
			const float4 np4 = femNp.cvNormalPen[i];
			PxVec3 worldN(-np4.x, -np4.y, -np4.z);
			if (!worldN.isFinite() || !(worldN.normalize() > 1.e-6f))
				continue;
			const PxgSoftBody& sb1 = softBodies[s1];
			const PxReal gap = np4.w - (cl.mRestDistance + sb1.mRestDistance);
			PxReal volFric = 0.f;
			if (femNp.volMaterials && femNp.volMaterialCount > 0u)
			{
				const PxU32 vm = sb1.mMaterialIndices[t1];
				if (vm < femNp.volMaterialCount)
					volFric = femNp.volMaterials[vm].dynamicFriction;
			}
			emitFemContactRow(false, true, cSlot, cAct, ar0, n0, w0, p0S, p0C, invW0, comp0,
				s1, 0u, ar1, n1, w1, p1S, p1C, invW1, comp1, worldN, gap, 0.5f * (clothFric + volFric), false);
		}
	}
}

// Broad phase and primitive NP must cover the same possible endpoint. The
// contact distance is a search radius only; the NP witness keeps its rest gap.
extern "C" __global__ void writeSurfaceQueryDistance(const PxgFEMCloth* cloths, const PxU32* ids,
	const PxU32* elements, const float* travel, float* distances, PxU32 n)
{
	const PxU32 i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
	{
		const PxU32 slot = ids[i];
		distances[elements[slot]] = cloths[slot].mOriginalContactOffset + travel[slot];
	}
}

#endif // PXG_AVBD_SURFACE_ROWS_CUH
