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

#ifndef PXG_AVBD_VOLUME_COOK_H
#define PXG_AVBD_VOLUME_COOK_H

#include "avbd/AvbdVolumeTable.h"
#include "GuTetrahedronMesh.h"
#include "foundation/PxArray.h"
#include "foundation/PxBitUtils.h"

namespace physx
{
// One-time vertex-coloring + vertex-to-tet CSR cook for GPU 3x3 AVBD softbodies.
// Two vertices share a conflict edge iff they belong to a common tetrahedron.
// Regular 3D voxelized tet grids typically need only 5..10 vertex colors (never
// overflowing the old 32-tet-color limit) with no valence cap.
struct AvbdVolumeCook
{
	PxArray<Dy::AvbdNodalVolumeElement> elements;
	PxArray<PxU32> vertexTetOffsets;
	PxArray<PxU32> vertexTetRefs;
	PxArray<PxU32> vertexOrder;
	PxArray<PxU32> vertexColorEnds;
	PxU32 nbColors;

	AvbdVolumeCook() : nbColors(0u) {}

	bool build(const PxTetrahedronMesh& mesh, const Gu::DeformableVolumeAuxData& aux)
	{
		elements.clear();
		vertexTetOffsets.clear();
		vertexTetRefs.clear();
		vertexOrder.clear();
		vertexColorEnds.clear();
		nbColors = 0u;

		const PxU32 n = mesh.getNbVertices();
		const PxU32 rows = mesh.getNbTetrahedrons();
		if (!n || !rows || rows > (PX_MAX_U32 / 4u) || !aux.mGridModelTetraRestPoses)
			return false;

		const void* indices = mesh.getTetrahedrons();
		const bool small = mesh.getTetrahedronMeshFlags().isSet(PxTetrahedronMeshFlag::e16_BIT_INDICES);
		PxArray<PxU32> degree;
		degree.resize(n, 0u);
		elements.resize(rows);

		for (PxU32 k = 0u; k < rows; ++k)
		{
			Dy::AvbdNodalVolumeElement& e = elements[k];
			const PxMat33& inverse = aux.mGridModelTetraRestPoses[k];
			for (PxU32 j = 0u; j < 3u; ++j)
				e.shape[j + 1u] = Dy::AvbdNodalVec3(inverse[0][j], inverse[1][j], inverse[2][j]);
			e.shape[0] = -e.shape[1] - e.shape[2] - e.shape[3];
			e.inverseDet = e.shape[1].dot(e.shape[2].cross(e.shape[3]));
			if (!PxIsFinite(e.inverseDet) || e.inverseDet == Dy::AvbdNodalReal(0))
				return false;
			e.volume = Dy::AvbdNodalReal(1) / (Dy::AvbdNodalReal(6) * PxAbs(e.inverseDet));
			for (PxU32 j = 0u; j < 4u; ++j)
			{
				const PxU32 i = small
					? PxU32(static_cast<const PxU16*>(indices)[4u * k + j])
					: static_cast<const PxU32*>(indices)[4u * k + j];
				if (i >= n)
					return false;
				for (PxU32 l = 0u; l < j; ++l)
					if (e.nodes[l] == i)
						return false;
				e.nodes[j] = i;
				++degree[i];
			}
		}

		// Build vertex-to-tet CSR: vertexTetRefs stores (tetIdx << 2) | corner.
		vertexTetOffsets.resize(n + 1u, 0u);
		for (PxU32 i = 0u; i < n; ++i)
			vertexTetOffsets[i + 1u] = vertexTetOffsets[i] + degree[i];

		PxArray<PxU32> cursor;
		cursor.resize(n);
		for (PxU32 i = 0u; i < n; ++i)
			cursor[i] = vertexTetOffsets[i];

		vertexTetRefs.resize(4u * rows);
		for (PxU32 k = 0u; k < rows; ++k)
		{
			const Dy::AvbdNodalVolumeElement& e = elements[k];
			for (PxU32 j = 0u; j < 4u; ++j)
			{
				const PxU32 v = e.nodes[j];
				vertexTetRefs[cursor[v]++] = (k << 2) | j;
			}
		}

		// Greedy vertex coloring (64-bit fast mask + unbounded fallback stamp array).
		PxArray<PxU32> vColor;
		vColor.resize(n, PX_MAX_U32);
		PxArray<PxU32> colorSizes;
		PxArray<PxU32> highStamp;
		PxU32 stampToken = 1u;
		PxU32 maxColors = 0u;

		for (PxU32 v = 0u; v < n; ++v)
		{
			PxU64 usedMask = 0ull;
			bool anyHigh = false;
			const PxU32 tBegin = vertexTetOffsets[v];
			const PxU32 tEnd = vertexTetOffsets[v + 1u];
			for (PxU32 tIdx = tBegin; tIdx < tEnd; ++tIdx)
			{
				const PxU32 tet = vertexTetRefs[tIdx] >> 2;
				const Dy::AvbdNodalVolumeElement& e = elements[tet];
				for (PxU32 j = 0u; j < 4u; ++j)
				{
					const PxU32 u = e.nodes[j];
					if (u == v)
						continue;
					const PxU32 cu = vColor[u];
					if (cu == PX_MAX_U32)
						continue;
					if (cu < 64u)
						usedMask |= (1ull << cu);
					else
					{
						if (cu >= highStamp.size())
							highStamp.resize(cu + 16u, 0u);
						highStamp[cu] = stampToken;
						anyHigh = true;
					}
				}
			}

			PxU32 c = 0u;
			if (~usedMask != 0ull)
			{
				const PxU64 freeMask = ~usedMask;
				const PxU32 lo = PxU32(freeMask & 0xFFFFFFFFull);
				if (lo != 0u)
					c = PxLowestSetBit(lo);
				else
					c = 32u + PxLowestSetBit(PxU32(freeMask >> 32));
			}
			else
			{
				c = 64u;
				while (c < highStamp.size() && highStamp[c] == stampToken)
					++c;
			}
			if (anyHigh)
				++stampToken;

			vColor[v] = c;
			if (c >= colorSizes.size())
				colorSizes.resize(c + 1u, 0u);
			++colorSizes[c];
			if (c + 1u > maxColors)
				maxColors = c + 1u;
		}

		nbColors = maxColors;
		vertexColorEnds.resize(maxColors + 1u, 0u);
		PxArray<PxU32> writePos;
		writePos.resize(maxColors, 0u);
		for (PxU32 c = 0u; c < maxColors; ++c)
		{
			vertexColorEnds[c + 1u] = vertexColorEnds[c] + colorSizes[c];
			writePos[c] = vertexColorEnds[c];
		}

		vertexOrder.resize(n);
		for (PxU32 v = 0u; v < n; ++v)
			vertexOrder[writePos[vColor[v]]++] = v;

		return nbColors > 0u;
	}
};
}

#endif // PXG_AVBD_VOLUME_COOK_H
