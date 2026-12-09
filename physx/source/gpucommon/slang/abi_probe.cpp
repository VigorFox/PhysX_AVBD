// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Prints the host layout of the gpucommon device structs.
// tools/pxg_slang_abi_check.py compares this against Slang reflection JSON.

#include "PxgCopyDesc.h"
#include "PxgRadixSortDesc.h"
#include "PxDeformableSkinning.h"
#include "common/PxCoreUtilityTypes.h"
#include "foundation/PxVec3.h"

#include <cstddef>
#include <cstdio>

using namespace physx;

using PxgVec3 = PxVec3;
using PxgVec3BoundedData = PxTypedBoundedData<PxVec3>;
using PxTriangleMeshEmbeddingInfo = physx::PxTriangleMeshEmbeddingInfo;
using PxTetrahedronMeshEmbeddingInfo = physx::PxTetrahedronMeshEmbeddingInfo;

#define PXG_STRUCT(S) std::printf("struct %s %zu %zu\n", #S, sizeof(S), alignof(S))
#define PXG_FIELD(S, F) \
	std::printf("field %s %s %zu %zu\n", #S, #F, offsetof(S, F), sizeof(((S*)0)->F))

int main()
{
	PXG_STRUCT(PxgVec3);
	PXG_FIELD(PxgVec3, x);
	PXG_FIELD(PxgVec3, y);
	PXG_FIELD(PxgVec3, z);

	PXG_STRUCT(PxgVec3BoundedData);
	PXG_FIELD(PxgVec3BoundedData, data);
	PXG_FIELD(PxgVec3BoundedData, stride);
	PXG_FIELD(PxgVec3BoundedData, count);

	PXG_STRUCT(PxgCopyDesc);
	PXG_FIELD(PxgCopyDesc, dest);
	PXG_FIELD(PxgCopyDesc, source);
	PXG_FIELD(PxgCopyDesc, bytes);
	PXG_FIELD(PxgCopyDesc, pad);

	PXG_STRUCT(PxgRadixSortDesc);
	PXG_FIELD(PxgRadixSortDesc, inputKeys);
	PXG_FIELD(PxgRadixSortDesc, inputRanks);
	PXG_FIELD(PxgRadixSortDesc, outputKeys);
	PXG_FIELD(PxgRadixSortDesc, outputRanks);
	PXG_FIELD(PxgRadixSortDesc, radixBlockCounts);
	PXG_FIELD(PxgRadixSortDesc, count);

	PXG_STRUCT(PxgRadixSortBlockDesc);
	PXG_FIELD(PxgRadixSortBlockDesc, inputKeys);
	PXG_FIELD(PxgRadixSortBlockDesc, inputRanks);
	PXG_FIELD(PxgRadixSortBlockDesc, outputKeys);
	PXG_FIELD(PxgRadixSortBlockDesc, outputRanks);
	PXG_FIELD(PxgRadixSortBlockDesc, radixBlockCounts);
	PXG_FIELD(PxgRadixSortBlockDesc, count);
	PXG_FIELD(PxgRadixSortBlockDesc, numKeys);

	PXG_STRUCT(PxTriangleMeshEmbeddingInfo);
	PXG_FIELD(PxTriangleMeshEmbeddingInfo, uv);
	PXG_FIELD(PxTriangleMeshEmbeddingInfo, offsetAlongInterpolatedNormal);
	PXG_FIELD(PxTriangleMeshEmbeddingInfo, guideTriangleId);

	PXG_STRUCT(PxTetrahedronMeshEmbeddingInfo);
	PXG_FIELD(PxTetrahedronMeshEmbeddingInfo, uvw);
	PXG_FIELD(PxTetrahedronMeshEmbeddingInfo, guideTetrahedronId);

	PXG_STRUCT(PxTrimeshSkinningGpuData);
	PXG_FIELD(PxTrimeshSkinningGpuData, guideVerticesD);
	PXG_FIELD(PxTrimeshSkinningGpuData, guideNormalsD);
	PXG_FIELD(PxTrimeshSkinningGpuData, guideTrianglesD);
	PXG_FIELD(PxTrimeshSkinningGpuData, skinningInfoPerVertexD);
	PXG_FIELD(PxTrimeshSkinningGpuData, skinnedVerticesD);
	PXG_FIELD(PxTrimeshSkinningGpuData, halfSurfaceThickness);
	PXG_FIELD(PxTrimeshSkinningGpuData, nbGuideTriangles);

	PXG_STRUCT(PxTetmeshSkinningGpuData);
	PXG_FIELD(PxTetmeshSkinningGpuData, guideVerticesD);
	PXG_FIELD(PxTetmeshSkinningGpuData, guideTetrahedraD);
	PXG_FIELD(PxTetmeshSkinningGpuData, skinningInfoPerVertexD);
	PXG_FIELD(PxTetmeshSkinningGpuData, skinnedVerticesD);

	return 0;
}
