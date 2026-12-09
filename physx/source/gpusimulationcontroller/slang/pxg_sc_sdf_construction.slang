// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/SDFConstruction.cu
// (18 entry points).
//
// Portability notes:
//   * `__shared__` reduction scratch becomes file-scope `groupshared`.
//   * `__threadfence()` becomes `DeviceMemoryBarrier()`.
//   * `volatile PxgPackedNodeHalf*` is dropped; the reference only uses it to
//     force re-loads, which the explicit device barrier covers.
//   * `buildHierarchy` / `queryBVH` are templates over a functor in the
//     reference; Slang has no functor templates, so each traversal is a
//     concrete function.

#include "pxg_sc_bvh.slang"

PxgVec3 pxgScGetCenter(uint index, float4* itemLowers, float4* itemUppers)
{
    const PxgVec3 lower = pxgLoad3(itemLowers[index]);
    const PxgVec3 upper = pxgLoad3(itemUppers[index]);
    return 0.5f * (lower + upper);
}

// ---------------------------------------------------------------------------
// Morton codes.

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhCalculateMortonCodes(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float4* itemLowers, float4* itemUppers, int* itemPriorities, int n, PxgVec3* gridLower,
    PxgVec3* gridInvEdges, int* indices, int* keys)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index < n)
    {
        const PxgVec3 center = pxgScGetCenter(uint(index), itemLowers, itemUppers);

        const PxgVec3 local = pxgMul(center - gridLower[0], gridInvEdges[0]);

        int key;
        if (itemPriorities != 0)
        {
            key = int(pxgMorton3(local.x, local.y, local.z, 512));
            key |= int((~uint(itemPriorities[index])) << 27);
        }
        else
        {
            key = int(pxgMorton3(local.x, local.y, local.z, 1024));
        }

        indices[index] = index;
        keys[index] = key;
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhCalculateKeyDeltas(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    int* keys, float* deltas, int n)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index + 1 < n)
    {
        const int a = keys[index];
        const int b = keys[index + 1];

        const int x = a ^ b;

        deltas[index] = float(x);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhCalculateKeyDeltasSquaredDistance(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    int* keys, float* deltas, int n, float4* itemLowers, float4* itemUppers)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index + 1 < n)
    {
        const PxgVec3 centerA = pxgScGetCenter(uint(index), itemLowers, itemUppers);
        const PxgVec3 centerB = pxgScGetCenter(uint(index + 1), itemLowers, itemUppers);
        deltas[index] = pxgMagnitudeSquared(centerA - centerB);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhBuildLeaves(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float4* itemLowers, float4* itemUppers, int n, int* indices, int* rangeLefts, int* rangeRights,
    PxgPackedNodeHalf* lowers, PxgPackedNodeHalf* uppers)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index < n)
    {
        const int item = indices[index];

        const PxgVec3 lower = pxgLoad3(itemLowers[item]);
        const float4 upper = itemUppers[item];

        lowers[index] = pxgMakeNode(lower, item, true);
        uppers[index] = pxgMakeNodeW(pxgLoad3(upper), upper.w);

        rangeLefts[index] = index;
        rangeRights[index] = index;
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhComputeTriangleBounds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 threadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* vertices, uint* triangleIndices, uint numTriangles, float4* itemLowers, float4* itemUppers,
    float margin)
{
    const int index = int(blockDimX * groupId.x + threadId.x);

    if (index < int(numTriangles))
    {
        const PxgVec3 a = vertices[triangleIndices[3 * index + 0]];
        const PxgVec3 b = vertices[triangleIndices[3 * index + 1]];
        const PxgVec3 c = vertices[triangleIndices[3 * index + 2]];

        PxgBounds3 bounds;
        bounds.minimum = a;
        bounds.maximum = a;
        bounds.minimum = pxgMinimum(bounds.minimum, pxgMinimum(b, c));
        bounds.maximum = pxgMaximum(bounds.maximum, pxgMaximum(b, c));
        bounds.minimum = bounds.minimum - pxgVec3(margin, margin, margin);
        bounds.maximum = bounds.maximum + pxgVec3(margin, margin, margin);

        itemLowers[index] = float4(bounds.minimum.x, bounds.minimum.y, bounds.minimum.z, 0.0f);
        itemUppers[index] = float4(bounds.maximum.x, bounds.maximum.y, bounds.maximum.z, 0.0f);
    }
}
#endif

// ---------------------------------------------------------------------------
// buildHierarchy (bvh.cuh) -?two concrete instantiations.

void pxgScBuildHierarchy(int n, int* root, uint* maxTreeDepth, float* deltas, int* numChildren,
    int* rangeLefts, int* rangeRights, PxgPackedNodeHalf* lowers, PxgPackedNodeHalf* uppers,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    int index = int(blockDimX * bidX + tidX);

    uint maxDepth = 0u;

    if (index < n)
    {
        const int internalOffset = n;

        while (true)
        {
            const int left = rangeLefts[index];
            const int right = rangeRights[index];

            if (left == 0 && right == n - 1)
            {
                *root = index;
                *maxTreeDepth = maxDepth;
                break;
            }

            int childCount = 0;

            int parent;

            if (left == 0 || (right != n - 1 && deltas[right] < deltas[left - 1]))
            {
                parent = right + internalOffset;

                lowers[parent].packed = (lowers[parent].packed & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK);
                rangeLefts[parent] = left;

                InterlockedAdd(numChildren[parent], 1, childCount);
            }
            else
            {
                parent = left + internalOffset - 1;

                uppers[parent].packed = (uppers[parent].packed & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK);
                rangeRights[parent] = right;

                InterlockedAdd(numChildren[parent], 1, childCount);
            }

            DeviceMemoryBarrier();

            if (childCount == 1)
            {
                ++maxDepth;

                const int leftChild = int(pxgNodeChild(lowers[parent]));
                const int rightChild = int(pxgNodeChild(uppers[parent]));

                const PxgPackedNodeHalf lowerLeft = lowers[leftChild];
                const PxgVec3 leftLower = pxgNodeXYZ(lowerLeft);
                const PxgVec3 leftUpper = pxgNodeXYZ(uppers[leftChild]);

                const PxgPackedNodeHalf lowerRight = lowers[rightChild];
                const PxgVec3 rightLower = pxgNodeXYZ(lowerRight);
                const PxgVec3 rightUpper = pxgNodeXYZ(uppers[rightChild]);

                const PxgVec3 lower = pxgMinimum(leftLower, rightLower);
                const PxgVec3 upper = pxgMaximum(leftUpper, rightUpper);

                pxgMakeNode(lowers[parent], lower, leftChild, false);
                pxgMakeNode(uppers[parent], upper, rightChild, false);

                index = parent;
            }
            else
            {
                break;
            }
        }
    }
}

void pxgScBuildHierarchyAndWindingClusters(int n, int* root, uint* maxTreeDepth, float* deltas,
    int* numChildren, int* rangeLefts, int* rangeRights, PxgPackedNodeHalf* lowers,
    PxgPackedNodeHalf* uppers, PxgWindingClusterApproximation* clusters, PxgVec3* vertices, uint* indices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    int index = int(blockDimX * bidX + tidX);

    uint maxDepth = 0u;

    if (index < n)
    {
        const int internalOffset = n;

        while (true)
        {
            const int left = rangeLefts[index];
            const int right = rangeRights[index];

            if (left == 0 && right == n - 1)
            {
                *root = index;
                *maxTreeDepth = maxDepth;
                break;
            }

            int childCount = 0;

            int parent;

            if (left == 0 || (right != n - 1 && deltas[right] < deltas[left - 1]))
            {
                parent = right + internalOffset;

                lowers[parent].packed = (lowers[parent].packed & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK);
                rangeLefts[parent] = left;

                InterlockedAdd(numChildren[parent], 1, childCount);
            }
            else
            {
                parent = left + internalOffset - 1;

                uppers[parent].packed = (uppers[parent].packed & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK);
                rangeRights[parent] = right;

                InterlockedAdd(numChildren[parent], 1, childCount);
            }

            DeviceMemoryBarrier();

            if (childCount == 1)
            {
                ++maxDepth;

                const int leftChild = int(pxgNodeChild(lowers[parent]));
                const int rightChild = int(pxgNodeChild(uppers[parent]));

                const PxgPackedNodeHalf lowerLeft = lowers[leftChild];
                const PxgVec3 leftLower = pxgNodeXYZ(lowerLeft);
                const PxgVec3 leftUpper = pxgNodeXYZ(uppers[leftChild]);

                const PxgPackedNodeHalf lowerRight = lowers[rightChild];
                const PxgVec3 rightLower = pxgNodeXYZ(lowerRight);
                const PxgVec3 rightUpper = pxgNodeXYZ(uppers[rightChild]);

                const PxgVec3 lower = pxgMinimum(leftLower, rightLower);
                const PxgVec3 upper = pxgMaximum(leftUpper, rightUpper);

                pxgMakeNode(lowers[parent], lower, leftChild, false);
                pxgMakeNode(uppers[parent], upper, rightChild, false);

                // WindingClusterBuilder
                const PxgWindingClusterApproximation approxLeft = pxgNodeIsLeaf(lowerLeft)
                    ? pxgCreateWindingClusterApproximation(vertices, &indices[3 * int(pxgNodeChild(lowerLeft))])
                    : clusters[pxgGetClusterIndex(leftChild, uint(n))];
                const PxgWindingClusterApproximation approxRight = pxgNodeIsLeaf(lowerRight)
                    ? pxgCreateWindingClusterApproximation(vertices, &indices[3 * int(pxgNodeChild(lowerRight))])
                    : clusters[pxgGetClusterIndex(rightChild, uint(n))];
                PxgWindingClusterApproximation combined;
                pxgCombineClusters(approxLeft, approxRight, combined);
                clusters[pxgGetClusterIndex(parent, uint(n))] = combined;

                index = parent;
            }
            else
            {
                break;
            }
        }
    }
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhBuildHierarchy(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    int n, int* root, uint* maxTreeDepth, float* deltas, int* numChildren, int* rangeLefts, int* rangeRights,
    PxgPackedNodeHalf* lowers, PxgPackedNodeHalf* uppers)
{
    pxgScBuildHierarchy(n, root, maxTreeDepth, deltas, numChildren, rangeLefts, rangeRights, lowers, uppers,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhBuildHierarchyAndWindingClusters(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    int n, int* root, uint* maxTreeDepth, float* deltas, int* numChildren, int* rangeLefts, int* rangeRights,
    PxgPackedNodeHalf* lowers, PxgPackedNodeHalf* uppers, PxgWindingClusterApproximation* clusters,
    PxgVec3* vertices, uint* indices)
{
    pxgScBuildHierarchyAndWindingClusters(n, root, maxTreeDepth, deltas, numChildren, rangeLefts, rangeRights,
        lowers, uppers, clusters, vertices, indices, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

// ---------------------------------------------------------------------------
// Total bounds.

void pxgScAtomicMaxVec3(PxgVec3* address, PxgVec3 v)
{
    pxgAtomicMaxFloat(&address->x, v.x);
    pxgAtomicMaxFloat(&address->y, v.y);
    pxgAtomicMaxFloat(&address->z, v.z);
}

void pxgScAtomicMinVec3(PxgVec3* address, PxgVec3 v)
{
    pxgAtomicMinFloat(&address->x, v.x);
    pxgAtomicMinFloat(&address->y, v.y);
    pxgAtomicMinFloat(&address->z, v.z);
}


#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bvhComputeTotalBounds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float4* itemLowers, float4* itemUppers, PxgVec3* totalLower, PxgVec3* totalUpper, int numItems)
{
    const int blockStart = int(blockDimX * groupId.x);
    const int tid = blockStart + int(groupThreadId.x);

    const uint mask = pxgBallot(tid < numItems);
    if (tid < numItems)
    {
        const PxgVec3 lower = pxgLoad3(itemLowers[tid]);
        const PxgVec3 upper = pxgLoad3(itemUppers[tid]);

        PxgVec3 blockUpper;
        blockUpper.x = pxgScBlockReductionMax(mask, upper.x, -3.402823466e+38f, blockDimX);
        GroupMemoryBarrierWithGroupSync();
        blockUpper.y = pxgScBlockReductionMax(mask, upper.y, -3.402823466e+38f, blockDimX);
        GroupMemoryBarrierWithGroupSync();
        blockUpper.z = pxgScBlockReductionMax(mask, upper.z, -3.402823466e+38f, blockDimX);

        GroupMemoryBarrierWithGroupSync();

        PxgVec3 blockLower;
        blockLower.x = pxgScBlockReductionMin(mask, lower.x, 3.402823466e+38f, blockDimX);
        GroupMemoryBarrierWithGroupSync();
        blockLower.y = pxgScBlockReductionMin(mask, lower.y, 3.402823466e+38f, blockDimX);
        GroupMemoryBarrierWithGroupSync();
        blockLower.z = pxgScBlockReductionMin(mask, lower.z, 3.402823466e+38f, blockDimX);

        if (groupThreadId.x == 0u)
        {
            pxgScAtomicMaxVec3(totalUpper, blockUpper);
            pxgScAtomicMinVec3(totalLower, blockLower);
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(1, 1, 1)]
void bvhComputeTotalInvEdges(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* totalLower, PxgVec3* totalUpper, PxgVec3* totalInvEdges)
{
    PxgVec3 edges = (totalUpper[0] - totalLower[0]);
    edges += pxgVec3(0.0001f, 0.0001f, 0.0001f);

    totalInvEdges[0] = pxgVec3(1.0f / edges.x, 1.0f / edges.y, 1.0f / edges.z);
}
#endif

// ---------------------------------------------------------------------------
// BVH traversals.

static const uint PXG_SC_SDF_STACK_SIZE = 47u;

// ClosestDistanceToTriangleMeshTraversal
float pxgScClosestDistanceToTriangleMesh(PxgBVH bvh, uint* triangles, PxgVec3* points, PxgVec3 queryPoint,
    inout int stack[PXG_SC_SDF_STACK_SIZE])
{
    float closestDistanceSquared = 100000000000.0f;

    if (bvh.mNumNodes == 0u)
        return closestDistanceSquared;

    int index = int(*bvh.mRootNode);
    int count = 0;

    for (uint iter = 0u; iter < bvh.mMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = bvh.mNodeLowers[index];
        const PxgPackedNodeHalf upper = bvh.mNodeUppers[index];

        bool goDeeper = true;
        if (pxgDistancePointBoxSquared(pxgNodeXYZ(lower), pxgNodeXYZ(upper), queryPoint) >=
            closestDistanceSquared)
            goDeeper = false;

        if (goDeeper)
        {
            if (pxgNodeIsLeaf(lower))
            {
                uint* tri = &triangles[3 * int(pxgNodeChild(lower))];
                const PxgVec3 a = points[tri[0]];
                const PxgVec3 b = points[tri[1]];
                const PxgVec3 c = points[tri[2]];

                const PxgVec3 closestPt = pxgClosestPtPointTriangle2UnitBox(queryPoint, a, b, c);
                const float distSq = pxgMagnitudeSquared(closestPt - queryPoint);
                if (distSq < closestDistanceSquared)
                    closestDistanceSquared = distSq;

                goDeeper = false;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }
    return closestDistanceSquared;
}

// ClosestRayIntersectionTraversal
bool pxgScTraceInteriorRay(PxgBvhTriangleMesh mesh, PxgVec3 origin, PxgVec3 dir,
    inout int stack[PXG_SC_SDF_STACK_SIZE],
    inout float closestDotProduct, inout bool closestPointOnTriangleEdge)
{
    const PxgVec3 rcpDir = pxgVec3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
    float closestT = 3.402823466e+38f;
    closestDotProduct = 0.0f;
    closestPointOnTriangleEdge = false;

    if (mesh.mBvh.mNumNodes == 0u)
        return false;

    int index = int(*mesh.mBvh.mRootNode);
    int count = 0;

    for (uint iter = 0u; iter < mesh.mBvh.mMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = mesh.mBvh.mNodeLowers[index];
        const PxgPackedNodeHalf upper = mesh.mBvh.mNodeUppers[index];

        bool goDeeper = false;
        float t;
        if (pxgNodeIsLeaf(lower))
        {
            const uint tri = pxgNodeChild(lower);
            const PxgVec3 a = mesh.mVertices[mesh.mTriangles[tri * 3u + 0u]];
            const PxgVec3 b = mesh.mVertices[mesh.mTriangles[tri * 3u + 1u]];
            const PxgVec3 c = mesh.mVertices[mesh.mTriangles[tri * 3u + 2u]];

            float u, v, w;
            if (pxgIntersectRayTriTwoSidedWatertight(origin, dir, a, b, c, t, u, v, w))
            {
                float s = pxgRayTriangleSign(dir, a, b, c, true);
                if (t < 0.0f)
                {
                    t = -t;
                    s = -s;
                }
                if (t > 0.0f && t < closestT)
                {
                    closestT = t;
                    closestDotProduct = s;
                    closestPointOnTriangleEdge = u == 0.0f || v == 0.0f || w == 0.0f;
                }
            }
        }
        else
        {
            float tMax;
            if (pxgIntersectRayAABBFast(origin, rcpDir, pxgNodeXYZ(lower), pxgNodeXYZ(upper), t, tMax))
            {
                if (tMax < 0.0f)
                    t = -tMax;
                if (t < closestT)
                    goDeeper = true;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }

    return closestT < 3.402823466e+38f;
}

// WindingNumberTraversal
float pxgScWindingNumber(PxgBVH bvh, uint* triangles, uint numTriangles, PxgVec3* points,
    PxgWindingClusterApproximation* clusters, PxgVec3 queryPoint, inout int stack[PXG_SC_SDF_STACK_SIZE])
{
    float winding = 0.0f;

    if (bvh.mNumNodes == 0u)
        return winding;

    int index = int(*bvh.mRootNode);
    int count = 0;

    for (uint iter = 0u; iter < bvh.mMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = bvh.mNodeLowers[index];
        const PxgPackedNodeHalf upper = bvh.mNodeUppers[index];

        bool goDeeper;
        if (pxgNodeIsLeaf(lower))
        {
            uint* tri = &triangles[3 * int(pxgNodeChild(lower))];
            winding += pxgWindingNumberForTriangle(points[tri[0]], points[tri[1]], points[tri[2]], queryPoint);
            goDeeper = false;
        }
        else
        {
            const PxgWindingClusterApproximation cluster = clusters[pxgGetClusterIndex(index, numTriangles)];
            const float distSquared = pxgMagnitudeSquared(pxgClusterCentroid(cluster) - queryPoint);
            const float threshold = 2.0f * cluster.mRadius;
            if (distSquared > threshold * threshold)
            {
                winding += pxgFirstOrderClusterApproximation(pxgClusterCentroid(cluster),
                    cluster.mWeightedNormalSum, queryPoint);
                goDeeper = false;
            }
            else
            {
                goDeeper = true;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }

    return winding;
}

// ClosestDistanceToPointCloudTraversalWithOffset
float pxgScClosestDistanceToPointCloud(PxgBVH bvh, PxgVec3 queryPoint, float initialClosestDistance,
    inout int stack[PXG_SC_SDF_STACK_SIZE])
{
    float closestDistance = initialClosestDistance;

    if (bvh.mNumNodes == 0u)
        return closestDistance;

    int index = int(*bvh.mRootNode);
    int count = 0;

    for (uint iter = 0u; iter < bvh.mMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = bvh.mNodeLowers[index];
        const PxgPackedNodeHalf upper = bvh.mNodeUppers[index];

        bool goDeeper = true;
        if (pxgDistancePointBoxSquared(pxgNodeXYZ(lower), pxgNodeXYZ(upper), queryPoint) >=
            closestDistance * closestDistance)
            goDeeper = false;

        if (goDeeper)
        {
            if (pxgNodeIsLeaf(lower))
            {
                const PxgVec3 point = 0.5f * (pxgNodeXYZ(lower) + pxgNodeXYZ(upper));

                const float distanceOffset = pxgGetDistanceOffset(upper);
                const float distSq = pxgMagnitudeSquared(queryPoint - point) +
                    distanceOffset * distanceOffset;
                if (distSq < closestDistance * closestDistance)
                    closestDistance = sqrt(distSq);

                goDeeper = false;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }
    return closestDistance;
}

// ---------------------------------------------------------------------------
// Dense grid SDF.

#if !PXG_WGSL
[shader("compute")]
[numthreads(8, 8, 4)]
void sdfCalculateDenseGridHybrid(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgBvhTriangleMesh mesh, PxgWindingClusterApproximation* windingNumberClusters,
    PxgGridQueryPointSampler sampler, uint sizeX, uint sizeY, uint sizeZ, float* sdfData)
{
    int stackMem[PXG_SC_SDF_STACK_SIZE];

    const int x = int(groupId.x * 8u + groupThreadId.x);
    const int y = int(groupId.y * 8u + groupThreadId.y);
    const int z = int(groupId.z * 4u + groupThreadId.z);

    if (x < int(sizeX) && y < int(sizeY) && z < int(sizeZ))
    {
        const uint roodNodeId = *mesh.mBvh.mRootNode;
        const PxgVec3 meshBoundsMin = pxgNodeXYZ(mesh.mBvh.mNodeLowers[roodNodeId]);
        const PxgVec3 meshBoundsMax = pxgNodeXYZ(mesh.mBvh.mNodeUppers[roodNodeId]);

        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, x, y, z);

        const float closestDistanceSquared =
            pxgScClosestDistanceToTriangleMesh(mesh.mBvh, mesh.mTriangles, mesh.mVertices, p, stackMem);
        const float d = sqrt(closestDistanceSquared);

        float sign = 1.0f;

        bool repeatInsideTest = false;

        int parity = 0;
        const float threshold = 0.01f;
        float closestDotProduct;
        bool closestPointOnTriangleEdge;

        // x-axis
        if (pxgScTraceInteriorRay(mesh, p,
                pxgVec3(abs(p.x - meshBoundsMin.x) < abs(meshBoundsMax.x - p.x) ? -1.0f : 1.0f, 0.0f, 0.0f),
                stackMem, closestDotProduct, closestPointOnTriangleEdge))
        {
            if (closestDotProduct < 0.0f)
                parity++;
            if (closestPointOnTriangleEdge || abs(closestDotProduct) <= threshold)
                repeatInsideTest = true;
        }

        // y-axis
        if (!repeatInsideTest && pxgScTraceInteriorRay(mesh, p,
                pxgVec3(0.0f, abs(p.y - meshBoundsMin.y) < abs(meshBoundsMax.y - p.y) ? -1.0f : 1.0f, 0.0f),
                stackMem, closestDotProduct, closestPointOnTriangleEdge))
        {
            if (closestDotProduct < 0.0f)
                parity++;
            if (closestPointOnTriangleEdge || abs(closestDotProduct) <= threshold)
                repeatInsideTest = true;
        }

        // z-axis
        if (!repeatInsideTest && pxgScTraceInteriorRay(mesh, p,
                pxgVec3(0.0f, 0.0f, abs(p.z - meshBoundsMin.z) < abs(meshBoundsMax.z - p.z) ? -1.0f : 1.0f),
                stackMem, closestDotProduct, closestPointOnTriangleEdge))
        {
            if (closestDotProduct < 0.0f)
                parity++;
            if (closestPointOnTriangleEdge || abs(closestDotProduct) <= threshold)
                repeatInsideTest = true;
        }

        if (parity == 3)
            sign = -1.0f;
        else if (parity != 0)
            repeatInsideTest = true;

        if (repeatInsideTest)
        {
            const float windingNumber = pxgScWindingNumber(mesh.mBvh, mesh.mTriangles, mesh.mNumTriangles,
                mesh.mVertices, windingNumberClusters, p, stackMem);
            const bool inside = windingNumber > 0.5f;
            if (inside)
                sign = -1.0f;
        }

        sdfData[pxgIdx3D(uint(x), uint(y), uint(z), sizeX, sizeY)] = d * sign;
    }
    GroupMemoryBarrierWithGroupSync();
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(8, 8, 4)]
void sdfCalculateDenseGridBlocks(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgBvhTriangleMesh mesh, PxgWindingClusterApproximation* windingNumberClusters,
    PxgGridQueryPointSampler sampler, uint sizeX, uint sizeY, uint sizeZ, float* sdfData, float* windingNumbers)
{
    int stackMem[PXG_SC_SDF_STACK_SIZE];

    const uint x = groupId.x * 8u + groupThreadId.x;
    const uint y = groupId.y * 8u + groupThreadId.y;
    const uint z = groupId.z * 4u + groupThreadId.z;

    if (x < sizeX && y < sizeY && z < sizeZ)
    {
        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, int(x), int(y), int(z));

        const float closestDistanceSquared =
            pxgScClosestDistanceToTriangleMesh(mesh.mBvh, mesh.mTriangles, mesh.mVertices, p, stackMem);
        const float closestDistance = sqrt(closestDistanceSquared);

        const float windingNumber = pxgScWindingNumber(mesh.mBvh, mesh.mTriangles, mesh.mNumTriangles,
            mesh.mVertices, windingNumberClusters, p, stackMem);

        const uint resultIndex = pxgIdx3D(x, y, z, sizeX, sizeY);

        const bool inside = windingNumber > 0.5f;
        sdfData[resultIndex] = (inside ? -1.0f : 1.0f) * closestDistance;

        if (windingNumbers != 0)
            windingNumbers[resultIndex] = windingNumber;
    }
}
#endif

// ---------------------------------------------------------------------------
// Sparse grid population.

uint pxgScPow3(uint i) { return i * i * i; }

bool pxgScRangesOverlaps(float minA, float maxA, float minB, float maxB) { return !(minA > maxB || minB > maxA); }

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sdfPopulateBackgroundSDF(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint cellsPerSubgrid, float* backgroundSDF, uint backgroundSizeX, uint backgroundSizeY, uint backgroundSizeZ,
    float* sdf, uint width, uint height, uint depth)
{
    const int id = int((groupId.x * blockDimX) + groupThreadId.x);

    if (id < int(backgroundSizeX * backgroundSizeY * backgroundSizeZ))
    {
        uint xBlock, yBlock, zBlock;
        pxgIdToXYZ(uint(id), backgroundSizeX, backgroundSizeY, xBlock, yBlock, zBlock);

        const uint index = pxgIdx3D(xBlock * cellsPerSubgrid, yBlock * cellsPerSubgrid,
            zBlock * cellsPerSubgrid, width + 1u, height + 1u);
        backgroundSDF[id] = sdf[index];
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sdfMarkRequiredSdfSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float* backgroundSDF, float* sdf, uint* subgridInfo, uint8_t* subgridActive, uint cellsPerSubgrid, uint width,
    uint height, uint depth, uint backgroundSizeX, uint backgroundSizeY, uint backgroundSizeZ,
    float narrowBandThickness, float* subgridGlobalMinValue, float* subgridGlobalMaxValue, float errorThreshold)
{
    const PxgDenseSDF coarseEval = pxgDenseSDF(backgroundSizeX, backgroundSizeY, backgroundSizeZ, backgroundSDF);
    const float s = 1.0f / float(cellsPerSubgrid);

    const uint numSamplesPerSubgrid = pxgScPow3(cellsPerSubgrid + 1u);

    float sdfMin = 3.402823466e+38f;
    float sdfMax = -3.402823466e+38f;
    float maxAbsError = 0.0f;

    for (uint i = groupThreadId.x; i < numSamplesPerSubgrid; i += blockDimX)
    {
        uint xLocal, yLocal, zLocal;
        pxgIdToXYZ(i, cellsPerSubgrid + 1u, cellsPerSubgrid + 1u, xLocal, yLocal, zLocal);

        const uint x = groupId.x * cellsPerSubgrid + xLocal;
        const uint y = groupId.y * cellsPerSubgrid + yLocal;
        const uint z = groupId.z * cellsPerSubgrid + zLocal;

        const uint index = pxgIdx3D(x, y, z, width + 1u, height + 1u);
        const float sdfValue = sdf[index];

        sdfMin = min(sdfMin, sdfValue);
        sdfMax = max(sdfMax, sdfValue);

        maxAbsError = max(maxAbsError, abs(sdfValue - pxgSampleSDFDirect(coarseEval,
            pxgVec3(float(groupId.x) + float(xLocal) * s, float(groupId.y) + float(yLocal) * s,
                float(groupId.z) + float(zLocal) * s))));
    }

    GroupMemoryBarrierWithGroupSync();

    sdfMin = pxgScBlockReductionMin(0xffffffffu, sdfMin, 3.402823466e+38f, blockDimX);
    maxAbsError = pxgScBlockReductionMax(0xffffffffu, maxAbsError, -3.402823466e+38f, blockDimX);



    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u)
    {
        bool subgridRequired = pxgScRangesOverlaps(sdfMin, sdfMax, -narrowBandThickness, narrowBandThickness);
        if (maxAbsError < errorThreshold)
            subgridRequired = false;

        const uint index = pxgIdx3D(groupId.x, groupId.y, groupId.z, backgroundSizeX - 1u,
            backgroundSizeY - 1u);

        if (subgridRequired)
        {
            pxgAtomicMinFloat(subgridGlobalMinValue, sdfMin);
            pxgAtomicMaxFloat(subgridGlobalMaxValue, sdfMax);

            subgridInfo[index] = 1u;
            subgridActive[index] = 1u;
        }
        else
        {
            subgridInfo[index] = 0u;
            subgridActive[index] = 0u;
        }
    }
}
#endif

void pxgScStoreQuantized(void* destination, uint index, float vNormalized, uint bytesPerSubgridPixel)
{
    if (bytesPerSubgridPixel == 1u)
    {
        uint8_t* ptr8 = (uint8_t*)destination;
        ptr8[index] = uint8_t(255.0f * clamp(vNormalized, 0.0f, 1.0f));
    }
    else if (bytesPerSubgridPixel == 2u)
    {
        uint16_t* ptr16 = (uint16_t*)destination;
        ptr16[index] = uint16_t(65535.0f * clamp(vNormalized, 0.0f, 1.0f));
    }
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sdfPopulateSdfSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float* denseSDF, uint width, uint height, uint depth, uint* subgridInfo, uint8_t* subgridActive,
    uint subgridSize, uint w, uint h, uint d, void* quantizedSparseSDFIn3DTextureFormat, uint numSubgridsX,
    uint numSubgridsY, uint numSubgridsZ, float* subgridsMinSdfValue, float* subgridsMaxSdfValue,
    uint bytesPerSubgridPixel, uint outputSize)
{
    const uint idx = pxgIdx3D(groupId.x, groupId.y, groupId.z, w, h);

    const uint addressInfo = subgridInfo[idx];

    GroupMemoryBarrierWithGroupSync();

    if (subgridActive[idx] == 0u)
    {
        subgridInfo[idx] = 0xFFFFFFFFu;
        return;
    }

    uint addressX, addressY, addressZ;
    pxgIdToXYZ(addressInfo, numSubgridsX, numSubgridsY, addressX, addressY, addressZ);

    if (groupThreadId.x == 0u)
        subgridInfo[idx] = pxgEncodeTriple(addressX, addressY, addressZ);

    addressX *= (subgridSize + 1u);
    addressY *= (subgridSize + 1u);
    addressZ *= (subgridSize + 1u);

    const uint numSamplesPerSubgrid = pxgScPow3(subgridSize + 1u);

    const uint tex3DsizeX = numSubgridsX * (subgridSize + 1u);
    const uint tex3DsizeY = numSubgridsY * (subgridSize + 1u);

    for (uint i = groupThreadId.x; i < numSamplesPerSubgrid; i += blockDimX)
    {
        uint xLocal, yLocal, zLocal;
        pxgIdToXYZ(i, subgridSize + 1u, subgridSize + 1u, xLocal, yLocal, zLocal);

        const uint index = pxgIdx3D(groupId.x * subgridSize + xLocal, groupId.y * subgridSize + yLocal,
            groupId.z * subgridSize + zLocal, width + 1u, height + 1u);

        const float sdfValue = denseSDF[index];
        const uint outputIndex = pxgIdx3D(addressX + xLocal, addressY + yLocal, addressZ + zLocal,
            tex3DsizeX, tex3DsizeY);

        if (outputIndex * bytesPerSubgridPixel < outputSize)
        {
            if (bytesPerSubgridPixel == 4u)
            {
                float* ptr32 = (float*)quantizedSparseSDFIn3DTextureFormat;
                ptr32[outputIndex] = sdfValue;
            }
            else
            {
                const float s = 1.0f / (subgridsMaxSdfValue[0] - subgridsMinSdfValue[0]);
                const float vNormalized = (sdfValue - subgridsMinSdfValue[0]) * s;
                pxgScStoreQuantized(quantizedSparseSDFIn3DTextureFormat, outputIndex, vNormalized,
                    bytesPerSubgridPixel);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Hole fixing.

void pxgScFindHoles(float* sdf, uint width, uint height, uint depth, PxgVec3 cellSize, uint* atomicCounter,
    PxgGridQueryPointSampler sampler, float4* itemLowers, float4* itemUppers, uint capacity,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int id = int((bidX * blockDimX) + tidX);

    bool valueChanged = false;
    float newValue = 0.0f;
    uint px = 0u, py = 0u, pz = 0u;

    if (id < int(width * height * depth))
    {
        const float initialValue = sdf[id];
        newValue = abs(initialValue);

        pxgIdToXYZ(uint(id), width, height, px, py, pz);

        for (uint z = max(1u, pz) - 1u; z <= min(depth - 1u, pz + 1u); ++z)
            for (uint y = max(1u, py) - 1u; y <= min(height - 1u, py + 1u); ++y)
                for (uint x = max(1u, px) - 1u; x <= min(width - 1u, px + 1u); ++x)
                {
                    if (x == px && y == py && z == pz)
                        continue;

                    const uint index = pxgIdx3D(x, y, z, width, height);
                    if (index >= width * height * depth)
                        continue;

                    const float value = sdf[index];

                    if (sign(initialValue) != sign(value))
                    {
                        float distance = 0.0f;
                        if (x != px)
                            distance += cellSize.x * cellSize.x;
                        if (y != py)
                            distance += cellSize.y * cellSize.y;
                        if (z != pz)
                            distance += cellSize.z * cellSize.z;

                        distance = sqrt(distance);

                        const float delta = abs(value - initialValue);

                        if (0.99f * delta > distance)
                        {
                            const float scaling = distance / delta;
                            const float v = 0.99f * scaling * initialValue;
                            newValue = min(newValue, abs(v));
                        }
                    }
                }

        if (initialValue < 0.0f)
            newValue = -newValue;

        valueChanged = newValue != initialValue;
    }

    const uint outputIdx = pxgScGlobalScanExclusive(valueChanged ? 1u : 0u, atomicCounter, blockDimX);

    if (valueChanged && itemLowers != 0 && itemUppers != 0)
    {
        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, int(px), int(py), int(pz));

        itemLowers[outputIdx] = float4(p.x, p.y, p.z, 0.0f);
        itemUppers[outputIdx] = float4(float(px), float(py), float(pz), newValue);
    }
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sdfCountHoles(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float* sdf, uint width, uint height, uint depth, PxgVec3 cellSize, uint* atomicCounter)
{
    PxgGridQueryPointSampler zeroSampler = {};
    pxgScFindHoles(sdf, width, height, depth, cellSize, atomicCounter, zeroSampler,
        (float4*)0, (float4*)0, 0u, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sdfFindHoles(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float* sdf, uint width, uint height, uint depth, PxgVec3 cellSize, uint* atomicCounter,
    PxgGridQueryPointSampler sampler, float4* itemLowers, float4* itemUppers, uint capacity)
{
    pxgScFindHoles(sdf, width, height, depth, cellSize, atomicCounter, sampler, itemLowers, itemUppers,
        capacity, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sdfApplyHoleCorrections(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float* sdf, uint width, uint height, uint depth, PxgGridQueryPointSampler sampler, PxgVec4* itemUppers,
    uint numCorrections)
{
    const int id = int((groupId.x * blockDimX) + groupThreadId.x);

    if (id < int(numCorrections))
    {
        const PxgVec4 upper = itemUppers[id];
        const uint x = uint(upper.x);
        const uint y = uint(upper.y);
        const uint z = uint(upper.z);

        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, int(x), int(y), int(z));

        sdf[pxgIdx3D(x, y, z, width, height)] = upper.w;

        itemUppers[id] = pxgVec4(p.x, p.y, p.z, upper.w);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(8, 8, 4)]
void sdfCalculateDenseGridPointCloud(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgBVH bvh, PxgGridQueryPointSampler sampler, uint sizeX, uint sizeY, uint sizeZ, float* sdfData)
{
    int stackMem[PXG_SC_SDF_STACK_SIZE];

    const int x = int(groupId.x * 8u + groupThreadId.x);
    const int y = int(groupId.y * 8u + groupThreadId.y);
    const int z = int(groupId.z * 4u + groupThreadId.z);

    if (x < int(sizeX) && y < int(sizeY) && z < int(sizeZ))
    {
        const float prevSdfValue = sdfData[pxgIdx3D(uint(x), uint(y), uint(z), sizeX, sizeY)];

        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, x, y, z);

        float d = pxgScClosestDistanceToPointCloud(bvh, p, abs(prevSdfValue), stackMem);

        if (d < abs(prevSdfValue))
        {
            if (prevSdfValue < 0.0f)
                d = -d;

            sdfData[pxgIdx3D(uint(x), uint(y), uint(z), sizeX, sizeY)] = d;
        }
    }
}
#endif


#if PXG_WGSL
// PxgPackedNodeHalf (16 B: x, y, z, packed).
void pxgArenaStPackedNodeHalfWgsl(uint w, PxgPackedNodeHalf n)
{
    pxgArenaSetF(w + 0u, n.x);
    pxgArenaSetF(w + 4u, n.y);
    pxgArenaSetF(w + 8u, n.z);
    pxgArenaSetU(w + 12u, n.packed);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhBuildLeaves(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint itemLowers, uint itemUppers, int n, uint indices, uint rangeLefts, uint rangeRights,
    uint lowers, uint uppers)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index < n)
    {
        const int item = int(pxgArenaU(indices + uint(index) * 4u));

        const PxgVec3 lower = pxgLoad3(pxgArenaLdFloat4(itemLowers + uint(item) * 16u));
        const float4 upper = pxgArenaLdFloat4(itemUppers + uint(item) * 16u);

        pxgArenaStPackedNodeHalfWgsl(lowers + uint(index) * 16u, pxgMakeNode(lower, item, true));
        pxgArenaStPackedNodeHalfWgsl(uppers + uint(index) * 16u, pxgMakeNodeW(pxgLoad3(upper), upper.w));

        pxgArenaSetU(rangeLefts + uint(index) * 4u, uint(index));
        pxgArenaSetU(rangeRights + uint(index) * 4u, uint(index));
    }
}
#endif


#if PXG_WGSL
PxgVec4 pxgArenaLdPxVec4Wgsl(uint w)
{
    return pxgVec4(asfloat(pxgArenaU(w + 0u)), asfloat(pxgArenaU(w + 4u)), asfloat(pxgArenaU(w + 8u)),
        asfloat(pxgArenaU(w + 12u)));
}

void pxgArenaStPxVec4Wgsl(uint w, PxgVec4 v)
{
    pxgArenaSetF(w + 0u, v.x);
    pxgArenaSetF(w + 4u, v.y);
    pxgArenaSetF(w + 8u, v.z);
    pxgArenaSetF(w + 12u, v.w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sdfPopulateBackgroundSDF(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint cellsPerSubgrid, uint backgroundSDF, uint backgroundSizeX, uint backgroundSizeY, uint backgroundSizeZ,
    uint sdf, uint width, uint height, uint depth)
{
    const int id = int((groupId.x * blockDimX) + groupThreadId.x);

    if (id < int(backgroundSizeX * backgroundSizeY * backgroundSizeZ))
    {
        uint xBlock, yBlock, zBlock;
        pxgIdToXYZ(uint(id), backgroundSizeX, backgroundSizeY, xBlock, yBlock, zBlock);

        const uint index = pxgIdx3D(xBlock * cellsPerSubgrid, yBlock * cellsPerSubgrid,
            zBlock * cellsPerSubgrid, width + 1u, height + 1u);
        pxgArenaSetF(backgroundSDF + uint(id) * 4u, asfloat(pxgArenaU(sdf + index * 4u)));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sdfApplyHoleCorrections(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint sdf, uint width, uint height, uint depth, PxgGridQueryPointSamplerPackedWgsl samplerPacked, uint itemUppers,
    uint numCorrections)
{
    const PxgGridQueryPointSampler sampler = pxgUnpackGridQueryPointSamplerWgsl(samplerPacked);
    const int id = int((groupId.x * blockDimX) + groupThreadId.x);

    if (id < int(numCorrections))
    {
        const PxgVec4 upper = pxgArenaLdPxVec4Wgsl(itemUppers + uint(id) * 16u);
        const uint x = uint(upper.x);
        const uint y = uint(upper.y);
        const uint z = uint(upper.z);

        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, int(x), int(y), int(z));

        pxgArenaSetF(sdf + pxgIdx3D(x, y, z, width, height) * 4u, upper.w);

        pxgArenaStPxVec4Wgsl(itemUppers + uint(id) * 16u, pxgVec4(p.x, p.y, p.z, upper.w));
    }
}
#endif


#if PXG_WGSL
PxgVec3 pxgArenaLdPxVec3Wgsl(uint w)
{
    return pxgVec3(asfloat(pxgArenaU(w + 0u)), asfloat(pxgArenaU(w + 4u)), asfloat(pxgArenaU(w + 8u)));
}

PxgVec3 pxgScGetCenterWgsl(uint index, uint itemLowers, uint itemUppers)
{
    const PxgVec3 lower = pxgLoad3(pxgArenaLdFloat4(itemLowers + index * 16u));
    const PxgVec3 upper = pxgLoad3(pxgArenaLdFloat4(itemUppers + index * 16u));
    return 0.5f * (lower + upper);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhCalculateMortonCodes(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint itemLowers, uint itemUppers, uint itemPriorities, int n, uint gridLower,
    uint gridInvEdges, uint indices, uint keys)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index < n)
    {
        const PxgVec3 center = pxgScGetCenterWgsl(uint(index), itemLowers, itemUppers);

        const PxgVec3 local = pxgMul(center - pxgLoad3(pxgArenaLdFloat4(gridLower)), pxgLoad3(pxgArenaLdFloat4(gridInvEdges)));

        int key;
        if (itemPriorities != 0u)
        {
            key = int(pxgMorton3(local.x, local.y, local.z, 512));
            key |= int((~pxgArenaU(itemPriorities + uint(index) * 4u)) << 27);
        }
        else
        {
            key = int(pxgMorton3(local.x, local.y, local.z, 1024));
        }

        pxgArenaSetU(indices + uint(index) * 4u, uint(index));
        pxgArenaSetU(keys + uint(index) * 4u, uint(key));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhCalculateKeyDeltas(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint keys, uint deltas, int n)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index + 1 < n)
    {
        const int a = int(pxgArenaU(keys + uint(index) * 4u));
        const int b = int(pxgArenaU(keys + uint(index + 1) * 4u));

        const int x = a ^ b;

        pxgArenaSetF(deltas + uint(index) * 4u, float(x));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhCalculateKeyDeltasSquaredDistance(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint keys, uint deltas, int n, uint itemLowers, uint itemUppers)
{
    const int index = int(blockDimX * groupId.x + groupThreadId.x);

    if (index + 1 < n)
    {
        const PxgVec3 centerA = pxgScGetCenterWgsl(uint(index), itemLowers, itemUppers);
        const PxgVec3 centerB = pxgScGetCenterWgsl(uint(index + 1), itemLowers, itemUppers);
        pxgArenaSetF(deltas + uint(index) * 4u, pxgMagnitudeSquared(centerA - centerB));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhComputeTriangleBounds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 threadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint vertices, uint triangleIndices, uint numTriangles, uint itemLowers, uint itemUppers,
    float margin)
{
    const int index = int(blockDimX * groupId.x + threadId.x);

    if (index < int(numTriangles))
    {
        const PxgVec3 a = pxgArenaLdPxVec3Wgsl(vertices + pxgArenaU(triangleIndices + uint(3 * index + 0) * 4u) * 12u);
        const PxgVec3 b = pxgArenaLdPxVec3Wgsl(vertices + pxgArenaU(triangleIndices + uint(3 * index + 1) * 4u) * 12u);
        const PxgVec3 c = pxgArenaLdPxVec3Wgsl(vertices + pxgArenaU(triangleIndices + uint(3 * index + 2) * 4u) * 12u);

        PxgBounds3 bounds;
        bounds.minimum = a;
        bounds.maximum = a;
        bounds.minimum = pxgMinimum(bounds.minimum, pxgMinimum(b, c));
        bounds.maximum = pxgMaximum(bounds.maximum, pxgMaximum(b, c));
        bounds.minimum = bounds.minimum - pxgVec3(margin, margin, margin);
        bounds.maximum = bounds.maximum + pxgVec3(margin, margin, margin);

        pxgArenaStFloat4(itemLowers + uint(index) * 16u,
            float4(bounds.minimum.x, bounds.minimum.y, bounds.minimum.z, 0.0f));
        pxgArenaStFloat4(itemUppers + uint(index) * 16u,
            float4(bounds.maximum.x, bounds.maximum.y, bounds.maximum.z, 0.0f));
    }
}
#endif


#if PXG_WGSL
void pxgAtomicMaxFloatWgsl(uint address, float value)
{
    uint oldBits = pxgArenaU(address);
    while (true)
    {
        if (asfloat(oldBits) >= value)
            return;
        const uint prevBits = pxgArenaAtomicExchangeU(address, asuint(value));
        if (prevBits == oldBits)
            return;
        oldBits = prevBits;
    }
}

void pxgAtomicMinFloatWgsl(uint address, float value)
{
    uint oldBits = pxgArenaU(address);
    while (true)
    {
        if (asfloat(oldBits) <= value)
            return;
        const uint prevBits = pxgArenaAtomicExchangeU(address, asuint(value));
        if (prevBits == oldBits)
            return;
        oldBits = prevBits;
    }
}

void pxgScAtomicMaxVec3Wgsl(uint address, PxgVec3 v)
{
    pxgAtomicMaxFloatWgsl(address + 0u, v.x);
    pxgAtomicMaxFloatWgsl(address + 4u, v.y);
    pxgAtomicMaxFloatWgsl(address + 8u, v.z);
}

void pxgScAtomicMinVec3Wgsl(uint address, PxgVec3 v)
{
    pxgAtomicMinFloatWgsl(address + 0u, v.x);
    pxgAtomicMinFloatWgsl(address + 4u, v.y);
    pxgAtomicMinFloatWgsl(address + 8u, v.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhComputeTotalBounds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint itemLowers, uint itemUppers, uint totalLower, uint totalUpper, int numItems)
{
    const int blockStart = int(blockDimX * groupId.x);
    const int tid = blockStart + int(groupThreadId.x);

    const uint mask = pxgBallot(tid < numItems);
    const PxgVec3 lower = (tid < numItems)
        ? pxgLoad3(pxgArenaLdFloat4(itemLowers + uint(tid) * 16u))
        : pxgVec3(3.402823466e+38f, 3.402823466e+38f, 3.402823466e+38f);
    const PxgVec3 upper = (tid < numItems)
        ? pxgLoad3(pxgArenaLdFloat4(itemUppers + uint(tid) * 16u))
        : pxgVec3(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);

    PxgVec3 blockUpper;
    blockUpper.x = pxgScBlockReductionMax(mask, upper.x, -3.402823466e+38f, blockDimX);
    GroupMemoryBarrierWithGroupSync();
    blockUpper.y = pxgScBlockReductionMax(mask, upper.y, -3.402823466e+38f, blockDimX);
    GroupMemoryBarrierWithGroupSync();
    blockUpper.z = pxgScBlockReductionMax(mask, upper.z, -3.402823466e+38f, blockDimX);

    GroupMemoryBarrierWithGroupSync();

    PxgVec3 blockLower;
    blockLower.x = pxgScBlockReductionMin(mask, lower.x, 3.402823466e+38f, blockDimX);
    GroupMemoryBarrierWithGroupSync();
    blockLower.y = pxgScBlockReductionMin(mask, lower.y, 3.402823466e+38f, blockDimX);
    GroupMemoryBarrierWithGroupSync();
    blockLower.z = pxgScBlockReductionMin(mask, lower.z, 3.402823466e+38f, blockDimX);

    if (groupThreadId.x == 0u && blockStart < numItems)
    {
        pxgScAtomicMaxVec3Wgsl(totalUpper, blockUpper);
        pxgScAtomicMinVec3Wgsl(totalLower, blockLower);
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void bvhComputeTotalInvEdges(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint totalLower, uint totalUpper, uint totalInvEdges)
{
    PxgVec3 edges = pxgArenaLdPxVec3Wgsl(totalUpper) - pxgArenaLdPxVec3Wgsl(totalLower);
    edges += pxgVec3(0.0001f, 0.0001f, 0.0001f);

    pxgArenaSetF(totalInvEdges + 0u, 1.0f / edges.x);
    pxgArenaSetF(totalInvEdges + 4u, 1.0f / edges.y);
    pxgArenaSetF(totalInvEdges + 8u, 1.0f / edges.z);
}
#endif


#if PXG_WGSL
// PxgDenseSDF (16 B: 3 uints + arena offset).
struct PxgDenseSDFWgsl
{
    uint mWidth;
    uint mHeight;
    uint mDepth;
    uint mSdf;
};

float pxgSampleSDFDirectWgsl(PxgDenseSDFWgsl d, PxgVec3 samplePoint)
{
    const uint xBase = clamp(uint(samplePoint.x), 0u, d.mWidth - 2u);
    const uint yBase = clamp(uint(samplePoint.y), 0u, d.mHeight - 2u);
    const uint zBase = clamp(uint(samplePoint.z), 0u, d.mDepth - 2u);

    const float fx = samplePoint.x - float(xBase);
    const float fy = samplePoint.y - float(yBase);
    const float fz = samplePoint.z - float(zBase);

    const uint w = d.mWidth;
    const uint h = d.mHeight;
    const float c000 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase, yBase, zBase, w, h) * 4u));
    const float c100 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase + 1u, yBase, zBase, w, h) * 4u));
    const float c010 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase, yBase + 1u, zBase, w, h) * 4u));
    const float c110 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase + 1u, yBase + 1u, zBase, w, h) * 4u));
    const float c001 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase, yBase, zBase + 1u, w, h) * 4u));
    const float c101 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase + 1u, yBase, zBase + 1u, w, h) * 4u));
    const float c011 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase, yBase + 1u, zBase + 1u, w, h) * 4u));
    const float c111 = asfloat(pxgArenaU(d.mSdf + pxgIdx3D(xBase + 1u, yBase + 1u, zBase + 1u, w, h) * 4u));

    const float c00 = c000 + (c100 - c000) * fx;
    const float c10 = c010 + (c110 - c010) * fx;
    const float c01 = c001 + (c101 - c001) * fx;
    const float c11 = c011 + (c111 - c011) * fx;

    const float c0 = c00 + (c10 - c00) * fy;
    const float c1 = c01 + (c11 - c01) * fy;

    return c0 + (c1 - c0) * fz;
}

uint pxgScGlobalScanExclusiveWgsl(uint predicate, uint atomicCounter, uint blockDimX)
{
    const uint lane = pxgLaneIndex();

    const uint mask = pxgBallot(predicate != 0u);
    const uint exclusive = countbits(mask & ((1u << lane) - 1u));
    const uint warpCount = countbits(mask);

    // Each warp atomically reserves its range, so the result is a stable
    // block-wide exclusive scan.
    uint warpBase = 0u;
    if (lane == 0u)
        warpBase = pxgArenaAtomicAddU(atomicCounter, warpCount);
    warpBase = pxgShfl(warpBase, 0u);

    return warpBase + exclusive;
}

void pxgScFindHolesWgsl(uint sdf, uint width, uint height, uint depth, PxgVec3 cellSize, uint atomicCounter,
    PxgGridQueryPointSampler sampler, uint itemLowers, uint itemUppers, uint capacity,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int id = int((bidX * blockDimX) + tidX);

    bool valueChanged = false;
    float newValue = 0.0f;
    uint px = 0u, py = 0u, pz = 0u;

    if (id < int(width * height * depth))
    {
        const float initialValue = asfloat(pxgArenaU(sdf + uint(id) * 4u));
        newValue = abs(initialValue);

        pxgIdToXYZ(uint(id), width, height, px, py, pz);

        for (uint z = max(1u, pz) - 1u; z <= min(depth - 1u, pz + 1u); ++z)
            for (uint y = max(1u, py) - 1u; y <= min(height - 1u, py + 1u); ++y)
                for (uint x = max(1u, px) - 1u; x <= min(width - 1u, px + 1u); ++x)
                {
                    if (x == px && y == py && z == pz)
                        continue;

                    const uint index = pxgIdx3D(x, y, z, width, height);
                    if (index >= width * height * depth)
                        continue;

                    const float value = asfloat(pxgArenaU(sdf + index * 4u));

                    if (sign(initialValue) != sign(value))
                    {
                        float distance = 0.0f;
                        if (x != px)
                            distance += cellSize.x * cellSize.x;
                        if (y != py)
                            distance += cellSize.y * cellSize.y;
                        if (z != pz)
                            distance += cellSize.z * cellSize.z;

                        distance = sqrt(distance);

                        const float delta = abs(value - initialValue);

                        if (0.99f * delta > distance)
                        {
                            const float scaling = distance / delta;
                            const float v = 0.99f * scaling * initialValue;
                            newValue = min(newValue, abs(v));
                        }
                    }
                }

        if (initialValue < 0.0f)
            newValue = -newValue;

        valueChanged = newValue != initialValue;
    }

    const uint outputIdx = pxgScGlobalScanExclusiveWgsl(valueChanged ? 1u : 0u, atomicCounter, blockDimX);

    if (valueChanged && itemLowers != 0u && itemUppers != 0u)
    {
        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, int(px), int(py), int(pz));

        pxgArenaStFloat4(itemLowers + outputIdx * 16u, float4(p.x, p.y, p.z, 0.0f));
        pxgArenaStFloat4(itemUppers + outputIdx * 16u, float4(float(px), float(py), float(pz), newValue));
    }
}

void pxgScStoreQuantizedWgsl(uint destination, uint index, float vNormalized, uint bytesPerSubgridPixel)
{
    if (bytesPerSubgridPixel == 1u)
    {
        const uint word = index / 4u;
        const uint shift = (index % 4u) * 8u;
        const uint old = pxgArenaU(destination + word * 4u);
        const uint v = uint(255.0f * clamp(vNormalized, 0.0f, 1.0f));
        pxgArenaSetU(destination + word * 4u, (old & ~(0xFFu << shift)) | (v << shift));
    }
    else if (bytesPerSubgridPixel == 2u)
    {
        const uint word = index / 2u;
        const uint shift = (index % 2u) * 16u;
        const uint old = pxgArenaU(destination + word * 4u);
        const uint v = uint(65535.0f * clamp(vNormalized, 0.0f, 1.0f));
        pxgArenaSetU(destination + word * 4u, (old & ~(0xFFFFu << shift)) | (v << shift));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sdfMarkRequiredSdfSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint backgroundSDF, uint sdf, uint subgridInfo, uint subgridActive, uint cellsPerSubgrid, uint width,
    uint height, uint depth, uint backgroundSizeX, uint backgroundSizeY, uint backgroundSizeZ,
    float narrowBandThickness, uint subgridGlobalMinValue, uint subgridGlobalMaxValue, float errorThreshold)
{
    PxgDenseSDFWgsl coarseEval;
    coarseEval.mWidth = backgroundSizeX;
    coarseEval.mHeight = backgroundSizeY;
    coarseEval.mDepth = backgroundSizeZ;
    coarseEval.mSdf = backgroundSDF;
    const float s = 1.0f / float(cellsPerSubgrid);

    const uint numSamplesPerSubgrid = pxgScPow3(cellsPerSubgrid + 1u);

    float sdfMin = 3.402823466e+38f;
    float sdfMax = -3.402823466e+38f;
    float maxAbsError = 0.0f;

    for (uint i = groupThreadId.x; i < numSamplesPerSubgrid; i += blockDimX)
    {
        uint xLocal, yLocal, zLocal;
        pxgIdToXYZ(i, cellsPerSubgrid + 1u, cellsPerSubgrid + 1u, xLocal, yLocal, zLocal);

        const uint x = groupId.x * cellsPerSubgrid + xLocal;
        const uint y = groupId.y * cellsPerSubgrid + yLocal;
        const uint z = groupId.z * cellsPerSubgrid + zLocal;

        const uint index = pxgIdx3D(x, y, z, width + 1u, height + 1u);
        const float sdfValue = asfloat(pxgArenaU(sdf + index * 4u));

        sdfMin = min(sdfMin, sdfValue);
        sdfMax = max(sdfMax, sdfValue);

        maxAbsError = max(maxAbsError, abs(sdfValue - pxgSampleSDFDirectWgsl(coarseEval,
            pxgVec3(float(groupId.x) + float(xLocal) * s, float(groupId.y) + float(yLocal) * s,
                float(groupId.z) + float(zLocal) * s))));
    }

    GroupMemoryBarrierWithGroupSync();

    sdfMin = pxgScBlockReductionMin(0xffffffffu, sdfMin, 3.402823466e+38f, blockDimX);
    maxAbsError = pxgScBlockReductionMax(0xffffffffu, maxAbsError, -3.402823466e+38f, blockDimX);

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u)
    {
        bool subgridRequired = pxgScRangesOverlaps(sdfMin, sdfMax, -narrowBandThickness, narrowBandThickness);
        if (maxAbsError < errorThreshold)
            subgridRequired = false;

        const uint index = pxgIdx3D(groupId.x, groupId.y, groupId.z, backgroundSizeX - 1u,
            backgroundSizeY - 1u);

        if (subgridRequired)
        {
            pxgAtomicMinFloatWgsl(subgridGlobalMinValue, sdfMin);
            pxgAtomicMaxFloatWgsl(subgridGlobalMaxValue, sdfMax);

            pxgArenaSetU(subgridInfo + index * 4u, 1u);
            pxgArenaStU8(subgridActive + index, 1u);
        }
        else
        {
            pxgArenaSetU(subgridInfo + index * 4u, 0u);
            pxgArenaStU8(subgridActive + index, 0u);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sdfPopulateSdfSubgrids(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint denseSDF, uint width, uint height, uint depth, uint subgridInfo, uint subgridActive,
    uint subgridSize, uint w, uint h, uint d, uint quantizedSparseSDFIn3DTextureFormat, uint numSubgridsX,
    uint numSubgridsY, uint numSubgridsZ, uint subgridsMinSdfValue, uint subgridsMaxSdfValue,
    uint bytesPerSubgridPixel, uint outputSize)
{
    const uint idx = pxgIdx3D(groupId.x, groupId.y, groupId.z, w, h);

    const uint addressInfo = pxgArenaU(subgridInfo + idx * 4u);

    GroupMemoryBarrierWithGroupSync();

    if (pxgArenaLdU8(subgridActive + idx) == 0u)
    {
        if (groupThreadId.x == 0u)
            pxgArenaSetU(subgridInfo + idx * 4u, 0xFFFFFFFFu);
        return;
    }

    uint addressX, addressY, addressZ;
    pxgIdToXYZ(addressInfo, numSubgridsX, numSubgridsY, addressX, addressY, addressZ);

    if (groupThreadId.x == 0u)
        pxgArenaSetU(subgridInfo + idx * 4u, pxgEncodeTriple(addressX, addressY, addressZ));

    addressX *= (subgridSize + 1u);
    addressY *= (subgridSize + 1u);
    addressZ *= (subgridSize + 1u);

    const uint numSamplesPerSubgrid = pxgScPow3(subgridSize + 1u);

    const uint tex3DsizeX = numSubgridsX * (subgridSize + 1u);
    const uint tex3DsizeY = numSubgridsY * (subgridSize + 1u);

    for (uint i = groupThreadId.x; i < numSamplesPerSubgrid; i += blockDimX)
    {
        uint xLocal, yLocal, zLocal;
        pxgIdToXYZ(i, subgridSize + 1u, subgridSize + 1u, xLocal, yLocal, zLocal);

        const uint index = pxgIdx3D(groupId.x * subgridSize + xLocal, groupId.y * subgridSize + yLocal,
            groupId.z * subgridSize + zLocal, width + 1u, height + 1u);

        const float sdfValue = asfloat(pxgArenaU(denseSDF + index * 4u));
        const uint outputIndex = pxgIdx3D(addressX + xLocal, addressY + yLocal, addressZ + zLocal,
            tex3DsizeX, tex3DsizeY);

        if (outputIndex * bytesPerSubgridPixel < outputSize)
        {
            if (bytesPerSubgridPixel == 4u)
            {
                pxgArenaSetF(quantizedSparseSDFIn3DTextureFormat + outputIndex * 4u, sdfValue);
            }
            else
            {
                const float s = 1.0f / (asfloat(pxgArenaU(subgridsMaxSdfValue)) -
                    asfloat(pxgArenaU(subgridsMinSdfValue)));
                const float vNormalized = (sdfValue - asfloat(pxgArenaU(subgridsMinSdfValue))) * s;
                pxgScStoreQuantizedWgsl(quantizedSparseSDFIn3DTextureFormat, outputIndex, vNormalized,
                    bytesPerSubgridPixel);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sdfCountHoles(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint sdf, uint width, uint height, uint depth, PxgVec3 cellSize, uint atomicCounter)
{
    PxgGridQueryPointSampler zeroSampler = { };
    pxgScFindHolesWgsl(sdf, width, height, depth, cellSize, atomicCounter, zeroSampler, 0u, 0u, 0u,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sdfFindHoles(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint sdf, uint width, uint height, uint depth, PxgVec3 cellSize, uint atomicCounter,
    PxgGridQueryPointSamplerPackedWgsl samplerPacked, uint itemLowers, uint itemUppers, uint capacity)
{
    const PxgGridQueryPointSampler sampler = pxgUnpackGridQueryPointSamplerWgsl(samplerPacked);
    pxgScFindHolesWgsl(sdf, width, height, depth, cellSize, atomicCounter, sampler, itemLowers, itemUppers,
        capacity, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif


#if PXG_WGSL
// Host-layout mirrors. Device pointers are `kWebGpuPtrTag | arenaOffset`, so
// the low 32-bit word of each pointer field is the arena byte offset.
struct PxgBVHPackedWgsl
{
    uint mRootNodeLo;
    uint mRootNodeHi;
    uint mNodeLowersLo;
    uint mNodeLowersHi;
    uint mNodeUppersLo;
    uint mNodeUppersHi;
    uint mNumNodes;
    uint mMaxNodes;
};

struct PxgBvhTriangleMeshPackedWgsl
{
    PxgBVHPackedWgsl mBvh;
    uint mVerticesLo;
    uint mVerticesHi;
    uint mTrianglesLo;
    uint mTrianglesHi;
    uint mNumTriangles;
    uint mNumVertices;
    uint mPad0;
    uint mPad1;
};

PxgPackedNodeHalf pxgArenaLdPackedNodeHalfWgsl(uint w)
{
    PxgPackedNodeHalf n;
    n.x = asfloat(pxgArenaU(w + 0u));
    n.y = asfloat(pxgArenaU(w + 4u));
    n.z = asfloat(pxgArenaU(w + 8u));
    n.packed = pxgArenaU(w + 12u);
    return n;
}

// PxgWindingClusterApproximation (32 B).
struct PxgWindingClusterWgsl
{
    PxgVec3 mCentroidTimesArea;
    float mRadius;
    PxgVec3 mWeightedNormalSum;
    float mAreaSum;
};

PxgWindingClusterWgsl pxgArenaLdWindingClusterWgsl(uint w)
{
    PxgWindingClusterWgsl c;
    c.mCentroidTimesArea = pxgVec3(asfloat(pxgArenaU(w + 0u)), asfloat(pxgArenaU(w + 4u)),
        asfloat(pxgArenaU(w + 8u)));
    c.mRadius = asfloat(pxgArenaU(w + 12u));
    c.mWeightedNormalSum = pxgVec3(asfloat(pxgArenaU(w + 16u)), asfloat(pxgArenaU(w + 20u)),
        asfloat(pxgArenaU(w + 24u)));
    c.mAreaSum = asfloat(pxgArenaU(w + 28u));
    return c;
}

PxgVec3 pxgArenaLdPxVec3At(uint w) { return pxgVec3(asfloat(pxgArenaU(w + 0u)), asfloat(pxgArenaU(w + 4u)), asfloat(pxgArenaU(w + 8u))); }

PxgWindingClusterApproximation pxgWindingClusterToOrigWgsl(PxgWindingClusterWgsl c)
{
    PxgWindingClusterApproximation r;
    r.mCentroidTimesArea = c.mCentroidTimesArea;
    r.mRadius = c.mRadius;
    r.mWeightedNormalSum = c.mWeightedNormalSum;
    r.mAreaSum = c.mAreaSum;
    return r;
}

float pxgScClosestDistanceToTriangleMeshWgsl(uint bvhRoot, uint bvhLowers, uint bvhUppers, uint bvhNumNodes,
    uint bvhMaxNodes, uint triangles, uint points, PxgVec3 queryPoint, inout int stack[PXG_SC_SDF_STACK_SIZE])
{
    float closestDistanceSquared = 100000000000.0f;

    if (bvhNumNodes == 0u)
        return closestDistanceSquared;

    int index = int(pxgArenaU(bvhRoot));
    int count = 0;

    for (uint iter = 0u; iter < bvhMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = pxgArenaLdPackedNodeHalfWgsl(bvhLowers + uint(index) * 16u);
        const PxgPackedNodeHalf upper = pxgArenaLdPackedNodeHalfWgsl(bvhUppers + uint(index) * 16u);

        bool goDeeper = true;
        if (pxgDistancePointBoxSquared(pxgNodeXYZ(lower), pxgNodeXYZ(upper), queryPoint) >=
            closestDistanceSquared)
            goDeeper = false;

        if (goDeeper)
        {
            if (pxgNodeIsLeaf(lower))
            {
                const uint tri = triangles + 3u * pxgNodeChild(lower) * 4u;
                const PxgVec3 a = pxgArenaLdPxVec3At(points + pxgArenaU(tri + 0u) * 12u);
                const PxgVec3 b = pxgArenaLdPxVec3At(points + pxgArenaU(tri + 4u) * 12u);
                const PxgVec3 c = pxgArenaLdPxVec3At(points + pxgArenaU(tri + 8u) * 12u);

                const PxgVec3 closestPt = pxgClosestPtPointTriangle2UnitBox(queryPoint, a, b, c);
                const float distSq = pxgMagnitudeSquared(closestPt - queryPoint);
                if (distSq < closestDistanceSquared)
                    closestDistanceSquared = distSq;

                goDeeper = false;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }
    return closestDistanceSquared;
}

bool pxgScTraceInteriorRayWgsl(uint bvhRoot, uint bvhLowers, uint bvhUppers, uint bvhNumNodes,
    uint bvhMaxNodes, uint vertices, uint triangles, PxgVec3 origin, PxgVec3 dir,
    inout int stack[PXG_SC_SDF_STACK_SIZE],
    inout float closestDotProduct, inout bool closestPointOnTriangleEdge)
{
    const PxgVec3 rcpDir = pxgVec3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
    float closestT = 3.402823466e+38f;
    closestDotProduct = 0.0f;
    closestPointOnTriangleEdge = false;

    if (bvhNumNodes == 0u)
        return false;

    int index = int(pxgArenaU(bvhRoot));
    int count = 0;

    for (uint iter = 0u; iter < bvhMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = pxgArenaLdPackedNodeHalfWgsl(bvhLowers + uint(index) * 16u);
        const PxgPackedNodeHalf upper = pxgArenaLdPackedNodeHalfWgsl(bvhUppers + uint(index) * 16u);

        bool goDeeper = false;
        float t;
        if (pxgNodeIsLeaf(lower))
        {
            const uint tri = pxgNodeChild(lower);
            const PxgVec3 a = pxgArenaLdPxVec3At(vertices + pxgArenaU(triangles + (tri * 3u + 0u) * 4u) * 12u);
            const PxgVec3 b = pxgArenaLdPxVec3At(vertices + pxgArenaU(triangles + (tri * 3u + 1u) * 4u) * 12u);
            const PxgVec3 c = pxgArenaLdPxVec3At(vertices + pxgArenaU(triangles + (tri * 3u + 2u) * 4u) * 12u);

            float u, v, w;
            if (pxgIntersectRayTriTwoSidedWatertight(origin, dir, a, b, c, t, u, v, w))
            {
                float s = pxgRayTriangleSign(dir, a, b, c, true);
                if (t < 0.0f)
                {
                    t = -t;
                    s = -s;
                }
                if (t > 0.0f && t < closestT)
                {
                    closestT = t;
                    closestDotProduct = s;
                    closestPointOnTriangleEdge = u == 0.0f || v == 0.0f || w == 0.0f;
                }
            }
        }
        else
        {
            float tMax;
            if (pxgIntersectRayAABBFast(origin, rcpDir, pxgNodeXYZ(lower), pxgNodeXYZ(upper), t, tMax))
            {
                if (tMax < 0.0f)
                    t = -tMax;
                if (t < closestT)
                    goDeeper = true;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }

    return closestT < 3.402823466e+38f;
}

float pxgScWindingNumberWgsl(uint bvhRoot, uint bvhLowers, uint bvhUppers, uint bvhNumNodes,
    uint bvhMaxNodes, uint triangles, uint numTriangles, uint points, uint clusters, PxgVec3 queryPoint,
    inout int stack[PXG_SC_SDF_STACK_SIZE])
{
    float winding = 0.0f;

    if (bvhNumNodes == 0u)
        return winding;

    int index = int(pxgArenaU(bvhRoot));
    int count = 0;

    for (uint iter = 0u; iter < bvhMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = pxgArenaLdPackedNodeHalfWgsl(bvhLowers + uint(index) * 16u);
        const PxgPackedNodeHalf upper = pxgArenaLdPackedNodeHalfWgsl(bvhUppers + uint(index) * 16u);

        bool goDeeper;
        if (pxgNodeIsLeaf(lower))
        {
            const uint tri = triangles + 3u * pxgNodeChild(lower) * 4u;
            winding += pxgWindingNumberForTriangle(pxgArenaLdPxVec3At(points + pxgArenaU(tri + 0u) * 12u),
                pxgArenaLdPxVec3At(points + pxgArenaU(tri + 4u) * 12u),
                pxgArenaLdPxVec3At(points + pxgArenaU(tri + 8u) * 12u), queryPoint);
            goDeeper = false;
        }
        else
        {
            const PxgWindingClusterWgsl cluster =
                pxgArenaLdWindingClusterWgsl(clusters + pxgGetClusterIndex(index, numTriangles) * 32u);
            const float distSquared = pxgMagnitudeSquared(pxgClusterCentroid(pxgWindingClusterToOrigWgsl(cluster)) - queryPoint);
            const float threshold = 2.0f * cluster.mRadius;
            if (distSquared > threshold * threshold)
            {
                winding += pxgFirstOrderClusterApproximation(pxgClusterCentroid(pxgWindingClusterToOrigWgsl(cluster)),
                    cluster.mWeightedNormalSum, queryPoint);
                goDeeper = false;
            }
            else
            {
                goDeeper = true;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }

    return winding;
}

float pxgScClosestDistanceToPointCloudWgsl(uint bvhRoot, uint bvhLowers, uint bvhUppers, uint bvhNumNodes,
    uint bvhMaxNodes, PxgVec3 queryPoint, float initialClosestDistance,
    inout int stack[PXG_SC_SDF_STACK_SIZE])
{
    float closestDistance = initialClosestDistance;

    if (bvhNumNodes == 0u)
        return closestDistance;

    int index = int(pxgArenaU(bvhRoot));
    int count = 0;

    for (uint iter = 0u; iter < bvhMaxNodes; ++iter)
    {
        const PxgPackedNodeHalf lower = pxgArenaLdPackedNodeHalfWgsl(bvhLowers + uint(index) * 16u);
        const PxgPackedNodeHalf upper = pxgArenaLdPackedNodeHalfWgsl(bvhUppers + uint(index) * 16u);

        bool goDeeper = true;
        if (pxgDistancePointBoxSquared(pxgNodeXYZ(lower), pxgNodeXYZ(upper), queryPoint) >=
            closestDistance * closestDistance)
            goDeeper = false;

        if (goDeeper)
        {
            if (pxgNodeIsLeaf(lower))
            {
                const PxgVec3 point = 0.5f * (pxgNodeXYZ(lower) + pxgNodeXYZ(upper));

                const float distanceOffset = pxgGetDistanceOffset(upper);
                const float distSq = pxgMagnitudeSquared(queryPoint - point) +
                    distanceOffset * distanceOffset;
                if (distSq < closestDistance * closestDistance)
                    closestDistance = sqrt(distSq);

                goDeeper = false;
            }
        }

        if (goDeeper)
        {
            if (count < int(PXG_SC_SDF_STACK_SIZE))
                stack[count++] = int(pxgNodeChild(lower));
            index = int(pxgNodeChild(upper));
            continue;
        }
        if (count == 0)
            break;
        index = stack[--count];
    }
    return closestDistance;
}

[shader("compute")]
[numthreads(8, 8, 4)]
void sdfCalculateDenseGridHybrid(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgBvhTriangleMeshPackedWgsl mesh, uint windingNumberClusters,
    PxgGridQueryPointSamplerPackedWgsl samplerPacked, uint sizeX, uint sizeY, uint sizeZ, uint sdfData)
{
    const PxgGridQueryPointSampler sampler = pxgUnpackGridQueryPointSamplerWgsl(samplerPacked);
    int stackMem[PXG_SC_SDF_STACK_SIZE];

    const int x = int(groupId.x * 8u + groupThreadId.x);
    const int y = int(groupId.y * 8u + groupThreadId.y);
    const int z = int(groupId.z * 4u + groupThreadId.z);

    if (x < int(sizeX) && y < int(sizeY) && z < int(sizeZ))
    {
        const uint bvhRoot = mesh.mBvh.mRootNodeLo;
        const uint bvhLowers = mesh.mBvh.mNodeLowersLo;
        const uint bvhUppers = mesh.mBvh.mNodeUppersLo;
        const uint bvhNumNodes = mesh.mBvh.mNumNodes;
        const uint bvhMaxNodes = mesh.mBvh.mMaxNodes;
        const uint vertices = mesh.mVerticesLo;
        const uint triangles = mesh.mTrianglesLo;

        const uint rootNodeId = pxgArenaU(bvhRoot);
        const PxgVec3 meshBoundsMin = pxgNodeXYZ(pxgArenaLdPackedNodeHalfWgsl(bvhLowers + rootNodeId * 16u));
        const PxgVec3 meshBoundsMax = pxgNodeXYZ(pxgArenaLdPackedNodeHalfWgsl(bvhUppers + rootNodeId * 16u));

        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, x, y, z);

        const float closestDistanceSquared = pxgScClosestDistanceToTriangleMeshWgsl(bvhRoot, bvhLowers,
            bvhUppers, bvhNumNodes, bvhMaxNodes, triangles, vertices, p, stackMem);
        const float d = sqrt(closestDistanceSquared);

        float sign = 1.0f;

        bool repeatInsideTest = false;

        int parity = 0;
        const float threshold = 0.01f;
        float closestDotProduct;
        bool closestPointOnTriangleEdge;

        // x-axis
        if (pxgScTraceInteriorRayWgsl(bvhRoot, bvhLowers, bvhUppers, bvhNumNodes, bvhMaxNodes, vertices,
                triangles, p,
                pxgVec3(abs(p.x - meshBoundsMin.x) < abs(meshBoundsMax.x - p.x) ? -1.0f : 1.0f, 0.0f, 0.0f),
                stackMem, closestDotProduct, closestPointOnTriangleEdge))
        {
            if (closestDotProduct < 0.0f)
                parity++;
            if (closestPointOnTriangleEdge || abs(closestDotProduct) <= threshold)
                repeatInsideTest = true;
        }

        // y-axis
        if (!repeatInsideTest && pxgScTraceInteriorRayWgsl(bvhRoot, bvhLowers, bvhUppers, bvhNumNodes,
                bvhMaxNodes, vertices, triangles, p,
                pxgVec3(0.0f, abs(p.y - meshBoundsMin.y) < abs(meshBoundsMax.y - p.y) ? -1.0f : 1.0f, 0.0f),
                stackMem, closestDotProduct, closestPointOnTriangleEdge))
        {
            if (closestDotProduct < 0.0f)
                parity++;
            if (closestPointOnTriangleEdge || abs(closestDotProduct) <= threshold)
                repeatInsideTest = true;
        }

        // z-axis
        if (!repeatInsideTest && pxgScTraceInteriorRayWgsl(bvhRoot, bvhLowers, bvhUppers, bvhNumNodes,
                bvhMaxNodes, vertices, triangles, p,
                pxgVec3(0.0f, 0.0f, abs(p.z - meshBoundsMin.z) < abs(meshBoundsMax.z - p.z) ? -1.0f : 1.0f),
                stackMem, closestDotProduct, closestPointOnTriangleEdge))
        {
            if (closestDotProduct < 0.0f)
                parity++;
            if (closestPointOnTriangleEdge || abs(closestDotProduct) <= threshold)
                repeatInsideTest = true;
        }

        if (parity == 3)
            sign = -1.0f;
        else if (parity != 0)
            repeatInsideTest = true;

        if (repeatInsideTest)
        {
            const float windingNumber = pxgScWindingNumberWgsl(bvhRoot, bvhLowers, bvhUppers, bvhNumNodes,
                bvhMaxNodes, triangles, mesh.mNumTriangles, vertices, windingNumberClusters, p, stackMem);
            const bool inside = windingNumber > 0.5f;
            if (inside)
                sign = -1.0f;
        }

        pxgArenaSetF(sdfData + pxgIdx3D(uint(x), uint(y), uint(z), sizeX, sizeY) * 4u, d * sign);
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(8, 8, 4)]
void sdfCalculateDenseGridBlocks(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgBvhTriangleMeshPackedWgsl mesh, uint windingNumberClusters,
    PxgGridQueryPointSamplerPackedWgsl samplerPacked, uint sizeX, uint sizeY, uint sizeZ, uint sdfData, uint windingNumbers)
{
    const PxgGridQueryPointSampler sampler = pxgUnpackGridQueryPointSamplerWgsl(samplerPacked);
    int stackMem[PXG_SC_SDF_STACK_SIZE];

    const uint x = groupId.x * 8u + groupThreadId.x;
    const uint y = groupId.y * 8u + groupThreadId.y;
    const uint z = groupId.z * 4u + groupThreadId.z;

    if (x < sizeX && y < sizeY && z < sizeZ)
    {
        const uint bvhRoot = mesh.mBvh.mRootNodeLo;
        const uint bvhLowers = mesh.mBvh.mNodeLowersLo;
        const uint bvhUppers = mesh.mBvh.mNodeUppersLo;
        const uint bvhNumNodes = mesh.mBvh.mNumNodes;
        const uint bvhMaxNodes = mesh.mBvh.mMaxNodes;
        const uint vertices = mesh.mVerticesLo;
        const uint triangles = mesh.mTrianglesLo;

        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, int(x), int(y), int(z));

        const float closestDistanceSquared = pxgScClosestDistanceToTriangleMeshWgsl(bvhRoot, bvhLowers,
            bvhUppers, bvhNumNodes, bvhMaxNodes, triangles, vertices, p, stackMem);
        const float closestDistance = sqrt(closestDistanceSquared);

        const float windingNumber = pxgScWindingNumberWgsl(bvhRoot, bvhLowers, bvhUppers, bvhNumNodes,
            bvhMaxNodes, triangles, mesh.mNumTriangles, vertices, windingNumberClusters, p, stackMem);

        const uint resultIndex = pxgIdx3D(x, y, z, sizeX, sizeY);

        const bool inside = windingNumber > 0.5f;
        pxgArenaSetF(sdfData + resultIndex * 4u, (inside ? -1.0f : 1.0f) * closestDistance);

        if (windingNumbers != 0u)
            pxgArenaSetF(windingNumbers + resultIndex * 4u, windingNumber);
    }
}

[shader("compute")]
[numthreads(8, 8, 4)]
void sdfCalculateDenseGridPointCloud(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgBVHPackedWgsl bvh, PxgGridQueryPointSamplerPackedWgsl samplerPacked, uint sizeX, uint sizeY, uint sizeZ, uint sdfData)
{
    const PxgGridQueryPointSampler sampler = pxgUnpackGridQueryPointSamplerWgsl(samplerPacked);
    int stackMem[PXG_SC_SDF_STACK_SIZE];

    const uint x = groupId.x * 8u + groupThreadId.x;
    const uint y = groupId.y * 8u + groupThreadId.y;
    const uint z = groupId.z * 4u + groupThreadId.z;

    const int xi = int(groupId.x * 8u + groupThreadId.x);
    const int yi = int(groupId.y * 8u + groupThreadId.y);
    const int zi = int(groupId.z * 4u + groupThreadId.z);

    if (xi < int(sizeX) && yi < int(sizeY) && zi < int(sizeZ))
    {
        const uint cell = pxgIdx3D(uint(xi), uint(yi), uint(zi), sizeX, sizeY);
        const float prevSdfValue = asfloat(pxgArenaU(sdfData + cell * 4u));

        const PxgVec3 p = pxgGridSamplerGetPoint(sampler, xi, yi, zi);

        float d = pxgScClosestDistanceToPointCloudWgsl(bvh.mRootNodeLo, bvh.mNodeLowersLo,
            bvh.mNodeUppersLo, bvh.mNumNodes, bvh.mMaxNodes, p, abs(prevSdfValue), stackMem);

        if (d < abs(prevSdfValue))
        {
            if (prevSdfValue < 0.0f)
                d = -d;

            pxgArenaSetF(sdfData + cell * 4u, d);
        }
    }
}
#endif

#if PXG_WGSL
void pxgArenaStWindingClusterWgsl(uint w, PxgWindingClusterApproximation c)
{
    pxgArenaSetF(w + 0u, c.mCentroidTimesArea.x);
    pxgArenaSetF(w + 4u, c.mCentroidTimesArea.y);
    pxgArenaSetF(w + 8u, c.mCentroidTimesArea.z);
    pxgArenaSetF(w + 12u, c.mRadius);
    pxgArenaSetF(w + 16u, c.mWeightedNormalSum.x);
    pxgArenaSetF(w + 20u, c.mWeightedNormalSum.y);
    pxgArenaSetF(w + 24u, c.mWeightedNormalSum.z);
    pxgArenaSetF(w + 28u, c.mAreaSum);
}

PxgWindingClusterApproximation pxgCreateWindingClusterApproximationWgsl(uint vertices, uint triangle)
{
    const PxgVec3 triA = pxgArenaLdPxVec3At(vertices + pxgArenaU(triangle + 0u) * 12u);
    const PxgVec3 triB = pxgArenaLdPxVec3At(vertices + pxgArenaU(triangle + 4u) * 12u);
    const PxgVec3 triC = pxgArenaLdPxVec3At(vertices + pxgArenaU(triangle + 8u) * 12u);

    PxgWindingClusterApproximation result;
    result.mWeightedNormalSum = 0.5f * pxgTriangleNormal(triA, triB, triC);
    result.mAreaSum = pxgMagnitude(result.mWeightedNormalSum);
    result.mCentroidTimesArea = pxgTriangleCentroid(triA, triB, triC);
    result.mRadius = sqrt(max(max(pxgMagnitudeSquared(triA - result.mCentroidTimesArea),
        pxgMagnitudeSquared(triB - result.mCentroidTimesArea)),
        pxgMagnitudeSquared(triC - result.mCentroidTimesArea)));
    result.mCentroidTimesArea = result.mAreaSum * result.mCentroidTimesArea;
    return result;
}

void pxgScBuildHierarchyWgsl(int n, uint root, uint maxTreeDepth, uint deltas, uint numChildren,
    uint rangeLefts, uint rangeRights, uint lowers, uint uppers, uint blockDimX, uint gridDimX, uint tidX,
    uint bidX)
{
    int index = int(blockDimX * bidX + tidX);

    uint maxDepth = 0u;

    if (index < n)
    {
        const int internalOffset = n;

        while (true)
        {
            const int left = pxgArenaI(rangeLefts + uint(index) * 4u);
            const int right = pxgArenaI(rangeRights + uint(index) * 4u);

            if (left == 0 && right == n - 1)
            {
                pxgArenaSetI(root, index);
                pxgArenaSetU(maxTreeDepth, maxDepth);
                break;
            }

            int childCount = 0;

            int parent;

            if (left == 0 || (right != n - 1 && pxgArenaF(deltas + uint(right) * 4u) <
                    pxgArenaF(deltas + uint(left - 1) * 4u)))
            {
                parent = right + internalOffset;

                pxgArenaSetU(lowers + uint(parent) * 16u + 12u,
                    (pxgArenaU(lowers + uint(parent) * 16u + 12u) & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK));
                pxgArenaSetI(rangeLefts + uint(parent) * 4u, left);

                childCount = int(pxgArenaAtomicAddU(numChildren + uint(parent) * 4u, 1u));
            }
            else
            {
                parent = left + internalOffset - 1;

                pxgArenaSetU(uppers + uint(parent) * 16u + 12u,
                    (pxgArenaU(uppers + uint(parent) * 16u + 12u) & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK));
                pxgArenaSetI(rangeRights + uint(parent) * 4u, right);

                childCount = int(pxgArenaAtomicAddU(numChildren + uint(parent) * 4u, 1u));
            }


            if (childCount == 1)
            {
                ++maxDepth;

                const int leftChild = int(pxgNodeChild(pxgArenaLdPackedNodeHalfWgsl(lowers + uint(parent) * 16u)));
                const int rightChild = int(pxgNodeChild(pxgArenaLdPackedNodeHalfWgsl(uppers + uint(parent) * 16u)));

                const PxgPackedNodeHalf lowerLeft = pxgArenaLdPackedNodeHalfWgsl(lowers + uint(leftChild) * 16u);
                const PxgVec3 leftLower = pxgNodeXYZ(lowerLeft);
                const PxgVec3 leftUpper = pxgNodeXYZ(pxgArenaLdPackedNodeHalfWgsl(uppers + uint(leftChild) * 16u));

                const PxgPackedNodeHalf lowerRight = pxgArenaLdPackedNodeHalfWgsl(lowers + uint(rightChild) * 16u);
                const PxgVec3 rightLower = pxgNodeXYZ(lowerRight);
                const PxgVec3 rightUpper = pxgNodeXYZ(pxgArenaLdPackedNodeHalfWgsl(uppers + uint(rightChild) * 16u));

                const PxgVec3 lower = pxgMinimum(leftLower, rightLower);
                const PxgVec3 upper = pxgMaximum(leftUpper, rightUpper);

                pxgArenaStPackedNodeHalfWgsl(lowers + uint(parent) * 16u, pxgMakeNode(lower, leftChild, false));
                pxgArenaStPackedNodeHalfWgsl(uppers + uint(parent) * 16u, pxgMakeNode(upper, rightChild, false));

                index = parent;
            }
            else
            {
                break;
            }
        }
    }
}

void pxgScBuildHierarchyAndWindingClustersWgsl(int n, uint root, uint maxTreeDepth, uint deltas,
    uint numChildren, uint rangeLefts, uint rangeRights, uint lowers, uint uppers, uint clusters, uint vertices,
    uint indices, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    int index = int(blockDimX * bidX + tidX);

    uint maxDepth = 0u;

    if (index < n)
    {
        const int internalOffset = n;

        while (true)
        {
            const int left = pxgArenaI(rangeLefts + uint(index) * 4u);
            const int right = pxgArenaI(rangeRights + uint(index) * 4u);

            if (left == 0 && right == n - 1)
            {
                pxgArenaSetI(root, index);
                pxgArenaSetU(maxTreeDepth, maxDepth);
                break;
            }

            int childCount = 0;

            int parent;

            if (left == 0 || (right != n - 1 && pxgArenaF(deltas + uint(right) * 4u) <
                    pxgArenaF(deltas + uint(left - 1) * 4u)))
            {
                parent = right + internalOffset;

                pxgArenaSetU(lowers + uint(parent) * 16u + 12u,
                    (pxgArenaU(lowers + uint(parent) * 16u + 12u) & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK));
                pxgArenaSetI(rangeLefts + uint(parent) * 4u, left);

                childCount = int(pxgArenaAtomicAddU(numChildren + uint(parent) * 4u, 1u));
            }
            else
            {
                parent = left + internalOffset - 1;

                pxgArenaSetU(uppers + uint(parent) * 16u + 12u,
                    (pxgArenaU(uppers + uint(parent) * 16u + 12u) & PXG_NODE_LEAF_BIT) |
                    (uint(index) & PXG_NODE_CHILD_MASK));
                pxgArenaSetI(rangeRights + uint(parent) * 4u, right);

                childCount = int(pxgArenaAtomicAddU(numChildren + uint(parent) * 4u, 1u));
            }


            if (childCount == 1)
            {
                ++maxDepth;

                const int leftChild = int(pxgNodeChild(pxgArenaLdPackedNodeHalfWgsl(lowers + uint(parent) * 16u)));
                const int rightChild = int(pxgNodeChild(pxgArenaLdPackedNodeHalfWgsl(uppers + uint(parent) * 16u)));

                const PxgPackedNodeHalf lowerLeft = pxgArenaLdPackedNodeHalfWgsl(lowers + uint(leftChild) * 16u);
                const PxgVec3 leftLower = pxgNodeXYZ(lowerLeft);
                const PxgVec3 leftUpper = pxgNodeXYZ(pxgArenaLdPackedNodeHalfWgsl(uppers + uint(leftChild) * 16u));

                const PxgPackedNodeHalf lowerRight = pxgArenaLdPackedNodeHalfWgsl(lowers + uint(rightChild) * 16u);
                const PxgVec3 rightLower = pxgNodeXYZ(lowerRight);
                const PxgVec3 rightUpper = pxgNodeXYZ(pxgArenaLdPackedNodeHalfWgsl(uppers + uint(rightChild) * 16u));

                const PxgVec3 lower = pxgMinimum(leftLower, rightLower);
                const PxgVec3 upper = pxgMaximum(leftUpper, rightUpper);

                pxgArenaStPackedNodeHalfWgsl(lowers + uint(parent) * 16u, pxgMakeNode(lower, leftChild, false));
                pxgArenaStPackedNodeHalfWgsl(uppers + uint(parent) * 16u, pxgMakeNode(upper, rightChild, false));

                const PxgWindingClusterApproximation approxLeft = pxgNodeIsLeaf(lowerLeft)
                    ? pxgCreateWindingClusterApproximationWgsl(vertices,
                        indices + 3u * uint(pxgNodeChild(lowerLeft)) * 4u)
                    : pxgWindingClusterToOrigWgsl(pxgArenaLdWindingClusterWgsl(clusters +
                        uint(pxgGetClusterIndex(leftChild, uint(n))) * 32u));
                const PxgWindingClusterApproximation approxRight = pxgNodeIsLeaf(lowerRight)
                    ? pxgCreateWindingClusterApproximationWgsl(vertices,
                        indices + 3u * uint(pxgNodeChild(lowerRight)) * 4u)
                    : pxgWindingClusterToOrigWgsl(pxgArenaLdWindingClusterWgsl(clusters +
                        uint(pxgGetClusterIndex(rightChild, uint(n))) * 32u));
                PxgWindingClusterApproximation combined;
                pxgCombineClusters(approxLeft, approxRight, combined);
                pxgArenaStWindingClusterWgsl(clusters + uint(pxgGetClusterIndex(parent, uint(n))) * 32u, combined);

                index = parent;
            }
            else
            {
                break;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhBuildHierarchy(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    int n, uint root, uint maxTreeDepth, uint deltas, uint numChildren, uint rangeLefts, uint rangeRights,
    uint lowers, uint uppers)
{
    pxgScBuildHierarchyWgsl(n, root, maxTreeDepth, deltas, numChildren, rangeLefts, rangeRights, lowers, uppers,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bvhBuildHierarchyAndWindingClusters(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    int n, uint root, uint maxTreeDepth, uint deltas, uint numChildren, uint rangeLefts, uint rangeRights,
    uint lowers, uint uppers, uint clusters, uint vertices, uint indices)
{
    pxgScBuildHierarchyAndWindingClustersWgsl(n, root, maxTreeDepth, deltas, numChildren, rangeLefts,
        rangeRights, lowers, uppers, clusters, vertices, indices, blockDimX, gridDimX, groupThreadId.x,
        groupId.x);
}
#endif
