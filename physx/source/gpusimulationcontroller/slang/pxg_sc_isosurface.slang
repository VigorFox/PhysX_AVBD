// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/isosurfaceExtraction.cu
// (34 entry points: 17 dense + 17 sparse variants).
//
// The reference templates every kernel body over the dense and sparse grid
// data types. Slang generics do not allow unconstrained member access, so the
// bodies are emitted twice (dense and sparse) with a `` suffix on the
// shared helpers; the grid accessors (`pxgOutOfRange`, `pxgGetGridValue`, ...)
// are overloaded on the grid type.
//
// Portability notes:
//   * `__constant__` tables live in pxg_sc_marching_cubes.slang as
//     `static const`.
//   * `atomicMin` on a float becomes a compare-and-swap loop
//     (`pxgAtomicMinFloat`); SPIR-V has no float min.
//   * `__frsqrt_rn` becomes `rsqrt`.

#include "pxg_sc_runtime.slang"
#include "pxg_sc_marching_cubes.slang"

float pxgScDenseDotXYZ(float4 l, PxVec3 r) { return l.x * r.x + l.y * r.y + l.z * r.z; }

float pxgScDenseDotProduct(float4 l, float4 r) { return l.x * r.x + l.y * r.y + l.z * r.z + l.w * r.w; }

float4 pxgScDenseScaleW(float4 v, float s)
{
    v.w *= s;
    return v;
}

PxVec3 pxgScDenseNormalize3(PxVec3 v)
{
    const float m = pxgMagnitude(v);
    if (m > 0.0f)
        v = v / m;
    return v;
}

PxVec4 pxgScDenseNormalize4(PxVec4 v)
{
    const float s = 1.0f / max(1e-6f, sqrt(v.x * v.x + v.y * v.y + v.z * v.z));
    return pxgVec4(s * v.x, s * v.y, s * v.z, v.w);
}

float pxgScDenseApproxAcos(float x)
{
    return max(0.0f, (-0.69813170079773212f * x * x - 0.87266462599716477f) * x + 1.5707963267948966f);
}

float pxgScDenseAngle(PxVec3 v1, PxVec3 v2)
{
    return pxgScDenseApproxAcos(pxgDot(v1, v2) * rsqrt(pxgMagnitudeSquared(v1) * pxgMagnitudeSquared(v2)));
}

float pxgScDenseAreaTimes2(PxVec3 v1, PxVec3 v2) { return pxgMagnitude(pxgCross(v1, v2)); }

// ===========================================================================
// computeParticleDensityUsingSDF

void pxgScDenseComputeParticleDensityUsingSDF(PxDenseGridData grid, float kernelSize, PxVec4* deviceParticlePos,
    int numParticles, uint* phases, uint validPhaseMask, uint* activeIndices, float4* anisotropy1,
    float4* anisotropy2, float4* anisotropy3, float anisotropyFactor, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (activeIndices != 0)
        pNr = int(activeIndices[pNr]);

    if (phases != 0 && !((phases[pNr] & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(deviceParticlePos[pNr]);
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(grid, p);

    if (pxgOutOfBounds(grid, xyz))
        return;

    anisotropyFactor = 1.0f / anisotropyFactor;
    float4 e1 = anisotropy1 != 0 ? pxgScDenseScaleW(anisotropy1[pNr], anisotropyFactor) : float4(1, 0, 0, 1);
    float4 e2 = anisotropy2 != 0 ? pxgScDenseScaleW(anisotropy2[pNr], anisotropyFactor) : float4(0, 1, 0, 1);
    float4 e3 = anisotropy3 != 0 ? pxgScDenseScaleW(anisotropy3[pNr], anisotropyFactor) : float4(0, 0, 1, 1);

    float4 xTransformInv = float4(e1.x / e1.w, e1.y / e1.w, e1.z / e1.w, 0.0f);
    float4 yTransformInv = float4(e2.x / e2.w, e2.y / e2.w, e2.z / e2.w, 0.0f);
    float4 zTransformInv = float4(e3.x / e3.w, e3.y / e3.w, e3.z / e3.w, 0.0f);

    xTransformInv.w = -pxgScDenseDotXYZ(xTransformInv, p);
    yTransformInv.w = -pxgScDenseDotXYZ(yTransformInv, p);
    zTransformInv.w = -pxgScDenseDotXYZ(zTransformInv, p);

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float scale = 1.0f;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(ceil((p.x - kernelSize) * invDx)));
    const int upperX = min(xyz.x + upper, int(floor((p.x + kernelSize) * invDx)));
    const int lowerY = max(xyz.y - lower, int(ceil((p.y - kernelSize) * invDx)));
    const int upperY = min(xyz.y + upper, int(floor((p.y + kernelSize) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(ceil((p.z - kernelSize) * invDx)));
    const int upperZ = min(xyz.z + upper, int(floor((p.z + kernelSize) * invDx)));

    for (int zi = lowerZ; zi <= upperZ; zi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int xi = lowerX; xi <= upperX; xi++)
            {
                float4 worldPos = float4(float(xi) * dx, float(yi) * dx, float(zi) * dx, 1.0f);

                PxVec3 localPos = pxgVec3(pxgScDenseDotProduct(xTransformInv, worldPos),
                    pxgScDenseDotProduct(yTransformInv, worldPos), pxgScDenseDotProduct(zTransformInv, worldPos));
                const float distance = scale * pxgMagnitude(localPos);

                const float v = distance - kernelSize;

                if (v < 0.0f)
                {
                    const uint cellNr = pxgGetCellIndexSafe(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;
                    if (v < density[cellNr])
                        pxgAtomicMinFloat(&density[cellNr], v);
                }
            }
        }
    }
}

// ===========================================================================
// computeParticleDensity

void pxgScDenseComputeParticleDensity(PxDenseGridData grid, float kernelSize, float restDensity, PxVec4* deviceParticlePos,
    int numParticles, uint* phases, uint validPhaseMask, float* density, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (phases != 0 && !((phases[pNr] & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(deviceParticlePos[pNr]);
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(grid, p);

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float h = kernelSize;
    const float h2 = h * h;
    const float kernelScale = 315.0f / (64.0f * 3.14159265f * h2 * h2 * h2 * h2 * h) / restDensity;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(floor((p.x - h) * invDx)));
    const int upperX = min(xyz.x + upper, int(ceil((p.x + h) * invDx)));
    const int lowerY = max(xyz.y - lower, int(floor((p.y - h) * invDx)));
    const int upperY = min(xyz.y + upper, int(ceil((p.y + h) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(floor((p.z - h) * invDx)));
    const int upperZ = min(xyz.z + upper, int(ceil((p.z + h) * invDx)));

    for (int xi = lowerX; xi <= upperX; xi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int zi = lowerZ; zi <= upperZ; zi++)
            {
                PxVec3 cellPos = pxgVec3(float(xi) * dx, float(yi) * dx, float(zi) * dx);
                PxVec3 r = p - cellPos;
                const float r2 = pxgMagnitudeSquared(r);
                if (r2 < h2)
                {
                    const uint cellNr = pxgGetCellIndexSafe(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;

                    float w = (h2 - r2);
                    w = kernelScale * w * w * w;

                    pxgRedAddGlobal(&density[cellNr], w);
                }
            }
        }
    }
}

// ===========================================================================
// countCellVerts

void pxgScDenseCountCellVerts(PxDenseGridData grid, uint* firstCellVert, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellVert[threadIndex] = 0u;

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    firstCellVert[threadIndex] = uint(num);
}

// ===========================================================================
// countCellVertsDC

void pxgScDenseCountCellVertsDC(PxDenseGridData grid, uint* firstCellVert, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellVert[threadIndex] = 0u;

    if (pxgOutOfBounds(grid, xyz))
        return;

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValue(grid, density, xyz, x, y, z);

    uint counter = 0u;
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }

    if (counter > 0u)
        counter = 1u;

    firstCellVert[threadIndex] = counter;
}

// ===========================================================================
// createVerts

void pxgScDenseCreateVerts(PxDenseGridData grid, uint* firstCellVert, uint* numVerticesNumIndices, uint maxVerts,
    PxVec4* verts, float threshold, float* density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, firstCellVert[threadIndex]);

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    uint first = firstCellVert[threadIndex];

    PxVec3 p = pxgGetLocation(grid, xyz);

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);
    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);

    uint encoded = first;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
        {
            const float t = (d != d0) ? clamp((threshold - d0) / (d - d0), 0.0f, 1.0f) : 0.5f;
            const uint id = first++;

            encoded |= 1u << uint(29 + dim);

            PxVec3 off = pxgVec3Zero();
            pxgSet(off, uint(dim), t * grid.mGridParams.gridSpacing);

            if (id < maxVerts)
                verts[id] = pxgVec4(p.x + off.x, p.y + off.y, p.z + off.z, 0.0f);
        }
    }
    firstCellVert[threadIndex] = encoded;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, first);
}

// ===========================================================================
// createVertsDC

void pxgScDenseCreateVertsDC(PxDenseGridData grid, uint* firstCellVert, uint* numVerticesNumIndices, uint maxVerts,
    PxVec4* verts, float threshold, float* density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, firstCellVert[threadIndex]);

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    const uint id = firstCellVert[threadIndex];
    if (!pxgIsLastCell(grid, threadIndex) && id == firstCellVert[threadIndex + 1])
        return;

    PxVec3 p = pxgGetLocation(grid, xyz);

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValue(grid, density, xyz, x, y, z);

    uint counter = 0u;
    PxVec3 sum = pxgVec3Zero();
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(a), float(b), t);
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(b), t, float(a));
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(t, float(a), float(b));
                ++counter;
            }
        }
    p = p + sum * (grid.mGridParams.gridSpacing / float(counter));

    if (counter > 0u)
        verts[id] = pxgVec4(p.x, p.y, p.z, 0.0f);

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, id + 1u);
}

// ===========================================================================
// Marching cubes triangle construction.

uint pxgScDenseGetDecodedId(uint encoded, uint dim)
{
    if ((encoded & (1u << (29u + dim))) == 0u)
        return 0xFFFFFFFFu;

    uint id = encoded & 0x1FFFFFFFu;
    if (dim > 0u && (encoded & (1u << 29u)) != 0u)
        id++;
    if (dim > 1u && (encoded & (1u << 30u)) != 0u)
        id++;
    return id;
}

bool pxgScDenseConstructTriangle(PxDenseGridData grid, uint* firstCellVert, uint maxVerts, uint maxTriIds, int4 xyz, int i,
    uint firstIn, uint firstOut, inout int buffer[3], bool hasBuffer)
{
    for (int j = 0; j < 3; ++j)
    {
        const int eid = marchingCubesIds[firstIn + uint(i + j)];
        const int edgeNr = marchingCubesEdgeLocations[eid][3];
        const uint nr = pxgGetCellIndex(grid, xyz, marchingCubesEdgeLocations[eid][0],
            marchingCubesEdgeLocations[eid][1], marchingCubesEdgeLocations[eid][2], false);
        if (nr == PXG_EMPTY_SUBGRID)
            return false;
        const uint id = pxgScDenseGetDecodedId(firstCellVert[nr], uint(edgeNr));
        if (id >= maxVerts || firstOut + uint(j) >= maxTriIds)
            return false;
        if (hasBuffer)
            buffer[j] = int(id);
    }
    return true;
}

// ===========================================================================
// countTriIds

void pxgScDenseCountTriIds(PxDenseGridData grid, uint* firstCellTriId, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellTriId[threadIndex] = 0u;
    if (pxgOutOfBounds(grid, xyz))
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValue(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int counter = 0;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScDenseConstructTriangle(grid, (uint*)0, 0xffffffffu, 0xffffffffu, xyz, i, uint(firstIn), 0u,
                buffer, false))
            continue;
        counter += 3;
    }

    firstCellTriId[threadIndex] = uint(counter);
}

// ===========================================================================
// countTriIdsDC

void pxgScDenseCountTriIdsDC(PxDenseGridData grid, uint* firstCellTriId, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellTriId[threadIndex] = 0u;

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    firstCellTriId[threadIndex] = uint(2 * 3 * num);
}

// ===========================================================================
// createTriIds

void pxgScDenseCreateTriIds(PxDenseGridData grid, uint* firstCellVert, uint* firstCellTriId, uint* numVerticesNumIndices,
    uint* triIds, uint maxVerts, uint maxTriIds, float threshold, float* density, bool flipTriangleOrientation,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstCellTriId[threadIndex]);

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    uint firstOut = firstCellTriId[threadIndex];
    if (!pxgIsLastCell(grid, threadIndex) && firstOut == firstCellTriId[threadIndex + 1])
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValue(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScDenseConstructTriangle(grid, firstCellVert, maxVerts, maxTriIds, xyz, i, uint(firstIn), firstOut,
                buffer, true))
            continue;
        if (flipTriangleOrientation)
        {
            for (int j = 2; j >= 0; --j)
                triIds[firstOut++] = uint(buffer[j]);
        }
        else
        {
            for (int j = 0; j < 3; ++j)
                triIds[firstOut++] = uint(buffer[j]);
        }
    }

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstOut);
}

// ===========================================================================
// Dual contouring triangle construction.

static const int pxgScDenseOffsets[3][3][3] = { { { 0, -1, 0 }, { 0, -1, -1 }, { 0, 0, -1 } },
    { { 0, 0, -1 }, { -1, 0, -1 }, { -1, 0, 0 } }, { { -1, 0, 0 }, { -1, -1, 0 }, { 0, -1, 0 } } };

static const int pxgScDenseProjections[3][2] = { { 1, 2 }, { 2, 0 }, { 0, 1 } };

float pxgScDenseDirectionSign(int principalDirection, PxVec3 start, PxVec3 middle, PxVec3 end)
{
    const float a0 = pxgGet(middle, uint(pxgScDenseProjections[principalDirection][0])) -
        pxgGet(start, uint(pxgScDenseProjections[principalDirection][0]));
    const float a1 = pxgGet(middle, uint(pxgScDenseProjections[principalDirection][1])) -
        pxgGet(start, uint(pxgScDenseProjections[principalDirection][1]));

    const float b0 = pxgGet(end, uint(pxgScDenseProjections[principalDirection][0])) -
        pxgGet(middle, uint(pxgScDenseProjections[principalDirection][0]));
    const float b1 = pxgGet(end, uint(pxgScDenseProjections[principalDirection][1])) -
        pxgGet(middle, uint(pxgScDenseProjections[principalDirection][1]));

    return a0 * b1 - a1 * b0;
}

int pxgScDenseIndexOfConcaveCorner(int principalDirection, PxVec3 a, PxVec3 b, PxVec3 c, PxVec3 d)
{
    float minimum = 0.0f;
    int result = -1;
    float s = pxgScDenseDirectionSign(principalDirection, a, b, c);
    if (s <= minimum)
    {
        minimum = s;
        result = 1;
    }
    s = pxgScDenseDirectionSign(principalDirection, b, c, d);
    if (s <= minimum)
    {
        minimum = s;
        result = 2;
    }
    s = pxgScDenseDirectionSign(principalDirection, c, d, a);
    if (s <= minimum)
    {
        minimum = s;
        result = 3;
    }
    s = pxgScDenseDirectionSign(principalDirection, d, a, b);
    if (s <= minimum)
    {
        minimum = s;
        result = 0;
    }
    return result;
}

void pxgScDenseCreateTriIdsDC(PxDenseGridData grid, uint* firstCellVert, uint* firstCellTriId, uint* numVerticesNumIndices,
    PxVec4* verts, uint* triIds, uint maxVerts, uint maxTriIds, float threshold, float* density,
    bool flipTriangleOrientation, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstCellTriId[threadIndex]);

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);

    uint firstOut = firstCellTriId[threadIndex];

    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);
    int buffer[4];
    buffer[0] = int(firstCellVert[threadIndex]);
    const PxVec3 v0 = pxgLoad3(verts[buffer[0]]);
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        const bool b1 = d0 <= threshold && d >= threshold;
        const bool b2 = d <= threshold && d0 >= threshold;
        if (b1 || b2)
        {
            const bool flip = flipTriangleOrientation == b1;

            bool skip = false;
            for (int i = 0; i < 3; ++i)
            {
                const uint id = pxgGetCellIndexSafe(grid, xyz, pxgScDenseOffsets[dim][i][0], pxgScDenseOffsets[dim][i][1],
                    pxgScDenseOffsets[dim][i][2], false);
                if (id == PXG_EMPTY_SUBGRID)
                    skip = true;
                buffer[i + 1] = int(firstCellVert[id]);
            }
            if (skip)
                continue;

            bool anyOutOfRange = false;
            for (int i = 0; i < 4; ++i)
                if (buffer[i] >= int(maxVerts))
                    anyOutOfRange = true;
            if (anyOutOfRange)
                continue;

            const int shift = max(0, pxgScDenseIndexOfConcaveCorner(dim, v0, pxgLoad3(verts[buffer[1]]),
                pxgLoad3(verts[buffer[2]]), pxgLoad3(verts[buffer[3]]))) % 2;

            for (int i = 0; i < 2; ++i)
            {
                if (firstOut + 3u >= maxTriIds)
                    break;

                triIds[firstOut++] = uint(buffer[shift]);
                if (flip)
                {
                    for (int j = 2; j >= 1; --j)
                        triIds[firstOut++] = uint(buffer[(i + j + shift) % 4]);
                }
                else
                {
                    for (int j = 1; j < 3; ++j)
                        triIds[firstOut++] = uint(buffer[(i + j + shift) % 4]);
                }
            }
        }
    }

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstOut);
}

// ===========================================================================
// Smoothing / normals.

void pxgScDenseSmoothNormals(PxVec4* normals, PxVec4* smoothingBuffer, uint* triIds, uint* numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = numVerticesNumIndices[1] / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(triIds[3 * triNr]);
        const int id1 = int(triIds[3 * triNr + 1]);
        const int id2 = int(triIds[3 * triNr + 2]);

        const PxVec3 n0 = pxgLoad3(normals[id0]);
        const PxVec3 n1 = pxgLoad3(normals[id1]);
        const PxVec3 n2 = pxgLoad3(normals[id2]);

        const PxVec3 n = pxgScDenseNormalize3(n0 + n1 + n2);

        pxgAtomicAdd3((PxgVec3*)&smoothingBuffer[id0], n);
        pxgAtomicAdd3((PxgVec3*)&smoothingBuffer[id1], n);
        pxgAtomicAdd3((PxgVec3*)&smoothingBuffer[id2], n);
    }
}

void pxgScDenseSmoothNormalsNormalize(PxVec4* normals, PxVec4* smoothingBuffer, uint* numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numVertices = numVerticesNumIndices[0];

    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
    {
        normals[vNr] = pxgScDenseNormalize4(smoothingBuffer[vNr]);
        smoothingBuffer[vNr] = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

void pxgScDenseComputeNormals(PxVec4* verts, PxVec4* normals, uint* triIds, uint* numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = numVerticesNumIndices[1] / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(triIds[3 * triNr]);
        const int id1 = int(triIds[3 * triNr + 1]);
        const int id2 = int(triIds[3 * triNr + 2]);

        const PxVec3 p0 = pxgLoad3(verts[id0]);
        const PxVec3 p1 = pxgLoad3(verts[id1]);
        const PxVec3 p2 = pxgLoad3(verts[id2]);
        const PxVec3 n = pxgCross(p1 - p0, p2 - p0);

        pxgAtomicAdd3((PxgVec3*)&normals[id0], n);
        pxgAtomicAdd3((PxgVec3*)&normals[id1], n);
        pxgAtomicAdd3((PxgVec3*)&normals[id2], n);
    }
}

void pxgScDenseNormalizeNormals(PxVec4* normals, uint* numVerticesNumIndices, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    const uint numVertices = numVerticesNumIndices[0];
    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
        normals[vNr] = pxgScDenseNormalize4(normals[vNr]);
}

void pxgScDenseGridFilterGauss(PxDenseGridData grid, float* source, float* destination, float neighborWeight,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    float w[3];
    w[0] = neighborWeight;
    w[1] = 1.0f;
    w[2] = w[0];

    float weightSum = 0.0f;
    float m = 0.0f;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
            {
                const float weight = w[x + 1] * w[y + 1] * w[z + 1];
                weightSum += weight;
                m += weight * pxgGetGridValueSafe(grid, source, xyz, x, y, z);
            }

    destination[threadIndex] = m / weightSum;
}

void pxgScDenseGridFilterDilateErode(PxDenseGridData grid, float* source, float* destination, float sign, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    float m = sign * source[threadIndex];
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
                m = max(m, sign * pxgGetGridValueSafe(grid, source, xyz, x, y, z));

    destination[threadIndex] = sign * m;
}

// ===========================================================================
// Entry points.

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_ComputeParticleDensityUsingSDF(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxVec4* deviceParticlePos, int numParticles, uint* phases, uint validPhaseMask,
    PxIsosurfaceExtractionData data, uint* activeIndices, float4* anisotropy1, float4* anisotropy2,
    float4* anisotropy3, float anisotropyFactor)
{
    pxgScDenseComputeParticleDensityUsingSDF(data.mGrid, data.kernelSize, deviceParticlePos, numParticles, phases,
        validPhaseMask, activeIndices, anisotropy1, anisotropy2, anisotropy3, anisotropyFactor,
        data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_ComputeParticleDensity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxVec4* deviceParticlePos, int numParticles, uint* phases, uint validPhaseMask, PxIsosurfaceExtractionData data)
{
    pxgScDenseComputeParticleDensity(data.mGrid, data.kernelSize, data.restDensity, deviceParticlePos, numParticles,
        phases, validPhaseMask, data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountCellVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseCountCellVerts(data.mGrid, data.firstCellVert, data.threshold, data.buffer[data.swapState],
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountCellVertsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseCountCellVertsDC(data.mGrid, data.firstCellVert, data.threshold, data.buffer[data.swapState],
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseCreateVerts(data.mGrid, data.firstCellVert, data.numVerticesNumIndices, data.maxVerts, data.verts,
        data.threshold, data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateVertsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseCreateVertsDC(data.mGrid, data.firstCellVert, data.numVerticesNumIndices, data.maxVerts, data.verts,
        data.threshold, data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountTriIds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseCountTriIds(data.mGrid, (uint*)data.buffer[1u - data.swapState], data.threshold,
        data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountTriIdsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseCountTriIdsDC(data.mGrid, (uint*)data.buffer[1u - data.swapState], data.threshold,
        data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateTriIds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data, bool flipTriangleOrientation)
{
    pxgScDenseCreateTriIds(data.mGrid, data.firstCellVert, (uint*)data.buffer[1u - data.swapState],
        data.numVerticesNumIndices, data.triIds, data.maxVerts, data.maxTriIds, data.threshold,
        data.buffer[data.swapState], flipTriangleOrientation, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateTriIdsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data, bool flipTriangleOrientation)
{
    pxgScDenseCreateTriIdsDC(data.mGrid, data.firstCellVert, (uint*)data.buffer[1u - data.swapState],
        data.numVerticesNumIndices, data.verts, data.triIds, data.maxVerts, data.maxTriIds, data.threshold,
        data.buffer[data.swapState], flipTriangleOrientation, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_SmoothNormals(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseSmoothNormals(data.normals, data.smoothingBuffer, data.triIds, data.numVerticesNumIndices, blockDimX,
        gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_SmoothNormalsNormalize(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxIsosurfaceExtractionData data)
{
    pxgScDenseSmoothNormalsNormalize(data.normals, data.smoothingBuffer, data.numVerticesNumIndices, blockDimX,
        gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_ComputeNormals(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseComputeNormals(data.verts, data.normals, data.triIds, data.numVerticesNumIndices, blockDimX,
        gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_NormalizeNormals(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data)
{
    pxgScDenseNormalizeNormals(data.normals, data.numVerticesNumIndices, blockDimX, gridDimX, groupThreadId.x,
        groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_GridFilterGauss(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionData data, float neighborWeight)
{
    pxgScDenseGridFilterGauss(data.mGrid, data.buffer[data.swapState], data.buffer[1u - data.swapState],
        neighborWeight, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_GridFilterDilateErode(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxIsosurfaceExtractionData data, float sign)
{
    pxgScDenseGridFilterDilateErode(data.mGrid, data.buffer[data.swapState], data.buffer[1u - data.swapState], sign,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/isosurfaceExtraction.cu
// (34 entry points: 17 dense + 17 sparse variants).
//
// The reference templates every kernel body over the dense and sparse grid
// data types. Slang generics do not allow unconstrained member access, so the
// bodies are emitted twice (dense and sparse) with a `` suffix on the
// shared helpers; the grid accessors (`pxgOutOfRange`, `pxgGetGridValue`, ...)
// are overloaded on the grid type.
//
// Portability notes:
//   * `__constant__` tables live in pxg_sc_marching_cubes.slang as
//     `static const`.
//   * `atomicMin` on a float becomes a compare-and-swap loop
//     (`pxgAtomicMinFloat`); SPIR-V has no float min.
//   * `__frsqrt_rn` becomes `rsqrt`.

#include "pxg_sc_runtime.slang"
#include "pxg_sc_marching_cubes.slang"

float pxgScSparseDotXYZ(float4 l, PxVec3 r) { return l.x * r.x + l.y * r.y + l.z * r.z; }

float pxgScSparseDotProduct(float4 l, float4 r) { return l.x * r.x + l.y * r.y + l.z * r.z + l.w * r.w; }

float4 pxgScSparseScaleW(float4 v, float s)
{
    v.w *= s;
    return v;
}

PxVec3 pxgScSparseNormalize3(PxVec3 v)
{
    const float m = pxgMagnitude(v);
    if (m > 0.0f)
        v = v / m;
    return v;
}

PxVec4 pxgScSparseNormalize4(PxVec4 v)
{
    const float s = 1.0f / max(1e-6f, sqrt(v.x * v.x + v.y * v.y + v.z * v.z));
    return pxgVec4(s * v.x, s * v.y, s * v.z, v.w);
}

float pxgScSparseApproxAcos(float x)
{
    return max(0.0f, (-0.69813170079773212f * x * x - 0.87266462599716477f) * x + 1.5707963267948966f);
}

float pxgScSparseAngle(PxVec3 v1, PxVec3 v2)
{
    return pxgScSparseApproxAcos(pxgDot(v1, v2) * rsqrt(pxgMagnitudeSquared(v1) * pxgMagnitudeSquared(v2)));
}

float pxgScSparseAreaTimes2(PxVec3 v1, PxVec3 v2) { return pxgMagnitude(pxgCross(v1, v2)); }

// ===========================================================================
// computeParticleDensityUsingSDF

void pxgScSparseComputeParticleDensityUsingSDF(PxSparseGridData grid, float kernelSize, PxVec4* deviceParticlePos,
    int numParticles, uint* phases, uint validPhaseMask, uint* activeIndices, float4* anisotropy1,
    float4* anisotropy2, float4* anisotropy3, float anisotropyFactor, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (activeIndices != 0)
        pNr = int(activeIndices[pNr]);

    if (phases != 0 && !((phases[pNr] & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(deviceParticlePos[pNr]);
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(grid, p);

    if (pxgOutOfBounds(grid, xyz))
        return;

    anisotropyFactor = 1.0f / anisotropyFactor;
    float4 e1 = anisotropy1 != 0 ? pxgScSparseScaleW(anisotropy1[pNr], anisotropyFactor) : float4(1, 0, 0, 1);
    float4 e2 = anisotropy2 != 0 ? pxgScSparseScaleW(anisotropy2[pNr], anisotropyFactor) : float4(0, 1, 0, 1);
    float4 e3 = anisotropy3 != 0 ? pxgScSparseScaleW(anisotropy3[pNr], anisotropyFactor) : float4(0, 0, 1, 1);

    float4 xTransformInv = float4(e1.x / e1.w, e1.y / e1.w, e1.z / e1.w, 0.0f);
    float4 yTransformInv = float4(e2.x / e2.w, e2.y / e2.w, e2.z / e2.w, 0.0f);
    float4 zTransformInv = float4(e3.x / e3.w, e3.y / e3.w, e3.z / e3.w, 0.0f);

    xTransformInv.w = -pxgScSparseDotXYZ(xTransformInv, p);
    yTransformInv.w = -pxgScSparseDotXYZ(yTransformInv, p);
    zTransformInv.w = -pxgScSparseDotXYZ(zTransformInv, p);

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float scale = 1.0f;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(ceil((p.x - kernelSize) * invDx)));
    const int upperX = min(xyz.x + upper, int(floor((p.x + kernelSize) * invDx)));
    const int lowerY = max(xyz.y - lower, int(ceil((p.y - kernelSize) * invDx)));
    const int upperY = min(xyz.y + upper, int(floor((p.y + kernelSize) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(ceil((p.z - kernelSize) * invDx)));
    const int upperZ = min(xyz.z + upper, int(floor((p.z + kernelSize) * invDx)));

    for (int zi = lowerZ; zi <= upperZ; zi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int xi = lowerX; xi <= upperX; xi++)
            {
                float4 worldPos = float4(float(xi) * dx, float(yi) * dx, float(zi) * dx, 1.0f);

                PxVec3 localPos = pxgVec3(pxgScSparseDotProduct(xTransformInv, worldPos),
                    pxgScSparseDotProduct(yTransformInv, worldPos), pxgScSparseDotProduct(zTransformInv, worldPos));
                const float distance = scale * pxgMagnitude(localPos);

                const float v = distance - kernelSize;

                if (v < 0.0f)
                {
                    const uint cellNr = pxgGetCellIndexSafe(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;
                    if (v < density[cellNr])
                        pxgAtomicMinFloat(&density[cellNr], v);
                }
            }
        }
    }
}

// ===========================================================================
// computeParticleDensity

void pxgScSparseComputeParticleDensity(PxSparseGridData grid, float kernelSize, float restDensity, PxVec4* deviceParticlePos,
    int numParticles, uint* phases, uint validPhaseMask, float* density, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (phases != 0 && !((phases[pNr] & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(deviceParticlePos[pNr]);
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(grid, p);

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float h = kernelSize;
    const float h2 = h * h;
    const float kernelScale = 315.0f / (64.0f * 3.14159265f * h2 * h2 * h2 * h2 * h) / restDensity;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(floor((p.x - h) * invDx)));
    const int upperX = min(xyz.x + upper, int(ceil((p.x + h) * invDx)));
    const int lowerY = max(xyz.y - lower, int(floor((p.y - h) * invDx)));
    const int upperY = min(xyz.y + upper, int(ceil((p.y + h) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(floor((p.z - h) * invDx)));
    const int upperZ = min(xyz.z + upper, int(ceil((p.z + h) * invDx)));

    for (int xi = lowerX; xi <= upperX; xi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int zi = lowerZ; zi <= upperZ; zi++)
            {
                PxVec3 cellPos = pxgVec3(float(xi) * dx, float(yi) * dx, float(zi) * dx);
                PxVec3 r = p - cellPos;
                const float r2 = pxgMagnitudeSquared(r);
                if (r2 < h2)
                {
                    const uint cellNr = pxgGetCellIndexSafe(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;

                    float w = (h2 - r2);
                    w = kernelScale * w * w * w;

                    pxgRedAddGlobal(&density[cellNr], w);
                }
            }
        }
    }
}

// ===========================================================================
// countCellVerts

void pxgScSparseCountCellVerts(PxSparseGridData grid, uint* firstCellVert, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellVert[threadIndex] = 0u;

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    firstCellVert[threadIndex] = uint(num);
}

// ===========================================================================
// countCellVertsDC

void pxgScSparseCountCellVertsDC(PxSparseGridData grid, uint* firstCellVert, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellVert[threadIndex] = 0u;

    if (pxgOutOfBounds(grid, xyz))
        return;

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValue(grid, density, xyz, x, y, z);

    uint counter = 0u;
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }

    if (counter > 0u)
        counter = 1u;

    firstCellVert[threadIndex] = counter;
}

// ===========================================================================
// createVerts

void pxgScSparseCreateVerts(PxSparseGridData grid, uint* firstCellVert, uint* numVerticesNumIndices, uint maxVerts,
    PxVec4* verts, float threshold, float* density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, firstCellVert[threadIndex]);

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    uint first = firstCellVert[threadIndex];

    PxVec3 p = pxgGetLocation(grid, xyz);

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);
    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);

    uint encoded = first;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
        {
            const float t = (d != d0) ? clamp((threshold - d0) / (d - d0), 0.0f, 1.0f) : 0.5f;
            const uint id = first++;

            encoded |= 1u << uint(29 + dim);

            PxVec3 off = pxgVec3Zero();
            pxgSet(off, uint(dim), t * grid.mGridParams.gridSpacing);

            if (id < maxVerts)
                verts[id] = pxgVec4(p.x + off.x, p.y + off.y, p.z + off.z, 0.0f);
        }
    }
    firstCellVert[threadIndex] = encoded;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, first);
}

// ===========================================================================
// createVertsDC

void pxgScSparseCreateVertsDC(PxSparseGridData grid, uint* firstCellVert, uint* numVerticesNumIndices, uint maxVerts,
    PxVec4* verts, float threshold, float* density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, firstCellVert[threadIndex]);

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    const uint id = firstCellVert[threadIndex];
    if (!pxgIsLastCell(grid, threadIndex) && id == firstCellVert[threadIndex + 1])
        return;

    PxVec3 p = pxgGetLocation(grid, xyz);

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValue(grid, density, xyz, x, y, z);

    uint counter = 0u;
    PxVec3 sum = pxgVec3Zero();
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(a), float(b), t);
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(b), t, float(a));
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(t, float(a), float(b));
                ++counter;
            }
        }
    p = p + sum * (grid.mGridParams.gridSpacing / float(counter));

    if (counter > 0u)
        verts[id] = pxgVec4(p.x, p.y, p.z, 0.0f);

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[0] = min(maxVerts, id + 1u);
}

// ===========================================================================
// Marching cubes triangle construction.

uint pxgScSparseGetDecodedId(uint encoded, uint dim)
{
    if ((encoded & (1u << (29u + dim))) == 0u)
        return 0xFFFFFFFFu;

    uint id = encoded & 0x1FFFFFFFu;
    if (dim > 0u && (encoded & (1u << 29u)) != 0u)
        id++;
    if (dim > 1u && (encoded & (1u << 30u)) != 0u)
        id++;
    return id;
}

bool pxgScSparseConstructTriangle(PxSparseGridData grid, uint* firstCellVert, uint maxVerts, uint maxTriIds, int4 xyz, int i,
    uint firstIn, uint firstOut, inout int buffer[3], bool hasBuffer)
{
    for (int j = 0; j < 3; ++j)
    {
        const int eid = marchingCubesIds[firstIn + uint(i + j)];
        const int edgeNr = marchingCubesEdgeLocations[eid][3];
        const uint nr = pxgGetCellIndex(grid, xyz, marchingCubesEdgeLocations[eid][0],
            marchingCubesEdgeLocations[eid][1], marchingCubesEdgeLocations[eid][2], false);
        if (nr == PXG_EMPTY_SUBGRID)
            return false;
        const uint id = pxgScSparseGetDecodedId(firstCellVert[nr], uint(edgeNr));
        if (id >= maxVerts || firstOut + uint(j) >= maxTriIds)
            return false;
        if (hasBuffer)
            buffer[j] = int(id);
    }
    return true;
}

// ===========================================================================
// countTriIds

void pxgScSparseCountTriIds(PxSparseGridData grid, uint* firstCellTriId, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellTriId[threadIndex] = 0u;
    if (pxgOutOfBounds(grid, xyz))
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValue(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int counter = 0;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScSparseConstructTriangle(grid, (uint*)0, 0xffffffffu, 0xffffffffu, xyz, i, uint(firstIn), 0u,
                buffer, false))
            continue;
        counter += 3;
    }

    firstCellTriId[threadIndex] = uint(counter);
}

// ===========================================================================
// countTriIdsDC

void pxgScSparseCountTriIdsDC(PxSparseGridData grid, uint* firstCellTriId, float threshold, float* density, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    firstCellTriId[threadIndex] = 0u;

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    firstCellTriId[threadIndex] = uint(2 * 3 * num);
}

// ===========================================================================
// createTriIds

void pxgScSparseCreateTriIds(PxSparseGridData grid, uint* firstCellVert, uint* firstCellTriId, uint* numVerticesNumIndices,
    uint* triIds, uint maxVerts, uint maxTriIds, float threshold, float* density, bool flipTriangleOrientation,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstCellTriId[threadIndex]);

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    uint firstOut = firstCellTriId[threadIndex];
    if (!pxgIsLastCell(grid, threadIndex) && firstOut == firstCellTriId[threadIndex + 1])
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValue(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScSparseConstructTriangle(grid, firstCellVert, maxVerts, maxTriIds, xyz, i, uint(firstIn), firstOut,
                buffer, true))
            continue;
        if (flipTriangleOrientation)
        {
            for (int j = 2; j >= 0; --j)
                triIds[firstOut++] = uint(buffer[j]);
        }
        else
        {
            for (int j = 0; j < 3; ++j)
                triIds[firstOut++] = uint(buffer[j]);
        }
    }

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstOut);
}

// ===========================================================================
// Dual contouring triangle construction.

static const int pxgScSparseOffsets[3][3][3] = { { { 0, -1, 0 }, { 0, -1, -1 }, { 0, 0, -1 } },
    { { 0, 0, -1 }, { -1, 0, -1 }, { -1, 0, 0 } }, { { -1, 0, 0 }, { -1, -1, 0 }, { 0, -1, 0 } } };

static const int pxgScSparseProjections[3][2] = { { 1, 2 }, { 2, 0 }, { 0, 1 } };

float pxgScSparseDirectionSign(int principalDirection, PxVec3 start, PxVec3 middle, PxVec3 end)
{
    const float a0 = pxgGet(middle, uint(pxgScSparseProjections[principalDirection][0])) -
        pxgGet(start, uint(pxgScSparseProjections[principalDirection][0]));
    const float a1 = pxgGet(middle, uint(pxgScSparseProjections[principalDirection][1])) -
        pxgGet(start, uint(pxgScSparseProjections[principalDirection][1]));

    const float b0 = pxgGet(end, uint(pxgScSparseProjections[principalDirection][0])) -
        pxgGet(middle, uint(pxgScSparseProjections[principalDirection][0]));
    const float b1 = pxgGet(end, uint(pxgScSparseProjections[principalDirection][1])) -
        pxgGet(middle, uint(pxgScSparseProjections[principalDirection][1]));

    return a0 * b1 - a1 * b0;
}

int pxgScSparseIndexOfConcaveCorner(int principalDirection, PxVec3 a, PxVec3 b, PxVec3 c, PxVec3 d)
{
    float minimum = 0.0f;
    int result = -1;
    float s = pxgScSparseDirectionSign(principalDirection, a, b, c);
    if (s <= minimum)
    {
        minimum = s;
        result = 1;
    }
    s = pxgScSparseDirectionSign(principalDirection, b, c, d);
    if (s <= minimum)
    {
        minimum = s;
        result = 2;
    }
    s = pxgScSparseDirectionSign(principalDirection, c, d, a);
    if (s <= minimum)
    {
        minimum = s;
        result = 3;
    }
    s = pxgScSparseDirectionSign(principalDirection, d, a, b);
    if (s <= minimum)
    {
        minimum = s;
        result = 0;
    }
    return result;
}

void pxgScSparseCreateTriIdsDC(PxSparseGridData grid, uint* firstCellVert, uint* firstCellTriId, uint* numVerticesNumIndices,
    PxVec4* verts, uint* triIds, uint maxVerts, uint maxTriIds, float threshold, float* density,
    bool flipTriangleOrientation, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstCellTriId[threadIndex]);

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValue(grid, density, xyz, 0, 0, 0);

    uint firstOut = firstCellTriId[threadIndex];

    float ds[3];
    ds[0] = pxgGetGridValue(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValue(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValue(grid, density, xyz, 0, 0, 1);
    int buffer[4];
    buffer[0] = int(firstCellVert[threadIndex]);
    const PxVec3 v0 = pxgLoad3(verts[buffer[0]]);
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        const bool b1 = d0 <= threshold && d >= threshold;
        const bool b2 = d <= threshold && d0 >= threshold;
        if (b1 || b2)
        {
            const bool flip = flipTriangleOrientation == b1;

            bool skip = false;
            for (int i = 0; i < 3; ++i)
            {
                const uint id = pxgGetCellIndexSafe(grid, xyz, pxgScSparseOffsets[dim][i][0], pxgScSparseOffsets[dim][i][1],
                    pxgScSparseOffsets[dim][i][2], false);
                if (id == PXG_EMPTY_SUBGRID)
                    skip = true;
                buffer[i + 1] = int(firstCellVert[id]);
            }
            if (skip)
                continue;

            bool anyOutOfRange = false;
            for (int i = 0; i < 4; ++i)
                if (buffer[i] >= int(maxVerts))
                    anyOutOfRange = true;
            if (anyOutOfRange)
                continue;

            const int shift = max(0, pxgScSparseIndexOfConcaveCorner(dim, v0, pxgLoad3(verts[buffer[1]]),
                pxgLoad3(verts[buffer[2]]), pxgLoad3(verts[buffer[3]]))) % 2;

            for (int i = 0; i < 2; ++i)
            {
                if (firstOut + 3u >= maxTriIds)
                    break;

                triIds[firstOut++] = uint(buffer[shift]);
                if (flip)
                {
                    for (int j = 2; j >= 1; --j)
                        triIds[firstOut++] = uint(buffer[(i + j + shift) % 4]);
                }
                else
                {
                    for (int j = 1; j < 3; ++j)
                        triIds[firstOut++] = uint(buffer[(i + j + shift) % 4]);
                }
            }
        }
    }

    if (pxgIsLastCell(grid, threadIndex))
        numVerticesNumIndices[1] = min(maxTriIds, firstOut);
}

// ===========================================================================
// Smoothing / normals.

void pxgScSparseSmoothNormals(PxVec4* normals, PxVec4* smoothingBuffer, uint* triIds, uint* numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = numVerticesNumIndices[1] / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(triIds[3 * triNr]);
        const int id1 = int(triIds[3 * triNr + 1]);
        const int id2 = int(triIds[3 * triNr + 2]);

        const PxVec3 n0 = pxgLoad3(normals[id0]);
        const PxVec3 n1 = pxgLoad3(normals[id1]);
        const PxVec3 n2 = pxgLoad3(normals[id2]);

        const PxVec3 n = pxgScSparseNormalize3(n0 + n1 + n2);

        pxgAtomicAdd3((PxgVec3*)&smoothingBuffer[id0], n);
        pxgAtomicAdd3((PxgVec3*)&smoothingBuffer[id1], n);
        pxgAtomicAdd3((PxgVec3*)&smoothingBuffer[id2], n);
    }
}

void pxgScSparseSmoothNormalsNormalize(PxVec4* normals, PxVec4* smoothingBuffer, uint* numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numVertices = numVerticesNumIndices[0];

    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
    {
        normals[vNr] = pxgScSparseNormalize4(smoothingBuffer[vNr]);
        smoothingBuffer[vNr] = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

void pxgScSparseComputeNormals(PxVec4* verts, PxVec4* normals, uint* triIds, uint* numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = numVerticesNumIndices[1] / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(triIds[3 * triNr]);
        const int id1 = int(triIds[3 * triNr + 1]);
        const int id2 = int(triIds[3 * triNr + 2]);

        const PxVec3 p0 = pxgLoad3(verts[id0]);
        const PxVec3 p1 = pxgLoad3(verts[id1]);
        const PxVec3 p2 = pxgLoad3(verts[id2]);
        const PxVec3 n = pxgCross(p1 - p0, p2 - p0);

        pxgAtomicAdd3((PxgVec3*)&normals[id0], n);
        pxgAtomicAdd3((PxgVec3*)&normals[id1], n);
        pxgAtomicAdd3((PxgVec3*)&normals[id2], n);
    }
}

void pxgScSparseNormalizeNormals(PxVec4* normals, uint* numVerticesNumIndices, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    const uint numVertices = numVerticesNumIndices[0];
    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
        normals[vNr] = pxgScSparseNormalize4(normals[vNr]);
}

void pxgScSparseGridFilterGauss(PxSparseGridData grid, float* source, float* destination, float neighborWeight,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    float w[3];
    w[0] = neighborWeight;
    w[1] = 1.0f;
    w[2] = w[0];

    float weightSum = 0.0f;
    float m = 0.0f;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
            {
                const float weight = w[x + 1] * w[y + 1] * w[z + 1];
                weightSum += weight;
                m += weight * pxgGetGridValueSafe(grid, source, xyz, x, y, z);
            }

    destination[threadIndex] = m / weightSum;
}

void pxgScSparseGridFilterDilateErode(PxSparseGridData grid, float* source, float* destination, float sign, uint blockDimX,
    uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    float m = sign * source[threadIndex];
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
                m = max(m, sign * pxgGetGridValueSafe(grid, source, xyz, x, y, z));

    destination[threadIndex] = sign * m;
}

// ===========================================================================
// Entry points.

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_ComputeParticleDensityUsingSDFSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxVec4* deviceParticlePos, int numParticles, uint* phases, uint validPhaseMask,
    PxSparseIsosurfaceExtractionData data, uint* activeIndices, float4* anisotropy1, float4* anisotropy2,
    float4* anisotropy3, float anisotropyFactor)
{
    pxgScSparseComputeParticleDensityUsingSDF(data.mGrid, data.kernelSize, deviceParticlePos, numParticles, phases,
        validPhaseMask, activeIndices, anisotropy1, anisotropy2, anisotropy3, anisotropyFactor,
        data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_ComputeParticleDensitySparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxVec4* deviceParticlePos, int numParticles, uint* phases, uint validPhaseMask, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseComputeParticleDensity(data.mGrid, data.kernelSize, data.restDensity, deviceParticlePos, numParticles,
        phases, validPhaseMask, data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountCellVertsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseCountCellVerts(data.mGrid, data.firstCellVert, data.threshold, data.buffer[data.swapState],
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountCellVertsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseCountCellVertsDC(data.mGrid, data.firstCellVert, data.threshold, data.buffer[data.swapState],
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateVertsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseCreateVerts(data.mGrid, data.firstCellVert, data.numVerticesNumIndices, data.maxVerts, data.verts,
        data.threshold, data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateVertsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseCreateVertsDC(data.mGrid, data.firstCellVert, data.numVerticesNumIndices, data.maxVerts, data.verts,
        data.threshold, data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountTriIdsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseCountTriIds(data.mGrid, (uint*)data.buffer[1u - data.swapState], data.threshold,
        data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CountTriIdsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseCountTriIdsDC(data.mGrid, (uint*)data.buffer[1u - data.swapState], data.threshold,
        data.buffer[data.swapState], blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateTriIdsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data, bool flipTriangleOrientation)
{
    pxgScSparseCreateTriIds(data.mGrid, data.firstCellVert, (uint*)data.buffer[1u - data.swapState],
        data.numVerticesNumIndices, data.triIds, data.maxVerts, data.maxTriIds, data.threshold,
        data.buffer[data.swapState], flipTriangleOrientation, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_CreateTriIdsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data, bool flipTriangleOrientation)
{
    pxgScSparseCreateTriIdsDC(data.mGrid, data.firstCellVert, (uint*)data.buffer[1u - data.swapState],
        data.numVerticesNumIndices, data.verts, data.triIds, data.maxVerts, data.maxTriIds, data.threshold,
        data.buffer[data.swapState], flipTriangleOrientation, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_SmoothNormalsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseSmoothNormals(data.normals, data.smoothingBuffer, data.triIds, data.numVerticesNumIndices, blockDimX,
        gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_SmoothNormalsNormalizeSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseSmoothNormalsNormalize(data.normals, data.smoothingBuffer, data.numVerticesNumIndices, blockDimX,
        gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_ComputeNormalsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseComputeNormals(data.verts, data.normals, data.triIds, data.numVerticesNumIndices, blockDimX,
        gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_NormalizeNormalsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data)
{
    pxgScSparseNormalizeNormals(data.normals, data.numVerticesNumIndices, blockDimX, gridDimX, groupThreadId.x,
        groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_GridFilterGaussSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionData data, float neighborWeight)
{
    pxgScSparseGridFilterGauss(data.mGrid, data.buffer[data.swapState], data.buffer[1u - data.swapState],
        neighborWeight, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_GridFilterDilateErodeSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseIsosurfaceExtractionData data, float sign)
{
    pxgScSparseGridFilterDilateErode(data.mGrid, data.buffer[data.swapState], data.buffer[1u - data.swapState], sign,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif


// ===========================================================================
// Vertex smoothing (no grid dependency).

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_SmoothVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxVec4* vertices, PxVec4* output, uint* triIds, uint* numTriIds)
{
    const uint numTriangles = *numTriIds / 3u;

    for (int triNr = int(groupId.x * blockDimX + groupThreadId.x); triNr < int(numTriangles);
         triNr += int(blockDimX * gridDimX))
    {
        for (int i = 0; i < 3; i++)
        {
            const int id0 = int(triIds[3 * triNr + i]);
            const int id1 = int(triIds[3 * triNr + (i + 1) % 3]);
            const int id2 = int(triIds[3 * triNr + (i + 2) % 3]);

            const PxVec3 p0 = pxgLoad3(vertices[id0]);
            const PxVec3 p1 = pxgLoad3(vertices[id1]);
            const PxVec3 p2 = pxgLoad3(vertices[id2]);
            const PxVec3 p01 = p1 - p0;
            const PxVec3 p02 = p2 - p0;

            const float a0 = pxgScDenseAngle(p01, p02);

            pxgRedAddGlobal(&output[id0].w, a0);
            pxgAtomicAdd3((PxgVec3*)&output[id0], a0 * (0.5f * (p1 + p2)));
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")] [numthreads(256, 1, 1)]
void iso_AverageVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxVec4* vertices, PxVec4* output, uint* length, float blendWeight)
{
    const uint numVertices = *length;

    for (int vNr = int(groupId.x * blockDimX + groupThreadId.x); vNr < int(numVertices);
         vNr += int(blockDimX * gridDimX))
    {
        const PxVec4 v = vertices[vNr];
        if (v.w > 0.0f)
        {
            const PxVec3 x = pxgLoad3(output[vNr]);
            const PxVec3 vx = pxgLoad3(v);
            const PxVec3 blended = (1.0f - blendWeight) * x + blendWeight * (vx / v.w);
            output[vNr] = pxgVec4(blended.x, blended.y, blended.z, 0.0f);
        }
        vertices[vNr] = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
#endif

#if PXG_WGSL
// PxIsosurfaceExtractionData (120 B) in host layout: every device pointer is
// `kWebGpuPtrTag | arenaOffset`, so the low word is the arena byte offset.
struct PxIsosurfaceExtractionDataPackedWgsl
{
    uint originX;
    uint originY;
    uint originZ;
    uint numCellsX;
    uint numCellsY;
    uint numCellsZ;
    uint gridSpacing;
    uint kernelSize;
    uint restDensity;
    uint threshold;
    uint buffer0Lo;
    uint buffer0Hi;
    uint buffer1Lo;
    uint buffer1Hi;
    uint firstCellVertLo;
    uint firstCellVertHi;
    uint swapState;
    uint pad0;
    uint numVerticesNumIndicesLo;
    uint numVerticesNumIndicesHi;
    uint maxVerts;
    uint maxTriIds;
    uint vertsLo;
    uint vertsHi;
    uint normalsLo;
    uint normalsHi;
    uint triIdsLo;
    uint triIdsHi;
    uint smoothingBufferLo;
    uint smoothingBufferHi;
};

PxDenseGridData pxgIsoGridWgsl(PxIsosurfaceExtractionDataPackedWgsl d)
{
    PxDenseGridData g;
    g.mGridParams.origin = pxgVec3(asfloat(d.originX), asfloat(d.originY), asfloat(d.originZ));
    g.mGridParams.numCellsX = d.numCellsX;
    g.mGridParams.numCellsY = d.numCellsY;
    g.mGridParams.numCellsZ = d.numCellsZ;
    g.mGridParams.gridSpacing = asfloat(d.gridSpacing);
    return g;
}

float pxgGetGridValueWgsl(PxDenseGridData data, uint dataSource, int4 index, int offsetX, int offsetY,
    int offsetZ)
{
    return asfloat(pxgArenaU(dataSource + uint(pxgGetCellIndex(data, index, offsetX, offsetY, offsetZ, true)) * 4u));
}

void pxgScDenseCountCellVertsWgsl(PxDenseGridData grid, uint firstCellVert, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, 0u);

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValueWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, uint(num));
}

void pxgScDenseCountCellVertsDCWgsl(PxDenseGridData grid, uint firstCellVert, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, 0u);

    if (pxgOutOfBounds(grid, xyz))
        return;

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValueWgsl(grid, density, xyz, x, y, z);

    uint counter = 0u;
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }

    if (counter > 0u)
        counter = 1u;

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, counter);
}

void pxgScDenseSmoothNormalsNormalizeWgsl(uint normals, uint smoothingBuffer, uint numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numVertices = pxgArenaU(numVerticesNumIndices);

    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
    {
        const float4 sb = pxgArenaLdFloat4(smoothingBuffer + uint(vNr) * 16u);
        const PxVec4 r = pxgScDenseNormalize4(pxgVec4(sb.x, sb.y, sb.z, sb.w));
        pxgArenaStFloat4(normals + uint(vNr) * 16u, float4(r.x, r.y, r.z, r.w));
        pxgArenaStFloat4(smoothingBuffer + uint(vNr) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}

void pxgScDenseNormalizeNormalsWgsl(uint normals, uint numVerticesNumIndices, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    const uint numVertices = pxgArenaU(numVerticesNumIndices);
    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
    {
        const float4 n = pxgArenaLdFloat4(normals + uint(vNr) * 16u);
        const PxVec4 r = pxgScDenseNormalize4(pxgVec4(n.x, n.y, n.z, n.w));
        pxgArenaStFloat4(normals + uint(vNr) * 16u, float4(r.x, r.y, r.z, r.w));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountCellVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    pxgScDenseCountCellVertsWgsl(grid, data.firstCellVertLo, asfloat(data.threshold),
        data.buffer0Lo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountCellVertsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    pxgScDenseCountCellVertsDCWgsl(grid, data.firstCellVertLo, asfloat(data.threshold),
        data.buffer0Lo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_SmoothNormalsNormalize(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScDenseSmoothNormalsNormalizeWgsl(data.normalsLo, data.smoothingBufferLo,
        data.numVerticesNumIndicesLo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_NormalizeNormals(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScDenseNormalizeNormalsWgsl(data.normalsLo, data.numVerticesNumIndicesLo, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}
#endif


#if PXG_WGSL
void pxgScDenseCreateVertsWgsl(PxDenseGridData grid, uint firstCellVert, uint numVerticesNumIndices, uint maxVerts,
    uint verts, float threshold, uint density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices,
            min(maxVerts, pxgArenaU(firstCellVert + uint(threadIndex) * 4u)));

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    uint first = pxgArenaU(firstCellVert + uint(threadIndex) * 4u);

    PxVec3 p = pxgGetLocation(grid, xyz);

    const float d0 = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 0);
    float ds[3];
    ds[0] = pxgGetGridValueWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 1);

    uint encoded = first;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
        {
            const float t = (d != d0) ? clamp((threshold - d0) / (d - d0), 0.0f, 1.0f) : 0.5f;
            const uint id = first++;

            encoded |= 1u << uint(29 + dim);

            PxVec3 off = pxgVec3Zero();
            pxgSet(off, uint(dim), t * grid.mGridParams.gridSpacing);

            if (id < maxVerts)
                pxgArenaStFloat4(verts + id * 16u, float4(p.x + off.x, p.y + off.y, p.z + off.z, 0.0f));
        }
    }
    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, encoded);

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices, min(maxVerts, first));
}

void pxgScDenseCreateVertsDCWgsl(PxDenseGridData grid, uint firstCellVert, uint numVerticesNumIndices, uint maxVerts,
    uint verts, float threshold, uint density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices,
            min(maxVerts, pxgArenaU(firstCellVert + uint(threadIndex) * 4u)));

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    const uint id = pxgArenaU(firstCellVert + uint(threadIndex) * 4u);
    if (!pxgIsLastCell(grid, threadIndex) && id == pxgArenaU(firstCellVert + uint(threadIndex + 1) * 4u))
        return;

    PxVec3 p = pxgGetLocation(grid, xyz);

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValueWgsl(grid, density, xyz, x, y, z);

    uint counter = 0u;
    PxVec3 sum = pxgVec3Zero();
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(a), float(b), t);
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(b), t, float(a));
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(t, float(a), float(b));
                ++counter;
            }
        }
    p = p + sum * (grid.mGridParams.gridSpacing / float(counter));

    if (counter > 0u)
        pxgArenaStFloat4(verts + id * 16u, float4(p.x, p.y, p.z, 0.0f));

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices, min(maxVerts, id + 1u));
}

bool pxgScDenseConstructTriangleWgsl(PxDenseGridData grid, uint firstCellVert, uint maxVerts, uint maxTriIds,
    int4 xyz, int i, uint firstIn, uint firstOut, inout int buffer[3], bool hasBuffer)
{
    for (int j = 0; j < 3; ++j)
    {
        const int eid = marchingCubesIds[firstIn + uint(i + j)];
        const int edgeNr = marchingCubesEdgeLocations[eid][3];
        const uint nr = pxgGetCellIndex(grid, xyz, marchingCubesEdgeLocations[eid][0],
            marchingCubesEdgeLocations[eid][1], marchingCubesEdgeLocations[eid][2], false);
        if (nr == PXG_EMPTY_SUBGRID)
            return false;
        const uint id = pxgScDenseGetDecodedId(pxgArenaU(firstCellVert + nr * 4u), uint(edgeNr));
        if (id >= maxVerts || firstOut + uint(j) >= maxTriIds)
            return false;
        if (hasBuffer)
            buffer[j] = int(id);
    }
    return true;
}

void pxgScDenseCountTriIdsWgsl(PxDenseGridData grid, uint firstCellTriId, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, 0u);
    if (pxgOutOfBounds(grid, xyz))
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValueWgsl(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int counter = 0;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScDenseConstructTriangleWgsl(grid, 0u, 0xffffffffu, 0xffffffffu, xyz, i, uint(firstIn), 0u,
                buffer, false))
            continue;
        counter += 3;
    }

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, uint(counter));
}

void pxgScDenseCountTriIdsDCWgsl(PxDenseGridData grid, uint firstCellTriId, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, 0u);

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValueWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, uint(2 * 3 * num));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    pxgScDenseCreateVertsWgsl(grid, data.firstCellVertLo, data.numVerticesNumIndicesLo, data.maxVerts,
        data.vertsLo, asfloat(data.threshold), data.buffer0Lo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateVertsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    pxgScDenseCreateVertsDCWgsl(grid, data.firstCellVertLo, data.numVerticesNumIndicesLo, data.maxVerts,
        data.vertsLo, asfloat(data.threshold), data.buffer0Lo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountTriIds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScDenseCountTriIdsWgsl(grid, firstCellTriId, asfloat(data.threshold), density,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountTriIdsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScDenseCountTriIdsDCWgsl(grid, firstCellTriId, asfloat(data.threshold), density,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif


#if PXG_WGSL
void pxgScDenseCreateTriIdsWgsl(PxDenseGridData grid, uint firstCellVert, uint firstCellTriId,
    uint numVerticesNumIndices, uint triIds, uint maxVerts, uint maxTriIds, float threshold, uint density,
    bool flipTriangleOrientation, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u,
            min(maxTriIds, pxgArenaU(firstCellTriId + uint(threadIndex) * 4u)));

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);
    if (pxgOutOfBounds(grid, xyz))
        return;

    uint firstOut = pxgArenaU(firstCellTriId + uint(threadIndex) * 4u);
    if (!pxgIsLastCell(grid, threadIndex) && firstOut == pxgArenaU(firstCellTriId + uint(threadIndex + 1) * 4u))
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValueWgsl(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScDenseConstructTriangleWgsl(grid, firstCellVert, maxVerts, maxTriIds, xyz, i, uint(firstIn),
                firstOut, buffer, true))
            continue;
        if (flipTriangleOrientation)
        {
            for (int j = 2; j >= 0; --j)
                pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[j]));
        }
        else
        {
            for (int j = 0; j < 3; ++j)
                pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[j]));
        }
    }

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u, min(maxTriIds, firstOut));
}

void pxgScDenseCreateTriIdsDCWgsl(PxDenseGridData grid, uint firstCellVert, uint firstCellTriId,
    uint numVerticesNumIndices, uint verts, uint triIds, uint maxVerts, uint maxTriIds, float threshold,
    uint density, bool flipTriangleOrientation, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u,
            min(maxTriIds, pxgArenaU(firstCellTriId + uint(threadIndex) * 4u)));

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float d0 = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 0);

    uint firstOut = pxgArenaU(firstCellTriId + uint(threadIndex) * 4u);

    float ds[3];
    ds[0] = pxgGetGridValueWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueWgsl(grid, density, xyz, 0, 0, 1);
    int buffer[4];
    buffer[0] = int(pxgArenaU(firstCellVert + uint(threadIndex) * 4u));
    const PxVec3 v0 = pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[0]) * 16u));
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        const bool b1 = d0 <= threshold && d >= threshold;
        const bool b2 = d <= threshold && d0 >= threshold;
        if (b1 || b2)
        {
            const bool flip = flipTriangleOrientation == b1;

            bool skip = false;
            for (int i = 0; i < 3; ++i)
            {
                const uint id = pxgGetCellIndexSafe(grid, xyz, pxgScDenseOffsets[dim][i][0],
                    pxgScDenseOffsets[dim][i][1], pxgScDenseOffsets[dim][i][2], false);
                if (id == PXG_EMPTY_SUBGRID)
                    skip = true;
                buffer[i + 1] = int(pxgArenaU(firstCellVert + id * 4u));
            }
            if (skip)
                continue;

            bool anyOutOfRange = false;
            for (int i = 0; i < 4; ++i)
                if (buffer[i] >= int(maxVerts))
                    anyOutOfRange = true;
            if (anyOutOfRange)
                continue;

            const int shift = max(0, pxgScDenseIndexOfConcaveCorner(dim, v0,
                pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[1]) * 16u)),
                pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[2]) * 16u)),
                pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[3]) * 16u)))) % 2;

            for (int i = 0; i < 2; ++i)
            {
                if (firstOut + 3u >= maxTriIds)
                    break;

                pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[shift]));
                if (flip)
                {
                    for (int j = 2; j >= 1; --j)
                        pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[(i + j + shift) % 4]));
                }
                else
                {
                    for (int j = 1; j < 3; ++j)
                        pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[(i + j + shift) % 4]));
                }
            }
        }
    }

    if (pxgIsLastCell(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u, min(maxTriIds, firstOut));
}

void pxgScDenseSmoothNormalsWgsl(uint normals, uint smoothingBuffer, uint triIds, uint numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = pxgArenaU(numVerticesNumIndices + 4u) / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(pxgArenaU(triIds + uint(3 * triNr) * 4u));
        const int id1 = int(pxgArenaU(triIds + uint(3 * triNr + 1) * 4u));
        const int id2 = int(pxgArenaU(triIds + uint(3 * triNr + 2) * 4u));

        const PxVec3 n0 = pxgLoad3(pxgArenaLdFloat4(normals + uint(id0) * 16u));
        const PxVec3 n1 = pxgLoad3(pxgArenaLdFloat4(normals + uint(id1) * 16u));
        const PxVec3 n2 = pxgLoad3(pxgArenaLdFloat4(normals + uint(id2) * 16u));

        const PxVec3 n = pxgScDenseNormalize3(n0 + n1 + n2);

        pxgArenaAtomicAddF3(smoothingBuffer + uint(id0) * 16u, n);
        pxgArenaAtomicAddF3(smoothingBuffer + uint(id1) * 16u, n);
        pxgArenaAtomicAddF3(smoothingBuffer + uint(id2) * 16u, n);
    }
}

void pxgScDenseComputeNormalsWgsl(uint verts, uint normals, uint triIds, uint numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = pxgArenaU(numVerticesNumIndices + 4u) / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(pxgArenaU(triIds + uint(3 * triNr) * 4u));
        const int id1 = int(pxgArenaU(triIds + uint(3 * triNr + 1) * 4u));
        const int id2 = int(pxgArenaU(triIds + uint(3 * triNr + 2) * 4u));

        const PxVec3 p0 = pxgLoad3(pxgArenaLdFloat4(verts + uint(id0) * 16u));
        const PxVec3 p1 = pxgLoad3(pxgArenaLdFloat4(verts + uint(id1) * 16u));
        const PxVec3 p2 = pxgLoad3(pxgArenaLdFloat4(verts + uint(id2) * 16u));
        const PxVec3 n = pxgCross(p1 - p0, p2 - p0);

        pxgArenaAtomicAddF3(normals + uint(id0) * 16u, n);
        pxgArenaAtomicAddF3(normals + uint(id1) * 16u, n);
        pxgArenaAtomicAddF3(normals + uint(id2) * 16u, n);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateTriIds(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data,
    uint flipTriangleOrientation)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScDenseCreateTriIdsWgsl(grid, data.firstCellVertLo, firstCellTriId, data.numVerticesNumIndicesLo,
        data.triIdsLo, data.maxVerts, data.maxTriIds, asfloat(data.threshold), density,
        flipTriangleOrientation != 0u, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateTriIdsDC(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data,
    uint flipTriangleOrientation)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScDenseCreateTriIdsDCWgsl(grid, data.firstCellVertLo, firstCellTriId, data.numVerticesNumIndicesLo,
        data.vertsLo, data.triIdsLo, data.maxVerts, data.maxTriIds, asfloat(data.threshold), density,
        flipTriangleOrientation != 0u, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_SmoothNormals(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScDenseSmoothNormalsWgsl(data.normalsLo, data.smoothingBufferLo, data.triIdsLo,
        data.numVerticesNumIndicesLo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_ComputeNormals(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScDenseComputeNormalsWgsl(data.vertsLo, data.normalsLo, data.triIdsLo, data.numVerticesNumIndicesLo,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif


#if PXG_WGSL
float pxgGetGridValueSafeWgsl(PxDenseGridData data, uint dataSource, int4 index, int offsetX, int offsetY,
    int offsetZ)
{
    if (index.x + offsetX < 0 || index.y + offsetY < 0 || index.z + offsetZ < 0 ||
        index.x + offsetX >= int(data.mGridParams.numCellsX) ||
        index.y + offsetY >= int(data.mGridParams.numCellsY) ||
        index.z + offsetZ >= int(data.mGridParams.numCellsZ))
        return 0.0f;
    return asfloat(pxgArenaU(dataSource + uint(pxgGetCellIndex(data, index, offsetX, offsetY, offsetZ, true)) * 4u));
}

void pxgScDenseGridFilterGaussWgsl(PxDenseGridData grid, uint source, uint destination, float neighborWeight,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    float w[3];
    w[0] = neighborWeight;
    w[1] = 1.0f;
    w[2] = w[0];

    float weightSum = 0.0f;
    float m = 0.0f;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
            {
                const float weight = w[x + 1] * w[y + 1] * w[z + 1];
                weightSum += weight;
                m += weight * pxgGetGridValueSafeWgsl(grid, source, xyz, x, y, z);
            }

    pxgArenaSetF(destination + uint(threadIndex) * 4u, m / weightSum);
}

void pxgScDenseGridFilterDilateErodeWgsl(PxDenseGridData grid, uint source, uint destination, float sign,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRange(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinates(grid, threadIndex);

    float m = sign * asfloat(pxgArenaU(source + uint(threadIndex) * 4u));
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
                m = max(m, sign * pxgGetGridValueSafeWgsl(grid, source, xyz, x, y, z));

    pxgArenaSetF(destination + uint(threadIndex) * 4u, sign * m);
}

void pxgScDenseComputeParticleDensityWgsl(PxDenseGridData grid, float kernelSize, float restDensity,
    uint deviceParticlePos, int numParticles, uint phases, uint validPhaseMask, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (phases != 0u && !((pxgArenaU(phases + uint(pNr) * 4u) & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(pNr) * 16u));
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(grid, p);

    if (pxgOutOfBounds(grid, xyz))
        return;

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float h = kernelSize;
    const float h2 = h * h;
    const float kernelScale = 315.0f / (64.0f * 3.14159265f * h2 * h2 * h2 * h2 * h) / restDensity;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(floor((p.x - h) * invDx)));
    const int upperX = min(xyz.x + upper, int(ceil((p.x + h) * invDx)));
    const int lowerY = max(xyz.y - lower, int(floor((p.y - h) * invDx)));
    const int upperY = min(xyz.y + upper, int(ceil((p.y + h) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(floor((p.z - h) * invDx)));
    const int upperZ = min(xyz.z + upper, int(ceil((p.z + h) * invDx)));

    for (int xi = lowerX; xi <= upperX; xi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int zi = lowerZ; zi <= upperZ; zi++)
            {
                PxVec3 cellPos = pxgVec3(float(xi) * dx, float(yi) * dx, float(zi) * dx);
                PxVec3 r = p - cellPos;
                const float r2 = pxgMagnitudeSquared(r);
                if (r2 < h2)
                {
                    const uint cellNr = pxgGetCellIndexSafe(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;

                    float w = (h2 - r2);
                    w = kernelScale * w * w * w;

                    pxgArenaAtomicAddF(density + cellNr * 4u, w);
                }
            }
        }
    }
}

void pxgScDenseComputeParticleDensityUsingSDFWgsl(PxDenseGridData grid, float kernelSize, uint deviceParticlePos,
    int numParticles, uint phases, uint validPhaseMask, uint activeIndices, uint anisotropy1,
    uint anisotropy2, uint anisotropy3, float anisotropyFactor, uint density, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (activeIndices != 0u)
        pNr = int(pxgArenaU(activeIndices + uint(pNr) * 4u));

    if (phases != 0u && !((pxgArenaU(phases + uint(pNr) * 4u) & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(pNr) * 16u));
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(grid, p);

    if (pxgOutOfBounds(grid, xyz))
        return;

    anisotropyFactor = 1.0f / anisotropyFactor;
    float4 e1 = anisotropy1 != 0u ? pxgScDenseScaleW(pxgArenaLdFloat4(anisotropy1 + uint(pNr) * 16u), anisotropyFactor)
                                  : float4(1, 0, 0, 1);
    float4 e2 = anisotropy2 != 0u ? pxgScDenseScaleW(pxgArenaLdFloat4(anisotropy2 + uint(pNr) * 16u), anisotropyFactor)
                                  : float4(0, 1, 0, 1);
    float4 e3 = anisotropy3 != 0u ? pxgScDenseScaleW(pxgArenaLdFloat4(anisotropy3 + uint(pNr) * 16u), anisotropyFactor)
                                  : float4(0, 0, 1, 1);

    float4 xTransformInv = float4(e1.x / e1.w, e1.y / e1.w, e1.z / e1.w, 0.0f);
    float4 yTransformInv = float4(e2.x / e2.w, e2.y / e2.w, e2.z / e2.w, 0.0f);
    float4 zTransformInv = float4(e3.x / e3.w, e3.y / e3.w, e3.z / e3.w, 0.0f);

    xTransformInv.w = -pxgScDenseDotXYZ(xTransformInv, p);
    yTransformInv.w = -pxgScDenseDotXYZ(yTransformInv, p);
    zTransformInv.w = -pxgScDenseDotXYZ(zTransformInv, p);

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float scale = 1.0f;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(ceil((p.x - kernelSize) * invDx)));
    const int upperX = min(xyz.x + upper, int(floor((p.x + kernelSize) * invDx)));
    const int lowerY = max(xyz.y - lower, int(ceil((p.y - kernelSize) * invDx)));
    const int upperY = min(xyz.y + upper, int(floor((p.y + kernelSize) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(ceil((p.z - kernelSize) * invDx)));
    const int upperZ = min(xyz.z + upper, int(floor((p.z + kernelSize) * invDx)));

    for (int zi = lowerZ; zi <= upperZ; zi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int xi = lowerX; xi <= upperX; xi++)
            {
                float4 worldPos = float4(float(xi) * dx, float(yi) * dx, float(zi) * dx, 1.0f);

                PxVec3 localPos = pxgVec3(pxgScDenseDotProduct(xTransformInv, worldPos),
                    pxgScDenseDotProduct(yTransformInv, worldPos), pxgScDenseDotProduct(zTransformInv, worldPos));
                const float distance = scale * pxgMagnitude(localPos);

                const float v = distance - kernelSize;

                if (v < 0.0f)
                {
                    const uint cellNr = pxgGetCellIndexSafe(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;
                    if (v < asfloat(pxgArenaU(density + cellNr * 4u)))
                        pxgAtomicMinFloatWgsl(density + cellNr * 4u, v);
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_GridFilterGauss(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxIsosurfaceExtractionDataPackedWgsl data,
    float neighborWeight)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint source = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint destination = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScDenseGridFilterGaussWgsl(grid, source, destination, neighborWeight, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_GridFilterDilateErode(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxIsosurfaceExtractionDataPackedWgsl data, float sign)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint source = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint destination = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScDenseGridFilterDilateErodeWgsl(grid, source, destination, sign, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_ComputeParticleDensity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint deviceParticlePos, int numParticles, uint phases, uint validPhaseMask,
    PxIsosurfaceExtractionDataPackedWgsl data)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    pxgScDenseComputeParticleDensityWgsl(grid, asfloat(data.kernelSize), asfloat(data.restDensity),
        deviceParticlePos, numParticles, phases, validPhaseMask, density, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_ComputeParticleDensityUsingSDF(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint deviceParticlePos, int numParticles, uint phases, uint validPhaseMask,
    PxIsosurfaceExtractionDataPackedWgsl data, uint activeIndices, uint anisotropy1, uint anisotropy2,
    uint anisotropy3, float anisotropyFactor)
{
    const PxDenseGridData grid = pxgIsoGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    pxgScDenseComputeParticleDensityUsingSDFWgsl(grid, asfloat(data.kernelSize), deviceParticlePos, numParticles,
        phases, validPhaseMask, activeIndices, anisotropy1, anisotropy2, anisotropy3, anisotropyFactor, density,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif


#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void iso_SmoothVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint vertices, uint output, uint triIds, uint numTriIds)
{
    const uint numTriangles = pxgArenaU(numTriIds) / 3u;

    for (int triNr = int(groupId.x * blockDimX + groupThreadId.x); triNr < int(numTriangles);
         triNr += int(blockDimX * gridDimX))
    {
        for (int i = 0; i < 3; i++)
        {
            const int id0 = int(pxgArenaU(triIds + uint(3 * triNr + i) * 4u));
            const int id1 = int(pxgArenaU(triIds + uint(3 * triNr + (i + 1) % 3) * 4u));
            const int id2 = int(pxgArenaU(triIds + uint(3 * triNr + (i + 2) % 3) * 4u));

            const PxVec3 p0 = pxgLoad3(pxgArenaLdFloat4(vertices + uint(id0) * 16u));
            const PxVec3 p1 = pxgLoad3(pxgArenaLdFloat4(vertices + uint(id1) * 16u));
            const PxVec3 p2 = pxgLoad3(pxgArenaLdFloat4(vertices + uint(id2) * 16u));
            const PxVec3 p01 = p1 - p0;
            const PxVec3 p02 = p2 - p0;

            const float a0 = pxgScDenseAngle(p01, p02);

            pxgArenaAtomicAddF(output + uint(id0) * 16u + 12u, a0);
            pxgArenaAtomicAddF3(output + uint(id0) * 16u, a0 * (0.5f * (p1 + p2)));
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_AverageVerts(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint vertices, uint output, uint length, float blendWeight)
{
    const uint numVertices = pxgArenaU(length);

    for (int vNr = int(groupId.x * blockDimX + groupThreadId.x); vNr < int(numVertices);
         vNr += int(blockDimX * gridDimX))
    {
        const float4 v = pxgArenaLdFloat4(vertices + uint(vNr) * 16u);
        if (v.w > 0.0f)
        {
            const PxVec3 x = pxgLoad3(pxgArenaLdFloat4(output + uint(vNr) * 16u));
            const PxVec3 vx = pxgVec3(v.x, v.y, v.z);
            const PxVec3 blended = (1.0f - blendWeight) * x + blendWeight * (vx / v.w);
            pxgArenaStFloat4(output + uint(vNr) * 16u, float4(blended.x, blended.y, blended.z, 0.0f));
        }
        pxgArenaStFloat4(vertices + uint(vNr) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}
#endif

#if PXG_WGSL
// PxSparseGridData (48 B) in arena form: every pointer is a 32-bit arena byte
// offset, and `PxSparseGridParams` keeps its uint16_t fields (Slang widens them
// to uint for WGSL).
struct PxSparseGridDataWgsl
{
    PxSparseGridParams mGridParams;
    uint mUniqueHashkeyPerSubgrid;
    uint mSubgridNeighbors;
    uint mNumSubgridsInUse;
    uint mSubgridOrderMap;
};

// PxSparseIsosurfaceExtractionData (144 B) in host layout.
struct PxSparseIsosurfaceExtractionDataPackedWgsl
{
    uint maxNumSubgrids;
    uint gridSpacing;
    uint subgridSizeXY;
    uint subgridSizeZHalo;
    uint uniqueHashkeyPerSubgridLo;
    uint uniqueHashkeyPerSubgridHi;
    uint subgridNeighborsLo;
    uint subgridNeighborsHi;
    uint numSubgridsInUseLo;
    uint numSubgridsInUseHi;
    uint subgridOrderMapLo;
    uint subgridOrderMapHi;
    uint buffer0Lo;
    uint buffer0Hi;
    uint buffer1Lo;
    uint buffer1Hi;
    uint kernelSize;
    uint restDensity;
    uint threshold;
    uint pad0;
    uint firstCellVertLo;
    uint firstCellVertHi;
    uint swapState;
    uint pad1;
    uint numVerticesNumIndicesLo;
    uint numVerticesNumIndicesHi;
    uint maxVerts;
    uint maxTriIds;
    uint vertsLo;
    uint vertsHi;
    uint normalsLo;
    uint normalsHi;
    uint triIdsLo;
    uint triIdsHi;
    uint smoothingBufferLo;
    uint smoothingBufferHi;
};

PxSparseGridDataWgsl pxgIsoSparseGridWgsl(PxSparseIsosurfaceExtractionDataPackedWgsl d)
{
    PxSparseGridDataWgsl g;
    g.mGridParams.maxNumSubgrids = d.maxNumSubgrids;
    g.mGridParams.gridSpacing = asfloat(d.gridSpacing);
    g.mGridParams.subgridSizeX = uint16_t(d.subgridSizeXY & 0xFFFFu);
    g.mGridParams.subgridSizeY = uint16_t(d.subgridSizeXY >> 16);
    g.mGridParams.subgridSizeZ = uint16_t(d.subgridSizeZHalo & 0xFFFFu);
    g.mGridParams.haloSize = uint16_t(d.subgridSizeZHalo >> 16);
    g.mUniqueHashkeyPerSubgrid = d.uniqueHashkeyPerSubgridLo;
    g.mSubgridNeighbors = d.subgridNeighborsLo;
    g.mNumSubgridsInUse = d.numSubgridsInUseLo;
    g.mSubgridOrderMap = d.subgridOrderMapLo;
    return g;
}

uint pxgIsoSparseSearchSortedWgsl(uint data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;
    while ((right - left) > 1u)
    {
        const uint pos = (left + right) >> 1;
        const uint element = pxgArenaU(data + pos * 4u);
        if (element <= value)
            left = pos;
        else
            right = pos;
    }
    return left;
}

bool pxgIsoSparseTryFindHashkeyWgsl(uint sortedHashkey, uint numSubgrids, uint hashToFind, inout uint result)
{
    result = pxgIsoSparseSearchSortedWgsl(sortedHashkey, numSubgrids, hashToFind);
    return pxgArenaU(sortedHashkey + result * 4u) == hashToFind;
}

uint pxgSparseGridAccessWgsl(PxSparseGridParams p, int i, int j, int k, int si, uint subgridOrdering)
{
    if (subgridOrdering != 0u)
        si = int(pxgArenaU(subgridOrdering + uint(si) * 4u));
    return uint(i + int(p.subgridSizeX) * (j + int(p.subgridSizeY) * (k + int(p.subgridSizeZ) * si)));
}

uint pxgGetIndexWgsl(uint subgridNeighbors, PxSparseGridParams p, int coordX, int coordY, int coordZ,
    uint si, uint subgridOrdering)
{
    const int stepX = coordX < 0 ? -1 : (coordX >= int(p.subgridSizeX) ? 1 : 0);
    const int stepY = coordY < 0 ? -1 : (coordY >= int(p.subgridSizeY) ? 1 : 0);
    const int stepZ = coordZ < 0 ? -1 : (coordZ >= int(p.subgridSizeZ) ? 1 : 0);

    const uint n = uint(pxgSubgridNeighborOffsetWgsl(subgridNeighbors, int(si), stepX, stepY, stepZ));
    if (n == PXG_EMPTY_SUBGRID)
        return PXG_EMPTY_SUBGRID;

    return pxgSparseGridAccessWgsl(p, pxgMod(coordX, int(p.subgridSizeX)), pxgMod(coordY, int(p.subgridSizeY)),
        pxgMod(coordZ, int(p.subgridSizeZ)), int(n), subgridOrdering);
}

float pxgGetGridValueSparseWgsl(PxSparseGridDataWgsl data, uint dataSource, int4 index, int offsetX,
    int offsetY, int offsetZ)
{
    const uint id = pxgGetIndexWgsl(data.mSubgridNeighbors, data.mGridParams, index.x + offsetX,
        index.y + offsetY, index.z + offsetZ, uint(index.w), data.mSubgridOrderMap);
    if (id == PXG_EMPTY_SUBGRID)
        return 0.0f;
    return pxgArenaF(dataSource + id * 4u);
}

float pxgGetGridValueSafeSparseWgsl(PxSparseGridDataWgsl data, uint dataSource, int4 index, int offsetX,
    int offsetY, int offsetZ)
{
    return pxgGetGridValueSparseWgsl(data, dataSource, index, offsetX, offsetY, offsetZ);
}

int4 pxgGetGridCoordinatesWgsl(PxSparseGridDataWgsl data, int threadIndex)
{
    return pxgGetGridCoordinatesParams(data.mGridParams, threadIndex);
}

uint pxgGetCellIndexOffsetWgsl(PxSparseGridDataWgsl data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    return pxgGetIndexWgsl(data.mSubgridNeighbors, data.mGridParams, index.x + offsetX, index.y + offsetY,
        index.z + offsetZ, uint(index.w), applySubgridOrder ? data.mSubgridOrderMap : 0u);
}

uint pxgGetCellIndexWgsl(PxSparseGridDataWgsl data, int4 index, bool applySubgridOrder)
{
    return pxgSparseGridAccessWgsl(data.mGridParams, index.x, index.y, index.z, index.w,
        applySubgridOrder ? data.mSubgridOrderMap : 0u);
}

uint pxgGetCellIndexWgsl(PxSparseGridDataWgsl data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    return pxgGetCellIndexOffsetWgsl(data, index, offsetX, offsetY, offsetZ, applySubgridOrder);
}

uint pxgGetCellIndexSafeWgsl(PxSparseGridDataWgsl data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    return pxgGetCellIndexOffsetWgsl(data, index, offsetX, offsetY, offsetZ, applySubgridOrder);
}

bool pxgOutOfRangeWgsl(PxSparseGridDataWgsl data, int threadIndex)
{
    const PxSparseGridParams p = data.mGridParams;
    return threadIndex >= int(p.maxNumSubgrids) * int(p.subgridSizeX) * int(p.subgridSizeY) * int(p.subgridSizeZ);
}

bool pxgOutOfActiveCellsWgsl(PxSparseGridDataWgsl data, int threadIndex)
{
    const PxSparseGridParams p = data.mGridParams;
    return threadIndex >= int(pxgArenaU(data.mNumSubgridsInUse)) * int(p.subgridSizeX) * int(p.subgridSizeY) *
        int(p.subgridSizeZ);
}

bool pxgOutOfBoundsWgsl(PxSparseGridDataWgsl data, int4 index)
{
    return index.w >= int(pxgArenaU(data.mNumSubgridsInUse)) || index.w >= int(data.mGridParams.maxNumSubgrids) ||
        index.w == PXG_OUT_OF_BOUNDS;
}

bool pxgIsLastCellWgsl(PxSparseGridDataWgsl data, int threadIndex)
{
    const PxSparseGridParams p = data.mGridParams;
    return threadIndex == int(p.maxNumSubgrids) * int(p.subgridSizeX) * int(p.subgridSizeY) * int(p.subgridSizeZ) - 1;
}

PxVec3 pxgGetLocationWgsl(PxSparseGridDataWgsl data, int4 index)
{
    const uint hash = pxgArenaU(data.mUniqueHashkeyPerSubgrid + uint(index.w) * 4u);
    return pxgGetLocationFromHashkey(hash, data.mGridParams, index);
}

int4 pxgGetCellIndexFromParticleAndTransformToLocalCoordinatesWgsl(PxSparseGridDataWgsl data, inout PxVec3 p)
{
    const int haloSize = 0;
    const PxVec3 subgridDomainSize = pxgGetSubgridDomainSize(data.mGridParams, uint(haloSize));
    const int3 subgridId = pxgCalcSubgridId(p, subgridDomainSize);
    const uint subgridHash = pxgCalcSubgridHash(subgridId);

    uint sortedIdx = 0u;
    const bool hashFound = pxgIsoSparseTryFindHashkeyWgsl(data.mUniqueHashkeyPerSubgrid,
        pxgArenaU(data.mNumSubgridsInUse), subgridHash, sortedIdx);
    if (!hashFound)
        return int4(-1, -1, -1, PXG_OUT_OF_BOUNDS);

    const float dx = data.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const PxVec3 subgridOrigin = pxgVec3(
        float(subgridId.x) * dx * float(int(data.mGridParams.subgridSizeX) - 2 * haloSize),
        float(subgridId.y) * dx * float(int(data.mGridParams.subgridSizeY) - 2 * haloSize),
        float(subgridId.z) * dx * float(int(data.mGridParams.subgridSizeZ) - 2 * haloSize));
    p = p - subgridOrigin;

    int4 result = int4(int(floor(p.x * invDx)), int(floor(p.y * invDx)), int(floor(p.z * invDx)),
        int(sortedIdx));
    result.x = clamp(result.x, 0, int(data.mGridParams.subgridSizeX) - 2 * haloSize - 1);
    result.y = clamp(result.y, 0, int(data.mGridParams.subgridSizeY) - 2 * haloSize - 1);
    result.z = clamp(result.z, 0, int(data.mGridParams.subgridSizeZ) - 2 * haloSize - 1);
    return result;
}

void pxgScSparseCountCellVertsWgsl(PxSparseGridDataWgsl grid, uint firstCellVert, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, 0u);

    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    const float d0 = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValueSparseWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, uint(num));
}

void pxgScSparseCountCellVertsDCWgsl(PxSparseGridDataWgsl grid, uint firstCellVert, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, 0u);

    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValueSparseWgsl(grid, density, xyz, x, y, z);

    uint counter = 0u;
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float p = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((p <= threshold && q >= threshold) || (q <= threshold && p >= threshold))
                ++counter;
        }

    if (counter > 0u)
        counter = 1u;

    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, counter);
}

void pxgScSparseCreateVertsWgsl(PxSparseGridDataWgsl grid, uint firstCellVert, uint numVerticesNumIndices, uint maxVerts,
    uint verts, float threshold, uint density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices,
            min(maxVerts, pxgArenaU(firstCellVert + uint(threadIndex) * 4u)));

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);
    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    uint first = pxgArenaU(firstCellVert + uint(threadIndex) * 4u);

    PxVec3 p = pxgGetLocationWgsl(grid, xyz);

    const float d0 = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 0);
    float ds[3];
    ds[0] = pxgGetGridValueSparseWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 1);

    uint encoded = first;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
        {
            const float t = (d != d0) ? clamp((threshold - d0) / (d - d0), 0.0f, 1.0f) : 0.5f;
            const uint id = first++;

            encoded |= 1u << uint(29 + dim);

            PxVec3 off = pxgVec3Zero();
            pxgSet(off, uint(dim), t * grid.mGridParams.gridSpacing);

            if (id < maxVerts)
                pxgArenaStFloat4(verts + id * 16u, float4(p.x + off.x, p.y + off.y, p.z + off.z, 0.0f));
        }
    }
    pxgArenaSetU(firstCellVert + uint(threadIndex) * 4u, encoded);

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices, min(maxVerts, first));
}

void pxgScSparseCreateVertsDCWgsl(PxSparseGridDataWgsl grid, uint firstCellVert, uint numVerticesNumIndices, uint maxVerts,
    uint verts, float threshold, uint density, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices,
            min(maxVerts, pxgArenaU(firstCellVert + uint(threadIndex) * 4u)));

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);
    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    const uint id = pxgArenaU(firstCellVert + uint(threadIndex) * 4u);
    if (!pxgIsLastCellWgsl(grid, threadIndex) && id == pxgArenaU(firstCellVert + uint(threadIndex + 1) * 4u))
        return;

    PxVec3 p = pxgGetLocationWgsl(grid, xyz);

    float corners[2][2][2];
    for (int x = 0; x <= 1; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z)
                corners[x][y][z] = pxgGetGridValueSparseWgsl(grid, density, xyz, x, y, z);

    uint counter = 0u;
    PxVec3 sum = pxgVec3Zero();
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[a][b][0];
            const float q = corners[a][b][1];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(a), float(b), t);
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[b][0][a];
            const float q = corners[b][1][a];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(float(b), t, float(a));
                ++counter;
            }
        }
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
        {
            const float pp = corners[0][a][b];
            const float q = corners[1][a][b];

            if ((pp <= threshold && q >= threshold) || (q <= threshold && pp >= threshold))
            {
                const float t = (q != pp) ? clamp((threshold - pp) / (q - pp), 0.0f, 1.0f) : 0.5f;
                sum += pxgVec3(t, float(a), float(b));
                ++counter;
            }
        }
    p = p + sum * (grid.mGridParams.gridSpacing / float(counter));

    if (counter > 0u)
        pxgArenaStFloat4(verts + id * 16u, float4(p.x, p.y, p.z, 0.0f));

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices, min(maxVerts, id + 1u));
}

bool pxgScSparseConstructTriangleWgsl(PxSparseGridDataWgsl grid, uint firstCellVert, uint maxVerts, uint maxTriIds,
    int4 xyz, int i, uint firstIn, uint firstOut, inout int buffer[3], bool hasBuffer)
{
    for (int j = 0; j < 3; ++j)
    {
        const int eid = marchingCubesIds[firstIn + uint(i + j)];
        const int edgeNr = marchingCubesEdgeLocations[eid][3];
        const uint nr = pxgGetCellIndexWgsl(grid, xyz, marchingCubesEdgeLocations[eid][0],
            marchingCubesEdgeLocations[eid][1], marchingCubesEdgeLocations[eid][2], false);
        if (nr == PXG_EMPTY_SUBGRID)
            return false;
        const uint id = pxgScDenseGetDecodedId(pxgArenaU(firstCellVert + nr * 4u), uint(edgeNr));
        if (id >= maxVerts || firstOut + uint(j) >= maxTriIds)
            return false;
        if (hasBuffer)
            buffer[j] = int(id);
    }
    return true;
}

void pxgScSparseCountTriIdsWgsl(PxSparseGridDataWgsl grid, uint firstCellTriId, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, 0u);
    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValueSparseWgsl(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int counter = 0;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScSparseConstructTriangleWgsl(grid, 0u, 0xffffffffu, 0xffffffffu, xyz, i, uint(firstIn), 0u,
                buffer, false))
            continue;
        counter += 3;
    }

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, uint(counter));
}

void pxgScSparseCountTriIdsDCWgsl(PxSparseGridDataWgsl grid, uint firstCellTriId, float threshold, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, 0u);

    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    const float d0 = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 0);

    float ds[3];
    ds[0] = pxgGetGridValueSparseWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 1);
    int num = 0;
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        if ((d0 <= threshold && d >= threshold) || (d <= threshold && d0 >= threshold))
            num++;
    }

    pxgArenaSetU(firstCellTriId + uint(threadIndex) * 4u, uint(2 * 3 * num));
}

void pxgScSparseCreateTriIdsWgsl(PxSparseGridDataWgsl grid, uint firstCellVert, uint firstCellTriId,
    uint numVerticesNumIndices, uint triIds, uint maxVerts, uint maxTriIds, float threshold, uint density,
    bool flipTriangleOrientation, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u,
            min(maxTriIds, pxgArenaU(firstCellTriId + uint(threadIndex) * 4u)));

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);
    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    uint firstOut = pxgArenaU(firstCellTriId + uint(threadIndex) * 4u);
    if (!pxgIsLastCellWgsl(grid, threadIndex) && firstOut == pxgArenaU(firstCellTriId + uint(threadIndex + 1) * 4u))
        return;

    int code = 0;
    for (int i = 0; i < 8; i++)
    {
        if (pxgGetGridValueSparseWgsl(grid, density, xyz, marchingCubeCorners[i][0], marchingCubeCorners[i][1],
                marchingCubeCorners[i][2]) >= threshold)
            code |= (1 << i);
    }

    const int firstIn = firstMarchingCubesId[code];
    const int num = firstMarchingCubesId[code + 1] - firstIn;
    int buffer[3];
    for (int i = 0; i < num; i += 3)
    {
        if (!pxgScSparseConstructTriangleWgsl(grid, firstCellVert, maxVerts, maxTriIds, xyz, i, uint(firstIn),
                firstOut, buffer, true))
            continue;
        if (flipTriangleOrientation)
        {
            for (int j = 2; j >= 0; --j)
                pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[j]));
        }
        else
        {
            for (int j = 0; j < 3; ++j)
                pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[j]));
        }
    }

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u, min(maxTriIds, firstOut));
}

void pxgScSparseCreateTriIdsDCWgsl(PxSparseGridDataWgsl grid, uint firstCellVert, uint firstCellTriId,
    uint numVerticesNumIndices, uint verts, uint triIds, uint maxVerts, uint maxTriIds, float threshold,
    uint density, bool flipTriangleOrientation, uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u,
            min(maxTriIds, pxgArenaU(firstCellTriId + uint(threadIndex) * 4u)));

    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    const float d0 = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 0);

    uint firstOut = pxgArenaU(firstCellTriId + uint(threadIndex) * 4u);

    float ds[3];
    ds[0] = pxgGetGridValueSparseWgsl(grid, density, xyz, 1, 0, 0);
    ds[1] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 1, 0);
    ds[2] = pxgGetGridValueSparseWgsl(grid, density, xyz, 0, 0, 1);
    int buffer[4];
    buffer[0] = int(pxgArenaU(firstCellVert + uint(threadIndex) * 4u));
    const PxVec3 v0 = pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[0]) * 16u));
    for (int dim = 0; dim < 3; dim++)
    {
        const float d = ds[dim];
        const bool b1 = d0 <= threshold && d >= threshold;
        const bool b2 = d <= threshold && d0 >= threshold;
        if (b1 || b2)
        {
            const bool flip = flipTriangleOrientation == b1;

            bool skip = false;
            for (int i = 0; i < 3; ++i)
            {
                const uint id = pxgGetCellIndexSafeWgsl(grid, xyz, pxgScDenseOffsets[dim][i][0],
                    pxgScDenseOffsets[dim][i][1], pxgScDenseOffsets[dim][i][2], false);
                if (id == PXG_EMPTY_SUBGRID)
                    skip = true;
                buffer[i + 1] = int(pxgArenaU(firstCellVert + id * 4u));
            }
            if (skip)
                continue;

            bool anyOutOfRange = false;
            for (int i = 0; i < 4; ++i)
                if (buffer[i] >= int(maxVerts))
                    anyOutOfRange = true;
            if (anyOutOfRange)
                continue;

            const int shift = max(0, pxgScDenseIndexOfConcaveCorner(dim, v0,
                pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[1]) * 16u)),
                pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[2]) * 16u)),
                pxgLoad3(pxgArenaLdFloat4(verts + uint(buffer[3]) * 16u)))) % 2;

            for (int i = 0; i < 2; ++i)
            {
                if (firstOut + 3u >= maxTriIds)
                    break;

                pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[shift]));
                if (flip)
                {
                    for (int j = 2; j >= 1; --j)
                        pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[(i + j + shift) % 4]));
                }
                else
                {
                    for (int j = 1; j < 3; ++j)
                        pxgArenaSetU(triIds + firstOut++ * 4u, uint(buffer[(i + j + shift) % 4]));
                }
            }
        }
    }

    if (pxgIsLastCellWgsl(grid, threadIndex))
        pxgArenaSetU(numVerticesNumIndices + 4u, min(maxTriIds, firstOut));
}

void pxgScSparseSmoothNormalsWgsl(uint normals, uint smoothingBuffer, uint triIds, uint numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = pxgArenaU(numVerticesNumIndices + 4u) / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(pxgArenaU(triIds + uint(3 * triNr) * 4u));
        const int id1 = int(pxgArenaU(triIds + uint(3 * triNr + 1) * 4u));
        const int id2 = int(pxgArenaU(triIds + uint(3 * triNr + 2) * 4u));

        const PxVec3 n0 = pxgLoad3(pxgArenaLdFloat4(normals + uint(id0) * 16u));
        const PxVec3 n1 = pxgLoad3(pxgArenaLdFloat4(normals + uint(id1) * 16u));
        const PxVec3 n2 = pxgLoad3(pxgArenaLdFloat4(normals + uint(id2) * 16u));

        const PxVec3 n = pxgScDenseNormalize3(n0 + n1 + n2);

        pxgArenaAtomicAddF3(smoothingBuffer + uint(id0) * 16u, n);
        pxgArenaAtomicAddF3(smoothingBuffer + uint(id1) * 16u, n);
        pxgArenaAtomicAddF3(smoothingBuffer + uint(id2) * 16u, n);
    }
}

void pxgScSparseSmoothNormalsNormalizeWgsl(uint normals, uint smoothingBuffer, uint numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numVertices = pxgArenaU(numVerticesNumIndices);

    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
    {
        const float4 sb = pxgArenaLdFloat4(smoothingBuffer + uint(vNr) * 16u);
        const PxVec4 r = pxgScDenseNormalize4(pxgVec4(sb.x, sb.y, sb.z, sb.w));
        pxgArenaStFloat4(normals + uint(vNr) * 16u, float4(r.x, r.y, r.z, r.w));
        pxgArenaStFloat4(smoothingBuffer + uint(vNr) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}

void pxgScSparseComputeNormalsWgsl(uint verts, uint normals, uint triIds, uint numVerticesNumIndices,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const uint numTriangles = pxgArenaU(numVerticesNumIndices + 4u) / 3u;

    for (int triNr = int(bidX * blockDimX + tidX); triNr < int(numTriangles); triNr += int(blockDimX * gridDimX))
    {
        const int id0 = int(pxgArenaU(triIds + uint(3 * triNr) * 4u));
        const int id1 = int(pxgArenaU(triIds + uint(3 * triNr + 1) * 4u));
        const int id2 = int(pxgArenaU(triIds + uint(3 * triNr + 2) * 4u));

        const PxVec3 p0 = pxgLoad3(pxgArenaLdFloat4(verts + uint(id0) * 16u));
        const PxVec3 p1 = pxgLoad3(pxgArenaLdFloat4(verts + uint(id1) * 16u));
        const PxVec3 p2 = pxgLoad3(pxgArenaLdFloat4(verts + uint(id2) * 16u));
        const PxVec3 n = pxgCross(p1 - p0, p2 - p0);

        pxgArenaAtomicAddF3(normals + uint(id0) * 16u, n);
        pxgArenaAtomicAddF3(normals + uint(id1) * 16u, n);
        pxgArenaAtomicAddF3(normals + uint(id2) * 16u, n);
    }
}

void pxgScSparseNormalizeNormalsWgsl(uint normals, uint numVerticesNumIndices, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    const uint numVertices = pxgArenaU(numVerticesNumIndices);
    for (int vNr = int(bidX * blockDimX + tidX); vNr < int(numVertices); vNr += int(blockDimX * gridDimX))
    {
        const float4 n = pxgArenaLdFloat4(normals + uint(vNr) * 16u);
        const PxVec4 r = pxgScDenseNormalize4(pxgVec4(n.x, n.y, n.z, n.w));
        pxgArenaStFloat4(normals + uint(vNr) * 16u, float4(r.x, r.y, r.z, r.w));
    }
}

void pxgScSparseGridFilterGaussWgsl(PxSparseGridDataWgsl grid, uint source, uint destination, float neighborWeight,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    float w[3];
    w[0] = neighborWeight;
    w[1] = 1.0f;
    w[2] = w[0];

    float weightSum = 0.0f;
    float m = 0.0f;

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);

    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
            {
                const float weight = w[x + 1] * w[y + 1] * w[z + 1];
                weightSum += weight;
                m += weight * pxgGetGridValueSafeSparseWgsl(grid, source, xyz, x, y, z);
            }

    pxgArenaSetF(destination + uint(threadIndex) * 4u, m / weightSum);
}

void pxgScSparseGridFilterDilateErodeWgsl(PxSparseGridDataWgsl grid, uint source, uint destination, float sign,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    const int threadIndex = int(bidX * blockDimX + tidX);
    if (pxgOutOfRangeWgsl(grid, threadIndex))
        return;

    const int4 xyz = pxgGetGridCoordinatesWgsl(grid, threadIndex);

    float m = sign * asfloat(pxgArenaU(source + uint(threadIndex) * 4u));
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
                m = max(m, sign * pxgGetGridValueSafeSparseWgsl(grid, source, xyz, x, y, z));

    pxgArenaSetF(destination + uint(threadIndex) * 4u, sign * m);
}

void pxgScSparseComputeParticleDensityWgsl(PxSparseGridDataWgsl grid, float kernelSize, float restDensity,
    uint deviceParticlePos, int numParticles, uint phases, uint validPhaseMask, uint density,
    uint blockDimX, uint gridDimX, uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (phases != 0u && !((pxgArenaU(phases + uint(pNr) * 4u) & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(pNr) * 16u));
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinatesWgsl(grid, p);

    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float h = kernelSize;
    const float h2 = h * h;
    const float kernelScale = 315.0f / (64.0f * 3.14159265f * h2 * h2 * h2 * h2 * h) / restDensity;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(floor((p.x - h) * invDx)));
    const int upperX = min(xyz.x + upper, int(ceil((p.x + h) * invDx)));
    const int lowerY = max(xyz.y - lower, int(floor((p.y - h) * invDx)));
    const int upperY = min(xyz.y + upper, int(ceil((p.y + h) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(floor((p.z - h) * invDx)));
    const int upperZ = min(xyz.z + upper, int(ceil((p.z + h) * invDx)));

    for (int xi = lowerX; xi <= upperX; xi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int zi = lowerZ; zi <= upperZ; zi++)
            {
                PxVec3 cellPos = pxgVec3(float(xi) * dx, float(yi) * dx, float(zi) * dx);
                PxVec3 r = p - cellPos;
                const float r2 = pxgMagnitudeSquared(r);
                if (r2 < h2)
                {
                    const uint cellNr = pxgGetCellIndexSafeWgsl(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;

                    float w = (h2 - r2);
                    w = kernelScale * w * w * w;

                    pxgArenaAtomicAddF(density + cellNr * 4u, w);
                }
            }
        }
    }
}

void pxgScSparseComputeParticleDensityUsingSDFWgsl(PxSparseGridDataWgsl grid, float kernelSize, uint deviceParticlePos,
    int numParticles, uint phases, uint validPhaseMask, uint activeIndices, uint anisotropy1,
    uint anisotropy2, uint anisotropy3, float anisotropyFactor, uint density, uint blockDimX, uint gridDimX,
    uint tidX, uint bidX)
{
    int pNr = int(bidX * blockDimX + tidX);
    if (pNr >= numParticles)
        return;

    if (activeIndices != 0u)
        pNr = int(pxgArenaU(activeIndices + uint(pNr) * 4u));

    if (phases != 0u && !((pxgArenaU(phases + uint(pNr) * 4u) & validPhaseMask) != 0u))
        return;

    PxVec3 p = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(pNr) * 16u));
    int4 xyz = pxgGetCellIndexFromParticleAndTransformToLocalCoordinatesWgsl(grid, p);

    if (pxgOutOfBoundsWgsl(grid, xyz))
        return;

    anisotropyFactor = 1.0f / anisotropyFactor;
    float4 e1 = anisotropy1 != 0u ? pxgScDenseScaleW(pxgArenaLdFloat4(anisotropy1 + uint(pNr) * 16u), anisotropyFactor)
                                  : float4(1, 0, 0, 1);
    float4 e2 = anisotropy2 != 0u ? pxgScDenseScaleW(pxgArenaLdFloat4(anisotropy2 + uint(pNr) * 16u), anisotropyFactor)
                                  : float4(0, 1, 0, 1);
    float4 e3 = anisotropy3 != 0u ? pxgScDenseScaleW(pxgArenaLdFloat4(anisotropy3 + uint(pNr) * 16u), anisotropyFactor)
                                  : float4(0, 0, 1, 1);

    float4 xTransformInv = float4(e1.x / e1.w, e1.y / e1.w, e1.z / e1.w, 0.0f);
    float4 yTransformInv = float4(e2.x / e2.w, e2.y / e2.w, e2.z / e2.w, 0.0f);
    float4 zTransformInv = float4(e3.x / e3.w, e3.y / e3.w, e3.z / e3.w, 0.0f);

    xTransformInv.w = -pxgScDenseDotXYZ(xTransformInv, p);
    yTransformInv.w = -pxgScDenseDotXYZ(yTransformInv, p);
    zTransformInv.w = -pxgScDenseDotXYZ(zTransformInv, p);

    const float dx = grid.mGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const float scale = 1.0f;

    const int lower = 2;
    const int upper = lower + 1;

    const int lowerX = max(xyz.x - lower, int(ceil((p.x - kernelSize) * invDx)));
    const int upperX = min(xyz.x + upper, int(floor((p.x + kernelSize) * invDx)));
    const int lowerY = max(xyz.y - lower, int(ceil((p.y - kernelSize) * invDx)));
    const int upperY = min(xyz.y + upper, int(floor((p.y + kernelSize) * invDx)));
    const int lowerZ = max(xyz.z - lower, int(ceil((p.z - kernelSize) * invDx)));
    const int upperZ = min(xyz.z + upper, int(floor((p.z + kernelSize) * invDx)));

    for (int zi = lowerZ; zi <= upperZ; zi++)
    {
        for (int yi = lowerY; yi <= upperY; yi++)
        {
            for (int xi = lowerX; xi <= upperX; xi++)
            {
                float4 worldPos = float4(float(xi) * dx, float(yi) * dx, float(zi) * dx, 1.0f);

                PxVec3 localPos = pxgVec3(pxgScDenseDotProduct(xTransformInv, worldPos),
                    pxgScDenseDotProduct(yTransformInv, worldPos), pxgScDenseDotProduct(zTransformInv, worldPos));
                const float distance = scale * pxgMagnitude(localPos);

                const float v = distance - kernelSize;

                if (v < 0.0f)
                {
                    const uint cellNr = pxgGetCellIndexSafeWgsl(grid, xyz, xi - xyz.x, yi - xyz.y, zi - xyz.z, true);
                    if (cellNr == PXG_EMPTY_SUBGRID)
                        continue;
                    if (v < asfloat(pxgArenaU(density + cellNr * 4u)))
                        pxgAtomicMinFloatWgsl(density + cellNr * 4u, v);
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_ComputeParticleDensityUsingSDFSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint deviceParticlePos, int numParticles, uint phases, uint validPhaseMask,
    PxSparseIsosurfaceExtractionDataPackedWgsl data, uint activeIndices, uint anisotropy1, uint anisotropy2,
    uint anisotropy3, float anisotropyFactor)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    pxgScSparseComputeParticleDensityUsingSDFWgsl(grid, asfloat(data.kernelSize), deviceParticlePos,
        numParticles, phases, validPhaseMask, activeIndices, anisotropy1, anisotropy2, anisotropy3,
        anisotropyFactor, data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_ComputeParticleDensitySparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint deviceParticlePos, int numParticles, uint phases, uint validPhaseMask,
    PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    pxgScSparseComputeParticleDensityWgsl(grid, asfloat(data.kernelSize), asfloat(data.restDensity),
        deviceParticlePos, numParticles, phases, validPhaseMask,
        data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountCellVertsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    pxgScSparseCountCellVertsWgsl(grid, data.firstCellVertLo, asfloat(data.threshold),
        data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountCellVertsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    pxgScSparseCountCellVertsDCWgsl(grid, data.firstCellVertLo, asfloat(data.threshold),
        data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateVertsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    pxgScSparseCreateVertsWgsl(grid, data.firstCellVertLo, data.numVerticesNumIndicesLo, data.maxVerts,
        data.vertsLo, asfloat(data.threshold), data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateVertsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    pxgScSparseCreateVertsDCWgsl(grid, data.firstCellVertLo, data.numVerticesNumIndicesLo, data.maxVerts,
        data.vertsLo, asfloat(data.threshold), data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountTriIdsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScSparseCountTriIdsWgsl(grid, firstCellTriId, asfloat(data.threshold), density, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CountTriIdsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScSparseCountTriIdsDCWgsl(grid, firstCellTriId, asfloat(data.threshold), density, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateTriIdsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data,
    uint flipTriangleOrientation)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScSparseCreateTriIdsWgsl(grid, data.firstCellVertLo, firstCellTriId, data.numVerticesNumIndicesLo,
        data.triIdsLo, data.maxVerts, data.maxTriIds, asfloat(data.threshold), density,
        flipTriangleOrientation != 0u, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_CreateTriIdsDCSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseIsosurfaceExtractionDataPackedWgsl data, uint flipTriangleOrientation)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    const uint density = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint firstCellTriId = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScSparseCreateTriIdsDCWgsl(grid, data.firstCellVertLo, firstCellTriId, data.numVerticesNumIndicesLo,
        data.vertsLo, data.triIdsLo, data.maxVerts, data.maxTriIds, asfloat(data.threshold), density,
        flipTriangleOrientation != 0u, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_SmoothNormalsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScSparseSmoothNormalsWgsl(data.normalsLo, data.smoothingBufferLo, data.triIdsLo,
        data.numVerticesNumIndicesLo, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_SmoothNormalsNormalizeSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScSparseSmoothNormalsNormalizeWgsl(data.normalsLo, data.smoothingBufferLo, data.numVerticesNumIndicesLo,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_ComputeNormalsSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScSparseComputeNormalsWgsl(data.vertsLo, data.normalsLo, data.triIdsLo, data.numVerticesNumIndicesLo,
        blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_NormalizeNormalsSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseIsosurfaceExtractionDataPackedWgsl data)
{
    pxgScSparseNormalizeNormalsWgsl(data.normalsLo, data.numVerticesNumIndicesLo, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_GridFilterGaussSparse(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, PxSparseIsosurfaceExtractionDataPackedWgsl data,
    float neighborWeight)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    const uint source = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint destination = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScSparseGridFilterGaussWgsl(grid, source, destination, neighborWeight, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void iso_GridFilterDilateErodeSparse(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxSparseIsosurfaceExtractionDataPackedWgsl data, float sign)
{
    const PxSparseGridDataWgsl grid = pxgIsoSparseGridWgsl(data);
    const uint source = data.swapState == 0u ? data.buffer0Lo : data.buffer1Lo;
    const uint destination = data.swapState == 0u ? data.buffer1Lo : data.buffer0Lo;
    pxgScSparseGridFilterDilateErodeWgsl(grid, source, destination, sign, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}
#endif
