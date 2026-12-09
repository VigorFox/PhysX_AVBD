// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Simulation-controller device mirrors.
//
// The portable runtime and the cross-module device math live in
// `physx/source/gpudevice/slang` (pxg_runtime.slang + pxg_shared_math.slang).
// This file only adds the simulation-controller type mirrors and the
// module-local helpers that are not shared yet:
//   * PxParticleGpu.h, PxgAnisotropyData.h, PxgIsosurfaceData.h,
//     PxgSparseGridDataStandalone.h, PxgDenseGridDataStandalone.h
//   * sparseGridStandalone.cuh / denseGridStandalone.cuh accessors
//   * matrixDecomposition.cuh (Jacobi eigen solver)
//   * float atomicMin (SPIR-V has no float min)
//
// Layouts mirror the host C++ structs in gpusimulationcontroller/include byte-for-byte.

#ifndef PXG_SC_SLANG_RUNTIME_H
#define PXG_SC_SLANG_RUNTIME_H

#include "../../gpudevice/slang/pxg_shared_math.slang"

// The PhysX vector/matrix/quaternion types are aliases of the shared Pxg
// mirrors so the operator overloads (and therefore the arithmetic) are shared.
typedef PxgVec3 PxVec3;
typedef PxgVec4 PxVec4;
typedef PxgQuat PxQuat;
typedef PxgMat33 PxMat33;
typedef PxgTransform PxTransform;
typedef PxgBounds3 PxBounds3;

// PxVec3(0.0f) / PxVec3(1.0f) spellings used by the reference.
PxVec3 pxgSplat3(float s) { return pxgVec3(s, s, s); }

// PxMat33 element accessors (column-major).
PxVec3 pxgMat33Column(PxMat33 m, uint i)
{
    return i == 0u ? m.column0 : (i == 1u ? m.column1 : m.column2);
}
float pxgMat33Elem(PxMat33 m, uint row, uint col) { return pxgGet(pxgMat33Column(m, col), row); }
void pxgMat33SetElem(inout PxMat33 m, uint row, uint col, float v)
{
    if (col == 0u) pxgSet(m.column0, row, v);
    else if (col == 1u) pxgSet(m.column1, row, v);
    else pxgSet(m.column2, row, v);
}



PxMat33 operator+(PxMat33 a, PxMat33 b)
{
    return pxgMat33(a.column0 + b.column0, a.column1 + b.column1, a.column2 + b.column2);
}
PxMat33 operator-(PxMat33 a, PxMat33 b)
{
    return pxgMat33(a.column0 - b.column0, a.column1 - b.column1, a.column2 - b.column2);
}
PxMat33 operator*(PxMat33 a, float s) { return pxgMat33(a.column0 * s, a.column1 * s, a.column2 * s); }
PxMat33 operator*(float s, PxMat33 a) { return pxgMat33(a.column0 * s, a.column1 * s, a.column2 * s); }
void operator+=(inout PxMat33 a, PxMat33 b)
{
    a.column0 += b.column0;
    a.column1 += b.column1;
    a.column2 += b.column2;
}
void operator*=(inout PxMat33 a, float s)
{
    a.column0 *= s;
    a.column1 *= s;
    a.column2 *= s;
}
PxMat33 operator*(PxMat33 a, PxMat33 b) { return pxgMat33Multiply(a, b); }

// PxMat33::outer(a, b) == a * b^T.
PxMat33 pxgMat33Outer(PxVec3 a, PxVec3 b) { return pxgMat33(a * b.x, a * b.y, a * b.z); }

// ---------------------------------------------------------------------------
// PxParticleGpu.h mirrors.

struct PxsParticleMaterialData
{
    float friction;
    float damping;
    float adhesion;
    float gravityScale;
    float adhesionRadiusScale;
};

struct PxGpuParticleData
{
    float mGridCellWidth;
    uint mGridSizeX;
    uint mGridSizeY;
    uint mGridSizeZ;

    float mParticleContactDistance;
    float mParticleContactDistanceInv;
    float mParticleContactDistanceSq;

    uint mNumParticles;
    uint mMaxParticles;
    uint mMaxNeighborhood;
    uint mMaxDiffuseParticles;
    uint mNumParticleBuffers;
};

struct PxGpuParticleSystem
{
    float4* mUnsortedPositions_InvMass;
    float4* mUnsortedVelocities;
    uint* mUnsortedPhaseArray;

    float4* mSortedPositions_InvMass;
    float4* mSortedVelocities;
    uint* mSortedPhaseArray;

    uint* mUnsortedToSortedMapping;
    uint* mSortedToUnsortedMapping;

    uint* mParticleSelfCollisionCount;
    uint* mCollisionIndex;

    PxsParticleMaterialData* mParticleMaterials;
    PxGpuParticleData mCommonData;
};

// PxParticleGpu.h phase helpers.
static const uint PXG_PARTICLE_PHASE_GROUP_MASK = 0x0000ffffu;
static const uint PXG_PARTICLE_PHASE_FLUID = 0x00010000u;
uint pxgGetGroup(uint phase) { return phase & PXG_PARTICLE_PHASE_GROUP_MASK; }
bool pxgGetFluid(uint phase) { return (phase & PXG_PARTICLE_PHASE_FLUID) != 0u; }

// PxgAnisotropyData.h mirrors.
struct PxSmoothedPositionData
{
    PxVec4* mPositions;
    float mSmoothing;
};

struct PxAnisotropyData
{
    PxVec4* mAnisotropy_q1;
    PxVec4* mAnisotropy_q2;
    PxVec4* mAnisotropy_q3;
    float mAnisotropy;
    float mAnisotropyMin;
    float mAnisotropyMax;
    uint mPadding;
};

// ---------------------------------------------------------------------------
// PxSparseGridParams.h / PxgSparseGridDataStandalone.h mirrors.

struct PxSparseGridParams
{
    uint maxNumSubgrids;
    float gridSpacing;
    uint16_t subgridSizeX;
    uint16_t subgridSizeY;
    uint16_t subgridSizeZ;
    uint16_t haloSize;
};

struct PxSparseGridData
{
    PxSparseGridParams mGridParams;
    uint* mUniqueHashkeyPerSubgrid;
    uint* mSubgridNeighbors;
    uint* mNumSubgridsInUse;
    uint* mSubgridOrderMap;
};

static const int PXG_MAX_SPARSEGRID_DIM = 1024;
static const int PXG_MIN_SPARSEGRID_ID = -512;
static const int PXG_MAX_SPARSEGRID_ID = 511;
static const uint PXG_EMPTY_SUBGRID = 0xffffffffu;
static const uint PXG_NEW_SUBGRID = 0xfffffffeu;
static const uint PXG_REUSED_SUBGRID = 0xfffffffdu;
static const int PXG_OUT_OF_BOUNDS = -1;
static const int PXG_SUBGRID_CENTER_IDX = 13;

int pxgClampValue(int f, int a, int b) { return max(a, min(f, b)); }

PxVec3 pxgGetSubgridDomainSize(PxSparseGridParams params, uint haloSize)
{
    const float dx = params.gridSpacing;
    return pxgVec3(dx * float(params.subgridSizeX - 2 * haloSize),
        dx * float(params.subgridSizeY - 2 * haloSize),
        dx * float(params.subgridSizeZ - 2 * haloSize));
}

int3 pxgCalcSubgridId(PxVec3 pos, PxVec3 domainSize)
{
    return int3(int(floor(pos.x / domainSize.x)), int(floor(pos.y / domainSize.y)),
        int(floor(pos.z / domainSize.z)));
}

uint pxgCalcSubgridHash(int3 subgridId)
{
    const int3 shifted = int3(subgridId.x - PXG_MIN_SPARSEGRID_ID, subgridId.y - PXG_MIN_SPARSEGRID_ID,
        subgridId.z - PXG_MIN_SPARSEGRID_ID);
    return uint(PXG_MAX_SPARSEGRID_DIM * PXG_MAX_SPARSEGRID_DIM * shifted.z +
        PXG_MAX_SPARSEGRID_DIM * shifted.y + shifted.x);
}

uint pxgSubgridHashOffset(int3 subgridId, int offsetX, int offsetY, int offsetZ)
{
    subgridId.x += offsetX;
    subgridId.y += offsetY;
    subgridId.z += offsetZ;
    return pxgCalcSubgridHash(subgridId);
}

int pxgSubgridNeighborIndex(int x, int y, int z) { return ((x + 1) + 3 * (y + 1) + 9 * (z + 1)); }

uint pxgSearchSorted(uint* data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;
    while ((right - left) > 1u)
    {
        const uint pos = (left + right) >> 1;
        const uint element = data[pos];
        if (element <= value)
            left = pos;
        else
            right = pos;
    }
    return left;
}

bool pxgTryFindHashkey(uint* sortedHashkey, uint numSubgrids, uint hashToFind, inout uint result)
{
    result = pxgSearchSorted(sortedHashkey, numSubgrids, hashToFind);
    return sortedHashkey[result] == hashToFind;
}

bool pxgIsSubgridInsideRange(int3 val)
{
    return val.x >= PXG_MIN_SPARSEGRID_ID && val.x <= PXG_MAX_SPARSEGRID_ID &&
        val.y >= PXG_MIN_SPARSEGRID_ID && val.y <= PXG_MAX_SPARSEGRID_ID &&
        val.z >= PXG_MIN_SPARSEGRID_ID && val.z <= PXG_MAX_SPARSEGRID_ID;
}

int4 pxgSubgridHashToId(uint hashKey)
{
    const int ihashKey = int(hashKey);
    return int4(ihashKey % PXG_MAX_SPARSEGRID_DIM + PXG_MIN_SPARSEGRID_ID,
        (ihashKey / PXG_MAX_SPARSEGRID_DIM) % PXG_MAX_SPARSEGRID_DIM + PXG_MIN_SPARSEGRID_ID,
        ihashKey / PXG_MAX_SPARSEGRID_DIM / PXG_MAX_SPARSEGRID_DIM + PXG_MIN_SPARSEGRID_ID, 0);
}

int pxgSubgridNeighborOffset(uint* subgridNeighbors, int si, int offsetX, int offsetY, int offsetZ)
{
    return int(subgridNeighbors[27 * si + pxgSubgridNeighborIndex(offsetX, offsetY, offsetZ)]);
}

#if PXG_WGSL
int pxgSubgridNeighborOffsetWgsl(uint subgridNeighbors, int si, int offsetX, int offsetY, int offsetZ)
{
    return int(pxgArenaU(subgridNeighbors + uint(27 * si + pxgSubgridNeighborIndex(offsetX, offsetY, offsetZ)) * 4u));
}
#endif

int pxgMod(int a, int b) { return (a + b) % b; }

uint pxgSparseGridAccess(PxSparseGridParams sparseGridParams, int i, int j, int k, int si,
    uint* subgridOrdering)
{
    if (subgridOrdering != (uint*)0)
        si = int(subgridOrdering[si]);
    return uint(i + int(sparseGridParams.subgridSizeX) *
        (j + int(sparseGridParams.subgridSizeY) * (k + int(sparseGridParams.subgridSizeZ) * si)));
}

uint pxgGetIndex(uint* subgridNeighbors, PxSparseGridParams sparseGridParams, int coordX, int coordY,
    int coordZ, uint si, uint* subgridOrdering)
{
    const int haloSize = 0;
    coordX += haloSize;
    coordY += haloSize;
    coordZ += haloSize;
    const int stepX = coordX < 0 ? -1 : (coordX >= int(sparseGridParams.subgridSizeX) ? 1 : 0);
    const int stepY = coordY < 0 ? -1 : (coordY >= int(sparseGridParams.subgridSizeY) ? 1 : 0);
    const int stepZ = coordZ < 0 ? -1 : (coordZ >= int(sparseGridParams.subgridSizeZ) ? 1 : 0);

    const uint n = uint(pxgSubgridNeighborOffset(subgridNeighbors, int(si), stepX, stepY, stepZ));
    if (n == PXG_EMPTY_SUBGRID)
        return PXG_EMPTY_SUBGRID;

    return pxgSparseGridAccess(sparseGridParams, pxgMod(coordX, int(sparseGridParams.subgridSizeX)),
        pxgMod(coordY, int(sparseGridParams.subgridSizeY)), pxgMod(coordZ, int(sparseGridParams.subgridSizeZ)),
        int(n), subgridOrdering);
}

float pxgGetGridValueNeighbors(uint* subgridNeighbors, float* data, PxSparseGridParams sparseGridParams,
    int coordX, int coordY, int coordZ, uint si, uint* subgridOrdering)
{
    const uint id = pxgGetIndex(subgridNeighbors, sparseGridParams, coordX, coordY, coordZ, si, subgridOrdering);
    if (id == PXG_EMPTY_SUBGRID)
        return 0.0f;
    return data[id];
}

int4 pxgGetCellIndexFromPosition(inout PxVec3 p, PxSparseGridParams sparseGridParams,
    uint* uniqueHashkeyPerSubgrid, uint* numSubgridsInUse)
{
    const int haloSize = 0;
    const PxVec3 subgridDomainSize = pxgGetSubgridDomainSize(sparseGridParams, uint(haloSize));
    const int3 subgridId = pxgCalcSubgridId(p, subgridDomainSize);
    const uint subgridHash = pxgCalcSubgridHash(subgridId);

    uint sortedIdx = 0u;
    const bool hashFound = pxgTryFindHashkey(uniqueHashkeyPerSubgrid, numSubgridsInUse[0], subgridHash, sortedIdx);
    if (!hashFound)
        return int4(-1, -1, -1, PXG_OUT_OF_BOUNDS);

    const float dx = sparseGridParams.gridSpacing;
    const float invDx = 1.0f / dx;

    const PxVec3 subgridOrigin = pxgVec3(
        float(subgridId.x) * dx * float(sparseGridParams.subgridSizeX - 2 * haloSize),
        float(subgridId.y) * dx * float(sparseGridParams.subgridSizeY - 2 * haloSize),
        float(subgridId.z) * dx * float(sparseGridParams.subgridSizeZ - 2 * haloSize));
    p = p - subgridOrigin;

    int4 result = int4(int(floor(p.x * invDx)), int(floor(p.y * invDx)), int(floor(p.z * invDx)),
        int(sortedIdx));
    result.x = clamp(result.x, 0, int(sparseGridParams.subgridSizeX) - 2 * haloSize - 1);
    result.y = clamp(result.y, 0, int(sparseGridParams.subgridSizeY) - 2 * haloSize - 1);
    result.z = clamp(result.z, 0, int(sparseGridParams.subgridSizeZ) - 2 * haloSize - 1);
    return result;
}

PxVec3 pxgGetLocationFromHashkey(uint hash, PxSparseGridParams sparseGridParams, int4 index)
{
    const int haloSize = 0;
    const int4 subgridId = pxgSubgridHashToId(hash);
    const PxVec3 subgridOrigin = pxgVec3(
        float(subgridId.x) * sparseGridParams.gridSpacing * float(sparseGridParams.subgridSizeX - 2 * haloSize),
        float(subgridId.y) * sparseGridParams.gridSpacing * float(sparseGridParams.subgridSizeY - 2 * haloSize),
        float(subgridId.z) * sparseGridParams.gridSpacing * float(sparseGridParams.subgridSizeZ - 2 * haloSize));
    return subgridOrigin + pxgVec3(float(index.x), float(index.y), float(index.z)) * sparseGridParams.gridSpacing;
}

int4 pxgGetGridCoordinatesParams(PxSparseGridParams sparseGridParams, int threadIndex)
{
    const uint numSubgridCells = uint(sparseGridParams.subgridSizeX) * uint(sparseGridParams.subgridSizeY) *
        uint(sparseGridParams.subgridSizeZ);
    const uint si = uint(threadIndex) / numSubgridCells;

    const int localThreadIndex = threadIndex - int(si * numSubgridCells);
    const int xi = localThreadIndex % int(sparseGridParams.subgridSizeX);
    const int yi = (localThreadIndex / int(sparseGridParams.subgridSizeX)) % int(sparseGridParams.subgridSizeY);
    const int zi = localThreadIndex / (int(sparseGridParams.subgridSizeX) * int(sparseGridParams.subgridSizeY));

    const uint haloSize = 0u;
    return int4(xi - int(haloSize), yi - int(haloSize), zi - int(haloSize), int(si));
}

int4 pxgGetGridCoordinates(PxSparseGridData data, int threadIndex)
{
    return pxgGetGridCoordinatesParams(data.mGridParams, threadIndex);
}

uint pxgGetCellIndexOffset(PxSparseGridData data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    return pxgGetIndex(data.mSubgridNeighbors, data.mGridParams, index.x + offsetX, index.y + offsetY,
        index.z + offsetZ, uint(index.w), applySubgridOrder ? data.mSubgridOrderMap : (uint*)0);
}

uint pxgGetCellIndex(PxSparseGridData data, int4 index, bool applySubgridOrder)
{
    const int haloSize = 0;
    index.x += haloSize;
    index.y += haloSize;
    index.z += haloSize;
    return pxgSparseGridAccess(data.mGridParams, index.x, index.y, index.z, index.w,
        applySubgridOrder ? data.mSubgridOrderMap : (uint*)0);
}

uint pxgGetCellIndex(PxSparseGridData data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    return pxgGetCellIndexOffset(data, index, offsetX, offsetY, offsetZ, applySubgridOrder);
}

float pxgGetGridValueData(PxSparseGridData data, float* dataSource, int4 index, int offsetX, int offsetY,
    int offsetZ)
{
    return pxgGetGridValueNeighbors(data.mSubgridNeighbors, dataSource, data.mGridParams, index.x + offsetX,
        index.y + offsetY, index.z + offsetZ, uint(index.w), data.mSubgridOrderMap);
}

float pxgGetGridValue(PxSparseGridData data, float* dataSource, int4 index, int offsetX, int offsetY, int offsetZ)
{
    return pxgGetGridValueData(data, dataSource, index, offsetX, offsetY, offsetZ);
}

float pxgGetGridValueSafe(PxSparseGridData data, float* dataSource, int4 index, int offsetX, int offsetY,
    int offsetZ)
{
    return pxgGetGridValueData(data, dataSource, index, offsetX, offsetY, offsetZ);
}

uint pxgGetCellIndexSafe(PxSparseGridData data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    return pxgGetCellIndexOffset(data, index, offsetX, offsetY, offsetZ, applySubgridOrder);
}

bool pxgOutOfRange(PxSparseGridData data, int threadIndex)
{
    const PxSparseGridParams sparseGridParams = data.mGridParams;
    return threadIndex >= int(sparseGridParams.maxNumSubgrids) * int(sparseGridParams.subgridSizeX) *
        int(sparseGridParams.subgridSizeY) * int(sparseGridParams.subgridSizeZ);
}

bool pxgOutOfActiveCells(PxSparseGridData data, int threadIndex)
{
    const PxSparseGridParams sparseGridParams = data.mGridParams;
    return threadIndex >= int(data.mNumSubgridsInUse[0]) * int(sparseGridParams.subgridSizeX) *
        int(sparseGridParams.subgridSizeY) * int(sparseGridParams.subgridSizeZ);
}

bool pxgOutOfBounds(PxSparseGridData data, int4 index)
{
    return index.w >= int(data.mNumSubgridsInUse[0]) || index.w >= int(data.mGridParams.maxNumSubgrids) ||
        index.w == PXG_OUT_OF_BOUNDS;
}

bool pxgIsLastCell(PxSparseGridData data, int threadIndex)
{
    const PxSparseGridParams sparseGridParams = data.mGridParams;
    return threadIndex == int(sparseGridParams.maxNumSubgrids) * int(sparseGridParams.subgridSizeX) *
        int(sparseGridParams.subgridSizeY) * int(sparseGridParams.subgridSizeZ) - 1;
}

PxVec3 pxgGetLocation(PxSparseGridData data, int4 index)
{
    const PxSparseGridParams sparseGridParams = data.mGridParams;
    const uint hash = data.mUniqueHashkeyPerSubgrid[index.w];
    return pxgGetLocationFromHashkey(hash, sparseGridParams, index);
}

int4 pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(PxSparseGridData data, inout PxVec3 p)
{
    return pxgGetCellIndexFromPosition(p, data.mGridParams, data.mUniqueHashkeyPerSubgrid,
        data.mNumSubgridsInUse);
}

// ---------------------------------------------------------------------------
// PxgDenseGridDataStandalone.h mirrors.

struct PxDenseGridParams
{
    PxVec3 origin;
    uint numCellsX;
    uint numCellsY;
    uint numCellsZ;
    float gridSpacing;
};

struct PxDenseGridData
{
    PxDenseGridParams mGridParams;
};

int pxgGetCellNr(int numCellsX, int numCellsY, int xi, int yi, int zi)
{
    return (zi * numCellsY + yi) * numCellsX + xi;
}

int pxgGetCellNr(int3 gridSize, int xi, int yi, int zi)
{
    return pxgGetCellNr(gridSize.x, gridSize.y, xi, yi, zi);
}

int4 pxgGetCellCoords(int numCellsX, int numCellsY, int cellNr)
{
    int4 result;
    result.x = cellNr % numCellsX;
    cellNr /= numCellsX;
    result.y = cellNr % numCellsY;
    result.z = cellNr / numCellsY;
    result.w = -1;
    return result;
}

int4 pxgGetCellCoords(int3 gridSize, int cellNr) { return pxgGetCellCoords(gridSize.x, gridSize.y, cellNr); }

uint pxgDenseMaxNumCells(PxDenseGridData data)
{
    return data.mGridParams.numCellsX * data.mGridParams.numCellsY * data.mGridParams.numCellsZ;
}

int4 pxgGetGridCoordinates(PxDenseGridData data, int threadIndex)
{
    return pxgGetCellCoords(int(data.mGridParams.numCellsX), int(data.mGridParams.numCellsY), threadIndex);
}

uint pxgGetCellIndex(PxDenseGridData data, int4 index, bool applySubgridOrder)
{
    return uint(pxgGetCellNr(int(data.mGridParams.numCellsX), int(data.mGridParams.numCellsY), index.x, index.y,
        index.z));
}

uint pxgGetCellIndex(PxDenseGridData data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    return uint(pxgGetCellNr(int(data.mGridParams.numCellsX), int(data.mGridParams.numCellsY), index.x + offsetX,
        index.y + offsetY, index.z + offsetZ));
}

uint pxgGetCellIndexSafe(PxDenseGridData data, int4 index, int offsetX, int offsetY, int offsetZ,
    bool applySubgridOrder)
{
    if (index.x + offsetX < 0 || index.y + offsetY < 0 || index.z + offsetZ < 0 ||
        index.x + offsetX >= int(data.mGridParams.numCellsX) ||
        index.y + offsetY >= int(data.mGridParams.numCellsY) ||
        index.z + offsetZ >= int(data.mGridParams.numCellsZ))
        return PXG_EMPTY_SUBGRID;
    return uint(pxgGetCellNr(int(data.mGridParams.numCellsX), int(data.mGridParams.numCellsY), index.x + offsetX,
        index.y + offsetY, index.z + offsetZ));
}

float pxgGetGridValue(PxDenseGridData data, float* dataSource, int4 index, int offsetX, int offsetY, int offsetZ)
{
    return dataSource[pxgGetCellIndex(data, index, offsetX, offsetY, offsetZ, true)];
}

float pxgGetGridValueSafe(PxDenseGridData data, float* dataSource, int4 index, int offsetX, int offsetY,
    int offsetZ)
{
    if (index.x + offsetX < 0 || index.y + offsetY < 0 || index.z + offsetZ < 0 ||
        index.x + offsetX >= int(data.mGridParams.numCellsX) ||
        index.y + offsetY >= int(data.mGridParams.numCellsY) ||
        index.z + offsetZ >= int(data.mGridParams.numCellsZ))
        return 0.0f;
    return dataSource[pxgGetCellIndex(data, index, offsetX, offsetY, offsetZ, true)];
}

bool pxgOutOfRange(PxDenseGridData data, int threadIndex) { return threadIndex >= int(pxgDenseMaxNumCells(data)); }

bool pxgOutOfActiveCells(PxDenseGridData data, int threadIndex)
{
    return threadIndex >= int(pxgDenseMaxNumCells(data));
}

bool pxgOutOfBounds(PxDenseGridData data, int4 index)
{
    return index.x >= int(data.mGridParams.numCellsX) - 1 || index.y >= int(data.mGridParams.numCellsY) - 1 ||
        index.z >= int(data.mGridParams.numCellsZ) - 1 || index.x < 0 || index.y < 0 || index.z < 0;
}

bool pxgIsLastCell(PxDenseGridData data, int threadIndex)
{
    return threadIndex == (int(data.mGridParams.numCellsX) - 1) * (int(data.mGridParams.numCellsY) - 1) *
        (int(data.mGridParams.numCellsZ) - 1) - 1;
}

PxVec3 pxgGetLocation(PxDenseGridData data, int4 index)
{
    return data.mGridParams.origin +
        pxgVec3(float(index.x), float(index.y), float(index.z)) * data.mGridParams.gridSpacing;
}

int4 pxgGetCellIndexFromParticleAndTransformToLocalCoordinates(PxDenseGridData data, inout PxVec3 p)
{
    p = p - data.mGridParams.origin;
    const float invDx = 1.0f / data.mGridParams.gridSpacing;
    const int cxi = int(floor(p.x * invDx));
    const int cyi = int(floor(p.y * invDx));
    const int czi = int(floor(p.z * invDx));
    return int4(cxi, cyi, czi, -1);
}

// ---------------------------------------------------------------------------
// PxgIsosurfaceData.h mirrors.

struct PxIsosurfaceExtractionData
{
    PxDenseGridData mGrid;
    float kernelSize;
    float restDensity;
    float threshold;

    float* buffer[2];
    uint* firstCellVert;

    uint swapState;

    uint* numVerticesNumIndices;
    uint maxVerts;
    uint maxTriIds;

    PxVec4* verts;
    PxVec4* normals;
    uint* triIds;

    PxVec4* smoothingBuffer;
};

struct PxSparseIsosurfaceExtractionData
{
    PxSparseGridData mGrid;
    float* buffer[2];

    float kernelSize;
    float restDensity;
    float threshold;
    uint* firstCellVert;

    uint swapState;

    uint* numVerticesNumIndices;
    uint maxVerts;
    uint maxTriIds;

    PxVec4* verts;
    PxVec4* normals;
    uint* triIds;

    PxVec4* smoothingBuffer;
};

float* pxgDensity(PxIsosurfaceExtractionData data) { return data.buffer[data.swapState]; }
uint* pxgFirstCellTriId(PxIsosurfaceExtractionData data) { return (uint*)data.buffer[1u - data.swapState]; }
float pxgGetSpacing(PxIsosurfaceExtractionData data) { return data.mGrid.mGridParams.gridSpacing; }
uint pxgMaxNumCells(PxIsosurfaceExtractionData data) { return pxgDenseMaxNumCells(data.mGrid); }

float* pxgDensity(PxSparseIsosurfaceExtractionData data) { return data.buffer[data.swapState]; }
uint* pxgFirstCellTriId(PxSparseIsosurfaceExtractionData data) { return (uint*)data.buffer[1u - data.swapState]; }
float pxgGetSpacing(PxSparseIsosurfaceExtractionData data) { return data.mGrid.mGridParams.gridSpacing; }
uint pxgMaxNumCells(PxSparseIsosurfaceExtractionData data)
{
    const PxSparseGridParams params = data.mGrid.mGridParams;
    return params.maxNumSubgrids * uint(params.subgridSizeX) * uint(params.subgridSizeY) *
        uint(params.subgridSizeZ);
}

// ---------------------------------------------------------------------------
// matrixDecomposition.cuh: Jacobi eigen decomposition of a symmetric 3x3.

void pxgJacobiRotateT(inout float A[9], inout float R[9], int p, int q, int k)
{
    const int pq_index = 3 * q + p;
    const int qp_index = 3 * p + q;
    const int pp_index = 3 * p + p;
    const int qq_index = 3 * q + q;

    if (A[pq_index] == 0.0f)
        return;

    const float d = (A[pp_index] - A[qq_index]) / (2.0f * A[pq_index]);
    const float dSqPlus1 = d * d + 1.0f;
    float t = 1.0f / (abs(d) + sqrt(dSqPlus1));
    t = copysign(t, d);
    const float c = 1.0f * rsqrt(t * t + 1.0f);
    const float s = t * c;

    A[pp_index] += t * A[pq_index];
    A[qq_index] -= t * A[pq_index];
    A[pq_index] = 0.0f;
    A[qp_index] = 0.0f;

    const int kp = p * 3 + k;
    const int kq = q * 3 + k;
    const int pk = k * 3 + p;
    const int qk = k * 3 + q;

    const float Akp = c * A[kp] + s * A[kq];
    const float Akq = -s * A[kp] + c * A[kq];
    A[kp] = Akp;
    A[pk] = Akp;
    A[kq] = Akq;
    A[qk] = Akq;

    const int kp0 = p * 3 + 0;
    const int kq0 = q * 3 + 0;
    const float Rkp0 = c * R[kp0] + s * R[kq0];
    const float Rkq0 = -s * R[kp0] + c * R[kq0];
    R[kp0] = Rkp0;
    R[kq0] = Rkq0;

    const int kp1 = p * 3 + 1;
    const int kq1 = q * 3 + 1;
    const float Rkp1 = c * R[kp1] + s * R[kq1];
    const float Rkq1 = -s * R[kp1] + c * R[kq1];
    R[kp1] = Rkp1;
    R[kq1] = Rkq1;

    const int kp2 = p * 3 + 2;
    const int kq2 = q * 3 + 2;
    const float Rkp2 = c * R[kp2] + s * R[kq2];
    const float Rkq2 = -s * R[kp2] + c * R[kq2];
    R[kp2] = Rkp2;
    R[kq2] = Rkq2;
}

void pxgEigenDecomposition(inout PxMat33 A, out PxMat33 R, int numJacobiIterations)
{
    const float epsilon = 1e-15f;

    R = pxgMat33Identity();

    float fA[9];
    float fR[9];
    fA[0] = A.column0.x; fA[1] = A.column1.x; fA[2] = A.column2.x;
    fA[3] = A.column0.y; fA[4] = A.column1.y; fA[5] = A.column2.y;
    fA[6] = A.column0.z; fA[7] = A.column1.z; fA[8] = A.column2.z;
    for (int i = 0; i < 9; ++i) fR[i] = 0.0f;
    fR[0] = 1.0f; fR[4] = 1.0f; fR[8] = 1.0f;

    for (int i = 0; i < numJacobiIterations; i++)
    {
        int j = 0;
        float mx = abs(fA[3]);
        float a = abs(fA[6]);
        if (a > mx) { j = 1; mx = a; }
        a = abs(fA[7]);
        if (a > mx) { j = 2; mx = a; }

        if (mx < epsilon) break;

        if (j == 0) pxgJacobiRotateT(fA, fR, 0, 1, 2);
        else if (j == 1) pxgJacobiRotateT(fA, fR, 0, 2, 1);
        else pxgJacobiRotateT(fA, fR, 1, 2, 0);
    }

    A.column0.x = fA[0]; A.column1.x = fA[1]; A.column2.x = fA[2];
    A.column0.y = fA[3]; A.column1.y = fA[4]; A.column2.y = fA[5];
    A.column0.z = fA[6]; A.column1.z = fA[7]; A.column2.z = fA[8];

    R.column0.x = fR[0]; R.column1.x = fR[1]; R.column2.x = fR[2];
    R.column0.y = fR[3]; R.column1.y = fR[4]; R.column2.y = fR[5];
    R.column0.z = fR[6]; R.column1.z = fR[7]; R.column2.z = fR[8];
}

void pxgEigenDecomposition(inout PxMat33 A, out PxMat33 R) { pxgEigenDecomposition(A, R, 4); }

// ---------------------------------------------------------------------------
// float4 / int4 helpers used across the simulation-controller kernels.

float4 pxgMakeFloat4(PxVec3 v, float w) { return float4(v.x, v.y, v.z, w); }
PxVec3 pxgLoad3(float4 v) { return pxgVec3(v.x, v.y, v.z); }
PxVec4 pxgLoad4(float4 v) { return pxgVec4(v.x, v.y, v.z, v.w); }
PxVec3 pxgLoad3(PxgVec4 v) { return pxgVec3(v.x, v.y, v.z); }
PxVec4 pxgLoad4(PxgVec4 v) { return v; }

// atomicMin on a float, as an integer compare-and-swap loop (SPIR-V/WGSL have no float CAS/min).
void pxgAtomicMinFloat(float* address, float value)
{
    uint* uAddress = (uint*)uint64_t(address);
    uint oldBits = *uAddress;
    while (true)
    {
        if (asfloat(oldBits) <= value)
            return;
        uint prevBits = 0u;
        InterlockedCompareExchange(*uAddress, oldBits, asuint(value), prevBits);
        if (prevBits == oldBits)
            return;
        oldBits = prevBits;
    }
}

// atomicMax on a float, as an integer compare-and-swap loop.
void pxgAtomicMaxFloat(float* address, float value)
{
    uint* uAddress = (uint*)uint64_t(address);
    uint oldBits = *uAddress;
    while (true)
    {
        if (asfloat(oldBits) >= value)
            return;
        uint prevBits = 0u;
        InterlockedCompareExchange(*uAddress, oldBits, asuint(value), prevBits);
        if (prevBits == oldBits)
            return;
        oldBits = prevBits;
    }
}

// uint atomicAdd returning the previous value (atomicAdd).
uint pxgAtomicAddU32(uint* target, uint v)
{
    uint original;
    InterlockedAdd(*target, v, original);
    return original;
}

#endif
