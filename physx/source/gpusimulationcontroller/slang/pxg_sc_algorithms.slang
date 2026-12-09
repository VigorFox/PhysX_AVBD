// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/algorithms.cu
// (7 entry points).
//
// Portability notes:
//   * `extern __shared__ PxU32 sumsMemory[]` becomes one file-scope
//     `groupshared` array per element type (Slang requires file scope).
//   * `blockDim.x` / `gridDim.x` / `threadIdx.x` / `blockIdx.x` are passed
//     explicitly as `blockDimX` / `gridDimX` and read from
//     `SV_GroupThreadID.x` / `SV_GroupID.x`.
//   * `__shfl_up_sync` on 64-bit values is two 32-bit `WaveShuffle`s, which is
//     what nvcc emits for the reference as well.

#include "pxg_sc_runtime.slang"

// ---------------------------------------------------------------------------
// int4x4 (16 ints) and its shuffle/scan helpers.

struct int4x4
{
    int4 data[4];
};

int4x4 pxgScMakeInt16(int4 a, int4 b, int4 c, int4 d)
{
    int4x4 result;
    result.data[0] = a;
    result.data[1] = b;
    result.data[2] = c;
    result.data[3] = d;
    return result;
}

int4x4 pxgScZeroInt16() { return pxgScMakeInt16(int4(0, 0, 0, 0), int4(0, 0, 0, 0), int4(0, 0, 0, 0), int4(0, 0, 0, 0)); }

int4 operator+(int4 lhs, int4 rhs) { return int4(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w); }
int4x4 operator+(int4x4 lhs, int4x4 rhs)
{
    return pxgScMakeInt16(lhs.data[0] + rhs.data[0], lhs.data[1] + rhs.data[1], lhs.data[2] + rhs.data[2],
        lhs.data[3] + rhs.data[3]);
}

#if !PXG_WGSL
int4 pxgScShflUp(int4 var, uint delta, int width)
{
    const uint lane = (pxgLaneIndex() - delta) & (PXG_WARP_SIZE - 1u);
    return int4(WaveShuffle(var.x, lane), WaveShuffle(var.y, lane), WaveShuffle(var.z, lane),
        WaveShuffle(var.w, lane));
}

int4x4 pxgScShflUp(int4x4 var, uint delta, int width)
{
    return pxgScMakeInt16(pxgScShflUp(var.data[0], delta, width), pxgScShflUp(var.data[1], delta, width),
        pxgScShflUp(var.data[2], delta, width), pxgScShflUp(var.data[3], delta, width));
}

uint pxgScShflUp(uint var, uint delta, int width) { return pxgShflUp(var, delta); }
int pxgScShflUp(int var, uint delta, int width) { return int(pxgShflUp(uint(var), delta)); }

uint64_t pxgScShflUp64(uint64_t value, uint delta)
{
    const uint lane = (pxgLaneIndex() - delta) & (PXG_WARP_SIZE - 1u);
    const uint lo = WaveShuffle(uint(value & 0xffffffffull), lane);
    const uint hi = WaveShuffle(uint(value >> 32ull), lane);
    return (uint64_t(hi) << 32ull) | uint64_t(lo);
}

uint64_t pxgScShflUp(uint64_t var, uint delta, int width) { return pxgScShflUp64(var, delta); }
#endif

#if !PXG_WGSL
// ---------------------------------------------------------------------------
// warpScan: inclusive scan across the warp, broadcast to every lane.

void pxgScWarpScan(inout uint value, int lane_id)
{
    for (int i = 1; i <= 32; i *= 2)
    {
        const uint n = pxgScShflUp(value, uint(i), 32);
        if (lane_id >= i) value = value + n;
    }
}

void pxgScWarpScan(inout int4 value, int lane_id)
{
    for (int i = 1; i <= 32; i *= 2)
    {
        const int4 n = pxgScShflUp(value, uint(i), 32);
        if (lane_id >= i) value = value + n;
    }
}

void pxgScWarpScan(inout int4x4 value, int lane_id)
{
    for (int i = 1; i <= 32; i *= 2)
    {
        const int4x4 n = pxgScShflUp(value, uint(i), 32);
        if (lane_id >= i) value = value + n;
    }
}

void pxgScWarpScan(inout uint64_t value, int lane_id)
{
    for (int i = 1; i <= 32; i *= 2)
    {
        const uint64_t n = pxgScShflUp64(value, uint(i));
        if (lane_id >= i) value = value + n;
    }
}

// ---------------------------------------------------------------------------
// Per-block scan. The reference keeps the warp sums in dynamic shared memory;
// Slang needs one file-scope groupshared array per element type.

groupshared uint pxgScScanSumsU32[32];
groupshared int4 pxgScScanSumsI4[32];
groupshared int4x4 pxgScScanSumsI16[32];
groupshared uint64_t pxgScScanSumsU64[32];

uint pxgScScanPerBlock(uint value, uint id, uint* sum, uint tidX, uint blockDimX)
{
    const int lane_id = int(id % PXG_WARP_SIZE);
    const int warp_id = int(tidX / PXG_WARP_SIZE);
    const uint numWarps = blockDimX / PXG_WARP_SIZE;

    pxgScWarpScan(value, lane_id);

    GroupMemoryBarrierWithGroupSync();

    if (tidX % PXG_WARP_SIZE == PXG_WARP_SIZE - 1u)
        pxgScScanSumsU32[warp_id] = value;

    GroupMemoryBarrierWithGroupSync();

    if (warp_id == 0 && lane_id < int(numWarps))
    {
        uint warp_sum = pxgScScanSumsU32[lane_id];
        for (int i = 1; i <= int(numWarps); i *= 2)
        {
            const uint n = pxgScShflUp(warp_sum, uint(i), PXG_WARP_SIZE);
            if (lane_id >= i) warp_sum = warp_sum + n;
        }
        pxgScScanSumsU32[lane_id] = warp_sum;
    }

    GroupMemoryBarrierWithGroupSync();

    uint blockSum = 0u;
    if (warp_id > 0)
        blockSum = pxgScScanSumsU32[warp_id - 1];

    value = value + blockSum;

    if (sum != 0 && tidX == blockDimX - 1u)
        *sum = value;

    return value;
}

int4 pxgScScanPerBlock(int4 value, uint id, int4* sum, uint tidX, uint blockDimX)
{
    const int lane_id = int(id % PXG_WARP_SIZE);
    const int warp_id = int(tidX / PXG_WARP_SIZE);
    const uint numWarps = blockDimX / PXG_WARP_SIZE;

    pxgScWarpScan(value, lane_id);

    GroupMemoryBarrierWithGroupSync();

    if (tidX % PXG_WARP_SIZE == PXG_WARP_SIZE - 1u)
        pxgScScanSumsI4[warp_id] = value;

    GroupMemoryBarrierWithGroupSync();

    if (warp_id == 0 && lane_id < int(numWarps))
    {
        int4 warp_sum = pxgScScanSumsI4[lane_id];
        for (int i = 1; i <= int(numWarps); i *= 2)
        {
            const int4 n = pxgScShflUp(warp_sum, uint(i), PXG_WARP_SIZE);
            if (lane_id >= i) warp_sum = warp_sum + n;
        }
        pxgScScanSumsI4[lane_id] = warp_sum;
    }

    GroupMemoryBarrierWithGroupSync();

    int4 blockSum = int4(0, 0, 0, 0);
    if (warp_id > 0)
        blockSum = pxgScScanSumsI4[warp_id - 1];

    value = value + blockSum;

    if (sum != 0 && tidX == blockDimX - 1u)
        *sum = value;

    return value;
}

int4x4 pxgScScanPerBlock(int4x4 value, uint id, int4x4* sum, uint tidX, uint blockDimX)
{
    const int lane_id = int(id % PXG_WARP_SIZE);
    const int warp_id = int(tidX / PXG_WARP_SIZE);
    const uint numWarps = blockDimX / PXG_WARP_SIZE;

    pxgScWarpScan(value, lane_id);

    GroupMemoryBarrierWithGroupSync();

    if (tidX % PXG_WARP_SIZE == PXG_WARP_SIZE - 1u)
        pxgScScanSumsI16[warp_id] = value;

    GroupMemoryBarrierWithGroupSync();

    if (warp_id == 0 && lane_id < int(numWarps))
    {
        int4x4 warp_sum = pxgScScanSumsI16[lane_id];
        for (int i = 1; i <= int(numWarps); i *= 2)
        {
            const int4x4 n = pxgScShflUp(warp_sum, uint(i), PXG_WARP_SIZE);
            if (lane_id >= i) warp_sum = warp_sum + n;
        }
        pxgScScanSumsI16[lane_id] = warp_sum;
    }

    GroupMemoryBarrierWithGroupSync();

    int4x4 blockSum = pxgScZeroInt16();
    if (warp_id > 0)
        blockSum = pxgScScanSumsI16[warp_id - 1];

    value = value + blockSum;

    if (sum != 0 && tidX == blockDimX - 1u)
        *sum = value;

    return value;
}

uint64_t pxgScScanPerBlock(uint64_t value, uint id, out uint64_t sum, uint tidX, uint blockDimX)
{
    sum = 0ull;
    const int lane_id = int(id % PXG_WARP_SIZE);
    const int warp_id = int(tidX / PXG_WARP_SIZE);
    const uint numWarps = blockDimX / PXG_WARP_SIZE;

    pxgScWarpScan(value, lane_id);

    GroupMemoryBarrierWithGroupSync();

    if (tidX % PXG_WARP_SIZE == PXG_WARP_SIZE - 1u)
        pxgScScanSumsU64[warp_id] = value;

    GroupMemoryBarrierWithGroupSync();

    if (warp_id == 0 && lane_id < int(numWarps))
    {
        uint64_t warp_sum = pxgScScanSumsU64[lane_id];
        for (int i = 1; i <= int(numWarps); i *= 2)
        {
            const uint64_t n = pxgScShflUp64(warp_sum, uint(i));
            if (lane_id >= i) warp_sum = warp_sum + n;
        }
        pxgScScanSumsU64[lane_id] = warp_sum;
    }

    GroupMemoryBarrierWithGroupSync();

    uint64_t blockSum = 0ull;
    if (warp_id > 0)
        blockSum = pxgScScanSumsU64[warp_id - 1];

    value = value + blockSum;

    if (tidX == blockDimX - 1u)
        sum = value;

    return value;
}
#endif

#if PXG_WGSL
groupshared uint pxgScScanSumsU32Wgsl[32];
groupshared int4 pxgScScanSumsI4Wgsl[32];
groupshared uint2 pxgScScanSumsU64Wgsl[32];

int4 pxgScArenaLdInt4Wgsl(uint w)
{
    return int4(pxgArenaI(w + 0u), pxgArenaI(w + 4u), pxgArenaI(w + 8u), pxgArenaI(w + 12u));
}

void pxgScArenaStInt4Wgsl(uint w, int4 v)
{
    pxgArenaSetI(w + 0u, v.x);
    pxgArenaSetI(w + 4u, v.y);
    pxgArenaSetI(w + 8u, v.z);
    pxgArenaSetI(w + 12u, v.w);
}

uint2 pxgScAddU64Wgsl(uint2 a, uint2 b)
{
    const uint lo = a.x + b.x;
    const uint carry = lo < a.x ? 1u : 0u;
    return uint2(lo, a.y + b.y + carry);
}

int4 pxgScShflUpI4Wgsl(int4 v, uint delta)
{
    return int4(
        asint(pxgShflUp(asuint(v.x), delta)),
        asint(pxgShflUp(asuint(v.y), delta)),
        asint(pxgShflUp(asuint(v.z), delta)),
        asint(pxgShflUp(asuint(v.w), delta)));
}

void pxgScWarpScanU32Wgsl(inout uint value, uint lane_id)
{
    for (uint i = 1u; i < PXG_WARP_SIZE; i <<= 1u)
    {
        const uint n = pxgShflUp(value, i);
        if (lane_id >= i) value = value + n;
    }
}

void pxgScWarpScanI4Wgsl(inout int4 value, uint lane_id)
{
    for (uint i = 1u; i < PXG_WARP_SIZE; i <<= 1u)
    {
        const int4 n = pxgScShflUpI4Wgsl(value, i);
        if (lane_id >= i) value = value + n;
    }
}

void pxgScWarpScanU64Wgsl(inout uint2 value, uint lane_id)
{
    for (uint i = 1u; i < PXG_WARP_SIZE; i <<= 1u)
    {
        const uint lo = pxgShflUp(value.x, i);
        const uint hi = pxgShflUp(value.y, i);
        if (lane_id >= i) value = pxgScAddU64Wgsl(value, uint2(lo, hi));
    }
}

uint pxgScScanPerBlockU32Wgsl(uint value, uint tidX, uint blockDimX, uint sumAddr)
{
    const uint lane_id = tidX & (PXG_WARP_SIZE - 1u);
    const uint warp_id = tidX / PXG_WARP_SIZE;
    const uint numWarps = blockDimX / PXG_WARP_SIZE;

    pxgScWarpScanU32Wgsl(value, lane_id);

    GroupMemoryBarrierWithGroupSync();

    if (lane_id == PXG_WARP_SIZE - 1u)
        pxgScScanSumsU32Wgsl[warp_id] = value;

    GroupMemoryBarrierWithGroupSync();

    if (tidX == 0u)
    {
        uint acc = 0u;
        for (uint w = 0u; w < numWarps; ++w)
        {
            acc += pxgScScanSumsU32Wgsl[w];
            pxgScScanSumsU32Wgsl[w] = acc;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint blockSum = warp_id > 0u ? pxgScScanSumsU32Wgsl[warp_id - 1u] : 0u;
    value = value + blockSum;

    if (sumAddr != 0u && tidX == blockDimX - 1u)
        pxgArenaSetU(sumAddr, value);

    return value;
}

int4 pxgScScanPerBlockI4Wgsl(int4 value, uint tidX, uint blockDimX, uint sumAddr)
{
    const uint lane_id = tidX & (PXG_WARP_SIZE - 1u);
    const uint warp_id = tidX / PXG_WARP_SIZE;
    const uint numWarps = blockDimX / PXG_WARP_SIZE;

    pxgScWarpScanI4Wgsl(value, lane_id);

    GroupMemoryBarrierWithGroupSync();

    if (lane_id == PXG_WARP_SIZE - 1u)
        pxgScScanSumsI4Wgsl[warp_id] = value;

    GroupMemoryBarrierWithGroupSync();

    if (tidX == 0u)
    {
        int4 acc = int4(0, 0, 0, 0);
        for (uint w = 0u; w < numWarps; ++w)
        {
            acc = acc + pxgScScanSumsI4Wgsl[w];
            pxgScScanSumsI4Wgsl[w] = acc;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const int4 blockSum = warp_id > 0u ? pxgScScanSumsI4Wgsl[warp_id - 1u] : int4(0, 0, 0, 0);
    value = value + blockSum;

    if (sumAddr != 0u && tidX == blockDimX - 1u)
        pxgScArenaStInt4Wgsl(sumAddr, value);

    return value;
}

uint2 pxgScScanPerBlockU64Wgsl(uint2 value, out uint2 sum, uint tidX, uint blockDimX)
{
    sum = uint2(0u, 0u);
    const uint lane_id = tidX & (PXG_WARP_SIZE - 1u);
    const uint warp_id = tidX / PXG_WARP_SIZE;
    const uint numWarps = blockDimX / PXG_WARP_SIZE;

    pxgScWarpScanU64Wgsl(value, lane_id);

    GroupMemoryBarrierWithGroupSync();

    if (lane_id == PXG_WARP_SIZE - 1u)
        pxgScScanSumsU64Wgsl[warp_id] = value;

    GroupMemoryBarrierWithGroupSync();

    if (tidX == 0u)
    {
        uint2 acc = uint2(0u, 0u);
        for (uint w = 0u; w < numWarps; ++w)
        {
            acc = pxgScAddU64Wgsl(acc, pxgScScanSumsU64Wgsl[w]);
            pxgScScanSumsU64Wgsl[w] = acc;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint2 blockSum = warp_id > 0u ? pxgScScanSumsU64Wgsl[warp_id - 1u] : uint2(0u, 0u);
    value = pxgScAddU64Wgsl(value, blockSum);

    if (tidX == blockDimX - 1u)
        sum = value;

    return value;
}

void pxgScExclusiveSumInt16Wgsl(uint valuesAddr, uint tidX, bool active)
{
    GroupMemoryBarrierWithGroupSync();
    uint value = (active && tidX < 16u) ? pxgArenaU(valuesAddr + tidX * 4u) : 0u;
    pxgScWarpScanU32Wgsl(value, tidX & (PXG_WARP_SIZE - 1u));
    GroupMemoryBarrierWithGroupSync();
    if (active)
    {
        if (tidX < 15u)
            pxgArenaSetU(valuesAddr + (tidX + 1u) * 4u, value);
        if (tidX == 15u)
            pxgArenaSetU(valuesAddr, 0u);
    }
}

uint pxgScExtract10BitsU64Wgsl(uint2 v, int slot)
{
    if (slot == 0) return v.x & 0x3FFu;
    if (slot == 1) return (v.x >> 10u) & 0x3FFu;
    if (slot == 2) return (v.x >> 20u) & 0x3FFu;
    if (slot == 3) return ((v.x >> 30u) | (v.y << 2u)) & 0x3FFu;
    if (slot == 4) return (v.y >> 8u) & 0x3FFu;
    return (v.y >> 18u) & 0x3FFu;
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void scanPerBlockKernel(uint data, uint result, uint partialSums, uint length, uint exclusiveScan,
    uint totalSum, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(1024u);
    const uint id = groupId.x * blockDimX + groupThreadId.x;
    uint value = id < length ? pxgArenaU(data + id * 4u) : 0u;
    const uint partialAddr = partialSums != 0u ? partialSums + groupId.x * 4u : 0u;
    value = pxgScScanPerBlockU32Wgsl(value, groupThreadId.x, blockDimX, partialAddr);
    if (totalSum != 0u && id == length - 1u)
        pxgArenaSetU(totalSum, value);

    if (id < length && result != 0u)
    {
        if (exclusiveScan == 0u)
            pxgArenaSetU(result + id * 4u, value);
        else
        {
            if (groupThreadId.x + 1u < blockDimX && id + 1u < length)
                pxgArenaSetU(result + (id + 1u) * 4u, value);
            if (groupThreadId.x == 0u)
                pxgArenaSetU(result + id * 4u, 0u);
        }
    }
}

[shader("compute")]
[numthreads(512, 1, 1)]
void scanPerBlockKernel4x4(uint data, uint result, uint partialSums, uint length, uint exclusiveScan,
    uint totalSum, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(512u);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint id = groupId.x * blockDimX + groupThreadId.x;
    uint rAddr = 0u;
    if (id < length && result != 0u)
    {
        if (exclusiveScan == 0u)
            rAddr = result + id * 64u;
        else
        {
            if (groupThreadId.x + 1u < blockDimX && id + 1u < length)
                rAddr = result + (id + 1u) * 64u;
            if (groupThreadId.x == 0u)
            {
                const int4 z = int4(0, 0, 0, 0);
                pxgScArenaStInt4Wgsl(result + id * 64u + 0u, z);
                pxgScArenaStInt4Wgsl(result + id * 64u + 16u, z);
                pxgScArenaStInt4Wgsl(result + id * 64u + 32u, z);
                pxgScArenaStInt4Wgsl(result + id * 64u + 48u, z);
            }
        }
    }

    for (uint i = 0u; i < 4u; ++i)
    {
        int4 value = id < length ? pxgScArenaLdInt4Wgsl(data + id * 64u + i * 16u) : int4(0, 0, 0, 0);
        const uint pAddr = partialSums != 0u ? (partialSums + groupId.x * 64u + i * 16u) : 0u;
        value = pxgScScanPerBlockI4Wgsl(value, groupThreadId.x, blockDimX, pAddr);
        if (rAddr != 0u)
            pxgScArenaStInt4Wgsl(rAddr + i * 16u, value);
        if (totalSum != 0u && id == length - 1u)
            pxgScArenaStInt4Wgsl(totalSum + i * 16u, value);
    }

    pxgScExclusiveSumInt16Wgsl(totalSum, groupThreadId.x, (totalSum != 0u) && (gridDimX == 1u));
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void addBlockSumsKernel(uint partialSums, uint data, uint length, uint totalSum,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint id = groupId.x * pxgBlockDimX(1024u) + groupThreadId.x;

    if (id >= length)
        return;

    const uint ps = pxgArenaU(partialSums + groupId.x * 4u);
    if (totalSum != 0u && id == length - 1u)
        pxgArenaSetU(totalSum, pxgArenaU(totalSum) + ps);

    if (data != 0u)
        pxgArenaSetU(data + id * 4u, pxgArenaU(data + id * 4u) + ps);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void addBlockSumsKernel4x4(uint partialSums, uint data, uint length, uint totalSum,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(1024u);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint id = groupId.x * blockDimX + groupThreadId.x;

    if (totalSum != 0u && id == length - 1u)
    {
        for (uint i = 0u; i < 4u; ++i)
        {
            const int4 t = pxgScArenaLdInt4Wgsl(totalSum + i * 16u) +
                pxgScArenaLdInt4Wgsl(partialSums + groupId.x * 64u + i * 16u);
            pxgScArenaStInt4Wgsl(totalSum + i * 16u, t);
        }
    }

    if (data != 0u && id < length)
    {
        for (uint i = 0u; i < 4u; ++i)
        {
            const int4 v = pxgScArenaLdInt4Wgsl(data + id * 64u + i * 16u) +
                pxgScArenaLdInt4Wgsl(partialSums + groupId.x * 64u + i * 16u);
            pxgScArenaStInt4Wgsl(data + id * 64u + i * 16u, v);
        }
    }

    pxgScExclusiveSumInt16Wgsl(totalSum, groupThreadId.x, (totalSum != 0u) && (groupId.x == gridDimX - 1u));
}

[shader("compute")]
[numthreads(512, 1, 1)]
void radixFourBitCountPerBlockKernel(uint data, uint offsetsPerWarp, int passIndex, uint partialSums,
    uint length, uint totalSum, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(512u);
    const uint partialSumsBase = partialSums + groupId.x * 64u;
    const uint id = groupId.x * blockDimX + groupThreadId.x;
    int slot = 0;
    if (id < length)
        slot = int((pxgArenaU(data + id * 4u) >> uint(passIndex * 4)) & 15u);

    uint myOffset16 = 0u;
    for (int i = 0; i < 3; ++i)
    {
        uint2 value = uint2(0u, 0u);
        if (id < length && slot < 6 && slot >= 0)
        {
            const uint bitPos = uint(slot) * 10u;
            if (bitPos < 32u)
                value.x = 1u << bitPos;
            else
                value.y = 1u << (bitPos - 32u);
        }

        uint2 partial = uint2(0u, 0u);
        value = pxgScScanPerBlockU64Wgsl(value, partial, groupThreadId.x, blockDimX);
        if (groupThreadId.x == blockDimX - 1u)
        {
            pxgArenaSetI(partialSumsBase + uint(6 * i + 0) * 4u, int(pxgScExtract10BitsU64Wgsl(partial, 0)));
            pxgArenaSetI(partialSumsBase + uint(6 * i + 1) * 4u, int(pxgScExtract10BitsU64Wgsl(partial, 1)));
            pxgArenaSetI(partialSumsBase + uint(6 * i + 2) * 4u, int(pxgScExtract10BitsU64Wgsl(partial, 2)));
            pxgArenaSetI(partialSumsBase + uint(6 * i + 3) * 4u, int(pxgScExtract10BitsU64Wgsl(partial, 3)));
            if (i < 2)
            {
                pxgArenaSetI(partialSumsBase + uint(6 * i + 4) * 4u, int(pxgScExtract10BitsU64Wgsl(partial, 4)));
                pxgArenaSetI(partialSumsBase + uint(6 * i + 5) * 4u, int(pxgScExtract10BitsU64Wgsl(partial, 5)));
            }
        }

        if (totalSum != 0u && id == length - 1u)
        {
            pxgArenaSetI(totalSum + uint(6 * i + 0) * 4u, int(pxgScExtract10BitsU64Wgsl(value, 0)));
            pxgArenaSetI(totalSum + uint(6 * i + 1) * 4u, int(pxgScExtract10BitsU64Wgsl(value, 1)));
            pxgArenaSetI(totalSum + uint(6 * i + 2) * 4u, int(pxgScExtract10BitsU64Wgsl(value, 2)));
            pxgArenaSetI(totalSum + uint(6 * i + 3) * 4u, int(pxgScExtract10BitsU64Wgsl(value, 3)));
            if (i < 2)
            {
                pxgArenaSetI(totalSum + uint(6 * i + 4) * 4u, int(pxgScExtract10BitsU64Wgsl(value, 4)));
                pxgArenaSetI(totalSum + uint(6 * i + 5) * 4u, int(pxgScExtract10BitsU64Wgsl(value, 5)));
            }
        }

        if (id < length && slot < 6 && slot >= 0)
            myOffset16 = (pxgScExtract10BitsU64Wgsl(value, slot) - 1u) & 0xFFFFu;
        slot -= 6;
    }

    // Pack two uint16_t offsets per uint32 word with workgroup-uniform pxgShflXor.
    const uint neighborOffset16 = pxgShflXor(myOffset16, 1u);
    if ((groupThreadId.x & 1u) == 0u && id < length)
        pxgArenaSetU(offsetsPerWarp + (id >> 1u) * 4u, (myOffset16 & 0xFFFFu) | ((neighborOffset16 & 0xFFFFu) << 16u));
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixFourBitReorderKernel(uint data, uint offsetsPerWarp, uint reordered, uint passIndex,
    uint partialSums, uint length, uint cumulativeSum, uint dependentData, uint dependentDataReordered,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint id = groupId.x * pxgBlockDimX(1024u) + groupThreadId.x;
    if (id >= length)
        return;

    const uint dataVal = pxgArenaU(data + id * 4u);
    const uint slot = (dataVal >> (passIndex * 4u)) & 15u;
    const uint packedOffset = pxgArenaU(offsetsPerWarp + (id >> 1u) * 4u);
    const uint warpOffset = (id & 1u) != 0u ? (packedOffset >> 16u) : (packedOffset & 0xFFFFu);

    const int newIndex = pxgArenaI(cumulativeSum + slot * 4u) + int(warpOffset) +
        pxgArenaI(partialSums + (16u * groupId.x + slot) * 4u);

    if (newIndex >= 0 && uint(newIndex) < length)
    {
        pxgArenaSetU(reordered + uint(newIndex) * 4u, dataVal);

        if (dependentData != 0u && dependentDataReordered != 0u)
        {
            const uint depVal = passIndex == 0u ? id : pxgArenaU(dependentData + id * 4u);
            pxgArenaSetU(dependentDataReordered + uint(newIndex) * 4u, depVal);
        }
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void reorderKernel(uint data, uint reordered, uint length, uint reorderedToOriginalMap,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint id = groupId.x * pxgBlockDimX(1024u) + groupThreadId.x;
    if (id >= length)
        return;

    const uint srcIdx = pxgArenaU(reorderedToOriginalMap + id * 4u);
    pxgArenaStFloat4(reordered + id * 16u, pxgArenaLdFloat4(data + srcIdx * 16u));
}
#else
// ---------------------------------------------------------------------------
// Entry points.

[shader("compute")]
[numthreads(1024, 1, 1)]
void scanPerBlockKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* data, uint* result, uint* partialSums, uint length, uint exclusiveScan, uint* totalSum)
{
    const uint id = groupId.x * blockDimX + groupThreadId.x;
    uint value = id < length ? data[id] : 0u;
    value = pxgScScanPerBlock(value, id, &partialSums[groupId.x], groupThreadId.x, blockDimX);
    if (totalSum != 0 && id == length - 1u)
        *totalSum = value;

    if (id < length && result != 0)
    {
        if (exclusiveScan == 0u)
            result[id] = value;
        else
        {
            if (groupThreadId.x + 1u < blockDimX && id + 1u < length)
                result[id + 1u] = value;
            if (groupThreadId.x == 0u)
                result[id] = 0u;
        }
    }
}

void pxgScExclusiveSumInt16(int4x4* values, uint tidX)
{
    GroupMemoryBarrierWithGroupSync();
    int* ptr = (int*)values;
    uint value = tidX < 16u ? uint(ptr[tidX]) : 0u;
    pxgScWarpScan(value, int(tidX % PXG_WARP_SIZE));
    GroupMemoryBarrierWithGroupSync();
    if (tidX < 15u)
        ptr[tidX + 1u] = int(value);
    if (tidX == 15u)
        ptr[0] = 0;
}

[shader("compute")]
[numthreads(512, 1, 1)]
void scanPerBlockKernel4x4(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    int4x4* data, int4x4* result, int4x4* partialSums, uint length, uint exclusiveScan, int4x4* totalSum)
{
    const int id = int(groupId.x * blockDimX + groupThreadId.x);
    int4x4* r = (int4x4*)0;
    if (id < int(length) && result != 0)
    {
        if (exclusiveScan == 0u)
            r = &result[id];
        else
        {
            if (groupThreadId.x + 1u < blockDimX && id + 1 < int(length))
                r = &result[id + 1];
            if (groupThreadId.x == 0u)
            {
                result[id].data[0] = int4(0, 0, 0, 0);
                result[id].data[1] = int4(0, 0, 0, 0);
                result[id].data[2] = int4(0, 0, 0, 0);
                result[id].data[3] = int4(0, 0, 0, 0);
            }
        }
    }

    int4 value;
    for (int i = 0; i < 4; ++i)
    {
        value = id < int(length) ? data[id].data[i] : int4(0, 0, 0, 0);
        value = pxgScScanPerBlock(value, uint(id), &partialSums[groupId.x].data[i], groupThreadId.x, blockDimX);
        if (r != 0)
            r->data[i] = value;
        if (totalSum != 0 && id == int(length) - 1)
            totalSum->data[i] = value;
    }

    if (totalSum != 0 && gridDimX == 1u)
        pxgScExclusiveSumInt16(totalSum, groupThreadId.x);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void addBlockSumsKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, uint* partialSums, uint* data, uint length,
    uint* totalSum)
{
    const uint id = groupId.x * blockDimX + groupThreadId.x;

    if (id >= length)
        return;

    if (totalSum != 0 && id == length - 1u)
        *totalSum = *totalSum + partialSums[groupId.x];

    if (data != 0)
        data[id] = data[id] + partialSums[groupId.x];
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void addBlockSumsKernel4x4(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX, int4x4* partialSums, int4x4* data, uint len,
    int4x4* totalSum)
{
    const int id = int(groupId.x * blockDimX + groupThreadId.x);

    if (totalSum != 0 && id == int(len) - 1)
    {
        (*totalSum).data[0] = (*totalSum).data[0] + partialSums[groupId.x].data[0];
        (*totalSum).data[1] = (*totalSum).data[1] + partialSums[groupId.x].data[1];
        (*totalSum).data[2] = (*totalSum).data[2] + partialSums[groupId.x].data[2];
        (*totalSum).data[3] = (*totalSum).data[3] + partialSums[groupId.x].data[3];
    }

    if (data != 0 && id < int(len))
    {
        data[id].data[0] = data[id].data[0] + partialSums[groupId.x].data[0];
        data[id].data[1] = data[id].data[1] + partialSums[groupId.x].data[1];
        data[id].data[2] = data[id].data[2] + partialSums[groupId.x].data[2];
        data[id].data[3] = data[id].data[3] + partialSums[groupId.x].data[3];
    }

    if (totalSum != 0 && groupId.x == gridDimX - 1u)
        pxgScExclusiveSumInt16(totalSum, groupThreadId.x);
}

[shader("compute")]
[numthreads(512, 1, 1)]
void radixFourBitCountPerBlockKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* data, uint16_t* offsetsPerWarp, uint passIndex, int4x4* partialSums, uint length, int4x4* totalSum)
{
    int* totalSum1 = (int*)totalSum;
    int* partialSums1 = (int*)&partialSums[groupId.x];

    const int id = int(groupId.x * blockDimX + groupThreadId.x);
    int slot = 0;
    if (id < int(length))
        slot = int((data[id] >> (passIndex * 4u)) & 15u);

    uint64_t value;
    uint64_t partial;
    for (int i = 0; i < 3; ++i)
    {
        value = 0ull;
        if (id < int(length) && slot < 6 && slot >= 0)
            value = uint64_t(1) << uint(slot * 10);

        value = pxgScScanPerBlock(value, uint(id), partial, groupThreadId.x, blockDimX);
        if (groupThreadId.x == blockDimX - 1u)
        {
            partialSums1[6 * i] = int(partial & 0x000003FFull);
            partialSums1[6 * i + 1] = int((partial >> 10) & 0x000003FFull);
            partialSums1[6 * i + 2] = int((partial >> 20) & 0x000003FFull);
            partialSums1[6 * i + 3] = int((partial >> 30) & 0x000003FFull);
            if (i < 2)
            {
                partialSums1[6 * i + 4] = int((partial >> 40) & 0x000003FFull);
                partialSums1[6 * i + 5] = int((partial >> 50) & 0x000003FFull);
            }
        }

        if (totalSum != 0 && id == int(length) - 1)
        {
            totalSum1[6 * i] = int(value & 0x000003FFull);
            totalSum1[6 * i + 1] = int((value >> 10) & 0x000003FFull);
            totalSum1[6 * i + 2] = int((value >> 20) & 0x000003FFull);
            totalSum1[6 * i + 3] = int((value >> 30) & 0x000003FFull);
            if (i < 2)
            {
                totalSum1[6 * i + 4] = int((value >> 40) & 0x000003FFull);
                totalSum1[6 * i + 5] = int((value >> 50) & 0x000003FFull);
            }
        }

        if (id < int(length) && slot < 6 && slot >= 0)
            offsetsPerWarp[id] = uint16_t(((value >> uint(slot * 10)) & 0x000003FFull) - 1ull);
        slot -= 6;
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixFourBitReorderKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint* data, uint16_t* offsetsPerWarp, uint* reordered, uint passIndex, int4x4* partialSums, uint length,
    int4x4* cumulativeSum, uint* dependentData, uint* dependentDataReordered)
{
    int* partialSums1 = (int*)partialSums;

    const int id = int(groupId.x * blockDimX + groupThreadId.x);
    if (id >= int(length))
        return;
    int* ptr = (int*)cumulativeSum;
    const int slot = int((data[id] >> (passIndex * 4u)) & 15u);

    const int newIndex = ptr[slot] + int(offsetsPerWarp[id]) + partialSums1[16 * int(groupId.x) + slot];

    if (newIndex < int(length))
    {
        reordered[newIndex] = data[id];

        if (dependentData != 0 && dependentDataReordered != 0)
            dependentDataReordered[newIndex] = passIndex == 0u ? uint(id) : dependentData[id];
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void reorderKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float4* data, float4* reordered, uint length, uint* reorderedToOriginalMap)
{
    const int id = int(groupId.x * blockDimX + groupThreadId.x);
    if (id >= int(length))
        return;

    reordered[id] = data[reorderedToOriginalMap[id]];
}
#endif
