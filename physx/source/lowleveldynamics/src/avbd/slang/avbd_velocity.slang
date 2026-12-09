// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Mirror of DyAvbdRigidVelocityKernels.cuh. Island, tile, color and
// cooperative-grid schedules keep the reference row ownership. Slang has no
// warp barrier or cooperative_groups, so the tile kernel always uses a block
// barrier and the grid kernel uses a sense-reversing device barrier.
//
// Portable ABI (see abi.slang): solver state is addressed by index into
// `gAvbd`, and the launch scalars arrive as `AvbdUniforms`.

#ifndef AVBD_SLANG_VELOCITY_H
#define AVBD_SLANG_VELOCITY_H

#include "avbd_contact.slang"

static const uint AVBD_MATERIAL_MAX_ITERS = 32u;
static const float AVBD_BOUNCE_SOR = 0.5f;
static const uint AVBD_TILE_LANE_WORLD = 2047u;
static const uint AVBD_TILE_LANE_MAX_ROWS = AVBD_TILE_CAPACITY;

static const uint AVBD_REPLAY = 0u;
static const uint AVBD_UPDATE_NORMAL = 1u;
static const uint AVBD_UPDATE_FRICTION = 2u;
static const uint AVBD_CHECK_NORMAL = 3u;
static const uint AVBD_CHECK_FRICTION = 4u;

// AvbdTileLane accessors.
uint avbdTileColor(uint bits) { return bits & 127u; }
uint avbdTileSlot(uint bits, uint side) { return (bits >> (7u + 11u * side)) & AVBD_TILE_LANE_WORLD; }
bool avbdTileOwns(uint bits, uint side) { return ((bits >> (29u + side)) & 1u) != 0u; }

AvbdMaterialResidual avbdResidualInit()
{
    AvbdMaterialResidual r;
    r.error = 0.0f;
    r.scale = 1.0f;
    return r;
}

bool avbdResidualConverged(AvbdMaterialResidual r) { return r.error <= 1.0e-5f * r.scale; }

void avbdResidualInclude(inout AvbdMaterialResidual r, float e, float s)
{
    r.error = max(r.error, e);
    r.scale = max(r.scale, s);
}

AvbdMaterialRow avbdMaterialRowZero()
{
    AvbdMaterialRow r;
    r.rowIndex = 0u;
    r.armA = avbdVecZero();
    r.armB = avbdVecZero();
    r.positionNormalImpulse = 0.0f;
    r.normalImpulse = 0.0f;
    r.normalCapacity = 0.0f;
    r.tangentImpulse0 = 0.0f;
    r.tangentImpulse1 = 0.0f;
    r.normalTarget = 0.0f;
    r.normalEffectiveMass = 0.0f;
    r.maxNormalImpulse = 0.0f;
    r.tangentStep = 0.0f;
    r.tangentInverse = avbdVecZero();
    r.solveNormal = 0u;
    r.solveTangent = 0u;
    r.normalLinearOnly = 0u;
    return r;
}

AvbdVelocityPoint avbdVelocityPointZero()
{
    AvbdVelocityPoint p;
    for (uint k = 0; k < 3; ++k)
    {
        p.axes[k].direction = avbdVecZero();
        p.axes[k].spin[0] = avbdVecZero();
        p.axes[k].spin[1] = avbdVecZero();
    }
    p.arms[0] = avbdVecZero();
    p.arms[1] = avbdVecZero();
    p.normalResponse = avbdVecZero();
    p.inverseMass[0] = 0.0f;
    p.inverseMass[1] = 0.0f;
    p.friction = 0.0f;
    return p;
}

void avbdSetTangentMetric(inout AvbdMaterialRow material, float w0, float w1, float w01)
{
    material.tangentInverse = avbdVecZero();
    if (!(w0 > 0.0f && w1 > 0.0f)) return;
    const float diff = w0 - w1;
    const float lipschitz = 0.5f * (w0 + w1 + sqrt(max(0.0f, diff * diff + 4.0f * w01 * w01)));
    if (!(lipschitz > 1.e-12f)) return;
    const AVBD_DET det = AVBD_DET(w0) * AVBD_DET(w1) - AVBD_DET(w01) * AVBD_DET(w01);
    if (det > 0.0)
        material.tangentInverse = avbdVec(float(AVBD_DET(w1) / det), float(-AVBD_DET(w01) / det), float(AVBD_DET(w0) / det));
    material.tangentStep = AVBD_BOUNCE_SOR / lipschitz;
    material.solveTangent = 1u;
}

AvbdVec3 avbdLimitedVelocity(AvbdVec3 v, float decay, float limitSq)
{
    v *= decay;
    const float sq = avbdMagnitudeSquared(v);
    if (sq > limitSq && sq > 1.e-12f) v *= sqrt(limitSq / sq);
    return v;
}

// ---------------------------------------------------------------------------
// Material point velocity. The point is addressed by index; the reference
// compares member addresses to select the normal response.

struct DevicePointVelocity
{
    uint point;
    AvbdVec3 relative;
    AvbdVec3 change;
};

float avbdPointSpeed(DevicePointVelocity v, uint axis)
{
    return avbdDot(v.relative, gAvbd.points[v.point].axes[axis].direction);
}

void avbdPointScatter(inout DevicePointVelocity v, uint axis, float impulse)
{
    if (abs(impulse) < 1.e-12f) return;
    if (axis == 0u)
    {
        v.change.x = impulse;
        // Friction uses the speed after the normal update at this same point.
        v.relative += gAvbd.points[v.point].normalResponse * impulse;
    }
    else if (axis == 1u) v.change.y = impulse;
    else v.change.z = impulse;
}

void avbdVisitPoint<let Measure : bool, let Friction : bool>(inout DevicePointVelocity v,
    inout AvbdMaterialRow state, inout AvbdMaterialResidual residual)
{
    if (state.solveNormal != 0u)
    {
        const float gap = avbdPointSpeed(v, 0u) - state.normalTarget;
        if (Measure)
        {
            // At the authored impulse limit, a closing residual satisfies
            // the upper-bound KKT condition. A zero-width interval is fixed.
            float e = state.normalImpulse > 1e-8f ? abs(gap) : max(0.0f, -gap);
            if (state.normalImpulse >= state.maxNormalImpulse)
                e = state.maxNormalImpulse == 0.0f ? 0.0f : max(0.0f, gap);
            avbdResidualInclude(residual, e, max(abs(gap), abs(state.normalTarget)));
        }
        else
        {
            const float old = state.normalImpulse;
            state.normalImpulse = clamp(old - gap * state.normalEffectiveMass, 0.0f, state.maxNormalImpulse);
            state.normalCapacity = state.positionNormalImpulse + state.normalImpulse;
            avbdPointScatter(v, 0u, state.normalImpulse - old);
        }
    }
    if (Friction && state.solveTangent != 0u)
    {
        const float vt0 = avbdPointSpeed(v, 1u);
        const float vt1 = avbdPointSpeed(v, 2u);
        float j0 = state.tangentImpulse0 - state.tangentStep * vt0;
        float j1 = state.tangentImpulse1 - state.tangentStep * vt1;
        bool stick = false;
        if (!Measure && state.tangentInverse.x > 0.0f)
        {
            const AvbdVec3 inv = state.tangentInverse;
            const float a = state.tangentImpulse0 - inv.x * vt0 - inv.y * vt1;
            const float b = state.tangentImpulse1 - inv.y * vt0 - inv.z * vt1;
            const AVBD_DET radius = AVBD_DET(state.normalCapacity) * AVBD_DET(gAvbd.points[v.point].friction);
            stick = isfinite(a) && isfinite(b) && AVBD_DET(a) * AVBD_DET(a) + AVBD_DET(b) * AVBD_DET(b) <= radius * radius;
            if (stick) { j0 = a; j1 = b; }
        }
        if (!stick) avbdProjectCoulomb(state.normalCapacity, gAvbd.points[v.point].friction, j0, j1);
        const float d0 = j0 - state.tangentImpulse0;
        const float d1 = j1 - state.tangentImpulse1;
        if (Measure)
            avbdResidualInclude(residual, sqrt(d0 * d0 + d1 * d1) / state.tangentStep, sqrt(vt0 * vt0 + vt1 * vt1));
        else
        {
            state.tangentImpulse0 = j0;
            state.tangentImpulse1 = j1;
            avbdPointScatter(v, 1u, d0);
            avbdPointScatter(v, 2u, d1);
        }
    }
}

// The tile kernel keeps endpoint velocities in static shared memory; every
// other kernel reads the device table. `Tile` selects the storage so the
// visit body stays single-sourced.
AvbdVelocityPair avbdEndpointRead<let Tile : bool>(uint index)
{
    if (Tile) return avbdTileVelocities[index];
    return gAvbd.velocity[index];
}

void avbdEndpointWrite<let Tile : bool>(uint index, AvbdVelocityPair value)
{
    if (Tile) avbdTileVelocities[index] = value;
    else gAvbd.velocity[index] = value;
}

void avbdVisitEndpoints<let Mode : uint, let Tile : bool>(uint ends[2], uint pointIndex,
    inout AvbdMaterialRow state, inout AvbdMaterialResidual residual)
{
    DevicePointVelocity v;
    v.point = pointIndex;
    v.relative = avbdVecZero();
    v.change = avbdVecZero();
    AvbdVelocityPair before[2];
    for (uint s = 0; s < 2; ++s)
    {
        if (ends[s] == AVBD_MAX_U32) continue;
        before[s] = avbdEndpointRead<Tile>(ends[s]);
        if (Mode != AVBD_REPLAY)
        {
            const AvbdVec3 atPoint = before[s].linear + avbdCross(before[s].angular, gAvbd.points[pointIndex].arms[s]);
            v.relative += s != 0u ? -atPoint : atPoint;
        }
    }
    if (Mode == AVBD_REPLAY)
    {
        avbdPointScatter(v, 0u, state.normalImpulse);
        avbdPointScatter(v, 1u, state.tangentImpulse0);
        avbdPointScatter(v, 2u, state.tangentImpulse1);
    }
    else if (Mode == AVBD_CHECK_NORMAL)
        avbdVisitPoint<true, false>(v, state, residual);
    else if (Mode == AVBD_CHECK_FRICTION)
        avbdVisitPoint<true, true>(v, state, residual);
    else if (Mode == AVBD_UPDATE_NORMAL)
        avbdVisitPoint<false, false>(v, state, residual);
    else
        avbdVisitPoint<false, true>(v, state, residual);
    if (Mode == AVBD_CHECK_NORMAL || Mode == AVBD_CHECK_FRICTION || avbdIsZero(v.change)) return;
    const AvbdVelocityPoint point = gAvbd.points[pointIndex];
    const AvbdVec3 impulse = point.axes[0].direction * v.change.x +
        point.axes[1].direction * v.change.y + point.axes[2].direction * v.change.z;
    for (uint s = 0; s < 2; ++s)
    {
        if (ends[s] == AVBD_MAX_U32) continue;
        const AvbdVec3 spin = point.axes[0].spin[s] * v.change.x +
            point.axes[1].spin[s] * v.change.y + point.axes[2].spin[s] * v.change.z;
        before[s].linear += impulse * (s != 0u ? -point.inverseMass[s] : point.inverseMass[s]);
        before[s].angular += s != 0u ? -spin : spin;
        avbdEndpointWrite<Tile>(ends[s], before[s]);
    }
}

void avbdVisitVelocity<let Mode : uint>(AvbdUniforms uniforms, uint i, inout AvbdMaterialResidual residual)
{
    uint ends[2];
    ends[0] = gAvbd.rows[i].bodies[0];
    ends[1] = gAvbd.rows[i].bodies[1];
    avbdVisitEndpoints<Mode, false>(ends, i, gAvbd.material[i], residual);
}

void avbdCloseVelocityIsland<let Update : uint, let Check : uint>(AvbdUniforms uniforms, uint begin, uint end)
{
    uint nextCheck = 1u;
    for (uint sweep = 1; sweep <= AVBD_MATERIAL_MAX_ITERS; ++sweep)
    {
        AvbdMaterialResidual residual = avbdResidualInit();
        for (uint j = begin; j < end; ++j) avbdVisitVelocity<Update>(uniforms, gAvbd.materialOrder[j], residual);
        if (sweep != nextCheck) continue;
        for (uint j = begin; j < end; ++j) avbdVisitVelocity<Check>(uniforms, gAvbd.materialOrder[j], residual);
        if (avbdResidualConverged(residual)) break;
        nextCheck = min(2u * sweep, AVBD_MATERIAL_MAX_ITERS);
    }
}

// One lane owns one row for every sweep. Same-color writes to the shared
// endpoint velocities are disjoint. The owning lane keeps its material
// impulse, while the next color reads the completed endpoint updates.
groupshared AvbdVelocityPair avbdTileVelocities[AVBD_TILE_LANE_MAX_ROWS + 1u];
groupshared Atomic<uint> avbdTilePending;
#if defined(AVBD_TARGET_WGSL)
groupshared uint avbdTileUniform;

uint avbdWgUniformLoad(uint value)
{
    __target_switch
    {
    case wgsl:
        __intrinsic_asm "workgroupUniformLoad(&$0)";
    default:
        return value;
    }
}

uint avbdTileBroadcastUniform(uint lane, uint value)
{
    if (lane == 0u) avbdTileUniform = value;
    GroupMemoryBarrierWithGroupSync();
    return avbdWgUniformLoad(avbdTileUniform);
}
#endif

void avbdSolveVelocityTile(AvbdUniforms uniforms, AvbdVelocityTile tile, uint localIndex)
{
    const bool live = localIndex < tile.end - tile.begin;
#if defined(AVBD_TARGET_WGSL)
    // WGSL classifies storage-buffer loads and atomicLoad as non-uniform; promote
    // workgroup-constant values via workgroupUniformLoad so barriers stay valid.
    const uint tileColors = avbdTileBroadcastUniform(localIndex, tile.colors);
#else
    const uint tileColors = tile.colors;
#endif
    const uint row = live ? gAvbd.materialOrder[tile.begin + localIndex] : 0u;
    const uint laneBits = live ? gAvbd.tileLanes[row] : 0u;
    const uint color = live ? avbdTileColor(laneBits) : AVBD_MAX_U32;
    uint ends[2];
    for (uint s = 0; s < 2; ++s)
    {
        const uint slot = avbdTileSlot(laneBits, s);
        ends[s] = slot == AVBD_TILE_LANE_WORLD ? AVBD_MAX_U32 : slot;
        if (avbdTileOwns(laneBits, s)) avbdTileVelocities[slot] = gAvbd.velocity[gAvbd.rows[row].bodies[s]];
    }
    AvbdMaterialRow state = avbdMaterialRowZero();
    if (live) state = gAvbd.material[row];
    GroupMemoryBarrierWithGroupSync();
    for (uint phase = 0; phase < 3; ++phase)
    {
        const uint limit = phase != 0u ? AVBD_MATERIAL_MAX_ITERS : 1u;
        for (uint sweep = 1; sweep <= limit; ++sweep)
        {
            AvbdMaterialResidual residual = avbdResidualInit();
            for (uint c = 0; c < tileColors; ++c)
            {
                if (c == color)
                {
                    if (phase == 0u) avbdVisitEndpoints<AVBD_REPLAY, true>(ends, row, state, residual);
                    else if (phase == 1u) avbdVisitEndpoints<AVBD_UPDATE_NORMAL, true>(ends, row, state, residual);
                    else avbdVisitEndpoints<AVBD_UPDATE_FRICTION, true>(ends, row, state, residual);
                }
                GroupMemoryBarrierWithGroupSync();
            }
            if (phase != 0u && (sweep & (sweep - 1u)) == 0u && sweep < limit)
            {
                if (live && phase == 1u) avbdVisitEndpoints<AVBD_CHECK_NORMAL, true>(ends, row, state, residual);
                if (live && phase == 2u) avbdVisitEndpoints<AVBD_CHECK_FRICTION, true>(ends, row, state, residual);
                // Block-wide OR: every lane must leave the sweep together, and
                // the barrier orders shared-memory reads before the next color writes.
                avbdTilePending.store(0u);
                GroupMemoryBarrierWithGroupSync();
                if (!avbdResidualConverged(residual)) avbdTilePending.or(1u);
                GroupMemoryBarrierWithGroupSync();
#if defined(AVBD_TARGET_WGSL)
                if (avbdTileBroadcastUniform(localIndex, avbdTilePending.load()) == 0u) break;
#else
                if (avbdTilePending.load() == 0u) break;
#endif
            }
        }
    }
    if (live)
    {
        gAvbd.material[row] = state;
        for (uint s = 0; s < 2; ++s)
            if (avbdTileOwns(laneBits, s)) gAvbd.velocity[gAvbd.rows[row].bodies[s]] = avbdTileVelocities[ends[s]];
    }
}

[shader("compute")]
[numthreads(AVBD_TILE_THREAD_COUNT, 1, 1)]
void avbdVelocityTiles(AvbdUniforms uniforms, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const AvbdVelocityTile tile = gAvbd.tiles[gid.x];
    avbdSolveVelocityTile(uniforms, tile, gtid.x);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdVelocityColor(AvbdUniforms uniforms, uint begin, uint count, uint mode, uint sweep,
    uint3 tid : SV_DispatchThreadID)
{
    const uint lane = tid.x;
    if (lane >= count || (mode != 0u && gAvbd.activeThrough[mode - 1u].load() < sweep)) return;
    const uint i = gAvbd.materialOrder[begin + lane];
    AvbdMaterialResidual unused = avbdResidualInit();
    if (mode == AVBD_REPLAY) avbdVisitVelocity<AVBD_REPLAY>(uniforms, i, unused);
    else if (mode == AVBD_UPDATE_NORMAL) avbdVisitVelocity<AVBD_UPDATE_NORMAL>(uniforms, i, unused);
    else avbdVisitVelocity<AVBD_UPDATE_FRICTION>(uniforms, i, unused);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdVelocityCheck(AvbdUniforms uniforms, uint begin, uint count, uint phase, uint sweep,
    uint3 tid : SV_DispatchThreadID)
{
    const uint lane = tid.x;
    const uint current = gAvbd.activeThrough[phase - 1u].add(0u);
    if (lane >= count || current < sweep) return;
    AvbdMaterialResidual residual = avbdResidualInit();
    const uint row = gAvbd.materialOrder[begin + lane];
    if (phase == 1u) avbdVisitVelocity<AVBD_CHECK_NORMAL>(uniforms, row, residual);
    else avbdVisitVelocity<AVBD_CHECK_FRICTION>(uniforms, row, residual);
    if (!avbdResidualConverged(residual))
        gAvbd.activeThrough[phase - 1u].max(2u * sweep);
}

// The driver limits this grid to simultaneously resident blocks. Collective
// barriers order colors; all blocks leave a certified phase together.
//
// CUDA-only: the spin below is safe only under cooperative-launch residency.
// Vulkan, Metal, D3D12 and WebGPU make no such promise, so their hosts use the
// multi-pass avbdVelocityColor + avbdVelocityCheck path instead (no cross-
// workgroup spin, no deadlock). The entry point is compiled out for those
// targets so a host cannot bind it by mistake.
#if defined(AVBD_TARGET_CUDA)
groupshared Atomic<uint> avbdGridPending;

void avbdGridBarrier(uint generation, uint blocks, uint localIndex)
{
    DeviceMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();
    if (localIndex == 0u)
    {
        uint arrived = gAvbd.gridSync[0].add(1u);
        arrived += 1u;
        if (arrived == blocks)
        {
            gAvbd.gridSync[0].exchange(0u);
            DeviceMemoryBarrier();
            gAvbd.gridSync[1].exchange(generation);
        }
        else
        {
            uint sense;
            do { sense = gAvbd.gridSync[1].add(0u); } while (sense < generation);
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdVelocityGrid(AvbdUniforms uniforms, uint colors, uint gridBlocks,
    uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    const uint lane = tid.x;
    const uint stride = gridBlocks * 128u;
    uint generation = 0u;
    for (uint phase = 0; phase < 3; ++phase)
    {
        const uint limit = phase != 0u ? AVBD_MATERIAL_MAX_ITERS : 1u;
        for (uint sweep = 1; sweep <= limit; ++sweep)
        {
            AvbdMaterialResidual residual = avbdResidualInit();
            for (uint c = 0; c < colors; ++c)
            {
                const uint first = gAvbd.colorOffsets[c];
                const uint count = gAvbd.colorOffsets[c + 1] - first;
                for (uint j = lane; j < count; j += stride)
                {
                    const uint row = gAvbd.materialOrder[first + j];
                    if (phase == 0u) avbdVisitVelocity<AVBD_REPLAY>(uniforms, row, residual);
                    else if (phase == 1u) avbdVisitVelocity<AVBD_UPDATE_NORMAL>(uniforms, row, residual);
                    else avbdVisitVelocity<AVBD_UPDATE_FRICTION>(uniforms, row, residual);
                }
                if (gridBlocks == 1u) GroupMemoryBarrierWithGroupSync();
                else avbdGridBarrier(++generation, gridBlocks, gtid.x);
            }
            if (phase != 0u && (sweep & (sweep - 1u)) == 0u && sweep < limit)
            {
                const uint first = gAvbd.colorOffsets[0];
                const uint count = gAvbd.colorOffsets[colors] - first;
                bool pending = false;
                for (uint j = lane; j < count; j += stride)
                {
                    AvbdMaterialResidual rowResidual = avbdResidualInit();
                    const uint row = gAvbd.materialOrder[first + j];
                    if (phase == 1u) avbdVisitVelocity<AVBD_CHECK_NORMAL>(uniforms, row, rowResidual);
                    else avbdVisitVelocity<AVBD_CHECK_FRICTION>(uniforms, row, rowResidual);
                    pending = pending || !avbdResidualConverged(rowResidual);
                }
                avbdGridPending.store(0u);
                GroupMemoryBarrierWithGroupSync();
                if (pending) avbdGridPending.or(1u);
                GroupMemoryBarrierWithGroupSync();
                const bool blockPending = avbdGridPending.load() != 0u;
                if (gridBlocks == 1u)
                {
                    if (!blockPending) break;
                }
                else
                {
                    if (gtid.x == 0u && blockPending)
                        gAvbd.activeThrough[phase - 1u].max(2u * sweep);
                    avbdGridBarrier(++generation, gridBlocks, gtid.x);
                    if (gAvbd.activeThrough[phase - 1u].add(0u) <= sweep) break;
                }
            }
        }
    }
}
#endif // AVBD_TARGET_CUDA

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdVelocityStart(AvbdUniforms uniforms, uint count, uint3 tid : SV_DispatchThreadID)
{
    const uint b = tid.x;
    if (b >= count) return;
    if (b == 0u)
    {
        gAvbd.activeThrough[0].store(1u);
        gAvbd.activeThrough[1].store(1u);
    }
    const AvbdInertialMotion m = gAvbd.motion[b];
    const AvbdVelocityLimits limit = gAvbd.limits[b];
    const bool contact = gAvbd.offsets[b] != gAvbd.offsets[b + 1];
    const float invH = 1.0f / uniforms.dt;
    const AvbdVec3 v = contact ? m.velocity : (gAvbd.poses[b].p - gAvbd.input[b].position) * invH;
    const AvbdVec3 w = contact ? m.angularVelocity :
        avbdQuatDeltaApply(gAvbd.input[b].rotation, gAvbd.poses[b].q) * invH;
    AvbdVelocityPair out;
    out.linear = avbdLimitedVelocity(v, limit.linearDecay, limit.linearLimitSq);
    out.angular = avbdLimitedVelocity(w, limit.angularDecay, limit.angularLimitSq);
    gAvbd.velocity[b] = out;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdVelocityPrepare(AvbdUniforms uniforms, uint count, uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= count) return;
    const AvbdDeviceContact row = gAvbd.rows[i];
    const AvbdDeviceDual dual = gAvbd.dual[i];
    gAvbd.next[i].dual = dual;
    gAvbd.next[i].t0 = row.axes[1];
    gAvbd.next[i].t1 = row.axes[2];
    AvbdVec3 fresh[2];
    fresh[0] = row.normalArms[0];
    fresh[1] = row.normalArms[1];
    float incoming = 0.0f;
    for (uint s = 0; s < 2; ++s)
    {
        const uint b = row.bodies[s];
        if (b == AVBD_MAX_U32) continue;
        const AvbdInertialMotion motion = gAvbd.motion[b];
        const AvbdVec3 arm = avbdQuatRotate(gAvbd.input[b].rotation, row.normalArms[s]);
        const float speed = avbdDot(row.axes[0], motion.velocity + avbdCross(motion.angularVelocity, arm));
        incoming += s != 0u ? -speed : speed;
        fresh[s] = avbdTransformPoint(gAvbd.poses[b], row.normalArms[s]);
    }
    const float gap = avbdDot(row.axes[0], fresh[0] - fresh[1]) + row.offset;
    AvbdVec3 axes[3];
    axes[0] = row.axes[0];
    axes[1] = row.axes[1];
    axes[2] = row.axes[2];
    if (row.sphereMask == 3u)
    {
        AvbdVec3 n = fresh[0] - fresh[1];
        if (avbdNormalize(n) > 0.0f)
        {
            const AvbdVec3 u = axes[0];
            const AvbdVec3 cross = avbdCross(u, n);
            const float dot = avbdDot(u, n);
            AvbdQuat q;
            if (dot > -1.0f) q = avbdQuat(cross.x, cross.y, cross.z, 1.0f + dot);
            else if (abs(u.x) < 0.1f) q = avbdQuat(0.0f, u.z, -u.y, 0.0f);
            else q = avbdQuat(u.y, -u.x, 0.0f, 0.0f);
            q = avbdQuatNormalized(q);
            axes[0] = n;
            axes[1] = avbdQuatRotate(q, axes[1]);
            axes[2] = avbdQuatRotate(q, axes[2]);
        }
    }
    for (uint s = 0; s < 2; ++s) fresh[s] += axes[0] * row.sphereRadius[s];
    const AvbdVec3 common = row.sphereMask == 1u ? fresh[0] :
        (row.sphereMask == 2u ? fresh[1] : (fresh[0] + fresh[1]) * 0.5f);
    AvbdMaterialRow state = avbdMaterialRowZero();
    AvbdVelocityPoint point = avbdVelocityPointZero();
    for (uint k = 0; k < 3; ++k) point.axes[k].direction = axes[k];
    point.normalResponse = avbdVecZero();
    for (uint s = 0; s < 2; ++s)
    {
        point.arms[s] = avbdVecZero();
        for (uint k = 0; k < 3; ++k) point.axes[k].spin[s] = avbdVecZero();
    }
    point.friction = row.friction;
    const bool impact = incoming < uniforms.bounceThreshold && -incoming > row.normalC0 / uniforms.dt;
    const bool active = impact || dual.force.x < 0.0f || gap <= 0.0f;
    const bool finiteBudget = row.minForce > -1.e15f;
    state.maxNormalImpulse = finiteBudget ? max(0.0f, -row.minForce * uniforms.dt) : 3.402823466e+38f;
    state.normalTarget = impact ? -row.restitution * incoming : 0.0f;
    if (row.fresh == 0u && !finiteBudget)
    {
        state.normalImpulse = max(0.0f, -dual.force.x * uniforms.dt);
        state.tangentImpulse0 = -dual.force.y * uniforms.dt;
        state.tangentImpulse1 = -dual.force.z * uniforms.dt;
    }
    state.normalCapacity = state.normalImpulse;
    avbdProjectCoulomb(state.normalCapacity, row.friction, state.tangentImpulse0, state.tangentImpulse1);
    AvbdVec3 diag = avbdVecZero();
    float cross = 0.0f;
    for (uint s = 0; s < 2; ++s)
    {
        const uint b = row.bodies[s];
        if (b == AVBD_MAX_U32) continue;
        const AvbdPredictionInput body = gAvbd.input[b];
        const AvbdVec3 arm = common - gAvbd.poses[b].p;
        point.arms[s] = arm;
        point.inverseMass[s] = body.inverseMass;
        AvbdVec3 local[3];
        for (uint k = 0; k < 3; ++k)
        {
            const AvbdVec3 j = avbdCross(arm, axes[k]);
            local[k] = avbdQuatRotateInv(body.rotation, j);
            const AvbdVec3 weighted = avbdMul(local[k], body.inverseInertia);
            avbdSet(diag, k, avbdGet(diag, k) + body.inverseMass + avbdDot(local[k], weighted));
            point.axes[k].spin[s] = avbdQuatRotate(body.rotation, weighted);
            if (k == 0u)
                point.normalResponse += axes[0] * body.inverseMass + avbdCross(point.axes[0].spin[s], arm);
        }
        cross += body.inverseMass * avbdDot(axes[1], axes[2]) +
            avbdDot(local[1], avbdMul(local[2], body.inverseInertia));
    }
    if (active && diag.x > 0.0f)
    {
        state.normalEffectiveMass = 1.0f / diag.x;
        state.solveNormal = 1u;
        avbdSetTangentMetric(state, diag.y, diag.z, cross);
    }
    gAvbd.points[i] = point;
    gAvbd.material[i] = state;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdVelocityIslands(AvbdUniforms uniforms, uint count, uint3 tid : SV_DispatchThreadID)
{
    const uint island = tid.x;
    if (island >= count) return;
    const uint begin = gAvbd.islandOffsets[island];
    const uint end = gAvbd.islandOffsets[island + 1];
    AvbdMaterialResidual unused = avbdResidualInit();
    for (uint j = begin; j < end; ++j) avbdVisitVelocity<AVBD_REPLAY>(uniforms, gAvbd.materialOrder[j], unused);
    avbdCloseVelocityIsland<AVBD_UPDATE_NORMAL, AVBD_CHECK_NORMAL>(uniforms, begin, end);
    avbdCloseVelocityIsland<AVBD_UPDATE_FRICTION, AVBD_CHECK_FRICTION>(uniforms, begin, end);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdVelocityFinish(AvbdUniforms uniforms, uint bodies, uint rows, uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i < bodies && (!avbdVecIsFinite(gAvbd.velocity[i].linear) || !avbdVecIsFinite(gAvbd.velocity[i].angular)))
        gAvbd.invalid[0].or(1u);
    if (i < rows)
    {
        const AvbdMaterialRow state = gAvbd.material[i];
        if (!isfinite(state.normalImpulse) || !isfinite(state.tangentImpulse0) || !isfinite(state.tangentImpulse1))
            gAvbd.invalid[0].or(1u);
        gAvbd.impulses[i] = state.normalImpulse;
    }
}

#endif
