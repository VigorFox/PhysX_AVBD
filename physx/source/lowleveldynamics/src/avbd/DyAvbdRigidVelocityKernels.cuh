// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <cooperative_groups.h>

namespace {
__device__ PxVec3 limitedVelocity(PxVec3 v, PxReal decay, PxReal limitSq)
{
	v *= decay;
	const PxReal sq = v.magnitudeSquared();
	if(sq > limitSq && sq > 1.e-12f) v *= PxSqrt(limitSq / sq);
	return v;
}
}

extern "C" __global__ void avbdVelocityStart(AvbdContactStepView step, PxU32 count)
{
	const PxU32 b = blockIdx.x * blockDim.x + threadIdx.x;
	if(b >= count) return;
	if(!b) { step.activeThrough[0] = 1; step.activeThrough[1] = 1; }
	const auto& m = step.motion[b];
	const auto& limit = step.limits[b];
	const bool contact = step.offsets[b] != step.offsets[b + 1];
	const PxReal invH = 1.f / step.dt;
	const PxVec3 v = contact ? m.velocity : (step.poses[b].p - step.input[b].position) * invH;
	const PxVec3 w = contact ? m.angularVelocity : avbdQuatDeltaApply(step.input[b].rotation, step.poses[b].q) * invH;
	step.velocity[b] = {limitedVelocity(v, limit.linearDecay, limit.linearLimitSq),
		limitedVelocity(w, limit.angularDecay, limit.angularLimitSq)};
}

extern "C" __global__ void avbdVelocityPrepare(AvbdContactStepView step, PxU32 count)
{
	const PxU32 i = blockIdx.x * blockDim.x + threadIdx.x;
	if(i >= count) return;
	const auto& row = step.rows[i];
	const auto& dual = step.dual[i];
	step.next[i] = {dual, row.axes[1], row.axes[2]};
	PxVec3 fresh[2] = {row.normalArms[0], row.normalArms[1]};
	PxReal incoming = 0;
	for(PxU32 s = 0; s < 2; ++s)
	{
		const PxU32 b = row.bodies[s];
		if(b == PX_MAX_U32) continue;
		const auto& motion = step.motion[b];
		const PxVec3 arm = step.input[b].rotation.rotate(row.normalArms[s]);
		const PxReal speed = row.axes[0].dot(motion.velocity + motion.angularVelocity.cross(arm));
		incoming += s ? -speed : speed;
		fresh[s] = step.poses[b].transform(row.normalArms[s]);
	}
	const PxReal gap = row.axes[0].dot(fresh[0] - fresh[1]) + row.offset;
	PxVec3 axes[3] = {row.axes[0], row.axes[1], row.axes[2]};
	if(row.sphereMask == 3)
	{
		PxVec3 n = fresh[0] - fresh[1];
		if(n.normalize() > 0)
		{
			const PxVec3 u = axes[0], cross = u.cross(n);
			const PxReal dot = u.dot(n);
			const PxQuat q = (dot > -1 ? PxQuat(cross.x,cross.y,cross.z,1+dot) :
				PxAbs(u.x)<.1f ? PxQuat(0,u.z,-u.y,0) : PxQuat(u.y,-u.x,0,0)).getNormalized();
			axes[0] = n; axes[1] = q.rotate(axes[1]); axes[2] = q.rotate(axes[2]);
		}
	}
	for(PxU32 s = 0; s < 2; ++s) fresh[s] += axes[0] * row.sphereRadius[s];
	const PxVec3 common = row.sphereMask == 1 ? fresh[0] : row.sphereMask == 2 ? fresh[1] : (fresh[0] + fresh[1]) * .5f;
	AvbdMaterialRow state = {};
	AvbdVelocityPoint point = {};
	for(PxU32 k=0;k<3;++k) point.axes[k].direction=axes[k];
	point.normalResponse=PxVec3(0);
    for(PxU32 s=0;s<2;++s)
    {
        point.arms[s]=PxVec3(0);
        for(PxU32 k=0;k<3;++k) point.axes[k].spin[s]=PxVec3(0);
    }
	point.friction = row.friction;
	const bool impact = incoming < step.bounceThreshold && -incoming > row.normalC0 / step.dt;
	const bool active = impact || dual.force.x < 0 || gap <= 0;
	const bool finiteBudget = row.minForce > -1.e15f;
	state.maxNormalImpulse = finiteBudget ? PxMax(0.f,-row.minForce * step.dt) : PX_MAX_F32;
	state.normalTarget = impact ? -row.restitution * incoming : 0;
	if(!row.fresh && !finiteBudget)
	{
		state.normalImpulse = PxMax(0.f,-dual.force.x * step.dt);
		state.tangentImpulse0 = -dual.force.y * step.dt;
		state.tangentImpulse1 = -dual.force.z * step.dt;
	}
	state.normalCapacity = state.normalImpulse;
	avbdProjectCoulomb(state.normalCapacity, row.friction, state.tangentImpulse0, state.tangentImpulse1);
	PxVec3 diag(0);
	PxReal cross = 0;
	for(PxU32 s = 0; s < 2; ++s)
	{
		const PxU32 b = row.bodies[s];
		if(b == PX_MAX_U32) continue;
		const auto& body = step.input[b];
		const PxVec3 arm = common - step.poses[b].p;
		point.arms[s]=arm;
		point.inverseMass[s]=body.inverseMass;
		PxVec3 local[3];
		for(PxU32 k = 0; k < 3; ++k)
		{
			const PxVec3 j = arm.cross(axes[k]);
			local[k] = body.rotation.rotateInv(j);
			const PxVec3 weighted = local[k].multiply(body.inverseInertia);
			diag[k] += body.inverseMass + local[k].dot(weighted);
			point.axes[k].spin[s]=body.rotation.rotate(weighted);
            if(k==0) point.normalResponse += axes[0]*body.inverseMass + point.axes[0].spin[s].cross(arm);
		}
		cross += body.inverseMass * axes[1].dot(axes[2]) + local[1].dot(local[2].multiply(body.inverseInertia));
	}
	if(active && diag.x > 0)
	{
		state.normalEffectiveMass = 1.f / diag.x;
		state.solveNormal = 1;
		avbdSetTangentMetric(state, diag.y, diag.z, cross);
	}
	step.points[i] = point;
	step.material[i] = state;
}

namespace {
enum VisitMode { Replay, UpdateNormal, UpdateFriction, CheckNormal, CheckFriction };

struct DevicePointVelocity
{
    const AvbdVelocityPoint& point;
    PxVec3 relative, change;

    __device__ PxReal speed(const AvbdVelocityAxis& axis) const { return relative.dot(axis.direction); }
    __device__ void scatter(const AvbdVelocityAxis& axis, PxReal impulse)
    {
        if(PxAbs(impulse)<1.e-12f) return;
        if(&axis==&point.axes[0])
        {
            change.x=impulse;
            // Friction uses the speed after the normal update at this same point.
            relative+=point.normalResponse*impulse;
        }
        else if(&axis==&point.axes[1]) change.y=impulse;
        else change.z=impulse;
    }
};

template<VisitMode Mode>
__device__ void visitEndpoints(AvbdVelocityPair* velocities, const PxU32 (&ends)[2], const AvbdVelocityPoint& point,
    AvbdMaterialRow& state, AvbdMaterialResidual& residual)
{
    DevicePointVelocity v={point,PxVec3(0),PxVec3(0)};
    AvbdVelocityPair before[2];
    for(PxU32 s=0;s<2;++s)
    {
        if(ends[s]==PX_MAX_U32) continue;
        before[s]=velocities[ends[s]];
        if(Mode!=Replay)
        {
            const PxVec3 atPoint=before[s].linear+before[s].angular.cross(point.arms[s]);
            v.relative+=s ? -atPoint : atPoint;
        }
    }
    if(Mode==Replay)
    {
        v.scatter(point.axes[0],state.normalImpulse);
        v.scatter(point.axes[1],state.tangentImpulse0);
        v.scatter(point.axes[2],state.tangentImpulse1);
    }
    else contactMaterial::visitPoint<Mode==CheckNormal || Mode==CheckFriction,
        Mode==UpdateFriction || Mode==CheckFriction>(v,state,point,residual);
    if(Mode==CheckNormal || Mode==CheckFriction || v.change.isZero()) return;
    const PxVec3 impulse=point.axes[0].direction*v.change.x+point.axes[1].direction*v.change.y+point.axes[2].direction*v.change.z;
    for(PxU32 s=0;s<2;++s)
    {
        if(ends[s]==PX_MAX_U32) continue;
        const PxVec3 spin=point.axes[0].spin[s]*v.change.x+point.axes[1].spin[s]*v.change.y+point.axes[2].spin[s]*v.change.z;
        before[s].linear+=impulse*(s ? -point.inverseMass[s] : point.inverseMass[s]);
        before[s].angular+=s ? -spin : spin;
        velocities[ends[s]]=before[s];
    }
}

template<VisitMode Mode>
__device__ void visitVelocity(const AvbdContactStepView& step, PxU32 i, AvbdMaterialResidual& residual)
{
	visitEndpoints<Mode>(step.velocity,step.rows[i].bodies,step.points[i],step.material[i],residual);
}

template<VisitMode Update, VisitMode Check>
__device__ void closeVelocityIsland(const AvbdContactStepView& step, PxU32 begin, PxU32 end)
{
	PxU32 nextCheck = 1;
	for(PxU32 sweep = 1; sweep <= AVBD_MATERIAL_MAX_ITERS; ++sweep)
	{
		AvbdMaterialResidual residual;
		for(PxU32 j = begin; j < end; ++j) visitVelocity<Update>(step,step.materialOrder[j],residual);
		if(sweep != nextCheck) continue;
		for(PxU32 j = begin; j < end; ++j) visitVelocity<Check>(step,step.materialOrder[j],residual);
		if(residual.converged()) break;
		nextCheck = PxMin(2*sweep, AVBD_MATERIAL_MAX_ITERS);
	}
}
}

// A lane owns only a small disconnected component. Larger components use
// disjoint endpoint colors and span arbitrarily many thread blocks.
extern "C" __global__ void avbdVelocityIslands(AvbdContactStepView step, PxU32 count)
{
	const PxU32 island = blockIdx.x * blockDim.x + threadIdx.x;
	if(island >= count) return;
	const PxU32 begin = step.islandOffsets[island], end = step.islandOffsets[island+1];
	AvbdMaterialResidual unused;
	for(PxU32 j = begin; j < end; ++j) visitVelocity<Replay>(step,step.materialOrder[j],unused);
	closeVelocityIsland<UpdateNormal,CheckNormal>(step,begin,end);
	closeVelocityIsland<UpdateFriction,CheckFriction>(step,begin,end);
}

// One lane owns one row for every sweep. Same-color writes to the shared
// endpoint velocities are disjoint. The owning lane keeps its material
// impulse, while the next color reads the completed endpoint updates.
template<bool Warp>
__device__ void solveVelocityTile(AvbdContactStepView step, AvbdVelocityTile tile, AvbdVelocityPair* velocities)
{
	const bool live = threadIdx.x < tile.end-tile.begin;
	const PxU32 row = live ? step.materialOrder[tile.begin+threadIdx.x] : 0;
	const AvbdTileLane lane = {live ? step.tileLanes[row] : 0u};
	const PxU32 color = live ? lane.color() : PX_MAX_U32;
	PxU32 ends[2];
	for(PxU32 s=0; s<2; ++s)
	{
		const PxU32 slot = lane.slot(s);
		ends[s] = slot == AvbdTileLane::World ? PX_MAX_U32 : slot;
		if(lane.owns(s)) velocities[slot] = step.velocity[step.rows[row].bodies[s]];
	}
	AvbdMaterialRow state;
	if(live) state = step.material[row];
	if(Warp) __syncwarp(); else __syncthreads();
	const auto& point = step.points[row];
	for(PxU32 phase=0; phase<3; ++phase)
	{
		const PxU32 limit = phase ? AVBD_MATERIAL_MAX_ITERS : 1;
		for(PxU32 sweep=1; sweep<=limit; ++sweep)
		{
			AvbdMaterialResidual residual;
			for(PxU32 c=0; c<tile.colors; ++c)
			{
				if(c==color)
				{
					if(!phase) visitEndpoints<Replay>(velocities,ends,point,state,residual);
					else if(phase==1) visitEndpoints<UpdateNormal>(velocities,ends,point,state,residual);
					else visitEndpoints<UpdateFriction>(velocities,ends,point,state,residual);
				}
				if(Warp) __syncwarp(); else __syncthreads();
			}
			if(phase && (sweep & (sweep-1))==0 && sweep<limit)
			{
				if(live && phase==1) visitEndpoints<CheckNormal>(velocities,ends,point,state,residual);
				if(live && phase==2) visitEndpoints<CheckFriction>(velocities,ends,point,state,residual);
				bool pending;
				if(Warp)
				{
					pending = __any_sync(0xffffffffu,!residual.converged());
					// A vote does not order shared-memory reads before the next color writes.
					__syncwarp();
				}
				else pending = __syncthreads_or(!residual.converged());
				if(!pending) break;
			}
		}
	}
	if(live)
	{
		step.material[row] = state;
		for(PxU32 s=0; s<2; ++s)
			if(lane.owns(s)) step.velocity[step.rows[row].bodies[s]] = velocities[ends[s]];
	}
}

extern "C" __global__ __launch_bounds__(AvbdTileLane::MaxRows) void avbdVelocityTiles(AvbdContactStepView step)
{
	extern __shared__ PxReal storage[];
	auto* velocities = reinterpret_cast<AvbdVelocityPair*>(storage);
	const auto tile = step.tiles[blockIdx.x];
	if(tile.end-tile.begin <= 32)
	{
		if(threadIdx.x < 32) solveVelocityTile<true>(step,tile,velocities);
	}
	else solveVelocityTile<false>(step,tile,velocities);
}

extern "C" __global__ void avbdVelocityColor(AvbdContactStepView step, PxU32 begin, PxU32 count, PxU32 mode, PxU32 sweep)
{
	const PxU32 lane = blockIdx.x * blockDim.x + threadIdx.x;
	if(lane >= count || (mode && step.activeThrough[mode-1] < sweep)) return;
	const PxU32 i = step.materialOrder[begin + lane];
	AvbdMaterialResidual unused;
	if(mode == Replay) visitVelocity<Replay>(step,i,unused);
	else if(mode == UpdateNormal) visitVelocity<UpdateNormal>(step,i,unused);
	else visitVelocity<UpdateFriction>(step,i,unused);
}

extern "C" __global__ void avbdVelocityCheck(AvbdContactStepView step, PxU32 begin, PxU32 count, PxU32 phase, PxU32 sweep)
{
	const PxU32 lane = blockIdx.x * blockDim.x + threadIdx.x;
	if(lane >= count || atomicAdd(step.activeThrough+phase-1,0u) < sweep) return;
	AvbdMaterialResidual residual;
	const PxU32 row = step.materialOrder[begin + lane];
	if(phase == 1) visitVelocity<CheckNormal>(step,row,residual);
	else visitVelocity<CheckFriction>(step,row,residual);
	if(!residual.converged()) atomicMax(step.activeThrough+phase-1,2*sweep);
}

// The driver limits this grid to simultaneously resident blocks. Collective
// barriers order colors; all blocks leave a certified phase together.
extern "C" __global__ void avbdVelocityGrid(AvbdContactStepView step, PxU32 colors)
{
	const auto grid = cooperative_groups::this_grid();
	const PxU32 lane = blockIdx.x*blockDim.x + threadIdx.x, stride = gridDim.x*blockDim.x;
	for(PxU32 phase = 0; phase < 3; ++phase)
	{
		const PxU32 limit = phase ? AVBD_MATERIAL_MAX_ITERS : 1;
		for(PxU32 sweep = 1; sweep <= limit; ++sweep)
		{
			AvbdMaterialResidual residual;
			for(PxU32 c = 0; c < colors; ++c)
			{
				const PxU32 first = step.colorOffsets[c], count = step.colorOffsets[c+1]-first;
				for(PxU32 j = lane; j < count; j += stride)
				{
					const PxU32 row = step.materialOrder[first+j];
					if(!phase) visitVelocity<Replay>(step,row,residual);
					else if(phase == 1) visitVelocity<UpdateNormal>(step,row,residual);
					else visitVelocity<UpdateFriction>(step,row,residual);
				}
				if(gridDim.x == 1) __syncthreads(); else grid.sync();
			}
			if(phase && (sweep & (sweep-1)) == 0 && sweep < limit)
			{
				const PxU32 first = step.colorOffsets[0], count = step.colorOffsets[colors]-first;
				bool pending = false;
				for(PxU32 j = lane; j < count; j += stride)
				{
					AvbdMaterialResidual rowResidual;
					const PxU32 row = step.materialOrder[first+j];
					if(phase == 1) visitVelocity<CheckNormal>(step,row,rowResidual);
					else visitVelocity<CheckFriction>(step,row,rowResidual);
					pending |= !rowResidual.converged();
				}
				const bool blockPending = __syncthreads_or(pending);
				if(gridDim.x == 1)
				{
					if(!blockPending) break;
				}
				else
				{
					if(!threadIdx.x && blockPending) atomicMax(step.activeThrough+phase-1,2*sweep);
					grid.sync();
					if(step.activeThrough[phase-1] <= sweep) break;
				}
			}
		}
	}
}

extern "C" __global__ void avbdVelocityFinish(AvbdContactStepView step, PxU32 bodies, PxU32 rows)
{
	const PxU32 i = blockIdx.x * blockDim.x + threadIdx.x;
	if(i < bodies && (!step.velocity[i].linear.isFinite() || !step.velocity[i].angular.isFinite())) atomicOr(step.invalid,1u);
	if(i < rows)
	{
		const auto& state = step.material[i];
		if(!PxIsFinite(state.normalImpulse) || !PxIsFinite(state.tangentImpulse0) || !PxIsFinite(state.tangentImpulse1))
			atomicOr(step.invalid,1u);
		step.impulses[i] = state.normalImpulse;
	}
}
