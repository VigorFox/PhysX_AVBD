// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_VELOCITY_CONTACT_H
#define DY_AVBD_VELOCITY_CONTACT_H
#include "DyAvbdContactPotential.h"
#include "foundation/PxVec3.h"

namespace physx { namespace Dy {
static constexpr PxU32 AVBD_MATERIAL_MAX_ITERS = 32;
static constexpr PxReal AVBD_BOUNCE_SOR = 0.5f;
struct AvbdMaterialRow
{
	PxU32 rowIndex;
	// One common finalized-pose application point, expressed as a world arm
	// from each endpoint COM.  Equal/opposite material impulses at distinct
	// persistent AL anchors would manufacture an internal couple.
	PxVec3 armA;
	PxVec3 armB;
	// Normal load already supplied by the accepted OGC pose objective. It
	// contributes Coulomb capacity and the public maxImpulse budget, but is not
	// scattered a second time by the velocity complementarity solve.
	PxReal positionNormalImpulse;
	PxReal normalImpulse;
	PxReal normalCapacity;
	PxReal tangentImpulse0;
	PxReal tangentImpulse1;
	PxReal normalTarget;
	PxReal normalEffectiveMass;
	PxReal maxNormalImpulse;
	PxReal tangentStep;
    // Inverse of the 2D tangential mobility in the frozen contact frame.
    PxVec3 tangentInverse;
	PxU32 solveNormal;
	PxU32 solveTangent;
	// Joint-coupled fallback normal uses the COM projection until the generic
	// hard-joint Schur mobility is available; tangents retain spatial response.
	// WGSL has no 8-bit integer type and Slang's WGSL emitter aborts on an
	// 8-bit struct member, so these are 32-bit on every target.
	PxU32 normalLinearOnly;
};

struct AvbdMaterialAxis
{
    // Lanes are linear A, angular A, linear B, angular B (including signs).
    // Gather uses J. Scatter uses M^-1 J^T prepared at the material epoch.
    PxReal jacobian[3][4], response[3][4];
    double baseSpeed;

    PX_CUDA_CALLABLE void setEndpoint(PxU32 side, const PxVec3& direction, const PxVec3& angular,
        const PxVec3& angularResponse, PxReal inverseMass)
    {
        const PxReal sign=side ? -1.f : 1.f;
        for(PxU32 k=0;k<3;++k)
        {
            jacobian[k][2*side]=sign*direction[k];
            response[k][2*side]=jacobian[k][2*side]*inverseMass;
            jacobian[k][2*side+1]=sign*angular[k];
            response[k][2*side+1]=inverseMass>0.f ? sign*angularResponse[k] : 0.f;
        }
    }
};

struct AvbdMaterialPoint
{
    AvbdMaterialAxis axes[3];
    PxU32 state;
    PxReal friction;
};

struct AvbdMaterialResidual
{
    PxReal error = 0, scale = 1;
    PX_CUDA_CALLABLE bool converged() const { return error <= 1.0e-5f * scale; }
    PX_CUDA_CALLABLE void include(PxReal e, PxReal s) { error=PxMax(error,e); scale=PxMax(scale,s); }
};

PX_CUDA_CALLABLE inline void avbdSetTangentMetric(AvbdMaterialRow& material, PxReal w0, PxReal w1, PxReal w01)
{
	material.tangentInverse = PxVec3(0.f);
	if(!(w0 > 0 && w1 > 0)) return;
	const PxReal diff = w0 - w1;
	const PxReal lipschitz = .5f * (w0 + w1 + PxSqrt(PxMax(0.f, diff * diff + 4 * w01 * w01)));
	if(!(lipschitz > 1.e-12f)) return;
	const double det = double(w0) * w1 - double(w01) * w01;
	if(det > 0) material.tangentInverse = PxVec3(PxReal(w1 / det), PxReal(-w01 / det), PxReal(w0 / det));
	material.tangentStep = AVBD_BOUNCE_SOR / lipschitz;
	material.solveTangent = 1;
}

namespace contactMaterial {
template<bool Measure, bool Friction, class Velocity, class Point>
PX_CUDA_CALLABLE inline void visitPoint(Velocity& v, AvbdMaterialRow& state,
    const Point& point, AvbdMaterialResidual& residual)
{
    if(state.solveNormal)
    {
        const PxReal gap=v.speed(point.axes[0])-state.normalTarget;
        if(Measure)
        {
            // At the authored impulse limit, a closing residual satisfies
            // the upper-bound KKT condition. A zero-width interval is fixed.
            PxReal e=state.normalImpulse>1e-8f ? PxAbs(gap) : PxMax(0.f,-gap);
            if(state.normalImpulse>=state.maxNormalImpulse)
                e=state.maxNormalImpulse==0 ? 0.f : PxMax(0.f,gap);
            residual.include(e,PxMax(PxAbs(gap),PxAbs(state.normalTarget)));
        }
        else
        {
            const PxReal old=state.normalImpulse;
            state.normalImpulse=PxClamp(old-gap*state.normalEffectiveMass,0.f,state.maxNormalImpulse);
            state.normalCapacity=state.positionNormalImpulse+state.normalImpulse;
            v.scatter(point.axes[0],state.normalImpulse-old);
        }
    }
    if(Friction && state.solveTangent)
    {
        const PxReal vt0=v.speed(point.axes[1]), vt1=v.speed(point.axes[2]);
        PxReal j0=state.tangentImpulse0-state.tangentStep*vt0;
        PxReal j1=state.tangentImpulse1-state.tangentStep*vt1;
        bool stick=false;
        if(!Measure && state.tangentInverse.x>0)
        {
            const PxVec3& inv=state.tangentInverse;
            const PxReal a=state.tangentImpulse0-inv.x*vt0-inv.y*vt1;
            const PxReal b=state.tangentImpulse1-inv.y*vt0-inv.z*vt1;
            const double radius=double(state.normalCapacity)*point.friction;
            stick=PxIsFinite(a) && PxIsFinite(b) && double(a)*a+double(b)*b<=radius*radius;
            if(stick){j0=a; j1=b;}
        }
        if(!stick) avbdProjectCoulomb(state.normalCapacity,point.friction,j0,j1);
        const PxReal d0=j0-state.tangentImpulse0, d1=j1-state.tangentImpulse1;
        if(Measure)
            residual.include(PxSqrt(d0*d0+d1*d1)/state.tangentStep,PxSqrt(vt0*vt0+vt1*vt1));
        else
        {
            state.tangentImpulse0=j0; state.tangentImpulse1=j1;
            v.scatter(point.axes[1],d0); v.scatter(point.axes[2],d1);
        }
    }
}
}
} }
#endif
