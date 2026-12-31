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

#ifndef DY_AVBD_VELOCITY_CONTACT_H
#define DY_AVBD_VELOCITY_CONTACT_H
#include "DyAvbdContactPotential.h"
#include "foundation/PxVec3.h"

namespace physx { namespace Dy {
static constexpr PxU32 AVBD_MATERIAL_MAX_ITERS = 32;
static constexpr PxReal AVBD_BOUNCE_SOR = 0.5f;
struct AvbdMaterialRow
{
	// First 56 bytes: hot solve-loop state (fits in a single 64-byte cache line).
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
	PxU8 solveNormal;
	PxU8 solveTangent;
	// Joint-coupled fallback normal uses the COM projection until the generic
	// hard-joint Schur mobility is available; tangents retain spatial response.
	PxU8 normalLinearOnly;
	// Cold setup / writeback metadata (unused during velocity sweep iterations).
	PxU32 rowIndex;
	// One common finalized-pose application point, expressed as a world arm
	// from each endpoint COM.  Equal/opposite material impulses at distinct
	// persistent AL anchors would manufacture an internal couple.
	PxVec3 armA;
	PxVec3 armB;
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
            // Translation and rotation have independent per-contact scales.
            response[k][2*side+1]=sign*angularResponse[k];
        }
    }
};

struct AvbdMaterialPoint
{
    AvbdMaterialAxis axes[3];
    PxU32 state;
    PxReal friction, slidingFriction;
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
// The unconstrained impulse decides stick. A sliding point uses the
// smaller dynamic disk for both the projected update and its residual.
template<bool Measure>
PX_CUDA_CALLABLE PX_FORCE_INLINE void tangentImpulse(const AvbdMaterialRow& state,
    const AvbdMaterialPoint& point, PxReal vt0, PxReal vt1, PxReal& j0, PxReal& j1)
{
    if((!Measure || point.slidingFriction != point.friction) && state.tangentInverse.x>0)
    {
        const PxVec3& inv=state.tangentInverse;
        const PxReal a=state.tangentImpulse0-inv.x*vt0-inv.y*vt1;
        const PxReal b=state.tangentImpulse1-inv.y*vt0-inv.z*vt1;
        const double radius=double(state.normalCapacity)*point.friction;
        if(PxIsFinite(a) && PxIsFinite(b) && double(a)*a+double(b)*b<=radius*radius)
        {
            j0=a;
            j1=b;
            return;
        }
    }
    j0=state.tangentImpulse0-state.tangentStep*vt0;
    j1=state.tangentImpulse1-state.tangentStep*vt1;
    avbdProjectCoulomb(state.normalCapacity,point.slidingFriction,j0,j1);
}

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
        PxReal j0,j1;
        tangentImpulse<Measure>(state,point,vt0,vt1,j0,j1);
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
