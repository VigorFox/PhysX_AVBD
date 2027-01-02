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

#ifndef DY_AVBD_INCIDENCE_RESPONSE_H
#define DY_AVBD_INCIDENCE_RESPONSE_H
#include "DyAvbdContactPotential.h"
#include "DyAvbdOgcActivation.h"
#include "foundation/PxQuat.h"

namespace physx { namespace Dy {
// Condense the nodal inertia before evaluating the common normal and
// tangential traction. Positive pressure acts on the signed row Jacobian.
template<class Law> PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdIncidenceTraction(
    const Law& law,PxReal soft,PxReal gap,const PxVec3& slip,const PxVec3& motion,
    PxReal (&pressure)[3],PxReal (&slope)[3])
{
    const PxReal series=1/(1+law.rho*soft),rho=law.rho*series;
    const auto normal=avbdBoundedNormalEnvelope(gap+motion.x,law.lambda*series,rho,law.c.contactRadius,law.c.contactStiffness,-law.minLambda);
    pressure[0]=normal.force;slope[0]=normal.hessian;
    pressure[1]=pressure[2]=slope[1]=slope[2]=0;
    if(law.c.mu<=0 || pressure[0]<=0 || law.c.rhoT0<=0)return;
    const PxVec3 t1=law.tangent1();
    slope[1]=law.c.rhoT0/(1+law.c.rhoT0*soft);slope[2]=law.c.rhoT1/(1+law.c.rhoT1*soft);
    pressure[1]=-slope[1]*(law.c.lambdaT0/law.c.rhoT0+law.c.t0.dot(slip)+motion.y);
    pressure[2]=-slope[2]*(law.c.lambdaT1/law.c.rhoT1+t1.dot(slip)+motion.z);
    const PxReal scale=avbdProjectCoulomb(-pressure[0],law.c.mu,pressure[1],pressure[2]);
    slope[1]*=scale;slope[2]*=scale;
}

// The moment arm belongs to the live pose; the inverse-inertia metric
// belongs to the solve-start frame.
PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdIncidenceJacobian(const PxQuat& start,const PxVec3& arm,
    const PxVec3& axis,PxReal sign,PxReal linear,const PxVec3& angular,PxReal (&J)[6])
{
    const auto lever=start.rotateInv(arm.cross(axis));
    for(PxU32 j=0;j<3;++j)
    {
        J[j]=linear*sign*axis[j];
        J[j+3]=angular[j]*sign*lever[j];
    }
}
} }
#endif
