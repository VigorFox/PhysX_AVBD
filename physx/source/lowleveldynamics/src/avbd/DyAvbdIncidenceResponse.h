// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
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
    const auto normal=avbdOGCNormalEnvelope(gap+motion.x,law.lambda*series,rho,law.contactRadius,law.contactStiffness);
    pressure[0]=normal.force;slope[0]=normal.hessian;
    pressure[1]=pressure[2]=slope[1]=slope[2]=0;
    if(law.mu<=0 || pressure[0]<=0 || law.rhoT0<=0)return;
    slope[1]=law.rhoT0/(1+law.rhoT0*soft);slope[2]=law.rhoT1/(1+law.rhoT1*soft);
    pressure[1]=-slope[1]*(law.lambdaT0/law.rhoT0+law.t0.dot(slip)+motion.y);
    pressure[2]=-slope[2]*(law.lambdaT1/law.rhoT1+law.t1.dot(slip)+motion.z);
    const PxReal scale=avbdProjectCoulomb(-pressure[0],law.mu,pressure[1],pressure[2]);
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
