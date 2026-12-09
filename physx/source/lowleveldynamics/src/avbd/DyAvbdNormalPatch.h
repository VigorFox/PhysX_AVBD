// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_NORMAL_PATCH_H
#define DY_AVBD_NORMAL_PATCH_H

#include "DyAvbdKernelsScalar.h"

namespace physx { namespace Dy {

// One candidate active set of a frictionless affine NP patch. Independent
// lanes can test all 2^count candidates. W is the full J (h^2 M^-1) J^T,
// including shared particle weights and rigid moment arms. The trial solves
// 0 <= f perpendicular to (W + diag(compliance)) f - demand >= 0.
// A finite forceLimit bounds the validity of this quadratic OGC branch.
// Exceeding it rejects the candidate instead of clipping the contact force.
PX_CUDA_CALLABLE inline bool avbdNormalPatchCandidate(PxU32 count,PxU32 mask,
    const PxReal (&W)[4][4],const PxReal (&demand)[4],const PxReal (&compliance)[4],
    const PxReal (&forceLimit)[4],PxReal (&force)[4])
{
    if(!count || count>4 || mask>=(1u<<count))return false;
    PxReal H[6][6]={},rhs[6]={},solution[6];
    for(PxU32 i=0;i<6;++i)H[i][i]=1;
    for(PxU32 i=0;i<count;++i)if(mask&(1u<<i))
    {
        rhs[i]=demand[i];
        for(PxU32 j=0;j<count;++j)if(mask&(1u<<j))H[i][j]=W[i][j];
        H[i][i]+=compliance[i];
    }
    if(!avbdKernelLdlt6(H,rhs,solution))return false;
    for(PxU32 i=0;i<count;++i)
    {
        force[i]=solution[i];
        if(!PxIsFinite(force[i]) || force[i]<0 || force[i]>forceLimit[i])return false;
        const PxReal elastic=solution[i]*compliance[i];
        PxReal slack=elastic-demand[i],scale=PxAbs(elastic)+PxAbs(demand[i]);
        for(PxU32 j=0;j<count;++j)
        {
            const PxReal term=W[i][j]*solution[j];slack+=term;scale+=PxAbs(term);
        }
        const PxReal roundoff=32.f*PX_EPS_F32*scale;
        if(!PxIsFinite(slack) || (mask&(1u<<i)?PxAbs(slack)>roundoff:slack < -roundoff))return false;
    }
    return true;
}

} }
#endif
