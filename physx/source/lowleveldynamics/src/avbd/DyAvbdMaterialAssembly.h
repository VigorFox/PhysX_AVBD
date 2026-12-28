// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_MATERIAL_ASSEMBLY_H
#define DY_AVBD_MATERIAL_ASSEMBLY_H
#include "DyAvbdBlockGroup.h"

namespace physx { namespace Dy {
PX_FORCE_INLINE void avbdAddOuter(PxReal H[6][6],const PxVec3& jLin,const PxVec3& jAng,PxReal s)
{
    for(PxU32 i=0;i<3;++i) for(PxU32 j=0;j<3;++j)
    {
        H[i][j]+=s*jLin[i]*jLin[j];H[i][j+3]+=s*jLin[i]*jAng[j];
        H[i+3][j]+=s*jAng[i]*jLin[j];H[i+3][j+3]+=s*jAng[i]*jAng[j];
    }
}
// Transient numerical destination for the existing row program. Diagonal
// blocks and off-diagonal factors are stamped from the SAME material sample.
template<class Scalar,PxU32 FactorCapacity=16> struct AvbdRigidAssemblyT
{
    PxReal hessian[6][6];Scalar gradient[6];
    const PxU32* coupledRows;
    PxU32 count,member;
    AvbdGroupFactorT<FactorCapacity>* factors;
    bool consistent;
    const PxU32* factorOffsets;
    PxU32 lockedMask=0;
    void record(PxU32 row,const PxVec3& linear,const PxVec3& angular,PxReal curvature,PxU32 rank=0)
    {
        PxU32 lo=0,hi=count;
        while(lo<hi){const PxU32 mid=(lo+hi)/2;if(coupledRows[mid]<row)lo=mid+1;else hi=mid;}
        if(lo==count || coupledRows[lo]!=row)return;
        if(factorOffsets[lo]+rank>=factorOffsets[lo+1]){consistent=false;return;}
        AvbdGroupFactorT<FactorCapacity>& factor=factors[factorOffsets[lo]+rank-factorOffsets[0]];
        if(factor.curvature!=0 && factor.curvature!=curvature)consistent=false;
        factor.curvature=curvature;
        for(PxU32 k=0;k<3;++k)
        {
            factor.jacobian[member][k]=(lockedMask&(1u<<k))?0:linear[k];
            factor.jacobian[member][k+3]=(lockedMask&(1u<<(k+3)))?0:angular[k];
        }
    }
    void addFactor(PxU32 row,const PxVec3& linear,const PxVec3& angular,PxReal curvature,PxU32 rank=0)
    {avbdAddOuter(hessian,linear,angular,curvature);record(row,linear,angular,curvature,rank);}
};
typedef AvbdRigidAssemblyT<PxReal> AvbdRigidAssembly;
} }
#endif
