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
