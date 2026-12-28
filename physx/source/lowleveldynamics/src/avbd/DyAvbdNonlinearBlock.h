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

#ifndef DY_AVBD_NONLINEAR_BLOCK_H
#define DY_AVBD_NONLINEAR_BLOCK_H
#include "DyAvbdContactPotential.h"
#include "DyAvbdCurvatureMetric.h"

namespace physx { namespace Dy {
// Under-relax the multiplier ascent by the row's inertial response. The
// augmented primal force still uses rho. No multiplier decay is introduced,
// so an unsaturated fixed point still requires C=0, independent of rho.
inline double avbdInertialDualStep(double rho,double mobility,double dt)
{return avbdInertialPenalty(rho,mobility,dt);}

// One actual nonlinear block sample. No pose, dual or integrator is owned here.
// K retains signed curvature; M supplies units only for nonpositive modes.
struct AvbdNonlinearBlock
{
    double K[36]={},M[36]={},gradient[6]={},step[6]={};
    PxU32 dimension=6,locked=0;
    bool solved=false;
    void solve()
    {
        solved=false;
        for(double& x:step)x=0;
        if(dimension!=3 && dimension!=6)return;
        double model[36],metric[36],rhs[6]={};
        for(PxU32 i=0;i<dimension;++i)
        {
            if(!std::isfinite(gradient[i]))return;
            rhs[i]=(locked&(1u<<i))?0:-gradient[i];
            for(PxU32 j=0;j<dimension;++j)
            {
                const PxU32 k=6*i+j;
                if(!std::isfinite(K[k]) || !std::isfinite(M[k]))return;
                const bool fixed=(locked&((1u<<i)|(1u<<j)))!=0;
                model[k]=fixed?(i==j?1:0):K[k];
                metric[k]=fixed?(i==j?1:0):M[k];
            }
        }
        solved=avbdRegularizeLocalCurvature(model,metric,dimension) &&
            avbdSolveSmallBlock(model,rhs,step,dimension);
    }
};
} }
#endif
