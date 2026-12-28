// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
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
