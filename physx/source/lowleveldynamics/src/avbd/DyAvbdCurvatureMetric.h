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

#ifndef DY_AVBD_CURVATURE_METRIC_H
#define DY_AVBD_CURVATURE_METRIC_H
#include "foundation/PxSimpleTypes.h"
#include <cmath>
#include <limits>
namespace physx { namespace Dy {
// Fixed physical block LDLT factorization shared by local curvature regularization and nonlinear blocks.
inline bool avbdSolveSmallBlock(const double* matrix,const double* rhs,double* x,PxU32 n)
{
    double L[36]={},D[6]={},v[6]={};
    for(PxU32 i=0;i<n;++i)
    {
        for(PxU32 j=0;j<i;++j)
        {double a=matrix[6*i+j];for(PxU32 k=0;k<j;++k)a-=L[6*i+k]*D[k]*L[6*j+k];L[6*i+j]=a/D[j];}
        double a=matrix[6*i+i];for(PxU32 k=0;k<i;++k)a-=L[6*i+k]*L[6*i+k]*D[k];
        if(!(a>0) || !std::isfinite(a))return false;D[i]=a;
        v[i]=rhs[i];for(PxU32 j=0;j<i;++j)v[i]-=L[6*i+j]*v[j];
    }
    for(PxU32 ii=n;ii>0;--ii)
    {const PxU32 i=ii-1;x[i]=v[i]/D[i];for(PxU32 j=i+1;j<n;++j)x[i]-=L[6*j+i]*x[j];if(!std::isfinite(x[i]))return false;}
    return true;
}
// Modify only nonpositive modes of an ASSEMBLED physical block. Positive
// blocks retain their exact curvature, including cancellation between rows.
// The old SPD metric supplies units and a positive model in indefinite modes.
inline bool avbdRegularizeLocalCurvature(double* K,const double* M,PxU32 n)
{
    if(n!=3 && n!=6)return false;
    double zero[6]={},test[6]={};if(avbdSolveSmallBlock(K,zero,test,n))return true;
    double L[6][6]={},inverse[6][6]={},B[6][6]={},Q[6][6]={};
    for(PxU32 i=0;i<n;++i)for(PxU32 j=0;j<=i;++j)
    {
        double value=M[6*i+j];for(PxU32 k=0;k<j;++k)value-=L[i][k]*L[j][k];
        if(i==j){if(!(value>0) || !std::isfinite(value))return false;L[i][j]=std::sqrt(value);}
        else L[i][j]=value/L[j][j];
    }
    for(PxU32 col=0;col<n;++col)for(PxU32 i=0;i<n;++i)
    {double value=i==col?1:0;for(PxU32 j=0;j<i;++j)value-=L[i][j]*inverse[j][col];inverse[i][col]=value/L[i][i];}
    for(PxU32 i=0;i<n;++i)
    {
        Q[i][i]=1;
        for(PxU32 j=0;j<=i;++j)
        {double value=0;for(PxU32 a=0;a<n;++a)for(PxU32 b=0;b<n;++b)value+=inverse[i][a]*K[6*a+b]*inverse[j][b];B[i][j]=B[j][i]=value;}
    }
    bool converged=false;
    for(PxU32 sweep=0;sweep<64 && !converged;++sweep)
    {
        converged=true;
        for(PxU32 p=0;p<n;++p)for(PxU32 q=p+1;q<n;++q)
        {
            const double off=B[p][q],a=B[p][p],b=B[q][q];
            if(std::abs(off)<=16*std::numeric_limits<double>::epsilon()*std::sqrt(std::abs(a)*std::abs(b)))continue;
            converged=false;const double tau=(b-a)/(2*off);
            const double t=std::copysign(1.,tau)/(std::abs(tau)+std::hypot(1.,tau)),c=1/std::sqrt(1+t*t),s=t*c;
            B[p][p]=a-t*off;B[q][q]=b+t*off;B[p][q]=B[q][p]=0;
            for(PxU32 k=0;k<n;++k)
            {
                if(k!=p && k!=q){const double x=B[k][p],y=B[k][q];B[k][p]=B[p][k]=c*x-s*y;B[k][q]=B[q][k]=s*x+c*y;}
                const double x=Q[k][p],y=Q[k][q];Q[k][p]=c*x-s*y;Q[k][q]=s*x+c*y;
            }
        }
    }
    if(!converged)return false;
    for(PxU32 mode=0;mode<n;++mode)if(B[mode][mode]<=0)
    {
        double v[6]={};for(PxU32 i=0;i<n;++i)for(PxU32 j=0;j<=i;++j)v[i]+=L[i][j]*Q[j][mode];
        for(PxU32 i=0;i<n;++i)for(PxU32 j=0;j<=i;++j)
        {const double value=K[6*i+j]+(1-B[mode][mode])*v[i]*v[j];K[6*i+j]=K[6*j+i]=value;}
    }
    return avbdSolveSmallBlock(K,zero,test,n);
}
} }
#endif
