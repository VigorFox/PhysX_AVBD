// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_TET_SEPARATION_H
#define DY_AVBD_TET_SEPARATION_H

#include "foundation/PxVec3.h"
#include <limits>

namespace physx { namespace Dy {

// Signed extremum of four embedded corners on the fixed DCD axis.
template<class T,class Position>
PX_CUDA_CALLABLE PX_FORCE_INLINE bool avbdTetSideMinimum(const PxVec3T<T>& normal,
    const PxVec3T<T>& origin,PxU32 side,const Position& position,T& minimum)
{
    const T sign=side?T(-1):T(1);
    for(PxU32 i=0;i<4;++i)
    {
        const auto p=position(i);
        const T h=sign*normal.dot(PxVec3T<T>(p.x,p.y,p.z)-origin);
        if(!PxIsFinite(h))return false;
        if(i==0 || h<minimum)minimum=h;
    }
    return true;
}

template<class T> PX_CUDA_CALLABLE PX_FORCE_INLINE T avbdTetProjectionError(T scale)
{
    // Absolute error of the weighted embedding, axis projection and clearance.
    return T(64)*std::numeric_limits<T>::epsilon()*scale+T(64)*std::numeric_limits<T>::min();
}

// Reserve both endpoint projection errors. Each moving corner is affine in
// this node. The sum of the two sides' maximum slopes bounds the whole gap.
template<class T> PX_CUDA_CALLABLE PX_FORCE_INLINE T avbdTetDisplacementRadius(T gap,T error,T speed,bool immobile)
{
    const T slack=gap-T(2)*error;
    if(!(slack>0) || !PxIsFinite(slack))return T(0);
    if(immobile)return std::numeric_limits<T>::max();
    if(!(speed>std::numeric_limits<T>::min()) || !PxIsFinite(speed))return T(0);
    const T r=(slack/speed)*(T(1)-T(128)*std::numeric_limits<T>::epsilon());
    return PxIsFinite(r)?r:T(0);
}

// Remaining separation radius after a neighboring Particle3 publication.
// The common primal table already holds the norm of the rounded pose change.
struct AvbdTetMotionBudget
{
    PxReal radius,embeddingRate;
    PxU32 block,sweep;

    PX_CUDA_CALLABLE PX_FORCE_INLINE void debit(PxReal travel)
    {
        // Only called for a published change. An underflowing squared norm
        // cannot bound the displacement; force a full geometry check there.
        if(!PxIsFinite(travel) || !(travel*travel>std::numeric_limits<PxReal>::min()))
        {
            radius=0;
            return;
        }
        const PxReal guard=8*std::numeric_limits<PxReal>::epsilon();
        radius=PxMax(PxReal(0),(radius-travel*(1+guard))*(1-guard));
    }
};

} }
#endif
