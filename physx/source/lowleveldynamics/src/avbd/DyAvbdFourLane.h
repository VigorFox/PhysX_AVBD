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

#ifndef DY_AVBD_FOUR_LANE_H
#define DY_AVBD_FOUR_LANE_H
#include "foundation/PxVecMath.h"
namespace physx { namespace Dy {
// Four independent rows, with coordinates in separate registers.
struct AvbdFourLane
{
    using Lane=aos::Vec4V;
    struct Vector {Lane x,y,z;};
    static Vector sub(const Vector& a,const Vector& b)
    {return {aos::V4Sub(a.x,b.x),aos::V4Sub(a.y,b.y),aos::V4Sub(a.z,b.z)};}
    static Vector add(const Vector& a,const Vector& b)
    {return {aos::V4Add(a.x,b.x),aos::V4Add(a.y,b.y),aos::V4Add(a.z,b.z)};}
    static Vector mul(const Vector& a,Lane b)
    {return {aos::V4Mul(a.x,b),aos::V4Mul(a.y,b),aos::V4Mul(a.z,b)};}
    static Lane dot(const Vector& a,const Vector& b)
    {return aos::V4Add(aos::V4Add(aos::V4Mul(a.x,b.x),aos::V4Mul(a.y,b.y)),aos::V4Mul(a.z,b.z));}
    static Vector cross(const Vector& a,const Vector& b)
    {
        return {aos::V4Sub(aos::V4Mul(a.y,b.z),aos::V4Mul(a.z,b.y)),
                aos::V4Sub(aos::V4Mul(a.z,b.x),aos::V4Mul(a.x,b.z)),
                aos::V4Sub(aos::V4Mul(a.x,b.y),aos::V4Mul(a.y,b.x))};
    }
};
} }
#endif
