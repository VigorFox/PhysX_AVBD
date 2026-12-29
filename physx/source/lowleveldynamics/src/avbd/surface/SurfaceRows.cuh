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

// Compact device payload for one native narrowphase witness. Reaction and
// history have one owner per witness, including triangular barycentric hits.
#ifndef DY_AVBD_SURFACE_ROWS_CUH
#define DY_AVBD_SURFACE_ROWS_CUH
#include "foundation/PxVec3.h"
namespace physx {
struct SurfaceRigidRow
{
    PxVec3 normal; PxReal gap;
    PxVec3 endPoint; PxU32 body;
    PxVec3 weights; PxReal friction;
    PxU32 vertices[3]; PxU32 arity;
    PxVec3 dual, rigidTravel; PxReal rho, restOffset; PxU32 next[3];
    // A separating witness contributes no tangential impulse to prediction.
    // PxVec3's default constructor deliberately leaves its lanes uninitialized.
    PxVec3 seedImpulseDt = PxVec3(0.f); PxReal seedInverseMobility = 0.f;
    PxVec3 localAnchor = PxVec3(0.f); PxU32 isDynamic = 0u;
    PxVec3 startAnchor = PxVec3(0.f); PxReal rigidMobility = 0.f;
    PxVec3 localNormal = PxVec3(0.f); PxU32 isHalfSpace = 0u;
    PxU32 slot = 0u;
};
struct SurfaceAttachRow
{
    PxU32 vertices[3];
    PxU32 arity;
    PxU32 next[3];
    PxU32 body;
    PxVec3 weights;
    PxU32 isDynamic;
    PxVec3 localAnchor;
    PxReal rho;
    PxVec3 targetWorld;
    PxReal rigidMobility;
    PxVec3 dual;
    PxReal pad;
};
}

#endif // DY_AVBD_SURFACE_ROWS_CUH
