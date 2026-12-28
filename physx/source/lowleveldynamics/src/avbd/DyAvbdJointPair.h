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

#ifndef DY_AVBD_JOINT_PAIR_H
#define DY_AVBD_JOINT_PAIR_H
#include "foundation/PxVec3.h"

namespace physx
{
namespace Dy
{
struct AvbdPairOrigin
{
	PxVec3 start, halfTravel;
	PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdPairOrigin(PxVec3 a, PxVec3 b, PxReal h)
		: start((a + b) * (-0.5f * h)), halfTravel((a - b) * (0.5f * h))
	{
	}
	PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3 target(PxU32 side) const
	{
		return side ? -halfTravel : halfTravel;
	}
};

// Only a complete translation lock with two exclusively writable endpoints
// has this inverse mobility. p and pHat are in the same step-local chart.
// This is the pair's actual accepted force in world axes. The original
// row multipliers remain the input for the next dual update.
template <typename Body>
PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3 avbdAcceptedPairForce(const Body& a, const Body& b, PxReal dt)
{
	const PxVec3 relative = (a.p - a.pHat) - (b.p - b.pHat);
	return relative / ((a.invMass + b.invMass) * dt * dt);
}
} // namespace Dy
} // namespace physx

#endif // DY_AVBD_JOINT_PAIR_H
