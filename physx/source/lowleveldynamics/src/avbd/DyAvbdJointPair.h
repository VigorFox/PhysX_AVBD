// SPDX-License-Identifier: BSD-3-Clause
#pragma once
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
