// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "foundation/PxSimpleTypes.h"

namespace physx
{
struct AvbdSoftRigidAccum
{
	double rhs[6];
	double h[21];
	PxU32 touched;
	PxU32 pad;
	float subStartP[3];
	float subStartQ[4];
	float subTargetP[3];
	float subTargetQ[4];
	float subVelLin[3];
	float subVelAng[3];
};
}
