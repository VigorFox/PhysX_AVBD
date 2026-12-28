// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_RIGID_CONTACT_STEP_H
#define DY_AVBD_RIGID_CONTACT_STEP_H

#include "DyAvbdRigidPrediction.h"
#include "DyAvbdVelocityContact.h"
#include "foundation/PxTransform.h"

namespace physx { namespace Dy {

struct AvbdVelocityPair { PxVec3 linear, angular; };

} }
#endif
