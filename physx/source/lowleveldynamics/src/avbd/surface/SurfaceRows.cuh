// Compact device payload for one native narrowphase witness. Reaction and
// history have one owner per witness, including triangular barycentric hits.
#pragma once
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
};
}
