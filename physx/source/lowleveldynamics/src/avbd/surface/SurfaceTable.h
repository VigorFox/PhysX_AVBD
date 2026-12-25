#pragma once
#include "avbd/DyAvbdNodalShell.h"
#include "avbd/AvbdSoftRigidCoupling.h"
#include "SurfaceRows.cuh"

namespace physx {
#if defined(__CUDACC__) || defined(PX_AVBD_CUDA_SURFACE)
using SurfaceIndices = uint4;
using SurfacePosition = float4;
using SurfacePair = uint2;
using SurfaceView = PxgFEMCloth;
#else
struct SurfaceIndices { PxU32 x,y,z,w; };
struct SurfacePair { PxU32 x,y; };
using SurfacePosition = PxVec4;
struct SurfaceView
{
    SurfacePosition* mPosition_InvMass;
    const SurfaceIndices* mTriangleVertexIndices;
};
#endif
struct SurfaceElement
{
    Dy::AvbdNodalShellRest rest;
    PxU32 node[4];
    float mu, lambda, bend;
};
struct SurfaceState
{
    PxVec3 start, hat, frameStart;
    float invMass;
};
struct SurfaceBox { PxVec3 lo,hi; };
struct SurfaceBasisNode { PxU32 id[4]; float w[4]; };
struct SurfaceBasisTerm { PxU32 vertex; float weight; };
struct SurfaceLevel
{
    const SurfaceBasisNode* interpolation;
    const SurfaceBasisTerm* terms;
    const PxU32* offsets;
    const float *stiffness, *diagonal;
    PxVec3 *delta,*centers,*rotations;
    PxU32 count;
};
struct SurfaceFeature
{
    PxVec3 n; float gap;
    PxU32 ids[6],next[6];
    float weights[6], floor[6], rho;
    PxVec3 dual;
    PxU32 split,size;
};
struct SurfaceTable
{
    const SurfaceElement* elements;
    const PxU32 *offsets, *refs, *order, *colorEnds;
    SurfaceState* state;
    SurfaceRigidRow* rows;
    const PxU32* nrRows;
    PxU32* heads;
    PxU32* diagnostics; volatile PxU32* failure;
    PxU32 count, colors, slot, capacity;
    float radius, ogcSep;
    PxU32 faces, leaves, featureCapacity, epoch;
    PxU32 *selfHeads, *featureCount;
    SurfaceBox *boxes, *faceBoxes;
    SurfaceFeature* features;
    PxVec3 *seeds, *snapshot;
    const PxU32* nodeColor;
    SurfaceIndices* planeRanges;
    SurfacePosition* planes;
    PxU32 *planeRows, *forceRefs, *planeCount;
    float* planeShift;
    SurfacePair* pairs;
    unsigned long long* pairCount;
    PxU32 pairCapacity;
    SurfaceLevel levels[3];
    PxVec3 *residual, *supportNormals;
    AvbdSoftRigidAccum* rigidAccum;
    PxU32* dynamicCount;
    PxU32 numRigidBodies;
    PxU32 hasJoints;
    PxVec3 gravity;
    float linearDamping;
};
}
