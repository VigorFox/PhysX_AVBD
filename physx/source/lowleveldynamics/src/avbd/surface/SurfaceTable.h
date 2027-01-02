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

#ifndef DY_AVBD_SURFACE_TABLE_H
#define DY_AVBD_SURFACE_TABLE_H
#include "avbd/DyAvbdNodalShell.h"
#include "avbd/AvbdSoftRigidCoupling.h"
#include "SurfaceRows.cuh"

namespace physx {
#if defined(__CUDACC__) || defined(PX_AVBD_CUDA_SURFACE)
using SurfaceIndices = uint4;
using SurfacePosition = float4;
using SurfacePair = uint2;
using SurfaceFloat2 = float2;
using SurfaceView = PxgFEMCloth;
#else
struct SurfaceIndices { PxU32 x,y,z,w; };
struct SurfacePair { PxU32 x,y; };
struct SurfaceFloat2 { float x,y; };
using SurfacePosition = PxVec4;
struct SurfaceView
{
    SurfacePosition* mPosition_InvMass;
    const SurfaceIndices* mTriangleVertexIndices;
};
#endif
// Compact 32-byte rest element (half a CPU cache line, 16-byte aligned).
// Membrane uses node[3] == PX_MAX_U32 and stores Gram-Schmidt shape coefficients
// (s2x is identically 0 by construction) + rest area; material mu/lambda live once on SurfaceTable.
// Hinge uses node[3] < vertexCount and stores rest edge length, restCos, restSin, and per-edge bend.
PX_ALIGN_PREFIX(16)
struct SurfaceElement
{
    struct MemData { float s1x, s1y, s2y, area; };
    struct HingeData { float length, restCos, restSin, bend; };
    PxU32 node[4];
    union
    {
        MemData mem;
        HingeData hinge;
    };

    PX_CUDA_CALLABLE PX_FORCE_INLINE bool isMembrane() const { return node[3] == PX_MAX_U32; }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 arity() const { return isMembrane() ? 3u : 4u; }
    PX_CUDA_CALLABLE PX_FORCE_INLINE void memShape(PxU32 k, float& sx, float& sy) const
    {
        if (k == 1u) { sx = mem.s1x; sy = mem.s1y; }
        else if (k == 2u) { sx = 0.0f; sy = mem.s2y; }
        else { sx = -mem.s1x; sy = -(mem.s1y + mem.s2y); }
    }
}
PX_ALIGN_SUFFIX(16);
PX_COMPILE_TIME_ASSERT(sizeof(SurfaceElement) == 32u);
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
    const float* vertStiff;
    SurfaceRigidRow* rows;
    const PxU32* nrRows;
    PxU32* heads;
    PxU32* diagnostics; volatile PxU32* failure;
    PxU32 count, colors, slot, capacity;
    float radius, ogcSep;
    float mu, lambda;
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
    static constexpr PxU32 kMaxSurfaceLevels = 5u;
    SurfaceLevel levels[kMaxSurfaceLevels];
    PxU32 numLevels;
    PxU32 disableSelfCollision;
    PxVec3 *residual, *supportNormals;
    AvbdGpuCouplingRow* couplingRows;
    PxU32* coupleHeads;
    AvbdGpuFemAttachRow* femAttachRows;
    PxU32* femAttachHeads;
    PxU32* dynamicCount;
    PxU32* femAttachCount;
    PxU32* solvedStandalone;
    PxU32 numRigidBodies;
    PxU32 hasJoints;
    PxVec3 gravity;
    float linearDamping;
    float maxLinearVelocity;
    float elasticDamp;
    float bendDamp;
    SurfaceAttachRow* attachRows;
    PxU32* attachHeads;
    PxU32 attachCount;
    // Compact 16-byte SoA GPU buffers (populated for Slang SPIR-V/WGSL fast paths;
    // CUDA cooperative path continues using the original fields above unchanged).
    const PxU32* triOffsets;         // 624
    const PxU32* triRefs;            // 632
    const SurfaceIndices* triNodes;  // 640
    const SurfacePosition* triShape; // 648: (sh1.x, sh1.y, sh2.x, sh2.y)
    const SurfacePosition* triMat;   // 656: (2*mu*area, lam*area, mu*area, area)
    const PxU32* hingeOffsets;       // 664
    const PxU32* hingeRefs;          // 672
    const SurfaceIndices* hingeNodes;// 680
    const SurfacePosition* hingeRest;// 688: (bend*len, restCos, restSin, len)
    SurfacePosition* startInvMass;   // 696: (start.xyz, invMass)
    SurfacePosition* hatPos;         // 704: (hat.xyz, guard)
    SurfacePosition* snapshot4;      // 712: (pos - start, guard) color-synchronized
    PxU32* selfCounts;               // 720
    SurfacePosition* featNrmGap;     // 728: (n.xyz, gap)
    SurfaceIndices* featIdsA;        // 736: (id0, id1, id2, na)
    SurfaceIndices* featIdsB;        // 744: (id3, id4, id5, nb)
    SurfacePosition* forceFeats;     // 752: dense 5xfloat4 (80B) force-active OGC features
    PxU32* forceFeatCount;           // 760: active count of forceFeats (points to featureCount + 1)
    SurfacePosition* featFlrA;       // 768: (f0, f1, f2, asfloat(forceFeatIdx))
    SurfacePosition* featFlrB;       // 776: (f3, f4, f5, seedPad)
    PxU32* featNext;                 // 784: [6 * featureCapacity]
    const AvbdGpuParticleFemVertLoad* particleFemLoads; // 792: O(1) particle-fluid load, NULL if no particles
}; // 800 bytes
}

#endif // DY_AVBD_SURFACE_TABLE_H
