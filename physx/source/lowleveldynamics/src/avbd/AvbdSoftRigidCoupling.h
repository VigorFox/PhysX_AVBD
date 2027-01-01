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

#ifndef DY_AVBD_SOFT_RIGID_COUPLING_H
#define DY_AVBD_SOFT_RIGID_COUPLING_H

#include "foundation/PxSimpleTypes.h"
#include "foundation/PxVec3.h"

namespace physx
{
enum AvbdCouplingRowFlag
{
	eAVBD_COUPLE_ACTIVE = 1u << 0,
	eAVBD_COUPLE_CONTACT = 1u << 1,
	eAVBD_COUPLE_IS_VOLUME = 1u << 2,
	eAVBD_COUPLE_DYNAMIC_RB = 1u << 3,
	eAVBD_COUPLE_BURIED = 1u << 4,
	eAVBD_COUPLE_CLOSING = 1u << 5
};

// Unified GPU soft-rigid coupling row (unilateral Coulomb contact or 3D bilateral attachment)
// shared between Surface (cloth), Volume (softbody), Rigid, Joint, and RC Articulation solvers.
PX_ALIGN_PREFIX(16)
struct AvbdGpuCouplingRow
{
	PxVec3 normal;          // Live world contact normal (from rigid into FEM)
	PxReal gap;             // Initial signed gap at start-of-step (n.w - restOffset)
	PxVec3 localNormal;     // Contact normal in rigid startPose local frame
	PxReal friction;        // Combined dynamic friction (contact only)
	PxVec3 localAnchor;     // Contact/attach anchor in rigid local frame (or world pos if body == 0)
	PxReal rho;             // Current augmented-Lagrangian penalty stiffness
	PxVec3 startAnchor;     // Start-of-step rigid anchor in world frame
	PxU32 body;             // Solver rigid/RC body index (0 = static world)
	PxVec3 dual;            // Lagrange multiplier (dE/d(delta) or dE/d(err))
	PxU32 flags;            // AvbdCouplingRowFlag bitmask
	PxVec3 femPoint;        // Live evaluated FEM world point (synced before rigid primal)
	PxU32 actorSlot;        // Actor slot index in PxgFEMCloth or PxgSoftBody buffer
	PxVec3 femStartPoint;   // Start-of-step FEM world point
	PxU32 arity;            // 1..4 FEM vertices
	PxU32 nodes[4];         // FEM vertex indices
	PxReal weights[4];      // Barycentric weights
	PxU32 next[4];          // Intrusive per-FEM-vertex linked list (rowIdx * 4 + corner)
	PxReal rigidMobility;   // Rigid inverse effective mass
	PxReal femMobility;     // FEM inverse effective mass sum_k w_k^2 * invMass_k
	PxU32 srcRowIdx;        // Optional source row index (e.g. SurfaceRigidRow / SurfaceAttachRow)
	PxReal rhoT;            // Independent tangential AL penalty (grows only when sticking)
}
PX_ALIGN_SUFFIX(16);

enum AvbdFemAttachFlag
{
	eAVBD_FEM_ATT_ACTIVE = 1u << 0,
	eAVBD_FEM_ATT_VOL0 = 1u << 1,
	eAVBD_FEM_ATT_VOL1 = 1u << 2,
	eAVBD_FEM_ATT_CONTACT = 1u << 3,
	eAVBD_FEM_ATT_SELF = 1u << 4
};

// Unified GPU FEM-FEM bilateral attachment or unilateral Coulomb contact row
// (cloth-cloth, volume-volume, cloth-volume). For unilateral contacts, normal
// points from endpoint 1 into endpoint 0 so delta = (p0 - p0Start) - (p1 - p1Start)
// increases gap = row.gap + delta.dot(normal).
PX_ALIGN_PREFIX(16)
struct AvbdGpuFemAttachRow
{
	PxVec3 dual;
	PxReal rho;
	PxVec3 p0;
	PxU32 actor0;
	PxVec3 p1;
	PxU32 actor1;
	PxVec3 normal;
	PxReal gap;
	PxVec3 p0Start;
	PxReal friction;
	PxVec3 p1Start;
	PxReal rhoT;            // Independent tangential AL penalty (grows only when sticking)
	PxU32 nodes0[4];
	PxReal weights0[4];
	PxU32 nodes1[4];
	PxReal weights1[4];
	PxU32 next0[4];         // Intrusive list on endpoint 0 vertices (rowIdx * 8 + corner)
	PxU32 next1[4];         // Intrusive list on endpoint 1 vertices (rowIdx * 8 + 4 + corner)
	PxU32 arity0;
	PxU32 arity1;
	PxU32 flags;
	PxReal invW;
}
PX_ALIGN_SUFFIX(16);

struct AvbdCouplingCounters
{
	PxU32 numRows;
	PxU32 numDynamicRows;
	PxU32 numFemAttachRows;
	PxU32 overflow;
};

// Aggregated O(1) per-FEM-vertex particle-fluid contact gradient, symmetric 3x3 PSD Hessian,
// and reference linearization position (48 bytes, 16-byte aligned).
PX_ALIGN_PREFIX(16)
struct AvbdGpuParticleFemVertLoad
{
	PxReal gx, gy, gz;
	PxReal h00, h01, h02;
	PxReal h11, h12, h22;
	PxReal refX, refY, refZ;
}
PX_ALIGN_SUFFIX(16);
}

#endif // DY_AVBD_SOFT_RIGID_COUPLING_H
