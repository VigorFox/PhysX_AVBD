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

#ifndef DY_KERNEL_TABLE_H
#define DY_KERNEL_TABLE_H

// KernelId x DeviceKind table (outline section 4). Hot path is launch(id, args)
// with the device pointer bound at context construct - no if(gpu)/if(avx2).
// The CPU table selects the rigid assembly and contact material SIMD width once.

#include "foundation/PxAssert.h"
#include "foundation/PxMat33.h"
#include "foundation/PxSimpleTypes.h"
#include "foundation/PxVec3.h"
#include "PxSceneDesc.h"
#include "avbd/DyAvbdContactGeometry.h"
#include "avbd/DyAvbdNpDomain.h"

namespace physx
{
namespace Dy
{

enum KernelId
{
	// 3xx AVBD (outline section 4.2). Dense indices; comments keep the stable names.
	AVBD_ASSEMBLE_INERTIA = 0,	// 3xx
	AVBD_ASSEMBLE_CONTACT,		// 3xx
	AVBD_ASSEMBLE_JOINT,		// 3xx
	AVBD_LDLT6,					// 3xx - bound this slice
	AVBD_LDLT3,					// 3xx - bound this slice
	AVBD_DUAL_CONTACT,			// 3xx
	AVBD_DUAL_EQUALITY,			// 3xx


	AVBD_POSE_INTEGRATE,		// 3xx
	// 0xx Host
	WRITEBACK_BODY,
	SLEEP_MARK,
	AVBD_TRIANGLE_DOMAIN,
	AVBD_CONTACT_FRAME,
	AVBD_TRIANGLE_DOMAIN_SCREEN,
    AVBD_RIGID_GROUP,
    AVBD_NP_DOMAIN,
	AVBD_NONLINEAR_BLOCK,
	AVBD_NONLINEAR_GROUP,
	AVBD_LOCAL_NONLINEAR_GROUP,
	AVBD_LOCAL_REDUCTION,
	AVBD_NODAL_SHELL,
	AVBD_NODAL_VOLUME,
	AVBD_NODAL_SOLVE3,
    AVBD_MEMBRANE_PRIMAL,
    AVBD_NODAL_HINGE_BATCH,
    AVBD_MEMBRANE_BATCH,
    AVBD_CONTACT_MATERIAL_BATCH,
    AVBD_RIGID_RANK_ONE,
    AVBD_POINT_RESPONSE,
    AVBD_NODAL_HINGE_BATCH8,
    AVBD_MEMBRANE_BATCH8,
    AVBD_NODAL_VOLUME_BATCH8,
	KERNEL_ID_COUNT
};

enum DeviceKind
{
	DEVICE_SCALAR = 0,
	DEVICE_SSE2,
	DEVICE_AVX2_FMA,
	DEVICE_CUDA,
    DEVICE_AVX256,
	DEVICE_NEON,
	DEVICE_KIND_COUNT
};

typedef void (*KernelFn)(void*);

struct AvbdNonlinearBlock;
struct AvbdNonlinearBlockArgs {AvbdNonlinearBlock* block;};
struct AvbdLocalPartial;
struct AvbdLocalReductionArgs {const AvbdLocalPartial* a;const AvbdLocalPartial* b;AvbdLocalPartial* result;bool trial;};

struct AvbdPointPatch;
struct AvbdPointResponseArgs
{
    const AvbdPointPatch* patch;
    PxReal jacobian[3][6], response[3];
    PxU32 directions;
    bool solved;
};

struct AvbdLdlt6Args
{
	PxReal (*A)[6];
	const PxReal* b;
	PxReal* x;
	bool* ok;
};

struct AvbdLdlt3Args
{
	const PxMat33* A;
	const PxVec3* b;
	PxVec3* x;
	bool* ok;
};

struct AvbdTriangleDomainArgs
{
	const AvbdTriangleDomainGeometry* geometry;
	const PxVec3d* points;
	const PxVec3d* scales;
	const double* weights;
	AvbdOgcProjectionPlane* planes;
};

struct AvbdContactFrameArgs
{
 const AvbdContactFrameGeometry* geometry;
 const PxVec3d* points;
 double offset;
 AvbdContactFrameEvaluation* evaluation;
};

struct AvbdTriangleDomainScreenArgs
{
 const AvbdTriangleDomainGeometry* geometry;
 const AvbdTrianglePointProjection* projections;
 const double* weights;
 const PxVec3d* delta;
 bool* separated;
 const AvbdTriangleProjectionRef* refs=NULL;
 PxU32 countA=3,count=6;
 const double* absoluteWeights=NULL;
 bool inputIntervals=false;
};

struct AvbdRankOneArgs
{
    PxReal (*matrix)[6];
    const PxVec3& linear;
    const PxVec3& angular;
    PxReal scale;
};

struct KernelTable
{
	KernelFn bound[KERNEL_ID_COUNT];
	DeviceKind device;

	PX_FORCE_INLINE void launch(KernelId id, void* args) const
	{
		PX_ASSERT(PxU32(id) < KERNEL_ID_COUNT);
		PX_ASSERT(bound[id]);
		bound[id](args);
	}

	PX_FORCE_INLINE bool isBound(KernelId id) const
	{
		return bound[id] != 0;
	}

	static KernelTable makeAvbdCpu(PxAvbdCpuIsaMode::Enum isaMode, bool logMaterialStats = false);
	static KernelTable makeAvbdCpu();
	static KernelTable makeAvbdCpuScalar();
};

bool avbdKernelLdltSelfCheck();
bool avbdCpuSupportsAvx2Fma();

} // namespace Dy
} // namespace physx

#endif
