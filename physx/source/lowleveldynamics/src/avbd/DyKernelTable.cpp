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

#include "avbd/DyKernelTable.h"
#include "avbd/DyAvbdPointResponse.h"
#include "avbd/DyAvbdContactMaterial.h"
#include "avbd/DyAvbdMaterialAssembly.h"
#include "avbd/DyAvbdNonlinearBlock.h"
#include "avbd/DyAvbdNonlinearGroup.h"
#include "avbd/DyAvbdLocalWork.h"
#include "avbd/DyAvbdKernelsScalar.h"
#include "avbd/DyAvbdVbd.h"
#include "avbd/DyAvbdBlockGroup.h"
#include "avbd/DyAvbdNodalShell.h"
#include "avbd/DyAvbdNodalVolume.h"
#include "avbd/DyAvbdHingeBatch.h"
#include "avbd/DyAvbdMembraneBatch.h"
#include "avbd/DyAvbdVolumeBatch.h"
#include "foundation/PxMemory.h"
#include "foundation/PxMath.h"
#include <cstdio>
#include <cstring>

#if defined(PX_AVBD_AVX256)
#include <cstdio>
#include <cstdlib>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
namespace physx { namespace Dy { void avbdContactMaterialAvx256(void*); void avbdRankOneAvx256(void*); void avbdHingeBatch8Avx256(void*); void avbdMembraneBatch8Avx256(void*); } }
#if defined(PX_AVBD_AVX2_FMA)
namespace physx { namespace Dy { void avbdContactMaterialAvx2Fma(void*); void avbdRankOneAvx2Fma(void*); void avbdHingeBatch8Avx2Fma(void*); void avbdMembraneBatch8Avx2Fma(void*); void avbdVolumeBatch8Avx2Fma(void*); } }
#endif
#elif PX_A64 && PX_NEON
#include <arm_neon.h>
#include <cstdio>
#include <cstdlib>
#endif

using namespace physx;
using namespace Dy;

PX_COMPILE_TIME_ASSERT(DEVICE_SCALAR == 0);

namespace
{
#if defined(PX_AVBD_AVX256)
bool avbdHardwareSupportsAvx256()
{
#if defined(_MSC_VER)
    int cpu[4];
    __cpuidex(cpu,1,0);
    const int avxState=(1<<27)|(1<<28);
    return (cpu[2]&avxState)==avxState && (_xgetbv(0)&6)==6;
#else
    return __builtin_cpu_supports("avx");
#endif
}
#if defined(PX_AVBD_AVX2_FMA)
bool avbdHardwareSupportsAvx2Fma()
{
#if defined(_MSC_VER)
    int cpu0[4];
    __cpuidex(cpu0,0,0);
    if(cpu0[0] < 7) return false;
    int cpu1[4], cpu7[4];
    __cpuidex(cpu1,1,0);
    __cpuidex(cpu7,7,0);
    const int avxFmaState=(1<<27)|(1<<28)|(1<<12);
    return (cpu1[2]&avxFmaState)==avxFmaState && (_xgetbv(0)&6)==6 && (cpu7[1]&(1<<5))!=0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif
#endif
void launchScalarRankOne(void* data)
{
    const auto& a=*static_cast<AvbdRankOneArgs*>(data);
    avbdAddOuter(a.matrix,a.linear,a.angular,a.scale);
}

#if PX_X64
void launchRigidRankOne(void* data)
{
    const AvbdRankOneArgs& a=*static_cast<AvbdRankOneArgs*>(data);
    const PxReal j[6]={a.linear.x,a.linear.y,a.linear.z,a.angular.x,a.angular.y,a.angular.z};
    const __m128 low=_mm_loadu_ps(j), high=_mm_loadu_ps(j+2);
    const __m128 middle=_mm_setr_ps(j[4],j[5],j[0],j[1]);
    for(PxU32 r=0;r<6;r+=2)
    {
        const __m128 even=_mm_set1_ps(a.scale*j[r]), odd=_mm_set1_ps(a.scale*j[r+1]);
        PxReal* x=a.matrix[r]; PxReal* y=a.matrix[r+1];
        _mm_storeu_ps(x,_mm_add_ps(_mm_loadu_ps(x),_mm_mul_ps(even,low)));
        const __m128 boundary=_mm_add_ps(_mm_loadu_ps(x+4),_mm_mul_ps(_mm_movelh_ps(even,odd),middle));
        _mm_storeu_ps(x+4,boundary);
        _mm_storeu_ps(y+2,_mm_add_ps(_mm_loadu_ps(y+2),_mm_mul_ps(odd,high)));
    }
}
#elif PX_A64 && PX_NEON
void launchRigidRankOne(void* data)
{
    const AvbdRankOneArgs& a=*static_cast<AvbdRankOneArgs*>(data);
    const PxReal j[6]={a.linear.x,a.linear.y,a.linear.z,a.angular.x,a.angular.y,a.angular.z};
    const float32x4_t low=vld1q_f32(j), high=vld1q_f32(j+2);
    const PxReal midVals[4]={j[4],j[5],j[0],j[1]};
    const float32x4_t middle=vld1q_f32(midVals);
    for(PxU32 r=0;r<6;r+=2)
    {
        const float32x4_t even=vdupq_n_f32(a.scale*j[r]), odd=vdupq_n_f32(a.scale*j[r+1]);
        const float32x4_t evenOdd=vcombine_f32(vget_low_f32(even),vget_low_f32(odd));
        PxReal* x=a.matrix[r]; PxReal* y=a.matrix[r+1];
        vst1q_f32(x,vaddq_f32(vld1q_f32(x),vmulq_f32(even,low)));
        vst1q_f32(x+4,vaddq_f32(vld1q_f32(x+4),vmulq_f32(evenOdd,middle)));
        vst1q_f32(y+2,vaddq_f32(vld1q_f32(y+2),vmulq_f32(odd,high)));
    }
}
#endif

void launchNodalShell(void* args)
{auto& a=*static_cast<AvbdNodalShellArgs*>(args);*a.output=avbdSampleNodalShell(*a.rest,a.positions,a.mu,a.lambda,a.bending,a.corner,a.weights,a.work,a.startMetric,a.viscosity);}
void launchNodalHingeBatch(void* args)
{AvbdHingeBatchKernel<AvbdNodalReal>::sample(*static_cast<AvbdHingeBatchArgs*>(args));}
void launchMembraneBatch(void* args)
{AvbdMembraneBatchKernel<AvbdNodalReal>::sample(*static_cast<AvbdMembraneBatchArgs*>(args));}
void launchNodalHingeBatch8(void* args)
{AvbdHingeBatch8Kernel<AvbdNodalReal>::sample(*static_cast<AvbdHingeBatch8Args*>(args));}
void launchMembraneBatch8(void* args)
{AvbdMembraneBatch8Kernel<AvbdNodalReal>::sample(*static_cast<AvbdMembraneBatch8Args*>(args));}
void launchVolumeBatch8(void* args)
{AvbdVolumeBatch8Kernel<AvbdNodalReal>::sample(*static_cast<AvbdVolumeBatch8Args*>(args));}
void launchNodalSolve3(void* args)
{
    auto& a=*static_cast<AvbdNodalSolveArgs*>(args);
    a.solved=a.cross?avbdSolveNodalPair(*a.metric,*a.cross,*a.otherMetric,*a.gradient,*a.otherGradient,*a.step,*a.otherStep,a.range):
        avbdSolveNodal3(*a.metric,*a.gradient,*a.step,a.range);
}
void launchMembranePrimal(void* args)
{
    auto& a=*static_cast<AvbdMembranePrimalArgs*>(args);
    a.solved=avbdMembraneTrialForce(a.rest,a.position,a.mobility,a.previous,a.mu,a.lambda,a.force);
}
void launchNodalVolume(void* args)
{auto& a=*static_cast<AvbdNodalVolumeArgs*>(args);*a.output=avbdSampleNodalVolume(*a.rest,a.positions,a.mu,a.lambda,a.corner,a.weights,a.startMetric,a.viscosity,a.work);}
void launchNonlinearBlock(void* args)
{static_cast<AvbdNonlinearBlockArgs*>(args)->block->solve();}
void launchLocalNonlinearGroup(void* args)
{
    auto& a=*static_cast<AvbdLocalNonlinearGroupArgs*>(args);
    if(a.loop)
        a.solved=!a.loop->isFailed() && (a.reverse?a.loop->backColumn(a.pivot):a.loop->factorColumn(a.pivot));
    else a.group->solve();
}
void launchNonlinearGroup(void* args)
{static_cast<AvbdNonlinearGroupArgs*>(args)->group->solve();}
void launchLocalReduction(void* args)
{auto& a=*static_cast<AvbdLocalReductionArgs*>(args);a.result->merge(*a.a,*a.b,a.trial);}
void launchNpDomain(void* args)
{
    AvbdNpDomainArgs& a=*static_cast<AvbdNpDomainArgs*>(args);
    if(a.query){*a.query=avbdNpCompleteQuery(*a.domain,a.start,a.end);*a.accepted=a.query->accepted;}
    else *a.accepted=avbdNpDomainPath(*a.domain,a.start,a.end);
}

void launchRigidGroup(void* args)
{
    AvbdGroupSolveArgs* a=static_cast<AvbdGroupSolveArgs*>(args);
    *a->solved=avbdSolveBlockGroup(*a);
}

void launchPointResponse(void* args)
{
    auto& job = *static_cast<AvbdPointResponseArgs*>(args);
    job.solved = job.patch->evaluate(job.jacobian, job.response, job.directions);
}

void launchLdlt6(void* args)
{
	AvbdLdlt6Args* a = static_cast<AvbdLdlt6Args*>(args);
	*a->ok = avbdKernelLdlt6(a->A, a->b, a->x);
}

void launchLdlt3(void* args)
{
	AvbdLdlt3Args* a = static_cast<AvbdLdlt3Args*>(args);
	*a->ok = avbdKernelLdlt3(*a->A, *a->b, *a->x);
}
void launchTriangleDomain(void* args)
{
	AvbdTriangleDomainArgs* a=static_cast<AvbdTriangleDomainArgs*>(args);
	avbdTriangleDomainPlanes(*a->geometry,a->points,a->scales,a->weights,a->planes);
}
void launchContactFrame(void* args)
{
 AvbdContactFrameArgs* a=static_cast<AvbdContactFrameArgs*>(args);
 *a->evaluation=avbdEvaluateContactFrame(*a->geometry,a->points,a->offset);
}
void launchTriangleDomainScreen(void* args)
{
 AvbdTriangleDomainScreenArgs* a=static_cast<AvbdTriangleDomainScreenArgs*>(args);
 *a->separated=avbdTriangleDomainSeparated(*a->geometry,a->projections,a->weights,*a->delta,
  a->refs,a->countA,a->count,a->absoluteWeights,a->inputIntervals);
}
} // namespace

KernelTable KernelTable::makeAvbdCpuScalar()
{
	KernelTable t;
	PxMemZero(&t, sizeof(t));
	t.device = DEVICE_SCALAR;
    t.bound[AVBD_NODAL_SHELL]=&launchNodalShell;
    t.bound[AVBD_NODAL_HINGE_BATCH]=&launchNodalHingeBatch;
    t.bound[AVBD_MEMBRANE_BATCH]=&launchMembraneBatch;
    t.bound[AVBD_NODAL_HINGE_BATCH8]=&launchNodalHingeBatch8;
    t.bound[AVBD_MEMBRANE_BATCH8]=&launchMembraneBatch8;
    t.bound[AVBD_NODAL_VOLUME_BATCH8]=&launchVolumeBatch8;
    t.bound[AVBD_CONTACT_MATERIAL_BATCH]=&avbdContactMaterialBatchImpl<contactMaterial::ScalarSpatial>;
    t.bound[AVBD_RIGID_RANK_ONE]=&launchScalarRankOne;
    t.bound[AVBD_MEMBRANE_PRIMAL]=&launchMembranePrimal;
    t.bound[AVBD_NODAL_VOLUME]=&launchNodalVolume;
    t.bound[AVBD_NODAL_SOLVE3]=&launchNodalSolve3;
    t.bound[AVBD_NONLINEAR_BLOCK]=&launchNonlinearBlock;
    t.bound[AVBD_NONLINEAR_GROUP]=&launchNonlinearGroup;
    t.bound[AVBD_LOCAL_NONLINEAR_GROUP]=&launchLocalNonlinearGroup;
    t.bound[AVBD_LOCAL_REDUCTION]=&launchLocalReduction;
	t.bound[AVBD_NP_DOMAIN]=&launchNpDomain;
	t.bound[AVBD_RIGID_GROUP]=&launchRigidGroup;
	t.bound[AVBD_LDLT6] = &launchLdlt6;
    t.bound[AVBD_POINT_RESPONSE] = &launchPointResponse;
	t.bound[AVBD_LDLT3] = &launchLdlt3;
	t.bound[AVBD_TRIANGLE_DOMAIN] = &launchTriangleDomain;
	t.bound[AVBD_CONTACT_FRAME] = &launchContactFrame;
	t.bound[AVBD_TRIANGLE_DOMAIN_SCREEN] = &launchTriangleDomainScreen;
	return t;
}

KernelTable KernelTable::makeAvbdCpu(PxAvbdCpuIsaMode::Enum isaMode, bool logMaterialStats)
{
    KernelTable t=makeAvbdCpuScalar();
    if(isaMode==PxAvbdCpuIsaMode::eSCALAR)
    {
        if(logMaterialStats)
            std::fprintf(stderr,"[AVBD_CPU_KERNELS] rigidRankOne=scalar contactMaterial=scalar\n");
        return t;
    }
#if PX_X64
    t.device=DEVICE_SSE2;
    t.bound[AVBD_CONTACT_MATERIAL_BATCH]=&avbdContactMaterialBatch;
    t.bound[AVBD_RIGID_RANK_ONE]=&launchRigidRankOne;
#if defined(PX_AVBD_AVX256)
    const bool allowAvx256 = (isaMode == PxAvbdCpuIsaMode::eAUTO || isaMode == PxAvbdCpuIsaMode::eAVX256 || isaMode == PxAvbdCpuIsaMode::eAVX2_FMA);
    const bool allowAvx2Fma = (isaMode == PxAvbdCpuIsaMode::eAUTO || isaMode == PxAvbdCpuIsaMode::eAVX2_FMA);
#if defined(PX_AVBD_AVX2_FMA)
    const bool avx2Fma = allowAvx2Fma && avbdHardwareSupportsAvx2Fma();
#else
    const bool avx2Fma = false;
#endif
    const bool wide = avx2Fma || (allowAvx256 && avbdHardwareSupportsAvx256());
    if(logMaterialStats)
    {
        const char* isa = avx2Fma ? "avx2_fma" : (wide ? "avx256" : "sse2");
        std::fprintf(stderr,"[AVBD_CPU_KERNELS] rigidRankOne=%s contactMaterial=%s\n",isa,isa);
    }
#if defined(PX_AVBD_AVX2_FMA)
    if(avx2Fma)
    {
        t.device=DEVICE_AVX2_FMA;
        t.bound[AVBD_CONTACT_MATERIAL_BATCH]=&avbdContactMaterialAvx2Fma;
        t.bound[AVBD_RIGID_RANK_ONE]=&avbdRankOneAvx2Fma;
        t.bound[AVBD_NODAL_HINGE_BATCH8]=&avbdHingeBatch8Avx2Fma;
        t.bound[AVBD_MEMBRANE_BATCH8]=&avbdMembraneBatch8Avx2Fma;
        t.bound[AVBD_NODAL_VOLUME_BATCH8]=&avbdVolumeBatch8Avx2Fma;
    }
    else
#endif
    if(wide)
    {
        t.device=DEVICE_AVX256;
        t.bound[AVBD_CONTACT_MATERIAL_BATCH]=&avbdContactMaterialAvx256;
        t.bound[AVBD_RIGID_RANK_ONE]=&avbdRankOneAvx256;
        t.bound[AVBD_NODAL_HINGE_BATCH8]=&avbdHingeBatch8Avx256;
        t.bound[AVBD_MEMBRANE_BATCH8]=&avbdMembraneBatch8Avx256;
    }
#endif
#elif PX_A64 && PX_NEON
    const bool useNeon = (isaMode != PxAvbdCpuIsaMode::eSCALAR);
    if(logMaterialStats)
        std::fprintf(stderr,"[AVBD_CPU_KERNELS] rigidRankOne=%s contactMaterial=%s\n",
            useNeon?"neon":"scalar",useNeon?"neon":"scalar");
    if(useNeon)
    {
        t.device=DEVICE_NEON;
        t.bound[AVBD_CONTACT_MATERIAL_BATCH]=&avbdContactMaterialBatch;
        t.bound[AVBD_RIGID_RANK_ONE]=&launchRigidRankOne;
    }
#endif
    return t;
}

KernelTable KernelTable::makeAvbdCpu()
{
    PxAvbdCpuIsaMode::Enum mode = PxAvbdCpuIsaMode::eAUTO;
    bool logStats = false;
#if defined(PX_AVBD_TEST_FIXTURES)
    if(const char* cap = std::getenv("PHYSX_AVBD_CPU_ISA"))
    {
        if(std::strcmp(cap,"scalar")==0) mode = PxAvbdCpuIsaMode::eSCALAR;
        else if(std::strcmp(cap,"sse2")==0) mode = PxAvbdCpuIsaMode::eSSE2;
        else if(std::strcmp(cap,"avx")==0 || std::strcmp(cap,"avx256")==0) mode = PxAvbdCpuIsaMode::eAVX256;
        else if(std::strcmp(cap,"avx2")==0 || std::strcmp(cap,"avx2_fma")==0 || std::strcmp(cap,"native")==0) mode = PxAvbdCpuIsaMode::eAVX2_FMA;
    }
    logStats = (std::getenv("PHYSX_AVBD_MATERIAL_STATS") != NULL);
#endif
    return makeAvbdCpu(mode, logStats);
}

bool Dy::avbdCpuSupportsAvx2Fma()
{
#if defined(PX_AVBD_AVX256) && defined(PX_AVBD_AVX2_FMA)
    static const bool supported = avbdHardwareSupportsAvx2Fma();
    return supported;
#else
    return false;
#endif
}

bool Dy::avbdKernelLdltSelfCheck()
{
	PxReal A[6][6];
	PxReal b[6];
	PxReal x[6];
	for(PxU32 i = 0; i < 6; ++i)
	{
		b[i] = PxReal(i + 1);
		x[i] = 0.0f;
		for(PxU32 j = 0; j < 6; ++j)
			A[i][j] = (i == j) ? 1.0f : 0.0f;
	}
	if(!avbdKernelLdlt6(A, b, x))
		return false;
	for(PxU32 i = 0; i < 6; ++i)
	{
		if(PxAbs(x[i] - b[i]) > 1.0e-4f)
			return false;
	}

	const PxMat33 A3 = PxMat33::createDiagonal(PxVec3(2.0f, 3.0f, 4.0f));
	const PxVec3 b3(2.0f, 6.0f, 12.0f);
	PxVec3 x3(0.0f);
	if(!avbdKernelLdlt3(A3, b3, x3))
		return false;
	return PxAbs(x3.x - 1.0f) < 1.0e-4f && PxAbs(x3.y - 2.0f) < 1.0e-4f &&
		PxAbs(x3.z - 3.0f) < 1.0e-4f;
}
