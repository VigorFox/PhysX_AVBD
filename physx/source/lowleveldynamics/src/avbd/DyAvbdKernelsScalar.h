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

#ifndef DY_AVBD_KERNELS_SCALAR_H
#define DY_AVBD_KERNELS_SCALAR_H

// Scalar reference for AVBD KernelId AVBD_LDLT6 / AVBD_LDLT3 (outline 4.2).
// SIMD / CUDA bind the same KernelId; do not fork this math.

#include "foundation/PxMat33.h"
#include "foundation/PxMath.h"
#include "foundation/PxVec3.h"

namespace physx
{
namespace Dy
{

// Restrict the quadratic to the public world-axis motion subspace BEFORE
// solving. Projecting an unconstrained solution changes the free equations.
PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdKernelRestrict6(PxReal H[6][6],PxReal g[6],PxU32 locked)
{
    for(PxU32 d=0;d<6;++d) if(locked&(1u<<d))
    {
        for(PxU32 j=0;j<6;++j) H[d][j]=H[j][d]=0;
        H[d][d]=1;g[d]=0;
    }
}

static constexpr PxReal AVBD_REG = 1.0e-6f;
static constexpr PxReal AVBD_KERNEL_LDLT_REG = 1.0e-6f;

PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdKernelFactor6(const PxReal A[6][6], PxReal L[6][6])
{
	for(PxU32 i = 0; i < 6; ++i)
		for(PxU32 j = 0; j < 6; ++j)
			L[i][j] = 0.0f;
	for(PxU32 i = 0; i < 6; ++i)
	{
		for(PxU32 j = i; j < 6; ++j)
		{
			PxReal sum = A[i][j];
			for(PxU32 k = 0; k < i; ++k)
				sum -= L[i][k] * L[j][k];
			if(i == j)
			{
				if(sum <= AVBD_KERNEL_LDLT_REG)
					sum = AVBD_KERNEL_LDLT_REG;
				L[i][i] = PxSqrt(sum);
			}
			else
				L[j][i] = sum / L[i][i];
		}
	}
}

PX_CUDA_CALLABLE PX_FORCE_INLINE bool avbdKernelBacksolve6(const PxReal L[6][6], const PxReal b[6], PxReal x[6])
{
	PxReal y[6];
	for(PxU32 i = 0; i < 6; ++i)
	{
		PxReal sum = b[i];
		for(PxU32 k = 0; k < i; ++k)
			sum -= L[i][k] * y[k];
		y[i] = sum / L[i][i];
	}
	for(PxI32 i = 5; i >= 0; --i)
	{
		PxReal sum = y[PxU32(i)];
		for(PxU32 k = PxU32(i) + 1; k < 6; ++k)
			sum -= L[k][PxU32(i)] * x[k];
		x[PxU32(i)] = sum / L[PxU32(i)][PxU32(i)];
	}
	for(PxU32 i = 0; i < 6; ++i)
	{
		if(!PxIsFinite(x[i]))
			return false;
	}
	return true;
}

PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdAddOuterUpper6(
	PxReal H[6][6], const PxVec3& lin, const PxVec3& ang, PxReal scale)
{
	if(scale == 0.0f)
		return;
	const PxReal j0 = lin.x, j1 = lin.y, j2 = lin.z;
	const PxReal j3 = ang.x, j4 = ang.y, j5 = ang.z;
	const PxReal s0 = scale * j0;
	H[0][0] += s0 * j0; H[0][1] += s0 * j1; H[0][2] += s0 * j2;
	H[0][3] += s0 * j3; H[0][4] += s0 * j4; H[0][5] += s0 * j5;
	const PxReal s1 = scale * j1;
	H[1][1] += s1 * j1; H[1][2] += s1 * j2;
	H[1][3] += s1 * j3; H[1][4] += s1 * j4; H[1][5] += s1 * j5;
	const PxReal s2 = scale * j2;
	H[2][2] += s2 * j2; H[2][3] += s2 * j3; H[2][4] += s2 * j4; H[2][5] += s2 * j5;
	const PxReal s3 = scale * j3;
	H[3][3] += s3 * j3; H[3][4] += s3 * j4; H[3][5] += s3 * j5;
	const PxReal s4 = scale * j4;
	H[4][4] += s4 * j4; H[4][5] += s4 * j5;
	H[5][5] += (scale * j5) * j5;
}

PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdSymmetrizeUpper6(PxReal H[6][6])
{
	H[1][0] = H[0][1];
	H[2][0] = H[0][2]; H[2][1] = H[1][2];
	H[3][0] = H[0][3]; H[3][1] = H[1][3]; H[3][2] = H[2][3];
	H[4][0] = H[0][4]; H[4][1] = H[1][4]; H[4][2] = H[2][4]; H[4][3] = H[3][4];
	H[5][0] = H[0][5]; H[5][1] = H[1][5]; H[5][2] = H[2][5]; H[5][3] = H[3][5]; H[5][4] = H[4][5];
}

PX_CUDA_CALLABLE PX_FORCE_INLINE void avbdKernelRestrictUpper6(PxReal H[6][6], PxReal g[6], PxU32 locked)
{
	if(!locked)
		return;
	for(PxU32 d = 0; d < 6; ++d)
	{
		if(locked & (1u << d))
		{
			for(PxU32 j = 0; j < d; ++j) H[j][d] = 0.0f;
			for(PxU32 j = d + 1; j < 6; ++j) H[d][j] = 0.0f;
			H[d][d] = 1.0f;
			g[d] = 0.0f;
		}
	}
}

PX_CUDA_CALLABLE PX_FORCE_INLINE bool avbdKernelLdlt6Upper(const PxReal A[6][6], const PxReal b[6], PxReal x[6])
{
	// Zero-sqrt LDL^T factorization on the upper triangle of symmetric SPD A.
	PxReal L[6][6];
	PxReal d[6];
	PxReal invD[6];
	PxReal ld[6];
	for(PxU32 i = 0; i < 6; ++i)
	{
		PxReal diag = A[i][i];
		for(PxU32 k = 0; k < i; ++k)
		{
			const PxReal lik = L[i][k];
			const PxReal ldk = lik * d[k];
			ld[k] = ldk;
			diag -= lik * ldk;
		}
		if(diag <= AVBD_KERNEL_LDLT_REG)
			diag = AVBD_KERNEL_LDLT_REG;
		d[i] = diag;
		const PxReal invDi = 1.0f / diag;
		invD[i] = invDi;
		for(PxU32 j = i + 1; j < 6; ++j)
		{
			PxReal sum = A[i][j];
			for(PxU32 k = 0; k < i; ++k)
				sum -= L[j][k] * ld[k];
			L[j][i] = sum * invDi;
		}
	}
	PxReal y[6];
	for(PxU32 i = 0; i < 6; ++i)
	{
		PxReal sum = b[i];
		for(PxU32 k = 0; k < i; ++k)
			sum -= L[i][k] * y[k];
		y[i] = sum;
	}
	for(PxI32 i = 5; i >= 0; --i)
	{
		PxReal sum = y[PxU32(i)] * invD[PxU32(i)];
		for(PxU32 k = PxU32(i) + 1; k < 6; ++k)
			sum -= L[k][PxU32(i)] * x[k];
		x[PxU32(i)] = sum;
	}
	return PxIsFinite(x[0]) && PxIsFinite(x[1]) && PxIsFinite(x[2]) &&
		PxIsFinite(x[3]) && PxIsFinite(x[4]) && PxIsFinite(x[5]);
}

PX_CUDA_CALLABLE PX_FORCE_INLINE bool avbdKernelLdlt6(PxReal A[6][6], const PxReal b[6], PxReal x[6])
{
	return avbdKernelLdlt6Upper(A, b, x);
}

PX_FORCE_INLINE bool avbdKernelLdlt3(const PxMat33& Ain, const PxVec3& bin, PxVec3& x,
	PxMat33* effectiveMetric = NULL)
{
	const PxReal reg = AVBD_KERNEL_LDLT_REG;
	PxReal A[3][3] = {
		{ Ain.column0.x + reg, Ain.column1.x, Ain.column2.x },
		{ Ain.column0.y, Ain.column1.y + reg, Ain.column2.y },
		{ Ain.column0.z, Ain.column1.z, Ain.column2.z + reg }
	};
	PxReal L[3][3] = {};
	for(PxU32 i = 0; i < 3; ++i)
	{
		for(PxU32 j = i; j < 3; ++j)
		{
			PxReal sum = A[i][j];
			for(PxU32 k = 0; k < i; ++k)
				sum -= L[i][k] * L[j][k];
			if(i == j)
			{
				if(sum <= reg)
					sum = reg;
				L[i][i] = PxSqrt(sum);
			}
			else
				L[j][i] = sum / L[i][i];
		}
	}
	if(effectiveMetric)
		for(PxU32 i=0;i<3;++i)
			for(PxU32 j=0;j<3;++j)
			{
				PxReal entry=0.0f;
				for(PxU32 k=0;k<3;++k) entry+=L[i][k]*L[j][k];
				(*effectiveMetric)(i,j)=entry;
			}
	PxReal y[3];
	const PxReal b[3] = { bin.x, bin.y, bin.z };
	for(PxU32 i = 0; i < 3; ++i)
	{
		PxReal sum = b[i];
		for(PxU32 k = 0; k < i; ++k)
			sum -= L[i][k] * y[k];
		y[i] = sum / L[i][i];
	}
	PxReal xv[3];
	for(PxI32 i = 2; i >= 0; --i)
	{
		PxReal sum = y[PxU32(i)];
		for(PxU32 k = PxU32(i) + 1; k < 3; ++k)
			sum -= L[k][PxU32(i)] * xv[k];
		xv[PxU32(i)] = sum / L[PxU32(i)][PxU32(i)];
	}
	x = PxVec3(xv[0], xv[1], xv[2]);
	return PxIsFinite(x.x) && PxIsFinite(x.y) && PxIsFinite(x.z);
}

} // namespace Dy
} // namespace physx

#endif
