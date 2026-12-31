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

#ifndef DY_AVBD_VOLUME_BATCH_H
#define DY_AVBD_VOLUME_BATCH_H

#include "avbd/DyAvbdMembraneBatch.h"
#include "avbd/DyAvbdNodalVolume.h"

namespace physx
{
namespace Dy
{

struct AvbdVolumeBatch8Args
{
	enum { Width = 8 };
	const AvbdNodalVolumeRest* rest[Width];
	const AvbdNodalMat33* startMetric[Width];
	PxReal px[4][Width], py[4][Width], pz[4][Width];
	PxReal mu[Width], lambda[Width], viscosity[Width];
	PxU32 corner[Width], count;
	bool hasViscosity;
	AvbdMembraneContribution output;
};

template<class T> struct AvbdVolumeBatch8Kernel
{
	static void sample(AvbdVolumeBatch8Args& a)
	{
		auto& o = a.output;
		o.clear();
		for(PxU32 i = 0; i < a.count; ++i)
		{
			if(a.corner[i] >= 4u)
			{
				o.valid = false;
				return;
			}
			const AvbdNodalVec3 pos[4] = {
				AvbdNodalVec3(a.px[0][i], a.py[0][i], a.pz[0][i]),
				AvbdNodalVec3(a.px[1][i], a.py[1][i], a.pz[1][i]),
				AvbdNodalVec3(a.px[2][i], a.py[2][i], a.pz[2][i]),
				AvbdNodalVec3(a.px[3][i], a.py[3][i], a.pz[3][i])
			};
			AvbdNodalWorkT<AvbdNodalReal> work;
			const auto row = avbdSampleNodalVolume(*a.rest[i], pos, AvbdNodalReal(a.mu[i]),
				AvbdNodalReal(a.lambda[i]), a.corner[i], static_cast<const AvbdNodalReal*>(NULL),
				a.startMetric[i], AvbdNodalReal(a.viscosity[i]), &work);
			o.valid = o.valid && row.valid;
			o.energy += row.energy;
			o.gradient += row.gradient;
			o.metric += row.metric + AvbdNodalMat33(PxIdentity) * PxMax(AvbdNodalReal(0), work.geometric);
			o.polynomialMetric += row.metric + AvbdNodalMat33(PxIdentity) * work.geometric;
			o.cubic += work.cubic;
			o.quartic += work.quartic;
		}
	}
};

} // namespace Dy
} // namespace physx

#endif
