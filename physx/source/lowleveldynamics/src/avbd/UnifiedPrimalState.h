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

#ifndef DY_AVBD_UNIFIED_PRIMAL_STATE_H
#define DY_AVBD_UNIFIED_PRIMAL_STATE_H

#include "UnifiedPrimalFlow.h"
#include "WideWorkView.h"
#include "task/PxTask.h"

namespace physx
{
namespace Dy
{

template <class W, class R>
struct UnifiedScopeSource
{
	const UnifiedPrimalShape& shape;
	W writesFn;
	R rowsFn;

	size_t size() const { return shape.scopes.size(); }
	PxU32 color(PxU32 s) const { return shape.scopes[s].color; }

	template <class F>
	void writes(PxU32 s, const F& emit) const { writesFn(s, emit); }

	template <class F>
	void rows(PxU32 s, const F& emit) const { rowsFn(s, emit); }
};

template <class W, class R>
UnifiedScopeSource<W, R> unifiedSource(const UnifiedPrimalShape& shape, W w, R r)
{
	const UnifiedScopeSource<W, R> out = { shape, w, r };
	return out;
}

struct AvbdUnifiedPrimal : PxUserAllocated
{
	PX_NOCOPY(AvbdUnifiedPrimal)
public:
	AvbdUnifiedPrimal() {}

	UnifiedScopePlan compiler;
	UnifiedScopePlan::Graph forward;
	UnifiedScopePlan::Graph reverse;
	UnifiedPrimalShape shape;
	UnifiedPrimalFlow flow;
	AvbdLocalWork work;
	PrimalArray<PxU32> rootForScope;
	PrimalArray<PxU32> firstTile;
	PxArray<PxBaseTask*> lanes;
	PxU64 compileTicks = 0;
	PxU64 started = 0;
	bool available = false;
	bool active = false;

	~AvbdUnifiedPrimal()
	{
		for(PxU32 i = 0; i < lanes.size(); ++i)
			PX_DELETE(lanes[i]);
	}
};

} // namespace Dy
} // namespace physx

#endif
