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

#ifndef DY_AVBD_WIDE_WORK_VIEW_H
#define DY_AVBD_WIDE_WORK_VIEW_H

#include "DyAvbdLocalWork.h"

namespace physx
{
namespace Dy
{

// Borrowed slices of the ORIGINAL numerical buffers; no copy or extra owner.
struct AvbdLocalWorkView
{
	AvbdLocalWork::Phase phase;
	PxU32 level;
	const AvbdLocalWork::Root& root;
	AvbdLocalBlockState* states;
	AvbdLocalPartial* partials;
	AvbdNodalAssembly* nodal;
	AvbdNodalEnergy* nodalEnergy;
	AvbdNodalTrial* nodalTrials;

	AvbdLocalWorkView(AvbdLocalWork& w, PxU32 owner, PxU32 p, PxU32 l)
		: phase(AvbdLocalWork::Phase(p))
		, level(l)
		, root(w.roots[owner])
		, states(w.states.begin() + owner)
		, partials(w.partials.begin())
		, nodal(w.nodal.begin())
		, nodalEnergy(w.nodalEnergy.begin())
		, nodalTrials(w.nodalTrials.empty() ? NULL : w.nodalTrials.begin() + owner)
	{}

	AvbdLocalWork::Node locate(PxU32 job, PxU32& id) const
	{
		if(phase == AvbdLocalWork::Assemble || phase == AvbdLocalWork::Trial)
		{
			id = root.base + job;
			const AvbdLocalWork::Node out = { 0, root.begin + root.tiles.offset(job), root.begin + root.tiles.offset(job + 1), 0, 0 };
			return out;
		}
		const AvbdRowTree tree = { root.tiles.count };
		id = root.base + tree.firstJoin(level) + job;
		const AvbdLocalWork::Node out = { 0, 0, 0, root.base + tree.child(level, 2 * job), root.base + tree.child(level, 2 * job + 1) };
		return out;
	}
};

} // namespace Dy
} // namespace physx

#endif
