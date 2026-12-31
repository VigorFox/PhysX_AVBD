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

#ifndef DY_AVBD_COLORING_H
#define DY_AVBD_COLORING_H
#include "foundation/PxArray.h"
#include "foundation/PxMath.h"
#include "avbd/DyAvbdRowProgram.h"

namespace physx
{
namespace Dy
{

// Execution metadata only: each scope lists blocks with conflicting accesses.
// A reorderable prefix uses deterministic greedy colors; the remaining blocks
// retain their reference conflict order, after every conflicting prefix block.
// Both parts produce one conflict-free, in-place multi-color GS program.
// Incidence storage is linear in authored supports, not quadratic in bodies.
class AvbdBlockColoring
{
	PxArray<PxU32> mStarts, mBlocks;
	struct Adjacency
	{
		const PxU32* offsets;
		const PxU32* neighbors;
		PxU32 start, count;
	};
	PxArray<Adjacency> mAdjacency;
	const AvbdRowProgram* mProgram;
	mutable PxArray<PxU32> mIncidenceOffsets, mCursors, mRefs, mFrontier, mRowFrontier, mColors, mUsed;

  public:
	AvbdBlockColoring() : mProgram(NULL) { mStarts.pushBack(0); }
	void reset()
	{
		mStarts.clear();
		mStarts.pushBack(0);
		mBlocks.clear();
		mAdjacency.clear();
		mProgram = NULL;
	}
	// Borrow the canonical incidence for the duration of this compilation.
	// Material/OGC scopes below supplement the same graph; row supports are not copied.
	void addProgram(const AvbdRowProgram& program) { mProgram = &program; }
	void addAdjacency(const PxU32* offsets, const PxU32* neighbors,
		PxU32 start, PxU32 count)
	{
		Adjacency view={offsets,neighbors,start,count};
		mAdjacency.pushBack(view);
	}
	void addScope(const PxU32 *blocks, PxU32 count, const PxArray<PxU8> &writable)
	{
		for (PxU32 i = 0; i < count; ++i)
			if (blocks[i] < writable.size() && writable[blocks[i]])
				mBlocks.pushBack(blocks[i]);
		mStarts.pushBack(mBlocks.size());
	}
	void build(const PxArray<PxU32> &order, PxU32 blockCount, PxArray<PxU32> &offsets,
	           PxArray<PxU32> &blocks, PxU32 reorderableCount = 0) const
	{
		const bool hasScopes = !mBlocks.empty();
		if (hasScopes)
		{
			mIncidenceOffsets.resizeUninitialized(blockCount + 1);
			PxMemZero(mIncidenceOffsets.begin(), size_t(blockCount + 1) * sizeof(PxU32));
			for (PxU32 i = 0; i < mBlocks.size(); ++i)
				++mIncidenceOffsets[mBlocks[i] + 1];
			for (PxU32 i = 1; i < mIncidenceOffsets.size(); ++i)
				mIncidenceOffsets[i] += mIncidenceOffsets[i - 1];
			mCursors.resizeUninitialized(mIncidenceOffsets.size());
			PxMemCopy(mCursors.begin(), mIncidenceOffsets.begin(), size_t(mIncidenceOffsets.size()) * sizeof(PxU32));
			mRefs.resizeUninitialized(mBlocks.size());
			for (PxU32 scope = 0; scope + 1 < mStarts.size(); ++scope)
				for (PxU32 i = mStarts[scope]; i < mStarts[scope + 1]; ++i)
					mRefs[mCursors[mBlocks[i]]++] = scope;
			mFrontier.resizeUninitialized(mStarts.size());
			PxMemZero(mFrontier.begin(), size_t(mStarts.size()) * sizeof(PxU32));
		}
		mColors.resizeUninitialized(blockCount);
		if (blockCount) PxMemSet(mColors.begin(), 0xff, size_t(blockCount) * sizeof(PxU32));
		const PxU32 rowCount = mProgram ? mProgram->rowOffsets.size() : 0;
		const bool trackRowFrontier = mProgram && reorderableCount < order.size();
		if (trackRowFrontier)
		{
			mRowFrontier.resizeUninitialized(rowCount);
			if (rowCount) PxMemZero(mRowFrontier.begin(), size_t(rowCount) * sizeof(PxU32));
		}
		mUsed.resizeUninitialized(blockCount);
		if (blockCount) PxMemSet(mUsed.begin(), 0xff, size_t(blockCount) * sizeof(PxU32));
		PxU32 colorCount = 0;
		for (PxU32 i = 0; i < order.size(); ++i)
		{
			const PxU32 block = order[i];
			PxU32 color = 0;
			if(mProgram)
				for(PxU32 ref = mProgram->blockOffsets[block]; ref < mProgram->blockOffsets[block + 1]; ++ref)
				{
					const PxU32 row = mProgram->blockRows[ref];
					if(i < reorderableCount)
						mProgram->forEachBlock(row, [&](PxU32 neighbor)
						{ if(mColors[neighbor] != PX_MAX_U32) mUsed[mColors[neighbor]] = i; });
					else color = PxMax(color, mRowFrontier[row]);
				}
			// Rest-material edges are compiled with the mesh and borrowed here.
			// Dynamic contact scopes still participate in the same color decision.
			for(PxU32 a = 0; a < mAdjacency.size(); ++a)
			{
				const Adjacency& view=mAdjacency[a];
				if(block < view.start || block-view.start >= view.count) continue;
				const PxU32 local=block-view.start;
				for(PxU32 n=view.offsets[local]; n<view.offsets[local+1]; ++n)
				{
					const PxU32 neighbor=view.start+view.neighbors[n];
					if(neighbor >= blockCount || mColors[neighbor] == PX_MAX_U32) continue;
					if(i < reorderableCount) mUsed[mColors[neighbor]]=i;
					else color=PxMax(color,mColors[neighbor]+1);
				}
			}
			if (i < reorderableCount)
			{
				if (hasScopes)
				{
					for (PxU32 r = mIncidenceOffsets[block]; r < mIncidenceOffsets[block + 1]; ++r)
						for (PxU32 s = mStarts[mRefs[r]]; s < mStarts[mRefs[r] + 1]; ++s)
						{
							const PxU32 neighborColor = mColors[mBlocks[s]];
							if (neighborColor != PX_MAX_U32) mUsed[neighborColor] = i;
						}
				}
				while (color < blockCount && mUsed[color] == i) ++color;
			}
			else if (hasScopes)
				for (PxU32 r = mIncidenceOffsets[block]; r < mIncidenceOffsets[block + 1]; ++r)
					color = PxMax(color, mFrontier[mRefs[r]]);
			mColors[block] = color;
			colorCount = PxMax(colorCount, color + 1);
			if(trackRowFrontier)
				for(PxU32 ref = mProgram->blockOffsets[block]; ref < mProgram->blockOffsets[block + 1]; ++ref)
					mRowFrontier[mProgram->blockRows[ref]] = PxMax(mRowFrontier[mProgram->blockRows[ref]], color + 1);
			if (hasScopes)
				for (PxU32 r = mIncidenceOffsets[block]; r < mIncidenceOffsets[block + 1]; ++r)
					mFrontier[mRefs[r]] = PxMax(mFrontier[mRefs[r]], color + 1);
		}
		offsets.resizeUninitialized(colorCount + 1);
		PxMemZero(offsets.begin(), size_t(colorCount + 1) * sizeof(PxU32));
		for (PxU32 i = 0; i < order.size(); ++i)
			++offsets[mColors[order[i]] + 1];
		for (PxU32 i = 1; i < offsets.size(); ++i)
			offsets[i] += offsets[i - 1];
		mCursors.resizeUninitialized(offsets.size());
		PxMemCopy(mCursors.begin(), offsets.begin(), size_t(offsets.size()) * sizeof(PxU32));
		blocks.resizeUninitialized(order.size());
		for (PxU32 i = 0; i < order.size(); ++i)
			blocks[mCursors[mColors[order[i]]]++] = order[i];
	}
};
} // namespace Dy
} // namespace physx
#endif
