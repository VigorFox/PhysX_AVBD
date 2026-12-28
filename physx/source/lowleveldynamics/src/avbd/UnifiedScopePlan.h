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

#ifndef DY_AVBD_UNIFIED_SCOPE_PLAN_H
#define DY_AVBD_UNIFIED_SCOPE_PLAN_H

#include "foundation/PxArray.h"
#include "foundation/PxAssert.h"
#include "foundation/PxMath.h"
#include "foundation/PxMemory.h"
#include "foundation/PxSort.h"

namespace physx
{
namespace Dy
{

template <class T>
struct PrimalArray : PxArray<T>
{
	typedef PxArray<T> Base;

	void growCap(PxU32 need)
	{
		if(need > this->capacity())
			this->reserve(PxMax(need, this->capacity() * 2u));
	}

	void push_back(const T& value)
	{
		this->pushBack(value);
	}

	void resize(size_t count)
	{
		PX_ASSERT(count <= 0xffffffffu);
		growCap(PxU32(count));
		Base::resize(PxU32(count));
	}

	void resize(size_t count, const T& value)
	{
		PX_ASSERT(count <= 0xffffffffu);
		growCap(PxU32(count));
		Base::resize(PxU32(count), value);
	}

	void assign(size_t count, const T& value)
	{
		this->clear();
		resize(count, value);
	}
};

// Integer execution metadata only. No body state, row payload or copied read
// support. A source can enumerate the existing unified block/row CSR directly.
struct UnifiedScopePlan
{
	PX_NOCOPY(UnifiedScopePlan)
public:
	UnifiedScopePlan() {}

	typedef PxU32 U32;
	typedef PxU64 U64;
	enum : U32 { None = ~U32(0) };
	enum { ScopeLimit = 65536, KeyLimit = 8388608, EdgeLimit = 8388608 };

	struct Graph
	{
		PrimalArray<U32> order;
		PrimalArray<U32> offsets;
		PrimalArray<U32> children;
		PrimalArray<U32> degree;

		U64 bytes() const
		{
			return U64(order.capacity() + offsets.capacity() + children.capacity() + degree.capacity()) * sizeof(U32);
		}
	};

	struct Edge
	{
		U32 parent;
		U32 child;
	};

	PrimalArray<U32> last;
	PrimalArray<U32> lastEpoch;
	PrimalArray<U32> keysSeen;
	PrimalArray<U32> parentsSeen;
	PrimalArray<U32> cursor;
	PrimalArray<Edge> edges;
	U32 keyEpoch = 0;
	U32 parentEpoch = 0;
	U32 stepEpoch = 0;
	U64 keyVisits = 0;
	U64 uniqueKeys = 0;
	bool valid = false;

	template <class Source>
	bool compile(Graph& out, const Source& source, U32 blocks, U32 rows, bool reverse)
	{
		valid = false;
		keyVisits = 0;
		uniqueKeys = 0;
		out.order.clear();
		out.offsets.clear();
		out.children.clear();
		out.degree.clear();
		edges.clear();

		const U64 keys = U64(blocks) + rows;
		const size_t size = source.size();
		if(size > ScopeLimit || keys > KeyLimit)
			return false;

		const U32 n = U32(size);
		if(last.size() < keys)
		{
			last.resize(size_t(keys), None);
			lastEpoch.resize(size_t(keys), 0);
		}
		if(!++stepEpoch)
		{
			PxMemZero(lastEpoch.begin(), lastEpoch.size() * sizeof(U32));
			++stepEpoch;
		}
		keysSeen.resize(size_t(keys), 0);
		parentsSeen.resize(n, 0);
		out.order.resize(n);
		out.degree.assign(n, 0);

		bool sorted = true;
		U32 prevC = 0;
		for(U32 i = 0; i < n; ++i)
		{
			out.order[i] = i;
			const U32 c = source.color(i);
			if(i && (reverse ? prevC < c : prevC > c))
				sorted = false;
			prevC = c;
		}
		if(!sorted)
		{
			struct ColorOrder
			{
				const Source& src;
				bool rev;
				bool operator()(U32 a, U32 b) const
				{
					const U32 ca = src.color(a);
					const U32 cb = src.color(b);
					return ca == cb ? a < b : (rev ? ca > cb : ca < cb);
				}
			};
			const ColorOrder pred = { source, reverse };
			PxSort(out.order.begin(), out.order.size(), pred);
		}

		bool ok = true;
		for(U32 idx = 0; idx < out.order.size(); ++idx)
		{
			const U32 s = out.order[idx];
			if(!++keyEpoch)
			{
				PxMemZero(keysSeen.begin(), keysSeen.size() * sizeof(U32));
				++keyEpoch;
			}
			if(!++parentEpoch)
			{
				PxMemZero(parentsSeen.begin(), parentsSeen.size() * sizeof(U32));
				++parentEpoch;
			}
			const auto visit = [&](U32 key)
			{
				++keyVisits;
				if(key >= keys)
				{
					ok = false;
					return;
				}
				if(keysSeen[key] == keyEpoch)
					return;
				keysSeen[key] = keyEpoch;
				++uniqueKeys;
				const U32 prior = (lastEpoch[key] == stepEpoch) ? last[key] : None;
				if(prior != None && parentsSeen[prior] != parentEpoch)
				{
					if(source.color(prior) == source.color(s) || edges.size() >= EdgeLimit)
					{
						ok = false;
						return;
					}
					parentsSeen[prior] = parentEpoch;
					const Edge e = { prior, s };
					edges.push_back(e);
					++out.degree[s];
				}
				lastEpoch[key] = stepEpoch;
				last[key] = s;
			};
			source.writes(s, [&](U32 b) { if(b >= blocks) ok = false; else visit(b); });
			source.rows(s, [&](U32 r) { if(r >= rows) ok = false; else visit(blocks + r); });
			if(!ok)
				return false;
		}

		out.offsets.assign(size_t(n) + 1, 0);
		for(U32 i = 0; i < edges.size(); ++i)
			++out.offsets[edges[i].parent + 1];
		for(U32 i = 1; i < out.offsets.size(); ++i)
			out.offsets[i] += out.offsets[i - 1];
		cursor = out.offsets;
		out.children.resize(edges.size());
		for(U32 i = 0; i < edges.size(); ++i)
			out.children[cursor[edges[i].parent]++] = edges[i].child;
		valid = true;
		return true;
	}

	template <class Source>
	bool compileReverseFromForward(Graph& rev, const Graph& fwd, const Source& source)
	{
		const U32 n = U32(fwd.order.size());
		rev.order.resize(n);
		U32 dst = 0;
		for(U32 end = n; end > 0;)
		{
			const U32 c = source.color(fwd.order[end - 1]);
			U32 start = end - 1;
			while(start > 0 && source.color(fwd.order[start - 1]) == c)
				--start;
			for(U32 j = start; j < end; ++j)
				rev.order[dst++] = fwd.order[j];
			end = start;
		}
		rev.degree.assign(n, 0);
		rev.offsets.assign(size_t(n) + 1, 0);
		for(U32 i = 0; i < edges.size(); ++i)
		{
			++rev.degree[edges[i].parent];
			++rev.offsets[edges[i].child + 1];
		}
		for(U32 i = 1; i < rev.offsets.size(); ++i)
			rev.offsets[i] += rev.offsets[i - 1];
		cursor = rev.offsets;
		rev.children.resize(edges.size());
		for(U32 i = 0; i < edges.size(); ++i)
			rev.children[cursor[edges[i].child]++] = edges[i].parent;
		return true;
	}

	U64 compilerBytes() const
	{
		return U64(last.capacity() + lastEpoch.capacity() + keysSeen.capacity() +
			parentsSeen.capacity() + cursor.capacity()) * sizeof(U32) +
			U64(edges.capacity()) * sizeof(Edge);
	}
};

} // namespace Dy
} // namespace physx

#endif
