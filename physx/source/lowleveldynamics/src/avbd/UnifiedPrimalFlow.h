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

#ifndef DY_AVBD_UNIFIED_PRIMAL_FLOW_H
#define DY_AVBD_UNIFIED_PRIMAL_FLOW_H

#include "UnifiedScopePlan.h"
#include "foundation/PxMutex.h"

namespace physx
{
namespace Dy
{

// Execution metadata only. The operator receives an original tile or an
// original local-work phase/job, and returns the original root's done flag.
struct UnifiedPrimalShape
{
	typedef PxU32 U32;

	struct Scope
	{
		U32 kind;
		U32 payload;
		U32 color;
		U32 leaves;
		U32 first;
		U32 root;
	};

	struct Node
	{
		U32 parent;
		U32 left;
		U32 right;
		U32 level;
		U32 job;
	};

	PrimalArray<Scope> scopes;
	PrimalArray<Node> nodes;

	template <class Tree>
	bool add(U32 kind, U32 payload, U32 color, U32 leaves, const Tree& tree)
	{
		const U32 none = UnifiedScopePlan::None;
		if(scopes.size() >= 65536 || kind > 2 || (kind && !leaves))
			return false;
		const PxU64 count = kind == 2 ? PxU64(leaves) * 2 - 1 : (kind == 1 ? leaves : 0);
		if(count + nodes.size() > 1048576)
			return false;
		const U32 first = U32(nodes.size());
		const U32 size = U32(count);
		const Scope sc = { kind, payload, color, leaves, first, kind == 2 ? first + size - 1 : none };
		scopes.push_back(sc);
		const Node emptyNode = { none, none, none, 0, 0 };
		nodes.resize(first + size, emptyNode);
		for(U32 i = 0; i < leaves && kind; ++i)
			nodes[first + i].job = i;
		if(kind == 2)
		{
			for(U32 level = 0; level < tree.depth(leaves); ++level)
			{
				for(U32 job = 0; job < tree.joins(level); ++job)
				{
					const U32 id = first + tree.firstJoin(level) + job;
					const U32 a = first + tree.child(level, 2 * job);
					const U32 b = first + tree.child(level, 2 * job + 1);
					PX_ASSERT(a < id && b < id && a != b);
					const Node n = { none, a, b, level, job };
					nodes[id] = n;
					PX_ASSERT(nodes[a].parent == none && nodes[b].parent == none);
					nodes[a].parent = id;
					nodes[b].parent = id;
				}
			}
		}
		return true;
	}
};

class UnifiedPrimalFlow
{
	PX_NOCOPY(UnifiedPrimalFlow)
public:
	UnifiedPrimalFlow() {}

	typedef PxU32 U32;
	typedef PxU64 U64;
	enum Phase { Assemble, ReduceAssembly, Direction, Trial, ReduceTrial, Accept, Begin, Ordinary, SplitLeaf, SplitFinish, Release };
	enum Action { Retired, Requeue, Complete };

	struct Completion
	{
		bool accepted;
		bool rejected;
		explicit operator bool() const { return accepted; }
	};

	struct Item
	{
		U32 scope;
		U32 node;
		U32 phase;
		U32 level;
		U32 job;
		U32 generation;
		U32 slot;
		U64 token;
		U64 epoch;
	};

private:
	struct Guard
	{
		PX_NOCOPY(Guard)
	public:
		PxMutex& m;
		explicit Guard(PxMutex& v) : m(v) { m.lock(); }
		~Guard() { m.unlock(); }
	};

	struct State
	{
		U32 dependencies = 0;
		U32 status = 0;
		U32 generation = 0;
		U32 phase = 0;
		U32 cursor = 0;
		U32 remaining = 0;
		U32 search = 0;
		U32 release = 0;
	};

	struct Ledger
	{
		U64 token = 0;
		U32 state = 0;
	};

	struct Pending
	{
		U32 generation = 0;
		U32 count = 0;
	};

	struct Entry
	{
		Item item;
		bool cursor = false;
	};

	PxMutex mutex;
	const UnifiedPrimalShape* shape = NULL;
	const UnifiedScopePlan::Graph* graph = NULL;
	PrimalArray<State> states;
	PrimalArray<Pending> pending;
	PrimalArray<Ledger> ledger;
	PrimalArray<Entry> ring;
	U32 head = 0, tail = 0, size = 0, ready = 0, inflight = 0, remainingScopes = 0;
	U32 lanes = 0, gate = 0, activeCount = 0, queued = 0;
	PrimalArray<PxU8> active;
	bool failed = false;
	U64 epoch = 0, serial = 0;

	U32 actionSlot(U32 s) const { return U32(shape->nodes.size()) + s; }

	void push(const Entry& entry)
	{
		PX_ASSERT(size < ring.size());
		ring[tail] = entry;
		tail = (tail + 1) % U32(ring.size());
		++size;
		peakRing = PxMax(peakRing, size);
	}

	Item make(U32 s, U32 node, U32 phase, U32 slot)
	{
		const State& st = states[s];
		const UnifiedPrimalShape::Node n = node == UnifiedScopePlan::None ? UnifiedPrimalShape::Node() : shape->nodes[node];
		const Item out = { s, node, phase, n.level, n.job, st.generation, slot, ++serial, epoch };
		return out;
	}

	void enqueue(U32 s, U32 node, U32 phase)
	{
		const U32 slot = node == UnifiedScopePlan::None ? actionSlot(s) : node;
		const Item item = make(s, node, phase, slot);
		Ledger& l = ledger[slot];
		PX_ASSERT(!l.state);
		l.token = item.token;
		l.state = 1;
		const Entry entry = { item, false };
		push(entry);
		++ready;
	}

	void leaves(U32 s, U32 phase)
	{
		State& st = states[s];
		const UnifiedPrimalShape::Scope& sc = shape->scopes[s];
		++st.generation;
		st.phase = phase;
		st.cursor = 0;
		st.remaining = sc.leaves;
		// One cursor entry exposes all original bounded leaf jobs lazily.
		Item item = {};
		item.scope = s;
		const Entry entry = { item, true };
		push(entry);
		ready += sc.leaves;
	}

	void activate(U32 s)
	{
		State& st = states[s];
		PX_ASSERT(!st.dependencies && !st.status);
		st.status = 1;
		const UnifiedPrimalShape::Scope& sc = shape->scopes[s];
		if(sc.kind == 0)
		{
			st.generation = 1;
			enqueue(s, UnifiedScopePlan::None, Ordinary);
		}
		else if(sc.kind == 1)
			leaves(s, SplitLeaf);
		else
			enqueue(s, UnifiedScopePlan::None, Begin);
	}

	void release(U32 s)
	{
		State& st = states[s];
		const U32 stop = PxMin(graph->offsets[s + 1], st.release + 64u);
		for(; st.release < stop; ++st.release)
		{
			const U32 child = graph->children[st.release];
			PX_ASSERT(states[child].dependencies);
			if(!--states[child].dependencies)
				activate(child);
		}
		if(st.release < graph->offsets[s + 1])
			enqueue(s, UnifiedScopePlan::None, Release);
	}

	void completeScope(U32 s)
	{
		State& st = states[s];
		PX_ASSERT(st.status == 1 && remainingScopes);
		st.status = 2;
		--remainingScopes;
		++completedScopes;
		st.release = graph->offsets[s];
		release(s);
	}

	void abortReady()
	{
		failed = true;
		head = 0;
		tail = 0;
		size = 0;
		ready = 0;
		remainingScopes = 0;
		for(U32 i = 0; i < ledger.size(); ++i)
			if(ledger[i].state == 1)
				ledger[i].state = 0;
	}

	void completed()
	{
		PX_ASSERT(!gate && !activeCount && !queued && !size && !ready && !inflight && !remainingScopes);
	}

	U32 reserveLocked(U32* out, U32 outCap, bool retain)
	{
		const U32 debt = queued + U32(retain);
		U32 quota = ready > debt ? ready - debt : 0;
		U32 count = 0;
		for(U32 i = 0; i < lanes && quota && count < outCap; ++i)
		{
			if(!active[i])
			{
				active[i] = 1;
				++activeCount;
				++queued;
				++gate;
				out[count++] = i;
				--quota;
			}
		}
		peakActive = PxMax(peakActive, activeCount);
		return count;
	}

	bool popLocked(Item& item)
	{
		if(!ready)
		{
			++empty;
			return false;
		}
		PX_ASSERT(size && !failed);
		const Entry entry = ring[head];
		head = (head + 1) % U32(ring.size());
		--size;
		--ready;
		if(entry.cursor)
		{
			const U32 s = entry.item.scope;
			State& st = states[s];
			const UnifiedPrimalShape::Scope& sc = shape->scopes[s];
			PX_ASSERT(st.cursor < sc.leaves);
			const U32 node = sc.first + st.cursor++;
			item = make(s, node, st.phase, node);
			Ledger& l = ledger[node];
			PX_ASSERT(!l.state);
			l.token = item.token;
			l.state = 2;
			if(st.cursor < sc.leaves)
				push(entry);
		}
		else
		{
			item = entry.item;
			Ledger& l = ledger[item.slot];
			PX_ASSERT(l.state == 1 && l.token == item.token);
			l.state = 2;
		}
		++inflight;
		++physical;
		++phaseJobs[item.phase];
		return true;
	}

	Completion finishLocked(const Item& item, bool done, bool abort)
	{
		if(item.epoch != epoch || item.slot >= ledger.size())
		{
			const Completion c = { false, failed };
			return c;
		}
		Ledger& l = ledger[item.slot];
		if(l.state != 2 || l.token != item.token)
		{
			const Completion c = { false, failed };
			return c;
		}
		l.state = 0;
		PX_ASSERT(inflight);
		--inflight;
		if(abort && !failed)
			abortReady();
		if(failed)
		{
			const Completion c = { true, true };
			return c;
		}
		State& st = states[item.scope];
		PX_ASSERT(item.generation == st.generation);
		if(item.phase == Ordinary || item.phase == SplitFinish)
			completeScope(item.scope);
		else if(item.phase == Release)
			release(item.scope);
		else if(item.phase == Begin)
			leaves(item.scope, Assemble);
		else if(item.phase == SplitLeaf)
		{
			PX_ASSERT(st.remaining);
			if(!--st.remaining)
				enqueue(item.scope, UnifiedScopePlan::None, SplitFinish);
		}
		else if(item.phase == Direction || item.phase == Accept)
		{
			if(done)
				completeScope(item.scope);
			else if(item.phase == Accept && ++st.search >= 16)
				abortReady();
			else
				leaves(item.scope, Trial);
		}
		else
		{
			const UnifiedPrimalShape::Node& n = shape->nodes[item.node];
			if(n.parent == UnifiedScopePlan::None)
			{
				PX_ASSERT(item.node == shape->scopes[item.scope].root);
				enqueue(item.scope, UnifiedScopePlan::None,
					item.phase == Assemble || item.phase == ReduceAssembly ? Direction : Accept);
			}
			else
			{
				Pending& p = pending[n.parent];
				if(p.generation != st.generation)
				{
					p.generation = st.generation;
					p.count = 2;
				}
				PX_ASSERT(p.count);
				if(!--p.count)
					enqueue(item.scope, n.parent,
						item.phase == Assemble || item.phase == ReduceAssembly ? ReduceAssembly : ReduceTrial);
			}
		}
		const Completion c = { true, failed };
		return c;
	}

public:
	U32 callbacks = 0;
	U32 physical = 0;
	U32 completedScopes = 0;
	U32 peakActive = 0;
	U32 peakRing = 0;
	U32 empty = 0;
	U32 phaseJobs[11] = {};

	void begin(const UnifiedPrimalShape& program, const UnifiedScopePlan::Graph& g, U32 workers)
	{
		Guard hold(mutex);
		PX_ASSERT(!gate && !activeCount && !inflight && workers);
		PX_ASSERT(program.scopes.size() == g.degree.size() && g.offsets.size() == g.degree.size() + 1);
		shape = &program;
		graph = &g;
		lanes = workers;
		active.assign(workers, PxU8(0));
		gate = 1;
		head = 0;
		tail = 0;
		size = 0;
		ready = 0;
		inflight = 0;
		queued = 0;
		failed = false;
		++epoch;
		remainingScopes = U32(program.scopes.size());
		states.assign(program.scopes.size(), State());
		pending.assign(program.nodes.size(), Pending());
		ledger.assign(program.nodes.size() + program.scopes.size(), Ledger());
		ring.resize(ledger.size() + 1);
		callbacks = 0;
		physical = 0;
		completedScopes = 0;
		peakActive = 0;
		peakRing = 0;
		empty = 0;
		PxMemZero(phaseJobs, sizeof(phaseJobs));
		for(U32 i = 0; i < states.size(); ++i)
			states[i].dependencies = g.degree[i];
		for(U32 i = 0; i < g.order.size(); ++i)
		{
			const U32 s = g.order[i];
			if(!states[s].dependencies)
				activate(s);
		}
	}

	bool reserveInline()
	{
		Guard hold(mutex);
		if(!ready)
			return false;
		PX_ASSERT(!active[0]);
		active[0] = 1;
		++activeCount;
		++queued;
		++gate;
		peakActive = 1;
		return true;
	}

	U32 reserve(U32* out, U32 outCap, bool retain = false)
	{
		Guard hold(mutex);
		return reserveLocked(out, outCap, retain);
	}

	void entered()
	{
		Guard hold(mutex);
		PX_ASSERT(queued);
		--queued;
		++callbacks;
	}

	bool take(Item& item)
	{
		Guard hold(mutex);
		return popLocked(item);
	}

	Completion finish(const Item& item, bool done, bool abort)
	{
		Guard hold(mutex);
		return finishLocked(item, done, abort);
	}

	bool enterAndTake(Item& item, U32* out, U32 outCap, U32& wakeCount)
	{
		Guard hold(mutex);
		PX_ASSERT(queued);
		--queued;
		++callbacks;
		const bool ok = popLocked(item);
		wakeCount = ok ? reserveLocked(out, outCap, false) : 0;
		return ok;
	}

	Completion finishAndNext(const Item& doneItem, bool done, bool abort, bool wantNext,
		Item& nextItem, bool& haveNext, U32* out, U32 outCap, U32& wakeCount)
	{
		Guard hold(mutex);
		const Completion c = finishLocked(doneItem, done, abort);
		haveNext = false;
		wakeCount = 0;
		if(c && !c.rejected)
		{
			if(wantNext && ready)
				haveNext = popLocked(nextItem);
			wakeCount = reserveLocked(out, outCap, false);
		}
		return c;
	}

	Action retire(U32 slot)
	{
		Guard hold(mutex);
		PX_ASSERT(active[slot] && activeCount && gate);
		if(ready > queued)
		{
			++queued;
			return Requeue;
		}
		active[slot] = 0;
		--activeCount;
		if(--gate)
			return Retired;
		completed();
		return Complete;
	}

	void enterControl()
	{
		Guard hold(mutex);
		PX_ASSERT(gate);
		++gate;
	}

	bool leaveControl()
	{
		Guard hold(mutex);
		PX_ASSERT(gate);
		if(--gate)
			return false;
		completed();
		return true;
	}

	bool rejected()
	{
		Guard hold(mutex);
		return failed;
	}

	U64 metadataBytes() const
	{
		return U64(states.capacity()) * sizeof(State) +
			U64(pending.capacity()) * sizeof(Pending) +
			U64(ledger.capacity()) * sizeof(Ledger) +
			U64(ring.capacity()) * sizeof(Entry);
	}
};

} // namespace Dy
} // namespace physx

#endif
