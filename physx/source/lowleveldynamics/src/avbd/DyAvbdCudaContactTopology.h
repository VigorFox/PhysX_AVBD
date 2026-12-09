// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef DY_AVBD_CUDA_CONTACT_TOPOLOGY_H
#define DY_AVBD_CUDA_CONTACT_TOPOLOGY_H

#include "DyAvbdRigidContactStep.h"
#include "DyAvbdRows.h"
#include "foundation/PxInlineArray.h"
#include <algorithm>

namespace physx { namespace Dy {

// Graph indices address compact device slots. Slot identity is structural only.
// Force history always uses the independently verified NP witness.
struct AvbdCudaContactTopology
{
	enum { SmallRows = 8, TileRows = AvbdTileLane::MaxRows, MaxDegree = 64 };
	struct Ends
	{
		PxU32 a, b;
		bool operator==(const Ends& other) const { return a == other.a && b == other.b; }
	};
	struct Run { PxU32 color, first, end, destination; };
	struct Node
	{
		PxInlineArray<PxU32, 4> incident, componentRows;
		PxU32 root = PX_MAX_U32, color = 0, rowColors = 0, tileSlot = 0;
		PxU32 occupied[4] = {};
		bool dirty = false;
		PxU32 incidentStart = PX_MAX_U32, orderStart = PX_MAX_U32;
		PxArray<Run> runs; // Only multi-block roots populate this list.
	};
	PxArray<Node> nodes;
	PxArray<Ends> edges;
	PxArray<PxU32> edgeColor, primal, colors, words, changedChunks;
	PxArray<PxU8> marked;
	PxU32 bodyCapacity = 0, rowCapacity = 0;
	PxU32 maxTileCap = TileRows;
	bool rebased = false;
	PxU32 smallIslands = 0, smallEnd = 0, tileCount = 0, maxTileRows = 0, multiBegin = 0, maxMultiWidth = 0;
	PxU32 offsetIndex, incidentIndex, blockIndex, colorIndex, tileIndex, rowColorIndex, orderIndex, islandIndex;
	PxU64 revision = 0, reused = 0, repairedComponents = 0, changedEdges = 0;

	bool update(PxU32 bodies, const AvbdRows& rows, const PxArray<PxU32>& rowsBySlot, const PxArray<PxU32>& bodySlots)
	{
		const PxU32 oldBodies = nodes.size(), oldRows = edges.size(), count = rows.size();
		struct Edit { PxU32 row; Ends ends; };
		PxArray<Edit> additions;
		PxArray<PxU32> seeds;
		if(bodies > oldBodies) nodes.resize(bodies);
		const auto touch = [&](PxU32 b)
		{
			if(b == PX_MAX_U32) return;
			auto& node = nodes[b];
			node.incidentStart = PX_MAX_U32;
			if(!node.dirty) { node.dirty = true; seeds.pushBack(b); }
			if(node.root != PX_MAX_U32) nodes[node.root].componentRows.clear();
		};
		for(PxU32 b = oldBodies; b < bodies; ++b) touch(b);
		if(count > oldRows) edges.resizeUninitialized(count);
		const Ends none = {PX_MAX_U32, PX_MAX_U32};
		for(PxU32 i = 0; i < PxMax(count, oldRows); ++i)
		{
			Ends next = none;
			if(i < count)
			{
				const auto& h = rows[rowsBySlot.empty() ? i : rowsBySlot[i]].header();
				if((h.bodyA != PX_MAX_U32 && h.bodyA >= bodies) || (h.bodyB != PX_MAX_U32 && h.bodyB >= bodies)) return reset();
				const auto slot = [&](PxU32 b) { return b == PX_MAX_U32 ? b : bodySlots[b]; };
				next = {slot(h.bodyA), slot(h.bodyB)};
				if(next.a == next.b) return reset();
			}
			const Ends old = i < oldRows ? edges[i] : none;
			if(old == next) continue;
			++changedEdges;
			for(PxU32 b : {old.a, old.b}) if(b != PX_MAX_U32)
			{
				touch(b);
				nodes[b].incident.findAndReplaceWithLast(i);
			}
			if(i < count) { additions.pushBack({i,next}); edges[i] = next; }
		}
		// Detach the old incidences first so row permutations never inflate
		// a bounded neighborhood during repair.
		for(const auto& add : additions)
			for(PxU32 b : {add.ends.a, add.ends.b}) if(b != PX_MAX_U32)
			{
				touch(b);
				if(nodes[b].incident.size() == MaxDegree) return reset();
				nodes[b].incident.pushBack(add.row);
			}
		if(seeds.empty() && bodies == oldBodies) { ++reused; return true; }
		edges.resize(count);
		nodes.resize(bodies);
		edgeColor.resize(count);
		// Endpoints of every deleted edge seed both sides of a split. Merges
		// are traversed in the new graph. Isolated static anchors do not join islands.
		PxArray<PxU32> component;
		for(PxU32 seed : seeds)
		{
			if(seed >= bodies || !nodes[seed].dirty) continue;
			component.clear();
			component.pushBack(seed);
			nodes[seed].dirty = false;
			nodes[seed].root = PX_MAX_U32;
			for(PxU32 j = 0; j < component.size(); ++j)
			{
				const PxU32 b = component[j];
				if(nodes[b].incident.size() > MaxDegree) return reset();
				for(PxU32 r : nodes[b].incident)
				{
					const PxU32 n = edges[r].a == b ? edges[r].b : edges[r].a;
					if(n == PX_MAX_U32 || (nodes[n].root == PX_MAX_U32 && !nodes[n].dirty)) continue;
					nodes[n].root = PX_MAX_U32;
					nodes[n].dirty = false;
					component.pushBack(n);
				}
			}
			std::sort(component.begin(), component.end());
			if(!colorComponent(component)) return reset();
			++repairedComponents;
		}
		if(!packTables()) return reset();
		++revision;
		return true;
	}

	void bind(AvbdContactStepView& view, size_t base) const
	{
		auto* data = reinterpret_cast<PxU32*>(base);
		view.offsets = data + offsetIndex;
		view.incidences = data + incidentIndex;
		view.blocks = data + blockIndex;
		view.colorOffsets = data + colorIndex;
		view.tiles = reinterpret_cast<AvbdVelocityTile*>(data + tileIndex);
		view.tileLanes = data + rowColorIndex;
		view.materialOrder = data + orderIndex;
		view.islandOffsets = data + islandIndex;
	}

private:
	bool reset()
	{
		nodes.clear(); edges.clear(); ++revision;
		return false;
	}
	bool colorComponent(const PxArray<PxU32>& component)
	{
		const PxU32 root = component[0];
		auto& list = nodes[root].componentRows;
		list.clear();
		nodes[root].orderStart = PX_MAX_U32;
		nodes[root].runs.clear();
		PxU32 local = 0;
		for(PxU32 b : component)
		{
			auto& node = nodes[b];
			node.tileSlot = local++;
			node.root = root;
			PxMemZero(node.occupied, sizeof(node.occupied));
			PxU64 used = 0;
			for(PxU32 r : node.incident)
			{
				const Ends end = edges[r];
				if(end.a == b || end.a == PX_MAX_U32) list.pushBack(r);
				const PxU32 other = end.a == b ? end.b : end.a;
				if(other < b) used |= PxU64(1) << nodes[other].color;
			}
			if(used == ~PxU64(0)) return false;
			const PxU32 low = PxU32(~used);
			node.color = low ? PxLowestSetBit(low) : 32 + PxLowestSetBit(PxU32(~used >> 32));
		}
		if(list.empty()) return true;
		std::sort(list.begin(), list.end());
		nodes[root].rowColors = 0;
		if(list.size() <= SmallRows) return true;
		for(PxU32 r : list)
		{
			const Ends e = edges[r];
			for(PxU32 word = 0; word < 4; ++word)
			{
				const PxU32 free = ~((e.a == PX_MAX_U32 ? 0 : nodes[e.a].occupied[word]) |
					(e.b == PX_MAX_U32 ? 0 : nodes[e.b].occupied[word]));
				if(!free) continue;
				const PxU32 bit = PxLowestSetBit(free);
				if(e.a != PX_MAX_U32) nodes[e.a].occupied[word] |= 1u << bit;
				if(e.b != PX_MAX_U32) nodes[e.b].occupied[word] |= 1u << bit;
				const PxU32 color = 32*word+bit;
				nodes[root].rowColors = PxMax(nodes[root].rowColors,color+1);
				if(list.size() <= maxTileCap)
					edgeColor[r] = AvbdTileLane::pack(color,
						e.a == PX_MAX_U32 ? PxU32(AvbdTileLane::World) : nodes[e.a].tileSlot,
						e.b == PX_MAX_U32 ? PxU32(AvbdTileLane::World) : nodes[e.b].tileSlot,
						e.a != PX_MAX_U32 && nodes[e.a].incident[0] == r,
						e.b != PX_MAX_U32 && nodes[e.b].incident[0] == r);
				else edgeColor[r] = color;
				break;
			}
		}
		// Keep lanes of one color adjacent, including inside a single CTA.
		// Component edits rebake this order; persistent contacts reuse it.
		PxU32 offsets[129] = {};
		for(PxU32 r : list) ++offsets[AvbdTileLane{edgeColor[r]}.color()+1];
		for(PxU32 c=0; c<nodes[root].rowColors; ++c)
		{
			const PxU32 n = offsets[c+1];
			offsets[c+1] += offsets[c];
			if(n && list.size()>maxTileCap) nodes[root].runs.pushBack({c,offsets[c],offsets[c+1],PX_MAX_U32});
		}
		ordered.resizeUninitialized(list.size());
		for(PxU32 r : list) ordered[offsets[AvbdTileLane{edgeColor[r]}.color()]++] = r;
		PxMemCopy(list.begin(),ordered.begin(),size_t(list.size())*sizeof(PxU32));
		return true;
	}

	PxArray<PxU32> ordered;
	void put(PxU32 index, PxU32 value)
	{
		if(words[index] == value) return;
		words[index] = value;
		const PxU32 chunk = index/4;
		if(!marked[chunk]) { marked[chunk] = 1; changedChunks.pushBack(chunk); }
	}
	void place(Node& node, PxU32 start)
	{
		if(rebased || node.orderStart != start)
			for(PxU32 j = 0; j < node.componentRows.size(); ++j) put(orderIndex+start+j,node.componentRows[j]);
		node.orderStart = start;
	}
	bool packTables()
	{
		// Separate persistent sections keep a new incidence from moving all the
		// material/color tables. Compact prefixes can move a suffix within its
		// own section. Re-emit only changed or displaced memberships.
		for(PxU32 c : changedChunks) marked[c] = 0;
		changedChunks.clear();
		rebased = nodes.size() > bodyCapacity || edges.size() > rowCapacity;
		if(rebased)
		{
			if(nodes.size() > bodyCapacity) bodyCapacity = PxMax(nodes.size(),bodyCapacity+bodyCapacity/2);
			if(edges.size() > rowCapacity) rowCapacity = PxMax(edges.size(),rowCapacity+rowCapacity/2);
			// Align every table start to 64 words (256 bytes) so both 16-byte
			// chunk patches and Vulkan storage-buffer descriptor offsets are valid.
			const auto alignWords = [](PxU32 w) { return (w + 63u) & ~63u; };
			const PxU64 total = PxU64(bodyCapacity)*3+PxU64(rowCapacity)*4+3ull*(rowCapacity/(SmallRows+1))+700;
			if(total > PX_MAX_U32) return false;
			offsetIndex = 0;
			incidentIndex = alignWords(bodyCapacity+1);
			blockIndex = alignWords(incidentIndex+2*rowCapacity);
			colorIndex = alignWords(blockIndex+bodyCapacity);
			tileIndex = alignWords(colorIndex+129);
			rowColorIndex = alignWords(tileIndex+3*(rowCapacity/(SmallRows+1)));
			orderIndex = alignWords(rowColorIndex+rowCapacity);
			islandIndex = alignWords(orderIndex+rowCapacity);
			words.resize(alignWords(islandIndex+bodyCapacity+4),0);
			marked.resize(words.size()/4,0);
		}
		primal.clear(); colors.clear();
		PxU32 incident = 0;
		for(PxU32 b = 0; b < nodes.size(); ++b)
		{
			auto& n = nodes[b];
			put(offsetIndex+b,incident);
			if(rebased || n.incidentStart != incident)
				for(PxU32 j = 0; j < n.incident.size(); ++j) put(incidentIndex+incident+j,n.incident[j]);
			n.incidentStart = incident;
			incident += n.incident.size();
			if(primal.size() <= n.color+1) primal.resize(n.color+2,0);
			++primal[n.color+1];
			if(n.componentRows.size() > maxTileCap)
			{
				if(colors.size() <= n.rowColors) colors.resize(n.rowColors+1,0);
				for(const auto& run : n.runs) colors[run.color+1] += run.end-run.first;
			}
		}
		put(offsetIndex+nodes.size(),incident);
		for(PxU32 i = 1; i < primal.size(); ++i) primal[i] += primal[i-1];
		PxArray<PxU32> cursor(primal);
		smallIslands = smallEnd = tileCount = maxTileRows = 0;
		for(PxU32 b = 0; b < nodes.size(); ++b)
		{
			auto& n = nodes[b];
			put(blockIndex+cursor[n.color]++,b);
			if(n.componentRows.empty() || n.componentRows.size() > SmallRows) continue;
			put(islandIndex+smallIslands++,smallEnd);
			place(n,smallEnd);
			smallEnd += n.componentRows.size();
		}
		put(islandIndex+smallIslands,smallEnd);
		multiBegin = smallEnd;
		for(auto& n : nodes) if(n.componentRows.size() > SmallRows && n.componentRows.size() <= maxTileCap)
		{
			maxTileRows = PxMax(maxTileRows,n.componentRows.size());
			const PxU32 at = tileIndex+3*tileCount++;
			put(at,multiBegin); put(at+1,multiBegin+n.componentRows.size()); put(at+2,n.rowColors);
			if(rebased || n.orderStart == PX_MAX_U32)
				for(PxU32 r : n.componentRows) put(rowColorIndex+r,edgeColor[r]);
			place(n,multiBegin);
			multiBegin += n.componentRows.size();
		}
		maxMultiWidth = 0;
		for(PxU32 width : colors) maxMultiWidth = PxMax(maxMultiWidth,width);
		if(colors.empty()) return true;
		colors[0] = multiBegin;
		for(PxU32 i = 1; i < colors.size(); ++i) colors[i] += colors[i-1];
		for(PxU32 i = 0; i < colors.size(); ++i) put(colorIndex+i,colors[i]);
		cursor = colors;
		for(auto& n : nodes) if(n.componentRows.size() > maxTileCap)
			for(auto& run : n.runs)
			{
				const PxU32 dest = cursor[run.color];
				if(rebased || run.destination != dest)
					for(PxU32 j = run.first; j < run.end; ++j) put(orderIndex+dest+j-run.first,n.componentRows[j]);
				run.destination = dest;
				cursor[run.color] += run.end-run.first;
			}
		return true;
	}
};
} }
#endif
