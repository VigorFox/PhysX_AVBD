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

#include "SnippetDeformableSurfaceHeadless.h"
#include "SnippetDeformableSurface.h"
#include "PxPhysicsAPI.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace physx;

extern void initDeformableSurfacePhysics(bool connectPvd);
extern void stepPhysics(bool interactive);
extern void cleanupPhysics(bool interactive);
extern PxArray<TestSurface> gTestSurfaces;
extern PxRigidDynamic* sphere;

namespace
{

static bool hasEnvFlag(const char* name)
{
	const char* v = std::getenv(name);
	return v && v[0] && std::strcmp(v, "0") != 0;
}

static PxVec3 closestPointOnTriangle(const PxVec3& p, const PxVec3& a, const PxVec3& b, const PxVec3& c)
{
	const PxVec3 ab = b - a, ac = c - a, ap = p - a;
	const PxReal d1 = ab.dot(ap), d2 = ac.dot(ap);
	if (d1 <= 0.0f && d2 <= 0.0f) return a;
	const PxVec3 bp = p - b;
	const PxReal d3 = ab.dot(bp), d4 = ac.dot(bp);
	if (d3 >= 0.0f && d4 <= d3) return b;
	const PxReal vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
		return a + ab * (d1 / PxMax(1.0e-20f, d1 - d3));
	const PxVec3 cp = p - c;
	const PxReal d5 = ab.dot(cp), d6 = ac.dot(cp);
	if (d6 >= 0.0f && d5 <= d6) return c;
	const PxReal vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
		return a + ac * (d2 / PxMax(1.0e-20f, d2 - d6));
	const PxReal va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
		return b + (c - b) * ((d4 - d3) / PxMax(1.0e-20f, (d4 - d3) + (d5 - d6)));
	const PxReal denom = 1.0f / PxMax(1.0e-20f, va + vb + vc);
	return a + ab * (vb * denom) + ac * (vc * denom);
}

static bool segmentIntersectsTriangle(const PxVec3& p0, const PxVec3& p1,
									  const PxVec3& v0, const PxVec3& v1, const PxVec3& v2)
{
	const PxVec3 dir = p1 - p0;
	const PxVec3 e1 = v1 - v0;
	const PxVec3 e2 = v2 - v0;
	const PxVec3 pvec = dir.cross(e2);
	const PxReal det = e1.dot(pvec);
	if (PxAbs(det) < 1.0e-8f)
		return false;
	const PxReal invDet = 1.0f / det;
	const PxVec3 tvec = p0 - v0;
	const PxReal u = tvec.dot(pvec) * invDet;
	if (u < 1.0e-4f || u > 1.0f - 1.0e-4f)
		return false;
	const PxVec3 qvec = tvec.cross(e1);
	const PxReal v = dir.dot(qvec) * invDet;
	if (v < 1.0e-4f || (u + v) > 1.0f - 1.0e-4f)
		return false;
	const PxReal t = e2.dot(qvec) * invDet;
	return t > 1.0e-4f && t < 1.0f - 1.0e-4f;
}

static void readTriangleIndices(const PxTriangleMesh* mesh, PxU32 triIdx, PxU32& i0, PxU32& i1, PxU32& i2)
{
	if (mesh->getTriangleMeshFlags() & PxTriangleMeshFlag::e16_BIT_INDICES)
	{
		const PxU16* tris = reinterpret_cast<const PxU16*>(mesh->getTriangles());
		i0 = tris[3 * triIdx + 0];
		i1 = tris[3 * triIdx + 1];
		i2 = tris[3 * triIdx + 2];
	}
	else
	{
		const PxU32* tris = reinterpret_cast<const PxU32*>(mesh->getTriangles());
		i0 = tris[3 * triIdx + 0];
		i1 = tris[3 * triIdx + 1];
		i2 = tris[3 * triIdx + 2];
	}
}

// Match the material-space sampling in SnippetDeformableSurfaceAVBD.
// Select vertices once at rest so that the ring follows the cloth as it spins.
struct SurfaceTrajectory
{
	PxArray<PxU32> rim, ring;
	double restArea = 0.0;

	static double area(const PxTriangleMesh* mesh, const PxArray<PxVec3>& x)
	{
		double sum = 0.0;
		for (PxU32 i=0; i<mesh->getNbTriangles(); ++i)
		{
			PxU32 a,b,c;
			readTriangleIndices(mesh,i,a,b,c);
			sum += (x[b]-x[a]).cross(x[c]-x[a]).magnitude();
		}
		return 0.5*sum;
	}

	void build(const PxTriangleMesh* mesh, const PxArray<PxVec3>& x, const PxVec3& center)
	{
		PxBounds3 bounds = PxBounds3::empty();
		for (PxU32 i=0; i<x.size(); ++i) bounds.include(x[i]);
		for (PxU32 i=0; i<x.size(); ++i)
		{
			if (x[i].x==bounds.minimum.x || x[i].x==bounds.maximum.x ||
				x[i].z==bounds.minimum.z || x[i].z==bounds.maximum.z) rim.pushBack(i);
			const PxVec3 r = x[i]-center;
			const double r2 = double(r.x)*r.x + double(r.z)*r.z;
			if (r2>1.0 && r2<6.25) ring.pushBack(i);
		}
		restArea = area(mesh,x);
	}

	void report(PxU32 frame, PxReal dt, const PxTriangleMesh* mesh, const PxVec3& center,
		const PxArray<PxVec3>& start, const PxArray<PxVec3>& current) const
	{
		double y = 0.0, sine = 0.0, cosine = 0.0;
		for (PxU32 i=0; i<rim.size(); ++i) y += current[rim[i]].y;
		PxU32 valid = 0;
		for (PxU32 i=0; i<ring.size(); ++i)
		{
			const PxVec3 a = start[ring[i]]-center, b = current[ring[i]]-center;
			const double len = std::hypot(double(a.x),double(a.z))*std::hypot(double(b.x),double(b.z));
			if (len==0.0) continue;
			sine += (double(a.z)*b.x-double(a.x)*b.z)/len;
			cosine += (double(a.x)*b.x+double(a.z)*b.z)/len;
			++valid;
		}
		std::printf("[ROTATING_SPHERE_TRAJECTORY] frame=%u time=%.6f rimNodes=%u rimY=%.8g "
			"ringNodes=%u signedRingRad=%.8g ringCoherence=%.8g areaRatio=%.8g\n",
			frame, double(frame)*dt, rim.size(), y/rim.size(), valid, std::atan2(sine,cosine),
			valid ? std::hypot(sine,cosine)/valid : 0.0, area(mesh,current)/restArea);
	}
};

// Optional landing diagnostics derive the rim from mesh incidence.
// A turn over 90 degrees describes the shape only. It does not classify
// a fold as an intersection or impose a new physics gate.
struct LandingAudit
{
	struct Edge { PxU32 a, b; PxReal invLength; };
	struct Neighbors { PxU32 v[2]; PxU32 count; };
	PxArray<Edge> edges;
	PxArray<Neighbors> rim;
	PxArray<PxReal> ratios;
	PxArray<PxReal> capGap;
	PxArray<PxU32> capParent;
	struct LevelEdge { PxU32 a, b; PxReal level; };
	PxArray<LevelEdge> capEdges;

	void build(const TestSurface& surf, const PxArray<PxVec3>& rest)
	{
		PxArray<PxU64> keys;
		rim.resize(rest.size(), Neighbors{});
		for (PxU32 t = 0; t < surf.mTriangleMesh->getNbTriangles(); ++t)
		{
			PxU32 tri[3];
			readTriangleIndices(surf.mTriangleMesh, t, tri[0], tri[1], tri[2]);
			for (PxU32 k = 0; k < 3; ++k)
			{
				const PxU32 a = tri[k], b = tri[(k+1)%3];
				keys.pushBack((PxU64(PxMin(a,b)) << 32) | PxMax(a,b));
			}
		}
		std::sort(keys.begin(), keys.end());
		for (PxU32 i = 0; i < keys.size();)
		{
			const PxU32 a = PxU32(keys[i] >> 32), b = PxU32(keys[i]);
			const PxReal length = (rest[b]-rest[a]).magnitude();
			if (length > 0) edges.pushBack(Edge{a,b,1.f/length});
			PxU32 j = i+1;
			while (j < keys.size() && keys[j] == keys[i]) ++j;
			if (j == i+1)
			{
				if (rim[a].count < 2) rim[a].v[rim[a].count] = b;
				if (rim[b].count < 2) rim[b].v[rim[b].count] = a;
				++rim[a].count;
				++rim[b].count;
			}
			i = j;
		}
		ratios.resize(edges.size());
	}

	PxU32 capRoot(PxU32 i)
	{
		while (capParent[i] != i)
		{
			capParent[i] = capParent[capParent[i]];
			i = capParent[i];
		}
		return i;
	}

	// The material ring can rotate smoothly even with a sharp crease on the
	// support. Measure the current upper cap, independent of vertex ordering.
	void reportCap(const TestSurface& surf, PxU32 frame, const PxVec3& center, PxReal radius)
	{
		const auto* p = surf.mPositionsInvMass;
		const PxReal rest = surf.mDeformableSurface->getShape()->getRestOffset();
		PxU32 samples = 0;
		PxReal maxGap = -PX_MAX_F32, maxSlope2 = 0.f;
		const PxU32 outside = rim.size();
		capGap.resize(outside);
		capParent.resize(outside+1);
		capParent[outside] = outside;
		capEdges.clear();
		for (PxU32 i = 0; i < outside; ++i)
		{
			const PxVec3 r = p[i].getXYZ() - center;
			capGap[i] = r.magnitude() - radius - rest;
			capParent[i] = outside;
			if (r.y <= 0.f || r.x*r.x + r.z*r.z >= 2.5f*2.5f)
				continue;
			capParent[i] = i;
			maxGap = PxMax(maxGap, capGap[i]);
			++samples;
		}
		for (PxU32 i = 0; i < edges.size(); ++i)
		{
			const Edge& e = edges[i];
			const PxU32 a = capParent[e.a], b = capParent[e.b];
			if (a == b)
				continue;
			capEdges.pushBack(LevelEdge{a, b, PxMin(capGap[e.a], capGap[e.b])});
			if (a == outside || b == outside)
				continue;
			const PxReal length2 = (p[e.b].getXYZ() - p[e.a].getXYZ()).magnitudeSquared();
			const PxReal dg = capGap[e.b] - capGap[e.a];
			if (length2 > 0.f)
				maxSlope2 = PxMax(maxSlope2, dg*dg/length2);
		}
		// Lower the gap level until each component connects to the exterior.
		// A fold extending in from the skirt may have a high absolute gap
		// but little height above its best path out of the cap.
		std::sort(capEdges.begin(), capEdges.end(),
			[](const LevelEdge& a, const LevelEdge& b) { return a.level > b.level; });
		PxReal maxPeak = 0.f;
		for (PxU32 i = 0; i < capEdges.size(); ++i)
		{
			const LevelEdge& edge = capEdges[i];
			PxU32 a = capRoot(edge.a), b = capRoot(edge.b);
			if (a == b) continue;
			if (b == outside || (a != outside && capGap[b] > capGap[a]))
				std::swap(a, b);
			if (a == outside)
				maxPeak = PxMax(maxPeak, capGap[b] - edge.level);
			capParent[b] = a;
		}
		std::printf("[SURFACE_CAP] frame=%u samples=%u maxGap=%.8g maxRadialSlope=%.8g maxPeak=%.8g\n",
			frame, samples, samples ? maxGap : 0.f, PxSqrt(maxSlope2), maxPeak);
	}

	void report(const TestSurface& surf, PxU32 frame, PxU32 intersections)
	{
		if (edges.empty()) return;
		const auto* p = surf.mPositionsInvMass;
		PxU32 turns = 0, rimCount = 0;
		PxReal rimMaxY = -PX_MAX_F32, rimSumY = 0;
		for (PxU32 i = 0; i < rim.size(); ++i)
		{
			const Neighbors& r = rim[i];
			if (r.count != 2) continue;
			++rimCount;
			rimMaxY = PxMax(rimMaxY, p[i].y);
			rimSumY += p[i].y;
			if ((p[r.v[0]].getXYZ()-p[i].getXYZ()).dot(p[r.v[1]].getXYZ()-p[i].getXYZ()) > 0)
				++turns;
		}
		for (PxU32 i = 0; i < edges.size(); ++i)
		{
			const Edge& e = edges[i];
			ratios[i] = (p[e.b].getXYZ()-p[e.a].getXYZ()).magnitude()*e.invLength;
		}
		const PxU32 k = PxU32(0.99*(ratios.size()-1));
		std::nth_element(ratios.begin(), ratios.begin()+k, ratios.end());
		std::printf("LANDING frame=%u uniqueEdgeP99=%.4f rimTurns=%u intersections=%u rimCount=%u rimMeanY=%.5f rimMaxY=%.5f\n",
			frame, ratios[k], turns, intersections, rimCount, rimCount ? rimSumY/rimCount : 0.f, rimCount ? rimMaxY : 0.f);
	}
};

static PxU32 hashCell(PxI32 ix, PxI32 iy, PxI32 iz, PxU32 bucketMask)
{
	const PxU32 h = PxU32(ix) * 73856093u ^ PxU32(iy) * 19349663u ^ PxU32(iz) * 83492791u;
	return h & bucketMask;
}

static PxU32 countSelfIntersectionsFast(
	const TestSurface& surf,
	PxU32 frameIdx,
	const PxArray<PxVec3>& initVerts,
	const PxArray<PxReal>& vertSpeeds,
	const PxVec3& sphereCenter,
	PxReal sphereRadius,
	bool debugHits)
{
	const PxU32 nbTris = surf.mTriangleMesh->getNbTriangles();
	if (nbTris < 2u)
		return 0u;

	struct TriData
	{
		PxVec3 v[3];
		PxBounds3 bounds;
		PxU32 idx[3];
	};

	PxArray<TriData> tris(nbTris);
	for (PxU32 t = 0; t < nbTris; ++t)
	{
		PxU32 i0, i1, i2;
		readTriangleIndices(surf.mTriangleMesh, t, i0, i1, i2);
		TriData& td = tris[t];
		td.idx[0] = i0; td.idx[1] = i1; td.idx[2] = i2;
		td.v[0] = surf.mPositionsInvMass[i0].getXYZ();
		td.v[1] = surf.mPositionsInvMass[i1].getXYZ();
		td.v[2] = surf.mPositionsInvMass[i2].getXYZ();
		td.bounds = PxBounds3::empty();
		td.bounds.include(td.v[0]);
		td.bounds.include(td.v[1]);
		td.bounds.include(td.v[2]);
	}

	static const PxU32 kNumBuckets = 65536u;
	static const PxU32 kBucketMask = kNumBuckets - 1u;
	const PxReal invCell = 1.0f / 0.12f;

	struct HashEntry
	{
		PxU32 triIdx;
		PxI32 next;
	};

	PxArray<PxI32> head(kNumBuckets, -1);
	PxArray<HashEntry> entries;
	entries.reserve(nbTris * 4u);

	for (PxU32 t = 0; t < nbTris; ++t)
	{
		const PxBounds3& b = tris[t].bounds;
		const PxI32 x0 = PxI32(std::floor(b.minimum.x * invCell));
		const PxI32 y0 = PxI32(std::floor(b.minimum.y * invCell));
		const PxI32 z0 = PxI32(std::floor(b.minimum.z * invCell));
		const PxI32 x1 = PxClamp(PxI32(std::floor(b.maximum.x * invCell)), x0, x0 + 4);
		const PxI32 y1 = PxClamp(PxI32(std::floor(b.maximum.y * invCell)), y0, y0 + 4);
		const PxI32 z1 = PxClamp(PxI32(std::floor(b.maximum.z * invCell)), z0, z0 + 4);
		for (PxI32 ix = x0; ix <= x1; ++ix)
		{
			for (PxI32 iy = y0; iy <= y1; ++iy)
			{
				for (PxI32 iz = z0; iz <= z1; ++iz)
				{
					const PxU32 bucket = hashCell(ix, iy, iz, kBucketMask);
					HashEntry he;
					he.triIdx = t;
					he.next = head[bucket];
					head[bucket] = PxI32(entries.size());
					entries.pushBack(he);
				}
			}
		}
	}

	PxArray<PxU32> seenEpoch(nbTris, 0xffffffffu);
	PxU32 selfHits = 0u;
	for (PxU32 t0 = 0; t0 < nbTris; ++t0)
	{
		const TriData& a = tris[t0];
		const PxBounds3& b = a.bounds;
		const PxI32 x0 = PxI32(std::floor(b.minimum.x * invCell));
		const PxI32 y0 = PxI32(std::floor(b.minimum.y * invCell));
		const PxI32 z0 = PxI32(std::floor(b.minimum.z * invCell));
		const PxI32 x1 = PxClamp(PxI32(std::floor(b.maximum.x * invCell)), x0, x0 + 4);
		const PxI32 y1 = PxClamp(PxI32(std::floor(b.maximum.y * invCell)), y0, y0 + 4);
		const PxI32 z1 = PxClamp(PxI32(std::floor(b.maximum.z * invCell)), z0, z0 + 4);
		for (PxI32 ix = x0; ix <= x1; ++ix)
		{
			for (PxI32 iy = y0; iy <= y1; ++iy)
			{
				for (PxI32 iz = z0; iz <= z1; ++iz)
				{
					const PxU32 bucket = hashCell(ix, iy, iz, kBucketMask);
					for (PxI32 eIdx = head[bucket]; eIdx >= 0; eIdx = entries[PxU32(eIdx)].next)
					{
						const PxU32 t1 = entries[PxU32(eIdx)].triIdx;
						if (t1 <= t0 || seenEpoch[t1] == t0)
							continue;
						seenEpoch[t1] = t0;

						const TriData& c = tris[t1];
						bool sharesVert = false;
						for (PxU32 ia = 0; ia < 3 && !sharesVert; ++ia)
							for (PxU32 ib = 0; ib < 3; ++ib)
								if (a.idx[ia] == c.idx[ib]) { sharesVert = true; break; }
						if (sharesVert || !a.bounds.intersects(c.bounds))
							continue;

						for (PxU32 e = 0; e < 3; ++e)
						{
							if (segmentIntersectsTriangle(a.v[e], a.v[(e + 1) % 3], c.v[0], c.v[1], c.v[2]) ||
								segmentIntersectsTriangle(c.v[e], c.v[(e + 1) % 3], a.v[0], a.v[1], a.v[2]))
							{
								++selfHits;
								if (debugHits && selfHits <= 8u)
								{
									const PxU32 nbV = surf.mTriangleMesh->getNbVertices();
									const PxU32 gridRes = PxMax<PxU32>(1u, PxU32(std::round(std::sqrt(double(nbV)))));
									PxReal minRest = 1.0e9f;
									for (PxU32 ia = 0; ia < 3u; ++ia)
									{
										for (PxU32 ib = 0; ib < 3u; ++ib)
										{
											const PxReal rd = (initVerts[a.idx[ia]] - initVerts[c.idx[ib]]).magnitude();
											if (rd < minRest) minRest = rd;
										}
									}
									const PxReal avgY = (a.v[0].y + a.v[1].y + a.v[2].y + c.v[0].y + c.v[1].y + c.v[2].y) / 6.0f;
									PxReal minSphClr = 1.0e9f;
									PxReal maxSpd = 0.0f;
									for (PxU32 k = 0; k < 3u; ++k)
									{
										minSphClr = PxMin(minSphClr, (a.v[k] - sphereCenter).magnitude() - sphereRadius);
										minSphClr = PxMin(minSphClr, (c.v[k] - sphereCenter).magnitude() - sphereRadius);
										if (!vertSpeeds.empty())
										{
											maxSpd = PxMax(maxSpd, vertSpeeds[a.idx[k]]);
											maxSpd = PxMax(maxSpd, vertSpeeds[c.idx[k]]);
										}
									}
									std::printf(
										"[SELF_HIT] f=%u hit=%u t0=%u(%u,%u,%u) t1=%u(%u,%u,%u) rc0=(%u,%u) rc1=(%u,%u) minRest=%.4f avgY=%.4f minSphClr=%.4f maxSpd=%.3f\n",
										frameIdx, selfHits,
										t0, a.idx[0], a.idx[1], a.idx[2],
										t1, c.idx[0], c.idx[1], c.idx[2],
										a.idx[0] / gridRes, a.idx[0] % gridRes,
										c.idx[0] / gridRes, c.idx[0] % gridRes,
										minRest, avgY, minSphClr, maxSpd);
									const PxU32 ac = segmentIntersectsTriangle(a.v[e], a.v[(e + 1) % 3], c.v[0], c.v[1], c.v[2]) ? 1u : 0u;
									const PxU32 ca = segmentIntersectsTriangle(c.v[e], c.v[(e + 1) % 3], a.v[0], a.v[1], a.v[2]) ? 1u : 0u;
									PxVec3 na = (a.v[1] - a.v[0]).cross(a.v[2] - a.v[0]);
									if (na.magnitudeSquared() > 1.0e-12f) na.normalize();
									PxVec3 nc = (c.v[1] - c.v[0]).cross(c.v[2] - c.v[0]);
									if (nc.magnitudeSquared() > 1.0e-12f) nc.normalize();
									PxReal minCurVV = 1.0e9f;
									for (PxU32 ia = 0; ia < 3u; ++ia)
										for (PxU32 ib = 0; ib < 3u; ++ib)
											minCurVV = PxMin(minCurVV, (a.v[ia] - c.v[ib]).magnitude());
									std::printf(
										"[SELF_HIT_GEOM] e=%u ac=%u ca=%u eA=(%.4f,%.4f,%.4f) eC=(%.4f,%.4f,%.4f) sC2A=(%.4f,%.4f,%.4f) sA2C=(%.4f,%.4f,%.4f) minCurVV=%.4f\n",
										e, ac, ca,
										(a.v[1] - a.v[0]).magnitude(), (a.v[2] - a.v[1]).magnitude(), (a.v[0] - a.v[2]).magnitude(),
										(c.v[1] - c.v[0]).magnitude(), (c.v[2] - c.v[1]).magnitude(), (c.v[0] - c.v[2]).magnitude(),
										(c.v[0] - a.v[0]).dot(na), (c.v[1] - a.v[0]).dot(na), (c.v[2] - a.v[0]).dot(na),
										(a.v[0] - c.v[0]).dot(nc), (a.v[1] - c.v[0]).dot(nc), (a.v[2] - c.v[0]).dot(nc),
										minCurVV);
								}
								break;
							}
						}
					}
				}
			}
		}
	}

	return selfHits;
}

} // namespace

bool snippetDeformableSurfaceHeadlessShouldRun(int argc, const char* const* argv)
{
	if (hasEnvFlag("PHYSX_SNIPPET_HEADLESS"))
		return true;
	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--headless") == 0)
			return true;
	}
	return false;
}

int snippetDeformableSurfaceHeadlessMain(int argc, const char* const* argv)
{
	PxU32 nbFrames = 180;
	const char* solverName = "tgs";
	const char* selfCollName = "ogc";
	bool useOgc = true;
	PxSolverType::Enum solverType = PxSolverType::eTGS;

	for (int i = 1; i < argc; ++i)
	{
		if (std::strncmp(argv[i], "--frames=", 9) == 0)
			nbFrames = PxU32(std::atoi(argv[i] + 9));
		else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
			nbFrames = PxU32(std::atoi(argv[++i]));
		else if (std::strncmp(argv[i], "--solver=", 9) == 0)
			solverName = argv[i] + 9;
		else if (std::strcmp(argv[i], "--solver") == 0 && i + 1 < argc)
			solverName = argv[++i];
		else if (std::strncmp(argv[i], "--self-collision=", 17) == 0)
			selfCollName = argv[i] + 17;
		else if (std::strcmp(argv[i], "--self-collision") == 0 && i + 1 < argc)
			selfCollName = argv[++i];
	}

	if (std::strcmp(solverName, "tgs") == 0)
		solverType = PxSolverType::eTGS;
	else if (std::strcmp(solverName, "pgs") == 0)
		solverType = PxSolverType::ePGS;
	else
		solverType = PxSolverType::eAVBD;

	useOgc = (std::strcmp(selfCollName, "native") != 0);

	snippetDeformableSurfaceSetSolverOverride(true, solverType);
	snippetDeformableSurfaceSetOgcSelfCollision(useOgc);
	initDeformableSurfacePhysics(false);

	if (gTestSurfaces.empty() || !sphere)
	{
		std::printf("RESULT FAIL reason=init_failed\n");
		cleanupPhysics(false);
		return 1;
	}

	const PxVec3 sphereCenter = sphere->getGlobalPose().p;
	const PxReal sphereRadius = 3.0f;
	const PxReal dt = 1.0f / 60.0f;

	bool ok = false;
	{
		TestSurface& surf = gTestSurfaces[0];
		surf.copyDeformedVerticesFromGPU();
		const PxU32 nbV = surf.mTriangleMesh->getNbVertices();
		const PxU32 nbT = surf.mTriangleMesh->getNbTriangles();
		const bool debugHits = hasEnvFlag("PXG_DEBUG_SELF_HITS");
		PxArray<PxVec3> prevVerts(nbV);
		PxArray<PxVec3> initVerts(nbV);
		PxArray<PxReal> vertSpeeds(debugHits ? nbV : 0u, 0.0f);
		for (PxU32 v = 0; v < nbV; ++v)
		{
			prevVerts[v] = surf.mPositionsInvMass[v].getXYZ();
			initVerts[v] = prevVerts[v];
		}

		const bool auditLanding = hasEnvFlag("PXG_CLOTH_LANDING_AUDIT");
		const bool trace = hasEnvFlag("PXG_CLOTH_TRAJECTORY");
		SurfaceTrajectory trajectory;
		if (trace) trajectory.build(surf.mTriangleMesh,initVerts,sphereCenter);
		LandingAudit landing;
		if (auditLanding || trace) landing.build(surf, initVerts);
		PxU32 nanCount = 0u;
		PxReal minVertClearance = 1.0e9f;
		PxReal minTriClearance = 1.0e9f;
		PxReal minY = 1.0e9f;
		PxReal maxY = -1.0e9f;
		PxReal maxSpeed = 0.0f;
		PxU32 maxSelfHits = 0u;
		PxU32 finalSelfHits = 0u;
		PxU32 selfChecks = 0u;
		PxReal maxTwistRad = 0.0f;
		PxReal maxAvgCapTwistRad = 0.0f;
		double totalStepMs = 0.0;

		for (PxU32 f = 1; f <= nbFrames; ++f)
		{
			const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
			stepPhysics(false);
			const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
			totalStepMs += std::chrono::duration<double, std::milli>(t1 - t0).count();

			PxReal frameMaxY = -1.0e9f;
			double capTwistSum = 0.0;
			PxU32 capTwistCnt = 0u;
			for (PxU32 v = 0; v < nbV; ++v)
			{
				const PxVec3 p = surf.mPositionsInvMass[v].getXYZ();
				if (!p.isFinite())
				{
					++nanCount;
					continue;
				}
				const PxReal spd = (p - prevVerts[v]).magnitude() / dt;
				if (spd > maxSpeed) maxSpeed = spd;
				if (debugHits) vertSpeeds[v] = spd;
				prevVerts[v] = p;

				const PxReal clr = (p - sphereCenter).magnitude() - sphereRadius;
				if (clr < minVertClearance) minVertClearance = clr;
				if (p.y < minY) minY = p.y;
				if (p.y > frameMaxY) frameMaxY = p.y;

				const PxVec2 r0(initVerts[v].x - sphereCenter.x, initVerts[v].z - sphereCenter.z);
				const PxVec2 r1(p.x - sphereCenter.x, p.z - sphereCenter.z);
				if (r0.magnitude() > 0.5f && r0.magnitude() < 2.6f && p.y > sphereCenter.y + 0.5f)
				{
					const PxReal a0 = std::atan2(r0.y, r0.x);
					const PxReal a1 = std::atan2(r1.y, r1.x);
					PxReal dAng = a1 - a0;
					while (dAng > PxPi) dAng -= 2.0f * PxPi;
					while (dAng < -PxPi) dAng += 2.0f * PxPi;
					if (PxAbs(dAng) > maxTwistRad) maxTwistRad = PxAbs(dAng);
					if (r0.magnitude() >= 0.8f && r0.magnitude() <= 2.5f && r1.magnitude() >= 0.5f && p.y > sphereCenter.y + 0.8f)
					{
						capTwistSum += double(PxAbs(dAng));
						++capTwistCnt;
					}
				}
			}
			if (capTwistCnt > 0u)
			{
				const PxReal avgCapTwist = PxReal(capTwistSum / double(capTwistCnt));
				if (avgCapTwist > maxAvgCapTwistRad) maxAvgCapTwistRad = avgCapTwist;
			}
			maxY = frameMaxY;
			if (trace && !nanCount) landing.reportCap(surf, f, sphereCenter, sphereRadius);
			if (trace && (f==1u || f==38u || f%15u==0u || f==nbFrames))
				trajectory.report(f,dt,surf.mTriangleMesh,sphereCenter,initVerts,prevVerts);

			const bool sampleLanding = auditLanding && f >= 80u && f <= 125u;
			if (debugHits || sampleLanding || f % 30 == 0 || f == nbFrames)
			{
				for (PxU32 t = 0; t < nbT; ++t)
				{
					PxU32 i0, i1, i2;
					readTriangleIndices(surf.mTriangleMesh, t, i0, i1, i2);
					const PxVec3 cp = closestPointOnTriangle(sphereCenter,
						surf.mPositionsInvMass[i0].getXYZ(),
						surf.mPositionsInvMass[i1].getXYZ(),
						surf.mPositionsInvMass[i2].getXYZ());
					const PxReal triClr = (cp - sphereCenter).magnitude() - sphereRadius;
					if (triClr < minTriClearance) minTriClearance = triClr;
				}

				const PxU32 hits = countSelfIntersectionsFast(surf, f, initVerts, vertSpeeds, sphereCenter, sphereRadius, debugHits);
				++selfChecks;
				if (sampleLanding) landing.report(surf, f, hits);
				if (hits > maxSelfHits) maxSelfHits = hits;
				if (f == nbFrames) finalSelfHits = hits;
			}
		}

		const double avgStepMs = (nbFrames > 0u) ? (totalStepMs / double(nbFrames)) : 0.0;

		PxArray<PxReal> edgeRatios;
		edgeRatios.reserve(nbT * 3u);
		double edgeRatioSum = 0.0;
		for (PxU32 t = 0; t < nbT; ++t)
		{
			PxU32 tri[3];
			readTriangleIndices(surf.mTriangleMesh, t, tri[0], tri[1], tri[2]);
			for (PxU32 e = 0; e < 3u; ++e)
			{
				const PxU32 a = tri[e];
				const PxU32 b = tri[(e + 1u) % 3u];
				const PxReal restL = (initVerts[b] - initVerts[a]).magnitude();
				if (restL > 1.0e-6f)
				{
					const PxReal defL = (surf.mPositionsInvMass[b].getXYZ() - surf.mPositionsInvMass[a].getXYZ()).magnitude();
					const PxReal ratio = defL / restL;
					edgeRatios.pushBack(ratio);
					edgeRatioSum += double(ratio);
				}
			}
		}
		PxReal avgEdgeRatio = 1.0f;
		PxReal p99EdgeRatio = 1.0f;
		if (!edgeRatios.empty())
		{
			avgEdgeRatio = PxReal(edgeRatioSum / double(edgeRatios.size()));
			std::sort(edgeRatios.begin(), edgeRatios.end());
			const PxU32 p99Idx = PxMin<PxU32>(edgeRatios.size() - 1u, (edgeRatios.size() * 99u) / 100u);
			p99EdgeRatio = edgeRatios[p99Idx];
		}

		PxReal midEdgeAvgR = 0.0f;
		PxReal midEdgeAvgY = 0.0f;
		const PxU32 gridRes = PxU32(std::round(std::sqrt(double(nbV))));
		if (gridRes >= 3u && gridRes * gridRes == nbV)
		{
			const PxU32 mid = gridRes / 2u;
			const PxU32 midIdx[4] = {
				mid,
				(gridRes - 1u) * gridRes + mid,
				mid * gridRes,
				mid * gridRes + (gridRes - 1u)
			};
			for (PxU32 k = 0; k < 4u; ++k)
			{
				const PxVec3 p = surf.mPositionsInvMass[midIdx[k]].getXYZ();
				const PxReal dx = p.x - sphereCenter.x;
				const PxReal dz = p.z - sphereCenter.z;
				midEdgeAvgR += PxSqrt(dx * dx + dz * dz);
				midEdgeAvgY += p.y;
			}
			midEdgeAvgR *= 0.25f;
			midEdgeAvgY *= 0.25f;
		}

		const bool fullDrapeCheck = (nbFrames >= 150u);
		const bool checkOgcClearance = useOgc && solverType == PxSolverType::eTGS;
		const PxReal maxP99EdgeRatio = (solverType == PxSolverType::eAVBD) ? 1.48f : 2.05f;
		ok =
			(nanCount == 0u) &&
			(!useOgc || (maxSelfHits == 0u)) &&
			(minVertClearance >= (checkOgcClearance ? 0.008f : 0.005f)) &&
			(minTriClearance > 0.0f) &&
			(minY >= (checkOgcClearance ? 0.009f : -1.0e-3f)) &&
			(maxSpeed < 25.0f) &&
			(!fullDrapeCheck || ((avgEdgeRatio <= 1.10f) && (p99EdgeRatio <= maxP99EdgeRatio) && (minY < 2.5f) && (maxTwistRad > 0.05f) && (maxAvgCapTwistRad >= 0.20f) && (midEdgeAvgR <= 4.80f) && (midEdgeAvgY >= 0.45f)));

		std::printf(
			"METRICS solver=%s selfCollision=%s frames=%u verts=%u tris=%u avgStepMs=%.3f nanCount=%u "
			"minVertClearance=%.5f minTriClearance=%.5f minY=%.5f maxY=%.5f maxSpeed=%.3f "
			"selfClothIntersections=%u finalSelfIntersections=%u maxTwistRad=%.5f maxAvgCapTwistRad=%.5f "
			"avgEdgeRatio=%.4f p99EdgeRatio=%.4f midEdgeAvgR=%.4f midEdgeAvgY=%.4f selfChecks=%u\n",
			solverName, useOgc ? "ogc" : "native", nbFrames, nbV, nbT, avgStepMs, nanCount,
			minVertClearance, minTriClearance, minY, maxY, maxSpeed,
			maxSelfHits, finalSelfHits, maxTwistRad, maxAvgCapTwistRad,
			avgEdgeRatio, p99EdgeRatio, midEdgeAvgR, midEdgeAvgY, selfChecks);

		std::printf("RESULT %s\n", ok ? "PASS" : "FAIL");
		std::fflush(stdout);
	}

	cleanupPhysics(false);
	return ok ? 0 : 1;
}
