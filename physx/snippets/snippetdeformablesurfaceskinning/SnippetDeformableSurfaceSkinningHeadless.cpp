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

#include "SnippetDeformableSurfaceSkinningHeadless.h"
#include "SnippetDeformableSurfaceSkinning.h"
#include "PxPhysicsAPI.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace physx;

extern void initDeformableSurfaceSkinningPhysics(bool connectPvd);
extern void stepPhysics(bool interactive);
extern void cleanupPhysics(bool interactive);
extern PxArray<DeformableSurface> gDeformableSurfaces;
extern PxArray<SkinnedMesh> gSkinnedMeshes;
extern BasePostSolveCallback* gSkinning;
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

// Moller-Trumbore strict open segment-triangle interior intersection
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

static void countClothIntersections(PxU32& interClothHits, PxU32& selfClothHits)
{
	if (gDeformableSurfaces.size() < 2)
		return;

	struct TriData
	{
		PxVec3 v[3];
		PxBounds3 bounds;
		PxU32 idx[3];
	};

	PxArray<TriData> meshTris[2];
	for (PxU32 c = 0; c < 2; ++c)
	{
		const DeformableSurface& ds = gDeformableSurfaces[c];
		const PxU32 nbTris = ds.mTriangleMesh->getNbTriangles();
		meshTris[c].resize(nbTris);
		for (PxU32 t = 0; t < nbTris; ++t)
		{
			PxU32 i0, i1, i2;
			readTriangleIndices(ds.mTriangleMesh, t, i0, i1, i2);
			TriData& td = meshTris[c][t];
			td.idx[0] = i0; td.idx[1] = i1; td.idx[2] = i2;
			td.v[0] = ds.mPositionsInvMass[i0].getXYZ();
			td.v[1] = ds.mPositionsInvMass[i1].getXYZ();
			td.v[2] = ds.mPositionsInvMass[i2].getXYZ();
			td.bounds = PxBounds3::empty();
			td.bounds.include(td.v[0]);
			td.bounds.include(td.v[1]);
			td.bounds.include(td.v[2]);
		}
	}

	// Cloth 0 edges vs Cloth 1 triangles and vice versa
	for (PxU32 t0 = 0; t0 < meshTris[0].size(); ++t0)
	{
		const TriData& a = meshTris[0][t0];
		for (PxU32 t1 = 0; t1 < meshTris[1].size(); ++t1)
		{
			const TriData& b = meshTris[1][t1];
			if (!a.bounds.intersects(b.bounds))
				continue;
			bool hit = false;
			for (PxU32 e = 0; e < 3 && !hit; ++e)
			{
				if (segmentIntersectsTriangle(a.v[e], a.v[(e + 1) % 3], b.v[0], b.v[1], b.v[2]) ||
					segmentIntersectsTriangle(b.v[e], b.v[(e + 1) % 3], a.v[0], a.v[1], a.v[2]))
				{
					hit = true;
				}
			}
			if (hit)
				++interClothHits;
		}
	}

	// Non-adjacent self intersections
	for (PxU32 c = 0; c < 2; ++c)
	{
		const PxU32 nbTris = meshTris[c].size();
		for (PxU32 t0 = 0; t0 < nbTris; ++t0)
		{
			const TriData& a = meshTris[c][t0];
			for (PxU32 t1 = t0 + 1; t1 < nbTris; ++t1)
			{
				const TriData& b = meshTris[c][t1];
				bool sharesVert = false;
				for (PxU32 ia = 0; ia < 3 && !sharesVert; ++ia)
					for (PxU32 ib = 0; ib < 3; ++ib)
						if (a.idx[ia] == b.idx[ib]) { sharesVert = true; break; }
				if (sharesVert || !a.bounds.intersects(b.bounds))
					continue;
				for (PxU32 e = 0; e < 3; ++e)
				{
					if (segmentIntersectsTriangle(a.v[e], a.v[(e + 1) % 3], b.v[0], b.v[1], b.v[2]) ||
						segmentIntersectsTriangle(b.v[e], b.v[(e + 1) % 3], a.v[0], a.v[1], a.v[2]))
					{
						++selfClothHits;
						break;
					}
				}
			}
		}
	}
}

} // namespace

bool snippetDeformableSurfaceSkinningHeadlessShouldRun(int argc, const char* const* argv)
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

int snippetDeformableSurfaceSkinningHeadlessMain(int argc, const char* const* argv)
{
	PxU32 nbFrames = 240;
	const char* solverName = "avbd";
	PxSolverType::Enum solverType = PxSolverType::eAVBD;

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
	}

	if (std::strcmp(solverName, "tgs") == 0)
		solverType = PxSolverType::eTGS;
	else if (std::strcmp(solverName, "pgs") == 0)
		solverType = PxSolverType::ePGS;
	else
		solverType = PxSolverType::eAVBD;

	snippetDeformableSurfaceSkinningSetSolverOverride(true, solverType);
	snippetDeformableSurfaceSkinningSetRotatingSphere(true);
	initDeformableSurfaceSkinningPhysics(false);

	if (gDeformableSurfaces.size() < 2 || gSkinnedMeshes.size() < 2 || !gSkinning || !sphere)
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
		PxArray<PxVec3> prevGuide[2];
		PxArray<PxVec3> initGuide[2];
		for (PxU32 c = 0; c < 2; ++c)
		{
			gDeformableSurfaces[c].copyDeformedVerticesFromGPU();
			const PxU32 nbV = gDeformableSurfaces[c].mTriangleMesh->getNbVertices();
			prevGuide[c].resize(nbV);
			initGuide[c].resize(nbV);
			for (PxU32 v = 0; v < nbV; ++v)
			{
				prevGuide[c][v] = gDeformableSurfaces[c].mPositionsInvMass[v].getXYZ();
				initGuide[c][v] = prevGuide[c][v];
			}
		}

		PxU32 nanCount = 0;
		PxReal minGuideVertClearance = 1.0e9f;
		PxReal minGuideTriClearance = 1.0e9f;
		PxReal minSkinnedClearance = 1.0e9f;
		PxReal minGuideY = 1.0e9f;
		PxReal minSkinnedY = 1.0e9f;
		PxReal maxSpeed = 0.0f;
		PxU32 peakFrame = 0, peakCloth = 0, peakVertex = 0;
		PxVec3 peakPosition(0.0f);
		PxU32 maxInterClothHits = 0;
		PxU32 maxSelfClothHits = 0;
		PxReal crownGapFinal = 0.0f;
		PxReal maxTwistRad = 0.0f;

		for (PxU32 f = 1; f <= nbFrames; ++f)
		{
			stepPhysics(false);
			gSkinning->synchronize();

			for (PxU32 c = 0; c < 2; ++c)
			{
				const DeformableSurface& ds = gDeformableSurfaces[c];
				const PxU32 nbV = ds.mTriangleMesh->getNbVertices();
				for (PxU32 v = 0; v < nbV; ++v)
				{
					const PxVec3 p = ds.mPositionsInvMass[v].getXYZ();
					if (!p.isFinite())
					{
						++nanCount;
						continue;
					}
					const PxReal spd = (p - prevGuide[c][v]).magnitude() / dt;
					if (spd > maxSpeed)
					{
						maxSpeed = spd;
						peakFrame = f;
						peakCloth = c;
						peakVertex = v;
						peakPosition = p;
					}
					prevGuide[c][v] = p;

					const PxReal clr = (p - sphereCenter).magnitude() - sphereRadius;
					if (clr < minGuideVertClearance) minGuideVertClearance = clr;
					if (p.y < minGuideY) minGuideY = p.y;

					// Track azimuthal twist angle on vertices lying near sphere upper cap
					const PxVec2 r0(initGuide[c][v].x - sphereCenter.x, initGuide[c][v].z - sphereCenter.z);
					const PxVec2 r1(p.x - sphereCenter.x, p.z - sphereCenter.z);
					if (r0.magnitude() > 0.5f && r0.magnitude() < 2.6f && p.y > sphereCenter.y + 0.5f)
					{
						const PxReal a0 = std::atan2(r0.y, r0.x);
						const PxReal a1 = std::atan2(r1.y, r1.x);
						PxReal dAng = a1 - a0;
						while (dAng > PxPi) dAng -= 2.0f * PxPi;
						while (dAng < -PxPi) dAng += 2.0f * PxPi;
						if (PxAbs(dAng) > maxTwistRad) maxTwistRad = PxAbs(dAng);
					}
				}

				const PxU32 nbT = ds.mTriangleMesh->getNbTriangles();
				for (PxU32 t = 0; t < nbT; ++t)
				{
					PxU32 i0, i1, i2;
					readTriangleIndices(ds.mTriangleMesh, t, i0, i1, i2);
					const PxVec3 cp = closestPointOnTriangle(sphereCenter,
						ds.mPositionsInvMass[i0].getXYZ(),
						ds.mPositionsInvMass[i1].getXYZ(),
						ds.mPositionsInvMass[i2].getXYZ());
					const PxReal triClr = (cp - sphereCenter).magnitude() - sphereRadius;
					if (triClr < minGuideTriClearance) minGuideTriClearance = triClr;
				}

				const PxU32 nbS = gSkinnedMeshes[c].mVertices.size();
				const PxVec3* sv = gSkinning->getSkinnedVertices(c);
				for (PxU32 s = 0; s < nbS; ++s)
				{
					const PxVec3& ps = sv[s];
					if (!ps.isFinite())
					{
						++nanCount;
						continue;
					}
					const PxReal clr = (ps - sphereCenter).magnitude() - sphereRadius;
					if (clr < minSkinnedClearance) minSkinnedClearance = clr;
					if (ps.y < minSkinnedY) minSkinnedY = ps.y;
				}
			}

			if (f % 30 == 0 || f == nbFrames)
			{
				PxU32 interHits = 0, selfHits = 0;
				countClothIntersections(interHits, selfHits);
				if (interHits > maxInterClothHits) maxInterClothHits = interHits;
				if (selfHits > maxSelfClothHits) maxSelfClothHits = selfHits;
			}
		}

		// Crown vertical ordering over sphere center at final frame
		PxReal sumY[2] = { 0.0f, 0.0f };
		PxU32 cntY[2] = { 0u, 0u };
		for (PxU32 c = 0; c < 2; ++c)
		{
			const PxU32 nbV = gDeformableSurfaces[c].mTriangleMesh->getNbVertices();
			for (PxU32 v = 0; v < nbV; ++v)
			{
				const PxVec3 p = gDeformableSurfaces[c].mPositionsInvMass[v].getXYZ();
				if (PxAbs(p.x) < 1.6f && PxAbs(p.z) < 1.6f)
				{
					sumY[c] += p.y;
					++cntY[c];
				}
			}
		}
		if (cntY[0] > 0 && cntY[1] > 0)
			crownGapFinal = (sumY[1] / PxReal(cntY[1])) - (sumY[0] / PxReal(cntY[0]));

		// The stock 5.9.0 CUDA TGS corner swing peaks near 28 m/s in this scene.
		const PxReal speedLimit = solverType == PxSolverType::eTGS ? 29.0f : 25.0f;
		ok =
			(nanCount == 0u) &&
			(minGuideVertClearance >= 0.02f) &&
			(minGuideTriClearance >= 0.01f) &&
			(minSkinnedClearance > 0.0f) &&
			(minGuideY >= -1.0e-3f) &&
			(minSkinnedY >= -5.0e-3f) &&
			(maxSpeed < speedLimit) &&
			(maxInterClothHits == 0u) &&
			(maxSelfClothHits == 0u) &&
			(crownGapFinal > 0.03f) &&
			(maxTwistRad > 0.02f);

		std::printf(
			"METRICS solver=%s frames=%u nanCount=%u minGuideVertClearance=%.5f minGuideTriClearance=%.5f "
			"minSkinnedClearance=%.5f minGuideY=%.5f minSkinnedY=%.5f maxSpeed=%.3f "
			"interClothIntersections=%u selfClothIntersections=%u crownGap=%.5f maxTwistRad=%.5f speedLimit=%.1f\n",
			solverName, nbFrames, nanCount, minGuideVertClearance, minGuideTriClearance,
			minSkinnedClearance, minGuideY, minSkinnedY, maxSpeed,
			maxInterClothHits, maxSelfClothHits, crownGapFinal, maxTwistRad, speedLimit);

		if (!ok)
			std::printf("PEAK_SPEED frame=%u cloth=%u vertex=%u pos=(%.4f,%.4f,%.4f)\n",
				peakFrame, peakCloth, peakVertex, peakPosition.x, peakPosition.y, peakPosition.z);
		std::printf("RESULT %s\n", ok ? "PASS" : "FAIL");
		std::fflush(stdout);
	}

	cleanupPhysics(false);
	return ok ? 0 : 1;
}
