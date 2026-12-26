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
// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.

#ifdef __EMSCRIPTEN__

#include "SnippetRender.h"
#include "SnippetCamera.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"

#include <emscripten.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace physx;

namespace
{
Snippets::Camera* gCamera = NULL;
KeyboardCallback gKbCb = NULL;
RenderCallback gRenderCb = NULL;
ExitCallback gExitCb = NULL;
PxU32 gScreenWidth = 1280;
PxU32 gScreenHeight = 720;

// Per-instance record layout (24 floats = 96 bytes):
// [0..15]  : 4x4 column-major world transform
// [16..18] : scale (sx, sy, sz)
// [19..21] : rgb color
// [22]     : primKind (0 = box, 1 = sphere, 2 = capsuleX cylinder) / or meshId for static meshes
// [23]     : flags (bit 0 = castShadow)
constexpr size_t kInstFloats = 24u;
std::vector<float> gPrimInstances;
std::vector<float> gMeshInstances;

// Dynamic triangles: [px, py, pz, nx, ny, nz, r, g, b] (9 floats / vertex)
std::vector<float> gDynTriVerts;
// Indexed dynamic triangles: [px, py, pz, nx, ny, nz, r, g, b] + u32 indices
std::vector<float> gDynIdxVerts;
std::vector<uint32_t> gDynTriIndices;

// Points: [x, y, z, radius, r, g, b] (7 floats / point)
std::vector<float> gPointVerts;

struct PointCloudBatch
{
	const float* ptr;
	uint32_t count;
	uint32_t strideFloats;
	float r, g, b, scale;
};
std::vector<PointCloudBatch> gPointBatches;

// Lines: [x, y, z, r, g, b] (6 floats / vertex, 2 verts per line)
std::vector<float> gLineVerts;
std::string gHudText;

// Software-backed SharedGLBuffer registry for PBF / SDF VBO callers.
struct SoftVboEntry
{
	uint8_t* ptr = NULL;
	size_t size = 0;
	PxCudaContextManager* ctxMgr = NULL;
	bool pinned = false;
};
GLuint gNextVboId = 1u;
std::unordered_map<GLuint, SoftVboEntry> gSoftVbos;

// Cached static convex/triangle meshes (pointer -> JS meshId).
uint32_t gNextMeshId = 1u;
std::unordered_map<const void*, uint32_t> gStaticMeshIds;

// Cached exterior boundary faces for tetrahedral meshes (3 indices per face).
std::unordered_map<const PxTetrahedronMesh*, std::vector<PxU32>> gTetBoundaryFaces;
std::vector<PxVec3> gNormalScratch;

float gFovDeg = 60.0f;
float gNearClip = 1.0f;
float gFarClip = 10000.0f;
bool gSyncCamPending = true;

EM_JS(void, pxWebConfigureViewer, (const char* titlePtr, float ex, float ey, float ez, float dx, float dy, float dz, float nearClip, float farClip, float fov), {
	const g = globalThis.__pxSnippetViewer;
	if (!g) return;
	const title = titlePtr ? UTF8ToString(Number(titlePtr)) : 'PhysX WebGPU Snippet';
	if (typeof g.configure === 'function') {
		g.configure(title, [ex, ey, ez], [dx, dy, dz], nearClip, farClip, fov);
	}
});

EM_JS(void, pxWebSyncCameraPose, (float ex, float ey, float ez, float dx, float dy, float dz), {
	const g = globalThis.__pxSnippetViewer;
	if (g && typeof g.setCameraPose === 'function') {
		g.setCameraPose([ex, ey, ez], [dx, dy, dz]);
	}
});

EM_JS(void, pxWebSetHudText, (const char* textPtr), {
	const g = globalThis.__pxSnippetViewer;
	if (g && typeof g.setHudText === 'function') {
		g.setHudText(textPtr ? UTF8ToString(Number(textPtr)) : '');
	}
});

EM_JS(void, pxWebRegisterStaticMesh, (uint32_t meshId, const float* vertsPtr, uint32_t vertCount), {
	const g = globalThis.__pxSnippetViewer;
	if (!g || typeof g.registerStaticMesh !== 'function') return;
	const base = Number(vertsPtr) / 4;
	const copy = new Float32Array(HEAPF32.subarray(base, base + vertCount * 6));
	g.registerStaticMesh(meshId >>> 0, copy, vertCount >>> 0);
});

EM_JS(void, pxWebResetPointBatches, (), {
	const g = globalThis.__pxSnippetViewer;
	if (g && typeof g.resetPointBatches === 'function') g.resetPointBatches();
});

EM_JS(void, pxWebPushPointBatch, (const float* ptr, uint32_t count, uint32_t strideFloats, float r, float g, float b, float scale), {
	const v = globalThis.__pxSnippetViewer;
	if (!v || typeof v.pushPointBatch !== 'function' || !ptr || !count) return;
	const base = Number(ptr) / 4;
	v.pushPointBatch(HEAPF32.subarray(base, base + (count >>> 0) * (strideFloats >>> 0)), count >>> 0, strideFloats >>> 0, r, g, b, scale);
});

EM_JS(void, pxWebSubmitFrameData, (
	const float* primPtr, uint32_t primCount,
	const float* meshPtr, uint32_t meshCount,
	const float* dynPtr, uint32_t dynVertCount,
	const float* dynIdxVertPtr, uint32_t dynIdxVertCount,
	const uint32_t* dynTriIdxPtr, uint32_t dynTriIdxCount,
	const float* ptPtr, uint32_t ptCount,
	const float* linePtr, uint32_t lineVertCount), {
	const g = globalThis.__pxSnippetViewer;
	if (!g || typeof g.submitFrame !== 'function') return;
	const sliceF = (p, count) => {
		if (!p || !count) return null;
		const b = Number(p) / 4;
		return HEAPF32.subarray(b, b + count);
	};
	const sliceU = (p, count) => {
		if (!p || !count) return null;
		const b = Number(p) >>> 2;
		return HEAPU32.subarray(b, b + count);
	};
	g.submitFrame(
		sliceF(primPtr, primCount * 24), primCount >>> 0,
		sliceF(meshPtr, meshCount * 24), meshCount >>> 0,
		sliceF(dynPtr, dynVertCount * 9), dynVertCount >>> 0,
		sliceF(dynIdxVertPtr, dynIdxVertCount * 9), dynIdxVertCount >>> 0,
		sliceU(dynTriIdxPtr, dynTriIdxCount), dynTriIdxCount >>> 0,
		sliceF(ptPtr, ptCount * 7), ptCount >>> 0,
		sliceF(linePtr, lineVertCount * 6), lineVertCount >>> 0);
});

EM_JS(void, pxWebPollInputsAndState, (float* outCam6, uint32_t* outFlags4, uint8_t* outKeys, uint32_t maxKeys), {
	const g = globalThis.__pxSnippetViewer;
	const fBase = Number(outCam6) / 4;
	const uBase = Number(outFlags4) >>> 2;
	if (!g || typeof g.pollInput !== 'function') {
		HEAPU32[uBase + 0] = 0; // camChanged
		HEAPU32[uBase + 1] = 1; // doStep
		HEAPU32[uBase + 2] = 0; // keyCount
		HEAPU32[uBase + 3] = 0; // quit
		HEAPU32[uBase + 4] = 1280;
		HEAPU32[uBase + 5] = 720;
		return;
	}
	const info = g.pollInput(maxKeys >>> 0);
	if (info.eye && info.dir) {
		HEAPF32[fBase + 0] = info.eye[0];
		HEAPF32[fBase + 1] = info.eye[1];
		HEAPF32[fBase + 2] = info.eye[2];
		HEAPF32[fBase + 3] = info.dir[0];
		HEAPF32[fBase + 4] = info.dir[1];
		HEAPF32[fBase + 5] = info.dir[2];
	}
	HEAPU32[uBase + 0] = info.camChanged ? 1 : 0;
	HEAPU32[uBase + 1] = info.doStep ? 1 : 0;
	const keys = info.keys || [];
	const kc = Math.min(keys.length, maxKeys >>> 0);
	const kBase = Number(outKeys);
	for (let i = 0; i < kc; ++i) {
		HEAPU8[kBase + i] = keys[i] & 0xFF;
	}
	HEAPU32[uBase + 2] = kc >>> 0;
	HEAPU32[uBase + 3] = info.quit ? 1 : 0;
	HEAPU32[uBase + 4] = (info.width || 1280) >>> 0;
	HEAPU32[uBase + 5] = (info.height || 720) >>> 0;
});

EM_JS(void, pxWebRenderSceneAndHud, (double stepMs, uint32_t frameIdx, uint32_t stepped), {
	const g = globalThis.__pxSnippetViewer;
	if (!g) return;
	if (typeof g.drawFrame === 'function') {
		g.drawFrame(stepMs, frameIdx >>> 0, stepped !== 0);
	}
});

EM_ASYNC_JS(int, pxWebWaitNextFrame, (), {
	if (globalThis.__pxSnippetViewer && typeof globalThis.__pxSnippetViewer.waitNextFrame === 'function') {
		return await globalThis.__pxSnippetViewer.waitNextFrame();
	}
	await new Promise((resolve) => requestAnimationFrame(() => resolve()));
	return 0;
});

void pushInstance(
	std::vector<float>& dst,
	const PxMat44& mat,
	const PxVec3& scale,
	const PxVec3& color,
	uint32_t kindOrId,
	bool castShadow)
{
	const size_t base = dst.size();
	dst.resize(base + kInstFloats);
	float* p = dst.data() + base;
	std::memcpy(p, &mat.column0.x, 16u * sizeof(float));
	p[16] = scale.x;
	p[17] = scale.y;
	p[18] = scale.z;
	p[19] = color.x;
	p[20] = color.y;
	p[21] = color.z;
	p[22] = static_cast<float>(kindOrId);
	p[23] = castShadow ? 1.0f : 0.0f;
}

PX_FORCE_INLINE void pushDynTriVert(const PxVec3& p, const PxVec3& n, const PxVec3& c)
{
	const float arr[9] = { p.x, p.y, p.z, n.x, n.y, n.z, c.x, c.y, c.z };
	gDynTriVerts.insert(gDynTriVerts.end(), arr, arr + 9);
}

uint32_t getOrRegisterConvexMesh(PxConvexMesh* mesh)
{
	auto it = gStaticMeshIds.find(mesh);
	if (it != gStaticMeshIds.end())
		return it->second;

	const PxU32 nbPolys = mesh->getNbPolygons();
	const PxU8* polygons = mesh->getIndexBuffer();
	const PxVec3* verts = mesh->getVertices();
	std::vector<float> triVerts;
	for (PxU32 i = 0; i < nbPolys; ++i)
	{
		PxHullPolygon data;
		mesh->getPolygonData(i, data);
		if (data.mNbVerts < 3)
			continue;
		const PxU32 nbTris = PxU32(data.mNbVerts - 2);
		const PxU8 vref0 = polygons[data.mIndexBase];
		for (PxU32 j = 0; j < nbTris; ++j)
		{
			const PxU8 vref1 = polygons[data.mIndexBase + j + 1];
			const PxU8 vref2 = polygons[data.mIndexBase + j + 2];
			const PxVec3& v0 = verts[vref0];
			const PxVec3& v1 = verts[vref1];
			const PxVec3& v2 = verts[vref2];
			PxVec3 n = (v1 - v0).cross(v2 - v0);
			const float len = n.magnitude();
			n = (len > 1e-6f) ? (n / len) : PxVec3(0.0f, 1.0f, 0.0f);
			const float chunk[18] = {
				v0.x, v0.y, v0.z, n.x, n.y, n.z,
				v1.x, v1.y, v1.z, n.x, n.y, n.z,
				v2.x, v2.y, v2.z, n.x, n.y, n.z,
			};
			triVerts.insert(triVerts.end(), chunk, chunk + 18);
		}
	}
	const uint32_t id = gNextMeshId++;
	const uint32_t vertCount = static_cast<uint32_t>(triVerts.size() / 6u);
	if (vertCount > 0u)
		pxWebRegisterStaticMesh(id, triVerts.data(), vertCount);
	gStaticMeshIds[mesh] = id;
	return id;
}

uint32_t getOrRegisterTriangleMesh(const PxTriangleMesh* mesh)
{
	auto it = gStaticMeshIds.find(mesh);
	if (it != gStaticMeshIds.end())
		return it->second;

	const PxU32 nbVerts = mesh->getNbVertices();
	const PxU32 triangleCount = mesh->getNbTriangles();
	const bool has16Bit = bool(mesh->getTriangleMeshFlags() & PxTriangleMeshFlag::e16_BIT_INDICES);
	const void* indexBuffer = mesh->getTriangles();
	const PxVec3* vertices = mesh->getVertices();
	const PxU32* intIdx = reinterpret_cast<const PxU32*>(indexBuffer);
	const PxU16* shortIdx = reinterpret_cast<const PxU16*>(indexBuffer);

	gNormalScratch.assign(nbVerts, PxVec3(0.0f));
	for (PxU32 i = 0; i < triangleCount; ++i)
	{
		const PxU32 i0 = has16Bit ? shortIdx[i * 3 + 0] : intIdx[i * 3 + 0];
		const PxU32 i1 = has16Bit ? shortIdx[i * 3 + 1] : intIdx[i * 3 + 1];
		const PxU32 i2 = has16Bit ? shortIdx[i * 3 + 2] : intIdx[i * 3 + 2];
		const PxVec3 fn = (vertices[i1] - vertices[i0]).cross(vertices[i2] - vertices[i0]);
		gNormalScratch[i0] += fn;
		gNormalScratch[i1] += fn;
		gNormalScratch[i2] += fn;
	}
	for (PxU32 v = 0; v < nbVerts; ++v)
	{
		const float len = gNormalScratch[v].magnitude();
		gNormalScratch[v] = (len > 1e-8f) ? (gNormalScratch[v] / len) : PxVec3(0.0f, 1.0f, 0.0f);
	}

	std::vector<float> triVerts;
	triVerts.reserve(size_t(triangleCount) * 18u);
	for (PxU32 i = 0; i < triangleCount; ++i)
	{
		const PxU32 i0 = has16Bit ? shortIdx[i * 3 + 0] : intIdx[i * 3 + 0];
		const PxU32 i1 = has16Bit ? shortIdx[i * 3 + 1] : intIdx[i * 3 + 1];
		const PxU32 i2 = has16Bit ? shortIdx[i * 3 + 2] : intIdx[i * 3 + 2];
		const PxVec3& v0 = vertices[i0];
		const PxVec3& v1 = vertices[i1];
		const PxVec3& v2 = vertices[i2];
		const PxVec3& n0 = gNormalScratch[i0];
		const PxVec3& n1 = gNormalScratch[i1];
		const PxVec3& n2 = gNormalScratch[i2];
		const float chunk[18] = {
			v0.x, v0.y, v0.z, n0.x, n0.y, n0.z,
			v1.x, v1.y, v1.z, n1.x, n1.y, n1.z,
			v2.x, v2.y, v2.z, n2.x, n2.y, n2.z,
		};
		triVerts.insert(triVerts.end(), chunk, chunk + 18);
	}

	const uint32_t id = gNextMeshId++;
	const uint32_t vertCount = static_cast<uint32_t>(triVerts.size() / 6u);
	if (vertCount > 0u)
		pxWebRegisterStaticMesh(id, triVerts.data(), vertCount);
	gStaticMeshIds[mesh] = id;
	return id;
}

const std::vector<PxU32>& getOrBuildTetBoundaryFaces(const PxTetrahedronMesh& mesh)
{
	auto it = gTetBoundaryFaces.find(&mesh);
	if (it != gTetBoundaryFaces.end())
		return it->second;

	struct FaceRec
	{
		uint64_t key;
		PxU32 a, b, c;
	};
	const PxU32 tetCount = mesh.getNbTetrahedrons();
	const bool has16Bit = bool(mesh.getTetrahedronMeshFlags() & PxTetrahedronMeshFlag::e16_BIT_INDICES);
	const void* indexBuffer = mesh.getTetrahedrons();
	const PxU32* intIdx = reinterpret_cast<const PxU32*>(indexBuffer);
	const PxU16* shortIdx = reinterpret_cast<const PxU16*>(indexBuffer);
	const int tetFaces[4][3] = { {0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3} };

	std::vector<FaceRec> faces;
	faces.reserve(size_t(tetCount) * 4u);
	for (PxU32 i = 0; i < tetCount; ++i)
	{
		PxU32 vref[4];
		if (has16Bit)
		{
			vref[0] = shortIdx[i * 4 + 0];
			vref[1] = shortIdx[i * 4 + 1];
			vref[2] = shortIdx[i * 4 + 2];
			vref[3] = shortIdx[i * 4 + 3];
		}
		else
		{
			vref[0] = intIdx[i * 4 + 0];
			vref[1] = intIdx[i * 4 + 1];
			vref[2] = intIdx[i * 4 + 2];
			vref[3] = intIdx[i * 4 + 3];
		}
		for (int j = 0; j < 4; ++j)
		{
			PxU32 s[3] = { vref[tetFaces[j][0]], vref[tetFaces[j][1]], vref[tetFaces[j][2]] };
			PxU32 t[3] = { s[0], s[1], s[2] };
			if (t[0] > t[1]) std::swap(t[0], t[1]);
			if (t[1] > t[2]) std::swap(t[1], t[2]);
			if (t[0] > t[1]) std::swap(t[0], t[1]);
			const uint64_t key = (uint64_t(t[0]) << 42) | (uint64_t(t[1]) << 21) | uint64_t(t[2]);
			faces.push_back({key, s[0], s[1], s[2]});
		}
	}
	std::sort(faces.begin(), faces.end(), [](const FaceRec& x, const FaceRec& y) { return x.key < y.key; });

	std::vector<PxU32> boundary;
	boundary.reserve(faces.size() / 2u * 3u);
	for (size_t i = 0; i < faces.size();)
	{
		size_t j = i + 1;
		while (j < faces.size() && faces[j].key == faces[i].key)
			++j;
		if (j == i + 1)
		{
			boundary.push_back(faces[i].a);
			boundary.push_back(faces[i].b);
			boundary.push_back(faces[i].c);
		}
		i = j;
	}
	return gTetBoundaryFaces.emplace(&mesh, std::move(boundary)).first->second;
}

void emitGeometryInstance(const PxGeometry& geom, const PxMat44& shapePose, const PxVec3& color, bool shadows)
{
	switch (geom.getType())
	{
		case PxGeometryType::eBOX:
		{
			const PxBoxGeometry& boxGeom = static_cast<const PxBoxGeometry&>(geom);
			pushInstance(gPrimInstances, shapePose, boxGeom.halfExtents, color, 0u, shadows);
			break;
		}
		case PxGeometryType::eSPHERE:
		{
			const PxSphereGeometry& sphereGeom = static_cast<const PxSphereGeometry&>(geom);
			const float r = sphereGeom.radius;
			pushInstance(gPrimInstances, shapePose, PxVec3(r, r, r), color, 1u, shadows);
			break;
		}
		case PxGeometryType::eCAPSULE:
		{
			const PxCapsuleGeometry& capGeom = static_cast<const PxCapsuleGeometry&>(geom);
			const float r = capGeom.radius;
			const float hh = capGeom.halfHeight;
			pushInstance(gPrimInstances, shapePose, PxVec3(hh, r, r), color, 2u, shadows);
			PxMat44 endPose = shapePose;
			endPose.column3 = shapePose.column3 + shapePose.column0 * hh;
			pushInstance(gPrimInstances, endPose, PxVec3(r, r, r), color, 1u, shadows);
			endPose.column3 = shapePose.column3 - shapePose.column0 * hh;
			pushInstance(gPrimInstances, endPose, PxVec3(r, r, r), color, 1u, shadows);
			break;
		}
		case PxGeometryType::eCONVEXMESH:
		{
			const PxConvexMeshGeometry& convexGeom = static_cast<const PxConvexMeshGeometry&>(geom);
			const uint32_t meshId = getOrRegisterConvexMesh(convexGeom.convexMesh);
			const PxMat44 scaleMat(convexGeom.scale.toMat33(), PxVec3(0.0f));
			pushInstance(gMeshInstances, shapePose * scaleMat, PxVec3(1.0f), color, meshId, shadows);
			break;
		}
		case PxGeometryType::eTRIANGLEMESH:
		{
			const PxTriangleMeshGeometry& triGeom = static_cast<const PxTriangleMeshGeometry&>(geom);
			const uint32_t meshId = getOrRegisterTriangleMesh(triGeom.triangleMesh);
			const PxMat44 scaleMat(triGeom.scale.toMat33(), PxVec3(0.0f));
			pushInstance(gMeshInstances, shapePose * scaleMat, PxVec3(1.0f), color, meshId, shadows);
			break;
		}
		case PxGeometryType::ePLANE:
		default:
			break;
	}
}
} // namespace

namespace Snippets
{

void setupDefault(const char* name, Camera* camera, KeyboardCallback kbcb, RenderCallback rdcb, ExitCallback excb)
{
	gCamera = camera;
	gKbCb = kbcb;
	gRenderCb = rdcb;
	gExitCb = excb;
	gSyncCamPending = true;

	const PxVec3 eye = camera ? camera->getEye() : PxVec3(15.0f, 15.0f, 15.0f);
	const PxVec3 dir = camera ? camera->getDir() : PxVec3(-0.6f, -0.3f, -0.7f);
	pxWebConfigureViewer(name, eye.x, eye.y, eye.z, dir.x, dir.y, dir.z, gNearClip, gFarClip, gFovDeg);
}

Camera* getCamera()
{
	return gCamera;
}

PxVec3 computeWorldRayF(float xs, float ys, const PxVec3& camDir)
{
	const float aspect = gScreenHeight ? (float(gScreenWidth) / float(gScreenHeight)) : (16.0f / 9.0f);
	const float tanHalfFov = std::tan(0.5f * gFovDeg * (PxPi / 180.0f));
	const float ndcX = (2.0f * (xs / float(PxMax<PxU32>(1u, gScreenWidth))) - 1.0f) * aspect * tanHalfFov;
	const float ndcY = (1.0f - 2.0f * (ys / float(PxMax<PxU32>(1u, gScreenHeight)))) * tanHalfFov;
	PxVec3 fwd = camDir.getNormalized();
	PxVec3 right = fwd.cross(PxVec3(0.0f, 1.0f, 0.0f));
	if (right.normalize() < 1e-5f)
		right = PxVec3(1.0f, 0.0f, 0.0f);
	PxVec3 up = right.cross(fwd);
	return (fwd + right * ndcX + up * ndcY).getNormalized();
}

PxU32 getScreenWidth() { return gScreenWidth; }
PxU32 getScreenHeight() { return gScreenHeight; }
void enableVSync(bool) {}

void startRender(const Camera*, float nearClip, float farClip, float fov, bool)
{
	gNearClip = nearClip;
	gFarClip = farClip;
	gFovDeg = fov;
	gPrimInstances.clear();
	gMeshInstances.clear();
	gDynTriVerts.clear();
	gDynIdxVerts.clear();
	gDynTriIndices.clear();
	gPointVerts.clear();
	gPointBatches.clear();
	gLineVerts.clear();
	gHudText.clear();
}

void finishRender()
{
	pxWebSetHudText(gHudText.c_str());
	pxWebResetPointBatches();
	for (size_t i = 0; i < gPointBatches.size(); ++i)
	{
		const PointCloudBatch& b = gPointBatches[i];
		pxWebPushPointBatch(b.ptr, b.count, b.strideFloats, b.r, b.g, b.b, b.scale);
	}
	const uint32_t primCount = static_cast<uint32_t>(gPrimInstances.size() / kInstFloats);
	const uint32_t meshCount = static_cast<uint32_t>(gMeshInstances.size() / kInstFloats);
	const uint32_t dynVertCount = static_cast<uint32_t>(gDynTriVerts.size() / 9u);
	const uint32_t dynIdxVertCount = static_cast<uint32_t>(gDynIdxVerts.size() / 9u);
	const uint32_t dynTriIdxCount = static_cast<uint32_t>(gDynTriIndices.size());
	const uint32_t ptCount = static_cast<uint32_t>(gPointVerts.size() / 7u);
	const uint32_t lineVertCount = static_cast<uint32_t>(gLineVerts.size() / 6u);
	pxWebSubmitFrameData(
		primCount ? gPrimInstances.data() : NULL, primCount,
		meshCount ? gMeshInstances.data() : NULL, meshCount,
		dynVertCount ? gDynTriVerts.data() : NULL, dynVertCount,
		dynIdxVertCount ? gDynIdxVerts.data() : NULL, dynIdxVertCount,
		dynTriIdxCount ? gDynTriIndices.data() : NULL, dynTriIdxCount,
		ptCount ? gPointVerts.data() : NULL, ptCount,
		lineVertCount ? gLineVerts.data() : NULL, lineVertCount);
}

void print(const char* text)
{
	if (!text || !text[0])
		return;
	if (!gHudText.empty())
		gHudText.push_back('\n');
	gHudText.append(text);
}
void initFPS() {}
void showFPS(int, const char*) {}

SharedGLBuffer::SharedGLBuffer() : cudaContextManager(NULL), vbo_res(NULL), devicePointer(NULL), vbo(0), size(0) {}
SharedGLBuffer::~SharedGLBuffer() { release(); }

void SharedGLBuffer::initialize(PxCudaContextManager* contextManager)
{
	cudaContextManager = contextManager;
}

void SharedGLBuffer::allocate(PxU32 sizeInBytes)
{
	release();
	vbo = gNextVboId++;
	size = sizeInBytes;
	if (sizeInBytes == 0)
		return;
	uint8_t* ptr = NULL;
	bool pinned = false;
	if (cudaContextManager && cudaContextManager->getCudaContext())
	{
		cudaContextManager->acquireContext();
		PxCudaContext* cudaContext = cudaContextManager->getCudaContext();
		if (cudaContext && cudaContext->memHostAlloc(reinterpret_cast<void**>(&ptr), sizeInBytes, 0) == 0 && ptr)
			pinned = true;
		else
			ptr = NULL;
		cudaContextManager->releaseContext();
	}
	if (!ptr)
	{
		ptr = static_cast<uint8_t*>(std::malloc(sizeInBytes));
		pinned = false;
	}
	if (ptr)
		std::memset(ptr, 0, sizeInBytes);
	SoftVboEntry& e = gSoftVbos[vbo];
	e.ptr = ptr;
	e.size = ptr ? sizeInBytes : 0;
	e.ctxMgr = cudaContextManager;
	e.pinned = pinned;
}

void SharedGLBuffer::release()
{
	if (vbo)
	{
		auto it = gSoftVbos.find(vbo);
		if (it != gSoftVbos.end())
		{
			if (it->second.ptr)
			{
				if (it->second.pinned && it->second.ctxMgr && it->second.ctxMgr->getCudaContext())
				{
					it->second.ctxMgr->acquireContext();
					it->second.ctxMgr->getCudaContext()->memFreeHost(it->second.ptr);
					it->second.ctxMgr->releaseContext();
				}
				else if (!it->second.pinned)
				{
					std::free(it->second.ptr);
				}
			}
			gSoftVbos.erase(it);
		}
		vbo = 0;
		size = 0;
	}
}

void* SharedGLBuffer::map()
{
	auto it = gSoftVbos.find(vbo);
	if (it == gSoftVbos.end() || !it->second.ptr || it->second.size == 0)
		return NULL;
	return it->second.ptr;
}

void SharedGLBuffer::unmap() {}

void renderDeformableVolume(PxDeformableVolume* deformableVolume, const PxVec4* deformedPositionsInvMass, bool, const PxVec3& color)
{
	if (!deformableVolume || !deformedPositionsInvMass)
		return;
	PxShape* shape = deformableVolume->getShape();
	if (!shape)
		return;
	const PxTetrahedronMeshGeometry& tetGeom = static_cast<const PxTetrahedronMeshGeometry&>(shape->getGeometry());
	const PxTetrahedronMesh& mesh = *tetGeom.tetrahedronMesh;
	const std::vector<PxU32>& boundary = getOrBuildTetBoundaryFaces(mesh);
	const PxU32 nbVerts = mesh.getNbVertices();

	gNormalScratch.assign(nbVerts, PxVec3(0.0f));
	for (size_t i = 0; i + 2 < boundary.size(); i += 3)
	{
		const PxU32 i0 = boundary[i + 0];
		const PxU32 i1 = boundary[i + 1];
		const PxU32 i2 = boundary[i + 2];
		const PxVec3 v0 = deformedPositionsInvMass[i0].getXYZ();
		const PxVec3 v1 = deformedPositionsInvMass[i1].getXYZ();
		const PxVec3 v2 = deformedPositionsInvMass[i2].getXYZ();
		const PxVec3 fn = (v1 - v0).cross(v2 - v0);
		gNormalScratch[i0] += fn;
		gNormalScratch[i1] += fn;
		gNormalScratch[i2] += fn;
	}
	for (PxU32 v = 0; v < nbVerts; ++v)
	{
		const float lenSq = gNormalScratch[v].magnitudeSquared();
		gNormalScratch[v] = (lenSq > 1e-16f) ? (gNormalScratch[v] * (1.0f / std::sqrt(lenSq))) : PxVec3(0.0f, 1.0f, 0.0f);
	}

	const uint32_t baseVert = static_cast<uint32_t>(gDynIdxVerts.size() / 9u);
	gDynIdxVerts.resize((size_t(baseVert) + size_t(nbVerts)) * 9u);
	float* vOut = gDynIdxVerts.data() + size_t(baseVert) * 9u;
	const float cr = color.x, cg = color.y, cb = color.z;
	for (PxU32 v = 0; v < nbVerts; ++v)
	{
		const PxVec3& p = deformedPositionsInvMass[v].getXYZ();
		const PxVec3& n = gNormalScratch[v];
		vOut[0] = p.x; vOut[1] = p.y; vOut[2] = p.z;
		vOut[3] = n.x; vOut[4] = n.y; vOut[5] = n.z;
		vOut[6] = cr;  vOut[7] = cg;  vOut[8] = cb;
		vOut += 9;
	}

	const size_t idxBase = gDynTriIndices.size();
	gDynTriIndices.resize(idxBase + boundary.size());
	uint32_t* iOut = gDynTriIndices.data() + idxBase;
	for (size_t i = 0; i < boundary.size(); ++i)
		iOut[i] = baseVert + boundary[i];
}

void renderActors(PxRigidActor** actors, const PxU32 numActors, bool shadows, const PxVec3& color, TriggerRender*, bool changeColorForSleepingActors, bool)
{
	gPrimInstances.reserve(gPrimInstances.size() + size_t(numActors) * kInstFloats);
	PxShape* shapes[128];
	for (PxU32 i = 0; i < numActors; ++i)
	{
		const PxU32 nbShapes = actors[i]->getNbShapes();
		const PxU32 readShapes = PxMin<PxU32>(nbShapes, 128u);
		actors[i]->getShapes(shapes, readShapes);
		const bool sleeping = changeColorForSleepingActors && actors[i]->is<PxRigidDynamic>()
			? actors[i]->is<PxRigidDynamic>()->isSleeping()
			: false;
		const PxVec3 useColor = sleeping ? (color * 0.35f) : color;
		for (PxU32 j = 0; j < readShapes; ++j)
		{
			const PxMat44 shapePose(PxShapeExt::getGlobalPose(*shapes[j], *actors[i]));
			emitGeometryInstance(shapes[j]->getGeometry(), shapePose, useColor, shadows);
		}
	}
}

void renderGeoms(const PxU32 nbGeoms, const PxGeometryHolder* geoms, const PxTransform* poses, bool shadows, const PxVec3& color)
{
	gPrimInstances.reserve(gPrimInstances.size() + size_t(nbGeoms) * kInstFloats);
	for (PxU32 j = 0; j < nbGeoms; ++j)
		emitGeometryInstance(geoms[j].any(), PxMat44(poses[j]), color, shadows);
}

static void renderMeshBytes(PxU32 nbVerts, const PxU8* verts, PxU32 vertsStrideInBytes, PxU32 nbTris, const void* indices,
	bool has16bitIndices, const PxVec3& color, const PxU8* normals, PxU32 normalsStrideInBytes,
	bool flipFaceOrientation, bool enableBackFaceCulling)
{
	if (!verts || !indices || nbTris == 0)
		return;
	// The WebGL2 shader already shades dynamic meshes two-sided with gl_FrontFacing normal flip,
	// so callers invoking a second flipped pass for backfaces do not need to re-emit the triangles.
	if (flipFaceOrientation && enableBackFaceCulling)
		return;

	auto getV = [&](PxU32 idx) -> const PxVec3& {
		return *reinterpret_cast<const PxVec3*>(verts + size_t(idx) * vertsStrideInBytes);
	};

	const PxU32* intIdx = reinterpret_cast<const PxU32*>(indices);
	const PxU16* shortIdx = reinterpret_cast<const PxU16*>(indices);
	if (!normals && nbVerts > 0)
	{
		gNormalScratch.assign(nbVerts, PxVec3(0.0f));
		for (PxU32 i = 0; i < nbTris; ++i)
		{
			const PxU32 i0 = has16bitIndices ? shortIdx[i * 3 + 0] : intIdx[i * 3 + 0];
			const PxU32 i1 = has16bitIndices ? shortIdx[i * 3 + 1] : intIdx[i * 3 + 1];
			const PxU32 i2 = has16bitIndices ? shortIdx[i * 3 + 2] : intIdx[i * 3 + 2];
			const PxVec3 fn = (getV(i1) - getV(i0)).cross(getV(i2) - getV(i0));
			gNormalScratch[i0] += fn;
			gNormalScratch[i1] += fn;
			gNormalScratch[i2] += fn;
		}
		for (PxU32 v = 0; v < nbVerts; ++v)
		{
			const float lenSq = gNormalScratch[v].magnitudeSquared();
			gNormalScratch[v] = (lenSq > 1e-16f) ? (gNormalScratch[v] * (1.0f / std::sqrt(lenSq))) : PxVec3(0.0f, 1.0f, 0.0f);
		}
	}

	const uint32_t baseVert = static_cast<uint32_t>(gDynIdxVerts.size() / 9u);
	gDynIdxVerts.resize((size_t(baseVert) + size_t(nbVerts)) * 9u);
	float* vOut = gDynIdxVerts.data() + size_t(baseVert) * 9u;
	const float cr = color.x, cg = color.y, cb = color.z;
	const float nSign = flipFaceOrientation ? -1.0f : 1.0f;
	for (PxU32 v = 0; v < nbVerts; ++v)
	{
		const PxVec3& p = getV(v);
		const PxVec3 n = (normals
			? *reinterpret_cast<const PxVec3*>(normals + size_t(v) * normalsStrideInBytes)
			: gNormalScratch[v]) * nSign;
		vOut[0] = p.x; vOut[1] = p.y; vOut[2] = p.z;
		vOut[3] = n.x; vOut[4] = n.y; vOut[5] = n.z;
		vOut[6] = cr;  vOut[7] = cg;  vOut[8] = cb;
		vOut += 9;
	}

	const size_t idxBase = gDynTriIndices.size();
	gDynTriIndices.resize(idxBase + size_t(nbTris) * 3u);
	uint32_t* iOut = gDynTriIndices.data() + idxBase;
	if (has16bitIndices)
	{
		for (PxU32 i = 0; i < nbTris; ++i)
		{
			const uint32_t i0 = baseVert + shortIdx[i * 3 + 0];
			const uint32_t i1 = baseVert + shortIdx[i * 3 + 1];
			const uint32_t i2 = baseVert + shortIdx[i * 3 + 2];
			iOut[i * 3 + 0] = i0;
			iOut[i * 3 + 1] = flipFaceOrientation ? i2 : i1;
			iOut[i * 3 + 2] = flipFaceOrientation ? i1 : i2;
		}
	}
	else
	{
		for (PxU32 i = 0; i < nbTris; ++i)
		{
			const uint32_t i0 = baseVert + intIdx[i * 3 + 0];
			const uint32_t i1 = baseVert + intIdx[i * 3 + 1];
			const uint32_t i2 = baseVert + intIdx[i * 3 + 2];
			iOut[i * 3 + 0] = i0;
			iOut[i * 3 + 1] = flipFaceOrientation ? i2 : i1;
			iOut[i * 3 + 2] = flipFaceOrientation ? i1 : i2;
		}
	}
}

void renderMesh(PxU32 nbVerts, const PxVec3* verts, PxU32 nbTris, const PxU32* indices, const PxVec3& color, const PxVec3* normals, bool flipFaceOrientation)
{
	renderMeshBytes(nbVerts, reinterpret_cast<const PxU8*>(verts), sizeof(PxVec3), nbTris, indices, false, color,
		reinterpret_cast<const PxU8*>(normals), sizeof(PxVec3), flipFaceOrientation, true);
}

void renderMesh(PxU32 nbVerts, const PxVec4* verts, PxU32 nbTris, const PxU32* indices, const PxVec3& color, const PxVec4* normals, bool flipFaceOrientation)
{
	renderMeshBytes(nbVerts, reinterpret_cast<const PxU8*>(verts), sizeof(PxVec4), nbTris, indices, false, color,
		reinterpret_cast<const PxU8*>(normals), sizeof(PxVec4), flipFaceOrientation, true);
}

void renderMesh(PxU32 nbVerts, const PxVec4* verts, PxU32 nbTris, const void* indices, bool hasSixteenBitIndices,
	const PxVec3& color, const PxVec4* normals, bool flipFaceOrientation, bool enableBackFaceCulling)
{
	renderMeshBytes(nbVerts, reinterpret_cast<const PxU8*>(verts), sizeof(PxVec4), nbTris, indices, hasSixteenBitIndices, color,
		reinterpret_cast<const PxU8*>(normals), sizeof(PxVec4), flipFaceOrientation, enableBackFaceCulling);
}

void DrawLine(const PxVec3& p0, const PxVec3& p1, const PxVec3& color)
{
	const float arr[12] = {
		p0.x, p0.y, p0.z, color.x, color.y, color.z,
		p1.x, p1.y, p1.z, color.x, color.y, color.z,
	};
	gLineVerts.insert(gLineVerts.end(), arr, arr + 12);
}

void DrawPoints(const PxArray<PxVec3>& pts, const PxVec3& color, float scale)
{
	const float radius = 0.045f * scale;
	for (PxU32 i = 0; i < pts.size(); ++i)
	{
		const PxVec3& p = pts[i];
		const float arr[7] = { p.x, p.y, p.z, radius, color.x, color.y, color.z };
		gPointVerts.insert(gPointVerts.end(), arr, arr + 7);
	}
}

void DrawPoints(const PxArray<PxVec3>& pts, const PxArray<PxVec3>& colors, float scale)
{
	const float radius = 0.045f * scale;
	for (PxU32 i = 0; i < pts.size() && i < colors.size(); ++i)
	{
		const PxVec3& p = pts[i];
		const PxVec3& c = colors[i];
		const float arr[7] = { p.x, p.y, p.z, radius, c.x, c.y, c.z };
		gPointVerts.insert(gPointVerts.end(), arr, arr + 7);
	}
}

void DrawPoints(const PxArray<PxVec4>& pts, const PxVec3& color, float scale)
{
	const float radius = 0.045f * scale;
	for (PxU32 i = 0; i < pts.size(); ++i)
	{
		const PxVec4& p = pts[i];
		const float arr[7] = { p.x, p.y, p.z, radius, color.x, color.y, color.z };
		gPointVerts.insert(gPointVerts.end(), arr, arr + 7);
	}
}

void DrawPoints(const PxArray<PxVec4>& pts, const PxArray<PxVec3>& colors, float scale)
{
	const float radius = 0.045f * scale;
	for (PxU32 i = 0; i < pts.size() && i < colors.size(); ++i)
	{
		const PxVec4& p = pts[i];
		const PxVec3& c = colors[i];
		const float arr[7] = { p.x, p.y, p.z, radius, c.x, c.y, c.z };
		gPointVerts.insert(gPointVerts.end(), arr, arr + 7);
	}
}

void DrawPoints(GLuint vbo, PxU32 numPoints, const PxVec3& color, float scale, PxU32 coordinatesPerPoint, PxU32 stride, size_t offset)
{
	auto it = gSoftVbos.find(vbo);
	if (it == gSoftVbos.end() || !it->second.ptr || numPoints == 0 || stride < 3 * sizeof(float))
		return;
	const uint8_t* raw = it->second.ptr;
	const size_t totalBytes = it->second.size;
	if (stride == 16u && coordinatesPerPoint >= 3u && offset + size_t(numPoints) * 16u <= totalBytes)
	{
		const PointCloudBatch batch = {
			reinterpret_cast<const float*>(raw + offset),
			uint32_t(numPoints),
			4u,
			color.x,
			color.y,
			color.z,
			scale
		};
		gPointBatches.push_back(batch);
		return;
	}
	const float radius = 0.055f * scale;
	const size_t base = gPointVerts.size();
	gPointVerts.resize(base + size_t(numPoints) * 7u);
	float* out = gPointVerts.data() + base;
	const float cr = color.x, cg = color.y, cb = color.z;
	size_t written = 0;
	for (PxU32 i = 0; i < numPoints; ++i)
	{
		const size_t pos = offset + size_t(i) * stride;
		if (pos + 3 * sizeof(float) > totalBytes)
			break;
		const float* f = reinterpret_cast<const float*>(raw + pos);
		if (!std::isfinite(f[0]) || !std::isfinite(f[1]) || !std::isfinite(f[2]))
			continue;
		out[0] = f[0]; out[1] = f[1]; out[2] = f[2];
		out[3] = radius;
		out[4] = cr; out[5] = cg; out[6] = cb;
		out += 7;
		++written;
	}
	gPointVerts.resize(base + written * 7u);
}

void DrawLines(GLuint vbo, PxU32 numPoints, const PxVec3& color, float, PxU32, PxU32 stride, size_t offset)
{
	auto it = gSoftVbos.find(vbo);
	if (it == gSoftVbos.end() || !it->second.ptr || numPoints < 2 || stride < 3 * sizeof(float))
		return;
	const uint8_t* raw = it->second.ptr;
	const size_t totalBytes = it->second.size;
	for (PxU32 i = 0; i < numPoints; ++i)
	{
		const size_t pos = offset + size_t(i) * stride;
		if (pos + 3 * sizeof(float) > totalBytes)
			break;
		const float* f = reinterpret_cast<const float*>(raw + pos);
		const float arr[6] = { f[0], f[1], f[2], color.x, color.y, color.z };
		gLineVerts.insert(gLineVerts.end(), arr, arr + 6);
	}
}

void DrawIcosahedraPoints(const PxArray<PxVec3>& pts, const PxVec3& color, float radius)
{
	for (PxU32 i = 0; i < pts.size(); ++i)
	{
		const PxVec3& p = pts[i];
		const float arr[7] = { p.x, p.y, p.z, radius, color.x, color.y, color.z };
		gPointVerts.insert(gPointVerts.end(), arr, arr + 7);
	}
}

void DrawFrame(const PxVec3& pt, float scale)
{
	DrawLine(pt, pt + PxVec3(scale, 0.0f, 0.0f), PxVec3(1.0f, 0.0f, 0.0f));
	DrawLine(pt, pt + PxVec3(0.0f, scale, 0.0f), PxVec3(0.0f, 1.0f, 0.0f));
	DrawLine(pt, pt + PxVec3(0.0f, 0.0f, scale), PxVec3(0.0f, 0.0f, 1.0f));
}

void DrawBounds(const PxBounds3& box)
{
	DrawBounds(box, PxVec3(1.0f, 1.0f, 0.0f));
}

void DrawBounds(const PxBounds3& box, const PxVec3& color)
{
	const PxVec3& a = box.minimum;
	const PxVec3& b = box.maximum;
	const PxVec3 c[8] = {
		{a.x, a.y, a.z}, {b.x, a.y, a.z}, {b.x, b.y, a.z}, {a.x, b.y, a.z},
		{a.x, a.y, b.z}, {b.x, a.y, b.z}, {b.x, b.y, b.z}, {a.x, b.y, b.z}
	};
	const int e[12][2] = {
		{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
	};
	for (int i = 0; i < 12; ++i)
		DrawLine(c[e[i][0]], c[e[i][1]], color);
}

void DrawMeshIndexedNoNormals(GLuint, GLuint, GLuint, const PxVec3&, PxU32) {}
void DrawMeshIndexed(GLuint, GLuint, GLuint, const PxVec3&, PxU32) {}
GLuint CreateTexture(PxU32, PxU32, const GLubyte*, bool) { return 0; }
void UpdateTexture(GLuint, PxU32, PxU32, const GLubyte*, bool) {}
void ReleaseTexture(GLuint) {}
void DrawRectangle(float, float, float, float, const PxVec3&, const PxVec3&, float, PxU32, PxU32, bool, bool) {}
void DisplayTexture(GLuint, PxU32, PxU32) {}

} // namespace Snippets

extern "C" void pxSnippetWebMainLoop()
{
	uint32_t frameIdx = 0;
	for (;;)
	{
		float cam6[6] = {};
		uint32_t flags[6] = {};
		uint8_t keys[32] = {};
		pxWebPollInputsAndState(cam6, flags, keys, 32u);

		if (flags[3]) // quit
			break;

		gScreenWidth = flags[4] ? flags[4] : 1280u;
		gScreenHeight = flags[5] ? flags[5] : 720u;

		if (gSyncCamPending && gCamera)
		{
			gSyncCamPending = false;
		}
		else if (flags[0] && gCamera)
		{
			gCamera->setPose(PxVec3(cam6[0], cam6[1], cam6[2]), PxVec3(cam6[3], cam6[4], cam6[5]));
		}

		if (gKbCb && gCamera)
		{
			const PxVec3 prevEye = gCamera->getEye();
			const PxVec3 prevDir = gCamera->getDir();
			const PxTransform camTm = gCamera->getTransform();
			for (uint32_t i = 0; i < flags[2]; ++i)
				gKbCb(static_cast<unsigned char>(keys[i]), camTm);
			const PxVec3 nextEye = gCamera->getEye();
			const PxVec3 nextDir = gCamera->getDir();
			if ((nextEye - prevEye).magnitudeSquared() > 1e-10f || (nextDir - prevDir).magnitudeSquared() > 1e-10f)
				pxWebSyncCameraPose(nextEye.x, nextEye.y, nextEye.z, nextDir.x, nextDir.y, nextDir.z);
		}

		double stepMs = 0.0;
		const bool doStep = (flags[1] != 0u) || (frameIdx == 0u);
		if (doStep && gRenderCb)
		{
			const auto t0 = std::chrono::steady_clock::now();
			gRenderCb();
			const auto t1 = std::chrono::steady_clock::now();
			stepMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
			++frameIdx;
		}

		pxWebRenderSceneAndHud(stepMs, frameIdx, doStep ? 1u : 0u);
		if (pxWebWaitNextFrame() != 0)
			break;
	}
	if (gExitCb)
		gExitCb();
}

#endif // __EMSCRIPTEN__
