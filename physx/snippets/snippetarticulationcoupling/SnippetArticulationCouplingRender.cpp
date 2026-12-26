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

#ifdef RENDER_SNIPPET

#include "SnippetArticulationCoupling.h"
#include "../snippetrender/SnippetRender.h"
#include "../snippetrender/SnippetCamera.h"

#include <cstdio>

using namespace physx;
using namespace couplingDemo;

namespace
{

Snippets::Camera* gCamera = NULL;

struct CamPreset
{
	PxVec3 eye;
	PxVec3 dir;
	const char* label;
};

static const CamPreset gPresets[7] = {
	{ PxVec3( 0.0f, 11.5f, 16.5f), PxVec3( 0.00f, -0.45f, -0.89f).getNormalized(), "Overview (All 6 Bays)" },
	{ PxVec3(-9.0f,  4.2f,  6.2f), PxVec3( 0.00f, -0.34f, -0.94f).getNormalized(), "Bay 1: RC Arm vs Tower + MC Curtain" },
	{ PxVec3( 0.5f,  3.8f,  5.8f), PxVec3( 0.00f, -0.28f, -0.96f).getNormalized(), "Bay 2: RC Arm + 5-Link MC Flail" },
	{ PxVec3( 9.0f,  3.6f,  5.5f), PxVec3( 0.00f, -0.22f, -0.97f).getNormalized(), "Bay 3: 40kg Load + RC Rig on MC Bridge" },
	{ PxVec3(-9.0f,  4.6f, -2.8f), PxVec3( 0.00f, -0.34f, -0.94f).getNormalized(), "Bay 4: MC Scissor Lift + Floating RC Bot" },
	{ PxVec3( 0.0f,  3.2f, -3.5f), PxVec3( 0.00f, -0.32f, -0.95f).getNormalized(), "Bay 5: Saturated RC Ram vs Wall + Block" },
	{ PxVec3( 9.0f,  3.6f, -3.5f), PxVec3( 0.00f, -0.32f, -0.95f).getNormalized(), "Bay 6: RC Sphere Arm + Deformable Cloth" }
};

static int gActiveCamPreset = 0;

void applyCamPreset(int idx)
{
	if (!gCamera || idx < 0 || idx >= 7)
		return;
	gActiveCamPreset = idx;
	gCamera->setPose(gPresets[idx].eye, gPresets[idx].dir);
}

void keyPress(unsigned char key, const PxTransform& /*camera*/)
{
	switch (key)
	{
	case '1': switchBackend(eBACKEND_GPU_AVBD); break;
	case '2': switchBackend(eBACKEND_CPU_AVBD); break;
	case '3': switchBackend(eBACKEND_GPU_TGS);  break;
	case '4': switchBackend(eBACKEND_CPU_TGS);  break;
	case '5': switchBackend(eBACKEND_GPU_PGS);  break;
	case '6': switchBackend(eBACKEND_CPU_PGS);  break;
	case 'f': case 'F': toggleForceAvbd(); break;
	case 'r': case 'R': resetArena(); break;
	case ' ': setPaused(!isPaused()); break;
	case 'n': case 'N': setPaused(true); requestSingleStep(); break;
	case '0': applyCamPreset(0); break;
	case 'u': case 'U': applyCamPreset(1); break;
	case 'i': case 'I': applyCamPreset(2); break;
	case 'o': case 'O': applyCamPreset(3); break;
	case 'j': case 'J': applyCamPreset(4); break;
	case 'k': case 'K': applyCamPreset(5); break;
	case 'l': case 'L': applyCamPreset(6); break;
	default: break;
	}
}

void renderHud()
{
	const ArenaMetrics& m = getMetrics();
	char line[256];

	std::snprintf(line, sizeof(line),
		"SOLVER: %s | eFORCE_AVBD_SOLVER: %s | STEP: %.2f ms (avg %.2f) | RC_DRIFT: %.5f m | STATUS: %s%s",
		getBackendName(getActiveBackend()),
		isForceAvbdEnabled() ? "ON" : "OFF",
		m.lastStepMs, m.avgStepMs, double(m.maxRcDrift),
		m.allPass() ? "ALL PASS" : "CHECK WARN",
		isPaused() ? " [PAUSED]" : "");
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"B1(RC+Tower+MC): [%s] mimic=%.4f curt=%.4f | B2(RC+MC_Flail): [%s] att=%.4f flail=%.4f pin=%.2f",
		m.b1Pass ? "OK" : "FAIL", double(m.b1MimicErr), double(m.b1CurtainErr),
		m.b2Pass ? "OK" : "FAIL", double(m.b2AttachErr), double(m.b2FlailErr), double(m.b2PinDisp));
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"B3(40kg+RC+Bridge): [%s] plankY=%.2f(exp %.2f) clr=%.2f | B4(MC_Scissor+RC): [%s] loop=%.4f stk=%.2f",
		m.b3Pass ? "OK" : "FAIL", double(m.b3PlankY), double(m.b3PlankExpectedY), double(m.b3CrateClearance),
		m.b4Pass ? "OK" : "FAIL", double(m.b4LoopErr), double(m.b4Stroke));
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"B5(RC_WallSat): [%s] pen=%.4f wdg=%.2f | B6(RC+%s): [%s] minD=%.3f(r=0.45) topY=%.2f",
		m.b5Pass ? "OK" : "FAIL", double(m.b5MaxWallPen), double(m.b5WedgeDisp),
		m.b6HasCloth ? "Cloth" : "Proxy",
		m.b6Pass ? "OK" : "FAIL", double(m.b6MinVertDist), double(m.b6MaxVertY));
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"KEYS: [1-6] GPU/CPU AVBD/TGS/PGS | [F] ForceAVBD | [R] Reset | [Space] Pause [N] Step | Cam:[0,U,I,O,J,K,L] (%s)",
		gPresets[gActiveCamPreset].label);
	Snippets::print(line);

	char titleInfo[128];
	std::snprintf(titleInfo, sizeof(titleInfo), " | %s | ForceAVBD=%s | %s",
		getBackendName(getActiveBackend()),
		isForceAvbdEnabled() ? "ON" : "OFF",
		m.allPass() ? "PASS" : "WARN");
	Snippets::showFPS(120, titleInfo);
}

void renderCallback()
{
	stepArena();
	Snippets::startRender(gCamera);

	RenderActorsSnapshot snap;
	collectRenderSnapshot(snap);

	// Semantic color coding so every domain is immediately distinguishable:
	const PxVec3 staticColor(0.48f, 0.52f, 0.56f);    // Slate gray: ground, pedestals, walls
	const PxVec3 rigidColor(0.86f, 0.28f, 0.28f);     // Crimson: rigid towers, pins, 40kg crate, wedge
	const PxVec3 mcChainColor(0.96f, 0.48f, 0.14f);   // Vibrant orange: MC curtains, flail, spring bridge
	const PxVec3 mcScissorColor(0.95f, 0.74f, 0.16f); // Gold: closed-loop PxMaximalArticulation scissor
	const PxVec3 rcColor(0.24f, 0.58f, 0.96f);        // Steel blue: PxArticulationReducedCoordinate links
	const PxVec3 clothColor(0.20f, 0.82f, 0.85f);     // Cyan: deformable cloth

	if (!snap.staticActors.empty())
		Snippets::renderActors(snap.staticActors.data(), PxU32(snap.staticActors.size()), true, staticColor);
	if (!snap.rigidActors.empty())
		Snippets::renderActors(snap.rigidActors.data(), PxU32(snap.rigidActors.size()), true, rigidColor);
	if (!snap.mcChainActors.empty())
		Snippets::renderActors(snap.mcChainActors.data(), PxU32(snap.mcChainActors.size()), true, mcChainColor);
	if (!snap.mcScissorActors.empty())
		Snippets::renderActors(snap.mcScissorActors.data(), PxU32(snap.mcScissorActors.size()), true, mcScissorColor);
	if (!snap.rcLinks.empty())
		Snippets::renderActors(snap.rcLinks.data(), PxU32(snap.rcLinks.size()), true, rcColor);

	if (snap.clothMesh && snap.clothPositions)
	{
		const bool idx16 = snap.clothMesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
		const PxU32 nbVerts = snap.clothMesh->getNbVertices();
		const PxU32 nbTris = snap.clothMesh->getNbTriangles();
		const void* tris = snap.clothMesh->getTriangles();
		Snippets::renderMesh(nbVerts, snap.clothPositions, nbTris, tris, idx16, clothColor, NULL, false, true);
		Snippets::renderMesh(nbVerts, snap.clothPositions, nbTris, tris, idx16, clothColor, NULL, true, true);
	}

	for (size_t i = 0; i < snap.debugLines.size(); ++i)
		Snippets::DrawLine(snap.debugLines[i].p0, snap.debugLines[i].p1, snap.debugLines[i].color);

	renderHud();
	Snippets::finishRender();
}

void exitCallback()
{
	delete gCamera;
	gCamera = NULL;
	cleanupArena();
}

} // namespace

void renderLoopCoupling(BackendMode initialMode, bool initialForceAvbd)
{
	gCamera = new Snippets::Camera(gPresets[0].eye, gPresets[0].dir);
	Snippets::setupDefault("PhysX Multi-Solver RC/MC Coupling Arena",
		gCamera, keyPress, renderCallback, exitCallback);
	Snippets::initFPS();
	initArena(initialMode, initialForceAvbd);
	glutMainLoop();
}

#endif // RENDER_SNIPPET
