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

#ifdef RENDER_SNIPPET

#include "SnippetDirectGPUAPIArticulation.h"
#include "../snippetrender/SnippetRender.h"
#include "../snippetrender/SnippetCamera.h"

#include <cstdio>

using namespace physx;
using namespace articShowcase;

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
	{ PxVec3(  0.0f, 12.2f, 19.5f), PxVec3( 0.00f, -0.44f, -0.90f).getNormalized(), "Overview (All 6 Joint Stations)" },
	{ PxVec3(-10.5f,  4.4f, 10.6f), PxVec3( 0.00f, -0.28f, -0.96f).getNormalized(), "S1: Scissor Lift + Cargo (RC vs MC)" },
	{ PxVec3(  0.0f,  3.8f, 10.2f), PxVec3( 0.00f, -0.22f, -0.97f).getNormalized(), "S2: Revolute + Unwrapped Multi-Turn" },
	{ PxVec3( 10.5f,  3.8f, 10.4f), PxVec3( 0.00f, -0.25f, -0.97f).getNormalized(), "S3: Prismatic 2-Axis XY Gantry + 12kg" },
	{ PxVec3(-10.5f,  4.2f,  1.2f), PxVec3( 0.00f, -0.24f, -0.97f).getNormalized(), "S4: Spherical 3-Link Gimbal Chain" },
	{ PxVec3(  2.8f,  3.8f,  0.8f), PxVec3(-0.38f, -0.25f, -0.89f).getNormalized(), "S5: Fix Cantilever + 15kg Anvil" },
	{ PxVec3( 13.8f,  3.5f,  0.6f), PxVec3(-0.44f, -0.24f, -0.86f).getNormalized(), "S6: 4-Bar Loop + MC D6 + RC Mimic" }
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
	case '1': switchSolverPreset(eSOLVER_GPU_AVBD);        break;
	case '2': switchSolverPreset(eSOLVER_GPU_TGS_MC_TGS);  break;
	case '3': switchSolverPreset(eSOLVER_GPU_TGS_MC_AVBD); break;
	case '4': switchSolverPreset(eSOLVER_GPU_PGS_MC_PGS);  break;
	case '5': switchSolverPreset(eSOLVER_GPU_PGS_MC_AVBD); break;
	case 'f': case 'F': toggleMcAvbd();                    break;
	case '7': switchCoordMode(eCOORD_BOTH);                break;
	case '8': switchCoordMode(eCOORD_RC_ONLY);             break;
	case '9': switchCoordMode(eCOORD_MC_ONLY);             break;
	case 'c': case 'C': cycleCoordMode();                  break;
	case 'r': case 'R': resetGallery();                    break;
	case ' ': setPaused(!isPaused());                      break;
	case 'n': case 'N': setPaused(true); requestSingleStep(); break;
	case '0': applyCamPreset(0);                           break;
	case 'u': case 'U': applyCamPreset(1);                 break;
	case 'i': case 'I': applyCamPreset(2);                 break;
	case 'o': case 'O': applyCamPreset(3);                 break;
	case 'j': case 'J': applyCamPreset(4);                 break;
	case 'k': case 'K': applyCamPreset(5);                 break;
	case 'l': case 'L': applyCamPreset(6);                 break;
	default: break;
	}
}

void renderHud()
{
	const GalleryMetrics& m = getMetrics();
	const SolverPreset sp = getActiveSolverPreset();
	const CoordMode cm = getActiveCoordMode();
	char line[256];

	std::snprintf(line, sizeof(line),
		"PRESET: %s | MC_SOLVER: %s | COORD: %s | STEP: %.2f ms (avg %.2f) | STATUS: %s%s",
		getSolverPresetName(sp),
		getMcBackendLabel(sp),
		getCoordModeName(cm),
		m.lastStepMs, m.avgStepMs,
		m.allPass() ? "ALL PASS" : "CHECK WARN",
		isPaused() ? " [PAUSED]" : "");
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"S1(Scissor): [%s] RC(stk=%.2f err=%.4f) MC(stk=%.2f err=%.4f) | S2(Rev+Unwrap): [%s] RC=%+.0fdeg MC=%+.0fdeg",
		m.s1Pass ? "OK" : "FAIL", double(m.s1RcStroke), double(m.s1RcLoopErr), double(m.s1McStroke), double(m.s1McLoopErr),
		m.s2Pass ? "OK" : "FAIL", double(m.s2RcUnwrapDeg), double(m.s2McUnwrapDeg));
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"S3(PrisXY): [%s] RC_Y=%.2f MC_Y=%.2f | S4(Spherical): [%s] RC_dr=%.4f MC_dr=%.4f | S5(Fix 15kg): [%s] sag RC=%.3f MC=%.3f",
		m.s3Pass ? "OK" : "FAIL", double(m.s3RcPosY), double(m.s3McPosY),
		m.s4Pass ? "OK" : "FAIL", double(m.s4RcDrift), double(m.s4McDrift),
		m.s5Pass ? "OK" : "FAIL", double(m.s5RcMaxSag), double(m.s5McMaxSag));
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"S6(4Bar+D6+Mimic): [%s] RC(lp=%.4f mim=%.4f) MC(lp=%.4f d6Y=%+.2f) | COLORS: Blue=RC Gold=MC Teal=MC_D6 Red=Load",
		m.s6Pass ? "OK" : "FAIL", double(m.s6RcLoopErr), double(m.s6RcMimicErr), double(m.s6McLoopErr), double(m.s6McD6PosY));
	Snippets::print(line);

	std::snprintf(line, sizeof(line),
		"KEYS: [1-5] AVBD/TGS/PGS(MC=AVBD/Native) | [F] Toggle MC AVBD | [7/8/9] RC+MC/RC/MC | [R] Reset | Cam:[0,U,I,O,J,K,L] (%s)",
		gPresets[gActiveCamPreset].label);
	Snippets::print(line);

	char titleInfo[128];
	std::snprintf(titleInfo, sizeof(titleInfo), " | %s | MC=%s | %s",
		getSolverPresetName(sp), getMcBackendLabel(sp), getCoordModeName(cm));
	Snippets::showFPS(120, titleInfo);
}

void renderCallback()
{
	stepGallery();
	Snippets::startRender(gCamera);

	RenderSnapshot snap;
	collectRenderSnapshot(snap);

	const PxVec3 staticColor(0.46f, 0.50f, 0.56f); // Slate gray: frames, pedestals, anchors
	const PxVec3 rigidColor(0.88f, 0.28f, 0.28f);  // Crimson: cargo boxes, 12kg crate, 20kg anvil
	const PxVec3 rcColor(0.24f, 0.58f, 0.96f);     // Steel blue: Reduced Coordinate (RC)
	const PxVec3 mcColor(0.95f, 0.72f, 0.16f);     // Warm gold: Maximal Coordinate (MC)
	const PxVec3 mcD6Color(0.18f, 0.84f, 0.74f);   // Teal: MC native 6-DOF eD6 joint showcase

	if (!snap.staticActors.empty())
		Snippets::renderActors(snap.staticActors.data(), PxU32(snap.staticActors.size()), true, staticColor);
	if (!snap.rigidActors.empty())
		Snippets::renderActors(snap.rigidActors.data(), PxU32(snap.rigidActors.size()), true, rigidColor);
	if (!snap.rcLinks.empty())
		Snippets::renderActors(snap.rcLinks.data(), PxU32(snap.rcLinks.size()), true, rcColor);
	if (!snap.mcLinks.empty())
		Snippets::renderActors(snap.mcLinks.data(), PxU32(snap.mcLinks.size()), true, mcColor);
	if (!snap.mcD6Links.empty())
		Snippets::renderActors(snap.mcD6Links.data(), PxU32(snap.mcD6Links.size()), true, mcD6Color);

	for (size_t i = 0; i < snap.debugLines.size(); ++i)
		Snippets::DrawLine(snap.debugLines[i].p0, snap.debugLines[i].p1, snap.debugLines[i].color);

	renderHud();
	Snippets::finishRender();
}

void exitCallback()
{
	delete gCamera;
	gCamera = NULL;
	cleanupGallery();
}

} // anonymous namespace

void renderLoopArticulation(SolverPreset initialPreset, CoordMode initialCoord)
{
	gCamera = new Snippets::Camera(gPresets[0].eye, gPresets[0].dir);
	Snippets::setupDefault("PhysX Articulation All-Joints Gallery (RC & MC / AVBD & TGS & PGS)",
		gCamera, keyPress, renderCallback, exitCallback);
	Snippets::initFPS();
	initGallery(initialPreset, initialCoord);
	glutMainLoop();
}

#endif // RENDER_SNIPPET
