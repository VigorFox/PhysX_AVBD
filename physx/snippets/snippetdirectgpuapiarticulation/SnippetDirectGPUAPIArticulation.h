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

#ifndef SNIPPET_DIRECT_GPU_API_ARTICULATION_H
#define SNIPPET_DIRECT_GPU_API_ARTICULATION_H

#include "PxPhysicsAPI.h"
#include <vector>

namespace articShowcase
{

enum SolverPreset
{
	eSOLVER_GPU_AVBD = 0,         // GPU AVBD (RC = GPU AVBD, MC = Native GPU AVBD)
	eSOLVER_GPU_TGS_MC_TGS = 1,   // GPU TGS  (RC = GPU TGS,  MC = Native GPU TGS)
	eSOLVER_GPU_TGS_MC_AVBD = 2,  // GPU TGS  (RC = GPU TGS,  MC = Embedded GPU AVBD via eFORCE_AVBD_SOLVER)
	eSOLVER_GPU_PGS_MC_PGS = 3,   // GPU PGS  (RC = GPU PGS,  MC = Native GPU PGS)
	eSOLVER_GPU_PGS_MC_AVBD = 4,  // GPU PGS  (RC = GPU PGS,  MC = Embedded GPU AVBD via eFORCE_AVBD_SOLVER)
	eSOLVER_CPU_AVBD = 5,         // CPU AVBD (RC = CPU AVBD, MC = Native CPU AVBD)
	eSOLVER_CPU_TGS_MC_TGS = 6,   // CPU TGS  (RC = CPU TGS,  MC = Native CPU TGS)
	eSOLVER_CPU_TGS_MC_AVBD = 7,  // CPU TGS  (RC = CPU TGS,  MC = Embedded CPU AVBD)
	eSOLVER_CPU_PGS_MC_PGS = 8,   // CPU PGS  (RC = CPU PGS,  MC = Native CPU PGS)
	eSOLVER_CPU_PGS_MC_AVBD = 9,  // CPU PGS  (RC = CPU PGS,  MC = Embedded CPU AVBD)
	eSOLVER_GPU_COUNT = 5,
	eSOLVER_TOTAL_COUNT = 10
};

enum CoordMode
{
	eCOORD_BOTH = 0,     // Side-by-side RC (blue) + MC (gold) at all 6 stations
	eCOORD_RC_ONLY = 1,  // Reduced Coordinate (PxArticulationReducedCoordinate) only
	eCOORD_MC_ONLY = 2,  // Maximal Coordinate (PxMaximalArticulation) only
	eCOORD_COUNT = 3
};

struct DebugLine
{
	physx::PxVec3 p0;
	physx::PxVec3 p1;
	physx::PxVec3 color;
};

struct RenderSnapshot
{
	std::vector<physx::PxRigidActor*> staticActors;
	std::vector<physx::PxRigidActor*> rigidActors;
	std::vector<physx::PxRigidActor*> rcLinks;
	std::vector<physx::PxRigidActor*> mcLinks;
	std::vector<physx::PxRigidActor*> mcD6Links;
	std::vector<DebugLine> debugLines;
};

struct GalleryMetrics
{
	physx::PxU32 frame = 0u;
	physx::PxReal simTime = 0.0f;
	double lastStepMs = 0.0;
	double avgStepMs = 0.0;
	double step0Ms = 0.0;
	physx::PxU32 errorCount = 0u;
	bool finite = true;

	physx::PxReal maxRcDrift = 0.0f;
	physx::PxReal maxMcDrift = 0.0f;

	// Station 1: Scissor Lift + Cargo (Fix + Prismatic + Revolute + Closed-Loop Spherical/D6)
	physx::PxReal s1RcStroke = 0.0f;
	physx::PxReal s1McStroke = 0.0f;
	physx::PxReal s1RcLoopErr = 0.0f;
	physx::PxReal s1McLoopErr = 0.0f;
	bool s1Pass = true;

	// Station 2: Revolute + Revolute-Unwrapped Multi-Turn
	physx::PxReal s2RcRevDeg = 0.0f;
	physx::PxReal s2McRevDeg = 0.0f;
	physx::PxReal s2RcUnwrapDeg = 0.0f;
	physx::PxReal s2McUnwrapDeg = 0.0f;
	physx::PxReal s2RcMaxAbsUnwrapDeg = 0.0f;
	physx::PxReal s2McMaxAbsUnwrapDeg = 0.0f;
	bool s2Pass = true;

	// Station 3: Prismatic 2-Axis XY Gantry + 12 kg Payload
	physx::PxReal s3RcPosY = 0.0f;
	physx::PxReal s3McPosY = 0.0f;
	physx::PxReal s3RcPayloadClr = 0.0f;
	physx::PxReal s3McPayloadClr = 0.0f;
	bool s3Pass = true;

	// Station 4: Spherical 3-Link Gimbal Chain
	physx::PxReal s4RcDrift = 0.0f;
	physx::PxReal s4McDrift = 0.0f;
	physx::PxReal s4RcBobDisp = 0.0f;
	physx::PxReal s4McBobDisp = 0.0f;
	bool s4Pass = true;

	// Station 5: Fix 4-Segment Cantilever + 20 kg Tip Anvil
	physx::PxReal s5RcTipY = 0.0f;
	physx::PxReal s5McTipY = 0.0f;
	physx::PxReal s5RefTipY = 2.02f;
	physx::PxReal s5RcMaxSag = 0.0f;
	physx::PxReal s5McMaxSag = 0.0f;
	physx::PxReal s5RcAnvilClr = 0.0f;
	physx::PxReal s5McAnvilClr = 0.0f;
	bool s5Pass = true;

	// Station 6: Closed-Loop 4-Bar Crank-Rocker + MC Native D6 + RC Mimic/Tendon
	physx::PxReal s6RcLoopErr = 0.0f;
	physx::PxReal s6McLoopErr = 0.0f;
	physx::PxReal s6RcMimicErr = 0.0f;
	physx::PxReal s6McD6PosY = 0.0f;
	physx::PxReal s6McD6Stroke = 0.0f;
	bool s6Pass = true;

	bool allPass() const
	{
		return finite && errorCount == 0u && s1Pass && s2Pass && s3Pass && s4Pass && s5Pass && s6Pass;
	}
};

const char* getSolverPresetName(SolverPreset preset);
const char* getMcBackendLabel(SolverPreset preset);
const char* getCoordModeName(CoordMode mode);

SolverPreset getActiveSolverPreset();
CoordMode getActiveCoordMode();
bool isForceAvbdActive();
bool isPaused();
void setPaused(bool paused);
void requestSingleStep();
const GalleryMetrics& getMetrics();

bool initGallery(SolverPreset preset, CoordMode coordMode);
void stepGallery();
bool switchSolverPreset(SolverPreset preset);
bool toggleMcAvbd();
bool switchCoordMode(CoordMode coordMode);
bool cycleCoordMode();
bool resetGallery();
void cleanupGallery();
void collectRenderSnapshot(RenderSnapshot& out);

} // namespace articShowcase

#endif // SNIPPET_DIRECT_GPU_API_ARTICULATION_H
