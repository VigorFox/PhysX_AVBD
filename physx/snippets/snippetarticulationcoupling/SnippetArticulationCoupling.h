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

#ifndef SNIPPET_ARTICULATION_COUPLING_H
#define SNIPPET_ARTICULATION_COUPLING_H

#include "PxPhysicsAPI.h"
#include <vector>

namespace couplingDemo
{

enum BackendMode
{
	eBACKEND_GPU_AVBD = 0,
	eBACKEND_CPU_AVBD = 1,
	eBACKEND_GPU_TGS  = 2,
	eBACKEND_CPU_TGS  = 3,
	eBACKEND_GPU_PGS  = 4,
	eBACKEND_CPU_PGS  = 5,
	eBACKEND_COUNT    = 6
};

struct DebugLine
{
	physx::PxVec3 p0;
	physx::PxVec3 p1;
	physx::PxVec3 color;
};

struct ArenaMetrics
{
	physx::PxU32 frame = 0u;
	physx::PxReal simTime = 0.0f;
	double lastStepMs = 0.0;
	double avgStepMs = 0.0;
	physx::PxU32 errorCount = 0u;
	bool finite = true;

	// Global RC internal joint drift across all 6 bays
	physx::PxReal maxRcDrift = 0.0f;
	physx::PxReal curRcDrift = 0.0f;

	// Bay 1: RC arm (drive + limit + tendon + mimic) vs rigid tower + MC curtain
	physx::PxReal b1MimicErr = 0.0f;
	physx::PxReal b1CurtainErr = 0.0f;
	physx::PxReal b1TowerDisp = 0.0f;
	bool b1Pass = true;

	// Bay 2: RC arm wielding 5-link MC flail (cross-domain bilateral PxSphericalJoint)
	physx::PxReal b2AttachErr = 0.0f;
	physx::PxReal b2FlailErr = 0.0f;
	physx::PxReal b2PinDisp = 0.0f;
	bool b2Pass = true;

	// Bay 3: Floating RC rig + 40 kg heavy crate (high mass ratio) on MC spring bridge
	physx::PxReal b3PlankY = 0.0f;
	physx::PxReal b3CrateClearance = 0.0f;
	physx::PxReal b3PlankExpectedY = 1.60f;
	bool b3Pass = true;

	// Bay 4: Closed-loop MC Scissor Lift (PxMaximalArticulation) carrying floating RC bot
	physx::PxReal b4LoopErr = 0.0f;
	physx::PxReal b4TopY = 0.0f;
	physx::PxReal b4Stroke = 0.0f;
	physx::PxReal b4BotClearance = 0.0f;
	bool b4Pass = true;

	// Bay 5: Saturated RC actuator pushing into immovable wall + heavy rigid wedge
	physx::PxReal b5MaxWallPen = 0.0f;
	physx::PxReal b5CurWallPen = 0.0f;
	physx::PxReal b5WedgeDisp = 0.0f;
	bool b5Pass = true;

	// Bay 6: Driven RC sphere arm draped with deformable cloth
	bool b6HasCloth = false;
	physx::PxReal b6MinVertDist = 0.0f;
	physx::PxReal b6MaxVertY = 0.0f;
	physx::PxReal b6ArmRadius = 0.45f;
	bool b6Pass = true;

	bool allPass() const
	{
		return finite && errorCount == 0u && maxRcDrift < 0.005f &&
			b1Pass && b2Pass && b3Pass && b4Pass && b5Pass && b6Pass;
	}
};

struct RenderActorsSnapshot
{
	std::vector<physx::PxRigidActor*> staticActors;
	std::vector<physx::PxRigidActor*> rigidActors;
	std::vector<physx::PxRigidActor*> mcChainActors;
	std::vector<physx::PxRigidActor*> mcScissorActors;
	std::vector<physx::PxRigidActor*> rcLinks;
	std::vector<DebugLine> debugLines;
	const physx::PxTriangleMesh* clothMesh = NULL;
	const physx::PxVec4* clothPositions = NULL;
};

const char* getBackendName(BackendMode mode);
BackendMode getActiveBackend();
bool isForceAvbdEnabled();
bool isPaused();
void setPaused(bool paused);
void requestSingleStep();

bool initArena(BackendMode mode, bool forceAvbdOnMc);
void stepArena();
void cleanupArena();
bool switchBackend(BackendMode mode);
bool toggleForceAvbd();
bool resetArena();

const ArenaMetrics& getMetrics();
void collectRenderSnapshot(RenderActorsSnapshot& out);

} // namespace couplingDemo

#endif // SNIPPET_ARTICULATION_COUPLING_H
