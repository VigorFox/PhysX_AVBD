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

#ifndef DY_AVBD_DYNAMICS_H
#define DY_AVBD_DYNAMICS_H

#include "DyDynamicsBase.h"
#include "PxContact.h"
#include "avbd/DyAvbdRows.h"
#include "avbd/DyAvbdContactWarmIndex.h"
#include "avbd/DyAvbdContactMaterial.h"
#include "avbd/DyAvbdNodalShell.h"
#include "avbd/DyAvbdNodalVolume.h"
#include "avbd/DyAvbdHingeBatch.h"
#include "avbd/DyAvbdMembraneBatch.h"
#include "avbd/DyAvbdVolumeBatch.h"
#include "avbd/DyAvbdNodalContact.h"
#include "avbd/DyAvbdOgc.h"
#include "avbd/DyAvbdRowProgram.h"
#include "avbd/DyAvbdColoring.h"
#include "avbd/DyAvbdBodyIndex.h"
#include "avbd/DyAvbdMaterialAssembly.h"
#include "avbd/DyAvbdContactGeometry.h"
#include "avbd/DyAvbdVbd.h"
#include "avbd/DyKernelTable.h"
#include "avbd/DyAvbdCpuBatch.h"
#include "DyAvbdCpuSoftAccess.h"
#include "foundation/PxVec3.h"
#include "foundation/PxQuat.h"
#include "foundation/PxTransform.h"
#include "foundation/PxMat33.h"
#include "foundation/PxAtomic.h"
#include "foundation/PxHashSet.h"
#include "foundation/PxHashMap.h"
#include "PxsIslandSim.h"
#include "CmSpatialVector.h"
#include <cstdlib>

namespace physx
{
class PxsContactManager;
class PxDeformableVolumeAuxData;
class PxTetrahedronMesh;
namespace Dy
{

struct Constraint;
class AvbdAdvanceTask;
class AvbdReadyTask;
struct AvbdRigidLoop;
class AvbdBlockSolveTask;
class AvbdColorLane;
struct AvbdLocalWork;
struct AvbdLocalBlockState;
struct AvbdRigidTrialStep;
struct AvbdLocalPartial;
struct AvbdColorTasks;
struct AvbdNodalAssembly;
struct AvbdNodalOpenChunks;
struct AvbdShellTrial;
struct AvbdShellContactTrial;
struct AvbdLocalTetScratch;
struct AvbdNodalTrial;
struct AvbdNodalEnergy;
struct AvbdWideNomination;
class FeatherstoneArticulation;
struct ArticulationJointCore;

// Exact one-dimensional motion of a body in a grounded, separable tree.
// The projector is rebuilt from the joint Jacobians each step.
struct AvbdAxialMotion
{
	enum Kind : PxU32 { Free, Slide, Twist };
	PxU32 kind, link;
	PxVec3 axis;
	PxReal inverseInertia;

	PxVec3 linear(const PxVec3& v) const
	{
		return kind == Free ? v : (kind == Slide ? axis * axis.dot(v) : PxVec3(0));
	}
	PxVec3 angular(const PxVec3& v) const
	{
		return kind == Free ? v : (kind == Twist ? axis * axis.dot(v) : PxVec3(0));
	}
};

struct AvbdSym6
{
	PxReal v[21];

	PX_CUDA_CALLABLE PX_FORCE_INLINE static PxU32 index(PxU32 r, PxU32 c)
	{
		const PxU32 lo = r <= c ? r : c;
		const PxU32 hi = r <= c ? c : r;
		return ((lo * (11u - lo)) >> 1) + hi;
	}
	PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal operator()(PxU32 r, PxU32 c) const
	{
		return v[index(r, c)];
	}
	PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal& at(PxU32 r, PxU32 c)
	{
		return v[index(r, c)];
	}
	PX_CUDA_CALLABLE PX_FORCE_INLINE void setZero()
	{
		for(PxU32 i = 0; i < 21; ++i)
			v[i] = 0.0f;
	}
};

// Out-of-line embedded Featherstone ADMM / Block-GS proxy state.
// Allocated only for movable reduced-coordinate articulation links so ordinary
// rigid bodies pay zero memory or cache overhead.
struct AvbdArticProxy
{
	AvbdSym6 baseEffMass;
	AvbdSym6 movEffMass;
	AvbdSym6 effMassInvH2;
	PxReal forceBias[6];
	PxVec3 fsPos;
	PxReal effScale;
	PxQuat fsRot;
	PxVec3 impLin;
	PxReal baseInvMass;
	PxVec3 impAng;
	PxVec3 baseInvInertia;
};

// Hot-first cache-line layout:
//   Cache line 0 (64 B): live pose (p, q), inertial targets (pHat, qHat), invMass, massInvH2
//   Cache line 1 (64 B): inertiaWorldInvH2, invInertia, articProxy pointer, compact flags
//   Cold tail (~196 B):  start/lin poses, velocities, host pointers, axial projector
struct AvbdSolverBody
{
	// --- Cache line 0 (64 B) ---
	PxVec3 p;
	PxReal invMass;
	PxQuat q;
	PxVec3 pHat;
	PxReal massInvH2;
	PxQuat qHat;

	// --- Cache line 1 (64 B) ---
	PxMat33 inertiaWorldInvH2;
	PxVec3 invInertia;
	AvbdArticProxy* articProxy;
	PxU8 hasArticEffMass;
	PxU8 isKinematic;
	PxU8 disableGravity;
	PxU8 hasStaticTouch;
	PxU8 hasContact;
	bool hasVelocityProjection;
	PxU8 padFlags[2];

	// --- Cold body state (read only in prepare / dual-start / velocity / publish) ---
	PxVec3 pStart;
	PxQuat qStart;
	PxVec3 pLin;
	PxQuat qLin;
	PxVec3 linVel;
	PxVec3 angVel;
	// Final velocity is staged inside the backend until every rigid and
	// heterogeneous material row has closed. Host state is published once.
	PxVec3 outputLinVel;
	PxVec3 outputAngVel;
	PxMat33 invInertiaWorld;
	AvbdAxialMotion motion;
	PxReal maxContactImpulse;
	PxU32 linkIndex;
	PxsBodyCore* core;
	PxsRigidBody* rigid;
	FeatherstoneArticulation* artic;
};

// A candidate owns only a pose. All reference epochs and certificates are
// borrowed read-only, never copied into each line-search trial.
struct AvbdBodyPose
{
    const PxVec3 &p, &pHat, &pStart, &pLin;
    const PxQuat &q, &qHat, &qStart, &qLin;
    const PxU8 hasArticEffMass;
    AvbdBodyPose(const AvbdSolverBody& body,const PxTransform* pose=NULL)
        : p(pose?pose->p:body.p),pHat(body.pHat),pStart(body.pStart),pLin(body.pLin),
          q(pose?pose->q:body.q),qHat(body.qHat),qStart(body.qStart),qLin(body.qLin),
          hasArticEffMass(body.hasArticEffMass) {}
};

// Substitute an indexed group, or the complete pose array when indices is NULL.
struct AvbdRigidPoseView
{
    const PxArray<AvbdSolverBody>& bodies;
    const PxU32* indices;
    const PxTransform* candidates;
    PxU32 count;
    PxU32 size() const { return bodies.size(); }
    AvbdBodyPose operator[](PxU32 i) const
    {
        if(!indices) return AvbdBodyPose(bodies[i],i<count?candidates+i:NULL);
        for(PxU32 s=0;s<count;++s) if(indices[s]==i) return AvbdBodyPose(bodies[i],candidates+s);
        return AvbdBodyPose(bodies[i]);
    }
};
struct AvbdRigidGroupRow
{
    PxU32 row,representative,supportCount;
};
struct AvbdRigidGroup
{
    PxU8 leafCount,cuts[9];
    PxU32 loopSlot;
    PxU32 blocks[32],count,rowStart,rowCount,sharedStart,sharedCount;
    // Written only by this colored group's task; read after the task barrier.
    PxU32 attempts,unsupported,kernelSolved,accepted,products;
    PxU32 frictionAttempts,frictionAccepted,sharedContactAttempts,sharedContactAccepted;
    PxU32 materialEvaluations,materialEndpointUses,rightHandSides;
    PxU64 assemblyTicks=0,factorTicks=0,searchTicks=0,geometryTicks=0,modelTicks=0;
    PxU64 assemblyPartTicks[4]={},assemblyPartRows[4]={}; // inertia, frame, tet, scalar
};

enum AvbdBlockType
{
	eAVBD_BLOCK_PARTICLE3 = 0,
	eAVBD_BLOCK_RIGID6 = 1
};

// A Particle3 block is selected by its local elastic energy, never by the
// Host object that owns it.  Contact, OGC, dual and material rows consume the
// direct particle state below and are therefore independent of this kernel id.
enum AvbdParticleKernel
{
	eAVBD_PARTICLE_KERNEL_NONE = 0,
	eAVBD_PARTICLE_KERNEL_TET,
	eAVBD_PARTICLE_KERNEL_TRIANGLE
};

struct AvbdBlock
{
	PxU32 objectIndex; // local-energy payload index or rigid-body index
	PxU32 stateIndex;  // particle index; unused by rigid blocks
	AvbdSoftParticle* particle; // direct state for Particle3; NULL for Rigid6
	PxU8 type;
	PxU8 particleKernel;
};

struct AvbdRowSupport
{
	PxU32 block;
	PxReal weight;
	// Only rigid supports use a body-local point. Particle supports use their
	// block position directly.
	PxVec3 localPoint;
};

// Borrowed typed payloads for the common contact evaluators.
struct AvbdContactGeometryView
{
 const PxArray<AvbdContactPlaneGeometry>& planes;
 const PxArray<AvbdContactFrameGeometry>* frames;
 const KernelTable* kernels;
 const AvbdNodalContact* nodal=NULL;
 AvbdContactGeometryView(const PxArray<AvbdContactPlaneGeometry>& p)
  :planes(p),frames(NULL),kernels(NULL) {}
 AvbdContactGeometryView(const PxArray<AvbdContactPlaneGeometry>& p,
  const PxArray<AvbdContactFrameGeometry>& f,const KernelTable& k)
  :planes(p),frames(&f),kernels(&k) {}
};

static const PxU32 AVBD_MAX_JOINT_ROWS = 20;
static const PxU32 AVBD_MAX_ARTIC_ROWS = 12;

struct AvbdJointSrc
{
	Constraint* constraint;
    // Index in mJointStates.
    PxU32 payloadIndex;
	PxU32 bodyA;
	PxU32 bodyB;
	PxU32 nbRows;
};

// Ordinary solverPrep history only. A finite four-point material has no AL
// slots, point-lock anchors or per-axis history and allocates none of this.
struct AvbdJointState
{
	PxVec3 body0WorldOffset;
	PxVec3 pointLocalA;
	PxVec3 pointLocalB;
	PxU8 pointLock;
	PxU8 pointInitialized;
	PxU8 passiveLock;
	PxU8 axialCandidate;
	bool linearStep;
	bool passiveWorldStops;
	PxU8 pointOutputForce;
	PxReal pointMinLambda[3];
	PxReal pointMaxLambda[3];
	PxU8 integratedInitialized[AVBD_MAX_JOINT_ROWS];
	PxReal integratedC0[AVBD_MAX_JOINT_ROWS];
	PxReal lambda[AVBD_MAX_JOINT_ROWS];
	PxReal rho[AVBD_MAX_JOINT_ROWS];
};

struct AvbdArticJointSrc
{
	ArticulationJointCore* joint;
	PxU32 parentBody;
	PxU32 childBody;
	PxU32 nbRows;
    // DCD coordinates are immutable across the step, including axes whose limit activates later.
    PxReal startCoordinate[PxArticulationAxis::eCOUNT];
    PxU32 validStartAxes;
	PxReal lambda[AVBD_MAX_ARTIC_ROWS];
	PxReal rho[AVBD_MAX_ARTIC_ROWS];
};

struct AvbdContactWarm
{
	const PxsContactManager* cm;
	// A numerical proof direction, never a force normal. Revalidate against
	// complete current NP supports before reuse, even for a persistent pair.
	PxVec3d proofAxis=PxVec3d(0);
	PxU32 materialKey;
	PxVec3 n;
	// Fresh narrow-phase anchors identify the manifold point.  rA/rB and the
	// paired offset are the material constraint tuple and may remain fixed
	// while a sticking point migrates inside the same NP feature.
	PxVec3 detectionRA;
	PxVec3 detectionRB;
	PxVec3 rA;
	PxVec3 rB;
	PxVec3 t0;
	PxReal lambda;
	PxReal lambdaT0;
	PxReal lambdaT1;
	PxReal rho;
	PxReal rhoT0;
	PxReal rhoT1;
	PxReal contactOffset;
	PxU8 stick;
	PX_FORCE_INLINE PxVec3 tangent1() const { return n.cross(t0); }
};

// Per-step velocity complementarity program.  Quantities derived from the
// frozen solve-start pose/velocity are compiled once; only accumulated
// impulses and current constrained velocities change during the GS sweeps.
struct AvbdFixedReaction
{
    PxU32 row, writeback;
    PxReal sign;
    PxVec3 arm;
};

static const PxU32 AVBD_DEFORMABLE_ITERS_MAX = 128;

class DeformableVolume;
class DeformableSurface;

struct AvbdSoftBoundaryEdgeTopology
{
	PxU32 v0, v1;
	PxU32 face0, face1;
};

// Rest element program and instance state for an island deformable volume.
struct AvbdIslandSoftCache
{
	AvbdNodalVolumeElement* nodalRest;
    // Certified initial-iterate chart for a volume on stationary parallel plane rows.
    PxVec3 supportNormal,previousSupportNormal;
    PxReal supportFraction,supportFriction,maximumSpeedSquared;
    bool planarSupport;
    bool hasContact;
    // Last unforced support, for the initial iterate only. Do not dereference a
    // saved manager address. Its birth epoch distinguishes recycled storage.
    bool unforced, carryPlaneResponse, multipleSupports;
    const PxsContactGeometry* supportPair;
    PxU64 supportBirth, supportEpoch;
    PxVec3 planeAxis;
    PxReal planeOffset;
    PxU32 publishedStamp;
    PxReal publishedDt;
	const PxTetrahedronMesh* nodalRestMesh;
	const PxDeformableVolumeAuxData* nodalRestAux;
	DeformableVolume* volume;
	AvbdSoftParticle* particles;
	PxU32 nbTets;
	PxU32 nbParticles;
	PxU32 blockStart;
	PxU32 liveStamp;
	PxU8 coupled; // 1: defer writeback; same-snapshot 3x3 + 6x6
};

// One GPU workgroup owns the complete vertex set. Each mask is a set of
// independent triangle lanes, consumed in the same order by the CPU Table.
struct AvbdMembraneCache;
struct AvbdMembranePacket
{
    PxU32 faceOffsets[32]={},masks[32]={},nodeOffsets[32]={};
    const AvbdMembraneCache* ownerCache=NULL;
    PxU32 seedNode=0,packetIndex=0;
    PxU8 rows=0,nodes=0,passes=0,parallelFaces=0;
};
struct AvbdMembraneCoarseBlock
{
    PxU32 nodeBegin=0,nodeEnd=0;
    PxU32 boundaryTriBegin=0,boundaryTriEnd=0;
    PxU32 allTriBegin=0,allTriEnd=0;
    PxU32 boundaryHingeBegin=0,boundaryHingeEnd=0;
    PxU32 allHingeBegin=0,allHingeEnd=0;
};
struct AvbdMembraneCoarseBoundaryTri
{
    PxU32 triIndex;
    PxU8 corner; // inside corner if sign > 0, outside corner if sign < 0
    PxI8 sign;   // +1 if 1 corner inside, -1 if 2 corners inside
};
struct AvbdMembraneCoarseBoundaryHinge
{
    PxU32 hingeIndex;
    PxU8 mask; // 4-bit mask of corners (0..3) inside this block
};
struct AvbdMembraneCoarseLevel
{
    PxArray<AvbdMembraneCoarseBlock> blocks;
    PxArray<PxU32> nodes;
    PxArray<AvbdMembraneCoarseBoundaryTri> boundaryTris;
    PxArray<PxU32> allTris;
    PxArray<AvbdMembraneCoarseBoundaryHinge> boundaryHinges;
    PxArray<PxU32> allHinges;
    PxArray<PxU32> colorOffsets;
    PxArray<PxU32> colorBlocks;
    void clear()
    {
        blocks.clear();nodes.clear();boundaryTris.clear();allTris.clear();
        boundaryHinges.clear();allHinges.clear();colorOffsets.clear();colorBlocks.clear();
    }
};
struct AvbdStagedTri
{
    const AvbdNodalShellRest* rest;
    PxU8 v[3];
    PxU8 pad;
};
struct AvbdStagedHinge
{
    const AvbdNodalShellRest* rest;
    PxU8 v[4];
};
struct AvbdStagedPacket
{
    PxU32 vertBegin=0,vertEnd=0;
    PxU32 triBegin=0,triEnd=0;
    PxU32 hingeBegin=0,hingeEnd=0;
    PxU32 triIncBegin=0,hingeIncBegin=0;
    PxU32 neighborMask[32]={};
    PxU16 nodeTriOffset[33]={};
    PxU16 nodeHingeOffset[33]={};
    bool valid=false;
};
struct AvbdMembraneCache : PxUserAllocated
{
	PX_NOCOPY(AvbdMembraneCache)
public:
	AvbdMembraneCache() {}
    PxArray<PxU32> offsets,faces;
    PxArray<PxU32> vertNbrOffsets,vertNbrs;
    PxArray<AvbdMembranePacket> packets;
    PxArray<AvbdStagedPacket> stagedPackets;
    PxArray<PxU32> stagedVerts;
    PxArray<AvbdStagedTri> stagedTris;
    PxArray<AvbdStagedHinge> stagedHinges;
    PxArray<PxU8> stagedTriIdx,stagedTriCorner,stagedHingeCorner;
    PxArray<PxU16> stagedHingeIdx;
    PxArray<PxVec3> response;
    AvbdMembraneCoarseLevel coarseLevels[3];
    PxU32 nbCoarseLevels=0;
    PxU32 firstRow=0,published=0;
    PxReal dt=0;
    AvbdNodalReal mu=0,lambda=0,bending=0;
    bool bakedBending=false;
};

struct AvbdSurfaceProgram;
struct AvbdIslandSurfaceCache
{
    PxU64 topologyRevision;
    PxU32 packedStamp,packedSupport,packedBlock,packedMaterial,packedRows;
	AvbdNodalShellRest* nodalRest;
    bool hasContact;
    PxU32 publishedStamp;
    PxReal publishedDt;
    bool bakedFlattening;
    PxReal meanRestArea, longitudinalAreaModulus;
    AvbdMembraneCache* membrane;
    AvbdSurfaceProgram* sheet;
    bool sheetAdmitted;
	const PxTriangleMesh* restMesh;
	DeformableSurface* surface;
	AvbdSoftTri* triangles;
	AvbdSoftBending* bends;
	AvbdSoftParticle* particles;
	AvbdSoftBoundaryEdgeTopology* edges;
	PxU32 nbTriangles;
	PxU32 nbBends;
	PxU32 nbParticles;
	PxU32 nbEdges;
	PxU32 blockStart;
	PxU32 liveStamp;
};

class AvbdDynamicsContext : public DynamicsContextBase
{
	PX_NOCOPY(AvbdDynamicsContext)
public:
	AvbdDynamicsContext(PxcNpMemBlockPool* memBlockPool, Cm::FlushPool& taskPool,
		PxvSimStats& simStats, Cm::VirtualAllocatorCallback& allocator,
		PxsMaterialManager* materialManager, IG::SimpleIslandManager& islandManager,
		PxU64 contextID, PxReal maxBiasCoefficient, PxReal lengthScale,
		PxSceneFlags sceneFlags, PxCudaContextManager* cudaManager);

	virtual ~AvbdDynamicsContext();

	virtual void destroy() PX_OVERRIDE;
	virtual void update(Cm::FlushPool& flushPool, PxBaseTask* continuation,
		PxBaseTask* postPartitioningTask, PxBaseTask* lostTouchTask,
		PxvNphaseImplementationContext* nPhase, PxU32 maxPatchesPerCM,
		PxU32 maxArticulationLinks, PxReal dt, const PxVec3& gravity,
		Cm::PinnableBitMap& changedHandleMap) PX_OVERRIDE;
	virtual void mergeResults() PX_OVERRIDE;
	virtual void setSimulationController(PxsSimulationController* sc) PX_OVERRIDE
	{
		mSimulationController = sc;
	}
	virtual PxSolverType::Enum getSolverType() const PX_OVERRIDE
	{
		return PxSolverType::eAVBD;
	}
	virtual bool supportsReducedCoordinateArticulations() const PX_OVERRIDE
	{
		return mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eENABLE_FEATHERSTONE_COUPLING);
	}
	virtual void onAvbdConfigUpdated() PX_OVERRIDE;
    virtual void invalidateConstraint(const Constraint* constraint) PX_OVERRIDE;
	virtual bool usesInertialDcdContactQuery() const PX_OVERRIDE { return true; }

	const KernelTable& getKernelTable() const
	{
		return mKernels;
	}

private:
	friend class AvbdBlockSolveTask;
    friend class AvbdReadyTask;
    friend class AvbdColorLane;
    friend class AvbdUnifiedPrimalLane;
    bool dispatchUnifiedPrimal();
    void runUnifiedPrimalLane(PxU32 slot);
    void assembleColorLeaf(PxU32 tile);
    void finishColorSplit(PxU32 split);
    void solveUnifiedWideJob(PxU32 scope,PxU32 phase,PxU32 level,PxU32 job);
    template<class Work>void solveLocalWorkJobImpl(PxU32 job,Work& work);
	friend class AvbdAdvanceTask;
	void compileBlockColors();
	enum StepStageStatus : PxU8
	{
		eSTAGE_CONTINUE = 0,
		eSTAGE_YIELD = 1,
		eSTAGE_FINISH = 2
	};
	StepStageStatus advanceStepPreparation();
	StepStageStatus prepareIterationSweep();
	StepStageStatus advancePostPrimalIteration(bool& outBreakLoop);
	void releaseNpLifetime();
	void releaseLostTouchLifetime();
	void advancePrimal();
	void finishStep();
	void buildPointContactProgram(const PxArray<PxU8>& jointPrograms, const PxArray<PxU32>* prebuiltComp = NULL);
	void retirePointNetwork();
    bool pointEndpointCompliance(PxU32 center, const PxVec3* arms, const PxVec3* axes, PxU32 directions,
        PxReal* values, bool& coupled);
    void conditionPointInterface(PxU32 index);
    bool pointBodyRetired(PxU32 body) const
    {
        return mStep.pointIterationLimit && mStep.iteration >= mStep.pointIterationLimit &&
            body < mPointBodyMask.size() && mPointBodyMask[body] != 0;
    }
    bool pointRowRetired(PxU32 bodyA, PxU32 bodyB) const
    {
        return pointBodyRetired(bodyA) || pointBodyRetired(bodyB);
    }
    void preparePrimalSweep();
	void balanceLocalMomentum();
	void solvePrimalBatch();
    void solveLocalBatch(PxU32 begin,PxU32 end,PxU32 stage,PxU32 slot);
    bool dispatchLocalBatch(PxU32 stage);
    bool submitLocalWave(PxU32 stage,PxU32 count,const PxU32* starts,const PxU32* stops,PxU32 firstTile=0);
    PxU32 localItemBlocks(PxU32 block) const;
    PxU32 localItemRows(PxU32 block,PxU32 count) const;
    void bakeLocalColorTasks();
    PxU32 localColorStart(PxU32 color) const;
    PxU32 localDualRows() const;
    void compileComponentBudgets();
    void retireCompletedComponents();
    PxArray<PxU8> mBlockBudget;
    AvbdRowProgram::Ranges mRemainingDual;
    const AvbdRowProgram::Ranges& localDualRanges() const
    {
        return mStep.filteredDual ? mRemainingDual : mRowProgram.dualRows;
    }
    void runColorLane(PxU32 slot);
    void runLocalWaveLane(PxU32 slot,PxU32 begin,PxU32 end,PxU32 stage);
    void executeColorLeaf(PxU32 tile);
    void assembleNodalRows(PxU32 block,PxU32 begin,PxU32 end,AvbdNodalAssembly& out,AvbdNodalOpenChunks* chunks=NULL,
        AvbdShellTrial* shell=NULL);
    void finishNodalAssembly(PxU32 block,const AvbdNodalAssembly& rows,const AvbdNodalAssembly* splitLeaves=NULL,PxU32 splitCount=0,const AvbdNodalOpenChunks* chunks=NULL,
        AvbdShellTrial* shell=NULL);
    PxReal finishRigidAssembly(AvbdLocalBlockState& state,AvbdLocalPartial& partial);
    bool dispatchLocalWork();
    void beginNodalTrial(PxU32 block,const AvbdNodalAssembly& rows,AvbdNodalTrial& trial);
    void evaluateRejectedNodalRow(PxU32 block,PxU32 failed,const AvbdNodalTrial& trial,PxU32 attempt,AvbdNodalEnergy& out);
    void makeNodalCandidate(AvbdNodalTrial& trial);
    bool sampleNodalCandidate(PxU32 row,PxU32 block,const PxVec3& candidate,AvbdNodalReal& energy,
        PxU32 peer=PX_MAX_U32,const PxVec3* peerCandidate=NULL,AvbdNodalTrialVertices* vertices=NULL,
        AvbdLocalTetScratch* tetScratch=NULL);
    void sampleNodalTrial(PxU32 block,PxU32 begin,PxU32 end,const AvbdNodalTrial& trial,PxU32 attempt,AvbdNodalEnergy& out);
    void acceptNodalTrial(PxU32 block,const AvbdNodalAssembly& rows,AvbdNodalTrial& trial,const AvbdNodalEnergy& sample);
    void solveLocalWorkJob(PxU32 job);
    void sampleLocalBlock(const AvbdLocalBlockState& state,PxU32 begin,PxU32 end,AvbdLocalPartial& partial,bool trial);
    void directLocalBlock(AvbdLocalBlockState& state,const AvbdLocalPartial& partial);
    void finishLocalBlockTrial(AvbdLocalBlockState& state,const AvbdLocalPartial& partial,const AvbdRigidTrialStep& trial);
    PxReal solveLocalRigidBlock(PxU32 body);
    bool localRowDomainAdmissible(const AvbdRowConstRef& row,const AvbdRigidPoseView& poses);
    double localBlockInertialEnergy(PxU32 body,const PxTransform& pose) const;
    void validateLocalRow(PxU32 row);
    bool requestStepRecovery();
    void recoverLocalComponents();
    bool localNpCandidateAdmissible(const AvbdRowConstRef& row,const AvbdRigidPoseView& poses);
    void finishLocalProfileWave();
    bool localCapability();
    bool parseStepConfig(bool nativeParticles);
    struct AvbdStepProfileScratch;
    AvbdStepProfileScratch& ensureStepProfileScratch();
	void solvePrimalBlock(PxU32 blockIndex);
	PxReal finishPrimalSweep(bool* coupledDomainStationary);
	AvbdContactGeometryView contactGeometry() const
	{ AvbdContactGeometryView view(mContactPlaneGeometry,mContactFrameGeometry,mKernels);view.nodal=mNodalContacts.begin();return view; }
	void initSolverBody(AvbdSolverBody& b, PxsBodyCore& core, PxsRigidBody* rigid,
		const PxVec3& gravity, PxReal dt);
	void collectArticulationLinks(PxReal dt, const PxVec3& gravity);
	// A step-owned copy of the NP facts consumed by the shared scalar-row writer.
    // One entry per rigid NP row. Modifiers are local to this contact, so
    // neither the body state nor a joint sharing that body is rescaled.
    struct NpResponse
    {
        PxVec3 target;
        PxReal slidingFriction;
        PxConstraintInvMassScale scale;
        PxFrictionPatch* frictionReport;
        bool coupledDomain; // Complete support envelope owns this point's normal and report.
    };
    PxArray<NpResponse> mNpResponses;
    PX_FORCE_INLINE bool usesNpMaterial(PxU32 index) const
    {
        // Hybrid articulation rows have a separate velocity pass when
        // complete rigid domains are disabled. Never replay its impulses.
        if(!mStep.usesCommonStepContract()) return true;
        return mNpDomainMode == 2 ? !mNpResponses[index].coupledDomain : independentPair(mRows[index].header());
    }
    struct NpPoint
    {
        NpResponse response;
        const PxsContactManager* manager;
        PxReal* report;
        PxU32 slot, a, b, material, spheres, pointShape;
        PxVec3 n, point, centers[2];
        PxReal friction, restitution, damping, maxImpulse, separation, restDistance;
        bool accelerationSpring;
    };
    struct NpImpulseOutput { PxReal* impulses; PxU32 count; };
    struct BodyTouch { PxU32 a,b; };
    struct HostCollectRange
    {
        PxArray<NpPoint> points;
        PxArray<NpImpulseOutput> reports;
        PxArray<BodyTouch> touches;
        PxArray<PxU32> splits;
        PxU32 capturedEnd = 0, budget = 1;
    };
    enum { HostBodiesPerRange = 256, HostManagersPerRange = 256 };
    PxArray<HostCollectRange> mHostRanges;
    // Cumulative contact-edge counts in active island order. Empty on the SDK ordered path.
    PxArray<PxU32> mIslandEdgeEnds;
    void enumerateRigidEdges(PxU32 begin,PxU32 end);
    void collectHostRange(PxU32 index);
    void captureManagers(HostCollectRange& range, PxU32 begin, PxU32 end);
    void recordBodyTouch(PxU32 a, PxU32 b);
    PxU32 collectBodies(PxU32 begin, PxU32 end);
    void prepareCollectedBodies(PxU32 rigidPositionBudget, PxU64 prepareStart);
    struct NpPackRange
    {
        PxU32 begin, end;
        NpPoint* gathered = NULL;
        PxU32 base = 0;
    };
    enum { NpPointsPerRange = 256 };
    void buildContactRows();
    // The NP stream stays owned by the host until all incident soft rows are known.
    struct NpManifold { PxU32 manager, begin, end; bool domainPolicy; };
    PxArray<NpManifold> mNpManifolds;
    PxArray<PxU8> mIndependentRigid;
    void partitionRigidContacts();
    void compileNpDomains();
    PX_FORCE_INLINE bool independentRigid(PxU32 b) const
    {
        return b < mIndependentRigid.size() && mIndependentRigid[b];
    }
    PX_FORCE_INLINE bool independentPair(const AvbdRow& h) const
    {
        return independentRigid(h.bodyA) || independentRigid(h.bodyB);
    }
    void writeContactPoint(const NpPoint& input, const PxArray<AvbdContactWarm>& previous,
        const AvbdContactWarmIndex& index, PxArray<PxU8>& used, PxU64& candidates);
    void packContactRange(PxU32 range);
    PxArray<NpPoint> mNpPackPoints;
    PxArray<NpPackRange> mNpPackRanges;
    PxArray<PxU8> mNpPackUsed;
	void compileHeterogeneousBlocks();
	void compileRowProgram();
    void compileNodalSurfaceRows();
    void packSurfaceRows(PxU32 first,PxU32 end);
    void compileNodalVolumeRows();
    void compileNodalContactRows();
    PxArray<AvbdNodalContact> mNodalContacts;
    PxArray<PxU32> mNodalImpactRows; // Loaded NP rows proposing a volume-particle seed.
    PxArray<PxU32> mAttachmentRows; // First of three Cartesian rows per material point.
    void seedNodalImpact(PxU32 contactIndex);
    bool finishPrimalPreparation();
    bool finishPostWarmPreparation();
    bool beginParallelJointRefresh(bool beginStep, bool fuseDual = false);
    void refreshJointRange(PxU32 begin, PxU32 end, bool beginStep, bool fuseDual);
    bool refreshSingleJointInPlace(PxU32 j);
    void refreshSingleArticJointInPlace(PxU32 a);
    bool finishParallelJointRefresh(bool beginStep);
    void applyDualJointRange(PxU32 begin, PxU32 end);
    void finishJointRange(PxU32 begin, PxU32 end, bool syncDual);
    void finalizeRigidBodyRange(PxU32 begin, PxU32 end, PxReal dt);
    struct AvbdSmallIsland;
    void buildSmallIslands(const PxArray<PxU32>& comp, const PxArray<PxU32>& compSize, PxArray<PxU8>& writable, const PxArray<PxU8>& jointPrograms);
    PxReal runSmallIslandPrimalSweep(const AvbdSmallIsland& isl);
    void runSmallIslandDualSweep(const AvbdSmallIsland& isl, bool writeWarm);
    bool checkSmallIslandConvergence(const AvbdSmallIsland& isl, PxReal primalStep, PxReal feasibilityTolerance, PxU32& convergedSweeps) const;
    void solveSmallIsland(PxU32 islandIdx);
    void finishFallbackSmallIslands();
    bool isTopologyCacheEligible() const;
    bool tryReuseCompiledTopology();
    void saveCompiledTopology();
    PxVec3 warmParticleTarget(const AvbdBlock& block,PxU32 index) const;
    template<class Point> bool warmMaterialAdmissible(const AvbdRowConstRef& row,const Point& point,bool fromStart=false) const;
    void prepareWarmChecks();
    void checkWarmRows(PxU32 maskIndex);
    bool dispatchRowRanges(PxU32 stage,PxU32& cursor,PxU32 end,PxU32 perTask);
    // One immutable initial guess until the row checks join. Later candidate
    // edits invalidate those results and use the ordinary incident-row recheck.
    PxArray<PxVec3> mWarmPoints;
    PxArray<PxTransform> mWarmPoses;
    PxArray<PxU32> mWarmFailureMasks;
    PxArray<PxI64> mNodalImpactVotes; // Transient normal initial-iterate proposals.
    PxArray<AvbdNodalFriction> mNodalFriction, mPreviousNodalFriction;
    PxU32 mNodalFrictionCapacity=0;
    AvbdFrictionOverflow mNodalFrictionOverflow;
    void solveLocalParticleBlock(PxU32 block);
    void solveLocalParticlePair(PxU32 first,PxU32 second);
    PxVec4 sampleNodalLoad(PxU32 block,PxU32 begin,PxU32 end,bool canPair);
    void nominateNodalPartner(PxU32 job);
    PxU32 nominationJobs() const;
    PxU32 nominationRows(PxU32 job) const;
    AvbdWideNomination* mWideNomination=NULL;
    void conditionNodalLoad(PxU32 row);
    PxU32 nodalPartner(PxU32 block) const;
    PxArray<PxU32> mNodalPartners;
    PxArray<PxVec4> mNodalIncidentLoad;
    PxArray<PxVec3> mIncidenceDisplacement;
    PxArray<PxVec3> mIncidenceRotation;
    PxArray<PxU32> mIncidenceTaskShape;
    AvbdColorTasks* mColorTasks=NULL;
    PxU32 incidenceHistoryEnd(bool includeScatter) const;
    PxU32 incidenceHistoryRows(PxU32 job) const;
    void prepareIncidenceHistory(PxU32 block);
    bool compileIncidencePrimal();

    void bakeMembranePackets(AvbdIslandSurfaceCache& surface);
    void bakeCoarseMembraneLevel(AvbdIslandSurfaceCache& surface,AvbdMembraneCoarseLevel& level,PxU32 aggLimit,bool hasBending);
    void solveCoarseMembraneBlock(AvbdIslandSurfaceCache& surface,const AvbdMembraneCoarseLevel& level,PxU32 blockIdx);
    void solveCoarseMembraneRange(PxU32 begin,PxU32 end);
    bool dispatchCoarseMembrane();
    void solveIncidencePrimal(PxU32 row);
    void solveIncidenceUnstagedFallback(const AvbdMembranePacket& packet, PxU32 blockStart, PxU32& localSolves);
    struct ContactPacket {PxU8 rows,entries;};
    PxArray<ContactPacket> mIncidencePackets;
    PxArray<const AvbdMembranePacket*> mIncidenceFacePackets;
    PxArray<PxU32> mIncidenceFacePacketRows;
    PxU32 mIncidenceDirtySupportStart=0;
    void solveIncidenceContact(PxU32 row);
    enum { NodalMatchStage=4, NodalLoadStage=5, IncidenceHistoryStage=6, NodalImpactStage=7, WarmCheckStage=8, SurfacePackStage=9, MaterialSolveStage=10, MaterialResidualStage=11, MaterialIslandStage=12, PointInterfaceStage=13, NpContactPackStage=14, HostCollectStage=15, MaterialCompileStage=16, SheetRangeStage=17, JointRefreshStage=18, DualJointStage=19, DualContactStage=20, FinishJointsStage=21, FinalizeBodiesStage=22, IslandSolveStage=23, ContactConditionStage=24, FeatherstoneStepStage=25, MaterialColoredSpinStage=26, RigidColorSpinStage=27, LocalStageCount=28 };
    AvbdNodalShellSampleT<AvbdNodalReal> sampleNodalRow(PxU32 row,PxU32 block,const PxVec3* candidate=NULL,
        PxU32 peer=PX_MAX_U32,const PxVec3* peerCandidate=NULL,AvbdNodalWorkT<AvbdNodalReal>* work=NULL,
        AvbdNodalPlaneRange* plane=NULL,AvbdNodalTrialVertices* vertices=NULL,PxReal* rowOpenRadius=NULL,
        AvbdLocalTetScratch* tetScratch=NULL,AvbdShellContactTrial* sheet=NULL);
    PxU32 gatherNodalHinges(PxU32 block,PxU32 begin,PxU32 end,const PxVec3* candidate,AvbdHingeBatchArgs& args);
    PxU32 gatherNodalHinges8(PxU32 block,PxU32 begin,PxU32 end,const PxVec3* candidate,AvbdHingeBatch8Args& args);
    bool isNodalHinge(PxU32 row) const;
    PxU32 gatherNodalMembranes(PxU32 block,PxU32 begin,PxU32 end,AvbdMembraneBatchArgs& args);
    PxU32 gatherNodalMembranes8(PxU32 block,PxU32 begin,PxU32 end,AvbdMembraneBatch8Args& args);
    PxU32 gatherNodalVolumes8(PxU32 block,PxU32 begin,PxU32 end,AvbdVolumeBatch8Args& args);
    PxU32 firstInvalidNodalRow(PxU32 block,PxU32 begin,PxU32 end,const PxVec3& candidate,AvbdNodalReal& energy,const AvbdNodalAssembly* splitLeaves=NULL,PxU32 splitCount=0,const AvbdNodalOpenChunks* chunks=NULL,
        AvbdShellTrial* shell=NULL);
	void compileVelocityComponents(PxArray<PxU32>& parents) const;
	void buildJointSources(PxU32 nbIslands, const IG::IslandId* islandIds);
	void buildArticJointSources();
	bool refreshJointRows(bool beginStep = false);
	void refreshArticJointRows();
	void warmstartBlocks();
	void traceLocalMomentum(const char* stage,bool output=false) const;
	bool admitWarmstartCandidate();
    template<class Assembly, bool UpperOnly = false> void accumulateRigidConstraintRow(PxU32 i,PxU32 ri,PxReal invH2,Assembly& assembly,
        bool* trackScalar=NULL, double* energyAccum=NULL);
    bool linearizeRigidRow(const AvbdRowConstRef& row,PxU32 i,PxReal& C,PxVec3& jLin,PxVec3& jAng,const AvbdRigidPoseView* candidate=NULL) const;
	void solvePrimalBody(PxU32 i, PxReal invH2,
		PxVec3& outDp, PxVec3& outDth, PxVec3& gradientLinear,
		PxVec3& gradientAngular, PxReal (*metric)[6]=NULL,
		bool* outScalarObjective=NULL, double* outInitialEnergy=NULL);
	double rigidBlockEnergy(PxU32 i, const PxTransform& candidate,
		PxReal invH2) const;
    template<class PoseView>
    double rigidRowEnergy(PxU32 row,PxU32 block,const PoseView& poses,PxReal invH2) const;
    bool solvePrimalRigidGroup(PxU32 root,PxReal invH2);
    void solveLocalRigidGroup(PxU32 root,PxReal invH2);
    template<PxU32 Capacity> void solveLocalRigidGroupKernel(PxU32 root,PxReal invH2);
	PxReal solvePrimalRigidBlock(PxU32 i, PxReal invH2);
	void applyDual();
    void applyDualRange(PxU32 begin,PxU32 end,bool skipSmallIslands=false);
    void applyDualRangeFastRigid(PxU32 begin,PxU32 end,bool skipSmallIslands,bool writeWarm);
    void applyDualRangeFastRigidIndexed(const PxU32* rowIndices,PxU32 count,bool writeWarm);
    void runMaterialColoredSpinWorker();
    void runRigidColorSpinWorker();
	void prepareImpactMaterial(PxReal dt,const PxArray<PxU8>& materialBody,PxU32 materialEnd);
	void compileImpactMaterialRange(PxU32 begin,PxU32 end);
	template<bool InlineSeal> void compileImpactMaterialRangeImpl(PxU32 begin,PxU32 end);
	void sealImpactMaterial();
	void applyHeterogeneousContactMaterial();
	void seedAnchoredJointReactions();
	void writeJointDualState();
	void writeJointConstraintWriteback();
	void balancePivotReactions(const PxArray<PxU32>& parent, PxReal invH);
	void prepareRigidVelocities(PxReal dt);
	void finalizeRigidBodies(PxReal dt);
	void prepareFeatherstoneCoupling(PxReal dt, const PxVec3& gravity);
	void prepareFeatherstoneSelfLoops(PxReal dt);
	void extractFeatherstoneSelfContacts(PxReal dt);
	void solveFeatherstoneSelfLoops(PxReal dt, PxReal invDt, bool velocityIter);
	bool stepFeatherstoneCoupling(bool allowPoseSnap);
	void stepSingleFeatherstoneArticulation(PxU32 articIdx, bool allowPoseSnap,
		bool& outApplied, bool& outPoseMoved, bool& outScaleBoosted);
	void stepFeatherstoneArticulationRange(PxU32 begin, PxU32 end, bool allowPoseSnap);
	bool finishFeatherstoneCouplingStep();
	void finalizeFeatherstoneCoupling();
	PxU32 findFeatherstoneArticIndex(const FeatherstoneArticulation* artic) const;
	bool gatherAndApplyFeatherstoneLinkImpulses(PxReal invDt, PxU32 nbArtics, bool& outAnyApplied);
	void solveFeatherstoneInternalAndSelfSweeps(PxReal dt, PxReal invDt, PxU32 nbArtics, const PxU8* activeMask, bool useAppliedMask);
	void evaluateAndAdaptFeatherstoneTrees(PxReal dt, PxU32 nbArtics, bool& outNeedResync, bool& outAnyScaleBoosted);
	void reFloorBoostedFeatherstoneContacts(PxReal dt, PxReal invDt2);
	bool syncFeatherstoneConsensusPoses(PxReal dt, PxReal invDt, PxReal invDt2, bool allowPoseSnap);
	void retireParticleBlocks();
	bool refreshArticJointRowsInPlace();
	void prepareIslandDeformableVolumes(PxReal dt, const PxVec3& gravity);
	void prepareIslandDeformableSurfaces(PxReal dt, const PxVec3& gravity);
	bool anyCoupledDeformableVolume() const;
	bool anyLiveDeformableSurface() const;
	void clipRigidContactStep(PxU32 bodyIndex, PxVec3& dp, PxVec3& dth) const;
	bool rigidContactCandidateAdmissible(PxU32 bodyIndex, const PxTransform& candidate);
	bool projectNpCandidate(PxU32 bodyIndex, PxTransform& candidate) const;
	void prepareDeformableVelocities(PxReal dt);
	void finalizeDeformableBlocks(PxReal dt);
	void pruneIslandSoftCache();
	void publishIslandSoftCache(AvbdIslandSoftCache& cache);
	void clearIslandSoftCache();
	AvbdIslandSoftCache* getIslandSoftCache(DeformableVolume* volume);
	void clearIslandSurfaceCache();
	void pruneIslandSurfaceCache();
	AvbdIslandSurfaceCache* getIslandSurfaceCache(DeformableSurface* surface);
	PxU32 findBody(const PxsBodyCore* core) const;
	PxTransform bodyPose(PxU32 index, const PxsBodyCore* fallback) const;
	PxU32 solverBodyOf(PxU8 indexType, PxU32 solverBody) const;
	PxU32 contactBody(const PxsIndexedContactManager& cm, PxU32 side,const AvbdBodyIndex& indices) const;

	PxArray<AvbdSolverBody> mBodies;
	PxArray<AvbdBlock> mBlocks;
	AvbdRows mRows;
	PxArray<AvbdRowSupport> mRowSupports;
    PxArray<AvbdRigidGroup> mRigidGroups;
    PxArray<AvbdRigidLoop*> mLoopScratch;
    void solveLoopGroup(PxU32 root,PxReal invH2);
    struct LoopJob {PxU32 root,pivot;};
    PxArray<LoopJob> mLoopJobs;
    PxArray<PxU32> mLoopOwners;
    struct LoopWave {PxU32 count,start[AvbdCpuBatch::TaskLimit],end[AvbdCpuBatch::TaskLimit],beginOwner,endOwner,forks;};
    PxArray<AvbdReadyTask*> mReadyTasks;
    bool dispatchReadyWave(const LoopWave& w);
    void runReadySeed(unsigned first,unsigned end,bool parallel);
    void runReadyBack(unsigned root,unsigned i,bool parallel);
    void runReadySiblings(unsigned root,unsigned pivot);
    void prepareBackTrial(unsigned root,unsigned i);
    PxArray<LoopWave> mLoopWaves;
    PxArray<PxU32> mLoopColors,mLoopOwnerOffsets;
    PxU32 mLoopCursor=0;
    void bakeLoopWaves();
    void sampleLoopRows(PxU32 root,PxU32 pivot);
    bool compileRigidLoops(const PxArray<PxU8>& writable,const PxArray<PxU32>& seedRows,PxArray<PxU32>& scores);
    void bindRigidLoopRows(PxU32 root,const PxArray<PxU32>& memberIndex);
    PxArray<PxU8> mLocalTranslationClosed; // Step-local numerical chart, derived from complete row supports.
    PxArray<PxU8> mPointBodyMask;
    PxArray<PxU8> mRetiredBodyMask, mRetiredArticMask;
    PxArray<PxU32> mPointInterfaceRows;
    PxArray<PxU32> mActiveBlocks, mActiveContactRows;
    PxArray<PxU32> mRigidGroupRoots,mRigidGroupSharedRows;
    PxArray<PxU32> mRigidGroupFactorOffsets;
    PxArray<AvbdRigidGroupRow> mRigidGroupRows;
	PxArray<AvbdContactPlaneGeometry> mContactPlaneGeometry;
	PxArray<AvbdNpDomain> mNpDomains;
	PxU32 mNpDomainUnsupported, mNpDomainPolicyExcluded, mNpDomainUnseparated;
	PxU32 mNpDomainMode;
	PxU32 mNpDomainAxisRecovered;
	PxArray<AvbdContactFrameGeometry> mContactFrameGeometry;
	PxArray<AvbdJointSrc> mJoints, mPrevJoints;
	PxHashSet<const Constraint*> mInvalidatedConstraints;
	PxArray<AvbdJointState> mJointStates, mPrevJointStates;
	PxArray<PxU32> mJointRowOffsets, mArticRowOffsets;
	volatile PxI32 mJointTopologyChanged = 0, mJointHasGrounded = 0, mJointBroken = 0, mIslandTopologyFallback = 0;
	struct AvbdSmallIsland
	{
		PxU32 bodyStart, bodyCount;
		PxU32 orderStart, orderCount;
		PxU32 contactStart, contactCount;
		PxU32 jointStart, jointCount;
		PxU32 articStart, articCount;
		PxU32 rcArticStart, rcArticCount;
		PxU32 pointIfStart, pointIfCount;
		PxU32 minIterations, iterationLimit, topologyFailIter, completedSweeps, convergedSweeps;
		PxReal topologyFailPrimalStep;
		bool contactJointClosure, useChebyshev, hasPointNetwork, hasSpring;
	};
	PxArray<AvbdSmallIsland> mSmallIslands;
	PxArray<PxU32> mIslandBodies, mIslandOrder, mIslandContacts, mIslandJoints, mIslandArtics, mIslandRcArtics, mIslandPointIfs;
	PxArray<PxU8> mSmallIslandBodyMask, mSmallIslandJointMask, mSmallIslandContactMask, mSmallIslandArticMask, mSmallIslandRcArticMask;
	PxArray<AvbdSurfaceProgram*> mSheetPrograms;
	struct AvbdTopologyCache
	{
		bool valid = false;
		PxU32 bodyCount = 0, blockCount = 0, rowCount = 0, contactRowCount = 0, npContactRowCount = 0;
		PxU32 jointCount = 0, articCount = 0, workers = 0;
		PxU32 iterationLimit = 0, minimumIterations = 0, minimumJointIterations = 0;
		PxU32 pointIterationLimit = 0, largeBodyCount = 0, largeJointCount = 0;
		bool contactJointClosure = false, useJointChebyshev = false;
		bool hasPointNetwork = false, allPointNetwork = false, hasPointChebyshev = false;
		bool largeHasArtics = false;
		PxArray<PxU32> bodySig;
		PxArray<PxU64> rowSig;
		PxArray<PxU64> jointSig;
		PxArray<PxU64> articSig;
	};
	AvbdTopologyCache mTopologyCache;
	AvbdBlockColoring mBlockColoring;
	struct AvbdFeatherstoneSelfLoopSource
	{
		Constraint* constraint;
		PxU32 bodyA;
		PxU32 bodyB;
	};
	struct AvbdFeatherstoneSelfLoopRow
	{
		FeatherstoneArticulation* artic;
		PxU32 linkA;
		PxU32 linkB;
		PxVec3 linA;
		PxVec3 angA;
		PxVec3 linB;
		PxVec3 angB;
		PxReal geometricError;
		PxReal velocityTarget;
		PxReal minImpulse;
		PxReal maxImpulse;
		PxReal recipResponse;
		PxReal appliedImpulse;
		PxReal springStiffness;
		PxReal springDamping;
		PxU32 sourceIndex;
		PxU8 isSpring;
		PxU8 isAccelSpring;
		PxU8 outputForce;
	};
	PxArray<AvbdArticJointSrc> mArticJoints;
	PxArray<Cm::SpatialVectorF> mFeatherstoneDeltaVScratch;
	PxArray<PxReal> mFeatherstoneTreeOmega;
	struct AvbdFeatherstoneSelfContactRow
	{
		FeatherstoneArticulation* artic;
		PxU32 linkA;
		PxU32 linkB;
		PxVec3 n;
		PxVec3 t0;
		PxVec3 t1;
		PxVec3 raXn;
		PxVec3 rbXn;
		PxVec3 raXt0;
		PxVec3 rbXt0;
		PxVec3 raXt1;
		PxVec3 rbXt1;
		PxReal gap;
		PxReal mu;
		PxReal recipRespN;
		PxReal recipRespT0;
		PxReal recipRespT1;
		PxReal impN;
		PxReal impT0;
		PxReal impT1;
	};
	PxArray<AvbdFeatherstoneSelfLoopSource> mFeatherstoneSelfLoopSources;
	PxArray<AvbdFeatherstoneSelfLoopRow> mFeatherstoneSelfLoopRows;
	PxArray<AvbdFeatherstoneSelfContactRow> mFeatherstoneSelfContactRows;
	struct AvbdFeatherstoneLinkRecord
	{
		PxU32 bodyIndex;
		PxU32 articIndex;
		PxVec3 prevFsPos;
		PxQuat prevFsRot;
		PxVec3 reqDp;
		PxVec3 reqDth;
		PxVec3 dJLin;
		PxVec3 dJAng;
		double reqWork;
		double actWork;
		double reqGeomSq;
		double actGeomSq;
		bool applied;
	};
	struct AvbdFeatherstoneTreeStats
	{
		PxU32 activeCount;
		double reqWork;
		double actWork;
		double reqGeomSq;
		double actGeomSq;
	};
	struct AvbdFeatherstoneCouplingScratch
	{
		PxHashMap<const FeatherstoneArticulation*, PxU32> articMap;
		PxArray<PxU32> articBodyOffsets;
		PxArray<PxU32> articBodyIndices;
		PxArray<AvbdFeatherstoneLinkRecord> records;
		PxArray<AvbdFeatherstoneTreeStats> treeStats;
		PxArray<PxU8> articApplied;
		PxArray<PxU8> articHasSelf;
		PxArray<PxU8> articResync;
		PxArray<PxVec3> writebackLinImpulses;
		PxArray<PxVec3> writebackAngImpulses;
		volatile PxI32 stepAnyApplied = 0;
		volatile PxI32 stepAnyPoseMoved = 0;
		volatile PxI32 stepAnyScaleBoosted = 0;
	};
	AvbdFeatherstoneCouplingScratch mFeatherstoneScratch;
	PxArray<AvbdArticProxy> mArticProxies;
	PxArray<AvbdContactWarm> mContactWarm, mPreviousContactWarm;
	AvbdContactWarmIndex mContactWarmIndex;
    PxArray<NpImpulseOutput> mNpImpulseOutputs;
	PxArray<PxU8> mMaterialBodyScratch;
	PxArray<PxU8> mMaterialIncidentScratch;
	PxArray<PxU32> mMaterialComponentParentScratch;
	struct AvbdSealedMaterialDelta
	{
		double linA[3], angA[3], linB[3], angB[3];
		PxU32 bodyA, bodyB;
		PxU8 mask;
	};
	PxArray<AvbdMaterialRow> mMaterialRowsScratch;
	PxArray<AvbdSealedMaterialDelta> mMaterialDeltaScratch;
    AvbdContactMaterial mContactMaterial;
    PxArray<AvbdMaterialCoopSlot> mRigidSpinSlots;
    bool advanceContactMaterial();
    void publishContactMaterial();
    void publishNpContactImpulses();
    PxArray<AvbdFixedReaction> mFixedReactions;
    struct AxialLink
    {
        PxU32 body, joint;
        PxVec3 impulse, moment;
    };
    PxArray<AxialLink> mAxialLinks;
    void finishAxialJoints();
    PxArray<PxU32> mReleasedRigidBodies;
	AvbdRowProgram mRowProgram;
	// Per heterogeneous block/contact velocity program: x is the accumulated
	// normal impulse and y/z are the two accumulated Coulomb coordinates.
	PxArray<PxVec3> mHeterogeneousMaterialImpulseScratch;
	PxArray<PxVec3> mChebyPrevPosScratch;
	PxArray<PxVec3> mChebyPrevPrevPosScratch;
	PxArray<PxQuat> mChebyPrevRotScratch;
	PxArray<PxQuat> mChebyPrevPrevRotScratch;
	PxArray<AvbdIslandSoftCache> mIslandSoftCache;
	bool compileSheetProgram();
    bool dispatchSheetRanges();
    PxArray<AvbdIslandSurfaceCache> mIslandSurfaceCache;
	// Rebuilt for each Particle3 solve; capacity survives, GS state does not.
	PxU32 mIslandSoftLiveStamp;
	PxU32 mIslandSurfaceLiveStamp;
	PxU32 mContactRowCount;
    PxU32 mNativeMaterialEnd=0;
    struct SurfaceBatch
    {
        PxU32 cacheIndex,firstRow,firstSupport,firstMaterial,count;
        AvbdNodalReal mu,lambda,bending,elasticViscosity,bendViscosity;
        bool warm,reuseSupports,reuseMaterials;
    };
    PxU64 mSurfaceRevision=0;
    PxArray<SurfaceBatch> mSurfaceBatches;
    PxArray<AvbdRowProgram::PrefixPart> mSurfacePrefix;
    PxArray<AvbdNodalShellMaterial> mNodalShellMaterials;
    PxArray<AvbdNodalVolumeMaterial> mNodalVolumeMaterials;
    PxArray<AvbdNodalMat33> mNodalVolumeStartMetrics;
    PxArray<PxU32> mBalanceParent;
    PxArray<PxU8> mBalanceState;
    PxArray<PxVec3> mBalanceNormal;
    PxArray<double> mBalanceMass;
    PxArray<PxVec3d> mBalanceDefect;
	PxU32 mNpContactRowCount;
	PxU32 mIterations;
	PxReal mLengthScale;
	PxVec3 mGravity;
	KernelTable mKernels;
	AvbdOGCParams mOgc;
	volatile PxI32 mLocalDomainFailed;
	struct StepState
	{
        bool hasGroundedJoint = false;
		PxBaseTask *continuation = NULL;
		PxU32 iteration = 0, minimumIterations = 0, minimumJointIterations = 0, iterationLimit = 0;
		PxU32 convergedContactJointSweeps = 0, convergedHeterogeneousSweeps = 0, nextColor = 0;
        bool reverseColors=false,matchNodal=false,preparingInertia=false;
        PxU32 impactCursor=0, warmMaskCursor=0;
        bool packingRows=false, batchCaptureContacts=false;
        PxU32 npPackCursor=0, hostCursor=0, hostRangeCount=0;
        PxBaseTask* npLifetime = NULL;
        PxBaseTask* lostTouchLifetime = NULL;
        PxU32 surfaceCursor=0;
        bool warmStarted=false;
        bool contactCondPending=false, contactCondDone=false;
        PxU32 contactCondCursor=0;
        PxU64 warmStartTicks=0;
        PxU32 warmCheckedRows=0,warmFailedRows=0;
        PxU64 prepareCheckpoint=0;
        PxU32 nominationCursor=0,loadCursor=0,historyCursor=0;
        bool incidencePrimal=false,hasWideNodes=false;
        PxU32 coarseSurface=0,coarseLevel=0,coarsePass=0,coarseColor=0,coarseActiveSurface=0,coarseActiveLevel=0;
        PxU8 coarsePhase=3;
        PxU32 membranePacketFaces=0,membranePacketColors=0,membraneParallelFaces=0;
        volatile PxI32 membranePrimalSolves=0,contactPrimalSolves=0;
		PxU32 submittedTasks = 0, workers = 0;
        volatile PxI32 nodalSolves=0,nodalPairUpdates=0;
        PxU32 nominationMaxRows=0;
        bool countNodalSolves=false;
        // Opt-in, per-job scratch; the coordinator reads it only after fan-in.
        bool profile=false,localTimeline=false;
        PxU64 compileTicks=0;
        PxU64 backendStart=0,packTicks=0,contactPackTicks=0;
        PxU64 prepareTicks[8]={},localShape[17][3]={};
        PxU64 warmTicks=0,warmDomainTests=0,warmDomainReuses=0;
		PxReal chebyOmega = 1.0f;
		bool hasParticleBlocks = false, rowProgramValid = false, contactJointClosure = false;
        enum StepContract : PxU8
        {
            eCONTRACT_RIGID = 0,
            eCONTRACT_COMMON = 1
        };
        StepContract stepContract = eCONTRACT_RIGID;
        bool researchEnvRequested = false;
        struct AvbdStepConfig
        {
            bool hasLocalIterationOverride = false;
            bool commonStats = false;
            bool strictStep = false;
            bool surfaceStats = false;
            bool scheduleStats = false;
            bool groupTrace = false;
            bool unifiedPrimalTrace = false;
            bool disableTopologyCache = false;
            bool npGeometryCertActive = false;
        };
        AvbdStepConfig config;
        PX_FORCE_INLINE bool usesCommonStepContract() const { return stepContract == eCONTRACT_COMMON; }
        AvbdSurfaceProgram* sheet = NULL;
        PxU32 sheetIndex = 0, sheetIteration = 0;
        bool sheetOnly = false, sheetSweepPrepared = false;
        PxU32 smallIslandCursor = 0, largeBodyCount = 0, largeJointCount = 0;
        bool smallIslandsPending = false, smallIslandsActive = false, largeHasArtics = false, topologyCacheHit = false, rigidSpinPending = false;
        PxU32 localBudget=0,localCursor=0,dualCursor=0,queryCursor=0;
        PxU32 nextBudgetBoundary = PX_MAX_U32;
        bool filteredDual = false;
        PxU64 localBlocks=0,localRows=0,localColorWork=0;
        AvbdRigidGroup retiredGroupStats={};
        PxU32 localColorBuilds=0;
        PxU64 colorTicks=0;
        PxI64 localTaskTicks[LocalStageCount]={};
        PxU64 localWaveTicks[LocalStageCount]={},localCapacityTicks[LocalStageCount]={},localWaves[LocalStageCount]={},localWaveStart=0;
        PxU64 localWorkBoundTicks[LocalStageCount]={},localLongestTicks[LocalStageCount]={};
        PxU32 bakedColorPlans=0,reusedColorPlans=0,bakedColorWaves=0,splitPrimalBlocks=0,splitRowLeaves=0;
        struct HotItem {PxU64 ticks;PxU32 kind,rows;};
        PxU64 criticalItemTicks[4]={},criticalItemRows[4]={},criticalItemCount[4]={};
        PxU64 localStartupTicks[LocalStageCount]={},localDrainTicks[LocalStageCount]={},localLptTicks[LocalStageCount]={};
        PxU64 localReadyIdleTicks[LocalStageCount]={},localWidthIdleTicks[LocalStageCount]={};
        PxU64 localTraceSpan=0,localTraceLpt=0,localTraceLoss=0;
        PxU32 localTraceStage=0,localTraceJobs=0,localTraceLanes=0;
        PxU32 localWaveTaskCount=0;
        PxU32 localWaveStage=0,localWaveJobs=0,localWaveLanes=0;
        PxU32 localQueuePeak=0,localPrimalMaxBlocks=0,localPrimalMaxRows=0,localDualMaxRows=0,localQueryMaxRows=0;
        PxU64 tiledBlocks=0,tiledLeaves=0,tiledJobs=0,tiledWaves=0,tiledScratchBytes=0;
        PxU32 tiledMaxRows=0;
        PxI32 localQueries=0;
        PxI64 localPointVisits=0;
        PxI32 needsRecovery=0;
        PxI32 localPrimalQueries=0,localSearchTrials=0,localSearchExhausted=0;
        PxI64 localPrimalPointVisits=0;
        PxI32 localTransportedProofs=0;
        PxI32 localReselectedProofs=0;
        PxU32 rigidPositionBudget = 1, rigidDualSweeps = 0, pointInterfaceCursor = 0, pointInterfaceEnd = 0;
        PxU32 pointIterationLimit = 0, retiredJointCount = 0, retiredRowEnd = 0;
        PxU32 particleIterationLimit = 0;
        bool particlesRetired = false, jointRowsRefreshedAfterPrimal = false, articLinkPoseMoved = false;
        bool stepProfile=false;
        PxU64 stepPrimalTicks=0,stepRefreshTicks=0,stepDualTicks=0,stepPointIfTicks=0,stepFinishTicks=0;
        PxU64 stepPointIfStart=0,stepPrimalStart=0,stepRefreshStart=0,stepDualStart=0,stepFinishStart=0;
        enum JointRefreshPhase : PxU8
        {
            eJOINT_REFRESH_IDLE = 0,
            eJOINT_REFRESH_BEGIN_STEP = 1,
            eJOINT_REFRESH_POST_WARM = 2,
            eJOINT_REFRESH_ITER = 3
        };
        enum IterPhase : PxU8
        {
            eITER_PRIMAL = 0,
            eITER_REFRESH_AND_DUAL = 1,
            eITER_PARALLEL_DUAL_JOIN = 2,
            eITER_FUSED_CONTACT_DUAL = 10,
            eITER_FUSED_REFRESH_DUAL = 11,
            eITER_POST_DUAL = 12,
            eITER_FEATHERSTONE_STEP = 13
        };
        enum FinishPhase : PxU8
        {
            eFINISH_INIT = 0,
            eFINISH_JOINTS_JOIN = 1,
            eFINISH_VELOCITIES = 2,
            eFINISH_BODIES_JOIN = 3,
            eFINISH_DONE = 4
        };
        JointRefreshPhase jointRefreshPhase = eJOINT_REFRESH_IDLE;
        IterPhase iterPhase = eITER_PRIMAL;
        FinishPhase finishPhase = eFINISH_INIT;
        PxU32 jointRefreshCursor=0,jointRefreshRowBase=0,jointRowTotal=0;
        PxU32 dualJointCursor=0,dualContactCursor=0;
        PxU32 finishJointCursor=0,finishBodyCursor=0;
        PxU32 featherstoneCursor=0;
        bool featherstoneAllowSnap=false;
        PxReal iterPrimalStep=0.0f;
        bool jointRefreshPending=false,jointRefreshBeginStep=false,jointRefreshFuseDual=false,fusedDualDirty=false;
        bool dualPending=false,dualContactPending=false,iterJointTopologyChanged=false;
        bool hasPointNetwork = false, allPointNetwork = false, hasPointChebyshev = false, pointNetworkRetired = false;
        bool materialPending = false;
        bool useJointChebyshev = false, requiresDomainClosure = false;
		bool contactJointConverged = false, lastCoupledDomainStationary = false, sweepPrepared = false;
		bool featherstoneCoupling = false;
		PxReal featherstoneBiasCoeff = 0.8f;
	};
	StepState mStep;
	AvbdAdvanceTask* mColorContinuation=NULL;
	PxArray<AvbdBlockSolveTask*> mBlockTasks;
    PxArray<AvbdColorLane*> mColorLanes;
    struct AvbdStepProfileScratch : public PxUserAllocated
    {
        PX_NOCOPY(AvbdStepProfileScratch)
    public:
        AvbdStepProfileScratch() {}
        void reset()
        {
            PxMemZero(localWaveTaskTicks, sizeof(localWaveTaskTicks));
            PxMemZero(hotItems, sizeof(hotItems));
            PxMemZero(localWaveTaskStarts, sizeof(localWaveTaskStarts));
            PxMemZero(localWaveTaskReady, sizeof(localWaveTaskReady));
            PxMemZero(localWaveTaskThreads, sizeof(localWaveTaskThreads));
            PxMemZero(localTrace, sizeof(localTrace));
        }
        PxU64 localWaveTaskTicks[1024] = {};
        StepState::HotItem hotItems[1024] = {};
        PxU64 localWaveTaskStarts[1024] = {};
        PxU64 localWaveTaskReady[1024] = {};
        PxU64 localWaveTaskThreads[1024] = {};
        PxU64 localTrace[1024][4] = {};
    };
    AvbdStepProfileScratch* mProfileScratch=NULL;
    AvbdLocalWork* mLocalWork=NULL;
	PxArray<PxU32> mColorOffsets,mColorBlocks;
	volatile PxI32 mColorCursor=0;
	PxU32 mColorEnd=0;
	volatile PxI32 mMaterialCursor=0;
	PxU32 mMaterialEnd=0,mMaterialStep=0;
	PxArray<PxReal> mPrimalSteps;
	PxArray<PxU32> mPrimalIdleIteration,mPrimalChangedIteration,mPrimalIdleSkips;
	PxArray<AvbdLocalTetScratch> mLocalTetScratch;
	volatile PxI32 mActivePrimalTasks=0,mPeakPrimalTasks=0;
	bool mEnvCommonStepRequested=false;
	bool mEnvCommonStepInvalid=false;
	bool mEnvLocalBudgetRequested=false;
	bool mEnvLocalBudgetInvalid=false;
    struct TreePhaseProfile
    {
        PxU64 span, work, longest, boundaryWait, waves, retryWaves;
    } mTreeProfile[6];
};

} // namespace Dy
} // namespace physx

#endif
