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

#include "avbd/DyAvbdDynamics.h"
#include "DyAvbdRigidLoop.h"
#include "DyAvbdPointResponse.h"
#include "DyAvbdIncidenceResponse.h"
#include "DyAvbdNonlinearGroup.h"
#include "avbd/DyAvbdColoring.h"
#include "CmTask.h"
#include "task/PxCpuDispatcher.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "foundation/PxAtomic.h"
#include "avbd/DyAvbdVbd.h"
#include "avbd/DyAvbdInternal.h"
#include "avbd/DyAvbdJointCompile.h"
#include "avbd/DyAvbdIterationOps.h"
#include "avbd/DyAvbdContactGeometry.h"
#include "avbd/DyAvbdCoupledDomain.h"

#include "common/PxProfileZone.h"
#include "CmSpatialVector.h"
#include "DyConstraint.h"
#include "DyConstraintPrep.h"
#include "DyFeatherstoneArticulation.h"
#include "DyArticulationJointCore.h"
#include "DyCpuGpuBiasCoefficient.h"
#include "DyIslandManager.h"
#include "DySleep.h"
#include "PxcNpWorkUnit.h"
#include "PxsContactManager.h"
#include "PxsContactManagerState.h"
#include "PxsDeformableContact.h"
#include "PxsIslandSim.h"
#include "PxsRigidBody.h"
#include "PxsSimpleIslandManager.h"
#include "PxConstraint.h"
#include "PxConstraintDesc.h"
#include "PxContact.h"
#include "foundation/PxMath.h"
#include "foundation/PxTime.h"
#include "foundation/PxThread.h"
#include "avbd/DyAvbdCpuBatch.h"
#include "avbd/DyAvbdLocalWork.h"
#include "avbd/DyAvbdColorTasks.h"
#include "foundation/PxBitUtils.h"
#include "foundation/PxMat33.h"
#include "foundation/PxMemory.h"
#include "foundation/PxArray.h"
#include "foundation/PxSort.h"
#include "foundation/PxHashMap.h"
#include "DyDeformableVolume.h"
#include "DyDeformableSurface.h"
#include "geometry/PxTetrahedronMesh.h"
#include "geometry/PxTriangleMesh.h"
#include "mesh/GuTetrahedronMesh.h"
#include "GuIntersectionTriangleBox.h"
#include "PxActor.h"
#include "surface/SurfaceCpu.h"

using namespace physx;
using namespace Dy;



namespace physx
{
namespace Dy
{
namespace {
// Execution bounds only; every queued task stays inside one color/phase.
enum { LocalQueueDepth=4,LocalTaskLimit=AvbdCpuBatch::TaskLimit*LocalQueueDepth,
    LocalDualBatchLimit=256 };
}
// A continuation fan-in, never queued as an empty dispatcher job. The last
// worker advances from release(); when the caller finishes last it keeps its
// existing loop instead, so synchronous dispatch cannot grow the call stack.
class AvbdAdvanceTask : public PxLightCpuTask, public PxUserAllocated
{
	PX_NOCOPY(AvbdAdvanceTask)
	AvbdDynamicsContext &mContext;

  public:
	AvbdAdvanceTask(AvbdDynamicsContext &context, PxU64 id) : mContext(context) { mContextID = id; }
	void run() PX_OVERRIDE {}
	const char *getName() const PX_OVERRIDE { return "AVBD.colorComplete"; }
	bool completeInline() { return PxAtomicDecrement(&mRefCount) == 0; }
    void reserveWave(PxTaskManager& tm,PxU32 count)
    {
        // The caller owns one lane. Publish all dependencies before the
        // first submission, including on a synchronous user dispatcher.
        PX_ASSERT(mRefCount==0 && count>1);
        mTm=&tm;mCont=NULL;mRefCount=PxI32(count);
    }
	void removeReference() PX_OVERRIDE
	{
		if (completeInline())
		{
			PX_SIMD_GUARD;
			mContext.advancePrimal();
		}
	}
};
class AvbdReadyTask : public Cm::Task, public PxUserAllocated
{
	PX_NOCOPY(AvbdReadyTask)
    AvbdDynamicsContext& context;
    PxU32 root=0,first=0,end=0;
public:
    AvbdReadyTask(AvbdDynamicsContext& ctx,PxU64 id):Cm::Task(id),context(ctx){}
    void submit(AvbdAdvanceTask& join,PxU32 r,PxU32 a,PxU32 b)
    {
        root=r;first=a;end=b;mTm=join.getTaskManager();mCont=&join;
        mTm->getCpuDispatcher()->submitTask(*this);
    }
    void runInternal() PX_OVERRIDE
    {if(root==PX_MAX_U32)context.runReadySeed(first,end,true);else context.runReadySiblings(root,first);}
    const char* getName() const PX_OVERRIDE {return "AVBD.sparseBranch";}
};
class AvbdBlockSolveTask : public Cm::Task, public PxUserAllocated
{
	PX_NOCOPY(AvbdBlockSolveTask)
	AvbdDynamicsContext &mContext;

  public:
	AvbdBlockSolveTask(AvbdDynamicsContext &context, PxU64 id) : Cm::Task(id), mContext(context) {}
	PxU32 begin=0,end=0,slot=0;
    bool local=false,coarse=false;
    PxU32 localStage=0;
    void submitDirect(AvbdAdvanceTask& join)
    {
        mTm=join.getTaskManager();mCont=&join;mTm->getCpuDispatcher()->submitTask(*this);
    }
    void runInternal() PX_OVERRIDE
    {if(local)mContext.runLocalWaveLane(slot,begin,end,localStage);
     else if(coarse)mContext.solveCoarseMembraneRange(begin,end);
     else mContext.solvePrimalBatch();}
	const char *getName() const PX_OVERRIDE { return "AVBD.colorBlocks"; }
};
// A stable dispatcher lane addresses the immutable same-color tile program.
// The caller and workers expose up to three more ready tiles each. The same
// fan-in counts every tile before the first submission, including synchronous dispatch.
class AvbdColorLane : public Cm::Task, public PxUserAllocated
{
	PX_NOCOPY(AvbdColorLane)
    AvbdDynamicsContext& mContext;
    const PxU32 mSlot;
public:
    AvbdColorLane(AvbdDynamicsContext& context,PxU64 id,PxU32 slot):Cm::Task(id),mContext(context),mSlot(slot) {}
    void submit(AvbdAdvanceTask& join)
    {
        mTm=join.getTaskManager();mCont=&join;mTm->getCpuDispatcher()->submitTask(*this);
    }
    void runInternal() PX_OVERRIDE { mContext.runColorLane(mSlot); }
    const char* getName() const PX_OVERRIDE { return "AVBD.colorBlocks"; }
};
class AvbdUnifiedPrimalLane : public Cm::Task, public PxUserAllocated
{
	PX_NOCOPY(AvbdUnifiedPrimalLane)
    AvbdDynamicsContext& context;const PxU32 slot;volatile PxI32 mTickets;
public:
    AvbdUnifiedPrimalLane(AvbdDynamicsContext& ctx,PxU64 id,PxU32 index):Cm::Task(id),context(ctx),slot(index),mTickets(0)
    {mTm=ctx.mStep.continuation->getTaskManager();}
    void submit()
    {
        if(PxAtomicIncrement(&mTickets)!=1)return;
        auto& ctx=context;auto& queue=ctx.mColorTasks->unified->flow;queue.enterControl();
        auto* dispatcher=ctx.mStep.continuation->getTaskManager()->getCpuDispatcher();
        do{dispatcher->submitTask(*this);}while(PxAtomicDecrement(&mTickets)!=0);
        if(queue.leaveControl()){PX_SIMD_GUARD;ctx.advancePrimal();}
    }
    void runInternal() PX_OVERRIDE{context.runUnifiedPrimalLane(slot);}
    void release() PX_OVERRIDE
    {
        auto& ctx=context;const auto action=ctx.mColorTasks->unified->flow.retire(slot);
        if(action==UnifiedPrimalFlow::Requeue)submit();
        else if(action==UnifiedPrimalFlow::Complete){PX_SIMD_GUARD;ctx.advancePrimal();}
    }
    const char* getName()const PX_OVERRIDE{return "AVBD.unifiedPrimal";}
};

} // namespace Dy
} // namespace physx


PX_COMPILE_TIME_ASSERT(AVBD_MAX_JOINT_ROWS == MAX_CONSTRAINT_ROWS);

AvbdDynamicsContext::AvbdDynamicsContext(PxcNpMemBlockPool* memBlockPool,
	Cm::FlushPool& taskPool, PxvSimStats& simStats,
	Cm::VirtualAllocatorCallback& allocator, PxsMaterialManager* materialManager,
	IG::SimpleIslandManager& islandManager, PxU64 contextID,
	PxReal maxBiasCoefficient, PxReal lengthScale, PxSceneFlags sceneFlags, PxCudaContextManager* cudaManager)
	: DynamicsContextBase(memBlockPool, taskPool, simStats, allocator,
		  materialManager, islandManager, contextID, maxBiasCoefficient,
		  lengthScale, sceneFlags)
	, mNpDomainUnsupported(0)
	, mNpDomainPolicyExcluded(0)
	, mNpDomainUnseparated(0)
	, mNpDomainMode(0)
	, mNpDomainAxisRecovered(0)
	, mIslandSoftLiveStamp(0)
	, mIslandSurfaceLiveStamp(0)
	, mContactRowCount(0)
	, mNpContactRowCount(0)
	, mIterations(AVBD_ITERS_CONTACT)
	, mLengthScale(lengthScale)
	, mGravity(0.0f)
	, mKernels(KernelTable::makeAvbdCpu(PxAvbdCpuIsaMode::eAUTO, false))
	, mLocalDomainFailed(0)
{
	PX_UNUSED(cudaManager);
	PxMemZero(mTreeProfile, sizeof(mTreeProfile));
	mOgc.contactRadius = 0.04f * lengthScale;
	mOgc.contactStiffness = 1.0e5f;
	mOgc.safetyRelax = 0.45f;
	mOgc.tau = -1.0f;
}

AvbdDynamicsContext::~AvbdDynamicsContext()
{
    for(auto* task:mReadyTasks)PX_DELETE(task);
    for(auto* loop:mLoopScratch)PX_DELETE(loop);
    PX_DELETE(mLocalWork);
    PX_DELETE(mColorTasks);
    PX_DELETE(mWideNomination);
    PX_DELETE(mProfileScratch); mProfileScratch=NULL;
	clearIslandSoftCache();
	clearIslandSurfaceCache();
	for(PxU32 i=0;i<mBlockTasks.size();++i) PX_DELETE(mBlockTasks[i]);
	for(auto* lane:mColorLanes)PX_DELETE(lane);
	PX_DELETE(mColorContinuation);
}

void AvbdDynamicsContext::destroy()
{
	this->~AvbdDynamicsContext();
	PX_FREE_THIS;
}

namespace
{
bool avbdReadTetIndices(const PxTetrahedronMesh& mesh, PxU32 tet, PxU32 out[4])
{
	if(tet >= mesh.getNbTetrahedrons())
		return false;
	const bool idx16 = mesh.getTetrahedronMeshFlags() & PxTetrahedronMeshFlag::e16_BIT_INDICES;
	if(idx16)
	{
		const PxU16* idx = reinterpret_cast<const PxU16*>(mesh.getTetrahedrons());
		out[0] = idx[tet * 4 + 0];
		out[1] = idx[tet * 4 + 1];
		out[2] = idx[tet * 4 + 2];
		out[3] = idx[tet * 4 + 3];
	}
	else
	{
		const PxU32* idx = reinterpret_cast<const PxU32*>(mesh.getTetrahedrons());
		out[0] = idx[tet * 4 + 0];
		out[1] = idx[tet * 4 + 1];
		out[2] = idx[tet * 4 + 2];
		out[3] = idx[tet * 4 + 3];
	}
	return true;
}

bool avbdReadTriIndices(const PxTriangleMesh& mesh, PxU32 tri, PxU32 out[3])
{
	if(tri >= mesh.getNbTriangles())
		return false;
	if(mesh.getTriangleMeshFlags() & PxTriangleMeshFlag::e16_BIT_INDICES)
	{
		const PxU16* idx = reinterpret_cast<const PxU16*>(mesh.getTriangles());
		out[0] = idx[tri * 3 + 0];
		out[1] = idx[tri * 3 + 1];
		out[2] = idx[tri * 3 + 2];
	}
	else
	{
		const PxU32* idx = reinterpret_cast<const PxU32*>(mesh.getTriangles());
		out[0] = idx[tri * 3 + 0];
		out[1] = idx[tri * 3 + 1];
		out[2] = idx[tri * 3 + 2];
	}
	return true;
}
} // namespace

void AvbdDynamicsContext::clearIslandSoftCache()
{
	for(PxU32 i = 0; i < mIslandSoftCache.size(); ++i)
		avbdFreeIslandSoftBlocks(mIslandSoftCache[i]);
	mIslandSoftCache.forceSize_Unsafe(0);
}

AvbdIslandSoftCache* AvbdDynamicsContext::getIslandSoftCache(DeformableVolume* volume)
{
	for(PxU32 i = 0; i < mIslandSoftCache.size(); ++i)
	{
		if(mIslandSoftCache[i].volume == volume)
			return &mIslandSoftCache[i];
	}
	return NULL;
}

bool AvbdDynamicsContext::anyCoupledDeformableVolume() const
{
	for(PxU32 i = 0; i < mIslandSoftCache.size(); ++i)
	{
		if(mIslandSoftCache[i].coupled &&
			mIslandSoftCache[i].liveStamp == mIslandSoftLiveStamp)
			return true;
	}
	return false;
}

bool AvbdDynamicsContext::anyLiveDeformableSurface() const
{
	for(PxU32 i = 0; i < mIslandSurfaceCache.size(); ++i)
		if(mIslandSurfaceCache[i].liveStamp == mIslandSurfaceLiveStamp)
			return true;
	return false;
}

namespace
{
// The simulation tetrahedra are the AVBD unknowns; collision vertices are an
// embedded view of those unknowns.  This is the Host equivalent of
// PxDeformableVolumeExt::updateEmbeddedCollisionMesh and uses the same cooked
// tet remap/barycentric contract.
bool avbdWriteEmbeddedCollisionPositions(DeformableVolume& volume,
	DeformableVolumeCore& core)
{
	PxTetrahedronMesh* collisionMesh = volume.getCollisionMesh();
	PxTetrahedronMesh* simulationMesh = volume.getSimulationMesh();
	if(!core.positionInvMass || !core.simPositionInvMass || !collisionMesh || !simulationMesh)
		return false;

	const PxU32 nbCollisionVertices = collisionMesh->getNbVertices();
	const PxU32 nbSimulationVertices = simulationMesh->getNbVertices();
	// Equal vertex counts do not imply an identity embedding. Use the cooked
	// mapping for publication, as for contact supports and the SDK extension.

	Gu::DeformableVolumeAuxData* aux =
		static_cast<Gu::DeformableVolumeAuxData*>(volume.getAuxData());
	if(!aux || !aux->mVertsRemapInGridModel || !aux->mVertsBarycentricInGridModel)
		return false;

	const void* tetrahedra = simulationMesh->getTetrahedrons();
	const PxU32 nbTetrahedra = simulationMesh->getNbTetrahedrons();
	if(!tetrahedra || nbTetrahedra == 0)
		return false;
	const bool sixteenBit = simulationMesh->getTetrahedronMeshFlags().isSet(
		PxTetrahedronMeshFlag::e16_BIT_INDICES);
	const PxU16* tets16 = static_cast<const PxU16*>(tetrahedra);
	const PxU32* tets32 = static_cast<const PxU32*>(tetrahedra);

	for(PxU32 i = 0; i < nbCollisionVertices; ++i)
	{
		const PxU32 tet = aux->mVertsRemapInGridModel[i];
		if(tet >= nbTetrahedra)
			return false;
		PxU32 ids[4];
		for(PxU32 j = 0; j < 4; ++j)
		{
			ids[j] = sixteenBit ? PxU32(tets16[4 * tet + j]) : tets32[4 * tet + j];
			if(ids[j] >= nbSimulationVertices)
				return false;
		}
		const PxReal* w = aux->mVertsBarycentricInGridModel + 4 * i;
		PxVec4 embedded = core.simPositionInvMass[ids[0]] * w[0] +
			core.simPositionInvMass[ids[1]] * w[1] +
			core.simPositionInvMass[ids[2]] * w[2] +
			core.simPositionInvMass[ids[3]] * w[3];
		embedded.w = 1.0f;
		core.positionInvMass[i] = embedded;
	}
	return true;
}

} // namespace

void AvbdDynamicsContext::publishIslandSoftCache(AvbdIslandSoftCache& cache)
{
	DeformableVolume* vol = cache.volume;
	if(!vol || !cache.particles)
		return;
	DeformableVolumeCore& core = vol->getCore();
	if(!core.simPositionInvMass || !core.simVelocity)
		return;
	// Contact impulses may have changed the velocity after prediction.
	const PxReal limitSq = avbdSpeedLimitSq(core.maxLinearVelocity);
	for(PxU32 i = 0; i < cache.nbParticles; ++i)
	{
		AvbdSoftParticle& p = cache.particles[i];
		avbdLimitSoftVelocity(p.vel, limitSq);
		core.simPositionInvMass[i] = PxVec4(p.p, p.invMass);
		core.simVelocity[i] = PxVec4(p.vel, p.invMass);
	}
	avbdWriteEmbeddedCollisionPositions(*vol, core);
	core.dirtyFlags = PxDeformableVolumeDataFlags(PxDeformableVolumeDataFlag::ePOSITION_INVMASS);
	core.dirtyFlags |= PxDeformableVolumeDataFlag::eSIM_POSITION_INVMASS;
	core.dirtyFlags |= PxDeformableVolumeDataFlag::eSIM_VELOCITY;
}

void AvbdDynamicsContext::pruneIslandSoftCache()
{
	PxU32 w = 0;
	for(PxU32 i = 0; i < mIslandSoftCache.size(); ++i)
	{
		if(mIslandSoftCache[i].liveStamp == mIslandSoftLiveStamp)
		{
			if(w != i)
				mIslandSoftCache[w] = mIslandSoftCache[i];
			++w;
		}
		else
			avbdFreeIslandSoftBlocks(mIslandSoftCache[i]);
	}
	mIslandSoftCache.forceSize_Unsafe(w);
}

// Read-only bounded CSR gather. Reciprocal nominations select disjoint
// two-node patches independently of the worker visitation order.
PxVec4 AvbdDynamicsContext::sampleNodalLoad(PxU32 b,PxU32 first,PxU32 end,bool canPair)
{
    PxReal best=0,weightSum=0;PxVec3 load(0);
    for(PxU32 k=first;k<end;++k)
    {
        const auto row=mRows[mRowProgram.blockRows[k]];
        if(row.header().kernelId!=eAVBD_ROW_KERNEL_NODAL_CONTACT)continue;
        const auto& c=mNodalContacts[row.header().geometryIndex-1];
        if(c.loadNodes[0]==PX_MAX_U32 || c.loadNodes[1]==PX_MAX_U32 || row.scalar().lambda>=0)continue;
        for(PxU32 s=row.header().supportStart;s<row.header().supportStart+row.header().supportCount;++s)
        {
            const auto& support=mRowSupports[s];if(support.block!=b || support.weight==0)continue;
            load+=row.scalar().n*(-row.scalar().lambda*support.weight);
            weightSum+=PxAbs(support.weight);
            const PxU32 side=avbdNodalPairSide(c,b),peer=c.loadNodes[1-side];
            if(!canPair || end-first+(mRowProgram.blockOffsets[peer+1]-mRowProgram.blockOffsets[peer])>256)break;
            const PxReal score=PxAbs(support.weight)*c.loadWeights[1-side]*row.scalar().rho;
            if(score>best){best=score;mNodalPartners[b]=peer;}
            break;
        }
    }
    return PxVec4(load,weightSum);
}

void AvbdDynamicsContext::seedNodalImpact(PxU32 index)
{
    const auto& law=mRows[mNativeMaterialEnd-mNodalContacts.size()+index].scalar();
    const PxReal gap=avbdOGCLoadedGap(-law.lambda,law.c.contactRadius,law.c.contactStiffness);
    const auto& contact=mNodalContacts[index];
    const auto nominate=[&](PxU32 block,PxReal displacement)
    {
        const PxU32 direction=(index<<1)|PxU32(displacement<0);
        PxAtomicMax(&mNodalImpactVotes[block],avbdImpactVote(PxAbs(displacement),direction));
    };
    if(contact.geometry->deformable[0] && contact.geometry->deformable[1])
    {
        avbdNominatePairImpact(contact,gap,
            [&](PxU32 block)->const AvbdSoftParticle& {return *mBlocks[block].particle;},nominate);
        return;
    }
    const PxU32 side=contact.geometry->deformable[0]?0:1;
    avbdNominateFixedImpact(contact,side,gap,
        [&](PxU32 block){const auto& p=*mBlocks[block].particle;return p.pHat-p.pStart;},
        [&](PxU32 block,PxReal displacement)
        {
            if(mBlocks[block].particle->invMass>0)nominate(block,side?-displacement:displacement);
        });
}

PxU32 AvbdDynamicsContext::nominationJobs() const
{
    return mBlocks.size()+(mWideNomination?mWideNomination->tree.leaves.size():0);
}

PxU32 AvbdDynamicsContext::nominationRows(PxU32 job) const
{
    if(job<mBlocks.size())
    {
        const PxU32 rows=mRowProgram.blockOffsets[job+1]-mRowProgram.blockOffsets[job];
        return rows>AvbdLocalWork::RowLimit?1:PxMax(1u,rows);
    }
    const auto& tree=mWideNomination->tree;
    const auto& node=tree.nodes[tree.leaves[job-mBlocks.size()]];
    return node.end-node.begin;
}

void AvbdDynamicsContext::nominateNodalPartner(PxU32 job)
{
    if(job<mBlocks.size())
    {
        const PxU32 lo=mRowProgram.blockOffsets[job],hi=mRowProgram.blockOffsets[job+1];
        if(hi-lo<=AvbdLocalWork::RowLimit)mNodalIncidentLoad[job]=sampleNodalLoad(job,lo,hi,true);
        return;
    }
    auto& wide=*mWideNomination;const auto& tree=wide.tree;
    PxU32 id=tree.leaves[job-mBlocks.size()];
    const auto& node=tree.nodes[id];const PxU32 block=tree.states[node.state].body;
    if(wide.reduce(id,sampleNodalLoad(block,node.begin,node.end,false)))
        mNodalIncidentLoad[block]=wide.load[tree.states[node.state].root];
}

void AvbdDynamicsContext::conditionNodalLoad(PxU32 index)
{
    const auto& c=mNodalContacts[index];
    auto row=mRows[mNativeMaterialEnd-mNodalContacts.size()+index];
    if(c.loadNodes[0]==PX_MAX_U32 || c.loadNodes[1]==PX_MAX_U32 || row.scalar().lambda>=0)return;
    const auto& head=row.header();const PxVec3 n=row.scalar().n;
    PxReal gap=row.scalar().C0,response=0,collective=0;
    for(PxU32 k=head.supportStart;k<head.supportStart+head.supportCount;++k)
    {
        const auto& support=mRowSupports[k];const auto& p=*mBlocks[support.block].particle;
        gap+=support.weight*n.dot(p.pHat-p.pStart);
        const auto& load=mNodalIncidentLoad[support.block];
        response+=PxAbs(support.weight)*load.w*p.invMass;
        collective+=support.weight*p.invMass*n.dot(load.getXYZ());
    }
    // Freeze the incident loads and take one scalar resolvent of their
    // common predicted gap using the absolute row-sum Delassus majorant.
    // An isolated or already equilibrated row is unchanged.
    if(!(response>0))return;
    const PxReal stiffness=1.f/(mDt*mDt*response);
    row.scalar().lambda=-avbdOGCNormalResolvent(-row.scalar().lambda-stiffness*(gap+mDt*mDt*collective),stiffness,
        row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
    if(row.scalar().c.contactRadius>0)
        row.scalar().rho=avbdOGCLoadedNormalMetric(mDt*mDt*response,-row.scalar().lambda,
            row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
}

PxU32 AvbdDynamicsContext::nodalPartner(PxU32 block) const
{
    if(block>=mNodalPartners.size())return PX_MAX_U32;
    const PxU32 peer=mNodalPartners[block];
    return peer!=PX_MAX_U32 && mNodalPartners[peer]==block?peer:PX_MAX_U32;
}

void AvbdDynamicsContext::bakeMembranePackets(AvbdIslandSurfaceCache& surface)
{
    auto& bake=*surface.membrane;
    bake.vertNbrOffsets.clear();bake.vertNbrs.clear();
    bake.stagedPackets.clear();bake.stagedVerts.clear();bake.stagedTris.clear();bake.stagedHinges.clear();
    bake.stagedTriIdx.clear();bake.stagedTriCorner.clear();bake.stagedHingeIdx.clear();bake.stagedHingeCorner.clear();
    const PxU32 nodeLimit=PxClamp(surface.nbParticles/16u,4u,32u);
    PxArray<PxU32> nodeOwner(surface.nbParticles,PX_MAX_U32);
    for(PxU32 seedTri=0;seedTri<surface.nbTriangles;++seedTri)
    {
        const auto& seedFace=surface.triangles[seedTri];
        const PxU32 sv[3]={seedFace.p0,seedFace.p1,seedFace.p2};
        if(nodeOwner[sv[0]]!=PX_MAX_U32 && nodeOwner[sv[1]]!=PX_MAX_U32 && nodeOwner[sv[2]]!=PX_MAX_U32)continue;
        const PxU32 packetId=bake.packets.size();
        AvbdMembranePacket packet;
        packet.faceOffsets[0]=seedTri;
        packet.seedNode=seedFace.p0;
        packet.ownerCache=&bake;
        packet.packetIndex=packetId;
        for(PxU32 j=0;j<3;++j)
            if(nodeOwner[sv[j]]==PX_MAX_U32 && packet.nodes<nodeLimit)
            {
                nodeOwner[sv[j]]=packetId;
                packet.nodeOffsets[packet.nodes++]=sv[j];
            }
        for(PxU32 head=0;head<packet.nodes && packet.nodes<nodeLimit;++head)
        {
            const PxU32 b=surface.blockStart+packet.nodeOffsets[head];
            for(PxU32 k=mRowProgram.blockOffsets[b];k<mRowProgram.blockOffsets[b+1];++k)
            {
                const PxU32 rLocal=mRowProgram.blockRows[k]-bake.firstRow;
                if(rLocal>=surface.nbTriangles)continue;
                const auto& f=surface.triangles[rLocal];
                const PxU32 fv[3]={f.p0,f.p1,f.p2};
                for(PxU32 j=0;j<3;++j)
                    if(nodeOwner[fv[j]]==PX_MAX_U32)
                    {
                        nodeOwner[fv[j]]=packetId;
                        packet.nodeOffsets[packet.nodes++]=fv[j];
                        if(packet.nodes==nodeLimit)break;
                    }
                if(packet.nodes==nodeLimit)break;
            }
        }
        packet.rows=PxU8(PxMax(1u,PxU32(packet.nodes)));
        packet.passes=3;
        packet.parallelFaces=packet.nodes;
        bake.packets.pushBack(packet);
    }
    const bool hasBending=surface.nbBends>0 && surface.surface && surface.surface->getCore().cpuBendingStiffness>0.f;
    // Conflict scope over every triangle (and hinge when bending > 0) ensures
    // disjointness between vertex packets of the same color (including contact witnesses).
    const PxU32 count=bake.packets.size();
    AvbdBlockColoring graph;PxArray<PxU32> rank(count,0),order(count),incident;
    PxArray<PxU8> active(count,1);
    const auto addVertexScope=[&](const PxU32* verts,PxU32 nVerts)
    {
        incident.clear();
        for(PxU32 j=0;j<nVerts;++j)
        {
            const PxU32 pId=nodeOwner[verts[j]];
            if(pId==PX_MAX_U32)continue;
            bool dup=false;
            for(PxU32 m=0;m<incident.size();++m)if(incident[m]==pId){dup=true;break;}
            if(!dup)incident.pushBack(pId);
        }
        for(PxU32 id:incident)rank[id]+=incident.size()-1;
        graph.addScope(incident.begin(),incident.size(),active);
    };
    for(PxU32 t=0;t<surface.nbTriangles;++t)
    {
        const auto& face=surface.triangles[t];
        const PxU32 v[3]={face.p0,face.p1,face.p2};
        addVertexScope(v,3u);
    }
    if(hasBending)
    {
        for(PxU32 h=0;h<surface.nbBends;++h)
        {
            const auto& bend=surface.bends[h];
            const PxU32 v[4]={bend.opp0,bend.opp1,bend.edgeStart,bend.edgeEnd};
            addVertexScope(v,4u);
        }
    }
    for(PxU32 i=0;i<count;++i)order[i]=i;
    PxSort(order.begin(),order.size(),[&](PxU32 a,PxU32 b){return rank[a]!=rank[b]?rank[a]>rank[b]:a<b;});
    graph.build(order,count,bake.offsets,bake.faces,count);
    bake.bakedBending=hasBending;

    // Prebake topological per-packet L1 staging (including all nodes 0..packet.nodes-1
    // regardless of invMass so dynamic invMass transitions never require rebaking).
    const PxU32 nbVerts=surface.nbParticles;
    PxArray<PxU32> vTriCount(nbVerts+1u,0u),vHingeCount(nbVerts+1u,0u);
    for(PxU32 t=0;t<surface.nbTriangles;++t)
    {
        const auto& f=surface.triangles[t];
        ++vTriCount[f.p0+1u];++vTriCount[f.p1+1u];++vTriCount[f.p2+1u];
    }
    for(PxU32 i=1;i<=nbVerts;++i)vTriCount[i]+=vTriCount[i-1u];
    PxArray<PxU32> vTris(surface.nbTriangles*3u),vTriCursor(nbVerts,0u);
    for(PxU32 t=0;t<surface.nbTriangles;++t)
    {
        const auto& f=surface.triangles[t];
        const PxU32 v[3]={f.p0,f.p1,f.p2};
        for(PxU32 c=0;c<3;++c)vTris[vTriCount[v[c]]+vTriCursor[v[c]]++]=t;
    }
    bake.vertNbrOffsets.resize(nbVerts+1u,0u);
    {
        PxArray<PxU32> nbrStamp(nbVerts,0u);
        for(PxU32 v=0;v<nbVerts;++v)
        {
            const PxU32 stamp=v+1u;
            nbrStamp[v]=stamp;
            for(PxU32 k=vTriCount[v];k<vTriCount[v+1u];++k)
            {
                const auto& f=surface.triangles[vTris[k]];
                const PxU32 fv[3]={f.p0,f.p1,f.p2};
                for(PxU32 c=0;c<3;++c)
                    if(nbrStamp[fv[c]]!=stamp){nbrStamp[fv[c]]=stamp;bake.vertNbrs.pushBack(fv[c]);}
            }
            bake.vertNbrOffsets[v+1u]=bake.vertNbrs.size();
        }
    }
    PxArray<PxU32> vHinges;
    if(hasBending)
    {
        for(PxU32 h=0;h<surface.nbBends;++h)
        {
            const auto& b=surface.bends[h];
            ++vHingeCount[b.opp0+1u];++vHingeCount[b.opp1+1u];
            ++vHingeCount[b.edgeStart+1u];++vHingeCount[b.edgeEnd+1u];
        }
        for(PxU32 i=1;i<=nbVerts;++i)vHingeCount[i]+=vHingeCount[i-1u];
        vHinges.resize(surface.nbBends*4u);
        PxArray<PxU32> vHingeCursor(nbVerts,0u);
        for(PxU32 h=0;h<surface.nbBends;++h)
        {
            const auto& b=surface.bends[h];
            const PxU32 v[4]={b.opp0,b.opp1,b.edgeStart,b.edgeEnd};
            for(PxU32 c=0;c<4;++c)vHinges[vHingeCount[v[c]]+vHingeCursor[v[c]]++]=h;
        }
    }
    bake.stagedPackets.resize(count);
    PxArray<PxU16> vertToLocal(nbVerts,0xFFFFu);
    PxArray<PxU32> triStamp(surface.nbTriangles,0u),triLocalMap(surface.nbTriangles,0u);
    PxArray<PxU32> hingeStamp(hasBending?surface.nbBends:0u,0u),hingeLocalMap(hasBending?surface.nbBends:0u,0u);
    enum { MaxOwned=32u,MaxVerts=256u,MaxTris=192u,MaxTriInc=384u,MaxHinges=320u,MaxHingeInc=512u };
    PxU32 localVerts[MaxVerts];
    AvbdStagedTri localTris[MaxTris];
    AvbdStagedHinge localHinges[MaxHinges];
    PxU8 localTriIdx[MaxTriInc],localTriCorner[MaxTriInc];
    PxU16 localHingeIdx[MaxHingeInc];
    PxU8 localHingeCorner[MaxHingeInc];
    for(PxU32 pId=0;pId<count;++pId)
    {
        const auto& pkt=bake.packets[pId];
        auto& sp=bake.stagedPackets[pId];
        sp=AvbdStagedPacket();
        const PxU32 owned=pkt.nodes;
        if(!owned || owned>MaxOwned)continue;
        PxU32 vCount=owned,tCount=0,tInc=0,hCount=0,hInc=0;
        bool ok=true;
        for(PxU32 n=0;n<owned;++n)
        {
            localVerts[n]=pkt.nodeOffsets[n];
            vertToLocal[pkt.nodeOffsets[n]]=PxU16(n);
        }
        const auto addVert=[&](PxU32 v,PxU8& out)
        {
            const PxU16 existing=vertToLocal[v];
            if(existing!=0xFFFFu){out=PxU8(existing);return true;}
            if(vCount>=MaxVerts){ok=false;return false;}
            localVerts[vCount]=v;
            vertToLocal[v]=PxU16(vCount);
            out=PxU8(vCount++);
            return true;
        };
        const PxU32 stamp=pId+1u;
        for(PxU32 n=0;n<owned && ok;++n)
        {
            sp.nodeTriOffset[n]=PxU16(tInc);
            sp.nodeHingeOffset[n]=PxU16(hInc);
            const PxU32 v=pkt.nodeOffsets[n];
            for(PxU32 k=vTriCount[v];k<vTriCount[v+1u] && ok;++k)
            {
                if(tInc>=MaxTriInc){ok=false;break;}
                const PxU32 ti=vTris[k];
                PxU32 tLoc=0;
                if(triStamp[ti]!=stamp)
                {
                    if(tCount>=MaxTris){ok=false;break;}
                    const auto& f=surface.triangles[ti];
                    const PxU32 fv[3]={f.p0,f.p1,f.p2};
                    auto& st=localTris[tCount];
                    st.rest=surface.nodalRest+ti;st.pad=0;
                    for(PxU32 c=0;c<3;++c)if(!addVert(fv[c],st.v[c]))break;
                    if(!ok)break;
                    for(PxU32 c1=0;c1<3;++c1)
                        if(st.v[c1]<owned)
                            for(PxU32 c2=0;c2<3;++c2)
                                if(st.v[c2]<owned)sp.neighborMask[st.v[c1]]|=(1u<<st.v[c2]);
                    triStamp[ti]=stamp;
                    triLocalMap[ti]=tLoc=tCount++;
                }
                else tLoc=triLocalMap[ti];
                const auto& st=localTris[tLoc];
                localTriIdx[tInc]=PxU8(tLoc);
                localTriCorner[tInc]=PxU8(st.v[0]==n?0u:(st.v[1]==n?1u:2u));
                ++tInc;
            }
            if(hasBending)
            {
                for(PxU32 k=vHingeCount[v];k<vHingeCount[v+1u] && ok;++k)
                {
                    if(hInc>=MaxHingeInc){ok=false;break;}
                    const PxU32 hi=vHinges[k];
                    PxU32 hLoc=0;
                    if(hingeStamp[hi]!=stamp)
                    {
                        if(hCount>=MaxHinges){ok=false;break;}
                        const auto& b=surface.bends[hi];
                        const PxU32 hv[4]={b.opp0,b.opp1,b.edgeStart,b.edgeEnd};
                        auto& sh=localHinges[hCount];
                        sh.rest=surface.nodalRest+surface.nbTriangles+hi;
                        for(PxU32 c=0;c<4;++c)if(!addVert(hv[c],sh.v[c]))break;
                        if(!ok)break;
                        for(PxU32 c1=0;c1<4;++c1)
                            if(sh.v[c1]<owned)
                                for(PxU32 c2=0;c2<4;++c2)
                                    if(sh.v[c2]<owned)sp.neighborMask[sh.v[c1]]|=(1u<<sh.v[c2]);
                        hingeStamp[hi]=stamp;
                        hingeLocalMap[hi]=hLoc=hCount++;
                    }
                    else hLoc=hingeLocalMap[hi];
                    const auto& sh=localHinges[hLoc];
                    localHingeIdx[hInc]=PxU16(hLoc);
                    localHingeCorner[hInc]=PxU8(sh.v[0]==n?0u:(sh.v[1]==n?1u:(sh.v[2]==n?2u:3u)));
                    ++hInc;
                }
            }
        }
        sp.nodeTriOffset[owned]=PxU16(tInc);
        sp.nodeHingeOffset[owned]=PxU16(hInc);
        for(PxU32 i=0;i<vCount;++i)vertToLocal[localVerts[i]]=0xFFFFu;
        if(!ok)continue;
        sp.vertBegin=bake.stagedVerts.size();
        for(PxU32 i=0;i<vCount;++i)bake.stagedVerts.pushBack(localVerts[i]);
        sp.vertEnd=bake.stagedVerts.size();
        sp.triBegin=bake.stagedTris.size();
        for(PxU32 i=0;i<tCount;++i)bake.stagedTris.pushBack(localTris[i]);
        sp.triEnd=bake.stagedTris.size();
        sp.hingeBegin=bake.stagedHinges.size();
        for(PxU32 i=0;i<hCount;++i)bake.stagedHinges.pushBack(localHinges[i]);
        sp.hingeEnd=bake.stagedHinges.size();
        sp.triIncBegin=bake.stagedTriIdx.size();
        for(PxU32 i=0;i<tInc;++i){bake.stagedTriIdx.pushBack(localTriIdx[i]);bake.stagedTriCorner.pushBack(localTriCorner[i]);}
        sp.hingeIncBegin=bake.stagedHingeIdx.size();
        for(PxU32 i=0;i<hInc;++i){bake.stagedHingeIdx.pushBack(localHingeIdx[i]);bake.stagedHingeCorner.pushBack(localHingeCorner[i]);}
        sp.valid=true;
    }

    bake.nbCoarseLevels=0;
    bake.coarseLevels[0].clear();bake.coarseLevels[1].clear();bake.coarseLevels[2].clear();
    if(surface.nbParticles>=1024u)
    {
        bakeCoarseMembraneLevel(surface,bake.coarseLevels[0],256u,false);
        bakeCoarseMembraneLevel(surface,bake.coarseLevels[1],64u,false);
        bake.nbCoarseLevels=2u;
    }
    else if(surface.nbParticles>=256u)
    {
        bakeCoarseMembraneLevel(surface,bake.coarseLevels[0],64u,false);
        bake.nbCoarseLevels=1u;
    }
}

void AvbdDynamicsContext::bakeCoarseMembraneLevel(AvbdIslandSurfaceCache& surface,
    AvbdMembraneCoarseLevel& level,PxU32 aggLimit,bool hasBending)
{
    level.clear();
    const auto& bake=*surface.membrane;
    PxArray<PxU32> nodeOwner(surface.nbParticles,PX_MAX_U32);
    PxArray<PxArray<PxU32>> aggNodes;
    for(PxU32 seedTri=0;seedTri<surface.nbTriangles;++seedTri)
    {
        const auto& seedFace=surface.triangles[seedTri];
        const PxU32 sv[3]={seedFace.p0,seedFace.p1,seedFace.p2};
        if(nodeOwner[sv[0]]!=PX_MAX_U32 && nodeOwner[sv[1]]!=PX_MAX_U32 && nodeOwner[sv[2]]!=PX_MAX_U32)continue;
        const PxU32 aggId=aggNodes.size();
        aggNodes.resize(aggId+1u);
        auto& nodes=aggNodes[aggId];
        for(PxU32 j=0;j<3;++j)
            if(nodeOwner[sv[j]]==PX_MAX_U32 && nodes.size()<aggLimit)
            {
                nodeOwner[sv[j]]=aggId;
                nodes.pushBack(sv[j]);
            }
        for(PxU32 head=0;head<nodes.size() && nodes.size()<aggLimit;++head)
        {
            const PxU32 b=surface.blockStart+nodes[head];
            for(PxU32 k=mRowProgram.blockOffsets[b];k<mRowProgram.blockOffsets[b+1];++k)
            {
                const PxU32 rLocal=mRowProgram.blockRows[k]-bake.firstRow;
                if(rLocal>=surface.nbTriangles)continue;
                const auto& f=surface.triangles[rLocal];
                const PxU32 fv[3]={f.p0,f.p1,f.p2};
                for(PxU32 j=0;j<3;++j)
                    if(nodeOwner[fv[j]]==PX_MAX_U32)
                    {
                        nodeOwner[fv[j]]=aggId;
                        nodes.pushBack(fv[j]);
                        if(nodes.size()==aggLimit)break;
                    }
                if(nodes.size()==aggLimit)break;
            }
        }
    }
    const PxU32 aggCount=aggNodes.size();
    if(!aggCount)return;
    PxArray<PxArray<PxU32>> aggAllTris(aggCount),aggAllHinges(aggCount);
    PxArray<PxArray<AvbdMembraneCoarseBoundaryTri>> aggBndTris(aggCount);
    PxArray<PxArray<AvbdMembraneCoarseBoundaryHinge>> aggBndHinges(aggCount);
    AvbdBlockColoring graph;PxArray<PxU32> rank(aggCount,0),order(aggCount),incident;
    PxArray<PxU8> active(aggCount,1);
    const auto addScopeAndReturnDistinct=[&](const PxU32* verts,PxU32 nVerts)
    {
        incident.clear();
        for(PxU32 j=0;j<nVerts;++j)
        {
            const PxU32 id=nodeOwner[verts[j]];
            if(id==PX_MAX_U32)continue;
            bool dup=false;
            for(PxU32 m=0;m<incident.size();++m)if(incident[m]==id){dup=true;break;}
            if(!dup)incident.pushBack(id);
        }
        for(PxU32 id:incident)rank[id]+=incident.size()-1;
        graph.addScope(incident.begin(),incident.size(),active);
    };
    for(PxU32 t=0;t<surface.nbTriangles;++t)
    {
        const auto& face=surface.triangles[t];
        const PxU32 v[3]={face.p0,face.p1,face.p2};
        addScopeAndReturnDistinct(v,3u);
        for(PxU32 o:incident)
        {
            aggAllTris[o].pushBack(t);
            PxU32 inCnt=0,inC=0,outC=0;
            for(PxU32 c=0;c<3;++c)
            {
                if(nodeOwner[v[c]]==o){++inCnt;inC=c;}
                else outC=c;
            }
            if(inCnt==1u)aggBndTris[o].pushBack({t,PxU8(inC),PxI8(1)});
            else if(inCnt==2u)aggBndTris[o].pushBack({t,PxU8(outC),PxI8(-1)});
        }
    }
    if(hasBending)
    {
        for(PxU32 h=0;h<surface.nbBends;++h)
        {
            const auto& bend=surface.bends[h];
            const PxU32 v[4]={bend.opp0,bend.opp1,bend.edgeStart,bend.edgeEnd};
            addScopeAndReturnDistinct(v,4u);
            for(PxU32 o:incident)
            {
                aggAllHinges[o].pushBack(h);
                PxU8 mask=0;
                for(PxU32 c=0;c<4;++c)if(nodeOwner[v[c]]==o)mask|=PxU8(1u<<c);
                if(mask!=0 && mask!=0xFu)aggBndHinges[o].pushBack({h,mask});
            }
        }
    }
    level.blocks.resize(aggCount);
    for(PxU32 a=0;a<aggCount;++a)
    {
        auto& blk=level.blocks[a];
        blk.nodeBegin=level.nodes.size();
        for(PxU32 lid:aggNodes[a])level.nodes.pushBack(lid);
        blk.nodeEnd=level.nodes.size();
        blk.boundaryTriBegin=level.boundaryTris.size();
        for(const auto& bt:aggBndTris[a])level.boundaryTris.pushBack(bt);
        blk.boundaryTriEnd=level.boundaryTris.size();
        blk.allTriBegin=level.allTris.size();
        for(PxU32 ti:aggAllTris[a])level.allTris.pushBack(ti);
        blk.allTriEnd=level.allTris.size();
        blk.boundaryHingeBegin=level.boundaryHinges.size();
        for(const auto& bh:aggBndHinges[a])level.boundaryHinges.pushBack(bh);
        blk.boundaryHingeEnd=level.boundaryHinges.size();
        blk.allHingeBegin=level.allHinges.size();
        for(PxU32 hi:aggAllHinges[a])level.allHinges.pushBack(hi);
        blk.allHingeEnd=level.allHinges.size();
        order[a]=a;
    }
    PxSort(order.begin(),order.size(),[&](PxU32 a,PxU32 b){return rank[a]!=rank[b]?rank[a]>rank[b]:a<b;});
    graph.build(order,aggCount,level.colorOffsets,level.colorBlocks,aggCount);
}

void AvbdDynamicsContext::solveCoarseMembraneBlock(AvbdIslandSurfaceCache& surface,
    const AvbdMembraneCoarseLevel& level,PxU32 blockIdx)
{
    const auto& blk=level.blocks[blockIdx];
    const PxU32 nCount=blk.nodeEnd-blk.nodeBegin;
    if(!nCount || nCount>256u)return;
    const auto& bake=*surface.membrane;
    const PxReal invDt2=1.f/(mDt*mDt);
    PxU64 movableBits[4]={};
    PxU32 movableCount=0;
    bool allMovable=true;
    AvbdNodalReal inertiaMass=0;
    AvbdNodalVec3 inertiaGrad(0);
    for(PxU32 i=0;i<nCount;++i)
    {
        const PxU32 lid=level.nodes[blk.nodeBegin+i];
        const PxU32 b=surface.blockStart+lid;
        const auto& p=*mBlocks[b].particle;
        const PxU32 lo=mRowProgram.blockOffsets[b],hi=mRowProgram.blockOffsets[b+1];
        const bool hasContact=(hi>lo && mRows[mRowProgram.blockRows[hi-1]].header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT);
        if(p.invMass>0.f && !hasContact)
        {
            movableBits[i>>6]|=(1ull<<(i&63u));
            ++movableCount;
            const AvbdNodalReal w=AvbdNodalReal(p.mass)*AvbdNodalReal(invDt2);
            const PxVec3 dp=p.p-p.pHat;
            inertiaMass+=w;
            inertiaGrad+=AvbdNodalVec3(dp.x,dp.y,dp.z)*w;
        }
        else allMovable=false;
    }
    if(!movableCount || !(inertiaMass>AvbdNodalReal(0)))return;
    enum { MaxBndTris=768u };
    AvbdMembraneCoarseBoundaryTri activeTris[MaxBndTris];
    PxU32 activeTriCount=0;
    PxU16 movHash[512];
    const auto hashLid=[](PxU32 k){return ((k*0x9e3779b1u)>>16)&511u;};
    const auto isMov=[&](PxU32 lid)
    {
        PxU32 slot=hashLid(lid);
        while(movHash[slot])
        {
            if(level.nodes[blk.nodeBegin+movHash[slot]-1u]==lid)return true;
            slot=(slot+1u)&511u;
        }
        return false;
    };
    if(!allMovable)
    {
        PxMemZero(movHash,sizeof(movHash));
        for(PxU32 i=0;i<nCount;++i)
        {
            if(!(movableBits[i>>6]&(1ull<<(i&63u))))continue;
            const PxU32 lid=level.nodes[blk.nodeBegin+i];
            PxU32 slot=hashLid(lid);
            while(movHash[slot])slot=(slot+1u)&511u;
            movHash[slot]=PxU16(i+1u);
        }
        for(PxU32 k=blk.allTriBegin;k<blk.allTriEnd;++k)
        {
            const PxU32 ti=level.allTris[k];
            const auto& tri=surface.triangles[ti];
            const PxU32 tv[3]={tri.p0,tri.p1,tri.p2};
            PxU32 inCnt=0,inC=0,outC=0;
            for(PxU32 c=0;c<3;++c)
            {
                if(isMov(tv[c])){++inCnt;inC=c;}
                else outC=c;
            }
            if(inCnt==1u || inCnt==2u)
            {
                if(activeTriCount>=MaxBndTris)return;
                activeTris[activeTriCount++]={ti,PxU8(inCnt==1u?inC:outC),PxI8(inCnt==1u?1:-1)};
            }
        }
    }
    else
    {
        const PxU32 cnt=blk.boundaryTriEnd-blk.boundaryTriBegin;
        if(cnt>MaxBndTris)return;
        for(PxU32 k=blk.boundaryTriBegin;k<blk.boundaryTriEnd;++k)
            activeTris[activeTriCount++]=level.boundaryTris[k];
    }
    if(!activeTriCount)return;
    AvbdNodalAssembly rows;
    rows.gradient=rows.polynomialGradient=inertiaGrad;
    rows.metric=rows.polynomialMetric=AvbdNodalMat33(PxIdentity)*inertiaMass;
    AvbdMembraneBatch8Args posArgs,negArgs;
    posArgs.count=0;negArgs.count=0;
    const auto flushTriBatch=[&](AvbdMembraneBatch8Args& args,PxI8 sign)
    {
        if(!args.count)return true;
        for(PxU32 lane=args.count;lane<AvbdMembraneBatch8Args::Width;++lane)
        {
            args.rest[lane]=args.rest[0];args.mu[lane]=args.mu[0];args.lambda[lane]=args.lambda[0];
            args.corner[lane]=args.corner[0];
            for(PxU32 s=0;s<3;++s)
            {
                args.px[s][lane]=args.px[s][0];args.py[s][lane]=args.py[s][0];args.pz[s][lane]=args.pz[s][0];
            }
        }
        mKernels.launch(AVBD_MEMBRANE_BATCH8,&args);
        const auto& sample=args.output;
        if(!sample.valid)return false;
        if(sign>0)
        {
            rows.gradient+=sample.gradient;rows.metric+=sample.metric;
            rows.polynomialGradient+=sample.gradient;rows.polynomialMetric+=sample.polynomialMetric;
            rows.cubic+=sample.cubic;rows.quartic+=sample.quartic;
        }
        else
        {
            rows.gradient-=sample.gradient;rows.metric+=sample.metric;
            rows.polynomialGradient-=sample.gradient;rows.polynomialMetric+=sample.polynomialMetric;
            rows.cubic-=sample.cubic;rows.quartic+=sample.quartic;
        }
        args.count=0;
        return true;
    };
    const PxReal muReal=PxReal(bake.mu),lambdaReal=PxReal(bake.lambda);
    for(PxU32 m=0;m<activeTriCount;++m)
    {
        const auto& bt=activeTris[m];
        const auto& tri=surface.triangles[bt.triIndex];
        AvbdMembraneBatch8Args& args=(bt.sign>0)?posArgs:negArgs;
        const PxU32 lane=args.count++;
        args.rest[lane]=surface.nodalRest+bt.triIndex;
        args.mu[lane]=muReal;args.lambda[lane]=lambdaReal;
        args.corner[lane]=bt.corner;
        const PxU32 tv[3]={tri.p0,tri.p1,tri.p2};
        for(PxU32 s=0;s<3;++s)
        {
            const PxVec3& tp=mBlocks[surface.blockStart+tv[s]].particle->p;
            args.px[s][lane]=tp.x;args.py[s][lane]=tp.y;args.pz[s][lane]=tp.z;
        }
        if(args.count==AvbdMembraneBatch8Args::Width && !flushTriBatch(args,bt.sign))return;
    }
    if(!flushTriBatch(posArgs,1) || !flushTriBatch(negArgs,-1))return;
    double L[3][3];
    PxVec3T<double> stepD(0.0);
    const PxVec3T<double> gradD(double(rows.gradient.x),double(rows.gradient.y),double(rows.gradient.z));
    const PxMat33T<double> matD(
        PxVec3T<double>(double(rows.metric.column0.x),double(rows.metric.column0.y),double(rows.metric.column0.z)),
        PxVec3T<double>(double(rows.metric.column1.x),double(rows.metric.column1.y),double(rows.metric.column1.z)),
        PxVec3T<double>(double(rows.metric.column2.x),double(rows.metric.column2.y),double(rows.metric.column2.z)));
    if(!avbdFactorNodal3(matD,L) || !avbdSolveFactoredNodal3(L,gradD,stepD))return;
    const AvbdNodalVec3 step(AvbdNodalReal(stepD.x),AvbdNodalReal(stepD.y),AvbdNodalReal(stepD.z));
    if(stepD.magnitudeSquared()<=1.e-16 || !(gradD.dot(stepD)<0.0))return;
    for(PxU32 trial=0;trial<10;++trial)
    {
        const AvbdNodalReal scale=AvbdNodalReal(1)/AvbdNodalReal(1u<<trial);
        const AvbdNodalVec3 accepted=step*scale;
        const PxVec3 candDp(PxReal(accepted.x),PxReal(accepted.y),PxReal(accepted.z));
        if(!candDp.isFinite())continue;
        const AvbdNodalReal len2=accepted.magnitudeSquared();
        const AvbdNodalReal polyChange=accepted.dot(rows.polynomialGradient+rows.polynomialMetric*(accepted*AvbdNodalReal(0.5)))+
            len2*(rows.cubic.dot(accepted)+rows.quartic*len2);
        if(!(polyChange<=AvbdNodalReal(0)))continue;
        bool pathOk=true;
        for(PxU32 m=0;m<activeTriCount && pathOk;++m)
        {
            const auto& bt=activeTris[m];
            const auto& tri=surface.triangles[bt.triIndex];
            const PxU32 tv[3]={tri.p0,tri.p1,tri.p2};
            AvbdNodalVec3 s0[3],s1[3];
            for(PxU32 c=0;c<3;++c)
            {
                const auto& p=*mBlocks[surface.blockStart+tv[c]].particle;
                const bool moves=(bt.sign>0)?(c==bt.corner):(c!=bt.corner);
                const PxVec3 pe=moves?(p.p+candDp):p.p;
                s0[c]=AvbdNodalVec3(p.pStart.x,p.pStart.y,p.pStart.z);
                s1[c]=AvbdNodalVec3(pe.x,pe.y,pe.z);
            }
            pathOk=((s1[1]-s1[0]).cross(s1[2]-s1[0])).magnitudeSquared()>AvbdNodalReal(1.e-16) && avbdMembranePath(s0,s1);
        }
        if(!pathOk)continue;
        for(PxU32 i=0;i<nCount;++i)
            if(movableBits[i>>6]&(1ull<<(i&63u)))
                mBlocks[surface.blockStart+level.nodes[blk.nodeBegin+i]].particle->p+=candDp;
        break;
    }
}

void AvbdDynamicsContext::solveCoarseMembraneRange(PxU32 begin,PxU32 end)
{
    auto& surface=mIslandSurfaceCache[mStep.coarseActiveSurface];
    const auto& level=surface.membrane->coarseLevels[mStep.coarseActiveLevel];
    for(PxU32 idx=begin;idx<end;++idx)
        solveCoarseMembraneBlock(surface,level,level.colorBlocks[idx]);
}

bool AvbdDynamicsContext::dispatchCoarseMembrane()
{
    while(mStep.coarseSurface<mIslandSurfaceCache.size())
    {
        const auto& surface=mIslandSurfaceCache[mStep.coarseSurface];
        if(surface.liveStamp!=mIslandSurfaceLiveStamp || !surface.membrane ||
            mStep.coarseLevel>=surface.membrane->nbCoarseLevels)
        {
            ++mStep.coarseSurface;mStep.coarseLevel=0;mStep.coarsePass=0;mStep.coarseColor=0;
            continue;
        }
        const auto& bake=*surface.membrane;
        const PxU32 actualLevel=(mStep.coarsePhase==2)?(bake.nbCoarseLevels-1u-mStep.coarseLevel):mStep.coarseLevel;
        const auto& level=bake.coarseLevels[actualLevel];
        const PxU32 numColors=level.colorOffsets.size()>1?level.colorOffsets.size()-1:0;
        const PxU32 levelPasses=1u;
        if(mStep.coarseColor>=numColors)
        {
            mStep.coarseColor=0;
            ++mStep.coarsePass;
            if(mStep.coarsePass>=levelPasses)
            {
                mStep.coarsePass=0;
                ++mStep.coarseLevel;
                if(mStep.coarseLevel>=bake.nbCoarseLevels)
                {
                    ++mStep.coarseSurface;mStep.coarseLevel=0;
                }
            }
            continue;
        }
        const bool rev=((mStep.iteration^mStep.coarsePass)&1u)!=0;
        const PxU32 cIdx=rev?(numColors-1u-mStep.coarseColor):mStep.coarseColor;
        const PxU32 begin=level.colorOffsets[cIdx],end=level.colorOffsets[cIdx+1];
        mStep.coarseActiveSurface=mStep.coarseSurface;
        mStep.coarseActiveLevel=actualLevel;
        ++mStep.coarseColor;
        const PxU32 n=end-begin;
        if(!n)continue;
        const PxU32 workers=mStep.continuation?PxClamp(mStep.workers,1u,PxU32(AvbdCpuBatch::TaskLimit)):1u;
        const PxU32 count=mStep.continuation?PxMin(workers,n):1u;
        if(mStep.continuation && count>1u)
        {
            if(!mColorContinuation)mColorContinuation=PX_NEW(AvbdAdvanceTask)(*this,mContextID);
            auto* next=mColorContinuation;
            next->reserveWave(*mStep.continuation->getTaskManager(),count);
            while(mBlockTasks.size()+1u<count)
                mBlockTasks.pushBack(PX_NEW(AvbdBlockSolveTask)(*this,mContextID));
            PxU32 cursor=begin;
            for(PxU32 i=0;i+1u<count;++i)
            {
                const PxU32 rem=end-cursor,tasksLeft=count-i;
                const PxU32 slice=rem/tasksLeft;
                auto* task=mBlockTasks[i];
                task->local=false;task->coarse=true;
                task->begin=cursor;task->end=cursor+slice;task->slot=i;
                cursor+=slice;
                ++mStep.submittedTasks;
                task->submitDirect(*next);
            }
            solveCoarseMembraneRange(cursor,end);
            if(next->completeInline())continue;
            return false;
        }
        solveCoarseMembraneRange(begin,end);
    }
    mStep.coarsePhase=PxU8(mStep.coarsePhase==0?1u:3u);
    return true;
}

bool AvbdDynamicsContext::compileIncidencePrimal()
{
    if(!mStep.localBudget || mNodalShellMaterials.empty() || mNpContactRowCount ||
        !mNodalVolumeMaterials.empty() || !mJoints.empty() || !mArticJoints.empty() ||
        mNativeMaterialEnd!=mRows.size())return false;
    for(const auto& batch:mSurfaceBatches)
        if(!mIslandSurfaceCache[batch.cacheIndex].membrane)return false;
    for(const auto& c:mNodalContacts)
        if(c.geometry->deformable[0] && c.geometry->deformable[1])return false;
    for(const auto& b:mBodies)if(b.core && b.core->lockFlags)return false;
    mStep.incidencePrimal=true;
    const PxU32 first=mNativeMaterialEnd-mNodalContacts.size();
    const PxU32 contactSupStart=mNodalContacts.empty()?mRowSupports.size():mRows[first].header().supportStart;
    const PxU32 oldSize=mIncidenceDisplacement.size();
    if(oldSize<mRowSupports.size())
    {
        mIncidenceDisplacement.resizeUninitialized(mRowSupports.size());
        PxMemZero(mIncidenceDisplacement.begin()+oldSize,size_t(mRowSupports.size()-oldSize)*sizeof(PxVec3));
    }
    else if(oldSize>mRowSupports.size())
        mIncidenceDisplacement.forceSize_Unsafe(mRowSupports.size());
    const PxU32 dirtyStart=PxMin(contactSupStart,mIncidenceDirtySupportStart);
    if(dirtyStart<mRowSupports.size())
        PxMemZero(mIncidenceDisplacement.begin()+dirtyStart,size_t(mRowSupports.size()-dirtyStart)*sizeof(PxVec3));
    mIncidenceDirtySupportStart=contactSupStart;
    mIncidenceRotation.resize(mNodalContacts.size(),PxVec3(0));
    if(mIncidenceFacePackets.size()!=first)
    {
        mIncidenceFacePackets.clear();
        mIncidenceFacePackets.resize(first,NULL);
    }
    else
    {
        for(PxU32 r:mIncidenceFacePacketRows)mIncidenceFacePackets[r]=NULL;
    }
    mIncidenceFacePacketRows.clear();
    PxU32 count=0;
    for(auto& surface:mIslandSurfaceCache)if(surface.liveStamp==mIslandSurfaceLiveStamp && surface.membrane)
    {
        auto& bake=*surface.membrane;
        const bool wantBending=surface.nbBends>0 && surface.surface && surface.surface->getCore().cpuBendingStiffness>0.f;
        if(bake.offsets.empty() || bake.bakedBending!=wantBending)
        {
            bake.offsets.clear();bake.faces.clear();bake.packets.clear();
            bakeMembranePackets(surface);
        }
        count=PxMax(count,bake.offsets.size()-1);
        for(PxU32 c=0;c+1<bake.offsets.size();++c)
            for(PxU32 i=bake.offsets[c];i<bake.offsets[c+1];++i)
            {
                const auto& packet=bake.packets[bake.faces[i]];
                const PxU32 r=bake.firstRow+packet.faceOffsets[0];
                mIncidenceFacePackets[r]=&packet;
                mIncidenceFacePacketRows.pushBack(r);
                if(mStep.countNodalSolves)
                {
                    mStep.membranePacketFaces=PxMax(mStep.membranePacketFaces,PxU32(packet.rows));
                    mStep.membranePacketColors=PxMax(mStep.membranePacketColors,PxU32(packet.passes));
                    mStep.membraneParallelFaces=PxMax(mStep.membraneParallelFaces,PxU32(packet.parallelFaces));
                }
            }
    }
    const PxU32 faceColorCount=count;
    PxArray<PxU32> contactColors(mNodalContacts.size(),PX_MAX_U32);
    mIncidencePackets.clear();mIncidencePackets.resize(mNodalContacts.size(),{0,0});
    PxArray<PxU32> used(count,PX_MAX_U32);
    PxArray<PxU64> blockContactMask(mBlocks.size(),0);
    PxArray<PxU32> nextRigidColor(mBodies.size(),faceColorCount);
    for(PxU32 r=first;r<mNativeMaterialEnd;)
    {
        const auto& head=mRows[r].header();PxU32 rows=1,entries=head.supportCount;
        const PxU32 rigid=PxMin(head.bodyA,head.bodyB);
        const bool dynamicRigid=rigid<mBodies.size() && mBodies[rigid].invMass>0 && !mBodies[rigid].isKinematic;
        // Fixed tiles keep candidate construction independent across eight-row
        // segments. A packet never spans two rigid spatial metrics.
        const PxU32 tileEnd=PxMin(mNativeMaterialEnd,first+((r-first)/8+1)*8);
        while(r+rows<tileEnd && (rigid<mBodies.size() || head.bodyA==head.bodyB))
        {
            const auto& h=mRows[r+rows].header();
            if(PxMin(h.bodyA,h.bodyB)!=rigid || entries+h.supportCount>32)break;
            entries+=h.supportCount;++rows;
        }
        PxU64 forbidden=0;
        const bool highColors=(count-faceColorCount)>=64u;
        for(PxU32 j=0;j<rows;++j)mRowProgram.forEachBlock(r+j,[&](PxU32 b)
        {
            if(b==rigid)return;
            if(b<mBodies.size())
            {
                for(PxU32 k=mRowProgram.blockOffsets[b];k<mRowProgram.blockOffsets[b+1];++k)
                {
                    const PxU32 rb=mRowProgram.blockRows[k];
                    if(rb>=first && contactColors[rb-first]!=PX_MAX_U32)used[contactColors[rb-first]]=r;
                }
                return;
            }
            forbidden|=blockContactMask[b];
            const auto& blk=mBlocks[b];
            const bool useNbr=(!highColors && blk.particleKernel==eAVBD_PARTICLE_KERNEL_TRIANGLE &&
                blk.objectIndex<mIslandSurfaceCache.size() && mIslandSurfaceCache[blk.objectIndex].membrane &&
                !mIslandSurfaceCache[blk.objectIndex].membrane->vertNbrOffsets.empty());
            if(useNbr)
            {
                const auto& surf=mIslandSurfaceCache[blk.objectIndex];
                const auto& nbrOff=surf.membrane->vertNbrOffsets;
                const auto& nbrs=surf.membrane->vertNbrs;
                const PxU32 lid=b-surf.blockStart;
                for(PxU32 ni=nbrOff[lid];ni<nbrOff[lid+1u];++ni)
                    forbidden|=blockContactMask[surf.blockStart+nbrs[ni]];
                for(PxU32 k=mRowProgram.blockOffsets[b];k<mRowProgram.blockOffsets[b+1];++k)
                {
                    const PxU32 incRow=mRowProgram.blockRows[k];
                    if(incRow>=first && contactColors[incRow-first]!=PX_MAX_U32)
                        used[contactColors[incRow-first]]=r;
                }
            }
            else
            {
                for(PxU32 k=mRowProgram.blockOffsets[b];k<mRowProgram.blockOffsets[b+1];++k)
                {
                    const PxU32 incRow=mRowProgram.blockRows[k];
                    const auto& ih=mRows[incRow].header();
                    if(ih.kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL && ih.supportCount==4)continue;
                    if(ih.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT && incRow>=first && contactColors[incRow-first]!=PX_MAX_U32)
                        used[contactColors[incRow-first]]=r;
                    for(PxU32 s=ih.supportStart;s<ih.supportStart+ih.supportCount;++s)
                    {
                        const PxU32 sb=mRowSupports[s].block;
                        if(sb>=mBodies.size())
                        {
                            forbidden|=blockContactMask[sb];
                            if(highColors)
                            {
                                for(PxU32 sk=mRowProgram.blockOffsets[sb];sk<mRowProgram.blockOffsets[sb+1];++sk)
                                {
                                    const PxU32 sr=mRowProgram.blockRows[sk];
                                    if(sr>=first && contactColors[sr-first]!=PX_MAX_U32)used[contactColors[sr-first]]=r;
                                }
                            }
                        }
                    }
                }
            }
        });
        PxU32 c=dynamicRigid?nextRigidColor[rigid]:faceColorCount;
        while(c<count && (((c-faceColorCount)<64u && (forbidden&(1ull<<(c-faceColorCount)))) || used[c]==r))++c;
        if(c==count){used.pushBack(r);++count;}
        if(dynamicRigid)nextRigidColor[rigid]=c+1;
        if((c-faceColorCount)<64u)
        {
            const PxU64 bit=1ull<<(c-faceColorCount);
            for(PxU32 j=0;j<rows;++j)mRowProgram.forEachBlock(r+j,[&](PxU32 b)
            {if(b>=mBodies.size())blockContactMask[b]|=bit;});
        }
        mIncidencePackets[r-first]={PxU8(rows),PxU8(entries)};
        for(PxU32 j=0;j<rows;++j)contactColors[r+j-first]=c;
        r+=rows;
    }
    mColorOffsets.clear();mColorOffsets.resize(count+1,0);
    for(auto& surface:mIslandSurfaceCache)if(surface.liveStamp==mIslandSurfaceLiveStamp && surface.membrane)
    {
        const auto& bake=*surface.membrane;
        for(PxU32 c=0;c+1<bake.offsets.size();++c)
            mColorOffsets[c+1]+=bake.offsets[c+1]-bake.offsets[c];
    }
    for(PxU32 ci=0;ci<mNodalContacts.size();++ci)if(mIncidencePackets[ci].rows)
        ++mColorOffsets[contactColors[ci]+1];
    for(PxU32 i=0;i<count;++i)mColorOffsets[i+1]+=mColorOffsets[i];
    PxArray<PxU32> cursor(mColorOffsets);
    mColorBlocks.resize(mColorOffsets.back());
    for(auto& surface:mIslandSurfaceCache)if(surface.liveStamp==mIslandSurfaceLiveStamp && surface.membrane)
    {
        const auto& bake=*surface.membrane;
        for(PxU32 c=0;c+1<bake.offsets.size();++c)
            for(PxU32 i=bake.offsets[c];i<bake.offsets[c+1];++i)
                mColorBlocks[cursor[c]++]=mBlocks.size()+bake.firstRow+bake.packets[bake.faces[i]].faceOffsets[0];
    }
    for(PxU32 ci=0;ci<mNodalContacts.size();++ci)if(mIncidencePackets[ci].rows)
        mColorBlocks[cursor[contactColors[ci]]++]=mBlocks.size()+first+ci;
    mIncidenceTaskShape.resize(mColorBlocks.size());
    for(PxU32 i=0;i<mColorBlocks.size();++i)
    {
        const PxU32 b=mColorBlocks[i],blocks=localItemBlocks(b);
        mIncidenceTaskShape[i]=(blocks<<16)|localItemRows(b,blocks);
    }
    ++mStep.localColorBuilds;return true;
}

PxU32 AvbdDynamicsContext::incidenceHistoryEnd(bool) const
{
    return mNodalContacts.size();
}

PxU32 AvbdDynamicsContext::incidenceHistoryRows(PxU32) const
{
    return 1;
}

void AvbdDynamicsContext::prepareIncidenceHistory(PxU32 block)
{
    if(block>=mNodalContacts.size())return;
    const PxU32 rowIdx=mNativeMaterialEnd-mNodalContacts.size()+block;
    const auto row=mRows[rowIdx];
    const auto& h=row.header();
    const auto& law=row.scalar();
    const PxU32 rigid=PxMin(h.bodyA,h.bodyB);
    if(rigid<mBodies.size() && mBodies[rigid].invMass>0 && !mBodies[rigid].isKinematic)
    {
        const auto& b=mBodies[rigid];
        const PxReal degree=PxReal(mRowProgram.blockOffsets[rigid+1]-mRowProgram.blockOffsets[rigid]);
        for(PxU32 s=h.supportStart;s<h.supportStart+h.supportCount;++s)if(mRowSupports[s].block==rigid)
        {
            mIncidenceDisplacement[s]=(b.p-b.pHat)/degree;
            mIncidenceRotation[h.geometryIndex-1]=avbdQuatLogWorld(b.qHat,b.q)/degree;
        }
    }
    for(PxU32 s=h.supportStart;s<h.supportStart+h.supportCount;++s)
    {
        const auto& sup=mRowSupports[s];
        if(sup.block>=mBlocks.size() || !mBlocks[sup.block].particle)continue;
        const auto& p=*mBlocks[sup.block].particle;
        if(!(p.invMass>0.f) || sup.weight==0.f){mIncidenceDisplacement[s]=PxVec3(0.f);continue;}
        const PxVec3 dualForce=-(law.n*law.lambda+law.c.t0*law.c.lambdaT0+law.tangent1()*law.c.lambdaT1);
        PxVec3 uSlot=dualForce*(mDt*mDt*sup.weight*p.invMass);
        const PxVec3 nOut=sup.weight>=0.f?law.n:-law.n;
        const PxReal predGap=law.C0+sup.weight*law.n.dot(p.pHat-p.pStart);
        if(predGap<law.c.contactRadius)
        {
            PxU32 contactDeg=0;
            for(PxU32 k=mRowProgram.blockOffsets[sup.block];k<mRowProgram.blockOffsets[sup.block+1];++k)
                if(mRows[mRowProgram.blockRows[k]].header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)++contactDeg;
            const PxReal withdrawn=nOut.dot(p.p-p.pHat)/PxReal(PxMax(1u,contactDeg));
            const PxReal curOut=nOut.dot(uSlot);
            if(withdrawn>curOut)uSlot+=nOut*(withdrawn-curOut);
        }
        mIncidenceDisplacement[s]=uSlot;
    }
}

namespace
{
struct AvbdIncidenceStaticContact
{
    AvbdNodalVec3 axis, origin;
    AvbdNodalReal staticMin, radius, startFloor, staticScale;
};

static PX_FORCE_INLINE void avbdIncludeStaticVertexPlane(
    const AvbdIncidenceStaticContact& s, const PxVec3& p, AvbdNodalPlaneRange& plane)
{
    const AvbdNodalReal hVal = s.axis.dot(AvbdNodalVec3(p.x, p.y, p.z) - s.origin);
    const AvbdNodalReal gap = (hVal + s.staticMin) - s.radius;
    const AvbdNodalReal slack = gap - s.startFloor;
    const AvbdNodalReal guard = AvbdNodalReal(16) * std::numeric_limits<AvbdNodalReal>::epsilon() *
        (PxAbs(hVal) + s.staticScale + PxAbs(s.radius));
    plane.include(s.axis, AvbdNodalReal(1), PxMax(AvbdNodalReal(0), slack - guard));
}

static PX_FORCE_INLINE bool avbdTryBuildStaticVertexContact(
    const AvbdNodalContact& c, const PxArray<AvbdSolverBody>& bodies, AvbdIncidenceStaticContact& outSc)
{
    if (c.projection < AvbdNodalContact::StaticSide0)
        return false;
    const PxU32 soft = c.projection == AvbdNodalContact::StaticSide1 ? 1u : 0u;
    const PxU32 rigid = c.first[1u - soft];
    const bool fixedRigid = (rigid == PX_MAX_U32 || !avbdBodyResponds(bodies[rigid]));
    const bool oneVertex = (c.feature->vertexMask & (1u << soft)) != 0;
    if (!fixedRigid || !oneVertex)
        return false;
    const auto& obstacle = c.geometry->shapes[1u - soft];
    const PxVec3& orig = obstacle.kind == PxsContactShapeGeometry::ePLANE ? obstacle.shapeToWorld.p : c.feature->point[0];
    outSc = { c.axis, AvbdNodalVec3(orig.x, orig.y, orig.z), c.range.staticMinimum,
        c.range.projectedRadius, c.range.startFloor, c.range.staticScale };
    return true;
}

template<typename T>
static PX_FORCE_INLINE bool avbdSolvePlaneConstrainedNodalStep(
    const PxMat33T<T>& mat, const PxVec3T<T>& grad, const AvbdNodalPlaneRange& plane,
    PxVec3T<T>& outStep, T& outDeltaFn)
{
    T L[3][3];
    outStep = PxVec3T<T>(T(0));
    outDeltaFn = T(0);
    if (!avbdFactorNodal3(mat, L) || !avbdSolveFactoredNodal3(L, grad, outStep))
        return false;
    if (plane.parallel && !plane.axis.isZero())
    {
        const PxVec3T<T> pAxis(T(plane.axis.x), T(plane.axis.y), T(plane.axis.z));
        const T d = pAxis.dot(outStep);
        const T bound = PxClamp(d, T(plane.low), T(plane.high));
        if (d != bound)
        {
            PxVec3T<T> response;
            if (!avbdSolveFactoredNodal3(L, -pAxis, response))
                return false;
            const T mob = pAxis.dot(response);
            if (!(mob > T(0)))
                return false;
            outDeltaFn = (bound - d) / mob;
            outStep += response * outDeltaFn;
            if (!outStep.isFinite())
                return false;
        }
    }
    return true;
}

static PX_FORCE_INLINE AvbdNodalReal avbdComputePlaneStepMaxScale(
    const AvbdNodalPlaneRange& plane, const AvbdNodalVec3& step, AvbdNodalReal passOmega)
{
    AvbdNodalReal maxScale = passOmega;
    if (plane.parallel && !plane.axis.isZero())
    {
        const AvbdNodalReal dStep = plane.axis.dot(step);
        if (dStep < AvbdNodalReal(-1.e-12)) maxScale = PxMin(maxScale, plane.low / dStep);
        if (dStep > AvbdNodalReal(1.e-12) && plane.high < AvbdNodalReal(1.e30)) maxScale = PxMin(maxScale, plane.high / dStep);
        maxScale = PxMax(AvbdNodalReal(1), maxScale);
    }
    return maxScale;
}

// Within a single colored node solve only this corner moves. Both the
// staged and the general shell kernels pad unused lanes with lane zero.
static PX_FORCE_INLINE bool avbdSetHingeTrial(AvbdHingeBatch8Args& args,const PxVec3& p)
{
    args.energyOnly=true;
    for(PxU32 lane=0;lane<AvbdHingeBatch8Args::Width;++lane)
    {
        const PxU32 c=args.corner[lane];
        if(c>=4)return false;
        args.px[c][lane]=p.x;args.py[c][lane]=p.y;args.pz[c][lane]=p.z;
    }
    return true;
}

static PX_FORCE_INLINE bool avbdEvalStagedHingeCandidateEnergy(
    KernelTable& kernels, const PxVec3& candP, const PxVec3* localP,
    const AvbdStagedHinge* sHinges, PxReal hingeBending,
    PxU32 hLo, PxU32 hHi, const PxU16* nodeHingeIdx, const PxU8* nodeHingeCorner,
    AvbdHingeBatch8Args* hCache, PxU32 hCacheBatches,
    AvbdNodalReal& outCandHingeEnergy)
{
    outCandHingeEnergy = 0;
    if (hCacheBatches)
    {
        for (PxU32 bi = 0; bi < hCacheBatches; ++bi)
        {
            auto& args = hCache[bi];
            if(!avbdSetHingeTrial(args,candP))return false;
            kernels.launch(AVBD_NODAL_HINGE_BATCH8, &args);
            if (!args.output.valid) return false;
            outCandHingeEnergy += args.output.energy;
        }
        return true;
    }
    for (PxU32 m = hLo; m < hHi;)
    {
        AvbdHingeBatch8Args args;
        args.count = PxMin(PxU32(AvbdHingeBatch8Args::Width), hHi - m);
        args.energyOnly = true;
        for (PxU32 lane = 0; lane < args.count; ++lane)
        {
            const PxU32 mm = m + lane;
            const auto& hinge = sHinges[nodeHingeIdx[mm]];
            const PxU32 selfC = nodeHingeCorner[mm];
            args.rest[lane] = hinge.rest; args.bending[lane] = hingeBending;
            args.corner[lane] = PX_MAX_U32;
            for (PxU32 s = 0; s < 4; ++s)
            {
                const PxVec3& hp = (s == selfC) ? candP : localP[hinge.v[s]];
                args.px[s][lane] = hp.x; args.py[s][lane] = hp.y; args.pz[s][lane] = hp.z;
            }
        }
        for (PxU32 lane = args.count; lane < AvbdHingeBatch8Args::Width; ++lane)
        {
            args.rest[lane] = args.rest[0]; args.bending[lane] = args.bending[0]; args.corner[lane] = PX_MAX_U32;
            for (PxU32 s = 0; s < 4; ++s)
            {
                args.px[s][lane] = args.px[s][0]; args.py[s][lane] = args.py[s][0]; args.pz[s][lane] = args.pz[s][0];
            }
        }
        kernels.launch(AVBD_NODAL_HINGE_BATCH8, &args);
        if (!args.output.valid) return false;
        outCandHingeEnergy += args.output.energy;
        m += args.count;
    }
    return true;
}

static PX_FORCE_INLINE bool avbdAdmitStagedMembraneTrianglePath(
    const AvbdNodalVec3& startE, const AvbdNodalVec3& startF, const AvbdNodalVec3& startN,
    const PxVec3& q0, const PxVec3& q1, const PxVec3& q2)
{
    const AvbdNodalVec3 g(q1.x - q0.x, q1.y - q0.y, q1.z - q0.z);
    const AvbdNodalVec3 h(q2.x - q0.x, q2.y - q0.y, q2.z - q0.z);
    const AvbdNodalVec3 c = g.cross(h);
    const AvbdNodalReal c2 = c.magnitudeSquared();
    if (!(c2 > AvbdNodalReal(1.e-16)))
        return false;
    const AvbdNodalVec3& a = startN;
    const AvbdNodalVec3 bv = (startE.cross(h) + g.cross(startF)) * AvbdNodalReal(0.5);
    const AvbdNodalReal scale2 = PxMax(a.magnitudeSquared(), PxMax(bv.magnitudeSquared(), c2));
    const AvbdNodalReal margin = AvbdNodalReal(8) * std::numeric_limits<AvbdNodalReal>::epsilon() * scale2;
    const auto admits = [&](const AvbdNodalVec3& p0, const AvbdNodalVec3& p1, const AvbdNodalVec3& p2)
    {
        const AvbdNodalVec3 axis = (p0 + p2) * AvbdNodalReal(0.5);
        return axis.dot(p0) > margin && axis.dot(p1) > margin && axis.dot(p2) > margin;
    };
    if (admits(a, bv, c))
        return true;
    const AvbdNodalVec3 ab = (a + bv) * AvbdNodalReal(0.5);
    const AvbdNodalVec3 bc = (bv + c) * AvbdNodalReal(0.5);
    const AvbdNodalVec3 mid = (ab + bc) * AvbdNodalReal(0.5);
    return admits(a, ab, mid) && admits(mid, bc, c);
}
} // namespace

void AvbdDynamicsContext::solveIncidencePrimal(PxU32 index)
{
    const auto& row = mRows[index].header();
    if (row.kernelId == eAVBD_ROW_KERNEL_NODAL_CONTACT) { solveIncidenceContact(index); return; }
    const auto& packet = *mIncidenceFacePackets[index];
    const PxU32 blockStart = mRowSupports[row.supportStart].block - packet.seedNode;
    PxU32 localSolves = 0;
    const AvbdRigidPoseView poses = { mBodies, NULL, NULL, 0 };
    enum
    {
        MaxOwned = 32u, MaxVerts = 256u, MaxTris = 192u, MaxTriInc = 384u,
        MaxHinges = 320u, MaxHingeInc = 512u
    };
    PxU32 localBlock[MaxVerts];
    PxVec3 localP[MaxVerts];
    AvbdIncidenceStaticContact sc[MaxOwned];
    PxVec3 pTilde[MaxOwned], baseP0[MaxOwned];
    AvbdNodalReal inertia[MaxOwned], lastDeltaFn[MaxOwned] = {};
    AvbdNodalPlaneRange basePlane[MaxOwned];
    PxU32 planeContactSlot[MaxOwned];
    PxU32 contactBegin[MaxOwned], contactEnd[MaxOwned];
    PxU8 hasGeneralContact[MaxOwned] = {}, hasSingleStatic[MaxOwned] = {};
    bool anyGeneralContact = false;

    const auto setupNodeTailContact = [&](PxU32 n, PxU32 b, const auto& particle, PxU32& outLo, PxU32& outShellEnd)
    {
        baseP0[n] = localP[n];
        inertia[n] = AvbdNodalReal(particle.mass) / (AvbdNodalReal(mDt) * AvbdNodalReal(mDt));
        const PxU32 lo = mRowProgram.blockOffsets[b], hi = mRowProgram.blockOffsets[b + 1];
        PxU32 shellEnd = hi;
        while (shellEnd > lo && mRows[mRowProgram.blockRows[shellEnd - 1]].header().kernelId == eAVBD_ROW_KERNEL_NODAL_CONTACT)
            --shellEnd;
        outLo = lo; outShellEnd = shellEnd;
        contactBegin[n] = shellEnd; contactEnd[n] = hi;
        PxVec3 uContact(0.f);
        basePlane[n] = AvbdNodalPlaneRange();
        planeContactSlot[n] = PX_MAX_U32;
        PxU32 singleContacts = 0;
        const PxU32 totalContacts = hi - shellEnd;
        for (PxU32 k = shellEnd; k < hi; ++k)
        {
            const PxU32 cRow = mRowProgram.blockRows[k];
            const auto& ch = mRows[cRow].header();
            PxU32 slot = PX_MAX_U32;
            for (PxU32 s = ch.supportStart; s < ch.supportStart + ch.supportCount; ++s)
                if (mRowSupports[s].block == b) { slot = s; uContact += mIncidenceDisplacement[s]; break; }
            AvbdIncidenceStaticContact candSc;
            if (avbdTryBuildStaticVertexContact(mNodalContacts[ch.geometryIndex - 1], mBodies, candSc))
            {
                avbdIncludeStaticVertexPlane(candSc, particle.p, basePlane[n]);
                ++singleContacts;
                planeContactSlot[n] = (singleContacts == 1u && basePlane[n].parallel && slot != PX_MAX_U32) ? slot : PX_MAX_U32;
                if (totalContacts == 1u)
                {
                    hasSingleStatic[n] = 1;
                    sc[n] = candSc;
                }
            }
        }
        if (totalContacts > 0 && !hasSingleStatic[n]) { hasGeneralContact[n] = 1; anyGeneralContact = true; }
        pTilde[n] = particle.pHat + uContact;
    };

    const auto runStagedSolver = [&](PxU32 ownedCount, PxU32 movableMask,
        const AvbdStagedTri* sTris, PxReal triMu, PxReal triLambda,
        const AvbdStagedHinge* sHinges, PxReal hingeBending,
        const PxU16* nodeTriOffset, const PxU8* nodeTriIdx, const PxU8* nodeTriCorner,
        const PxU16* nodeHingeOffset, const PxU16* nodeHingeIdx, const PxU8* nodeHingeCorner,
        const PxU32* neighborMask)
    {
        AvbdNodalVec3 triStartE[MaxTris], triStartF[MaxTris], triStartN[MaxTris];
        PxU64 triStartMask[3] = {};
        PxU32 dirtyMask = movableMask;
        const AvbdNodalReal passOmega = AvbdNodalReal(1.0);
        for (PxU32 pass = 0; pass < packet.passes; ++pass)
        {
            const PxU32 activeMask = dirtyMask;
            if (!activeMask) break;
            dirtyMask = 0;
            for (PxU32 idx = 0; idx < ownedCount; ++idx)
            {
                const PxU32 n = (pass & 1u) ? (ownedCount - 1u - idx) : idx;
                if (!(activeMask & (1u << n))) continue;
                const PxU32 incLo = nodeTriOffset[n], incHi = nodeTriOffset[n + 1];
                const PxU32 hLo = nodeHingeOffset[n], hHi = nodeHingeOffset[n + 1];
                const PxVec3& curP = localP[n];
                AvbdNodalPlaneRange plane;
                if (hasSingleStatic[n])
                {
                    avbdIncludeStaticVertexPlane(sc[n], curP, plane);
                }
                else
                {
                    plane = basePlane[n];
                    if (plane.parallel && !plane.axis.isZero())
                    {
                        const AvbdNodalVec3 disp(curP.x - baseP0[n].x, curP.y - baseP0[n].y, curP.z - baseP0[n].z);
                        const AvbdNodalReal shift = plane.axis.dot(disp);
                        if (plane.low > -AvbdNodalReal(1.e30)) plane.low = PxMin(AvbdNodalReal(0), plane.low - shift);
                        if (plane.high < AvbdNodalReal(1.e30)) plane.high = PxMax(AvbdNodalReal(0), plane.high - shift);
                    }
                }
                AvbdNodalAssembly rows;
                const PxVec3 dx = curP - pTilde[n];
                rows.plane = plane;
                rows.polynomialGradient = AvbdNodalVec3(dx.x, dx.y, dx.z) * inertia[n];
                rows.polynomialMetric = AvbdNodalMat33(PxIdentity) * inertia[n];
                PxVec3T<double> gradD(double(dx.x) * double(inertia[n]), double(dx.y) * double(inertia[n]), double(dx.z) * double(inertia[n]));
                PxMat33T<double> matD(PxIdentity);
                matD *= double(inertia[n]);
                for (PxU32 m = incLo; m < incHi;)
                {
                    AvbdMembraneBatch8Args args;
                    args.count = PxMin(PxU32(AvbdMembraneBatch8Args::Width), incHi - m);
                    for (PxU32 lane = 0; lane < args.count; ++lane)
                    {
                        const PxU32 mm = m + lane;
                        const auto& tri = sTris[nodeTriIdx[mm]];
                        args.rest[lane] = tri.rest; args.mu[lane] = triMu; args.lambda[lane] = triLambda;
                        args.corner[lane] = nodeTriCorner[mm];
                        for (PxU32 s = 0; s < 3; ++s)
                        {
                            const PxVec3& tp = localP[tri.v[s]];
                            args.px[s][lane] = tp.x; args.py[s][lane] = tp.y; args.pz[s][lane] = tp.z;
                        }
                    }
                    for (PxU32 lane = args.count; lane < AvbdMembraneBatch8Args::Width; ++lane)
                    {
                        args.rest[lane] = args.rest[0]; args.mu[lane] = args.mu[0]; args.lambda[lane] = args.lambda[0];
                        args.corner[lane] = args.corner[0];
                        for (PxU32 s = 0; s < 3; ++s)
                        {
                            args.px[s][lane] = args.px[s][0]; args.py[s][lane] = args.py[s][0]; args.pz[s][lane] = args.pz[s][0];
                        }
                    }
                    mKernels.launch(AVBD_MEMBRANE_BATCH8, &args);
                    const auto& sample = args.output;
                    if (!sample.valid) { PxAtomicExchange(&mLocalDomainFailed, 1); return false; }
                    gradD += PxVec3T<double>(double(sample.gradient.x), double(sample.gradient.y), double(sample.gradient.z));
                    matD += PxMat33T<double>(
                        PxVec3T<double>(double(sample.metric.column0.x), double(sample.metric.column0.y), double(sample.metric.column0.z)),
                        PxVec3T<double>(double(sample.metric.column1.x), double(sample.metric.column1.y), double(sample.metric.column1.z)),
                        PxVec3T<double>(double(sample.metric.column2.x), double(sample.metric.column2.y), double(sample.metric.column2.z)));
                    rows.polynomialGradient += sample.gradient; rows.polynomialMetric += sample.polynomialMetric;
                    rows.cubic += sample.cubic; rows.quartic += sample.quartic;
                    m += args.count;
                }
                AvbdNodalReal baseHingeEnergy = 0;
                AvbdHingeBatch8Args hCache[2];
                PxU32 hCacheBatches = 0;
                const bool cacheHinges = (hHi > hLo && hHi - hLo <= PX_ARRAY_SIZE(hCache) * AvbdHingeBatch8Args::Width);
                for (PxU32 m = hLo; m < hHi;)
                {
                    AvbdHingeBatch8Args scratch;
                    auto& args = cacheHinges ? hCache[hCacheBatches++] : scratch;
                    args.count = PxMin(PxU32(AvbdHingeBatch8Args::Width), hHi - m);
                    args.energyOnly = false;
                    for (PxU32 lane = 0; lane < args.count; ++lane)
                    {
                        const PxU32 mm = m + lane;
                        const auto& hinge = sHinges[nodeHingeIdx[mm]];
                        args.rest[lane] = hinge.rest; args.bending[lane] = hingeBending;
                        args.corner[lane] = nodeHingeCorner[mm];
                        for (PxU32 s = 0; s < 4; ++s)
                        {
                            const PxVec3& hp = localP[hinge.v[s]];
                            args.px[s][lane] = hp.x; args.py[s][lane] = hp.y; args.pz[s][lane] = hp.z;
                        }
                    }
                    for (PxU32 lane = args.count; lane < AvbdHingeBatch8Args::Width; ++lane)
                    {
                        args.rest[lane] = args.rest[0]; args.bending[lane] = args.bending[0]; args.corner[lane] = args.corner[0];
                        for (PxU32 s = 0; s < 4; ++s)
                        {
                            args.px[s][lane] = args.px[s][0]; args.py[s][lane] = args.py[s][0]; args.pz[s][lane] = args.pz[s][0];
                        }
                    }
                    mKernels.launch(AVBD_NODAL_HINGE_BATCH8, &args);
                    const auto& sample = args.output;
                    if (!sample.valid) { PxAtomicExchange(&mLocalDomainFailed, 1); return false; }
                    gradD += PxVec3T<double>(double(sample.gradient.x), double(sample.gradient.y), double(sample.gradient.z));
                    matD += PxMat33T<double>(
                        PxVec3T<double>(double(sample.metric.column0.x), double(sample.metric.column0.y), double(sample.metric.column0.z)),
                        PxVec3T<double>(double(sample.metric.column1.x), double(sample.metric.column1.y), double(sample.metric.column1.z)),
                        PxVec3T<double>(double(sample.metric.column2.x), double(sample.metric.column2.y), double(sample.metric.column2.z)));
                    baseHingeEnergy += sample.energy;
                    m += args.count;
                }
                rows.gradient = AvbdNodalVec3(AvbdNodalReal(gradD.x), AvbdNodalReal(gradD.y), AvbdNodalReal(gradD.z));
                PxVec3T<double> stepD(0.0);
                double deltaFnD = 0.0;
                if (!avbdSolvePlaneConstrainedNodalStep(matD, gradD, rows.plane, stepD, deltaFnD))
                { PxAtomicExchange(&mLocalDomainFailed, 1); return false; }
                ++localSolves;

                const AvbdNodalVec3 step(AvbdNodalReal(stepD.x), AvbdNodalReal(stepD.y), AvbdNodalReal(stepD.z));
                const AvbdNodalReal deltaFn = AvbdNodalReal(deltaFnD);
                if (stepD.magnitudeSquared() <= 1.e-16)
                {
                    lastDeltaFn[n] = deltaFn > AvbdNodalReal(0) ? deltaFn : AvbdNodalReal(0);
                    continue;
                }
                lastDeltaFn[n] = 0;
                if (!(gradD.dot(stepD) < 0.0)) continue;
                const AvbdNodalReal maxScale = avbdComputePlaneStepMaxScale(rows.plane, step, passOmega);
                const PxU32 b = localBlock[n];
                for (PxU32 trial = 0; trial < 10; ++trial)
                {
                    if (trial == 1 && maxScale == AvbdNodalReal(1)) continue;
                    const AvbdNodalReal scale = trial == 0 ? maxScale : (AvbdNodalReal(1) / AvbdNodalReal(1u << (trial - 1)));
                    AvbdNodalVec3 accepted = step * scale;
                    PxVec3 candP = curP + PxVec3(PxReal(accepted.x), PxReal(accepted.y), PxReal(accepted.z));
                    if (!candP.isFinite()) continue;
                    if (hasSingleStatic[n])
                    {
                        const auto& s = sc[n];
                        const AvbdNodalReal hVal = s.axis.dot(AvbdNodalVec3(candP.x, candP.y, candP.z) - s.origin);
                        AvbdNodalReal candGap = (hVal + s.staticMin) - s.radius;
                        if (candGap < s.startFloor)
                        {
                            const AvbdNodalReal margin = s.startFloor - candGap +
                                AvbdNodalReal(32) * std::numeric_limits<AvbdNodalReal>::epsilon() *
                                (PxAbs(hVal) + s.staticScale + PxAbs(s.radius) + AvbdNodalReal(1));
                            candP += PxVec3(PxReal(s.axis.x * margin), PxReal(s.axis.y * margin), PxReal(s.axis.z * margin));
                            if (!candP.isFinite()) continue;
                            const PxVec3 accP = candP - curP;
                            accepted = AvbdNodalVec3(accP.x, accP.y, accP.z);
                            const AvbdNodalReal hVal2 = s.axis.dot(AvbdNodalVec3(candP.x, candP.y, candP.z) - s.origin);
                            candGap = (hVal2 + s.staticMin) - s.radius;
                        }
                        if (candGap < s.startFloor || !(rows.gradient.dot(accepted) < AvbdNodalReal(0))) continue;
                    }
                    const AvbdNodalReal len2 = accepted.magnitudeSquared();
                    const AvbdNodalReal polyChange = accepted.dot(rows.polynomialGradient + rows.polynomialMetric * (accepted * AvbdNodalReal(0.5))) +
                        len2 * (rows.cubic.dot(accepted) + rows.quartic * len2);
                    if (hLo == hHi)
                    {
                        if (!(polyChange <= AvbdNodalReal(0))) continue;
                    }
                    else
                    {
                        if (polyChange > baseHingeEnergy) continue;
                        AvbdNodalReal candHingeEnergy = 0;
                        const bool hingeOk = avbdEvalStagedHingeCandidateEnergy(
                            mKernels, candP, localP, sHinges, hingeBending,
                            hLo, hHi, nodeHingeIdx, nodeHingeCorner,
                            hCache, hCacheBatches, candHingeEnergy);
                        if (!hingeOk || !(polyChange + (candHingeEnergy - baseHingeEnergy) <= AvbdNodalReal(0))) continue;
                    }
                    bool pathOk = true;
                    for (PxU32 m = incLo; m < incHi && pathOk; ++m)
                    {
                        const PxU32 tIdx = nodeTriIdx[m];
                        const auto& tri = sTris[tIdx];
                        if (!(triStartMask[tIdx >> 6] & (1ull << (tIdx & 63u))))
                        {
                            const PxVec3& ps0 = mBlocks[localBlock[tri.v[0]]].particle->pStart;
                            const PxVec3& ps1 = mBlocks[localBlock[tri.v[1]]].particle->pStart;
                            const PxVec3& ps2 = mBlocks[localBlock[tri.v[2]]].particle->pStart;
                            triStartE[tIdx] = AvbdNodalVec3(ps1.x - ps0.x, ps1.y - ps0.y, ps1.z - ps0.z);
                            triStartF[tIdx] = AvbdNodalVec3(ps2.x - ps0.x, ps2.y - ps0.y, ps2.z - ps0.z);
                            triStartN[tIdx] = triStartE[tIdx].cross(triStartF[tIdx]);
                            triStartMask[tIdx >> 6] |= (1ull << (tIdx & 63u));
                        }
                        const PxU32 selfC = nodeTriCorner[m];
                        const PxVec3& q0 = (selfC == 0u) ? candP : localP[tri.v[0]];
                        const PxVec3& q1 = (selfC == 1u) ? candP : localP[tri.v[1]];
                        const PxVec3& q2 = (selfC == 2u) ? candP : localP[tri.v[2]];
                        pathOk = avbdAdmitStagedMembraneTrianglePath(triStartE[tIdx], triStartF[tIdx], triStartN[tIdx], q0, q1, q2);
                    }
                    if (pathOk && hasGeneralContact[n])
                    {
                        for (PxU32 k = contactBegin[n]; k < contactEnd[n] && pathOk; ++k)
                        {
                            const PxU32 cRow = mRowProgram.blockRows[k];
                            pathOk = avbdNodalContactPath(mNodalContacts[mRows[cRow].header().geometryIndex - 1],
                                [&](PxU32 nb) { return nb == b ? candP : mBlocks[nb].particle->p; }, poses);
                        }
                    }
                    if (!pathOk) continue;
                    localP[n] = candP;
                    if (anyGeneralContact) mBlocks[b].particle->p = candP;
                    if (len2 > AvbdNodalReal(1.e-12)) dirtyMask |= (neighborMask[n] & movableMask);
                    lastDeltaFn[n] = deltaFn > AvbdNodalReal(0) ? AvbdNodalReal(PxMin(1.f, PxReal(scale))) * deltaFn : AvbdNodalReal(0);
                    break;
                }
            }
        }
        for (PxU32 n = 0; n < ownedCount; ++n)
        {
            if (!(movableMask & (1u << n))) continue;
            const PxU32 b = localBlock[n];
            auto& particle = *mBlocks[b].particle;
            particle.p = localP[n];
            if (planeContactSlot[n] != PX_MAX_U32 && lastDeltaFn[n] > AvbdNodalReal(0))
            {
                const PxVec3 nOut(PxReal(basePlane[n].axis.x), PxReal(basePlane[n].axis.y), PxReal(basePlane[n].axis.z));
                mIncidenceDisplacement[planeContactSlot[n]] += nOut * (mDt * mDt * particle.invMass * PxReal(lastDeltaFn[n]));
            }
        }
        if (mStep.countNodalSolves && localSolves) PxAtomicAdd(&mStep.membranePrimalSolves, PxI32(localSolves));
        return true;
    };

    // Path 1: pre-staged packet cache on AvbdMembraneCache.
    const AvbdMembraneCache* owner = packet.ownerCache;
    if (owner && packet.packetIndex < owner->stagedPackets.size() && owner->stagedPackets[packet.packetIndex].valid)
    {
        const auto& sp = owner->stagedPackets[packet.packetIndex];
        const PxU32 ownedCount = packet.nodes;
        const PxU32 vCount = sp.vertEnd - sp.vertBegin;
        const PxU32* sVerts = owner->stagedVerts.begin() + sp.vertBegin;
        for (PxU32 i = 0; i < vCount; ++i)
        {
            const PxU32 sb = blockStart + sVerts[i];
            localBlock[i] = sb;
            localP[i] = mBlocks[sb].particle->p;
        }
        PxU32 movableMask = 0;
        for (PxU32 n = 0; n < ownedCount; ++n)
        {
            const PxU32 b = localBlock[n];
            const auto& particle = *mBlocks[b].particle;
            if (!(particle.invMass > 0.f)) continue;
            movableMask |= (1u << n);
            PxU32 dummyLo = 0, dummyShell = 0;
            setupNodeTailContact(n, b, particle, dummyLo, dummyShell);
        }
        if (!movableMask) return;
        runStagedSolver(ownedCount, movableMask,
            owner->stagedTris.begin() + sp.triBegin, PxReal(owner->mu), PxReal(owner->lambda),
            owner->stagedHinges.begin() + sp.hingeBegin, PxReal(owner->bending),
            sp.nodeTriOffset, owner->stagedTriIdx.begin() + sp.triIncBegin, owner->stagedTriCorner.begin() + sp.triIncBegin,
            sp.nodeHingeOffset, owner->stagedHingeIdx.begin() + sp.hingeIncBegin, owner->stagedHingeCorner.begin() + sp.hingeIncBegin,
            sp.neighborMask);
        return;
    }

    // Path 2: dynamically staged packet (fits local stack capacities).
    {
        AvbdStagedTri tris[MaxTris];
        PxU32 triRowIdx[MaxTris];
        AvbdStagedHinge hinges[MaxHinges];
        PxU32 hingeRowIdx[MaxHinges];
        PxU16 nodeTriOffset[MaxOwned + 1], nodeHingeOffset[MaxOwned + 1];
        PxU8 nodeTriIdx[MaxTriInc], nodeTriCorner[MaxTriInc];
        PxU16 nodeHingeIdx[MaxHingeInc];
        PxU8 nodeHingeCorner[MaxHingeInc];
        PxU16 vertHash[512] = {}, triHash[512] = {}, hingeHash[1024] = {};
        const auto hashKey = [](PxU32 k, PxU32 mask) { return ((k * 0x9e3779b1u) >> 16) & mask; };
        PxU32 neighborMask[MaxOwned] = {};
        PxU32 nodeLo[MaxOwned], nodeShellEnd[MaxOwned];
        PxU32 ownedCount = 0, movableMask = 0;
        PxReal triMu = 0.f, triLambda = 0.f, hingeBending = 0.f;
        for (PxU32 idx = 0; idx < packet.nodes && ownedCount < MaxOwned; ++idx)
        {
            const PxU32 b = blockStart + packet.nodeOffsets[idx];
            const auto& particle = *mBlocks[b].particle;
            if (!(particle.invMass > 0.f)) continue;
            localBlock[ownedCount] = b;
            localP[ownedCount] = particle.p;
            PxU32 slot = hashKey(b, 511u);
            while (vertHash[slot]) slot = (slot + 1u) & 511u;
            vertHash[slot] = PxU16(ownedCount + 1u);
            movableMask |= (1u << ownedCount);
            setupNodeTailContact(ownedCount, b, particle, nodeLo[ownedCount], nodeShellEnd[ownedCount]);
            ++ownedCount;
        }
        if (!ownedCount) return;
        PxU32 vertCount = ownedCount, triCount = 0, incCount = 0, hingeCount = 0, hingeIncCount = 0;
        bool canStage = true;
        const auto stageVert = [&](PxU32 sb, PxU32& outId)
        {
            PxU32 slot = hashKey(sb, 511u);
            while (vertHash[slot])
            {
                const PxU32 existing = vertHash[slot] - 1u;
                if (localBlock[existing] == sb) { outId = existing; return true; }
                slot = (slot + 1u) & 511u;
            }
            if (vertCount >= MaxVerts) { canStage = false; return false; }
            localBlock[vertCount] = sb;
            localP[vertCount] = mBlocks[sb].particle->p;
            vertHash[slot] = PxU16(vertCount + 1u);
            outId = vertCount++;
            return true;
        };
        for (PxU32 n = 0; n < ownedCount && canStage; ++n)
        {
            nodeTriOffset[n] = PxU16(incCount);
            nodeHingeOffset[n] = PxU16(hingeIncCount);
            const PxU32 lo = nodeLo[n], shellEnd = nodeShellEnd[n];
            for (PxU32 j = lo; j < shellEnd && canStage; ++j)
            {
                const PxU32 rIdx = mRowProgram.blockRows[j];
                const auto& sh = mRows[rIdx].header();
                const auto& mat = mNodalShellMaterials[sh.geometryIndex - 1];
                if (mat.viscosity > 0) { canStage = false; break; }
                if (mat.rest->kind == AvbdNodalShellRest::Hinge)
                {
                    if (hingeIncCount >= MaxHingeInc) { canStage = false; break; }
                    PxU32 hSlot = hashKey(rIdx, 1023u);
                    PxU32 hId = hingeCount;
                    while (hingeHash[hSlot])
                    {
                        const PxU32 existing = hingeHash[hSlot] - 1u;
                        if (hingeRowIdx[existing] == rIdx) { hId = existing; break; }
                        hSlot = (hSlot + 1u) & 1023u;
                    }
                    if (hId == hingeCount)
                    {
                        if (hingeCount >= MaxHinges) { canStage = false; break; }
                        AvbdStagedHinge& lh = hinges[hingeCount];
                        lh.rest = mat.rest; hingeBending = PxReal(mat.bending);
                        for (PxU32 c = 0; c < 4; ++c)
                        {
                            PxU32 vId = 0;
                            if (!stageVert(mRowSupports[sh.supportStart + c].block, vId)) break;
                            lh.v[c] = PxU8(vId);
                        }
                        if (!canStage) break;
                        for (PxU32 c1 = 0; c1 < 4; ++c1)
                            if (lh.v[c1] < ownedCount)
                                for (PxU32 c2 = 0; c2 < 4; ++c2)
                                    if (lh.v[c2] < ownedCount) neighborMask[lh.v[c1]] |= (1u << lh.v[c2]);
                        hingeRowIdx[hingeCount] = rIdx;
                        hingeHash[hSlot] = PxU16(hingeCount + 1u);
                        ++hingeCount;
                    }
                    const auto& hinge = hinges[hId];
                    nodeHingeIdx[hingeIncCount] = PxU16(hId);
                    nodeHingeCorner[hingeIncCount] = PxU8(hinge.v[0] == n ? 0u : (hinge.v[1] == n ? 1u : (hinge.v[2] == n ? 2u : 3u)));
                    ++hingeIncCount;
                    continue;
                }
                if (incCount >= MaxTriInc) { canStage = false; break; }
                PxU32 tSlot = hashKey(rIdx, 511u);
                PxU32 tId = triCount;
                while (triHash[tSlot])
                {
                    const PxU32 existing = triHash[tSlot] - 1u;
                    if (triRowIdx[existing] == rIdx) { tId = existing; break; }
                    tSlot = (tSlot + 1u) & 511u;
                }
                if (tId == triCount)
                {
                    if (triCount >= MaxTris) { canStage = false; break; }
                    AvbdStagedTri& lt = tris[triCount];
                    lt.rest = mat.rest; lt.pad = 0; triMu = PxReal(mat.mu); triLambda = PxReal(mat.lambda);
                    for (PxU32 c = 0; c < 3; ++c)
                    {
                        PxU32 vId = 0;
                        if (!stageVert(mRowSupports[sh.supportStart + c].block, vId)) break;
                        lt.v[c] = PxU8(vId);
                    }
                    if (!canStage) break;
                    for (PxU32 c1 = 0; c1 < 3; ++c1)
                        if (lt.v[c1] < ownedCount)
                            for (PxU32 c2 = 0; c2 < 3; ++c2)
                                if (lt.v[c2] < ownedCount) neighborMask[lt.v[c1]] |= (1u << lt.v[c2]);
                    triRowIdx[triCount] = rIdx;
                    triHash[tSlot] = PxU16(triCount + 1u);
                    ++triCount;
                }
                const auto& tri = tris[tId];
                nodeTriIdx[incCount] = PxU8(tId);
                nodeTriCorner[incCount] = PxU8(tri.v[0] == n ? 0u : (tri.v[1] == n ? 1u : 2u));
                ++incCount;
            }
        }
        nodeTriOffset[ownedCount] = PxU16(incCount);
        nodeHingeOffset[ownedCount] = PxU16(hingeIncCount);
        if (canStage)
        {
            runStagedSolver(ownedCount, movableMask, tris, triMu, triLambda, hinges, hingeBending,
                nodeTriOffset, nodeTriIdx, nodeTriCorner, nodeHingeOffset, nodeHingeIdx, nodeHingeCorner, neighborMask);
            return;
        }
    }

    // Path 3: general un-staged fallback when local valence exceeds stack staging capacities.
    solveIncidenceUnstagedFallback(packet, blockStart, localSolves);
    if (mStep.countNodalSolves && localSolves) PxAtomicAdd(&mStep.membranePrimalSolves, PxI32(localSolves));
}

void AvbdDynamicsContext::solveIncidenceUnstagedFallback(const AvbdMembranePacket& packet, PxU32 blockStart, PxU32& localSolves)
{
    const AvbdRigidPoseView poses = { mBodies, NULL, NULL, 0 };
    for (PxU32 pass = 0; pass < packet.passes; ++pass)
    {
        const AvbdNodalReal passOmega = AvbdNodalReal(1.0);
        for (PxU32 idx = 0; idx < packet.nodes; ++idx)
        {
            const PxU32 orderIdx = (pass & 1u) ? (packet.nodes - 1u - idx) : idx;
            const PxU32 b = blockStart + packet.nodeOffsets[orderIdx];
            auto& particle = *mBlocks[b].particle;
            if (!(particle.invMass > 0.f)) continue;
            const PxU32 lo = mRowProgram.blockOffsets[b], hi = mRowProgram.blockOffsets[b + 1];
            if (lo == hi) continue;
            PxU32 shellEnd = hi;
            while (shellEnd > lo && mRows[mRowProgram.blockRows[shellEnd - 1]].header().kernelId == eAVBD_ROW_KERNEL_NODAL_CONTACT)
                --shellEnd;
            PxVec3 uContact(0.f);
            AvbdNodalPlaneRange plane;
            PxU32 fbPlaneContactSlot = PX_MAX_U32, singleContacts = 0;
            for (PxU32 k = shellEnd; k < hi; ++k)
            {
                const PxU32 cRow = mRowProgram.blockRows[k];
                const auto& ch = mRows[cRow].header();
                PxU32 slot = PX_MAX_U32;
                for (PxU32 s = ch.supportStart; s < ch.supportStart + ch.supportCount; ++s)
                    if (mRowSupports[s].block == b) { slot = s; uContact += mIncidenceDisplacement[s]; break; }
                AvbdIncidenceStaticContact candSc;
                if (avbdTryBuildStaticVertexContact(mNodalContacts[ch.geometryIndex - 1], mBodies, candSc))
                {
                    avbdIncludeStaticVertexPlane(candSc, particle.p, plane);
                    ++singleContacts;
                    fbPlaneContactSlot = (singleContacts == 1u && plane.parallel && slot != PX_MAX_U32) ? slot : PX_MAX_U32;
                }
            }
            AvbdNodalAssembly rows;
            const PxVec3 fbPTilde = particle.pHat + uContact;
            const PxVec3 dx = particle.p - fbPTilde;
            const AvbdNodalReal fbInertia = AvbdNodalReal(particle.mass) / (AvbdNodalReal(mDt) * AvbdNodalReal(mDt));
            rows.plane = plane;
            rows.gradient = rows.polynomialGradient = AvbdNodalVec3(dx.x, dx.y, dx.z) * fbInertia;
            rows.metric = rows.polynomialMetric = AvbdNodalMat33(PxIdentity) * fbInertia;
            bool fbHasHinges = false;
            AvbdNodalReal fbBaseHingeEnergy = 0;
            for (PxU32 j = lo; j < shellEnd;)
            {
                if (isNodalHinge(mRowProgram.blockRows[j]))
                {
                    fbHasHinges = true;
                    AvbdHingeBatch8Args args;
                    gatherNodalHinges8(b, j, shellEnd, NULL, args);
                    if (!args.count) break;
                    mKernels.launch(AVBD_NODAL_HINGE_BATCH8, &args);
                    const auto& sample = args.output;
                    if (!sample.valid) { PxAtomicExchange(&mLocalDomainFailed, 1); return; }
                    rows.gradient += sample.gradient; rows.metric += sample.metric;
                    fbBaseHingeEnergy += sample.energy;
                    j += args.count;
                }
                else
                {
                    AvbdMembraneBatch8Args args;
                    gatherNodalMembranes8(b, j, shellEnd, args);
                    if (!args.count) break;
                    mKernels.launch(AVBD_MEMBRANE_BATCH8, &args);
                    const auto& sample = args.output;
                    if (!sample.valid) { PxAtomicExchange(&mLocalDomainFailed, 1); return; }
                    rows.gradient += sample.gradient; rows.metric += sample.metric;
                    rows.polynomialGradient += sample.gradient; rows.polynomialMetric += sample.polynomialMetric;
                    rows.cubic += sample.cubic; rows.quartic += sample.quartic;
                    j += args.count;
                }
            }
            AvbdNodalVec3 step(0);
            AvbdNodalReal deltaFn = 0;
            if (!avbdSolvePlaneConstrainedNodalStep(rows.metric, rows.gradient, rows.plane, step, deltaFn))
            { PxAtomicExchange(&mLocalDomainFailed, 1); return; }
            ++localSolves;
            if (step.magnitudeSquared() <= AvbdNodalReal(1.e-16)) continue;
            if (!(rows.gradient.dot(step) < AvbdNodalReal(0))) continue;
            const AvbdNodalReal maxScale = avbdComputePlaneStepMaxScale(rows.plane, step, passOmega);
            for (PxU32 trial = 0; trial < 10; ++trial)
            {
                if (trial == 1 && maxScale == AvbdNodalReal(1)) continue;
                const AvbdNodalReal scale = trial == 0 ? maxScale : (AvbdNodalReal(1) / AvbdNodalReal(1u << (trial - 1)));
                const AvbdNodalVec3 accepted = step * scale;
                const AvbdNodalReal len2 = accepted.magnitudeSquared();
                const AvbdNodalReal polyChange = accepted.dot(rows.polynomialGradient + rows.polynomialMetric * (accepted * AvbdNodalReal(0.5))) +
                    len2 * (rows.cubic.dot(accepted) + rows.quartic * len2);
                if (!fbHasHinges)
                {
                    if (!(polyChange <= AvbdNodalReal(0))) continue;
                }
                else
                {
                    if (polyChange > fbBaseHingeEnergy) continue;
                }
                const PxVec3 candP = particle.p + PxVec3(PxReal(accepted.x), PxReal(accepted.y), PxReal(accepted.z));
                if (!candP.isFinite()) continue;
                if (fbHasHinges)
                {
                    AvbdNodalReal fbCandHingeEnergy = 0;
                    bool hingeOk = true;
                    for (PxU32 j = lo; j < shellEnd && hingeOk;)
                    {
                        if (!isNodalHinge(mRowProgram.blockRows[j])) { ++j; continue; }
                        AvbdHingeBatch8Args args;
                        gatherNodalHinges8(b, j, shellEnd, &candP, args);
                        if (!args.count) break;
                        mKernels.launch(AVBD_NODAL_HINGE_BATCH8, &args);
                        if (!args.output.valid) { hingeOk = false; break; }
                        fbCandHingeEnergy += args.output.energy;
                        j += args.count;
                    }
                    if (!hingeOk || !(polyChange + (fbCandHingeEnergy - fbBaseHingeEnergy) <= AvbdNodalReal(0))) continue;
                }
                bool pathOk = true;
                for (PxU32 j = lo; j < shellEnd && pathOk; ++j)
                {
                    const auto& sh = mRows[mRowProgram.blockRows[j]].header();
                    if (sh.supportCount != 3) continue;
                    AvbdNodalVec3 s0[3], s1[3];
                    for (PxU32 c = 0; c < 3; ++c)
                    {
                        const PxU32 sb = mRowSupports[sh.supportStart + c].block;
                        const PxVec3& ps = mBlocks[sb].particle->pStart;
                        const PxVec3 pe = sb == b ? candP : mBlocks[sb].particle->p;
                        s0[c] = AvbdNodalVec3(ps.x, ps.y, ps.z);
                        s1[c] = AvbdNodalVec3(pe.x, pe.y, pe.z);
                    }
                    pathOk = ((s1[1] - s1[0]).cross(s1[2] - s1[0])).magnitudeSquared() > AvbdNodalReal(1.e-16) && avbdMembranePath(s0, s1);
                }
                for (PxU32 k = shellEnd; k < hi && pathOk; ++k)
                {
                    const PxU32 cRow = mRowProgram.blockRows[k];
                    pathOk = avbdNodalContactPath(mNodalContacts[mRows[cRow].header().geometryIndex - 1],
                        [&](PxU32 nb) { return nb == b ? candP : mBlocks[nb].particle->p; }, poses);
                }
                if (!pathOk) continue;
                particle.p = candP;
                if (pass + 1u == packet.passes && fbPlaneContactSlot != PX_MAX_U32 && deltaFn > AvbdNodalReal(0))
                {
                    const PxVec3 nOut(PxReal(rows.plane.axis.x), PxReal(rows.plane.axis.y), PxReal(rows.plane.axis.z));
                    mIncidenceDisplacement[fbPlaneContactSlot] += nOut * (mDt * mDt * particle.invMass * PxMin(1.f, PxReal(scale)) * PxReal(deltaFn));
                }
                break;
            }
        }
    }
}

void AvbdDynamicsContext::solveIncidenceContact(PxU32 first)
{
    // Condense disjoint material inertia into each normal/tangent law. The
    // common rigid translation and rotation are eliminated once for this tile.
    // Each leaf contributes independently to the symmetric 6x6 reduction.
    const PxU32 count=mIncidencePackets[mRows[first].header().geometryIndex-1].rows;
    const PxU32 rigid=PxMin(mRows[first].header().bodyA,mRows[first].header().bodyB);
    const bool dynamic=rigid<mBodies.size() && mBodies[rigid].invMass>0 && !mBodies[rigid].isKinematic;
    const PxReal dt2=mDt*mDt;
    if(!dynamic)
    {
        if(mStep.countNodalSolves)PxAtomicAdd(&mStep.contactPrimalSolves,PxI32(count));
        const AvbdRigidPoseView poses={mBodies,NULL,NULL,0};
        for(PxU32 r=0;r<count;++r)
        {
            const auto row=mRows[first+r];const auto& h=row.header();const auto& law=row.scalar();
            PxReal soft=0.f;PxVec3 previous(0.f);bool anyPrev=false;
            PxU32 pBlocks[16],pSlots[16],pCount=0;PxReal pWeights[16];
            for(PxU32 s=h.supportStart;s<h.supportStart+h.supportCount;++s)
            {
                const auto& sup=mRowSupports[s];const auto& block=mBlocks[sup.block];
                if(!block.particle || sup.weight==0.f)continue;
                if(pCount<16u)
                {
                    pBlocks[pCount]=sup.block;pSlots[pCount]=s;pWeights[pCount]=sup.weight;
                    ++pCount;
                }
                const PxReal w=sup.weight;
                soft+=dt2*w*w*block.particle->invMass;
                const PxVec3& uSlot=mIncidenceDisplacement[s];
                anyPrev |= !uSlot.isZero();
                previous+=uSlot*w;
            }
            if(!pCount)continue;
            const PxReal gap=avbdHeterogeneousRowC(row,mRowSupports,mBlocks,mBodies,contactGeometry())-law.n.dot(previous);
            if(!anyPrev && gap>=law.c.contactRadius && law.lambda>=0.f)continue;
            const PxVec3 slip=avbdNodalContactSlip(row,mRowSupports,mBlocks,mBodies,contactGeometry())-previous;
            PxReal pressure[3],slope[3];
            avbdIncidenceTraction(law,soft,gap,slip,PxVec3(0.f),pressure,slope);
            const PxVec3 force=law.n*pressure[0]+law.c.t0*pressure[1]+law.tangent1()*pressure[2];
            if(!force.isFinite()){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            PxVec3 inc[16];PxReal maxInc2=0.f;
            for(PxU32 i=0;i<pCount;++i)
            {
                inc[i]=force*(dt2*pWeights[i]*mBlocks[pBlocks[i]].particle->invMass)-mIncidenceDisplacement[pSlots[i]];
                maxInc2=PxMax(maxInc2,inc[i].magnitudeSquared());
            }
            if(maxInc2<=1.e-16f)continue;
            for(PxU32 trial=0;trial<16;++trial)
            {
                const PxReal fraction=1.f/PxReal(1u<<trial);
                const auto node=[&](PxU32 b)
                {
                    for(PxU32 i=0;i<pCount;++i)
                        if(pBlocks[i]==b)return mBlocks[b].particle->p+inc[i]*fraction;
                    return mBlocks[b].particle->p;
                };
                bool admitted=avbdNodalContactPath(mNodalContacts[h.geometryIndex-1],node,poses);
                for(PxU32 i=0;i<pCount && admitted;++i)
                {
                    if(inc[i].isZero())continue;
                    const PxU32 pb=pBlocks[i];
                    for(PxU32 k=mRowProgram.blockOffsets[pb];k<mRowProgram.blockOffsets[pb+1] && admitted;++k)
                    {
                        const PxU32 rIdx=mRowProgram.blockRows[k];
                        if(rIdx==first+r)continue;
                        const auto& ih=mRows[rIdx].header();
                        if(ih.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
                            admitted=avbdNodalContactPath(mNodalContacts[ih.geometryIndex-1],node,poses);
                        else if(ih.kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL && ih.supportCount==3)
                        {
                            AvbdNodalVec3 s0[3],s1[3];
                            for(PxU32 c=0;c<3;++c)
                            {
                                const PxU32 sb=mRowSupports[ih.supportStart+c].block;
                                const PxVec3& ps=mBlocks[sb].particle->pStart;
                                const PxVec3 pe=node(sb);
                                s0[c]=AvbdNodalVec3(ps.x,ps.y,ps.z);
                                s1[c]=AvbdNodalVec3(pe.x,pe.y,pe.z);
                            }
                            admitted=avbdMembranePath(s0,s1);
                        }
                    }
                }
                if(!admitted)continue;
                for(PxU32 i=0;i<pCount;++i)
                {
                    const PxVec3 stepVec=inc[i]*fraction;
                    mIncidenceDisplacement[pSlots[i]]+=stepVec;
                    mBlocks[pBlocks[i]].particle->p+=stepVec;
                }
                break;
            }
        }
        return;
    }
    struct Leaf
    {
        PxReal soft=0,gap=0,sign=0;
        PxVec3 slip=PxVec3(0),arm=PxVec3(0),oldDp=PxVec3(0),oldAngle=PxVec3(0);
        PxVec3 angle=PxVec3(0);
        PxReal J[3][6]={};
    } leaf[8];
    struct Endpoint {PxU32 id;PxReal weights;PxVec3 delta;};
    Endpoint endpoint[32];PxU32 ends=0;
    PxU8 which[32];PxVec3 increment[32];
    const PxU32 slot0=mRows[first].header().supportStart;
    PxReal A[6][6]={},rhs[6]={},q[6]={};
    for(PxU32 j=0;j<6;++j)A[j][j]=1;
    const PxReal linear=dynamic?mDt*PxSqrt(mBodies[rigid].invMass):0;
    PxVec3 angular(0);
    if(dynamic)for(PxU32 j=0;j<3;++j)angular[j]=mDt*PxSqrt(mBodies[rigid].invInertia[j]);
    for(PxU32 r=0;r<count;++r)
    {
        const auto& h=mRows[first+r].header();
        for(PxU32 s=h.supportStart;s<h.supportStart+h.supportCount;++s)
        {
            const auto& sup=mRowSupports[s];PxU32 k=0;
            while(k<ends && endpoint[k].id!=sup.block)++k;
            if(k==ends)endpoint[ends++]={sup.block,0,PxVec3(0)};
            endpoint[k].weights+=PxAbs(sup.weight);which[s-slot0]=PxU8(k);
        }
    }
    const auto traction=[&](PxU32 r,const PxVec3& motion,PxReal (&pressure)[3],PxReal (&slope)[3])
    {
        const auto row=mRows[first+r];const auto& law=row.scalar();const auto& l=leaf[r];
        avbdIncidenceTraction(law,l.soft,l.gap,l.slip,motion,pressure,slope);
    };
    for(PxU32 r=0;r<count;++r)
    {
        auto& l=leaf[r];const auto row=mRows[first+r];const auto& h=row.header();const auto& law=row.scalar();
        PxVec3 previous(0);
        for(PxU32 s=h.supportStart;s<h.supportStart+h.supportCount;++s)
        {
            const auto& sup=mRowSupports[s];const PxReal w=sup.weight;const auto& block=mBlocks[sup.block];
            if(block.particle)
            {
                const PxReal weights=endpoint[which[s-slot0]].weights;
                l.soft+=dt2*PxAbs(w)*weights*block.particle->invMass;
                if(w!=0)previous+=mIncidenceDisplacement[s]*(w<0?-weights:weights);
            }
            else if(dynamic)
            {
                l.sign=w;l.arm=mBodies[rigid].q.rotate(sup.localPoint);l.oldDp=mIncidenceDisplacement[s];
                l.oldAngle=mIncidenceRotation[h.geometryIndex-1];
            }
        }
        l.gap=avbdHeterogeneousRowC(row,mRowSupports,mBlocks,mBodies,contactGeometry())-law.n.dot(previous);
        l.slip=avbdNodalContactSlip(row,mRowSupports,mBlocks,mBodies,contactGeometry())-previous;
        if(!dynamic)continue;
        const PxVec3 axes[]={law.n,law.c.t0.vec(),law.tangent1()};PxReal pressure[3],slope[3];
        traction(r,PxVec3(0),pressure,slope);
        const auto old=mBodies[rigid].qStart.rotateInv(l.oldAngle);
        for(PxU32 i=0;i<3;++i)
        {
            rhs[i]-=l.oldDp[i]/linear;if(angular[i]>0)rhs[i+3]-=old[i]/angular[i];
            avbdIncidenceJacobian(mBodies[rigid].qStart,l.arm,axes[i],l.sign,linear,angular,l.J[i]);
        }
        for(PxU32 a=0;a<3;++a)for(PxU32 i=0;i<6;++i)
        {
            rhs[i]+=l.J[a][i]*pressure[a];
            for(PxU32 j=i;j<6;++j)A[i][j]+=slope[a]*l.J[a][i]*l.J[a][j];
        }
    }
    if(dynamic)
    {
        bool solved=false;AvbdLdlt6Args args={A,rhs,q,&solved};mKernels.launch(AVBD_LDLT6,&args);
        if(!solved){PxAtomicExchange(&mLocalDomainFailed,1);return;}
    }
    PxVec3 angle(0);
    for(PxU32 r=0;r<count;++r)
    {
        auto& l=leaf[r];const auto row=mRows[first+r];const auto& h=row.header();const auto& law=row.scalar();
        PxVec3 motion(0);
        for(PxU32 i=0;dynamic && i<3;++i)for(PxU32 j=0;j<6;++j)motion[i]+=l.J[i][j]*q[j];
        PxReal pressure[3],slope[3];traction(r,motion,pressure,slope);
        const auto force=law.n*pressure[0]+law.c.t0*pressure[1]+law.tangent1()*pressure[2];
        if(!force.isFinite()){PxAtomicExchange(&mLocalDomainFailed,1);return;}
        for(PxU32 s=h.supportStart;s<h.supportStart+h.supportCount;++s)
        {
            const auto& sup=mRowSupports[s];const auto& block=mBlocks[sup.block];const auto load=force*(dt2*sup.weight);
            const PxReal inv=block.particle?block.particle->invMass:(dynamic?mBodies[rigid].invMass:0);
            increment[s-slot0]=load*inv-mIncidenceDisplacement[s];
            endpoint[which[s-slot0]].delta+=increment[s-slot0];
            if(!block.particle && dynamic){l.angle=avbdWorldInvInertiaMul(mBodies[rigid],l.arm.cross(load))-l.oldAngle;angle+=l.angle;}
        }
    }
    if(mStep.countNodalSolves)PxAtomicAdd(&mStep.contactPrimalSolves,PxI32(count));
    for(PxU32 trial=0;trial<16;++trial)
    {
        const PxReal fraction=1.f/PxReal(1u<<trial);
        PxTransform pose(PxIdentity);
        if(dynamic)
            for(PxU32 i=0;i<ends;++i)if(endpoint[i].id==rigid)
            {pose=PxTransform(mBodies[rigid].p,mBodies[rigid].q);avbdApplyDelta(pose,endpoint[i].delta*fraction,angle*fraction);}
        const AvbdRigidPoseView poses={mBodies,dynamic?&rigid:NULL,dynamic?&pose:NULL,dynamic?1u:0u};
        const auto node=[&](PxU32 b){for(PxU32 i=0;i<ends;++i)if(endpoint[i].id==b)return mBlocks[b].particle->p+endpoint[i].delta*fraction;
            return mBlocks[b].particle->p;};
        bool admitted=true;
        for(PxU32 r=0;r<count && admitted;++r)
            admitted=avbdNodalContactPath(mNodalContacts[mRows[first+r].header().geometryIndex-1],node,poses);
        for(PxU32 i=0;i<ends && admitted;++i)
        {
            const auto& e=endpoint[i];
            if(e.id<mBodies.size() || e.delta.isZero())continue;
            for(PxU32 k=mRowProgram.blockOffsets[e.id];k<mRowProgram.blockOffsets[e.id+1] && admitted;++k)
            {
                const PxU32 rIdx=mRowProgram.blockRows[k];
                if(rIdx>=first && rIdx<first+count)continue;
                const auto& h=mRows[rIdx].header();
                if(h.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
                    admitted=avbdNodalContactPath(mNodalContacts[h.geometryIndex-1],node,poses);
                else if(h.kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL && h.supportCount==3)
                {
                    AvbdNodalVec3 s0[3],s1[3];
                    for(PxU32 c=0;c<3;++c)
                    {
                        const PxU32 sb=mRowSupports[h.supportStart+c].block;
                        const PxVec3& ps=mBlocks[sb].particle->pStart;
                        const PxVec3 pe=node(sb);
                        s0[c]=AvbdNodalVec3(ps.x,ps.y,ps.z);
                        s1[c]=AvbdNodalVec3(pe.x,pe.y,pe.z);
                    }
                    admitted=avbdMembranePath(s0,s1);
                }
            }
        }
        if(!admitted)continue;
        for(PxU32 r=0;r<count;++r)
        {
            const auto& h=mRows[first+r].header();
            if(dynamic)mIncidenceRotation[h.geometryIndex-1]+=leaf[r].angle*fraction;
            for(PxU32 s=h.supportStart;s<h.supportStart+h.supportCount;++s)mIncidenceDisplacement[s]+=increment[s-slot0]*fraction;
        }
        for(PxU32 i=0;i<ends;++i)
        {
            const auto& e=endpoint[i];
            if(e.id<mBodies.size()){if(dynamic && e.id==rigid){mBodies[rigid].p=pose.p;mBodies[rigid].q=pose.q;}}
            else mBlocks[e.id].particle->p+=e.delta*fraction;
        }
        return;
    }
}

#include "DyAvbdRigidLoopSchedule.inl"

// Only build the extra schedule when different sweep counts can occur.
// A fixed or prescribed endpoint cannot propagate a budget. Joint refresh
// and Featherstone can change connectivity during a sweep, so these keep
// the shared conservative budget for the entire coupled program.
void AvbdDynamicsContext::compileComponentBudgets()
{
    if(mStep.config.hasLocalIterationOverride) return;

    PxU32 low=mBodies.empty() ? PX_MAX_U32 : 4, high=4;
    const auto include=[&](PxU32 counts)
    {
        const PxU32 n=PxMax(4u,counts & 0xffu);
        low=PxMin(low,n);
        high=PxMax(high,n);
    };
    for(const auto& cache:mIslandSoftCache)
        if(cache.coupled && cache.liveStamp==mIslandSoftLiveStamp && cache.volume)
            include(cache.volume->getCore().solverIterationCounts);
    for(const auto& cache:mIslandSurfaceCache)
        if(cache.liveStamp==mIslandSurfaceLiveStamp && cache.surface && !cache.sheetAdmitted)
            include(cache.surface->getCore().solverIterationCounts);
    mStep.localBudget=PxMax(mStep.localBudget,high);
    if(mStep.particleIterationLimit)
        mStep.particleIterationLimit=PxMax(mStep.particleIterationLimit,high);
    if(low>=high || mStep.featherstoneCoupling || !mJoints.empty() || !mArticJoints.empty())
        return;

    // The writable graph is fixed on this path. Reuse it at velocity writeback.
    auto& roots=mMaterialComponentParentScratch;
    compileVelocityComponents(roots);
    mBlockBudget.resize(mBlocks.size(), 0);
    for(PxU32 i=0; i<mBlocks.size(); ++i)
    {
        const auto& block=mBlocks[i];
        PxU32 count=4;
        if(i<mBodies.size())
        {
            if(!avbdBodyResponds(mBodies[i])) continue;
        }
        else
        {
            if(!block.particle || block.particle->invMass<=0) continue;
            const PxU32 iters = block.particleKernel==eAVBD_PARTICLE_KERNEL_TET ?
                mIslandSoftCache[block.objectIndex].volume->getCore().solverIterationCounts :
                mIslandSurfaceCache[block.objectIndex].surface->getCore().solverIterationCounts;
            count=PxMax(count,iters & 0xffu);
        }
        auto& budget=mBlockBudget[roots[i]];
        budget=PxMax(budget,PxU8(count));
    }
    for(PxU32 i=0; i<roots.size(); ++i)
    {
        const PxU32 count=mBlockBudget[i]=mBlockBudget[roots[i]];
        if(count && count<mStep.localBudget && mRowProgram.blockOffsets[i]!=mRowProgram.blockOffsets[i+1])
            mStep.nextBudgetBoundary=PxMin(mStep.nextBudgetBoundary,count);
    }
    if(mStep.nextBudgetBoundary==PX_MAX_U32) mBlockBudget.clear();
}

// Rebuild only the active task list at a budget boundary. Keep the full
// incidence graph for geometry checks, velocity ownership and publication.
void AvbdDynamicsContext::retireCompletedComponents()
{
    mStep.nextBudgetBoundary=PX_MAX_U32;
    for(PxU32 count:mBlockBudget)
        if(count>mStep.iteration && count<mStep.localBudget)
            mStep.nextBudgetBoundary=PxMin(mStep.nextBudgetBoundary,count);
    mRemainingDual.clear();
    for(const auto& span:mRowProgram.dualRows.spans)
        for(PxU32 row=span.first; row<span.first+span.count; ++row)
        {
            bool active=false;
            mRowProgram.forEachBlock(row,[&](PxU32 b){ active |= mBlockBudget[b]>mStep.iteration; });
            if(active) mRemainingDual.append(row);
        }
    mStep.filteredDual=true;
}

void AvbdDynamicsContext::compileBlockColors()
{
    const PxU64 profileStart=mStep.profile?PxTime::getCurrentCounterValue():0;
	mBlockColoring.reset();
	AvbdBlockColoring& graph = mBlockColoring;
    mLoopColors.clear();mLoopCursor=0;
    if(mBlockBudget.empty() && compileIncidencePrimal())
    {
        if(mStep.profile)mStep.colorTicks+=PxTime::getCurrentCounterValue()-profileStart;
        return;
    }
    mIncidenceDisplacement.clear();
    mIncidenceDirtySupportStart=0;
	PxArray<PxU8> writable(mBlocks.size(), 0);
	PxArray<PxU32> order;
	for (PxU32 i = 0; i < mBlocks.size(); ++i)
	{
		const AvbdBlock &block = mBlocks[i];
		if(!mBlockBudget.empty() && mBlockBudget[i]<=mStep.iteration) continue;
		writable[i] = block.type == eAVBD_BLOCK_RIGID6 ? (mBodies[block.objectIndex].invMass > 0.0f &&
		                                                  !mBodies[block.objectIndex].isKinematic && !pointBodyRetired(block.objectIndex) &&
		                                                  !(mStep.particlesRetired && block.objectIndex < mRetiredBodyMask.size() && mRetiredBodyMask[block.objectIndex]))
		                                               : (!mStep.particlesRetired && block.particle && block.particle->invMass > 0.0f);
	}
    bool closedChart=false;for(PxU8 b:mLocalTranslationClosed)closedChart |= b!=0;
    PxArray<PxU32> previousGroups;
    if(mStep.localBudget && closedChart && mStep.iteration>0)previousGroups=mRigidGroupRoots;
    PxArray<PxU32> seedRows; if(mStep.localBudget && closedChart){seedRows.resizeUninitialized(mRows.size());for(PxU32 r=0;r<mRows.size();++r)seedRows[r]=r;}
    if(mStep.localBudget && closedChart)
    {
        PxArray<PxU32> slots;
        for(PxU32 r=0;r<mRows.size();++r)
        {
            bool closed=false;
            mRowProgram.forEachBlock(r,[&](PxU32 b){closed |= b<mLocalTranslationClosed.size() && mLocalTranslationClosed[b];});
            if(closed)slots.pushBack(r);
        }
        PxU32 seed=0x9e3779b9u*(mStep.iteration+1);
        for(PxU32 i=slots.size();i>1;--i)
        {seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;PxSwap(seedRows[slots[i-1]],seedRows[slots[seed%i]]);}
    }
    if(mStep.localBudget && mStep.iteration>0)for(const auto& g:mRigidGroups)
    {
        if(mStep.profile && g.count<=16)
        {mStep.localShape[g.count][0]+=g.attempts;mStep.localShape[g.count][1]+=g.products;mStep.localShape[g.count][2]+=g.rightHandSides;}
        mStep.retiredGroupStats.attempts+=g.attempts;
        mStep.retiredGroupStats.unsupported+=g.unsupported;
        mStep.retiredGroupStats.kernelSolved+=g.kernelSolved;
        mStep.retiredGroupStats.accepted+=g.accepted;
        mStep.retiredGroupStats.products+=g.products;
        mStep.retiredGroupStats.frictionAttempts+=g.frictionAttempts;
        mStep.retiredGroupStats.frictionAccepted+=g.frictionAccepted;
        mStep.retiredGroupStats.sharedContactAttempts+=g.sharedContactAttempts;
        mStep.retiredGroupStats.sharedContactAccepted+=g.sharedContactAccepted;
        mStep.retiredGroupStats.materialEvaluations+=g.materialEvaluations;
        mStep.retiredGroupStats.materialEndpointUses+=g.materialEndpointUses;
        mStep.retiredGroupStats.rightHandSides+=g.rightHandSides;
        mStep.retiredGroupStats.assemblyTicks+=g.assemblyTicks;
        mStep.retiredGroupStats.factorTicks+=g.factorTicks;
        mStep.retiredGroupStats.searchTicks+=g.searchTicks;
        mStep.retiredGroupStats.geometryTicks+=g.geometryTicks;
        mStep.retiredGroupStats.modelTicks+=g.modelTicks;
        for(PxU32 k=0;k<4;++k)
        {mStep.retiredGroupStats.assemblyPartTicks[k]+=g.assemblyPartTicks[k];mStep.retiredGroupStats.assemblyPartRows[k]+=g.assemblyPartRows[k];}
    }
    if(mStep.localBudget)++mStep.localColorBuilds;
    mRigidGroups.clear();mRigidGroupRoots.clear();mRigidGroupRows.clear();mRigidGroupSharedRows.clear();mRigidGroupFactorOffsets.clear();
    mRigidGroupFactorOffsets.pushBack(0);
    bool grouped=false;
    const bool hybridFeatherstoneRigid = mStep.featherstoneCoupling && mStep.hasParticleBlocks && mNpDomainMode == 0;
    const bool canRigidComponents = ((!mStep.usesCommonStepContract() && !mStep.localBudget && !mStep.hasParticleBlocks) || hybridFeatherstoneRigid) &&
        !mBodies.empty();
    const bool rigidJoints = canRigidComponents && (!mJoints.empty() || !mArticJoints.empty());
    PxArray<PxU32> rigidComp, rigidCompSize;
    bool anySmallRigidComp = false;
    if(canRigidComponents)
    {
        const auto responds = [&](PxU32 b) { return b < mBodies.size() && avbdBodyResponds(mBodies[b]); };
        mRowProgram.components(rigidComp, responds, [&](PxU32 r)
        {
            return r >= mContactRowCount || !(mRows[r].header().flags & eAVBD_ROW_INACTIVE);
        });
        if(rigidComp.size() >= mBodies.size())
        {
            // Merge all movable links of each Featherstone RC articulation into one connected
            // component since internal RC joints live inside Featherstone rather than mRows.
            if(mStep.featherstoneCoupling && mFeatherstoneScratch.articBodyOffsets.size() == mArticulationArray.size() + 1u)
            {
                const auto findComp = [&](PxU32 x)
                {
                    while(rigidComp[x] != x)
                    {
                        rigidComp[x] = rigidComp[rigidComp[x]];
                        x = rigidComp[x];
                    }
                    return x;
                };
                const PxU32* aOff = mFeatherstoneScratch.articBodyOffsets.begin();
                const PxU32* aIdx = mFeatherstoneScratch.articBodyIndices.begin();
                for(PxU32 a = 0; a < mArticulationArray.size(); ++a)
                {
                    if(aOff[a] + 1u >= aOff[a + 1u])
                        continue;
                    PxU32 r0 = findComp(aIdx[aOff[a]]);
                    for(PxU32 k = aOff[a] + 1u; k < aOff[a + 1u]; ++k)
                    {
                        PxU32 rk = findComp(aIdx[k]);
                        if(rk != r0)
                        {
                            if(rk < r0) { rigidComp[r0] = rk; r0 = rk; }
                            else rigidComp[rk] = r0;
                        }
                    }
                }
                for(PxU32 i = 0; i < mBodies.size(); ++i)
                    if(responds(i)) rigidComp[i] = findComp(i);
            }
            rigidCompSize.resize(mBodies.size(), 0);
            for(PxU32 i = 0; i < mBodies.size(); ++i)
                if(responds(i)) ++rigidCompSize[rigidComp[i]];
            if(rigidJoints)
                for(PxU32 i = 0; i < mBodies.size(); ++i)
                    if(responds(i) && rigidComp[i] == i && rigidCompSize[i] >= 2 && rigidCompSize[i] <= AvbdRigidLoop::Bodies)
                    { anySmallRigidComp = true; break; }
        }
    }
    if(rigidJoints && anySmallRigidComp)
    {
        if(seedRows.size()!=mRows.size()){seedRows.resizeUninitialized(mRows.size());for(PxU32 r=0;r<mRows.size();++r)seedRows[r]=r;}
        mRigidGroups.resize(mBodies.size());mRigidGroupRoots.resize(mBodies.size());
        for(PxU32 i=0;i<mBodies.size();++i)
        { mRigidGroupRoots[i]=i;AvbdRigidGroup g={};g.blocks[0]=i;g.count=1;mRigidGroups[i]=g; }
        PxArray<PxU8> assigned(mBodies.size(),0);
        PxArray<PxU32> scores((mStep.localBudget || rigidJoints)?mBodies.size():0,0);
        // Classify original row supports once, before the bounded partition
        // pass. Buckets are count/scan/fill metadata, not physical row copies.
        // Each input row has its own classification output on a device.
        PxArray<PxU32> seeds[2][3];
        for(PxU32 index=0;index<seedRows.size();++index)
        {
            const PxU32 r=seedRows[index];const auto& row=mRows[r];
            const PxU32 kernel=row.header().kernelId;
            const PxU32 phase=kernel==eAVBD_ROW_KERNEL_NP_CONTACT?0:1;
            if(phase==0?!mStep.localBudget:
                (!(rigidJoints && isLoopEquality(row)) ||
                    (row.header().flags&eAVBD_ROW_INACTIVE)))continue;
            PxU32 count=0;
            bool reduced=false;
            mRowProgram.forEachBlock(r,[&](PxU32 b)
            {
                if(b>=mBodies.size()) return;
                reduced |= mBodies[b].hasArticEffMass || mBodies[b].motion.kind;
                count += writable[b] != 0;
            });
            if(reduced) continue;
            if(rigidJoints && !rigidCompSize.empty())
            {
                bool smallComp = false;
                mRowProgram.forEachBlock(r,[&](PxU32 b){if(b<rigidComp.size() && writable[b] && rigidCompSize[rigidComp[b]]<=AvbdRigidLoop::Bodies)smallComp=true;});
                if(!smallComp) continue;
            }
            if(count>=2 && count<=4)seeds[phase][count-2].pushBack(r);
        }
        // Couple NP links before material links when their penalty dominates
        // the weaker endpoint's translational frame stiffness. Weak proximity
        // links must not fragment a stiff material patch. This is a numerical
        // partition heuristic only: every boundary row stays in the objective.
        for(PxU32 phase=mStep.localBudget?0:1;phase<2;++phase)
        for(PxU32 preference=0;preference<(previousGroups.empty()?1u:2u);++preference)
        for(PxU32 arity=4;arity>=2;--arity) for(PxU32 r:seeds[phase][arity-2])
        {
            AvbdRigidGroup group={};bool available=true;
            mRowProgram.forEachBlock(r,[&](PxU32 b)
            {
                if(b>=mBodies.size() || !writable[b]) return;
                if(assigned[b]) available=false;
                if(group.count<4) group.blocks[group.count++]=b;else available=false;
            });
            if(!available || group.count!=arity) continue;
            if(!previousGroups.empty())
            {
                bool cut=false;for(PxU32 k=1;k<group.count;++k)cut |= previousGroups[group.blocks[k]]!=previousGroups[group.blocks[0]];
                const bool closed=group.blocks[0]<mLocalTranslationClosed.size() && mLocalTranslationClosed[group.blocks[0]];
                if(closed?cut!=(preference==0):preference!=0)continue;
            }
            PxU32 references=0;
            for(PxU32 s=0;s<group.count;++s)references+=mRowProgram.blockOffsets[group.blocks[s]+1]-mRowProgram.blockOffsets[group.blocks[s]];
            if((mStep.localBudget || rigidJoints) && references>256)continue;
            // Grow bounded frame groups by internal adjacency, not geometry
            // or body class. Prefer a candidate joining several current nodes.
            while((mStep.localBudget || rigidJoints) && group.count<((group.blocks[0]<mLocalTranslationClosed.size() && mLocalTranslationClosed[group.blocks[0]])?16u:4u))
            {
                PxInlineArray<PxU32,256> candidates;
                for(PxU32 s=0;s<group.count;++s)
                    for(PxU32 slot=mRowProgram.blockOffsets[group.blocks[s]];slot<mRowProgram.blockOffsets[group.blocks[s]+1];++slot)
                    {
                        const auto& link=mRows[mRowProgram.blockRows[slot]];
                        if(!(rigidJoints && isLoopEquality(link)) || (link.header().flags&eAVBD_ROW_INACTIVE))continue;
                        const PxU32 other=link.header().bodyA==group.blocks[s]?link.header().bodyB:link.header().bodyA;
                        if(other>=mBodies.size() || !writable[other] || assigned[other])continue;
                        bool inside=false;for(PxU32 k=0;k<group.count;++k)inside |= group.blocks[k]==other;
                        if(inside || references+mRowProgram.blockOffsets[other+1]-mRowProgram.blockOffsets[other]>256)continue;
                        if(!scores[other])candidates.pushBack(other);
                        scores[other]+=(!previousGroups.empty() && other<mLocalTranslationClosed.size() && mLocalTranslationClosed[other] && previousGroups[other]!=previousGroups[group.blocks[s]])?4:1;
                    }
                PxU32 best=PX_MAX_U32,score=0;
                for(PxU32 b:candidates){if(scores[b]>score){best=b;score=scores[b];}scores[b]=0;}
                if(best==PX_MAX_U32)break;
                group.blocks[group.count++]=best;references+=mRowProgram.blockOffsets[best+1]-mRowProgram.blockOffsets[best];
            }
            const PxU32 root=group.blocks[0];
            for(PxU32 s=0;s<group.count;++s)
            { assigned[group.blocks[s]]=1;mRigidGroupRoots[group.blocks[s]]=root;mRigidGroups[group.blocks[s]].count=0; }
            mRigidGroups[root]=group;grouped=true;
        }
        if(rigidJoints)grouped=compileRigidLoops(writable,seedRows,scores);
        for(PxU32 i=0;i<mRigidGroups.size();++i)
        {
            AvbdRigidGroup& group=mRigidGroups[i];if(group.count<2) continue;
            PxInlineArray<PxU32,256> rows;
            for(PxU32 s=0;s<group.count;++s)
                for(PxU32 j=mRowProgram.blockOffsets[group.blocks[s]];j<mRowProgram.blockOffsets[group.blocks[s]+1];++j)
                    rows.pushBack(mRowProgram.blockRows[j]);
            if(rows.size()>1) PxSort(rows.begin(),rows.size());
            group.rowStart=mRigidGroupRows.size();
            group.sharedStart=mRigidGroupSharedRows.size();
            for(PxU32 r=0;r<rows.size();++r) if(!r || rows[r]!=rows[r-1])
            {
                AvbdRigidGroupRow entry={rows[r],i,0};
                mRowProgram.forEachBlock(entry.row,[&](PxU32 block)
                {
                    if(block<mRigidGroupRoots.size() && mRigidGroupRoots[block]==i)
                    { if(!entry.supportCount) entry.representative=block;++entry.supportCount; }
                });
                mRigidGroupRows.pushBack(entry);
                if(entry.supportCount>1)
                {
                    mRigidGroupSharedRows.pushBack(entry.row);
                    const AvbdRowConstRef& row=mRows[entry.row];
                    const PxU32 rank=((row.header().flags&eAVBD_ROW_CONTACT) && row.scalar().positionTangent && row.scalar().c.mu>0)?3:1;
                    mRigidGroupFactorOffsets.pushBack(mRigidGroupFactorOffsets.back()+rank);
                }
            }
            group.rowCount=mRigidGroupRows.size()-group.rowStart;
            group.sharedCount=mRigidGroupSharedRows.size()-group.sharedStart;
            if(group.leafCount)bindRigidLoopRows(i,scores);
        }
    }
    if(mStep.localBudget && mStep.config.groupTrace)
    {
        std::fprintf(stderr,"[AVBD_LOCAL_PARTITION] iteration=%u closed=",mStep.iteration);
        for(PxU32 b=0;b<mLocalTranslationClosed.size();++b)
            if(mLocalTranslationClosed[b])
                std::fprintf(stderr,"%u,",b);
        std::fprintf(stderr," groups=");
        for(const auto& group:mRigidGroups)
        {
            if(group.count>1)
            {
                for(PxU32 k=0;k<group.count;++k)
                    std::fprintf(stderr,"%u,",group.blocks[k]);
                std::fprintf(stderr,";");
            }
        }
        std::fprintf(stderr,"\n");
    }
    grouped |= mStep.matchNodal;
    auto rootOf=[&](PxU32 block)
    {
        if(block<mRigidGroupRoots.size())return mRigidGroupRoots[block];
        return PxMin(block,nodalPartner(block));
    };
	// Compile one conflict-free color program for single-thread and task execution.
	// Finite elastic objectives need no historical hard-joint conflict order.
	// Derive that execution property from the actual 1D row program, without
	// recognizing joint classes or adding a separate softbody schedule.
	PxArray<PxU8> jointPrograms(mBodies.size(), 0);
	for(PxU32 i = mContactRowCount; i < mRows.size(); ++i)
	{
		const AvbdRowConstRef& row = mRows[i];
		const PxU8 property =
			(row.header().flags & (eAVBD_ROW_DRIVE | eAVBD_ROW_INACTIVE)) == eAVBD_ROW_DRIVE ? 1 : 2;
		mRowProgram.forEachBlock(i, [&](PxU32 block)
		{
			if(mBlocks[block].type == eAVBD_BLOCK_RIGID6)
				jointPrograms[mBlocks[block].objectIndex] |= property;
		});
	}
	for(PxU32 i=0;i<mBodies.size();++i)
		jointPrograms[rootOf(i)] |= jointPrograms[i];
	if (mStep.iteration == 0)
	{
		if (rigidJoints && !mStep.featherstoneCoupling)
			buildPointContactProgram(jointPrograms, rigidComp.empty() ? NULL : &rigidComp);
		else
		{
			mPointBodyMask.clear();
			mPointInterfaceRows.clear();
			mStep.hasPointNetwork = false;
			mStep.allPointNetwork = false;
		}
		if (mStep.hasPointNetwork)
		{
			mStep.pointIterationLimit = PxMax(4u, mStep.rigidPositionBudget);
			mStep.pointInterfaceCursor = 0;
			mStep.pointInterfaceEnd = mPointInterfaceRows.size();
			if (mStep.allPointNetwork)
				mStep.iterationLimit = mStep.minimumJointIterations = mStep.pointIterationLimit;
			if (mStep.hasPointChebyshev && !mStep.useJointChebyshev)
			{
				mStep.useJointChebyshev = true;
				mChebyPrevPosScratch.resize(mBodies.size());
				mChebyPrevPrevPosScratch.resize(mBodies.size());
				mChebyPrevRotScratch.resize(mBodies.size());
				mChebyPrevPrevRotScratch.resize(mBodies.size());
				for (PxU32 bi = 0; bi < mBodies.size(); ++bi)
				{
					mChebyPrevPosScratch[bi] = mChebyPrevPrevPosScratch[bi] = mBodies[bi].p;
					mChebyPrevRotScratch[bi] = mChebyPrevPrevRotScratch[bi] = mBodies[bi].q;
				}
			}
		}
	}
	if (mStep.iteration == 0)
	{
		if (canRigidComponents)
			buildSmallIslands(rigidComp, rigidCompSize, writable, jointPrograms);
		else
		{
			mSmallIslands.clear();
			mSmallIslandBodyMask.clear();
			mSmallIslandJointMask.clear();
			mSmallIslandContactMask.clear();
			mSmallIslandArticMask.clear();
			mStep.smallIslandsPending = false;
			mStep.smallIslandsActive = false;
		}
	}
	PxU32 reorderableCount = 0;
	for (PxU32 kind = 0; kind < 3; ++kind)
		for (PxU32 i = 0; i < mBlocks.size(); ++i)
		{
			const AvbdBlock& block = mBlocks[i];
			const PxU32 blockKind = block.type != eAVBD_BLOCK_RIGID6 ? 0 :
				((jointPrograms[block.objectIndex] == 1 || (mStep.hasPointNetwork && block.objectIndex < mPointBodyMask.size() && mPointBodyMask[block.objectIndex] != 0)) ? 1 : 2);
			if (writable[i] && rootOf(i)==i && blockKind == kind)
			{
				order.pushBack(i);
				if (kind < 2) ++reorderableCount;
			}
		}
    AvbdRowProgram groupedProgram;
    if(!grouped) graph.addProgram(mRowProgram);
    else
    {
        // Project the canonical CSR directly. Avoid a heap allocation and
        // sort for every row, followed by a second scope-incidence build.
        // Read-only supports are not vertices of the writable conflict graph.
        groupedProgram.compile(mRows.size(),mBlocks.size(),[&](PxU32 r,const auto& emit)
        {
            mRowProgram.forEachBlock(r,[&](PxU32 b){if(writable[b])emit(rootOf(b));});return true;
        });
        graph.addProgram(groupedProgram);
    }
	// The finite policy preserves read/write conflicts, not the historical
	// hard-joint visitation order. A grid must not become a serial wavefront.
    const bool independentOrder=mStep.allPointNetwork || mStep.localBudget || (!mStep.hasParticleBlocks && mJoints.empty() && mArticJoints.empty());
    if(order.empty())
    {
        mColorOffsets.clear();
        mColorBlocks.clear();
        mLoopColors.clear();
        if(mStep.profile)mStep.colorTicks+=PxTime::getCurrentCounterValue()-profileStart;
        return;
    }
	graph.build(order, mBlocks.size(), mColorOffsets, mColorBlocks,
        independentOrder?order.size():reorderableCount);
    if(mStep.profile)mStep.colorTicks+=PxTime::getCurrentCounterValue()-profileStart;
    if(rigidJoints && grouped)bakeLoopWaves();
}

#include "DyAvbdPointResponse.inl"
#include "DyAvbdIslandSolve.inl"

void AvbdDynamicsContext::retireParticleBlocks()
{
	if (!mStep.hasParticleBlocks || mStep.particlesRetired)
		return;
	const PxU32 nbBodies = mBodies.size();
	PxArray<PxU32> parent(nbBodies);
	for (PxU32 i = 0; i < nbBodies; ++i)
		parent[i] = i;
	const auto findRoot = [&](PxU32 x)
	{
		while (parent[x] != x)
		{
			parent[x] = parent[parent[x]];
			x = parent[x];
		}
		return x;
	};
	const auto unite = [&](PxU32 a, PxU32 b)
	{
		if (a >= nbBodies || b >= nbBodies)
			return;
		a = findRoot(a);
		b = findRoot(b);
		if (a != b)
			parent[b] = a;
	};
	const PxU32 nbArtics = mArticulationArray.size();
	PxArray<PxU32> articFirstBody(nbArtics, PX_MAX_U32);
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		const FeatherstoneArticulation* artic = mBodies[i].artic;
		if (!artic)
			continue;
		for (PxU32 a = 0; a < nbArtics; ++a)
		{
			if (mArticulationArray[a] == artic)
			{
				if (articFirstBody[a] == PX_MAX_U32)
					articFirstBody[a] = i;
				else
					unite(articFirstBody[a], i);
				break;
			}
		}
	}
	for (PxU32 j = 0; j < mJoints.size(); ++j)
		unite(mJoints[j].bodyA, mJoints[j].bodyB);
	for (PxU32 r = 0; r < mContactRowCount; ++r)
	{
		const auto& h = mRows[r].header();
		if (!(h.flags & eAVBD_ROW_INACTIVE))
			unite(h.bodyA, h.bodyB);
	}
	PxArray<PxU8> compHasRigidJoint(nbBodies, 0);
	for (PxU32 j = 0; j < mJoints.size(); ++j)
	{
		if (mJoints[j].bodyA < nbBodies)
			compHasRigidJoint[findRoot(mJoints[j].bodyA)] = 1;
		if (mJoints[j].bodyB < nbBodies)
			compHasRigidJoint[findRoot(mJoints[j].bodyB)] = 1;
	}
	PxArray<PxU8> compTouchesParticle(nbBodies, 0);
	for (PxU32 i = 0; i < mNodalContacts.size(); ++i)
	{
		const auto& nc = mNodalContacts[i];
		if (nc.first[0] < nbBodies)
			compTouchesParticle[findRoot(nc.first[0])] = 1;
		if (nc.first[1] < nbBodies)
			compTouchesParticle[findRoot(nc.first[1])] = 1;
	}
	for (PxU32 r = mContactRowCount; r < mNativeMaterialEnd; ++r)
	{
		const auto& h = mRows[r].header();
		if (h.bodyA < nbBodies)
			compTouchesParticle[findRoot(h.bodyA)] = 1;
		if (h.bodyB < nbBodies)
			compTouchesParticle[findRoot(h.bodyB)] = 1;
		for (PxU32 k = h.supportStart; k < h.supportStart + h.supportCount; ++k)
		{
			const PxU32 blk = mRowSupports[k].block;
			if (blk < mBlocks.size() && mBlocks[blk].type == eAVBD_BLOCK_RIGID6 && mBlocks[blk].objectIndex < nbBodies)
				compTouchesParticle[findRoot(mBlocks[blk].objectIndex)] = 1;
		}
	}
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		const PxU32 root = findRoot(i);
		if (compTouchesParticle[root] && compHasRigidJoint[root])
			return;
	}
	mStep.particlesRetired = true;
	mRetiredBodyMask.clear();
	mRetiredBodyMask.resize(nbBodies, 0);
	for (PxU32 i = 0; i < nbBodies; ++i)
	{
		if (compTouchesParticle[findRoot(i)])
			mRetiredBodyMask[i] = 1;
	}
	mRetiredArticMask.clear();
	mRetiredArticMask.resize(nbArtics, 0);
	for (PxU32 a = 0; a < nbArtics; ++a)
	{
		if (articFirstBody[a] < nbBodies && compTouchesParticle[findRoot(articFirstBody[a])])
			mRetiredArticMask[a] = 1;
	}
	if (mColorTasks)
		mColorTasks->clear();
}

void AvbdDynamicsContext::preparePrimalSweep()
{
	mPrimalSteps.resize(mBlocks.size());
	if(mStep.iteration==0)
	{
		mPrimalIdleIteration.clear();mPrimalIdleIteration.resize(mBlocks.size(),0);
		mPrimalChangedIteration.clear();mPrimalChangedIteration.resize(mBlocks.size(),0);
		mPrimalIdleSkips.clear();mPrimalIdleSkips.resize(mBlocks.size(),0);
	}
	if(mStep.pointNetworkRetired)
		for (PxU32 i = 0; i < mActiveBlocks.size(); ++i)
			mPrimalSteps[mActiveBlocks[i]] = 0.0f;
	else
	for (PxU32 i = 0; i < mBlocks.size(); ++i)
	{
		mPrimalSteps[i] = 0.0f;
	}
}

void AvbdDynamicsContext::balanceLocalMomentum()
{
	const PxU32 nbBlocks = mBlocks.size();
	const PxU32 nbBodies = mBodies.size();
	if(!nbBlocks || !mStep.hasParticleBlocks || mStep.particlesRetired || mLocalDomainFailed)
		return;

	mBalanceParent.resizeUninitialized(nbBlocks);
	mBalanceState.resizeUninitialized(nbBlocks);
	mBalanceNormal.resizeUninitialized(nbBlocks);
	for(PxU32 i = 0; i < nbBlocks; ++i)
	{
		mBalanceParent[i] = i;
		mBalanceState[i] = (mStep.filteredDual && mBlockBudget[i] <= mStep.iteration) ? 2u : 0u;
		mBalanceNormal[i] = PxVec3(0.0f);
	}

	auto findRoot = [&](PxU32 x)
	{
		while(mBalanceParent[x] != x)
		{
			mBalanceParent[x] = mBalanceParent[mBalanceParent[x]];
			x = mBalanceParent[x];
		}
		return x;
	};
	auto unite = [&](PxU32 a, PxU32 b)
	{
		if(a >= nbBlocks || b >= nbBlocks)
			return;
		PxU32 ra = findRoot(a), rb = findRoot(b);
		if(ra != rb)
			mBalanceParent[rb] = ra;
	};

	bool checkBoxShift=false;
	const PxU32 nbRows = mRows.size();
	for(PxU32 r = 0; r < nbRows; ++r)
	{
		const AvbdRowConstRef row = mRows[r];
		const auto& hdr = row.header();
		if((hdr.flags & eAVBD_ROW_INACTIVE) && hdr.kernelId != eAVBD_ROW_KERNEL_NP_CONTACT)
			continue;
		if(hdr.supportCount)
		{
			PxU32 first = PX_MAX_U32;
			for(PxU32 k = hdr.supportStart; k < hdr.supportStart + hdr.supportCount; ++k)
			{
				const PxU32 blk = mRowSupports[k].block;
				if(blk >= nbBlocks) continue;
				if(first == PX_MAX_U32) first = blk;
				else unite(first, blk);
			}
		}
		else if(hdr.bodyA < nbBlocks && hdr.bodyB < nbBlocks)
		{
			unite(hdr.bodyA, hdr.bodyB);
		}
	}

	for(PxU32 i = 0; i < nbBodies; ++i)
	{
		const AvbdSolverBody& b = mBodies[i];
		if(!avbdBodyResponds(b) || b.artic != NULL || (b.core && (PxU32(b.core->lockFlags) & 7u)))
			mBalanceState[findRoot(i)] = 2u;
	}
	for(PxU32 i = nbBodies; i < nbBlocks; ++i)
	{
		if(mBlocks[i].type != eAVBD_BLOCK_PARTICLE3 || !mBlocks[i].particle || !(mBlocks[i].particle->invMass > 0.0f))
			mBalanceState[findRoot(i)] = 2u;
	}

	for(PxU32 r = 0; r < nbRows; ++r)
	{
		const AvbdRowConstRef row = mRows[r];
		const auto& hdr = row.header();
		if((hdr.flags & eAVBD_ROW_INACTIVE) && hdr.kernelId != eAVBD_ROW_KERNEL_NP_CONTACT)
			continue;
		if(avbdIsNodalMaterial(hdr.kernelId))
			continue;

		PxU32 rep = PX_MAX_U32;
		if(hdr.supportCount)
		{
			for(PxU32 k = hdr.supportStart; k < hdr.supportStart + hdr.supportCount; ++k)
				if(mRowSupports[k].block < nbBlocks) { rep = mRowSupports[k].block; break; }
		}
		else
		{
			if(hdr.bodyA < nbBlocks) rep = hdr.bodyA;
			else if(hdr.bodyB < nbBlocks) rep = hdr.bodyB;
		}
		if(rep == PX_MAX_U32)
			continue;
		const PxU32 root = findRoot(rep);
		if(mBalanceState[root] == 2u)
			continue;

		if(hdr.kernelId == eAVBD_ROW_KERNEL_NODAL_CONTACT)
		{
			const AvbdNodalContact& nc = mNodalContacts[hdr.geometryIndex - 1];
			checkBoxShift |= nc.volumeBoxSide<2;
			if(nc.projection == AvbdNodalContact::SeparatedTets)
			{
				mBalanceState[root] = 2u;
				continue;
			}
			for(PxU32 s = 0; s < 2u; ++s)
			{
				if(nc.geometry->deformable[s])
					continue;
				if(nc.first[s] == PX_MAX_U32)
				{
					if(nc.geometry->shapes[s].kind == PxsContactShapeGeometry::ePLANE && row.scalar().c.mu == 0.0f)
					{
						PxVec3 n = row.scalar().n;
						if(n.normalize() > 0.0f)
						{
							if(mBalanceState[root] == 0u)
							{
								mBalanceState[root] = 1u;
								mBalanceNormal[root] = n;
							}
							else if(PxAbs(mBalanceNormal[root].dot(n)) < 0.9999f)
							{
								mBalanceState[root] = 2u;
							}
						}
						else
							mBalanceState[root] = 2u;
					}
					else
					{
						mBalanceState[root] = 2u;
					}
				}
				else if(nc.first[s] >= nbBodies || !avbdBodyResponds(mBodies[nc.first[s]]))
				{
					mBalanceState[root] = 2u;
				}
			}
		}
		else if(hdr.kernelId == eAVBD_ROW_KERNEL_ATTACHMENT)
		{
			if(hdr.bodyA >= nbBodies || !avbdBodyResponds(mBodies[hdr.bodyA]))
				mBalanceState[root] = 2u;
		}
		else
		{
			if(hdr.bodyA >= nbBodies || hdr.bodyB >= nbBodies ||
			   !avbdBodyResponds(mBodies[hdr.bodyA]) || !avbdBodyResponds(mBodies[hdr.bodyB]))
				mBalanceState[root] = 2u;
		}
	}

	mBalanceMass.resizeUninitialized(nbBlocks);
	mBalanceDefect.resizeUninitialized(nbBlocks);
	PxMemZero(mBalanceMass.begin(), size_t(nbBlocks) * sizeof(double));
	PxMemZero(mBalanceDefect.begin(), size_t(nbBlocks) * sizeof(PxVec3d));

	bool anyCandidate = false;
	for(PxU32 i = nbBodies; i < nbBlocks; ++i)
	{
		if(mBlocks[i].type != eAVBD_BLOCK_PARTICLE3 || !mBlocks[i].particle)
			continue;
		const AvbdSoftParticle& p = *mBlocks[i].particle;
		if(!(p.invMass > 0.0f))
			continue;
		const PxU32 root = findRoot(i);
		if(mBalanceState[root] >= 2u)
			continue;
		const double m = 1.0 / double(p.invMass);
		mBalanceMass[root] += m;
		mBalanceDefect[root] += PxVec3d(double(p.p.x) - double(p.pHat.x),
			double(p.p.y) - double(p.pHat.y), double(p.p.z) - double(p.pHat.z)) * m;
		anyCandidate = true;
	}
	if(!anyCandidate)
		return;

	for(PxU32 i = 0; i < nbBodies; ++i)
	{
		const AvbdSolverBody& b = mBodies[i];
		if(!avbdBodyResponds(b))
			continue;
		const PxU32 root = findRoot(i);
		if(mBalanceState[root] >= 2u || !(mBalanceMass[root] > 0.0))
			continue;
		const double m = 1.0 / double(b.invMass);
		mBalanceMass[root] += m;
		mBalanceDefect[root] += PxVec3d(double(b.p.x) - double(b.pHat.x),
			double(b.p.y) - double(b.pHat.y), double(b.p.z) - double(b.pHat.z)) * m;
	}

	bool anyShift = false;
	for(PxU32 i = 0; i < nbBlocks; ++i)
	{
		if(mBalanceParent[i] != i || mBalanceState[i] >= 2u || !(mBalanceMass[i] > 0.0))
			continue;
		PxVec3d shift = -mBalanceDefect[i] / mBalanceMass[i];
		if(mBalanceState[i] == 1u)
		{
			const PxVec3d n(double(mBalanceNormal[i].x), double(mBalanceNormal[i].y), double(mBalanceNormal[i].z));
			shift -= n * n.dot(shift);
		}
		if(shift.isFinite() && shift.magnitudeSquared() > 1.0e-24)
		{
			mBalanceDefect[i] = shift;
			anyShift = true;
		}
		else
		{
			mBalanceDefect[i] = PxVec3d(0.0);
		}
	}
	if(!anyShift)
		return;

	// Uniform translation cancels in exact arithmetic. Rounding the individual
	// endpoints to float can still invalidate a tight moving support plane.
	// Drop only the optional correction for that component, never its solve.
	if(checkBoxShift)
	{
		for(const auto& contact : mNodalContacts)
		{
			if(contact.volumeBoxSide>=2)continue;
			const PxU32 id=contact.first[contact.volumeBoxSide];
			const PxU32 root=findRoot(id);
			if(mBalanceState[root]>=2u || !(mBalanceMass[root]>0.0))continue;
			const PxVec3d& s=mBalanceDefect[root];
			if(s.isZero())continue;
			const PxVec3 shift(PxReal(s.x),PxReal(s.y),PxReal(s.z));
			const PxTransform pose(mBodies[id].p+shift,mBodies[id].q);
			const AvbdRigidPoseView poses={mBodies,&id,&pose,1};
			if(!avbdNodalContactPath(contact,[&](PxU32 b){return mBlocks[b].particle->p+shift;},poses))
				mBalanceDefect[root]=PxVec3d(0);
		}
	}

	for(PxU32 i = 0; i < nbBodies; ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!avbdBodyResponds(b))
			continue;
		const PxU32 root = findRoot(i);
		if(mBalanceState[root] >= 2u || !(mBalanceMass[root] > 0.0))
			continue;
		const PxVec3d& s = mBalanceDefect[root];
		if(s.x != 0.0 || s.y != 0.0 || s.z != 0.0)
			b.p += PxVec3(PxReal(s.x), PxReal(s.y), PxReal(s.z));
	}
	for(PxU32 i = nbBodies; i < nbBlocks; ++i)
	{
		if(mBlocks[i].type != eAVBD_BLOCK_PARTICLE3 || !mBlocks[i].particle)
			continue;
		AvbdSoftParticle& p = *mBlocks[i].particle;
		if(!(p.invMass > 0.0f))
			continue;
		const PxU32 root = findRoot(i);
		if(mBalanceState[root] >= 2u || !(mBalanceMass[root] > 0.0))
			continue;
		const PxVec3d& s = mBalanceDefect[root];
		if(s.x != 0.0 || s.y != 0.0 || s.z != 0.0)
			p.p += PxVec3(PxReal(s.x), PxReal(s.y), PxReal(s.z));
	}
}

void AvbdDynamicsContext::solvePrimalBatch()
{
	PxAtomicMax(&mPeakPrimalTasks, PxAtomicIncrement(&mActivePrimalTasks));
	for (;;)
	{
		const PxU32 next = PxU32(PxAtomicAdd(&mColorCursor, 4));
		const PxU32 start = next - 4u;
		if (start >= mColorEnd)
			break;
		const PxU32 stop = PxMin(start + 4u, mColorEnd);
		for (PxU32 index = start; index < stop; ++index)
			solvePrimalBlock(mColorBlocks[index]);
	}
	PxAtomicDecrement(&mActivePrimalTasks);
}

bool AvbdDynamicsContext::localCapability()
{
    const char* reason=NULL;
    const bool requireRigidNpDomain = !(mStep.featherstoneCoupling && mNpDomainMode == 0);
    if(!mArticJoints.empty())reason="articulation_update_uncompiled";
    else if(mContactRowCount && requireRigidNpDomain && (mNpDomainMode!=2 || mNpDomainUnseparated))
        reason="contact_geometry_or_policy_uncompiled";
    else if(requireRigidNpDomain && (mNpDomainUnsupported || mNpDomainPolicyExcluded))
    {
        // Only the strict fixture requires a complete convex certificate for
        // every pair. The SDK still solves the discrete NP manifold and keeps
        // the path checks on all nodal contacts and certifiable neighbours.
        if(mStep.config.strictStep) requestStepRecovery();
        if(mStep.config.commonStats)
            std::fprintf(stderr,"[AVBD_NP_DISCRETE] geometry=%u policy=%u\n",mNpDomainUnsupported,mNpDomainPolicyExcluded);
    }
    for(const auto& domain:mNpDomains)for(PxU32 s=0;s<2;++s)
        if(domain.points[s].empty() || domain.points[s].size()>AvbdNpQuery::PointLimit)reason="np_support_capacity";
    if(!mStep.incidencePrimal)
    {
        for(const auto& row:mRows)if(!reason && !(row.header().flags&eAVBD_ROW_INACTIVE))
        {
            if(row.header().kernelId!=eAVBD_ROW_KERNEL_CONSTRAINT && row.header().kernelId!=eAVBD_ROW_KERNEL_FINITE_SPRING &&
               row.header().kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT && row.header().kernelId!=eAVBD_ROW_KERNEL_NODAL_CONTACT &&
               row.header().kernelId!=eAVBD_ROW_KERNEL_ATTACHMENT && !avbdIsNodalMaterial(row.header().kernelId))
                reason="row_kernel_uncompiled";
            if(row.header().supportCount &&
                row.header().kernelId!=eAVBD_ROW_KERNEL_NODAL_CONTACT && row.header().kernelId!=eAVBD_ROW_KERNEL_ATTACHMENT &&
                !avbdIsNodalMaterial(row.header().kernelId))reason="row_support_uncompiled";
        }
    }
    for(PxU32 b=0;b<mBlocks.size();++b)if(mBlocks[b].type==eAVBD_BLOCK_PARTICLE3)
    {
        if(mBlocks[b].particleKernel!=eAVBD_PARTICLE_KERNEL_TRIANGLE &&
            mBlocks[b].particleKernel!=eAVBD_PARTICLE_KERNEL_TET)reason="nodal_kernel_uncompiled";
        if(!mStep.incidencePrimal && mRowProgram.blockOffsets.size()==mBlocks.size()+1 &&
            mRowProgram.blockOffsets[b+1]-mRowProgram.blockOffsets[b]>AvbdLocalWork::RowLimit)
            mStep.hasWideNodes=true;
    }
    if(!reason)return true;
    std::fprintf(stderr,"[AVBD_LOCAL_BUDGET] status=UNSUPPORTED reason=%s\n",reason);
    return false;
}

void AvbdDynamicsContext::solveLocalBatch(PxU32 begin,PxU32 end,PxU32 stage,PxU32 slot)
{
    if(stage==SheetRangeStage)
    {
        AvbdSurfaceProgram& program=*mStep.sheet;
        for(;;)
        {
            const PxU32 first=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)))-mMaterialStep;
            if(first>=mMaterialEnd)break;
            program.execute(first,PxMin(first+mMaterialStep,mMaterialEnd),mDt);
        }
        return;
    }
    if(stage==PointInterfaceStage)
    {
        if(begin<end){for(PxU32 i=begin;i<end;++i)conditionPointInterface(mPointInterfaceRows[i]);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            const PxU32 hi=PxMin(next,mMaterialEnd);
            for(PxU32 i=lo;i<hi;++i)conditionPointInterface(mPointInterfaceRows[i]);
        }
        return;
    }
    if(stage==JointRefreshStage)
    {
        const bool beginStep=mStep.jointRefreshBeginStep;
        const bool fuseDual=mStep.jointRefreshFuseDual;
        if(begin<end){refreshJointRange(begin,end,beginStep,fuseDual);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            refreshJointRange(lo,PxMin(next,mMaterialEnd),beginStep,fuseDual);
        }
        return;
    }
    if(stage==DualJointStage)
    {
        if(begin<end){applyDualJointRange(begin,end);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            applyDualJointRange(lo,PxMin(next,mMaterialEnd));
        }
        return;
    }
    if(stage==ContactConditionStage)
    {
        const PxReal invH2 = mDt > 0.0f ? (1.0f / (mDt * mDt)) : 0.0f;
        if(begin<end)
        {
            for(PxU32 ri=begin;ri<end;++ri)
                avbdFloorContactRowFused(mRows[ri], mBodies, invH2);
            return;
        }
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            const PxU32 hi=PxMin(next,mMaterialEnd);
            for(PxU32 ri=lo;ri<hi;++ri)
                avbdFloorContactRowFused(mRows[ri], mBodies, invH2);
        }
        return;
    }
    if(stage==DualContactStage)
    {
        const bool skipSmall = mStep.smallIslandsActive;
        if(begin<end){applyDualRange(begin,end,skipSmall);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            applyDualRange(lo,PxMin(next,mMaterialEnd),skipSmall);
        }
        return;
    }
    if(stage==IslandSolveStage)
    {
        if(begin<end){for(PxU32 i=begin;i<end;++i)solveSmallIsland(i);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            const PxU32 hi=PxMin(next,mMaterialEnd);
            for(PxU32 i=lo;i<hi;++i)solveSmallIsland(i);
        }
        return;
    }
    if(stage==FinishJointsStage)
    {
        const bool syncDual=mStep.fusedDualDirty;
        if(begin<end){finishJointRange(begin,end,syncDual);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            finishJointRange(lo,PxMin(next,mMaterialEnd),syncDual);
        }
        return;
    }
    if(stage==FinalizeBodiesStage)
    {
        if(begin<end){finalizeRigidBodyRange(begin,end,mDt);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            finalizeRigidBodyRange(lo,PxMin(next,mMaterialEnd),mDt);
        }
        return;
    }
    if(stage==FeatherstoneStepStage)
    {
        if(begin<end){stepFeatherstoneArticulationRange(begin,end,mStep.featherstoneAllowSnap);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            stepFeatherstoneArticulationRange(lo,PxMin(next,mMaterialEnd),mStep.featherstoneAllowSnap);
        }
        return;
    }
    if(stage==HostCollectStage)
    {
        for(PxU32 i=begin; i<end; ++i) collectHostRange(i);
        return;
    }
    if(stage==NpContactPackStage)
    {
        if(begin<end){for(PxU32 i=begin; i<end; ++i) packContactRange(i); return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            const PxU32 hi=PxMin(next,mMaterialEnd);
            for(PxU32 i=lo; i<hi; ++i) packContactRange(i);
        }
        return;
    }
    if(stage==MaterialCompileStage)
    {
        if(begin<end){compileImpactMaterialRange(begin,end);return;}
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            compileImpactMaterialRange(lo,PxMin(next,mMaterialEnd));
        }
        return;
    }
    if(stage==MaterialColoredSpinStage)
    {
        runMaterialColoredSpinWorker();
        return;
    }
    if(stage==RigidColorSpinStage)
    {
        runRigidColorSpinWorker();
        return;
    }
    if(stage==MaterialSolveStage || stage==MaterialResidualStage || stage==MaterialIslandStage)
    {
        const auto op=stage==MaterialIslandStage ? AvbdMaterialBatch::IndependentIslands :
            stage==MaterialResidualStage ? AvbdMaterialBatch::Residual : AvbdMaterialBatch::Update;
        if(begin<end)
        {
            PX_ASSERT(end-begin<=AvbdContactMaterial::PatchesPerTask);
            AvbdMaterialBatch args={mContactMaterial,mMaterialRowsScratch.begin(),begin,end,op,mContactMaterial.friction,false,false};
            mKernels.launch(AVBD_CONTACT_MATERIAL_BATCH,&args);
            return;
        }
        for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            const PxU32 hi=PxMin(next,mMaterialEnd);
            PX_ASSERT(hi-lo<=AvbdContactMaterial::PatchesPerTask);
            AvbdMaterialBatch args={mContactMaterial,mMaterialRowsScratch.begin(),lo,hi,op,mContactMaterial.friction,false,false};
            mKernels.launch(AVBD_CONTACT_MATERIAL_BATCH,&args);
        }
        return;
    }
    const PxU64 started=mStep.profile?PxTime::getCurrentCounterValue():0;
    const PxU32 limit=(stage==SurfacePackStage || stage==NodalLoadStage || stage==NodalImpactStage || stage==1 || stage==2) ?
        PxU32(LocalDualBatchLimit) : 32u;
    PX_ASSERT(end>=begin && end-begin<=limit);
    if(end<begin || end-begin>limit){PxAtomicExchange(&mLocalDomainFailed,1);return;}
    const bool baked=stage==0 && mColorTasks && !mColorTasks->offsets.empty();
    bool leaf=false;
    if(baked)
    {
        const auto& tile=mColorTasks->tiles[begin];
        leaf=tile.split!=PX_MAX_U32;
        if(!leaf){begin=tile.begin;end=tile.end;}
    }
    if(mStep.countNodalSolves)PxAtomicMax(&mPeakPrimalTasks,PxAtomicIncrement(&mActivePrimalTasks));
    if(stage==SurfacePackStage)packSurfaceRows(begin,end);
    else if(stage==PointInterfaceStage)
        for(PxU32 i=begin;i<end;++i)conditionPointInterface(mPointInterfaceRows[i]);
    else if(stage==WarmCheckStage)
    {
        if(begin<end)for(PxU32 i=begin;i<end;++i)checkWarmRows(i);
        else for(;;)
        {
            const PxU32 next=PxU32(PxAtomicAdd(&mMaterialCursor,PxI32(mMaterialStep)));
            const PxU32 lo=next-mMaterialStep;
            if(lo>=mMaterialEnd)break;
            const PxU32 hi=PxMin(next,mMaterialEnd);
            for(PxU32 i=lo;i<hi;++i)checkWarmRows(i);
        }
    }
    else if(stage==NodalImpactStage)for(PxU32 i=begin;i<end;++i)seedNodalImpact(mNodalImpactRows[i]);
    else if(stage==IncidenceHistoryStage)for(PxU32 i=begin;i<end;++i)prepareIncidenceHistory(i);
    else if(stage==NodalLoadStage)for(PxU32 i=begin;i<end;++i)conditionNodalLoad(i);
    else if(stage==NodalMatchStage)for(PxU32 i=begin;i<end;++i)nominateNodalPartner(i);
    else if(stage==3)for(PxU32 i=begin;i<end;++i)solveLocalWorkJob(i);
    else if(stage==2)for(PxU32 i=begin;i<end;++i)
        validateLocalRow(i<mContactRowCount?i:mNativeMaterialEnd-mNodalContacts.size()+i-mContactRowCount);
    else if(stage==1)
    {
        if(mStep.featherstoneCoupling && mNpDomainMode==0 && !mJoints.empty())
        {
            const PxU32 jointBase = PxMax(mContactRowCount, mNativeMaterialEnd);
            if(begin < jointBase)
                applyDualRange(begin, PxMin(end, jointBase));
        }
        else
            applyDualRange(begin,end);
    }
    else if(leaf)
    {
        executeColorLeaf(begin);
        if(mStep.profile)
        {
            const auto& t=mColorTasks->tiles[begin];const auto b=mColorTasks->splits[t.split].block;
            mProfileScratch->hotItems[slot]={PxTime::getCurrentCounterValue()-started,b<mBodies.size()?0u:1u,t.rows};
        }
    }
    else if(mStep.profile)
    {
        auto& hot=mProfileScratch->hotItems[slot];hot={};
        for(PxU32 i=begin;i<end;++i)
        {
            const PxU32 b=mColorBlocks[i];const auto start=PxTime::getCurrentCounterValue();
            solvePrimalBlock(b);
            const auto ticks=PxTime::getCurrentCounterValue()-start;
            if(ticks>=hot.ticks)
                hot={ticks,b>=mBlocks.size()?3u:b<mBodies.size()?0u:nodalPartner(b)!=PX_MAX_U32?2u:1u,
                    localItemRows(b,localItemBlocks(b))};
        }
    }
    else for(PxU32 i=begin;i<end;++i)solvePrimalBlock(mColorBlocks[i]);
    if(mStep.profile)
    {
        const PxU64 ticks=PxTime::getCurrentCounterValue()-started;
        mProfileScratch->localWaveTaskStarts[slot]=started;
        mProfileScratch->localWaveTaskTicks[slot]=ticks; // Exclusive slot, consumed after fan-in.
        if(mStep.localTimeline)mProfileScratch->localWaveTaskThreads[slot]=PxThread::getId();
        PxAtomicAdd(&mStep.localTaskTicks[stage],PxI64(ticks));
    }
    if(mStep.countNodalSolves)PxAtomicDecrement(&mActivePrimalTasks);
}

void AvbdDynamicsContext::finishLocalProfileWave()
{
    if(!mStep.localWaveStart)return;
    const PxU64 span=PxTime::getCurrentCounterValue()-mStep.localWaveStart;
    const PxU32 stage=mStep.localWaveStage;
    PxU64 work=0,longest=0,first=~PxU64(0),last=0;
    PxU64 durations[LocalTaskLimit],loads[AvbdCpuBatch::TaskLimit]={};
    for(PxU32 i=0;i<mStep.localWaveTaskCount;++i)
    {
        durations[i]=mProfileScratch->localWaveTaskTicks[i];work+=durations[i];longest=PxMax(longest,durations[i]);
        first=PxMin(first,mProfileScratch->localWaveTaskStarts[i]);last=PxMax(last,mProfileScratch->localWaveTaskStarts[i]+durations[i]);
    }
    // Read-only offline schedule estimate. It never changes task ordering.
    if(stage==3)
    {
        PX_COMPILE_TIME_ASSERT(sizeof(mTreeProfile)/sizeof(mTreeProfile[0])==AvbdLocalWork::Accept+1);
        auto& phase=mTreeProfile[mLocalWork->phase];
        phase.span+=span;
        phase.work+=work;
        phase.longest+=longest;
        // Dispatch to first task, plus last completion to continuation. Other
        // workers can be idle while the longest leaf is still doing work.
        phase.boundaryWait+=first-mStep.localWaveStart+(mStep.localWaveStart+span-last);
        ++phase.waves;
        if(mLocalWork->search)++phase.retryWaves;
    }
    if(stage==0)
    {
        PxU32 slot=0;
        for(PxU32 i=1;i<mStep.localWaveTaskCount;++i)
            if(durations[i]>durations[slot]) slot=i;
        const auto& h=mProfileScratch->hotItems[slot];
        mStep.criticalItemTicks[h.kind]+=h.ticks;mStep.criticalItemRows[h.kind]+=h.rows;++mStep.criticalItemCount[h.kind];
    }
    PxSort(durations,mStep.localWaveTaskCount);
    for(PxU32 i=mStep.localWaveTaskCount;i>0;--i)
    {
        PxU32 lane=0;for(PxU32 j=1;j<mStep.localWaveJobs;++j)if(loads[j]<loads[lane])lane=j;
        loads[lane]+=durations[i-1];
    }
    PxU64 lpt=0;for(PxU32 j=0;j<mStep.localWaveJobs;++j)lpt=PxMax(lpt,loads[j]);
    if(mStep.localTimeline)
    {
        // Collect after fan-in; never log between waves and keep workers awake
        // accidentally. Queued idle capacity is distinct from insufficient width.
        struct Event { PxU64 time;PxI32 ready,active; } events[3*LocalTaskLimit];
        const PxU64 loss=span>lpt?span-lpt:0;
        for(PxU32 i=0;i<mStep.localWaveTaskCount;++i)
        {
            const PxU64 ready=mProfileScratch->localWaveTaskReady[i]-mStep.localWaveStart;
            const PxU64 start=mProfileScratch->localWaveTaskStarts[i]-mStep.localWaveStart;
            const PxU64 end=start+mProfileScratch->localWaveTaskTicks[i];
            events[3*i]={ready,1,0};events[3*i+1]={start,-1,1};events[3*i+2]={end,0,-1};
            if(loss>=mStep.localTraceLoss)
            {mProfileScratch->localTrace[i][0]=ready;mProfileScratch->localTrace[i][1]=start;mProfileScratch->localTrace[i][2]=end;
                mProfileScratch->localTrace[i][3]=mProfileScratch->localWaveTaskThreads[i];}
        }
        if(loss>=mStep.localTraceLoss)
        {mStep.localTraceLoss=loss;mStep.localTraceSpan=span;mStep.localTraceLpt=lpt;
            mStep.localTraceStage=stage;mStep.localTraceJobs=mStep.localWaveTaskCount;mStep.localTraceLanes=mStep.localWaveJobs;}
        const PxU32 count=3*mStep.localWaveTaskCount;
        PxSort(events,count,[](const Event& a,const Event& b){return a.time<b.time;});
        PxI32 ready=0,active=0;PxU64 previous=0;
        for(PxU32 i=0;i<count;++i)
        {
            const PxI32 idle=PxMax(0,PxI32(mStep.localWaveJobs)-active);
            mStep.localReadyIdleTicks[stage]+=(events[i].time-previous)*PxMin(ready,idle);
            mStep.localWidthIdleTicks[stage]+=(events[i].time-previous)*PxMax(0,idle-ready);
            ready+=events[i].ready;active+=events[i].active;previous=events[i].time;
        }
        mStep.localWidthIdleTicks[stage]+=(span-previous)*mStep.localWaveJobs;
    }
    mStep.localLptTicks[stage]+=lpt;
    mStep.localStartupTicks[stage]+=first-mStep.localWaveStart;
    mStep.localDrainTicks[stage]+=mStep.localWaveStart+span-last;
    mStep.localWorkBoundTicks[stage]+=PxMax(work/mStep.localWaveJobs,longest);
    mStep.localLongestTicks[stage]+=longest;
    mStep.localWaveTicks[stage]+=span;mStep.localCapacityTicks[stage]+=span*mStep.localWaveJobs;
    ++mStep.localWaves[stage];mStep.localWaveStart=0;
}

PxU32 AvbdDynamicsContext::localItemBlocks(PxU32 b) const
{
    if(b>=mBlocks.size())
    {
        const auto& h=mRows[b-mBlocks.size()].header();
        return h.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT?PxU32(mIncidencePackets[h.geometryIndex-1].entries):PxU32(mIncidenceFacePackets[b-mBlocks.size()]->nodes);
    }
    return b<mRigidGroups.size()?PxU32(mRigidGroups[b].count):(nodalPartner(b)!=PX_MAX_U32?2u:1u);
}

PxU32 AvbdDynamicsContext::localItemRows(PxU32 block,PxU32 size) const
{
    if(block>=mBlocks.size())
    {
        const PxU32 r=block-mBlocks.size();
        return r<mIncidenceFacePackets.size()?3u*mIncidenceFacePackets[r]->rows:size;
    }
    PxU32 rows=0;
    for(PxU32 s=0;s<size;++s)
    {
        const PxU32 b=size==1?block:block<mRigidGroups.size()?mRigidGroups[block].blocks[s]:(s?mNodalPartners[block]:block);
        rows+=mRowProgram.blockOffsets[b+1]-mRowProgram.blockOffsets[b];
    }
    return PxMax(1u,rows);
}

PxU32 AvbdDynamicsContext::localColorStart(PxU32 color) const
{
    return mColorTasks && !mColorTasks->offsets.empty()?mColorTasks->offsets[color]:mColorOffsets[color];
}

PxU32 AvbdDynamicsContext::localDualRows() const
{
    return localDualRanges().rows+(mStep.incidencePrimal && mStep.iteration+1==mStep.iterationLimit?
        mRowProgram.historyRows.rows:0);
}

void AvbdDynamicsContext::bakeLocalColorTasks()
{
    if(!mStep.localBudget || !mStep.hasParticleBlocks || mStep.particlesRetired)
    {if(mColorTasks)mColorTasks->clear();return;}
    if(!mColorTasks)mColorTasks=PX_NEW(AvbdColorTasks)();
    auto& plan=*mColorTasks;
    const PxU32 workers=mStep.continuation?PxClamp(mStep.workers,1u,PxU32(AvbdCpuBatch::TaskLimit)):1;
    const bool incidence=mStep.incidencePrimal;
    const auto equal=[](const PxArray<PxU32>& a,const PxArray<PxU32>& b)
    {return a.size()==b.size() && (a.empty() || !std::memcmp(a.begin(),b.begin(),size_t(a.size())*sizeof(PxU32)));};
    if(incidence && plan.workers==workers && equal(plan.incidenceOffsets,mColorOffsets) &&
        equal(plan.incidenceShape,mIncidenceTaskShape))
    {++mStep.reusedColorPlans;return;}
    plan.clear();plan.workers=workers;
    ++mStep.bakedColorPlans;
    for(PxU32 color=0;color+1<mColorOffsets.size();++color)
    {
        const PxU32 first=mColorOffsets[color],end=mColorOffsets[color+1];
        plan.offsets.pushBack(plan.tiles.size());plan.wideOffsets.pushBack(plan.wideBlocks.size());
        PxU64 total=0;
        for(PxU32 i=first;i<end;++i)
        {
            const PxU32 b=mColorBlocks[i],size=localItemBlocks(b),rows=localItemRows(b,size);
            // Above the one-block limit the existing multilevel bounded
            // reduction owns assembly AND trial. Do not truncate its domain.
            if(size>32 || (rows>AvbdLocalWork::RowLimit && size!=1)){plan.clear();return;}
            if(rows>AvbdLocalWork::RowLimit){plan.wideBlocks.pushBack(b);continue;}
            total+=rows;
        }
        const PxU32 tileSlots=(workers>1 && total>64u*workers)?(2u*workers):workers;
        const PxU32 target=workers==1?256:PxClamp(PxU32(PxMin(PxU64(256),(total+tileSlots-1)/tileSlots)),16u,256u);
        PxU32 begin=first,blocks=0,refs=0;
        const auto flush=[&](PxU32 stop)
        {
            if(begin<stop)plan.tiles.pushBack({begin,stop,PX_MAX_U32,0,blocks,refs});
            begin=stop;blocks=refs=0;
        };
        for(PxU32 i=first;i<end;++i)
        {
            const PxU32 b=mColorBlocks[i],size=localItemBlocks(b),rows=localItemRows(b,size);
            // A workgroup cooperates only on a single unknown. Paired
            // translations retain their complete off-diagonal Schur blocks.
            // Keep a short particle star in a single primal leaf. Its SIMD
            // grouping and reduction tree must not change with lane occupancy.
            const bool split=!incidence && workers>1 && size==1 && rows>=2*AvbdColorTasks::LeafRows &&
                (b<mBodies.size() || rows>AvbdLocalWork::PrimalLeafRows);
            if(rows>AvbdLocalWork::RowLimit){flush(i);begin=i+1;continue;}
            if(split)
            {
                flush(i);const bool rigid=b<mBodies.size();const PxU32 count=(rows+AvbdColorTasks::LeafRows-1)/AvbdColorTasks::LeafRows;
                const PxU32 part=rigid?plan.rigid.size():plan.nodal.size(),id=plan.splits.size();
                if(rigid)plan.rigid.resize(part+count);else plan.nodal.resize(part+count);
                plan.splits.pushBack({b,part,count,PxI32(count)});
                const PxU32 start=mRowProgram.blockOffsets[b];
                for(PxU32 l=0;l<count;++l)
                {
                    const PxU32 lo=l*AvbdColorTasks::LeafRows,hi=PxMin(rows,lo+AvbdColorTasks::LeafRows);
                    plan.tiles.pushBack({start+lo,start+hi,id,part+l,l?0u:1u,hi-lo});
                }
                begin=i+1;
            }
            else
            {
                if(i>begin && (blocks+size>32 || refs+rows>target || i-begin==32))flush(i);
                blocks+=size;refs+=rows;
            }
        }
        flush(end);
    }
    plan.wideOffsets.pushBack(plan.wideBlocks.size());plan.offsets.pushBack(plan.tiles.size());
    const PxU32 waveLimit=workers==1?1:workers*LocalQueueDepth;
    PxU32 ordinaryTiles=0;
    for(PxU32 c=0;c+1<plan.offsets.size();++c)
    {
        const PxU32 first=plan.offsets[c],end=plan.offsets[c+1];
        plan.offsets[c]=plan.waves.size();
        for(PxU32 t=first;t<end;)
        {
            AvbdColorTasks::Wave wave={t,PxMin(end-t,waveLimit),0,0,0,0,0};
            const PxU32 stop=t+wave.count;
            for(;t<stop;++t)
            {
                const auto& tile=plan.tiles[t];wave.blocks+=tile.blocks;
                wave.maxBlocks=PxMax(wave.maxBlocks,tile.blocks);wave.maxRows=PxMax(wave.maxRows,tile.rows);
                if(tile.split!=PX_MAX_U32){wave.splitBlocks+=tile.blocks;++wave.leaves;}else ++ordinaryTiles;
            }
            // Ordinary tiles of one color have no intervening write dependency.
            // Bake a larger window once for all sweeps. Each callback can
            // consume up to LocalQueueDepth tiles with the usual row limit.
            if(workers>1 && !wave.leaves && plan.wideOffsets[c]==plan.wideOffsets[c+1] &&
                plan.waves.size()>plan.offsets[c])
            {
                auto& previous=plan.waves.back();
                if(!previous.leaves)
                {
                    previous.count+=wave.count;
                    previous.blocks+=wave.blocks;
                    previous.maxBlocks=PxMax(previous.maxBlocks,wave.maxBlocks);
                    previous.maxRows=PxMax(previous.maxRows,wave.maxRows);
                    continue;
                }
            }
            plan.waves.pushBack(wave);
        }
    }
    plan.offsets.back()=plan.waves.size();
    if(incidence){plan.incidenceOffsets=mColorOffsets;plan.incidenceShape=mIncidenceTaskShape;}
    const PxU32 colorCount=plan.offsets.size()>1?plan.offsets.size()-1:0;
    const bool narrowColorGraph=!plan.splits.empty() && ordinaryTiles<colorCount*workers;
    if(!incidence && workers>1 && colorCount>1 && (narrowColorGraph || !plan.wideBlocks.empty()))
    {
        if(!plan.unified)plan.unified=PX_NEW(AvbdUnifiedPrimal)();
        auto& u=*plan.unified;const auto started=PxTime::getCurrentCounterValue();
        u.available=false;u.shape.scopes.clear();u.shape.nodes.clear();u.rootForScope.clear();u.firstTile.clear();u.work.start();
        bool ok=true,hasNodes=false,hasRigids=false;
        const PxU32 colors=plan.offsets.size()-1;
        for(PxU32 c=0;c<colors && ok;++c)
        {
            for(PxU32 w=plan.offsets[c];w<plan.offsets[c+1] && ok;++w)
                for(PxU32 t=plan.waves[w].first;t<plan.waves[w].first+plan.waves[w].count && ok;++t)
                {
                    const auto& tile=plan.tiles[t];
                    if(tile.split==PX_MAX_U32)
                    {
                        ok=u.shape.add(0,t,c,0,AvbdRowTree{0});u.rootForScope.push_back(PX_MAX_U32);u.firstTile.push_back(t);
                    }
                    else
                    {
                        const auto& split=plan.splits[tile.split];if(tile.partial!=split.first)continue;
                        ok=u.shape.add(1,tile.split,c,split.count,AvbdRowTree{split.count});u.rootForScope.push_back(PX_MAX_U32);u.firstTile.push_back(t);
                    }
                }
            for(PxU32 k=plan.wideOffsets[c];k<plan.wideOffsets[c+1] && ok;++k)
            {
                const PxU32 b=plan.wideBlocks[k],lo=mRowProgram.blockOffsets[b],hi=mRowProgram.blockOffsets[b+1];
                const PxU32 owner=u.work.roots.size();u.work.add(b,lo,hi);
                const PxU32 leaves=u.work.roots.back().tiles.count;
                ok=u.shape.add(2,b,c,leaves,AvbdRowTree{leaves});u.rootForScope.push_back(owner);u.firstTile.push_back(PX_MAX_U32);
                if(b<mBodies.size())hasRigids=true;else hasNodes=true;
            }
        }
        if(!ok){PxAtomicExchange(&mLocalDomainFailed,1);return;}
        const auto writes=[&](PxU32 s,const auto& emit)
        {
            const auto& scope=u.shape.scopes[s];
            const auto members=[&](PxU32 item)
            {
                const PxU32 count=localItemBlocks(item);
                for(PxU32 k=0;k<count;++k)emit(count==1?item:item<mRigidGroups.size()?mRigidGroups[item].blocks[k]:(k?mNodalPartners[item]:item));
            };
            if(scope.kind==0)
            {const auto& tile=plan.tiles[scope.payload];for(PxU32 i=tile.begin;i<tile.end;++i)members(mColorBlocks[i]);}
            else members(scope.kind==1?plan.splits[scope.payload].block:scope.payload);
        };
        const auto rows=[&](PxU32 s,const auto& emit)
        {
            writes(s,[&](PxU32 b){if(b>=mBlocks.size()){ok=false;return;}
                for(PxU32 k=mRowProgram.blockOffsets[b];k<mRowProgram.blockOffsets[b+1];++k)emit(mRowProgram.blockRows[k]);});
        };
        const auto source=unifiedSource(u.shape,writes,rows);
        const bool compiledFwd=u.compiler.compile(u.forward,source,mBlocks.size(),mRows.size(),false);
        const bool compiledRev=compiledFwd && ok && u.compiler.compileReverseFromForward(u.reverse,u.forward,source);
        if(!ok){PxAtomicExchange(&mLocalDomainFailed,1);return;}
        if(!compiledFwd || !compiledRev)return;
        if(!u.work.roots.empty())
        {
            u.work.prepare(0,1);
            if(hasRigids)u.work.partials.resize(u.work.nodes);
            if(hasNodes){u.work.nodal.resize(u.work.nodes);u.work.nodalEnergy.resize(u.work.nodes);u.work.nodalTrials.resize(u.work.states.size());}
        }
        u.compileTicks=PxTime::getCurrentCounterValue()-started;u.available=true;
    }

}

void AvbdDynamicsContext::assembleColorLeaf(PxU32 tileIndex)
{
    auto& plan=*mColorTasks;const auto tile=plan.tiles[tileIndex];auto& split=plan.splits[tile.split];
    const PxU32 b=split.block;const bool rigid=b<mBodies.size();
    AvbdLocalBlockState state;
    if(rigid)
    {
        state.body=b;state.original=PxTransform(mBodies[b].p,mBodies[b].q);
        sampleLocalBlock(state,tile.begin,tile.end,plan.rigid[tile.partial],false);
    }
    else
    {
        auto& partial=plan.nodal[tile.partial];partial=AvbdNodalAssembly();
        assembleNodalRows(b,tile.begin,tile.end,partial);
    }
}

void AvbdDynamicsContext::finishColorSplit(PxU32 splitIndex)
{
    auto& plan=*mColorTasks;auto& split=plan.splits[splitIndex];
    const PxU32 b=split.block;const bool rigid=b<mBodies.size();
    AvbdLocalBlockState state;
    if(rigid){state.body=b;state.original=PxTransform(mBodies[b].p,mBodies[b].q);}
    if(mLocalDomainFailed)return;
    for(PxU32 stride=1;stride<split.count;stride*=2)
        for(PxU32 i=0;i+stride<split.count;i+=2*stride)
        {
            const PxU32 a=split.first+i,c=a+stride;
            if(rigid)plan.rigid[a].merge(plan.rigid[a],plan.rigid[c],false);
            else plan.nodal[a].add(plan.nodal[c]);
        }
    if(rigid)
    {
        mPrimalSteps[b]=finishRigidAssembly(state,plan.rigid[split.first]);
        if(mBodies[b].p!=state.original.p || !(mBodies[b].q==state.original.q))mPrimalChangedIteration[b]=mStep.iteration+1;
    }
    else
    {
        bool anyOpen=false;
        for(PxU32 l=0;l<split.count;++l)if(plan.nodal[split.first+l].leafOpenMask){anyOpen=true;break;}
        finishNodalAssembly(b,plan.nodal[split.first],anyOpen?&plan.nodal[split.first]:NULL,anyOpen?split.count:0u,NULL);
    }
}
void AvbdDynamicsContext::executeColorLeaf(PxU32 tileIndex)
{
    assembleColorLeaf(tileIndex);
    auto& plan=*mColorTasks;const auto& tile=plan.tiles[tileIndex];auto& split=plan.splits[tile.split];
    if(PxAtomicDecrement(&split.remaining))return;
    split.remaining=PxI32(split.count);finishColorSplit(tile.split);
}

void AvbdDynamicsContext::runUnifiedPrimalLane(PxU32 slot)
{
    using Flow=UnifiedPrimalFlow;
    auto& plan=*mColorTasks;auto& u=*plan.unified;auto& queue=u.flow;
    const auto wake=[&](const PxU32* slots,PxU32 wakeCount)
    {
        for(PxU32 i=0;i<wakeCount;++i)
        {PxAtomicIncrement(reinterpret_cast<volatile PxI32*>(&mStep.submittedTasks));static_cast<AvbdUnifiedPrimalLane*>(u.lanes[slots[i]])->submit();}
    };
    PxU32 slots[AvbdCpuBatch::TaskLimit],wakeCount=0;
    Flow::Item item;
    bool haveItem=queue.enterAndTake(item,slots,PxU32(AvbdCpuBatch::TaskLimit),wakeCount);
    if(wakeCount)wake(slots,wakeCount);
    for(PxU32 count=0;count<32 && haveItem;++count)
    {
        bool done=false;
        if(!mLocalDomainFailed)
        {
            const auto& scope=u.shape.scopes[item.scope];
            if(item.phase==Flow::Ordinary)solveLocalBatch(scope.payload,scope.payload+1,0,slot);
            else
            {
                const bool numeric=item.phase!=Flow::Begin && item.phase!=Flow::Release;
                if(numeric && mStep.countNodalSolves)PxAtomicMax(&mPeakPrimalTasks,PxAtomicIncrement(&mActivePrimalTasks));
                if(item.phase==Flow::SplitLeaf)assembleColorLeaf(u.firstTile[item.scope]+item.job);
                else if(item.phase==Flow::SplitFinish)finishColorSplit(scope.payload);
                else if(item.phase==Flow::Begin)
                {
                    const auto owner=u.rootForScope[item.scope];auto& state=u.work.states[owner];
                    const auto body=state.body,root=state.root;state=AvbdLocalBlockState();state.body=body;state.root=root;
                    if(body<mBodies.size())state.original=PxTransform(mBodies[body].p,mBodies[body].q);
                    else u.work.nodalTrials[owner]=AvbdNodalTrial();
                }
                else if(item.phase!=Flow::Release)
                {solveUnifiedWideJob(item.scope,item.phase,item.level,item.job);done=u.work.states[u.rootForScope[item.scope]].done;}
                if(numeric && mStep.countNodalSolves)PxAtomicDecrement(&mActivePrimalTasks);
            }
        }
        Flow::Item nextItem;
        bool nextHave=false;
        wakeCount=0;
        const auto completion=queue.finishAndNext(item,done,mLocalDomainFailed!=0,count+1<32,nextItem,nextHave,slots,PxU32(AvbdCpuBatch::TaskLimit),wakeCount);
        if(!completion || completion.rejected)
        {
            PxAtomicExchange(&mLocalDomainFailed,1);
            haveItem=false;
            break;
        }
        if(wakeCount)wake(slots,wakeCount);
        item=nextItem;
        haveItem=nextHave;
    }
}

bool AvbdDynamicsContext::dispatchUnifiedPrimal()
{
    auto& plan=*mColorTasks;auto& u=*plan.unified;
    if(u.active)
    {
        u.active=false;
        if(u.flow.rejected())PxAtomicExchange(&mLocalDomainFailed,1);
        mStep.nextColor=mColorOffsets.size()-1;mStep.localCursor=localColorStart(mStep.nextColor);
        if(mStep.config.unifiedPrimalTrace)
        {
            const auto f=PxTime::getBootCounterFrequency();const double us=.01*double(f.mNumerator)/double(f.mDenominator);
            std::fprintf(stderr,"[AVBD_UNIFIED_PRIMAL] frame=%u round=%u reverse=%u scopes=%u wideRoots=%u nodes=%u edges=%u callbacks=%u items=%u complete=%u peakActive=%u queueCapacityBytes=%llu numericBytes=%llu graphBytes=%llu compilerBytes=%llu compileUs=%.9g spanUs=%.9g phaseJobs=%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u rejected=%u\n",
                mIslandSoftLiveStamp,mStep.iteration,unsigned(mStep.reverseColors),unsigned(u.shape.scopes.size()),u.work.roots.size(),unsigned(u.shape.nodes.size()),
                unsigned((mStep.reverseColors?u.reverse:u.forward).children.size()),u.flow.callbacks,u.flow.physical,u.flow.completedScopes,u.flow.peakActive,
                (unsigned long long)u.flow.metadataBytes(),(unsigned long long)u.work.scratchBytes(),(unsigned long long)(u.forward.bytes()+u.reverse.bytes()),
                (unsigned long long)u.compiler.compilerBytes(),double(u.compileTicks)*us,double(PxTime::getCurrentCounterValue()-u.started)*us,
                u.flow.phaseJobs[0],u.flow.phaseJobs[1],u.flow.phaseJobs[2],u.flow.phaseJobs[3],u.flow.phaseJobs[4],u.flow.phaseJobs[5],u.flow.phaseJobs[6],
                u.flow.phaseJobs[7],u.flow.phaseJobs[8],u.flow.phaseJobs[9],u.flow.phaseJobs[10],unsigned(u.flow.rejected()));
        }
        return true;
    }
    const PxU32 workers=mStep.continuation?PxClamp(mStep.workers,1u,PxU32(AvbdCpuBatch::TaskLimit)):1;
    if(mStep.continuation)while(u.lanes.size()<workers)u.lanes.pushBack(PX_NEW(AvbdUnifiedPrimalLane)(*this,mContextID,u.lanes.size()));
    u.active=true;u.started=PxTime::getCurrentCounterValue();
    u.flow.begin(u.shape,mStep.reverseColors?u.reverse:u.forward,workers);
    if(u.flow.reserveInline())do{runUnifiedPrimalLane(0);}while(u.flow.retire(0)==UnifiedPrimalFlow::Requeue);
    if(!u.flow.leaveControl())return false;
    return dispatchUnifiedPrimal();
}


bool AvbdDynamicsContext::dispatchRowRanges(PxU32 stage,PxU32& cursor,PxU32 end,PxU32 perTask)
{
    const PxU32 workers=mStep.continuation ? PxClamp(mStep.workers,1u,PxU32(AvbdCpuBatch::TaskLimit)) : 1u;
    const PxU32 limit=PxMin(PxU32(LocalTaskLimit),workers==1?1u:workers*LocalQueueDepth);
    PxU32 starts[LocalTaskLimit],stops[LocalTaskLimit],count=0;
    if(stage==NpContactPackStage)
    {
        const PxU32 remaining=end-cursor;
        count=PxMax(1u,PxMin(workers,(remaining+1u)/2u));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=1u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==PointInterfaceStage)
    {
        const PxU32 remaining=end-cursor;
        count=PxMax(1u,PxMin(workers,(remaining+1u)/2u));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=2u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==JointRefreshStage)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 minJointsPerLane=32u;
        count=PxMax(1u,PxMin(workers,remaining/minJointsPerLane));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=32u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==DualJointStage)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 minJointsPerLane=128u;
        count=PxMax(1u,PxMin(workers,remaining/minJointsPerLane));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=64u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==ContactConditionStage)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 minContactsPerLane=256u;
        count=PxMax(1u,PxMin(workers,remaining/minContactsPerLane));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=256u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==DualContactStage)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 minContactsPerLane=256u;
        count=PxMax(1u,PxMin(workers,remaining/minContactsPerLane));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=256u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==FinishJointsStage)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 minJointsPerLane=64u;
        count=PxMax(1u,PxMin(workers,remaining/minJointsPerLane));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=64u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==FinalizeBodiesStage)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 minBodiesPerLane=64u;
        count=PxMax(1u,PxMin(workers,remaining/minBodiesPerLane));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=64u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==IslandSolveStage)
    {
        const PxU32 remaining=end-cursor;
        count=PxMax(1u,PxMin(workers,remaining));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=1u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==FeatherstoneStepStage)
    {
        const PxU32 remaining=end-cursor;
        count=PxMax(1u,PxMin(workers,remaining));
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=1u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==WarmCheckStage && workers>1u)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 step=PxMax(1u,perTask);
        const PxU32 minMasksPerLane=PxMax(step*4u,32u);
        const PxU32 maxLanes=PxMax(1u,PxMin(workers,remaining/minMasksPerLane));
        count=PxMin(remaining,maxLanes);
        mMaterialCursor=PxI32(cursor);
        mMaterialEnd=end;
        mMaterialStep=count>1u ? step : remaining;
        cursor=end;
        for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
        return submitLocalWave(stage,count,starts,stops);
    }
    if(stage==MaterialCompileStage)
    {
        const PxU32 remaining=end-cursor;
        const PxU32 minRowsPerLane=256u;
        const PxU32 maxLanes=PxMax(1u,PxMin(workers,remaining/minRowsPerLane));
        count=PxMin(remaining,maxLanes);
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=end;
            mMaterialStep=128u;
            cursor=end;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;stops[0]=end;cursor=end;
        return submitLocalWave(stage,1u,starts,stops);
    }
    if(stage==MaterialSolveStage || stage==MaterialResidualStage || stage==MaterialIslandStage)
    {
        // A range ends at the color, residual or island barrier. Clamp lanes by
        // active patch count and pack up to PatchesPerTask jobs per callback.
        PxU32 patchCount=0;
        if(stage==MaterialIslandStage)
        {
            const PxU32 base=mContactMaterial.coloredJobs();
            for(PxU32 j=cursor;j<end;++j)
            {
                const auto& job=mContactMaterial.jobs[base+j];
                for(PxU32 id=job.begin;id<job.end;++id)
                    patchCount+=mContactMaterial.islands[id].end-mContactMaterial.islands[id].begin;
            }
        }
        else
        {
            for(PxU32 j=cursor;j<end;++j)
                patchCount+=mContactMaterial.jobs[j].end-mContactMaterial.jobs[j].begin;
        }
        const PxU32 jobsPerCallback=AvbdContactMaterial::PatchesPerTask;
        const PxU32 minPatchesPerLane=(stage==MaterialIslandStage) ? 64u : ((stage==MaterialSolveStage) ? 96u : 256u);
        const PxU32 maxLanes=PxMax(1u,PxMin(workers,patchCount/minPatchesPerLane));
        const PxU32 ready=PxMin(end-cursor,limit*jobsPerCallback);
        count=PxMax(PxMin(ready,maxLanes),(ready+jobsPerCallback-1)/jobsPerCallback);
        if(count>1u)
        {
            mMaterialCursor=PxI32(cursor);
            mMaterialEnd=cursor+ready;
            mMaterialStep=(stage==MaterialIslandStage) ? 1u : PxClamp(ready/(count*3u),1u,jobsPerCallback);
            cursor+=ready;
            for(PxU32 lane=0;lane<count;++lane){starts[lane]=0u;stops[lane]=0u;}
            return submitLocalWave(stage,count,starts,stops);
        }
        starts[0]=cursor;cursor+=ready;stops[0]=cursor;
        return submitLocalWave(stage,1u,starts,stops);
    }
    while(count<limit && cursor<end)
    {
        starts[count]=cursor;
        cursor+=PxMin(perTask,end-cursor);
        stops[count++]=cursor;
    }
    return submitLocalWave(stage,count,starts,stops);
}

bool AvbdDynamicsContext::dispatchLocalBatch(PxU32 stage)
{
    if(stage==0 && mColorTasks && !mColorTasks->offsets.empty())
    {
        const auto& w=mColorTasks->waves[mStep.localCursor++];
        mStep.localBlocks+=w.blocks;++mStep.bakedColorWaves;
        mStep.splitPrimalBlocks+=w.splitBlocks;mStep.splitRowLeaves+=w.leaves;
        mStep.localPrimalMaxBlocks=PxMax(mStep.localPrimalMaxBlocks,w.maxBlocks);
        mStep.localPrimalMaxRows=PxMax(mStep.localPrimalMaxRows,w.maxRows);
        const PxU32 lanes=PxMin(w.count,PxMax(1u,mColorTasks->workers));
        mColorTasks->tileCount=w.count;
        if(lanes<w.count)mColorTasks->nextTile=PxI32(lanes);
        return submitLocalWave(stage,lanes,NULL,NULL,w.first);
    }
    PxU32& cursor=stage==NodalImpactStage?mStep.impactCursor:stage==IncidenceHistoryStage?mStep.historyCursor:stage==NodalLoadStage?mStep.loadCursor:stage==NodalMatchStage?mStep.nominationCursor:stage==3?mLocalWork->cursor:stage==2?mStep.queryCursor:stage==1?mStep.dualCursor:mStep.localCursor;
    const PxU32 end=stage==NodalImpactStage?mNodalImpactRows.size():stage==IncidenceHistoryStage?incidenceHistoryEnd(cursor>=incidenceHistoryEnd(false)):stage==NodalLoadStage?mNodalContacts.size():stage==NodalMatchStage?nominationJobs():stage==3?mLocalWork->jobs():stage==2?mContactRowCount+mNodalContacts.size():stage==1?localDualRows():localColorStart(mStep.nextColor+1);
    if(stage==3)++mStep.tiledWaves;
    const PxU32 workers=mStep.continuation?PxClamp(mStep.workers,1u,PxU32(AvbdCpuBatch::TaskLimit)):1u;
    // Every phase queues bounded independent jobs, with one fan-in before
    // changing the color, dual epoch or high-degree reduction level.
    const PxU32 taskLimit=workers>1?workers*LocalQueueDepth:1;
    const PxU32 itemLimit=stage==3?mLocalWork->cpuBatchLimit():
        (stage==1 || stage==2 || stage==NodalLoadStage || stage==NodalImpactStage)?PxU32(LocalDualBatchLimit):32u;
    if(stage==0 && cursor==mColorOffsets[mStep.nextColor])
    {
        // One linear cost scan per color, with no persistent topology cache.
        mStep.localColorWork=0;
        for(PxU32 i=cursor;i<end;++i)
        {
            const PxU32 b=mColorBlocks[i],size=localItemBlocks(b);
            const PxU32 work=localItemRows(b,size);
            if(work<=AvbdLocalWork::RowLimit)mStep.localColorWork+=work;
        }
    }
    // Tiny 3x3 stencils cost less than a CPU dispatch. Coalesce independent
    // work within the same color; sufficiently wide colors still issue two
    // jobs per lane. Device work items and both hard batch bounds are intact.
    const bool inlineSmallRigid = stage==0 && mStep.particlesRetired && (end - cursor) <= 32u && mStep.localColorWork <= 256u;
    const PxU32 effWorkers = inlineSmallRigid ? 1u : workers;
    const PxU32 effTaskLimit = inlineSmallRigid ? 1u : taskLimit;
    const PxU32 lanes=mStep.hasParticleBlocks && !mStep.particlesRetired && mStep.localColorWork<=128*effWorkers?effWorkers:2*effWorkers;
    const PxU32 rowTarget=stage==0 && effWorkers>1?
        PxU32(PxMax(PxU64(mStep.hasParticleBlocks && !mStep.particlesRetired?16:1),PxMin(PxU64(256),(mStep.localColorWork+lanes-1)/lanes))):256;
    PxU32 starts[LocalTaskLimit],stops[LocalTaskLimit],count=0;
    while(count<effTaskLimit && cursor<end)
    {
        if(stage==1)
        {
            const auto& active=localDualRanges();
            const PxU32 dual=active.rows;
            const auto& ranges=cursor<dual?active:mRowProgram.historyRows;
            PxU32 first;
            const PxU32 size=PxMin(PxU32(LocalDualBatchLimit),ranges.locate(cursor<dual?cursor:cursor-dual,first));
            starts[count]=first;stops[count]=first+size;cursor+=size;++count;
            mStep.localDualMaxRows=PxMax(mStep.localDualMaxRows,size);mStep.localRows+=size;
            continue;
        }
        if(stage==3)
        {
            const auto& work=*mLocalWork;
            const PxU32 state=work.owner(cursor);
            // The leaf kernel already returns for a completed local search.
            // Avoid submitting its no-op jobs in later bounded search rounds.
            if(work.states[state].done){++cursor;continue;}
        }
        starts[count]=cursor;PxU32 references=0,physicalBlocks=0;
        while(cursor<end && cursor-starts[count]<itemLimit)
        {
            const PxU32 block=stage==0?mColorBlocks[cursor]:0;
            const PxU32 size=stage==0?localItemBlocks(block):1;
            PxU32 work=stage==NodalMatchStage?nominationRows(cursor):stage==IncidenceHistoryStage?incidenceHistoryRows(cursor):1u;
            if(stage==0)
            {
                work=localItemRows(block,size);
                if(work>AvbdLocalWork::RowLimit)
                {
                    if(size!=1){PxAtomicExchange(&mLocalDomainFailed,1);return true;}
                    if(references)break;
                    // The color's high-degree singletons join the same update
                    // through bounded row leaves after these inline tasks.
                    ++cursor;starts[count]=cursor;continue;
                }
            }
            if(stage==0 && references && references+work>rowTarget)break;
            if(references+work>256 || (stage==0 && physicalBlocks+size>32))break;
            if(stage==0)mStep.localColorWork-=work;
            references+=work;physicalBlocks+=size;++cursor;
        }
        if(cursor==starts[count])break;
        stops[count]=cursor;
        if(stage==0)
        {mStep.localPrimalMaxBlocks=PxMax(mStep.localPrimalMaxBlocks,physicalBlocks);
            mStep.localPrimalMaxRows=PxMax(mStep.localPrimalMaxRows,references);}
        else if(stage==1)mStep.localDualMaxRows=PxMax(mStep.localDualMaxRows,cursor-starts[count]);
        else if(stage==2)mStep.localQueryMaxRows=PxMax(mStep.localQueryMaxRows,cursor-starts[count]);
        else if(stage==NodalMatchStage)mStep.nominationMaxRows=PxMax(mStep.nominationMaxRows,references);
        if(stage==1)mStep.localRows+=cursor-starts[count];
        else if(stage==3)mStep.tiledJobs+=cursor-starts[count];
        else if(stage==0)mStep.localBlocks+=physicalBlocks;
        ++count;
    }
    if(!count)return true;
    return submitLocalWave(stage,count,starts,stops);
}

void AvbdDynamicsContext::runColorLane(PxU32 slot)
{
    const PxU32 lanes=mColorTasks->lanes;
    const PxU32 first=7*slot+1,stop=PxMin(lanes,first+7);
    for(PxU32 child=first;child<stop;++child)
    {
        if(mStep.localTimeline)mProfileScratch->localWaveTaskReady[child]=PxTime::getCurrentCounterValue();
        mColorLanes[child-1]->submit(*mColorContinuation);
    }
    const PxU32 tile=mColorTasks->firstTile+slot;
    solveLocalBatch(tile,tile+1,0,slot);
    if(mColorTasks->tileCount<=lanes)return;
    const PxU64 started=mStep.profile?mProfileScratch->localWaveTaskStarts[slot]:0;
    StepState::HotItem hottest=mStep.profile?mProfileScratch->hotItems[slot]:StepState::HotItem{};
    for(;;)
    {
        const PxU32 index=PxU32(PxAtomicIncrement(&mColorTasks->nextTile)-1);
        if(index>=mColorTasks->tileCount)break;
        const PxU32 next=mColorTasks->firstTile+index;
        solveLocalBatch(next,next+1,0,slot);
        if(mStep.profile && mProfileScratch->hotItems[slot].ticks>hottest.ticks)hottest=mProfileScratch->hotItems[slot];
    }
    if(mStep.profile)
    {
        mProfileScratch->hotItems[slot]=hottest;
        mProfileScratch->localWaveTaskStarts[slot]=started;
        mProfileScratch->localWaveTaskTicks[slot]=PxTime::getCurrentCounterValue()-started;
    }
}

void AvbdDynamicsContext::runLocalWaveLane(PxU32 slot,PxU32 begin,PxU32 end,PxU32 stage)
{
    const PxU32 lanes=mStep.localWaveLanes;
    const PxU32 first=7*slot+1,stop=PxMin(lanes,first+7);
    for(PxU32 child=first;child<stop;++child)
    {
        if(mStep.localTimeline)mProfileScratch->localWaveTaskReady[child]=PxTime::getCurrentCounterValue();
        mBlockTasks[child]->submitDirect(*mColorContinuation);
    }
    solveLocalBatch(begin,end,stage,slot);
}

bool AvbdDynamicsContext::submitLocalWave(PxU32 stage,PxU32 count,const PxU32* starts,const PxU32* stops,PxU32 firstTile)
{
    const PxU32 workers=mStep.continuation?PxClamp(mStep.workers,1u,PxU32(AvbdCpuBatch::TaskLimit)):1u;
    mStep.localQueuePeak=PxMax(mStep.localQueuePeak,count);
    if(mStep.profile)
    {mStep.localWaveStart=PxTime::getCurrentCounterValue();mStep.localWaveStage=stage;
        mStep.localWaveJobs=PxMin(count,workers);mStep.localWaveTaskCount=count;}
    if(count>1)
    {
        if(!mColorContinuation)mColorContinuation=PX_NEW(AvbdAdvanceTask)(*this,mContextID);
        auto* next=mColorContinuation;auto& tm=*mStep.continuation->getTaskManager();
        if(!starts)
        {
            while(mColorLanes.size()+1<count)
                mColorLanes.pushBack(PX_NEW(AvbdColorLane)(*this,mContextID,mColorLanes.size()+1));
            mColorTasks->firstTile=firstTile;mColorTasks->lanes=count;
            next->reserveWave(tm,count);mStep.submittedTasks+=count-1;
            if(mStep.localTimeline)mProfileScratch->localWaveTaskReady[0]=PxTime::getCurrentCounterValue();
            runColorLane(0);
            const bool complete=next->completeInline();if(complete)finishLocalProfileWave();return complete;
        }
        while(mBlockTasks.size()<count)mBlockTasks.pushBack(PX_NEW(AvbdBlockSolveTask)(*this,mContextID));
        for(PxU32 i=1;i<count;++i)
        {
            auto* task=mBlockTasks[i];task->local=true;task->coarse=false;task->localStage=stage;
            task->begin=starts[i];task->end=stops[i];task->slot=i;
        }
        mStep.localWaveLanes=count;
        next->reserveWave(tm,count);mStep.submittedTasks+=count-1;
        if(mStep.localTimeline)mProfileScratch->localWaveTaskReady[0]=PxTime::getCurrentCounterValue();
        runLocalWaveLane(0,starts[0],stops[0],stage);
        const bool complete=next->completeInline();if(complete)finishLocalProfileWave();return complete;
    }
    if(mStep.localTimeline)mProfileScratch->localWaveTaskReady[0]=PxTime::getCurrentCounterValue();
    solveLocalBatch(starts?starts[0]:firstTile,stops?stops[0]:firstTile+1,stage,0);finishLocalProfileWave();return true;
}

bool AvbdDynamicsContext::dispatchLocalWork()
{
    const bool baked=mColorTasks && !mColorTasks->offsets.empty();
    if(baked && mColorTasks->wideOffsets[mStep.nextColor]==mColorTasks->wideOffsets[mStep.nextColor+1])return true;
    if(!mLocalWork || !mLocalWork->active)
    {
        const auto& offsets=baked?mColorTasks->wideOffsets:mColorOffsets;
        const auto& blocks=baked?mColorTasks->wideBlocks:mColorBlocks;
        if(mLocalWork)mLocalWork->start();
        bool hasNodes=false,hasRigids=false;
        for(PxU32 k=offsets[mStep.nextColor];k<offsets[mStep.nextColor+1];++k)
        {
            const PxU32 b=blocks[k];if(b>=mBlocks.size())continue;
            const PxU32 begin=mRowProgram.blockOffsets[b],end=mRowProgram.blockOffsets[b+1];
            if(end-begin<=AvbdLocalWork::RowLimit)continue;
            if(!mLocalWork)mLocalWork=PX_NEW(AvbdLocalWork)();
            mLocalWork->add(b,begin,end);
            if(b<mBodies.size())hasRigids=true;else hasNodes=true;
            ++mStep.tiledBlocks;++mStep.localBlocks;mStep.tiledMaxRows=PxMax(mStep.tiledMaxRows,end-begin);
        }
        if(!mLocalWork || mLocalWork->roots.empty())return true;
        auto& w=*mLocalWork;
        w.prepare(mStep.nextColor,mColorOffsets.size()-1);
        if(hasNodes)
        {
            w.nodal.resize(w.nodes);w.nodalEnergy.resize(w.nodes);w.nodalTrials.resize(w.states.size());
        }
        if(hasRigids)w.partials.resize(w.nodes);
        for(PxU32 i=0;i<w.states.size();++i)
        {
            auto& state=w.states[i];
            if(state.body<mBodies.size())state.original=PxTransform(mBodies[state.body].p,mBodies[state.body].q);
            else w.nodalTrials[i]=AvbdNodalTrial();
        }
        mStep.tiledLeaves+=w.leaves;
        mStep.tiledScratchBytes=PxMax(mStep.tiledScratchBytes,w.scratchBytes());
    }
    auto& work=*mLocalWork;
    while(!mLocalDomainFailed)
    {
        if(work.cursor<work.jobs())
        {if(!dispatchLocalBatch(3))return false;continue;}
        work.cursor=0;
        switch(work.phase)
        {
        case AvbdLocalWork::Assemble:work.phase=AvbdLocalWork::ReduceAssembly;work.level=0;break;
        case AvbdLocalWork::ReduceAssembly:
            if(++work.level==work.levels)work.phase=AvbdLocalWork::Direction;break;
        case AvbdLocalWork::Direction:work.phase=AvbdLocalWork::Trial;break;
        case AvbdLocalWork::Trial:work.phase=AvbdLocalWork::ReduceTrial;work.level=0;break;
        case AvbdLocalWork::ReduceTrial:
            if(++work.level==work.levels)work.phase=AvbdLocalWork::Accept;break;
        case AvbdLocalWork::Accept:
            bool done=true;for(const auto& state:work.states)done &= state.done;
            if(done){mLocalWork->active=false;return true;}
            if(++work.search>=AvbdLocalWork::SearchLimit){PxAtomicExchange(&mLocalDomainFailed,1);break;}
            work.phase=AvbdLocalWork::Trial;break;
        }
    }
    mLocalWork->active=false;return true;
}

void AvbdDynamicsContext::compileNodalSurfaceRows()
{
    // Native materials and NP contacts share the same block CSR and colors.
    PxU32 rowCount=0,supportCount=0;
    for(auto& cache:mIslandSurfaceCache)if(cache.liveStamp==mIslandSurfaceLiveStamp && cache.surface && !cache.sheetAdmitted)
    {
        const auto& core=cache.surface->getCore();
        if(!(core.cpuElasticityDamping>=0 && PxIsFinite(core.cpuElasticityDamping) &&
             core.cpuBendingDamping>=0 && PxIsFinite(core.cpuBendingDamping)))
        {
            std::fprintf(stderr,"[AVBD_PARTICLE3] status=UNSUPPORTED reason=host_np_or_damping_uncompiled\n");
            PxAtomicExchange(&mLocalDomainFailed,1);return;
        }
        const AvbdNodalReal E=core.cpuYoungs,nu=core.cpuPoissons,t=core.cpuThickness;
        if(!(E>0 && nu>-1 && nu<.5f && t>0) || cache.nbTriangles!=cache.restMesh->getNbTriangles())
        {PxAtomicExchange(&mLocalDomainFailed,1);return;}
        const AvbdNodalReal mu=E*t/(2*(1+nu)),lambda=E*t*nu/(1-nu*nu),bending=core.cpuBendingStiffness;
        const AvbdNodalReal elasticVisc=(mDt>0.f && core.cpuElasticityDamping>0.f)?AvbdNodalReal(core.cpuElasticityDamping)/mDt:AvbdNodalReal(0);
        const AvbdNodalReal bendVisc=(mDt>0.f && core.cpuBendingDamping>0.f && bending>0)?AvbdNodalReal(core.cpuBendingDamping)/mDt:AvbdNodalReal(0);
        const bool hasDamping=(elasticVisc>0 || bendVisc>0);
        const bool flatten=core.surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING);
        const bool bakeBending=!cache.nodalRest || cache.bakedFlattening!=flatten;
        if(!cache.nodalRest)
        {
            cache.nodalRest=static_cast<AvbdNodalShellRest*>(PX_ALLOC(
                sizeof(AvbdNodalShellRest)*(cache.nbTriangles+cache.nbBends),"AvbdNodalShellRest"));
            if(!cache.nodalRest){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            PxF64 areaSum=0;
            for(PxU32 i=0;i<cache.nbTriangles;++i)
            {
                const auto& tri=cache.triangles[i];auto& rest=cache.nodalRest[i];
                rest=AvbdNodalShellRest();rest.area=tri.restArea;
                areaSum+=tri.restArea;
                rest.shape[1]=AvbdNodalVec3(tri.dmInv00,tri.dmInv01,0);
                rest.shape[2]=AvbdNodalVec3(tri.dmInv10,tri.dmInv11,0);
                rest.shape[0]=-rest.shape[1]-rest.shape[2];
            }
            cache.meanRestArea=PxReal(areaSum/cache.nbParticles);
            for(PxU32 i=0;i<cache.nbBends;++i)
            {
                auto& rest=cache.nodalRest[cache.nbTriangles+i];rest=AvbdNodalShellRest();
                rest.kind=rest.Hinge;rest.length=cache.bends[i].restLength;
            }
        }
        cache.longitudinalAreaModulus=PxReal((lambda+2*mu)*cache.meanRestArea);
        if(bakeBending)
        {
            for(PxU32 i=0;i<cache.nbBends;++i)
            {
                auto& rest=cache.nodalRest[cache.nbTriangles+i];
                const PxReal theta=flatten?0:cache.bends[i].restShapeAngle;
                rest.restCos=PxCos(theta);rest.restSin=PxSin(theta);
            }
            cache.bakedFlattening=flatten;
        }
        const bool selfCollisionDisabled=core.bodyFlags.isSet(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION);
        if(!hasDamping && !cache.membrane && (bending==0 || selfCollisionDisabled))cache.membrane=PX_NEW(AvbdMembraneCache)();
        bool warm=false;
        if(cache.membrane && !hasDamping)
        {
            auto& history=*cache.membrane;
            history.response.resize(3*cache.nbTriangles,PxVec3(0));
            warm=history.published && history.published+1==cache.liveStamp && history.dt==mDt &&
                history.mu==mu && history.lambda==lambda;
            history.dt=mDt;history.mu=mu;history.lambda=lambda;history.bending=bending;
            history.firstRow=mRows.size()+rowCount;history.published=0;
        }
        const PxU32 bends=bending>0?cache.nbBends:0;
        if(PxU64(mRows.size())+rowCount+cache.nbTriangles+bends>=PX_MAX_U32)
        {PxAtomicExchange(&mLocalDomainFailed,1);return;}
        const PxU32 count=cache.nbTriangles+bends;
        const PxU32 cacheIndex=PxU32(&cache-mIslandSurfaceCache.begin());
        const bool continuous=cache.packedStamp && cache.packedStamp+1==cache.liveStamp && cache.packedRows==count;
        const bool reuseSupports=continuous && cache.packedSupport==supportCount && cache.packedBlock==cache.blockStart;
        bool reuseMaterials=!hasDamping && continuous && cache.packedMaterial==rowCount && rowCount+count<=mNodalShellMaterials.size();
        if(reuseMaterials)
        {
            const auto& first=mNodalShellMaterials[rowCount];
            reuseMaterials=first.rest==cache.nodalRest && first.mu==mu && first.lambda==lambda &&
                first.bending==bending && first.warm==warm && first.viscosity==0 &&
                first.previous==(cache.membrane?cache.membrane->response.begin():NULL);
        }
        mSurfaceBatches.pushBack({cacheIndex,mRows.size()+rowCount,supportCount,
            rowCount,count,mu,lambda,bending,elasticVisc,bendVisc,warm,reuseSupports,reuseMaterials});
        if(!mNpContactRowCount)mSurfacePrefix.pushBack({cache.topologyRevision,cache.blockStart,count});
        rowCount+=count;
        supportCount+=3*cache.nbTriangles+4*bends;
    }
    if(!mNodalShellMaterials.resizeUninitialized(rowCount) || !mRows.appendMaterialSlots(rowCount))
    {PxAtomicExchange(&mLocalDomainFailed,1);return;}
    mNativeMaterialEnd=mRows.size();
}

void AvbdDynamicsContext::packSurfaceRows(PxU32 first,PxU32 end)
{
    // No append or allocation here. A lane owns these rows, their typed
    // payloads and their support slices until the common assembly barrier.
    PxU32 lo=0,hi=mSurfaceBatches.size();
    while(hi-lo>1)
    {
        const PxU32 mid=lo+(hi-lo)/2;
        if(mSurfaceBatches[mid].firstMaterial<=first)lo=mid;else hi=mid;
    }
    for(;first<end;++lo)
    {
        const SurfaceBatch& batch=mSurfaceBatches[lo];
        const auto& cache=mIslandSurfaceCache[batch.cacheIndex];
        const PxU32 stop=PxMin(end,batch.firstMaterial+batch.count);
        for(;first<stop;++first)
        {
            const PxU32 i=first-batch.firstMaterial;
            AvbdRow row={};
            row.kernelId=eAVBD_ROW_KERNEL_NODAL_SHELL;row.bodyA=row.bodyB=PX_MAX_U32;
            row.geometryIndex=first+1;
            const bool triangle=i<cache.nbTriangles;
            row.supportCount=triangle?3:4;
            row.supportStart=batch.firstSupport+(triangle?3*i:3*cache.nbTriangles+4*(i-cache.nbTriangles));
            if(!batch.reuseSupports)
            {
                PxU32 ids[4];
                if(triangle)
                {
                    const auto& tri=cache.triangles[i];
                    ids[0]=tri.p0;ids[1]=tri.p1;ids[2]=tri.p2;
                }
                else
                {
                    const auto& bend=cache.bends[i-cache.nbTriangles];
                    ids[0]=bend.opp0;ids[1]=bend.opp1;ids[2]=bend.edgeStart;ids[3]=bend.edgeEnd;
                }
                for(PxU32 s=0;s<row.supportCount;++s)mRowSupports[row.supportStart+s]={cache.blockStart+ids[s],1.f,PxVec3(0)};
            }
            mRows[batch.firstRow+i].header()=row;
            if(!batch.reuseMaterials)
            {
                const bool hasDamp=(batch.elasticViscosity>0 || batch.bendViscosity>0);
                AvbdNodalShellMaterial mat={cache.nodalRest+i,batch.mu,batch.lambda,batch.bending,
                    (!hasDamp && cache.membrane && triangle)?cache.membrane->response.begin()+3*i:NULL,batch.warm,
                    AvbdNodalVec3(0),AvbdNodalReal(0)};
                if(triangle && batch.elasticViscosity>0)
                {
                    const auto& tri=cache.triangles[i];
                    const auto& rest=cache.nodalRest[i];
                    const PxVec3 e0=cache.particles[tri.p1].pStart-cache.particles[tri.p0].pStart;
                    const PxVec3 f0=cache.particles[tri.p2].pStart-cache.particles[tri.p0].pStart;
                    const AvbdNodalVec3 ev(e0.x,e0.y,e0.z), fv(f0.x,f0.y,f0.z);
                    const AvbdNodalVec3 F0=ev*rest.shape[1].x+fv*rest.shape[2].x;
                    const AvbdNodalVec3 F1=ev*rest.shape[1].y+fv*rest.shape[2].y;
                    mat.startMetric=AvbdNodalVec3(F0.magnitudeSquared(),F1.magnitudeSquared(),F0.dot(F1));
                    mat.viscosity=batch.elasticViscosity;
                }
                else if(!triangle && batch.bendViscosity>0)
                {
                    const auto& bend=cache.bends[i-cache.nbTriangles];
                    const PxVec3 p0=cache.particles[bend.opp0].pStart, p1=cache.particles[bend.opp1].pStart;
                    const PxVec3 p2=cache.particles[bend.edgeStart].pStart, p3=cache.particles[bend.edgeEnd].pStart;
                    const AvbdNodalVec3 e0(p0.x-p2.x,p0.y-p2.y,p0.z-p2.z);
                    const AvbdNodalVec3 f0(p1.x-p2.x,p1.y-p2.y,p1.z-p2.z);
                    const AvbdNodalVec3 h0(p3.x-p2.x,p3.y-p2.y,p3.z-p2.z);
                    AvbdNodalVec3 n0=h0.cross(e0), n1=f0.cross(h0);
                    const AvbdNodalReal r0=n0.magnitude(), r1=n1.magnitude(), len=h0.magnitude();
                    if(r0>0 && r1>0 && len>0)
                    {
                        n0/=r0; n1/=r1;
                        const AvbdNodalVec3 ax=h0/len;
                        mat.startMetric=AvbdNodalVec3(n0.dot(n1), ax.dot(n0.cross(n1)), AvbdNodalReal(1));
                        mat.viscosity=batch.bendViscosity;
                    }
                }
                mNodalShellMaterials[first]=mat;
            }
        }
    }
}

void AvbdDynamicsContext::compileNodalVolumeRows()
{
    AvbdBodyIndex rigidIndex;
    bool indexed = false;
    for(auto& cache:mIslandSoftCache)if(cache.coupled && cache.liveStamp==mIslandSoftLiveStamp && cache.volume)
    {
        auto& volume=*cache.volume;const auto& core=volume.getCore();
        if(!(core.cpuElasticityDamping>=0) ||
            core.cpuMaterialModel!=PxDeformableVolumeMaterialModel::eNEO_HOOKEAN)
        {
            std::fprintf(stderr,"[AVBD_PARTICLE3] status=UNSUPPORTED reason=volume_np_or_material_uncompiled\n");
            PxAtomicExchange(&mLocalDomainFailed,1);return;
        }
        const auto* mesh=volume.getSimulationMesh();
        const auto* auxiliary=static_cast<const Gu::DeformableVolumeAuxData*>(volume.getAuxData());
        const AvbdNodalReal E=core.cpuYoungs,nu=core.cpuPoissons;
        if(!mesh || !auxiliary || !auxiliary->mGridModelTetraRestPoses ||
            cache.nbTets!=mesh->getNbTetrahedrons() || !(E>0 && nu>-1 && nu<.5f))
        {PxAtomicExchange(&mLocalDomainFailed,1);return;}
        if(cache.nodalRest && (cache.nodalRestMesh!=mesh || cache.nodalRestAux!=auxiliary ||
            (core.dirtyFlags&PxDeformableVolumeDataFlag::eREST_POSITION_INVMASS)))PX_FREE(cache.nodalRest);
        if(!cache.nodalRest)
        {
            cache.nodalRest=static_cast<AvbdNodalVolumeElement*>(PX_ALLOC(sizeof(AvbdNodalVolumeElement)*cache.nbTets,"AvbdNodalVolumeRest"));
            if(!cache.nodalRest){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            for(PxU32 t=0;t<cache.nbTets;++t)
            {
                const PxMat33& inverse=auxiliary->mGridModelTetraRestPoses[t];
                auto& rest=cache.nodalRest[t];
                for(PxU32 j=0;j<3;++j)rest.shape[j]=AvbdNodalVec3(inverse[0][j],inverse[1][j],inverse[2][j]);
                const AvbdNodalReal det=rest.shape[0].dot(rest.shape[1].cross(rest.shape[2]));
                if(!(det!=0 && PxIsFinite(det))){PxAtomicExchange(&mLocalDomainFailed,1);return;}
                rest.inverseDet=det;
                rest.volume=AvbdNodalReal(1)/(AvbdNodalReal(6)*PxAbs(det));
                if(!avbdReadTetIndices(*mesh,t,rest.nodes)){PxAtomicExchange(&mLocalDomainFailed,1);return;}
                for(PxU32 node:rest.nodes)if(node>=cache.nbParticles){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            }
            cache.nodalRestMesh=mesh;cache.nodalRestAux=auxiliary;
        }
        const AvbdNodalReal mu=E/(2*(1+nu)),lambda=E*nu/((1+nu)*(1-2*nu));
        for(PxU32 t=0;t<cache.nbTets;++t)
        {
            const PxU32* nodes=cache.nodalRest[t].nodes;
            AvbdRow row={};row.bodyA=row.bodyB=PX_MAX_U32;row.kernelId=eAVBD_ROW_KERNEL_NODAL_VOLUME;
            row.supportStart=mRowSupports.size();row.supportCount=4;
            for(PxU32 j=0;j<4;++j)
            {
                mRowSupports.pushBack({cache.blockStart+nodes[j],1.f,PxVec3(0)});
            }
            AvbdNodalVolumeMaterial material={cache.nodalRest+t,mu,lambda};
            const auto& shape=material.rest->shape;
            const auto startEdge=[&](PxU32 j)
            {
                const auto e=cache.particles[nodes[j]].pStart-cache.particles[nodes[0]].pStart;
                return AvbdNodalVec3(e.x,e.y,e.z);
            };
            const AvbdNodalVec3 edges[3]={startEdge(1),startEdge(2),startEdge(3)};
            material.minimumJ=avbdNodalVolumeLowerBound(edges[0].dot(edges[1].cross(edges[2]))*material.rest->inverseDet);
            if(core.cpuElasticityDamping>0)
            {
                AvbdNodalMat33 F(PxZero);
                for(PxU32 j=0;j<3;++j)
                    F+=avbdNodalOuter(edges[j],shape[j]);
                material.metricIndex=mNodalVolumeStartMetrics.size();
                material.viscosity=AvbdNodalReal(core.cpuElasticityDamping)/mDt;
                mNodalVolumeStartMetrics.pushBack(F.getTranspose()*F);
            }
            mNodalVolumeMaterials.pushBack(material);
            row.geometryIndex=mNodalVolumeMaterials.size();mRows.pushBack(row);
        }
        for(auto& point : volume.rigidAttachments)
        {
            if(!indexed) { rigidIndex.build(mBodies); indexed=true; }
            const PxU32 rigid=rigidIndex.find(point.body);
            if(rigid>=mBodies.size() || point.element >= (point.tetrahedron?cache.nbTets:cache.nbParticles))
            { PxAtomicExchange(&mLocalDomainFailed,1); return; }
            const auto& body=mBodies[rigid];
            const PxVec3 arm=point.body->getBody2Actor().transformInv(point.actorPoint);
            const PxU32 first=mRowSupports.size(), count=point.tetrahedron?4u:1u;
            PxReal particleMobility=0;
            for(PxU32 i=0;i<count;++i)
            {
                const PxReal w=point.weights[i];
                if(w==0) continue;
                const PxU32 id=point.tetrahedron?cache.nodalRest[point.element].nodes[i]:point.element;
                mRowSupports.pushBack({cache.blockStart+id,w,PxVec3(0)});
                particleMobility+=w*w*cache.particles[id].invMass;
            }
            mRowSupports.pushBack({rigid,-1,arm});
            mAttachmentRows.pushBack(mRows.size());
            for(PxU32 axis=0;axis<3;++axis)
            {
                AvbdRowBuilder row={};
                row.bodyA=rigid; row.bodyB=PX_MAX_U32; row.kernelId=eAVBD_ROW_KERNEL_ATTACHMENT;
                row.supportStart=first; row.supportCount=PxU16(mRowSupports.size()-first);
                auto& law=row.scalar();
                law.n=PxVec3(0); law.n[axis]=1;
                const PxReal mobility=particleMobility+avbdEndpointAxisResponse(body,law.n,arm);
                if(!(mobility>0)) { PxAtomicExchange(&mLocalDomainFailed,1); return; }
                law.rho=1/(mDt*mDt*mobility);
                law.lambda=-point.force[axis];
                law.reactionOutput=&point.force[axis];
                law.minLambda=-PX_MAX_REAL; law.maxLambda=PX_MAX_REAL;
                mRows.pushBack(row);
            }
        }
    }
    mNativeMaterialEnd=mRows.size();
}

namespace
{
PX_FORCE_INLINE PxU32 gatherVolumePositions(const AvbdIslandSoftCache& cache,PxU32 block,
    const AvbdNodalVolumeElement& tet,AvbdNodalVec3 (&x)[4])
{
    const PxU32 local=block-cache.blockStart;
    PxU32 corner=PX_MAX_U32;
    for(PxU32 s=0;s<4;++s)
    {
        const PxU32 node=tet.nodes[s];
        if(node==local)corner=s;
        const PxVec3& p=cache.particles[node].p;
        x[s]=AvbdNodalVec3(p.x,p.y,p.z);
    }
    PX_ASSERT(corner<4);
    return corner;
}
}

// The assembled polynomial already accounts for all volume work. During a
// single-node line search the remaining question is the signed tetrahedron volume.
PX_INLINE bool AvbdDynamicsContext::sampleNodalCandidate(PxU32 ri,PxU32 block,const PxVec3& candidate,
    AvbdNodalReal& energy,PxU32 peer,const PxVec3* peerCandidate,AvbdNodalTrialVertices* vertices,
    AvbdLocalTetScratch* tetScratch)
{
    const auto& row=mRows[ri].header();
    if(row.kernelId==eAVBD_ROW_KERNEL_NODAL_VOLUME)
    {
        const auto& material=mNodalVolumeMaterials[row.geometryIndex-1];
        const auto& cache=mIslandSoftCache[mBlocks[block].objectIndex];
        AvbdNodalVec3 x[4];
        const PxU32 corner=gatherVolumePositions(cache,block,*material.rest,x);
        x[corner]=AvbdNodalVec3(candidate.x,candidate.y,candidate.z);
        const auto J=(x[1]-x[0]).dot((x[2]-x[0]).cross(x[3]-x[0]))*material.rest->inverseDet;
        return PxIsFinite(J) && J>0 && J>=material.minimumJ;
    }
    const auto sample=sampleNodalRow(ri,block,&candidate,peer,peerCandidate,NULL,NULL,vertices,NULL,tetScratch);
    energy+=sample.energy;
    return sample.valid;
}

static PX_NOINLINE PxReal avbdComputeTetOpenRadius(const AvbdRowConstRef& contact,PxReal initialGap,PxReal weight,PxReal geometryRadius)
{
    const auto& law=contact.scalar();
    PxReal materialRadius=PX_MAX_REAL;
    if(law.rho>0.f)
    {
        const AvbdNodalReal threshold=(law.c.contactRadius>0.f?AvbdNodalReal(law.c.contactRadius):AvbdNodalReal(0))-AvbdNodalReal(law.lambda)/AvbdNodalReal(law.rho);
        const AvbdNodalReal scale=PxMax(AvbdNodalReal(1),PxAbs(AvbdNodalReal(initialGap))+PxAbs(AvbdNodalReal(law.c.contactRadius))+PxAbs(AvbdNodalReal(law.lambda)/AvbdNodalReal(law.rho)));
        const AvbdNodalReal guard=AvbdNodalReal(64)*AvbdNodalReal(std::numeric_limits<PxReal>::epsilon())*scale+AvbdNodalReal(64)*AvbdNodalReal(std::numeric_limits<PxReal>::min());
        const AvbdNodalReal slack=AvbdNodalReal(initialGap)-threshold-guard;
        if(slack>AvbdNodalReal(0))
        {
            const AvbdNodalReal nL1=PxAbs(AvbdNodalReal(law.n.x))+PxAbs(AvbdNodalReal(law.n.y))+PxAbs(AvbdNodalReal(law.n.z));
            const AvbdNodalReal rate=PxAbs(AvbdNodalReal(weight))*nL1*(AvbdNodalReal(1)+AvbdNodalReal(64)*AvbdNodalReal(std::numeric_limits<PxReal>::epsilon()));
            materialRadius=rate>AvbdNodalReal(0)?PxReal((slack/rate)*(AvbdNodalReal(1)-AvbdNodalReal(128)*AvbdNodalReal(std::numeric_limits<PxReal>::epsilon()))):PX_MAX_REAL;
        }
        else materialRadius=0.f;
    }
    const PxReal openRadius=PxMin(geometryRadius,materialRadius);
    return (PxIsFinite(openRadius) && openRadius>0.f)?openRadius:0.f;
}

// World-space contacts only. The dual, slip and opposite supports are
// fixed for a single node search. Geometry is still tested on each trial.
struct physx::Dy::AvbdShellContactTrial
{
    PxReal weight,initialGap,energy,limit;
    PxVec3 tangent;
};

static PX_FORCE_INLINE PxReal avbdTangentWork(const PxVec3& f,const PxVec3& ds,PxReal rho,PxReal limit)
{
    // Integral of the Coulomb disk projection at the frozen normal load.
    const PxReal a=f.magnitude(),b=(f+ds*rho).magnitude();
    const PxReal lo=PxMin(a,b),hi=PxMax(a,b);
    if(hi<=limit)return f.dot(ds)+.5f*rho*ds.magnitudeSquared();
    const PxReal lengthChange=(2*f.dot(ds)+rho*ds.magnitudeSquared())/(a+b);
    const PxReal mean=lo>=limit?limit:limit-.5f*(limit-lo)*(limit-lo)/(hi-lo);
    return mean*lengthChange;
}

AvbdNodalShellSampleT<AvbdNodalReal> AvbdDynamicsContext::sampleNodalRow(
    PxU32 ri,PxU32 block,const PxVec3* candidate,PxU32 peer,const PxVec3* peerCandidate,AvbdNodalWorkT<AvbdNodalReal>* work,
    AvbdNodalPlaneRange* plane,AvbdNodalTrialVertices* vertices,PxReal* rowOpenRadius,AvbdLocalTetScratch* tetScratch,
    AvbdShellContactTrial* sheet)
{
    const auto& row=mRows[ri].header();
    if(row.kernelId==eAVBD_ROW_KERNEL_ATTACHMENT)
    {
        const auto view=mRows[ri];
        const auto& law=view.scalar();
        PxReal c=avbdHeterogeneousRowC(view,mRowSupports,mBlocks,mBodies,contactGeometry());
        PxReal weight=0;
        for(PxU32 k=row.supportStart;k<row.supportStart+row.supportCount;++k)
        {
            const auto& s=mRowSupports[k];
            if(s.block==block) weight+=s.weight;
            if(peerCandidate && s.block==peer) c+=s.weight*law.n.dot(*peerCandidate-mBlocks[peer].particle->p);
        }
        if(candidate) c+=weight*law.n.dot(*candidate-mBlocks[block].particle->p);
        const AvbdNodalVec3 j=AvbdNodalVec3(law.n.x,law.n.y,law.n.z)*weight;
        AvbdNodalShellSampleT<AvbdNodalReal> result;
        result.valid=PxIsFinite(c);
        result.energy=c*(law.lambda+.5f*law.rho*c);
        result.gradient=j*(law.lambda+law.rho*c);
        result.metric=avbdNodalOuter(j,j)*law.rho;
        return result;
    }
    if(row.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
    {
        const auto contact=mRows[ri];AvbdNodalShellSampleT<AvbdNodalReal> result;
        const auto node=[&](PxU32 b){return b==block && candidate?*candidate:
            (b==peer && peerCandidate?*peerCandidate:mBlocks[b].particle->p);};
        PxU32 visits=0;
        auto& domain=mNodalContacts[row.geometryIndex-1];
        const bool separated=domain.projection==AvbdNodalContact::SeparatedTets;
        auto* tetTrial=vertices && separated?tetScratch:NULL;
        auto* motion=separated && mStep.localBudget && !mStep.incidencePrimal?&domain.motion:NULL;
        // A paired solve may publish both endpoints before the next single owner.
        if(motion && !vertices && work && !candidate)motion->sweep=0;
        if(tetTrial)
        {
            const PxU32 frozen=1-avbdNodalPairSide(domain,block);
            if(candidate)
            {
                const bool reuse=vertices->extent<tetTrial->geometryRadius;
                const bool haveMinimum=!motion || domain.hasOppositeMinimum;
                visits=reuse?0u:(haveMinimum?4u:8u);
                result.valid=reuse || avbdTetsSeparated(domain,[&](PxU32 s,PxU32 v){return vertices->read(domain,s,v,node);},
                    haveMinimum?frozen:2u,&tetTrial->oppositeMinimum,true);
            }
            else
            {
                const PxU32 sweep=mStep.iteration+1;
                if(motion && motion->sweep==sweep && motion->radius>0 &&
                    mPrimalChangedIteration[motion->block]==sweep)
                    motion->debit(mPrimalSteps[motion->block]);
                const bool reuse=motion && motion->sweep==sweep && motion->radius>0;
                if(reuse)
                {
                    tetTrial->geometryRadius=motion->radius;
                    result.valid=true;
                }
                else
                {
                    visits=8;
                    result.valid=avbdMeasureTetPair(domain,frozen,node,*vertices,*tetTrial,motion);
                }
                if(motion)
                {
                    domain.hasOppositeMinimum=!reuse;
                    motion->sweep=sweep;
                    motion->block=block;
                }
            }
        }
        else result.valid=avbdNodalContactPath(domain,node,mBodies,mStep.countNodalSolves?&visits:NULL);
        if(!result.valid && !candidate && mStep.countNodalSolves)
        {
            const auto& d=mNodalContacts[row.geometryIndex-1];const auto& f=*d.feature;
            std::fprintf(stderr,"[AVBD_NODAL_DOMAIN] row=%u sides=%u,%u self=%u features=%u,%u vertexMask=%u separation=%.9g offset=%.9g axis=%.7g,%.7g,%.7g\n",
                ri,d.first[0],d.first[1],unsigned(d.geometry->deformable[0]==d.geometry->deformable[1]),f.feature[0],f.feature[1],
                unsigned(f.vertexMask),double(f.separation),double(d.restDistance),double(f.normal.x),double(f.normal.y),double(f.normal.z));
        }
        if(mStep.countNodalSolves){PxAtomicIncrement(&mStep.localPrimalQueries);PxAtomicAdd(&mStep.localPrimalPointVisits,PxI64(visits));}
        if(!result.valid)
        {
            // A failed trial stays inadmissible. At the current iterate the
            // witness still defines a contact force for a recovery direction.
            if(candidate)return result;
            requestStepRecovery();
            if(mStep.config.strictStep)return result;
            result.valid=true;
        }
        PxReal weight=0,peerWeight=0;
        if(tetTrial && candidate)weight=tetTrial->weight;
        else for(PxU32 k=row.supportStart;k<row.supportStart+row.supportCount;++k)
        {
            const auto& support=mRowSupports[k];
            if(support.block==block)weight+=support.weight;
            if(peerCandidate && support.block==peer)peerWeight+=support.weight;
        }
        if(tetTrial && !candidate)tetTrial->weight=weight;
        if(plane && weight!=0)
        {
            const auto& c=mNodalContacts[row.geometryIndex-1];
            const PxU32 s=c.geometry->deformable[0]?0u:1u;
            const auto& shape=c.geometry->shapes[1-s];
            if((shape.kind==PxsContactShapeGeometry::ePLANE || shape.kind==PxsContactShapeGeometry::eBOX ||
                shape.kind==PxsContactShapeGeometry::eSPHERE) &&
                (c.feature->vertexMask&(1u<<s)))
            {
                const auto x=avbdNodalCollisionPoint(c,s,c.feature->feature[s],node);
                const auto clearance=c.restDistance+shape.radius+c.geometry->shapes[s].radius;
                if(shape.kind==PxsContactShapeGeometry::ePLANE)
                {
                    const auto n=s?-c.feature->normal:c.feature->normal;
                    plane->include(AvbdNodalVec3(n.x,n.y,n.z),s?-weight:weight,n.dot(x-shape.shapeToWorld.p)-clearance);
                }
                else if(shape.kind==PxsContactShapeGeometry::eSPHERE)
                {
                    const auto sph=c.first[1-s];
                    const PxVec3 center=sph==PX_MAX_U32?shape.shapeToWorld.p:
                        (mBodies[sph].p+mBodies[sph].q.rotate(shape.shapeToBody.p));
                    const PxVec3 delta=x-center;
                    const PxReal dist=delta.magnitude();
                    if(dist>1.e-6f)
                    {
                        const PxVec3 n=delta/dist;
                        plane->include(AvbdNodalVec3(n.x,n.y,n.z),s?-weight:weight,dist-clearance);
                    }
                }
                else if(shape.kind==PxsContactShapeGeometry::eBOX)
                {
                    const auto box=c.first[1-s];
                    const auto pose=box==PX_MAX_U32?shape.shapeToWorld:PxTransform(mBodies[box].p,mBodies[box].q)*shape.shapeToBody;
                    const auto local=pose.transformInv(x);
                    const PxU32 face=c.feature->feature[1-s],axis=face/2,u=(axis+1)%3,v=(axis+2)%3;
                    if(axis<3 && PxAbs(local[u])<=shape.halfExtents[u] && PxAbs(local[v])<=shape.halfExtents[v])
                    {
                        PxVec3 faceAxis(0);faceAxis[axis]=(face&1)?1.f:-1.f;
                        const auto n=pose.q.rotate(faceAxis);
                        plane->include(AvbdNodalVec3(n.x,n.y,n.z),s?-weight:weight,
                            local[axis]*faceAxis[axis]-shape.halfExtents[axis]-clearance);
                    }
                }
            }
        }
        // A zero-weight corner still participates in the finite geometry
        // certificate. Its constant potential cancels from this local trial.
        if(weight==0 && peerWeight==0 && separated)
        {
            if(rowOpenRadius && tetTrial)
                *rowOpenRadius=(PxIsFinite(tetTrial->geometryRadius) && tetTrial->geometryRadius>0.f)?tetTrial->geometryRadius:0.f;
            return result;
        }
        const auto frame=mNodalContacts[row.geometryIndex-1].rigidFrame;
        const bool carried=frame!=PX_MAX_U32;
        const auto relative=carried?avbdNodalContactSlip(contact,mRowSupports,mBlocks,mBodies,contactGeometry()):PxVec3(0);
        const auto currentSlip=[&](){return carried?relative:avbdNodalWitnessTravel(contact,mRowSupports,mBlocks,mBodies);};
        const PxReal initialGap=tetTrial && candidate?tetTrial->initialGap:carried?contact.scalar().C0+contact.scalar().n.dot(relative):
            avbdHeterogeneousRowC(contact,mRowSupports,mBlocks,mBodies,contactGeometry());
        if(tetTrial && !candidate)tetTrial->initialGap=initialGap;
        const PxVec3 delta=candidate?*candidate-mBlocks[block].particle->p:PxVec3(0);
        PxVec3 travel=delta*weight;
        if(peerCandidate)travel+=peerWeight*(*peerCandidate-mBlocks[peer].particle->p);
        const auto toWorld=[&](const PxVec3& axis){return carried?
            avbdNodalWorldAxis(mBodies[frame].qStart,mBodies[frame].q,axis):axis;};
        const auto normal=toWorld(contact.scalar().n);
        const PxReal gap=initialGap+normal.dot(travel);
        const auto potential=avbdNpContactPotential(contact,gap);result.energy=potential.energy;
        if(sheet)
        {
            sheet->weight=weight;sheet->initialGap=initialGap;sheet->energy=potential.energy;sheet->limit=0;
            if(weight==0 || (potential.gradient==0 && potential.curvature==0))return result;
        }
        if(rowOpenRadius && tetTrial && !carried && !candidate)
            *rowOpenRadius=avbdComputeTetOpenRadius(contact,initialGap,weight,tetTrial->geometryRadius);
        if(candidate && contact.scalar().c.mu>0)
        {
            // Freeze the normal load for this tangent trial. Integral of the
            // Coulomb disk projection: quadratic while sticking, linear on slip.
            const auto& law=contact.scalar();
            const PxReal limit=-law.c.mu*avbdNpContactPotential(contact,initialGap).gradient;
            if(limit>0 && law.c.rhoT0>0)
            {
                const PxVec3 slip=currentSlip();
                const PxVec3 t1=law.tangent1();
                const PxVec3 f(law.c.lambdaT0+law.c.rhoT0*(law.c.t0.dot(slip)+(1-AVBD_ALPHA)*law.c.tangentC0),
                    law.c.lambdaT1+law.c.rhoT1*(t1.dot(slip)+(1-AVBD_ALPHA)*law.c.tangentC1),0);
                const PxVec3 ds(toWorld(law.c.t0).dot(travel),toWorld(t1).dot(travel),0);
                result.energy+=avbdTangentWork(f,ds,law.c.rhoT0,limit);
            }
        }
        if(!candidate)
        {
            const auto n=normal*weight;const AvbdNodalVec3 j(n.x,n.y,n.z);
            result.gradient=j*potential.gradient;
            result.metric=AvbdNodalMat33(j*j.x,j*j.y,j*j.z)*potential.curvature;
            if(contact.scalar().c.mu>0 && potential.gradient<0)
            {
                const auto slip=currentSlip();
                const auto& law=contact.scalar();
                const PxVec3 lt1=law.tangent1();
                PxReal f0=law.c.lambdaT0+law.c.rhoT0*(law.c.t0.dot(slip)+(1-AVBD_ALPHA)*law.c.tangentC0);
                PxReal f1=law.c.lambdaT1+law.c.rhoT1*(lt1.dot(slip)+(1-AVBD_ALPHA)*law.c.tangentC1);
                if(sheet){sheet->tangent=PxVec3(f0,f1,0);sheet->limit=-law.c.mu*potential.gradient;}
                const PxReal scale=avbdProjectCoulomb(potential.gradient,law.c.mu,f0,f1);
                const auto t0=toWorld(law.c.t0)*weight,t1=toWorld(lt1)*weight;
                const AvbdNodalVec3 j0(t0.x,t0.y,t0.z),j1(t1.x,t1.y,t1.z);
                result.gradient+=j0*f0+j1*f1;
                if(mBlocks[block].particleKernel==eAVBD_PARTICLE_KERNEL_TET && scale<1.f && scale>0.f)
                {
                    const auto limit=AvbdNodalReal(-potential.gradient*law.c.mu);
                    result.metric+=avbdNodalSlidingMetric(j0,j1,AvbdNodalReal(f0),AvbdNodalReal(f1),
                        limit,AvbdNodalReal(scale),AvbdNodalReal(law.c.rhoT0));
                }
                else
                    result.metric+=avbdNodalOuter(j0,j0)*(scale*law.c.rhoT0)+
                        avbdNodalOuter(j1,j1)*(scale*law.c.rhoT1);
            }
        }
        return result;
    }
    AvbdNodalShellSampleT<AvbdNodalReal> result;
    if(row.kernelId==eAVBD_ROW_KERNEL_NODAL_VOLUME)
    {
        const auto& material=mNodalVolumeMaterials[row.geometryIndex-1];
        AvbdNodalVec3 x[4];
        const PxU32 corner=gatherVolumePositions(mIslandSoftCache[mBlocks[block].objectIndex],block,*material.rest,x);
        if(work)work->polynomial=true;
        AvbdNodalVolumeArgs args={material.rest,x,material.mu,material.lambda,
            corner,&result};
        if(material.metricIndex!=PX_MAX_U32)
        {
            args.startMetric=&mNodalVolumeStartMetrics[material.metricIndex];
            args.viscosity=material.viscosity;args.work=work;
        }
        mKernels.launch(AVBD_NODAL_VOLUME,&args);
        // Determinant is affine along this one-node path. The current state
        // was admitted; a strictly positive endpoint proves the entire segment.
        return result;
    }
    AvbdNodalVec3 x[4];PxU32 corner=PX_MAX_U32;
    for(PxU32 s=0;s<row.supportCount;++s)
    {
        const PxU32 b=mRowSupports[row.supportStart+s].block;
        if(b==block)corner=s;
        const PxVec3 p=(b==block && candidate)?*candidate:mBlocks[b].particle->p;
        x[s]=AvbdNodalVec3(p.x,p.y,p.z);
    }
    const auto& material=mNodalShellMaterials[row.geometryIndex-1];
    if(candidate && corner<3 && material.rest->kind==AvbdNodalShellRest::Membrane)
    {
        const auto endNormal=(x[1]-x[0]).cross(x[2]-x[0]);
        const PxVec3 old=mBlocks[block].particle->p;x[corner]=AvbdNodalVec3(old.x,old.y,old.z);
        result.valid=avbdNodalTrianglePath((x[1]-x[0]).cross(x[2]-x[0]),endNormal);
        return result;
    }
    AvbdNodalShellArgs args={material.rest,x,material.mu,material.lambda,material.bending,
        candidate?PX_MAX_U32:corner,&result,NULL,work,
        material.viscosity>0?&material.startMetric:NULL,material.viscosity};
    mKernels.launch(AVBD_NODAL_SHELL,&args);
    return result;
}

PX_INLINE bool AvbdDynamicsContext::isNodalHinge(PxU32 ri) const
{
    const auto& row=mRows[ri].header();
    return row.kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL &&
        mNodalShellMaterials[row.geometryIndex-1].rest->kind==AvbdNodalShellRest::Hinge;
}

PxU32 AvbdDynamicsContext::gatherNodalMembranes(PxU32 block,PxU32 begin,PxU32 end,AvbdMembraneBatchArgs& args)
{
    args.count=0;
    for(PxU32 j=begin;j<end && args.count<AvbdMembraneBatchArgs::Width;++j)
    {
        const auto& row=mRows[mRowProgram.blockRows[j]].header();
        if(row.kernelId!=eAVBD_ROW_KERNEL_NODAL_SHELL || isNodalHinge(mRowProgram.blockRows[j]))break;
        const auto& material=mNodalShellMaterials[row.geometryIndex-1];
        const PxU32 lane=args.count++;
        args.rest[lane]=material.rest;args.mu[lane]=material.mu;args.lambda[lane]=material.lambda;
        args.corner[lane]=PX_MAX_U32;
        for(PxU32 s=0;s<3;++s)
        {
            const PxU32 b=mRowSupports[row.supportStart+s].block;
            const PxVec3& p=mBlocks[b].particle->p;
            args.positions[lane][s]=AvbdNodalVec3(p.x,p.y,p.z);
            if(b==block)args.corner[lane]=s;
        }
    }
    return args.count;
}

PxU32 AvbdDynamicsContext::gatherNodalHinges(PxU32 block,PxU32 begin,PxU32 end,
    const PxVec3* candidate,AvbdHingeBatchArgs& args)
{
    args.count=0;
    for(PxU32 j=begin;j<end && args.count<AvbdHingeBatchArgs::Width;++j)
    {
        const PxU32 ri=mRowProgram.blockRows[j];
        if(!isNodalHinge(ri))break;
        const auto& row=mRows[ri].header();
        const auto& material=mNodalShellMaterials[row.geometryIndex-1];
        const PxU32 lane=args.count++;
        args.rest[lane]=material.rest;args.bending[lane]=material.bending;
        args.corner[lane]=PX_MAX_U32;
        for(PxU32 s=0;s<4;++s)
        {
            const PxU32 b=mRowSupports[row.supportStart+s].block;
            const PxVec3& p=b==block && candidate?*candidate:mBlocks[b].particle->p;
            args.positions[lane][s]=AvbdNodalVec3(p.x,p.y,p.z);
            if(b==block && !candidate)args.corner[lane]=s;
        }
    }
    return args.count;
}

PxU32 AvbdDynamicsContext::gatherNodalMembranes8(PxU32 block,PxU32 begin,PxU32 end,AvbdMembraneBatch8Args& args)
{
    args.count=0;
    for(PxU32 j=begin;j<end && args.count<AvbdMembraneBatch8Args::Width;++j)
    {
        const auto& row=mRows[mRowProgram.blockRows[j]].header();
        if(row.kernelId!=eAVBD_ROW_KERNEL_NODAL_SHELL)break;
        const auto& material=mNodalShellMaterials[row.geometryIndex-1];
        if(material.rest->kind==AvbdNodalShellRest::Hinge || material.viscosity>0)break;
        const PxU32 lane=args.count++;
        args.rest[lane]=material.rest;args.mu[lane]=PxReal(material.mu);args.lambda[lane]=PxReal(material.lambda);
        args.corner[lane]=PX_MAX_U32;
        for(PxU32 s=0;s<3;++s)
        {
            const PxU32 b=mRowSupports[row.supportStart+s].block;
            const PxVec3& p=mBlocks[b].particle->p;
            args.px[s][lane]=p.x;args.py[s][lane]=p.y;args.pz[s][lane]=p.z;
            if(b==block)args.corner[lane]=s;
        }
    }
    if(args.count && args.count<AvbdMembraneBatch8Args::Width)
    {
        for(PxU32 lane=args.count;lane<AvbdMembraneBatch8Args::Width;++lane)
        {
            args.rest[lane]=args.rest[0];args.mu[lane]=args.mu[0];args.lambda[lane]=args.lambda[0];
            args.corner[lane]=args.corner[0];
            for(PxU32 s=0;s<3;++s)
            {
                args.px[s][lane]=args.px[s][0];args.py[s][lane]=args.py[s][0];args.pz[s][lane]=args.pz[s][0];
            }
        }
    }
    return args.count;
}

PxU32 AvbdDynamicsContext::gatherNodalHinges8(PxU32 block,PxU32 begin,PxU32 end,
    const PxVec3* candidate,AvbdHingeBatch8Args& args)
{
    args.count=0;
    args.energyOnly=candidate!=NULL;
    for(PxU32 j=begin;j<end && args.count<AvbdHingeBatch8Args::Width;++j)
    {
        const auto& row=mRows[mRowProgram.blockRows[j]].header();
        if(row.kernelId!=eAVBD_ROW_KERNEL_NODAL_SHELL)break;
        const auto& material=mNodalShellMaterials[row.geometryIndex-1];
        if(material.rest->kind!=AvbdNodalShellRest::Hinge || material.viscosity>0)break;
        const PxU32 lane=args.count++;
        args.rest[lane]=material.rest;args.bending[lane]=PxReal(material.bending);
        args.corner[lane]=PX_MAX_U32;
        for(PxU32 s=0;s<4;++s)
        {
            const PxU32 b=mRowSupports[row.supportStart+s].block;
            const PxVec3& p=(b==block && candidate)?*candidate:mBlocks[b].particle->p;
            args.px[s][lane]=p.x;args.py[s][lane]=p.y;args.pz[s][lane]=p.z;
            if(b==block && !candidate)args.corner[lane]=s;
        }
    }
    if(args.count && args.count<AvbdHingeBatch8Args::Width)
    {
        for(PxU32 lane=args.count;lane<AvbdHingeBatch8Args::Width;++lane)
        {
            args.rest[lane]=args.rest[0];args.bending[lane]=args.bending[0];args.corner[lane]=args.corner[0];
            for(PxU32 s=0;s<4;++s)
            {
                args.px[s][lane]=args.px[s][0];args.py[s][lane]=args.py[s][0];args.pz[s][lane]=args.pz[s][0];
            }
        }
    }
    return args.count;
}

PxU32 AvbdDynamicsContext::gatherNodalVolumes8(PxU32 block,PxU32 begin,PxU32 end,AvbdVolumeBatch8Args& args)
{
    args.count=0;
    args.hasViscosity=false;
    const auto& cache=mIslandSoftCache[mBlocks[block].objectIndex];
    const PxU32 local=block-cache.blockStart;
    for(PxU32 j=begin;j<end && args.count<AvbdVolumeBatch8Args::Width;++j)
    {
        const auto& row=mRows[mRowProgram.blockRows[j]].header();
        if(row.kernelId!=eAVBD_ROW_KERNEL_NODAL_VOLUME)break;
        const auto& material=mNodalVolumeMaterials[row.geometryIndex-1];
        const PxU32 lane=args.count++;
        args.rest[lane]=material.rest;
        args.mu[lane]=PxReal(material.mu);
        args.lambda[lane]=PxReal(material.lambda);
        if(material.metricIndex!=PX_MAX_U32)
        {
            args.startMetric[lane]=&mNodalVolumeStartMetrics[material.metricIndex];
            args.viscosity[lane]=PxReal(material.viscosity);
            args.hasViscosity=true;
        }
        else
        {
            args.startMetric[lane]=NULL;
            args.viscosity[lane]=0.0f;
        }
        args.corner[lane]=PX_MAX_U32;
        const PxU32* nodes=material.rest->nodes;
        for(PxU32 s=0;s<4;++s)
        {
            const PxU32 node=nodes[s];
            if(node==local)args.corner[lane]=s;
            const PxVec3& p=cache.particles[node].p;
            args.px[s][lane]=p.x;args.py[s][lane]=p.y;args.pz[s][lane]=p.z;
        }
    }
    if(args.count && args.count<AvbdVolumeBatch8Args::Width)
    {
        for(PxU32 lane=args.count;lane<AvbdVolumeBatch8Args::Width;++lane)
        {
            args.rest[lane]=args.rest[0];
            args.startMetric[lane]=NULL;
            args.mu[lane]=args.mu[0];
            args.lambda[lane]=args.lambda[0];
            args.viscosity[lane]=0.0f;
            args.corner[lane]=args.corner[0];
            for(PxU32 s=0;s<4;++s)
            {
                args.px[s][lane]=args.px[s][0];args.py[s][lane]=args.py[s][0];args.pz[s][lane]=args.pz[s][0];
            }
        }
    }
    return args.count;
}

// Stack storage for the regular part of one node star. No positions
// survive an accepted update. Extra rows keep the generic traversal.
struct physx::Dy::AvbdShellTrial
{
    AvbdMembraneBatch8Args faces;
    AvbdHingeBatch8Args hinges[2];
    AvbdNodalReal hingeEnergy[2];
    AvbdShellContactTrial contacts[16];
    PxU32 end,nbHinges=0,nbContacts=0;
    explicit AvbdShellTrial(PxU32 begin):end(begin) { faces.count=0; }

    PxU32 check(KernelTable& kernels,PxU32 begin,const PxVec3& candidate,AvbdNodalReal& energy)
    {
        const AvbdNodalVec3 p(candidate.x,candidate.y,candidate.z);
        for(PxU32 i=0;i<faces.count;++i)
        {
            AvbdNodalVec3 x[3];
            for(PxU32 v=0;v<3;++v)x[v]=AvbdNodalVec3(faces.px[v][i],faces.py[v][i],faces.pz[v][i]);
            const auto normal=(x[1]-x[0]).cross(x[2]-x[0]);
            if(faces.corner[i]>=3)return begin+i;
            x[faces.corner[i]]=p;
            if(!avbdNodalTrianglePath(normal,(x[1]-x[0]).cross(x[2]-x[0])))return begin+i;
        }
        PxU32 j=begin+faces.count;
        for(PxU32 i=0;i<nbHinges;++i)
        {
            auto& args=hinges[i];
            if(!avbdSetHingeTrial(args,candidate))return j;
            kernels.launch(AVBD_NODAL_HINGE_BATCH8,&args);
            if(!args.output.valid)return j;
            energy+=args.output.energy-hingeEnergy[i];
            j+=args.count;
        }
        return j;
    }
};

PxU32 AvbdDynamicsContext::firstInvalidNodalRow(PxU32 block,PxU32 begin,PxU32 end,
    const PxVec3& candidate,AvbdNodalReal& energy,const AvbdNodalAssembly* splitLeaves,PxU32 splitCount,const AvbdNodalOpenChunks* chunks,
    AvbdShellTrial* shell)
{
    if(shell)
    {
        const PxU32 j=shell->check(mKernels,begin,candidate,energy);
        if(j!=shell->end || j==end)return j;
        begin=j;
        const PxVec3 delta=candidate-mBlocks[block].particle->p;
        const auto node=[&](PxU32 b){return b==block?candidate:mBlocks[b].particle->p;};
        for(PxU32 i=0;i<shell->nbContacts;++i,++begin)
        {
            const auto contact=mRows[mRowProgram.blockRows[begin]];
            const auto& domain=mNodalContacts[contact.header().geometryIndex-1];
            PxU32 visits=0;
            const bool valid=avbdNodalContactPath(domain,node,mBodies,mStep.countNodalSolves?&visits:NULL);
            if(mStep.countNodalSolves){PxAtomicIncrement(&mStep.localPrimalQueries);PxAtomicAdd(&mStep.localPrimalPointVisits,PxI64(visits));}
            if(!valid)return begin;
            const auto& saved=shell->contacts[i];
            if(saved.weight==0)continue;
            const auto& law=contact.scalar();
            const PxVec3 travel=delta*saved.weight;
            const PxReal gap=saved.initialGap+law.n.dot(travel);
            AvbdNodalReal work=avbdNpContactPotential(contact,gap).energy-saved.energy;
            if(saved.limit>0 && law.c.rhoT0>0)
            {
                const PxVec3 ds(law.c.t0.dot(travel),law.tangent1().dot(travel),0);
                work+=avbdTangentWork(saved.tangent,ds,law.c.rhoT0,saved.limit);
            }
            energy+=work;
        }
        if(begin==end)return end;
    }
    AvbdNodalTrialVertices vertices;
    const PxVec3 oldPos=mBlocks[block].particle->p;
    vertices.extent=(candidate-oldPos).abs().maxElement();
    const auto checkShellRow=[&](PxU32& j,const auto& hdr)
    {
        if(mNodalShellMaterials[hdr.geometryIndex-1].rest->kind==AvbdNodalShellRest::Hinge &&
           mNodalShellMaterials[hdr.geometryIndex-1].viscosity==0)
        {
            AvbdHingeBatch8Args args;
            gatherNodalHinges8(block,j,end,&candidate,args);
            mKernels.launch(AVBD_NODAL_HINGE_BATCH8,&args);
            if(!args.output.valid)return false;
            energy+=args.output.energy;
            j+=args.count;
            return true;
        }
        if(hdr.supportCount==3u)
        {
            AvbdNodalVec3 x[3];
            PxU32 corner=PX_MAX_U32;
            for(PxU32 s=0;s<3u;++s)
            {
                const PxU32 b=mRowSupports[hdr.supportStart+s].block;
                if(b==block){corner=s;x[s]=AvbdNodalVec3(candidate.x,candidate.y,candidate.z);}
                else{const PxVec3& p=mBlocks[b].particle->p;x[s]=AvbdNodalVec3(p.x,p.y,p.z);}
            }
            if(corner<3u)
            {
                const auto endNormal=(x[1]-x[0]).cross(x[2]-x[0]);
                x[corner]=AvbdNodalVec3(oldPos.x,oldPos.y,oldPos.z);
                if(!avbdNodalTrianglePath((x[1]-x[0]).cross(x[2]-x[0]),endNormal))return false;
                ++j;
                return true;
            }
        }
        if(!sampleNodalCandidate(mRowProgram.blockRows[j],block,candidate,energy,PX_MAX_U32,NULL,&vertices,NULL))return false;
        ++j;
        return true;
    };
    const bool hasTetScratch=!mLocalTetScratch.empty();
    if(!splitLeaves && !chunks && !hasTetScratch)
    {
        for(PxU32 j=begin;j<end;)
        {
            const PxU32 ri=mRowProgram.blockRows[j];
            const auto& hdr=mRows[ri].header();
            if(hdr.kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL)
            {
                if(!checkShellRow(j,hdr))return j;
            }
            else
            {
                if(!sampleNodalCandidate(ri,block,candidate,energy,PX_MAX_U32,NULL,&vertices,NULL))return j;
                ++j;
            }
        }
        return end;
    }
    for(PxU32 j=begin;j<end;)
    {
        if(splitLeaves || chunks)
        {
            const PxU32 local=j-begin;
            if(splitLeaves)
            {
                const PxU32 l=local/AvbdColorTasks::LeafRows,bit=local%AvbdColorTasks::LeafRows;
                if(l<splitCount && vertices.extent<splitLeaves[l].leafOpenRadius)
                {
                    if(bit==0)
                    {
                        const PxU32 len=PxMin(PxU32(AvbdColorTasks::LeafRows),end-j);
                        const PxU32 fullMask=(PxU32(1)<<len)-1u;
                        if(splitLeaves[l].leafOpenMask==fullMask){j+=len;continue;}
                    }
                    if(splitLeaves[l].leafOpenMask&(1u<<bit)){++j;continue;}
                }
            }
            else
            {
                const PxU32 c=local>>5,bit=local&31u;
                if(c<8u && (chunks->anyMask&(1u<<c)) && vertices.extent<chunks->radius[c])
                {
                    if(bit==0)
                    {
                        const PxU32 len=PxMin(32u,end-j);
                        const PxU32 fullMask=len==32u?~PxU32(0):((PxU32(1)<<len)-1u);
                        if(chunks->mask[c]==fullMask){j+=len;continue;}
                    }
                    if(chunks->mask[c]&(1u<<bit)){++j;continue;}
                }
            }
        }
        const PxU32 ri=mRowProgram.blockRows[j];
        const auto& hdr=mRows[ri].header();
        if(hdr.kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL)
        {
            if(!checkShellRow(j,hdr))return j;
        }
        else
        {
            AvbdLocalTetScratch* tet=(hasTetScratch && j<mLocalTetScratch.size())?&mLocalTetScratch[j]:NULL;
            if(!sampleNodalCandidate(ri,block,candidate,energy,PX_MAX_U32,NULL,&vertices,tet))return j;
            ++j;
        }
    }
    return end;
}

void AvbdDynamicsContext::assembleNodalRows(PxU32 block,PxU32 begin,PxU32 end,AvbdNodalAssembly& out,AvbdNodalOpenChunks* chunks,
    AvbdShellTrial* shell)
{
    AvbdNodalTrialVertices vertices;
    vertices.active=block;
    // Seed the positive mass matrix and its residual once, including on an
    // empty star. Every other leaf contains only its own row contributions.
    if(begin==mRowProgram.blockOffsets[block])
    {
        const auto& p=*mBlocks[block].particle;const PxVec3 dx=p.p-p.pHat;
        const auto inertia=AvbdNodalReal(p.mass)/(AvbdNodalReal(mDt)*mDt);
        out.gradient=out.polynomialGradient=AvbdNodalVec3(dx.x,dx.y,dx.z)*inertia;
        out.metric=out.polynomialMetric=AvbdNodalMat33(PxIdentity)*inertia;
    }
    // A previously stalled node can still recover along a supporting face.
    const bool stalled=mPrimalChangedIteration[block]<mStep.iteration;
    const bool hasTetScratch=!mLocalTetScratch.empty();
    for(PxU32 j=begin;j<end;++j)
    {
        const PxU32 ri=mRowProgram.blockRows[j];
        if(mRows[ri].header().kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL &&
           mNodalShellMaterials[mRows[ri].header().geometryIndex-1].viscosity==0)
        {
            if(isNodalHinge(ri))
            {
                AvbdHingeBatch8Args scratch;
                const bool keep=shell && j==shell->end && shell->nbHinges<PX_ARRAY_SIZE(shell->hinges);
                auto& args=keep?shell->hinges[shell->nbHinges]:scratch;
                gatherNodalHinges8(block,j,end,NULL,args);
                if(keep){++shell->nbHinges;shell->end+=args.count;}
                mKernels.launch(AVBD_NODAL_HINGE_BATCH8,&args);
                const auto& sample=args.output;
                if(!sample.valid){PxAtomicExchange(&mLocalDomainFailed,1);return;}
                out.gradient+=sample.gradient;out.metric+=sample.metric;
                // Compute changes per cached term before reduction. Subtracting
                // two large totals can hide a small descent near equilibrium.
                if(keep)shell->hingeEnergy[shell->nbHinges-1]=sample.energy;
                else out.nonlinearEnergy+=sample.energy;
                j+=args.count-1;
                continue;
            }
            AvbdMembraneBatch8Args scratch;
            const bool keep=shell && j==begin;
            auto& args=keep?shell->faces:scratch;
            gatherNodalMembranes8(block,j,end,args);
            if(keep)shell->end+=args.count;
            mKernels.launch(AVBD_MEMBRANE_BATCH8,&args);
            const auto& sample=args.output;
            if(!sample.valid){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            out.gradient+=sample.gradient;out.metric+=sample.metric;
            out.polynomialGradient+=sample.gradient;out.polynomialMetric+=sample.polynomialMetric;
            out.cubic+=sample.cubic;out.quartic+=sample.quartic;
            j+=args.count-1;
            continue;
        }
        if(mRows[ri].header().kernelId==eAVBD_ROW_KERNEL_NODAL_VOLUME)
        {
            AvbdVolumeBatch8Args args;
            gatherNodalVolumes8(block,j,end,args);
            mKernels.launch(AVBD_NODAL_VOLUME_BATCH8,&args);
            const auto& sample=args.output;
            if(!sample.valid){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            out.gradient+=sample.gradient;out.metric+=sample.metric;
            out.polynomialGradient+=sample.gradient;out.polynomialMetric+=sample.polynomialMetric;
            out.cubic+=sample.cubic;out.quartic+=sample.quartic;
            j+=args.count-1;
            continue;
        }
        if(!avbdIsNodalMaterial(mRows[ri].header().kernelId) && mRows[ri].header().kernelId!=eAVBD_ROW_KERNEL_NODAL_CONTACT &&
           mRows[ri].header().kernelId!=eAVBD_ROW_KERNEL_ATTACHMENT)
        {PxAtomicExchange(&mLocalDomainFailed,1);return;}
        AvbdNodalWorkT<AvbdNodalReal> work;
        PxReal rowOpenRadius=0.f;
        AvbdShellContactTrial* saved=NULL;
        if(shell && j==shell->end+shell->nbContacts && shell->nbContacts<PX_ARRAY_SIZE(shell->contacts) &&
            mRows[ri].header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
        {
            const auto& c=mNodalContacts[mRows[ri].header().geometryIndex-1];
            if(c.rigidFrame==PX_MAX_U32 && c.projection!=AvbdNodalContact::SeparatedTets)
                saved=&shell->contacts[shell->nbContacts++];
        }
        const auto sample=hasTetScratch
            ? sampleNodalRow(ri,block,NULL,PX_MAX_U32,NULL,&work,stalled?&out.plane:NULL,&vertices,&rowOpenRadius,j<mLocalTetScratch.size()?&mLocalTetScratch[j]:NULL)
            : sampleNodalRow(ri,block,NULL,PX_MAX_U32,NULL,&work,stalled?&out.plane:NULL,&vertices,NULL,NULL,saved);
        if(!sample.valid){PxAtomicExchange(&mLocalDomainFailed,1);return;}
        if(hasTetScratch && rowOpenRadius>=1.e-4f)
        {
            const PxU32 local=j-begin;
            if(chunks)chunks->mark(local,rowOpenRadius);
            else if(local<32u){out.leafOpenMask|=(1u<<local);out.leafOpenRadius=PxMin(out.leafOpenRadius,rowOpenRadius);}
        }
        out.gradient+=sample.gradient;out.metric+=sample.metric;
        if(work.polynomial)
        {
            out.polynomialGradient+=sample.gradient;
            out.polynomialMetric+=sample.metric+AvbdNodalMat33(PxIdentity)*work.geometric;
            out.metric+=AvbdNodalMat33(PxIdentity)*PxMax(AvbdNodalReal(0),work.geometric);
            out.cubic+=work.cubic;out.quartic+=work.quartic;
        }
        else if(!saved)out.nonlinearEnergy+=sample.energy;
    }
}

void AvbdDynamicsContext::solveLocalParticleBlock(PxU32 block)
{
    if(!(mBlocks[block].particle->invMass>0))return;
    AvbdNodalAssembly rows;
    const PxU32 begin=mRowProgram.blockOffsets[block],end=mRowProgram.blockOffsets[block+1];
    if(mLocalTetScratch.empty() && mBlocks[block].particleKernel==eAVBD_PARTICLE_KERNEL_TRIANGLE)
    {
        AvbdShellTrial shell(begin);
        assembleNodalRows(block,begin,end,rows,NULL,&shell);
        if(!mLocalDomainFailed)finishNodalAssembly(block,rows,NULL,0,NULL,&shell);
        return;
    }
    AvbdNodalOpenChunks chunks;
    assembleNodalRows(block,begin,end,rows,&chunks);
    if(!mLocalDomainFailed)finishNodalAssembly(block,rows,NULL,0,chunks.anyMask?&chunks:NULL);
}

void AvbdDynamicsContext::finishNodalAssembly(PxU32 block,const AvbdNodalAssembly& rows,const AvbdNodalAssembly* splitLeaves,PxU32 splitCount,const AvbdNodalOpenChunks* chunks,
    AvbdShellTrial* shell)
{
    auto& particle=*mBlocks[block].particle;
    const PxVec3 initial=particle.p;
    AvbdNodalVec3 step(0);
    AvbdNodalSolveArgs args={&rows.metric,&rows.gradient,&step};
    args.range=&rows.plane;
    mKernels.launch(AVBD_NODAL_SOLVE3,&args);
    if(mStep.countNodalSolves)PxAtomicIncrement(&mStep.nodalSolves);
    if(!args.solved){PxAtomicExchange(&mLocalDomainFailed,1);return;}
    if(!(rows.gradient.dot(step)<0))return;
    const PxU32 begin=mRowProgram.blockOffsets[block],end=mRowProgram.blockOffsets[block+1];
    // All terms fit in a single tile. Keep the direction and line search in
    // registers. Only oversized stars need resumable candidate storage.
    AvbdNodalVec3 activePlanes[2];
    PxU32 activeCount=0,projAttempts=0;
    AvbdNodalReal L[3][3]={};
    AvbdNodalVec3 freeStep(0);
    bool factored=false;
    AvbdNodalReal fraction=1;
    for(PxU32 search=0;search<AvbdLocalWork::SearchLimit;++search,fraction*=AvbdNodalReal(.5))
    {
        const PxVec3 candidate=initial+PxVec3(PxReal(step.x*fraction),PxReal(step.y*fraction),PxReal(step.z*fraction));
        if(candidate==initial)return;
        const auto delta=candidate-initial;
        AvbdNodalReal energy=0;
        const PxU32 failed=firstInvalidNodalRow(block,begin,end,candidate,energy,splitLeaves,splitCount,chunks,shell);
        const bool valid=failed==end;
        if(!valid)
        {
            AvbdNodalTrial trial;
            trial.original=initial;trial.direction=step;trial.fraction=fraction;
            AvbdNodalEnergy proof;
            evaluateRejectedNodalRow(block,failed,trial,search,proof);
            // If a tight nodal contact blocks even a quarter of the step,
            // project the Newton direction onto the active contact plane(s)
            // in the assembled SPD metric so tangential relaxation proceeds
            // within the same fixed iteration without altering the objective.
            const PxU32 failedRow=mRowProgram.blockRows[failed];
            if(proof.excluded>=2u && projAttempts<2u &&
                mRows[failedRow].header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
            {
                const auto& h=mRows[failedRow].header();
                const auto& d=mNodalContacts[h.geometryIndex-1];
                const PxU32 side=(d.geometry->deformable[0] && d.geometry->deformable[1])
                    ? avbdNodalPairSide(d,block) : (d.geometry->deformable[0]?0u:1u);
                const PxVec3 nW=d.rigidFrame!=PX_MAX_U32
                    ? avbdNodalWorldAxis(mBodies[d.rigidFrame].qStart,mBodies[d.rigidFrame].q,mRows[failedRow].scalar().n)
                    : mRows[failedRow].scalar().n;
                PxReal wSum=0.f;
                for(PxU32 k=h.supportStart;k<h.supportStart+h.supportCount;++k)
                    if(mRowSupports[k].block==block)wSum+=mRowSupports[k].weight;
                PxVec3 nDir=wSum!=0.f ? (wSum>0.f?nW:-nW) : (side==0u?nW:-nW);
                const bool softSoft=d.geometry->deformable[0] && d.geometry->deformable[1];
                const bool stalled=mPrimalChangedIteration[block]<mStep.iteration;
                const bool allowProj=(stalled || proof.excluded>=8u ||
                    (!softSoft && (d.rigidFrame!=PX_MAX_U32 || mBlocks[block].particleKernel==eAVBD_PARTICLE_KERNEL_TET)));
                const PxReal nLen=allowProj ? nDir.magnitude() : 0.f;
                if(nLen>1.e-6f)
                {
                    const AvbdNodalVec3 nAdm(nDir.x/nLen,nDir.y/nLen,nDir.z/nLen);
                    bool independent=nAdm.dot(step)<AvbdNodalReal(0);
                    for(PxU32 a=0;a<activeCount && independent;++a)
                        if(PxAbs(activePlanes[a].dot(nAdm))>AvbdNodalReal(.999))independent=false;
                    if(independent)
                    {
                        if(!factored)
                        {
                            factored=avbdFactorNodal3(rows.metric,L) &&
                                avbdSolveFactoredNodal3(L,rows.gradient,freeStep);
                            if(factored && rows.plane.parallel && !rows.plane.axis.isZero())
                            {
                                const AvbdNodalReal z=rows.plane.axis.dot(freeStep);
                                if(z<rows.plane.low)activePlanes[activeCount++]=rows.plane.axis;
                                else if(z>rows.plane.high)activePlanes[activeCount++]=-rows.plane.axis;
                            }
                        }
                        if(factored && activeCount<2u)
                        {
                            activePlanes[activeCount++]=nAdm;
                            AvbdNodalVec3 r[2],projStep=freeStep;
                            bool ok=true;
                            for(PxU32 a=0;a<activeCount && ok;++a)
                                ok=avbdSolveFactoredNodal3(L,-activePlanes[a],r[a]);
                            if(ok)
                            {
                                const AvbdNodalReal epsOut=AvbdNodalReal(16)*AvbdNodalReal(PX_EPS_F32)*
                                    (AvbdNodalReal(initial.abs().maxElement())+AvbdNodalReal(freeStep.abs().maxElement())+AvbdNodalReal(1));
                                auto solveActive=[&](AvbdNodalReal bias,AvbdNodalVec3& outStep)
                                {
                                    if(activeCount==1u)
                                    {
                                        const AvbdNodalReal s00=activePlanes[0].dot(r[0]);
                                        if(!(s00>AvbdNodalReal(0)))return false;
                                        const AvbdNodalReal mu0=(bias-activePlanes[0].dot(freeStep))/s00;
                                        if(!(mu0>AvbdNodalReal(0)))return false;
                                        outStep=freeStep+r[0]*mu0;
                                        return outStep.isFinite() && rows.gradient.dot(outStep)<AvbdNodalReal(0);
                                    }
                                    const AvbdNodalReal s00=activePlanes[0].dot(r[0]);
                                    const AvbdNodalReal s01=activePlanes[0].dot(r[1]);
                                    const AvbdNodalReal s11=activePlanes[1].dot(r[1]);
                                    const AvbdNodalReal det=s00*s11-s01*s01;
                                    const AvbdNodalReal b0=bias-activePlanes[0].dot(freeStep);
                                    const AvbdNodalReal b1=bias-activePlanes[1].dot(freeStep);
                                    if(det>AvbdNodalReal(1.e-10)*s00*s11)
                                    {
                                        const AvbdNodalReal mu0=(s11*b0-s01*b1)/det;
                                        const AvbdNodalReal mu1=(-s01*b0+s00*b1)/det;
                                        if(mu0>=AvbdNodalReal(0) && mu1>=AvbdNodalReal(0))
                                        {
                                            outStep=freeStep+r[0]*mu0+r[1]*mu1;
                                            return outStep.isFinite() && rows.gradient.dot(outStep)<AvbdNodalReal(0);
                                        }
                                        if(mu1>AvbdNodalReal(0) && s11>AvbdNodalReal(0))
                                        {
                                            activePlanes[0]=activePlanes[1];r[0]=r[1];activeCount=1u;
                                            outStep=freeStep+r[0]*(b1/s11);
                                            return outStep.isFinite() && rows.gradient.dot(outStep)<AvbdNodalReal(0);
                                        }
                                    }
                                    return false;
                                };
                                const AvbdNodalReal minDescent=rows.gradient.dot(step)*(fraction/AvbdNodalReal(1u<<proof.excluded))*AvbdNodalReal(4);
                                if((solveActive(epsOut,projStep) || solveActive(AvbdNodalReal(0),projStep)) &&
                                    rows.gradient.dot(projStep)<minDescent)
                                {
                                    step=projStep;
                                    fraction=AvbdNodalReal(2);
                                    search=PX_MAX_U32;
                                    ++projAttempts;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            fraction/=AvbdNodalReal(1u<<proof.excluded);
            search+=proof.excluded;
        }
        if(valid && rows.decreases(AvbdNodalVec3(delta.x,delta.y,delta.z),energy))
        {
            particle.p=candidate;mPrimalSteps[block]=delta.magnitude();mPrimalChangedIteration[block]=mStep.iteration+1;
            return;
        }
    }
}

void AvbdDynamicsContext::beginNodalTrial(PxU32 block,const AvbdNodalAssembly& rows,AvbdNodalTrial& trial)
{
    trial.original=mBlocks[block].particle->p;
    AvbdNodalSolveArgs args={&rows.metric,&rows.gradient,&trial.direction};
    args.range=&rows.plane;
    mKernels.launch(AVBD_NODAL_SOLVE3,&args);
    if(mStep.countNodalSolves)PxAtomicIncrement(&mStep.nodalSolves);
    if(!args.solved){PxAtomicExchange(&mLocalDomainFailed,1);trial.done=true;return;}
    trial.done=!(rows.gradient.dot(trial.direction)<0);
    if(!trial.done)makeNodalCandidate(trial);
}

void AvbdDynamicsContext::makeNodalCandidate(AvbdNodalTrial& trial)
{
    const auto& step=trial.direction;const auto fraction=trial.fraction;
    trial.candidate=trial.original+PxVec3(PxReal(step.x*fraction),PxReal(step.y*fraction),PxReal(step.z*fraction));
    trial.done=trial.candidate==trial.original;
}

void AvbdDynamicsContext::sampleNodalTrial(PxU32 block,PxU32 begin,PxU32 end,const AvbdNodalTrial& trial,PxU32 attempt,AvbdNodalEnergy& out)
{
    AvbdNodalReal energy=0;
    const PxU32 failed=firstInvalidNodalRow(block,begin,end,trial.candidate,energy);
    out={energy,failed==end,0};
    if(failed!=end)evaluateRejectedNodalRow(block,failed,trial,attempt,out);
}

void AvbdDynamicsContext::evaluateRejectedNodalRow(PxU32 block,PxU32 failed,const AvbdNodalTrial& trial,PxU32 attempt,AvbdNodalEnergy& out)
{
    // A single invalid contact or volume row excludes the whole step. Check
    // this witness at each rounded pose up to the first ambiguous step.
    if(attempt+1==AvbdLocalWork::SearchLimit)return;
    const auto kernel=mRows[mRowProgram.blockRows[failed]].header().kernelId;
    if(kernel!=eAVBD_ROW_KERNEL_NODAL_CONTACT && kernel!=eAVBD_ROW_KERNEL_NODAL_VOLUME)return;
    auto next=trial;
    for(PxU32 k=attempt+1;k<AvbdLocalWork::SearchLimit;++k)
    {
        next.fraction*=AvbdNodalReal(.5);
        makeNodalCandidate(next);
        if(next.done)break;
        AvbdNodalReal unused=0;
        if(firstInvalidNodalRow(block,failed,failed+1,next.candidate,unused)==failed+1)break;
        ++out.excluded;
    }
}

void AvbdDynamicsContext::acceptNodalTrial(PxU32 block,const AvbdNodalAssembly& rows,AvbdNodalTrial& trial,const AvbdNodalEnergy& sample)
{
    const PxVec3 delta=trial.candidate-trial.original;
    const AvbdNodalVec3 accepted(delta.x,delta.y,delta.z);
    if(sample.valid && rows.decreases(accepted,sample.energy))
    {
        mBlocks[block].particle->p=trial.candidate;mPrimalSteps[block]=delta.magnitude();
        mPrimalChangedIteration[block]=mStep.iteration+1;trial.done=true;
    }
    else {trial.fraction*=AvbdNodalReal(.5);makeNodalCandidate(trial);}
}

void AvbdDynamicsContext::solveLocalParticlePair(PxU32 first,PxU32 second)
{
    using V=AvbdNodalVec3;using M=AvbdNodalMat33;using R=AvbdNodalReal;
    const auto v=[](const PxVec3& x){return V(x.x,x.y,x.z);};
    const PxU32 ids[2]={first,second};
    AvbdNodalPlaneRange planes[2];
    PxVec3 start[2];V g[2],qg[2],step[2];M h[2],qh[2],cross(PxZero);
    for(PxU32 i=0;i<2;++i)
    {
        const auto& p=*mBlocks[ids[i]].particle;start[i]=p.p;
        const R mass=p.mass/(R(mDt)*mDt);
        g[i]=qg[i]=v(p.p-p.pHat)*mass;h[i]=qh[i]=M(PxIdentity)*mass;
    }
    // Merge the two immutable sorted incidence lists. Every boundary term
    // occurs once, including rows whose force witness has a zero weight.
    const auto visit=[&](const auto& fn)
    {
        PxU32 a=mRowProgram.blockOffsets[first],b=mRowProgram.blockOffsets[second];
        const PxU32 ea=mRowProgram.blockOffsets[first+1],eb=mRowProgram.blockOffsets[second+1];
        while(a<ea || b<eb)
        {
            const PxU32 ra=a<ea?mRowProgram.blockRows[a]:PX_MAX_U32;
            const PxU32 rb=b<eb?mRowProgram.blockRows[b]:PX_MAX_U32;
            const PxU32 ri=PxMin(ra,rb);
            if(!fn(ri,ri==ra?0u:1u,ra==rb))return false;
            a+=ri==ra;b+=ri==rb;
        }
        return true;
    };
    R base=0,quartic[2]={};V cubic[2]={V(0),V(0)};
    const bool valid=visit([&](PxU32 ri,PxU32 side,bool shared)
    {
        const auto row=mRows[ri];const auto& head=row.header();
        R weights[2]={};
        if(head.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT || head.kernelId==eAVBD_ROW_KERNEL_ATTACHMENT)
        {
            if(shared)
            {
                for(PxU32 k=head.supportStart;k<head.supportStart+head.supportCount;++k)
                    for(PxU32 j=0;j<2;++j)if(mRowSupports[k].block==ids[j])weights[j]+=mRowSupports[k].weight;
                side=PxAbs(weights[0])>=PxAbs(weights[1])?0u:1u;
            }
        }
        else if(shared || !avbdIsNodalMaterial(head.kernelId))return false;
        AvbdNodalWorkT<R> work;
        // A shared embedded witness with two nonzero weights constrains
        // their combined displacement. Only a one-node bound fits this chart.
        const bool oneNodeBound=weights[1-side]==0 && mPrimalChangedIteration[ids[side]]<mStep.iteration;
        const auto sample=sampleNodalRow(ri,ids[side],NULL,PX_MAX_U32,NULL,&work,oneNodeBound?&planes[side]:NULL);
        if(!sample.valid)return false;
        g[side]+=sample.gradient;h[side]+=sample.metric;
        if(work.polynomial)
        {
            qg[side]+=sample.gradient;qh[side]+=sample.metric+M(PxIdentity)*work.geometric;
            h[side]+=M(PxIdentity)*PxMax(R(0),work.geometric);cubic[side]+=work.cubic;quartic[side]+=work.quartic;
        }
        else base+=sample.energy;
        if(shared && weights[side]!=0)
        {
            const R ratio=weights[1-side]/weights[side];
            g[1-side]+=sample.gradient*ratio;h[1-side]+=sample.metric*(ratio*ratio);
            cross+=sample.metric*ratio;
        }
        return true;
    });
    if(!valid){PxAtomicExchange(&mLocalDomainFailed,1);return;}
    AvbdNodalSolveArgs args={&h[0],&g[0],&step[0],false,&cross,&h[1],&g[1],&step[1]};
    args.range=planes;
    mKernels.launch(AVBD_NODAL_SOLVE3,&args);
    if(mStep.countNodalSolves)
    {PxAtomicAdd(&mStep.nodalSolves,2);PxAtomicIncrement(&mStep.nodalPairUpdates);}
    if(!args.solved || !step[0].isFinite()){PxAtomicExchange(&mLocalDomainFailed,1);return;}
    if(!(g[0].dot(step[0])+g[1].dot(step[1])<0))return;
    R fraction=1;
    for(PxU32 trial=0;trial<16;++trial,fraction*=R(.5))
    {
        PxVec3 candidate[2];V dx[2];R slope=0,work=0;
        for(PxU32 i=0;i<2;++i)
        {
            candidate[i]=start[i]+PxVec3(PxReal(step[i].x*fraction),PxReal(step[i].y*fraction),PxReal(step[i].z*fraction));
            dx[i]=v(candidate[i]-start[i]);slope+=g[i].dot(dx[i]);
            work+=dx[i].dot(qg[i]+qh[i]*dx[i]*R(.5));
            const R length2=dx[i].magnitudeSquared();work+=length2*(cubic[i].dot(dx[i])+quartic[i]*length2);
        }
        if(candidate[0]==start[0] && candidate[1]==start[1])return;
        if(!(slope<0))continue;
        R next=0;
        if(!visit([&](PxU32 ri,PxU32 side,bool shared)
        {
            return sampleNodalCandidate(ri,ids[side],candidate[side],next,ids[1-side],shared?&candidate[1-side]:NULL);
        }))continue;
        const R change=work+(next-base);
        if(change>R(1.e-4)*slope || !PxIsFinite(change))continue;
        for(PxU32 i=0;i<2;++i)
        {
            mBlocks[ids[i]].particle->p=candidate[i];mPrimalSteps[ids[i]]=(candidate[i]-start[i]).magnitude();
            mPrimalChangedIteration[ids[i]]=mStep.iteration+1;
        }
        return;
    }
}

void AvbdDynamicsContext::solvePrimalBlock(PxU32 blockIndex)
{
    if(blockIndex>=mBlocks.size()){solveIncidencePrimal(blockIndex-mBlocks.size());return;}
	const PxReal invH2 = mDt > 0.0f ? 1.0f / (mDt * mDt) : 3600.0f;
	const AvbdBlock &block = mBlocks[blockIndex];
	if (block.type == eAVBD_BLOCK_RIGID6)
	{
        if(pointBodyRetired(block.objectIndex)) return;
        if(block.objectIndex<mRigidGroups.size() && mRigidGroups[block.objectIndex].count>1)
        {
            if(mRigidGroups[block.objectIndex].leafCount){solveLoopGroup(block.objectIndex,invH2);return;}
            if(mStep.localBudget){solveLocalRigidGroup(block.objectIndex,invH2);return;}
            const AvbdRigidGroup& group=mRigidGroups[block.objectIndex];
            if(solvePrimalRigidGroup(block.objectIndex,invH2)) return;
            for(PxU32 s=0;s<group.count;++s)
            {
                const PxU32 b=group.blocks[s];const PxVec3 before=mBodies[b].p;const PxQuat rotation=mBodies[b].q;
                mPrimalSteps[b]=solvePrimalRigidBlock(b,invH2);
                if(mBodies[b].p!=before || !(mBodies[b].q==rotation)) mPrimalChangedIteration[b]=mStep.iteration+1;
            }
            return;
        }
		if (block.objectIndex < mBodies.size())
		{
			const PxVec3 before=mBodies[block.objectIndex].p;
			const PxQuat rotation=mBodies[block.objectIndex].q;
			const PxReal step = solvePrimalRigidBlock(block.objectIndex, invH2);
			mPrimalSteps[blockIndex] = step;
			if(mBodies[block.objectIndex].p!=before || !(mBodies[block.objectIndex].q==rotation))
				mPrimalChangedIteration[blockIndex]=mStep.iteration+1;
		}
		return;
	}
	if (block.type != eAVBD_BLOCK_PARTICLE3)
		return;
	if(nodalPartner(blockIndex) != PX_MAX_U32)
		solveLocalParticlePair(blockIndex, mNodalPartners[blockIndex]);
	else
		solveLocalParticleBlock(blockIndex);
}

PxReal AvbdDynamicsContext::finishPrimalSweep(bool *coupledDomainStationary)
{
	PxReal step = 0.0f;
	if(mStep.pointNetworkRetired)
		for(PxU32 i = 0; i < mActiveBlocks.size(); ++i)
			step = PxMax(step, mPrimalSteps[mActiveBlocks[i]]);
	else
	for(PxU32 i = 0; i < mPrimalSteps.size(); ++i)
		step = PxMax(step, mPrimalSteps[i]);
	*coupledDomainStationary = true;
	return step;
}

void AvbdDynamicsContext::prepareDeformableVelocities(PxReal dt)
{
	for(PxU32 i = 0; i < mIslandSoftCache.size(); ++i)
	{
		AvbdIslandSoftCache& cache = mIslandSoftCache[i];
		if(!cache.coupled || cache.liveStamp != mIslandSoftLiveStamp ||
			!cache.volume || !cache.particles)
			continue;
		const auto& core = cache.volume->getCore();
		avbdSoftWriteback(cache.particles, cache.nbParticles, dt, core.linearDamping,
			core.settlingThreshold, core.settlingDamping);
	}
	for(PxU32 i = 0; i < mIslandSurfaceCache.size(); ++i)
	{
		AvbdIslandSurfaceCache& cache = mIslandSurfaceCache[i];
		if(cache.liveStamp != mIslandSurfaceLiveStamp || !cache.surface ||
			!cache.particles)
			continue;
		const auto& core = cache.surface->getCore();
		avbdSoftWriteback(cache.particles, cache.nbParticles, dt, core.linearDamping,
			core.settlingThreshold, core.settlingDamping);
	}
}

void AvbdDynamicsContext::finalizeDeformableBlocks(PxReal dt)
{
    for(PxU32 i = 0; i < mIslandSoftCache.size(); ++i)
    {
        AvbdIslandSoftCache& cache = mIslandSoftCache[i];
        if(cache.coupled && cache.liveStamp == mIslandSoftLiveStamp)
        {
            publishIslandSoftCache(cache);
            cache.publishedDt=dt;cache.publishedStamp=cache.liveStamp;
        }
	}
	for(PxU32 cacheIndex = 0; cacheIndex < mIslandSurfaceCache.size(); ++cacheIndex)
	{
		AvbdIslandSurfaceCache& cache = mIslandSurfaceCache[cacheIndex];
		if(cache.liveStamp != mIslandSurfaceLiveStamp || !cache.surface ||
			!cache.particles)
			continue;
		cache.publishedDt=dt;cache.publishedStamp=cache.liveStamp;
		if(cache.membrane && mStep.incidencePrimal)cache.membrane->published=cache.liveStamp;
		DeformableSurfaceCore& core = cache.surface->getCore();
		if(!core.positionInvMass || !core.velocity)
			continue;
		const PxReal limitSq = avbdSpeedLimitSq(core.maxLinearVelocity);
		for(PxU32 particleIndex = 0; particleIndex < cache.nbParticles;
			++particleIndex)
		{
			AvbdSoftParticle& particle = cache.particles[particleIndex];
			avbdLimitSoftVelocity(particle.vel, limitSq);
			core.positionInvMass[particleIndex] = PxVec4(particle.p,
				particle.invMass);
			core.velocity[particleIndex] = PxVec4(particle.vel, particle.invMass);
		}
		core.dirtyFlags = PxDeformableSurfaceDataFlags(
			PxDeformableSurfaceDataFlag::ePOSITION_INVMASS);
		core.dirtyFlags |= PxDeformableSurfaceDataFlag::eVELOCITY;
		core.cpuAvbdWakeRequested = false;
	}
	pruneIslandSoftCache();
	pruneIslandSurfaceCache();
}

void AvbdDynamicsContext::prepareIslandDeformableVolumes(PxReal dt, const PxVec3& gravity)
{
	const IG::IslandSim& islandSim = mIslandManager.getAccurateIslandSim();
	const PxU32 nbNodes = islandSim.getNbActiveNodes(IG::Node::eDEFORMABLE_VOLUME_TYPE);
	const PxNodeIndex* nodeIds = islandSim.getActiveNodes(IG::Node::eDEFORMABLE_VOLUME_TYPE);
	++mIslandSoftLiveStamp;
	if(mIslandSoftLiveStamp == 0)
		++mIslandSoftLiveStamp;

	for(PxU32 n = 0; n < nbNodes; ++n)
	{
		DeformableVolume* vol = static_cast<DeformableVolume*>(islandSim.getNode(nodeIds[n]).mObject);
		if(!vol)
			continue;
		PxTetrahedronMesh* simMesh = vol->getSimulationMesh();
		DeformableVolumeCore& core = vol->getCore();
		if(!simMesh || !core.simPositionInvMass || !core.simVelocity)
			continue;

		const PxU32 nbParticles = simMesh->getNbVertices();
		const PxU32 nbTetsIn = simMesh->getNbTetrahedrons();
		if(nbParticles == 0 || nbTetsIn == 0)
			continue;

		AvbdIslandSoftCache* cache = getIslandSoftCache(vol);
		if(cache && (cache->nbParticles != nbParticles || cache->nbTets != nbTetsIn))
        {
            avbdFreeIslandSoftBlocks(*cache);PxMemZero(cache,sizeof(*cache));
            cache->volume=vol;
        }
		if(!cache || !cache->particles)
        {
            AvbdIslandSoftCache fresh;PxMemZero(&fresh,sizeof(fresh));
            fresh.volume=vol;fresh.nbParticles=nbParticles;fresh.nbTets=nbTetsIn;
            fresh.particles=static_cast<AvbdSoftParticle*>(PX_ALLOC(sizeof(AvbdSoftParticle)*nbParticles,"AvbdNodalParticles"));
            if(!fresh.particles){PxAtomicExchange(&mLocalDomainFailed,1);continue;}
            PxMemZero(fresh.particles,sizeof(AvbdSoftParticle)*nbParticles);
            if(cache)*cache=fresh;
            else {mIslandSoftCache.pushBack(fresh);cache=&mIslandSoftCache.back();}
        }
        const bool continued=mStep.localBudget && cache->publishedStamp && cache->publishedStamp+1==mIslandSoftLiveStamp &&
            cache->publishedDt==dt;
        const PxVec3 gravityTravel=(core.actorFlags & PxActorFlag::eDISABLE_GRAVITY)?PxVec3(0):gravity*(dt*dt);
        const PxReal gravitySquared=gravityTravel.magnitudeSquared();
        cache->unforced=gravitySquared==0 && vol->rigidAttachments.empty();
        cache->multipleSupports=false;
        cache->carryPlaneResponse=false;
        if(!continued || !cache->unforced || !cache->hasContact || cache->nodalRestMesh!=vol->getSimulationMesh() ||
            cache->nodalRestAux!=vol->getAuxData() || (core.dirtyFlags & PxDeformableVolumeDataFlag::eREST_POSITION_INVMASS))
            cache->supportPair=NULL;
        cache->previousSupportNormal=continued && cache->planarSupport ? cache->supportNormal : PxVec3(0);
        cache->supportNormal=PxVec3(0);
        cache->supportFraction=1;
        cache->supportFriction=PX_MAX_F32;
        cache->maximumSpeedSquared=0;
        cache->planarSupport=mStep.localBudget;
		cache->liveStamp = mIslandSoftLiveStamp;

		for(PxU32 i = 0; i < nbParticles; ++i)
		{
			const PxVec4 pv = core.simPositionInvMass[i];
			const PxVec4 vv = core.simVelocity[i];
			AvbdSoftParticle& p = cache->particles[i];
            if(mStep.localBudget && pv.w>0)
                cache->maximumSpeedSquared=PxMax(cache->maximumSpeedSquared,vv.getXYZ().magnitudeSquared());
            p.supportTravel=PxVec3(0);
            if(continued && (gravitySquared>0 || cache->supportPair))
            {
                if(p.p==pv.getXYZ() && p.vel==vv.getXYZ() && p.invMass==pv.w)
                {
                    const PxVec3 response=p.pHat-p.p;
                    // Under an external field estimate only the balanced part
                    // of its load. Without a field the previous displacement
                    // residual is the negative of h^2 times the accepted acceleration.
                    if(cache->unforced)p.supportTravel=response;
                    else
                    {
                        const PxReal norm=response.magnitudeSquared();
                        if(norm>0)p.supportTravel=response*PxClamp(response.dot(gravityTravel)/norm,0.f,1.f);
                    }
                }
                else cache->supportPair=NULL;
            }
            p.p = pv.getXYZ();
			p.pHat = p.p;
			p.pStart = p.p;
			p.vel = vv.getXYZ();
			const PxReal invMass = pv.w;
			p.invMass = invMass;
			p.mass = (invMass > 1.0e-8f) ? (1.0f / invMass) : 0.0f;
		}

		cache->coupled = 1;

		PxVec3 g = gravity;
		if(core.actorFlags & PxActorFlag::eDISABLE_GRAVITY)
			g = PxVec3(0.0f);

		avbdSoftPredict(cache->particles, nbParticles, g, dt, core.maxLinearVelocity);
	}

	if(!anyCoupledDeformableVolume())
		pruneIslandSoftCache();
}

namespace
{
bool avbdBuildSurfaceEdgeTopology(AvbdIslandSurfaceCache& cache)
{
	cache.edges = reinterpret_cast<AvbdSoftBoundaryEdgeTopology*>(PX_ALLOC(
		sizeof(AvbdSoftBoundaryEdgeTopology) * 3 * cache.nbTriangles,
		"AvbdIslandSurfaceCache::edges"));
	if(!cache.edges) return false;
	cache.nbEdges = 0;
	PxArray<PxU32> firstEdge(cache.nbParticles, PX_MAX_U32);
	PxArray<PxU32> nextEdge(3 * cache.nbTriangles, PX_MAX_U32);
	for(PxU32 triangleIndex = 0; triangleIndex < cache.nbTriangles; ++triangleIndex)
	{
		const AvbdSoftTri& triangle = cache.triangles[triangleIndex];
		const PxU32 vertices[3] = {triangle.p0, triangle.p1, triangle.p2};
		for(PxU32 corner = 0; corner < 3; ++corner)
		{
			PxU32 v0 = vertices[corner], v1 = vertices[(corner + 1) % 3];
			if(v0 > v1) PxSwap(v0, v1);
			if(v0 >= cache.nbParticles || v1 >= cache.nbParticles) return false;
			PxU32 edgeIndex = PX_MAX_U32;
			for(PxU32 existing = firstEdge[v0]; existing != PX_MAX_U32; existing = nextEdge[existing])
				if(cache.edges[existing].v1 == v1)
				{ edgeIndex = existing; break; }
			if(edgeIndex == PX_MAX_U32)
			{
				const PxU32 created = cache.nbEdges++;
				AvbdSoftBoundaryEdgeTopology& edge = cache.edges[created];
				edge.v0 = v0; edge.v1 = v1;
				edge.face0 = triangleIndex; edge.face1 = PX_MAX_U32;
				nextEdge[created] = firstEdge[v0];
				firstEdge[v0] = created;
			}
			else if(cache.edges[edgeIndex].face1 == PX_MAX_U32)
				cache.edges[edgeIndex].face1 = triangleIndex;
		}
	}
	cache.bends = reinterpret_cast<AvbdSoftBending*>(PX_ALLOC(
		sizeof(AvbdSoftBending) * cache.nbEdges,
		"AvbdIslandSurfaceCache::bends"));
	if(!cache.bends) return false;
	cache.nbBends = 0;
	for(PxU32 edgeIndex = 0; edgeIndex < cache.nbEdges; ++edgeIndex)
	{
		const AvbdSoftBoundaryEdgeTopology& edge = cache.edges[edgeIndex];
		if(edge.face1 == PX_MAX_U32) continue;
		const AvbdSoftTri& face0 = cache.triangles[edge.face0];
		const AvbdSoftTri& face1 = cache.triangles[edge.face1];
		const PxU32 face0Vertices[3] = {face0.p0, face0.p1, face0.p2};
		const PxU32 face1Vertices[3] = {face1.p0, face1.p1, face1.p2};
		PxU32 opposite0 = PX_MAX_U32, opposite1 = PX_MAX_U32;
		for(PxU32 corner = 0; corner < 3; ++corner)
		{
			if(face0Vertices[corner] != edge.v0 && face0Vertices[corner] != edge.v1)
				opposite0 = face0Vertices[corner];
			if(face1Vertices[corner] != edge.v0 && face1Vertices[corner] != edge.v1)
				opposite1 = face1Vertices[corner];
		}
		if(opposite0 == PX_MAX_U32 || opposite1 == PX_MAX_U32) continue;
		AvbdSoftBending& bend = cache.bends[cache.nbBends++];
		bend.opp0 = opposite0; bend.opp1 = opposite1;
		bend.edgeStart = edge.v0; bend.edgeEnd = edge.v1;
		bend.restShapeAngle = avbdSoftDihedralAngle(
			cache.particles[opposite0].p, cache.particles[opposite1].p,
			cache.particles[edge.v0].p, cache.particles[edge.v1].p);
		bend.restLength = (cache.particles[edge.v1].p -
			cache.particles[edge.v0].p).magnitude();
	}
	return cache.nbEdges > 0;
}

} // namespace

void AvbdDynamicsContext::prepareIslandDeformableSurfaces(PxReal dt, const PxVec3& gravity)
{
	const IG::IslandSim& islandSim = mIslandManager.getAccurateIslandSim();
	const PxU32 nbNodes = islandSim.getNbActiveNodes(IG::Node::eDEFORMABLE_SURFACE_TYPE);
	const PxNodeIndex* nodeIds = islandSim.getActiveNodes(IG::Node::eDEFORMABLE_SURFACE_TYPE);
	++mIslandSurfaceLiveStamp;
	if(mIslandSurfaceLiveStamp == 0)
		++mIslandSurfaceLiveStamp;
	for(PxU32 n = 0; n < nbNodes; ++n)
	{
		DeformableSurface* surface = static_cast<DeformableSurface*>(
			islandSim.getNode(nodeIds[n]).mObject);
		if(!surface)
			continue;
		PxTriangleMesh* mesh = surface->getTriangleMesh();
		DeformableSurfaceCore& core = surface->getCore();
		if(!mesh || !core.positionInvMass || !core.velocity || !core.restPosition)
			continue;
		const PxU32 nbParticles = mesh->getNbVertices();
		const PxU32 nbTrianglesIn = mesh->getNbTriangles();
		if(nbParticles == 0 || nbTrianglesIn == 0)
			continue;

		AvbdIslandSurfaceCache* cache = getIslandSurfaceCache(surface);
		if(cache && (cache->nbParticles != nbParticles || cache->nbTriangles > nbTrianglesIn || cache->restMesh!=mesh ||
            (core.dirtyFlags & PxDeformableSurfaceDataFlag::eREST_POSITION)))
		{
			cache->liveStamp = 0;
			pruneIslandSurfaceCache();
			cache = NULL;
		}
		if(!cache)
		{
			AvbdIslandSurfaceCache fresh;
			PxMemZero(&fresh, sizeof(fresh));
			fresh.surface = surface;
            fresh.topologyRevision=++mSurfaceRevision;
			fresh.restMesh = mesh;
			fresh.nbParticles = nbParticles;
			fresh.triangles = reinterpret_cast<AvbdSoftTri*>(PX_ALLOC(
				sizeof(AvbdSoftTri) * nbTrianglesIn, "AvbdIslandSurfaceCache::triangles"));
			fresh.particles = reinterpret_cast<AvbdSoftParticle*>(PX_ALLOC(
				sizeof(AvbdSoftParticle) * nbParticles, "AvbdIslandSurfaceCache::particles"));
			if(!fresh.triangles || !fresh.particles)
			{
				PX_FREE(fresh.triangles);
				PX_FREE(fresh.particles);
				PxAtomicExchange(&mLocalDomainFailed, 1);
				continue;
			}
			for(PxU32 i = 0; i < nbParticles; ++i)
			{
				AvbdSoftParticle& p = fresh.particles[i];
				PxMemZero(&p, sizeof(p));
				p.p = core.restPosition[i].getXYZ();
				p.pHat = p.pStart = p.p;
			}
			for(PxU32 t = 0; t < nbTrianglesIn; ++t)
			{
				PxU32 idx[3];
				if(!avbdReadTriIndices(*mesh, t, idx) || idx[0] >= nbParticles ||
					idx[1] >= nbParticles || idx[2] >= nbParticles)
					continue;
				if(avbdSoftBuildTri(fresh.triangles[fresh.nbTriangles], idx[0],
					idx[1], idx[2], fresh.particles))
					++fresh.nbTriangles;
			}
			if(fresh.nbTriangles == 0)
			{
				PX_FREE(fresh.triangles);
				PX_FREE(fresh.particles);
				PxAtomicExchange(&mLocalDomainFailed, 1);
				continue;
			}
			if(!avbdBuildSurfaceEdgeTopology(fresh))
			{
				PX_FREE(fresh.triangles);
				PX_FREE(fresh.particles);
				PX_FREE(fresh.edges);
				PX_FREE(fresh.bends);
				PxAtomicExchange(&mLocalDomainFailed, 1);
				continue;
			}
			mIslandSurfaceCache.pushBack(fresh);
			cache = &mIslandSurfaceCache.back();
		}
        const bool continued=mStep.localBudget && cache->publishedStamp && cache->publishedStamp+1==mIslandSurfaceLiveStamp &&
            cache->publishedDt==dt;
        const PxVec3 gravityTravel=(core.actorFlags & PxActorFlag::eDISABLE_GRAVITY)?PxVec3(0):gravity*(dt*dt);
        const PxReal gravitySquared=gravityTravel.magnitudeSquared();
		cache->liveStamp = mIslandSurfaceLiveStamp;

		for(PxU32 i = 0; i < nbParticles; ++i)
		{
			const PxVec4 pv = core.positionInvMass[i];
			AvbdSoftParticle& p = cache->particles[i];
            p.supportTravel=continued && gravitySquared>0 && p.p==pv.getXYZ() &&
                p.vel==core.velocity[i].getXYZ() && p.invMass==pv.w ?
                gravityTravel*PxClamp((p.pHat-p.p).dot(gravityTravel)/gravitySquared,0.f,1.f) : PxVec3(0);
            if(cache->membrane && cache->membrane->published &&
                (p.p!=pv.getXYZ() || p.vel!=core.velocity[i].getXYZ() || p.invMass!=pv.w))
                cache->membrane->published=0;
			p.p = p.pStart = p.pHat = pv.getXYZ();
			p.vel = core.velocity[i].getXYZ();
			p.invMass = pv.w;
			p.mass = pv.w > 1.0e-8f ? 1.0f / pv.w : 0.0f;
		}
		PxVec3 g = (core.actorFlags & PxActorFlag::eDISABLE_GRAVITY) ? PxVec3(0.0f) : gravity;
		avbdSoftPredict(cache->particles, nbParticles, g, dt, core.maxLinearVelocity);
	}
	if(!anyLiveDeformableSurface())
		pruneIslandSurfaceCache();
}

namespace
{
AvbdDynamicsContext* asAvbd(Context* ctx)
{
	if(!ctx || ctx->getSolverType() != PxSolverType::eAVBD)
		return NULL;
	return static_cast<AvbdDynamicsContext*>(ctx);
}
} // namespace

bool Dy::avbdKernelTableInfo(Context* ctx, PxU32& deviceKind, bool& ldlt6Bound, bool& ldlt3Bound)
{
	AvbdDynamicsContext* avbd = asAvbd(ctx);
	if(!avbd)
		return false;
	const KernelTable& table = avbd->getKernelTable();
	deviceKind = PxU32(table.device);
	ldlt6Bound = table.isBound(AVBD_LDLT6);
	ldlt3Bound = table.isBound(AVBD_LDLT3);
	return true;
}

Context* Dy::createAVBDDynamicsContext(PxcNpMemBlockPool* memBlockPool,
	Cm::FlushPool& taskPool, PxvSimStats& simStats,
	Cm::VirtualAllocatorCallback& allocator, PxsMaterialManager* materialManager,
	IG::SimpleIslandManager& islandManager, PxU64 contextID,
	PxReal maxBiasCoefficient, PxReal lengthScale, PxSceneFlags sceneFlags, PxCudaContextManager* cudaManager)
{
	return PX_NEW(AvbdDynamicsContext)(memBlockPool, taskPool, simStats, allocator,
		materialManager, islandManager, contextID, maxBiasCoefficient, lengthScale,
		sceneFlags, cudaManager);
}

void AvbdDynamicsContext::mergeResults()
{
}

PxU32 AvbdDynamicsContext::findBody(const PxsBodyCore* core) const
{
	if(!core)
		return PX_MAX_U32;
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		if(mBodies[i].core == core)
			return i;
	}
	return PX_MAX_U32;
}

PxTransform AvbdDynamicsContext::bodyPose(PxU32 index, const PxsBodyCore* fallback) const
{
	if(index < mBodies.size())
		return PxTransform(mBodies[index].p, mBodies[index].q);
	if(fallback)
		return fallback->body2World;
	return PxTransform(PxIdentity);
}

PxU32 AvbdDynamicsContext::solverBodyOf(PxU8 indexType, PxU32 solverBody) const
{
	if(indexType != PxsIndexedInteraction::eBODY)
		return PX_MAX_U32;
	if(solverBody >= mBodies.size())
		return PX_MAX_U32;
	return solverBody;
}

PxU32 AvbdDynamicsContext::contactBody(const PxsIndexedContactManager& cm, PxU32 side,const AvbdBodyIndex& indices) const
{
	if(cm.contactManager)
	{
		const PxcNpWorkUnit& unit = cm.contactManager->getWorkUnit();
		const PxsRigidCore* rigidCore = side ? unit.mRigidCore1 : unit.mRigidCore0;
		const PxU32 body = indices.find(static_cast<const PxsBodyCore*>(rigidCore));
		if(body != PX_MAX_U32)
			return body;
	}
	const PxU8 type = side ? cm.indexType1 : cm.indexType0;
	if(type == PxsIndexedInteraction::eBODY)
		return solverBodyOf(type, side ? PxU32(cm.solverBody1) : PxU32(cm.solverBody0));
	if(type == PxsIndexedInteraction::eARTICULATION && cm.contactManager)
	{
		const PxcNpWorkUnit& unit = cm.contactManager->getWorkUnit();
		const PxsRigidCore* rc = side ? unit.mRigidCore1 : unit.mRigidCore0;
		return indices.find(static_cast<const PxsBodyCore*>(rc));
	}
	return PX_MAX_U32;
}

void AvbdDynamicsContext::initSolverBody(AvbdSolverBody& b, PxsBodyCore& core,
	PxsRigidBody* rigid, const PxVec3& gravity, PxReal dt)
{
	b = AvbdSolverBody();
	b.core = &core;
	b.rigid = rigid;
	b.p = core.body2World.p;
	b.q = core.body2World.q;
	b.pStart = b.p;
	b.qStart = b.q;
	b.pLin = b.p;
	b.qLin = b.q;
	b.linVel = core.linearVelocity;
	b.angVel = core.angularVelocity;
	b.outputLinVel = b.linVel;
	b.outputAngVel = b.angVel;
	b.invMass = core.inverseMass;
	b.maxContactImpulse = core.maxContactImpulse;
	b.invInertia = core.inverseInertia;
	b.disableGravity = core.disableGravity;
	b.isKinematic = core.isKinematic() ? 1 : 0;
	b.hasStaticTouch = 0;
	b.hasContact = 0;
	b.hasArticEffMass = 0;
	b.articProxy = NULL;
	b.hasVelocityProjection = false;
	b.artic = NULL;
	b.linkIndex = 0;
	if(core.fixedBaseLink)
	{
		b.invMass = 0.0f;
		b.isKinematic = 1;
		b.invInertiaWorld = PxMat33(PxZero);
		b.pHat = b.p;
		b.qHat = b.q;
		return;
	}
	if(b.isKinematic)
	{
		// Host supplies the prescribed motion. Keep the DCD pose for anchors
		// and C0; the unified primal consumes its end pose after row prep.
		b.invMass = 0.0f;
		b.invInertia = PxVec3(0.0f);
		b.invInertiaWorld = PxMat33(PxZero);
		b.pHat = b.p + b.linVel * dt;
		const PxReal angle = b.angVel.magnitude() * dt;
		b.qHat = angle > 0.0f ? PxQuat(angle, b.angVel.getNormalized()) * b.q : b.q;
		b.qHat.normalize();
		return;
	}
	avbdApplyPrediction(b, avbdRigidPrediction(avbdPredictionInput(b), gravity, dt,
		rigid ? core.maxLinearVelocitySq : PX_MAX_F32, rigid ? core.maxAngularVelocitySq : PX_MAX_F32,
		rigid && (core.mFlags & PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES) &&
		!(core.lockFlags & (PxRigidDynamicLockFlag::eLOCK_ANGULAR_X | PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y |
			PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z))));
}

void AvbdDynamicsContext::collectArticulationLinks(PxReal dt, const PxVec3& gravity)
{
	const PxU32 nbArtics = mArticulationArray.size();
	PxU32 extra = 0;
	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		if(mArticulationArray[a])
			extra += mArticulationArray[a]->getArticulationData().getLinkCount();
	}
	mBodies.reserve(mBodies.size() + extra);
	for(PxU32 a = 0; a < nbArtics; ++a)
	{
		FeatherstoneArticulation* artic = mArticulationArray[a];
		if(!artic)
			continue;
		ArticulationData& artData = artic->getArticulationData();
		const PxU32 linkCount = artData.getLinkCount();
		ArticulationLink* links = artData.getLinks();
		for(PxU32 i = 0; i < linkCount; ++i)
		{
			if(!links[i].bodyCore)
				continue;
			AvbdSolverBody b;
			initSolverBody(b, *links[i].bodyCore, NULL, gravity, dt);
			b.artic = artic;
			b.linkIndex = i;
			mBodies.pushBack(b);
		}
	}
}

PxU32 AvbdDynamicsContext::collectBodies(PxU32 begin, PxU32 end)
{
    PxU32 rigidPositionBudget = 1;
	for(PxU32 i = begin; i < end; ++i)
	{
		const auto* core = mBodyCoreArray[i];
		if(!core || !mRigidBodyArray[i])
		{
			mBodies[i] = AvbdSolverBody();
			continue;
		}
		initSolverBody(mBodies[i], *mBodyCoreArray[i], mRigidBodyArray[i], mGravity, mDt);
		if(avbdBodyResponds(mBodies[i]))
			rigidPositionBudget = PxMax(rigidPositionBudget, PxU32(mBodyCoreArray[i]->solverIterationCounts & 0xff));
	}
    return rigidPositionBudget;
}

static PX_FORCE_INLINE PxU32 avbdUpperBoundU32(const PxU32* values,PxU32 lo,PxU32 hi,PxU32 target)
{
    while(lo<hi)
    {
        const PxU32 mid=lo+((hi-lo)>>1);
        if(values[mid]<=target) lo=mid+1u;
        else hi=mid;
    }
    return lo;
}

void AvbdDynamicsContext::enumerateRigidEdges(PxU32 begin,PxU32 end)
{
#if IG_CACHE_CONTACT_MANAGER_DATA
    if(begin==end) return;
    const auto& sim=mIslandManager.getAccurateIslandSim();
    const auto* islands=sim.getActiveIslands();
    const PxU32* ends=mIslandEdgeEnds.begin();
    PxU32 island=avbdUpperBoundU32(ends,0u,mIslandEdgeEnds.size(),begin);
    while(begin<end)
    {
        const auto& edges=sim.getIsland(islands[island]).mEdges.mEdges[IG::Edge::eCONTACT_MANAGER];
        const PxU32 first=begin-(ends[island]-edges.size());
        const PxU32 count=PxMin(end-begin,edges.size()-first);
        for(PxU32 j=0;j<count;++j)
        {
            const auto& edge=edges[first+j];
            auto& out=mContactList[begin+j];
            out.contactManager=mIslandManager.getContactManager(edge.mIndex);
            if(!out.contactManager) continue;
            // The admitted contact program has no articulations or active kinematics.
            // NP still uses both cached endpoint types to validate the direct remap.
            out.indexType0=edge.getType0();
            out.indexType1=edge.getType1();
            const auto a=edge.getNodeIndex0(), b=edge.getNodeIndex1();
            if(out.indexType0==PxsIndexedInteraction::eARTICULATION) out.articulation0=a.getInd();
            else out.solverBody0=sim.getActiveNodeIndex(a);
            if(out.indexType1==PxsIndexedInteraction::eARTICULATION) out.articulation1=b.getInd();
            else if(out.indexType1!=PxsIndexedInteraction::eWORLD) out.solverBody1=sim.getActiveNodeIndex(b);
        }
        begin+=count;
        if(begin<end && ends[++island]==begin)
            island=avbdUpperBoundU32(ends,island,mIslandEdgeEnds.size(),begin);
    }
#else
    PX_UNUSED(begin); PX_UNUSED(end);
#endif
}

void AvbdDynamicsContext::collectHostRange(PxU32 index)
{
    auto& range = mHostRanges[index];
    const PxU32 first = PxMin(index*HostBodiesPerRange,mBodies.size());
    const PxU32 end=first+PxMin(mBodies.size()-first,PxU32(HostBodiesPerRange));
    if(!mIslandEdgeEnds.empty())
    {
        const auto& sim=mIslandManager.getAccurateIslandSim();
        const auto* active=sim.getActiveNodes(IG::Node::eRIGID_BODY_TYPE);
        for(PxU32 i=first;i<end;++i)
        {
            PxsRigidBody* rigid=getRigidBodyFromIG(sim,active[i]);
            mRigidBodyArray[i]=rigid; mBodyCoreArray[i]=&rigid->getCore();
            mNodeIndexArray[i]=active[i].index();
        }
    }
    range.budget=collectBodies(first,end);
    const PxU32 manager = PxMin(index*HostManagersPerRange,mContactList.size());
    const PxU32 managerEnd=manager+PxMin(mContactList.size()-manager,PxU32(HostManagersPerRange));
    if(!mIslandEdgeEnds.empty()) enumerateRigidEdges(manager,managerEnd);
    if(mStep.batchCaptureContacts) captureManagers(range,manager,managerEnd);
    else range.capturedEnd=manager;
}

AvbdDynamicsContext::AvbdStepProfileScratch& AvbdDynamicsContext::ensureStepProfileScratch()
{
    if(!mProfileScratch)
        mProfileScratch = PX_NEW(AvbdStepProfileScratch)();
    else
        mProfileScratch->reset();
    return *mProfileScratch;
}

void AvbdDynamicsContext::onAvbdConfigUpdated()
{
    mEnvCommonStepRequested = false;
    mEnvCommonStepInvalid = false;
    mEnvLocalBudgetRequested = false;
    mEnvLocalBudgetInvalid = false;

    const bool allowEnv = mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eALLOW_ENVIRONMENT_OVERRIDES)
#if defined(PX_AVBD_TEST_FIXTURES)
        || !mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eIGNORE_ENVIRONMENT_OVERRIDES)
#endif
        ;
    if(allowEnv)
    {
        if(const char* fsEnv = std::getenv("PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE"))
        {
            if(fsEnv[0] == '0' && fsEnv[1] == '\0')
                mAvbdConfig.flags.clear(PxAvbdConfigFlag::eENABLE_FEATHERSTONE_COUPLING);
            else if(fsEnv[0] == '1' && fsEnv[1] == '\0')
                mAvbdConfig.flags.raise(PxAvbdConfigFlag::eENABLE_FEATHERSTONE_COUPLING);
        }
        if(const char* isaEnv = std::getenv("PHYSX_AVBD_CPU_ISA"))
        {
            if(std::strcmp(isaEnv, "scalar") == 0) mAvbdConfig.cpuIsaMode = PxAvbdCpuIsaMode::eSCALAR;
            else if(std::strcmp(isaEnv, "sse2") == 0) mAvbdConfig.cpuIsaMode = PxAvbdCpuIsaMode::eSSE2;
            else if(std::strcmp(isaEnv, "avx") == 0 || std::strcmp(isaEnv, "avx256") == 0) mAvbdConfig.cpuIsaMode = PxAvbdCpuIsaMode::eAVX256;
            else if(std::strcmp(isaEnv, "avx2") == 0 || std::strcmp(isaEnv, "avx2_fma") == 0 || std::strcmp(isaEnv, "native") == 0) mAvbdConfig.cpuIsaMode = PxAvbdCpuIsaMode::eAVX2_FMA;
        }
        if(const char* program = std::getenv("PHYSX_AVBD_COMMON_STEP"))
        {
            mEnvCommonStepRequested = true;
            if(std::strcmp(program, "budget") == 0)
                mAvbdConfig.flags.raise(PxAvbdConfigFlag::eCOMMON_STEP_BUDGET_MODE);
            else
                mEnvCommonStepInvalid = true;
        }
        if(const char* localItersEnv = std::getenv("PHYSX_AVBD_LOCAL_ITERATIONS"))
        {
            mEnvLocalBudgetRequested = true;
            char* end = NULL;
            const unsigned long n = std::strtoul(localItersEnv, &end, 10);
            if(localItersEnv[0] < '0' || localItersEnv[0] > '9' || end == localItersEnv || *end || !n || n > 128)
                mEnvLocalBudgetInvalid = true;
            else
                mAvbdConfig.localIterationBudget = PxU32(n);
        }
#if defined(PX_AVBD_TEST_FIXTURES)
        if(const char* strict = std::getenv("PHYSX_AVBD_STRICT_STEP"))
        {
            if(std::strcmp(strict, "1") == 0) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eSTRICT_STEP);
            else if(std::strcmp(strict, "0") == 0) mAvbdConfig.flags.clear(PxAvbdConfigFlag::eSTRICT_STEP);
        }
#endif
        if(std::getenv("PHYSX_AVBD_COMMON_STATS") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_COMMON_STATS);
        if(std::getenv("PHYSX_AVBD_SURFACE_STATS") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_SURFACE_STATS);
        if(std::getenv("PHYSX_AVBD_VOLUME_STATS") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_VOLUME_STATS);
        if(std::getenv("PHYSX_AVBD_SCHEDULE_STATS") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_SCHEDULE_STATS);
        if(std::getenv("PHYSX_AVBD_MATERIAL_STATS") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_MATERIAL_STATS);
        if(std::getenv("PHYSX_AVBD_GRAPH_STATS") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_GRAPH_STATS);
        if(std::getenv("PHYSX_AVBD_GROUP_TRACE") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_GROUP_TRACE);
        if(std::getenv("AVBD_UNIFIED_PRIMAL_TRACE") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_UNIFIED_PRIMAL_TRACE);
        if(std::getenv("PHYSX_AVBD_MOMENTUM_TRACE") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_MOMENTUM_TRACE);
        if(std::getenv("PHYSX_AVBD_STEP_PROFILE") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_STEP_PROFILE);
        if(std::getenv("PHYSX_AVBD_LOCAL_PROFILE") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_LOCAL_PROFILE);
        if(std::getenv("PHYSX_AVBD_LOCAL_TIMELINE") != NULL) mAvbdConfig.flags.raise(PxAvbdConfigFlag::eLOG_LOCAL_TIMELINE);
        if(const char* disableCacheEnv = std::getenv("PHYSX_AVBD_DISABLE_TOPOLOGY_CACHE"))
        {
            if(disableCacheEnv[0] == '1' && disableCacheEnv[1] == '\0')
                mAvbdConfig.flags.clear(PxAvbdConfigFlag::eENABLE_TOPOLOGY_CACHE);
        }
        if(const char* npCertEnv = std::getenv("PHYSX_NP_GEOMETRY_CERTIFICATES"))
        {
            if(npCertEnv[0] == '2') mAvbdConfig.npGeometryCertificateMode = 2u;
            else if(npCertEnv[0] == '1') mAvbdConfig.npGeometryCertificateMode = 1u;
            else if(npCertEnv[0] == '0') mAvbdConfig.npGeometryCertificateMode = 0u;
        }
        if(const char* failedNp = std::getenv("PHYSX_AVBD_COMMON_FAILED_NP"))
            mAvbdConfig.failedNpDumpPath = failedNp;
    }

    mKernels = KernelTable::makeAvbdCpu(
        mAvbdConfig.cpuIsaMode,
        mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_MATERIAL_STATS));
}

bool AvbdDynamicsContext::parseStepConfig(bool nativeParticles)
{
    const PxAvbdConfigFlags& flags = mAvbdConfig.flags;
    const bool budgetMode = flags.isSet(PxAvbdConfigFlag::eCOMMON_STEP_BUDGET_MODE);
    mStep.researchEnvRequested = mEnvCommonStepRequested || budgetMode;
    if(!nativeParticles && mEnvCommonStepInvalid)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER, PX_FL,
            "PHYSX_AVBD_COMMON_STEP only supports 'budget'; legacy research executors have been retired.");
        return false;
    }
    mStep.stepContract = (nativeParticles || budgetMode)
        ? StepState::eCONTRACT_COMMON
        : StepState::eCONTRACT_RIGID;
    mStep.config.hasLocalIterationOverride = mEnvLocalBudgetRequested || (mAvbdConfig.localIterationBudget > 0u);
    if(nativeParticles || budgetMode)
    {
        mStep.localBudget = nativeParticles ? 4 : 32;
        if(mEnvLocalBudgetInvalid || mAvbdConfig.localIterationBudget > 128u)
        {
            std::fprintf(stderr, "[AVBD_LOCAL_BUDGET] status=UNSUPPORTED reason=invalid_iteration_budget\n");
            PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER, PX_FL,
                "AVBD local iteration budget must be an integer in [1,128].");
            return false;
        }
        if(mAvbdConfig.localIterationBudget > 0u)
            mStep.localBudget = mAvbdConfig.localIterationBudget;
    }
    mStep.config.strictStep = flags.isSet(PxAvbdConfigFlag::eSTRICT_STEP);
    mStep.config.commonStats = flags.isSet(PxAvbdConfigFlag::eLOG_COMMON_STATS);
    mStep.config.surfaceStats = flags.isSet(PxAvbdConfigFlag::eLOG_SURFACE_STATS);
    mStep.config.scheduleStats = flags.isSet(PxAvbdConfigFlag::eLOG_SCHEDULE_STATS);
    mStep.config.groupTrace = flags.isSet(PxAvbdConfigFlag::eLOG_GROUP_TRACE);
    mStep.config.unifiedPrimalTrace = flags.isSet(PxAvbdConfigFlag::eLOG_UNIFIED_PRIMAL_TRACE);
    mStep.config.disableTopologyCache = !flags.isSet(PxAvbdConfigFlag::eENABLE_TOPOLOGY_CACHE);
    mStep.config.npGeometryCertActive = (mAvbdConfig.npGeometryCertificateMode == 1u || mAvbdConfig.npGeometryCertificateMode == 2u);
    mStep.stepProfile = flags.isSet(PxAvbdConfigFlag::eLOG_STEP_PROFILE);
    mStep.profile = mStep.stepProfile ||
        (mStep.localBudget && flags.isSet(PxAvbdConfigFlag::eLOG_LOCAL_PROFILE));
    mStep.localTimeline = mStep.profile && flags.isSet(PxAvbdConfigFlag::eLOG_LOCAL_TIMELINE);
    mStep.countNodalSolves = mStep.profile || mStep.config.commonStats;
    return true;
}

void AvbdDynamicsContext::update(Cm::FlushPool& /*flushPool*/,
	PxBaseTask* continuation, PxBaseTask* /*postPartitioningTask*/,
	PxBaseTask* lostTouchTask, PxvNphaseImplementationContext* nphase,
	PxU32 /*maxPatchesPerCM*/, PxU32 maxArticulationLinks, PxReal dt,
	const PxVec3& gravity, Cm::PinnableBitMap& /*changedHandleMap*/)
{
	mStep=StepState();
    mIslandEdgeEnds.clear();
    mSurfaceBatches.clear();mSurfacePrefix.clear();
    mFixedReactions.clear();
    mAxialLinks.clear();
    mReleasedRigidBodies.clear();
    mArticProxies.clear();
    mAttachmentRows.clear();
    mNpManifolds.clear();
    mIndependentRigid.clear();
    mBlockBudget.clear();
    mMaterialRowsScratch.clear();
    PX_DELETE(mWideNomination);mWideNomination=NULL;
    mNodalPartners.clear();
    mIncidenceRotation.clear();
    mNativeMaterialEnd=0;mNodalVolumeMaterials.clear();mNodalContacts.clear();mNodalImpactRows.clear();
    mNodalVolumeStartMetrics.clear();
    mLocalTranslationClosed.clear();
    mActiveBlocks.clear();
    mActiveContactRows.clear();
    mRetiredBodyMask.clear();
    mRetiredArticMask.clear();
    mSheetPrograms.clear();
    const IG::IslandSim& activeIsland = mIslandManager.getAccurateIslandSim();
    const bool nativeParticles = activeIsland.getNbActiveNodes(IG::Node::eDEFORMABLE_VOLUME_TYPE) ||
        activeIsland.getNbActiveNodes(IG::Node::eDEFORMABLE_SURFACE_TYPE);
    const PxU32 rawWorkers=continuation ? continuation->getTaskManager()->getCpuDispatcher()->getWorkerCount() : 0;
    const PxU32 cfgWorkers=mAvbdConfig.maxCpuWorkers;
    mStep.workers=(cfgWorkers > 0u) ? PxMin(rawWorkers, cfgWorkers) : rawWorkers;
    if(!parseStepConfig(nativeParticles))
        return;
    if(mStep.profile)
    {
        ensureStepProfileScratch();
        for(auto& phase:mTreeProfile)phase={};
        mStep.backendStart=PxTime::getCurrentCounterValue();
    }
    PxU64 prepareStart=mStep.backendStart;
	mActivePrimalTasks=0;mPeakPrimalTasks=0;
	const bool hasIslandWork = updateShared(nphase, dt, gravity);

	PX_PROFILE_ZONE("AVBD.update", mContextID);

	mLocalDomainFailed = false;
	mGravity = gravity;

	// All deformables enter through their Host actors and active IG nodes. Their
	// Particle3 blocks are compiled below beside Rigid6; no second integrator is
	// permitted before or after this backend program.
	prepareIslandDeformableVolumes(dt, gravity);
	prepareIslandDeformableSurfaces(dt, gravity);
    const bool hasSurface = anyLiveDeformableSurface();
    if(!hasSurface)mNodalShellMaterials.clear();
	mStep.hasParticleBlocks = anyCoupledDeformableVolume() || hasSurface;

	if(!hasIslandWork && !mStep.hasParticleBlocks)
		return;

	const IG::IslandSim& islandSim = mIslandManager.getAccurateIslandSim();
	mKinematicCount = islandSim.getNbActiveKinematics();
	const PxU32 islandCount = islandSim.getNbActiveIslands();
	const IG::IslandId* islandIds = islandSim.getActiveIslands();
	PxU32 bodyCount = islandSim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE);
	PxU32 articCount = islandSim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE);
	PxU32 contactCount = islandSim.getNbActiveEdges(IG::Edge::eCONTACT_MANAGER);
	PxU32 constraintCount = islandSim.getNbActiveEdges(IG::Edge::eCONSTRAINT);

	PxU32 rigidPositionBudget = 1;
	if(bodyCount == 0 && articCount == 0 && !mStep.hasParticleBlocks)
		return;

	if(bodyCount > 0 || articCount > 0)
	{
		PxsIslandIndices counts;
		counts.bodies = bodyCount;
		counts.articulations = articCount;
		counts.contactManagers = contactCount;
		counts.constraints = constraintCount;

		reserveSharedSolverConstraintsArrays(islandSim, maxArticulationLinks);
        const bool npCertActive = !mStep.usesCommonStepContract() && !mStep.hasParticleBlocks && mStep.config.npGeometryCertActive;
        const bool batchHost = lostTouchTask && continuation && mStep.workers>1 && !mUseEnhancedDeterminism &&
            !articCount && !mKinematicCount && !mStep.usesCommonStepContract() && !mStep.hasParticleBlocks &&
            !npCertActive &&
            (bodyCount>=2*HostBodiesPerRange || contactCount>=2*HostManagersPerRange);
#if IG_CACHE_CONTACT_MANAGER_DATA
        if(batchHost && !mUseEnhancedDeterminism)
        {
            // Active-node indices already give disjoint body slots. Only island
            // cardinalities are needed to locate the workers' disjoint edge spans.
            mIslandEdgeEnds.resizeUninitialized(islandCount);
            PxU32 total=0;
            for(PxU32 i=0;i<islandCount;++i)
            {
                total+=islandSim.getIsland(islandIds[i]).mEdges.getCount(IG::Edge::eCONTACT_MANAGER);
                mIslandEdgeEnds[i]=total;
            }
            mContactList.reserve(total);
            mContactList.forceSize_Unsafe(total);
        }
        else
#endif
        {
            mSolverBodyRemapTable.forceSize_Unsafe(0);
            const PxU32 remapSize = islandSim.getNbActiveNodes(IG::Node::eRIGID_BODY_TYPE);
            mSolverBodyRemapTable.resize(PxMax(bodyCount, remapSize));
            iterateIslandsNodes(counts,islandCount,islandIds,mBodyCoreArray.begin(),mRigidBodyArray.begin(),
                mArticulationArray.begin(),mSolverBodyRemapTable.begin(),mNodeIndexArray.begin());
            mArticulationArray.forceSize_Unsafe(articCount);
            const PxU32 n=iterateIslandsContactEdges(counts,islandCount,islandIds,mContactList.begin(),
                mSolverBodyRemapTable.begin());
            mContactList.forceSize_Unsafe(n);
        }
        mBodies.reserve(bodyCount+4);
        mBodies.resize(bodyCount);
        const PxReal h=dt;
        if(batchHost)
        {
            const PxU32 managers=mContactList.size();
            mStep.hostRangeCount=PxMax(1+(bodyCount-1)/HostBodiesPerRange,
                managers ? 1+(managers-1)/HostManagersPerRange : 0u);
            if(mHostRanges.size()<mStep.hostRangeCount) mHostRanges.resize(mStep.hostRangeCount);
            mStep.batchCaptureContacts=(contactCount>=2*NpPointsPerRange);
            mStep.prepareCheckpoint=prepareStart;
            mStep.npLifetime=lostTouchTask; lostTouchTask->addReference();
            mStep.lostTouchLifetime=lostTouchTask; lostTouchTask->addReference();
            mStep.continuation=continuation; continuation->addReference();
            advancePrimal();
            return;
        }
        rigidPositionBudget=collectBodies(0,bodyCount);
		// Active kinematics are not dynamic island nodes. Retain them as
		// read-only endpoints so NP and solverPrep do not freeze world anchors.
		AvbdBodyIndex kinIdx;
		const bool kinHash = mKinematicCount > 0 && (mBodies.size() >= 32u || mKinematicCount >= 16u);
		if(kinHash) kinIdx.build(mBodies);
		const PxNodeIndex* kinematics = islandSim.getActiveKinematics();
		for(PxU32 i = 0; i < mKinematicCount; ++i)
		{
			PxsRigidBody* rigid = getRigidBodyFromIG(islandSim, kinematics[i]);
			if(!rigid || (kinHash ? kinIdx.find(&rigid->getCore()) : findBody(&rigid->getCore())) != PX_MAX_U32) continue;
			AvbdSolverBody boundary;
			initSolverBody(boundary, rigid->getCore(), rigid, gravity, h);
			if(kinHash) kinIdx.insert(&rigid->getCore(), mBodies.size());
			mBodies.pushBack(boundary);
		}

		collectArticulationLinks(h, gravity);
	}
	else
	{
		mBodies.clear();
		mContactList.forceSize_Unsafe(0);
		if(mKinematicCount > 0 && mStep.hasParticleBlocks)
		{
			const PxNodeIndex* kinematics = islandSim.getActiveKinematics();
			mBodies.reserve(mKinematicCount);
			AvbdBodyIndex kinIdx;
			const bool kinHash = mKinematicCount >= 16u;
			for(PxU32 i = 0; i < mKinematicCount; ++i)
			{
				PxsRigidBody* rigid = getRigidBodyFromIG(islandSim, kinematics[i]);
				if(!rigid || (kinHash ? kinIdx.find(&rigid->getCore()) : findBody(&rigid->getCore())) != PX_MAX_U32) continue;
				AvbdSolverBody boundary;
				initSolverBody(boundary, rigid->getCore(), rigid, gravity, dt);
				if(kinHash) kinIdx.insert(&rigid->getCore(), mBodies.size());
				mBodies.pushBack(boundary);
			}
		}
	}

    if(lostTouchTask){mStep.lostTouchLifetime=lostTouchTask;lostTouchTask->addReference();}
    if(continuation){mStep.continuation=continuation;continuation->addReference();}
    prepareCollectedBodies(rigidPositionBudget,prepareStart);
}

#include "surface/SurfaceDispatch.inl"
#include "DyAvbdFeatherstoneCoupling.inl"

void AvbdDynamicsContext::prepareCollectedBodies(PxU32 rigidPositionBudget, PxU64 prepareStart)
{
    const IG::IslandSim& islandSim = mIslandManager.getAccurateIslandSim();
    const PxU32 islandCount = islandSim.getNbActiveIslands();
    const IG::IslandId* islandIds = islandSim.getActiveIslands();
    const PxU32 articCount = islandSim.getNbActiveNodes(IG::Node::eARTICULATION_TYPE);
    const bool hasSurface = mStep.hasParticleBlocks && anyLiveDeformableSurface();
    mStep.featherstoneCoupling = (articCount > 0 && supportsReducedCoordinateArticulations());
    if(mStep.featherstoneCoupling)
    {
        mArticJoints.clear();
        prepareFeatherstoneCoupling(mDt, mGravity);
        if(mStep.localBudget > 0 && !mStep.config.hasLocalIterationOverride)
            mStep.localBudget = PxMax(mStep.localBudget, PxU32(6));
    }
    else if(articCount) buildArticJointSources();
    else mArticJoints.clear();
    const auto markPrepare=[&](PxU32 part)
    {if(mStep.profile){const PxU64 now=PxTime::getCurrentCounterValue();mStep.prepareTicks[part]+=now-prepareStart;prepareStart=now;}};
    markPrepare(0);
	// Compile the current island's non-contact program before contact rows.
	// Contact tangent participation is an objective-ownership decision: the
	// AVBD_2 joint path assigns Position-AL the geometry normal only, whereas a
	// contact-only island also admits the Coulomb position coordinates.
	buildJointSources(islandCount, islandIds);
	if(mStep.featherstoneCoupling && mStep.localBudget > 0 && !mJoints.empty() && !mStep.config.hasLocalIterationOverride)
	{
		if(mStep.hasParticleBlocks)
			mStep.particleIterationLimit = mStep.localBudget;
		mStep.localBudget = PxMax(mStep.localBudget, PxU32(32));
	}
	if(mStep.featherstoneCoupling && !mFeatherstoneSelfLoopSources.empty())
		prepareFeatherstoneSelfLoops(mDt);
    markPrepare(1);
	const PxU64 contactStart = mStep.profile ? PxTime::getCurrentCounterValue() : 0;
	const bool sheetOnly = hasSurface && compileSheetProgram();
	if(!sheetOnly) buildContactRows();
	if(mStep.featherstoneCoupling)
		extractFeatherstoneSelfContacts(mDt);
    const bool deferDomains = !sheetOnly && mStep.hasParticleBlocks && !mStep.featherstoneCoupling;
    if(!deferDomains) releaseNpLifetime();
    if(mStep.profile)mStep.contactPackTicks+=PxTime::getCurrentCounterValue()-contactStart;
    markPrepare(2);
	mNpContactRowCount = mRows.size();


    // compileSheetProgram() already ran before buildContactRows() so coexisting
    // rigid contacts pack on the normal rigid path when all sheets are admitted.
	compileHeterogeneousBlocks();
    if(sheetOnly)
    {
        mStep.iterationLimit=mStep.localBudget;
        mStep.rowProgramValid=true;
        mStep.prepareCheckpoint=prepareStart;
        advancePrimal();
        return;
    }
    // Keep immutable shell supports at the start of the shared table. Host
    // contacts, bilateral attachments and joints append only to its suffix.
    if(hasSurface && mStep.hasParticleBlocks)
    {
        PxU64 surfaceSupports=0;
        for(const auto& cache:mIslandSurfaceCache)if(cache.liveStamp==mIslandSurfaceLiveStamp && cache.surface && !cache.sheetAdmitted)
            surfaceSupports+=3ull*cache.nbTriangles+(cache.surface->getCore().cpuBendingStiffness>0?4ull*cache.nbBends:0);
        if(surfaceSupports>PX_MAX_U32 || !mRowSupports.resize(PxU32(surfaceSupports),{0,1.f,PxVec3(0)}))
        {mLocalDomainFailed=1;finishStep();return;}
    }
    else mRowSupports.clear();
	// Point anchors persist; spring damping freezes a new material coordinate
	// each step. Both must be compiled before the common inertial predictor.
	if(!mJoints.empty())
	{
		if(beginParallelJointRefresh(true))
			mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_BEGIN_STEP;
		else
			refreshJointRows(true);
	}
    markPrepare(3);
	mStep.rigidPositionBudget = rigidPositionBudget;
	mIterations = AVBD_ITERS_CONTACT;
	// A pure rigid program shares a sweep across all its responsive bodies.
	if(!mStep.usesCommonStepContract() && !mStep.hasParticleBlocks && mJoints.empty() && !articCount)
		mIterations = rigidPositionBudget;
	if(mJoints.size())
		mIterations = (rigidPositionBudget > 4u) ? PxClamp(rigidPositionBudget * 4u, PxU32(AVBD_ITERS_JOINT), PxU32(AVBD_ITERS_ARTIC_MAX)) : AVBD_ITERS_JOINT;
	if(mArticJoints.size())
		mIterations = AVBD_ITERS_ARTIC_MAX;
	if(mStep.featherstoneCoupling)
		mIterations = PxMax(mIterations, !mFeatherstoneSelfLoopSources.empty()
			? PxClamp(rigidPositionBudget, PxU32(16), PxU32(AVBD_ITERS_ARTIC_MAX)) : PxU32(16));

	mStep.rowProgramValid = false;
	if(mStep.hasParticleBlocks)
	{
		// The early preparation froze joint/material rest data at the DCD pose.
		// Those rows are not part of the contact prefix: retaining them here
		// makes subsequent refreshJointRows append a second physical copy.
		mRows.truncate(mNpContactRowCount);
		mContactRowCount=mNpContactRowCount;
		if(hasSurface)compileNodalSurfaceRows();
        // Consume Host NP and solverPrep handles in update(), before the
        // first yield. Only backend-owned material slots cross the barrier.
        if(!mLocalDomainFailed)
        {
            compileNodalVolumeRows();
            compileNodalContactRows();
            if(deferDomains && !mLocalDomainFailed)
            {
                partitionRigidContacts();
                compileNpDomains();
                releaseNpLifetime();
            }
            refreshJointRows();
        }
        if(mLocalDomainFailed){finishStep();return;}
    }
    mStep.prepareCheckpoint=prepareStart;
    mStep.packingRows=true;
    advancePrimal();
}

bool AvbdDynamicsContext::finishPrimalPreparation()
{
    PxU64 prepareStart=mStep.prepareCheckpoint;
    const auto markPrepare=[&](PxU32 part)
    {if(mStep.profile){const PxU64 now=PxTime::getCurrentCounterValue();mStep.prepareTicks[part]+=now-prepareStart;prepareStart=now;}};
    if(!mStep.contactCondDone)
    {
        warmstartBlocks();
        if(mStep.featherstoneCoupling)
        {
            for(PxU32 bi = 0; bi < mBodies.size(); ++bi)
                if(mBodies[bi].hasArticEffMass && mBodies[bi].articProxy)
                {
                    mBodies[bi].p = mBodies[bi].articProxy->fsPos;
                    mBodies[bi].q = mBodies[bi].articProxy->fsRot;
                }
        }
        mWarmFailureMasks.clear();
        if(mStep.hasGroundedJoint) seedAnchoredJointReactions();
        if(mStep.profile)mStep.warmTicks+=PxTime::getCurrentCounterValue()-mStep.warmStartTicks;
        markPrepare(5);

        mStep.contactCondDone = true;
        if(mStep.continuation && mStep.workers > 1 && mContactRowCount >= 512u)
        {
            mStep.contactCondCursor = 0;
            mStep.contactCondPending = true;
            mStep.prepareCheckpoint = prepareStart;
            return true;
        }
        const PxReal invH2 = mDt > 0.0f ? (1.0f / (mDt * mDt)) : 0.0f;
        for(PxU32 ri = 0; ri < mContactRowCount; ++ri)
            avbdFloorContactRowFused(mRows[ri], mBodies, invH2);
    }

	mStep.contactJointClosure = mJoints.size() && mContactRowCount;
	mStep.minimumJointIterations = mIterations;
	if(mStep.contactJointClosure)
		mIterations = PxMax(mIterations, AVBD_ITERS_CONTACT_JOINT_MAX);
	mStep.convergedContactJointSweeps = 0;
	if(!mStep.hasParticleBlocks)
	{
		if(!mJoints.empty() && beginParallelJointRefresh(false))
		{
			mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_POST_WARM;
			mStep.prepareCheckpoint = prepareStart;
			return true;
		}
		refreshJointRows();
	}
	mStep.prepareCheckpoint = prepareStart;
	return finishPostWarmPreparation();
}

bool AvbdDynamicsContext::finishPostWarmPreparation()
{
	PxU64 prepareStart = mStep.prepareCheckpoint;
	const auto markPrepare = [&](PxU32 part)
	{if(mStep.profile){const PxU64 now=PxTime::getCurrentCounterValue();mStep.prepareTicks[part]+=now-prepareStart;prepareStart=now;}};
	if(!mStep.hasParticleBlocks)
	{
		if(!mStep.featherstoneCoupling && tryReuseCompiledTopology())
		{
			mStep.topologyCacheHit = true;
			mStep.requiresDomainClosure = false;
			mStep.contactJointConverged = !mStep.contactJointClosure;
			mStep.lastCoupledDomainStationary = false;
			markPrepare(6);
			if(mStep.profile) mStep.packTicks = PxTime::getCurrentCounterValue() - mStep.backendStart;
			markPrepare(7);
			return true;
		}
		mTopologyCache.valid = false;
		// Joint rows already refreshed in finishPrimalPreparation or JointRefreshStage.
		compileRowProgram();
		if(mLocalDomainFailed)return false;
		mStep.rowProgramValid = true;
	}
	// A point-lock graph has one smooth fixed-point map until contact changes
    markPrepare(6);
	// its active Hessian.  AVBD_2 accelerates this no-contact map with the
	// Chebyshev semi-iteration below.  It is deliberately disabled for mixed
	// row programs: those require their own spectral contract, and contact/joint
	// islands already terminate on complementarity closure.
	mStep.useJointChebyshev = !mStep.localBudget && !mStep.featherstoneCoupling && mJoints.size() && !mContactRowCount &&
		!mArticJoints.size() && !mStep.hasParticleBlocks;
	for(PxU32 ri = mContactRowCount; ri < mRows.size() && mStep.useJointChebyshev; ++ri)
	{
		const AvbdRowConstRef& row = mRows[ri];
		if((row.header().flags & eAVBD_ROW_INACTIVE) == 0 &&
			(row.header().flags & eAVBD_ROW_POINT_LOCK) == 0)
			mStep.useJointChebyshev = false;
	}
	mStep.chebyOmega = 1.0f;
	if(mStep.useJointChebyshev)
	{
		mChebyPrevPosScratch.resize(mBodies.size());
		mChebyPrevPrevPosScratch.resize(mBodies.size());
		mChebyPrevRotScratch.resize(mBodies.size());
		mChebyPrevPrevRotScratch.resize(mBodies.size());
		for(PxU32 i = 0; i < mBodies.size(); ++i)
		{
			mChebyPrevPosScratch[i] = mChebyPrevPrevPosScratch[i] = mBodies[i].p;
			mChebyPrevRotScratch[i] = mChebyPrevPrevRotScratch[i] = mBodies[i].q;
		}
	}
	mStep.minimumIterations = mIterations;
	mStep.requiresDomainClosure = false;
	for(PxU32 blockIndex = 0; blockIndex < mBlocks.size(); ++blockIndex)
	{
		const AvbdBlock& block = mBlocks[blockIndex];
		// Fixed-budget publication checks the material/contact domain, not the
		// legacy iterate-to-stationarity certificate. Physical quality remains
		// independently measured at the authored four-sweep budget.
		mStep.requiresDomainClosure |= !mStep.localBudget && block.type == eAVBD_BLOCK_PARTICLE3 &&
			block.particleKernel == eAVBD_PARTICLE_KERNEL_TET;
	}
	mStep.iterationLimit = mStep.requiresDomainClosure ?
		PxMax(mStep.minimumIterations, AVBD_DEFORMABLE_ITERS_MAX) : mStep.minimumIterations;
	mStep.convergedHeterogeneousSweeps = 0;
	mStep.contactJointConverged=!mStep.contactJointClosure;
	mStep.lastCoupledDomainStationary=false;
    if(mStep.localBudget)
    {
        mStep.iterationLimit=mStep.localBudget;
        if(!localCapability()){mLocalDomainFailed=1;return false;}
    }

 if(mStep.matchNodal)
 {
     mNodalPartners.resize(mBlocks.size(),PX_MAX_U32);
     mNodalIncidentLoad.resize(mBlocks.size());
     mStep.nominationCursor=mBodies.size();
 }
 if(mStep.hasWideNodes)
     {
         mWideNomination=PX_NEW(AvbdWideNomination)();
         for(PxU32 b=mBodies.size();b<mBlocks.size();++b)
         {
             const PxU32 begin=mRowProgram.blockOffsets[b],end=mRowProgram.blockOffsets[b+1];
             if(end-begin>AvbdLocalWork::RowLimit)mWideNomination->tree.add(b,begin,end);
         }
         mWideNomination->prepare();
 }
 if(mStep.profile)mStep.packTicks=PxTime::getCurrentCounterValue()-mStep.backendStart;
 markPrepare(7);
 return !mLocalDomainFailed;
}

void AvbdDynamicsContext::releaseNpLifetime()
{
    PxBaseTask* npLifetime = mStep.npLifetime;
    mStep.npLifetime = NULL;
    if(npLifetime)
        npLifetime->removeReference();
}

void AvbdDynamicsContext::releaseLostTouchLifetime()
{
    PxBaseTask* lostTouchLifetime = mStep.lostTouchLifetime;
    mStep.lostTouchLifetime = NULL;
    if(lostTouchLifetime)
        lostTouchLifetime->removeReference();
}

AvbdDynamicsContext::StepStageStatus AvbdDynamicsContext::advanceStepPreparation()
{
    if(mStep.npLifetime)
    {
        while(mStep.hostCursor<mStep.hostRangeCount)
            if(!dispatchRowRanges(HostCollectStage,mStep.hostCursor,mStep.hostRangeCount,1)) return eSTAGE_YIELD;
        PxU32 budget=1;
        for(PxU32 i=0; i<mStep.hostRangeCount; ++i) budget=PxMax(budget,mHostRanges[i].budget);
        prepareCollectedBodies(budget,mStep.prepareCheckpoint);
        return eSTAGE_YIELD;
    }
    if(mStep.npPackCursor < mNpPackRanges.size())
    {
        while(mStep.npPackCursor < mNpPackRanges.size())
            if(!dispatchRowRanges(NpContactPackStage,mStep.npPackCursor,mNpPackRanges.size(),1)) return eSTAGE_YIELD;
        mNpPackRanges.clear();
    }
    if(mStep.materialPending || mStep.finishPhase != StepState::eFINISH_INIT)
        return eSTAGE_FINISH;
    if(mStep.jointRefreshPending && mStep.jointRefreshPhase == StepState::eJOINT_REFRESH_BEGIN_STEP)
    {
        while(mStep.jointRefreshCursor < mJoints.size())
            if(!dispatchRowRanges(JointRefreshStage,mStep.jointRefreshCursor,mJoints.size(),32)) return eSTAGE_YIELD;
        (void)finishParallelJointRefresh(true);
        mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_IDLE;
        if(mStep.profile)
        {
            const PxU64 now = PxTime::getCurrentCounterValue();
            mStep.prepareTicks[3] += now - mStep.prepareCheckpoint;
            mStep.prepareCheckpoint = now;
        }
    }
    if(mStep.packingRows)
    {
        while(mStep.surfaceCursor<mNodalShellMaterials.size() && !mLocalDomainFailed)
            if(!dispatchRowRanges(SurfacePackStage,mStep.surfaceCursor,mNodalShellMaterials.size(),AvbdLocalWork::RowLimit))return eSTAGE_YIELD;
        if(mLocalDomainFailed) return eSTAGE_FINISH;
        for(const auto& batch:mSurfaceBatches)
        {
            auto& cache=mIslandSurfaceCache[batch.cacheIndex];
            cache.packedStamp=cache.liveStamp;cache.packedBlock=cache.blockStart;
            cache.packedMaterial=batch.firstMaterial;cache.packedSupport=batch.firstSupport;cache.packedRows=batch.count;
        }
        if(mStep.hasParticleBlocks)
        {
            compileRowProgram();
            if(mLocalDomainFailed) return eSTAGE_FINISH;
            compileComponentBudgets();
            mStep.rowProgramValid = true;
        }
        for(PxU32 i = 0; i < mBodies.size(); ++i)
        {
            AvbdSolverBody& boundary = mBodies[i];
            if(boundary.isKinematic)
            {
                boundary.p = boundary.pHat;
                boundary.q = boundary.qHat;
            }
        }
        if(mStep.profile)
        {
            const PxU64 now=PxTime::getCurrentCounterValue();
            mStep.prepareTicks[4]+=now-mStep.prepareCheckpoint;
            mStep.prepareCheckpoint=now;
        }
        mStep.packingRows=false;
        mStep.preparingInertia=true;
    }
    if(mStep.preparingInertia)
    {
        while(mStep.impactCursor<mNodalImpactRows.size() && !mLocalDomainFailed)
            if(!dispatchLocalBatch(NodalImpactStage))return eSTAGE_YIELD;
        if(!mStep.warmStarted && !mLocalDomainFailed)
        {
            mStep.warmStarted=true;
            if(mStep.profile)mStep.warmStartTicks=PxTime::getCurrentCounterValue();
            prepareWarmChecks();
        }
        while(mStep.warmMaskCursor<mWarmFailureMasks.size() && !mLocalDomainFailed)
            if(!dispatchRowRanges(WarmCheckStage,mStep.warmMaskCursor,mWarmFailureMasks.size(),AvbdLocalWork::RowLimit/32))return eSTAGE_YIELD;
        if(mStep.contactCondPending)
        {
            while(mStep.contactCondCursor<mContactRowCount)
                if(!dispatchRowRanges(ContactConditionStage,mStep.contactCondCursor,mContactRowCount,256))return eSTAGE_YIELD;
            mStep.contactCondPending=false;
        }
        // preparingInertia clears after finishPrimalPreparation / Post-Warm JointRefreshStage
        if(mStep.jointRefreshPending && mStep.jointRefreshPhase == StepState::eJOINT_REFRESH_POST_WARM)
        {
            while(mStep.jointRefreshCursor < mJoints.size())
                if(!dispatchRowRanges(JointRefreshStage,mStep.jointRefreshCursor,mJoints.size(),32)) return eSTAGE_YIELD;
            (void)finishParallelJointRefresh(false);
            mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_IDLE;
            mStep.preparingInertia = false;
            if(mLocalDomainFailed || !finishPostWarmPreparation()) return eSTAGE_FINISH;
        }
        else
        {
            if(mLocalDomainFailed || !finishPrimalPreparation()){mStep.preparingInertia=false; return eSTAGE_FINISH;}
            if(mStep.contactCondPending)
            {
                while(mStep.contactCondCursor<mContactRowCount)
                    if(!dispatchRowRanges(ContactConditionStage,mStep.contactCondCursor,mContactRowCount,256))return eSTAGE_YIELD;
                mStep.contactCondPending=false;
                if(mLocalDomainFailed || !finishPrimalPreparation()){mStep.preparingInertia=false; return eSTAGE_FINISH;}
            }
            if(mStep.jointRefreshPending && mStep.jointRefreshPhase == StepState::eJOINT_REFRESH_POST_WARM)
            {
                while(mStep.jointRefreshCursor < mJoints.size())
                    if(!dispatchRowRanges(JointRefreshStage,mStep.jointRefreshCursor,mJoints.size(),32)) return eSTAGE_YIELD;
                (void)finishParallelJointRefresh(false);
                mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_IDLE;
                mStep.preparingInertia = false;
                if(mLocalDomainFailed || !finishPostWarmPreparation()) return eSTAGE_FINISH;
            }
            else
                mStep.preparingInertia=false;
        }
    }

    while(mStep.matchNodal && mStep.nominationCursor<nominationJobs() && !mLocalDomainFailed)
        if(!dispatchLocalBatch(NodalMatchStage))return eSTAGE_YIELD;
    while(mStep.matchNodal && mStep.loadCursor<mNodalContacts.size() && !mLocalDomainFailed)
        if(!dispatchLocalBatch(NodalLoadStage))return eSTAGE_YIELD;
    if(!mSheetPrograms.empty() && mStep.sheetIndex < mSheetPrograms.size() && !mLocalDomainFailed)
    {
        if(!dispatchSheetRanges())return eSTAGE_YIELD;
        if(mLocalDomainFailed || mStep.sheetOnly) return eSTAGE_FINISH;
    }
    return eSTAGE_CONTINUE;
}

AvbdDynamicsContext::StepStageStatus AvbdDynamicsContext::prepareIterationSweep()
{
    if (mStep.pointIterationLimit && !mStep.pointNetworkRetired &&
        mStep.iteration == mStep.pointIterationLimit)
        retirePointNetwork();
    bool particleRetiredNow = false;
    if (mStep.particleIterationLimit && !mStep.particlesRetired &&
        mStep.iteration == mStep.particleIterationLimit)
    {
        retireParticleBlocks();
        particleRetiredNow = mStep.particlesRetired;
    }
    if (mStep.useJointChebyshev && !mStep.pointNetworkRetired)
    {
        for (PxU32 i = 0; i < mBodies.size(); ++i)
        {
            mChebyPrevPrevPosScratch[i] = mChebyPrevPosScratch[i];
            mChebyPrevPrevRotScratch[i] = mChebyPrevRotScratch[i];
            mChebyPrevPosScratch[i] = mBodies[i].p;
            mChebyPrevRotScratch[i] = mBodies[i].q;
        }
    }
    // The step-start manifold is the DCD epoch. Recompiling hetero rows
    // mid-step at a crushed pose is a FRESH OGC slam onto both cores.
    bool primalTopologyChanged = false;
    if (mStep.hasParticleBlocks)
    {
        if (mStep.iteration == 0 || !mStep.jointRowsRefreshedAfterPrimal)
            primalTopologyChanged = refreshJointRows();
        else if (mStep.featherstoneCoupling && mStep.articLinkPoseMoved)
        {
            if (!refreshArticJointRowsInPlace())
                primalTopologyChanged = refreshJointRows();
        }
        mStep.jointRowsRefreshedAfterPrimal = false;
        mStep.articLinkPoseMoved = false;
    }
    primalTopologyChanged |= mRowProgram.rowOffsets.size() != mRows.size() + 1;
    const bool retire = mStep.iteration == mStep.nextBudgetBoundary;
    const bool colorsChanged = retire ||
        (mStep.iteration == 0 && !mStep.topologyCacheHit) || primalTopologyChanged || !mStep.rowProgramValid ||
        particleRetiredNow || (mStep.localBudget && !mLocalTranslationClosed.empty());
    if (!mStep.rowProgramValid || primalTopologyChanged)
    {
        if(mStep.iteration>0 && primalTopologyChanged)mLocalTranslationClosed.clear();
        compileRowProgram();
        if(mLocalDomainFailed) return eSTAGE_FINISH;
        mStep.rowProgramValid = true;
    }
    if (colorsChanged)
    {
        if(retire || (primalTopologyChanged && mStep.filteredDual)) retireCompletedComponents();
        compileBlockColors();
        bakeLocalColorTasks();
        if(mStep.iteration == 0 && !primalTopologyChanged && !mLocalDomainFailed && !mStep.localBudget)
            saveCompiledTopology();
        if(mStep.localBudget && !localCapability())
        {mLocalDomainFailed=1;return eSTAGE_FINISH;}
    }
    preparePrimalSweep();
    mStep.nextColor = 0;
    mStep.reverseColors=mStep.localBudget && mStep.hasParticleBlocks && !mStep.particlesRetired && !(mStep.featherstoneCoupling && !mJoints.empty()) &&
        ((mStep.incidencePrimal && !mNodalContacts.empty()) ||
        ((mStep.iteration+mIslandSoftLiveStamp)&1));
    if(mStep.reverseColors && mColorOffsets.size()>1)mStep.nextColor=mColorOffsets.size()-2;
    mStep.localCursor=mColorOffsets.empty()?0:localColorStart(mStep.nextColor);mStep.dualCursor=0;
    mStep.coarseSurface=0;mStep.coarseLevel=0;mStep.coarsePass=0;mStep.coarseColor=0;mStep.coarsePhase=0;
    mStep.sweepPrepared = true;
    return eSTAGE_CONTINUE;
}

AvbdDynamicsContext::StepStageStatus AvbdDynamicsContext::advancePostPrimalIteration(bool& outBreakLoop)
{
    outBreakLoop = false;
    if (mStep.iterPhase == StepState::eITER_FEATHERSTONE_STEP)
    {
        while (mStep.featherstoneCursor < mArticulationArray.size())
            if (!dispatchRowRanges(FeatherstoneStepStage, mStep.featherstoneCursor, mArticulationArray.size(), 1))
                return eSTAGE_YIELD;
        (void)finishFeatherstoneCouplingStep();
        ++mStep.iteration;
        mStep.sweepPrepared = false;
        mStep.iterPhase = StepState::eITER_PRIMAL;
        return eSTAGE_CONTINUE;
    }
    if (mStep.iterPhase == StepState::eITER_PRIMAL)
    {
        bool coupledDomainStationaryLocal = !mStep.hasParticleBlocks;
        mStep.iterPrimalStep = finishPrimalSweep(&coupledDomainStationaryLocal);
        if (mStep.stepProfile && mStep.stepPrimalStart)
        {
            mStep.stepPrimalTicks += PxTime::getCurrentCounterValue() - mStep.stepPrimalStart;
            mStep.stepPrimalStart = 0;
        }
        mStep.lastCoupledDomainStationary = coupledDomainStationaryLocal;
        const PxU32 startJoint = mStep.pointNetworkRetired ? mStep.retiredJointCount : 0;
        const bool noLargeArtics = !mStep.smallIslandsActive ? mArticJoints.empty() : !mStep.largeHasArtics;
        const PxU32 activeLargeJoints = mStep.smallIslandsActive ? mStep.largeJointCount :
            (mJoints.size() > startJoint ? mJoints.size() - startJoint : 0u);
        const bool canFuse = mStep.continuation && mStep.workers > 1 && !mStep.hasParticleBlocks &&
            noLargeArtics && activeLargeJoints >= 128u;
        if (canFuse)
        {
            if (mContactRowCount)
            {
                const bool skipSmall = mStep.smallIslandsActive;
                if (mStep.stepProfile) mStep.stepDualStart = PxTime::getCurrentCounterValue();
                if (mStep.pointNetworkRetired)
                {
                    for (PxU32 i = 0; i < mActiveContactRows.size(); ++i)
                        applyDualRange(mActiveContactRows[i], mActiveContactRows[i] + 1, skipSmall);
                }
                else if (mContactRowCount >= 512u)
                {
                    mStep.dualContactCursor = 0;
                    mStep.dualContactPending = true;
                }
                else
                    applyDualRange(0, mContactRowCount, skipSmall);
            }
            mStep.iterPhase = StepState::eITER_FUSED_CONTACT_DUAL;
        }
        else
        {
            if (mStep.stepProfile) mStep.stepRefreshStart = PxTime::getCurrentCounterValue();
            if (beginParallelJointRefresh(false, false))
                mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_ITER;
            else
                mStep.iterJointTopologyChanged = refreshJointRows();
            mStep.iterPhase = StepState::eITER_REFRESH_AND_DUAL;
        }
    }
    if (mStep.iterPhase == StepState::eITER_FUSED_CONTACT_DUAL)
    {
        if (mStep.dualContactPending)
        {
            while (mStep.dualContactCursor < mContactRowCount)
                if (!dispatchRowRanges(DualContactStage, mStep.dualContactCursor, mContactRowCount, 256))
                    return eSTAGE_YIELD;
            mStep.dualContactPending = false;
        }
        if (mStep.stepProfile && mStep.stepDualStart)
        {
            mStep.stepDualTicks += PxTime::getCurrentCounterValue() - mStep.stepDualStart;
            mStep.stepDualStart = 0;
        }
        if (mStep.stepProfile) mStep.stepRefreshStart = PxTime::getCurrentCounterValue();
        if (beginParallelJointRefresh(false, true))
        {
            mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_ITER;
            mStep.iterPhase = StepState::eITER_FUSED_REFRESH_DUAL;
        }
        else
        {
            mStep.iterJointTopologyChanged = refreshJointRows();
            if (mStep.stepProfile && mStep.stepRefreshStart)
            {
                mStep.stepRefreshTicks += PxTime::getCurrentCounterValue() - mStep.stepRefreshStart;
                mStep.stepRefreshStart = 0;
            }
            if (mStep.stepProfile) mStep.stepDualStart = PxTime::getCurrentCounterValue();
            const PxU32 rowBase = mStep.pointNetworkRetired ? mStep.retiredRowEnd : PxMax(mContactRowCount, mNativeMaterialEnd);
            applyDualRange(rowBase, mRows.size(), mStep.smallIslandsActive);
            writeJointDualState();
            mStep.iterPhase = StepState::eITER_POST_DUAL;
        }
    }
    if (mStep.iterPhase == StepState::eITER_FUSED_REFRESH_DUAL)
    {
        while (mStep.jointRefreshCursor < mJoints.size())
            if (!dispatchRowRanges(JointRefreshStage, mStep.jointRefreshCursor, mJoints.size(), 64))
                return eSTAGE_YIELD;
        mStep.iterJointTopologyChanged = finishParallelJointRefresh(false);
        mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_IDLE;
        if (mStep.stepProfile && mStep.stepRefreshStart)
        {
            mStep.stepRefreshTicks += PxTime::getCurrentCounterValue() - mStep.stepRefreshStart;
            mStep.stepRefreshStart = 0;
        }
        mStep.iterPhase = StepState::eITER_POST_DUAL;
    }
    if (mStep.iterPhase == StepState::eITER_REFRESH_AND_DUAL)
    {
        if (mStep.jointRefreshPending && mStep.jointRefreshPhase == StepState::eJOINT_REFRESH_ITER)
        {
            while (mStep.jointRefreshCursor < mJoints.size())
                if (!dispatchRowRanges(JointRefreshStage, mStep.jointRefreshCursor, mJoints.size(), 64))
                    return eSTAGE_YIELD;
            mStep.iterJointTopologyChanged = finishParallelJointRefresh(false);
            mStep.jointRefreshPhase = StepState::eJOINT_REFRESH_IDLE;
        }
        if (mStep.stepProfile && mStep.stepRefreshStart)
        {
            mStep.stepRefreshTicks += PxTime::getCurrentCounterValue() - mStep.stepRefreshStart;
            mStep.stepRefreshStart = 0;
        }
        if (mStep.stepProfile) mStep.stepDualStart = PxTime::getCurrentCounterValue();
        const PxU32 dualStartJoint = mStep.pointNetworkRetired ? mStep.retiredJointCount : 0;
        const bool parallelContactDual = mStep.continuation && mStep.workers > 1 && !mStep.hasParticleBlocks &&
            !mStep.pointNetworkRetired && mContactRowCount >= 512u;
        const bool parallelJointDual = mStep.continuation && mStep.workers > 1 && !mStep.hasParticleBlocks &&
            mJointRowOffsets.size() == mJoints.size() && (mJoints.size() >= dualStartJoint + 256u);
        if (parallelContactDual || parallelJointDual)
        {
            if (parallelContactDual)
            {
                mStep.dualContactCursor = 0;
                mStep.dualContactPending = true;
            }
            else if (mStep.pointNetworkRetired)
            {
                for (PxU32 i = 0; i < mActiveContactRows.size(); ++i)
                    applyDualRange(mActiveContactRows[i], mActiveContactRows[i] + 1);
            }
            else if (mContactRowCount)
                applyDualRange(0, mContactRowCount, mStep.smallIslandsActive);

            if (parallelJointDual)
            {
                mStep.dualJointCursor = dualStartJoint;
                mStep.dualPending = true;
            }
            else
            {
                const PxU32 rowBase = mStep.pointNetworkRetired ? mStep.retiredRowEnd : PxMax(mContactRowCount, mNativeMaterialEnd);
                if (rowBase < mRows.size())
                {
                    applyDualRange(rowBase, mRows.size(), mStep.smallIslandsActive);
                    writeJointDualState();
                }
            }
        }
        else
            applyDual();
        mStep.iterPhase = StepState::eITER_PARALLEL_DUAL_JOIN;
    }
    if (mStep.iterPhase == StepState::eITER_PARALLEL_DUAL_JOIN && mStep.dualContactPending)
    {
        while (mStep.dualContactCursor < mContactRowCount)
            if (!dispatchRowRanges(DualContactStage, mStep.dualContactCursor, mContactRowCount, 256))
                return eSTAGE_YIELD;
        mStep.dualContactPending = false;
    }
    if (mStep.iterPhase == StepState::eITER_PARALLEL_DUAL_JOIN && mStep.dualPending)
    {
        while (mStep.dualJointCursor < mJoints.size())
            if (!dispatchRowRanges(DualJointStage, mStep.dualJointCursor, mJoints.size(), 64))
                return eSTAGE_YIELD;
        mStep.dualPending = false;
        if (!mArticJoints.empty())
        {
            PxU32 cursor = mJoints.empty() ? PxMax(mContactRowCount, mNativeMaterialEnd) : (mJointRowOffsets.back() + mJoints.back().nbRows);
            if (cursor < mRows.size())
            {
                applyDualRange(cursor, mRows.size(), mStep.smallIslandsActive);
                for (PxU32 j = 0; j < mArticJoints.size(); ++j)
                {
                    AvbdArticJointSrc& src = mArticJoints[j];
                    for (PxU32 r = 0; r < src.nbRows && cursor < mRows.size(); ++r)
                    {
                        const AvbdRowConstRef& row = mRows[cursor++];
                        src.lambda[r] = row.scalar().lambda;
                        src.rho[r] = row.scalar().rho;
                    }
                }
            }
        }
    }
    if (mStep.stepProfile && mStep.stepDualStart)
    {
        mStep.stepDualTicks += PxTime::getCurrentCounterValue() - mStep.stepDualStart;
        mStep.stepDualStart = 0;
    }

    const bool coupledDomainStationary = mStep.lastCoupledDomainStationary;
    const PxReal primalNormalizedStep = mStep.iterPrimalStep;
    const bool jointTopologyChanged = mStep.iterJointTopologyChanged;
    ++mStep.rigidDualSweeps;

    if (mStep.useJointChebyshev && !mStep.pointNetworkRetired && mStep.iteration >= 2)
    {
        const PxReal chebyRho = (mAvbdConfig.chebyshevRho > 0.0f) ? mAvbdConfig.chebyshevRho : AVBD_JOINT_CHEBYSHEV_RHO;
        const bool adaptiveGuard = mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eENABLE_ADAPTIVE_CHEBYSHEV);
        mStep.chebyOmega = avbdNextChebyshevOmega(mStep.iteration, mStep.chebyOmega, chebyRho);
        for (PxU32 i = 0; i < mBodies.size(); ++i)
        {
            AvbdSolverBody &b = mBodies[i];
            if (b.invMass <= 0.0f || b.isKinematic || (mStep.hasPointNetwork && (i >= mPointBodyMask.size() || mPointBodyMask[i] != 2)))
                continue;
            avbdApplyChebyshevBodyStep(b, mChebyPrevPrevPosScratch[i], mChebyPrevPrevRotScratch[i], mStep.chebyOmega, adaptiveGuard, &mChebyPrevPosScratch[i]);
        }
    }
    if (jointTopologyChanged && (mTopologyCache.valid = false, true))
        mStep.rowProgramValid = false;
    if (mStep.contactJointClosure && !mStep.featherstoneCoupling && mStep.iteration + 1 >= mStep.minimumJointIterations)
    {
        bool hasSpringObjective = false;
        for(PxU32 ri = mStep.pointNetworkRetired ? mStep.retiredRowEnd : mContactRowCount; ri < mRows.size(); ++ri)
            if((mRows[ri].header().flags & (eAVBD_ROW_DRIVE | eAVBD_ROW_INACTIVE)) == eAVBD_ROW_DRIVE)
                hasSpringObjective = true;
        AvbdContactClosureAccum closure;
        const PxReal feasibilityTolerance =
            AVBD_NP_JOINT_CLOSURE_REL_TOL * PxMax(getLengthScale(), 1.0e-6f);
        const PxU32 npLimit = mStep.pointNetworkRetired ? mActiveContactRows.size() : mNpContactRowCount;
        for (PxU32 idx = 0; idx < npLimit; ++idx)
        {
            const PxU32 ri = mStep.pointNetworkRetired ? mActiveContactRows[idx] : idx;
            if (ri >= mNpContactRowCount) continue;
            const AvbdRowConstRef& row = mRows[ri];
            if(pointRowRetired(row.header().bodyA, row.header().bodyB)) continue;
            avbdAccumulateNpContactClosure(row, mBodies, getLengthScale(), closure);
        }
        if (avbdIsContactJointSweepConverged(closure, hasSpringObjective, primalNormalizedStep, feasibilityTolerance))
            ++mStep.convergedContactJointSweeps;
        else
            mStep.convergedContactJointSweeps = 0;
        if (mStep.convergedContactJointSweeps >= 2)
        {
            mStep.contactJointConverged = true;
            if (!mStep.requiresDomainClosure)
            {
                outBreakLoop = true;
                return eSTAGE_CONTINUE;
            }
        }
    }
    if (mStep.requiresDomainClosure && mStep.iteration + 1 >= mStep.minimumIterations)
    {
        if (!jointTopologyChanged && coupledDomainStationary && primalNormalizedStep <= 1.0f)
            ++mStep.convergedHeterogeneousSweeps;
        else
            mStep.convergedHeterogeneousSweeps = 0;
        if (mStep.convergedHeterogeneousSweeps >= 2)
        {
            if (mStep.contactJointConverged)
            {
                outBreakLoop = true;
                return eSTAGE_CONTINUE;
            }
        }
    }
    if (mStep.featherstoneCoupling)
    {
        const PxU32 nbArtics = mArticulationArray.size();
        const bool allowSnap = (mStep.iteration + 1 < mStep.iterationLimit);
        if (mStep.continuation && mStep.workers > 1 && nbArtics >= 4u &&
            mFeatherstoneSelfLoopRows.empty() && mFeatherstoneSelfContactRows.empty() &&
            mFeatherstoneScratch.articBodyOffsets.size() == nbArtics + 1u)
        {
            if (mFeatherstoneTreeOmega.size() < nbArtics)
            {
                mFeatherstoneTreeOmega.clear();
                mFeatherstoneTreeOmega.resize(nbArtics, 0.75f);
            }
            mFeatherstoneScratch.stepAnyApplied = 0;
            mFeatherstoneScratch.stepAnyPoseMoved = 0;
            mFeatherstoneScratch.stepAnyScaleBoosted = 0;
            mStep.featherstoneCursor = 0;
            mStep.featherstoneAllowSnap = allowSnap;
            mStep.iterPhase = StepState::eITER_FEATHERSTONE_STEP;
            while (mStep.featherstoneCursor < nbArtics)
                if (!dispatchRowRanges(FeatherstoneStepStage, mStep.featherstoneCursor, nbArtics, 1))
                    return eSTAGE_YIELD;
            (void)finishFeatherstoneCouplingStep();
        }
        else
            stepFeatherstoneCoupling(allowSnap);
    }
    ++mStep.iteration;
    mStep.sweepPrepared = false;
    mStep.iterPhase = StepState::eITER_PRIMAL;
    return eSTAGE_CONTINUE;
}

static PX_FORCE_INLINE void waitForAvbdCoopDone(volatile PxI32* donePtr, PxI32 target)
{
    if(*donePtr >= target)
        return;
    PxU32 count = 30000u;
    for(;;)
    {
        while(*donePtr < target)
        {
            if(--count == 0u)
                break;
#if PX_X64
            _mm_pause();
#elif PX_A64 && (PX_GCC_FAMILY || PX_CLANG)
            __asm__ __volatile__("yield");
#endif
        }
        if(*donePtr >= target)
            return;
        PxThread::yield();
        count = 10000u;
    }
}

void AvbdDynamicsContext::runMaterialColoredSpinWorker()
{
    auto& p = mContactMaterial;
    AvbdMaterialRow* states = mMaterialRowsScratch.begin();
    const PxU32 nbWaves = p.offsets.size() - 1u;
    const PxU32 totalColoredJobs = p.coloredJobs();
    const PxU32 slotsPerIter = nbWaves + 1u;
    const PxU32 firstPhase = p.coloredHasBounce ? 0u : 1u;

    for(PxU32 phase = firstPhase; phase < 2u; ++phase)
    {
        const bool phaseFriction = (phase != 0u);
        const PxU32 phaseBase = phase * AVBD_MATERIAL_MAX_ITERS * slotsPerIter;
        PxU32 nextCheck = 1u;

        for(PxU32 iter = 0; iter < AVBD_MATERIAL_MAX_ITERS; ++iter)
        {
            const PxU32 iterBase = phaseBase + iter * slotsPerIter;
            AvbdMaterialCoopSlot& resSlot = p.coopSlots[iterBase + nbWaves];
            for(PxU32 w = 0; w < nbWaves; ++w)
            {
                const PxU32 waveBegin = p.offsets[w];
                const PxU32 waveEnd = p.offsets[w + 1u];
                const PxU32 nJobs = waveEnd - waveBegin;
                if(!nJobs)
                    continue;
                AvbdMaterialCoopSlot& s = p.coopSlots[iterBase + w];
                for(;;)
                {
                    const PxI32 idx = PxAtomicAdd(&s.cursor, 1) - 1;
                    if(idx >= PxI32(nJobs))
                        break;
                    const PxU32 jobIdx = waveBegin + PxU32(idx);
                    AvbdMaterialBatch args = { p, states, jobIdx, jobIdx + 1u, AvbdMaterialBatch::Update, phaseFriction, false, false };
                    mKernels.launch(AVBD_CONTACT_MATERIAL_BATCH, &args);
                    const PxI32 bits = (args.anyChanged ? 1 : 0) | (args.largeStep ? 2 : 0);
                    if(bits && (resSlot.flag & bits) != bits)
                        PxAtomicOr(&resSlot.flag, bits);
                    PxMemoryBarrier();
                    PxAtomicAdd(&s.done, 1);
                }
                waitForAvbdCoopDone(&s.done, PxI32(nJobs));
            }

            // Exact zero-change certification: if no impulse changed across all waves
            // in this sweep, the phase is already at an exact KKT fixed point.
            const PxI32 sweepFlags = resSlot.flag;
            if((sweepFlags & 1) == 0)
                break;

            const PxU32 completed = iter + 1u;
            if(completed == nextCheck)
            {
                if(completed == AVBD_MATERIAL_MAX_ITERS && !p.measureFinal)
                    break;
                if((sweepFlags & 2) != 0 && completed < AVBD_MATERIAL_MAX_ITERS)
                {
                    nextCheck = PxMin(AVBD_MATERIAL_MAX_ITERS, PxMax(1u, 2u * completed));
                    continue;
                }
                for(;;)
                {
                    const PxI32 idx = PxAtomicAdd(&resSlot.cursor, 1) - 1;
                    if(idx >= PxI32(totalColoredJobs))
                        break;
                    const PxU32 jobIdx = PxU32(idx);
                    AvbdMaterialBatch args = { p, states, jobIdx, jobIdx + 1u, AvbdMaterialBatch::Residual, phaseFriction, false, false };
                    mKernels.launch(AVBD_CONTACT_MATERIAL_BATCH, &args);
                    PxMemoryBarrier();
                    PxAtomicAdd(&resSlot.done, 1);
                }
                waitForAvbdCoopDone(&resSlot.done, PxI32(totalColoredJobs));
                AvbdMaterialResidual residual;
                for(PxU32 j = 0; j < totalColoredJobs; ++j)
                    residual.include(p.jobs[j].residual.error, p.jobs[j].residual.scale);
                if(completed == AVBD_MATERIAL_MAX_ITERS || residual.converged())
                    break;
                nextCheck = PxMin(AVBD_MATERIAL_MAX_ITERS, PxMax(1u, 2u * completed));
            }
        }
    }
}

void AvbdDynamicsContext::runRigidColorSpinWorker()
{
    const PxReal invH2 = mDt > 0.0f ? 1.0f / (mDt * mDt) : 3600.0f;
    const PxU32 iterLimit = mStep.iterationLimit;
    const PxU32 nbColors = mColorOffsets.size() - 1u;
    const PxU32 slotsPerIter = nbColors + 1u;
    const PxU32 nbContacts = mContactRowCount;
    const bool skipSmall = mStep.smallIslandsActive;
    const PxU32* colorOffsets = mColorOffsets.begin();
    const PxU32* colorBlocks = mColorBlocks.begin();
    AvbdMaterialCoopSlot* slots = mRigidSpinSlots.begin();

    for(PxU32 iter = 0; iter < iterLimit; ++iter)
    {
        const PxU32 iterBase = iter * slotsPerIter;
        for(PxU32 c = 0; c < nbColors; ++c)
        {
            const PxU32 cBegin = colorOffsets[c];
            const PxU32 cCount = colorOffsets[c + 1u] - cBegin;
            if(!cCount)
                continue;
            AvbdMaterialCoopSlot& s = slots[iterBase + c];
            const PxU32 chunk = 4u;
            for(;;)
            {
                const PxI32 start = PxAtomicAdd(&s.cursor, PxI32(chunk)) - PxI32(chunk);
                if(start >= PxI32(cCount))
                    break;
                const PxU32 lo = PxU32(start);
                const PxU32 hi = PxMin(lo + chunk, cCount);
                for(PxU32 k = lo; k < hi; ++k)
                {
                    const PxU32 blockIdx = colorBlocks[cBegin + k];
                    const PxU32 bi = mBlocks[blockIdx].objectIndex;
                    const PxVec3 before = mBodies[bi].p;
                    const PxQuat rotation = mBodies[bi].q;
                    mPrimalSteps[blockIdx] = solvePrimalRigidBlock(bi, invH2);
                    if(mBodies[bi].p != before || !(mBodies[bi].q == rotation))
                        mPrimalChangedIteration[blockIdx] = iter + 1u;
                }
                PxMemoryBarrier();
                PxAtomicAdd(&s.done, PxI32(hi - lo));
            }
            waitForAvbdCoopDone(&s.done, PxI32(cCount));
        }

        if(nbContacts > 0u)
        {
            const bool writeWarm = (iter + 1u >= iterLimit);
            AvbdMaterialCoopSlot& ds = slots[iterBase + nbColors];
            const PxU32 chunk = 128u;
            for(;;)
            {
                const PxI32 start = PxAtomicAdd(&ds.cursor, PxI32(chunk)) - PxI32(chunk);
                if(start >= PxI32(nbContacts))
                    break;
                const PxU32 lo = PxU32(start);
                const PxU32 hi = PxMin(lo + chunk, nbContacts);
                applyDualRangeFastRigid(lo, hi, skipSmall, writeWarm);
                PxMemoryBarrier();
                PxAtomicAdd(&ds.done, PxI32(hi - lo));
            }
            waitForAvbdCoopDone(&ds.done, PxI32(nbContacts));
        }
    }
}

void AvbdDynamicsContext::advancePrimal()
{
    finishLocalProfileWave();
    const StepStageStatus prepStatus = advanceStepPreparation();
    if(prepStatus == eSTAGE_YIELD)
        return;
    if(prepStatus == eSTAGE_FINISH)
    {
        finishStep();
        return;
    }

    if(mStep.rigidSpinPending)
    {
        mStep.rigidSpinPending = false;
        mStep.iteration = mStep.iterationLimit;
        mStep.rigidDualSweeps += mStep.iterationLimit;
        mStep.sweepPrepared = false;
        mStep.nextColor = mColorOffsets.empty() ? 0u : (mColorOffsets.size() - 1u);
        if(mStep.stepProfile && mStep.stepPrimalStart)
        {
            mStep.stepPrimalTicks += PxTime::getCurrentCounterValue() - mStep.stepPrimalStart;
            mStep.stepPrimalStart = 0;
        }
    }

    while ((mStep.iteration < mStep.iterationLimit ||
        (mStep.localBudget && mStep.queryCursor<mContactRowCount+mNodalContacts.size())) && !mLocalDomainFailed)
    {
        if(mStep.sheetOnly) { break; }
        if(mStep.localBudget && mStep.iteration==mStep.iterationLimit)
        {if(!dispatchLocalBatch(2))return;continue;}
        if (!mStep.sweepPrepared)
        {
            const StepStageStatus sweepPrep = prepareIterationSweep();
            if(sweepPrep == eSTAGE_FINISH)
            {
                if(mLocalDomainFailed) { finishStep(); return; }
                break;
            }
            if(sweepPrep == eSTAGE_YIELD)
                continue;
        }
        if (mStep.iteration >= mStep.iterationLimit)
            break;
        if (mStep.stepProfile && mStep.pointInterfaceCursor < mStep.pointInterfaceEnd && !mStep.stepPointIfStart)
            mStep.stepPointIfStart = PxTime::getCurrentCounterValue();
        while (mStep.pointInterfaceCursor < mStep.pointInterfaceEnd)
            if (!dispatchRowRanges(PointInterfaceStage, mStep.pointInterfaceCursor, mStep.pointInterfaceEnd, 8))
                return;
        if (mStep.stepProfile && mStep.stepPointIfStart)
        {
            mStep.stepPointIfTicks += PxTime::getCurrentCounterValue() - mStep.stepPointIfStart;
            mStep.stepPointIfStart = 0;
        }
        if (mLocalDomainFailed)
            break;
        if(mStep.localBudget)
        {
            while(mStep.incidencePrimal && mStep.historyCursor<incidenceHistoryEnd(true))
                if(!dispatchLocalBatch(IncidenceHistoryStage))return;
            while(mStep.incidencePrimal && mStep.coarsePhase==0)
                if(!dispatchCoarseMembrane())return;
            if(mColorTasks && mColorTasks->unified && mColorTasks->unified->available &&
                mLoopColors.empty() && mStep.nextColor+1<mColorOffsets.size())
                if(!dispatchUnifiedPrimal())return;
            while(mStep.nextColor+1<mColorOffsets.size() && !mLocalDomainFailed)
            {
                const auto color=mStep.nextColor;
                if(color+1<mLoopColors.size() && mLoopColors[color]<mLoopColors[color+1])
                {
                    const auto start=mLoopColors[color],stop=mLoopColors[color+1];
                    if(mStep.stepProfile && !mStep.stepPrimalStart)mStep.stepPrimalStart=PxTime::getCurrentCounterValue();
                    while(start+mLoopCursor<stop)
                    {
                        const auto& w=mLoopWaves[start+mLoopCursor++];
                        if(!dispatchReadyWave(w))return;
                    }
                    if(mLocalDomainFailed)break;
                    for(PxU32 i=mLoopOwnerOffsets[color];i<mLoopOwnerOffsets[color+1];++i)
                    {
                        const PxU32 root=mLoopOwners[i];
                        if(!mLoopScratch[mRigidGroups[root].loopSlot]->wholeLoopJob)
                            solvePrimalBlock(root);
                    }
                    if(mStep.stepProfile && mStep.stepPrimalStart){mStep.stepPrimalTicks+=PxTime::getCurrentCounterValue()-mStep.stepPrimalStart;mStep.stepPrimalStart=0;}
                    mLoopCursor=0;
                    if(mStep.reverseColors)
                        mStep.nextColor=mStep.nextColor?mStep.nextColor-1:mColorOffsets.size()-1;
                    else ++mStep.nextColor;
                    mStep.localCursor=localColorStart(mStep.nextColor);
                    continue;
                }
                if(mStep.localCursor<localColorStart(mStep.nextColor+1))
                {if(!dispatchLocalBatch(false))return;continue;}
                if(!dispatchLocalWork())return;
                if(mLocalDomainFailed)break;
                if(mStep.reverseColors)
                    mStep.nextColor=mStep.nextColor?mStep.nextColor-1:mColorOffsets.size()-1;
                else ++mStep.nextColor;
                mStep.localCursor=localColorStart(mStep.nextColor);
            }
            if(mLocalDomainFailed)break;
            if(mStep.dualCursor==0 && mStep.hasParticleBlocks && !mStep.particlesRetired)
                balanceLocalMomentum();
            if(mStep.particlesRetired)
            {
                const PxU64 dt0 = mStep.stepProfile ? PxTime::getCurrentCounterValue() : 0;
                if(mContactRowCount > 0)
                    applyDualRange(0, mContactRowCount);
                if(mStep.stepProfile) mStep.stepDualTicks += PxTime::getCurrentCounterValue() - dt0;
            }
            else if(mStep.dualCursor<localDualRows())
            {if(!dispatchLocalBatch(true))return;continue;}
            traceLocalMomentum("primal");
            if(mStep.featherstoneCoupling && mNpDomainMode==0 && !mJoints.empty())
            {
                const PxU64 rt0 = mStep.stepProfile ? PxTime::getCurrentCounterValue() : 0;
                if(refreshJointRows())mStep.rowProgramValid=false;
                const PxU64 dt0 = mStep.stepProfile ? PxTime::getCurrentCounterValue() : 0;
                if(mStep.stepProfile) mStep.stepRefreshTicks += dt0 - rt0;
                const PxU32 jointBase = PxMax(mContactRowCount, mNativeMaterialEnd);
                applyDualRange(jointBase, mRows.size());
                writeJointDualState();
                const PxU64 ft0 = mStep.stepProfile ? PxTime::getCurrentCounterValue() : 0;
                if(mStep.stepProfile) mStep.stepDualTicks += ft0 - dt0;
                mStep.articLinkPoseMoved = stepFeatherstoneCoupling(mStep.iteration+1<mStep.iterationLimit);
                if(mStep.stepProfile) mStep.stepPointIfTicks += PxTime::getCurrentCounterValue() - ft0;
                mStep.jointRowsRefreshedAfterPrimal = true;
                ++mStep.iteration;mStep.sweepPrepared=false;
                continue;
            }
            writeJointDualState();
            if(mStep.featherstoneCoupling)
                mStep.articLinkPoseMoved = stepFeatherstoneCoupling(mStep.iteration+1<mStep.iterationLimit && mNpDomainMode==0);
            ++mStep.iteration;mStep.sweepPrepared=false;
            if(refreshJointRows())mStep.rowProgramValid=false;
            mStep.jointRowsRefreshedAfterPrimal = true;
            mStep.articLinkPoseMoved = false;
            continue;
        }
        if (mStep.stepProfile && !mStep.stepPrimalStart && mStep.nextColor + 1 < mColorOffsets.size())
            mStep.stepPrimalStart = PxTime::getCurrentCounterValue();

        // Cooperative single-dispatch rigid primal+dual spin wave: collapses
        // nbIters * (nbColors + 1) OS dispatcher barriers into 1 single task wave
        // for pure rigid contact islands (e.g. dense_pile_512).
        if (!mStep.hasParticleBlocks && mJoints.empty() && mArticJoints.empty() &&
            !mStep.featherstoneCoupling && mLoopColors.empty() && mRigidGroups.empty() &&
            !mStep.useJointChebyshev && !mStep.pointNetworkRetired &&
            !mStep.contactJointClosure && !mStep.requiresDomainClosure &&
            mStep.continuation && mStep.workers > 1 && mStep.iteration == 0 &&
            mStep.iterationLimit > 0 && mColorOffsets.size() >= 2 &&
            mColorBlocks.size() >= 64u && mContactRowCount <= mNpContactRowCount)
        {
            const PxU32 nbColors = mColorOffsets.size() - 1u;
            PxU32 maxColorWidth = 0u;
            for (PxU32 c = 0; c < nbColors; ++c)
                maxColorWidth = PxMax(maxColorWidth, mColorOffsets[c + 1u] - mColorOffsets[c]);
            const PxU32 idealLanes = PxMax(maxColorWidth / 8u, mContactRowCount / 256u);
            const PxU32 nbLanes = PxMin(mStep.workers, PxClamp(idealLanes, 1u, PxU32(AvbdCpuBatch::TaskLimit)));
            if (nbLanes >= 2u)
            {
                const PxU32 totalSlots = mStep.iterationLimit * (nbColors + 1u) + 4u;
                mRigidSpinSlots.resizeUninitialized(totalSlots);
                PxMemZero(mRigidSpinSlots.begin(), size_t(totalSlots) * sizeof(AvbdMaterialCoopSlot));
                mStep.rigidSpinPending = true;
                PxU32 starts[AvbdCpuBatch::TaskLimit], stops[AvbdCpuBatch::TaskLimit];
                for (PxU32 l = 0; l < nbLanes; ++l) { starts[l] = l; stops[l] = l + 1u; }
                if (!submitLocalWave(RigidColorSpinStage, nbLanes, starts, stops))
                    return;
                mStep.rigidSpinPending = false;
                mStep.iteration = mStep.iterationLimit;
                mStep.rigidDualSweeps += mStep.iterationLimit;
                mStep.sweepPrepared = false;
                mStep.nextColor = nbColors;
                if (mStep.stepProfile && mStep.stepPrimalStart)
                {
                    mStep.stepPrimalTicks += PxTime::getCurrentCounterValue() - mStep.stepPrimalStart;
                    mStep.stepPrimalStart = 0;
                }
                break;
            }
        }

        while (mStep.nextColor + 1 < mColorOffsets.size())
        {
            const PxU32 begin = mColorOffsets[mStep.nextColor], end = mColorOffsets[mStep.nextColor + 1];
            const auto color=mStep.nextColor;
            if(color+1<mLoopColors.size() && mLoopColors[color]<mLoopColors[color+1])
            {
                const auto start=mLoopColors[color],stop=mLoopColors[color+1];
                while(start+mLoopCursor<stop)
                {
                    const auto& w=mLoopWaves[start+mLoopCursor++];
                    if(!dispatchReadyWave(w))return;
                }
                if(mLocalDomainFailed)break;
                for (PxU32 i = mLoopOwnerOffsets[color]; i < mLoopOwnerOffsets[color + 1]; ++i)
                {
                    const PxU32 root = mLoopOwners[i];
                    if (!mLoopScratch[mRigidGroups[root].loopSlot]->wholeLoopJob)
                        solvePrimalBlock(root);
                }
                mLoopCursor=0;++mStep.nextColor;continue;
            }
            ++mStep.nextColor;
            const PxU32 minimumBlocksPerTask = (!mJoints.empty() || mStep.featherstoneCoupling || !mArticJoints.empty()) ? 6u : 16u;
            const PxU32 count = PxMin(mStep.workers, (end - begin) / minimumBlocksPerTask);
            if (mStep.continuation && count > 1)
            {
                if (!mColorContinuation)
                    mColorContinuation = PX_NEW(AvbdAdvanceTask)(*this, mContextID);
                AvbdAdvanceTask *next = mColorContinuation;
                next->reserveWave(*mStep.continuation->getTaskManager(), count);
                mColorCursor = PxI32(begin);
                mColorEnd = end;
                while (mBlockTasks.size() + 1 < count)
                    mBlockTasks.pushBack(PX_NEW(AvbdBlockSolveTask)(*this, mContextID));
                for (PxU32 i = 0; i + 1 < count; ++i)
                {
                    AvbdBlockSolveTask *task = mBlockTasks[i];
                    task->local=false;task->coarse=false;
                    task->submitDirect(*next);
                    ++mStep.submittedTasks;
                }
                solvePrimalBatch();
                if(next->completeInline())
                    continue;
                return;
            }
            for (PxU32 i = begin; i < end; ++i)
                solvePrimalBlock(mColorBlocks[i]);
        }
        bool breakLoop = false;
        if (advancePostPrimalIteration(breakLoop) == eSTAGE_YIELD)
            return;
        if (breakLoop)
            break;
    }
    if (mStep.smallIslandsPending && !mLocalDomainFailed)
    {
        if (mStep.smallIslandCursor == 0 && mStep.iteration == 0 && mStep.iterationLimit == 0)
            preparePrimalSweep();
        while (mStep.smallIslandCursor < mSmallIslands.size())
            if (!dispatchRowRanges(IslandSolveStage, mStep.smallIslandCursor, mSmallIslands.size(), 1))
                return;
        mStep.smallIslandsPending = false;
        if (mIslandTopologyFallback)
            finishFallbackSmallIslands();
    }
    finishStep();
}

void AvbdDynamicsContext::finishStep()
{
    if(mStep.finishPhase == StepState::eFINISH_JOINTS_JOIN)
    {
        while(mStep.finishJointCursor < mJoints.size())
            if(!dispatchRowRanges(FinishJointsStage, mStep.finishJointCursor, mJoints.size(), 64)) return;
        mStep.fusedDualDirty = false;
        if(mJointBroken)
        {
            Cm::PinnableArray<ConstraintWriteback>& pool = getConstraintWriteBackPool();
            for(PxU32 j = 0; j < mJoints.size(); ++j)
            {
                const AvbdJointSrc& src = mJoints[j];
                if(src.constraint && src.constraint->index < pool.size() && pool[src.constraint->index].broken)
                {
                    if(src.bodyA < mBodies.size()) mReleasedRigidBodies.pushBack(src.bodyA);
                    if(src.bodyB < mBodies.size()) mReleasedRigidBodies.pushBack(src.bodyB);
                }
            }
        }
        mStep.finishPhase = StepState::eFINISH_VELOCITIES;
    }
    if(mStep.finishPhase == StepState::eFINISH_BODIES_JOIN)
    {
        while(mStep.finishBodyCursor < mBodies.size())
            if(!dispatchRowRanges(FinalizeBodiesStage, mStep.finishBodyCursor, mBodies.size(), 64)) return;
        mStep.finishPhase = StepState::eFINISH_DONE;
    }
    if(!mStep.materialPending && mStep.finishPhase == StepState::eFINISH_INIT)
    {
	    if (mStep.stepProfile) mStep.stepFinishStart = PxTime::getCurrentCounterValue();
	    if(!mLocalDomainFailed && mStep.requiresDomainClosure && !mStep.lastCoupledDomainStationary)
	    {
	        requestStepRecovery();
	    }
		// The last solverPrep may change row count at the iteration boundary too.
		// Velocity ownership must consume the final support program, even when
		// there is no following primal sweep to rebuild it.
		if(!mLocalDomainFailed && !mStep.rowProgramValid)
			compileRowProgram();
		if(!mLocalDomainFailed && mStep.needsRecovery)
			recoverLocalComponents();
		if (mLocalDomainFailed)
		{
			mTopologyCache.valid = false;
			if(mStep.usesCommonStepContract())
			{
				// Rejected backend iterates must not seed a later physical epoch.
				mContactWarm.clear();mNodalFriction.clear();
				for(auto row:mRows)if(row.hasScalar()){row.scalar().lambda=0;if(row.header().flags&eAVBD_ROW_CONTACT)row.scalar().c.lambdaT0=row.scalar().c.lambdaT1=0;}
				writeJointDualState();
				if(mStep.config.commonStats)
					std::fprintf(stderr,"[AVBD_COMMON_FRAME] status=REJECTED poseForcePublications=0 bdf=0\n");
			}
			PxGetFoundation().error(
			    PxErrorCode::eINVALID_OPERATION, PX_FL,
			    mStep.config.strictStep && mStep.needsRecovery ?
			    "AVBD strict fixture rejected an unverified contact/material step." :
			    "AVBD encountered invalid solver data or an unsupported configuration. Step not published.");
			goto complete;
		}
		if(!mJoints.empty() && mStep.continuation && mStep.workers > 1 && !mStep.hasParticleBlocks &&
		   mJointRowOffsets.size() == mJoints.size() && mJoints.size() >= 256u)
		{
			mJointBroken = 0;
			mStep.finishJointCursor = 0;
			mStep.finishPhase = StepState::eFINISH_JOINTS_JOIN;
			while(mStep.finishJointCursor < mJoints.size())
				if(!dispatchRowRanges(FinishJointsStage, mStep.finishJointCursor, mJoints.size(), 64)) return;
			mStep.fusedDualDirty = false;
			if(mJointBroken)
			{
				Cm::PinnableArray<ConstraintWriteback>& pool = getConstraintWriteBackPool();
				for(PxU32 j = 0; j < mJoints.size(); ++j)
				{
					const AvbdJointSrc& src = mJoints[j];
					if(src.constraint && src.constraint->index < pool.size() && pool[src.constraint->index].broken)
					{
						if(src.bodyA < mBodies.size()) mReleasedRigidBodies.pushBack(src.bodyA);
						if(src.bodyB < mBodies.size()) mReleasedRigidBodies.pushBack(src.bodyB);
					}
				}
			}
			mStep.finishPhase = StepState::eFINISH_VELOCITIES;
		}
		else
		{
			if(mStep.fusedDualDirty) writeJointDualState();
			writeJointConstraintWriteback();
			mStep.finishPhase = StepState::eFINISH_VELOCITIES;
		}
    }
    if(!mStep.materialPending && mStep.finishPhase == StepState::eFINISH_VELOCITIES)
    {
		if(mStep.usesCommonStepContract())
		{
            for(PxU32 i=mNpContactRowCount;i<mRows.size();++i)
            {
                const auto row=mRows[i];
                if(row.hasScalar() && row.scalar().reactionOutput)
                    *row.scalar().reactionOutput=-row.scalar().lambda;
            }
		}
		if(mStep.featherstoneCoupling)
			finalizeFeatherstoneCoupling();
		if (mStep.hasParticleBlocks || !mSheetPrograms.empty())
			prepareDeformableVelocities(mDt);
		// Prescribed supports have no writable rigid velocity components.
        // Their compact surface table has no general rigid incidence graph.
        if(!mStep.sheetOnly) prepareRigidVelocities(mDt);
    }
    if(mStep.materialPending)
    {
        if(!advanceContactMaterial()) return;
        publishContactMaterial();
        mStep.materialPending=false;
    }
	if(mStep.finishPhase != StepState::eFINISH_DONE) { applyHeterogeneousContactMaterial();
    publishNpContactImpulses();
	traceLocalMomentum("velocity",true);
	if(mStep.continuation && mStep.workers > 1 && !mStep.hasParticleBlocks && mArticJoints.empty() && mBodies.size() >= 256u)
	{
		mStep.finishBodyCursor = 0;
		mStep.finishPhase = StepState::eFINISH_BODIES_JOIN;
		while(mStep.finishBodyCursor < mBodies.size())
			if(!dispatchRowRanges(FinalizeBodiesStage, mStep.finishBodyCursor, mBodies.size(), 64)) return;
		mStep.finishPhase = StepState::eFINISH_DONE;
	}
	else
	{
		finalizeRigidBodies(mDt);
		mStep.finishPhase = StepState::eFINISH_DONE;
	}
	}
	if (mStep.stepProfile && mStep.stepFinishStart)
	{
		mStep.stepFinishTicks += PxTime::getCurrentCounterValue() - mStep.stepFinishStart;
		mStep.stepFinishStart = 0;
	}
	if (mStep.hasParticleBlocks)
		finalizeDeformableBlocks(mDt);
	if (!mStep.hasParticleBlocks && !mSheetPrograms.empty())
		finalizeDeformableBlocks(mDt);
	if(mStep.usesCommonStepContract() && mStep.config.commonStats)
		std::fprintf(stderr,"[AVBD_COMMON_FRAME] status=ACCEPTED poseForcePublications=1 bdf=1 stationary=%u iterations=%u\n",
			unsigned(mStep.lastCoupledDomainStationary),mStep.iteration);
complete:
    mStep.finishPhase = StepState::eFINISH_INIT;
    if(mLocalWork)mLocalWork->active=false;
    const PxU64 profileEnd=mStep.profile?PxTime::getCurrentCounterValue():0;
    if(mStep.stepProfile)
    {
        const auto& frequency=PxTime::getBootCounterFrequency();
        const double ms=double(frequency.mNumerator)/double(frequency.mDenominator)*1.e-5;
        std::fprintf(stderr,"[AVBD_STEP_PROFILE] workers=%u bodies=%u joints=%u contacts=%u rows=%u iters=%u totalMs=%.4f collectMs=%.4f jointSrcMs=%.4f contactMs=%.4f initRefMs=%.4f packMs=%.4f warmMs=%.4f rowProgMs=%.4f colorMs=%.4f pointIfMs=%.4f primalMs=%.4f iterRefMs=%.4f dualMs=%.4f finishMs=%.4f\n",
            mStep.workers,mBodies.size(),mJoints.size(),mContactRowCount,mRows.size(),mStep.iteration,
            (profileEnd-mStep.backendStart)*ms,mStep.prepareTicks[0]*ms,mStep.prepareTicks[1]*ms,mStep.prepareTicks[2]*ms,
            mStep.prepareTicks[3]*ms,mStep.prepareTicks[4]*ms,mStep.prepareTicks[5]*ms,mStep.prepareTicks[6]*ms,
            mStep.colorTicks*ms,mStep.stepPointIfTicks*ms,mStep.stepPrimalTicks*ms,mStep.stepRefreshTicks*ms,
            mStep.stepDualTicks*ms,mStep.stepFinishTicks*ms);
    }
    if(mStep.sheet && (mStep.config.surfaceStats || mStep.config.commonStats))
    {
        const AvbdSurfaceProgram& sheet=*mStep.sheet;
        std::fprintf(stderr,"[AVBD_CPU_SURFACE] vertices=%u faces=%u materialRows=%u colors=%u "
            "rigidRows=%u pairs=%llu features=%u planes=%u invalid=%u iterations=%u workers=%u tasks=%u status=%s\n",
            sheet.table.count,sheet.table.faces,sheet.cook.elements.size(),sheet.table.colors,
            sheet.rowCount,sheet.pairCount,sheet.featureCount,sheet.planeCount,sheet.diagnostics[3],
            mStep.iteration,mStep.workers,mStep.submittedTasks,mLocalDomainFailed?"REJECTED":"ACCEPTED");
    }
    if(!mStep.sheet && mStep.localBudget && mStep.config.commonStats)
    {
        PxU32 particles=0;for(const auto& block:mBlocks)particles+=block.type==eAVBD_BLOCK_PARTICLE3;
        std::fprintf(stderr,"[AVBD_BLOCK_DOF] rigid6=%u particle3=%u physicalDof=%u nodalSolves=%d nodalScalarBytes=%u nodalMaterialRows=%u mixedContactRows=%u pairedUpdates=%d nominationMaxRows=%u membranePrimal=%u contactPrimal=%u\n",
            mBodies.size(),particles,6*mBodies.size()+3*particles,int(mStep.nodalSolves),unsigned(sizeof(AvbdNodalReal)),mNodalShellMaterials.size()+mNodalVolumeMaterials.size(),mNodalContacts.size(),int(mStep.nodalPairUpdates),mStep.nominationMaxRows,unsigned(mStep.membranePrimalSolves),unsigned(mStep.contactPrimalSolves));
        PxU64 groups=0,attempts=mStep.retiredGroupStats.attempts,factors=mStep.retiredGroupStats.products,
            accepted=mStep.retiredGroupStats.accepted,evaluations=mStep.retiredGroupStats.materialEvaluations,
            uses=mStep.retiredGroupStats.materialEndpointUses,rhs=mStep.retiredGroupStats.rightHandSides;
        for(const auto& group:mRigidGroups)if(group.count>1)
        {++groups;attempts+=group.attempts;factors+=group.products;accepted+=group.accepted;
            evaluations+=group.materialEvaluations;uses+=group.materialEndpointUses;rhs+=group.rightHandSides;}
        std::fprintf(stderr,"[AVBD_LOCAL_GROUPS] groups=%llu primalGroups=%llu factorizationAttempts=%llu acceptedGroups=%llu materialEvaluations=%llu materialEndpointUses=%llu groupBodyLimit=16 physicalBlocksPerTask=32 rowWorkPerTask=256 triangularSolves=%llu colorBuilds=%u\n",
            static_cast<unsigned long long>(groups),static_cast<unsigned long long>(attempts),static_cast<unsigned long long>(factors),
            static_cast<unsigned long long>(accepted),static_cast<unsigned long long>(evaluations),static_cast<unsigned long long>(uses),static_cast<unsigned long long>(rhs),mStep.localColorBuilds);
        std::fprintf(stderr,"[AVBD_LOCAL_BUDGET] budget=%u iterations=%u primalBlocks=%llu dualRows=%llu tasks=%u peakTasks=%d workers=%u colors=%u batchLimit=32 rowWorkLimit=256 queryRows=%u geometryQueries=%d geometryPointVisits=%llu transportedProofs=%d reselectedProofs=%d warmQueries=%llu strictStationarity=NOT_REQUIRED status=%s\n",
            mStep.localBudget,mStep.iteration,static_cast<unsigned long long>(mStep.localBlocks),
            static_cast<unsigned long long>(mStep.localRows),mStep.submittedTasks,int(mPeakPrimalTasks),mStep.workers,
            mColorOffsets.empty()?0:mColorOffsets.size()-1,mStep.queryCursor,int(mStep.localQueries),static_cast<unsigned long long>(mStep.localPointVisits),
            int(mStep.localTransportedProofs),int(mStep.localReselectedProofs),static_cast<unsigned long long>(mStep.warmDomainTests),
            mLocalDomainFailed?"REJECTED":"ACCEPTED");
        std::fprintf(stderr,"[AVBD_LOCAL_ADMISSION] primalQueries=%d primalPointVisits=%llu searchTrials=%d exhaustedSearches=%d searchLimit=16 axisLimit=15 proofLimit=4 pointsPerSideLimit=256\n",
            int(mStep.localPrimalQueries),static_cast<unsigned long long>(mStep.localPrimalPointVisits),
            int(mStep.localSearchTrials),int(mStep.localSearchExhausted));
        std::fprintf(stderr,"[AVBD_COLOR_TASKS] builds=%u reusedPlans=%u waves=%u splitBlocks=%u leaves=%u leafRows=%u packetFaces=%u packetColors=%u parallelFaces=%u\n",
            mStep.bakedColorPlans,mStep.reusedColorPlans,mStep.bakedColorWaves,mStep.splitPrimalBlocks,
            mStep.splitRowLeaves,unsigned(AvbdColorTasks::LeafRows),mStep.membranePacketFaces,mStep.membranePacketColors,mStep.membraneParallelFaces);
        std::fprintf(stderr,"[AVBD_LOCAL_DISPATCH] queuePeak=%u queueDepth=%u primalMaxBlocks=%u primalMaxRows=%u dualMaxRows=%u queryMaxRows=%u dualRowLimit=%u\n",
            mStep.localQueuePeak,unsigned(LocalQueueDepth),mStep.localPrimalMaxBlocks,mStep.localPrimalMaxRows,
            mStep.localDualMaxRows,mStep.localQueryMaxRows,unsigned(LocalDualBatchLimit));
        std::fprintf(stderr,"[AVBD_LOCAL_TILES] blocks=%llu leaves=%llu jobs=%llu waves=%llu maxIncidentRows=%u scratchBytes=%llu rowLimit=256 reductionInputs=2 searchLimit=16\n",
            static_cast<unsigned long long>(mStep.tiledBlocks),static_cast<unsigned long long>(mStep.tiledLeaves),
            static_cast<unsigned long long>(mStep.tiledJobs),static_cast<unsigned long long>(mStep.tiledWaves),mStep.tiledMaxRows,
            static_cast<unsigned long long>(mStep.tiledScratchBytes));
    }
    if(mStep.profile)
    {
        const auto& frequency=PxTime::getBootCounterFrequency();
        const double ms=double(frequency.mNumerator)/double(frequency.mDenominator)*1.e-5;
        if(mStep.localBudget)
        {
            if(mStep.localTimeline)
            {
                std::fprintf(stderr,"[AVBD_LOCAL_TIMELINE] stage=%u jobs=%u lanes=%u spanMs=%.6f lptMs=%.6f selection=worstGapPerStep\n",
                    mStep.localTraceStage,mStep.localTraceJobs,mStep.localTraceLanes,mStep.localTraceSpan*ms,mStep.localTraceLpt*ms);
                for(PxU32 i=0;i<mStep.localTraceJobs;++i)
                    std::fprintf(stderr,"[AVBD_LOCAL_TASK] slot=%u thread=%llu readyMs=%.6f startMs=%.6f endMs=%.6f\n",i,
                        static_cast<unsigned long long>(mProfileScratch->localTrace[i][3]),mProfileScratch->localTrace[i][0]*ms,
                        mProfileScratch->localTrace[i][1]*ms,mProfileScratch->localTrace[i][2]*ms);
                for(PxU32 stage=0;stage<LocalStageCount;++stage)
                    std::fprintf(stderr,"[AVBD_LOCAL_IDLE] stage=%u readyLaneMs=%.6f widthLaneMs=%.6f\n",
                        stage,mStep.localReadyIdleTicks[stage]*ms,mStep.localWidthIdleTicks[stage]*ms);
            }
            PxU64 assembly=mStep.retiredGroupStats.assemblyTicks,factor=mStep.retiredGroupStats.factorTicks,search=mStep.retiredGroupStats.searchTicks;
            PxU64 geometry=mStep.retiredGroupStats.geometryTicks,model=mStep.retiredGroupStats.modelTicks;
            for(const auto& g:mRigidGroups)
            {assembly+=g.assemblyTicks;factor+=g.factorTicks;search+=g.searchTicks;geometry+=g.geometryTicks;model+=g.modelTicks;}
            std::fprintf(stderr,"[AVBD_LOCAL_PROFILE] groupAssemblyTaskMs=%.6f groupSolveTaskMs=%.6f groupSearchTaskMs=%.6f groupGeometryTaskMs=%.6f groupModelTaskMs=%.6f colorMs=%.6f warmMs=%.6f backendMs=%.6f\n",
                assembly*ms,factor*ms,search*ms,geometry*ms,model*ms,mStep.colorTicks*ms,mStep.warmTicks*ms,(profileEnd-mStep.backendStart)*ms);
            std::fprintf(stderr,"[AVBD_WARM_CHECKS] checkedRows=%u failedRows=%u masks=%u\n",
                mStep.warmCheckedRows,mStep.warmFailedRows,mStep.warmMaskCursor);
            PxU32 keptSupports=0,keptMaterials=0;
            for(const auto& batch:mSurfaceBatches)
            {
                if(batch.reuseSupports)keptSupports+=batch.count;
                if(batch.reuseMaterials)keptMaterials+=batch.count;
            }
            std::fprintf(stderr,"[AVBD_MATERIAL_PACK] rows=%u reusedTopologyRows=%u topologyBytes=%llu retainedSupportRows=%u retainedMaterials=%u\n",
                mStep.surfaceCursor,mRowProgram.reusedRows(),static_cast<unsigned long long>(mRowProgram.prefixBytes()),keptSupports,keptMaterials);
            for(PxU32 part=0;part<4;++part)
                if( mStep.criticalItemCount[part])std::fprintf(stderr,
                    "[AVBD_CRITICAL_ITEM] kind=%u waves=%llu rows=%llu itemMs=%.6f\n",part,
                    static_cast<unsigned long long>(mStep.criticalItemCount[part]),
                    static_cast<unsigned long long>(mStep.criticalItemRows[part]),mStep.criticalItemTicks[part]*ms);
            for(PxU32 part=0;part<8;++part)
                std::fprintf(stderr,"[AVBD_LOCAL_PREPARE] part=%u ms=%.6f\n",part,mStep.prepareTicks[part]*ms);
            PxU64 shapes[17][3];PxMemCopy(shapes,mStep.localShape,sizeof(shapes));
            for(const auto& g:mRigidGroups)if(g.count<=16)
            {shapes[g.count][0]+=g.attempts;shapes[g.count][1]+=g.products;shapes[g.count][2]+=g.rightHandSides;}
            for(PxU32 n=2;n<=16;++n)if(shapes[n][0])
                std::fprintf(stderr,"[AVBD_LOCAL_SHAPE] bodies=%u solves=%llu factorsIncludingSchur=%llu rhs=%llu\n",n,
                    static_cast<unsigned long long>(shapes[n][0]),static_cast<unsigned long long>(shapes[n][1]),static_cast<unsigned long long>(shapes[n][2]));
            for(PxU32 stage=0;stage<4;++stage)
            {
                PxU64 ticks=mStep.retiredGroupStats.assemblyPartTicks[stage],rows=mStep.retiredGroupStats.assemblyPartRows[stage];
                for(const auto& g:mRigidGroups){ticks+=g.assemblyPartTicks[stage];rows+=g.assemblyPartRows[stage];}
                std::fprintf(stderr,"[AVBD_LOCAL_ASSEMBLY] part=%u taskMs=%.6f rows=%llu\n",stage,ticks*ms,static_cast<unsigned long long>(rows));
            }
            for(PxU32 phase=0;phase<=AvbdLocalWork::Accept;++phase)
            {
                const auto& p=mTreeProfile[phase];
                std::fprintf(stderr,"[AVBD_TREE_PHASE] phase=%u spanMs=%.6f taskMs=%.6f longestMs=%.6f boundaryWaitMs=%.6f waves=%llu retryWaves=%llu\n",
                    phase,p.span*ms,p.work*ms,p.longest*ms,p.boundaryWait*ms,
                    static_cast<unsigned long long>(p.waves),static_cast<unsigned long long>(p.retryWaves));
            }
            for(PxU32 stage=0;stage<LocalStageCount;++stage)
            {
                std::fprintf(stderr,"[AVBD_LOCAL_STAGE] stage=%u taskMs=%.6f spanMs=%.6f capacityMs=%.6f waves=%llu\n",
                    stage,mStep.localTaskTicks[stage]*ms,mStep.localWaveTicks[stage]*ms,mStep.localCapacityTicks[stage]*ms,
                    static_cast<unsigned long long>(mStep.localWaves[stage]));
                std::fprintf(stderr,"[AVBD_LOCAL_WORKSPAN] stage=%u lowerMs=%.6f longestMs=%.6f lptMs=%.6f startupMs=%.6f drainMs=%.6f\n",
                    stage,mStep.localWorkBoundTicks[stage]*ms,mStep.localLongestTicks[stage]*ms,
                    mStep.localLptTicks[stage]*ms,mStep.localStartupTicks[stage]*ms,mStep.localDrainTicks[stage]*ms);
            }
        }
        std::fprintf(stderr,"[AVBD_BOUNDED_PROFILE] compileMs=%.6f setupMs=0.000000 responseMs=0.000000 admissionMs=0.000000 groupSpanMs=0.000000 jobSumMs=0.000000 jobMaxMs=0.000000 callerTailMs=0.000000 builds=0 resets=0 backendMs=%.6f packMs=%.6f contactPackMs=%.6f warmMs=%.6f warmDomainTests=%llu warmDomainReuses=%llu\n",
            mStep.compileTicks*ms,
            (profileEnd-mStep.backendStart)*ms,mStep.packTicks*ms,mStep.contactPackTicks*ms,mStep.warmTicks*ms,
            static_cast<unsigned long long>(mStep.warmDomainTests),static_cast<unsigned long long>(mStep.warmDomainReuses));
    }
	if (mStep.config.scheduleStats)
	{
		PxU32 width = 0;
		PxU32 idleSkips=0;
		for(PxU32 i=0;i<mPrimalIdleSkips.size();++i) idleSkips+=mPrimalIdleSkips[i];
		for (PxU32 c = 0; c + 1 < mColorOffsets.size(); ++c)
			width = PxMax(width, mColorOffsets[c + 1] - mColorOffsets[c]);
		PxU32 reportedBlocks = mColorBlocks.size(), reportedBudget = mStep.iterationLimit, reportedSweeps = mStep.rigidDualSweeps;
		if (mStep.smallIslandsActive) for (PxU32 isl = 0; isl < mSmallIslands.size(); ++isl) { reportedBlocks += mSmallIslands[isl].orderCount; reportedBudget = PxMax(reportedBudget, mSmallIslands[isl].iterationLimit); reportedSweeps = PxMax(reportedSweeps, mSmallIslands[isl].completedSweeps); }
		std::fprintf(stderr,
		             "[AVBD_SCHEDULE] blocks=%u colors=%u maxWidth=%u tasks=%u peakTasks=%d workers=%u idleSkips=%u positionBudget=%u rigidDualSweeps=%u\n",
		             reportedBlocks, mColorOffsets.empty() ? 0 : mColorOffsets.size() - 1, width,
		             mStep.submittedTasks, int(mPeakPrimalTasks), mStep.workers,idleSkips,reportedBudget,reportedSweeps);
		std::fprintf(stderr,"[AVBD_STORAGE] bodies=%u rows=%u joints=%u bodyBytes=%llu rowBytes=%llu jointBytes=%llu rowStride=%llu supports=%u triangleDomains=%u trianglePoints=%u volumeCaches=%u surfaceCaches=%u softPairContacts=%u\n",
			mBodies.size(),mRows.size(),mJoints.size(),static_cast<unsigned long long>(PxU64(mBodies.size())*sizeof(AvbdSolverBody)),
			static_cast<unsigned long long>(mRows.bytes()),static_cast<unsigned long long>(PxU64(mJoints.size())*sizeof(AvbdJointSrc)+PxU64(mJointStates.size())*sizeof(AvbdJointState)),
			static_cast<unsigned long long>(sizeof(AvbdRow)),mRowSupports.size(),0u,0u,mIslandSoftCache.size(),mIslandSurfaceCache.size(),0u);
        std::fprintf(stderr,"[AVBD_ROW_STORAGE] headers=%u scalarPayloads=%u headerStride=%llu scalarStride=%llu bytes=%llu capacityBytes=%llu\n",
            mRows.size(),mRows.scalarCount(),static_cast<unsigned long long>(sizeof(AvbdRow)),
            static_cast<unsigned long long>(sizeof(AvbdScalarRowPayload)),static_cast<unsigned long long>(mRows.bytes()),
            static_cast<unsigned long long>(mRows.capacityBytes()));
		std::fprintf(stderr,"[AVBD_ROW_PROGRAM] rows=%u uniqueSupports=%u blockRefs=%u bytes=%llu\n",
			mRows.size(),mRowProgram.rowBlocks.size(),mRowProgram.blockRows.size(),
			static_cast<unsigned long long>(mRowProgram.bytes()));
        PxU64 groupAttempts=0,groupUnsupported=0,groupSolved=0,groupAccepted=0,groupProducts=0;
        PxU64 frictionAttempts=0,frictionAccepted=0,sharedContactAttempts=0,sharedContactAccepted=0;
        PxU64 materialEvaluations=0,materialEndpointUses=0;
        for(PxU32 i=0;i<mRigidGroups.size();++i)if(mRigidGroups[i].count>1)
        {
            const AvbdRigidGroup& g=mRigidGroups[i];groupAttempts+=g.attempts;
            groupUnsupported+=g.unsupported;groupSolved+=g.kernelSolved;groupAccepted+=g.accepted;groupProducts+=g.products;
            frictionAttempts+=g.frictionAttempts;frictionAccepted+=g.frictionAccepted;
            sharedContactAttempts+=g.sharedContactAttempts;sharedContactAccepted+=g.sharedContactAccepted;
            materialEvaluations+=g.materialEvaluations;materialEndpointUses+=g.materialEndpointUses;
        }
        groupAttempts+=mStep.retiredGroupStats.attempts;
        groupUnsupported+=mStep.retiredGroupStats.unsupported;
        groupSolved+=mStep.retiredGroupStats.kernelSolved;
        groupAccepted+=mStep.retiredGroupStats.accepted;
        groupProducts+=mStep.retiredGroupStats.products;
        frictionAttempts+=mStep.retiredGroupStats.frictionAttempts;
        frictionAccepted+=mStep.retiredGroupStats.frictionAccepted;
        sharedContactAttempts+=mStep.retiredGroupStats.sharedContactAttempts;
        sharedContactAccepted+=mStep.retiredGroupStats.sharedContactAccepted;
        materialEvaluations+=mStep.retiredGroupStats.materialEvaluations;
        materialEndpointUses+=mStep.retiredGroupStats.materialEndpointUses;
        std::fprintf(stderr,"[AVBD_GROUP_KERNEL] implementation=shared-linear-response attempts=%llu unsupported=%llu solved=%llu accepted=%llu products=%llu frictionAttempts=%llu frictionAccepted=%llu sharedContactAttempts=%llu sharedContactAccepted=%llu\n",
            static_cast<unsigned long long>(groupAttempts),static_cast<unsigned long long>(groupUnsupported),
            static_cast<unsigned long long>(groupSolved),static_cast<unsigned long long>(groupAccepted),static_cast<unsigned long long>(groupProducts),
            static_cast<unsigned long long>(frictionAttempts),static_cast<unsigned long long>(frictionAccepted),
            static_cast<unsigned long long>(sharedContactAttempts),static_cast<unsigned long long>(sharedContactAccepted));
        std::fprintf(stderr,"[AVBD_MATERIAL_ASSEMBLY] evaluations=%llu endpointUses=%llu\n",
            static_cast<unsigned long long>(materialEvaluations),static_cast<unsigned long long>(materialEndpointUses));
		// A witness AL row is not a complete convex-feature certificate.
		// Expose coverage separately from the existence of OGC helper code.
		PxU32 npEndViolations=0;double npEndViolation=0;
		for(PxU32 r=0;r<mNpContactRowCount;++r)
		{
			const AvbdRowConstRef& row=mRows[r];
			if(row.header().kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT) continue;
			const AvbdNpDomain& domain=mNpDomains[row.header().geometryIndex-1];
			const PxTransform poses[2]={row.header().bodyA<mBodies.size()?PxTransform(mBodies[row.header().bodyA].p,mBodies[row.header().bodyA].q):domain.fixedPose[0],
				row.header().bodyB<mBodies.size()?PxTransform(mBodies[row.header().bodyB].p,mBodies[row.header().bodyB].q):domain.fixedPose[1]};
			if(!avbdNpDomainPath(domain,poses,poses)) ++npEndViolations;
			npEndViolation=PxMax(npEndViolation,-avbdNpGap(domain,poses));
		}
		std::fprintf(stderr,"[AVBD_CONTACT_COVERAGE] npRows=%u rigidCertificateBodies=%u rigidCertificatePlanes=%u triangleDomains=%u npCompleteSupportDomains=%u npUnsupported=%u npPolicyExcluded=%u npUnseparated=%u npDomainMode=%u npCertificateEndViolations=%u npCertificateEndMaxViolation=%.9g npAxisRecovered=%u completeRigidNpOgc=partial_np_pairs\n",
			mNpContactRowCount,0u,0u,0u,
			mNpDomains.size(),mNpDomainUnsupported,mNpDomainPolicyExcluded,mNpDomainUnseparated,mNpDomainMode,npEndViolations,npEndViolation,mNpDomainAxisRecovered);
	}
    releaseNpLifetime();
    releaseLostTouchLifetime();
    PxBaseTask *continuation = mStep.continuation;
	mStep.continuation = NULL;
	if (continuation)
		continuation->removeReference();
}

void AvbdDynamicsContext::applyHeterogeneousContactMaterial()
{
    // Budget contacts already own Coulomb in the shared primal/dual.
    // The legacy velocity material pass would apply it a second time.
    if(mStep.localBudget || mRows.size()==mNpContactRowCount)return;
	if(mBlocks.empty())
		return;

	// Position OGC supplies the physical contact potential.  Its accepted
	// separating velocity is therefore retained; the material solve only adds
	// unilateral impulses when a row is still closing.  Projecting every active
	// row to an equality target turns a resting manifold into an adhesive weld.
	mHeterogeneousMaterialImpulseScratch.resize(mRows.size());
	for(PxU32 rowIndex = 0; rowIndex < mRows.size(); ++rowIndex)
		mHeterogeneousMaterialImpulseScratch[rowIndex] = PxVec3(0.0f);

	auto rowAxisKinematics = [this](const AvbdRowConstRef& row, const PxVec3& axis,
		PxReal& velocity, PxReal& response)
	{
		velocity = 0.0f;
		response = 0.0f;
		if(row.header().kernelId==eAVBD_ROW_KERNEL_CONTACT_FRAME)
		{
			const auto value=avbdContactFrameRow(row,mRowSupports,mBlocks,mBodies,contactGeometry(),PX_MAX_U32,NULL,&axis);
			if(!value.valid) { PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"AVBD contact frame invalid during material evaluation");return; }
			avbdForEachContactFrameBlock(row,mRowSupports,[&](PxU32 block)
			{
				const AvbdSoftParticle& particle=*mBlocks[block].particle;
				const PxVec3 j=avbdContactFrameGradient(row,mRowSupports,contactGeometry(),value,block);
				velocity+=j.dot(particle.vel);response+=particle.invMass*j.magnitudeSquared();
			});
			return;
		}
		for(PxU32 supportIndex = row.header().supportStart;
			supportIndex < row.header().supportStart + row.header().supportCount; ++supportIndex)
		{
			if(supportIndex >= mRowSupports.size()) break;
			const AvbdRowSupport& support = mRowSupports[supportIndex];
			if(support.block >= mBlocks.size()) continue;
			const AvbdBlock& block = mBlocks[support.block];
			const PxVec3 linearJacobian = axis * support.weight;
			if(block.type == eAVBD_BLOCK_PARTICLE3)
			{
				if(!block.particle) continue;
				const AvbdSoftParticle& particle = *block.particle;
				velocity += linearJacobian.dot(particle.vel);
				response += particle.invMass * linearJacobian.magnitudeSquared();
			}
			else if(block.type == eAVBD_BLOCK_RIGID6 &&
				block.objectIndex < mBodies.size())
			{
				const AvbdSolverBody& body = mBodies[block.objectIndex];
				if(!body.core || body.invMass <= 0.0f || body.isKinematic) continue;
				const PxVec3 arm = row.header().geometryIndex ?
                    avbdHeterogeneousPlaneOppositePoint(row,mRowSupports,mBlocks,mBodies)-body.p :
                    body.q.rotate(support.localPoint);
				const PxVec3 angularJacobian = arm.cross(linearJacobian);
				velocity += linearJacobian.dot(body.outputLinVel) +
					angularJacobian.dot(body.outputAngVel);
				response += body.invMass * linearJacobian.magnitudeSquared() +
					angularJacobian.dot(avbdWorldInvInertiaMul(body,
						angularJacobian));
			}
		}
	};
	auto rowCrossResponse = [this](const AvbdRowConstRef& row, const PxVec3& axis0,
		const PxVec3& axis1)
	{
		PxReal response = 0.0f;
		if(row.header().kernelId==eAVBD_ROW_KERNEL_CONTACT_FRAME)
		{
			const auto a=avbdContactFrameRow(row,mRowSupports,mBlocks,mBodies,contactGeometry(),PX_MAX_U32,NULL,&axis0);
			const auto b=avbdContactFrameRow(row,mRowSupports,mBlocks,mBodies,contactGeometry(),PX_MAX_U32,NULL,&axis1);
			if(!a.valid || !b.valid) { PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"AVBD contact frame invalid during material response");return response; }
			avbdForEachContactFrameBlock(row,mRowSupports,[&](PxU32 block)
			{
				const PxVec3 j0=avbdContactFrameGradient(row,mRowSupports,contactGeometry(),a,block);
				const PxVec3 j1=avbdContactFrameGradient(row,mRowSupports,contactGeometry(),b,block);
				response+=mBlocks[block].particle->invMass*j0.dot(j1);
			});
			return response;
		}
		for(PxU32 supportIndex = row.header().supportStart;
			supportIndex < row.header().supportStart + row.header().supportCount; ++supportIndex)
		{
			if(supportIndex >= mRowSupports.size()) break;
			const AvbdRowSupport& support = mRowSupports[supportIndex];
			if(support.block >= mBlocks.size()) continue;
			const AvbdBlock& block = mBlocks[support.block];
			const PxVec3 linear0 = axis0 * support.weight;
			const PxVec3 linear1 = axis1 * support.weight;
			if(block.type == eAVBD_BLOCK_PARTICLE3)
			{
				if(!block.particle) continue;
				response += block.particle->invMass *
					linear0.dot(linear1);
			}
			else if(block.type == eAVBD_BLOCK_RIGID6 &&
				block.objectIndex < mBodies.size())
			{
				const AvbdSolverBody& body = mBodies[block.objectIndex];
				if(!body.core || body.invMass <= 0.0f || body.isKinematic) continue;
				const PxVec3 arm = row.header().geometryIndex ?
                    avbdHeterogeneousPlaneOppositePoint(row,mRowSupports,mBlocks,mBodies)-body.p :
                    body.q.rotate(support.localPoint);
				const PxVec3 angular0 = arm.cross(linear0);
				const PxVec3 angular1 = arm.cross(linear1);
				response += body.invMass * linear0.dot(linear1) +
					angular0.dot(avbdWorldInvInertiaMul(body, angular1));
			}
		}
		return response;
	};
	auto applyRowAxisImpulse = [this](const AvbdRowConstRef& row, const PxVec3& axis,
		PxReal impulse)
	{
		if(!PxIsFinite(impulse) || PxAbs(impulse) <= 1.0e-12f) return;
		if(row.header().kernelId==eAVBD_ROW_KERNEL_CONTACT_FRAME)
		{
			const auto value=avbdContactFrameRow(row,mRowSupports,mBlocks,mBodies,contactGeometry(),PX_MAX_U32,NULL,&axis);
			if(!value.valid) { PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"AVBD contact frame invalid during material impulse");return; }
			avbdForEachContactFrameBlock(row,mRowSupports,[&](PxU32 block)
			{
				AvbdSoftParticle& particle=*mBlocks[block].particle;
				particle.vel+=avbdContactFrameGradient(row,mRowSupports,contactGeometry(),value,block)*(particle.invMass*impulse);
			});
			return;
		}
		for(PxU32 supportIndex = row.header().supportStart;
			supportIndex < row.header().supportStart + row.header().supportCount; ++supportIndex)
		{
			if(supportIndex >= mRowSupports.size()) break;
			const AvbdRowSupport& support = mRowSupports[supportIndex];
			if(support.block >= mBlocks.size()) continue;
			const AvbdBlock& block = mBlocks[support.block];
			const PxVec3 linearJacobian = axis * support.weight;
			if(block.type == eAVBD_BLOCK_PARTICLE3)
			{
				if(!block.particle) continue;
				block.particle->vel += linearJacobian *
					(block.particle->invMass * impulse);
			}
			else if(block.type == eAVBD_BLOCK_RIGID6 &&
				block.objectIndex < mBodies.size())
			{
				AvbdSolverBody& body = mBodies[block.objectIndex];
				if(!body.core || body.invMass <= 0.0f || body.isKinematic) continue;
				const PxVec3 arm = row.header().geometryIndex ?
                    avbdHeterogeneousPlaneOppositePoint(row,mRowSupports,mBlocks,mBodies)-body.p :
                    body.q.rotate(support.localPoint);
				body.outputLinVel += linearJacobian *
					(body.invMass * impulse);
				body.outputAngVel += avbdWorldInvInertiaMul(body,
					arm.cross(linearJacobian)) * impulse;
			}
		}
	};
	// Position OGC owns the heterogeneous normal.  A velocity Signorini on
	// the same rows is the shell/core weld: multi-point vn=0 dumps elastic
	// recovery on a compressed manifold.  Coulomb still consumes the dual
	// load on the offset shell.
	for(PxU32 sweep = 0; sweep < AVBD_MATERIAL_MAX_ITERS; ++sweep)
	{
		PxReal maximumImpulseDelta = 0.0f;
		bool appliedImpulse = false;
		for(PxU32 rowIndex = mNpContactRowCount; rowIndex < mRows.size(); ++rowIndex)
		{
			const AvbdRowConstRef& row = mRows[rowIndex];
			if((row.header().flags & (eAVBD_ROW_CONTACT | eAVBD_ROW_SOFT_PAIR |
				eAVBD_ROW_INACTIVE)) !=
				(eAVBD_ROW_CONTACT | eAVBD_ROW_SOFT_PAIR) || !row.header().supportCount ||
				row.scalar().c.mu <= 0.0f)
				continue;
			PxVec3 tangent0=row.scalar().c.t0.vec(), tangent1=row.scalar().tangent1();
			if(row.header().kernelId==eAVBD_ROW_KERNEL_CONTACT_FRAME)
				// Frame kernels consume local coordinate axes, including their
				// frame derivatives, rather than world-axis witness impulses.
				avbdOrthonormalBasis(mContactFrameGeometry[row.header().geometryIndex-1].normalLocal,tangent0,tangent1);
            else if(row.header().geometryIndex)
                avbdOrthonormalBasis(avbdHeterogeneousNormal(row,mBodies,contactGeometry(),mRowSupports,mBlocks),tangent0,tangent1);
			// Coulomb rides the published OGC load, which is nonzero inside
			// the shell at rest.  It does not get a second vn=0 plane.
			if(row.scalar().lambda >= 0.0f)
				continue;
			PxVec3& accumulated = mHeterogeneousMaterialImpulseScratch[rowIndex];
			const PxReal normalCapacity = PxMax(accumulated.x,
				PxAbs(row.scalar().lambda) * mDt);
			if(normalCapacity <= 0.0f)
				continue;
			PxReal velocity0 = 0.0f, response00 = 0.0f;
			PxReal velocity1 = 0.0f, response11 = 0.0f;
			rowAxisKinematics(row, tangent0, velocity0, response00);
			rowAxisKinematics(row, tangent1, velocity1, response11);
			const PxReal response01 = rowCrossResponse(row, tangent0, tangent1);
			const PxReal determinant = response00 * response11 -
				response01 * response01;
			if(!PxIsFinite(determinant) || determinant <= 1.0e-12f)
				continue;
			const PxReal old0 = accumulated.y;
			const PxReal old1 = accumulated.z;
			PxReal next0 = old0 + (-response11 * velocity0 +
				response01 * velocity1) / determinant;
			PxReal next1 = old1 + (response01 * velocity0 -
				response00 * velocity1) / determinant;
			// Coulomb capacity is the dual-published OGC load.  The offset
			// shell is not converted into an extra vn=0 plane.
			avbdProjectCoulomb(normalCapacity, row.scalar().c.mu, next0, next1);
			const PxReal delta0 = next0 - old0;
			const PxReal delta1 = next1 - old1;
			accumulated.y = next0;
			accumulated.z = next1;
			applyRowAxisImpulse(row, tangent0, delta0);
			applyRowAxisImpulse(row, tangent1, delta1);
			const PxReal deltaMagnitude = PxSqrt(delta0 * delta0 + delta1 * delta1);
			maximumImpulseDelta = PxMax(maximumImpulseDelta, deltaMagnitude);
			appliedImpulse |= deltaMagnitude > 1.0e-8f;
		}
		if(!appliedImpulse || maximumImpulseDelta <= 1.0e-8f)
			break;
	}

}

void AvbdDynamicsContext::clearIslandSurfaceCache()
{
	for(PxU32 i = 0; i < mIslandSurfaceCache.size(); ++i)
	{
		PX_FREE(mIslandSurfaceCache[i].triangles);
		PX_FREE(mIslandSurfaceCache[i].nodalRest);
        PX_DELETE(mIslandSurfaceCache[i].membrane);
        PX_DELETE(mIslandSurfaceCache[i].sheet);
		PX_FREE(mIslandSurfaceCache[i].bends);
		PX_FREE(mIslandSurfaceCache[i].particles);


		PX_FREE(mIslandSurfaceCache[i].edges);
	}
	mIslandSurfaceCache.forceSize_Unsafe(0);
}

AvbdIslandSurfaceCache* AvbdDynamicsContext::getIslandSurfaceCache(DeformableSurface* surface)
{
	for(PxU32 i = 0; i < mIslandSurfaceCache.size(); ++i)
	{
		if(mIslandSurfaceCache[i].surface == surface)
			return &mIslandSurfaceCache[i];
	}
	return NULL;
}

void AvbdDynamicsContext::pruneIslandSurfaceCache()
{
	PxU32 w = 0;
	for(PxU32 i = 0; i < mIslandSurfaceCache.size(); ++i)
	{
		if(mIslandSurfaceCache[i].liveStamp == mIslandSurfaceLiveStamp)
		{
			if(w != i)
				mIslandSurfaceCache[w] = mIslandSurfaceCache[i];
			++w;
		}
		else
		{
			PX_FREE(mIslandSurfaceCache[i].triangles);
			PX_FREE(mIslandSurfaceCache[i].nodalRest);
        PX_DELETE(mIslandSurfaceCache[i].membrane);
        PX_DELETE(mIslandSurfaceCache[i].sheet);
			PX_FREE(mIslandSurfaceCache[i].bends);
			PX_FREE(mIslandSurfaceCache[i].particles);


			PX_FREE(mIslandSurfaceCache[i].edges);
		}
	}
	mIslandSurfaceCache.forceSize_Unsafe(w);
}
