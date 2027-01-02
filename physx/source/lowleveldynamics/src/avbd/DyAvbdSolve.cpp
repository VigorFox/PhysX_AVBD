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

//
// Rigid step = demo3d solver.cpp + manifold.cpp, then PhysX bounce only.
// ASCII comments: MSVC C4819 on code page 936.

#include "avbd/DyAvbdInternal.h"
#include "avbd/DyAvbdRigidMetric.h"
#include "avbd/DyAvbdBlockGroup.h"
#include "avbd/DyAvbdCpuBatch.h"
#include "avbd/DyAvbdCurvatureMetric.h"
#include "avbd/DyAvbdNonlinearBlock.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "foundation/PxTime.h"
#include "foundation/PxMathUtils.h"
#include "avbd/DyAvbdKernelsScalar.h"
#include "avbd/DyKernelTable.h"
#include "avbd/DyAvbdNonlinearGroup.h"
#include "avbd/DyAvbdLocalWork.h"
#include "avbd/DyAvbdColorTasks.h"
#include "DyFeatherstoneArticulation.h"
#include "DySleep.h"
#include "DyConstraint.h"
#include "PxsSimpleIslandManager.h"
#include "PxsIslandSim.h"

using namespace physx;
using namespace Dy;

// Known translation-invariant local objectives. Other kernels retain their
// ordinary coordinates until the same property has been established for them.
static bool localTranslationInvariant(const AvbdRowConstRef& row)
{
    const auto& h=row.header();
    return h.kernelId==eAVBD_ROW_KERNEL_NP_CONTACT ||
        (h.kernelId==eAVBD_ROW_KERNEL_CONSTRAINT && (h.flags&eAVBD_ROW_CONTACT) && !h.supportCount);
}

// Start every responding Rigid6 at the common BDF1 inertial target.
// Keep the world rotation chart and public locked axes used by primal.
static bool avbdRigidWarmCandidate(const AvbdSolverBody& b,PxTransform& candidate)
{
	// A log followed by normalized Euler retraction shortens finite rotations.
	// The inertial target is already a pose; preserve a common finite motion.
	candidate.p=b.pHat;
	candidate.q=b.qHat;
	if(b.core && b.core->lockFlags)
	{
		PxVec3 dp=b.pHat-b.p;
		PxQuat relative=b.qHat*b.q.getConjugate();
		if(relative.w<0.0f) relative=-relative;
		// Invert normalize((1,dtheta/2)*q), then project its world axes.
		// A half turn is outside this chart and cannot be silently shortened.
		if(!(relative.w>0.0f)) return false;
		PxVec3 dth=relative.getImaginaryPart()*(2.0f/relative.w);
		if(!dth.isFinite()) return false;
		avbdProjectLockedDelta(b,dp,dth);
		candidate=PxTransform(b.p,b.q);
		avbdApplyDelta(candidate,dp,dth);
	}
	return candidate.p.isFinite() && candidate.q.isFinite();
}

PxVec3 AvbdDynamicsContext::warmParticleTarget(const AvbdBlock& block,PxU32 index) const
{
    const auto& p=*block.particle;
    if(mStep.localBudget && block.particleKernel==eAVBD_PARTICLE_KERNEL_TET)
    {
        const auto& cache=mIslandSoftCache[block.objectIndex];
        if(cache.planarSupport && cache.supportFraction<1)
        {
            // This is a primal seed. Normal feasibility and the Coulomb
            // disk limit the proposed travel; pHat, the dual and BDF remain shared.
            const auto n=cache.supportNormal;
            const auto travel=p.pHat-p.pStart;
            const auto normal=n.dot(travel);
            const auto removed=(1-cache.supportFraction)*normal;
            const auto tangent=travel-n*normal;
            const auto friction=cache.supportFriction*PxMax(0.f,-removed);
            const auto len=tangent.magnitude();
            return p.pHat-n*removed-(len>friction?tangent*(friction/len):tangent);
        }
    }
    if(mStep.localBudget && !mNodalImpactVotes.empty() && mNodalImpactVotes[index])
    {
        const PxI64 vote=mNodalImpactVotes[index];
        const PxU32 contactSide=PX_MAX_U32-PxU32(vote);
        const PxReal delta=PxUnionCast<PxF32>(PxU32(PxU64(vote)>>32));
        return p.pHat+mNodalContacts[contactSide>>1].feature->normal*((contactSide&1)?-delta:delta);
    }
    if(!mStep.localBudget || p.supportTravel.isZero())return p.pHat;
    bool hasContact=false;
    if(block.particleKernel==eAVBD_PARTICLE_KERNEL_TRIANGLE)
    {
        const AvbdIslandSurfaceCache& surface=mIslandSurfaceCache[block.objectIndex];
        if(!surface.membrane)
            hasContact=surface.hasContact;
        else if(surface.hasContact && mStep.rowProgramValid &&
            index+1<mRowProgram.blockOffsets.size())
        {
            const PxU32 lo=mRowProgram.blockOffsets[index],hi=mRowProgram.blockOffsets[index+1];
            for(PxU32 k=hi;k>lo;--k)
            {
                const PxU8 kid=mRows[mRowProgram.blockRows[k-1]].header().kernelId;
                if(kid==eAVBD_ROW_KERNEL_NODAL_CONTACT){hasContact=true;break;}
                if(kid==eAVBD_ROW_KERNEL_NODAL_SHELL)break;
            }
        }
    }
    else
    {
        const auto& volume=mIslandSoftCache[block.objectIndex];
        hasContact=volume.unforced ? volume.carryPlaneResponse : volume.hasContact;
    }
    // Only the initial iterate uses this estimate. The objective retains pHat.
    return hasContact?p.pHat-p.supportTravel:p.pHat;
}

template<class Point>
bool AvbdDynamicsContext::warmMaterialAdmissible(const AvbdRowConstRef& row,const Point& point,bool fromStart) const
{
    AvbdNodalVec3 x[4];
    for(PxU32 s=0;s<row.header().supportCount;++s)
    {const auto p=point(mRowSupports[row.header().supportStart+s].block);x[s]=AvbdNodalVec3(p.x,p.y,p.z);}
    AvbdNodalShellSampleT<AvbdNodalReal> sample;
    if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_VOLUME)
    {
        const auto& material=mNodalVolumeMaterials[row.header().geometryIndex-1];
        sample=avbdSampleNodalVolume(*material.rest,x,material.mu,material.lambda,PX_MAX_U32);
        AvbdNodalVec3 start[4];
        for(PxU32 s=0;s<4;++s)
        {
            const auto& particle=*mBlocks[mRowSupports[row.header().supportStart+s].block].particle;
            const auto& p=fromStart ? particle.pStart : particle.p;
            start[s]=AvbdNodalVec3(p.x,p.y,p.z);
        }
        sample.valid &= avbdNodalVolumePath(*material.rest,start,x);
    }
    else
    {
        const auto& material=mNodalShellMaterials[row.header().geometryIndex-1];
        sample=avbdSampleNodalShell<AvbdNodalReal>(*material.rest,x,material.mu,material.lambda,material.bending,PX_MAX_U32,
            NULL,NULL,material.viscosity>0?&material.startMetric:NULL,material.viscosity);
        if((fromStart || material.previous) && row.header().supportCount==3)
        {
            AvbdNodalVec3 before[3],after[3];
            for(PxU32 s=0;s<3;++s)
            {
                const PxVec3& p=mBlocks[mRowSupports[row.header().supportStart+s].block].particle->pStart;
                before[s]=AvbdNodalVec3(p.x,p.y,p.z);
                after[s]=x[s];
            }
            sample.valid &= avbdMembranePath(before,after);
        }
    }
    return sample.valid;
}

void AvbdDynamicsContext::prepareWarmChecks()
{
    mWarmFailureMasks.clear();
    // Attachments can edit both sides of the predictor. Use their fully
    // assembled candidate in admitWarmstartCandidate. Two full row batches
    // amortize dispatch. Additional workers need not each own a batch.
    const PxU32 materials=mNodalShellMaterials.size()+mNodalVolumeMaterials.size();
    if(!mStep.localBudget || !mStep.rowProgramValid || !mStep.continuation || mStep.workers<2 ||
        !mAttachmentRows.empty() || !materials || materials+mNodalContacts.size()!=mRows.size() ||
        mRows.size() < 2u*AvbdLocalWork::RowLimit)return;

    mWarmPoses.resize(mBodies.size());
    for(PxU32 b=0;b<mBodies.size();++b)
    {
        const auto& body=mBodies[b];
        auto& pose=mWarmPoses[b];
        pose=PxTransform(body.p,body.q);
        if(body.invMass!=0 && !body.isKinematic && !avbdRigidWarmCandidate(body,pose))return;
    }
    mWarmPoints.resize(mBlocks.size()-mBodies.size());
    for(PxU32 b=mBodies.size();b<mBlocks.size();++b)
    {
        const auto& block=mBlocks[b];
        if(!block.particle)return;
        auto& seed=mWarmPoints[b-mBodies.size()];
        seed=block.particle->invMass>0 ? warmParticleTarget(block,b) : block.particle->p;
        if(!seed.isFinite())return;
    }
    mWarmFailureMasks.resize((mRows.size()-1)/32+1);
    mStep.warmCheckedRows=mRows.size();
}

void AvbdDynamicsContext::checkWarmRows(PxU32 maskIndex)
{
    const AvbdRigidPoseView poses={mBodies,NULL,mWarmPoses.begin(),mWarmPoses.size()};
    const auto point=[&](PxU32 b){return mWarmPoints[b-mBodies.size()];};
    const PxU32 start=32*maskIndex,count=PxMin(32u,mRows.size()-start);
    PxU32 failed=0;
    for(PxU32 i=0;i<count;++i)
    {
        const AvbdRowConstRef& row=mRows[start+i];
        const bool valid=row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT ?
            avbdNodalContactPath(mNodalContacts[row.header().geometryIndex-1],point,poses) :
            avbdIsNodalMaterial(row.header().kernelId) && warmMaterialAdmissible(row,point);
        if(!valid)failed |= 1u<<i;
    }
    mWarmFailureMasks[maskIndex]=failed;
}

bool AvbdDynamicsContext::admitWarmstartCandidate()
{
	// Candidate storage is private until the compiled hard geometry/material
	// domains accept it. Certified NP pairs additionally admit their complete
	// finite support path. The normal law is selected by the compiled row.
	// The inertial objective and DCD epoch stay intact.
    const bool checked=!mWarmFailureMasks.empty();
    PxArray<PxTransform> inlinePoses;
    PxArray<PxTransform>& poses=checked?mWarmPoses:inlinePoses;
    if(!checked)poses.resize(mBodies.size());
	// A failed predictor in one component cannot remove the gravity mode of
	// an unrelated elastic component. Test one complete candidate and collect
	// component vetoes in linear scratch; never copy/rescan the island per root.
	PxArray<PxU32> components;PxArray<PxU8> rejected;
    const bool componentVeto=mStep.localBudget!=0;
    const PxU32 nodalMaterials=mNodalShellMaterials.size()+mNodalVolumeMaterials.size();
    const bool onlyNodal=nodalMaterials && nodalMaterials+mNodalContacts.size()+3*mAttachmentRows.size()==mRows.size();
    const auto prepareComponents=[&]()
	{
        if(!componentVeto || !components.empty())return;
		mRowProgram.components(components,[&](PxU32 b){return b<mBodies.size()?avbdBodyResponds(mBodies[b]):
            mBlocks[b].particle && mBlocks[b].particle->invMass>0;},
			[&](PxU32 r){return !(mRows[r].header().flags&eAVBD_ROW_INACTIVE) ||
				mRows[r].header().kernelId==eAVBD_ROW_KERNEL_NP_CONTACT;});
		rejected.resize(components.size(),0);
	};
    if(!onlyNodal)prepareComponents();
	const auto rejectBody=[&](PxU32 b)
	{prepareComponents();if(components.empty())return false;rejected[components[b]]=1;return true;};
	const auto rejectRow=[&](PxU32 r)
	{prepareComponents();if(components.empty())return false;mRowProgram.forEachBlock(r,[&](PxU32 b){rejected[components[b]]=1;});return true;};
	const AvbdRigidPoseView bodies={mBodies,NULL,poses.begin(),poses.size()};
	const PxU32 particleStart=mBodies.size();
	const PxU32 particleCount=mBlocks.size()-particleStart;
	PxArray<AvbdBlock> candidateBlocks;
    const bool directNodal=onlyNodal && mStep.localBudget;
	if(particleCount && !directNodal) candidateBlocks=mBlocks;
	const PxArray<AvbdBlock>& blocks=candidateBlocks.empty()?mBlocks:candidateBlocks;
	PxArray<AvbdSoftParticle> particles;
	particles.resize(directNodal?0:particleCount);
    // A rejected plane witness or moving box may change its normal seed.
    // Recheck all affected trajectories before admitting the combined proposal.
    PxArray<PxU32> movingBoxes,changedBlocks,failedNodalRows;
    PxArray<PxU8> boxMarked;
    PxArray<PxVec3> boxShift,normalTravel,inlinePoints;
    PxArray<PxVec3>& initialPoints=checked?mWarmPoints:inlinePoints;
    if(!checked && directNodal)initialPoints.resize(particleCount);
    bool localized=false,canCondition=componentVeto && directNodal;
    const auto candidatePoint=[&](PxU32 b)->PxVec3
    {
        const auto& p=*blocks[b].particle;
        if(!directNodal)return p.p;
        const auto& seed=initialPoints[b-particleStart];
        return localized && p.invMass>0 ? seed+normalTravel[b] : seed;
    };
	for(PxU32 i=0;!checked && i<bodies.size();++i)
	{
		const AvbdSolverBody& b=mBodies[i];
		poses[i]=PxTransform(b.p,b.q);
		if(b.invMass==0.0f || b.isKinematic) continue;
		if(!avbdRigidWarmCandidate(b,poses[i]))
		{if(!rejectBody(i))return false;canCondition=false;poses[i]=PxTransform(b.p,b.q);}
	}
	for(PxU32 i=particleStart;!checked && i<blocks.size();++i)
	{
        if(directNodal)
        {
            const auto* particle=blocks[i].particle;
            if(!particle)continue;
            auto& seed=initialPoints[i-particleStart];
            seed=particle->invMass>0 ? warmParticleTarget(blocks[i],i) : particle->p;
            if(!seed.isFinite())return false;
            continue;
        }
		AvbdBlock& block=candidateBlocks[i];
		if(block.type!=eAVBD_BLOCK_PARTICLE3 || !block.particle) continue;
		AvbdSoftParticle& particle=particles[i-particleStart];
		particle=*block.particle;
		block.particle=&particle;
		if(particle.invMass>0.0f) particle.p=warmParticleTarget(block,i);
		if(!particle.p.isFinite()) return false;
	}
    // Eliminate inertia in the three attachment coordinates. Each independent
    // point has at most five supports. Its proposed impulses sum to zero.
    // The material and NP domain checks below still admit the complete path.
    struct AttachmentSeed { PxU32 first, rigid; PxVec3 force; };
    PxArray<AttachmentSeed> attachmentSeeds;
    for(PxU32 r : mAttachmentRows)
    {
        const auto row=mRows[r];
        const auto& h=row.header();
        const PxU32 last=h.supportStart+h.supportCount-1;
        const PxU32 rigid=h.bodyA;
        const auto& body=mBodies[rigid];
        if(!directNodal || body.isKinematic || body.core->lockFlags) continue;
        bool independent=true;
        if(mAttachmentRows.size()>1)
            for(PxU32 k=h.supportStart;k<=last && independent;++k)
            {
                const PxU32 b=mRowSupports[k].block;
                const auto lo=mRowProgram.blockOffsets[b],hi=mRowProgram.blockOffsets[b+1];
                if(hi-lo>AvbdLocalWork::RowLimit){independent=false;break;}
                for(PxU32 j=lo;j<hi;++j)
                {
                    const PxU32 neighbor=mRowProgram.blockRows[j];
                    if((neighbor<r || neighbor>=r+3) && mRows[neighbor].header().kernelId==eAVBD_ROW_KERNEL_ATTACHMENT)
                    {independent=false;break;}
                }
            }
        if(!independent) continue;
        const PxVec3 arm=poses[rigid].q.rotate(mRowSupports[last].localPoint);
        PxVec3 gap=-arm;
        PxReal inverseMass=body.invMass;
        for(PxU32 k=h.supportStart;k<last;++k)
        {
            const auto& s=mRowSupports[k];
            inverseMass+=s.weight*s.weight*mBlocks[s.block].particle->invMass;
            gap+=s.weight*(initialPoints[s.block-particleStart]-poses[rigid].p);
        }
        PxMat33 mobility(PxIdentity);
        for(PxU32 k=0;k<3;++k)
        {
            const PxVec3 axis=mobility[k];
            mobility[k]=axis*inverseMass+avbdWorldInvInertiaMul(body,arm.cross(axis)).cross(arm);
        }
        const PxVec3 impulse=mobility.getInverse()*gap;
        if(!impulse.isFinite()) return false;
        for(PxU32 k=h.supportStart;k<last;++k)
        {
            const auto& s=mRowSupports[k];
            initialPoints[s.block-particleStart]-=impulse*(s.weight*mBlocks[s.block].particle->invMass);
        }
        avbdApplyDelta(poses[rigid],body.invMass*impulse,avbdWorldInvInertiaMul(body,arm.cross(impulse)));
        attachmentSeeds.pushBack({r,rigid,impulse/(mDt*mDt)});
    }
    // Every expanded inequality of a complete NP domain asks the identical
    // DCD-to-candidate geometry question. Memoize it for THIS immutable pose
    // pair only; test the full domain once, including all its finite supports.
    PxArray<PxU8> testedDomains(mNpDomains.size(),0);
	const PxU32 rowCount=mRows.size();
    if(checked)mStep.warmDomainTests+=mNodalContacts.size();
    const auto withdrawStaticContact=[&](PxU32 rowIndex,bool onlyFixedSphere)
    {
        const AvbdRowConstRef& row=mRows[rowIndex];
        const auto& domain=mNodalContacts[row.header().geometryIndex-1];
        const PxU32 soft=domain.geometry->deformable[0]?0:1,other=1-soft;
        if(domain.geometry->deformable[other])return;
        const PxU32 rigid=domain.first[other];
        const auto& shape=domain.geometry->shapes[other];
        const bool staticProjection=domain.projection==(soft?AvbdNodalContact::StaticSide1:AvbdNodalContact::StaticSide0);
        const bool fixedSphere=shape.kind==PxsContactShapeGeometry::eSPHERE && staticProjection;
        if(onlyFixedSphere && !fixedSphere)return;
        const bool volumeStaticBox=!onlyFixedSphere && shape.kind==PxsContactShapeGeometry::eBOX &&
            staticProjection && domain.geometry->deformable[soft]->simulation.arity==4;
        bool witnessClear=false;
        if(!onlyFixedSphere && !volumeStaticBox && shape.kind==PxsContactShapeGeometry::eBOX &&
            !domain.feature->vertexMask && staticProjection)
        {
            // A witness can stay outside the hard boundary even while an
            // unloaded corner of its finite feature would cross. Reconcile
            // that geometric discrepancy before the ordinary primal solve.
            PxReal witness=row.scalar().C0;
            for(PxU32 k=row.header().supportStart;k<row.header().supportStart+row.header().supportCount;++k)
            {
                const auto& entry=mRowSupports[k];
                if(mBlocks[entry.block].particle)
                    witness+=entry.weight*domain.feature->normal.dot(candidatePoint(entry.block)-mBlocks[entry.block].particle->pStart);
            }
            witnessClear=witness>=0;
        }
        if(fixedSphere || (!onlyFixedSphere && rigid==PX_MAX_U32 &&
            (volumeStaticBox || witnessClear || shape.kind==PxsContactShapeGeometry::ePLANE)))
        {
            const auto n=soft?-domain.feature->normal:domain.feature->normal;
            const auto& mesh=domain.geometry->deformable[soft]->state->mesh;
            const bool vertex=(domain.feature->vertexMask&(1u<<soft))!=0;
            const PxU32 count=vertex?1u:mesh.arity;
            const PxReal extent=(witnessClear && shape.kind==PxsContactShapeGeometry::eBOX)?
                shape.halfExtents.dot(shape.shapeToWorld.q.rotateInv(n).abs()):0.f;
            const PxReal clearance=staticProjection?PxReal(domain.range.projectedRadius):
                (extent+domain.restDistance+shape.radius+domain.geometry->shapes[soft].radius);
            const PxVec3 origin=(staticProjection && shape.kind!=PxsContactShapeGeometry::ePLANE)?
                domain.feature->point[0]:shape.shapeToWorld.p;
            const PxReal staticMin=staticProjection?PxReal(domain.range.staticMinimum):0.f;
            const PxReal floorBase=staticProjection?PxReal(domain.range.startFloor):0.f;
            const auto loadedGap=avbdOGCLoadedGap(-row.scalar().lambda,row.scalar().c.contactRadius,row.scalar().c.contactStiffness);
            // Withdraw only the crossing vertex motion in its mass metric.
            // Bound the target by the original gap to avoid adding separation.
            for(PxU32 v=0;v<count;++v)
            {
                const PxU32 id=vertex?domain.feature->feature[soft]:mesh.vertices[mesh.arity*domain.feature->feature[soft]+v];
                const auto point=avbdNodalCollisionPoint(domain,soft,id,candidatePoint);
                const PxReal guard=32.f*PX_EPS_F32*(point.abs().maxElement()+origin.abs().maxElement()+PxAbs(staticMin)+clearance);
                const PxReal floor=PxMax(0.f,floorBase)+guard;
                const auto gap=(n.dot(point-origin)+staticMin)-clearance;
                if(gap>=floor)continue;
                const auto original=mesh.points[id];
                const PxVec3 origPt(PxReal(original.x),PxReal(original.y),PxReal(original.z));
                const PxReal startGap=(n.dot(origPt-origin)+staticMin)-clearance;
                const PxReal target=PxMax(floor,PxClamp(startGap,0.f,loadedGap));
                const auto& embedded=mesh.supports[id];PxReal mobility=0;
                for(PxU32 k=0;k<embedded.count;++k)
                {
                    const auto weight=PxReal(embedded.weights[k]);
                    mobility+=weight*weight*mBlocks[domain.first[soft]+embedded.nodes[k]].particle->invMass;
                }
                if(!(mobility>0))continue;
                if(normalTravel.empty())normalTravel.resize(mBlocks.size(),PxVec3(0));
                for(PxU32 k=0;k<embedded.count;++k)
                {
                    const PxU32 block=domain.first[soft]+embedded.nodes[k];
                    const auto scale=PxReal(embedded.weights[k])*mBlocks[block].particle->invMass/mobility;
                    const PxReal needed=scale*(target-gap);
                    auto& current=normalTravel[block];
                    const PxReal projected=n.dot(current);
                    if(projected>=0.f)
                    {
                        if(needed>projected)
                        {
                            if(current.isZero())changedBlocks.pushBack(block);
                            current+=n*(needed-projected);
                        }
                    }
                    else if(needed*needed>current.magnitudeSquared())
                    {
                        if(current.isZero())changedBlocks.pushBack(block);
                        current=n*needed;
                    }
                }
            }
        }
    };
	for(PxU32 slot=0;slot<rowCount;++slot)
	{
        if(checked)
        {
            const PxU32 mask=mWarmFailureMasks[slot/32] & (~0u<<(slot%32));
            if(!mask){slot |= 31u;continue;}
            slot=(slot & ~31u)+PxLowestSetBit(mask);
            if(mStep.profile)++mStep.warmFailedRows;
        }
		const PxU32 i=slot;
		const AvbdRowConstRef& row=mRows[i];
        if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
        {
            if(!checked)++mStep.warmDomainTests;
            const bool valid=!checked && avbdNodalContactPath(mNodalContacts[row.header().geometryIndex-1],
                candidatePoint,bodies);
            if(!valid && canCondition)
            {
                failedNodalRows.pushBack(i);
                withdrawStaticContact(i,false);
                const auto& domain=mNodalContacts[row.header().geometryIndex-1];
                const PxU32 soft=domain.geometry->deformable[0]?0:1,other=1-soft;
                const PxU32 rigid=domain.first[other];
                if(domain.geometry->deformable[soft]->simulation.arity==4 && !domain.geometry->deformable[other] &&
                    domain.geometry->shapes[other].kind==PxsContactShapeGeometry::eBOX && rigid!=PX_MAX_U32 &&
                    avbdBodyResponds(mBodies[rigid]))
                {
                    if(boxMarked.empty())
                    {
                        boxMarked.resize(mBodies.size(),0);
                        boxShift.resize(mBodies.size(),PxVec3(0));
                    }
                    if(!boxMarked[rigid]){boxMarked[rigid]=1;movingBoxes.pushBack(rigid);}
                    const auto& body=mBodies[rigid];
                    // The mass-metric least-squares translation of this
                    // finite NP patch at the predicted rigid orientation.
                    const auto rotation=poses[rigid].q*body.qStart.getConjugate();
                    PxVec3 delta(0);PxReal mass=1.f/body.invMass;
                    for(PxU32 k=0;k<row.header().supportCount;++k)
                    {
                        const PxU32 id=mRowSupports[row.header().supportStart+k].block;
                        const auto* p=mBlocks[id].particle;
                        if(!p || p->invMass<=0)continue;
                        const auto carried=poses[rigid].p+rotation.rotate(p->pStart-body.pStart);
                        delta+=p->mass*(candidatePoint(id)-carried);
                        mass+=p->mass;
                    }
                    delta/=mass;
                    PxVec3 angular(0);avbdProjectLockedDelta(body,delta,angular);
                    if(delta.magnitudeSquared()>boxShift[rigid].magnitudeSquared())boxShift[rigid]=delta;
                }
            }
            if(!valid && !canCondition && !rejectRow(i))return false;
            continue;
        }
        if(avbdIsNodalMaterial(row.header().kernelId))
        {
            if(checked || !warmMaterialAdmissible(row,candidatePoint))
            {
                if(canCondition)failedNodalRows.pushBack(i);
                else if(!rejectRow(i))return false;
            }
            continue;
        }
        if(mNpDomainMode==2 && row.header().kernelId==eAVBD_ROW_KERNEL_NP_CONTACT)
        {
            if(!row.header().geometryIndex || row.header().geometryIndex>testedDomains.size())return false;
            PxU8& tested=testedDomains[row.header().geometryIndex-1];
            if(!tested)
            {
                ++mStep.warmDomainTests;
                if(mStep.localBudget)
                {
                    const auto& domain=mNpDomains[row.header().geometryIndex-1];
                    const PxU32 ids[2]={row.header().bodyA,row.header().bodyB};PxTransform start[2],end[2];
                    for(PxU32 s=0;s<2;++s)
                    {
                        start[s]=ids[s]<mBodies.size()?PxTransform(mBodies[ids[s]].pStart,mBodies[ids[s]].qStart):domain.fixedPose[s];
                        end[s]=ids[s]<mBodies.size()?PxTransform(bodies[ids[s]].p,bodies[ids[s]].q):domain.fixedPose[s];
                    }
                    bool accepted=false;AvbdNpQuery query;
                    AvbdNpDomainArgs args={&domain,start,end,&accepted,&query};mKernels.launch(AVBD_NP_DOMAIN,&args);
                    if(!accepted && !rejectRow(i))return false;
                }
                else if(!avbdNpCandidateAdmissible(row,mNpDomains,mBodies,bodies,mKernels))return false;
                tested=1;
            }
            else ++mStep.warmDomainReuses;
        }
		if((row.header().flags&(eAVBD_ROW_CONTACT|eAVBD_ROW_INACTIVE))!=eAVBD_ROW_CONTACT) continue;
		if(row.header().supportCount)
		{
			if(!avbdHeterogeneousCandidateAdmissible(row,mRowSupports,mBlocks,mBodies,
				blocks,bodies,contactGeometry())) return false;
		}
	}
    mLocalTranslationClosed.clear();
    if(mStep.localBudget && !onlyNodal && !components.empty() && !mBodies.empty())
    {
        PxArray<PxU8> open(components.size(),0),material(components.size(),0);
        // Test the initial affine invariant without moving any pose. A
        // rejected predictor may still have the same total translation (e.g.
        // a zero-total-momentum impact). The bound covers PxReal coordinates;
        // it does not relax contact/material admission or published gates.
        PxArray<PxVec3d> defect(components.size(),PxVec3d(0)),roundoff(components.size(),PxVec3d(0));
        for(PxU32 b=0;b<mBodies.size();++b)if(avbdBodyResponds(mBodies[b]))
        {
            const PxU32 root=components[b];const double mass=1.0/double(mBodies[b].invMass);
            const auto initial=rejected[root]?mBodies[b].p:poses[b].p;
            defect[root]+=(avbdOgcDouble(initial)-avbdOgcDouble(mBodies[b].pHat))*mass;
            for(PxU32 d=0;d<3;++d)roundoff[root][d]+=mass*PX_EPS_F32*(std::abs(double(initial[d]))+std::abs(double(mBodies[b].pHat[d])));
        }
        for(PxU32 b=0;b<components.size();++b)for(PxU32 d=0;d<3;++d)
            open[b] |= std::abs(defect[b][d])>roundoff[b][d];
        for(PxU32 b=0;b<mBodies.size();++b)
            if(!avbdBodyResponds(mBodies[b]) || (mBodies[b].core && (PxU32(mBodies[b].core->lockFlags)&7)))
                open[components[b]]=1;
        for(PxU32 r=0;r<mRows.size();++r)
        {
            const auto& row=mRows[r];const auto& h=row.header();
            if((h.flags&eAVBD_ROW_INACTIVE) && h.kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT)continue;
            const bool supported=localTranslationInvariant(row);
            bool external=!supported;
            const auto check=[&](PxU32 b){external |= b>=mBodies.size() || !avbdBodyResponds(mBodies[b]);};
            if(h.supportCount)for(PxU32 k=0;k<h.supportCount;++k)check(mRowSupports[h.supportStart+k].block);
            else {check(h.bodyA);check(h.bodyB);}
            if(external)mRowProgram.forEachBlock(r,[&](PxU32 b){open[components[b]]=1;});
        }
        // A subspace chart is valid only if the bounded group candidates can
        // connect its full dynamic support. Otherwise a high-degree singleton
        // could acquire a permanent artificial translation lock.
        PxArray<PxU32> movable,anchor(components.size(),PX_MAX_U32);
        mRowProgram.components(movable,[&](PxU32 b){return b<mBodies.size() && avbdBodyResponds(mBodies[b]);},
            [&](PxU32 r)
            {
                const auto& h=mRows[r].header();
                if(h.kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT)return false;
                if((h.flags&eAVBD_ROW_INACTIVE) && h.kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT)return false;
                PxU32 count=0,references=0;
                mRowProgram.forEachBlock(r,[&](PxU32 b){if(b<mBodies.size() && avbdBodyResponds(mBodies[b]))
                    {++count;references+=mRowProgram.blockOffsets[b+1]-mRowProgram.blockOffsets[b];}});
                return count>=2 && count<=4 && references<=256;
            });
        for(PxU32 b=0;b<mBodies.size();++b)if(avbdBodyResponds(mBodies[b]))
        {
            const PxU32 root=components[b];
            if(anchor[root]==PX_MAX_U32)anchor[root]=movable[b];
            else if(anchor[root]!=movable[b])open[root]=1;
        }
        mLocalTranslationClosed.resize(mBodies.size(),0);
        bool any=false;
        for(PxU32 b=0;b<mBodies.size();++b)
        {mLocalTranslationClosed[b]=!open[components[b]] && material[components[b]];any |= mLocalTranslationClosed[b]!=0;}
        if(!any)mLocalTranslationClosed.clear();
        if(mStep.config.commonStats)
        {
            PxU32 count=0,unsupportedRows=0;
            for(PxU8 b:mLocalTranslationClosed)count+=b?1:0;
            for(const auto& row:mRows)if(!(row.header().flags&eAVBD_ROW_INACTIVE) && !localTranslationInvariant(row))++unsupportedRows;
            std::fprintf(stderr,"[AVBD_LOCAL_TRANSLATION] closedBodies=%u unsupportedRows=%u bodies=%u\n",count,unsupportedRows,mBodies.size());
        }
    }
    PxArray<PxU32> unresolved;
    const auto recheckNodal=[&](const PxArray<PxU32>& failed,const PxArray<PxU32>& changed,const auto& onFailure)
    {
        PxArray<PxU8> tested(mRows.size(),0);
        const auto certify=[&](PxU32 index)
        {
            if(tested[index])return;
            tested[index]=1;
            const auto row=mRows[index];
            if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
            {
                ++mStep.warmDomainTests;
                if(!avbdNodalContactPath(mNodalContacts[row.header().geometryIndex-1],candidatePoint,bodies))onFailure(index);
            }
            else if(avbdIsNodalMaterial(row.header().kernelId) && !warmMaterialAdmissible(row,candidatePoint))onFailure(index);
        };
        for(PxU32 index:failed)certify(index);
        for(PxU32 block:changed)
            for(PxU32 j=mRowProgram.blockOffsets[block];j<mRowProgram.blockOffsets[block+1];++j)
                certify(mRowProgram.blockRows[j]);
    };
    if(!movingBoxes.empty() || !changedBlocks.empty())
    {
        if(normalTravel.empty())normalTravel.resize(mBlocks.size(),PxVec3(0));
        for(const PxU32 rigid:movingBoxes)
        {
            poses[rigid].p+=boxShift[rigid];
            changedBlocks.pushBack(rigid);
            const auto& body=mBodies[rigid];
            const auto rotation=poses[rigid].q*body.qStart.getConjugate();
            for(PxU32 j=mRowProgram.blockOffsets[rigid];j<mRowProgram.blockOffsets[rigid+1];++j)
            {
                const auto& h=mRows[mRowProgram.blockRows[j]].header();
                if(h.kernelId!=eAVBD_ROW_KERNEL_NODAL_CONTACT)continue;
                const auto& contact=mNodalContacts[h.geometryIndex-1];
                const PxU32 side=contact.geometry->deformable[0]?0:1;
                const auto& mesh=contact.geometry->deformable[side]->state->mesh;
                const auto& feature=*contact.feature;
                const bool vertex=(feature.vertexMask&(1u<<side))!=0;
                // Transport the separating direction and material point
                // together for this initial guess. The NP path certificate
                // still tests each complete finite feature.
                const auto n=rotation.rotate(side?-feature.normal:feature.normal);
                for(PxU32 v=0;v<(vertex?1u:mesh.arity);++v)
                {
                    const PxU32 id=vertex?feature.feature[side]:mesh.vertices[mesh.arity*feature.feature[side]+v];
                    const auto& embedded=mesh.supports[id];
                    for(PxU32 k=0;k<embedded.count;++k)
                    {
                        if(embedded.weights[k]==0)continue;
                        const PxU32 block=contact.first[side]+embedded.nodes[k];
                        const auto& p=*mBlocks[block].particle;
                        if(p.invMass<=0)continue;
                        const auto carried=poses[rigid].p+rotation.rotate(p.pStart-body.pStart);
                        const auto inward=n.dot(carried-candidatePoint(block));
                        auto& travel=normalTravel[block];
                        if(inward>0 && inward*inward>travel.magnitudeSquared())
                        {
                            if(travel.isZero())changedBlocks.pushBack(block);
                            travel=n*inward;
                        }
                    }
                }
            }
        }
        localized=true;
        // Unchanged certified rows still describe the identical trajectory.
        // Recheck the union of failed rows and the changed blocks' CSR stars.
        recheckNodal(failedNodalRows,changedBlocks,[&](PxU32 i){unresolved.pushBack(i);});
    }
    else
        unresolved.swap(failedNodalRows);

    // Admit a spatially varying fraction of the inertial predictor near an
    // obstructed sheet patch. The objective, force rows and BDF stay fixed.
    struct Patch
    {
        PxBounds3 bounds=PxBounds3::empty();
        PxReal fraction=1;
    };
    PxArray<Patch> patches;
    bool hasRespondingRigid=false;
    for(const auto& b:mBodies)hasRespondingRigid|=avbdBodyResponds(b);
    const bool affineSheet=canCondition && !hasRespondingRigid && mNodalVolumeMaterials.empty();
    for(PxU32 i:unresolved)
    {
        if(!rejectRow(i))return false;
        if(!affineSheet)continue;
        const auto row=mRows[i];
        const PxReal f=row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT
            ? avbdSheetBoxPredictorFraction(mNodalContacts[row.header().geometryIndex-1],candidatePoint) : 0.f;
        if(patches.empty())patches.resize(components.size());
        PxBounds3 bounds=PxBounds3::empty();
        mRowProgram.forEachBlock(i,[&](PxU32 b){if(mBlocks[b].particle)bounds.include(mBlocks[b].particle->pStart);});
        mRowProgram.forEachBlock(i,[&](PxU32 b)
        {
            if(!mBlocks[b].particle || mBlocks[b].particle->invMass<=0)return;
            Patch& patch=patches[components[b]];
            patch.bounds.include(bounds);patch.fraction=PxMin(patch.fraction,f);
        });
    }
    if(!patches.empty())
    {
        changedBlocks.clear();
        for(PxU32 b=particleStart;b<mBlocks.size();++b)
        {
            if(!mBlocks[b].particle)continue;
            const auto& p=*mBlocks[b].particle;
            const Patch& patch=patches[components[b]];
            const auto& sheet=mIslandSurfaceCache[mBlocks[b].objectIndex];
            if(p.invMass<=0 || patch.fraction<0 || patch.fraction>=1 || (!sheet.membrane && patch.fraction==0.f))continue;
            // Use the plane-stress longitudinal speed and nominal areal
            // density only to shape the seed. Outside one step of elastic
            // travel from the affected region, keep the full inertial motion.
            const PxReal baseReach=mDt*PxSqrt(sheet.longitudinalAreaModulus*p.invMass);
            const PxReal reach=patch.fraction==0.f?PxMin(baseReach,0.8f):baseReach;
            const PxVec3 outside=(p.pStart-patch.bounds.maximum).maximum(patch.bounds.minimum-p.pStart).maximum(PxVec3(0));
            const PxReal distance=outside.magnitude();
            if(!(reach>0) || distance>=reach)continue;
            const PxReal t=patch.fraction+(1-patch.fraction)*(distance/reach);
            initialPoints[b-particleStart]=p.pStart+(candidatePoint(b)-p.pStart)*t;
            if(localized)normalTravel[b]=PxVec3(0);
            changedBlocks.pushBack(b);
        }
        if(!changedBlocks.empty())
        {
            const PxU32 patchChangedCount=changedBlocks.size();
            PxArray<PxU8> rewithdrawnRows;
            for(PxU32 idx=0;idx<patchChangedCount;++idx)
            {
                const PxU32 block=changedBlocks[idx];
                for(PxU32 j=mRowProgram.blockOffsets[block];j<mRowProgram.blockOffsets[block+1];++j)
                {
                    const PxU32 rIdx=mRowProgram.blockRows[j];
                    if(mRows[rIdx].header().kernelId!=eAVBD_ROW_KERNEL_NODAL_CONTACT)continue;
                    if(rewithdrawnRows.empty())rewithdrawnRows.resize(mRows.size(),0);
                    if(rewithdrawnRows[rIdx])continue;
                    rewithdrawnRows[rIdx]=1;
                    withdrawStaticContact(rIdx,true);
                }
            }
            if(!normalTravel.empty())localized=true;
            for(PxU32 b:changedBlocks)rejected[components[b]]=0;
            // All previously failed rows plus every row reading a changed
            // node must accept the assembled, rounded candidate together.
            recheckNodal(unresolved,changedBlocks,[&](PxU32 i){rejectRow(i);});
        }
    }
    for(const auto& seed : attachmentSeeds)
        if(components.empty() || !rejected[components[seed.rigid]])
            for(PxU32 k=0;k<3;++k) mRows[seed.first+k].scalar().lambda=seed.force[k];
	// Publish the admitted initial iterate. The inertial targets remain fixed.
	PxU32 componentCount=0,rejectedCount=0,acceptedBodies=0,rejectedBodies=0;
	for(PxU32 i=0;i<mBodies.size();++i)
	{
		const bool veto=!components.empty() && rejected[components[i]];
		if(!components.empty() && avbdBodyResponds(mBodies[i]))
		{
			if(components[i]==i){++componentCount;rejectedCount+=veto?1:0;}
			if(veto)++rejectedBodies;else ++acceptedBodies;
		}
		if(!veto){mBodies[i].p=bodies[i].p;mBodies[i].q=bodies[i].q;}
	}
	if(!components.empty() && mStep.config.commonStats)std::fprintf(stderr,
		"[AVBD_LOCAL_GUESS] components=%u rejectedComponents=%u acceptedBodies=%u rejectedBodies=%u rowTests=%u\n",
		componentCount,rejectedCount,acceptedBodies,rejectedBodies,rowCount);
	for(PxU32 i=particleStart;i<mBlocks.size();++i)
		if(mBlocks[i].type==eAVBD_BLOCK_PARTICLE3 && mBlocks[i].particle &&
            (components.empty() || !rejected[components[i]]))
			mBlocks[i].particle->p=candidatePoint(i);
	return true;
}

void AvbdDynamicsContext::traceLocalMomentum(const char* stage,bool output) const
{
    if(!mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_MOMENTUM_TRACE))return;
    PxVec3d input(0),hat(0),pose(0),velocity(0);double mass=0;
    for(const auto& b:mBodies)if(avbdBodyResponds(b))
    {
        const double m=1.0/double(b.invMass);mass+=m;
        input+=avbdOgcDouble(b.linVel)*m;
        hat+=(avbdOgcDouble(b.pHat)-avbdOgcDouble(b.pStart))*(m/double(mDt));
        pose+=(avbdOgcDouble(b.p)-avbdOgcDouble(b.pStart))*(m/double(mDt));
        if(output)velocity+=avbdOgcDouble(b.outputLinVel)*m;
    }
    for(const auto& block:mBlocks)if(block.particle && block.particle->invMass>0)
    {
        const auto& p=*block.particle;const double m=1.0/double(p.invMass);mass+=m;
        if(!output)input+=avbdOgcDouble(p.vel)*m;
        hat+=(avbdOgcDouble(p.pHat)-avbdOgcDouble(p.pStart))*(m/double(mDt));
        pose+=(avbdOgcDouble(p.p)-avbdOgcDouble(p.pStart))*(m/double(mDt));
        if(output)velocity+=avbdOgcDouble(p.vel)*m;
    }
    std::fprintf(stderr,"[AVBD_MOMENTUM_STAGE] stage=%s iteration=%u mass=%.12g input=%.12g,%.12g,%.12g hat=%.12g,%.12g,%.12g pose=%.12g,%.12g,%.12g output=%.12g,%.12g,%.12g\n",
        stage,mStep.iteration,mass,input.x,input.y,input.z,hat.x,hat.y,hat.z,pose.x,pose.y,pose.z,velocity.x,velocity.y,velocity.z);
}

void AvbdDynamicsContext::warmstartBlocks()
{
    if(mStep.localBudget)
    {
        if(!mStep.rowProgramValid)compileRowProgram();
        if(mLocalDomainFailed || !localCapability()){mLocalDomainFailed=1;return;}
        mStep.rowProgramValid=true;
    }
    // Try the common inertial guess without publishing a partial state.
    // If it is inadmissible, retain the DCD poses as the initial iterate.
    // Projecting pHat block by block can inject elastic energy before the
    // energy-consistent primal solve. Normal GS still solves the same pHat.
    (void)admitWarmstartCandidate();
    if(mStep.localBudget && mStep.hasParticleBlocks && !mStep.particlesRetired && !mLocalDomainFailed)
        balanceLocalMomentum();
    traceLocalMomentum("initial");
}

// Heterogeneous (particle-supported) contact normal is the OGC offset
// potential shared with the 3x3 particle blocks. The returned coefficient is
// dE/dd (negative inside the offset shell), in AvbdRow's force sign
// convention. A finite maxImpulse saturates the potential derivative and
// therefore removes the local curvature once the authored limit is reached.
static PxReal avbdJointEndpointMobility(const AvbdSolverBody& b,
	const PxVec3& jLin, const PxVec3& jAng)
{
	if(!avbdBodyResponds(b))
		return 0.0f;
	return avbdEndpointRowMobility(b.invMass, b.invInertia, b.qStart, jLin, jAng);
}

static PX_FORCE_INLINE PxReal avbdDrivePenalty(const AvbdRowConstRef& row,
	const PxArray<AvbdSolverBody>& bodies)
{
	const AvbdScalarRowPayload& s = row.scalar();
	const PxReal penalty = s.rho;
	if(!s.j.accelerationDrive)
		return penalty;
	if(s.cachedMobilityValid)
		return (s.j.cachedInvMobility > 0.0f) ? (penalty * s.j.cachedInvMobility) : penalty;
	PxReal mobility = 0.0f;
	if(row.header().bodyA < bodies.size())
		mobility += avbdJointEndpointMobility(
			bodies[row.header().bodyA], s.j.jLinA, s.j.jAngA);
	if(row.header().bodyB < bodies.size())
		mobility += avbdJointEndpointMobility(
			bodies[row.header().bodyB], s.j.jLinB, s.j.jAngB);
	return mobility > 1.0e-12f && PxIsFinite(mobility) ?
		penalty / mobility : penalty;
}

static PX_FORCE_INLINE PxReal avbdHardJointPenalty(const AvbdRowConstRef& row,
	const PxArray<AvbdSolverBody>& bodies, PxReal invH2,
	PxReal* dualStep = NULL, bool fixedPointLockPolicy = true)
{
	const AvbdScalarRowPayload& s = row.scalar();
	if(dualStep)
		*dualStep = s.rho;
	if(row.header().flags & (eAVBD_ROW_CONTACT | eAVBD_ROW_DRIVE |
		eAVBD_ROW_INACTIVE | eAVBD_ROW_SOFT_PAIR))
		return s.rho;
	if((row.header().flags & eAVBD_ROW_POINT_LOCK) && fixedPointLockPolicy)
	{
		PxReal minMass = PX_MAX_F32, maxMass = 0.0f;
		if(s.cachedMobilityValid)
		{
			minMass = s.j.cachedPointMinMass;
			maxMass = s.j.cachedPointMaxMass;
		}
		else
		{
			const PxU32 endpoints[2] = {row.header().bodyA, row.header().bodyB};
			for(PxU32 side = 0; side < 2; ++side)
			{
				if(endpoints[side] >= bodies.size() || !avbdBodyResponds(bodies[endpoints[side]]))
					continue;
				const PxReal mass = 1.0f / bodies[endpoints[side]].invMass;
				minMass = PxMin(minMass, mass);
				maxMass = PxMax(maxMass, mass);
			}
		}
		if(maxMass > 0.0f)
		{
			const PxReal massH2 = minMass * invH2;
			if(dualStep)
				*dualStep = PxMin(massH2, s.rho * (s.rho / (s.rho + massH2)));
			return PxMax(s.rho, maxMass * invH2);
		}
	}
	PxReal penalty = s.rho;
	if(s.cachedMobilityValid)
	{
		if(s.j.cachedInvMobility > 0.0f)
		{
			const PxReal massH2 = invH2 * s.j.cachedInvMobility;
			if(PxIsFinite(massH2) && massH2 > 0.0f)
				penalty = PxMax(s.rho, massH2);
		}
	}
	else
	{
		PxReal mobility = 0.0f;
		if(row.header().bodyA < bodies.size())
			mobility += avbdJointEndpointMobility(bodies[row.header().bodyA], s.j.jLinA, s.j.jAngA);
		if(row.header().bodyB < bodies.size())
			mobility += avbdJointEndpointMobility(bodies[row.header().bodyB], s.j.jLinB, s.j.jAngB);
		if(PxIsFinite(mobility) && mobility > 1.0e-12f)
		{
			const PxReal massH2 = invH2 / mobility;
			if(PxIsFinite(massH2) && massH2 > 0.0f)
				penalty = PxMax(s.rho, massH2);
		}
	}
	if(dualStep)
		*dualStep = penalty;
	return penalty;
}

static PX_FORCE_INLINE double avbdRigidInertialEnergy(const AvbdSolverBody& b, const PxVec3& p, const PxQuat& q)
{
	if(b.hasArticEffMass)
	{
		const AvbdArticProxy& px = *b.articProxy;
		const PxVec3 dp = p - b.pHat;
		const PxVec3 dth = avbdQuatLogWorld(b.qHat, q);
		const double x[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
		double e = 0.0;
		for(PxU32 r = 0; r < 6; ++r)
		{
			double rowSum = 0.0;
			for(PxU32 c = 0; c < 6; ++c)
				rowSum += double(px.effMassInvH2(r, c)) * x[c];
			e += 0.5 * x[r] * rowSum + x[r] * double(px.forceBias[r]);
		}
		return e;
	}
	const PxVec3 dp = p - b.pHat;
	return 0.5 * double(b.massInvH2) * double(dp.magnitudeSquared()) +
		avbdRotationInertialPotential(b.qHat, q, b.inertiaWorldInvH2).energy;
}

template<bool UpperOnly = false>
static PX_FORCE_INLINE double initializeRigidMaterial(const AvbdSolverBody& b, PxReal H[6][6], PxReal g[6], const AvbdBodyPose* candidate = NULL)
{
	if(b.hasArticEffMass)
	{
		const AvbdArticProxy& px = *b.articProxy;
		const PxVec3 dp = (candidate ? candidate->p : b.p) - b.pHat;
		const PxVec3 dth = avbdQuatLogWorld(b.qHat, candidate ? candidate->q : b.q);
		const double x[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
		double e = 0.0;
		for(PxU32 rr = 0; rr < 6; ++rr)
		{
			double rowSum = 0.0;
			const PxU32 cStart = UpperOnly ? rr : 0u;
			for(PxU32 cc = 0; cc < 6; ++cc)
			{
				const PxReal mrc = px.effMassInvH2(rr, cc);
				if(cc >= cStart)
					H[rr][cc] = mrc;
				rowSum += double(mrc) * x[cc];
			}
			g[rr] = PxReal(rowSum + double(px.forceBias[rr]));
			e += 0.5 * x[rr] * rowSum + x[rr] * double(px.forceBias[rr]);
		}
		return e;
	}
	if(UpperOnly)
	{
		H[0][0] = b.massInvH2; H[0][1] = 0.0f; H[0][2] = 0.0f; H[0][3] = 0.0f; H[0][4] = 0.0f; H[0][5] = 0.0f;
		H[1][1] = b.massInvH2; H[1][2] = 0.0f; H[1][3] = 0.0f; H[1][4] = 0.0f; H[1][5] = 0.0f;
		H[2][2] = b.massInvH2; H[2][3] = 0.0f; H[2][4] = 0.0f; H[2][5] = 0.0f;
	}
	else
	{
		PxMemZero(H, sizeof(PxReal) * 36u);
		H[0][0] = H[1][1] = H[2][2] = b.massInvH2;
	}
	const AvbdRotationPotential rotation =
		avbdRotationInertialPotential(b.qHat, candidate ? candidate->q : b.q, b.inertiaWorldInvH2);
	if(UpperOnly)
	{
		H[3][3] = rotation.gaussNewton[0][0]; H[3][4] = rotation.gaussNewton[0][1]; H[3][5] = rotation.gaussNewton[0][2];
		H[4][4] = rotation.gaussNewton[1][1]; H[4][5] = rotation.gaussNewton[1][2];
		H[5][5] = rotation.gaussNewton[2][2];
	}
	else
	{
		for(PxU32 rr = 0; rr < 3; ++rr)
			for(PxU32 cc = 0; cc < 3; ++cc)
				H[rr + 3][cc + 3] = rotation.gaussNewton[rr][cc];
	}

	const PxVec3 dp = (candidate ? candidate->p : b.p) - b.pHat;
	g[0] = b.massInvH2 * dp.x;
	g[1] = b.massInvH2 * dp.y;
	g[2] = b.massInvH2 * dp.z;

	const PxVec3 ga = rotation.gradient;
	g[3] = ga.x;
	g[4] = ga.y;
	g[5] = ga.z;
	return 0.5 * double(b.massInvH2) * double(dp.magnitudeSquared()) + double(rotation.energy);
}

bool AvbdDynamicsContext::linearizeRigidRow(const AvbdRowConstRef& row,PxU32 i,
    PxReal& C,PxVec3& jLin,PxVec3& jAng,const AvbdRigidPoseView* candidate) const
{
    const AvbdRigidPoseView current={mBodies,NULL,NULL,0};const auto& poses=candidate?*candidate:current;
    const auto b=poses[i];
	const bool isA = (row.header().bodyA == i);
	const bool isB = (row.header().bodyB == i);
	if(!isA && !isB)
		return false;

	C=0;
	if(row.header().flags & eAVBD_ROW_POINT_LOCK)
	{
		C = avbdEvalC(row, poses) - avbdPointLockBias(row);
		const PxVec3 axis = row.scalar().n;
		if(isA)
		{
			jLin = axis;
			jAng = b.q.rotate(row.scalar().rA).cross(axis);
		}
		else
		{
			jLin = -axis;
			jAng = b.q.rotate(row.scalar().rB).cross(-axis);
		}
	}
	else if(!(row.header().flags & eAVBD_ROW_CONTACT) && row.scalar().j.articJoint)
	{
		PxVec3 jLinA, jAngA, jLinB, jAngB;
		if(!avbdEvalArticRow(row, poses, jLinA, jAngA, jLinB, jAngB, C))
			return false;
		jLin = isA ? jLinA : jLinB;
		jAng = isA ? jAngA : jAngB;
	}
	else
	{
		if(row.header().supportCount)
		{
			C = avbdHeterogeneousPositionAl(row) ?
				avbdHeterogeneousAlC(row, mRowSupports, mBlocks, mBodies, contactGeometry()) :
				avbdHeterogeneousRowC(row, mRowSupports, mBlocks, mBodies, contactGeometry());
			jLin = PxVec3(0.0f);
			jAng = PxVec3(0.0f);
			for(PxU32 supportIndex = row.header().supportStart;
				supportIndex < row.header().supportStart + row.header().supportCount;
				++supportIndex)
			{
				if(supportIndex >= mRowSupports.size())
					break;
				const AvbdRowSupport& support = mRowSupports[supportIndex];
				if(support.block != i || support.block >= mBlocks.size())
					continue;
				PxVec3 supportLin, supportAng;
				if(avbdHeterogeneousSupportJacobian(row, support,
					mBlocks[support.block], mBodies, contactGeometry(), mRowSupports, mBlocks, supportLin, supportAng))
				{
					jLin += supportLin;
					jAng += supportAng;
				}
			}
		}
		else
		{
			C = avbdEvalC(row, poses);
			if(row.header().flags & eAVBD_ROW_CONTACT)
			{
				const PxReal sign = isA ? 1.0f : -1.0f;
				const PxVec3 rWorld = isA ? b.q.rotate(row.scalar().c.ogcRA) : b.q.rotate(row.scalar().c.ogcRB);
				jLin = row.scalar().n * sign;
				jAng = rWorld.cross(jLin);
			}
			else
			{
				jLin = isA ? row.scalar().j.jLinA.vec() : row.scalar().j.jLinB.vec();
				jAng = isA ? row.scalar().j.jAngA.vec() : row.scalar().j.jAngB.vec();
				const PxVec3 positionGradient=avbdRotationChartGradient(b.qLin,b.q,jAng);
				if(row.scalar().integratedMotion)
					jAng=avbdRotationChartGradient(b.qStart,b.q,jAng);
				else if((row.header().flags&eAVBD_ROW_DRIVE) && row.header().kernelId!=eAVBD_ROW_KERNEL_FINITE_SPRING)
				{
					const PxReal total=row.scalar().j.driveStiffness+row.scalar().j.driveDampingOverDt;
					jAng=total>0.0f ? (positionGradient*row.scalar().j.driveStiffness+
						avbdRotationChartGradient(b.qStart,b.q,jAng)*row.scalar().j.driveDampingOverDt)/total : PxVec3(0.0f);
				}
				else jAng=positionGradient;
			}
		}
	}

	return true;
}

template<class Assembly, bool UpperOnly>
void AvbdDynamicsContext::accumulateRigidConstraintRow(PxU32 i, PxU32 ri,
    PxReal invH2, Assembly& destination, bool* trackScalar, double* energyAccum)
{
    const AvbdSolverBody& b = mBodies[i];
    const AvbdRowConstRef& row = mRows[ri];
    const AvbdRow& hdr = row.header();
    const AvbdScalarRowPayload& s = row.scalar();
    PxReal (&H)[6][6] = destination.hessian;
    PxReal (&g)[6] = destination.gradient;
    Assembly* assembly = &destination;

    const bool isA = (hdr.bodyA == i);
    const bool ogcContact = (hdr.flags & eAVBD_ROW_CONTACT) != 0;

    // Fast fused path for pure rigid NP contact rows (no heterogeneous supports):
    // single rotation per dynamic endpoint, zero indirect kernel dispatch, upper-triangle rank-1.
    if(ogcContact && !hdr.supportCount)
    {
        if(!isA && hdr.bodyB != i)
            return;
        PxVec3 rWorldA(0.0f), rWorldB(0.0f);
        PxVec3 pA = s.c.ogcRA, pB = s.c.ogcRB;
        if(hdr.bodyA != PX_MAX_U32)
        {
            const AvbdSolverBody& bA = mBodies[hdr.bodyA];
            rWorldA = bA.q.rotate(s.c.ogcRA);
            pA = bA.p + rWorldA;
        }
        if(hdr.bodyB != PX_MAX_U32)
        {
            const AvbdSolverBody& bB = mBodies[hdr.bodyB];
            rWorldB = bB.q.rotate(s.c.ogcRB);
            pB = bB.p + rWorldB;
        }
        const PxReal rawC = s.n.dot(pA - pB) + s.c.contactOffset;
        const PxReal c0Neg = PxMin(s.C0, 0.0f);
        const PxReal C = (s.c.contactRadius > 0.0f) ? rawC : (rawC - AVBD_ALPHA * c0Neg);
        const PxReal sign = isA ? 1.0f : -1.0f;
        const PxVec3 jLin = s.n * sign;
        const PxVec3 jAng = (isA ? rWorldA : rWorldB).cross(jLin);

        PxReal penalty = s.rho;
        const bool hasJointBoost = !mJoints.empty() && b.invMass > 1.0e-12f;
        const PxReal boostFloor = hasJointBoost ? (AVBD_CONTACT_JOINT_BOOST_FRACTION * invH2 / b.invMass) : 0.0f;
        if(hasJointBoost)
            penalty = PxMax(penalty, boostFloor);

        const AvbdContactPotential potential = avbdNpContactPotential(row, C);
        const PxReal coeff = potential.gradient;
        const PxReal hessianCoeff = s.c.restitution < 0 && s.c.contactRadius <= 0 ? potential.curvature : penalty;

        const bool hasPosTan = (s.c.mu > 0.0f && s.positionTangent != 0);
        if(trackScalar && *trackScalar)
        {
            if(hasPosTan)
                *trackScalar = false;
            else if(energyAccum)
            {
                double rowVal = 0.0;
                if((hdr.flags & eAVBD_ROW_UNILATERAL) != 0)
                {
                    PxReal energyC = C;
                    if(s.c.contactRadius <= 0.0f && c0Neg < 0.0f)
                    {
                        const bool aArtic = (hdr.bodyA < mBodies.size() && mBodies[hdr.bodyA].hasArticEffMass);
                        const bool bArtic = (hdr.bodyB < mBodies.size() && mBodies[hdr.bodyB].hasArticEffMass);
                        const bool staticOther = (hdr.bodyA == PX_MAX_U32 || hdr.bodyB == PX_MAX_U32);
                        if((aArtic || bArtic) && staticOther)
                        {
                            const PxReal recover = PxMin(-0.25f * c0Neg, 0.025f * PxMax(getLengthScale(), 1.0e-3f));
                            energyC = rawC - (c0Neg + recover);
                        }
                    }
                    rowVal = (energyC == C) ? double(potential.energy) : double(avbdNpContactPotential(row, energyC).energy);
                }
                else
                    rowVal = double(avbdBoundedRowEnergy(C, s.rho, s.lambda, s.minLambda, s.maxLambda));
                *energyAccum = mStep.localBudget ? (*energyAccum + rowVal) : double(PxReal(*energyAccum + rowVal));
            }
        }

        if(assembly)
            assembly->record(ri, jLin, jAng, s.c.restitution < 0 && s.c.contactRadius <= 0 ? hessianCoeff : s.rho);
        avbdAddOuterUpper6(H, jLin, jAng, hessianCoeff);
        g[0] += jLin.x * coeff;
        g[1] += jLin.y * coeff;
        g[2] += jLin.z * coeff;
        g[3] += jAng.x * coeff;
        g[4] += jAng.y * coeff;
        g[5] += jAng.z * coeff;

        if(hasPosTan)
        {
            PxVec3 rel;
            PxVec3 rTanWorld;
            if((s.startRelAnchorValid & 3u) == 3u)
            {
                const PxVec3 curA = (hdr.bodyA != PX_MAX_U32) ? pA : PxVec3(0.0f);
                const PxVec3 curB = (hdr.bodyB != PX_MAX_U32) ? pB : PxVec3(0.0f);
                rel = (curA - curB) - s.c.startRelAnchor;
                rTanWorld = isA ? rWorldA : rWorldB;
            }
            else if(s.startRelAnchorValid & 1u)
            {
                PxVec3 rTA(0.0f), rTB(0.0f);
                PxVec3 curA(0.0f), curB(0.0f);
                if(hdr.bodyA != PX_MAX_U32)
                {
                    const AvbdSolverBody& bA = mBodies[hdr.bodyA];
                    rTA = bA.q.rotate(s.rA);
                    curA = bA.p + rTA;
                }
                if(hdr.bodyB != PX_MAX_U32)
                {
                    const AvbdSolverBody& bB = mBodies[hdr.bodyB];
                    rTB = bB.q.rotate(s.rB);
                    curB = bB.p + rTB;
                }
                rel = (curA - curB) - s.c.startRelAnchor;
                rTanWorld = isA ? rTA : rTB;
            }
            else
            {
                rel = avbdContactRelDisp(row, mBodies);
                rTanWorld = b.q.rotate(isA ? s.rA : s.rB);
            }

            const PxVec3 t1 = s.tangent1();
            const PxVec3 j0 = s.c.t0 * sign;
            const PxVec3 a0 = rTanWorld.cross(j0);
            const PxVec3 j1 = t1 * sign;
            const PxVec3 a1 = rTanWorld.cross(j1);
            const PxReal c0 = (1.0f - AVBD_ALPHA) * s.c.tangentC0 + s.c.t0.dot(rel);
            const PxReal c1 = (1.0f - AVBD_ALPHA) * s.c.tangentC1 + t1.dot(rel);
            PxReal tangentPenalty0 = s.c.rhoT0;
            PxReal tangentPenalty1 = s.c.rhoT1;
            if(hasJointBoost)
            {
                tangentPenalty0 = PxMax(tangentPenalty0, boostFloor);
                tangentPenalty1 = PxMax(tangentPenalty1, boostFloor);
            }
            PxReal f0, f1;
            (void)avbdPositionTangents(coeff, s.c.mu, c0, c1, s.c.rhoT0,
                s.c.rhoT1, s.c.lambdaT0, s.c.lambdaT1, f0, f1, NULL, mNpResponses[ri].slidingFriction);
            avbdAddOuterUpper6(H, j0, a0, tangentPenalty0);
            avbdAddOuterUpper6(H, j1, a1, tangentPenalty1);
            if(assembly)
            {
                assembly->record(ri, j0, a0, s.c.rhoT0, 1);
                assembly->record(ri, j1, a1, s.c.rhoT1, 2);
            }
            g[0] += j0.x * f0 + j1.x * f1;
            g[1] += j0.y * f0 + j1.y * f1;
            g[2] += j0.z * f0 + j1.z * f1;
            g[3] += a0.x * f0 + a1.x * f1;
            g[4] += a0.y * f0 + a1.y * f1;
            g[5] += a0.z * f0 + a1.z * f1;
        }
        if(!UpperOnly)
            avbdSymmetrizeUpper6(H);
        return;
    }

    // General path (joints, articulations, heterogeneous contacts, attachments)
    PxReal C = 0.0f;
    PxVec3 jLin, jAng;
    PxVec3 pointLockRWorld(0.0f);
    if((hdr.flags & eAVBD_ROW_POINT_LOCK) && !hdr.supportCount)
    {
        if(!isA && hdr.bodyB != i)
            return;
        PxVec3 rWA(0.0f), rWB(0.0f);
        PxVec3 pA = s.rA, pB = s.rB;
        if(hdr.bodyA != PX_MAX_U32 && hdr.bodyA < mBodies.size())
        {
            const AvbdSolverBody& bA = mBodies[hdr.bodyA];
            rWA = bA.q.rotate(s.rA);
            pA = bA.p + rWA;
        }
        if(hdr.bodyB != PX_MAX_U32 && hdr.bodyB < mBodies.size())
        {
            const AvbdSolverBody& bB = mBodies[hdr.bodyB];
            rWB = bB.q.rotate(s.rB);
            pB = bB.p + rWB;
        }
        C = s.n.dot(pA - pB) - avbdPointLockBias(row);
        jLin = isA ? s.n : -s.n;
        pointLockRWorld = isA ? rWA : rWB;
        jAng = pointLockRWorld.cross(jLin);
    }
    else
    {
        if(!linearizeRigidRow(row, i, C, jLin, jAng))
            return;
        if(!ogcContact && s.j.articJoint)
            C = avbdArticPrimalC(row, C);
    }

    PxReal penalty = (hdr.flags & eAVBD_ROW_DRIVE) ?
        avbdDrivePenalty(row, mBodies) :
        avbdHardJointPenalty(row, mBodies, invH2, NULL, !mStep.featherstoneCoupling);
    if(ogcContact && !mJoints.empty() && b.invMass > 1.0e-12f)
        penalty = PxMax(penalty, AVBD_CONTACT_JOINT_BOOST_FRACTION * invH2 / b.invMass);

    const PxReal raw = penalty * C + s.lambda;
    const bool saturatedDrive = !ogcContact && (raw < s.minLambda || raw > s.maxLambda);
    const PxReal driveClamped = saturatedDrive ?
        PxMin(s.maxLambda, PxMax(s.minLambda, raw)) : raw;
    PxReal coeff = (ogcContact && (hdr.flags & eAVBD_ROW_UNILATERAL)) ? PxMin(0.0f, raw) : driveClamped;
    PxReal hessianCoeff = saturatedDrive ? 0.0f : penalty;
    AvbdContactPotential hetPot = { 0.0f, 0.0f, 0.0f };
    if(ogcContact && hdr.supportCount)
    {
        hetPot = avbdHeterogeneousContactPotential(row, C);
        coeff = hetPot.gradient;
        hessianCoeff = hetPot.curvature;
    }

    const bool hasHetPosTan = ogcContact && s.c.mu > 0.0f && s.positionTangent != 0;
    if(trackScalar && *trackScalar)
    {
        if(hasHetPosTan)
            *trackScalar = false;
        else if(energyAccum)
        {
            double rowVal = 0.0;
            if(hdr.supportCount && ogcContact)
                rowVal = double(hetPot.energy);
            else if(hdr.kernelId == eAVBD_ROW_KERNEL_ATTACHMENT)
                rowVal = double(C * (s.lambda + 0.5f * s.rho * C));
            else
                rowVal = double(avbdBoundedRowEnergy(C, penalty, s.lambda, s.minLambda, s.maxLambda));
            *energyAccum = mStep.localBudget ? (*energyAccum + rowVal) : double(PxReal(*energyAccum + rowVal));
        }
    }

    if(assembly)
        assembly->record(ri, jLin, jAng, hessianCoeff);
    avbdAddOuterUpper6(H, jLin, jAng, hessianCoeff);
    // Under tension a rotating point arm adds positive transverse stiffness.
    // Include it for mixed point/angle joints too. Otherwise an impact can
    // drive a large angular step through the linearized anchor constraint.
    if((hdr.flags & eAVBD_ROW_POINT_LOCK) && (mStep.featherstoneCoupling || s.mixedPoint))
    {
        const PxVec3 rWorld = hdr.supportCount ? b.q.rotate(isA ? s.rA : s.rB) : pointLockRWorld;
        const PxReal rSq = rWorld.magnitudeSquared();
        const PxReal gStiff = -(isA ? 1.0f : -1.0f) * coeff * s.n.dot(rWorld);
        if(gStiff > 0.0f && rSq > 1.0e-12f)
        {
            const PxReal invRSq = 1.0f / rSq;
            const PxReal u[3] = { rWorld.x, rWorld.y, rWorld.z };
            for(PxU32 a = 0; a < 3; ++a)
                for(PxU32 c = a; c < 3; ++c)
                    H[3 + a][3 + c] += gStiff * ((a == c ? 1.0f : 0.0f) - u[a] * u[c] * invRSq);
        }
    }
    g[0] += jLin.x * coeff;
    g[1] += jLin.y * coeff;
    g[2] += jLin.z * coeff;
    g[3] += jAng.x * coeff;
    g[4] += jAng.y * coeff;
    g[5] += jAng.z * coeff;

    if(hasHetPosTan)
    {
        const PxVec3 rel = hdr.kernelId == eAVBD_ROW_KERNEL_NODAL_CONTACT ?
            avbdNodalContactSlip(row, mRowSupports, mBlocks, mBodies, contactGeometry()) :
            avbdContactRelDisp(row, mBodies);
        const PxReal sign = isA ? 1.0f : -1.0f;
        const PxVec3 rWorld = b.q.rotate(isA ? s.rA : s.rB);
        const PxVec3 t1 = s.tangent1();
        PxVec3 j0 = s.c.t0 * sign, a0 = rWorld.cross(j0);
        PxVec3 j1 = t1 * sign, a1 = rWorld.cross(j1);
        if(hdr.kernelId == eAVBD_ROW_KERNEL_NODAL_CONTACT)
        {
            avbdNodalContactJacobian(row, i, s.c.t0, mRowSupports, mBlocks, mBodies, contactGeometry(), j0, a0);
            avbdNodalContactJacobian(row, i, t1, mRowSupports, mBlocks, mBodies, contactGeometry(), j1, a1);
        }
        const PxReal c0 = (1.0f - AVBD_ALPHA) * s.c.tangentC0 + s.c.t0.dot(rel);
        const PxReal c1 = (1.0f - AVBD_ALPHA) * s.c.tangentC1 + t1.dot(rel);
        PxReal tangentPenalty0 = s.c.rhoT0;
        PxReal tangentPenalty1 = s.c.rhoT1;
        if(!mJoints.empty() && b.invMass > 1.0e-12f)
        {
            const PxReal floor = AVBD_CONTACT_JOINT_BOOST_FRACTION * invH2 / b.invMass;
            tangentPenalty0 = PxMax(tangentPenalty0, floor);
            tangentPenalty1 = PxMax(tangentPenalty1, floor);
        }
        PxReal f0, f1;
        const PxReal projection = avbdPositionTangents(coeff, s.c.mu, c0, c1, s.c.rhoT0,
            s.c.rhoT1, s.c.lambdaT0, s.c.lambdaT1, f0, f1);
        const PxReal tangentScale = hdr.kernelId == eAVBD_ROW_KERNEL_NODAL_CONTACT ? projection : 1.0f;
        avbdAddOuterUpper6(H, j0, a0, tangentPenalty0 * tangentScale);
        avbdAddOuterUpper6(H, j1, a1, tangentPenalty1 * tangentScale);
        if(assembly)
        {
            assembly->record(ri, j0, a0, s.c.rhoT0 * tangentScale, 1);
            assembly->record(ri, j1, a1, s.c.rhoT1 * tangentScale, 2);
        }
        g[0] += j0.x * f0 + j1.x * f1;
        g[1] += j0.y * f0 + j1.y * f1;
        g[2] += j0.z * f0 + j1.z * f1;
        g[3] += a0.x * f0 + a1.x * f1;
        g[4] += a0.y * f0 + a1.y * f1;
        g[5] += a0.z * f0 + a1.z * f1;
    }
    if(!UpperOnly)
        avbdSymmetrizeUpper6(H);
}

double AvbdDynamicsContext::localBlockInertialEnergy(PxU32 i,const PxTransform& pose) const
{
    return avbdRigidInertialEnergy(mBodies[i], pose.p, pose.q);
}

bool AvbdDynamicsContext::localRowDomainAdmissible(const AvbdRowConstRef& row,const AvbdRigidPoseView& poses)
{
    if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
    {
        PxU32 visits=0;
        const bool valid=avbdNodalContactPath(mNodalContacts[row.header().geometryIndex-1],
            [&](PxU32 b){return mBlocks[b].particle->p;},poses,mStep.countNodalSolves?&visits:NULL);
        if(mStep.countNodalSolves){PxAtomicIncrement(&mStep.localPrimalQueries);PxAtomicAdd(&mStep.localPrimalPointVisits,PxI64(visits));}
        return valid;
    }
    if(row.header().kernelId==eAVBD_ROW_KERNEL_NP_CONTACT)
        return localNpCandidateAdmissible(row,poses);
    return true;
}

void AvbdDynamicsContext::sampleLocalBlock(const AvbdLocalBlockState& state,PxU32 begin,PxU32 end,
    AvbdLocalPartial& partial,bool trial)
{
    PX_ASSERT(end>=begin && end-begin<=AvbdLocalWork::RowLimit);
    if(end<begin || end-begin>AvbdLocalWork::RowLimit){PxAtomicExchange(&mLocalDomainFailed,1);return;}
    if(!trial)partial=AvbdLocalPartial();else {partial.energy=0;partial.valid=true;}
    const PxU32 i=state.body;
    const PxTransform& pose=trial?state.candidate:state.original;
    const AvbdRigidPoseView poses={mBodies,&i,&pose,1};
    partial.valid=pose.isSane();auto& block=partial.model;
    const PxReal invH2=1.f/(mDt*mDt);
    for(PxU32 slot=begin;slot<end;++slot)
    {
        const PxU32 r=mRowProgram.blockRows[slot];const auto& row=mRows[r];
        if(partial.valid)partial.valid=localRowDomainAdmissible(row,poses);
        if(trial)
        {if(state.scalar)partial.energy+=rigidRowEnergy(r,i,poses,invH2);continue;}
        if(row.header().flags&eAVBD_ROW_INACTIVE)continue;
        partial.scalar &= !((row.header().flags&eAVBD_ROW_CONTACT) && row.scalar().positionTangent && row.scalar().c.mu>0);
        // Once any leaf finds non-associated friction, the reduced scalar
        // energies are unused. No false Coulomb energy oracle is introduced.
        if(partial.scalar)partial.energy+=rigidRowEnergy(r,i,poses,invH2);
        AvbdRigidAssembly rowBlock={};rowBlock.consistent=true;accumulateRigidConstraintRow(i,r,invH2,rowBlock);
        if(!rowBlock.consistent){PxAtomicExchange(&mLocalDomainFailed,1);return;}
        for(PxU32 d=0;d<6;++d)
        {block.gradient[d]+=rowBlock.gradient[d];for(PxU32 k=0;k<6;++k)
            {block.K[6*d+k]+=rowBlock.hessian[d][k];block.M[6*d+k]+=rowBlock.hessian[d][k];}}
    }
}

void AvbdDynamicsContext::directLocalBlock(AvbdLocalBlockState& state,const AvbdLocalPartial& partial)
{
    const auto& b=mBodies[state.body];AvbdNonlinearBlock block=partial.model;
    block.locked=b.core?PxU32(b.core->lockFlags):0;
    if(state.body<mLocalTranslationClosed.size() && mLocalTranslationClosed[state.body])block.locked |= 7;
    if(b.hasArticEffMass)
    {
        const AvbdArticProxy& px = *b.articProxy;
        const PxVec3 dp = b.p - b.pHat;
        const PxVec3 dth = avbdQuatLogWorld(b.qHat, b.q);
        const double x[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
        for(PxU32 d = 0; d < 6; ++d)
        {
            block.gradient[d] += double(px.forceBias[d]);
            for(PxU32 k = 0; k < 6; ++k)
            {
                const double h = double(px.effMassInvH2(d, k));
                block.K[6 * d + k] += h;
                block.M[6 * d + k] += h;
                block.gradient[d] += h * x[k];
            }
        }
    }
    else
    {
        const PxMat33d inertia(avbdOgcDouble(b.inertiaWorldInvH2.column0),avbdOgcDouble(b.inertiaWorldInvH2.column1),avbdOgcDouble(b.inertiaWorldInvH2.column2));
        const auto rotation=avbdRotationInertialPotential<double>(avbdNpRotation(b.qHat),avbdNpRotation(b.q),inertia);
        const auto displacement=avbdOgcDouble(b.p)-avbdOgcDouble(b.pHat);
        for(PxU32 d=0;d<3;++d)
        {
            block.K[7*d]+=b.massInvH2;block.M[7*d]+=b.massInvH2;
            block.gradient[d]+=double(b.massInvH2)*displacement[d];block.gradient[d+3]+=rotation.gradient[d];
            for(PxU32 k=0;k<3;++k)
            {block.K[6*(d+3)+k+3]+=rotation.gaussNewton[d][k];block.M[6*(d+3)+k+3]+=rotation.gaussNewton[d][k];}
        }
    }
    AvbdNonlinearBlockArgs args={&block};mKernels.launch(AVBD_NONLINEAR_BLOCK,&args);
    if(!block.solved){PxAtomicExchange(&mLocalDomainFailed,1);state.done=true;return;}
    for(PxU32 d=0;d<3;++d)
    {state.dp[d]=PxReal(block.step[d]);state.dth[d]=PxReal(block.step[d+3]);
        state.gradientLinear[d]=PxReal(block.gradient[d]);state.gradientAngular[d]=PxReal(block.gradient[d+3]);}
    for(PxU32 d=0;d<6;++d)for(PxU32 k=0;k<6;++k)state.metric[d][k]=PxReal(block.M[6*d+k]);
    if(!state.dp.isFinite() || !state.dth.isFinite() || !state.gradientLinear.isFinite() || !state.gradientAngular.isFinite())
    {PxAtomicExchange(&mLocalDomainFailed,1);state.done=true;return;}
    state.scalar=partial.scalar;state.initialFeasible=partial.valid;
    state.initialEnergy=partial.energy+localBlockInertialEnergy(state.body,state.original);
    state.candidate=state.original;avbdApplyDelta(state.candidate,state.dp,state.dth);
}

struct physx::Dy::AvbdRigidTrialStep
{
    // Test the actual displacement against its local descent model before
    // reading any incident row. Initially infeasible blocks retain recovery.
    PxVec3 dp,dth;
    PxReal slope;
    bool admissible;

    explicit AvbdRigidTrialStep(const AvbdLocalBlockState& state)
        : dp(state.candidate.p-state.original.p),
          dth(avbdAcceptedRotationDisplacement(state.original.q,state.candidate.q)),
          slope(state.gradientLinear.dot(dp)+state.gradientAngular.dot(dth)),admissible(true)
    {
        if(!state.initialFeasible)return;
        if(state.scalar){admissible=slope<=0;return;}
        const double delta[6]={dp.x,dp.y,dp.z,dth.x,dth.y,dth.z};double quadratic=0;
        for(PxU32 r=0;r<6;++r)for(PxU32 c=0;c<6;++c)quadratic+=delta[r]*state.metric[r][c]*delta[c];
        admissible=std::isfinite(quadratic) && double(slope)+.5*quadratic<=0;
    }
};

void AvbdDynamicsContext::finishLocalBlockTrial(AvbdLocalBlockState& state,const AvbdLocalPartial& partial,const AvbdRigidTrialStep& trial)
{
    PxAtomicIncrement(&mStep.localSearchTrials);
    bool accepted=trial.admissible && partial.valid;
    if(accepted && state.scalar)
    {
        const double energy=partial.energy+localBlockInertialEnergy(state.body,state.candidate);
        accepted=std::isfinite(energy) && (!state.initialFeasible || energy<=state.initialEnergy+1.e-4f*trial.slope);
    }
    const auto& dp=trial.dp;const auto& dth=trial.dth;
    if(accepted)
    {
        const PxU32 i=state.body;state.done=true;mBodies[i].p=state.candidate.p;mBodies[i].q=state.candidate.q;
        state.result=PxMax(dp.magnitude()/PxMax(getLengthScale(),1.e-6f)/AVBD_ARTIC_POSITION_REL_TOL,dth.magnitude()/AVBD_ARTIC_ROTATION_TOL);
        mPrimalSteps[i]=state.result;
        if(state.candidate.p!=state.original.p || !(state.candidate.q==state.original.q))mPrimalChangedIteration[i]=mStep.iteration+1;
        return;
    }
    if(++state.search==AvbdLocalWork::SearchLimit)
    {
        state.done=true;PxAtomicIncrement(&mStep.localSearchExhausted);
        if(!state.initialFeasible)requestStepRecovery();
        return;
    }
    state.fraction*=.5f;state.candidate=state.original;
    avbdApplyDelta(state.candidate,state.dp*state.fraction,state.dth*state.fraction);
}

PxReal AvbdDynamicsContext::solveLocalRigidBlock(PxU32 i)
{
    AvbdLocalBlockState state;state.body=i;state.original=PxTransform(mBodies[i].p,mBodies[i].q);
    AvbdLocalPartial partial;const PxU32 begin=mRowProgram.blockOffsets[i],end=mRowProgram.blockOffsets[i+1];
    sampleLocalBlock(state,begin,end,partial,false);if(mLocalDomainFailed)return 0;
    return finishRigidAssembly(state,partial);
}

PxReal AvbdDynamicsContext::finishRigidAssembly(AvbdLocalBlockState& state,AvbdLocalPartial& partial)
{
    const PxU32 begin=mRowProgram.blockOffsets[state.body],end=mRowProgram.blockOffsets[state.body+1];
    directLocalBlock(state,partial);
    const PxU32 i=state.body;
    const auto& body=mBodies[i];
    PxU32 locked=body.core?PxU32(body.core->lockFlags):0u;
    if(i<mLocalTranslationClosed.size() && mLocalTranslationClosed[i])locked|=7u;
    double activeJ[4][6]={};
    PxU32 activeCount=0,projAttempts=0;
    bool hasBaseSolve=false;
    double mEff[36]={},gVec[6]={},delta0[6]={};
    for(PxU32 search=0;search<AvbdLocalWork::SearchLimit && !state.done && !mLocalDomainFailed;++search)
    {
        const AvbdRigidTrialStep trial(state);
        if(trial.admissible)sampleLocalBlock(state,begin,end,partial,true);
        // When a tight contact blocks even a quarter of the Newton step,
        // project the 6-DOF direction onto the active contact half-space(s)
        // in the assembled SPD metric so a pinched rigid body can slide/tip.
        if(state.initialFeasible && trial.admissible && !partial.valid && state.search==5u && projAttempts<4u)
        {
            const AvbdRigidPoseView poses={mBodies,&i,&state.candidate,1};
            PxU32 failRow=PX_MAX_U32;
            for(PxU32 slot=begin;slot<end;++slot)
            {
                const PxU32 r=mRowProgram.blockRows[slot];
                if(!localRowDomainAdmissible(mRows[r],poses)){failRow=r;break;}
            }
            if(failRow!=PX_MAX_U32)
            {
                const auto row=mRows[failRow];
                const auto& h=row.header();
                PxVec3 jLin(0),jAng(0);
                if(h.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
                {
                    avbdNodalContactJacobian(row,i,row.scalar().n,mRowSupports,mBlocks,mBodies,contactGeometry(),jLin,jAng);
                    const auto& d=mNodalContacts[h.geometryIndex-1];
                    const PxU32 rigidSide=d.first[0]==i?0u:1u;
                    const auto& shape=d.geometry->shapes[rigidSide];
                    if(shape.kind==PxsContactShapeGeometry::eBOX && jLin.magnitudeSquared()>1.e-12f)
                    {
                        const PxTransform boxPose=PxTransform(body.p,body.q)*shape.shapeToBody;
                        const PxVec3 localDir=boxPose.q.rotateInv(-jLin);
                        const PxVec3 localCorner(
                            localDir.x>=0.f?shape.halfExtents.x:-shape.halfExtents.x,
                            localDir.y>=0.f?shape.halfExtents.y:-shape.halfExtents.y,
                            localDir.z>=0.f?shape.halfExtents.z:-shape.halfExtents.z);
                        const PxVec3 rCorner=boxPose.transform(localCorner)-body.p;
                        const PxVec3 jAngCorner=rCorner.cross(jLin);
                        if(jLin.dot(state.dp)+jAngCorner.dot(state.dth)<jLin.dot(state.dp)+jAng.dot(state.dth))
                            jAng=jAngCorner;
                    }
                }
                else if(h.kernelId==eAVBD_ROW_KERNEL_NP_CONTACT)
                {
                    const bool isA=h.bodyA==i;
                    const PxReal sign=isA?1.f:-1.f;
                    jLin=row.scalar().n*sign;
                    const PxVec3 rWorld=body.q.rotate(isA?row.scalar().c.ogcRA.vec():row.scalar().c.ogcRB.vec());
                    jAng=rWorld.cross(jLin);
                }
                double jRow[6]={double(jLin.x),double(jLin.y),double(jLin.z),double(jAng.x),double(jAng.y),double(jAng.z)};
                double norm2=0.0,jDotCur=0.0;
                const double curDelta[6]={double(state.dp.x),double(state.dp.y),double(state.dp.z),
                    double(state.dth.x),double(state.dth.y),double(state.dth.z)};
                for(PxU32 dIdx=0;dIdx<6;++dIdx)
                {
                    if(locked&(1u<<dIdx))jRow[dIdx]=0.0;
                    norm2+=jRow[dIdx]*jRow[dIdx];
                    jDotCur+=jRow[dIdx]*curDelta[dIdx];
                }
                if(norm2>1.e-12 && jDotCur<0.0)
                {
                    const double invNorm=1.0/std::sqrt(norm2);
                    for(PxU32 dIdx=0;dIdx<6;++dIdx)jRow[dIdx]*=invNorm;
                    bool independent=true;
                    for(PxU32 a=0;a<activeCount && independent;++a)
                    {
                        double dot=0.0;
                        for(PxU32 dIdx=0;dIdx<6;++dIdx)dot+=activeJ[a][dIdx]*jRow[dIdx];
                        if(std::abs(dot)>0.999)independent=false;
                    }
                    if(independent && activeCount<4u)
                    {
                        if(!hasBaseSolve)
                        {
                            gVec[0]=double(state.gradientLinear.x);gVec[1]=double(state.gradientLinear.y);gVec[2]=double(state.gradientLinear.z);
                            gVec[3]=double(state.gradientAngular.x);gVec[4]=double(state.gradientAngular.y);gVec[5]=double(state.gradientAngular.z);
                            double rhs0[6]={};
                            for(PxU32 rIdx=0;rIdx<6;++rIdx)
                            {
                                rhs0[rIdx]=(locked&(1u<<rIdx))?0.0:-gVec[rIdx];
                                for(PxU32 cIdx=0;cIdx<6;++cIdx)
                                {
                                    const bool fixed=(locked&((1u<<rIdx)|(1u<<cIdx)))!=0;
                                    mEff[6*rIdx+cIdx]=fixed?(rIdx==cIdx?1.0:0.0):double(state.metric[rIdx][cIdx]);
                                }
                            }
                            hasBaseSolve=avbdSolveSmallBlock(mEff,rhs0,delta0,6);
                        }
                        if(hasBaseSolve)
                        {
                            for(PxU32 dIdx=0;dIdx<6;++dIdx)activeJ[activeCount][dIdx]=jRow[dIdx];
                            ++activeCount;
                            double R[4][6]={};
                            bool ok=true;
                            for(PxU32 a=0;a<activeCount && ok;++a)
                                ok=avbdSolveSmallBlock(mEff,activeJ[a],R[a],6);
                            while(ok && activeCount>0)
                            {
                                double S[36]={},sRhs[6]={},mu[6]={};
                                for(PxU32 a=0;a<activeCount;++a)
                                {
                                    double jd=0.0;
                                    for(PxU32 dIdx=0;dIdx<6;++dIdx)jd+=activeJ[a][dIdx]*delta0[dIdx];
                                    sRhs[a]=-jd;
                                    for(PxU32 b=0;b<activeCount;++b)
                                    {
                                        double sab=0.0;
                                        for(PxU32 dIdx=0;dIdx<6;++dIdx)sab+=activeJ[a][dIdx]*R[b][dIdx];
                                        S[6*a+b]=sab;
                                    }
                                }
                                if(!avbdSolveSmallBlock(S,sRhs,mu,activeCount)){ok=false;break;}
                                PxU32 worst=PX_MAX_U32;double minMu=0.0;
                                for(PxU32 a=0;a<activeCount;++a)
                                    if(mu[a]<minMu){minMu=mu[a];worst=a;}
                                if(worst!=PX_MAX_U32)
                                {
                                    --activeCount;
                                    for(PxU32 a=worst;a<activeCount;++a)
                                        for(PxU32 dIdx=0;dIdx<6;++dIdx){activeJ[a][dIdx]=activeJ[a+1][dIdx];R[a][dIdx]=R[a+1][dIdx];}
                                    continue;
                                }
                                double proj[6];
                                for(PxU32 dIdx=0;dIdx<6;++dIdx)
                                {
                                    proj[dIdx]=delta0[dIdx];
                                    for(PxU32 a=0;a<activeCount;++a)proj[dIdx]+=mu[a]*R[a][dIdx];
                                }
                                double slope=0.0,quad=0.0;
                                bool finite=true;
                                for(PxU32 rIdx=0;rIdx<6;++rIdx)
                                {
                                    finite&=std::isfinite(proj[rIdx]);
                                    slope+=gVec[rIdx]*proj[rIdx];
                                    for(PxU32 cIdx=0;cIdx<6;++cIdx)quad+=proj[rIdx]*double(state.metric[rIdx][cIdx])*proj[cIdx];
                                }
                                if(finite && slope<0.0 && slope+0.5*quad<=0.0)
                                {
                                    state.dp=PxVec3(PxReal(proj[0]),PxReal(proj[1]),PxReal(proj[2]));
                                    state.dth=PxVec3(PxReal(proj[3]),PxReal(proj[4]),PxReal(proj[5]));
                                    state.fraction=1.0f;
                                    state.search=0;
                                    state.candidate=state.original;
                                    avbdApplyDelta(state.candidate,state.dp,state.dth);
                                    ++projAttempts;
                                    search=PX_MAX_U32;
                                }
                                break;
                            }
                            if(search==PX_MAX_U32)continue;
                        }
                    }
                }
            }
        }
        finishLocalBlockTrial(state,partial,trial);
    }
    return state.result;
}

template<class Work>void AvbdDynamicsContext::solveLocalWorkJobImpl(PxU32 job,Work& work)
{
    if(work.phase==AvbdLocalWork::Direction || work.phase==AvbdLocalWork::Accept)
    {
        auto& state=work.states[job];if(state.done)return;
        if(state.body>=mBodies.size())
        {
            auto& trial=work.nodalTrials[job];auto& rows=work.nodal[state.root];
            if(work.phase==AvbdLocalWork::Direction)beginNodalTrial(state.body,rows,trial);
            else
            {
                const auto& sample=work.nodalEnergy[state.root];
                acceptNodalTrial(state.body,rows,trial,sample);
                state.search+=1+sample.excluded;
                if(state.search>=AvbdLocalWork::SearchLimit)trial.done=true;
                else if(sample.excluded)
                {
                    trial.fraction/=AvbdNodalReal(1u<<sample.excluded);
                    makeNodalCandidate(trial);
                }
            }
            state.done=trial.done;
            return;
        }
        if(work.phase==AvbdLocalWork::Direction)directLocalBlock(state,work.partials[state.root]);
        else finishLocalBlockTrial(state,work.partials[state.root],AvbdRigidTrialStep(state));
        return;
    }
    const bool leaf=work.phase==AvbdLocalWork::Assemble || work.phase==AvbdLocalWork::Trial;
    PxU32 id;const auto node=work.locate(job,id);
    const auto& state=work.states[node.state];if(state.done)return;
    if(state.body>=mBodies.size())
    {
        if(work.phase==AvbdLocalWork::Assemble){work.nodal[id]=AvbdNodalAssembly();assembleNodalRows(state.body,node.begin,node.end,work.nodal[id]);return;}
        if(work.phase==AvbdLocalWork::ReduceAssembly)
        {work.nodal[id]=work.nodal[node.left];work.nodal[id].add(work.nodal[node.right]);return;}
        if(work.phase==AvbdLocalWork::Trial)
        {
            sampleNodalTrial(state.body,node.begin,node.end,work.nodalTrials[node.state],state.search,work.nodalEnergy[id]);return;
        }
        if(work.phase==AvbdLocalWork::ReduceTrial)
        {
            const auto& a=work.nodalEnergy[node.left];const auto& b=work.nodalEnergy[node.right];
            work.nodalEnergy[id]={a.energy+b.energy,a.valid && b.valid,PxMax(a.excluded,b.excluded)};return;
        }
    }
    if(leaf)sampleLocalBlock(state,node.begin,node.end,work.partials[id],work.phase==AvbdLocalWork::Trial);
    else
    {
        AvbdLocalReductionArgs args={&work.partials[node.left],&work.partials[node.right],&work.partials[id],work.phase==AvbdLocalWork::ReduceTrial};
        mKernels.launch(AVBD_LOCAL_REDUCTION,&args);
    }
}
void AvbdDynamicsContext::solveLocalWorkJob(PxU32 job)
{solveLocalWorkJobImpl(job,*mLocalWork);}
void AvbdDynamicsContext::solveUnifiedWideJob(PxU32 scope,PxU32 phase,PxU32 level,PxU32 job)
{
    auto& u=*mColorTasks->unified;
    AvbdLocalWorkView work(u.work,u.rootForScope[scope],phase,level);
    solveLocalWorkJobImpl(job,work);
}

void AvbdDynamicsContext::solvePrimalBody(PxU32 i, PxReal invH2,
	PxVec3& outDp, PxVec3& outDth, PxVec3& gradientLinear,
	PxVec3& gradientAngular, PxReal (*metric)[6],
	bool* outScalarObjective, double* outInitialEnergy)
{
	outDp = PxVec3(0.0f);
	outDth = PxVec3(0.0f);
	gradientLinear = gradientAngular = PxVec3(0.0f);
	if(outScalarObjective) *outScalarObjective = true;
	if(outInitialEnergy) *outInitialEnergy = 0.0;
	AvbdSolverBody& b = mBodies[i];
	if(b.invMass == 0.0f || b.isKinematic)
		return;

	AvbdRigidAssembly output = {};
	PxReal (&H)[6][6] = output.hessian;
	PxReal (&g)[6] = output.gradient;
	const PxU32 locked = b.core ? PxU32(b.core->lockFlags) : 0;
	output.lockedMask = locked;
	double energy = initializeRigidMaterial<true>(b, H, g);
	if(!mStep.localBudget)
		energy = double(PxReal(energy));

	bool scalarObj = true;
	bool* trackScalarPtr = outScalarObjective ? &scalarObj : NULL;
	double* energyPtr = (outScalarObjective && outInitialEnergy && !mStep.pointNetworkRetired) ? &energy : NULL;

	const PxU32 rowBegin = mRowProgram.blockOffsets[i];
	const PxU32 rowEnd = mRowProgram.blockOffsets[i + 1];
	const PxMat33 RSelf(b.q);
	const PxVec3 pSelf = b.p;
	const bool hasJointBoost = !mJoints.empty() && b.invMass > 1.0e-12f;
	const PxReal boostFloor = hasJointBoost ? (AVBD_CONTACT_JOINT_BOOST_FRACTION * invH2 / b.invMass) : 0.0f;
	PxU32 cachedOther = PX_MAX_U32;
	PxVec3 cachedOtherP(0.0f);
	PxMat33 cachedOtherR(PxIdentity);
	for(PxU32 slot = rowBegin; slot < rowEnd; ++slot)
	{
		const PxU32 ri = mRowProgram.blockRows[slot];
		const AvbdRowConstRef row = mRows[ri];
		const AvbdRow& hdr = row.header();
		if((hdr.flags & eAVBD_ROW_INACTIVE) || pointRowRetired(hdr.bodyA, hdr.bodyB))
			continue;

		// Zero-pack orthonormal-basis fast path for pure rigid contact rows:
		// caches RSelf and partner rotation matrices across manifold points and
		// collapses (n, t0, t1) into isotropic + rank-1 Hessian and single cross-product gradient.
		if((hdr.flags & eAVBD_ROW_CONTACT) != 0 && !hdr.supportCount && hdr.bodyA != hdr.bodyB)
		{
			const bool isA = (hdr.bodyA == i);
			if(!isA && hdr.bodyB != i)
				continue;
			const AvbdScalarRowPayload& s = row.scalar();
			const PxVec3 rWorldSelf = RSelf.transform(isA ? s.c.ogcRA.vec() : s.c.ogcRB.vec());
			const PxVec3 pSelfPt = pSelf + rWorldSelf;
			const PxU32 otherIdx = isA ? hdr.bodyB : hdr.bodyA;
			const PxVec3 rOther = isA ? s.c.ogcRB.vec() : s.c.ogcRA.vec();
			PxVec3 pOther = rOther;
			PxVec3 curOther(0.0f);
			if(otherIdx != PX_MAX_U32)
			{
				if(otherIdx != cachedOther)
				{
					const AvbdSolverBody& bOther = mBodies[otherIdx];
					cachedOther = otherIdx;
					cachedOtherP = bOther.p;
					cachedOtherR = PxMat33(bOther.q);
				}
				pOther = cachedOtherP + cachedOtherR.transform(rOther);
				curOther = pOther;
			}

			const PxReal sign = isA ? 1.0f : -1.0f;
			const PxReal rawC = s.n.dot(isA ? (pSelfPt - pOther) : (pOther - pSelfPt)) + s.c.contactOffset;
			const PxReal c0Neg = PxMin(s.C0, 0.0f);
			const PxReal C = (s.c.contactRadius > 0.0f) ? rawC : (rawC - AVBD_ALPHA * c0Neg);
			const AvbdContactPotential potential = avbdNpContactPotential(row, C);
			const PxReal hessN = s.c.restitution < 0 && s.c.contactRadius <= 0 ? potential.curvature :
				(hasJointBoost ? PxMax(s.rho, boostFloor) : s.rho);
			const PxReal coeff = potential.gradient;
			const bool hasPosTan = (s.c.mu > 0.0f && s.positionTangent != 0);

			if(hasPosTan && (s.startRelAnchorValid & 3u) == 3u)
			{
				if(trackScalarPtr) *trackScalarPtr = false;
				const PxVec3 t1 = s.tangent1();
				const PxVec3 rel = isA ? ((pSelfPt - curOther) - s.c.startRelAnchor) : ((curOther - pSelfPt) - s.c.startRelAnchor);
				const PxReal c0 = (1.0f - AVBD_ALPHA) * s.c.tangentC0 + s.c.t0.dot(rel);
				const PxReal c1 = (1.0f - AVBD_ALPHA) * s.c.tangentC1 + t1.dot(rel);
				PxReal f0, f1;
				(void)avbdPositionTangents(coeff, s.c.mu, c0, c1, s.c.rhoT0, s.c.rhoT1, s.c.lambdaT0, s.c.lambdaT1, f0, f1, NULL, mNpResponses[ri].slidingFriction);

				const PxVec3 fTotal = (s.n * coeff + s.c.t0 * f0 + t1 * f1) * sign;
				const PxVec3 tauTotal = rWorldSelf.cross(fTotal);
				g[0] += fTotal.x; g[1] += fTotal.y; g[2] += fTotal.z;
				g[3] += tauTotal.x; g[4] += tauTotal.y; g[5] += tauTotal.z;

				const PxReal wt0 = hasJointBoost ? PxMax(s.c.rhoT0, boostFloor) : s.c.rhoT0;
				const PxReal wt1 = hasJointBoost ? PxMax(s.c.rhoT1, boostFloor) : s.c.rhoT1;
				const PxReal rx = rWorldSelf.x, ry = rWorldSelf.y, rz = rWorldSelf.z;
				const PxReal wrx = wt0 * rx, wry = wt0 * ry, wrz = wt0 * rz;
				H[0][0] += wt0; H[0][4] += wrz; H[0][5] -= wry;
				H[1][1] += wt0; H[1][3] -= wrz; H[1][5] += wrx;
				H[2][2] += wt0; H[2][3] += wry; H[2][4] -= wrx;
				H[3][3] += wry * ry + wrz * rz;
				H[3][4] -= wrx * ry;
				H[3][5] -= wrx * rz;
				H[4][4] += wrx * rx + wrz * rz;
				H[4][5] -= wry * rz;
				H[5][5] += wrx * rx + wry * ry;

				const PxReal dwN = hessN - wt0;
				if(dwN != 0.0f)
					avbdAddOuterUpper6(H, s.n, rWorldSelf.cross(s.n), dwN);
				const PxReal dw1 = wt1 - wt0;
				if(dw1 != 0.0f)
					avbdAddOuterUpper6(H, t1, rWorldSelf.cross(t1), dw1);
				continue;
			}

			if(!hasPosTan)
			{
				if(trackScalarPtr && *trackScalarPtr && energyPtr)
				{
					double rowVal = 0.0;
					if((hdr.flags & eAVBD_ROW_UNILATERAL) != 0)
					{
						PxReal energyC = C;
						if(s.c.contactRadius <= 0.0f && c0Neg < 0.0f)
						{
							const bool aArtic = (hdr.bodyA < mBodies.size() && mBodies[hdr.bodyA].hasArticEffMass);
							const bool bArtic = (hdr.bodyB < mBodies.size() && mBodies[hdr.bodyB].hasArticEffMass);
							const bool staticOther = (hdr.bodyA == PX_MAX_U32 || hdr.bodyB == PX_MAX_U32);
							if((aArtic || bArtic) && staticOther)
							{
								const PxReal recover = PxMin(-0.25f * c0Neg, 0.025f * PxMax(getLengthScale(), 1.0e-3f));
								energyC = rawC - (c0Neg + recover);
							}
						}
						rowVal = (energyC == C) ? double(potential.energy) : double(avbdNpContactPotential(row, energyC).energy);
					}
					else
						rowVal = double(avbdBoundedRowEnergy(C, s.rho, s.lambda, s.minLambda, s.maxLambda));
					*energyPtr = mStep.localBudget ? (*energyPtr + rowVal) : double(PxReal(*energyPtr + rowVal));
				}
				const PxVec3 jLin = s.n * sign;
				const PxVec3 jAng = rWorldSelf.cross(jLin);
				avbdAddOuterUpper6(H, jLin, jAng, hessN);
				g[0] += jLin.x * coeff; g[1] += jLin.y * coeff; g[2] += jLin.z * coeff;
				g[3] += jAng.x * coeff; g[4] += jAng.y * coeff; g[5] += jAng.z * coeff;
				continue;
			}
		}

		accumulateRigidConstraintRow<AvbdRigidAssembly, true>(i, ri, invH2, output, trackScalarPtr, energyPtr);
	}

	if(outScalarObjective) *outScalarObjective = scalarObj;
	if(outInitialEnergy) *outInitialEnergy = scalarObj ? energy : 0.0;

	avbdKernelRestrictUpper6(H, g, locked);
	gradientLinear = PxVec3(g[0], g[1], g[2]);
	gradientAngular = PxVec3(g[3], g[4], g[5]);
	for(PxU32 d = 0; d < 6; ++d)
		H[d][d] += AVBD_REG;
	if(metric)
	{
		avbdSymmetrizeUpper6(H);
		PxMemCopy(metric, H, sizeof(H));
	}

	if(b.motion.kind)
	{
		// Minimize the local quadratic on the exact tangent, not by
		// projecting an unconstrained six-dimensional Newton step.
		const PxU32 offset = b.motion.kind == AvbdAxialMotion::Slide ? 0u : 3u;
		const PxVec3& axis = b.motion.axis;
		PxReal curvature = 0;
		for(PxU32 r = 0; r < 3; ++r)
			for(PxU32 c = r; c < 3; ++c)
				curvature += (r == c ? 1 : 2) * axis[r] * H[offset+r][offset+c] * axis[c];
		const PxReal derivative = axis.dot(offset ? gradientAngular : gradientLinear);
		if(!(curvature > 0)) return;
		PxReal step = -derivative / curvature;
		// A unilateral stop bounds the physical angle, while avbdApplyDelta
		// accepts a Cayley increment. Restrict before crossing the chart cut.
		for(PxU32 slot = rowBegin; slot < rowEnd; ++slot)
		{
			const AvbdRowConstRef row = mRows[mRowProgram.blockRows[slot]];
			if((row.header().flags & (eAVBD_ROW_CONTACT | eAVBD_ROW_UNILATERAL)) != eAVBD_ROW_UNILATERAL)
				continue;
			const auto& s = row.scalar();
			const bool sideA = row.header().bodyA == i;
			const PxReal j = axis.dot(offset ? (sideA ? s.j.jAngA.vec() : s.j.jAngB.vec()) : (sideA ? s.j.jLinA.vec() : s.j.jLinB.vec()));
			if(j * step >= 0) continue;
			const PxReal room = PxMax(0.f, avbdEvalC(row, mBodies)) / PxAbs(j);
			if(room < PxAbs(step) && (!offset || room < PxPi))
			{
				const PxReal bound = offset ? 2 * PxTan(0.5f * room) : room;
				step = PxClamp(step, -bound, bound);
			}
		}
		(offset ? outDth : outDp) = axis * step;
		return;
	}
	const PxReal rhs[6] = { -g[0], -g[1], -g[2], -g[3], -g[4], -g[5] };
	PxReal x[6];
	if(!avbdKernelLdlt6Upper(H, rhs, x))
		return;
	PxVec3 dpSolve(x[0], x[1], x[2]);
	PxVec3 dthSolve(x[3], x[4], x[5]);
	avbdProjectLockedDelta(b, dpSolve, dthSolve);

	outDp = dpSolve;
	outDth = dthSolve;
}

void AvbdDynamicsContext::compileHeterogeneousBlocks()
{
	mBlocks.clear();
	mBlocks.reserve(mBodies.size());
	for(PxU32 bodyIndex = 0; bodyIndex < mBodies.size(); ++bodyIndex)
	{
		AvbdBlock block;
		block.objectIndex = bodyIndex;
		block.stateIndex = PX_MAX_U32;
		block.particle = NULL;
		block.type = eAVBD_BLOCK_RIGID6;
		block.particleKernel = eAVBD_PARTICLE_KERNEL_NONE;
		mBlocks.pushBack(block);
	}
	for(PxU32 cacheIndex = 0; cacheIndex < mIslandSoftCache.size(); ++cacheIndex)
	{
		AvbdIslandSoftCache& cache = mIslandSoftCache[cacheIndex];
		cache.blockStart = mBlocks.size();
		if(!cache.coupled || cache.liveStamp != mIslandSoftLiveStamp ||
			!cache.particles)
			continue;
		mBlocks.reserve(mBlocks.size() + cache.nbParticles);
		for(PxU32 particleIndex = 0; particleIndex < cache.nbParticles;
			++particleIndex)
		{
			AvbdBlock block;
			block.objectIndex = cacheIndex;
			block.stateIndex = particleIndex;
			block.particle = cache.particles + particleIndex;
			block.type = eAVBD_BLOCK_PARTICLE3;
			block.particleKernel = eAVBD_PARTICLE_KERNEL_TET;
			mBlocks.pushBack(block);
		}
	}
	for(PxU32 cacheIndex = 0; cacheIndex < mIslandSurfaceCache.size(); ++cacheIndex)
	{
		AvbdIslandSurfaceCache& cache = mIslandSurfaceCache[cacheIndex];
		cache.blockStart = mBlocks.size();
		if(cache.liveStamp != mIslandSurfaceLiveStamp || !cache.particles || cache.sheetAdmitted)
			continue;
		mBlocks.reserve(mBlocks.size() + cache.nbParticles);
		for(PxU32 particleIndex = 0; particleIndex < cache.nbParticles;
			++particleIndex)
		{
			AvbdBlock block;
			block.objectIndex = cacheIndex;
			block.stateIndex = particleIndex;
			block.particle = cache.particles + particleIndex;
			block.type = eAVBD_BLOCK_PARTICLE3;
			block.particleKernel = eAVBD_PARTICLE_KERNEL_TRIANGLE;
			mBlocks.pushBack(block);
		}
	}
}

void AvbdDynamicsContext::compileRowProgram()
{
    if(mSurfacePrefix.empty() && mRowSupports.empty() && !mStep.hasParticleBlocks && mBlocks.size() == mBodies.size())
    {
        const bool allDual = true;
        const bool fastValid = mRowProgram.compileBinary(mRows.size(), mBlocks.size(),
            [&](PxU32 index, PxU32& a, PxU32& b)
        {
            const AvbdRow& h = mRows[index].header();
            if((h.bodyA != PX_MAX_U32 && h.bodyA >= mBodies.size()) ||
               (h.bodyB != PX_MAX_U32 && h.bodyB >= mBodies.size()) ||
               h.supportStart || h.supportCount) return false;
            if(!allDual)
            {
                const auto kernel = h.kernelId;
                if(!avbdIsNodalMaterial(kernel))
                    mRowProgram.dualRows.append(index);
            }
            a = h.bodyA; b = h.bodyB;
            return true;
        }, allDual);
        if(!fastValid)
        {
            PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
                "AVBD row contains an undeclared block or invalid support range; step not published.");
            PxAtomicExchange(&mLocalDomainFailed, 1);
            return;
        }
        mLocalTetScratch.resize(0);
        return;
    }
    mTopologyCache.valid = false;
    const bool valid = mRowProgram.compile(mRows.size(), mBlocks.size(),
        [&](PxU32 index, const auto& emit)
    {
        const AvbdRowConstRef& row = mRows[index];
        if((row.header().bodyA != PX_MAX_U32 && row.header().bodyA >= mBodies.size()) ||
            (row.header().bodyB != PX_MAX_U32 && row.header().bodyB >= mBodies.size()) ||
            row.header().supportStart > mRowSupports.size() ||
            row.header().supportCount > mRowSupports.size() - row.header().supportStart) return false;
        // These energy kernels have no multiplier update. Pure membrane
        // history is a final-iteration operation in the same dual phase.
        const auto kernel=row.header().kernelId;
        if(kernel==eAVBD_ROW_KERNEL_NODAL_SHELL)mRowProgram.historyRows.append(index);
        else if(!avbdIsNodalMaterial(kernel))mRowProgram.dualRows.append(index);
        emit(row.header().bodyA); emit(row.header().bodyB);
        for(PxU32 s = row.header().supportStart; s < row.header().supportStart + row.header().supportCount; ++s)
            emit(mRowSupports[s].block);
        return true;
    },&mSurfacePrefix);
    if(!valid)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
            "AVBD row contains an undeclared block or invalid support range; step not published.");
        PxAtomicExchange(&mLocalDomainFailed, 1);
        return;
    }
    bool hasSeparatedTets=false;
    if(!mIslandSoftCache.empty())
        for(PxU32 i=0;i<mNodalContacts.size();++i)
            if(mNodalContacts[i].projection==AvbdNodalContact::SeparatedTets){hasSeparatedTets=true;break;}
    mLocalTetScratch.resize(hasSeparatedTets ? mRowProgram.blockRows.size() : 0u);
}

void AvbdDynamicsContext::compileVelocityComponents(PxArray<PxU32>& parents) const
{
    mRowProgram.components(parents, [&](PxU32 index)
    {
        const AvbdBlock& block = mBlocks[index];
        return block.type == eAVBD_BLOCK_RIGID6 ? avbdBodyResponds(mBodies[block.objectIndex]) :
            block.particle && block.particle->invMass > 0.0f;
    }, [&](PxU32 row) { return !(mRows[row].header().flags & eAVBD_ROW_INACTIVE); });
}

void AvbdDynamicsContext::clipRigidContactStep(PxU32 i, PxVec3& dp,
	PxVec3& dth) const
{
  // Directional pair trust region.  A core-overlap row retains the soft
  // endpoint's remaining inertial displacement so both endpoints leave the
  // invalid topology coherently.  Once live clearance is positive, row C
  // owns the shell and replaying pHat-p would oppose elastic separation.
  if(!mStep.hasParticleBlocks || i + 1 >= mRowProgram.blockOffsets.size())
    return;
  const PxReal tolerance = 1.0e-6f;
  auto candidateGap = [&](const AvbdRowConstRef& row, PxReal fraction)
  {
    PxTransform candidateBody(mBodies[i].p,mBodies[i].q);
    avbdApplyDelta(candidateBody,dp*fraction,dth*fraction);
    const AvbdRigidPoseView poses={mBodies,&i,&candidateBody,1};
    return avbdHeterogeneousRowC(row,mRowSupports,mBlocks,poses,contactGeometry())+
      PxReal(avbdHeterogeneousAdmissionOffset(row));
  };
  auto rigidJacobian = [&](const AvbdRowConstRef& row, PxVec3& jLin, PxVec3& jAng)
  {
    jLin = PxVec3(0.0f);
    jAng = PxVec3(0.0f);
    for(PxU32 supportIndex = row.header().supportStart;
        supportIndex < row.header().supportStart + row.header().supportCount; ++supportIndex)
    {
      if(supportIndex >= mRowSupports.size()) break;
      const AvbdRowSupport& support = mRowSupports[supportIndex];
      if(support.block != i || support.block >= mBlocks.size())
        continue;
      PxVec3 supportLin, supportAng;
      if(avbdHeterogeneousSupportJacobian(row, support,
          mBlocks[support.block], mBodies, contactGeometry(), mRowSupports, mBlocks, supportLin, supportAng))
      {
        jLin += supportLin;
        jAng += supportAng;
      }
    }
  };
  for(PxU32 slot = mRowProgram.blockOffsets[i];
      slot < mRowProgram.blockOffsets[i + 1]; ++slot)
  {
    if(slot >= mRowProgram.blockRows.size()) break;
    const PxU32 rowIndex = mRowProgram.blockRows[slot];
    if(rowIndex >= mRows.size()) continue;
    const AvbdRowConstRef& row = mRows[rowIndex];
    if((row.header().flags & (eAVBD_ROW_CONTACT | eAVBD_ROW_SOFT_PAIR |
        eAVBD_ROW_INACTIVE)) !=
        (eAVBD_ROW_CONTACT | eAVBD_ROW_SOFT_PAIR) || !row.header().supportCount)
      continue;
    const PxReal currentGap = avbdHeterogeneousRowC(row, mRowSupports,
        mBlocks, mBodies, contactGeometry()) +
        PxReal(avbdHeterogeneousAdmissionOffset(row));
    const PxReal lower = PxReal(avbdHeterogeneousAdmissionLower(row,
        double(currentGap)));
    const PxReal rel0 = candidateGap(row, 0.0f);
    const PxReal rel1 = candidateGap(row, 1.0f);
    if(!PxIsFinite(currentGap) || !PxIsFinite(lower) ||
      !PxIsFinite(rel0) || !PxIsFinite(rel1))
    {
      dp = PxVec3(0.0f);
      dth = PxVec3(0.0f);
      return;
    }
    // The contact shell bounds the potential support, not outward motion.
    // Inertial separation must survive warmstart and final BDF unchanged.
    if(rel1 >= lower - tolerance)
      continue;
    if(rel0 > lower + tolerance)
    {
      PxReal lo = 0.0f, hi = 1.0f;
      for(PxU32 iteration = 0; iteration < 10; ++iteration)
      {
        const PxReal mid = 0.5f * (lo + hi);
		if(candidateGap(row, mid) >= lower + tolerance) lo = mid;
        else hi = mid;
      }
      dp *= lo;
      dth *= lo;
      continue;
    }
    PxVec3 jLin, jAng;
    rigidJacobian(row, jLin, jAng);
    const PxReal vn = jLin.dot(dp) + jAng.dot(dth);
    const PxReal metric = jLin.magnitudeSquared() + jAng.magnitudeSquared();
    if(vn < 0.0f && metric > 1.0e-20f)
    {
      const PxReal s = vn / metric;
      dp -= jLin * s;
      dth -= jAng * s;
    }
  }
}

// Final-pose admission follows every candidate transformation.  Checking the
// Newton direction before OGC projection is insufficient: that projection can
// cross another contact, and finite rotation is not its tangent Jacobian.
// Initially overlapping rows may recover, but may not deepen their gap.
bool AvbdDynamicsContext::projectNpCandidate(PxU32 i,PxTransform& candidate) const
{
    if(mStep.localBudget || mNpDomainMode!=2 || mBodies[i].motion.kind) return true;
    if(i+1>=mRowProgram.blockOffsets.size()) return true;
    AvbdOgcProjectionPlanes planes;
    const PxVec3& anchor=mBodies[i].p;
    const PxVec3d target=avbdOgcDouble(candidate.p)-avbdOgcDouble(anchor);
    for(PxU32 slot=mRowProgram.blockOffsets[i];slot<mRowProgram.blockOffsets[i+1];++slot)
    {
        const AvbdRowConstRef& row=mRows[mRowProgram.blockRows[slot]];
        if(row.header().kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT) continue;
        const AvbdNpDomain& domain=mNpDomains[row.header().geometryIndex-1];
        const PxU32 indices[2]={row.header().bodyA,row.header().bodyB};PxTransform poses[2];
        for(PxU32 s=0;s<2;++s)
            poses[s]=indices[s]==i?candidate:(indices[s]<mBodies.size()?
                PxTransform(mBodies[indices[s]].p,mBodies[indices[s]].q):domain.fixedPose[s]);
        AvbdOgcProjectionPlane plane;
        plane.n=domain.normal*(row.header().bodyA==i?1.0:-1.0);
        plane.b=plane.n.dot(target)-avbdNpGap(domain,poses);
        plane.roundoff=0;
        planes.pushBack(plane);
    }
    if(planes.empty()) return true;
    // Geometry restoration must stay in the same public motion subspace as
    // the Newton proposal. Projecting in unrestricted R^3 can move a locked
    // axis even when avbdProjectLockedDelta removed that component above.
    if(mBodies[i].core)
        for(PxU32 axis=0;axis<3;++axis)
            if(mBodies[i].core->lockFlags & PxRigidDynamicLockFlag::Enum(1u<<axis))
            {
                AvbdOgcProjectionPlane plane;
                plane.n=PxVec3d(0);plane.n[axis]=1;plane.b=plane.roundoff=0;
                planes.pushBack(plane);plane.n[axis]=-1;planes.pushBack(plane);
            }
    avbdOgcCompactParallelPlanes(planes);
    PxVec3d projected;
    if(!avbdOgcProjectHalfSpacesExact(planes,target,projected,PxMat33d(PxIdentity))) return false;
    return avbdOgcPublishRegionPoint(anchor,projected,planes,PX_MAX_F32,candidate.p,&anchor);
}

bool AvbdDynamicsContext::rigidContactCandidateAdmissible(PxU32 i,
 const PxTransform& candidate)
{
 if(!candidate.p.isFinite() || !candidate.q.isFinite()) return false;
 if(mNpDomainMode != 2 && mRowSupports.empty()) return true;
 if(i + 1 >= mRowProgram.blockOffsets.size()) return true;
 const AvbdRigidPoseView poses = {mBodies,&i,&candidate,1};
 for(PxU32 slot=mRowProgram.blockOffsets[i];slot<mRowProgram.blockOffsets[i+1];++slot)
 {
  const AvbdRowConstRef& row=mRows[mRowProgram.blockRows[slot]];
  if(mNpDomainMode==2 && !(mStep.localBudget?localNpCandidateAdmissible(row,poses):
      avbdNpCandidateAdmissible(row,mNpDomains,mBodies,poses,mKernels))) return false;

  if(!row.header().supportCount || !(row.header().flags&eAVBD_ROW_CONTACT) ||
   (row.header().flags&eAVBD_ROW_INACTIVE)) continue;
  if(!avbdHeterogeneousCandidateAdmissible(row,mRowSupports,mBlocks,mBodies,
   mBlocks,poses,contactGeometry())) return false;
 }
 return true;
}

template<class PoseView>
double AvbdDynamicsContext::rigidRowEnergy(PxU32 index,PxU32 block,
    const PoseView& poses,PxReal invH2) const
{
    const AvbdRowConstRef& row=mRows[index];
    if((row.header().flags&eAVBD_ROW_INACTIVE)) return 0;
    if(row.header().supportCount && (row.header().flags&eAVBD_ROW_CONTACT))
        return avbdHeterogeneousContactPotential(row,
            avbdHeterogeneousRowC(row,mRowSupports,mBlocks,poses,contactGeometry())).energy;
    if(row.header().kernelId==eAVBD_ROW_KERNEL_ATTACHMENT)
    {
        const PxReal c=avbdHeterogeneousRowC(row,mRowSupports,mBlocks,poses,contactGeometry());
        return c*(row.scalar().lambda+.5f*row.scalar().rho*c);
    }
    const PxReal C=avbdPrimalC(row,poses,getLengthScale());
    PX_UNUSED(block);
    if((row.header().flags&(eAVBD_ROW_CONTACT|eAVBD_ROW_UNILATERAL))==(eAVBD_ROW_CONTACT|eAVBD_ROW_UNILATERAL))
        return avbdNpContactPotential(row,C).energy;
    const PxReal penalty=(row.header().flags&eAVBD_ROW_DRIVE) ? avbdDrivePenalty(row,mBodies) : avbdHardJointPenalty(row,mBodies,invH2,NULL,!mStep.featherstoneCoupling);
    return avbdBoundedRowEnergy(C,penalty,row.scalar().lambda,row.scalar().minLambda,row.scalar().maxLambda);
}

double AvbdDynamicsContext::rigidBlockEnergy(PxU32 i,
    const PxTransform& candidate,PxReal invH2) const
{
    const AvbdSolverBody& original=mBodies[i];
    const AvbdRigidPoseView poses={mBodies,&i,&candidate,1};
    double energy = avbdRigidInertialEnergy(original, candidate.p, candidate.q);
    if(!mStep.localBudget)energy=PxReal(energy);
    for(PxU32 slot=mRowProgram.blockOffsets[i];slot<mRowProgram.blockOffsets[i+1];++slot)
        // The four-point potential is evaluated in double. Round the sum,
        // not the individual contribution before Armijo admission.
    {
        const double value=rigidRowEnergy(mRowProgram.blockRows[slot],i,poses,invH2);
        energy=mStep.localBudget?energy+value:PxReal(energy+value);
    }
    return energy;
}

namespace {
void avbdLaunchLocalGroup(const KernelTable& table,AvbdNonlinearGroup& block)
{AvbdNonlinearGroupArgs args={&block};table.launch(AVBD_NONLINEAR_GROUP,&args);}
void avbdLaunchLocalGroup(const KernelTable& table,AvbdLocalNonlinearGroup& block)
{AvbdLocalNonlinearGroupArgs args={&block};table.launch(AVBD_LOCAL_NONLINEAR_GROUP,&args);}
}
#include "DyAvbdRigidLoopSolve.inl"

void AvbdDynamicsContext::solveLocalRigidGroup(PxU32 root,PxReal invH2)
{
    if(mRigidGroups[root].count<=4)solveLocalRigidGroupKernel<4>(root,invH2);
    else solveLocalRigidGroupKernel<16>(root,invH2);
}

template<PxU32 Capacity> void AvbdDynamicsContext::solveLocalRigidGroupKernel(PxU32 root,PxReal invH2)
{
    auto& group=mRigidGroups[root];++group.attempts;
    PxU64 profileStart=mStep.profile?PxTime::getCurrentCounterValue():0;
    AvbdNonlinearGroupT<Capacity> block;block.count=group.count;
    PxTransform original[Capacity],candidate[Capacity];bool scalar=true;
    double initialEnergy=0;
    for(PxU32 s=0;s<group.count;++s)
    {
        const auto& b=mBodies[group.blocks[s]];original[s]=PxTransform(b.p,b.q);
        block.locked[s]=b.core?PxU32(b.core->lockFlags):0;
        if(group.blocks[s]<mLocalTranslationClosed.size() && mLocalTranslationClosed[group.blocks[s]])block.translationMass[s]=1.0/double(b.invMass);
        if(b.hasArticEffMass)
        {
            const AvbdArticProxy& px = *b.articProxy;
            const PxVec3 dp = b.p - b.pHat;
            const PxVec3 dth = avbdQuatLogWorld(b.qHat, b.q);
            const double x[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
            double e = 0.0;
            for(PxU32 d = 0; d < 6; ++d)
            {
                double qSum = 0.0;
                for(PxU32 k = 0; k < 6; ++k)
                {
                    const double h = double(px.effMassInvH2(d, k));
                    block.K[s][s][6 * d + k] = block.M[s][s][6 * d + k] = h;
                    qSum += h * x[k];
                }
                block.gradient[s][d] = qSum + double(px.forceBias[d]);
                e += 0.5 * x[d] * qSum + x[d] * double(px.forceBias[d]);
            }
            initialEnergy += e;
        }
        else
        {
            const PxMat33d inertia(avbdOgcDouble(b.inertiaWorldInvH2.column0),avbdOgcDouble(b.inertiaWorldInvH2.column1),avbdOgcDouble(b.inertiaWorldInvH2.column2));
            const auto rotation=avbdRotationInertialPotential<double>(avbdNpRotation(b.qHat),avbdNpRotation(b.q),inertia);
            const auto dp=avbdOgcDouble(b.p)-avbdOgcDouble(b.pHat);
            initialEnergy+=.5*double(b.massInvH2)*dp.magnitudeSquared()+rotation.energy;
            for(PxU32 d=0;d<3;++d)
            {
                block.K[s][s][7*d]=block.M[s][s][7*d]=b.massInvH2;
                block.gradient[s][d]=double(b.massInvH2)*dp[d];block.gradient[s][d+3]=rotation.gradient[d];
                for(PxU32 k=0;k<3;++k)block.K[s][s][6*(d+3)+k+3]=block.M[s][s][6*(d+3)+k+3]=rotation.gaussNewton[d][k];
            }
        }
    }
    if(mStep.profile){group.assemblyPartTicks[0]+=PxTime::getCurrentCounterValue()-profileStart;group.assemblyPartRows[0]+=group.count;}
    for(PxU32 slot=0;slot<group.rowCount;++slot)
    {
        const auto& entry=mRigidGroupRows[group.rowStart+slot];const PxU32 r=entry.row;const auto& row=mRows[r];
        if(row.header().flags&eAVBD_ROW_INACTIVE)continue;
        scalar &= !((row.header().flags&eAVBD_ROW_CONTACT) && row.scalar().positionTangent && row.scalar().c.mu>0);
        const PxU64 rowStart=mStep.profile?PxTime::getCurrentCounterValue():0;
        if(scalar)initialEnergy+=rigidRowEnergy(r,entry.representative,mBodies,invH2);
        AvbdGroupFactorT<2> factors[3]={};const PxU32 offsets[2]={0,3};
        PxU32 members[2],memberCount=0;
        for(PxU32 s=0;s<group.count;++s)if(row.header().bodyA==group.blocks[s] || row.header().bodyB==group.blocks[s])
        {
            members[memberCount++]=s;
            AvbdRigidAssemblyT<PxReal,2> a={};a.coupledRows=&r;a.count=1;a.member=memberCount-1;a.factors=factors;a.consistent=true;
            a.factorOffsets=offsets;a.lockedMask=block.locked[s];
            accumulateRigidConstraintRow(group.blocks[s],r,invH2,a);
            if(!a.consistent){PxAtomicExchange(&mLocalDomainFailed,1);return;}
            for(PxU32 d=0;d<6;++d)
            {block.gradient[s][d]+=a.gradient[d];for(PxU32 k=0;k<6;++k)
                {block.K[s][s][6*d+k]+=a.hessian[d][k];block.M[s][s][6*d+k]+=a.hessian[d][k];}}
        }
        if(entry.supportCount>1)for(const auto& f:factors)if(f.curvature!=0)
            block.addRankOne(members,memberCount,f.jacobian,double(f.curvature),true);
        if(mStep.profile)
        {group.assemblyPartTicks[3]+=PxTime::getCurrentCounterValue()-rowStart;++group.assemblyPartRows[3];}
    }
    if(mStep.profile){const PxU64 now=PxTime::getCurrentCounterValue();group.assemblyTicks+=now-profileStart;profileStart=now;}
    avbdLaunchLocalGroup(mKernels,block);group.products+=block.factorizations;group.rightHandSides+=block.substitutions;
    if(mStep.profile){const PxU64 now=PxTime::getCurrentCounterValue();group.factorTicks+=now-profileStart;profileStart=now;}
    if(!block.solved){PxAtomicExchange(&mLocalDomainFailed,1);return;}++group.kernelSolved;
    auto energy=[&](const PxTransform* states)
    {
        const AvbdRigidPoseView poses={mBodies,group.blocks,states,group.count};double value=0;
        for(PxU32 s=0;s<group.count;++s)
        {
            const auto& b=mBodies[group.blocks[s]];
            if(b.hasArticEffMass)
                value += avbdRigidInertialEnergy(b, states[s].p, states[s].q);
            else
            {
                const auto dp=avbdOgcDouble(states[s].p)-avbdOgcDouble(b.pHat);
                const PxMat33d inertia(avbdOgcDouble(b.inertiaWorldInvH2.column0),avbdOgcDouble(b.inertiaWorldInvH2.column1),avbdOgcDouble(b.inertiaWorldInvH2.column2));
                value+=.5*double(b.massInvH2)*dp.magnitudeSquared()+avbdRotationInertialPotential<double>(avbdNpRotation(b.qHat),avbdNpRotation(states[s].q),inertia).energy;
            }
        }
        for(PxU32 s=0;s<group.rowCount;++s)
        {const auto& e=mRigidGroupRows[group.rowStart+s];value+=rigidRowEnergy(e.row,e.representative,poses,invH2);}
        return value;
    };
    const double initial=scalar?initialEnergy:0;double fraction=1;
    for(PxU32 search=0;search<16;++search,fraction*=.5)
    {
        PxAtomicIncrement(&mStep.localSearchTrials);
        bool valid=true;double delta[Capacity][6]={},slope=0,quadratic=0;
        for(PxU32 s=0;s<group.count;++s)
        {
            candidate[s]=original[s];const auto* x=block.step[s];
            avbdApplyDelta(candidate[s],PxVec3(PxReal(x[0]*fraction),PxReal(x[1]*fraction),PxReal(x[2]*fraction)),
                PxVec3(PxReal(x[3]*fraction),PxReal(x[4]*fraction),PxReal(x[5]*fraction)));
            valid &= candidate[s].isSane();const auto dp=candidate[s].p-original[s].p;
            const auto angle=avbdAcceptedRotationDisplacement(original[s].q,candidate[s].q);
            for(PxU32 d=0;d<3;++d){delta[s][d]=dp[d];delta[s][d+3]=angle[d];}
            for(PxU32 d=0;d<6;++d)slope+=block.gradient[s][d]*delta[s][d];
        }
        // Pure predicates form one admission conjunction. Reject a failed
        // descent model before paying for the complete geometric certificate.
        if(!valid || slope>0)continue;
        PxU64 phaseStart=mStep.profile?PxTime::getCurrentCounterValue():0;
        if(!scalar)for(PxU32 i=0;i<group.count;++i)for(PxU32 j=0;j<group.count;++j)
            for(PxU32 d=0;d<6;++d)for(PxU32 k=0;k<6;++k)
                quadratic+=delta[i][d]*(block.metric?block.M:block.K)[i][j][6*d+k]*delta[j][k];
        const double trial=scalar?energy(candidate):slope+.5*quadratic;
        if(mStep.profile)group.modelTicks+=PxTime::getCurrentCounterValue()-phaseStart;
        if(!std::isfinite(trial) || (scalar?trial>initial+1.e-4*slope:trial>0))continue;
        const AvbdRigidPoseView poses={mBodies,group.blocks,candidate,group.count};
        if(mStep.profile)phaseStart=PxTime::getCurrentCounterValue();
        for(PxU32 s=0;valid && s<group.rowCount;++s)
        {
            const auto& row=mRows[mRigidGroupRows[group.rowStart+s].row];
            if(row.header().kernelId==eAVBD_ROW_KERNEL_NP_CONTACT)
                valid=localNpCandidateAdmissible(row,poses);
        }
        if(mStep.profile)group.geometryTicks+=PxTime::getCurrentCounterValue()-phaseStart;
        if(!valid)continue;
        for(PxU32 s=0;s<group.count;++s)
        {
            const PxU32 b=group.blocks[s];const auto dp=candidate[s].p-original[s].p;
            const auto angle=avbdAcceptedRotationDisplacement(original[s].q,candidate[s].q);
            mPrimalSteps[b]=PxMax(dp.magnitude()/(getLengthScale()*AVBD_ARTIC_POSITION_REL_TOL),angle.magnitude()/AVBD_ARTIC_ROTATION_TOL);
            if(candidate[s].p!=original[s].p || !(candidate[s].q==original[s].q))mPrimalChangedIteration[b]=mStep.iteration+1;
            mBodies[b].p=candidate[s].p;mBodies[b].q=candidate[s].q;
        }
        if(mStep.profile)group.searchTicks+=PxTime::getCurrentCounterValue()-profileStart;
        ++group.accepted;return;
    }
    if(mStep.profile)group.searchTicks+=PxTime::getCurrentCounterValue()-profileStart;
    PxAtomicIncrement(&mStep.localSearchExhausted);
}

bool AvbdDynamicsContext::solvePrimalRigidGroup(PxU32 root,PxReal invH2)
{
    AvbdRigidGroup& group=mRigidGroups[root];++group.attempts;
    bool scalarObjective=true,sharedContact=false;
    for(PxU32 r=0;r<group.rowCount;++r)
    {
        const AvbdRigidGroupRow& entry=mRigidGroupRows[group.rowStart+r];
        const AvbdRowConstRef& row=mRows[entry.row];
        if(row.header().flags&eAVBD_ROW_INACTIVE) continue;
        if((row.header().flags&eAVBD_ROW_CONTACT) && row.header().supportCount && entry.supportCount>1)
        { ++group.unsupported;return false; }
        if((row.header().flags&eAVBD_ROW_CONTACT) && row.scalar().positionTangent && row.scalar().c.mu>0) scalarObjective=false;
        if((row.header().flags&eAVBD_ROW_CONTACT) && entry.supportCount>1) sharedContact=true;
    }
    if(!scalarObjective)++group.frictionAttempts;
    if(sharedContact)++group.sharedContactAttempts;
    PxTransform original[4],candidate[4];
    AvbdRigidAssembly assemblies[4];
    PxReal diagonal[4][6][6],gradient[4][6],step[4][6];
    PxInlineArray<AvbdGroupFactor,32> factors;
    const PxU32 factorCount=mRigidGroupFactorOffsets[group.sharedStart+group.sharedCount]-
        mRigidGroupFactorOffsets[group.sharedStart];
    factors.resize(factorCount);
    PxMemZero(factors.begin(),factors.size()*sizeof(AvbdGroupFactor));
    for(PxU32 s=0;s<group.count;++s)
    {
        const PxU32 block=group.blocks[s];original[s]=PxTransform(mBodies[block].p,mBodies[block].q);
        assemblies[s].coupledRows=mRigidGroupSharedRows.begin()+group.sharedStart;
        assemblies[s].count=group.sharedCount;assemblies[s].member=s;
        assemblies[s].factors=factors.begin();assemblies[s].consistent=true;
        assemblies[s].factorOffsets=mRigidGroupFactorOffsets.begin()+group.sharedStart;
        assemblies[s].lockedMask=mBodies[block].core?PxU32(mBodies[block].core->lockFlags):0;
        initializeRigidMaterial(mBodies[block],assemblies[s].hessian,assemblies[s].gradient);
    }
    // Row-major assembly retains each block's row order. Material kernels
    // execute once, then feed every incident endpoint and shared factor.
    for(PxU32 r=0;r<group.rowCount;++r)
    {
        const auto& entry=mRigidGroupRows[group.rowStart+r];const AvbdRowConstRef& row=mRows[entry.row];
        if((row.header().flags&eAVBD_ROW_INACTIVE))continue;
        mRowProgram.forEachBlock(entry.row,[&](PxU32 block)
        {
            for(PxU32 s=0;s<group.count;++s)if(group.blocks[s]==block)
                accumulateRigidConstraintRow(block,entry.row,invH2,assemblies[s]);
        });
    }
    for(PxU32 s=0;s<group.count;++s)
    {
        auto& a=assemblies[s];
        avbdKernelRestrict6(a.hessian,a.gradient,a.lockedMask);
        for(PxU32 d=0;d<6;++d)a.hessian[d][d]+=AVBD_REG;
        PxMemCopy(diagonal[s],a.hessian,sizeof(diagonal[s]));
        PxMemCopy(gradient[s],a.gradient,sizeof(gradient[s]));
        if(!a.consistent)return false;
    }
    bool solved=false;
    AvbdLinearResponseResult linear={false,0,0,0};
    AvbdGroupSolveArgs args={group.count,diagonal,gradient,factors.begin(),factors.size(),step,&solved,&linear};
    mKernels.launch(AVBD_RIGID_GROUP,&args);
    group.products+=linear.operatorCalls;
    if(!solved) return false;
    ++group.kernelSolved;
    auto energy=[&](const PxTransform* states)
    {
        const AvbdRigidPoseView poses={mBodies,group.blocks,states,group.count};double value=0;
        for(PxU32 s=0;s<group.count;++s)
        {
            const AvbdSolverBody& body=mBodies[group.blocks[s]];
            value += avbdRigidInertialEnergy(body, states[s].p, states[s].q);
        }
        for(PxU32 r=0;r<group.rowCount;++r)
        {
            const AvbdRigidGroupRow& entry=mRigidGroupRows[group.rowStart+r];
            value+=rigidRowEnergy(entry.row,entry.representative,poses,invH2);
        }
        return value;
    };
    auto admissible=[&]()
    {
        const AvbdRigidPoseView poses={mBodies,group.blocks,candidate,group.count};
        for(PxU32 s=0;s<group.count;++s)
        {
            if(!candidate[s].p.isFinite() || !candidate[s].q.isFinite()) return false;
        }
        for(PxU32 r=0;r<group.rowCount;++r)
        {
            const AvbdRowConstRef& row=mRows[mRigidGroupRows[group.rowStart+r].row];
            if(row.header().flags&eAVBD_ROW_INACTIVE) continue;
            if(mNpDomainMode==2 && !avbdNpCandidateAdmissible(row,mNpDomains,mBodies,poses,mKernels)) return false;
            if(row.header().supportCount && (row.header().flags&eAVBD_ROW_CONTACT) &&
                !avbdHeterogeneousCandidateAdmissible(row,mRowSupports,mBlocks,mBodies,mBlocks,poses,contactGeometry())) return false;
        }
        return true;
    };
    const double initial=scalarObjective?energy(original):0;PxReal fraction=1;
    for(PxU32 search=0;search<16;++search)
    {
        double slope=0,delta[24]={};
        for(PxU32 s=0;s<group.count;++s)
        {
            candidate[s]=original[s];
            PxVec3 dp(step[s][0]*fraction,step[s][1]*fraction,step[s][2]*fraction);
            PxVec3 dth(step[s][3]*fraction,step[s][4]*fraction,step[s][5]*fraction);
            avbdProjectLockedDelta(mBodies[group.blocks[s]],dp,dth);avbdApplyDelta(candidate[s],dp,dth);
            const PxVec3 accepted=candidate[s].p-original[s].p;
            const PxVec3 angle=avbdAcceptedRotationDisplacement(original[s].q,candidate[s].q);
            for(PxU32 k=0;k<3;++k) slope+=double(gradient[s][k])*accepted[k]+double(gradient[s][k+3])*angle[k];
            for(PxU32 k=0;k<3;++k){delta[6*s+k]=accepted[k];delta[6*s+k+3]=angle[k];}
        }
        if(admissible())
        {
            const double trial=scalarObjective?energy(candidate):avbdGroupModelChange(args,delta);
            // Coulomb is non-associated. This is an assembled model test,
            // not a fictitious global friction energy or an NCP certificate.
            if(PxIsFinite(trial) && (scalarObjective?
                (slope<=0 && trial<=initial+1.e-4*slope):trial<=0))
            {
                for(PxU32 s=0;s<group.count;++s)
                {
                    const PxU32 b=group.blocks[s];
                    const PxReal dp=(candidate[s].p-original[s].p).magnitude();
                    const PxReal angle=avbdAcceptedRotationDisplacement(original[s].q,candidate[s].q).magnitude();
                    mPrimalSteps[b]=PxMax(dp/(getLengthScale()*AVBD_ARTIC_POSITION_REL_TOL),angle/AVBD_ARTIC_ROTATION_TOL);
                    if(candidate[s].p!=original[s].p || !(candidate[s].q==original[s].q)) mPrimalChangedIteration[b]=mStep.iteration+1;
                    mBodies[b].p=candidate[s].p;mBodies[b].q=candidate[s].q;
                }
                ++group.accepted;
                if(!scalarObjective)++group.frictionAccepted;
                if(sharedContact)++group.sharedContactAccepted;
                return true;
            }
        }
        fraction*=.5f;
    }
    return false;
}

PxReal AvbdDynamicsContext::solvePrimalRigidBlock(PxU32 i, PxReal invH2)
{
	const bool standalone = independentRigid(i);
	if(mStep.localBudget && !standalone) return solveLocalRigidBlock(i);
	const bool certified = mNpDomainMode == 2 && !standalone;
	const PxReal invLengthScale = 1.0f / PxMax(getLengthScale(), 1.0e-6f);
	PxVec3 dp, dth, gradientLinear, gradientAngular;
	PxReal metric[6][6] = {};
	bool scalarObjective = true;
	double fusedInitialEnergy = 0.0;
	solvePrimalBody(i, invH2, dp, dth, gradientLinear, gradientAngular,
		certified ? metric : NULL, &scalarObjective, &fusedInitialEnergy);
	const AvbdSolverBody& body = mBodies[i];
	const PxTransform original(body.p, body.q);
	const bool initialFeasible = !certified || rigidContactCandidateAdmissible(i, original);
	if(initialFeasible && dp.magnitudeSquared() + dth.magnitudeSquared() <= 1.0e-24f)
		return 0.0f;
	if(!scalarObjective && !certified && (!mStep.hasParticleBlocks || standalone))
	{
		PxTransform candidate = original;
		avbdApplyDelta(candidate, dp, dth);
		if(candidate.p.isFinite() && candidate.q.isFinite())
		{
			mBodies[i].p = candidate.p;
			mBodies[i].q = candidate.q;
			const PxReal dthMag = dth.magnitude();
			const PxReal angMag = dthMag > 1.0e-3f ? (2.0f * PxAtan2(0.5f * dthMag, 1.0f)) : dthMag;
			return PxMax(dp.magnitude() * invLengthScale / AVBD_ARTIC_POSITION_REL_TOL,
				angMag / AVBD_ARTIC_ROTATION_TOL);
		}
		return 0.0f;
	}
	const double initialEnergy = scalarObjective ?
		(mStep.pointNetworkRetired ? rigidBlockEnergy(i, original, invH2) : fusedInitialEnergy) : 0.0;
	PxReal fraction = 1.0f;
	for(PxU32 search = 0; search < (scalarObjective || certified ? 16u : 1u); ++search)
	{
		if(mStep.localBudget)PxAtomicIncrement(&mStep.localSearchTrials);
		PxVec3 trialDp = dp * fraction, trialDth = dth * fraction;
		if(!standalone) clipRigidContactStep(i, trialDp, trialDth);
		PxTransform candidate = original;
		avbdApplyDelta(candidate, trialDp, trialDth);
		if(certified && !projectNpCandidate(i,candidate)) { fraction*=0.5f;continue; }
		const PxVec3 acceptedDp = candidate.p - original.p;
		const PxVec3 acceptedDth = avbdAcceptedRotationDisplacement(original.q, candidate.q);
		const PxReal slope = gradientLinear.dot(acceptedDp) + gradientAngular.dot(acceptedDth);
		const double trialEnergy = scalarObjective ? rigidBlockEnergy(i, candidate, invH2) : 0.0f;
        const double sufficientDecrease=mStep.localBudget?initialEnergy+1.0e-4f*slope:
            double(PxReal(initialEnergy)+1.0e-4f*slope);
		bool modelAccepted=true;
		if(!scalarObjective && certified && initialFeasible)
		{
			// Non-associated Coulomb has no claimed scalar energy here. Its
			// assembled positive local model still must decrease after a
			// projection that can radically change the original Newton step.
			const double delta[6]={acceptedDp.x,acceptedDp.y,acceptedDp.z,
				acceptedDth.x,acceptedDth.y,acceptedDth.z};
			double quadratic=0;
			for(PxU32 r=0;r<6;++r) for(PxU32 c=0;c<6;++c)
				quadratic+=delta[r]*metric[r][c]*delta[c];
			modelAccepted=PxIsFinite(quadratic) && double(slope)+.5*quadratic<=0;
		}
		if(rigidContactCandidateAdmissible(i, candidate) &&
			modelAccepted &&
			(!scalarObjective || (!initialFeasible && PxIsFinite(trialEnergy)) || (slope <= 0.0f && PxIsFinite(trialEnergy) &&
			trialEnergy <= sufficientDecrease)))
		{
			mBodies[i].p = candidate.p;
			mBodies[i].q = candidate.q;
			return PxMax(acceptedDp.magnitude() * invLengthScale / AVBD_ARTIC_POSITION_REL_TOL,
				acceptedDth.magnitude() / AVBD_ARTIC_ROTATION_TOL);
		}
		fraction *= 0.5f;
	}
    if(mStep.localBudget)PxAtomicIncrement(&mStep.localSearchExhausted);
    if(!rigidContactCandidateAdmissible(i,original))
        requestStepRecovery();
	return 0.0f;
}

void AvbdDynamicsContext::applyDual()
{
    const bool skipSmall = mStep.smallIslandsActive;
    if(mStep.pointNetworkRetired)
    {
        for(PxU32 i=0;i<mActiveContactRows.size();++i)
            applyDualRange(mActiveContactRows[i],mActiveContactRows[i]+1,skipSmall);
        applyDualRange(mStep.retiredRowEnd,mRows.size(),skipSmall);
        writeJointDualState();
        return;
    }
    applyDualRange(0,mRows.size(),skipSmall);writeJointDualState();
}

void AvbdDynamicsContext::applyDualJointRange(PxU32 begin,PxU32 end)
{
	for(PxU32 j = begin; j < end; ++j)
	{
		if(mStep.smallIslandsActive && j < mSmallIslandJointMask.size() && mSmallIslandJointMask[j]) continue;
		const AvbdJointSrc& src = mJoints[j];
		const PxU32 rowStart = mJointRowOffsets[j];
		const PxU32 nbRows = src.nbRows;
		if(!nbRows) continue;
		applyDualRange(rowStart, rowStart + nbRows);
		AvbdJointState& state = mJointStates[src.payloadIndex];
		for(PxU32 r = 0; r < nbRows; ++r)
		{
			const AvbdRowConstRef row = mRows[rowStart + r];
			state.lambda[r] = row.scalar().lambda;
			state.rho[r] = row.scalar().rho;
		}
	}
}

void AvbdDynamicsContext::finalizeRigidBodyRange(PxU32 begin, PxU32 end, PxReal dt)
{
	const bool sleepEnabled = !isSleepingDisabled();
	const IG::IslandSim& islandSim = mIslandManager.getAccurateIslandSim();
	for(PxU32 i = begin; i < end; ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.core)
			continue;
		if(!b.invMass && !b.isKinematic && b.core->inverseMass > 0)
		{
			b.invMass = b.core->inverseMass;
			b.invInertia = b.core->inverseInertia;
		}
		if(b.invMass == 0.0f || b.isKinematic)
		{
			if(b.core->fixedBaseLink)
			{
				b.core->linearVelocity = PxVec3(0.0f);
				b.core->angularVelocity = PxVec3(0.0f);
			}
			continue;
		}
		if(b.rigid)
			b.rigid->mLastTransform = b.core->body2World;
		b.core->body2World.p = b.p;
		b.core->body2World.q = b.q;
		b.core->linearVelocity = b.outputLinVel;
		b.core->angularVelocity = b.outputAngVel;
		avbdLockCoreVel(*b.core);
		if(b.rigid && sleepEnabled)
		{
			const Cm::SpatialVector motion(b.core->linearVelocity, b.core->angularVelocity);
			const PxU32 nodeIdx = i < mNodeIndexArray.size() ? mNodeIndexArray[i] : PX_INVALID_NODE;
			const PxU32 hasStaticTouch = (nodeIdx < islandSim.getNbNodes() && islandSim.getIslandIds()[nodeIdx] != IG_INVALID_ISLAND) ?
				islandSim.getIslandStaticTouchCount(PxNodeIndex(nodeIdx)) :
				PxU32(b.hasStaticTouch);
			sleepCheck(b.rigid, dt, mEnableStabilization, motion, hasStaticTouch);
		}
	}
}

bool AvbdDynamicsContext::localNpCandidateAdmissible(const AvbdRowConstRef& row,
    const AvbdRigidPoseView& poses)
{
    if(row.header().kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT)return true;
    // Use precisely the final publication predicate, including its bounded
    // alternative axes. All members of a coupled group move in one proposal;
    // never project the bodies separately or change the accepted direction.
    AvbdNpQuery query;
    const bool accepted=avbdNpCandidateAdmissible(row,mNpDomains,mBodies,poses,mKernels,&query);
    PxAtomicIncrement(&mStep.localPrimalQueries);
    PxAtomicAdd(&mStep.localPrimalPointVisits,PxI64(query.pointVisits));
    return accepted;
}

// Workers never rewind endpoints shared with other tasks. Only fixture builds
// can turn a finite but unverified candidate into a strict step rejection.
bool AvbdDynamicsContext::requestStepRecovery()
{
    PxAtomicExchange(&mStep.needsRecovery,1);
    // Only the first rejecting worker owns the optional diagnostic dump.
    return mStep.config.strictStep && PxAtomicExchange(&mLocalDomainFailed,1)==0;
}

void AvbdDynamicsContext::recoverLocalComponents()
{
    // Cold path after the task join. Keep kinematic inputs fixed and never
    // connect two dynamic components through a shared prescribed support.
    const PxU32 bodies=mBodies.size();
    const auto responds=[&](PxU32 b){return b<bodies ? avbdBodyResponds(mBodies[b]) :
        mBlocks[b].particle && mBlocks[b].particle->invMass>0;};
    PxArray<PxU32> parent;
    mRowProgram.components(parent,responds,[&](PxU32 r)
    {
        const auto& h=mRows[r].header();
        return !(h.flags&eAVBD_ROW_INACTIVE) || h.kernelId==eAVBD_ROW_KERNEL_NP_CONTACT ||
            h.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT;
    });
    const auto root=[&](PxU32 r)
    {
        PxU32 id=PX_MAX_U32;
        mRowProgram.forEachBlock(r,[&](PxU32 b){if(responds(b))id=parent[b];});
        return id;
    };
    const auto admissible=[&](PxU32 r)
    {
        const auto& row=mRows[r];
        const auto kind=row.header().kernelId;
        const auto point=[&](PxU32 b){return mBlocks[b].particle->p;};
        if(kind==eAVBD_ROW_KERNEL_NODAL_CONTACT)
            return avbdNodalContactPath(mNodalContacts[row.header().geometryIndex-1],point,mBodies);
        if(kind==eAVBD_ROW_KERNEL_NP_CONTACT)
        {
            const AvbdRigidPoseView poses={mBodies,NULL,NULL,0};
            AvbdNpQuery query;
            return avbdNpCandidateAdmissible(row,mNpDomains,mBodies,poses,mKernels,mStep.localBudget?&query:NULL);
        }
        return !avbdIsNodalMaterial(kind) || warmMaterialAdmissible(row,point,true);
    };

    // If later iterations repaired an early failure, publish the full solve.
    // Otherwise halve only the implicated components, checking their entire
    // support (including zero-weight corners) before accepting any fraction.
    PxArray<PxU8> attempts;
    attempts.resize(parent.size(),0);
    PxU32 affected=0,held=0,prescribed=0;
    for(PxU32 r=0;r<mRows.size();++r)
    {
        if(admissible(r))continue;
        const PxU32 id=root(r);
        if(id==PX_MAX_U32){++prescribed;continue;}
        if(!attempts[id]){attempts[id]=1;++affected;}
    }
    PxArray<PxU32> blocks,rows;
    if(affected)
    {
        for(PxU32 b=0;b<parent.size();++b)
            if(responds(b) && attempts[parent[b]])blocks.pushBack(b);
        for(PxU32 r=0;r<mRows.size();++r)
        {
            const PxU32 id=root(r);
            if(id==PX_MAX_U32 || !attempts[id])continue;
            rows.pushBack(r);
            // The old dual and friction state describes a discarded pose.
            auto row=mRows[r];
            if(row.hasScalar()){row.scalar().lambda=0;if(row.header().flags&eAVBD_ROW_CONTACT)row.scalar().c.lambdaT0=row.scalar().c.lambdaT1=0;}
            if(r<mContactWarm.size())
            {
                auto& w=mContactWarm[r];
                w.lambda=w.lambdaT0=w.lambdaT1=0;w.stick=0;w.proofAxis=PxVec3d(0);
            }
            if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
            {
                const auto slot=mNodalContacts[row.header().geometryIndex-1].frictionSlot;
                if(slot!=PX_MAX_U32)
                {
                    auto& w=mNodalFriction[slot];
                    w.traction=w.stickSlip=PxVec3(0);w.normalLambda=0;
                }
            }
            if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL)
            {
                auto& material=mNodalShellMaterials[row.header().geometryIndex-1];
                if(material.previous)
                    for(PxU32 s=0;s<row.header().supportCount;++s)material.previous[s]=PxVec3(0);
            }
        }
        if(!mJoints.empty())mStep.fusedDualDirty=true;
    }
    const PxU32 limit=8;
    for(PxU32 pass=1;pass<=limit+1 && affected;++pass)
    {
        const bool hold=pass>limit;
        for(PxU32 b:blocks)
        {
            if(attempts[parent[b]]!=pass)continue;
            if(b<bodies)
            {
                auto& x=mBodies[b];
                if(!x.p.isFinite() || !x.q.isSane()){mLocalDomainFailed=1;return;}
                x.p=hold?x.pStart:(x.pStart*.5f+x.p*.5f);
                const PxQuat q=x.qStart.dot(x.q)<0 ? -x.q : x.q;
                x.q=hold?x.qStart:(x.qStart+q).getNormalized();
            }
            else
            {
                auto& x=*mBlocks[b].particle;
                if(!x.p.isFinite()){mLocalDomainFailed=1;return;}
                x.p=hold?x.pStart:(x.pStart*.5f+x.p*.5f);
            }
        }
        bool retry=false;
        for(PxU32 r:rows)
        {
            const PxU32 id=root(r);
            if(attempts[id]!=pass || admissible(r))continue;
            ++attempts[id];retry=true;
        }
        if(!retry || hold)break;
    }
    for(PxU32 b:blocks)if(b==parent[b] && attempts[b]>limit)++held;
    if(mStep.config.commonStats)
        std::fprintf(stderr,"[AVBD_STEP_RECOVERY] components=%u held=%u prescribedRows=%u blocks=%u rows=%u\n",
            affected,held,prescribed,blocks.size(),rows.size());
    if(prescribed)PX_WARN_ONCE("AVBD cannot correct a contact between prescribed supports.");
    if(held)PX_WARN_ONCE("AVBD could not advance a contact component safely. Retaining its start state.");
}

void AvbdDynamicsContext::validateLocalRow(PxU32 index)
{
    const auto& row=mRows[index];
    if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
    {
        PxU32 visits=0;
        if(!avbdNodalContactPath(mNodalContacts[row.header().geometryIndex-1],
            [&](PxU32 b){return mBlocks[b].particle->p;},mBodies,mStep.countNodalSolves?&visits:NULL))requestStepRecovery();
        if(mStep.countNodalSolves){PxAtomicIncrement(&mStep.localQueries);PxAtomicAdd(&mStep.localPointVisits,PxI64(visits));}
        return;
    }
    if(row.header().kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT)return;
    const auto& domain=mNpDomains[row.header().geometryIndex-1];
    const PxU32 ids[2]={row.header().bodyA,row.header().bodyB};PxTransform start[2],end[2];
    for(PxU32 s=0;s<2;++s)
    {
        start[s]=ids[s]<mBodies.size()?PxTransform(mBodies[ids[s]].pStart,mBodies[ids[s]].qStart):domain.fixedPose[s];
        end[s]=ids[s]<mBodies.size()?PxTransform(mBodies[ids[s]].p,mBodies[ids[s]].q):domain.fixedPose[s];
    }
    bool accepted=false;AvbdNpQuery query;
    AvbdNpDomainArgs args={&domain,start,end,&accepted,&query};mKernels.launch(AVBD_NP_DOMAIN,&args);
    PxAtomicIncrement(&mStep.localQueries);
    PxAtomicAdd(&mStep.localPointVisits,PxI64(query.pointVisits));
    if(accepted && query.axisFrame!=PX_MAX_U32)PxAtomicIncrement(&mStep.localTransportedProofs);
    if(accepted && query.axisCandidates)PxAtomicIncrement(&mStep.localReselectedProofs);
    if(accepted && index<mContactWarm.size())
    {
        PxVec3d axis=query.proofAxis;
        if(query.axisFrame<2)
            axis=avbdNpRotation(end[query.axisFrame].q).rotate(
                avbdNpRotation(start[query.axisFrame].q).rotateInv(domain.normal));
        mContactWarm[index].proofAxis=axis.getNormalized();
    }
    if(!accepted && (query.valid ? requestStepRecovery() : PxAtomicExchange(&mLocalDomainFailed,1)==0))
    {
        double gap=DBL_MAX;for(double x:query.gap)gap=PxMin(gap,x);
        std::fprintf(stderr,"[AVBD_LOCAL_GEOMETRY] status=REJECTED valid=%u gap=%.17g roundoff=%.17g row=%u\n",
            unsigned(query.valid),gap,query.roundoff,index);
        double witness=DBL_MAX,force=0;
        for(PxU32 r=index;r<mContactRowCount && (r==index || mRows[r].header().kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT);++r)
        {witness=PxMin(witness,double(avbdPrimalC(mRows[r],mBodies,getLengthScale())));force+=mRows[r].scalar().lambda;}
        std::fprintf(stderr,"[AVBD_LOCAL_WITNESS] gap=%.17g endGap=%.17g force=%.17g points=%u,%u\n",
            witness,avbdNpGap(domain,end),force,query.point[4][0],query.point[4][1]);
        std::fprintf(stderr,"[AVBD_LOCAL_COORDINATE] initialGap=%.17g offset=%.9g radius=%.9g normal=%.9g,%.9g,%.9g axis=%.9g,%.9g,%.9g\n",
            avbdNpGap(domain,start),double(row.scalar().c.contactOffset),double(row.scalar().c.contactRadius),double(row.scalar().n.x),double(row.scalar().n.y),double(row.scalar().n.z),domain.normal.x,domain.normal.y,domain.normal.z);
        if(const char* path=mAvbdConfig.failedNpDumpPath)
        if(FILE* file=std::fopen(path,"wb"))
        {
            const auto vector=[&](const PxVec3d& v){std::fprintf(file,"[%.17g,%.17g,%.17g]",v.x,v.y,v.z);};
            const auto pose=[&](const PxTransform& p){std::fprintf(file,"[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]",
                double(p.p.x),double(p.p.y),double(p.p.z),double(p.q.x),double(p.q.y),double(p.q.z),double(p.q.w));};
            std::fprintf(file,"{\"reason\":\"local_complete_path\",\"normal\":");vector(domain.normal);
            std::fprintf(file,",\"rest\":%.17g,\"fixedAxis\":%u,\"sides\":[",domain.restDistance,unsigned(domain.fixedAxis));
            for(PxU32 s=0;s<2;++s)
            {
                std::fprintf(file,"%s{\"body\":%u,\"radius\":%.17g,\"start\":",s?",":"",ids[s],domain.radius[s]);pose(start[s]);
                std::fprintf(file,",\"end\":");pose(end[s]);std::fprintf(file,",\"points\":[");
                for(PxU32 i=0;i<domain.points[s].size();++i){if(i)std::fprintf(file,",");vector(domain.points[s][i]);}
                std::fprintf(file,"]}");
            }
            std::fprintf(file,"],\"rows\":[");
            for(PxU32 r=index;r<mContactRowCount && (r==index || mRows[r].header().kernelId!=eAVBD_ROW_KERNEL_NP_CONTACT);++r)
            {
                const auto& contact=mRows[r];std::fprintf(file,"%s{\"n\":",r==index?"":",");vector(avbdOgcDouble(contact.scalar().n));
                std::fprintf(file,",\"a\":");vector(avbdOgcDouble(contact.scalar().c.ogcRA.vec()));std::fprintf(file,",\"b\":");vector(avbdOgcDouble(contact.scalar().c.ogcRB.vec()));
                std::fprintf(file,",\"offset\":%.9g,\"lambda\":%.9g}",double(contact.scalar().c.contactOffset),double(contact.scalar().lambda));
            }
            std::fprintf(file,"]}");std::fclose(file);
        }
    }
}

void AvbdDynamicsContext::applyDualRangeFastRigid(PxU32 begin, PxU32 end, bool skipSmallIslands, bool writeWarm)
{
	const PxReal betaScale = (mAvbdConfig.betaScale > 0.0f) ? mAvbdConfig.betaScale : 1.0f;
	const PxReal beta = (AVBD_BETA * betaScale) / PxMax(getLengthScale(), 1.0e-6f);
	const PxReal lengthScale = getLengthScale();
	const PxU32 nbBodies = mBodies.size();
	const PxU32 warmSize = mContactWarm.size();
	const PxU32 smallContactSize = mSmallIslandContactMask.size();
	const PxU32 smallBodySize = mSmallIslandBodyMask.size();
	const PxU8* smallContactMask = mSmallIslandContactMask.begin();
	const PxU8* smallBodyMask = mSmallIslandBodyMask.begin();
	const AvbdSolverBody* bodies = mBodies.begin();
	AvbdContactWarm* warmArr = mContactWarm.begin();

	for(PxU32 ri = begin; ri < end; ++ri)
	{
		AvbdRowRef row = mRows[ri];
		const auto& hdr = row.header();
		const PxU32 bodyA = hdr.bodyA;
		const PxU32 bodyB = hdr.bodyB;
		if((hdr.flags & eAVBD_ROW_INACTIVE) ||
		   (skipSmallIslands && ((ri < smallContactSize && smallContactMask[ri]) ||
		    (bodyA < smallBodySize && smallBodyMask[bodyA]) ||
		    (bodyB < smallBodySize && smallBodyMask[bodyB]))))
			continue;

		AvbdScalarRowPayload& s = row.scalar();
		const bool hasA = bodyA != PX_MAX_U32;
		const bool hasB = bodyB != PX_MAX_U32;
		const PxVec3 pA = hasA ? avbdWorldPoint(bodies[bodyA], s.c.ogcRA) : s.c.ogcRA.vec();
		const PxVec3 pB = hasB ? avbdWorldPoint(bodies[bodyB], s.c.ogcRB) : s.c.ogcRB.vec();
		PxReal C = s.n.dot(pA - pB) + s.c.contactOffset;
		if(s.c.contactRadius <= 0.0f)
		{
			const PxReal c0Neg = PxMin(s.C0, 0.0f);
			if(c0Neg < 0.0f)
			{
				const bool aArtic = (bodyA < nbBodies && bodies[bodyA].hasArticEffMass);
				const bool bArtic = (bodyB < nbBodies && bodies[bodyB].hasArticEffMass);
				if((aArtic || bArtic) && (!hasA || !hasB))
				{
					const PxReal recover = PxMin(-0.25f * c0Neg, 0.025f * PxMax(lengthScale, 1.0e-3f));
					C -= (c0Neg + recover);
				}
				else
					C -= AVBD_ALPHA * c0Neg;
			}
		}

		const PxReal oldFn = s.lambda;
		const PxReal Fn = avbdNpContactPotential(row, C).gradient;
		const PxReal residual = (s.c.contactRadius > 0.0f) ? ((Fn - oldFn) / s.rho) : C;
		if(Fn < 0.0f)
			s.rho = avbdGrowContactPenalty(s.rho, beta, residual);

		PxReal f0 = 0.0f;
		PxReal f1 = 0.0f;
		bool frictionStick = false;
		if(s.c.mu > 0.0f && s.positionTangent)
		{
			PxVec3 rel;
			if(s.startRelAnchorValid & 1u)
			{
				PxVec3 curA(0.0f), curB(0.0f);
				if(hasA)
					curA = (s.rA == s.c.ogcRA.vec()) ? pA : avbdWorldPoint(bodies[bodyA], s.rA);
				if(hasB)
					curB = (s.rB == s.c.ogcRB.vec()) ? pB : avbdWorldPoint(bodies[bodyB], s.rB);
				rel = (curA - curB) - s.c.startRelAnchor;
			}
			else
			{
				PxVec3 dA(0.0f), dB(0.0f);
				if(hasA)
				{
					const AvbdSolverBody& a = bodies[bodyA];
					const PxVec3 curA = (s.rA == s.c.ogcRA.vec()) ? pA : avbdWorldPoint(a, s.rA);
					dA = curA - (a.pStart + a.qStart.rotate(s.rA));
				}
				if(hasB)
				{
					const AvbdSolverBody& b = bodies[bodyB];
					const PxVec3 curB = (s.rB == s.c.ogcRB.vec()) ? pB : avbdWorldPoint(b, s.rB);
					dB = curB - (b.pStart + b.qStart.rotate(s.rB));
				}
				rel = dA - dB;
			}
			const PxReal cT0 = (1.0f - AVBD_ALPHA) * s.c.tangentC0 + s.c.t0.dot(rel);
			const PxReal cT1 = (1.0f - AVBD_ALPHA) * s.c.tangentC1 + s.tangent1().dot(rel);
			avbdPositionTangents(Fn, s.c.mu, cT0, cT1, s.c.rhoT0, s.c.rhoT1, s.c.lambdaT0, s.c.lambdaT1, f0, f1,
				&frictionStick, mNpResponses[ri].slidingFriction);
			if(frictionStick)
			{
				s.c.rhoT0 = avbdGrowContactPenalty(s.c.rhoT0, beta, cT0);
				s.c.rhoT1 = avbdGrowContactPenalty(s.c.rhoT1, beta, cT1);
			}
		}

		s.lambda = Fn;
		s.c.lambdaT0 = f0;
		s.c.lambdaT1 = f1;
		if(Fn < 0.0f && oldFn >= 0.0f && s.positionTangent)
			avbdFloorLoadedContactTangentRho(row, mBodies, mDt);
		if(writeWarm && ri < warmSize)
		{
			AvbdContactWarm& warm = warmArr[ri];
			warm.lambda = Fn;
			warm.lambdaT0 = f0;
			warm.lambdaT1 = f1;
			warm.rho = s.rho;
			warm.rhoT0 = s.c.rhoT0;
			warm.rhoT1 = s.c.rhoT1;
			warm.t0 = s.c.t0.vec();
			warm.stick = PxU8(frictionStick);
		}
	}
}

void AvbdDynamicsContext::applyDualRangeFastRigidIndexed(const PxU32* rowIndices, PxU32 count, bool writeWarm)
{
	const PxReal betaScale = (mAvbdConfig.betaScale > 0.0f) ? mAvbdConfig.betaScale : 1.0f;
	const PxReal beta = (AVBD_BETA * betaScale) / PxMax(getLengthScale(), 1.0e-6f);
	const PxReal lengthScale = getLengthScale();
	const PxU32 nbBodies = mBodies.size();
	const PxU32 warmSize = mContactWarm.size();
	const AvbdSolverBody* bodies = mBodies.begin();
	AvbdContactWarm* warmArr = mContactWarm.begin();

	for(PxU32 k = 0; k < count; ++k)
	{
		const PxU32 ri = rowIndices[k];
		AvbdRowRef row = mRows[ri];
		const auto& hdr = row.header();
		if(hdr.flags & eAVBD_ROW_INACTIVE)
			continue;
		const PxU32 bodyA = hdr.bodyA;
		const PxU32 bodyB = hdr.bodyB;
		AvbdScalarRowPayload& s = row.scalar();
		const bool hasA = bodyA != PX_MAX_U32;
		const bool hasB = bodyB != PX_MAX_U32;
		const PxVec3 pA = hasA ? avbdWorldPoint(bodies[bodyA], s.c.ogcRA) : s.c.ogcRA.vec();
		const PxVec3 pB = hasB ? avbdWorldPoint(bodies[bodyB], s.c.ogcRB) : s.c.ogcRB.vec();
		PxReal C = s.n.dot(pA - pB) + s.c.contactOffset;
		if(s.c.contactRadius <= 0.0f)
		{
			const PxReal c0Neg = PxMin(s.C0, 0.0f);
			if(c0Neg < 0.0f)
			{
				const bool aArtic = (bodyA < nbBodies && bodies[bodyA].hasArticEffMass);
				const bool bArtic = (bodyB < nbBodies && bodies[bodyB].hasArticEffMass);
				if((aArtic || bArtic) && (!hasA || !hasB))
				{
					const PxReal recover = PxMin(-0.25f * c0Neg, 0.025f * PxMax(lengthScale, 1.0e-3f));
					C -= (c0Neg + recover);
				}
				else
					C -= AVBD_ALPHA * c0Neg;
			}
		}

		const PxReal oldFn = s.lambda;
		const PxReal Fn = avbdNpContactPotential(row, C).gradient;
		const PxReal residual = (s.c.contactRadius > 0.0f) ? ((Fn - oldFn) / s.rho) : C;
		if(Fn < 0.0f)
			s.rho = avbdGrowContactPenalty(s.rho, beta, residual);

		PxReal f0 = 0.0f;
		PxReal f1 = 0.0f;
		bool frictionStick = false;
		if(s.c.mu > 0.0f && s.positionTangent)
		{
			PxVec3 rel;
			if(s.startRelAnchorValid & 1u)
			{
				PxVec3 curA(0.0f), curB(0.0f);
				if(hasA)
					curA = (s.rA == s.c.ogcRA.vec()) ? pA : avbdWorldPoint(bodies[bodyA], s.rA);
				if(hasB)
					curB = (s.rB == s.c.ogcRB.vec()) ? pB : avbdWorldPoint(bodies[bodyB], s.rB);
				rel = (curA - curB) - s.c.startRelAnchor;
			}
			else
			{
				PxVec3 dA(0.0f), dB(0.0f);
				if(hasA)
				{
					const AvbdSolverBody& a = bodies[bodyA];
					const PxVec3 curA = (s.rA == s.c.ogcRA.vec()) ? pA : avbdWorldPoint(a, s.rA);
					dA = curA - (a.pStart + a.qStart.rotate(s.rA));
				}
				if(hasB)
				{
					const AvbdSolverBody& b = bodies[bodyB];
					const PxVec3 curB = (s.rB == s.c.ogcRB.vec()) ? pB : avbdWorldPoint(b, s.rB);
					dB = curB - (b.pStart + b.qStart.rotate(s.rB));
				}
				rel = dA - dB;
			}
			const PxReal cT0 = (1.0f - AVBD_ALPHA) * s.c.tangentC0 + s.c.t0.dot(rel);
			const PxReal cT1 = (1.0f - AVBD_ALPHA) * s.c.tangentC1 + s.tangent1().dot(rel);
			avbdPositionTangents(Fn, s.c.mu, cT0, cT1, s.c.rhoT0, s.c.rhoT1, s.c.lambdaT0, s.c.lambdaT1, f0, f1,
				&frictionStick, mNpResponses[ri].slidingFriction);
			if(frictionStick)
			{
				s.c.rhoT0 = avbdGrowContactPenalty(s.c.rhoT0, beta, cT0);
				s.c.rhoT1 = avbdGrowContactPenalty(s.c.rhoT1, beta, cT1);
			}
		}

		s.lambda = Fn;
		s.c.lambdaT0 = f0;
		s.c.lambdaT1 = f1;
		if(Fn < 0.0f && oldFn >= 0.0f && s.positionTangent)
			avbdFloorLoadedContactTangentRho(row, mBodies, mDt);
		if(writeWarm && ri < warmSize)
		{
			AvbdContactWarm& warm = warmArr[ri];
			warm.lambda = Fn;
			warm.lambdaT0 = f0;
			warm.lambdaT1 = f1;
			warm.rho = s.rho;
			warm.rhoT0 = s.c.rhoT0;
			warm.rhoT1 = s.c.rhoT1;
			warm.t0 = s.c.t0.vec();
			warm.stick = PxU8(frictionStick);
		}
	}
}

void AvbdDynamicsContext::applyDualRange(PxU32 begin,PxU32 end,bool skipSmallIslands)
{
	if(!mStep.localBudget && !mStep.hasParticleBlocks && !mStep.pointNetworkRetired &&
	   !mStep.particlesRetired && !mStep.hasPointNetwork && end <= mNpContactRowCount)
	{
		const bool writeWarm = (mStep.iteration + 1u >= mStep.iterationLimit) ||
			mStep.contactJointClosure || mStep.requiresDomainClosure;
		applyDualRangeFastRigid(begin, end, skipSmallIslands, writeWarm);
		return;
	}
	const PxReal invH2 = mDt > 0.0f ? 1.0f / (mDt * mDt) : 0.0f;
	const PxReal betaScale = (mAvbdConfig.betaScale > 0.0f) ? mAvbdConfig.betaScale : 1.0f;
	const PxReal penScale = (mAvbdConfig.penaltyScale > 0.0f) ? mAvbdConfig.penaltyScale : 1.0f;
	const bool dimPen = mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eENABLE_DIMENSIONLESS_PENALTY);
	const PxReal beta = (AVBD_BETA * betaScale) / PxMax(getLengthScale(), 1.0e-6f);
	for(PxU32 ri = begin; ri < end; ++ri)
	{
		AvbdRowRef row = mRows[ri];
		if((row.header().flags & eAVBD_ROW_INACTIVE) || pointRowRetired(row.header().bodyA, row.header().bodyB) ||
		   (mStep.particlesRetired &&
		    ((row.header().bodyA < mRetiredBodyMask.size() && mRetiredBodyMask[row.header().bodyA]) ||
		     (row.header().bodyB < mRetiredBodyMask.size() && mRetiredBodyMask[row.header().bodyB]))) ||
		   (skipSmallIslands && ((ri < mSmallIslandContactMask.size() && mSmallIslandContactMask[ri]) ||
		    (row.header().bodyA < mSmallIslandBodyMask.size() && mSmallIslandBodyMask[row.header().bodyA]) ||
		    (row.header().bodyB < mSmallIslandBodyMask.size() && mSmallIslandBodyMask[row.header().bodyB]))))
			continue;
        if(mStep.incidencePrimal && row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_SHELL)
        {
            if(mStep.iteration+1==mStep.iterationLimit && row.header().supportCount==3)
            {
                const auto& h=row.header();
                auto& material=mNodalShellMaterials[h.geometryIndex-1];
                PxVec3 start[3],endPose[3];
                for(PxU32 i=0;i<3;++i)
                {
                    const auto slot=h.supportStart+i;
                    const auto& p=*mBlocks[mRowSupports[slot].block].particle;
                    start[i]=p.pStart;endPose[i]=p.p;
                    if(material.previous)material.previous[i]=mIncidenceDisplacement[slot];
                }
                if(!avbdMembranePath(start,endPose))requestStepRecovery();
            }
            continue;
        }
        if(avbdIsNodalMaterial(row.header().kernelId)) continue;
		PxReal C;
		if(row.header().supportCount)
		{
			if(avbdHeterogeneousPositionAl(row))
				C = avbdHeterogeneousAlC(row, mRowSupports, mBlocks, mBodies, contactGeometry());
			else
			{
				C = avbdHeterogeneousRowC(row, mRowSupports, mBlocks, mBodies, contactGeometry());
			}
		}
		else
			C = avbdPrimalC(row, mBodies, getLengthScale());
		if(row.header().flags & eAVBD_ROW_CONTACT)
		{
			const PxReal oldFn = row.scalar().lambda;
			PxReal Fn;
			if(mStep.localBudget && (row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT ||
                (ri<mNpContactRowCount && mNpResponses[ri].coupledDomain)))
            {
                // Same normal envelope and Coulomb disk, inertial-response
                // preconditioned dual ascent after the colored primal joins.
                const auto mobility=[&](const PxVec3& axis,bool tangent=false)
                {
                    double value=0;
                    if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
                    {
                        const auto frame=avbdNodalRigidFrame(row,contactGeometry());
                        const auto current=frame==PX_MAX_U32?axis:avbdNodalWorldAxis(mBodies[frame].qStart,mBodies[frame].q,axis);
                        for(PxU32 k=row.header().supportStart;k<row.header().supportStart+row.header().supportCount;++k)
                        {
                            const auto& support=mRowSupports[k];const auto& block=mBlocks[support.block];
                            if(block.particle){value+=support.weight*support.weight*block.particle->invMass;continue;}
                            const auto& body=mBodies[block.objectIndex];
                            auto arm=(tangent || frame!=PX_MAX_U32)?
                                (support.block==row.header().bodyA?row.scalar().rA:row.scalar().rB):support.localPoint;
                            if(frame!=PX_MAX_U32)arm-=body.q.rotateInv(avbdNodalWitnessTravel(row,mRowSupports,mBlocks,mBodies))*support.weight;
                            value+=support.weight*support.weight*avbdEndpointAxisResponse(body,current,arm);
                        }
                        return value;
                    }
                    if(row.header().bodyA<mBodies.size())
                    {const auto& b=mBodies[row.header().bodyA];value+=avbdJointEndpointMobility(b,axis,b.q.rotate(tangent?row.scalar().rA:row.scalar().c.ogcRA.vec()).cross(axis));}
                    if(row.header().bodyB<mBodies.size())
                    {const auto& b=mBodies[row.header().bodyB];value+=avbdJointEndpointMobility(b,axis,b.q.rotate(tangent?row.scalar().rB:row.scalar().c.ogcRB.vec()).cross(axis));}
                    return value;
                };
                const PxReal target=avbdNpContactPotential(row,C).gradient;
                if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT && row.scalar().c.contactRadius>0)
                    Fn=target; // The shared normal metric already includes inertial compliance.
                else
                {
                    const double tau=avbdInertialDualStep(row.scalar().rho,mobility(row.scalar().n),mDt);
                    Fn=PxReal(oldFn+(target-oldFn)*(tau/row.scalar().rho));
                }
                if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT && row.scalar().c.mu==0)
                {
                    row.scalar().lambda=Fn;
                    row.scalar().c.lambdaT0=row.scalar().c.lambdaT1=0;
                    continue;
                }
                const PxVec3 rel=row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT?
                    avbdNodalContactSlip(row,mRowSupports,mBlocks,mBodies,contactGeometry()):avbdContactRelDisp(row,mBodies);
                const PxVec3 t1=row.scalar().tangent1();
                const PxReal c0=(1-AVBD_ALPHA)*row.scalar().c.tangentC0+row.scalar().c.t0.dot(rel);
                const PxReal c1=(1-AVBD_ALPHA)*row.scalar().c.tangentC1+t1.dot(rel);
                const PxReal trial0=row.scalar().c.lambdaT0+row.scalar().c.rhoT0*c0,trial1=row.scalar().c.lambdaT1+row.scalar().c.rhoT1*c1;
                const bool stick=trial0*trial0+trial1*trial1<=row.scalar().c.mu*row.scalar().c.mu*target*target;
                PxReal f0,f1;
                avbdProjectedTangentDual(row.scalar().c,Fn,c0,c1,mobility(row.scalar().c.t0,true),
                    mobility(t1,true),mDt,f0,f1);
                row.scalar().lambda=Fn;row.scalar().c.lambdaT0=f0;row.scalar().c.lambdaT1=f1;
                if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
                {
                    const PxU32 slot=mNodalContacts[row.header().geometryIndex-1].frictionSlot;
                    if(slot!=PX_MAX_U32)
                    {
                        auto& next=mNodalFriction[slot];const auto& law=row.scalar();
                        next.normalLambda=Fn;
                        next.traction=law.c.t0*f0+t1*f1;
                        const auto& c=mNodalContacts[row.header().geometryIndex-1];
                        if(c.rigidFrame!=PX_MAX_U32)
                        {
                            const auto& body=mBodies[c.rigidFrame];
                            next.normal=avbdNodalWorldAxis(body.qStart,body.q,law.n);
                            next.traction=avbdNodalWorldAxis(body.qStart,body.q,next.traction);
                        }
                        const PxU32 soft=c.geometry->deformable[0]?0u:1u;
                        const bool anchored=c.geometry->shapes[1-soft].kind==PxsContactShapeGeometry::ePLANE &&
                            ((c.geometry->deformable[soft]->simulation.arity==4 && mIslandSoftCache[mBlocks[c.first[soft]].objectIndex].planarSupport) ||
                             (c.geometry->deformable[soft]->simulation.arity==3 && !c.geometry->deformable[1-soft]));
                        next.stickSlip=anchored && stick && Fn<0?law.c.t0*(law.c.tangentC0+law.c.t0.dot(rel))+
                            t1*(law.c.tangentC1+t1.dot(rel)):PxVec3(0);
                    }
                }
                if(ri<mContactWarm.size())
                {
                    auto& warm=mContactWarm[ri];warm.lambda=Fn;warm.lambdaT0=f0;warm.lambdaT1=f1;
                    warm.rho=row.scalar().rho;warm.rhoT0=row.scalar().c.rhoT0;warm.rhoT1=row.scalar().c.rhoT1;
                    warm.t0=row.scalar().c.t0.vec();warm.stick=PxU8(stick);
                }
                continue;
            }
			if(row.header().supportCount && !avbdHeterogeneousPositionAl(row))
			{
				// Heterogeneous OGC normal is a geometric potential: publish its
				// current force for material capacity and reports.
				Fn = avbdHeterogeneousContactPotential(row, C).gradient;
			}
			else
			{
				// demo3d updateDual: lambda <- min(0, rho*C + lambda); the penalty
				// grows only while the row is load-bearing (Eq. 16).
				Fn = row.header().supportCount ?
					avbdHeterogeneousContactPotential(row, C).gradient :
					avbdNpContactPotential(row,C).gradient;
				const PxReal residual=!row.header().supportCount && row.scalar().c.contactRadius>0 ?
					(Fn-oldFn)/row.scalar().rho:C;
				if(Fn < 0.0f)
					row.scalar().rho = avbdGrowContactPenalty(row.scalar().rho, beta, residual);
			}
			PxReal f0 = 0.0f;
			PxReal f1 = 0.0f;
			PxReal cT0 = 0.0f;
			PxReal cT1 = 0.0f;
			bool frictionStick = false;
			if(row.scalar().c.mu > 0.0f && row.scalar().positionTangent)
			{
				const PxVec3 rel = row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT?
                avbdNodalContactSlip(row,mRowSupports,mBlocks,mBodies,contactGeometry()):avbdContactRelDisp(row, mBodies);
				cT0 = (1.0f - AVBD_ALPHA) * row.scalar().c.tangentC0 + row.scalar().c.t0.dot(rel);
				cT1 = (1.0f - AVBD_ALPHA) * row.scalar().c.tangentC1 + row.scalar().tangent1().dot(rel);
				avbdPositionTangents(Fn, row.scalar().c.mu, cT0, cT1, row.scalar().c.rhoT0,
					row.scalar().c.rhoT1, row.scalar().c.lambdaT0, row.scalar().c.lambdaT1, f0, f1, &frictionStick,
					ri<mNpContactRowCount ? mNpResponses[ri].slidingFriction : row.scalar().c.mu);
				if(frictionStick)
				{
					row.scalar().c.rhoT0 = avbdGrowContactPenalty(row.scalar().c.rhoT0, beta, cT0);
					row.scalar().c.rhoT1 = avbdGrowContactPenalty(row.scalar().c.rhoT1, beta, cT1);
				}
			}
			row.scalar().lambda = Fn;
			row.scalar().c.lambdaT0 = f0;
			row.scalar().c.lambdaT1 = f1;
			// A tangent is conditioned only after the Signorini row becomes
			// load-bearing.  This gives a loaded Coulomb coordinate the same
			// dimensionless stiffness as its normal without turning separated
			// speculative contacts into a tangential glue network.
			if(Fn < 0.0f && oldFn >= 0.0f && row.scalar().positionTangent)
				{
					const PxU32 bodyA = row.header().bodyA, bodyB = row.header().bodyB;
					const bool pointContact = mStep.hasPointNetwork && ri < mNpContactRowCount &&
						((bodyA < mPointBodyMask.size() && mPointBodyMask[bodyA] != 0) ||
						 (bodyB < mPointBodyMask.size() && mPointBodyMask[bodyB] != 0));
					if(pointContact)
						conditionPointInterface(ri);
					else
						avbdFloorLoadedContactTangentRho(row, mBodies, mDt);
				}
			if(ri < mContactWarm.size())
			{
				mContactWarm[ri].lambda = row.scalar().lambda;
				mContactWarm[ri].lambdaT0 = row.scalar().c.lambdaT0;
				mContactWarm[ri].lambdaT1 = row.scalar().c.lambdaT1;
				mContactWarm[ri].rho = row.scalar().rho;
				mContactWarm[ri].rhoT0 = row.scalar().c.rhoT0;
				mContactWarm[ri].rhoT1 = row.scalar().c.rhoT1;
				mContactWarm[ri].t0 = row.scalar().c.t0.vec();
				mContactWarm[ri].stick = PxU8(frictionStick);
			}
		}
		else if(row.header().flags & eAVBD_ROW_DRIVE)
		{
			// A drive is a physical spring/damper potential. A persistent AL
			// multiplier would apply the authored force a second time.
			row.scalar().lambda = 0.0f;
		}
		else
		{
			PxReal dualStep = row.scalar().rho;
			if((row.header().flags & eAVBD_ROW_DRIVE) == 0)
				{
                const PxReal penalty=avbdHardJointPenalty(row,mBodies,invH2,&dualStep,!mStep.featherstoneCoupling);
                if((mStep.localBudget && mNpDomainMode==2 && !independentPair(row.header())) ||
                    (row.scalar().mixedPoint && (row.header().flags & eAVBD_ROW_UNILATERAL)))
                {
                    double mobility=0;
                    if(row.header().bodyA<mBodies.size())mobility+=avbdJointEndpointMobility(mBodies[row.header().bodyA],row.scalar().j.jLinA,row.scalar().j.jAngA);
                    if(row.header().bodyB<mBodies.size())mobility+=avbdJointEndpointMobility(mBodies[row.header().bodyB],row.scalar().j.jLinB,row.scalar().j.jAngB);
                    dualStep=PxReal(avbdInertialDualStep(penalty,mobility,mDt));
                }
                else if(mStep.featherstoneCoupling && (row.header().flags & eAVBD_ROW_POINT_LOCK))
                {
                    double linMob = 0.0;
                    if(row.header().bodyA < mBodies.size() && avbdBodyResponds(mBodies[row.header().bodyA]))
                        linMob += double(mBodies[row.header().bodyA].invMass);
                    if(row.header().bodyB < mBodies.size() && avbdBodyResponds(mBodies[row.header().bodyB]))
                        linMob += double(mBodies[row.header().bodyB].invMass);
                    if(linMob > 1.0e-12)
                        dualStep = PxReal(avbdInertialDualStep(double(penalty), linMob, double(mDt)));
                }
            }
			const bool pointLock = (row.header().flags & eAVBD_ROW_POINT_LOCK) != 0;
			// Point locks use AVBD_2's in-sweep relaxation with the bounded
			// dual step above. Other hard 1D rows retain demo3d lambda += K*C.
			const bool fixedPointLock = pointLock && !mStep.featherstoneCoupling;
			// Mixed point-lock rows use Eq. 14 C - alpha * C0 stabilization,
			// so retain exact AL dual accumulation (retention = 1.0) to avoid sag.
			const PxReal retention = (fixedPointLock && !row.scalar().mixedPoint &&
				!(mStep.localBudget && mNpDomainMode==2 && !independentPair(row.header())))
				? AVBD_POINT_LOCK_DUAL_DECAY : 1.0f;
			PxReal next = row.scalar().lambda * retention + dualStep * C;
			next = PxMin(row.scalar().maxLambda, PxMax(row.scalar().minLambda, next));
			row.scalar().lambda = next;
			// Point-lock rho is fixed. Other hard rows grow it inside the
			// force bounds; angular rows use demo3d's smaller betaAng.
			if(!fixedPointLock && next > row.scalar().minLambda && next < row.scalar().maxLambda)
			{
				const bool angularRow = row.scalar().j.articJoint ?
					row.scalar().articAxis < PxArticulationAxis::eX :
					(row.scalar().j.jLinA.magnitudeSquared() < 1.0e-12f &&
					 row.scalar().j.jLinB.magnitudeSquared() < 1.0e-12f);
				const PxReal rowBeta = angularRow ?
					(AVBD_BETA * betaScale * AVBD_JOINT_BETA_ANGULAR_SCALE) : beta;
				const PxReal rowRhoMax = dimPen
					? (penScale * PxClamp(PxMax(AVBD_RHO_MAX, 3.0e4f * dualStep), AVBD_RHO_MAX, 1.0e12f))
					: (penScale * AVBD_RHO_MAX);
				row.scalar().rho = PxMin(rowRhoMax, row.scalar().rho + rowBeta * PxAbs(C));
			}
		}
	}
}

static void avbdMaterialDirections(const AvbdRowConstRef& row, const PxArray<AvbdSolverBody>& bodies,
    PxVec3 (&axes)[3], bool frozen)
{
    const auto& law=row.scalar();
    const PxVec3 t1=law.tangent1();
    axes[0]=law.n; axes[1]=law.c.t0.vec(); axes[2]=t1;
    if(frozen || law.sphereSupports!=3)
        return;
    // At the velocity epoch the unique common normal of two spheres passes
    // through both current shape centers. Transport the Coulomb disk with it.
    PxVec3 normal=avbdWorldPoint(bodies[row.header().bodyA],law.c.ogcRA)-
                  avbdWorldPoint(bodies[row.header().bodyB],law.c.ogcRB);
    if(normal.normalize()>0)
    {
        const PxQuat transport=PxShortestRotation(law.n,normal);
        axes[0]=normal; axes[1]=transport.rotate(law.c.t0); axes[2]=transport.rotate(t1);
    }
}

// Compile the Jacobians, inverse-inertia products and local mobility
// together at the material epoch. The velocity solve reuses these coefficients.
static void avbdPrepareMaterialPoint(const AvbdRowConstRef& row, const AvbdMaterialRow& material,
    const PxArray<AvbdSolverBody>& bodies, const PxVec3 (&directions)[3], bool useTangents, AvbdMaterialPoint& point,
    PxReal (&diagonal)[3], PxReal& tangentCross, const PxConstraintInvMassScale& scale)
{
    const PxU32 ids[2]={row.header().bodyA,row.header().bodyB};
    const PxVec3 arms[2]={material.armA,material.armB};
    for(PxU32 side=0;side<2;++side)
    {
        if(ids[side]>=bodies.size() || !bodies[ids[side]].core) continue;
        const auto& body=bodies[ids[side]];
        const bool responds=avbdBodyResponds(body);
        const PxReal invMass=responds ? body.invMass*(side ? scale.linear1 : scale.linear0) : 0.f;
        const PxReal angularScale=side ? scale.angular1 : scale.angular0;
        PxVec3 jVec[3], invVec[3];
        for(PxU32 k=0;k<(useTangents ? 3u : 1u);++k)
        {
            const PxVec3 n=body.motion.linear(directions[k]);
            const PxVec3 j=(k==0 && material.normalLinearOnly) ? PxVec3(0.f) :
                body.motion.angular(arms[side].cross(directions[k]));
            const PxVec3 inverse=!responds ? PxVec3(0.f) : angularScale * (body.motion.kind ?
                j*body.motion.inverseInertia : body.invInertiaWorld.transform(j));
            jVec[k]=j;
            invVec[k]=inverse;
            auto& axis=point.axes[k];
            axis.setEndpoint(side,n,j,inverse,invMass);
            const PxVec3& l=body.outputLinVel;
            const PxVec3& w=body.outputAngVel;
            const double speed=double(n.x)*l.x+double(n.y)*l.y+double(n.z)*l.z+
                double(j.x)*w.x+double(j.y)*w.y+double(j.z)*w.z;
            axis.baseSpeed+=side ? -speed : speed;
            if(responds)
                diagonal[k]+=invMass*(body.motion.kind ? n.magnitudeSquared() : 1.f)+j.dot(inverse);
        }
        if(responds && useTangents)
            tangentCross+=invMass*body.motion.linear(directions[1]).dot(directions[2])+jVec[1].dot(invVec[2]);
    }
    for(PxU32 k=0;k<3;++k)
        if(!PxIsFinite(diagonal[k]) || diagonal[k]<=1.0e-12f) diagonal[k]=0.f;
    if(!PxIsFinite(tangentCross)) tangentCross=0.f;
}

enum MaterialIncidence { eHAS_INCIDENT_ROW = 1, eCOMPONENT_HAS_JOINT = 2 };

void AvbdDynamicsContext::prepareImpactMaterial(PxReal dt,const PxArray<PxU8>& materialBody,PxU32 materialEnd)
{
    PX_UNUSED(dt);PX_UNUSED(materialBody);
    mStep.materialPending=true;
    if(mColorTasks){mColorTasks->materialCompiling=false;mColorTasks->materialSchedulePending=false;mColorTasks->materialCompileCursor=0;}
    mContactMaterial.begin(mBodies.size());
    materialEnd=PxMin(materialEnd,mNpContactRowCount);
    mMaterialRowsScratch.resizeUninitialized(materialEnd);
    PxU32 count=0;
    for(PxU32 ri=0;ri<materialEnd;++ri)
    {
        const AvbdRowConstRef& row=mRows[ri];
        if((row.header().flags&eAVBD_ROW_CONTACT)==0 ||
            (row.header().flags&(eAVBD_ROW_INACTIVE|eAVBD_ROW_SOFT_PAIR)))
            continue;
        if(mStep.featherstoneCoupling &&
            ((row.header().bodyA < mBodies.size() && mBodies[row.header().bodyA].artic) ||
             (row.header().bodyB < mBodies.size() && mBodies[row.header().bodyB].artic)))
            continue;
        if(!usesNpMaterial(ri)) continue;
        mMaterialRowsScratch[count++].rowIndex=ri;
    }
    mMaterialRowsScratch.resizeUninitialized(count);
    if(!count){mMaterialDeltaScratch.clear();return;}
    const bool parallelCompile=mStep.continuation && mStep.workers>1 && count>=512u;
    if(!parallelCompile)
    {
        mMaterialDeltaScratch.clear();
        mContactMaterial.points.reserve(count);
        mContactMaterial.patches.reserve(count);
        compileImpactMaterialRangeImpl<true>(0,count);
        if(!mColorTasks)mColorTasks=PX_NEW(AvbdColorTasks)();
        mColorTasks->materialSchedulePending=true;
        return;
    }
    mMaterialDeltaScratch.resizeUninitialized(count);
    mContactMaterial.points.resizeUninitialized(count);
    if(!mColorTasks)mColorTasks=PX_NEW(AvbdColorTasks)();
    mColorTasks->materialCompileCursor=0;
    mColorTasks->materialCompiling=true;
    mColorTasks->materialSchedulePending=true;
}

void AvbdDynamicsContext::compileImpactMaterialRange(PxU32 begin,PxU32 end)
{
    compileImpactMaterialRangeImpl<false>(begin,end);
}

template<bool InlineSeal>
void AvbdDynamicsContext::compileImpactMaterialRangeImpl(PxU32 begin,PxU32 end)
{
    const PxReal dt=mDt,bounceThreshold=getBounceThreshold();
    const auto& materialBody=mMaterialBodyScratch;
    const auto& componentParent=mMaterialComponentParentScratch;
    for(PxU32 si=begin;si<end;++si)
    {
        const PxU32 ri=mMaterialRowsScratch[si].rowIndex;
        const NpResponse& response=mNpResponses[ri];
        const AvbdRowConstRef& row=mRows[ri];
		const bool dynamicA = row.header().bodyA < mBodies.size() &&
			avbdBodyResponds(mBodies[row.header().bodyA]);
		const bool dynamicB = row.header().bodyB < mBodies.size() &&
			avbdBodyResponds(mBodies[row.header().bodyB]);
		const bool jointCoupledPair = dynamicA && dynamicB &&
			componentParent[row.header().bodyA] == componentParent[row.header().bodyB] &&
			(mMaterialIncidentScratch[componentParent[row.header().bodyA]] & eCOMPONENT_HAS_JOINT) != 0;
		// Separable axial trees use the projected material Jacobian. The
		// remaining joint-island restitution coordinate is translational.  Its
		// approach epoch must use the same linear Jacobian as its response; mixing
		// point angular velocity into the target but not the mobility changes the
		// restitution law.
		const PxReal vnIn = jointCoupledPair ?
			row.scalar().n.dot(mBodies[row.header().bodyA].linVel - mBodies[row.header().bodyB].linVel) :
			avbdContactVn(row, mBodies, true);
		const bool reconstructA = dynamicA && row.header().bodyA < materialBody.size() &&
			materialBody[row.header().bodyA];
		const bool reconstructB = dynamicB && row.header().bodyB < materialBody.size() &&
			materialBody[row.header().bodyB];
		const bool axial = (dynamicA && mBodies[row.header().bodyA].motion.kind) ||
			(dynamicB && mBodies[row.header().bodyB].motion.kind);
		const bool finiteNormalBudget = row.scalar().minLambda > -1.0e15f;
		const bool compliant = row.scalar().c.restitution < 0 && row.scalar().c.contactRadius <= 0;
		// Pose-derived velocities already carry the AL support impulse. When
		// both responding endpoints restart from incoming velocity, the
		// material normal unknown instead represents the total impulse.
		const bool replayCertificate =
			(!dynamicA || reconstructA) && (!dynamicB || reconstructB);
		AvbdMaterialRow material;
		material.rowIndex = ri;
		const auto condensed = [&](PxU32 index) {
			return index < mBodies.size() && mBodies[index].core && !mBodies[index].isKinematic &&
				!mBodies[index].invMass && mBodies[index].core->inverseMass > 0;
		};
		const bool fixedA=condensed(row.header().bodyA), fixedB=condensed(row.header().bodyB);
		const PxU8 sphereMask=row.scalar().sphereSupports;
		const bool frozen=sphereMask && (fixedA || fixedB);
		PxVec3 axes[3];
		avbdMaterialDirections(row,mBodies,axes,frozen);
		PxVec3 freshA = row.scalar().c.ogcRA;
		PxVec3 freshB = row.scalar().c.ogcRB;
		if(row.header().bodyA < mBodies.size())
			freshA = avbdWorldPoint(mBodies[row.header().bodyA], row.scalar().c.ogcRA);
		if(row.header().bodyB < mBodies.size())
			freshB = avbdWorldPoint(mBodies[row.header().bodyB], row.scalar().c.ogcRB);
		const PxReal evalGap = row.scalar().n.dot(freshA - freshB) + row.scalar().c.contactOffset;
		// A closing point that actually reaches its rest surface is an impact
		// even when the predicted travel rounds just below the detection gap.
		// Use the same endpoint test for normal arrest and restitution.
		const bool activeMaterialRow = row.scalar().lambda < 0.0f || evalGap <= 0.0f;
		const PxReal approach = -vnIn;
		const bool impactRow = vnIn < bounceThreshold &&
			(activeMaterialRow || (dt > 0.0f && approach * dt > row.scalar().C0));
		const bool jointLinearRestitution = jointCoupledPair && impactRow &&
			row.scalar().c.restitution > 0.0f;
		// The joint component owns its passive material velocity through the
		// Position-AL pose certificate.  A contact-only endpoint in the same row
		// was reset to solve-start velocity, however, so it must still receive its
		// missing Position-AL material certificate below.
		const bool jointPoseOwnedMaterial = jointCoupledPair &&
			!jointLinearRestitution;
		if(frozen)
		{
			// The grounded tree's wrench and fracture bound were compiled at
			// DCD. Use that same spatial point, normal and COM epoch for both ends.
			const auto& warm=mContactWarm[ri];
			const auto& fixed=mBodies[fixedA ? row.header().bodyA : row.header().bodyB];
			freshA=freshB=fixed.pStart+fixed.qStart.rotate(fixedA ? warm.detectionRA : warm.detectionRB);
		}
		else if(sphereMask)
		{
			// Only the center offset follows body rotation. Reconstruct the
			// surface lever along the contact normal from the fresh NP witness.
			const auto& warm=mContactWarm[ri];
			if(sphereMask & 1)
				freshA += axes[0]*row.scalar().n.dot(mBodies[row.header().bodyA].qStart.rotate(warm.detectionRA-row.scalar().c.ogcRA));
			if(sphereMask & 2)
				freshB += axes[0]*row.scalar().n.dot(mBodies[row.header().bodyB].qStart.rotate(warm.detectionRB-row.scalar().c.ogcRB));
		}
		const PxVec3 materialPoint = fixedA ? freshA : fixedB ? freshB : sphereMask==1 ? freshA :
			sphereMask==2 ? freshB : (freshA+freshB)*.5f;
		material.armA = row.header().bodyA < mBodies.size() ?
			materialPoint - (frozen ? mBodies[row.header().bodyA].pStart : mBodies[row.header().bodyA].p) : PxVec3(0.0f);
		material.armB = row.header().bodyB < mBodies.size() ?
			materialPoint - (frozen ? mBodies[row.header().bodyB].pStart : mBodies[row.header().bodyB].p) : PxVec3(0.0f);
		if(axial && replayCertificate)
		{
			// Axial bodies restart from incoming momentum. Use the same
			// detection witness for approach speed and impulse response.
			const auto& warm = mContactWarm[ri];
			if(dynamicA) material.armA = mBodies[row.header().bodyA].qStart.rotate(warm.detectionRA);
			if(dynamicB) material.armB = mBodies[row.header().bodyB].qStart.rotate(warm.detectionRB);
		}
		material.positionNormalImpulse = replayCertificate ?
			0.0f : PxMax(0.0f, -row.scalar().lambda * dt);
		material.normalImpulse = 0.0f;
		material.normalCapacity = material.positionNormalImpulse;
		material.tangentImpulse0 = 0.0f;
		material.tangentImpulse1 = 0.0f;
		// A fully contact-only row has the exact mapping
		// v = vMinus + M^-1 J^T (-lambda dt).  For a mixed row the same mapping is
		// exact on its contact-only endpoint, while the joint endpoint keeps the
		// response of the complete coupled pose objective.  The row-level material
		// KKT therefore starts with zero incremental impulse unless both endpoints
		// belong to the contact-only velocity epoch.
		// A finite spring's force already includes the dashpot. Replay its
		// impulse once, including on the first frame. A hard velocity stop
		// here would erase the compression and prevent the rebound.
		if(replayCertificate && compliant)
			material.normalImpulse = PxMax(0.0f, -row.scalar().lambda * dt);
		else if(replayCertificate && !axial && !finiteNormalBudget &&
			(row.header().flags & eAVBD_ROW_FRESH) == 0)
		{
			material.normalImpulse = PxMax(0.0f, -row.scalar().lambda * dt);
			material.tangentImpulse0 = -row.scalar().c.lambdaT0 * dt;
			material.tangentImpulse1 = -row.scalar().c.lambdaT1 * dt;
		}
		// For joints without a reduced mobility, leave the Position-AL response in
		// the pose velocity and close only the missing dynamic-dynamic bounce
		// coordinate with the two linear inverse masses.  Treating this row as a
		// free spatial contact both replays an AL impulse that cannot be inverted
		// independently and diverts the restitution impulse into the light link's
		// angular modes.
		material.normalLinearOnly = PxU8(jointLinearRestitution);
		material.normalCapacity = PxMax(material.normalCapacity,
			material.positionNormalImpulse + material.normalImpulse);
		avbdProjectCoulomb(material.normalCapacity, row.scalar().c.mu,
			material.tangentImpulse0, material.tangentImpulse1);
		const bool solveRow = impactRow || activeMaterialRow;
		PxReal bounceSpeed = approach;
		if(impactRow && row.scalar().c.restitution > 0.0f && row.scalar().C0 > 0.0f && dt > 0.0f && approach > 1.0e-6f)
		{
			// Exact symplectic-Euler Hamiltonian conservation across a positive-C0 speculative arrest:
			// H_SE(0, +v_out) = 0.5*v_out*(v_out - g*dt) == H_SE(C0, v_start) = 0.5*a*(a - g*dt) + g*C0.
			const PxReal vnStart = jointCoupledPair ?
				row.scalar().n.dot(
					(mBodies[row.header().bodyA].core ? mBodies[row.header().bodyA].core->linearVelocity : PxVec3(0.0f)) -
					(mBodies[row.header().bodyB].core ? mBodies[row.header().bodyB].core->linearVelocity : PxVec3(0.0f))) :
				avbdContactVn(row, mBodies, false);
			const PxReal gStep = PxMax(0.0f, vnStart - vnIn);
			if(gStep > 0.0f)
			{
				const PxReal halfG = 0.5f * gStep;
				const PxReal aShift = PxMax(0.0f, approach - halfG);
				const PxReal gC0 = (gStep / dt) * PxMin(row.scalar().C0, approach * dt);
				bounceSpeed = halfG + PxSqrt(aShift * aShift + 2.0f * gC0);
			}
		}
		material.normalTarget = impactRow && row.scalar().c.restitution > 0.0f ?
			row.scalar().c.restitution * bounceSpeed : 0.0f;
        AvbdMaterialPoint point={};
        PxReal mobility[3]={}, tangentCross=0.f;
        const bool useTangents=solveRow && row.scalar().c.mu>0.f && !jointLinearRestitution && !jointPoseOwnedMaterial;
        if(solveRow && !jointPoseOwnedMaterial)
            avbdPrepareMaterialPoint(row,material,mBodies,axes,useTangents,point,mobility,tangentCross,response.scale);
        if(axial && impactRow)
            material.normalTarget = row.scalar().c.restitution * PxMax(0.f, -PxReal(point.axes[0].baseSpeed));
        // Measure restitution on the incoming relative motion. Add the
        // authored surface speed once in the frozen NP frame. The tangential
        // target is still bounded by the normal load and Coulomb disk.
        material.normalTarget += axes[0].dot(response.target);
        if(useTangents)
        {
            point.axes[1].baseSpeed -= axes[1].dot(response.target);
            point.axes[2].baseSpeed -= axes[2].dot(response.target);
        }
        material.normalEffectiveMass=mobility[0]>0.f ? 1.f/mobility[0] : 0.f;
		const PxReal totalNormalBudget =
			(finiteNormalBudget && dt > 0.0f) ?
			PxMax(0.0f, -row.scalar().minLambda * dt) : PX_MAX_F32;
		material.maxNormalImpulse = totalNormalBudget == PX_MAX_F32 ?
			PX_MAX_F32 : PxMax(0.0f,
				totalNormalBudget - material.positionNormalImpulse);
		material.solveNormal = PxU8(material.normalEffectiveMass > 0.0f &&
			!jointPoseOwnedMaterial && !compliant);
		material.solveTangent = 0;
		// The free-rigid frontier has an exact M^-1 contact operator.  A hard
		// joint island requires its joint-nullspace mobility; until that Schur
		// operator is assembled, retain the coupled pose response and solve only
		// the material residual, matching the AVBD_2 joint path.
		material.tangentStep = 0.0f;
        material.tangentInverse=PxVec3(0.f);
        if(useTangents) avbdSetTangentMetric(material,mobility[1],mobility[2],tangentCross);
        point.state=si;
        point.friction=row.scalar().c.mu;
        point.slidingFriction=response.slidingFriction;
        if(row.header().bodyA==row.header().bodyB)
            for(auto& axis:point.axes)for(PxU32 k=0;k<3;++k)for(PxU32 j=0;j<2;++j)
            {
                axis.jacobian[k][j]+=axis.jacobian[k][j+2];
                axis.response[k][j]+=axis.response[k][j+2];
                axis.jacobian[k][j+2]=axis.response[k][j+2]=0.f;
            }
        AvbdSealedMaterialDelta sealed={};
        const PxU32 bodyA=row.header().bodyA, bodyB=row.header().bodyB;
        auto& velocityDelta=mContactMaterial.delta;
        const auto accum=[&](PxU32 ep,const PxVec3& lin,double linScale,const PxVec3& ang,double angScale)
        {
            if(InlineSeal)
            {
                const PxU32 id=ep==0 ? bodyA : bodyB;
                auto& vd=velocityDelta[id];
                for(PxU32 c=0;c<3;++c){vd.coordinate[c][0]+=double(lin[c])*linScale; vd.coordinate[c][1]+=double(ang[c])*angScale;}
                return;
            }
            double* dstLin=ep==0 ? sealed.linA : sealed.linB;
            double* dstAng=ep==0 ? sealed.angA : sealed.angB;
            for(PxU32 c=0;c<3;++c){dstLin[c]+=double(lin[c])*linScale; dstAng[c]+=double(ang[c])*angScale;}
            sealed.mask|=PxU8(1u<<ep);
        };
        const bool canReuseResponse=replayCertificate && material.solveNormal && !jointLinearRestitution &&
            (material.solveTangent || (PxAbs(material.tangentImpulse0)<1.0e-12f && PxAbs(material.tangentImpulse1)<1.0e-12f));
        if(canReuseResponse)
        {
            const double imp[3]={material.normalImpulse,material.tangentImpulse0,material.tangentImpulse1};
            const PxU32 impCount=material.solveTangent?3u:1u;
            for(PxU32 k=0;k<impCount;++k)
            {
                const double v=imp[k];
                if(!PxIsFinite(PxReal(v)) || PxAbs(PxReal(v))<1.0e-12f)continue;
                const auto& r=point.axes[k].response;
                if(bodyA<mBodies.size())accum(0,PxVec3(r[0][0],r[1][0],r[2][0]),v,PxVec3(r[0][1],r[1][1],r[2][1]),v);
                if(bodyB<mBodies.size())accum(1,PxVec3(r[0][2],r[1][2],r[2][2]),v,PxVec3(r[0][3],r[1][3],r[2][3]),v);
            }
        }
        else
        {
            if(!replayCertificate && !jointLinearRestitution && (compliant || (row.header().flags & eAVBD_ROW_FRESH) == 0))
            {
                const PxU32 ids[2] = { bodyA, bodyB };
                const bool reconstruct[2] = { reconstructA, reconstructB };
                const PxReal signs[2] = { 1.0f, -1.0f };
                const PxReal impulses[3] = {
                    PxMax(0.0f, -row.scalar().lambda * dt),
                    -row.scalar().c.lambdaT0 * dt,
                    -row.scalar().c.lambdaT1 * dt
                };
                const PxU32 componentCount = row.scalar().positionTangent ? 3u : 1u;
                for(PxU32 endpoint = 0; endpoint < 2; ++endpoint)
                {
                    if(!reconstruct[endpoint] || ids[endpoint] >= mBodies.size())
                        continue;
                    const AvbdSolverBody& b = mBodies[ids[endpoint]];
                    for(PxU32 component = 0; component < componentCount; ++component)
                    {
                        const PxVec3 localPoint = component == 0 ?
                            (endpoint == 0 ? row.scalar().c.ogcRA.vec() : row.scalar().c.ogcRB.vec()) :
                            (endpoint == 0 ? row.scalar().rA : row.scalar().rB);
                        const PxVec3 persistentArm = b.q.rotate(localPoint);
                        const PxReal impulse = impulses[component];
                        if(!PxIsFinite(impulse) || PxAbs(impulse) <= 1.0e-12f)
                            continue;
                        const PxVec3 endpointAxis = axes[component] * signs[endpoint];
                        const PxVec3 linearDelta = endpointAxis * (impulse * b.invMass * (endpoint ? response.scale.linear1 : response.scale.linear0));
                        const PxVec3 angularDelta = avbdWorldInvInertiaMul(b, persistentArm.cross(endpointAxis)) * (impulse * (endpoint ? response.scale.angular1 : response.scale.angular0));
                        accum(endpoint, linearDelta, 1.0, angularDelta, 1.0);
                    }
                    material.normalCapacity = PxMax(material.normalCapacity, impulses[0]);
                }
            }
            if(replayCertificate)
            {
                const double imp[3]={material.normalImpulse,material.tangentImpulse0,material.tangentImpulse1};
                const PxVec3 arms[2]={material.armA,material.armB};
                const PxReal signs[2]={1.0f,-1.0f};
                for(PxU32 k=0;k<3;++k)
                {
                    const double impulse=imp[k];
                    if(!PxIsFinite(PxReal(impulse)) || PxAbs(PxReal(impulse))<1.0e-12f)continue;
                    for(PxU32 endpoint=0;endpoint<2;++endpoint)
                    {
                        const PxU32 id=endpoint==0?bodyA:bodyB;
                        if(id>=mBodies.size())continue;
                        const AvbdSolverBody& b=mBodies[id];
                        if(!avbdBodyResponds(b))continue;
                        const PxVec3 endpointAxis=axes[k]*signs[endpoint];
                        accum(endpoint,endpointAxis,impulse*double(b.invMass)*(endpoint ? response.scale.linear1 : response.scale.linear0),
                            avbdWorldInvInertiaMul(b,arms[endpoint].cross(endpointAxis)),
                            impulse*(endpoint ? response.scale.angular1 : response.scale.angular0));
                    }
                }
            }
        }
        mMaterialRowsScratch[si]=material;
        if(InlineSeal)
        {
            if(material.solveNormal || material.solveTangent)
            {
                auto& program=mContactMaterial;
                const PxU32 active=program.points.size();
                if(program.patches.empty() || program.patches.back().count==AvbdContactMaterial::PointsPerPatch ||
                    program.patches.back().body[0]!=bodyA || program.patches.back().body[1]!=bodyB)
                {
                    AvbdMaterialPatch patch={active,0,{bodyA,bodyB},{0,0}};
                    for(PxU32 s=0;s<2;++s)
                        if(patch.body[s]<mBodies.size() && avbdBodyResponds(mBodies[patch.body[s]]))
                            patch.invMass[s]=mBodies[patch.body[s]].invMass;
                    program.patches.pushBack(patch);
                }
                ++program.patches.back().count;
                program.points.pushBack(point);
            }
            PX_UNUSED(sealed);
        }
        else
        {
            if(material.solveNormal || material.solveTangent) sealed.mask|=4;
            sealed.bodyA=bodyA;
            sealed.bodyB=bodyB;
            mMaterialDeltaScratch[si]=sealed;
            mContactMaterial.points[si]=point;
        }
    }
}

void AvbdDynamicsContext::sealImpactMaterial()
{
    auto& program=mContactMaterial;
    auto& velocityDelta=program.delta;
    program.patches.reserve(mMaterialRowsScratch.size());
    PxU32 active=0;
    for(PxU32 si=0;si<mMaterialRowsScratch.size();++si)
    {
        const auto& sealed=mMaterialDeltaScratch[si];
        const PxU32 bodyA=sealed.bodyA,bodyB=sealed.bodyB;
        if(sealed.mask&1)
        {
            auto& vd=velocityDelta[bodyA];
            for(PxU32 c=0;c<3;++c){vd.coordinate[c][0]+=sealed.linA[c];vd.coordinate[c][1]+=sealed.angA[c];}
        }
        if(sealed.mask&2)
        {
            auto& vd=velocityDelta[bodyB];
            for(PxU32 c=0;c<3;++c){vd.coordinate[c][0]+=sealed.linB[c];vd.coordinate[c][1]+=sealed.angB[c];}
        }
        if(!(sealed.mask&4)) continue;
        // The endpoints' poses and incoming velocity are frozen for this step.
        // The accumulated velocity deltas remain live throughout the solve.
        if(program.patches.empty() || program.patches.back().count==AvbdContactMaterial::PointsPerPatch ||
            program.patches.back().body[0]!=bodyA || program.patches.back().body[1]!=bodyB)
        {
            AvbdMaterialPatch patch={active,0,{bodyA,bodyB},{0,0}};
            for(PxU32 s=0;s<2;++s)
                if(patch.body[s]<mBodies.size() && avbdBodyResponds(mBodies[patch.body[s]]))
                    patch.invMass[s]=mBodies[patch.body[s]].invMass;
            program.patches.pushBack(patch);
        }
        ++program.patches.back().count;
        if(active!=si)program.points[active]=program.points[si];
        ++active;
    }
    program.points.resizeUninitialized(active);
}

bool AvbdDynamicsContext::advanceContactMaterial()
{
    auto& p=mContactMaterial;
    const bool materialStats = mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_MATERIAL_STATS);
    p.measureFinal = materialStats;
    if(p.coloredSpinPending)
    {
        p.coloredSpinPending = false;
        if(materialStats)
        {
            AvbdMaterialResidual residual;
            for(PxU32 j=0; j<p.coloredJobs(); ++j)
                residual.include(p.jobs[j].residual.error, p.jobs[j].residual.scale);
            std::fprintf(stderr,"[AVBD_MATERIAL_SWEEP] coupled=1 iterations=%u residual=%.9g points=%u patches=%u islandJobs=%u colored=%u\n",
                AVBD_MATERIAL_MAX_ITERS,double(residual.error/residual.scale),p.points.size(),p.patches.size(),
                p.jobs.size()-p.coloredJobs(),p.order.size());
        }
        return true;
    }
    if(mColorTasks && mColorTasks->materialCompiling)
    {
        while(mColorTasks->materialCompileCursor<mMaterialRowsScratch.size())
            if(!dispatchRowRanges(MaterialCompileStage,mColorTasks->materialCompileCursor,mMaterialRowsScratch.size(),256))return false;
        mColorTasks->materialCompiling=false;
        sealImpactMaterial();
    }
    if(mColorTasks && mColorTasks->materialSchedulePending)
    {
        mColorTasks->materialSchedulePending=false;
        mContactMaterial.schedule(mMaterialComponentParentScratch,mStep.workers);
        bool coloredBounce = false;
        const AvbdMaterialRow* states = mMaterialRowsScratch.begin();
        for(PxU32 idx = 0; idx < p.order.size() && !coloredBounce; ++idx)
        {
            const AvbdMaterialPatch& patch = p.patches[p.order[idx]];
            for(PxU32 pt = patch.begin; pt < patch.begin + patch.count; ++pt)
            {
                if(states[p.points[pt].state].normalTarget > 0.0f)
                {
                    coloredBounce = true;
                    break;
                }
            }
        }
        p.coloredHasBounce = coloredBounce;
        p.friction = !coloredBounce;
    }
    if(p.patches.empty())
        return true;

    const PxU32 islandJobs=p.jobs.size()-p.coloredJobs();
    if(!p.islandsDone)
    {
        while(p.islandCursor<islandJobs)
            if(!dispatchRowRanges(MaterialIslandStage,p.islandCursor,islandJobs,1)) return false;
        p.islandsDone=true;
        if(p.order.empty())
        {
            if(materialStats)
            {
                AvbdMaterialResidual residual;
                for(PxU32 j=p.coloredJobs(); j<p.jobs.size(); ++j)
                    residual.include(p.jobs[j].residual.error, p.jobs[j].residual.scale);
                std::fprintf(stderr,"[AVBD_MATERIAL_SWEEP] coupled=1 iterations=%u residual=%.9g points=%u patches=%u islandJobs=%u colored=0\n",
                    AVBD_MATERIAL_MAX_ITERS,double(residual.error/residual.scale),p.points.size(),p.patches.size(),islandJobs);
            }
            return true;
        }
    }

    // Cooperative single-dispatch colored material spin wave: collapses up to
    // 256 per-wave OS dispatcher barriers into 1 single task wave with deadlock-free
    // monotonic work-completion progress counters.
    if(!p.order.empty() && mStep.continuation && mStep.workers > 1 && p.offsets.size() >= 2)
    {
        const PxU32 nbWaves = p.offsets.size() - 1u;
        PxU32 maxWaveJobs = 0u;
        for(PxU32 w = 0; w < nbWaves; ++w)
            maxWaveJobs = PxMax(maxWaveJobs, p.offsets[w + 1u] - p.offsets[w]);
        const PxU32 nbLanes = PxMin(mStep.workers, PxClamp(maxWaveJobs, 1u, PxU32(AvbdCpuBatch::TaskLimit)));
        if(nbLanes >= 2u)
        {
            const PxU32 totalSlots = 2u * AVBD_MATERIAL_MAX_ITERS * (nbWaves + 1u) + 8u;
            p.coopSlots.resizeUninitialized(totalSlots);
            PxMemZero(p.coopSlots.begin(), size_t(totalSlots) * sizeof(AvbdMaterialCoopSlot));
            p.coloredSpinPending = true;
            PxU32 starts[AvbdCpuBatch::TaskLimit], stops[AvbdCpuBatch::TaskLimit];
            for(PxU32 l = 0; l < nbLanes; ++l) { starts[l] = l; stops[l] = l + 1u; }
            if(!submitLocalWave(MaterialColoredSpinStage, nbLanes, starts, stops))
                return false;
            p.coloredSpinPending = false;
            if(materialStats)
            {
                AvbdMaterialResidual residual;
                for(PxU32 j=0; j<p.coloredJobs(); ++j)
                    residual.include(p.jobs[j].residual.error, p.jobs[j].residual.scale);
                std::fprintf(stderr,"[AVBD_MATERIAL_SWEEP] coupled=1 iterations=%u residual=%.9g points=%u patches=%u islandJobs=%u colored=%u\n",
                    AVBD_MATERIAL_MAX_ITERS,double(residual.error/residual.scale),p.points.size(),p.patches.size(),
                    islandJobs,p.order.size());
            }
            return true;
        }
    }

    while(!p.order.empty())
    {
        while(p.coloredSweeps<p.sweepsPerCheck)
        {
            while(p.color+1<p.offsets.size())
            {
                const PxU32 end=p.offsets[p.color+1];
                PxU32 wavePatches = 0;
                for(PxU32 j = p.cursor; j < end; ++j)
                    wavePatches += p.jobs[j].end - p.jobs[j].begin;
                if(p.cursor + 1u == end || (mStep.workers > 1 && wavePatches < 96u))
                {
                    AvbdMaterialBatch batch={p,mMaterialRowsScratch.begin(),p.cursor,end,AvbdMaterialBatch::Update,p.friction,false,false};
                    mKernels.launch(AVBD_CONTACT_MATERIAL_BATCH,&batch);
                    p.cursor = end;
                }
                else
                {
                    while(p.cursor<end)
                        if(!dispatchRowRanges(MaterialSolveStage,p.cursor,end,1)) return false;
                }
                ++p.color;
            }
            p.cursor=p.color=0;
            ++p.coloredSweeps;
        }
        PxU32 completed=p.iteration+p.sweepsPerCheck;
        if(p.checksResidual())
        {
            if(completed == AVBD_MATERIAL_MAX_ITERS && !materialStats)
            {
                if(p.friction) break;
                p.friction = true;
                completed = 0;
            }
            else
            {
                while(p.cursor<p.coloredJobs())
                    if(!dispatchRowRanges(MaterialResidualStage,p.cursor,p.coloredJobs(),1)) return false;
                AvbdMaterialResidual residual;
                for(PxU32 j=0; j<p.coloredJobs(); ++j)
                    residual.include(p.jobs[j].residual.error,p.jobs[j].residual.scale);
                if(completed==AVBD_MATERIAL_MAX_ITERS || residual.converged())
                {
                    if(materialStats)
                        std::fprintf(stderr,"[AVBD_MATERIAL_SWEEP] coupled=%u iterations=%u residual=%.9g points=%u patches=%u islandJobs=%u colored=%u\n",
                            unsigned(p.friction),completed,double(residual.error/residual.scale),p.points.size(),p.patches.size(),
                            islandJobs,p.order.size());
                    if(p.friction) break;
                    p.friction=true; completed=0;
                }
            }
            // Probe light contacts after 1, 2 and 4 sweeps. On sustained loads,
            // double the interval between full KKT scans, up to the phase cap.
            p.nextCheck=PxMin(AVBD_MATERIAL_MAX_ITERS,PxMax(1u,2*completed));
        }
        p.iteration=completed;
        p.sweepsPerCheck=PxU8(PxMin(PxU32(AvbdContactMaterial::MaxSweepsPerCheck),p.nextCheck-completed));
        p.color=p.cursor=p.coloredSweeps=0;
    }
    return true;
}

// PhysX exposes at most two anchors per patch. Combine additional AVBD
// point impulses with the closer reported anchor, preserving total impulse.
static void avbdReportFriction(PxFrictionPatch& patch, const PxVec3& position, const PxVec3& impulse)
{
    if(patch.anchorCount < PxFrictionPatch::MAX_ANCHOR_COUNT)
    {
        const PxU32 i=patch.anchorCount++;
        patch.anchorPositions[i]=position;
        patch.anchorImpulses[i]=impulse;
    }
    else
    {
        const PxReal d0=(patch.anchorPositions[0]-position).magnitudeSquared();
        const PxReal d1=(patch.anchorPositions[1]-position).magnitudeSquared();
        patch.anchorImpulses[d1<d0 ? 1 : 0]+=impulse;
    }
}

void AvbdDynamicsContext::publishNpContactImpulses()
{
    if(mNpImpulseOutputs.empty()) return;
    // Skipped points carry no impulse. Complete geometric witnesses can alias
    // one original NP point, so initialize the entire host span before scatter.
    for(const auto& output : mNpImpulseOutputs)
        PxMemZero(output.impulses,sizeof(PxReal)*output.count);
    if(mStep.usesCommonStepContract())
    {
        for(PxU32 i=0;i<mNpContactRowCount;++i)
        {
            const auto row=mRows[i];
            if(row.scalar().reactionOutput && !usesNpMaterial(i))
                *row.scalar().reactionOutput-=mDt*row.scalar().lambda;
        }
    }
    for(const auto& material : mMaterialRowsScratch)
    {
        const auto row=mRows[material.rowIndex];
        PxReal* slot=row.scalar().reactionOutput;
        if(!slot) continue;
        *slot=material.positionNormalImpulse+material.normalImpulse;
        PxFrictionPatch* patch=mNpResponses[material.rowIndex].frictionReport;
        if(patch && material.solveTangent && *slot>0.f)
        {
            const PxU32 a=row.header().bodyA, b=row.header().bodyB;
            const PxVec3 position=a<mBodies.size() ? mBodies[a].p+material.armA : mBodies[b].p+material.armB;
            PxVec3 axes[3];
            avbdMaterialDirections(row,mBodies,axes,false);
            avbdReportFriction(*patch,position,axes[1]*material.tangentImpulse0+axes[2]*material.tangentImpulse1);
        }
    }
}

void AvbdDynamicsContext::publishContactMaterial()
{
    const auto& velocityDelta=mContactMaterial.delta;

    // Recover support wrenches from the very impulse accepted by material.
    // Material rows are appended in increasing NP row order.
    for(const auto& reaction : mFixedReactions)
    {
        PxU32 lo=0, hi=mMaterialRowsScratch.size();
        while(lo<hi)
        {
            const PxU32 mid=lo+(hi-lo)/2;
            if(mMaterialRowsScratch[mid].rowIndex < reaction.row) lo=mid+1; else hi=mid;
        }
        if(lo==mMaterialRowsScratch.size() || mMaterialRowsScratch[lo].rowIndex!=reaction.row) continue;
        const auto& material=mMaterialRowsScratch[lo];
        const auto row=mRows[reaction.row];
        PxVec3 axes[3];
        avbdMaterialDirections(row,mBodies,axes,true);
        const PxVec3 impulse = reaction.sign*(axes[0]*material.normalImpulse +
            axes[1]*material.tangentImpulse0 + axes[2]*material.tangentImpulse1);
        auto& result=getConstraintWriteBackPool()[reaction.writeback];
        result.linearImpulse += impulse;
        result.angularImpulse += reaction.arm.cross(impulse);
    }
// Publish only the converged net response.  Position-AL removal and total
	// material replay can each be very large for a heavy body on a light joint
	// graph; exposing either intermediate to PxReal body state loses the small
	// physical difference that the material KKT actually solved.
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.core || !avbdBodyResponds(b))
			continue;
		const PxVec3 linearDelta = velocityDelta[i].linearPx();
		const PxVec3 angularDelta = velocityDelta[i].angularPx();
		if(!linearDelta.isFinite() || !angularDelta.isFinite())
			continue;
		b.outputLinVel += linearDelta;
		b.outputAngVel += angularDelta;
		if(b.motion.kind)
		{
			const bool twist = b.motion.kind == AvbdAxialMotion::Twist;
			PxVec3& velocity = twist ? b.outputAngVel : b.outputLinVel;
			const PxReal maxSq = twist ? b.core->maxAngularVelocitySq : b.core->maxLinearVelocitySq;
			const PxReal speed2 = velocity.magnitudeSquared();
			if(speed2 > maxSq)
				velocity *= PxSqrt(maxSq / speed2);
		}
		avbdApplyLockFlagsToVel(b.core->lockFlags, b.outputLinVel, b.outputAngVel);
	}
	if(!mAxialLinks.empty()) finishAxialJoints();
}

void AvbdDynamicsContext::finishAxialJoints()
{
	// Resolve closing velocities at active, inelastic stops. The scalar
	// mass-metric projection cannot add kinetic energy.
	for(PxU32 sweep = 0; sweep < 12; ++sweep)
	{
		bool active = false;
		for(PxU32 k = 0; k < mAxialLinks.size(); ++k)
		{
			const PxU32 j = mAxialLinks[sweep & 1 ? mAxialLinks.size()-1-k : k].joint;
			const auto& joint = mJoints[j];
			if(joint.nbRows != 7) continue;
			const PxU32 a = joint.bodyA, b = joint.bodyB;
			auto* left = a < mBodies.size() ? &mBodies[a] : NULL;
			auto* right = b < mBodies.size() ? &mBodies[b] : NULL;
			const bool twist = (left ? left : right)->motion.kind == AvbdAxialMotion::Twist;
			for(PxU32 r = 5; r < 7; ++r)
			{
				const AvbdRowConstRef row = mRows[mJointRowOffsets[j]+r];
				if(avbdEvalC(row,mBodies) > 1.e-5f) continue;
				const auto& s = row.scalar();
				const PxVec3 n = twist ? s.j.jAngA.vec() : s.j.jLinA.vec();
				const PxReal wa = left ? (twist ? left->motion.inverseInertia : left->invMass) : 0;
				const PxReal wb = right ? (twist ? right->motion.inverseInertia : right->invMass) : 0;
				PxVec3* va = left ? (twist ? &left->outputAngVel : &left->outputLinVel) : NULL;
				PxVec3* vb = right ? (twist ? &right->outputAngVel : &right->outputLinVel) : NULL;
				const PxReal speed = (va ? n.dot(*va) : 0) - (vb ? n.dot(*vb) : 0);
				if(speed >= -1.e-6f) continue;
				const PxVec3 impulse = n * (-speed / (wa + wb));
				if(va) *va += impulse * wa;
				if(vb) *vb -= impulse * wb;
				active = true;
			}
		}
		if(!active) break;
	}

	// Eliminated rows have no AL multiplier. Recover each joint wrench
	// from the accepted momentum change minus external contact impulses.
	for(auto& link : mAxialLinks)
	{
		const auto& b = mBodies[link.body];
		link.impulse = (b.outputLinVel - b.linVel / (1 + b.core->linearDamping * mDt)) / b.invMass;
		const PxVec3 dw = b.outputAngVel - b.angVel / (1 + b.core->angularDamping * mDt);
		link.moment = (b.inertiaWorldInvH2 * dw) * (mDt * mDt);
	}
	for(const auto& material : mMaterialRowsScratch)
	{
		const auto row = mRows[material.rowIndex];
		const PxU32 ids[] = { row.header().bodyA, row.header().bodyB };
		for(PxU32 side = 0; side < 2; ++side)
		{
			if(ids[side] >= mBodies.size() || !mBodies[ids[side]].motion.kind) continue;
			auto& link = mAxialLinks[mBodies[ids[side]].motion.link];
			PxVec3 axes[3];
			avbdMaterialDirections(row, mBodies, axes, false);
			const PxVec3 impulse = (side ? -1.f : 1.f) *
				(axes[0] * (material.normalImpulse + material.positionNormalImpulse) +
				 axes[1] * material.tangentImpulse0 + axes[2] * material.tangentImpulse1);
			link.impulse -= impulse;
			link.moment -= (side ? material.armB : material.armA).cross(impulse);
		}
	}
	auto& pool = getConstraintWriteBackPool();
	for(PxU32 k = mAxialLinks.size(); k-- > 0;)
	{
		const auto& link = mAxialLinks[k];
		const auto& joint = mJoints[link.joint];
		const bool childA = joint.bodyA == link.body;
		const PxU32 parent = childA ? joint.bodyB : joint.bodyA;
		const PxVec3 p = mBodies[link.body].p;
		const PxVec3 anchor = bodyPose(joint.bodyA, joint.constraint->bodyCore0).p +
			mJointStates[joint.payloadIndex].body0WorldOffset;
		const PxReal sign = childA ? 1.f : -1.f;
		if(joint.constraint->index < pool.size())
		{
			auto& out = pool[joint.constraint->index];
			out.linearImpulse = sign * link.impulse;
			out.angularImpulse = sign * (link.moment + (p-anchor).cross(link.impulse));
		}
		if(parent < mBodies.size())
		{
			auto& up = mAxialLinks[mBodies[parent].motion.link];
			up.impulse += link.impulse;
			up.moment += link.moment + (p-mBodies[parent].p).cross(link.impulse);
		}
	}
}

// Project angular momentum in the inertia metric. An ordinary dot product
// with angular velocity is only correct on a principal axis.
static PxVec3 incomingAngularVelocity(const AvbdSolverBody& b)
{
	if(!b.motion.kind) return b.angVel;
	if(b.motion.kind == AvbdAxialMotion::Slide) return PxVec3(0);
	const PxVec3& n = b.motion.axis;
	const PxVec3 inertiaAxis = b.inertiaWorldInvH2 * n;
	return n * (inertiaAxis.dot(b.angVel) / inertiaAxis.dot(n));
}

// The support at a fixed center can supply linear impulse, but no torque
// on a free axis. Finite primal sweeps leave different pose residuals on
// the rigid and particle sides. Use the accepted particle impulse once,
// about that center, before applying authored damping and speed limits.
void AvbdDynamicsContext::balancePivotReactions(const PxArray<PxU32>& parent, PxReal invH)
{
    const PxU32 bodies=mBodies.size();
    const PxU32 linear=PxRigidDynamicLockFlag::eLOCK_LINEAR_X | PxRigidDynamicLockFlag::eLOCK_LINEAR_Y |
        PxRigidDynamicLockFlag::eLOCK_LINEAR_Z;
    const PxU32 angular=PxRigidDynamicLockFlag::eLOCK_ANGULAR_X | PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y |
        PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z;
    PxArray<PxU32> pivot;
    for(PxU32 i=0;i<bodies;++i)
    {
        const auto& b=mBodies[i];
        if(!avbdBodyResponds(b) || b.artic || b.motion.kind || !(mMaterialIncidentScratch[i]&eHAS_INCIDENT_ROW))continue;
        const PxU32 locks=PxU32(b.core->lockFlags);
        if((locks&linear)!=linear || (locks&angular)==angular || b.invInertia.minElement()<=0)continue;
        if(pivot.empty())pivot.resize(parent.size(),PX_MAX_U32);
        pivot[parent[i]]=i;
    }
    if(pivot.empty())return;

    // Only a single rigid coupled to freely responding material has a
    // uniquely determined reaction. A pin, static contact or joint can
    // absorb part of the torque, so keep its original velocity solve.
    struct Reaction {PxVec3d moment=PxVec3d(0);double kineticChange=0;bool loaded=false;};
    PxArray<Reaction> reaction(bodies);
    for(PxU32 i=0;i<bodies;++i)
        if(pivot[parent[i]]!=i)pivot[parent[i]]=PX_MAX_U32;
    for(PxU32 r=0;r<mRows.size();++r)
    {
        const auto& h=mRows[r].header();
        if(h.flags&eAVBD_ROW_INACTIVE)continue;
        bool external=!avbdIsNodalMaterial(h.kernelId);
        if(h.kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
        {
            const auto& d=mNodalContacts[h.geometryIndex-1];
            external=d.recoverOverlap || d.first[0]==PX_MAX_U32 || d.first[1]==PX_MAX_U32;
            // A finite-feature path can stop the rotation even if the last
            // dual update unloads this witness. Ignore untouched predictors.
            if(!external)for(PxU32 s=0;s<2;++s)if(d.first[s]<bodies)
            {
                const PxU32 i=d.first[s];
                const auto& b=mBodies[i];
                reaction[i].loaded |= mRows[r].scalar().lambda<0 ||
                    (b.q*b.qHat.getConjugate()).getImaginaryPart().magnitudeSquared()>64*PX_EPS_F32*PX_EPS_F32;
            }
        }
        if(!external)mRowProgram.forEachBlock(r,[&](PxU32 b)
        {
            external |= b<bodies ? !avbdBodyResponds(mBodies[b]) :
                !mBlocks[b].particle || !(mBlocks[b].particle->invMass>0);
        });
        if(external)mRowProgram.forEachBlock(r,[&](PxU32 b){pivot[parent[b]]=PX_MAX_U32;});
    }

    for(PxU32 i=bodies;i<parent.size();++i)
    {
        const PxU32 id=pivot[parent[i]];
        if(id==PX_MAX_U32 || !reaction[id].loaded)continue;
        const auto& p=*mBlocks[i].particle;
        // x1 = x0 + h*v1, so the moment arm can be evaluated at x0.
        // Subtracting the inertial target excludes the gravity impulse.
        const PxVec3d impulse=avbdOgcDouble(p.p-p.pHat)*(double(invH)/double(p.invMass));
        reaction[id].moment+=avbdOgcDouble(p.pStart-mBodies[id].pStart).cross(impulse);
        reaction[id].kineticChange+=impulse.dot(avbdOgcDouble((p.p-p.pStart)+(p.pHat-p.pStart)))*(.5*invH);
    }
    for(PxU32 i=0;i<bodies;++i)
    {
        const auto& delta=reaction[i].moment;
        if(pivot[parent[i]]!=i || delta.isZero())continue;
        auto& b=mBodies[i];
        const PxVec3 inertia(1.f/b.invInertia.x,1.f/b.invInertia.y,1.f/b.invInertia.z);
        const PxVec3 incoming=b.qStart.rotate(inertia.multiply(b.qStart.rotateInv(b.angVel)));
        PxVec3 rhs=incoming-PxVec3(PxReal(delta.x),PxReal(delta.y),PxReal(delta.z));
        const PxMat33 rotation(b.q);
        PxMat33 metric=rotation*PxMat33::createDiagonal(inertia)*rotation.getTranspose();
        for(PxU32 k=0;k<3;++k)if(PxU32(b.core->lockFlags)&(PxRigidDynamicLockFlag::eLOCK_ANGULAR_X<<k))
        {
            rhs[k]=0;
            for(PxU32 j=0;j<3;++j)metric[k][j]=metric[j][k]=j==k?1.f:0.f;
        }
        const PxReal det=metric.getDeterminant();
        if(!(det>0) || !PxIsFinite(det))continue;
        const PxVec3 spin=metric.getInverse()*rhs;
        // Do not turn a finite-iteration defect into extra kinetic energy.
        // Elastic unloading already present in the primal can be retained.
        const double available=.5*incoming.dot(b.angVel)-reaction[i].kineticChange;
        const double current=.5*b.outputAngVel.dot(metric*b.outputAngVel);
        if(spin.isFinite() && .5*spin.dot(rhs)<=PxMax(current,available))b.outputAngVel=spin;
    }
}

void AvbdDynamicsContext::prepareRigidVelocities(PxReal dt)
{
    if(mBodies.empty() && !mContactRowCount)return;
	const PxReal invH = dt > 0.0f ? 1.0f / dt : 0.0f;
	// Compile one exclusive writeback epoch per dynamic endpoint.  A body whose
	// incident program is contact-only starts the material solve at solve-start
	// velocity and replays its Position-AL certificate.  A joint/soft endpoint
	// keeps pose-derived velocity; mixed contacts replay the same normal and
	// passive-tangent certificate only on their contact-only endpoint.
	PxArray<PxU8>& materialBody = mMaterialBodyScratch;
	PxArray<PxU8>& incidence = mMaterialIncidentScratch;
	PxArray<PxU32>& epochParent = mMaterialComponentParentScratch;
	// Free bodies already have their inertial velocity. Finite differencing a
	// rounded position or a normalized quaternion loses momentum every step.
	const auto freeMotion = [&](PxU32 i)
	{
		return !mBodies[i].artic && i+1 < mRowProgram.blockOffsets.size() &&
			mRowProgram.blockOffsets[i] == mRowProgram.blockOffsets[i+1];
	};

	if(!mContactRowCount && mReleasedRigidBodies.empty() && !mStep.hasParticleBlocks)
	{
		for(PxU32 i = 0; i < mBodies.size(); ++i)
		{
			AvbdSolverBody& b = mBodies[i];
			if(!b.core) continue;
			if(mStep.featherstoneCoupling && b.artic)
				continue;
			if(b.invMass == 0.0f || b.isKinematic)
			{
				if(b.core->fixedBaseLink)
				{
					b.outputLinVel = PxVec3(0.0f);
					b.outputAngVel = PxVec3(0.0f);
				}
				continue;
			}
			PxVec3 lin, ang;
			if(b.hasVelocityProjection || b.motion.kind || freeMotion(i))
			{
				lin = b.hasVelocityProjection ? b.outputLinVel : b.motion.linear(b.linVel);
				ang = b.hasVelocityProjection ? b.outputAngVel : incomingAngularVelocity(b);
			}
			else avbdPoseDeltaVel(b, invH, lin, ang);
			avbdApplyLockFlagsToVel(b.core->lockFlags, lin, ang);
			if(b.core->linearDamping > 0.0f) lin *= 1.0f / (1.0f + b.core->linearDamping * dt);
			if(b.core->angularDamping > 0.0f) ang *= 1.0f / (1.0f + b.core->angularDamping * dt);
			const PxReal linSq = lin.magnitudeSquared();
			if(linSq > b.core->maxLinearVelocitySq && linSq > 1.0e-12f)
				lin *= PxSqrt(b.core->maxLinearVelocitySq / linSq);
			const PxReal angSq = ang.magnitudeSquared();
			if(angSq > b.core->maxAngularVelocitySq && angSq > 1.0e-12f)
				ang *= PxSqrt(b.core->maxAngularVelocitySq / angSq);
			b.outputLinVel = lin;
			b.outputAngVel = ang;
		}
		if(!mStep.usesCommonStepContract()) prepareImpactMaterial(dt, materialBody, 0);
		return;
	}
	if(mBlockBudget.empty()) compileVelocityComponents(epochParent);
	PxU32 materialEnd = 0;
	materialBody.resize(mBlocks.size());
	for(PxU32 i = mBodies.size(); i < mBlocks.size(); ++i) materialBody[i] = 0;
	incidence.clear();
	incidence.resize(mBlocks.size(),0);
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		// A contact-only body normally publishes the OGC pose velocity. The row
		// pass below retains solve-start velocity only for a phase-I feasibility
		// program, whose geometric repair is not physical momentum.
		materialBody[i] = (!mStep.usesCommonStepContract() || independentRigid(i)) && mBodies[i].core && mBodies[i].invMass > 0.0f &&
			!mBodies[i].isKinematic && !mBodies[i].artic;
	}
	PxArray<PxU8> released;
    if(!mReleasedRigidBodies.empty())
    {
        released.resize(mBlocks.size(),0);
        for(PxU32 b : mReleasedRigidBodies) released[b]=1;
    }
    // Keep just the deepest penetration per box, using the existing velocity
    // ownership pass. The common non-overlap case allocates no scratch.
    PxArray<PxU32> repair;
    for(PxU32 ri = 0; ri < mRows.size(); ++ri)
	{
		const AvbdRowConstRef& row = mRows[ri];
		if(row.header().flags & eAVBD_ROW_INACTIVE) continue;
		if(row.header().kernelId==eAVBD_ROW_KERNEL_NODAL_CONTACT)
		{
			const auto& d=mNodalContacts[row.header().geometryIndex-1];
			if(d.volumeBoxSide<2 && d.recoverOverlap)
			{
				if(repair.empty())repair.resize(mBodies.size(),PX_MAX_U32);
				PxU32& slot=repair[d.first[d.volumeBoxSide]];
				if(slot==PX_MAX_U32 || d.restDistance-d.feature->separation >
					mNodalContacts[slot].restDistance-mNodalContacts[slot].feature->separation)
					slot=row.header().geometryIndex-1;
			}
		}
		if((row.header().flags & (eAVBD_ROW_CONTACT | eAVBD_ROW_SOFT_PAIR)) == eAVBD_ROW_CONTACT &&
			ri < mNpContactRowCount && usesNpMaterial(ri))
			materialEnd = ri + 1;
		mRowProgram.forEachBlock(ri, [&](PxU32 block)
		{
			if(!(row.header().flags & eAVBD_ROW_CONTACT) && block < mBodies.size() && mBodies[block].motion.kind)
			{
				incidence[block] |= eHAS_INCIDENT_ROW;
				return;
			}
			if(!(row.header().flags & eAVBD_ROW_CONTACT))
				incidence[epochParent[block]] |= eCOMPONENT_HAS_JOINT;
			if(block >= mBodies.size()) return;
			if(mStep.featherstoneCoupling && mBodies[block].artic)
				incidence[epochParent[block]] |= eCOMPONENT_HAS_JOINT;
			incidence[block] |= eHAS_INCIDENT_ROW;
			if((row.header().flags & (eAVBD_ROW_CONTACT | eAVBD_ROW_SOFT_PAIR)) != eAVBD_ROW_CONTACT)
				materialBody[block] = 0;
		});
	}
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		materialBody[i] = PxU8(materialBody[i] && ((incidence[i] & eHAS_INCIDENT_ROW) || (!released.empty() && released[i])));
	}
	// Velocity epoch belongs to the complete dynamic component. Resetting a
	// contact-only projectile while its spring/joint endpoint retains BDF
	// replaces only half of the coupled impulse and creates net momentum.
	// For a free contact component, restitution acts on the incoming
	// momenta through equal and opposite material impulses. Taking BDF
	// velocities instead would retain the finite-primal momentum residual.
	for(PxU32 i = 0; i < mBlocks.size(); ++i)
		if(!materialBody[i]) materialBody[epochParent[i]] = 0;
	for(PxU32 i = 0; i < mBodies.size(); ++i)
		materialBody[i] = materialBody[epochParent[i]];
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.core)
			continue;
		if(mStep.featherstoneCoupling && b.artic)
			continue;
		if(b.invMass == 0.0f || b.isKinematic)
		{
			if(b.core->fixedBaseLink)
			{
				b.outputLinVel = PxVec3(0.0f);
				b.outputAngVel = PxVec3(0.0f);
			}
			continue;
		}
		PxVec3 lin;
		PxVec3 ang;
		if(materialBody[i] || b.hasVelocityProjection || b.motion.kind || freeMotion(i))
		{
			lin = b.hasVelocityProjection ? b.outputLinVel : b.motion.linear(b.linVel);
			ang = b.hasVelocityProjection ? b.outputAngVel : incomingAngularVelocity(b);
		}
		else
		{
			avbdPoseDeltaVel(b, invH, lin, ang);
			// Geometric repair is not launch velocity. Preserve incoming
			// separation and tangential motion, even on a multi-point patch.
			if(!repair.empty() && repair[i]!=PX_MAX_U32)
			{
				const auto& d=mNodalContacts[repair[i]];
				const PxVec3 n=d.volumeBoxSide ? -d.feature->normal : d.feature->normal;
				const PxReal extra=n.dot(lin)-PxMax(0.f,n.dot(b.linVel));
				lin-=n*PxClamp(extra,0.f,(d.restDistance-d.feature->separation)*invH);
			}
		}
		avbdApplyLockFlagsToVel(b.core->lockFlags, lin, ang);

		b.outputLinVel = lin;
		b.outputAngVel = ang;
	}

	if(mStep.localBudget && !mNodalContacts.empty() && !mStep.particlesRetired && !mLocalDomainFailed)
		balancePivotReactions(epochParent,invH);

	// Damping and public speed limits define the material solve's incoming
	// velocity epoch.  Contact complementarity must be the last writer: damping
	// different endpoint types after friction has closed vt immediately creates
	// new slip, while post-material caps discard a required support impulse.
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.core || b.invMass == 0.0f || b.isKinematic || (mStep.featherstoneCoupling && b.artic))
			continue;
		// Pose reconstruction includes constraint-generated velocity modes that
		// did not exist when the inertial target was integrated.  Authored body
		// damping therefore belongs at the final velocity boundary as well.
		if(b.core->linearDamping > 0.0f)
		{
			const PxReal decay = 1.0f / (1.0f + b.core->linearDamping * dt);
			b.outputLinVel *= decay;
		}
		if(b.core->angularDamping > 0.0f)
		{
			const PxReal decay = 1.0f / (1.0f + b.core->angularDamping * dt);
			b.outputAngVel *= decay;
		}
		const PxReal linSq = b.outputLinVel.magnitudeSquared();
		if(linSq > b.core->maxLinearVelocitySq && linSq > 1.0e-12f)
		{
			const PxReal scale = PxSqrt(b.core->maxLinearVelocitySq / linSq);
			b.outputLinVel *= scale;
		}
		const PxReal angSq = b.outputAngVel.magnitudeSquared();
		if(angSq > b.core->maxAngularVelocitySq && angSq > 1.0e-12f)
		{
			const PxReal scale = PxSqrt(b.core->maxAngularVelocitySq / angSq);
			b.outputAngVel *= scale;
		}
	}

	if(!mStep.usesCommonStepContract() || materialEnd)
		prepareImpactMaterial(dt,materialBody,materialEnd);
}

void AvbdDynamicsContext::finalizeRigidBodies(PxReal dt)
{
	// This is the only Host publication boundary for Rigid6. Both the rigid-only
	// and heterogeneous material programs have already updated output* in the
	// backend, so no intermediate pose/velocity is visible to PxsBodyCore.
	AvbdBodyIndex articParentIndex;
	bool articParentIndexBuilt = false;
	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.core)
			continue;
		if(mStep.featherstoneCoupling && b.artic)
			continue;
		if(!b.invMass && !b.isKinematic && b.core->inverseMass > 0)
        {
            b.invMass = b.core->inverseMass;
            b.invInertia = b.core->inverseInertia;
        }
        if(b.invMass == 0.0f || b.isKinematic)
		{
			if(b.core->fixedBaseLink)
			{
				b.core->linearVelocity = PxVec3(0.0f);
				b.core->angularVelocity = PxVec3(0.0f);
			}
			if(b.artic)
			{
				Cm::SpatialVectorF* mv =
					b.artic->getArticulationData().getMotionVelocities();
				if(mv)
					mv[b.linkIndex] = Cm::SpatialVectorF(
						PxVec3(0.0f), PxVec3(0.0f));
			}
			continue;
		}
		if(b.rigid)
			b.rigid->mLastTransform = b.core->body2World;
		b.core->body2World.p = b.p;
		b.core->body2World.q = b.q;
		b.core->linearVelocity = b.outputLinVel;
		b.core->angularVelocity = b.outputAngVel;
		avbdLockCoreVel(*b.core);
		if(b.artic)
			avbdSyncArticMotionVel(b);
	}

	for(PxU32 i = 0; i < mBodies.size(); ++i)
	{
		AvbdSolverBody& b = mBodies[i];
		if(!b.core)
			continue;
		if(b.artic && b.linkIndex > 0 && !mStep.featherstoneCoupling)
		{
			ArticulationData& artData = b.artic->getArticulationData();
			const ArticulationLink& link = artData.getLink(b.linkIndex);
			if(link.inboundJoint && link.parent != DY_ARTICULATION_LINK_NONE)
			{
				ArticulationJointCoreData& jd = artData.getJointData(b.linkIndex);
				if(!articParentIndexBuilt) { articParentIndex.build(mBodies); articParentIndexBuilt = true; }
				const PxU32 parentIdx = articParentIndex.find(artData.getLink(link.parent).bodyCore);
				if(jd.nbDof == 1 && jd.jointOffset != PX_MAX_U32 &&
					artData.getJointPositions() && parentIdx < mBodies.size())
				{
					PxVec3 jLinA, jAngA, jLinB, jAngB;
					PxReal C = 0.0f;
					const PxU32 axis = link.inboundJoint->dofIds[0];
					if(axis < PxArticulationAxis::eCOUNT &&
						avbdArticAxis(mBodies[parentIdx], b, *link.inboundJoint, axis,
							jLinA, jAngA, jLinB, jAngB, C))
					{
						artData.getJointPositions()[jd.jointOffset] = C;
						PxReal* jv = artData.getJointVelocities();
						if(jv && mBodies[parentIdx].core)
						{
							const PxVec3 vA = mBodies[parentIdx].core->linearVelocity;
							const PxVec3 wA = mBodies[parentIdx].core->angularVelocity;
							const PxVec3 lin = b.core->linearVelocity;
							const PxVec3 ang = b.core->angularVelocity;
							jv[jd.jointOffset] = jLinA.dot(vA) + jAngA.dot(wA) +
								jLinB.dot(lin) + jAngB.dot(ang);
						}
						link.inboundJoint->jointPos[axis] = C;
					}
				}
			}
		}
		else if(b.rigid && b.invMass > 0.0f && !b.isKinematic)
		{
			PxReal softPartnerEnergy = 0.0f;
			if(mStep.hasParticleBlocks && mStep.rowProgramValid && i + 1 < mRowProgram.blockOffsets.size())
			{
				const PxU32 lo = mRowProgram.blockOffsets[i], hi = mRowProgram.blockOffsets[i + 1];
				for(PxU32 j = lo; j < hi; ++j)
				{
					const AvbdRowConstRef row = mRows[mRowProgram.blockRows[j]];
					const auto& h = row.header();
					if(h.kernelId != eAVBD_ROW_KERNEL_NODAL_CONTACT || !(row.scalar().lambda < 0.0f))
						continue;
					for(PxU32 k = h.supportStart; k < h.supportStart + h.supportCount; ++k)
					{
						const AvbdBlock& blk = mBlocks[mRowSupports[k].block];
						if(blk.particle && blk.particle->invMass > 0.0f)
							softPartnerEnergy = PxMax(softPartnerEnergy, 0.5f * blk.particle->vel.magnitudeSquared());
					}
				}
			}
			if(softPartnerEnergy >= b.core->sleepThreshold)
			{
				b.core->wakeCounter = PxMax(b.core->wakeCounter, getWakeCounterResetValue());
				b.rigid->mInternalFlags &= ~PxsRigidBody::eSLEEPING_FLAGS;
			}
			else
			{
				const Cm::SpatialVector motion(b.core->linearVelocity,
					b.core->angularVelocity);
				if(!isSleepingDisabled())
				{
					const IG::IslandSim& islandSim = mIslandManager.getAccurateIslandSim();
					const PxU32 nodeIdx = i < mNodeIndexArray.size() ? mNodeIndexArray[i] : PX_INVALID_NODE;
					const PxU32 hasStaticTouch = (nodeIdx < islandSim.getNbNodes() && islandSim.getIslandIds()[nodeIdx] != IG_INVALID_ISLAND) ?
						islandSim.getIslandStaticTouchCount(PxNodeIndex(nodeIdx)) :
						PxU32(b.hasStaticTouch);
					sleepCheck(b.rigid, dt, mEnableStabilization, motion, hasStaticTouch);
				}
			}
		}
	}
}
