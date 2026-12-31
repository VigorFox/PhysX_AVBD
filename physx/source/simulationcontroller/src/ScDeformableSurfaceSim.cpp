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

#include "foundation/PxPreprocessor.h"

#if PX_SUPPORT_DEFORMABLE_SURFACE

#include "ScDeformableSurfaceSim.h"

#include "PxDeformableSurface.h"
#include "geometry/PxTriangleMesh.h"

using namespace physx;
using namespace Dy;

const PxsDeformableNpState* PxsDeformableNpState::get(const Sc::DeformableSurfaceSim* sim)
{
    return sim ? sim->getCpuNpState() : NULL;
}

Sc::DeformableSurfaceSim::DeformableSurfaceSim(DeformableSurfaceCore& core, Scene& scene) :
	GPUActorSim(scene, core, NULL)
{
	mLLDeformableSurface = scene.createLLDeformableSurface(this);

	mNodeIndex = scene.getSimpleIslandManager()->addNode(false, false, IG::Node::eDEFORMABLE_SURFACE_TYPE, mLLDeformableSurface);

	scene.getSimpleIslandManager()->activateNode(mNodeIndex);

	mLLDeformableSurface->setElementId(mShapeSim.getElementID());
    if(!scene.isUsingGpuDynamics())
    {
        mCpuNp=PX_NEW(PxsDeformableNpState)();
        auto& llCore=mLLDeformableSurface->getCore();
        auto& view=mCpuNp->view;
        view.flags=&llCore.bodyFlags;
        view.wakeCounter=&llCore.wakeCounter;
        view.friction=&llCore.cpuDynamicFriction;
        view.selfFilterDistance=&llCore.selfCollisionFilterDistance;
        mScene.getLowLevelContext()->mCpuDeformables.pushBack(&view);
    }
}

Sc::DeformableSurfaceSim::~DeformableSurfaceSim()
{
	if (!mLLDeformableSurface)
		return;

    if(mCpuNp)
    {
        mScene.getLowLevelContext()->mCpuDeformables.findAndReplaceWithLast(&mCpuNp->view);
        PX_DELETE(mCpuNp);
    }
	mScene.destroyLLDeformableSurface(*mLLDeformableSurface);

	mScene.getSimpleIslandManager()->removeNode(mNodeIndex);

	mCore.setSim(NULL);
}

bool Sc::DeformableSurfaceSim::isSleeping() const
{
	IG::IslandSim& sim = mScene.getSimpleIslandManager()->getAccurateIslandSim();
	return sim.getActiveNodeIndex(mNodeIndex) == PX_INVALID_NODE;
}

void Sc::DeformableSurfaceSim::onSetWakeCounter()
{
#if PX_SUPPORT_GPU_PHYSX
	mScene.getSimulationController()->setClothWakeCounter(mLLDeformableSurface);
#endif
	if (mLLDeformableSurface->getCore().wakeCounter > 0.f)
		mScene.getSimpleIslandManager()->activateNode(mNodeIndex);
	else
		mScene.getSimpleIslandManager()->deactivateNode(mNodeIndex);
}

void Sc::DeformableSurfaceSim::attachShapeCore(ShapeCore* core)
{
	mShapeSim.setCore(core);
	// Bounds reads the mesh through the low-level Surface.  Publish the Host
	// shape fact before the first bounds evaluation.
	mLLDeformableSurface->setShapeCore(core);
    if(mCpuNp)
    {
        auto& llCore=mLLDeformableSurface->getCore();auto& view=mCpuNp->view;
        view.transformCache=mShapeSim.getTransformCacheID();view.contactOffset=mShapeSim.getContactOffset();
        const PxTriangleMesh* mesh=mLLDeformableSurface->getTriangleMesh();
        view.positions=&llCore.positionInvMass;view.velocities=&llCore.velocity;view.restPositions=&llCore.restPosition;
        view.collision=view.simulation={mesh->getTriangles(),mesh->getNbTriangles(),mesh->getNbVertices(),3,
            PxU8(mesh->getTriangleMeshFlags()&PxTriangleMeshFlag::e16_BIT_INDICES?2:4)};
        view.state->mesh.bake(view);
    }
	{
		PX_ASSERT(getWorldBounds().isFinite());

		const PxU32 index = mShapeSim.getElementID();

		mScene.getBoundsArray().setBounds(getWorldBounds(), index);

		addToAABBMgr(Bp::FilterType::DEFORMABLE_SURFACE);
	}

}

PxBounds3 Sc::DeformableSurfaceSim::getWorldBounds(PxReal* maximumSpeed) const
{
	if(maximumSpeed)
		*maximumSpeed = 0;
	// The native GPU surface stores CUdeviceptr values in the same core fields.
	// Its initial host bound is the cooked mesh bound; device refit owns subsequent bounds.
	if(mCpuNp && mLLDeformableSurface)
	{
		const Dy::DeformableSurfaceCore& core = mLLDeformableSurface->getCore();
		PxTriangleMesh* mesh = mLLDeformableSurface->getTriangleMesh();
		if(core.positionInvMass && mesh)
		{
			PxBounds3 bounds = PxBounds3::empty();
			PxBounds3 velocities = PxBounds3::empty();
			const bool self = maximumSpeed && mCpuNp->view.selfCollision();
			PxReal maxSpeedSq = 0;
			for(PxU32 i = 0; i < mesh->getNbVertices(); ++i)
			{
				const PxVec3 p = core.positionInvMass[i].getXYZ();
				if(maximumSpeed && core.velocity)
				{
					const PxVec3 v = core.positionInvMass[i].w > 0 ? core.velocity[i].getXYZ() : PxVec3(0);
					maxSpeedSq = PxMax(maxSpeedSq, v.magnitudeSquared());
					if(self) velocities.include(v);
				}
				if(p.isFinite())
					bounds.include(p);
			}
			if(maximumSpeed) *maximumSpeed = PxSqrt(maxSpeedSq);
			// Bound relative motion in the existing bounds pass. A rigid
			// translation of the whole sheet does not enlarge the self query.
			if(self) mCpuNp->view.selfRelativeSpeed = velocities.isEmpty() ? 0.f :
				PxMin(2.f * *maximumSpeed, velocities.getDimensions().magnitude());
			if(bounds.isValid())
				return bounds;
		}
	}
	const PxTriangleMeshGeometry& triGeom = static_cast<const PxTriangleMeshGeometry&>(mShapeSim.getCore().getGeometry());

	// PT: are you sure you want to go through the Px API here?
	return triGeom.triangleMesh->getLocalBounds();
}

#endif //PX_SUPPORT_DEFORMABLE_SURFACE
