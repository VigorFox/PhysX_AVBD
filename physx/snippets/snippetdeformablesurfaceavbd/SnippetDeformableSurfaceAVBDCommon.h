#pragma once
#include "PxPhysicsAPI.h"
#include "extensions/PxDeformableSurfaceExt.h"
#include <cstdlib>
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
#include "extensions/PxCudaHelpersExt.h"
#endif

namespace SurfaceAvbdSnippet
{
inline physx::PxU32 vertexId(physx::PxU32 x, physx::PxU32 y, physx::PxU32 height)
{
	return x * height + y;
}

inline physx::PxDeformableSurface* createHangingMembrane(physx::PxPhysics& physics,
	physx::PxScene& scene, physx::PxTriangleMesh*& retainedMesh,
	physx::PxDeformableSurfaceMaterial*& retainedMaterial, physx::PxU32 width = 17,
	physx::PxU32 height = 17, physx::PxReal elasticityDamping = 0.1f)
{
	physx::PxArray<physx::PxVec3> vertices;
	physx::PxArray<physx::PxU32> triangles;
	vertices.reserve(width * height);
	triangles.reserve((width - 1) * (height - 1) * 6);
	for(physx::PxU32 x = 0; x < width; ++x)
	{
		for(physx::PxU32 y = 0; y < height; ++y)
		{
			const physx::PxReal fx = physx::PxReal(x) / physx::PxReal(width - 1);
			const physx::PxReal fy = physx::PxReal(y) / physx::PxReal(height - 1);
			vertices.pushBack(physx::PxVec3(-3.0f + 6.0f * fx, 3.0f + 6.0f * fy, 0.0f));
		}
	}
	for(physx::PxU32 x = 1; x < width; ++x)
	{
		for(physx::PxU32 y = 1; y < height; ++y)
		{
			const physx::PxU32 a = vertexId(x - 1, y - 1, height);
			const physx::PxU32 b = vertexId(x, y - 1, height);
			const physx::PxU32 c = vertexId(x - 1, y, height);
			const physx::PxU32 d = vertexId(x, y, height);
			triangles.pushBack(a); triangles.pushBack(b); triangles.pushBack(c);
			triangles.pushBack(c); triangles.pushBack(b); triangles.pushBack(d);
		}
	}
	physx::PxTriangleMeshDesc desc;
	desc.points.count = vertices.size();
	desc.points.stride = sizeof(physx::PxVec3);
	desc.points.data = vertices.begin();
	desc.triangles.count = triangles.size() / 3;
	desc.triangles.stride = sizeof(physx::PxU32) * 3;
	desc.triangles.data = triangles.begin();
	retainedMesh = PxCreateTriangleMesh(physx::PxCookingParams(physics.getTolerancesScale()),
		desc, physics.getPhysicsInsertionCallback());
	if(!retainedMesh)
		return NULL;
	retainedMaterial = physics.createDeformableSurfaceMaterial(2.0e4f, 0.3f,
		0.2f, 0.04f, 0.0f, elasticityDamping, 0.0f);
	if(!retainedMaterial)
		return NULL;
	physx::PxDeformableSurfaceMaterial* materials[] = { retainedMaterial };
	physx::PxShape* shape = physics.createShape(physx::PxTriangleMeshGeometry(retainedMesh),
		materials, 1, true, physx::PxShapeFlag::eVISUALIZATION |
		physx::PxShapeFlag::eSCENE_QUERY_SHAPE | physx::PxShapeFlag::eSIMULATION_SHAPE);
	if(!shape)
		return NULL;
	physx::PxDeformableSurface* surface = physics.createDeformableSurface(
		physx::PxDeformableSurfaceBackend::eCPU_AVBD);
	if(!surface || !surface->attachShape(*shape))
	{
		PX_RELEASE(surface);
		shape->release();
		return NULL;
	}
	shape->release();
	physx::PxVec4* positions = surface->getPositionInvMassBufferH();
	physx::PxVec4* velocities = surface->getVelocityBufferH();
	physx::PxVec4* rest = surface->getRestPositionBufferH();
	if(!positions || !velocities || !rest)
	{
		surface->release();
		return NULL;
	}
	for(physx::PxU32 i = 0; i < vertices.size(); ++i)
	{
		const bool pinned = i == vertexId(0, height - 1, height) ||
			i == vertexId(width - 1, height - 1, height);
		positions[i] = physx::PxVec4(vertices[i], pinned ? 0.0f : 20.0f);
		velocities[i] = physx::PxVec4(0.0f);
		rest[i] = physx::PxVec4(vertices[i], 0.0f);
	}
	surface->setSolverIterationCounts(12, 1);
	physx::PxDeformableSurfaceDataFlags dirty(physx::PxDeformableSurfaceDataFlag::ePOSITION_INVMASS);
	dirty |= physx::PxDeformableSurfaceDataFlag::eVELOCITY;
	dirty |= physx::PxDeformableSurfaceDataFlag::eREST_POSITION;
	surface->markDirty(dirty);
	scene.addActor(*surface);
	return surface;
}

struct DrapeGrid
{
	physx::PxU32 width, height;
	physx::PxReal spacing;
};
static constexpr DrapeGrid kDrapeGrid = {50, 50, 0.1f};
static constexpr DrapeGrid kReferenceDrapeGrid = {25, 25, 0.2f};

inline physx::PxDeformableSurface* createDrapedSurface(physx::PxPhysics& physics,
	physx::PxScene& scene, physx::PxTriangleMesh*& retainedMesh,
	physx::PxDeformableSurfaceMaterial*& retainedMaterial, physx::PxReal bending = 0.2f,
	const DrapeGrid& grid = kDrapeGrid, const physx::PxVec3& origin = physx::PxVec3(0.0f),
	physx::PxReal friction = 0.08f)
{
	using namespace physx;
	const PxU32 width = grid.width;
	const PxU32 height = grid.height;
	const PxReal spacing = grid.spacing;
	PxArray<PxVec3> vertices;
	PxArray<PxU32> triangles;
	vertices.reserve(width * height);
	triangles.reserve(6 * (width - 1) * (height - 1));
	for(PxU32 z = 0; z < height; ++z)
		for(PxU32 x = 0; x < width; ++x)
			vertices.pushBack(origin + PxVec3(
				(PxReal(x) - 0.5f * PxReal(width - 1)) * spacing,
				4.2f,
				(PxReal(z) - 0.5f * PxReal(height - 1)) * spacing));
	for(PxU32 z = 0; z + 1 < height; ++z)
	{
		for(PxU32 x = 0; x + 1 < width; ++x)
		{
			const PxU32 v00 = z * width + x;
			const PxU32 v10 = v00 + 1;
			const PxU32 v01 = v00 + width;
			const PxU32 v11 = v01 + 1;
			if((x + z) & 1)
			{
				triangles.pushBack(v00); triangles.pushBack(v01); triangles.pushBack(v11);
				triangles.pushBack(v00); triangles.pushBack(v11); triangles.pushBack(v10);
			}
			else
			{
				triangles.pushBack(v00); triangles.pushBack(v01); triangles.pushBack(v10);
				triangles.pushBack(v01); triangles.pushBack(v11); triangles.pushBack(v10);
			}
		}
	}
	PxTriangleMeshDesc desc;
	desc.points.count = vertices.size();
	desc.points.stride = sizeof(PxVec3);
	desc.points.data = vertices.begin();
	desc.triangles.count = triangles.size() / 3;
	desc.triangles.stride = 3 * sizeof(PxU32);
	desc.triangles.data = triangles.begin();
	PxCookingParams cooking(physics.getTolerancesScale());
	cooking.buildGPUData = false;
	cooking.buildTriangleAdjacencies = true;
	retainedMesh = PxCreateTriangleMesh(cooking, desc,
		physics.getPhysicsInsertionCallback());
	if(!retainedMesh)
		return NULL;
	// The reference drape is authored with E*h in N/m. The public material
	// takes a 3D Young modulus in Pa; the membrane kernel integrates thickness.
	const PxReal arealYoungs = 2.0e4f;
	const PxReal thickness = 0.02f;
	retainedMaterial = physics.createDeformableSurfaceMaterial(
		arealYoungs / thickness, 0.3f, friction, thickness, bending);
	PxDeformableSurface* surface = physics.createDeformableSurface(
		PxDeformableSurfaceBackend::eCPU_AVBD);
	if(!retainedMaterial || !surface)
		return NULL;
	PxDeformableSurfaceMaterial* materials[] = { retainedMaterial };
	PxShape* shape = physics.createShape(PxTriangleMeshGeometry(retainedMesh),
		materials, 1, true, PxShapeFlag::eVISUALIZATION |
		PxShapeFlag::eSCENE_QUERY_SHAPE | PxShapeFlag::eSIMULATION_SHAPE);
	if(!shape)
		return NULL;
	shape->setContactOffset(0.04f);
	shape->setRestOffset(0.01f);
	const bool attached = surface->attachShape(*shape);
	shape->release();
	if(!attached)
		return NULL;
	PxVec4* positions = surface->getPositionInvMassBufferH();
	PxVec4* velocities = surface->getVelocityBufferH();
	PxVec4* rest = surface->getRestPositionBufferH();
	if(!positions || !velocities || !rest)
		return NULL;
	// Preserve the authored sheet mass of the original 625 one-kilogram samples.
	const PxReal inverseNodeMass = PxReal(vertices.size()) / 625.0f;
	for(PxU32 i = 0; i < vertices.size(); ++i)
	{
		positions[i] = PxVec4(vertices[i], inverseNodeMass);
		velocities[i] = PxVec4(0.0f);
		rest[i] = PxVec4(vertices[i], 0.0f);
	}
	surface->setLinearDamping(0.2f);
	surface->setSolverIterationCounts(12, 1);
	surface->setSleepThreshold(5.0e-4f);
	surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, false);
	surface->markDirty(PxDeformableSurfaceDataFlag::eALL);
	if(!scene.addActor(*surface))
		return NULL;
	return surface;
}

inline physx::PxDeformableSurface* createBendingProbe(physx::PxPhysics& physics,
	physx::PxScene& scene, physx::PxTriangleMesh*& retainedMesh,
	physx::PxDeformableSurfaceMaterial*& retainedMaterial)
{
	using namespace physx;
	const PxVec3 restVertices[4] =
	{
		PxVec3(0.0f, 0.0f, 0.0f), PxVec3(1.0f, 0.0f, 0.0f),
		PxVec3(0.0f, 0.0f, 1.0f), PxVec3(1.0f, 0.0f, 1.0f)
	};
	const PxU32 triangles[6] = {0, 2, 1, 2, 3, 1};
	PxTriangleMeshDesc desc;
	desc.points.count = 4; desc.points.stride = sizeof(PxVec3);
	desc.points.data = restVertices;
	desc.triangles.count = 2; desc.triangles.stride = 3 * sizeof(PxU32);
	desc.triangles.data = triangles;
	PxCookingParams cooking(physics.getTolerancesScale());
	cooking.buildGPUData = false;
	cooking.buildTriangleAdjacencies = true;
	retainedMesh = PxCreateTriangleMesh(cooking, desc,
		physics.getPhysicsInsertionCallback());
	retainedMaterial = physics.createDeformableSurfaceMaterial(
		2.0e4f, 0.3f, 0.0f, 0.02f, 10.0f);
	PxDeformableSurface* surface = physics.createDeformableSurface(
		PxDeformableSurfaceBackend::eCPU_AVBD);
	if(!retainedMesh || !retainedMaterial || !surface) return NULL;
	PxDeformableSurfaceMaterial* materials[] = {retainedMaterial};
	PxShape* shape = physics.createShape(PxTriangleMeshGeometry(retainedMesh),
		materials, 1, true, PxShapeFlag::eSIMULATION_SHAPE |
		PxShapeFlag::eSCENE_QUERY_SHAPE);
	const bool attached = shape && surface->attachShape(*shape);
	PX_RELEASE(shape);
	if(!attached) { surface->release(); return NULL; }
	PxVec4* positions = surface->getPositionInvMassBufferH();
	PxVec4* velocities = surface->getVelocityBufferH();
	PxVec4* rest = surface->getRestPositionBufferH();
	if(!positions || !velocities || !rest) { surface->release(); return NULL; }
	for(PxU32 i = 0; i < 4; ++i)
	{
		const PxVec3 initial = i == 3 ?
			PxVec3(0.5f, PxSqrt(0.5f), 0.5f) : restVertices[i];
		positions[i] = PxVec4(initial, i == 3 ? 1.0f : 0.0f);
		velocities[i] = PxVec4(0.0f);
		rest[i] = PxVec4(restVertices[i], 0.0f);
	}
	surface->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
	surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, true);
	surface->setLinearDamping(2.0f);
	surface->setSolverIterationCounts(16, 1);
	surface->setSleepThreshold(1.0e-8f);
	surface->markDirty(PxDeformableSurfaceDataFlag::eALL);
	if(!scene.addActor(*surface)) { surface->release(); return NULL; }
	return surface;
}

inline void resetDrapedSurface(physx::PxDeformableSurface& surface,
	const physx::PxTriangleMesh& mesh)
{
	using namespace physx;
	PxVec4* positions = surface.getPositionInvMassBufferH();
	PxVec4* velocities = surface.getVelocityBufferH();
	PxVec4* rest = surface.getRestPositionBufferH();
	const PxVec3* vertices = mesh.getVertices();
	if(!positions || !velocities || !rest || !vertices)
		return;
	for(PxU32 i = 0; i < mesh.getNbVertices(); ++i)
	{
		positions[i] = PxVec4(vertices[i], 1.0f);
		velocities[i] = PxVec4(0.0f);
		rest[i] = PxVec4(vertices[i], 0.0f);
	}
	surface.markDirty(PxDeformableSurfaceDataFlag::eALL);
	surface.setWakeCounter(0.4f);
}

inline physx::PxTransform rotatingSphereSurfaceTransform(physx::PxReal size = 15.0f)
{
	return physx::PxTransform(physx::PxVec3(-0.5f * size, 10.0f, -0.5f * size));
}

inline physx::PxTransform rotatingSphereInitialPose()
{
	return physx::PxTransform(physx::PxVec3(0.0f, 5.0f, 0.0f),
		physx::PxQuat(physx::PxIdentity));
}

inline physx::PxRigidDynamic* createRotatingSphereObstacle(physx::PxPhysics& physics,
	physx::PxScene& scene, physx::PxMaterial& material)
{
	using namespace physx;
	PxShape* shape = physics.createShape(PxSphereGeometry(3.0f), material);
	if(!shape)
		return NULL;
	PxRigidDynamic* sphere = physics.createRigidDynamic(rotatingSphereInitialPose());
	if(!sphere || !sphere->attachShape(*shape))
	{
		PX_RELEASE(sphere);
		shape->release();
		return NULL;
	}
	shape->release();
	sphere->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
	if(!scene.addActor(*sphere))
	{
		sphere->release();
		return NULL;
	}
	return sphere;
}

inline void updateRotatingSphereTarget(physx::PxRigidDynamic& sphere, physx::PxReal simTime)
{
	using namespace physx;
	const PxReal speed = 2.0f;
	const PxTransform pose = sphere.getGlobalPose();
	sphere.setKinematicTarget(PxTransform(pose.p,
		PxQuat(PxCos(simTime * speed), PxVec3(0.0f, 1.0f, 0.0f))));
}

struct RotatingSheetMaterial
{
	physx::PxReal youngs;
	physx::PxReal bending;
	bool selfCollision;
};

// Both AVBD builds take the SDK 5.9 rotating sheet's authored inputs.
static constexpr RotatingSheetMaterial kOfficialSheet = {1.e10f, 1.e-5f, true};

// On CPU the observer borrows the published arrays. CUDA uses a pinned
// mirror only for initial upload, rendering and headless measurements.
struct SurfaceBuffers
{
	physx::PxVec4* positions = NULL;
	physx::PxVec4* velocities = NULL;
	physx::PxVec4* rest = NULL;
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	physx::PxCudaContextManager* cuda = NULL;
	physx::PxU32 count = 0;
#endif

	bool configure(physx::PxFoundation& foundation, physx::PxSceneDesc& desc)
	{
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
		using namespace physx;
		cuda = PxCreateCudaContextManager(foundation, PxCudaContextManagerDesc(), PxGetProfilerCallback());
		if(!cuda || !cuda->contextIsValid())
			return false;
		desc.cudaContextManager = cuda;
		desc.flags |= PxSceneFlag::eENABLE_GPU_DYNAMICS | PxSceneFlag::eENABLE_PCM;
		desc.broadPhaseType = PxBroadPhaseType::eGPU;
#else
		PX_UNUSED(foundation);
		PX_UNUSED(desc);
#endif
		return true;
	}

	bool bind(physx::PxDeformableSurface& surface, physx::PxU32 size)
	{
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
		if(cuda)
		{
			if(surface.getDeformableSurfaceBackend() != physx::PxDeformableSurfaceBackend::eGPU)
				return false;
			count = size;
			positions = PX_EXT_PINNED_MEMORY_ALLOC(physx::PxVec4, *cuda, 3ull * size);
			if(!positions) return false;
			velocities = positions + size;
			rest = velocities + size;
			return true;
		}
#else
		PX_UNUSED(size);
#endif
		positions = surface.getPositionInvMassBufferH();
		velocities = surface.getVelocityBufferH();
		rest = surface.getRestPositionBufferH();
		return positions && velocities && rest;
	}

	bool read(physx::PxDeformableSurface& surface, bool includeVelocity)
	{
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
		if(cuda)
		{
			physx::PxScopedCudaLock lock(*cuda);
			physx::PxCudaContext* context = cuda->getCudaContext();
			const size_t bytes = sizeof(physx::PxVec4) * count;
			return context->memcpyDtoH(positions, reinterpret_cast<CUdeviceptr>(surface.getPositionInvMassBufferD()), bytes) == 0 &&
				(!includeVelocity || context->memcpyDtoH(velocities, reinterpret_cast<CUdeviceptr>(surface.getVelocityBufferD()), bytes) == 0);
		}
#endif
		PX_UNUSED(includeVelocity);
		positions = surface.getPositionInvMassBufferH();
		velocities = surface.getVelocityBufferH();
		return positions && velocities;
	}

	void release()
	{
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
		if(cuda)
		{
			PX_EXT_PINNED_MEMORY_FREE(*cuda, positions);
			PX_RELEASE(cuda);
		}
#endif
		positions = velocities = rest = NULL;
	}
};

inline physx::PxDeformableSurface* createRotatingSphereSurface(physx::PxPhysics& physics,
	physx::PxScene& scene, physx::PxTriangleMesh*& retainedMesh,
	physx::PxDeformableSurfaceMaterial*& retainedMaterial,
	SurfaceBuffers& buffers,
	const RotatingSheetMaterial& material = kOfficialSheet,
	physx::PxU32 numX = 200, physx::PxU32 numZ = 200, physx::PxReal size = 15.0f)
{
	using namespace physx;
	if(numX < 2 || numZ < 2)
		return NULL;
	PxArray<PxVec3> vertices;
	PxArray<PxU32> triangles;
	vertices.reserve(numX * numZ);
	triangles.reserve(3 * 2 * (numX - 1) * (numZ - 1));
	const PxReal scalingX = size / PxReal(numX - 1);
	const PxReal scalingZ = size / PxReal(numZ - 1);
	for(PxU32 i = 0; i < numX; ++i)
		for(PxU32 j = 0; j < numZ; ++j)
			vertices.pushBack(PxVec3(i * scalingX, 0.0f, j * scalingZ));
	for(PxU32 i = 1; i < numX; ++i)
	{
		for(PxU32 j = 1; j < numZ; ++j)
		{
			triangles.pushBack(vertexId(i - 1, j - 1, numZ));
			triangles.pushBack(vertexId(i, j - 1, numZ));
			triangles.pushBack(vertexId(i - 1, j, numZ));

			triangles.pushBack(vertexId(i - 1, j, numZ));
			triangles.pushBack(vertexId(i, j - 1, numZ));
			triangles.pushBack(vertexId(i, j, numZ));
		}
	}
	PxTriangleMeshDesc desc;
	desc.points.count = vertices.size();
	desc.points.stride = sizeof(PxVec3);
	desc.points.data = vertices.begin();
	desc.triangles.count = triangles.size() / 3;
	desc.triangles.stride = sizeof(PxU32) * 3;
	desc.triangles.data = triangles.begin();
	PxCookingParams cooking(physics.getTolerancesScale());
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	cooking.meshWeldTolerance = 0.001f;
	cooking.meshPreprocessParams = PxMeshPreprocessingFlag::eWELD_VERTICES;
	cooking.meshPreprocessParams |= PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
	cooking.midphaseDesc = PxMeshMidPhase::eBVH34;
	cooking.buildGPUData = true;
	cooking.buildTriangleAdjacencies = false;
#else
	cooking.buildGPUData = false;
	cooking.buildTriangleAdjacencies = true;
#endif
	retainedMesh = PxCreateTriangleMesh(cooking, desc, physics.getPhysicsInsertionCallback());
	if(!retainedMesh || retainedMesh->getNbVertices() != vertices.size())
	{
		PX_RELEASE(retainedMesh);
		return NULL;
	}
	const PxReal thickness = 0.01f;
	retainedMaterial = physics.createDeformableSurfaceMaterial(
		material.youngs, 0.3f, 0.5f, thickness, material.bending);
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	PxDeformableSurface* surface = physics.createDeformableSurface(*buffers.cuda);
#else
	PxDeformableSurface* surface = physics.createDeformableSurface(
		PxDeformableSurfaceBackend::eCPU_AVBD);
#endif
	if(!retainedMaterial || !surface)
	{
		PX_RELEASE(surface);
		return NULL;
	}
	PxDeformableSurfaceMaterial* materials[] = { retainedMaterial };
	PxShape* shape = physics.createShape(PxTriangleMeshGeometry(retainedMesh),
		materials, 1, true, PxShapeFlag::eVISUALIZATION |
		PxShapeFlag::eSCENE_QUERY_SHAPE | PxShapeFlag::eSIMULATION_SHAPE);
	if(!shape)
	{
		surface->release();
		return NULL;
	}
	shape->setContactOffset(2.0f * thickness);
	shape->setRestOffset(thickness);
	const bool attached = surface->attachShape(*shape);
	shape->release();
	if(!attached)
	{
		surface->release();
		return NULL;
	}
	const PxVec3* cookedVerts = retainedMesh->getVertices();
	if(!cookedVerts || !buffers.bind(*surface, vertices.size()))
	{
		surface->release();
		return NULL;
	}
	const PxTransform transform = rotatingSphereSurfaceTransform(size);
	for(PxU32 i = 0; i < vertices.size(); ++i)
	{
		buffers.positions[i] = PxVec4(transform.transform(cookedVerts[i]), 1.0f);
		buffers.velocities[i] = PxVec4(0.0f);
		buffers.rest[i] = PxVec4(cookedVerts[i], 0.0f);
	}
	PxDeformableSurfaceExt::distributeDensityToVertices(*surface, 500.0f, thickness, buffers.positions);
	surface->setSelfCollisionFilterDistance(thickness * 2.5f);
	// The CUDA scene reads the actor budget. The launch parser validates the override.
	const char* budget = std::getenv("PHYSX_AVBD_LOCAL_ITERATIONS");
	const int parsedBudget = budget ? std::atoi(budget) : 4;
	surface->setSolverIterationCounts(parsedBudget > 0 ? physx::PxU32(parsedBudget) : 4u, 1);
	surface->setLinearDamping(0.0f);
	surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION, !material.selfCollision);
	surface->setMaxLinearVelocity(1000.0f);
	surface->setNbCollisionPairUpdatesPerTimestep(1);
	surface->setNbCollisionSubsteps(1);
#if !defined(SNIPPET_AVBD_NATIVE_CUDA)
	surface->markDirty(PxDeformableSurfaceDataFlag::eALL);
#endif
	if(!scene.addActor(*surface))
	{
		surface->release();
		return NULL;
	}
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	PxDeformableSurfaceExt::copyToDevice(*surface, PxDeformableSurfaceDataFlag::eALL,
		vertices.size(), buffers.positions, buffers.velocities, buffers.rest);
#endif
	return surface;
}
}
