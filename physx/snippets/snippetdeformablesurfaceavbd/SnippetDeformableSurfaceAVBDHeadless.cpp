#include "SnippetDeformableSurfaceAVBDHeadless.h"
#include "../snippetjointsoftbody/SnippetJointSoftBodyPvd.h"
#include "SnippetDeformableSurfaceAVBDCommon.h"
#include "../snippetcommon/SnippetHeadless.h"
#include "GuIntersectionTriangleBox.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

using namespace physx;
namespace
{
static const PxU32 kWidth = 9, kHeight = 9;

struct SurfaceStrain
{
	PxReal edge, principal, area;
	SurfaceStrain() : edge(0.0f), principal(0.0f), area(0.0f) {}
};

// Observe the cooked triangles in every direction, including shear. A final
// sample of only one grid axis misses transient and diagonal over-stretch.
SurfaceStrain measureStrain(const PxTriangleMesh& mesh, const PxVec4* rest,
	const PxVec4* p)
{
	SurfaceStrain result;
	double restArea = 0.0, area = 0.0;
	const bool small = mesh.getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
	const PxU16* ids16 = static_cast<const PxU16*>(mesh.getTriangles());
	const PxU32* ids32 = static_cast<const PxU32*>(mesh.getTriangles());
	for(PxU32 t = 0; t < mesh.getNbTriangles(); ++t)
	{
		PxU32 ids[3];
		for(PxU32 k = 0; k < 3; ++k) ids[k] = small ? ids16[3*t+k] : ids32[3*t+k];
		const PxVec3 r0 = rest[ids[1]].getXYZ() - rest[ids[0]].getXYZ();
		const PxVec3 r1 = rest[ids[2]].getXYZ() - rest[ids[0]].getXYZ();
		const PxVec3 e0 = p[ids[1]].getXYZ() - p[ids[0]].getXYZ();
		const PxVec3 e1 = p[ids[2]].getXYZ() - p[ids[0]].getXYZ();
		const PxReal a = r0.magnitude(), twiceArea = r0.cross(r1).magnitude();
		if(a <= 0.0f || twiceArea <= 0.0f) continue;
		const PxVec3 f0 = e0 / a;
		const PxVec3 f1 = (e1 - f0 * (r0.dot(r1) / a)) * (a / twiceArea);
		const double c00 = f0.dot(f0), c01 = f0.dot(f1), c11 = f1.dot(f1);
		const double discriminant = (c00-c11)*(c00-c11) + 4.0*c01*c01;
		result.principal = PxMax(result.principal,
			PxReal(std::sqrt(0.5*(c00+c11+std::sqrt(discriminant)))));
		for(PxU32 k = 0; k < 3; ++k)
		{
			const PxU32 i = ids[k], j = ids[(k+1)%3];
			result.edge = PxMax(result.edge, (p[j].getXYZ()-p[i].getXYZ()).magnitude() /
				(rest[j].getXYZ()-rest[i].getXYZ()).magnitude());
		}
		restArea += twiceArea;
		area += e0.cross(e1).magnitude();
	}
	result.area = restArea > 0.0 ? PxReal(area/restArea) : 0.0f;
	return result;
}

void writeTrajectory(FILE* file, PxU32 frame, const PxTriangleMesh& mesh, const PxVec4* p)
{
	if(!file) return;
	for(PxU32 i = 0; i < mesh.getNbVertices(); ++i)
		std::fprintf(file, "%u,%u,%.9g,%.9g,%.9g\n", frame, i,
			double(p[i].x), double(p[i].y), double(p[i].z));
}

// Track the same material points across reversals, including points that leave the sphere.
struct RotatingSheetMarkers
{
	struct RingVertex { PxU32 id; double x, z; };
	PxVec3 origin;
	std::vector<RingVertex> ring;
	std::vector<PxU32> rim;

	void init(const PxVec4* p, PxU32 count, const PxVec3& sphereCenter)
	{
		origin = sphereCenter;
		PxBounds3 bounds = PxBounds3::empty();
		for(PxU32 i = 0; i < count; ++i) bounds.include(p[i].getXYZ());
		for(PxU32 i = 0; i < count; ++i)
		{
			if(p[i].x == bounds.minimum.x || p[i].x == bounds.maximum.x ||
				p[i].z == bounds.minimum.z || p[i].z == bounds.maximum.z)
				rim.push_back(i);
			const double x = p[i].x - origin.x, z = p[i].z - origin.z;
			const double r2 = x*x + z*z;
			if(r2 > 1.0 && r2 < 6.25) ring.push_back({i, x/std::sqrt(r2), z/std::sqrt(r2)});
		}
	}

	void report(PxU32 frame, PxReal dt, const PxVec4* p, PxReal areaRatio) const
	{
		double sumY = 0.0, sine = 0.0, cosine = 0.0;
		for(PxU32 i : rim) sumY += p[i].y;
		PxU32 valid = 0;
		for(const RingVertex& v : ring)
		{
			const double x = p[v.id].x - origin.x, z = p[v.id].z - origin.z;
			const double radius = std::hypot(x, z);
			if(radius == 0.0) continue;
			sine += (v.z*x - v.x*z)/radius;
			cosine += (v.x*x + v.z*z)/radius;
			++valid;
		}
		std::printf("[ROTATING_SPHERE_TRAJECTORY] frame=%u time=%.6f rimNodes=%u rimY=%.8g "
			"ringNodes=%u signedRingRad=%.8g ringCoherence=%.8g areaRatio=%.8g\n",
			frame, double(frame)*dt, unsigned(rim.size()), sumY / double(rim.size()), valid,
			std::atan2(sine, cosine), valid ? std::hypot(sine, cosine)/valid : 0.0, double(areaRatio));
	}
};

PxVec3 closestPointOnTriangle(const PxVec3& p, const PxVec3& a, const PxVec3& b, const PxVec3& c)
{
	const PxVec3 ab = b - a, ac = c - a, ap = p - a;
	const PxReal d1 = ab.dot(ap), d2 = ac.dot(ap);
	if(d1 <= 0.0f && d2 <= 0.0f) return a;
	const PxVec3 bp = p - b;
	const PxReal d3 = ab.dot(bp), d4 = ac.dot(bp);
	if(d3 >= 0.0f && d4 <= d3) return b;
	const PxReal vc = d1 * d4 - d3 * d2;
	if(vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / (d1 - d3));
	const PxVec3 cp = p - c;
	const PxReal d5 = ab.dot(cp), d6 = ac.dot(cp);
	if(d6 >= 0.0f && d5 <= d6) return c;
	const PxReal vb = d5 * d2 - d1 * d6;
	if(vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / (d2 - d6));
	const PxReal va = d3 * d6 - d5 * d4;
	if(va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
		return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
	const PxReal denom = 1.0f / (va + vb + vc);
	return a + ab * (vb * denom) + ac * (vc * denom);
}

// K + gravitational potential is a lower bound on mechanical energy here:
// the drape starts flat and at rest, with zero nonnegative elastic energy.
// Thus exceeding its initial value witnesses energy creation independently
// of the production membrane/contact formulas.
double kineticGravityEnergy(const PxVec4* p, const PxVec4* v, PxU32 count)
{
	double energy = 0.0;
	for(PxU32 i = 0; i < count; ++i)
		if(p[i].w > 0.0f)
			energy += (0.5 * double(v[i].getXYZ().magnitudeSquared()) + 9.81 * double(p[i].y)) / double(p[i].w);
	return energy;
}

bool isRotatingSheetCase(const char* name)
{
	return Snippets::equalsIgnoreCase(name, "rotating-sphere") ||
		Snippets::equalsIgnoreCase(name, "rotating-sphere-reference") ||
		Snippets::equalsIgnoreCase(name, "rotating-sphere-coexist");
}

struct Fixture
{
	SurfaceAvbdSnippet::SurfaceBuffers buffers;
	JointSoftBodySnippet::PvdVisualization pvd;
	Snippets::TrackingErrorCallback errors;
	PxDefaultAllocator allocator;
	PxFoundation* foundation;
	PxPhysics* physics;
	PxDefaultCpuDispatcher* dispatcher;
	PxScene* scene;
	PxDeformableSurface* surface;
	PxTriangleMesh* mesh;
	PxDeformableSurfaceMaterial* material;
	PxMaterial* rigidMaterial;
	PxRigidDynamic* sphere;
	PxU32 width;
	PxU32 height;
	bool extensions;
	Fixture() : foundation(NULL), physics(NULL), dispatcher(NULL), scene(NULL),
		surface(NULL), mesh(NULL), material(NULL), rigidMaterial(NULL), sphere(NULL),
		width(kWidth), height(kHeight), extensions(false) {}
	~Fixture()
	{
		sphere = NULL;
		PX_RELEASE(surface);
		PX_RELEASE(mesh);
		PX_RELEASE(scene);
		PX_RELEASE(material);
		PX_RELEASE(rigidMaterial);
		PX_RELEASE(dispatcher);
		if(extensions) PxCloseExtensions();
		PX_RELEASE(physics);
		buffers.release();
		pvd.release();
		PX_RELEASE(foundation);
	}
	bool init(const Snippets::HeadlessOptions& options, const char* caseName,
		const SurfaceAvbdSnippet::DrapeGrid& grid, PxReal membraneDamping)
	{
		foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
		if(!foundation || !pvd.init(*foundation, false)) return false;
		physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), true, pvd.get());
		if(!physics) return false;
		extensions = PxInitExtensions(*physics, pvd.get());
		dispatcher = PxDefaultCpuDispatcherCreate(options.dispatcherThreads);
		PxSceneDesc desc(physics->getTolerancesScale());
		desc.gravity = PxVec3(0.0f, -9.81f, 0.0f);
		desc.solverType = options.solverType;
		desc.cpuDispatcher = dispatcher;
		desc.filterShader = PxDefaultSimulationFilterShader;
		if(isRotatingSheetCase(caseName) && !buffers.configure(*foundation, desc)) return false;
		scene = physics->createScene(desc);
		if(!scene) return false;
		pvd.configureScene(*scene);
		const bool groundCase = Snippets::equalsIgnoreCase(caseName, "ground");
		const bool boxCase = Snippets::equalsIgnoreCase(caseName, "static-box");
		const bool rotatingSphereCase = isRotatingSheetCase(caseName);
		const bool freeFallFlat = Snippets::equalsIgnoreCase(caseName, "free-fall-flat");
		const bool freeFlight = Snippets::equalsIgnoreCase(caseName, "free-flight");
		const bool bendingCase = Snippets::equalsIgnoreCase(caseName, "bending");
		if(groundCase || boxCase)
		{
			rigidMaterial = physics->createMaterial(0.7f, 0.6f, 0.0f);
			if(!rigidMaterial) return false;
			PxRigidStatic* ground = PxCreatePlane(*physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f),
				*rigidMaterial);
			if(!ground || !scene->addActor(*ground)) return false;
			if(boxCase)
			{
				PxRigidStatic* obstacle = PxCreateStatic(*physics,
					PxTransform(PxVec3(0.0f, 1.0f, 0.0f)),
					PxBoxGeometry(1.15f, 1.0f, 1.15f), *rigidMaterial);
				if(!obstacle || !scene->addActor(*obstacle)) return false;
			}
			width = grid.width; height = grid.height;
			surface = SurfaceAvbdSnippet::createDrapedSurface(*physics, *scene,
				mesh, material, 0.2f, grid);
		}
		else if(rotatingSphereCase)
		{
			rigidMaterial = physics->createMaterial(0.5f, 0.5f, 0.0f);
			if(!rigidMaterial) return false;
			PxRigidStatic* ground = PxCreatePlane(*physics, PxPlane(0.0f, 1.0f, 0.0f, 0.0f),
				*rigidMaterial);
			if(!ground || !scene->addActor(*ground)) return false;
			sphere = SurfaceAvbdSnippet::createRotatingSphereObstacle(
				*physics, *scene, *rigidMaterial);
			if(!sphere) return false;
			width = 200; height = 200;
			const auto& sheet = SurfaceAvbdSnippet::kOfficialSheet;
			surface = SurfaceAvbdSnippet::createRotatingSphereSurface(
				*physics, *scene, mesh, material, buffers, sheet, width, height);
			std::printf("[ROTATING_SPHERE_MATERIAL] youngs=%.9g bending=%.9g selfCollision=%u\n",
				double(sheet.youngs), double(sheet.bending), unsigned(sheet.selfCollision));
		}
		else if(freeFallFlat || freeFlight)
		{
			width = grid.width; height = grid.height;
			surface = SurfaceAvbdSnippet::createDrapedSurface(*physics, *scene,
				mesh, material,freeFlight?2.e4f*.02f*.02f/12:0.0f, grid);
            if(freeFlight && surface)
            {
                scene->setGravity(PxVec3(0));surface->setLinearDamping(0);
                for(PxU32 i=0;i<width*height;++i)surface->getVelocityBufferH()[i]=PxVec4(.5f,-.25f,.2f,0);
                surface->markDirty(PxDeformableSurfaceDataFlag::eVELOCITY);
            }
		}
		else if(bendingCase)
		{
			width = height = 2;
			surface = SurfaceAvbdSnippet::createBendingProbe(*physics, *scene,
				mesh, material);
		}
		else
		{
			// Keep the original damped inputs available as separate rejection probes.
			surface = SurfaceAvbdSnippet::createHangingMembrane(*physics, *scene,
				mesh, material, kWidth, kHeight, membraneDamping);
			if(material)
				std::printf("[AVBD_MEMBRANE] elasticityDamping=%.9g\n", double(material->getElasticityDamping()));
		}
        // These are isolated material probes. Contact scenes keep their
        // authored collision flags and must pass the complete NP path.
        if(surface && !groundCase && !boxCase && !rotatingSphereCase)
            surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
		return extensions && surface && !errors.getFatalCount() &&
			(rotatingSphereCase || buffers.bind(*surface, mesh->getNbVertices()));
	}
};

bool supported(const char* name)
{
	return Snippets::equalsIgnoreCase(name, "stretch") ||
        Snippets::equalsIgnoreCase(name, "membrane") ||
		Snippets::equalsIgnoreCase(name, "free-fall-flat") ||
		Snippets::equalsIgnoreCase(name, "free-flight") ||
		Snippets::equalsIgnoreCase(name, "bending") ||
		Snippets::equalsIgnoreCase(name, "buffer-mutation") ||
		Snippets::equalsIgnoreCase(name, "ground") ||
		Snippets::equalsIgnoreCase(name, "static-box") ||
		isRotatingSheetCase(name);
}

const char* unsupportedReason(const char* name)
{
	if(Snippets::equalsIgnoreCase(name, "dynamic-box")) return "cpu_surface_dynamic_rigid_contact_not_implemented";
	if(Snippets::equalsIgnoreCase(name, "world-pin")) return "cpu_surface_attachment_not_implemented";
	if(Snippets::equalsIgnoreCase(name, "sleep-wake")) return "cpu_surface_sleep_not_implemented";
	if(Snippets::equalsIgnoreCase(name, "self-collision")) return "surface_self_collision_not_implemented";
	if(Snippets::equalsIgnoreCase(name, "soft-soft") || Snippets::equalsIgnoreCase(name, "surface-volume")) return "soft_soft_not_implemented";
	if(Snippets::equalsIgnoreCase(name, "skinning")) return "surface_skinning_not_implemented";
	return NULL;
}

bool segmentIntersectsBoxCore(const PxVec3& p0, const PxVec3& p1)
{
	// This is a geometric non-penetration witness, not a contact activation
	// tolerance.  Erode the rendered obstacle by one millimetre so touching a
	// face is accepted while a cloth edge through the box core is not.
	const PxVec3 center(0.0f, 1.0f, 0.0f);
	const PxVec3 halfExtent(1.149f, 0.999f, 1.149f);
	const PxVec3 local0 = p0 - center;
	const PxVec3 direction = p1 - p0;
	PxReal t0 = 0.0f, t1 = 1.0f;
	for(PxU32 axis = 0; axis < 3; ++axis)
	{
		if(PxAbs(direction[axis]) <= 1.0e-9f)
		{
			if(PxAbs(local0[axis]) >= halfExtent[axis])
				return false;
			continue;
		}
		PxReal enter = (-halfExtent[axis] - local0[axis]) / direction[axis];
		PxReal exit = (halfExtent[axis] - local0[axis]) / direction[axis];
		if(enter > exit) PxSwap(enter, exit);
		t0 = PxMax(t0, enter);
		t1 = PxMin(t1, exit);
		if(t0 > t1) return false;
	}
	return t1 >= 0.0f && t0 <= 1.0f;
}

PxU32 countBoxCoreEdgeIntersections(const PxTriangleMesh& mesh,
	const PxVec4* positions, bool& finite)
{
	finite = positions != NULL;
	if(!finite) return 0;
	const PxU32 vertexCount = mesh.getNbVertices();
	for(PxU32 i = 0; i < vertexCount; ++i)
		if(!positions[i].isFinite()) { finite = false; return 0; }
	const bool indices16 = mesh.getTriangleMeshFlags().isSet(
		PxTriangleMeshFlag::e16_BIT_INDICES);
	const PxU16* triangles16 = static_cast<const PxU16*>(mesh.getTriangles());
	const PxU32* triangles32 = static_cast<const PxU32*>(mesh.getTriangles());
	PxU32 hits = 0;
	for(PxU32 triangle = 0; triangle < mesh.getNbTriangles(); ++triangle)
	{
		PxU32 ids[3];
		for(PxU32 corner = 0; corner < 3; ++corner)
			ids[corner] = indices16 ? PxU32(triangles16[3 * triangle + corner]) :
				triangles32[3 * triangle + corner];
		for(PxU32 edge = 0; edge < 3; ++edge)
		{
			const PxU32 a = ids[edge], b = ids[(edge + 1) % 3];
			if(a >= vertexCount || b >= vertexCount)
			{
				finite = false;
				return hits;
			}
			if(segmentIntersectsBoxCore(positions[a].getXYZ(), positions[b].getXYZ()))
				++hits;
		}
	}
	return hits;
}

PxU32 countBoxCoreTriangleIntersections(const PxTriangleMesh& mesh,
	const PxVec4* positions, bool& finite)
{
	finite = positions != NULL;
	if(!finite) return 0;
	const PxU32 vertexCount = mesh.getNbVertices();
	const bool indices16 = mesh.getTriangleMeshFlags().isSet(
		PxTriangleMeshFlag::e16_BIT_INDICES);
	const PxU16* triangles16 = static_cast<const PxU16*>(mesh.getTriangles());
	const PxU32* triangles32 = static_cast<const PxU32*>(mesh.getTriangles());
	PxU32 hits = 0;
	for(PxU32 triangle = 0; triangle < mesh.getNbTriangles(); ++triangle)
	{
		PxU32 ids[3];
		for(PxU32 corner = 0; corner < 3; ++corner)
		{
			ids[corner] = indices16 ? PxU32(triangles16[3 * triangle + corner]) :
				triangles32[3 * triangle + corner];
			if(ids[corner] >= vertexCount || !positions[ids[corner]].isFinite())
			{ finite = false; return hits; }
		}
		if(Gu::intersectTriangleBox_Unsafe(PxVec3(0.0f, 1.0f, 0.0f),
			PxVec3(1.149f, 0.999f, 1.149f), positions[ids[0]].getXYZ(),
			positions[ids[1]].getXYZ(), positions[ids[2]].getXYZ()))
			++hits;
	}
	return hits;
}

// Each replica owns its public objects. All four sheets share one scene step,
// dispatcher and ground plane. Sample quality only after fetchResults.
struct DrapeReplica
{
	PxDeformableSurface* surface = NULL;
	PxTriangleMesh* mesh = NULL;
	PxDeformableSurfaceMaterial* material = NULL;
	PxRigidStatic* obstacle = NULL;
	PxVec3 origin = PxVec3(0.0f);
	std::vector<PxVec4> local;
	double initialEnergy = 0.0, peakEnergy = 0.0;
	PxReal peakStretch = 0.0f, finalStretch = 0.0f, centerY = 0.0f, minY = PX_MAX_F32;
	PxU32 coreHits = 0;
	bool finite = true;

	~DrapeReplica()
	{
		PX_RELEASE(surface);
		PX_RELEASE(mesh);
		PX_RELEASE(material);
		PX_RELEASE(obstacle);
	}

	bool init(Fixture& fixture, const SurfaceAvbdSnippet::DrapeGrid& grid, const PxVec3& offset)
	{
		origin = offset;
		obstacle = PxCreateStatic(*fixture.physics, PxTransform(origin + PxVec3(0,1,0)),
			PxBoxGeometry(1.15f, 1.0f, 1.15f), *fixture.rigidMaterial);
		if(!obstacle || !fixture.scene->addActor(*obstacle)) return false;
		surface = SurfaceAvbdSnippet::createDrapedSurface(*fixture.physics, *fixture.scene,
			mesh, material, 0.2f, grid, origin);
		if(!surface) return false;
		local.resize(mesh->getNbVertices());
		initialEnergy = kineticGravityEnergy(surface->getPositionInvMassBufferH(), surface->getVelocityBufferH(), mesh->getNbVertices());
		return true;
	}

	void sample(PxU32 center)
	{
		const PxVec4* p = surface->getPositionInvMassBufferH();
		const PxVec4* v = surface->getVelocityBufferH();
		for(PxU32 i = 0; i < mesh->getNbVertices(); ++i)
		{
			finite &= p[i].isFinite() && v[i].isFinite();
			local[i] = PxVec4(p[i].getXYZ() - origin, p[i].w);
			minY = PxMin(minY, p[i].y);
		}
		if(!finite) return;
		centerY = p[center].y;
		finalStretch = measureStrain(*mesh, surface->getRestPositionBufferH(), p).principal;
		peakStretch = PxMax(peakStretch, finalStretch);
		peakEnergy = PxMax(peakEnergy, kineticGravityEnergy(surface->getPositionInvMassBufferH(), surface->getVelocityBufferH(), mesh->getNbVertices()));
		bool valid = false;
		coreHits += countBoxCoreTriangleIntersections(*mesh, local.data(), valid);
		finite &= valid;
	}

	bool passed() const
	{
		return finite && !coreHits && centerY > 1.90f && centerY < 2.10f && minY > -0.03f &&
			peakStretch < 1.6f && finalStretch < 1.3f && peakEnergy <= 1.05 * initialEnergy;
	}
};
}

bool snippetDeformableSurfaceAvbdHeadlessShouldRun(int argc, const char* const* argv)
{
	if(Snippets::isEnabledEnvironmentValue(std::getenv("PHYSX_SNIPPET_HEADLESS"))) return true;
	for(int i = 1; i < argc; ++i)
		if(argv[i] && (!std::strcmp(argv[i], "--headless") || !std::strncmp(argv[i], "--case=", 7)))
			return true;
	return false;
}

int snippetDeformableSurfaceAvbdHeadlessMain(int argc, const char* const* argv)
{
	Snippets::HeadlessOptions defaults;
	defaults.headless = true;
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	defaults.caseName = "rotating-sphere";
#else
	defaults.caseName = "static-box";
#endif
	defaults.solverType = PxSolverType::eAVBD;
	defaults.frames = 360;
	defaults.dispatcherThreads = 4;
	Snippets::HeadlessOptions options;
	std::string error;
	if(!Snippets::parseCommonHeadlessOptions(argc, argv, defaults, options, error))
		return Snippets::eHEADLESS_CONFIG_ERROR;
	for(int i = 1; i < argc; ++i)
		if(!Snippets::isCommonHeadlessOption(argv[i])) return Snippets::eHEADLESS_CONFIG_ERROR;
	const char* sceneCase = options.caseName.c_str();
	const bool dampedStretch = Snippets::equalsIgnoreCase(sceneCase, "stretch-damped");
	const bool dampedMutation = Snippets::equalsIgnoreCase(sceneCase, "buffer-mutation-damped");
	if(dampedStretch) sceneCase = "stretch";
	if(dampedMutation) sceneCase = "buffer-mutation";
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
	if(!isRotatingSheetCase(sceneCase))
	{
		std::fprintf(stderr, "The CUDA surface build supports the rotating-sphere case. Use the CPU SDK for other fixtures.\n");
		return Snippets::eHEADLESS_UNSUPPORTED;
	}
#endif
	const bool fourSheets = Snippets::equalsIgnoreCase(sceneCase, "static-box-four-sheets");
	const bool coexistRigids = Snippets::equalsIgnoreCase(sceneCase, "rotating-sphere-coexist");
	if(coexistRigids) sceneCase = "rotating-sphere";
	SurfaceAvbdSnippet::DrapeGrid grid = SurfaceAvbdSnippet::kDrapeGrid;
	if(Snippets::equalsIgnoreCase(sceneCase, "static-box-25"))
	{
		grid = SurfaceAvbdSnippet::kReferenceDrapeGrid;
		sceneCase = "static-box";
	}
	else if(Snippets::equalsIgnoreCase(sceneCase, "static-box-50"))
	{
		grid = {50, 50, 0.1f};
		sceneCase = "static-box";
	}
	else if(Snippets::equalsIgnoreCase(sceneCase, "static-box-99"))
	{
		// Split each of the 49 x 49 cells twice along each axis at the same sheet size.
		grid = {99, 99, 0.05f};
		sceneCase = "static-box";
	}
	else if(fourSheets) sceneCase = "static-box";
	const char* gated = unsupportedReason(sceneCase);
	if(!supported(sceneCase))
	{
		if(!gated) return Snippets::eHEADLESS_CONFIG_ERROR;
		Snippets::printHeadlessConfig("SnippetDeformableSurfaceAVBD", options);
		std::printf("[AVBD_GATE] schema=1 snippet=SnippetDeformableSurfaceAVBD solver=%s case=%s status=ERROR reason=%s capability=UNSUPPORTED validation=GATED\n",
			Snippets::getSolverTypeName(options.solverType), options.caseName.c_str(), gated);
		return Snippets::eHEADLESS_UNSUPPORTED;
	}
	if(options.solverType != PxSolverType::eAVBD)
	{
		std::printf("[AVBD_GATE] schema=1 snippet=SnippetDeformableSurfaceAVBD solver=%s case=%s status=ERROR reason=cpu_surface_requires_avbd capability=UNSUPPORTED validation=GATED\n",
			Snippets::getSolverTypeName(options.solverType), options.caseName.c_str());
		return Snippets::eHEADLESS_UNSUPPORTED;
	}
	Snippets::applyExecutionEnvironment(options);
	Snippets::printHeadlessConfig("SnippetDeformableSurfaceAVBD", options);
	Fixture fixture;
	bool ok = fixture.init(options, sceneCase, grid, (dampedStretch || dampedMutation) ? 0.1f : 0.0f);
	DrapeReplica replicas[3];
	for(PxU32 i = 0; ok && fourSheets && i < 3; ++i)
		ok = replicas[i].init(fixture, grid, PxVec3((i+1)%2 * 8.f, 0.f, (i+1)/2 * 8.f));
	PxRigidDynamic *coFixA = NULL, *coFixB = NULL;
	PxFixedJoint* coJoint = NULL;
	if(ok && coexistRigids)
	{
		coFixA = PxCreateDynamic(*fixture.physics, PxTransform(PxVec3(25.0f, 3.0f, 0.0f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *fixture.rigidMaterial, 1.0f);
		coFixB = PxCreateDynamic(*fixture.physics, PxTransform(PxVec3(26.2f, 3.0f, 0.0f)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *fixture.rigidMaterial, 1.0f);
		if(!coFixA || !coFixB) ok = false;
		else
		{
			fixture.scene->addActor(*coFixA);
			fixture.scene->addActor(*coFixB);
			coJoint = PxFixedJointCreate(*fixture.physics, coFixA, PxTransform(PxVec3(0.6f, 0, 0)), coFixB, PxTransform(PxVec3(-0.6f, 0, 0)));
			if(!coJoint) ok = false;
		}
	}
	if(ok && Snippets::equalsIgnoreCase(sceneCase, "static-box"))
		std::printf("[DRAPE_GRID] width=%u height=%u spacing=%.8g vertices=%u triangles=%u\n",
			grid.width, grid.height, double(grid.spacing), fixture.mesh->getNbVertices(), fixture.mesh->getNbTriangles());
	FILE* trajectory = NULL;
	if(ok)
		if(const char* path = std::getenv("PHYSX_AVBD_SURFACE_TRAJECTORY"))
		{
			trajectory = std::fopen(path, "wb");
			if(!trajectory) ok = false;
			else std::fprintf(trajectory, "frame,vertex,x,y,z\n");
		}
	const bool bendingCase = Snippets::equalsIgnoreCase(options.caseName.c_str(), "bending");
	const bool freeFlight = Snippets::equalsIgnoreCase(options.caseName.c_str(), "free-flight");
	const bool freeFallFlat = Snippets::equalsIgnoreCase(options.caseName.c_str(),
		"free-fall-flat");
	const bool mutation = Snippets::equalsIgnoreCase(sceneCase, "buffer-mutation");
	bool mutationReadback = !mutation;
	const PxU32 center = bendingCase ? 3 : SurfaceAvbdSnippet::vertexId(
		fixture.width / 2, fixture.height / 2, fixture.height);
	const PxU32 pin0 = bendingCase ? 0 : SurfaceAvbdSnippet::vertexId(
		0, fixture.height - 1, fixture.height);
	const PxU32 pin1 = bendingCase ? 1 : SurfaceAvbdSnippet::vertexId(
		fixture.width - 1, fixture.height - 1, fixture.height);
	PxVec3 initialCenter(0.0f), initialPin0(0.0f), initialPin1(0.0f);
	if(ok)
	{
		PxVec4* p = fixture.buffers.positions;
		initialCenter = p[center].getXYZ(); initialPin0 = p[pin0].getXYZ(); initialPin1 = p[pin1].getXYZ();
		if(!mutationReadback)
		{
			p[center].z += 0.01f;
			fixture.surface->markDirty(PxDeformableSurfaceDataFlag::ePOSITION_INVMASS);
			mutationReadback = PxAbs((p[center].z - initialCenter.z) - 0.01f) < 1.0e-6f;
		}
		writeTrajectory(trajectory, 0, *fixture.mesh, p);
	}
	PxU32 completed = 0, nonFinite = 0, maximumBoxCoreEdgeHits = 0,
		maximumBoxCoreTriangleHits = 0;
	PxU32 firstBoxCoreEdgeHitFrame = PX_MAX_U32, firstBoxCoreTriangleHitFrame = PX_MAX_U32;
	PxReal maximumPlanarityError = 0.0f;
    PxReal maximumBallisticError=0,maximumMomentumError=0;
    const bool drape=Snippets::equalsIgnoreCase(sceneCase,"static-box");
	const bool rotatingSphereCase = isRotatingSheetCase(sceneCase);
	RotatingSheetMarkers sphereMarkers;
	if(ok && rotatingSphereCase)
		sphereMarkers.init(fixture.buffers.positions, fixture.mesh->getNbVertices(),
			fixture.sphere->getGlobalPose().p);
	PxReal minSphereSdf = PX_MAX_F32;
	PxReal peakSwirlAngle = 0.0f, finalSwirlAngle = 0.0f;
    PxVec3 settledCenter(0);
    double settledSpeedSquared=0;
    PxReal settledDrift=0;
    PxU32 settledFrames=0;
    double initialRimY=0,finalRimY=0,previousRimY=0,previousRimTravel=0;
    double earlyRimY=0,earlyDrop=0,peakBrakingTravel=0;
    PxU32 rimSamples=0;
	SurfaceStrain finalStrain, peakStrain;
	PxU32 peakStrainFrame = 0;
	const double initialKineticGravity = ok ? kineticGravityEnergy(fixture.buffers.positions, fixture.buffers.velocities,
		fixture.mesh->getNbVertices()) : 0.0;
	double peakKineticGravity = initialKineticGravity;
	std::vector<double> stepMs;
	PxReal sphereTime = 0.0f;
	for(PxU32 frame = 0; ok && frame < options.frames; ++frame)
	{
		if(fixture.sphere)
			SurfaceAvbdSnippet::updateRotatingSphereTarget(*fixture.sphere, sphereTime);
		if(fixture.pvd.connected())
			fixture.pvd.wireMesh(*fixture.scene, *fixture.mesh, fixture.buffers.positions, 0xfff25729);
		const auto start = std::chrono::steady_clock::now();
		PxU32 errorState = 0;
		if(!fixture.scene->simulate(options.dt) || !fixture.scene->fetchResults(true, &errorState) || errorState || fixture.errors.getFatalCount()) { ok = false; break; }
		stepMs.push_back(std::chrono::duration<double, std::milli>(
			std::chrono::steady_clock::now() - start).count());
		if(!fixture.buffers.read(*fixture.surface, true)) { ok = false; break; }
		if(mutation && frame == 0)
		{
			// A successful write to the host pointer alone says nothing about publication.
			const PxReal offset = fixture.buffers.positions[center].z - initialCenter.z;
			const PxReal vz = fixture.buffers.velocities[center].z;
			std::printf("[AVBD_MEMBRANE_EDIT] authoredZ=0.01 publishedZ=%.9g vz=%.9g\n", double(offset), double(vz));
			mutationReadback = mutationReadback && PxIsFinite(offset) && offset > 0.0f && offset < 0.01f &&
				PxIsFinite(vz) && vz < 0.0f;
		}
		++completed;
		if(fixture.sphere) sphereTime += options.dt;
		if(fourSheets)
			for(DrapeReplica& replica : replicas) replica.sample(center);
		const PxVec4* p = fixture.buffers.positions;
		writeTrajectory(trajectory, completed, *fixture.mesh, p);
		const PxVec4* v = fixture.buffers.velocities;
        if(drape && completed>=38 && completed<=90)
        {
            // Post-impact motion of the authored free perimeter, in world metres.
            // The centre is already supported by the box during this interval.
            double y=0;
            for(PxU32 x=0;x<fixture.width;++x)
                y+=p[SurfaceAvbdSnippet::vertexId(x,0,fixture.height)].y+
                   p[SurfaceAvbdSnippet::vertexId(x,fixture.height-1,fixture.height)].y;
            for(PxU32 z=1;z+1<fixture.height;++z)
                y+=p[SurfaceAvbdSnippet::vertexId(0,z,fixture.height)].y+
                   p[SurfaceAvbdSnippet::vertexId(fixture.width-1,z,fixture.height)].y;
            y/=2*(fixture.width+fixture.height)-4;
            const double travel=y-previousRimY;
            if(completed>=40)peakBrakingTravel=PxMax(peakBrakingTravel,travel-previousRimTravel);
            previousRimTravel=travel;previousRimY=y;
            if(completed==50)earlyRimY=y;
            if(completed==66)earlyDrop=earlyRimY-y;
            if(completed>=60)
            {
                if(!rimSamples)initialRimY=y;
                finalRimY=y;
                ++rimSamples;
            }
        }
        if(drape && completed*options.dt>=20.f)
        {
            PxVec3 centerOfMass(0);PxReal mass=0;double speedSquared=0;
            for(PxU32 i=0;i<fixture.mesh->getNbVertices();++i)if(p[i].w>0)
            {
                const PxReal m=1.f/p[i].w;
                centerOfMass+=m*p[i].getXYZ();mass+=m;
                speedSquared+=double(m)*v[i].getXYZ().magnitudeSquared();
            }
            if(!(mass>0)){ok=false;break;}
            centerOfMass/=mass;
            if(settledFrames==0)settledCenter=centerOfMass;
            const auto delta=centerOfMass-settledCenter;
            settledDrift=PxMax(settledDrift,PxSqrt(delta.x*delta.x+delta.z*delta.z));
            settledSpeedSquared+=speedSquared/mass;++settledFrames;
        }
        if(freeFlight)
        {
            PxVec3 momentum(0);PxReal mass=0;
            for(PxU32 i=0;i<fixture.width*fixture.height;++i)
            {
                maximumBallisticError=PxMax(maximumBallisticError,(p[i].getXYZ()-
                    fixture.buffers.rest[i].getXYZ()-PxVec3(.5f,-.25f,.2f)*(completed*options.dt)).magnitude());
                if(p[i].w>0){mass+=1/p[i].w;momentum+=v[i].getXYZ()/p[i].w;}
            }
            const PxVec3 initialMomentum=PxVec3(.5f,-.25f,.2f)*mass;
            maximumMomentumError=PxMax(maximumMomentumError,(momentum-initialMomentum).magnitude()/initialMomentum.magnitude());
        }
		for(PxU32 i = 0; i < fixture.width * fixture.height; ++i)
			if(!p[i].isFinite() || !v[i].isFinite()) ++nonFinite;
		if(!nonFinite)
		{
			finalStrain = measureStrain(*fixture.mesh, fixture.buffers.rest, p);
			if(finalStrain.principal > peakStrain.principal) peakStrainFrame = completed;
			peakStrain.edge = PxMax(peakStrain.edge, finalStrain.edge);
			peakStrain.principal = PxMax(peakStrain.principal, finalStrain.principal);
			peakStrain.area = PxMax(peakStrain.area, finalStrain.area);
			peakKineticGravity = PxMax(peakKineticGravity,
				kineticGravityEnergy(fixture.buffers.positions, fixture.buffers.velocities, fixture.mesh->getNbVertices()));
			if(rotatingSphereCase)
			{
				if(completed == 38 || completed == 48 || completed % 15 == 0 || completed == options.frames)
					sphereMarkers.report(completed, options.dt, p, finalStrain.area);
				const PxVec4* rest = fixture.buffers.rest;
				const PxVec3 sphereCenter(0.0f, 5.0f, 0.0f);
				double swirlSum = 0.0;
				PxU32 swirlCount = 0;
				for(PxU32 i = 0; i < fixture.width * fixture.height; ++i)
				{
					const PxVec3 pos = p[i].getXYZ();
					const PxReal sdf = (pos - sphereCenter).magnitude() - 3.0f;
					minSphereSdf = PxMin(minSphereSdf, sdf);
					const PxReal r2 = pos.x * pos.x + pos.z * pos.z;
					if(pos.y > 5.0f && r2 >= 0.25f && r2 <= 8.5f)
					{
						const PxReal r0x = rest[i].x - 7.5f;
						const PxReal r0z = rest[i].z - 7.5f;
						const double crossY = double(r0x) * double(pos.z) - double(r0z) * double(pos.x);
						const double dotXZ = double(r0x) * double(pos.x) + double(r0z) * double(pos.z);
						swirlSum += std::atan2(crossY, dotXZ);
						++swirlCount;
					}
				}
				const bool small = fixture.mesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
				const PxU16* ids16 = static_cast<const PxU16*>(fixture.mesh->getTriangles());
				const PxU32* ids32 = static_cast<const PxU32*>(fixture.mesh->getTriangles());
				const PxU32 triCount = fixture.mesh->getNbTriangles();
				for(PxU32 t = 0; t < triCount; ++t)
				{
					const PxU32 i0 = small ? ids16[3*t] : ids32[3*t];
					const PxVec3 p0 = p[i0].getXYZ();
					if((p0 - sphereCenter).magnitudeSquared() >= 25.0f) continue;
					const PxU32 i1 = small ? ids16[3*t+1] : ids32[3*t+1];
					const PxU32 i2 = small ? ids16[3*t+2] : ids32[3*t+2];
					const PxVec3 closest = closestPointOnTriangle(sphereCenter, p0, p[i1].getXYZ(), p[i2].getXYZ());
					minSphereSdf = PxMin(minSphereSdf, (closest - sphereCenter).magnitude() - 3.0f);
				}
				const PxReal meanSwirl = swirlCount ? PxReal(std::abs(swirlSum / double(swirlCount))) : 0.0f;
				finalSwirlAngle = meanSwirl;
				peakSwirlAngle = PxMax(peakSwirlAngle, meanSwirl);
			}
		}
		if(freeFallFlat || freeFlight || drape)
		{
			// Summing 2,500 identical heights in float can exceed the flatness tolerance.
			const PxU32 count = fixture.width * fixture.height;
			PxF64 sumY = 0.0;
			PxReal low = p[0].y, high = p[0].y;
			for(PxU32 i = 0; i < count; ++i)
			{
				sumY += p[i].y;
				low = PxMin(low, p[i].y);
				high = PxMax(high, p[i].y);
			}
			const PxF64 meanY = sumY / count;
			if(freeFallFlat || freeFlight || meanY > 2.6f)
				maximumPlanarityError = PxMax(maximumPlanarityError, PxReal(PxMax(meanY - low, high - meanY)));
		}
		if(drape)
		{
			bool finite = false;
			const PxU32 hits = countBoxCoreEdgeIntersections(*fixture.mesh, p, finite);
			if(!finite) ++nonFinite;
			maximumBoxCoreEdgeHits = PxMax(maximumBoxCoreEdgeHits, hits);
			if(hits && firstBoxCoreEdgeHitFrame == PX_MAX_U32)
				firstBoxCoreEdgeHitFrame = frame;
			const PxU32 triangleHits = countBoxCoreTriangleIntersections(
				*fixture.mesh, p, finite);
			if(!finite) ++nonFinite;
			maximumBoxCoreTriangleHits = PxMax(maximumBoxCoreTriangleHits, triangleHits);
			if(triangleHits && firstBoxCoreTriangleHitFrame == PX_MAX_U32)
				firstBoxCoreTriangleHitFrame = frame;
		}
	}
	if(trajectory && std::fclose(trajectory) != 0) ok = false;
	double meanStepMs = 0.0;
	for(size_t i = 0; i < stepMs.size(); ++i) meanStepMs += stepMs[i];
	if(!stepMs.empty()) meanStepMs /= double(stepMs.size());
	if(!Snippets::writeHeadlessStepTimes(stepMs)) ok = false;
	std::sort(stepMs.begin(), stepMs.end());
    if(rimSamples)std::printf("[DRAPE_FOLD] samples=%u perimeterDrop=%.9g earlyDrop=%.9g peakBrakingTravel=%.9g gridSpacing=%.9g\n",
        rimSamples,initialRimY-finalRimY,earlyDrop,peakBrakingTravel,double(grid.spacing));
    if(freeFlight)std::printf("[NODAL_FLIGHT_QUALITY] maxBallisticError=%.9g maxMomentumError=%.9g\n",
        double(maximumBallisticError),double(maximumMomentumError));
	std::printf("[AVBD_SURFACE_METRICS] youngs=%.9g thickness=%.9g arealYoungs=%.9g "
		"finalEdgeStretch=%.9g peakEdgeStretch=%.9g finalPrincipalStretch=%.9g "
		"peakPrincipalStretch=%.9g peakStrainFrame=%u finalAreaRatio=%.9g peakAreaRatio=%.9g "
		"initialKineticGravity=%.9g peakKineticGravity=%.9g "
		"meanStepMs=%.9g p95StepMs=%.9g maxStepMs=%.9g\n",
		fixture.material ? double(fixture.material->getYoungsModulus()) : 0.0,
		fixture.material ? double(fixture.material->getThickness()) : 0.0,
		fixture.material ? double(fixture.material->getYoungsModulus()*fixture.material->getThickness()) : 0.0,
		double(finalStrain.edge), double(peakStrain.edge), double(finalStrain.principal),
		double(peakStrain.principal), peakStrainFrame, double(finalStrain.area), double(peakStrain.area),
		initialKineticGravity, peakKineticGravity,
		meanStepMs, stepMs.empty() ? 0.0 : stepMs[(stepMs.size()-1)*95/100],
		stepMs.empty() ? 0.0 : stepMs.back());
	PxReal centerY = PX_MAX_F32, pinError = 0.0f, maxStretch = 0.0f;
	PxReal minY = PX_MAX_F32, minBoxSdf = PX_MAX_F32;
	PxF64 averageY = 0.0;
	PxVec3 minBoxPosition(0.0f);
	if(ok)
	{
		const PxVec4* p = fixture.buffers.positions;
		centerY = p[center].y;
		if(Snippets::equalsIgnoreCase(sceneCase, "stretch") ||
			Snippets::equalsIgnoreCase(sceneCase, "membrane") || mutation)
			pinError = PxMax((p[pin0].getXYZ() - initialPin0).magnitude(),
				(p[pin1].getXYZ() - initialPin1).magnitude());
		for(PxU32 i = 0; i < fixture.width * fixture.height; ++i)
		{
			const PxVec3 x = p[i].getXYZ();
			minY = PxMin(minY, x.y);
			averageY += x.y;
			const PxVec3 q(PxAbs(x.x) - 1.15f, PxAbs(x.y - 1.0f) - 1.0f,
				PxAbs(x.z) - 1.15f);
			const PxVec3 outside(PxMax(q.x, 0.0f), PxMax(q.y, 0.0f), PxMax(q.z, 0.0f));
			const PxReal sdf = (q.x <= 0.0f && q.y <= 0.0f && q.z <= 0.0f) ?
				PxMax(q.x, PxMax(q.y, q.z)) : outside.magnitude();
			if(sdf < minBoxSdf)
			{
				minBoxSdf = sdf;
				minBoxPosition = x;
			}
		}
		averageY /= fixture.width * fixture.height;
		const PxVec4* rest = fixture.buffers.rest;
		for(PxU32 x = 0; x < fixture.width; ++x)
			for(PxU32 y = 1; y < fixture.height; ++y)
		{
			const PxU32 a = SurfaceAvbdSnippet::vertexId(x, y - 1, fixture.height), b = a + 1;
			maxStretch = PxMax(maxStretch, (p[b].getXYZ() - p[a].getXYZ()).magnitude() /
				(rest[b].getXYZ() - rest[a].getXYZ()).magnitude());
		}
	}
	const PxReal requiredSag = PxMin(0.02f, 0.0001f * PxReal(options.frames));
	const bool groundCase = Snippets::equalsIgnoreCase(options.caseName.c_str(), "ground");
	const bool boxCase = drape;
	bool physical = centerY < initialCenter.y - requiredSag && centerY > -20.0f &&
		pinError < 1.0e-5f && maxStretch < 1.6f;
	if(groundCase)
		physical = minY > -0.03f && averageY < 0.5f && maxStretch < 1.6f;
	else if(boxCase)
		physical = minY > -0.03f && minBoxSdf > -0.04f && centerY > 1.90f &&
			centerY < initialCenter.y - requiredSag && averageY < 2.5f && maxStretch < 1.8f &&
			peakStrain.principal < 1.6f && finalStrain.principal < 1.3f &&
			peakKineticGravity <= 1.05 * initialKineticGravity &&
			maximumBoxCoreEdgeHits == 0 && maximumBoxCoreTriangleHits == 0 &&
			maximumPlanarityError < 0.02f;
	else if(freeFlight)
        physical=completed>=60 && maximumBallisticError<1.e-3f && maximumMomentumError<5.e-3f &&
            maximumPlanarityError<1.e-4f && maxStretch<1.001f;
	else if(freeFallFlat)
		physical = centerY < initialCenter.y - 0.5f &&
			maximumPlanarityError < 1.0e-4f && maxStretch < 1.001f;
	else if(bendingCase)
	{
		const PxVec4* p = fixture.buffers.positions;
		pinError = PxMax(pinError,
			(p[2].getXYZ() - fixture.buffers.rest[2].getXYZ()).magnitude());
		physical = pinError < 1.0e-5f && initialCenter.y - centerY > 0.05f &&
			PxAbs(centerY) < initialCenter.y - 0.05f && maxStretch < 1.05f;
	}
	else if(rotatingSphereCase)
	{
		physical = minY > -0.05f && minSphereSdf > -0.02f &&
			peakKineticGravity <= 1.05 * initialKineticGravity &&
			peakStrain.principal < 1.80f && peakStrain.area < 1.22f &&
			finalStrain.area < 1.12f && finalStrain.principal < 1.50f && maxStretch < 1.45f;
		if(options.frames >= 120)
			physical = physical && centerY > 7.85f && centerY < 8.35f &&
				minY < 4.5f && averageY > 2.4f && averageY < 7.5f && peakSwirlAngle > 0.02f;
		if(options.frames >= 200)
			physical = physical && averageY > 2.8f;
		if(options.frames >= 300)
			physical = physical && finalStrain.principal < 1.30f &&
				maxStretch < 1.30f && finalStrain.area < 1.06f;
		std::printf("[ROTATING_SPHERE_METRICS] vertices=%u triangles=%u minSphereSdf=%.9g "
			"peakSwirlRad=%.9g finalSwirlRad=%.9g meanStepMs=%.9g\n",
			fixture.mesh ? fixture.mesh->getNbVertices() : 0u,
			fixture.mesh ? fixture.mesh->getNbTriangles() : 0u,
			double(minSphereSdf), double(peakSwirlAngle), double(finalSwirlAngle),
			meanStepMs);
	}
    if(drape && fixture.surface && options.frames*options.dt>=40.f)
    {
        const double rms=settledFrames?std::sqrt(settledSpeedSquared/settledFrames):PX_MAX_F64;
        // At most a quarter cell of drift and two percent of sheet thickness per frame.
        const double rmsLimit=0.02*fixture.material->getThickness()/options.dt;
        physical &= settledFrames && settledDrift<0.05f && rms<=rmsLimit;
        std::printf("[DRAPE_SETTLE] samples=%u maxLateralDrift=%.8g rmsNodeSpeed=%.8g rmsSpeedLimit=%.8g\n",
            settledFrames,double(settledDrift),rms,rmsLimit);
    }
	if(fourSheets && ok)
		for(PxU32 i = 0; i < 3; ++i)
		{
			const DrapeReplica& r = replicas[i];
			physical &= r.passed();
			std::printf("[DRAPE_REPLICA] sheet=%u centerY=%.8g peakStretch=%.8g finalStretch=%.8g coreHits=%u energyRatio=%.8g status=%s\n",
				i+1, double(r.centerY), double(r.peakStretch), double(r.finalStretch), r.coreHits,
				r.peakEnergy / r.initialEnergy, r.passed() ? "PASS" : "FAIL");
		}
	if(coexistRigids && ok && coFixA && coFixB)
	{
		const PxVec3 fa = coFixA->getGlobalPose().transform(PxVec3(0.6f, 0, 0));
		const PxVec3 fb = coFixB->getGlobalPose().transform(PxVec3(-0.6f, 0, 0));
		const PxReal fixErr = (fa - fb).magnitude();
		const PxReal fixY = coFixA->getGlobalPose().p.y;
		const bool coOk = fa.isFinite() && fb.isFinite() && fixErr < 0.02f && fixY < 2.95f && fixY > 0.35f;
		physical &= coOk;
		std::printf("[SURFACE_RIGID_COEXIST] fixY=%.8g fixErr=%.8g status=%s\n", double(fixY), double(fixErr), coOk ? "PASS" : "FAIL");
	}
	if(coJoint) coJoint->release();
    const bool pass = ok && nonFinite == 0 && fixture.errors.getFatalCount() == 0 &&
		mutationReadback && physical;
	const char* reason = !ok ? "initialization_or_fetch" : nonFinite ? "non_finite" :
		fixture.errors.getFatalCount() ? "runtime_error" : !mutationReadback ? "host_buffer_not_mutable" :
		!physical ? "physical_contract" : "none";
	std::printf("[AVBD_GATE] schema=1 snippet=SnippetDeformableSurfaceAVBD solver=avbd case=%s execution=%s frames=%u completedFrames=%u status=%s reason=%s capability=SUPPORTED validation=GATED centerY=%.9g minY=%.9g averageY=%.9g minBoxSdf=%.9g minBoxX=%.9g minBoxY=%.9g minBoxZ=%.9g maxBoxCoreEdgeHits=%u maxBoxCoreTriangleHits=%u firstBoxCoreEdgeHitFrame=%u firstBoxCoreTriangleHitFrame=%u pinError=%.9g maxStretch=%.9g maxPlanarityError=%.9g mutationReadback=%u nonFinite=%u fatalErrors=%u\n",
		options.caseName.c_str(), Snippets::getExecutionName(options.execution), options.frames,
		completed, pass ? "PASS" : "FAIL", reason, double(centerY), double(minY),
		double(averageY), double(minBoxSdf), double(minBoxPosition.x),
		double(minBoxPosition.y), double(minBoxPosition.z), maximumBoxCoreEdgeHits,
		maximumBoxCoreTriangleHits, firstBoxCoreEdgeHitFrame,
		firstBoxCoreTriangleHitFrame, double(pinError),
		double(maxStretch), double(maximumPlanarityError), mutationReadback ? 1u : 0u,
		nonFinite, fixture.errors.getFatalCount());
	return pass ? Snippets::eHEADLESS_PASS : Snippets::eHEADLESS_GATE_FAILED;
}
