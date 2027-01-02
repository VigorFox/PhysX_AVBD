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
// EXPRESS OR IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
// PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#ifndef PXG_AVBD_SOLVER_CUH
#define PXG_AVBD_SOLVER_CUH

#include "foundation/PxTransform.h"
#include "foundation/PxVec4.h"
#include "avbd/DyAvbdRigidPrediction.h"
#include "avbd/DyAvbdRigidContactStep.h"
#include "avbd/DyAvbdVelocityContact.h"
#include "avbd/AvbdSoftRigidCoupling.h"

namespace physx
{
	struct PxgBlockConstraintBatch;
	struct PxgArticulationCoreDesc;
	struct PxgContactManagerInput;
	struct PxgShape;
	struct PxsCachedTransform;
	struct PxgSolverBodyData;
	struct PxgSolverBodySleepData;
	struct PxgSolverTxIData;
	struct PxgBodySim;
	class PxAlignedTransform;
	class PxNodeIndex;
	class PxgParticleSystem;
	class PxgFEMCloth;
	class PxgSoftBody;
	struct PxgFemOtherContactInfo;
	struct PxsDeformableSurfaceMaterialData;
	struct PxsDeformableVolumeMaterialData;
	struct SurfaceTable;
	struct AvbdGlobalVolumePool;

	namespace Sc
	{
		class ShapeInteraction;
	}

	static constexpr PxU32 AVBD_GPU_ITERATIONS = 4u;
	static constexpr PxU32 AVBD_GPU_MAX_WARM_PER_EDGE = 8u;
	static constexpr PxU32 AVBD_GPU_MAX_COLORS = 32u;
	static constexpr PxU32 AVBD_GPU_MAX_COLOR_ROUNDS = 64u;
	static constexpr PxU32 AVBD_GPU_MAX_COOP_BLOCKS = 256u;
	static constexpr PxReal AVBD_GPU_BETA = 1000.0f;
	static constexpr PxReal AVBD_GPU_PEN_SCALE_STATIC = 2.0f;
	static constexpr PxU32 AVBD_GPU_BLOCK_DIM = 256u;
	static constexpr PxU32 AVBD_GPU_VEL_BLOCK_DIM = 256u;
	static constexpr PxU32 AVBD_GPU_VEL_SINGLE_BLOCK_DIM = 512u;
	static constexpr PxU32 AVBD_GPU_PRIMAL_BLOCK_DIM = 128u;
	static constexpr PxU32 AVBD_GPU_PRIMAL_TAIL_MAX = 24u;
	static constexpr PxU32 AVBD_GPU_VEL_TAIL_MAX = 192u;
	static constexpr PxU32 AVBD_GPU_SHARED_VEL_MAX_BODIES = 512u;
	static constexpr PxU32 AVBD_GPU_SHARED_VEL_OPTIN_MAX_BODIES = 2560u;

	enum AvbdGpuRowFlags
	{
		eAVBD_GPU_ROW_SAME_ARMS = 1u << 0,
		eAVBD_GPU_ROW_DYNAMIC_PAIR = 1u << 1,
		eAVBD_GPU_ROW_ZERO_NORMAL_ARMS = 1u << 2,
		eAVBD_GPU_ROW_COUPLED_JOINT = 1u << 3,
		eAVBD_GPU_ROW_FS_SELF = 1u << 4
	};

	enum AvbdGpuVelFlags
	{
		eAVBD_VEL_SOLVE_NORMAL = 1u << 0,
		eAVBD_VEL_SOLVE_TANGENT = 1u << 1,
		eAVBD_VEL_DYN_A = 1u << 2,
		eAVBD_VEL_DYN_B = 1u << 3,
		eAVBD_VEL_LOCK_LIN_A_SHIFT = 4u,
		eAVBD_VEL_LOCK_LIN_B_SHIFT = 7u,
		eAVBD_VEL_ZERO_SPIN = 1u << 10,
		eAVBD_VEL_ISO_SPHERE = 1u << 11
	};

	// Hot live pose array read by both Primal and Dual loops (32 bytes, 16-byte aligned).
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuLivePose
	{
		PxVec3 p;
		PxU32 isDynamic;
		PxQuat q;
	}
	PX_ALIGN_SUFFIX(16);

	// Hot body inertial target & metric read only by Primal body solve (64 bytes, 16-byte aligned).
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuBodyPrimal
	{
		PxVec3 target;
		PxReal massInvH2;
		PxQuat rotationTarget;
		PxReal i00;
		PxReal i11;
		PxReal i22;
		PxU32 lockFlags;
		PxReal i01;
		PxReal i02;
		PxReal i12;
		PxReal pad;
	}
	PX_ALIGN_SUFFIX(16);

	// Cold body data read only by Velocity Start / Prepare / Final Integrate.
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuBodyCold
	{
		PxTransform startPose;
		PxVec3 velocity;
		PxReal invMass;
		PxVec3 angularVelocity;
		PxReal maxContactImpulse;
		PxVec3 invInertia;
		PxU32 lockFlags;
		Dy::AvbdVelocityLimits limits;
		PxU32 nodeIndex;
		PxU32 isDynamic;
		PxU32 hasContact;
		PxU32 pairLane;
		union
		{
			PxU32 reserved;
			PxReal maxPenBias;
		};
	}
	PX_ALIGN_SUFFIX(16);

	// Hot row data for Primal/Dual loops (128 bytes, 16-byte aligned).
	// axes[2] is omitted and recovered in registers as n.cross(t0).
	// When eAVBD_GPU_ROW_SAME_ARMS is set, tangentArms equal normalArms so tArmA/tArmB are never touched.
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuRowPrimal
	{
		PxVec3 n;
		PxReal normalBias;      // rawInitialC0 - AVBD_ALPHA * PxMin(normalC0, 0.0f)
		PxVec3 t0;
		PxReal tangentBias0;    // (1.0f - AVBD_ALPHA) * tangentC0 - t0.dot(startDelta)
		PxVec3 normalArmA;
		PxReal tangentBias1;    // (1.0f - AVBD_ALPHA) * tangentC1 - t1.dot(startDelta)
		PxVec3 normalArmB;
		PxReal friction;
		PxU32 bodyA;
		PxU32 bodyB;
		PxU32 flags;            // AvbdGpuRowFlags bitmask
		PxReal minForce;
		PxVec3 tangentArmA;
		PxReal slidingFriction;
		PxVec3 tangentArmB;
		PxReal pad1;
		PxVec3 fsSelfMass;       // self-contact diagonal preconditioner on looped trees
		PxU32 pad2;
	}
	PX_ALIGN_SUFFIX(16);

	// Cold row data used only in VelocityPrepare / Writeback (80 bytes, 16-byte aligned).
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuRowCold
	{
		PxVec3 detectionArms[2];
		PxReal offset;
		PxReal normalC0;
		PxReal restitution;
		PxU32 edgeIndex;
		PxU32 writebackIndex;
		PxU32 fresh;
		PxU32 nodeIndexA;
		PxU32 nodeIndexB;
		PxU32 partitionId;
		PxU32 sphereMask;
		PxReal sphereRadius[2];
		PxU32 pad[2];
	}
	PX_ALIGN_SUFFIX(16);

	// Aligned 32-byte Dual state updated every Dual iteration.
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuDual
	{
		PxVec3 force;
		PxU32 stick;
		PxVec3 penalty;
		PxReal pad;
	}
	PX_ALIGN_SUFFIX(16);

	// Cache-line-aligned split velocity read-only / read-write payloads (48B + 48B / 96B / 16B).
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuVelNormalCoreRO
	{
		PxVec3 n;
		PxReal normalEffectiveMass;
		PxReal normalTarget;
		PxReal maxNormalImpulse;
		PxReal invMassA;
		PxReal invMassB;
		PxU32 bodyA;
		PxU32 bodyB;
		PxU32 flags;
		PxU32 origRowIdx;
	}
	PX_ALIGN_SUFFIX(16);

	PX_ALIGN_PREFIX(16)
	struct AvbdGpuVelNormalAngRO
	{
		PxVec3 armA;
		PxVec3 armB;
		PxVec3 spin0A;
		PxVec3 spin0B;
	}
	PX_ALIGN_SUFFIX(16);

	// Compact 96-byte tangent velocity payload (exact 3 x 32B GPU cache sectors, 16-byte aligned).
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuVelTangentRO
	{
		PxVec3 t0;
		PxReal friction;
		PxVec3 normalResponse;
		PxReal tangentStep;
		PxVec3 tangentInverse;
		PxReal slidingFriction;
		PxVec3 spin1A;
		PxVec3 spin2A;
		PxVec3 spin1B;
		PxVec3 spin2B;
	}
	PX_ALIGN_SUFFIX(16);
	PX_COMPILE_TIME_ASSERT(sizeof(AvbdGpuVelTangentRO) == 96u);

	PX_ALIGN_PREFIX(16)
	struct AvbdGpuVelIsoTangentRO
	{
		PxVec3 t0;
		PxReal friction;
		PxReal tangentStep;
		PxReal invTangentStep;
		PxReal armA;
		PxReal armB;
		PxReal armInvIA;
		PxReal armInvIB;
		PxReal normalRespT0;
		PxReal normalRespT1;
	}
	PX_ALIGN_SUFFIX(16);
	PX_COMPILE_TIME_ASSERT(sizeof(AvbdGpuVelIsoTangentRO) == sizeof(AvbdGpuVelNormalAngRO));

	PX_ALIGN_PREFIX(16)
	struct AvbdGpuVelStateRW
	{
		PxReal normalImpulse;
		PxReal tangentImpulse0;
		PxReal tangentImpulse1;
		PxU32 flags;
	}
	PX_ALIGN_SUFFIX(16);

	PX_ALIGN_PREFIX(8)
	struct AvbdGpuSpan
	{
		PxU32 x;
		PxU32 y;
	}
	PX_ALIGN_SUFFIX(8);

	struct AvbdGpuPatchMeta
	{
		PxU32 rowStart;
		PxU32 rowCount;
		PxU32 isDynamicPair;
		PxU32 hasForceThreshold;
		PxU32 bodyA;
		PxU32 bodyB;
		PxU32 partitionId;
		Sc::ShapeInteraction* shapeInteraction;
	};

	// Compact 96-byte warm-start contact cache entry (exact 3 x 32B GPU cache sectors, 16-byte aligned;
	// down from 124 B by omitting redundant t1 = n x t0 and snorm16-encoding unit axes n and t0).
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuWarmEntry
	{
		PxVec3 detectionRA;
		PxU32 nodeA;
		PxVec3 detectionRB;
		PxU32 nodeB;
		PxVec3 rA;
		PxReal dualForceX;
		PxVec3 rB;
		PxReal dualForceY;
		PxVec3 dualPenalty;
		PxReal dualForceZ;
		PxI16 nPacked[3];
		PxI16 t0Packed[3];
		PxU32 stick;

		PX_CUDA_CALLABLE PX_FORCE_INLINE static void packUnit(const PxVec3& v, PxI16 out[3])
		{
			out[0] = PxI16(PxClamp(v.x, -1.0f, 1.0f) * 32767.0f);
			out[1] = PxI16(PxClamp(v.y, -1.0f, 1.0f) * 32767.0f);
			out[2] = PxI16(PxClamp(v.z, -1.0f, 1.0f) * 32767.0f);
		}
		PX_CUDA_CALLABLE PX_FORCE_INLINE static PxVec3 unpackUnit(const PxI16 in[3])
		{
			const PxReal inv = 1.0f / 32767.0f;
			PxVec3 v(PxReal(in[0]) * inv, PxReal(in[1]) * inv, PxReal(in[2]) * inv);
			const PxReal lenSq = v.magnitudeSquared();
			return (lenSq > 1.0e-12f) ? (v * PxRecipSqrt(lenSq)) : PxVec3(0.0f, 1.0f, 0.0f);
		}
		PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3 getDualForce() const
		{
			return PxVec3(dualForceX, dualForceY, dualForceZ);
		}
		PX_CUDA_CALLABLE PX_FORCE_INLINE void setDualForce(const PxVec3& f)
		{
			dualForceX = f.x; dualForceY = f.y; dualForceZ = f.z;
		}
	}
	PX_ALIGN_SUFFIX(16);
	PX_COMPILE_TIME_ASSERT(sizeof(AvbdGpuWarmEntry) == 96u);

	struct AvbdGpuCounters
	{
		PxU32 numRows;
		PxU32 totalContactBodies;
		PxU32 coloredBodies;
		PxU32 numVertexColors;
		PxU32 overflowCount;
		PxU32 hasDynamicPairs;
		PxU32 velPending;
		PxU32 velStaticBodyCount;
		PxU32 velActiveDynPatches;
		PxU32 velActiveDynRows;
		PxU32 velActiveStaticRows;
		PxU32 velActiveParts;
		PxU32 velHeadParts;
		PxU32 primalHeadColors;
		PxU32 overflow;
		PxU32 invalid;
	};

	struct AvbdGpuSym6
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
	};

	PX_ALIGN_PREFIX(16)
	struct AvbdGpuArtiProxy
	{
		AvbdGpuSym6 respExact;
		AvbdGpuSym6 baseEffMass;
		AvbdGpuSym6 movEffMass;
		AvbdGpuSym6 effMassInvH2;
		PxReal forceBias[6];
		PxReal effScale;
		PxReal baseInvMass;
		PxVec3 baseInvInertia;
		PxU32 hasEffMass;
		PxVec3 fsPos;
		PxU32 applied;
		PxQuat fsRot;
		PxVec3 impLin;
		PxU32 artiIndex;
		PxVec3 impAng;
		PxU32 linkIndex;
		PxVec3 prevFsPos;
		PxReal treeOmega;
		PxQuat prevFsRot;
		PxVec3 reqDp;
		PxU32 pad1;
		PxVec3 reqDth;
		PxU32 pad2;
		PxVec3 dJLin;
		PxU32 loopCount;       // tree root only
		PxVec3 dJAng;
		PxU32 selfContactCount;
	}
	PX_ALIGN_SUFFIX(16);

	PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3 avbdGpuQuatLogWorld(const PxQuat& q0, const PxQuat& q1)
	{
		PxQuat qerr = q1 * q0.getConjugate();
		if (qerr.w < 0.0f)
			qerr = -qerr;
		const PxReal w = PxClamp(qerr.w, -1.0f, 1.0f);
		const PxReal s = PxSqrt(PxMax(0.0f, 1.0f - w * w));
		if (s <= 1.0e-6f)
			return PxVec3(0.0f);
		return PxVec3(qerr.x, qerr.y, qerr.z) * (2.0f * PxAtan2(s, w) / s);
	}

	PX_CUDA_CALLABLE PX_FORCE_INLINE PxQuat avbdGpuExpWorldQuat(const PxVec3& dth)
	{
		const PxReal angle = dth.magnitude();
		if (angle <= 1.0e-8f)
		{
			PxQuat q(0.5f * dth.x, 0.5f * dth.y, 0.5f * dth.z, 1.0f);
			return q.getNormalized();
		}
		const PxReal half = 0.5f * angle;
		const PxReal s = PxSin(half) / angle;
		return PxQuat(dth.x * s, dth.y * s, dth.z * s, PxCos(half)).getNormalized();
	}

	struct IterativeSolveDataAvbd
	{
		PxgBlockConstraintBatch* blockConstraintBatch;
		AvbdGpuLivePose* livePoses;
		AvbdGpuBodyPrimal* bodiesPrimal;
		AvbdGpuBodyCold* bodiesCold;
		AvbdGpuRowPrimal* rowsPrimal;
		AvbdGpuRowCold* rowsCold;
		AvbdGpuDual* duals;
		AvbdGpuVelNormalCoreRO* velNormalCoreRO;
		AvbdGpuVelNormalAngRO* velNormalAngRO;
		AvbdGpuVelTangentRO* velTangentRO;
		AvbdGpuVelStateRW* velStateRW;
		AvbdGpuVelNormalCoreRO* velPackedNormalCoreRO;
		AvbdGpuVelNormalAngRO* velPackedNormalAngRO;
		AvbdGpuVelTangentRO* velPackedTangentRO;
		AvbdGpuVelStateRW* velPackedStateRW;
		Dy::AvbdVelocityPair* velocities;
		AvbdGpuPatchMeta* patchMeta;

		PxU32* bodyRowCounts;
		PxU32* bodyOffsets;
		PxU32* bodyWriteCursors;
		PxU32* bodyRowIndices;
		PxU32* bodyColors;

		PxU32* blockSums;
		PxU32* blockContactCounts;
		PxU32* contactBodies;
		PxU32* colorCounts;
		PxU32* colorRoundCounts;
		PxU32* colorOffsets;
		PxU32* colorCursors;
		PxU32* colorBodies;
		PxU32* overflowBodies;

		PxU32* velBodyHasStatic;
		PxU32* velStaticBodies;
		AvbdGpuSpan* velStaticBodySpans;
		PxU32* velBodyEpoch;
		PxU32* velPartPatchCounts;
		PxU32* velPartRowCounts;
		PxU32* velPartPatchOffsets;
		PxU32* velPartSingleRowBases;
		AvbdGpuSpan* velPartBases;
		PxU32* velPartPatchCursors;
		PxU32* velPartRowCursors;
		AvbdGpuSpan* velPackedPatchSpans;

		PxU32* partitionBatchOffsets;
		const PxgContactManagerInput* cmInputs;
		const PxgShape* gpuShapes;
		const PxNodeIndex* gpuShapeNodes;
		const PxsCachedTransform* gpuTransformCache;
		PxU32* edgeWarmCountPrev;
		PxU32* edgeWarmCountCurr;
		PxU32* edgeWarmClaimed;
		AvbdGpuWarmEntry* edgeWarmPrev;
		AvbdGpuWarmEntry* edgeWarmCurr;
		AvbdGpuCounters* counters;

		// Native GPU articulation unified body-table descriptors.
		PxgArticulationCoreDesc* artiCoreDesc;
		PxU32* artiLinkBase;
		PxU32* artiActiveLinkOffsets;
		PxU32* artiLinkOwner; // packed (activeArtiIdx << 16) | linkId
		AvbdGpuArtiProxy* artiProxies;
		PxU32* artiAnyScaleBoosted;
		PxU32 useFeatherstoneCoupling;

		PxU32 numRigidBodies;
		PxU32 totalBodies;
		PxU32 nbActiveArticulations;
		PxU32 totalArtiLinks;
		PxU32 totalArticulationCapacity;
		PxU32 totalRigidContactBatches;
		PxU32 totalArtiContactBatches;
		PxU32 maxRows;
		PxU32 numGpuCmInputs;
		PxU32 maxEdgeWarm;
		PxU32 maxForceBufferElems;
		PxU32 maxPatchMeta;
		PxU32 bodyOffset;
		PxU32 nbTruePartitions;
		PxU32 totalContactBatches;
		PxU32 maxPositionIterations;
		PxReal beta;
		PxReal bounceThreshold;
		PxReal lengthScale;

		// Unified soft-rigid coupling CSR (Route B).
		AvbdGpuCouplingRow* softCouplingRows;
		AvbdGpuFemAttachRow* softFemAttachRows;
		AvbdCouplingCounters* softCouplingCounters;
		PxU32* softCouplingCounts;
		PxU32* softCouplingOffsets;
		PxU32* softCouplingCursors;
		PxU32* softCouplingRowIds;
		PxU32 softCouplingCapacity;
		PxU32 softFemAttachCapacity;

		// Unified GPU AVBD particle-rigid coupling state.
		struct AvbdGpuParticleContactRow* particleContactRows;
		struct AvbdGpuParticleRigidWrench* particleRigidWrenches;
		PxU32* particleContactCount;
		PxU32* particleDynContactCounter;
		PxU32 particleContactCapacity;

		// Dynamic per-scene runtime configuration & overflow telemetry (P0/P1/P2/P3).
		volatile PxU32* overflowReport;
		PxU32 maxVelocityIterations;
		PxU32 maxPositionIterationsCap;
		PxU32 maxVelocityIterationsCap;
		PxU32 configFlags;
		PxReal penaltyScale;
		PxReal chebyshevRho;
		PxReal particleBoundaryStiffnessScale;
		PxReal particleSplitImpulseThreshold;
		PxReal particleVelocityFilterRatio;
		PxReal particleVelocityFilterScale;
	};

	enum AvbdGpuParticleContactFlags
	{
		eAVBD_PARTICLE_CONTACT_ACTIVE = 1u << 0,
		eAVBD_PARTICLE_CONTACT_DYNAMIC_RIGID = 1u << 1
	};

	// Compact per-contact AVBD particle-primitive row (64 bytes, 16-byte aligned).
	// startAnchor is reconstructed on-the-fly from bodiesCold[bodyId].startPose only when bodyId > 0,
	// and rhoT = rho / Dy::AVBD_CONTACT_CONDITIONING.
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuParticleContactRow
	{
		PxVec3 normal;            // outward unit normal from rigid/static obstacle toward particle
		PxReal gap;               // signed gap at start-of-step poses
		PxVec3 localAnchor;       // contact surface point in rigid start-pose local frame (unused when bodyId == 0)
		PxReal rho;               // normal AL penalty stiffness (N/m)
		PxVec3 dual;              // AL dual force (N): normal + tangential
		PxReal friction;          // Coulomb friction coefficient
		PxU32 bodyId;             // unified AVBD solver body index (0 = static)
		PxU32 particleIdx;        // sorted particle index
		PxU32 sysAndFlags;        // (particleSysId << 4) | (flags & 0xFu)
		PxReal invMassP;          // particle inverse mass

		PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 particleSysId() const { return sysAndFlags >> 4; }
		PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 flags() const { return sysAndFlags & 0xFu; }
	}
	PX_ALIGN_SUFFIX(16);
	PX_COMPILE_TIME_ASSERT(sizeof(AvbdGpuParticleContactRow) == 64u);

	// Compact per-rigid-body aggregated wrench from all incident particle contacts (144 bytes, 16-byte aligned).
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuParticleRigidWrench
	{
		PxReal h[21];             // symmetric upper-triangle 6x6 Hessian (N/m, N, N*m/rad)
		PxReal rhs[6];            // net force (N) and torque (N*m) applied by particles on rigid body at (refP, refQ)
		PxU32 count;              // number of active incident particle contacts
		PxVec3 refP;              // rigid position where (h, rhs) was linearized
		PxU32 pad0;
		PxQuat refQ;              // rigid orientation where (h, rhs) was linearized
	}
	PX_ALIGN_SUFFIX(16);

	enum AvbdGpuParticleFemFlags
	{
		eAVBD_PFEM_ACTIVE = 1u << 0,
		eAVBD_PFEM_IS_VOLUME = 1u << 1
	};

	// Compact per-contact AVBD particle-cloth / particle-softbody row (80 bytes, 16-byte aligned).
	// Barycentric weight[3] is implicit (1 - w0 - w1 - w2 when arity == 4), rhoT = rho / AVBD_CONTACT_CONDITIONING,
	// and invMassP is read directly from the already-loaded p04.w.
	PX_ALIGN_PREFIX(16)
	struct AvbdGpuParticleFemContactRow
	{
		PxVec3 normal;            // outward unit normal from cloth/softbody toward particle
		PxReal gap;               // start-of-step signed gap such that cn = gap + delta.dot(normal)
		PxVec3 dual;              // AL dual force dE/d(delta) (exact Newton's 3rd law)
		PxReal rho;               // exact Schur-eliminated added-mass stiffness (m_p / h^2)
		PxReal weights[3];        // first 3 barycentric weights (4th is 1 - w0 - w1 - w2)
		PxReal friction;          // combined Coulomb friction coefficient
		PxU32 nodes[4];           // cloth local vertex indices OR global volume pool vertex indices
		PxU32 particleIdx;        // sorted particle index
		PxU32 femVertBase;        // flat offset into vertLoads (clothVertBase or totalClothVerts)
		PxU32 sysAndSlot;         // (particleSysId << 16) | (actorSlot & 0xFFFFu)
		PxU32 arityAndFlags;      // (arity & 7u) | (flags << 4)

		PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 particleSysId() const { return sysAndSlot >> 16; }
		PX_CUDA_CALLABLE PX_FORCE_INLINE PxU32 actorSlot() const { return sysAndSlot & 0xFFFFu; }
		PX_CUDA_CALLABLE PX_FORCE_INLINE PxReal weightAt(PxU32 k) const
		{
			return (k < 3u) ? weights[k] : (1.0f - weights[0] - weights[1] - weights[2]);
		}
	}
	PX_ALIGN_SUFFIX(16);
	PX_COMPILE_TIME_ASSERT(sizeof(AvbdGpuParticleFemContactRow) == 80u);

	struct AvbdGpuParticleFemDesc
	{
		PxgParticleSystem* particleSystems;
		PxU32 nbTotalParticleSystems;

		PxgFEMCloth* cloths;
		const SurfaceTable* clothTables;
		const PxU32* clothSlotToActive;
		const PxU32* activeClothVertOffsets;
		const PxU32* activeClothSlots;
		PxU32 nbActiveCloths;
		PxU32 numClothSlots;
		PxU32 totalClothVerts;

		const PxgSoftBody* softBodies;
		const AvbdGlobalVolumePool* volPool;
		PxU32 totalFemVerts;

		const PxgFemOtherContactInfo* clothContactInfos;
		const float4* clothNormalPens;
		const float4* clothBarycentrics;
		const PxU32* clothContactCount;
		PxU32 clothContactCapacity;

		const PxgFemOtherContactInfo* volContactInfos;
		const float4* volNormalPens;
		const float4* volBarycentrics;
		const PxU32* volContactCount;
		PxU32 volContactCapacity;

		const PxsDeformableSurfaceMaterialData* clothMaterials;
		PxU32 clothMaterialCount;
		const PxsDeformableVolumeMaterialData* volMaterials;
		PxU32 volMaterialCount;

		AvbdGpuParticleFemContactRow* rows;
		PxU32* rowCount;
		PxU32 rowCapacity;
		AvbdGpuParticleFemVertLoad* vertLoads;
	};

	struct AvbdGpuPreIntDesc
	{
		PxgSolverBodyData* solverBodyDataPool;
		PxgSolverBodySleepData* solverBodySleepDataPool;
		PxgSolverTxIData* solverTxIDataPool;
		const PxgBodySim* bodySimPool;
		const PxNodeIndex* islandNodeIndices;
		PxAlignedTransform* gTransforms;
		PxVec4* gOutVelocityPool;
		PxU32* solverBodyIndices;
		AvbdGpuLivePose* livePoses;
		AvbdGpuBodyPrimal* bodiesPrimal;
		AvbdGpuBodyCold* bodiesCold;
		PxU32* bodyRowCounts;
		AvbdGpuCounters* counters;
		PxU32* colorCounts;
		PxU32* colorRoundCounts;
		PxU32* velBodyHasStatic;
		PxU32* edgeWarmCountCurr;
		PxU32* edgeWarmClaimed;
		PxU32 offset;
		PxU32 nbSolverBodies;
		PxU32 warmEdges;
		PxReal dt;
		PxVec3 gravity;
		PxU32 pad;
	};
}

#endif
