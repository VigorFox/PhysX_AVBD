// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// ABI mirror of the AVBD host structs. Every struct here must match the
// PhysX C++ layout byte for byte; tools/slang_abi_check.py compares the
// Slang reflection JSON against offsetof/sizeof of the host structs.
//
//   DyAvbdRigidPrediction.h   AvbdPredictionInput, AvbdVelocityLimits,
//                             AvbdInertialMotion, AvbdInertialMetric,
//                             AvbdPredictionResult
//   DyAvbdRigidContactStep.h  AvbdDeviceDual, AvbdDeviceHistory,
//                             AvbdVelocityPair, AvbdVelocityTile,
//                             AvbdVelocityAxis, AvbdVelocityPoint,
//                             AvbdDeviceContact, AvbdInputChunk,
//                             AvbdInputPatch, AvbdContactStepView
//   DyAvbdVelocityContact.h   AvbdMaterialRow, AvbdMaterialResidual
//
// PxVec3/PxQuat/PxMat33/PxTransform are plain 4-byte-aligned aggregates, so
// the mirror uses scalar members with no vector alignment.

#ifndef AVBD_SLANG_ABI_H
#define AVBD_SLANG_ABI_H

// Target selectors. Pass exactly one -D AVBD_TARGET_<X>=1 to slangc. CUDA is
// the default so a plain `slangc -target cuda` keeps working.
#if !defined(AVBD_TARGET_CUDA) && !defined(AVBD_TARGET_METAL) && !defined(AVBD_TARGET_WGSL) && !defined(AVBD_TARGET_HLSL) && !defined(AVBD_TARGET_SPIRV)
#define AVBD_TARGET_CUDA 1
#endif

// Metal and WGSL have no 64-bit float, and Vulkan GPUs without shaderFloat64
// use the AVBD_NO_FLOAT64 SPIR-V fallback. The reference CUDA and f64 SPIR-V /
// HLSL targets evaluate the tangent determinant and Coulomb radius in double.
#if defined(AVBD_TARGET_METAL) || defined(AVBD_TARGET_WGSL) || defined(AVBD_NO_FLOAT64)
#define AVBD_DET float
#else
#define AVBD_DET double
#endif

// Tile workgroup size and shared-memory capacity. The 1024-thread / 24,600 B
// default matches the CUDA cooperative path. WebGPU (256 threads / 16 KB) and
// mobile Vulkan (often 256-512 threads / 16-32 KB) need a smaller tile; pass
// -D AVBD_TILE_THREAD_COUNT=256 -D AVBD_TILE_CAPACITY=256 for those targets.
// A tile larger than the device limit falls back to the multi-pass
// avbdVelocityColor + avbdVelocityCheck path on the host.
#ifndef AVBD_TILE_THREAD_COUNT
#define AVBD_TILE_THREAD_COUNT 1024
#endif
#ifndef AVBD_TILE_CAPACITY
#define AVBD_TILE_CAPACITY 1024
#endif

static const uint AVBD_MAX_U32 = 0xffffffffu;

struct AvbdVec3 { float x; float y; float z; };
struct AvbdQuat { float x; float y; float z; float w; };
struct AvbdMat33 { AvbdVec3 column0; AvbdVec3 column1; AvbdVec3 column2; };
// PxTransformT stores q then p.
struct AvbdTransform { AvbdQuat q; AvbdVec3 p; };

struct AvbdPredictionInput
{
    AvbdVec3 position;
    AvbdQuat rotation;
    AvbdVec3 velocity;
    AvbdVec3 angularVelocity;
    AvbdVec3 inverseInertia;
    float inverseMass;
    float accelerationScale;
};

struct AvbdVelocityLimits
{
    float linearDecay;
    float angularDecay;
    float linearLimitSq;
    float angularLimitSq;
};

struct AvbdInertialMotion
{
    AvbdVec3 target;
    AvbdQuat rotationTarget;
    AvbdVec3 velocity;
    AvbdVec3 angularVelocity;
};

struct AvbdInertialMetric
{
    float massInvH2;
    AvbdMat33 inertiaWorldInvH2;
};

struct AvbdPredictionResult
{
    AvbdInertialMotion motion;
    AvbdInertialMetric metric;
};

struct AvbdDeviceDual
{
    AvbdVec3 force;
    AvbdVec3 penalty;
    uint stick;
};

struct AvbdDeviceHistory
{
    AvbdDeviceDual dual;
    AvbdVec3 t0;
    AvbdVec3 t1;
};

struct AvbdVelocityPair
{
    AvbdVec3 linear;
    AvbdVec3 angular;
};

struct AvbdVelocityTile
{
    uint begin;
    uint end;
    uint colors;
};

struct AvbdVelocityAxis
{
    AvbdVec3 direction;
    AvbdVec3 spin[2];
};

struct AvbdVelocityPoint
{
    AvbdVelocityAxis axes[3];
    AvbdVec3 arms[2];
    AvbdVec3 normalResponse;
    float inverseMass[2];
    float friction;
};

struct AvbdDeviceContact
{
    uint bodies[2];
    AvbdVec3 axes[3];
    AvbdVec3 normalArms[2];
    AvbdVec3 tangentArms[2];
    float offset;
    float normalC0;
    float tangentC0;
    float tangentC1;
    float friction;
    float minForce;
    float restitution;
    float sphereRadius[2];
    uint sphereMask;
    uint fresh;
    uint previous;
    AvbdDeviceDual initial;
    uint padding[2];
};

struct AvbdInputChunk
{
    uint words[4];
};

struct AvbdInputPatch
{
    AvbdInputChunk value;
    uint index;
};

// Solve flags. The host used PxU8 here; WGSL has no 8-bit integer type and
// Slang's WGSL emitter aborts on an 8-bit struct member, so both sides are
// widened to 32 bits. The values are 0/1 either way.
struct AvbdMaterialRow
{
    uint rowIndex;
    AvbdVec3 armA;
    AvbdVec3 armB;
    float positionNormalImpulse;
    float normalImpulse;
    float normalCapacity;
    float tangentImpulse0;
    float tangentImpulse1;
    float normalTarget;
    float normalEffectiveMass;
    float maxNormalImpulse;
    float tangentStep;
    AvbdVec3 tangentInverse;
    uint solveNormal;
    uint solveTangent;
    uint normalLinearOnly;
};

struct AvbdMaterialResidual
{
    float error;
    float scale;
};

// ---------------------------------------------------------------------------
// Portable ABI (S2, five-target export).
//
// The kernels used to take raw device pointers, which only CUDA and SPIR-V can
// express: WGSL has no pointers and no buffer device address, and HLSL/Metal
// reject `&groupshared`. The portable form binds every buffer as a
// `RWStructuredBuffer<T>` member of one `ParameterBlock`, so the same source
// compiles to CUDA, SPIR-V, Metal, HLSL and WGSL:
//
//   * CUDA   -> `__constant__ GlobalParams` holding the buffer pointers
//   * SPIR-V -> one descriptor set
//   * Metal  -> `KernelContext` with a `constant*` per block
//   * HLSL   -> `register(u0..uN)`
//   * WGSL   -> `@group(1) @binding(0..N)`
//
// Atomics must be `Atomic<T>`; the `Interlocked*` intrinsics are gated behind a
// capability WGSL does not declare. Helpers take the block by value - Slang
// inlines the access, so every backend keeps it in a register.
//
// `AvbdUniforms` carries the scalar launch parameters and is the entry-point
// parameter, so it lands in the uniform buffer (group 0 / b0). A kernel that
// needs more scalars takes them as additional non-semantic parameters.

struct AvbdBuffers
{
    RWStructuredBuffer<AvbdPredictionInput> input;
    RWStructuredBuffer<AvbdPredictionResult> output;
    RWStructuredBuffer<AvbdDeviceContact> rows;
    RWStructuredBuffer<uint> offsets;
    RWStructuredBuffer<uint> incidences;
    RWStructuredBuffer<uint> blocks;
    RWStructuredBuffer<AvbdInertialMotion> motion;
    RWStructuredBuffer<AvbdInertialMetric> metric;
    RWStructuredBuffer<AvbdTransform> poses;
    RWStructuredBuffer<AvbdDeviceDual> dual;
    RWStructuredBuffer<Atomic<uint>> invalid;
    RWStructuredBuffer<AvbdDeviceHistory> previous;
    RWStructuredBuffer<AvbdDeviceHistory> next;
    RWStructuredBuffer<AvbdVelocityLimits> limits;
    RWStructuredBuffer<AvbdVelocityPair> velocity;
    RWStructuredBuffer<AvbdVelocityPoint> points;
    RWStructuredBuffer<AvbdMaterialRow> material;
    RWStructuredBuffer<float> impulses;
    RWStructuredBuffer<uint> colorOffsets;
    RWStructuredBuffer<uint> materialOrder;
    RWStructuredBuffer<uint> islandOffsets;
    RWStructuredBuffer<uint> tileLanes;
    RWStructuredBuffer<Atomic<uint>> activeThrough;
    RWStructuredBuffer<AvbdVelocityTile> tiles;
    RWStructuredBuffer<Atomic<uint>> gridSync;
};

ParameterBlock<AvbdBuffers> gAvbd;

struct AvbdUniforms
{
    AvbdVec3 gravity;
    float dt;
    float beta;
    float bounceThreshold;
};

#endif
