// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of CUDA/avbdVolumeRows.cuh + CUDA/avbdSoftRigid.cuh + DyAvbdNodalVolume.h
// (avbdGpuVolumeCoopLaunch).
// Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL (PXG_WGSL) in single-workgroup
// 128-thread mode with zero FP64 hardware or FP64 atomics (soft-rigid accumulators use
// float32 stored in the low 32 bits of each 8-byte slot via CAS atomic add).

#ifndef PXG_SOLVER_AVBD_VOLUME_SLANG_H
#define PXG_SOLVER_AVBD_VOLUME_SLANG_H

static const uint AVBD_VOL_MAX_CONTACTS_PER_TET = 32u;
static const uint AVBD_VOL_MAX_TET_ID = 0xFFFFFu;
static const float AVBD_VOL_EPS_F32 = 1.192092896e-7f;

// ===========================================================================
// Shared pure-math helpers (DyAvbdNodalVolume + volumeRows::supportResponse)
// ===========================================================================

float avbdVolCombineFriction(float a, float b, uint mode)
{
    if (mode == 1u) return min(a, b);
    if (mode == 2u) return a * b;
    if (mode == 3u) return max(a, b);
    return 0.5f * (a + b);
}

bool avbdVolIsNormalized(PxgVec3 v)
{
    const float m2 = pxgMagnitudeSquared(v);
    return avbdIsFiniteF(m2) && abs(m2 - 1.0f) < 1.0e-2f;
}

bool avbdVolVec4IsFinite(PxgVec4 v)
{
    return avbdIsFiniteF(v.x) && avbdIsFiniteF(v.y) && avbdIsFiniteF(v.z) && avbdIsFiniteF(v.w);
}

float avbdVolVec4Get(PxgVec4 v, uint i)
{
    return (i == 0u) ? v.x : ((i == 1u) ? v.y : ((i == 2u) ? v.z : v.w));
}

void avbdVolVec4Set(inout PxgVec4 v, uint i, float val)
{
    if (i == 0u) v.x = val;
    else if (i == 1u) v.y = val;
    else if (i == 2u) v.z = val;
    else v.w = val;
}

bool avbdVolVec3Eq(PxgVec3 a, PxgVec3 b)
{
    return (a.x == b.x) && (a.y == b.y) && (a.z == b.z);
}

PxgVec3 avbdVolSupportResponse(PxgVec3 normal, float gap, float friction, PxgVec3 freeDisp, out bool isStick)
{
    const float dn = pxgDot(normal, freeDisp);
    const float norm = -(gap + dn);
    if (norm <= 0.0f)
    {
        isStick = false;
        return pxgVec3Zero();
    }
    const float radius = friction * norm;
    PxgVec3 tangent = normal * dn - freeDisp;
    const float norm2 = pxgMagnitudeSquared(tangent);
    isStick = (friction > 0.0f && norm2 <= radius * radius);
    if (norm2 > radius * radius)
        tangent = tangent * (radius / sqrt(norm2));
    return normal * norm + tangent;
}

struct AvbdVolSym3
{
    float xx, xy, xz, yy, yz, zz;
};

AvbdVolSym3 avbdVolSym3Zero()
{
    AvbdVolSym3 s;
    s.xx = 0.0f; s.xy = 0.0f; s.xz = 0.0f;
    s.yy = 0.0f; s.yz = 0.0f; s.zz = 0.0f;
    return s;
}

void avbdVolSym3AddOuter(inout AvbdVolSym3 m, PxgVec3 v, float s)
{
    const float sx = v.x * s, sy = v.y * s, sz = v.z * s;
    m.xx += sx * v.x; m.xy += sx * v.y; m.xz += sx * v.z;
    m.yy += sy * v.y; m.yz += sy * v.z; m.zz += sz * v.z;
}

PxgVec3 avbdVolSym3Mul(AvbdVolSym3 m, PxgVec3 v)
{
    return pxgVec3(
        m.xx * v.x + m.xy * v.y + m.xz * v.z,
        m.xy * v.x + m.yy * v.y + m.yz * v.z,
        m.xz * v.x + m.yz * v.y + m.zz * v.z);
}

PxgMat33 avbdVolSym3RightMul(AvbdVolSym3 m, PxgMat33 M)
{
    return pxgMat33(
        M.column0 * m.xx + M.column1 * m.xy + M.column2 * m.xz,
        M.column0 * m.xy + M.column1 * m.yy + M.column2 * m.yz,
        M.column0 * m.xz + M.column1 * m.yz + M.column2 * m.zz);
}

AvbdVolSym3 avbdVolSym3Sub(AvbdVolSym3 a, AvbdVolSym3 b)
{
    AvbdVolSym3 r;
    r.xx = a.xx - b.xx; r.xy = a.xy - b.xy; r.xz = a.xz - b.xz;
    r.yy = a.yy - b.yy; r.yz = a.yz - b.yz; r.zz = a.zz - b.zz;
    return r;
}

bool avbdVolSym3InvertShifted(AvbdVolSym3 m, float mu, out AvbdVolSym3 inv)
{
    inv = avbdVolSym3Zero();
    const float a00 = 1.0f + mu * m.xx, a01 = mu * m.xy, a02 = mu * m.xz;
    const float a11 = 1.0f + mu * m.yy, a12 = mu * m.yz, a22 = 1.0f + mu * m.zz;
    const float c00 = a11 * a22 - a12 * a12;
    const float c01 = a02 * a12 - a01 * a22;
    const float c02 = a01 * a12 - a02 * a11;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(det > 0.0f && avbdIsFiniteF(det)))
        return false;
    const float invDet = 1.0f / det;
    inv.xx = c00 * invDet;
    inv.xy = c01 * invDet;
    inv.xz = c02 * invDet;
    inv.yy = (a00 * a22 - a02 * a02) * invDet;
    inv.yz = (a01 * a02 - a00 * a12) * invDet;
    inv.zz = (a00 * a11 - a01 * a01) * invDet;
    return true;
}

PxgMat33 avbdVolGradient(PxgVec3 shape1, PxgVec3 shape2, PxgVec3 shape3, PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3)
{
    const PxgVec3 a = x1 - x0;
    const PxgVec3 b = x2 - x0;
    const PxgVec3 c = x3 - x0;
    return pxgMat33(
        a * shape1.x + b * shape2.x + c * shape3.x,
        a * shape1.y + b * shape2.y + c * shape3.y,
        a * shape1.z + b * shape2.z + c * shape3.z);
}

PxgMat33 avbdVolCofactor(PxgMat33 F)
{
    return pxgMat33(
        pxgCross(F.column1, F.column2),
        pxgCross(F.column2, F.column0),
        pxgCross(F.column0, F.column1));
}

bool avbdVolStressStepMetrics(
    PxgVec3 shape1, PxgVec3 shape2, PxgVec3 shape3,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3,
    float mu, float lambda, PxgMat33 previous, out PxgMat33 change,
    AvbdVolSym3 At, bool splitNormal, AvbdVolSym3 An, PxgVec3 normal)
{
    change = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
    PxgMat33 R = avbdVolGradient(shape1, shape2, shape3, x0, x1, x2, x3);
    const PxgMat33 C = avbdVolCofactor(R);
    const float J = pxgDot(R.column0, C.column0);
    const float bulk = lambda + mu;
    if (!(J > 0.0f && avbdIsFiniteF(J)))
        return false;
    AvbdVolSym3 Bt;
    if (!avbdVolSym3InvertShifted(At, mu, Bt))
        return false;
    const float cScale = bulk * (J - 1.0f) - mu;
    R.column0 = R.column0 * mu + C.column0 * cScale - previous.column0;
    R.column1 = R.column1 * mu + C.column1 * cScale - previous.column1;
    R.column2 = R.column2 * mu + C.column2 * cScale - previous.column2;
    PxgMat33 D = avbdVolSym3RightMul(Bt, R);
    PxgMat33 G = avbdVolSym3RightMul(Bt, C);
    PxgVec3 dca = pxgVec3Zero();
    if (splitNormal)
    {
        AvbdVolSym3 Bn;
        if (!avbdVolSym3InvertShifted(An, mu, Bn))
            return false;
        const AvbdVolSym3 diff = avbdVolSym3Sub(Bn, Bt);
        const PxgVec3 cn = pxgVec3(pxgDot(C.column0, normal), pxgDot(C.column1, normal), pxgDot(C.column2, normal));
        const PxgVec3 rn = pxgVec3(pxgDot(R.column0, normal), pxgDot(R.column1, normal), pxgDot(R.column2, normal));
        const PxgVec3 dr = avbdVolSym3Mul(diff, rn);
        const PxgVec3 dg = avbdVolSym3Mul(diff, cn);
        D.column0 += normal * dr.x; D.column1 += normal * dr.y; D.column2 += normal * dr.z;
        G.column0 += normal * dg.x; G.column1 += normal * dg.y; G.column2 += normal * dg.z;
        dca = avbdVolSym3Mul(avbdVolSym3Sub(An, At), cn);
    }
    const PxgVec3 ca0 = C.column0 * At.xx + C.column1 * At.xy + C.column2 * At.xz + normal * dca.x;
    const PxgVec3 ca1 = C.column0 * At.xy + C.column1 * At.yy + C.column2 * At.yz + normal * dca.y;
    const PxgVec3 ca2 = C.column0 * At.xz + C.column1 * At.yz + C.column2 * At.zz + normal * dca.z;
    const float caG = pxgDot(ca0, G.column0) + pxgDot(ca1, G.column1) + pxgDot(ca2, G.column2);
    const float denom = 1.0f + bulk * caG;
    if (!(denom > 0.0f && avbdIsFiniteF(denom)))
        return false;
    const float caD = pxgDot(ca0, D.column0) + pxgDot(ca1, D.column1) + pxgDot(ca2, D.column2);
    const float alpha = bulk * caD / denom;
    change.column0 = D.column0 - G.column0 * alpha;
    change.column1 = D.column1 - G.column1 * alpha;
    change.column2 = D.column2 - G.column2 * alpha;
    return avbdIsFiniteV3(change.column0) && avbdIsFiniteV3(change.column1) && avbdIsFiniteV3(change.column2);
}

bool avbdVolPath(
    PxgVec3 shape1, PxgVec3 shape2, PxgVec3 shape3,
    PxgVec3 s0, PxgVec3 s1, PxgVec3 s2, PxgVec3 s3,
    PxgVec3 e0, PxgVec3 e1, PxgVec3 e2, PxgVec3 e3)
{
    const float inverseDet = pxgDot(shape1, pxgCross(shape2, shape3));
    PxgVec3 ed00 = s1 - s0, ed01 = s2 - s0, ed02 = s3 - s0;
    PxgVec3 ed10 = e1 - e0, ed11 = e2 - e0, ed12 = e3 - e0;
    float product = 1.0f;
    product *= max(abs(ed00.x) + abs(ed00.y) + abs(ed00.z), abs(ed10.x) + abs(ed10.y) + abs(ed10.z));
    product *= max(abs(ed01.x) + abs(ed01.y) + abs(ed01.z), abs(ed11.x) + abs(ed11.y) + abs(ed11.z));
    product *= max(abs(ed02.x) + abs(ed02.y) + abs(ed02.z), abs(ed12.x) + abs(ed12.y) + abs(ed12.z));

    float coeff[4];
    coeff[0] = 0.0f; coeff[1] = 0.0f; coeff[2] = 0.0f; coeff[3] = 0.0f;
    for (uint a = 0u; a < 2u; ++a)
    {
        const PxgVec3 va = (a == 0u) ? ed00 : ed10;
        for (uint b = 0u; b < 2u; ++b)
        {
            const PxgVec3 vb = (b == 0u) ? ed01 : ed11;
            for (uint c = 0u; c < 2u; ++c)
            {
                const PxgVec3 vc = (c == 0u) ? ed02 : ed12;
                coeff[a + b + c] += pxgDot(va, pxgCross(vb, vc)) * inverseDet;
            }
        }
    }
    coeff[1] /= 3.0f;
    coeff[2] /= 3.0f;
    const float roundoff = 64.0f * AVBD_VOL_EPS_F32 * product * abs(inverseDet);
    const float minimum = min(0.05f, coeff[0]);
    for (uint i = 0u; i < 4u; ++i)
    {
        if (!avbdIsFiniteF(coeff[i]) || !(coeff[i] > roundoff) || coeff[i] < minimum - roundoff)
            return false;
    }
    return true;
}

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

// Exact x64 MSVC ABI mirrors (verified via offsetof probe):
//   AvbdSoftRigidAccum       = 304B (rhs[6] double@0, h[21] double@48, touched@216)
//   AvbdNodalVolumeElement   = 72B  (shape[4]@0, volume@48, nodes[4]@52, inverseDet@68)
//   AvbdVolumeContact        = 104B
//   AvbdVolumeNp             = 64B
//   AvbdVolumeTable          = 272B
//   PxgSoftBody              = 432B (raw byte-offset accessors)

struct AvbdSoftRigidAccumSpv
{
    uint rhsWords[12]; // 0..47 (float32 stored in even words rhsWords[i*2])
    uint hWords[42];   // 48..215 (float32 stored in even words hWords[i*2])
    uint touched;      // 216
    uint pad;          // 220
    float subStartP[3];  // 224
    float subStartQ[4];  // 236
    float subTargetP[3]; // 252
    float subTargetQ[4]; // 264
    float subVelLin[3];  // 280
    float subVelAng[3];  // 292
}; // 304

struct AvbdNodalVolumeElementSpv
{
    PxgVec3 shape[4]; // 0..47
    float volume;     // 48
    uint nodes[4];    // 52..67
    float inverseDet; // 68
}; // 72

struct AvbdVolumeContactSpv
{
    PxgVec3 normal;      // 0
    float gap;           // 12
    PxgVec4 weights;     // 16
    PxgVec3 reaction;    // 32
    float friction;      // 44
    uint next;           // 48
    uint vertex;         // 52
    PxgVec3 localArm;    // 56
    uint body;           // 68
    PxgVec3 startPoint;  // 72
    float rigidMobility; // 84
    PxgVec3 rigidDisp;   // 88
    uint isDynamic;      // 100
}; // 104

struct AvbdFemOtherContactInfoSpv
{
    PxgNodeIndex pairInd0;         // 0
    uint pairInd1;                 // 8
    uint rigidMatInd_isInCollision;// 12
}; // 16

struct AvbdVolumeNpSpv
{
    AvbdFemOtherContactInfoSpv* info; // 0
    float4* points;                   // 8
    float4* normals;                  // 16
    float4* barycentrics;             // 24
    uint8_t* rigidMaterials;          // 32 (stride 24B: dynFric@0, combineMode u8@18)
    uint8_t* volumeMaterials;         // 40 (stride 32B: dynFric@8)
    uint rigidMaterialCount;          // 48
    uint volumeMaterialCount;         // 52
    uint capacity;                    // 56
    uint pad;                         // 60
}; // 64

struct AvbdVolumeTableSpv
{
    AvbdNodalVolumeElementSpv* elements; // 0
    uint* colors;                        // 8
    PxgMat33* stress;                    // 16
    PxgVec3* motion;                     // 24
    uint slot;                           // 32
    uint count;                          // 36
    uint rows;                           // 40
    uint nbColors;                       // 44
    float mu;                            // 48
    float lambda;                        // 52
    PxgVec3 gravity;                     // 56
    uint padG;                           // 68
    uint* rigidContacts;                 // 72
    uint* volumeContacts;                // 80
    AvbdVolumeNpSpv np;                  // 88..151
    uint* tetColors;                     // 152
    uint* tetToSorted;                   // 160
    AvbdVolumeContactSpv* contacts;      // 168
    uint* heads;                         // 176
    uint* activeTets;                    // 184
    uint* activeCounts;                  // 192
    uint* stats;                         // 200
    uint* support;                       // 208
    uint* activeVertices;                // 216
    uint* invalid;                       // 224
    uint* failure;                       // 232
    uint* solverIndices;                 // 240
    AvbdSoftRigidAccumSpv* rigidAccum;   // 248
    uint* dynamicCount;                  // 256
    uint numRigidBodies;                 // 264
    uint hasJoints;                      // 268
}; // 272

struct AvbdSoftBodyViewSpv
{
    float4* posInvMass;        // @64
    uint4* simTetIndices;      // @80
    float4* simVelInvMass;     // @88
    float4* simPosInvMass;     // @96
    float4* vertsBaryGM;       // @216
    uint* vertsRemapGM;        // @224
    uint16_t* materialIndices; // @296
    uint numVerts;             // @364
    uint numVertsGM;           // @372
    uint numTetsGM;            // @376
};

uint64_t avbdVolSpvLdU64(uint8_t* p, uint off) { return *(uint64_t*)(p + off); }

AvbdSoftBodyViewSpv avbdVolLoadSoftBodySpv(uint8_t* softBodiesBase, uint slot)
{
    uint8_t* b = softBodiesBase + uint64_t(slot) * 432ull;
    AvbdSoftBodyViewSpv v;
    v.posInvMass = (float4*)avbdVolSpvLdU64(b, 64u);
    v.simTetIndices = (uint4*)avbdVolSpvLdU64(b, 80u);
    v.simVelInvMass = (float4*)avbdVolSpvLdU64(b, 88u);
    v.simPosInvMass = (float4*)avbdVolSpvLdU64(b, 96u);
    v.vertsBaryGM = (float4*)avbdVolSpvLdU64(b, 216u);
    v.vertsRemapGM = (uint*)avbdVolSpvLdU64(b, 224u);
    v.materialIndices = (uint16_t*)avbdVolSpvLdU64(b, 296u);
    v.numVerts = avbdSpvLdU32(b, 364u);
    v.numVertsGM = avbdSpvLdU32(b, 372u);
    v.numTetsGM = avbdSpvLdU32(b, 376u);
    return v;
}

void avbdVolZeroAccumBodySpv(AvbdSoftRigidAccumSpv* accum, uint b, bool clearTouched)
{
    for (uint i = 0u; i < 6u; ++i)
        accum[b].rhsWords[i * 2u] = 0u;
    for (uint i = 0u; i < 21u; ++i)
        accum[b].hWords[i * 2u] = 0u;
    if (clearTouched)
    {
        accum[b].touched = 0u;
        accum[b].pad = 0u;
    }
}

void avbdVolZeroAccumSpv(AvbdSoftRigidAccumSpv* accum, uint numRigidBodies, uint tid, bool clearTouched)
{
    if (uint64_t(accum) == 0ull)
        return;
    for (uint b = tid; b < numRigidBodies; b += 128u)
        avbdVolZeroAccumBodySpv(accum, b, clearTouched);
}

void avbdVolAtomicAccumContactSpv(AvbdSoftRigidAccumSpv* acc, PxgVec3 fOnRigid, PxgVec3 rArm, PxgVec3 n, float kn, float kt)
{
    const PxgVec3 tau = pxgCross(rArm, fOnRigid);
    avbdAtomicAddF32Spv(&acc->rhsWords[0], fOnRigid.x);
    avbdAtomicAddF32Spv(&acc->rhsWords[2], fOnRigid.y);
    avbdAtomicAddF32Spv(&acc->rhsWords[4], fOnRigid.z);
    avbdAtomicAddF32Spv(&acc->rhsWords[6], tau.x);
    avbdAtomicAddF32Spv(&acc->rhsWords[8], tau.y);
    avbdAtomicAddF32Spv(&acc->rhsWords[10], tau.z);

    if (kn > 0.0f || kt > 0.0f)
    {
        float localH[21];
        for (uint i = 0u; i < 21u; ++i)
            localH[i] = 0.0f;
        PxgVec3 t0, t1;
        avbdOrthonormalBasis(n, t0, t1);
        for (uint ax = 0u; ax < 3u; ++ax)
        {
            const float kVal = (ax == 0u) ? kn : kt;
            if (!(kVal > 0.0f))
                continue;
            const PxgVec3 u = (ax == 0u) ? n : ((ax == 1u) ? t0 : t1);
            const PxgVec3 w = pxgCross(rArm, u);
            float jv[6];
            jv[0] = u.x; jv[1] = u.y; jv[2] = u.z;
            jv[3] = w.x; jv[4] = w.y; jv[5] = w.z;
            for (uint a = 0u; a < 6u; ++a)
            {
                const float kJa = kVal * jv[a];
                for (uint c = a; c < 6u; ++c)
                    localH[avbdSymIdx(a, c)] += kJa * jv[c];
            }
        }
        for (uint i = 0u; i < 21u; ++i)
        {
            if (localH[i] != 0.0f)
                avbdAtomicAddF32Spv(&acc->hWords[i * 2u], localH[i]);
        }
    }
    pxgAtomicExch(&acc->touched, 1u);
}

void avbdVolSolveCoupledRigidBodySpv(AvbdIterativeSolveData iter, AvbdSoftRigidAccumSpv* accum, uint b)
{
    AvbdGpuLivePose* poses = iter.livePoses;
    if (accum[b].touched == 0u)
        return;
    const AvbdGpuLivePose lp = poses[b];
    if (lp.isDynamic == 0u)
        return;
    const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
    PxgTransform pose;
    pose.p = lp.p;
    pose.q = lp.q;

    float h[21];
    float rhs[6];
    for (uint i = 0u; i < 21u; ++i)
        h[i] = asfloat(accum[b].hWords[i * 2u]);

    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
        (b - iter.numRigidBodies) < iter.totalArtiLinks &&
        iter.artiProxies[b - iter.numRigidBodies].hasEffMass != 0u)
    {
        AvbdGpuArtiProxy* proxy = &iter.artiProxies[b - iter.numRigidBodies];
        const PxgVec3 dpF = pose.p - bp.target;
        const PxgVec3 dthF = avbdGpuQuatLogWorld(bp.rotationTarget, pose.q);
        float xv[6];
        xv[0] = dpF.x; xv[1] = dpF.y; xv[2] = dpF.z;
        xv[3] = dthF.x; xv[4] = dthF.y; xv[5] = dthF.z;
        for (uint rr = 0u; rr < 6u; ++rr)
        {
            float gr = proxy->forceBias[rr];
            for (uint cc = 0u; cc < 6u; ++cc)
            {
                const float mrc = proxy->effMassInvH2[rr * 6u + cc];
                gr += mrc * xv[cc];
                if (cc >= rr)
                    h[avbdSymIdx(rr, cc)] += mrc;
            }
            rhs[rr] = -gr + asfloat(accum[b].rhsWords[rr * 2u]);
        }
    }
    else
    {
        const PxgMat33 inertia = pxgMat33(
            pxgVec3(bp.i00, bp.i01, bp.i02),
            pxgVec3(bp.i01, bp.i11, bp.i12),
            pxgVec3(bp.i02, bp.i12, bp.i22));
        const AvbdEmbedRotPotential rot = avbdEmbedRotationInertialPotential(bp.rotationTarget, pose.q, inertia);
        const float mH2 = bp.massInvH2;
        rhs[0] = -(pose.p.x - bp.target.x) * mH2 + asfloat(accum[b].rhsWords[0]);
        rhs[1] = -(pose.p.y - bp.target.y) * mH2 + asfloat(accum[b].rhsWords[2]);
        rhs[2] = -(pose.p.z - bp.target.z) * mH2 + asfloat(accum[b].rhsWords[4]);
        rhs[3] = -rot.gradient.x + asfloat(accum[b].rhsWords[6]);
        rhs[4] = -rot.gradient.y + asfloat(accum[b].rhsWords[8]);
        rhs[5] = -rot.gradient.z + asfloat(accum[b].rhsWords[10]);

        h[avbdSymIdx(0u, 0u)] += mH2;
        h[avbdSymIdx(1u, 1u)] += mH2;
        h[avbdSymIdx(2u, 2u)] += mH2;
        h[avbdSymIdx(3u, 3u)] += rot.gn00;
        h[avbdSymIdx(3u, 4u)] += rot.gn01;
        h[avbdSymIdx(3u, 5u)] += rot.gn02;
        h[avbdSymIdx(4u, 4u)] += rot.gn11;
        h[avbdSymIdx(4u, 5u)] += rot.gn12;
        h[avbdSymIdx(5u, 5u)] += rot.gn22;
    }

    const uint rowCnt = iter.bodyRowCounts[b];
    const uint cBegin = (rowCnt > 0u) ? iter.bodyOffsets[b] : 0u;
    const uint cEnd = (rowCnt > 0u) ? iter.bodyOffsets[b + 1u] : 0u;
    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = iter.bodyRowIndices[slot];
        const AvbdGpuRowPrimal row = iter.rowsPrimal[rowIdx];
        const AvbdGpuDual dual = iter.duals[rowIdx];
        const PxgVec3 t1 = pxgCross(row.n, row.t0);
        bool stick = false;
        const PxgVec3 f = avbdRowForceSpv(row, dual, avbdRowCoordinatesSpv(poses, row, t1), stick);

        const bool side = (row.bodyB == b);
        const uint numAxes = (row.friction > 0.0f) ? 3u : 1u;
        const PxgVec3 localNArm = side ? row.normalArmB : row.normalArmA;
        const PxgVec3 normalArm = ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u)
            ? pxgVec3Zero() : pxgQuatRotate(pose.q, localNArm);
        const PxgVec3 tangentArm = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u)
            ? pxgQuatRotate(pose.q, localNArm)
            : pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);
        for (uint axis = 0u; axis < numAxes; ++axis)
        {
            const PxgVec3 axVec = (axis == 0u) ? row.n : ((axis == 1u) ? row.t0 : t1);
            const PxgVec3 v = side ? -axVec : axVec;
            const PxgVec3 w = pxgCross((axis != 0u) ? tangentArm : normalArm, v);
            float jv[6];
            jv[0] = v.x; jv[1] = v.y; jv[2] = v.z;
            jv[3] = w.x; jv[4] = w.y; jv[5] = w.z;
            const float pen = (axis == 0u) ? dual.penalty.x : ((axis == 1u) ? dual.penalty.y : dual.penalty.z);
            const float fAxis = pxgGet(f, axis);
            for (uint a = 0u; a < 6u; ++a)
            {
                rhs[a] -= jv[a] * fAxis;
                const float penJa = pen * jv[a];
                for (uint k = a; k < 6u; ++k)
                    h[avbdSymIdx(a, k)] += penJa * jv[k];
            }
        }
    }

    float xSol[6];
    if (!avbdEmbedLdlt6(h, rhs, bp.lockFlags, xSol))
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], 1u);
        return;
    }
    PxgVec3 dp = pxgVec3(xSol[0], xSol[1], xSol[2]);
    PxgVec3 dth = pxgVec3(xSol[3], xSol[4], xSol[5]);
    const float angMag = pxgMagnitude(dth);
    if (angMag > 0.5f)
    {
        const float sc = 0.5f / angMag;
        dp *= sc;
        dth *= sc;
    }
    avbdEmbedApplyDelta(pose, dp, dth);
    if (avbdTransformIsFinite(pose))
    {
        poses[b].p = pose.p;
        poses[b].q = pose.q;
    }
    else
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], 1u);
    }
}

void avbdVolSolveCoupledRigidsSpv(AvbdIterativeSolveData iter, AvbdSoftRigidAccumSpv* accum, uint numRigidBodies, uint tid)
{
    if (uint64_t(accum) == 0ull)
        return;
    for (uint b = 1u + tid; b < numRigidBodies; b += 128u)
        avbdVolSolveCoupledRigidBodySpv(iter, accum, b);
}

void avbdVolCommitCoupledRigidBodySpv(AvbdIterativeSolveData iter, AvbdSoftRigidAccumSpv* accum,
    uint b, uint hasJoints, float invDt)
{
    if (accum[b].touched == 0u)
        return;
    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies)
        return;
    const AvbdGpuLivePose lp = iter.livePoses[b];
    if (lp.isDynamic == 0u)
        return;
    AvbdGpuBodyCold bc = iter.bodiesCold[b];
    const PxgVec3 vLin = avbdMaskLockedLinear((lp.p - bc.startPose.p) * invDt, bc.lockFlags);
    const PxgVec3 vAng = avbdMaskLockedAngular(avbdEmbedQuatDeltaApply(bc.startPose.q, lp.q) * invDt, bc.lockFlags);
    if (hasJoints != 0u)
    {
        iter.bodiesPrimal[b].target = lp.p;
        iter.bodiesPrimal[b].rotationTarget = lp.q;
        bc.velocity = vLin;
        bc.angularVelocity = vAng;
        iter.bodiesCold[b] = bc;
    }
    else
    {
        iter.bodiesCold[b].pairLane = 1u;
        AvbdVelocityPair vp;
        vp.linear = vLin;
        vp.angular = vAng;
        iter.velocities[b] = vp;
    }
}

void avbdVolCommitCoupledRigidsSpv(AvbdIterativeSolveData iter, AvbdSoftRigidAccumSpv* accum,
    uint numRigidBodies, uint hasJoints, float invDt, bool failed, uint tid)
{
    if (uint64_t(accum) == 0ull)
        return;
    if (failed)
    {
        if (tid == 0u)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], 2u);
        return;
    }

    for (uint b = 1u + tid; b < numRigidBodies; b += 128u)
    {
        if (accum[b].touched == 0u)
            continue;
        if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies)
            continue;
        const AvbdGpuLivePose lp = iter.livePoses[b];
        if (lp.isDynamic == 0u)
            continue;
        AvbdGpuBodyCold bc = iter.bodiesCold[b];
        const PxgVec3 vLin = avbdMaskLockedLinear((lp.p - bc.startPose.p) * invDt, bc.lockFlags);
        const PxgVec3 vAng = avbdMaskLockedAngular(avbdEmbedQuatDeltaApply(bc.startPose.q, lp.q) * invDt, bc.lockFlags);
        if (hasJoints != 0u)
        {
            iter.bodiesPrimal[b].target = lp.p;
            iter.bodiesPrimal[b].rotationTarget = lp.q;
            bc.velocity = vLin;
            bc.angularVelocity = vAng;
            iter.bodiesCold[b] = bc;
        }
        else
        {
            iter.bodiesCold[b].pairLane = 1u;
            AvbdVelocityPair vp;
            vp.linear = vLin;
            vp.angular = vAng;
            iter.velocities[b] = vp;
        }
    }
    pxgStorageGroupBarrier();

    if (hasJoints == 0u)
    {
        const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
        for (uint r = tid; r < numRows; r += 128u)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
            const uint bA = row.bodyA;
            const uint bB = row.bodyB;
            const bool dynA = (bA < iter.totalBodies) && (iter.livePoses[bA].isDynamic != 0u);
            const bool dynB = (bB < iter.totalBodies) && (iter.livePoses[bB].isDynamic != 0u);
            const bool coupledA = dynA && (iter.bodiesCold[bA].pairLane != 0u);
            const bool coupledB = dynB && (iter.bodiesCold[bB].pairLane != 0u);
            if ((coupledA || coupledB) && (!dynA || coupledA) && (!dynB || coupledB))
                iter.rowsPrimal[r].flags |= AVBD_GPU_ROW_COUPLED_JOINT;
        }
        pxgStorageGroupBarrier();
    }
}

void avbdVolRefreshDynamicRowsSpv(AvbdVolumeTableSpv t, AvbdIterativeSolveData iter, uint tid)
{
    const uint n = min(*t.rigidContacts, t.np.capacity);
    for (uint i = tid; i < n; i += 128u)
    {
        AvbdVolumeContactSpv row = t.contacts[i];
        if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
            continue;
        const AvbdGpuLivePose lp = iter.livePoses[row.body];
        t.contacts[i].rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localArm)) - row.startPoint;
    }
}

void avbdVolAccumDynamicRowSpv(AvbdVolumeTableSpv t, AvbdIterativeSolveData iter,
    AvbdVolumeContactSpv row, float mobSoft, PxgVec3 softDisp, float invDt2)
{
    const AvbdGpuLivePose lp = iter.livePoses[row.body];
    const PxgVec3 rArm = pxgQuatRotate(lp.q, row.localArm);
    const PxgVec3 rigidDisp = (lp.p + rArm) - row.startPoint;
    const PxgVec3 rel = softDisp - rigidDisp;
    const float dn = pxgDot(row.normal, rel);
    const float penGap = row.gap + dn;
    const float mobTot = max(1.0e-9f, mobSoft + row.rigidMobility);
    const float kn = invDt2 / mobTot;
    const PxgVec3 dualSoft = row.reaction * invDt2;
    const float dualN = pxgDot(row.normal, dualSoft);
    const float fnOnSoft = max(0.0f, dualN - kn * penGap);
    const PxgVec3 slip = rel - row.normal * dn;
    const PxgVec3 dualT = dualSoft - row.normal * dualN;
    const float kt = kn / AVBD_CONTACT_CONDITIONING;
    PxgVec3 ftOnSoft = dualT - slip * kt;
    const float ftMag = pxgMagnitude(ftOnSoft);
    const float cap = row.friction * fnOnSoft;
    const float scale = (ftMag > cap && ftMag > 0.0f) ? (cap / ftMag) : 1.0f;
    ftOnSoft *= scale;
    const PxgVec3 fOnRigid = -(row.normal * fnOnSoft + ftOnSoft);
    const float sn = (fnOnSoft > 0.0f) ? kn : 0.0f;
    const float st = (cap > 0.0f) ? (kt * scale) : 0.0f;
    avbdVolAtomicAccumContactSpv(&t.rigidAccum[row.body], fOnRigid, rArm, row.normal, sn, st);
}

void avbdVolAccumulateDynamicRigidsSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b,
    AvbdIterativeSolveData iter, float dt, uint tid)
{
    const float invDt2 = 1.0f / (dt * dt);
    const uint activeMask = t.activeCounts[t.nbColors];
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = t.activeCounts[c];
        for (uint k = tid; k < nActive; k += 128u)
        {
            const uint sortedTet = t.activeTets[t.colors[c] + k];
            const AvbdNodalVolumeElementSpv elem = t.elements[sortedTet];
            uint ci = t.heads[sortedTet];
            for (uint cj = 0u; ci != PXG_MAX_U32 && cj < AVBD_VOL_MAX_CONTACTS_PER_TET; ++cj)
            {
                const AvbdVolumeContactSpv row = t.contacts[ci];
                ci = row.next;
                if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
                    continue;
                float mobSoft = 0.0f;
                PxgVec3 softDisp = pxgVec3Zero();
                for (uint a = 0u; a < 4u; ++a)
                {
                    const float w = avbdVolVec4Get(row.weights, a);
                    const uint vIdx = elem.nodes[a];
                    mobSoft += b.simPosInvMass[vIdx].w * w * w;
                    softDisp += t.motion[vIdx] * w;
                }
                avbdVolAccumDynamicRowSpv(t, iter, row, mobSoft, softDisp, invDt2);
            }
        }
    }

    const uint vCount = t.activeCounts[t.nbColors + 1u];
    for (uint k = tid; k < vCount; k += 128u)
    {
        const uint v = t.activeVertices[k];
        const AvbdVolumeContactSpv row = t.contacts[t.support[v]];
        if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
            continue;
        avbdVolAccumDynamicRowSpv(t, iter, row, b.simPosInvMass[v].w, t.motion[v], invDt2);
    }
}

void avbdVolProjectTetContactsSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, uint sortedTet, uint passes)
{
    const AvbdNodalVolumeElementSpv elem = t.elements[sortedTet];
    float invM[4];
    PxgVec3 m[4];
    for (uint a = 0u; a < 4u; ++a)
    {
        invM[a] = b.simPosInvMass[elem.nodes[a]].w;
        m[a] = t.motion[elem.nodes[a]];
    }
    for (uint pass = 0u; pass < passes; ++pass)
    {
        uint i = t.heads[sortedTet];
        for (uint j = 0u; i != PXG_MAX_U32 && j < AVBD_VOL_MAX_CONTACTS_PER_TET; ++j)
        {
            AvbdVolumeContactSpv row = t.contacts[i];
            float mobility = 0.0f;
            PxgVec3 disp = pxgVec3Zero();
            float coeff[4];
            for (uint a = 0u; a < 4u; ++a)
            {
                const float w = avbdVolVec4Get(row.weights, a);
                coeff[a] = invM[a] * w;
                mobility += coeff[a] * w;
                disp += m[a] * w;
            }
            const uint curIdx = i;
            i = row.next;
            if (mobility == 0.0f)
            {
                if (row.gap + pxgDot(row.normal, disp) < 0.0f)
                    pxgAtomicOr(t.invalid, 4u);
                continue;
            }
            const PxgVec3 freeDisp = (disp - row.rigidDisp) - row.reaction * mobility;
            bool stick = false;
            const PxgVec3 nextR = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick) / mobility;
            const PxgVec3 delta = nextR - row.reaction;
            t.contacts[curIdx].reaction = nextR;
            for (uint a = 0u; a < 4u; ++a)
                m[a] += delta * coeff[a];
        }
        if (pass == 0u && i != PXG_MAX_U32)
            pxgAtomicOr(t.invalid, 16u);
    }
    for (uint a = 0u; a < 4u; ++a)
        t.motion[elem.nodes[a]] = m[a];
}

void avbdVolCompileContactsSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b,
    AvbdIterativeSolveData iter, uint count, uint tid)
{
    if (count > t.np.capacity || b.numTetsGM != t.rows || b.numVertsGM != t.count)
    {
        if (tid == 0u) pxgAtomicOr(t.invalid, 16u);
        return;
    }
    if (tid == 0u && uint64_t(t.stats) != 0ull)
    {
        pxgAtomicAdd(&t.stats[0], 1u);
        pxgAtomicAdd(&t.stats[1], count);
        pxgAtomicMax(&t.stats[3], count);
    }
    for (uint i = tid; i < count; i += 128u)
    {
        AvbdVolumeContactSpv row = t.contacts[i];
        row.next = PXG_MAX_U32;
        row.body = 0u;
        row.isDynamic = 0u;
        row.rigidMobility = 0.0f;
        row.rigidDisp = pxgVec3Zero();
        row.localArm = pxgVec3Zero();
        row.startPoint = pxgVec3Zero();
        t.contacts[i] = row;

        const AvbdFemOtherContactInfoSpv info = t.np.info[i];
        const PxgNodeIndex node = info.pairInd0;
        const uint key = info.pairInd1;
        const uint origTet = key & AVBD_VOL_MAX_TET_ID;
        const uint sbId = key >> 20u;
        if (sbId != t.slot)
        {
            pxgAtomicOr(t.invalid, 1u);
            continue;
        }
        if (pxgNodeIndexIsArticulation(node) &&
            (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull))
        {
            pxgAtomicOr(t.invalid, 1u);
            continue;
        }
        if (origTet == AVBD_VOL_MAX_TET_ID)
            continue;
        const uint rigidMatIdx = info.rigidMatInd_isInCollision & 0x7FFFFFFFu;
        const uint volMatIdx = uint(b.materialIndices[origTet]);
        if (origTet >= t.rows || rigidMatIdx >= t.np.rigidMaterialCount || volMatIdx >= t.np.volumeMaterialCount)
        {
            pxgAtomicOr(t.invalid, 32u);
            continue;
        }
        const float4 n4 = t.np.normals[i];
        const float4 p4 = t.np.points[i];
        const float4 bc4 = t.np.barycentrics[i];
        const float rigidFric = avbdSpvLdF32(t.np.rigidMaterials, rigidMatIdx * 24u + 0u);
        const uint fricMode = avbdSpvLdU8(t.np.rigidMaterials, rigidMatIdx * 24u + 18u);
        const float volFric = avbdSpvLdF32(t.np.volumeMaterials, volMatIdx * 32u + 8u);

        row.weights = pxgVec4(bc4.x, bc4.y, bc4.z, bc4.w);
        row.normal = pxgVec3(n4.x, n4.y, n4.z);
        row.gap = n4.w - p4.w;
        row.friction = avbdVolCombineFriction(rigidFric, volFric, fricMode);
        row.reaction = pxgVec3Zero();
        const PxgVec3 pWorld = pxgVec3(p4.x, p4.y, p4.z);

        if (!avbdVolIsNormalized(row.normal) || !avbdVolVec4IsFinite(row.weights) ||
            abs(bc4.x + bc4.y + bc4.z + bc4.w - 1.0f) > 1.0e-4f || !avbdIsFiniteF(row.gap) ||
            !avbdIsFiniteF(row.friction) || row.friction < 0.0f || !avbdIsFiniteV3(pWorld))
        {
            pxgAtomicOr(t.invalid, 32u);
            t.contacts[i] = row;
            continue;
        }

        if (pxgNodeIndexIsStaticBody(node))
        {
            const float roundoff = 32.0f * AVBD_VOL_EPS_F32 * (1.0f + pxgMagnitude(pWorld));
            if (n4.w < -roundoff)
            {
                pxgAtomicOr(t.invalid, 1u);
                t.contacts[i] = row;
                continue;
            }
        }
        else
        {
            uint rb = 0u;
            const uint nid = pxgNodeIndexId(node);
            if (pxgNodeIndexIsArticulation(node))
            {
                const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[nid].articulationRemapId;
                if (artiRemapId < iter.totalArticulationCapacity)
                {
                    const uint base = iter.artiLinkBase[artiRemapId];
                    if (base != 0xFFFFFFFFu)
                        rb = base + pxgNodeIndexArticulationLinkId(node);
                }
            }
            else if (uint64_t(t.solverIndices) != 0ull)
            {
                rb = t.solverIndices[nid];
            }
            if (rb == 0u || rb >= t.numRigidBodies)
            {
                pxgAtomicOr(t.invalid, 1u);
                t.contacts[i] = row;
                continue;
            }
            if (n4.w < -0.25f)
            {
                pxgAtomicOr(t.invalid, 1u);
                t.contacts[i] = row;
                continue;
            }
            const AvbdGpuBodyCold bcBody = iter.bodiesCold[rb];
            const AvbdGpuLivePose lp = iter.livePoses[rb];
            row.body = rb;
            row.isDynamic = (bcBody.isDynamic != 0u) ? 1u : 0u;
            row.startPoint = pWorld;
            row.localArm = pxgQuatRotateInv(bcBody.startPose.q, pWorld - bcBody.startPose.p);
            row.rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localArm)) - pWorld;
            if (row.isDynamic != 0u)
            {
                const PxgVec3 rW = pWorld - bcBody.startPose.p;
                const PxgVec3 rn = pxgQuatRotateInv(bcBody.startPose.q, pxgCross(rW, row.normal));
                row.rigidMobility = bcBody.invMass +
                    rn.x * rn.x * bcBody.invInertia.x +
                    rn.y * rn.y * bcBody.invInertia.y +
                    rn.z * rn.z * bcBody.invInertia.z;
                if (uint64_t(t.dynamicCount) != 0ull)
                    pxgAtomicAdd(t.dynamicCount, 1u);
            }
        }

        const uint sortedTet = t.tetToSorted[origTet];
        const AvbdNodalVolumeElementSpv elem = t.elements[sortedTet];
        row.next = sortedTet;
        row.vertex = PXG_MAX_U32;
        for (uint j = 0u; j < 4u; ++j)
        {
            const float4 vp4 = b.simPosInvMass[elem.nodes[j]];
            const PxgVec3 vp = pxgVec3(vp4.x, vp4.y, vp4.z);
            const bool posEq = avbdVolVec3Eq(pWorld, vp);
            const bool wEq = (avbdVolVec4Get(row.weights, j) == 1.0f) &&
                (avbdVolVec4Get(row.weights, (j + 1u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 2u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 3u) & 3u) == 0.0f);
            if (!posEq && !wEq)
                continue;
            const uint v = elem.nodes[j];
            row.vertex = v;
            row.weights = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
            avbdVolVec4Set(row.weights, j, 1.0f);
            if (pxgAtomicMin(&t.support[v], i) == PXG_MAX_U32)
            {
                const uint slotV = pxgAtomicAdd(&t.activeCounts[t.nbColors + 1u], 1u);
                t.activeVertices[slotV] = v;
                if (uint64_t(t.stats) != 0ull) pxgAtomicAdd(&t.stats[4], 1u);
            }
            break;
        }
        t.contacts[i] = row;
    }
    pxgStorageGroupBarrier();

    for (uint i = tid; i < count; i += 128u)
    {
        const AvbdVolumeContactSpv row = t.contacts[i];
        const uint sortedTet = row.next;
        if (sortedTet == PXG_MAX_U32)
            continue;
        if (row.vertex != PXG_MAX_U32)
        {
            const AvbdVolumeContactSpv first = t.contacts[t.support[row.vertex]];
            if (row.body == first.body && avbdVolVec3Eq(row.normal, first.normal) &&
                row.gap == first.gap && row.friction == first.friction)
                continue;
        }
        const uint prev = pxgAtomicExch(&t.heads[sortedTet], i);
        t.contacts[i].next = prev;
        if (prev != PXG_MAX_U32)
            continue;
        uint color = 0u;
        while (color + 1u < t.nbColors && sortedTet >= t.colors[color + 1u])
            ++color;
        const uint lane = pxgAtomicAdd(&t.activeCounts[color], 1u);
        t.activeTets[t.colors[color] + lane] = sortedTet;
        pxgAtomicOr(&t.activeCounts[t.nbColors], 1u << color);
        if (uint64_t(t.stats) != 0ull) pxgAtomicAdd(&t.stats[2], 1u);
    }
    pxgStorageGroupBarrier();

    const uint activeMask = t.activeCounts[t.nbColors];
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = t.activeCounts[c];
        for (uint k = tid; k < nActive; k += 128u)
        {
            const uint sortedTet = t.activeTets[t.colors[c] + k];
            uint keptHead = PXG_MAX_U32;
            uint keptCount = 0u;
            uint cur = t.heads[sortedTet];
            while (cur != PXG_MAX_U32)
            {
                const AvbdVolumeContactSpv r = t.contacts[cur];
                const uint nxt = r.next;
                bool dup = false;
                for (uint p = keptHead; p != PXG_MAX_U32; p = t.contacts[p].next)
                {
                    const AvbdVolumeContactSpv q = t.contacts[p];
                    const float wDiff = max(max(abs(r.weights.x - q.weights.x), abs(r.weights.y - q.weights.y)),
                                            max(abs(r.weights.z - q.weights.z), abs(r.weights.w - q.weights.w)));
                    if (r.body == q.body && wDiff < 1.0e-4f && avbdVolVec3Eq(r.normal, q.normal) &&
                        abs(r.gap - q.gap) < 1.0e-5f && r.friction == q.friction)
                    {
                        if (r.gap < q.gap)
                            t.contacts[p].gap = r.gap;
                        dup = true;
                        break;
                    }
                }
                if (!dup)
                {
                    t.contacts[cur].next = keptHead;
                    keptHead = cur;
                    ++keptCount;
                }
                cur = nxt;
            }
            t.heads[sortedTet] = keptHead;
            if (keptCount > AVBD_VOL_MAX_CONTACTS_PER_TET)
                pxgAtomicOr(t.invalid, 16u);
        }
    }
}

void avbdVolSolveContactsSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, uint tid, uint tetSweeps)
{
    const uint activeMask = t.activeCounts[t.nbColors];
    if (activeMask != 0u)
    {
        for (uint pass = 0u; pass < tetSweeps; ++pass)
        {
            for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
            {
                const uint c = firstbitlow(mask);
                const uint nActive = t.activeCounts[c];
                for (uint k = tid; k < nActive; k += 128u)
                    avbdVolProjectTetContactsSpv(t, b, t.activeTets[t.colors[c] + k], (pass == 0u) ? 2u : 1u);
                pxgStorageGroupBarrier();
            }
        }
    }
    const uint count = t.activeCounts[t.nbColors + 1u];
    if (count == 0u)
        return;
    for (uint k = tid; k < count; k += 128u)
    {
        const uint v = t.activeVertices[k];
        const uint rowIdx = t.support[v];
        AvbdVolumeContactSpv row = t.contacts[rowIdx];
        const float w = b.simPosInvMass[v].w;
        if (!(w > 0.0f))
        {
            if (row.gap < 0.0f) pxgAtomicOr(t.invalid, 4u);
            continue;
        }
        const PxgVec3 freeDisp = (t.motion[v] - row.rigidDisp) - row.reaction * w;
        bool stick = false;
        const PxgVec3 resp = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        t.contacts[rowIdx].reaction = resp / w;
        t.motion[v] = freeDisp + row.rigidDisp + resp;
    }
    pxgStorageGroupBarrier();
}

void avbdVolBeginSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, AvbdIterativeSolveData iter, float dt, uint tid)
{
    if (tid == 0u)
    {
        *t.invalid = (*t.volumeContacts != 0u) ? 1u : 0u;
        if (uint64_t(t.dynamicCount) != 0ull)
            *t.dynamicCount = 0u;
    }
    if (uint64_t(t.rigidAccum) != 0ull && t.numRigidBodies != 0u)
        avbdVolZeroAccumSpv(t.rigidAccum, t.numRigidBodies, tid, true);
    const uint count = *t.rigidContacts;
    if (count != 0u)
    {
        for (uint i = tid; i < t.count; i += 128u)
            t.support[i] = PXG_MAX_U32;
        if (tid <= t.nbColors + 1u)
            t.activeCounts[tid] = 0u;
        for (uint i = tid; i < t.rows; i += 128u)
            t.heads[i] = PXG_MAX_U32;
    }
    pxgStorageGroupBarrier();
    for (uint i = tid; i < t.count; i += 128u)
    {
        const float4 p = b.simPosInvMass[i];
        const float4 v4 = b.simVelInvMass[i];
        const PxgVec3 v = pxgVec3(v4.x, v4.y, v4.z);
        if (!(p.w >= 0.0f && avbdIsFiniteF(p.w) && avbdIsFiniteV3(v)))
            pxgAtomicOr(t.invalid, 4u);
        t.motion[i] = (p.w > 0.0f) ? ((v + t.gravity * dt) * dt) : pxgVec3Zero();
    }
    if (count != 0u)
    {
        avbdVolCompileContactsSpv(t, b, iter, count, tid);
        pxgStorageGroupBarrier();
        if (t.activeCounts[t.nbColors] != 0u)
            avbdVolSolveContactsSpv(t, b, tid, 2u);
    }
    else
    {
        pxgStorageGroupBarrier();
    }
}

PxgVec3 avbdVolConstrainedMotionSpv(AvbdVolumeTableSpv t, uint v, float w, uint j,
    inout uint constrained, inout uint stickMask, inout PxgVec3 normal)
{
    PxgVec3 m = t.motion[v];
    const uint i = t.support[v];
    if (i != PXG_MAX_U32 && w > 0.0f)
    {
        const AvbdVolumeContactSpv row = t.contacts[i];
        if (row.isDynamic != 0u)
            return m;
        const PxgVec3 freeDisp = (m - row.rigidDisp) - row.reaction * w;
        bool stick = false;
        const PxgVec3 resp = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        if (pxgDot(row.normal, freeDisp) + row.gap < 0.0f && (constrained == 0u || avbdVolVec3Eq(normal, row.normal)))
        {
            constrained |= (1u << j);
            if (stick) stickMask |= (1u << j);
            normal = row.normal;
        }
        m = freeDisp + row.rigidDisp + resp;
    }
    return m;
}

void avbdVolEliminateEmbeddedSpv(
    AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, AvbdNodalVolumeElementSpv e,
    uint k, float weight[4], uint constrained, uint stickMask,
    inout AvbdVolSym3 At, inout AvbdVolSym3 An, inout PxgVec3 normal, inout bool splitNormal)
{
    const float wTotal = weight[0] + weight[1] + weight[2] + weight[3];
    float ebN[12];
    float ebT[12];
    uint cntN = 0u, cntT = 0u;
    uint ci = t.heads[k];
    for (uint cj = 0u; ci != PXG_MAX_U32 && cj < AVBD_VOL_MAX_CONTACTS_PER_TET; ++cj)
    {
        const AvbdVolumeContactSpv row = t.contacts[ci];
        ci = row.next;
        if (row.isDynamic != 0u)
            continue;
        PxgVec3 disp = -row.rigidDisp;
        float mob = 0.0f;
        for (uint a = 0u; a < 4u; ++a)
        {
            const float bw = avbdVolVec4Get(row.weights, a);
            mob += b.simPosInvMass[e.nodes[a]].w * bw * bw;
            disp += t.motion[e.nodes[a]] * bw;
        }
        if (mob <= 0.0f)
            continue;
        const PxgVec3 freeDisp = disp - row.reaction * mob;
        bool stick = false;
        avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        if (pxgDot(row.normal, freeDisp) + row.gap < 0.0f && ((constrained == 0u && cntN == 0u) || avbdVolVec3Eq(normal, row.normal)))
        {
            normal = row.normal;
            if (cntN < 3u)
            {
                float u[4];
                for (uint a = 0u; a < 4u; ++a)
                    u[a] = ((constrained & (1u << a)) != 0u) ? 0.0f : avbdVolVec4Get(row.weights, a);
                for (uint p = 0u; p < cntN; ++p)
                {
                    float d = 0.0f;
                    for (uint a = 0u; a < 4u; ++a) d += weight[a] * ebN[p * 4u + a] * u[a];
                    for (uint a = 0u; a < 4u; ++a) u[a] -= d * ebN[p * 4u + a];
                }
                float norm2 = 0.0f;
                for (uint a = 0u; a < 4u; ++a) norm2 += weight[a] * u[a] * u[a];
                if (norm2 > 1.0e-10f * wTotal)
                {
                    const float invN = 1.0f / sqrt(norm2);
                    PxgVec3 q = pxgVec3Zero();
                    for (uint a = 0u; a < 4u; ++a)
                    {
                        ebN[cntN * 4u + a] = u[a] * invN;
                        q += e.shape[a] * (weight[a] * ebN[cntN * 4u + a]);
                    }
                    avbdVolSym3AddOuter(An, q, -1.0f);
                    ++cntN;
                    splitNormal = true;
                }
            }
            if (stick && cntT < 3u)
            {
                float u[4];
                for (uint a = 0u; a < 4u; ++a)
                    u[a] = ((stickMask & (1u << a)) != 0u) ? 0.0f : avbdVolVec4Get(row.weights, a);
                for (uint p = 0u; p < cntT; ++p)
                {
                    float d = 0.0f;
                    for (uint a = 0u; a < 4u; ++a) d += weight[a] * ebT[p * 4u + a] * u[a];
                    for (uint a = 0u; a < 4u; ++a) u[a] -= d * ebT[p * 4u + a];
                }
                float norm2 = 0.0f;
                for (uint a = 0u; a < 4u; ++a) norm2 += weight[a] * u[a] * u[a];
                if (norm2 > 1.0e-10f * wTotal)
                {
                    const float invN = 1.0f / sqrt(norm2);
                    PxgVec3 q = pxgVec3Zero();
                    for (uint a = 0u; a < 4u; ++a)
                    {
                        ebT[cntT * 4u + a] = u[a] * invN;
                        q += e.shape[a] * (weight[a] * ebT[cntT * 4u + a]);
                    }
                    avbdVolSym3AddOuter(At, q, -1.0f);
                    ++cntT;
                }
            }
        }
    }
}

void avbdVolUpdateMaterialFreeSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, float dt, uint tid, uint sweep)
{
    const float dt2 = dt * dt;
    for (uint col = 0u; col < t.nbColors; ++col)
    {
        const uint beginIdx = t.colors[col];
        const uint endIdx = t.colors[col + 1u];
        for (uint k = beginIdx + tid; k < endIdx; k += 128u)
        {
            const AvbdNodalVolumeElementSpv e = t.elements[k];
            const uint base = e.nodes[0];
            const float4 origin = b.simPosInvMass[base];
            const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
            const PxgVec3 baseMotion = t.motion[base];
            PxgVec3 x[4];
            float weight[4];
            x[0] = pxgVec3Zero();
            const float vScale = dt2 * e.volume;
            weight[0] = origin.w * vScale;
            for (uint j = 1u; j < 4u; ++j)
            {
                const uint v = e.nodes[j];
                const float4 p = b.simPosInvMass[v];
                x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (t.motion[v] - baseMotion);
                weight[j] = p.w * vScale;
            }
            const PxgMat33 previous = (sweep != 0u) ? t.stress[k] : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
            PxgMat33 change;
            AvbdVolSym3 At = avbdVolSym3Zero();
            AvbdVolSym3 An = avbdVolSym3Zero();
            for (uint j = 0u; j < 4u; ++j)
                avbdVolSym3AddOuter(At, e.shape[j], weight[j]);
            if (!avbdVolStressStepMetrics(e.shape[1], e.shape[2], e.shape[3], x[0], x[1], x[2], x[3],
                t.mu, t.lambda, previous, change, At, false, An, pxgVec3Zero()))
            {
                t.stress[k] = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
                pxgAtomicOr(t.invalid, 2u);
                continue;
            }
            for (uint j = 0u; j < 4u; ++j)
                t.motion[e.nodes[j]] -= pxgMat33Transform(change, e.shape[j]) * weight[j];
            t.stress[k] = pxgMat33(
                previous.column0 + change.column0,
                previous.column1 + change.column1,
                previous.column2 + change.column2);
        }
        pxgStorageGroupBarrier();
    }
}

void avbdVolUpdateMaterialContactsSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, float dt, uint tid, uint sweep)
{
    const float dt2 = dt * dt;
    const bool anyEmbedded = (t.activeCounts[t.nbColors] != 0u);
    for (uint col = 0u; col < t.nbColors; ++col)
    {
        const uint beginIdx = t.colors[col];
        const uint endIdx = t.colors[col + 1u];
        for (uint k = beginIdx + tid; k < endIdx; k += 128u)
        {
            const AvbdNodalVolumeElementSpv e = t.elements[k];
            const bool hasTetContacts = anyEmbedded && (t.heads[k] != PXG_MAX_U32);
            if (hasTetContacts)
                avbdVolProjectTetContactsSpv(t, b, k, 2u);
            const uint base = e.nodes[0];
            uint constrained = 0u, stickMask = 0u;
            PxgVec3 normal = pxgVec3Zero();
            const float4 origin = b.simPosInvMass[base];
            const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
            const PxgVec3 baseMotion = avbdVolConstrainedMotionSpv(t, base, origin.w, 0u, constrained, stickMask, normal);
            PxgVec3 x[4];
            float weight[4];
            x[0] = pxgVec3Zero();
            const float vScale = dt2 * e.volume;
            weight[0] = origin.w * vScale;
            for (uint j = 1u; j < 4u; ++j)
            {
                const uint v = e.nodes[j];
                const float4 p = b.simPosInvMass[v];
                const PxgVec3 cm = avbdVolConstrainedMotionSpv(t, v, p.w, j, constrained, stickMask, normal);
                x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (cm - baseMotion);
                weight[j] = p.w * vScale;
            }
            AvbdVolSym3 At = avbdVolSym3Zero();
            AvbdVolSym3 An = avbdVolSym3Zero();
            for (uint j = 0u; j < 4u; ++j)
            {
                if ((stickMask & (1u << j)) == 0u) avbdVolSym3AddOuter(At, e.shape[j], weight[j]);
                if ((constrained & (1u << j)) == 0u) avbdVolSym3AddOuter(An, e.shape[j], weight[j]);
            }
            bool splitNormal = ((constrained & ~stickMask) != 0u);
            if (hasTetContacts)
                avbdVolEliminateEmbeddedSpv(t, b, e, k, weight, constrained, stickMask, At, An, normal, splitNormal);
            const PxgMat33 previous = (sweep != 0u) ? t.stress[k] : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
            PxgMat33 change;
            if (!avbdVolStressStepMetrics(e.shape[1], e.shape[2], e.shape[3], x[0], x[1], x[2], x[3],
                t.mu, t.lambda, previous, change, At, splitNormal, An, normal))
            {
                t.stress[k] = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
                pxgAtomicOr(t.invalid, 2u);
                continue;
            }
            for (uint j = 0u; j < 4u; ++j)
                t.motion[e.nodes[j]] -= pxgMat33Transform(change, e.shape[j]) * weight[j];
            t.stress[k] = pxgMat33(
                previous.column0 + change.column0,
                previous.column1 + change.column1,
                previous.column2 + change.column2);
            if (hasTetContacts)
                avbdVolProjectTetContactsSpv(t, b, k, 2u);
        }
        pxgStorageGroupBarrier();
    }
}

void avbdVolPrimalSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, AvbdIterativeSolveData iter, float dt, uint tid, uint sweep)
{
    if (*t.rigidContacts != 0u)
    {
        const bool hasDyn = (uint64_t(t.dynamicCount) != 0ull) && (*t.dynamicCount != 0u);
        avbdVolUpdateMaterialContactsSpv(t, b, dt, tid, sweep);
        if (hasDyn)
        {
            const uint pairs = (sweep == 3u) ? 8u : 4u;
            for (uint p = 0u; p < pairs; ++p)
            {
                avbdVolSolveContactsSpv(t, b, tid, 2u);
                avbdVolZeroAccumSpv(t.rigidAccum, t.numRigidBodies, tid, false);
                pxgStorageGroupBarrier();
                avbdVolAccumulateDynamicRigidsSpv(t, b, iter, dt, tid);
                pxgStorageGroupBarrier();
                avbdVolSolveCoupledRigidsSpv(iter, t.rigidAccum, t.numRigidBodies, tid);
                pxgStorageGroupBarrier();
                avbdVolRefreshDynamicRowsSpv(t, iter, tid);
                pxgStorageGroupBarrier();
            }
            avbdVolSolveContactsSpv(t, b, tid, 2u);
        }
        else
        {
            avbdVolSolveContactsSpv(t, b, tid, (sweep == 3u) ? 16u : 2u);
        }
    }
    else
    {
        avbdVolUpdateMaterialFreeSpv(t, b, dt, tid, sweep);
    }
}

void avbdVolPublishSpv(AvbdVolumeTableSpv t, AvbdSoftBodyViewSpv b, float dt, uint tid)
{
    for (uint k = tid; k < t.rows; k += 128u)
    {
        const AvbdNodalVolumeElementSpv e = t.elements[k];
        PxgVec3 st[4], en[4];
        for (uint j = 0u; j < 4u; ++j)
        {
            const uint v = e.nodes[j];
            const float4 p = b.simPosInvMass[v];
            st[j] = pxgVec3(p.x, p.y, p.z);
            en[j] = st[j] + t.motion[v];
        }
        if (!avbdVolPath(e.shape[1], e.shape[2], e.shape[3], st[0], st[1], st[2], st[3], en[0], en[1], en[2], en[3]))
            pxgAtomicOr(t.invalid, 8u);
    }
    pxgStorageGroupBarrier();
    if (*t.invalid != 0u)
    {
        if (tid == 0u)
            *t.failure = *t.invalid;
        return;
    }
    for (uint i = tid; i < t.count; i += 128u)
    {
        const float4 prev = b.simPosInvMass[i];
        const PxgVec3 mot = t.motion[i];
        const PxgVec3 x = pxgVec3(prev.x, prev.y, prev.z) + mot;
        const PxgVec3 v = mot / dt;
        b.simPosInvMass[i] = float4(x.x, x.y, x.z, prev.w);
        b.simVelInvMass[i] = float4(v.x, v.y, v.z, prev.w);
    }
    pxgStorageGroupBarrier();
    for (uint i = tid; i < b.numVerts; i += 128u)
    {
        const uint4 tet = b.simTetIndices[b.vertsRemapGM[i]];
        const float4 w = b.vertsBaryGM[i];
        const float4 p0 = b.simPosInvMass[tet.x];
        const float4 p1 = b.simPosInvMass[tet.y];
        const float4 p2 = b.simPosInvMass[tet.z];
        const float4 p3 = b.simPosInvMass[tet.w];
        b.posInvMass[i] = p0 * w.x + p1 * w.y + p2 * w.z + p3 * w.w;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv table = *tablePtr;
    const AvbdSoftBodyViewSpv body = avbdVolLoadSoftBodySpv(bodies, table.slot);
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const uint tid = gtid.x;

    avbdVolBeginSpv(table, body, iter, dt, tid);
    for (uint it = 0u; it < AVBD_GPU_ITERATIONS; ++it)
    {
        avbdVolPrimalSpv(table, body, iter, dt, tid, it);
        pxgStorageGroupBarrier();
    }
    avbdVolPublishSpv(table, body, dt, tid);
    if (tid == 0u && (*table.invalid) != 0u)
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], 2u);
    if (uint64_t(table.dynamicCount) != 0ull && (*table.dynamicCount) != 0u)
    {
        pxgStorageGroupBarrier();
        avbdVolCommitCoupledRigidsSpv(iter, table.rigidAccum, table.numRigidBodies, table.hasJoints,
            invDt, (*table.invalid) != 0u, tid);
    }
}

// ===========================================================================
// Unified two-way Cloth <-> Dynamic Rigid Coupling Kernels (SPIR-V 1.2)
// Mirrors avbdSoftRigid.cuh (accumulateClothDynamicRigids + solveCoupledRigids +
// refreshClothDynamicRows + commitCoupledRigids) sharing one dual with cloth.
// ===========================================================================

struct AvbdClothDynRowSpv
{
    float4 f0; // xyz = localAnchor, w = gap
    float4 f1; // xyz = localNormal, w = mu
    float4 f2; // xyz = weights[0..2], w = asfloat(ogcRowIdx)
    uint4  u3; // xyz = verts[0..2], w = rb
    uint4  u4; // x = arity, y = clothSlot, z = asuint(rigidMobility), w = 0
};

PxgVec3 avbdClothSupportForceSpv(PxgVec3 n, float planeW, PxgVec3 endPt, float mu, float4 state, PxgVec3 pMix,
    out float sn, out float st)
{
    const PxgVec3 d = pMix - endPt;
    const PxgVec3 stV = pxgVec3(state.x, state.y, state.z);
    const float fn = min(0.0f, pxgDot(stV, n) + state.w * (pxgDot(n, pMix) - planeW));
    sn = (fn < 0.0f) ? state.w : 0.0f;
    const float metric = state.w * 0.5f; // AVBD_SURFACE_CONDITIONING = 2.0
    const PxgVec3 trial = stV + d * metric;
    const PxgVec3 tangent = trial - n * pxgDot(n, trial);
    const float len = pxgMagnitude(tangent);
    const float cap = -fn * mu;
    const float scale = (len > cap && len > 0.0f) ? (cap / len) : 1.0f;
    st = (cap > 0.0f) ? (metric * scale) : 0.0f;
    return n * fn + tangent * scale;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledRigidSolveLaunch(
    uint8_t* avbdDescRaw,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSoftRigidAccumSpv* accum,
    uint numRigidBodies,
    uint iterIdx,
    uint3 gtid : SV_GroupThreadID)
{
    if (uint64_t(avbdDescRaw) == 0ull || uint64_t(accum) == 0ull || numRigidBodies <= 1u)
        return;
    uint* ogcCounts = (uint*)avbdVolSpvLdU64(avbdDescRaw, 160u);
    const uint maxDynRows = avbdSpvLdU32(avbdDescRaw, 376u);
    const uint dynCount = (uint64_t(ogcCounts) != 0ull) ? min(ogcCounts[5], maxDynRows) : 0u;
    if (dynCount == 0u)
        return;

    const uint tid = gtid.x;
    AvbdClothDynRowSpv* dynRows = (AvbdClothDynRowSpv*)avbdVolSpvLdU64(avbdDescRaw, 368u);
    uint8_t* clothMetasBase = (uint8_t*)avbdVolSpvLdU64(avbdDescRaw, 0u);
    float4* ogcNormalC0 = (float4*)avbdVolSpvLdU64(avbdDescRaw, 184u);
    float4* ogcTan0Mu = (float4*)avbdVolSpvLdU64(avbdDescRaw, 192u);
    float4* ogcDualState = (float4*)avbdVolSpvLdU64(avbdDescRaw, 216u);
    if (uint64_t(dynRows) == 0ull || uint64_t(clothMetasBase) == 0ull)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    avbdVolZeroAccumSpv(accum, numRigidBodies, tid, iterIdx == 0u);
    pxgStorageGroupBarrier();

    for (uint i = tid; i < dynCount; i += 128u)
    {
        const AvbdClothDynRowSpv row = dynRows[i];
        const uint rb = row.u3.w;
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(row.f2.w);
        const AvbdGpuLivePose lp = iter.livePoses[rb];
        const PxgVec3 localAnchor = pxgVec3(row.f0.x, row.f0.y, row.f0.z);
        const PxgVec3 localNormal = pxgVec3(row.f1.x, row.f1.y, row.f1.z);
        const PxgVec3 rArm = pxgQuatRotate(lp.q, localAnchor);
        const PxgVec3 n = pxgQuatRotate(lp.q, localNormal);
        const PxgVec3 endPt = lp.p + rArm;
        const float planeW = pxgDot(n, endPt) - row.f0.w;

        uint8_t* meta = clothMetasBase + uint64_t(row.u4.y) * 128ull;
        float4* posPtr = (float4*)avbdVolSpvLdU64(meta, 0u);
        const uint vertBase = avbdSpvLdU32(meta, 48u);
        PxgVec3 pMix = pxgVec3Zero();
        if (row.u4.x == 1u)
        {
            const float4 p0 = posPtr[row.u3.x - vertBase];
            pMix = pxgVec3(p0.x, p0.y, p0.z);
        }
        else
        {
            const float4 p0 = posPtr[row.u3.x - vertBase];
            const float4 p1 = posPtr[row.u3.y - vertBase];
            const float4 p2 = posPtr[row.u3.z - vertBase];
            pMix = pxgVec3(p0.x, p0.y, p0.z) * row.f2.x +
                   pxgVec3(p1.x, p1.y, p1.z) * row.f2.y +
                   pxgVec3(p2.x, p2.y, p2.z) * row.f2.z;
        }

        const float4 dual = ogcDualState[ogcIdx];
        float sn = 0.0f, st = 0.0f;
        const PxgVec3 fOnRigid = avbdClothSupportForceSpv(n, planeW, endPt, row.f1.w, dual, pMix, sn, st);
        avbdVolAtomicAccumContactSpv(&accum[rb], fOnRigid, rArm, n, sn, st);
    }
    pxgStorageGroupBarrier();

    avbdVolSolveCoupledRigidsSpv(iter, accum, numRigidBodies, tid);
    pxgStorageGroupBarrier();

    for (uint i = tid; i < dynCount; i += 128u)
    {
        const AvbdClothDynRowSpv row = dynRows[i];
        const uint rb = row.u3.w;
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(row.f2.w);
        const AvbdGpuLivePose lp = iter.livePoses[rb];
        const PxgVec3 localAnchor = pxgVec3(row.f0.x, row.f0.y, row.f0.z);
        const PxgVec3 localNormal = pxgVec3(row.f1.x, row.f1.y, row.f1.z);
        const PxgVec3 n = pxgQuatRotate(lp.q, localNormal);
        const PxgVec3 endPt = lp.p + pxgQuatRotate(lp.q, localAnchor);
        ogcNormalC0[ogcIdx] = float4(n.x, n.y, n.z, pxgDot(n, endPt) - row.f0.w);
        ogcTan0Mu[ogcIdx] = float4(endPt.x, endPt.y, endPt.z, row.f1.w);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledRigidCommitLaunch(
    uint8_t* avbdDescRaw,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSoftRigidAccumSpv* accum,
    uint numRigidBodies,
    uint hasJoints,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (uint64_t(avbdDescRaw) == 0ull || uint64_t(accum) == 0ull || numRigidBodies <= 1u)
        return;
    uint* ogcCounts = (uint*)avbdVolSpvLdU64(avbdDescRaw, 160u);
    const uint maxDynRows = avbdSpvLdU32(avbdDescRaw, 376u);
    const uint dynCount = (uint64_t(ogcCounts) != 0ull) ? min(ogcCounts[5], maxDynRows) : 0u;
    if (dynCount == 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint gIdx = gid.x * 128u + gtid.x;
    if (ogcCounts[1] != 0u)
    {
        if (gIdx == 0u)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], 2u);
        return;
    }
    const uint b = 1u + gIdx;
    if (b < numRigidBodies)
        avbdVolCommitCoupledRigidBodySpv(iter, accum, b, hasJoints, sharedDesc->invDtF32);
}

// ===========================================================================
// Multi-Workgroup Soft-Rigid & Volume Kernels (SPIR-V 1.2)
// ===========================================================================

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSoftRigidZeroAccumLaunch(
    AvbdSoftRigidAccumSpv* accum,
    uint numRigidBodies,
    uint clearTouched,
    uint* gatePtr,
    uint gateWordIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (uint64_t(accum) == 0ull)
        return;
    if (uint64_t(gatePtr) != 0ull && gatePtr[gateWordIdx] == 0u)
        return;
    const uint b = gid.x * 128u + gtid.x;
    if (b < numRigidBodies)
        avbdVolZeroAccumBodySpv(accum, b, clearTouched != 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSoftRigidSolveLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSoftRigidAccumSpv* accum,
    uint numRigidBodies,
    uint* gatePtr,
    uint gateWordIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (uint64_t(accum) == 0ull || numRigidBodies <= 1u)
        return;
    if (uint64_t(gatePtr) != 0ull && gatePtr[gateWordIdx] == 0u)
        return;
    const uint b = 1u + gid.x * 128u + gtid.x;
    if (b < numRigidBodies)
        avbdVolSolveCoupledRigidBodySpv(sharedDesc->iterativeData, accum, b);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSoftRigidMarkRowsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint* gatePtr,
    uint gateWordIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (uint64_t(gatePtr) != 0ull && gatePtr[gateWordIdx] == 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    for (uint r = gid.x * 128u + gtid.x; r < numRows; r += totalThreads)
    {
        const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
        const uint bA = row.bodyA;
        const uint bB = row.bodyB;
        const bool dynA = (bA < iter.totalBodies) && (iter.livePoses[bA].isDynamic != 0u);
        const bool dynB = (bB < iter.totalBodies) && (iter.livePoses[bB].isDynamic != 0u);
        const bool coupledA = dynA && (iter.bodiesCold[bA].pairLane != 0u);
        const bool coupledB = dynB && (iter.bodiesCold[bB].pairLane != 0u);
        if ((coupledA || coupledB) && (!dynA || coupledA) && (!dynB || coupledB))
            iter.rowsPrimal[r].flags |= AVBD_GPU_ROW_COUPLED_JOINT;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledAccumLaunch(
    uint8_t* avbdDescRaw,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSoftRigidAccumSpv* accum,
    uint numRigidBodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (uint64_t(avbdDescRaw) == 0ull || uint64_t(accum) == 0ull || numRigidBodies <= 1u)
        return;
    uint* ogcCounts = (uint*)avbdVolSpvLdU64(avbdDescRaw, 160u);
    const uint maxDynRows = avbdSpvLdU32(avbdDescRaw, 376u);
    const uint dynCount = (uint64_t(ogcCounts) != 0ull) ? min(ogcCounts[5], maxDynRows) : 0u;
    if (dynCount == 0u)
        return;
    AvbdClothDynRowSpv* dynRows = (AvbdClothDynRowSpv*)avbdVolSpvLdU64(avbdDescRaw, 368u);
    uint8_t* clothMetasBase = (uint8_t*)avbdVolSpvLdU64(avbdDescRaw, 0u);
    float4* ogcDualState = (float4*)avbdVolSpvLdU64(avbdDescRaw, 216u);
    if (uint64_t(dynRows) == 0ull || uint64_t(clothMetasBase) == 0ull)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    for (uint i = gid.x * 128u + gtid.x; i < dynCount; i += totalThreads)
    {
        const AvbdClothDynRowSpv row = dynRows[i];
        const uint rb = row.u3.w;
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(row.f2.w);
        const AvbdGpuLivePose lp = iter.livePoses[rb];
        const PxgVec3 localAnchor = pxgVec3(row.f0.x, row.f0.y, row.f0.z);
        const PxgVec3 localNormal = pxgVec3(row.f1.x, row.f1.y, row.f1.z);
        const PxgVec3 rArm = pxgQuatRotate(lp.q, localAnchor);
        const PxgVec3 n = pxgQuatRotate(lp.q, localNormal);
        const PxgVec3 endPt = lp.p + rArm;
        const float planeW = pxgDot(n, endPt) - row.f0.w;

        uint8_t* meta = clothMetasBase + uint64_t(row.u4.y) * 128ull;
        float4* posPtr = (float4*)avbdVolSpvLdU64(meta, 0u);
        const uint vertBase = avbdSpvLdU32(meta, 48u);
        PxgVec3 pMix = pxgVec3Zero();
        if (row.u4.x == 1u)
        {
            const float4 p0 = posPtr[row.u3.x - vertBase];
            pMix = pxgVec3(p0.x, p0.y, p0.z);
        }
        else
        {
            const float4 p0 = posPtr[row.u3.x - vertBase];
            const float4 p1 = posPtr[row.u3.y - vertBase];
            const float4 p2 = posPtr[row.u3.z - vertBase];
            pMix = pxgVec3(p0.x, p0.y, p0.z) * row.f2.x +
                   pxgVec3(p1.x, p1.y, p1.z) * row.f2.y +
                   pxgVec3(p2.x, p2.y, p2.z) * row.f2.z;
        }
        const float4 dual = ogcDualState[ogcIdx];
        float sn = 0.0f, st = 0.0f;
        const PxgVec3 fOnRigid = avbdClothSupportForceSpv(n, planeW, endPt, row.f1.w, dual, pMix, sn, st);
        avbdVolAtomicAccumContactSpv(&accum[rb], fOnRigid, rArm, n, sn, st);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledRefreshLaunch(
    uint8_t* avbdDescRaw,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint numRigidBodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (uint64_t(avbdDescRaw) == 0ull || numRigidBodies <= 1u)
        return;
    uint* ogcCounts = (uint*)avbdVolSpvLdU64(avbdDescRaw, 160u);
    const uint maxDynRows = avbdSpvLdU32(avbdDescRaw, 376u);
    const uint dynCount = (uint64_t(ogcCounts) != 0ull) ? min(ogcCounts[5], maxDynRows) : 0u;
    if (dynCount == 0u)
        return;
    AvbdClothDynRowSpv* dynRows = (AvbdClothDynRowSpv*)avbdVolSpvLdU64(avbdDescRaw, 368u);
    float4* ogcNormalC0 = (float4*)avbdVolSpvLdU64(avbdDescRaw, 184u);
    float4* ogcTan0Mu = (float4*)avbdVolSpvLdU64(avbdDescRaw, 192u);
    if (uint64_t(dynRows) == 0ull)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    for (uint i = gid.x * 128u + gtid.x; i < dynCount; i += totalThreads)
    {
        const AvbdClothDynRowSpv row = dynRows[i];
        const uint rb = row.u3.w;
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(row.f2.w);
        const AvbdGpuLivePose lp = iter.livePoses[rb];
        const PxgVec3 localAnchor = pxgVec3(row.f0.x, row.f0.y, row.f0.z);
        const PxgVec3 localNormal = pxgVec3(row.f1.x, row.f1.y, row.f1.z);
        const PxgVec3 n = pxgQuatRotate(lp.q, localNormal);
        const PxgVec3 endPt = lp.p + pxgQuatRotate(lp.q, localAnchor);
        ogcNormalC0[ogcIdx] = float4(n.x, n.y, n.z, pxgDot(n, endPt) - row.f0.w);
        ogcTan0Mu[ogcIdx] = float4(endPt.x, endPt.y, endPt.z, row.f1.w);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolBeginInitLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const float dt = sharedDesc->dt;
    const uint gIdx = gid.x * 128u + gtid.x;
    if (gIdx == 0u)
    {
        *t.invalid = (*t.volumeContacts != 0u) ? 1u : 0u;
        if (uint64_t(t.dynamicCount) != 0ull)
            *t.dynamicCount = 0u;
    }
    if (uint64_t(t.rigidAccum) != 0ull)
    {
        for (uint rb = gIdx; rb < t.numRigidBodies; rb += totalThreads)
            avbdVolZeroAccumBodySpv(t.rigidAccum, rb, true);
    }
    for (uint i = gIdx; i <= t.nbColors + 1u; i += totalThreads)
        t.activeCounts[i] = 0u;
    for (uint i = gIdx; i < t.rows; i += totalThreads)
        t.heads[i] = PXG_MAX_U32;
    for (uint i = gIdx; i < t.count; i += totalThreads)
    {
        t.support[i] = PXG_MAX_U32;
        const float4 p = b.simPosInvMass[i];
        const float4 v4 = b.simVelInvMass[i];
        const PxgVec3 v = pxgVec3(v4.x, v4.y, v4.z);
        if (!(p.w >= 0.0f && avbdIsFiniteF(p.w) && avbdIsFiniteV3(v)))
            pxgAtomicOr(t.invalid, 4u);
        t.motion[i] = (p.w > 0.0f) ? ((v + t.gravity * dt) * dt) : pxgVec3Zero();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCompilePass1Launch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    const uint count = *t.rigidContacts;
    if (count == 0u)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint gIdx = gid.x * 128u + gtid.x;
    if (count > t.np.capacity || b.numTetsGM != t.rows || b.numVertsGM != t.count)
    {
        if (gIdx == 0u) pxgAtomicOr(t.invalid, 16u);
        return;
    }
    if (gIdx == 0u && uint64_t(t.stats) != 0ull)
    {
        pxgAtomicAdd(&t.stats[0], 1u);
        pxgAtomicAdd(&t.stats[1], count);
        pxgAtomicMax(&t.stats[3], count);
    }
    for (uint i = gIdx; i < count; i += totalThreads)
    {
        AvbdVolumeContactSpv row = t.contacts[i];
        row.next = PXG_MAX_U32;
        row.body = 0u;
        row.isDynamic = 0u;
        row.rigidMobility = 0.0f;
        row.rigidDisp = pxgVec3Zero();
        row.localArm = pxgVec3Zero();
        row.startPoint = pxgVec3Zero();
        t.contacts[i] = row;

        const AvbdFemOtherContactInfoSpv info = t.np.info[i];
        const PxgNodeIndex node = info.pairInd0;
        const uint key = info.pairInd1;
        const uint origTet = key & AVBD_VOL_MAX_TET_ID;
        const uint sbId = key >> 20u;
        if (sbId != t.slot)
        {
            pxgAtomicOr(t.invalid, 1u);
            continue;
        }
        if (pxgNodeIndexIsArticulation(node) &&
            (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull))
        {
            pxgAtomicOr(t.invalid, 1u);
            continue;
        }
        if (origTet == AVBD_VOL_MAX_TET_ID)
            continue;
        const uint rigidMatIdx = info.rigidMatInd_isInCollision & 0x7FFFFFFFu;
        const uint volMatIdx = uint(b.materialIndices[origTet]);
        if (origTet >= t.rows || rigidMatIdx >= t.np.rigidMaterialCount || volMatIdx >= t.np.volumeMaterialCount)
        {
            pxgAtomicOr(t.invalid, 32u);
            continue;
        }
        const float4 n4 = t.np.normals[i];
        const float4 p4 = t.np.points[i];
        const float4 bc4 = t.np.barycentrics[i];
        const float rigidFric = avbdSpvLdF32(t.np.rigidMaterials, rigidMatIdx * 24u + 0u);
        const uint fricMode = avbdSpvLdU8(t.np.rigidMaterials, rigidMatIdx * 24u + 18u);
        const float volFric = avbdSpvLdF32(t.np.volumeMaterials, volMatIdx * 32u + 8u);

        row.weights = pxgVec4(bc4.x, bc4.y, bc4.z, bc4.w);
        row.normal = pxgVec3(n4.x, n4.y, n4.z);
        row.gap = n4.w - p4.w;
        row.friction = avbdVolCombineFriction(rigidFric, volFric, fricMode);
        row.reaction = pxgVec3Zero();
        const PxgVec3 pWorld = pxgVec3(p4.x, p4.y, p4.z);

        if (!avbdVolIsNormalized(row.normal) || !avbdVolVec4IsFinite(row.weights) ||
            abs(bc4.x + bc4.y + bc4.z + bc4.w - 1.0f) > 1.0e-4f || !avbdIsFiniteF(row.gap) ||
            !avbdIsFiniteF(row.friction) || row.friction < 0.0f || !avbdIsFiniteV3(pWorld))
        {
            pxgAtomicOr(t.invalid, 32u);
            t.contacts[i] = row;
            continue;
        }

        if (pxgNodeIndexIsStaticBody(node))
        {
            const float roundoff = 32.0f * AVBD_VOL_EPS_F32 * (1.0f + pxgMagnitude(pWorld));
            if (n4.w < -roundoff)
            {
                pxgAtomicOr(t.invalid, 1u);
                t.contacts[i] = row;
                continue;
            }
        }
        else
        {
            uint rb = 0u;
            const uint nid = pxgNodeIndexId(node);
            if (pxgNodeIndexIsArticulation(node))
            {
                const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[nid].articulationRemapId;
                if (artiRemapId < iter.totalArticulationCapacity)
                {
                    const uint base = iter.artiLinkBase[artiRemapId];
                    if (base != 0xFFFFFFFFu)
                        rb = base + pxgNodeIndexArticulationLinkId(node);
                }
            }
            else if (uint64_t(t.solverIndices) != 0ull)
            {
                rb = t.solverIndices[nid];
            }
            if (rb == 0u || rb >= t.numRigidBodies)
            {
                pxgAtomicOr(t.invalid, 1u);
                t.contacts[i] = row;
                continue;
            }
            if (n4.w < -0.25f)
            {
                pxgAtomicOr(t.invalid, 1u);
                t.contacts[i] = row;
                continue;
            }
            const AvbdGpuBodyCold bcBody = iter.bodiesCold[rb];
            const AvbdGpuLivePose lp = iter.livePoses[rb];
            row.body = rb;
            row.isDynamic = (bcBody.isDynamic != 0u) ? 1u : 0u;
            row.startPoint = pWorld;
            row.localArm = pxgQuatRotateInv(bcBody.startPose.q, pWorld - bcBody.startPose.p);
            row.rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localArm)) - pWorld;
            if (row.isDynamic != 0u)
            {
                const PxgVec3 rW = pWorld - bcBody.startPose.p;
                const PxgVec3 rn = pxgQuatRotateInv(bcBody.startPose.q, pxgCross(rW, row.normal));
                row.rigidMobility = bcBody.invMass +
                    rn.x * rn.x * bcBody.invInertia.x +
                    rn.y * rn.y * bcBody.invInertia.y +
                    rn.z * rn.z * bcBody.invInertia.z;
                if (uint64_t(t.dynamicCount) != 0ull)
                    pxgAtomicAdd(t.dynamicCount, 1u);
            }
        }

        const uint sortedTet = t.tetToSorted[origTet];
        const AvbdNodalVolumeElementSpv elem = t.elements[sortedTet];
        row.next = sortedTet;
        row.vertex = PXG_MAX_U32;
        for (uint j = 0u; j < 4u; ++j)
        {
            const float4 vp4 = b.simPosInvMass[elem.nodes[j]];
            const PxgVec3 vp = pxgVec3(vp4.x, vp4.y, vp4.z);
            const bool posEq = avbdVolVec3Eq(pWorld, vp);
            const bool wEq = (avbdVolVec4Get(row.weights, j) == 1.0f) &&
                (avbdVolVec4Get(row.weights, (j + 1u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 2u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 3u) & 3u) == 0.0f);
            if (!posEq && !wEq)
                continue;
            const uint v = elem.nodes[j];
            row.vertex = v;
            row.weights = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
            avbdVolVec4Set(row.weights, j, 1.0f);
            if (pxgAtomicMin(&t.support[v], i) == PXG_MAX_U32)
            {
                const uint slotV = pxgAtomicAdd(&t.activeCounts[t.nbColors + 1u], 1u);
                t.activeVertices[slotV] = v;
                if (uint64_t(t.stats) != 0ull) pxgAtomicAdd(&t.stats[4], 1u);
            }
            break;
        }
        t.contacts[i] = row;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCompilePass2Launch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    const uint count = *t.rigidContacts;
    if (count == 0u || count > t.np.capacity || ((*t.invalid) & 16u) != 0u)
        return;
    for (uint i = gid.x * 128u + gtid.x; i < count; i += totalThreads)
    {
        const AvbdVolumeContactSpv row = t.contacts[i];
        const uint sortedTet = row.next;
        if (sortedTet == PXG_MAX_U32)
            continue;
        if (row.vertex != PXG_MAX_U32)
        {
            const AvbdVolumeContactSpv first = t.contacts[t.support[row.vertex]];
            if (row.body == first.body && avbdVolVec3Eq(row.normal, first.normal) &&
                row.gap == first.gap && row.friction == first.friction)
                continue;
        }
        const uint prev = pxgAtomicExch(&t.heads[sortedTet], i);
        t.contacts[i].next = prev;
        if (prev != PXG_MAX_U32)
            continue;
        uint color = 0u;
        while (color + 1u < t.nbColors && sortedTet >= t.colors[color + 1u])
            ++color;
        const uint lane = pxgAtomicAdd(&t.activeCounts[color], 1u);
        t.activeTets[t.colors[color] + lane] = sortedTet;
        pxgAtomicOr(&t.activeCounts[t.nbColors], 1u << color);
        if (uint64_t(t.stats) != 0ull) pxgAtomicAdd(&t.stats[2], 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCompileDedupeLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    const uint count = *t.rigidContacts;
    if (count == 0u || count > t.np.capacity || ((*t.invalid) & 16u) != 0u)
        return;
    const uint activeMask = t.activeCounts[t.nbColors];
    const uint gIdx = gid.x * 128u + gtid.x;
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = t.activeCounts[c];
        for (uint k = gIdx; k < nActive; k += totalThreads)
        {
            const uint sortedTet = t.activeTets[t.colors[c] + k];
            uint keptHead = PXG_MAX_U32;
            uint keptCount = 0u;
            uint cur = t.heads[sortedTet];
            while (cur != PXG_MAX_U32)
            {
                const AvbdVolumeContactSpv r = t.contacts[cur];
                const uint nxt = r.next;
                bool dup = false;
                for (uint p = keptHead; p != PXG_MAX_U32; p = t.contacts[p].next)
                {
                    const AvbdVolumeContactSpv q = t.contacts[p];
                    const float wDiff = max(max(abs(r.weights.x - q.weights.x), abs(r.weights.y - q.weights.y)),
                                            max(abs(r.weights.z - q.weights.z), abs(r.weights.w - q.weights.w)));
                    if (r.body == q.body && wDiff < 1.0e-4f && avbdVolVec3Eq(r.normal, q.normal) &&
                        abs(r.gap - q.gap) < 1.0e-5f && r.friction == q.friction)
                    {
                        if (r.gap < q.gap)
                            t.contacts[p].gap = r.gap;
                        dup = true;
                        break;
                    }
                }
                if (!dup)
                {
                    t.contacts[cur].next = keptHead;
                    keptHead = cur;
                    ++keptCount;
                }
                cur = nxt;
            }
            t.heads[sortedTet] = keptHead;
            if (keptCount > AVBD_VOL_MAX_CONTACTS_PER_TET)
                pxgAtomicOr(t.invalid, 16u);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolMaterialColorLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint col,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (col >= t.nbColors)
        return;
    const uint beginIdx = t.colors[col];
    const uint endIdx = t.colors[col + 1u];
    const uint k = beginIdx + gid.x * 128u + gtid.x;
    if (k >= endIdx)
        return;

    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const float dt2 = sharedDesc->dt * sharedDesc->dt;
    const AvbdNodalVolumeElementSpv e = t.elements[k];
    const bool hasContacts = (*t.rigidContacts != 0u);

    if (!hasContacts)
    {
        const uint base = e.nodes[0];
        const float4 origin = b.simPosInvMass[base];
        const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
        const PxgVec3 baseMotion = t.motion[base];
        PxgVec3 x[4];
        float weight[4];
        x[0] = pxgVec3Zero();
        const float vScale = dt2 * e.volume;
        weight[0] = origin.w * vScale;
        for (uint j = 1u; j < 4u; ++j)
        {
            const uint v = e.nodes[j];
            const float4 p = b.simPosInvMass[v];
            x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (t.motion[v] - baseMotion);
            weight[j] = p.w * vScale;
        }
        const PxgMat33 previous = (sweep != 0u) ? t.stress[k] : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
        PxgMat33 change;
        AvbdVolSym3 At = avbdVolSym3Zero();
        AvbdVolSym3 An = avbdVolSym3Zero();
        for (uint j = 0u; j < 4u; ++j)
            avbdVolSym3AddOuter(At, e.shape[j], weight[j]);
        if (!avbdVolStressStepMetrics(e.shape[1], e.shape[2], e.shape[3], x[0], x[1], x[2], x[3],
            t.mu, t.lambda, previous, change, At, false, An, pxgVec3Zero()))
        {
            t.stress[k] = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
            pxgAtomicOr(t.invalid, 2u);
            return;
        }
        for (uint j = 0u; j < 4u; ++j)
            t.motion[e.nodes[j]] -= pxgMat33Transform(change, e.shape[j]) * weight[j];
        t.stress[k] = pxgMat33(
            previous.column0 + change.column0,
            previous.column1 + change.column1,
            previous.column2 + change.column2);
        return;
    }

    const bool anyEmbedded = (t.activeCounts[t.nbColors] != 0u);
    const bool hasTetContacts = anyEmbedded && (t.heads[k] != PXG_MAX_U32);
    if (hasTetContacts)
        avbdVolProjectTetContactsSpv(t, b, k, 2u);
    const uint base = e.nodes[0];
    uint constrained = 0u, stickMask = 0u;
    PxgVec3 normal = pxgVec3Zero();
    const float4 origin = b.simPosInvMass[base];
    const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
    const PxgVec3 baseMotion = avbdVolConstrainedMotionSpv(t, base, origin.w, 0u, constrained, stickMask, normal);
    PxgVec3 x[4];
    float weight[4];
    x[0] = pxgVec3Zero();
    const float vScale = dt2 * e.volume;
    weight[0] = origin.w * vScale;
    for (uint j = 1u; j < 4u; ++j)
    {
        const uint v = e.nodes[j];
        const float4 p = b.simPosInvMass[v];
        const PxgVec3 cm = avbdVolConstrainedMotionSpv(t, v, p.w, j, constrained, stickMask, normal);
        x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (cm - baseMotion);
        weight[j] = p.w * vScale;
    }
    AvbdVolSym3 At = avbdVolSym3Zero();
    AvbdVolSym3 An = avbdVolSym3Zero();
    for (uint j = 0u; j < 4u; ++j)
    {
        if ((stickMask & (1u << j)) == 0u) avbdVolSym3AddOuter(At, e.shape[j], weight[j]);
        if ((constrained & (1u << j)) == 0u) avbdVolSym3AddOuter(An, e.shape[j], weight[j]);
    }
    bool splitNormal = ((constrained & ~stickMask) != 0u);
    if (hasTetContacts)
        avbdVolEliminateEmbeddedSpv(t, b, e, k, weight, constrained, stickMask, At, An, normal, splitNormal);
    const PxgMat33 previous = (sweep != 0u) ? t.stress[k] : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
    PxgMat33 change;
    if (!avbdVolStressStepMetrics(e.shape[1], e.shape[2], e.shape[3], x[0], x[1], x[2], x[3],
        t.mu, t.lambda, previous, change, At, splitNormal, An, normal))
    {
        t.stress[k] = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
        pxgAtomicOr(t.invalid, 2u);
        return;
    }
    for (uint j = 0u; j < 4u; ++j)
        t.motion[e.nodes[j]] -= pxgMat33Transform(change, e.shape[j]) * weight[j];
    t.stress[k] = pxgMat33(
        previous.column0 + change.column0,
        previous.column1 + change.column1,
        previous.column2 + change.column2);
    if (hasTetContacts)
        avbdVolProjectTetContactsSpv(t, b, k, 2u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolSolveTetColorLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint col,
    uint innerPasses,
    uint gateMode,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (*t.rigidContacts == 0u || col >= t.nbColors)
        return;
    const bool hasDyn = (uint64_t(t.dynamicCount) != 0ull) && (*t.dynamicCount != 0u);
    if ((gateMode == 1u && !hasDyn) || (gateMode == 2u && hasDyn))
        return;
    if ((t.activeCounts[t.nbColors] & (1u << col)) == 0u)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const uint nActive = t.activeCounts[col];
    const uint cBase = t.colors[col];
    for (uint k = gid.x * 128u + gtid.x; k < nActive; k += totalThreads)
        avbdVolProjectTetContactsSpv(t, b, t.activeTets[cBase + k], innerPasses);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolSolveTetTailLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint remSweeps,
    uint gateMode,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (*t.rigidContacts == 0u || remSweeps == 0u)
        return;
    const bool hasDyn = (uint64_t(t.dynamicCount) != 0ull) && (*t.dynamicCount != 0u);
    if ((gateMode == 1u && !hasDyn) || (gateMode == 2u && hasDyn))
        return;
    const uint activeMask = t.activeCounts[t.nbColors];
    if (activeMask == 0u)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const uint tid = gtid.x;
    for (uint pass = 0u; pass < remSweeps; ++pass)
    {
        for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
        {
            const uint c = firstbitlow(mask);
            const uint nActive = t.activeCounts[c];
            for (uint k = tid; k < nActive; k += 128u)
                avbdVolProjectTetContactsSpv(t, b, t.activeTets[t.colors[c] + k], 1u);
            pxgStorageGroupBarrier();
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolSolveVertContactsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint gateMode,
    uint requireTetMask,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (*t.rigidContacts == 0u)
        return;
    const bool hasDyn = (uint64_t(t.dynamicCount) != 0ull) && (*t.dynamicCount != 0u);
    if ((gateMode == 1u && !hasDyn) || (gateMode == 2u && hasDyn))
        return;
    if (requireTetMask != 0u && t.activeCounts[t.nbColors] == 0u)
        return;
    const uint count = t.activeCounts[t.nbColors + 1u];
    if (count == 0u)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    for (uint k = gid.x * 128u + gtid.x; k < count; k += totalThreads)
    {
        const uint v = t.activeVertices[k];
        const uint rowIdx = t.support[v];
        const AvbdVolumeContactSpv row = t.contacts[rowIdx];
        const float w = b.simPosInvMass[v].w;
        if (!(w > 0.0f))
        {
            if (row.gap < 0.0f) pxgAtomicOr(t.invalid, 4u);
            continue;
        }
        const PxgVec3 freeDisp = (t.motion[v] - row.rigidDisp) - row.reaction * w;
        bool stick = false;
        const PxgVec3 resp = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        t.contacts[rowIdx].reaction = resp / w;
        t.motion[v] = freeDisp + row.rigidDisp + resp;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolAccumDynRigidsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (*t.rigidContacts == 0u || uint64_t(t.dynamicCount) == 0ull || *t.dynamicCount == 0u)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float invDt2 = 1.0f / (sharedDesc->dt * sharedDesc->dt);
    const uint gIdx = gid.x * 128u + gtid.x;
    const uint activeMask = t.activeCounts[t.nbColors];
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = t.activeCounts[c];
        for (uint k = gIdx; k < nActive; k += totalThreads)
        {
            const uint sortedTet = t.activeTets[t.colors[c] + k];
            const AvbdNodalVolumeElementSpv elem = t.elements[sortedTet];
            uint ci = t.heads[sortedTet];
            for (uint cj = 0u; ci != PXG_MAX_U32 && cj < AVBD_VOL_MAX_CONTACTS_PER_TET; ++cj)
            {
                const AvbdVolumeContactSpv row = t.contacts[ci];
                ci = row.next;
                if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
                    continue;
                float mobSoft = 0.0f;
                PxgVec3 softDisp = pxgVec3Zero();
                for (uint a = 0u; a < 4u; ++a)
                {
                    const float w = avbdVolVec4Get(row.weights, a);
                    const uint vIdx = elem.nodes[a];
                    mobSoft += b.simPosInvMass[vIdx].w * w * w;
                    softDisp += t.motion[vIdx] * w;
                }
                avbdVolAccumDynamicRowSpv(t, iter, row, mobSoft, softDisp, invDt2);
            }
        }
    }
    const uint vCount = t.activeCounts[t.nbColors + 1u];
    for (uint k = gIdx; k < vCount; k += totalThreads)
    {
        const uint v = t.activeVertices[k];
        const AvbdVolumeContactSpv row = t.contacts[t.support[v]];
        if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
            continue;
        avbdVolAccumDynamicRowSpv(t, iter, row, b.simPosInvMass[v].w, t.motion[v], invDt2);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolRefreshDynRowsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (*t.rigidContacts == 0u || uint64_t(t.dynamicCount) == 0ull || *t.dynamicCount == 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint n = min(*t.rigidContacts, t.np.capacity);
    for (uint i = gid.x * 128u + gtid.x; i < n; i += totalThreads)
    {
        const AvbdVolumeContactSpv row = t.contacts[i];
        if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
            continue;
        const AvbdGpuLivePose lp = iter.livePoses[row.body];
        t.contacts[i].rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localArm)) - row.startPoint;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolPublishCheckLaunch(
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= t.rows)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const AvbdNodalVolumeElementSpv e = t.elements[k];
    PxgVec3 st[4], en[4];
    for (uint j = 0u; j < 4u; ++j)
    {
        const uint v = e.nodes[j];
        const float4 p = b.simPosInvMass[v];
        st[j] = pxgVec3(p.x, p.y, p.z);
        en[j] = st[j] + t.motion[v];
    }
    if (!avbdVolPath(e.shape[1], e.shape[2], e.shape[3], st[0], st[1], st[2], st[3], en[0], en[1], en[2], en[3]))
        pxgAtomicOr(t.invalid, 8u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolPublishSimLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    const uint i = gid.x * 128u + gtid.x;
    const uint inv = *t.invalid;
    if (inv != 0u)
    {
        if (i == 0u)
        {
            *t.failure = inv;
            pxgAtomicOr(&sharedDesc->iterativeData.counters->words[AVBD_CTR_INVALID], 2u);
        }
        return;
    }
    if (i >= t.count)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    const float dt = sharedDesc->dt;
    const float4 prev = b.simPosInvMass[i];
    const PxgVec3 mot = t.motion[i];
    const PxgVec3 x = pxgVec3(prev.x, prev.y, prev.z) + mot;
    const PxgVec3 v = mot / dt;
    b.simPosInvMass[i] = float4(x.x, x.y, x.z, prev.w);
    b.simVelInvMass[i] = float4(v.x, v.y, v.z, prev.w);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolPublishSkinLaunch(
    AvbdVolumeTableSpv* tablePtr,
    uint8_t* bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (*t.invalid != 0u)
        return;
    const AvbdSoftBodyViewSpv b = avbdVolLoadSoftBodySpv(bodies, t.slot);
    for (uint i = gid.x * 128u + gtid.x; i < b.numVerts; i += totalThreads)
    {
        const uint4 tet = b.simTetIndices[b.vertsRemapGM[i]];
        const float4 w = b.vertsBaryGM[i];
        const float4 p0 = b.simPosInvMass[tet.x];
        const float4 p1 = b.simPosInvMass[tet.y];
        const float4 p2 = b.simPosInvMass[tet.z];
        const float4 p3 = b.simPosInvMass[tet.w];
        b.posInvMass[i] = p0 * w.x + p1 * w.y + p2 * w.z + p3 * w.w;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCommitRigidsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdVolumeTableSpv* tablePtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableSpv t = *tablePtr;
    if (uint64_t(t.rigidAccum) == 0ull || uint64_t(t.dynamicCount) == 0ull || *t.dynamicCount == 0u)
        return;
    if (*t.invalid != 0u)
        return;
    const uint b = 1u + gid.x * 128u + gtid.x;
    if (b < t.numRigidBodies)
        avbdVolCommitCoupledRigidBodySpv(sharedDesc->iterativeData, t.rigidAccum, b, t.hasJoints, sharedDesc->invDtF32);
}

#else // PXG_WGSL

// ===========================================================================
// WebGPU WGSL (arena-offset) implementation
// ===========================================================================

struct AvbdVolumeTableWgsl
{
    uint elements;
    uint colors;
    uint stress;
    uint motion;
    uint slot;
    uint count;
    uint rows;
    uint nbColors;
    float mu;
    float lambda;
    PxgVec3 gravity;
    uint rigidContacts;
    uint volumeContacts;
    uint npInfo;
    uint npPoints;
    uint npNormals;
    uint npBarycentrics;
    uint npRigidMaterials;
    uint npVolumeMaterials;
    uint npRigidMaterialCount;
    uint npVolumeMaterialCount;
    uint npCapacity;
    uint tetColors;
    uint tetToSorted;
    uint contacts;
    uint heads;
    uint activeTets;
    uint activeCounts;
    uint stats;
    uint support;
    uint activeVertices;
    uint invalid;
    uint failure;
    uint solverIndices;
    uint rigidAccum;
    uint dynamicCount;
    uint numRigidBodies;
    uint hasJoints;
};

AvbdVolumeTableWgsl avbdVolLdTableWgsl(uint ptr)
{
    AvbdVolumeTableWgsl t;
    t.elements = pxgArenaU(ptr + 0u);
    t.colors = pxgArenaU(ptr + 8u);
    t.stress = pxgArenaU(ptr + 16u);
    t.motion = pxgArenaU(ptr + 24u);
    t.slot = pxgArenaU(ptr + 32u);
    t.count = pxgArenaU(ptr + 36u);
    t.rows = pxgArenaU(ptr + 40u);
    t.nbColors = pxgArenaU(ptr + 44u);
    t.mu = pxgArenaF(ptr + 48u);
    t.lambda = pxgArenaF(ptr + 52u);
    t.gravity = pxgArenaLdVec3(ptr + 56u);
    t.rigidContacts = pxgArenaU(ptr + 72u);
    t.volumeContacts = pxgArenaU(ptr + 80u);
    t.npInfo = pxgArenaU(ptr + 88u);
    t.npPoints = pxgArenaU(ptr + 96u);
    t.npNormals = pxgArenaU(ptr + 104u);
    t.npBarycentrics = pxgArenaU(ptr + 112u);
    t.npRigidMaterials = pxgArenaU(ptr + 120u);
    t.npVolumeMaterials = pxgArenaU(ptr + 128u);
    t.npRigidMaterialCount = pxgArenaU(ptr + 136u);
    t.npVolumeMaterialCount = pxgArenaU(ptr + 140u);
    t.npCapacity = pxgArenaU(ptr + 144u);
    t.tetColors = pxgArenaU(ptr + 152u);
    t.tetToSorted = pxgArenaU(ptr + 160u);
    t.contacts = pxgArenaU(ptr + 168u);
    t.heads = pxgArenaU(ptr + 176u);
    t.activeTets = pxgArenaU(ptr + 184u);
    t.activeCounts = pxgArenaU(ptr + 192u);
    t.stats = pxgArenaU(ptr + 200u);
    t.support = pxgArenaU(ptr + 208u);
    t.activeVertices = pxgArenaU(ptr + 216u);
    t.invalid = pxgArenaU(ptr + 224u);
    t.failure = pxgArenaU(ptr + 232u);
    t.solverIndices = pxgArenaU(ptr + 240u);
    t.rigidAccum = pxgArenaU(ptr + 248u);
    t.dynamicCount = pxgArenaU(ptr + 256u);
    t.numRigidBodies = pxgArenaU(ptr + 264u);
    t.hasJoints = pxgArenaU(ptr + 268u);
    return t;
}

struct AvbdSoftBodyViewWgsl
{
    uint posInvMass;
    uint simTetIndices;
    uint simVelInvMass;
    uint simPosInvMass;
    uint vertsBaryGM;
    uint vertsRemapGM;
    uint materialIndices;
    uint numVerts;
    uint numVertsGM;
    uint numTetsGM;
};

AvbdSoftBodyViewWgsl avbdVolLdSoftBodyWgsl(uint bodiesBase, uint slot)
{
    const uint b = bodiesBase + slot * 432u;
    AvbdSoftBodyViewWgsl v;
    v.posInvMass = pxgArenaU(b + 64u);
    v.simTetIndices = pxgArenaU(b + 80u);
    v.simVelInvMass = pxgArenaU(b + 88u);
    v.simPosInvMass = pxgArenaU(b + 96u);
    v.vertsBaryGM = pxgArenaU(b + 216u);
    v.vertsRemapGM = pxgArenaU(b + 224u);
    v.materialIndices = pxgArenaU(b + 296u);
    v.numVerts = pxgArenaU(b + 364u);
    v.numVertsGM = pxgArenaU(b + 372u);
    v.numTetsGM = pxgArenaU(b + 376u);
    return v;
}

struct AvbdVolElemWgsl
{
    PxgVec3 shape0;
    PxgVec3 shape1;
    PxgVec3 shape2;
    PxgVec3 shape3;
    float volume;
    uint n0, n1, n2, n3;
};

AvbdVolElemWgsl avbdVolLdElemWgsl(uint elementsBase, uint idx)
{
    const uint a = elementsBase + idx * 72u;
    AvbdVolElemWgsl e;
    e.shape0 = pxgArenaLdVec3(a + 0u);
    e.shape1 = pxgArenaLdVec3(a + 12u);
    e.shape2 = pxgArenaLdVec3(a + 24u);
    e.shape3 = pxgArenaLdVec3(a + 36u);
    e.volume = pxgArenaF(a + 48u);
    e.n0 = pxgArenaU(a + 52u);
    e.n1 = pxgArenaU(a + 56u);
    e.n2 = pxgArenaU(a + 60u);
    e.n3 = pxgArenaU(a + 64u);
    return e;
}

PxgVec3 avbdVolElemShape(AvbdVolElemWgsl e, uint j)
{
    return (j == 0u) ? e.shape0 : ((j == 1u) ? e.shape1 : ((j == 2u) ? e.shape2 : e.shape3));
}

uint avbdVolElemNode(AvbdVolElemWgsl e, uint j)
{
    return (j == 0u) ? e.n0 : ((j == 1u) ? e.n1 : ((j == 2u) ? e.n2 : e.n3));
}

struct AvbdVolContactWgsl
{
    PxgVec3 normal;
    float gap;
    PxgVec4 weights;
    PxgVec3 reaction;
    float friction;
    uint next;
    uint vertex;
    PxgVec3 localArm;
    uint body;
    PxgVec3 startPoint;
    float rigidMobility;
    PxgVec3 rigidDisp;
    uint isDynamic;
};

AvbdVolContactWgsl avbdVolLdContactWgsl(uint base, uint idx)
{
    const uint a = base + idx * 104u;
    AvbdVolContactWgsl r;
    r.normal = pxgArenaLdVec3(a + 0u);
    r.gap = pxgArenaF(a + 12u);
    r.weights = pxgArenaLdVec4(a + 16u);
    r.reaction = pxgArenaLdVec3(a + 32u);
    r.friction = pxgArenaF(a + 44u);
    r.next = pxgArenaU(a + 48u);
    r.vertex = pxgArenaU(a + 52u);
    r.localArm = pxgArenaLdVec3(a + 56u);
    r.body = pxgArenaU(a + 68u);
    r.startPoint = pxgArenaLdVec3(a + 72u);
    r.rigidMobility = pxgArenaF(a + 84u);
    r.rigidDisp = pxgArenaLdVec3(a + 88u);
    r.isDynamic = pxgArenaU(a + 100u);
    return r;
}

void avbdVolStContactWgsl(uint base, uint idx, AvbdVolContactWgsl r)
{
    const uint a = base + idx * 104u;
    pxgArenaStVec3(a + 0u, r.normal);
    pxgArenaSetF(a + 12u, r.gap);
    pxgArenaStVec4(a + 16u, r.weights);
    pxgArenaStVec3(a + 32u, r.reaction);
    pxgArenaSetF(a + 44u, r.friction);
    pxgArenaSetU(a + 48u, r.next);
    pxgArenaSetU(a + 52u, r.vertex);
    pxgArenaStVec3(a + 56u, r.localArm);
    pxgArenaSetU(a + 68u, r.body);
    pxgArenaStVec3(a + 72u, r.startPoint);
    pxgArenaSetF(a + 84u, r.rigidMobility);
    pxgArenaStVec3(a + 88u, r.rigidDisp);
    pxgArenaSetU(a + 100u, r.isDynamic);
}

void avbdVolZeroAccumBodyWgsl(uint accumBase, uint b, bool clearTouched)
{
    const uint a = accumBase + b * 304u;
    for (uint i = 0u; i < 6u; ++i)
        pxgArenaSetU(a + i * 8u, 0u);
    for (uint i = 0u; i < 21u; ++i)
        pxgArenaSetU(a + 48u + i * 8u, 0u);
    if (clearTouched)
    {
        pxgArenaSetU(a + 216u, 0u);
        pxgArenaSetU(a + 220u, 0u);
    }
}

void avbdVolZeroAccumWgsl(uint accumBase, uint numRigidBodies, uint tid, bool clearTouched)
{
    if (accumBase == 0u)
        return;
    for (uint b = tid; b < numRigidBodies; b += 128u)
        avbdVolZeroAccumBodyWgsl(accumBase, b, clearTouched);
}

void avbdVolAtomicAccumContactWgsl(uint accAddr, PxgVec3 fOnRigid, PxgVec3 rArm, PxgVec3 n, float kn, float kt)
{
    const PxgVec3 tau = pxgCross(rArm, fOnRigid);
    pxgArenaAtomicAddF(accAddr + 0u, fOnRigid.x);
    pxgArenaAtomicAddF(accAddr + 8u, fOnRigid.y);
    pxgArenaAtomicAddF(accAddr + 16u, fOnRigid.z);
    pxgArenaAtomicAddF(accAddr + 24u, tau.x);
    pxgArenaAtomicAddF(accAddr + 32u, tau.y);
    pxgArenaAtomicAddF(accAddr + 40u, tau.z);

    if (kn > 0.0f || kt > 0.0f)
    {
        float localH[21];
        for (uint i = 0u; i < 21u; ++i)
            localH[i] = 0.0f;
        PxgVec3 t0, t1;
        avbdOrthonormalBasis(n, t0, t1);
        for (uint ax = 0u; ax < 3u; ++ax)
        {
            const float kVal = (ax == 0u) ? kn : kt;
            if (!(kVal > 0.0f))
                continue;
            const PxgVec3 u = (ax == 0u) ? n : ((ax == 1u) ? t0 : t1);
            const PxgVec3 w = pxgCross(rArm, u);
            float jv[6];
            jv[0] = u.x; jv[1] = u.y; jv[2] = u.z;
            jv[3] = w.x; jv[4] = w.y; jv[5] = w.z;
            for (uint a = 0u; a < 6u; ++a)
            {
                const float kJa = kVal * jv[a];
                for (uint c = a; c < 6u; ++c)
                    localH[avbdSymIdx(a, c)] += kJa * jv[c];
            }
        }
        for (uint i = 0u; i < 21u; ++i)
        {
            if (localH[i] != 0.0f)
                pxgArenaAtomicAddF(accAddr + 48u + i * 8u, localH[i]);
        }
    }
    pxgArenaAtomicExchangeU(accAddr + 216u, 1u);
}

void avbdVolSolveCoupledRigidBodyWgsl(AvbdFullIterWgsl iter, uint accumBase, uint b)
{
    const uint accAddr = accumBase + b * 304u;
    if (pxgArenaU(accAddr + 216u) == 0u)
        return;
    const uint lpAddr = iter.livePoses + b * 32u;
    if (pxgArenaU(lpAddr + 12u) == 0u)
        return;

    PxgTransform pose;
    pose.p = pxgArenaLdVec3(lpAddr + 0u);
    pose.q = pxgArenaLdQuat(lpAddr + 16u);

    const uint bpAddr = iter.bodiesPrimal + b * 64u;
    const PxgVec3 targetP = pxgArenaLdVec3(bpAddr + 0u);
    const float massInvH2 = pxgArenaF(bpAddr + 12u);
    const PxgQuat targetQ = pxgArenaLdQuat(bpAddr + 16u);
    const float i00 = pxgArenaF(bpAddr + 32u);
    const float i11 = pxgArenaF(bpAddr + 36u);
    const float i22 = pxgArenaF(bpAddr + 40u);
    const uint lockFlags = pxgArenaU(bpAddr + 44u);
    const float i01 = pxgArenaF(bpAddr + 48u);
    const float i02 = pxgArenaF(bpAddr + 52u);
    const float i12 = pxgArenaF(bpAddr + 56u);

    float h[21];
    float rhs[6];
    for (uint i = 0u; i < 21u; ++i)
        h[i] = pxgArenaF(accAddr + 48u + i * 8u);

    bool usedProxy = false;
    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
        (b - iter.numRigidBodies) < iter.totalArtiLinks)
    {
        const uint pAddr = iter.artiProxies + (b - iter.numRigidBodies) * 784u;
        if (pxgArenaU(pAddr + 620u) != 0u)
        {
            usedProxy = true;
            const PxgVec3 dpF = pose.p - targetP;
            const PxgVec3 dthF = avbdGpuQuatLogWorld(targetQ, pose.q);
            float xv[6];
            xv[0] = dpF.x; xv[1] = dpF.y; xv[2] = dpF.z;
            xv[3] = dthF.x; xv[4] = dthF.y; xv[5] = dthF.z;
            for (uint rr = 0u; rr < 6u; ++rr)
            {
                float gr = pxgArenaF(pAddr + 576u + rr * 4u);
                for (uint cc = 0u; cc < 6u; ++cc)
                {
                    const float mrc = pxgArenaF(pAddr + 432u + (rr * 6u + cc) * 4u);
                    gr += mrc * xv[cc];
                    if (cc >= rr)
                        h[avbdSymIdx(rr, cc)] += mrc;
                }
                rhs[rr] = -gr + pxgArenaF(accAddr + rr * 8u);
            }
        }
    }
    if (!usedProxy)
    {
        const PxgMat33 inertia = pxgMat33(
            pxgVec3(i00, i01, i02),
            pxgVec3(i01, i11, i12),
            pxgVec3(i02, i12, i22));
        const AvbdEmbedRotPotential rot = avbdEmbedRotationInertialPotential(targetQ, pose.q, inertia);
        rhs[0] = -(pose.p.x - targetP.x) * massInvH2 + pxgArenaF(accAddr + 0u);
        rhs[1] = -(pose.p.y - targetP.y) * massInvH2 + pxgArenaF(accAddr + 8u);
        rhs[2] = -(pose.p.z - targetP.z) * massInvH2 + pxgArenaF(accAddr + 16u);
        rhs[3] = -rot.gradient.x + pxgArenaF(accAddr + 24u);
        rhs[4] = -rot.gradient.y + pxgArenaF(accAddr + 32u);
        rhs[5] = -rot.gradient.z + pxgArenaF(accAddr + 40u);

        h[avbdSymIdx(0u, 0u)] += massInvH2;
        h[avbdSymIdx(1u, 1u)] += massInvH2;
        h[avbdSymIdx(2u, 2u)] += massInvH2;
        h[avbdSymIdx(3u, 3u)] += rot.gn00;
        h[avbdSymIdx(3u, 4u)] += rot.gn01;
        h[avbdSymIdx(3u, 5u)] += rot.gn02;
        h[avbdSymIdx(4u, 4u)] += rot.gn11;
        h[avbdSymIdx(4u, 5u)] += rot.gn12;
        h[avbdSymIdx(5u, 5u)] += rot.gn22;
    }

    const uint rowCnt = pxgArenaU(iter.bodyRowCounts + b * 4u);
    const uint cBegin = (rowCnt > 0u) ? pxgArenaU(iter.bodyOffsets + b * 4u) : 0u;
    const uint cEnd = (rowCnt > 0u) ? pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u) : 0u;
    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
        const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(iter.rowsPrimal + rowIdx * 128u);
        const AvbdDualVal dual = avbdLdDualWgsl(iter.duals + rowIdx * 32u);
        const PxgVec3 t1 = pxgCross(row.n, row.t0);
        bool stick = false;
        const PxgVec3 f = avbdRowForceWgsl(row, dual, avbdRowCoordinatesWgsl(iter.livePoses, row, t1), stick);

        const bool side = (row.bodyB == b);
        const uint numAxes = (row.friction > 0.0f) ? 3u : 1u;
        const PxgVec3 localNArm = side ? row.normalArmB : row.normalArmA;
        const PxgVec3 normalArm = ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u)
            ? pxgVec3Zero() : pxgQuatRotate(pose.q, localNArm);
        const PxgVec3 tangentArm = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u)
            ? pxgQuatRotate(pose.q, localNArm)
            : pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);
        for (uint axis = 0u; axis < numAxes; ++axis)
        {
            const PxgVec3 axVec = (axis == 0u) ? row.n : ((axis == 1u) ? row.t0 : t1);
            const PxgVec3 v = side ? -axVec : axVec;
            const PxgVec3 w = pxgCross((axis != 0u) ? tangentArm : normalArm, v);
            float jv[6];
            jv[0] = v.x; jv[1] = v.y; jv[2] = v.z;
            jv[3] = w.x; jv[4] = w.y; jv[5] = w.z;
            const float pen = (axis == 0u) ? dual.penalty.x : ((axis == 1u) ? dual.penalty.y : dual.penalty.z);
            const float fAxis = pxgGet(f, axis);
            for (uint a = 0u; a < 6u; ++a)
            {
                rhs[a] -= jv[a] * fAxis;
                const float penJa = pen * jv[a];
                for (uint k = a; k < 6u; ++k)
                    h[avbdSymIdx(a, k)] += penJa * jv[k];
            }
        }
    }

    float xSol[6];
    if (!avbdEmbedLdlt6(h, rhs, lockFlags, xSol))
    {
        pxgArenaAtomicOr(iter.counters + 60u, 1u);
        return;
    }
    PxgVec3 dp = pxgVec3(xSol[0], xSol[1], xSol[2]);
    PxgVec3 dth = pxgVec3(xSol[3], xSol[4], xSol[5]);
    const float angMag = pxgMagnitude(dth);
    if (angMag > 0.5f)
    {
        const float sc = 0.5f / angMag;
        dp *= sc;
        dth *= sc;
    }
    avbdEmbedApplyDelta(pose, dp, dth);
    if (avbdTransformIsFinite(pose))
    {
        pxgArenaStVec3(lpAddr + 0u, pose.p);
        pxgArenaStQuat(lpAddr + 16u, pose.q);
    }
    else
    {
        pxgArenaAtomicOr(iter.counters + 60u, 1u);
    }
}

void avbdVolSolveCoupledRigidsWgsl(AvbdFullIterWgsl iter, uint accumBase, uint numRigidBodies, uint tid)
{
    if (accumBase == 0u)
        return;
    for (uint b = 1u + tid; b < numRigidBodies; b += 128u)
        avbdVolSolveCoupledRigidBodyWgsl(iter, accumBase, b);
}

void avbdVolCommitCoupledRigidBodyWgsl(AvbdFullIterWgsl iter, uint accumBase,
    uint b, uint hasJoints, float invDt)
{
    if (pxgArenaU(accumBase + b * 304u + 216u) == 0u)
        return;
    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies)
        return;
    const uint lpAddr = iter.livePoses + b * 32u;
    if (pxgArenaU(lpAddr + 12u) == 0u)
        return;
    const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
    const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
    const uint bcAddr = iter.bodiesCold + b * 112u;
    const PxgQuat startQ = pxgArenaLdQuat(bcAddr + 0u);
    const PxgVec3 startP = pxgArenaLdVec3(bcAddr + 16u);
    const uint lockFlags = pxgArenaU(bcAddr + 72u);
    const PxgVec3 vLin = avbdMaskLockedLinear((lpP - startP) * invDt, lockFlags);
    const PxgVec3 vAng = avbdMaskLockedAngular(avbdEmbedQuatDeltaApply(startQ, lpQ) * invDt, lockFlags);
    if (hasJoints != 0u)
    {
        const uint bpAddr = iter.bodiesPrimal + b * 64u;
        pxgArenaStVec3(bpAddr + 0u, lpP);
        pxgArenaStQuat(bpAddr + 16u, lpQ);
        pxgArenaStVec3(bcAddr + 28u, vLin);
        pxgArenaStVec3(bcAddr + 44u, vAng);
    }
    else
    {
        pxgArenaSetU(bcAddr + 104u, 1u);
        pxgArenaStVec3(iter.velocities + b * 24u + 0u, vLin);
        pxgArenaStVec3(iter.velocities + b * 24u + 12u, vAng);
    }
}

void avbdVolCommitCoupledRigidsWgsl(AvbdFullIterWgsl iter, uint accumBase,
    uint numRigidBodies, uint hasJoints, float invDt, bool failed, uint tid)
{
    if (pxgWgUniformB(accumBase == 0u))
        return;
    if (pxgWgUniformB(failed))
    {
        if (tid == 0u)
            pxgArenaAtomicOr(iter.counters + 60u, 2u);
        return;
    }
    for (uint b = 1u + tid; b < numRigidBodies; b += 128u)
    {
        if (pxgArenaU(accumBase + b * 304u + 216u) == 0u)
            continue;
        if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies)
            continue;
        const uint lpAddr = iter.livePoses + b * 32u;
        if (pxgArenaU(lpAddr + 12u) == 0u)
            continue;
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const uint bcAddr = iter.bodiesCold + b * 112u;
        const PxgQuat startQ = pxgArenaLdQuat(bcAddr + 0u);
        const PxgVec3 startP = pxgArenaLdVec3(bcAddr + 16u);
        const uint lockFlags = pxgArenaU(bcAddr + 72u);
        const PxgVec3 vLin = avbdMaskLockedLinear((lpP - startP) * invDt, lockFlags);
        const PxgVec3 vAng = avbdMaskLockedAngular(avbdEmbedQuatDeltaApply(startQ, lpQ) * invDt, lockFlags);
        if (hasJoints != 0u)
        {
            const uint bpAddr = iter.bodiesPrimal + b * 64u;
            pxgArenaStVec3(bpAddr + 0u, lpP);
            pxgArenaStQuat(bpAddr + 16u, lpQ);
            pxgArenaStVec3(bcAddr + 28u, vLin);
            pxgArenaStVec3(bcAddr + 44u, vAng);
        }
        else
        {
            pxgArenaSetU(bcAddr + 104u, 1u);
            pxgArenaStVec3(iter.velocities + b * 24u + 0u, vLin);
            pxgArenaStVec3(iter.velocities + b * 24u + 12u, vAng);
        }
    }
    pxgStorageGroupBarrier();

    if (pxgWgUniformB(hasJoints == 0u))
    {
        const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + 0u));
        for (uint r = tid; r < numRows; r += 128u)
        {
            const uint rowAddr = iter.rowsPrimal + r * 128u;
            const uint bA = pxgArenaU(rowAddr + 64u);
            const uint bB = pxgArenaU(rowAddr + 68u);
            const bool dynA = (bA < iter.totalBodies) && (pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u);
            const bool dynB = (bB < iter.totalBodies) && (pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u);
            const bool coupledA = dynA && (pxgArenaU(iter.bodiesCold + bA * 112u + 104u) != 0u);
            const bool coupledB = dynB && (pxgArenaU(iter.bodiesCold + bB * 112u + 104u) != 0u);
            if ((coupledA || coupledB) && (!dynA || coupledA) && (!dynB || coupledB))
                pxgArenaSetU(rowAddr + 72u, pxgArenaU(rowAddr + 72u) | AVBD_GPU_ROW_COUPLED_JOINT);
        }
        pxgStorageGroupBarrier();
    }
}

void avbdVolRefreshDynamicRowsWgsl(AvbdVolumeTableWgsl t, AvbdFullIterWgsl iter, uint tid)
{
    const uint n = min(pxgArenaU(t.rigidContacts), t.npCapacity);
    for (uint i = tid; i < n; i += 128u)
    {
        const uint rAddr = t.contacts + i * 104u;
        const uint isDyn = pxgArenaU(rAddr + 100u);
        const uint body = pxgArenaU(rAddr + 68u);
        if (isDyn == 0u || body >= t.numRigidBodies)
            continue;
        const uint lpAddr = iter.livePoses + body * 32u;
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const PxgVec3 localArm = pxgArenaLdVec3(rAddr + 56u);
        const PxgVec3 startPt = pxgArenaLdVec3(rAddr + 72u);
        pxgArenaStVec3(rAddr + 88u, (lpP + pxgQuatRotate(lpQ, localArm)) - startPt);
    }
}

void avbdVolAccumDynamicRowWgsl(AvbdVolumeTableWgsl t, AvbdFullIterWgsl iter,
    AvbdVolContactWgsl row, float mobSoft, PxgVec3 softDisp, float invDt2)
{
    const uint lpAddr = iter.livePoses + row.body * 32u;
    const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
    const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
    const PxgVec3 rArm = pxgQuatRotate(lpQ, row.localArm);
    const PxgVec3 rigidDisp = (lpP + rArm) - row.startPoint;
    const PxgVec3 rel = softDisp - rigidDisp;
    const float dn = pxgDot(row.normal, rel);
    const float penGap = row.gap + dn;
    const float mobTot = max(1.0e-9f, mobSoft + row.rigidMobility);
    const float kn = invDt2 / mobTot;
    const PxgVec3 dualSoft = row.reaction * invDt2;
    const float dualN = pxgDot(row.normal, dualSoft);
    const float fnOnSoft = max(0.0f, dualN - kn * penGap);
    const PxgVec3 slip = rel - row.normal * dn;
    const PxgVec3 dualT = dualSoft - row.normal * dualN;
    const float kt = kn / AVBD_CONTACT_CONDITIONING;
    PxgVec3 ftOnSoft = dualT - slip * kt;
    const float ftMag = pxgMagnitude(ftOnSoft);
    const float cap = row.friction * fnOnSoft;
    const float scale = (ftMag > cap && ftMag > 0.0f) ? (cap / ftMag) : 1.0f;
    ftOnSoft *= scale;
    const PxgVec3 fOnRigid = -(row.normal * fnOnSoft + ftOnSoft);
    const float sn = (fnOnSoft > 0.0f) ? kn : 0.0f;
    const float st = (cap > 0.0f) ? (kt * scale) : 0.0f;
    avbdVolAtomicAccumContactWgsl(t.rigidAccum + row.body * 304u, fOnRigid, rArm, row.normal, sn, st);
}

void avbdVolAccumulateDynamicRigidsWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b,
    AvbdFullIterWgsl iter, float dt, uint tid)
{
    const float invDt2 = 1.0f / (dt * dt);
    const uint activeMask = pxgArenaU(t.activeCounts + t.nbColors * 4u);
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = pxgArenaU(t.activeCounts + c * 4u);
        const uint cBase = pxgArenaU(t.colors + c * 4u);
        for (uint k = tid; k < nActive; k += 128u)
        {
            const uint sortedTet = pxgArenaU(t.activeTets + (cBase + k) * 4u);
            const AvbdVolElemWgsl elem = avbdVolLdElemWgsl(t.elements, sortedTet);
            uint ci = pxgArenaU(t.heads + sortedTet * 4u);
            for (uint cj = 0u; ci != PXG_MAX_U32 && cj < AVBD_VOL_MAX_CONTACTS_PER_TET; ++cj)
            {
                const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, ci);
                ci = row.next;
                if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
                    continue;
                float mobSoft = 0.0f;
                PxgVec3 softDisp = pxgVec3Zero();
                for (uint a = 0u; a < 4u; ++a)
                {
                    const float w = avbdVolVec4Get(row.weights, a);
                    const uint vIdx = avbdVolElemNode(elem, a);
                    mobSoft += pxgArenaF(b.simPosInvMass + vIdx * 16u + 12u) * w * w;
                    softDisp += pxgArenaLdVec3(t.motion + vIdx * 12u) * w;
                }
                avbdVolAccumDynamicRowWgsl(t, iter, row, mobSoft, softDisp, invDt2);
            }
        }
    }

    const uint vCount = pxgArenaU(t.activeCounts + (t.nbColors + 1u) * 4u);
    for (uint k = tid; k < vCount; k += 128u)
    {
        const uint v = pxgArenaU(t.activeVertices + k * 4u);
        const uint rowIdx = pxgArenaU(t.support + v * 4u);
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, rowIdx);
        if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
            continue;
        avbdVolAccumDynamicRowWgsl(t, iter, row, pxgArenaF(b.simPosInvMass + v * 16u + 12u),
            pxgArenaLdVec3(t.motion + v * 12u), invDt2);
    }
}

void avbdVolProjectTetContactsWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, uint sortedTet, uint passes)
{
    const AvbdVolElemWgsl elem = avbdVolLdElemWgsl(t.elements, sortedTet);
    float invM[4];
    PxgVec3 m[4];
    for (uint a = 0u; a < 4u; ++a)
    {
        const uint v = avbdVolElemNode(elem, a);
        invM[a] = pxgArenaF(b.simPosInvMass + v * 16u + 12u);
        m[a] = pxgArenaLdVec3(t.motion + v * 12u);
    }
    for (uint pass = 0u; pass < passes; ++pass)
    {
        uint i = pxgArenaU(t.heads + sortedTet * 4u);
        for (uint j = 0u; i != PXG_MAX_U32 && j < AVBD_VOL_MAX_CONTACTS_PER_TET; ++j)
        {
            const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, i);
            float mobility = 0.0f;
            PxgVec3 disp = pxgVec3Zero();
            float coeff[4];
            for (uint a = 0u; a < 4u; ++a)
            {
                const float w = avbdVolVec4Get(row.weights, a);
                coeff[a] = invM[a] * w;
                mobility += coeff[a] * w;
                disp += m[a] * w;
            }
            const uint curIdx = i;
            i = row.next;
            if (mobility == 0.0f)
            {
                if (row.gap + pxgDot(row.normal, disp) < 0.0f)
                    pxgArenaAtomicOr(t.invalid, 4u);
                continue;
            }
            const PxgVec3 freeDisp = (disp - row.rigidDisp) - row.reaction * mobility;
            bool stick = false;
            const PxgVec3 nextR = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick) / mobility;
            const PxgVec3 delta = nextR - row.reaction;
            pxgArenaStVec3(t.contacts + curIdx * 104u + 32u, nextR);
            for (uint a = 0u; a < 4u; ++a)
                m[a] += delta * coeff[a];
        }
        if (pass == 0u && i != PXG_MAX_U32)
            pxgArenaAtomicOr(t.invalid, 16u);
    }
    for (uint a = 0u; a < 4u; ++a)
        pxgArenaStVec3(t.motion + avbdVolElemNode(elem, a) * 12u, m[a]);
}

void avbdVolCompileContactsWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b,
    AvbdFullIterWgsl iter, uint count, uint tid)
{
    if (pxgWgUniformB(count > t.npCapacity || b.numTetsGM != t.rows || b.numVertsGM != t.count))
    {
        if (tid == 0u) pxgArenaAtomicOr(t.invalid, 16u);
        return;
    }
    if (tid == 0u && t.stats != 0u)
    {
        pxgArenaAtomicAddU(t.stats + 0u, 1u);
        pxgArenaAtomicAddU(t.stats + 4u, count);
        pxgArenaAtomicMaxU(t.stats + 12u, count);
    }
    for (uint i = tid; i < count; i += 128u)
    {
        AvbdVolContactWgsl row;
        row.normal = pxgVec3Zero();
        row.gap = 0.0f;
        row.weights = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        row.reaction = pxgVec3Zero();
        row.friction = 0.0f;
        row.next = PXG_MAX_U32;
        row.vertex = PXG_MAX_U32;
        row.localArm = pxgVec3Zero();
        row.body = 0u;
        row.startPoint = pxgVec3Zero();
        row.rigidMobility = 0.0f;
        row.rigidDisp = pxgVec3Zero();
        row.isDynamic = 0u;
        avbdVolStContactWgsl(t.contacts, i, row);

        const uint infoAddr = t.npInfo + i * 16u;
        const PxgNodeIndexWgsl node = pxgArenaLdNodeIndexWgsl(infoAddr + 0u);
        const uint key = pxgArenaU(infoAddr + 8u);
        const uint rigidMatWord = pxgArenaU(infoAddr + 12u);
        const uint origTet = key & AVBD_VOL_MAX_TET_ID;
        const uint sbId = key >> 20u;
        if (sbId != t.slot)
        {
            pxgArenaAtomicOr(t.invalid, 1u);
            continue;
        }
        if (avbdNodeIsArtiWgsl(node) &&
            (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u))
        {
            pxgArenaAtomicOr(t.invalid, 1u);
            continue;
        }
        if (origTet == AVBD_VOL_MAX_TET_ID)
            continue;
        const uint rigidMatIdx = rigidMatWord & 0x7FFFFFFFu;
        const uint volMatIdx = pxgArenaLdU16(b.materialIndices + origTet * 2u);
        if (origTet >= t.rows || rigidMatIdx >= t.npRigidMaterialCount || volMatIdx >= t.npVolumeMaterialCount)
        {
            pxgArenaAtomicOr(t.invalid, 32u);
            continue;
        }
        const float4 n4 = pxgArenaLdFloat4(t.npNormals + i * 16u);
        const float4 p4 = pxgArenaLdFloat4(t.npPoints + i * 16u);
        const float4 bc4 = pxgArenaLdFloat4(t.npBarycentrics + i * 16u);
        const float rigidFric = pxgArenaF(t.npRigidMaterials + rigidMatIdx * 24u + 0u);
        const uint fricMode = pxgArenaLdU8(t.npRigidMaterials + rigidMatIdx * 24u + 18u);
        const float volFric = pxgArenaF(t.npVolumeMaterials + volMatIdx * 32u + 8u);

        row.weights = pxgVec4(bc4.x, bc4.y, bc4.z, bc4.w);
        row.normal = pxgVec3(n4.x, n4.y, n4.z);
        row.gap = n4.w - p4.w;
        row.friction = avbdVolCombineFriction(rigidFric, volFric, fricMode);
        row.reaction = pxgVec3Zero();
        const PxgVec3 pWorld = pxgVec3(p4.x, p4.y, p4.z);

        if (!avbdVolIsNormalized(row.normal) || !avbdVolVec4IsFinite(row.weights) ||
            abs(bc4.x + bc4.y + bc4.z + bc4.w - 1.0f) > 1.0e-4f || !avbdIsFiniteF(row.gap) ||
            !avbdIsFiniteF(row.friction) || row.friction < 0.0f || !avbdIsFiniteV3(pWorld))
        {
            pxgArenaAtomicOr(t.invalid, 32u);
            avbdVolStContactWgsl(t.contacts, i, row);
            continue;
        }

        if (avbdNodeIsStaticWgsl(node))
        {
            const float roundoff = 32.0f * AVBD_VOL_EPS_F32 * (1.0f + pxgMagnitude(pWorld));
            if (n4.w < -roundoff)
            {
                pxgArenaAtomicOr(t.invalid, 1u);
                avbdVolStContactWgsl(t.contacts, i, row);
                continue;
            }
        }
        else
        {
            uint rb = 0u;
            const uint nid = avbdNodeIdWgsl(node);
            if (avbdNodeIsArtiWgsl(node))
            {
                const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
                const uint artiRemapId = pxgArenaU(bodySimArr + nid * 224u + 176u);
                if (artiRemapId < iter.totalArticulationCapacity)
                {
                    const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
                    if (base != 0xFFFFFFFFu)
                        rb = base + avbdNodeArtiLinkIdWgsl(node);
                }
            }
            else if (t.solverIndices != 0u)
            {
                rb = pxgArenaU(t.solverIndices + nid * 4u);
            }
            if (rb == 0u || rb >= t.numRigidBodies)
            {
                pxgArenaAtomicOr(t.invalid, 1u);
                avbdVolStContactWgsl(t.contacts, i, row);
                continue;
            }
            if (n4.w < -0.25f)
            {
                pxgArenaAtomicOr(t.invalid, 1u);
                avbdVolStContactWgsl(t.contacts, i, row);
                continue;
            }
            const uint bcAddr = iter.bodiesCold + rb * 112u;
            const PxgQuat startQ = pxgArenaLdQuat(bcAddr + 0u);
            const PxgVec3 startP = pxgArenaLdVec3(bcAddr + 16u);
            const float invMass = pxgArenaF(bcAddr + 40u);
            const PxgVec3 invInertia = pxgArenaLdVec3(bcAddr + 60u);
            const uint isDyn = pxgArenaU(bcAddr + 96u);
            const uint lpAddr = iter.livePoses + rb * 32u;
            const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);

            row.body = rb;
            row.isDynamic = (isDyn != 0u) ? 1u : 0u;
            row.startPoint = pWorld;
            row.localArm = pxgQuatRotateInv(startQ, pWorld - startP);
            row.rigidDisp = (lpP + pxgQuatRotate(lpQ, row.localArm)) - pWorld;
            if (row.isDynamic != 0u)
            {
                const PxgVec3 rW = pWorld - startP;
                const PxgVec3 rn = pxgQuatRotateInv(startQ, pxgCross(rW, row.normal));
                row.rigidMobility = invMass +
                    rn.x * rn.x * invInertia.x +
                    rn.y * rn.y * invInertia.y +
                    rn.z * rn.z * invInertia.z;
                if (t.dynamicCount != 0u)
                    pxgArenaAtomicAddU(t.dynamicCount, 1u);
            }
        }

        const uint sortedTet = pxgArenaU(t.tetToSorted + origTet * 4u);
        const AvbdVolElemWgsl elem = avbdVolLdElemWgsl(t.elements, sortedTet);
        row.next = sortedTet;
        row.vertex = PXG_MAX_U32;
        for (uint j = 0u; j < 4u; ++j)
        {
            const uint vNode = avbdVolElemNode(elem, j);
            const float4 vp4 = pxgArenaLdFloat4(b.simPosInvMass + vNode * 16u);
            const PxgVec3 vp = pxgVec3(vp4.x, vp4.y, vp4.z);
            const bool posEq = avbdVolVec3Eq(pWorld, vp);
            const bool wEq = (avbdVolVec4Get(row.weights, j) == 1.0f) &&
                (avbdVolVec4Get(row.weights, (j + 1u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 2u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 3u) & 3u) == 0.0f);
            if (!posEq && !wEq)
                continue;
            row.vertex = vNode;
            row.weights = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
            avbdVolVec4Set(row.weights, j, 1.0f);
            if (pxgArenaAtomicMinU(t.support + vNode * 4u, i) == PXG_MAX_U32)
            {
                const uint slotV = pxgArenaAtomicAddU(t.activeCounts + (t.nbColors + 1u) * 4u, 1u);
                pxgArenaSetU(t.activeVertices + slotV * 4u, vNode);
                if (t.stats != 0u) pxgArenaAtomicAddU(t.stats + 16u, 1u);
            }
            break;
        }
        avbdVolStContactWgsl(t.contacts, i, row);
    }
    pxgStorageGroupBarrier();

    for (uint i = tid; i < count; i += 128u)
    {
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, i);
        const uint sortedTet = row.next;
        if (sortedTet == PXG_MAX_U32)
            continue;
        if (row.vertex != PXG_MAX_U32)
        {
            const uint firstIdx = pxgArenaU(t.support + row.vertex * 4u);
            const AvbdVolContactWgsl first = avbdVolLdContactWgsl(t.contacts, firstIdx);
            if (row.body == first.body && avbdVolVec3Eq(row.normal, first.normal) &&
                row.gap == first.gap && row.friction == first.friction)
                continue;
        }
        const uint prev = pxgArenaAtomicExchangeU(t.heads + sortedTet * 4u, i);
        pxgArenaSetU(t.contacts + i * 104u + 48u, prev);
        if (prev != PXG_MAX_U32)
            continue;
        uint color = 0u;
        while (color + 1u < t.nbColors && sortedTet >= pxgArenaU(t.colors + (color + 1u) * 4u))
            ++color;
        const uint lane = pxgArenaAtomicAddU(t.activeCounts + color * 4u, 1u);
        const uint cBase = pxgArenaU(t.colors + color * 4u);
        pxgArenaSetU(t.activeTets + (cBase + lane) * 4u, sortedTet);
        pxgArenaAtomicOr(t.activeCounts + t.nbColors * 4u, 1u << color);
        if (t.stats != 0u) pxgArenaAtomicAddU(t.stats + 8u, 1u);
    }
    pxgStorageGroupBarrier();

    const uint activeMask = pxgWgUniform(pxgArenaU(t.activeCounts + t.nbColors * 4u));
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = pxgArenaU(t.activeCounts + c * 4u);
        const uint cBase = pxgArenaU(t.colors + c * 4u);
        for (uint k = tid; k < nActive; k += 128u)
        {
            const uint sortedTet = pxgArenaU(t.activeTets + (cBase + k) * 4u);
            uint keptHead = PXG_MAX_U32;
            uint keptCount = 0u;
            uint cur = pxgArenaU(t.heads + sortedTet * 4u);
            while (cur != PXG_MAX_U32)
            {
                const AvbdVolContactWgsl r = avbdVolLdContactWgsl(t.contacts, cur);
                const uint nxt = r.next;
                bool dup = false;
                for (uint p = keptHead; p != PXG_MAX_U32; p = pxgArenaU(t.contacts + p * 104u + 48u))
                {
                    const AvbdVolContactWgsl q = avbdVolLdContactWgsl(t.contacts, p);
                    const float wDiff = max(max(abs(r.weights.x - q.weights.x), abs(r.weights.y - q.weights.y)),
                                            max(abs(r.weights.z - q.weights.z), abs(r.weights.w - q.weights.w)));
                    if (r.body == q.body && wDiff < 1.0e-4f && avbdVolVec3Eq(r.normal, q.normal) &&
                        abs(r.gap - q.gap) < 1.0e-5f && r.friction == q.friction)
                    {
                        if (r.gap < q.gap)
                            pxgArenaSetF(t.contacts + p * 104u + 12u, r.gap);
                        dup = true;
                        break;
                    }
                }
                if (!dup)
                {
                    pxgArenaSetU(t.contacts + cur * 104u + 48u, keptHead);
                    keptHead = cur;
                    ++keptCount;
                }
                cur = nxt;
            }
            pxgArenaSetU(t.heads + sortedTet * 4u, keptHead);
            if (keptCount > AVBD_VOL_MAX_CONTACTS_PER_TET)
                pxgArenaAtomicOr(t.invalid, 16u);
        }
    }
}

void avbdVolSolveContactsWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, uint tid, uint tetSweeps)
{
    const uint activeMask = pxgWgUniform(pxgArenaU(t.activeCounts + t.nbColors * 4u));
    if (activeMask != 0u)
    {
        for (uint pass = 0u; pass < tetSweeps; ++pass)
        {
            for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
            {
                const uint c = firstbitlow(mask);
                const uint nActive = pxgArenaU(t.activeCounts + c * 4u);
                const uint cBase = pxgArenaU(t.colors + c * 4u);
                for (uint k = tid; k < nActive; k += 128u)
                    avbdVolProjectTetContactsWgsl(t, b, pxgArenaU(t.activeTets + (cBase + k) * 4u), (pass == 0u) ? 2u : 1u);
                pxgStorageGroupBarrier();
            }
        }
    }
    const uint count = pxgWgUniform(pxgArenaU(t.activeCounts + (t.nbColors + 1u) * 4u));
    if (count == 0u)
        return;
    for (uint k = tid; k < count; k += 128u)
    {
        const uint v = pxgArenaU(t.activeVertices + k * 4u);
        const uint rowIdx = pxgArenaU(t.support + v * 4u);
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, rowIdx);
        const float w = pxgArenaF(b.simPosInvMass + v * 16u + 12u);
        if (!(w > 0.0f))
        {
            if (row.gap < 0.0f) pxgArenaAtomicOr(t.invalid, 4u);
            continue;
        }
        const PxgVec3 freeDisp = (pxgArenaLdVec3(t.motion + v * 12u) - row.rigidDisp) - row.reaction * w;
        bool stick = false;
        const PxgVec3 resp = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        pxgArenaStVec3(t.contacts + rowIdx * 104u + 32u, resp / w);
        pxgArenaStVec3(t.motion + v * 12u, freeDisp + row.rigidDisp + resp);
    }
    pxgStorageGroupBarrier();
}

void avbdVolBeginWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, AvbdFullIterWgsl iter, float dt, uint tid)
{
    if (tid == 0u)
    {
        pxgArenaSetU(t.invalid, (pxgArenaU(t.volumeContacts) != 0u) ? 1u : 0u);
        if (t.dynamicCount != 0u)
            pxgArenaSetU(t.dynamicCount, 0u);
    }
    if (t.rigidAccum != 0u && t.numRigidBodies != 0u)
        avbdVolZeroAccumWgsl(t.rigidAccum, t.numRigidBodies, tid, true);
    const uint count = pxgWgUniform(pxgArenaU(t.rigidContacts));
    if (count != 0u)
    {
        for (uint i = tid; i < t.count; i += 128u)
            pxgArenaSetU(t.support + i * 4u, PXG_MAX_U32);
        if (tid <= t.nbColors + 1u)
            pxgArenaSetU(t.activeCounts + tid * 4u, 0u);
        for (uint i = tid; i < t.rows; i += 128u)
            pxgArenaSetU(t.heads + i * 4u, PXG_MAX_U32);
    }
    pxgStorageGroupBarrier();
    for (uint i = tid; i < t.count; i += 128u)
    {
        const float4 p = pxgArenaLdFloat4(b.simPosInvMass + i * 16u);
        const float4 v4 = pxgArenaLdFloat4(b.simVelInvMass + i * 16u);
        const PxgVec3 v = pxgVec3(v4.x, v4.y, v4.z);
        if (!(p.w >= 0.0f && avbdIsFiniteF(p.w) && avbdIsFiniteV3(v)))
            pxgArenaAtomicOr(t.invalid, 4u);
        pxgArenaStVec3(t.motion + i * 12u, (p.w > 0.0f) ? ((v + t.gravity * dt) * dt) : pxgVec3Zero());
    }
    if (count != 0u)
    {
        avbdVolCompileContactsWgsl(t, b, iter, count, tid);
        pxgStorageGroupBarrier();
        if (pxgWgUniformB(pxgArenaU(t.activeCounts + t.nbColors * 4u) != 0u))
            avbdVolSolveContactsWgsl(t, b, tid, 2u);
    }
    else
    {
        pxgStorageGroupBarrier();
    }
}

PxgVec3 avbdVolConstrainedMotionWgsl(AvbdVolumeTableWgsl t, uint v, float w, uint j,
    inout uint constrained, inout uint stickMask, inout PxgVec3 normal)
{
    PxgVec3 m = pxgArenaLdVec3(t.motion + v * 12u);
    const uint i = pxgArenaU(t.support + v * 4u);
    if (i != PXG_MAX_U32 && w > 0.0f)
    {
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, i);
        if (row.isDynamic != 0u)
            return m;
        const PxgVec3 freeDisp = (m - row.rigidDisp) - row.reaction * w;
        bool stick = false;
        const PxgVec3 resp = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        if (pxgDot(row.normal, freeDisp) + row.gap < 0.0f && (constrained == 0u || avbdVolVec3Eq(normal, row.normal)))
        {
            constrained |= (1u << j);
            if (stick) stickMask |= (1u << j);
            normal = row.normal;
        }
        m = freeDisp + row.rigidDisp + resp;
    }
    return m;
}

void avbdVolEliminateEmbeddedWgsl(
    AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, AvbdVolElemWgsl e,
    uint k, float weight[4], uint constrained, uint stickMask,
    inout AvbdVolSym3 At, inout AvbdVolSym3 An, inout PxgVec3 normal, inout bool splitNormal)
{
    const float wTotal = weight[0] + weight[1] + weight[2] + weight[3];
    float ebN[12];
    float ebT[12];
    uint cntN = 0u, cntT = 0u;
    uint ci = pxgArenaU(t.heads + k * 4u);
    for (uint cj = 0u; ci != PXG_MAX_U32 && cj < AVBD_VOL_MAX_CONTACTS_PER_TET; ++cj)
    {
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, ci);
        ci = row.next;
        if (row.isDynamic != 0u)
            continue;
        PxgVec3 disp = -row.rigidDisp;
        float mob = 0.0f;
        for (uint a = 0u; a < 4u; ++a)
        {
            const float bw = avbdVolVec4Get(row.weights, a);
            const uint vNode = avbdVolElemNode(e, a);
            mob += pxgArenaF(b.simPosInvMass + vNode * 16u + 12u) * bw * bw;
            disp += pxgArenaLdVec3(t.motion + vNode * 12u) * bw;
        }
        if (mob <= 0.0f)
            continue;
        const PxgVec3 freeDisp = disp - row.reaction * mob;
        bool stick = false;
        avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        if (pxgDot(row.normal, freeDisp) + row.gap < 0.0f && ((constrained == 0u && cntN == 0u) || avbdVolVec3Eq(normal, row.normal)))
        {
            normal = row.normal;
            if (cntN < 3u)
            {
                float u[4];
                for (uint a = 0u; a < 4u; ++a)
                    u[a] = ((constrained & (1u << a)) != 0u) ? 0.0f : avbdVolVec4Get(row.weights, a);
                for (uint p = 0u; p < cntN; ++p)
                {
                    float d = 0.0f;
                    for (uint a = 0u; a < 4u; ++a) d += weight[a] * ebN[p * 4u + a] * u[a];
                    for (uint a = 0u; a < 4u; ++a) u[a] -= d * ebN[p * 4u + a];
                }
                float norm2 = 0.0f;
                for (uint a = 0u; a < 4u; ++a) norm2 += weight[a] * u[a] * u[a];
                if (norm2 > 1.0e-10f * wTotal)
                {
                    const float invN = 1.0f / sqrt(norm2);
                    PxgVec3 q = pxgVec3Zero();
                    for (uint a = 0u; a < 4u; ++a)
                    {
                        ebN[cntN * 4u + a] = u[a] * invN;
                        q += avbdVolElemShape(e, a) * (weight[a] * ebN[cntN * 4u + a]);
                    }
                    avbdVolSym3AddOuter(An, q, -1.0f);
                    ++cntN;
                    splitNormal = true;
                }
            }
            if (stick && cntT < 3u)
            {
                float u[4];
                for (uint a = 0u; a < 4u; ++a)
                    u[a] = ((stickMask & (1u << a)) != 0u) ? 0.0f : avbdVolVec4Get(row.weights, a);
                for (uint p = 0u; p < cntT; ++p)
                {
                    float d = 0.0f;
                    for (uint a = 0u; a < 4u; ++a) d += weight[a] * ebT[p * 4u + a] * u[a];
                    for (uint a = 0u; a < 4u; ++a) u[a] -= d * ebT[p * 4u + a];
                }
                float norm2 = 0.0f;
                for (uint a = 0u; a < 4u; ++a) norm2 += weight[a] * u[a] * u[a];
                if (norm2 > 1.0e-10f * wTotal)
                {
                    const float invN = 1.0f / sqrt(norm2);
                    PxgVec3 q = pxgVec3Zero();
                    for (uint a = 0u; a < 4u; ++a)
                    {
                        ebT[cntT * 4u + a] = u[a] * invN;
                        q += avbdVolElemShape(e, a) * (weight[a] * ebT[cntT * 4u + a]);
                    }
                    avbdVolSym3AddOuter(At, q, -1.0f);
                    ++cntT;
                }
            }
        }
    }
}

void avbdVolUpdateMaterialFreeWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, float dt, uint tid, uint sweep)
{
    const float dt2 = dt * dt;
    const uint nbColors = pxgWgUniform(t.nbColors);
    for (uint col = 0u; col < nbColors; ++col)
    {
        const uint beginIdx = pxgArenaU(t.colors + col * 4u);
        const uint endIdx = pxgArenaU(t.colors + (col + 1u) * 4u);
        for (uint k = beginIdx + tid; k < endIdx; k += 128u)
        {
            const AvbdVolElemWgsl e = avbdVolLdElemWgsl(t.elements, k);
            const uint base = e.n0;
            const float4 origin = pxgArenaLdFloat4(b.simPosInvMass + base * 16u);
            const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
            const PxgVec3 baseMotion = pxgArenaLdVec3(t.motion + base * 12u);
            PxgVec3 x[4];
            float weight[4];
            x[0] = pxgVec3Zero();
            const float vScale = dt2 * e.volume;
            weight[0] = origin.w * vScale;
            for (uint j = 1u; j < 4u; ++j)
            {
                const uint v = avbdVolElemNode(e, j);
                const float4 p = pxgArenaLdFloat4(b.simPosInvMass + v * 16u);
                x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (pxgArenaLdVec3(t.motion + v * 12u) - baseMotion);
                weight[j] = p.w * vScale;
            }
            const PxgMat33 previous = (sweep != 0u) ? pxgArenaLdMat33(t.stress + k * 36u)
                : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
            PxgMat33 change;
            AvbdVolSym3 At = avbdVolSym3Zero();
            AvbdVolSym3 An = avbdVolSym3Zero();
            for (uint j = 0u; j < 4u; ++j)
                avbdVolSym3AddOuter(At, avbdVolElemShape(e, j), weight[j]);
            if (!avbdVolStressStepMetrics(e.shape1, e.shape2, e.shape3, x[0], x[1], x[2], x[3],
                t.mu, t.lambda, previous, change, At, false, An, pxgVec3Zero()))
            {
                pxgArenaStMat33(t.stress + k * 36u, pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero()));
                pxgArenaAtomicOr(t.invalid, 2u);
                continue;
            }
            for (uint j = 0u; j < 4u; ++j)
            {
                const uint v = avbdVolElemNode(e, j);
                const PxgVec3 curM = pxgArenaLdVec3(t.motion + v * 12u);
                pxgArenaStVec3(t.motion + v * 12u, curM - pxgMat33Transform(change, avbdVolElemShape(e, j)) * weight[j]);
            }
            pxgArenaStMat33(t.stress + k * 36u, pxgMat33(
                previous.column0 + change.column0,
                previous.column1 + change.column1,
                previous.column2 + change.column2));
        }
        pxgStorageGroupBarrier();
    }
}

void avbdVolUpdateMaterialContactsWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, float dt, uint tid, uint sweep)
{
    const float dt2 = dt * dt;
    const bool anyEmbedded = (pxgArenaU(t.activeCounts + t.nbColors * 4u) != 0u);
    const uint nbColors = pxgWgUniform(t.nbColors);
    for (uint col = 0u; col < nbColors; ++col)
    {
        const uint beginIdx = pxgArenaU(t.colors + col * 4u);
        const uint endIdx = pxgArenaU(t.colors + (col + 1u) * 4u);
        for (uint k = beginIdx + tid; k < endIdx; k += 128u)
        {
            const AvbdVolElemWgsl e = avbdVolLdElemWgsl(t.elements, k);
            const bool hasTetContacts = anyEmbedded && (pxgArenaU(t.heads + k * 4u) != PXG_MAX_U32);
            if (hasTetContacts)
                avbdVolProjectTetContactsWgsl(t, b, k, 2u);
            const uint base = e.n0;
            uint constrained = 0u, stickMask = 0u;
            PxgVec3 normal = pxgVec3Zero();
            const float4 origin = pxgArenaLdFloat4(b.simPosInvMass + base * 16u);
            const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
            const PxgVec3 baseMotion = avbdVolConstrainedMotionWgsl(t, base, origin.w, 0u, constrained, stickMask, normal);
            PxgVec3 x[4];
            float weight[4];
            x[0] = pxgVec3Zero();
            const float vScale = dt2 * e.volume;
            weight[0] = origin.w * vScale;
            for (uint j = 1u; j < 4u; ++j)
            {
                const uint v = avbdVolElemNode(e, j);
                const float4 p = pxgArenaLdFloat4(b.simPosInvMass + v * 16u);
                const PxgVec3 cm = avbdVolConstrainedMotionWgsl(t, v, p.w, j, constrained, stickMask, normal);
                x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (cm - baseMotion);
                weight[j] = p.w * vScale;
            }
            AvbdVolSym3 At = avbdVolSym3Zero();
            AvbdVolSym3 An = avbdVolSym3Zero();
            for (uint j = 0u; j < 4u; ++j)
            {
                if ((stickMask & (1u << j)) == 0u) avbdVolSym3AddOuter(At, avbdVolElemShape(e, j), weight[j]);
                if ((constrained & (1u << j)) == 0u) avbdVolSym3AddOuter(An, avbdVolElemShape(e, j), weight[j]);
            }
            bool splitNormal = ((constrained & ~stickMask) != 0u);
            if (hasTetContacts)
                avbdVolEliminateEmbeddedWgsl(t, b, e, k, weight, constrained, stickMask, At, An, normal, splitNormal);
            const PxgMat33 previous = (sweep != 0u) ? pxgArenaLdMat33(t.stress + k * 36u)
                : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
            PxgMat33 change;
            if (!avbdVolStressStepMetrics(e.shape1, e.shape2, e.shape3, x[0], x[1], x[2], x[3],
                t.mu, t.lambda, previous, change, At, splitNormal, An, normal))
            {
                pxgArenaStMat33(t.stress + k * 36u, pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero()));
                pxgArenaAtomicOr(t.invalid, 2u);
                continue;
            }
            for (uint j = 0u; j < 4u; ++j)
            {
                const uint v = avbdVolElemNode(e, j);
                const PxgVec3 curM = pxgArenaLdVec3(t.motion + v * 12u);
                pxgArenaStVec3(t.motion + v * 12u, curM - pxgMat33Transform(change, avbdVolElemShape(e, j)) * weight[j]);
            }
            pxgArenaStMat33(t.stress + k * 36u, pxgMat33(
                previous.column0 + change.column0,
                previous.column1 + change.column1,
                previous.column2 + change.column2));
            if (hasTetContacts)
                avbdVolProjectTetContactsWgsl(t, b, k, 2u);
        }
        pxgStorageGroupBarrier();
    }
}

void avbdVolPrimalWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, AvbdFullIterWgsl iter, float dt, uint tid, uint sweep)
{
    if (pxgWgUniformB(pxgArenaU(t.rigidContacts) != 0u))
    {
        const bool hasDyn = pxgWgUniformB(t.dynamicCount != 0u && pxgArenaU(t.dynamicCount) != 0u);
        avbdVolUpdateMaterialContactsWgsl(t, b, dt, tid, sweep);
        if (hasDyn)
        {
            const uint pairs = (sweep == 3u) ? 8u : 4u;
            for (uint p = 0u; p < pairs; ++p)
            {
                avbdVolSolveContactsWgsl(t, b, tid, 2u);
                avbdVolZeroAccumWgsl(t.rigidAccum, t.numRigidBodies, tid, false);
                pxgStorageGroupBarrier();
                avbdVolAccumulateDynamicRigidsWgsl(t, b, iter, dt, tid);
                pxgStorageGroupBarrier();
                avbdVolSolveCoupledRigidsWgsl(iter, t.rigidAccum, t.numRigidBodies, tid);
                pxgStorageGroupBarrier();
                avbdVolRefreshDynamicRowsWgsl(t, iter, tid);
                pxgStorageGroupBarrier();
            }
            avbdVolSolveContactsWgsl(t, b, tid, 2u);
        }
        else
        {
            avbdVolSolveContactsWgsl(t, b, tid, (sweep == 3u) ? 16u : 2u);
        }
    }
    else
    {
        avbdVolUpdateMaterialFreeWgsl(t, b, dt, tid, sweep);
    }
}

void avbdVolPublishWgsl(AvbdVolumeTableWgsl t, AvbdSoftBodyViewWgsl b, float dt, uint tid)
{
    for (uint k = tid; k < t.rows; k += 128u)
    {
        const AvbdVolElemWgsl e = avbdVolLdElemWgsl(t.elements, k);
        PxgVec3 st[4], en[4];
        for (uint j = 0u; j < 4u; ++j)
        {
            const uint v = avbdVolElemNode(e, j);
            const float4 p = pxgArenaLdFloat4(b.simPosInvMass + v * 16u);
            st[j] = pxgVec3(p.x, p.y, p.z);
            en[j] = st[j] + pxgArenaLdVec3(t.motion + v * 12u);
        }
        if (!avbdVolPath(e.shape1, e.shape2, e.shape3, st[0], st[1], st[2], st[3], en[0], en[1], en[2], en[3]))
            pxgArenaAtomicOr(t.invalid, 8u);
    }
    pxgStorageGroupBarrier();
    if (pxgWgUniformB(pxgArenaU(t.invalid) != 0u))
    {
        if (tid == 0u)
            pxgArenaSetU(t.failure, pxgArenaU(t.invalid));
        return;
    }
    for (uint i = tid; i < t.count; i += 128u)
    {
        const float4 prev = pxgArenaLdFloat4(b.simPosInvMass + i * 16u);
        const PxgVec3 mot = pxgArenaLdVec3(t.motion + i * 12u);
        const PxgVec3 x = pxgVec3(prev.x, prev.y, prev.z) + mot;
        const PxgVec3 v = mot / dt;
        pxgArenaStFloat4(b.simPosInvMass + i * 16u, float4(x.x, x.y, x.z, prev.w));
        pxgArenaStFloat4(b.simVelInvMass + i * 16u, float4(v.x, v.y, v.z, prev.w));
    }
    pxgStorageGroupBarrier();
    for (uint i = tid; i < b.numVerts; i += 128u)
    {
        const uint remapTet = pxgArenaU(b.vertsRemapGM + i * 4u);
        const uint4 tet = pxgArenaLdUint4(b.simTetIndices + remapTet * 16u);
        const float4 w = pxgArenaLdFloat4(b.vertsBaryGM + i * 16u);
        const float4 p0 = pxgArenaLdFloat4(b.simPosInvMass + tet.x * 16u);
        const float4 p1 = pxgArenaLdFloat4(b.simPosInvMass + tet.y * 16u);
        const float4 p2 = pxgArenaLdFloat4(b.simPosInvMass + tet.z * 16u);
        const float4 p3 = pxgArenaLdFloat4(b.simPosInvMass + tet.w * 16u);
        pxgArenaStFloat4(b.posInvMass + i * 16u, p0 * w.x + p1 * w.y + p2 * w.z + p3 * w.w);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl table = avbdVolLdTableWgsl(tablePtr);
    const AvbdSoftBodyViewWgsl body = avbdVolLdSoftBodyWgsl(bodies, table.slot);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const uint tid = gtid.x;

    avbdVolBeginWgsl(table, body, iter, dt, tid);
    for (uint it = 0u; it < AVBD_GPU_ITERATIONS; ++it)
    {
        avbdVolPrimalWgsl(table, body, iter, dt, tid, it);
        pxgStorageGroupBarrier();
    }
    avbdVolPublishWgsl(table, body, dt, tid);
    if (tid == 0u && pxgArenaU(table.invalid) != 0u)
        pxgArenaAtomicOr(iter.counters + 60u, 2u);
    if (pxgWgUniformB(table.dynamicCount != 0u && pxgArenaU(table.dynamicCount) != 0u))
    {
        pxgStorageGroupBarrier();
        avbdVolCommitCoupledRigidsWgsl(iter, table.rigidAccum, table.numRigidBodies, table.hasJoints,
            invDt, pxgArenaU(table.invalid) != 0u, tid);
    }
}

// ===========================================================================
// Unified two-way Cloth <-> Dynamic Rigid Coupling Kernels (WGSL)
// ===========================================================================

PxgVec3 avbdClothSupportForceWgsl(PxgVec3 n, float planeW, PxgVec3 endPt, float mu, float4 state, PxgVec3 pMix,
    out float sn, out float st)
{
    const PxgVec3 d = pMix - endPt;
    const PxgVec3 stV = pxgVec3(state.x, state.y, state.z);
    const float fn = min(0.0f, pxgDot(stV, n) + state.w * (pxgDot(n, pMix) - planeW));
    sn = (fn < 0.0f) ? state.w : 0.0f;
    const float metric = state.w * 0.5f;
    const PxgVec3 trial = stV + d * metric;
    const PxgVec3 tangent = trial - n * pxgDot(n, trial);
    const float len = pxgMagnitude(tangent);
    const float cap = -fn * mu;
    const float scale = (len > cap && len > 0.0f) ? (cap / len) : 1.0f;
    st = (cap > 0.0f) ? (metric * scale) : 0.0f;
    return n * fn + tangent * scale;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledRigidSolveLaunch(
    uint avbdDescPtr,
    uint solverCoreDesc,
    uint sharedDesc,
    uint accum,
    uint numRigidBodies,
    uint iterIdx,
    uint3 gtid : SV_GroupThreadID)
{
    if (pxgWgUniformB(avbdDescPtr == 0u || accum == 0u || numRigidBodies <= 1u))
        return;
    const uint ogcCounts = pxgWgUniform(pxgArenaU(avbdDescPtr + 160u));
    const uint maxDynRows = pxgWgUniform(pxgArenaU(avbdDescPtr + 376u));
    const uint dynCount = pxgWgUniform((ogcCounts != 0u) ? min(pxgArenaU(ogcCounts + 20u), maxDynRows) : 0u);
    if (pxgWgUniformB(dynCount == 0u))
        return;

    const uint dynRows = pxgWgUniform(pxgArenaU(avbdDescPtr + 368u));
    const uint clothMetasBase = pxgWgUniform(pxgArenaU(avbdDescPtr + 0u));
    if (pxgWgUniformB(dynRows == 0u || clothMetasBase == 0u))
        return;

    const uint ogcNormalC0 = pxgArenaU(avbdDescPtr + 184u);
    const uint ogcTan0Mu = pxgArenaU(avbdDescPtr + 192u);
    const uint ogcDualState = pxgArenaU(avbdDescPtr + 216u);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint tid = gtid.x;

    avbdVolZeroAccumWgsl(accum, numRigidBodies, tid, iterIdx == 0u);
    pxgStorageGroupBarrier();

    for (uint i = tid; i < dynCount; i += 128u)
    {
        const uint rBase = dynRows + i * 80u;
        const float4 f0 = pxgArenaLdFloat4(rBase + 0u);
        const float4 f1 = pxgArenaLdFloat4(rBase + 16u);
        const float4 f2 = pxgArenaLdFloat4(rBase + 32u);
        const uint4  u3 = pxgArenaLdUint4(rBase + 48u);
        const uint4  u4 = pxgArenaLdUint4(rBase + 64u);
        const uint rb = u3.w;
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(f2.w);
        const uint lpAddr = iter.livePoses + rb * 32u;
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const PxgVec3 localAnchor = pxgVec3(f0.x, f0.y, f0.z);
        const PxgVec3 localNormal = pxgVec3(f1.x, f1.y, f1.z);
        const PxgVec3 rArm = pxgQuatRotate(lpQ, localAnchor);
        const PxgVec3 n = pxgQuatRotate(lpQ, localNormal);
        const PxgVec3 endPt = lpP + rArm;
        const float planeW = pxgDot(n, endPt) - f0.w;

        const uint metaAddr = clothMetasBase + u4.y * 128u;
        const uint posPtr = pxgArenaU(metaAddr + 0u);
        const uint vertBase = pxgArenaU(metaAddr + 48u);
        PxgVec3 pMix = pxgVec3Zero();
        if (u4.x == 1u)
        {
            const float4 p0 = pxgArenaLdFloat4(posPtr + (u3.x - vertBase) * 16u);
            pMix = pxgVec3(p0.x, p0.y, p0.z);
        }
        else
        {
            const float4 p0 = pxgArenaLdFloat4(posPtr + (u3.x - vertBase) * 16u);
            const float4 p1 = pxgArenaLdFloat4(posPtr + (u3.y - vertBase) * 16u);
            const float4 p2 = pxgArenaLdFloat4(posPtr + (u3.z - vertBase) * 16u);
            pMix = pxgVec3(p0.x, p0.y, p0.z) * f2.x +
                   pxgVec3(p1.x, p1.y, p1.z) * f2.y +
                   pxgVec3(p2.x, p2.y, p2.z) * f2.z;
        }

        const float4 dual = pxgArenaLdFloat4(ogcDualState + ogcIdx * 16u);
        float sn = 0.0f, st = 0.0f;
        const PxgVec3 fOnRigid = avbdClothSupportForceWgsl(n, planeW, endPt, f1.w, dual, pMix, sn, st);
        avbdVolAtomicAccumContactWgsl(accum + rb * 304u, fOnRigid, rArm, n, sn, st);
    }
    pxgStorageGroupBarrier();

    avbdVolSolveCoupledRigidsWgsl(iter, accum, numRigidBodies, tid);
    pxgStorageGroupBarrier();

    for (uint i = tid; i < dynCount; i += 128u)
    {
        const uint rBase = dynRows + i * 80u;
        const float4 f0 = pxgArenaLdFloat4(rBase + 0u);
        const float4 f1 = pxgArenaLdFloat4(rBase + 16u);
        const float4 f2 = pxgArenaLdFloat4(rBase + 32u);
        const uint rb = pxgArenaU(rBase + 60u);
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(f2.w);
        const uint lpAddr = iter.livePoses + rb * 32u;
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const PxgVec3 localAnchor = pxgVec3(f0.x, f0.y, f0.z);
        const PxgVec3 localNormal = pxgVec3(f1.x, f1.y, f1.z);
        const PxgVec3 n = pxgQuatRotate(lpQ, localNormal);
        const PxgVec3 endPt = lpP + pxgQuatRotate(lpQ, localAnchor);
        pxgArenaStFloat4(ogcNormalC0 + ogcIdx * 16u, float4(n.x, n.y, n.z, pxgDot(n, endPt) - f0.w));
        pxgArenaStFloat4(ogcTan0Mu + ogcIdx * 16u, float4(endPt.x, endPt.y, endPt.z, f1.w));
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledRigidCommitLaunch(
    uint avbdDescPtr,
    uint solverCoreDesc,
    uint sharedDesc,
    uint accum,
    uint numRigidBodies,
    uint hasJoints,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (avbdDescPtr == 0u || accum == 0u || numRigidBodies <= 1u)
        return;
    const uint ogcCounts = pxgArenaU(avbdDescPtr + 160u);
    const uint maxDynRows = pxgArenaU(avbdDescPtr + 376u);
    const uint dynCount = (ogcCounts != 0u) ? min(pxgArenaU(ogcCounts + 20u), maxDynRows) : 0u;
    if (dynCount == 0u)
        return;

    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint gIdx = gid.x * 128u + gtid.x;
    if (pxgArenaU(ogcCounts + 4u) != 0u)
    {
        if (gIdx == 0u)
            pxgArenaAtomicOr(iter.counters + 60u, 2u);
        return;
    }
    const uint b = 1u + gIdx;
    if (b < numRigidBodies)
        avbdVolCommitCoupledRigidBodyWgsl(iter, accum, b, hasJoints, iter.invDtF32);
}

// ===========================================================================
// Multi-Workgroup Soft-Rigid & Volume Kernels (WGSL)
// ===========================================================================

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSoftRigidZeroAccumLaunch(
    uint accum,
    uint numRigidBodies,
    uint clearTouched,
    uint gatePtr,
    uint gateWordIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (accum == 0u)
        return;
    if (gatePtr != 0u && pxgArenaU(gatePtr + gateWordIdx * 4u) == 0u)
        return;
    const uint b = gid.x * 128u + gtid.x;
    if (b < numRigidBodies)
        avbdVolZeroAccumBodyWgsl(accum, b, clearTouched != 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSoftRigidSolveLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint accum,
    uint numRigidBodies,
    uint gatePtr,
    uint gateWordIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (accum == 0u || numRigidBodies <= 1u)
        return;
    if (gatePtr != 0u && pxgArenaU(gatePtr + gateWordIdx * 4u) == 0u)
        return;
    const uint b = 1u + gid.x * 128u + gtid.x;
    if (b < numRigidBodies)
        avbdVolSolveCoupledRigidBodyWgsl(avbdLdFullIterWgsl(sharedDesc), accum, b);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSoftRigidMarkRowsLaunch(
    uint sharedDesc,
    uint gatePtr,
    uint gateWordIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gatePtr != 0u && pxgArenaU(gatePtr + gateWordIdx * 4u) == 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
        return;
    const uint numRows = pxgArenaU(iter.counters + 0u);
    for (uint r = gid.x * 128u + gtid.x; r < numRows; r += totalThreads)
    {
        const uint rowAddr = iter.rowsPrimal + r * 128u;
        const uint bA = pxgArenaU(rowAddr + 64u);
        const uint bB = pxgArenaU(rowAddr + 68u);
        const bool dynA = (bA < iter.totalBodies) && (pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u);
        const bool dynB = (bB < iter.totalBodies) && (pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u);
        const bool coupledA = dynA && (pxgArenaU(iter.bodiesCold + bA * 112u + 104u) != 0u);
        const bool coupledB = dynB && (pxgArenaU(iter.bodiesCold + bB * 112u + 104u) != 0u);
        if ((coupledA || coupledB) && (!dynA || coupledA) && (!dynB || coupledB))
            pxgArenaSetU(rowAddr + 72u, pxgArenaU(rowAddr + 72u) | AVBD_GPU_ROW_COUPLED_JOINT);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledAccumLaunch(
    uint avbdDescPtr,
    uint sharedDesc,
    uint accum,
    uint numRigidBodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (avbdDescPtr == 0u || accum == 0u || numRigidBodies <= 1u)
        return;
    const uint ogcCounts = pxgArenaU(avbdDescPtr + 160u);
    const uint maxDynRows = pxgArenaU(avbdDescPtr + 376u);
    const uint dynCount = (ogcCounts != 0u) ? min(pxgArenaU(ogcCounts + 20u), maxDynRows) : 0u;
    if (dynCount == 0u)
        return;
    const uint dynRows = pxgArenaU(avbdDescPtr + 368u);
    const uint clothMetasBase = pxgArenaU(avbdDescPtr + 0u);
    const uint ogcDualState = pxgArenaU(avbdDescPtr + 216u);
    if (dynRows == 0u || clothMetasBase == 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    for (uint i = gid.x * 128u + gtid.x; i < dynCount; i += totalThreads)
    {
        const uint rBase = dynRows + i * 80u;
        const float4 f0 = pxgArenaLdFloat4(rBase + 0u);
        const float4 f1 = pxgArenaLdFloat4(rBase + 16u);
        const float4 f2 = pxgArenaLdFloat4(rBase + 32u);
        const uint4  u3 = pxgArenaLdUint4(rBase + 48u);
        const uint4  u4 = pxgArenaLdUint4(rBase + 64u);
        const uint rb = u3.w;
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(f2.w);
        const uint lpAddr = iter.livePoses + rb * 32u;
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const PxgVec3 localAnchor = pxgVec3(f0.x, f0.y, f0.z);
        const PxgVec3 localNormal = pxgVec3(f1.x, f1.y, f1.z);
        const PxgVec3 rArm = pxgQuatRotate(lpQ, localAnchor);
        const PxgVec3 n = pxgQuatRotate(lpQ, localNormal);
        const PxgVec3 endPt = lpP + rArm;
        const float planeW = pxgDot(n, endPt) - f0.w;

        const uint metaAddr = clothMetasBase + u4.y * 128u;
        const uint posPtr = pxgArenaU(metaAddr + 0u);
        const uint vertBase = pxgArenaU(metaAddr + 48u);
        PxgVec3 pMix = pxgVec3Zero();
        if (u4.x == 1u)
        {
            const float4 p0 = pxgArenaLdFloat4(posPtr + (u3.x - vertBase) * 16u);
            pMix = pxgVec3(p0.x, p0.y, p0.z);
        }
        else
        {
            const float4 p0 = pxgArenaLdFloat4(posPtr + (u3.x - vertBase) * 16u);
            const float4 p1 = pxgArenaLdFloat4(posPtr + (u3.y - vertBase) * 16u);
            const float4 p2 = pxgArenaLdFloat4(posPtr + (u3.z - vertBase) * 16u);
            pMix = pxgVec3(p0.x, p0.y, p0.z) * f2.x +
                   pxgVec3(p1.x, p1.y, p1.z) * f2.y +
                   pxgVec3(p2.x, p2.y, p2.z) * f2.z;
        }
        const float4 dual = pxgArenaLdFloat4(ogcDualState + ogcIdx * 16u);
        float sn = 0.0f, st = 0.0f;
        const PxgVec3 fOnRigid = avbdClothSupportForceWgsl(n, planeW, endPt, f1.w, dual, pMix, sn, st);
        avbdVolAtomicAccumContactWgsl(accum + rb * 304u, fOnRigid, rArm, n, sn, st);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuClothCoupledRefreshLaunch(
    uint avbdDescPtr,
    uint sharedDesc,
    uint numRigidBodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (avbdDescPtr == 0u || numRigidBodies <= 1u)
        return;
    const uint ogcCounts = pxgArenaU(avbdDescPtr + 160u);
    const uint maxDynRows = pxgArenaU(avbdDescPtr + 376u);
    const uint dynCount = (ogcCounts != 0u) ? min(pxgArenaU(ogcCounts + 20u), maxDynRows) : 0u;
    if (dynCount == 0u)
        return;
    const uint dynRows = pxgArenaU(avbdDescPtr + 368u);
    if (dynRows == 0u)
        return;
    const uint ogcNormalC0 = pxgArenaU(avbdDescPtr + 184u);
    const uint ogcTan0Mu = pxgArenaU(avbdDescPtr + 192u);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    for (uint i = gid.x * 128u + gtid.x; i < dynCount; i += totalThreads)
    {
        const uint rBase = dynRows + i * 80u;
        const float4 f0 = pxgArenaLdFloat4(rBase + 0u);
        const float4 f1 = pxgArenaLdFloat4(rBase + 16u);
        const float4 f2 = pxgArenaLdFloat4(rBase + 32u);
        const uint rb = pxgArenaU(rBase + 60u);
        if (rb == 0u || rb >= numRigidBodies)
            continue;
        const uint ogcIdx = asuint(f2.w);
        const uint lpAddr = iter.livePoses + rb * 32u;
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const PxgVec3 localAnchor = pxgVec3(f0.x, f0.y, f0.z);
        const PxgVec3 localNormal = pxgVec3(f1.x, f1.y, f1.z);
        const PxgVec3 n = pxgQuatRotate(lpQ, localNormal);
        const PxgVec3 endPt = lpP + pxgQuatRotate(lpQ, localAnchor);
        pxgArenaStFloat4(ogcNormalC0 + ogcIdx * 16u, float4(n.x, n.y, n.z, pxgDot(n, endPt) - f0.w));
        pxgArenaStFloat4(ogcTan0Mu + ogcIdx * 16u, float4(endPt.x, endPt.y, endPt.z, f1.w));
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolBeginInitLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const float dt = avbdLdFullIterWgsl(sharedDesc).dt;
    const uint gIdx = gid.x * 128u + gtid.x;
    if (gIdx == 0u)
    {
        pxgArenaSetU(t.invalid, (pxgArenaU(t.volumeContacts) != 0u) ? 1u : 0u);
        if (t.dynamicCount != 0u)
            pxgArenaSetU(t.dynamicCount, 0u);
    }
    if (t.rigidAccum != 0u)
    {
        for (uint rb = gIdx; rb < t.numRigidBodies; rb += totalThreads)
            avbdVolZeroAccumBodyWgsl(t.rigidAccum, rb, true);
    }
    for (uint i = gIdx; i <= t.nbColors + 1u; i += totalThreads)
        pxgArenaSetU(t.activeCounts + i * 4u, 0u);
    for (uint i = gIdx; i < t.rows; i += totalThreads)
        pxgArenaSetU(t.heads + i * 4u, PXG_MAX_U32);
    for (uint i = gIdx; i < t.count; i += totalThreads)
    {
        pxgArenaSetU(t.support + i * 4u, PXG_MAX_U32);
        const float4 p = pxgArenaLdFloat4(b.simPosInvMass + i * 16u);
        const float4 v4 = pxgArenaLdFloat4(b.simVelInvMass + i * 16u);
        const PxgVec3 v = pxgVec3(v4.x, v4.y, v4.z);
        if (!(p.w >= 0.0f && avbdIsFiniteF(p.w) && avbdIsFiniteV3(v)))
            pxgArenaAtomicOr(t.invalid, 4u);
        pxgArenaStVec3(t.motion + i * 12u, (p.w > 0.0f) ? ((v + t.gravity * dt) * dt) : pxgVec3Zero());
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCompilePass1Launch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    const uint count = pxgArenaU(t.rigidContacts);
    if (count == 0u)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint gIdx = gid.x * 128u + gtid.x;
    if (count > t.npCapacity || b.numTetsGM != t.rows || b.numVertsGM != t.count)
    {
        if (gIdx == 0u) pxgArenaAtomicOr(t.invalid, 16u);
        return;
    }
    if (gIdx == 0u && t.stats != 0u)
    {
        pxgArenaAtomicAddU(t.stats + 0u, 1u);
        pxgArenaAtomicAddU(t.stats + 4u, count);
        pxgArenaAtomicMaxU(t.stats + 12u, count);
    }
    for (uint i = gIdx; i < count; i += totalThreads)
    {
        AvbdVolContactWgsl row;
        row.normal = pxgVec3Zero();
        row.gap = 0.0f;
        row.weights = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        row.reaction = pxgVec3Zero();
        row.friction = 0.0f;
        row.next = PXG_MAX_U32;
        row.vertex = PXG_MAX_U32;
        row.localArm = pxgVec3Zero();
        row.body = 0u;
        row.startPoint = pxgVec3Zero();
        row.rigidMobility = 0.0f;
        row.rigidDisp = pxgVec3Zero();
        row.isDynamic = 0u;
        avbdVolStContactWgsl(t.contacts, i, row);

        const uint infoAddr = t.npInfo + i * 16u;
        const PxgNodeIndexWgsl node = pxgArenaLdNodeIndexWgsl(infoAddr + 0u);
        const uint key = pxgArenaU(infoAddr + 8u);
        const uint rigidMatWord = pxgArenaU(infoAddr + 12u);
        const uint origTet = key & AVBD_VOL_MAX_TET_ID;
        const uint sbId = key >> 20u;
        if (sbId != t.slot)
        {
            pxgArenaAtomicOr(t.invalid, 1u);
            continue;
        }
        if (avbdNodeIsArtiWgsl(node) &&
            (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u))
        {
            pxgArenaAtomicOr(t.invalid, 1u);
            continue;
        }
        if (origTet == AVBD_VOL_MAX_TET_ID)
            continue;
        const uint rigidMatIdx = rigidMatWord & 0x7FFFFFFFu;
        const uint volMatIdx = pxgArenaLdU16(b.materialIndices + origTet * 2u);
        if (origTet >= t.rows || rigidMatIdx >= t.npRigidMaterialCount || volMatIdx >= t.npVolumeMaterialCount)
        {
            pxgArenaAtomicOr(t.invalid, 32u);
            continue;
        }
        const float4 n4 = pxgArenaLdFloat4(t.npNormals + i * 16u);
        const float4 p4 = pxgArenaLdFloat4(t.npPoints + i * 16u);
        const float4 bc4 = pxgArenaLdFloat4(t.npBarycentrics + i * 16u);
        const float rigidFric = pxgArenaF(t.npRigidMaterials + rigidMatIdx * 24u + 0u);
        const uint fricMode = pxgArenaLdU8(t.npRigidMaterials + rigidMatIdx * 24u + 18u);
        const float volFric = pxgArenaF(t.npVolumeMaterials + volMatIdx * 32u + 8u);

        row.weights = pxgVec4(bc4.x, bc4.y, bc4.z, bc4.w);
        row.normal = pxgVec3(n4.x, n4.y, n4.z);
        row.gap = n4.w - p4.w;
        row.friction = avbdVolCombineFriction(rigidFric, volFric, fricMode);
        row.reaction = pxgVec3Zero();
        const PxgVec3 pWorld = pxgVec3(p4.x, p4.y, p4.z);

        if (!avbdVolIsNormalized(row.normal) || !avbdVolVec4IsFinite(row.weights) ||
            abs(bc4.x + bc4.y + bc4.z + bc4.w - 1.0f) > 1.0e-4f || !avbdIsFiniteF(row.gap) ||
            !avbdIsFiniteF(row.friction) || row.friction < 0.0f || !avbdIsFiniteV3(pWorld))
        {
            pxgArenaAtomicOr(t.invalid, 32u);
            avbdVolStContactWgsl(t.contacts, i, row);
            continue;
        }

        if (avbdNodeIsStaticWgsl(node))
        {
            const float roundoff = 32.0f * AVBD_VOL_EPS_F32 * (1.0f + pxgMagnitude(pWorld));
            if (n4.w < -roundoff)
            {
                pxgArenaAtomicOr(t.invalid, 1u);
                avbdVolStContactWgsl(t.contacts, i, row);
                continue;
            }
        }
        else
        {
            uint rb = 0u;
            const uint nid = avbdNodeIdWgsl(node);
            if (avbdNodeIsArtiWgsl(node))
            {
                const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
                const uint artiRemapId = pxgArenaU(bodySimArr + nid * 224u + 176u);
                if (artiRemapId < iter.totalArticulationCapacity)
                {
                    const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
                    if (base != 0xFFFFFFFFu)
                        rb = base + avbdNodeArtiLinkIdWgsl(node);
                }
            }
            else if (t.solverIndices != 0u)
            {
                rb = pxgArenaU(t.solverIndices + nid * 4u);
            }
            if (rb == 0u || rb >= t.numRigidBodies || n4.w < -0.25f)
            {
                pxgArenaAtomicOr(t.invalid, 1u);
                avbdVolStContactWgsl(t.contacts, i, row);
                continue;
            }
            const uint bcAddr = iter.bodiesCold + rb * 112u;
            const PxgQuat startQ = pxgArenaLdQuat(bcAddr + 0u);
            const PxgVec3 startP = pxgArenaLdVec3(bcAddr + 16u);
            const float invMass = pxgArenaF(bcAddr + 40u);
            const PxgVec3 invInertia = pxgArenaLdVec3(bcAddr + 60u);
            const uint isDyn = pxgArenaU(bcAddr + 96u);
            const uint lpAddr = iter.livePoses + rb * 32u;
            const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);

            row.body = rb;
            row.isDynamic = (isDyn != 0u) ? 1u : 0u;
            row.startPoint = pWorld;
            row.localArm = pxgQuatRotateInv(startQ, pWorld - startP);
            row.rigidDisp = (lpP + pxgQuatRotate(lpQ, row.localArm)) - pWorld;
            if (row.isDynamic != 0u)
            {
                const PxgVec3 rW = pWorld - startP;
                const PxgVec3 rn = pxgQuatRotateInv(startQ, pxgCross(rW, row.normal));
                row.rigidMobility = invMass +
                    rn.x * rn.x * invInertia.x +
                    rn.y * rn.y * invInertia.y +
                    rn.z * rn.z * invInertia.z;
                if (t.dynamicCount != 0u)
                    pxgArenaAtomicAddU(t.dynamicCount, 1u);
            }
        }

        const uint sortedTet = pxgArenaU(t.tetToSorted + origTet * 4u);
        const AvbdVolElemWgsl elem = avbdVolLdElemWgsl(t.elements, sortedTet);
        row.next = sortedTet;
        row.vertex = PXG_MAX_U32;
        for (uint j = 0u; j < 4u; ++j)
        {
            const uint vNode = avbdVolElemNode(elem, j);
            const float4 vp4 = pxgArenaLdFloat4(b.simPosInvMass + vNode * 16u);
            const PxgVec3 vp = pxgVec3(vp4.x, vp4.y, vp4.z);
            const bool posEq = avbdVolVec3Eq(pWorld, vp);
            const bool wEq = (avbdVolVec4Get(row.weights, j) == 1.0f) &&
                (avbdVolVec4Get(row.weights, (j + 1u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 2u) & 3u) == 0.0f) &&
                (avbdVolVec4Get(row.weights, (j + 3u) & 3u) == 0.0f);
            if (!posEq && !wEq)
                continue;
            row.vertex = vNode;
            row.weights = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
            avbdVolVec4Set(row.weights, j, 1.0f);
            if (pxgArenaAtomicMinU(t.support + vNode * 4u, i) == PXG_MAX_U32)
            {
                const uint slotV = pxgArenaAtomicAddU(t.activeCounts + (t.nbColors + 1u) * 4u, 1u);
                pxgArenaSetU(t.activeVertices + slotV * 4u, vNode);
                if (t.stats != 0u) pxgArenaAtomicAddU(t.stats + 16u, 1u);
            }
            break;
        }
        avbdVolStContactWgsl(t.contacts, i, row);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCompilePass2Launch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    const uint count = pxgArenaU(t.rigidContacts);
    if (count == 0u || count > t.npCapacity || (pxgArenaU(t.invalid) & 16u) != 0u)
        return;
    for (uint i = gid.x * 128u + gtid.x; i < count; i += totalThreads)
    {
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, i);
        const uint sortedTet = row.next;
        if (sortedTet == PXG_MAX_U32)
            continue;
        if (row.vertex != PXG_MAX_U32)
        {
            const uint firstIdx = pxgArenaU(t.support + row.vertex * 4u);
            const AvbdVolContactWgsl first = avbdVolLdContactWgsl(t.contacts, firstIdx);
            if (row.body == first.body && avbdVolVec3Eq(row.normal, first.normal) &&
                row.gap == first.gap && row.friction == first.friction)
                continue;
        }
        const uint prev = pxgArenaAtomicExchangeU(t.heads + sortedTet * 4u, i);
        pxgArenaSetU(t.contacts + i * 104u + 48u, prev);
        if (prev != PXG_MAX_U32)
            continue;
        uint color = 0u;
        while (color + 1u < t.nbColors && sortedTet >= pxgArenaU(t.colors + (color + 1u) * 4u))
            ++color;
        const uint lane = pxgArenaAtomicAddU(t.activeCounts + color * 4u, 1u);
        const uint cBase = pxgArenaU(t.colors + color * 4u);
        pxgArenaSetU(t.activeTets + (cBase + lane) * 4u, sortedTet);
        pxgArenaAtomicOr(t.activeCounts + t.nbColors * 4u, 1u << color);
        if (t.stats != 0u) pxgArenaAtomicAddU(t.stats + 8u, 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCompileDedupeLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    const uint count = pxgArenaU(t.rigidContacts);
    if (count == 0u || count > t.npCapacity || (pxgArenaU(t.invalid) & 16u) != 0u)
        return;
    const uint activeMask = pxgArenaU(t.activeCounts + t.nbColors * 4u);
    const uint gIdx = gid.x * 128u + gtid.x;
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = pxgArenaU(t.activeCounts + c * 4u);
        const uint cBase = pxgArenaU(t.colors + c * 4u);
        for (uint k = gIdx; k < nActive; k += totalThreads)
        {
            const uint sortedTet = pxgArenaU(t.activeTets + (cBase + k) * 4u);
            uint keptHead = PXG_MAX_U32;
            uint keptCount = 0u;
            uint cur = pxgArenaU(t.heads + sortedTet * 4u);
            while (cur != PXG_MAX_U32)
            {
                const AvbdVolContactWgsl r = avbdVolLdContactWgsl(t.contacts, cur);
                const uint nxt = r.next;
                bool dup = false;
                for (uint p = keptHead; p != PXG_MAX_U32; p = pxgArenaU(t.contacts + p * 104u + 48u))
                {
                    const AvbdVolContactWgsl q = avbdVolLdContactWgsl(t.contacts, p);
                    const float wDiff = max(max(abs(r.weights.x - q.weights.x), abs(r.weights.y - q.weights.y)),
                                            max(abs(r.weights.z - q.weights.z), abs(r.weights.w - q.weights.w)));
                    if (r.body == q.body && wDiff < 1.0e-4f && avbdVolVec3Eq(r.normal, q.normal) &&
                        abs(r.gap - q.gap) < 1.0e-5f && r.friction == q.friction)
                    {
                        if (r.gap < q.gap)
                            pxgArenaSetF(t.contacts + p * 104u + 12u, r.gap);
                        dup = true;
                        break;
                    }
                }
                if (!dup)
                {
                    pxgArenaSetU(t.contacts + cur * 104u + 48u, keptHead);
                    keptHead = cur;
                    ++keptCount;
                }
                cur = nxt;
            }
            pxgArenaSetU(t.heads + sortedTet * 4u, keptHead);
            if (keptCount > AVBD_VOL_MAX_CONTACTS_PER_TET)
                pxgArenaAtomicOr(t.invalid, 16u);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolMaterialColorLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint col,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (col >= t.nbColors)
        return;
    const uint beginIdx = pxgArenaU(t.colors + col * 4u);
    const uint endIdx = pxgArenaU(t.colors + (col + 1u) * 4u);
    const uint k = beginIdx + gid.x * 128u + gtid.x;
    if (k >= endIdx)
        return;

    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const float dt = avbdLdFullIterWgsl(sharedDesc).dt;
    const float dt2 = dt * dt;
    const AvbdVolElemWgsl e = avbdVolLdElemWgsl(t.elements, k);
    const bool hasContacts = (pxgArenaU(t.rigidContacts) != 0u);

    if (!hasContacts)
    {
        const uint base = e.n0;
        const float4 origin = pxgArenaLdFloat4(b.simPosInvMass + base * 16u);
        const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
        const PxgVec3 baseMotion = pxgArenaLdVec3(t.motion + base * 12u);
        PxgVec3 x[4];
        float weight[4];
        x[0] = pxgVec3Zero();
        const float vScale = dt2 * e.volume;
        weight[0] = origin.w * vScale;
        for (uint j = 1u; j < 4u; ++j)
        {
            const uint v = avbdVolElemNode(e, j);
            const float4 p = pxgArenaLdFloat4(b.simPosInvMass + v * 16u);
            x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (pxgArenaLdVec3(t.motion + v * 12u) - baseMotion);
            weight[j] = p.w * vScale;
        }
        const PxgMat33 previous = (sweep != 0u) ? pxgArenaLdMat33(t.stress + k * 36u)
            : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
        PxgMat33 change;
        AvbdVolSym3 At = avbdVolSym3Zero();
        AvbdVolSym3 An = avbdVolSym3Zero();
        for (uint j = 0u; j < 4u; ++j)
            avbdVolSym3AddOuter(At, avbdVolElemShape(e, j), weight[j]);
        if (!avbdVolStressStepMetrics(e.shape1, e.shape2, e.shape3, x[0], x[1], x[2], x[3],
            t.mu, t.lambda, previous, change, At, false, An, pxgVec3Zero()))
        {
            pxgArenaStMat33(t.stress + k * 36u, pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero()));
            pxgArenaAtomicOr(t.invalid, 2u);
            return;
        }
        for (uint j = 0u; j < 4u; ++j)
        {
            const uint v = avbdVolElemNode(e, j);
            const PxgVec3 curM = pxgArenaLdVec3(t.motion + v * 12u);
            pxgArenaStVec3(t.motion + v * 12u, curM - pxgMat33Transform(change, avbdVolElemShape(e, j)) * weight[j]);
        }
        pxgArenaStMat33(t.stress + k * 36u, pxgMat33(
            previous.column0 + change.column0,
            previous.column1 + change.column1,
            previous.column2 + change.column2));
        return;
    }

    const bool anyEmbedded = (pxgArenaU(t.activeCounts + t.nbColors * 4u) != 0u);
    const bool hasTetContacts = anyEmbedded && (pxgArenaU(t.heads + k * 4u) != PXG_MAX_U32);
    if (hasTetContacts)
        avbdVolProjectTetContactsWgsl(t, b, k, 2u);
    const uint base = e.n0;
    uint constrained = 0u, stickMask = 0u;
    PxgVec3 normal = pxgVec3Zero();
    const float4 origin = pxgArenaLdFloat4(b.simPosInvMass + base * 16u);
    const PxgVec3 originP = pxgVec3(origin.x, origin.y, origin.z);
    const PxgVec3 baseMotion = avbdVolConstrainedMotionWgsl(t, base, origin.w, 0u, constrained, stickMask, normal);
    PxgVec3 x[4];
    float weight[4];
    x[0] = pxgVec3Zero();
    const float vScale = dt2 * e.volume;
    weight[0] = origin.w * vScale;
    for (uint j = 1u; j < 4u; ++j)
    {
        const uint v = avbdVolElemNode(e, j);
        const float4 p = pxgArenaLdFloat4(b.simPosInvMass + v * 16u);
        const PxgVec3 cm = avbdVolConstrainedMotionWgsl(t, v, p.w, j, constrained, stickMask, normal);
        x[j] = (pxgVec3(p.x, p.y, p.z) - originP) + (cm - baseMotion);
        weight[j] = p.w * vScale;
    }
    AvbdVolSym3 At = avbdVolSym3Zero();
    AvbdVolSym3 An = avbdVolSym3Zero();
    for (uint j = 0u; j < 4u; ++j)
    {
        if ((stickMask & (1u << j)) == 0u) avbdVolSym3AddOuter(At, avbdVolElemShape(e, j), weight[j]);
        if ((constrained & (1u << j)) == 0u) avbdVolSym3AddOuter(An, avbdVolElemShape(e, j), weight[j]);
    }
    bool splitNormal = ((constrained & ~stickMask) != 0u);
    if (hasTetContacts)
        avbdVolEliminateEmbeddedWgsl(t, b, e, k, weight, constrained, stickMask, At, An, normal, splitNormal);
    const PxgMat33 previous = (sweep != 0u) ? pxgArenaLdMat33(t.stress + k * 36u)
        : pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
    PxgMat33 change;
    if (!avbdVolStressStepMetrics(e.shape1, e.shape2, e.shape3, x[0], x[1], x[2], x[3],
        t.mu, t.lambda, previous, change, At, splitNormal, An, normal))
    {
        pxgArenaStMat33(t.stress + k * 36u, pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero()));
        pxgArenaAtomicOr(t.invalid, 2u);
        return;
    }
    for (uint j = 0u; j < 4u; ++j)
    {
        const uint v = avbdVolElemNode(e, j);
        const PxgVec3 curM = pxgArenaLdVec3(t.motion + v * 12u);
        pxgArenaStVec3(t.motion + v * 12u, curM - pxgMat33Transform(change, avbdVolElemShape(e, j)) * weight[j]);
    }
    pxgArenaStMat33(t.stress + k * 36u, pxgMat33(
        previous.column0 + change.column0,
        previous.column1 + change.column1,
        previous.column2 + change.column2));
    if (hasTetContacts)
        avbdVolProjectTetContactsWgsl(t, b, k, 2u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolSolveTetColorLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint col,
    uint innerPasses,
    uint gateMode,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (pxgArenaU(t.rigidContacts) == 0u || col >= t.nbColors)
        return;
    const bool hasDyn = (t.dynamicCount != 0u) && (pxgArenaU(t.dynamicCount) != 0u);
    if ((gateMode == 1u && !hasDyn) || (gateMode == 2u && hasDyn))
        return;
    if ((pxgArenaU(t.activeCounts + t.nbColors * 4u) & (1u << col)) == 0u)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const uint nActive = pxgArenaU(t.activeCounts + col * 4u);
    const uint cBase = pxgArenaU(t.colors + col * 4u);
    for (uint k = gid.x * 128u + gtid.x; k < nActive; k += totalThreads)
        avbdVolProjectTetContactsWgsl(t, b, pxgArenaU(t.activeTets + (cBase + k) * 4u), innerPasses);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolSolveTetTailLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint remSweeps,
    uint gateMode,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (pxgWgUniformB(pxgArenaU(t.rigidContacts) == 0u || remSweeps == 0u))
        return;
    const bool hasDyn = pxgWgUniformB(t.dynamicCount != 0u && pxgArenaU(t.dynamicCount) != 0u);
    if (pxgWgUniformB((gateMode == 1u && !hasDyn) || (gateMode == 2u && hasDyn)))
        return;
    const uint activeMask = pxgWgUniform(pxgArenaU(t.activeCounts + t.nbColors * 4u));
    if (activeMask == 0u)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const uint tid = gtid.x;
    for (uint pass = 0u; pass < remSweeps; ++pass)
    {
        for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
        {
            const uint c = firstbitlow(mask);
            const uint nActive = pxgArenaU(t.activeCounts + c * 4u);
            const uint cBase = pxgArenaU(t.colors + c * 4u);
            for (uint k = tid; k < nActive; k += 128u)
                avbdVolProjectTetContactsWgsl(t, b, pxgArenaU(t.activeTets + (cBase + k) * 4u), 1u);
            pxgStorageGroupBarrier();
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolSolveVertContactsLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint gateMode,
    uint requireTetMask,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (pxgArenaU(t.rigidContacts) == 0u)
        return;
    const bool hasDyn = (t.dynamicCount != 0u) && (pxgArenaU(t.dynamicCount) != 0u);
    if ((gateMode == 1u && !hasDyn) || (gateMode == 2u && hasDyn))
        return;
    if (requireTetMask != 0u && pxgArenaU(t.activeCounts + t.nbColors * 4u) == 0u)
        return;
    const uint count = pxgArenaU(t.activeCounts + (t.nbColors + 1u) * 4u);
    if (count == 0u)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    for (uint k = gid.x * 128u + gtid.x; k < count; k += totalThreads)
    {
        const uint v = pxgArenaU(t.activeVertices + k * 4u);
        const uint rowIdx = pxgArenaU(t.support + v * 4u);
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, rowIdx);
        const float w = pxgArenaF(b.simPosInvMass + v * 16u + 12u);
        if (!(w > 0.0f))
        {
            if (row.gap < 0.0f) pxgArenaAtomicOr(t.invalid, 4u);
            continue;
        }
        const PxgVec3 freeDisp = (pxgArenaLdVec3(t.motion + v * 12u) - row.rigidDisp) - row.reaction * w;
        bool stick = false;
        const PxgVec3 resp = avbdVolSupportResponse(row.normal, row.gap, row.friction, freeDisp, stick);
        pxgArenaStVec3(t.contacts + rowIdx * 104u + 32u, resp / w);
        pxgArenaStVec3(t.motion + v * 12u, freeDisp + row.rigidDisp + resp);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolAccumDynRigidsLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (pxgArenaU(t.rigidContacts) == 0u || t.dynamicCount == 0u || pxgArenaU(t.dynamicCount) == 0u)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const float invDt2 = 1.0f / (iter.dt * iter.dt);
    const uint gIdx = gid.x * 128u + gtid.x;
    const uint activeMask = pxgArenaU(t.activeCounts + t.nbColors * 4u);
    for (uint mask = activeMask; mask != 0u; mask &= (mask - 1u))
    {
        const uint c = firstbitlow(mask);
        const uint nActive = pxgArenaU(t.activeCounts + c * 4u);
        const uint cBase = pxgArenaU(t.colors + c * 4u);
        for (uint k = gIdx; k < nActive; k += totalThreads)
        {
            const uint sortedTet = pxgArenaU(t.activeTets + (cBase + k) * 4u);
            const AvbdVolElemWgsl elem = avbdVolLdElemWgsl(t.elements, sortedTet);
            uint ci = pxgArenaU(t.heads + sortedTet * 4u);
            for (uint cj = 0u; ci != PXG_MAX_U32 && cj < AVBD_VOL_MAX_CONTACTS_PER_TET; ++cj)
            {
                const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, ci);
                ci = row.next;
                if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
                    continue;
                float mobSoft = 0.0f;
                PxgVec3 softDisp = pxgVec3Zero();
                for (uint a = 0u; a < 4u; ++a)
                {
                    const float w = avbdVolVec4Get(row.weights, a);
                    const uint vIdx = avbdVolElemNode(elem, a);
                    mobSoft += pxgArenaF(b.simPosInvMass + vIdx * 16u + 12u) * w * w;
                    softDisp += pxgArenaLdVec3(t.motion + vIdx * 12u) * w;
                }
                avbdVolAccumDynamicRowWgsl(t, iter, row, mobSoft, softDisp, invDt2);
            }
        }
    }
    const uint vCount = pxgArenaU(t.activeCounts + (t.nbColors + 1u) * 4u);
    for (uint k = gIdx; k < vCount; k += totalThreads)
    {
        const uint v = pxgArenaU(t.activeVertices + k * 4u);
        const uint rowIdx = pxgArenaU(t.support + v * 4u);
        const AvbdVolContactWgsl row = avbdVolLdContactWgsl(t.contacts, rowIdx);
        if (row.isDynamic == 0u || row.body >= t.numRigidBodies)
            continue;
        avbdVolAccumDynamicRowWgsl(t, iter, row, pxgArenaF(b.simPosInvMass + v * 16u + 12u),
            pxgArenaLdVec3(t.motion + v * 12u), invDt2);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolRefreshDynRowsLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (pxgArenaU(t.rigidContacts) == 0u || t.dynamicCount == 0u || pxgArenaU(t.dynamicCount) == 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint n = min(pxgArenaU(t.rigidContacts), t.npCapacity);
    for (uint i = gid.x * 128u + gtid.x; i < n; i += totalThreads)
    {
        const uint rAddr = t.contacts + i * 104u;
        const uint isDyn = pxgArenaU(rAddr + 100u);
        const uint body = pxgArenaU(rAddr + 68u);
        if (isDyn == 0u || body >= t.numRigidBodies)
            continue;
        const uint lpAddr = iter.livePoses + body * 32u;
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const PxgVec3 localArm = pxgArenaLdVec3(rAddr + 56u);
        const PxgVec3 startPt = pxgArenaLdVec3(rAddr + 72u);
        pxgArenaStVec3(rAddr + 88u, (lpP + pxgQuatRotate(lpQ, localArm)) - startPt);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolPublishCheckLaunch(
    uint tablePtr,
    uint bodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    const uint k = gid.x * 128u + gtid.x;
    if (k >= t.rows)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const AvbdVolElemWgsl e = avbdVolLdElemWgsl(t.elements, k);
    PxgVec3 st[4], en[4];
    for (uint j = 0u; j < 4u; ++j)
    {
        const uint v = avbdVolElemNode(e, j);
        const float4 p = pxgArenaLdFloat4(b.simPosInvMass + v * 16u);
        st[j] = pxgVec3(p.x, p.y, p.z);
        en[j] = st[j] + pxgArenaLdVec3(t.motion + v * 12u);
    }
    if (!avbdVolPath(e.shape1, e.shape2, e.shape3, st[0], st[1], st[2], st[3], en[0], en[1], en[2], en[3]))
        pxgArenaAtomicOr(t.invalid, 8u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolPublishSimLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint bodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    const uint i = gid.x * 128u + gtid.x;
    const uint inv = pxgArenaU(t.invalid);
    if (inv != 0u)
    {
        if (i == 0u)
        {
            pxgArenaSetU(t.failure, inv);
            const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
            pxgArenaAtomicOr(iter.counters + 60u, 2u);
        }
        return;
    }
    if (i >= t.count)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    const float dt = avbdLdFullIterWgsl(sharedDesc).dt;
    const float4 prev = pxgArenaLdFloat4(b.simPosInvMass + i * 16u);
    const PxgVec3 mot = pxgArenaLdVec3(t.motion + i * 12u);
    const PxgVec3 x = pxgVec3(prev.x, prev.y, prev.z) + mot;
    const PxgVec3 v = mot / dt;
    pxgArenaStFloat4(b.simPosInvMass + i * 16u, float4(x.x, x.y, x.z, prev.w));
    pxgArenaStFloat4(b.simVelInvMass + i * 16u, float4(v.x, v.y, v.z, prev.w));
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolPublishSkinLaunch(
    uint tablePtr,
    uint bodies,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (pxgArenaU(t.invalid) != 0u)
        return;
    const AvbdSoftBodyViewWgsl b = avbdVolLdSoftBodyWgsl(bodies, t.slot);
    for (uint i = gid.x * 128u + gtid.x; i < b.numVerts; i += totalThreads)
    {
        const uint remapTet = pxgArenaU(b.vertsRemapGM + i * 4u);
        const uint4 tet = pxgArenaLdUint4(b.simTetIndices + remapTet * 16u);
        const float4 w = pxgArenaLdFloat4(b.vertsBaryGM + i * 16u);
        const float4 p0 = pxgArenaLdFloat4(b.simPosInvMass + tet.x * 16u);
        const float4 p1 = pxgArenaLdFloat4(b.simPosInvMass + tet.y * 16u);
        const float4 p2 = pxgArenaLdFloat4(b.simPosInvMass + tet.z * 16u);
        const float4 p3 = pxgArenaLdFloat4(b.simPosInvMass + tet.w * 16u);
        pxgArenaStFloat4(b.posInvMass + i * 16u, p0 * w.x + p1 * w.y + p2 * w.z + p3 * w.w);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolCommitRigidsLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolumeTableWgsl t = avbdVolLdTableWgsl(tablePtr);
    if (t.rigidAccum == 0u || t.dynamicCount == 0u || pxgArenaU(t.dynamicCount) == 0u)
        return;
    if (pxgArenaU(t.invalid) != 0u)
        return;
    const uint b = 1u + gid.x * 128u + gtid.x;
    if (b < t.numRigidBodies)
    {
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        avbdVolCommitCoupledRigidBodyWgsl(iter, t.rigidAccum, b, t.hasJoints, iter.invDtF32);
    }
}

#endif // PXG_WGSL

#endif // PXG_SOLVER_AVBD_VOLUME_SLANG_H
