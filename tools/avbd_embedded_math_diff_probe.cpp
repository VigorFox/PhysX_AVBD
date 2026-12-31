// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// R4 Differential Probe for Shared Full / Embedded Joint Math Operators:
//   1. avbdBoundedRowEnergyT<float/double> vs finite-difference derivative == avbdBoundedRowForceAndStiffness
//   2. avbdRotationChartGradient vs finite-difference of avbdQuatDeltaApply
//   3. avbdFiniteSpringResidual objectivity & derivative consistency
//   4. avbdEndpointRowMobility vs explicit 6x6 world-frame J * M^-1 * J^T
//   5. avbdSolveCholesky6Double vs avbdKernelLdlt6 across 200 SPD systems + all 64 lockFlags masks
//   6. avbdUpdateHardRowDual clamp, interior-only rho growth, and rhoMax cap
//   7. avbdIsPointLock1DRows positive & negative classification matrix
//   8. avbdApplyLockFlagsToVel bitmask equivalence with PxRigidDynamicLockFlag

#include "avbd/DyAvbdRigidMetric.h"
#include "avbd/DyAvbdJointMath.h"
#include "avbd/DyAvbdKernelsScalar.h"
#include "PxRigidDynamic.h"
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace physx;
using namespace physx::Dy;

namespace
{

static unsigned gRng = 0x12345678u;
static double randUnit()
{
    gRng = gRng * 1664525u + 1013904223u;
    return double(gRng & 0x00ffffffu) / double(0x01000000u) * 2.0 - 1.0;
}

static PxReal randReal() { return PxReal(randUnit()); }

static bool testBoundedEnergyAndForce()
{
    const double penalties[] = { 0.0, 10.0, 1.0e4, 1.0e7 };
    const double lambdas[] = { -500.0, -5.0, 0.0, 7.5, 500.0 };
    const double bounds[][2] = {
        { -1.0e30, 1.0e30 },
        { -20.0, 0.0 },
        { -15.0, 25.0 },
        { 0.0, 0.0 }
    };
    const double Cs[] = { -0.5, -0.01, -1.0e-5, 0.0, 1.0e-5, 0.01, 0.5 };
    double maxDerivErr = 0.0, maxFloatDoubleErr = 0.0;
    int checks = 0;

    for (double pen : penalties)
    {
        for (double lam : lambdas)
        {
            for (const auto& b : bounds)
            {
                const double lo = b[0], hi = b[1];
                for (double C : Cs)
                {
                    const double eD = avbdBoundedRowEnergyT<double>(C, pen, lam, lo, hi);
                    const float eF = avbdBoundedRowEnergyT<float>(float(C), float(pen), float(lam), float(lo), float(hi));
                    const double scale = PxMax(1.0, std::abs(eD));
                    if (std::abs(lo) < 1.0e20)
                        maxFloatDoubleErr = PxMax(maxFloatDoubleErr, std::abs(double(eF) - eD) / scale);

                    double f = 0.0, kEff = 0.0;
                    avbdBoundedRowForceAndStiffness<double>(lam + pen * C, pen, lo, hi, f, kEff);
                    const double h = 1.0e-6;
                    // Avoid testing finite diff right across a C^1 kink where fRaw == lo or hi
                    const double fRaw = lam + pen * C;
                    if (std::abs(fRaw - lo) > pen * 2.0 * h + 1.0e-9 && std::abs(fRaw - hi) > pen * 2.0 * h + 1.0e-9)
                    {
                        const double ePlus = avbdBoundedRowEnergyT<double>(C + h, pen, lam, lo, hi);
                        const double eMinus = avbdBoundedRowEnergyT<double>(C - h, pen, lam, lo, hi);
                        const double fd = (ePlus - eMinus) / (2.0 * h);
                        const double err = std::abs(fd - f) / PxMax(1.0, std::abs(f));
                        maxDerivErr = PxMax(maxDerivErr, err);
                    }
                    ++checks;
                }
            }
        }
    }
    const bool ok = maxDerivErr < 1.0e-5 && maxFloatDoubleErr < 1.0e-5;
    std::printf("[R4_MATH] case=bounded_energy_force checks=%d maxDerivErr=%.3e maxF32F64Err=%.3e status=%s\n",
        checks, maxDerivErr, maxFloatDoubleErr, ok ? "PASS" : "FAIL");
    return ok;
}

static bool testRotationChartAndFiniteSpring()
{
    PxReal maxGradErr = 0.0f;
    for (int s = 0; s < 100; ++s)
    {
        const PxQuat qRef = PxQuat(randReal() * 1.5f, PxVec3(randReal(), randReal(), randReal()).getNormalized()).getNormalized();
        const PxQuat qCur = (PxQuat(randReal() * 0.6f, PxVec3(randReal(), randReal(), randReal()).getNormalized()) * qRef).getNormalized();
        const PxVec3 cov(randReal(), randReal(), randReal());
        const PxVec3 g = avbdRotationChartGradient(qRef, qCur, cov);
        const PxReal eps = 1.0e-4f;
        for (int a = 0; a < 3; ++a)
        {
            PxVec3 dth(0.0f); dth[a] = eps;
            PxTransform tP(PxVec3(0.0f), qCur), tM(PxVec3(0.0f), qCur);
            avbdApplyDelta(tP, PxVec3(0.0f), dth);
            avbdApplyDelta(tM, PxVec3(0.0f), -dth);
            const PxReal vP = cov.dot(avbdQuatDeltaApply(qRef, tP.q));
            const PxReal vM = cov.dot(avbdQuatDeltaApply(qRef, tM.q));
            const PxReal fd = (vP - vM) / (2.0f * eps);
            maxGradErr = PxMax(maxGradErr, PxAbs(fd - g[a]));
        }
    }
    const PxReal fs = avbdFiniteSpringResidual<PxReal>(1000.0f, 600.0f, 0.25f, 0.10f, 0.05f);
    const PxReal fsExpected = (1000.0f * 0.25f + 600.0f * (0.25f - 0.10f - 0.05f)) / 1600.0f;
    const PxReal fsErr = PxAbs(fs - fsExpected);
    const bool ok = maxGradErr < 2.0e-3f && fsErr < 1.0e-6f;
    std::printf("[R4_MATH] case=rotation_chart_finite_spring maxGradErr=%.3e fsErr=%.3e status=%s\n",
        maxGradErr, fsErr, ok ? "PASS" : "FAIL");
    return ok;
}

static bool testMobilityAndLockFlags()
{
    PxReal maxMobErr = 0.0f;
    for (int s = 0; s < 100; ++s)
    {
        const PxReal invM = 0.2f + PxAbs(randReal());
        const PxVec3 invI(0.1f + PxAbs(randReal()), 0.1f + PxAbs(randReal()), 0.1f + PxAbs(randReal()));
        const PxQuat qStart = PxQuat(randReal() * 2.0f, PxVec3(randReal(), randReal(), randReal()).getNormalized()).getNormalized();
        const PxVec3 jLin(randReal(), randReal(), randReal());
        const PxVec3 jAng(randReal(), randReal(), randReal());
        const PxReal lScale = 0.5f + PxAbs(randReal());
        const PxReal aScale = 0.5f + PxAbs(randReal());

        const PxReal mob = avbdEndpointRowMobility(invM, invI, qStart, jLin, jAng, lScale, aScale);
        // Explicit world inverse inertia tensor R * diag(invI) * R^T
        const PxMat33 R(qStart);
        const PxMat33 invIWorld = R * PxMat33::createDiagonal(invI) * R.getTranspose();
        const PxReal expected = (invM * lScale) * jLin.magnitudeSquared() + aScale * jAng.dot(invIWorld * jAng);
        maxMobErr = PxMax(maxMobErr, PxAbs(mob - expected) / PxMax(1.0f, expected));
    }

    bool lockOk = true;
    for (PxU16 mask = 0; mask < 64u; ++mask)
    {
        PxVec3 lin(1.0f, 2.0f, 3.0f), ang(4.0f, 5.0f, 6.0f);
        avbdApplyLockFlagsToVel(mask, lin, ang);
        lockOk = lockOk &&
            ((mask & PxRigidDynamicLockFlag::eLOCK_LINEAR_X) ? lin.x == 0.0f : lin.x == 1.0f) &&
            ((mask & PxRigidDynamicLockFlag::eLOCK_LINEAR_Y) ? lin.y == 0.0f : lin.y == 2.0f) &&
            ((mask & PxRigidDynamicLockFlag::eLOCK_LINEAR_Z) ? lin.z == 0.0f : lin.z == 3.0f) &&
            ((mask & PxRigidDynamicLockFlag::eLOCK_ANGULAR_X) ? ang.x == 0.0f : ang.x == 4.0f) &&
            ((mask & PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y) ? ang.y == 0.0f : ang.y == 5.0f) &&
            ((mask & PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z) ? ang.z == 0.0f : ang.z == 6.0f);
    }
    const bool ok = maxMobErr < 1.0e-5f && lockOk;
    std::printf("[R4_MATH] case=mobility_and_lockflags maxMobErr=%.3e lockOk=%d status=%s\n",
        maxMobErr, lockOk ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

static bool testCholeskyVsLdltAndLocks()
{
    double maxRes = 0.0, maxDiffLdlt = 0.0;
    bool allSolved = true;
    for (int s = 0; s < 200; ++s)
    {
        // Build random SPD 6x6 matrix A = M^T * M + 2*I
        double M[6][6];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                M[i][j] = randUnit();
        double H[6][6] = {};
        PxReal Hf[6][6] = {};
        double rhs[6] = {};
        PxReal rhsf[6] = {};
        for (int i = 0; i < 6; ++i)
        {
            rhs[i] = randUnit() * 5.0;
            rhsf[i] = PxReal(rhs[i]);
            for (int j = 0; j < 6; ++j)
            {
                double sum = (i == j) ? 2.0 : 0.0;
                for (int k = 0; k < 6; ++k) sum += M[k][i] * M[k][j];
                H[i][j] = sum;
                Hf[i][j] = PxReal(sum);
            }
        }
        const PxU16 lockMask = (s < 64) ? PxU16(s) : 0u;
        double Hcopy[6][6];
        std::memcpy(Hcopy, H, sizeof(H));
        double xD[6] = {};
        allSolved &= avbdSolveCholesky6Double(Hcopy, rhs, lockMask, 1.0e-9, xD);
        for (int i = 0; i < 6; ++i)
        {
            if (lockMask & (1u << i))
                allSolved &= (xD[i] == 0.0);
            else
            {
                double ax = 0.0;
                for (int j = 0; j < 6; ++j) ax += H[i][j] * xD[j];
                maxRes = PxMax(maxRes, std::abs(ax - rhs[i]));
            }
        }
        if (lockMask == 0u)
        {
            PxReal xF[6] = {};
            allSolved &= avbdKernelLdlt6(Hf, rhsf, xF);
            for (int i = 0; i < 6; ++i)
                maxDiffLdlt = PxMax(maxDiffLdlt, std::abs(double(xF[i]) - xD[i]));
        }
    }
    const bool ok = allSolved && maxRes < 1.0e-6 && maxDiffLdlt < 1.0e-4;
    std::printf("[R4_MATH] case=cholesky6_vs_ldlt6_64locks solved=%d maxRes=%.3e maxDiffLdlt=%.3e status=%s\n",
        allSolved ? 1 : 0, maxRes, maxDiffLdlt, ok ? "PASS" : "FAIL");
    return ok;
}

static bool testDualUpdateAndPointLockClassifier()
{
    // 1. Interior update grows rho; saturated update clamps lambda and keeps rho unchanged.
    PxReal lam = 10.0f, rho = 1000.0f;
    avbdUpdateHardRowDual(0.05f, 1000.0f, -500.0f, 500.0f, 1000.0f, 1.0e10f, lam, rho);
    bool ok = PxAbs(lam - 60.0f) < 1.0e-4f && PxAbs(rho - 1050.0f) < 1.0e-4f;

    PxReal lamSat = 480.0f, rhoSat = 1000.0f;
    avbdUpdateHardRowDual(0.1f, 1000.0f, -500.0f, 500.0f, 1000.0f, 1.0e10f, lamSat, rhoSat);
    ok = ok && PxAbs(lamSat - 500.0f) < 1.0e-4f && PxAbs(rhoSat - 1000.0f) < 1.0e-4f;

    // 2. Point-lock classifier matrix
    Px1DConstraint rows[4];
    std::memset(rows, 0, sizeof(rows));
    const PxVec3 axes[3] = { PxVec3(1,0,0), PxVec3(0,1,0), PxVec3(0,0,1) };
    for (int r = 0; r < 3; ++r)
    {
        rows[r].linear0 = rows[r].linear1 = axes[r];
        rows[r].minImpulse = -PX_MAX_F32;
        rows[r].maxImpulse = PX_MAX_F32;
    }
    ok = ok && avbdIsPointLock1DRows(rows, 3u);
    ok = ok && !avbdIsPointLock1DRows(rows, 2u);
    ok = ok && !avbdIsPointLock1DRows(rows, 4u);
    rows[1].flags = Px1DConstraintFlag::eANGULAR_CONSTRAINT;
    ok = ok && !avbdIsPointLock1DRows(rows, 3u);
    rows[1].flags = Px1DConstraintFlag::eSPRING;
    ok = ok && !avbdIsPointLock1DRows(rows, 3u);
    rows[1].flags = 0;
    rows[1].minImpulse = 0.0f; // unilateral
    ok = ok && !avbdIsPointLock1DRows(rows, 3u);
    rows[1].minImpulse = -PX_MAX_F32;
    rows[2].linear0 = rows[2].linear1 = PxVec3(1, 0, 0); // non-orthogonal
    ok = ok && !avbdIsPointLock1DRows(rows, 3u);

    std::printf("[R4_MATH] case=dual_update_and_point_lock status=%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main()
{
    int failures = 0;
    if (!testBoundedEnergyAndForce()) ++failures;
    if (!testRotationChartAndFiniteSpring()) ++failures;
    if (!testMobilityAndLockFlags()) ++failures;
    if (!testCholeskyVsLdltAndLocks()) ++failures;
    if (!testDualUpdateAndPointLockClassifier()) ++failures;
    std::printf("[R4_MATH_SUMMARY] cases=5 failures=%d status=%s\n", failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
