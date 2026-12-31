// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Standalone Slang translation unit for native XPBD (TGS/PGS) GPU OGC cloth self-collision kernels.

#include "pxg_sc_descs_femcloth.slang"

static const uint AVBD_MAX_UINT = 0xffffffffu;
static const float AVBD_FLT_MAX = 3.402823466e+38f;
static const float AVBD_COEFF_EPS = 1.0e-12f;

float3 avbdClosestPtTriangle(float3 p, float3 a, float3 b, float3 c, out float w0, out float w1, out float w2)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { w0 = 1.0f; w1 = 0.0f; w2 = 0.0f; return a; }

    const float3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { w0 = 0.0f; w1 = 1.0f; w2 = 0.0f; return b; }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        const float v = d1 / max(1.0e-20f, d1 - d3);
        w0 = 1.0f - v; w1 = v; w2 = 0.0f;
        return a + ab * v;
    }

    const float3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { w0 = 0.0f; w1 = 0.0f; w2 = 1.0f; return c; }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        const float w = d2 / max(1.0e-20f, d2 - d6);
        w0 = 1.0f - w; w1 = 0.0f; w2 = w;
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    {
        const float w = (d4 - d3) / max(1.0e-20f, (d4 - d3) + (d5 - d6));
        w0 = 0.0f; w1 = 1.0f - w; w2 = w;
        return b + (c - b) * w;
    }

    const float denom = 1.0f / max(1.0e-20f, va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    w0 = 1.0f - v - w; w1 = v; w2 = w;
    return a + ab * v + ac * w;
}

void avbdClosestPtEdgeEdge(float3 e0v0, float3 e0v1, float3 e1v0, float3 e1v1, out float s, out float t)
{
    const float3 r0 = e0v1 - e0v0;
    const float3 r1 = e1v1 - e1v0;
    const float r0Len2 = dot(r0, r0);
    const float r1Len2 = dot(r1, r1);
    if (r0Len2 < 1.0e-18f || r1Len2 < 1.0e-18f)
    {
        s = 0.0f;
        t = 0.0f;
        return;
    }

    float bestS = 0.0f;
    float bestT = clamp(dot(e0v0 - e1v0, r1) / r1Len2, 0.0f, 1.0f);
    float3 diff0 = e0v0 - (e1v0 + r1 * bestT);
    float bestD2 = dot(diff0, diff0);
    bool bestInterior = false;

    const float cS0 = 1.0f;
    const float cT0 = clamp(dot(e0v1 - e1v0, r1) / r1Len2, 0.0f, 1.0f);
    const float3 df0 = (e0v0 + r0 * cS0) - (e1v0 + r1 * cT0);
    const float d2_0 = dot(df0, df0);
    if (d2_0 < bestD2)
    {
        bestD2 = d2_0;
        bestS = cS0;
        bestT = cT0;
    }

    const float cS1 = clamp(dot(e1v0 - e0v0, r0) / r0Len2, 0.0f, 1.0f);
    const float cT1 = 0.0f;
    const float3 df1 = (e0v0 + r0 * cS1) - (e1v0 + r1 * cT1);
    const float d2_1 = dot(df1, df1);
    if (d2_1 < bestD2)
    {
        bestD2 = d2_1;
        bestS = cS1;
        bestT = cT1;
    }

    const float cS2 = clamp(dot(e1v1 - e0v0, r0) / r0Len2, 0.0f, 1.0f);
    const float cT2 = 1.0f;
    const float3 df2 = (e0v0 + r0 * cS2) - (e1v0 + r1 * cT2);
    const float d2_2 = dot(df2, df2);
    if (d2_2 < bestD2)
    {
        bestD2 = d2_2;
        bestS = cS2;
        bestT = cT2;
    }

    const float r0Len = sqrt(r0Len2);
    const float r1Len = sqrt(r1Len2);
    const float3 u0 = r0 / r0Len;
    const float3 u1 = r1 / r1Len;
    const float3 d = e1v0 - e0v0;
    const float3 crossU = cross(u0, u1);
    const float det = dot(crossU, crossU);

    if (det > 1.0e-6f)
    {
        const float invDet = 1.0f / det;
        const float sC = dot(cross(d, u1), crossU) * (invDet / r0Len);
        const float tC = dot(cross(d, u0), crossU) * (invDet / r1Len);
        if (sC >= 0.0f && sC <= 1.0f && tC >= 0.0f && tC <= 1.0f)
        {
            const float3 df = (e0v0 + r0 * sC) - (e1v0 + r1 * tC);
            const float d2C = dot(df, df);
            const bool isInt = (sC > 1.0e-6f && sC < 1.0f - 1.0e-6f && tC > 1.0e-6f && tC < 1.0f - 1.0e-6f);
            if (d2C < bestD2 || (isInt && !bestInterior && d2C <= bestD2 + 1.0e-10f))
            {
                bestD2 = d2C;
                bestS = sC;
                bestT = tC;
                bestInterior = isInt;
            }
        }
    }

    if (det <= 1.0e-4f)
    {
        const float t0 = dot(e0v0 - e1v0, r1) / r1Len2;
        const float t1 = dot(e0v1 - e1v0, r1) / r1Len2;
        const float tLo = max(0.0f, min(t0, t1));
        const float tHi = min(1.0f, max(t0, t1));
        if (tHi > tLo + 1.0e-4f)
        {
            const float span = tHi - tLo;
            const float samples[5] = { tLo + 0.02f * span, tLo + 0.25f * span, 0.5f * (tLo + tHi), tLo + 0.75f * span, tHi - 0.02f * span };
            for (uint k = 0u; k < 5u; ++k)
            {
                const float tS = samples[k];
                const float3 pt1 = e1v0 + r1 * tS;
                const float sS = clamp(dot(pt1 - e0v0, r0) / r0Len2, 0.0f, 1.0f);
                const float3 pt0 = e0v0 + r0 * sS;
                const float3 df = pt1 - pt0;
                const float d2S = dot(df, df);
                const bool isInt = (sS > 1.0e-6f && sS < 1.0f - 1.0e-6f && tS > 1.0e-6f && tS < 1.0f - 1.0e-6f);
                if (d2S < bestD2 || (isInt && !bestInterior && d2S <= bestD2 + 1.0e-10f))
                {
                    bestD2 = d2S;
                    bestS = sS;
                    bestT = tS;
                    bestInterior = isInt;
                }
            }
        }
    }

    s = bestS;
    t = bestT;
}

#include "pxg_sc_ogc_xpbd.slang"
