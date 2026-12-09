// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Single translation unit for the squawk GJK/EPA device layer and the kernels
// that drive it. Kept separate from pxg_np_common.slang so the convex/triangle,
// deformable and particle layers can be ported in parallel; the orchestrator
// merges the translation units.

#include "pxg_np_gjk.slang"

#if PXG_WGSL
struct PxgProbeGjkBuffersWgsl : IPxgEpaBuffers
{
    uint vAPtr;
    uint vBPtr;
    uint outPtr;
    uint cachePtr;
    uint epaPtr;

    PxgVec3 getVA(uint i) { return pxgArenaLdVec3(vAPtr + i * 12u); }
    PxgVec3 getVB(uint i) { return pxgArenaLdVec3(vBPtr + i * 12u); }

    uint getCacheSize() { return pxgArenaU(cachePtr + 128u); }
    void setCacheSize(uint s) { pxgArenaSetU(cachePtr + 128u, s); }
    PxgSchlockCachedVertex getCacheVertex(uint i)
    {
        PxgSchlockCachedVertex cv;
        cv.v = pxgArenaLdVec3(cachePtr + i * 16u);
        cv.indices = pxgArenaU(cachePtr + i * 16u + 12u);
        return cv;
    }
    void setCacheVertex(uint i, PxgSchlockCachedVertex v)
    {
        pxgArenaStVec3(cachePtr + i * 16u, v.v);
        pxgArenaSetU(cachePtr + i * 16u + 12u, v.indices);
    }
    void setCacheNormal(uint i, PxgVec3 n)
    {
        pxgArenaStVec3(cachePtr + 64u + i * 12u, n);
    }
    void setCacheNormalD(uint i, float d)
    {
        pxgArenaSetF(cachePtr + 112u + i * 4u, d);
    }
    float loadCacheFloat(uint idx)
    {
        return idx < 32u ? pxgArenaF(cachePtr + idx * 4u) : 0.0f;
    }

    void setOutputDirection(PxgVec3 dir)
    {
        pxgArenaStVec3(outPtr + 0u, dir);
    }
    void setOutputBounds(float lowerBound, float upperBound)
    {
        pxgArenaSetF(outPtr + 12u, lowerBound);
        pxgArenaSetF(outPtr + 16u, upperBound);
    }
    void setOutputDegenerate(uint8_t degenerate)
    {
        pxgArenaSetU(outPtr + 44u, degenerate);
    }
    void setOutputClosestPointDir(PxgVec3 dir)
    {
        pxgArenaStVec3(outPtr + 48u, dir);
    }
    void setOutputClosestPoints(PxgVec3 a, PxgVec3 b)
    {
        pxgArenaStVec3(outPtr + 20u, a);
        pxgArenaStVec3(outPtr + 32u, b);
    }
    PxgVec3 getOutputDirection() { return pxgArenaLdVec3(outPtr + 0u); }
    PxgVec3 getOutputClosestPointDir()
    {
        return pxgArenaLdVec3(outPtr + 48u);
    }
    bool isOutputDegenerate() { return pxgArenaU(outPtr + 44u) != 0u; }

    PxgVec3 getEpaVertex(uint i) { return pxgArenaLdVec3(epaPtr + i * 12u); }
    void setEpaVertex(uint i, PxgVec3 v) { pxgArenaStVec3(epaPtr + i * 12u, v); }
    uint16_t getEpaIndex(uint i) { return pxgArenaU(epaPtr + 232u + i * 4u); }
    void setEpaIndex(uint i, uint16_t idx) { pxgArenaSetU(epaPtr + 232u + i * 4u, idx); }
    PxgVec3 getEpaBestDir() { return pxgArenaLdVec3(epaPtr + 216u); }
    void setEpaBestDir(PxgVec3 d) { pxgArenaStVec3(epaPtr + 216u, d); }
    uint8_t getEpaLoop(uint i) { return pxgArenaU(epaPtr + 304u + i * 4u); }
    void setEpaLoop(uint i, uint8_t v) { pxgArenaSetU(epaPtr + 304u + i * 4u, v); }
    uint8_t getEpaEdge(uint i) { return pxgArenaU(epaPtr + 376u + i * 4u); }
    void setEpaEdge(uint i, uint8_t v) { pxgArenaSetU(epaPtr + 376u + i * 4u, v); }
    uint8_t getEpaNext(uint i) { return pxgArenaU(epaPtr + 448u + i * 4u); }
    void setEpaNext(uint i, uint8_t v) { pxgArenaSetU(epaPtr + 448u + i * 4u, v); }
};

[shader("compute")]
[numthreads(32, 1, 1)]
void pxgNpGjkProbe(uint vA, uint nbA, uint vB, uint nbB, uint output,
    uint cacheData, float initialDirX, float initialDirY, float initialDirZ,
    float minSep, float convergenceRatio, uint epaScratch, uint result)
{
    PxgProbeGjkBuffersWgsl ctx;
    ctx.vAPtr = vA;
    ctx.vBPtr = vB;
    ctx.outPtr = output;
    ctx.cachePtr = cacheData;
    ctx.epaPtr = epaScratch;

    const PxgVec3 initialDir = pxgVec3(initialDirX, initialDirY, initialDirZ);
    const uint gjkResult = pxgGjk(ctx, nbA, nbB, initialDir, minSep, convergenceRatio);

    const uint epaResult = pxgEpa(ctx, nbA, nbB, convergenceRatio, 0.1f);

    if (pxgLaneIndex() == 0u)
        pxgArenaSetU(result, gjkResult | (epaResult << 8));
}
#else
struct PxgProbeGjkBuffers : IPxgEpaBuffers
{
    uint64_t vAPtr;
    uint64_t vBPtr;
    uint64_t outPtr;
    uint64_t cachePtr;
    uint64_t epaPtr;

    PxgVec3 getVA(uint i) { return ((PxgVec3*)vAPtr)[i]; }
    PxgVec3 getVB(uint i) { return ((PxgVec3*)vBPtr)[i]; }

    uint getCacheSize() { return ((PxgSchlockGjkCachedData*)cachePtr)->size; }
    void setCacheSize(uint s) { ((PxgSchlockGjkCachedData*)cachePtr)->size = s; }
    PxgSchlockCachedVertex getCacheVertex(uint i)
    {
        return ((PxgSchlockGjkCachedData*)cachePtr)->vertices[i];
    }
    void setCacheVertex(uint i, PxgSchlockCachedVertex v)
    {
        ((PxgSchlockGjkCachedData*)cachePtr)->vertices[i] = v;
    }
    void setCacheNormal(uint i, PxgVec3 n)
    {
        ((PxgSchlockGjkCachedData*)cachePtr)->normals[i] = n;
    }
    void setCacheNormalD(uint i, float d)
    {
        ((PxgSchlockGjkCachedData*)cachePtr)->normalsD[i] = d;
    }
    float loadCacheFloat(uint idx)
    {
        return pxgSchlockCachedDataGetFloat(*((PxgSchlockGjkCachedData*)cachePtr), idx);
    }

    void setOutputDirection(PxgVec3 dir)
    {
        ((PxgSchlockGjkOutput*)outPtr)->direction = dir;
    }
    void setOutputBounds(float lowerBound, float upperBound)
    {
        ((PxgSchlockGjkOutput*)outPtr)->lowerBound = lowerBound;
        ((PxgSchlockGjkOutput*)outPtr)->upperBound = upperBound;
    }
    void setOutputDegenerate(uint8_t degenerate)
    {
        ((PxgSchlockGjkOutput*)outPtr)->degenerate = degenerate;
    }
    void setOutputClosestPointDir(PxgVec3 dir)
    {
        ((PxgSchlockGjkOutput*)outPtr)->closestPointDir = dir;
    }
    void setOutputClosestPoints(PxgVec3 a, PxgVec3 b)
    {
        ((PxgSchlockGjkOutput*)outPtr)->closestPointA = a;
        ((PxgSchlockGjkOutput*)outPtr)->closestPointB = b;
    }
    PxgVec3 getOutputDirection() { return ((PxgSchlockGjkOutput*)outPtr)->direction; }
    PxgVec3 getOutputClosestPointDir()
    {
        return ((PxgSchlockGjkOutput*)outPtr)->closestPointDir;
    }
    bool isOutputDegenerate() { return ((PxgSchlockGjkOutput*)outPtr)->degenerate != 0u; }

    PxgVec3 getEpaVertex(uint i) { return ((PxgEpaScratch*)epaPtr)->vertices[i]; }
    void setEpaVertex(uint i, PxgVec3 v) { ((PxgEpaScratch*)epaPtr)->vertices[i] = v; }
    uint16_t getEpaIndex(uint i) { return ((PxgEpaScratch*)epaPtr)->indices[i]; }
    void setEpaIndex(uint i, uint16_t idx) { ((PxgEpaScratch*)epaPtr)->indices[i] = idx; }
    PxgVec3 getEpaBestDir() { return ((PxgEpaScratch*)epaPtr)->bestDir; }
    void setEpaBestDir(PxgVec3 d) { ((PxgEpaScratch*)epaPtr)->bestDir = d; }
    uint8_t getEpaLoop(uint i) { return ((PxgEpaScratch*)epaPtr)->loop[i]; }
    void setEpaLoop(uint i, uint8_t v) { ((PxgEpaScratch*)epaPtr)->loop[i] = v; }
    uint8_t getEpaEdge(uint i) { return ((PxgEpaScratch*)epaPtr)->edges[i]; }
    void setEpaEdge(uint i, uint8_t v) { ((PxgEpaScratch*)epaPtr)->edges[i] = v; }
    uint8_t getEpaNext(uint i) { return ((PxgEpaScratch*)epaPtr)->next[i]; }
    void setEpaNext(uint i, uint8_t v) { ((PxgEpaScratch*)epaPtr)->next[i] = v; }
};

// Compile gate: proves both targets accept the device layer even when the
// kernel entry points are not part of the build.
[shader("compute")]
[numthreads(32, 1, 1)]
void pxgNpGjkProbe(PxgVec3* vA, uint nbA, PxgVec3* vB, uint nbB, PxgSchlockGjkOutput* output,
    PxgSchlockGjkCachedData* cacheData, PxgVec3 initialDir, float minSep, float convergenceRatio,
    PxgEpaScratch* epaScratch, uint* result)
{
    PxgProbeGjkBuffers ctx;
    ctx.vAPtr = uint64_t(vA);
    ctx.vBPtr = uint64_t(vB);
    ctx.outPtr = uint64_t(output);
    ctx.cachePtr = uint64_t(cacheData);
    ctx.epaPtr = uint64_t(epaScratch);

    const uint gjkResult = pxgGjk(ctx, nbA, nbB, initialDir, minSep, convergenceRatio);

    const uint epaResult = pxgEpa(ctx, nbA, nbB, convergenceRatio, 0.1f);

    if (pxgLaneIndex() == 0u)
        result[0] = gjkResult | (epaResult << 8);
}
#endif
