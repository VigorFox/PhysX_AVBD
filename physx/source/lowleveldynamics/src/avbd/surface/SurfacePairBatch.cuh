#pragma once

// BVH traversal owns each unordered face pair once. Compact up to eight
// AABB hits into one reservation, then evaluate their certificates in
// parallel after traversal. Overflow rejects the epoch before any read.
AVBD_SHEET_FN void appendSurfaceLeafPairs(const SurfaceTable& t,
    PxU32 face, PxU32 begin, const SurfaceBox& box)
{
    PxU32 mask = 0;
    for (PxU32 other = PxMax(face + 1, begin); other < PxMin(begin + 8, t.faces); ++other)
        if (overlapsSurface(box, t.faceBoxes[other]))
            mask |= 1u << (other - begin);
    if (!mask)
        return;
    const PxU32 count = surfaceBitCount(mask);
    const auto first = surfaceAdd(t.pairCount, static_cast<unsigned long long>(count));
    if (first + count > t.pairCapacity)
    {
        surfaceAdd(t.diagnostics + 3, 1u);
        return;
    }
    PxU32 index = PxU32(first);
    while (mask)
    {
        t.pairs[index++] = SurfacePair{face, begin + surfaceFirstBit(mask)};
        mask &= mask - 1;
    }
}
