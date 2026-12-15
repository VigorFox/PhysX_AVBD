#pragma once

// Each row corner belongs to exactly one vertex, so the sum of reservations
// cannot exceed six entries per feature. The shared material multiplier stays
// on the feature. Only corners with nonzero force weights enter the force list.
AVBD_SHEET_FN void packSurfacePlaneRange(const SurfaceTable& t, PxU32 v)
{
    PxU32 count = 0;
    for (PxU32 ref = t.selfHeads[v]; ref != PX_MAX_U32; ref = t.features[ref / 6].next[ref % 6])
        ++count;
    const PxU32 first = count ? surfaceAdd(t.planeCount, count) : 0;
    PxU32 entry = first, force = first;
    for (PxU32 ref = t.selfHeads[v]; ref != PX_MAX_U32;)
    {
        const PxU32 id = ref / 6, k = ref % 6;
        const auto& row = t.features[id];
        const bool second = k >= row.split;
        t.planes[entry] = pack(second ? -row.n : row.n, row.floor[k]);
        t.planeRows[entry++] = 2 * id + PxU32(second);
        if (row.rho != 0 && row.weights[k] != 0)
            t.forceRefs[force++] = ref;
        ref = row.next[k];
    }
    t.planeRanges[v] = SurfaceIndices{first, entry, force, 0};
}

AVBD_SHEET_FN float surfacePlaneFloor(const SurfaceTable& t, PxU32 entry, float original)
{
    const PxU32 code = t.planeRows[entry];
    const float shift = t.planeShift[code >> 1];
    return original + ((code & 1) ? -shift : shift);
}
