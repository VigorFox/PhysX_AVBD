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
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#ifndef DY_AVBD_SURFACE_PLANE_RANGES_CUH
#define DY_AVBD_SURFACE_PLANE_RANGES_CUH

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
    const PxU32 rvBits = t.planeRanges[v].w;
    t.planeRanges[v] = SurfaceIndices{first, entry, force, rvBits};
}

AVBD_SHEET_FN float surfacePlaneFloor(const SurfaceTable& t, PxU32 entry, float original)
{
    const PxU32 code = t.planeRows[entry];
    const float shift = t.planeShift[code >> 1];
    return original + ((code & 1) ? -shift : shift);
}

#endif // DY_AVBD_SURFACE_PLANE_RANGES_CUH
