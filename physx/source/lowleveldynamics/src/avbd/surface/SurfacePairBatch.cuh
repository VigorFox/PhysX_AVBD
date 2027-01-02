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

#ifndef DY_AVBD_SURFACE_PAIR_BATCH_CUH
#define DY_AVBD_SURFACE_PAIR_BATCH_CUH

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
#if defined(__CUDACC__)
        if (t.failure) atomicOr(const_cast<PxU32*>(t.failure), 1u << 16);
#endif
        return;
    }
    PxU32 index = PxU32(first);
    while (mask)
    {
        t.pairs[index++] = SurfacePair{face, begin + surfaceFirstBit(mask)};
        mask &= mask - 1;
    }
}

#endif // DY_AVBD_SURFACE_PAIR_BATCH_CUH
