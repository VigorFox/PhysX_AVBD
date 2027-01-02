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

#ifndef DY_AVBD_SURFACE_END_PLANE_CUH
#define DY_AVBD_SURFACE_END_PLANE_CUH

// A fixed normal permits different plane offsets at the start and end of
// the step. Linear interpolation then separates both swept primitives at
// every intervening time. Shift only the endpoint bounds, leaving their
// total clearance and the contact material coordinate intact.
AVBD_SHEET_FN void recenterSurfaceEndPlanes(const SurfaceTable& t,
    const SurfaceView& cloth, PxU32 tid, PxU32 stride, PxU32 end = PX_MAX_U32)
{
    if (t.disableSelfCollision || !t.featureCount || !t.features || t.featureCapacity == 0u)
        return;
    const PxU32 count = PxMin(*t.featureCount, t.featureCapacity);
    for (PxU32 j = tid; j < count && j < end; j += stride)
    {
        SurfaceFeature& row = t.features[j];
        const float previous=t.planeShift[j];
        float minA=PX_MAX_F32,minB=PX_MAX_F32;
        for(PxU32 k=0;k<row.size;++k)
        {
            const PxU32 v=row.ids[k];
            const auto start=t.state[v].start;
            const float guard=8*PX_EPS_F32*(1+start.abs().maxElement());
            const float motion=row.n.dot(xyz(cloth.mPosition_InvMass[v])-start);
            float& bound=k<row.split?minA:minB;
            bound=PxMin(bound,(k<row.split?motion:-motion)-row.floor[k]-guard);
        }
        // All nodal planes reference this one offset. Their normals, rest
        // coordinates and force incidence stay resident for the four rounds.
        t.planeShift[j]=previous+.5f*(PxMax(0.f,minA-previous)-PxMax(0.f,minB+previous));
    }
}

#endif // DY_AVBD_SURFACE_END_PLANE_CUH
