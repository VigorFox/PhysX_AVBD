#pragma once

// A fixed normal permits different plane offsets at the start and end of
// the step. Linear interpolation then separates both swept primitives at
// every intervening time. Shift only the endpoint bounds, leaving their
// total clearance and the contact material coordinate intact.
AVBD_SHEET_FN void recenterSurfaceEndPlanes(const SurfaceTable& t,
    const SurfaceView& cloth, PxU32 tid, PxU32 stride, PxU32 end = PX_MAX_U32)
{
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
