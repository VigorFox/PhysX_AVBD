AVBD_SHEET_FN PxVec3 admissibleRigid(const SurfaceTable& t,PxU32 id,PxVec3 p)
{
    for(PxU32 ref=t.heads[id];ref!=PX_MAX_U32;)
    {
        const auto& row=t.rows[ref/3];
        const float gap=row.normal.dot(p-row.endPoint)-row.restOffset;
        if(gap<0) p-=row.normal*gap;
        ref=row.next[ref%3];
    }
    return p;
}

AVBD_SHEET_FN PxVec3 predictOnSupport(const SurfaceTable& t,PxU32 i)
{
    const auto state=t.state[i];
    PxVec3 slide(0.f);
    float leverage=0;
    for(PxU32 ref=t.heads[i];ref!=PX_MAX_U32;)
    {
        const auto& row=t.rows[ref/3];
        const float weight=row.weights[ref%3];
        slide+=row.seedImpulseDt*(state.invMass*weight);
        leverage+=weight*weight*state.invMass*row.seedInverseMobility;
        ref=row.next[ref%3];
    }
    return admissibleRigid(t,i,state.hat+slide/PxMax(1.f,leverage));
}
