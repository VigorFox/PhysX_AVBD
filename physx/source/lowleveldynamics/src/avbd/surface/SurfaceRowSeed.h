#pragma once
AVBD_SHEET_FN bool seedSurfaceRow(const SurfaceTable& table, SurfaceRigidRow& row, PxU32 i, float dt)
{
        float w=row.rigidMobility;
        for(PxU32 k=0;k<row.arity;++k)
            w+=row.weights[k]*row.weights[k]*table.state[row.vertices[k]].invMass;
        if(!(w>0))return false;
        row.rho=AVBD_CONTACT_CONDITIONING/(w*dt*dt);
        PxVec3 trial=-row.rigidTravel;
        for(PxU32 k=0;k<row.arity;++k)
        {
            const auto& state=table.state[row.vertices[k]];
            trial+=(state.hat-state.start)*row.weights[k];
        }
        const float motion=trial.dot(row.normal),gap=row.gap+motion;
        row.dual=row.normal*(PxMin(0.f,gap)/(w*dt*dt));
        row.seedImpulseDt=PxVec3(0.f);
        row.seedInverseMobility=0.f;
        for(PxU32 k=0;k<row.arity;++k)
            row.next[k]=surfaceExchange(table.heads+row.vertices[k],i*3+k);
        return true;
}
