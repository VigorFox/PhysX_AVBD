#pragma once
AVBD_SHEET_FN bool seedSurfaceRow(const SurfaceTable& table, SurfaceRigidRow& row, PxU32 i, float dt)
{
        float w=0;
        for(PxU32 k=0;k<row.arity;++k)
            w+=row.weights[k]*row.weights[k]*table.state[row.vertices[k]].invMass;
        if(!(w>0))return false;
        row.rho=AVBD_CONTACT_CONDITIONING/(w*dt*dt);
        PxVec3 trial=-row.rigidTravel,elastic(0);
        for(PxU32 k=0;k<row.arity;++k)
        {
            const auto& state=table.state[row.vertices[k]];
            trial+=(state.hat-state.start)*row.weights[k];
            elastic+=table.residual[row.vertices[k]]*row.weights[k];
        }
        const float motion=trial.dot(row.normal),gap=row.gap+motion;
        row.dual=row.normal*(PxMin(0.f,gap)/(w*dt*dt));
        if(gap<=0)
        {
            const float load=PxMax(0.f,elastic.dot(row.normal)-gap);
            const PxVec3 slip=trial-row.normal*motion;
            const float len=slip.magnitude();
            if(load>0 && len>0)
            {
                row.seedImpulseDt=-slip*(PxMin(1.f,row.friction*load/len)/w);
                row.seedInverseMobility=1.f/w;
            }
        }
        for(PxU32 k=0;k<row.arity;++k)
            row.next[k]=surfaceExchange(table.heads+row.vertices[k],i*3+k);
        return true;
}
