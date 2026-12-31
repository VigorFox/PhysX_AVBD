// A zero-displacement line search must reproduce its assembled hinge energy.
// Check each possible tail length and all four active corners against scalar rows.
#include "avbd/DyAvbdHingeBatch.h"
#include "avbd/DyKernelTable.h"
#include <cstdio>

using namespace physx;
using namespace physx::Dy;

static bool checkBatch(const KernelTable& kernels, PxU32 count, bool folded)
{
    AvbdNodalShellRest rest[8];
    AvbdHingeBatch8Args args;
    args.count = count;
    args.energyOnly = false;
    AvbdNodalVec3 gradient(0);
    AvbdNodalReal energy = 0;
    AvbdNodalMat33 metric(PxZero);
    for(PxU32 i = 0; i < 8; ++i)
    {
        const PxU32 row = i < count ? i : 0;
        const PxReal bend = .2f + .03f * row;
        rest[i].kind = AvbdNodalShellRest::Hinge;
        rest[i].length = 1.13f;
        if(folded && row % 2 == 0)
        {
            rest[i].restCos = .8f;
            rest[i].restSin = .6f;
        }
        const PxVec3 x[4] = { PxVec3(.1f, .82f, bend), PxVec3(.6f, -.7f, .07f * row),
                              PxVec3(.03f, 0, .04f), PxVec3(1.16f, 0, .04f) };
        args.rest[i] = &rest[i];
        args.bending[i] = bend;
        args.corner[i] = row % 4;
        AvbdNodalVec3 points[4];
        for(PxU32 k = 0; k < 4; ++k)
        {
            args.px[k][i] = x[k].x;
            args.py[k][i] = x[k].y;
            args.pz[k][i] = x[k].z;
            points[k] = AvbdNodalVec3(x[k].x,x[k].y,x[k].z);
        }
        if(i >= count) continue;
        const auto sample = avbdSampleNodalShell(rest[i], points, AvbdNodalReal(0),
            AvbdNodalReal(0), AvbdNodalReal(bend), args.corner[i]);
        if(!sample.valid) return false;
        energy += sample.energy;
        gradient += sample.gradient;
        metric += sample.metric;
    }
    kernels.launch(AVBD_NODAL_HINGE_BATCH8, &args);
    const auto assembled = args.output;
    args.energyOnly = true;
    kernels.launch(AVBD_NODAL_HINGE_BATCH8, &args);
    if(!assembled.valid || !args.output.valid || assembled.energy != args.output.energy ||
       !(PxAbs(assembled.energy - energy) < 1.e-5f) ||
       !((assembled.gradient - gradient).magnitude() < 1.e-5f)) return false;
    for(PxU32 k = 0; k < 3; ++k)
        if(!((assembled.metric[k] - metric[k]).magnitude() < 1.e-5f)) return false;
    return true;
}

int main()
{
    const auto kernels = KernelTable::makeAvbdCpu();
    for(PxU32 count = 1; count <= 8; ++count)
        for(bool folded : {false, true})
            if(!checkBatch(kernels, count, folded))
            {
                std::fprintf(stderr,"hinge mismatch device=%u count=%u folded=%d\n",
                             unsigned(kernels.device), count, int(folded));
                return 1;
            }
    std::printf("hinge device=%u batches=16\n", unsigned(kernels.device));
    return 0;
}
