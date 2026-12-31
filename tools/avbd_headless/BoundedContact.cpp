// Check the force/energy pair used for limited rigid-nodal tractions.
// The API tests separately exercise the full connected component.
#include "DyAvbdOgcActivation.h"
#include <cstdio>
#include <initializer_list>

using namespace physx;

int main()
{
    const double stiffness = 1200, rho = 5000;
    unsigned samples = 0;
    for (double radius : {0., .02})
        for (double limit : {2., 30.}) // quadratic and logarithmic branches
            for (double lambda : {0., -1.})
            {
                const double onset = Dy::avbdOGCLoadedGap(limit, radius, stiffness) - (limit + lambda) / rho;
                const auto evaluate = [&](double gap)
                {
                    return Dy::avbdBoundedNormalEnvelope(gap, lambda, rho, radius, stiffness, limit);
                };
                const auto reference = Dy::avbdOGCNormalEnvelope(onset, lambda, rho, radius, stiffness);
                const double h = 1.e-7;
                for (double shift : {-.1, -.0001, .0001})
                {
                    const double gap = onset + shift;
                    const auto at = evaluate(gap), left = evaluate(gap - h), right = evaluate(gap + h);
                    const double force = (left.energy - right.energy) / (2*h);
                    const double slope = (left.force - right.force) / (2*h);
                    if (!(at.force >= 0 && at.force <= limit && at.hessian >= 0 &&
                          PxAbs(force - at.force) < 1.e-6 && PxAbs(slope - at.hessian) < 1.e-3 &&
                          (shift > 0 ? at.force < limit :
                            at.force == limit && at.hessian == 0 &&
                            PxAbs(at.energy - (reference.energy - limit*shift)) < 1.e-10)))
                    {
                        std::fprintf(stderr, "r=%g limit=%g lambda=%g gap=%g force=%g slope=%g\n",
                                     radius, limit, lambda, gap, force, slope);
                        return 1;
                    }
                    ++samples;
                }
            }
    std::printf("bounded normal samples=%u\n", samples);
    return 0;
}
