# AVBD roadmap and known limits

This fork targets a single PhysX solver backend. CPU and CUDA may use different layouts, kernels and schedules. They share the same step contract, physical ownership of each reaction and one accepted publication. The public branch contains the integrated implementation. Research prototypes for GPU joint graphs and autonomous islands remain outside it.

## What the current checks establish

The Windows x64 Checked reference build uses Visual Studio 2022 and, for GPU tests, CUDA 12.8. These are functional checks. A timing or scalability claim requires a separate paired comparison.

| Scope | Coverage |
| --- | --- |
| CPU rigid and articulated scenes | HelloWorld, Joint and ArticulationRC gated suites run with AVBD, PGS and TGS. AVBD also passes the 14 JointDrive cases and Chainmail topology, sag, impact and projectile checks. |
| CPU smoke | The CPU-only smoke client exercises rigid contact, high-speed no-CCD geometry, selected contact modifications, volume support, sleeping and fixed vertices. Its narrow fixtures do not establish support for arbitrary materials or mesh pairs. |
| Native CUDA | The eleven [GPU checks](../tools/avbd_gpu_full_pipeline_probe.cpp) cover rebound, sleep/wake, friction, impact, eccentric rotation, locked axes, kinematics, Direct GPU API, joint rejection, a 396-sphere strip and a 512-sphere pile. A reported joint error is the expected outcome of the negative case. |
| Deformables | Particle3 and the Rigid6 comparison path are available. CPU and CUDA share the prescribed rotating-sphere sheet operators. The broad migration matrices and long-run physical checks still have failures. |

## Fix first

These failures are reproducible with the [Checked builds](../README.md#build-on-windows). Keep the original physical limits and the failing inputs. A completed frame count alone cannot qualify a scene.

| Work item | Reproducer and observation | Exit condition |
| --- | --- | --- |
| CPU volume material coverage | `python tools/run_snippet_avbd_migrations.py --snippet volume` runs 13 cases with two workers. Eleven reach `volume_np_or_material_uncompiled`. The [volume compiler](../physx/source/lowleveldynamics/src/avbd/DyAvbdDynamics.cpp) accepts Neo-Hookean material with nonnegative elasticity damping. Several fixtures use the default corotational model. | Separate fixtures intended to exercise supported material from explicit material rejection tests. Cover the missing law or document rejection at creation. Preserve the original physical assertions and test embedding and buffer edits. |
| Initial overlap | In the same suite, `rigid-on-soft` starts with box/triangle crossings and fails the contact/material domain check. | Validate the initial geometry, support a bounded admissible resolution or report the invalid initial configuration explicitly. Check both endpoint reactions and penetration through release. |
| Five-body unloading | `visual-showcase`, 360 frames. Final edge strain must be below 0.20. Sampled 2/4/8-worker runs gave 0.260, 0.111 and 0.219 respectively. The two-worker migration run failed all 13 volume cases including this one. | Recover consistently across schedules. Check first rebound, loaded tipping, skin stretching, unloading, tetrahedron orientation, volume, embedding and final strain on each run. |
| CPU surface coverage | `python tools/run_snippet_avbd_migrations.py --snippet surface` passes ground, free fall, bending and static box. Stretch and buffer mutation hit the damping restriction. Seven expected rejections cover world pin, dynamic box, sleep/wake, generic self-collision, soft/soft, surface/volume and skinning. | Exercise the two positive cases with supported inputs and preserve negative coverage. Require real supported runs before moving any rejection to the support list. |
| Rotating-sphere sheet | `--headless --case=rotating-sphere --frames=100 --dispatcher-threads=4` completes on both backends. Peak principal stretch reached about 3.72 on CPU and 3.76 on CUDA against a limit of 1.80. Final area ratios exceeded 1.20 against a limit of 1.12. | Track local spikes, strain, area, energy, contact gaps and friction relative to the moving sphere through 650 frames. Validate OGC self-contact and compare swirl and drape against a matching FEM reference. |
| Build combinations | The CPU-only smoke client passes against the CPU SDK. CPU volume settling has failed in a GPU-enabled SDK configuration. | Verify actor availability, compile definitions, buffer ownership and the actual backend separately for each build. Include the full public regression set for any shared change. |

## GPU implementation priorities

The native solver currently reports unsupported constraints for general joints, articulations, deformable volumes and particle systems. The [entry point](../physx/source/gpusolver/src/PxgAvbdCudaSolverCore.cpp) defines the shipping boundary. The following work is pending.

1. **Shared joint and contact graph.** Reuse one device body index, row schedule, history and publication for mixed endpoints. Start with D6 translation locks and fully locked pairs, then cover several contacts sharing a moving endpoint and a static support. Check permitted motion, transmitted load, release and rejection followed by retry. Qualify the mixed graph before specializing isolated pair kernels.
2. **Device-side topology changes.** Keep accepted state available to the next native collision pass. Reuse stable slots without attributing an old reaction to a new pair. Cover changed manifold features, color width changes, parallel removals, activation, large edits, growth and exhausted capacity. Measure the work needed to repair ranges and invalidate graphs. Bound it explicitly.
3. **Island ownership and lifecycle.** Compare device component labels against the PhysX island graph through splits, merges, slot reuse, wake and sleep. Establish matching activity and reporting semantics before handing over scheduling. A rejected step must preserve poses, velocities, contact and joint history, active lists and pending events. Cover ordinary GPU fetch and Direct GPU API separately. Direct GPU API disables sleeping.
4. **Joint families and complex scenes.** Add drives, limits, force caps, mass scaling, break thresholds and callbacks. Test loaded chains, scissor loops and Chainmail with multiple projectiles. Extend coverage to articulation links and audit tendon, mimic and gear behavior. Track CCD, contact modification and threshold reporting across CPU and GPU.
5. **Broader deformables.** Expand beyond a single prescribed sheet. Add multiple sheets, two-way dynamic coupling and volumes with one reaction per mixed constraint. Keep bounded local kernels and the shared four-round step. CUDA is the primary GPU backend here. A portable shader backend can proceed independently.

## Promotion criteria

Use the [parallel pipeline contract](AVBD_PARALLEL_HARNESS.md) and [validator](../tools/avbd_pipeline_harness.py) before changing the default route. Lock the anchor, production and candidate binaries and the affected suites before acquisition.

- Compare complete `simulate` through `fetchResults`, process CPU per frame, transfer bytes, dispatch and waiting, and work per active endpoint. Report P95 and scaling at 1/4/8 workers for rigid and joint workloads. Measure GPU parallelism separately from host worker counts.
- Include 4,096 stacked spheres, a rolling strip of 396 and 1,548 under sustained pressure. Separate saturated sliding from sticking residuals. For soft bodies include the 18 five-body slow frames, default and dense cloth, and the rotating sphere when affected.
- Verify actual device execution, physical work, bounded memory and correct retry behavior. Require the relevant PGS and TGS controls. Floating-point trajectories may vary across schedules. Trading parallelism for accuracy fails acceptance.
- Promote only after a scoped PASS against both baselines. Retain raw evidence with the review or CI run. Keep incomplete or noisy results on HOLD.
