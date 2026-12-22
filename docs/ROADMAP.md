# AVBD roadmap and known limits

This fork targets a single PhysX solver backend. CPU and CUDA may use different layouts, kernels and schedules. They share the same step contract, physical ownership of each reaction and one accepted publication. The public branch contains the integrated implementation. Research prototypes for GPU joint graphs and autonomous islands remain outside it.

## Release plan

The first public milestone is a reproducible CPU demonstration of a net catching a ball and a loaded scissor lift completing a cycle. A reviewer should be able to build from a fresh checkout, inspect motion and run the same physical checks as CI. The reference revision is [the 5.9.0 integration](https://github.com/VigorFox/PhysX_AVBD/commit/87fa68e15c7dcf47da1c8c9509b76c767ec9500b). The estimates below are qualitative starting points. Use the evidence in the last column to track progress and report test counts separately.

| Area | Initial estimate | Next evidence needed |
| --- | ---: | --- |
| AVBD core | 90% | Trace one contact and one joint from prediction through four rounds, shared reaction and one publication. Keep energy, contact modification and fast motion without CCD in regression. |
| CPU rigid bodies and joints | 85% | Run the HelloWorld and Joint contracts with AVBD, PGS and TGS. Include AVBD drives and force caps. |
| Mechanisms and closed loops | 80% | Check loaded and unloaded scissors for 600 frames. Record tilt, stroke and anchor error. Require net deflection, containment and rebound in Chainmail. |
| Native GPU rigid bodies | 70% | Run the eleven device checks with actual CUDA execution on positive cases. Record cold and steady transfers, retry and sleep/wake separately. |
| GPU joints and autonomous stepping | 50% | Qualify mixed joint/contact endpoints, topology edits and island lifecycle in that order. Require the [promotion criteria](#promotion-criteria) before integration. |
| Deformables | 60% | Resolve the [material and geometry failures](#fix-first) before qualifying the five-body and rotating-sheet workloads. Keep unsupported inputs visible. |
| Automated validation | 85% | Verify identity, frame count, physical result and process status. Save individual failure logs. Count expected rejections separately. |
| Cross-platform build and CI | 40% | Build the CPU SDK and the same headless checks on Windows/MSVC and Linux/GCC, then repeat on hosted runners. Keep hardware timing off shared CI. |
| Upstream compatibility | 35% | Compare one small change at a time against a pinned NVIDIA revision. Recheck the public solver enum, scene construction, shared ABI, GPU entry points and serialization before any SDK rebase. |
| Reviewability | 30% | Give each change a narrow diff, baseline, failing example, fix and control. Keep independent upstream bug fixes separate from the backend. |
| Community examples | 20% | Publish a measured Chainmail trace with reproduction commands and a loaded-scissors example. Follow with recorded motion and the GPU limitations. |

### Delivery order

1. **Reproduce the CPU examples.** The [headless suite](../README.md#headless-cpu-checks) and [measured impact](chainmail.svg) have local Windows and Linux results. The [first hosted run](https://github.com/VigorFox/PhysX_AVBD/actions/runs/51025991423) passed on Ubuntu and exposed a secondary impact failure on Windows. Retain JUnit, raw logs and the impact plot on both platforms. Record a short motion clip with revision, solver, step size and worker count once both platforms pass consistently.
2. **Make failures actionable.** The surface and volume suites separate material rejections and initial overlap from supported cases. Next, isolate the first edge crossing during compression, then address free-fall drift and loaded recovery. Preserve the failing inputs and physical limits across worker counts.
3. **Qualify native CUDA.** Follow the [GPU sequence](#gpu-implementation-priorities). Keep experimental joint and island work out of production until both physical checks and performance comparisons pass. Keep CUDA and any future shader port in separate changes.
4. **Prepare upstream review.** Start with a self-contained SDK bug and its reproducer. For AVBD, review the CPU construction and build integration first, then row assembly and solver contracts, then mechanism and device support. Every proposed slice needs a buildable base, controls and explicit unsupported cases. A fork CI pass alone does not establish compatibility with newer SDKs.

## What the current checks establish

### Local CPU results

The static Checked build runs on Windows x64 with Visual Studio 2022 and on Ubuntu 22.04 under WSL 1 with GCC 11.2. The 16 CTest groups run **75 physical checks** (49 AVBD, 13 PGS and 13 TGS), including the schedule-sensitive secondary impact below. The 21 negative checks cover seven unsupported operations, two damped membranes, eleven corotational volumes and one initial overlap. The tool suite passed 98 tests per platform and skipped two that need the private contact lab. See [hosted runs](https://github.com/VigorFox/PhysX_AVBD/actions/workflows/avbd-cpu.yml) for the native runners. A timing or scalability claim requires a separate paired comparison.

WSL 1 sometimes stalled in priority-inheritance mutex operations, also reproduced with a small pthread-only program. The WSL 1 results use `AVBD_HEADLESS_WSL1=ON`. This selects `PTHREAD_PRIO_NONE` before creating the SDK in static test processes. Native Linux keeps the default protocol. The option does not change the simulation schedule or worker count.

| CPU AVBD measurement | Windows | Linux |
| --- | ---: | ---: |
| Chainmail rebound from the lowest ball center, m | 14.853 | 14.421 |
| Maximum corner drift, m | 0 | 0 |
| Loaded scissors, peak platform tilt | 11.437° | 11.426° |
| Platform stroke, m | 3.1174 | 3.1177 |
| Maximum loop anchor error, mm | 0.4181 | 0.4182 |

Both examples ran 600 steps with two dispatcher workers. These are observations from one run per platform. Chainmail is a containment and rebound check. It does not establish a speed comparison with TGS.

The flat free-fall probe now measures the mean height with a wider accumulator. In the old measurement, 2,500 identical heights at frame 12 produced 0.00012064 m of apparent error against a 0.0001 m limit. The same 30-frame capture measures zero deviation. The limit and solver precision are unchanged. The free-flight probe now also measures planarity. The buffer-edit check requires an inward velocity and a displacement between zero and the authored 0.01 m after the first fetch.

### Coverage by path

The smoke client and CUDA checks below have separate build requirements. The native GPU reference build uses CUDA 12.8. The CPU workflow does not run GPU workloads.

| Scope | Coverage |
| --- | --- |
| CPU rigid and articulated scenes | HelloWorld, Joint and ArticulationRC gated suites run with AVBD, PGS and TGS. AVBD also passes the 14 JointDrive cases and Chainmail topology, sag, impact and projectile checks. |
| CPU volume fixtures | Eleven physical checks cover ground, rolling, static and dynamic support, a separated rigid load, soft contact, unloaded recovery, a secondary impact, two embedding layouts and a buffer edit. The fixtures explicitly select Neo-Hookean material and cook rectangular cells at their rest dimensions. A fatal SDK error stops the frame counter before publication. Append `-corotational` to a material fixture such as `ground` to exercise rejection. |
| CPU smoke | The CPU-only smoke client exercises rigid contact, high-speed no-CCD geometry, selected contact modifications, volume support, sleeping and fixed vertices. Its narrow fixtures do not establish support for arbitrary materials or mesh pairs. |
| Native CUDA | The eleven [GPU checks](../tools/avbd_gpu_full_pipeline_probe.cpp) cover rebound, sleep/wake, friction, impact, eccentric rotation, locked axes, kinematics, Direct GPU API, joint rejection, a 396-sphere strip and a 512-sphere pile. A reported joint error is the expected outcome of the negative case. |
| Deformables | Seven Particle3 CPU surface cases pass, covering ground, stretch, flat free fall, free flight, bending, static box and a buffer edit. The Rigid6 comparison path remains available. The volume matrix and rotating-sphere runs still have physical failures. |

## Fix first

The [headless CPU build](../README.md#headless-cpu-checks) includes the full volume matrix. Run `python tools/run_snippet_avbd_migrations.py --bin-dir build/avbd-headless/bin/checked --snippet volume` for all 15 cases. This diagnostic command returns failure for the original overlap and any failed stress test. CTest checks the overlap separately as a rejection and omits compression, common gravity and the five-body showcase. Both recovery tests remain mandatory.

To isolate recovery, append `--cases soft-soft-unloaded,soft-soft-recovery` to the command. Both fixtures disable gravity and start 3 m apart at opposing velocities of 2 m/s. The unloaded pair starts at 8.5 and 11.5 m without a floor. The original pair starts at 5 and 8 m above a plane. Both must separate by more than 2.5 m and finish below 0.08 edge strain at step 360. The unloaded case also requires approach within 2.1 m, peak edge strain above 0.01 and peak kinetic energy within 0.5% of its initial value. In six Windows and WSL 1 runs at 2, 4 and 8 workers, unloaded final strain ranged from 0.00000566 to 0.0000252.

The rolling probe records the final simulation cage minimum as `minY` and the lowest published collision vertex over the entire run as `minCollisionY`. The enclosing voxel cage reached about −0.23 m while the embedded sphere touched the plane within 0.000001 m. The check requires ground contact within 1 mm, travel and rotation. Editing a volume buffer now requires an actual inward response after fetching the published positions and velocities.

| Work item | Reproducer and observation | Exit condition |
| --- | --- | --- |
| Secondary impact | The hosted Windows run of `soft-soft-recovery` reached 0.1253 final edge strain. Locally with four workers the lower surface came within 1 mm of the floor at step 266. Strain was 0.0157 one step earlier and 0.2976 at step 360. The Windows eight-worker run reached 0.080056. | Check the `[AVBD_PAIR_RECOVERY]` record and the physical gate together. Keep the original 360-step limit below 0.08 across schedules. Trace contact release and deformation after the floor impact before attributing the failure to a specific solver operation. |
| Initial overlap | `rigid-on-soft` starts with six intersecting triangles and a 0.10 m overlap. It still rejects the first step. `rigid-on-soft-separated` drops the same load from a gap and finishes with about 0.024 edge strain. | Keep the geometric witness and reject before publication. Require a supported recovery path before claiming overlapping starts. |
| Compression | `rigid-squeeze` recorded a box edge crossing a triangle despite zero hits in the eroded box core. The first crossing was at zero-based frame 149 on Windows and 130 on WSL 1 with two workers. | Check both bodies throughout loading and release. Require zero crossings, zero core hits and no contained rigid vertices. |
| Common gravity | `free-fall-triplet` previously started with unintended strain. Cooking the rest dimensions reduced the Windows relative drift over 60 steps from 1.746 m to 0.01956 m. WSL 1 with eight workers still measured 0.02033 m. | Keep the 0.020 m relative drift and shape limits and the 0.98 minimum determinant threshold. Check the first contact activation and the ballistic trajectory at 2, 4 and 8 workers. |
| Five-body unloading | `visual-showcase`, 360 frames. Final edge strain must be below 0.20. Sampled 2/4/8-worker runs gave 0.107, 0.070 and 0.104 on Windows and 0.305, 0.164 and 0.671 on WSL 1. | Recover consistently across schedules. Check first rebound, loaded tipping, skin stretching, unloading, tetrahedron orientation, volume, embedding and final strain on each run. |
| CPU surface coverage | The supported stretch and mutation fixtures use zero elasticity damping. The original inputs with damping 0.1 remain as `stretch-damped` and `buffer-mutation-damped`. Both report `host_np_or_damping_uncompiled` before any frame is published. Seven separate unsupported cases cover world pin, dynamic box, sleep/wake, generic self-collision, soft/soft, surface/volume and skinning. | Only count damped inputs as supported after they complete with a verified dissipative response. Require physical checks for every newly supported operation. |
| Rotating-sphere sheet | `--headless --case=rotating-sphere --frames=100 --dispatcher-threads=4` completes on both backends. Peak principal stretch reached about 3.72 on CPU and 3.76 on CUDA against a limit of 1.80. Final area ratios exceeded 1.20 against a limit of 1.12. | Track local spikes, strain, area, energy, contact gaps and friction relative to the moving sphere through 650 frames. Validate OGC self-contact and compare swirl and drape against a matching FEM reference. |
| Build combinations | The CPU-only smoke client passes against the CPU SDK. CPU volume settling has failed in a GPU-enabled SDK configuration. | Verify actor availability, compile definitions, buffer ownership and the actual backend separately for each build. Include the full public regression set for any shared change. |

## SDK compatibility and review order

The public fork and NVIDIA have separate histories. For this source audit the explicit reference was [5.9.0](https://github.com/NVIDIA-Omniverse/PhysX/commit/517a0073715120e114ee055b63b26c95e00d9039). The two inputs were [fork 87fa68e](https://github.com/VigorFox/PhysX_AVBD/commit/87fa68e15c7dcf47da1c8c9509b76c767ec9500b) and [NVIDIA f87feb8, SDK 5.13.0](https://github.com/NVIDIA-Omniverse/PhysX/commit/f87feb8a733d81fe168e427656bdcc11be104187). The audit compares tracked paths under `physx/` with rename detection off. For each path changed on both sides it runs `git merge-file -p fork reference upstream` on the three file contents in a scratch directory. It does not apply a merge or verify binary compatibility.

Of the 322 fork paths, 206 were additions unique to the fork. All 116 modified files also changed upstream. Git could combine 96 textually and reported **40 conflict regions in 20 files** with Git 2.31.1. Eleven public headers differ from the reference. Ten of those merge textually, including interfaces whose virtual methods or data layout changed.

| Review slice | Evidence required before moving on |
| --- | --- |
| SDK build and scene selection | Resolve snippet and GPU CMake lists independently. Verify solver selection, scene creation, fetch and teardown against the target SDK. Keep existing PGS and TGS clients in the build. |
| Constraint API and serialization | Audit the `PxPhysics` and `PxConstraint` virtual interfaces, shader table size and lifetime, factory behavior and OmniPVD notifications. Both trees changed `PX_BINARY_SERIAL_VERSION`. Assign a version for the resulting layout, regenerate metadata, round-trip new collections and reject mismatched inputs. |
| Deformable actors and attachments | Start with `NpDeformableAttachment.cpp` and `NpPhysics.cpp`, which together account for 13 conflict regions. Review target types, actor lifetime and host/device buffer ownership across Np, Sc and Dy. Exercise create, edit, simulate, fetch and release on each supported backend. |
| GPU integration | Check the simulation controller, activity and result publication with both GPU-enabled and CPU-only SDK builds. Require the device checks below and the paired performance evidence before changing defaults. |

Use the [review template](../.github/PULL_REQUEST_TEMPLATE.md) for each slice. Review the upstream GPU contact-copy fix separately. SDK 5.13 compatibility remains unverified until the port builds and the controls pass.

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
