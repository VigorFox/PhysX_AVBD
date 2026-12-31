# PhysX AVBD

See the [build guide](../README.md#build-on-windows), [migration guide](MIGRATION.md) and [known physical failures](ROADMAP.md#fix-first) for the scope of this implementation.

Select the CPU backend with `sceneDesc.solverType = PxSolverType::eAVBD`. PhysX owns broad phase, narrow phase, island membership, sleeping and scene publication. The backend compiles Host inputs into a single constraint row and block program. Ordinary joints use `solverPrep`, contacts use the PhysX narrow-phase output, and native deformable materials can supply cooked batches.

## Internal solver boundaries

The CPU and Native CUDA implementations share explicit internal boundaries so physical laws have a single authoritative implementation and opt-in diagnostics or research paths do not couple back into production paths:

- **Step contracts and configuration (`DyAvbdDynamics.h/.cpp`, `DyAvbdSolve.cpp`)**: `AvbdDynamicsContext::parseStepConfig()` reads step-level `PHYSX_AVBD_*` switches once per step into `StepState::AvbdStepConfig`, keeping production contracts (`eCONTRACT_RIGID` / `eCONTRACT_COMMON` with `PHYSX_AVBD_COMMON_STEP=budget` for Particle3 surfaces and volumes) fail-closed against retired research modes. Heavy opt-in profiling arrays reside in a lazily-allocated `AvbdStepProfileScratch` rather than `StepState`.
- **Single-source joint compilation, iteration, and embedded math (`DyAvbdJointCompile.h`, `DyAvbdIterationOps.h`, `DyAvbdJointMath.h`, `DyAvbdRigidMetric.h`)**: Serial, parallel-range, and small-island joint compilation, dual-state synchronization, and SDK constraint writeback share `avbdCompileStandardJointRows<RowWriter>`, `avbdSyncJointDualState()`, and `avbdComputeAndApplyJointWriteback()`. Large-island, small-island, and topology-fallback sweeps share Chebyshev stepping and contact-joint closure operators (`DyAvbdIterationOps.h`). Bounded-row energy/force/stiffness, finite-spring residuals, rotation-chart gradients, endpoint mobility, lock-flag velocity clamping, and hard-row dual updates are shared across CPU Full, CPU Embedded (`DyAvbdEmbeddedBlock.cpp`), CUDA Mode C (`avbdGeneralJoint.cuh`), and CUDA Embedded (`avbdEmbedded.cuh`) via `PX_CUDA_CALLABLE` helpers in `DyAvbdRigidMetric.h`.
- **Typed step lifecycle and topology cache (`DyAvbdDynamics.h/.cpp`, `DyAvbdIslandSolve.inl`)**: Step continuation progresses through explicit `JointRefreshPhase`, `IterPhase`, and `FinishPhase` enums coordinated by `advanceStepPreparation()`, `prepareIterationSweep()`, and `advancePostPrimalIteration()`, with centralized `releaseNpLifetime()` / `releaseLostTouchLifetime()`. Static-topology cache validation and recording share single-source body/row/joint/articulation signature helpers (`isTopologyCacheEligible()`, `avbdCompute*TopologySig()`).
- **Surface admission and Featherstone RC coupling (`surface/SurfaceDispatch.inl`, `DyAvbdFeatherstoneCoupling.inl`)**: Per-surface prescribed-support sheet admission uses typed `AvbdSheetAdmissionReason` evaluation while preserving fail-closed contact validation. CPU Featherstone RC coupling maintains reusable scratch buffers (`AvbdFeatherstoneCouplingScratch`) with O(1) hash-map articulation lookup that fails closed on unknown articulations rather than aliasing index 0.
- **Native GPU execution plan and stage dispatch (`PxgAvbdCudaSolverCore.h/.cpp`)**: Host resource lifecycle (`prepareArticulationBinding()`, shared Full/Embedded `bindGeneralJointDeviceBuffers()`, `ensureNativeJointDeviceBuffers()`, `uploadTruePartitionBatchOffsets()`), explicit route planning (`GpuRoute` / `GpuStepPlan`), and per-stage dispatch (`dispatchGraphAndColorStage()`, `dispatchNodalSurfaceAndVolumeStage()`, `dispatchFeatherstoneCoupledStage()`, `dispatchNativeJointsStage()`, `dispatchRigidPrimalDualStage()`, `dispatchVelocitySolveStage()`) are separated cleanly while preserving CUDA cooperative launches, Mode B Schur networks, and CUDA Graph capture (`mFsLoopGraphExec`).

## Full-pipeline GPU execution

With `PX_GENERATE_GPU_PROJECTS=ON`, selecting `PxSolverType::eAVBD`, `PxBroadPhaseType::eGPU`, `PxSceneFlag::eENABLE_GPU_DYNAMICS`, and a valid `sceneDesc.cudaContextManager` routes stepping through `PxgAvbdDynamicsContext` and `PxgAvbdCudaSolverCore` (`physx/source/gpusolver/src/`), with no step-time `if (eAVBD)` branches in `Sc::Scene`.

For supported rigid contacts the following solver stages run on the GPU stream. PhysX still coordinates the step, including host-side lifecycle and reporting work. Device-resident solver data alone does not establish autonomous island management.

1. Device pre-integration (`avbdGpuPreIntegrationAllLaunch`) builds inertial `pHat`/`qHat` targets and per-body state on device.
2. Direct narrow-phase contact assembly (`avbdGpuBuildContactsLaunch`) consumes GPU narrow-phase sphere and convex outputs directly into split hot/cold `AvbdGpuRowPrimal`/`AvbdGpuRowCold` rows with persistent device edge warmstarting (`mEdgeWarmData`).
3. Graph construction and first-fit coloring (`avbdGpuGraphAndColorCoopLaunch`) compiles CSR adjacency and color buckets in a single cooperative launch.
4. Fixed four-iteration colored in-place Gauss-Seidel primal with world-frame 6×6 LDLT solve and shared dual update (`avbdGpuPrimalDualCoopLaunch`).
5. Velocity reconstruction and split/coalesced velocity prepare (`avbdGpuVelocityPrepareLaunch`), classifying isotropic zero-lock collinear spheres into a contiguous 48-byte `AvbdGpuVelIsoTangentRO` payload aliased onto `velNormalAngRO`/`velPackedNormalAngRO`.
6. Partitioned KKT material velocity solver (`avbdGpuVelocitySolveCoopLaunch`) with `AVBD_MATERIAL_MAX_ITERS = 32` and `1e-5` complementarity residual check, using dynamic shared-memory velocity buffering (`shVel`, `__syncthreads()`) for compact scenes and `AVBD_GPU_VEL_TAIL_MAX = 192` cooperative dispatch for larger graphs.
7. Device sleep evaluation and final pose/velocity writeback (`avbdGpuIntegrateCoreParallelLaunch`).

With `PxSceneFlag::eENABLE_DIRECT_GPU_API` enabled, PhysX disables sleeping on GPU scenes and steps without per-frame host pose readbacks. Native CUDA AVBD supports:

- Eligible rigid contacts (`avbdGpuPrimalDualCoopLaunch`, zero extra launches when no joints are present).
- Native GPU general joints across three modes: Mode A disjoint fixed/spherical D6 pairs (`avbdNativeJoint.cuh`), Mode B coupled Schur contact-joint networks (`SupportedDual` / `EdgeFactorT` up to 128 contacts / 129 groups), and Mode C general colored joint + contact solver (`avbdGeneralJoint.cuh`, `avbdGpuGeneralJointCoopLaunch`, featuring a zero-scratch analytical fast path `eWORK_FAST_LOCK` for locked Revolute/Fixed D6 joints, lazy `D6JointSolverPrep` re-linearization, free-body 4-iter cutoff, and zero-extra-sync convergence early-exit) supporting static/kinematic anchors, all 64 D6 lock masks, hard/soft limits, force/impulse/acceleration drives, breakable joints, `invMassScale`, arbitrary chains/closed loops, GPU Chainmail nets, CPU-prepped non-D6 joints (`PxFixedJoint`/`PxRevoluteJoint`), and high-throughput 256–2048+ parallel Direct GPU environments.
- Solver-agnostic `PxMaximalArticulation` (`physx/include/extensions/PxMaximalArticulation.h`) running across all six backends (`CPU/GPU` × `PGS/TGS/AVBD`) with native closed-loop joints and Direct GPU API support, plus substep-embedded AVBD Block-GS (`PxConstraintFlag::eFORCE_AVBD_SOLVER` / `PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER`, `DyAvbdEmbeddedBlock.cpp` and `avbdEmbedded.cuh`) inside CPU/GPU PGS and TGS scenes without modifying upstream PGS/TGS solver kernels.
- Embedded Featherstone ADMM coupling for `PxArticulationReducedCoordinate` enabled by default in both CPU AVBD (`DyAvbdFeatherstoneCoupling.inl`) and GPU AVBD (`avbdFeatherstone.cuh`), supporting fixed/floating bases, joint limits/drives, mimic joints, self-collision, external closed loops, rigid/MC/cloth/volume coupling, non-cooperative multi-block CUDA Graph capture, and a fused single-launch `avbdGpuFeatherstoneStaticStepHarvestLaunch` kernel for independent multi-environment static-contact locomotion (set `PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE=0` to exercise the legacy fail-closed insertion rejection gate).
- Multi-asset GPU deformable surfaces (`avbdSurface.cu`, routed via `PxgSolverCore::usesSweptStartPoseSurfaceStep()`) and Neo-Hookean deformable volumes (`avbdGpuVolumeCoopLaunch`, routed via `PxgSolverCore::usesNodalVolumeStep()`) with arbitrary 3D curved/non-flat cloth meshes (`SurfaceBasisCook::buildGraphBasis`), rotation-invariant Kelvin-Voigt material damping (with SPD upper-bound viscous tangent on volumes), simultaneous multi-cloth, multi-volume, and mixed cloth+volume coexistence with dynamic add/remove asset retirement (`PxgAvbdSurfaceProgram.h`), full GPU `PxDeformableAttachment` two-way coupling (rigid–cloth, rigid–volume, static/kinematic/dynamic rigid + Featherstone RC links, and FEM–FEM cloth–cloth / volume–volume / cloth–volume via native Block-GS plus symmetric `avbdGpuFemFemAttachCoupleLaunch` closure), two-way dynamic soft-rigid and RC contact coupling (`avbdSoftRigid.cuh`), and Mode C joint coexistence. Compact cloth sheets (`<= 4,096` vertices) run 4 internal substeps per frame with gravity-compensated velocity averaging, native `linearDamping >= 0` and PhysX `mSettlingThreshold`/`mSettlingDamping` parity; all GPU sheets reconstruct exact start-of-step rigid contact points (`anchor - normal * sep`) and distinguish convex half-space contacts (`isHalfSpace`) from overhanging box/corner triangles (minimum-norm barycentric projection).
- Out-of-scope features (GPU PBD particle systems or deeply buried initial soft-body overlap) fail closed with zero-drift rollback before publication.

### GPU reduced-coordinate loops

Native Featherstone kernels advance the tree, including drives, limits, mimics and tendon constraints. AVBD owns the coupling to external constraints. For a same-tree D6 with three locked translations, free rotation, unit mass scales and no drives or limits, the GPU builds a reduced point response `J M^-1 J^T` once per step. One warp handles a tree. Each batch uses up to ten point locks and reuses their D6 preparation storage. Larger trees average the batched corrections on one velocity snapshot. Other joint types retain the general path.

On these trees, self-contact rows share existing narrow-phase witnesses and dual storage. A projected update reads both native link velocities, applies friction and carries a decayed normal seed only on matched, closed contacts. Both endpoints feed the native impulse flush before the drive update. The loop projection runs afterwards and flushes without a second drive solve. The existing coupling iteration budget is unchanged. The same-tree joint count gates the extra projection and flush, and the CUDA graph key includes this choice. Cross-tree and rigid attachments alone add no such launches. It does not establish a four-sweep cost or equivalence to GPU TGS.

For an effective-mass link supporting a dynamic rigid body, a contact matched to a previous witness recovers a quarter of the initial overlap, capped by 0.025 length units and the rigid body's depenetration speed over the step. This row already participates in Featherstone coupling and skips the separate rigid velocity contact pass. Fresh impacts retain the usual cold-start conditioning. Same-tree and cross-tree contacts keep their own response.

The RC probe exercises ordinary and Direct GPU lift, a 12-lock fixed-base tree, and a spatial tendon with a zero-stiffness control and hot scene edits. The Featherstone probe separately exercises a fixed tendon and a mimic. These cases do not qualify every tendon layout. The joint probe uses an unsupported PBD particle system to check rejection, zero drift and retry.

Use CPU AVBD for contact modification, multi-body two-way deformable volume fixtures, and scenes without CUDA hardware.

Run `python tools/run_avbd_gpu_full_pipeline_probe.py <binary-directory> --no-bench` to verify the 11 GPU rigid contract tests (omit `--no-bench` for `stacks_4096/8192/16384`, `pile_2048`, `strip_396` benchmarks). Additional GPU and hybrid validation suites live in `tools/avbd_gpu_joint_probe.cpp` (67 cases), `tools/avbd_gpu_volume_step_probe.cpp`, `tools/avbd_gpu_soft_rigid_probe.cpp` (8 cases), `tools/avbd_gpu_deformable_p1_probe.cpp` (9 P1-1 cases covering 3D curved cloth, Kelvin-Voigt damping, multi-cloth/multi-volume/mixed coexistence, and rigid–cloth / rigid–volume / FEM–FEM `PxDeformableAttachment`), `tools/avbd_gpu_multienv_bench.cpp` (Direct GPU 256–2048 multi-env throughput vs GPU TGS), `tools/avbd_gpu_featherstone_poc_probe.cpp` (9 cases), `tools/avbd_cpu_featherstone_poc_probe.cpp`, `tools/avbd_hybrid_island_probe.cpp` (26 cases), `tools/avbd_maximal_articulation_probe.cpp` (42 cases), and `SnippetArticulationCoupling` (`--verify-all` / `--verify-all --no-force-avbd`).

## Shared step

The simulation uses step-start contacts, inertial targets, colored in-place primal updates, shared dual updates and one pose/velocity publication. Rigid bodies and articulation links have six degrees of freedom per block. Particle vertices have three. Each rigid/deformable contact has one shared reaction.

For rigid velocity contact, the finalized contact point defines both endpoint arms. The normal impulse is unilateral and respects its authored maximum. The two tangential impulses share the Coulomb disk of the same normal load. Independent components and disjoint writable endpoints can run in parallel. Kinematic velocity still enters the relative velocity at contact.

For CPU material updates, each callback can process up to four ready jobs in one scheduled color wave. A wave can already contain ordered runs from several colors. The residual scan uses the same batch bound. Each original job covers at most 32 contact patches. The dispatcher balances the jobs across available workers, and the submitting thread runs one range. Wave and residual barriers order writes and convergence decisions. Small independent components use their existing island batches.

<a id="soft-optimization-no-fork"></a>

## Deformable operators

Cloth and volume may use specialized assembly, cooked topology, compact material data and kernels in the shared step. Both endpoints of a mixed constraint consume the same physical state and reaction. The solver publishes each body once. A separate integration loop, global post-correction or silent fallback violates this contract.

The scalar and eight-lane CUDA volume kernels retain the nearest open static point contact by dual-shifted gap during the incident-row gather. If the trial step closes it, a rank-one correction reuses the local 3×3 factorization. The ordinary dual update still processes all rows, including other planes and multi-node contacts. Pre-existing deep overlap with the world uses the same bounded gap target as dynamic overlap. The closing-speed check excludes gaps explained by the current impact.

The CPU deformable demos run the native Particle3 model. Both surfaces and volumes support nonnegative Kelvin-Voigt elasticity damping (and nonnegative bending damping on surfaces); volumes require `PxDeformableVolumeMaterialModel::eNEO_HOOKEAN`. See the [migration matrix](../tools/run_snippet_avbd_migrations.py) for physical tests and expected unsupported cases.

### Rotating-sphere cloth

The default `SnippetDeformableSurfaceAVBD` window runs a 200 × 200 Particle3 sheet on a prescribed rotating sphere and a static plane. The ordinary CPU-only Visual Studio target uses the PhysX CPU dispatcher and needs no CUDA runtime. When the build includes the `PhysXGpu` target, the same snippet uses native GPU dynamics and GPU broad phase. The startup line identifies `backend=cpu` or `backend=cuda`. Keep the executable with the matching SDK libraries. The GPU build copies published vertices to a pinned host buffer for rendering or headless observation.

Both builds cook the same rest elements, colors and multiscale supports. The shared operators in `lowleveldynamics/src/avbd/surface` use corotated membrane and hinge forces, friction relative to the moving support, and OGC self-contact planes with a shared endpoint offset. Each of the four colored primal rounds uses one support scale (2, 4, 8, 2), followed by a dual update. The step publishes velocity once. The CPU executes bounded ranges through the existing dispatcher. CUDA uses a cooperative grid with warp reductions. Floating-point reduction order and native contact witnesses can differ.

The shared GPU sheet specialization supports both flat and general 3D curved/non-flat triangle meshes (`SurfaceBasisCook::buildGraphBasis`), nonnegative elasticity/bending/linear damping, multiple simultaneous cloth sheets and Neo-Hookean volumes with dynamic add/remove lifecycle retirement, full GPU `PxDeformableAttachment` two-way coupling (rigid–cloth, rigid–volume, and FEM–FEM cloth–cloth / volume–volume / cloth–volume), static/kinematic/dynamic rigid and Featherstone RC articulation contacts (`avbdSoftRigid.cuh`), and Mode C joint coexistence; compact sheets (`<= 4,096` vertices) automatically run 4 internal substeps with gravity-compensated velocity averaging and PhysX settling parity. On CPU the general row compiler handles other supported configurations. The GPU path requires cooperative launch support and rejects incompatible sheet configurations or exhausted geometry storage. Do not mutate the cooked rest topology of an existing GPU sheet in place without removing and re-adding the actor.

Run `SnippetDeformableSurfaceAVBD_64.exe --headless --case=rotating-sphere --frames=650 --dispatcher-threads=8` in either build for the visual workload. Set `PHYSX_AVBD_SURFACE_STATS=1` for operator counts. A completed simulation can still report `FAIL reason=physical_contract` when local stretch or total area exceeds the acceptance limits. CPU and CUDA visual agreement alone does not qualify a backend for general production use.

<a id="parallel-performance-first"></a>

## Parallel acceptance

The native Particle3 path defaults to four shared primal iterations for a practical balance of cost and quality. Assess harder workloads across a bounded range of requests, retaining the four-iteration result and any quality loss at higher budgets. Lock one budget per workload before a performance comparison and check actual execution against it on both arms. Evaluate physical quality, whole-step cost and actual worker scaling together. Validate action and reaction, penetration, strain, release and bounded energy independently on each run. Different schedules may produce different floating-point trajectories. CPU and GPU implementations must preserve parallel work and bounded local kernels.

Changes to contact handoff, assembly, layout, coloring, SIMD, dispatch or device execution follow the [parallel pipeline harness](AVBD_PARALLEL_HARNESS.md). Register the affected workloads and resource budgets before acquisition. Promotion requires a passing comparison against both current production and the fixed baseline for the series.

## Headless checks

With the Checked SDK and snippets built, run from the repository root.

```text
python tools/run_snippet_hello_world_headless.py --cases gated
python tools/run_snippet_joint_headless.py --cases gated
python tools/run_snippet_articulation_rc_headless.py --cases gated
python tools/run_avbd_row_program_probe.py
```

The three snippet runners also accept `--solver pgs` and `--solver tgs`. Compare performance on cases where both solvers meet the physical contract. Measure active contact frames separately from sleeping frames. The default CPU headless cloth and five-body volume cases are `static-box` and `visual-showcase`. The CUDA cloth build defaults to `rotating-sphere` in headless mode.

The Particle3 cloth window in `SnippetDeformableSurfaceAVBD` presents the initial mesh before stepping. Pass `--pvd` to stream its wire mesh to a live PhysX Visual Debugger, or set `PHYSX_AVBD_PVD_CAPTURE_PATH` to record to a file. Live streaming uses the synchronous SDK transport and can slow the window if the debugger reads slowly.
