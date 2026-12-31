# AVBD Public API Behavior & Verification Summary

This document summarizes the verified public API behavior, known contract boundaries, and regression entry points for the unified PhysX AVBD solver (Windows x64 MSVC 2022, CPU and CUDA).

## 1. Verified Coverage

| Suite | Scope | Command |
| --- | --- | --- |
| Static CPU CTest (`60/60`) | Core rigid/joint/RC/cloth/volume gates, `ApiAudit`, `BoundedContact`, `HingeEnergy` (native/AVX/SSE2), `CapsuleMomentum` / `CapsuleReverse`, swept cloth self-contact, 5-chain joint impact & stress, `visual-showcase` (2/4/8 workers), `step_policy` | `ctest --test-dir build/avbd-headless -C checked -j 2 --no-tests=error --output-on-failure` |
| Standalone SDK Compat (`tools/avbd_sdk_compat`) | 35 isolated headless snippet clients / 42 acceptance groups covering contact modification & reporting, custom joints/geometry/convex, gyroscopic conservation, mass properties, mimic/rack/tendon joints, CCD ownership, split-sim, and PhysX Vehicle (`42/42` Checked; `40/40` applicable Release excluding `sdk_instrumentation`) | `cmake -S tools/avbd_sdk_compat -B build/avbd-sdk-compat -DAVBD_SDK_CONFIG=checked -DAVBD_SDK_BIN_DIR=<sdk_bin>` then `ctest --test-dir build/avbd-sdk-compat -C Release --output-on-failure` |
| Dynamic API Client (`ApiAudit`) | Verifies actual loaded `PhysX_64.dll` and checks rigid speed caps, free tops, sliding/recovery, 16 compliant springs, 90 kinematic touch trials, 112 mixed rigid-remote-soft comparisons, 8 coupled rigid-cloth-floor scenes, articulation drops, 16 deformable controls, and per-component iteration budgets | `cmake -S tools/avbd_headless/api_audit -B build/avbd-api-audit -DAVBD_SDK_CONFIG=checked -DAVBD_SDK_BIN_DIR=<sdk_bin>` then `ctest --test-dir build/avbd-api-audit -C Release -V` |
| CUDA Production Regression (`12/12` Checked, `13/13` Release) | CPU/GPU soft drift & impact momentum, damped cloth & OGC slope, CPU PGS embedded stress, 5-body bounce, GPU FEM-FEM contacts, GPU CCD & rollback, buried rigid, deterministic gripper, non-iso support, 16 Huber-Coulomb ramp cases, GPU rigid API parity (gyroscopic, speed cap, static/dynamic friction, `maxDepenetrationVelocity`), and mixed-scene GPU throughput gate (Release) | `python -B tools/run_avbd_production_regression_probe.py <cuda_sdk_bin> --config release` |
| Multi-Solver Coupling Arena (`6/6`) | 6-bay RC/MC/cloth coupling across `GPU/CPU` × `AVBD/TGS/PGS` with `eFORCE_AVBD_SOLVER` | `<cuda_sdk_bin>/SnippetArticulationCoupling_64.exe --verify-all` |
| GPU Soft-Rigid Probe (`8/8`) | Bidirectional GPU rigid-cloth, rigid-volume, deep overlap fail-closed recovery, and GPU/CPU cloth ground settling | `tools/avbd_gpu_soft_rigid_probe.cpp` |
| Python Harness Unit Tests (`115/115`) | Runner parsing, reference-gate policy, and headless orchestration | `python -B -m unittest discover -s tools -p "test_*.py"` |

## 2. Implemented Public API Contracts

### Rigid Bodies, Contacts & Joints (CPU + GPU Parity Status)

- **Free motion & gyroscopic forces (`CPU + GPU`)**: `avbdRigidPrediction` clamps linear/angular velocities before integration and runs principal-momentum implicit midpoint + Cayley rotation (`avbdFreeTop`) when `PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES` is enabled without angular locks (`< 1e-4` angular momentum & energy drift over 600–6000 frames). Unconstrained bodies preserve exact inertial velocities without quaternion finite-difference decay.
- **Static vs. dynamic friction & restitution (`CPU + GPU`)**: Stick is tested against static friction; sliding projects onto the dynamic friction disk. Step-end closing contacts (`gap <= 0`) qualify consistently for normal arrest and restitution. `PxRigidBody::setMaxDepenetrationVelocity` bounds initial penetration recovery bias without throttling incoming travel or bounce.
- **Contact modification, friction anchors & compliant springs (`CPU`)**: `PxContactSet::setTargetVelocity`, `setInvMassScale0/1`, `setInvInertiaScale0/1`, `PxContactPair::extractFrictionAnchors`, and negative restitution (`PxMaterial::setRestitution < 0` + `setDamping`, force and acceleration modes) are honored on CPU AVBD.
- **Mixed-scene isolation & component recovery (`CPU`)**: `partitionRigidContacts` isolates rigid components that do not share writable DOFs with deformables, preventing distant cloth/volume actors from altering rigid contact laws or restitution. Normal SDK builds recover locally on finite contact/material failures via `recoverLocalComponents` (up to 8x component halving, holding start state only on unrecoverable components). Strict fail-closed rejection (`PHYSX_AVBD_STRICT_STEP=1`) is compiled only into the private static test SDK (`PX_AVBD_TEST_FIXTURES=1`).
- **Joints & Featherstone (`CPU`)**: Angular velocity motors integrate per step; rack/pinion, custom pulley, and fixed-arm world stops (vehicle suspension) separate geometric recovery from physical velocity impulse; mixed point-lock + hard angular stops include tension geometric stiffness; grounded coaxial 1-DOF trees condense cleanly with exact leaf-to-root reaction writeback; Featherstone spatial/fixed tendons evaluate limits at predicted step-end length and close mimic joints after drives.
- **CCD ownership (`CPU + GPU`)**: `RaycastCCDManager::doRaycastCCD` leaves AVBD scenes unchanged so AVBD remains the single pose/velocity owner. `Sc::Scene` joins kinematic velocity setup before AVBD's inertial narrow-phase query.

### Deformables (CPU + GPU)

- **Speed limits, damping, material updates & budgets**: `PxDeformableBody::setMaxLinearVelocity` is enforced in prediction and writeback on CPU and GPU. CPU AVBD honors actor-wide `settlingThreshold`/`settlingDamping`, refreshes cached host material snapshots on actor insertion and material events, and schedules per-component `solverIterationCounts` budgets (minimum 4 unless overridden by `PHYSX_AVBD_LOCAL_ITERATIONS`).
- **High-speed cloth self-contact & cloth SIMD (`CPU`)**: Swept relative-speed bounds with 6-corner endpoint separation filtering prevent 30 m/s and opposing 9 m/s self-tunneling. Single-node colored cloth assembly caches the regular membrane/hinge/contact prefix on the stack (`AvbdShellTrial`), accumulates local energy deltas, unifies flat-hinge arithmetic across AVX2/FMA and AVX, shares the 4-lane membrane kernel on non-FMA AVX, and widens `PxsDeformableQueryWork::InlineCapacity` from 8 to 16 (~7–11% step-time reduction on 25×25 and 50×50 box-drape workloads).

## 3. Known Boundaries

1. **Nodal contact policies (CPU)**: Nodal contacts use passive friction; nodal restitution, damping, dominance, and contact modification emit a one-time warning in normal builds and are rejected under strict fixtures. Negative rest offsets on zero-thickness cloth clamp to zero.
2. **Discrete rigid contacts in coupled components (CPU)**: Static triangle meshes, finite contact impulse caps, negative rest offsets, and actively modified contacts within a coupled rigid-deformable component use discrete contact rows without full continuous-separation proofs.
3. **CPU-only vs. GPU parity**: Contact modification (`targetVelocity`, `invMassScale`), negative-restitution compliant springs, friction-anchor reporting, and actor-wide cloth/volume settling damping are currently CPU-only and tracked in [ROADMAP.md](ROADMAP.md).
4. **Release instrumentation**: Release builds omit `SnippetOmniPvd` (`PX_SUPPORT_OMNI_PVD=0`) and profiler zone events (`SnippetCustomProfiler`), tagged as `sdk_instrumentation` in `tools/avbd_sdk_compat/CMakeLists.txt`.
