# PhysX AVBD

An experimental **Augmented Vertex Block Descent** solver for [NVIDIA PhysX 5.9.0](https://github.com/NVIDIA-Omniverse/PhysX/tree/110.1-omni-and-physx-5.9.0). Select AVBD when creating a PhysX scene. PGS and TGS remain available.

```cpp
// Start with a configured PxSceneDesc, including a dispatcher and filter shader.
sceneDesc.solverType = physx::PxSolverType::eAVBD;
physx::PxScene* scene = physics->createScene(sceneDesc);
```

The solver combines contact, joint and material contributions in local blocks. Rigid bodies and links use six degrees of freedom. Particle3 vertices use three. A step predicts motion, solves independent blocks of each color in parallel, updates shared reactions, then reconstructs velocities and publishes the accepted state.

![CPU AVBD Chainmail measured at contact, maximum deflection and rebound, with a ten-second height trace](docs/chainmail.svg)

**Chainmail impact.** A ball of radius 2 m falls into a 30 × 30 net with four fixed corners and 1,740 spherical joints. The lines join measured body centers after each simulation step. This Windows Checked run used CPU AVBD for 600 steps at 60 Hz. [Reproduce the figure and run the loaded scissor lift](#headless-cpu-checks).

**Upgrading from the previous main branch?** This branch starts a new history and changes the public API. Read the [migration guide](docs/MIGRATION.md) before rebuilding. The previous source remains available at [avbd-legacy-20260826](https://github.com/VigorFox/PhysX_AVBD/tree/avbd-legacy-20260826).

## Which path should I use?

| Path | What you can try | Current limits |
| --- | --- | --- |
| CPU AVBD | Rigid contacts, general joints and drives, `PxMaximalArticulation` (closed loops, scissors, Chainmail), embedded Featherstone `PxArticulationReducedCoordinate` coupling (enabled by default), substep-embedded `eFORCE_AVBD_SOLVER` in PGS/TGS, Particle3 cloth and Neo-Hookean volumes | Surface elasticity/bending damping, multi-body surface coupling and deformable attachments remain explicitly rejected. |
| Hybrid CUDA | A CPU scene with a CUDA context (`eENABLE_GPU_DYNAMICS` clear). Eligible rigid contacts run on the GPU. | The host still assembles contacts, handles reports and publishes state. Eligibility depends on the entire program. |
| Native CUDA | GPU broad phase and dynamics for rigid contacts, general D6/CPU-prepped joints (Modes A/B/C), `PxMaximalArticulation`, substep-embedded `eFORCE_AVBD_SOLVER` in GPU PGS/TGS, embedded Featherstone `PxArticulationReducedCoordinate` coupling, single Neo-Hookean volumes, and Particle3 cloth sheets with two-way soft-rigid and RC coupling | Tendon coverage is limited to tested native Featherstone cases. PBD particle systems, multi-sheet/multi-volume soft-soft contacts and autonomous device island management remain outside scope (fail-closed rollback). |

Start with the CPU build for the widest coverage, or use `SnippetArticulationCoupling` to compare all six backends (`GPU/CPU` × `AVBD/TGS/PGS`) side by side. The rotating-sphere cloth matches official drape, bidirectional swirl and zero sphere penetration (`minSphereSdf ~ +10 mm`) while still exceeding the strict `1.80` peak-stretch showcase gate on **both** CPU and CUDA. See [open issues and exit criteria](docs/ROADMAP.md) before choosing a backend for an application.

## Headless CPU checks

From the repository root, build eight console examples and the public regression probes against the static SDK. Use an x64 compiler (Visual Studio 2022 or GCC 11), CMake 3.22 or later and Python 3.9 or later. The commands use only the Python standard library. Use `python3` if that is your interpreter name. This build runs without a display, Packman or CUDA.

```sh
cmake -S tools/avbd_headless -B build/avbd-headless -DCMAKE_BUILD_TYPE=checked
cmake --build build/avbd-headless --config checked --parallel 3
ctest --test-dir build/avbd-headless -C checked --no-tests=error --output-on-failure
```

On **WSL 1 only**, add `-DAVBD_HEADLESS_WSL1=ON` to the configure command if worker threads hang. This selects mutexes without priority inheritance in the static test executables. The option defaults to off.

To reproduce the impact figure and inspect one loaded cycle with 18 links, eight loop joints and eight cargo bodies, run the following commands. The plotter requires a successful physical check and all 600 motion samples. Its extra recording work makes it unsuitable for timing.

```sh
python tools/plot_avbd_chainmail.py --bin-dir build/avbd-headless/bin/checked --output build/avbd-headless/impact.svg
python tools/run_snippet_articulation_rc_headless.py --bin-dir build/avbd-headless/bin/checked --solver avbd --cases scissor-cycle
```

The [CPU workflow](.github/workflows/avbd-cpu.yml) runs the AVBD fixtures and PGS/TGS controls. It checks seven unsupported surface operations, two supported damped membrane cases and eleven unsupported corotational volume inputs separately. The volume overlap fixture now requires a measured penetrating start, recovery without a launch and all 180 frames.

The [API behavior audit](docs/AVBD_API_BEHAVIOR_AUDIT.md) summarizes the verified contract boundaries and test coverage. CI requires all 60 static groups, including `ApiAudit`, joint impact/stress suites, high-speed cloth self-contact, sustained capsule contact, three-ISA hinge checks, and the five-body volume showcase across 2, 4 and 8 workers. The standalone [SDK compatibility suite](tools/avbd_sdk_compat/CMakeLists.txt) isolates the 42 optional dynamic-SDK snippet checks without modifying upstream `physx/snippets/`.

Normal CPU simulations recover from finite contact failures locally. Invalid data and unsupported inputs still stop publication. Only the private headless SDK recognizes `PHYSX_AVBD_STRICT_STEP=1`. CTest sets it for the fixtures. The `avbd.volume.step_policy` test compares both modes using the same initial floor penetration.

The 360-step soft-body pair test runs with and without a floor. Both `soft-soft-unloaded` and `avbd.volume.secondary_impact` (`soft-soft-recovery`) now pass across 2/4/8 workers and remain required CI checks. See the [measurements and remaining open cases](docs/ROADMAP.md#fix-first).

## Build on Windows

Use Visual Studio 2022 with the x64 C++ tools, CMake, Python 3 and Git LFS. The PhysX project generator uses Packman to fetch dependencies. Run in PowerShell from the repository root.

```powershell
git lfs install
git lfs pull
Push-Location physx
.\generate_projects.bat vc17win64-cpu-only
cmake --build compiler\vc17win64-cpu-only --config checked --target SnippetHelloWorld SnippetJoint SnippetJointDrive SnippetArticulationRC SnippetArticulationCoupling SnippetChainmail SnippetDeformableVolumeAVBD SnippetDeformableSurfaceAVBD
Pop-Location
```

### Try a CPU scene

```powershell
$bin = ".\physx\bin\win.x86_64.vc143.md\checked"
& "$bin\SnippetHelloWorld_64.exe" --headless --solver=avbd --case=sub-bounce-stack --frames=360
python tools/run_snippet_joint_headless.py --solver avbd --cases gated
python tools/run_snippet_articulation_rc_headless.py --solver avbd --cases gated
python tools/run_snippet_avbd_migrations.py --snippet chainmail
```

Run a snippet without `--headless` to open its viewer. The CPU cloth viewer starts with a 25 × 25 sheet falling onto a box (CUDA builds default to the 200 × 200 rotating sphere). Use `--pvd` for live streaming or `--rotating-sphere` for the 200 × 200 stress scene. The following commands exercise the volume showcase and the rotating sphere without a window. Check the final `[AVBD_GATE]` status even if all frames complete.

```powershell
& "$bin\SnippetDeformableVolumeAVBD_64.exe" --headless --case=visual-showcase --frames=360 --dispatcher-threads=4
& "$bin\SnippetDeformableSurfaceAVBD_64.exe" --headless --case=rotating-sphere --frames=100 --dispatcher-threads=4
```

### Try native CUDA

Use a separate checkout for this build. Both presets write DLLs with the same names. Install the CUDA toolkit with Visual Studio integration and use a compatible NVIDIA driver. The Windows Checked build was exercised with CUDA 12.8. The sheet requires cooperative launch support.

```powershell
Push-Location physx
.\generate_projects.bat vc17win64
cmake --build compiler\vc17win64 --config checked --target PhysXGpu SnippetArticulationCoupling SnippetDeformableSurfaceAVBD
Pop-Location
$bin = ".\physx\bin\win.x86_64.vc143.md\checked"
python tools/run_avbd_gpu_full_pipeline_probe.py "$bin" --no-bench
python tools/run_avbd_gpu_full_pipeline_probe.py "$bin" --rc suite
python tools/run_avbd_gpu_full_pipeline_probe.py "$bin" --rc long
& "$bin\SnippetArticulationCoupling_64.exe" --verify-all
& "$bin\SnippetArticulationCoupling_64.exe" --verify-all --no-force-avbd
& "$bin\SnippetDeformableSurfaceAVBD_64.exe" --headless --case=rotating-sphere --frames=240 --dispatcher-threads=4
```

Run `SnippetArticulationCoupling_64.exe` without `--verify-all` to open the interactive 6-bay multi-solver RC/MC/cloth coupling arena (keys `1`–`6` switch `GPU/CPU AVBD/TGS/PGS`, `F` toggles `eFORCE_AVBD_SOLVER`). The GPU probe builds a small client with the Visual Studio 2022 Community toolchain and validates rigid contacts, sleep/wake, Direct GPU API and fail-closed rollback. Look for `backend=cuda` in the cloth route record. For the exact scene flags, eligibility rules and transfer boundaries, see [architecture](docs/AVBD_ARCHITECTURE.md).

## Developer guide

- [Architecture and headless checks](docs/AVBD_ARCHITECTURE.md) covers the shared step and the CPU, hybrid and native GPU paths.
- [Roadmap](docs/ROADMAP.md) lists reproducible failures, planned GPU capabilities and promotion criteria.
- [Migration guide](docs/MIGRATION.md) covers the branch reset, SDK changes and legacy comparisons.
- [Parallel performance contract](docs/AVBD_PARALLEL_HARNESS.md) (中文) defines the workload, measurements and decision rules. Run `python -B -m unittest discover -s tools -p "test_*.py"` to test the tooling.
- [CPU solver](physx/source/lowleveldynamics/src/avbd/), [GPU solver](physx/source/gpusolver/src/PxgAvbdCudaSolverCore.cpp), [examples](physx/snippets/) and [regression tools](tools/) are the main entry points.

This repository retains the [PhysX SDK](physx/), [ovphysx](ovphysx/), [Omniverse extensions](omni/), [Blast](blast/) and [Flow](flow/) from upstream. The AVBD validation described here targets the PhysX C++ SDK. For a fork-specific [issue](https://github.com/VigorFox/PhysX_AVBD/issues), include the revision, build preset, solver, worker count, command and final gate record.

## License

See [LICENSE.md](LICENSE.md), component license files, [contributing guidelines](CONTRIBUTING.md) and [security policy](SECURITY.md).

<details>
<summary>Copyright & License</summary>

Copyright (c) 2008-2025 NVIDIA Corporation. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
 * Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.
 * Neither the name of NVIDIA CORPORATION nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

</details>
