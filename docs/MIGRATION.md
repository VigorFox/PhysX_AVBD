# Migrating from the previous main branch

The current `main` starts with a single root commit. It contains the PhysX 5.9.0 source tree, the integrated AVBD implementation, selected tests and developer tools. The earlier implementation remains accessible via the [legacy branch](https://github.com/VigorFox/PhysX_AVBD/tree/legacy/avbd-20260826) and [archive tag](https://github.com/VigorFox/PhysX_AVBD/tree/avbd-legacy-20260826). Both point to [c463cb0](https://github.com/VigorFox/PhysX_AVBD/commit/c463cb0f260cde05b69f8be8b37a42ff82782eb2).

## Keep existing work intact

Save any local changes in your existing checkout. Clone the new source into a sibling directory. A normal pull from an old main checkout cannot fast-forward across the history boundary.

```powershell
git lfs install
git clone --single-branch --branch main https://github.com/VigorFox/PhysX_AVBD.git PhysX_AVBD_current
cd PhysX_AVBD_current
git log -1 --oneline
```

Follow the [build instructions](../README.md#build-on-windows) in a clean directory. Rebuild applications, plugins, generated project files and every binary linked against PhysX. Keep the headers, libraries and DLLs from each build together. Port local changes by feature and retest each one. Merging the two roots would bring the old development history back into the new branch.

Both trees are based on [PhysX 5.9.0](https://github.com/NVIDIA-Omniverse/PhysX/commit/517a0073715120e114ee055b63b26c95e00d9039). Their fork-specific APIs and binary layouts differ.

## Porting checklist

| Previous integration | Current integration |
| --- | --- |
| AVBD scene selection | Keep `sceneDesc.solverType = PxSolverType::eAVBD`. A CPU scene needs a dispatcher and filter shader as usual. |
| `PxSceneDesc::avbdIterations`, `avbdJointIterationOverride`, `avbdEnableEarlyStop` | Remove these assignments. The fields were removed. The Particle3 and native CUDA workloads use a shared four-round primal/dual budget. Velocity contact has its own bounded convergence test. |
| `PxAvbdCpuIsa.h`, `PxAvbdKinematicShell.h` and custom statistics | Remove direct dependencies on the deleted headers. Review each statistics field against the current [public headers](../physx/include/). Treat any missing behavior as a porting gap. |
| CPU volume factory with a backend enum | Use `PxPhysics::createDeformableVolume()` on a CPU build with `PX_SUPPORT_CPU_DEFORMABLE` enabled. Check the return value. Use `eNEO_HOOKEAN` with nonnegative elasticity damping for the current Particle3 volume compiler. The SDK material default is corotational. |
| Volume host accessors ending in `BufferH` | The legacy host accessors and host target setter are gone. Follow the [CPU volume example](../physx/snippets/snippetdeformablevolumeavbd/) for this actor type. Its CPU storage uses the common buffer accessors. Respect the simulate/fetch boundary and mark edited data dirty. CUDA device buffers require device-aware access. |
| CPU cloth | Use `createDeformableSurface(PxDeformableSurfaceBackend::eCPU_AVBD)`. Use zero elasticity and bending damping with the general Particle3 row compiler. Check capability before adding attachments or contacts. |
| FEM + AVBD snippet options | The deformable demos default to `--particle3`. The CPU comparison model is `--rigid6`. The legacy `--fem` option is rejected. Standard PhysX deformable APIs have their own requirements. |
| Standalone AVBD or private instrumentation | Integrate through the SDK scene. Use the [headless runners](../tools/) for repeatable checks. Private experiments, traces, intermediate sources and generated binaries are excluded from this branch. |

## Validate the port

1. Run the CPU gated checks for HelloWorld, Joint and ArticulationRC. Run the corresponding PGS and TGS controls with the same build.
2. Select the workload you actually use. Verify the route, solver, completed frames, error count and physical gate. An expected rejection checks error handling only.
3. For GPU scenes, review [full-pipeline GPU execution](AVBD_ARCHITECTURE.md#full-pipeline-gpu-execution). Native CUDA AVBD requires `PxBroadPhaseType::eGPU`, `PxSceneFlag::eENABLE_GPU_DYNAMICS`, and a valid `PxCudaContextManager`; supplying a CUDA context without GPU dynamics leaves host CPU orchestration in place.
4. Review [open issues](ROADMAP.md) before relying on deformable cases or GPU feature parity. For performance comparisons, record fresh executable and library identities. Keep previous results tied to the build that produced them.
