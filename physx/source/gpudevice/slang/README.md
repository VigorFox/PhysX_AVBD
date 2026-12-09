# Shared Slang GPU Device Foundation

Single source of truth for the portable GPU device runtime, cross-module math, and host-mirrored descriptor types. All PhysX GPU modules (`gpucommon`, `gpubroadphase`, `gpunarrowphase`, `gpuarticulation`, `gpusolver`, `gpusimulationcontroller`) compile from Slang against this layer.

## Contents

| File | Purpose |
|---|---|
| `pxg_runtime.slang` | Core vector/quaternion/matrix/transform mirrors (`PxgVec3`, `PxgVec4`, `PxgQuat`, `PxgMat33`, `PxgTransform`), warp primitives, reductions, scans, bit helpers, atomics |
| `pxg_shared_math.slang` | `PxgBounds3`, spatial grid/hash helpers, `pxgMaxIndex` / `pxgMinIndex`, warp vector min/max/shuffle helpers |
| `pxg_shared_types.slang` | Shared host-mirrored descriptor structs (`PxgMeshScale`, `PxgShape`, `PxgContactManagerInput`, `PxsContactManagerOutput`, `PxContactPatch`, `PxContact`, `PxsCachedTransform`) |
| `pxg_shared_common.slang` | Compile gate entry point (`pxgSharedMathProbe`) validating both SPIR-V and WGSL compilation of the foundation layer |

## Multi-Backend Architecture

The Slang compute sources compile cleanly across both GPU runtime targets:

1. **Vulkan 1.2 (`SPIR-V 1.5`)**: Uses physical storage buffers (`uint64_t` / raw device pointers) packaged into `pxg_kernels.spvpak` by `tools/build_pxg_spvpak.py` and executed by `VulkanCudaContext` (`PHYSX_GPU_BACKEND=vulkan`).
2. **WebGPU (`WGSL`, `#define PXG_WGSL 1`)**: Uses a single mega-arena storage buffer with 32-bit byte offsets packaged by `tools/build_pxg_wgsl_pak.py` and executed via Dawn (`WebGpuCudaContext`, `PHYSX_GPU_BACKEND=webgpu`) or Emscripten WASM + Browser WebGPU (`487` compute entry points across all 6 PhysX GPU modules).

## CUDA-to-Slang Intrinsic Mapping

| CUDA | Slang |
|---|---|
| `__shfl_sync(m, v, l)` | `WaveShuffle(v, l)` |
| `__shfl_up_sync(m, v, d)` | `WaveShuffle(v, (lane - d) & 31)` |
| `__shfl_xor_sync(m, v, k)` | `WaveShuffle(v, lane ^ k)` |
| `__ballot_sync` | `WaveActiveBallot(pred).x` |
| `__any_sync` / `__all_sync` | `WaveActiveAnyTrue` / `WaveActiveAllTrue` |
| `__popc` / `__ffs` / `__clz` | `countbits` / `firstbitlow + 1` / `31 - firstbithigh` |
| `__syncthreads` | `GroupMemoryBarrierWithGroupSync` |
| `atomicAdd` / `atomicOr` / `atomicMax` | `InterlockedAdd` / `InterlockedOr` / `InterlockedMax` |

## Slang Portability Constraints

- Kernel pointer parameters must be `T*` (never `const T*`) and device-pointer casts must be C-style casts (no `reinterpret_cast`).
- Use explicit `SV_DispatchThreadID` / `SV_GroupID` / `SV_GroupThreadID` plus explicit grid/block dimension parameters rather than CUDA `gridDim` / `blockDim` / `threadIdx` / `blockIdx`.
- Declare `groupshared` arrays at file scope.
- Never emulate `__syncwarp()` inside divergent control flow with `GroupMemoryBarrier()`: restructure using `WaveShuffle`, per-lane reads, or hoist convergent `GroupMemoryBarrierWithGroupSync()` out of divergent branches so WGSL barrier-uniformity checks pass (`0` multi-warp uniform-control-flow violations).
- Mirror `bool` struct fields as `uint8_t` (Slang `bool` is 4 bytes), store pointer fields inside `groupshared` structs as `uint64_t` (or 32-bit arena offsets under `PXG_WGSL`), and use explicit `PXG_*_BYTES` constants when struct alignment padding differs from Slang `sizeof`.
- Pass fixed arrays and `groupshared` scratch structs by pointer (`T*`) when mutated across lanes.
- Avoid lane-conditional branches around `WaveShuffle`: evaluate uniformly across active lanes and gate side effects afterwards.

## Verification

```powershell
# Compile-check all 487 WGSL entries and SPIR-V TUs
python tools/validate_pxg_wgsl.py --jobs 8
python tools/validate_pxg_wgsl.py --spirv --jobs 8

# Build pxg_wgsl pak and validate Dawn Tint + WGSL barrier uniformity
python tools/build_pxg_wgsl_pak.py --out physx/compiler/vc17win64-slang-gpu/out/bin/win.x86_64.vc143.md/checked/pxg_wgsl --jobs 12
python tools/validate_pxg_dawn_wgsl.py
python tools/check_wgsl_barrier_uniformity.py --pak-dir physx/compiler/vc17win64-slang-gpu/out/bin/win.x86_64.vc143.md/checked/pxg_wgsl --multi-warp-only --fail-on-flagged
```
