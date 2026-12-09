# NVIDIA PhysX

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

Please also see license files in the root folder and in the respective subfolders.

## AVBD port (this fork)

This tree is NVIDIA PhysX SDK **5.9.0** (`110.1-omni-and-physx-5.9.0`) with an experimental
unified AVBD solver and a cross-platform Slang GPU backend.
See [`docs/AVBD_ARCHITECTURE.md`](docs/AVBD_ARCHITECTURE.md) for the solver architecture contract and headless probe usage.

Select the solver when creating a scene:

```cpp
sceneDesc.solverType = PxSolverType::eAVBD;
```

PGS and TGS remain the upstream defaults.

## Slang GPU Backend (Vulkan 1.2 & WebGPU)

All six PhysX GPU modules (`gpucommon`, `gpubroadphase`, `gpunarrowphase`, `gpuarticulation`,
`gpusolver`, `gpusimulationcontroller` — 487 compute entry points) plus the AVBD GPU kernels are
transpiled from Slang to **Vulkan 1.2 SPIR-V** (`VulkanCudaContext`, physical buffer pointers)
and **WebGPU WGSL** (`WebGpuCudaContext`, 32-bit mega-arena offsets) without requiring the NVIDIA
CUDA Toolkit or NVRTC at build or runtime:

- **Zero-CUDA native preset (`vc17win64-slang-gpu`)**: select backend at runtime via `PHYSX_GPU_BACKEND=vulkan` or `PHYSX_GPU_BACKEND=webgpu` (Dawn).
- **Emscripten WASM + Browser WebGPU**: builds 7 interactive WebGPU PhysX snippets (`SnippetHelloGRB`, `SnippetRBDirectGPUAPI`, `SnippetDirectGPUAPIArticulation`, `SnippetDeformableSurface`, `SnippetDeformableVolume`, `SnippetPBF`, `SnippetSDF`).

Key workflow scripts:

```powershell
# Fetch pinned toolchains (Slang, Dawn WebGPU, Emscripten)
python tools/fetch_slang.py
python tools/fetch_webgpu.py
python tools/fetch_emsdk.py

# Package SPIR-V and WGSL shader paks
python tools/build_pxg_spvpak.py --help
python tools/build_pxg_wgsl_pak.py --out physx/compiler/vc17win64-slang-gpu/out/bin/win.x86_64.vc143.md/checked/pxg_wgsl --jobs 12

# Run native Vulkan 1.2 / Dawn WebGPU E2E suites and build+verify the 7 browser WebGPU snippets
python tools/run_webgpu_gates.py --out <log-dir> --device 0
python tools/run_pxg_vulkan_e2e.py --device 0 --suites v1,v2,v3
python tools/run_pxg_webgpu_e2e.py --device 0 --suites v1,v2,v3
python tools/build_webgpu_snippets.py --verify --verify-frames 20
```

## Content

This repo contains:

| Directory | Description |
|---|---|
| [`ovphysx/`](ovphysx/) | ovphysx — C API with Python bindings for USD physics simulation with DLPack tensor interop (`pip install ovphysx`) |
| [`physx/`](physx/) | PhysX SDK — real-time physics simulation engine |
| [`omni/`](omni/) | Omniverse PhysX extensions for Kit-based applications |

### ovphysx

| Release | Compatibility |
|---|---|
| [0.4](https://github.com/NVIDIA-Omniverse/PhysX/tree/ovphysx-0.4.13) | PhysX SDK 5.9.0 |
| [0.3](https://github.com/NVIDIA-Omniverse/PhysX/tree/ovphysx-0.3.7) | PhysX SDK 5.9.0 |
| [0.2](https://github.com/NVIDIA-Omniverse/PhysX/tree/ovphysx-0.2.9) | PhysX SDK 5.8.0 |

### Omniverse PhysX Extensions and PhysX SDK

| Release | Compatibility |
|---|---|
| [110.1 and 5.9.0](https://github.com/NVIDIA-Omniverse/PhysX/tree/110.1-omni-and-physx-5.9.0) | [IsaacSim 6.0.0](https://github.com/isaac-sim/IsaacSim/tree/v6.0.0) |
| [110.0 and 5.8.0](https://github.com/NVIDIA-Omniverse/PhysX/tree/110.0-omni-and-physx-5.8.0) | [IsaacSim 6.0.0-dev2](https://github.com/isaac-sim/IsaacSim/tree/v6.0.0-dev2) |
| [109.0 and 5.7.0](https://github.com/NVIDIA-Omniverse/PhysX/tree/109.0-omni-and-physx-5.7.0) | [IsaacSim 6.0.0-dev](https://github.com/isaac-sim/IsaacSim/tree/v6.0.0-dev) |
| [107.3 and 5.6.1](https://github.com/NVIDIA-Omniverse/PhysX/tree/107.3-omni-and-physx-5.6.1) | [IsaacSim 5.1.0](https://github.com/isaac-sim/IsaacSim/tree/v5.1.0) |

Additional simulation libraries:

| Directory | Description |
|---|---|
| [`blast/`](blast/) | Blast SDK — destruction and fracture simulation |
| [`flow/`](flow/) | Flow SDK — fluid and fire simulation |

## Support

* Please use GitHub [Discussions](https://github.com/NVIDIA-Omniverse/PhysX/discussions/) for questions and comments.
* GitHub [Issues](https://github.com/NVIDIA-Omniverse/PhysX/issues) should only be used for bug reports or documentation issues.
* You can also ask questions in the NVIDIA Omniverse #physics [Discord Channel](https://discord.com/invite/XWQNJDNuaC).
