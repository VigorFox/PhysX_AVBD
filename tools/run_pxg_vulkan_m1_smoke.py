"""Gate M1 runner: VulkanCudaContext + Slang SPIR-V + zero-CUDA PhysXGpu verification."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk",
        type=Path,
        default=ROOT / "physx/compiler/vc17win64-slang-gpu/out/bin/win.x86_64.vc143.md/checked",
        help="PhysXGpu binary directory",
    )
    parser.add_argument("--device", default="0", help="PXG_VULKAN_DEVICE index or substring")
    parser.add_argument("--no-validation", action="store_true", help="Disable VK_LAYER_KHRONOS_validation")
    args = parser.parse_args()

    sdk = args.sdk.resolve()
    spvpak = sdk / "pxg_kernels.spvpak"
    with tempfile.TemporaryDirectory(prefix="pxg_vk_m1_") as tmp:
        work = Path(tmp)
        libs = [
            "PhysXExtensions_static_64.lib",
            "PhysXPvdSDK_static_64.lib",
            "PhysX_64.lib",
            "PhysXCommon_64.lib",
            "PhysXFoundation_64.lib",
        ]
        if build_probe(work, sdk, ROOT / "tools/pxg_vulkan_m1_smoke.cpp", libraries=libs):
            return 1

        env = dict(os.environ)
        env["PATH"] = str(sdk) + os.pathsep + env.get("PATH", "")
        env["PHYSX_GPU_BACKEND"] = "vulkan"
        env["PXG_VULKAN_DEVICE"] = str(args.device)
        if not args.no_validation:
            env["PHYSX_VK_VALIDATION"] = "1"
            env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"

        proc = subprocess.run(
            [str(work / "probe.exe"), str(spvpak)],
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            errors="replace",
            timeout=120,
        )
        print(proc.stdout, end="")
        print(f"[M1_RUNNER] probe returncode={proc.returncode}")
        if proc.returncode != 0:
            return proc.returncode
        if any(err in proc.stdout for err in ("PXG_VK_ERR", "Error code ", "abort :")):
            print("ERROR: PhysX GPU error/abort detected in output!")
            return 1
        if not args.no_validation and ("VUID-" in proc.stdout or "Validation Error:" in proc.stdout):
            print("ERROR: Vulkan validation error detected in output!")
            return 1
        return 0 if "GATE_M1 PASS" in proc.stdout else 1


if __name__ == "__main__":
    raise SystemExit(main())
