"""Verify Slang Vulkan/WebGPU AVBD runs with desc.cudaContextManager == NULL."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sdk",
        nargs="?",
        type=Path,
        default=ROOT / "physx/bin/win.x86_64.vc143.md/checked",
        help="PhysX Checked binary directory",
    )
    parser.add_argument("--backend", choices=("webgpu", "vulkan"), default="webgpu")
    parser.add_argument("--adapter", default="", help="Optional PHYSX_AVBD_GPU_ADAPTER filter")
    parser.add_argument("--expect-cpu-only", action="store_true", help="Run without PHYSX_AVBD_DEVICE_NO_CUDA=1")
    args = parser.parse_args()

    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory(prefix="avbd_no_cuda_") as tmp:
        work = Path(tmp)
        libs = [
            "PhysXExtensions_static_64.lib",
            "PhysXPvdSDK_static_64.lib",
            "PhysX_64.lib",
            "PhysXCommon_64.lib",
            "PhysXFoundation_64.lib",
        ]
        defines = []
        if not (sdk / "PhysXGpu_64.dll").is_file():
            defines.append("DISABLE_CUDA_PHYSX")
        if build_probe(work, sdk, ROOT / "tools/avbd_no_cuda_probe.cpp", defines=defines, libraries=libs):
            return 1

        env = dict(os.environ, PATH=str(sdk) + os.pathsep + os.environ["PATH"])
        env["PHYSX_AVBD_SLANG"] = args.backend
        env["PHYSX_AVBD_CUDA_STATS"] = "1"
        if args.expect_cpu_only:
            env.pop("PHYSX_AVBD_DEVICE_NO_CUDA", None)
        else:
            env["PHYSX_AVBD_DEVICE_NO_CUDA"] = "1"
        if args.adapter:
            env["PHYSX_AVBD_GPU_ADAPTER"] = args.adapter

        proc = subprocess.run(
            [str(work / "probe.exe")],
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            errors="replace",
            timeout=120,
        )
        print(proc.stdout, end="")
        if proc.returncode:
            return proc.returncode
        has_stats = "[AVBD_CUDA_PREDICTION]" in proc.stdout
        if args.expect_cpu_only:
            if has_stats:
                print("ERROR: Expected CPU fallback when PHYSX_AVBD_DEVICE_NO_CUDA is unset")
                return 1
            print("NO_CUDA_GUARD PASS (CPU fallback preserved cleanly)")
            return 0
        m = re.search(r"backend=(\S+).*?wgpuDispatches=(\d+)", proc.stdout)
        if not m or m.group(1) != args.backend:
            print(f"ERROR: Expected backend={args.backend} stats line")
            return 1
        if args.backend == "webgpu" and int(m.group(2)) == 0:
            print("ERROR: Expected non-zero wgpuDispatches")
            return 1
        print(f"RESULT PASS (backend={args.backend} cudaManager=NULL)")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
