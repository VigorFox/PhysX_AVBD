"""Gate W-M1 runner: WebGpuCudaContext mega-arena memory with zero CUDA."""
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
    parser.add_argument("--device", default="0", help="PXG_WEBGPU_DEVICE adapter index")
    parser.add_argument("--pak-dir", type=Path, default=None,
                        help="WGSL pak directory (built with tools/build_pxg_wgsl_pak.py)")
    args = parser.parse_args()

    sdk = args.sdk.resolve()
    pak_dir = args.pak_dir
    if pak_dir is None:
        pak_dir = ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin" / "win.x86_64.vc143.md" / "checked" / "pxg_wgsl"
    pak_dir = pak_dir.resolve()
    if not (pak_dir / "gpucommon_MemCopyBalanced.wgsl").exists():
        print(f"missing WGSL pak in {pak_dir}; run tools/build_pxg_wgsl_pak.py --out {pak_dir}")
        return 2
    with tempfile.TemporaryDirectory(prefix="pxg_wgpu_m1_") as tmp:
        work = Path(tmp)
        libs = [
            "PhysXExtensions_static_64.lib",
            "PhysXPvdSDK_static_64.lib",
            "PhysX_64.lib",
            "PhysXCommon_64.lib",
            "PhysXFoundation_64.lib",
        ]
        if build_probe(work, sdk, ROOT / "tools/pxg_webgpu_m1_smoke.cpp", libraries=libs):
            return 1

        env = dict(os.environ)
        env["PATH"] = str(sdk) + os.pathsep + env.get("PATH", "")
        wgpu_bin = ROOT / "physx" / "buildtools" / "webgpu" / "bin"
        wgpu_lib = ROOT / "physx" / "buildtools" / "webgpu" / "lib"
        for extra in (wgpu_bin, wgpu_lib):
            if extra.exists():
                env["PATH"] = str(extra) + os.pathsep + env["PATH"]
        env["PHYSX_GPU_BACKEND"] = "webgpu"
        env["PXG_WEBGPU_DEVICE"] = str(args.device)
        env["PXG_WGSL_PAK_DIR"] = str(pak_dir)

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
        print(f"[W_M1_RUNNER] probe returncode={proc.returncode}")
        if proc.returncode != 0:
            return proc.returncode
        return 0 if "GATE_W_M1 PASS" in proc.stdout else 1


if __name__ == "__main__":
    raise SystemExit(main())
