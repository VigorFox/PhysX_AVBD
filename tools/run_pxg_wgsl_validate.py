"""Gate W0 runner: validate emitted WGSL entries through wgpu-native.

    python tools/run_pxg_wgsl_validate.py [--pak-dir DIR] [--device N] [entry ...]

`slangc -target wgsl` exits 0 for kernels it lowers to `ptr<, T>`, which is not
valid WGSL, so this drives the real `wgpuDeviceCreateShaderModule` +
`wgpuDeviceCreateComputePipeline` path for every entry.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sdk",
        type=Path,
        default=ROOT / "physx/compiler/vc17win64-slang-gpu/out/bin/win.x86_64.vc143.md/checked",
    )
    ap.add_argument("--pak-dir", type=Path, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--module", action="append", default=None,
                    help="Restrict to entries of this module (default: all in the pak)")
    ap.add_argument("entries", nargs="*")
    args = ap.parse_args()

    sdk = args.sdk.resolve()
    pak_dir = args.pak_dir or (sdk / "pxg_wgsl")
    pak_dir = pak_dir.resolve()
    if not pak_dir.is_dir():
        print(f"missing WGSL pak dir {pak_dir}; run tools/build_pxg_wgsl_pak.py")
        return 2

    entries = list(args.entries)
    if not entries:
        for wgsl in sorted(pak_dir.glob("*.wgsl")):
            stem = wgsl.stem
            if "_" not in stem:
                continue
            module, entry = stem.split("_", 1)
            if args.module and module not in args.module:
                continue
            entries.append(entry)
    if not entries:
        print(f"no entries found in {pak_dir}")
        return 2

    with tempfile.TemporaryDirectory(prefix="pxg_wgsl_val_") as tmp:
        work = Path(tmp)
        libs = [
            "PhysXExtensions_static_64.lib",
            "PhysXPvdSDK_static_64.lib",
            "PhysX_64.lib",
            "PhysXCommon_64.lib",
            "PhysXFoundation_64.lib",
        ]
        if build_probe(work, sdk, ROOT / "tools/pxg_wgsl_validate.cpp", libraries=libs):
            return 1
        exe = work / "probe.exe"
        if not exe.exists():
            print(f"missing {exe}")
            return 1

        env = dict(os.environ)
        env["PATH"] = str(sdk) + os.pathsep + env.get("PATH", "")
        for extra in (ROOT / "physx/buildtools/webgpu/bin", ROOT / "physx/buildtools/webgpu/lib"):
            if extra.exists():
                env["PATH"] = str(extra) + os.pathsep + env["PATH"]
        env["PHYSX_GPU_BACKEND"] = "webgpu"
        env["PXG_WEBGPU_DEVICE"] = str(args.device)

        proc = subprocess.run(
            [str(exe), str(pak_dir), *entries],
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            errors="replace",
            timeout=600,
        )
        print(proc.stdout, end="")
        return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
