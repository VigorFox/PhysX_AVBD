#!/usr/bin/env python3
"""Build and run the GPU AVBD PBF particle fluid verification & benchmark probe."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="Binary directory containing PhysX and PhysXGpu")
    parser.add_argument("--config", choices=("release", "checked"), default="release",
                        help="Build configuration matching the SDK binaries")
    parser.add_argument("--bench", action="store_true",
                        help="Also run multi-scale 20k..200k AVBD vs TGS throughput benchmark")
    parser.add_argument("--bench-only", action="store_true",
                        help="Run only the multi-scale throughput benchmark")
    args = parser.parse_args()

    sdk = args.sdk.resolve()
    defines = ("PX_CHECKED=1",) if args.config == "checked" else ()
    libraries = [
        "PhysXExtensions_static_64.lib",
        "PhysXPvdSDK_static_64.lib",
        "PhysX_64.lib",
        "PhysXCommon_64.lib",
        "PhysXCooking_64.lib",
        "PhysXGpu_64.lib",
    ]

    with tempfile.TemporaryDirectory(prefix="avbd_gpu_pbf_") as directory:
        work = Path(directory)
        status = build_probe(work, sdk, ROOT / "tools/avbd_gpu_particle_fluid_probe.cpp",
                             defines=defines, libraries=libraries, config=args.config)
        if status:
            return status

        env = dict(os.environ, PATH=str(sdk) + os.pathsep + os.environ["PATH"])
        cmd = [str(work / "probe.exe")]
        if args.bench_only:
            cmd.append("--bench-only")
        elif args.bench:
            cmd.append("--bench")
        proc = subprocess.run(cmd, cwd=work, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              errors="replace", timeout=600)
        print(proc.stdout, end="")
        return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
