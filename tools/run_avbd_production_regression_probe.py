#!/usr/bin/env python3
"""Build and run the consolidated CPU + GPU AVBD production regression suite."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="Binary directory containing PhysX and PhysXGpu")
    parser.add_argument("--config", choices=("release", "checked"), default="checked",
                        help="Build configuration matching the SDK binaries")
    parser.add_argument("--no-bench", action="store_true", help="Skip the mixed-scene GPU throughput gate")
    args = parser.parse_args()

    sdk = args.sdk.resolve()
    defines = ("PX_CHECKED=1",) if args.config == "checked" else ()
    libraries = [
        "PhysXExtensions_static_64.lib",
        "PhysXPvdSDK_static_64.lib",
        "PhysX_64.lib",
        "PhysXCommon_64.lib",
        "PhysXCooking_64.lib",
    ]
    if (sdk / "PhysXGpu_64.lib").is_file():
        libraries.append("PhysXGpu_64.lib")

    with tempfile.TemporaryDirectory(prefix="avbd_prod_reg_") as directory:
        work = Path(directory)
        status = build_probe(work, sdk, ROOT / "tools/avbd_production_regression_probe.cpp",
                             defines=defines, libraries=libraries, config=args.config)
        if status:
            return status

        env = dict(os.environ, PATH=str(sdk) + os.pathsep + os.environ["PATH"])
        cmd = [str(work / "probe.exe")]
        if args.no_bench or args.config == "checked":
            cmd.append("--no-bench")
        proc = subprocess.run(cmd, cwd=work, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              errors="replace", timeout=300)
        print(proc.stdout, end="")
        if proc.returncode:
            return proc.returncode

        expected = 10 if (args.no_bench or args.config == "checked") else 11
        lines = proc.stdout.splitlines()
        tests = [line for line in lines if line.startswith("[AVBD_PROD_REG] ")]
        if len(tests) != expected or any("pass=1" not in line.split() for line in tests):
            print("Regression verification failed:", tests)
            return 1
        summary = f"[AVBD_PROD_REG_SUMMARY] passed={expected} total={expected}"
        if summary not in lines:
            print("Missing expected summary line:", summary)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
