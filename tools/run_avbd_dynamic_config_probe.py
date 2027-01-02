#!/usr/bin/env python3
"""Build and run the AVBD dynamic config & multi-scene isolation probe."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="Binary directory containing PhysX and PhysXGpu")
    parser.add_argument("--config", choices=("release", "checked"), default="release")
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

    with tempfile.TemporaryDirectory(prefix="avbd_dynamic_cfg_") as directory:
        work = Path(directory)
        status = build_probe(work, sdk, ROOT / "tools/avbd_dynamic_config_probe.cpp",
                             defines=defines, libraries=libraries, config=args.config)
        if status:
            return status

        env = dict(os.environ, PATH=str(sdk) + os.pathsep + os.environ["PATH"])
        proc = subprocess.run([str(work / "probe.exe")], cwd=work, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              errors="replace", timeout=300)
        print(proc.stdout, end="")
        return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
