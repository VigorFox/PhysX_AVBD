"""Build and run the Full-Pipeline GPU AVBD contract tests and scale benchmarks."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from run_avbd_ogc_certificate_probe import ROOT, build_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path, help="Checked binary directory containing PhysX and PhysXGpu")
    parser.add_argument("--no-bench", action="store_true", help="Run contract tests only")
    parser.add_argument("--profile", action="store_true", help="Collect per-zone profiler breakdown on benchmarks")
    args = parser.parse_args()

    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory(prefix="avbd_gpu_full_probe_") as directory:
        work = Path(directory)
        libraries = [
            "PhysXExtensions_static_64.lib",
            "PhysXPvdSDK_static_64.lib",
            "PhysX_64.lib",
            "PhysXCommon_64.lib",
        ]
        status = build_probe(work, sdk, ROOT / "tools/avbd_gpu_full_pipeline_probe.cpp", defines=("PX_CHECKED=1",), libraries=libraries)
        if status:
            return status

        env = dict(os.environ, PATH=str(sdk) + os.pathsep + os.environ["PATH"])
        cmd = [str(work / "probe.exe")]
        if args.no_bench:
            cmd.append("--no-bench")
        if args.profile:
            cmd.append("--profile")
        proc = subprocess.run(cmd, cwd=work, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace", timeout=300)
        print(proc.stdout, end="")
        if proc.returncode:
            return proc.returncode

        tests = [line for line in proc.stdout.splitlines() if line.startswith("[GPU_FULL_TEST]")]
        if len(tests) != 11 or any("pass=1" not in line for line in tests):
            print("Contract test verification failed:", tests)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
