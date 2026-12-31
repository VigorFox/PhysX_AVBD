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
    parser.add_argument("--rc", choices=("suite", "lift", "long"),
                        help="Run strict reduced-coordinate checks, or only the 120/600-frame lift")
    parser.add_argument("--iterations", type=int, help="Position iteration request for --rc lift/long (default 32)")
    args = parser.parse_args()
    if args.rc and args.profile:
        parser.error("RC checks do not run benchmarks")
    if args.iterations is not None and (args.rc not in ("lift", "long") or not 1 <= args.iterations <= 128):
        parser.error("Use --iterations 1..128 with --rc lift or --rc long")

    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory(prefix="avbd_gpu_full_probe_") as directory:
        work = Path(directory)
        libraries = [
            "PhysXExtensions_static_64.lib",
            "PhysXPvdSDK_static_64.lib",
            "PhysX_64.lib",
            "PhysXCommon_64.lib",
        ]
        source = "avbd_gpu_articulation_probe.cpp" if args.rc else "avbd_gpu_full_pipeline_probe.cpp"
        status = build_probe(work, sdk, ROOT / "tools" / source, defines=("PX_CHECKED=1",), libraries=libraries)
        if status:
            return status

        env = dict(os.environ, PATH=str(sdk) + os.pathsep + os.environ["PATH"])
        cmd = [str(work / "probe.exe")]
        if args.rc in ("lift", "long"):
            cmd.extend(["--case", "arti_scissor_" + args.rc])
            if args.iterations is not None:
                cmd.extend(["--iterations", str(args.iterations)])
        elif args.no_bench and not args.rc:
            cmd.append("--no-bench")
        if args.profile:
            cmd.append("--profile")
        proc = subprocess.run(cmd, cwd=work, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace", timeout=300)
        print(proc.stdout, end="")
        if proc.returncode:
            return proc.returncode

        if args.rc:
            count = 13 if args.rc == "suite" else 2
            lines = proc.stdout.splitlines()
            tests = [line for line in lines if line.startswith("[GPU_ARTI] ")]
            if len(tests) != count or any("pass=1" not in line.split() for line in tests):
                return 1
            return 0 if f"[GPU_ARTI_SUMMARY] passed={count} total={count}" in lines else 1

        tests = [line for line in proc.stdout.splitlines() if line.startswith("[GPU_FULL_TEST]")]
        if len(tests) != 11 or any("pass=1" not in line for line in tests):
            print("Contract test verification failed:", tests)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
