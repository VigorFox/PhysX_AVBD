#!/usr/bin/env python3
"""One-shot macOS Slang -> Metal 3 UMA build & verification harness.

Steps:
  1. Verifies macOS + Xcode Metal tools (`xcrun -sdk macosx metal/metallib`).
  2. Auto-fetches pinned Slang (`slangc`) for macOS if missing.
  3. Configures & builds PhysX + libPhysXGpu_64.dylib + pxg_kernels.metalpak
     (with precompiled .metallib blobs via xcrun metal/metallib).
  4. Audits exported C symbols in libPhysXGpu_64.dylib via `nm -gU`.
  5. Compiles & runs:
       - tools/avbd_metal_uma_probe.cpp (UMA zero-copy + AVBD rigid/cloth/PBF)
       - tools/avbd_gpu_particle_fluid_probe.cpp (full 9-case GPU AVBD PBF suite)
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd, cwd=ROOT, env=None, check=True):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, cwd=str(cwd), env=env, check=check)


def find_built_file(search_root: Path, names):
    for name in names:
        hits = sorted(search_root.rglob(name))
        if hits:
            return hits[0]
    return None


def compile_and_run_probe(sdk_dir: Path, source: Path, config: str, extra_args=(), env_extra=None):
    lib_candidates = [
        ("PhysXExtensions", ["libPhysXExtensions_static_64.a", "libPhysXExtensions_static.a"]),
        ("PhysX",           ["libPhysX_static_64.a", "libPhysX_static.a", "libPhysX_64.dylib"]),
        ("PhysXPvdSDK",     ["libPhysXPvdSDK_static_64.a", "libPhysXPvdSDK_static.a"]),
        ("PhysXCooking",    ["libPhysXCooking_static_64.a", "libPhysXCooking_static.a", "libPhysXCooking_64.dylib"]),
        ("PhysXCommon",     ["libPhysXCommon_static_64.a", "libPhysXCommon_static.a", "libPhysXCommon_64.dylib"]),
        ("PhysXFoundation", ["libPhysXFoundation_static_64.a", "libPhysXFoundation_static.a", "libPhysXFoundation_64.dylib"]),
    ]
    resolved_libs = []
    for label, names in lib_candidates:
        hit = find_built_file(sdk_dir, names)
        if not hit:
            raise FileNotFoundError(f"Could not find {label} ({names}) under {sdk_dir}")
        resolved_libs.append(str(hit))

    gpu_dylib = find_built_file(sdk_dir, ["libPhysXGpu_64.dylib", "libPhysXGpu.dylib"])
    if not gpu_dylib:
        raise FileNotFoundError(f"Could not find libPhysXGpu_64.dylib under {sdk_dir}")
    gpu_dir = gpu_dylib.parent
    metalpak = gpu_dir / "pxg_kernels.metalpak"
    if not metalpak.is_file():
        alt = find_built_file(sdk_dir.parent, ["pxg_kernels.metalpak"])
        if alt:
            metalpak = alt

    with tempfile.TemporaryDirectory(prefix="physx_mac_metal_") as tmp:
        exe = Path(tmp) / source.stem
        defines = [
            "-DNDEBUG",
            "-DPX_PHYSX_STATIC_LIB",
            "-DPX_PHYSX_GPU_SLANG=1",
            "-DPX_PHYSX_NO_CUDA=1",
            "-DPX_PHYSX_METAL=1",
        ]
        if config == "checked":
            defines.append("-DPX_CHECKED=1")

        cxx_cmd = [
            "clang++",
            "-std=c++14",
            "-O2",
            "-fno-rtti",
            "-fno-exceptions",
            *defines,
            f"-I{ROOT / 'physx' / 'include'}",
            f"-I{ROOT / 'physx' / 'source' / 'foundation' / 'include'}",
            str(source),
            *resolved_libs,
            f"-Wl,-rpath,{gpu_dir}",
            "-lpthread",
            "-ldl",
            "-lm",
            "-o",
            str(exe),
        ]
        run(cxx_cmd)

        env = dict(os.environ)
        env["DYLD_LIBRARY_PATH"] = f"{gpu_dir}:{env.get('DYLD_LIBRARY_PATH', '')}".rstrip(":")
        if metalpak.is_file():
            env["PXG_METAL_PAK"] = str(metalpak)
        env.setdefault("PHYSX_METAL_PROFILE", "1")
        if env_extra:
            env.update(env_extra)

        t0 = time.time()
        proc = subprocess.run([str(exe), *extra_args], cwd=str(tmp), env=env)
        dt = time.time() - t0
        print(f"[verify_mac_metal] {source.name} exit={proc.returncode} ({dt:.2f}s)", flush=True)
        return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=("release", "checked"), default="release",
                        help="CMake build configuration (default: release)")
    parser.add_argument("--build-dir", type=Path,
                        default=ROOT / "physx" / "compiler" / "mac-aarch64-slang-metal",
                        help="CMake build directory")
    parser.add_argument("--jobs", type=int, default=max(4, os.cpu_count() or 4),
                        help="Parallel build jobs")
    parser.add_argument("--skip-build", action="store_true",
                        help="Skip CMake configure/build and run probes against existing build")
    parser.add_argument("--skip-pbf", action="store_true",
                        help="Only run avbd_metal_uma_probe (skip full 9-case PBF probe)")
    parser.add_argument("--pbf-bench", action="store_true",
                        help="Also run multi-scale PBF throughput benchmark on Metal")
    parser.add_argument("--msl-only", action="store_true",
                        help="Build pxg_kernels.metalpak with MSL text (skip xcrun metal/metallib precompile)")
    args = parser.parse_args()

    if platform.system() != "Darwin":
        print(f"ERROR: tools/verify_mac_metal.py must be run on macOS (detected {platform.system()}).",
              file=sys.stderr)
        return 2

    print(f"[verify_mac_metal] host={platform.platform()} arch={platform.machine()} config={args.config}")

    # 1. Check Xcode Metal toolchain availability (with /Applications/Xcode.app fallback)
    metal_probe = None
    metal_dev_dir = None
    for cand_dev in (None, "/Applications/Xcode.app/Contents/Developer", "/Applications/Xcode-beta.app/Contents/Developer"):
        if cand_dev and not Path(cand_dev).is_dir():
            continue
        env_p = dict(os.environ)
        if cand_dev:
            env_p["DEVELOPER_DIR"] = cand_dev
        p = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"],
                           capture_output=True, text=True, env=env_p)
        if p.returncode == 0:
            metal_probe = p
            metal_dev_dir = cand_dev
            break
    if metal_probe is not None:
        first_line = (metal_probe.stdout or metal_probe.stderr).strip().splitlines()[0]
        via = f" (via DEVELOPER_DIR={metal_dev_dir})" if metal_dev_dir else ""
        print(f"[verify_mac_metal] Metal compiler: {first_line}{via}")
    else:
        print("[verify_mac_metal] WARN: xcrun metal not found; pxg_kernels.metalpak will use runtime MSL compile")

    # 2. Fetch macOS Slang compiler if missing
    slangc = ROOT / "physx" / "buildtools" / "slang" / "bin" / "slangc"
    if not slangc.is_file() and not shutil.which("slangc"):
        print("[verify_mac_metal] Fetching macOS Slang toolchain...")
        run([sys.executable, str(ROOT / "tools" / "fetch_slang.py")])

    build_dir = args.build_dir.resolve()
    out_dir = build_dir / "out"
    cmake_build_type = "Release" if args.config == "release" else "Checked"

    # 3. Configure & build PhysX + PhysXGpu + pxg_kernels.metalpak
    if not args.skip_build:
        env_build = dict(os.environ)
        if args.msl_only:
            env_build["PXG_METALPAK_NO_METALLIB"] = "1"

        cfg_cmd = [
            "cmake",
            "-S", str(ROOT / "physx"),
            "-B", str(build_dir),
            "-DPHYSX_PRESET=mac-aarch64-slang-metal",
            f"-DCMAKE_BUILD_TYPE={cmake_build_type}",
            f"-DPX_OUTPUT_LIB_DIR={out_dir}",
            f"-DPX_OUTPUT_BIN_DIR={out_dir}",
            f"-DPX_OUTPUT_DLL_DIR={out_dir}",
        ]
        if shutil.which("ninja"):
            cfg_cmd.extend(["-G", "Ninja"])
        run(cfg_cmd, env=env_build)

        targets = [
            "PhysXFoundation",
            "PhysXCommon",
            "PhysXCooking",
            "PhysXPvdSDK",
            "PhysX",
            "PhysXExtensions",
            "PhysXGpu",
        ]
        build_cmd = [
            "cmake",
            "--build", str(build_dir),
            "--target", *targets,
            "--parallel", str(args.jobs),
        ]
        run(build_cmd, env=env_build)

    # 4. Verify exported C entry points in libPhysXGpu_64.dylib
    gpu_dylib = find_built_file(out_dir, ["libPhysXGpu_64.dylib", "libPhysXGpu.dylib"])
    if not gpu_dylib:
        print(f"ERROR: libPhysXGpu_64.dylib not found under {out_dir}", file=sys.stderr)
        return 1
    nm = subprocess.run(["nm", "-gU", str(gpu_dylib)], capture_output=True, text=True, check=True)
    required_syms = ["_PxCreatePhysXGpu", "_PxCreateCudaContextManager", "_PxSetPhysXGpuFoundationInstance"]
    missing = [s for s in required_syms if s not in nm.stdout]
    if missing:
        print(f"ERROR: Missing exported C symbols in {gpu_dylib}: {missing}", file=sys.stderr)
        return 1
    print(f"[verify_mac_metal] Verified dylib exports: {gpu_dylib} ({gpu_dylib.stat().st_size / (1024*1024):.2f} MB)")

    metalpak = gpu_dylib.parent / "pxg_kernels.metalpak"
    if not metalpak.is_file():
        print(f"ERROR: pxg_kernels.metalpak missing next to {gpu_dylib}", file=sys.stderr)
        return 1
    print(f"[verify_mac_metal] Verified shader bundle: {metalpak} ({metalpak.stat().st_size / (1024*1024):.2f} MB)")

    # 5. Run UMA zero-copy + AVBD rigid/cloth/PBF smoke probe
    rc_uma = compile_and_run_probe(out_dir, ROOT / "tools" / "avbd_metal_uma_probe.cpp", args.config)
    if rc_uma != 0:
        return rc_uma

    # 6. Run full 9-case GPU AVBD PBF fluid probe (rigid/cloth/soft/RC coupling)
    if not args.skip_pbf:
        extra = ["--bench"] if args.pbf_bench else []
        rc_pbf = compile_and_run_probe(out_dir, ROOT / "tools" / "avbd_gpu_particle_fluid_probe.cpp",
                                       args.config, extra_args=extra)
        if rc_pbf != 0:
            return rc_pbf

    print("[verify_mac_metal] ALL METAL 3 UMA VERIFICATION GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
