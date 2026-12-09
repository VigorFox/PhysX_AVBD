"""Build and run Milestone M2 dual-GPU WebGPU End-to-End PhysX GPU verification."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
DEFAULT_BIN = ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin" / "win.x86_64.vc143.md" / "checked"
DEFAULT_EXE = ROOT / "tools" / "pxg_vulkan_e2e.exe"

FORBIDDEN_MARKERS = (
    "PXG_WGPU_ERR",
    "Validation Error",
    "Error code ",
    "abort :",
    "[PX_ERR",
    "wgpu error",
    "panicked",
)


def build_e2e(bin_dir: Path, exe_path: Path) -> int:
    src = ROOT / "tools" / "pxg_vulkan_e2e.cpp"
    libs = [
        "PhysXExtensions_static_64.lib",
        "PhysXPvdSDK_static_64.lib",
        "PhysXCooking_64.lib",
        "PhysX_64.lib",
        "PhysXCommon_64.lib",
        "PhysXFoundation_64.lib",
    ]
    lib_args = " ".join(f'"{bin_dir / l}"' for l in libs)
    defs = "/DWIN32 /DWIN64 /DNDEBUG /DPX_CHECKED=1 /DPX_NVTX=0 /DPX_SUPPORT_PVD=1 /D_CRT_SECURE_NO_WARNINGS"
    incs = f'/I"{ROOT / "physx" / "include"}" /I"{ROOT / "physx" / "include" / "cudamanager"}"'
    cmd = f'cl /nologo /O2 /MD /EHsc /std:c++14 /W3 {defs} {incs} /Fe:"{exe_path}" "{src}" /link {lib_args}'
    bat = ROOT / "tools" / "_build_pxg_webgpu_e2e.cmd"
    bat.write_text(f'@echo off\ncall "{VCVARS}"\r\n{cmd}\r\n', encoding="ascii")
    try:
        r = subprocess.run(["cmd", "/c", str(bat)], cwd=ROOT / "tools", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if r.returncode != 0:
            print(r.stdout)
        return r.returncode
    finally:
        bat.unlink(missing_ok=True)


def run_once(exe_path: Path, bin_dir: Path, pak_dir: Path, device: int | None, suites: str) -> int:
    env = os.environ.copy()
    path_parts = [str(bin_dir)]
    for extra in (ROOT / "physx" / "buildtools" / "webgpu" / "bin", ROOT / "physx" / "buildtools" / "webgpu" / "lib"):
        if extra.exists():
            path_parts.append(str(extra))
    env["PATH"] = os.pathsep.join(path_parts) + os.pathsep + env.get("PATH", "")
    env["PHYSX_GPU_BACKEND"] = "webgpu"
    env["PXG_WGSL_PAK_DIR"] = str(pak_dir)
    if device is not None:
        env["PXG_WEBGPU_DEVICE"] = str(device)
    else:
        env.pop("PXG_WEBGPU_DEVICE", None)

    proc = subprocess.run(
        [str(exe_path), suites],
        cwd=bin_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=480,
    )
    print(proc.stdout, end="", flush=True)
    for bad in FORBIDDEN_MARKERS:
        if bad in proc.stdout:
            print(f"[W_M2_RUNNER] FAIL: forbidden marker '{bad}' found in output")
            return 1
    for s in [x.strip() for x in suites.split(",") if x.strip()]:
        base = s.split("_", 1)[0].upper()
        marker = f"GATE_M2_{base} PASS"
        if marker not in proc.stdout:
            print(f"[W_M2_RUNNER] FAIL: missing '{marker}' (returncode={proc.returncode} 0x{proc.returncode & 0xFFFFFFFF:08X})")
            return 1
    if "GATE_M2 PASS" not in proc.stdout or proc.returncode != 0:
        print(f"[W_M2_RUNNER] FAIL: returncode={proc.returncode} (0x{proc.returncode & 0xFFFFFFFF:08X})")
        return proc.returncode or 1
    return 0


def run_negative_control(exe_path: Path, bin_dir: Path, pak_dir: Path, device: int | None, suites: str) -> int:
    """Freeze the column in an interpenetrating pose; the v1 gate must reject it.

    A gate that still passes here would accept a scene that never resolved its
    contacts, so this run is what proves the assertion discriminates.
    """
    env = os.environ.copy()
    path_parts = [str(bin_dir)]
    for extra in (ROOT / "physx" / "buildtools" / "webgpu" / "bin", ROOT / "physx" / "buildtools" / "webgpu" / "lib"):
        if extra.exists():
            path_parts.append(str(extra))
    env["PATH"] = os.pathsep.join(path_parts) + os.pathsep + env.get("PATH", "")
    env["PHYSX_GPU_BACKEND"] = "webgpu"
    env["PXG_WGSL_PAK_DIR"] = str(pak_dir)
    env["PXG_E2E_FREEZE"] = "1"
    if device is not None:
        env["PXG_WEBGPU_DEVICE"] = str(device)
    else:
        env.pop("PXG_WEBGPU_DEVICE", None)

    proc = subprocess.run(
        [str(exe_path), suites],
        cwd=bin_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=480,
    )
    out = proc.stdout
    print(out, end="", flush=True)
    for bad in FORBIDDEN_MARKERS:
        if bad in out:
            print(f"[W_M2_NEG] FAIL: forbidden marker '{bad}' in the frozen run")
            return 1
    if "GATE_M2_V1 PASS" in out:
        print("[W_M2_NEG] FAIL: a frozen, interpenetrating column still passed the gate")
        return 1
    if "v1_column no interpenetration" not in out:
        print("[W_M2_NEG] FAIL: the run failed for an unexpected reason")
        return 1
    print("[W_M2_NEG] PASS: frozen column rejected by 'v1_column no interpenetration'")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--pak-dir", type=Path, default=None)
    ap.add_argument("--device", type=int, default=None, help="PXG_WEBGPU_DEVICE adapter index (e.g. 0 or 1)")
    ap.add_argument("--suites", default="v1,v2", help="Comma-separated suites: v1,v2,v3")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument(
        "--negative-control",
        action="store_true",
        help="Freeze the column in an interpenetrating pose and require the v1 gate to reject it",
    )
    args = ap.parse_args()

    bin_dir = args.bin_dir.resolve()
    pak_dir = (args.pak_dir or (bin_dir / "pxg_wgsl")).resolve()
    if not (bin_dir / "PhysXGpu_64.dll").exists():
        print(f"Missing PhysXGpu_64.dll in {bin_dir}")
        return 2
    if not (pak_dir / "manifest.json").exists():
        print(f"Missing manifest.json in {pak_dir}; run tools/build_pxg_wgsl_pak.py")
        return 2
    if not args.no_build:
        rc = build_e2e(bin_dir, DEFAULT_EXE)
        if rc != 0:
            return rc

    if args.negative_control:
        return run_negative_control(DEFAULT_EXE, bin_dir, pak_dir, args.device, args.suites)

    return run_once(DEFAULT_EXE, bin_dir, pak_dir, args.device, args.suites)


if __name__ == "__main__":
    raise SystemExit(main())
