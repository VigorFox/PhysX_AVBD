"""Build and run Milestone M2 dual-GPU Vulkan 1.2 End-to-End PhysX GPU verification."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
# Must be the Slang/Vulkan build: the probe links these libraries and loads PhysXGpu_64.dll from
# here, so defaulting to the published `physx/bin` directory silently pairs it with a different
# backend and produces a misleading VK_ERROR_DEVICE_LOST cascade.
DEFAULT_BIN = ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin" / "win.x86_64.vc143.md" / "checked"
DEFAULT_EXE = ROOT / "tools" / "pxg_vulkan_e2e.exe"

FORBIDDEN_MARKERS = (
    "VVL",
    "Validation Error",
    "PXG_VK_ERR",
    "Error code ",
    "abort :",
    "[PX_ERR",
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
    bat = ROOT / "tools" / "_build_pxg_vulkan_e2e.cmd"
    bat.write_text(f'@echo off\ncall "{VCVARS}"\r\n{cmd}\r\n', encoding="ascii")
    try:
        r = subprocess.run(["cmd", "/c", str(bat)], cwd=ROOT / "tools", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if r.returncode != 0:
            print(r.stdout)
        return r.returncode
    finally:
        bat.unlink(missing_ok=True)


def run_once(exe_path: Path, bin_dir: Path, device: int | None, suites: str, vvl: bool) -> int:
    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["PHYSX_GPU_BACKEND"] = "vulkan"
    env["PHYSX_VK_VALIDATION"] = "1" if vvl else "0"
    if device is not None:
        env["PXG_VULKAN_DEVICE"] = str(device)
    else:
        env.pop("PXG_VULKAN_DEVICE", None)

    proc = subprocess.run(
        [str(exe_path), suites],
        cwd=bin_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=240,
    )
    print(proc.stdout, end="", flush=True)
    for bad in FORBIDDEN_MARKERS:
        if bad in proc.stdout:
            print(f"[M2_RUNNER] FAIL: forbidden marker '{bad}' found in output")
            return 1
    for s in [x.strip() for x in suites.split(",") if x.strip()]:
        base = s.split("_", 1)[0].upper()
        marker = f"GATE_M2_{base} PASS"
        if marker not in proc.stdout:
            print(f"[M2_RUNNER] FAIL: missing '{marker}'")
            return 1
    if "GATE_M2 PASS" not in proc.stdout or proc.returncode != 0:
        print(f"[M2_RUNNER] FAIL: returncode={proc.returncode}")
        return proc.returncode or 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--device", type=int, default=None, help="Vulkan physical device index (e.g. 0 or 1)")
    ap.add_argument("--suites", default="v1,v2,v3", help="Comma-separated suites: v1,v2,v3")
    ap.add_argument("--no-vvl", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    bin_dir = args.bin_dir.resolve()
    if not (bin_dir / "PhysXGpu_64.dll").exists():
        print(f"Missing PhysXGpu_64.dll in {bin_dir}")
        return 2
    if not args.no_build:
        rc = build_e2e(bin_dir, DEFAULT_EXE)
        if rc != 0:
            return rc

    return run_once(DEFAULT_EXE, bin_dir, args.device, args.suites, not args.no_vvl)


if __name__ == "__main__":
    raise SystemExit(main())
