#!/usr/bin/env python3
"""Build and run SnippetDeformableSurfaceSkinning GPU AVBD+OGC anti-penetration headless gate."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
DEFAULT_BIN = ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin" / "win.x86_64.vc143.md" / "checked"
DEFAULT_PAK = DEFAULT_BIN / "pxg_wgsl"
DEFAULT_EXE = DEFAULT_BIN / "SnippetDeformableSurfaceSkinningHeadless_64.exe"


def build_headless(bin_dir: Path, exe_path: Path) -> int:
    srcs = [
        ROOT / "physx" / "snippets" / "snippetdeformablesurfaceskinning" / "SnippetDeformableSurfaceSkinning.cpp",
        ROOT / "physx" / "snippets" / "snippetdeformablesurfaceskinning" / "SnippetDeformableSurfaceSkinningHeadless.cpp",
        ROOT / "physx" / "snippets" / "snippetcommon" / "ClassicMain.cpp",
        ROOT / "physx" / "snippets" / "snippetutils" / "SnippetUtils.cpp",
    ]
    libs = [
        "PhysXExtensions_static_64.lib",
        "PhysXPvdSDK_static_64.lib",
        "PhysXCooking_64.lib",
        "PhysX_64.lib",
        "PhysXCommon_64.lib",
        "PhysXFoundation_64.lib",
    ]
    src_args = " ".join(f'"{s}"' for s in srcs)
    lib_args = " ".join(f'"{bin_dir / l}"' for l in libs)
    defs = "/DWIN32 /DWIN64 /DNDEBUG /DPX_CHECKED=1 /DPX_NVTX=0 /DPX_SUPPORT_PVD=1 /D_CRT_SECURE_NO_WARNINGS"
    incs = " ".join([
        f'/I"{ROOT / "physx" / "include"}"',
        f'/I"{ROOT / "physx" / "include" / "cudamanager"}"',
        f'/I"{ROOT / "physx" / "snippets" / "snippetcommon"}"',
        f'/I"{ROOT / "physx" / "snippets" / "snippetutils"}"',
        f'/I"{ROOT / "physx" / "snippets" / "snippetdeformablesurfaceskinning"}"',
    ])
    obj_dir = ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "obj_skinning_headless"
    obj_dir.mkdir(parents=True, exist_ok=True)
    cmd = f'cl /nologo /O2 /Zi /MD /EHsc /std:c++14 /W3 {defs} {incs} /Fo"{obj_dir}\\\\" /Fe:"{exe_path}" {src_args} /link {lib_args}'
    bat = ROOT / "tools" / "_build_skinning_headless.cmd"
    bat.write_text(f'@echo off\ncall "{VCVARS}"\r\n{cmd}\r\n', encoding="ascii")
    try:
        r = subprocess.run(["cmd", "/c", str(bat)], cwd=ROOT / "tools", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if r.returncode != 0:
            print(r.stdout)
        return r.returncode
    finally:
        bat.unlink(missing_ok=True)


def run_backend(exe: Path, bin_dir: Path, pak_dir: Path, backend: str, frames: int, solver: str) -> int:
    env = os.environ.copy()
    path_parts = [str(bin_dir)]
    for extra in (ROOT / "physx" / "buildtools" / "webgpu" / "bin", ROOT / "physx" / "buildtools" / "webgpu" / "lib"):
        if extra.exists():
            path_parts.append(str(extra))
    env["PATH"] = os.pathsep.join(path_parts) + os.pathsep + env.get("PATH", "")
    env["PHYSX_SNIPPET_HEADLESS"] = "1"
    env["PHYSX_GPU_BACKEND"] = backend
    if backend == "webgpu":
        env["PXG_WGSL_PAK_DIR"] = str(pak_dir)
    cmd = [str(exe), "--headless", f"--frames={frames}", f"--solver={solver}"]
    print(f"[RUN] backend={backend} solver={solver} frames={frames}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(bin_dir), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace", timeout=480)
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if proc.returncode != 0 or "RESULT PASS" not in proc.stdout:
        print(f"[FAIL] backend={backend} rc={proc.returncode}", file=sys.stderr)
        return proc.returncode or 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--pak-dir", type=Path, default=DEFAULT_PAK)
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--backends", default="vulkan,webgpu")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--solver", default="avbd")
    args = ap.parse_args()

    if not args.no_build:
        rc = build_headless(args.bin_dir, args.exe)
        if rc != 0:
            return rc

    if not args.exe.exists():
        print(f"missing executable: {args.exe}", file=sys.stderr)
        return 2

    rc = 0
    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        r = run_backend(args.exe, args.bin_dir, args.pak_dir, backend, args.frames, args.solver)
        if r != 0:
            rc = r
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
