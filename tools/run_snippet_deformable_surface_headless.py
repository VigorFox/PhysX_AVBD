#!/usr/bin/env python3
"""Build and run the 200x200 deformable surface headless gate (XPBD or AVBD)."""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
DEFAULT_BIN = ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin" / "win.x86_64.vc143.md" / "checked"
DEFAULT_PAK = DEFAULT_BIN / "pxg_wgsl"
DEFAULT_EXE = DEFAULT_BIN / "SnippetDeformableSurfaceHeadless_64.exe"


def build_headless(bin_dir: Path, exe_path: Path) -> int:
    srcs = [
        ROOT / "physx" / "snippets" / "snippetdeformablesurface" / "SnippetDeformablesurface.cpp",
        ROOT / "physx" / "snippets" / "snippetdeformablesurface" / "SnippetDeformableSurfaceHeadless.cpp",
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
        f'/I"{ROOT / "physx" / "snippets" / "snippetdeformablesurface"}"',
    ])
    obj_dir = ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "obj_surface_headless"
    obj_dir.mkdir(parents=True, exist_ok=True)
    cmd = f'cl /nologo /O2 /Zi /MD /EHsc /std:c++14 /W3 {defs} {incs} /Fo"{obj_dir}\\\\" /Fe:"{exe_path}" {src_args} /link {lib_args}'
    bat = ROOT / "tools" / "_build_surface_headless.cmd"
    bat.write_text(f'@echo off\ncall "{VCVARS}"\r\n{cmd}\r\n', encoding="ascii")
    try:
        r = subprocess.run(["cmd", "/c", str(bat)], cwd=ROOT / "tools", stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, errors="backslashreplace")
        if r.returncode != 0:
            print(r.stdout)
        return r.returncode
    finally:
        bat.unlink(missing_ok=True)


def audit_avbd_contacts(output: str, frames: int) -> bool:
    """Require actual support and self rows plus a geometric check on every frame."""
    records = re.findall(
        r"\[SLANG_SURFACE_ROWS\] nodes=(\d+) analytic=(\d+) rows=(\d+) np=(\d+) error=(\d+)"
        r" sweptPairs=(\d+) faces=(\d+)",
        output,
    )
    rows = [tuple(map(int, record)) for record in records]
    checks = re.findall(r"^METRICS solver=avbd selfCollision=ogc .*?\bselfChecks=(\d+)", output, re.M)
    np_frames = sum(np > 0 for _, _, _, np, *_ in rows)
    self_frames = sum(total > np for _, _, total, np, *_ in rows)
    peak_pairs = max((row[5] for row in rows), default=0)
    peak_self_rows = max((row[2] - row[3] for row in rows), default=0)
    # A geometrically valid but suspended cloth used to pass. Capture
    # the same material rim and ring used by the rotating-sphere reference.
    samples = re.findall(r"^\[ROTATING_SPHERE_TRAJECTORY\] frame=(\d+) .*?rimNodes=(\d+) rimY=(\S+) "
                         r"ringNodes=(\d+) signedRingRad=(\S+) .*?areaRatio=(\S+)", output, re.M)
    expected = [f for f in range(1, frames+1) if f in (1, 38, frames) or f % 15 == 0]
    trajectory_ok = [int(r[0]) for r in samples] == expected and all(
        int(rim) > 0 and int(ring) > 0 and all(math.isfinite(float(x)) for x in (y, angle, area))
        for _, rim, y, ring, angle, area in samples
    )
    # A continuous fold reaching the rim can produce a large maxGap without
    # an isolated peak. Retain both measurements, including after landing.
    cap = re.findall(r"^\[SURFACE_CAP\] frame=(\d+) samples=(\d+) maxGap=(\S+) "
                     r"maxRadialSlope=(\S+) maxPeak=(\S+)", output, re.M)
    cap_ok = [int(r[0]) for r in cap] == list(range(1, frames+1)) and all(
        int(count) > 0 and all(math.isfinite(float(v)) for v in (gap, slope, peak))
        for _, count, gap, slope, peak in cap
    )
    for label, start, end in (("LANDING", 60, 105), ("LATER", 106, frames)):
        window = [(int(f), float(gap), float(slope), float(peak)) for f, _, gap, slope, peak in cap
                  if start <= int(f) <= end]
        if window:
            peak_frame, _, _, peak = max(window, key=lambda row: row[3])
            print(f"[CAP_{label}] samples={len(window)} maxGap={max(row[1] for row in window):.6f} "
                  f"maxRadialSlope={max(row[2] for row in window):.6f} maxPeak={peak:.6f} "
                  f"peakFrame={peak_frame}", flush=True)
    ok = (
        trajectory_ok and cap_ok and "RESULT PASS" in output and "RESULT FAIL" not in output
        and checks == [str(frames)] and len(rows) == frames and np_frames > 0 and self_frames > 0
        and peak_pairs > 0 and peak_self_rows > 0
        and all(nodes > 0 and analytic == 0 and pairs > 0 and faces > 0 and 0 <= total - np <= 2*pairs + 3*faces and error == 0
                for nodes, analytic, total, np, error, pairs, faces in rows)
        and "internal error" not in output.lower()
        and "overflow detected" not in output.lower()
    )
    print(f"[AVBD_CONTACTS] {'PASS' if ok else 'FAIL'} frames={len(rows)} "
          f"npFrames={np_frames} selfFrames={self_frames} peakPairs={peak_pairs} peakSelfRows={peak_self_rows} "
          f"trajectory={len(samples)} selfChecks={checks[0] if len(checks) == 1 else 'missing'}", flush=True)
    return ok


def run_backend(exe: Path, bin_dir: Path, pak_dir: Path, backend: str, frames: int, solver: str, self_collision: str, expect_pass: bool, audit_contacts: bool = False) -> int:
    env = os.environ.copy()
    if audit_contacts:
        env["PHYSX_AVBD_SURFACE_STATS"] = "1"
        env["PXG_DEBUG_SELF_HITS"] = "1"
        env["PXG_CLOTH_TRAJECTORY"] = "1"
    path_parts = [str(bin_dir)]
    for extra in (ROOT / "physx" / "buildtools" / "webgpu" / "bin", ROOT / "physx" / "buildtools" / "webgpu" / "lib"):
        if extra.exists():
            path_parts.append(str(extra))
    env["PATH"] = os.pathsep.join(path_parts) + os.pathsep + env.get("PATH", "")
    env["PHYSX_SNIPPET_HEADLESS"] = "1"
    env["PHYSX_GPU_BACKEND"] = backend
    if backend == "webgpu":
        env["PXG_WGSL_PAK_DIR"] = str(pak_dir)
    cmd = [str(exe), "--headless", f"--frames={frames}", f"--solver={solver}", f"--self-collision={self_collision}"]
    print(f"[RUN] backend={backend} solver={solver} selfCollision={self_collision} frames={frames}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(bin_dir), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace", timeout=480)
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if audit_contacts and not audit_avbd_contacts(proc.stdout, frames):
        return proc.returncode or 1
    if expect_pass and (proc.returncode != 0 or "RESULT PASS" not in proc.stdout):
        print(f"[FAIL] backend={backend} solver={solver} selfCollision={self_collision} rc={proc.returncode}", file=sys.stderr)
        return proc.returncode or 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--pak-dir", type=Path, default=DEFAULT_PAK)
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--backends", default="vulkan,webgpu")
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--solver", default="tgs")
    ap.add_argument("--self-collision", default="ogc", choices=("ogc", "native"))
    ap.add_argument("--no-fail", action="store_true")
    ap.add_argument("--audit-avbd-contacts", action="store_true",
                    help="Check every frame for self-intersections and verify both rigid and self contacts. "
                         "Use --solver avbd and a run long enough to fold the sheet (e.g. 650 frames).")
    args = ap.parse_args()
    if args.audit_avbd_contacts and (args.solver != "avbd" or args.self_collision != "ogc" or args.no_fail):
        ap.error("--audit-avbd-contacts requires --solver avbd --self-collision ogc and normal failure checks")

    if not args.no_build:
        rc = build_headless(args.bin_dir, args.exe)
        if rc != 0:
            return rc

    if not args.exe.exists():
        print(f"missing executable: {args.exe}", file=sys.stderr)
        return 2

    rc = 0
    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        r = run_backend(args.exe, args.bin_dir, args.pak_dir, backend, args.frames, args.solver, args.self_collision, not args.no_fail, args.audit_avbd_contacts)
        if r != 0:
            rc = r
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
