"""Download and activate Emscripten SDK (emsdk 4.0.6) + Binaryen lowering tool.

    python tools/fetch_emsdk.py [--version 4.0.6]

Pinned emsdk compiles 64-bit PhysX GPU structs (`-sMEMORY64=1`) with `-sASYNCIFY=1`,
and Binaryen `version_134.a` (`binaryen-lowering/bin/wasm-opt`) runs
`--memory64-lowering --table64-lowering` with full SIMD load_lane/load_splat support
so output binaries are standard WASM32 (zero Memory64, zero JSPI) compatible with
iOS Safari 26+, macOS Safari 26+, Chrome/Edge, and Firefox.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMSDK_DIR = ROOT / "physx" / "buildtools" / "emsdk"
DEFAULT_VERSION = "4.0.6"
DEFAULT_BINARYEN_TAG = "version_134.a"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def fetch_binaryen_lowering(tag: str) -> None:
    dst_dir = EMSDK_DIR / "binaryen-lowering"
    exe_name = "wasm-opt.exe" if os.name == "nt" else "wasm-opt"
    wopt = dst_dir / "bin" / exe_name
    if wopt.exists():
        print(f"[BINARYEN] already present: {wopt}")
        return
    sysname = platform.system().lower()
    mach = platform.machine().lower()
    if sysname == "windows":
        arch_tag = "x86_64-windows"
    elif sysname == "darwin":
        arch_tag = "arm64-macos" if "arm" in mach or "aarch64" in mach else "x86_64-macos"
    else:
        arch_tag = "aarch64-linux" if "arm" in mach or "aarch64" in mach else "x86_64-linux"
    url = f"https://github.com/WebAssembly/binaryen/releases/download/{tag}/binaryen-{tag}-{arch_tag}.tar.gz"
    tgz = EMSDK_DIR / f"binaryen-{tag}-{arch_tag}.tar.gz"
    print(f"[BINARYEN] downloading {url}")
    urllib.request.urlretrieve(url, tgz)
    extract_tmp = EMSDK_DIR / "_binaryen_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(extract_tmp)
    tgz.unlink(missing_ok=True)
    found = next(extract_tmp.rglob(exe_name), None)
    if not found:
        raise FileNotFoundError(f"Missing {exe_name} inside {url}")
    pkg_root = found.parent.parent
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.move(str(pkg_root), str(dst_dir))
    shutil.rmtree(extract_tmp, ignore_errors=True)
    run([str(wopt), "--version"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--binaryen-tag", default=DEFAULT_BINARYEN_TAG)
    args = ap.parse_args()

    if not (EMSDK_DIR / ".git").exists():
        EMSDK_DIR.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", "https://github.com/emscripten-core/emsdk.git", str(EMSDK_DIR)])

    emsdk_py = EMSDK_DIR / "emsdk.py"
    if not emsdk_py.exists():
        print(f"missing {emsdk_py}", file=sys.stderr)
        return 2

    py = sys.executable
    if sys.version_info < (3, 10):
        for cand in (
            r"C:\Users\vigor\AppData\Local\Programs\Python\Python311\python.exe",
            "python3.11",
            "python3",
        ):
            if os.path.exists(cand):
                py = cand
                break
    run([py, str(emsdk_py), "install", args.version], cwd=EMSDK_DIR)
    run([py, str(emsdk_py), "activate", args.version], cwd=EMSDK_DIR)
    fetch_binaryen_lowering(args.binaryen_tag)

    emcc = EMSDK_DIR / "upstream" / "emscripten" / ("em++.bat" if os.name == "nt" else "em++")
    if not emcc.exists():
        print(f"expected {emcc} after activate", file=sys.stderr)
        return 1
    run([str(emcc), "--version"], cwd=EMSDK_DIR)
    print(f"[EMSDK] ready: {EMSDK_DIR} (version={args.version}, binaryen={args.binaryen_tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
