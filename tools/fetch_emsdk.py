"""Download and activate Emscripten SDK (emsdk 4.0.6) into physx/buildtools/emsdk.

    python tools/fetch_emsdk.py [--version 4.0.6]

Pinned version supports `-sMEMORY64=1` (`__wasm64__`), `-sJSPI=1`, and
`WebAssembly.Suspending` / `promising` for Chrome Dawn WebGPU.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMSDK_DIR = ROOT / "physx" / "buildtools" / "emsdk"
DEFAULT_VERSION = "4.0.6"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default=DEFAULT_VERSION)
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

    emcc = EMSDK_DIR / "upstream" / "emscripten" / ("em++.bat" if os.name == "nt" else "em++")
    if not emcc.exists():
        print(f"expected {emcc} after activate", file=sys.stderr)
        return 1
    run([str(emcc), "--version"], cwd=EMSDK_DIR)
    print(f"[EMSDK] ready: {EMSDK_DIR} (version={args.version})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
