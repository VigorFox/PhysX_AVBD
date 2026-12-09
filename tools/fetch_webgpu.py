"""Fetch the pinned wgpu-native C API bundle for PhysX gpudevice WebGPU compute.

The bundle installs under physx/buildtools/webgpu (git-ignored), matching
tools/fetch_slang.py so PhysX carries zero compile/link hard dependency when
wgpu-native is absent, and loads wgpu_native.dll dynamically at runtime when present.

    python tools/fetch_webgpu.py
    python tools/fetch_webgpu.py --print-version
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN_DIR = ROOT / "physx" / "buildtools" / "webgpu"
WGPU_VERSION = "v29.0.1.1"
ASSET = "wgpu-windows-x86_64-msvc-release.zip"
URL = f"https://github.com/gfx-rs/wgpu-native/releases/download/{WGPU_VERSION}/{ASSET}"


def header_path() -> Path:
    return TOOLCHAIN_DIR / "include" / "webgpu" / "webgpu.h"


def dll_path() -> Path:
    return TOOLCHAIN_DIR / "lib" / "wgpu_native.dll"


def install() -> int:
    if header_path().exists() and dll_path().exists():
        print(f"wgpu-native already present: {TOOLCHAIN_DIR}")
        return 0
    TOOLCHAIN_DIR.mkdir(parents=True, exist_ok=True)
    archive = TOOLCHAIN_DIR / ASSET
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=600) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"sha256 {digest}")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(TOOLCHAIN_DIR)
    archive.unlink()
    if not header_path().exists() or not dll_path().exists():
        print(f"expected files missing under {TOOLCHAIN_DIR}", file=sys.stderr)
        return 1
    print(f"installed wgpu-native {WGPU_VERSION} -> {TOOLCHAIN_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-version", action="store_true")
    args = parser.parse_args()
    if args.print_version:
        print(f"pinned={WGPU_VERSION}")
        print(f"installed={'yes' if header_path().exists() and dll_path().exists() else 'missing'}")
        return 0
    return install()


if __name__ == "__main__":
    raise SystemExit(main())
