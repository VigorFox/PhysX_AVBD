"""Fetch the pinned Slang toolchain used by the AVBD CUDA -> Slang migration.

The toolchain is installed under physx/buildtools/slang (git-ignored). Supports
Windows (x86_64), macOS (Apple Silicon arm64 & x86_64), and Linux (x86_64 &
aarch64). The version is pinned so generated SPIR-V / WGSL / Metal MSL is
reproducible; pass --print-version to record it in a benchmark log.

    python3 tools/fetch_slang.py
    python3 tools/fetch_slang.py --print-version
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN_DIR = ROOT / "physx" / "buildtools" / "slang"
SLANG_VERSION = "2026.22.1"


def platform_asset() -> tuple[str, str]:
    sys_name = platform.system()
    mach = platform.machine().lower()
    if sys_name == "Windows":
        return f"slang-{SLANG_VERSION}-windows-x86_64.zip", "zip"
    if sys_name == "Darwin":
        arch = "aarch64" if mach in ("arm64", "aarch64") else "x86_64"
        return f"slang-{SLANG_VERSION}-macos-{arch}.tar.gz", "tar.gz"
    if sys_name == "Linux":
        arch = "aarch64" if mach in ("arm64", "aarch64") else "x86_64"
        return f"slang-{SLANG_VERSION}-linux-{arch}.tar.gz", "tar.gz"
    raise SystemExit(f"Unsupported host platform for Slang fetch: {sys_name} {mach}")


def slangc() -> Path:
    exe = "slangc.exe" if os.name == "nt" else "slangc"
    return TOOLCHAIN_DIR / "bin" / exe


def install() -> int:
    if slangc().exists():
        print(f"slangc already present: {slangc()}")
        return 0
    asset, kind = platform_asset()
    url = f"https://github.com/shader-slang/slang/releases/download/v{SLANG_VERSION}/{asset}"
    TOOLCHAIN_DIR.mkdir(parents=True, exist_ok=True)
    archive = TOOLCHAIN_DIR / asset
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=600) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"sha256 {digest}")
    if kind == "zip":
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(TOOLCHAIN_DIR)
    else:
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(TOOLCHAIN_DIR)
    archive.unlink()
    exe = slangc()
    if not exe.exists():
        print(f"slangc missing after extraction: {exe}", file=sys.stderr)
        return 1
    if os.name != "nt":
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-version", action="store_true",
                        help="print the pinned version and the installed compiler version")
    args = parser.parse_args()
    if args.print_version:
        print(f"pinned={SLANG_VERSION}")
        if slangc().exists():
            result = subprocess.run([str(slangc()), "-version"], text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(f"installed={result.stdout.strip()}")
        else:
            print("installed=missing")
        return 0
    return install()


if __name__ == "__main__":
    raise SystemExit(main())
