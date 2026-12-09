"""Fetch the pinned Slang toolchain used by the AVBD CUDA -> Slang migration.

The toolchain is installed under physx/buildtools/slang (git-ignored). The
version is pinned so generated CUDA/PTX/SPIR-V is reproducible; pass
--print-version to record it in a benchmark log.

    python tools/fetch_slang.py
    python tools/fetch_slang.py --print-version
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN_DIR = ROOT / "physx" / "buildtools" / "slang"
SLANG_VERSION = "2026.22.1"
ASSET = f"slang-{SLANG_VERSION}-windows-x86_64.zip"
URL = f"https://github.com/shader-slang/slang/releases/download/v{SLANG_VERSION}/{ASSET}"


def slangc() -> Path:
    return TOOLCHAIN_DIR / "bin" / "slangc.exe"


def install() -> int:
    if slangc().exists():
        print(f"slangc already present: {slangc()}")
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
    if not slangc().exists():
        print(f"slangc missing after extraction: {slangc()}", file=sys.stderr)
        return 1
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
