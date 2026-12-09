"""Validate the AVBD SPIR-V modules with the official Khronos validator.

    python tools/validate_avbd_spirv.py [--vulkan-sdk PATH]

Compiles every AVBD entry point that is available on the portable targets to
SPIR-V and runs `spirv-val` on each module. `avbdVelocityGrid` is CUDA-only
(cooperative-launch residency) and is expected to be absent, so it is listed
as an explicit exclusion rather than a failure.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SLANGC = ROOT / "physx" / "buildtools" / "slang" / "bin" / "slangc.exe"
SLANG_DIR = ROOT / "physx" / "source" / "lowleveldynamics" / "src" / "avbd" / "slang"
TU = SLANG_DIR / "avbd_kernels.slang"

# Compiled out for every non-CUDA target.
CUDA_ONLY = {"avbdVelocityGrid"}


def find_vulkan_sdk(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("VULKAN_SDK"):
        candidates.append(Path(os.environ["VULKAN_SDK"]))
    sdk_root = Path(r"C:\VulkanSDK")
    if sdk_root.is_dir():
        for entry in sorted(sdk_root.iterdir(), reverse=True):
            if entry.is_dir() and (entry / "Bin" / "spirv-val.exe").exists():
                candidates.append(entry)
    for candidate in candidates:
        if (candidate / "Bin" / "spirv-val.exe").exists():
            return candidate
    raise SystemExit("spirv-val not found; install the Vulkan SDK or pass --vulkan-sdk")


def entries() -> list[str]:
    seen: set[Path] = set()
    stack = [TU]
    names: set[str] = set()
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        text = f.read_text(encoding="utf-8", errors="replace")
        names |= set(re.findall(r'\[shader\("compute"\)\]\s*(?:\[[^\]]*\]\s*)*void\s+(\w+)\s*\(', text))
        for inc in re.findall(r'#include\s+"([^"]+)"', text):
            p = f.parent / inc
            if p.exists():
                stack.append(p)
    return sorted(names - CUDA_ONLY)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vulkan-sdk", default=None)
    args = parser.parse_args()

    sdk = find_vulkan_sdk(args.vulkan_sdk)
    spirv_val = sdk / "Bin" / "spirv-val.exe"
    print(f"spirv-val: {spirv_val}")

    names = entries()
    print(f"entries: {len(names)} (+{len(CUDA_ONLY)} CUDA-only excluded)")

    failures = []
    variants = [
        ("f64", ["-D", "AVBD_TARGET_SPIRV=1"]),
        ("f32_tile256", ["-D", "AVBD_TARGET_SPIRV=1", "-D", "AVBD_NO_FLOAT64=1", "-D", "AVBD_TILE_THREAD_COUNT=256", "-D", "AVBD_TILE_CAPACITY=256"]),
    ]
    with tempfile.TemporaryDirectory(prefix="avbd_spirv_") as tmp:
        out = Path(tmp) / "avbd.spv"
        for tag, extra_defs in variants:
            for name in names:
                compile_args = [
                    str(SLANGC), str(TU),
                    "-target", "spirv", "-fp-mode", "precise",
                    *extra_defs,
                    "-fvk-use-entrypoint-name",
                    "-entry", name, "-stage", "compute",
                    "-o", str(out),
                ]
                result = subprocess.run(compile_args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if result.returncode != 0:
                    failures.append((f"{name}[{tag}]", "slangc", result.stdout.splitlines()[:2]))
                    continue
                result = subprocess.run([str(spirv_val), str(out)], text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if result.returncode != 0:
                    failures.append((f"{name}[{tag}]", "spirv-val", result.stdout.splitlines()[:2]))
                else:
                    print(f"PASS {name} ({tag})")

    total = len(names) * len(variants)
    if failures:
        print("\nSPIR-V validation failures:", file=sys.stderr)
        for name, stage, lines in failures:
            print(f"  {name} ({stage}): {lines}", file=sys.stderr)
        return 1
    print(f"\nRESULT PASS ({total}/{total} modules validated across f64 and f32_tile256)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
