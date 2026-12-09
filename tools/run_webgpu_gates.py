"""Run the WebGPU (Slang -> WGSL) gate matrix and capture the evidence logs.

    python tools/run_webgpu_gates.py --out <dir> [--device 0] [--device 1]

Steps:
  1. validate_pxg_wgsl.py --jobs 8                          -> wgsl_inventory.log
  2. check_wgsl_barrier_uniformity.py --pak-dir ...         -> wgsl_barrier_uniformity.log
  3. run_pxg_wgsl_validate.py --device N                    -> wgsl_pipelines_deviceN.log
  4. run_pxg_webgpu_m1_smoke.py --device N                  -> w_m1_deviceN.log
  5. run_pxg_webgpu_e2e.py --device N --suites v1,v2,v3 --no-build
                                                            -> w_e2e_deviceN.log
  6. run_pxg_webgpu_e2e.py --device <first> --suites v1 --negative-control --no-build
                                                            -> w_e2e_v1_negative.log
  7. validate_pxg_wgsl.py --spirv --jobs 8                  -> spirv_tu_check.log
  8. run_pxg_vulkan_m1_smoke.py --device N --no-build       -> vulkan_m1_deviceN.log
  9. run_pxg_vulkan_e2e.py --device N --suites v1,v2,v3 --no-build
                                                            -> vulkan_e2e_deviceN.log

The script prints one PASS/FAIL line per step and exits non-zero if any gate
observation is missing. It never rewrites source, only the log directory.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
PAK_DIR = (
    ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin"
    / "win.x86_64.vc143.md" / "checked" / "pxg_wgsl"
)


def run(cmd: list[str], log: Path) -> tuple[int, str]:
    r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, errors="replace")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(r.stdout, encoding="utf-8")
    return r.returncode, r.stdout


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=int, action="append", default=None)
    ap.add_argument("--skip-vulkan", action="store_true")
    args = ap.parse_args()
    out: Path = args.out
    devices = args.device or [0, 1]
    ok = True

    rc, text = run([PY, "tools/validate_pxg_wgsl.py", "--jobs", "8"], out / "wgsl_inventory.log")
    valid = next((ln for ln in text.splitlines() if "valid WGSL" in ln), "")
    ok &= check("inventory", rc == 0 and "valid WGSL" in valid, valid.strip() or "missing RESULT")

    rc, text = run([
        PY, "tools/check_wgsl_barrier_uniformity.py",
        "--pak-dir", str(PAK_DIR), "--multi-warp-only", "--fail-on-flagged",
    ], out / "wgsl_barrier_uniformity.log")
    bline = next((ln for ln in text.splitlines() if "[WGSL_BARRIER_CHECK]" in ln), "")
    bzero = bool(re.search(r"\[WGSL_BARRIER_CHECK\]\s+0/\d+\s+shader", bline))
    ok &= check("barrier uniformity", rc == 0 and bzero, bline.strip() or "missing [WGSL_BARRIER_CHECK]")

    for d in devices:
        rc, text = run([PY, "tools/run_pxg_wgsl_validate.py", "--device", str(d)],
                       out / f"wgsl_pipelines_device{d}.log")
        res = next((ln for ln in text.splitlines() if "RESULT" in ln), "")
        ok &= check(f"pipelines device {d}", rc == 0 and "pipelines" in res, res.strip() or "missing RESULT")

        rc, text = run([PY, "tools/run_pxg_webgpu_m1_smoke.py", "--device", str(d)],
                       out / f"w_m1_device{d}.log")
        ok &= check(f"M1 device {d}", rc == 0 and "GATE_W_M1 PASS" in text,
                    "GATE_W_M1 PASS" if "GATE_W_M1 PASS" in text else "missing GATE_W_M1 PASS")

        rc, text = run([PY, "tools/run_pxg_webgpu_e2e.py", "--device", str(d),
                        "--suites", "v1,v2,v3", "--no-build"], out / f"w_e2e_device{d}.log")
        has_all = all(tok in text for tok in (
            "GATE_M2_V1 PASS", "GATE_M2_V2 PASS", "GATE_M2_V3 PASS", "GATE_M2 PASS"))
        ok &= check(f"webgpu e2e device {d}", rc == 0 and has_all,
                    "GATE_M2_V1/V2/V3 + GATE_M2 PASS" if has_all else "missing GATE_M2 tokens")

    rc, text = run([PY, "tools/run_pxg_webgpu_e2e.py", "--device", str(devices[0]), "--suites", "v1",
                    "--negative-control", "--no-build"], out / "w_e2e_v1_negative.log")
    ok &= check("negative control", "[W_M2_NEG] PASS" in text,
                "[W_M2_NEG] PASS" if "[W_M2_NEG] PASS" in text else "frozen column was not rejected")

    rc, text = run([PY, "tools/validate_pxg_wgsl.py", "--spirv", "--jobs", "8"], out / "spirv_tu_check.log")
    ok &= check("spirv", rc == 0 and "SPIRV RESULT 0 failing TU(s)" in text,
                "SPIRV RESULT 0 failing TU(s)" if "SPIRV RESULT 0 failing TU(s)" in text else "SPIR-V failures")

    if not args.skip_vulkan:
        for d in devices:
            rc, text = run([PY, "tools/run_pxg_vulkan_m1_smoke.py", "--device", str(d)],
                           out / f"vulkan_m1_device{d}.log")
            ok &= check(f"vulkan M1 device {d}", rc == 0 and "GATE_M1 PASS" in text,
                        "GATE_M1 PASS" if "GATE_M1 PASS" in text else "missing GATE_M1 PASS")

            rc, text = run([PY, "tools/run_pxg_vulkan_e2e.py", "--device", str(d),
                            "--suites", "v1,v2,v3", "--no-build"], out / f"vulkan_e2e_device{d}.log")
            has_all = all(tok in text for tok in (
                "GATE_M2_V1 PASS", "GATE_M2_V2 PASS", "GATE_M2_V3 PASS", "GATE_M2 PASS"))
            ok &= check(f"vulkan e2e device {d}", rc == 0 and has_all,
                        "GATE_M2_V1/V2/V3 + GATE_M2 PASS" if has_all else "missing GATE_M2 tokens")

    print(f"[WEBGPU_GATES] {'PASS' if ok else 'FAIL'} logs={out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
