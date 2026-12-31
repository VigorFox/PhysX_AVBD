#!/usr/bin/env python3
"""Run the SnippetCCD failure-first or acceptance matrix headlessly."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

from avbd_runner_common import (
    combine_output,
    marker_lines,
    parse_authority,
    process_runtime_errors,
    validate_solver_result,
)
from snippet_headless_process import headless_environment, run_headless_process


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN_DIR = (
    REPO_ROOT / "physx" / "bin" / "win.x86_64.vc143.md" / "checked"
)
EXECUTABLE = "SnippetCCD_64.exe"


@dataclass(frozen=True)
class RunSpec:
    name: str
    solver: str
    execution: str
    case_name: str
    frames: int
    expected_status: str | None


NEGATIVE_CASES = (
    "no-ccd",
    "angular-no-ccd",
    "dynamic-no-ccd",
)

POSITIVE_CASES = (
    "linear",
    "speculative",
    "angular-speculative",
    "full",
    "raycast",
    "dynamic-linear",
    "raycast-dynamic",
)

CASE_EXPECTATIONS = {
    "no-ccd": ("linear", "sphere", 0, 0, 0, 0, 0, 0, 0, 12),
    "linear": ("linear", "sphere", 0, 1, 1, 0, 0, 0, 0, 12),
    "speculative": ("linear", "sphere", 0, 0, 0, 1, 0, 0, 0, 12),
    "angular-no-ccd": ("angular", "box", 1, 0, 0, 0, 0, 0, 0, 24),
    "angular-speculative": (
        "angular",
        "box",
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        24,
    ),
    "full": ("angular", "box", 1, 1, 1, 1, 1, 1, 0, 24),
    "raycast": ("linear", "sphere", 0, 0, 0, 0, 0, 0, 1, 12),
    "dynamic-no-ccd": ("linear", "sphere", 1, 0, 0, 0, 0, 0, 0, 12),
    "dynamic-linear": ("linear", "sphere", 1, 1, 1, 0, 0, 0, 0, 12),
    "raycast-dynamic": (
        "linear",
        "sphere",
        1,
        0,
        0,
        0,
        0,
        0,
        1,
        12,
    ),
}


def specs(mode: str) -> list[RunSpec]:
    result: list[RunSpec] = []
    for case_name in NEGATIVE_CASES + POSITIVE_CASES:
        frames = CASE_EXPECTATIONS[case_name][-1]
        if mode in ("authority", "reference"):
            result.append(
                RunSpec(
                    f"{case_name}-tgs",
                    "tgs",
                    "parallel",
                    case_name,
                    frames,
                    None,
                )
            )
        else:
            # AVBD's all-flags-off fixtures must also receive OGC response.
            for execution in ("parallel", "sequential"):
                result.append(
                    RunSpec(
                        f"{case_name}-avbd-{execution}",
                        "avbd",
                        execution,
                        case_name,
                        frames,
                        "PASS" if mode == "acceptance" else None,
                    )
                )
    return result


def run_one(
    spec: RunSpec, mode: str, bin_dir: Path, timeout_seconds: float
) -> tuple[bool, dict[str, str]]:
    executable = bin_dir / EXECUTABLE
    argv = [
        str(executable),
        "--headless",
        f"--solver={spec.solver}",
        f"--case={spec.case_name}",
        f"--execution={spec.execution}",
        f"--frames={spec.frames}",
        "--dt=0.0166666675",
        "--dispatcher-threads=2",
        "--seed=1",
    ]
    env = headless_environment()
    env["PHYSX_SNIPPET_SOLVER"] = spec.solver
    env["PHYSX_SNIPPET_FRAME_COUNT"] = str(spec.frames)
    result = run_headless_process(
        argv, cwd=bin_dir, env=env, timeout_seconds=timeout_seconds
    )

    combined = combine_output(result.stdout, result.stderr)
    authority_lines = marker_lines(combined, "[AVBD_GATE] ")
    errors: list[str] = []
    fields: dict[str, str] = {}
    errors.extend(
        process_runtime_errors(
            result.timed_out, result.visible_window_titles
        )
    )
    if len(authority_lines) != 1:
        errors.append(
            f"authority count is {len(authority_lines)}, expected exactly 1"
        )
    else:
        fields, parse_errors = parse_authority(authority_lines[0])
        errors.extend(parse_errors)

    (
        fixture,
        source_geometry,
        target_dynamic,
        scene_linear_ccd,
        source_linear_ccd,
        source_speculative_ccd,
        target_linear_ccd,
        target_speculative_ccd,
        raycast_registrations,
        _,
    ) = CASE_EXPECTATIONS[spec.case_name]
    required = {
        "schema": "2",
        "snippet": "SnippetCCD",
        "solver": spec.solver,
        "case": spec.case_name,
        "execution": spec.execution,
        "frames": str(spec.frames),
        "completedFrames": str(spec.frames),
        "fixture": fixture,
        "sourceGeometry": source_geometry,
        "targetGeometry": "box",
        "sphereRadius": "0.5",
        "plankHalfLength": "10",
        "wallHalfThickness": "0.1",
        "sourceInitialZ": "0" if fixture == "angular" else "20",
        "sourceInitialVelocityZ": "0" if fixture == "angular" else "-1000",
        "sourceInitialAngularVelocityY": (
            "10" if fixture == "angular" else "0"
        ),
        "sceneLinearCCD": str(scene_linear_ccd),
        "sourceLinearCCD": str(source_linear_ccd),
        "sourceSpeculativeCCD": str(source_speculative_ccd),
        "targetLinearCCD": str(target_linear_ccd),
        "targetSpeculativeCCD": str(target_speculative_ccd),
        "targetDynamic": str(target_dynamic),
        "raycastRegistrations": str(raycast_registrations),
        "nonFinite": "0",
        "fetchFailures": "0",
        "fatalErrors": "0",
        "cleanupComplete": "1",
        "pvd": "0",
    }
    for key, expected in required.items():
        actual = fields.get(key)
        if actual != expected:
            errors.append(f"{key}={actual!r}, expected {expected!r}")

    errors.extend(
        validate_solver_result(
            fields, result.returncode, spec.expected_status
        )
    )
    if fields.get("validation") not in ("PROBE", "GATED"):
        errors.append(
            f"validation={fields.get('validation')!r}, expected PROBE/GATED"
        )
    if spec.expected_status == "PASS" and fields.get("validation") != "GATED":
        errors.append(
            f"validation={fields.get('validation')!r}, expected 'GATED'"
        )

    print(
        f"[CCD_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"reason={fields.get('reason', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(f"[CCD_RUN_ERROR] name={spec.name} error={error}")
    return not errors, fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("reference", "authority", "probe", "acceptance"),
        default="probe",
        help=(
            "reference observes TGS without prescribing physical PASS; "
            "authority is a deprecated compatibility alias"
        ),
    )
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    bin_dir = args.bin_dir.resolve()
    executable = bin_dir / EXECUTABLE
    if not executable.is_file():
        print(f"[CCD_RUNNER_ERROR] missing executable: {executable}")
        return 2
    if args.timeout <= 0.0:
        print("[CCD_RUNNER_ERROR] --timeout must be positive")
        return 2

    all_infrastructure_passed = True
    physics_passes = 0
    physics_failures = 0
    for spec in specs(args.mode):
        passed, fields = run_one(spec, args.mode, bin_dir, args.timeout)
        all_infrastructure_passed = all_infrastructure_passed and passed
        physics_passes += fields.get("status") == "PASS"
        physics_failures += fields.get("status") == "FAIL"
        if not passed:
            break

    print(
        f"[CCD_MATRIX] mode={args.mode} physicsPasses={physics_passes} "
        f"physicsFailures={physics_failures} "
        f"status={'PASS' if all_infrastructure_passed else 'FAIL'}"
    )
    return 0 if all_infrastructure_passed else 1


if __name__ == "__main__":
    sys.exit(main())
