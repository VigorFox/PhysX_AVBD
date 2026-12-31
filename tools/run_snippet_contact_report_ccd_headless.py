#!/usr/bin/env python3
"""Run the SnippetContactReportCCD failure-first matrix headlessly."""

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
EXECUTABLE = "SnippetContactReportCCD_64.exe"


@dataclass(frozen=True)
class RunSpec:
    name: str
    solver: str
    execution: str
    case_name: str
    frames: int
    expected_status: str | None


def authority_specs() -> tuple[RunSpec, ...]:
    return (
        RunSpec(
            "no-ccd-control-tgs",
            "tgs",
            "parallel",
            "no-ccd-control",
            1,
            None,
        ),
        RunSpec("ccd-report-tgs", "tgs", "parallel", "ccd-report", 1, None),
        RunSpec(
            "angular-report-tgs",
            "tgs",
            "parallel",
            "angular-report",
            24,
            None,
        ),
        RunSpec(
            "full-report-tgs",
            "tgs",
            "parallel",
            "full-report",
            24,
            None,
        ),
        RunSpec(
            "raycast-report-tgs",
            "tgs",
            "parallel",
            "raycast-report",
            2,
            None,
        ),
        RunSpec(
            "dynamic-report-tgs",
            "tgs",
            "parallel",
            "dynamic-report",
            2,
            None,
        ),
    )


def specs(mode: str) -> tuple[RunSpec, ...]:
    authority = authority_specs()
    if mode in ("authority", "reference"):
        return authority

    avbd: list[RunSpec] = []
    for case_name in (
        "no-ccd-control",
        "ccd-report",
        "angular-report",
        "full-report",
        "raycast-report",
        "dynamic-report",
    ):
        avbd.extend(
            (
                RunSpec(
                    f"{case_name}-avbd-parallel",
                    "avbd",
                    "parallel",
                    case_name,
                    (
                        24
                        if case_name in ("angular-report", "full-report")
                        else 2
                        if case_name in (
                            "raycast-report",
                            "dynamic-report",
                        )
                        else 1
                    ),
                    "PASS" if mode == "acceptance" else None,
                ),
                RunSpec(
                    f"{case_name}-avbd-sequential",
                    "avbd",
                    "sequential",
                    case_name,
                    (
                        24
                        if case_name in ("angular-report", "full-report")
                        else 2
                        if case_name in (
                            "raycast-report",
                            "dynamic-report",
                        )
                        else 1
                    ),
                    "PASS" if mode == "acceptance" else None,
                ),
            )
        )
    return tuple(avbd)


def run_one(
    spec: RunSpec, mode: str, bin_dir: Path, timeout_seconds: float
) -> tuple[bool, dict[str, str]]:
    argv = [
        str(bin_dir / EXECUTABLE),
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

    required = {
        "schema": "2",
        "snippet": "SnippetContactReportCCD",
        "solver": spec.solver,
        "case": spec.case_name,
        "execution": spec.execution,
        "frames": str(spec.frames),
        "completedFrames": str(spec.frames),
        "identityErrors": "0",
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

    expected_flags = {
        "no-ccd-control": (0, 0, 0, 0, 0, 0),
        "ccd-report": (1, 1, 0, 0, 0, 0),
        "angular-report": (0, 0, 1, 0, 1, 1),
        "full-report": (1, 1, 1, 1, 1, 1),
        "raycast-report": (0, 0, 0, 0, 0, 0),
        "dynamic-report": (1, 1, 0, 0, 0, 1),
    }[spec.case_name]
    for key, expected in zip(
        (
            "sceneLinearCCD",
            "sourceLinearCCD",
            "sourceSpeculativeCCD",
            "targetLinearCCD",
            "targetSpeculativeCCD",
            "targetDynamic",
        ),
        expected_flags,
    ):
        actual = fields.get(key)
        if actual != str(expected):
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
        f"[CONTACT_REPORT_CCD_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"reason={fields.get('reason', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(
            "[CONTACT_REPORT_CCD_RUN_ERROR] "
            f"name={spec.name} error={error}"
        )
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
        print(
            "[CONTACT_REPORT_CCD_RUNNER_ERROR] "
            f"missing executable: {executable}"
        )
        return 2
    if args.timeout <= 0.0:
        print(
            "[CONTACT_REPORT_CCD_RUNNER_ERROR] --timeout must be positive"
        )
        return 2

    all_infrastructure_passed = True
    physics_passes = 0
    physics_failures = 0
    for spec in specs(args.mode):
        passed, fields = run_one(
            spec, args.mode, bin_dir, args.timeout
        )
        all_infrastructure_passed = all_infrastructure_passed and passed
        physics_passes += fields.get("status") == "PASS"
        physics_failures += fields.get("status") == "FAIL"
        if not passed:
            break

    print(
        f"[CONTACT_REPORT_CCD_MATRIX] mode={args.mode} "
        f"physicsPasses={physics_passes} "
        f"physicsFailures={physics_failures} "
        f"status={'PASS' if all_infrastructure_passed else 'FAIL'}"
    )
    return 0 if all_infrastructure_passed else 1


if __name__ == "__main__":
    sys.exit(main())
