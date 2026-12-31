#!/usr/bin/env python3
"""Run the SnippetCustomJoint public generic-row mode pack without UI."""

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
EXECUTABLE = "SnippetCustomJoint_64.exe"


@dataclass(frozen=True)
class RunSpec:
    name: str
    case_name: str
    solver: str
    execution: str
    expected_status: str | None


CASES = ("multi-output", "spring", "restitution", "drive-limit")


def specs(mode: str) -> list[RunSpec]:
    result: list[RunSpec] = []
    for case_name in CASES:
        if mode in ("authority", "reference"):
            result.append(
                RunSpec(
                    f"{case_name}-tgs-parallel",
                    case_name,
                    "tgs",
                    "parallel",
                    None,
                )
            )
            continue
        for execution in ("parallel", "sequential"):
            result.append(
                RunSpec(
                    f"{case_name}-avbd-{execution}",
                    case_name,
                    "avbd",
                    execution,
                    "PASS" if mode == "acceptance" else None,
                )
            )
    return result


def run_one(
    spec: RunSpec, bin_dir: Path, timeout_seconds: float
) -> tuple[bool, dict[str, str]]:
    executable = bin_dir / EXECUTABLE
    argv = [
        str(executable),
        "--headless",
        f"--solver={spec.solver}",
        f"--case={spec.case_name}",
        f"--execution={spec.execution}",
        "--frames=180",
        "--dt=0.0166666675",
        "--dispatcher-threads=2",
        "--seed=1",
        "--impulse-frame=20",
    ]
    env = headless_environment()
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

    expected = {
        "schema": "1",
        "snippet": "SnippetCustomJoint",
        "case": spec.case_name,
        "solver": spec.solver,
        "execution": spec.execution,
        "frames": "180",
        "completedFrames": "180",
        "forceReads": "180",
        "nonFiniteForceReads": "0",
        "nonFinite": "0",
        "fetchFailures": "0",
        "fatalErrors": "0",
    }
    for key, value in expected.items():
        actual = fields.get(key)
        if actual != value:
            errors.append(f"{key}={actual!r}, expected {value!r}")

    errors.extend(
        validate_solver_result(
            fields,
            result.returncode,
            spec.expected_status,
        )
    )
    if result.stderr:
        errors.append("stderr is not empty")

    print(
        f"[CUSTOM_MODE_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"reason={fields.get('reason', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(f"[CUSTOM_MODE_RUN_ERROR] name={spec.name} error={error}")
    return not errors, fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "reference",
            "authority",
            "probe",
            "failure-first",
            "acceptance",
        ),
        default="acceptance",
        help=(
            "reference observes TGS without prescribing physical PASS; "
            "authority and failure-first are deprecated observational aliases"
        ),
    )
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    bin_dir = args.bin_dir.resolve()
    executable = bin_dir / EXECUTABLE
    if not executable.is_file():
        print(f"[CUSTOM_MODE_RUNNER_ERROR] missing executable: {executable}")
        return 2
    if args.timeout <= 0.0:
        print("[CUSTOM_MODE_RUNNER_ERROR] --timeout must be positive")
        return 2

    selected = specs(args.mode)
    all_passed = True
    physical_passes = 0
    physical_failures = 0
    for spec in selected:
        passed, fields = run_one(spec, bin_dir, args.timeout)
        all_passed = all_passed and passed
        physical_passes += fields.get("status") == "PASS"
        physical_failures += fields.get("status") == "FAIL"

    print(
        f"[CUSTOM_MODE_MATRIX] mode={args.mode} runs={len(selected)} "
        f"physicsPasses={physical_passes} "
        f"physicsFailures={physical_failures} "
        f"status={'PASS' if all_passed else 'FAIL'}"
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
