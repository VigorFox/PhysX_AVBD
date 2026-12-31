"""Shared harness for custom-geometry contact callback headless gates.

The two custom-geometry snippets expose the same authority schema and contact
witnesses.  This module owns their process/matrix plumbing while each wrapper
keeps its executable, cases and output identity explicit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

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
FRAMES = 180
EXECUTIONS = ("parallel", "sequential")


@dataclass(frozen=True)
class CustomGeometryContactConfig:
    executable: str
    snippet: str
    output_tag: str
    cases: tuple[str, ...]


@dataclass(frozen=True)
class RunSpec:
    name: str
    solver: str
    execution: str
    case_name: str
    expected_status: str | None


def specs(config: CustomGeometryContactConfig, mode: str) -> tuple[RunSpec, ...]:
    reference = tuple(
        RunSpec(f"{case}-tgs", "tgs", "parallel", case, None)
        for case in config.cases
    )
    if mode in ("authority", "reference"):
        return reference
    expected_status = "PASS" if mode == "acceptance" else None
    avbd = tuple(
        RunSpec(
            f"{case}-avbd-{execution}",
            "avbd",
            execution,
            case,
            expected_status,
        )
        for case in config.cases
        for execution in EXECUTIONS
    )
    return avbd


def _positive_int(fields: dict[str, str], key: str, errors: list[str]) -> None:
    try:
        if int(fields.get(key, "0")) <= 0:
            errors.append(f"{key}={fields.get(key)!r}, expected positive")
    except ValueError:
        errors.append(f"{key}={fields.get(key)!r}, expected integer")


def _run_one(
    config: CustomGeometryContactConfig,
    spec: RunSpec,
    bin_dir: Path,
    timeout: float,
) -> tuple[bool, dict[str, str]]:
    argv = [
        str(bin_dir / config.executable),
        "--headless",
        f"--solver={spec.solver}",
        f"--case={spec.case_name}",
        f"--execution={spec.execution}",
        f"--frames={FRAMES}",
        "--dt=0.0166666675",
        "--dispatcher-threads=2",
        "--seed=1",
    ]
    env = headless_environment(
        {
            "PHYSX_SNIPPET_SOLVER": spec.solver,
            "PHYSX_SNIPPET_FRAME_COUNT": str(FRAMES),
        }
    )
    result = run_headless_process(
        argv, cwd=bin_dir, env=env, timeout_seconds=timeout
    )
    combined = combine_output(result.stdout, result.stderr)
    lines = marker_lines(combined, "[AVBD_GATE] ")
    errors: list[str] = []
    fields: dict[str, str] = {}
    errors.extend(
        process_runtime_errors(
            result.timed_out, result.visible_window_titles
        )
    )
    if len(lines) != 1:
        errors.append(f"authority count is {len(lines)}, expected exactly 1")
    else:
        fields, parse_errors = parse_authority(lines[0])
        errors.extend(parse_errors)

    required = {
        "schema": "1",
        "snippet": config.snippet,
        "solver": spec.solver,
        "case": spec.case_name,
        "execution": spec.execution,
        "frames": str(FRAMES),
        "completedFrames": str(FRAMES),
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
    for key in (
        "generateCalls",
        "generatedContacts",
        "callbackCount",
        "pairCount",
        "reportedPoints",
        "nonzeroImpulseCount",
    ):
        _positive_int(fields, key, errors)

    errors.extend(
        validate_solver_result(
            fields, result.returncode, spec.expected_status
        )
    )
    if fields.get("validation") != "GATED":
        errors.append(
            f"validation={fields.get('validation')!r}, expected GATED"
        )

    tag = config.output_tag
    print(
        f"[{tag}_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"reason={fields.get('reason', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(f"[{tag}_RUN_ERROR] name={spec.name} error={error}")
    return not errors, fields


def main(config: CustomGeometryContactConfig, *, description: str) -> int:
    parser = argparse.ArgumentParser(description=description)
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
    tag = config.output_tag
    executable = bin_dir / config.executable
    if not executable.is_file():
        print(f"[{tag}_RUNNER_ERROR] missing executable: {executable}")
        return 2
    if args.timeout <= 0.0:
        print(f"[{tag}_RUNNER_ERROR] --timeout must be positive")
        return 2

    all_passed = True
    physics_passes = 0
    physics_failures = 0
    for spec in specs(config, args.mode):
        passed, fields = _run_one(
            config, spec, bin_dir, args.timeout
        )
        all_passed = all_passed and passed
        physics_passes += fields.get("status") == "PASS"
        physics_failures += fields.get("status") == "FAIL"
        if not passed:
            break
    print(
        f"[{tag}_MATRIX] mode={args.mode} "
        f"physicsPasses={physics_passes} physicsFailures={physics_failures} "
        f"status={'PASS' if all_passed else 'FAIL'}"
    )
    return 0 if all_passed else 1
