"""Shared command-cycle harness for CPU vehicle headless gates.

The harness owns only process setup, common marker fields, repeatability and
the common command-cycle witness.  Vehicle-specific drivetrain assertions stay
in the configuration callbacks supplied by each thin runner.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable, Mapping

from avbd_runner_common import (
    combine_output,
    marker_lines,
    parse_tagged_fields,
    process_runtime_errors,
    validate_solver_result,
)
from snippet_headless_process import headless_environment, run_headless_process


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN_DIR = (
    REPO_ROOT / "physx" / "bin" / "win.x86_64.vc143.md" / "checked"
)
DEFAULT_VEHICLE_DATA_DIR = (
    REPO_ROOT / "physx" / "snippets" / "media" / "vehicledata"
)
REQUESTED_FRAMES = 1400
AVBD_LANES = (
    ("avbd", "parallel"),
    ("avbd", "sequential"),
)

ExtraValidator = Callable[[dict[str, str], list[str], int], None]


@dataclass(frozen=True)
class VehicleCommandCycleConfig:
    executable: str
    snippet: str
    output_tag: str
    vehicle_files: tuple[str, ...]
    extra_required: Mapping[str, str] = field(default_factory=dict)
    extra_numeric_fields: tuple[str, ...] = ()
    extra_integer_fields: tuple[str, ...] = ()
    extra_repeat_exact: tuple[str, ...] = ()
    extra_repeat_numeric: tuple[str, ...] = ()
    extra_validator: ExtraValidator | None = None
    extra_execution_fields: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RunSpec:
    name: str
    solver: str
    execution: str
    repeat: int
    expected_status: str | None


def specs(mode: str) -> tuple[RunSpec, ...]:
    lanes = (
        (("tgs", "parallel"),)
        if mode in ("authority", "reference")
        else AVBD_LANES
    )
    repeats = (1, 2) if mode == "acceptance" else (1,)
    return tuple(
        RunSpec(
            f"{solver}-{execution}-r{repeat}",
            solver,
            execution,
            repeat,
            None if solver != "avbd" else "PASS",
        )
        for repeat in repeats
        for solver, execution in lanes
    )


def _validate_numeric_fields(
    fields: dict[str, str],
    errors: list[str],
    config: VehicleCommandCycleConfig,
) -> None:
    keys = (
        "initialBrakeMaxSpeed",
        "maxThrottleSpeed",
        "brakeStartSpeed",
        "minBrakeSpeed",
        "brakeSpeedDrop",
        "maxForwardDisplacement",
        "steerLateralDisplacement",
        "steerHeadingChange",
        "minHeight",
        "maxHeight",
        *config.extra_numeric_fields,
    )
    for key in keys:
        try:
            if not math.isfinite(float(fields[key])):
                errors.append(f"{key} is non-finite")
        except (KeyError, ValueError):
            errors.append(f"{key}={fields.get(key)!r}, expected finite float")

    integer_keys = (
        "completedFrames",
        "commands",
        "wheels",
        "constraints",
        "roadHitFrames",
        "roadHitSamples",
        "driveFrames",
        "brakeFrames",
        "activeConstraintFrames",
        "activeConstraintRows",
        *config.extra_integer_fields,
    )
    for key in integer_keys:
        try:
            if int(fields[key]) < 0:
                errors.append(f"{key} is negative")
        except (KeyError, ValueError):
            errors.append(f"{key}={fields.get(key)!r}, expected integer")


def _run_one(
    config: VehicleCommandCycleConfig,
    spec: RunSpec,
    bin_dir: Path,
    vehicle_data_dir: Path,
    timeout: float,
) -> tuple[bool, dict[str, str]]:
    argv = [
        str(bin_dir / config.executable),
        f"--vehicleDataPath={vehicle_data_dir}",
        "--headless",
        f"--solver={spec.solver}",
        "--case=command-cycle",
        f"--execution={spec.execution}",
        f"--frames={REQUESTED_FRAMES}",
        "--dt=0.0166666675",
        "--dispatcher-threads=4",
        "--seed=1",
    ]
    env = headless_environment(
        {
            "PHYSX_SNIPPET_SOLVER": spec.solver,
            "PHYSX_SNIPPET_FRAME_COUNT": str(REQUESTED_FRAMES),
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
        errors.append(f"gate count is {len(lines)}, expected exactly 1")
    else:
        fields, parse_errors = parse_tagged_fields(lines[0])
        errors.extend(parse_errors)

    required = {
        "schema": "1",
        "snippet": config.snippet,
        "solver": spec.solver,
        "case": "command-cycle",
        "execution": spec.execution,
        "frames": str(REQUESTED_FRAMES),
        "commands": "5",
        "wheels": "4",
        "constraints": "1",
        "nonFinite": "0",
        "fetchFailures": "0",
        "fatalErrors": "0",
        "cleanupComplete": "1",
        "pvd": "0",
        "validation": "GATED",
        **config.extra_required,
    }
    if spec.expected_status is not None:
        required["status"] = spec.expected_status
        required["reason"] = "none"
    for key, expected in required.items():
        if fields.get(key) != expected:
            errors.append(
                f"{key}={fields.get(key)!r}, expected {expected!r}"
            )

    _validate_numeric_fields(fields, errors, config)
    try:
        completed = int(fields["completedFrames"])
        if (
            spec.expected_status is not None
            and not 1300 <= completed <= REQUESTED_FRAMES
        ):
            errors.append(
                f"completedFrames={completed}, expected 1300..{REQUESTED_FRAMES}"
            )
        if (
            spec.expected_status is not None
            and int(fields["roadHitFrames"]) <= completed // 2
        ):
            errors.append("roadHitFrames does not cover a majority of frames")
        if spec.expected_status is not None:
            for key in (
                "driveFrames",
                "brakeFrames",
                "activeConstraintFrames",
                "activeConstraintRows",
            ):
                if int(fields[key]) <= 0:
                    errors.append(f"{key} did not witness activity")
        if (
            spec.expected_status is not None
            and config.extra_validator is not None
        ):
            config.extra_validator(fields, errors, completed)
    except (KeyError, ValueError):
        pass
    errors.extend(
        validate_solver_result(
            fields, result.returncode, spec.expected_status
        )
    )

    tag = config.output_tag
    print(
        f"[{tag}_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(f"[{tag}_RUN_ERROR] name={spec.name} error={error}")
    return not errors, fields


def _compare_repeats(
    config: VehicleCommandCycleConfig,
    results: dict[str, dict[str, str]],
) -> bool:
    exact_keys = (
        "completedFrames",
        "commands",
        "roadHitFrames",
        "roadHitSamples",
        "driveFrames",
        "brakeFrames",
        "activeConstraintFrames",
        "activeConstraintRows",
        *config.extra_repeat_exact,
    )
    numeric_keys = (
        "initialBrakeMaxSpeed",
        "maxThrottleSpeed",
        "brakeStartSpeed",
        "minBrakeSpeed",
        "brakeSpeedDrop",
        "maxForwardDisplacement",
        "steerLateralDisplacement",
        "steerHeadingChange",
        "minHeight",
        "maxHeight",
        *config.extra_repeat_numeric,
    )
    passed = True
    for solver, execution in AVBD_LANES:
        first = results[f"{solver}-{execution}-r1"]
        second = results[f"{solver}-{execution}-r2"]
        mismatches: list[str] = []
        for key in exact_keys:
            if first.get(key) != second.get(key):
                mismatches.append(key)
        for key in numeric_keys:
            try:
                if abs(float(first[key]) - float(second[key])) > 1e-4:
                    mismatches.append(key)
            except (KeyError, ValueError):
                mismatches.append(key)
        pair_ok = not mismatches
        passed = passed and pair_ok
        print(
            f"[{config.output_tag}_REPEAT] pair={solver}-{execution} "
            f"status={'PASS' if pair_ok else 'FAIL'} "
            f"mismatches={','.join(mismatches) if mismatches else 'none'}"
        )
    return passed


def _print_execution_comparison(
    config: VehicleCommandCycleConfig,
    results: dict[str, dict[str, str]],
) -> bool:
    try:
        parallel = results["avbd-parallel-r1"]
        sequential = results["avbd-sequential-r1"]
        values = [
            float(parallel["maxForwardDisplacement"]),
            float(sequential["maxForwardDisplacement"]),
            float(parallel["steerHeadingChange"]),
            float(sequential["steerHeadingChange"]),
        ]
        labels = [
            "parallelForward",
            "sequentialForward",
            "parallelHeading",
            "sequentialHeading",
        ]
        for key, label in config.extra_execution_fields:
            values.extend((float(parallel[key]), float(sequential[key])))
            labels.extend((f"parallel{label}", f"sequential{label}"))
        valid = all(math.isfinite(value) for value in values)
    except (KeyError, ValueError) as exc:
        print(f"[{config.output_tag}_EXECUTION_ERROR] error={exc}")
        return False
    details = " ".join(
        f"{label}={value:.9g}" for label, value in zip(labels, values)
    )
    print(
        f"[{config.output_tag}_EXECUTION] {details} "
        f"status={'PASS' if valid else 'FAIL'}"
    )
    return valid


def main(
    config: VehicleCommandCycleConfig,
    *,
    description: str,
) -> int:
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
    parser.add_argument(
        "--vehicle-data-dir",
        type=Path,
        default=DEFAULT_VEHICLE_DATA_DIR,
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    bin_dir = args.bin_dir.resolve()
    vehicle_data_dir = args.vehicle_data_dir.resolve()
    tag = config.output_tag
    if not (bin_dir / config.executable).is_file():
        print(
            f"[{tag}_RUNNER_ERROR] "
            f"missing executable: {bin_dir / config.executable}"
        )
        return 2
    for filename in config.vehicle_files:
        if not (vehicle_data_dir / filename).is_file():
            print(
                f"[{tag}_RUNNER_ERROR] "
                f"missing vehicle data: {vehicle_data_dir / filename}"
            )
            return 2
    if args.timeout <= 0:
        print(f"[{tag}_RUNNER_ERROR] --timeout must be positive")
        return 2

    infrastructure_ok = True
    results: dict[str, dict[str, str]] = {}
    for spec in specs(args.mode):
        passed, fields = _run_one(
            config, spec, bin_dir, vehicle_data_dir, args.timeout
        )
        infrastructure_ok = infrastructure_ok and passed
        results[spec.name] = fields
    execution_ok = (
        _print_execution_comparison(config, results)
        if infrastructure_ok
        and args.mode not in ("authority", "reference")
        else True
    )
    repeat_ok = (
        _compare_repeats(config, results)
        if infrastructure_ok and args.mode == "acceptance"
        else True
    )
    accepted = infrastructure_ok and execution_ok and repeat_ok
    print(
        f"[{tag}_MATRIX] mode={args.mode} "
        f"infrastructure={'PASS' if infrastructure_ok else 'FAIL'} "
        f"execution={'PASS' if execution_ok else 'FAIL'} "
        f"repeatability={'PASS' if repeat_ok else 'FAIL'} "
        f"status={'PASS' if accepted else 'FAIL'}"
    )
    return 0 if accepted else 1
