#!/usr/bin/env python3
"""Run SnippetVehicleCustomTire with Magic Formula and standard-tire control."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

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
EXECUTABLE = "SnippetVehicleCustomTire_64.exe"
REQUESTED_FRAMES = 1400
CASES = ("magic-formula", "standard-tire")


@dataclass(frozen=True)
class RunSpec:
    name: str
    solver: str
    execution: str
    case_name: str
    expected_status: str | None


def specs(mode: str) -> tuple[RunSpec, ...]:
    if mode in ("authority", "reference"):
        return tuple(
            RunSpec(
                f"tgs-parallel-{case_name}-r1",
                "tgs",
                "parallel",
                case_name,
                None,
            )
            for case_name in CASES
        )
    lanes = (
        ("avbd", "parallel"),
        ("avbd", "sequential"),
    )
    repeats = (1, 2) if mode == "acceptance" else (1,)
    return tuple(
        RunSpec(
            f"{solver}-{execution}-{case_name}-r{repeat}",
            solver,
            execution,
            case_name,
            "PASS" if mode == "acceptance" else None,
        )
        for repeat in repeats
        for solver, execution in lanes
        for case_name in CASES
    )





FLOAT_KEYS = (
    "customMaxLongForce",
    "customMaxLatForce",
    "customMaxWheelTorque",
    "maxTireLongForce",
    "maxTireLatForce",
    "settledSpeed",
    "throttleMaxSpeed",
    "brakeStartSpeed",
    "minBrakeSpeed",
    "brakeDrop",
    "forwardDisplacement",
    "steerLateralDisplacement",
    "steerHeadingChange",
    "minHeight",
    "maxHeight",
    "maxLinearSpeed",
    "maxAngularSpeed",
    "firstCompressionVy",
)
INT_KEYS = (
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
    "firstCompressionFrame",
    "tireForceFrames",
    "nonZeroLongForceSamples",
    "nonZeroLatForceSamples",
    "gripCalls",
    "onGroundCalls",
    "slipCalls",
    "forceCalls",
    "customNonZeroLongCalls",
    "customNonZeroLatCalls",
    "customNonFinite",
    "command0Frames",
    "command1Frames",
    "command2Frames",
    "command3Frames",
    "command4Frames",
)


def validate_numbers(fields: dict[str, str], errors: list[str]) -> None:
    for key in FLOAT_KEYS:
        try:
            if not math.isfinite(float(fields[key])):
                errors.append(f"{key} is non-finite")
        except (KeyError, ValueError):
            errors.append(f"{key}={fields.get(key)!r}, expected finite float")
    for key in INT_KEYS:
        try:
            if int(fields[key]) < 0:
                errors.append(f"{key} is negative")
        except (KeyError, ValueError):
            errors.append(f"{key}={fields.get(key)!r}, expected integer")


def run_one(
    spec: RunSpec,
    bin_dir: Path,
    vehicle_data_dir: Path,
    timeout: float,
) -> tuple[bool, dict[str, str]]:
    argv = [
        str(bin_dir / EXECUTABLE),
        f"--vehicleDataPath={vehicle_data_dir}",
        "--headless",
        f"--solver={spec.solver}",
        f"--case={spec.case_name}",
        f"--execution={spec.execution}",
        f"--frames={REQUESTED_FRAMES}",
        "--dt=0.0166666675",
        "--dispatcher-threads=4",
        "--seed=1",
    ]
    env = headless_environment()
    env["PHYSX_SNIPPET_SOLVER"] = spec.solver
    env["PHYSX_SNIPPET_FRAME_COUNT"] = str(REQUESTED_FRAMES)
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
        "snippet": "SnippetVehicleCustomTire",
        "solver": spec.solver,
        "case": spec.case_name,
        "execution": spec.execution,
        "frames": str(REQUESTED_FRAMES),
        "commands": "5",
        "wheels": "4",
        "constraints": "1",
        "customNonFinite": "0",
        "nonFinite": "0",
        "tireForceNonFinite": "0",
        "fetchFailures": "0",
        "fatalErrors": "0",
        "cleanupComplete": "1",
        "pvd": "0",
    }
    for key, expected in required.items():
        if fields.get(key) != expected:
            errors.append(
                f"{key}={fields.get(key)!r}, expected {expected!r}"
            )
    validate_numbers(fields, errors)
    if spec.expected_status == "PASS":
        try:
            completed = int(fields["completedFrames"])
            if not 1300 <= completed <= REQUESTED_FRAMES:
                errors.append(
                    f"completedFrames={completed}, expected 1300..{REQUESTED_FRAMES}"
                )
            if not 20 <= int(fields["firstCompressionFrame"]) <= 26 or abs(float(fields["firstCompressionVy"])) > .05:
                errors.append("first suspension stop missing or converted compression into launch velocity")
            if int(fields["roadHitFrames"]) <= completed // 2:
                errors.append("road support did not cover a majority of frames")
            for key in (
                "driveFrames",
                "brakeFrames",
                "activeConstraintFrames",
                "activeConstraintRows",
                "tireForceFrames",
                "nonZeroLongForceSamples",
                "nonZeroLatForceSamples",
                "command0Frames",
                "command1Frames",
                "command2Frames",
                "command3Frames",
                "command4Frames",
            ):
                if int(fields[key]) <= 0:
                    errors.append(f"{key} did not witness activity")
            expected_calls = completed * 4 * 16
            calls = (
                int(fields["gripCalls"]),
                int(fields["slipCalls"]),
                int(fields["forceCalls"]),
            )
            if spec.case_name == "magic-formula":
                if calls != (expected_calls, expected_calls, expected_calls):
                    errors.append(
                        f"custom call counts={calls}, expected {expected_calls}"
                    )
                if int(fields["onGroundCalls"]) <= 0:
                    errors.append("custom component saw no grounded wheel")
            elif calls != (0, 0, 0):
                errors.append(f"standard control executed custom calls: {calls}")
        except (KeyError, ValueError):
            pass
    errors.extend(
        validate_solver_result(
            fields, result.returncode, spec.expected_status
        )
    )
    if fields.get("validation") not in ("PROBE", "GATED"):
        errors.append(
            f"validation={fields.get('validation')!r}, expected PROBE/GATED"
        )
    print(
        f"[VEHICLE_CUSTOM_TIRE_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(
            f"[VEHICLE_CUSTOM_TIRE_RUN_ERROR] name={spec.name} error={error}"
        )
    return not errors, fields


def compare_cases(results: dict[str, dict[str, str]], mode: str) -> bool:
    lanes = (
        (("tgs", "parallel"),)
        if mode in ("authority", "reference")
        else (("avbd", "parallel"), ("avbd", "sequential"))
    )
    passed = True
    for solver, execution in lanes:
        custom = results[f"{solver}-{execution}-magic-formula-r1"]
        standard = results[f"{solver}-{execution}-standard-tire-r1"]
        try:
            forward_delta = abs(
                float(custom["forwardDisplacement"])
                - float(standard["forwardDisplacement"])
            )
            heading_delta = abs(
                float(custom["steerHeadingChange"])
                - float(standard["steerHeadingChange"])
            )
            lane_ok = forward_delta > 0.1 or heading_delta > 0.01
        except (KeyError, ValueError):
            forward_delta = math.nan
            heading_delta = math.nan
            lane_ok = False
        passed = passed and lane_ok
        print(
            "[VEHICLE_CUSTOM_TIRE_CONTRAST] "
            f"lane={solver}-{execution} forwardDelta={forward_delta:.9g} "
            f"headingDelta={heading_delta:.9g} "
            f"status={'PASS' if lane_ok else 'FAIL'}"
        )
    return passed


def compare_repeats(results: dict[str, dict[str, str]]) -> bool:
    passed = True
    for solver, execution in (
        ("avbd", "parallel"),
        ("avbd", "sequential"),
    ):
        for case_name in CASES:
            first = results[f"{solver}-{execution}-{case_name}-r1"]
            second = results[f"{solver}-{execution}-{case_name}-r2"]
            mismatches = [
                key for key in INT_KEYS if first.get(key) != second.get(key)
            ]
            for key in FLOAT_KEYS:
                try:
                    if abs(float(first[key]) - float(second[key])) > 1e-4:
                        mismatches.append(key)
                except (KeyError, ValueError):
                    mismatches.append(key)
            pair_ok = not mismatches
            passed = passed and pair_ok
            print(
                "[VEHICLE_CUSTOM_TIRE_REPEAT] "
                f"pair={solver}-{execution}-{case_name} "
                f"status={'PASS' if pair_ok else 'FAIL'} "
                f"mismatches={','.join(mismatches) if mismatches else 'none'}"
            )
    return passed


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
    parser.add_argument(
        "--vehicle-data-dir", type=Path, default=DEFAULT_VEHICLE_DATA_DIR
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    bin_dir = args.bin_dir.resolve()
    vehicle_data_dir = args.vehicle_data_dir.resolve()
    if not (bin_dir / EXECUTABLE).is_file():
        print(
            f"[VEHICLE_CUSTOM_TIRE_RUNNER_ERROR] missing executable: "
            f"{bin_dir / EXECUTABLE}"
        )
        return 2
    for filename in ("Base.json", "DirectDrive.json"):
        if not (vehicle_data_dir / filename).is_file():
            print(
                f"[VEHICLE_CUSTOM_TIRE_RUNNER_ERROR] missing vehicle data: "
                f"{vehicle_data_dir / filename}"
            )
            return 2
    if args.timeout <= 0:
        print("[VEHICLE_CUSTOM_TIRE_RUNNER_ERROR] --timeout must be positive")
        return 2
    infrastructure_ok = True
    results: dict[str, dict[str, str]] = {}
    for spec in specs(args.mode):
        passed, fields = run_one(
            spec, bin_dir, vehicle_data_dir, args.timeout
        )
        infrastructure_ok = infrastructure_ok and passed
        results[spec.name] = fields
    contrast_observed = (
        compare_cases(results, args.mode) if infrastructure_ok else False
    )
    contrast_ok = (
        contrast_observed if args.mode == "acceptance" else True
    )
    repeat_ok = (
        compare_repeats(results)
        if infrastructure_ok and args.mode == "acceptance"
        else True
    )
    accepted = infrastructure_ok and contrast_ok and repeat_ok
    print(
        f"[VEHICLE_CUSTOM_TIRE_MATRIX] mode={args.mode} "
        f"infrastructure={'PASS' if infrastructure_ok else 'FAIL'} "
        f"contrast={'PASS' if contrast_ok else 'FAIL'} "
        f"repeatability={'PASS' if repeat_ok else 'FAIL'} "
        f"status={'PASS' if accepted else 'FAIL'}"
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
