#!/usr/bin/env python3
"""Run the SnippetContactModification failure-first matrix headlessly."""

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
EXECUTABLE = "SnippetContactModification_64.exe"


@dataclass(frozen=True)
class RunSpec:
    name: str
    solver: str
    execution: str
    case_name: str
    expected_status: str | None


CASES = (
    "normal",
    "target-velocity",
    "max-impulse",
    "mass-scale",
    "finite-max-impulse-control",
    "finite-max-impulse",
    "finite-dynamic-offcenter",
    "finite-dynamic-offcenter-reverse",
    "finite-scales-control",
    "finite-scales",
    "tangent-target",
    "ownership-target-normal-mu0",
    "ownership-target-normal-mu0-reverse",
    "ownership-target-normal-mu1",
    "ownership-target-normal-mu1-reverse",
    "ownership-target-tangent-mu0",
    "ownership-target-tangent-mu0-reverse",
    "ownership-target-tangent-mu1",
    "ownership-target-tangent-mu1-reverse",
    "ownership-target-tangent-mu1-free",
    "ownership-target-tangent-mu1-free-reverse",
    "ownership-target-tangent-mu1-manifold",
    "ownership-target-tangent-mu1-manifold-reverse",
    "ownership-target-tangent-mu1-manifold-yaw",
    "ownership-target-tangent-mu1-manifold-yaw-reverse",
    "ownership-target-combined-mu1-finite",
    "ownership-target-combined-mu1-finite-reverse",
)


TARGET_OWNER_ORDER_PAIRS = (
    "ownership-target-normal-mu0",
    "ownership-target-normal-mu1",
    "ownership-target-tangent-mu0",
    "ownership-target-tangent-mu1",
    "ownership-target-tangent-mu1-free",
    "ownership-target-tangent-mu1-manifold",
    "ownership-target-tangent-mu1-manifold-yaw",
    "ownership-target-combined-mu1-finite",
)


def specs(mode: str) -> list[RunSpec]:
    result: list[RunSpec] = []
    for case_name in CASES:
        if mode in ("authority", "reference"):
            result.append(
                RunSpec(
                    f"{case_name}-tgs",
                    "tgs",
                    "parallel",
                    case_name,
                    None,
                )
            )
            continue
        for execution in ("parallel", "sequential"):
            result.append(
                RunSpec(
                    f"{case_name}-avbd-{execution}",
                    "avbd",
                    execution,
                    case_name,
                    "PASS" if mode == "acceptance" else None,
                )
            )
    return result


def run_one(
    spec: RunSpec, mode: str, bin_dir: Path, timeout_seconds: float
) -> tuple[bool, dict[str, str]]:
    argv = [
        str(bin_dir / EXECUTABLE),
        "--headless",
        f"--solver={spec.solver}",
        f"--case={spec.case_name}",
        f"--execution={spec.execution}",
        "--frames=120",
        "--dt=0.0166666675",
        "--dispatcher-threads=2",
        "--seed=1",
    ]
    env = headless_environment()
    env["PHYSX_SNIPPET_SOLVER"] = spec.solver
    env["PHYSX_SNIPPET_FRAME_COUNT"] = "120"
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
        "snippet": "SnippetContactModification",
        "solver": spec.solver,
        "case": spec.case_name,
        "execution": spec.execution,
        "frames": "120",
        "completedFrames": "120",
        "identityErrors": "0",
        "scaleReadbackErrors": "0",
        "maxImpulseReadbackErrors": "0",
        "targetVelocityReadbackErrors": "0",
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
        f"[CONTACT_MODIFICATION_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"reason={fields.get('reason', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(
            f"[CONTACT_MODIFICATION_RUN_ERROR] "
            f"name={spec.name} error={error}"
        )
    return not errors, fields


def validate_scale_controls(
    observed: dict[tuple[str, str, str], dict[str, str]]
) -> bool:
    passed = True
    combinations = sorted(
        (solver, execution)
        for solver, execution, case_name in observed
        if case_name == "finite-scales"
    )
    for solver, execution in combinations:
        control = observed.get(
            (solver, execution, "finite-scales-control"), {}
        )
        scaled = observed.get((solver, execution, "finite-scales"), {})
        errors: list[str] = []
        for field in (
            "finalBody0Speed",
            "finalBody1Speed",
            "actualBody0AngularDelta",
            "actualBody1AngularDelta",
        ):
            try:
                difference = abs(float(scaled[field]) - float(control[field]))
            except (KeyError, ValueError):
                errors.append(f"missing/non-numeric {field}")
                continue
            # A scale modifier is an API input, not a promise to match the
            # current TGS trajectory.  Require a reproducible, non-trivial
            # AVBD response change while keeping the comparison independent
            # of any reference-solver pass/fail result.
            if difference <= 0.1:
                errors.append(
                    f"{field} delta={difference:.9g}, expected > 0.1"
                )
        print(
            "[CONTACT_MODIFICATION_SCALE_COMPARISON] "
            f"solver={solver} execution={execution} "
            f"status={'PASS' if not errors else 'FAIL'}"
        )
        for error in errors:
            print(
                "[CONTACT_MODIFICATION_SCALE_COMPARISON_ERROR] "
                f"solver={solver} execution={execution} error={error}"
            )
        passed = passed and not errors
    return passed


def validate_finite_dynamic_order(
    observed: dict[tuple[str, str, str], dict[str, str]]
) -> bool:
    if not any(
        solver == "avbd" and case_name == "finite-dynamic-offcenter"
        for solver, _execution, case_name in observed
    ):
        return True
    passed = True
    for execution in ("parallel", "sequential"):
        forward = observed.get(
            ("avbd", execution, "finite-dynamic-offcenter"), {}
        )
        reverse = observed.get(
            ("avbd", execution, "finite-dynamic-offcenter-reverse"), {}
        )
        errors: list[str] = []
        try:
            if forward["modifiedPointCount"] != reverse["modifiedPointCount"]:
                errors.append("contact count changed with actor order")
            if abs(
                float(forward["maxReportedImpulse"])
                - float(reverse["maxReportedImpulse"])
            ) > 1.0e-6:
                errors.append("finite bound changed with actor order")
            for field in ("finalBody0VelocityX", "finalBody1VelocityX"):
                if abs(float(forward[field]) - float(reverse[field])) > 1.0e-3:
                    errors.append(f"{field} changed with actor order")
            forward_angular_sum = float(
                forward["finalBody0AngularSpeed"]
            ) + float(forward["finalBody1AngularSpeed"])
            reverse_angular_sum = float(
                reverse["finalBody0AngularSpeed"]
            ) + float(reverse["finalBody1AngularSpeed"])
            if abs(forward_angular_sum - reverse_angular_sum) > 1.0e-3:
                errors.append("aggregate angular response changed with actor order")
        except (KeyError, ValueError):
            errors.append("missing/non-numeric finite dynamic order metric")
        print(
            "[CONTACT_MODIFICATION_FINITE_DYNAMIC_ORDER] "
            f"execution={execution} "
            f"status={'PASS' if not errors else 'FAIL'}"
        )
        for error in errors:
            print(
                "[CONTACT_MODIFICATION_FINITE_DYNAMIC_ORDER_ERROR] "
                f"execution={execution} error={error}"
            )
        passed = passed and not errors
    return passed


def validate_target_owner_order(
    observed: dict[tuple[str, str, str], dict[str, str]]
) -> bool:
    if not any(
        solver == "avbd" and case_name in TARGET_OWNER_ORDER_PAIRS
        for solver, _execution, case_name in observed
    ):
        return True
    passed = True
    metrics = (
        "peakBody0VelocityY",
        "peakAbsBody0VelocityX",
        "maxReportedImpulse",
        "finalBody0Speed",
        "finalBody0AngularSpeed",
        "finalBody0ContactVelocityX",
    )
    for execution in ("parallel", "sequential"):
        for case_name in TARGET_OWNER_ORDER_PAIRS:
            forward = observed.get(("avbd", execution, case_name), {})
            reverse = observed.get(
                ("avbd", execution, f"{case_name}-reverse"), {}
            )
            errors: list[str] = []
            try:
                if forward["modifiedPointCount"] != reverse["modifiedPointCount"]:
                    errors.append("contact count changed with actor order")
                for field in metrics:
                    forward_value = float(forward[field])
                    reverse_value = float(reverse[field])
                    tolerance = 1.0e-6 + 1.0e-5 * max(
                        1.0, abs(forward_value), abs(reverse_value)
                    )
                    if abs(forward_value - reverse_value) > tolerance:
                        errors.append(
                            f"{field} changed with actor order "
                            f"({forward_value:.9g} vs {reverse_value:.9g})"
                        )
            except (KeyError, ValueError):
                errors.append("missing/non-numeric target owner order metric")
            print(
                "[CONTACT_MODIFICATION_TARGET_ORDER] "
                f"case={case_name} execution={execution} "
                f"status={'PASS' if not errors else 'FAIL'}"
            )
            for error in errors:
                print(
                    "[CONTACT_MODIFICATION_TARGET_ORDER_ERROR] "
                    f"case={case_name} execution={execution} error={error}"
                )
            passed = passed and not errors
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
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    bin_dir = args.bin_dir.resolve()
    executable = bin_dir / EXECUTABLE
    if not executable.is_file():
        print(
            "[CONTACT_MODIFICATION_RUNNER_ERROR] "
            f"missing executable: {executable}"
        )
        return 2
    if args.timeout <= 0.0:
        print(
            "[CONTACT_MODIFICATION_RUNNER_ERROR] "
            "--timeout must be positive"
        )
        return 2

    all_infrastructure_passed = True
    physics_passes = 0
    physics_failures = 0
    observed: dict[tuple[str, str, str], dict[str, str]] = {}
    for spec in specs(args.mode):
        passed, fields = run_one(
            spec, args.mode, bin_dir, args.timeout
        )
        observed[(spec.solver, spec.execution, spec.case_name)] = fields
        all_infrastructure_passed = all_infrastructure_passed and passed
        physics_passes += fields.get("status") == "PASS"
        physics_failures += fields.get("status") == "FAIL"
        if not passed:
            break

    scale_controls_passed = validate_scale_controls(observed)
    finite_dynamic_order_passed = validate_finite_dynamic_order(observed)
    target_owner_order_passed = validate_target_owner_order(observed)
    if args.mode == "acceptance":
        all_infrastructure_passed = (
            scale_controls_passed
            and finite_dynamic_order_passed
            and target_owner_order_passed
            and all_infrastructure_passed
        )
    print(
        f"[CONTACT_MODIFICATION_MATRIX] mode={args.mode} "
        f"physicsPasses={physics_passes} "
        f"physicsFailures={physics_failures} "
        f"status={'PASS' if all_infrastructure_passed else 'FAIL'}"
    )
    return 0 if all_infrastructure_passed else 1


if __name__ == "__main__":
    sys.exit(main())
