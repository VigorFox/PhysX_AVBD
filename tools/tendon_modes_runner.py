"""Shared harness for FixedTendon and SpatialTendon mode gates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from avbd_runner_common import (
    combine_output,
    finite_number,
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
FRAMES = 480
EXECUTIONS = ("parallel", "sequential")
FailureValidator = Callable[[dict[str, str], list[str]], None]


@dataclass(frozen=True)
class ModeFixture:
    name: str
    case_name: str
    cli_args: Mapping[str, str]
    required_fields: Mapping[str, str]


@dataclass(frozen=True)
class TendonModesConfig:
    executable: str
    snippet: str
    output_tag: str
    fixtures: tuple[ModeFixture, ...]
    allowed_failure_reasons: frozenset[str]
    validate_failure: FailureValidator | None = None


@dataclass(frozen=True)
class RunSpec:
    name: str
    fixture: ModeFixture
    solver: str
    execution: str
    expect_pass: bool | None


def specs(config: TendonModesConfig, mode: str) -> tuple[RunSpec, ...]:
    result: list[RunSpec] = []
    for fixture in config.fixtures:
        if mode in ("authority", "reference"):
            result.append(
                RunSpec(
                    f"{fixture.name}-tgs",
                    fixture,
                    "tgs",
                    "parallel",
                    None,
                )
            )
            continue
        for execution in EXECUTIONS:
            result.append(
                RunSpec(
                    f"{fixture.name}-avbd-{execution}",
                    fixture,
                    "avbd",
                    execution,
                    mode == "acceptance",
                )
            )
    return tuple(result)


def _run_one(
    config: TendonModesConfig,
    spec: RunSpec,
    mode: str,
    bin_dir: Path,
    timeout: float,
) -> tuple[bool, dict[str, str]]:
    argv = [
        str(bin_dir / config.executable),
        "--headless",
        f"--solver={spec.solver}",
        f"--case={spec.fixture.case_name}",
        f"--execution={spec.execution}",
    ]
    argv.extend(
        f"--{name}={value}"
        for name, value in spec.fixture.cli_args.items()
    )
    argv.extend(
        (
            f"--frames={FRAMES}",
            "--dt=0.0166666675",
            "--dispatcher-threads=2",
            "--seed=1",
        )
    )
    result = run_headless_process(
        argv,
        cwd=bin_dir,
        env=headless_environment(
            {
                "PHYSX_SNIPPET_SOLVER": spec.solver,
                "PHYSX_SNIPPET_FRAME_COUNT": str(FRAMES),
            }
        ),
        timeout_seconds=timeout,
    )

    combined = combine_output(result.stdout, result.stderr)
    authority_lines = marker_lines(combined, "[AVBD_GATE] ")
    errors: list[str] = list(
        process_runtime_errors(
            result.timed_out, result.visible_window_titles
        )
    )
    fields: dict[str, str] = {}
    if len(authority_lines) != 1:
        errors.append(
            f"authority count is {len(authority_lines)}, expected exactly 1"
        )
    else:
        fields, parse_errors = parse_authority(authority_lines[0])
        errors.extend(parse_errors)

    required = {
        "schema": "1",
        "snippet": config.snippet,
        "solver": spec.solver,
        "case": spec.fixture.case_name,
        "execution": spec.execution,
        "frames": str(FRAMES),
        "completedFrames": str(FRAMES),
        "nonFinite": "0",
        "fetchFailures": "0",
        "fatalErrors": "0",
        "cleanupComplete": "1",
        "pvd": "0",
        **spec.fixture.required_fields,
    }
    for key, expected in required.items():
        actual = fields.get(key)
        if actual != expected:
            errors.append(f"{key}={actual!r}, expected {expected!r}")

    if spec.expect_pass is None:
        errors.extend(
            validate_solver_result(fields, result.returncode, None)
        )
    elif spec.expect_pass:
        if result.returncode != 0:
            errors.append(f"exit code {result.returncode}, expected 0")
        if fields.get("status") != "PASS":
            errors.append(
                f"status={fields.get('status')!r}, expected 'PASS'"
            )
        if fields.get("reason") != "none":
            errors.append(
                f"reason={fields.get('reason')!r}, expected 'none'"
            )
    else:
        if result.returncode != 1:
            errors.append(f"exit code {result.returncode}, expected 1")
        if fields.get("status") != "FAIL":
            errors.append(
                f"status={fields.get('status')!r}, expected 'FAIL'"
            )
        if fields.get("reason") not in config.allowed_failure_reasons:
            errors.append(
                f"unexpected failure reason: {fields.get('reason')!r}"
            )
        if config.validate_failure is not None:
            config.validate_failure(fields, errors)

    if fields.get("status") not in ("PASS", "FAIL"):
        errors.append(
            f"status={fields.get('status')!r}, expected PASS or FAIL"
        )
    if fields.get("validation") not in ("PROBE", "GATED"):
        errors.append(
            f"validation={fields.get('validation')!r}, expected PROBE/GATED"
        )
    if mode == "acceptance" and fields.get("validation") != "GATED":
        errors.append(
            f"validation={fields.get('validation')!r}, expected 'GATED'"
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


def main(config: TendonModesConfig, *, description: str) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--mode",
        choices=(
            "reference",
            "authority",
            "failure-first",
            "acceptance",
        ),
        default="acceptance",
        help=(
            "reference observes TGS without prescribing physical PASS; "
            "authority is a deprecated compatibility alias"
        ),
    )
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    bin_dir = args.bin_dir.resolve()
    executable = bin_dir / config.executable
    tag = config.output_tag
    if not executable.is_file():
        print(f"[{tag}_MODE_RUNNER_ERROR] missing executable: {executable}")
        return 2
    if args.timeout <= 0.0:
        print(f"[{tag}_MODE_RUNNER_ERROR] --timeout must be positive")
        return 2

    all_passed = True
    physics_passes = 0
    physics_failures = 0
    run_specs = specs(config, args.mode)
    for spec in run_specs:
        passed, fields = _run_one(
            config, spec, args.mode, bin_dir, args.timeout
        )
        all_passed = all_passed and passed
        physics_passes += fields.get("status") == "PASS"
        physics_failures += fields.get("status") == "FAIL"
        if not passed:
            break

    print(
        f"[{tag}_MATRIX] mode={args.mode} "
        f"completed={physics_passes + physics_failures} "
        f"total={len(run_specs)} physicsPasses={physics_passes} "
        f"physicsFailures={physics_failures} "
        f"status={'PASS' if all_passed else 'FAIL'}"
    )
    return 0 if all_passed else 1


def spatial_missing_response_witness(
    fields: dict[str, str], errors: list[str]
) -> None:
    if fields.get("reason") != "missing_coupled_response":
        errors.append(
            "reason="
            f"{fields.get('reason')!r}, expected 'missing_coupled_response'"
        )
    range_a = finite_number(fields, "rangeA", errors)
    range_b = finite_number(fields, "rangeB", errors)
    if range_a is not None and range_a >= 0.03:
        errors.append(f"rangeA={range_a}, expected < 0.03 failure witness")
    if range_b is not None and range_b >= 0.03:
        errors.append(f"rangeB={range_b}, expected < 0.03 failure witness")
