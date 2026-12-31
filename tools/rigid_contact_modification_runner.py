"""Shared harness for rigid contact-modification correctness gates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from avbd_runner_common import (
    combine_output,
    finite_number,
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
FRAMES = 120
REFERENCE_LANES = (("tgs", "parallel"),)
AVBD_LANES = (("avbd", "parallel"), ("avbd", "sequential"))
COMPARISON_LANES = REFERENCE_LANES + AVBD_LANES
Metrics = Mapping[str, float]
MatrixCheck = Callable[[dict[tuple[str, str], list[Metrics]], str], list[str]]
RenderRun = Callable[[str, Metrics, bool], str]


@dataclass(frozen=True)
class RigidContactConfig:
    executable: str
    case_name: str
    output_tag: str
    required_fields: Mapping[str, str]
    metric_names: tuple[str, ...]
    matrix_metric_names: tuple[str, ...]
    comparison_matrix_check: MatrixCheck
    acceptance_matrix_check: MatrixCheck
    render_run: RenderRun


@dataclass(frozen=True)
class RunSpec:
    solver: str
    execution: str
    repeat: int
    expected_status: str | None

    @property
    def name(self) -> str:
        return f"{self.solver}-{self.execution}-r{self.repeat}"


def _run_one(
    config: RigidContactConfig,
    spec: RunSpec,
    bin_dir: Path,
    timeout: float,
) -> tuple[bool, dict[str, float]]:
    argv = [
        str(bin_dir / config.executable),
        "--headless",
        f"--solver={spec.solver}",
        f"--case={config.case_name}",
        f"--execution={spec.execution}",
        f"--frames={FRAMES}",
        "--dt=0.0166666675",
        "--dispatcher-threads=2",
        "--seed=1",
    ]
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
    gate_lines = marker_lines(combined, "[AVBD_GATE] ")
    errors = list(
        process_runtime_errors(
            result.timed_out, result.visible_window_titles
        )
    )
    fields: dict[str, str] = {}
    if len(gate_lines) != 1:
        errors.append(f"gate count is {len(gate_lines)}, expected 1")
    else:
        fields, parse_errors = parse_tagged_fields(gate_lines[0])
        errors.extend(parse_errors)

    required = {
        "schema": "2",
        "snippet": "SnippetContactModification",
        "solver": spec.solver,
        "case": config.case_name,
        "execution": spec.execution,
        "frames": str(FRAMES),
        "completedFrames": str(FRAMES),
        "validation": "GATED",
        "nonFinite": "0",
        "fetchFailures": "0",
        "fatalErrors": "0",
        "cleanupComplete": "1",
        "pvd": "0",
        **config.required_fields,
    }
    if spec.expected_status is not None:
        required["status"] = spec.expected_status
        required["reason"] = "none"
    for key, expected in required.items():
        if fields.get(key) != expected:
            errors.append(
                f"{key}={fields.get(key)!r}, expected {expected!r}"
            )

    errors.extend(
        validate_solver_result(
            fields, result.returncode, spec.expected_status
        )
    )

    metrics: dict[str, float] = {}
    for key in config.metric_names:
        value = finite_number(fields, key, errors)
        if value is not None:
            metrics[key] = value

    print(config.render_run(spec.name, metrics, not errors))
    for error in errors:
        print(
            f"[{config.output_tag}_ERROR] "
            f"name={spec.name} error={error}"
        )
    return not errors, metrics


def _check_repeatability(
    config: RigidContactConfig,
    by_lane: dict[tuple[str, str], list[Metrics]],
    *,
    include_reference: bool,
) -> list[str]:
    errors: list[str] = []
    for lane, lane_results in by_lane.items():
        if lane[0] != "avbd" and not include_reference:
            continue
        for metric_name in config.matrix_metric_names:
            values = [result[metric_name] for result in lane_results]
            if max(values) - min(values) > 1.0e-7:
                errors.append(
                    f"{lane[0]}-{lane[1]} repeat mismatch for {metric_name}"
                )
    if ("avbd", "parallel") in by_lane and ("avbd", "sequential") in by_lane:
        avbd_parallel = by_lane[("avbd", "parallel")][0]
        avbd_sequential = by_lane[("avbd", "sequential")][0]
        for metric_name in config.matrix_metric_names:
            if (
                abs(
                    avbd_parallel[metric_name]
                    - avbd_sequential[metric_name]
                )
                > 1.0e-7
            ):
                errors.append(f"avbd execution mismatch for {metric_name}")
    return errors


def main(config: RigidContactConfig, *, description: str) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--mode",
        choices=("reference", "authority", "comparison", "acceptance"),
        default="acceptance",
        help=(
            "reference observes TGS without prescribing physical PASS; "
            "authority is a deprecated compatibility alias"
        ),
    )
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    bin_dir = args.bin_dir.resolve()
    tag = config.output_tag
    executable = bin_dir / config.executable
    if not executable.is_file():
        print(f"[{tag}_RUNNER_ERROR] missing executable: {executable}")
        return 2
    if args.timeout <= 0.0 or args.repeats <= 0:
        print(f"[{tag}_RUNNER_ERROR] --timeout and --repeats must be positive")
        return 2

    lanes = (
        REFERENCE_LANES
        if args.mode in ("authority", "reference")
        else COMPARISON_LANES
        if args.mode == "comparison"
        else AVBD_LANES
    )
    run_specs = [
        RunSpec(
            solver,
            execution,
            repeat,
            None if solver != "avbd" else "PASS",
        )
        for repeat in range(1, args.repeats + 1)
        for solver, execution in lanes
    ]
    results: list[tuple[RunSpec, Metrics]] = []
    passed = 0
    for spec in run_specs:
        ok, metrics = _run_one(config, spec, bin_dir, args.timeout)
        results.append((spec, metrics))
        if not ok:
            break
        passed += 1

    physics_ok = passed == len(run_specs)
    if physics_ok:
        by_lane: dict[tuple[str, str], list[Metrics]] = {}
        for spec, metrics in results:
            by_lane.setdefault((spec.solver, spec.execution), []).append(
                metrics
            )
        matrix_errors = _check_repeatability(
            config,
            by_lane,
            include_reference=False,
        )
        if args.mode == "acceptance":
            matrix_errors.extend(
                config.acceptance_matrix_check(by_lane, args.mode)
            )
        for error in matrix_errors:
            print(f"[{tag}_ERROR] name=matrix error={error}")
        physics_ok = not matrix_errors

        if args.mode == "comparison":
            comparison_errors = config.comparison_matrix_check(
                by_lane, args.mode
            )
            for error in comparison_errors:
                print(f"[{tag}_COMPARISON_ERROR] error={error}")
            print(
                f"[{tag}_COMPARISON] role=diagnostic "
                f"status={'PASS' if not comparison_errors else 'FAIL'}"
            )

    print(
        f"[{tag}_MATRIX] "
        f"passed={passed} failed={len(run_specs) - passed} "
        f"expected={len(run_specs)} mode={args.mode} "
        f"status={'PASS' if physics_ok else 'FAIL'}"
    )
    return 0 if physics_ok else 1
