#!/usr/bin/env python3
"""Run the SnippetMBP region/callback gate headlessly."""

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
EXECUTABLE = "SnippetMBP_64.exe"
FRAMES = 240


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
        else (("avbd", "parallel"), ("avbd", "sequential"))
    )
    repeats = (1, 2) if mode == "acceptance" else (1,)
    return tuple(
        RunSpec(
            f"{s}-{e}-r{r}",
            s,
            e,
            r,
            None
            if mode in ("authority", "reference", "probe")
            else "PASS",
        )
        for r in repeats
        for s, e in lanes
    )





def run_one(
    spec: RunSpec, bin_dir: Path, timeout: float
) -> tuple[bool, dict[str, str]]:
    argv = [
        str(bin_dir / EXECUTABLE),
        "--headless",
        f"--solver={spec.solver}",
        "--case=mbp-regions",
        f"--execution={spec.execution}",
        f"--frames={FRAMES}",
        "--dt=0.0166666675",
        "--dispatcher-threads=4",
        "--seed=1",
    ]
    env = headless_environment()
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
        "snippet": "SnippetMBP",
        "solver": spec.solver,
        "case": "mbp-regions",
        "execution": spec.execution,
        "frames": str(FRAMES),
        "regions": "4",
        "initialDynamicActors": "276",
        "queryHitsBefore": "5",
        "queryHitsAfter": "5",
        "completedFrames": str(FRAMES),
        "nonFinite": "0",
        "fetchFailures": "0",
        "fatalErrors": "0",
        "cleanupComplete": "1",
        "pvd": "0",
        "validation": "GATED",
    }
    for key, expected in required.items():
        if fields.get(key) != expected:
            errors.append(
                f"{key}={fields.get(key)!r}, expected {expected!r}"
            )
    physical_errors: list[str] = []
    try:
        initial = int(fields["initialDynamicActors"])
        final = int(fields["finalDynamicActors"])
        out_of_bounds = int(fields["outOfBounds"])
        purged = int(fields["purged"])
        if out_of_bounds <= 0:
            physical_errors.append(
                f"outOfBounds={fields['outOfBounds']}, expected > 0"
            )
        if purged <= 0 or final + purged != initial:
            physical_errors.append(
                f"actor lifecycle {initial=}, {final=}, {purged=}"
            )
        if out_of_bounds < purged:
            physical_errors.append(
                f"outOfBounds={out_of_bounds}, expected >= purged={purged}"
            )
    except (KeyError, ValueError):
        errors.append(
            "actor lifecycle fields expected integers"
        )
    for key in ("minDynamicY", "maxDynamicSpeed"):
        try:
            value = float(fields[key])
            if not math.isfinite(value):
                errors.append(f"{key}={value}, expected finite")
        except (KeyError, ValueError):
            errors.append(f"{key}={fields.get(key)!r}, expected float")
    try:
        if (
            spec.expected_status == "PASS"
            and float(fields["minDynamicY"]) <= 1.0
        ):
            physical_errors.append(
                f"minDynamicY={fields['minDynamicY']}, expected > 1"
            )
    except (KeyError, ValueError):
        pass
    if spec.expected_status == "PASS":
        errors.extend(physical_errors)
    errors.extend(
        validate_solver_result(
            fields, result.returncode, spec.expected_status
        )
    )

    print(
        f"[MBP_RUN] name={spec.name} "
        f"status={fields.get('status', 'MISSING')} "
        f"exit={result.returncode} "
        f"runner={'PASS' if not errors else 'FAIL'}"
    )
    if combined:
        print(combined.rstrip())
    for error in errors:
        print(f"[MBP_RUN_ERROR] name={spec.name} error={error}")
    return not errors, fields


def compare_repeats(results: dict[str, dict[str, str]]) -> bool:
    passed = True
    keys = (
        "initialDynamicActors",
        "regions",
        "queryHitsBefore",
        "queryHitsAfter",
        "completedFrames",
        "nonFinite",
        "fetchFailures",
        "fatalErrors",
        "cleanupComplete",
    )
    for solver, execution in (
        ("avbd", "parallel"),
        ("avbd", "sequential"),
    ):
        first = results[f"{solver}-{execution}-r1"]
        second = results[f"{solver}-{execution}-r2"]
        mismatches = [key for key in keys if first.get(key) != second.get(key)]
        pair_ok = not mismatches
        passed = passed and pair_ok
        print(
            f"[MBP_REPEAT] pair={solver}-{execution} "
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
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    bin_dir = args.bin_dir.resolve()
    if not (bin_dir / EXECUTABLE).is_file():
        print(f"[MBP_RUNNER_ERROR] missing executable: {bin_dir / EXECUTABLE}")
        return 2
    if args.timeout <= 0:
        print("[MBP_RUNNER_ERROR] --timeout must be positive")
        return 2

    accepted = True
    results: dict[str, dict[str, str]] = {}
    for spec in specs(args.mode):
        passed, fields = run_one(spec, bin_dir, args.timeout)
        accepted = accepted and passed
        results[spec.name] = fields
    if accepted and args.mode == "acceptance":
        accepted = compare_repeats(results)
    print(
        f"[MBP_MATRIX] mode={args.mode} "
        f"status={'PASS' if accepted else 'FAIL'}"
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
