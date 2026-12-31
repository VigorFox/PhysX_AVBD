"""Small, solver-neutral helpers shared by AVBD headless runners.

The helpers in this module deliberately stop at process-output decoding. Case
selection, marker names, physical assertions and thresholds remain owned by
the runner for that fixture.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


REFERENCE_SOLVERS = frozenset(("pgs", "tgs"))


def is_reference_solver(solver: str) -> bool:
    """Return whether ``solver`` is observational in an AVBD matrix."""

    return solver.casefold() in REFERENCE_SOLVERS


def physical_expectation_for_solver(
    solver: str,
    expected_status: str | None = "PASS",
    expected_reason: str | None = "none",
) -> tuple[str | None, str | None]:
    """Return physical expectations only for the solver under test.

    PGS/TGS are useful controls, but their physical trajectory is not an
    oracle for AVBD.  Keeping this conversion in one helper prevents a
    comparison factory from accidentally turning a reference lane back into
    a hard PASS/FAIL requirement.  Structural marker and process checks remain
    the responsibility of ``validate_solver_result``.
    """

    if is_reference_solver(solver):
        return None, None
    return expected_status, expected_reason


def physical_gate_enabled(solver: str, expected_status: str | None) -> bool:
    """Return whether solver-specific physical witnesses are hard checks.

    A reference lane may still be required to publish a complete, finite and
    self-consistent marker, but its trajectory/contact witness is diagnostic.
    ``expected_status`` is the explicit opt-in used by AVBD acceptance and
    failure-first lanes; keeping the role test here prevents a local runner
    from accidentally promoting a TGS/PGS physical observation to a gate.
    """

    return expected_status is not None and not is_reference_solver(solver)


@dataclass(frozen=True)
class RunSpec:
    solver: str
    execution: str
    expected_status: str | None

    def __post_init__(self) -> None:
        if is_reference_solver(self.solver) and self.expected_status is not None:
            raise ValueError(
                "reference solver lanes cannot prescribe a hard physical status"
            )


def specs_for(mode: str) -> tuple[RunSpec, ...]:
    """Select solver lanes without making a reference solver an AVBD gate.

    ``reference`` observes the explicit TGS lane without prescribing a
    physical result. ``authority`` is retained as a compatibility alias with
    the same non-gating semantics. ``baseline`` is the opt-in cross-solver
    diagnostic matrix. AVBD probe and acceptance modes contain only the solver
    under test, so a reference-solver failure cannot mask or invalidate the
    AVBD result.
    """

    if mode in ("authority", "reference"):
        return (RunSpec("tgs", "parallel", None),)
    avbd = (
        RunSpec("avbd", "parallel", "PASS"),
        RunSpec("avbd", "sequential", "PASS"),
    )
    if mode in ("probe", "acceptance"):
        return avbd
    if mode == "baseline":
        return (
            RunSpec("tgs", "parallel", None),
            *avbd,
        )
    raise ValueError(f"unsupported runner mode: {mode}")


def parse_fields(line: str, prefix: str) -> tuple[dict[str, str], list[str]]:
    fields: dict[str, str] = {}
    errors: list[str] = []
    for token in line[len(prefix) :].split():
        if "=" not in token:
            errors.append(f"malformed token: {token}")
            continue
        key, value = token.split("=", 1)
        if key in fields:
            errors.append(f"duplicate key: {key}")
        fields[key] = value
    return fields, errors


def parse_tagged_fields(line: str) -> tuple[dict[str, str], list[str]]:
    """Parse a marker line whose first whitespace token is its tag."""

    return parse_fields(line, line.split(maxsplit=1)[0] + " ")


def marker_lines(output: str, prefix: str) -> list[str]:
    """Collect normalized marker lines without assigning marker semantics."""

    return [
        line.strip()
        for line in output.splitlines()
        if line.startswith(prefix)
    ]


def combine_output(stdout: str, stderr: str) -> str:
    """Merge process streams while preserving the runner's line boundaries."""

    return stdout + (("\n" if stdout else "") + stderr if stderr else "")


def validate_solver_result(
    fields: Mapping[str, str],
    returncode: int | None,
    expected_status: str | None,
    expected_reason: str = "none",
) -> list[str]:
    """Validate a prescribed gate result or an observational solver lane."""

    errors: list[str] = []
    actual_status = fields.get("status")
    actual_reason = fields.get("reason")
    if is_reference_solver(fields.get("solver", "")) and expected_status is not None:
        errors.append(
            "reference solver lanes cannot prescribe a hard physical status"
        )
        return errors
    if actual_status not in ("PASS", "FAIL"):
        return [f"status={actual_status!r}, expected PASS or FAIL"]
    expected_exit = 0 if actual_status == "PASS" else 1
    # Some aggregate authorities validate a stored solver marker after the
    # child process has already completed.  In that case there is no second
    # process exit code to compare; the marker's own PASS/FAIL + reason
    # contract is still checked below.  Live runners continue to pass the
    # concrete return code and retain the strict exit/status consistency gate.
    if returncode is not None and returncode != expected_exit:
        errors.append(f"exit code {returncode}, expected {expected_exit}")
    if expected_status is not None:
        if actual_status != expected_status:
            errors.append(
                f"status={actual_status!r}, expected {expected_status!r}"
            )
        if actual_reason != expected_reason:
            errors.append(
                f"reason={actual_reason!r}, expected {expected_reason!r}"
            )
    elif actual_status == "PASS" and actual_reason != "none":
        errors.append("PASS status must report reason=none")
    elif actual_status == "FAIL" and actual_reason in (None, "none"):
        errors.append("FAIL status lacks a physical reason")
    return errors


def process_runtime_errors(
    timed_out: bool,
    visible_window_titles: Sequence[str],
    *,
    include_window_titles: bool = True,
) -> list[str]:
    """Decode launcher failures without owning runner-specific assertions."""

    errors: list[str] = []
    if timed_out:
        errors.append("timed out")
    if visible_window_titles:
        if include_window_titles:
            errors.append(
                "visible window detected: "
                + ", ".join(visible_window_titles)
            )
        else:
            errors.append("visible window detected")
    return errors


def parse_authority(line: str) -> tuple[dict[str, str], list[str]]:
    """Parse an AVBD authority marker while preserving its tag diagnostics."""

    fields: dict[str, str] = {}
    errors: list[str] = []
    for token in line.split()[1:]:
        if "=" not in token:
            errors.append(f"malformed authority token: {token}")
            continue
        key, value = token.split("=", 1)
        if key in fields:
            errors.append(f"duplicate authority key: {key}")
        fields[key] = value
    return fields, errors


def finite_float(
    fields: dict[str, str], key: str, errors: list[str]
) -> float | None:
    try:
        value = float(fields[key])
    except (KeyError, ValueError):
        errors.append(f"{key}={fields.get(key)!r}, expected float")
        return None
    if not math.isfinite(value):
        errors.append(f"{key}={value}, expected finite")
        return None
    return value


def finite_number(
    fields: dict[str, str], key: str, errors: list[str]
) -> float | None:
    raw = fields.get(key)
    try:
        value = float(raw) if raw is not None else math.nan
    except (TypeError, ValueError):
        value = math.nan
    if not math.isfinite(value):
        errors.append(f"{key}={raw!r}, expected finite numeric value")
        return None
    return value


def finite_number_or_nan(
    fields: dict[str, str], key: str, errors: list[str]
) -> float:
    """Decode a finite number while preserving NaN-on-error probe semantics."""

    raw = fields.get(key)
    try:
        value = float(raw) if raw is not None else math.nan
    except (TypeError, ValueError):
        value = math.nan
    if not math.isfinite(value):
        errors.append(f"{key}={raw!r}, expected finite float")
    return value


def positive_int(
    fields: dict[str, str], key: str, errors: list[str]
) -> int | None:
    try:
        value = int(fields[key])
    except (KeyError, ValueError):
        errors.append(f"{key}={fields.get(key)!r}, expected integer")
        return None
    if value <= 0:
        errors.append(f"{key}={value}, expected positive")
        return None
    return value


def positive_int_value(
    fields: dict[str, str], key: str, errors: list[str]
) -> int | None:
    raw = fields.get(key)
    try:
        value = int(raw) if raw is not None else -1
    except (TypeError, ValueError):
        value = -1
    if value <= 0:
        errors.append(f"{key}={raw!r}, expected positive integer")
        return None
    return value


def integer_value(
    fields: dict[str, str], key: str, errors: list[str]
) -> int | None:
    """Decode an integer field without imposing a physical sign policy."""

    try:
        return int(fields[key])
    except (KeyError, ValueError):
        errors.append(f"{key}={fields.get(key)!r}, expected integer")
        return None


def parse_typed_telemetry(
    lines: Sequence[str],
    expected_frames: int,
    label: str,
    int_keys: Sequence[str],
    float_keys: Sequence[str],
    enum_fields: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Parse one typed telemetry marker without owning its physical oracle."""

    errors: list[str] = []
    if len(lines) != 1:
        return {}, [
            f"{label} telemetry count is {len(lines)}, expected exactly 1"
        ]
    fields, parse_errors = parse_tagged_fields(lines[0])
    errors.extend(parse_errors)
    for key in int_keys:
        try:
            value = int(fields[key])
            if value < 0:
                errors.append(f"{label} {key} is negative")
        except (KeyError, ValueError):
            errors.append(
                f"{label} {key}={fields.get(key)!r}, expected integer"
            )
    for key in float_keys:
        try:
            if not math.isfinite(float(fields[key])):
                errors.append(f"{label} {key} is non-finite")
        except (KeyError, ValueError):
            errors.append(
                f"{label} {key}={fields.get(key)!r}, "
                "expected finite float"
            )
    if fields.get("frames") != str(expected_frames):
        errors.append(
            f"{label} frames={fields.get('frames')!r}, "
            f"expected {expected_frames!r}"
        )
    for key, allowed_values in (enum_fields or {}).items():
        allowed = tuple(allowed_values)
        if fields.get(key) not in allowed:
            quoted = ", ".join(repr(value) for value in allowed)
            errors.append(
                f"{label} {key}={fields.get(key)!r}, "
                f"expected one of {quoted}"
            )
    return fields, errors
