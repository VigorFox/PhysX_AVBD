#!/usr/bin/env python3
"""Gate whole-manifold spatial restitution for a tilted body-static impact."""

from rigid_contact_modification_runner import RigidContactConfig, main


_METRICS = (
    "modifyCallbackCount",
    "modifiedPointCount",
    "peakBody0VelocityY",
    "peakBody0AngularSpeed",
    "finalBody0AngularSpeed",
    "finalBody0Speed",
    "minBody0Y",
    "maxBody0Y",
)
_MATRIX_METRICS = (
    "modifyCallbackCount",
    "modifiedPointCount",
    "peakBody0VelocityY",
    "peakBody0AngularSpeed",
    "finalBody0AngularSpeed",
)


def _comparison_check(
    by_lane: dict[tuple[str, str], list[dict[str, float]]],
    _mode: str,
) -> list[str]:
    tgs = by_lane[("tgs", "parallel")][0]
    avbd = by_lane[("avbd", "parallel")][0]
    peak_up_gap = abs(avbd["peakBody0VelocityY"] - tgs["peakBody0VelocityY"])
    final_angular_gap = abs(
        avbd["finalBody0AngularSpeed"] - tgs["finalBody0AngularSpeed"]
    )
    return (
        []
        if peak_up_gap >= 0.75 and final_angular_gap >= 1.50
        else ["historical cross-solver gap not observed"]
    )


def _acceptance_check(
    by_lane: dict[tuple[str, str], list[dict[str, float]]],
    _mode: str,
) -> list[str]:
    parallel = by_lane[("avbd", "parallel")][0]
    sequential = by_lane[("avbd", "sequential")][0]
    peak_up_gap = abs(
        parallel["peakBody0VelocityY"]
        - sequential["peakBody0VelocityY"]
    )
    peak_angular_gap = abs(
        parallel["peakBody0AngularSpeed"]
        - sequential["peakBody0AngularSpeed"]
    )
    final_angular_gap = abs(
        parallel["finalBody0AngularSpeed"]
        - sequential["finalBody0AngularSpeed"]
    )
    parity = (
        peak_up_gap <= 0.50
        and peak_angular_gap <= 0.50
        and final_angular_gap <= 0.50
        and parallel["modifyCallbackCount"]
        == sequential["modifyCallbackCount"]
        and parallel["modifiedPointCount"]
        == sequential["modifiedPointCount"]
    )
    return [] if parity else ["AVBD execution parity outside limits"]


def _render(name: str, metrics: dict[str, float], passed: bool) -> str:
    return (
        "[RIGID_RESTITUTION_SPATIAL_RUN] "
        f"name={name} "
        f"callbacks={metrics.get('modifyCallbackCount', float('nan')):.0f} "
        f"points={metrics.get('modifiedPointCount', float('nan')):.0f} "
        f"peakUp={metrics.get('peakBody0VelocityY', float('nan')):.9g} "
        f"peakAngular={metrics.get('peakBody0AngularSpeed', float('nan')):.9g} "
        f"finalAngular={metrics.get('finalBody0AngularSpeed', float('nan')):.9g} "
        f"runner={'PASS' if passed else 'FAIL'}"
    )


CONFIG = RigidContactConfig(
    executable="SnippetContactModification_64.exe",
    case_name="restitution-tilted",
    output_tag="RIGID_RESTITUTION_SPATIAL",
    required_fields={},
    metric_names=_METRICS,
    matrix_metric_names=_MATRIX_METRICS,
    comparison_matrix_check=_comparison_check,
    acceptance_matrix_check=_acceptance_check,
    render_run=_render,
)


if __name__ == "__main__":
    raise SystemExit(main(CONFIG, description=__doc__ or "restitution gate"))
