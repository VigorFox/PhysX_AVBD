#!/usr/bin/env python3
"""Gate the single-row spatial finite-impulse body-static response."""

from rigid_contact_modification_runner import (
    RigidContactConfig,
    main,
)


_METRICS = (
    "modifyCallbackCount",
    "modifiedPointCount",
    "maxReportedImpulse",
    "finiteCheckpointFrame",
    "finiteCheckpointVelocityY",
    "finiteCheckpointAngularSpeed",
)


def _comparison_check(
    by_lane: dict[tuple[str, str], list[dict[str, float]]],
    _mode: str,
) -> list[str]:
    tgs = by_lane[("tgs", "parallel")][0]
    avbd = by_lane[("avbd", "parallel")][0]
    angular_gap = abs(
        avbd["finiteCheckpointAngularSpeed"]
        - tgs["finiteCheckpointAngularSpeed"]
    )
    velocity_gap = abs(avbd["finiteCheckpointVelocityY"] - tgs["finiteCheckpointVelocityY"])
    return (
        []
        if angular_gap <= 0.015 and velocity_gap <= 0.005
        else ["first-impulse response differs across solvers"]
    )


def _acceptance_check(
    by_lane: dict[tuple[str, str], list[dict[str, float]]],
    _mode: str,
) -> list[str]:
    parallel = by_lane[("avbd", "parallel")][0]
    sequential = by_lane[("avbd", "sequential")][0]
    velocity_gap = abs(
        parallel["finiteCheckpointVelocityY"]
        - sequential["finiteCheckpointVelocityY"]
    )
    angular_gap = abs(
        parallel["finiteCheckpointAngularSpeed"]
        - sequential["finiteCheckpointAngularSpeed"]
    )
    return (
        []
        if velocity_gap <= 0.005 and angular_gap <= 0.015
        else ["AVBD execution parity outside limits"]
    )


def _render(name: str, metrics: dict[str, float], passed: bool) -> str:
    return (
        "[RIGID_FINITE_IMPULSE_OFFCENTER_RUN] "
        f"name={name} "
        f"callbacks={metrics.get('modifyCallbackCount', float('nan')):.0f} "
        f"points={metrics.get('modifiedPointCount', float('nan')):.0f} "
        f"impactFrame={metrics.get('finiteCheckpointFrame', float('nan')):.0f} "
        f"checkpointVy="
        f"{metrics.get('finiteCheckpointVelocityY', float('nan')):.9g} "
        f"checkpointAngular="
        f"{metrics.get('finiteCheckpointAngularSpeed', float('nan')):.9g} "
        f"runner={'PASS' if passed else 'FAIL'}"
    )


CONFIG = RigidContactConfig(
    executable="SnippetContactModification_64.exe",
    case_name="finite-max-impulse-offcenter",
    output_tag="RIGID_FINITE_IMPULSE_OFFCENTER",
    required_fields={"maxImpulseReadbackErrors": "0"},
    metric_names=_METRICS,
    matrix_metric_names=_METRICS,
    comparison_matrix_check=_comparison_check,
    acceptance_matrix_check=_acceptance_check,
    render_run=_render,
)


if __name__ == "__main__":
    raise SystemExit(main(CONFIG, description=__doc__ or "finite impulse gate"))
