#!/usr/bin/env python3
"""Run missing SpatialTendon feature modes without opening a window."""

from __future__ import annotations

from tendon_modes_runner import (
    ModeFixture,
    TendonModesConfig,
    main,
    spatial_missing_response_witness,
)


_COMMON = {
    "coefficientRoot": "1",
    "coefficientMiddle": "1",
    "coefficientLeaf": "1",
    "offsetBase": "0.200000003",
    "restLength": "3.02842708",
    "stiffness": "5000",
    "damping": "100",
    "limitStiffness": "0",
    "lowLimit": "3.40282347e+38",
    "highLimit": "-3.40282347e+38",
    "responseSamples": "420",
}


def _required(
    spatial_mode: str,
    axis: str,
    attachment_count: str,
    leaf_count: str,
    second_leaf_coefficient: str,
    *,
    stiffness: str | None = None,
    damping: str | None = None,
    limit_stiffness: str | None = None,
    low_limit: str | None = None,
    high_limit: str | None = None,
) -> dict[str, str]:
    fields = {
        **_COMMON,
        "spatialMode": spatial_mode,
        "axis": axis,
        "attachmentCount": attachment_count,
        "leafCount": leaf_count,
        "coefficientSecondLeaf": second_leaf_coefficient,
    }
    for key, value in {
        "stiffness": stiffness,
        "damping": damping,
        "limitStiffness": limit_stiffness,
        "lowLimit": low_limit,
        "highLimit": high_limit,
    }.items():
        if value is not None:
            fields[key] = value
    return fields


CONFIG = TendonModesConfig(
    executable="SnippetSpatialTendon_64.exe",
    snippet="SnippetSpatialTendon",
    output_tag="SPATIAL_TENDON_MODE",
    fixtures=(
        ModeFixture(
            name="moving-middle",
            case_name="middle-drive",
            cli_args={"spatial-mode": "moving-middle"},
            required_fields=_required(
                "moving-middle", "swing2", "3", "1", "0"
            ),
        ),
        ModeFixture(
            name="multi-leaf",
            case_name="offset-actuation",
            cli_args={"spatial-mode": "multi-leaf"},
            required_fields=_required(
                "multi-leaf", "swing2", "4", "2", "1"
            ),
        ),
        ModeFixture(
            name="linear-axis",
            case_name="offset-actuation",
            cli_args={"spatial-mode": "linear-axis"},
            required_fields=_required(
                "linear-axis", "x", "3", "1", "0"
            ),
        ),
        ModeFixture(
            name="limit",
            case_name="offset-actuation",
            cli_args={"spatial-mode": "limit"},
            required_fields=_required(
                "limit",
                "swing2",
                "3",
                "1",
                "0",
                stiffness="0",
                damping="0",
                limit_stiffness="5000",
                low_limit="2.82842708",
                high_limit="3.22842717",
            ),
        ),
    ),
    allowed_failure_reasons=frozenset({"missing_coupled_response"}),
    validate_failure=spatial_missing_response_witness,
)


if __name__ == "__main__":
    raise SystemExit(
        main(CONFIG, description=__doc__ or "SpatialTendon modes")
    )
