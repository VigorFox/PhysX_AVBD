#!/usr/bin/env python3
"""Run the SnippetSpatialTendon failure-first or acceptance matrix headlessly."""

from tendon_runner import TendonConfig, main


CONFIG = TendonConfig(
    executable="SnippetSpatialTendon_64.exe",
    snippet="SnippetSpatialTendon",
    output_tag="SPATIAL_TENDON",
    cases=("offset-actuation", "attachment-actuation"),
    required_fields={
        "coefficientRoot": "1",
        "coefficientMiddle": "1",
        "coefficientLeaf": "1",
        "offsetBase": "0.200000003",
        "stiffness": "5000",
        "damping": "100",
        "responseSamples": "420",
    },
    compare_objective_fingerprint=True,
)


if __name__ == "__main__":
    raise SystemExit(main(CONFIG, description=__doc__ or "spatial tendon gate"))
