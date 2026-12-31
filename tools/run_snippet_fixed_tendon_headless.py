#!/usr/bin/env python3
"""Run the SnippetFixedTendon failure-first or acceptance matrix headlessly."""

from tendon_runner import TendonConfig, main


CONFIG = TendonConfig(
    executable="SnippetFixedTendon_64.exe",
    snippet="SnippetFixedTendon",
    output_tag="FIXED_TENDON",
    cases=("drive-a", "offset-actuation"),
    required_fields={
        "coefficientA": "1",
        "coefficientB": "-1",
        "offsetBase": "0.200000003",
        "stiffness": "5000",
        "damping": "100",
        "responseSamples": "420",
    },
)


if __name__ == "__main__":
    raise SystemExit(main(CONFIG, description=__doc__ or "fixed tendon gate"))
