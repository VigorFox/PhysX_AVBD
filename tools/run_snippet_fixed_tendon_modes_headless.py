#!/usr/bin/env python3
"""Run branch, linear-axis and limit FixedTendon modes without UI."""

from tendon_modes_runner import ModeFixture, TendonModesConfig, main


_COMMON = {
    "topology": "branch",
    "tendonJointCount": "3",
    "coefficientA": "1",
    "reciprocalA": "1",
    "coefficientB": "-1",
    "reciprocalB": "-1",
    "offsetBase": "0.200000003",
    "stiffness": "5000",
    "damping": "100",
    "limitStiffness": "0",
    "lowLimit": "3.40282347e+38",
    "highLimit": "-3.40282347e+38",
    "responseSamples": "420",
}


CONFIG = TendonModesConfig(
    executable="SnippetFixedTendon_64.exe",
    snippet="SnippetFixedTendon",
    output_tag="FIXED_TENDON_MODE",
    fixtures=(
        ModeFixture(
            name="branch-angular-drive-a",
            case_name="drive-a",
            cli_args={"tendon-mode": "branch-angular"},
            required_fields={
                **_COMMON,
                "tendonMode": "branch-angular",
                "axis": "swing2",
            },
        ),
        ModeFixture(
            name="branch-angular-drive-b",
            case_name="drive-b",
            cli_args={"tendon-mode": "branch-angular"},
            required_fields={
                **_COMMON,
                "tendonMode": "branch-angular",
                "axis": "swing2",
            },
        ),
        ModeFixture(
            name="branch-linear-drive-a",
            case_name="drive-a",
            cli_args={"tendon-mode": "branch-linear"},
            required_fields={
                **_COMMON,
                "tendonMode": "branch-linear",
                "axis": "x",
            },
        ),
        ModeFixture(
            name="branch-linear-drive-b",
            case_name="drive-b",
            cli_args={"tendon-mode": "branch-linear"},
            required_fields={
                **_COMMON,
                "tendonMode": "branch-linear",
                "axis": "x",
            },
        ),
        ModeFixture(
            name="branch-limit-angular-drive-a",
            case_name="drive-a",
            cli_args={"tendon-mode": "branch-limit-angular"},
            required_fields={
                **_COMMON,
                "tendonMode": "branch-limit-angular",
                "axis": "swing2",
                "offsetBase": "0",
                "stiffness": "0",
                "damping": "0",
                "limitStiffness": "5000",
                "lowLimit": "-0.200000003",
                "highLimit": "0.200000003",
            },
        ),
        ModeFixture(
            name="branch-limit-angular-drive-b",
            case_name="drive-b",
            cli_args={"tendon-mode": "branch-limit-angular"},
            required_fields={
                **_COMMON,
                "tendonMode": "branch-limit-angular",
                "axis": "swing2",
                "offsetBase": "0",
                "stiffness": "0",
                "damping": "0",
                "limitStiffness": "5000",
                "lowLimit": "-0.200000003",
                "highLimit": "0.200000003",
            },
        ),
    ),
    allowed_failure_reasons=frozenset(
        {
            "missing_coupled_response",
            "tendon_limit_error",
            "wrong_coupling_direction",
        }
    ),
)


if __name__ == "__main__":
    raise SystemExit(main(CONFIG, description=__doc__ or "FixedTendon modes"))
