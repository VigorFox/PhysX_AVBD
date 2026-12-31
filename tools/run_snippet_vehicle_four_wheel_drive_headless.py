#!/usr/bin/env python3
"""Run the SnippetVehicleFourWheelDrive command-cycle headless gate."""

from vehicle_command_cycle_runner import (
    VehicleCommandCycleConfig,
    main,
)


def _validate_four_wheel(
    fields: dict[str, str], errors: list[str], completed: int
) -> None:
    if int(fields["fourWheelDifferentialFrames"]) <= completed // 2:
        errors.append("four-wheel differential was not sustained")
    for key in ("clutchEngagedFrames",):
        if int(fields[key]) <= 0:
            errors.append(f"{key} did not witness activity")
    shift_expected = int(fields["automaticShiftExpected"])
    gear_changes = int(fields["gearChanges"])
    minimum_gear = int(fields["minimumGear"])
    maximum_gear = int(fields["maximumGear"])
    if shift_expected not in (0, 1):
        errors.append("automaticShiftExpected is not boolean")
    elif shift_expected:
        if gear_changes <= 0 or maximum_gear <= minimum_gear:
            errors.append("eligible automatic gearbox did not advance")
    elif gear_changes or maximum_gear != minimum_gear:
        errors.append("automatic gearbox shifted below its threshold")


CONFIG = VehicleCommandCycleConfig(
    executable="SnippetVehicleFourWheelDrive_64.exe",
    snippet="SnippetVehicleFourWheelDrive",
    output_tag="VEHICLE_FOUR_WHEEL_DRIVE",
    vehicle_files=("Base.json", "EngineDrive.json"),
    extra_required={"drivetrainNonFinite": "0"},
    extra_numeric_fields=(
        "maxEngineSpeed",
        "maxClutchSlip",
        "maxDifferentialRatioError",
        "firstUpshiftThreshold",
    ),
    extra_integer_fields=(
        "fourWheelDifferentialFrames",
        "clutchEngagedFrames",
        "gearChanges",
        "minimumGear",
        "maximumGear",
        "automaticShiftExpected",
    ),
    extra_repeat_exact=(
        "fourWheelDifferentialFrames",
        "clutchEngagedFrames",
        "gearChanges",
        "minimumGear",
        "maximumGear",
        "automaticShiftExpected",
    ),
    extra_repeat_numeric=(
        "maxEngineSpeed",
        "maxClutchSlip",
        "maxDifferentialRatioError",
        "firstUpshiftThreshold",
    ),
    extra_validator=_validate_four_wheel,
    extra_execution_fields=(("maxEngineSpeed", "Engine"),),
)


if __name__ == "__main__":
    raise SystemExit(
        main(CONFIG, description=__doc__ or "vehicle command-cycle gate")
    )
