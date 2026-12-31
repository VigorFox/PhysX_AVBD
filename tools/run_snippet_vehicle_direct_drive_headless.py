#!/usr/bin/env python3
"""Run the SnippetVehicleDirectDrive command-cycle headless gate."""

from vehicle_command_cycle_runner import (
    VehicleCommandCycleConfig,
    main,
)


CONFIG = VehicleCommandCycleConfig(
    executable="SnippetVehicleDirectDrive_64.exe",
    snippet="SnippetVehicleDirectDrive",
    output_tag="VEHICLE_DIRECT_DRIVE",
    vehicle_files=("Base.json", "DirectDrive.json"),
)


if __name__ == "__main__":
    raise SystemExit(
        main(CONFIG, description=__doc__ or "vehicle command-cycle gate")
    )
