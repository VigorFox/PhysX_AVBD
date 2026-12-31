#!/usr/bin/env python3
"""Run SnippetCustomGeometry voxel-contact coverage headlessly."""

from custom_geometry_contact_runner import (
    CustomGeometryContactConfig,
    main,
)


CONFIG = CustomGeometryContactConfig(
    executable="SnippetCustomGeometry_64.exe",
    snippet="SnippetCustomGeometry",
    output_tag="CUSTOM_GEOMETRY",
    cases=("drop", "impact"),
)


if __name__ == "__main__":
    raise SystemExit(main(CONFIG, description=__doc__ or "custom geometry gate"))
