#!/usr/bin/env python3
"""Run SnippetCustomGeometryCollision through the hidden headless launcher."""

from custom_geometry_contact_runner import (
    CustomGeometryContactConfig,
    main,
)


CONFIG = CustomGeometryContactConfig(
    executable="SnippetCustomGeometryCollision_64.exe",
    snippet="SnippetCustomGeometryCollision",
    output_tag="CUSTOM_GEOMETRY_COLLISION",
    cases=("falling", "sliding", "impact"),
)


if __name__ == "__main__":
    raise SystemExit(main(CONFIG, description=__doc__ or "custom geometry collision gate"))
