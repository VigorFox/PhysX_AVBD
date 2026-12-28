#!/usr/bin/env python3
"""Run the R4 shared Full/Embedded joint math operator differential probe."""
from run_avbd_ogc_certificate_probe import ROOT, run_probe


if __name__ == "__main__":
    raise SystemExit(run_probe(ROOT / "tools/avbd_embedded_math_diff_probe.cpp"))
