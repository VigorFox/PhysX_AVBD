#!/usr/bin/env python3
"""Run the R2 3-way CPU joint compile/writeback differential probe (serial vs parallel vs small-island)."""
from run_avbd_ogc_certificate_probe import ROOT, run_probe


if __name__ == "__main__":
    raise SystemExit(run_probe(
        ROOT / "tools/avbd_joint_compile_diff_probe.cpp",
        libraries=("PhysXExtensions_static_64.lib", "PhysXPvdSDK_static_64.lib",
                   "PhysX_64.lib", "PhysXCommon_64.lib", "PhysXCooking_64.lib")))
