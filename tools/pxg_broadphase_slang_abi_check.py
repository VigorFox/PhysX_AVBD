"""Compare the Slang gpubroadphase ABI against the PhysX host structs.

Mirrors tools/pxg_slang_abi_check.py for the gpubroadphase GPU module. Any
offset or size difference is a hard error: the kernel argument structs are
passed by value through the driver API.

    python tools/pxg_broadphase_slang_abi_check.py --slangc physx/buildtools/slang/bin/slangc.exe \
        --probe physx/compiler/vc17win64/sdk_gpu_source_bin/checked/pxg_broadphase_slang_abi.exe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SLANG_DIR = ROOT / "physx" / "source" / "gpubroadphase" / "slang"

ENTRIES = [
    "translateAABBsLaunch", "markRemovedPairsLaunch", "markRemovedPairsProjectionsLaunch",
    "markCreatedPairsLaunch", "initializeSapBox1DLaunch", "markUpdatedPairsLaunch",
    "markUpdatedPairsLaunch2",
    "computeEndPtsHistogram", "outputEndPtsHistogram", "createRegionsKernel",
    "computeStartRegionsHistogram", "outputStartRegionsHistogram",
    "computeRegionsHistogram", "outputRegionsHistogram",
    "writeOutStartAndActiveRegionHistogram", "computeStartAndActiveRegionHistogram",
    "outputOrderedActiveRegionHistogram",
    "writeOutOverlapChecksForInsertedBoundsRegionsHistogram",
    "computeOverlapChecksForRegionsHistogram", "outputOverlapChecksForRegionHistogram",
    "performIncrementalSAP", "generateFoundPairsForNewBoundsRegion", "clearNewFlagLaunch",
    "computeIncrementalComparisonHistograms_Stage1", "computeIncrementalComparisonHistograms_Stage2",
    "initializeRadixRanks", "updateHandles",
    "accumulateReportsStage_1", "accumulateReportsStage_2", "copyReports", "bpSignalComplete",
    "updateDirtyAggregate", "clearDirtyAggregates", "markAggregateBoundsUpdatedBitmap",
    "updateAggregateBounds", "sortAndUpdateAggregateProjections", "doSelfCollision",
    "doAggPairCollisions", "aggCopyReports",
    "addAggPairsStage1", "addAggPairsStage2",
    "removeAggPairsStage1", "removeAggPairsStage2", "removeAggPairsStage3",
    "markAddedAndDeletedAggregatedBounds",
]

STRUCTS = [
    "PxgVec3", "PxgBounds3", "PxgSapBox1D", "PxgIntegerAABB", "PxgHandleRegion",
    "PxgIntegerRegion", "PxgBroadPhasePair", "PxgVolumeData", "PxgFreeBufferList",
    "PxgAggregate", "PxgAggregatePair", "PxgBroadPhaseDesc", "PxgAggregateDesc",
]


def reflection(slangc: Path, work: Path) -> dict:
    args = [str(slangc), str(SLANG_DIR / "pxg_broadphase_common.slang"), "-target", "cuda"]
    for entry in ENTRIES:
        args += ["-entry", entry, "-stage", "compute"]
    args += ["-o", str(work / "pxg_broadphase_common.cu"),
             "-reflection-json", str(work / "reflection.json")]
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        print(result.stdout, file=sys.stderr)
        raise SystemExit(f"slangc failed with {result.returncode}")
    return json.loads((work / "reflection.json").read_text())


def collect_structs(reflection_json: dict) -> dict:
    layouts: dict[str, dict] = {}

    def visit(type_info):
        if not isinstance(type_info, dict):
            return
        kind = type_info.get("kind")
        if kind == "pointer":
            visit(type_info.get("valueType"))
            return
        if kind == "array":
            visit(type_info.get("elementType"))
            return
        if kind != "struct":
            return
        name = type_info["name"]
        if name in layouts:
            return
        fields = {}
        for field in type_info.get("fields", []):
            fields[field["name"]] = (field["binding"]["offset"], field["binding"]["size"])
        sizes = type_info.get("sizes") or []
        total = None
        if sizes:
            total = (sizes[0]["value"] + sizes[0]["alignment"] - 1) // sizes[0]["alignment"] * sizes[0]["alignment"]
        layouts[name] = {"size": total, "fields": fields}
        for field in type_info.get("fields", []):
            visit(field["type"])

    for entry in reflection_json.get("entryPoints", []):
        for parameter in entry.get("scope", {}).get("parameters", []):
            visit(parameter["type"])
    return layouts


def host_layout(probe: Path) -> tuple[dict, dict]:
    result = subprocess.run([str(probe)], text=True, stdout=subprocess.PIPE, check=True)
    sizes, fields = {}, {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "struct":
            sizes[parts[1]] = int(parts[2])
        elif parts[0] == "field":
            fields.setdefault(parts[1], {})[parts[2]] = (int(parts[3]), int(parts[4]))
    return sizes, fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slangc", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="pxg_bp_slang_abi_") as directory:
        layouts = collect_structs(reflection(args.slangc.resolve(), Path(directory)))
    sizes, fields = host_layout(args.probe.resolve())

    failures = []
    for name in STRUCTS:
        if name not in layouts:
            failures.append(f"{name}: missing from Slang reflection")
            continue
        if name not in sizes:
            failures.append(f"{name}: missing from host probe")
            continue
        slang, host = layouts[name], sizes[name]
        if slang["size"] != host:
            failures.append(f"{name}: size slang={slang['size']} host={host}")
        for field, (offset, size) in slang["fields"].items():
            host_field = fields.get(name, {}).get(field)
            if host_field is None:
                failures.append(f"{name}.{field}: missing from host probe")
                continue
            host_offset, host_size = host_field
            if offset != host_offset:
                failures.append(f"{name}.{field}: offset slang={offset} host={host_offset}")
            if size != host_size:
                failures.append(f"{name}.{field}: size slang={size} host={host_size}")

    if failures:
        print("Slang gpubroadphase ABI mismatch:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    print(f"Slang gpubroadphase ABI matches the host for {len(STRUCTS)} structs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
