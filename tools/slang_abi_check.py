"""Compare the Slang AVBD ABI against the PhysX host structs.

Slang's reflection JSON reports the layout it will emit for the CUDA target.
The probe executable prints sizeof/offsetof for the matching PhysX structs.
Any mismatch is a hard error: the 16-byte AvbdInputChunk patch contract and
the by-value AvbdContactStepView kernel argument both depend on it.

    python tools/slang_abi_check.py --slangc physx/buildtools/slang/bin/slangc.exe \
        --probe physx/compiler/vc17win64/sdk_source_bin/checked/avbd_slang_abi.exe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SLANG_DIR = ROOT / "physx" / "source" / "lowleveldynamics" / "src" / "avbd" / "slang"

ENTRIES = [
    "avbdPredictRigidBatch", "avbdContactPredict", "avbdContactCondition", "avbdContactPrimal",
    "avbdContactDual", "avbdVelocityStart", "avbdVelocityPrepare", "avbdVelocityIslands",
    "avbdVelocityTiles", "avbdVelocityColor", "avbdVelocityCheck", "avbdVelocityGrid",
    "avbdVelocityFinish",
]

# Slang struct name -> PhysX struct name. The probe prints the PhysX names.
# AvbdMaterialResidual only lives in registers, so it never crosses the ABI.
# AvbdContactStepView is the reference CUDA ABI; the portable ABI reaches the
# same layouts through the `AvbdBuffers` parameter block, whose element types
# are the PhysX structs below.
STRUCTS = [
    "AvbdPredictionInput", "AvbdVelocityLimits", "AvbdInertialMotion", "AvbdInertialMetric",
    "AvbdPredictionResult", "AvbdDeviceDual", "AvbdDeviceHistory", "AvbdVelocityPair",
    "AvbdVelocityTile", "AvbdVelocityAxis", "AvbdVelocityPoint", "AvbdDeviceContact",
    "AvbdInputChunk", "AvbdInputPatch", "AvbdMaterialRow",
]


def reflection(slangc: Path, work: Path, target: str = "cuda") -> dict:
    args = [str(slangc), str(SLANG_DIR / "avbd_kernels.slang"), "-target", target]
    if target == "wgsl":
        args += ["-D", "AVBD_TARGET_WGSL=1", "-D", "AVBD_TILE_THREAD_COUNT=256", "-D", "AVBD_TILE_CAPACITY=256"]
        target_entries = [e for e in ENTRIES if e != "avbdVelocityGrid"]
        out_file = work / "avbd_kernels.wgsl"
    else:
        target_entries = ENTRIES
        out_file = work / "avbd_kernels.cu"
    for entry in target_entries:
        args += ["-entry", entry, "-stage", "compute"]
    args += ["-o", str(out_file), "-reflection-json", str(work / "reflection.json")]
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        print(result.stdout, file=sys.stderr)
        raise SystemExit(f"slangc failed with {result.returncode}")
    return json.loads((work / "reflection.json").read_text())


def collect_structs(reflection_json: dict) -> dict:
    """Walk entry point parameters and record every reachable struct layout."""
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
        if kind == "parameterBlock":
            eb = type_info.get("elementVarLayout") or {}
            visit(eb.get("typeLayout") or type_info.get("elementType"))
            return
        if kind == "resource":
            visit(type_info.get("resultType"))
            return
        if kind != "struct":
            return
        name = type_info["name"]
        if name in layouts:
            return
        fields = {}
        for field in type_info.get("fields", []):
            binding = field.get("binding") or {}
            if "offset" in binding and "size" in binding:
                fields[field["name"]] = (binding["offset"], binding["size"])
            visit(field.get("type"))
        sizes = type_info.get("sizes") or []
        # Slang reports the end of the last field; C++ rounds the struct to its
        # alignment. For WGSL/SPIR-V prefer the non-uniform (std430) size entry.
        total = None
        if sizes:
            chosen = next((s for s in sizes if s.get("kind") != "uniform"), sizes[0])
            align = chosen.get("alignment", 4)
            total = (chosen["value"] + align - 1) // align * align
        if fields:
            layouts[name] = {"size": total, "fields": fields}

    for entry in reflection_json.get("entryPoints", []):
        for parameter in entry.get("scope", {}).get("parameters", []):
            visit(parameter["type"])
    # The portable ABI addresses every buffer through `ParameterBlock gAvbd`,
    # so the layouts sit behind a global parameter rather than an entry one.
    for parameter in reflection_json.get("parameters", []):
        visit(parameter.get("type"))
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


def check_target(slangc: Path, sizes: dict, fields: dict, target: str) -> list[str]:
    with tempfile.TemporaryDirectory(prefix=f"avbd_slang_abi_{target}_") as directory:
        layouts = collect_structs(reflection(slangc, Path(directory), target))

    failures = []
    for name in STRUCTS:
        if name not in layouts:
            failures.append(f"{name}: missing from {target} Slang reflection")
            continue
        if name not in sizes:
            failures.append(f"{name}: missing from host probe")
            continue
        slang, host = layouts[name], sizes[name]
        if slang["size"] != host:
            failures.append(f"[{target}] {name}: size slang={slang['size']} host={host}")
        for field, (offset, size) in slang["fields"].items():
            host_field = fields.get(name, {}).get(field)
            if host_field is None:
                failures.append(f"[{target}] {name}.{field}: missing from host probe")
                continue
            host_offset, host_size = host_field
            if offset != host_offset:
                failures.append(f"[{target}] {name}.{field}: offset slang={offset} host={host_offset}")
            if size != host_size:
                failures.append(f"[{target}] {name}.{field}: size slang={size} host={host_size}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slangc", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--target", choices=("cuda", "wgsl", "all"), default="cuda")
    args = parser.parse_args()

    sizes, fields = host_layout(args.probe.resolve())
    targets = ("cuda", "wgsl") if args.target == "all" else (args.target,)

    failures: list[str] = []
    for t in targets:
        failures.extend(check_target(args.slangc.resolve(), sizes, fields, t))

    if failures:
        print("Slang AVBD ABI mismatch:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    print(f"Slang AVBD ABI ({'+'.join(targets)}) matches the host for {len(STRUCTS)} structs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
