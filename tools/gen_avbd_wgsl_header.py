"""Generate DyAvbdSlangWgsl.h from avbd_kernels.slang (Slang -target wgsl + reflection).

Embeds the 12 portable AVBD WGSL shader strings plus Slang-reflected binding
slots and exact std140 uniform byte offsets so PxWebGpuCompute +
DyAvbdCudaPrediction never hardcode uniform offsets.

    python tools/gen_avbd_wgsl_header.py --slangc <path> --input <avbd_kernels.slang> --output <DyAvbdSlangWgsl.h>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

# Must match DyAvbdCudaPrediction.cpp Entry enum order (0..12).
ENTRY_ORDER = [
    ("avbdPredictRigidBatch", 0),
    ("avbdContactPredict", 1),
    ("avbdContactCondition", 2),
    ("avbdContactPrimal", 3),
    ("avbdContactDual", 4),
    ("avbdVelocityStart", 5),
    ("avbdVelocityPrepare", 6),
    ("avbdVelocityIslands", 7),
    ("avbdVelocityTiles", 8),
    ("avbdVelocityColor", 9),
    ("avbdVelocityCheck", 10),
    ("avbdVelocityGrid", 11),  # CUDA-only; excluded from WGSL
    ("avbdVelocityFinish", 12),
]

# Logical slot IDs shared with PxWebGpuCompute / DyAvbdCudaPrediction.
#   0..24  -> AvbdBuffers members (exact Abi order)
#   100    -> gAvbdPatches
#   101    -> gAvbdRowChunks
#   102    -> gAvbdGraphChunks
#   255    -> entryPointParams (var<uniform>)
VAR_TO_SLOT = {
    "gAvbd_input_0": 0,
    "gAvbd_output_0": 1,
    "gAvbd_rows_0": 2,
    "gAvbd_offsets_0": 3,
    "gAvbd_incidences_0": 4,
    "gAvbd_blocks_0": 5,
    "gAvbd_motion_0": 6,
    "gAvbd_metric_0": 7,
    "gAvbd_poses_0": 8,
    "gAvbd_dual_0": 9,
    "gAvbd_invalid_0": 10,
    "gAvbd_previous_0": 11,
    "gAvbd_next_0": 12,
    "gAvbd_limits_0": 13,
    "gAvbd_velocity_0": 14,
    "gAvbd_points_0": 15,
    "gAvbd_material_0": 16,
    "gAvbd_impulses_0": 17,
    "gAvbd_colorOffsets_0": 18,
    "gAvbd_materialOrder_0": 19,
    "gAvbd_islandOffsets_0": 20,
    "gAvbd_tileLanes_0": 21,
    "gAvbd_activeThrough_0": 22,
    "gAvbd_tiles_0": 23,
    "gAvbd_gridSync_0": 24,
    "gAvbdPatches_0": 100,
    "gAvbdRowChunks_0": 101,
    "gAvbdGraphChunks_0": 102,
}


def c_byte_array(name: str, text: str) -> str:
    data = text.encode("utf-8") + b"\0"
    hex_bytes = ",".join(f"0x{b:02x}" for b in data)
    return f"static const char {name}[] = {{{hex_bytes}}};\n"


def extract_uniform_layout(refl: dict, entry_name: str) -> dict:
    params = {}
    for ep in refl.get("entryPoints", []):
        if ep.get("name") == entry_name:
            for p in ep.get("parameters", []):
                b = p.get("binding") or {}
                if b.get("kind") == "uniform":
                    params[p["name"]] = (int(b["offset"]), int(b["size"]))
    # Map logical scalar order matching Push* payloads in DyAvbdCudaPrediction.cpp
    scalars = [0xffff, 0xffff, 0xffff, 0xffff]
    predict_gravity = 0xffff
    if entry_name == "avbdContactPredict":
        scalars[0] = params["count"][0]
        predict_gravity = params["gravity"][0]
        scalars[1] = params["patchCount"][0]
        scalars[2] = params["rowPatches"][0]
    elif entry_name == "avbdContactPrimal":
        scalars[0] = params["begin"][0]
        scalars[1] = params["count"][0]
    elif entry_name == "avbdVelocityColor":
        scalars[0] = params["begin"][0]
        scalars[1] = params["count"][0]
        scalars[2] = params["mode"][0]
        scalars[3] = params["sweep"][0]
    elif entry_name == "avbdVelocityCheck":
        scalars[0] = params["begin"][0]
        scalars[1] = params["count"][0]
        scalars[2] = params["phase"][0]
        scalars[3] = params["sweep"][0]
    elif entry_name == "avbdVelocityFinish":
        scalars[0] = params["bodies"][0]
        scalars[1] = params["rows"][0]
    elif entry_name != "avbdVelocityTiles":
        scalars[0] = params["count"][0]

    max_end = 0
    for off, sz in params.values():
        max_end = max(max_end, off + sz)
    max_end = max(32, (max_end + 15) & ~15)
    return {
        "uniformBytes": max_end,
        "uniformsOffset": params["uniforms"][0],
        "scalars": scalars,
        "predictGravityOffset": predict_gravity,
    }


def extract_bindings(code: str) -> list[tuple[int, int, int, int]]:
    rows = []
    for m in re.finditer(
        r"@binding\((\d+)\)\s+@group\((\d+)\)\s+var<(storage|uniform)(?:,\s*\w+)?>\s+(\w+)",
        code,
    ):
        b, g, kind, var = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        if kind == "uniform":
            rows.append((g, b, 255, 1))
        else:
            if var not in VAR_TO_SLOT:
                raise SystemExit(f"Unknown WGSL storage binding variable: {var}")
            rows.append((g, b, VAR_TO_SLOT[var], 0))
    rows.sort()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slangc", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out_lines = [
        "// Auto-generated by tools/gen_avbd_wgsl_header.py from avbd_kernels.slang.\n",
        "// Do not edit by hand.\n",
        "#ifndef DY_AVBD_SLANG_WGSL_H\n",
        "#define DY_AVBD_SLANG_WGSL_H\n\n",
        "#include <cstdint>\n\n",
        "struct AvbdWgslBindingMeta\n",
        "{\n",
        "\tuint8_t group;\n",
        "\tuint8_t binding;\n",
        "\tuint8_t slot;\n",
        "\tuint8_t isUniform;\n",
        "};\n\n",
        "struct AvbdWgslKernelMeta\n",
        "{\n",
        "\tconst char* entryName;\n",
        "\tconst char* wgslCode;\n",
        "\tconst AvbdWgslBindingMeta* bindings;\n",
        "\tuint32_t bindingCount;\n",
        "\tuint32_t uniformBytes;\n",
        "\tuint16_t uniformsOffset;\n",
        "\tuint16_t predictGravityOffset;\n",
        "\tuint16_t scalarOffsets[4];\n",
        "};\n\n",
    ]

    meta_entries = []
    with tempfile.TemporaryDirectory(prefix="avbd_wgsl_hdr_") as tmp:
        for name, _idx in ENTRY_ORDER:
            if name == "avbdVelocityGrid":
                meta_entries.append((name, "nullptr", "nullptr", 0, {
                    "uniformBytes": 0, "uniformsOffset": 0,
                    "predictGravityOffset": 0xffff, "scalars": [0xffff] * 4,
                }))
                continue
            wgsl_file = Path(tmp) / f"{name}.wgsl"
            refl_file = Path(tmp) / f"{name}.refl.json"
            res = subprocess.run(
                [
                    str(args.slangc), str(args.input),
                    "-target", "wgsl",
                    "-D", "AVBD_TARGET_WGSL=1",
                    "-D", "AVBD_TILE_THREAD_COUNT=256",
                    "-D", "AVBD_TILE_CAPACITY=256",
                    "-entry", name, "-stage", "compute",
                    "-o", str(wgsl_file),
                    "-reflection-json", str(refl_file),
                ],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            if res.returncode != 0:
                print(res.stdout, file=sys.stderr)
                return res.returncode
            code = wgsl_file.read_text(encoding="utf-8")
            refl = json.loads(refl_file.read_text(encoding="utf-8"))
            bindings = extract_bindings(code)
            uinfo = extract_uniform_layout(refl, name)

            arr_name = f"avbdWgslCode_{name}"
            b_name = f"avbdWgslBindings_{name}"
            out_lines.append(c_byte_array(arr_name, code))
            b_init = ", ".join(f"{{{g}u,{b}u,{s}u,{u}u}}" for (g, b, s, u) in bindings)
            out_lines.append(f"static const AvbdWgslBindingMeta {b_name}[] = {{{b_init}}};\n\n")
            meta_entries.append((name, arr_name, b_name, len(bindings), uinfo))

    out_lines.append("static const AvbdWgslKernelMeta gAvbdWgslKernels[] = {\n")
    for name, arr_name, b_name, b_cnt, uinfo in meta_entries:
        sc = ", ".join(f"{x}u" for x in uinfo["scalars"])
        out_lines.append(
            f'\t{{"{name}", {arr_name}, {b_name}, {b_cnt}u, {uinfo["uniformBytes"]}u, '
            f'{uinfo["uniformsOffset"]}u, {uinfo["predictGravityOffset"]}u, {{{sc}}}}},\n'
        )
    out_lines.append("};\n\n#endif // DY_AVBD_SLANG_WGSL_H\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(out_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
