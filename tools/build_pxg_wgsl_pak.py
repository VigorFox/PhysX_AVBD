"""Compile PhysXGpu Slang entries to WGSL and emit a dispatch manifest.

    python tools/build_pxg_wgsl_pak.py --out <dir> [--module gpucommon]

Produces, for every entry that Slang can lower to WGSL:
  <dir>/<module>_<entry>.wgsl   the shader module source
  <dir>/manifest.json           bindings + std140 uniform field offsets

`WebGpuCudaContext` reads the manifest to build bind groups and pack the
dynamic uniform block, so the host never guesses a binding index.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLANGC = ROOT / "physx" / "buildtools" / "slang" / "bin" / "slangc.exe"

MODULES = [
    "gpucommon",
    "gpubroadphase",
    "gpunarrowphase",
    "gpuarticulation",
    "gpusolver",
    "gpusimulationcontroller",
]

ENTRY_RE = re.compile(
    r'\[shader\("compute"\)\]\s*(?:\[[^\]]*\]\s*)*\[numthreads\(\s*([^)]+)\)\]\s*(?:\[[^\]]*\]\s*)*void\s+(\w+)\s*\(([^)]*)\)',
    re.S,
)
INC_RE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)
BOOL_PARAM_RE = re.compile(r'\bbool\s+(\w+)\b')
BINDING_RE = re.compile(
    r'@binding\((\d+)\)\s*@group\(0\)\s*var<(?:storage,\s*(\w+)|(uniform))>\s*(\w+)\s*:')
UNIFORM_STRUCT_RE = re.compile(
    r'struct\s+EntryPointParams_std140_0\s*\{(.*?)\};', re.S)
ALL_STRUCT_RE = re.compile(r'struct\s+(\w+)\s*\{([^}]*)\};', re.S)
FIELD_RE = re.compile(r'@align\((\d+)\)\s*(\w+)\s*:\s*([\w<>]+)')
WORKGROUP_RE = re.compile(r'@workgroup_size\(([^)]*)\)')
WG_UNIFORM_RE = re.compile(
    r'(fn pxgWgUniform_\d+\([^)]*\)\s*->\s*u32\s*\{.*?)workgroupBarrier\(\);\s*return pxgWgUniformScratch_0;\s*(\})',
    re.S,
)


def discover_targets(selected: list[str]) -> list[tuple[str, Path, str, set[str]]]:
    targets: list[tuple[str, Path, str, set[str]]] = []
    entry_index: dict[str, int] = {}
    for mod in selected:
        sdir = ROOT / "physx" / "source" / mod / "slang"
        for tu in sorted(sdir.glob("*_common.slang")):
            files = []
            visited_inc: set[Path] = set()
            stack = [tu.resolve()]
            while stack:
                p = stack.pop()
                if p in visited_inc or not p.exists():
                    continue
                visited_inc.add(p)
                body = p.read_text(encoding="utf-8", errors="replace")
                files.append((p, body))
                for inc in reversed(INC_RE.findall(body)):
                    ip = (p.parent / inc).resolve()
                    if ip.exists() and ip not in visited_inc:
                        stack.append(ip)
            for _path, body in files:
                for _wg, entry, args_str in ENTRY_RE.findall(body):
                    bparams = {p.rstrip("_") for p in BOOL_PARAM_RE.findall(args_str)}
                    if entry not in entry_index:
                        entry_index[entry] = len(targets)
                        targets.append((mod, tu, entry, set(bparams)))
                    else:
                        targets[entry_index[entry]][3].update(bparams)
    return targets


def _wgsl_type_size(ftype: str, struct_sizes: dict[str, int]) -> int:
    if ftype in struct_sizes:
        return struct_sizes[ftype]
    if ftype.startswith("vec2"):
        return 8
    if ftype.startswith("vec3"):
        return 12
    if ftype.startswith("vec4"):
        return 16
    return 4


def parse_manifest_entry(wgsl: str, bool_params: set[str] | None = None) -> dict:
    """Extract binding indices and std140 field offsets from emitted WGSL."""
    bindings = {}
    for idx, storageType, _uniform, var in BINDING_RE.findall(wgsl):
        bindings[var] = {
            "binding": int(idx),
            "kind": "storage" if storageType else "uniform",
            "type": storageType or "uniform",
        }
    struct_sizes: dict[str, int] = {}
    raw_struct_sizes: dict[str, int] = {}
    for sname, sbody in ALL_STRUCT_RE.findall(wgsl):
        if sname == "EntryPointParams_std140_0":
            continue
        off = 0
        max_align = 4
        for align, _fname, ftype in FIELD_RE.findall(sbody):
            a = int(align)
            max_align = max(max_align, a)
            off = (off + a - 1) // a * a + _wgsl_type_size(ftype, struct_sizes)
        raw_struct_sizes[sname] = off
        if sname.endswith("_std140_0"):
            max_align = max(max_align, 16)
        struct_sizes[sname] = (off + max_align - 1) // max_align * max_align

    fields = []
    m = UNIFORM_STRUCT_RE.search(wgsl)
    if m:
        offset = 0
        for align, fname, ftype in FIELD_RE.findall(m.group(1)):
            a = int(align)
            offset = (offset + a - 1) // a * a
            fsize = _wgsl_type_size(ftype, struct_sizes)
            copy_size = _wgsl_type_size(ftype, raw_struct_sizes)
            raw_name = fname.rsplit("_", 1)[0]
            if raw_name == "blockDimX":
                pkind = "blockDimX"
            elif raw_name == "blockDimY":
                pkind = "blockDimY"
            elif raw_name in ("gridDimX", "gridBlocks"):
                pkind = "gridDimX"
            elif raw_name == "groupDim":
                pkind = "groupDim"
            else:
                pkind = "user"
            is_bool = bool(bool_params and raw_name.rstrip("_") in bool_params)
            fields.append({
                "name": fname,
                "offset": offset,
                "size": copy_size,
                "type": ftype,
                "kind": pkind,
                "isBool": is_bool,
            })
            offset += fsize
        uniform_size = ((offset + 15) // 16 * 16) if offset > 0 else 0
    else:
        uniform_size = 0
    wg = WORKGROUP_RE.search(wgsl)
    workgroup = [int(x) for x in wg.group(1).split(",")] if wg else [1, 1, 1]
    arena = bindings.get("gPxgArena_0")
    atomic = bindings.get("gPxgArenaAtomic_0")
    uniform = bindings.get("entryPointParams_0")
    return {
        "bindings": bindings,
        "fields": fields,
        "uniformSize": uniform_size,
        "workgroup": workgroup,
        "arenaBinding": arena["binding"] if arena else -1,
        "atomicBinding": atomic["binding"] if atomic else -1,
        "uniformBinding": uniform["binding"] if uniform else -1,
    }


def compile_one(mod: str, tu: Path, entry: str, bool_params: set[str], out_dir: Path) -> dict | None:
    wgsl = out_dir / f"{mod}_{entry}.wgsl"
    wgsl.unlink(missing_ok=True)
    cmd = [
        str(SLANGC), str(tu),
        "-target", "wgsl",
        "-D", "PXG_NO_FLOAT_ATOMIC=1",
        "-D", "PXG_TARGET_WGSL=1",
        "-D", "PXG_WGSL=1",
        "-entry", entry,
        "-stage", "compute",
        "-disable-non-essential-validations",
        "-o", str(wgsl),
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, errors="replace")
    if r.returncode != 0 or not wgsl.exists() or wgsl.stat().st_size == 0:
        wgsl.unlink(missing_ok=True)
        return None
    src = wgsl.read_text(encoding="utf-8", errors="replace")
    if "ptr<," in src or re.search(r"\b(?:u64|i64)\b", src):
        wgsl.unlink(missing_ok=True)
        return None
    src_rw, n_rw = WG_UNIFORM_RE.subn(
        r"\1return workgroupUniformLoad(&(pxgWgUniformScratch_0));\n\2", src
    )
    if n_rw:
        src = src_rw
        wgsl.write_text(src, encoding="utf-8")
    meta = parse_manifest_entry(src, bool_params)
    meta.update({"module": mod, "entry": entry, "wgsl": wgsl.name})
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--module", action="append", choices=MODULES)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if not SLANGC.exists():
        print(f"missing {SLANGC}; run tools/fetch_slang.py", file=sys.stderr)
        return 2

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = args.module or MODULES
    for mod in selected:
        for stale in out_dir.glob(f"{mod}_*.wgsl"):
            stale.unlink(missing_ok=True)
    targets = discover_targets(selected)
    print(f"[WGSL_PAK] entries={len(targets)} out={out_dir}")

    entries: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(compile_one, m, tu, e, bp, out_dir) for m, tu, e, bp in targets]
        for fut in as_completed(futs):
            meta = fut.result()
            if meta:
                entries.append(meta)
    entries.sort(key=lambda e: (e["module"], e["entry"]))
    manifest = {"version": 1, "entries": entries}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[WGSL_PAK] RESULT {len(entries)}/{len(targets)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
