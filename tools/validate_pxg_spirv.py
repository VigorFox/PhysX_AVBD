"""Validate all non-AVBD PhysXGpu Slang kernels for Vulkan 1.2 SPIR-V compliance.

    python tools/validate_pxg_spirv.py [--module gpucommon] [--no-f32-atomic] [--jobs 8]

Checks every `[shader("compute")]` entry across the 6 `PhysXGpu` Slang modules:
  1. `slangc -target spirv -fp-mode precise` succeeds.
  2. `spirv-val --target-env vulkan1.2` exits 0.
  3. Zero `Float64` capability / `double` operations (Intel UHD 770 safe).
  4. Zero `AtomicFloat32AddEXT` capability when `--no-f32-atomic` is set.
  5. Static `Workgroup` shared memory <= 32768 bytes per entry.
  6. Zero `GroupMemoryBarrier()` hazards remaining in module `.slang` sources.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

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

MAX_WORKGROUP_BYTES = 32768

# SPIR-V opcodes & enums
OP_EXTENSION = 10
OP_CAPABILITY = 17
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_TYPE_MATRIX = 24
OP_TYPE_ARRAY = 28
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_CONSTANT = 43
OP_VARIABLE = 59
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
CAP_FLOAT64 = 10
CAP_ATOMIC_F32_ADD_EXT = 6033
SC_WORKGROUP = 4
DEC_ARRAY_STRIDE = 6
DEC_OFFSET = 35

ENTRY_RE = re.compile(r'\[shader\("compute"\)\]\s*(?:\[[^\]]*\]\s*)*void\s+(\w+)\s*\(')
INC_RE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)


def find_vulkan_tool(name: str, explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("VULKAN_SDK"):
        candidates.append(Path(os.environ["VULKAN_SDK"]))
    sdk_root = Path(r"C:\VulkanSDK")
    if sdk_root.is_dir():
        for entry in sorted(sdk_root.iterdir(), reverse=True):
            if entry.is_dir():
                candidates.append(entry)
    for base in candidates:
        for sub in (base / "Bin" / name, base / "bin" / name, base / name):
            if sub.exists():
                return sub
    raise SystemExit(f"{name} not found; install Vulkan SDK or set VULKAN_SDK / --vulkan-sdk")


def align_up(v: int, align: int) -> int:
    return (v + align - 1) & ~(align - 1) if align > 1 else v


def inspect_spirv_binary(data: bytes) -> dict:
    """Parse SPIR-V binary words to extract capabilities, extensions, and Workgroup shared memory bytes."""
    words = struct.unpack_from(f"<{len(data) // 4}I", data)
    caps: set[int] = set()
    exts: set[str] = set()
    types: dict[int, tuple] = {}
    consts: dict[int, int] = {}
    array_strides: dict[int, int] = {}
    member_offsets: dict[tuple[int, int], int] = {}
    wg_vars: list[int] = []

    i = 5  # Skip 5-word SPIR-V header
    while i < len(words):
        hdr = words[i]
        wc = hdr >> 16
        op = hdr & 0xFFFF
        if wc == 0:
            break
        ops = words[i + 1 : i + wc]
        if op == OP_CAPABILITY and len(ops) >= 1:
            caps.add(ops[0])
        elif op == OP_EXTENSION and len(ops) >= 1:
            raw = struct.pack(f"<{len(ops)}I", *ops)
            exts.add(raw.split(b"\x00", 1)[0].decode("ascii", "replace"))
        elif op == OP_DECORATE and len(ops) >= 3 and ops[1] == DEC_ARRAY_STRIDE:
            array_strides[ops[0]] = ops[2]
        elif op == OP_MEMBER_DECORATE and len(ops) >= 4 and ops[2] == DEC_OFFSET:
            member_offsets[(ops[0], ops[1])] = ops[3]
        elif op == OP_TYPE_BOOL and len(ops) >= 1:
            types[ops[0]] = ("bool",)
        elif op == OP_TYPE_INT and len(ops) >= 2:
            types[ops[0]] = ("int", ops[1] // 8)
        elif op == OP_TYPE_FLOAT and len(ops) >= 2:
            types[ops[0]] = ("float", ops[1] // 8)
        elif op == OP_TYPE_VECTOR and len(ops) >= 3:
            types[ops[0]] = ("vec", ops[1], ops[2])
        elif op == OP_TYPE_MATRIX and len(ops) >= 3:
            types[ops[0]] = ("mat", ops[1], ops[2])
        elif op == OP_TYPE_ARRAY and len(ops) >= 3:
            types[ops[0]] = ("arr", ops[1], ops[2])
        elif op == OP_TYPE_STRUCT and len(ops) >= 1:
            types[ops[0]] = ("struct", list(ops[1:]))
        elif op == OP_TYPE_POINTER and len(ops) >= 3:
            types[ops[0]] = ("ptr", ops[1], ops[2])
        elif op == OP_CONSTANT and len(ops) >= 3:
            # Determine scalar bitwidth
            consts[ops[1]] = ops[2]
        elif op == OP_VARIABLE and len(ops) >= 3 and ops[2] == SC_WORKGROUP:
            wg_vars.append(ops[0])
        i += wc

    def sizeof_align(tid: int) -> tuple[int, int]:
        t = types.get(tid)
        if not t:
            return (4, 4)
        k = t[0]
        if k == "bool":
            return (4, 4)
        if k in ("int", "float"):
            sz = max(1, t[1])
            return (sz, sz)
        if k == "vec":
            esz, eal = sizeof_align(t[1])
            cnt = t[2]
            va = eal * (4 if cnt == 3 else cnt)
            return (esz * cnt, va)
        if k == "mat":
            csz, cal = sizeof_align(t[1])
            return (csz * t[2], cal)
        if k == "arr":
            esz, eal = sizeof_align(t[1])
            stride = array_strides.get(tid, align_up(esz, eal))
            cnt = consts.get(t[2], 0)
            return (stride * cnt, eal)
        if k == "struct":
            members = t[1]
            if not members:
                return (0, 1)
            cur = 0
            max_al = 1
            for idx, m in enumerate(members):
                msz, mal = sizeof_align(m)
                max_al = max(max_al, mal)
                off = member_offsets.get((tid, idx), align_up(cur, mal))
                cur = off + msz
            return (align_up(cur, max_al), max_al)
        return (4, 4)

    wg_bytes = 0
    for ptid in wg_vars:
        pt = types.get(ptid)
        if pt and pt[0] == "ptr" and pt[1] == SC_WORKGROUP:
            sz, al = sizeof_align(pt[2])
            wg_bytes = align_up(wg_bytes, al) + sz

    return {
        "has_f64": CAP_FLOAT64 in caps,
        "has_atomic_f32_ext": CAP_ATOMIC_F32_ADD_EXT in caps or "SPV_EXT_shader_atomic_float_add" in exts,
        "wg_bytes": wg_bytes,
    }


def discover_targets(selected_modules: list[str]) -> list[tuple[str, Path, str]]:
    """Return list of (module, common_tu_path, entry_name) owned directly by each *_common.slang."""
    targets: list[tuple[str, Path, str]] = []
    seen_entries: set[str] = set()
    for mod in selected_modules:
        sdir = ROOT / "physx" / "source" / mod / "slang"
        for tu in sorted(sdir.glob("*_common.slang")):
            tu_text = tu.read_text(encoding="utf-8", errors="replace")
            for entry in ENTRY_RE.findall(tu_text):
                if entry not in seen_entries:
                    seen_entries.add(entry)
                    targets.append((mod, tu, entry))
            for inc in INC_RE.findall(tu_text):
                inc_path = (tu.parent / inc).resolve()
                if not inc_path.exists():
                    continue
                inc_text = inc_path.read_text(encoding="utf-8", errors="replace")
                for entry in ENTRY_RE.findall(inc_text):
                    if entry not in seen_entries:
                        seen_entries.add(entry)
                        targets.append((mod, tu, entry))
    return targets


def check_group_memory_barriers(selected_modules: list[str]) -> list[str]:
    hits: list[str] = []
    for mod in selected_modules:
        sdir = ROOT / "physx" / "source" / mod / "slang"
        for f in sorted(sdir.glob("*.slang")):
            for lineno, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                code = line.split("//", 1)[0]
                if "GroupMemoryBarrier()" in code:
                    hits.append(f"{f.relative_to(ROOT)}:{lineno}: {line.strip()}")
    return hits


def validate_one(
    idx: int,
    mod: str,
    tu: Path,
    entry: str,
    spirv_val: Path,
    tmp_dir: Path,
    no_f32_atomic: bool,
) -> dict:
    out_spv = tmp_dir / f"{idx}_{mod}_{entry}.spv"
    cmd = [
        str(SLANGC),
        str(tu),
        "-target", "spirv",
        "-fp-mode", "precise",
    ]
    if no_f32_atomic:
        cmd += ["-DPXG_NO_FLOAT_ATOMIC=1"]
    cmd += [
        "-fvk-use-entrypoint-name",
        "-entry", entry,
        "-stage", "compute",
        "-o", str(out_spv),
    ]
    res = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        first_err = next((l for l in res.stdout.splitlines() if "error" in l.lower()), res.stdout[:200])
        return {"mod": mod, "tu": tu.name, "entry": entry, "ok": False, "stage": "slangc", "err": first_err}

    val = subprocess.run(
        [str(spirv_val), "--target-env", "vulkan1.2", str(out_spv)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    info = inspect_spirv_binary(out_spv.read_bytes())
    errs: list[str] = []
    if val.returncode != 0:
        errs.append(("spirv-val", val.stdout.strip().splitlines()[:3]))
    if info["has_f64"]:
        errs.append(("float64", ["Uses Float64 capability"]))
    if no_f32_atomic and info["has_atomic_f32_ext"]:
        errs.append(("atomic_f32", ["Uses AtomicFloat32AddEXT despite PXG_NO_FLOAT_ATOMIC=1"]))
    if info["wg_bytes"] > MAX_WORKGROUP_BYTES:
        errs.append(("shared_mem", [f"Workgroup shared memory {info['wg_bytes']} B > {MAX_WORKGROUP_BYTES} B"]))

    if errs:
        return {
            "mod": mod,
            "tu": tu.name,
            "entry": entry,
            "ok": False,
            "stage": errs[0][0],
            "err": " | ".join(errs[0][1]),
            "all_errs": errs,
            "info": info,
        }
    return {"mod": mod, "tu": tu.name, "entry": entry, "ok": True, "info": info}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vulkan-sdk", default=None)
    parser.add_argument("--module", action="append", choices=MODULES, default=None)
    parser.add_argument("--no-f32-atomic", action="store_true")
    parser.add_argument("--allow-gmb", action="store_true", help="Report GroupMemoryBarrier() without failing gate")
    parser.add_argument("--jobs", type=int, default=max(4, min(16, os.cpu_count() or 8)))
    parser.add_argument("--dump-all", action="store_true")
    args = parser.parse_args()

    selected = args.module or MODULES
    spirv_val = find_vulkan_tool("spirv-val.exe", args.vulkan_sdk)
    targets = discover_targets(selected)
    gmb_hits = check_group_memory_barriers(selected)
    print(f"spirv-val: {spirv_val}")
    print(f"targets: {len(targets)} entries across {selected} (no_f32_atomic={args.no_f32_atomic})")
    print(f"GroupMemoryBarrier() sites in selected .slang files: {len(gmb_hits)}")

    results = []
    with tempfile.TemporaryDirectory(prefix="pxg_spirv_") as tmp:
        tmp_dir = Path(tmp)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [
                pool.submit(validate_one, i, m, tu, ent, spirv_val, tmp_dir, args.no_f32_atomic)
                for i, (m, tu, ent) in enumerate(targets)
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

    results.sort(key=lambda r: (MODULES.index(r["mod"]), r["tu"], r["entry"]))
    passed = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]

    by_mod = defaultdict(lambda: [0, 0])
    for r in results:
        by_mod[r["mod"]][0 if r["ok"] else 1] += 1

    print("\nPer-module summary (PASS / FAIL):")
    for m in selected:
        p, f = by_mod[m]
        print(f"  {m:24s}: {p:3d} PASS / {f:3d} FAIL")

    max_wg = sorted(((r.get("info", {}).get("wg_bytes", 0), r["mod"], r["entry"]) for r in results), reverse=True)[:5]
    print("\nTop shared memory (Workgroup bytes):")
    for b, m, e in max_wg:
        print(f"  {b:6d} B  {m}/{e}")

    if failed:
        print(f"\nFailure breakdown ({len(failed)} failed):")
        cats = Counter()
        for r in failed:
            msg = r["err"]
            short = re.sub(r"%[\w]+", "%id", msg).splitlines()[0][:140]
            cats[(r["mod"], r["stage"], short)] += 1
        for (m, st, sh), cnt in cats.most_common():
            print(f"  [{cnt:3d}] {m} ({st}): {sh}")
        if args.dump_all:
            print("\nAll failing entries:")
            for r in failed:
                print(f"  FAIL {r['mod']}/{r['tu']}:{r['entry']} [{r['stage']}]: {r['err']}")

    gmb_fail = bool(gmb_hits) and not args.allow_gmb
    if gmb_hits and args.allow_gmb:
        print("(Note: --allow-gmb set; GroupMemoryBarrier() hazards noted above)")
    elif gmb_hits:
        print("\nFailing on remaining GroupMemoryBarrier() sites:")
        for h in gmb_hits[:40]:
            print(f"  {h}")

    if failed or gmb_fail:
        print(f"\nRESULT FAIL ({len(passed)}/{len(results)} SPIR-V passed, {len(gmb_hits)} GMB hazards)")
        return 1
    print(f"\nRESULT PASS ({len(passed)}/{len(results)} SPIR-V validated clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
