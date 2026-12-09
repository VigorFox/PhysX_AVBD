"""Compile every PhysXGpu Slang compute entry to WGSL and classify failures.

    python tools/validate_pxg_wgsl.py [--module gpucommon] [--jobs 8] [--keep-ok]

Gate M3 inventory: official PhysXGpu kernels still take raw T* / uint64_t, which
Slang cannot lower to valid WGSL. This script records the exact slangc diagnostic
per entry so the portable-ABI / mega-arena rewrite can be scored.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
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

ENTRY_RE = re.compile(
    r'\[shader\("compute"\)\]\s*(?:\[[^\]]*\]\s*)*\[numthreads\(\s*([^)]+)\)\]\s*(?:\[[^\]]*\]\s*)*void\s+(\w+)\s*\(',
    re.S,
)
INC_RE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)

# Collapse slangc diagnostics into a few buckets the rewrite can target.
BUCKETS = (
    ("raw_ptr", re.compile(r"ptr<|pointer|T\*|cannot lower.*pointer|unexpected type.*ptr", re.I)),
    ("uint64", re.compile(r"u64|uint64|int64|i64", re.I)),
    ("groupshared_ptr", re.compile(r"groupshared|workgroup.*address|E36107", re.I)),
    ("atomic_float", re.compile(r"atomic.*float|float.*atomic|InterlockedAdd.*float", re.I)),
    ("texture", re.compile(r"tex3D|Texture3D|sampler", re.I)),
    ("subgroup", re.compile(r"subgroup|WaveActive|WaveShuffle", re.I)),
)


def discover_targets(selected: list[str]) -> list[tuple[str, Path, str]]:
    targets: list[tuple[str, Path, str]] = []
    seen: set[str] = set()
    for mod in selected:
        sdir = ROOT / "physx" / "source" / mod / "slang"
        for tu in sorted(sdir.glob("*_common.slang")):
            text = tu.read_text(encoding="utf-8", errors="replace")
            files = [(tu, text)]
            for inc in INC_RE.findall(text):
                ip = (tu.parent / inc).resolve()
                if ip.exists():
                    files.append((ip, ip.read_text(encoding="utf-8", errors="replace")))
            for _path, body in files:
                for _wg, entry in ENTRY_RE.findall(body):
                    if entry not in seen:
                        seen.add(entry)
                        targets.append((mod, tu, entry))
    return targets


def classify(stderr: str) -> str:
    for name, pat in BUCKETS:
        if pat.search(stderr):
            return name
    if not stderr.strip():
        return "empty"
    return "other"


def compile_one(mod: str, tu: Path, entry: str, out_dir: Path) -> dict:
    wgsl = out_dir / f"{mod}_{entry}.wgsl"
    cmd = [
        str(SLANGC),
        str(tu),
        "-target", "wgsl",
        "-D", "PXG_NO_FLOAT_ATOMIC=1",
        "-D", "PXG_TARGET_WGSL=1",
        "-D", "PXG_WGSL=1",
        "-entry", entry,
        "-stage", "compute",
        # IR validation rejects "may be uninitialized on some paths", which is a
        # warning for every other target and does not affect the emitted WGSL.
        "-disable-non-essential-validations",
        "-o", str(wgsl),
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    compiled = r.returncode == 0 and wgsl.exists() and wgsl.stat().st_size > 0
    src = r.stdout or ""
    # slangc can exit 0 while emitting tokens that are not valid WGSL
    # (`ptr<,` for a surviving pointer, `u64`/`i64` without shader-int64).
    # build_pxg_wgsl_pak.py rejects those, so the honest count must too.
    invalid = ""
    if compiled:
        text = wgsl.read_text(encoding="utf-8", errors="replace")
        reasons = []
        if "ptr<," in text:
            reasons.append("ptr<,")
        if re.search(r"\b(?:u64|i64)\b", text):
            reasons.append("u64/i64")
        invalid = "+".join(reasons)
    ok = compiled and not invalid
    return {
        "mod": mod,
        "tu": str(tu.relative_to(ROOT)),
        "entry": entry,
        "ok": ok,
        "compiled": compiled,
        "code": r.returncode,
        "bucket": "ok" if ok else ("invalid_wgsl" if invalid else classify(src)),
        "log": (f"invalid WGSL: {invalid}" if invalid else src[-1500:]),
        "bytes": wgsl.stat().st_size if compiled else 0,
    }


def check_spirv(selected: list[str]) -> int:
    """Compile each TU once for SPIR-V, i.e. the non-WGSL path.

    Slang type-checks every function in the TU regardless of the entry point,
    so a WGSL-only helper that sits outside ``#if PXG_WGSL`` breaks the CUDA /
    SPIR-V build while the WGSL build stays green. Compiling one entry per TU
    catches that class of regression.
    """
    failures = 0
    for mod in selected:
        sdir = ROOT / "physx" / "source" / mod / "slang"
        for tu in sorted(sdir.glob("*_common.slang")):
            targets = [e for m, t, e in discover_targets([mod]) if t == tu]
            if not targets:
                continue
            entry = targets[0]
            out = Path(tempfile.mkdtemp(prefix="pxg_spv_")) / f"{mod}.spv"
            r = subprocess.run(
                [str(SLANGC), str(tu), "-target", "spirv", "-entry", entry,
                 "-stage", "compute", "-o", str(out)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            )
            ok = r.returncode == 0 and out.exists() and out.stat().st_size > 0
            print(f"SPIRV_{'OK' if ok else 'FAIL'} {mod} {tu.name} ({entry})")
            if not ok:
                failures += 1
                print((r.stdout or "")[-800:])
    print(f"[WGSL] SPIRV RESULT {failures} failing TU(s)")
    return failures


def run_pipeline_gate(pak_dir: Path, entries: list[str], device: str) -> tuple[int, dict[str, bool]]:
    """Create a real shader module + compute pipeline for every entry.

    `slangc` exits 0 for kernels it lowers to `ptr<, T>`, which is not valid
    WGSL, so the compiler's exit code alone is a false green. Returns
    (ok_count, {entry: ok}).
    """
    exe = ROOT / "tools" / "run_pxg_wgsl_validate.py"
    if not exe.exists():
        return 0, {}
    r = subprocess.run(
        [sys.executable, str(exe), "--pak-dir", str(pak_dir), "--device", device, *entries],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace",
    )
    status: dict[str, bool] = {}
    for line in r.stdout.splitlines():
        if line.startswith("PIPELINE_OK "):
            status[line.split(" ", 1)[1]] = True
        elif line.startswith("PIPELINE_FAIL "):
            status[line.split(" ", 1)[1]] = False
    return sum(1 for v in status.values() if v), status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--module", action="append", choices=MODULES)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--keep-ok", action="store_true", help="Print PASS rows as well as failures")
    ap.add_argument("--pipelines", action="store_true",
                    help="Also create a real wgpu-native pipeline for every entry (Gate W0)")
    ap.add_argument("--device", default="0", help="WebGPU adapter index for --pipelines")
    ap.add_argument("--spirv", action="store_true",
                    help="Also compile every TU for SPIR-V (the non-WGSL path)")
    args = ap.parse_args()
    if not SLANGC.exists():
        print(f"missing {SLANGC}; run tools/fetch_slang.py", file=sys.stderr)
        return 2
    selected = args.module or MODULES
    if args.spirv:
        return 1 if check_spirv(selected) else 0
    targets = discover_targets(selected)
    print(f"[WGSL] slangc={SLANGC}")
    print(f"[WGSL] entries={len(targets)} modules={','.join(selected)}")

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="pxg_wgsl_") as tmp:
        out_dir = Path(tmp)
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = [pool.submit(compile_one, m, tu, e, out_dir) for m, tu, e in targets]
            for fut in as_completed(futs):
                results.append(fut.result())

    results.sort(key=lambda r: (r["mod"], r["entry"]))
    by_mod: dict[str, Counter] = defaultdict(Counter)
    by_bucket: Counter = Counter()
    n_ok = 0
    for row in results:
        by_mod[row["mod"]][row["bucket"]] += 1
        by_bucket[row["bucket"]] += 1
        if row["ok"]:
            n_ok += 1
            if args.keep_ok:
                print(f"PASS {row['mod']} {row['entry']} {row['bytes']}B")
        else:
            first = next((ln.strip() for ln in row["log"].splitlines() if ln.strip()), "(no log)")
            print(f"FAIL {row['mod']} {row['entry']} [{row['bucket']}] {first[:180]}")

    print("\n[WGSL] by module (ok / fail):")
    for mod in selected:
        c = by_mod[mod]
        total = sum(c.values())
        print(f"  {mod:24s}  {c['ok']:4d} / {total - c['ok']:4d}   {dict(c)}")
    n_compiled = sum(1 for row in results if row["compiled"])
    print(f"\n[WGSL] buckets: {dict(by_bucket)}")
    print(f"[WGSL] COMPILE {n_compiled}/{len(results)} slangc exit 0")
    print(f"[WGSL] RESULT {n_ok}/{len(results)} valid WGSL")

    if args.pipelines:
        compiled = [r for r in results if r["ok"]]
        pak_dir = Path(tempfile.mkdtemp(prefix="pxg_wgsl_pak_"))
        try:
            subprocess.run(
                [sys.executable, str(ROOT / "tools" / "build_pxg_wgsl_pak.py"),
                 "--out", str(pak_dir), "--jobs", str(args.jobs)]
                + [a for m in (args.module or MODULES) for a in ("--module", m)],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace",
            )
            names = [r["entry"] for r in compiled]
            n_pipe, status = run_pipeline_gate(pak_dir, names, args.device)
            for r in compiled:
                if status.get(r["entry"]) is False:
                    print(f"PIPELINE_FAIL {r['mod']} {r['entry']} (invalid WGSL)")
            print(f"[WGSL] RESULT {n_pipe}/{len(results)} pipelines")
        finally:
            import shutil
            shutil.rmtree(pak_dir, ignore_errors=True)
        return 0 if n_pipe == len(results) else 1

    # Inventory is the first M3 deliverable; a non-zero fail count is expected
    # until the portable ABI rewrite lands. Exit 0 so CI can snapshot the table.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
