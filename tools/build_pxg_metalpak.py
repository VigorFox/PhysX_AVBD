"""Compile all PhysXGpu Slang compute TUs into a single PMTL Metal binary bundle.

    python tools/build_pxg_metalpak.py --out path/to/pxg_kernels.metalpak [--compile-metallib | --msl-only]

Compiles all *_common.slang TUs across gpucommon, gpubroadphase, gpunarrowphase,
gpuarticulation, gpusolver, and gpusimulationcontroller with -target metal,
rewrites the synthetic gPxgNumWorkgroupsX uniform into Metal's native
[[threadgroups_per_grid]] builtin (supporting both direct and indirect compute
dispatches), normalizes EntryPointParams to [[buffer(0)]], and packs all blobs
(either precompiled .metallib via xcrun metal/metallib on macOS, or patched MSL
UTF-8 source for cross-platform builds) + reflected Metal parameter layouts into
one self-contained PMTL binary.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_pxg_spvpak import (  # noqa: E402
    ALLOW_1X1X1_KERNELS,
    collect_constants,
    compute_tu_dep_hash,
    discover_tus,
    load_runtime_kernel_names,
)

PMTL_MAGIC = 0x4C544D50  # 'PMTL'
PMTL_VERSION = 1

BLOB_MSL = 0
BLOB_METALLIB = 1
TU_FLAG_USES_SIMDGROUP = 1 << 0

PARAM_USER = 0
PARAM_BLOCK_DIM_X = 1
PARAM_BLOCK_DIM_Y = 2
PARAM_GRID_DIM_X = 3
PARAM_GROUP_DIM_3 = 4
FLAG_BOOL = 1

PATCH_REV = "metal3-v3-fma"

_RE_GP_CONST_PTR = re.compile(r"\b(GlobalParams_\w+)\s+constant\*")
_RE_GP_KERNEL_PARAM = re.compile(
    r",\s*(GlobalParams_\w+)\s+constant\*\s+(globalParams_\d+)\s*\[\[buffer\(0\)\]\]"
)
_RE_GP_KERNEL_ONLY_PARAM = re.compile(
    r"\(\s*(GlobalParams_\w+)\s+constant\*\s+(globalParams_\d+)\s*\[\[buffer\(0\)\]\]"
)
_RE_EP_BUF1 = re.compile(r"(EntryPointParams_\w+\s+constant\*\s+entryPointParams_\d+\s*)\[\[buffer\(1\)\]\]")
_RE_KERNEL_BODY_OPEN = re.compile(r"(\[\[kernel\]\]\s+void\s+\w+\s*\([^{]*\{)", re.S)


def find_slangc() -> Path:
    env_p = os.environ.get("SLANGC")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    exe_name = "slangc.exe" if os.name == "nt" else "slangc"
    local = ROOT / "physx" / "buildtools" / "slang" / "bin" / exe_name
    if local.is_file():
        return local
    found = shutil.which(exe_name) or shutil.which("slangc")
    if found:
        return Path(found)
    return local


def _xcrun_env(developer_dir: str | None) -> dict[str, str] | None:
    if not developer_dir:
        return None
    env = dict(os.environ)
    env["DEVELOPER_DIR"] = developer_dir
    return env


def detect_metal_toolchain() -> tuple[str | None, str, str | None]:
    """Return (xcrun_path, metal_std, developer_dir) on macOS when Apple's Metal CLI toolchain exists."""
    if platform.system() != "Darwin":
        return None, "metal3.0", None
    xcrun = shutil.which("xcrun")
    if not xcrun:
        return None, "metal3.0", None

    candidates: list[str | None] = [None]
    env_dev = os.environ.get("DEVELOPER_DIR")
    if env_dev and Path(env_dev).is_dir():
        candidates.append(env_dev)
    for app_dev in (
        "/Applications/Xcode.app/Contents/Developer",
        "/Applications/Xcode-beta.app/Contents/Developer",
    ):
        if Path(app_dev).is_dir() and app_dev not in candidates:
            candidates.append(app_dev)

    for dev_dir in candidates:
        env = _xcrun_env(dev_dir)
        try:
            r = subprocess.run(
                [xcrun, "-sdk", "macosx", "-find", "metal"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, env=env,
            )
            r2 = subprocess.run(
                [xcrun, "-sdk", "macosx", "-find", "metallib"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, env=env,
            )
            if r.returncode == 0 and r2.returncode == 0:
                ver = subprocess.run(
                    [xcrun, "-sdk", "macosx", "metal", "--version"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15, env=env,
                )
                std = "metal3.1" if (
                    "32023" in ver.stdout or "32024" in ver.stdout or "32025" in ver.stdout
                    or "32026" in ver.stdout or "metal3.1" in ver.stdout or "Apple metal version 32" in ver.stdout
                ) else "metal3.0"
                return xcrun, std, dev_dir
        except Exception:
            continue
    return None, "metal3.0", None


def patch_msl_for_metal3(msl: str, ep_name: str) -> tuple[str, int]:
    """Deterministically rewrite Slang Metal output for Apple Silicon Metal 3.x:
    1. Replace GlobalParams_N (gPxgNumWorkgroupsX) [[buffer(0)]] with Metal's
       hardware [[threadgroups_per_grid]] builtin so direct AND indirect
       dispatches read the exact threadgroup count with zero extra buffers.
    2. Normalize EntryPointParams_N [[buffer(1)]] -> [[buffer(0)]].
    3. Strip mem_flags::mem_threadgroup_imageblock from compute barriers.
    4. Sanity-audit against unsupported FP64 / 64-bit atomics / spirv_asm.
    """
    out = msl

    # 1. Strip tile-shader-only imageblock barrier flag in compute kernels.
    out = out.replace(" | mem_flags::mem_threadgroup_imageblock", "")
    out = out.replace("mem_flags::mem_threadgroup_imageblock | ", "")

    # 2. Rewrite GlobalParams_N (synthetic gPxgNumWorkgroupsX) -> [[threadgroups_per_grid]].
    gp_match = _RE_GP_KERNEL_PARAM.search(out)
    gp_only = False
    if not gp_match:
        gp_match = _RE_GP_KERNEL_ONLY_PARAM.search(out)
        gp_only = gp_match is not None

    if gp_match:
        gp_type = gp_match.group(1)
        gp_var = gp_match.group(2)
        if gp_only:
            out = _RE_GP_KERNEL_ONLY_PARAM.sub(
                "(uint3 _pxg_tgs [[threadgroups_per_grid]]", out, count=1
            )
        else:
            out = _RE_GP_KERNEL_PARAM.sub(
                ", uint3 _pxg_tgs [[threadgroups_per_grid]]", out, count=1
            )
        # Switch GlobalParams_N constant* -> GlobalParams_N thread* (in KernelContext & helpers)
        out = _RE_GP_CONST_PTR.sub(r"\1 thread*", out)

        # Inject thread-local GlobalParams_N initialized from _pxg_tgs.x at kernel entry.
        inject = (
            f"\n    thread {gp_type} _pxg_gp_val = {{ _pxg_tgs.x }};\n"
            f"    thread {gp_type}* {gp_var} = &_pxg_gp_val;\n"
        )
        m_open = _RE_KERNEL_BODY_OPEN.search(out)
        if not m_open:
            raise RuntimeError(f"Failed to locate [[kernel]] body open in {ep_name}")
        pos = m_open.end()
        out = out[:pos] + inject + out[pos:]

    # 3. Normalize EntryPointParams binding slot [[buffer(1)]] -> [[buffer(0)]].
    out = _RE_EP_BUF1.sub(r"\1[[buffer(0)]]", out)

    # 4. Static safety audits.
    if re.search(r"\bdouble\b", out):
        raise RuntimeError(f"{ep_name}: forbidden FP64 'double' in Metal MSL")
    if re.search(r"\batomic_u?long\b", out):
        raise RuntimeError(f"{ep_name}: unsupported 64-bit atomic_ulong/atomic_long in Metal 3.0 MSL")
    if re.search(r"\batomic_\w+\s+thread\s*\*", out):
        raise RuntimeError(f"{ep_name}: atomic on thread-local stack copy (vector-element &vec.x bug) in Metal MSL")
    if "[[buffer(1)]]" in out:
        raise RuntimeError(f"{ep_name}: unexpected residual [[buffer(1)]] after normalization")
    if re.search(r"\bGlobalParams_\d+\s+constant\*", out):
        raise RuntimeError(f"{ep_name}: unpatched GlobalParams constant* remaining")

    tu_flags = TU_FLAG_USES_SIMDGROUP if (
        "simd_" in out or "thread_index_in_simdgroup" in out
    ) else 0
    return out, tu_flags


def compile_msl_to_metallib(
    xcrun: str,
    metal_std: str,
    developer_dir: str | None,
    msl_path: Path,
    air_path: Path,
    lib_path: Path,
    ep_name: str,
) -> bytes:
    env = _xcrun_env(developer_dir)
    cmd_air = [
        xcrun, "-sdk", "macosx", "metal",
        f"-std={metal_std}",
        "-fno-fast-math",
        "-ffp-contract=fast",
        "-Wno-unused-variable",
        "-Wno-unused-parameter",
        "-c", str(msl_path),
        "-o", str(air_path),
    ]
    r1 = subprocess.run(cmd_air, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    if r1.returncode != 0:
        raise RuntimeError(f"xcrun metal failed for {ep_name}:\n{r1.stdout}")

    cmd_lib = [xcrun, "-sdk", "macosx", "metallib", str(air_path), "-o", str(lib_path)]
    r2 = subprocess.run(cmd_lib, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    if r2.returncode != 0:
        raise RuntimeError(f"xcrun metallib failed for {ep_name}:\n{r2.stdout}")
    return lib_path.read_bytes()


def compile_single_entry(
    task_idx: int,
    slangc: Path,
    mod: str,
    tu: Path,
    ep_name: str,
    wg_dims: tuple[int, int, int],
    dep_hash: str,
    cache_dir: Path,
    xcrun: str | None,
    metal_std: str,
    developer_dir: str | None,
) -> tuple[int, tuple[bytes, int, int, list[dict]]]:
    mode_tag = f"lib-{metal_std}" if xcrun else "msl"
    key = hashlib.sha256(
        (dep_hash + "|" + ep_name + "|" + PATCH_REV + "|" + mode_tag).encode("utf-8")
    ).hexdigest()[:12]

    msl_path = cache_dir / f"{ep_name}_{key}.metal"
    air_path = cache_dir / f"{ep_name}_{key}.air"
    lib_path = cache_dir / f"{ep_name}_{key}.metallib"
    json_path = cache_dir / f"{ep_name}_{key}.json"
    meta_path = cache_dir / f"{ep_name}_{key}.meta"

    blob_format = BLOB_METALLIB if xcrun else BLOB_MSL
    blob_path = lib_path if xcrun else msl_path

    if not (meta_path.exists() and blob_path.exists() and json_path.exists()):
        raw_msl = cache_dir / f"{ep_name}_{key}.raw.metal"
        cmd = [
            str(slangc),
            str(tu),
            "-target", "metal",
            "-ignore-capabilities",
            "-fp-mode", "precise",
            "-DPXG_TARGET_METAL=1",
            "-DPXG_WGSL=0",
            "-DPXG_NO_FLOAT_ATOMIC=0",
            "-entry", ep_name,
            "-stage", "compute",
            "-o", str(raw_msl),
            "-reflection-json", str(json_path),
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"slangc -target metal failed for {tu} entry {ep_name}:\n{r.stdout}")

        patched_msl, tu_flags = patch_msl_for_metal3(raw_msl.read_text(encoding="utf-8"), ep_name)
        msl_path.write_text(patched_msl, encoding="utf-8")
        raw_msl.unlink(missing_ok=True)

        if xcrun:
            compile_msl_to_metallib(xcrun, metal_std, developer_dir, msl_path, air_path, lib_path, ep_name)
            air_path.unlink(missing_ok=True)

        meta_path.write_text(json.dumps({"flags": tu_flags, "format": blob_format}), encoding="ascii")

    meta = json.loads(meta_path.read_text(encoding="ascii"))
    tu_flags = int(meta["flags"])
    blob_bytes = blob_path.read_bytes()

    refl = json.loads(json_path.read_text(encoding="utf-8"))
    parsed_eps = []
    for ep in refl.get("entryPoints", []):
        name = ep["name"]
        if name != ep_name:
            continue
        user_idx = 0
        params_meta = []
        max_end = 0
        for p in ep.get("scope", {}).get("parameters", []):
            b = p.get("binding", {})
            if b.get("kind") != "uniform":
                continue
            off = int(b["offset"])
            sz = int(b["size"])
            max_end = max(max_end, off + sz)
            pname = p.get("name", "")
            ptype = p.get("type", {})
            flags = FLAG_BOOL if (ptype.get("kind") == "scalar" and ptype.get("scalarType") == "bool") else 0
            if pname == "blockDimX":
                kind, uid = PARAM_BLOCK_DIM_X, 0
            elif pname == "blockDimY":
                kind, uid = PARAM_BLOCK_DIM_Y, 0
            elif pname in ("gridDimX", "gridBlocks"):
                kind, uid = PARAM_GRID_DIM_X, 0
            elif pname == "groupDim":
                kind, uid = PARAM_GROUP_DIM_3, 0
            else:
                kind, uid = PARAM_USER, user_idx
                user_idx += 1
            params_meta.append((off, sz, kind, flags, uid))

        tgs = ep.get("threadGroupSize")
        refl_wg = (int(tgs[0]), int(tgs[1]), int(tgs[2])) if (tgs and len(tgs) == 3) else wg_dims
        if refl_wg == (1, 1, 1) and ep_name not in ALLOW_1X1X1_KERNELS:
            raise RuntimeError(
                f"{mod}/{tu.name}:{ep_name} compiled to Metal threadGroupSize (1, 1, 1)"
            )
        if refl_wg[0] * refl_wg[1] * refl_wg[2] > 1024:
            raise RuntimeError(
                f"{mod}/{tu.name}:{ep_name} threadGroupSize {refl_wg} exceeds Metal 1024 thread limit"
            )
        parsed_eps.append({
            "name": name,
            "paramBytes": max_end,
            "wg": refl_wg,
            "params": params_meta,
            "entryBufIndex": 0,  # Always normalized to [[buffer(0)]]
        })
    if len(parsed_eps) != 1:
        raise RuntimeError(f"expected 1 reflected entry for {ep_name} in {json_path}, got {len(parsed_eps)}")
    return task_idx, (blob_bytes, blob_format, tu_flags, parsed_eps)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Output .metalpak path")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Intermediate Metal cache dir")
    parser.add_argument("--compile-metallib", action="store_true",
                        help="Require xcrun metal/metallib to precompile AIR .metallib binaries (macOS)")
    parser.add_argument("--msl-only", action="store_true",
                        help="Pack patched MSL source even on macOS (skip xcrun metal/metallib)")
    parser.add_argument("--metal-std", default=None,
                        help="Override Apple metal compiler -std= version (e.g. metal3.0, metal3.1)")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    slangc = find_slangc()
    if not slangc.exists():
        raise SystemExit(
            f"missing slangc ({slangc}). Run 'python3 tools/fetch_slang.py' first."
        )

    xcrun = None
    metal_std = args.metal_std or "metal3.0"
    developer_dir = None
    skip_metallib = args.msl_only or os.environ.get("PXG_METALPAK_NO_METALLIB", "0") in ("1", "true", "TRUE")
    if not skip_metallib:
        det_xcrun, det_std, det_dev = detect_metal_toolchain()
        if det_xcrun:
            xcrun = det_xcrun
            metal_std = args.metal_std or det_std
            developer_dir = det_dev
        elif args.compile_metallib:
            raise SystemExit("--compile-metallib requested, but xcrun metal/metallib was not found")

    allowed = load_runtime_kernel_names()
    consts = collect_constants()
    tus = discover_tus(allowed, consts)

    cache_dir = args.cache_dir or (args.out.parent / "metal_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    work_items = []
    for mod, tu, eps in tus:
        dep_hash = compute_tu_dep_hash(tu)
        for ep_name, wg_dims in eps:
            work_items.append((mod, tu, ep_name, wg_dims, dep_hash))

    flat_chunks: list[tuple[bytes, int, int, list[dict]]] = [None] * len(work_items)  # type: ignore
    errors: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [
            (ep_name, pool.submit(
                compile_single_entry,
                idx, slangc, mod, tu, ep_name, wg_dims, dep_hash, cache_dir, xcrun, metal_std, developer_dir
            ))
            for idx, (mod, tu, ep_name, wg_dims, dep_hash) in enumerate(work_items)
        ]
        for ep_name, fut in futs:
            try:
                idx, chunk = fut.result()
                flat_chunks[idx] = chunk
            except Exception as exc:
                errors.append((ep_name, str(exc)))
    if errors:
        print(f"build_pxg_metalpak: {len(errors)}/{len(work_items)} kernels failed:", file=sys.stderr)
        for ep_name, msg in errors:
            print(f"\n--- FAIL: {ep_name} ---\n{msg}", file=sys.stderr)
        raise SystemExit(1)

    tu_table = bytearray()
    blob_data = bytearray()
    entry_table = bytearray()
    param_table = bytearray()
    strings_blob = bytearray()

    param_cursor = 0
    entry_count = 0
    simd_count = 0
    for packed_tu_idx, (blob_b, blob_fmt, tu_flags, eps) in enumerate(flat_chunks):
        if tu_flags & TU_FLAG_USES_SIMDGROUP:
            simd_count += 1
        # 4-byte align each blob so dispatch_data / aligned loads stay clean.
        while len(blob_data) & 3:
            blob_data += b"\x00"
        tu_table += struct.pack("<IIHH", len(blob_data), len(blob_b), blob_fmt, tu_flags)
        blob_data += blob_b
        # Null-terminate MSL source blobs for zero-copy C-string safety.
        if blob_fmt == BLOB_MSL:
            blob_data += b"\x00"
        for ep in eps:
            name_off = len(strings_blob)
            strings_blob += ep["name"].encode("ascii") + b"\x00"
            pstart = param_cursor
            for off, sz, kind, flags, uid in ep["params"]:
                param_table += struct.pack("<HHBBH", off, sz, kind, flags, uid)
                param_cursor += 1
            entry_table += struct.pack(
                "<IHHHHHHIHH",
                name_off,
                packed_tu_idx,
                ep["paramBytes"],
                ep["wg"][0],
                ep["wg"][1],
                ep["wg"][2],
                len(ep["params"]),
                pstart,
                ep["entryBufIndex"],
                0,
            )
            entry_count += 1

    while len(strings_blob) & 3:
        strings_blob += b"\x00"

    header_size = 48  # 12 * uint32
    tus_off = header_size
    entries_off = tus_off + len(tu_table)
    params_off = entries_off + len(entry_table)
    strings_off = params_off + len(param_table)
    blob_off = strings_off + len(strings_blob)

    header = struct.pack(
        "<12I",
        PMTL_MAGIC,
        PMTL_VERSION,
        len(flat_chunks),
        entry_count,
        param_cursor,
        tus_off,
        entries_off,
        params_off,
        strings_off,
        len(strings_blob),
        blob_off,
        len(blob_data),
    )

    pak_bytes = header + tu_table + entry_table + param_table + strings_blob + blob_data
    if not args.out.exists() or args.out.read_bytes() != pak_bytes:
        args.out.write_bytes(pak_bytes)

    fmt_label = f"metallib({metal_std})" if xcrun else "msl"
    print(
        f"Built {args.out}: format={fmt_label} TUs={len(flat_chunks)} entries={entry_count}/{len(allowed)} "
        f"params={param_cursor} simdTUs={simd_count} size={len(pak_bytes) / 1024 / 1024:.2f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
