"""Compile all PhysXGpu Slang compute TUs into a single PSPV binary bundle.

    python tools/build_pxg_spvpak.py --out path/to/pxg_kernels.spvpak [--rc path/to/pxg_kernels_spvpak.rc] [--validate]

Compiles all *_common.slang TUs across gpucommon, gpubroadphase, gpunarrowphase,
gpuarticulation, gpusolver, and gpusimulationcontroller with -target spirv and
-DPXG_NO_FLOAT_ATOMIC=1, inspects Slang reflection JSON to extract push-constant
parameter layouts (including synthetic blockDim/gridDim metadata), and packs all
SPIR-V blobs and entry metadata into one self-contained PSPV binary.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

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

PSPV_MAGIC = 0x56505350
PSPV_VERSION = 1

PARAM_USER = 0
PARAM_BLOCK_DIM_X = 1
PARAM_BLOCK_DIM_Y = 2
PARAM_GRID_DIM_X = 3
PARAM_GROUP_DIM_3 = 4
FLAG_BOOL = 1
MAX_TU_WORKGROUP_BYTES = 32768
ALLOW_1X1X1_KERNELS = {
    "clampMaxValue",
    "clampMaxValues",
    "bpSignalComplete",
    "bvhComputeTotalInvEdges",
    "ps_diffuseParticleCopy",
}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_pxg_spirv import inspect_spirv_binary  # noqa: E402

_SPV_MAGIC = 0x07230203
_OP_UNDEF = 1
_OP_EXT_INST_IMPORT = 11
_OP_EXECUTION_MODE = 16
_OP_CAPABILITY = 17
_OP_TYPE_VOID = 19
_OP_TYPE_INT = 21
_OP_TYPE_POINTER = 32
_OP_TYPE_FORWARD_POINTER = 39
_OP_CONSTANT = 43
_OP_FUNCTION = 54
_OP_FUNCTION_PARAMETER = 55
_OP_VARIABLE = 59
_OP_LOAD = 61
_OP_ACCESS_CHAIN = 65
_OP_PTR_ACCESS_CHAIN = 67
_OP_DECORATE = 71
_OP_COMPOSITE_CONSTRUCT = 80
_OP_COMPOSITE_EXTRACT = 81
_OP_UCONVERT = 113
_OP_SCONVERT = 114
_OP_CONVERT_PTR_TO_U = 117
_OP_CONVERT_U_TO_PTR = 120
_OP_BITCAST = 124
_OP_IADD = 128
_OP_IMUL = 132
_OP_UDIV = 134
_OP_UMOD = 137
_OP_LINE = 8
_OP_NO_LINE = 317
_CAP_INT64 = 11
_SC_PHYSICAL_STORAGE_BUFFER = 5349

_TYPE_CONST_VAR_OPS = {
    _OP_UNDEF,
    _OP_TYPE_VOID, 20, _OP_TYPE_INT, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    _OP_TYPE_POINTER, 33, 34, 35, 36, 37, 38, _OP_TYPE_FORWARD_POINTER,
    41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 52, _OP_VARIABLE,
}
_PRE_FUNC_META_OPS = {
    17, 10, 11, 14, 15, 16, 331, 7, 8, 5, 6, 330, 317,
    71, 72, 73, 74, 75, 332, 5632, 5633,
}
_NO_RESULT_FUNC_OPS = {
    0, 3, 4, 5, 6, 7, 8, 10, 14, 15, 16, 17, 56, 62, 63, 64,
    71, 72, 74, 75, 224, 225, 226, 227, 228, 242, 246, 247, 248,
    249, 250, 251, 252, 253, 254, 255, 256, 317, 331, 332, 5632, 5633,
}


def _spv_decl_refs(op: int, words: list[int]) -> tuple[int | None, int | None, list[int]]:
    if 19 <= op <= 38:
        res = words[1] if len(words) > 1 else None
        if op == _OP_TYPE_POINTER:
            refs = [words[3]] if len(words) > 3 else []
        elif op in (_OP_TYPE_VOID, 20, _OP_TYPE_INT, 22):
            refs = []
        elif op in (23, 24, 25):
            refs = [words[2]]
        elif op == 28:
            refs = words[2:4]
        elif op == 29:
            refs = words[2:3]
        elif op in (30, 33):
            refs = list(words[2:])
        else:
            refs = []
        return res, None, refs
    if op in (41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 52):
        tid, res = words[1], words[2]
        refs = [tid]
        if op in (44, 51):
            refs.extend(words[3:])
        elif op == 52:
            refs.extend(words[4:])
        return res, tid, refs
    if op == _OP_VARIABLE:
        return words[2], words[1], [words[1]] + (list(words[4:]) if len(words) > 4 else [])
    if op == _OP_UNDEF:
        return words[2], words[1], [words[1]]
    if op == _OP_EXT_INST_IMPORT:
        return words[1], None, []
    return None, None, []


def _spirv_local_size(spv_bytes: bytes) -> tuple[int, int, int] | None:
    words = struct.unpack("<" + "I" * (len(spv_bytes) // 4), spv_bytes)
    k = 5
    while k < len(words):
        wc = words[k] >> 16
        op = words[k] & 0xFFFF
        if op == _OP_FUNCTION:
            break
        if op == _OP_EXECUTION_MODE and wc >= 6 and words[k + 2] == 17:
            return (words[k + 3], words[k + 4], words[k + 5])
        k += wc
    return None


def patch_spirv_for_vulkan12(data_bytes: bytes) -> bytes:
    """Fix Slang SPIR-V Vulkan 1.2 driver bugs:
    1. Topologically sort type/const/global decls and drop non-recursive OpTypeForwardPointer
       (Intel igvk64.dll returns VK_SUCCESS + VK_NULL_HANDLE on forward pointers before EntryPointParams).
    2. Rewrite OpBitcast between two PhysicalStorageBuffer pointers into
       OpConvertPtrToU %ulong + OpConvertUToPtr %dst_ptr
       (avoids Intel IGC and NVIDIA nvoglv64 crashes on PSB pointer OpBitcast).
    """
    words = list(struct.unpack("<" + "I" * (len(data_bytes) // 4), data_bytes))
    assert words[0] == _SPV_MAGIC
    hdr = words[:5]
    insts: list[tuple[int, list[int]]] = []
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        assert wc >= 1
        insts.append((op, words[i : i + wc]))
        i += wc

    bound = hdr[3]
    has_cap_int64 = False
    ulong_id: int | None = None
    uint32_id: int | None = None
    local_size: tuple[int, int, int] | None = None
    lid_vars: set[int] = set()
    has_wgsize_or_gid = False
    int_info: dict[int, tuple[int, int]] = {}
    struct_ids: set[int] = set()
    ptr_sc: dict[int, int] = {}
    ptr_pointee: dict[int, int] = {}
    array_strides: dict[int, int] = {}
    type_ids: set[int] = set()
    val_types: dict[int, int] = {}
    first_type_idx: int | None = None
    first_func_idx = len(insts)

    for idx, (op, w) in enumerate(insts):
        if op == _OP_FUNCTION:
            first_func_idx = idx
            break
        if op == _OP_CAPABILITY and w[1] == _CAP_INT64:
            has_cap_int64 = True
        if op == _OP_EXECUTION_MODE and len(w) >= 6 and w[2] == 17:  # LocalSize
            local_size = (w[3], w[4], w[5])
        if op == _OP_DECORATE and len(w) >= 4 and w[2] == 11:  # BuiltIn
            if w[3] == 27:  # LocalInvocationId
                lid_vars.add(w[1])
            elif w[3] in (25, 28):  # WorkgroupSize, GlobalInvocationId
                has_wgsize_or_gid = True
        if op == _OP_DECORATE and len(w) >= 4 and w[2] == 6:  # OpDecorate ArrayStride
            array_strides[w[1]] = w[3]
        if op == _OP_TYPE_INT and len(w) == 4:
            int_info[w[1]] = (w[2], w[3])
            if w[2] == 64 and w[3] == 0:
                ulong_id = w[1]
            elif w[2] == 32 and w[3] == 0:
                uint32_id = w[1]
        if op == 30:  # OpTypeStruct
            struct_ids.add(w[1])
        if op == _OP_TYPE_POINTER and len(w) >= 4:
            ptr_sc[w[1]] = w[2]
            ptr_pointee[w[1]] = w[3]
        if 19 <= op <= 38 and len(w) > 1:
            type_ids.add(w[1])
        if op in _TYPE_CONST_VAR_OPS and first_type_idx is None:
            first_type_idx = idx

    for op, w in insts:
        if op in _TYPE_CONST_VAR_OPS:
            res, tid, _ = _spv_decl_refs(op, w)
            if res is not None and tid is not None:
                val_types[res] = tid
        elif op in (_OP_FUNCTION, _OP_FUNCTION_PARAMETER):
            val_types[w[2]] = w[1]
        elif len(w) >= 3 and op not in _NO_RESULT_FUNC_OPS and op not in _PRE_FUNC_META_OPS:
            if w[1] in type_ids:
                val_types[w[2]] = w[1]

    if first_type_idx is not None:
        head_insts = insts[:first_type_idx]
        mid_insts = insts[first_type_idx:first_func_idx]
        tail_insts = insts[first_func_idx:]

        decls = []
        pending_debug: list[tuple[int, list[int]]] = []
        other_mid: list[tuple[int, list[int]]] = []
        for op, w in mid_insts:
            if op == _OP_TYPE_FORWARD_POINTER:
                pending_debug.clear()
                continue
            if op in (_OP_LINE, _OP_NO_LINE):
                pending_debug.append((op, w))
                continue
            if op in _TYPE_CONST_VAR_OPS:
                res, _, refs = _spv_decl_refs(op, w)
                decls.append((len(decls), res, refs, pending_debug + [(op, w)]))
                pending_debug = []
            else:
                other_mid.extend(pending_debug)
                pending_debug = []
                other_mid.append((op, w))
        other_mid.extend(pending_debug)

        id_to_node = {d[1]: d[0] for d in decls if d[1] is not None}
        n = len(decls)
        adj: list[list[int]] = [[] for _ in range(n)]
        indeg = [0] * n
        for idx_n, (_, _, refs, _) in enumerate(decls):
            seen_deps: set[int] = set()
            for r in refs:
                dep = id_to_node.get(r)
                if dep is not None and dep != idx_n and dep not in seen_deps:
                    seen_deps.add(dep)
                    adj[dep].append(idx_n)
                    indeg[idx_n] += 1

        heap = [k for k in range(n) if indeg[k] == 0]
        heapq.heapify(heap)
        sorted_decls = []
        while heap:
            u = heapq.heappop(heap)
            sorted_decls.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, v)

        if len(sorted_decls) == n:
            new_mid = list(other_mid)
            for u in sorted_decls:
                new_mid.extend(decls[u][3])
            insts = head_insts + new_mid + tail_insts

    first_func_idx = len(insts)
    for idx, (op, _) in enumerate(insts):
        if op == _OP_FUNCTION:
            first_func_idx = idx
            break

    need_ulong = False
    ulong_consts: dict[int, int] = {}
    need_uint32 = False
    uint32_consts: dict[int, int] = {}

    flatten_lid = (
        local_size is not None
        and (local_size[1] > 1 or local_size[2] > 1)
        and not has_wgsize_or_gid
    )
    if flatten_lid:
        wx, wy, wz = local_size
        flat_size = wx * wy * wz
        for h_idx, (op, w) in enumerate(insts[:first_func_idx]):
            if op == _OP_EXECUTION_MODE and len(w) >= 6 and w[2] == 17:
                new_w = list(w)
                new_w[3] = flat_size
                new_w[4] = 1
                new_w[5] = 1
                insts[h_idx] = (op, new_w)

    def ensure_ulong() -> int:
        nonlocal ulong_id, bound, need_ulong
        if ulong_id is None:
            ulong_id = bound
            bound += 1
            need_ulong = True
        return ulong_id

    def get_ulong_const(val: int) -> int:
        nonlocal bound
        cid = ulong_consts.get(val)
        if cid is None:
            ensure_ulong()
            cid = bound
            bound += 1
            ulong_consts[val] = cid
        return cid

    def ensure_uint32() -> int:
        nonlocal uint32_id, bound, need_uint32
        if uint32_id is None:
            uint32_id = bound
            bound += 1
            need_uint32 = True
        return uint32_id

    def get_uint32_const(val: int) -> int:
        nonlocal bound
        cid = uint32_consts.get(val)
        if cid is None:
            ensure_uint32()
            cid = bound
            bound += 1
            uint32_consts[val] = cid
        return cid

    rewritten_tail: list[tuple[int, list[int]]] = []
    for op, w in insts[first_func_idx:]:
        if flatten_lid:
            assert not (op == _OP_ACCESS_CHAIN and len(w) >= 4 and w[3] in lid_vars), (
                "Unexpected OpAccessChain on LocalInvocationId in 2D/3D workgroup"
            )
            if op == _OP_LOAD and len(w) >= 4 and w[3] in lid_vars:
                res_type, res_id, ptr_id, mem_ops = w[1], w[2], w[3], w[4:]
                u32_ty = ensure_uint32()
                raw_id = bound
                lin_id = bound + 1
                x_id = bound + 2
                yz_id = bound + 3
                bound += 4
                cx_id = get_uint32_const(local_size[0])
                rewritten_tail.append((_OP_LOAD, [((4 + len(mem_ops)) << 16) | _OP_LOAD, res_type, raw_id, ptr_id] + mem_ops))
                rewritten_tail.append((_OP_COMPOSITE_EXTRACT, [(5 << 16) | _OP_COMPOSITE_EXTRACT, u32_ty, lin_id, raw_id, 0]))
                rewritten_tail.append((_OP_UMOD, [(5 << 16) | _OP_UMOD, u32_ty, x_id, lin_id, cx_id]))
                rewritten_tail.append((_OP_UDIV, [(5 << 16) | _OP_UDIV, u32_ty, yz_id, lin_id, cx_id]))
                if local_size[2] == 1:
                    y_id = yz_id
                    z_id = get_uint32_const(0)
                else:
                    y_id = bound
                    z_id = bound + 1
                    bound += 2
                    cy_id = get_uint32_const(local_size[1])
                    rewritten_tail.append((_OP_UMOD, [(5 << 16) | _OP_UMOD, u32_ty, y_id, yz_id, cy_id]))
                    rewritten_tail.append((_OP_UDIV, [(5 << 16) | _OP_UDIV, u32_ty, z_id, yz_id, cy_id]))
                rewritten_tail.append((_OP_COMPOSITE_CONSTRUCT, [(6 << 16) | _OP_COMPOSITE_CONSTRUCT, res_type, res_id, x_id, y_id, z_id]))
                continue
        if op == _OP_BITCAST and len(w) == 4:
            res_type, res_id, operand = w[1], w[2], w[3]
            op_type = val_types.get(operand)
            if (
                ptr_sc.get(res_type) == _SC_PHYSICAL_STORAGE_BUFFER
                and ptr_sc.get(op_type) == _SC_PHYSICAL_STORAGE_BUFFER
            ):
                u_ty = ensure_ulong()
                tmp_u = bound
                bound += 1
                rewritten_tail.append((_OP_CONVERT_PTR_TO_U, [(4 << 16) | _OP_CONVERT_PTR_TO_U, u_ty, tmp_u, operand]))
                rewritten_tail.append((_OP_CONVERT_U_TO_PTR, [(4 << 16) | _OP_CONVERT_U_TO_PTR, res_type, res_id, tmp_u]))
                continue
        if op == _OP_PTR_ACCESS_CHAIN and len(w) >= 5:
            res_type, res_id, base, elem = w[1], w[2], w[3], w[4]
            base_ty = val_types.get(base)
            if (
                base_ty is not None
                and ptr_sc.get(base_ty) == _SC_PHYSICAL_STORAGE_BUFFER
                and ptr_pointee.get(base_ty) in struct_ids
                and base_ty in array_strides
            ):
                # Lower OpPtrAccessChain on PhysicalStorageBuffer struct pointers to explicit
                # 64-bit byte-stride arithmetic (Intel IGC ignores ArrayStride tail padding).
                u_ty = ensure_ulong()
                stride_cid = get_ulong_const(array_strides[base_ty])
                elem_ty = val_types.get(elem)
                width, signedness = int_info.get(elem_ty, (32, 0))
                if width == 64:
                    if elem_ty == u_ty:
                        idx64 = elem
                    else:
                        idx64 = bound
                        bound += 1
                        rewritten_tail.append((_OP_BITCAST, [(4 << 16) | _OP_BITCAST, u_ty, idx64, elem]))
                else:
                    idx64 = bound
                    bound += 1
                    # SPIR-V OpPtrAccessChain treats Element as signed; Slang emits OpSNegate %uint
                    # for pointer subtraction (e.g. dofData - nextDofs), so 32-bit elements must sign-extend.
                    conv_op = _OP_SCONVERT if (signedness == 1 or width == 32) else _OP_UCONVERT
                    rewritten_tail.append((conv_op, [(4 << 16) | conv_op, u_ty, idx64, elem]))
                base_u = bound
                off_u = bound + 1
                sum_u = bound + 2
                bound += 3
                rewritten_tail.append((_OP_CONVERT_PTR_TO_U, [(4 << 16) | _OP_CONVERT_PTR_TO_U, u_ty, base_u, base]))
                rewritten_tail.append((_OP_IMUL, [(5 << 16) | _OP_IMUL, u_ty, off_u, idx64, stride_cid]))
                rewritten_tail.append((_OP_IADD, [(5 << 16) | _OP_IADD, u_ty, sum_u, base_u, off_u]))
                if len(w) == 5:
                    rewritten_tail.append((_OP_CONVERT_U_TO_PTR, [(4 << 16) | _OP_CONVERT_U_TO_PTR, res_type, res_id, sum_u]))
                else:
                    elem_ptr = bound
                    bound += 1
                    rewritten_tail.append((_OP_CONVERT_U_TO_PTR, [(4 << 16) | _OP_CONVERT_U_TO_PTR, base_ty, elem_ptr, sum_u]))
                    tail_idx = w[5:]
                    ac_words = [((4 + len(tail_idx)) << 16) | _OP_ACCESS_CHAIN, res_type, res_id, elem_ptr] + tail_idx
                    rewritten_tail.append((_OP_ACCESS_CHAIN, ac_words))
                continue
        rewritten_tail.append((op, w))

    head_all = insts[:first_func_idx]
    if (need_ulong or ulong_consts) and not has_cap_int64:
        cap_idx = 0
        while cap_idx < len(head_all) and head_all[cap_idx][0] == _OP_CAPABILITY:
            cap_idx += 1
        head_all.insert(cap_idx, (_OP_CAPABILITY, [(2 << 16) | _OP_CAPABILITY, _CAP_INT64]))
    if need_uint32:
        t_idx = 0
        while t_idx < len(head_all) and head_all[t_idx][0] not in _TYPE_CONST_VAR_OPS:
            t_idx += 1
        head_all.insert(t_idx, (_OP_TYPE_INT, [(4 << 16) | _OP_TYPE_INT, uint32_id, 32, 0]))
    if need_ulong:
        t_idx = 0
        while t_idx < len(head_all) and head_all[t_idx][0] not in _TYPE_CONST_VAR_OPS:
            t_idx += 1
        head_all.insert(t_idx, (_OP_TYPE_INT, [(4 << 16) | _OP_TYPE_INT, ulong_id, 64, 0]))
    for val, cid in uint32_consts.items():
        head_all.append((_OP_CONSTANT, [(4 << 16) | _OP_CONSTANT, uint32_id, cid, val & 0xFFFFFFFF]))
    for val, cid in ulong_consts.items():
        head_all.append((_OP_CONSTANT, [(5 << 16) | _OP_CONSTANT, ulong_id, cid, val & 0xFFFFFFFF, (val >> 32) & 0xFFFFFFFF]))

    hdr[3] = bound
    out_words = list(hdr)
    for _, w in head_all + rewritten_tail:
        out_words.extend(w)
    return struct.pack("<" + "I" * len(out_words), *out_words)


def find_spirv_val() -> Path | None:
    candidates = []
    if os.environ.get("VULKAN_SDK"):
        candidates.append(Path(os.environ["VULKAN_SDK"]))
    sdk_root = Path(r"C:\VulkanSDK")
    if sdk_root.is_dir():
        for d in sorted(sdk_root.iterdir(), reverse=True):
            if d.is_dir():
                candidates.append(d)
    for base in candidates:
        for sub in (base / "Bin" / "spirv-val.exe", base / "bin" / "spirv-val.exe"):
            if sub.exists():
                return sub
    return None


def load_runtime_kernel_names() -> set[str]:
    h = ROOT / "physx" / "source" / "gpucommon" / "include" / "PxgKernelNames.h"
    txt = h.read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r'(?:KERNEL_DEF|KERNEL_SLANG_ONLY)\(\s*\w+\s*,\s*"([^"]+)"\s*\)', txt))


def collect_constants() -> dict[str, int]:
    consts: dict[str, int] = {"PXG_TT_BLOCK_SIZE": 256}
    for f in ROOT.glob("physx/source/gpunarrowphase/slang/*.slang"):
        txt = f.read_text(encoding="utf-8", errors="replace")
        for k, v in re.findall(r'static\s+const\s+uint\s+(\w+)\s*=\s*(\d+)u?\s*;', txt):
            consts[k] = int(v)
    return consts


def eval_dim(tok: str, consts: dict[str, int]) -> int:
    s = tok.strip()
    if s in consts:
        return consts[s]
    return int(s.rstrip("uU"))


def discover_tus(allowed: set[str], consts: dict[str, int]) -> list[tuple[str, Path, list[tuple[str, tuple[int, int, int]]]]]:
    tus = []
    seen = set()
    for mod in MODULES:
        sdir = ROOT / "physx" / "source" / mod / "slang"
        for tu in sorted(sdir.glob("*_common.slang")):
            eps = []
            txts = []
            visited_inc: set[Path] = set()
            stack = [tu.resolve()]
            while stack:
                p = stack.pop()
                if p in visited_inc or not p.exists():
                    continue
                visited_inc.add(p)
                body = p.read_text(encoding="utf-8", errors="replace")
                txts.append(body)
                for inc in reversed(INC_RE.findall(body)):
                    ip = (p.parent / inc).resolve()
                    if ip.exists() and ip not in visited_inc:
                        stack.append(ip)
            for txt in txts:
                for nt, name in ENTRY_RE.findall(txt):
                    if name not in allowed or name in seen:
                        continue
                    seen.add(name)
                    dims = [eval_dim(x, consts) for x in nt.split(",")]
                    while len(dims) < 3:
                        dims.append(1)
                    eps.append((name, (dims[0], dims[1], dims[2])))
            if eps:
                tus.append((mod, tu, eps))
    return tus


def compute_tu_dep_hash(tu: Path) -> str:
    visited: set[Path] = set()
    h = hashlib.sha256()
    stack = [tu.resolve()]
    search_dirs = [
        tu.parent.resolve(),
        (ROOT / "physx" / "source" / "gpucommon" / "slang").resolve(),
        (ROOT / "physx" / "source" / "gpudevice" / "slang").resolve(),
    ]
    while stack:
        p = stack.pop()
        if p in visited or not p.exists():
            continue
        visited.add(p)
        data = p.read_bytes()
        h.update(str(p).encode("utf-8"))
        h.update(data)
        txt = data.decode("utf-8", errors="replace")
        for inc in INC_RE.findall(txt):
            for sd in search_dirs:
                cand = (sd / inc).resolve()
                if cand.exists():
                    stack.append(cand)
                    break
    return h.hexdigest()


def compile_single_entry(
    task_idx: int,
    mod: str,
    tu: Path,
    ep_name: str,
    wg_dims: tuple[int, int, int],
    dep_hash: str,
    cache_dir: Path,
    spirv_val: Path | None,
) -> tuple[int, tuple[bytes, list[dict], int]]:
    key = hashlib.sha256((dep_hash + "|" + ep_name + "|vk12-v5").encode("utf-8")).hexdigest()[:12]

    spv_path = cache_dir / f"{ep_name}_{key}.spv"
    json_path = cache_dir / f"{ep_name}_{key}.json"
    ok_path = cache_dir / f"{ep_name}_{key}.ok"

    if not (ok_path.exists() and spv_path.exists() and json_path.exists()):
        cmd = [
            str(SLANGC),
            str(tu),
            "-target", "spirv",
            "-fp-mode", "precise",
            "-fvk-use-entrypoint-name",
            "-DPXG_NO_FLOAT_ATOMIC=1",
            "-entry", ep_name,
            "-stage", "compute",
            "-o", str(spv_path),
            "-reflection-json", str(json_path),
        ]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"slangc failed for {tu} entry {ep_name}:\n{r.stdout}")
        patched = patch_spirv_for_vulkan12(spv_path.read_bytes())
        spv_path.write_bytes(patched)
        if spirv_val is not None:
            v = subprocess.run(
                [str(spirv_val), "--target-env", "vulkan1.2", str(spv_path)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            if v.returncode != 0:
                raise RuntimeError(f"spirv-val failed for {tu} entry {ep_name}:\n{v.stdout}")
        ok_path.write_text(key, encoding="ascii")

    spv_bytes = spv_path.read_bytes()
    wg_bytes = inspect_spirv_binary(spv_bytes)["wg_bytes"]
    if wg_bytes > MAX_TU_WORKGROUP_BYTES:
        raise RuntimeError(f"{mod}/{tu.name}:{ep_name} uses {wg_bytes} B workgroup > {MAX_TU_WORKGROUP_BYTES} B")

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
                f"{mod}/{tu.name}:{ep_name} compiled to SPIR-V threadGroupSize (1, 1, 1) "
                f"— missing [numthreads(...)] on !PXG_WGSL branch?"
            )
        spv_ls = _spirv_local_size(spv_bytes)
        if spv_ls is None or (spv_ls[0] * spv_ls[1] * spv_ls[2]) != (refl_wg[0] * refl_wg[1] * refl_wg[2]):
            raise RuntimeError(
                f"{mod}/{tu.name}:{ep_name} SPIR-V LocalSize {spv_ls} total does not match reflected threadGroupSize {refl_wg}"
            )
        parsed_eps.append({
            "name": name,
            "pcBytes": max_end,
            "wg": refl_wg,
            "params": params_meta,
        })
    if len(parsed_eps) != 1:
        raise RuntimeError(f"expected 1 reflected entry for {ep_name} in {json_path}, got {len(parsed_eps)}")
    return task_idx, (spv_bytes, parsed_eps, wg_bytes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Output .spvpak path")
    parser.add_argument("--rc", type=Path, default=None, help="Optional Windows .rc file embedding .spvpak")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Intermediate SPIR-V cache dir")
    parser.add_argument("--validate", action="store_true", help="Run spirv-val on each TU")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    if not SLANGC.exists():
        raise SystemExit(f"missing {SLANGC}")

    allowed = load_runtime_kernel_names()
    consts = collect_constants()
    tus = discover_tus(allowed, consts)

    cache_dir = args.cache_dir or (args.out.parent / "spv_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    spirv_val = find_spirv_val() if args.validate else None

    work_items = []
    for mod, tu, eps in tus:
        dep_hash = compute_tu_dep_hash(tu)
        for ep_name, wg_dims in eps:
            work_items.append((mod, tu, ep_name, wg_dims, dep_hash))

    flat_chunks: list[tuple[bytes, list[dict], int]] = [None] * len(work_items)  # type: ignore
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [
            pool.submit(compile_single_entry, idx, mod, tu, ep_name, wg_dims, dep_hash, cache_dir, spirv_val)
            for idx, (mod, tu, ep_name, wg_dims, dep_hash) in enumerate(work_items)
        ]
        for fut in futs:
            idx, chunk = fut.result()
            flat_chunks[idx] = chunk
    tu_table = bytearray()
    spv_blob = bytearray()
    entry_table = bytearray()
    param_table = bytearray()
    strings_blob = bytearray()

    param_cursor = 0
    entry_count = 0
    max_wg = 0
    for packed_tu_idx, (spv_b, eps, wg_b) in enumerate(flat_chunks):
        assert (len(spv_b) & 3) == 0
        max_wg = max(max_wg, wg_b)
        tu_table += struct.pack("<II", len(spv_blob), len(spv_b))
        spv_blob += spv_b
        for ep in eps:
            name_off = len(strings_blob)
            strings_blob += ep["name"].encode("ascii") + b"\x00"
            pstart = param_cursor
            for off, sz, kind, flags, uid in ep["params"]:
                param_table += struct.pack("<HHBBH", off, sz, kind, flags, uid)
                param_cursor += 1
            entry_table += struct.pack(
                "<IHHHHHHI",
                name_off,
                packed_tu_idx,
                ep["pcBytes"],
                ep["wg"][0],
                ep["wg"][1],
                ep["wg"][2],
                len(ep["params"]),
                pstart,
            )
            entry_count += 1

    while len(strings_blob) & 3:
        strings_blob += b"\x00"

    header_size = 48  # 12 * uint32
    tus_off = header_size
    entries_off = tus_off + len(tu_table)
    params_off = entries_off + len(entry_table)
    strings_off = params_off + len(param_table)
    spv_off = strings_off + len(strings_blob)

    header = struct.pack(
        "<12I",
        PSPV_MAGIC,
        PSPV_VERSION,
        len(flat_chunks),
        entry_count,
        param_cursor,
        tus_off,
        entries_off,
        params_off,
        strings_off,
        len(strings_blob),
        spv_off,
        len(spv_blob),
    )

    pak_bytes = header + tu_table + entry_table + param_table + strings_blob + spv_blob
    if not args.out.exists() or args.out.read_bytes() != pak_bytes:
        args.out.write_bytes(pak_bytes)

    if args.rc:
        args.rc.parent.mkdir(parents=True, exist_ok=True)
        # Use forward slashes relative to rc file or absolute escaped path
        spvpak_str = str(args.out.resolve()).replace("\\", "/")
        rc_text = f'#include <winver.h>\n101 RCDATA "{spvpak_str}"\n'
        if not args.rc.exists() or args.rc.read_text(encoding="ascii", errors="ignore") != rc_text:
            args.rc.write_text(rc_text, encoding="ascii")

    print(
        f"Built {args.out}: TUs={len(flat_chunks)} entries={entry_count}/{len(allowed)} "
        f"params={param_cursor} maxWG={max_wg}B size={len(pak_bytes) / 1024 / 1024:.2f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
