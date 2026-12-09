"""Check compiled .wgsl files in pxg_wgsl pak for non-workgroup-uniform barriers."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAK = ROOT / "physx/compiler/vc17win64-slang-gpu/out/bin/win.x86_64.vc143.md/checked/pxg_wgsl"

FN_RE = re.compile(r"\bfn\s+(\w+)\s*\(")
CALL_RE = re.compile(r"\b(\w+)\s*\(")
DECL_RE = re.compile(r"^(?:let|const|var)\s+(\w+)(?:\s*:\s*[^=]+)?\s*=\s*(.+);$")
ASSIGN_RE = re.compile(r"^(\w+)\s*(?:[+\-*/&|^]?=)\s*(.+);$")
WG_NUM_RE = re.compile(
    r"\b(?:entryPointParams_\d+(?:\.\w+)*|globalParams_\d+(?:\.\w+)*"
    r"|(?:gid|groupId)_\d+(?:\.[xyz])?|pxgGridDimX(?:_\d+)?\(\)"
    r"|false|true|\d+[uif]?)\b|\b(?:u32|i32|f32|bool|vec[234]<[^>]+>)\(\d*[uif]?\)"
)
PURE_FN_BUILTIN_RE = re.compile(
    r"\b(?:min|max|select|clamp|abs|u32|i32|f32|bool|bitcast)\b"
)


def split_top_level_args(arg_str: str) -> list[str]:
    args: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in arg_str:
        if ch in "([<":
            depth += 1
        elif ch in ")]>" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def parse_functions(wgsl_text: str) -> dict[str, tuple[list[str], set[str], str]]:
    fns: dict[str, tuple[list[str], set[str], str]] = {}
    pos = 0
    while True:
        m = FN_RE.search(wgsl_text, pos)
        if not m:
            break
        fname = m.group(1)
        # Match balanced parameter list starting at '('
        p_depth = 1
        p_idx = m.end()
        n = len(wgsl_text)
        while p_idx < n and p_depth > 0:
            if wgsl_text[p_idx] == "(":
                p_depth += 1
            elif wgsl_text[p_idx] == ")":
                p_depth -= 1
            p_idx += 1
        param_raw = wgsl_text[m.end() : p_idx - 1]
        pnames: list[str] = []
        entry_uni: set[str] = set()
        for arg in split_top_level_args(param_raw):
            m_name = re.search(r"(\w+)\s*:", arg)
            if m_name:
                pname = m_name.group(1)
                pnames.append(pname)
                if "@builtin(workgroup_id)" in arg or "@builtin(num_workgroups)" in arg:
                    entry_uni.add(pname)
        brace = wgsl_text.find("{", p_idx)
        if brace < 0:
            break
        depth = 1
        k = brace + 1
        while k < n and depth > 0:
            if wgsl_text[k] == "{":
                depth += 1
            elif wgsl_text[k] == "}":
                depth -= 1
            k += 1
        fns[fname] = (pnames, entry_uni, wgsl_text[brace + 1 : k - 1])
        pos = k
    return fns


def strip_balanced_index(expr: str) -> str:
    """Iteratively remove `[...]` suffixes when indexing arrays on uniform vars."""
    prev = None
    cur = expr
    while prev != cur:
        prev = cur
        cur = re.sub(r"\[[^\[\]]*\]", "", cur)
    return cur


def strip_uni_ret_calls(expr: str, uni_ret_fns: set[str] | None) -> str:
    names = sorted((uni_ret_fns or set()) | {"workgroupUniformLoad"}, key=len, reverse=True)
    pat = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in names) + r")\s*\(")
    s = expr
    while True:
        m = pat.search(s)
        if not m:
            break
        d = 1
        i = m.end()
        n = len(s)
        while i < n and d > 0:
            if s[i] == "(":
                d += 1
            elif s[i] == ")":
                d -= 1
            i += 1
        if d != 0:
            break
        s = s[: m.start()] + "u32(1)" + s[i:]
    return s


def is_obviously_uniform_expr(
    expr: str,
    uni_vars: set[str],
    pure_fns: set[str] | None = None,
    wg_vars: set[str] | None = None,
    uni_ret_fns: set[str] | None = None,
) -> bool:
    if expr == "else":
        return False
    expr = strip_uni_ret_calls(expr, uni_ret_fns)
    # Check array index expressions before stripping them: if an index is non-uniform, reject.
    for idx_m in re.finditer(r"\[([^\[\]]+)\]", expr):
        if not is_obviously_uniform_expr(idx_m.group(1), uni_vars, pure_fns, wg_vars, uni_ret_fns):
            return False
    stripped = strip_balanced_index(expr)
    stripped = WG_NUM_RE.sub("", stripped)
    all_uni = set(uni_vars)
    if wg_vars:
        all_uni |= wg_vars
    if all_uni:
        uni_pat = re.compile(
            r"\b(?:"
            + "|".join(re.escape(v) for v in sorted(all_uni, key=len, reverse=True))
            + r")(?:\.\w+)*\b"
        )
        stripped = uni_pat.sub("", stripped)
    if pure_fns:
        fn_pat = re.compile(
            r"\b(?:"
            + "|".join(re.escape(f) for f in sorted(pure_fns, key=len, reverse=True))
            + r")\b"
        )
        stripped = fn_pat.sub("", stripped)
    stripped = PURE_FN_BUILTIN_RE.sub("", stripped)
    stripped = re.sub(r"\b(?:if|else)\b|[()!&|=<>+\-*/%~.,\s\[\]]+", "", stripped)
    return stripped == ""


def scan_function(
    fname: str,
    body: str,
    seed_uni: set[str],
    has_barrier: set[str],
    fns: dict[str, tuple[list[str], set[str], str]],
    uni_calls: dict[str, list[bool] | None],
    pure_fns: set[str] | None = None,
    wg_vars: set[str] | None = None,
    uni_ret_fns: set[str] | None = None,
) -> tuple[list[tuple[str, int, str, str]], set[str]]:
    findings: list[tuple[str, int, str, str]] = []
    bstack: list[tuple[str, str, bool]] = []
    lstack: list[list] = []
    uni_vars = set(seed_uni)
    non_uni_assigned: set[str] = set()
    pending_kind: str | None = None
    pending_cond = ""
    pending_uni = False
    last_closed_if_uni = False
    last_if_cond = ""
    saw_cond_return = False
    call_re_fn = re.compile(r"\b(\w+)\s*\(")

    lines = body.splitlines()
    # Pre-scan: variables modified inside non-uniform branches or after conditional
    # returns must never be promoted back to uniform on later assignments.
    pre_bstack: list[tuple[str, str, bool]] = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("//"):
            continue
        ma = ASSIGN_RE.match(s)
        if ma and any(k in ("if", "switch") and not iu for k, _, iu in pre_bstack):
            non_uni_assigned.add(ma.group(1))
        pk = None
        if re.match(r"^(?:}\s*)?else\b", s):
            pk = ("if", "", False)
        elif re.match(r"^(?:if|switch)\b", s):
            pk = ("if", "", True)
        elif re.match(r"^(?:for|while|loop)\b", s):
            pk = ("loop", "", True)
        for ch in s:
            if ch == "{":
                pre_bstack.append(pk or ("other", "", True))
                pk = None
            elif ch == "}" and pre_bstack:
                pre_bstack.pop()

    for ln, raw in enumerate(lines, 1):
        s = raw.strip()
        if not s or s.startswith("//"):
            continue
        all_uni_now = (not saw_cond_return) and all(
            kind not in ("if", "switch") or is_u for kind, _, is_u in bstack
        )

        m_decl = DECL_RE.match(s)
        if m_decl:
            vname, vexpr = m_decl.group(1), m_decl.group(2).strip()
            if all_uni_now and is_obviously_uniform_expr(vexpr, uni_vars, pure_fns, wg_vars, uni_ret_fns):
                uni_vars.add(vname)
            else:
                uni_vars.discard(vname)
        else:
            m_assign = ASSIGN_RE.match(s)
            if m_assign:
                vname, vexpr = m_assign.group(1), m_assign.group(2).strip()
                if (
                    all_uni_now
                    and vname not in non_uni_assigned
                    and is_obviously_uniform_expr(vexpr, uni_vars, pure_fns, wg_vars, uni_ret_fns)
                ):
                    uni_vars.add(vname)
                else:
                    uni_vars.discard(vname)

        if re.search(r"\breturn\b", s) and not all_uni_now:
            saw_cond_return = True

        if re.match(r"^(?:break|continue)\s*;$", s) and lstack:
            loop_depth = lstack[-1][0]
            non_uni_in_loop = [
                c for kind, c, is_u in bstack[loop_depth:] if kind in ("if", "switch") and not is_u
            ]
            if non_uni_in_loop:
                lstack[-1][2].append((ln, " / ".join(non_uni_in_loop)))

        # Inspect direct calls to helper functions for parameter uniformity propagation
        for cm in call_re_fn.finditer(s):
            cname = cm.group(1)
            if cname in fns and cname != fname:
                # Extract argument list cleanly
                d = 1
                idx = cm.end()
                while idx < len(s) and d > 0:
                    if s[idx] == "(":
                        d += 1
                    elif s[idx] == ")":
                        d -= 1
                    idx += 1
                if d == 0:
                    cargs = split_top_level_args(s[cm.end() : idx - 1])
                    pnames = fns[cname][0]
                    if len(cargs) == len(pnames):
                        flags = [
                            all_uni_now and is_obviously_uniform_expr(a, uni_vars, pure_fns, wg_vars, uni_ret_fns)
                            for a in cargs
                        ]
                        prev = uni_calls.get(cname)
                        if prev is None:
                            uni_calls[cname] = flags
                        else:
                            uni_calls[cname] = [p and q for p, q in zip(prev, flags)]

        bcalls = (
            (["workgroupBarrier"] if "workgroupBarrier(" in s else [])
            + (["workgroupUniformLoad"] if "workgroupUniformLoad(" in s else [])
            + [c for c in CALL_RE.findall(s) if c in has_barrier and c != fname]
        )
        if bcalls:
            non_uni = [c for kind, c, is_u in bstack if kind in ("if", "switch") and not is_u]
            if non_uni or saw_cond_return:
                reason = ("after-cond-return; " if saw_cond_return else "") + " / ".join(non_uni)
                findings.append((fname, ln, bcalls[0], reason))
            for le in lstack:
                le[3].append((ln, bcalls[0]))

        if re.match(r"^(?:}\s*)?else\s+if\b", s):
            pending_kind = "if"
            pending_cond = s[:80]
            pending_uni = last_closed_if_uni and is_obviously_uniform_expr(
                re.sub(r"^(?:}\s*)?else\s+", "", s[:80]), uni_vars, pure_fns, wg_vars, uni_ret_fns
            )
        elif re.match(r"^(?:}\s*)?else\b", s):
            pending_kind = "if"
            pending_cond = "else_of(" + last_if_cond + ")"
            pending_uni = last_closed_if_uni
        elif re.match(r"^if\b", s):
            pending_kind = "if"
            pending_cond = s[:80]
            pending_uni = is_obviously_uniform_expr(s[:80], uni_vars, pure_fns, wg_vars, uni_ret_fns)
        elif re.match(r"^switch\b", s):
            pending_kind = "switch"
            pending_cond = s[:80]
            pending_uni = is_obviously_uniform_expr(s[:80], uni_vars, pure_fns, wg_vars, uni_ret_fns)
        elif re.match(r"^(?:for|while|loop)\b", s):
            pending_kind = "loop"
            pending_cond = ""
            pending_uni = True

        for ch in s:
            if ch == "{":
                kind = pending_kind or "other"
                bstack.append((kind, pending_cond, pending_uni if pending_kind else True))
                if kind == "loop":
                    lstack.append([len(bstack), ln, [], []])
                pending_kind = None
                pending_cond = ""
                pending_uni = True
                last_closed_if_uni = False
            elif ch == "}" and bstack:
                popped_kind, popped_cond, popped_uni = bstack.pop()
                if popped_kind == "loop" and lstack:
                    _, lstart, nbreaks, lbarriers = lstack.pop()
                    if nbreaks and lbarriers:
                        findings.append(
                            (
                                fname,
                                lstart,
                                f"{lbarriers[0][1]}-in-loop",
                                f"non-uniform break/continue@{nbreaks[0][0]} under [{nbreaks[0][1]}]",
                            )
                        )
                if popped_kind == "if":
                    last_closed_if_uni = popped_uni
                    last_if_cond = popped_cond
                else:
                    last_closed_if_uni = False
    return findings, uni_vars


def sole_top_level_return_expr(body: str) -> str | None:
    if len(re.findall(r"\breturn\b", body)) != 1:
        return None
    depth = 0
    for raw in body.splitlines():
        s = raw.strip()
        if s and not s.startswith("//"):
            m = re.match(r"^\s*return\s+(.+);\s*$", s)
            if m:
                return m.group(1).strip() if depth == 0 else None
        for ch in raw:
            if ch == "{":
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
    return None


def analyze_wgsl(wf: Path) -> tuple[int, list[tuple[str, int, str, str]]]:
    txt = wf.read_text(encoding="utf-8", errors="replace")
    m_wg = re.search(r"@workgroup_size\((\d+),\s*(\d+),\s*(\d+)\)", txt)
    wg_total = int(m_wg.group(1)) * int(m_wg.group(2)) * int(m_wg.group(3)) if m_wg else 1
    fns = parse_functions(txt)
    has_barrier = {
        f for f, (_, _, body) in fns.items()
        if "workgroupBarrier(" in body or "workgroupUniformLoad(" in body
    }
    changed = True
    while changed:
        changed = False
        for f, (_, _, body) in fns.items():
            if f not in has_barrier and any(c in has_barrier for c in CALL_RE.findall(body)):
                has_barrier.add(f)
                changed = True
    if not has_barrier:
        return wg_total, []

    priv_vars = set(re.findall(r"var<private>\s+(\w+)", txt))
    wg_vars = set(re.findall(r"var<workgroup>\s+(\w+)", txt))
    pure_fns = {
        f
        for f, (_, _, body) in fns.items()
        if f not in has_barrier
        and not any(re.search(r"\b" + re.escape(pv) + r"\b", body) for pv in priv_vars)
    }

    uni_ret_fns: set[str] = set()
    for _ in range(4):
        for f, (_, _, body) in fns.items():
            if f in uni_ret_fns:
                continue
            ret_expr = sole_top_level_return_expr(body)
            if ret_expr is None:
                continue
            fn_find, fn_uv = scan_function(f, body, set(), has_barrier, fns, {}, pure_fns, None, uni_ret_fns)
            if not fn_find and is_obviously_uniform_expr(ret_expr, fn_uv, pure_fns, None, uni_ret_fns):
                uni_ret_fns.add(f)

    # Fixed-point pass from entry points / callers to propagate uniform parameters
    uni_calls: dict[str, list[bool] | None] = {}
    for _ in range(3):
        next_calls: dict[str, list[bool] | None] = {}
        for f, (pnames, entry_uni, body) in fns.items():
            seed = set(entry_uni)
            flags = uni_calls.get(f)
            if flags and len(flags) == len(pnames):
                for pn, is_u in zip(pnames, flags):
                    if is_u:
                        seed.add(pn)
            scan_function(f, body, seed, has_barrier, fns, next_calls, pure_fns, wg_vars, uni_ret_fns)
        uni_calls = next_calls

    findings: list[tuple[str, int, str, str]] = []
    for f in sorted(has_barrier):
        pnames, entry_uni, body = fns[f]
        seed = set(entry_uni)
        flags = uni_calls.get(f)
        if flags and len(flags) == len(pnames):
            for pn, is_u in zip(pnames, flags):
                if is_u:
                    seed.add(pn)
        dummy_calls: dict[str, list[bool] | None] = {}
        fn_findings, _ = scan_function(
            f, body, seed, has_barrier, fns, dummy_calls, pure_fns, wg_vars, uni_ret_fns
        )
        findings.extend(fn_findings)
    return wg_total, findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pak-dir", type=Path, default=DEFAULT_PAK)
    parser.add_argument("--module", action="append", default=[], help="Filter by module prefix (e.g. gpubroadphase)")
    parser.add_argument("--multi-warp-only", action="store_true", help="Only report shaders with workgroup_size > 32")
    parser.add_argument("--fail-on-flagged", action="store_true", help="Exit 1 if any shader is flagged")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    wgsl_files = sorted(args.pak_dir.glob("*.wgsl"))
    if args.module:
        wgsl_files = [f for f in wgsl_files if any(f.name.startswith(m + "_") for m in args.module)]

    total_flagged = 0
    checked = 0
    for wf in wgsl_files:
        wg_total, findings = analyze_wgsl(wf)
        if args.multi_warp_only and wg_total <= 32:
            continue
        checked += 1
        if findings:
            total_flagged += 1
            print(f"[wg={wg_total}] {wf.name}: {len(findings)} site(s)")
            limit = len(findings) if args.verbose else 3
            for fn, ln, callee, reason in findings[:limit]:
                print(f"    {fn}:{ln} calls {callee} under [{reason}]")
    print(f"[WGSL_BARRIER_CHECK] {total_flagged}/{checked} shader(s) flagged")
    return 1 if (args.fail_on_flagged and total_flagged > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
