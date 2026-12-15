"""Validate all pxg_wgsl pipelines in Chrome Dawn/Tint (WebGPU + subgroups).

    python tools/validate_pxg_dawn_wgsl.py [--wgsl-dir <dir>] [--chrome <exe>]

Transforms each WGSL kernel the same way Browser WebGPUCudaContext does
(`enable subgroups; diagnostic(off, subgroup_uniformity);`, native
`subgroupShuffle`/`subgroupBallot` with `local_invocation_index` preserved),
then compiles every compute pipeline asynchronously via Chrome's `navigator.gpu`
so strict W3C WGSL uniformity and resource-binding validation run end-to-end.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WGSL_DIR = (
    ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin"
    / "win.x86_64.vc143.md" / "checked" / "pxg_wgsl"
)
DEFAULT_CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _replace_wgsl_fn_regex(src: str, sig_re: str, body_fn) -> str:
    m = re.search(sig_re, src)
    if not m:
        return src
    brace = src.find("{", m.end() - 1)
    if brace < 0:
        return src
    depth = 0
    end = -1
    for i in range(brace, len(src)):
        c = src[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        return src
    return src[: brace + 1] + "\n" + body_fn(m) + "\n" + src[end:]


def strip_subgroup_builtin(wgsl: str, wg: list[int]) -> str:
    s = re.sub(r"enable\s+subgroups\s*;\s*", "", wgsl)
    subgroup_comma_re = r",\s*@builtin\(subgroup_invocation_id\)\s*(\w+)\s*:\s*u32"
    subgroup_standalone_re = r"@builtin\(subgroup_invocation_id\)\s*(\w+)\s*:\s*u32"
    liid_re = r"@builtin\(local_invocation_id\)\s*(\w+)\s*:\s*vec3<u32>"

    m = re.search(subgroup_comma_re, s)
    has_comma = m is not None
    if not has_comma:
        m = re.search(subgroup_standalone_re, s)
        if m is None:
            return s
    name = m.group(1)

    lm = re.search(liid_re, s)
    if lm:
        liid = lm.group(1)
        s = re.sub(subgroup_comma_re if has_comma else subgroup_standalone_re, "", s)
    else:
        liid = "_pxg_liid"
        s = re.sub(
            subgroup_standalone_re,
            "@builtin(local_invocation_id) _pxg_liid : vec3<u32>",
            s,
        )

    if wg[1] == 1 and wg[2] == 1:
        expr = f"({liid}.x)"
    else:
        expr = f"({liid}.x + {liid}.y * {wg[0]}u + {liid}.z * {wg[0] * wg[1]}u)"
    return re.sub(rf"\b{re.escape(name)}\b", expr, s)


def upgrade_wgsl_for_subgroups(wgsl: str, strip_single_warp_barrier: bool = False) -> str:
    s = wgsl.replace("enable subgroups;\n", "").replace("enable subgroups;\r\n", "")
    s = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" + s
    s = s.replace("@builtin(subgroup_invocation_id)", "@builtin(local_invocation_index)")
    for fn_name in ("pxgShfl_0", "pxgShfl_1"):
        s = _replace_wgsl_fn_regex(
            s,
            rf"fn {fn_name}\(\s*(\w+)\s*:\s*(?:u32|f32)\s*,\s*(\w+)\s*:\s*u32\s*\)\s*->\s*(?:u32|f32)\s*\{{",
            lambda m: f"    return subgroupShuffle({m.group(1)}, ({m.group(2)} & u32(31)));",
        )
    s = _replace_wgsl_fn_regex(
        s,
        r"fn pxgBallot_0\(\s*(\w+)\s*:\s*bool\s*\)\s*->\s*u32\s*\{",
        lambda m: f"    return subgroupBallot({m.group(1)}).x;",
    )
    if strip_single_warp_barrier:
        s = _replace_wgsl_fn_regex(
            s,
            r"fn pxgWaveBarrier_0\(\s*\)\s*\{",
            lambda _m: "    ;",
        )
    return s


_RMW_ATOMIC_RE = re.compile(
    r"\b(atomicAdd|atomicSub|atomicMax|atomicMin|atomicAnd|atomicOr|atomicXor|atomicExchange|atomicCompareExchangeWeak)\b"
)
_DESC_FN_RE = re.compile(
    r"fn\s+pxg\w*Ld\w*(?:Desc|IterativeSolveData|IslandContext|ParticleSystem|DiffuseParticleParams|FEMCloth|SoftBody)\w*\s*\([^)]*\)\s*->\s*\w+\s*\{"
)
_ARENA_DECL = "gPxgArena_0 : array<atomic<u32>>;"
_PLAIN_DECL = "gPxgArena_0 : array<u32>;"
_COALESCED_HELPERS = """
fn _pxgLoadWordCoalesced(wordIdx : u32) -> u32
{
    let firstIdx : u32 = subgroupBroadcastFirst(wordIdx);
    if (subgroupAll(wordIdx == firstIdx))
    {
        var val : u32 = 0u;
        if (subgroupElect())
        {
            val = atomicLoad(&(gPxgArena_0[firstIdx]));
        }
        return subgroupBroadcastFirst(val);
    }
    return atomicLoad(&(gPxgArena_0[wordIdx]));
}
fn _pxgArenaUCoalesced(w : u32) -> u32
{
    return _pxgLoadWordCoalesced(w >> u32(2));
}
fn _pxgArenaICoalesced(w : u32) -> i32
{
    return bitcast<i32>(_pxgLoadWordCoalesced(w >> u32(2)));
}
fn _pxgArenaFCoalesced(w : u32) -> f32
{
    return bitcast<f32>(_pxgLoadWordCoalesced(w >> u32(2)));
}
fn _pxgArenaU8Coalesced(byteAddr : u32) -> u32
{
    let word : u32 = _pxgLoadWordCoalesced(byteAddr >> u32(2));
    return (word >> ((byteAddr & u32(3)) * u32(8))) & u32(255);
}
fn _pxgArenaU16Coalesced(byteAddr : u32) -> u32
{
    let word : u32 = _pxgLoadWordCoalesced(byteAddr >> u32(2));
    return (word >> ((byteAddr & u32(2)) * u32(8))) & u32(65535);
}
"""


def _is_ident(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _call_targets_scratch_atomic_only(s: str, call_end: int) -> bool:
    n = len(s)
    p = call_end
    while p < n and s[p] in " \t\r\n":
        p += 1
    if p >= n or s[p] != "(":
        return False
    open_pos = p
    depth = 0
    while p < n:
        if s[p] == "(":
            depth += 1
        elif s[p] == ")":
            depth -= 1
            if depth == 0:
                p += 1
                break
        p += 1
    if depth != 0:
        return False
    arg = s[open_pos:p]
    return ("gPxgArenaAtomic_0" in arg) and ("gPxgArena_0" not in arg)


def _has_wgsl_rmw_atomics(s: str) -> bool:
    for m in _RMW_ATOMIC_RE.finditer(s):
        if not _call_targets_scratch_atomic_only(s, m.end()):
            return True
    return False


def _try_demote_non_atomic_arena(wgsl: str) -> str | None:
    decl_pos = wgsl.find(_ARENA_DECL)
    if decl_pos < 0:
        return None
    out: list[str] = [wgsl[:decl_pos], _PLAIN_DECL]
    rest = wgsl[decl_pos + len(_ARENA_DECL) :]
    n = len(rest)
    cur = 0

    def skip_ws(p: int) -> int:
        while p < n and rest[p] in " \t\r\n":
            p += 1
        return p

    def parse_ptr_prefix(call_end: int):
        p = skip_ws(call_end)
        if p >= n or rest[p] != "(":
            return None
        p = skip_ws(p + 1)
        if p >= n or rest[p] != "&":
            return None
        p = skip_ws(p + 1)
        has_wrap = False
        if p < n and rest[p] == "(":
            has_wrap = True
            p = skip_ws(p + 1)
        pat = "gPxgArena_0["
        if not rest.startswith(pat, p):
            return None
        p += len(pat)
        idx_start = p
        bdepth = 1
        while p < n and bdepth > 0:
            if rest[p] == "[":
                bdepth += 1
            elif rest[p] == "]":
                bdepth -= 1
                if bdepth == 0:
                    break
            p += 1
        if bdepth != 0:
            return None
        idx_end = p
        p = skip_ws(p + 1)
        if has_wrap:
            if p >= n or rest[p] != ")":
                return None
            p = skip_ws(p + 1)
        return idx_start, idx_end, p

    while cur < n:
        p_load = rest.find("atomicLoad", cur)
        p_store = rest.find("atomicStore", cur)
        if p_load < 0 and p_store < 0:
            out.append(rest[cur:])
            break
        if p_load < 0 or (0 <= p_store < p_load):
            next_pos = p_store
            is_load = False
            kw_len = 11
        else:
            next_pos = p_load
            is_load = True
            kw_len = 10
        left_ok = next_pos == 0 or not _is_ident(rest[next_pos - 1])
        right_ok = next_pos + kw_len >= n or not _is_ident(rest[next_pos + kw_len])
        if not left_ok or not right_ok:
            out.append(rest[cur : next_pos + kw_len])
            cur = next_pos + kw_len
            continue
        parsed = parse_ptr_prefix(next_pos + kw_len)
        if parsed is None:
            if _call_targets_scratch_atomic_only(rest, next_pos + kw_len):
                out.append(rest[cur : next_pos + kw_len])
                cur = next_pos + kw_len
                continue
            return None
        idx_start, idx_end, p = parsed
        if is_load:
            if p >= n or rest[p] != ")":
                return None
            out.append(rest[cur:next_pos])
            out.append(f"gPxgArena_0[{rest[idx_start:idx_end]}]")
            cur = p + 1
        else:
            if p >= n or rest[p] != ",":
                return None
            p = skip_ws(p + 1)
            val_start = p
            pdepth = 1
            while p < n and pdepth > 0:
                if rest[p] == "(":
                    pdepth += 1
                elif rest[p] == ")":
                    pdepth -= 1
                    if pdepth == 0:
                        break
                p += 1
            if pdepth != 0:
                return None
            out.append(rest[cur:next_pos])
            out.append(f"gPxgArena_0[{rest[idx_start:idx_end]}] = ({rest[val_start:p]})")
            cur = p + 1

    cand = "".join(out)
    if _ARENA_DECL in cand:
        return None
    if _has_wgsl_rmw_atomics(cand):
        return None
    for m in re.finditer(r"\b(atomicLoad|atomicStore)\b", cand[decl_pos:]):
        if not _call_targets_scratch_atomic_only(cand, decl_pos + m.end()):
            return None
    return cand


def optimize_wgsl_arena_access(wgsl: str, supports_subgroups: bool = True) -> tuple[str, str]:
    if not _has_wgsl_rmw_atomics(wgsl):
        demoted = _try_demote_non_atomic_arena(wgsl)
        if demoted is not None:
            return demoted, "non_atomic"
    if not supports_subgroups:
        return wgsl, "plain_rmw"

    ranges: list[tuple[int, int]] = []
    for m in _DESC_FN_RE.finditer(wgsl):
        brace = m.end() - 1
        depth = 0
        fn_end = -1
        for i in range(brace, len(wgsl)):
            if wgsl[i] == "{":
                depth += 1
            elif wgsl[i] == "}":
                depth -= 1
                if depth == 0:
                    fn_end = i + 1
                    break
        if fn_end >= 0:
            ranges.append((brace + 1, fn_end))
    if not ranges:
        return wgsl, "plain_rmw"

    cand = wgsl
    repl_count = 0
    call_re = re.compile(r"\b(pxgArenaU_0|pxgArenaI_0|pxgArenaF_0|pxgArenaLdU8_0|pxgArenaLdU16_0)\(")
    call_map = {
        "pxgArenaU_0": "_pxgArenaUCoalesced(",
        "pxgArenaI_0": "_pxgArenaICoalesced(",
        "pxgArenaF_0": "_pxgArenaFCoalesced(",
        "pxgArenaLdU8_0": "_pxgArenaU8Coalesced(",
        "pxgArenaLdU16_0": "_pxgArenaU16Coalesced(",
    }
    for b, e in reversed(ranges):
        sub, cnt = call_re.subn(lambda mm: call_map[mm.group(1)], cand[b:e])
        if cnt:
            repl_count += cnt
            cand = cand[:b] + sub + cand[e:]
    if repl_count == 0:
        return wgsl, "plain_rmw"

    decl_pos = cand.find(_ARENA_DECL)
    if decl_pos < 0:
        return wgsl, "plain_rmw"
    cand = cand[: decl_pos + len(_ARENA_DECL)] + _COALESCED_HELPERS + cand[decl_pos + len(_ARENA_DECL) :]
    for pat in (
        "enable subgroups;\r\n",
        "enable subgroups;\n",
        "diagnostic(off, subgroup_uniformity);\r\n",
        "diagnostic(off, subgroup_uniformity);\n",
    ):
        cand = cand.replace(pat, "")
    cand = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" + cand
    return cand, "coalesced_rmw"


HTML_TEMPLATE = """<!doctype html>
<html><body><script type="module">
const res = { ok: false, adapter: null, total: 0, passed: 0, failures: [], compileMs: 0 };
try {
  if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("requestAdapter returned null");
  const info = adapter.info || {};
  const hasSubgroups = __ALLOW_SUBGROUPS__ && adapter.features.has("subgroups") &&
    info.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
  res.adapter = {
    vendor: info.vendor || "",
    architecture: info.architecture || "",
    subgroups: hasSubgroups,
    subgroupMinSize: info.subgroupMinSize,
    subgroupMaxSize: info.subgroupMaxSize,
  };
  const limits = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures: hasSubgroups ? ["subgroups"] : [],
    requiredLimits: {
      maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxBufferSize: limits.maxBufferSize,
      maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX: limits.maxComputeWorkgroupSizeX,
      maxComputeWorkgroupSizeY: limits.maxComputeWorkgroupSizeY,
      maxComputeWorkgroupSizeZ: limits.maxComputeWorkgroupSizeZ,
    },
  });
  device.addEventListener("uncapturederror", (ev) => {});
  const payload = await (await fetch("/shaders.json")).json();
  res.total = payload.length;
  const t0 = performance.now();
  const BATCH = 32;
  for (let i = 0; i < payload.length; i += BATCH) {
    const chunk = payload.slice(i, i + BATCH);
    await Promise.all(chunk.map(async (item) => {
      const m = device.createShaderModule({ code: item.code });
      const infoLog = await m.getCompilationInfo();
      const hasErr = infoLog.messages.some((x) => x.type === "error");
      const msgs = hasErr ? infoLog.messages.map((x) => `${x.lineNum}:${x.message}`).join(" | ") : "";
      if (msgs) {
        res.failures.push({ key: item.key, wg: item.wg, err: msgs });
        return;
      }
      try {
        await device.createComputePipelineAsync({
          layout: "auto",
          compute: { module: m, entryPoint: item.entry },
        });
        res.passed++;
      } catch (e) {
        res.failures.push({ key: item.key, wg: item.wg, err: e.message || String(e) });
      }
    }));
  }
  res.compileMs = Math.round(performance.now() - t0);
  res.ok = res.failures.length === 0 && res.passed === res.total;
} catch (e) {
  res.error = String(e);
}
await fetch("/done", { method: "POST", body: JSON.stringify(res) });
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wgsl-dir", type=Path, default=DEFAULT_WGSL_DIR)
    ap.add_argument("--chrome", type=Path, default=Path(os.environ.get("PX_CHROME_EXE", str(DEFAULT_CHROME))))
    ap.add_argument("--module", action="append")
    ap.add_argument("--entry", action="append")
    ap.add_argument("--no-subgroups", action="store_true")
    args = ap.parse_args()

    manifest_path = args.wgsl_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"missing {manifest_path}", file=sys.stderr)
        return 2
    if not args.chrome.exists():
        print(f"missing Chrome at {args.chrome}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    if args.module:
        mods = set(args.module)
        entries = [e for e in entries if e["module"] in mods]
    if args.entry:
        ents = set(args.entry)
        entries = [e for e in entries if e["entry"] in ents]
    if args.no_subgroups:
        entries = [e for e in entries if e["entry"] not in
                   ("cloth_ogcMidphaseVTLaunchSubgroups", "cloth_ogcMidphaseEELaunchSubgroups")]
    if not entries:
        print("No runnable shaders match the selected entries and device features.", file=sys.stderr)
        return 2

    shaders = []
    non_atomic_count = 0
    coalesced_rmw_count = 0
    for e in entries:
        raw = (args.wgsl_dir / e["wgsl"]).read_text(encoding="utf-8")
        wg = e["workgroup"]
        is_1d_full_waves = wg[0] >= 32 and (wg[0] % 32) == 0 and wg[1] == 1 and wg[2] == 1
        code = (upgrade_wgsl_for_subgroups(raw) if is_1d_full_waves and not args.no_subgroups
                else strip_subgroup_builtin(raw, wg))
        code, mode = optimize_wgsl_arena_access(code, supports_subgroups=not args.no_subgroups)
        if mode == "non_atomic":
            non_atomic_count += 1
        elif mode == "coalesced_rmw":
            coalesced_rmw_count += 1
        shaders.append({
            "key": f"{e['module']}::{e['entry']}",
            "entry": e["entry"],
            "wg": wg,
            "code": code,
        })
    shaders_json = json.dumps(shaders).encode("utf-8")

    done_ev = threading.Event()
    result_box: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            if self.path == "/index.html":
                body = HTML_TEMPLATE.replace("__ALLOW_SUBGROUPS__", json.dumps(not args.no_subgroups)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/shaders.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(shaders_json)))
                self.end_headers()
                self.wfile.write(shaders_json)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/done":
                ln = int(self.headers.get("Content-Length", 0))
                result_box.append(json.loads(self.rfile.read(ln).decode("utf-8")))
                self.send_response(200)
                self.end_headers()
                done_ev.set()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    with tempfile.TemporaryDirectory() as td:
        proc = subprocess.Popen(
            [
                str(args.chrome),
                "--headless=new",
                "--no-first-run",
                "--disable-gpu-sandbox",
                "--force_high_performance_gpu",
                f"--user-data-dir={td}\\prof",
                f"http://127.0.0.1:{port}/index.html",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        ok_wait = done_ev.wait(timeout=180)
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    srv.shutdown()

    if not ok_wait or not result_box:
        print("[DAWN_WGSL] FAIL: timed out waiting for Chrome", file=sys.stderr)
        return 1

    res = result_box[0]
    if "error" in res:
        print(f"[DAWN_WGSL] ERROR: {res['error']}", file=sys.stderr)
        return 1
    ad = res.get("adapter") or {}
    print(
        f"[DAWN_WGSL] adapter={ad.get('vendor')} ({ad.get('architecture')}) "
        f"subgroups={ad.get('subgroups')} min={ad.get('subgroupMinSize')} "
        f"max={ad.get('subgroupMaxSize')} compileMs={res.get('compileMs')}"
    )
    for f in res.get("failures", []):
        msg = " | ".join(line.strip() for line in f["err"].splitlines()[:6] if line.strip())
        print(f"  FAIL {f['key']} wg={f['wg']} -> {msg[:360]}")
    print(f"[DAWN_WGSL] RESULT {res['passed']}/{res['total']} pipelines (nonAtomic={non_atomic_count} coalescedRmw={coalesced_rmw_count})")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
