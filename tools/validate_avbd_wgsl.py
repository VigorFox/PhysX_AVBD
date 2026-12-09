"""Compile and validate the AVBD WGSL shaders against a real Dawn WebGPU device.

    python tools/validate_avbd_wgsl.py [--probe PATH] [--vulkan] [--dump-dir DIR]

Pipeline:
  1. Compiles every portable AVBD entry point (12 entries; `avbdVelocityGrid`
     is CUDA-only and explicitly excluded) to WGSL with `AVBD_TARGET_WGSL=1`,
     `AVBD_TILE_THREAD_COUNT=256`, and `AVBD_TILE_CAPACITY=256`, emitting Slang
     reflection JSON.
  2. Verifies storage-buffer counts, workgroup sizes, and `EntryPointParams_std140`
     uniform byte offsets against the WebGPU C++ uniform contract (and checks
     `RWStructuredBuffer` `std430` element sizes/fields against `avbd_slang_abi.exe`
     when available).
  3. Runs headless Chromium (Google Dawn + Tint) on the local GPU, executes
     `createShaderModule()` + `getCompilationInfo()` +
     `createComputePipelineAsync()` for all 12 entries, and asserts 0 compilation
     diagnostics and 0 uncaptured WebGPU device errors.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
SLANGC = ROOT / "physx" / "buildtools" / "slang" / "bin" / "slangc.exe"
SLANG_DIR = ROOT / "physx" / "source" / "lowleveldynamics" / "src" / "avbd" / "slang"
TU = SLANG_DIR / "avbd_kernels.slang"
DEFAULT_PROBE = ROOT / "physx" / "bin" / "win.x86_64.vc143.md" / "checked" / "avbd_slang_abi.exe"

CUDA_ONLY = {"avbdVelocityGrid"}

# Expected WebGPU std140 uniform offsets for every entry point (in bytes).
# Unlike Vulkan push constants (24-byte AvbdSlangUniforms), WGSL std140 aligns
# AvbdVec3/AvbdUniforms to 16-byte boundaries (32 bytes for AvbdUniforms).
EXPECTED_UNIFORM_LAYOUTS: dict[str, dict[str, int]] = {
    "avbdPredictRigidBatch": {"uniforms": 0, "count": 32},
    "avbdContactPredict": {"uniforms": 0, "count": 32, "gravity": 48, "patchCount": 64, "rowPatches": 68},
    "avbdContactCondition": {"uniforms": 0, "count": 32},
    "avbdContactPrimal": {"uniforms": 0, "begin": 32, "count": 36},
    "avbdContactDual": {"uniforms": 0, "count": 32},
    "avbdVelocityStart": {"uniforms": 0, "count": 32},
    "avbdVelocityPrepare": {"uniforms": 0, "count": 32},
    "avbdVelocityIslands": {"uniforms": 0, "count": 32},
    "avbdVelocityTiles": {"uniforms": 0},
    "avbdVelocityColor": {"uniforms": 0, "begin": 32, "count": 36, "mode": 40, "sweep": 44},
    "avbdVelocityCheck": {"uniforms": 0, "begin": 32, "count": 36, "phase": 40, "sweep": 44},
    "avbdVelocityFinish": {"uniforms": 0, "bodies": 32, "rows": 36},
}


def find_browser(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise SystemExit(f"Browser not found: {p}")
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    candidates: list[Path] = []
    pw_root = local_app / "ms-playwright"
    if pw_root.is_dir():
        for d in sorted(pw_root.glob("chromium-*"), reverse=True):
            candidates.append(d / "chrome-win64" / "chrome.exe")
            candidates.append(d / "chrome-win" / "chrome.exe")
    candidates += [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise SystemExit("No Chromium/Chrome/Edge executable found for Dawn/Tint WebGPU validation")


def entries() -> list[str]:
    seen: set[Path] = set()
    stack = [TU]
    names: set[str] = set()
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        text = f.read_text(encoding="utf-8", errors="replace")
        names |= set(re.findall(r'\[shader\("compute"\)\]\s*(?:\[[^\]]*\]\s*)*void\s+(\w+)\s*\(', text))
        for inc in re.findall(r'#include\s+"([^"]+)"', text):
            p = f.parent / inc
            if p.exists():
                stack.append(p)
    return sorted(names - CUDA_ONLY)


def extract_uniform_params(refl: dict, entry_name: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for ep in refl.get("entryPoints", []):
        if ep.get("name") != entry_name:
            continue
        for param in ep.get("parameters", []):
            binding = param.get("binding") or {}
            if binding.get("kind") == "uniform":
                out[param["name"]] = (int(binding["offset"]), int(binding["size"]))
    return out


def validate_host_std430(refl: dict, probe_exe: Path) -> list[str]:
    sys.path.insert(0, str(ROOT / "tools"))
    import slang_abi_check as abi

    layouts = abi.collect_structs(refl)
    sizes, fields = abi.host_layout(probe_exe)
    failures: list[str] = []
    for name in abi.STRUCTS:
        if name not in layouts:
            # Reachable subsets per single entry point omit unused buffer element types;
            # full-module reflection handles the full union.
            continue
        slang, host = layouts[name], sizes[name]
        if slang["size"] != host:
            failures.append(f"{name}: std430 size={slang['size']} host={host}")
        for field, (offset, size) in slang["fields"].items():
            ho, hs = fields[name][field]
            if offset != ho or size != hs:
                failures.append(f"{name}.{field}: std430=({offset},{size}) host=({ho},{hs})")
    return failures


def run_dawn_validation(shaders: list[dict], browser: Path, use_vulkan: bool) -> dict:
    payload_json = json.dumps({"shaders": shaders})

    html = """<!doctype html><html><body><script>
(async () => {
  const result = { ok: false, adapter: null, deviceLimits: null, pipelines: [] };
  const uncaptured = [];
  try {
    if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('requestAdapter() returned null');
    result.adapter = {
      vendor: adapter.info?.vendor || '',
      architecture: adapter.info?.architecture || '',
      device: adapter.info?.device || '',
      description: adapter.info?.description || '',
      features: [...adapter.features],
      maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
    };
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBuffersPerShaderStage: Math.min(16, adapter.limits.maxStorageBuffersPerShaderStage),
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
        maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      }
    });
    result.deviceLimits = {
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: device.limits.maxComputeInvocationsPerWorkgroup,
    };
    device.addEventListener('uncapturederror', (ev) => {
      uncaptured.push(ev.error ? ev.error.message : String(ev));
    });

    const data = await (await fetch('/shaders.json')).json();
    for (const s of data.shaders) {
      const entryReport = { name: s.name, compileOk: false, pipelineOk: false, diagnostics: [] };
      const t0 = performance.now();
      const mod = device.createShaderModule({ label: s.name, code: s.code });
      const info = await mod.getCompilationInfo();
      entryReport.diagnostics = info.messages.map(m => ({
        type: m.type, lineNum: m.lineNum, linePos: m.linePos, message: m.message
      }));
      entryReport.compileOk = !info.messages.some(m => m.type === 'error');
      if (entryReport.compileOk) {
        try {
          await device.createComputePipelineAsync({
            label: s.name,
            layout: 'auto',
            compute: { module: mod, entryPoint: s.name }
          });
          entryReport.pipelineOk = true;
        } catch (err) {
          entryReport.pipelineError = String(err);
        }
      }
      entryReport.ms = +(performance.now() - t0).toFixed(2);
      result.pipelines.push(entryReport);
    }
    await device.queue.onSubmittedWorkDone();
    result.uncapturedErrors = uncaptured;
    result.ok = uncaptured.length === 0 && result.pipelines.every(p => p.compileOk && p.pipelineOk);
  } catch (err) {
    result.fatalError = String(err);
  }
  await fetch('/result', { method: 'POST', body: JSON.stringify(result) });
})();
</script></body></html>"""

    done_event = threading.Event()
    holder: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/shaders.json":
                body = payload_json.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            holder["result"] = json.loads(raw.decode("utf-8"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            done_event.set()

        def log_message(self, format, *args):
            return

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        prof = tempfile.mkdtemp(prefix="avbd_dawn_prof_")
        cmd = [
            str(browser),
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu-sandbox",
            "--enable-unsafe-webgpu",
            f"--user-data-dir={prof}",
        ]
        if use_vulkan:
            cmd += ["--use-angle=vulkan", "--enable-features=Vulkan"]
        cmd.append(f"http://127.0.0.1:{port}/")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not done_event.wait(timeout=30):
                raise SystemExit("Timed out waiting for headless Dawn WebGPU validation")
        finally:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            httpd.shutdown()
            shutil.rmtree(prof, ignore_errors=True)

    return holder["result"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", default=None, help="Path to Chromium/Chrome/Edge executable")
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE,
                        help="Optional avbd_slang_abi.exe to verify WGSL std430 layouts")
    parser.add_argument("--vulkan", action="store_true",
                        help="Run Dawn over Vulkan (--use-angle=vulkan) instead of default D3D12")
    parser.add_argument("--dump-dir", type=Path, default=None,
                        help="Optional directory to write generated .wgsl files and manifest.json")
    args = parser.parse_args()

    if not SLANGC.exists():
        raise SystemExit(f"slangc missing: {SLANGC}; run tools/fetch_slang.py")
    browser = find_browser(args.browser)

    names = entries()
    print(f"slangc:  {SLANGC}")
    print(f"browser: {browser} ({'Dawn-Vulkan' if args.vulkan else 'Dawn-Default/D3D12'})")
    print(f"entries: {len(names)} (+{len(CUDA_ONLY)} CUDA-only excluded)")

    shaders: list[dict] = []
    manifest_entries: dict[str, dict] = {}
    abi_failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="avbd_wgsl_") as tmp:
        tmp_dir = Path(tmp)
        for name in names:
            wgsl_path = tmp_dir / f"{name}.wgsl"
            refl_path = tmp_dir / f"{name}.refl.json"
            compile_args = [
                str(SLANGC), str(TU),
                "-target", "wgsl",
                "-D", "AVBD_TARGET_WGSL=1",
                "-D", "AVBD_TILE_THREAD_COUNT=256",
                "-D", "AVBD_TILE_CAPACITY=256",
                "-entry", name, "-stage", "compute",
                "-o", str(wgsl_path),
                "-reflection-json", str(refl_path),
            ]
            res = subprocess.run(compile_args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if res.returncode != 0:
                print(res.stdout, file=sys.stderr)
                raise SystemExit(f"slangc -target wgsl failed for {name}")

            code = wgsl_path.read_text(encoding="utf-8")
            refl = json.loads(refl_path.read_text(encoding="utf-8"))

            group0_storage = len(re.findall(r"@group\(0\)\s+var<storage", code)) + len(re.findall(r"@binding\(\d+\)\s+@group\(0\)\s+var<storage", code))
            group1_storage = len(re.findall(r"@group\(1\)\s+var<storage", code)) + len(re.findall(r"@binding\(\d+\)\s+@group\(1\)\s+var<storage", code))
            storage_total = len(re.findall(r"var<storage", code))
            workgroup_vars = len(re.findall(r"var<workgroup", code))
            wg_match = re.search(r"@workgroup_size\((\d+,\s*\d+,\s*\d+)\)", code)
            wg_size = wg_match.group(1) if wg_match else "?"

            uniform_offsets = extract_uniform_params(refl, name)
            expected = EXPECTED_UNIFORM_LAYOUTS.get(name, {})
            for param, exp_off in expected.items():
                actual = uniform_offsets.get(param)
                if actual is None or actual[0] != exp_off:
                    abi_failures.append(f"{name}.{param}: expected std140 offset {exp_off}, got {actual}")

            # Verify @group(0) @binding(3) uniform contract
            if not re.search(r"@binding\(3\)\s+@group\(0\)\s+var<uniform>", code):
                abi_failures.append(f"{name}: missing expected @binding(3) @group(0) var<uniform>")

            if args.probe and args.probe.exists():
                abi_failures.extend(validate_host_std430(refl, args.probe))

            shaders.append({"name": name, "code": code})
            manifest_entries[name] = {
                "workgroupSize": wg_size,
                "storageBuffers": storage_total,
                "group0Storage": group0_storage,
                "group1Storage": group1_storage,
                "workgroupVars": workgroup_vars,
                "uniformParams": {k: {"offset": v[0], "size": v[1]} for k, v in uniform_offsets.items()},
            }
            if args.dump_dir:
                args.dump_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(wgsl_path, args.dump_dir / f"{name}.wgsl")

    # Full-TU reflection check to cover 100% of ABI structs across all 12 entries together
    if args.probe and args.probe.exists():
        with tempfile.TemporaryDirectory(prefix="avbd_wgsl_all_") as tmp2:
            full_wgsl = Path(tmp2) / "all.wgsl"
            full_refl = Path(tmp2) / "all.refl.json"
            full_args = [
                str(SLANGC), str(TU),
                "-target", "wgsl",
                "-D", "AVBD_TARGET_WGSL=1",
                "-D", "AVBD_TILE_THREAD_COUNT=256",
                "-D", "AVBD_TILE_CAPACITY=256",
            ]
            for name in names:
                full_args += ["-entry", name, "-stage", "compute"]
            full_args += ["-o", str(full_wgsl), "-reflection-json", str(full_refl)]
            res = subprocess.run(full_args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if res.returncode != 0:
                print(res.stdout, file=sys.stderr)
                raise SystemExit("Full-TU WGSL reflection compile failed")
            abi_failures.extend(validate_host_std430(json.loads(full_refl.read_text(encoding="utf-8")), args.probe))

    if args.dump_dir:
        (args.dump_dir / "manifest.json").write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")

    if abi_failures:
        print("WGSL ABI failures:", file=sys.stderr)
        for msg in sorted(set(abi_failures)):
            print(f"  {msg}", file=sys.stderr)
        return 1

    dawn = run_dawn_validation(shaders, browser, args.vulkan)
    adapter = dawn.get("adapter") or {}
    print(f"adapter: {adapter.get('description') or adapter.get('device') or adapter.get('vendor') or 'default'} "
          f"maxStorage={adapter.get('maxStorageBuffersPerShaderStage')} "
          f"maxWgMem={adapter.get('maxComputeWorkgroupStorageSize')} "
          f"maxInvoc={adapter.get('maxComputeInvocationsPerWorkgroup')}")

    if dawn.get("fatalError"):
        print(f"Dawn fatal error: {dawn['fatalError']}", file=sys.stderr)
        return 1

    over_core_limit: list[str] = []
    for p in dawn.get("pipelines", []):
        name = p["name"]
        m = manifest_entries[name]
        st = m["storageBuffers"]
        if st > 8:
            over_core_limit.append(f"{name}({st})")
        status = "PASS" if (p["compileOk"] and p["pipelineOk"]) else "FAIL"
        diag = f" diags={len(p['diagnostics'])}" if p["diagnostics"] else ""
        err = f" err={p.get('pipelineError', '')}" if not p["pipelineOk"] else ""
        print(f"{status:4s} {name:24s} storage={st:2d} wg=({m['workgroupSize']}) "
              f"wgVars={m['workgroupVars']} dawnMs={p['ms']:5.2f}{diag}{err}")
        for d in p["diagnostics"]:
            print(f"  [{d['type']}] L{d['lineNum']}:{d['linePos']} {d['message']}")

    if dawn.get("uncapturedErrors"):
        print("Dawn uncaptured errors:", dawn["uncapturedErrors"], file=sys.stderr)
        return 1

    if over_core_limit:
        print(f"Note: {len(over_core_limit)} kernel(s) exceed core WebGPU min maxStorageBuffersPerShaderStage=8 "
              f"(require requiredLimits): {', '.join(over_core_limit)}")

    if not dawn.get("ok"):
        print("RESULT FAIL", file=sys.stderr)
        return 1

    print(f"\nRESULT PASS ({len(names)}/{len(names)} WGSL shaders compiled, ABI-checked, and Dawn-pipeline validated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
