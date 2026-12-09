"""Compile and run PhysX GPU WebGPU tests (W-M1 + M2 V1/V2/V3) in Chrome 158 WASM64 + JSPI."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMSDK = ROOT / "physx" / "buildtools" / "emsdk"
DEFAULT_BUILD = ROOT / "physx" / "compiler" / "emscripten-wasm64"
DEFAULT_WGSL_DIR = (
    ROOT / "physx" / "compiler" / "vc17win64-slang-gpu" / "out" / "bin"
    / "win.x86_64.vc143.md" / "checked" / "pxg_wgsl"
)
DEFAULT_CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def find_static_libs(build_dir: Path, config: str = "checked") -> list[Path]:
    needed = [
        ("PhysXGpu", ["libPhysXGpu_static_64.a", "libPhysXGpu_64.a", "libPhysXGpu_static_32.a", "libPhysXGpu_32.a"]),
        ("PhysXExtensions", ["libPhysXExtensions_static_64.a", "libPhysXExtensions_64.a", "libPhysXExtensions_static_32.a", "libPhysXExtensions_32.a"]),
        ("PhysX", ["libPhysX_static_64.a", "libPhysX_64.a", "libPhysX_static_32.a", "libPhysX_32.a"]),
        ("PhysXCooking", ["libPhysXCooking_static_64.a", "libPhysXCooking_64.a", "libPhysXCooking_static_32.a", "libPhysXCooking_32.a"]),
        ("PhysXCommon", ["libPhysXCommon_static_64.a", "libPhysXCommon_64.a", "libPhysXCommon_static_32.a", "libPhysXCommon_32.a"]),
        ("PhysXPvdSDK", ["libPhysXPvdSDK_static_64.a", "libPhysXPvdSDK_64.a", "libPhysXPvdSDK_static_32.a", "libPhysXPvdSDK_32.a"]),
        ("PhysXFoundation", ["libPhysXFoundation_static_64.a", "libPhysXFoundation_64.a", "libPhysXFoundation_static_32.a", "libPhysXFoundation_32.a"]),
    ]
    roots = [
        ROOT / "physx" / "lib" / "bin" / "emscripten.wasm64" / config,
        build_dir / "out" / "bin" / "emscripten.wasm64" / config,
        build_dir / "out" / "lib" / "emscripten.wasm64" / config,
        ROOT / "physx" / "bin" / "emscripten.wasm64" / config,
        build_dir,
    ]
    all_a: dict[str, Path] = {}
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*.a"):
            if p.name not in all_a:
                all_a[p.name] = p
    result: list[Path] = []
    missing: list[str] = []
    for label, cands in needed:
        hit = next((all_a[c] for c in cands if c in all_a), None)
        if hit:
            result.append(hit)
        else:
            missing.append(f"{label} ({'/'.join(cands)})")
    if missing:
        raise FileNotFoundError(f"Missing emscripten-wasm64 static libs under {build_dir}: {missing}")
    return result


def build_wasm_target(
    empp: Path,
    cpp_path: Path,
    out_js: Path,
    libs: list[Path],
    pak_dir: Path,
) -> None:
    physx_root = ROOT / "physx"
    cmd = [
        str(empp),
        str(cpp_path),
        "-o", str(out_js),
        "-O3",
        "-std=c++17",
        "-sMEMORY64=1",
        "-msimd128",
        "-msse2",
        "-sJSPI=1",
        "-sALLOW_MEMORY_GROWTH=1",
        "-sINITIAL_MEMORY=268435456",
        "-sMAXIMUM_MEMORY=4294967296",
        "-sSTACK_SIZE=4194304",
        "-sEXIT_RUNTIME=1",
        "-DPX_PHYSX_STATIC_LIB",
        "-DPX_PHYSX_GPU_STATIC",
        "-DPX_PHYSX_GPU_SLANG=1",
        "-DNDEBUG",
        "-DPX_CHECKED=1",
        f"-I{physx_root / 'include'}",
        f"-I{physx_root / 'include' / 'cudamanager'}",
        f"-I{physx_root / 'source' / 'foundation' / 'include'}",
        "-Wl,--start-group",
        *[str(p) for p in libs],
        "-Wl,--end-group",
        "--preload-file", f"{pak_dir}@/pxg_wgsl",
    ]
    env = os.environ.copy()
    for bad in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "INCLUDE", "LIB"):
        env.pop(bad, None)
    emsdk_root = empp.parents[2]
    env["EMSDK"] = str(emsdk_root)
    node_dirs = list((emsdk_root / "node").glob("*/bin")) or list((emsdk_root / "node").glob("*"))
    if node_dirs:
        nexe = node_dirs[0] / ("node.exe" if os.name == "nt" else "node")
        if nexe.exists():
            env["EMSDK_NODE"] = str(nexe)
    py_dirs = list((emsdk_root / "python").glob("*"))
    if py_dirs:
        pexe = py_dirs[0] / ("python.exe" if os.name == "nt" else "python")
        if pexe.exists():
            env["EMSDK_PYTHON"] = str(pexe)
    env["PATH"] = str(empp.parent) + os.pathsep + env.get("PATH", "")
    print(f"[WASM_E2E] linking {cpp_path.name} -> {out_js.name}")
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode != 0:
        print(r.stdout)
        raise RuntimeError(f"em++ failed for {cpp_path.name} (exit {r.returncode})")


HARNESS_HTML = """<!doctype html>
<html><body><script>
const state = {
  done: false,
  exitCode: -1,
  logs: [],
  errs: [],
  sawLiveArenaBuffer: false,
  sawSharedDevice: false,
  maxArenaBytes: 0,
  lastStats: null,
  compiledKernelsCount: 0,
  compiledKernels: [],
  hasPrewarmFn: false,
  harnessError: null,
};

function sampleBridge() {
  const b = globalThis.__pxWebGpu;
  if (!b) return;
  try {
    const dev = b.getDevice();
    const buf = b.getArenaBuffer();
    const sz = b.getArenaSize();
    const st = b.getStats();
    const ck = (typeof b.getCompiledKernels === 'function') ? b.getCompiledKernels() : [];
    if (typeof GPUBuffer !== 'undefined' && buf instanceof GPUBuffer) {
      state.sawLiveArenaBuffer = true;
    }
    if (window.__sharedGpuDevice && dev === window.__sharedGpuDevice) {
      state.sawSharedDevice = true;
    }
    if (sz > state.maxArenaBytes) state.maxArenaBytes = sz;
    if (st) state.lastStats = st;
    if (Array.isArray(ck)) {
      state.compiledKernelsCount = ck.length;
      state.compiledKernels = ck;
    }
    state.hasPrewarmFn = (typeof b.prewarmKernels === 'function');
  } catch (e) {
    state.harnessError = String(e);
  }
}

function postLog(kind, msg) {
  try {
    fetch('/log', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ kind, msg: String(msg) }),
      keepalive: true,
    }).catch(() => {});
  } catch (_e) {}
}

window.addEventListener('error', (ev) => {
  const m = 'window.error: ' + (ev && ev.message ? ev.message : String(ev));
  state.errs.push(m);
  postLog('err', m);
});
window.addEventListener('unhandledrejection', (ev) => {
  const r = ev && ev.reason;
  const m = 'unhandledrejection: ' + (r && r.stack ? r.stack : String(r));
  state.errs.push(m);
  postLog('err', m);
  finish(96);
});

async function finish(code) {
  state.exitCode = code;
  sampleBridge();
  state.done = true;
  try {
    await fetch('/result', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(state),
    });
  } catch (_e) {}
  document.title = 'DONE:' + code;
}

(async () => {
  try {
    const cfg = __CONFIG_JSON__;
    let preDev = null;
    let preInfo = null;
    if (cfg.preinitDevice) {
      if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) throw new Error('requestAdapter returned null');
      const info = adapter.info || {};
      const wantSg = cfg.allowSubgroups && !!(adapter.features && adapter.features.has('subgroups') &&
        info.subgroupMinSize === 32 && info.subgroupMaxSize === 32);
      const al = adapter.limits;
      preDev = await adapter.requestDevice({
        requiredFeatures: wantSg ? ['subgroups'] : [],
        requiredLimits: {
          maxStorageBuffersPerShaderStage: Math.min(al.maxStorageBuffersPerShaderStage || 8, 16),
          maxStorageBufferBindingSize: al.maxStorageBufferBindingSize,
          maxBufferSize: al.maxBufferSize,
          maxComputeWorkgroupStorageSize: al.maxComputeWorkgroupStorageSize,
          maxComputeInvocationsPerWorkgroup: al.maxComputeInvocationsPerWorkgroup,
          maxComputeWorkgroupSizeX: al.maxComputeWorkgroupSizeX,
          maxComputeWorkgroupSizeY: al.maxComputeWorkgroupSizeY,
          maxComputeWorkgroupSizeZ: al.maxComputeWorkgroupSizeZ,
        },
      });
      window.__sharedGpuDevice = preDev;
      preInfo = {
        vendor: info.vendor || '',
        architecture: info.architecture || '',
        device: info.device || '',
        description: info.description || '',
        type: info.type || '',
        subgroupMinSize: info.subgroupMinSize || 0,
        subgroupMaxSize: info.subgroupMaxSize || 0,
      };
    }

    globalThis.Module = {
      arguments: cfg.argv,
      preinitializedWebGPUDevice: preDev,
      preinitializedWebGPUAdapterInfo: preInfo,
      prewarmWebGPUKernels: cfg.prewarmKernels || null,
      print: (txt) => {
        state.logs.push(txt);
        postLog('out', txt);
        sampleBridge();
      },
      printErr: (txt) => {
        state.errs.push(txt);
        postLog('err', txt);
        sampleBridge();
      },
      onExit: (code) => { finish(code); },
      onAbort: (what) => {
        state.harnessError = 'abort: ' + String(what);
        postLog('err', state.harnessError);
        finish(99);
      },
    };
    postLog('info', 'loading ' + cfg.scriptName + ' preDev=' + !!preDev);

    const s = document.createElement('script');
    s.src = cfg.scriptName;
    s.onerror = () => {
      state.harnessError = 'failed to load ' + cfg.scriptName;
      finish(98);
    };
    document.body.appendChild(s);
  } catch (e) {
    state.harnessError = String(e && e.stack ? e.stack : e);
    finish(97);
  }
})();
</script></body></html>
"""


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, result_holder: dict, result_event: threading.Event, **kwargs):
        self._result_holder = result_holder
        self._result_event = result_event
        super().__init__(*args, **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def do_POST(self):
        if self.path == "/log":
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln)
            obj = json.loads(raw.decode("utf-8"))
            print(f"[CHROME:{obj.get('kind', '?')}] {obj.get('msg', '')}", flush=True)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/result":
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln)
            self._result_holder["data"] = json.loads(raw.decode("utf-8"))
            self._result_event.set()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):
        return


def run_in_chrome(
    chrome: Path,
    work_dir: Path,
    script_name: str,
    argv: list[str],
    preinit_device: bool,
    timeout_s: int,
    allow_subgroups: bool = True,
    prewarm_kernels: list[str] | str | None = None,
) -> dict:
    cfg = {
        "scriptName": script_name,
        "argv": argv,
        "preinitDevice": preinit_device,
        "allowSubgroups": allow_subgroups,
        "prewarmKernels": prewarm_kernels,
    }
    (work_dir / "harness.html").write_text(
        HARNESS_HTML.replace("__CONFIG_JSON__", json.dumps(cfg)),
        encoding="utf-8",
    )
    holder: dict = {}
    done_ev = threading.Event()
    handler = functools.partial(
        QuietHandler,
        directory=str(work_dir),
        result_holder=holder,
        result_event=done_ev,
    )
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    prof = tempfile.mkdtemp(prefix="pxg_chrome_prof_")
    cmd = [
        str(chrome),
        "--headless=new",
        "--no-first-run",
        "--disable-gpu-sandbox",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
        "--disable-backgrounding-occluded-windows",
        f"--user-data-dir={prof}",
        f"http://127.0.0.1:{port}/harness.html",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        ok = done_ev.wait(timeout=timeout_s)
        if not ok:
            raise TimeoutError(f"Chrome timed out after {timeout_s}s waiting for {script_name}")
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(prof, ignore_errors=True)

    return holder["data"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emsdk", type=Path, default=DEFAULT_EMSDK)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD)
    ap.add_argument("--pak-dir", type=Path, default=DEFAULT_WGSL_DIR)
    ap.add_argument("--chrome", type=Path, default=DEFAULT_CHROME)
    ap.add_argument("--suites", default="v1,v2,v3")
    ap.add_argument("--skip-m1", action="store_true")
    ap.add_argument("--no-subgroups", action="store_true")
    ap.add_argument("--prewarm-demo", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    empp = args.emsdk / "upstream" / "emscripten" / ("em++.bat" if os.name == "nt" else "em++")
    if not empp.exists():
        print(f"missing {empp}", file=sys.stderr)
        return 2
    if not args.chrome.exists():
        print(f"missing chrome at {args.chrome}", file=sys.stderr)
        return 2
    pak_dir = args.pak_dir.resolve()
    if not (pak_dir / "manifest.json").exists():
        print(f"missing full pxg_wgsl manifest in {pak_dir}", file=sys.stderr)
        return 2

    libs = find_static_libs(args.build_dir.resolve())

    with tempfile.TemporaryDirectory(prefix="pxg_wasm_e2e_") as tmp:
        work = Path(tmp)

        if not args.skip_m1:
            m1_js = work / "pxg_w_m1.js"
            build_wasm_target(empp, ROOT / "tools" / "pxg_webgpu_m1_smoke.cpp", m1_js, libs, pak_dir)
            t0 = time.time()
            res_m1 = run_in_chrome(args.chrome, work, "pxg_w_m1.js", [], True, args.timeout, not args.no_subgroups)
            dt = time.time() - t0
            for ln in res_m1.get("logs", []):
                print(ln)
            for ln in res_m1.get("errs", []):
                print(ln, file=sys.stderr)
            print(f"[WASM_M1] exit={res_m1.get('exitCode')} wall={dt:.2f}s stats={res_m1.get('lastStats')} arena={res_m1.get('sawLiveArenaBuffer')} sharedDev={res_m1.get('sawSharedDevice')} compiledKernels={res_m1.get('compiledKernelsCount')} hasPrewarmFn={res_m1.get('hasPrewarmFn')}")
            if res_m1.get("exitCode") != 0 or "GATE_W_M1 PASS" not in "\n".join(res_m1.get("logs", [])):
                print("FAIL: WASM GATE_W_M1 failed", file=sys.stderr)
                return 1
            if not res_m1.get("sawLiveArenaBuffer") or not res_m1.get("sawSharedDevice"):
                print("FAIL: zero-copy GPUBuffer or shared GPUDevice check failed in M1", file=sys.stderr)
                return 1
            st = res_m1.get("lastStats") or {}
            if st.get("uncapturedErrors", -1) != 0:
                print(f"FAIL: uncapturedErrors={st.get('uncapturedErrors')}", file=sys.stderr)
                return 1

        e2e_js = work / "pxg_m2_e2e.js"
        build_wasm_target(empp, ROOT / "tools" / "pxg_vulkan_e2e.cpp", e2e_js, libs, pak_dir)
        t0 = time.time()
        res_m2 = run_in_chrome(args.chrome, work, "pxg_m2_e2e.js", [args.suites], True, args.timeout, not args.no_subgroups)
        dt = time.time() - t0
        for ln in res_m2.get("logs", []):
            print(ln)
        for ln in res_m2.get("errs", []):
            print(ln, file=sys.stderr)
        print(f"[WASM_M2] exit={res_m2.get('exitCode')} wall={dt:.2f}s stats={res_m2.get('lastStats')} arena={res_m2.get('sawLiveArenaBuffer')} sharedDev={res_m2.get('sawSharedDevice')} compiledKernels={res_m2.get('compiledKernelsCount')} hasPrewarmFn={res_m2.get('hasPrewarmFn')}")
        if res_m2.get("harnessError"):
            print(f"FAIL: harnessError={res_m2.get('harnessError')}", file=sys.stderr)
            return 1
        if res_m2.get("exitCode") != 0 or "GATE_M2 PASS" not in "\n".join(res_m2.get("logs", [])):
            print("FAIL: WASM GATE_M2 failed", file=sys.stderr)
            return 1
        if not res_m2.get("sawLiveArenaBuffer") or not res_m2.get("sawSharedDevice"):
            print("FAIL: zero-copy GPUBuffer or shared GPUDevice check failed in M2", file=sys.stderr)
            return 1
        st = res_m2.get("lastStats") or {}
        if st.get("uncapturedErrors", -1) != 0:
            print(f"FAIL: uncapturedErrors={st.get('uncapturedErrors')}", file=sys.stderr)
            return 1

        if args.prewarm_demo and res_m2.get("compiledKernels"):
            t0_pw = time.time()
            res_pw = run_in_chrome(
                args.chrome,
                work,
                "pxg_m2_e2e.js",
                [args.suites],
                True,
                args.timeout,
                not args.no_subgroups,
                prewarm_kernels=res_m2["compiledKernels"],
            )
            dt_pw = time.time() - t0_pw
            for ln in res_pw.get("logs", []):
                print(ln)
            for ln in res_pw.get("errs", []):
                print(ln, file=sys.stderr)
            print(f"[WASM_PREWARM] exit={res_pw.get('exitCode')} wall={dt_pw:.2f}s stats={res_pw.get('lastStats')} compiledKernels={res_pw.get('compiledKernelsCount')}")
            if res_pw.get("harnessError") or res_pw.get("exitCode") != 0 or "GATE_M2 PASS" not in "\n".join(res_pw.get("logs", [])):
                print("FAIL: WASM PREWARM pass failed", file=sys.stderr)
                return 1
            st_pw = res_pw.get("lastStats") or {}
            if st_pw.get("uncapturedErrors", -1) != 0:
                print(f"FAIL: prewarm uncapturedErrors={st_pw.get('uncapturedErrors')}", file=sys.stderr)
                return 1

    print("[WASM_E2E] ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
