"""Exercise the O and R buttons on the built WebGPU DeformableSurface demo.

Run python tools/verify_webgpu_cloth_reset.py after building deformable_surface.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import build_webgpu_snippets as web


# Instrument a temporary viewer only. Sample the indexed mesh presented to WebGL
# and use the first 15 free-fall frames as the reference before any contacts.
PROBE = """
<script>
(() => {
  const viewer = globalThis.__pxSnippetViewer, draw = viewer.drawFrame;
  const events = {110: 'O', 120: 'R', 235: 'R', 345: 'O', 355: 'R'};
  const heights = [];
  let initial, reset = 0, error = 0, count = 0, y1;
  viewer.drawFrame = (ms, frame, stepped) => {
    draw(ms, frame, stepped);
    if (!stepped) return;
    const v = frameData.dynIdxVerts, n = frameData.dynIdxVertCount;
    if (frame === 1) initial = v.slice();
    if (frame <= 15) heights[frame] = v[1];
    const age = frame - reset;
    if (age >= 1 && age <= 15) {
      if (age === 1) y1 = v[1];
      // A vertex has nine floats (xyz, normal, color). NaN/Inf produces
      // a null error in the JSON report and must fail validation.
      for (let i = 0; i < n * 9; i += 9) {
        error = Math.max(error, Math.abs(v[i] - initial[i]),
                         Math.abs(v[i+1] - heights[age]), Math.abs(v[i+2] - initial[i+2]));
      }
      if (n === 40000) count++;
      if (age === 15) {
        Module.print('[CLOTH_RESET] ' + JSON.stringify({
          reset, count, error, y1, y15: v[1],
          ogc: actionButtons.O.classList.contains('active')
        }));
      }
    }
    const key = events[frame];
    if (key === 'R') { reset = frame; error = 0; count = 0; }
    if (key) actionButtons[key].click();
  };
})();
</script>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=web.DEFAULT_OUT_DIR)
    ap.add_argument("--chrome", type=Path, default=Path(os.environ.get("PX_CHROME_EXE", str(web.DEFAULT_CHROME))))
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="pxg_cloth_reset_") as tmp:
        out = Path(tmp)
        for name in (
            "deformable_surface.js",
            "deformable_surface.wasm.js",
            "pxg_wgsl.data.js",
            "prewarm_manifest.js",
            "prewarm_manifest.json",
        ):
            src = args.out_dir / name
            if src.exists():
                shutil.copy2(src, out / name)
        viewer = (args.out_dir / "viewer.html").read_text(encoding="utf-8")
        (out / "viewer.html").write_text(viewer.replace("</body>", PROBE + "</body>"), encoding="utf-8")
        result = web.verify_one_snippet(args.chrome, out, "deformable_surface", frames=380)

    logs = result.get("logs", [])
    markers = ("internal error", "invalid operation", "invalid parameter", "out of memory", "contact buffer overflow")
    fatal = [s for s in logs if any(m in s.lower() for m in markers)]
    samples = [json.loads(s.split("[CLOTH_RESET] ")[1]) for s in logs if "[CLOTH_RESET] " in s]
    modes = sorted((s["reset"], s["ogc"]) for s in samples)
    ok = (
        result.get("ok") and not fatal
        and modes == [(0, True), (120, False), (235, False), (355, True)]
        and sum("reset mode=NATIVE" in s for s in logs) == 2
        and sum("reset mode=OGC" in s for s in logs) == 1
        and all(
            s["count"] == 15 and s["error"] is not None and s["error"] < 1e-3
            and 9.9 < s["y1"] < 10.01 and 9.5 < s["y15"] < 9.8
            for s in samples
        )
    )
    print(f"[CLOTH_RESET] {'PASS' if ok else 'FAIL'} samples={samples} errors={len(fatal)}")
    if not ok:
        print(result.get("error") or result.get("abort") or fatal[:1] or result.get("stats"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
