"""Verify supported damping and the remaining explicit volume rejections."""
import argparse
import math
from pathlib import Path
import subprocess
import sys

import avbd_gate
from run_snippet_avbd_migrations import MATRICES

SURFACES = {"stretch-damped": 180, "buffer-mutation-damped": 1}
VOLUMES = {case + "-corotational": frames for case, frames, _ in MATRICES["volume"][1]
           if case not in ("visual-showcase", "rigid-on-soft", "rigid-on-soft-separated", "soft-soft-unloaded")}
VOLUMES["rigid-on-soft"] = 180
REJECTION = "[AVBD_PARTICLE3] status=UNSUPPORTED reason=host_np_or_damping_uncompiled"
VOLUME_REJECTION = "[AVBD_PARTICLE3] status=UNSUPPORTED reason=volume_np_or_material_uncompiled"


def rejected(case, code, output):
    gates = avbd_gate.gate_lines(output)
    if len(gates) != 1:
        return False
    fields, errors = avbd_gate.parse_fields(gates[0])
    surface = case in SURFACES
    probes = SURFACES if surface else VOLUMES
    if case not in probes:
        return False
    lines = output.splitlines()
    rejected_rows = [line for line in lines if line.startswith("[AVBD_PARTICLE3]")]
    if surface:
        damp = [line.split("=", 1)[1] for line in lines if line.startswith("[AVBD_MEMBRANE] elasticityDamping=")]
        expected = dict(schema="1", snippet=MATRICES["surface"][0], solver="avbd", case=case,
                        status="PASS", reason="none", frames=str(probes[case]), completedFrames=str(probes[case]),
                        validation="GATED", capability="SUPPORTED", fatalErrors="0", nonFinite="0")
        return (code == 0 and not errors and all(fields.get(k) == v for k, v in expected.items()) and
                not any(avbd_gate.SDK_FATAL_RE.search(line) for line in lines) and
                len(damp) == 1 and avbd_gate.is_finite_token(damp[0]) and
                math.isclose(float(damp[0]), 0.1, abs_tol=1e-7) and not rejected_rows)
    if code != 1:
        return False
    expected = dict(schema="1", snippet=MATRICES["volume"][0], solver="avbd",
                    case=case, frames=str(probes[case]), completedFrames="0", status="FAIL",
                    reason="initialization_or_fetch", fatalErrors="1", nonFinite="0",
                    mutationReadback="1", validation="GATED")
    if errors or any(fields.get(k) != value for k, value in expected.items()):
        return False
    faults = [line for line in lines if avbd_gate.SDK_FATAL_RE.search(line)]
    if (len(faults) != 1 or "invalid operation" not in faults[0] or
            "AVBD could not verify the local contact/material domain" not in faults[0]):
        return False
    material = [line for line in lines if line.startswith("[AVBD_VOLUME_MATERIAL] ")]
    if len(material) != 1:
        return False
    if case == "rigid-on-soft":
        # Require a geometric witness in the initial state, before any integration.
        before = [line for line in lines if line.startswith("[AVBD_C01B] preStep ")]
        if len(before) != 1 or rejected_rows or " model=neo-hookean " not in material[0]:
            return False
        values = dict(item.split("=", 1) for item in before[0].split()[2:])
        return (values.get("intersecting", "").isdigit() and int(values["intersecting"]) > 0
                and avbd_gate.is_finite_token(values.get("minCoveringHangingSdf"))
                and float(values["minCoveringHangingSdf"]) < 0)
    return " model=corotational " in material[0] and rejected_rows == [VOLUME_REJECTION]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("kind", choices=("Surface", "Volume"))
    args = parser.parse_args()
    exe = args.executable.resolve()
    probes = SURFACES if args.kind == "Surface" else VOLUMES
    for case, frames in probes.items():
        result = subprocess.run([str(exe), "--headless", "--solver=avbd", "--particle3",
                                 "--case=" + case, "--frames=" + str(frames),
                                 "--dispatcher-threads=2"], text=True, cwd=exe.parent,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45)
        print(result.stdout)
        if not rejected(case, result.returncode, result.stdout):
            sys.exit("Expected rejection before publication for " + case)
        print("[AVBD_EXPECTED_REJECTION] case=" + case)


if __name__ == "__main__":
    main()
