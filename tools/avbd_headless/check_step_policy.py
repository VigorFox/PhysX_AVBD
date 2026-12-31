"""Use the same real floor penetration to distinguish runtime and strict steps."""
import os
from pathlib import Path
import subprocess
import sys


def check(exe, setting):
    env = dict(os.environ, PHYSX_AVBD_COMMON_STATS="1")
    env.pop("PHYSX_AVBD_STRICT_STEP", None)
    if setting is not None:
        env["PHYSX_AVBD_STRICT_STEP"] = setting
    result = subprocess.run(
        [str(exe), "--headless", "--solver=avbd", "--case=dynamic-box",
         "--particle3", "--dt=0.125", "--frames=24", "--iterations=4", "--dispatcher-threads=2"],
        cwd=exe.parent, env=env, capture_output=True, text=True, timeout=45)
    text = result.stdout + "\n" + result.stderr
    gates = [line for line in text.splitlines() if line.startswith("[AVBD_GATE] ")]
    if len(gates) != 1:
        sys.exit(text)
    gate = dict(item.split("=", 1) for item in gates[0].split()[1:])
    print("strict setting", setting, gates[0])
    if setting == "1":
        ok = (result.returncode == 1 and gate["status"] == "FAIL" and
              gate["completedFrames"] == "1" and gate["fatalErrors"] == "1" and
              "AVBD strict fixture rejected" in text and
              text.count("[AVBD_COMMON_FRAME] status=REJECTED poseForcePublications=0") == 1)
    else:
        # A held pose would end at y=0.4467 with the box still below the plane.
        ok = (result.returncode == 0 and gate["status"] == "PASS" and
              gate["completedFrames"] == "24" and gate["fatalErrors"] == "0" and
              0.5 <= float(gate["boxFinalY"]) < float(gate["boxInitialY"]) and
              "[AVBD_STEP_RECOVERY] initialRigidDepth=" in text and
              text.count("[AVBD_COMMON_FRAME] status=ACCEPTED poseForcePublications=1") == 24 and
              "status=REJECTED" not in text)
    if not ok or gate["nonFinite"] != "0" or gate["case"] != "dynamic-box":
        sys.exit(text)


if __name__ == "__main__":
    for value in (None, "0", "1"):
        check(Path(sys.argv[1]).resolve(), value)
