"""Public API regressions. Compare physical observables, not trajectory hashes."""
import argparse
from collections import Counter
import hashlib
from math import isclose, isfinite
import os
from pathlib import Path
import subprocess
import sys


def check(ok, *context):
    if not ok:
        raise SystemExit("API regression: " + " ".join(map(str, context)))


def near(value, expected, tolerance=1e-4):
    check(isclose(value, expected, abs_tol=tolerance, rel_tol=1e-5), value, "expected", expected)


def check_sweep_counts(exe, env, override=None):
    env = dict(env, PHYSX_AVBD_COMMON_STATS="1")
    if override is not None:
        env["PHYSX_AVBD_LOCAL_ITERATIONS"] = str(override)
    run = subprocess.run([str(exe), "--budgets"], cwd=exe.parent, capture_output=True, env=env, timeout=60)
    check(run.returncode == 0, run.stderr[-1000:])
    trials = Counter()
    case = ""
    counts = []
    fast = []
    for line in run.stderr.decode("utf-8", errors="replace").splitlines():
        if line.startswith(("SHEET requested=", "VOLUME requested=", "INDEPENDENT_SHEETS ")):
            case = line
        elif line.startswith("[AVBD_COMMON_FRAME]") and "requested=" in case:
            it = int(case.split("=")[1])
            check("status=ACCEPTED" in line and line.endswith(f"iterations={override or it}"), case, line)
            trials[case.split()[0], it] += 1
        elif case == "INDEPENDENT_SHEETS self=0" and line.startswith("[AVBD_BLOCK_DOF]"):
            counts.append(int(line.split("nodalSolves=")[1].split()[0]))
        elif case == "INDEPENDENT_SHEETS self=1" and line.startswith("[AVBD_SHEET_SWEEPS]"):
            fast.append(int(line.split("iterations=")[1]))
    check(trials == {(kind, it): 62 for kind in ("SHEET", "VOLUME") for it in (4, 32)}, trials)
    if override is None:
        # Two independent three-node triangles. Change both budgets between steps.
        check(counts == [3 * (4 + 32), 3 * (8 + 4)], counts)
        check(sorted(fast[:2]) == [4, 32] and sorted(fast[2:]) == [4, 8], fast)


def verify(exe, sdk_bin=None):
    env = dict(os.environ)
    if sdk_bin:
        env['PATH'] = str(sdk_bin) + os.pathsep + env.get('PATH', '')
    for name in ("PHYSX_AVBD_COMMON_STEP", "PHYSX_AVBD_LOCAL_ITERATIONS", "PHYSX_NP_GEOMETRY_CERTIFICATES"):
        env.pop(name, None)
    run = subprocess.run([str(exe)], cwd=exe.parent, capture_output=True, env=env, timeout=60)
    if sdk_bin:
        expected = sdk_bin / "PhysX_64.dll"
        module = run.stdout.partition(b"\n")[0].strip().decode("utf-8", errors="replace")
        check(module.startswith("module=") and Path(module[7:]).resolve() == expected.resolve(),
              "incorrect DLL", module, "expected", expected)
        print("SDK", expected, "SHA256", hashlib.sha256(expected.read_bytes()).hexdigest())
    if run.returncode:
        sys.stderr.buffer.write(run.stderr[-2000:] + run.stdout[-1500:])
        raise SystemExit(run.returncode)

    # The full suite retains its inherited strict mode. Run the mixed policy
    # matrix once with the SDK contract, then verify the opt-in boundary.
    def coupled_run(setting):
        return subprocess.run([str(exe), "--coupled"], cwd=exe.parent, capture_output=True,
                              env=dict(env, PHYSX_AVBD_STRICT_STEP=setting), timeout=30)

    runtime = coupled_run("0")
    check(runtime.returncode == 0, runtime.stderr[-1000:])
    strict = coupled_run("1")
    dynamic = run.stdout.startswith(b"module=")
    if dynamic:
        check(strict.returncode == 0 and strict.stdout.count(b"witness=0.25") == 7,
              "strict flag leaked to SDK")
    elif env.get("PHYSX_AVBD_STRICT_STEP") == "1":
        check(strict.returncode == 1 and b"AVBD strict fixture rejected" in strict.stderr, "strict policy")
    solver = None
    motion = {}
    touches = 0
    springs = set()
    ground = set()
    deformables = set()
    controls = {}
    compared = 0
    coupled = {}
    tops = set()
    trees = set()
    for line in (run.stdout + runtime.stdout).decode("utf-8", errors="replace").splitlines():
        if line.startswith("solver="):
            solver = line.split("=")[1]
            continue
        if solver != "AVBD" or not line.startswith(("rigid ", "kinematic ", "bounce ", "coupled ", "sheet ", "cube ", "ground ", "spring ", "top ", "tree ")):
            continue
        fields = line.split()
        data = {k: float(v) for k, v in (x.split("=") for x in fields if "=" in x)}
        check(all(isfinite(v) for v in data.values()), line)
        if fields[0] == "rigid":
            motion[fields[1]] = data
        elif fields[0] == "tree":
            trees.add(data["sheet"])
            near(data["x"], .25)
            near(data["vx"], 1)
            near(data["length"], 1.2)
            near(data["y"], .5, .005)
            check(abs(data["vy"]) < .05, line)
            near(data["clothX"], 10.125 if data["sheet"] else 0)
        elif fields[0] == "top":
            tops.add((data["speed"], data["frames"]))
            check(data["change"] > .1 and max(data["momentum"], data["energy"]) < 1e-4, line)
        elif fields[0] == "ground":
            sliding = data["dx"] > 1
            ground.add((data["us"], data["ud"], data["disabled"], data["maxdep"], sliding))
            near(data["vy"], 0)
            if sliding:
                mu = 0 if data["disabled"] else data["ud"]
                near(data["vx"], 10 - mu * 9.81 * .5)
                check(.49 <= data["y"] <= .51, line)
            elif data["maxdep"] == .1:
                check(.351 < data["y"] <= .35 + .1 / 60 + 1e-6, line)
            else:
                check(.4 < data["y"] <= .50001, line)
        elif fields[0] == "spring":
            mass, damping, acceleration, speed = (data[k] for k in ("mass", "damping", "acceleration", "speed"))
            springs.add((mass, damping, acceleration, speed))
            # Backward Euler with 3 cm initial compression, no tensile impulse.
            m = 1 if acceleration else mass
            vy = max(speed, (m * speed + 1200 * .03 / 60) / (m + damping / 60 + 1200 / 3600))
            near(data["vy"], vy)
            near(data["y"], .47 + vy / 60, 1e-5)
        elif fields[0] == "kinematic":
            if data["start"] == 5.6:
                check(data["found"] == 1 and abs(data["gap"]) < 1e-5, line)
            else:
                check(data["found"] == data["lost"] == 0, line)
            touches += 1
        elif fields[0] in ("sheet", "cube"):
            deformables.add((fields[0], data["speed"], data["settle"], data["it"]))
            near(data["vmax"], 3)
            if data["speed"] == 60:
                near(data["dx"], .05)
                near(data["vx"], 3)
            elif data["settle"] == 0:
                near(data["dx"], .25)
                near(data["vx"], .5)
            else:
                check(0 < data["dx"] < .05 and abs(data["vx"]) < .001, line)
        elif fields[0] == "coupled":
            key = (data["floor"], data["policy"])
            coupled[key] = data
            check(data["minGap"] >= -1e-5, line)
            if data["policy"] == 6:
                # The callback offsets the reported ground separation by 1 cm.
                check(-.016 < data["minBottom"] < -.009, line)
            elif data["policy"] == 4:
                check(data["minBottom"] >= .01999 and data["supportY"] >= .53, line)
            elif data["policy"] in (3, 5):
                # A 22.5 kg box has four ground points capped at 1 N*s each.
                # Cloth can load the box downwards. A hard stop would violate the cap.
                check(-1.5 < data["firstVy"] <= -1.5 + 4 / 22.5 + .002, line)
                check(-.08 < data["minBottom"] < -.01 and data["supportY"] > .42, line)
            else:
                floor = -.003 if key == (2, 0) else -1e-5
                check(data["minBottom"] >= floor and data["supportY"] > .49 and data["clothY"] > .99, line)
        else:
            check(data["state"] == data["errors"] == 0, line)
            near(data["witness"], .25)
            if data["remote"] == 3:
                if data["policy"] in (2, 5, 6):
                    check(data["callbacks"] > 0, line)
                near(data["peakVy"], 0)
                near(data["maxJ"], 6)
                continue
            key = tuple(data[k] for k in ("floor", "y", "cap", "e", "damping", "threshold", "policy"))
            if not data["remote"]:
                controls[key] = data
                continue
            for field in ("peakVy", "minY", "maxJ"):
                near(data[field], controls[key][field])
            if data["policy"] == 2:
                check(data["callbacks"] > 0, line)
            if data["cap"] == .25:
                near(data["maxJ"], .25)
            if data["floor"] in (0, 1) and data["cap"] > 10 and data["e"] == 1:
                rebound = 6 if data["threshold"] < 6 else 0
                near(data["peakVy"], rebound)
                near(data["maxJ"], 6 + rebound)
            compared += 1
    check(len(controls) == 56 and compared == 112 and touches == 90, "incomplete run")
    check(set(coupled) == {(1, policy) for policy in range(7)} | {(2, 0)}, "incomplete coupled matrix")
    for left, right in ((0, 2), (3, 5)):
        for field in ("minBottom", "firstVy", "supportY", "clothY"):
            near(coupled[1, left][field], coupled[1, right][field])
    check(trees == {0, 1}, "incomplete articulation controls")
    check(tops == {(10, 6000), (60, 600)}, "incomplete rotation matrix")
    check(deformables == {(kind, speed, damping, it) for kind in ("sheet", "cube")
                          for speed in (.5, 60) for damping in (0, 40) for it in (4, 32)},
          "incomplete deformable matrix")
    check(ground == {(0, 0, 0, 1000, True), (1, 0, 0, 1000, True), (1, 1, 0, 1000, True),
                     (1, 1, 1, 1000, True), (0, 0, 0, .1, False), (0, 0, 0, 1000, False)},
          "incomplete sliding or recovery matrix")
    check(springs == {(mass, d, a, v) for mass in (1, 2) for d in (0, 60)
                      for a in (0, 1) for v in (-1, 3)}, "incomplete spring matrix")
    impact = {(c["e"], c["damping"]): c for c in controls.values() if c["e"] < 0}
    check(impact[-100, 0]["minY"] < impact[-100, 50]["minY"] < impact[-10000, 0]["minY"],
          "compliant contact compression", impact)
    check(0 < impact[-10000, 50]["peakVy"] < impact[-10000, 0]["peakVy"] < 6,
          "compliant contact rebound", impact)
    near(motion["caps"]["dx"], .05)
    near(motion["caps"]["angle"], .05)
    near(motion["caps"]["vx"], 3)
    near(motion["caps"]["wz"], 3)
    near(motion["spin60"]["wz"], 60)
    near(motion["spin"]["wz"], 120)
    near(motion["far"]["vx"], .01, 1e-6)
    check_sweep_counts(exe, env)
    check_sweep_counts(exe, env, 6)
    print("PASS: rigid motion, sliding, recovery, 16 springs, 90 kinematic trials, "
          "112 mixed comparisons, 8 coupled scenes, 2 articulation drops, 2 free tops, 16 soft trials, component budgets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--sdk-bin", type=Path, help="require the DLL from this directory")
    args = parser.parse_args()
    verify(args.exe.resolve(), args.sdk_bin.resolve() if args.sdk_bin else None)
