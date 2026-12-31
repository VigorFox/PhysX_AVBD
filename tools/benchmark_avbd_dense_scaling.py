"""Measure 4 -> 8, or preregistered 1/4/8, scaling in one Checked scene.

Process CPU includes headless observers. Windows uses ``*_64.exe`` under
``physx/bin/win.x86_64.vc143.md``. Linux uses the same cases against
``physx/bin/linux.x86_64/<config>`` (``SnippetDeformable*AVBD`` or ``*_64``).
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics as st
import subprocess

from avbd_pipeline_harness import (DEFAULT_ITERATIONS, DEVELOPMENT_STAGES, budget_decision,
                                   development_decision, iterations as plan_iterations)
from avbd_benchmark_host import cpu_ticks, process_affinity, runtime_binaries, wait_child


SLOW = [*range(91, 98), *range(163, 168), *range(274, 280)]
CASES = {"dense": ("Surface", "static-box-four-sheets", 150), "cloth": ("Surface", "static-box", 150),
         "five": ("Volume", "visual-showcase", 360)}


def acquisition_workers(case, plan=None, rep=0):
    if plan is None:
        values = (4, 8)
    else:
        from avbd_pipeline_harness import workers
        values = workers(case, plan)
    return tuple(reversed(values)) if rep % 2 else values


def tags(lines, name):
    return [dict(field.split("=", 1) for field in line.split()[1:] if "=" in field)
            for line in lines if line.startswith("[" + name + "] ")]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def physical_values(case, lines, gate):
    if case != "five":
        return {"strain": float(gate["maxStretch"])} if "maxStretch" in gate else {}
    values = {}
    if "finalEdgeStrain" in gate:
        values["finalStrain"] = float(gate["finalEdgeStrain"])
    geometry = tags(lines, "FIVE_GEOMETRY")
    if len(geometry) == 1:
        values["penetration"] = max(float(geometry[0][k]) for k in ("ground", "rigid", "between", "self"))
    prism = [r for r in tags(lines, "FIVE_REBOUND") if r["pair"] == "prism-sphere"]
    if len(prism) == 1:
        values["firstRebound"] = float(prism[0]["rise"])
    tip = tags(lines, "FIVE_TIP")
    if len(tip) == 1:
        values["loadedTip"] = float(tip[0]["halfSecondRad"])
    stretch = tags(lines, "FIVE_SKIN_STRETCH")
    if {r["body"] for r in stretch} == {str(i) for i in range(5)}:
        values["skinStretch"] = max(float(r["peakLengthRatio"]) for r in stretch)
    return values


def digest(sdk):
    files = runtime_binaries(sdk, ("SnippetDeformableSurfaceAVBD", "SnippetDeformableVolumeAVBD"))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_comparison_binaries(baseline, candidate):
    solver = (r"PhysX_64\.dll" if os.name == "nt" else r"libPhysX(?:_64)?\.(?:so(?:\.[0-9]+)*|dylib)")
    require(baseline.keys() == candidate.keys(), "Unmatched runtime dependencies or snippets")
    require(any(re.fullmatch(solver, name) for name in baseline), "Missing shared PhysX solver library")
    require(all(value == candidate[name] for name, value in baseline.items()
                if not re.fullmatch(solver, name)), "Unmatched runtime dependencies or snippets")


def profile_metrics(lines, case, frames, workers, log, iterations=DEFAULT_ITERATIONS):
    """Read original counters with their real scopes; an unused path is not zero cost."""
    selected = SLOW if case == "five" else list(range(51, 151))
    phases = tags(lines, "AVBD_COMMON_FRAME")
    require(len(phases) == frames and all(r["iterations"] == str(iterations)
                                          and r.get("status", "ACCEPTED") == "ACCEPTED"
                                          and r["bdf"] == r["poseForcePublications"] == "1"
                                          for r in phases), str(log))
    budgets = tags(lines, "AVBD_LOCAL_BUDGET")
    if budgets:
        require(len(budgets) == frames and all(r["budget"] == r["iterations"] == str(iterations)
                                                and r["status"] == "ACCEPTED" for r in budgets), str(log))
    dispatch = tags(lines, "AVBD_LOCAL_DISPATCH")
    require(len(dispatch) == frames and all(int(r["queuePeak"]) <= 4 * workers
                                           and int(r["primalMaxRows"]) <= 256 and int(r["primalMaxBlocks"]) <= 32
                                           for r in dispatch), str(log))
    if case == "dense":
        replicas_grid, = tags(lines, "DRAPE_GRID")
        nodes = 4 * int(replicas_grid["vertices"])
        counts = tags(lines, "AVBD_BLOCK_DOF")
        require(len(counts) == frames and all(int(r["particle3"]) == nodes and int(r["nodalSolves"]) == iterations*nodes
                                              for r in counts), str(log))
        require(all(int(counts[i-1]["mixedContactRows"]) > 0 for i in selected), str(log))
    def values(name, field, **match):
        rows = [r for r in tags(lines, name) if all(r[k] == v for k, v in match.items())]
        require(len(rows) == frames, (name, len(rows), log))
        observed = [float(rows[i-1][field]) for i in selected]
        require(all(math.isfinite(v) and v >= 0 for v in observed), (name, field, log))
        return observed
    def avg(name, field, **match):
        return st.mean(values(name, field, **match))
    span = avg("AVBD_LOCAL_STAGE", "spanMs", stage="0")
    waves = avg("AVBD_LOCAL_STAGE", "waves", stage="0")
    preparation = avg("AVBD_LOCAL_PREPARE", "ms", part="4")
    prefix_parts = []
    for part in ("2", "3"):
        prefix_parts.append(avg("AVBD_LOCAL_PREPARE", "ms", part=part)
                            if any(r.get("part") == part for r in tags(lines, "AVBD_LOCAL_PREPARE")) else None)
    contact_native = sum(prefix_parts) + preparation if all(v is not None for v in prefix_parts) else None
    record = dict(actualIterations=int(phases[0]["iterations"]),
                  singlePublication=all(r["poseForcePublications"] == "1" for r in phases),
                  primalSpanMs=span if waves else None,
                  primalConcurrency=avg("AVBD_LOCAL_STAGE", "taskMs", stage="0") / span if span else None,
                  primalWaves=waves, wideJobs=avg("AVBD_LOCAL_TILES", "jobs"),
                  warmMs=avg("AVBD_LOCAL_PROFILE", "warmMs"), compileMs=preparation, rowPreparationMs=preparation,
                  contactAndNativePreparationMs=contact_native,
                  backendMs=avg("AVBD_LOCAL_PROFILE", "backendMs"), colorMs=avg("AVBD_LOCAL_PROFILE", "colorMs"),
                  contacts=avg("AVBD_BLOCK_DOF", "mixedContactRows"), materialRows=avg("AVBD_BLOCK_DOF", "nodalMaterialRows"),
                  particles=avg("AVBD_BLOCK_DOF", "particle3"), profileScopes={
                      "primalSpanMs": "Legacy stage 0 only; excludes stage 3 and unified transaction execution; null when unused.",
                      "primalConcurrency": "Legacy stage 0 task wall/span only; null when span is unavailable.",
                      "primalWaves": "Actual legacy stage 0 wave count, not total primal callbacks.",
                      "compileMs": "Legacy alias of rowPreparationMs; not pure graph compilation.",
                      "rowPreparationMs": "Prepare checkpoint after part 3 through packingRows completion, including native material/contact prep, SurfacePack and initial row program.",
                      "contactAndNativePreparationMs": "Contiguous prepare parts 2+3+4: after joint-source preparation through initial row program, including NP, native rows, intervening prediction and dispatch; not pure NP or primal.",
                      "colorMs": "compileBlockColors only; excludes bakeLocalColorTasks and unified graph construction."})
    bounded = tags(lines, "AVBD_BOUNDED_PROFILE")
    if bounded:
        record.update(contactPackMs=avg("AVBD_BOUNDED_PROFILE", "contactPackMs"),
                      packMs=avg("AVBD_BOUNDED_PROFILE", "packMs"))
        record["profileScopes"].update(
            contactPackMs="buildContactRows only; excludes subsequent native contact row compilation.",
            packMs="Backend start through finishPrimalPreparation; overlapping preparation prefix, not pure data copy.")
    checks = tags(lines, "AVBD_WARM_CHECKS")
    material = tags(lines, "AVBD_MATERIAL_PACK")
    if material:
        require(len(material) == frames and all(int(r["reusedTopologyRows"]) <= int(r["rows"])
                                                for r in material), str(log))
        record.update(packedRows=avg("AVBD_MATERIAL_PACK","rows"), reusedTopologyRows=avg("AVBD_MATERIAL_PACK","reusedTopologyRows"),
                      topologyBytes=avg("AVBD_MATERIAL_PACK","topologyBytes"), packSpanMs=avg("AVBD_LOCAL_STAGE","spanMs",stage="9"))
    if checks:
        require(len(checks) == frames and all(int(r["masks"]) == (int(r["checkedRows"])+31)//32
                                              and int(r["failedRows"]) <= int(r["checkedRows"]) for r in checks), str(log))
        warm_span = avg("AVBD_LOCAL_STAGE", "spanMs", stage="8")
        record.update(warmCheckedRows=avg("AVBD_WARM_CHECKS", "checkedRows"),
                      warmFailedRows=avg("AVBD_WARM_CHECKS", "failedRows"), warmCheckSpanMs=warm_span,
                      warmCheckConcurrency=avg("AVBD_LOCAL_STAGE", "taskMs", stage="8")/warm_span if warm_span else None)
    return record


def observe(case, lines, rc, source, workers=None):
    kind, name, frames = CASES[case]
    gates = tags(lines, "AVBD_GATE")
    routes = tags(lines, "AVBD_" + kind.upper() + "_ROUTE")
    gate = gates[0] if len(gates) == 1 else {}
    route = routes[0] if len(routes) == 1 else {}
    passed = gate.get("status") == "PASS"
    physical_failure = gate.get("status") == "FAIL" and gate.get("reason") == "physical_contract"
    safety = dict(process=(passed and rc == 0) or (physical_failure and rc == 1),
                  finite=gate.get("nonFinite") == "0", errors=gate.get("fatalErrors") == "0",
                  route=gate.get("solver") == "avbd" and route.get("model") == "particle3",
                  identity=gate.get("case") == name and gate.get("snippet") == "SnippetDeformable" + kind + "AVBD")
    if workers is not None:
        configs = tags(lines, "AVBD_GATE_CONFIG")
        config = configs[0] if len(configs) == 1 else {}
        safety["configuration"] = (config.get("dispatcherThreads") == str(workers)
                                   and config.get("case") == name and config.get("frames") == str(frames)
                                   and config.get("solver") == "avbd" and config.get("execution") == "parallel")
        safety["route"] &= route.get("backend", "cpu") == "cpu"
    coverage = dict(completed=gate.get("completedFrames") == str(frames),
                    supported=gate.get("capability") == "SUPPORTED")
    quality = dict(physicalContract=passed)
    if case == "dense":
        replicas = tags(lines, "DRAPE_REPLICA")
        coverage["replicas"] = len(replicas) == 3 and {r.get("sheet") for r in replicas} == {"1", "2", "3"}
        quality["replicas"] = all(r.get("status") == "PASS" for r in replicas)
    if case == "five":
        events = tags(lines, "FIVE_REBOUND")
        for pair in ("cone-ground", "prism-sphere"):
            matches = [r for r in events if r.get("pair") == pair]
            event = matches[0] if len(matches) == 1 else {}
            contact = int(event.get("contactFrame", 0))
            coverage[pair] = 0 < contact <= frames
            quality[pair + ".departure"] = (contact < int(event["departureFrame"]) <= 330
                                             if "departureFrame" in event else None)
        # Geometric separation and sustained outward rebound velocity are distinct observations.
        residence = [r for r in tags(lines, "FIVE_CONTACT_RESIDENCE") if r.get("pair") == "prism-sphere"]
        entry = next((int(r["contactFrame"]) for r in events if r.get("pair") == "prism-sphere"), 0)
        separation = residence[0] if len(residence) == 1 else {}
        coverage["prism-sphere.separation"] = (
            int(separation["firstEntry"]) == entry and 0 < entry < int(separation["sustainedExit"]) <= frames
            if "firstEntry" in separation and "sustainedExit" in separation else None)
    return dict(source=source, safety=safety, coverage=coverage, quality=quality,
                exitCode=rc, route=route, gate=gate)


def run(sdk, out, case, workers, rep, profile, timeout, registered=False, iterations=DEFAULT_ITERATIONS):
    kind, name, frames = CASES[case]
    exe = next((p for p in runtime_binaries(sdk, (f"SnippetDeformable{kind}AVBD",))
                if p.name.startswith(f"SnippetDeformable{kind}AVBD")), None)
    require(exe is not None and exe.is_file(), f"Missing SnippetDeformable{kind}AVBD under {sdk}")
    stem = f"{case}-{workers}-" + ("profile" if profile else str(rep))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PHYSX_AVBD_", "PHYSX_NP_", "PHYSX_SNIPPET_"))}
    env.update(PHYSX_AVBD_COMMON_STEP="budget", PHYSX_AVBD_LOCAL_ITERATIONS=str(iterations))
    # Four remains compatible with the original binaries that predate the CLI override.
    options = [] if iterations == DEFAULT_ITERATIONS else [f"--iterations={iterations}"]
    csvfile = out / (stem + ".csv")
    if profile:
        env.update(PHYSX_AVBD_COMMON_STATS="1", PHYSX_AVBD_LOCAL_PROFILE="1")
    else:
        env["PHYSX_SNIPPET_STEP_TIMES"] = str(csvfile)
    log = out / (stem + ".log")
    with log.open("wb") as stream:
        before = cpu_ticks()
        with subprocess.Popen([str(exe), "--headless", "--case=" + name, f"--frames={frames}",
                               f"--dispatcher-threads={workers}", *options], env=env, stdout=stream, stderr=subprocess.STDOUT) as child:
            try:
                rc, cpu = wait_child(child, timeout)
            except subprocess.TimeoutExpired:
                if registered:
                    raise
                rc, cpu = None, None
        after = cpu_ticks()
    lines = log.read_text(errors="replace").splitlines()
    observation = observe(case, lines, rc, str(log), workers)
    observation["safety"]["requestedBudget"] = observation["route"].get("iterations") == str(iterations)
    if rc is None:
        observation["safety"]["withinTimeout"] = False
    gate = observation["gate"]
    if registered:
        require(development_decision("quality", [observation])["status"] == "PASS", f"Release gate failed: {log}")
    system_sample = before and after and cpu is not None and after[0] > before[0]
    record = dict(case=case, workers=workers, rep=rep, iterations=iterations, gate=gate, observation=observation,
                  cpuProcessMsPerFrame=cpu / (10000 * frames) if cpu is not None else None,
                  otherBusyPct=(100 * max(0, after[1]-before[1]-cpu) / (after[0]-before[0])) if system_sample else None)
    if not all(observation["safety"].values()) or not observation["coverage"]["completed"]:
        return record
    if not profile:
        record["physicalValues"] = physical_values(case, lines, gate)
        finite = all(math.isfinite(v) for v in record["physicalValues"].values())
        observation["safety"]["finiteMetrics"] = finite
        if not finite:
            require(not registered, f"Nonfinite physical values: {log}")
            del record["physicalValues"]
            return record
    selected = SLOW if case == "five" else list(range(51, 151))
    if profile:
        record.update(profile_metrics(lines, case, frames, workers, log, iterations))
    else:
        with csvfile.open() as f:
            rows = list(csv.DictReader(f))
        require([int(r["frame"]) for r in rows] == list(range(1, frames + 1)), str(csvfile))
        times = [float(r["simulateFetchMs"]) for r in rows]
        require(all(t > 0 and math.isfinite(t) for t in times), str(csvfile))
        win = [times[i-1] for i in selected]
        record.update(meanMs=st.mean(times), fullP95Ms=sorted(times)[(len(times)-1)*95//100],
                      windowMs=st.mean(win), windowP95Ms=sorted(win)[(len(win)-1)*95//100])
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sdk", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--stage", choices=DEVELOPMENT_STAGES + ("release",),
                     help="Default coverage. A locked plan always uses release checks.")
    cli.add_argument("--pairs", type=int, default=4)
    cli.add_argument("--iterations", type=int, nargs="+",
                     help="Development budgets, e.g. 4 8 12 16. Each has a separate untimed frame audit.")
    cli.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    cli.add_argument("--target", type=float, default=1.8, help="Proposed dense whole-run speedup target.")
    cli.add_argument("--affinity-mask", type=lambda s: int(s, 0), help="Optional common process mask inherited by both worker counts.")
    cli.add_argument("--timeout", type=float, default=300, help="Per-run wall timeout in seconds.")
    cli.add_argument("--compare-sdk", type=Path, help="Interleave a second solver library using identical snippets and dependencies.")
    cli.add_argument("--harness-plan", type=Path, help="Bind this CPU A/B to a locked parallel pipeline plan and export its evidence.")
    cli.add_argument("--harness-reference", choices=("production", "anchor"), default="production")
    args = cli.parse_args()
    stage = args.stage or ("release" if args.harness_plan else "coverage")
    if (stage == "release") != bool(args.harness_plan):
        cli.error("Release requires a locked plan. Development evidence cannot qualify for release.")
    if args.pairs < 1 or not math.isfinite(args.target) or args.target <= 0:
        cli.error("Use at least one pair and a positive target.")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or len(set(args.cases)) != len(args.cases):
        cli.error("Use a finite positive timeout and distinct cases.")
    if args.iterations and (args.harness_plan or len(set(args.iterations)) != len(args.iterations)
                            or any(n < 1 or n > 128 for n in args.iterations)):
        cli.error("Use distinct budgets in [1,128] for development. Release uses iterationBudgets from the plan.")
    out = args.out.resolve()
    if args.iterations and len(args.iterations) > 1:
        out.mkdir(parents=True, exist_ok=False)
        samples = {}
        for n in sorted(args.iterations):
            result = collect(args, stage, out / f"iterations-{n}", n)
            for case in args.cases:
                samples[case, n] = [r["observation"] for r in result["runs"] + result["profiles"] if r["case"] == case]
        decision = budget_decision(stage, samples)
        (out / "summary.json").write_text(json.dumps(decision, indent=2))
        print(json.dumps(decision))
    else:
        result = collect(args, stage, out, args.iterations[0] if args.iterations else DEFAULT_ITERATIONS)
        if args.harness_plan:
            return 0
        decision = result["decision"]
    return {"PASS": 0, "FAIL": 1, "HOLD": 2}[decision["status"]]


def collect(args, stage, out, requested):
    sdk = args.sdk.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sdks = {"production": sdk}
    if args.compare_sdk:
        sdks["candidate"] = args.compare_sdk.resolve()
    identities = {arm: digest(path) for arm, path in sdks.items()}
    if args.compare_sdk:
        check_comparison_binaries(identities["production"], identities["candidate"])
    if args.harness_plan:
        import avbd_pipeline_harness as harness
        plan_path = args.harness_plan.resolve()
        plan_sha = harness.digest(plan_path)
        plan = harness.read(plan_path)
        harness.validate_plan(plan)
        require(args.compare_sdk and plan["backend"] == "cpu" and plan["scope"] in ("soft", "shared")
                and args.pairs == plan["rounds"] and args.affinity_mask is None,
                "Registered acquisition requires CPU soft/shared, paired SDKs, registered rounds and default affinity")
        for arm, files in identities.items():
            label = args.harness_reference if arm == "production" else arm
            pinned = plan["identities"][label]
            require(all(pinned.get(name) == sha for name, sha in files.items()),
                    f"Register both snippets and every runtime library for {label}")
    budgets = {case: plan_iterations(case, plan) if args.harness_plan else requested for case in args.cases}
    result = dict(stage=stage, iterationBudgets=budgets, releaseEligible=False, binary=identities["production"], runs=[], profiles=[], summary={}, target=args.target,
                  processMask=process_affinity(args.affinity_mask))
    if args.compare_sdk:
        result.update(candidateBinary=identities["candidate"], candidateSummary={})
        (out / "candidate").mkdir()
    def acquire(arm, case, workers, i, profile):
        folder = out if arm == "production" else out / arm
        if profile and i:
            folder = folder / f"profile-{i}"
            folder.mkdir(exist_ok=True)
        try:
            row = run(sdks[arm], folder, case, workers, i, profile, args.timeout,
                      registered=bool(args.harness_plan), iterations=budgets[case])
        except (ValueError, KeyError, OSError, csv.Error) as exc:
            if args.harness_plan:
                raise
            # Keep collecting independent cases, but never turn malformed evidence into a pass.
            log = folder / f"{case}-{workers}-{'profile' if profile else i}.log"
            observation = dict(source=str(log), safety={"readableEvidence": False}, error=str(exc))
            row = dict(case=case, workers=workers, rep=i, observation=observation)
        return dict(row, arm=arm)
    def save():
        (out / "summary.json").write_text(json.dumps(result, indent=2))
    for i in range(args.pairs):
        for case in (args.cases if i % 2 == 0 else reversed(args.cases)):
            for workers in acquisition_workers(case, plan if args.harness_plan else None, i):
                for arm in (list(sdks) if (i + (workers == 8)) % 2 == 0 else reversed(sdks)):
                    result["runs"].append(acquire(arm, case, workers, i, False))
                    save()
    for case in args.cases:
        for workers in (acquisition_workers(case, plan) if args.harness_plan else (4, 8) if args.iterations else ()):
            for i in range(plan["profileRounds"] if args.harness_plan else 1):
                for arm in (list(sdks) if i % 2 == 0 else reversed(sdks)):
                    result["profiles"].append(acquire(arm, case, workers, i, True))
        for arm in sdks:
            ordered = [[r for r in result["runs"] if r["case"] == case and r["workers"] == w and r["arm"] == arm]
                       for w in (4, 8)]
            if any("meanMs" not in row for rows in ordered for row in rows):
                continue
            summary = {}
            for key in ("meanMs", "fullP95Ms", "windowMs", "windowP95Ms", "cpuProcessMsPerFrame"):
                if any(not r[key] for rows in ordered for r in rows):
                    continue
                a, b = [[r[key] for r in rows] for rows in ordered]
                ratios = [x/y for x, y in zip(a, b)]
                summary[key] = dict(w4=st.median(a), w8=st.median(b), speedup=st.median(ratios), paired=ratios)
            result["summary" if arm == "production" else "candidateSummary"][case] = summary
        save()
    require(identities == {arm: digest(path) for arm, path in sdks.items()}, "Binaries changed during the measurement")
    if "dense" in args.cases:
        tested = "candidateSummary" if args.compare_sdk else "summary"
        if "meanMs" in result[tested].get("dense", {}):
            result["denseTargetMet"] = result[tested]["dense"]["meanMs"]["speedup"] >= args.target
    result["complete"] = True
    if args.harness_plan:
        require(plan_sha == harness.digest(plan_path), "Registered plan changed during acquisition")
        result["planSha256"] = plan_sha
    else:
        result["decision"] = development_decision(stage, [r["observation"] for r in result["runs"] + result["profiles"]])
    save()
    if args.harness_plan:
        harness.export_soft(out, result, plan, args.harness_reference)
    print(json.dumps({k: result[k] for k in ("summary", "candidateSummary", "denseTargetMet", "decision") if k in result}))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
